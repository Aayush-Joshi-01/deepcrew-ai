from __future__ import annotations

import asyncio
import json
import shutil
import subprocess  # nosec B404 - only asks Docker whether the test image exists
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from deepcrew import (
    Agent,
    ChatSession,
    CodeExecutionConfig,
    DockerSandbox,
    E2BSandbox,
    EventType,
    ExecResult,
    LocalSandbox,
    SandboxError,
    SandboxManager,
    run_agent,
)
from deepcrew.exceptions import SkillError
from deepcrew.skills.builtin import CodeExecutionSkill

MODEL = "openai/gpt-4o"


def local(**options) -> LocalSandbox:
    return LocalSandbox(allow_unsafe=True, **options)


@pytest.fixture(scope="module")
def local_root(tmp_path_factory):
    """One virtual environment for the module; building one takes seconds."""
    return tmp_path_factory.mktemp("sandbox")


@pytest.fixture
async def box(local_root):
    async with local(root=local_root) as sandbox:
        yield sandbox


# --- local -------------------------------------------------------------


def test_local_sandbox_needs_explicit_opt_in():
    with pytest.raises(SandboxError, match="allow_unsafe"):
        LocalSandbox()


async def test_local_runs_code_and_streams_output(box):
    chunks: list[tuple[str, str]] = []

    result = await box.run_python(
        "import sys; print('out'); print('err', file=sys.stderr); sys.exit(3)",
        on_output=lambda stream, text: chunks.append((stream, text)),
    )

    assert (result.stdout.strip(), result.stderr.strip(), result.exit_code) == ("out", "err", 3)
    assert not result.ok and "[exit code 3]" in result.render()
    assert {stream for stream, _ in chunks} == {"stdout", "stderr"}
    assert "hi" in (await box.exec("echo hi")).stdout


async def test_local_does_not_inherit_secrets(box, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    result = await box.run_python("import os; print(os.environ.get('OPENAI_API_KEY'))")

    assert result.stdout.strip() == "None"


async def test_local_timeout_and_cancellation_kill_the_process(box):
    result = await box.run_python("import time; time.sleep(30)", timeout=0.5)
    assert result.timed_out and not result.ok

    marker = box.root / "survived"
    code = f"import time; time.sleep(2); open({str(marker)!r}, 'w').close()"
    task = asyncio.create_task(box.run_python(code))
    await asyncio.sleep(0.5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.sleep(2.5)
    assert not marker.exists()


async def test_local_files_stay_in_the_workspace(box):
    await box.write_file("pkg/a.txt", "content")

    assert await box.read_file("pkg/a.txt") == "content"
    assert "pkg/" in await box.list_files()
    for path in ("../x", "/etc/passwd", "a/../../x", "C:\\x"):
        with pytest.raises(SandboxError):
            await box.write_file(path, "no")
    with pytest.raises(SandboxError, match="No file"):
        await box.read_file("missing")


async def test_output_is_capped(local_root):
    async with local(root=local_root, max_output_chars=100) as sandbox:
        result = await sandbox.run_python("print('x' * 10_000)")

    assert len(result.stdout) < 140 and "truncated" in result.stdout


async def test_pip_options_are_not_packages(box):
    with pytest.raises(SandboxError, match="not pip options"):
        await box.install(["--index-url=http://evil.example"])


# --- agent wiring ------------------------------------------------------


async def test_agent_runs_code_and_the_sandbox_is_closed(
    make_stream, make_stream_chunk, make_tool_chunk
):
    made: list[LocalSandbox] = []

    def factory():
        made.append(local())
        return made[-1]

    args = json.dumps({"code": "print(6 * 7)"})
    llm = AsyncMock(
        side_effect=[
            make_stream(make_tool_chunk(("c1", "run_python", args))),
            make_stream(make_stream_chunk("42")),
        ]
    )
    queue: asyncio.Queue = asyncio.Queue()
    agent = Agent(name="a", model=MODEL, code_execution=CodeExecutionConfig(factory=factory))

    with patch("litellm.acompletion", new=llm):
        await run_agent(agent, [{"role": "user", "content": "6*7?"}], queue=queue)

    events = [queue.get_nowait() for _ in range(queue.qsize())]
    kinds = [e.event for e in events if e.event.value.startswith("sandbox")]
    assert kinds[0] == EventType.SANDBOX_START and kinds[-1] == EventType.SANDBOX_EXIT
    assert EventType.SANDBOX_OUTPUT in kinds
    assert "42" in llm.call_args.kwargs["messages"][-1]["content"]
    assert not made[0].root.exists()


async def test_chat_keeps_one_sandbox_per_conversation(
    make_stream, make_stream_chunk, make_tool_chunk
):
    write = json.dumps({"path": "a.txt", "content": "kept"})
    read = json.dumps({"path": "a.txt"})
    llm = AsyncMock(
        side_effect=[
            make_stream(make_tool_chunk(("c1", "write_file", write))),
            make_stream(make_stream_chunk("saved")),
            make_stream(make_tool_chunk(("c2", "read_file", read))),
            make_stream(make_stream_chunk("read")),
        ]
    )
    async with SandboxManager(local) as manager:
        config = CodeExecutionConfig(manager=manager)
        session = ChatSession(Agent(name="a", model=MODEL, code_execution=config))
        conversation = await session.create()
        with patch("litellm.acompletion", new=llm):
            await session.send(conversation.id, "save")
            await session.send(conversation.id, "load")
        async with manager.use(conversation.id) as sandbox:
            assert await sandbox.read_file("a.txt") == "kept"

    assert llm.call_args.kwargs["messages"][-1]["content"] == "kept"
    assert not sandbox.root.exists()


async def test_deleting_a_chat_closes_its_sandbox():
    manager = SandboxManager(local)
    config = CodeExecutionConfig(manager=manager)
    session = ChatSession(Agent(name="a", model=MODEL, code_execution=config))
    conversation = await session.create()
    async with manager.use(conversation.id) as sandbox:
        await sandbox.start()

    await session.delete(conversation.id)

    assert not sandbox.root.exists()
    await manager.close_all()


async def test_manager_closes_only_idle_sandboxes():
    manager = SandboxManager(local, idle_timeout=0)
    async with manager.use("busy") as busy:
        await busy.start()
        await manager.reap()
        assert busy.root.exists()
    await manager.reap()

    assert not busy.root.exists()
    await manager.close_all()


async def test_code_skill_can_use_a_sandbox(box):
    skill = CodeExecutionSkill(sandbox=box)

    assert (await skill.execute("print('boxed')")).strip() == "boxed"
    with pytest.raises(SkillError, match="timed out"):
        await CodeExecutionSkill(0.5, sandbox=box).execute("import time; time.sleep(30)")


# --- docker ------------------------------------------------------------


async def test_docker_never_falls_back_to_the_host():
    broken = patch("deepcrew.sandbox.docker.run_process", new=AsyncMock(side_effect=OSError))
    with broken, pytest.raises(SandboxError, match="not available"):
        await DockerSandbox().run_python("print(1)")


def test_docker_defaults_are_locked_down():
    args = DockerSandbox().run_args()

    for flag in (
        "--network=none",
        "--user=1000:1000",
        "--cap-drop=ALL",
        "--read-only",
        "--security-opt=no-new-privileges",
        "--memory=512m",
        "--pids-limit=128",
    ):
        assert flag in args
    assert "--network=bridge" in DockerSandbox(network=True).run_args()


def _docker_ready() -> bool:
    docker = shutil.which("docker")
    if not docker:
        return False
    command = [docker, "image", "inspect", "python:3.12-slim"]
    found = subprocess.run(command, capture_output=True, check=False)  # nosec B603 - fixed command
    # Windows containers cannot run this image.
    return found.returncode == 0 and sys.platform != "cygwin"


needs_docker = pytest.mark.skipif(not _docker_ready(), reason="needs Docker and python:3.12-slim")


@needs_docker
async def test_docker_isolation_for_real():
    async with DockerSandbox() as sandbox:
        who = await sandbox.run_python("import os; print(os.getuid(), os.getcwd())")
        assert who.stdout.split() == ["1000", "/workspace"]

        network = await sandbox.run_python(
            "import socket; socket.create_connection(('1.1.1.1', 53), timeout=3)"
        )
        assert not network.ok and "unreachable" in network.stderr.lower()

        root = await sandbox.exec("touch /etc/x")
        assert not root.ok and "read-only" in root.stderr.lower()

        memory = await sandbox.run_python("x = bytearray(1024 * 1024 * 1024)")
        assert not memory.ok

        slow = await sandbox.exec("sleep 30 & sleep 30", timeout=1)
        assert slow.timed_out
        assert "sleep 30" not in (await sandbox.exec("cat /proc/[0-9]*/cmdline")).stdout

        await sandbox.write_file("dir/a.txt", "héllo")
        assert await sandbox.read_file("dir/a.txt") == "héllo"
        assert await sandbox.list_files("dir") == ["a.txt"]
        with pytest.raises(SandboxError, match="network=True"):
            await sandbox.install(["six"])
        name = sandbox.name

    left = await asyncio.to_thread(
        subprocess.run,
        ["docker", "ps", "-aq", "--filter", f"name={name}"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert not left.stdout.strip()


# --- e2b ---------------------------------------------------------------


class _Exit(Exception):
    exit_code = 2


async def test_e2b_maps_the_sdk(monkeypatch):
    async def run(command, **options):
        options["on_stdout"]("from e2b\n")

        async def wait():
            if "boom" in command:
                raise _Exit
            return SimpleNamespace(exit_code=0)

        return SimpleNamespace(wait=wait, kill=AsyncMock())

    remote = SimpleNamespace(
        sandbox_id="sbx",
        commands=SimpleNamespace(run=run),
        files=AsyncMock(),
        kill=AsyncMock(),
    )
    remote.files.read.return_value = "text"
    remote.files.list.return_value = [SimpleNamespace(name="d", type=SimpleNamespace(value="dir"))]
    create = AsyncMock(return_value=remote)
    sdk = SimpleNamespace(
        AsyncSandbox=SimpleNamespace(create=create),
        CommandExitException=_Exit,
        TimeoutException=TimeoutError,
        SandboxException=RuntimeError,
    )
    monkeypatch.setitem(sys.modules, "e2b", sdk)

    async with E2BSandbox() as sandbox:
        assert (await sandbox.exec("ls")).stdout == "from e2b\n"
        assert (await sandbox.exec("boom")).exit_code == 2
        assert (await sandbox.run_python("print(1)")).ok
        assert await sandbox.read_file("a") == "text"
        assert await sandbox.list_files() == ["d/"]

    assert create.call_args.kwargs["allow_internet_access"] is False
    remote.kill.assert_awaited_once()


async def test_e2b_without_the_sdk_says_how_to_install(monkeypatch):
    monkeypatch.setitem(sys.modules, "e2b", None)

    with pytest.raises(SandboxError, match=r"deepcrew-ai\[e2b\]"):
        await E2BSandbox().run_python("print(1)")


@needs_docker
async def test_docker_runs_commands_side_by_side_and_stops_only_one():
    async with DockerSandbox() as sandbox:
        await sandbox.write_file("a.txt", "kept")
        slow = asyncio.create_task(sandbox.exec("sleep 30; echo late", timeout=60))
        other = asyncio.create_task(sandbox.exec("sleep 4; echo survived", timeout=60))
        await asyncio.sleep(1.5)
        assert await asyncio.wait_for(sandbox.read_file("a.txt"), 3) == "kept"

        slow.cancel()
        with pytest.raises(asyncio.CancelledError):
            await slow
        assert (await other).stdout.strip() == "survived"
        processes = await sandbox.exec("cat /proc/[0-9]*/cmdline 2>/dev/null | tr '\\0' ' '")
        assert "sleep 30" not in processes.stdout
        late = await sandbox.exec("sleep 30", timeout=1)
        assert late.timed_out


async def test_e2b_cancel_kills_the_remote_command():
    running = asyncio.Event()

    async def wait():
        running.set()
        await asyncio.sleep(60)

    kill = AsyncMock()
    sandbox = E2BSandbox(api_key="k")
    sandbox._remote = SimpleNamespace(
        commands=SimpleNamespace(run=AsyncMock(return_value=SimpleNamespace(wait=wait, kill=kill)))
    )
    sandbox._started = True
    sdk = SimpleNamespace(
        CommandExitException=type("Exit", (Exception,), {}),
        TimeoutException=type("Timeout", (Exception,), {}),
        SandboxException=type("Failed", (Exception,), {}),
    )
    with patch("deepcrew.sandbox.e2b._sdk", return_value=sdk):
        command = asyncio.create_task(sandbox.exec("sleep 60"))
        await running.wait()
        command.cancel()
        with pytest.raises(asyncio.CancelledError):
            await command
    kill.assert_awaited_once()


async def test_docker_starts_nothing_while_it_is_stopping_processes():
    sandbox = DockerSandbox()
    sandbox._started = True
    order = []

    async def docker(*args, **_):
        order.append("kill starts")
        await asyncio.sleep(0.05)
        order.append("kill ends")

    async def process(spec, **_):
        order.append("command")
        if "sleep 60" in spec.argv:
            await asyncio.sleep(60)
        return ExecResult()

    with (
        patch.object(sandbox, "_docker", docker),
        patch("deepcrew.sandbox.docker.run_process", process),
    ):
        first = asyncio.create_task(sandbox.exec("sleep 60"))
        await asyncio.sleep(0.01)
        first.cancel()
        await asyncio.sleep(0.01)
        await sandbox.exec("echo")
        await asyncio.gather(first, return_exceptions=True)
    assert order == ["command", "kill starts", "kill ends", "command"]
