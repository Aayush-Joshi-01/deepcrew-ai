"""Running code in a locked-down Docker container, driven through the ``docker`` CLI."""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass

from deepcrew.exceptions import SandboxError
from deepcrew.logging_config import get_logger
from deepcrew.sandbox.base import INSTALL_TIMEOUT, ExecResult, OutputHandler, Sandbox
from deepcrew.sandbox.process import ProcessSpec, run_process

log = get_logger("sandbox.docker")

WORKSPACE = "/workspace"
_KILLED = (124, 137)
_MANAGEMENT_TIMEOUT = 600.0  # long enough to pull an image on first use
# Runs as PID 1, which ``kill -9 -1`` cannot signal, and reaps what commands leave behind.
_IDLE = "while :; do sleep 3600 & wait $!; done"
# Records the pid so one command can be stopped while others run. ``timeout`` replaces
# the shell and leads its own process group, so the pid also names the group.
_TRACKED = 'echo $$ > "/tmp/.deepcrew-$1"; shift; exec timeout --signal=KILL "$@"'
_KILL_GROUP = 'kill -s KILL -- "-$(cat "/tmp/.deepcrew-$1")"'


@dataclass
class DockerLimits:
    """What the container may use."""

    memory: str = "512m"
    cpus: float = 1.0
    pids: int = 128
    user: str = "1000:1000"


class DockerSandbox(Sandbox):
    """
    A container per sandbox, with its own workspace volume.

    By default it has no network, runs as a non-root user on a read-only root
    filesystem with all capabilities dropped, and is limited in memory, CPU and
    process count. Nothing from the host is mounted. ``network=True`` allows
    outbound access, which ``install`` needs.
    """

    kind = "docker"

    def __init__(
        self,
        image: str = "python:3.12-slim",
        *,
        network: bool = False,
        limits: DockerLimits | None = None,
        timeout: float = 60.0,
        max_output_chars: int = 30_000,
    ) -> None:
        super().__init__(timeout=timeout, max_output_chars=max_output_chars)
        self.image = image
        self.network = network
        self.limits = limits or DockerLimits()
        self.name = f"deepcrew-{uuid.uuid4().hex[:12]}"
        self._owned = True
        self._running = 0
        # Held while stopping processes, so no command starts in the middle of it.
        self._gate = asyncio.Lock()

    @classmethod
    def attach(cls, container: str, *, timeout: float = 60.0) -> DockerSandbox:
        """Use a running container you manage; :meth:`close` leaves it alone."""
        sandbox = cls(timeout=timeout)
        sandbox.name = container
        sandbox._owned = False
        return sandbox

    @property
    def _volume(self) -> str:
        return f"{self.name}-workspace"

    def run_args(self) -> list[str]:
        """The ``docker run`` arguments that define the isolation."""
        limits = self.limits
        return [
            "run",
            "--detach",
            f"--name={self.name}",
            f"--network={'bridge' if self.network else 'none'}",
            f"--user={limits.user}",
            f"--memory={limits.memory}",
            f"--memory-swap={limits.memory}",
            f"--cpus={limits.cpus}",
            f"--pids-limit={limits.pids}",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--read-only",
            "--tmpfs=/tmp",
            f"--volume={self._volume}:{WORKSPACE}",
            f"--workdir={WORKSPACE}",
            f"--env=HOME={WORKSPACE}",
            f"--env=PYTHONUSERBASE={WORKSPACE}/.local",
            "--env=PYTHONUNBUFFERED=1",
            self.image,
            "sh",
            "-c",
            _IDLE,
        ]

    async def _docker(self, *args: str, stdin: bytes | None = None) -> ExecResult:
        """A management command; raises if Docker reports a failure."""
        try:
            result = await run_process(
                ProcessSpec(argv=["docker", *args], stdin=stdin),
                timeout=_MANAGEMENT_TIMEOUT,
                limit=self.max_output_chars,
            )
        except OSError as exc:
            raise SandboxError("The docker command is not available.") from exc
        if not result.ok:
            raise SandboxError(f"docker {args[0]} failed: {result.stderr.strip()[:500]}")
        return result

    async def _start(self) -> None:
        if not self._owned:
            await self._docker("inspect", "--format={{.State.Running}}", self.name)
            return
        try:
            # A new volume belongs to root; hand it to the sandbox user first. It must
            # not stay empty, or Docker resets the ownership on the next mount.
            await self._docker(
                "run",
                "--rm",
                "--network=none",
                "--user=0",
                f"--volume={self._volume}:{WORKSPACE}",
                self.image,
                "sh",
                "-c",
                f'mkdir -p {WORKSPACE}/.local && chown -R "$1" {WORKSPACE}',
                "sh",
                self.limits.user,
            )
            await self._docker(*self.run_args())
        except BaseException:
            await self._remove()
            raise
        log.debug("sandbox started", container=self.name, image=self.image)

    async def _close(self) -> None:
        if self._owned:
            await self._remove()

    async def _remove(self) -> None:
        for args in (("rm", "--force", self.name), ("volume", "rm", "--force", self._volume)):
            try:
                await self._docker(*args)
            except SandboxError:
                log.warning("sandbox cleanup failed", container=self.name, exc_info=True)

    async def _in_container(
        self,
        argv: list[str],
        timeout: float,
        on_output: OutputHandler | None,
        stdin: bytes | None = None,
    ) -> ExecResult:
        interactive = ["--interactive"] if stdin is not None else []
        # The limit is enforced inside: killing the docker client would leave it running.
        token = uuid.uuid4().hex[:12]
        command = ["docker", "exec", *interactive, self.name]
        command += ["sh", "-c", _TRACKED, "sh", token, str(timeout), *argv]
        async with self._gate:
            self._running += 1
        started = time.monotonic()
        finished = False
        try:
            result = await run_process(
                ProcessSpec(argv=command, stdin=stdin),
                timeout=timeout + 10,
                limit=self.max_output_chars,
                on_output=on_output,
            )
            result.timed_out = result.timed_out or (
                result.exit_code in _KILLED and time.monotonic() - started >= timeout
            )
            finished = not result.timed_out
        finally:
            try:
                if not finished:
                    await asyncio.shield(self._kill(token))
            finally:
                self._running -= 1
        return result

    async def _kill(self, token: str) -> None:
        """
        Stop what a timed-out or cancelled command left behind.

        Alone, everything goes, including processes that left the command's group.
        While others run, only its group does.
        """
        async with self._gate:
            script = ["kill -9 -1"] if self._running == 1 else [_KILL_GROUP, "sh", token]
            try:
                await self._docker("exec", self.name, "sh", "-c", *script)
            except SandboxError:
                log.debug("nothing left to kill", container=self.name)

    async def _exec(
        self, command: str, timeout: float, on_output: OutputHandler | None
    ) -> ExecResult:
        return await self._in_container(["sh", "-c", command], timeout, on_output)

    async def _run_python(
        self, code: str, timeout: float, on_output: OutputHandler | None
    ) -> ExecResult:
        return await self._in_container(["python", "-"], timeout, on_output, code.encode())

    async def _install(self, packages: list[str], on_output: OutputHandler | None) -> ExecResult:
        if not self.network:
            raise SandboxError("Installing packages needs DockerSandbox(network=True).")
        argv = ["python", "-m", "pip", "install", "--user", *packages]
        return await self._in_container(argv, INSTALL_TIMEOUT, on_output)

    async def _shell(self, script: str, path: str, stdin: bytes | None = None) -> ExecResult:
        # The path is passed as $1, never spliced into the script.
        argv = ["sh", "-c", script, "sh", path]
        result = await self._in_container(argv, self.timeout, None, stdin)
        if not result.ok:
            raise SandboxError(result.stderr.strip()[:500] or f"Cannot access {path!r}.")
        return result

    async def _write_file(self, path: str, content: str) -> None:
        script = 'mkdir -p -- "$(dirname -- "$1")" && cat > "./$1"'
        await self._shell(script, path, content.encode())

    async def _read_file(self, path: str) -> str:
        return (await self._shell('cat -- "$1"', path)).stdout

    async def _list_files(self, path: str) -> list[str]:
        result = await self._shell('ls -1Ap -- "$1"', path)
        return [name for name in result.stdout.splitlines() if name != ".local/"]
