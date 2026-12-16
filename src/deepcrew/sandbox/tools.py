"""Giving an agent a sandbox: configuration and the tools the model sees."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

from deepcrew.logging_config import elapsed_ms, get_logger
from deepcrew.sandbox.base import ExecResult, OutputHandler, Sandbox, Stream
from deepcrew.sandbox.docker import DockerSandbox
from deepcrew.sandbox.manager import SandboxManager
from deepcrew.tool_context import get_tool_context
from deepcrew.tools import fn_to_tool_def
from deepcrew.types import EventType, ToolDef

log = get_logger("sandbox")

_Lease = Callable[[], AbstractAsyncContextManager[Sandbox]]


@dataclass
class CodeExecutionConfig:
    """
    How an agent may run code. ``Agent(code_execution=CodeExecutionConfig())``.

    The sandbox's lifetime follows from what is set:

    - ``sandbox``: use this existing one; the agent never closes it.
    - ``manager``: one per ``session_key``, kept between runs
      (``ChatSession`` uses the conversation id).
    - neither: a new one from ``factory`` for each run, closed when it ends.

    Use ``AgentHooks.approve_tool`` to require approval before code runs.
    """

    factory: Callable[[], Sandbox] = field(default=DockerSandbox)
    sandbox: Sandbox | None = None
    manager: SandboxManager | None = None
    session_key: str = "default"


async def _observed(
    sandbox: Sandbox, what: str, run: Callable[[OutputHandler], Awaitable[ExecResult]]
) -> str:
    """Run something, reporting its start, output and exit on the event stream."""
    context = get_tool_context()

    def emit(event: EventType, data: dict[str, object]) -> None:
        if context:
            context.emit({"sandbox": sandbox.kind, **data}, event)

    def on_output(stream: Stream, text: str) -> None:
        emit(EventType.SANDBOX_OUTPUT, {"stream": stream, "chunk": text})

    emit(EventType.SANDBOX_START, {"command": what})
    log.info("sandbox run", event=EventType.SANDBOX_START.value, sandbox=sandbox.kind)
    started = time.perf_counter()
    result = await run(on_output)
    outcome: dict[str, Any] = {
        "exit_code": result.exit_code,
        "timed_out": result.timed_out,
        "duration_ms": elapsed_ms(started),
    }
    emit(EventType.SANDBOX_EXIT, outcome)
    log.info("sandbox exit", event=EventType.SANDBOX_EXIT.value, **outcome)
    return result.render()


def _timeout() -> float | None:
    context = get_tool_context()
    return context.timeout if context else None


def _tool_defs(lease: _Lease) -> list[ToolDef]:
    async def run_python(code: str) -> str:
        """
        Run Python code in the sandbox and return what it prints.

        code: complete Python source
        """
        async with lease() as sandbox:
            return await _observed(
                sandbox,
                "python",
                lambda out: sandbox.run_python(code, timeout=_timeout(), on_output=out),
            )

    async def run_command(command: str) -> str:
        """
        Run a shell command in the sandbox workspace.

        command: the command line
        """
        async with lease() as sandbox:
            return await _observed(
                sandbox,
                command,
                lambda out: sandbox.exec(command, timeout=_timeout(), on_output=out),
            )

    async def install_packages(packages: list[str]) -> str:
        """
        Install Python packages in the sandbox with pip.

        packages: names or version specifiers
        """
        async with lease() as sandbox:
            what = f"pip install {' '.join(packages)}"
            return await _observed(
                sandbox, what, lambda out: sandbox.install(packages, on_output=out)
            )

    async def write_file(path: str, content: str) -> str:
        """
        Create or replace a file in the sandbox workspace.

        path: relative to the workspace
        content: the complete file
        """
        async with lease() as sandbox:
            await sandbox.write_file(path, content)
        return f"Wrote {len(content)} characters to {path}."

    async def read_file(path: str) -> str:
        """
        Read a text file from the sandbox workspace.

        path: relative to the workspace
        """
        async with lease() as sandbox:
            return await sandbox.read_file(path)

    async def list_files(path: str = ".") -> str:
        """
        List a folder in the sandbox workspace.

        path: relative to the workspace
        """
        async with lease() as sandbox:
            return "\n".join(await sandbox.list_files(path)) or "(empty)"

    functions = (run_python, run_command, install_packages, write_file, read_file, list_files)
    return [fn_to_tool_def(fn) for fn in functions]


@asynccontextmanager
async def code_tools(config: CodeExecutionConfig | None) -> AsyncIterator[list[ToolDef]]:
    """The sandbox tools for one run; nothing without a config."""
    if config is None:
        yield []
        return
    if config.manager and config.sandbox is None:
        manager = config.manager
        yield _tool_defs(lambda: manager.use(config.session_key))
        return

    # Nothing is started until a tool is called, so a run that never does costs nothing.
    sandbox = config.sandbox or config.factory()

    @asynccontextmanager
    async def lease() -> AsyncIterator[Sandbox]:
        yield sandbox

    try:
        yield _tool_defs(lease)
    finally:
        if config.sandbox is None:
            await sandbox.close()
