"""Running a child process with streamed output, a time limit and clean shutdown."""

from __future__ import annotations

import asyncio
import codecs
import contextlib
import os
import signal
from collections.abc import Sequence
from dataclasses import dataclass

from deepcrew.sandbox.base import ExecResult, OutputBuffer, OutputHandler

# How long to keep reading once the process has exited: something it started in
# the background may still hold the pipes open.
_DRAIN_SECONDS = 1.0


@dataclass
class ProcessSpec:
    """What to run. ``command_line`` is interpreted by the platform shell."""

    argv: Sequence[str] = ()
    command_line: str = ""
    stdin: bytes | None = None
    cwd: str | None = None
    env: dict[str, str] | None = None


async def run_process(
    spec: ProcessSpec,
    *,
    timeout: float,
    limit: int,
    on_output: OutputHandler | None = None,
) -> ExecResult:
    """Run to completion. The process tree is killed on timeout or cancellation."""
    process = await _spawn(spec)
    out = OutputBuffer("stdout", limit, on_output)
    err = OutputBuffer("stderr", limit, on_output)
    readers = [
        asyncio.create_task(_pump(process.stdout, out)),
        asyncio.create_task(_pump(process.stderr, err)),
    ]
    timed_out = False
    try:
        await asyncio.wait_for(_feed_and_wait(process, spec.stdin), timeout)
    except TimeoutError:
        timed_out = True
    finally:
        if process.returncode is None:
            await _kill_tree(process)
        _, unfinished = await asyncio.wait(readers, timeout=_DRAIN_SECONDS)
        for reader in unfinished:
            reader.cancel()
    return ExecResult(out.text(), err.text(), process.returncode or 0, timed_out)


async def _spawn(spec: ProcessSpec) -> asyncio.subprocess.Process:
    pipe = asyncio.subprocess.PIPE
    stdin = pipe if spec.stdin is not None else asyncio.subprocess.DEVNULL
    # A new session lets the whole process group be killed on POSIX.
    options = {
        "stdin": stdin,
        "stdout": pipe,
        "stderr": pipe,
        "cwd": spec.cwd,
        "env": spec.env,
        "start_new_session": os.name != "nt",
    }
    if spec.command_line:
        return await asyncio.create_subprocess_shell(spec.command_line, **options)  # type: ignore[arg-type]
    return await asyncio.create_subprocess_exec(*spec.argv, **options)  # type: ignore[arg-type]


async def _feed_and_wait(process: asyncio.subprocess.Process, stdin: bytes | None) -> None:
    if stdin is not None and process.stdin:
        with contextlib.suppress(ConnectionError):  # exited without reading it all
            process.stdin.write(stdin)
            await process.stdin.drain()
        process.stdin.close()
    await process.wait()


async def _pump(stream: asyncio.StreamReader | None, buffer: OutputBuffer) -> None:
    if stream is None:
        return
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    while chunk := await stream.read(4096):
        buffer.add(decoder.decode(chunk).replace("\r\n", "\n"))
    buffer.add(decoder.decode(b"", final=True))


async def _kill_tree(process: asyncio.subprocess.Process) -> None:
    with contextlib.suppress(ProcessLookupError):
        if os.name == "nt":
            killer = await asyncio.create_subprocess_exec(
                "taskkill",
                "/T",
                "/F",
                "/PID",
                str(process.pid),
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await killer.wait()
        else:
            # POSIX only; this branch never runs on Windows.
            # pylint: disable-next=no-member
            os.killpg(process.pid, signal.SIGKILL)  # type: ignore[attr-defined,unused-ignore]
    await process.wait()
