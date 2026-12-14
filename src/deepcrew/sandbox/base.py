"""The interface every sandbox offers, whatever isolates it."""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Literal, Self

from deepcrew.exceptions import SandboxError

Stream = Literal["stdout", "stderr"]
OutputHandler = Callable[[Stream, str], None]

INSTALL_TIMEOUT = 300.0


@dataclass
class ExecResult:
    """What one command or snippet did."""

    stdout: str = ""
    stderr: str = ""
    exit_code: int = 0
    timed_out: bool = False

    @property
    def ok(self) -> bool:
        """Finished in time with exit code 0."""
        return self.exit_code == 0 and not self.timed_out

    def render(self) -> str:
        """As text for the model."""
        parts = [self.stdout] if self.stdout else []
        if self.stderr:
            parts.append(f"[stderr]\n{self.stderr}")
        if self.timed_out:
            parts.append("[timed out]")
        elif self.exit_code:
            parts.append(f"[exit code {self.exit_code}]")
        return "\n".join(parts) or "(no output)"


class OutputBuffer:
    """Collects one stream up to a limit, passing each chunk on as it arrives."""

    def __init__(self, stream: Stream, limit: int, on_output: OutputHandler | None) -> None:
        self._stream: Stream = stream
        self._left = limit
        self._on_output = on_output
        self._parts: list[str] = []
        self._truncated = False

    def add(self, text: str) -> None:
        """Keep what still fits; the rest is dropped."""
        kept = text[: self._left]
        self._left -= len(kept)
        self._truncated = self._truncated or len(kept) < len(text)
        if kept:
            self._parts.append(kept)
            if self._on_output:
                self._on_output(self._stream, kept)

    def text(self) -> str:
        """Everything kept, noting if anything was dropped."""
        return "".join(self._parts) + ("\n[output truncated]" if self._truncated else "")


def workspace_path(path: str) -> str:
    """A path relative to the workspace, or SandboxError if it would leave it."""
    normalised = PurePosixPath(path.replace("\\", "/"))
    if normalised.is_absolute() or ".." in normalised.parts or ":" in path or "\0" in path:
        raise SandboxError(f"Path {path!r} must be relative and stay inside the workspace.")
    return str(normalised)


def check_packages(packages: list[str]) -> list[str]:
    """Refuse anything that pip would read as an option."""
    if not packages or any(not p.strip() or p.lstrip().startswith("-") for p in packages):
        raise SandboxError("Give package names or version specifiers, not pip options.")
    return packages


class Sandbox(ABC):
    """
    A workspace where code runs. Started on first use; call :meth:`close` when done.

    A sandbox that cannot provide its isolation raises ``SandboxError``. It
    never falls back to a weaker one.
    """

    kind: str = "sandbox"

    def __init__(self, *, timeout: float = 60.0, max_output_chars: int = 30_000) -> None:
        self.timeout = timeout
        self.max_output_chars = max_output_chars
        self._started = False
        self._starting = asyncio.Lock()

    async def start(self) -> None:
        """Create the environment. Safe to call more than once."""
        async with self._starting:
            if not self._started:
                await self._start()
                self._started = True

    async def close(self) -> None:
        """Release the environment."""
        async with self._starting:
            if self._started:
                self._started = False
                await self._close()

    async def __aenter__(self) -> Self:
        await self.start()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    async def exec(
        self,
        command: str,
        *,
        timeout: float | None = None,
        on_output: OutputHandler | None = None,
    ) -> ExecResult:
        """Run a shell command in the workspace."""
        await self.start()
        return await self._exec(command, timeout or self.timeout, on_output)

    async def run_python(
        self,
        code: str,
        *,
        timeout: float | None = None,
        on_output: OutputHandler | None = None,
    ) -> ExecResult:
        """Run Python source with the workspace as the current directory."""
        await self.start()
        return await self._run_python(code, timeout or self.timeout, on_output)

    async def install(
        self, packages: list[str], *, on_output: OutputHandler | None = None
    ) -> ExecResult:
        """``pip install`` into the sandbox. Needs network access."""
        check_packages(packages)
        await self.start()
        return await self._install(packages, on_output)

    async def write_file(self, path: str, content: str) -> None:
        """Create or replace a text file, making parent folders."""
        path = workspace_path(path)
        await self.start()
        await self._write_file(path, content)

    async def read_file(self, path: str) -> str:
        """The contents of a text file."""
        path = workspace_path(path)
        await self.start()
        return await self._read_file(path)

    async def list_files(self, path: str = ".") -> list[str]:
        """Names in a folder; folders end with ``/``."""
        path = workspace_path(path)
        await self.start()
        return sorted(await self._list_files(path))

    @abstractmethod
    async def _start(self) -> None: ...

    @abstractmethod
    async def _close(self) -> None: ...

    @abstractmethod
    async def _exec(
        self, command: str, timeout: float, on_output: OutputHandler | None
    ) -> ExecResult: ...

    @abstractmethod
    async def _run_python(
        self, code: str, timeout: float, on_output: OutputHandler | None
    ) -> ExecResult: ...

    @abstractmethod
    async def _install(
        self, packages: list[str], on_output: OutputHandler | None
    ) -> ExecResult: ...

    @abstractmethod
    async def _write_file(self, path: str, content: str) -> None: ...

    @abstractmethod
    async def _read_file(self, path: str) -> str: ...

    @abstractmethod
    async def _list_files(self, path: str) -> list[str]: ...
