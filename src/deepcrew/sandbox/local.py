"""Running code directly on this machine, in its own virtual environment."""

from __future__ import annotations

import asyncio
import os
import shutil
import sys
import tempfile
import venv
from pathlib import Path

from deepcrew.exceptions import SandboxError
from deepcrew.sandbox.base import INSTALL_TIMEOUT, ExecResult, OutputHandler, Sandbox
from deepcrew.sandbox.process import ProcessSpec, run_process

# The only host variables a child sees, so API keys are never inherited.
_PASSED_THROUGH = ("PATH", "PATHEXT", "SYSTEMROOT", "SYSTEMDRIVE", "COMSPEC", "LANG", "LC_ALL")


class LocalSandbox(Sandbox):
    """
    A scratch folder and virtual environment on the host.

    **This is not a security boundary.** Code run here can read and change
    anything your user account can, including over the network. It exists for
    trusted code and development, and requires ``allow_unsafe=True``. Use
    :class:`~deepcrew.DockerSandbox` or :class:`~deepcrew.E2BSandbox` otherwise.
    """

    kind = "local"

    def __init__(
        self,
        *,
        allow_unsafe: bool = False,
        root: str | Path | None = None,
        timeout: float = 60.0,
        max_output_chars: int = 30_000,
    ) -> None:
        if not allow_unsafe:
            raise SandboxError(
                "LocalSandbox runs code on this machine with no isolation. "
                "Pass allow_unsafe=True only if you trust the code."
            )
        super().__init__(timeout=timeout, max_output_chars=max_output_chars)
        self._given_root = Path(root) if root else None
        self.root = self._given_root or Path()

    @property
    def _bin(self) -> Path:
        return self.root / ".venv" / ("Scripts" if os.name == "nt" else "bin")

    async def _start(self) -> None:
        await asyncio.to_thread(self._create)

    def _create(self) -> None:
        if self._given_root:
            self._given_root.mkdir(parents=True, exist_ok=True)
        root = self._given_root or Path(tempfile.mkdtemp(prefix="deepcrew-"))
        self.root = root.resolve()
        if not (self.root / ".venv").exists():
            venv.create(self.root / ".venv", with_pip=True, symlinks=os.name != "nt")

    async def _close(self) -> None:
        if self._given_root is None:
            await asyncio.to_thread(shutil.rmtree, self.root, True)

    def _env(self) -> dict[str, str]:
        env = {k: os.environ[k] for k in _PASSED_THROUGH if k in os.environ}
        env["PATH"] = f"{self._bin}{os.pathsep}{env.get('PATH', '')}"
        for name in ("HOME", "USERPROFILE", "TMP", "TEMP", "TMPDIR"):
            env[name] = str(self.root)
        env["PYTHONIOENCODING"] = "utf-8"
        return env

    def _python(self) -> str:
        return str(self._bin / Path(sys.executable).name)

    async def _run(
        self, spec: ProcessSpec, timeout: float, on_output: OutputHandler | None
    ) -> ExecResult:
        spec.cwd, spec.env = str(self.root), self._env()
        return await run_process(
            spec, timeout=timeout, limit=self.max_output_chars, on_output=on_output
        )

    async def _exec(
        self, command: str, timeout: float, on_output: OutputHandler | None
    ) -> ExecResult:
        return await self._run(ProcessSpec(command_line=command), timeout, on_output)

    async def _run_python(
        self, code: str, timeout: float, on_output: OutputHandler | None
    ) -> ExecResult:
        spec = ProcessSpec(argv=[self._python(), "-u", "-"], stdin=code.encode())
        return await self._run(spec, timeout, on_output)

    async def _install(self, packages: list[str], on_output: OutputHandler | None) -> ExecResult:
        spec = ProcessSpec(argv=[self._python(), "-m", "pip", "install", *packages])
        return await self._run(spec, INSTALL_TIMEOUT, on_output)

    def _resolve(self, path: str) -> Path:
        # Also follows links, which the textual check cannot see.
        target = (self.root / path).resolve()
        if not target.is_relative_to(self.root):
            raise SandboxError(f"Path {path!r} leads outside the workspace.")
        return target

    async def _write_file(self, path: str, content: str) -> None:
        target = self._resolve(path)
        await asyncio.to_thread(target.parent.mkdir, parents=True, exist_ok=True)
        await asyncio.to_thread(target.write_text, content, encoding="utf-8")

    async def _read_file(self, path: str) -> str:
        target = self._resolve(path)
        if not target.is_file():
            raise SandboxError(f"No file {path!r}.")
        return await asyncio.to_thread(target.read_text, encoding="utf-8", errors="replace")

    async def _list_files(self, path: str) -> list[str]:
        folder = self._resolve(path)
        if not folder.is_dir():
            raise SandboxError(f"No folder {path!r}.")
        return [
            f"{entry.name}/" if entry.is_dir() else entry.name
            for entry in folder.iterdir()
            if entry.name != ".venv"
        ]
