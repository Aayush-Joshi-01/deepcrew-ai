"""Running code in a hosted E2B sandbox (the ``e2b`` extra)."""

from __future__ import annotations

import asyncio
import shlex
import uuid
from functools import partial
from typing import Any

from deepcrew.exceptions import SandboxError
from deepcrew.sandbox.base import (
    INSTALL_TIMEOUT,
    ExecResult,
    OutputBuffer,
    OutputHandler,
    Sandbox,
)

WORKSPACE = "/home/user/workspace"
_SNIPPETS = ".snippets"


def _sdk() -> Any:
    try:
        import e2b  # pylint: disable=import-outside-toplevel  # optional dependency
    except ImportError as exc:
        raise SandboxError("E2BSandbox needs: pip install deepcrew-ai[e2b]") from exc
    return e2b


class E2BSandbox(Sandbox):
    """
    A microVM hosted by E2B. Needs ``E2B_API_KEY`` or ``api_key``.

    Internet access is off unless ``network=True``. ``lifetime`` is how long
    E2B keeps the machine before removing it on its own, in seconds.
    """

    kind = "e2b"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        template: str | None = None,
        network: bool = False,
        lifetime: int = 900,
        timeout: float = 60.0,
        max_output_chars: int = 30_000,
    ) -> None:
        super().__init__(timeout=timeout, max_output_chars=max_output_chars)
        self._auth: dict[str, Any] = {"api_key": api_key} if api_key else {}
        self.template = template
        self.network = network
        self.lifetime = lifetime
        self.sandbox_id: str | None = None
        self._owned = True
        self._remote: Any = None

    @classmethod
    def attach(
        cls, sandbox_id: str, *, api_key: str | None = None, timeout: float = 60.0
    ) -> E2BSandbox:
        """Use an existing E2B sandbox; :meth:`close` leaves it running."""
        sandbox = cls(api_key=api_key, timeout=timeout)
        sandbox.sandbox_id = sandbox_id
        sandbox._owned = False
        return sandbox

    async def _start(self) -> None:
        sdk = _sdk()
        try:
            if self._owned:
                self._remote = await sdk.AsyncSandbox.create(
                    template=self.template,
                    timeout=self.lifetime,
                    allow_internet_access=self.network,
                    **self._auth,
                )
                self.sandbox_id = self._remote.sandbox_id
            else:
                self._remote = await sdk.AsyncSandbox.connect(self.sandbox_id, **self._auth)
            await self._remote.files.make_dir(WORKSPACE)
        except sdk.SandboxException as exc:
            raise SandboxError(f"E2B sandbox failed to start: {exc}") from exc

    async def _close(self) -> None:
        if self._owned and self._remote is not None:
            await self._remote.kill()
        self._remote = None

    async def _exec(
        self, command: str, timeout: float, on_output: OutputHandler | None
    ) -> ExecResult:
        sdk = _sdk()
        out = OutputBuffer("stdout", self.max_output_chars, on_output)
        err = OutputBuffer("stderr", self.max_output_chars, on_output)
        exit_code, timed_out = 0, False
        try:
            handle = await self._remote.commands.run(
                command,
                background=True,  # gives a handle, so a cancelled command can be killed
                cwd=WORKSPACE,
                timeout=timeout,
                on_stdout=out.add,
                on_stderr=err.add,
                retain_output=False,
            )
            try:
                exit_code = (await handle.wait()).exit_code
            except asyncio.CancelledError:
                await asyncio.shield(handle.kill())
                raise
        except sdk.CommandExitException as exc:  # any non-zero exit
            exit_code = exc.exit_code
        except sdk.TimeoutException:
            exit_code, timed_out = 124, True
        except sdk.SandboxException as exc:
            raise SandboxError(f"E2B command failed: {exc}") from exc
        return ExecResult(out.text(), err.text(), exit_code, timed_out)

    async def _run_python(
        self, code: str, timeout: float, on_output: OutputHandler | None
    ) -> ExecResult:
        script = f"{WORKSPACE}/{_SNIPPETS}/{uuid.uuid4().hex}.py"
        await self._call(self._remote.files.write, script, code)
        return await self._exec(f"python3 -u {script}", timeout, on_output)

    async def _install(self, packages: list[str], on_output: OutputHandler | None) -> ExecResult:
        if not self.network:
            raise SandboxError("Installing packages needs E2BSandbox(network=True).")
        quoted = " ".join(shlex.quote(p) for p in packages)
        return await self._exec(f"python3 -m pip install {quoted}", INSTALL_TIMEOUT, on_output)

    async def _call(self, method: Any, *args: Any) -> Any:
        sdk = _sdk()
        try:
            return await method(*args)
        except sdk.SandboxException as exc:
            raise SandboxError(f"E2B request failed: {exc}") from exc

    async def _write_file(self, path: str, content: str) -> None:
        await self._call(self._remote.files.write, f"{WORKSPACE}/{path}", content)

    async def _read_file(self, path: str) -> str:
        return await self._call(self._remote.files.read, f"{WORKSPACE}/{path}")

    async def _list_files(self, path: str) -> list[str]:
        listing = partial(self._remote.files.list, f"{WORKSPACE}/{path}")
        entries = await self._call(listing)
        return [
            f"{e.name}/" if str(getattr(e.type, "value", e.type)) == "dir" else e.name
            for e in entries
            if e.name != _SNIPPETS
        ]
