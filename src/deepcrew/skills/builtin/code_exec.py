"""Running a snippet of Python."""

from __future__ import annotations

import asyncio
import os
import re
import subprocess  # nosec B404  # running code is this skill's purpose
import sys
from typing import Any

from deepcrew.exceptions import SandboxError, SkillError
from deepcrew.sandbox.base import Sandbox
from deepcrew.skills.base import Skill

_SECRET_ENV = re.compile(r"KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|AUTH", re.IGNORECASE)


class CodeExecutionSkill(Skill):
    """
    Execute Python code and return stdout/stderr.

    Without a ``sandbox`` the code runs in a subprocess on this machine, which
    is not a security boundary. Pass a ``DockerSandbox`` or ``E2BSandbox`` to
    isolate it.
    """

    name = "code_exec"
    description = "Execute a snippet of Python code and return the output."
    # Class-level default satisfying the Skill instance annotation (shared, never mutated)
    parameters: dict[str, Any] = {  # noqa: RUF012
        "type": "object",
        "properties": {
            "code": {"type": "string", "description": "The Python code to execute"},
            "language": {
                "type": "string",
                "description": "Programming language (only 'python' supported)",
                "default": "python",
            },
        },
        "required": ["code"],
    }

    def __init__(self, timeout: float = 10.0, *, sandbox: Sandbox | None = None) -> None:
        self._timeout = timeout
        self._sandbox = sandbox

    async def execute(self, code: str, language: str = "python", **_: Any) -> str:  # type: ignore[override]  # pylint: disable=arguments-differ
        if language.lower() != "python":
            raise SkillError(f"CodeExecutionSkill only supports 'python', got {language!r}")

        if self._sandbox is not None:
            return await self._execute_in_sandbox(code, self._sandbox)

        # Isolated mode (-I) ignores PYTHON* env vars and the cwd; the child also never
        # inherits credentials, so generated code cannot read API keys from the environment.
        env = {k: v for k, v in os.environ.items() if not _SECRET_ENV.search(k)}
        try:
            proc = await asyncio.to_thread(
                subprocess.run,
                [sys.executable, "-I", "-c", code],
                capture_output=True,
                text=True,
                timeout=self._timeout,
                env=env,
            )
            output = proc.stdout
            if proc.stderr:
                output += f"\n[stderr]\n{proc.stderr}"
            return output or "(no output)"
        except subprocess.TimeoutExpired as exc:
            raise SkillError(f"Code execution timed out after {self._timeout}s") from exc
        except Exception as exc:
            raise SkillError(f"Code execution failed: {exc}") from exc

    async def _execute_in_sandbox(self, code: str, sandbox: Sandbox) -> str:
        try:
            result = await sandbox.run_python(code, timeout=self._timeout)
        except SandboxError as exc:
            raise SkillError(f"Code execution failed: {exc}") from exc
        if result.timed_out:
            raise SkillError(f"Code execution timed out after {self._timeout}s")
        return result.render()
