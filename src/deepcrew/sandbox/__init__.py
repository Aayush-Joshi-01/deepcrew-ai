"""Sandboxes: places for an agent to run code."""

from __future__ import annotations

from deepcrew.sandbox.base import ExecResult, Sandbox
from deepcrew.sandbox.docker import DockerLimits, DockerSandbox
from deepcrew.sandbox.e2b import E2BSandbox
from deepcrew.sandbox.local import LocalSandbox
from deepcrew.sandbox.manager import SandboxManager
from deepcrew.sandbox.tools import CodeExecutionConfig, code_tools

__all__ = [
    "CodeExecutionConfig",
    "DockerLimits",
    "DockerSandbox",
    "E2BSandbox",
    "ExecResult",
    "LocalSandbox",
    "Sandbox",
    "SandboxManager",
    "code_tools",
]
