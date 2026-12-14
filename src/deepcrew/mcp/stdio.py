"""MCP over a subprocess's stdin and stdout."""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any

from deepcrew.exceptions import MCPError
from deepcrew.logging_config import get_logger
from deepcrew.mcp.base import INITIALIZE_PARAMS, JSONRPCClient

log = get_logger("mcp.stdio")


class StdioMCP(JSONRPCClient):
    """
    MCP client that spawns a subprocess and communicates via JSON-RPC over
    stdin/stdout (the stdio transport defined by the MCP specification).

    Parameters
    ----------
    command:
        Executable to run, e.g. ``"npx"`` or ``"python"``.
    args:
        Command-line arguments passed to the executable.
    env:
        Extra environment variables merged with the current process environment.

    Example
    -------
    ::

        async with StdioMCP("npx", ["-y", "@modelcontextprotocol/server-filesystem", "."]) as mcp:
            tools = await mcp.list_tools()
    """

    def __init__(
        self,
        command: str,
        args: list[str] | None = None,
        env: dict[str, str] | None = None,
    ) -> None:
        self.command = command
        self.args: list[str] = args or []
        self.env = env
        self._proc: asyncio.subprocess.Process | None = None
        self._lock = asyncio.Lock()

    async def connect(self) -> None:
        log.info("StdioMCP connecting: %s %s", self.command, self.args)
        merged_env = {**os.environ, **(self.env or {})}
        self._proc = await asyncio.create_subprocess_exec(
            self.command,
            *self.args,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=merged_env,
        )
        await self._handshake()

    async def _exchange(self, message: dict[str, Any]) -> dict[str, Any]:
        if self._proc is None or self._proc.stdin is None or self._proc.stdout is None:
            raise MCPError("StdioMCP is not connected. Call connect() first.")

        line = json.dumps(message) + "\n"

        async with self._lock:
            self._proc.stdin.write(line.encode())
            await self._proc.stdin.drain()
            raw = await self._proc.stdout.readline()

        if not raw:
            raise MCPError("StdioMCP subprocess closed its stdout unexpectedly")

        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            raise MCPError(f"StdioMCP returned non-JSON: {raw!r}") from exc

    async def _notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise MCPError("StdioMCP is not connected.")
        msg: dict[str, Any] = {"jsonrpc": "2.0", "method": method, "params": params or {}}
        self._proc.stdin.write((json.dumps(msg) + "\n").encode())
        await self._proc.stdin.drain()

    async def _handshake(self) -> None:
        await self._rpc("initialize", INITIALIZE_PARAMS)
        await self._notify("notifications/initialized")

    async def close(self) -> None:
        if self._proc:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
                await asyncio.wait_for(self._proc.wait(), timeout=5.0)
            except Exception:  # pylint: disable=broad-exception-caught  # kill it
                self._proc.kill()
            finally:
                self._proc = None
