"""What the MCP transports share."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import Any

from deepcrew.exceptions import MCPError
from deepcrew.logging_config import get_logger
from deepcrew.types import ToolDef

log = get_logger("mcp")

INITIALIZE_PARAMS: dict[str, Any] = {
    "protocolVersion": "2024-11-05",
    "capabilities": {},
    "clientInfo": {"name": "deepcrew", "version": "0.1.0"},
}
INITIALIZED = {"jsonrpc": "2.0", "method": "notifications/initialized"}


class MCPClient(ABC):
    """
    Abstract base class for all MCP transport implementations.

    Subclasses implement the three transport types defined by the MCP spec:
    - :class:`StdioMCP` — subprocess JSON-RPC over stdin/stdout
    - :class:`SSEMCP` — legacy HTTP/SSE protocol
    - :class:`HTTPMCP` — modern streamable-HTTP protocol

    All clients support the async context manager protocol::

        async with HTTPMCP("https://example.com/mcp") as mcp:
            tools = await mcp.list_tools()
    """

    @abstractmethod
    async def connect(self) -> None:
        """Establish the connection and run the MCP initialize handshake."""

    @abstractmethod
    async def list_tools(self) -> list[ToolDef]:
        """Return all tools exposed by this MCP server."""

    @abstractmethod
    async def call_tool(self, name: str, args: dict) -> dict | str:
        """Invoke a tool and return its result."""

    @abstractmethod
    async def close(self) -> None:
        """Tear down the connection and release resources."""

    async def __aenter__(self) -> MCPClient:
        await self.connect()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()


class JSONRPCClient(MCPClient):
    """Tool listing and calling, shared by the transports. Subclasses send requests."""

    _tool_cache: list[ToolDef] | None = None
    _msg_id = 0

    @abstractmethod
    async def _exchange(self, message: dict[str, Any]) -> dict[str, Any]:
        """Send one JSON-RPC request and return the reply."""

    async def _rpc(self, method: str, params: dict[str, Any] | None = None) -> Any:
        """Call ``method`` and return its result; an error reply raises MCPError."""
        self._msg_id += 1
        message = {"jsonrpc": "2.0", "id": self._msg_id, "method": method, "params": params or {}}
        reply = await self._exchange(message)
        if "error" in reply:
            transport = type(self).__name__
            log.error("MCP request failed", transport=transport, method=method)
            raise MCPError(f"{transport} {method} failed: {reply['error']}")
        return reply.get("result", {})

    async def list_tools(self) -> list[ToolDef]:
        if self._tool_cache is None:
            result = await self._rpc("tools/list")
            self._tool_cache = [_parse_mcp_tool(t, self) for t in result.get("tools", [])]
        return self._tool_cache

    async def call_tool(self, name: str, args: dict) -> dict | str:
        result = await self._rpc("tools/call", {"name": name, "arguments": args})
        # MCP returns a content array; hand the model its text.
        if isinstance(result, dict) and result.get("content"):
            first = result["content"][0]
            if isinstance(first, dict):
                return first.get("text", json.dumps(result))
        return result


def _parse_mcp_tool(raw: dict, client: MCPClient) -> ToolDef:
    """Convert the raw tools/list entry from an MCP server into a ToolDef."""
    schema = raw.get("inputSchema") or raw.get("input_schema") or {}
    return ToolDef(
        name=raw["name"],
        description=raw.get("description", ""),
        parameters=schema,
        _mcp_client=client,
    )
