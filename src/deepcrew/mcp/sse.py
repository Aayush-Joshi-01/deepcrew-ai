"""MCP over the legacy HTTP+SSE transport."""

from __future__ import annotations

from json import JSONDecodeError
from typing import Any
from urllib.parse import urljoin

import httpx
from httpx_sse import aconnect_sse

from deepcrew.exceptions import MCPError
from deepcrew.logging_config import get_logger
from deepcrew.mcp.base import INITIALIZE_PARAMS, INITIALIZED, JSONRPCClient

log = get_logger("mcp.sse")


class SSEMCP(JSONRPCClient):
    """
    MCP client for the legacy Server-Sent Events transport.

    This transport was used by early MCP servers (pre-2024-11-05). It
    connects to a ``/sse`` endpoint to receive an event that tells it which
    URL to POST requests to.

    Parameters
    ----------
    base_url:
        Base URL of the MCP server, e.g. ``"http://localhost:3000"``.
        The client appends ``/sse`` for the event stream and uses the
        ``endpoint`` event to discover the POST URL.
    headers:
        Extra HTTP headers forwarded with every request.

    Example
    -------
    ::

        async with SSEMCP("http://localhost:3000") as mcp:
            tools = await mcp.list_tools()
    """

    def __init__(self, base_url: str, headers: dict[str, str] | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        self._extra_headers: dict[str, str] = headers or {}
        self._post_url: str | None = None
        self._http: httpx.AsyncClient | None = None

    async def connect(self) -> None:
        log.info("SSEMCP connecting: %s", self.base_url)
        self._http = httpx.AsyncClient(timeout=60.0)
        await self._sse_handshake()
        await self._initialize()

    async def _sse_handshake(self) -> None:
        """Subscribe to /sse until we receive the 'endpoint' event."""
        if self._http is None:
            raise MCPError("SSEMCP not connected")

        sse_url = f"{self.base_url}/sse"
        async with aconnect_sse(
            self._http, "GET", sse_url, headers=self._extra_headers
        ) as event_source:
            async for event in event_source.aiter_sse():
                if event.event == "endpoint":
                    # An absolute URL replaces the base; a path is resolved against it.
                    self._post_url = urljoin(self.base_url, event.data.strip())
                    return

        raise MCPError("SSE stream closed before receiving 'endpoint' event")

    async def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self._http is None or self._post_url is None:
            raise MCPError("SSEMCP is not connected. Call connect() first.")
        resp = await self._http.post(self._post_url, json=payload, headers=self._extra_headers)
        resp.raise_for_status()
        try:
            return resp.json()
        except JSONDecodeError:
            return {"result": resp.text}

    async def _exchange(self, message: dict[str, Any]) -> dict[str, Any]:
        return await self._post(message)

    async def _initialize(self) -> None:
        await self._rpc("initialize", INITIALIZE_PARAMS)
        # Fire-and-forget notification
        try:
            if self._http and self._post_url:
                await self._http.post(self._post_url, json=INITIALIZED, headers=self._extra_headers)
        except httpx.HTTPError:
            log.debug("initialized notification failed", exc_info=True)

    async def close(self) -> None:
        if self._http:
            await self._http.aclose()
            self._http = None
