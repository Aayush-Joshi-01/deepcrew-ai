"""
Ambient context for a running tool call.

Lets a tool report progress on the run's event stream without changing its
signature::

    from deepcrew import get_tool_context, tool

    @tool
    async def crawl(url: str) -> str:
        ctx = get_tool_context()
        if ctx:
            ctx.emit({"status": "fetching", "url": url})
        ...
"""

from __future__ import annotations

import asyncio
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from typing import Any

from deepcrew.types import EventType, StreamEvent


@dataclass
class ToolContext:
    """Identifies the tool call currently executing and where its events go."""

    agent_id: str
    tool_call_id: str
    tool_name: str
    queue: asyncio.Queue[StreamEvent | None] | None = field(default=None, repr=False)

    # Longest the call may take, when it differs from the tool's own default.
    timeout: float | None = None

    def emit(self, data: dict[str, Any], event: EventType = EventType.TOOL_PROGRESS) -> None:
        """
        Put an event for this call on the run's stream. A no-op without a stream.

        Call it from the event loop thread (not from ``asyncio.to_thread`` workers).
        """
        if self.queue is None:
            return
        payload = {"tool": self.tool_name, "tool_call_id": self.tool_call_id, **data}
        self.queue.put_nowait(StreamEvent(event, payload, self.agent_id))


_current: ContextVar[ToolContext | None] = ContextVar("deepcrew_tool_context", default=None)


def get_tool_context() -> ToolContext | None:
    """The context of the tool call running now, or None outside a tool."""
    return _current.get()


def set_tool_context(context: ToolContext) -> Token[ToolContext | None]:
    """Make ``context`` current; returns a token for resetting."""
    return _current.set(context)


def reset_tool_context(token: Token[ToolContext | None]) -> None:
    """Restore the context that was current before."""
    _current.reset(token)
