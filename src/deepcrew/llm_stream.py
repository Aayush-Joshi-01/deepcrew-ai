"""Reading one streamed LLM reply: text, reasoning, tool calls and usage."""

from __future__ import annotations

import asyncio
import inspect
import json
import time
from dataclasses import dataclass, field
from typing import Any

from deepcrew.followups import FollowUpFilter
from deepcrew.logging_config import elapsed_ms, get_logger
from deepcrew.types import EventType, StreamEvent

log = get_logger("runner")


@dataclass
class Reply:
    """Everything one model call produced."""

    text: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    follow_ups: list[str] | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    usage: Any = None
    ttft_ms: float | None = None


class ReplyReader:
    """Consumes a LiteLLM stream, forwarding deltas as events while collecting the reply."""

    def __init__(
        self,
        queue: asyncio.Queue[StreamEvent | None] | None,
        agent_id: str,
        *,
        follow_ups: int = 0,
    ) -> None:
        self._queue = queue
        self._agent_id = agent_id
        self._suggestions = FollowUpFilter(follow_ups) if follow_ups > 0 else None
        self._reply = Reply()
        self._text: list[str] = []
        self._calls: dict[int, dict[str, str]] = {}
        self._started = 0.0

    async def read(self, response: Any, started: float | None = None) -> Reply:
        """Drain ``response``. The stream is closed if reading fails or is cancelled."""
        self._started = time.perf_counter() if started is None else started
        try:
            async for chunk in response:
                await self._on_chunk(chunk)
        except BaseException:
            await _close_stream(response)
            raise
        return await self._finish()

    async def _finish(self) -> Reply:
        reply = self._reply
        if self._suggestions:
            await self._emit_text(self._suggestions.flush())
        reply.text = "".join(self._text)
        if self._suggestions and self._suggestions.found:
            reply.text = reply.text.rstrip()
            reply.follow_ups = self._suggestions.questions()
        reply.tool_calls = [_parse_call(buffer) for buffer in self._calls.values()]
        return reply

    async def _on_chunk(self, chunk: Any) -> None:
        choice = chunk.choices[0] if chunk.choices else None
        if choice:
            await self._on_delta(choice.delta)
        usage = getattr(chunk, "usage", None)
        if usage:
            self._reply.usage = usage
            self._reply.input_tokens += getattr(usage, "prompt_tokens", 0) or 0
            self._reply.output_tokens += getattr(usage, "completion_tokens", 0) or 0

    async def _on_delta(self, delta: Any) -> None:
        reasoning = getattr(delta, "reasoning_content", None)
        if self._reply.ttft_ms is None and (delta.content or reasoning or delta.tool_calls):
            self._reply.ttft_ms = elapsed_ms(self._started)
        if delta.content:
            shown = delta.content
            if self._suggestions:
                shown = self._suggestions.feed(shown)
            await self._emit_text(shown)
        if reasoning:
            await self._emit(EventType.THINKING_DELTA, {"chunk": reasoning})
        for call in delta.tool_calls or []:
            await self._on_tool_delta(call)

    async def _on_tool_delta(self, call: Any) -> None:
        buffer = self._calls.setdefault(call.index, {"id": "", "name": "", "args": ""})
        if call.id:
            buffer["id"] = call.id
        if not call.function:
            return
        if call.function.name:
            buffer["name"] = call.function.name
        if call.function.arguments:
            buffer["args"] += call.function.arguments
            data = {
                "tool_call_id": buffer["id"],
                "tool": buffer["name"],
                "chunk": call.function.arguments,
            }
            await self._emit(EventType.TOOL_ARGS_DELTA, data)

    async def _emit_text(self, text: str) -> None:
        if text:
            self._text.append(text)
            await self._emit(EventType.TEXT_DELTA, {"chunk": text})

    async def _emit(self, event: EventType, data: dict[str, Any]) -> None:
        if self._queue:
            await self._queue.put(StreamEvent(event, data, self._agent_id))


def _parse_call(buffer: dict[str, str]) -> dict[str, Any]:
    try:
        args = json.loads(buffer["args"] or "{}")
    except json.JSONDecodeError:
        args = {}
    return {"id": buffer["id"], "name": buffer["name"], "args": args}


async def _close_stream(response: Any) -> None:
    """Best-effort close of an LLM stream abandoned by an error or cancellation."""
    aclose = getattr(response, "aclose", None)
    if inspect.iscoroutinefunction(aclose):
        try:
            await aclose()
        except Exception:  # pylint: disable=broad-exception-caught  # already failing
            log.debug("closing the LLM stream failed", exc_info=True)
