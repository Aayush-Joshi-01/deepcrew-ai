"""
Aggregate a run's event stream into usage, cost and latency numbers.

::

    telemetry = RunTelemetry()
    async for event in telemetry.wrap(orchestrator.stream("...")):
        ...
    print(telemetry.summary())

One instance may observe many runs, giving per-conversation totals. It only
reads events, so filter *after* wrapping: a ``StreamPolicy.chat()`` stream has
no usage events left to count.
"""

from __future__ import annotations

import dataclasses
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from typing import Any

from deepcrew.types import EventType, StreamEvent


@dataclass
class LLMCall:
    """Usage of one model call."""

    agent_id: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None
    latency_ms: float = 0.0
    ttft_ms: float | None = None
    context_used_pct: float | None = None
    context_tokens: int = 0


@dataclass
class ToolCallRecord:
    """Outcome of one tool call."""

    agent_id: str
    tool: str
    tool_call_id: str
    duration_ms: float | None = None
    status: str = "running"  # running | ok | error | denied


@dataclass
class RunTelemetry:
    """Collects LLM and tool call records from :class:`StreamEvent`\\ s."""

    llm_calls: list[LLMCall] = field(default_factory=list)
    tool_calls: list[ToolCallRecord] = field(default_factory=list)

    def observe(self, event: StreamEvent) -> None:
        """Fold one stream event into the totals."""
        data = event.data
        if event.event is EventType.USAGE:
            names = {f.name for f in dataclasses.fields(LLMCall)} - {"agent_id"}
            self.llm_calls.append(
                LLMCall(agent_id=event.agent_id, **{k: v for k, v in data.items() if k in names})
            )
        elif event.event is EventType.TOOL_CALL:
            self.tool_calls.append(
                ToolCallRecord(event.agent_id, data["tool"], data.get("tool_call_id", ""))
            )
        elif event.event in (EventType.TOOL_RESULT, EventType.TOOL_DENIED):
            record = self._open_call(event.agent_id, data.get("tool_call_id", ""))
            if record is None:
                return
            record.duration_ms = data.get("duration_ms")
            if event.event is EventType.TOOL_DENIED:
                record.status = "denied"
            else:
                record.status = "error" if data.get("is_error") else "ok"

    async def wrap(
        self, stream: AsyncGenerator[StreamEvent, None]
    ) -> AsyncGenerator[StreamEvent, None]:
        """Observe every event while passing it through unchanged."""
        try:
            async for event in stream:
                self.observe(event)
                yield event
        finally:
            await stream.aclose()

    @property
    def input_tokens(self) -> int:
        """Prompt tokens across all calls."""
        return sum(c.input_tokens for c in self.llm_calls)

    @property
    def output_tokens(self) -> int:
        """Completion tokens across all calls."""
        return sum(c.output_tokens for c in self.llm_calls)

    @property
    def cost_usd(self) -> float | None:
        """Total spend, or None if any call's model has no known pricing."""
        costs = [c.cost_usd for c in self.llm_calls]
        if any(c is None for c in costs):
            return None
        return sum(c for c in costs if c is not None)

    def summary(self) -> dict[str, Any]:
        """The headline numbers for the run."""
        return {
            "llm_calls": len(self.llm_calls),
            "tool_calls": len(self.tool_calls),
            "tool_errors": sum(1 for t in self.tool_calls if t.status == "error"),
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cost_usd": self.cost_usd,
            "llm_latency_ms": round(sum(c.latency_ms for c in self.llm_calls), 1),
        }

    def to_dict(self) -> dict[str, Any]:
        """The summary plus every call, JSON-friendly."""
        return {"summary": self.summary(), **dataclasses.asdict(self)}

    def _open_call(self, agent_id: str, tool_call_id: str) -> ToolCallRecord | None:
        for record in reversed(self.tool_calls):
            if (
                record.agent_id == agent_id
                and record.tool_call_id == tool_call_id
                and record.status == "running"
            ):
                return record
        return None
