"""
Decides when to compact and runs the strategies::

    agent = Agent(name="a", model="...", context=ContextManager())

or on its own::

    result = await ContextManager().compact(messages, model="openai/gpt-4o")
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any

from deepcrew.context.segments import Message
from deepcrew.context.strategies import (
    ClearOldToolResults,
    CompactionStrategy,
    OffloadToolResults,
    SlidingWindow,
    StrategyResult,
    SummarizeHistory,
)
from deepcrew.logging_config import get_logger
from deepcrew.models.catalog import count_tokens, get_model_info
from deepcrew.types import EventType, StreamEvent, ToolDef

log = get_logger("context")


@dataclass
class ContextConfig:
    """
    When and how far to compact.

    ``max_context_tokens`` defaults to the model's window from the catalog; with
    neither, automatic compaction stays off. Compaction starts above
    ``trigger_ratio`` of the space left for input and stops below
    ``target_ratio``. The latest ``keep_recent`` message groups are never
    summarised or dropped.
    """

    max_context_tokens: int | None = None
    reserve_output_tokens: int | None = None
    trigger_ratio: float = 0.8
    target_ratio: float = 0.6
    keep_recent: int = 6
    summary_model: str | None = None


@dataclass
class CompactionResult:
    """The compacted messages and what was done to get them."""

    messages: list[Message]
    tokens_before: int
    tokens_after: int
    strategies: list[str] = field(default_factory=list)
    summary: str | None = None
    summarized_count: int = 0
    cost_usd: float | None = 0.0

    @property
    def changed(self) -> bool:
        """Whether any strategy altered the messages."""
        return bool(self.strategies)


class ContextManager:
    """Applies compaction strategies in order until the history fits."""

    def __init__(
        self,
        config: ContextConfig | None = None,
        strategies: list[CompactionStrategy] | None = None,
    ) -> None:
        self.config = config or ContextConfig()
        self.strategies = (
            strategies
            if strategies is not None
            else [
                OffloadToolResults(),
                ClearOldToolResults(),
                SummarizeHistory(self.config.summary_model),
                SlidingWindow(),
            ]
        )

    def tool_defs(self) -> list[ToolDef]:
        """Tools the strategies need the model to have."""
        return [td for strategy in self.strategies for td in strategy.tool_defs()]

    def budget(self, model: str) -> int | None:
        """Tokens available for input, or None if the window is unknown."""
        info = get_model_info(model)
        window = self.config.max_context_tokens or info.context_window
        if not window:
            return None
        reserve = self.config.reserve_output_tokens
        if reserve is None:
            reserve = min(info.max_output_tokens or 4096, window // 4)
        return max(window - reserve, 1)

    async def prepare(
        self,
        messages: list[Message],
        model: str,
        *,
        tools: list[dict[str, Any]] | None = None,
        queue: asyncio.Queue[StreamEvent | None] | None = None,
        agent_id: str = "",
    ) -> CompactionResult:
        """Compact only if the history is close to the limit."""
        budget = self.budget(model)
        used = count_tokens(model, messages, tools=tools)
        if budget is None or used <= budget * self.config.trigger_ratio:
            return CompactionResult(messages, used, used)
        target = int(budget * self.config.target_ratio)
        return await self._run(messages, model, tools, queue, agent_id=agent_id, target=target)

    async def compact(
        self,
        messages: list[Message],
        model: str,
        *,
        tools: list[dict[str, Any]] | None = None,
        queue: asyncio.Queue[StreamEvent | None] | None = None,
        agent_id: str = "",
        allow_drop: bool = False,
    ) -> CompactionResult:
        """
        Compact now, whatever the size.

        ``allow_drop=True`` also permits discarding history, for when a provider
        has already rejected the request as too long.
        """
        return await self._run(
            messages, model, tools, queue, agent_id=agent_id, target=0, allow_drop=allow_drop
        )

    async def _run(
        self,
        messages: list[Message],
        model: str,
        tools: list[dict[str, Any]] | None,
        queue: asyncio.Queue[StreamEvent | None] | None,
        *,
        agent_id: str,
        target: int,
        allow_drop: bool = True,
    ) -> CompactionResult:
        before = count_tokens(model, messages, tools=tools)
        result = CompactionResult(messages, before, before)
        if queue:
            data: dict[str, Any] = {"tokens": before, "budget": self.budget(model)}
            await queue.put(StreamEvent(EventType.COMPACTION_START, data, agent_id))

        for strategy in self.strategies:
            if result.tokens_after <= target or (strategy.drops_history and not allow_drop):
                continue
            step = await self._apply(strategy, result.messages, model)
            if step is None:
                continue
            _merge(result, strategy.name, step)
            result.tokens_after = count_tokens(model, result.messages, tools=tools)
            await _report_usage(step, queue, agent_id)

        log.info(
            "context compacted",
            event="compaction_done",
            agent_id=agent_id,
            tokens_before=before,
            tokens_after=result.tokens_after,
            strategies=result.strategies,
        )
        if queue:
            data = {
                "tokens_before": before,
                "tokens_after": result.tokens_after,
                "strategies": result.strategies,
            }
            await queue.put(StreamEvent(EventType.COMPACTION_DONE, data, agent_id))
        return result

    async def _apply(
        self, strategy: CompactionStrategy, messages: list[Message], model: str
    ) -> StrategyResult | None:
        try:
            return await strategy.apply(messages, self.config.keep_recent, model)
        except Exception as exc:  # pylint: disable=broad-exception-caught  # a strategy may fail
            # A failed summary call must not fail the run; the next strategy
            # (ultimately dropping history) still applies.
            log.warning(
                "compaction strategy failed",
                strategy=strategy.name,
                error_type=type(exc).__name__,
                error=str(exc),
            )
            return None


def _merge(result: CompactionResult, name: str, step: StrategyResult) -> None:
    result.messages = step.messages
    result.strategies.append(name)
    if step.summary is not None:
        result.summary = step.summary
        result.summarized_count = step.summarized_count
    if step.model is not None:
        known = result.cost_usd is not None and step.cost_usd is not None
        result.cost_usd = (result.cost_usd or 0.0) + (step.cost_usd or 0.0) if known else None


async def _report_usage(
    step: StrategyResult, queue: asyncio.Queue[StreamEvent | None] | None, agent_id: str
) -> None:
    """Count the summary call in usage totals like any other LLM call."""
    if queue is None or step.model is None:
        return
    data = {
        "model": step.model,
        "input_tokens": step.input_tokens,
        "output_tokens": step.output_tokens,
        "cost_usd": step.cost_usd,
    }
    await queue.put(StreamEvent(EventType.USAGE, data, agent_id))
