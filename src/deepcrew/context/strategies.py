"""
Ways to make a message list smaller, cheapest first.

Strategies build a new list and never mutate the messages they were given, so
the caller's full history stays intact.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import litellm

from deepcrew.content import extract_text
from deepcrew.context.segments import Message, split
from deepcrew.logging_config import get_logger
from deepcrew.memory.base import MemoryProvider
from deepcrew.memory.inmemory import InMemoryProvider
from deepcrew.models.catalog import estimate_cost
from deepcrew.types import ToolDef
from deepcrew.usage import record_usage

log = get_logger("context")

CLEARED = "[Older tool result cleared to save context. Run the tool again if you need it.]"
NOTE_PREFIX = "[Summary of the earlier conversation]\n"
_DROPPED = "[Earlier messages were removed to save context.]"
_SUMMARY_PROMPT = (
    "Summarise this conversation so it can continue without the original messages. "
    "Keep the user's goals and constraints, decisions made, facts learned, file names, "
    "identifiers, errors, and what is still to be done. Be concise; write no preamble."
)


@dataclass
class StrategyResult:
    """What one strategy did."""

    messages: list[Message]
    summary: str | None = None
    # How many leading non-system messages the summary stands for.
    summarized_count: int = 0
    cost_usd: float | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    model: str | None = None


class CompactionStrategy(ABC):
    """One way of making a conversation smaller."""

    name: str
    # True if it discards information outright; skipped by a manual compact().
    drops_history: bool = False

    @abstractmethod
    async def apply(
        self, messages: list[Message], keep_recent: int, model: str
    ) -> StrategyResult | None:
        """Return a smaller list, or None if there is nothing to do."""

    def tool_defs(self) -> list[ToolDef]:
        """Tools the model needs to make use of this strategy."""
        return []


class OffloadToolResults(CompactionStrategy):
    """
    Move oversized tool results into a store, leaving a preview behind.

    The model gets a ``read_tool_result`` tool to page through the full text.
    """

    name = "offload_tool_results"

    def __init__(self, max_chars: int = 8000, store: MemoryProvider | None = None) -> None:
        self.max_chars = max_chars
        self.store = store or InMemoryProvider()

    async def apply(
        self, messages: list[Message], keep_recent: int, model: str
    ) -> StrategyResult | None:
        changed = False
        out: list[Message] = []
        for message in messages:
            content = message.get("content")
            if (
                message.get("role") == "tool"
                and isinstance(content, str)
                and len(content) > self.max_chars
            ):
                message = {**message, "content": await self._offload(message, content)}
                changed = True
            out.append(message)
        return StrategyResult(out) if changed else None

    async def _offload(self, message: Message, content: str) -> str:
        key = str(message.get("tool_call_id", ""))
        await self.store.store(f"offload:{key}", content)
        preview = self.max_chars // 4
        return (
            f"{content[:preview]}\n\n[... {len(content) - 2 * preview} characters moved out of "
            f'context. Call read_tool_result(tool_call_id="{key}", offset=...) to read them ...]'
            f"\n\n{content[-preview:]}"
        )

    def tool_defs(self) -> list[ToolDef]:
        async def read_tool_result(tool_call_id: str, offset: int = 0) -> str:
            content = await self.store.retrieve(f"offload:{tool_call_id}")
            if content is None:
                return "No stored result for that id."
            return content[offset : offset + self.max_chars // 2] or "(end of result)"

        return [
            ToolDef(
                name="read_tool_result",
                description="Read part of an earlier tool result that was moved out of context.",
                parameters={
                    "type": "object",
                    "properties": {
                        "tool_call_id": {"type": "string"},
                        "offset": {"type": "integer", "description": "Character to start at"},
                    },
                    "required": ["tool_call_id"],
                },
                _callable=read_tool_result,
            )
        ]


class ClearOldToolResults(CompactionStrategy):
    """Blank tool results older than the recent window; the calls stay visible."""

    name = "clear_old_tool_results"

    async def apply(
        self, messages: list[Message], keep_recent: int, model: str
    ) -> StrategyResult | None:
        parts = split(messages, keep_recent)
        old = parts.old_messages()
        cleared = [{**m, "content": CLEARED} if m.get("role") == "tool" else m for m in old]
        if cleared == old:
            return None
        return StrategyResult(parts.assemble(cleared))


class SummarizeHistory(CompactionStrategy):
    """Replace everything before the recent window with an LLM-written summary."""

    name = "summarize_history"

    def __init__(self, model: str | None = None, max_chars_per_message: int = 4000) -> None:
        self.model = model
        self.max_chars_per_message = max_chars_per_message

    async def apply(
        self, messages: list[Message], keep_recent: int, model: str
    ) -> StrategyResult | None:
        parts = split(messages, keep_recent)
        old = parts.old_messages()
        if len(old) < 2:
            return None
        summary_model = self.model or model
        response = await litellm.acompletion(
            model=summary_model,
            messages=[
                {"role": "system", "content": _SUMMARY_PROMPT},
                {"role": "user", "content": self._transcript(old)},
            ],
            stream=False,
        )
        summary = (response.choices[0].message.content or "").strip()
        if not summary:
            return None
        usage: Any = getattr(response, "usage", None)
        tokens_in = getattr(usage, "prompt_tokens", 0) or 0
        tokens_out = getattr(usage, "completion_tokens", 0) or 0
        cost = estimate_cost(summary_model, tokens_in, tokens_out)
        record_usage("context", tokens_in, tokens_out, cost)
        return StrategyResult(
            messages=parts.assemble([summary_message(summary)]),
            summary=summary,
            summarized_count=len(old),
            cost_usd=cost,
            input_tokens=tokens_in,
            output_tokens=tokens_out,
            model=summary_model,
        )

    def _transcript(self, messages: list[Message]) -> str:
        lines = []
        for message in messages:
            text = extract_text(message.get("content"))
            for call in message.get("tool_calls") or []:
                function = call["function"]
                text += f"\n[called {function['name']} with {function['arguments']}]"
            lines.append(f"{message.get('role')}: {text[: self.max_chars_per_message]}")
        return "\n\n".join(lines)


class SlidingWindow(CompactionStrategy):
    """Last resort: drop everything before the recent window."""

    name = "sliding_window"
    drops_history = True

    async def apply(
        self, messages: list[Message], keep_recent: int, model: str
    ) -> StrategyResult | None:
        parts = split(messages, keep_recent)
        if not parts.old:
            return None
        note = {"role": "user", "content": _DROPPED}
        if json.dumps(parts.old_messages(), default=str) == json.dumps([note]):
            return None
        return StrategyResult(parts.assemble([note]))


def summary_message(summary: str) -> Message:
    """A user turn, so it is valid as the first message for every provider."""
    return {"role": "user", "content": NOTE_PREFIX + summary}
