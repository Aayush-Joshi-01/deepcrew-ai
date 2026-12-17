"""Caps on what one run may spend: money, tokens, time and turns."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

LimitName = Literal["max_cost_usd", "max_tokens", "max_seconds", "max_turns"]


@dataclass
class RunLimits:
    """
    Caps on one run, counting everything it spends, sub-agents and judges included.

    Attributes
    ----------
    max_cost_usd:
        Stop once the run has cost this much. Calls with no known price count as
        zero, so this does not hold for a model LiteLLM has no pricing for.
    max_tokens:
        Stop once input plus output tokens, over all calls, reach this.
    max_seconds:
        Stop once the run has lasted this long.
    max_turns:
        Stop after this many model calls by the agent itself. Unlike
        ``Agent.max_turns``, which raises ``MaxTurnsError``, this one follows
        ``on_limit``.
    on_limit:
        ``"answer"`` (default): the model is told it is out of budget and writes a
        final answer from what it has, without tools; the result's ``stopped_by``
        names the limit. ``"raise"``: raise :class:`LimitReachedError`.

    A limit is checked before each model call, so the call that crosses it, and
    the final answer, may spend a little more. With ``Agent.loop_config`` each
    iteration is a run of its own and gets the limits afresh.
    """

    max_cost_usd: float | None = None
    max_tokens: int | None = None
    max_seconds: float | None = None
    max_turns: int | None = None
    on_limit: Literal["answer", "raise"] = "answer"

    def __post_init__(self) -> None:
        for name in ("max_cost_usd", "max_tokens", "max_seconds", "max_turns"):
            value = getattr(self, name)
            if value is not None and value <= 0:
                raise ValueError(f"{name} must be above 0, got {value}")
        if self.on_limit not in ("answer", "raise"):
            raise ValueError(f"on_limit must be 'answer' or 'raise', got {self.on_limit!r}")

    def exceeded(
        self, *, cost: float | None, tokens: int, seconds: float, turns: int
    ) -> tuple[LimitName, float, float] | None:
        """The first cap that is reached, as (name, value, maximum)."""
        checks: tuple[tuple[LimitName, float | None, float | None], ...] = (
            ("max_cost_usd", cost, self.max_cost_usd),
            ("max_tokens", tokens, self.max_tokens),
            ("max_seconds", seconds, self.max_seconds),
            ("max_turns", turns, self.max_turns),
        )
        for name, value, maximum in checks:
            if maximum is not None and value is not None and value >= maximum:
                return name, value, maximum
        return None
