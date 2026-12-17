"""
One ledger of what a run spent, however many models and sub-agents took part.

Every model call a run makes (the agent's own turns, a judge, the router, a
compaction summary, a spawned sub-agent) is recorded under a *source* name.
A run's ledger also receives what the runs inside it spent, so the parts always
add up to the total::

    result = await run_agent(agent, messages)
    print(result.total_usage.cost_usd)
    print(result.usage_by_source)   # {"writer": Usage(...), "verifier": Usage(...)}
"""

from __future__ import annotations

import contextvars
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from deepcrew.limits import RunLimits


@dataclass
class Usage:
    """Tokens, cost and calls of one source. ``cost_usd`` is None if any call has no price."""

    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = 0.0
    calls: int = 0
    # Cost of the calls that have a price. Limits use this, so one unpriced call
    # does not switch them off.
    known_cost_usd: float = 0.0

    @property
    def total_tokens(self) -> int:
        """Input plus output tokens."""
        return self.input_tokens + self.output_tokens

    def add(
        self, input_tokens: int, output_tokens: int, cost: float | None, calls: int = 1
    ) -> None:
        """Count more calls."""
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.calls += calls
        self.known_cost_usd += cost or 0.0
        known = self.cost_usd is not None and cost is not None
        self.cost_usd = (self.cost_usd or 0.0) + (cost or 0.0) if known else None

    def merge(self, other: Usage) -> None:
        """Add another source's usage."""
        self.add(other.input_tokens, other.output_tokens, other.cost_usd, other.calls)
        # ``add`` counted the known cost of a priced source twice, or missed it for an unpriced one.
        self.known_cost_usd += other.known_cost_usd - (other.cost_usd or 0.0)


class UsageLedger:
    """Spend by source. A ledger with a parent also reports everything to it."""

    def __init__(self, parent: UsageLedger | None = None) -> None:
        self.parent = parent
        self.by_source: dict[str, Usage] = {}
        # Set by the run that owns the ledger, so a nested run can be held to it too.
        self.limits: RunLimits | None = None
        self.started_at = time.monotonic()

    def chain(self) -> Iterator[UsageLedger]:
        """This ledger, then each one above it."""
        ledger: UsageLedger | None = self
        while ledger is not None:
            yield ledger
            ledger = ledger.parent

    def record(
        self, source: str, input_tokens: int, output_tokens: int, cost: float | None
    ) -> None:
        """Count one model call under ``source``, here and in every ledger above."""
        for ledger in self.chain():
            ledger.by_source.setdefault(source, Usage()).add(input_tokens, output_tokens, cost)

    @property
    def total(self) -> Usage:
        """The sum of every source."""
        return total_usage(self.by_source)

    def snapshot(self) -> dict[str, Usage]:
        """A copy of the spend so far."""
        return {name: Usage(**asdict(usage)) for name, usage in self.by_source.items()}

    def dump(self) -> dict[str, Any]:
        """JSON-friendly state, for a checkpoint."""
        return {name: asdict(usage) for name, usage in self.by_source.items()}

    def load(self, state: dict[str, Any]) -> None:
        """Start from a spend saved by :meth:`dump`; the ledgers above count it too."""
        self.by_source = {name: Usage(**values) for name, values in state.items()}
        for ancestor in list(self.chain())[1:]:
            for name, usage in self.by_source.items():
                ancestor.by_source.setdefault(name, Usage()).merge(usage)


def total_usage(by_source: dict[str, Usage]) -> Usage:
    """The sum of per-source usage."""
    total = Usage()
    for usage in by_source.values():
        total.merge(usage)
    return total


_current: contextvars.ContextVar[UsageLedger | None] = contextvars.ContextVar(
    "deepcrew_usage_ledger", default=None
)


def current_ledger() -> UsageLedger | None:
    """The ledger of the run in progress, if any."""
    return _current.get()


@contextmanager
def usage_scope() -> Iterator[UsageLedger]:
    """A new ledger, nested under the current one. Tasks started inside share it."""
    ledger = UsageLedger(parent=_current.get())
    token = _current.set(ledger)
    try:
        yield ledger
    finally:
        _current.reset(token)


def record_usage(source: str, input_tokens: int, output_tokens: int, cost: float | None) -> None:
    """Count a model call in the run in progress; does nothing outside one."""
    ledger = _current.get()
    if ledger is not None:
        ledger.record(source, input_tokens, output_tokens, cost)


def record_response(source: str, model: str | None, response: Any) -> None:
    """Count a non-streamed LiteLLM response."""
    if _current.get() is None:
        return
    from deepcrew.models.catalog import estimate_cost  # pylint: disable=import-outside-toplevel

    usage = getattr(response, "usage", None)
    tokens_in = getattr(usage, "prompt_tokens", 0) or 0
    tokens_out = getattr(usage, "completion_tokens", 0) or 0
    cost = estimate_cost(model, tokens_in, tokens_out, usage=usage) if model else None
    record_usage(source, tokens_in, tokens_out, cost)
