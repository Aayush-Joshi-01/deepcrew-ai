"""Retrying a model call and falling back to other models."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Coroutine
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from deepcrew.logging_config import get_logger
from deepcrew.types import EventType, StreamEvent

if TYPE_CHECKING:
    from deepcrew.agent import Agent

log = get_logger("retry")


@dataclass
class RetryPolicy:
    """Per-agent retry configuration for transient LLM failures."""

    max_retries: int = 3
    backoff_seconds: float = 1.0
    retry_on: tuple[type[Exception], ...] = field(default_factory=lambda: (Exception,))
    exponential: bool = True


@dataclass
class FallbackChain:
    """Ordered list of model strings to try when all retries for the current model fail."""

    models: list[str]


async def with_retry_and_fallback(
    coro_factory: Callable[[str], Coroutine[Any, Any, Any]],
    agent: Agent,
    queue: asyncio.Queue[StreamEvent | None] | None,
    agent_id: str,
) -> Any:
    """
    Wrap an LLM call factory with retry and model-fallback logic.

    ``coro_factory`` receives the model string and must return a fresh coroutine
    each call (coroutines cannot be restarted).
    """
    models_to_try: list[str] = [agent.model]
    if agent.fallback_chain:
        models_to_try.extend(agent.fallback_chain.models)

    last_exc: Exception | None = None

    for model_idx, model in enumerate(models_to_try):
        if model_idx > 0:
            log.warning(
                "model fallback",
                event="fallback_triggered",
                agent_id=agent_id,
                from_model=models_to_try[model_idx - 1],
                to_model=model,
            )
            if queue:
                await queue.put(
                    StreamEvent(
                        EventType.FALLBACK_TRIGGERED,
                        {"from_model": models_to_try[model_idx - 1], "to_model": model},
                        agent_id,
                    )
                )

        policy = agent.retry_policy
        max_attempts = (policy.max_retries + 1) if policy else 1

        for attempt in range(max_attempts):
            if attempt > 0:
                # attempt > 0 implies max_attempts > 1, which requires a retry policy
                if policy is None or not isinstance(last_exc, tuple(policy.retry_on)):
                    break
                delay = policy.backoff_seconds * (2 ** (attempt - 1) if policy.exponential else 1)
                log.warning(
                    "retry attempt",
                    event="retry_attempt",
                    agent_id=agent_id,
                    attempt=attempt,
                    model=model,
                    delay_s=round(delay, 2),
                )
                if queue:
                    await queue.put(
                        StreamEvent(
                            EventType.RETRY_ATTEMPT,
                            {"attempt": attempt, "model": model, "delay": delay},
                            agent_id,
                        )
                    )
                await asyncio.sleep(delay)

            try:
                return await coro_factory(model)
            except (
                Exception  # pylint: disable=broad-exception-caught  # retry_on filters below
            ) as exc:  # pylint: disable=broad-exception-caught  # retry_on filters below
                last_exc = exc
                retry_on = policy.retry_on if policy else (Exception,)
                if not isinstance(exc, tuple(retry_on)):
                    raise
                continue

    if last_exc is None:
        raise ValueError("No model was tried; check the agent's fallback chain")
    raise last_exc
