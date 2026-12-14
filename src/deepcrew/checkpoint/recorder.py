"""Appending one run's checkpoints as it progresses."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

from deepcrew.checkpoint.store import Checkpoint, Checkpointer
from deepcrew.exceptions import CheckpointError
from deepcrew.logging_config import get_logger
from deepcrew.types import EventType, StreamEvent

log = get_logger("checkpoint")


class RunRecorder:
    """Numbers and chains the checkpoints of one run."""

    def __init__(
        self, checkpointer: Checkpointer, run_id: str, previous: Checkpoint | None = None
    ) -> None:
        self.checkpointer = checkpointer
        self.run_id = run_id
        self.previous = previous
        # Parallel tool calls finish at the same time; saves must stay in order.
        self._lock = asyncio.Lock()

    @classmethod
    async def start(cls, checkpointer: Checkpointer, run_id: str | None) -> RunRecorder:
        """A recorder for a new run; refuses an id that already has checkpoints."""
        if not run_id:
            raise CheckpointError("Pass run_id with a checkpointer, so the run can be resumed.")
        if await checkpointer.latest(run_id) is not None:
            raise CheckpointError(
                f"Run {run_id!r} already exists. Use resume_agent() to continue it."
            )
        return cls(checkpointer, run_id)

    async def save(
        self,
        state: Callable[[], dict[str, Any]],
        status: str = "running",
        *,
        queue: asyncio.Queue[StreamEvent | None] | None = None,
        agent_id: str = "",
    ) -> None:
        """Snapshot ``state()`` once earlier saves have finished."""
        async with self._lock:
            checkpoint = Checkpoint(
                run_id=self.run_id,
                state=state(),
                status=status,
                step=self.previous.step + 1 if self.previous else 0,
                parent_id=self.previous.id if self.previous else None,
            )
            await self.checkpointer.save(checkpoint)
            self.previous = checkpoint
        log.debug(
            "checkpoint saved",
            event=EventType.CHECKPOINT_SAVED.value,
            run_id=self.run_id,
            step=checkpoint.step,
            status=status,
        )
        if queue:
            data = {
                "run_id": self.run_id,
                "checkpoint_id": checkpoint.id,
                "step": checkpoint.step,
                "status": status,
            }
            await queue.put(StreamEvent(EventType.CHECKPOINT_SAVED, data, agent_id))
