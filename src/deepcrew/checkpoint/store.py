"""Where run checkpoints are kept."""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from deepcrew.exceptions import CheckpointError
from deepcrew.sqlite_db import SQLiteDatabase

_SCHEMA = """
CREATE TABLE IF NOT EXISTS checkpoints (
    seq INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT UNIQUE NOT NULL, run_id TEXT NOT NULL,
    parent_id TEXT, step INTEGER NOT NULL, status TEXT NOT NULL, state TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS checkpoints_by_run ON checkpoints (run_id, seq);
"""


def new_checkpoint_id() -> str:
    """A random identifier for a checkpoint or a forked run."""
    return uuid.uuid4().hex


@dataclass
class Checkpoint:
    """
    A run's state at one moment.

    ``state`` holds the conversation, including tool arguments and results, so
    protect the store like the chat history itself. Agent configuration and
    API keys are not saved.
    """

    run_id: str
    state: dict[str, Any]
    status: str = "running"
    step: int = 0
    parent_id: str | None = None
    id: str = field(default_factory=new_checkpoint_id)
    created_at: float = field(default_factory=time.time)


class Checkpointer(ABC):
    """Implement :meth:`save`, :meth:`load`, :meth:`history` and :meth:`delete`."""

    @abstractmethod
    async def save(self, checkpoint: Checkpoint) -> None:
        """Append a checkpoint to its run."""

    @abstractmethod
    async def load(self, checkpoint_id: str) -> Checkpoint | None:
        """The checkpoint with this id, or None."""

    @abstractmethod
    async def history(self, run_id: str) -> list[Checkpoint]:
        """A run's checkpoints, oldest first."""

    @abstractmethod
    async def delete(self, run_id: str) -> None:
        """Forget a run."""

    async def latest(self, run_id: str) -> Checkpoint | None:
        """The most recent checkpoint of a run, or None."""
        history = await self.history(run_id)
        return history[-1] if history else None

    async def fork(self, checkpoint_id: str, run_id: str | None = None) -> str:
        """
        Start a new run from any earlier checkpoint and return its id.

        The original run is untouched. Continue the new one with
        :func:`~deepcrew.resume_agent`.
        """
        source = await self.load(checkpoint_id)
        if source is None:
            raise CheckpointError(f"No checkpoint {checkpoint_id!r}.")
        run_id = run_id or new_checkpoint_id()
        if await self.latest(run_id) is not None:
            raise CheckpointError(f"Run {run_id!r} already exists.")
        await self.save(
            replace(
                source,
                id=new_checkpoint_id(),
                run_id=run_id,
                parent_id=source.id,
                created_at=time.time(),
            )
        )
        return run_id


class InMemoryCheckpointer(Checkpointer):
    """Checkpoints that last as long as the process."""

    def __init__(self) -> None:
        self._runs: dict[str, list[str]] = {}
        self._items: dict[str, str] = {}

    async def save(self, checkpoint: Checkpoint) -> None:
        # Stored as JSON so later changes to live objects cannot alter the past.
        self._items[checkpoint.id] = _encode(checkpoint)
        self._runs.setdefault(checkpoint.run_id, []).append(checkpoint.id)

    async def load(self, checkpoint_id: str) -> Checkpoint | None:
        raw = self._items.get(checkpoint_id)
        return Checkpoint(**json.loads(raw)) if raw else None

    async def history(self, run_id: str) -> list[Checkpoint]:
        return [Checkpoint(**json.loads(self._items[i])) for i in self._runs.get(run_id, [])]

    async def delete(self, run_id: str) -> None:
        for checkpoint_id in self._runs.pop(run_id, []):
            self._items.pop(checkpoint_id, None)


class SQLiteCheckpointer(Checkpointer):
    """Checkpoints in one database file, so a run survives a restart."""

    def __init__(self, path: str | Path) -> None:
        self._db = SQLiteDatabase(path, _SCHEMA)

    async def save(self, checkpoint: Checkpoint) -> None:
        c = checkpoint
        await self._db.query(
            "INSERT INTO checkpoints (id, run_id, parent_id, step, status, state, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                c.id,
                c.run_id,
                c.parent_id,
                c.step,
                c.status,
                json.dumps(c.state, default=str),
                c.created_at,
            ),
        )

    async def load(self, checkpoint_id: str) -> Checkpoint | None:
        rows = await self._db.query("SELECT * FROM checkpoints WHERE id = ?", (checkpoint_id,))
        return _from_row(rows[0]) if rows else None

    async def history(self, run_id: str) -> list[Checkpoint]:
        rows = await self._db.query(
            "SELECT * FROM checkpoints WHERE run_id = ? ORDER BY seq", (run_id,)
        )
        return [_from_row(row) for row in rows]

    async def latest(self, run_id: str) -> Checkpoint | None:
        rows = await self._db.query(
            "SELECT * FROM checkpoints WHERE run_id = ? ORDER BY seq DESC LIMIT 1", (run_id,)
        )
        return _from_row(rows[0]) if rows else None

    async def delete(self, run_id: str) -> None:
        await self._db.query("DELETE FROM checkpoints WHERE run_id = ?", (run_id,))


def _encode(checkpoint: Checkpoint) -> str:
    return json.dumps(vars(checkpoint), default=str)


def _from_row(row: sqlite3.Row) -> Checkpoint:
    fields = dict(row)
    del fields["seq"]
    fields["state"] = json.loads(fields["state"])
    return Checkpoint(**fields)
