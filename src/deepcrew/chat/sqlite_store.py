"""SQLite-backed :class:`ChatStore` using only the standard library."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from deepcrew.chat.models import ChatMessage, Conversation
from deepcrew.chat.store import ChatStore, escape_like
from deepcrew.content import extract_text

_SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY, title TEXT, model TEXT, system_prompt TEXT, head_id TEXT,
    created_at REAL NOT NULL, updated_at REAL NOT NULL, metadata TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    seq INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT UNIQUE NOT NULL,
    conversation_id TEXT NOT NULL, parent_id TEXT, kind TEXT NOT NULL,
    message TEXT NOT NULL, text TEXT NOT NULL, created_at REAL NOT NULL, metadata TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS messages_by_conversation ON messages (conversation_id, seq);
"""


class SQLiteChatStore(ChatStore):
    """Durable store in a single database file."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript(_SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        # One short-lived connection per operation keeps it safe across threads.
        db = sqlite3.connect(self._path, timeout=30)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def _execute(self, sql: str, params: tuple[Any, ...] = ()) -> list[sqlite3.Row]:
        with self._connect() as db:
            return db.execute(sql, params).fetchall()

    async def _query(self, sql: str, params: tuple[Any, ...] = ()) -> list[sqlite3.Row]:
        return await asyncio.to_thread(self._execute, sql, params)

    async def save_conversation(self, conversation: Conversation) -> None:
        c = conversation
        await self._query(
            "INSERT OR REPLACE INTO conversations VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                c.id,
                c.title,
                c.model,
                c.system_prompt,
                c.head_id,
                c.created_at,
                c.updated_at,
                json.dumps(c.metadata),
            ),
        )

    async def get_conversation(self, conversation_id: str) -> Conversation | None:
        rows = await self._query("SELECT * FROM conversations WHERE id = ?", (conversation_id,))
        return _conversation(rows[0]) if rows else None

    async def list_conversations(
        self, query: str | None = None, limit: int = 50, offset: int = 0
    ) -> list[Conversation]:
        like = f"%{escape_like(query or '')}%"
        rows = await self._query(
            "SELECT * FROM conversations c WHERE ? = '%%' "
            "OR c.title LIKE ? ESCAPE '\\' OR EXISTS (SELECT 1 FROM messages m "
            "WHERE m.conversation_id = c.id AND m.text LIKE ? ESCAPE '\\') "
            "ORDER BY c.updated_at DESC LIMIT ? OFFSET ?",
            (like, like, like, limit, offset),
        )
        return [_conversation(r) for r in rows]

    async def delete_conversation(self, conversation_id: str) -> None:
        await self._query("DELETE FROM messages WHERE conversation_id = ?", (conversation_id,))
        await self._query("DELETE FROM conversations WHERE id = ?", (conversation_id,))

    async def add_message(self, message: ChatMessage) -> None:
        m = message
        await self._query(
            "INSERT INTO messages (id, conversation_id, parent_id, kind, message, text, "
            "created_at, metadata) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                m.id,
                m.conversation_id,
                m.parent_id,
                m.kind,
                json.dumps(m.message),
                extract_text(m.message.get("content")),
                m.created_at,
                json.dumps(m.metadata),
            ),
        )

    async def get_messages(self, conversation_id: str) -> list[ChatMessage]:
        rows = await self._query(
            "SELECT * FROM messages WHERE conversation_id = ? ORDER BY seq", (conversation_id,)
        )
        return [
            ChatMessage(
                id=r["id"],
                conversation_id=r["conversation_id"],
                parent_id=r["parent_id"],
                kind=r["kind"],
                message=json.loads(r["message"]),
                created_at=r["created_at"],
                metadata=json.loads(r["metadata"]),
            )
            for r in rows
        ]


def _conversation(row: sqlite3.Row) -> Conversation:
    data = dict(row)
    data["metadata"] = json.loads(data["metadata"])
    return Conversation(**data)
