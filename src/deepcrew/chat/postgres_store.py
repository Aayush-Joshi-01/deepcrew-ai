"""
PostgreSQL-backed :class:`ChatStore`.

Requires the ``postgres`` extra::

    pip install deepcrew-ai[postgres]
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from deepcrew.chat.models import ChatMessage, Conversation
from deepcrew.chat.store import ChatStore, escape_like
from deepcrew.content import extract_text
from deepcrew.exceptions import ChatError

_SCHEMA = """
CREATE TABLE IF NOT EXISTS deepcrew_conversations (
    id TEXT PRIMARY KEY, title TEXT, model TEXT, system_prompt TEXT, head_id TEXT,
    created_at DOUBLE PRECISION NOT NULL, updated_at DOUBLE PRECISION NOT NULL,
    metadata JSONB NOT NULL
);
CREATE TABLE IF NOT EXISTS deepcrew_messages (
    seq BIGSERIAL PRIMARY KEY, id TEXT UNIQUE NOT NULL,
    conversation_id TEXT NOT NULL, parent_id TEXT, kind TEXT NOT NULL,
    message JSONB NOT NULL, text TEXT NOT NULL, created_at DOUBLE PRECISION NOT NULL,
    metadata JSONB NOT NULL
);
CREATE INDEX IF NOT EXISTS deepcrew_messages_by_conversation
    ON deepcrew_messages (conversation_id, seq);
"""

_SAVE = """
INSERT INTO deepcrew_conversations
    (id, title, model, system_prompt, head_id, created_at, updated_at, metadata)
VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
ON CONFLICT (id) DO UPDATE SET
    title = $2, model = $3, system_prompt = $4, head_id = $5, updated_at = $7, metadata = $8
"""

_LIST = """
SELECT * FROM deepcrew_conversations c
WHERE $1 = '%%' OR c.title ILIKE $1 OR EXISTS (
    SELECT 1 FROM deepcrew_messages m WHERE m.conversation_id = c.id AND m.text ILIKE $1
)
ORDER BY c.updated_at DESC LIMIT $2 OFFSET $3
"""


class PostgresChatStore(ChatStore):
    """
    Store conversations in PostgreSQL.

    Pass a connection ``dsn``, or an existing ``asyncpg`` ``pool`` that you own.
    Tables are created on first use.
    """

    def __init__(self, dsn: str | None = None, *, pool: Any | None = None) -> None:
        if (dsn is None) == (pool is None):
            raise ChatError("Pass exactly one of dsn or pool")
        self._dsn = dsn
        self._pool = pool
        self._owns_pool = pool is None
        self._ready = False
        self._setup_lock = asyncio.Lock()

    async def _connection_pool(self) -> Any:
        if self._ready:
            return self._pool
        async with self._setup_lock:
            if self._pool is None:
                try:
                    import asyncpg  # pylint: disable=import-outside-toplevel  # optional or private dependency
                except ImportError as exc:
                    raise ChatError(
                        "The asyncpg package is not installed. "
                        "Install it with: pip install deepcrew-ai[postgres]"
                    ) from exc
                self._pool = await asyncpg.create_pool(self._dsn)
            if not self._ready:
                await self._pool.execute(_SCHEMA)
                self._ready = True
        return self._pool

    async def save_conversation(self, conversation: Conversation) -> None:
        c = conversation
        pool = await self._connection_pool()
        await pool.execute(
            _SAVE,
            c.id,
            c.title,
            c.model,
            c.system_prompt,
            c.head_id,
            c.created_at,
            c.updated_at,
            json.dumps(c.metadata),
        )

    async def get_conversation(self, conversation_id: str) -> Conversation | None:
        pool = await self._connection_pool()
        row = await pool.fetchrow(
            "SELECT * FROM deepcrew_conversations WHERE id = $1", conversation_id
        )
        return _conversation(row) if row else None

    async def list_conversations(
        self, query: str | None = None, limit: int = 50, offset: int = 0
    ) -> list[Conversation]:
        pool = await self._connection_pool()
        rows = await pool.fetch(_LIST, f"%{escape_like(query or '')}%", limit, offset)
        return [_conversation(r) for r in rows]

    async def delete_conversation(self, conversation_id: str) -> None:
        pool = await self._connection_pool()
        async with pool.acquire() as db, db.transaction():
            await db.execute(
                "DELETE FROM deepcrew_messages WHERE conversation_id = $1", conversation_id
            )
            await db.execute("DELETE FROM deepcrew_conversations WHERE id = $1", conversation_id)

    async def add_message(self, message: ChatMessage) -> None:
        m = message
        pool = await self._connection_pool()
        await pool.execute(
            "INSERT INTO deepcrew_messages (id, conversation_id, parent_id, kind, message, "
            "text, created_at, metadata) VALUES ($1, $2, $3, $4, $5, $6, $7, $8)",
            m.id,
            m.conversation_id,
            m.parent_id,
            m.kind,
            json.dumps(m.message),
            extract_text(m.message.get("content")),
            m.created_at,
            json.dumps(m.metadata),
        )

    async def get_messages(self, conversation_id: str) -> list[ChatMessage]:
        pool = await self._connection_pool()
        rows = await pool.fetch(
            "SELECT * FROM deepcrew_messages WHERE conversation_id = $1 ORDER BY seq",
            conversation_id,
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

    async def aclose(self) -> None:
        """Close the pool, unless you passed your own."""
        if self._owns_pool and self._pool is not None:
            await self._pool.close()
            self._pool = None
            self._ready = False


def _conversation(row: Any) -> Conversation:
    data = dict(row)
    data["metadata"] = json.loads(data["metadata"])
    return Conversation(**data)
