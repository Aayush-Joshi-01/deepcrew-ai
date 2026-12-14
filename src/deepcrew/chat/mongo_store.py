"""
MongoDB-backed :class:`ChatStore`.

Requires the ``mongo`` extra::

    pip install deepcrew-ai[mongo]
"""

from __future__ import annotations

import dataclasses
import re
from typing import Any

from deepcrew.chat.models import ChatMessage, Conversation
from deepcrew.chat.store import ChatStore
from deepcrew.content import extract_text
from deepcrew.exceptions import ChatError


class MongoChatStore(ChatStore):
    """
    Store conversations in MongoDB.

    Pass a connection ``url``, or an existing async ``database`` that you own.
    """

    def __init__(
        self,
        url: str | None = None,
        *,
        database_name: str = "deepcrew",
        database: Any | None = None,
    ) -> None:
        if (url is None) == (database is None):
            raise ChatError("Pass exactly one of url or database")
        self._client: Any | None = None
        if database is None:
            # pylint: disable=import-outside-toplevel  # optional or private
            try:
                from pymongo import (
                    AsyncMongoClient,
                )
            except ImportError as exc:
                raise ChatError(
                    "The pymongo package is not installed. "
                    "Install it with: pip install deepcrew-ai[mongo]"
                ) from exc
            self._client = AsyncMongoClient(url)
            database = self._client[database_name]
        self._conversations = database["deepcrew_conversations"]
        self._messages = database["deepcrew_messages"]
        self._indexed = False

    async def _ensure_indexes(self) -> None:
        if not self._indexed:
            await self._messages.create_index([("conversation_id", 1), ("created_at", 1)])
            await self._conversations.create_index([("updated_at", -1)])
            self._indexed = True

    async def save_conversation(self, conversation: Conversation) -> None:
        await self._ensure_indexes()
        document = dataclasses.asdict(conversation)
        document["_id"] = document.pop("id")
        await self._conversations.replace_one({"_id": conversation.id}, document, upsert=True)

    async def get_conversation(self, conversation_id: str) -> Conversation | None:
        document = await self._conversations.find_one({"_id": str(conversation_id)})
        return _conversation(document) if document else None

    async def list_conversations(
        self, query: str | None = None, limit: int = 50, offset: int = 0
    ) -> list[Conversation]:
        criteria: dict[str, Any] = {}
        if query:
            pattern = {"$regex": re.escape(query), "$options": "i"}
            matching = await self._messages.distinct("conversation_id", {"text": pattern})
            criteria = {"$or": [{"title": pattern}, {"_id": {"$in": matching}}]}
        cursor = self._conversations.find(criteria).sort("updated_at", -1)
        return [_conversation(d) async for d in cursor.skip(offset).limit(limit)]

    async def delete_conversation(self, conversation_id: str) -> None:
        await self._messages.delete_many({"conversation_id": str(conversation_id)})
        await self._conversations.delete_one({"_id": str(conversation_id)})

    async def add_message(self, message: ChatMessage) -> None:
        await self._ensure_indexes()
        document = dataclasses.asdict(message)
        document["message_id"] = document.pop("id")
        document["text"] = extract_text(message.message.get("content"))
        await self._messages.insert_one(document)

    async def get_messages(self, conversation_id: str) -> list[ChatMessage]:
        # _id (an ObjectId) breaks ties between messages created in the same tick.
        cursor = self._messages.find({"conversation_id": str(conversation_id)}).sort(
            [("created_at", 1), ("_id", 1)]
        )
        return [
            ChatMessage(
                id=d["message_id"],
                conversation_id=d["conversation_id"],
                parent_id=d["parent_id"],
                kind=d["kind"],
                message=d["message"],
                created_at=d["created_at"],
                metadata=d["metadata"],
            )
            async for d in cursor
        ]

    async def aclose(self) -> None:
        """Close the client, unless you passed your own database."""
        if self._client is not None:
            await self._client.close()


def _conversation(document: dict[str, Any]) -> Conversation:
    data = dict(document)
    data["id"] = data.pop("_id")
    return Conversation(**data)
