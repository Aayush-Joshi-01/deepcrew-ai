"""The storage interface behind ChatSession, and its in-memory version."""

from __future__ import annotations

import copy
from abc import ABC, abstractmethod

from deepcrew.chat.models import ChatMessage, Conversation
from deepcrew.content import extract_text


def escape_like(text: str) -> str:
    """Make ``text`` literal inside a SQL LIKE pattern (backslash escape)."""
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


class ChatStore(ABC):
    """Where conversations live. Implementations must return copies, not live objects."""

    @abstractmethod
    async def save_conversation(self, conversation: Conversation) -> None:
        """Insert or replace a conversation."""

    @abstractmethod
    async def get_conversation(self, conversation_id: str) -> Conversation | None:
        """The conversation, or None if there is no such id."""

    @abstractmethod
    async def list_conversations(
        self, query: str | None = None, limit: int = 50, offset: int = 0
    ) -> list[Conversation]:
        """Most recently updated first; ``query`` matches titles and message text."""

    @abstractmethod
    async def delete_conversation(self, conversation_id: str) -> None:
        """Remove a conversation and its messages."""

    @abstractmethod
    async def add_message(self, message: ChatMessage) -> None:
        """Append a message to its conversation."""

    @abstractmethod
    async def get_messages(self, conversation_id: str) -> list[ChatMessage]:
        """Every message of every branch, oldest first."""


class InMemoryChatStore(ChatStore):
    """Keeps everything in process memory; for tests and throwaway sessions."""

    def __init__(self) -> None:
        self._conversations: dict[str, Conversation] = {}
        self._messages: dict[str, list[ChatMessage]] = {}

    async def save_conversation(self, conversation: Conversation) -> None:
        self._conversations[conversation.id] = copy.deepcopy(conversation)

    async def get_conversation(self, conversation_id: str) -> Conversation | None:
        return copy.deepcopy(self._conversations.get(conversation_id))

    async def list_conversations(
        self, query: str | None = None, limit: int = 50, offset: int = 0
    ) -> list[Conversation]:
        found = [c for c in self._conversations.values() if self._matches(c, query)]
        found.sort(key=lambda c: c.updated_at, reverse=True)
        return copy.deepcopy(found[offset : offset + limit])

    async def delete_conversation(self, conversation_id: str) -> None:
        self._conversations.pop(conversation_id, None)
        self._messages.pop(conversation_id, None)

    async def add_message(self, message: ChatMessage) -> None:
        self._messages.setdefault(message.conversation_id, []).append(copy.deepcopy(message))

    async def get_messages(self, conversation_id: str) -> list[ChatMessage]:
        return copy.deepcopy(self._messages.get(conversation_id, []))

    def _matches(self, conversation: Conversation, query: str | None) -> bool:
        if not query:
            return True
        needle = query.lower()
        texts = [conversation.title or ""] + [
            extract_text(m.message.get("content")) for m in self._messages.get(conversation.id, [])
        ]
        return any(needle in text.lower() for text in texts)
