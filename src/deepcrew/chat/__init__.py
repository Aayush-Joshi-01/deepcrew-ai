"""Persistent, branching chat conversations on top of :func:`~deepcrew.run_agent`."""

from __future__ import annotations

from typing import Any

from .models import ChatMessage, Conversation
from .session import ChatSession
from .sqlite_store import SQLiteChatStore
from .store import ChatStore, InMemoryChatStore

__all__ = [
    "ChatMessage",
    "ChatSession",
    "ChatStore",
    "Conversation",
    "InMemoryChatStore",
    "MongoChatStore",
    "PostgresChatStore",
    "SQLiteChatStore",
]


def __getattr__(name: str) -> Any:
    """Expose the stores with optional dependencies without importing them eagerly."""
    if name == "MongoChatStore":
        from .mongo_store import MongoChatStore

        return MongoChatStore
    if name == "PostgresChatStore":
        from .postgres_store import PostgresChatStore

        return PostgresChatStore
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
