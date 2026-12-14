"""Persistent, branching chat conversations on top of :func:`~deepcrew.run_agent`."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from deepcrew.chat.models import ChatMessage, Conversation
from deepcrew.chat.session import ChatSession
from deepcrew.chat.sqlite_store import SQLiteChatStore
from deepcrew.chat.store import ChatStore, InMemoryChatStore

if TYPE_CHECKING:
    from deepcrew.chat.mongo_store import MongoChatStore
    from deepcrew.chat.postgres_store import PostgresChatStore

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


_LAZY = {
    "MongoChatStore": "deepcrew.chat.mongo_store",
    "PostgresChatStore": "deepcrew.chat.postgres_store",
}


def __getattr__(name: str) -> Any:
    """Expose optional-dependency classes without importing their packages eagerly."""
    if name in _LAZY:
        return getattr(importlib.import_module(_LAZY[name]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
