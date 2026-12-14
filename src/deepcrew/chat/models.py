"""Conversations and messages as they are stored."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal


def new_id() -> str:
    """A random identifier for a conversation or message."""
    return uuid.uuid4().hex


@dataclass
class Conversation:
    """One chat thread. ``head_id`` is the last message of the branch being shown."""

    id: str = field(default_factory=new_id)
    title: str | None = None
    model: str | None = None
    system_prompt: str | None = None
    head_id: str | None = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ChatMessage:
    """
    A stored message. Messages form a tree through ``parent_id``; editing or
    regenerating adds a sibling instead of overwriting.

    ``kind="summary"`` records a compaction: its ``parent_id`` is the last
    message it covers, and it is never part of a branch itself.
    """

    conversation_id: str
    message: dict[str, Any]
    parent_id: str | None = None
    kind: Literal["message", "summary"] = "message"
    id: str = field(default_factory=new_id)
    created_at: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def role(self) -> str:
        """The wrapped message's role."""
        return str(self.message.get("role", ""))
