"""
Split a message list into the parts compaction may and may not touch.

The unit is a *group*: an assistant message with tool calls together with its
tool results, or any other single message. Strategies only ever move or drop
whole groups, so a tool call is never separated from its result.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

Message = dict[str, Any]
Group = list[Message]


@dataclass
class Segments:
    """``system`` and ``recent`` are kept verbatim; ``old`` may be compacted."""

    system: list[Message]
    old: list[Group]
    # The latest user request, when it is older than the recent window.
    request: Group
    recent: list[Group]

    def old_messages(self) -> list[Message]:
        """The compactable messages, flattened."""
        return [m for group in self.old for m in group]

    def assemble(self, replacement: list[Message]) -> list[Message]:
        """Rebuild the list with ``replacement`` standing in for ``old``."""
        recent = [m for group in self.recent for m in group]
        return [*self.system, *replacement, *self.request, *recent]


def group_messages(messages: list[Message]) -> list[Group]:
    """Group each assistant tool call with its results."""
    groups: list[Group] = []
    for message in messages:
        follows_call = bool(groups) and "tool_calls" in groups[-1][0]
        if message.get("role") == "tool" and follows_call:
            groups[-1].append(message)
        else:
            groups.append([message])
    return groups


def split(messages: list[Message], keep_recent: int) -> Segments:
    """Separate what must be kept from what may be compacted."""
    start = 0
    while start < len(messages) and messages[start].get("role") == "system":
        start += 1
    groups = group_messages(messages[start:])
    cut = max(len(groups) - max(keep_recent, 1), 0)
    old, recent = groups[:cut], groups[cut:]

    request: Group = []
    if not any(g[0].get("role") == "user" for g in recent):
        for index in range(len(old) - 1, -1, -1):
            if old[index][0].get("role") == "user":
                request = old.pop(index)
                break
    return Segments(messages[:start], old, request, recent)
