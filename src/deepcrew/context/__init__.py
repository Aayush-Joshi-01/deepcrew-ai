"""Context compaction: keep a long conversation inside the model's window."""

from __future__ import annotations

from .manager import CompactionResult, ContextConfig, ContextManager
from .strategies import (
    ClearOldToolResults,
    CompactionStrategy,
    OffloadToolResults,
    SlidingWindow,
    SummarizeHistory,
)

__all__ = [
    "ClearOldToolResults",
    "CompactionResult",
    "CompactionStrategy",
    "ContextConfig",
    "ContextManager",
    "OffloadToolResults",
    "SlidingWindow",
    "SummarizeHistory",
]
