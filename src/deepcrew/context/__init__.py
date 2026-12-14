"""Context compaction: keep a long conversation inside the model's window."""

from __future__ import annotations

from deepcrew.context.manager import CompactionResult, ContextConfig, ContextManager
from deepcrew.context.strategies import (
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
