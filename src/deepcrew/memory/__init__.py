"""Memory providers: where agents keep what they learn."""

import importlib
from typing import TYPE_CHECKING, Any

from deepcrew.memory.base import MemoryProvider
from deepcrew.memory.file import FileMemoryProvider
from deepcrew.memory.inmemory import InMemoryProvider

if TYPE_CHECKING:
    from deepcrew.memory.redis_provider import RedisMemoryProvider

__all__ = ["FileMemoryProvider", "InMemoryProvider", "MemoryProvider", "RedisMemoryProvider"]


_LAZY = {
    "RedisMemoryProvider": "deepcrew.memory.redis_provider",
}


def __getattr__(name: str) -> Any:
    """Expose optional-dependency classes without importing their packages eagerly."""
    if name in _LAZY:
        return getattr(importlib.import_module(_LAZY[name]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
