"""Knowledge: documents an agent can search and cite."""

from __future__ import annotations

from deepcrew.knowledge.base import Knowledge, SearchResult, split_text
from deepcrew.knowledge.loaders import load_text
from deepcrew.knowledge.store import (
    Chunk,
    InMemoryVectorStore,
    SQLiteVectorStore,
    VectorStore,
)

__all__ = [
    "Chunk",
    "InMemoryVectorStore",
    "Knowledge",
    "SQLiteVectorStore",
    "SearchResult",
    "VectorStore",
    "load_text",
    "split_text",
]
