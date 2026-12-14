"""Where document chunks and their embeddings are kept."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

from deepcrew.sqlite_db import SQLiteDatabase

_SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks (
    source TEXT NOT NULL, position INTEGER NOT NULL, text TEXT NOT NULL, embedding TEXT,
    PRIMARY KEY (source, position)
);
"""


@dataclass
class Chunk:
    """A passage of one document."""

    source: str
    position: int
    text: str
    embedding: list[float] | None = None


class VectorStore(ABC):
    """
    Holds chunks. The built-in stores are scanned in full on each search, which
    suits thousands of chunks; implement this over a vector database for more.
    """

    @abstractmethod
    async def replace(self, source: str, chunks: list[Chunk]) -> None:
        """Store a document's chunks, dropping any it had before."""

    @abstractmethod
    async def delete(self, source: str) -> None:
        """Forget a document."""

    @abstractmethod
    async def all_chunks(self) -> list[Chunk]:
        """Every chunk."""


class InMemoryVectorStore(VectorStore):
    """Chunks that last as long as the process."""

    def __init__(self) -> None:
        self._documents: dict[str, list[Chunk]] = {}

    async def replace(self, source: str, chunks: list[Chunk]) -> None:
        self._documents[source] = list(chunks)

    async def delete(self, source: str) -> None:
        self._documents.pop(source, None)

    async def all_chunks(self) -> list[Chunk]:
        return [chunk for chunks in self._documents.values() for chunk in chunks]


class SQLiteVectorStore(VectorStore):
    """Chunks in one database file."""

    def __init__(self, path: str | Path) -> None:
        self._db = SQLiteDatabase(path, _SCHEMA)

    async def replace(self, source: str, chunks: list[Chunk]) -> None:
        await self.delete(source)
        for chunk in chunks:
            embedding = json.dumps(chunk.embedding) if chunk.embedding else None
            await self._db.query(
                "INSERT INTO chunks VALUES (?, ?, ?, ?)",
                (chunk.source, chunk.position, chunk.text, embedding),
            )

    async def delete(self, source: str) -> None:
        await self._db.query("DELETE FROM chunks WHERE source = ?", (source,))

    async def all_chunks(self) -> list[Chunk]:
        rows = await self._db.query("SELECT * FROM chunks ORDER BY source, position")
        chunks = []
        for row in rows:
            fields = dict(row)
            fields["embedding"] = json.loads(fields["embedding"] or "null")
            chunks.append(Chunk(**fields))
        return chunks
