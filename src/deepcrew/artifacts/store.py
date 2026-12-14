"""Versioned documents an agent writes: code, pages, reports."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path

from deepcrew.exceptions import ArtifactError

# Lowercase only, so two ids never collide on a case-insensitive file system.
_SAFE_NAME = re.compile(r"[a-z0-9](?:[a-z0-9_.-]{0,62}[a-z0-9_-])?")
_WINDOWS_DEVICES = re.compile(r"(?:con|prn|aux|nul|com\d|lpt\d)(?:\..*)?")


def _is_safe_name(name: str) -> bool:
    return bool(_SAFE_NAME.fullmatch(name)) and not _WINDOWS_DEVICES.fullmatch(name)


def check_artifact_id(artifact_id: str) -> str:
    """Return the id if it is usable as a file name everywhere, else raise."""
    if not _is_safe_name(artifact_id):
        raise ArtifactError(
            f"Invalid artifact id {artifact_id!r}: use up to 64 lowercase letters, digits, "
            "'-', '_' or '.', starting with a letter or digit."
        )
    return artifact_id


@dataclass
class Artifact:
    """One version of a document. Versions start at 1 and never change."""

    id: str
    content: str
    title: str = ""
    kind: str = "text"
    language: str = ""
    version: int = 1
    created_at: float = field(default_factory=time.time)


class ArtifactStore(ABC):
    """
    Keeps every version of every artifact.

    Implement :meth:`put`, :meth:`get`, :meth:`list_artifacts` and :meth:`scoped`
    to use your own storage.
    """

    def __init__(self) -> None:
        # Serialises "read latest, write next" for parallel tool calls.
        self._lock = asyncio.Lock()

    @abstractmethod
    async def put(self, artifact: Artifact) -> None:
        """Store one version; raise ArtifactError if that version already exists."""

    @abstractmethod
    async def get(self, artifact_id: str, version: int | None = None) -> Artifact | None:
        """A given version, or the latest; None if there is no such artifact."""

    @abstractmethod
    async def list_artifacts(self) -> list[Artifact]:
        """The latest version of each artifact, ordered by id."""

    @abstractmethod
    def scoped(self, namespace: str) -> ArtifactStore:
        """A separate set of artifacts, for example one per conversation."""

    async def versions(self, artifact_id: str) -> list[Artifact]:
        """Every version, oldest first."""
        latest = await self.get(artifact_id)
        if latest is None:
            return []
        found = [await self.get(artifact_id, v) for v in range(1, latest.version)]
        return [*(a for a in found if a is not None), latest]

    async def save(
        self,
        artifact_id: str,
        content: str,
        *,
        title: str = "",
        kind: str = "",
        language: str = "",
    ) -> Artifact:
        """Add a version. Empty title, kind and language are carried over."""
        async with self._lock:
            previous = await self.get(check_artifact_id(artifact_id))
            return await self._add(artifact_id, content, previous, (title, kind, language))

    async def replace(self, artifact_id: str, old: str, new: str) -> Artifact:
        """Add a version with ``old`` swapped for ``new``; ``old`` must occur exactly once."""
        async with self._lock:
            previous = await self.get(check_artifact_id(artifact_id))
            if previous is None:
                raise ArtifactError(f"There is no artifact {artifact_id!r}.")
            count = previous.content.count(old) if old else 0
            if count != 1:
                raise ArtifactError(
                    f"The text to replace occurs {count} times in {artifact_id!r}; "
                    "it must occur exactly once."
                )
            content = previous.content.replace(old, new)
            return await self._add(artifact_id, content, previous, ("", "", ""))

    async def _add(
        self,
        artifact_id: str,
        content: str,
        previous: Artifact | None,
        described: tuple[str, str, str],
    ) -> Artifact:
        title, kind, language = described
        artifact = Artifact(
            id=artifact_id,
            content=content,
            title=title or (previous.title if previous else artifact_id),
            kind=kind or (previous.kind if previous else "text"),
            language=language or (previous.language if previous else ""),
            version=previous.version + 1 if previous else 1,
        )
        await self.put(artifact)
        return artifact


class InMemoryArtifactStore(ArtifactStore):
    """Artifacts that last as long as the process."""

    def __init__(self) -> None:
        super().__init__()
        self._versions: dict[str, list[Artifact]] = {}
        self._scopes: dict[str, InMemoryArtifactStore] = {}

    async def put(self, artifact: Artifact) -> None:
        versions = self._versions.setdefault(artifact.id, [])
        if artifact.version != len(versions) + 1:
            raise ArtifactError(f"{artifact.id!r} version {artifact.version} is out of order.")
        versions.append(artifact)

    async def get(self, artifact_id: str, version: int | None = None) -> Artifact | None:
        versions = self._versions.get(artifact_id, [])
        if version is None:
            return versions[-1] if versions else None
        return versions[version - 1] if 0 < version <= len(versions) else None

    async def list_artifacts(self) -> list[Artifact]:
        return [self._versions[key][-1] for key in sorted(self._versions)]

    def scoped(self, namespace: str) -> ArtifactStore:
        return self._scopes.setdefault(namespace, InMemoryArtifactStore())


class FileArtifactStore(ArtifactStore):
    """One folder per artifact, one JSON file per version, under ``root``."""

    def __init__(self, root: str | Path) -> None:
        super().__init__()
        self.root = Path(root)

    async def put(self, artifact: Artifact) -> None:
        await asyncio.to_thread(self._write, artifact)

    async def get(self, artifact_id: str, version: int | None = None) -> Artifact | None:
        return await asyncio.to_thread(self._read, check_artifact_id(artifact_id), version)

    async def list_artifacts(self) -> list[Artifact]:
        return await asyncio.to_thread(self._read_all)

    def scoped(self, namespace: str) -> ArtifactStore:
        if not _is_safe_name(namespace):
            namespace = hashlib.sha256(namespace.encode()).hexdigest()[:32]
        return FileArtifactStore(self.root / "scopes" / namespace)

    def _folder(self, artifact_id: str) -> Path:
        return self.root / "artifacts" / check_artifact_id(artifact_id)

    def _write(self, artifact: Artifact) -> None:
        folder = self._folder(artifact.id)
        folder.mkdir(parents=True, exist_ok=True)
        try:
            with open(folder / f"{artifact.version}.json", "x", encoding="utf-8") as handle:
                json.dump(asdict(artifact), handle)
        except FileExistsError as exc:
            raise ArtifactError(
                f"{artifact.id!r} version {artifact.version} already exists."
            ) from exc

    def _read(self, artifact_id: str, version: int | None) -> Artifact | None:
        folder = self._folder(artifact_id)
        if version is None:
            stored = [int(p.stem) for p in folder.glob("*.json") if p.stem.isdigit()]
            version = max(stored, default=0)
        path = folder / f"{int(version)}.json"
        if not path.is_file():
            return None
        return Artifact(**json.loads(path.read_text(encoding="utf-8")))

    def _read_all(self) -> list[Artifact]:
        folder = self.root / "artifacts"
        if not folder.is_dir():
            return []
        names = sorted(p.name for p in folder.iterdir() if p.is_dir() and _is_safe_name(p.name))
        latest = (self._read(name, None) for name in names)
        return [a for a in latest if a is not None]
