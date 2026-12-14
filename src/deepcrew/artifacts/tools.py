"""The tools a model uses to write and read artifacts."""

from __future__ import annotations

from deepcrew.artifacts.store import Artifact, ArtifactStore
from deepcrew.exceptions import ArtifactError
from deepcrew.logging_config import get_logger
from deepcrew.tool_context import get_tool_context
from deepcrew.tools import fn_to_tool_def
from deepcrew.types import EventType, ToolDef

log = get_logger("artifacts")


def _announce(artifact: Artifact, event: EventType) -> str:
    """Tell the stream and the log about a new version; returns the model's receipt."""
    log.info(
        "artifact saved",
        event=event.value,
        artifact_id=artifact.id,
        version=artifact.version,
        size=len(artifact.content),
    )
    context = get_tool_context()
    if context:
        context.emit(
            {
                "artifact_id": artifact.id,
                "version": artifact.version,
                "title": artifact.title,
                "kind": artifact.kind,
                "language": artifact.language,
                "content": artifact.content,
            },
            event,
        )
    return f"Saved {artifact.id!r} as version {artifact.version}."


def artifact_tool_defs(store: ArtifactStore) -> list[ToolDef]:
    """``create_artifact``, ``update_artifact`` and ``read_artifact`` over ``store``."""

    async def create_artifact(
        artifact_id: str,
        content: str,
        title: str = "",
        kind: str = "text",
        language: str = "",
    ) -> str:
        """
        Write a substantial, self-contained document the user will keep or reuse.

        artifact_id: short lowercase name such as "report.md"; reusing one rewrites it
        content: the complete document
        title: human-readable name
        kind: one of text, markdown, code, html, svg
        language: programming language, when kind is code
        """
        artifact = await store.save(artifact_id, content, title=title, kind=kind, language=language)
        event = EventType.ARTIFACT_CREATED
        if artifact.version > 1:
            event = EventType.ARTIFACT_UPDATED
        return _announce(artifact, event)

    async def update_artifact(artifact_id: str, old_text: str, new_text: str) -> str:
        """
        Change part of an artifact without rewriting all of it.

        artifact_id: the artifact to change
        old_text: exact text to replace; it must occur exactly once
        new_text: what to put in its place
        """
        artifact = await store.replace(artifact_id, old_text, new_text)
        return _announce(artifact, EventType.ARTIFACT_UPDATED)

    async def read_artifact(artifact_id: str, version: int = 0) -> str:
        """
        Read an artifact back.

        artifact_id: the artifact to read
        version: an earlier version number, or 0 for the latest
        """
        artifact = await store.get(artifact_id, version or None)
        if artifact is None:
            known = ", ".join(a.id for a in await store.list_artifacts()) or "none"
            raise ArtifactError(f"No artifact {artifact_id!r}. Existing artifacts: {known}.")
        return artifact.content

    return [fn_to_tool_def(fn) for fn in (create_artifact, update_artifact, read_artifact)]
