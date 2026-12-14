from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, patch

import pytest

from deepcrew import (
    Agent,
    ArtifactError,
    ChatSession,
    EventType,
    FileArtifactStore,
    InMemoryArtifactStore,
    StreamPolicy,
    run_agent,
)

MODEL = "openai/gpt-4o"


@pytest.fixture(params=["memory", "file"])
def store(request, tmp_path):
    return InMemoryArtifactStore() if request.param == "memory" else FileArtifactStore(tmp_path)


async def test_versions_are_kept_and_details_carried_over(store):
    await store.save("app.py", "print(1)", title="App", kind="code", language="python")
    second = await store.replace("app.py", "1", "2")

    assert (second.version, second.title, second.language) == (2, "App", "python")
    assert [a.content for a in await store.versions("app.py")] == ["print(1)", "print(2)"]
    assert (await store.get("app.py", 1)).content == "print(1)"
    assert await store.get("app.py", 3) is None
    assert [a.id for a in await store.list_artifacts()] == ["app.py"]


@pytest.mark.parametrize("old", ["missing", "a", ""])
async def test_replace_needs_exactly_one_match(store, old):
    await store.save("notes", "a a")

    with pytest.raises(ArtifactError, match="exactly once"):
        await store.replace("notes", old, "b")
    assert (await store.get("notes")).version == 1


@pytest.mark.parametrize("bad", ["../etc", "a/b", "a\\b", ".hidden", "UPPER", "con.txt", "x.", ""])
async def test_unsafe_ids_are_refused(store, bad):
    with pytest.raises(ArtifactError, match="Invalid artifact id"):
        await store.save(bad, "x")


async def test_parallel_saves_get_distinct_versions(store):
    await asyncio.gather(*[store.save("log", str(i)) for i in range(5)])

    assert [a.version for a in await store.versions("log")] == [1, 2, 3, 4, 5]


async def test_scopes_are_separate_and_cannot_escape_the_root(tmp_path):
    store = FileArtifactStore(tmp_path / "root")
    await store.scoped("../../outside").save("a", "1")

    assert await store.get("a") is None
    assert await store.scoped("../../outside").get("a") is not None
    assert [p.name for p in tmp_path.iterdir()] == ["root"]


async def test_file_store_survives_a_restart(tmp_path):
    await FileArtifactStore(tmp_path).save("report.md", "# Hi")

    assert (await FileArtifactStore(tmp_path).get("report.md")).content == "# Hi"


async def test_agent_writes_an_artifact_and_the_stream_shows_it(
    make_stream, make_stream_chunk, make_tool_chunk
):
    store = InMemoryArtifactStore()
    args = json.dumps({"artifact_id": "page.html", "content": "<p>hi</p>", "kind": "html"})
    replies = [
        make_stream(make_tool_chunk(("c1", "create_artifact", args))),
        make_stream(make_stream_chunk("done")),
    ]
    queue: asyncio.Queue = asyncio.Queue()

    with patch("litellm.acompletion", new=AsyncMock(side_effect=replies)):
        await run_agent(
            Agent(name="a", model=MODEL, artifacts=store),
            [{"role": "user", "content": "make a page"}],
            queue=queue,
        )

    events = [queue.get_nowait() for _ in range(queue.qsize())]
    [created] = [e for e in events if e.event == EventType.ARTIFACT_CREATED]
    assert created.data["content"] == "<p>hi</p>"
    assert created.data["tool_call_id"] == "c1"
    assert StreamPolicy.standard().allows(EventType.ARTIFACT_CREATED)
    assert (await store.get("page.html")).kind == "html"


async def test_each_conversation_has_its_own_artifacts(
    make_stream, make_stream_chunk, make_tool_chunk
):
    store = InMemoryArtifactStore()
    session = ChatSession(Agent(name="a", model=MODEL, artifacts=store))
    conversation = await session.create()
    args = json.dumps({"artifact_id": "a.txt", "content": "x"})
    replies = [
        make_stream(make_tool_chunk(("c1", "create_artifact", args))),
        make_stream(make_stream_chunk("done")),
    ]

    with patch("litellm.acompletion", new=AsyncMock(side_effect=replies)):
        await session.send(conversation.id, "write it")

    assert await store.get("a.txt") is None
    assert (await store.scoped(conversation.id).get("a.txt")).content == "x"
