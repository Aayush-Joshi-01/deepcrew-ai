from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from docx import Document
from pypdf import PdfWriter

from deepcrew import (
    Agent,
    EventType,
    Knowledge,
    KnowledgeError,
    SQLiteVectorStore,
    run_agent,
)
from deepcrew.knowledge import load_text, split_text

MODEL = "openai/gpt-4o"


async def _embed(**kwargs):
    """A two-dimensional embedding: how much each text is about cats and cars."""
    return SimpleNamespace(
        data=[{"embedding": [t.count("cat"), t.count("car") + 0.01]} for t in kwargs["input"]]
    )


def test_split_text_overlaps_and_prefers_word_breaks():
    words = " ".join(f"word{i}" for i in range(200))

    pieces = split_text(words, size=100, overlap=20)

    assert all(len(p) <= 100 and p in words for p in pieces)
    assert pieces[0].split()[-1] in pieces[1]
    assert split_text("short") == ["short"] and split_text("  ") == []
    with pytest.raises(KnowledgeError):
        split_text("x", size=10, overlap=10)


def test_loaders(tmp_path):
    (tmp_path / "a.csv").write_text("name,age\nAda,36\nBo,\n", encoding="utf-8")
    (tmp_path / "a.html").write_text(
        "<p>Shown</p><script>hidden()</script><style>p{}</style>", encoding="utf-8"
    )
    word = Document()
    word.add_paragraph("From Word")
    word.save(tmp_path / "a.docx")
    pdf = PdfWriter()
    pdf.add_blank_page(width=72, height=72)
    pdf.write(tmp_path / "a.pdf")

    assert load_text(tmp_path / "a.csv") == "name: Ada; age: 36\n\nname: Bo"
    assert load_text(tmp_path / "a.html") == "Shown"
    assert load_text(tmp_path / "a.docx") == "From Word"
    assert load_text(tmp_path / "a.pdf") == ""
    with pytest.raises(KnowledgeError, match="No file"):
        load_text(tmp_path / "missing.txt")


async def test_keyword_search_ranks_rarer_words_higher(tmp_path):
    knowledge = Knowledge()
    await knowledge.add_text("The office opens at nine.", "hours.md")
    await knowledge.add_text("The office cat is called Miso.", "pets.md")

    best, *_ = await knowledge.search("what is the office cat called")

    assert best.citation == "pets.md#0"
    assert await knowledge.search("zebra") == []
    await knowledge.remove("pets.md")
    assert [r.source for r in await knowledge.search("office")] == ["hours.md"]


async def test_embedding_search_persists_and_replaces(tmp_path):
    database = tmp_path / "docs.db"
    with patch("litellm.aembedding", new=_embed):
        first = Knowledge("test/embed", store=SQLiteVectorStore(database))
        await first.add_text("cat cat", "animals")
        await first.add_text("car car", "vehicles")
        await first.add_text("cat", "animals")

        again = Knowledge("test/embed", store=SQLiteVectorStore(database), top_k=1)
        [hit] = await again.search("cat")

    assert (hit.source, hit.text) == ("animals", "cat")


async def test_switching_embedding_models_is_reported():
    knowledge = Knowledge()
    await knowledge.add_text("plain", "a")
    knowledge.embedding_model = "test/embed"

    refused = pytest.raises(KnowledgeError, match="different embedding model")
    with patch("litellm.aembedding", new=_embed), refused:
        await knowledge.search("plain")


async def test_agent_searches_and_gets_citations(make_stream, make_stream_chunk, make_tool_chunk):
    knowledge = Knowledge()
    await knowledge.add_text("The launch code name is Heron.", "plan.md")
    args = json.dumps({"query": "launch code name"})
    llm = AsyncMock(
        side_effect=[
            make_stream(make_tool_chunk(("c1", "search_knowledge", args))),
            make_stream(make_stream_chunk("Heron [plan.md#0]")),
        ]
    )
    queue: asyncio.Queue = asyncio.Queue()

    with patch("litellm.acompletion", new=llm):
        await run_agent(
            Agent(name="a", model=MODEL, knowledge=knowledge),
            [{"role": "user", "content": "code name?"}],
            queue=queue,
        )

    events = [queue.get_nowait() for _ in range(queue.qsize())]
    [found] = [e for e in events if e.event == EventType.KNOWLEDGE_RETRIEVED]
    assert found.data["sources"] == ["plan.md#0"]
    assert llm.call_args.kwargs["messages"][-1]["content"].startswith("[plan.md#0]")
