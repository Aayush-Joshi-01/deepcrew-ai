from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, patch

from pydantic import BaseModel

from deepcrew import Agent, ChatSession, EventType, run_agent
from deepcrew.followups import FollowUpFilter

REPLY = (
    "Pelicans eat fish.\n\n<follow_ups>\n- How big are they?\n"
    "2. Where do they nest?\n\nExtra one?\n</follow_ups>"
)
USER = [{"role": "user", "content": "q"}]


def _feed(chunks: list[str], limit: int = 5) -> tuple[str, list[str]]:
    splitter = FollowUpFilter(limit)
    shown = "".join(splitter.feed(c) for c in chunks) + splitter.flush()
    return shown, splitter.questions()


def test_tag_is_hidden_however_the_stream_is_cut():
    for size in (1, 3, 7, len(REPLY)):
        chunks = [REPLY[i : i + size] for i in range(0, len(REPLY), size)]
        shown, questions = _feed(chunks, limit=2)

        assert shown == "Pelicans eat fish.\n\n"
        assert questions == ["How big are they?", "Where do they nest?"]


def test_text_that_only_looks_like_the_tag_is_kept():
    assert _feed(["a <follow", "ing> b <"]) == ("a <following> b <", [])


def test_unclosed_block_still_yields_questions():
    assert _feed(["x<follow_ups>\nWhy?"]) == ("x", ["Why?"])


async def test_one_call_returns_answer_and_suggestions(make_stream_chunk, make_stream):
    stream = make_stream(*[make_stream_chunk(REPLY[i : i + 4]) for i in range(0, len(REPLY), 4)])
    mock = AsyncMock(return_value=stream)
    queue: asyncio.Queue = asyncio.Queue()
    agent = Agent(name="a", model="openai/gpt-4o", follow_up_questions=2)
    with patch("litellm.acompletion", new=mock):
        result = await run_agent(agent, USER, queue=queue)

    assert mock.await_count == 1
    assert result.text == "Pelicans eat fish."
    assert result.follow_ups == ["How big are they?", "Where do they nest?"]
    assert result.messages[-1]["content"] == "Pelicans eat fish."
    events = [queue.get_nowait() for _ in range(queue.qsize())]
    streamed = "".join(e.data["chunk"] for e in events if e.event == EventType.TEXT_DELTA)
    assert streamed.rstrip() == "Pelicans eat fish."
    assert next(e for e in events if e.event == EventType.FOLLOW_UPS).data["questions"]


async def test_chat_keeps_suggestions_with_the_reply(make_stream_chunk, make_stream):
    chat = ChatSession(Agent(name="a", model="openai/gpt-4o", follow_up_questions=3))
    conversation = await chat.create()
    stream = make_stream(make_stream_chunk("Hi.<follow_ups>More?</follow_ups>"))
    with patch("litellm.acompletion", new=AsyncMock(return_value=stream)):
        events = [e async for e in chat.stream(conversation.id, "hello")]

    assert events[-1].data["follow_ups"] == ["More?"]
    assert (await chat.history(conversation.id))[-1].metadata["follow_ups"] == ["More?"]


async def test_structured_output_skips_suggestions(make_stream_chunk, make_stream):
    class Answer(BaseModel):
        n: int

    mock = AsyncMock(return_value=make_stream(make_stream_chunk('{"n": 1}')))
    agent = Agent(name="a", model="openai/gpt-4o", response_model=Answer, follow_up_questions=3)
    with patch("litellm.acompletion", new=mock):
        result = await run_agent(agent, USER)

    assert result.follow_ups == []
    assert "follow_ups" not in str(mock.call_args.kwargs["messages"])
