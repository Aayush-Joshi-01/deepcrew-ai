from __future__ import annotations

import asyncio
import json
import os
from unittest.mock import AsyncMock, patch

import pytest

from deepcrew import (
    Agent,
    ChatError,
    ChatSession,
    ContextConfig,
    ContextManager,
    ConversationNotFoundError,
    EventType,
    InMemoryChatStore,
    MongoChatStore,
    PostgresChatStore,
    SQLiteChatStore,
    run_agent,
    tool,
)
from deepcrew.context import SummarizeHistory

_SERVERS = {
    "postgres": "DEEPCREW_TEST_POSTGRES_URL",
    "mongo": "DEEPCREW_TEST_MONGO_URL",
}


# Each server's tests empty one shared database, so they must not run side by side.
_SERVER_PARAMS = [pytest.param(name, marks=pytest.mark.xdist_group(name)) for name in _SERVERS]


@pytest.fixture(params=["memory", "sqlite", *_SERVER_PARAMS])
async def store(request, tmp_path):
    """Every store must behave the same. Server stores need their URL set."""
    if request.param == "memory":
        yield InMemoryChatStore()
        return
    if request.param == "sqlite":
        yield SQLiteChatStore(tmp_path / "chat.db")
        return
    url = os.environ.get(_SERVERS[request.param])
    if not url:
        pytest.skip(f"set {_SERVERS[request.param]} to test against a server")
    if request.param == "postgres":
        server = PostgresChatStore(url)
    else:
        server = MongoChatStore(url, database_name="deepcrew_test")
    await _empty(server)
    yield server
    await _empty(server)
    await server.aclose()


async def _empty(store) -> None:
    for conversation in await store.list_conversations(limit=1000):
        await store.delete_conversation(conversation.id)


@pytest.fixture
def llm(make_stream_chunk, make_stream):
    """Answer every streamed call with reply-1, reply-2, ..."""
    count = 0

    async def fake(**_kwargs):
        nonlocal count
        count += 1
        return make_stream(make_stream_chunk(f"reply-{count}"))

    with patch("litellm.acompletion", new=AsyncMock(side_effect=fake)) as mock:
        yield mock


def _session(store, **agent_kwargs) -> ChatSession:
    return ChatSession(Agent(name="bot", model="openai/gpt-4o", **agent_kwargs), store)


async def _consume(stream) -> list:
    return [event async for event in stream]


def _texts(history) -> list[str]:
    return [m.message["content"] for m in history]


async def test_turns_are_persisted_and_sent_back(store, llm):
    chat = _session(store)
    conversation = await chat.create()

    events = await _consume(chat.stream(conversation.id, "first question"))
    await chat.send(conversation.id, "second")

    assert events[-1].event == EventType.DONE
    assert events[-1].data["conversation_id"] == conversation.id
    assert (await chat.get(conversation.id)).title == "first question"
    assert _texts(await chat.history(conversation.id)) == [
        "first question",
        "reply-1",
        "second",
        "reply-2",
    ]
    assert [m["content"] for m in llm.call_args.kwargs["messages"]] == [
        "first question",
        "reply-1",
        "second",
    ]


async def test_regenerate_edit_and_switch_keep_every_branch(store, llm):
    chat = _session(store)
    conversation = await chat.create()
    await chat.send(conversation.id, "q")
    first_answer = (await chat.history(conversation.id))[-1]

    await _consume(chat.regenerate(conversation.id))
    assert _texts(await chat.history(conversation.id)) == ["q", "reply-2"]
    assert len(await chat.siblings(conversation.id, first_answer.id)) == 2

    question = (await chat.history(conversation.id))[0]
    await _consume(chat.edit(conversation.id, question.id, "q2"))
    assert _texts(await chat.history(conversation.id)) == ["q2", "reply-3"]

    await chat.switch_branch(conversation.id, first_answer.id)
    assert _texts(await chat.history(conversation.id)) == ["q", "reply-1"]


async def test_model_switch_fork_search_export_delete(store, llm):
    chat = _session(store)
    conversation = await chat.create(title="Alpha", system_prompt="be brief")
    await chat.set_model(conversation.id, "anthropic/claude-sonnet-4-5")
    await chat.send(conversation.id, "tell me about pelicans")

    assert llm.call_args.kwargs["model"] == "anthropic/claude-sonnet-4-5"
    assert llm.call_args.kwargs["messages"][0] == {"role": "system", "content": "be brief"}

    history = await chat.history(conversation.id)
    fork = await chat.fork(conversation.id, history[0].id)
    assert _texts(await chat.history(fork.id)) == ["tell me about pelicans"]

    assert {c.id for c in await chat.list_conversations("pelican")} == {conversation.id, fork.id}
    assert await chat.list_conversations("100%") == []
    assert "## Assistant\n\nreply-1" in await chat.export(conversation.id)
    assert json.loads(await chat.export(conversation.id, "json"))["messages"]

    await chat.delete(conversation.id)
    with pytest.raises(ConversationNotFoundError):
        await chat.get(conversation.id)


async def test_history_survives_a_new_store_instance(tmp_path, llm):
    path = tmp_path / "chat.db"
    chat = _session(SQLiteChatStore(path))
    conversation = await chat.create()
    await chat.send(conversation.id, "remember me")

    reopened = _session(SQLiteChatStore(path))

    assert _texts(await reopened.history(conversation.id)) == ["remember me", "reply-1"]


async def test_cancelled_turn_keeps_completed_rounds(make_stream_chunk, make_stream):
    started = asyncio.Event()

    @tool
    def quick() -> str:
        return "quick-result"

    async def fake(**kwargs):
        if not any(m.get("role") == "tool" for m in kwargs["messages"]):
            return make_stream(make_stream_chunk(tool_calls=[_Call()]))

        async def slow():
            yield make_stream_chunk("half an ans")
            started.set()
            await asyncio.sleep(60)

        return slow()

    chat = _session(InMemoryChatStore(), tools=[quick])
    conversation = await chat.create()
    with patch("litellm.acompletion", new=AsyncMock(side_effect=fake)):
        task = asyncio.create_task(_consume(chat.stream(conversation.id, "go")))
        await started.wait()
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    history = await chat.history(conversation.id)
    assert [m.role for m in history] == ["user", "assistant", "tool", "assistant"]
    assert history[-1].message["content"] == "half an ans"
    assert history[-1].metadata["interrupted"] is True


async def test_provider_error_is_reported_and_the_question_kept():
    chat = _session(InMemoryChatStore())
    conversation = await chat.create()

    with patch("litellm.acompletion", new=AsyncMock(side_effect=RuntimeError("down"))):
        events = await _consume(chat.stream(conversation.id, "q"))

    assert events[-1].event == EventType.ERROR
    assert _texts(await chat.history(conversation.id)) == ["q"]


async def test_compaction_summary_is_stored_and_reused(store, llm, make_litellm_response):
    manager = ContextManager(ContextConfig(keep_recent=2), strategies=[SummarizeHistory()])
    chat = ChatSession(Agent(name="bot", model="openai/gpt-4o"), store, context=manager)
    conversation = await chat.create()
    for text in ("one", "two", "three"):
        await chat.send(conversation.id, text)
    summary = make_litellm_response("earlier: one and two")
    summary.usage = None

    with patch("litellm.acompletion", new=AsyncMock(return_value=summary)):
        result = await chat.compact(conversation.id)

    assert result.summary == "earlier: one and two"
    assert len(await chat.history(conversation.id)) == 6  # nothing was deleted
    await chat.send(conversation.id, "four")
    sent = [m["content"] for m in llm.call_args.kwargs["messages"]]
    assert "earlier: one and two" in sent[0]
    assert "one" not in sent[1:]


async def test_invalid_operations(store, llm):
    chat = _session(store)
    conversation = await chat.create()

    with pytest.raises(ChatError):
        await _consume(chat.regenerate(conversation.id))
    with pytest.raises(ChatError):
        await chat.export(conversation.id, "pdf")
    with pytest.raises(ChatError):
        await chat.switch_branch(conversation.id, "missing")


class _Call:
    index = 0
    id = "call_1"

    class function:
        name = "quick"
        arguments = "{}"


async def test_managing_history_yourself_needs_no_store(llm):
    """Opting out of ChatSession: keep the messages wherever you like."""
    agent = Agent(name="bot", model="openai/gpt-4o")
    my_database = [{"role": "user", "content": "first"}]

    result = await run_agent(agent, my_database)
    my_database += [*result.messages, {"role": "user", "content": "second"}]
    await run_agent(agent, json.loads(json.dumps(my_database)))

    assert [m["content"] for m in llm.call_args.kwargs["messages"]] == [
        "first",
        "reply-1",
        "second",
    ]
