from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, patch

import litellm

from deepcrew import Agent, ContextConfig, ContextManager, EventType, run_agent, tool
from deepcrew.context import OffloadToolResults, SlidingWindow, SummarizeHistory
from deepcrew.context.segments import split

MODEL = "openai/gpt-4o"


def _round(index: int, result: str = "ok") -> list[dict]:
    call = {"id": f"c{index}", "type": "function", "function": {"name": "f", "arguments": "{}"}}
    return [
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": f"c{index}", "content": result},
    ]


def _history(rounds: int, result: str = "ok") -> list[dict]:
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "do it"}]
    for index in range(rounds):
        messages += _round(index, result)
    return messages


def _assert_paired(messages: list[dict]) -> None:
    open_calls: set[str] = set()
    for message in messages:
        if message.get("role") == "tool":
            assert message["tool_call_id"] in open_calls
            open_calls.discard(message["tool_call_id"])
        else:
            assert not open_calls, "a tool call was separated from its result"
            open_calls = {c["id"] for c in message.get("tool_calls") or []}
    assert not open_calls


def test_split_keeps_system_the_request_and_whole_rounds():
    parts = split(_history(5), keep_recent=2)

    assert parts.system[0]["content"] == "sys"
    assert parts.request[0]["content"] == "do it"
    assert len(parts.recent) == 2 and all(len(g) == 2 for g in parts.recent)
    assert len(parts.old) == 3


async def test_every_strategy_preserves_call_result_pairs_and_input():
    original = _history(8, "x" * 20_000)
    snapshot = [dict(m) for m in original]
    manager = ContextManager(ContextConfig(keep_recent=2))

    with patch("litellm.acompletion", new=AsyncMock(side_effect=RuntimeError("no summary"))):
        result = await manager.compact(original, MODEL, allow_drop=True)

    assert result.tokens_after < result.tokens_before
    assert "sliding_window" in result.strategies
    _assert_paired(result.messages)
    assert original == snapshot


async def test_manual_compact_never_drops_history():
    manager = ContextManager(strategies=[SlidingWindow()])

    result = await manager.compact(_history(10), MODEL)

    assert not result.changed


async def test_offloaded_result_can_be_read_back():
    offload = OffloadToolResults(max_chars=100)
    text = "a" * 60 + "MIDDLE" + "b" * 600
    messages = [{"role": "user", "content": "q"}, *_round(1, text)]

    step = await offload.apply(messages, 1, MODEL)

    assert step is not None
    assert len(step.messages[-1]["content"]) < len(text)
    read = offload.tool_defs()[0]._callable
    assert "MIDDLE" in await read(tool_call_id="c1", offset=50)


async def test_summary_replaces_old_rounds(make_litellm_response):
    response = make_litellm_response("we did things")
    response.usage = None
    manager = ContextManager(ContextConfig(keep_recent=2), strategies=[SummarizeHistory()])

    with patch("litellm.acompletion", new=AsyncMock(return_value=response)):
        result = await manager.compact(_history(6), MODEL)

    assert result.summary == "we did things"
    assert [m["role"] for m in result.messages][:3] == ["system", "user", "user"]
    _assert_paired(result.messages)


async def test_prepare_does_nothing_below_the_trigger_or_without_a_window():
    messages = _history(2)

    assert not (await ContextManager().prepare(messages, MODEL)).changed
    assert not (await ContextManager().prepare(messages, "test/unknown")).changed


async def test_runner_compacts_and_keeps_the_full_transcript(make_stream_chunk, make_stream):
    @tool
    def big() -> str:
        return "word " * 5000

    async def fake(**kwargs):
        if not any(m.get("role") == "tool" for m in kwargs["messages"]):
            call = _FakeCall()
            return make_stream(make_stream_chunk(tool_calls=[call]))
        return make_stream(make_stream_chunk("done"))

    manager = ContextManager(
        ContextConfig(max_context_tokens=2000, keep_recent=1),
        strategies=[OffloadToolResults(max_chars=200)],
    )
    queue: asyncio.Queue = asyncio.Queue()
    agent = Agent(name="a", model=MODEL, tools=[big], context=manager)
    with patch("litellm.acompletion", new=AsyncMock(side_effect=fake)) as mock:
        result = await run_agent(agent, [{"role": "user", "content": "go"}], queue=queue)

    sent = mock.call_args.kwargs["messages"]
    assert "moved out of context" in next(m for m in sent if m["role"] == "tool")["content"]
    assert len(result.messages[1]["content"]) == 25_000
    assert "read_tool_result" in str(mock.call_args.kwargs["tools"])
    events = [queue.get_nowait().event for _ in range(queue.qsize())]
    assert EventType.COMPACTION_START in events and EventType.COMPACTION_DONE in events


async def test_runner_retries_once_when_the_provider_says_too_long(make_stream_chunk, make_stream):
    calls = []

    async def fake(**kwargs):
        calls.append(len(kwargs["messages"]))
        if len(calls) == 1:
            raise litellm.ContextWindowExceededError("too long", MODEL, "openai")
        return make_stream(make_stream_chunk("fine"))

    manager = ContextManager(ContextConfig(keep_recent=1), strategies=[SlidingWindow()])
    history = [{"role": "user", "content": str(i)} for i in range(6)]
    with patch("litellm.acompletion", new=AsyncMock(side_effect=fake)):
        result = await run_agent(Agent(name="a", model=MODEL, context=manager), history)

    assert result.text == "fine"
    assert calls[1] < calls[0]


class _FakeCall:
    index = 0
    id = "call_big"

    class function:
        name = "big"
        arguments = "{}"
