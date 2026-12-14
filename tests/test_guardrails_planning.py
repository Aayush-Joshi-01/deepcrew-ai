from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, patch

import pytest

from deepcrew import (
    Agent,
    ChatSession,
    EventType,
    FunctionGuardrail,
    GuardrailError,
    Guardrails,
    InMemoryCheckpointer,
    LLMGuardrail,
    PlanningConfig,
    StreamPolicy,
    run_agent,
)

MODEL = "openai/gpt-4o"
ASK = [{"role": "user", "content": "go"}]


def no_secrets(text: str) -> bool | str:
    return "Remove the password." if "password" in text else True


def events_of(queue: asyncio.Queue, kind: EventType) -> list:
    items = [queue.get_nowait() for _ in range(queue.qsize())]
    return [e.data for e in items if e.event == kind]


def replies(make_stream, make_stream_chunk, *texts):
    return AsyncMock(side_effect=[make_stream(make_stream_chunk(t)) for t in texts])


async def test_rejected_answer_is_retried_with_the_feedback(make_stream, make_stream_chunk):
    llm = replies(make_stream, make_stream_chunk, "the password is x", "no secrets here")
    agent = Agent(
        name="a",
        model=MODEL,
        guardrails=Guardrails(output=[FunctionGuardrail(no_secrets)]),
    )
    queue: asyncio.Queue = asyncio.Queue()
    checkpointer = InMemoryCheckpointer()

    with patch("litellm.acompletion", new=llm):
        result = await run_agent(agent, ASK, queue=queue, checkpointer=checkpointer, run_id="r")

    assert result.text == "no secrets here"
    assert [m["content"] for m in result.messages] == ["no secrets here"]
    assert "Remove the password." in llm.call_args.kwargs["messages"][-1]["content"]
    [failed] = events_of(queue, EventType.GUARDRAIL_FAILED)
    assert (failed["stage"], failed["guardrail"], failed["will_retry"]) == (
        "output",
        "no_secrets",
        True,
    )
    assert StreamPolicy.chat().allows(EventType.GUARDRAIL_FAILED)
    assert (await checkpointer.latest("r")).state["rejections"] == 1


async def test_retries_run_out(make_stream, make_stream_chunk):
    llm = replies(make_stream, make_stream_chunk, "password", "password")
    rails = Guardrails(output=[FunctionGuardrail(no_secrets)], max_retries=1)

    refused = pytest.raises(GuardrailError, match="Remove the password")
    with patch("litellm.acompletion", new=llm), refused as error:
        await run_agent(Agent(name="a", model=MODEL, guardrails=rails), ASK)

    assert error.value.stage == "output" and llm.await_count == 2


async def test_rejected_input_never_reaches_the_model():
    async def refuse(text: str) -> bool:
        return False

    llm = AsyncMock()
    rails = Guardrails(input=[FunctionGuardrail(refuse)])

    with patch("litellm.acompletion", new=llm), pytest.raises(GuardrailError, match="Input"):
        await run_agent(Agent(name="a", model=MODEL, guardrails=rails), ASK)

    llm.assert_not_awaited()


async def test_chat_keeps_only_the_accepted_answer(make_stream, make_stream_chunk):
    llm = replies(make_stream, make_stream_chunk, "password", "fine")
    rails = Guardrails(output=[FunctionGuardrail(no_secrets)])
    session = ChatSession(Agent(name="a", model=MODEL, guardrails=rails))
    conversation = await session.create()

    with patch("litellm.acompletion", new=llm):
        await session.send(conversation.id, "hi")

    history = await session.history(conversation.id)
    assert [m.message["content"] for m in history] == ["hi", "fine"]


@pytest.mark.parametrize(
    ("reply", "passed"),
    [('{"passed": true}', True), ('{"passed": false, "reason": "rude"}', False), ("junk", False)],
)
async def test_llm_guardrail_fails_closed(make_litellm_response, reply, passed):
    llm = AsyncMock(return_value=make_litellm_response(reply))

    with patch("litellm.acompletion", new=llm):
        result = await LLMGuardrail("be polite").check("text", MODEL)

    assert result.passed is passed


async def test_llm_guardrail_fails_closed_on_errors():
    with patch("litellm.acompletion", new=AsyncMock(side_effect=RuntimeError)):
        assert not (await LLMGuardrail("be polite").check("text", MODEL)).passed


async def test_upfront_plan_and_updates_are_streamed(
    make_stream, make_stream_chunk, make_tool_chunk, make_litellm_response
):
    steps = [{"content": "look", "status": "completed"}, {"content": "", "status": "pending"}]
    llm = AsyncMock(
        side_effect=[
            make_litellm_response('{"steps": ["look", "write"]}'),
            make_stream(make_tool_chunk(("c1", "update_plan", json.dumps({"steps": steps})))),
            make_stream(make_stream_chunk("done")),
        ]
    )
    agent = Agent(name="a", model=MODEL, planning=PlanningConfig(upfront=True))
    queue: asyncio.Queue = asyncio.Queue()

    with patch("litellm.acompletion", new=llm):
        await run_agent(agent, ASK, queue=queue)

    first, second = events_of(queue, EventType.PLAN_UPDATED)
    assert [s["content"] for s in first["steps"]] == ["look", "write"]
    assert second["steps"] == [{"content": "look", "status": "completed"}]
    sent = llm.call_args.kwargs["messages"]
    assert "[ ] write" in sent[0]["content"] and sent[1] == ASK[0]
    assert sent[-1]["content"] == "[x] look"


async def test_failed_planning_does_not_stop_the_run(make_stream, make_stream_chunk):
    llm = AsyncMock(side_effect=[RuntimeError, make_stream(make_stream_chunk("ok"))])
    agent = Agent(name="a", model=MODEL, planning=PlanningConfig(upfront=True))

    with patch("litellm.acompletion", new=llm):
        assert (await run_agent(agent, ASK)).text == "ok"
