from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from deepcrew import (
    Agent,
    EventType,
    ObservabilityConfig,
    RunTelemetry,
    StreamPolicy,
    get_tool_context,
    queue_to_stream,
    register_model,
    run_agent,
    tool,
)
from deepcrew.models import clear_model_cache

USER = [{"role": "user", "content": "go"}]


@pytest.fixture(autouse=True)
def _clean_catalog():
    clear_model_cache()
    yield
    clear_model_cache()


def _tool_call(name: str, arguments: str, call_id: str = "call_1"):
    tc = MagicMock()
    tc.index = 0
    tc.id = call_id
    tc.function.name = name
    tc.function.arguments = arguments
    return tc


def _drain(queue: asyncio.Queue) -> list:
    events = []
    while not queue.empty():
        events.append(queue.get_nowait())
    return events


@pytest.fixture
def scripted(make_stream_chunk, make_stream):
    """Patch litellm so each LLM call returns the next scripted turn."""

    def _script(*turns):
        remaining = list(turns)

        async def fake(**_kwargs):
            turn = remaining.pop(0)
            if isinstance(turn, str):
                return make_stream(make_stream_chunk(turn))
            return make_stream(make_stream_chunk(tool_calls=[turn]))

        return patch("litellm.acompletion", new=AsyncMock(side_effect=fake))

    return _script


async def test_result_messages_form_a_replayable_transcript(scripted):
    @tool
    def add(a: int, b: int) -> int:
        return a + b

    agent = Agent(name="a", model="openai/gpt-4o", tools=[add], system_prompt="sys")
    with scripted(_tool_call("add", '{"a": 1, "b": 2}'), "three"):
        result = await run_agent(agent, USER)

    assert [m["role"] for m in result.messages] == ["assistant", "tool", "assistant"]
    assert result.messages[0]["tool_calls"][0]["id"] == result.messages[1]["tool_call_id"]
    assert result.messages[1]["content"] == "3"
    assert result.messages[2]["content"] == "three"


async def test_events_carry_call_ids_args_deltas_and_usage(scripted):
    @tool
    def add(a: int) -> int:
        ctx = get_tool_context()
        assert ctx is not None
        ctx.emit({"step": "adding"})
        return a

    register_model(
        "test/priced",
        context_window=1000,
        input_cost_per_token=0.001,
        output_cost_per_token=0.002,
    )
    queue: asyncio.Queue = asyncio.Queue()
    agent = Agent(name="a", model="test/priced", tools=[add])
    with scripted(_tool_call("add", '{"a": 1}'), "done"):
        await run_agent(agent, USER, queue=queue)

    events = _drain(queue)
    by_type = {e.event: e.data for e in events}
    for kind in (
        EventType.TOOL_ARGS_DELTA,
        EventType.TOOL_CALL,
        EventType.TOOL_PROGRESS,
        EventType.TOOL_RESULT,
    ):
        assert by_type[kind]["tool_call_id"] == "call_1"
    assert by_type[EventType.TOOL_RESULT]["is_error"] is False
    assert by_type[EventType.USAGE]["context_window"] == 1000

    telemetry = RunTelemetry()
    for event in events:
        telemetry.observe(event)
    assert telemetry.summary()["llm_calls"] == 2
    assert telemetry.tool_calls[0].status == "ok"
    assert telemetry.cost_usd == 0.0  # the fake stream reports no token usage
    assert get_tool_context() is None


async def test_cost_is_computed_from_usage(make_stream_chunk, make_stream):
    register_model("test/priced", input_cost_per_token=0.001, output_cost_per_token=0.002)
    usage = MagicMock(prompt_tokens=100, completion_tokens=50)
    stream = make_stream(make_stream_chunk("hi", usage=usage))
    with patch("litellm.acompletion", new=AsyncMock(return_value=stream)):
        result = await run_agent(Agent(name="a", model="test/priced"), USER)

    assert result.cost_usd == pytest.approx(0.2)


async def test_cost_is_none_for_unpriced_model(scripted):
    with scripted("hi"):
        result = await run_agent(Agent(name="a", model="test/unpriced"), USER)
    assert result.cost_usd is None


async def test_failing_tool_is_reported_as_error(scripted):
    @tool
    def boom() -> str:
        raise ValueError("nope")

    queue: asyncio.Queue = asyncio.Queue()
    with scripted(_tool_call("boom", "{}"), "ok"):
        result = await run_agent(
            Agent(name="a", model="openai/gpt-4o", tools=[boom]), USER, queue=queue
        )

    data = next(e.data for e in _drain(queue) if e.event == EventType.TOOL_RESULT)
    assert data["is_error"] is True
    assert "nope" in result.messages[1]["content"]


async def test_loop_guard_refuses_identical_calls(scripted):
    runs = []

    @tool
    def ping() -> str:
        runs.append(1)
        return "pong"

    queue: asyncio.Queue = asyncio.Queue()
    agent = Agent(name="a", model="openai/gpt-4o", tools=[ping], max_identical_tool_calls=2)
    calls = [_tool_call("ping", "{}", f"c{i}") for i in range(3)]
    with scripted(*calls, "stopping"):
        result = await run_agent(agent, USER, queue=queue)

    assert len(runs) == 2
    assert result.text == "stopping"
    denied = [e for e in _drain(queue) if e.event == EventType.TOOL_DENIED]
    assert [e.data["reason"] for e in denied] == ["repeated_call"]


async def test_cancel_stops_a_running_tool_and_announces_it(scripted):
    started, cancelled = asyncio.Event(), asyncio.Event()

    @tool
    async def slow() -> str:
        started.set()
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return "never"

    queue: asyncio.Queue = asyncio.Queue()
    agent = Agent(name="a", model="openai/gpt-4o", tools=[slow])
    with scripted(_tool_call("slow", "{}")):
        task = asyncio.create_task(run_agent(agent, USER, queue=queue))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    assert cancelled.is_set()
    assert _drain(queue)[-1].event == EventType.CANCELLED


async def test_closing_a_stream_cancels_the_producer():
    queue: asyncio.Queue = asyncio.Queue()

    async def produce():
        await queue.put(MagicMock(event=EventType.TEXT_DELTA))
        await asyncio.sleep(60)

    task = asyncio.create_task(produce())
    stream = queue_to_stream(queue, task)
    await anext(stream)
    await stream.aclose()

    assert task.cancelled()


def test_standard_policy_shows_new_events():
    policy = StreamPolicy.standard()
    assert policy.allows(EventType.USAGE)
    assert policy.allows(EventType.TOOL_PROGRESS)
    assert not policy.allows(EventType.TOOL_ARGS_DELTA)
    assert StreamPolicy.chat().allows(EventType.CANCELLED)


def test_tracer_provider_is_built_once_per_configuration():
    pytest.importorskip("opentelemetry.exporter.otlp.proto.grpc.trace_exporter")
    from deepcrew import observability

    config = ObservabilityConfig(otel_endpoint="http://localhost:4317", service_name="t-once")
    observability.get_tracer(config)
    provider = observability._providers[("t-once", "http://localhost:4317", "grpc")]
    observability.get_tracer(config)

    assert observability._providers[("t-once", "http://localhost:4317", "grpc")] is provider
    provider.shutdown()
    observability._providers.clear()
