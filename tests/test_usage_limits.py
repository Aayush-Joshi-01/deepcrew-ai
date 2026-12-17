"""The usage ledger, context size and run limits."""

from __future__ import annotations

import asyncio
import json
from unittest.mock import MagicMock, patch

import pytest

from deepcrew import (
    Agent,
    EventType,
    LimitReachedError,
    RunLimits,
    StreamPolicy,
    Usage,
    UsageLedger,
    WorkflowBuilder,
    register_model,
    run_agent,
    tool,
)
from deepcrew.guardrails import FunctionGuardrail, Guardrails
from deepcrew.usage import record_usage, usage_scope

pytestmark = pytest.mark.asyncio

MODEL = "test/priced"
JUDGE = "test/judge"


@pytest.fixture(autouse=True)
def _prices():
    register_model(MODEL, input_cost_per_token=0.001, output_cost_per_token=0.002)
    register_model(JUDGE, input_cost_per_token=0.01, output_cost_per_token=0.0)


def _chunk(content=None, calls=(), tokens=(0, 0)):
    delta = MagicMock()
    delta.content, delta.tool_calls, delta.reasoning_content = content, list(calls), None
    usage = MagicMock(prompt_tokens=tokens[0], completion_tokens=tokens[1])
    return MagicMock(choices=[MagicMock(delta=delta)], usage=usage)


def _stream(chunk):
    async def chunks():
        yield chunk

    return chunks()


def _call(tokens, name="work"):
    delta = MagicMock(index=0, id=f"call_{name}")
    delta.function.name = name
    delta.function.arguments = json.dumps({})
    return lambda: _stream(_chunk(calls=[delta], tokens=tokens))


def _says(text, tokens=(10, 5)):
    return lambda: _stream(_chunk(text, tokens=tokens))


class _Model:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []

    async def __call__(self, **kwargs):
        self.requests.append(json.loads(json.dumps(kwargs, default=str)))
        return self.replies.pop(0)()


@tool
async def work() -> str:
    """Do some work."""
    return "done"


def _agent(**options):
    return Agent(name="a", model=MODEL, tools=[work], **options)


async def _run(agent, model, queue=None):
    with patch("litellm.acompletion", model):
        return await run_agent(agent, [{"role": "user", "content": "go"}], queue=queue)


# --- context size -----------------------------------------------------------


async def test_context_tokens_is_the_last_request_not_the_sum():
    model = _Model(_call((100, 10)), _call((150, 10)), _says("ok", (200, 20)))
    queue: asyncio.Queue = asyncio.Queue()
    result = await _run(_agent(), model, queue)

    assert result.input_tokens == 450
    assert result.context_tokens == 200
    events = [queue.get_nowait() for _ in range(queue.qsize())]
    usage = [e.data["context_tokens"] for e in events if e.event is EventType.USAGE]
    assert usage == [100, 150, 200]
    done = next(e for e in events if e.event is EventType.AGENT_DONE)
    assert done.data["context_tokens"] == 200


# --- the ledger -------------------------------------------------------------


async def test_ledger_adds_up_and_prices_each_call():
    model = _Model(_call((100, 10)), _says("ok", (200, 20)))
    result = await _run(_agent(), model)

    own = result.usage_by_source["a"]
    assert (own.input_tokens, own.output_tokens, own.calls) == (300, 30, 2)
    assert own.cost_usd == pytest.approx(300 * 0.001 + 30 * 0.002)
    assert result.total_usage.cost_usd == pytest.approx(result.cost_usd)


async def test_helper_calls_and_guardrails_count_under_their_source():
    verdict = json.dumps({"passed": True, "feedback": ""})
    response = MagicMock()
    response.choices = [MagicMock(message=MagicMock(content=verdict))]
    response.usage = MagicMock(prompt_tokens=50, completion_tokens=0)
    rails = Guardrails(output=[_llm_rail()])

    async def completion(**kwargs):
        return response if kwargs.get("model") == JUDGE else _says("fine")()

    result = await _run(_agent(guardrails=rails), completion)

    judge = result.usage_by_source["guardrail"]
    assert judge.input_tokens == 50
    assert judge.cost_usd == pytest.approx(0.5)
    assert result.total_usage.total_tokens == 15 + 50
    assert result.total_usage.cost_usd == pytest.approx(result.usage_by_source["a"].cost_usd + 0.5)


def _llm_rail():
    from deepcrew.guardrails import LLMGuardrail

    return LLMGuardrail("Be polite.", model=JUDGE)


async def test_sub_runs_report_to_the_run_that_started_them():
    model = _Model(_says("one", (10, 1)), _says("two", (20, 2)))
    first, second = Agent(name="x", model=MODEL), Agent(name="y", model=MODEL)
    flow = WorkflowBuilder().add_agent("x", first).add_agent("y", second)
    with patch("litellm.acompletion", model):
        result = await flow.run("go")

    assert set(result.usage_by_source) == {"x", "y"}
    assert result.total_usage.input_tokens == 30
    assert result.total_tokens == 33


async def test_nested_ledgers_propagate_and_do_not_double_count():
    with usage_scope() as outer:
        with usage_scope() as inner:
            record_usage("child", 5, 1, 0.5)
        record_usage("parent", 2, 1, None)
    assert inner.total.input_tokens == 5
    assert outer.total.input_tokens == 7
    assert outer.total.cost_usd is None  # one call had no price
    assert inner.total.cost_usd == 0.5


async def test_recording_outside_a_run_is_ignored():
    record_usage("nobody", 1, 1, 1.0)


async def test_ledger_survives_a_dump_and_load():
    ledger = UsageLedger()
    ledger.record("a", 10, 2, 0.1)
    other = UsageLedger()
    other.load(json.loads(json.dumps(ledger.dump())))
    assert other.by_source["a"] == Usage(10, 2, 0.1, 1, 0.1)


# --- limits -----------------------------------------------------------------


async def test_cost_limit_makes_the_model_answer_without_tools():
    model = _Model(_call((1000, 100)), _says("partial answer", (10, 5)))
    agent = _agent(limits=RunLimits(max_cost_usd=0.5))
    queue: asyncio.Queue = asyncio.Queue()
    result = await _run(agent, model, queue)

    assert result.text == "partial answer"
    assert result.stopped_by == "max_cost_usd"
    last = model.requests[-1]
    assert last["tool_choice"] == "none" and last["tools"]
    assert "budget" in last["messages"][-1]["content"]
    events = [queue.get_nowait() for _ in range(queue.qsize())]
    hit = next(e for e in events if e.event is EventType.LIMIT_REACHED)
    assert hit.data["limit"] == "max_cost_usd" and hit.data["action"] == "answer"
    done = next(e for e in events if e.event is EventType.AGENT_DONE)
    assert done.data["stopped_by"] == "max_cost_usd"


async def test_raise_mode_raises_with_the_numbers():
    model = _Model(_call((1000, 100)))
    agent = _agent(limits=RunLimits(max_tokens=500, on_limit="raise"))
    with pytest.raises(LimitReachedError) as caught:
        await _run(agent, model)
    assert caught.value.limit == "max_tokens"
    assert caught.value.value == 1100 and caught.value.maximum == 500


async def test_a_run_under_its_limits_is_untouched():
    model = _Model(_says("hi", (10, 5)))
    result = await _run(_agent(limits=RunLimits(max_cost_usd=100, max_tokens=10**6)), model)
    assert result.stopped_by is None and result.text == "hi"


async def test_turn_limit_stops_a_tool_loop_without_raising():
    model = _Model(_call((1, 1)), _call((1, 1)), _says("wrapped up"))
    agent = _agent(limits=RunLimits(max_turns=2))
    result = await _run(agent, model)
    assert result.stopped_by == "max_turns" and result.text == "wrapped up"


async def test_time_limit():
    async def slow_model(**kwargs):
        await asyncio.sleep(0.05)
        return _call((1, 1))() if len(calls) < 2 else _says("late")()

    calls: list = []

    async def completion(**kwargs):
        calls.append(kwargs)
        return await slow_model(**kwargs)

    result = await _run(_agent(limits=RunLimits(max_seconds=0.04)), completion)
    assert result.stopped_by == "max_seconds"


async def test_sub_agent_spend_counts_against_the_parent():
    parent = Agent(name="p", model=MODEL, limits=RunLimits(max_cost_usd=1.0))
    model = _Model(_says("child answer", (2000, 0)), _says("parent answer", (1, 1)))

    @tool
    async def delegate() -> str:
        """Ask the child."""
        child = Agent(name="child", model=MODEL)
        return (await run_agent(child, [{"role": "user", "content": "x"}])).text

    parent.tools = [delegate]
    first = _call((10, 1), "delegate")
    model.replies.insert(0, first)
    result = await _run(parent, model)

    assert result.stopped_by == "max_cost_usd"
    assert result.usage_by_source["child"].input_tokens == 2000


async def test_limits_are_checked_before_each_call_and_validated():
    for bad in ({"max_cost_usd": 0}, {"max_tokens": -1}, {"on_limit": "stop"}):
        with pytest.raises(ValueError):
            RunLimits(**bad)
    assert RunLimits(max_turns=3).exceeded(cost=None, tokens=0, seconds=0, turns=2) is None
    assert (
        RunLimits(max_turns=3).exceeded(cost=None, tokens=0, seconds=0, turns=3)[0] == "max_turns"
    )


async def test_chat_policy_hides_the_limit_event_but_standard_shows_it():
    assert not StreamPolicy.chat().allows(EventType.LIMIT_REACHED)
    assert StreamPolicy.standard().allows(EventType.LIMIT_REACHED)


async def test_guardrail_retry_spend_is_kept_in_the_ledger():
    seen = []

    def no_first(text: str):
        seen.append(text)
        return len(seen) > 1

    rails = Guardrails(output=[FunctionGuardrail(no_first, "second")], max_retries=1)
    model = _Model(_says("bad", (10, 5)), _says("good", (10, 5)))
    result = await _run(_agent(guardrails=rails), model)
    assert result.text == "good"
    assert result.usage_by_source["a"].calls == 2


async def test_a_resumed_run_keeps_what_it_already_spent():
    from deepcrew import InMemoryCheckpointer, resume_agent

    checkpoints = InMemoryCheckpointer()
    model = _Model(_call((100, 10)), _says("ok", (200, 20)))
    agent = _agent()
    with patch("litellm.acompletion", model):
        first = await run_agent(
            agent, [{"role": "user", "content": "go"}], checkpointer=checkpoints, run_id="r"
        )
        again = await resume_agent(agent, "r", checkpointer=checkpoints)

    assert again.usage_by_source["a"].input_tokens == first.usage_by_source["a"].input_tokens == 300
    assert again.context_tokens == first.context_tokens == 200


async def test_an_unpriced_call_does_not_switch_the_cost_limit_off():
    register_model("test/unpriced")  # no prices
    register_model(MODEL, input_cost_per_token=0.001, output_cost_per_token=0.002)
    model = _Model(_call((100, 10)), _call((1000, 100)), _says("wrapped up"))
    agent = _agent(limits=RunLimits(max_cost_usd=0.5))
    with usage_scope() as ledger:
        ledger.record("other", 5, 5, None)  # something unpriced already spent
        result = await _run(agent, model)
    assert result.stopped_by == "max_cost_usd"
    assert result.total_usage.cost_usd is not None
    assert ledger.total.cost_usd is None and ledger.total.known_cost_usd > 0.5


async def test_a_child_without_limits_is_held_to_its_parents_budget():
    @tool
    async def delegate() -> str:
        """Ask the child, which has no limits of its own."""
        child = Agent(name="child", model=MODEL, tools=[work])
        return (await run_agent(child, [{"role": "user", "content": "x"}])).text

    parent = Agent(name="p", model=MODEL, tools=[delegate], limits=RunLimits(max_cost_usd=1.0))
    model = _Model(
        _call((10, 1), "delegate"),
        _call((2000, 0)),  # the child's first turn spends the whole budget
        _says("child gave up"),
        _says("parent answer"),
    )
    result = await _run(parent, model)

    assert model.requests[2]["tool_choice"] == "none"  # the child was stopped
    assert result.stopped_by == "max_cost_usd"


async def test_the_answer_written_at_a_limit_still_meets_the_guardrails():
    from deepcrew import GuardrailError

    rails = Guardrails(output=[FunctionGuardrail(lambda text: "no")])
    model = _Model(_call((1000, 100)), _says("partial"))
    with pytest.raises(GuardrailError):
        await _run(_agent(limits=RunLimits(max_tokens=10), guardrails=rails), model)


async def test_a_limit_at_the_last_turn_answers_instead_of_raising_max_turns():
    model = _Model(_call((1000, 100)), _says("wrapped up"))
    result = await _run(_agent(max_turns=1, limits=RunLimits(max_tokens=10)), model)
    assert result.text == "wrapped up" and result.stopped_by == "max_tokens"


async def test_a_resumed_run_still_says_why_it_stopped():
    from deepcrew import InMemoryCheckpointer, resume_agent

    checkpoints = InMemoryCheckpointer()
    agent = _agent(limits=RunLimits(max_tokens=10))
    with patch("litellm.acompletion", _Model(_call((1000, 100)), _says("partial"))):
        await run_agent(
            agent, [{"role": "user", "content": "go"}], checkpointer=checkpoints, run_id="s"
        )
        again = await resume_agent(agent, "s", checkpointer=checkpoints)
    assert again.stopped_by == "max_tokens"


async def test_restored_usage_reaches_the_ledgers_above():
    saved = UsageLedger()
    saved.record("node", 10, 2, 0.5)
    with usage_scope() as parent:
        with usage_scope() as child:
            child.load(saved.dump())
        record_usage("later", 1, 1, 0.1)
    assert parent.by_source["node"].input_tokens == 10
    assert parent.total.known_cost_usd == pytest.approx(0.6)
    assert child.total.input_tokens == 10


async def test_a_streamed_workflow_reports_its_usage_in_the_done_event():
    model = _Model(_says("one", (10, 1)), _says("two", (20, 2)))
    flow = WorkflowBuilder().add_agent("x", Agent(name="x", model=MODEL))
    flow.add_agent("y", Agent(name="y", model=MODEL))
    with patch("litellm.acompletion", model):
        events = [event async for event in flow.stream("go")]
    done = next(e for e in events if e.event is EventType.DONE)
    assert set(done.data["usage"]) == {"x", "y"}
    assert (
        done.data["usage"]["y"]["input_tokens"] == 20
        or done.data["usage"]["x"]["input_tokens"] == 20
    )


async def test_orchestrator_results_carry_the_usage_from_the_done_event():
    from deepcrew.orchestrator import _collect_result
    from deepcrew.types import StreamEvent

    ledger = UsageLedger()
    ledger.record("router", 30, 3, 0.2)
    done = StreamEvent(EventType.DONE, {"final_text": "x", "usage": ledger.dump()}, "orchestrator")
    result = _collect_result([done])
    assert result.total_usage.input_tokens == 30
    assert result.usage_by_source["router"].known_cost_usd == pytest.approx(0.2)
