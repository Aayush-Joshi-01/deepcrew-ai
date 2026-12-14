from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, patch

import pytest

from deepcrew import (
    Agent,
    CheckpointError,
    EventType,
    InMemoryCheckpointer,
    LoopConfig,
    SQLiteCheckpointer,
    WorkflowBuilder,
    resume_agent,
    run_agent,
    tool,
)

MODEL = "openai/gpt-4o"
ASK = [{"role": "user", "content": "go"}]


@pytest.fixture(params=["memory", "sqlite"])
def checkpointer(request, tmp_path):
    if request.param == "memory":
        return InMemoryCheckpointer()
    return SQLiteCheckpointer(tmp_path / "runs.db")


def _results(call) -> dict[str, str]:
    """Tool results in the history a mocked LLM call was given."""
    return {m["tool_call_id"]: m["content"] for m in call.kwargs["messages"] if m["role"] == "tool"}


async def test_interrupted_run_resumes_without_repeating_finished_tools(
    tmp_path, make_stream, make_stream_chunk, make_tool_chunk
):
    ran: list[str] = []
    slow_started = asyncio.Event()

    @tool
    async def fast() -> str:
        ran.append("fast")
        return "fast result"

    @tool
    async def slow() -> str:
        ran.append("slow")
        slow_started.set()
        await asyncio.sleep(60)
        return "never"

    agent = Agent(name="a", model=MODEL, tools=[fast, slow])
    database = tmp_path / "runs.db"
    calls = make_stream(make_tool_chunk(("c1", "fast", "{}"), ("c2", "slow", "{}")))

    with patch("litellm.acompletion", new=AsyncMock(return_value=calls)):
        task = asyncio.create_task(
            run_agent(agent, ASK, checkpointer=SQLiteCheckpointer(database), run_id="job")
        )
        await slow_started.wait()
        await asyncio.sleep(0.1)  # let the finished call reach the database
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    # A new process: only the database file is left.
    llm = AsyncMock(return_value=make_stream(make_stream_chunk("all done")))
    with patch("litellm.acompletion", new=llm):
        result = await resume_agent(agent, "job", checkpointer=SQLiteCheckpointer(database))

    assert ran == ["fast", "slow"]
    assert result.text == "all done"
    seen = _results(llm.call_args)
    assert seen["c1"] == "fast result"
    assert "interrupted" in seen["c2"]
    assert [m["role"] for m in result.messages] == ["assistant", "tool", "tool", "assistant"]
    assert [c["tool"] for c in result.tool_calls] == ["fast", "slow"]


async def test_finished_run_returns_its_answer_without_the_model(
    checkpointer, make_stream, make_stream_chunk
):
    agent = Agent(name="a", model=MODEL)
    llm = AsyncMock(return_value=make_stream(make_stream_chunk("answer")))
    queue: asyncio.Queue = asyncio.Queue()

    with patch("litellm.acompletion", new=llm):
        await run_agent(agent, ASK, checkpointer=checkpointer, run_id="r", queue=queue)
        again = await resume_agent(agent, "r", checkpointer=checkpointer)

    assert again.text == "answer"
    assert llm.await_count == 1
    events = [queue.get_nowait() for _ in range(queue.qsize())]
    saved = [e.data["status"] for e in events if e.event == EventType.CHECKPOINT_SAVED]
    assert saved == ["running", "done"]


async def test_fork_continues_from_an_earlier_point(checkpointer, make_stream, make_stream_chunk):
    agent = Agent(name="a", model=MODEL)
    replies = [make_stream(make_stream_chunk("first")), make_stream(make_stream_chunk("second"))]

    with patch("litellm.acompletion", new=AsyncMock(side_effect=replies)):
        await run_agent(agent, ASK, checkpointer=checkpointer, run_id="r")
        start = (await checkpointer.history("r"))[0]
        forked = await checkpointer.fork(start.id)
        result = await resume_agent(agent, forked, checkpointer=checkpointer)

    assert result.text == "second"
    assert (await checkpointer.latest("r")).state["answer"]["text"] == "first"
    await checkpointer.delete(forked)
    assert await checkpointer.latest(forked) is None


async def test_misuse_is_refused(checkpointer, make_stream, make_stream_chunk):
    agent = Agent(name="a", model=MODEL)
    looped = Agent(name="a", model=MODEL, loop_config=LoopConfig())

    with pytest.raises(CheckpointError, match="run_id"):
        await run_agent(agent, ASK, checkpointer=checkpointer)
    with pytest.raises(CheckpointError, match="loop_config"):
        await run_agent(looped, ASK, checkpointer=checkpointer, run_id="r")
    with pytest.raises(CheckpointError, match="No run"):
        await resume_agent(agent, "nope", checkpointer=checkpointer)
    with pytest.raises(CheckpointError, match="No checkpoint"):
        await checkpointer.fork("nope")

    reply = make_stream(make_stream_chunk("x"))
    with patch("litellm.acompletion", new=AsyncMock(return_value=reply)):
        await run_agent(agent, ASK, checkpointer=checkpointer, run_id="r")
    with pytest.raises(CheckpointError, match="already exists"):
        await run_agent(agent, ASK, checkpointer=checkpointer, run_id="r")


async def test_workflow_rerun_skips_finished_nodes(checkpointer, make_stream, make_stream_chunk):
    workflow = (
        WorkflowBuilder()
        .add_agent("first", Agent(name="a", model=MODEL))
        .add_agent("second", Agent(name="b", model=MODEL), task="after {first}")
        .then("first", "second")
    )
    failing = AsyncMock(
        side_effect=[make_stream(make_stream_chunk("one")), RuntimeError("provider down")]
    )
    with patch("litellm.acompletion", new=failing), pytest.raises(RuntimeError):
        await workflow.run("go", checkpointer=checkpointer, run_id="w")

    llm = AsyncMock(return_value=make_stream(make_stream_chunk("two")))
    with patch("litellm.acompletion", new=llm):
        result = await workflow.run("go", checkpointer=checkpointer, run_id="w")

    assert llm.await_count == 1
    assert [result.outputs[n].text for n in ("first", "second")] == ["one", "two"]
    with pytest.raises(CheckpointError, match="different input"):
        await workflow.run("other", checkpointer=checkpointer, run_id="w")

    events = [e async for e in workflow.stream("go", checkpointer=checkpointer, run_id="w")]
    assert events[-1].data["final_text"] == "two"


async def test_workflow_streams_with_debug_logging_on(caplog, make_stream, make_stream_chunk):
    caplog.set_level("DEBUG", logger="deepcrew")
    workflow = WorkflowBuilder().add_agent("only", Agent(name="a", model=MODEL))

    reply = make_stream(make_stream_chunk("ok"))
    with patch("litellm.acompletion", new=AsyncMock(return_value=reply)):
        events = [e async for e in workflow.stream("go")]

    assert events[-1].data["final_text"] == "ok"
