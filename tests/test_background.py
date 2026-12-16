"""Background tasks: the manager, the model's tools, notifications and chat."""

from __future__ import annotations

import asyncio
import json
from unittest.mock import MagicMock, patch

import pytest

from deepcrew import (
    Agent,
    AgentHooks,
    BackgroundConfig,
    BackgroundTaskError,
    BackgroundTasks,
    ChatSession,
    CodeExecutionConfig,
    EventType,
    LocalSandbox,
    MaxTurnsError,
    StreamPolicy,
    get_tool_context,
    is_task_notification,
    run_agent,
)

pytestmark = pytest.mark.asyncio


def _chunk(content=None, calls=()):
    delta = MagicMock()
    delta.content, delta.tool_calls, delta.reasoning_content = content, list(calls), None
    return MagicMock(choices=[MagicMock(delta=delta)], usage=None)


def _stream(chunk):
    async def chunks():
        yield chunk

    return chunks()


def _calls(*calls):
    deltas = []
    for index, (name, args) in enumerate(calls):
        delta = MagicMock(index=index, id=f"call_{name}_{index}")
        delta.function.name = name
        delta.function.arguments = json.dumps(args)
        deltas.append(delta)
    return lambda: _stream(_chunk(calls=deltas))


def _says(text):
    return lambda: _stream(_chunk(text))


class _Model:
    """Plays scripted replies and keeps what it was sent."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []

    async def __call__(self, **kwargs):
        self.requests.append(json.loads(json.dumps(kwargs, default=str)))
        return self.replies.pop(0)()


async def _slow(seconds: float = 0.05) -> str:
    """Wait, then answer."""
    context = get_tool_context()
    if context:
        context.emit({"stage": "working"})
    await asyncio.sleep(seconds)
    return "slow result"


def _agent(**options):
    return Agent(name="a", model="openai/gpt-4o-mini", tools=[_slow], **options)


async def _run(agent, model, queue=None):
    with patch("litellm.acompletion", model):
        return await run_agent(agent, [{"role": "user", "content": "go"}], queue=queue)


def _events(queue):
    return [queue.get_nowait() for _ in range(queue.qsize())]


# --- the manager ------------------------------------------------------------


async def test_task_completes_and_is_reported_once():
    async def job(task):
        task.append("half ")
        return "done"

    async with BackgroundTasks() as tasks:
        started = tasks.start(job, tool="t")
        finished = await tasks.wait()
        assert finished is started
        assert (finished.status, finished.result) == ("completed", "done")
        assert finished.read_new() == "half "
        assert finished.read_new() == ""
        assert tasks.take_finished() == [started]
        assert tasks.take_finished() == []
        assert await tasks.wait() is None


async def test_failure_timeout_stop_and_limit():
    async def fails(_task):
        raise ValueError("boom")

    async def hangs(_task):
        await asyncio.sleep(60)
        return ""

    async with BackgroundTasks(max_running=2) as tasks:
        failed = tasks.start(fails, tool="t")
        late = tasks.start(hangs, tool="t", timeout=0.01)
        with pytest.raises(BackgroundTaskError):
            tasks.start(hangs, tool="t")
        await tasks.wait(failed.id)
        await tasks.wait(late.id)
        assert (failed.status, late.status) == ("failed", "timed_out")

        unstarted = tasks.start(hangs, tool="t")
        assert (await tasks.stop(unstarted.id)).status == "stopped"
        with pytest.raises(BackgroundTaskError):
            tasks.get("task_99")


async def test_wait_times_out_and_output_is_capped():
    async def hangs(task):
        task.append("abcdef")
        await asyncio.sleep(60)
        return ""

    async with BackgroundTasks(max_output_chars=4) as tasks:
        task = tasks.start(hangs, tool="t")
        assert await tasks.wait(timeout=0.01) is None
        assert task.output == "cdef"
    assert task.status == "stopped"


# --- in a run ---------------------------------------------------------------


async def test_background_call_returns_at_once_and_the_model_is_told():
    model = _Model(
        _calls(("_slow", {"run_in_background": True})),
        _says("working on it"),
        _says("all done"),
    )
    queue: asyncio.Queue = asyncio.Queue()
    result = await _run(_agent(background=BackgroundConfig()), model, queue)

    assert result.text == "all done"
    first = model.requests[0]
    schema = {t["function"]["name"]: t["function"]["parameters"] for t in first["tools"]}
    assert "run_in_background" in schema["_slow"]["properties"]
    assert {"task_output", "task_stop", "task_list"} <= set(schema)
    assert "Running in the background as task_1" in model.requests[1]["messages"][-1]["content"]

    note = model.requests[2]["messages"][-1]
    assert is_task_notification(note) and "slow result" in note["content"]
    assert [m["role"] for m in result.messages] == [
        "assistant",
        "tool",
        "assistant",
        "user",
        "assistant",
    ]

    events = _events(queue)
    kinds = [e.event for e in events]
    assert kinds.count(EventType.BACKGROUND_TASK_STARTED) == 1
    assert kinds.count(EventType.BACKGROUND_TASK_DONE) == 1
    assert EventType.TOOL_PROGRESS in kinds


async def test_task_tools_read_wait_and_stop():
    model = _Model(
        _calls(
            ("_slow", {"run_in_background": True}),
            ("_slow", {"run_in_background": True, "seconds": 60}),
        ),
        _calls(("task_output", {"task_id": "task_1", "wait_seconds": 5}), ("task_list", {})),
        _calls(("task_stop", {"task_id": "task_2"})),
        _says("ok"),
    )
    result = await _run(_agent(background=BackgroundConfig()), model)

    replies = [m["content"] for m in result.messages if m["role"] == "tool"]
    assert any(r.startswith("task_1 completed") and "slow result" in r for r in replies)
    assert any("task_2" in r for r in replies[2:])
    assert not any(is_task_notification(m) for m in result.messages)


async def test_slow_call_moves_to_the_background_by_itself():
    config = BackgroundConfig(auto_background_after=0.01)
    model = _Model(_calls(("_slow", {"seconds": 1})), _says("moved"), _says("finished"))
    result = await _run(_agent(background=config), model)

    assert result.text == "finished"
    assert "Running in the background" in result.messages[1]["content"]


async def test_a_waiting_call_can_be_detached():
    tasks = BackgroundTasks()
    model = _Model(_calls(("_slow", {"seconds": 1})), _says("free again"))

    async def detach():
        while not tasks.detach():  # noqa: ASYNC110 - no event to wait on
            await asyncio.sleep(0.01)

    mover = asyncio.create_task(detach())
    result = await _run(_agent(background=BackgroundConfig(manager=tasks)), model)
    await mover

    assert result.text == "free again"
    assert tasks.list()[0].running
    await tasks.close()


async def test_quick_call_stays_in_the_foreground_and_keeps_its_errors():
    def broken() -> str:
        """Fail."""
        raise ValueError("nope")

    agent = Agent(
        name="a", model="openai/gpt-4o-mini", tools=[broken], background=BackgroundConfig()
    )
    result = await _run(agent, _Model(_calls(("broken", {})), _says("sorry")))

    assert result.messages[1]["content"] == "Error executing tool 'broken': nope"


async def test_denied_calls_never_start():
    async def deny(_name, _args):
        return False

    tasks = BackgroundTasks()
    agent = _agent(background=BackgroundConfig(manager=tasks), hooks=AgentHooks(approve_tool=deny))
    await _run(agent, _Model(_calls(("_slow", {"run_in_background": True})), _says("no")))

    assert tasks.list() == []


async def test_only_listed_tools_can_run_in_the_background():
    model = _Model(_says("hi"))
    await _run(_agent(background=BackgroundConfig(tools=["other"])), model)

    slow = next(t for t in model.requests[0]["tools"] if t["function"]["name"] == "_slow")
    assert "run_in_background" not in slow["function"]["parameters"]["properties"]


async def test_cancelling_the_run_stops_its_tasks():
    started = asyncio.Event()
    stopped = asyncio.Event()

    async def forever() -> str:
        """Never ends."""
        started.set()
        try:
            await asyncio.sleep(60)
        finally:
            stopped.set()
        return ""

    agent = Agent(
        name="a", model="openai/gpt-4o-mini", tools=[forever], background=BackgroundConfig()
    )
    model = _Model(_calls(("forever", {"run_in_background": True})), _says("waiting"))
    run = asyncio.create_task(_run(agent, model))
    await asyncio.wait_for(started.wait(), 5)
    await asyncio.sleep(0.05)
    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run

    assert stopped.is_set()


async def test_sandbox_command_in_the_background(tmp_path):
    sandbox = LocalSandbox(allow_unsafe=True, root=tmp_path)
    agent = Agent(
        name="a",
        model="openai/gpt-4o-mini",
        code_execution=CodeExecutionConfig(sandbox=sandbox),
        background=BackgroundConfig(),
    )
    model = _Model(
        _calls(("run_command", {"command": "echo from-the-shell", "run_in_background": True})),
        _says("started"),
        _says("read it"),
    )
    async with sandbox:
        await _run(agent, model)

    assert "from-the-shell" in model.requests[2]["messages"][-1]["content"]


async def test_a_moved_call_gets_the_background_timeout_and_respects_the_limit():
    async def hangs(_task):
        await asyncio.sleep(60)
        return ""

    async with BackgroundTasks(max_running=1) as tasks:
        first = tasks.start(hangs, tool="t", timeout=0.05, background=False)
        second = tasks.start(hangs, tool="t", background=False)
        assert tasks.detach() == 1
        assert first.background and not second.background
        assert (await tasks.wait(first.id, timeout=5)).status == "timed_out"

        busy = tasks.start(hangs, tool="t")
        waiting = asyncio.create_task(tasks.foreground(second, after=0.01))
        await asyncio.sleep(0.05)
        assert not waiting.done() and not second.background
        await tasks.stop(busy.id)
        assert tasks.detach() == 1
        assert await waiting is False


async def test_out_of_turns_with_tasks_still_running_is_an_error():
    model = _Model(_calls(("_slow", {"run_in_background": True, "seconds": 60})), _says("done"))
    with pytest.raises(MaxTurnsError):
        await _run(_agent(background=BackgroundConfig(), max_turns=2), model)


async def test_chat_policy_marks_where_the_follow_up_starts():
    model = _Model(_calls(("_slow", {"run_in_background": True})), _says("interim"), _says("final"))
    queue: asyncio.Queue = asyncio.Queue()
    await _run(_agent(background=BackgroundConfig()), model, queue)

    policy = StreamPolicy.chat()
    seen = [e.data.get("chunk", e.event.value) for e in _events(queue) if policy.allows(e.event)]
    assert seen == ["interim", "background_notification", "final"]


async def test_a_tool_keeps_its_own_run_in_background_argument():
    def own(run_in_background: str) -> str:
        """Echo."""
        return run_in_background

    agent = Agent(name="a", model="openai/gpt-4o-mini", tools=[own], background=BackgroundConfig())
    model = _Model(_calls(("own", {"run_in_background": "mine"})), _says("ok"))
    result = await _run(agent, model)

    sent = next(t for t in model.requests[0]["tools"] if t["function"]["name"] == "own")
    assert sent["function"]["parameters"]["properties"]["run_in_background"] == {"type": "string"}
    assert result.messages[1]["content"] == "mine"


# --- chat -------------------------------------------------------------------


async def test_chat_tasks_outlive_the_turn_and_are_delivered():
    chat = ChatSession(_agent(background=BackgroundConfig()))
    conversation = await chat.create()
    model = _Model(
        _calls(("_slow", {"run_in_background": True, "seconds": 1})),
        _says("started it"),
        _says("it finished"),
    )
    with patch("litellm.acompletion", model):
        first = await chat.send(conversation.id, "start")
        assert first.text == "started it"
        assert chat.tasks(conversation.id).list()[0].running

        events = [e async for e in chat.stream_notifications(conversation.id)]
        assert events[-1].data["final_text"] == "it finished"
        assert [e async for e in chat.stream_notifications(conversation.id)] == []

    history = await chat.history(conversation.id)
    notes = [m for m in history if m.metadata.get("background")]
    assert len(notes) == 1 and is_task_notification(notes[0].message)
    assert "task-notification" not in await chat.export(conversation.id)
    await chat.delete(conversation.id)
    await chat.aclose()
