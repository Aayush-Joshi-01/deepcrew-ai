"""
The agentic turn loop: call the model, run its tool calls, repeat.

:func:`~deepcrew.run_agent` and the refinement loop both sit on top of
:func:`run_agent_turns`; this module never looks at ``Agent.loop_config``.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import asdict, dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any

import litellm

from deepcrew.artifacts import artifact_tool_defs
from deepcrew.background import run_background
from deepcrew.content import extract_text
from deepcrew.episodic_memory import Episode
from deepcrew.exceptions import GuardrailError, LimitReachedError, MaxTurnsError
from deepcrew.guardrails import first_failure
from deepcrew.llm_stream import Reply, ReplyReader
from deepcrew.logging_config import elapsed_ms, get_logger
from deepcrew.models.catalog import estimate_cost, get_model_info
from deepcrew.observability import agent_span, llm_span, tool_span
from deepcrew.planning import draft_plan, plan_tool_def, render_plan
from deepcrew.prompting import Prompt, build_prompt
from deepcrew.retry import with_retry_and_fallback
from deepcrew.sandbox.tools import code_tools
from deepcrew.structured import parse_structured_output
from deepcrew.tool_exec import ToolEnv, best_effort, dispatch_tool, tool_def_to_litellm
from deepcrew.types import AgentResult, EventType, StreamEvent, ToolDef
from deepcrew.usage import UsageLedger, current_ledger, usage_scope

if TYPE_CHECKING:
    from deepcrew.agent import Agent
    from deepcrew.background import RunBackground
    from deepcrew.checkpoint import RunRecorder
    from deepcrew.limits import RunLimits
    from deepcrew.observability import ObservabilityConfig

litellm.drop_params = True

log = get_logger("runner")

EventQueue = asyncio.Queue[StreamEvent | None]

INTERRUPTED = (
    "This tool call was interrupted before its result was saved. It may or may not have "
    "taken effect; check before running it again."
)


@dataclass
class _Totals:
    """Running usage and tool calls across the turns of one run."""

    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = 0.0
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    call_counts: dict[str, int] = field(default_factory=dict)

    def add(self, reply: Reply, cost: float | None) -> None:
        """Count one reply; the cost is unknown once any call's cost is."""
        self.input_tokens += reply.input_tokens
        self.output_tokens += reply.output_tokens
        known = self.cost_usd is not None and cost is not None
        self.cost_usd = (self.cost_usd or 0.0) + (cost or 0.0) if known else None


class _AgentRun:
    """State of one run; each method is one step of a turn."""

    def __init__(
        self,
        agent: Agent,
        agent_id: str,
        tool_defs: list[ToolDef],
        queue: EventQueue | None,
        observability: ObservabilityConfig | None,
        *,
        background: RunBackground | None = None,
    ) -> None:
        self.agent = agent
        self.agent_id = agent_id
        self.queue = queue
        self.obs = observability
        self.background = background
        schemas = [tool_def_to_litellm(td) for td in tool_defs]
        self.schemas = [background.schema(s) for s in schemas] if background else schemas
        self.env = ToolEnv(
            {td.name: td for td in tool_defs}, agent_id, agent.hooks, queue, background
        )
        self.prompt = Prompt(history=[])
        self.totals = _Totals()
        self.ledger = current_ledger() or UsageLedger()
        self.ledger.limits = agent.limits
        self.context_tokens = 0
        self.stopped_by: str | None = None
        # Messages this run produces. Kept apart from history, which compaction rewrites.
        self.produced: list[dict[str, Any]] = []
        self.answer = Reply()
        self.turn = 0
        self.rejections = 0
        self.recorder: RunRecorder | None = None
        # Tool calls of the current turn, and the results known so far by position.
        self.pending: list[dict[str, Any]] = []
        self.results: dict[str, str] = {}

    def snapshot(self) -> dict[str, Any]:
        """Everything needed to continue this run, as JSON-friendly data."""
        return {
            "history": self.prompt.history,
            "produced": self.produced,
            "turn": self.turn,
            "rejections": self.rejections,
            "follow_ups": self.prompt.follow_ups,
            "episodes_recalled": self.prompt.episodes_recalled,
            "query": self.prompt.query,
            "totals": asdict(self.totals),
            "usage": self.ledger.dump(),
            "context_tokens": self.context_tokens,
            "stopped_by": self.stopped_by,
            "pending": self.pending,
            "results": dict(self.results),
            "answer": {"text": self.answer.text, "follow_ups": self.answer.follow_ups},
        }

    def restore(self, state: dict[str, Any]) -> None:
        """Continue from a snapshot; calls with no saved result count as interrupted."""
        self.prompt = Prompt(
            history=state["history"],
            follow_ups=state["follow_ups"],
            episodes_recalled=state["episodes_recalled"],
            query=state["query"],
        )
        self.produced = state["produced"]
        self.turn = state["turn"]
        self.rejections = state.get("rejections", 0)
        self.totals = _Totals(**state["totals"])
        self.ledger.load(state.get("usage", {}))
        self.context_tokens = state.get("context_tokens", 0)
        self.stopped_by = state.get("stopped_by")
        self.answer = Reply(**state["answer"])
        if state["pending"]:
            saved = state["results"]
            contents = [saved.get(str(i), INTERRUPTED) for i in range(len(state["pending"]))]
            self._append_results(state["pending"], contents)

    async def checkpoint(self, status: str = "running") -> None:
        """Save the run's state, when it has a checkpointer."""
        if self.recorder:
            await self.recorder.save(
                self.snapshot, status, queue=self.queue, agent_id=self.agent_id
            )

    async def emit(self, event: EventType, data: dict[str, Any]) -> None:
        """Put an event on the stream, if there is one."""
        if self.queue:
            await self.queue.put(StreamEvent(event, data, self.agent_id))

    async def run_turns(self) -> None:
        """Take turns until the model answers or ``max_turns`` is spent."""
        for turn in range(self.turn + 1, self.agent.max_turns + 1):
            if await self._stop_at_limit():
                return
            self.turn = turn
            answered = await self._turn(turn) and await self._accept_answer()
            if answered and not self._owes_report():
                return
            if answered and turn < self.agent.max_turns:
                await self._await_report()
        if await self._stop_at_limit():
            return
        log.error(
            "max_turns exhausted",
            event="error",
            agent_id=self.agent_id,
            max_turns=self.agent.max_turns,
        )
        raise MaxTurnsError(
            f"Agent {self.agent_id!r} reached max_turns={self.agent.max_turns} without finishing"
        )

    def _limit_hit(self) -> tuple[RunLimits, str, float, float] | None:
        """The first reached cap of this run or of a run above it."""
        now = time.monotonic()
        for ledger in self.ledger.chain():
            limits = ledger.limits
            if limits is None:
                continue
            total = ledger.total
            hit = limits.exceeded(
                cost=total.known_cost_usd,
                tokens=total.total_tokens,
                seconds=now - ledger.started_at,
                turns=self.turn if ledger is self.ledger else 0,
            )
            if hit:
                return limits, *hit
        return None

    async def _stop_at_limit(self) -> bool:
        """Act on a reached ``RunLimits`` cap. True if the run is over."""
        found = self._limit_hit()
        if found is None:
            return False
        limits, name, value, maximum = found
        action = limits.on_limit
        log.warning(
            "run limit reached",
            event=EventType.LIMIT_REACHED.value,
            agent_id=self.agent_id,
            limit=name,
            value=value,
            maximum=maximum,
            action=action,
        )
        await self.emit(
            EventType.LIMIT_REACHED,
            {"limit": name, "value": value, "maximum": maximum, "action": action},
        )
        if action == "raise":
            raise LimitReachedError(name, value, maximum)
        self.stopped_by = name
        self.prompt.history.append(
            {
                "role": "user",
                "content": (
                    f"You have used up this run's budget ({name}). Do not call any more tools. "
                    "Answer now with what you have, and say what is left undone."
                ),
            }
        )
        self.answer = await self._call_model(final=True)
        await self._check_final_answer()
        return True

    async def _check_final_answer(self) -> None:
        """An answer written at a limit still has to pass the output guardrails."""
        rails = self.agent.guardrails
        if not rails or not rails.output:
            return
        failure = await first_failure(rails.output, self.answer.text, self.agent.model)
        if failure:
            await self._rejected("output", failure, will_retry=False)
            raise GuardrailError(*failure, "output")

    def _owes_report(self) -> bool:
        """Whether the run must go on because a background task is still to be reported."""
        background = self.background
        return bool(background and background.waits and background.manager.has_outstanding())

    async def _await_report(self) -> None:
        """Wait for a task to end; the next turn tells the model."""
        if self.background:
            await self.background.manager.wait()
        # The answer so far stays in the conversation; the report follows it.
        said = {"role": "assistant", "content": self.answer.text}
        self.prompt.history.append(said)
        self.produced.append(said)

    def _deliver_notification(self) -> None:
        note = self.background.notification() if self.background else None
        if note:
            self.prompt.history.append(note)
            self.produced.append(note)

    async def check_input(self, messages: list[dict[str, Any]]) -> None:
        """Refuse the request before any model sees it."""
        rails = self.agent.guardrails
        if not rails or not rails.input:
            return
        request = _last_user_text(messages)
        failure = await first_failure(rails.input, request, self.agent.model)
        if failure:
            await self._rejected("input", failure, will_retry=False)
            raise GuardrailError(*failure, "input")

    async def _accept_answer(self) -> bool:
        """False if the answer was sent back to the model with feedback."""
        rails = self.agent.guardrails
        if not rails or not rails.output:
            return True
        failure = await first_failure(rails.output, self.answer.text, self.agent.model)
        if not failure:
            return True
        will_retry = self.rejections < rails.max_retries
        await self._rejected("output", failure, will_retry=will_retry)
        if not will_retry:
            raise GuardrailError(*failure, "output")
        self.rejections += 1
        # In history only: rejected attempts never reach the transcript.
        self.prompt.history.extend(
            [
                {"role": "assistant", "content": self.answer.text},
                {
                    "role": "user",
                    "content": f"That answer was rejected: {failure[1]} Write it again.",
                },
            ]
        )
        await self.checkpoint()
        return False

    async def _rejected(self, stage: str, failure: tuple[str, str], *, will_retry: bool) -> None:
        data: dict[str, Any] = {
            "stage": stage,
            "guardrail": failure[0],
            "feedback": failure[1],
            "will_retry": will_retry,
        }
        log.warning(
            "guardrail failed",
            event=EventType.GUARDRAIL_FAILED.value,
            agent_id=self.agent_id,
            stage=stage,
            guardrail=failure[0],
        )
        await self.emit(EventType.GUARDRAIL_FAILED, data)

    async def plan_ahead(self, messages: list[dict[str, Any]]) -> None:
        """Draft the plan before the first turn, when asked to."""
        config = self.agent.planning
        if not config or not config.upfront:
            return
        plan = await draft_plan(config, _last_user_text(messages), self.agent.model)
        if not plan:
            return
        note = (
            f"Your plan for this request:\n{render_plan(plan)}\nKeep it current with update_plan."
        )
        at = len(self.prompt.history) - len(messages)
        self.prompt.history.insert(at, {"role": "system", "content": note})
        await self.emit(EventType.PLAN_UPDATED, {"steps": plan})

    async def _turn(self, turn: int) -> bool:
        """One model call and its tools. True once the model has answered."""
        started = time.perf_counter()
        step: dict[str, Any] = {"agent_id": self.agent_id, "step": f"turn:{turn}", "turn": turn}
        log.debug("turn start", event="step_start", max_turns=self.agent.max_turns, **step)

        self._deliver_notification()
        reply = await self._call_model()
        self.answer = reply
        log.trace(
            "turn tokens",
            agent_id=self.agent_id,
            turn=turn,
            input_tokens=self.totals.input_tokens,
            output_tokens=self.totals.output_tokens,
        )
        if reply.tool_calls:
            await self._run_tools(reply, turn)
        log.debug(
            "turn end",
            event="step_done",
            n_tool_calls=len(reply.tool_calls),
            duration_ms=elapsed_ms(started),
            **step,
        )
        return not reply.tool_calls

    async def _fit_context(self, *, force: bool = False) -> None:
        """Compact history in place; ``force`` after the provider rejected it as too long."""
        manager = self.agent.context
        if manager is None:
            return
        history = self.prompt.history
        tools = self.schemas or None
        if force:
            result = await manager.compact(
                history,
                self.agent.model,
                tools=tools,
                queue=self.queue,
                agent_id=self.agent_id,
                allow_drop=True,
            )
        else:
            result = await manager.prepare(
                history, self.agent.model, tools=tools, queue=self.queue, agent_id=self.agent_id
            )
        history[:] = result.messages

    def _request_kwargs(self, *, final: bool = False) -> dict[str, Any]:
        agent = self.agent
        kwargs: dict[str, Any] = {
            "model": agent.model,
            "messages": self.prompt.history,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if self.schemas:
            # The tools stay listed, because some providers need them for the history.
            kwargs.update(tools=self.schemas, tool_choice="none" if final else "auto")
        if agent.temperature is not None:
            kwargs["temperature"] = agent.temperature
        if agent.max_tokens is not None:
            kwargs["max_tokens"] = agent.max_tokens
        kwargs.update(agent.extra_params)
        return kwargs

    async def _open_stream(self, kwargs: dict[str, Any], used: list[str]) -> Any:
        """Start the call, with retry/fallback, compacting once if it is too long."""
        if self.agent.retry_policy or self.agent.fallback_chain:

            def call_model(model: str) -> Any:
                used[0] = model
                return litellm.acompletion(**{**kwargs, "model": model})

            request = partial(
                with_retry_and_fallback, call_model, self.agent, self.queue, self.agent_id
            )
        else:
            request = partial(litellm.acompletion, **kwargs)

        try:
            return await request()
        except litellm.ContextWindowExceededError:
            if self.agent.context is None:
                raise
            await self._fit_context(force=True)
            return await request()

    async def _call_model(self, *, final: bool = False) -> Reply:
        await self._fit_context()
        used = [self.agent.model]
        started = time.perf_counter()
        kwargs = self._request_kwargs(final=final)
        with llm_span(self.obs, self.agent.model, self.agent_id):
            response = await self._open_stream(kwargs, used)
        reader = ReplyReader(self.queue, self.agent_id, follow_ups=self.prompt.follow_ups)
        reply = await reader.read(response, started)

        cost = estimate_cost(used[0], reply.input_tokens, reply.output_tokens, usage=reply.usage)
        self.totals.add(reply, cost)
        self.ledger.record(self.agent_id, reply.input_tokens, reply.output_tokens, cost)
        self.context_tokens = reply.input_tokens
        await self.emit(EventType.USAGE, _usage_data(used[0], reply, cost, elapsed_ms(started)))
        return reply

    async def _announce(self, reply: Reply) -> None:
        for call in reply.tool_calls:
            record = {"tool": call["name"], "args": call["args"]}
            self.totals.tool_calls.append({**record, "agent_id": self.agent_id})
            await self.emit(EventType.TOOL_CALL, {**record, "tool_call_id": call["id"]})

    def _repeated(self, calls: list[dict[str, Any]]) -> set[int]:
        """Indexes of calls the loop guard refuses."""
        limit = self.agent.max_identical_tool_calls
        if limit is None:
            return set()
        refused = set()
        counts = self.totals.call_counts
        for index, call in enumerate(calls):
            key = f"{call['name']}:{json.dumps(call['args'], sort_keys=True, default=str)}"
            counts[key] = counts.get(key, 0) + 1
            if counts[key] > limit:
                refused.add(index)
        return refused

    async def _run_tools(self, reply: Reply, turn: int) -> None:
        await self._announce(reply)
        calls = reply.tool_calls
        assistant = _assistant_message(reply)
        self.prompt.history.append(assistant)
        self.pending, self.results = calls, {}
        await self.checkpoint()

        names = [call["name"] for call in calls]
        fields: dict[str, Any] = {"agent_id": self.agent_id, "turn": turn, "tools": names}
        log.debug("tool call", event="tool_call", **fields)
        started = time.perf_counter()
        repeated = self._repeated(calls)
        with tool_span(self.obs, ",".join(names), self.agent_id):
            results = await asyncio.gather(
                *[
                    self._run_tool(index, call, repeated=index in repeated)
                    for index, call in enumerate(calls)
                ]
            )
        log.debug(
            "tool result",
            event="tool_result",
            n_errors=sum(1 for _, ok in results if not ok),
            duration_ms=elapsed_ms(started),
            **fields,
        )

        self._append_results(calls, [content for content, _ in results])
        await self.checkpoint()
        for call, (content, ok) in zip(calls, results, strict=True):
            if ok:
                await self._remember(call["name"], content)

    async def _run_tool(
        self, index: int, call: dict[str, Any], *, repeated: bool
    ) -> tuple[str, bool]:
        content, ok = await dispatch_tool(call, self.env, repeated=repeated)
        self.results[str(index)] = content
        # Saved per call, so a finished one is not run again if a sibling is interrupted.
        await self.checkpoint()
        return content, ok

    def _append_results(self, calls: list[dict[str, Any]], contents: list[str]) -> None:
        """Close the turn's calls with their results."""
        tool_messages = [
            {"role": "tool", "tool_call_id": call["id"], "content": content}
            for call, content in zip(calls, contents, strict=True)
        ]
        # The assistant message is already the last thing in history. It joins the
        # transcript together with the results, so no call is ever left unanswered.
        assistant = self.prompt.history[-1]
        self.prompt.history.extend(tool_messages)
        self.produced.extend([assistant, *tool_messages])
        self.pending, self.results = [], {}

    async def _remember(self, tool: str, content: str) -> None:
        """Store notable tool results in memory."""
        if not self.agent.memory:
            return
        key = f"tool:{tool}:{self.agent_id}"
        await self.agent.memory.store(key, content[:500])
        await self.emit(EventType.MEMORY_STORE, {"key": key})

    async def result(self) -> AgentResult:
        """Assemble the AgentResult, parsing structured output."""
        parsed: Any = None
        if self.agent.response_model is not None:
            parsed = await parse_structured_output(
                self.agent, self.answer.text, self.prompt.history
            )
        return AgentResult(
            agent_id=self.agent_id,
            text=self.answer.text,
            tool_calls=self.totals.tool_calls,
            input_tokens=self.totals.input_tokens,
            output_tokens=self.totals.output_tokens,
            model=self.agent.model,
            episodes_recalled=self.prompt.episodes_recalled,
            parsed=parsed,
            messages=[*self.produced, {"role": "assistant", "content": self.answer.text}],
            cost_usd=self.totals.cost_usd,
            follow_ups=self.answer.follow_ups or [],
            context_tokens=self.context_tokens,
            stopped_by=self.stopped_by,
            usage_by_source=self.ledger.snapshot(),
        )


async def run_agent_turns(  # pylint: disable=too-many-arguments  # mirrors run_agent
    agent: Agent,
    messages: list[dict[str, Any]],
    *,
    tool_defs: list[ToolDef] | None = None,
    queue: EventQueue | None = None,
    agent_id: str | None = None,
    observability: ObservabilityConfig | None = None,
    record_episode: bool = True,
    transcript: list[dict[str, Any]] | None = None,
    recorder: RunRecorder | None = None,
) -> AgentResult:
    """
    Run one non-looped pass of ``agent``.

    Takes the same arguments as :func:`~deepcrew.run_agent`; ``record_episode``
    lets the refinement loop record episodes itself, with verifier scores.
    With a ``recorder`` that already has a checkpoint, the run continues from it.
    """
    agent_id = agent_id or agent.name
    if tool_defs is None:
        tool_defs = await agent.get_tool_defs()
    with usage_scope():
        async with _run_tools_for(agent, tool_defs, queue, agent_id) as (tools, background):
            run = _AgentRun(agent, agent_id, tools, queue, observability, background=background)
            finished = bool(recorder and recorder.previous and recorder.previous.status == "done")
            result = await _drive(run, messages, transcript, recorder)
    if not finished and record_episode and agent.episodic_memory:
        # A resumed run has no new messages; its request is in the restored history.
        query = _last_user_text(messages or run.prompt.history) or run.prompt.query
        await record_agent_episode(agent.episodic_memory, result, query, queue)
    return result


@asynccontextmanager
async def _run_tools_for(
    agent: Agent, tool_defs: list[ToolDef], queue: EventQueue | None, agent_id: str
) -> AsyncIterator[tuple[list[ToolDef], RunBackground | None]]:
    """Every tool of one run, with the sandbox and background state behind them."""
    eligible = {td.name for td in tool_defs}
    async with code_tools(agent.code_execution) as sandbox_tools:
        eligible |= _background_code_tools(agent, sandbox_tools)
        # Closed before the sandbox, so no task is left using it.
        async with run_background(agent.background, eligible, queue, agent_id) as background:
            followers = background.tool_defs() if background else []
            tools = [*tool_defs, *_feature_tools(agent), *sandbox_tools, *followers]
            yield tools, background


def _background_code_tools(agent: Agent, sandbox_tools: list[ToolDef]) -> set[str]:
    """Sandbox tools that may run in the background: only if the sandbox lasts as long."""
    config, code = agent.background, agent.code_execution
    if not config or not code:
        return set()
    if config.manager and not (code.sandbox or code.manager):
        return set()
    runs = {"run_python", "run_command", "install_packages"}
    return runs & {td.name for td in sandbox_tools}


def _feature_tools(agent: Agent) -> list[ToolDef]:
    """Tools that come from the agent's optional features."""
    tools: list[ToolDef] = []
    if agent.context is not None:
        tools.extend(agent.context.tool_defs())
    if agent.artifacts is not None:
        tools.extend(artifact_tool_defs(agent.artifacts))
    if agent.planning is not None:
        tools.append(plan_tool_def())
    if agent.knowledge is not None:
        tools.append(agent.knowledge.tool_def())
    return tools


async def _drive(
    run: _AgentRun,
    messages: list[dict[str, Any]],
    transcript: list[dict[str, Any]] | None,
    recorder: RunRecorder | None,
) -> AgentResult:
    """Prepare or restore the run, take its turns and report the result."""
    agent, agent_id, queue = run.agent, run.agent_id, run.queue
    resumed = recorder.previous if recorder else None
    if resumed:
        run.restore(resumed.state)
    else:
        await run.check_input(messages)
        run.prompt = await build_prompt(agent, messages, agent_id, queue)
        await run.plan_ahead(messages)
    if transcript is not None:
        transcript.extend(run.produced)
        run.produced = transcript
    run.recorder = recorder
    if resumed and resumed.status == "done":
        return await run.result()
    await run.checkpoint()

    if agent.hooks and agent.hooks.on_agent_start is not None:
        await best_effort(agent.hooks.on_agent_start(), "on_agent_start", agent_id=agent_id)
    await run.emit(EventType.AGENT_START, {"model": agent.model})
    log.info(
        "agent start",
        event="agent_start",
        agent_id=agent_id,
        model=agent.model,
        max_turns=agent.max_turns,
    )
    started = time.perf_counter()

    with agent_span(run.obs, agent.model, agent_id), _report_cancel(queue, agent_id):
        await run.run_turns()

    await run.checkpoint("done")
    result = await run.result()
    await _report_done(run, result, elapsed_ms(started))
    return result


async def record_agent_episode(  # pylint: disable=too-many-arguments
    episodic_memory: Any,
    result: AgentResult,
    query: str,
    queue: EventQueue | None = None,
    *,
    outcome: str | None = None,
    score: float | None = None,
) -> None:
    """Persist one :class:`~deepcrew.Episode` for a completed agent run."""
    resolved_score = score if score is not None else result.confidence
    episode = Episode(
        query=query,
        response=result.text,
        outcome=outcome or _outcome_for(resolved_score),  # type: ignore[arg-type]
        score=resolved_score,
        tools_used=sorted({tc["tool"] for tc in result.tool_calls}),
        agent_id=result.agent_id,
    )
    await episodic_memory.record(episode)
    if queue:
        data = {"outcome": episode.outcome, "score": episode.score}
        await queue.put(StreamEvent(EventType.EPISODE_RECORDED, data, result.agent_id))


def _outcome_for(score: float | None) -> str:
    if score is None:
        return "unknown"
    return "success" if score >= 0.7 else "partial"


async def _report_done(run: _AgentRun, result: AgentResult, duration_ms: float) -> None:
    usage: dict[str, Any] = {
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "context_tokens": result.context_tokens,
    }
    if result.stopped_by:
        usage["stopped_by"] = result.stopped_by
    if result.follow_ups:
        await run.emit(EventType.FOLLOW_UPS, {"questions": result.follow_ups})
    await run.emit(EventType.AGENT_DONE, usage)
    log.info(
        "agent done",
        event="agent_done",
        agent_id=result.agent_id,
        n_tool_calls=len(result.tool_calls),
        duration_ms=duration_ms,
        **usage,
    )


@contextmanager
def _report_cancel(queue: EventQueue | None, agent_id: str) -> Iterator[None]:
    """Announce a cancelled run on the event stream, then let cancellation continue."""
    try:
        yield
    except asyncio.CancelledError:
        log.info("agent cancelled", event="cancelled", agent_id=agent_id)
        if queue:
            queue.put_nowait(StreamEvent(EventType.CANCELLED, {}, agent_id))
        raise


def _assistant_message(reply: Reply) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": reply.text or None,
        "tool_calls": [
            {
                "id": call["id"],
                "type": "function",
                "function": {"name": call["name"], "arguments": json.dumps(call["args"])},
            }
            for call in reply.tool_calls
        ],
    }


def _usage_data(model: str, reply: Reply, cost: float | None, latency_ms: float) -> dict[str, Any]:
    window = get_model_info(model).context_window
    used = reply.input_tokens + reply.output_tokens
    return {
        "model": model,
        "input_tokens": reply.input_tokens,
        "output_tokens": reply.output_tokens,
        # What the context window holds now: this request's input, not a running sum.
        "context_tokens": reply.input_tokens,
        "cost_usd": cost,
        "latency_ms": latency_ms,
        "ttft_ms": reply.ttft_ms,
        "context_window": window,
        "context_used_pct": round(100 * used / window, 2) if window else None,
    }


def _last_user_text(messages: list[dict[str, Any]]) -> str:
    for message in reversed(messages):
        if message.get("role") == "user":
            return extract_text(message.get("content"))
    return ""
