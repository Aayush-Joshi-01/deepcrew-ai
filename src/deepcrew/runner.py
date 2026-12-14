from __future__ import annotations

import asyncio
import inspect
import json
import time
from collections.abc import Iterator
from contextlib import contextmanager
from functools import partial
from typing import TYPE_CHECKING, Any

import litellm
from pydantic import ValidationError

from .content import extract_text
from .exceptions import MaxTurnsError, OutputParseError, ToolError
from .followups import FollowUpFilter
from .followups import instruction as follow_up_instruction
from .logging_config import elapsed_ms, get_logger
from .models.catalog import estimate_cost, get_model_info
from .tool_context import ToolContext, reset_tool_context, set_tool_context
from .types import AgentResult, EventType, StreamEvent, ToolDef

if TYPE_CHECKING:
    from .agent import Agent
    from .hooks import AgentHooks
    from .observability import ObservabilityConfig

litellm.drop_params = True

log = get_logger("runner")


async def run_agent(
    agent: Agent,
    messages: list[dict[str, Any]],
    *,
    tool_defs: list[ToolDef] | None = None,
    queue: asyncio.Queue[StreamEvent | None] | None = None,
    agent_id: str | None = None,
    observability: ObservabilityConfig | None = None,
    transcript: list[dict[str, Any]] | None = None,
) -> AgentResult:
    """
    Run a single agent's agentic loop to completion.

    The loop calls the LLM, buffers streamed tool calls, executes them in
    parallel, appends results to the message history, and repeats until the
    model produces a response with no tool calls or ``max_turns`` is reached.

    If ``agent.loop_config`` is set, delegates to ``run_agent_loop`` for outer
    iteration before entering the inner tool-call loop.

    Parameters
    ----------
    agent:
        The Agent whose model and config to use.
    messages:
        Conversation history in OpenAI message format (role/content dicts).
        Do **not** include the system prompt here — it is taken from
        ``agent.system_prompt``.
    tool_defs:
        Pre-fetched tool definitions. If None, they are fetched via
        ``agent.get_tool_defs()``.
    queue:
        If provided, StreamEvent objects are put into this queue as they occur,
        enabling real-time streaming to callers.
    agent_id:
        Identifier used in emitted events. Defaults to ``agent.name``.
    observability:
        Optional OpenTelemetry observability configuration.
    transcript:
        If provided, each completed round (an assistant message with its tool
        results) is appended to it as the run goes, so a caller still has them
        if the run is cancelled or fails. Not filled when ``loop_config`` is set.

    Returns
    -------
    AgentResult
        The agent's final text, all tool calls made, and token counts.

    Raises
    ------
    MaxTurnsError
        If the agent does not finish within ``agent.max_turns`` turns.
    """
    # Delegate to outer loop if loop_config is set
    if agent.loop_config is not None:
        from .loop import run_agent_loop

        return await run_agent_loop(
            agent, messages, tool_defs=tool_defs, queue=queue, agent_id=agent_id
        )

    return await _run_agent_turns(
        agent,
        messages,
        tool_defs=tool_defs,
        queue=queue,
        agent_id=agent_id,
        observability=observability,
        transcript=transcript,
    )


async def _run_agent_turns(
    agent: Agent,
    messages: list[dict[str, Any]],
    *,
    tool_defs: list[ToolDef] | None = None,
    queue: asyncio.Queue[StreamEvent | None] | None = None,
    agent_id: str | None = None,
    observability: ObservabilityConfig | None = None,
    record_episode: bool = True,
    transcript: list[dict[str, Any]] | None = None,
) -> AgentResult:
    """
    The actual per-turn agentic loop (LLM call -> buffer tool calls -> execute
    -> repeat) for a single, non-looped run.

    This is intentionally separate from :func:`run_agent` and does **not**
    re-check ``agent.loop_config``: :func:`run_agent_loop` calls this function
    directly (not the public ``run_agent``) precisely so that an agent with
    ``loop_config`` set can be driven turn-by-turn from inside the outer loop
    without re-triggering ``run_agent``'s own delegation check on every
    iteration, which would otherwise recurse back into ``run_agent_loop``
    indefinitely.
    """
    agent_id = agent_id or agent.name
    if tool_defs is None:
        tool_defs = await agent.get_tool_defs()
    if agent.context is not None:
        tool_defs = [*tool_defs, *agent.context.tool_defs()]

    litellm_tools = [_tool_def_to_litellm(td) for td in tool_defs]
    tool_map = {td.name: td for td in tool_defs}

    history: list[dict[str, Any]] = []
    if agent.system_prompt:
        history.append({"role": "system", "content": agent.system_prompt})

    if agent.response_model is not None:
        schema_json = json.dumps(agent.response_model.model_json_schema())
        history.append(
            {
                "role": "system",
                "content": f"Respond ONLY with JSON matching this schema: {schema_json}",
            }
        )

    suggest = agent.follow_up_questions if agent.response_model is None else 0
    if suggest > 0:
        history.append({"role": "system", "content": follow_up_instruction(suggest)})

    query_text = ""
    if agent.memory or agent.episodic_memory:
        query_text = " ".join(extract_text(m.get("content")) for m in messages[-3:])

    # Memory injection: prepend relevant memories before the conversation
    if agent.memory:
        memories = await agent.memory.search(query_text)
        if memories:
            if queue:
                await queue.put(
                    StreamEvent(
                        EventType.MEMORY_RETRIEVE,
                        {"count": len(memories)},
                        agent_id,
                    )
                )
            memory_block = "\n".join(f"[Memory] {k}: {v}" for k, v in memories)
            history.append({"role": "system", "content": f"Relevant memories:\n{memory_block}"})

    # Episodic memory recall: relevant past runs injected before this one.
    episodes_recalled = 0
    if agent.episodic_memory:
        episodes = await agent.episodic_memory.recall(query_text)
        episodes_recalled = len(episodes)
        if episodes:
            history.append({"role": "system", "content": agent.episodic_memory.render(episodes)})
            if queue:
                await queue.put(
                    StreamEvent(EventType.EPISODE_RECALLED, {"count": episodes_recalled}, agent_id)
                )
            log.debug(
                "episodes recalled",
                event="episode_recalled",
                agent_id=agent_id,
                count=episodes_recalled,
            )

    # Procedural memory injection: read-only, works even for non-looped agents.
    # Writing/curating new strategies only happens via run_agent_loop.
    if agent.procedural_memory:
        playbook_tag = agent.procedural_task_tag or agent_id
        playbook_entries = await agent.procedural_memory.load(playbook_tag)
        playbook_block = agent.procedural_memory.render(playbook_entries)
        if playbook_block:
            history.append({"role": "system", "content": playbook_block})
            log.debug(
                "playbook injected",
                event="playbook_injected",
                agent_id=agent_id,
                task_tag=playbook_tag,
                entry_count=len(playbook_entries),
            )

    history.extend(messages)
    # Messages this run produces. Kept apart from history, which compaction rewrites.
    produced: list[dict[str, Any]] = [] if transcript is None else transcript

    total_cost: float | None = 0.0
    call_counts: dict[str, int] = {}
    total_in = 0
    total_out = 0
    all_tool_calls: list[dict[str, Any]] = []
    final_text = ""
    follow_ups: list[str] = []

    obs = observability
    from .observability import agent_span, llm_span, tool_span

    if agent.hooks and agent.hooks.on_agent_start is not None:
        try:
            await agent.hooks.on_agent_start()
        except Exception:
            log.warning("hook on_agent_start raised", agent_id=agent_id, exc_info=True)

    if queue:
        await queue.put(StreamEvent(EventType.AGENT_START, {"model": agent.model}, agent_id))

    log.info(
        "agent start",
        event="agent_start",
        agent_id=agent_id,
        model=agent.model,
        max_turns=agent.max_turns,
    )
    run_start = time.perf_counter()

    with agent_span(obs, agent.model, agent_id), _report_cancel(queue, agent_id):
        for _turn in range(agent.max_turns):
            turn_start = time.perf_counter()
            log.debug(
                "turn start",
                event="step_start",
                agent_id=agent_id,
                step=f"turn:{_turn + 1}",
                turn=_turn + 1,
                max_turns=agent.max_turns,
            )
            if agent.context is not None:
                await _fit_context(agent, history, litellm_tools, queue, agent_id)
            kwargs: dict[str, Any] = {
                "model": agent.model,
                "messages": history,
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            if litellm_tools:
                kwargs["tools"] = litellm_tools
                kwargs["tool_choice"] = "auto"
            if agent.temperature is not None:
                kwargs["temperature"] = agent.temperature
            if agent.max_tokens is not None:
                kwargs["max_tokens"] = agent.max_tokens
            kwargs.update(agent.extra_params)

            model_used = [agent.model]
            call_start = time.perf_counter()
            with llm_span(obs, agent.model, agent_id):
                if agent.retry_policy or agent.fallback_chain:
                    from .retry import with_retry_and_fallback

                    def _call_model(
                        model: str,
                        _kw: dict[str, Any] = kwargs,
                        _used: list[str] = model_used,
                    ) -> Any:
                        _used[0] = model
                        return litellm.acompletion(**{**_kw, "model": model})

                    request = partial(with_retry_and_fallback, _call_model, agent, queue, agent_id)
                else:
                    request = partial(litellm.acompletion, **kwargs)

                try:
                    response = await request()
                except litellm.ContextWindowExceededError:
                    if agent.context is None:
                        raise
                    await _fit_context(agent, history, litellm_tools, queue, agent_id, force=True)
                    response = await request()

            text_parts: list[str] = []
            tc_buffers: dict[int, dict[str, str]] = {}
            call_in = 0
            call_out = 0
            usage: Any = None
            ttft_ms: float | None = None
            suggestions = FollowUpFilter(suggest) if suggest > 0 else None

            try:
                async for chunk in response:
                    choice = chunk.choices[0] if chunk.choices else None
                    if choice:
                        delta = choice.delta
                        reasoning = getattr(delta, "reasoning_content", None)
                        if ttft_ms is None and (delta.content or reasoning or delta.tool_calls):
                            ttft_ms = elapsed_ms(call_start)
                        if delta.content:
                            visible = (
                                suggestions.feed(delta.content) if suggestions else delta.content
                            )
                            await _emit_text(visible, text_parts, queue, agent_id)
                        if reasoning and queue:
                            await queue.put(
                                StreamEvent(
                                    EventType.THINKING_DELTA,
                                    {"chunk": reasoning},
                                    agent_id,
                                )
                            )
                        if delta.tool_calls:
                            for tc in delta.tool_calls:
                                buf = tc_buffers.setdefault(
                                    tc.index, {"id": "", "name": "", "args": ""}
                                )
                                if tc.id:
                                    buf["id"] = tc.id
                                if tc.function and tc.function.name:
                                    buf["name"] = tc.function.name
                                if tc.function and tc.function.arguments:
                                    buf["args"] += tc.function.arguments
                                    if queue:
                                        await queue.put(
                                            StreamEvent(
                                                EventType.TOOL_ARGS_DELTA,
                                                {
                                                    "tool_call_id": buf["id"],
                                                    "tool": buf["name"],
                                                    "chunk": tc.function.arguments,
                                                },
                                                agent_id,
                                            )
                                        )
                    if hasattr(chunk, "usage") and chunk.usage:
                        usage = chunk.usage
                        call_in += getattr(chunk.usage, "prompt_tokens", 0) or 0
                        call_out += getattr(chunk.usage, "completion_tokens", 0) or 0
            except BaseException:
                await _close_stream(response)
                raise

            if suggestions:
                await _emit_text(suggestions.flush(), text_parts, queue, agent_id)

            total_in += call_in
            total_out += call_out
            call_cost = estimate_cost(model_used[0], call_in, call_out, usage=usage)
            total_cost = None if total_cost is None or call_cost is None else total_cost + call_cost
            if queue:
                await queue.put(
                    StreamEvent(
                        EventType.USAGE,
                        _usage_data(
                            model_used[0],
                            call_in,
                            call_out,
                            call_cost,
                            elapsed_ms(call_start),
                            ttft_ms,
                        ),
                        agent_id,
                    )
                )

            turn_text = "".join(text_parts)
            if suggestions and suggestions.found:
                turn_text = turn_text.rstrip()
                follow_ups = suggestions.questions()
            final_text = turn_text
            log.trace(
                "turn tokens",
                agent_id=agent_id,
                turn=_turn + 1,
                input_tokens=total_in,
                output_tokens=total_out,
            )

            if not tc_buffers:
                log.debug(
                    "turn end",
                    event="step_done",
                    agent_id=agent_id,
                    step=f"turn:{_turn + 1}",
                    turn=_turn + 1,
                    n_tool_calls=0,
                    duration_ms=elapsed_ms(turn_start),
                )
                break

            parsed_tcs: list[dict[str, Any]] = []
            for buf in tc_buffers.values():
                try:
                    args = json.loads(buf["args"] or "{}")
                except json.JSONDecodeError:
                    args = {}
                parsed_tcs.append({"id": buf["id"], "name": buf["name"], "args": args})
                all_tool_calls.append({"tool": buf["name"], "args": args, "agent_id": agent_id})
                if queue:
                    await queue.put(
                        StreamEvent(
                            EventType.TOOL_CALL,
                            {"tool": buf["name"], "args": args, "tool_call_id": buf["id"]},
                            agent_id,
                        )
                    )

            assistant_message: dict[str, Any] = {
                "role": "assistant",
                "content": turn_text or None,
                "tool_calls": [
                    {
                        "id": tc["id"],
                        "type": "function",
                        "function": {"name": tc["name"], "arguments": json.dumps(tc["args"])},
                    }
                    for tc in parsed_tcs
                ],
            }
            history.append(assistant_message)

            tool_names = [tc["name"] for tc in parsed_tcs]
            log.debug(
                "tool call",
                event="tool_call",
                agent_id=agent_id,
                turn=_turn + 1,
                tools=tool_names,
            )
            tools_start = time.perf_counter()
            repeated: set[int] = set()
            if agent.max_identical_tool_calls is not None:
                for index, tc in enumerate(parsed_tcs):
                    key = f"{tc['name']}:{json.dumps(tc['args'], sort_keys=True, default=str)}"
                    call_counts[key] = call_counts.get(key, 0) + 1
                    if call_counts[key] > agent.max_identical_tool_calls:
                        repeated.add(index)

            with tool_span(obs, ",".join(tool_names), agent_id):
                tool_results = await asyncio.gather(
                    *[
                        _dispatch_tool(
                            tc, tool_map, agent.hooks, queue, agent_id, index in repeated
                        )
                        for index, tc in enumerate(parsed_tcs)
                    ]
                )
            log.debug(
                "tool result",
                event="tool_result",
                agent_id=agent_id,
                turn=_turn + 1,
                tools=tool_names,
                n_errors=sum(1 for _, ok in tool_results if not ok),
                duration_ms=elapsed_ms(tools_start),
            )

            tool_messages = [
                {"role": "tool", "tool_call_id": tc["id"], "content": content}
                for tc, (content, _) in zip(parsed_tcs, tool_results, strict=True)
            ]
            history.extend(tool_messages)
            # Added together, so the transcript never holds a call without its result.
            produced.extend([assistant_message, *tool_messages])

            for tc, (content, ok) in zip(parsed_tcs, tool_results, strict=True):
                # Store notable tool results in memory
                if agent.memory and ok:
                    mem_key = f"tool:{tc['name']}:{agent_id}"
                    await agent.memory.store(mem_key, content[:500])
                    if queue:
                        await queue.put(
                            StreamEvent(
                                EventType.MEMORY_STORE,
                                {"key": mem_key},
                                agent_id,
                            )
                        )
            log.debug(
                "turn end",
                event="step_done",
                agent_id=agent_id,
                step=f"turn:{_turn + 1}",
                turn=_turn + 1,
                n_tool_calls=len(parsed_tcs),
                duration_ms=elapsed_ms(turn_start),
            )
        else:
            log.error(
                "max_turns exhausted",
                event="error",
                agent_id=agent_id,
                max_turns=agent.max_turns,
            )
            raise MaxTurnsError(
                f"Agent {agent_id!r} reached max_turns={agent.max_turns} without finishing"
            )

    parsed_output: Any = None
    if agent.response_model is not None:
        parsed_output = await _parse_structured_output(agent, final_text, history)

    agent_result = AgentResult(
        agent_id=agent_id,
        text=final_text,
        tool_calls=all_tool_calls,
        input_tokens=total_in,
        output_tokens=total_out,
        model=agent.model,
        episodes_recalled=episodes_recalled,
        parsed=parsed_output,
        messages=[*produced, {"role": "assistant", "content": final_text}],
        cost_usd=total_cost,
        follow_ups=follow_ups,
    )
    if queue:
        if follow_ups:
            await queue.put(StreamEvent(EventType.FOLLOW_UPS, {"questions": follow_ups}, agent_id))
        await queue.put(
            StreamEvent(
                EventType.AGENT_DONE,
                {"input_tokens": total_in, "output_tokens": total_out},
                agent_id,
            )
        )
    log.info(
        "agent done",
        event="agent_done",
        agent_id=agent_id,
        input_tokens=total_in,
        output_tokens=total_out,
        n_tool_calls=len(all_tool_calls),
        duration_ms=elapsed_ms(run_start),
    )

    if record_episode and agent.episodic_memory:
        await record_agent_episode(
            agent.episodic_memory, agent_result, _last_user_text(messages) or query_text, queue
        )
    return agent_result


def _last_user_text(messages: list[dict[str, Any]]) -> str:
    for m in reversed(messages):
        if m.get("role") == "user":
            return extract_text(m.get("content"))
    return ""


async def record_agent_episode(
    episodic_memory: Any,
    result: AgentResult,
    query: str,
    queue: asyncio.Queue[StreamEvent | None] | None = None,
    *,
    outcome: str | None = None,
    score: float | None = None,
) -> None:
    """Persist one :class:`~deepcrew.Episode` for a completed agent run."""
    from .episodic_memory import Episode

    resolved_score = score if score is not None else result.confidence
    if outcome is not None:
        resolved_outcome = outcome
    elif resolved_score is None:
        resolved_outcome = "unknown"
    else:
        resolved_outcome = "success" if resolved_score >= 0.7 else "partial"

    episode = Episode(
        query=query,
        response=result.text,
        outcome=resolved_outcome,  # type: ignore[arg-type]
        score=resolved_score,
        tools_used=sorted({tc["tool"] for tc in result.tool_calls}),
        agent_id=result.agent_id,
    )
    await episodic_memory.record(episode)
    if queue:
        await queue.put(
            StreamEvent(
                EventType.EPISODE_RECORDED,
                {"outcome": episode.outcome, "score": episode.score},
                result.agent_id,
            )
        )


@contextmanager
def _report_cancel(
    queue: asyncio.Queue[StreamEvent | None] | None, agent_id: str
) -> Iterator[None]:
    """Announce a cancelled run on the event stream, then let cancellation continue."""
    try:
        yield
    except asyncio.CancelledError:
        log.info("agent cancelled", event="cancelled", agent_id=agent_id)
        if queue:
            queue.put_nowait(StreamEvent(EventType.CANCELLED, {}, agent_id))
        raise


async def _emit_text(
    text: str,
    parts: list[str],
    queue: asyncio.Queue[StreamEvent | None] | None,
    agent_id: str,
) -> None:
    if not text:
        return
    parts.append(text)
    if queue:
        await queue.put(StreamEvent(EventType.TEXT_DELTA, {"chunk": text}, agent_id))


async def _fit_context(
    agent: Agent,
    history: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    queue: asyncio.Queue[StreamEvent | None] | None,
    agent_id: str,
    *,
    force: bool = False,
) -> None:
    """Compact ``history`` in place; ``force`` after the provider rejected it as too long."""
    manager = agent.context
    assert manager is not None
    if force:
        result = await manager.compact(
            history,
            agent.model,
            tools=tools or None,
            queue=queue,
            agent_id=agent_id,
            allow_drop=True,
        )
    else:
        result = await manager.prepare(
            history, agent.model, tools=tools or None, queue=queue, agent_id=agent_id
        )
    history[:] = result.messages


async def _close_stream(response: Any) -> None:
    """Best-effort close of an LLM stream abandoned by an error or cancellation."""
    aclose = getattr(response, "aclose", None)
    if inspect.iscoroutinefunction(aclose):
        try:
            await aclose()
        except Exception:
            log.debug("closing the LLM stream failed", exc_info=True)


def _usage_data(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cost_usd: float | None,
    latency_ms: float,
    ttft_ms: float | None,
) -> dict[str, Any]:
    window = get_model_info(model).context_window
    used = input_tokens + output_tokens
    return {
        "model": model,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost_usd": cost_usd,
        "latency_ms": latency_ms,
        "ttft_ms": ttft_ms,
        "context_window": window,
        "context_used_pct": round(100 * used / window, 2) if window else None,
    }


async def _dispatch_tool(
    tc: dict[str, Any],
    tool_map: dict[str, ToolDef],
    hooks: AgentHooks | None,
    queue: asyncio.Queue[StreamEvent | None] | None,
    agent_id: str,
    repeated: bool,
) -> tuple[str, bool]:
    """
    Run one tool call and report its outcome as soon as it finishes.

    Returns ``(content_for_the_model, succeeded)``. Tool failures become
    content; cancellation propagates.
    """
    call = {"tool": tc["name"], "tool_call_id": tc["id"]}
    started = time.perf_counter()
    event = EventType.TOOL_RESULT
    ok = False
    token = set_tool_context(ToolContext(agent_id, tc["id"], tc["name"], queue))
    try:
        if repeated:
            event = EventType.TOOL_DENIED
            call["reason"] = "repeated_call"
            content = (
                "Tool call refused: this exact call has already been made too many times. "
                "Use the earlier results or try a different approach."
            )
            log.warning("repeated tool call refused", agent_id=agent_id, tool=tc["name"])
        else:
            content = await _run_tool(tc, tool_map, hooks)
            ok = True
    except _ToolDenied:
        event = EventType.TOOL_DENIED
        content = "Tool call denied by user."
    except Exception as exc:
        content = f"Error executing tool '{tc['name']}': {exc}"
        log.warning(
            "tool raised",
            agent_id=agent_id,
            tool=tc["name"],
            error_type=type(exc).__name__,
            error=str(exc),
        )
    finally:
        reset_tool_context(token)

    if queue:
        data: dict[str, Any] = dict(call)
        if event is EventType.TOOL_RESULT:
            data.update(result=content, is_error=not ok, duration_ms=elapsed_ms(started))
        await queue.put(StreamEvent(event, data, agent_id))
    return content, ok


class _ToolDenied(Exception):
    """Internal marker: an ``AgentHooks.approve_tool`` hook denied this call."""


async def _run_tool(
    tc: dict[str, Any],
    tool_map: dict[str, ToolDef],
    hooks: AgentHooks | None,
) -> str:
    """Run a tool call, honoring approve_tool/on_tool_start/on_tool_end hooks."""
    if hooks and hooks.approve_tool is not None:
        try:
            approved = await hooks.approve_tool(tc["name"], tc["args"])
        except Exception:
            log.warning("approve_tool hook raised; denying call", tool=tc["name"], exc_info=True)
            approved = False
        if not approved:
            raise _ToolDenied()

    if hooks and hooks.on_tool_start is not None:
        try:
            await hooks.on_tool_start(tc["name"], tc["args"])
        except Exception:
            log.warning("on_tool_start hook raised", tool=tc["name"], exc_info=True)

    result = await _execute_tool(tc, tool_map)

    if hooks and hooks.on_tool_end is not None:
        try:
            await hooks.on_tool_end(tc["name"], result)
        except Exception:
            log.warning("on_tool_end hook raised", tool=tc["name"], exc_info=True)

    return result


def _strip_json_fences(text: str) -> str:
    """Strip a leading/trailing ```json ... ``` (or plain ```) code fence, if present."""
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.split("\n", 1)[1] if "\n" in stripped else stripped[3:]
        if stripped.endswith("```"):
            stripped = stripped[:-3]
    return stripped.strip()


async def _parse_structured_output(
    agent: Agent,
    text: str,
    history: list[dict[str, Any]],
) -> Any:
    """
    Parse ``text`` against ``agent.response_model``, with one repair attempt.

    On the first parse failure, re-prompts the model once with the error
    message and asks for corrected JSON. If that also fails, raises
    ``OutputParseError`` carrying the last raw response text.
    """
    model_cls = agent.response_model
    assert model_cls is not None
    try:
        return model_cls.model_validate_json(_strip_json_fences(text))
    except (ValidationError, json.JSONDecodeError) as exc:
        repair_messages = [
            *history,
            {"role": "assistant", "content": text},
            {
                "role": "user",
                "content": (
                    f"That response was not valid JSON matching the required schema. "
                    f"Error: {exc}. Respond ONLY with corrected JSON matching the schema."
                ),
            },
        ]
        resp = await litellm.acompletion(model=agent.model, messages=repair_messages, stream=False)
        repaired_text = resp.choices[0].message.content or ""
        try:
            return model_cls.model_validate_json(_strip_json_fences(repaired_text))
        except (ValidationError, json.JSONDecodeError) as exc2:
            raise OutputParseError(
                f"Agent output did not match response_model schema after "
                f"one repair attempt: {exc2}",
                raw_text=repaired_text,
            ) from exc2


async def _execute_tool(tc: dict[str, Any], tool_map: dict[str, ToolDef]) -> str:
    td = tool_map.get(tc["name"])
    if td is None:
        raise ToolError(f"Unknown tool: {tc['name']!r}")

    if td._callable is not None:
        result = td._callable(**tc["args"])
        if asyncio.iscoroutine(result):
            result = await result
        if isinstance(result, str):
            return result
        return json.dumps(result, default=str)

    if td._mcp_client is not None:
        result = await td._mcp_client.call_tool(tc["name"], tc["args"])
        if isinstance(result, str):
            return result
        return json.dumps(result, default=str)

    raise ToolError(f"Tool {tc['name']!r} has neither a callable nor an MCP client")


def _tool_def_to_litellm(td: ToolDef) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": td.name,
            "description": td.description,
            "parameters": td.parameters,
        },
    }
