"""Routing a query to one agent or several, then synthesizing."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncGenerator
from typing import Any

import litellm

from deepcrew.agent import Agent
from deepcrew.apex import ApexConfig, APEXSynthesizer
from deepcrew.content import ContentPart, TextPart, describe_attachments
from deepcrew.exceptions import RouterError
from deepcrew.llm_call import ask_once, parse_json_object
from deepcrew.logging_config import elapsed_ms, get_logger
from deepcrew.runner import run_agent
from deepcrew.spawner import ToolAllocator, make_spawn_tool
from deepcrew.stream import StreamPolicy, filter_stream, make_error_event, queue_to_stream
from deepcrew.types import AgentResult, EventType, OrchestratorResult, StreamEvent, ToolDef
from deepcrew.usage import Usage, usage_scope
from deepcrew.verifier import Verifier

litellm.drop_params = True

log = get_logger("orchestrator")

_ROUTER_SYSTEM = """\
You are a task decomposition specialist.
Given a user query and a list of available agents, decide the best execution plan.

Rules:
- Use "single" when one agent is clearly the best fit or the task is simple.
- Use "parallel" when multiple agents can independently work on different aspects
  of the task simultaneously (research + analysis + writing, for example).
- Never assign the same task to two agents.
- Limit parallel agents to those that are truly helpful for this specific query.

Available agents:
{agent_descriptions}
{tool_section}
Respond with ONLY valid JSON, exactly one of:
  {{"route": "single", "agent": "<name>", "task": "<specific task for the agent>"}}
  {{"route": "parallel", "agents": [{{"name": "<name>", "task": "<specific task>"}}, ...]}}
"""

_ROUTER_TOOL_SECTION = """\

Available global tools (assign relevant ones to each agent when routing parallel):
{tool_descriptions}

For parallel routing, you may optionally include a "tools" array per agent:
  {{"route": "parallel", "agents": [{{"name": "<name>", "task": "...", "tools": ["tool_a"]}}, ...]}}
"""

_SYNTHESIZER_SYSTEM = """\
You are a synthesis specialist.
You receive results from multiple specialized agents who worked in parallel.
Synthesize all their findings into a single, cohesive, well-structured response.
Do NOT mention agents or attribute information to specific agents.
Just produce the best unified answer.
"""


def _build_user_message(task: str, attachments: list[ContentPart] | None) -> dict[str, Any]:
    """Build a user message, attaching images/documents when present."""
    if not attachments:
        return {"role": "user", "content": task}
    return {
        "role": "user",
        "content": [TextPart(task).to_block(), *(p.to_block() for p in attachments)],
    }


def _log_routing(routing: dict[str, Any]) -> None:
    mode = routing.get("route", "single")
    if mode == "single":
        agents = [routing.get("agent")]
    else:
        agents = [a.get("name") for a in routing.get("agents", [])]
    log.info("routing decision", event="agent_start", mode=mode, agents=agents)


def _collect_result(events: list[StreamEvent]) -> OrchestratorResult:
    """Rebuild the run's result from the events it emitted."""
    models: dict[str, str] = {}
    text_parts: dict[str, list[str]] = {}
    agent_results: list[AgentResult] = []
    final_text = ""
    spent: dict[str, Usage] = {}
    for ev in events:
        if ev.event == EventType.AGENT_START:
            models[ev.agent_id] = ev.data.get("model", "")
            text_parts[ev.agent_id] = []
        elif ev.event == EventType.GUARDRAIL_FAILED:
            text_parts[ev.agent_id] = []  # the rejected attempt
        elif ev.event == EventType.BACKGROUND_NOTIFICATION:
            text_parts[ev.agent_id] = []  # only the response to the report counts
        elif ev.event == EventType.TEXT_DELTA:
            text_parts.setdefault(ev.agent_id, []).append(ev.data.get("chunk", ""))
        elif ev.event == EventType.AGENT_DONE:
            agent_results.append(
                AgentResult(
                    agent_id=ev.agent_id,
                    text="".join(text_parts.get(ev.agent_id, [])),
                    input_tokens=ev.data.get("input_tokens", 0),
                    output_tokens=ev.data.get("output_tokens", 0),
                    model=models.get(ev.agent_id, ""),
                )
            )
        elif ev.event == EventType.DONE:
            final_text = ev.data.get("final_text", "")
            spent = {name: Usage(**values) for name, values in ev.data.get("usage", {}).items()}

    return OrchestratorResult(
        final_text=final_text,
        agent_results=agent_results,
        total_input_tokens=sum(r.input_tokens for r in agent_results),
        total_output_tokens=sum(r.output_tokens for r in agent_results),
        usage_by_source=spent,
    )


class Orchestrator:
    """
    Automated multi-agent orchestrator with APEX (Assembly & Precision Executor) synthesis.

    Runs a three-stage pipeline:

    1. **Router / NIA** (Navigator & Intelligence Allocator) — a lightweight
       LLM call that reads the user query and the list of available agents,
       then decides whether to route to a single agent or fan out to multiple
       agents running in parallel. When ``global_tools`` are provided, NIA
       also performs intelligent tool allocation per agent.
    2. **Execution** — the chosen agent(s) run via :func:`run_agent`, either
       one at a time or concurrently via ``asyncio.gather``. When
       ``enable_spawn=True``, every agent receives a ``spawn_agent`` meta-tool
       so it can dynamically create sub-agents mid-loop.
    3. **APEX** (Assembly & Precision Executor) — if multiple agents ran, the
       APEX synthesizer merges their outputs with confidence scoring and
       optional source citation.

    Parameters
    ----------
    agents:
        The pool of agents the orchestrator can choose from.
    router_model:
        LiteLLM model string used for the routing decision.
    synthesizer_model:
        Backward-compat alias for ``apex_model``.
    apex_model:
        LiteLLM model string for the APEX synthesis step.
        Defaults to ``router_model``.
    apex_config:
        Fine-grained APEX configuration (confidence threshold, citations, etc.).
    router_system_prompt:
        Override the built-in router system prompt.
    synthesizer_system_prompt:
        Override the built-in synthesizer system prompt (used only when
        ``apex_config`` is not set).
    max_parallel_agents:
        Cap on the number of agents the router may spawn in parallel.
    global_tools:
        Pool of ToolDefs available for intelligent allocation to agents.
    enable_spawn:
        When True, inject a ``spawn_agent`` meta-tool into every running agent
        so it can dynamically spawn sub-agents mid-loop.
    max_spawn_depth:
        Hard, never-exceeded ceiling on nesting depth for recursive spawning
        (a spawned sub-agent spawning its own sub-agent, and so on). Only
        relevant when ``enable_spawn=True``. Defaults to 2 (one nested level).
    spawn_complexity_check:
        Optional ``Verifier`` whose ``assess_complexity()`` gates whether a
        newly-spawned sub-agent is worth giving its own nested spawn tool to,
        below the hard ``max_spawn_depth`` cap.
    """

    def __init__(  # pylint: disable=too-many-arguments,too-many-positional-arguments  # public
        self,
        agents: list[Agent],
        router_model: str = "openai/gpt-4o-mini",
        synthesizer_model: str | None = None,
        apex_model: str | None = None,
        apex_config: ApexConfig | None = None,
        router_system_prompt: str | None = None,
        synthesizer_system_prompt: str | None = None,
        max_parallel_agents: int = 5,
        global_tools: list[ToolDef] | None = None,
        enable_spawn: bool = False,
        max_spawn_depth: int = 2,
        spawn_complexity_check: Verifier | None = None,
    ) -> None:
        self.agents: dict[str, Agent] = {a.name: a for a in agents}
        self.router_model = router_model
        # apex_model takes priority; synthesizer_model kept for backward compat
        self._apex_model = apex_model or synthesizer_model or router_model
        # Keep as a property for backward compat
        self.synthesizer_model = self._apex_model
        self._apex_config = apex_config
        self._router_system = router_system_prompt or _ROUTER_SYSTEM
        self._synth_system = synthesizer_system_prompt or _SYNTHESIZER_SYSTEM
        self.max_parallel_agents = max_parallel_agents
        self._global_tools: list[ToolDef] = global_tools or []
        self._enable_spawn = enable_spawn
        self._max_spawn_depth = max_spawn_depth
        self._spawn_complexity_check = spawn_complexity_check
        self._apex = APEXSynthesizer(self._apex_model, apex_config)

    async def run(
        self,
        query: str,
        context: dict[str, Any] | None = None,  # pylint: disable=unused-argument  # reserved
        *,
        attachments: list[ContentPart] | None = None,
    ) -> OrchestratorResult:
        """Run the orchestration pipeline and return the complete result.

        ``attachments`` (images/PDFs built with :func:`deepcrew.image` /
        :func:`deepcrew.pdf`) are given to every executing agent, but never to
        the router, which runs in JSON mode and only sees a text summary of
        how many attachments exist.
        """
        queue: asyncio.Queue[StreamEvent | None] = asyncio.Queue()
        task = asyncio.create_task(self._orchestrate(query, queue, attachments=attachments))
        return _collect_result([event async for event in queue_to_stream(queue, task)])

    def stream(
        self,
        query: str,
        context: dict[str, Any] | None = None,  # pylint: disable=unused-argument  # reserved
        *,
        attachments: list[ContentPart] | None = None,
        policy: StreamPolicy | None = None,
    ) -> AsyncGenerator[StreamEvent, None]:
        """Stream events as the orchestration pipeline runs.

        See :meth:`run` for how ``attachments`` are distributed. ``policy``
        filters which event types are yielded (see :class:`StreamPolicy`);
        it is a view over the stream only and never affects execution.
        """
        queue: asyncio.Queue[StreamEvent | None] = asyncio.Queue()
        task = asyncio.create_task(self._orchestrate(query, queue, attachments=attachments))
        stream = queue_to_stream(queue, task)
        if policy is not None:
            stream = filter_stream(stream, policy)
        return stream

    async def _orchestrate(
        self,
        query: str,
        queue: asyncio.Queue[StreamEvent | None],
        *,
        attachments: list[ContentPart] | None = None,
    ) -> None:
        started = time.perf_counter()
        try:
            with usage_scope() as ledger:
                routing = await self._route(query, attachments=attachments)
                _log_routing(routing)
                spawn_tools = self._spawn_tools(queue)
                if routing["route"] == "single":
                    result = await self._run_single(routing, query, queue, attachments, spawn_tools)
                    agent_results, final_text = [result], result.text
                else:
                    agent_results = await self._run_parallel(
                        routing, query, queue, attachments, spawn_tools
                    )
                    final_text = (await self._apex.synthesize(query, agent_results, queue)).text

            log.info(
                "orchestrator done",
                event="done",
                n_agents=len(agent_results),
                duration_ms=elapsed_ms(started),
            )
            data = {"final_text": final_text, "usage": ledger.dump()}
            await queue.put(StreamEvent(EventType.DONE, data, "orchestrator"))
        except Exception as exc:  # pylint: disable=broad-exception-caught  # becomes an event
            log.exception("orchestrator run failed", event="error")
            await queue.put(make_error_event("orchestrator", str(exc)))
        finally:
            await queue.put(None)

    def _spawn_tools(self, queue: asyncio.Queue[StreamEvent | None]) -> list[ToolDef]:
        """The spawn meta-tool, when spawning is enabled."""
        if not (self._enable_spawn and self._global_tools):
            return []
        return [
            make_spawn_tool(
                self._global_tools,
                queue,
                self.router_model,
                "orchestrator",
                current_depth=0,
                max_depth=self._max_spawn_depth,
                complexity_check=self._spawn_complexity_check,
            )
        ]

    async def _tools_for(
        self, agent: Agent, spec: dict[str, Any], spawn_tools: list[ToolDef]
    ) -> list[ToolDef] | None:
        """The agent's tools plus allocated ones; None when there is nothing to add."""
        extra = [*spawn_tools, *await self._get_allocated_tools(spec)]
        return await agent.get_tool_defs() + extra if extra else None

    async def _run_single(
        self,
        routing: dict[str, Any],
        query: str,
        queue: asyncio.Queue[StreamEvent | None],
        attachments: list[ContentPart] | None,
        spawn_tools: list[ToolDef],
    ) -> AgentResult:
        name = routing.get("agent", "")
        agent = self._get_agent(name)
        return await run_agent(
            agent,
            [_build_user_message(routing.get("task", query), attachments)],
            tool_defs=await self._tools_for(agent, routing, spawn_tools),
            queue=queue,
            agent_id=name,
        )

    async def _run_parallel(
        self,
        routing: dict[str, Any],
        query: str,
        queue: asyncio.Queue[StreamEvent | None],
        attachments: list[ContentPart] | None,
        spawn_tools: list[ToolDef],
    ) -> list[AgentResult]:
        """Fan out. A failed agent is reported and left out; the rest still count."""
        specs = routing.get("agents", [])[: self.max_parallel_agents]
        log.info("fan-out start", event="agent_start", n_agents=len(specs))
        runs = []
        for spec in specs:
            agent = self._get_agent(spec["name"])
            # Every parallel agent gets the full attachment set: the router cannot
            # reliably partition images/documents across sub-tasks, so duplication
            # is the safe default.
            runs.append(
                run_agent(
                    agent,
                    [_build_user_message(spec.get("task", query), attachments)],
                    tool_defs=await self._tools_for(agent, spec, spawn_tools),
                    queue=queue,
                    agent_id=spec["name"],
                )
            )

        results: list[AgentResult] = []
        for outcome in await asyncio.gather(*runs, return_exceptions=True):
            if isinstance(outcome, BaseException):
                log.warning(
                    "parallel agent failed",
                    error_type=type(outcome).__name__,
                    error=str(outcome),
                )
                await queue.put(make_error_event("orchestrator", str(outcome)))
            else:
                results.append(outcome)
        return results

    async def _route(
        self, query: str, *, attachments: list[ContentPart] | None = None
    ) -> dict[str, Any]:
        agent_descriptions = "\n".join(
            f"- {name}: {agent.system_prompt[:120] or '(no description)'}"
            for name, agent in self.agents.items()
        )

        tool_section = ""
        if self._global_tools:
            tool_descriptions = "\n".join(
                f"- {td.name}: {td.description}" for td in self._global_tools
            )
            tool_section = _ROUTER_TOOL_SECTION.format(tool_descriptions=tool_descriptions)

        system = self._router_system.format(
            agent_descriptions=agent_descriptions,
            tool_section=tool_section,
        )

        # The router always runs in JSON mode on plain text — attachments are
        # never sent to it, only described, so executing agents see the images.
        router_query = query
        attachment_note = describe_attachments(attachments)
        if attachment_note:
            router_query = (
                f"{query}\n\n{attachment_note} will be provided to the executing agent(s)."
            )

        raw = await ask_once(
            self.router_model,
            router_query,
            system=system,
            source="router",
            response_format={"type": "json_object"},
        )
        routing = parse_json_object(raw)
        if routing is None:
            raise RouterError(f"Router returned invalid JSON: {raw!r}")
        return routing

    async def _get_allocated_tools(self, spec: dict[str, Any]) -> list[ToolDef]:
        """Return globally-allocated tools for a routing spec entry."""
        if not self._global_tools:
            return []
        requested_names: list[str] = spec.get("tools", [])
        if requested_names:
            name_set = set(requested_names)
            return [td for td in self._global_tools if td.name in name_set]
        # If router didn't assign tools, use ToolAllocator
        task = spec.get("task", "")
        if task:
            allocator = ToolAllocator(self.router_model)
            return await allocator.allocate(task, self._global_tools)
        return []

    async def _synthesize(
        self,
        original_query: str,
        results: list[AgentResult],
        queue: asyncio.Queue[StreamEvent | None],
    ) -> str:
        """Backward-compat wrapper that delegates to APEX."""
        result = await self._apex.synthesize(original_query, results, queue)
        return result.text

    def _get_agent(self, name: str) -> Agent:
        if name not in self.agents:
            available = ", ".join(self.agents)
            raise RouterError(
                f"Router chose agent {name!r} but it is not in the agent pool. "
                f"Available: {available}"
            )
        return self.agents[name]
