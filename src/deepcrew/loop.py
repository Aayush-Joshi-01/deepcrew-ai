"""The refinement loop: run, grade, improve, until good enough."""

from __future__ import annotations

import asyncio
import hashlib
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from deepcrew import engine
from deepcrew.agent import Agent
from deepcrew.apex import APEXSynthesizer
from deepcrew.content import extract_text
from deepcrew.exceptions import LoopConvergedError
from deepcrew.logging_config import get_logger
from deepcrew.procedural_memory import ProceduralMemory
from deepcrew.skills import FunctionSkill, SkillRegistry
from deepcrew.types import AgentResult, EventType, StreamEvent, ToolDef
from deepcrew.usage import usage_scope
from deepcrew.verifier import Verifier, VerifierFeedback

if TYPE_CHECKING:
    from deepcrew.episodic_memory import EpisodicMemory

log = get_logger("loop")


@dataclass
class LoopConfig:
    """Controls the outer iteration loop over full agent runs."""

    max_iterations: int = 5
    convergence_fn: Callable[[AgentResult], bool] | None = None
    stop_condition: Callable[[AgentResult], bool] | None = None
    refine_prompt: str = (
        "Your previous answer was not yet complete or sufficiently accurate. "
        "Please refine and improve it."
    )
    verifier: Verifier | None = None
    """
    Optional structured critic. When set, its ``VerifierFeedback`` (score +
    specific issues + a concrete suggestion) drives both convergence and the
    refinement prompt sent for the next iteration, instead of the static
    ``refine_prompt`` string. Either ``convergence_fn`` or the verifier
    reporting ``converged=True`` is sufficient to stop the loop.
    """
    procedural_memory: ProceduralMemory | None = None
    """
    Optional durable, evolving playbook (see :class:`ProceduralMemory`). When
    set, accumulated strategies for ``task_tag`` are read and injected before
    the first iteration, and curated (merged with new insights) when the loop
    exits -- but only if ``verifier`` is also configured, since curation needs
    a ``VerifierFeedback`` to grade the run. With no verifier, this is a no-op.
    """
    task_tag: str | None = None
    """Playbook namespace for ``procedural_memory``. Defaults to ``agent.name``."""
    episodic_memory: EpisodicMemory | None = None
    """
    Optional durable episode log (see :class:`EpisodicMemory`). When set, one
    :class:`Episode` is recorded per iteration, its outcome/score taken from the
    verifier feedback for that iteration. Falls back to ``agent.episodic_memory``
    when this is unset. Recall (injecting past episodes) always happens via
    ``agent.episodic_memory`` in the runner.
    """
    adaptive: bool = False
    """
    When True, track the verifier score across iterations and stop early once
    improvement plateaus (see ``min_improvement``/``plateau_patience``),
    instead of always running ``max_iterations``. Requires ``verifier`` to be
    set -- with no verifier there is no score to track, so this is a no-op.
    Can only shorten the loop; ``max_iterations`` remains a hard ceiling.
    """
    min_improvement: float = 0.02
    """Minimum verifier-score delta between iterations to count as still improving."""
    plateau_patience: int = 2
    """Consecutive non-improving iterations tolerated before an adaptive early stop."""
    branches: int = 1
    """
    When > 1, run this many parallel candidate continuations per iteration
    (self-consistency) instead of a single linear path. The best branch is
    picked by ``verifier`` score when configured, or merged via
    ``APEXSynthesizer`` otherwise. Multiplies LLM call volume by ``branches``
    per iteration -- use deliberately.
    """
    auto_extract_skill: bool = False
    """
    When True, a loop run that genuinely converges (via ``convergence_fn`` or
    ``verifier``) with a quality signal >= ``skill_confidence_threshold`` is
    distilled into a reusable, replayable ``Skill`` and registered in
    ``SkillRegistry`` (Voyager-inspired). Never triggers on plain
    ``max_iterations`` exhaustion without convergence.
    """
    skill_confidence_threshold: float = 0.85
    """Minimum quality signal (verifier score, or AgentResult.confidence) to distill a skill."""


@dataclass
class LoopState:
    """Tracks state across loop iterations."""

    iteration: int
    results: list[AgentResult] = field(default_factory=list)


async def run_agent_loop(
    agent: Agent,
    messages: list[dict[str, Any]],
    *,
    tool_defs: list[ToolDef] | None = None,
    queue: asyncio.Queue[StreamEvent | None] | None = None,
    agent_id: str | None = None,
) -> AgentResult:
    """
    Outer iteration loop that repeatedly calls run_agent until convergence.

    Distinct from max_turns (which governs tool-call cycles within one run),
    this loop re-prompts the agent with a refinement message when the result
    does not satisfy convergence_fn.
    """
    if agent.loop_config is None:
        return await engine.run_agent_turns(
            agent, messages, tool_defs=tool_defs, queue=queue, agent_id=agent_id
        )
    refinement = _Refinement(agent, agent.loop_config, queue, agent_id or agent.name, tool_defs)
    with usage_scope() as ledger:
        result = await refinement.run(messages)
    result.usage_by_source = ledger.snapshot()
    return result


class _Refinement:
    """One refinement loop: run, grade, decide whether to go again."""

    def __init__(
        self,
        agent: Agent,
        config: LoopConfig,
        queue: asyncio.Queue[StreamEvent | None] | None,
        agent_id: str,
        tool_defs: list[ToolDef] | None,
    ) -> None:
        self.agent = agent
        self.config = config
        self.queue = queue
        self.agent_id = agent_id
        self.tool_defs = tool_defs
        self.tag = config.task_tag or agent.procedural_task_tag or agent.name
        self.query = ""
        self.state = LoopState(iteration=0)
        self.scores: list[float] = []
        self.plateau_count = 0
        self.last_feedback: VerifierFeedback | None = None

    async def run(self, messages: list[dict[str, Any]]) -> AgentResult:
        """Iterate until converged, plateaued or out of iterations."""
        self.query = _extract_query(messages)
        history = await self._with_playbook(messages)
        for iteration in range(self.config.max_iterations):
            result = await self._iterate(iteration, history)
            feedback = await self._grade(iteration, result)
            await self._record(result, feedback)

            if self._converged(result, feedback):
                await self._finish_converged(iteration, result, feedback)
                return result
            if self._plateaued():
                return await self._stop_early(iteration)

            history = [
                *history,
                {"role": "assistant", "content": result.text},
                {
                    "role": "user",
                    "content": _build_refine_message(self.config.refine_prompt, feedback),
                },
            ]

        await self._curate()
        return self.state.results[-1]

    async def _emit(self, event: EventType, data: dict[str, Any]) -> None:
        if self.queue:
            await self.queue.put(StreamEvent(event, data, self.agent_id))

    async def _with_playbook(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        memory = self.config.procedural_memory
        if memory is None:
            return list(messages)
        block = memory.render(await memory.load(self.tag))
        if not block:
            return list(messages)
        return [{"role": "system", "content": block}, *messages]

    async def _iterate(self, iteration: int, history: list[dict[str, Any]]) -> AgentResult:
        self.state.iteration = iteration
        log.info(
            "loop iteration",
            event="loop_iteration",
            agent_id=self.agent_id,
            iteration=iteration + 1,
            max_iterations=self.config.max_iterations,
        )
        await self._emit(EventType.LOOP_ITERATION, {"iteration": iteration, "converged": False})

        if self.config.branches > 1:
            result = await self._branch(history)
        else:
            result = await self._run_once(history)
        result.loop_iterations = iteration + 1
        self.state.results.append(result)

        if self.config.stop_condition and self.config.stop_condition(result):
            await self._curate()
            raise LoopConvergedError(
                f"Agent {self.agent_id!r} loop stopped at iteration {iteration} "
                "by stop_condition",
                result=result,
            )
        return result

    async def _run_once(self, history: list[dict[str, Any]]) -> AgentResult:
        return await engine.run_agent_turns(
            self.agent,
            history,
            tool_defs=self.tool_defs,
            queue=self.queue,
            agent_id=self.agent_id,
            record_episode=False,
        )

    async def _grade(self, iteration: int, result: AgentResult) -> VerifierFeedback | None:
        if self.config.verifier is None:
            return None
        feedback = await self.config.verifier.evaluate(
            self.query, result, default_model=self.agent.model
        )
        self.last_feedback = feedback
        self.scores.append(feedback.score)
        log.info(
            "verifier scored",
            event="verifier_scored",
            agent_id=self.agent_id,
            iteration=iteration + 1,
            score=feedback.score,
            n_issues=len(feedback.issues),
            converged=feedback.converged,
        )
        data = {"iteration": iteration, "score": feedback.score, "issues": feedback.issues}
        await self._emit(EventType.VERIFIER_SCORED, data)
        return feedback

    async def _record(self, result: AgentResult, feedback: VerifierFeedback | None) -> None:
        episodic = self.config.episodic_memory or self.agent.episodic_memory
        if episodic is None:
            return
        score = feedback.score if feedback is not None else result.confidence
        outcome = None
        if feedback is not None:
            outcome = "success" if feedback.converged else "partial"
        await engine.record_agent_episode(
            episodic, result, self.query, self.queue, outcome=outcome, score=score
        )

    def _converged(self, result: AgentResult, feedback: VerifierFeedback | None) -> bool:
        if self.config.convergence_fn and self.config.convergence_fn(result):
            return True
        return feedback is not None and feedback.converged

    async def _finish_converged(
        self, iteration: int, result: AgentResult, feedback: VerifierFeedback | None
    ) -> None:
        log.info(
            "loop converged",
            event="loop_iteration",
            agent_id=self.agent_id,
            iteration=iteration + 1,
        )
        await self._emit(EventType.LOOP_ITERATION, {"iteration": iteration, "converged": True})
        await self._curate()
        await self._extract_skill(result, feedback)

    def _plateaued(self) -> bool:
        if not self.config.adaptive or len(self.scores) < 2:
            return False
        improved = self.scores[-1] - self.scores[-2] >= self.config.min_improvement
        self.plateau_count = 0 if improved else self.plateau_count + 1
        return self.plateau_count >= self.config.plateau_patience

    async def _stop_early(self, iteration: int) -> AgentResult:
        """Return the best-scoring result once improvement has stalled."""
        scored = zip(self.scores, self.state.results, strict=False)
        best = max(scored, key=lambda pair: pair[0])[1]
        log.info(
            "loop early stop (plateau)",
            event="loop_iteration",
            agent_id=self.agent_id,
            iteration=iteration + 1,
            plateau_count=self.plateau_count,
        )
        data = {"iteration": iteration, "converged": False, "early_stop": "plateau"}
        await self._emit(EventType.LOOP_ITERATION, data)
        await self._curate()
        return best

    async def _curate(self) -> None:
        memory = self.config.procedural_memory
        if memory is None or self.last_feedback is None:
            return
        count = await memory.curate(self.tag, self.last_feedback, self.state.results)
        log.info(
            "playbook updated",
            event="playbook_updated",
            agent_id=self.agent_id,
            task_tag=self.tag,
            entry_count=count,
        )
        await self._emit(EventType.PLAYBOOK_UPDATED, {"task_tag": self.tag, "entry_count": count})

    async def _extract_skill(self, result: AgentResult, feedback: VerifierFeedback | None) -> None:
        if not self.config.auto_extract_skill:
            return
        quality = feedback.score if feedback is not None else result.confidence
        if quality is None or quality < self.config.skill_confidence_threshold:
            return
        name = _distilled_skill_name(self.tag, self.query)
        description = _distilled_skill_description(self.query)
        SkillRegistry.register(_make_distilled_skill(self.agent, name, description))
        log.info(
            "skill extracted",
            event="skill_extracted",
            agent_id=self.agent_id,
            skill_name=name,
            score=quality,
        )
        await self._emit(EventType.SKILL_EXTRACTED, {"skill_name": name, "score": quality})

    async def _branch(self, history: list[dict[str, Any]]) -> AgentResult:
        """
        Run ``branches`` parallel candidates and pick the best by verifier score,
        or merge them with APEX when no verifier is configured.
        """
        candidates = await asyncio.gather(
            *[self._run_once(history) for _ in range(self.config.branches)]
        )
        total_in = sum(r.input_tokens for r in candidates)
        total_out = sum(r.output_tokens for r in candidates)
        index: int | None = None
        score: float | None

        if self.config.verifier is not None:
            chosen, index, score = await self._best_of(candidates)
            log.info(
                "branch selected",
                event="branch_selected",
                agent_id=self.agent_id,
                branch_count=self.config.branches,
                winning_index=index,
                winning_score=score,
            )
        else:
            synthesizer = APEXSynthesizer(self.agent.model)
            chosen = await synthesizer.synthesize(self.query, candidates, queue=self.queue)
            chosen.agent_id = self.agent_id
            score = chosen.confidence

        chosen.input_tokens = total_in
        chosen.output_tokens = total_out
        data = {
            "branch_count": self.config.branches,
            "winning_index": index,
            "winning_score": score,
        }
        await self._emit(EventType.BRANCH_SELECTED, data)
        return chosen

    async def _best_of(self, candidates: list[AgentResult]) -> tuple[AgentResult, int, float]:
        verifier = self.config.verifier or Verifier()
        graded = await asyncio.gather(
            *[verifier.evaluate(self.query, r, default_model=self.agent.model) for r in candidates]
        )
        index = max(range(len(graded)), key=lambda i: graded[i].score)
        return candidates[index], index, graded[index].score


def _distilled_skill_name(tag: str, original_query: str) -> str:
    """Deterministic skill name: sanitized task_tag/agent name + a short query hash."""
    # A name, not a security boundary; SHA-1 keeps existing skill names stable.
    digest = hashlib.sha1(original_query.encode("utf-8"), usedforsecurity=False).hexdigest()[:8]
    safe_tag = re.sub(r"[^a-zA-Z0-9_]+", "_", tag).strip("_") or "agent"
    return f"{safe_tag}_{digest}"


def _distilled_skill_description(original_query: str) -> str:
    """Cheap, deterministic description built from the original query (no LLM call)."""
    snippet = original_query.strip().replace("\n", " ")[:150]
    return f"Reuses a proven approach that successfully handled: {snippet}"


def _make_distilled_skill(agent: Agent, name: str, description: str) -> FunctionSkill:
    """
    Build a replayable Skill: it re-runs the original agent (same system_prompt,
    tools, mcps, skills) against a new task, rather than memoizing one frozen
    answer -- so the distilled skill generalizes to similar future tasks.
    """

    async def _replay(task: str) -> str:
        replay_agent = Agent(
            name=agent.name,
            model=agent.model,
            system_prompt=agent.system_prompt,
            mcps=agent.mcps,
            tools=agent.tools,
            max_turns=agent.max_turns,
            temperature=agent.temperature,
            max_tokens=agent.max_tokens,
            extra_params=agent.extra_params,
            skills=agent.skills,
        )
        result = await engine.run_agent_turns(replay_agent, [{"role": "user", "content": task}])
        return result.text

    return FunctionSkill(
        _fn=_replay,
        _name=name,
        _description=description,
        _parameters={
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": "The specific task to complete using this proven approach.",
                },
            },
            "required": ["task"],
        },
    )


def _extract_query(messages: list[dict[str, Any]]) -> str:
    """Return the text of the first user-role message, used by the verifier."""
    for m in messages:
        if m.get("role") == "user":
            text = extract_text(m.get("content"))
            if text:
                return text
    return ""


def _build_refine_message(default_prompt: str, feedback: VerifierFeedback | None) -> str:
    """Build the next refinement prompt from verifier feedback when available."""
    if feedback is None or (not feedback.issues and not feedback.suggestion):
        return default_prompt

    parts = ["Your previous answer needs improvement."]
    if feedback.issues:
        bullets = "\n".join(f"- {issue}" for issue in feedback.issues)
        parts.append(f"Specific issues:\n{bullets}")
    if feedback.suggestion:
        parts.append(f"Suggestion: {feedback.suggestion}")
    return "\n\n".join(parts)


async def search_loop(
    query: str,
    search_tool: Callable[..., Any],
    *,
    agent: Agent,
    max_iterations: int = 3,
    confidence_threshold: float = 0.8,
    queue: asyncio.Queue[StreamEvent | None] | None = None,
) -> AgentResult:
    """
    Convenience wrapper: run an agent in a loop until its confidence score
    meets *confidence_threshold* or *max_iterations* is exhausted.
    """
    loop_agent = Agent(
        name=agent.name,
        model=agent.model,
        system_prompt=agent.system_prompt,
        tools=[search_tool],
        max_turns=agent.max_turns,
        temperature=agent.temperature,
        max_tokens=agent.max_tokens,
        extra_params=agent.extra_params,
        loop_config=LoopConfig(
            max_iterations=max_iterations,
            convergence_fn=lambda r: (r.confidence or 0.0) >= confidence_threshold,
        ),
    )

    return await run_agent_loop(
        loop_agent,
        [{"role": "user", "content": query}],
        queue=queue,
    )
