"""Result and event types shared across the library."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from deepcrew.usage import Usage, total_usage


class EventType(StrEnum):
    """Every kind of event a run can emit."""

    AGENT_START = "agent_start"
    TEXT_DELTA = "text_delta"
    THINKING_DELTA = "thinking_delta"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    TOOL_DENIED = "tool_denied"
    AGENT_DONE = "agent_done"
    STEP_START = "step_start"
    STEP_DONE = "step_done"
    ERROR = "error"
    DONE = "done"
    # v0.2.0
    RETRY_ATTEMPT = "retry_attempt"
    FALLBACK_TRIGGERED = "fallback_triggered"
    MEMORY_STORE = "memory_store"
    MEMORY_RETRIEVE = "memory_retrieve"
    LOOP_ITERATION = "loop_iteration"
    SPAWN_AGENT = "spawn_agent"
    APEX_START = "apex_start"
    APEX_DONE = "apex_done"
    # v0.3.0
    VERIFIER_SCORED = "verifier_scored"
    PLAYBOOK_UPDATED = "playbook_updated"
    BRANCH_SELECTED = "branch_selected"
    SKILL_EXTRACTED = "skill_extracted"
    # v0.6.0
    EPISODE_RECALLED = "episode_recalled"
    EPISODE_RECORDED = "episode_recorded"
    # v0.7.0
    TOOL_ARGS_DELTA = "tool_args_delta"
    TOOL_PROGRESS = "tool_progress"
    USAGE = "usage"
    CANCELLED = "cancelled"
    COMPACTION_START = "compaction_start"
    COMPACTION_DONE = "compaction_done"
    FOLLOW_UPS = "follow_ups"
    ARTIFACT_CREATED = "artifact_created"
    ARTIFACT_UPDATED = "artifact_updated"
    CHECKPOINT_SAVED = "checkpoint_saved"
    SANDBOX_START = "sandbox_start"
    SANDBOX_OUTPUT = "sandbox_output"
    SANDBOX_EXIT = "sandbox_exit"
    GUARDRAIL_FAILED = "guardrail_failed"
    PLAN_UPDATED = "plan_updated"
    KNOWLEDGE_RETRIEVED = "knowledge_retrieved"
    # v0.8.0
    BACKGROUND_TASK_STARTED = "background_task_started"
    BACKGROUND_TASK_DONE = "background_task_done"
    BACKGROUND_NOTIFICATION = "background_notification"
    # v0.9.0
    LIMIT_REACHED = "limit_reached"


@dataclass
class StreamEvent:
    """A single event emitted during agent execution."""

    event: EventType
    data: dict[str, Any]
    agent_id: str = ""

    def to_sse(self) -> str:
        """Encode as a Server-Sent Event string, ready to stream over HTTP."""
        payload = {"agent_id": self.agent_id, **self.data}
        return f"event: {self.event.value}\ndata: {json.dumps(payload)}\n\n"

    def to_dict(self) -> dict[str, Any]:
        """As a JSON-friendly dict."""
        return {"event": self.event.value, "agent_id": self.agent_id, **self.data}


@dataclass
class ToolDef:
    """Unified tool definition used by the runner regardless of tool source."""

    name: str
    description: str
    parameters: dict[str, Any]
    _callable: Callable[..., Any] | None = field(default=None, repr=False)
    _mcp_client: Any | None = field(default=None, repr=False)

    @property
    def function(self) -> Callable[..., Any] | None:
        """The Python callable behind this tool, if it is a local one."""
        return self._callable

    @property
    def mcp_client(self) -> Any | None:
        """The MCP client that serves this tool, if it is a remote one."""
        return self._mcp_client


@dataclass
class AgentResult:
    """Result produced by a single agent after its agentic loop completes."""

    agent_id: str
    text: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = ""
    confidence: float | None = None
    loop_iterations: int = 0
    # Number of past episodes recalled into context from Agent.episodic_memory.
    episodes_recalled: int = 0
    # Set when Agent.response_model is used: the validated pydantic model
    # instance parsed from `text`. None otherwise.
    parsed: Any | None = None
    # The messages this run produced (assistant turns and tool results, ending
    # with the final answer), ready to append to a conversation history.
    messages: list[dict[str, Any]] = field(default_factory=list)
    # Estimated spend for this run's LLM calls; None if the model has no pricing.
    cost_usd: float | None = None
    # Suggested next questions, when Agent.follow_up_questions is set.
    follow_ups: list[str] = field(default_factory=list)
    # Size of the last request sent to the model: what the context window holds
    # now. ``input_tokens`` is the sum over every call of the run.
    context_tokens: int = 0
    # The ``RunLimits`` cap that ended the run early, if one did.
    stopped_by: str | None = None
    # Everything the run spent, by source: its own turns, sub-agents, judges.
    usage_by_source: dict[str, Usage] = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        """Input plus output tokens."""
        return self.input_tokens + self.output_tokens

    @property
    def total_usage(self) -> Usage:
        """What the whole run spent; ``cost_usd`` above counts only the agent's own turns."""
        return total_usage(self.usage_by_source)


@dataclass
class WorkflowResult:
    """Result produced by a completed workflow run."""

    outputs: dict[str, AgentResult]
    final_output: AgentResult | None
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    usage_by_source: dict[str, Usage] = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        """Input plus output tokens."""
        return self.total_input_tokens + self.total_output_tokens

    @property
    def total_usage(self) -> Usage:
        """What the whole run spent."""
        return total_usage(self.usage_by_source)


@dataclass
class OrchestratorResult:
    """Result produced by an automated orchestrator run."""

    final_text: str
    agent_results: list[AgentResult] = field(default_factory=list)
    router_result: AgentResult | None = None
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    usage_by_source: dict[str, Usage] = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        """Input plus output tokens."""
        return self.total_input_tokens + self.total_output_tokens

    @property
    def total_usage(self) -> Usage:
        """What the whole run spent, including the router and synthesis."""
        return total_usage(self.usage_by_source)
