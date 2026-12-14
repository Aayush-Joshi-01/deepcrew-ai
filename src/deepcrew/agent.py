from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .tools import fn_to_tool_def
from .types import ToolDef

if TYPE_CHECKING:
    from pydantic import BaseModel

    from .episodic_memory import EpisodicMemory
    from .hooks import AgentHooks
    from .loop import LoopConfig
    from .mcp.base import MCPClient
    from .memory.base import MemoryProvider
    from .procedural_memory import ProceduralMemory
    from .retry import FallbackChain, RetryPolicy
    from .skills.base import Skill


@dataclass
class Agent:
    """
    Defines a single AI agent: model, system prompt, and its tools.

    Parameters
    ----------
    name:
        Unique identifier used in logs and result objects.
    model:
        LiteLLM model string, e.g. ``"openai/gpt-4o"``,
        ``"anthropic/claude-opus-4-8"``, ``"gemini/gemini-2.0-flash"``.
    system_prompt:
        The agent's system/instruction prompt.
    mcps:
        MCP clients (StdioMCP, SSEMCP, or HTTPMCP) whose tools this agent
        can use.
    tools:
        Plain Python callables decorated with @tool (or undecorated).
        Schemas are auto-generated from type hints.
    max_turns:
        Maximum LLM→tool→LLM cycles before raising MaxTurnsError.
    max_identical_tool_calls:
        Loop guard. If set, a tool call repeated with identical arguments more
        than this many times in one run is refused (the model is told why)
        instead of executed. None (default) disables the guard.
    temperature:
        Sampling temperature forwarded to the LLM. None uses provider default.
    max_tokens:
        Maximum output tokens. None uses provider default.
    extra_params:
        Any additional kwargs forwarded verbatim to ``litellm.acompletion``.
    retry_policy:
        Retry configuration for transient LLM failures.
    fallback_chain:
        Ordered list of fallback model strings if all retries fail.
    memory:
        Pluggable memory provider for context injection and storage.
    loop_config:
        Outer iteration loop configuration (refinement loop over full runs).
    skills:
        Higher-level reusable capability bundles exposed to the LLM as tools.
    procedural_memory:
        Optional durable, evolving playbook (see ``ProceduralMemory``). When
        set, accumulated strategies are read and injected into context on
        every run of this agent (single-shot or looped). Writing/curating
        new strategies only happens via a loop whose ``LoopConfig`` also has
        ``procedural_memory`` configured (typically the same instance).
    procedural_task_tag:
        Playbook namespace for ``procedural_memory``. Defaults to ``name``.
        Set this to the same value as ``LoopConfig.task_tag`` when a loop
        curates under a custom tag, so single-shot runs read the same playbook.
    episodic_memory:
        Optional durable log of past runs (see ``EpisodicMemory``). When set,
        every run recalls relevant past episodes into context beforehand and
        records the outcome afterwards (one episode per refinement iteration
        in a loop).
    response_model:
        Optional pydantic model. When set, the agent's final (non-tool-call)
        text is validated against this schema and made available as
        ``AgentResult.parsed``. One automatic repair attempt is made if the
        first response isn't valid JSON matching the schema; if that also
        fails, ``OutputParseError`` is raised.
    hooks:
        Optional lifecycle hooks (see ``AgentHooks``) for human-in-the-loop
        control, e.g. approving or denying individual tool calls. Distinct
        from the observe-only event stream: hooks can alter execution.
    """

    name: str
    model: str
    system_prompt: str = ""
    mcps: list[MCPClient] = field(default_factory=list)
    tools: list[Callable[..., Any]] = field(default_factory=list)
    max_turns: int = 10
    max_identical_tool_calls: int | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    extra_params: dict[str, Any] = field(default_factory=dict)
    retry_policy: RetryPolicy | None = field(default=None)
    fallback_chain: FallbackChain | None = field(default=None)
    memory: MemoryProvider | None = field(default=None)
    loop_config: LoopConfig | None = field(default=None)
    skills: list[Skill] = field(default_factory=list)
    procedural_memory: ProceduralMemory | None = field(default=None)
    procedural_task_tag: str | None = field(default=None)
    episodic_memory: EpisodicMemory | None = field(default=None)
    response_model: type[BaseModel] | None = field(default=None)
    hooks: AgentHooks | None = field(default=None)

    async def get_tool_defs(self) -> list[ToolDef]:
        """Discover and merge tools from all attached MCP servers, Python functions, and skills."""
        defs: list[ToolDef] = []

        if self.mcps:
            results = await asyncio.gather(
                *[mcp.list_tools() for mcp in self.mcps],
                return_exceptions=True,
            )
            for r in results:
                if isinstance(r, list):
                    defs.extend(r)

        for fn in self.tools:
            defs.append(fn_to_tool_def(fn))

        for sk in self.skills:
            defs.append(sk.to_tool_def())

        return defs
