"""The public entry point for running a single agent."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

from deepcrew.engine import run_agent_turns
from deepcrew.loop import run_agent_loop
from deepcrew.types import AgentResult, StreamEvent, ToolDef

if TYPE_CHECKING:
    from deepcrew.agent import Agent
    from deepcrew.observability import ObservabilityConfig


async def run_agent(  # pylint: disable=too-many-arguments  # public API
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
    if agent.loop_config is not None:
        return await run_agent_loop(
            agent, messages, tool_defs=tool_defs, queue=queue, agent_id=agent_id
        )

    return await run_agent_turns(
        agent,
        messages,
        tool_defs=tool_defs,
        queue=queue,
        agent_id=agent_id,
        observability=observability,
        transcript=transcript,
    )
