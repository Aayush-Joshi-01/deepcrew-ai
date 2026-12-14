"""The public entry point for running a single agent."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

from deepcrew.checkpoint import RunRecorder
from deepcrew.engine import run_agent_turns
from deepcrew.exceptions import CheckpointError
from deepcrew.loop import run_agent_loop
from deepcrew.types import AgentResult, StreamEvent, ToolDef

if TYPE_CHECKING:
    from deepcrew.agent import Agent
    from deepcrew.checkpoint import Checkpointer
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
    checkpointer: Checkpointer | None = None,
    run_id: str | None = None,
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
    checkpointer, run_id:
        If given, the run's state is saved after each model reply and each tool
        result, under ``run_id``, so :func:`resume_agent` can continue it. Not
        supported with ``loop_config``.

    Returns
    -------
    AgentResult
        The agent's final text, all tool calls made, and token counts.

    Raises
    ------
    MaxTurnsError
        If the agent does not finish within ``agent.max_turns`` turns.
    """
    recorder = None
    if checkpointer is not None:
        if agent.loop_config is not None:
            raise CheckpointError("Checkpoints are not supported with loop_config.")
        recorder = await RunRecorder.start(checkpointer, run_id)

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
        recorder=recorder,
    )


async def resume_agent(  # pylint: disable=too-many-arguments  # mirrors run_agent
    agent: Agent,
    run_id: str,
    *,
    checkpointer: Checkpointer,
    tool_defs: list[ToolDef] | None = None,
    queue: asyncio.Queue[StreamEvent | None] | None = None,
    agent_id: str | None = None,
    observability: ObservabilityConfig | None = None,
) -> AgentResult:
    """
    Continue a checkpointed run from its latest checkpoint.

    Finished tool calls keep their saved results and are not run again. One that
    was interrupted is reported to the model as such. A run that had already
    finished returns its answer without calling the model.

    Raises
    ------
    CheckpointError
        If there is no run with this id.
    """
    latest = await checkpointer.latest(run_id)
    if latest is None:
        raise CheckpointError(f"No run {run_id!r} to resume.")
    return await run_agent_turns(
        agent,
        [],
        tool_defs=tool_defs,
        queue=queue,
        agent_id=agent_id,
        observability=observability,
        recorder=RunRecorder(checkpointer, run_id, latest),
    )
