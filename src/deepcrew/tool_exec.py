"""Running the tool calls a model asked for."""

from __future__ import annotations

import asyncio
import inspect
import json
import time
from collections.abc import Awaitable
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any

from deepcrew.exceptions import ToolError
from deepcrew.logging_config import elapsed_ms, get_logger
from deepcrew.tool_context import ToolContext, reset_tool_context, set_tool_context
from deepcrew.types import EventType, StreamEvent, ToolDef

if TYPE_CHECKING:
    from deepcrew.background import RunBackground
    from deepcrew.hooks import AgentHooks

log = get_logger("runner")

_DENIED = "Tool call denied by user."
_REPEATED = (
    "Tool call refused: this exact call has already been made too many times. "
    "Use the earlier results or try a different approach."
)


@dataclass
class ToolEnv:
    """What every tool call in one agent run shares."""

    tool_map: dict[str, ToolDef]
    agent_id: str
    hooks: AgentHooks | None = None
    queue: asyncio.Queue[StreamEvent | None] | None = None
    background: RunBackground | None = None


class _ToolDenied(Exception):
    """An ``AgentHooks.approve_tool`` hook denied this call."""


def tool_def_to_litellm(td: ToolDef) -> dict[str, Any]:
    """The function-calling schema sent to the model."""
    return {
        "type": "function",
        "function": {
            "name": td.name,
            "description": td.description,
            "parameters": td.parameters,
        },
    }


async def execute_tool(
    tc: dict[str, Any], tool_map: dict[str, ToolDef], *, threaded: bool = False
) -> str:
    """Call the function or MCP client behind a tool and return its result as text."""
    td = tool_map.get(tc["name"])
    if td is None:
        raise ToolError(f"Unknown tool: {tc['name']!r}")

    if td.function is not None:
        if threaded and not inspect.iscoroutinefunction(td.function):
            result = await asyncio.to_thread(td.function, **tc["args"])
        else:
            result = td.function(**tc["args"])
        if asyncio.iscoroutine(result):
            result = await result
    elif td.mcp_client is not None:
        result = await td.mcp_client.call_tool(tc["name"], tc["args"])
    else:
        raise ToolError(f"Tool {tc['name']!r} has neither a callable nor an MCP client")

    return result if isinstance(result, str) else json.dumps(result, default=str)


async def best_effort(awaitable: Awaitable[Any], hook: str, **fields: Any) -> None:
    """Await an observer hook; a broken hook is logged and never breaks the run."""
    try:
        await awaitable
    except Exception:  # pylint: disable=broad-exception-caught  # user code
        log.warning(f"hook {hook} raised", exc_info=True, **fields)


async def _approved(tc: dict[str, Any], hooks: AgentHooks) -> bool:
    """Fails closed: a hook that raises denies the call."""
    if hooks.approve_tool is None:
        return True
    try:
        return bool(await hooks.approve_tool(tc["name"], tc["args"]))
    except Exception:  # pylint: disable=broad-exception-caught  # user code
        log.warning("approve_tool hook raised; denying call", tool=tc["name"], exc_info=True)
        return False


async def _run_with_hooks(tc: dict[str, Any], env: ToolEnv) -> str:
    hooks = env.hooks
    if hooks and not await _approved(tc, hooks):
        raise _ToolDenied()
    if hooks and hooks.on_tool_start is not None:
        start = hooks.on_tool_start(tc["name"], tc["args"])
        await best_effort(start, "on_tool_start", tool=tc["name"])
    background = env.background
    if background and background.handles(tc["name"]):
        return await background.call(tc, partial(_execute, env=env, threaded=True))
    return await _execute(tc, env=env)


async def _execute(tc: dict[str, Any], *, env: ToolEnv, threaded: bool = False) -> str:
    """Run the tool, then its ``on_tool_end`` hook, wherever the call is running."""
    result = await execute_tool(tc, env.tool_map, threaded=threaded)
    if env.hooks and env.hooks.on_tool_end is not None:
        end = env.hooks.on_tool_end(tc["name"], result)
        await best_effort(end, "on_tool_end", tool=tc["name"])
    return result


async def dispatch_tool(tc: dict[str, Any], env: ToolEnv, *, repeated: bool) -> tuple[str, bool]:
    """
    Run one tool call and report its outcome as soon as it finishes.

    Returns ``(content_for_the_model, succeeded)``. Tool failures become
    content; cancellation propagates.
    """
    started = time.perf_counter()
    denied_reason: dict[str, str] | None = None
    ok = False
    token = set_tool_context(ToolContext(env.agent_id, tc["id"], tc["name"], env.queue))
    try:
        if repeated:
            denied_reason = {"reason": "repeated_call"}
            content = _REPEATED
            log.warning("repeated tool call refused", agent_id=env.agent_id, tool=tc["name"])
        else:
            content = await _run_with_hooks(tc, env)
            ok = True
    except _ToolDenied:
        denied_reason = {}
        content = _DENIED
    except Exception as exc:  # pylint: disable=broad-exception-caught  # any tool may fail
        content = f"Error executing tool '{tc['name']}': {exc}"
        log.warning(
            "tool raised",
            agent_id=env.agent_id,
            tool=tc["name"],
            error_type=type(exc).__name__,
            error=str(exc),
        )
    finally:
        reset_tool_context(token)

    if env.queue:
        data: dict[str, Any] = {"tool": tc["name"], "tool_call_id": tc["id"]}
        if denied_reason is None:
            data.update(result=content, is_error=not ok, duration_ms=elapsed_ms(started))
            await env.queue.put(StreamEvent(EventType.TOOL_RESULT, data, env.agent_id))
        else:
            data.update(denied_reason)
            await env.queue.put(StreamEvent(EventType.TOOL_DENIED, data, env.agent_id))
    return content, ok
