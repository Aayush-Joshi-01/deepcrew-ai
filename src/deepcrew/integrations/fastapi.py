"""
Optional FastAPI integration: turn an Agent, Orchestrator, or WorkflowBuilder
into a streaming SSE chat endpoint in one call.

Requires the ``fastapi`` extra::

    pip install deepcrew-ai[fastapi]

Example
-------
::

    from fastapi import FastAPI
    from deepcrew import Agent, StreamPolicy
    from deepcrew.integrations.fastapi import create_stream_router

    agent = Agent(name="assistant", model="openai/gpt-4o")
    app = FastAPI()
    app.include_router(create_stream_router(agent, policy=StreamPolicy.standard()))
"""

from __future__ import annotations

import asyncio
import dataclasses
from collections.abc import AsyncGenerator
from typing import Any

try:
    from fastapi import APIRouter, HTTPException
    from fastapi.responses import StreamingResponse
    from pydantic import BaseModel
except ImportError as exc:  # pragma: no cover - exercised via import-time test
    raise ImportError(
        "fastapi is required for deepcrew.integrations.fastapi. "
        "Install it with: pip install deepcrew-ai[fastapi]"
    ) from exc

from deepcrew.agent import Agent
from deepcrew.content import ContentPart, TextPart, image, pdf
from deepcrew.exceptions import ContentError
from deepcrew.orchestrator import Orchestrator
from deepcrew.runner import run_agent
from deepcrew.stream import StreamPolicy, filter_stream, make_error_event, queue_to_stream
from deepcrew.types import EventType, StreamEvent
from deepcrew.workflow import WorkflowBuilder

_POLICY_PRESETS: dict[str, StreamPolicy] = {
    "chat": StreamPolicy.chat(),
    "standard": StreamPolicy.standard(),
    "verbose": StreamPolicy.verbose(),
}


class ChatRequest(BaseModel):
    """Request body for both the streaming and ``/complete`` endpoints."""

    query: str
    images: list[str] = []
    pdfs: list[str] = []
    policy: str | None = None


_REMOTE_SOURCES = ("http://", "https://", "data:")

_REJECTED: dict[int | str, dict[str, Any]] = {
    422: {"description": "Unusable attachment or unknown policy"}
}


def _build_attachments(req: ChatRequest) -> list[ContentPart]:
    # image() and pdf() read any other string from disk, which a client must never reach.
    if not all(source.startswith(_REMOTE_SOURCES) for source in (*req.images, *req.pdfs)):
        raise HTTPException(status_code=422, detail="Attachments must be http(s) or data: URLs")
    try:
        attachments: list[ContentPart] = [image(url) for url in req.images]
        attachments.extend(pdf(url) for url in req.pdfs)
    except ContentError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return attachments


def _resolve_policy(
    req: ChatRequest, default_policy: StreamPolicy, allow_override: bool
) -> StreamPolicy:
    if not allow_override or req.policy is None:
        return default_policy
    preset = _POLICY_PRESETS.get(req.policy)
    if preset is None:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown policy {req.policy!r}; expected one of {sorted(_POLICY_PRESETS)}",
        )
    return preset


def _public_result(result: Any) -> dict[str, Any]:
    """Serialize a result for HTTP, without run transcripts (they hold raw tool output)."""

    def _strip(value: Any) -> Any:
        if isinstance(value, dict):
            return {k: _strip(v) for k, v in value.items() if k != "messages"}
        if isinstance(value, list):
            return [_strip(v) for v in value]
        return value

    return _strip(dataclasses.asdict(result))


def _agent_user_message(query: str, attachments: list[ContentPart]) -> dict[str, Any]:
    if not attachments:
        return {"role": "user", "content": query}
    return {
        "role": "user",
        "content": [TextPart(query).to_block(), *(p.to_block() for p in attachments)],
    }


async def _run_agent_to_queue(
    agent: Agent,
    messages: list[dict[str, Any]],
    queue: asyncio.Queue[StreamEvent | None],
) -> None:
    """Run a bare Agent and terminate its queue the same way Orchestrator does."""
    try:
        result = await run_agent(agent, messages, queue=queue)
        await queue.put(StreamEvent(EventType.DONE, {"final_text": result.text}, agent.name))
    except Exception as exc:  # pylint: disable=broad-exception-caught  # becomes an event
        await queue.put(make_error_event(agent.name, str(exc)))
    finally:
        await queue.put(None)


def _reject_attachments(attachments: list[ContentPart]) -> None:
    if attachments:
        raise HTTPException(status_code=422, detail="WorkflowBuilder does not accept attachments")


def _event_stream(
    target: Agent | Orchestrator | WorkflowBuilder,
    query: str,
    attachments: list[ContentPart],
) -> Any:
    """The unfiltered events of one request."""
    if isinstance(target, Orchestrator):
        return target.stream(query, attachments=attachments or None)
    if isinstance(target, WorkflowBuilder):
        _reject_attachments(attachments)
        return target.stream(query)

    queue: asyncio.Queue[StreamEvent | None] = asyncio.Queue()
    message = _agent_user_message(query, attachments)
    task = asyncio.create_task(_run_agent_to_queue(target, [message], queue))
    return queue_to_stream(queue, task)


async def _run_to_completion(
    target: Agent | Orchestrator | WorkflowBuilder,
    query: str,
    attachments: list[ContentPart],
) -> Any:
    """The finished result of one request."""
    if isinstance(target, Orchestrator):
        return await target.run(query, attachments=attachments or None)
    if isinstance(target, WorkflowBuilder):
        _reject_attachments(attachments)
        return await target.run(query)
    return await run_agent(target, [_agent_user_message(query, attachments)])


async def _sse_body(raw_stream: Any, policy: StreamPolicy) -> AsyncGenerator[str, None]:
    async for event in filter_stream(raw_stream, policy):
        yield event.to_sse()
    yield "event: done\ndata: {}\n\n"


def create_stream_router(
    target: Agent | Orchestrator | WorkflowBuilder,
    *,
    path: str = "/chat",
    policy: StreamPolicy | None = None,
    allow_policy_override: bool = False,
) -> APIRouter:
    """
    Build a FastAPI router exposing ``target`` as an SSE streaming chat
    endpoint (``POST {path}``) plus a non-streaming ``POST {path}/complete``.

    ``target`` may be a bare :class:`~deepcrew.Agent`,
    :class:`~deepcrew.Orchestrator`, or :class:`~deepcrew.WorkflowBuilder`.
    ``WorkflowBuilder`` does not accept multimodal attachments; sending
    ``images``/``pdfs`` to a workflow endpoint returns ``422``. ``images`` and
    ``pdfs`` take ``http(s)`` or ``data:`` URLs only; anything else is ``422``.

    Parameters
    ----------
    path:
        Route path for the streaming endpoint. The non-streaming endpoint is
        ``f"{path}/complete"``.
    policy:
        Default :class:`~deepcrew.StreamPolicy` applied to the stream.
        Defaults to :meth:`StreamPolicy.chat`.
    allow_policy_override:
        If True, the request body's ``policy`` field (one of ``"chat"``,
        ``"standard"``, ``"verbose"``) overrides the default per-request.
    """
    default_policy = policy or StreamPolicy.chat()
    router = APIRouter()

    @router.post(path, responses=_REJECTED)
    async def chat(req: ChatRequest) -> StreamingResponse:
        # Validate before the response starts: once StreamingResponse begins
        # sending headers, an exception raised from inside the body iterator
        # can no longer become a clean 4xx.
        attachments = _build_attachments(req)
        effective_policy = _resolve_policy(req, default_policy, allow_policy_override)
        raw_stream = _event_stream(target, req.query, attachments)
        return StreamingResponse(
            _sse_body(raw_stream, effective_policy), media_type="text/event-stream"
        )

    @router.post(f"{path}/complete", responses=_REJECTED)
    async def complete(req: ChatRequest) -> dict[str, Any]:
        attachments = _build_attachments(req)
        return _public_result(await _run_to_completion(target, req.query, attachments))

    return router
