"""
Chat management over any :class:`~deepcrew.Agent`::

    chat = ChatSession(Agent(name="assistant", model="..."), SQLiteChatStore("chat.db"))
    conversation = await chat.create()
    async for event in chat.stream(conversation.id, "Hello"):
        ...

One turn at a time runs per conversation (within this process). Closing the
stream cancels the run; whatever was completed is kept and marked interrupted.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import time
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from typing import Any

from deepcrew.agent import Agent
from deepcrew.background import BackgroundTasks, is_task_notification
from deepcrew.chat.models import ChatMessage, Conversation
from deepcrew.chat.store import ChatStore, InMemoryChatStore
from deepcrew.content import ContentPart, TextPart, extract_text
from deepcrew.context import CompactionResult, ContextManager
from deepcrew.context.strategies import summary_message
from deepcrew.exceptions import ChatError, ConversationNotFoundError
from deepcrew.logging_config import get_logger
from deepcrew.runner import run_agent
from deepcrew.stream import StreamPolicy, make_error_event, queue_to_stream
from deepcrew.types import AgentResult, EventType, StreamEvent
from deepcrew.usage import UsageLedger, usage_scope

log = get_logger("chat")

_TITLE_CHARS = 60
Queue = asyncio.Queue[StreamEvent | None]


@dataclass
class _Turn:
    """What one request to the model has produced so far."""

    transcript: list[dict[str, Any]] = field(default_factory=list)
    partial: list[str] = field(default_factory=list)


class _TextTap(asyncio.Queue[StreamEvent | None]):
    """Forwards events to the caller's queue, keeping the unfinished answer text."""

    def __init__(self, target: Queue, turn: _Turn) -> None:
        super().__init__()
        self._target = target
        self._turn = turn

    def put_nowait(self, item: StreamEvent | None) -> None:
        """Keep any text in ``event``, then forward it."""
        if item is not None:
            if item.event is EventType.TEXT_DELTA:
                self._turn.partial.append(item.data["chunk"])
            elif item.event in (EventType.TOOL_CALL, EventType.GUARDRAIL_FAILED):
                self._turn.partial.clear()
        self._target.put_nowait(item)

    async def put(self, item: StreamEvent | None) -> None:
        """Keep any text in ``event``, then forward it."""
        self.put_nowait(item)


class ChatSession:
    """Create, continue, branch, compact and export conversations."""

    def __init__(
        self,
        agent: Agent,
        store: ChatStore | None = None,
        *,
        context: ContextManager | None = None,
    ) -> None:
        self.agent = agent
        self.store = store or InMemoryChatStore()
        self.context = context or agent.context
        self._locks: dict[str, asyncio.Lock] = {}
        self._tasks: dict[str, BackgroundTasks] = {}

    # --- conversations ----------------------------------------------------

    async def create(
        self,
        *,
        title: str | None = None,
        model: str | None = None,
        system_prompt: str | None = None,
    ) -> Conversation:
        """Start and store an empty conversation."""
        conversation = Conversation(title=title, model=model, system_prompt=system_prompt)
        await self.store.save_conversation(conversation)
        return conversation

    async def get(self, conversation_id: str) -> Conversation:
        """The conversation, or ConversationNotFoundError."""
        conversation = await self.store.get_conversation(conversation_id)
        if conversation is None:
            raise ConversationNotFoundError(f"No conversation {conversation_id!r}")
        return conversation

    async def list_conversations(
        self, query: str | None = None, limit: int = 50, offset: int = 0
    ) -> list[Conversation]:
        """Conversations, most recently updated first."""
        return await self.store.list_conversations(query, limit, offset)

    async def rename(self, conversation_id: str, title: str) -> Conversation:
        """Change a conversation's title."""
        conversation = await self.get(conversation_id)
        conversation.title = title
        await self._touch(conversation)
        return conversation

    async def set_model(self, conversation_id: str, model: str | None) -> Conversation:
        """Switch models mid-conversation; None returns to the agent's model."""
        conversation = await self.get(conversation_id)
        conversation.model = model
        await self._touch(conversation)
        return conversation

    async def delete(self, conversation_id: str) -> None:
        """Remove a conversation, its messages and any sandbox kept for it."""
        await self.store.delete_conversation(conversation_id)
        code = self.agent.code_execution
        if code and code.manager:
            await code.manager.close(conversation_id)
        self._locks.pop(conversation_id, None)
        tasks = self._tasks.pop(conversation_id, None)
        if tasks:
            await tasks.close()

    # --- background tasks -------------------------------------------------

    def tasks(self, conversation_id: str) -> BackgroundTasks:
        """The conversation's background tasks, kept between turns."""
        if conversation_id not in self._tasks:
            self._tasks[conversation_id] = BackgroundTasks()
        return self._tasks[conversation_id]

    async def stream_notifications(
        self,
        conversation_id: str,
        *,
        timeout: float | None = None,  # noqa: ASYNC109 - how long to wait for a task
        policy: StreamPolicy | None = None,
    ) -> AsyncGenerator[StreamEvent, None]:
        """
        Wait for a background task to finish, then stream the reply to its report.

        Yields nothing if no task is running or the time runs out.
        """
        tasks = self.tasks(conversation_id)
        if await tasks.wait(timeout=timeout) is None:
            return
        async for event in self._stream(conversation_id, None, None, policy, only_if=tasks):
            yield event

    async def aclose(self) -> None:
        """Stop every conversation's background tasks."""
        for tasks in self._tasks.values():
            await tasks.close()
        self._tasks.clear()

    # --- messages and branches --------------------------------------------

    async def history(self, conversation_id: str) -> list[ChatMessage]:
        """The messages of the current branch, oldest first."""
        conversation = await self.get(conversation_id)
        return _path(await self.store.get_messages(conversation_id), conversation.head_id)

    async def siblings(self, conversation_id: str, message_id: str) -> list[ChatMessage]:
        """Alternative versions of a message, itself included."""
        messages = await self.store.get_messages(conversation_id)
        target = _find(messages, message_id)
        return [m for m in messages if m.parent_id == target.parent_id and m.kind == "message"]

    async def switch_branch(self, conversation_id: str, message_id: str) -> Conversation:
        """Show the branch through ``message_id``, following its newest replies."""
        async with self._lock(conversation_id):
            conversation = await self.get(conversation_id)
            messages = await self.store.get_messages(conversation_id)
            conversation.head_id = _newest_leaf(messages, _find(messages, message_id).id)
            await self._touch(conversation)
            return conversation

    async def fork(self, conversation_id: str, message_id: str) -> Conversation:
        """Copy the history up to ``message_id`` into a new conversation."""
        source = await self.get(conversation_id)
        messages = await self.store.get_messages(conversation_id)
        fork = await self.create(
            title=source.title, model=source.model, system_prompt=source.system_prompt
        )
        for original in _path(messages, _find(messages, message_id).id):
            copied = ChatMessage(
                conversation_id=fork.id,
                message=original.message,
                parent_id=fork.head_id,
                metadata=original.metadata,
            )
            await self.store.add_message(copied)
            fork.head_id = copied.id
        await self._touch(fork)
        return fork

    async def export(self, conversation_id: str, fmt: str = "markdown") -> str:
        """The current branch as ``"markdown"`` or ``"json"``."""
        conversation = await self.get(conversation_id)
        history = await self.history(conversation_id)
        if fmt == "json":
            data = {
                "conversation": dataclasses.asdict(conversation),
                "messages": [dataclasses.asdict(m) for m in history],
            }
            return json.dumps(data, indent=2)
        if fmt != "markdown":
            raise ChatError(f"Unknown export format {fmt!r}; use 'markdown' or 'json'")
        parts = [f"# {conversation.title or 'Conversation'}"]
        for stored in history:
            text = extract_text(stored.message.get("content"))
            if (
                stored.role in ("user", "assistant")
                and text
                and not is_task_notification(stored.message)
            ):
                parts.append(f"## {stored.role.title()}\n\n{text}")
        return "\n\n".join(parts) + "\n"

    # --- turns ------------------------------------------------------------

    async def stream(
        self,
        conversation_id: str,
        content: str,
        *,
        attachments: list[ContentPart] | None = None,
        policy: StreamPolicy | None = None,
    ) -> AsyncGenerator[StreamEvent, None]:
        """Send a user message and stream the reply."""
        message = _user_message(content, attachments)
        async for event in self._stream(conversation_id, message, None, policy):
            yield event

    async def edit(
        self,
        conversation_id: str,
        message_id: str,
        content: str,
        *,
        policy: StreamPolicy | None = None,
    ) -> AsyncGenerator[StreamEvent, None]:
        """Rewrite an earlier user message on a new branch and stream the reply."""
        target = _find(await self.store.get_messages(conversation_id), message_id)
        if target.role != "user":
            raise ChatError("Only user messages can be edited")
        message = _user_message(content, None)
        async for event in self._stream(conversation_id, message, target.parent_id or "", policy):
            yield event

    async def regenerate(
        self, conversation_id: str, *, policy: StreamPolicy | None = None
    ) -> AsyncGenerator[StreamEvent, None]:
        """Answer the last user message again, keeping the old answer as a branch."""
        history = await self.history(conversation_id)
        last_user = next(
            (
                m
                for m in reversed(history)
                if m.role == "user" and not is_task_notification(m.message)
            ),
            None,
        )
        if last_user is None:
            raise ChatError("There is no user message to answer")
        async for event in self._stream(conversation_id, None, last_user.id, policy):
            yield event

    async def send(
        self,
        conversation_id: str,
        content: str,
        *,
        attachments: list[ContentPart] | None = None,
    ) -> AgentResult:
        """Send a user message and wait for the whole reply."""
        async with self._lock(conversation_id):
            conversation = await self.get(conversation_id)
            await self._append(conversation, _user_message(content, attachments))
            return await self._answer(conversation, None)

    async def compact(self, conversation_id: str) -> CompactionResult:
        """Summarise older messages now. Nothing is deleted from the store."""
        async with self._lock(conversation_id):
            conversation = await self.get(conversation_id)
            manager = self.context or ContextManager()
            history, ids = await self._model_history(conversation)
            result = await manager.compact(history, conversation.model or self.agent.model)
            await self._save_summary(conversation, result, ids)
            return result

    # --- internals --------------------------------------------------------

    async def _stream(
        self,
        conversation_id: str,
        message: dict[str, Any] | None,
        branch_from: str | None,
        policy: StreamPolicy | None,
        *,
        only_if: BackgroundTasks | None = None,
    ) -> AsyncGenerator[StreamEvent, None]:
        queue: Queue = asyncio.Queue()
        task = asyncio.create_task(
            self._run_to_queue(conversation_id, message, branch_from, queue, only_if=only_if)
        )
        events = queue_to_stream(queue, task)
        try:
            async for event in events:
                if policy is None or policy.allows(event.event):
                    yield event
        finally:
            await events.aclose()

    async def _run_to_queue(
        self,
        conversation_id: str,
        message: dict[str, Any] | None,
        branch_from: str | None,
        queue: Queue,
        *,
        only_if: BackgroundTasks | None = None,
    ) -> None:
        try:
            async with self._lock(conversation_id):
                # A turn that ran in the meantime may have delivered the report already.
                if only_if and not only_if.has_finished():
                    return
                conversation = await self.get(conversation_id)
                if branch_from is not None:
                    conversation.head_id = branch_from or None
                if message is not None:
                    await self._append(conversation, message)
                result = await self._answer(conversation, queue)
                data = {
                    "final_text": result.text,
                    "conversation_id": conversation.id,
                    "message_id": conversation.head_id,
                    "title": conversation.title,
                    "follow_ups": result.follow_ups,
                }
                await queue.put(StreamEvent(EventType.DONE, data, result.agent_id))
        except Exception as exc:  # pylint: disable=broad-exception-caught  # reported to the caller
            log.exception("chat turn failed", event="error", conversation_id=conversation_id)
            await queue.put(make_error_event(self.agent.name, str(exc)))
        finally:
            await queue.put(None)

    async def _answer(self, conversation: Conversation, queue: Queue | None) -> AgentResult:
        agent = self._agent_for(conversation)
        # One ledger for the whole turn, so the compaction before the run counts too.
        with usage_scope() as ledger:
            ledger.limits = agent.limits
            result = await self._answer_with(agent, conversation, queue, ledger)
        result.usage_by_source = ledger.snapshot()
        return result

    async def _answer_with(
        self, agent: Agent, conversation: Conversation, queue: Queue | None, ledger: UsageLedger
    ) -> AgentResult:
        history, ids = await self._model_history(conversation)
        if self.context is not None:
            prepared = await self.context.prepare(
                history, agent.model, queue=queue, agent_id=agent.name
            )
            await self._save_summary(conversation, prepared, ids)
            history = prepared.messages

        turn = _Turn()
        tap = _TextTap(queue, turn) if queue is not None else None
        try:
            result = await run_agent(agent, history, queue=tap, transcript=turn.transcript)
        except BaseException:
            await self._keep_partial(conversation, turn)
            raise

        metadata = {
            "model": result.model,
            "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens,
            "context_tokens": result.context_tokens,
            "cost_usd": result.cost_usd,
            "total_cost_usd": ledger.total.cost_usd,
            "stopped_by": result.stopped_by,
            "follow_ups": result.follow_ups,
        }
        for index, produced in enumerate(result.messages, start=1):
            last = index == len(result.messages)
            await self._append(conversation, produced, metadata if last else None)
        return result

    def _agent_for(self, conversation: Conversation) -> Agent:
        # Each conversation gets its own artifacts.
        artifacts = self.agent.artifacts
        code = self.agent.code_execution
        if code:
            code = dataclasses.replace(code, session_key=conversation.id)
        background = self.agent.background
        if background:
            background = dataclasses.replace(background, manager=self.tasks(conversation.id))
        return dataclasses.replace(
            self.agent,
            background=background,
            artifacts=artifacts.scoped(conversation.id) if artifacts else None,
            code_execution=code,
            model=conversation.model or self.agent.model,
            system_prompt=conversation.system_prompt or self.agent.system_prompt,
            context=self.context,
        )

    async def _keep_partial(self, conversation: Conversation, turn: _Turn) -> None:
        messages = list(turn.transcript)
        text = "".join(turn.partial)
        if text and not any(m.get("content") == text for m in messages):
            messages.append({"role": "assistant", "content": text})
        for message in messages:
            await self._append(conversation, message, {"interrupted": True})

    async def _append(
        self,
        conversation: Conversation,
        message: dict[str, Any],
        metadata: dict[str, Any] | None = None,
    ) -> None:
        stored = ChatMessage(
            conversation_id=conversation.id,
            message=message,
            parent_id=conversation.head_id,
            metadata={**(metadata or {}), **_origin(message)},
        )
        await self.store.add_message(stored)
        conversation.head_id = stored.id
        if conversation.title is None and stored.role == "user":
            text = " ".join(extract_text(message.get("content")).split())
            conversation.title = text[:_TITLE_CHARS] or None
        await self._touch(conversation)

    async def _model_history(
        self, conversation: Conversation
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """
        What the model is sent for the current branch, with the id each entry
        stands for. The deepest summary on the branch replaces what it covers.
        """
        messages = await self.store.get_messages(conversation.id)
        path = _path(messages, conversation.head_id)
        position = {m.id: i for i, m in enumerate(path)}
        covering = [m for m in messages if m.kind == "summary" and m.parent_id in position]
        if not covering:
            return [m.message for m in path], [m.id for m in path]
        summary = max(covering, key=lambda m: (position[m.parent_id or ""], m.created_at))
        upto = position[summary.parent_id or ""]
        rest = path[upto + 1 :]
        history = [summary.message, *(m.message for m in rest)]
        return history, [path[upto].id, *(m.id for m in rest)]

    async def _save_summary(
        self, conversation: Conversation, result: CompactionResult, ids: list[str]
    ) -> None:
        if result.summary is None or not 0 < result.summarized_count <= len(ids):
            return
        await self.store.add_message(
            ChatMessage(
                conversation_id=conversation.id,
                message=summary_message(result.summary),
                parent_id=ids[result.summarized_count - 1],
                kind="summary",
                metadata={"tokens_before": result.tokens_before},
            )
        )

    async def _touch(self, conversation: Conversation) -> None:
        conversation.updated_at = time.time()
        await self.store.save_conversation(conversation)

    def _lock(self, conversation_id: str) -> asyncio.Lock:
        return self._locks.setdefault(conversation_id, asyncio.Lock())


def _user_message(content: str, attachments: list[ContentPart] | None) -> dict[str, Any]:
    if not attachments:
        return {"role": "user", "content": content}
    blocks = [TextPart(content).to_block(), *(a.to_block() for a in attachments)]
    return {"role": "user", "content": blocks}


def _find(messages: list[ChatMessage], message_id: str) -> ChatMessage:
    for message in messages:
        if message.id == message_id and message.kind == "message":
            return message
    raise ChatError(f"No message {message_id!r} in this conversation")


def _origin(message: dict[str, Any]) -> dict[str, Any]:
    """Marks messages the library wrote itself, so a UI can show them differently."""
    return {"background": True} if is_task_notification(message) else {}


def _path(messages: list[ChatMessage], head_id: str | None) -> list[ChatMessage]:
    by_id = {m.id: m for m in messages}
    path: list[ChatMessage] = []
    while head_id in by_id:
        message = by_id[head_id]
        path.append(message)
        head_id = message.parent_id
    return path[::-1]


def _newest_leaf(messages: list[ChatMessage], message_id: str) -> str:
    """Follow the most recently added replies from ``message_id`` down."""
    latest_child = {m.parent_id: m.id for m in messages if m.kind == "message"}
    while message_id in latest_child:
        message_id = latest_child[message_id]
    return message_id
