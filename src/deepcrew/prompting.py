"""Building the message list an agent starts a run with."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from deepcrew.content import extract_text
from deepcrew.followups import instruction as follow_up_instruction
from deepcrew.logging_config import get_logger
from deepcrew.types import EventType, StreamEvent

if TYPE_CHECKING:
    from deepcrew.agent import Agent

log = get_logger("runner")


@dataclass
class Prompt:
    """The opening history plus what was learned while building it."""

    history: list[dict[str, Any]]
    follow_ups: int = 0
    episodes_recalled: int = 0
    query: str = ""


def _system(content: str) -> dict[str, Any]:
    return {"role": "system", "content": content}


class _Builder:
    """Collects system messages from the agent's instructions and memories."""

    def __init__(
        self, agent: Agent, agent_id: str, queue: asyncio.Queue[StreamEvent | None] | None
    ) -> None:
        self.agent = agent
        self.agent_id = agent_id
        self.queue = queue
        suggest = agent.follow_up_questions if agent.response_model is None else 0
        self.prompt = Prompt(history=[], follow_ups=max(suggest, 0))

    def instructions(self) -> None:
        """The system prompt, output schema and follow-up request."""
        history = self.prompt.history
        if self.agent.system_prompt:
            history.append(_system(self.agent.system_prompt))
        if self.agent.response_model is not None:
            schema = json.dumps(self.agent.response_model.model_json_schema())
            history.append(_system(f"Respond ONLY with JSON matching this schema: {schema}"))
        if self.prompt.follow_ups:
            history.append(_system(follow_up_instruction(self.prompt.follow_ups)))

    async def memories(self) -> None:
        """Stored facts that match the recent messages."""
        if not self.agent.memory:
            return
        found = await self.agent.memory.search(self.prompt.query)
        if found:
            await self._emit(EventType.MEMORY_RETRIEVE, {"count": len(found)})
            block = "\n".join(f"[Memory] {k}: {v}" for k, v in found)
            self.prompt.history.append(_system(f"Relevant memories:\n{block}"))

    async def episodes(self) -> None:
        """Relevant past runs, injected before this one."""
        memory = self.agent.episodic_memory
        if not memory:
            return
        episodes = await memory.recall(self.prompt.query)
        self.prompt.episodes_recalled = len(episodes)
        if not episodes:
            return
        self.prompt.history.append(_system(memory.render(episodes)))
        await self._emit(EventType.EPISODE_RECALLED, {"count": len(episodes)})
        log.debug(
            "episodes recalled",
            event="episode_recalled",
            agent_id=self.agent_id,
            count=len(episodes),
        )

    async def playbook(self) -> None:
        """Read-only here; curating new strategies only happens in the loop."""
        memory = self.agent.procedural_memory
        if not memory:
            return
        tag = self.agent.procedural_task_tag or self.agent_id
        entries = await memory.load(tag)
        block = memory.render(entries)
        if block:
            self.prompt.history.append(_system(block))
            log.debug(
                "playbook injected",
                event="playbook_injected",
                agent_id=self.agent_id,
                task_tag=tag,
                entry_count=len(entries),
            )

    async def _emit(self, event: EventType, data: dict[str, Any]) -> None:
        if self.queue:
            await self.queue.put(StreamEvent(event, data, self.agent_id))


async def build_prompt(
    agent: Agent,
    messages: list[dict[str, Any]],
    agent_id: str,
    queue: asyncio.Queue[StreamEvent | None] | None,
) -> Prompt:
    """System messages (instructions, memories, playbook) followed by ``messages``."""
    builder = _Builder(agent, agent_id, queue)
    builder.instructions()
    if agent.memory or agent.episodic_memory:
        builder.prompt.query = " ".join(extract_text(m.get("content")) for m in messages[-3:])
    await builder.memories()
    await builder.episodes()
    await builder.playbook()
    builder.prompt.history.extend(messages)
    return builder.prompt
