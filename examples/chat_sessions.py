"""
Two ways to run a multi-turn chat.

1. Let ``ChatSession`` manage conversations in a ``ChatStore`` (SQLite here; MongoDB,
   Postgres or your own ``ChatStore`` subclass work the same way).
2. Keep the history yourself, in any database, and call ``run_agent``.

    GEMINI_API_KEY=... python examples/chat_sessions.py
"""

from __future__ import annotations

import asyncio
import os

from deepcrew import (
    Agent,
    ChatSession,
    ContextManager,
    EventType,
    SQLiteChatStore,
    run_agent,
)

MODEL = os.environ.get("DEEPCREW_MODEL", "gemini/gemini-2.5-flash")


async def managed() -> None:
    agent = Agent(name="assistant", model=MODEL, context=ContextManager())
    chat = ChatSession(agent, SQLiteChatStore("chat.db"))
    conversation = await chat.create()

    async for event in chat.stream(conversation.id, "Name three pelican species."):
        if event.event is EventType.TEXT_DELTA:
            print(event.data["chunk"], end="", flush=True)
    print()


async def self_managed() -> None:
    agent = Agent(name="assistant", model=MODEL)
    history = [{"role": "user", "content": "Name three pelican species."}]  # load from your DB

    result = await run_agent(agent, history)
    history += result.messages  # save these back to your DB
    print(result.text)

    # Compaction works without a ChatSession too.
    compacted = await ContextManager().compact(history, MODEL)
    print(f"{compacted.tokens_before} -> {compacted.tokens_after} tokens")


if __name__ == "__main__":
    asyncio.run(managed())
    asyncio.run(self_managed())
