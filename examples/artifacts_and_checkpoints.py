"""
Write a document as a versioned artifact, with a run that can be resumed.

Run it, interrupt it with Ctrl+C if you like, and run it again: it continues
from the last checkpoint and does not repeat finished tool calls. Delete the
``.deepcrew`` folder to start over.

Needs ``GEMINI_API_KEY``.
"""

from __future__ import annotations

import asyncio

from deepcrew import (
    Agent,
    EventType,
    FileArtifactStore,
    SQLiteCheckpointer,
    StreamEvent,
    resume_agent,
    run_agent,
)

RUN_ID = "haiku-job"


async def show(queue: asyncio.Queue[StreamEvent | None]) -> None:
    """Print artifacts and checkpoints as they happen."""
    while (event := await queue.get()) is not None:
        if event.event in (EventType.ARTIFACT_CREATED, EventType.ARTIFACT_UPDATED):
            print(f"\n[{event.data['artifact_id']} v{event.data['version']}]")
            print(event.data["content"])
        elif event.event == EventType.CHECKPOINT_SAVED:
            print(f"(checkpoint {event.data['step']}: {event.data['status']})")


async def main() -> None:
    store = FileArtifactStore(".deepcrew/artifacts")
    checkpointer = SQLiteCheckpointer(".deepcrew/runs.db")
    agent = Agent(name="writer", model="gemini/gemini-2.5-flash", artifacts=store)
    queue: asyncio.Queue[StreamEvent | None] = asyncio.Queue()
    printer = asyncio.create_task(show(queue))

    if await checkpointer.latest(RUN_ID):
        result = await resume_agent(agent, RUN_ID, checkpointer=checkpointer, queue=queue)
    else:
        task = "Save a haiku about checkpoints as poem.txt, then change its last line."
        result = await run_agent(
            agent,
            [{"role": "user", "content": task}],
            checkpointer=checkpointer,
            run_id=RUN_ID,
            queue=queue,
        )

    await queue.put(None)
    await printer
    print(f"\n{result.text}")


if __name__ == "__main__":
    asyncio.run(main())
