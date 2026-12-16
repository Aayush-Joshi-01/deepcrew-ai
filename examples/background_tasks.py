"""
A slow tool run in the background while the agent does something else.

Needs GEMINI_API_KEY.

    python examples/background_tasks.py
"""

from __future__ import annotations

import asyncio

from deepcrew import Agent, BackgroundConfig, EventType, run_agent, tool


@tool
async def run_tests(suite: str) -> str:
    """Run a test suite. It is slow."""
    await asyncio.sleep(5)
    return f"{suite}: 120 passed, 0 failed"


async def main() -> None:
    agent = Agent(
        name="dev",
        model="gemini/gemini-2.5-flash",
        system_prompt="Run slow work with run_in_background and keep busy meanwhile.",
        tools=[run_tests],
        background=BackgroundConfig(),
    )
    queue: asyncio.Queue = asyncio.Queue()
    request = "Run the unit tests, and meanwhile write two lines of release notes."
    task = asyncio.create_task(
        run_agent(agent, [{"role": "user", "content": request}], queue=queue)
    )
    task.add_done_callback(lambda _: queue.put_nowait(None))

    while (event := await queue.get()) is not None:
        if event.event is EventType.TEXT_DELTA:
            print(event.data["chunk"], end="", flush=True)
        elif event.event in (EventType.BACKGROUND_TASK_STARTED, EventType.BACKGROUND_TASK_DONE):
            print(f"\n[{event.event.value}: {event.data['task_id']}]")
    await task


if __name__ == "__main__":
    asyncio.run(main())
