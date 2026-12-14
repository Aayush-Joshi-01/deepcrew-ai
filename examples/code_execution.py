"""
An agent that writes and runs code in a Docker sandbox, asking before each run.

Needs a running Docker daemon and ``GEMINI_API_KEY``.
"""

from __future__ import annotations

import asyncio
from typing import Any

from deepcrew import Agent, AgentHooks, CodeExecutionConfig, EventType, StreamEvent, run_agent


async def approve(tool: str, args: dict[str, Any]) -> bool:
    """Show what is about to run and ask first."""
    print(f"\n{tool}: {args}")
    answer = await asyncio.to_thread(input, "Run it? [y/N] ")
    return answer.strip().lower() == "y"


async def show(queue: asyncio.Queue[StreamEvent | None]) -> None:
    """Print sandbox output as it arrives."""
    while (event := await queue.get()) is not None:
        if event.event == EventType.SANDBOX_OUTPUT:
            print(event.data["chunk"], end="")


async def main() -> None:
    agent = Agent(
        name="coder",
        model="gemini/gemini-2.5-flash",
        system_prompt="Solve problems by writing and running Python.",
        code_execution=CodeExecutionConfig(),  # Docker, no network, one per run
        hooks=AgentHooks(approve_tool=approve),
    )
    queue: asyncio.Queue[StreamEvent | None] = asyncio.Queue()
    printer = asyncio.create_task(show(queue))
    task = "What is the 100th prime number? Compute it."
    result = await run_agent(agent, [{"role": "user", "content": task}], queue=queue)
    await queue.put(None)
    await printer
    print(f"\n{result.text}")


if __name__ == "__main__":
    asyncio.run(main())
