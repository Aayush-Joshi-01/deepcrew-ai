"""
Cap a run's spend and read where the money went.

Needs GEMINI_API_KEY.

    python examples/usage_limits.py
"""

from __future__ import annotations

import asyncio

from deepcrew import Agent, RunLimits, run_agent, tool


@tool
async def look_up(topic: str) -> str:
    """Look something up."""
    return f"Notes about {topic}: " + "lorem ipsum " * 200


async def main() -> None:
    agent = Agent(
        name="researcher",
        model="gemini/gemini-2.5-flash",
        system_prompt="Research the topic thoroughly with look_up, several times.",
        tools=[look_up],
        limits=RunLimits(max_cost_usd=0.01, max_turns=4),
    )
    result = await run_agent(agent, [{"role": "user", "content": "Tell me about tides."}])

    print(result.text)
    print("stopped by:", result.stopped_by)
    print("context now:", result.context_tokens, "tokens")
    for source, usage in result.usage_by_source.items():
        print(f"{source}: {usage.calls} calls, {usage.total_tokens} tokens, ${usage.cost_usd}")


if __name__ == "__main__":
    asyncio.run(main())
