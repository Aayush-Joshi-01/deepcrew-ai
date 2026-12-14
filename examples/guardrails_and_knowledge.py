"""
An agent that answers from your documents, plans its work and checks its answer.

Needs ``GEMINI_API_KEY``. Uses keyword search, so no embedding calls are made.
"""

from __future__ import annotations

import asyncio

from deepcrew import (
    Agent,
    FunctionGuardrail,
    Guardrails,
    Knowledge,
    PlanningConfig,
    run_agent,
)

HANDBOOK = """
Leave: every employee gets 24 days of paid leave a year. Unused days do not carry over.

Expenses: submit receipts within 30 days. Claims above 500 need a manager's approval.
"""


def cites_a_source(answer: str) -> bool | str:
    """Send back answers that do not say where they come from."""
    return True if "#" in answer else "Cite the passage you used, like [handbook#0]."


async def main() -> None:
    knowledge = Knowledge()
    await knowledge.add_text(HANDBOOK, "handbook")
    agent = Agent(
        name="helpdesk",
        model="gemini/gemini-2.5-flash",
        system_prompt="Answer staff questions from the handbook only.",
        knowledge=knowledge,
        planning=PlanningConfig(),
        guardrails=Guardrails(output=[FunctionGuardrail(cites_a_source)]),
    )
    question = "How long do I have to claim an expense?"
    result = await run_agent(agent, [{"role": "user", "content": question}])
    print(result.text)


if __name__ == "__main__":
    asyncio.run(main())
