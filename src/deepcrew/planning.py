"""A to-do list the model keeps while it works, shown to the user as it changes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from deepcrew.llm_call import ask_once, parse_json_object
from deepcrew.logging_config import get_logger
from deepcrew.tool_context import get_tool_context
from deepcrew.types import EventType, ToolDef

log = get_logger("planning")

STATUSES = ("pending", "in_progress", "completed")
_MARKS = {"pending": " ", "in_progress": "~", "completed": "x"}
_MAX_STEPS = 20

_PLANNER = (
    "Break the request into the few concrete steps needed to complete it. Do not carry "
    'them out. Reply ONLY with JSON: {"steps": ["..."]}. Use an empty list if the '
    "request is a single simple step."
)


@dataclass
class PlanningConfig:
    """
    ``Agent(planning=PlanningConfig())`` gives the model an ``update_plan`` tool.

    ``upfront=True`` also drafts the plan with one extra model call before the
    run starts (``model`` defaults to the agent's).
    """

    upfront: bool = False
    model: str | None = None


def normalise_steps(steps: list[Any]) -> list[dict[str, str]]:
    """Accept strings or ``{content, status}`` objects; drop empty entries."""
    plan = []
    for step in steps[:_MAX_STEPS]:
        item = step if isinstance(step, dict) else {"content": step}
        content = str(item.get("content") or "").strip()
        status = item.get("status")
        if content:
            status = status if status in STATUSES else "pending"
            plan.append({"content": content, "status": status})
    return plan


def render_plan(plan: list[dict[str, str]]) -> str:
    """The plan as a checklist."""
    return "\n".join(f"[{_MARKS[s['status']]}] {s['content']}" for s in plan)


async def draft_plan(config: PlanningConfig, request: str, model: str) -> list[dict[str, str]]:
    """The upfront plan, or nothing if the model call fails."""
    try:
        raw = await ask_once(
            config.model or model,
            request,
            system=_PLANNER,
            source="planner",
            response_format={"type": "json_object"},
        )
    except Exception:  # pylint: disable=broad-exception-caught  # planning is optional
        log.warning("upfront planning failed", exc_info=True)
        return []
    steps = (parse_json_object(raw) or {}).get("steps")
    return normalise_steps(steps) if isinstance(steps, list) else []


def plan_tool_def() -> ToolDef:
    """The ``update_plan`` tool."""

    async def update_plan(steps: list[Any]) -> str:
        plan = normalise_steps(steps)
        context = get_tool_context()
        if context:
            context.emit({"steps": plan}, EventType.PLAN_UPDATED)
        log.debug("plan updated", event=EventType.PLAN_UPDATED.value, n_steps=len(plan))
        return render_plan(plan) or "The plan is empty."

    step = {
        "type": "object",
        "properties": {
            "content": {"type": "string", "description": "What this step does"},
            "status": {"type": "string", "enum": list(STATUSES)},
        },
        "required": ["content", "status"],
    }
    return ToolDef(
        name="update_plan",
        description=(
            "Record your plan for a task with several steps, and call it again whenever a "
            "step starts or finishes. Always send the whole list."
        ),
        parameters={
            "type": "object",
            "properties": {"steps": {"type": "array", "items": step}},
            "required": ["steps"],
        },
        _callable=update_plan,
    )
