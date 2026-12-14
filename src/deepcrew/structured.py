"""Validating a final answer against ``Agent.response_model``."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import litellm
from pydantic import ValidationError

from deepcrew.exceptions import OutputParseError

if TYPE_CHECKING:
    from deepcrew.agent import Agent


def _strip_json_fences(text: str) -> str:
    """Strip a leading/trailing ```json ... ``` (or plain ```) code fence, if present."""
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.split("\n", 1)[1] if "\n" in stripped else stripped[3:]
        stripped = stripped.removesuffix("```")
    return stripped.strip()


async def parse_structured_output(agent: Agent, text: str, history: list[dict[str, Any]]) -> Any:
    """
    Parse ``text`` against ``agent.response_model``, with one repair attempt.

    On the first parse failure, re-prompts the model once with the error
    message and asks for corrected JSON. If that also fails, raises
    ``OutputParseError`` carrying the last raw response text.
    """
    model_cls = agent.response_model
    if model_cls is None:
        raise OutputParseError("Agent has no response_model", raw_text=text)
    try:
        return model_cls.model_validate_json(_strip_json_fences(text))
    except (ValidationError, json.JSONDecodeError) as exc:
        repair_messages = [
            *history,
            {"role": "assistant", "content": text},
            {
                "role": "user",
                "content": (
                    f"That response was not valid JSON matching the required schema. "
                    f"Error: {exc}. Respond ONLY with corrected JSON matching the schema."
                ),
            },
        ]
        resp = await litellm.acompletion(model=agent.model, messages=repair_messages, stream=False)
        repaired_text = resp.choices[0].message.content or ""
        try:
            return model_cls.model_validate_json(_strip_json_fences(repaired_text))
        except (ValidationError, json.JSONDecodeError) as exc2:
            raise OutputParseError(
                f"Agent output did not match response_model schema after "
                f"one repair attempt: {exc2}",
                raw_text=repaired_text,
            ) from exc2
