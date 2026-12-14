"""Single, non-streamed LLM calls used for judging, routing and reflection."""

from __future__ import annotations

import json
import re
from typing import Any

import litellm

_OBJECT = re.compile(r"\{.*\}", re.DOTALL)


async def ask_once(model: str | None, prompt: str, *, system: str = "", **options: Any) -> str:
    """One completion; returns the reply text, empty if the model said nothing."""
    messages = [{"role": "system", "content": system}] if system else []
    messages.append({"role": "user", "content": prompt})
    response = await litellm.acompletion(model=model, messages=messages, stream=False, **options)
    return response.choices[0].message.content or ""


def parse_json_object(raw: str) -> dict[str, Any] | None:
    """Parse a JSON object, tolerating prose around it. None if there is none."""
    found = _OBJECT.search(raw)
    for candidate in (raw, found.group() if found else ""):
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return None
