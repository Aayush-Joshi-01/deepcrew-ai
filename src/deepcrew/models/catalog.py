"""
Provider-independent model catalog built on LiteLLM.

Metadata comes from three places, recorded in ``ModelInfo.source``:

* ``"registered"`` -- declared by you with :func:`register_model`
* ``"provider"``   -- listed live by the provider's own models API
* ``"litellm"``    -- LiteLLM's bundled model table
* ``"unknown"``    -- nothing is known about the model
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import time
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, cast

import litellm

from deepcrew.logging_config import get_logger

log = get_logger("models")

# ModelInfo capability name -> LiteLLM model table flag
_CAPABILITY_FLAGS = {
    "tools": "supports_function_calling",
    "vision": "supports_vision",
    "reasoning": "supports_reasoning",
    "pdf_input": "supports_pdf_input",
    "audio_input": "supports_audio_input",
    "web_search": "supports_web_search",
    "prompt_caching": "supports_prompt_caching",
    "response_schema": "supports_response_schema",
}


@dataclass(frozen=True)
class ModelInfo:
    """What is known about one model. Unknown values are None."""

    id: str
    provider: str | None = None
    mode: str | None = None
    context_window: int | None = None
    max_output_tokens: int | None = None
    input_cost_per_token: float | None = None
    output_cost_per_token: float | None = None
    capabilities: frozenset[str] = frozenset()
    supported_params: tuple[str, ...] = ()
    source: str = "unknown"

    def supports(self, capability: str) -> bool:
        """Whether the model accepts this request parameter."""
        return capability in self.capabilities

    def to_dict(self) -> dict[str, Any]:
        """As a JSON-friendly dict."""
        data = dataclasses.asdict(self)
        data["capabilities"] = sorted(self.capabilities)
        data["supported_params"] = list(self.supported_params)
        return data


_registered: dict[str, ModelInfo] = {}
_info_cache: dict[str, ModelInfo] = {}
_list_cache: dict[tuple[str, bool, str | None, str | None], tuple[float, list[str], str]] = {}


def register_model(
    model: str,
    *,
    context_window: int | None = None,
    max_output_tokens: int | None = None,
    input_cost_per_token: float | None = None,
    output_cost_per_token: float | None = None,
    capabilities: Iterable[str] = (),
    mode: str = "chat",
) -> ModelInfo:
    """Declare a model LiteLLM does not know (local, fine-tuned, proxied) or override one."""
    info = ModelInfo(
        id=model,
        provider=_provider_of(model),
        mode=mode,
        context_window=context_window,
        max_output_tokens=max_output_tokens,
        input_cost_per_token=input_cost_per_token,
        output_cost_per_token=output_cost_per_token,
        capabilities=frozenset(capabilities),
        source="registered",
    )
    _registered[model] = info
    return info


def clear_model_cache() -> None:
    """Forget registered models and cached lookups."""
    _registered.clear()
    _info_cache.clear()
    _list_cache.clear()


def get_model_info(model: str) -> ModelInfo:
    """Metadata for a LiteLLM model string. Never raises."""
    if model in _registered:
        return _registered[model]
    cached = _info_cache.get(model)
    if cached is None:
        cached = _info_cache[model] = _lookup(model)
    return cached


def list_providers() -> list[str]:
    """Every provider id LiteLLM can route to."""
    return sorted(str(getattr(p, "value", p)) for p in litellm.provider_list)


async def list_models(
    provider: str,
    *,
    live: bool = True,
    api_key: str | None = None,
    api_base: str | None = None,
    mode: str | None = "chat",
    ttl: float = 3600.0,
) -> list[ModelInfo]:
    """
    Models offered by ``provider``, with their metadata.

    With ``live=True`` the provider's models API is asked (using ``api_key`` or
    the provider's environment variable). If the provider has no such API, or
    the call fails, LiteLLM's bundled list is returned instead and each entry's
    ``source`` says so. ``mode`` filters by model type (``"chat"``,
    ``"embedding"``, ...); models of unknown type are kept. Results are cached
    for ``ttl`` seconds.
    """
    # The key itself is never stored; only its hash tells accounts apart.
    key = (provider, live, api_base, None if api_key is None else str(hash(api_key)))
    cached = _list_cache.get(key)
    if cached and time.monotonic() - cached[0] < ttl:
        ids, source = cached[1], cached[2]
    else:
        ids, source = [], "litellm"
        if live:
            ids = await asyncio.to_thread(_live_model_ids, provider, api_key, api_base)
            if ids:
                source = "provider"
        if not ids:
            ids = list(litellm.models_by_provider.get(provider, []))
        prefix = f"{provider}/"
        ids = sorted({i if i.startswith(prefix) else prefix + i for i in ids})
        # A failed live lookup is not cached, so the next call retries it.
        if ids and (source == "provider" or not live):
            _list_cache[key] = (time.monotonic(), ids, source)

    models = []
    for model_id in ids:
        info = get_model_info(model_id)
        if mode is not None and info.mode not in (None, mode):
            continue
        if info.source != "registered":
            info = dataclasses.replace(info, provider=provider, source=source)
        models.append(info)
    log.debug("models listed", provider=provider, source=source, count=len(models))
    return models


def count_tokens(
    model: str,
    messages: list[dict[str, Any]] | None = None,
    *,
    text: str | None = None,
    tools: list[dict[str, Any]] | None = None,
) -> int:
    """
    Tokens in ``messages`` (or ``text``) for ``model``.

    Falls back to roughly four characters per token if no tokenizer works.
    """
    try:
        if text is not None:
            return int(litellm.token_counter(model=model, text=text))
        return int(
            litellm.token_counter(model=model, messages=messages or [], tools=cast(Any, tools))
        )
    except Exception:  # pylint: disable=broad-exception-caught  # LiteLLM raises anything
        raw = text if text is not None else json.dumps([messages, tools], default=str)
        return len(raw) // 4


def estimate_cost(
    model: str, input_tokens: int, output_tokens: int, *, usage: Any = None
) -> float | None:
    """
    Estimated USD cost of one call, or None if the model has no known pricing.

    Pass LiteLLM's ``usage`` object to account for cached-token discounts.
    """
    registered = _registered.get(model)
    if registered is not None:
        if registered.input_cost_per_token is None or registered.output_cost_per_token is None:
            return None
        return (
            input_tokens * registered.input_cost_per_token
            + output_tokens * registered.output_cost_per_token
        )
    try:
        extra: dict[str, Any] = {}
        if isinstance(usage, litellm.Usage):
            extra["usage_object"] = usage
        prompt_cost, completion_cost = litellm.cost_per_token(
            model=model, prompt_tokens=input_tokens, completion_tokens=output_tokens, **extra
        )
        return float(prompt_cost + completion_cost)
    except Exception:  # pylint: disable=broad-exception-caught  # LiteLLM raises anything
        return None


def _provider_of(model: str) -> str | None:
    try:
        return str(litellm.get_llm_provider(model)[1])
    except Exception:  # pylint: disable=broad-exception-caught  # LiteLLM raises anything
        return model.split("/", 1)[0] if "/" in model else None


def _lookup(model: str) -> ModelInfo:
    try:
        raw: dict[str, Any] = dict(litellm.get_model_info(model))
    except Exception:  # pylint: disable=broad-exception-caught  # LiteLLM raises anything
        return ModelInfo(id=model, provider=_provider_of(model))
    try:
        params = litellm.get_supported_openai_params(model=model) or []
    except Exception:  # pylint: disable=broad-exception-caught  # LiteLLM raises anything
        params = []
    return ModelInfo(
        id=model,
        provider=raw.get("litellm_provider"),
        mode=raw.get("mode"),
        context_window=raw.get("max_input_tokens") or raw.get("max_tokens"),
        max_output_tokens=raw.get("max_output_tokens"),
        input_cost_per_token=raw.get("input_cost_per_token"),
        output_cost_per_token=raw.get("output_cost_per_token"),
        capabilities=frozenset(name for name, flag in _CAPABILITY_FLAGS.items() if raw.get(flag)),
        supported_params=tuple(params),
        source="litellm",
    )


def _live_model_ids(provider: str, api_key: str | None, api_base: str | None) -> list[str]:
    """Ask the provider's models API; [] if it has none or the call fails."""
    # pylint: disable=import-outside-toplevel  # optional or private
    try:
        from litellm.types.utils import (
            LlmProviders,
        )
        from litellm.utils import (
            ProviderConfigManager,
        )

        # Without a models API LiteLLM silently returns its static list, which
        # must not be reported as coming from the provider.
        config = ProviderConfigManager.get_provider_model_info(
            model=None, provider=LlmProviders(provider)
        )
        if config is None:
            return []
        return list(
            litellm.get_valid_models(
                check_provider_endpoint=True,
                custom_llm_provider=provider,
                api_key=api_key,
                api_base=api_base,
            )
        )
    except Exception as exc:  # pylint: disable=broad-exception-caught  # LiteLLM raises anything
        log.warning("provider model listing failed", provider=provider, error=type(exc).__name__)
        return []
