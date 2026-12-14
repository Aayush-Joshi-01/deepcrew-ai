from __future__ import annotations

from unittest.mock import patch

import pytest

from deepcrew import (
    count_tokens,
    estimate_cost,
    get_model_info,
    list_models,
    list_providers,
    register_model,
)
from deepcrew.models import catalog, clear_model_cache


@pytest.fixture(autouse=True)
def _clean_catalog():
    clear_model_cache()
    yield
    clear_model_cache()


def test_known_model_has_limits_pricing_and_capabilities():
    info = get_model_info("openai/gpt-4o")

    assert info.source == "litellm"
    assert info.provider == "openai"
    assert info.context_window and info.context_window > 100_000
    assert info.supports("tools") and info.supports("vision")
    assert info.to_dict()["capabilities"] == sorted(info.capabilities)


def test_unknown_model_never_raises():
    info = get_model_info("openai/definitely-not-a-model")

    assert info.source == "unknown"
    assert info.context_window is None
    assert estimate_cost("openai/definitely-not-a-model", 10, 10) is None


def test_registered_model_overrides_the_table():
    register_model("openai/gpt-4o", context_window=42, capabilities=["tools"])

    assert get_model_info("openai/gpt-4o").context_window == 42
    assert get_model_info("openai/gpt-4o").source == "registered"


def test_count_tokens():
    assert count_tokens("openai/gpt-4o", [{"role": "user", "content": "hello there"}]) > 0
    assert count_tokens("openai/gpt-4o", text="hello there") > 0


def test_list_providers():
    providers = list_providers()
    assert {"openai", "anthropic", "gemini"} <= set(providers)


async def test_list_models_static():
    models = await list_models("anthropic", live=False)

    assert models
    assert all(m.id.startswith("anthropic/") and m.source == "litellm" for m in models)
    assert all(m.mode in (None, "chat") for m in models)


async def test_list_models_live_marks_provider_source_and_caches():
    with patch.object(catalog, "_live_model_ids", return_value=["gpt-4o", "brand-new"]) as live:
        first = await list_models("openai", api_key="k1")
        await list_models("openai", api_key="k1")
        await list_models("openai", api_key="k2")

    assert [m.id for m in first] == ["openai/brand-new", "openai/gpt-4o"]
    assert {m.source for m in first} == {"provider"}
    assert live.call_count == 2  # cached per account


async def test_list_models_falls_back_when_the_provider_call_fails():
    with patch.object(catalog, "_live_model_ids", return_value=[]) as live:
        models = await list_models("openai")
        await list_models("openai")

    assert models and {m.source for m in models} == {"litellm"}
    assert live.call_count == 2  # failures are retried, not cached
