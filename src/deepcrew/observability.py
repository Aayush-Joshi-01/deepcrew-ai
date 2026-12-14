"""Optional OpenTelemetry spans."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from typing import Any, Literal


@dataclass
class ObservabilityConfig:
    """OpenTelemetry configuration for deepcrew-ai."""

    otel_endpoint: str | None = None
    service_name: str = "deepcrew"
    enabled: bool = True
    export_format: Literal["grpc", "http"] = "grpc"


# One provider (and exporter thread) per distinct configuration.
_providers: dict[tuple[str, str, str], Any] = {}


# OpenTelemetry is optional, so it is imported only when tracing is asked for.
def get_tracer(config: ObservabilityConfig) -> Any:
    """
    Return an OpenTelemetry Tracer. Raises ImportError if SDK not installed.

    With no ``otel_endpoint`` the application's own global provider is used.
    With one, a provider is built once per configuration and reused.
    """
    # pylint: disable=import-outside-toplevel  # optional or private
    try:
        from opentelemetry import trace
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except ImportError as exc:
        raise ImportError(
            "OpenTelemetry SDK is not installed. Install it with: pip install deepcrew-ai[otel]"
        ) from exc

    if not config.otel_endpoint:
        return trace.get_tracer(config.service_name)

    key = (config.service_name, config.otel_endpoint, config.export_format)
    provider = _providers.get(key)
    if provider is None:
        resource = Resource.create({"service.name": config.service_name})
        provider = TracerProvider(resource=resource)
        try:
            if config.export_format == "grpc":
                from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (
                    OTLPSpanExporter,
                )
            else:
                from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                    OTLPSpanExporter,
                )
            exporter = OTLPSpanExporter(endpoint=config.otel_endpoint)
            provider.add_span_processor(BatchSpanProcessor(exporter))
        except ImportError as exc:
            raise ImportError(
                "OpenTelemetry OTLP exporter not installed. "
                "Install it with: pip install deepcrew-ai[otel]"
            ) from exc

        if not _providers:
            trace.set_tracer_provider(provider)
        _providers[key] = provider
    return provider.get_tracer(config.service_name)


@contextmanager
def agent_span(
    config: ObservabilityConfig | None, model: str, agent_id: str
) -> Generator[Any, None, None]:
    """Context manager wrapping the full agent execution in an OTel span."""
    if config is None or not config.enabled:
        with nullcontext():
            yield
        return

    tracer = get_tracer(config)
    with tracer.start_as_current_span("agent.run") as span:
        span.set_attribute("agent.id", agent_id)
        span.set_attribute("agent.model", model)
        yield span


@contextmanager
def llm_span(
    config: ObservabilityConfig | None, model: str, agent_id: str
) -> Generator[Any, None, None]:
    """Context manager wrapping a single LLM API call in an OTel span."""
    if config is None or not config.enabled:
        with nullcontext():
            yield
        return

    tracer = get_tracer(config)
    with tracer.start_as_current_span("llm.call") as span:
        span.set_attribute("llm.model", model)
        span.set_attribute("agent.id", agent_id)
        yield span


@contextmanager
def tool_span(
    config: ObservabilityConfig | None, tool_name: str, agent_id: str
) -> Generator[Any, None, None]:
    """Context manager wrapping tool execution in an OTel span."""
    if config is None or not config.enabled:
        with nullcontext():
            yield
        return

    tracer = get_tracer(config)
    with tracer.start_as_current_span("tool.call") as span:
        span.set_attribute("tool.name", tool_name)
        span.set_attribute("agent.id", agent_id)
        yield span


@contextmanager
def workflow_step_span(
    config: ObservabilityConfig | None, step_name: str
) -> Generator[Any, None, None]:
    """Context manager wrapping a workflow DAG node execution in an OTel span."""
    if config is None or not config.enabled:
        with nullcontext():
            yield
        return

    tracer = get_tracer(config)
    with tracer.start_as_current_span("workflow.step") as span:
        span.set_attribute("step.name", step_name)
        yield span
