"""Every error the library raises, all derived from DeepCrewError."""

from __future__ import annotations

from typing import Any


class DeepCrewError(Exception):
    """Base exception for all deepcrew errors."""


class MCPError(DeepCrewError):
    """Raised when an MCP server operation fails."""


class ToolError(DeepCrewError):
    """Raised when a tool call fails or a tool is not found."""


class MaxTurnsError(DeepCrewError):
    """Raised when an agent exceeds its max_turns limit without finishing."""


class LimitReachedError(DeepCrewError):
    """A run hit a ``RunLimits`` cap and ``on_limit`` is ``"raise"``."""

    def __init__(self, limit: str, value: float, maximum: float) -> None:
        super().__init__(f"Run limit {limit} reached: {value:g} of {maximum:g}.")
        self.limit = limit
        self.value = value
        self.maximum = maximum


class RouterError(DeepCrewError):
    """Raised when the orchestrator router fails to parse a routing decision."""


class WorkflowError(DeepCrewError):
    """Raised for invalid workflow configurations (e.g. cycles in the DAG)."""


class LoopConvergedError(DeepCrewError):
    """Raised when a loop's stop_condition returns True (successful early exit)."""

    def __init__(self, message: str, result: Any = None) -> None:
        super().__init__(message)
        self.result = result


class SkillError(DeepCrewError):
    """Raised when a skill's execution fails."""


class DeepCrewMemoryError(DeepCrewError):
    """Raised when a memory provider operation fails."""


class ChatError(DeepCrewError):
    """An invalid chat operation."""


class ConversationNotFoundError(ChatError):
    """The requested conversation does not exist."""


class ArtifactError(DeepCrewError):
    """An invalid artifact id or change."""


class BackgroundTaskError(DeepCrewError):
    """Unknown background task, or too many already running."""


class CheckpointError(DeepCrewError):
    """A run could not be checkpointed, resumed or forked."""


class SandboxError(DeepCrewError):
    """A sandbox could not be created, or an operation in it was refused."""


class GuardrailError(DeepCrewError):
    """Input or output broke a guardrail."""

    def __init__(self, guardrail: str, feedback: str, stage: str) -> None:
        super().__init__(f"{stage.capitalize()} rejected by {guardrail!r}: {feedback}")
        self.guardrail = guardrail
        self.feedback = feedback
        self.stage = stage


class KnowledgeError(DeepCrewError):
    """A document could not be read or searched."""


class ContentError(DeepCrewError):
    """Raised for invalid, unreadable, oversized, or unsupported multimodal content."""


class OutputParseError(DeepCrewError):
    """Raised when an agent's ``response_model`` output could not be parsed
    into the target schema, even after one automatic repair attempt."""

    def __init__(self, message: str, raw_text: str = "") -> None:
        super().__init__(message)
        self.raw_text = raw_text
