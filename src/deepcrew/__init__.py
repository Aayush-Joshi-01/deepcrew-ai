"""
deepcrew-ai — Multi-agent spawning library.

Quick start::

    from deepcrew import Agent, run_agent, Orchestrator, WorkflowBuilder, tool
    from deepcrew.mcp import StdioMCP, SSEMCP, HTTPMCP, MCPManager

Single agent::

    agent = Agent(name="assistant", model="openai/gpt-4o",
                  system_prompt="You are helpful.")
    result = await run_agent(agent, [{"role": "user", "content": "Hello!"}])
    print(result.text)

Automated orchestration with APEX synthesis::

    orch = Orchestrator(
        agents=[researcher, analyst, writer],
        router_model="openai/gpt-4o-mini",
        apex_model="openai/gpt-4o",
        apex_config=ApexConfig(cite_sources=True),
        enable_spawn=True,
    )
    result = await orch.run("Explain quantum entanglement")

DAG workflow::

    workflow = (
        WorkflowBuilder()
        .add_agent("research", researcher, task="{input}")
        .add_agent("write", writer, task="Write about:\\n{research}")
        .then("research", "write")
    )
    result = await workflow.run("Quantum computing trends")
"""

import importlib
import logging
from typing import TYPE_CHECKING, Any

from deepcrew.agent import Agent
from deepcrew.apex import ApexCitation, ApexConfig, APEXSynthesizer
from deepcrew.artifacts import (
    Artifact,
    ArtifactStore,
    FileArtifactStore,
    InMemoryArtifactStore,
)
from deepcrew.background import (
    BackgroundConfig,
    BackgroundTask,
    BackgroundTasks,
    is_task_notification,
)
from deepcrew.chat import (
    ChatMessage,
    ChatSession,
    ChatStore,
    Conversation,
    InMemoryChatStore,
    SQLiteChatStore,
)
from deepcrew.checkpoint import (
    Checkpoint,
    Checkpointer,
    InMemoryCheckpointer,
    SQLiteCheckpointer,
)
from deepcrew.content import (
    ContentPart,
    DocumentPart,
    ImagePart,
    TextPart,
    describe_attachments,
    extract_text,
    image,
    pdf,
    user_message,
)
from deepcrew.context import (
    ClearOldToolResults,
    CompactionResult,
    CompactionStrategy,
    ContextConfig,
    ContextManager,
    OffloadToolResults,
    SlidingWindow,
    SummarizeHistory,
)
from deepcrew.episodic_memory import Episode, EpisodicMemory
from deepcrew.exceptions import (
    ArtifactError,
    BackgroundTaskError,
    ChatError,
    CheckpointError,
    ContentError,
    ConversationNotFoundError,
    DeepCrewError,
    DeepCrewMemoryError,
    GuardrailError,
    KnowledgeError,
    LimitReachedError,
    LoopConvergedError,
    MaxTurnsError,
    MCPError,
    OutputParseError,
    RouterError,
    SandboxError,
    SkillError,
    ToolError,
    WorkflowError,
)
from deepcrew.guardrails import (
    FunctionGuardrail,
    Guardrail,
    GuardrailResult,
    Guardrails,
    LLMGuardrail,
)
from deepcrew.hooks import AgentHooks
from deepcrew.knowledge import (
    InMemoryVectorStore,
    Knowledge,
    SQLiteVectorStore,
    VectorStore,
)
from deepcrew.limits import RunLimits
from deepcrew.logging_config import LoggingConfig, configure_logging, get_logger
from deepcrew.loop import LoopConfig, LoopState, run_agent_loop, search_loop
from deepcrew.memory import FileMemoryProvider, InMemoryProvider, MemoryProvider
from deepcrew.models import (
    ModelInfo,
    count_tokens,
    estimate_cost,
    get_model_info,
    list_models,
    list_providers,
    register_model,
)
from deepcrew.observability import ObservabilityConfig
from deepcrew.orchestrator import Orchestrator
from deepcrew.planning import PlanningConfig
from deepcrew.procedural_memory import PlaybookEntry, ProceduralMemory
from deepcrew.retry import FallbackChain, RetryPolicy
from deepcrew.runner import resume_agent, run_agent
from deepcrew.sandbox import (
    CodeExecutionConfig,
    DockerLimits,
    DockerSandbox,
    E2BSandbox,
    ExecResult,
    LocalSandbox,
    Sandbox,
    SandboxManager,
)
from deepcrew.skills import FunctionSkill, Skill, SkillRegistry, skill
from deepcrew.skills.builtin import CodeExecutionSkill, SummarizeSkill, WebSearchSkill
from deepcrew.spawner import SpawnRequest, ToolAllocator, make_spawn_tool, spawn_agent
from deepcrew.stream import (
    StreamPolicy,
    filter_stream,
    make_done_event,
    make_error_event,
    queue_to_stream,
)
from deepcrew.telemetry import RunTelemetry
from deepcrew.tool_context import ToolContext, get_tool_context
from deepcrew.tools import fn_to_tool_def, tool
from deepcrew.types import (
    AgentResult,
    EventType,
    OrchestratorResult,
    StreamEvent,
    ToolDef,
    WorkflowResult,
)
from deepcrew.usage import Usage, UsageLedger
from deepcrew.verifier import Verifier, VerifierConfig, VerifierFeedback
from deepcrew.workflow import WorkflowBuilder

logging.getLogger("deepcrew").addHandler(logging.NullHandler())

__version__ = "0.9.0"

if TYPE_CHECKING:
    from deepcrew.chat.mongo_store import MongoChatStore
    from deepcrew.chat.postgres_store import PostgresChatStore
    from deepcrew.integrations.fastapi import create_stream_router
    from deepcrew.memory.redis_provider import RedisMemoryProvider

__all__ = [
    # APEX
    "APEXSynthesizer",
    # Core
    "Agent",
    "AgentHooks",
    "AgentResult",
    "ApexCitation",
    "ApexConfig",
    # Artifacts and checkpoints
    "Artifact",
    "ArtifactError",
    "ArtifactStore",
    # Background tasks
    "BackgroundConfig",
    "BackgroundTask",
    "BackgroundTaskError",
    "BackgroundTasks",
    "ChatError",
    "ChatMessage",
    "ChatSession",
    "ChatStore",
    "Checkpoint",
    "CheckpointError",
    "Checkpointer",
    "ClearOldToolResults",
    "CodeExecutionConfig",
    "CodeExecutionSkill",
    "CompactionResult",
    "CompactionStrategy",
    # Exceptions
    "ContentError",
    # Multimodal content
    "ContentPart",
    "ContextConfig",
    "ContextManager",
    "Conversation",
    "ConversationNotFoundError",
    "DeepCrewError",
    "DeepCrewMemoryError",
    "DockerLimits",
    "DockerSandbox",
    "DocumentPart",
    "E2BSandbox",
    "Episode",
    "EpisodicMemory",
    "EventType",
    "ExecResult",
    "FallbackChain",
    "FileArtifactStore",
    "FileMemoryProvider",
    "FunctionGuardrail",
    "FunctionSkill",
    "Guardrail",
    "GuardrailError",
    "GuardrailResult",
    "Guardrails",
    "ImagePart",
    "InMemoryArtifactStore",
    "InMemoryChatStore",
    "InMemoryCheckpointer",
    "InMemoryProvider",
    "InMemoryVectorStore",
    "Knowledge",
    "KnowledgeError",
    "LLMGuardrail",
    "LimitReachedError",
    "LocalSandbox",
    # Logging
    "LoggingConfig",
    # Loop / Search
    "LoopConfig",
    "LoopConvergedError",
    "LoopState",
    "MCPError",
    "MaxTurnsError",
    # Memory
    "MemoryProvider",
    # Model catalog
    "ModelInfo",
    "MongoChatStore",
    # Observability
    "ObservabilityConfig",
    "OffloadToolResults",
    "Orchestrator",
    "OrchestratorResult",
    "OutputParseError",
    "PlanningConfig",
    "PlaybookEntry",
    "PostgresChatStore",
    "ProceduralMemory",
    # Integrations / optional-dependency providers (lazy)
    "RedisMemoryProvider",
    # Retry / Fallback
    "RetryPolicy",
    "RouterError",
    "RunLimits",
    # Telemetry
    "RunTelemetry",
    "SQLiteChatStore",
    "SQLiteCheckpointer",
    "SQLiteVectorStore",
    "Sandbox",
    "SandboxError",
    "SandboxManager",
    # Skills
    "Skill",
    "SkillError",
    "SkillRegistry",
    "SlidingWindow",
    # Spawner
    "SpawnRequest",
    # Types
    "StreamEvent",
    # Streaming
    "StreamPolicy",
    "SummarizeHistory",
    "SummarizeSkill",
    "TextPart",
    "ToolAllocator",
    "ToolContext",
    "ToolDef",
    "ToolError",
    "Usage",
    "UsageLedger",
    "VectorStore",
    # Verifier
    "Verifier",
    "VerifierConfig",
    "VerifierFeedback",
    "WebSearchSkill",
    "WorkflowBuilder",
    "WorkflowError",
    "WorkflowResult",
    "configure_logging",
    "count_tokens",
    "create_stream_router",
    "describe_attachments",
    "estimate_cost",
    "extract_text",
    "filter_stream",
    "fn_to_tool_def",
    "get_logger",
    "get_model_info",
    "get_tool_context",
    "image",
    "is_task_notification",
    "list_models",
    "list_providers",
    "make_done_event",
    "make_error_event",
    "make_spawn_tool",
    "pdf",
    "queue_to_stream",
    "register_model",
    "resume_agent",
    "run_agent",
    "run_agent_loop",
    "search_loop",
    "skill",
    "spawn_agent",
    # Tools
    "tool",
    "user_message",
]


_LAZY = {
    "MongoChatStore": "deepcrew.chat.mongo_store",
    "PostgresChatStore": "deepcrew.chat.postgres_store",
    "RedisMemoryProvider": "deepcrew.memory.redis_provider",
    "create_stream_router": "deepcrew.integrations.fastapi",
}


def __getattr__(name: str) -> Any:
    """Expose optional-dependency classes without importing their packages eagerly."""
    if name in _LAZY:
        return getattr(importlib.import_module(_LAZY[name]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
