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

from .agent import Agent
from .apex import ApexCitation, ApexConfig, APEXSynthesizer
from .chat import (
    ChatMessage,
    ChatSession,
    ChatStore,
    Conversation,
    InMemoryChatStore,
    SQLiteChatStore,
)
from .content import (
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
from .context import (
    ClearOldToolResults,
    CompactionResult,
    CompactionStrategy,
    ContextConfig,
    ContextManager,
    OffloadToolResults,
    SlidingWindow,
    SummarizeHistory,
)
from .episodic_memory import Episode, EpisodicMemory
from .exceptions import (
    ChatError,
    ContentError,
    ConversationNotFoundError,
    DeepCrewError,
    DeepCrewMemoryError,
    LoopConvergedError,
    MaxTurnsError,
    MCPError,
    OutputParseError,
    RouterError,
    SkillError,
    ToolError,
    WorkflowError,
)
from .hooks import AgentHooks
from .logging_config import LoggingConfig, configure_logging, get_logger
from .loop import LoopConfig, LoopState, run_agent_loop, search_loop
from .memory import FileMemoryProvider, InMemoryProvider, MemoryProvider
from .models import (
    ModelInfo,
    count_tokens,
    estimate_cost,
    get_model_info,
    list_models,
    list_providers,
    register_model,
)
from .observability import ObservabilityConfig
from .orchestrator import Orchestrator
from .procedural_memory import PlaybookEntry, ProceduralMemory
from .retry import FallbackChain, RetryPolicy
from .runner import run_agent
from .skills import FunctionSkill, Skill, SkillRegistry, skill
from .skills.builtin import CodeExecutionSkill, SummarizeSkill, WebSearchSkill
from .spawner import SpawnRequest, ToolAllocator, make_spawn_tool, spawn_agent
from .stream import StreamPolicy, filter_stream, make_done_event, make_error_event, queue_to_stream
from .telemetry import RunTelemetry
from .tool_context import ToolContext, get_tool_context
from .tools import fn_to_tool_def, tool
from .types import (
    AgentResult,
    EventType,
    OrchestratorResult,
    StreamEvent,
    ToolDef,
    WorkflowResult,
)
from .verifier import Verifier, VerifierConfig, VerifierFeedback
from .workflow import WorkflowBuilder

logging.getLogger("deepcrew").addHandler(logging.NullHandler())

__version__ = "0.6.1"

if TYPE_CHECKING:
    from .chat.mongo_store import MongoChatStore
    from .chat.postgres_store import PostgresChatStore
    from .integrations.fastapi import create_stream_router
    from .memory.redis_provider import RedisMemoryProvider

__all__ = [
    # APEX
    "APEXSynthesizer",
    # Core
    "Agent",
    "AgentHooks",
    "AgentResult",
    "ApexCitation",
    "ApexConfig",
    "ChatError",
    "ChatMessage",
    "ChatSession",
    "ChatStore",
    "ClearOldToolResults",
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
    "DocumentPart",
    "Episode",
    "EpisodicMemory",
    "EventType",
    "FallbackChain",
    "FileMemoryProvider",
    "FunctionSkill",
    "ImagePart",
    "InMemoryChatStore",
    "InMemoryProvider",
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
    "PlaybookEntry",
    "PostgresChatStore",
    "ProceduralMemory",
    # Integrations / optional-dependency providers (lazy)
    "RedisMemoryProvider",
    # Retry / Fallback
    "RetryPolicy",
    "RouterError",
    # Telemetry
    "RunTelemetry",
    "SQLiteChatStore",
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
    "list_models",
    "list_providers",
    "make_done_event",
    "make_error_event",
    "make_spawn_tool",
    "pdf",
    "queue_to_stream",
    "register_model",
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
