"""
Generate the API reference and changelog pages under ``docs/`` from the source.

Run after changing public signatures, docstrings or CHANGELOG.md:

    python .github/scripts/gen_docs_reference.py          # write the pages
    python .github/scripts/gen_docs_reference.py --check  # fail if they are out of date
"""

from __future__ import annotations

import inspect
import re
import sys
from pathlib import Path

import deepcrew

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"

SECTIONS = {
    "agents": (
        "Agents and runs",
        "Agent run_agent resume_agent AgentHooks tool ToolDef RetryPolicy FallbackChain "
        "AgentResult get_tool_context ToolContext fn_to_tool_def BackgroundConfig BackgroundTasks "
        "BackgroundTask is_task_notification RunLimits Usage UsageLedger "
        "Skill FunctionSkill skill SkillRegistry WebSearchSkill SummarizeSkill CodeExecutionSkill",
    ),
    "multi-agent": (
        "Multi-agent",
        "Orchestrator OrchestratorResult WorkflowBuilder WorkflowResult APEXSynthesizer "
        "ApexConfig ApexCitation LoopConfig LoopState run_agent_loop search_loop Verifier "
        "VerifierConfig VerifierFeedback SpawnRequest spawn_agent make_spawn_tool ToolAllocator",
    ),
    "chat": (
        "Chat and context",
        "ChatSession Conversation ChatMessage ChatStore InMemoryChatStore SQLiteChatStore "
        "PostgresChatStore MongoChatStore ContextManager ContextConfig CompactionResult "
        "CompactionStrategy OffloadToolResults ClearOldToolResults SummarizeHistory SlidingWindow",
    ),
    "models": (
        "Models and telemetry",
        "ModelInfo get_model_info list_models list_providers register_model count_tokens "
        "estimate_cost RunTelemetry EventType StreamEvent StreamPolicy filter_stream "
        "queue_to_stream make_error_event make_done_event",
    ),
    "memory-and-content": (
        "Memory and message content",
        "MemoryProvider InMemoryProvider FileMemoryProvider RedisMemoryProvider EpisodicMemory "
        "Episode ProceduralMemory PlaybookEntry image pdf user_message extract_text "
        "describe_attachments TextPart ImagePart DocumentPart",
    ),
    "operations": (
        "Operations and errors",
        "LoggingConfig configure_logging get_logger ObservabilityConfig create_stream_router "
        "DeepCrewError MaxTurnsError GuardrailError OutputParseError ChatError "
        "ConversationNotFoundError ArtifactError CheckpointError SandboxError KnowledgeError "
        "ContentError ToolError MCPError SkillError RouterError WorkflowError LoopConvergedError "
        "DeepCrewMemoryError BackgroundTaskError LimitReachedError",
    ),
    "artifacts-and-checkpoints": (
        "Artifacts and checkpoints",
        "Artifact ArtifactStore InMemoryArtifactStore FileArtifactStore Checkpoint "
        "Checkpointer InMemoryCheckpointer SQLiteCheckpointer",
    ),
    "code-execution": (
        "Code execution",
        "CodeExecutionConfig Sandbox DockerSandbox DockerLimits E2BSandbox LocalSandbox "
        "SandboxManager ExecResult",
    ),
    "guardrails-and-knowledge": (
        "Guardrails, planning and knowledge",
        "Guardrails Guardrail FunctionGuardrail LLMGuardrail GuardrailResult PlanningConfig "
        "Knowledge VectorStore InMemoryVectorStore SQLiteVectorStore",
    ),
}


class _Source:
    """An annotation written as it appears in the source, without quotes."""

    def __init__(self, text: str) -> None:
        self.text = text

    def __repr__(self) -> str:
        return self.text


def _unquoted(annotation: object) -> object:
    return _Source(annotation) if isinstance(annotation, str) else annotation


def _signature(obj: object) -> str:
    try:
        signature = inspect.signature(obj)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return ""
    # Postponed annotations are strings; string defaults must keep their quotes.
    signature = signature.replace(
        parameters=[
            p.replace(annotation=_unquoted(p.annotation)) for p in signature.parameters.values()
        ],
        return_annotation=_unquoted(signature.return_annotation),
    )
    # Drop memory addresses, which differ between runs.
    return re.sub(r" at 0x[0-9a-fA-F]+", "", str(signature))


def _methods(cls: type) -> list[str]:
    """The public methods a class defines, one signature per line."""
    if issubclass(cls, (str, BaseException)) or hasattr(cls, "model_fields"):
        return []
    lines = []
    for name, member in vars(cls).items():
        if name.startswith("_"):
            continue
        function = getattr(member, "__func__", member)
        if not inspect.isfunction(function):
            continue
        prefix = "async " if inspect.iscoroutinefunction(function) else ""
        lines.append(f"{prefix}def {name}{_signature(function)}")
    return lines


def _entry(name: str) -> str:
    obj = getattr(deepcrew, name)
    parts = [f"## {name}"]
    signature = _signature(obj)
    if signature and not (inspect.isclass(obj) and issubclass(obj, str)):
        prefix = "class " if inspect.isclass(obj) else ""
        if inspect.iscoroutinefunction(obj):
            prefix = "async "
        parts.append(f"```python\n{prefix}{name}{signature}\n```")
    doc = inspect.getdoc(obj)
    if doc and not doc.startswith(f"{name}("):
        # Fenced as text: docstrings use reST, which MDX would misread.
        parts.append(f"```text\n{doc}\n```")
    methods = _methods(obj) if inspect.isclass(obj) else []
    if methods:
        parts.append("```python\n" + "\n".join(methods) + "\n```")
    return "\n\n".join(parts)


def _reference_pages() -> dict[Path, str]:
    pages = {}
    for slug, (title, names) in SECTIONS.items():
        header = (
            f'---\ntitle: "{title}"\n'
            f'description: "Signatures and docstrings for {title.lower()}."\n---\n'
        )
        body = "\n\n".join(_entry(name) for name in names.split())
        pages[DOCS / "reference" / f"{slug}.mdx"] = f"{header}\n{body}\n"
    return pages


def _escape(markdown: str) -> str:
    """Make Markdown safe for MDX outside code."""
    parts = re.split(r"(```.*?```|`[^`\n]*`)", markdown, flags=re.S)
    for index in range(0, len(parts), 2):
        parts[index] = parts[index].replace("<", "&lt;").replace("{", "\\{")
    return "".join(parts)


def _changelog_page() -> dict[Path, str]:
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    body = text[text.index("\n## ") :].strip()
    header = '---\ntitle: "Changelog"\ndescription: "What changed in each release."\n---\n'
    return {DOCS / "changelog.mdx": f"{header}\n{_escape(body)}\n"}


def _unversioned_changelog() -> str:
    """Every merge deploys the site, so the newest entry must be the packaged version."""
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    newest = re.search(r"^## \[([^\]]+)\]", text, re.MULTILINE)
    if newest is None or newest[1] != deepcrew.__version__:
        found = newest[1] if newest else "nothing"
        return f"CHANGELOG.md must start with [{deepcrew.__version__}], found [{found}]"
    return ""


def main() -> int:
    pages = {**_reference_pages(), **_changelog_page()}
    if "--check" in sys.argv:
        stale = [
            path.relative_to(ROOT).as_posix()
            for path, content in pages.items()
            if not path.is_file() or path.read_text(encoding="utf-8") != content
        ]
        if stale:
            print("Out of date, run .github/scripts/gen_docs_reference.py:", *stale, sep="\n  ")
        problem = _unversioned_changelog()
        if problem:
            print(problem)
        return 1 if stale or problem else 0
    for path, content in pages.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8", newline="\n")
    print(f"Wrote {len(pages)} pages.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
