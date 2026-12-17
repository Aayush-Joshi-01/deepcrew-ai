# CLAUDE.md

Guidance for coding agents (Claude Code and others) working in this repository.

## What this is

`deepcrew-ai` (import name `deepcrew`) is an async, LiteLLM-backed multi-agent library. Its
distinguishing features are a self-improving refinement loop (verifier-scored, adaptive,
self-consistency branching, skill distillation), bounded recursive agent spawning, APEX
(Assembly & Precision Executor) multi-agent synthesis, and true token streaming with selectable
visibility (`StreamPolicy`).

## Architecture map

- `src/deepcrew/agent.py` — `Agent` dataclass: model, system prompt, tools, memory, hooks,
  `response_model`, retry/fallback config.
- `src/deepcrew/runner.py` — `run_agent()`, the public entry point: delegates to `loop.py`
  when `Agent.loop_config` is set, otherwise to `engine.py`.
- `src/deepcrew/engine.py` — `run_agent_turns()`: the core agentic loop (stream → buffer tool
  calls → execute in parallel → repeat). Its parts: `prompting.py` (opening messages and
  memory injection), `llm_stream.py` (reading a streamed reply), `tool_exec.py` (hooks and
  tool dispatch), `structured.py` (`response_model` parsing). `llm_call.py` holds one-shot
  judging/routing/reflection calls.
- `src/deepcrew/models/catalog.py` — model metadata, live provider model listing, token counting
  and cost estimates over LiteLLM.
- `src/deepcrew/tool_context.py` / `telemetry.py` — `get_tool_context()` for progress events from
  inside a tool; `RunTelemetry` aggregates `USAGE` and tool events.
- `src/deepcrew/chat/` — `ChatSession` over a `ChatStore` (in-memory, SQLite, Postgres, Mongo);
  messages form a tree so edits and regenerations are branches.
- `src/deepcrew/artifacts/` — `ArtifactStore` (in-memory, filesystem) and the model's three
  artifact tools; `Agent(artifacts=...)`, scoped per conversation by `ChatSession`.
- `src/deepcrew/checkpoint/` — `Checkpointer` (in-memory, SQLite) and `RunRecorder`; the engine
  saves after each reply and tool result, `runner.resume_agent` continues a run.
- `src/deepcrew/sandbox/` — `Sandbox` (Docker, E2B, local), `SandboxManager` and the code
  tools behind `Agent(code_execution=...)`. A sandbox never silently downgrades its isolation.
- `src/deepcrew/usage.py` / `limits.py` — `UsageLedger` (a contextvar ledger every model call
  records into, nested so sub-runs add to their parent) and `RunLimits`, checked in the engine
  before each model call.
- `src/deepcrew/background/` — `BackgroundTasks` and `Agent(background=...)`: tool calls that run
  apart from the turn, the `task_*` tools and completion notifications.
- `src/deepcrew/guardrails.py` / `planning.py` — input/output checks with retry, and the
  `update_plan` to-do tool.
- `src/deepcrew/knowledge/` — loaders, chunking, vector stores and `search_knowledge`.
- `src/deepcrew/context/` — `ContextManager` and compaction strategies; the unit of compaction is
  a tool call together with its results.
- `src/deepcrew/orchestrator.py` — `Orchestrator`: NIA (Navigator & Intelligence Allocator), the
  router LLM, picks single-agent or parallel fan-out, then `apex.py`'s `APEXSynthesizer` (APEX,
  Assembly & Precision Executor) merges parallel results.
- `src/deepcrew/loop.py` — `run_agent_loop()`: outer refinement loop driven by `LoopConfig` —
  verifier scoring (`verifier.py`), adaptive early-stop, self-consistency branching, and
  Voyager-style skill distillation into `skills/registry.py`.
- `src/deepcrew/spawner.py` — bounded recursive sub-agent spawning (`spawn_agent` meta-tool),
  hard-capped by `max_spawn_depth`.
- `src/deepcrew/procedural_memory.py` — durable, evolving playbook layered on any `MemoryProvider`.
  Optional `reflect_model` swaps the heuristic `curate()` for one LLM call.
- `src/deepcrew/episodic_memory.py` — `EpisodicMemory` / `Episode`: a ring-buffer log of past
  runs layered on any `MemoryProvider`, with dependency-free similarity+recency `recall()`.
  `Agent.episodic_memory` drives an automatic recall-before / record-after cycle in
  `runner.py` (`engine.run_agent_turns` recalls and records; `loop.py` records — one
  episode per loop iteration via `record_agent_episode`).
- `src/deepcrew/memory/` — `MemoryProvider` ABC + `InMemoryProvider`, `FileMemoryProvider`,
  `RedisMemoryProvider` (lazy-imported; needs the `redis` extra).
- `src/deepcrew/content.py` — multimodal input: `image()`, `pdf()`, `user_message()` build OpenAI
  content blocks; `extract_text()` is the canonical way to pull plain text out of a message whose
  `content` may be a string or a block list.
- `src/deepcrew/stream.py` — `StreamEvent`/`EventType`, `StreamPolicy` (chat/standard/verbose
  presets), `filter_stream()`. Filtering is view-only — it never changes what actually executes.
- `src/deepcrew/logging_config.py` — general-purpose `logging` layer: `LoggingConfig`,
  `configure_logging()` (named profiles dev/prod/verbose/quiet, env-var toggles
  `DEEPCREW_LOG*`), and `get_logger()` (a `StructuredAdapter` — kwargs become structured
  fields; public API for user components). Colour via the optional `rich` (`[log]` extra),
  plain ANSI fallback otherwise. Off by default (NullHandler only). Independent of OTel and
  of the `StreamEvent` queue.
- `src/deepcrew/hooks.py` — `AgentHooks`: human-in-the-loop interception (`approve_tool` can deny
  a tool call outright). Distinct from the observe-only event stream.
- `src/deepcrew/workflow.py` — `WorkflowBuilder`: explicit DAG of agents, Kahn's-algorithm level
  scheduling so independent nodes run in parallel.
- `src/deepcrew/mcp/` — MCP client transports (stdio, SSE, streamable HTTP) + `MCPManager`.
- `src/deepcrew/integrations/fastapi.py` — optional (`fastapi` extra) drop-in SSE router.
- `src/deepcrew/cli/` — `deepcrew run <workflow.yaml>` / `deepcrew agents list`.

## Commands

```
pip install -e .[dev,otel,fastapi,log]   # editable install with dev/otel/fastapi/log extras
pytest                                # run the test suite in parallel (-n 0 for serial)
pytest --cov=deepcrew --cov-report=xml
ruff check .                          # lint
black .                               # format
mypy src/                             # type check
python -m build                       # build sdist + wheel
python sonar/scan.py                  # quality scan into local SonarQube (sonar/README.md)
```

The Postgres and Mongo chat store tests run only when `DEEPCREW_TEST_POSTGRES_URL` /
`DEEPCREW_TEST_MONGO_URL` are set (CI provides both).

CI (`.github/workflows/ci.yml`) runs lint (ruff + black + mypy + a version-consistency check) on Python
3.12 and the test suite across 3.11/3.12/3.13.

## Conventions

- Formatting is Black, linting is Ruff and Pylint. Silence a rule only on the line that needs
  it, with the reason after the disable comment.
- Imports use full paths (`from deepcrew.types import ToolDef`), never relative ones.
- Async-first throughout; parallel fan-out via `asyncio.gather(..., return_exceptions=True)`.
- Dataclasses for config objects; `from __future__ import annotations` in every module.
- Custom exceptions all inherit from `DeepCrewError` (`exceptions.py`).
- Every consequential backend action emits a `StreamEvent` — if you add a new one, also decide
  whether it belongs in `StreamPolicy`'s `standard` preset (`stream.py`).
- Consequential actions should also emit a structured log via `get_logger(...)` (from
  `logging_config.py`), passing fields as kwargs (not f-strings) and an `event="..."` slug
  whose value matches the corresponding `EventType`. Keep `INFO` for lifecycle milestones,
  `DEBUG` for per-turn/per-tool detail, `TRACE` for token-level. Never use `print`.
- **The default `pytest` run never calls live LLM APIs.** It mocks `litellm.acompletion` via
  `unittest.mock.patch`/`AsyncMock`, with a hand-built `MagicMock` chunk for streaming responses
  (shared factories in `tests/conftest.py`). Opt-in live tests live in `tests/live/`
  (`pytest --live`, needs `GEMINI_API_KEY`); a content-hash ledger (`tests/live/LEDGER.*`)
  skips a feature whose watched source files are unchanged since its last live pass.
  If you add a field to a streamed chunk's `delta` that code reads with `getattr(...)` (like
  `reasoning_content`), you must also set it explicitly in every test's chunk-builder helper —
  otherwise `MagicMock`'s default truthy attribute breaks assertions across the whole suite.
- Optional dependencies (`fastapi`, `redis`, `opentelemetry`) are imported lazily inside the
  functions/classes that need them, and exposed from `deepcrew/__init__.py` via `__getattr__` —
  never at module import time. A bare `pip install deepcrew-ai` must always import cleanly.
- Version is duplicated in `pyproject.toml` (`[project].version`) and
  `src/deepcrew/__init__.py` (`__version__`) — keep them in sync; CI checks this.
- Every merge to `main` deploys the docs site, so never add an `Unreleased` section: a change that
  needs a changelog entry bumps the version in the same pull request (CI checks).
- The docs site is Mintlify, under `docs/` (`docs.json` + MDX). `docs/reference/` and
  `docs/changelog.mdx` are generated: run `python .github/scripts/gen_docs_reference.py` after changing
  public signatures, docstrings or `CHANGELOG.md` (CI checks). Feature pages open with a
  `<Prompt>` block an AI assistant can be given. Preview with `mint dev` from `docs/`.

## Where to look first

- Adding a feature that touches the agentic loop → start in `engine.py`.
- Adding a feature that touches multi-agent coordination → start in `orchestrator.py` or
  `workflow.py`.
- Adding a memory type → mirror `procedural_memory.py` / `episodic_memory.py`: a class over a
  `MemoryProvider` with indexed keys + a `__meta__` key, wired into `prompting.py` alongside the
  other memory injections and (optionally) `loop.py`.
- Verifying a feature works against a real model → add a `tests/live/` test with a
  `pytest.mark.live(feature=..., watch=[...])` marker; run `pytest --live`.
- Adding a new stream event → `types.py` (enum member) + the emission site + `stream.py`'s preset
  sets if it should show up under `StreamPolicy.standard()`.
- Anything about how implementers should *use* the library → see
  `.claude/skills/deepcrew/SKILL.md` and `docs/guides/migration.mdx`.
