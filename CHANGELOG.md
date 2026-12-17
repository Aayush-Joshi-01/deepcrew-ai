# Changelog

All notable changes to `deepcrew-ai` are documented here.

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Versioning follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [0.9.0] — 2026-12-17 — Usage ledger and run limits

New features are opt-in.

### Added
- `AgentResult.context_tokens`: the size of the last request, what the context window holds now.
  Also in `USAGE` and `AGENT_DONE` events, `RunTelemetry` and chat message metadata.
  `input_tokens` is still the sum over all calls.
- Usage ledger: `AgentResult`, `WorkflowResult` and `OrchestratorResult` get `usage_by_source` and
  `total_usage`, counting sub-agents, the router, APEX, verifier, guardrails, planner and
  compaction summaries as well as the agent's own turns. `Usage`, `UsageLedger`.
- `Agent(limits=RunLimits(...))`: caps on cost, tokens, time and turns for a run. At a limit the
  model writes a final answer from what it has (`stopped_by` says which limit), or
  `LimitReachedError` is raised with `on_limit="raise"`.
- `LIMIT_REACHED` event. Limits hold for nested runs, the answer given at a limit still meets the
  output guardrails, and a resumed run keeps its spend and `stopped_by`.
- Streamed workflow and orchestrator runs report their usage in the `DONE` event.

---

## [0.8.0] — 2026-12-17 — Background tasks

New features are opt-in.

### Added
- **Background tasks**: `Agent(background=BackgroundConfig())` lets the model run tool calls
  without waiting (`run_in_background`), read them with `task_output`, stop them with `task_stop`
  and get a notification when they finish.
- `BackgroundTasks.detach()` and `auto_background_after` move a waiting call to the background.
- `ChatSession.tasks()`, `stream_notifications()` and `aclose()`: tasks outlive a turn.
- `BACKGROUND_TASK_STARTED`, `BACKGROUND_TASK_DONE` and `BACKGROUND_NOTIFICATION` events,
  `BackgroundTaskError`.

### Changed
- `DockerSandbox` runs commands side by side. Cancelling one stops its process group; a command
  running alone still has every process in the container stopped.

### Fixed
- Cancelling an `E2BSandbox` command now kills it instead of leaving it running until its timeout.

---

## [0.7.1] — 2026-12-15 — FastAPI security fix

### Security
- The FastAPI router read any `images`/`pdfs` string that was not a URL as a file path on the
  server, so a client could send local images and PDFs to the model. Only `http(s)` and `data:`
  URLs are now accepted. Affects `create_stream_router` in 0.7.0 and earlier.

### Changed
- The documentation now explains every feature with examples and all of its options.

---

## [0.7.0] — 2026-12-15 — Chat, sandboxes and knowledge

The first release under AGPL-3.0-or-later. New features are opt-in.

### Added
- **Guardrails**: `Agent(guardrails=Guardrails(input=, output=))` with `FunctionGuardrail` or
  `LLMGuardrail`. A rejected answer is retried with feedback (`GUARDRAIL_FAILED` event), then
  raises `GuardrailError`.
- **Planning**: `Agent(planning=PlanningConfig())` adds an `update_plan` to-do tool and
  `PLAN_UPDATED` events; `upfront=True` drafts the plan before the run.
- **Knowledge (RAG)**: `Agent(knowledge=Knowledge(...))` searches documents and cites passages.
  Text, Markdown, CSV and HTML, plus PDF and Word with the `knowledge` extra; embeddings via
  LiteLLM or keyword search; in-memory and SQLite stores.
- **Code execution**: `Agent(code_execution=CodeExecutionConfig())` gives the agent tools to run
  Python and shell commands and manage files. `DockerSandbox` (no network, non-root, read-only
  root, resource limits), `E2BSandbox` (`e2b` extra) or `LocalSandbox` (no isolation, needs
  `allow_unsafe=True`). Sandboxes never fall back to a weaker one. `SandboxManager` keeps one
  per conversation. `SANDBOX_START` / `SANDBOX_OUTPUT` / `SANDBOX_EXIT` events, and
  `CodeExecutionSkill(sandbox=...)`.
- **Artifacts**: `Agent(artifacts=InMemoryArtifactStore())` or `FileArtifactStore(path)` gives
  the agent `create_artifact`, `update_artifact` and `read_artifact`, with every version kept and
  `ARTIFACT_CREATED` / `ARTIFACT_UPDATED` events. Each chat conversation gets its own.
- **Checkpoints**: `run_agent(..., checkpointer=, run_id=)` saves state after each model reply and
  tool result; `resume_agent` continues without repeating finished tool calls, and
  `checkpointer.fork` branches from any point. `InMemoryCheckpointer`, `SQLiteCheckpointer` or
  your own `Checkpointer`. `WorkflowBuilder.run` / `.stream` take the same two arguments.
- **Chat management**: `ChatSession` with branching (edit, regenerate, switch, fork), rename,
  search, export, per-conversation model switching, and partial replies kept on cancel.
- **Chat stores**: in-memory, SQLite, PostgreSQL (`postgres` extra), MongoDB (`mongo` extra),
  or your own `ChatStore`. You can also skip sessions and persist `AgentResult.messages`.
- **Context compaction**: `Agent(context=ContextManager())` offloads large tool results, clears
  old ones, summarises, and as a last resort drops history, never splitting a tool call from its
  result. Events `COMPACTION_START` / `COMPACTION_DONE`.
- **Follow-up questions**: `Agent(follow_up_questions=3)` returns suggested next questions from
  the same LLM call as the answer (`AgentResult.follow_ups`, `FOLLOW_UPS` event).
- `run_agent(..., transcript=[])` collects completed rounds even if the run is cancelled.
- **Model catalog** for any LiteLLM provider: `get_model_info`, `list_models` (asks the provider's
  models API, falling back to LiteLLM's table), `list_providers`, `register_model`, `count_tokens`,
  `estimate_cost`.
- `AgentResult.messages` (the run's transcript, ready to append to history) and
  `AgentResult.cost_usd`.
- Events `USAGE` (tokens, cost, latency, time to first token, context used), `TOOL_ARGS_DELTA`,
  `TOOL_PROGRESS`, `CANCELLED`; `tool_call_id` on tool events.
- `RunTelemetry` to total usage, cost and tool timings from an event stream.
- `get_tool_context()` so a running tool can report progress.
- `Agent(max_identical_tool_calls=...)` loop guard (off by default).

### Changed
- Code is formatted with Black, and Pylint reports nothing on the package. Long functions are
  split into modules (`engine`, `prompting`, `llm_stream`, `tool_exec`, `structured`,
  `llm_call`); the public API is unchanged.
- The HTTP, SSE and stdio MCP clients share one JSON-RPC implementation.
- **License changed from MIT to AGPL-3.0-or-later**, with an author-attribution term (section
  7(b)) in `NOTICE`. Versions up to and including 0.6.1 remain available under MIT.
- Closing or abandoning a stream (including a FastAPI client disconnect) now cancels the run.
- `TOOL_RESULT` is emitted as each parallel tool finishes, with `is_error` and `duration_ms`.
- `StreamPolicy.standard()` includes `USAGE` and `TOOL_PROGRESS`; `chat()` includes `CANCELLED`.
- The FastAPI `/complete` response leaves out `messages`, which holds raw tool output.

### Fixed
- Streaming a workflow no longer fails when DEBUG logging is on.
- Observability built a new `TracerProvider` and exporter thread for every span. With no
  `otel_endpoint` it now uses the application's own provider.

## [0.6.1] — 2026-10-25 — Security fix

Dependency and hardening release; no API changes.

### Security
- **litellm floor raised to `>=1.83.7,!=1.107.0`** (was `>=1.63.0`). `litellm` 1.82.7, 1.82.8
  and 1.107.0 were malicious PyPI uploads (credential stealers); 1.83.7 also contains the fixes
  for the 2026 proxy advisories (CVE-2026-42208, CVE-2026-30623, …).
- **`certifi>=2026.10.19` is now a declared dependency** — the eMudhra emSign root CA incident
  removed that root from certifi. Upgrade `pip>=26.2.2` as well (pip vendors its own certifi).
- `CodeExecutionSkill` now runs the child with `python -I` and strips environment variables whose
  names contain `KEY`, `TOKEN`, `SECRET`, `PASSWORD`, `PASSWD`, `CREDENTIAL` or `AUTH`, so
  generated code can no longer read API keys from the parent environment.

### Changed
- CI gains a `pip-audit` job; CI and release jobs upgrade `pip`/`certifi` first.
- Added `.github/dependabot.yml` (weekly pip + GitHub Actions updates).
- `SECURITY.md` documents the incidents and required versions.

## [0.6.0] — 2026-08-30 — Episodic Memory

A third memory concept — the one that keeps the specifics — plus an optional LLM reflector
for procedural memory and an opt-in live-integration-test harness with a content-hash ledger.

### Added

#### Episodic memory — `deepcrew.episodic_memory`
- `EpisodicMemory` — a ring buffer of `Episode` records (`query`, `response`, `outcome`,
  `score`, `tools_used`, `reflection`, `tags`, `timestamp`, `agent_id`) layered on any
  `MemoryProvider` (`episodic:{namespace}:{i}` + a `__meta__` key), mirroring
  `ProceduralMemory`'s storage pattern.
- `EpisodicMemory(backend, *, namespace="default", max_episodes=100, recall_k=3,
  reflect_model=None)`. Methods: `await record()`, `await recall(query, *, top_k=None)`,
  `render()`, `await reflect()`, `await clear()`, `await load()`.
- `recall()` ranks by keyword (Jaccard) overlap between the query and each episode's
  query/tags plus a small recency tie-breaker; episodes with no topical overlap are not
  returned. Dependency-free — no embeddings (the provider `search()` is substring-only).
- **Automatic record/recall cycle**: `Agent.episodic_memory` recalls relevant episodes into
  a `## Relevant past experience` system block before every `run_agent` and records the
  outcome after. In a refinement loop, one episode is recorded per iteration with its
  outcome/score from that iteration's verifier feedback. `LoopConfig.episodic_memory`
  overrides `Agent.episodic_memory` for the write side.
- New `AgentResult.episodes_recalled` counter.
- New `EventType.EPISODE_RECALLED` (`{count}`) and `EPISODE_RECORDED` (`{outcome, score}`);
  not in the `chat()` / `standard()` `StreamPolicy` presets (consistent with the
  `MEMORY_*` events).
- Exported from `deepcrew` as `Episode`, `EpisodicMemory`.

#### Procedural memory
- `ProceduralMemory(backend, max_entries=30, *, reflect_model=None)` — when `reflect_model`
  is set, `curate()` distils `{"helpful": [...], "harmful": [...]}` strategies with one LLM
  call ("Reflector") instead of the heuristic, falling back to the heuristic on any error.
  Off by default — the docstring's "Reflector + Curator step" is now truthful.
- `Agent.procedural_task_tag` — aligns the single-shot playbook read-path (previously always
  `agent_id`) with a loop that curates under a custom `LoopConfig.task_tag`. The loop now
  resolves `cfg.task_tag or agent.procedural_task_tag or agent.name`.

#### Live-test harness — `tests/live/`
- Opt-in integration tests that call a real LLM (Gemini). Skipped by default; run with
  `pytest --live` and `GEMINI_API_KEY` set. Default model `gemini/gemini-3.5-flash-lite`,
  overridable via `DEEPCREW_LIVE_MODEL`.
- **Content-hash ledger** (`tests/live/LEDGER.json` / `LEDGER.md`): each live test declares
  the source files it exercises (`pytest.mark.live(feature=..., watch=[...])`). A feature
  whose watch files hash identically to the last recorded pass is skipped ("unchanged since
  live pass on …") — a green feature is not re-billed until its code changes. `--relive`
  forces every live test.
- Covers: core agent + tool, orchestrator fan-out + APEX, structured output, loop + verifier,
  the episodic and procedural memory create→utilize cycles, and the two new example scripts.
- New `live` pytest marker registered in `pyproject.toml`.
- New CI job `live` (`.github/workflows/ci.yml`), `workflow_dispatch` only, needs a
  `GEMINI_API_KEY` repository secret — never runs on pull requests.

#### Examples
- `examples/episodic_memory.py`, `examples/procedural_memory.py` — both on
  `gemini/gemini-3.5-flash-lite`, `Requires: GEMINI_API_KEY`.

### Changed
- `CONTRIBUTING.md` / `CLAUDE.md`: the "tests never call a live LLM API" rule now scopes to
  the default `pytest` run; opt-in `tests/live/` may, gated on `GEMINI_API_KEY` and the
  ledger.
- `tests/conftest.py` gained shared `make_stream_chunk` / `make_stream` /
  `make_litellm_response` fixtures (used by the new tests; existing modules unchanged).

---

## [0.5.0] — 2026-08-30 — Structured Logging

> Not tagged or published on its own; shipped to PyPI together with 0.6.0.

A general-purpose `logging` layer: opt-in, toggleable, with named profiles, colour, JSON
output, and consistent structured fields across every subsystem. It is independent of
`ObservabilityConfig` (OpenTelemetry spans) and of the `StreamEvent` queue (a view-only
event bus) — logging never affects either.

### Added

#### Logging — `deepcrew.logging_config`
- `configure_logging(profile_or_config="dev", **overrides)` — one call turns logging on.
  Accepts a bare profile string (`"dev"` / `"prod"` / `"verbose"` / `"quiet"`), a
  `LoggingConfig`, or ad-hoc `level` / `format` / `color` / `timestamps` / `stream` /
  `propagate` keyword overrides. Idempotent — it swaps a single managed handler rather than
  stacking.
- `get_logger(name)` — **public API**, re-exported from `deepcrew`. Returns a
  `StructuredAdapter` namespaced under `deepcrew.<name>`: extra keyword arguments become
  structured fields, `.bind(**ctx)` attaches carried context, `.trace(...)` logs at the new
  `TRACE` level. Intended for use in your own tools, memory providers, verifiers and app glue
  so a single `configure_logging()` call styles library and application logs identically.
- `LoggingConfig` dataclass — the full configuration object.
- Named profiles preset four rendering knobs (level / format / colour / timestamps); each is
  individually overridable. Precedence: profile → explicit arguments → `DEEPCREW_LOG*` env
  vars (env always wins).
- Environment variables: `DEEPCREW_LOG_PROFILE`, `DEEPCREW_LOG_LEVEL`, `DEEPCREW_LOG_FORMAT`
  (`text` / `json`), `DEEPCREW_LOG_TIME`, `DEEPCREW_LOG_COLOR`. When any is set, logging
  auto-configures on first `get_logger()` use.
- Levels are the stdlib names (`CRITICAL` … `DEBUG`) plus `TRACE` (5), registered the same
  way `structlog` / `loguru` add it. No invented level names.
- Colour uses `rich` when installed (new `log` extra: `pip install "deepcrew-ai[log]"`) and
  falls back to a plain ANSI formatter otherwise — never a hard dependency. Honours
  `NO_COLOR` / `FORCE_COLOR` and disables off a non-TTY stream.
- JSON format emits one object per line: `ts`, `level`, `logger`, `msg`, plus every
  structured field.
- Structured, `event=`-tagged lifecycle logs added across `runner` (agent / turn / tool
  lifecycle, plus per-turn step logs and token-level `TRACE`), `orchestrator` (routing,
  fan-out, completion), `loop` (previously entirely silent — iteration, verifier score,
  branch selection, skill distillation, playbook curation), `spawner`, `apex`, `verifier`,
  `retry`, `workflow`, and `mcp/*`. Each `event` value matches the corresponding
  `EventType`.
- CLI (`deepcrew`): new global flags `--log-level`, `--log-profile`, `--log-json`,
  `-v` / `--verbose`, `-q` / `--quiet`. Quiet by default (warnings and errors only).

### Unchanged

- A bare `import deepcrew` still emits nothing — only a `NullHandler` is attached until
  `configure_logging()` is called or a `DEEPCREW_LOG*` env var is set.
- `ObservabilityConfig` / OpenTelemetry behaviour is untouched.

---

## [0.4.0] — 2026-07-12 — Production Readiness & Streaming-First

Focused on making deepcrew-ai a production-ready, streaming-first library: multimodal input,
selectable streaming visibility, an optional FastAPI integration, structured output,
human-in-the-loop tool approval, a Redis memory provider, and the trust signals (CI, typing,
logging) a library needs before teams adopt it in real systems.

### Added

#### Multimodal Input
- `image()`, `pdf()`, `user_message()`, `extract_text()`, `describe_attachments()` in the new
  `deepcrew.content` module — build OpenAI-format content blocks from a URL, a `data:` URI, a
  local file path, or raw bytes.
- `TextPart`, `ImagePart`, `DocumentPart`, `ContentPart` — the underlying content-block types.
- `Orchestrator.run()`/`.stream()` accept `attachments=`; the router sees only a text summary of
  how many attachments exist, never the raw content.
- New `ContentError` exception for invalid, oversized, or unsupported attachments.

#### Streaming — `StreamPolicy`
- `StreamPolicy` with `chat()`/`standard()`/`verbose()` presets and custom `include`/`exclude`
  sets, plus `filter_stream()`. Filtering is a pure view over the event stream — it never affects
  execution, logging, or OpenTelemetry spans. Terminal `done`/`error` events always pass presets.
- `Orchestrator.stream()` and `WorkflowBuilder.stream()` accept `policy=`.
- New `EventType.TOOL_DENIED` for hook-denied tool calls.
- `EventType.THINKING_DELTA` is now actually emitted, from `reasoning_content` on streamed deltas.

#### Optional FastAPI Integration
- `deepcrew.integrations.fastapi.create_stream_router()` — turns an `Agent`, `Orchestrator`, or
  `WorkflowBuilder` into an SSE streaming endpoint (`POST {path}`) plus a non-streaming
  `POST {path}/complete`. Requires the new `fastapi` extra; never imported unless used.

#### Structured Output & Human-in-the-Loop
- `Agent.response_model` — validates the agent's final text against a pydantic schema, with one
  automatic repair attempt on invalid JSON. Result lands on `AgentResult.parsed`. New
  `OutputParseError` on a second failure.
- `AgentHooks` (`on_agent_start`, `on_tool_start`, `on_tool_end`, `approve_tool`) — per-agent
  lifecycle hooks; `approve_tool` returning `False` denies a tool call before it runs.

#### Memory
- `RedisMemoryProvider` — persistent `MemoryProvider` backed by Redis, mirroring
  `InMemoryProvider`'s search semantics exactly. Requires the `redis` extra; lazily imported.

#### Trust & Engineering
- `py.typed` marker; ruff + mypy configuration; `.github/workflows/ci.yml` (lint + test matrix on
  Python 3.11/3.12/3.13, version-consistency check) and `.github/workflows/publish.yml`
  (build sdist/wheel, `twine check` + `twine upload` on tag, and a GitHub Release with the wheel
  and sdist attached as assets).
- `logging` throughout the library (`NullHandler` at the package root, module loggers elsewhere).
- `CLAUDE.md` and a `.claude/skills/deepcrew/SKILL.md` integration skill.
- New test suites: `test_content.py`, `test_stream_policy.py`, `test_fastapi.py`,
  `test_structured_output.py`, `test_hooks.py`, `test_memory.py`, `test_apex.py`, `test_retry.py`,
  `test_stream.py`, `test_cli.py`, `test_skills_builtin.py`.

#### Docs & Examples
- GitHub Pages source moved from `docs/` to `pages/`, kept separate from repository documentation.
- One page per feature under `pages/guides/` (no version split) plus `pages/guides/migration.html`
  (CrewAI / Google ADK migration guide), each with a "Copy page" button (copies the markdown twin,
  for pasting into an LLM) and a "Copy prompt" button (copies a ready-to-use AI implementation
  prompt for that feature), and `pages/llms.txt` / `pages/llms-full.txt`.
- Seven new runnable examples: `self_improving_research.py`, `consensus_code_review.py`,
  `autonomous_task_planning.py`, `multimodal_agent.py`, `structured_output.py`,
  `human_in_the_loop.py`, `fastapi_streaming.py`, plus `examples/README.md`.

### Fixed
- **Critical:** `run_agent()` on any `Agent` with `loop_config` set caused infinite recursion
  (`RecursionError`) in real usage — `run_agent()` delegated to `run_agent_loop()`, which called
  the public `run_agent()` again on the same still-looped agent, re-delegating indefinitely. Every
  existing test was blind to this because it mocked `deepcrew.runner.run_agent` directly, which
  swallowed the recursive call before it could happen. Fixed by extracting the per-turn execution
  logic into a private `_run_agent_turns()` that `run_agent_loop()` calls directly, bypassing the
  delegation check on each iteration. This affected the entire self-improving loop feature set:
  `LoopConfig`, `Verifier`-driven refinement, adaptive early-stop, branching, procedural memory
  curation, and skill distillation. Added a regression test that mocks only `litellm.acompletion`
  (not `run_agent` itself) to exercise the real interaction.

## [0.3.0] — 2026-07-09 — Self-Improving Loop

The outer refinement loop (`LoopConfig`/`run_agent_loop`, introduced in v0.2.0) grows
from a simple "re-run until a boolean says stop" mechanism into a genuinely
self-improving one, plus the spawning system gains bounded recursion. All six
additions are opt-in and fully backward compatible — an unconfigured `LoopConfig` or
`Orchestrator` behaves exactly as it did in v0.2.0. Released incrementally as
`0.2.1`–`0.2.6`; full details for each are in their own dated sections below.

- **Verifier** (`0.2.1`) — structured, LLM-graded critique (score + issues + a
  suggestion) replacing the boolean-only `convergence_fn`, driving targeted
  refinement instead of a static message.
- **Procedural Memory** (`0.2.2`) — an ACE-inspired, opt-in evolving playbook that
  lets agents accumulate reusable strategies across runs, persisted via any
  `MemoryProvider`.
- **Adaptive Compute Budget** (`0.2.3`) — plateau-detection early exit based on
  verifier score deltas, always bounded by `max_iterations`.
- **Branching** (`0.2.4`) — parallel self-consistency candidates per iteration,
  scored by the verifier or merged via `APEXSynthesizer`.
- **Self-Evolving Skill Distillation** (`0.2.5`) — a genuinely converged,
  high-confidence loop run is distilled into a reusable, replayable `Skill`
  (Voyager-inspired).
- **Bounded Nested Agent Spawning** (`0.2.6`) — a spawned sub-agent can itself spawn
  further sub-agents up to a hard depth cap, optionally gated by a complexity check.

## [0.2.6] — 2026-07-09

### Added

#### Bounded Nested Agent Spawning
- `SpawnRequest.depth` — tracks the nesting depth a spawn happens at
- `spawn_agent()`/`make_spawn_tool()` gain `max_depth` (hard, never-exceeded ceiling on nesting depth, default 2) and `complexity_check` (optional `Verifier` gating whether a nested spawn tool is worth attaching below the cap)
- `Orchestrator(max_spawn_depth=..., spawn_complexity_check=...)` — a spawned sub-agent can now itself spawn further sub-agents up to the depth cap; beyond it, the sub-agent simply has no `spawn_agent` tool to call
- A defense-in-depth check inside the spawn tool itself returns a plain string ("Maximum nesting depth reached...") rather than raising, for any caller that bypasses the normal attach logic
- This is depth-bounded only, not fan-out-bounded — each level can still spawn as many sibling sub-agents as it wants

## [0.2.5] — 2026-07-09

### Added

#### Self-Evolving Skill Distillation
- `LoopConfig.auto_extract_skill` — automatically distills a reusable, replayable `Skill` from a genuinely converged (not merely max-iterations-exhausted) high-confidence loop run and registers it in `SkillRegistry` for future reuse by any agent (Voyager-inspired)
- `LoopConfig.skill_confidence_threshold` — minimum quality signal (verifier score, or `AgentResult.confidence` as a fallback) required to distill a skill
- The distilled skill is replayable, not memoized: it re-runs the original agent's `system_prompt`/`tools`/`mcps` against whatever new task text it's invoked with, so it generalizes rather than freezing one answer
- `EventType.SKILL_EXTRACTED` — emitted when a new skill is registered, with `{skill_name, score}`
- Never triggers on plain `max_iterations` exhaustion without real convergence; fully opt-in (off by default)

## [0.2.4] — 2026-07-09

### Added

#### Branching (Self-Consistency)
- `LoopConfig.branches` — when > 1, runs that many parallel candidate continuations per iteration instead of a single linear path; the best branch is picked by `Verifier` score when configured, or merged via `APEXSynthesizer` otherwise
- `EventType.BRANCH_SELECTED` — emitted after each branched iteration with `{branch_count, winning_index, winning_score}`
- Token accounting sums input/output tokens across all branches actually run (not just the winner), so cost reporting reflects real spend
- `branches=1` (the default) is fully regression-safe: no parallel fan-out, byte-identical to pre-0.2.4 behavior

## [0.2.3] — 2026-07-09

### Added

#### Adaptive Compute Budget
- `LoopConfig.adaptive` — plateau-detection early exit for the outer loop: tracks the verifier score across iterations and stops as soon as improvement falls below `min_improvement` for `plateau_patience` consecutive iterations, instead of always running `max_iterations`
- `LoopConfig.min_improvement` / `LoopConfig.plateau_patience` — tunable plateau-detection thresholds
- On an adaptive early stop, the loop returns the highest-scoring result seen so far (not necessarily the last one) and emits a `LOOP_ITERATION` event with `{"early_stop": "plateau"}`
- Requires `LoopConfig.verifier` to be set (there's no score to track otherwise); `max_iterations` remains a hard, never-exceeded ceiling

## [0.2.2] — 2026-07-09

### Added

#### Procedural Memory
- `ProceduralMemory`/`PlaybookEntry` — an opt-in, durable evolving-playbook memory (ACE-inspired) built on top of any `MemoryProvider`, letting agents accumulate reusable "helpful"/"avoid" strategies across runs instead of starting from scratch every time
- `Agent.procedural_memory` — read-only playbook injection into context on every run of that agent, looped or single-shot
- `LoopConfig.procedural_memory` / `LoopConfig.task_tag` — curates (incrementally merges, never rewrites) the playbook after a loop converges; requires `LoopConfig.verifier` to be set, since curation grades the run against a `VerifierFeedback`
- `EventType.PLAYBOOK_UPDATED` — emitted after curation with the new entry count

## [0.2.1] — 2026-07-09

### Added

#### Verifier
- `Verifier`/`VerifierConfig`/`VerifierFeedback` — structured, LLM-graded refinement feedback (score + specific issues + a concrete suggestion) for the outer loop, replacing the previous boolean-only `convergence_fn` when opted into
- `LoopConfig.verifier` — when set, drives both convergence (`feedback.converged`, combinable with `convergence_fn`) and the refinement prompt sent for the next iteration, which is now built from the verifier's `issues`/`suggestion` instead of the static default string
- `VerifierConfig.evaluate_fn` — full override hook to replace the built-in LLM-graded rubric with a custom scoring function
- `Verifier.assess_complexity()` — lightweight, best-effort pre-execution complexity check, added in preparation for bounded nested agent spawning (Phase 6)
- `EventType.VERIFIER_SCORED` — emitted after each iteration's verifier evaluation

## [0.2.0] — 2026-06-29

### Added

#### APEX Synthesizer
- `APEXSynthesizer` — replaces the plain "synthesizer" with an intelligent synthesis engine that produces a confidence score (0.0–1.0) on every result
- `ApexConfig` — fine-grained control: `confidence_threshold`, `cite_sources` (adds `[source: agent_name]` inline markers), `allow_tools` (APEX can call tools mid-synthesis), `system_prompt` override
- `ApexCitation` — dataclass representing a fact attributed to a specific source agent
- `Orchestrator` gains `apex_model` and `apex_config` parameters; `synthesizer_model` kept as a backward-compatible alias
- `AgentResult.confidence` — new optional float field populated by APEX
- `EventType.APEX_START` and `APEX_DONE` — bracket the synthesis step in the event stream

#### Intelligent Agent Spawning
- `ToolAllocator` — asks the router LLM to select the most relevant subset of tools from a global pool for a given task
- `SpawnRequest` — dataclass describing a dynamic sub-agent spawn (task, tools, model, system_prompt, max_turns)
- `spawn_agent()` — dynamically creates and runs a sub-agent with intelligently allocated tools; emits `SPAWN_AGENT` event
- `make_spawn_tool()` — returns a `ToolDef` named `spawn_agent` that can be injected into any running agent so it can spawn children mid-loop (Claude Code-style)
- `Orchestrator` gains `global_tools` (pool available for allocation) and `enable_spawn` (inject spawn meta-tool into every agent) parameters
- When `global_tools` is set, the router assigns relevant tool subsets per agent (intelligent allocation)
- `EventType.SPAWN_AGENT`

#### Looping Methodology
- `LoopConfig` — controls the outer iteration loop: `max_iterations`, `convergence_fn`, `stop_condition`, `refine_prompt`
- `run_agent_loop()` — outer loop that calls `run_agent()` repeatedly, appending a refinement prompt when the result does not satisfy `convergence_fn`
- `search_loop()` — convenience wrapper for iterative search/refine patterns; loops until `result.confidence >= threshold`
- `Agent.loop_config` — new optional field; `run_agent()` auto-delegates to `run_agent_loop()` transparently
- `LoopState` — tracks current iteration and accumulated results
- `LoopConvergedError` — raised by `stop_condition`; carries `.result` for clean early-exit handling
- `AgentResult.loop_iterations` — records how many outer iterations ran
- `EventType.LOOP_ITERATION`

#### Skills
- `Skill` — abstract base class for higher-level reusable capability bundles; surfaces to the LLM identically to tools via `to_tool_def()`
- `@skill` decorator — wraps an async function into a `FunctionSkill` instance (mirrors `@tool`)
- `FunctionSkill` — concrete `Skill` subclass created by the decorator
- `SkillRegistry` — class-level registry for named skill lookup (`register`, `get`, `list_all`, `clear`)
- `Agent.skills` — new list field; `get_tool_defs()` automatically appends `skill.to_tool_def()` for each skill
- **Built-in skills**:
  - `WebSearchSkill` — DuckDuckGo Instant Answer API search
  - `SummarizeSkill` — LLM-backed text summarization (configurable model)
  - `CodeExecutionSkill` — sandboxed Python execution in a subprocess (10 s timeout)
- `SkillError` exception

#### Memory Providers
- `MemoryProvider` — abstract base class: `store(key, value)`, `retrieve(key)`, `search(query, top_k)`, `clear()`
- `InMemoryProvider` — dict-based short-term store; no extra dependencies
- `FileMemoryProvider(path)` — JSON-backed persistent store; atomic write-then-rename to prevent corruption
- `Agent.memory` — new optional field; runner auto-injects relevant memories before LLM calls and stores tool results after
- `EventType.MEMORY_STORE` and `MEMORY_RETRIEVE` emitted at each injection/storage point
- `DeepCrewMemoryError` exception

#### Retry & Fallback Policies
- `RetryPolicy` — per-agent retry configuration: `max_retries`, `backoff_seconds`, `retry_on`, `exponential`
- `FallbackChain` — ordered list of model strings to try when all retries for the current model fail
- `with_retry_and_fallback()` — internal utility; wraps an LLM call factory `(model) → Coroutine` with full retry and model-switching logic
- `Agent.retry_policy` and `Agent.fallback_chain` — new optional fields; runner wraps every `litellm.acompletion` call when either is set
- `EventType.RETRY_ATTEMPT` and `FALLBACK_TRIGGERED`

#### Observability (OpenTelemetry)
- `ObservabilityConfig` — `otel_endpoint`, `service_name`, `enabled`, `export_format` (`"grpc"` or `"http"`)
- `get_tracer(config)` — lazy-imports `opentelemetry-sdk`; raises a helpful `ImportError` if the optional extra is not installed
- Span context managers: `agent_span`, `llm_span`, `tool_span`, `workflow_step_span` — all return `nullcontext()` when `observability=None` (zero overhead)
- `run_agent()` gains `observability` parameter; wraps agent run, each LLM call, and each tool execution in OTel spans with standard attributes (`agent.id`, `llm.model`, `tool.name`, token counts)
- `WorkflowBuilder` gains `observability` parameter; wraps each DAG node in a `workflow.step` span
- Optional install: `pip install deepcrew-ai[otel]`

#### CLI
- `deepcrew run workflow.yaml` — load and execute a declarative YAML workflow file
- `deepcrew agents list --config workflow.yaml` — print a formatted table of agents from a config
- `deepcrew --version` — print library version
- `WorkflowYAML`, `AgentYAML`, `WorkflowStepYAML` — Pydantic v2 models for YAML validation
- `pyyaml>=6.0` added as a core dependency (lightweight)

#### New Event Types (v0.2.0)
`RETRY_ATTEMPT`, `FALLBACK_TRIGGERED`, `MEMORY_STORE`, `MEMORY_RETRIEVE`, `LOOP_ITERATION`, `SPAWN_AGENT`, `APEX_START`, `APEX_DONE`

#### New Exceptions (v0.2.0)
`LoopConvergedError` (carries `.result`), `SkillError`, `DeepCrewMemoryError`

#### Optional Dependency Groups
- `deepcrew-ai[otel]` — `opentelemetry-api`, `opentelemetry-sdk`, `opentelemetry-exporter-otlp`
- `deepcrew-ai[redis]` — `redis>=5.0.0` (scaffolded for future `RedisMemoryProvider`)

### Changed
- `Orchestrator._synthesize()` now delegates to `APEXSynthesizer`; `synthesizer_model` kept as a backward-compatible alias for `apex_model`
- `run_agent()` gains optional `observability` parameter (default `None`; no behavior change when omitted)
- `WorkflowBuilder.__init__` gains optional `observability` parameter (default `None`)
- `Agent` gains five new optional fields: `retry_policy`, `fallback_chain`, `memory`, `loop_config`, `skills` — all default to `None`/`[]`, fully backward compatible
- `AgentResult` gains `confidence: float | None` and `loop_iterations: int` fields (both default-safe)
- GitHub/PyPI URLs updated to `github.com/Aayush-Joshi-01/deepcrew-ai`

### Fixed
- `pyproject.toml` version bump to `0.2.0`
- `deepcrew.__version__` updated to `"0.2.0"`

---

## [0.1.0] — 2026-06-21

### Added

#### Core
- `Agent` dataclass — define name, model (litellm string), system prompt, MCP clients, Python function tools, temperature, max tokens, and arbitrary `extra_params` forwarded to litellm
- `run_agent()` — async agentic loop: LLM → parallel tool execution → LLM, repeating until no tool calls or `max_turns` exceeded; streams `StreamEvent` objects to an optional `asyncio.Queue`
- `MaxTurnsError` raised when an agent exhausts its turn budget

#### Orchestrator (automated mode)
- `Orchestrator` — three-stage pipeline: router LLM decides single-agent vs. parallel fan-out, agents run via `asyncio.gather`, synthesizer LLM merges results
- `Orchestrator.run()` — returns `OrchestratorResult` with final text, per-agent results, and token counts
- `Orchestrator.stream()` — async generator yielding `StreamEvent` objects in real time
- Built-in router and synthesizer system prompts; both overridable
- `max_parallel_agents` cap to bound fan-out

#### Workflow Builder (explicit DAG mode)
- `WorkflowBuilder` — fluent API to declare agent nodes and dependency edges
- `.add_agent(name, agent, task)` — add a node with a string template (`{input}`, `{node_name}`) or callable task
- `.then(predecessor, successor)` — declare ordering constraint
- `.run()` / `.stream()` — execute the DAG; independent nodes at each topological level run in parallel via `asyncio.gather`
- `WorkflowResult` with per-node `AgentResult` outputs and aggregate token counts
- `WorkflowError` on cycle detection or unknown node references

#### Python Function Tools
- `@tool` decorator — marks any callable as an agent tool; optional `name` and `description` overrides
- `fn_to_tool_def()` — converts any Python function to a `ToolDef` with JSON Schema generated from type hints
- Google-style docstring parameter descriptions extracted automatically

#### MCP Integration
- `MCPClient` abstract base with async context manager support
- `StdioMCP` — subprocess JSON-RPC over stdin/stdout
- `HTTPMCP` — modern streamable-HTTP with session management and exponential-backoff retries
- `SSEMCP` — legacy SSE transport
- `MCPManager` — aggregates multiple MCP clients with parallel discovery and auto-routing

#### Streaming & Types
- `StreamEvent`, `EventType`, `AgentResult`, `WorkflowResult`, `OrchestratorResult`, `ToolDef`
- `queue_to_stream()`, `make_done_event()`, `make_error_event()`

#### Package
- hatchling build; Python ≥ 3.11
- 37 unit tests; all passing on Python 3.13
- 4 runnable examples

[0.9.0]: https://github.com/Aayush-Joshi-01/deepcrew-ai/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/Aayush-Joshi-01/deepcrew-ai/compare/v0.7.1...v0.8.0
[0.7.1]: https://github.com/Aayush-Joshi-01/deepcrew-ai/compare/v0.7.0...v0.7.1
[0.7.0]: https://github.com/Aayush-Joshi-01/deepcrew-ai/compare/v0.6.1...v0.7.0
[0.6.1]: https://github.com/Aayush-Joshi-01/deepcrew-ai/compare/v0.6.0...v0.6.1
[0.6.0]: https://github.com/Aayush-Joshi-01/deepcrew-ai/compare/v0.4.0...v0.6.0
[0.4.0]: https://github.com/Aayush-Joshi-01/deepcrew-ai/compare/416bb1d...v0.4.0
[0.3.0]: https://github.com/Aayush-Joshi-01/deepcrew-ai/compare/a05f644...416bb1d
[0.2.0]: https://github.com/Aayush-Joshi-01/deepcrew-ai/compare/4c5a6c9...a05f644
[0.1.0]: https://github.com/Aayush-Joshi-01/deepcrew-ai/tree/4c5a6c9
