---
name: deepcrew
description: Build multi-agent AI systems with deepcrew-ai — single agents, orchestrated multi-agent pipelines with APEX synthesis, self-improving verifier loops, bounded agent spawning, DAG workflows, multimodal (image/PDF) input, structured output, human-in-the-loop tool approval, and streaming (including a FastAPI SSE endpoint). Use this whenever the user asks about "multi-agent", "agent orchestration", "self-improving agent", "AI agent framework", or mentions deepcrew/deepcrew-ai directly.
---

# deepcrew-ai integration skill

`deepcrew-ai` is an async, LiteLLM-backed multi-agent library. This skill teaches you how to wire
it into any Python project correctly on the first try.

## Install

```bash
pip install deepcrew-ai
# optional extras:
pip install deepcrew-ai[fastapi]   # SSE streaming endpoint
pip install deepcrew-ai[redis]     # Redis-backed memory
pip install deepcrew-ai[otel]      # OpenTelemetry tracing
pip install deepcrew-ai[log]       # colour logging via rich (plain ANSI fallback without it)
pip install deepcrew-ai[postgres]  # or [mongo]: chat stores
pip install deepcrew-ai[e2b]       # hosted sandbox
pip install deepcrew-ai[knowledge] # PDF and Word documents
```

API keys are read by LiteLLM from standard env vars — set whichever providers you use:
`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, etc. The `model` string on every `Agent`
determines the provider, e.g. `"openai/gpt-4o"`, `"anthropic/claude-opus-4-8"`,
`"gemini/gemini-2.0-flash"`, `"ollama/llama3.2"` (local, no key needed).

## Decision table

| You need... | Use |
|---|---|
| One agent, no coordination | `Agent` + `run_agent()` |
| Router picks one agent or fans out to several in parallel | `Orchestrator` |
| An explicit, fixed pipeline of steps with dependencies | `WorkflowBuilder` |
| An agent that critiques and improves its own answer | `Agent(loop_config=LoopConfig(verifier=...))` |
| An agent that recalls relevant past runs before answering | `Agent(episodic_memory=EpisodicMemory(...))` |
| An agent that accumulates reusable how-to strategies | `Agent(procedural_memory=ProceduralMemory(...))` + a verifier loop |
| An agent that can delegate sub-tasks to fresh agents mid-run | `Orchestrator(enable_spawn=True)` |
| A simple chatbot UI that should only show the reply text | `StreamPolicy.chat()` |
| A technical/debug UI that should show everything | `StreamPolicy.verbose()` |
| Approve or block individual tool calls before they run | `AgentHooks(approve_tool=...)` |
| A stored multi-turn chat | `ChatSession` |
| Cap what a run may spend; see where it went | `Agent(limits=RunLimits(...))`, `result.usage_by_source` |
| Slow tools that must not block the agent | `Agent(background=BackgroundConfig())` |
| An agent that writes and runs code | `Agent(code_execution=CodeExecutionConfig())` |
| Answers from your own documents | `Agent(knowledge=Knowledge(...))` |

## Recipes

### Single agent + tool

```python
from deepcrew import Agent, run_agent, tool


@tool
def get_weather(city: str) -> str:
    """Look up the current weather for a city."""
    return f"Sunny in {city}"


agent = Agent(name="assistant", model="openai/gpt-4o", tools=[get_weather])
result = await run_agent(agent, [{"role": "user", "content": "Weather in Tokyo?"}])
print(result.text)
```

### Multimodal query (image + PDF)

```python
from deepcrew import Agent, run_agent, image, pdf, user_message

agent = Agent(name="analyst", model="anthropic/claude-opus-4-8")
msg = user_message(
    "Summarize this chart and check it against the report.", image("chart.png"), pdf("report.pdf")
)
result = await run_agent(agent, [msg])
```

`image()`/`pdf()` accept a URL, a local file path, or raw bytes. Local/byte sources are
size-checked and base64-encoded automatically; raises `ContentError` on bad input.

### Structured output

```python
from pydantic import BaseModel
from deepcrew import Agent, run_agent


class Verdict(BaseModel):
    approved: bool
    reason: str


agent = Agent(name="reviewer", model="openai/gpt-4o", response_model=Verdict)
result = await run_agent(agent, [{"role": "user", "content": "Review this PR diff: ..."}])
result.parsed  # a validated Verdict instance (one automatic repair attempt on bad JSON)
```

### Orchestrator with APEX synthesis

The `Orchestrator` runs a router LLM called NIA (Navigator & Intelligence Allocator) to pick
single-agent vs. parallel fan-out and allocate tools per agent, then APEX (Assembly & Precision
Executor) merges the parallel results with a confidence score and optional `[source: agent]`
citations.

```python
from deepcrew import Agent, Orchestrator, ApexConfig

orch = Orchestrator(
    agents=[researcher, analyst, writer],
    router_model="openai/gpt-4o-mini",
    apex_model="openai/gpt-4o",
    apex_config=ApexConfig(cite_sources=True),
)
result = await orch.run("Explain quantum entanglement")
print(result.final_text)
```

### WorkflowBuilder DAG

```python
from deepcrew import WorkflowBuilder

workflow = (
    WorkflowBuilder()
    .add_agent("research", researcher, task="{input}")
    .add_agent("write", writer, task="Write about:\n{research}")
    .then("research", "write")
)
result = await workflow.run("Quantum computing trends")
```

### Self-improving loop

```python
from deepcrew import Agent, LoopConfig, Verifier, VerifierConfig, run_agent

agent = Agent(
    name="researcher",
    model="openai/gpt-4o",
    loop_config=LoopConfig(
        max_iterations=5,
        verifier=Verifier(VerifierConfig(threshold=0.85)),
        adaptive=True,  # early-stop on score plateau
    ),
)
result = await run_agent(agent, [{"role": "user", "content": "Research topic X thoroughly."}])
```

### Bounded agent spawning

```python
from deepcrew import Orchestrator, fn_to_tool_def

orch = Orchestrator(
    agents=[planner],
    router_model="openai/gpt-4o-mini",
    global_tools=[fn_to_tool_def(search_web)],  # spawning needs a non-empty pool of ToolDefs
    enable_spawn=True,
    max_spawn_depth=2,
)
result = await orch.run("Plan and execute a multi-step research task")
```

### Human-in-the-loop tool approval

```python
from deepcrew import Agent, AgentHooks, run_agent


async def approve(tool_name: str, args: dict) -> bool:
    return tool_name != "delete_file"  # block this one specific tool


agent = Agent(
    name="assistant",
    model="openai/gpt-4o",
    tools=[delete_file, read_file],
    hooks=AgentHooks(approve_tool=approve),
)
```

Hooks *intercept and can change* execution — different from the observe-only event stream.

### MCP tools

```python
from deepcrew import Agent
from deepcrew.mcp import StdioMCP

fs_mcp = StdioMCP("npx", ["-y", "@modelcontextprotocol/server-filesystem", "."])
agent = Agent(name="assistant", model="openai/gpt-4o", mcps=[fs_mcp])
```

### FastAPI SSE endpoint

```python
from fastapi import FastAPI
from deepcrew import Agent, StreamPolicy
from deepcrew.integrations.fastapi import create_stream_router

agent = Agent(name="assistant", model="openai/gpt-4o")
app = FastAPI()
app.include_router(create_stream_router(agent, policy=StreamPolicy.chat()))
# POST /chat streams SSE; POST /chat/complete returns the final result as JSON.
```

### Episodic memory (recall past runs)

```python
from deepcrew import Agent, EpisodicMemory, run_agent
from deepcrew.memory import FileMemoryProvider

episodic = EpisodicMemory(FileMemoryProvider("episodes.json"), namespace="bot", recall_k=3)
agent = Agent(name="assistant", model="gemini/gemini-3.5-flash-lite", episodic_memory=episodic)

await run_agent(agent, [{"role": "user", "content": "..."}])  # recorded afterwards
r = await run_agent(
    agent, [{"role": "user", "content": "..."}]
)  # relevant past episodes recalled first
r.episodes_recalled  # int
```

The record/recall cycle is automatic once `Agent.episodic_memory` is set (one episode per
iteration inside a `LoopConfig` loop). `recall()` ranks by keyword overlap + recency, no
embeddings. Optional `EpisodicMemory(reflect_model=...)` distils a one-line lesson per
episode. Distinct from `Agent.memory` (raw key/value) and `ProceduralMemory` (distilled
rules).

## Verifying against a real provider

The default `pytest` run is fully mocked. To confirm a feature works end to end:
`GEMINI_API_KEY=... pytest --live tests/live`. A content-hash ledger
(`tests/live/LEDGER.md`) skips features whose source is unchanged since their last live
pass, so it stays cheap. New behaviour that needs live proof gets a
`pytest.mark.live(feature=..., watch=[...])` test.

## Turning on logs

Logging is off by default (library `NullHandler`). It is separate from `ObservabilityConfig`
(OpenTelemetry spans) — this is plain human/JSON logs.

```python
from deepcrew import configure_logging, get_logger

configure_logging("dev")  # colour + DEBUG; also "prod" (JSON lines), "verbose", "quiet"
# env-only, no code change:  DEEPCREW_LOG_PROFILE=prod  /  DEEPCREW_LOG_LEVEL=DEBUG

log = get_logger("myapp.tools")  # namespaced under deepcrew.*, same styling
log.info("price lookup", sku=sku)  # extra kwargs -> structured fields
log.bind(request_id=rid).warning("slow", latency_ms=812)
```

Levels are the stdlib names plus `TRACE` (5). Every library lifecycle log carries an
`event=` field matching its `StreamEvent` type. The `deepcrew` CLI is quiet by default;
pass `-v` / `--log-profile dev` / `--log-json`.

## Pitfalls

- **`max_turns` exhaustion**: `Agent.max_turns` (default 10) caps LLM↔tool cycles; a tool-heavy
  agent that never converges raises `MaxTurnsError`. Raise `max_turns` or fix the tool loop.
- **The Orchestrator's router (NIA) is text-only**: it runs in JSON mode to decide routing, so it never
  sees `attachments` directly — only a text summary of how many images/documents exist. The
  executing agent(s) get the actual attachments.
- **File/PDF content blocks aren't universal**: `pdf()` produces a `file` content block supported
  by OpenAI, Anthropic, and Gemini via LiteLLM. Sending it to an unsupported provider raises an
  API error — `litellm.drop_params` strips unsupported top-level params, not content blocks.
- **Hooks vs. events**: `AgentHooks` can *deny* a tool call (`approve_tool` returning `False`).
  The `StreamEvent` queue and `StreamPolicy` only ever *observe* — they never change execution.
- **`StreamPolicy` never hides `done`/`error`**: presets always let terminal events through so a
  consumer can tell the stream ended, even under `StreamPolicy.chat()`.
- **Sub-agents and distilled skills skip hooks**: neither inherits `approve_tool`, so give them
  only tools that are safe to run unattended.
- **`Agent.memory` recall is substring matching**: use `Knowledge` when you need ranked search.
- **`Orchestrator.run` does not raise on failure**: it returns an empty `final_text`; `stream`
  yields the `ERROR` event.
- **The FastAPI router has no authentication**; attachments must be `http(s)` or `data:` URLs.
- **Spawned sub-agents don't inherit multimodal attachments** — the parent agent has already seen
  the images/documents and is expected to describe what's relevant in the spawn task text.

## Further reading

- `docs/guides/migration.mdx` — mapping from CrewAI / Google ADK concepts to deepcrew equivalents.
- `docs/operations/streampolicy.mdx` — full `StreamPolicy` reference.
- `docs/operations/fastapi.mdx` — the FastAPI SSE integration.
- `examples/` — runnable end-to-end scripts for every recipe above.

## Artifacts and checkpoints

```python
agent = Agent(name="writer", model=MODEL, artifacts=FileArtifactStore("artifacts"))
checkpointer = SQLiteCheckpointer("runs.db")

await run_agent(agent, messages, checkpointer=checkpointer, run_id="job-1")
await resume_agent(agent, "job-1", checkpointer=checkpointer)  # after a crash
new_run = await checkpointer.fork(checkpoint_id)  # branch from an earlier step
```

- Listen for `ARTIFACT_CREATED` / `ARTIFACT_UPDATED` to render documents as they are written.
- Checkpoints contain the full conversation and tool results; protect them like chat history.
- Checkpoints do not work with `loop_config`.

## Code execution

```python
agent = Agent(name="coder", model=MODEL, code_execution=CodeExecutionConfig())  # Docker

async with SandboxManager(DockerSandbox) as manager:  # one sandbox per conversation
    config = CodeExecutionConfig(manager=manager)
```

- Docker is the default and has no network; `DockerSandbox(network=True)` allows `pip install`.
- `LocalSandbox(allow_unsafe=True)` has no isolation; only for trusted code.
- Gate runs with `AgentHooks.approve_tool`; render `SANDBOX_OUTPUT` for live output.
- With a per-run sandbox, files are gone after the run, including when a checkpoint is resumed.

## Usage and limits

```python
agent = Agent(name="dev", model=MODEL, limits=RunLimits(max_cost_usd=0.5, max_seconds=120))
result.context_tokens      # last request's input; input_tokens is the sum of all calls
result.total_usage         # whole run, sub-agents and helper calls included
result.usage_by_source     # {"dev": Usage, "verifier": Usage, ...}
result.stopped_by          # the limit that ended it, or None
```

- At a limit the model answers from what it has (`on_limit="answer"`) or `LimitReachedError` is
  raised (`"raise"`). Checked before each model call, so the last call can overshoot a little.
- `AgentResult.cost_usd` is the agent's own turns only; `total_usage` is everything.

## Background tasks

```python
agent = Agent(name="dev", model=MODEL, tools=[run_tests], background=BackgroundConfig())
```

- The model sets `run_in_background`; it is notified on completion and has `task_output`,
  `task_stop`, `task_list`.
- Without `BackgroundConfig(manager=...)` the run waits for its tasks. `ChatSession` keeps them per
  conversation: use `stream_notifications()` to respond when one ends, `aclose()` on shutdown.

## Guardrails, planning, knowledge

```python
knowledge = Knowledge("openai/text-embedding-3-small")  # no model = keyword search
await knowledge.add_file("handbook.pdf")

agent = Agent(
    name="assistant",
    model=MODEL,
    knowledge=knowledge,
    planning=PlanningConfig(upfront=True),
    guardrails=Guardrails(output=[LLMGuardrail("Never reveal internal hostnames.")]),
)
```

- On `GUARDRAIL_FAILED`, discard the text already streamed for that attempt.
- `LLMGuardrail` fails closed; its calls and upfront planning are not counted in `cost_usd`.
