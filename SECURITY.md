# Security Policy

## Supported versions

Security fixes are applied to the latest released minor version.

| Version | Supported |
| --- | --- |
| 0.7.1 and later 0.7.x | Yes |
| 0.7.0 and earlier | No |

## Fixed in 0.7.1

`create_stream_router` (0.7.0 and earlier) read any `images`/`pdfs` string that was not a URL as
a file path on the server, so a client could send local images and PDFs to the model. Upgrade to
0.7.1, or reject anything but `https:` and `data:` values before they reach the router.

## Reporting a vulnerability

**Please do not report security vulnerabilities through public GitHub issues.**

Use GitHub's private vulnerability reporting instead:

👉 https://github.com/Aayush-Joshi-01/deepcrew-ai/security/advisories/new

Please include:

- A description of the issue and its impact
- Steps to reproduce, or a proof-of-concept
- The version of `deepcrew-ai` affected
- Any suggested mitigation

You can expect an initial response within a few days. If the report is accepted,
we'll work on a fix and coordinate a release; you'll be credited in the advisory
unless you prefer otherwise.

## Scope

This project orchestrates calls to third-party LLM providers via LiteLLM, executes
user-supplied tools, and can spawn sub-agents. Reports that are especially relevant:

- Ways for untrusted model output to cause unintended local code execution
- Sandbox escapes in `DockerSandbox` or `E2BSandbox`, or a sandbox silently using weaker isolation
- Server-side file or network access through the FastAPI router
- Leakage of API keys or memory contents into logs, stream events, or telemetry
- Bypasses of `AgentHooks.approve_tool` (the human-in-the-loop denial path)
- Bypasses of the `max_spawn_depth` bound on recursive agent spawning

Out of scope:

- Vulnerabilities in upstream LLM providers or in LiteLLM itself — please report
  those to the relevant project
- Attacks that require the operator to deliberately configure an unsafe tool

## Known limits

These are documented behaviour, not vulnerabilities:

- `LocalSandbox` and `CodeExecutionSkill` without a `sandbox=` are not security boundaries.
- Spawned sub-agents and distilled skills do not inherit `hooks` or `guardrails`.
- The FastAPI router has no authentication or rate limit.
- Checkpoints and chat stores hold conversations and tool results as they are.

## Handling secrets

`deepcrew-ai` never persists provider credentials. API keys are read from the
environment by LiteLLM at call time. If you find a path where a key is written to
a log line, a `StreamEvent` payload, or an OpenTelemetry span attribute, treat it
as a security issue and report it privately.

## Dependency advisories

- **litellm supply-chain incidents:** `litellm` 1.82.7, 1.82.8 (March 2026) and 1.107.0
  (21 Oct 2026) were malicious PyPI uploads. `deepcrew-ai` requires `litellm>=1.83.7,!=1.107.0`.
  If you installed any of those versions, treat the host and its credentials as compromised.
- **eMudhra emSign CA incident (Oct 2026):** upgrade `pip>=26.2.2` and `certifi>=2026.10.19`
  in every environment that installs or runs `deepcrew-ai`; `certifi` is a declared dependency.
