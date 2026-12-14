# Contributing to deepcrew-ai

Thanks for your interest in contributing. This document covers how to get set up,
what the project's conventions are, and what a good pull request looks like.

By participating you agree to abide by the [Code of Conduct](CODE_OF_CONDUCT.md).

## Ways to contribute

- **Report a bug** — open an issue with a minimal reproduction.
- **Request a feature** — open an issue describing the problem you're solving, not just the API you want.
- **Improve documentation** — the pages under `docs/` are always improvable.
- **Send a pull request** — bug fixes, new providers, new skills, tests.

If you're planning a large change, please open an issue first so we can agree on the
approach before you invest the time.

## Getting set up

You need Python 3.11+.

```bash
git clone https://github.com/Aayush-Joshi-01/deepcrew-ai.git
cd deepcrew-ai
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .[dev,otel,fastapi,log]
```

Run the full check suite exactly as CI does:

```bash
ruff check .
black --check .
mypy src/
pytest          # runs in parallel; add -n 0 to debug serially
```

`black .` (without `--check`) will fix formatting for you.

## Pull request workflow

External contributors do not have push access — fork the repo and open a PR from
your fork against `main`.

1. Fork, then branch off `main`: `git checkout -b fix/short-description`
2. Make your change, with tests.
3. Ensure `ruff check .`, `black --check .`, `mypy src/`, and `pytest` all pass.
4. Push to your fork and open a PR against `main`.
5. Fill in the PR template — especially *what* changed and *why*.

Keep PRs focused. One logical change per PR is much easier to review than a
sweeping refactor.

### Commit messages

Use a conventional prefix and an imperative subject:

```
feat: add Anthropic prompt caching support
fix: prevent recursion when loop_config is set
docs: expand the StreamPolicy guide
test: cover the retry/fallback interaction
chore: bump ruff to 0.6
ci: scope workflows by path
```

## Project conventions

These are enforced by review, and mostly by ruff/mypy:

- **Async-first.** Public APIs are `async`. Parallel fan-out uses
  `asyncio.gather(..., return_exceptions=True)`.
- **`from __future__ import annotations`** at the top of every module.
- **Dataclasses** for configuration objects.
- **All exceptions inherit from `DeepCrewError`** (`src/deepcrew/exceptions.py`).
- **Optional dependencies are lazily imported.** `fastapi`, `redis`, `opentelemetry`,
  `asyncpg`, `pymongo`, `e2b` and the document loaders must be imported *inside* the function or class that needs them and
  exposed via `__getattr__` in `deepcrew/__init__.py`. A bare `pip install deepcrew-ai`
  must always import cleanly.
- **Every consequential backend action emits a `StreamEvent`.** If you add a new event
  type, also decide whether it belongs in `StreamPolicy`'s `standard` preset
  (`src/deepcrew/stream.py`).
- **The version lives in two places** — `pyproject.toml` and
  `src/deepcrew/__init__.py` (`__version__`). They must match; CI fails otherwise.

See [CLAUDE.md](CLAUDE.md) for a fuller architecture map.

## Testing

**The default `pytest` run must never call a live LLM API.** Mock `litellm.acompletion` with
`unittest.mock.patch` / `AsyncMock`. `tests/conftest.py` provides shared `make_stream_chunk`
/ `make_stream` / `make_litellm_response` fixtures; older modules still copy their own.

One sharp edge worth knowing: if you add a field that the runner reads off a streamed
chunk's `delta` via `getattr(...)` (as it does for `reasoning_content`), you **must** also
set it explicitly in every test's chunk-builder helper. `MagicMock` returns a truthy mock
for any unset attribute, which will silently break assertions across the whole suite.

Add tests for the behaviour you change. Bug fixes should come with a regression test.

### Live tests (`tests/live/`)

Opt-in integration tests that call a real model (Gemini). They are **skipped by default**.

```bash
export GEMINI_API_KEY=...
pytest --live tests/live          # run features whose code changed since their last pass
pytest --live --relive tests/live # ignore the ledger; run everything
DEEPCREW_LIVE_MODEL=gemini/gemini-2.5-flash-lite pytest --live tests/live
```

`tests/live/LEDGER.json` / `LEDGER.md` record which features have passed a live test. Each
test declares `pytest.mark.live(feature=..., watch=[<source files>])`; a feature whose watch
files are byte-identical to the last pass is skipped, so a green feature is not re-billed
until its code changes. Commit the ledger with your change. See `tests/live/README.md`.

CI runs live tests only on manual `workflow_dispatch` and needs a `GEMINI_API_KEY`
repository secret (maintainer-set) — never on pull requests.

## Documentation

The documentation site is Mintlify, under `docs/`: MDX pages listed in `docs/docs.json`.
Preview with `npm i -g mint`, then `mint dev` inside `docs/`. `docs/reference/` and
`docs/changelog.mdx` are generated by `python .github/scripts/gen_docs_reference.py`; do not edit them.

- When behaviour changes, also check `README.md`, `.claude/skills/deepcrew/SKILL.md`,
  `examples/` and `SECURITY.md`.
- **No emoji** anywhere in the documentation.

Every merge to `main` deploys the docs site, so never add an `Unreleased` section: a change that
needs a changelog entry bumps the version in the same pull request (CI checks).

## CI

CI is scoped by path, so it only runs when it can actually tell you something:

| Change | What runs |
| --- | --- |
| `src/**`, `tests/**`, `pyproject.toml` | Lint, mypy, pytest (mocked) on 3.11 / 3.12 / 3.13 |
| `docs/**`, `CHANGELOG.md` | Lint, tests and the docs checks |
| Markdown, `examples/**` | Nothing |
| Every run | Dependency audit; docs check (generated pages current, `mint validate`, broken links) |
| Manual `workflow_dispatch` | The above **plus** the live-test job (`tests/live`, Gemini) |

If your PR touches only docs and you see no checks, that is expected.

## Releases

Releases are cut by the maintainer. See [RELEASE.md](RELEASE.md) for the procedure.

## Licence

By contributing, you agree that your contributions are licensed under the
[GNU AGPL v3 or later](LICENSE) that covers this project, and you grant the maintainer the right
to also license them under other terms, including commercial licenses.
