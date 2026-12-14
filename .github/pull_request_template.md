## What does this change?

<!-- A short description of the change and the reasoning behind it. -->

## Why?

<!-- The problem being solved. Link any related issue: Fixes #123 -->

## Type of change

- [ ] Bug fix (non-breaking change that fixes an issue)
- [ ] New feature (non-breaking change that adds functionality)
- [ ] Breaking change (existing behaviour changes)
- [ ] Documentation only
- [ ] Internal / tooling

## Checklist

- [ ] `ruff check .` passes
- [ ] `black --check .` passes
- [ ] `mypy src/` passes
- [ ] `pytest` passes
- [ ] Added or updated tests covering this change
- [ ] Tests do not call any live LLM API (`litellm.acompletion` is mocked)
- [ ] Updated `docs/` (and `README.md`, `SECURITY.md`, the skill file) if user-facing
- [ ] Ran `python .github/scripts/gen_docs_reference.py` after changing signatures or the changelog
- [ ] Any new optional dependency is lazily imported

## Notes for the reviewer

<!-- Anything worth calling out: trade-offs, follow-ups, areas you're unsure about. -->
