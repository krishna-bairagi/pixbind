# Contributing to pixbind

Thank you for contributing to `pixbind`!

## Development Setup

```bash
uv sync --extra dev
HF_HUB_OFFLINE=1 uv run ruff check src tests
HF_HUB_OFFLINE=1 uv run mypy --strict src
HF_HUB_OFFLINE=1 uv run pytest -v
uv run pixbind bench
```

## Guidelines

- Base package runtime dependencies must remain lightweight (pure Python + NumPy + Pydantic + Rich + Typer). Optional framework adapters (`torch`, `transformers`, etc.) must be lazy-imported inside functions.
- All public functions and models must pass `mypy --strict src` and `ruff check src tests`.
- Every bug fix or new cause class must include a deterministic regression test (and, where applicable, a Hypothesis property test or golden benchmark case).
- Never compromise epistemic soundness: unmodeled transforms must abstain with `EpistemicVerdict.UNKNOWN`, never emit false `UNSAFE` or vacuous `SAFE`.
