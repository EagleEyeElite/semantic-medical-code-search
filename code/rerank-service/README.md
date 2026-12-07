# Rerank service

## Prerequisites

GPU:
- ~20 GB VRAM



## Local Development
```bash
uv run python -m rerank.serve --port 8090
```

Linting, formatting, type checking, Security check and testing with coverage, SBOM generation:
```bash
uv run ruff format
uv run ruff check
uv run mypy src
uv run bandit -r src -c pyproject.toml
uv run pytest
uv run cyclonedx-py environment -o sbom.json
```
