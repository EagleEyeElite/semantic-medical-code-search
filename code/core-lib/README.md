# Core-lib

Library to provide functionality for embedding, reranking and lucene searching

## Prerequisites


- Python 3.12 with [uv](https://docs.astral.sh/uv/)
- Java 21 and Maven, for `java-module/` (`mvn install -DskipTests` there)

## Running the Project

Linting, formatting, type checking, Security check and testing with coverage, SBOM generation:
```bash
uv run ruff format
uv run ruff check
uv run mypy src
uv run bandit -r src -c pyproject.toml
uv run pytest
uv run cyclonedx-py environment -o sbom.json
```
