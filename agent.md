# agent.md — mcp-code-mode-demo

## Project Overview

`mcp-code-mode-demo` is a Python demo and side-by-side benchmark comparing **Mode A (Plain MCP)** vs. **Mode B (Code Mode MCP with Pydantic Monty)** on document-scanning workloads.

- **AI Compatibility (Local & BYOK)**: Supports local **Ollama** (`OllamaBackend`, explicit `num_ctx`, default `qwen3.5:4b-mtp-q4_K_M`) and any **OpenAI-compatible** endpoint (`OpenAICompatBackend`) so the benchmark works seamlessly both locally for free and with Bring-Your-Own-Key (BYOK) cloud providers.
- **Configuration & Data Hygiene**: Read provider credentials and overrides from CLI flags or environment variables (`OPENAI_API_KEY`, `OPENAI_BASE_URL`, `CODEMODE_DB`), never from hardcoded values. Keep `data/` (third-party PDFs and local SQLite `.db` files) strictly gitignored; rely on `codemode-ingest --synthetic` for zero-download reproducibility.

## Python & Architecture Standards

- **Package & Environment Management (`uv`)**: Always manage dependencies, virtual environments, and command execution with `uv` (`uv sync`, `uv add`, `uv run ...`). Never invoke global `pip`.
- **Package Layout (`pyproject.toml`)**: Use a `src/codemode_demo/` installable package layout with focused single-responsibility modules (`models.py`, `dataset.py`, `tools.py`, `plain_server.py`, `codemode_server.py`, `agent.py`, `benchmark.py`, `chart.py`) and CLI entrypoints defined under `[project.scripts]` (`codemode-ingest`, `codemode-plain-server`, `codemode-server`, `codemode-bench`, `codemode-chart`).
- **Apples-to-Apples MCP Fairness & Monty Safety**: Both MCP servers must wrap the exact same `DocumentTools` facade (no hidden body-search shortcuts). All LLM-generated Python in Code Mode MUST execute inside `pydantic-monty` (`MontyCodeRunner`) with explicit `ResourceLimits` (`max_feed_duration_secs`, `max_memory`, `max_recursion_depth`, `max_suspensions`) — never raw `exec()`.
- **Object-Oriented Design (OOP)**: Organize domain logic into clean, cohesive classes with single responsibilities, PEP 484 type annotations, and constructor dependency injection (`DocumentStore`, `DocumentTools`, `MontyCodeRunner`, `LLMBackend`, `MCPAgent`) so external services can be swapped or mocked cleanly.
- **Data Validation (`pydantic`)**: Use `pydantic` v2 (`BaseModel`, `Field`) in `models.py` for structured data boundaries (`PageSummary`, `PageContent`, `PageListResult`, `CorpusStats`, `ToolSpec`, `ScriptExecutionResult`, `ToolCallRequest`, `LLMResponse`, `TurnTrace`, `AgentRunResult`).
- **Code Formatting & Linting**: Format all Python code with `black` (line length `88`) and lint with `ruff` (`uv run black .` and `uv run ruff check .`).
- **Testing & Repo Compliance (`pytest`)**: Keep unit and integration tests under `tests/` covering Pydantic validation, PDF and synthetic ingestion, in-memory `fastmcp.Client` server tests, Monty sandbox safety tests (`tests/test_sandbox_safety.py`), mocked `LLMBackend` agent/replay tests, chart generation, and repository compliance (`tests/test_repo.py` checking `LICENSE`, `README.md`, `agent.md`, `pyproject.toml`, `.pre-commit-config.yaml`, `.github/workflows/ci.yml`) — all runnable offline with zero live LLM calls.

## GitOps & Security Standards

- **Clean Working Tree & Branching**: Keep the working tree clean before switching tasks. After initial repository bootstrap on `main`, implement every change on a short-lived branch (`feat/...`, `fix/...`, `ci/...`, `docs/...`, `chore/...`) and merge via Pull Request.
- **Conventional Commits**: Every commit message MUST follow `<type>(<optional-scope>): <description>` (allowed types: `feat`, `fix`, `docs`, `style`, `refactor`, `perf`, `test`, `build`, `ci`, `chore`, `revert`).
- **Secret & Data Protection (`pre-commit` + `betterleaks`)**: Never commit `.env` files, API keys, tokens, private keys, or third-party PDFs and SQLite databases under `data/`. Keep `.pre-commit-config.yaml` with `betterleaks` installed and passing before every commit (`pre-commit run --all-files`).

## Reusable Skills Index

Activate the corresponding skill in `.agents/skills/` (or `~/.gemini/config/skills/`) whenever performing these workflows:

- **GitOps & PR workflow**: `git-ops`
- **Secret scanning & pre-commit setup**: `git-precommit-leaks`
- **Python `uv` & `pyproject.toml` packaging**: `python-uv-packaging`
- **Python `black` formatting & `ruff` linting**: `python-quality`
- **Python OOP, Pydantic v2 & `pytest` testing**: `python-oop-testing`
- **GitHub Actions CI/CD & repo compliance checks**: `github-actions-ci`
