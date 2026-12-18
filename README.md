<div align="center">

# mcp-code-mode-demo

**Plain MCP vs. Code Mode MCP (Pydantic Monty) — Local Ollama Benchmark & Demo**

[![CI](https://github.com/hadil-BESBES/mcp-code-mode-demo/actions/workflows/ci.yml/badge.svg)](https://github.com/hadil-BESBES/mcp-code-mode-demo/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![MCP](https://img.shields.io/badge/MCP-FastMCP-111827?logo=modelcontextprotocol&logoColor=white)](https://modelcontextprotocol.io/)
[![Pydantic Monty](https://img.shields.io/badge/Sandbox-Pydantic%20Monty-E92063?logo=pydantic&logoColor=white)](https://github.com/pydantic/monty)
[![Ollama](https://img.shields.io/badge/Local%20LLM-Ollama-000000?logo=ollama&logoColor=white)](https://ollama.com/)
[![uv](https://img.shields.io/badge/Package-uv-DE5FE9?logo=uv&logoColor=white)](https://docs.astral.sh/uv/)
[![License: MIT](https://img.shields.io/badge/License-MIT-22C55E)](LICENSE)

[Why Code Mode](#why-code-mode) • [Dataset](#dataset--shared-read-layer) • [Benchmark](#live-local-scaling-benchmark) • [Pydantic Monty](#why-pydantic-monty-instead-of-exec-or-docker) • [Quick Start](#quickstart) • [MCP Clients](#connect-to-claude-desktop-cursor-or-any-mcp-client) • [Project Structure](#project-structure) • [Quality & CI](#development--ci-checks)

</div>

> Companion repository for the LinkedIn series **TIL with Hadil** on making MCP servers context-efficient, fast, and reliable — running **100% locally and free on Ollama** (with optional OpenAI-compatible BYOK support).

---

## Why Code Mode?

When an agent uses **Plain MCP** tools to scan many documents (for example, checking which pages in a 25-PDF AI corpus mention specific keywords), every `get_page()` response dumps the full document text straight into the LLM's context window. Context grows linearly with page count, local inference slows down, and recall degrades as the prompt fills up.

**Code Mode** flips the flow: instead of exposing raw per-page tools directly to the LLM, the MCP gateway exposes `list_tools()` and `run_script(code)`. The model writes one short Python script that loops over pages **inside Pydantic Monty's Rust sandbox**, filters in memory, and returns only the matching `page_id`s and short excerpts.

![Plain MCP vs. Code Mode MCP Architecture](results/architecture.jpg)

---

## Dataset & Shared Read Layer

- **Where the data comes from:** The live benchmark uses **25 real 2026 AI PDFs** (~240 MB of English and French industry reports, research papers, and market briefs) kept locally in `data/pdf/` (gitignored so third-party documents never enter Git).
- **One-time ingestion ([`dataset.py`](src/codemode_demo/dataset.py)):** Running `uv run codemode-ingest --pdf-dir data/pdf --db data/docs.db` extracts text page-by-page with `pymupdf` into SQLite (`data/docs.db`), normalizes whitespace, drops blank/cover pages (<80 chars), and interleaves pages round-robin across all 25 PDFs → **1,236 indexed pages** (~688K estimated tokens) so even the first 10–40 pages span all 25 documents.
- **Shared read layer (identical for both modes):** Both [`plain_server.py`](src/codemode_demo/plain_server.py) and [`codemode_server.py`](src/codemode_demo/codemode_server.py) wrap the exact same [`DocumentTools`](src/codemode_demo/tools.py) class (`list_pages` metadata-only + `get_page` full body) with no hidden SQL or full-text search shortcut.
- **Zero-download synthetic fallback:** Anyone cloning the repo without the PDFs can run `uv run codemode-ingest --synthetic` to generate **300 deterministic engineering pages** locally into `data/synthetic.db`.

---

## Live Local Scaling Benchmark

![Plain MCP vs. Code Mode Scaling](results/scaling_chart.png)

Measured locally on **Ollama (`qwen3.5:4b-mtp-q4_K_M`, `num_ctx=49,152`, `think=False`)** scanning `data/docs.db` for **`sovereign, souverain, souveraine`**:

| Pages | Peak Context (Plain → Code Mode) | Context Used (`49K`) | Latency | Recall |
| :---: | :---: | :---: | :---: | :---: |
| **10** | `10,223` → **`1,090`** (`-89%`) | 20.8% → **2.2%** | 86.8s → **19.2s** | 100% → **100%** |
| **20** | `18,328` → **`1,271`** (`-93%`) | 37.3% → **2.6%** | 162.4s → **24.1s** | 75% → **100%** |
| **40** | `27,884` → **`1,379`** (`-95%`) | 56.7% → **2.8%** | 281.1s → **38.5s** | 60% → **100%** |

<details>
<summary>Full telemetry breakdown (total tokens, MCP vs. Monty calls, precision)</summary>

| Pages | Mode | Total Tokens | MCP Calls | Precision | Matched / Expected |
| :---: | :--- | ---: | ---: | :---: | :---: |
| **10** | Plain MCP | 12,978 | 11 | 100% | 2 / 2 |
| **10** | Code Mode (Monty) | 2,158 | 1 (+11 in Monty) | 100% | 2 / 2 |
| **20** | Plain MCP | 22,693 | 21 | 100% | 3 / 4 |
| **20** | Code Mode (Monty) | 2,420 | 1 (+21 in Monty) | 100% | 4 / 4 |
| **40** | Plain MCP | 68,278 | 31 | 100% | 3 / 5 |
| **40** | Code Mode (Monty) | 2,713 | 1 (+41 in Monty) | 100% | 5 / 5 |

</details>

### Key Takeaways

1. **Flat vs. Linear Context Growth:** Plain MCP grew from **10,223 → 27,884** peak tokens (`56.7%` of context, stopping after 30 pages), while Code Mode stayed nearly flat at **1,090 → 1,379** peak tokens (**95.1% smaller** at 40 pages).
2. **Recall Under Context Pressure:** As Plain MCP's context filled up on a 4B local model, recall dropped from **100% → 75% → 60%**. Code Mode scanned every page deterministically inside Monty and kept **100% recall & 100% precision** across all slices.
3. **7.3× Faster at 40 Pages:** Code Mode finished in **38.46s** vs. **281.05s** (~4m41s) for Plain MCP (**-86.3%** latency).

### Exact Python Script Written by `qwen3.5:4b-mtp-q4_K_M` (40-Page Run)

```python
pages = list_pages(offset=0, limit=40)["pages"]
hits = []
for p in pages:
    body = get_page(p["page_id"])["body"]
    if any(term.lower() in body.lower() for term in ["sovereign", "souverain", "souveraine"]):
        body_lower = body.lower()
        for term in ["sovereign", "souverain", "souveraine"]:
            if term.lower() in body_lower:
                idx = body_lower.find(term.lower())
                start = max(0, idx - 50)
                end = min(len(body), idx + len(term) + 50)
                excerpt = body[start:end]
                hits.append({"page_id": p["page_id"], "excerpt": excerpt})
                break

seen_pages = set()
unique_hits = []
for h in hits:
    if h["page_id"] not in seen_pages:
        seen_pages.add(h["page_id"])
        unique_hits.append(h)

unique_hits.sort(key=lambda x: x["page_id"])
return unique_hits
```

> **Engineering Nuance:** Plain MCP lets the LLM read every page semantically, whereas Code Mode executes deterministic Python filtering inside Monty. In production, use Code Mode to **cheaply batch, filter, and narrow large corpora down to a shortlist**, reserving the LLM's context window for synthesis and reasoning.

---

## Why Pydantic Monty (Instead of `exec()` or Docker)?

| Approach | Startup Speed | Isolation | Exposing MCP Host Functions |
| :--- | :--- | :--- | :--- |
| Raw `exec()` | Instant | Unsafe (easy sandbox escapes) | Trivial |
| Docker / MicroVM | Heavy (100ms–2s+) | Strong OS isolation | Extra IPC/HTTP bridge |
| **Pydantic Monty** | **Sub-millisecond** | **Rust interpreter sandbox + `ResourceLimits`** | **Native `external_lookup` callbacks** |

[`MontyCodeRunner`](src/codemode_demo/codemode_server.py) enforces strict `ResourceLimits` (`max_feed_duration_secs`, `max_memory`, `max_recursion_depth`, `max_suspensions`) and is verified offline in [`tests/test_sandbox_safety.py`](tests/test_sandbox_safety.py) against `os` imports, `open('/etc/passwd')`, infinite loops, and memory bombs.

---

## Quickstart

### 0. Prerequisites
- Python `>= 3.11` and [`uv`](https://docs.astral.sh/uv/)
- Optional for live runs: [Ollama](https://ollama.com/) (`ollama pull qwen3.5:4b-mtp-q4_K_M`) or any OpenAI-compatible API key

```bash
git clone https://github.com/hadil-BESBES/mcp-code-mode-demo.git
cd mcp-code-mode-demo
uv sync
```

### 1. Instant Zero-LLM Replay (Watch Live Context Window Bars)

```bash
uv run codemode-bench --replay results/scaling.json
```

### 2. Run on the Built-In Synthetic Corpus (Zero Downloads)

```bash
# Generates 300 deterministic engineering pages in data/synthetic.db
uv run codemode-ingest --synthetic

# Compare Plain MCP vs. Code Mode live on the first 10 pages
uv run codemode-bench --db data/synthetic.db --pages 10
```

### 3. Run on Your Own PDF Folder

```bash
uv run codemode-ingest --pdf-dir /path/to/your/pdfs --db data/docs.db
uv run codemode-bench --db data/docs.db --pages 10 --keyword "sovereign,souverain,souveraine"
```

### 4. Scaling Sweep & Chart Generation

```bash
uv run codemode-bench --db data/docs.db --num-ctx 49152 --pages 10,20,40 --keyword "sovereign,souverain,souveraine" --out results/scaling.json
uv run codemode-chart results/scaling.json --out results/scaling_chart.png --svg results/scaling_chart.svg
```

### 5. Use with OpenAI-Compatible Endpoints (BYOK)

```bash
export OPENAI_API_KEY="your-key"
export OPENAI_BASE_URL="https://api.openai.com/v1"  # optional
uv run codemode-bench --provider openai --model gpt-4o-mini --db data/synthetic.db --pages 20
```

---

## Connect to Claude Desktop, Cursor, or Any MCP Client

Point your MCP client at either server over stdio (using `uv run`):

```json
{
  "mcpServers": {
    "docs-plain": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/mcp-code-mode-demo", "codemode-plain-server", "--db", "data/synthetic.db"]
    },
    "docs-codemode": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/mcp-code-mode-demo", "codemode-server", "--db", "data/synthetic.db"]
    }
  }
}
```

---

## Project Structure

```text
├── agent.md                  # Repository engineering standards & agent guidelines
├── pyproject.toml            # uv dependencies, Ruff/Black config, CLI scripts
├── .pre-commit-config.yaml   # Hygiene hooks + betterleaks secret scanning
├── .github/workflows/ci.yml  # GitHub Actions CI (compliance, lint, secret scan, pytest)
├── src/codemode_demo/
│   ├── models.py             # Pydantic v2 schemas & telemetry models
│   ├── dataset.py            # SQLite DocumentStore, PyMuPDF ingester, synthetic generator
│   ├── tools.py              # Shared DocumentTools facade (identical for both servers)
│   ├── plain_server.py       # Mode A: Plain FastMCP server
│   ├── codemode_server.py    # Mode B: Code Mode FastMCP gateway + MontyCodeRunner
│   ├── agent.py              # Async MCPAgent, OllamaBackend, OpenAICompatBackend
│   ├── benchmark.py          # Live streaming CLI benchmark & --replay viewer
│   └── chart.py              # Dual-panel SVG/PNG scaling chart generator
├── results/                  # Architecture graphic (JPG), scaling report (JSON), & charts (PNG/SVG)
└── tests/                    # Offline pytest suite (dataset, servers, Monty safety, agent, repo)
```

---

## Development & CI Checks

See [`agent.md`](agent.md) for architecture and GitOps conventions. Run all local checks before committing:

```bash
uv run black --check .
uv run ruff check .
uv run pytest -v
betterleaks dir . -v
```

Licensed under the [MIT License](LICENSE).
