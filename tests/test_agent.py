"""Unit tests for MCPAgent, LLM backends, and grading logic."""

import asyncio
import json
from pathlib import Path
from typing import Any

from codemode_demo.agent import (
    MCPAgent,
    OllamaBackend,
    OpenAICompatBackend,
    grade_matches,
)
from codemode_demo.benchmark import (
    build_prompt,
    format_context_bar,
    parse_keywords,
)
from codemode_demo.benchmark import main as benchmark_main
from codemode_demo.codemode_server import create_codemode_server
from codemode_demo.dataset import DocumentStore, generate_synthetic_corpus
from codemode_demo.models import AgentRunResult, LLMResponse, ToolCallRequest, TurnTrace
from codemode_demo.plain_server import create_plain_server


class FakeLLMBackend:
    """Deterministic fake LLM backend returning scripted responses."""

    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self.calls: int = 0

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        idx = self.calls
        self.calls += 1
        return self._responses[idx]


def test_grade_matches_precision_recall() -> None:
    """Verify verbatim page_id scoring for full, partial, and empty ground truth."""
    candidates = ["doc#p001", "doc#p002", "doc#p003"]
    matched, prec, rec = grade_matches(
        "Found hits: doc#p001 and doc#p003", ["doc#p001", "doc#p002"], candidates
    )
    assert matched == ["doc#p001", "doc#p003"]
    assert prec == 0.5
    assert rec == 0.5

    matched_empty, prec_empty, rec_empty = grade_matches(
        "No matches found.", [], candidates
    )
    assert matched_empty == []
    assert prec_empty == 1.0
    assert rec_empty == 1.0


def test_message_formatting_differs_between_ollama_and_openai() -> None:
    """Verify Ollama keeps dict arguments while OpenAI serializes them to JSON."""
    canonical = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "list_pages", "arguments": {"limit": 5}},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "name": "list_pages",
            "content": "{}",
        },
    ]

    ollama_msgs = OllamaBackend._format_messages(canonical)
    assert isinstance(ollama_msgs[1]["tool_calls"][0]["function"]["arguments"], dict)
    assert ollama_msgs[2]["tool_name"] == "list_pages"

    openai_msgs = OpenAICompatBackend._format_messages(canonical)
    assert isinstance(openai_msgs[1]["tool_calls"][0]["function"]["arguments"], str)
    assert openai_msgs[2]["tool_call_id"] == "call_1"


def test_agent_plain_mode_loop(tmp_path: Path) -> None:
    """Verify MCPAgent executes Plain MCP multi-turn loop and tracks tokens."""
    db_path = tmp_path / "plain_agent.db"
    generate_synthetic_corpus(db_path, num_pages=10, seed=42)
    store = DocumentStore(db_path)
    candidates = [p.page_id for p in store.list_pages(offset=0, limit=10).pages]
    expected = [
        p.page_id
        for p in store.find_keyword_hits(["Model Context Protocol"], max_pages=10)
    ]

    backend = FakeLLMBackend(
        [
            LLMResponse(
                tool_calls=[
                    ToolCallRequest(
                        id="c1", name="list_pages", arguments={"offset": 0, "limit": 10}
                    )
                ],
                prompt_tokens=200,
                completion_tokens=20,
            ),
            LLMResponse(
                tool_calls=[
                    ToolCallRequest(
                        id=f"g{i}", name="get_page", arguments={"page_id": pid}
                    )
                    for i, pid in enumerate(candidates)
                ],
                prompt_tokens=500,
                completion_tokens=60,
            ),
            LLMResponse(
                content=f"Matching pages: {', '.join(expected)}",
                prompt_tokens=4500,
                completion_tokens=30,
            ),
        ]
    )

    agent = MCPAgent(backend, mode="plain", model_name="fake-model")
    result = asyncio.run(
        agent.run(
            create_plain_server(db_path),
            "Find MCP pages",
            page_limit=10,
            keyword="Model Context Protocol",
            expected_page_ids=expected,
            candidate_page_ids=candidates,
        )
    )

    assert result.turns == 3
    assert result.mcp_tool_calls == 11
    assert result.total_prompt_tokens == 5200
    assert result.peak_context_tokens == 4500
    assert result.precision == 1.0
    assert result.recall == 1.0


def test_agent_codemode_loop(tmp_path: Path) -> None:
    """Verify MCPAgent executes Code Mode loop and records Monty stats."""
    db_path = tmp_path / "code_agent.db"
    generate_synthetic_corpus(db_path, num_pages=10, seed=42)
    store = DocumentStore(db_path)
    candidates = [p.page_id for p in store.list_pages(offset=0, limit=10).pages]
    expected = [
        p.page_id
        for p in store.find_keyword_hits(["Model Context Protocol"], max_pages=10)
    ]

    script = (
        "pages = list_pages(offset=0, limit=10)['pages']\n"
        "hits = [p['page_id'] for p in pages "
        "if 'model context protocol' in get_page(p['page_id'])['body'].lower()]\n"
        "hits"
    )

    backend = FakeLLMBackend(
        [
            LLMResponse(
                tool_calls=[ToolCallRequest(id="c1", name="list_tools", arguments={})],
                prompt_tokens=180,
                completion_tokens=15,
            ),
            LLMResponse(
                tool_calls=[
                    ToolCallRequest(
                        id="c2", name="run_script", arguments={"code": script}
                    )
                ],
                prompt_tokens=320,
                completion_tokens=55,
            ),
            LLMResponse(
                content=f"Matches: {json.dumps(expected)}",
                prompt_tokens=420,
                completion_tokens=20,
            ),
        ]
    )

    agent = MCPAgent(backend, mode="codemode", model_name="fake-model")
    result = asyncio.run(
        agent.run(
            create_codemode_server(db_path),
            "Find MCP pages",
            page_limit=10,
            keyword="Model Context Protocol",
            expected_page_ids=expected,
            candidate_page_ids=candidates,
        )
    )

    assert result.turns == 3
    assert result.mcp_tool_calls == 2
    assert result.sandbox_tool_calls == 11
    assert result.scripts_run == [script]
    assert result.peak_context_tokens == 420
    assert result.precision == 1.0
    assert result.recall == 1.0


def test_agent_on_turn_callback_fires_in_order(tmp_path: Path) -> None:
    """Verify `on_turn` streams each TurnTrace in order with final flag."""
    db_path = tmp_path / "callback_agent.db"
    generate_synthetic_corpus(db_path, num_pages=5, seed=9)
    store = DocumentStore(db_path)
    candidates = [p.page_id for p in store.list_pages(offset=0, limit=5).pages]
    script = "len(list_pages(offset=0, limit=5)['pages'])"

    backend = FakeLLMBackend(
        [
            LLMResponse(
                tool_calls=[
                    ToolCallRequest(
                        id="c1", name="run_script", arguments={"code": script}
                    )
                ],
                prompt_tokens=150,
                completion_tokens=20,
            ),
            LLMResponse(
                content="Checked 5 pages, none matched.",
                prompt_tokens=210,
                completion_tokens=12,
            ),
        ]
    )

    observed: list[tuple[str, int, bool, int]] = []
    agent = MCPAgent(
        backend,
        mode="codemode",
        model_name="fake-model",
        on_turn=lambda mode, trace, is_final: observed.append(
            (mode, trace.turn, is_final, trace.sandbox_tool_calls)
        ),
    )
    asyncio.run(
        agent.run(
            create_codemode_server(db_path),
            "Count pages",
            page_limit=5,
            keyword="sovereign",
            expected_page_ids=[],
            candidate_page_ids=candidates,
        )
    )

    assert observed == [
        ("codemode", 1, False, 1),
        ("codemode", 2, True, 0),
    ]


def test_format_context_bar_thresholds() -> None:
    """Verify context bar colors and percentages across low, medium, and high usage."""
    low = format_context_bar(1_000, 32_768, width=10)
    assert "[green]" in low
    assert "3.1%" in low

    med = format_context_bar(18_000, 32_768, width=10)
    assert "[yellow]" in med
    assert "54.9%" in med

    high = format_context_bar(28_000, 32_768, width=10)
    assert "[red]" in high
    assert "85.4%" in high


def test_benchmark_replay_renders_saved_report(tmp_path: Path, capsys: Any) -> None:
    """Verify `--replay` renders saved JSON runs without calling an LLM."""
    report_path = tmp_path / "saved.json"
    plain_run = AgentRunResult(
        mode="plain",
        model="fake-model",
        page_limit=20,
        keyword="sovereign",
        turns=2,
        mcp_tool_calls=21,
        total_prompt_tokens=19_000,
        total_completion_tokens=200,
        total_tokens=19_200,
        peak_context_tokens=18_303,
        elapsed_seconds=10.5,
        expected_page_ids=["a#p001"],
        matched_page_ids=["a#p001"],
        precision=1.0,
        recall=1.0,
        traces=[
            TurnTrace(
                turn=1,
                prompt_tokens=500,
                completion_tokens=40,
                mcp_tool_calls=["list_pages"],
            ),
            TurnTrace(turn=2, prompt_tokens=18_303, completion_tokens=160),
        ],
    )
    code_run = AgentRunResult(
        mode="codemode",
        model="fake-model",
        page_limit=20,
        keyword="sovereign",
        turns=2,
        mcp_tool_calls=1,
        sandbox_tool_calls=21,
        total_prompt_tokens=1_784,
        total_completion_tokens=313,
        total_tokens=2_097,
        peak_context_tokens=1_054,
        elapsed_seconds=2.1,
        scripts_run=["hits = []\nhits"],
        expected_page_ids=["a#p001"],
        matched_page_ids=["a#p001"],
        precision=1.0,
        recall=1.0,
        traces=[
            TurnTrace(
                turn=1,
                prompt_tokens=730,
                completion_tokens=102,
                mcp_tool_calls=["run_script"],
                sandbox_tool_calls=21,
            ),
            TurnTrace(turn=2, prompt_tokens=1_054, completion_tokens=211),
        ],
    )
    payload = {
        "config": {
            "db": "data/docs.db",
            "source_kind": "pdf",
            "model": "fake-model",
            "provider": "ollama",
            "num_ctx": 32768,
            "keyword": "sovereign",
            "page_limits": [20],
        },
        "results": [plain_run.model_dump(), code_run.model_dump()],
    }
    report_path.write_text(json.dumps(payload), encoding="utf-8")

    benchmark_main(["--replay", str(report_path)])
    captured = capsys.readouterr().out
    assert "[plain]" in captured
    assert "[codemode]" in captured
    assert "Context Window Usage (limit: 32,768 tokens)" in captured
    assert "Context window" in captured
    assert "55.9% of 32,768" in captured
    assert "3.2% of 32,768" in captured


def test_parse_keywords_and_multi_term_prompt() -> None:
    """Verify comma-separated bilingual keywords parse and render cleanly."""
    terms = parse_keywords("sovereign, souverain , souveraine, ")
    assert terms == ["sovereign", "souverain", "souveraine"]

    prompt = build_prompt(10, terms)
    assert "first 10 pages" in prompt
    assert "ANY of these terms" in prompt
    assert "'sovereign', 'souverain', 'souveraine'" in prompt
