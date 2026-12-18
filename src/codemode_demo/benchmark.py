"""Side-by-side CLI benchmark comparing Plain MCP vs. Code Mode MCP."""

from __future__ import annotations

import argparse
import asyncio
import json
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table

from codemode_demo.agent import LLMBackend, MCPAgent, OllamaBackend, OpenAICompatBackend
from codemode_demo.codemode_server import create_codemode_server
from codemode_demo.dataset import DEFAULT_PDF_DB, DocumentStore
from codemode_demo.models import AgentRunResult, TurnTrace
from codemode_demo.plain_server import create_plain_server

DEFAULT_MODEL = "qwen3.5:4b-mtp-q4_K_M"


def parse_keywords(raw: str) -> list[str]:
    """Split a comma-separated keyword string into cleaned non-empty terms."""
    terms = [part.strip() for part in raw.split(",") if part.strip()]
    if not terms:
        raise ValueError("At least one non-empty keyword is required.")
    return terms


def build_prompt(limit: int, keywords: list[str] | str) -> str:
    """Build the identical user task prompt used for both Plain and Code Mode."""
    terms = parse_keywords(keywords) if isinstance(keywords, str) else keywords
    if len(terms) == 1:
        criteria = f"mentions '{terms[0]}' (case-insensitive)"
    else:
        quoted = ", ".join(f"'{t}'" for t in terms)
        criteria = f"mentions ANY of these terms (case-insensitive): {quoted}"
    return (
        f"Inspect ONLY the first {limit} pages (offset 0, limit {limit}) in the "
        f"document database. Find every page whose body text {criteria}. "
        f"Return a concise list containing every matching page_id verbatim and "
        f"a short excerpt."
    )


def _pct_delta(baseline: float, candidate: float) -> str:
    """Format percentage reduction from `baseline` to `candidate`."""
    if baseline <= 0:
        return "n/a"
    diff = ((baseline - candidate) / baseline) * 100.0
    sign = "-" if diff >= 0 else "+"
    return f"{sign}{abs(diff):.1f}%"


def format_context_bar(tokens: int, num_ctx: int, width: int = 16) -> str:
    """Render a color-coded progress bar showing context window utilization."""
    if num_ctx <= 0:
        return f"{tokens:,} tok"
    pct = (tokens / num_ctx) * 100.0
    filled = min(width, max(1, round((tokens / num_ctx) * width))) if tokens > 0 else 0
    color = "red" if pct >= 75.0 else "yellow" if pct >= 40.0 else "green"
    bar = f"{'█' * filled}{'░' * (width - filled)}"
    return f"[{color}]{bar}[/{color}] {tokens:>6,}/{num_ctx:,} ({pct:5.1f}%)"


def _render_slice_table(
    console: Console,
    page_limit: int,
    runs: list[AgentRunResult],
    *,
    num_ctx: int = 32768,
) -> None:
    """Render a side-by-side comparison table for one page-limit slice."""
    by_mode = {r.mode: r for r in runs}
    plain = by_mode.get("plain")
    code = by_mode.get("codemode")

    table = Table(title=f"Benchmark Comparison — First {page_limit} Pages")
    table.add_column("Metric", style="bold cyan")
    if plain:
        table.add_column("Mode A: Plain MCP", justify="right")
    if code:
        table.add_column("Mode B: Code Mode (Monty)", justify="right")
    if plain and code:
        table.add_column("Delta / Savings", justify="right", style="bold green")

    def add_metric(
        label: str,
        p_val: str | None,
        c_val: str | None,
        delta: str | None = None,
    ) -> None:
        row = [label]
        if plain:
            row.append(p_val or "—")
        if code:
            row.append(c_val or "—")
        if plain and code:
            row.append(delta or "—")
        table.add_row(*row)

    def _ctx_pct(tokens: int) -> str:
        if num_ctx <= 0:
            return "n/a"
        return f"{(tokens / num_ctx) * 100.0:.1f}% of {num_ctx:,}"

    add_metric(
        "Peak context tokens",
        f"{plain.peak_context_tokens:,}" if plain else None,
        f"{code.peak_context_tokens:,}" if code else None,
        (
            _pct_delta(plain.peak_context_tokens, code.peak_context_tokens)
            if plain and code
            else None
        ),
    )
    add_metric(
        "Context window used",
        _ctx_pct(plain.peak_context_tokens) if plain else None,
        _ctx_pct(code.peak_context_tokens) if code else None,
        (
            _pct_delta(plain.peak_context_tokens, code.peak_context_tokens)
            if plain and code
            else None
        ),
    )
    add_metric(
        "Total prompt tokens",
        f"{plain.total_prompt_tokens:,}" if plain else None,
        f"{code.total_prompt_tokens:,}" if code else None,
        (
            _pct_delta(plain.total_prompt_tokens, code.total_prompt_tokens)
            if plain and code
            else None
        ),
    )
    add_metric(
        "Total tokens (prompt + completion)",
        f"{plain.total_tokens:,}" if plain else None,
        f"{code.total_tokens:,}" if code else None,
        _pct_delta(plain.total_tokens, code.total_tokens) if plain and code else None,
    )
    add_metric(
        "LLM turns",
        str(plain.turns) if plain else None,
        str(code.turns) if code else None,
        _pct_delta(plain.turns, code.turns) if plain and code else None,
    )
    add_metric(
        "MCP tool calls",
        str(plain.mcp_tool_calls) if plain else None,
        (
            f"{code.mcp_tool_calls} (+{code.sandbox_tool_calls} in Monty)"
            if code
            else None
        ),
        (
            _pct_delta(plain.mcp_tool_calls, code.mcp_tool_calls)
            if plain and code
            else None
        ),
    )
    add_metric(
        "Elapsed time (s)",
        f"{plain.elapsed_seconds:.2f}s" if plain else None,
        f"{code.elapsed_seconds:.2f}s" if code else None,
        (
            _pct_delta(plain.elapsed_seconds, code.elapsed_seconds)
            if plain and code
            else None
        ),
    )
    add_metric(
        "Recall / Precision",
        (
            f"{plain.recall:.0%} / {plain.precision:.0%} "
            f"({len(plain.matched_page_ids)}/{len(plain.expected_page_ids)})"
            if plain
            else None
        ),
        (
            f"{code.recall:.0%} / {code.precision:.0%} "
            f"({len(code.matched_page_ids)}/{len(code.expected_page_ids)})"
            if code
            else None
        ),
    )

    console.print(table)

    ctx_lines: list[str] = []
    if plain:
        ctx_lines.append(
            f"[bold yellow]Plain MCP:[/bold yellow] "
            f"{format_context_bar(plain.peak_context_tokens, num_ctx, width=32)}"
        )
    if code:
        ctx_lines.append(
            f"[bold cyan]Code Mode:[/bold cyan] "
            f"{format_context_bar(code.peak_context_tokens, num_ctx, width=32)}"
        )
    if ctx_lines:
        console.print(
            Panel(
                "\n".join(ctx_lines),
                title=f"Context Window Usage (limit: {num_ctx:,} tokens)",
                border_style="magenta",
            )
        )

    for run in runs:
        if run.error:
            console.print(f"[red][{run.mode}] Error:[/red] {run.error}")
        elif run.hit_max_turns:
            console.print(
                f"[yellow][{run.mode}] Reached max_turns ({run.turns}) "
                "before finishing.[/yellow]"
            )

    if code and code.scripts_run:
        for idx, script in enumerate(code.scripts_run, start=1):
            syntax = Syntax(
                script.strip(), "python", theme="monokai", line_numbers=True
            )
            console.print(
                Panel(
                    syntax,
                    title=f"Code Mode Script #{idx} ({page_limit} pages)",
                    border_style="cyan",
                )
            )


def _format_tool_summary(tool_names: list[str], sandbox_calls: int) -> str:
    """Summarize repeated tool calls cleanly for live terminal streaming."""
    if not tool_names:
        return "none"
    counts = Counter(tool_names)
    parts: list[str] = []
    for name, count in counts.items():
        if name == "run_script" and sandbox_calls > 0:
            prefix = f"{count}x " if count > 1 else ""
            parts.append(f"{prefix}run_script ({sandbox_calls} calls inside Monty)")
        elif count > 1:
            parts.append(f"{count}x {name}")
        else:
            parts.append(name)
    return ", ".join(parts)


def run_benchmark(
    *,
    db_path: Path,
    backend: LLMBackend,
    model_name: str,
    page_limits: list[int],
    modes: list[Literal["plain", "codemode"]],
    keyword: str | list[str],
    max_turns: int,
    on_mode_start: Callable[[Literal["plain", "codemode"], int], None] | None = None,
    on_turn: (
        Callable[[Literal["plain", "codemode"], TurnTrace, bool], None] | None
    ) = None,
    on_mode_done: Callable[[AgentRunResult], None] | None = None,
) -> list[AgentRunResult]:
    """Execute benchmark runs sequentially across `page_limits` and `modes`."""
    store = DocumentStore(db_path)
    kw_list = parse_keywords(keyword) if isinstance(keyword, str) else list(keyword)
    kw_label = ", ".join(kw_list)

    async def _run_all() -> list[AgentRunResult]:
        results: list[AgentRunResult] = []
        for limit in page_limits:
            expected = [
                p.page_id for p in store.find_keyword_hits(kw_list, max_pages=limit)
            ]
            candidates: list[str] = []
            offset = 0
            while offset < limit:
                batch_limit = min(200, limit - offset)
                batch = store.list_pages(offset=offset, limit=batch_limit)
                candidates.extend(p.page_id for p in batch.pages)
                if not batch.has_more:
                    break
                offset += batch_limit
            prompt = build_prompt(limit, kw_list)

            for mode in modes:
                if on_mode_start is not None:
                    on_mode_start(mode, limit)
                server = (
                    create_plain_server(db_path)
                    if mode == "plain"
                    else create_codemode_server(db_path)
                )
                agent = MCPAgent(
                    backend,
                    mode=mode,
                    model_name=model_name,
                    max_turns=max_turns,
                    on_turn=on_turn,
                )
                run_result = await agent.run(
                    server,
                    prompt,
                    page_limit=limit,
                    keyword=kw_label,
                    expected_page_ids=expected,
                    candidate_page_ids=candidates,
                )
                results.append(run_result)
                if on_mode_done is not None:
                    on_mode_done(run_result)
        return results

    return asyncio.run(_run_all())


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for running Plain MCP vs. Code Mode MCP benchmarks."""
    parser = argparse.ArgumentParser(
        description="Benchmark Plain MCP vs. Code Mode MCP (Pydantic Monty)."
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=DEFAULT_PDF_DB,
        help="Path to SQLite DB created by `codemode-ingest` (default: data/docs.db).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help=f"Model name (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--provider",
        choices=["ollama", "openai"],
        default="ollama",
        help="LLM backend provider (default: ollama).",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=None,
        help="Optional custom base URL (for OpenAI-compatible endpoints or Ollama).",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="Optional API key for OpenAI-compatible endpoints.",
    )
    parser.add_argument(
        "--num-ctx",
        type=int,
        default=32768,
        help="Context window size passed to Ollama (default: 32768).",
    )
    parser.add_argument(
        "--think",
        action="store_true",
        help="Enable model thinking/reasoning tokens in Ollama (disabled by default).",
    )
    parser.add_argument(
        "--pages",
        type=str,
        default="20",
        help="Comma-separated page slice limits to benchmark (e.g. '10,20,50').",
    )
    parser.add_argument(
        "--modes",
        type=str,
        default="plain,codemode",
        help="Comma-separated modes to run: plain,codemode.",
    )
    parser.add_argument(
        "--keyword",
        type=str,
        default=None,
        help=(
            "Case-insensitive keyword(s), comma-separated "
            "(e.g. 'sovereign,souverain,souveraine')."
        ),
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=45,
        help="Maximum LLM turns per mode (default: 45).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional JSON output path for benchmark telemetry.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress live turn-by-turn streaming lines.",
    )
    parser.add_argument(
        "--replay",
        type=Path,
        default=None,
        help="Replay a saved benchmark JSON file without calling an LLM.",
    )

    args = parser.parse_args(argv)
    console = Console()

    def _make_stream_callbacks(num_ctx: int, quiet: bool) -> tuple[
        Callable[[Literal["plain", "codemode"], int], None],
        Callable[[Literal["plain", "codemode"], TurnTrace, bool], None],
        Callable[[AgentRunResult], None],
    ]:
        def _on_mode_start(mode: Literal["plain", "codemode"], limit: int) -> None:
            if quiet:
                return
            label = "Plain MCP" if mode == "plain" else "Code Mode"
            color = "yellow" if mode == "plain" else "cyan"
            console.print(
                f"\n[{color}]▶ [{label}][/{color}] Scanning first {limit} pages..."
            )
            console.file.flush()

        def _on_turn(
            mode: Literal["plain", "codemode"], trace: TurnTrace, is_final: bool
        ) -> None:
            if quiet:
                return
            tag = escape(f"[{mode}]".ljust(10))
            ctx_bar = format_context_bar(trace.prompt_tokens, num_ctx, width=16)
            if is_final:
                detail = "[green]✓ final answer[/green]"
            else:
                summary = _format_tool_summary(
                    trace.mcp_tool_calls, trace.sandbox_tool_calls
                )
                detail = f"tools: {summary}"
            console.print(
                f"  [dim]{tag}[/dim] turn {trace.turn:>2} | "
                f"ctx: {ctx_bar} | "
                f"out: {trace.completion_tokens:>4,} tok | {detail}"
            )
            console.file.flush()

        def _on_mode_done(result: AgentRunResult) -> None:
            if quiet:
                return
            if result.error:
                console.print(f"  [red]✗ Failed:[/red] {result.error}")
            else:
                pct = (
                    (result.peak_context_tokens / num_ctx) * 100.0
                    if num_ctx > 0
                    else 0.0
                )
                console.print(
                    f"  [bold green]✓ Done in {result.elapsed_seconds:.2f}s"
                    f"[/bold green] "
                    f"| peak context: {result.peak_context_tokens:,} / "
                    f"{num_ctx:,} ({pct:.1f}%) "
                    f"| recall: {result.recall:.0%} "
                    f"({len(result.matched_page_ids)}/{len(result.expected_page_ids)})"
                )
            console.file.flush()

        return _on_mode_start, _on_turn, _on_mode_done

    if args.replay is not None:
        if not args.replay.exists():
            parser.error(f"Replay file not found: {args.replay}")
        payload = json.loads(args.replay.read_text(encoding="utf-8"))
        cfg = payload.get("config", {})
        replay_num_ctx = int(cfg.get("num_ctx", args.num_ctx))
        replay_limits = [int(x) for x in cfg.get("page_limits", [])]
        results = [AgentRunResult.model_validate(r) for r in payload.get("results", [])]
        if not replay_limits:
            replay_limits = sorted({r.page_limit for r in results})

        console.print(
            Panel(
                f"[bold]Model:[/bold] {cfg.get('model', 'unknown')} "
                f"({cfg.get('provider', 'ollama')})   "
                f"[bold]DB:[/bold] {cfg.get('db', 'n/a')} "
                f"({cfg.get('source_kind', 'n/a')})\n"
                f"[bold]Keyword:[/bold] '{cfg.get('keyword', '')}'   "
                f"[bold]Slices:[/bold] {replay_limits}   "
                f"[bold]num_ctx:[/bold] {replay_num_ctx:,}   "
                f"[bold]mode:[/bold] replay",
                title="MCP vs. Code Mode Benchmark (Replay)",
                border_style="blue",
            )
        )
        on_start, on_turn, on_done = _make_stream_callbacks(replay_num_ctx, args.quiet)
        for result in results:
            on_start(result.mode, result.page_limit)
            for idx, trace in enumerate(result.traces):
                is_final = idx == len(result.traces) - 1 and not trace.mcp_tool_calls
                on_turn(result.mode, trace, is_final)
            on_done(result)
        for limit in replay_limits:
            slice_runs = [r for r in results if r.page_limit == limit]
            _render_slice_table(console, limit, slice_runs, num_ctx=replay_num_ctx)
        return

    if not args.db.exists():
        parser.error(f"Database not found: {args.db}. Run `codemode-ingest` first.")

    store = DocumentStore(args.db)
    stats = store.get_stats()
    keyword = args.keyword or (
        "sovereign" if stats.source_kind == "pdf" else "Model Context Protocol"
    )
    page_limits = [int(part.strip()) for part in args.pages.split(",") if part.strip()]
    modes: list[Literal["plain", "codemode"]] = []
    for part in args.modes.split(","):
        cleaned = part.strip().lower()
        if cleaned in ("plain", "codemode"):
            modes.append(cleaned)  # type: ignore[arg-type]
        elif cleaned:
            parser.error(f"Unknown mode '{cleaned}'. Expected 'plain' or 'codemode'.")

    backend: LLMBackend
    if args.provider == "ollama":
        backend = OllamaBackend(
            args.model,
            num_ctx=args.num_ctx,
            think=args.think,
            host=args.base_url,
        )
    else:
        backend = OpenAICompatBackend(
            args.model,
            base_url=args.base_url,
            api_key=args.api_key,
        )

    console.print(
        Panel(
            f"[bold]Model:[/bold] {args.model} ({args.provider})   "
            f"[bold]DB:[/bold] {args.db} "
            f"({stats.page_count} pages, {stats.source_kind})\n"
            f"[bold]Keyword:[/bold] '{keyword}'   "
            f"[bold]Slices:[/bold] {page_limits}   "
            f"[bold]num_ctx:[/bold] {args.num_ctx:,}   "
            f"[bold]think:[/bold] {args.think}",
            title="MCP vs. Code Mode Benchmark",
            border_style="blue",
        )
    )

    on_start, on_turn, on_done = _make_stream_callbacks(args.num_ctx, args.quiet)

    results = run_benchmark(
        db_path=args.db,
        backend=backend,
        model_name=args.model,
        page_limits=page_limits,
        modes=modes,
        keyword=keyword,
        max_turns=args.max_turns,
        on_mode_start=on_start,
        on_turn=on_turn,
        on_mode_done=on_done,
    )

    for limit in page_limits:
        slice_runs = [r for r in results if r.page_limit == limit]
        _render_slice_table(console, limit, slice_runs, num_ctx=args.num_ctx)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": {
                "db": str(args.db),
                "source_kind": stats.source_kind,
                "model": args.model,
                "provider": args.provider,
                "num_ctx": args.num_ctx,
                "think": args.think,
                "keyword": keyword,
                "page_limits": page_limits,
                "modes": modes,
            },
            "results": [r.model_dump() for r in results],
        }
        args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        console.print(f"[green]Saved benchmark report to[/green] {args.out}")


if __name__ == "__main__":
    main()
