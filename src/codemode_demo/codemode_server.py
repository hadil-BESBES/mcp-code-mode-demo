"""Mode B: Code Mode MCP gateway backed by Pydantic Monty's Python sandbox."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import pydantic_monty
from fastmcp import FastMCP
from pydantic_monty import (
    CollectString,
    MontyCrashedError,
    MontyError,
    MontyRuntimeError,
    MontySyntaxError,
    ResourceLimits,
)

from codemode_demo.dataset import DEFAULT_PDF_DB, DocumentStore
from codemode_demo.models import ScriptExecutionResult, ToolSpec
from codemode_demo.tools import DocumentTools

DEFAULT_LIMITS: ResourceLimits = {
    "max_feed_duration_secs": 30.0,
    "max_memory": 100_000_000,
    "max_recursion_depth": 500,
    "max_suspensions": 5000,
}

TOOL_SPECS: list[ToolSpec] = [
    ToolSpec(
        name="get_corpus_info",
        signature="get_corpus_info() -> dict",
        description="Return corpus-wide counts and estimated token size.",
        returns=(
            "dict with keys: source_kind, document_count, page_count, "
            "total_chars, est_tokens, db_path"
        ),
    ),
    ToolSpec(
        name="list_pages",
        signature="list_pages(offset: int = 0, limit: int = 20) -> dict",
        description="List paginated page metadata without body text (limit <= 200).",
        returns=(
            "dict with keys: total (int), offset (int), limit (int), "
            "has_more (bool), pages (list[dict] with page_id, source, "
            "page_number, title, char_count)"
        ),
    ),
    ToolSpec(
        name="get_page",
        signature="get_page(page_id: str) -> dict",
        description="Fetch full metadata and body text for one page_id.",
        returns=(
            "dict with keys: page_id, source, page_number, title, char_count, body"
        ),
    ),
]


def _json_safe(value: Any) -> Any:
    """Normalize Monty return values (e.g. sets or tuples) into JSON primitives."""
    if value is None:
        return None
    return json.loads(json.dumps(value, default=str))


class MontyCodeRunner:
    """Executes LLM-written Python scripts in a Monty sandbox with host callbacks."""

    def __init__(
        self,
        tools: DocumentTools,
        limits: ResourceLimits | None = None,
    ) -> None:
        self.tools = tools
        self.limits: ResourceLimits = (
            dict(DEFAULT_LIMITS) if limits is None else dict(limits)
        )

    def run(self, code: str) -> ScriptExecutionResult:
        """Run `code` inside Monty with `DocumentTools` exposed as host functions."""
        calls_made = 0

        def get_corpus_info() -> dict[str, Any]:
            nonlocal calls_made
            calls_made += 1
            return self.tools.get_corpus_info()

        def list_pages(offset: int = 0, limit: int = 20) -> dict[str, Any]:
            nonlocal calls_made
            calls_made += 1
            return self.tools.list_pages(offset=offset, limit=limit)

        def get_page(page_id: str) -> dict[str, Any]:
            nonlocal calls_made
            calls_made += 1
            return self.tools.get_page(page_id=page_id)

        host_functions = {
            "get_corpus_info": get_corpus_info,
            "list_pages": list_pages,
            "get_page": get_page,
        }
        printer = CollectString()

        try:
            with pydantic_monty.Monty() as pool:
                with pool.checkout(limits=self.limits) as session:
                    raw_result = session.feed_run(
                        code,
                        external_lookup=host_functions,
                        print_callback=printer,
                    )
            return ScriptExecutionResult(
                ok=True,
                result=_json_safe(raw_result),
                stdout=printer.output,
                tool_calls_made=calls_made,
            )
        except (
            MontySyntaxError,
            MontyRuntimeError,
            MontyCrashedError,
            MontyError,
        ) as exc:
            return ScriptExecutionResult(
                ok=False,
                stdout=printer.output,
                tool_calls_made=calls_made,
                error=f"{type(exc).__name__}: {exc}",
            )


def create_codemode_server(
    db_path: Path | str,
    limits: ResourceLimits | None = None,
) -> FastMCP:
    """Build a Code Mode FastMCP server exposing only `list_tools` and `run_script`."""
    runner = MontyCodeRunner(DocumentTools(DocumentStore(db_path)), limits=limits)
    mcp = FastMCP(
        "codemode-docs-mcp",
        instructions=(
            "Code Mode MCP gateway. Call list_tools() first to inspect available "
            "Python host functions, then call run_script(code) to batch fetches and "
            "filter data in memory so raw page text never floods your context window."
        ),
    )

    @mcp.tool
    def list_tools() -> list[dict[str, str]]:
        """List host Python functions available inside `run_script`."""
        return [spec.model_dump() for spec in TOOL_SPECS]

    @mcp.tool
    def run_script(code: str) -> dict[str, Any]:
        """Execute a Python script inside the Monty sandbox and return its result.

        Inside `code`, call these host functions directly (no imports; never call
        `run_script` inside `code`):
        - get_corpus_info() -> {"page_count": int, ...}
        - list_pages(offset=0, limit=20) -> {"total": int, "has_more": bool,
          "pages": [{"page_id": str, "title": str, ...}]}  # metadata only, no body
        - get_page(page_id: str) -> {"page_id": str, "title": str, "body": str, ...}

        Example `code`:
            pages = list_pages(offset=0, limit=20)["pages"]
            hits = []
            for p in pages:
                body = get_page(p["page_id"])["body"]
                if "term" in body.lower():
                    hits.append({"page_id": p["page_id"], "excerpt": body[:200]})
            hits
        """
        return runner.run(code).model_dump()

    return mcp


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for launching the Code Mode MCP server over stdio."""
    parser = argparse.ArgumentParser(description="Run Mode B (Code Mode MCP) server.")
    parser.add_argument(
        "--db",
        type=Path,
        default=Path(os.environ.get("CODEMODE_DB", str(DEFAULT_PDF_DB))),
        help="Path to the SQLite document database.",
    )
    args = parser.parse_args(argv)
    if not args.db.exists():
        parser.error(f"Database not found: {args.db}. Run `codemode-ingest` first.")
    create_codemode_server(args.db).run()


if __name__ == "__main__":
    main()
