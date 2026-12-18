"""Mode A: Standard MCP server exposing raw document tools directly to the LLM."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

from fastmcp import FastMCP

from codemode_demo.dataset import DEFAULT_PDF_DB, DocumentStore
from codemode_demo.tools import DocumentTools


def create_plain_server(db_path: Path | str) -> FastMCP:
    """Build a standard FastMCP server exposing raw document tools directly."""
    tools = DocumentTools(DocumentStore(db_path))
    mcp = FastMCP(
        "plain-docs-mcp",
        instructions=(
            "Standard MCP server for a multi-page document database. "
            "Use list_pages to discover page IDs and get_page to read page text."
        ),
    )

    @mcp.tool
    def get_corpus_info() -> dict[str, Any]:
        """Return document count, total page count, and estimated token size."""
        return tools.get_corpus_info()

    @mcp.tool
    def list_pages(offset: int = 0, limit: int = 20) -> dict[str, Any]:
        """List indexed pages without body text (paginated, max limit 200)."""
        return tools.list_pages(offset=offset, limit=limit)

    @mcp.tool
    def get_page(page_id: str) -> dict[str, Any]:
        """Fetch full text and metadata for a single page_id."""
        return tools.get_page(page_id=page_id)

    return mcp


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for launching the Plain MCP server over stdio."""
    parser = argparse.ArgumentParser(description="Run Mode A (Plain MCP) server.")
    parser.add_argument(
        "--db",
        type=Path,
        default=Path(os.environ.get("CODEMODE_DB", str(DEFAULT_PDF_DB))),
        help="Path to the SQLite document database.",
    )
    args = parser.parse_args(argv)
    if not args.db.exists():
        parser.error(f"Database not found: {args.db}. Run `codemode-ingest` first.")
    create_plain_server(args.db).run()


if __name__ == "__main__":
    main()
