"""Integration tests for Plain MCP and Code Mode MCP FastMCP servers."""

import asyncio
import json
from pathlib import Path

from fastmcp import Client

from codemode_demo.codemode_server import create_codemode_server
from codemode_demo.dataset import DocumentStore, generate_synthetic_corpus
from codemode_demo.plain_server import create_plain_server


def test_plain_mcp_server_exposes_raw_tools(tmp_path: Path) -> None:
    """Verify Mode A exposes the 3 raw tools and returns page content."""
    db_path = tmp_path / "plain.db"
    generate_synthetic_corpus(db_path, num_pages=15, seed=11)
    server = create_plain_server(db_path)

    async def _exercise() -> tuple[set[str], dict, dict]:
        async with Client(server) as client:
            tools = await client.list_tools()
            tool_names = {t.name for t in tools}
            listing = await client.call_tool("list_pages", {"offset": 0, "limit": 5})
            first_id = listing.data["pages"][0]["page_id"]
            page = await client.call_tool("get_page", {"page_id": first_id})
            return tool_names, listing.data, page.data

    names, listing_data, page_data = asyncio.run(_exercise())
    assert names == {"get_corpus_info", "list_pages", "get_page"}
    assert listing_data["total"] == 15
    assert len(listing_data["pages"]) == 5
    assert "body" in page_data
    assert len(page_data["body"]) > 100


def test_codemode_server_batches_and_filters_in_one_call(tmp_path: Path) -> None:
    """Verify Mode B hides raw tools and scans 30 pages in 1 run_script call."""
    db_path = tmp_path / "codemode.db"
    generate_synthetic_corpus(db_path, num_pages=30, seed=42)
    expected_hits = json.loads(
        DocumentStore(db_path).get_metadata("synthetic_ground_truth") or "[]"
    )
    server = create_codemode_server(db_path)

    script = """
listing = list_pages(offset=0, limit=30)
matches = []
for summary in listing["pages"]:
    page = get_page(summary["page_id"])
    if "model context protocol" in page["body"].lower():
        matches.append(page["page_id"])
matches
"""

    async def _exercise() -> tuple[set[str], list[dict], dict, dict, dict]:
        async with Client(server) as client:
            mcp_tools = {t.name for t in await client.list_tools()}
            discovered = (await client.call_tool("list_tools", {})).data
            ok_res = (await client.call_tool("run_script", {"code": script})).data
            syntax_err = (
                await client.call_tool("run_script", {"code": "def broken(:"})
            ).data
            runtime_err = (await client.call_tool("run_script", {"code": "1 / 0"})).data
            return mcp_tools, discovered, ok_res, syntax_err, runtime_err

    mcp_tools, discovered, ok_res, syntax_err, runtime_err = asyncio.run(_exercise())

    assert mcp_tools == {"list_tools", "run_script"}
    assert [spec["name"] for spec in discovered] == [
        "get_corpus_info",
        "list_pages",
        "get_page",
    ]
    assert ok_res["ok"] is True
    assert ok_res["result"] == expected_hits
    assert ok_res["tool_calls_made"] == 31  # 1 list_pages + 30 get_page

    assert syntax_err["ok"] is False
    assert "MontySyntaxError" in (syntax_err["error"] or "")

    assert runtime_err["ok"] is False
    assert "MontyRuntimeError" in (runtime_err["error"] or "")
