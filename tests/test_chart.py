"""Unit tests for the SVG/PNG scaling chart generator."""

import json
from pathlib import Path

from codemode_demo.chart import generate_scaling_chart
from codemode_demo.models import AgentRunResult


def test_generate_scaling_chart_creates_png_and_svg(tmp_path: Path) -> None:
    """Verify chart generator writes valid PNG and SVG outputs."""
    runs: list[dict] = []
    for limit, p_ctx, p_sec, c_ctx, c_sec in (
        (10, 9_500, 35.0, 1_040, 8.2),
        (20, 18_300, 85.0, 1_054, 15.1),
        (30, 27_400, 130.0, 1_068, 22.0),
    ):
        runs.append(
            AgentRunResult(
                mode="plain",
                model="qwen3.5:4b-mtp-q4_K_M",
                page_limit=limit,
                keyword="sovereign, souverain, souveraine",
                turns=3,
                mcp_tool_calls=limit + 1,
                total_prompt_tokens=p_ctx + 2000,
                total_completion_tokens=400,
                total_tokens=p_ctx + 2400,
                peak_context_tokens=p_ctx,
                elapsed_seconds=p_sec,
            ).model_dump()
        )
        runs.append(
            AgentRunResult(
                mode="codemode",
                model="qwen3.5:4b-mtp-q4_K_M",
                page_limit=limit,
                keyword="sovereign, souverain, souveraine",
                turns=2,
                mcp_tool_calls=1,
                sandbox_tool_calls=limit + 1,
                total_prompt_tokens=c_ctx + 700,
                total_completion_tokens=300,
                total_tokens=c_ctx + 1000,
                peak_context_tokens=c_ctx,
                elapsed_seconds=c_sec,
            ).model_dump()
        )

    report_path = tmp_path / "scaling.json"
    report_path.write_text(
        json.dumps(
            {
                "config": {
                    "model": "qwen3.5:4b-mtp-q4_K_M",
                    "num_ctx": 32768,
                    "keyword": "sovereign, souverain, souveraine",
                },
                "results": runs,
            }
        ),
        encoding="utf-8",
    )

    out_png = tmp_path / "out.png"
    out_svg = tmp_path / "out.svg"
    png_path, svg_path = generate_scaling_chart(report_path, out_png, out_svg=out_svg)

    assert png_path.exists()
    assert png_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert svg_path is not None and svg_path.exists()
    svg_text = svg_path.read_text(encoding="utf-8")
    assert "Plain MCP" in svg_text
    assert "Code Mode" in svg_text
    assert "27,400" in svg_text
    assert "1,068" in svg_text
