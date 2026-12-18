"""Generate a LinkedIn-ready dual-panel scaling chart (SVG & PNG)."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

import pymupdf

from codemode_demo.models import AgentRunResult


def _series_points(
    xs: list[int],
    ys: list[float],
    *,
    plot_x: float,
    plot_y: float,
    plot_w: float,
    plot_h: float,
    y_max: float,
) -> list[tuple[float, float, int, float]]:
    """Map (x, y) data values into SVG pixel coordinates."""
    n = len(xs)
    coords: list[tuple[float, float, int, float]] = []
    for idx, (x_val, y_val) in enumerate(zip(xs, ys, strict=True)):
        x_frac = 0.5 if n == 1 else idx / (n - 1)
        px = plot_x + (0.08 * plot_w) + x_frac * (0.84 * plot_w)
        y_frac = min(1.0, max(0.0, y_val / y_max)) if y_max > 0 else 0.0
        py = plot_y + plot_h - (y_frac * plot_h)
        coords.append((px, py, x_val, y_val))
    return coords


def _render_panel(
    *,
    title: str,
    y_unit: str,
    xs: list[int],
    plain_ys: list[float],
    code_ys: list[float],
    plot_x: float,
    plot_y: float,
    plot_w: float,
    plot_h: float,
    ceiling: float | None = None,
    ceiling_label: str | None = None,
    is_int: bool = True,
) -> str:
    """Render one SVG subplot comparing Plain MCP vs. Code Mode."""
    raw_max = max([*plain_ys, *code_ys, ceiling or 0.0, 1.0])
    y_max = raw_max * 1.12

    lines: list[str] = [
        f'<rect x="{plot_x - 58:.1f}" y="{plot_y - 44:.1f}" '
        f'width="{plot_w + 82:.1f}" height="{plot_h + 96:.1f}" rx="12" '
        f'fill="#1e293b" stroke="#334155" stroke-width="1.5"/>',
        f'<text x="{plot_x:.1f}" y="{plot_y - 16:.1f}" fill="#f8fafc" '
        f'font-size="18" font-weight="700" font-family="system-ui, sans-serif">'
        f"{html.escape(title)}</text>",
    ]

    for step in range(5):
        frac = step / 4.0
        gy = plot_y + plot_h - frac * plot_h
        tick_val = y_max * frac
        label = f"{int(round(tick_val)):,}" if is_int else f"{tick_val:.0f}{y_unit}"
        lines.append(
            f'<line x1="{plot_x:.1f}" y1="{gy:.1f}" '
            f'x2="{plot_x + plot_w:.1f}" y2="{gy:.1f}" '
            f'stroke="#334155" stroke-width="1" stroke-dasharray="4 4"/>'
        )
        lines.append(
            f'<text x="{plot_x - 10:.1f}" y="{gy + 4:.1f}" text-anchor="end" '
            f'fill="#94a3b8" font-size="11" font-family="monospace">{label}</text>'
        )

    if ceiling is not None and ceiling > 0:
        cy = plot_y + plot_h - min(1.0, ceiling / y_max) * plot_h
        lines.append(
            f'<line x1="{plot_x:.1f}" y1="{cy:.1f}" '
            f'x2="{plot_x + plot_w:.1f}" y2="{cy:.1f}" '
            f'stroke="#ef4444" stroke-width="1.8" stroke-dasharray="7 5"/>'
        )
        if ceiling_label:
            lines.append(
                f'<text x="{plot_x + plot_w - 4:.1f}" y="{cy - 7:.1f}" '
                f'text-anchor="end" fill="#f87171" font-size="11" font-weight="600" '
                f'font-family="system-ui, sans-serif">'
                f"{html.escape(ceiling_label)}</text>"
            )

    plain_pts = _series_points(
        xs,
        plain_ys,
        plot_x=plot_x,
        plot_y=plot_y,
        plot_w=plot_w,
        plot_h=plot_h,
        y_max=y_max,
    )
    code_pts = _series_points(
        xs,
        code_ys,
        plot_x=plot_x,
        plot_y=plot_y,
        plot_w=plot_w,
        plot_h=plot_h,
        y_max=y_max,
    )

    for pts, color, label_dy in (
        (plain_pts, "#f59e0b", -12),
        (code_pts, "#22d3ee", -12),
    ):
        if len(pts) >= 2:
            polyline = " ".join(f"{px:.1f},{py:.1f}" for px, py, _, _ in pts)
            lines.append(
                f'<polyline fill="none" stroke="{color}" stroke-width="3.2" '
                f'stroke-linecap="round" stroke-linejoin="round" points="{polyline}"/>'
            )
        for px, py, _, val in pts:
            val_text = f"{int(round(val)):,}" if is_int else f"{val:.1f}s"
            lines.append(
                f'<circle cx="{px:.1f}" cy="{py:.1f}" r="5.5" '
                f'fill="{color}" stroke="#0f172a" stroke-width="2"/>'
            )
            lines.append(
                f'<text x="{px:.1f}" y="{py + label_dy:.1f}" text-anchor="middle" '
                f'fill="{color}" font-size="12" font-weight="700" '
                f'font-family="monospace">{val_text}</text>'
            )

    for px, _, x_val, _ in plain_pts:
        lines.append(
            f'<text x="{px:.1f}" y="{plot_y + plot_h + 24:.1f}" text-anchor="middle" '
            f'fill="#cbd5e1" font-size="12" font-weight="600" '
            f'font-family="system-ui, sans-serif">{x_val} pages</text>'
        )

    return "\n".join(lines)


def build_scaling_svg(payload: dict) -> str:
    """Build a dual-panel SVG comparing Plain MCP vs. Code Mode scaling."""
    cfg = payload.get("config", {})
    runs = [AgentRunResult.model_validate(r) for r in payload.get("results", [])]
    slices = sorted({r.page_limit for r in runs})
    if not slices:
        raise ValueError("Benchmark report contains no results to plot.")

    by_slice_mode = {(r.page_limit, r.mode): r for r in runs}
    plain_ctx = [
        (
            float(by_slice_mode[(s, "plain")].peak_context_tokens)
            if (s, "plain") in by_slice_mode
            else 0.0
        )
        for s in slices
    ]
    code_ctx = [
        (
            float(by_slice_mode[(s, "codemode")].peak_context_tokens)
            if (s, "codemode") in by_slice_mode
            else 0.0
        )
        for s in slices
    ]
    plain_sec = [
        (
            float(by_slice_mode[(s, "plain")].elapsed_seconds)
            if (s, "plain") in by_slice_mode
            else 0.0
        )
        for s in slices
    ]
    code_sec = [
        (
            float(by_slice_mode[(s, "codemode")].elapsed_seconds)
            if (s, "codemode") in by_slice_mode
            else 0.0
        )
        for s in slices
    ]

    num_ctx = int(cfg.get("num_ctx", 32768))
    model = str(cfg.get("model", "local LLM"))
    keyword = str(cfg.get("keyword", ""))

    max_p_ctx = plain_ctx[-1]
    max_c_ctx = code_ctx[-1]
    savings_pct = (
        ((max_p_ctx - max_c_ctx) / max_p_ctx) * 100.0 if max_p_ctx > 0 else 0.0
    )

    left_panel = _render_panel(
        title="Peak Context Window (tokens)",
        y_unit="",
        xs=slices,
        plain_ys=plain_ctx,
        code_ys=code_ctx,
        plot_x=88,
        plot_y=155,
        plot_w=465,
        plot_h=285,
        ceiling=float(num_ctx),
        ceiling_label=f"num_ctx limit ({num_ctx:,} tok)",
        is_int=True,
    )
    right_panel = _render_panel(
        title="Wall-Clock Latency (seconds)",
        y_unit="s",
        xs=slices,
        plain_ys=plain_sec,
        code_ys=code_sec,
        plot_x=688,
        plot_y=155,
        plot_w=465,
        plot_h=285,
        is_int=False,
    )

    subtitle = (
        f"Local Ollama: {model}  |  Query: {keyword}  |  "
        f"Context saved at {slices[-1]} pages: {savings_pct:.1f}%"
    )

    font = 'font-family="system-ui, sans-serif"'
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="540" '
        'viewBox="0 0 1200 540">\n'
        '  <rect width="1200" height="540" fill="#0f172a"/>\n'
        f'  <text x="36" y="46" fill="#f8fafc" font-size="26" font-weight="800" '
        f"{font}>Plain MCP vs. Code Mode MCP (Pydantic Monty)</text>\n"
        f'  <text x="36" y="74" fill="#94a3b8" font-size="14" {font}>'
        f"{html.escape(subtitle)}</text>\n"
        '  <circle cx="905" cy="40" r="6" fill="#f59e0b"/>\n'
        f'  <text x="918" y="45" fill="#fde68a" font-size="14" font-weight="600" '
        f"{font}>Plain MCP</text>\n"
        '  <circle cx="1025" cy="40" r="6" fill="#22d3ee"/>\n'
        f'  <text x="1038" y="45" fill="#a5f3fc" font-size="14" font-weight="600" '
        f"{font}>Code Mode (Monty)</text>\n"
        f"  {left_panel}\n"
        f"  {right_panel}\n"
        "</svg>\n"
    )


def generate_scaling_chart(
    report_path: Path | str,
    out_png: Path | str,
    out_svg: Path | str | None = None,
    dpi: int = 180,
) -> tuple[Path, Path | None]:
    """Render a benchmark JSON report into a high-DPI PNG (and optional SVG)."""
    src = Path(report_path)
    png_path = Path(out_png)
    svg_text = build_scaling_svg(json.loads(src.read_text(encoding="utf-8")))

    png_path.parent.mkdir(parents=True, exist_ok=True)
    with pymupdf.open(stream=svg_text.encode("utf-8"), filetype="svg") as doc:
        pix = doc[0].get_pixmap(dpi=dpi)
        pix.save(png_path)

    svg_path: Path | None = None
    if out_svg is not None:
        svg_path = Path(out_svg)
        svg_path.parent.mkdir(parents=True, exist_ok=True)
        svg_path.write_text(svg_text, encoding="utf-8")

    return png_path, svg_path


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for generating scaling charts from benchmark JSON."""
    parser = argparse.ArgumentParser(
        description="Render a PNG/SVG scaling chart from a codemode-bench JSON report."
    )
    parser.add_argument("report", type=Path, help="Input benchmark JSON file.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/scaling_chart.png"),
        help="Output PNG path (default: results/scaling_chart.png).",
    )
    parser.add_argument(
        "--svg",
        type=Path,
        default=None,
        help="Optional output SVG path.",
    )
    args = parser.parse_args(argv)
    png_path, svg_path = generate_scaling_chart(args.report, args.out, out_svg=args.svg)
    print(f"Saved PNG chart to {png_path}")
    if svg_path is not None:
        print(f"Saved SVG chart to {svg_path}")


if __name__ == "__main__":
    main()
