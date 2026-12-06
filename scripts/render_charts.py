#!/usr/bin/env python3
"""Render crisp, self-contained SVG horizontal bar charts from benchmark result JSONs.

Zero external graphics dependencies; deterministic text SVG suitable for GitHub READMEs.

Copyright 2026 Core Epoch LLC. Licensed under the Apache License, Version 2.0.
"""
from __future__ import annotations

import argparse
from decimal import Decimal, ROUND_HALF_UP
import html
import json
import sys
from pathlib import Path


def _fmt_0dp(val: float) -> str:
    return f"{int(Decimal(str(val)).quantize(Decimal('1'), rounding=ROUND_HALF_UP)):,}"


def _fmt_2dp(val: float) -> str:
    return str(Decimal(str(val)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def _ranges_overlap(r1: list[float], r2: list[float]) -> bool:
    if not r1 or not r2:
        return False
    return max(min(r1), min(r2)) <= min(max(r1), max(r2))


def _pick_headline_arms(result: dict) -> tuple[str, list[tuple[str, float, float, bool, bool]]]:
    summary = result["summary"]
    mid = result["model_id"]
    if mid == "bge-small-en-v1.5":
        bkey = "b1_s128" if "b1_s128" in summary else next(iter(summary))
        by_t = summary[bkey]
        tkey = sorted(by_t.keys(), key=lambda s: int(s.rstrip("t")), reverse=True)[0]
        arms = by_t[tkey]
        subtitle_job = f"1 x 128 tokens, {tkey}"
    else:
        tkey = sorted(summary.keys(), key=lambda s: int(s.rstrip("t")), reverse=True)[0]
        arms = summary[tkey]
        if mid == "kokoro-82m":
            durs = [float(v["audio_s"]) for v in arms.values() if v.get("audio_s") is not None]
            if durs:
                lo, hi = min(durs), max(durs)
                span = f"{_fmt_2dp(lo)} to {_fmt_2dp(hi)} s" if abs(hi - lo) >= 0.005 else f"{_fmt_2dp(lo)} s"
            else:
                span = ""
            subtitle_job = f"One {span} spoken line, {tkey}"
        elif mid == "whisper-small":
            audio_s = next(iter(arms.values())).get("audio_s", "")
            subtitle_job = f"One {audio_s} s human speech clip, {tkey}"
        else:
            subtitle_job = f"One 364x364 image, {tkey}"

    raw_rows = []
    for arm_id, v in arms.items():
        rm = [float(x) for x in (v.get("round_medians_ms") or [])]
        raw_rows.append((arm_id, v["label"], float(v["median_ms"]), float(v["ratio_vs_kenosis"]), arm_id == "kenosis_runtime", rm))
    raw_rows.sort(key=lambda r: r[2])

    rows = []
    for i, (arm_id, label, ms, ratio, is_ke, rm_i) in enumerate(raw_rows):
        tied = any(i != j and _ranges_overlap(rm_i, raw_rows[j][5]) for j in range(len(raw_rows)))
        rows.append((label, ms, ratio, is_ke, tied))
    return subtitle_job, rows


def render_result_svg(result: dict, svg_path: Path) -> None:
    subtitle_job, rows = _pick_headline_arms(result)
    proc = result["machine"].get("processor") or "Linux x64 CPU"
    n_cpu = result["machine"].get("logical_cpus") or ""
    date_s = str(result.get("date_utc", ""))[:10]

    width = 860
    left_pad = 280
    right_pad = 195
    top_pad = 78
    row_h = 36
    bar_h = 22
    bottom_pad = 38
    height = top_pad + len(rows) * row_h + bottom_pad
    plot_w = width - left_pad - right_pad
    max_val = max((r[1] for r in rows), default=1.0)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="{html.escape(result["display_name"])} CPU benchmark">',
        '<rect width="100%" height="100%" rx="10" fill="#0f172a"/>',
        f'<text x="24" y="32" fill="#f8fafc" font-family="ui-sans-serif,system-ui,-apple-system,Segoe UI,Roboto,sans-serif" font-size="18" font-weight="700">{html.escape(result["display_name"])}: {html.escape(result["task"])}</text>',
        f'<text x="24" y="54" fill="#94a3b8" font-family="ui-sans-serif,system-ui,-apple-system,Segoe UI,Roboto,sans-serif" font-size="12">{html.escape(subtitle_job)} | {html.escape(proc)} ({n_cpu} vCPUs) | Lower is faster</text>',
    ]

    for idx, (label, ms, ratio, is_ke, tied) in enumerate(rows):
        y = top_pad + idx * row_h
        bar_w = max(4.0, (ms / max_val) * plot_w)
        fill = "#38bdf8" if is_ke else "#475569"
        txt_col = "#f8fafc" if is_ke else "#cbd5e1"
        fw = "700" if is_ke else "400"
        val_txt = f"{_fmt_2dp(ms)} ms" if ms < 100 else f"{_fmt_0dp(ms)} ms"
        ratio_txt = "1.0x" if is_ke else f"{_fmt_2dp(ratio)}x"
        paren_txt = f"{ratio_txt}, tied" if tied else ratio_txt
        parts.append(
            f'<text x="{left_pad - 12}" y="{y + 15}" text-anchor="end" fill="{txt_col}" '
            f'font-family="ui-sans-serif,system-ui,-apple-system,Segoe UI,Roboto,sans-serif" '
            f'font-size="12" font-weight="{fw}">{html.escape(label)}</text>'
        )
        parts.append(
            f'<rect x="{left_pad}" y="{y}" width="{bar_w:.1f}" height="{bar_h}" rx="4" fill="{fill}"/>'
        )
        parts.append(
            f'<text x="{left_pad + bar_w + 8:.1f}" y="{y + 15}" fill="{txt_col}" '
            f'font-family="ui-monospace,SFMono-Regular,Menlo,Consolas,monospace" '
            f'font-size="12" font-weight="{fw}">{html.escape(val_txt)} ({html.escape(paren_txt)})</text>'
        )

    footer = f"Core Epoch Kenosis Runtime benchmarks | Measured {date_s} | Fresh process, 1 warmup, 3 timed runs"
    parts.append(
        f'<text x="24" y="{height - 14}" fill="#64748b" font-family="ui-sans-serif,system-ui,-apple-system,Segoe UI,Roboto,sans-serif" font-size="11">{html.escape(footer)}</text>'
    )
    parts.append("</svg>\n")
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    svg_path.write_bytes(("\n".join(parts)).encode("utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser(description="Render SVG charts for one or more benchmark result JSONs.")
    ap.add_argument("inputs", nargs="+", help="Result JSON file(s)")
    ap.add_argument("--out-dir", default=None, help="Output directory (defaults to same folder as each JSON)")
    args = ap.parse_args()
    for p_str in args.inputs:
        p = Path(p_str)
        res = json.loads(p.read_text(encoding="utf-8"))
        dst_dir = Path(args.out_dir) if args.out_dir else p.parent
        out_svg = dst_dir / p.name.replace("result_", "chart_").replace(".json", ".svg")
        render_result_svg(res, out_svg)
        print(f"Rendered {out_svg}")


if __name__ == "__main__":
    main()
