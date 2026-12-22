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
from pathlib import Path


SANS = "ui-sans-serif,system-ui,-apple-system,Segoe UI,Roboto,sans-serif"
KENOSIS_ONNX_ARMS = {
    "ort_kenosis",
    "ov_kenosis",
    "ov_kenosis_alt",
    "ov_kenosis_primary",
    "ort_kenosis_alt",
    "ort_kenosis_primary",
}


def _fmt_0dp(val: float) -> str:
    return f"{int(Decimal(str(val)).quantize(Decimal('1'), rounding=ROUND_HALF_UP)):,}"


def _fmt_1dp(val: float) -> str:
    return str(Decimal(str(val)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def _fmt_2dp(val: float) -> str:
    return str(Decimal(str(val)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def _ranges_overlap(r1: list[float], r2: list[float]) -> bool:
    if not r1 or not r2:
        return False
    return max(min(r1), min(r2)) <= min(max(r1), max(r2))


def _extract_accuracy(result: dict, arm_id: str) -> tuple[str, str]:
    mid = result["model_id"]
    if mid == "kokoro-82m":
        acc = (result.get("accuracy_wer") or {}).get(arm_id)
        if not acc:
            return "WORD ERROR", "-"
        return "WORD ERROR", f"{_fmt_2dp(float(acc['wer_pct']))}%"
    if mid == "whisper-small":
        acc = (result.get("accuracy_librispeech") or {}).get(arm_id)
        if not acc:
            return "WORD ERROR", "-"
        return "WORD ERROR", f"{_fmt_2dp(float(acc['wer_pct']))}%"
    if mid == "depth-anything-v2-small":
        acc = (result.get("accuracy_coco") or {}).get(arm_id)
        if not acc:
            return "QUALITY (SNR)", "-"
        if acc.get("reference"):
            return "QUALITY (SNR)", "Reference"
        snr = (acc.get("median") or {}).get("snr_db")
        return "QUALITY (SNR)", f"{_fmt_1dp(float(snr))} dB" if snr is not None else "-"
    if mid == "bge-small-en-v1.5":
        acc = (result.get("accuracy_64_sentences") or {}).get(arm_id)
        if not acc:
            return "COSINE MATCH", "-"
        if acc.get("reference"):
            return "COSINE MATCH", "Reference"
        cos = acc.get("mean_cos_vs_fp32")
        if cos is None:
            return "COSINE MATCH", "-"
        cval = float(cos)
        if cval >= 0.99995:
            return "COSINE MATCH", ">0.9999"
        return "COSINE MATCH", f"{cval:.4f}"
    return "ACCURACY", "-"


def _format_speed_text(mid: str, v: dict, ms: float, tied: bool) -> str:
    ms_txt = f"{_fmt_2dp(ms)} ms" if ms < 100 else f"{_fmt_0dp(ms)} ms"
    extra = ""
    if v.get("x_real_time") is not None:
        extra = f" · {_fmt_2dp(float(v['x_real_time']))}x RT"
    elif v.get("fps") is not None:
        extra = f" · {_fmt_2dp(float(v['fps']))} fps"
    suffix = " (tied)" if tied else ""
    return f"{ms_txt}{extra}{suffix}"


def _clean_processor(proc: str) -> str:
    if not proc or proc != proc.upper():
        return proc
    # Normalize all-caps CPUID strings such as "INTEL(R) XEON(R) PLATINUM 8573C"
    # while keeping trademark markers and model identifiers uppercase.
    tokens = []
    for tok in proc.split():
        if tok == "INTEL(R)":
            tokens.append("Intel(R)")
        elif tok == "XEON(R)":
            tokens.append("Xeon(R)")
        elif tok == "PLATINUM":
            tokens.append("Platinum")
        elif tok == "GOLD":
            tokens.append("Gold")
        elif tok == "SILVER":
            tokens.append("Silver")
        elif tok == "BRONZE":
            tokens.append("Bronze")
        elif tok == "PROCESSOR":
            tokens.append("Processor")
        else:
            tokens.append(tok)
    return " ".join(tokens)


def _pick_headline_arms(result: dict) -> tuple[str, str, str, str, list[dict]]:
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

    fp32_ratio = float(arms["ort_fp32"]["ratio_vs_kenosis"]) if "ort_fp32" in arms and arms["ort_fp32"].get("ratio_vs_kenosis") else 0.0
    fp32_badge = f"Kenosis Runtime: {_fmt_2dp(fp32_ratio)}x vs ORT FP32" if fp32_ratio > 0 else ""

    has_ke_onnx = any(aid in KENOSIS_ONNX_ARMS for aid in arms)
    raw_rows = []
    acc_header = "ACCURACY"
    for arm_id, v in arms.items():
        rm = [float(x) for x in (v.get("round_medians_ms") or [])]
        hdr, acc_val = _extract_accuracy(result, arm_id)
        acc_header = hdr
        ram_mb = v.get("peak_rss_mb")
        ram_txt = f"{_fmt_0dp(float(ram_mb))} MiB" if ram_mb is not None else "-"
        kind = "ke" if arm_id == "kenosis_runtime" else ("ke_onnx" if arm_id in KENOSIS_ONNX_ARMS else "rival")
        lbl = v["label"]
        if mid == "kokoro-82m" and lbl == "ONNX Runtime + Kenosis .onnx (same)":
            sz_mb = _fmt_1dp(float(v["size_bytes"]) / 1e6) if v.get("size_bytes") else "82.8"
            lbl = f"ONNX Runtime + Kenosis .onnx ({sz_mb} MB)"
        if kind == "ke" and has_ke_onnx and "(" not in lbl and v.get("size_bytes"):
            sz_mb = _fmt_1dp(float(v["size_bytes"]) / 1e6)
            lbl = f"{lbl} ({sz_mb} MB)"
        raw_rows.append({
            "arm_id": arm_id,
            "label": lbl,
            "ms": float(v["median_ms"]),
            "kind": kind,
            "rm": rm,
            "ram_txt": ram_txt,
            "acc_txt": acc_val,
            "raw": v,
        })
    raw_rows.sort(key=lambda r: r["ms"])

    for i, r in enumerate(raw_rows):
        tied = any(i != j and _ranges_overlap(r["rm"], raw_rows[j]["rm"]) for j in range(len(raw_rows)))
        r["tied"] = tied
        r["speed_txt"] = _format_speed_text(mid, r["raw"], r["ms"], tied)

    return subtitle_job, tkey, fp32_badge, acc_header, raw_rows


def render_result_svg(result: dict, svg_path: Path) -> None:
    subtitle_job, tkey, fp32_badge, acc_header, rows = _pick_headline_arms(result)
    proc = _clean_processor(result["machine"].get("processor") or "Linux x64 CPU")
    n_cpu = result["machine"].get("logical_cpus") or ""
    has_vnni = result["machine"].get("has_vnni")
    isa_flags = result["machine"].get("isa_flags_present") or []
    cpu_tag = "AMX + VNNI" if "amx_int8" in isa_flags else ("VNNI" if has_vnni else "no VNNI")
    date_s = str(result.get("date_utc", ""))[:10]

    width = 980
    pad_x = 20
    label_x = 34
    bar_x = 368
    plot_w = 208
    val_x = 590
    ram_x = 834
    acc_x = 946
    header_y = 88
    top_pad = 104
    row_h = 40
    bar_h = 20
    bottom_pad = 54
    height = top_pad + len(rows) * row_h + bottom_pad
    max_val = max((r["ms"] for r in rows), default=1.0)
    t_lbl = f"SPEED ({tkey.upper()} · SHORTER = FASTER)"

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="{html.escape(result["display_name"])} CPU benchmark">',
        "<defs>",
        '<linearGradient id="keBar" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#059669"/><stop offset="100%" stop-color="#34d399"/></linearGradient>',
        '<linearGradient id="keOnnxBar" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#0284c7"/><stop offset="100%" stop-color="#38bdf8"/></linearGradient>',
        '<linearGradient id="topLine" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#10b981"/><stop offset="50%" stop-color="#38bdf8"/><stop offset="100%" stop-color="#1e293b"/></linearGradient>',
        "</defs>",
        f'<rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="12" fill="#0b1120" stroke="#1e293b"/>',
        f'<rect x="{pad_x}" y="1" width="{width - 2 * pad_x}" height="2" rx="1" fill="url(#topLine)"/>',
        f'<text x="{pad_x + 4}" y="34" fill="#f8fafc" font-family="{SANS}" font-size="18" font-weight="700">{html.escape(result["display_name"])}: {html.escape(result["task"])}</text>',
        f'<text x="{pad_x + 4}" y="55" fill="#94a3b8" font-family="{SANS}" font-size="12">{html.escape(subtitle_job)} · {html.escape(proc)} ({n_cpu} vCPUs, {cpu_tag})</text>',
    ]

    if fp32_badge:
        badge_w = max(168, len(fp32_badge) * 7 + 28)
        bx = width - pad_x - badge_w
        parts.append(
            f'<rect x="{bx}" y="18" width="{badge_w}" height="28" rx="14" fill="#064e3b" fill-opacity="0.72" stroke="#34d399" stroke-opacity="0.75"/>'
        )
        parts.append(
            f'<text x="{bx + badge_w / 2:.1f}" y="36" text-anchor="middle" fill="#6ee7b7" font-family="{SANS}" font-size="12" font-weight="700">{html.escape(fp32_badge)}</text>'
        )

    # Column headers
    parts.append(f'<line x1="{pad_x}" y1="68" x2="{width - pad_x}" y2="68" stroke="#1e293b" stroke-width="1"/>')
    parts.append(f'<text x="{label_x}" y="{header_y}" fill="#64748b" font-family="{SANS}" font-size="10.5" font-weight="700" letter-spacing="0.06em">RUNTIME &amp; MODEL</text>')
    parts.append(f'<text x="{bar_x}" y="{header_y}" fill="#64748b" font-family="{SANS}" font-size="10.5" font-weight="700" letter-spacing="0.06em">{html.escape(t_lbl)}</text>')
    parts.append(f'<text x="{ram_x}" y="{header_y}" text-anchor="end" fill="#64748b" font-family="{SANS}" font-size="10.5" font-weight="700" letter-spacing="0.06em">PEAK RAM</text>')
    parts.append(f'<text x="{acc_x}" y="{header_y}" text-anchor="end" fill="#64748b" font-family="{SANS}" font-size="10.5" font-weight="700" letter-spacing="0.06em">{html.escape(acc_header)}</text>')

    for idx, r in enumerate(rows):
        y = top_pad + idx * row_h
        mid_y = y + 22
        bar_y = y + 7
        bar_w = max(6.0, (r["ms"] / max_val) * plot_w)
        kind = r["kind"]

        if kind == "ke":
            parts.append(
                f'<rect x="{pad_x}" y="{y}" width="{width - 2 * pad_x}" height="{row_h - 6}" rx="7" fill="#10b981" fill-opacity="0.14" stroke="#34d399" stroke-opacity="0.55"/>'
            )
            parts.append(
                f'<rect x="{pad_x}" y="{y}" width="4" height="{row_h - 6}" rx="2" fill="#34d399"/>'
            )
            bar_fill = "url(#keBar)"
            lbl_col = "#ffffff"
            spd_col = "#34d399"
            meta_col = "#ecfdf5"
            fw = "700"
        elif kind == "ke_onnx":
            parts.append(
                f'<rect x="{pad_x}" y="{y}" width="{width - 2 * pad_x}" height="{row_h - 6}" rx="7" fill="#38bdf8" fill-opacity="0.07" stroke="#38bdf8" stroke-opacity="0.22"/>'
            )
            parts.append(
                f'<rect x="{pad_x}" y="{y}" width="3" height="{row_h - 6}" rx="1.5" fill="#38bdf8"/>'
            )
            bar_fill = "url(#keOnnxBar)"
            lbl_col = "#e0f2fe"
            spd_col = "#7dd3fc"
            meta_col = "#bae6fd"
            fw = "600"
        else:
            if idx % 2 == 1:
                parts.append(
                    f'<rect x="{pad_x}" y="{y}" width="{width - 2 * pad_x}" height="{row_h - 6}" rx="6" fill="#1e293b" fill-opacity="0.28"/>'
                )
            bar_fill = "#475569"
            lbl_col = "#cbd5e1"
            spd_col = "#cbd5e1"
            meta_col = "#94a3b8"
            fw = "400"

        parts.append(
            f'<text x="{label_x}" y="{mid_y}" fill="{lbl_col}" font-family="{SANS}" font-size="12.5" font-weight="{fw}">{html.escape(r["label"])}</text>'
        )
        parts.append(
            f'<rect x="{bar_x}" y="{bar_y}" width="{plot_w}" height="{bar_h}" rx="4" fill="#1e293b" fill-opacity="0.65"/>'
        )
        parts.append(
            f'<rect x="{bar_x}" y="{bar_y}" width="{bar_w:.1f}" height="{bar_h}" rx="4" fill="{bar_fill}"/>'
        )
        parts.append(
            f'<text x="{val_x}" y="{mid_y}" fill="{spd_col}" font-family="{SANS}" font-size="12" font-weight="{fw}">{html.escape(r["speed_txt"])}</text>'
        )
        parts.append(
            f'<text x="{ram_x}" y="{mid_y}" text-anchor="end" fill="{meta_col}" font-family="{SANS}" font-size="12" font-weight="{fw}">{html.escape(r["ram_txt"])}</text>'
        )
        parts.append(
            f'<text x="{acc_x}" y="{mid_y}" text-anchor="end" fill="{meta_col}" font-family="{SANS}" font-size="12" font-weight="{fw}">{html.escape(r["acc_txt"])}</text>'
        )

    # Legend + concise footer (show only active bar colors with even spacing)
    foot_y = height - 20
    parts.append(f'<line x1="{pad_x}" y1="{height - 42}" x2="{width - pad_x}" y2="{height - 42}" stroke="#1e293b" stroke-width="1"/>')
    legend_items: list[tuple[str, str, int]] = [("#34d399", "Kenosis Runtime", 122)]
    if any(r["kind"] == "ke_onnx" for r in rows):
        legend_items.append(("#38bdf8", "Kenosis .onnx (ORT / OpenVINO)", 210))
    legend_items.append(("#475569", "Other runtimes & FP32", 160))
    lx = pad_x + 4
    for swatch, text_lbl, step_w in legend_items:
        parts.append(f'<rect x="{lx}" y="{foot_y - 9}" width="10" height="10" rx="2" fill="{swatch}"/>')
        parts.append(f'<text x="{lx + 15}" y="{foot_y}" fill="#cbd5e1" font-family="{SANS}" font-size="11">{html.escape(text_lbl)}</text>')
        lx += step_w
    rounds = int((result.get("protocol") or {}).get("rounds") or 1)
    rounds_txt = "1 isolated round" if rounds == 1 else f"Median of {rounds} isolated rounds"
    meta_foot = f"Measured {date_s} · {rounds_txt}"
    parts.append(
        f'<text x="{width - pad_x - 4}" y="{foot_y}" text-anchor="end" fill="#94a3b8" font-family="{SANS}" font-size="11">{html.escape(meta_foot)}</text>'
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
