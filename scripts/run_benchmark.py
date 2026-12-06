#!/usr/bin/env python3
"""Config-driven benchmark entrypoint reading models.json.

Adding a model in any supported architecture family requires one entry in models.json.

Copyright 2026 Core Epoch LLC. Licensed under the Apache License, Version 2.0.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import common as C  # noqa: E402
import render_charts  # noqa: E402

RUNNER_MODULES = {
    "kokoro": "races.kokoro_race",
    "whisper": "races.whisper_race",
    "depth": "races.depth_race",
    "bert": "races.bert_race",
}


def resolve_models(registry: dict, selector: str) -> list[str]:
    models = registry["models"]
    if selector == "all":
        return list(models.keys())
    if selector == "all-tier1":
        return [k for k, v in models.items() if v.get("tier") == 1]
    if selector == "all-tier2":
        return [k for k, v in models.items() if v.get("tier") == 2]
    chosen = [s.strip() for s in selector.split(",") if s.strip()]
    for c in chosen:
        if c not in models:
            raise SystemExit(f"Unknown model id '{c}'. Available: {', '.join(models.keys())}")
    return chosen


def append_step_summary(result: dict, summary_path: Path) -> None:
    proc = result["machine"].get("processor") or "unknown"
    isa = " ".join(result["machine"].get("isa_flags_present", []))
    lines = [
        f"\n## {result['display_name']} ({result['task']})",
        f"- Processor: `{proc}` (`{result['machine'].get('logical_cpus')}` logical CPUs; ISA: `{isa}`)",
        f"- Scope: `{result['scope']}`, protocol: fresh process, 1 warmup, 3 timed runs, {result['protocol']['rounds']} round(s)\n",
    ]
    summary = result["summary"]
    if result["model_id"] == "bge-small-en-v1.5":
        for bkey, by_t in summary.items():
            for tkey, arms in by_t.items():
                lines.append(f"### {bkey}, {tkey}")
                lines.append("| Runtime and model | Time (ms) | Ratio | Load (ms) | Peak RAM (MiB) | Size (MB) |")
                lines.append("|---|---:|---:|---:|---:|---:|")
                for a in arms.values():
                    rss = f"{a['peak_rss_mb']:.1f}" if a.get("peak_rss_mb") is not None else "n/a"
                    lines.append(
                        f"| {a['label']} | {a['median_ms']:.2f} | {a['ratio_vs_kenosis']:.2f}x | "
                        f"{a['load_ms']:.1f} | {rss} | {a['size_mb']:.1f} |"
                    )
                lines.append("")
    else:
        for tkey, arms in summary.items():
            lines.append(f"### {tkey}")
            lines.append("| Runtime and model | Time (ms) | Ratio | Load (ms) | Peak RAM (MiB) | Size (MB) |")
            lines.append("|---|---:|---:|---:|---:|---:|")
            for a in arms.values():
                rss = f"{a['peak_rss_mb']:.1f}" if a.get("peak_rss_mb") is not None else "n/a"
                lines.append(
                    f"| {a['label']} | {a['median_ms']:.2f} | {a['ratio_vs_kenosis']:.2f}x | "
                    f"{a['load_ms']:.1f} | {rss} | {a['size_mb']:.1f} |"
                )
            lines.append("")
    with open(summary_path, "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="Run configured CPU benchmarks from models.json.")
    ap.add_argument("--config", default=str(REPO_ROOT / "models.json"), help="Path to models.json")
    ap.add_argument("--model", required=True, help="Model ID, comma-separated IDs, all-tier1, all-tier2, or all")
    ap.add_argument("--scope", choices=("sample", "full"), default="sample")
    ap.add_argument("--runtime-dir", required=True, help="Temporary directory holding extracted private runtime assets")
    ap.add_argument("--work-dir", required=True, help="Temporary scratch directory (deleted after run)")
    ap.add_argument("--out-dir", required=True, help="Public output directory for result JSONs, SVG charts, and SHA256SUMS")
    ap.add_argument("--summary", default=None, help="Optional Markdown summary file (e.g., GITHUB_STEP_SUMMARY)")
    args = ap.parse_args()

    registry = json.loads(Path(args.config).read_text(encoding="utf-8"))
    selected = resolve_models(registry, args.model)
    runtime_dir = Path(args.runtime_dir)
    work_root = Path(args.work_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    slug = C.cpu_slug(C.machine_info().get("processor"))
    produced_jsons: list[Path] = []
    for mid in selected:
        mcfg = registry["models"][mid]
        runner_name = mcfg["runner"]
        mod = importlib.import_module(RUNNER_MODULES[runner_name])
        stem = f"{mid.replace('-', '_').replace('.', '_')}_{args.scope}_{slug}"
        out_json = out_dir / f"result_{stem}.json"
        print(f"\n================ Running {mcfg['display_name']} ({args.scope}, {slug}) ================", flush=True)
        res = mod.run(
            model_cfg=mcfg,
            runtime_dir=runtime_dir,
            work_dir=work_root / mid,
            out_path=out_json,
            scope=args.scope,
            repo_root=REPO_ROOT,
        )
        produced_jsons.append(out_json)
        svg_path = out_dir / f"chart_{stem}.svg"
        render_charts.render_result_svg(res, svg_path)
        print(f"Wrote {out_json.name} and {svg_path.name}", flush=True)
        if args.summary:
            append_step_summary(res, Path(args.summary))

    # Write SHA256SUMS.txt covering every generated output file
    checksum_lines = []
    prefix = "results/" if out_dir.name == "results" else ""
    for p in sorted(out_dir.iterdir()):
        if p.is_file() and p.name != "SHA256SUMS.txt":
            checksum_lines.append(f"{C.sha256(p)}  {prefix}{p.name}")
    (out_dir / "SHA256SUMS.txt").write_bytes(("\n".join(checksum_lines) + "\n").encode("utf-8"))
    print(f"\nWrote SHA256SUMS.txt ({len(checksum_lines)} entries)", flush=True)


if __name__ == "__main__":
    main()
