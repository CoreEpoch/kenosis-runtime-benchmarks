#!/usr/bin/env python3
"""Unified-protocol Depth-Anything-V2-Small CPU benchmark and COCO accuracy audit.

Protocol:
  - Fresh isolated subprocess
  - Load model once (load_ms; includes DepthState thread-pool/buffer setup for Kenosis Runtime)
  - 1 warmup pass on the exact same 364x364 COCO val2017 image
  - 3 timed runs (median per round in round_medians_ms + final round's 3 runs_ms in last_round_runs_ms)
  - 3 alternating rounds in full scope (round 2 reverses order), 1 round in sample
  - Isolated child peak RSS via /proc/self/status VmHWM (os.wait4 fallback on Linux)
  - Accuracy: 24 COCO val2017 images (tagged in COCO metadata as Flickr Commons
    No known copyright restrictions or CC BY 2.0) scored against runner's own
    ONNX Runtime FP32 reference

Copyright 2026 Core Epoch LLC. Licensed under the Apache License, Version 2.0.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

from huggingface_hub import hf_hub_download

SCRIPT_DIR = Path(__file__).resolve().parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import common as C  # noqa: E402

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def app_map(raw):
    import numpy as np

    flat = raw.ravel()
    s = flat[:: max(flat.size // 2048, 1)]
    s = s[np.isfinite(s)]
    n = s.size
    lo = np.partition(s, int(n * 0.02))[int(n * 0.02)]
    hi = np.partition(s, min(int(n * 0.98), n - 1))[min(int(n * 0.98), n - 1)]
    return np.clip((raw - lo) / max(hi - lo, 1e-6), 0.0, 1.0) ** 1.1


def score_frame(ref, out) -> dict:
    import numpy as np

    r = ref.astype(np.float64).ravel()
    d = out.astype(np.float64).ravel()
    err = float(np.sum((r - d) ** 2))
    ok = r > 1e-6
    ratio = np.maximum(d[ok] / np.maximum(r[ok], 1e-9), r[ok] / np.maximum(d[ok], 1e-9))
    diff = np.abs(app_map(out.astype(np.float32)) - app_map(ref.astype(np.float32)))
    return {
        "snr_db": 99.0 if err == 0 else float(10.0 * np.log10(np.sum(r ** 2) / err)),
        "delta1": float(np.mean(ratio < 1.25)),
        "abs_rel": float(np.mean(np.abs(d[ok] - r[ok]) / r[ok])),
        "app_mad": float(diff.mean()),
    }


def summarize_scores(per_frame: list[dict]) -> dict:
    import numpy as np

    med = {k: round(float(np.median([p[k] for p in per_frame])), 4) for k in per_frame[0]}
    worst = {
        k: round(float(min(p[k] for p in per_frame) if k in ("snr_db", "delta1") else max(p[k] for p in per_frame)), 4)
        for k in per_frame[0]
    }
    return {"frames": len(per_frame), "median": med, "worst": worst}


def ort_worker(args: argparse.Namespace) -> None:
    import numpy as np
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = args.threads
    so.inter_op_num_threads = 1
    t0 = time.perf_counter()
    sess = ort.InferenceSession(args.model, so, providers=["CPUExecutionProvider"])
    load_ms = (time.perf_counter() - t0) * 1e3
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    hw = args.hw
    if args.eval_frames > 0:
        xs = np.fromfile(args.input_bin, dtype="<f4").reshape(args.eval_frames, 3, hw, hw)
        outs = np.empty((args.eval_frames, hw * hw), dtype="<f4")
        for i in range(args.eval_frames):
            outs[i] = sess.run([out_name], {in_name: xs[i : i + 1]})[0].reshape(-1).astype("<f4")
        outs.tofile(args.out_f32)
        print(json.dumps({"ok": True, "frames": args.eval_frames, "load_ms": round(load_ms, 2)}))
        return
    x = np.fromfile(args.input_bin, dtype="<f4").reshape(1, 3, hw, hw)
    for _ in range(args.warmup):
        sess.run([out_name], {in_name: x})
    times = []
    for _ in range(args.runs):
        tr = time.perf_counter()
        sess.run([out_name], {in_name: x})
        times.append(round((time.perf_counter() - tr) * 1e3, 2))
    print(json.dumps({"load_ms": round(load_ms, 2), "median_ms": round(statistics.median(times), 2), "runs_ms": times, "peak_rss_mb": C.vmhwm_mb()}))


def ov_worker(args: argparse.Namespace) -> None:
    import numpy as np
    import openvino as ov

    core = ov.Core()
    hw = args.hw
    cfg = {"INFERENCE_NUM_THREADS": args.threads, "PERFORMANCE_HINT": "LATENCY"}
    t0 = time.perf_counter()
    model = core.read_model(args.model)
    if model.is_dynamic():
        model.reshape([1, 3, hw, hw])
    compiled = core.compile_model(model, "CPU", cfg)
    load_ms = (time.perf_counter() - t0) * 1e3
    req = compiled.create_infer_request()
    in_port = compiled.input(0)
    out_port = compiled.output(0)
    if args.eval_frames > 0:
        xs = np.fromfile(args.input_bin, dtype="<f4").reshape(args.eval_frames, 3, hw, hw)
        outs = np.empty((args.eval_frames, hw * hw), dtype="<f4")
        for i in range(args.eval_frames):
            req.infer({in_port: xs[i : i + 1]})
            outs[i] = req.get_tensor(out_port).data.reshape(-1).astype("<f4").copy()
        outs.tofile(args.out_f32)
        print(json.dumps({"ok": True, "frames": args.eval_frames, "load_ms": round(load_ms, 2)}))
        return
    x = np.fromfile(args.input_bin, dtype="<f4").reshape(1, 3, hw, hw)
    for _ in range(args.warmup):
        req.infer({in_port: x})
    times = []
    for _ in range(args.runs):
        tr = time.perf_counter()
        req.infer({in_port: x})
        _ = req.get_tensor(out_port).data
        times.append(round((time.perf_counter() - tr) * 1e3, 2))
    print(json.dumps({"load_ms": round(load_ms, 2), "median_ms": round(statistics.median(times), 2), "runs_ms": times, "peak_rss_mb": C.vmhwm_mb()}))


def prepare_coco_tensors_subprocess(manifest_path: Path, n_images: int, hw: int, out_dir: Path) -> dict:
    """Download selected COCO val2017 JPEGs (tagged CC BY 2.0 or Flickr Commons in COCO metadata) and write NCHW float32 tensors in a child process."""
    code = r'''
import hashlib, json, sys, urllib.request
from pathlib import Path
import numpy as np
from PIL import Image

man_path, n_img, hw, out_dir = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4])
out_dir.mkdir(parents=True, exist_ok=True)
man = json.loads(man_path.read_text(encoding="utf-8"))
imgs = man["images"][:n_img]
mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

all_arr = np.empty((len(imgs), 3, hw, hw), dtype="<f4")
records = []
for i, item in enumerate(imgs):
    jpg = out_dir / item["file_name"]
    if not jpg.exists():
        req = urllib.request.Request(item["coco_url"], headers={"User-Agent": "CoreEpoch-Benchmarks/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            jpg.write_bytes(resp.read())
    sha = hashlib.sha256(jpg.read_bytes()).hexdigest()
    im = Image.open(jpg).convert("RGB").resize((hw, hw), Image.BICUBIC)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    arr = (arr.transpose(2, 0, 1) - mean) / std
    all_arr[i] = arr.astype("<f4")
    records.append({"file_name": item["file_name"], "id": item["id"], "license_name": item["license_name"], "sha256": sha})

all_path = out_dir / f"coco_eval_{len(imgs)}.f32"
one_path = out_dir / "coco_timing_0.f32"
all_arr.tofile(all_path)
all_arr[0:1].tofile(one_path)
print(json.dumps({"timing_bin": str(one_path), "eval_bin": str(all_path), "count": len(imgs), "images": records}))
'''
    out = subprocess.check_output(
        [sys.executable, "-c", code, str(manifest_path), str(n_images), str(hw), str(out_dir)],
        text=True,
    )
    return json.loads(out.splitlines()[-1])


def run(
    model_cfg: dict,
    runtime_dir: Path,
    work_dir: Path,
    out_path: Path,
    scope: str,
    repo_root: Path,
) -> dict:
    sample = scope == "sample"
    n_cpus = os.cpu_count() or 2
    threads_list = [n_cpus] if sample else ([1, n_cpus] if n_cpus > 1 else [1])
    rounds = 1 if sample else model_cfg["protocol"]["rounds_full"]
    warmup = model_cfg["protocol"]["warmup"]
    runs = model_cfg["protocol"]["runs"]
    hw = model_cfg["protocol"]["input_hw"]

    work_dir.mkdir(parents=True, exist_ok=True)
    dl_dir = work_dir / "downloads"
    dl_dir.mkdir(parents=True, exist_ok=True)

    ke_bin = runtime_dir / model_cfg["kenosis_runtime"]["binary"]
    ke_primary = runtime_dir / model_cfg["kenosis_runtime"]["model_file"]
    ke_alt = runtime_dir / model_cfg["kenosis_runtime"]["alt_model_file"]
    assert ke_bin.exists() and ke_primary.exists() and ke_alt.exists()

    pub_paths: dict[str, Path] = {}
    for arm_id, rcfg in model_cfg["rivals"].items():
        if "hf_repo" in rcfg and "hf_file" in rcfg:
            pub_paths[arm_id] = Path(hf_hub_download(
                repo_id=rcfg["hf_repo"],
                revision=rcfg["hf_revision"],
                filename=rcfg["hf_file"],
                local_dir=str(dl_dir / arm_id),
            ))

    # Prepare real public COCO val2017 image tensors inside a child process so parent RSS stays clean
    n_eval = 4 if sample else model_cfg["dataset"]["num_images_full"]
    coco_manifest_path = repo_root / model_cfg["dataset"]["manifest_file"]
    coco_info = prepare_coco_tensors_subprocess(coco_manifest_path, n_eval, hw, work_dir / "coco_imgs")
    timing_bin = coco_info["timing_bin"]
    eval_bin = coco_info["eval_bin"]

    arms = [
        {"id": "kenosis_runtime", "label": "Kenosis Runtime + Kenosis .onnx", "kind": "ke", "model": ke_primary},
        {"id": "ov_kenosis_alt", "label": "OpenVINO + Kenosis .onnx (31.6 MB)", "kind": "ov", "model": ke_alt},
        {"id": "ov_kenosis_primary", "label": "OpenVINO + Kenosis .onnx (27.0 MB)", "kind": "ov", "model": ke_primary},
        {"id": "ov_fp32", "label": "OpenVINO + Original (FP32)", "kind": "ov", "model": pub_paths["ort_fp32"]},
        {"id": "ort_kenosis_alt", "label": "ONNX Runtime + Kenosis .onnx (31.6 MB)", "kind": "ort", "model": ke_alt},
        {"id": "ort_kenosis_primary", "label": "ONNX Runtime + Kenosis .onnx (27.0 MB)", "kind": "ort", "model": ke_primary},
        {"id": "ort_fp32", "label": "ONNX Runtime + Original (FP32)", "kind": "ort", "model": pub_paths["ort_fp32"]},
        {"id": "ort_public_uint8", "label": "ONNX Runtime + public uint8", "kind": "ort", "model": pub_paths["ort_public_uint8"]},
    ]
    if not sample:
        arms.append({"id": "ov_public_uint8", "label": "OpenVINO + public uint8", "kind": "ov", "model": pub_paths["ort_public_uint8"]})

    parent_rss_before = C.vmhwm_mb()
    speed_by_threads: dict[str, dict] = {}
    ke_hashes: dict[int, str] = {}

    for thr in threads_list:
        round_rows: dict[str, list[dict]] = {a["id"]: [] for a in arms}
        for rd in range(rounds):
            order = arms if rd % 2 == 0 else list(reversed(arms))
            for arm in order:
                log_p = work_dir / f"speed_{arm['id']}_{thr}t_r{rd}.log"
                if arm["kind"] == "ke":
                    cmd = [
                        str(ke_bin), "--model", str(arm["model"]), "--mode", "int8",
                        "--input-bin", timing_bin, "--hw", str(hw),
                        "--threads", str(thr), "--warmup", str(warmup), "--runs", str(runs), "--json",
                    ]
                elif arm["kind"] == "ort":
                    cmd = [
                        sys.executable, os.path.abspath(__file__), "ort_worker",
                        "--model", str(arm["model"]), "--input-bin", timing_bin,
                        "--hw", str(hw), "--threads", str(thr), "--warmup", str(warmup), "--runs", str(runs),
                    ]
                else:
                    cmd = [
                        sys.executable, os.path.abspath(__file__), "ov_worker",
                        "--model", str(arm["model"]), "--input-bin", timing_bin,
                        "--hw", str(hw), "--threads", str(thr), "--warmup", str(warmup), "--runs", str(runs),
                    ]
                rc, _, rss = C.run_child(cmd, log_p, timeout_s=600)
                raw = log_p.read_text(encoding="utf-8", errors="replace").strip()
                log_p.unlink(missing_ok=True)
                if rc != 0:
                    if arm["kind"] == "ke":
                        raise RuntimeError(f"Kenosis Runtime Depth failed (rc={rc})")
                    raise RuntimeError(f"Depth arm {arm['id']} failed (rc={rc}): {raw[-400:]}")
                d = json.loads(raw.splitlines()[-1])
                if not d.get("peak_rss_mb") and rss:
                    d["peak_rss_mb"] = rss
                if arm["kind"] == "ke":
                    ke_hashes[thr] = d.get("out_hash", "")
                round_rows[arm["id"]].append(d)
                print(
                    f"[depth {thr}t r{rd + 1}] {arm['id']:20s}: {d['median_ms']:6.2f} ms | "
                    f"load {d['load_ms'] + d.get('state_ms', 0.0):6.1f} ms | RSS {d.get('peak_rss_mb')}",
                    flush=True,
                )

        t_summary: dict[str, dict] = {}
        ke_med = statistics.median(r["median_ms"] for r in round_rows["kenosis_runtime"])
        for arm in arms:
            rs = round_rows[arm["id"]]
            med = statistics.median(r["median_ms"] for r in rs)
            rss_vals = [r["peak_rss_mb"] for r in rs if r.get("peak_rss_mb")]
            sz = arm["model"].stat().st_size
            t_summary[arm["id"]] = {
                "label": arm["label"],
                "median_ms": round(med, 2),
                "round_medians_ms": [r["median_ms"] for r in rs],
                "last_round_runs_ms": rs[-1]["runs_ms"],
                "fps": round(1000.0 / med, 2),
                "ratio_vs_kenosis": round(med / ke_med, 2),
                "load_ms": round(statistics.median(r["load_ms"] + r.get("state_ms", 0.0) for r in rs), 1),
                "peak_rss_mb": max(rss_vals) if rss_vals else None,
                "size_bytes": sz,
                "size_mb": round(sz / 1e6, 2),
            }
        speed_by_threads[f"{thr}t"] = t_summary

    # Accuracy across the 24 selected COCO val2017 images vs runner's own ORT FP32
    import numpy as np

    acc_dir = work_dir / "acc"
    acc_dir.mkdir(exist_ok=True)
    ref_out_path = acc_dir / "ort_fp32.f32"
    rc, _, _ = C.run_child(
        [
            sys.executable, os.path.abspath(__file__), "ort_worker",
            "--model", str(pub_paths["ort_fp32"]), "--input-bin", eval_bin,
            "--hw", str(hw), "--threads", str(n_cpus), "--eval-frames", str(n_eval), "--out-f32", str(ref_out_path),
        ],
        acc_dir / "ort_fp32.log", timeout_s=600,
    )
    if rc != 0:
        raise RuntimeError(f"Depth FP32 reference eval failed (rc={rc})")
    ref_preds = np.fromfile(ref_out_path, dtype="<f4").reshape(n_eval, hw * hw)

    acc_results: dict[str, dict] = {"ort_fp32": {"reference": True, "frames": n_eval}}
    for arm in arms:
        if arm["id"] == "ort_fp32":
            continue
        out_f32 = acc_dir / f"{arm['id']}.f32"
        log_p = acc_dir / f"{arm['id']}.log"
        if arm["kind"] == "ke":
            cmd = [
                str(ke_bin), "--model", str(arm["model"]), "--mode", "int8", "--hw", str(hw),
                "--threads", str(n_cpus), "--eval-in", eval_bin, "--eval-frames", str(n_eval),
                "--eval-out", str(out_f32), "--json",
            ]
        elif arm["kind"] == "ort":
            cmd = [
                sys.executable, os.path.abspath(__file__), "ort_worker",
                "--model", str(arm["model"]), "--input-bin", eval_bin, "--hw", str(hw),
                "--threads", str(n_cpus), "--eval-frames", str(n_eval), "--out-f32", str(out_f32),
            ]
        else:
            cmd = [
                sys.executable, os.path.abspath(__file__), "ov_worker",
                "--model", str(arm["model"]), "--input-bin", eval_bin, "--hw", str(hw),
                "--threads", str(n_cpus), "--eval-frames", str(n_eval), "--out-f32", str(out_f32),
            ]
        rc, _, _ = C.run_child(cmd, log_p, timeout_s=600)
        log_p.unlink(missing_ok=True)
        if rc != 0:
            raise RuntimeError(f"Depth accuracy eval failed for {arm['id']} (rc={rc})")
        preds = np.fromfile(out_f32, dtype="<f4").reshape(n_eval, hw * hw)
        acc_results[arm["id"]] = summarize_scores([score_frame(ref_preds[i], preds[i]) for i in range(n_eval)])
        out_f32.unlink(missing_ok=True)
        print(
            f"[depth ACC] {arm['id']:20s}: med SNR={acc_results[arm['id']]['median']['snr_db']:.2f} dB "
            f"(worst {acc_results[arm['id']]['worst']['snr_db']:.2f} dB), delta1={acc_results[arm['id']]['median']['delta1']:.4f}",
            flush=True,
        )

    result = {
        "model_id": model_cfg["id"],
        "display_name": model_cfg["display_name"],
        "task": model_cfg["task"],
        "upstream_repo": model_cfg["upstream_repo"],
        "upstream_license": model_cfg["upstream_license"],
        "scope": scope,
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "github": {
            "repository": os.environ.get("GITHUB_REPOSITORY"),
            "run_id": os.environ.get("GITHUB_RUN_ID"),
            "run_attempt": os.environ.get("GITHUB_RUN_ATTEMPT"),
            "sha": os.environ.get("GITHUB_SHA"),
        },
        "machine": C.machine_info(),
        "parent_rss_before_race_mb": parent_rss_before,
        "protocol": {
            "fresh_process": True,
            "warmup": warmup,
            "runs": runs,
            "rounds": rounds,
            "alternating_order": rounds > 1,
            "threads": threads_list,
            "input_hw": hw,
            "same_real_image_all_engines": True,
            "timing_image": coco_info["images"][0],
            "dataset": model_cfg["dataset"]["description"],
            "accuracy_images": n_eval,
        },
        "runtimes": {
            "onnxruntime": C.pkg_version("onnxruntime"),
            "openvino": C.pkg_version("openvino"),
        },
        "files": {
            "kenosis_primary": {"file": ke_primary.name, "bytes": ke_primary.stat().st_size, "sha256": C.sha256(ke_primary)},
            "kenosis_alt": {"file": ke_alt.name, "bytes": ke_alt.stat().st_size, "sha256": C.sha256(ke_alt)},
            "ort_fp32": {"file": pub_paths["ort_fp32"].name, "bytes": pub_paths["ort_fp32"].stat().st_size, "sha256": C.sha256(pub_paths["ort_fp32"])},
            "ort_public_uint8": {"file": pub_paths["ort_public_uint8"].name, "bytes": pub_paths["ort_public_uint8"].stat().st_size, "sha256": C.sha256(pub_paths["ort_public_uint8"])},
        },
        "summary": speed_by_threads,
        "thread_bit_identity": (
            len(set(ke_hashes.values())) == 1 if len(ke_hashes) > 1 else None
        ),
        "accuracy_coco": acc_results,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for nm in ("ort_worker", "ov_worker"):
        p = sub.add_parser(nm)
        p.add_argument("--model", required=True)
        p.add_argument("--input-bin", required=True)
        p.add_argument("--hw", type=int, default=364)
        p.add_argument("--threads", type=int, required=True)
        p.add_argument("--warmup", type=int, default=1)
        p.add_argument("--runs", type=int, default=3)
        p.add_argument("--eval-frames", type=int, default=0)
        p.add_argument("--out-f32", default=None)
    ns = ap.parse_args()
    if ns.cmd == "ort_worker":
        ort_worker(ns)
    else:
        ov_worker(ns)
