#!/usr/bin/env python3
"""Unified-protocol BERT text encoder CPU benchmark and cosine accuracy audit.

Supports any CLS/mean-pooled BERT encoder configured in models.json (initial entry:
BAAI/bge-small-en-v1.5).

Protocol:
  - Fresh isolated subprocess
  - Load model once (load_ms)
  - 1 warmup pass on the exact same tokenized real English inputs
  - 3 timed runs (median per round in round_medians_ms + final round's 3 runs_ms in last_round_runs_ms)
  - 3 alternating rounds in full scope (round 2 reverses order), 1 round in sample
  - Isolated child peak RSS via /proc/self/status VmHWM (os.wait4 fallback on Linux)
  - Accuracy: 64 English sentences at sequence length 64 scored for cosine similarity
    and pairwise Pearson/Spearman correlation vs ONNX Runtime FP32

Copyright 2026 Core Epoch LLC. Licensed under the Apache License, Version 2.0.
"""
from __future__ import annotations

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

CHILD_PY = r'''
import json, sys, time
import numpy as np

def vmhwm_mb():
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for ln in f:
                if ln.startswith("VmHWM:"):
                    return round(int(ln.split()[1]) / 1024.0, 1)
    except OSError:
        pass
    return None

def postprocess(raw, pool_mode, mask):
    if pool_mode == "mean":
        m = mask[:, :, None].astype(np.float32)
        s = (raw * m).sum(axis=1) / np.maximum(m.sum(axis=1), 1e-9)
        n = np.maximum(np.linalg.norm(s, axis=1, keepdims=True), 1e-12)
        return (s / n).astype(np.float32)
    elif pool_mode == "cls":
        c = raw[:, 0, :]
        n = np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-12)
        return (c / n).astype(np.float32)
    return raw.astype(np.float32)

cfg = json.loads(sys.argv[1])
rt = cfg["runtime"]
model_path = cfg["model"]
threads = cfg["threads"]
B, S = cfg["batch"], cfg["seq"]
warmup, runs = cfg["warmup"], cfg["runs"]
pool_mode = cfg["pool"]
arr = np.fromfile(cfg["inputs_bin"], dtype=np.int64).reshape(3, B, S)
ids, mask, tt = arr[0], arr[1], arr[2]

if rt == "ort":
    import onnxruntime as ort
    t0 = time.perf_counter()
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(model_path, so, providers=["CPUExecutionProvider"])
    load_ms = (time.perf_counter() - t0) * 1e3
    in_names = {i.name for i in sess.get_inputs()}
    feed = {"input_ids": ids, "attention_mask": mask}
    if "token_type_ids" in in_names:
        feed["token_type_ids"] = tt
    for _ in range(warmup):
        sess.run(None, feed)
    ts = []
    res = None
    for _ in range(runs):
        s = time.perf_counter()
        out = sess.run(None, feed)[0]
        res = postprocess(out, pool_mode, mask)
        ts.append(round((time.perf_counter() - s) * 1e3, 3))
elif rt == "ov":
    import openvino as ov
    t0 = time.perf_counter()
    core = ov.Core()
    m = core.read_model(model_path)
    in_names = [inp.any_name for inp in m.inputs]
    shape_map = {"input_ids": [B, S], "attention_mask": [B, S]}
    feed = {"input_ids": ids, "attention_mask": mask}
    if "token_type_ids" in in_names:
        shape_map["token_type_ids"] = [B, S]
        feed["token_type_ids"] = tt
    m.reshape(shape_map)
    cm = core.compile_model(m, "CPU", {"INFERENCE_NUM_THREADS": threads, "NUM_STREAMS": 1, "PERFORMANCE_HINT": "LATENCY"})
    req = cm.create_infer_request()
    load_ms = (time.perf_counter() - t0) * 1e3
    for _ in range(warmup):
        req.infer(feed)
    ts = []
    res = None
    for _ in range(runs):
        s = time.perf_counter()
        req.infer(feed)
        out = req.get_output_tensor(0).data
        res = postprocess(out, pool_mode, mask)
        ts.append(round((time.perf_counter() - s) * 1e3, 3))
else:
    raise ValueError(rt)

if cfg.get("eval_out"):
    res.astype(np.float32).tofile(cfg["eval_out"])

print(json.dumps({
    "load_ms": round(load_ms, 2),
    "median_ms": round(float(np.median(ts)), 3),
    "runs_ms": ts,
    "peak_rss_mb": vmhwm_mb(),
}))
'''


def tokenize_in_child(tok_path: Path, sentences_path: Path, out_dir: Path, batches: list[int], seq_len: int) -> dict:
    """Tokenize timing batches and 64-sentence accuracy batch inside a child process to keep parent RSS small."""
    code = r'''
import json, sys
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer

tok_p, sent_p, out_dir, batches_s, seq_len = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], int(sys.argv[5])
out_dir.mkdir(parents=True, exist_ok=True)
sents = json.loads(sent_p.read_text(encoding="utf-8"))["sentences"]
tok = Tokenizer.from_file(str(tok_p))

def encode_to(items, slen, dst):
    tok.enable_truncation(max_length=slen)
    tok.enable_padding(length=slen, pad_id=0)
    encs = tok.encode_batch(items)
    B = len(encs)
    ids = np.zeros((B, slen), dtype=np.int64)
    mask = np.zeros((B, slen), dtype=np.int64)
    tt = np.zeros((B, slen), dtype=np.int64)
    for b, e in enumerate(encs):
        ids[b] = e.ids[:slen]
        mask[b] = e.attention_mask[:slen]
        tt[b] = e.type_ids[:slen]
    np.stack([ids, mask, tt], axis=0).tofile(dst)

out = {}
for b_s in batches_s.split(","):
    B = int(b_s)
    p = out_dir / f"in_b{B}_s{seq_len}.bin"
    encode_to(sents[:B], seq_len, p)
    out[f"b{B}_s{seq_len}"] = str(p)

eval_p = out_dir / "eval_64_s64.bin"
encode_to(sents, 64, eval_p)
out["eval64"] = str(eval_p)
print(json.dumps(out))
'''
    out = subprocess.check_output(
        [sys.executable, "-c", code, str(tok_path), str(sentences_path), str(out_dir), ",".join(str(b) for b in batches), str(seq_len)],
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
    batches = [1] if sample else model_cfg["protocol"]["batches_full"]
    seq_len = model_cfg["protocol"]["seq_len"]
    rounds = 1 if sample else model_cfg["protocol"]["rounds_full"]
    warmup = model_cfg["protocol"]["warmup"]
    runs = model_cfg["protocol"]["runs"]
    pool_mode = model_cfg["protocol"]["pool"]

    work_dir.mkdir(parents=True, exist_ok=True)
    dl_dir = work_dir / "downloads"
    dl_dir.mkdir(parents=True, exist_ok=True)

    ke_bin = runtime_dir / model_cfg["kenosis_runtime"]["binary"]
    ke_onnx = runtime_dir / model_cfg["kenosis_runtime"]["model_file"]
    ke_alt_rel = model_cfg["kenosis_runtime"].get("alt_model_file")
    ke_alt = (runtime_dir / ke_alt_rel) if ke_alt_rel else ke_onnx
    assert ke_bin.exists() and ke_onnx.exists() and ke_alt.exists()

    pub_paths: dict[str, Path] = {}
    for arm_id, rcfg in model_cfg["rivals"].items():
        if "hf_repo" in rcfg and "hf_file" in rcfg:
            pub_paths[arm_id] = Path(hf_hub_download(
                repo_id=rcfg["hf_repo"],
                revision=rcfg["hf_revision"],
                filename=rcfg["hf_file"],
                local_dir=str(dl_dir / arm_id),
            ))

    tok_cfg = model_cfg["tokenizer_asset"]
    tok_path = Path(hf_hub_download(
        repo_id=tok_cfg["hf_repo"],
        revision=tok_cfg["hf_revision"],
        filename=tok_cfg["hf_file"],
        local_dir=str(dl_dir / "tokenizer"),
    ))
    sent_path = repo_root / model_cfg["dataset"]["sentences_file"]
    tok_bins = tokenize_in_child(tok_path, sent_path, work_dir / "inputs", batches, seq_len)

    alt_mb = f"{ke_alt.stat().st_size / 1e6:.1f} MB"
    alt_suffix = f" ({alt_mb})" if ke_alt != ke_onnx else " (same)"
    arms = [
        {"id": "kenosis_runtime", "label": "Kenosis Runtime + Kenosis .onnx", "rt": "ke", "model": ke_onnx},
        {"id": "ort_kenosis", "label": f"ONNX Runtime + Kenosis .onnx{alt_suffix}", "rt": "ort", "model": ke_alt},
        {"id": "ort_xenova_int8", "label": "ONNX Runtime + public INT8 (Xenova)", "rt": "ort", "model": pub_paths["ort_xenova_int8"]},
        {"id": "ort_xenova_q8", "label": "ONNX Runtime + Xenova quantized", "rt": "ort", "model": pub_paths["ort_xenova_q8"]},
        {"id": "ov_kenosis", "label": f"OpenVINO + Kenosis .onnx{alt_suffix}", "rt": "ov", "model": ke_alt},
        {"id": "ort_fp32", "label": "ONNX Runtime + Original (FP32)", "rt": "ort", "model": pub_paths["ort_fp32"]},
        {"id": "ov_fp32", "label": "OpenVINO + Original (FP32)", "rt": "ov", "model": pub_paths["ort_fp32"]},
    ]
    if "ort_qdrant_opt" in pub_paths:
        arms.insert(4, {"id": "ort_qdrant_opt", "label": "ONNX Runtime + Qdrant optimized", "rt": "ort", "model": pub_paths["ort_qdrant_opt"]})

    parent_rss_before = C.vmhwm_mb()
    speed: dict[str, dict] = {}
    ke_hashes: dict[str, dict[int, str]] = {}

    for B in batches:
        bkey = f"b{B}_s{seq_len}"
        in_bin = tok_bins[bkey]
        speed[bkey] = {}
        ke_hashes[bkey] = {}
        for thr in threads_list:
            round_rows: dict[str, list[dict]] = {a["id"]: [] for a in arms}
            for rd in range(rounds):
                order = arms if rd % 2 == 0 else list(reversed(arms))
                for arm in order:
                    log_p = work_dir / f"speed_{arm['id']}_{bkey}_{thr}t_r{rd}.log"
                    if arm["rt"] == "ke":
                        cmd = [
                            str(ke_bin), "--model", str(arm["model"]), "--mode", "int8",
                            "--pool", pool_mode, "--threads", str(thr),
                            "--batch", str(B), "--seq", str(seq_len),
                            "--warmup", str(warmup), "--runs", str(runs),
                            "--inputs-bin", in_bin,
                        ]
                    else:
                        cfg = {
                            "runtime": arm["rt"], "model": str(arm["model"]),
                            "threads": thr, "batch": B, "seq": seq_len,
                            "warmup": warmup, "runs": runs, "pool": pool_mode,
                            "inputs_bin": in_bin,
                        }
                        cmd = [sys.executable, "-c", CHILD_PY, json.dumps(cfg)]
                    rc, _, rss = C.run_child(cmd, log_p, timeout_s=300)
                    raw = log_p.read_text(encoding="utf-8", errors="replace").strip()
                    log_p.unlink(missing_ok=True)
                    if rc != 0:
                        if arm["rt"] == "ke":
                            raise RuntimeError(f"Kenosis Runtime BERT failed (rc={rc})")
                        raise RuntimeError(f"BERT arm {arm['id']} failed (rc={rc}): {raw[-400:]}")
                    d = json.loads(raw.splitlines()[-1])
                    d.pop("kernel", None)
                    if not d.get("peak_rss_mb") and rss:
                        d["peak_rss_mb"] = rss
                    if arm["rt"] == "ke":
                        ke_hashes[bkey][thr] = d.get("out_hash", "")
                    round_rows[arm["id"]].append(d)
                    print(
                        f"[bert {bkey} {thr}t r{rd + 1}] {arm['id']:18s}: {d['median_ms']:7.2f} ms | "
                        f"load {d['load_ms']:6.1f} ms | RSS {d.get('peak_rss_mb')}",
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
                    "median_ms": round(med, 3),
                    "round_medians_ms": [r["median_ms"] for r in rs],
                    "last_round_runs_ms": rs[-1].get("runs_ms"),
                    "load_ms": round(statistics.median(r["load_ms"] for r in rs), 1),
                    "peak_rss_mb": max(rss_vals) if rss_vals else None,
                    "ratio_vs_kenosis": round(med / ke_med, 2),
                    "size_bytes": sz,
                    "size_mb": round(sz / 1e6, 2),
                }
            speed[bkey][f"{thr}t"] = t_summary

    # Accuracy on 64 real sentences (64 x 64 tokens)
    import numpy as np
    from scipy.stats import pearsonr, spearmanr

    eval_bin = tok_bins["eval64"]
    acc_dir = work_dir / "acc"
    acc_dir.mkdir(exist_ok=True)
    ref_vec = None
    acc_results: dict[str, dict] = {}
    eval_order = [a for a in arms if a["id"] == "ort_fp32"] + [a for a in arms if a["id"] != "ort_fp32"]
    for arm in eval_order:
        out_f = acc_dir / f"{arm['id']}.f32"
        log_p = acc_dir / f"{arm['id']}.log"
        if arm["rt"] == "ke":
            cmd = [
                str(ke_bin), "--model", str(arm["model"]), "--mode", "int8",
                "--pool", pool_mode, "--threads", str(n_cpus),
                "--batch", "64", "--seq", "64", "--warmup", "1", "--runs", "1",
                "--inputs-bin", eval_bin, "--eval-out", str(out_f),
            ]
        else:
            cfg = {
                "runtime": arm["rt"], "model": str(arm["model"]),
                "threads": n_cpus, "batch": 64, "seq": 64,
                "warmup": 1, "runs": 1, "pool": pool_mode,
                "inputs_bin": eval_bin, "eval_out": str(out_f),
            }
            cmd = [sys.executable, "-c", CHILD_PY, json.dumps(cfg)]
        rc, _, _ = C.run_child(cmd, log_p, timeout_s=300)
        log_p.unlink(missing_ok=True)
        if rc != 0:
            raise RuntimeError(f"BERT accuracy arm {arm['id']} failed (rc={rc})")
        vec = np.fromfile(out_f, dtype=np.float32).reshape(64, -1)
        out_f.unlink(missing_ok=True)
        if arm["id"] == "ort_fp32":
            ref_vec = vec
            acc_results[arm["id"]] = {"reference": True, "sentences": 64}
        else:
            cos = (ref_vec * vec).sum(axis=1)
            sim_ref = ref_vec @ ref_vec.T
            sim_cand = vec @ vec.T
            iu = np.triu_indices(64, k=1)
            rp, _ = pearsonr(sim_ref[iu], sim_cand[iu])
            rs_v, _ = spearmanr(sim_ref[iu], sim_cand[iu])
            acc_results[arm["id"]] = {
                "sentences": 64,
                "mean_cos_vs_fp32": round(float(np.mean(cos)), 6),
                "min_cos_vs_fp32": round(float(np.min(cos)), 6),
                "pairwise_pearson": round(float(rp), 6),
                "pairwise_spearman": round(float(rs_v), 6),
            }
            print(f"[bert ACC] {arm['id']:18s}: cos={acc_results[arm['id']]['mean_cos_vs_fp32']:.6f}", flush=True)

    files_meta = {"kenosis_onnx": {"file": ke_onnx.name, "bytes": ke_onnx.stat().st_size, "sha256": C.sha256(ke_onnx)}}
    if ke_alt != ke_onnx:
        files_meta["kenosis_alt_onnx"] = {"file": ke_alt.name, "bytes": ke_alt.stat().st_size, "sha256": C.sha256(ke_alt)}
    for k, p in pub_paths.items():
        files_meta[k] = {"file": p.name, "bytes": p.stat().st_size, "sha256": C.sha256(p)}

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
            "batches": batches,
            "seq_len": seq_len,
            "same_real_tokens_all_engines": True,
            "dataset": model_cfg["dataset"]["description"],
            "accuracy_sentences": 64,
            "accuracy_seq_len": 64,
        },
        "runtimes": {
            "onnxruntime": C.pkg_version("onnxruntime"),
            "openvino": C.pkg_version("openvino"),
        },
        "files": files_meta,
        "summary": speed,
        "thread_bit_identity": (
            all(len(set(h.values())) == 1 for h in ke_hashes.values())
            if all(len(h) > 1 for h in ke_hashes.values())
            else None
        ),
        "accuracy_64_sentences": acc_results,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
