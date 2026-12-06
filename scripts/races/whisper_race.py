#!/usr/bin/env python3
"""Unified-protocol Whisper-small CPU benchmark and LibriSpeech WER audit.

Protocol:
  - Fresh isolated subprocess
  - Load model and tokenizer once (load_ms; whisper_bench loads tokenizer.json and decodes tokens to UTF-8 text inside the timed subprocess, matching every rival)
  - 1 warmup pass on the exact same 16 kHz PCM16 LibriSpeech test-clean WAV
  - 3 timed runs on the exact same WAV (English, greedy beam=1, temperature=0.0,
    no timestamps, no previous-text context; median per round in round_medians_ms
    + final round's 3 runs_ms in last_round_runs_ms)
  - 3 alternating rounds in full scope (round 2 reverses order), 1 round in sample
  - Isolated child peak RSS via /proc/self/status VmHWM (os.wait4 fallback on Linux)
  - Accuracy: 25 distinct-speaker LibriSpeech test-clean (CC BY 4.0) human speech clips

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

SUPPRESS_TOKENS = [
    1, 2, 7, 8, 9, 10, 14, 25, 26, 27, 28, 29, 31, 58, 59, 60, 61, 62, 63, 90, 91, 92, 93, 359,
    503, 522, 542, 873, 893, 902, 918, 922, 931, 1350, 1853, 1982, 2460, 2627, 3246, 3253, 3268,
    3536, 3846, 3961, 4183, 4667, 6585, 6647, 7273, 9061, 9383, 10428, 10929, 11938, 12033, 12331,
    12562, 13793, 14157, 14635, 15265, 15618, 16553, 16604, 18362, 18956, 20075, 21675, 22520,
    26130, 26161, 26435, 28279, 29464, 31650, 32302, 32470, 36865, 42863, 47425, 49870, 50254,
    50258, 50358, 50359, 50360, 50361, 50362,
]
BEGIN_SUPPRESS = [220, 50257]
PROMPT = [50258, 50259, 50359, 50363]
EOS_ID = 50257

CHILD_PY = r'''
import json, sys, time
import numpy as np
import soundfile as sf

def vmhwm_mb():
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for ln in f:
                if ln.startswith("VmHWM:"):
                    return round(int(ln.split()[1]) / 1024.0, 1)
    except OSError:
        pass
    return None

def read_wav_16k(path):
    pcm, sr = sf.read(path, dtype="float32", always_2d=False)
    if pcm.ndim > 1:
        pcm = pcm.mean(axis=1)
    assert sr == 16000, f"expected 16000 Hz WAV, got {sr}"
    return pcm

cfg = json.loads(sys.argv[1])
rt = cfg["runtime"]
th = cfg["threads"]
warmup, runs = cfg["warmup"], cfg["runs"]
SUPPRESS = cfg["suppress"]
BEGIN_SUP = cfg["begin_suppress"]
PROMPT = cfg["prompt"]
EOS = cfg["eos"]
eval_wavs = cfg.get("eval_wavs")

if rt == "fw":
    from faster_whisper import WhisperModel
    t0 = time.perf_counter()
    m = WhisperModel(cfg["model_dir"], device="cpu", compute_type=cfg["compute_type"], cpu_threads=th)
    load_ms = (time.perf_counter() - t0) * 1e3

    def once(wav_p):
        pcm = read_wav_16k(wav_p)
        segs, _ = m.transcribe(
            pcm, language="en", beam_size=1, temperature=0.0,
            without_timestamps=True, condition_on_previous_text=False, vad_filter=False,
        )
        return " ".join(s.text.strip() for s in segs).strip()

    if eval_wavs is not None:
        print(json.dumps({"load_ms": round(load_ms, 2), "peak_rss_mb": vmhwm_mb(), "texts": [once(wp) for wp in eval_wavs]}))
        sys.exit(0)
    wav = cfg["wav"]
    txt = ""
    for _ in range(warmup):
        txt = once(wav)
    ts = []
    for _ in range(runs):
        s = time.perf_counter()
        txt = once(wav)
        ts.append(round((time.perf_counter() - s) * 1e3, 2))
    print(json.dumps({"load_ms": round(load_ms, 2), "total_ms": round(float(np.median(ts)), 2), "runs_ms": ts, "peak_rss_mb": vmhwm_mb(), "text": txt}))

elif rt == "ov_genai":
    import openvino_genai as ovg
    t0 = time.perf_counter()
    pipe = ovg.WhisperPipeline(cfg["model_dir"], "CPU", INFERENCE_NUM_THREADS=th, NUM_STREAMS=1, PERFORMANCE_HINT="LATENCY")
    gcfg = pipe.get_generation_config()
    gcfg.language = "<|en|>"
    gcfg.task = "transcribe"
    gcfg.return_timestamps = False
    gcfg.num_beams = 1
    gcfg.do_sample = False
    gcfg.max_new_tokens = 224
    pipe.set_generation_config(gcfg)
    load_ms = (time.perf_counter() - t0) * 1e3

    def once(wav_p):
        pcm = read_wav_16k(wav_p)
        res = pipe.generate(pcm, gcfg)
        return res.texts[0].strip() if hasattr(res, "texts") and res.texts else str(res).strip()

    if eval_wavs is not None:
        print(json.dumps({"load_ms": round(load_ms, 2), "peak_rss_mb": vmhwm_mb(), "texts": [once(wp) for wp in eval_wavs]}))
        sys.exit(0)
    wav = cfg["wav"]
    txt = ""
    for _ in range(warmup):
        txt = once(wav)
    ts = []
    for _ in range(runs):
        s = time.perf_counter()
        txt = once(wav)
        ts.append(round((time.perf_counter() - s) * 1e3, 2))
    print(json.dumps({"load_ms": round(load_ms, 2), "total_ms": round(float(np.median(ts)), 2), "runs_ms": ts, "peak_rss_mb": vmhwm_mb(), "text": txt}))

elif rt == "ort":
    import onnxruntime as ort
    from tokenizers import Tokenizer
    from transformers import WhisperFeatureExtractor
    t0 = time.perf_counter()
    fe = WhisperFeatureExtractor.from_pretrained(cfg["fe_dir"])
    tok = Tokenizer.from_file(cfg["tok_path"])
    so = ort.SessionOptions()
    so.intra_op_num_threads = th
    so.inter_op_num_threads = 1
    enc = ort.InferenceSession(cfg["enc"], so, providers=["CPUExecutionProvider"])
    dec = ort.InferenceSession(cfg["dec"], so, providers=["CPUExecutionProvider"])
    load_ms = (time.perf_counter() - t0) * 1e3
    dec_out_names = [o.name for o in dec.get_outputs()]
    sup_mask = np.zeros(51865, dtype=bool)
    sup_mask[SUPPRESS] = True
    beg_mask = sup_mask.copy()
    beg_mask[BEGIN_SUP] = True

    def once(wav_p):
        pcm = read_wav_16k(wav_p)
        mel = fe(pcm, sampling_rate=16000, return_tensors="np").input_features.astype(np.float32)
        enc_h = enc.run(None, {"input_features": mel})[0]
        toks = list(PROMPT)
        feed = {"input_ids": np.array([PROMPT], dtype=np.int64), "encoder_hidden_states": enc_h, "use_cache_branch": np.array([False], dtype=bool)}
        empty_kv = np.zeros((1, 12, 0, 64), dtype=np.float32)
        for l in range(12):
            feed[f"past_key_values.{l}.decoder.key"] = empty_kv
            feed[f"past_key_values.{l}.decoder.value"] = empty_kv
            feed[f"past_key_values.{l}.encoder.key"] = empty_kv
            feed[f"past_key_values.{l}.encoder.value"] = empty_kv
        outs = dec.run(None, feed)
        logits = outs[0][0, -1].copy()
        logits[beg_mask] = -1e9
        nxt = int(np.argmax(logits))
        toks.append(nxt)
        past = {name.replace("present.", "past_key_values."): outs[i] for i, name in enumerate(dec_out_names[1:], 1)}
        step = 1
        while nxt != EOS and step < 220:
            feed2 = {"input_ids": np.array([[nxt]], dtype=np.int64), "encoder_hidden_states": enc_h, "use_cache_branch": np.array([True], dtype=bool)}
            feed2.update(past)
            outs = dec.run(None, feed2)
            logits = outs[0][0, -1].copy()
            logits[sup_mask] = -1e9
            nxt = int(np.argmax(logits))
            toks.append(nxt)
            for i, name in enumerate(dec_out_names[1:], 1):
                if ".decoder." in name:
                    past[name.replace("present.", "past_key_values.")] = outs[i]
            step += 1
        return tok.decode(toks, skip_special_tokens=True).strip()

    if eval_wavs is not None:
        print(json.dumps({"load_ms": round(load_ms, 2), "peak_rss_mb": vmhwm_mb(), "texts": [once(wp) for wp in eval_wavs]}))
        sys.exit(0)
    wav = cfg["wav"]
    txt = ""
    for _ in range(warmup):
        txt = once(wav)
    ts = []
    for _ in range(runs):
        s = time.perf_counter()
        txt = once(wav)
        ts.append(round((time.perf_counter() - s) * 1e3, 2))
    print(json.dumps({"load_ms": round(load_ms, 2), "total_ms": round(float(np.median(ts)), 2), "runs_ms": ts, "peak_rss_mb": vmhwm_mb(), "text": txt}))
else:
    raise ValueError(rt)
'''


def build_wcpp(work_dir: Path, repo_root: Path, repo_url: str, commit: str) -> Path:
    bin_path = work_dir / "wcpp_bench"
    if bin_path.exists():
        return bin_path
    src = work_dir / "wcpp_src"
    bld = work_dir / "wcpp_bld"
    src.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "-C", str(src), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(src), "remote", "add", "origin", repo_url], check=True)
    subprocess.run(["git", "-C", str(src), "fetch", "-q", "--depth", "1", "origin", commit], check=True)
    subprocess.run(["git", "-C", str(src), "switch", "-q", "--detach", "FETCH_HEAD"], check=True)
    subprocess.run(
        [
            "cmake", "-S", str(src), "-B", str(bld), "-DCMAKE_BUILD_TYPE=Release",
            "-DBUILD_SHARED_LIBS=OFF", "-DWHISPER_BUILD_EXAMPLES=OFF",
            "-DWHISPER_BUILD_TESTS=OFF", "-DWHISPER_BUILD_SERVER=OFF",
            "-DGGML_OPENMP=OFF", "-DGGML_NATIVE=ON",
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    subprocess.run(
        ["cmake", "--build", str(bld), "--target", "whisper", "-j", str(os.cpu_count() or 2)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    libs = sorted(str(p) for p in bld.rglob("*.a"))
    subprocess.run(
        [
            "g++", "-O3", "-std=c++17",
            f"-I{src / 'include'}", f"-I{src / 'ggml' / 'include'}",
            str(repo_root / "native" / "wcpp_bench.cpp"),
            "-Wl,--start-group", *libs, "-Wl,--end-group",
            "-lpthread", "-lm", "-ldl",
            "-o", str(bin_path),
        ],
        check=True,
    )
    return bin_path


def sum_bytes(paths: list[Path]) -> int:
    return sum(p.stat().st_size for p in paths if p.exists())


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
    threads_list = [n_cpus] if sample else ([n_cpus, 1] if n_cpus > 1 else [1])
    rounds = 1 if sample else model_cfg["protocol"]["rounds_full"]
    warmup = model_cfg["protocol"]["warmup"]
    runs = model_cfg["protocol"]["runs"]

    work_dir.mkdir(parents=True, exist_ok=True)
    dl_dir = work_dir / "downloads"
    dl_dir.mkdir(parents=True, exist_ok=True)

    ke_bin = runtime_dir / model_cfg["kenosis_runtime"]["binary"]
    ke_enc = runtime_dir / model_cfg["kenosis_runtime"]["encoder_file"]
    ke_dec = runtime_dir / model_cfg["kenosis_runtime"]["decoder_file"]
    assert ke_bin.exists() and ke_enc.exists() and ke_dec.exists()

    # Download pinned public models
    for group_id, rcfg in model_cfg["rivals"].items():
        if "hf_files" in rcfg:
            for fn in rcfg["hf_files"]:
                hf_hub_download(
                    repo_id=rcfg["hf_repo"],
                    revision=rcfg["hf_revision"],
                    filename=fn,
                    local_dir=str(dl_dir / group_id),
                )

    wcpp_cfg = model_cfg["rivals"]["wcpp_q8_0"]
    wcpp_bin = build_wcpp(work_dir, repo_root, wcpp_cfg["source_repo"], wcpp_cfg["source_commit"])

    # Download & extract LibriSpeech test-clean (CC BY 4.0)
    ds_cfg = model_cfg["dataset"]
    n_acc = 4 if sample else ds_cfg["num_clips_full"]
    ls_parquet = Path(hf_hub_download(
        repo_id=ds_cfg["hf_repo"],
        repo_type="dataset",
        revision=ds_cfg["hf_revision"],
        filename=ds_cfg["hf_file"],
        local_dir=str(dl_dir / "librispeech"),
    ))
    ls_meta = C.extract_librispeech_subprocess(ls_parquet, work_dir / "librispeech_clips", ds_cfg["hf_revision"], n_acc_clips=n_acc)

    onnx_root = dl_dir / "ort_fp32"
    onnx_dir = onnx_root / "onnx"
    ov_dir = dl_dir / "ov_genai_int8"
    ct2_dir = dl_dir / "fw_int8"
    wcpp_model = dl_dir / "wcpp_q8_0" / "ggml-small-q8_0.bin"
    tok_path = onnx_root / "tokenizer.json"

    ov_weights = [
        ov_dir / "openvino_encoder_model.xml",
        ov_dir / "openvino_encoder_model.bin",
        ov_dir / "openvino_decoder_model.xml",
        ov_dir / "openvino_decoder_model.bin",
    ]
    arms = [
        {
            "id": "kenosis_runtime",
            "label": "Kenosis Runtime + Kenosis .onnx",
            "rt": "ke",
            "enc": str(ke_enc),
            "dec": str(ke_dec),
            "size_bytes": sum_bytes([ke_enc, ke_dec]),
        },
        {
            "id": "ov_genai_int8",
            "label": "OpenVINO GenAI (public INT8)",
            "rt": "ov_genai",
            "model_dir": str(ov_dir),
            "size_bytes": sum_bytes(ov_weights),
        },
        {
            "id": "fw_int8",
            "label": "faster-whisper (INT8)",
            "rt": "fw",
            "model_dir": str(ct2_dir),
            "compute_type": "int8",
            "size_bytes": sum_bytes([ct2_dir / "model.bin"]),
        },
        {
            "id": "wcpp_q8_0",
            "label": "whisper.cpp (Q8_0)",
            "rt": "wcpp",
            "model": str(wcpp_model),
            "size_bytes": sum_bytes([wcpp_model]),
        },
        {
            "id": "ort_int8",
            "label": "ONNX Runtime (public INT8)",
            "rt": "ort",
            "enc": str(onnx_dir / "encoder_model_int8.onnx"),
            "dec": str(onnx_dir / "decoder_model_merged_int8.onnx"),
            "size_bytes": sum_bytes([onnx_dir / "encoder_model_int8.onnx", onnx_dir / "decoder_model_merged_int8.onnx"]),
        },
        {
            "id": "ort_fp32",
            "label": "ONNX Runtime + Original (FP32)",
            "rt": "ort",
            "enc": str(onnx_dir / "encoder_model.onnx"),
            "dec": str(onnx_dir / "decoder_model_merged.onnx"),
            "size_bytes": sum_bytes([onnx_dir / "encoder_model.onnx", onnx_dir / "decoder_model_merged.onnx"]),
        },
    ]

    timing_clip = ls_meta["timing_clip"]
    wav_path = timing_clip["wav"]
    audio_s = timing_clip["duration_s"]

    parent_rss_before = C.vmhwm_mb()
    speed_by_threads: dict[str, dict] = {}
    ke_tokens_by_t: dict[int, list[int]] = {}

    for thr in threads_list:
        round_rows: dict[str, list[dict]] = {a["id"]: [] for a in arms}
        for rd in range(rounds):
            order = arms if rd % 2 == 0 else list(reversed(arms))
            for arm in order:
                log_p = work_dir / f"timing_{arm['id']}_{thr}t_r{rd}.log"
                if arm["rt"] == "ke":
                    cmd = [
                        str(ke_bin), "--enc", arm["enc"], "--dec", arm["dec"],
                        "--wav", wav_path, "--tokenizer", str(tok_path), "--mode", "int8",
                        "--threads", str(thr), "--warmup", str(warmup), "--runs", str(runs),
                    ]
                elif arm["rt"] == "wcpp":
                    cmd = [
                        str(wcpp_bin), "--model", arm["model"], "--wav", wav_path,
                        "--threads", str(thr), "--warmup", str(warmup), "--runs", str(runs),
                    ]
                else:
                    cfg = {
                        "runtime": arm["rt"], "threads": thr, "warmup": warmup, "runs": runs,
                        "wav": wav_path, "fe_dir": str(onnx_root), "tok_path": str(tok_path),
                        "suppress": SUPPRESS_TOKENS, "begin_suppress": BEGIN_SUPPRESS,
                        "prompt": PROMPT, "eos": EOS_ID,
                    }
                    if arm["rt"] == "fw":
                        cfg["model_dir"] = arm["model_dir"]
                        cfg["compute_type"] = arm["compute_type"]
                    elif arm["rt"] == "ov_genai":
                        cfg["model_dir"] = arm["model_dir"]
                    else:
                        cfg["enc"] = arm["enc"]
                        cfg["dec"] = arm["dec"]
                    cmd = [sys.executable, "-c", CHILD_PY, json.dumps(cfg)]

                rc, _, rss = C.run_child(cmd, log_p, timeout_s=600)
                raw = log_p.read_text(encoding="utf-8", errors="replace").strip()
                log_p.unlink(missing_ok=True)
                if rc != 0:
                    if arm["rt"] == "ke":
                        raise RuntimeError(f"Kenosis Runtime Whisper failed (rc={rc})")
                    raise RuntimeError(f"Whisper arm {arm['id']} failed (rc={rc}): {raw[-400:]}")
                d = json.loads(raw.splitlines()[-1])
                d.pop("kernel", None)
                if not d.get("peak_rss_mb") and rss:
                    d["peak_rss_mb"] = rss
                if arm["rt"] == "ke":
                    ke_tokens_by_t[thr] = d.get("tokens", [])
                    if "text" not in d:
                        raise RuntimeError("Kenosis Runtime Whisper output missing in-process decoded 'text'")
                round_rows[arm["id"]].append(d)
                print(
                    f"[whisper {thr}t r{rd + 1}] {arm['id']:18s}: {d['total_ms']:7.1f} ms | "
                    f"load {d['load_ms']:6.1f} ms | RSS {d.get('peak_rss_mb')}",
                    flush=True,
                )

        t_summary: dict[str, dict] = {}
        ke_med = statistics.median(r["total_ms"] for r in round_rows["kenosis_runtime"])
        for arm in arms:
            rs = round_rows[arm["id"]]
            med = statistics.median(r["total_ms"] for r in rs)
            rss_vals = [r["peak_rss_mb"] for r in rs if r.get("peak_rss_mb")]
            t_summary[arm["id"]] = {
                "label": arm["label"],
                "median_ms": round(med, 2),
                "round_medians_ms": [r["total_ms"] for r in rs],
                "last_round_runs_ms": rs[-1].get("runs_ms"),
                "audio_s": audio_s,
                "x_real_time": round(audio_s / (med / 1000.0), 2),
                "ratio_vs_kenosis": round(med / ke_med, 2),
                "load_ms": round(statistics.median(r["load_ms"] for r in rs), 1),
                "peak_rss_mb": max(rss_vals) if rss_vals else None,
                "size_bytes": arm["size_bytes"],
                "size_mb": round(arm["size_bytes"] / 1e6, 2),
            }
        speed_by_threads[f"{thr}t"] = t_summary

    # Accuracy suite on LibriSpeech test-clean clips
    clips = ls_meta["acc_clips"]
    wav_list = [c["wav"] for c in clips]
    refs = [c["ref_text"] for c in clips]
    eval_list_path = work_dir / "eval_wavs.txt"
    eval_list_path.write_text("\n".join(wav_list) + "\n", encoding="utf-8")

    acc_results: dict[str, dict] = {}
    for arm in arms:
        log_p = work_dir / f"acc_{arm['id']}.log"
        if arm["rt"] == "ke":
            cmd = [
                str(ke_bin), "--enc", arm["enc"], "--dec", arm["dec"],
                "--eval-wavs", str(eval_list_path), "--tokenizer", str(tok_path),
                "--mode", "int8", "--threads", str(n_cpus),
            ]
        elif arm["rt"] == "wcpp":
            cmd = [str(wcpp_bin), "--model", arm["model"], "--eval-wavs", str(eval_list_path), "--threads", str(n_cpus)]
        else:
            cfg = {
                "runtime": arm["rt"], "threads": n_cpus, "warmup": 0, "runs": 1,
                "eval_wavs": wav_list, "fe_dir": str(onnx_root), "tok_path": str(tok_path),
                "suppress": SUPPRESS_TOKENS, "begin_suppress": BEGIN_SUPPRESS,
                "prompt": PROMPT, "eos": EOS_ID,
            }
            if arm["rt"] == "fw":
                cfg["model_dir"] = arm["model_dir"]
                cfg["compute_type"] = arm["compute_type"]
            elif arm["rt"] == "ov_genai":
                cfg["model_dir"] = arm["model_dir"]
            else:
                cfg["enc"] = arm["enc"]
                cfg["dec"] = arm["dec"]
            cmd = [sys.executable, "-c", CHILD_PY, json.dumps(cfg)]
        rc, _, _ = C.run_child(cmd, log_p, timeout_s=1200)
        raw = log_p.read_text(encoding="utf-8", errors="replace").strip()
        log_p.unlink(missing_ok=True)
        if rc != 0:
            raise RuntimeError(f"Whisper accuracy arm {arm['id']} failed (rc={rc})")
        d = json.loads(raw.splitlines()[-1])
        texts = d["texts"]
        acc_results[arm["id"]] = C.score_transcripts(refs, texts)
        print(
            f"[whisper WER] {arm['id']:18s}: {acc_results[arm['id']]['wer_pct']:5.2f}% "
            f"({acc_results[arm['id']]['word_errors']})",
            flush=True,
        )

    thread_parity = None
    if len(ke_tokens_by_t) > 1:
        vals = list(ke_tokens_by_t.values())
        thread_parity = all(v == vals[0] for v in vals[1:])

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
            "language": "en",
            "decoding": "greedy (beam_size=1, temperature=0.0, no timestamps, no context)",
            "same_wav_all_engines": True,
            "in_process_text_decode_all_engines": True,
            "timing_clip": {
                "id": timing_clip["id"],
                "duration_s": audio_s,
                "sha256": timing_clip["sha256"],
            },
            "dataset": f"{ds_cfg['hf_repo']} ({ds_cfg['split']}, {ds_cfg['license']})",
            "accuracy_clips": n_acc,
            "accuracy_total_duration_s": ls_meta["total_acc_duration_s"],
        },
        "runtimes": {
            "onnxruntime": C.pkg_version("onnxruntime"),
            "openvino": C.pkg_version("openvino"),
            "openvino_genai": C.pkg_version("openvino-genai"),
            "openvino_tokenizers": C.pkg_version("openvino-tokenizers"),
            "faster_whisper": C.pkg_version("faster-whisper"),
            "ctranslate2": C.pkg_version("ctranslate2"),
            "whisper_normalizer": C.pkg_version("whisper-normalizer"),
            "whisper_cpp_repo": wcpp_cfg["source_repo"],
            "whisper_cpp_commit": wcpp_cfg["source_commit"],
        },
        "files": {
            "kenosis_encoder": {"file": ke_enc.name, "bytes": ke_enc.stat().st_size, "sha256": C.sha256(ke_enc)},
            "kenosis_decoder": {"file": ke_dec.name, "bytes": ke_dec.stat().st_size, "sha256": C.sha256(ke_dec)},
            "ov_genai_enc_xml": {"file": "openvino_encoder_model.xml", "bytes": (ov_dir / "openvino_encoder_model.xml").stat().st_size, "sha256": C.sha256(ov_dir / "openvino_encoder_model.xml")},
            "ov_genai_enc_bin": {"file": "openvino_encoder_model.bin", "bytes": (ov_dir / "openvino_encoder_model.bin").stat().st_size, "sha256": C.sha256(ov_dir / "openvino_encoder_model.bin")},
            "ov_genai_dec_xml": {"file": "openvino_decoder_model.xml", "bytes": (ov_dir / "openvino_decoder_model.xml").stat().st_size, "sha256": C.sha256(ov_dir / "openvino_decoder_model.xml")},
            "ov_genai_dec_bin": {"file": "openvino_decoder_model.bin", "bytes": (ov_dir / "openvino_decoder_model.bin").stat().st_size, "sha256": C.sha256(ov_dir / "openvino_decoder_model.bin")},
            "fw_int8_model": {"file": "model.bin", "bytes": (ct2_dir / "model.bin").stat().st_size, "sha256": C.sha256(ct2_dir / "model.bin")},
            "wcpp_q8_0": {"file": wcpp_model.name, "bytes": wcpp_model.stat().st_size, "sha256": C.sha256(wcpp_model)},
            "ort_int8_enc": {"file": "encoder_model_int8.onnx", "bytes": (onnx_dir / "encoder_model_int8.onnx").stat().st_size, "sha256": C.sha256(onnx_dir / "encoder_model_int8.onnx")},
            "ort_int8_dec": {"file": "decoder_model_merged_int8.onnx", "bytes": (onnx_dir / "decoder_model_merged_int8.onnx").stat().st_size, "sha256": C.sha256(onnx_dir / "decoder_model_merged_int8.onnx")},
            "ort_fp32_enc": {"file": "encoder_model.onnx", "bytes": (onnx_dir / "encoder_model.onnx").stat().st_size, "sha256": C.sha256(onnx_dir / "encoder_model.onnx")},
            "ort_fp32_dec": {"file": "decoder_model_merged.onnx", "bytes": (onnx_dir / "decoder_model_merged.onnx").stat().st_size, "sha256": C.sha256(onnx_dir / "decoder_model_merged.onnx")},
        },
        "summary": speed_by_threads,
        "thread_token_parity": thread_parity,
        "accuracy_librispeech": acc_results,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
