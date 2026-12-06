#!/usr/bin/env python3
"""Unified-protocol Kokoro-82M CPU benchmark and WER audit.

Protocol:
  - Fresh isolated subprocess
  - Load model once (load_ms; kokoro_bench times KokoroModel::load_with_config before KokoroState::with_threads)
  - 1 warmup pass on the same IPA phoneme input and bm_george voice vector
  - 3 timed runs (median per round in round_medians_ms + final round's 3 runs_ms in last_round_runs_ms)
  - 3 alternating rounds in full scope (round 2 reverses order), 1 round in sample
  - Isolated child peak RSS via /proc/self/status VmHWM (os.wait4 fallback on Linux)
  - Accuracy: LibriSpeech test-clean (CC BY 4.0) sentences synthesized with the
    exact same IPA phonemes and scored with faster-whisper base.en

Copyright 2026 Core Epoch LLC. Licensed under the Apache License, Version 2.0.

Notice of third-party code adapted in this file:
  The English eSpeak-to-Kokoro IPA replacement rules in `espeak_to_kokoro_ipa`
  are adapted from `hexgrad/misaki` (`misaki/espeak.py`, Copyright hexgrad,
  Apache License, Version 2.0) and modified by Core Epoch LLC to run against the
  standalone `espeak-ng` CLI subprocess without linking libespeak-ng.
"""
from __future__ import annotations

import argparse
import array
import ctypes
import json
import os
import re
import statistics
import struct
import subprocess
import sys
import time
from pathlib import Path

from huggingface_hub import hf_hub_download

SCRIPT_DIR = Path(__file__).resolve().parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import common as C  # noqa: E402

SR = 24000


def espeak_to_kokoro_ipa(text: str, vocab: dict[str, int], voice: str = "en-gb") -> tuple[str, list[int]]:
    """Phonemize English text with espeak-ng and apply standard Kokoro en-GB IPA mapping."""
    punct_set = set(";:,.!?—…\"“”()")
    out_parts: list[str] = []
    chunk: list[str] = []

    def flush() -> None:
        if not chunk:
            return
        seg = "".join(chunk).strip()
        chunk.clear()
        if not seg:
            return
        res = subprocess.run(
            ["espeak-ng", "-v", voice, "-q", "--ipa=3", "--tie=^", seg],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        ps = " ".join(res.stdout.split())
        if out_parts and not out_parts[-1].endswith(" "):
            out_parts.append(" ")
        out_parts.append(ps)

    for ch in text:
        if ch in punct_set:
            spaced = bool(chunk) and chunk[-1] == " "
            flush()
            if spaced and out_parts and not out_parts[-1].endswith(" "):
                out_parts.append(" ")
            out_parts.append(ch)
        else:
            chunk.append(ch)
    flush()

    ps = re.sub(r"\([a-z-]+\)", "", "".join(out_parts))
    # Standard Kokoro English eSpeak-to-IPA replacements (longest match first)
    repls = [
        ("ʔˌn\u0329", "ʔn"),
        ("ʔn\u0329", "ʔn"),
        ("a^ɪ", "I"),
        ("a^ʊ", "W"),
        ("d^ʒ", "ʤ"),
        ("e^ɪ", "A"),
        ("t^ʃ", "ʧ"),
        ("ɔ^ɪ", "Y"),
        ("ə^l", "ᵊl"),
        ("ʲo", "jo"),
        ("ʲə", "jə"),
        ("e", "A"),
        ("ʲ", ""),
        ("ɚ", "əɹ"),
        ("r", "ɹ"),
        ("x", "k"),
        ("ç", "k"),
        ("ɐ", "ə"),
        ("ɬ", "l"),
        ("\u0303", ""),
    ]
    for src, dst in repls:
        ps = ps.replace(src, dst)
    ps = re.sub(r"(\S)\u0329", r"ᵊ\1", ps).replace("\u0329", "")
    # en-GB specific rules
    ps = ps.replace("e^ə", "ɛː").replace("iə", "ɪə").replace("ə^ʊ", "Q")
    ps = ps.replace("o", "ɔ").replace("ɾ", "T").replace("ʔ", "t")
    ps = ps.replace("^", "").replace("-", "").replace("g", "ɡ")
    ps = " ".join(ps.split())

    filtered = "".join(ch for ch in ps if ch in vocab)
    toks = [vocab[ch] for ch in filtered][:510]
    filtered = filtered[: len(toks)]
    return filtered, [0] + toks + [0]


def slice_voice_style(voice_bin_bytes: bytes, n_phonemes: int) -> bytes:
    """Slice 256-float style vector for phoneme count from standard Kokoro voice table."""
    max_idx = (len(voice_bin_bytes) // (256 * 4)) - 1
    idx = min(max(n_phonemes, 0), max_idx)
    off = idx * 256 * 4
    return voice_bin_bytes[off : off + 256 * 4]


def write_wav_pcm16(path: Path, f32_bytes: bytes, sr: int = SR) -> None:
    floats = array.array("f")
    floats.frombytes(f32_bytes)
    pcm16 = array.array(
        "h",
        (max(-32767, min(32767, int(round(max(-1.0, min(1.0, v)) * 32767.0)))) for v in floats),
    )
    data = pcm16.tobytes()
    hdr = (
        b"RIFF"
        + struct.pack("<I", 36 + len(data))
        + b"WAVEfmt "
        + struct.pack("<IHHIIHH", 16, 1, 1, sr, sr * 2, 2, 16)
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(hdr + b"data" + struct.pack("<I", len(data)) + data)


def clean_omp_env(lib_path: str | Path | None = None) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(("OMP_", "GOMP_", "KMP_"))}
    if lib_path:
        ld = str(Path(lib_path).resolve().parent)
        env["LD_LIBRARY_PATH"] = f"{ld}:{env['LD_LIBRARY_PATH']}" if env.get("LD_LIBRARY_PATH") else ld
    return env


def ort_worker(args: argparse.Namespace) -> None:
    import numpy as np
    import onnxruntime as ort

    ids = np.array(
        [[int(x) for x in Path(args.ids_file).read_text(encoding="utf-8").split(",") if x.strip()]],
        dtype=np.int64,
    )
    style = np.frombuffer(Path(args.style_bin).read_bytes(), dtype="<f4").reshape(1, 256)
    speed = np.array([1.0], dtype=np.float32)
    so = ort.SessionOptions()
    so.intra_op_num_threads = args.threads
    so.inter_op_num_threads = 1
    t0 = time.perf_counter()
    sess = ort.InferenceSession(args.model, so, providers=["CPUExecutionProvider"])
    load_ms = (time.perf_counter() - t0) * 1e3
    in_names = [i.name for i in sess.get_inputs()]
    out_name = sess.get_outputs()[0].name
    feeds = {}
    for nm in in_names:
        if "id" in nm or "tok" in nm:
            feeds[nm] = ids
        elif "style" in nm:
            feeds[nm] = style
        elif "speed" in nm:
            feeds[nm] = speed
    if len(feeds) != 3:
        feeds = {in_names[0]: ids, in_names[1]: style, in_names[2]: speed}
    for _ in range(args.warmup):
        sess.run([out_name], feeds)
    times = []
    wav = None
    for _ in range(args.runs):
        tr = time.perf_counter()
        wav = sess.run([out_name], feeds)[0].reshape(-1).astype(np.float32)
        times.append(round((time.perf_counter() - tr) * 1e3, 2))
    print(json.dumps({
        "load_ms": round(load_ms, 2),
        "median_ms": round(statistics.median(times), 2),
        "runs_ms": times,
        "audio_s": round(wav.size / SR, 3),
        "samples": int(wav.size),
        "peak_rss_mb": C.vmhwm_mb(),
    }))


def ort_batch_worker(args: argparse.Namespace) -> None:
    import numpy as np
    import onnxruntime as ort
    import soundfile as sf

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    so = ort.SessionOptions()
    so.intra_op_num_threads = args.threads
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(args.model, so, providers=["CPUExecutionProvider"])
    in_names = [i.name for i in sess.get_inputs()]
    out_name = sess.get_outputs()[0].name
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for row in manifest:
        ids = np.array(
            [[int(x) for x in Path(row["ids_file"]).read_text(encoding="utf-8").split(",") if x.strip()]],
            dtype=np.int64,
        )
        style = np.frombuffer(Path(row["style_bin"]).read_bytes(), dtype="<f4").reshape(1, 256)
        speed = np.array([1.0], dtype=np.float32)
        feeds = {}
        for nm in in_names:
            if "id" in nm or "tok" in nm:
                feeds[nm] = ids
            elif "style" in nm:
                feeds[nm] = style
            elif "speed" in nm:
                feeds[nm] = speed
        if len(feeds) != 3:
            feeds = {in_names[0]: ids, in_names[1]: style, in_names[2]: speed}
        wav = sess.run([out_name], feeds)[0].reshape(-1).astype(np.float32)
        sf.write(str(out_dir / f"{row['idx']:02d}.wav"), wav, SR, subtype="PCM_16")
    print(json.dumps({"ok": True, "count": len(manifest)}))


def acpp_worker(args: argparse.Namespace) -> None:
    """Isolated worker for upstream 0xShug0/audio.cpp kokoro_tts."""
    class ModelConfig(ctypes.Structure):
        _fields_ = [
            ("family_hint", ctypes.c_char_p),
            ("config_id", ctypes.c_char_p),
            ("weight_id", ctypes.c_char_p),
            ("model_spec_override", ctypes.c_char_p),
        ]

    class BackendConfig(ctypes.Structure):
        _fields_ = [("backend", ctypes.c_char_p), ("device", ctypes.c_int), ("threads", ctypes.c_int)]

    proto = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
    os.dup2(2, 1)

    def emit(obj: dict) -> None:
        proto.write(json.dumps(obj) + "\n")
        proto.flush()

    lib = ctypes.CDLL(str(Path(args.lib).resolve()))
    vp, st, cs = ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p
    fp = ctypes.POINTER(ctypes.c_float)

    def fn(name: str, res, *argtypes):
        f = getattr(lib, name)
        f.restype, f.argtypes = res, list(argtypes)
        return f

    last_error = fn("audiocpp_last_error", cs)
    options_create = fn("audiocpp_options_create", vp)
    options_free = fn("audiocpp_options_free", None, vp)
    registry_create = fn("audiocpp_registry_create", st, cs, ctypes.POINTER(vp))
    model_load = fn("audiocpp_model_load", st, vp, cs, ctypes.POINTER(ModelConfig), vp, ctypes.POINTER(vp))
    session_create = fn("audiocpp_session_create", st, vp, cs, cs, ctypes.POINTER(BackendConfig), vp, ctypes.POINTER(vp))
    session_run = fn("audiocpp_session_run", st, vp, vp, ctypes.POINTER(vp))
    request_create = fn("audiocpp_request_create", vp)
    request_free = fn("audiocpp_request_free", None, vp)
    request_set_text = fn("audiocpp_request_set_text", st, vp, cs, cs)
    request_set_option = fn("audiocpp_request_set_option", st, vp, cs, cs)
    request_set_option_array = fn("audiocpp_request_set_option_array", st, vp, cs, ctypes.POINTER(cs), ctypes.c_size_t)
    result_audio = fn("audiocpp_result_audio", st, vp, ctypes.POINTER(fp), ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(st), ctypes.POINTER(st))
    result_free = fn("audiocpp_result_free", None, vp)

    def check(status: int, what: str) -> None:
        if status != 0:
            raise RuntimeError(f"{what}: status {status}: {last_error().decode('utf-8', 'replace')}")

    try:
        t0 = time.perf_counter()
        reg = vp()
        check(registry_create(None, ctypes.byref(reg)), "registry_create")
        lo = options_create()
        mc = ModelConfig(b"kokoro_tts", None, None, str(args.spec).encode())
        model = vp()
        try:
            check(model_load(reg, str(args.model).encode(), ctypes.byref(mc), lo, ctypes.byref(model)), "model_load")
        finally:
            options_free(lo)
        so = options_create()
        try:
            sess = vp()
            check(
                session_create(model, b"tts", b"offline", ctypes.byref(BackendConfig(b"cpu", 0, args.threads)), so, ctypes.byref(sess)),
                "session_create",
            )
        finally:
            options_free(so)
        load_ms = (time.perf_counter() - t0) * 1e3
    except Exception as exc:
        emit({"status": "error", "error": repr(exc)})
        sys.exit(1)

    emit({"status": "ready", "load_ms": round(load_ms, 2)})

    for raw in sys.stdin:
        if not raw.strip():
            continue
        q = json.loads(raw)
        try:
            t0 = time.perf_counter()
            req = request_create()
            try:
                check(request_set_text(req, q.get("text", " ").encode("utf-8"), b"en-gb"), "request_set_text")
                check(request_set_option(req, b"voice_id", args.voice.encode("utf-8")), "voice_id")
                check(request_set_option(req, b"speed", b"1.0"), "speed")
                check(request_set_option(req, b"seed", b"42"), "seed")
                if q.get("phonemes"):
                    arr = (cs * 1)(q["phonemes"].encode("utf-8"))
                    check(request_set_option_array(req, b"phonemes", arr, 1), "phonemes")
                res = vp()
                check(session_run(sess, req, ctypes.byref(res)), "session_run")
                try:
                    ptr, n, sr, ch = fp(), ctypes.c_size_t(), ctypes.c_int(), ctypes.c_int()
                    check(result_audio(res, ctypes.byref(ptr), ctypes.byref(n), ctypes.byref(sr), ctypes.byref(ch)), "result_audio")
                    data = ctypes.string_at(ptr, n.value * ch.value * 4)
                finally:
                    result_free(res)
            finally:
                request_free(req)
            run_ms = (time.perf_counter() - t0) * 1e3
            if q.get("wav_out"):
                write_wav_pcm16(Path(q["wav_out"]), data, sr.value)
            emit({
                "ok": True,
                "ms": round(run_ms, 2),
                "samples": n.value,
                "audio_s": round(n.value / sr.value, 3) if sr.value else 0.0,
                "peak_rss_mb": C.vmhwm_mb(),
            })
        except Exception as exc:
            emit({"ok": False, "error": repr(exc)})


def run_acpp_timed(
    acpp_lib: Path,
    acpp_model: Path,
    acpp_spec: Path,
    threads: int,
    text: str,
    phonemes: str,
    warmup: int,
    runs: int,
    log_path: Path,
) -> tuple[dict, float | None]:
    cmd = [
        sys.executable,
        os.path.abspath(__file__),
        "acpp_worker",
        "--lib", str(acpp_lib),
        "--model", str(acpp_model),
        "--spec", str(acpp_spec),
        "--threads", str(threads),
        "--voice", "bm_george",
    ]
    with open(log_path, "wb") as err_f:
        proc = subprocess.Popen(
            cmd,
            env=clean_omp_env(acpp_lib),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err_f,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        assert proc.stdin and proc.stdout
        ready = json.loads(proc.stdout.readline())
        if ready.get("status") != "ready":
            proc.kill()
            proc.wait()
            raise RuntimeError(f"audio.cpp ready failed: {ready}")
        req = json.dumps({"text": text, "phonemes": phonemes}) + "\n"
        for _ in range(warmup):
            proc.stdin.write(req)
            proc.stdin.flush()
            r = json.loads(proc.stdout.readline())
            if not r.get("ok"):
                proc.kill()
                proc.wait()
                raise RuntimeError(f"audio.cpp warmup failed: {r}")
        times = []
        last = None
        for _ in range(runs):
            proc.stdin.write(req)
            proc.stdin.flush()
            r = json.loads(proc.stdout.readline())
            if not r.get("ok"):
                proc.kill()
                proc.wait()
                raise RuntimeError(f"audio.cpp run failed: {r}")
            times.append(r["ms"])
            last = r
        proc.stdin.close()
        rss = None
        if hasattr(os, "wait4"):
            _, _, ru = os.wait4(proc.pid, 0)
            rss = round(ru.ru_maxrss / 1024.0, 1)
        else:
            proc.wait()
        return {
            "load_ms": ready["load_ms"],
            "median_ms": round(statistics.median(times), 2),
            "runs_ms": times,
            "audio_s": last["audio_s"],
            "samples": last["samples"],
            "peak_rss_mb": last.get("peak_rss_mb") or rss,
        }, last.get("peak_rss_mb") or rss


def build_acpp(work_dir: Path, repo_url: str, commit: str) -> tuple[Path, Path]:
    src = work_dir / "acpp_src"
    bld = work_dir / "acpp_bld"
    lib = bld / "bin" / "libaudiocpp.so"
    if lib.exists():
        return lib, src / "model_specs"
    src.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", str(src)], check=True)
    subprocess.run(["git", "-C", str(src), "remote", "add", "origin", repo_url], check=True)
    subprocess.run(["git", "-C", str(src), "fetch", "-q", "--depth", "1", "origin", commit], check=True)
    subprocess.run(["git", "-C", str(src), "switch", "-q", "--detach", "FETCH_HEAD"], check=True)
    env = os.environ.copy()
    subprocess.run(
        [
            "cmake", "-S", str(src), "-B", str(bld), "-G", "Ninja",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DAUDIOCPP_BUILD_C_API=ON",
            "-DENGINE_ENABLE_NATIVE_CPU=ON",
            "-DENGINE_ENABLE_CUDA=OFF",
            "-DENGINE_ENABLE_VULKAN=OFF",
            "-DAUDIOCPP_MODEL_SET=custom",
            "-DAUDIOCPP_MODELS=kokoro_tts",
        ],
        env=env,
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    subprocess.run(
        ["cmake", "--build", str(bld), "--parallel", str(os.cpu_count() or 2), "--target", "audiocpp"],
        env=env,
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    assert lib.exists(), f"Missing built {lib}"
    return lib, src / "model_specs"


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

    work_dir.mkdir(parents=True, exist_ok=True)
    dl_dir = work_dir / "downloads"
    dl_dir.mkdir(parents=True, exist_ok=True)

    # 1. Resolve private Kenosis binary + pre-quantized ONNX file
    ke_bin = runtime_dir / model_cfg["kenosis_runtime"]["binary"]
    ke_onnx = runtime_dir / model_cfg["kenosis_runtime"]["model_file"]
    assert ke_bin.exists(), f"Missing runtime binary: {ke_bin.name}"
    assert ke_onnx.exists(), f"Missing Kenosis model: {ke_onnx.name}"

    # 2. Download pinned public models & voice/tokenizer files
    pub_paths: dict[str, Path] = {}
    for arm_id, rcfg in model_cfg["rivals"].items():
        if sample and rcfg.get("full_only"):
            continue
        if "hf_repo" in rcfg and "hf_file" in rcfg:
            p = Path(hf_hub_download(
                repo_id=rcfg["hf_repo"],
                revision=rcfg["hf_revision"],
                filename=rcfg["hf_file"],
                local_dir=str(dl_dir / arm_id),
            ))
            pub_paths[arm_id] = p

    voice_cfg = model_cfg["voice_asset"]
    voice_bin_path = Path(hf_hub_download(
        repo_id=voice_cfg["hf_repo"],
        revision=voice_cfg["hf_revision"],
        filename=voice_cfg["voice_file"],
        local_dir=str(dl_dir / "voice"),
    ))
    tok_json_path = Path(hf_hub_download(
        repo_id=voice_cfg["hf_repo"],
        revision=voice_cfg["hf_revision"],
        filename=voice_cfg["tokenizer_file"],
        local_dir=str(dl_dir / "voice"),
    ))
    vocab = json.loads(tok_json_path.read_text(encoding="utf-8"))["model"]["vocab"]
    voice_bytes = voice_bin_path.read_bytes()

    # Build upstream audio.cpp
    acpp_cfg = model_cfg["rivals"]["audiocpp_q8_0"]
    acpp_lib, acpp_spec = build_acpp(work_dir, acpp_cfg["source_repo"], acpp_cfg["source_commit"])

    # 3. Prepare timing line (Core Epoch original 25-word sentence)
    timing_text = model_cfg["timing_text"]
    timing_ipa, timing_ids = espeak_to_kokoro_ipa(timing_text, vocab)
    timing_ids_path = work_dir / "timing_ids.txt"
    timing_style_path = work_dir / "timing_style.bin"
    timing_ids_path.write_text(",".join(str(x) for x in timing_ids), encoding="utf-8")
    timing_style_path.write_bytes(slice_voice_style(voice_bytes, len(timing_ids) - 2))

    # 4. Run alternating-round speed race BEFORE importing numpy/faster-whisper in parent
    parent_rss_before = C.vmhwm_mb()
    arms = [
        {"id": "kenosis_runtime", "label": "Kenosis Runtime + Kenosis .onnx", "kind": "ke", "model": ke_onnx},
        {"id": "ort_kenosis", "label": "ONNX Runtime + Kenosis .onnx (same)", "kind": "ort", "model": ke_onnx},
        {"id": "ort_public_uint8", "label": "ONNX Runtime + public uint8", "kind": "ort", "model": pub_paths["ort_public_uint8"]},
        {"id": "ort_fp32", "label": "ONNX Runtime + Original (FP32)", "kind": "ort", "model": pub_paths["ort_fp32"]},
        {"id": "audiocpp_q8_0", "label": "audio.cpp (Q8_0 GGUF)", "kind": "acpp", "model": pub_paths["audiocpp_q8_0"]},
    ]
    if not sample and "ort_public_quantized" in pub_paths:
        arms.insert(3, {
            "id": "ort_public_quantized",
            "label": "ONNX Runtime + public quantized",
            "kind": "ort",
            "model": pub_paths["ort_public_quantized"],
        })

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
                        str(ke_bin),
                        "--model", str(arm["model"]),
                        "--mode", "int8",
                        "--ids-file", str(timing_ids_path),
                        "--style-bin", str(timing_style_path),
                        "--threads", str(thr),
                        "--warmup", str(warmup),
                        "--runs", str(runs),
                        "--json",
                    ]
                    rc, _wall, rss = C.run_child(cmd, log_p, timeout_s=600)
                    raw = log_p.read_text(encoding="utf-8", errors="replace").strip()
                    log_p.unlink(missing_ok=True)
                    if rc != 0:
                        raise RuntimeError(f"Kenosis Runtime Kokoro exited with code {rc}")
                    d = json.loads(raw.splitlines()[-1])
                    if not d.get("peak_rss_mb") and rss:
                        d["peak_rss_mb"] = rss
                    ke_hashes[thr] = d.get("hash", "")
                elif arm["kind"] == "ort":
                    cmd = [
                        sys.executable, os.path.abspath(__file__), "ort_worker",
                        "--model", str(arm["model"]),
                        "--ids-file", str(timing_ids_path),
                        "--style-bin", str(timing_style_path),
                        "--threads", str(thr),
                        "--warmup", str(warmup),
                        "--runs", str(runs),
                    ]
                    rc, _wall, rss = C.run_child(cmd, log_p, timeout_s=600)
                    raw = log_p.read_text(encoding="utf-8", errors="replace").strip()
                    log_p.unlink(missing_ok=True)
                    if rc != 0:
                        raise RuntimeError(f"ORT Kokoro {arm['id']} failed (rc={rc}): {raw[-400:]}")
                    d = json.loads(raw.splitlines()[-1])
                    if not d.get("peak_rss_mb") and rss:
                        d["peak_rss_mb"] = rss
                else:
                    d, rss = run_acpp_timed(
                        acpp_lib, arm["model"], acpp_spec, thr,
                        timing_text, timing_ipa, warmup, runs, log_p,
                    )
                    log_p.unlink(missing_ok=True)
                    d["peak_rss_mb"] = rss
                round_rows[arm["id"]].append(d)
                print(
                    f"[kokoro {thr}t r{rd + 1}] {arm['id']:22s}: {d['median_ms']:7.2f} ms | "
                    f"load {d['load_ms']:6.1f} ms | RSS {d.get('peak_rss_mb')}",
                    flush=True,
                )

        t_summary: dict[str, dict] = {}
        ke_med = statistics.median(r["median_ms"] for r in round_rows["kenosis_runtime"])
        for arm in arms:
            rs = round_rows[arm["id"]]
            med = statistics.median(r["median_ms"] for r in rs)
            audio_s = rs[0]["audio_s"]
            rss_vals = [r["peak_rss_mb"] for r in rs if r.get("peak_rss_mb")]
            sz = arm["model"].stat().st_size
            t_summary[arm["id"]] = {
                "label": arm["label"],
                "median_ms": round(med, 2),
                "round_medians_ms": [r["median_ms"] for r in rs],
                "last_round_runs_ms": rs[-1]["runs_ms"],
                "audio_s": audio_s,
                "x_real_time": round(audio_s / (med / 1000.0), 2),
                "ratio_vs_kenosis": round(med / ke_med, 2),
                "load_ms": round(statistics.median(r["load_ms"] for r in rs), 1),
                "peak_rss_mb": max(rss_vals) if rss_vals else None,
                "size_bytes": sz,
                "size_mb": round(sz / 1e6, 2),
            }
        speed_by_threads[f"{thr}t"] = t_summary

    # 5. Accuracy WER audit on LibriSpeech test-clean (CC BY 4.0) transcripts
    ls_cfg = model_cfg["accuracy_dataset"]
    n_wer = 4 if sample else ls_cfg["num_sentences_full"]
    ls_parquet = Path(hf_hub_download(
        repo_id=ls_cfg["hf_repo"],
        repo_type="dataset",
        revision=ls_cfg["hf_revision"],
        filename=ls_cfg["hf_file"],
        local_dir=str(dl_dir / "librispeech"),
    ))
    ls_meta = C.extract_librispeech_subprocess(ls_parquet, work_dir / "librispeech_clips", ls_cfg["hf_revision"], n_acc_clips=n_wer)
    wer_rows = []
    wer_in_dir = work_dir / "wer_inputs"
    wer_in_dir.mkdir(exist_ok=True)
    for idx, clip in enumerate(ls_meta["acc_clips"]):
        sent = clip["ref_text"]
        ipa, ids = espeak_to_kokoro_ipa(sent, vocab)
        id_p = wer_in_dir / f"{idx:02d}_ids.txt"
        st_p = wer_in_dir / f"{idx:02d}_style.bin"
        id_p.write_text(",".join(str(x) for x in ids), encoding="utf-8")
        st_p.write_bytes(slice_voice_style(voice_bytes, len(ids) - 2))
        wer_rows.append({
            "idx": idx,
            "id": clip["id"],
            "text": sent,
            "ipa": ipa,
            "ids_file": str(id_p),
            "style_bin": str(st_p),
        })

    wer_manifest_path = work_dir / "wer_manifest.json"
    wer_manifest_path.write_text(json.dumps(wer_rows, indent=2), encoding="utf-8")
    wer_cfg = model_cfg.get("wer_scorer", {})
    scorer = C.WerScorer(
        threads=n_cpus,
        model_repo=wer_cfg.get("hf_repo", "Systran/faster-whisper-base.en"),
        model_revision=wer_cfg.get("hf_revision"),
        cache_dir=dl_dir / "wer_scorer",
    )
    wer_results: dict[str, dict] = {}
    for arm in arms:
        wout = work_dir / f"wer_wavs_{arm['id']}"
        wout.mkdir(exist_ok=True)
        log_p = work_dir / f"wer_{arm['id']}.log"
        if arm["kind"] == "ke":
            bman = work_dir / f"ke_batch_{arm['id']}.txt"
            lines = []
            for r in wer_rows:
                wav_dst = wout / f"{r['idx']:02d}.wav"
                lines.append(f"{r['idx']:02d}|1.0|{r['style_bin']}|{r['ids_file']}|{wav_dst}")
            bman.write_text("\n".join(lines) + "\n", encoding="utf-8")
            rc, _, _ = C.run_child(
                [str(ke_bin), "--model", str(arm["model"]), "--mode", "int8", "--threads", str(n_cpus), "--batch-manifest", str(bman), "--json"],
                log_p, timeout_s=900,
            )
            log_p.unlink(missing_ok=True)
            if rc != 0:
                raise RuntimeError(f"Kenosis Runtime Kokoro WER batch failed (rc={rc})")
        elif arm["kind"] == "ort":
            rc, _, _ = C.run_child(
                [sys.executable, os.path.abspath(__file__), "ort_batch", "--model", str(arm["model"]), "--manifest", str(wer_manifest_path), "--out-dir", str(wout), "--threads", str(n_cpus)],
                log_p, timeout_s=900,
            )
            log_p.unlink(missing_ok=True)
            if rc != 0:
                raise RuntimeError(f"ORT Kokoro WER batch failed for {arm['id']} (rc={rc})")
        else:
            cmd = [
                sys.executable, os.path.abspath(__file__), "acpp_worker",
                "--lib", str(acpp_lib), "--model", str(arm["model"]),
                "--spec", str(acpp_spec), "--threads", str(n_cpus), "--voice", "bm_george",
            ]
            with open(log_p, "wb") as err_f:
                proc = subprocess.Popen(
                    cmd, env=clean_omp_env(acpp_lib), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                    stderr=err_f, text=True, encoding="utf-8", bufsize=1,
                )
                assert proc.stdin and proc.stdout
                ready = json.loads(proc.stdout.readline())
                assert ready.get("status") == "ready", f"audio.cpp WER ready failed: {ready}"
                for r in wer_rows:
                    proc.stdin.write(json.dumps({"text": r["text"], "phonemes": r["ipa"], "wav_out": str(wout / f"{r['idx']:02d}.wav")}) + "\n")
                    proc.stdin.flush()
                    resp = json.loads(proc.stdout.readline())
                    assert resp.get("ok"), f"audio.cpp WER synth failed: {resp}"
                proc.stdin.close()
                proc.wait()
            log_p.unlink(missing_ok=True)

        pairs = [(r["id"], r["text"], wout / f"{r['idx']:02d}.wav") for r in wer_rows]
        wer_results[arm["id"]] = scorer.score_pairs(pairs)
        print(
            f"[kokoro WER] {arm['id']:22s}: {wer_results[arm['id']]['wer_pct']:5.2f}% "
            f"({wer_results[arm['id']]['word_errors']})",
            flush=True,
        )

    files_meta = {
        "kenosis_onnx": {"file": ke_onnx.name, "bytes": ke_onnx.stat().st_size, "sha256": C.sha256(ke_onnx)},
    }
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
            "voice": "bm_george",
            "same_ipa_phonemes_all_engines": True,
            "timing_text": timing_text,
            "timing_text_license": "Apache-2.0 (Core Epoch LLC)",
            "accuracy_dataset": f"{ls_cfg['hf_repo']} ({ls_cfg['split']}, {ls_cfg['license']})",
            "accuracy_sentences": n_wer,
        },
        "runtimes": {
            "onnxruntime": C.pkg_version("onnxruntime"),
            "audiocpp_repo": acpp_cfg["source_repo"],
            "audiocpp_commit": acpp_cfg["source_commit"],
            "espeak_ng": subprocess.check_output(["espeak-ng", "--version"], text=True).splitlines()[0].strip(),
            "wer_scorer": scorer.meta,
        },
        "files": files_meta,
        "summary": speed_by_threads,
        "thread_bit_identity": (
            len(set(ke_hashes.values())) == 1 if len(ke_hashes) > 1 else None
        ),
        "accuracy_wer": wer_results,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_ort = sub.add_parser("ort_worker")
    p_ort.add_argument("--model", required=True)
    p_ort.add_argument("--ids-file", required=True)
    p_ort.add_argument("--style-bin", required=True)
    p_ort.add_argument("--threads", type=int, required=True)
    p_ort.add_argument("--warmup", type=int, default=1)
    p_ort.add_argument("--runs", type=int, default=3)

    p_ob = sub.add_parser("ort_batch")
    p_ob.add_argument("--model", required=True)
    p_ob.add_argument("--manifest", required=True)
    p_ob.add_argument("--out-dir", required=True)
    p_ob.add_argument("--threads", type=int, required=True)

    p_ac = sub.add_parser("acpp_worker")
    p_ac.add_argument("--lib", required=True)
    p_ac.add_argument("--model", required=True)
    p_ac.add_argument("--spec", required=True)
    p_ac.add_argument("--threads", type=int, required=True)
    p_ac.add_argument("--voice", default="bm_george")

    ns = ap.parse_args()
    if ns.cmd == "ort_worker":
        ort_worker(ns)
    elif ns.cmd == "ort_batch":
        ort_batch_worker(ns)
    elif ns.cmd == "acpp_worker":
        acpp_worker(ns)
