#!/usr/bin/env python3
"""Shared utilities for reproducible CPU benchmark runs.

Copyright 2026 Core Epoch LLC. Licensed under the Apache License, Version 2.0.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import io
import json
import math
import os
import platform
import re
import subprocess
import sys
import time
import wave
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ISA_FLAGS = [
    "sse4_2",
    "avx",
    "avx2",
    "fma",
    "f16c",
    "avx_vnni",
    "avx512f",
    "avx512bw",
    "avx512vl",
    "avx512_vnni",
    "avx512_bf16",
    "amx_int8",
]


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def vmhwm_mb() -> float | None:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                return round(int(line.split()[1]) / 1024.0, 1)
    except OSError:
        pass
    return None


def machine_info() -> dict:
    """Record exact CPU model, vendor, logical cores, and 8-bit ISA flags from /proc/cpuinfo."""
    info: dict = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "libc": list(platform.libc_ver()),
        "python": sys.version.split()[0],
        "logical_cpus": os.cpu_count(),
    }
    if sys.platform.startswith("linux"):
        lscpu = subprocess.run(["lscpu"], capture_output=True, text=True, check=False).stdout
        info["processor"] = next(
            (ln.split(":", 1)[1].strip() for ln in lscpu.splitlines() if ln.startswith("Model name")),
            None,
        )
        info["vendor"] = next(
            (ln.split(":", 1)[1].strip() for ln in lscpu.splitlines() if ln.startswith("Vendor ID")),
            None,
        )
        flags: set[str] = set()
        for ln in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if ln.startswith("flags"):
                flags = set(ln.split(":", 1)[1].split())
                break
        info["isa_flags_present"] = [f for f in ISA_FLAGS if f in flags]
        info["isa_flags_checked"] = ISA_FLAGS
        info["isa_flags_source"] = "/proc/cpuinfo"
        info["has_vnni"] = ("avx_vnni" in flags) or ("avx512_vnni" in flags)
        info["affinity_cpus"] = len(os.sched_getaffinity(0))
        mem_line = Path("/proc/meminfo").read_text(encoding="utf-8").splitlines()[0]
        info["mem_total_mb"] = round(int(mem_line.split()[1]) / 1024)
        info["loadavg_start"] = [round(v, 3) for v in os.getloadavg()]
    else:
        info["processor"] = platform.processor()
    return info


def cpu_slug(processor: str | None) -> str:
    """Build a short filesystem-safe slug from a CPU model name."""
    if not processor:
        return "linux_x64"
    s = re.sub(r"@.*$", "", processor)
    s = re.sub(r"\((R|TM)\)", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\b\d+-Core\b", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\b(Processor|CPU)\b", "", s, flags=re.IGNORECASE)
    s = re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_").lower()
    return s or "linux_x64"


def run_child(
    cmd: list[str],
    log_path: str | Path,
    timeout_s: float | None,
    env: dict[str, str] | None = None,
) -> tuple[int | None, float, float | None]:
    """Run an isolated subprocess and measure true peak RSS (MiB) via os.wait4 on Linux."""
    t0 = time.monotonic()
    with open(log_path, "wb") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
        if hasattr(os, "wait4"):
            while True:
                pid, status, ru = os.wait4(proc.pid, os.WNOHANG)
                if pid:
                    rc = os.waitstatus_to_exitcode(status)
                    return rc, time.monotonic() - t0, round(ru.ru_maxrss / 1024.0, 1)
                if timeout_s is not None and time.monotonic() - t0 > timeout_s:
                    proc.kill()
                    os.wait4(proc.pid, 0)
                    return None, time.monotonic() - t0, None
                time.sleep(0.05)
        try:
            rc = proc.wait(timeout=timeout_s)
            return rc, time.monotonic() - t0, None
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            return None, time.monotonic() - t0, None


def align_words(ref: list[str], hyp: list[str]) -> tuple[int, int, int]:
    """Minimum word-level edit distance returning (substitutions, deletions, insertions)."""
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]),
            )
    i, j, sub, dele, ins = n, m, 0, 0, 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            sub += int(ref[i - 1] != hyp[j - 1])
            i, j = i - 1, j - 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            dele += 1
            i -= 1
        else:
            ins += 1
            j -= 1
    assert sub + dele + ins == dp[n][m]
    return sub, dele, ins


def norm_simple(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9'\s]", " ", text.lower()).split()


def get_english_normalizer():
    from whisper_normalizer.english import EnglishTextNormalizer
    return EnglishTextNormalizer()


def score_transcripts(refs: list[str], hyps: list[str]) -> dict:
    assert len(refs) == len(hyps)
    norm = get_english_normalizer()
    w_sub = w_del = w_ins = w_words = w_exact = 0
    s_err = s_words = s_exact = 0
    for ref, hyp in zip(refs, hyps):
        rw = norm(ref).split()
        hw = norm(hyp).split()
        sub, dele, ins = align_words(rw, hw)
        err = sub + dele + ins
        w_sub += sub
        w_del += dele
        w_ins += ins
        w_words += len(rw)
        if err == 0:
            w_exact += 1

        srw = norm_simple(ref)
        shw = norm_simple(hyp)
        ss, sd, si = align_words(srw, shw)
        serr = ss + sd + si
        s_err += serr
        s_words += len(srw)
        if serr == 0:
            s_exact += 1

    w_err = w_sub + w_del + w_ins
    n = len(refs)
    return {
        "n_clips": n,
        "wer_pct": round(100.0 * w_err / max(w_words, 1), 2),
        "word_errors": f"{w_err}/{w_words}",
        "errors": w_err,
        "ref_words": w_words,
        "sub": w_sub,
        "del": w_del,
        "ins": w_ins,
        "exact_clips": f"{w_exact}/{n}",
        "simple_norm_wer_pct": round(100.0 * s_err / max(s_words, 1), 2),
        "simple_norm_errors": f"{s_err}/{s_words}",
    }


def write_wav_16k_pcm16(path: Path, pcm) -> None:
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    pcm16 = np.clip(np.round(pcm * 32767.0), -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(pcm16.tobytes())


def extract_librispeech_test_clean(
    parquet_path: Path,
    out_dir: Path,
    revision: str,
    n_acc_clips: int = 25,
) -> dict:
    """Deterministically extract LibriSpeech test-clean (CC BY 4.0) clips and transcripts.

    - Timing clip: first utterance in parquet order with duration in [15.0, 17.0] s.
    - Accuracy clips: first `n_acc_clips` utterances from distinct speakers with duration in [4.0, 25.0] s.
    """
    import numpy as np
    import pyarrow.parquet as pq
    import soundfile as sf
    from scipy.signal import resample_poly

    table = pq.read_table(str(parquet_path), columns=["id", "speaker_id", "chapter_id", "text", "audio"])
    ids = table["id"].to_pylist()
    spk_ids = table["speaker_id"].to_pylist()
    chap_ids = table["chapter_id"].to_pylist()
    texts = table["text"].to_pylist()
    audios = table["audio"].to_pylist()

    out_dir.mkdir(parents=True, exist_ok=True)
    timing_clip = None
    acc_clips = []
    seen_speakers: set[int] = set()

    for idx in range(len(ids)):
        if timing_clip is not None and len(acc_clips) >= n_acc_clips:
            break
        raw = audios[idx]["bytes"]
        pcm, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
        if pcm.ndim > 1:
            pcm = pcm.mean(axis=1)
        if sr != 16000:
            g = math.gcd(sr, 16000)
            pcm = resample_poly(pcm, 16000 // g, sr // g).astype(np.float32)
        dur_s = len(pcm) / 16000.0
        uid = str(ids[idx])
        spk = int(spk_ids[idx])
        chap = int(chap_ids[idx])
        text = str(texts[idx]).strip()

        if timing_clip is None and 15.0 <= dur_s <= 17.0:
            wav_p = out_dir / f"timing_{uid}.wav"
            write_wav_16k_pcm16(wav_p, pcm)
            timing_clip = {
                "id": uid,
                "speaker_id": spk,
                "chapter_id": chap,
                "duration_s": round(dur_s, 3),
                "ref_text": text,
                "wav": str(wav_p.resolve()),
                "sha256": sha256(wav_p),
            }

        if len(acc_clips) < n_acc_clips and spk not in seen_speakers and 4.0 <= dur_s <= 25.0:
            seen_speakers.add(spk)
            wav_p = out_dir / f"acc_{len(acc_clips):02d}_{uid}.wav"
            write_wav_16k_pcm16(wav_p, pcm)
            acc_clips.append({
                "index": len(acc_clips),
                "id": uid,
                "speaker_id": spk,
                "chapter_id": chap,
                "duration_s": round(dur_s, 3),
                "ref_text": text,
                "wav": str(wav_p.resolve()),
                "sha256": sha256(wav_p),
            })

    assert timing_clip is not None, "No 15-17 s utterance found in LibriSpeech test.clean"
    assert len(acc_clips) == n_acc_clips, f"Found only {len(acc_clips)} distinct-speaker clips"

    meta = {
        "dataset": "openslr/librispeech_asr",
        "split": "test.clean",
        "license": "CC BY 4.0",
        "revision": revision,
        "parquet_sha256": sha256(parquet_path),
        "timing_clip": timing_clip,
        "acc_clips": acc_clips,
        "total_acc_duration_s": round(sum(c["duration_s"] for c in acc_clips), 2),
        "distinct_speakers": len(seen_speakers),
    }
    (out_dir / "librispeech_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def extract_librispeech_subprocess(
    parquet_path: Path,
    out_dir: Path,
    revision: str,
    n_acc_clips: int = 25,
) -> dict:
    """Run extract_librispeech_test_clean in a child process so pyarrow never inflates parent RSS."""
    code = (
        "import json, sys; from pathlib import Path; "
        f"sys.path.insert(0, {str(Path(__file__).resolve().parent)!r}); "
        "import common; "
        "m = common.extract_librispeech_test_clean(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], int(sys.argv[4])); "
        "print(json.dumps(m))"
    )
    out = subprocess.check_output(
        [sys.executable, "-c", code, str(parquet_path), str(out_dir), revision, str(n_acc_clips)],
        text=True,
    )
    return json.loads(out.splitlines()[-1])


class WerScorer:
    """Corpus WER scorer using faster-whisper base.en (float32, beam 5) + whisper-normalizer."""

    def __init__(
        self,
        threads: int | None = None,
        model_repo: str = "Systran/faster-whisper-base.en",
        model_revision: str | None = None,
        cache_dir: Path | None = None,
    ):
        import ctranslate2
        import faster_whisper
        from faster_whisper import WhisperModel
        from huggingface_hub import snapshot_download

        self.threads = threads or (os.cpu_count() or 2)
        if model_revision:
            local_model = snapshot_download(
                repo_id=model_repo,
                revision=model_revision,
                local_dir=str(cache_dir) if cache_dir else None,
            )
            model_arg = local_model
        else:
            model_arg = "base.en"
        self.model = WhisperModel(
            model_arg, device="cpu", compute_type="float32", cpu_threads=self.threads,
        )
        self.norm = get_english_normalizer()
        self.meta = {
            "recognizer": "faster-whisper base.en",
            "hf_repo": model_repo,
            "hf_revision": model_revision,
            "faster_whisper": faster_whisper.__version__,
            "ctranslate2": ctranslate2.__version__,
            "whisper_normalizer": pkg_version("whisper-normalizer"),
            "compute_type": "float32",
            "cpu_threads": self.threads,
            "beam_size": 5,
        }

    def _to_16k(self, wav_path: str | Path):
        import numpy as np
        import soundfile as sf
        from scipy.signal import resample_poly

        x, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
        x = x.mean(axis=1)
        if sr != 16000:
            g = math.gcd(sr, 16000)
            x = resample_poly(x, 16000 // g, sr // g).astype(np.float32)
        return x

    def score_pairs(self, items: list[tuple[str, str, str | Path]]) -> dict:
        refs = []
        hyps = []
        tot_audio = 0.0
        for _sid, ref, wp in items:
            w16 = self._to_16k(wp)
            tot_audio += len(w16) / 16000.0
            segs, _ = self.model.transcribe(
                w16,
                language="en",
                beam_size=5,
                temperature=0.0,
                condition_on_previous_text=False,
                vad_filter=False,
                without_timestamps=True,
            )
            hyp = " ".join(s.text.strip() for s in segs).strip()
            refs.append(ref)
            hyps.append(hyp)
        sc = score_transcripts(refs, hyps)
        sc["total_audio_s"] = round(tot_audio, 2)
        return sc
