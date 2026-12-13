# Kenosis Runtime CPU Benchmarks

Core Epoch builds Kenosis, a Rust quantizer, and Kenosis Runtime, a private Rust CPU runtime. Published Kenosis models ship as standard `.onnx` files that run on CPU in both ONNX Runtime and OpenVINO. Kenosis Runtime runs supported Kenosis `.onnx` files directly on CPU.

Because Kenosis Runtime stays private, this repository runs public CPU benchmarks on GitHub's 4-vCPU Linux machines. GitHub signs each result JSON with Sigstore so anyone can verify the numbers.

Every compared runtime and upstream model is pinned to a public revision, commit, or wheel SHA-256 in [models.json](models.json) and [requirements.txt](requirements.txt). Every model file's SHA-256 is logged inside the signed JSON. Full 1-thread timings, batch-16 timings, load times, and protocol notes live in [DETAILS.md](DETAILS.md). Public models live at [huggingface.co/CoreEpoch](https://huggingface.co/CoreEpoch), and benchmark questions go to `contact@coreepoch.dev` ([coreepoch.dev](https://coreepoch.dev)).

## 4-Thread Summary

Every committed 4-vCPU run on commit `92d1d3c` (click any model for its attested JSON; ORT = ONNX Runtime, OV = OpenVINO):

| Model | Processor | Kenosis Runtime | vs ORT FP32 | Original FP32 (ORT) | Fastest other runtime |
|---|---|---:|---:|---:|---|
| [Kokoro-82M (TTS)](results/result_kokoro_82m_full_amd_epyc_9v74.json) | AMD EPYC 9V74 | **`767 ms`** (12.26x RT) | **`4.54x`** | 3,480 ms (2.70x RT) | ORT Kenosis: 1,966 ms (4.82x RT) |
| [Kokoro-82M (no VNNI)](results/result_kokoro_82m_full_amd_epyc_7763.json) | AMD EPYC 7763 | **`3,046 ms`** (3.09x RT) | **`1.35x`** | 4,101 ms (2.29x RT) | ORT Kenosis: 2,920 ms (3.24x RT) |
| [Whisper-small (STT)](results/result_whisper_small_full_intel_xeon_platinum_8573c.json) | Intel Xeon 8573C | **`945 ms`** (17.82x RT) | **`3.16x`** | 2,985 ms (5.64x RT) | OV GenAI INT8: 1,582 ms (10.64x RT) |
| [Depth-Anything-V2-Small](results/result_depth_anything_v2_small_full_amd_epyc_9v74.json) | AMD EPYC 9V74 | **`84.27 ms`** (11.87 fps) | **`3.58x`** | 301.51 ms (3.32 fps) | OV Kenosis 31.6 MB: 88.33 ms (11.32 fps) |
| [BGE-small-en-v1.5 (1x128)](results/result_bge_small_en_v1_5_full_intel_xeon_6975p_c.json) | Intel Xeon 6975P-C (AMX) | **`10.21 ms`** | **`2.25x`** | 22.95 ms | OV Kenosis 34.4 MB: 5.47 ms |

## Charts

### Kokoro-82M (AMD EPYC 9V74, VNNI)

![Kokoro-82M CPU benchmark on AMD EPYC 9V74](results/chart_kokoro_82m_full_amd_epyc_9v74.svg)

### Kokoro-82M (AMD EPYC 7763, no VNNI)

![Kokoro-82M CPU benchmark on AMD EPYC 7763](results/chart_kokoro_82m_full_amd_epyc_7763.svg)

### Whisper-small (Intel Xeon Platinum 8573C, VNNI)

![Whisper-small CPU benchmark on Intel Xeon Platinum 8573C](results/chart_whisper_small_full_intel_xeon_platinum_8573c.svg)

### Depth-Anything-V2-Small (AMD EPYC 9V74, VNNI)

![Depth-Anything-V2-Small CPU benchmark on AMD EPYC 9V74](results/chart_depth_anything_v2_small_full_amd_epyc_9v74.svg)

### BGE-small-en-v1.5 (Intel Xeon 6975P-C, VNNI and AMX)

![BGE-small-en-v1.5 CPU benchmark on Intel Xeon 6975P-C](results/chart_bge_small_en_v1_5_full_intel_xeon_6975p_c.svg)

## Verify

Every committed result JSON carries a GitHub Sigstore attestation recorded in Rekor. The SVG charts are rendered directly from those JSONs by [`scripts/render_charts.py`](scripts/render_charts.py).

```bash
sha256sum -c results/SHA256SUMS.txt
gh attestation verify results/result_kokoro_82m_full_amd_epyc_9v74.json --owner CoreEpoch
```

## Limits and Licenses

- Linux x64 only (no ARM binary yet). Kenosis Runtime source code and compiled binaries remain private in `CoreEpoch/kenosis`.
- Full 1-thread timings, batch-16 timings, peak RAM, load times, accuracy, protocol, and compared runtime versions: [DETAILS.md](DETAILS.md).
- Published repository files are licensed under [Apache-2.0](LICENSE) (except the filtered COCO metadata subset under CC BY 4.0; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)). These licenses grant no rights in Kenosis, Kenosis Runtime, or Core Epoch's private benchmark binaries.
