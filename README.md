# Kenosis Runtime CPU Benchmarks

Core Epoch builds Kenosis, a Rust quantizer, and Kenosis Runtime, a Rust CPU runtime. Each published model ships as a standard `.onnx` file that runs on CPU in both ONNX Runtime and OpenVINO. Kenosis Runtime runs supported Kenosis `.onnx` files directly on CPU.

This repository runs CPU benchmarks on GitHub's public 4-vCPU Linux runners. Each result JSON carries a Sigstore artifact attestation so anyone can verify which public workflow and commit produced it. Published models live at [huggingface.co/CoreEpoch](https://huggingface.co/CoreEpoch), and benchmark questions go to [contact@coreepoch.dev](mailto:contact@coreepoch.dev) ([coreepoch.dev](https://coreepoch.dev)).

## 4-Thread Summary

Committed 4-vCPU runs on commit [`92d1d3c`](https://github.com/CoreEpoch/kenosis-runtime-benchmarks/commit/92d1d3ceaf54aa0534153ad53b6bf77c6e342f3e) (click any model for its attested JSON):

| Model | Kenosis Runtime | vs ORT FP32 | Processor | Original FP32 (ORT) | Fastest other runtime |
|---|---:|---:|---|---:|---|
| [Kokoro-82M (TTS)](results/result_kokoro_82m_full_amd_epyc_9v74.json) | **`767 ms`** (12.26x RT) | **`4.54x`** | AMD EPYC 9V74 | 3,480 ms (2.70x RT) | ORT + **Kenosis .onnx**: 1,966 ms (4.82x RT) |
| [Kokoro-82M (no VNNI)](results/result_kokoro_82m_full_amd_epyc_7763.json) | **`3,046 ms`** (3.09x RT) | **`1.35x`** | AMD EPYC 7763 | 4,101 ms (2.29x RT) | ORT + **Kenosis .onnx**: 2,920 ms (3.24x RT) |
| [Whisper-small (STT)](results/result_whisper_small_full_intel_xeon_platinum_8573c.json) | **`945 ms`** (17.82x RT) | **`3.16x`** | Intel Xeon 8573C | 2,985 ms (5.64x RT) | OV GenAI INT8: 1,582 ms (10.64x RT) |
| [Depth-Anything-V2-Small](results/result_depth_anything_v2_small_full_amd_epyc_9v74.json) | **`84.27 ms`** (11.87 fps) | **`3.58x`** | AMD EPYC 9V74 | 301.51 ms (3.32 fps) | OV + **Kenosis .onnx** (31.6 MB): 88.33 ms (11.32 fps) |
| [BGE-small-en-v1.5 (1x128)](results/result_bge_small_en_v1_5_full_intel_xeon_6975p_c.json) | **`10.21 ms`** | **`2.25x`** | Intel Xeon 6975P-C (AMX) | 22.95 ms | OV + **Kenosis .onnx** (34.4 MB): 5.47 ms |

ORT = ONNX Runtime, OV = OpenVINO, and RT = times real time. Depth and BGE include an alternate Kenosis `.onnx` file tuned for ORT and OpenVINO.

1-thread, batch-16, load, peak RAM, and accuracy tables, plus protocol notes and pinned versions, are in [DETAILS.md](DETAILS.md). Per-round latency medians and model hashes are in the attested JSONs.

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

Every compared runtime and upstream model is pinned to a public revision, commit, or wheel SHA-256 in [models.json](models.json) and [requirements.txt](requirements.txt). Every model file's SHA-256 is logged inside the signed JSON. Every committed result JSON carries a GitHub Artifact Attestation recorded in Sigstore's Rekor log, and [`scripts/render_charts.py`](scripts/render_charts.py) renders the SVG charts directly from those JSONs.

```bash
sha256sum -c results/SHA256SUMS.txt
gh attestation verify results/result_kokoro_82m_full_amd_epyc_9v74.json --owner CoreEpoch
```

## Limits and Licenses

- Linux x64 only (no ARM binary yet).
- Published repository files are licensed under [Apache-2.0](LICENSE) (except the filtered COCO metadata subset under CC BY 4.0; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).
- These licenses grant no rights in Kenosis, Kenosis Runtime, or Core Epoch's benchmark binaries, which remain proprietary to Core Epoch LLC. The seven Kenosis `.onnx` files used in these benchmark runs are not distributed by this repository.
