# Kenosis Runtime CPU Benchmarks

Core Epoch builds Kenosis, a Rust quantizer, and Kenosis Runtime, a private Rust CPU runtime. This repository runs head-to-head CPU benchmarks on GitHub-hosted Linux machines against ONNX Runtime, OpenVINO, faster-whisper, whisper.cpp, and audio.cpp. Every benchmark script, public test manifest, hash-pinned dependency lockfile, result JSON, and SVG chart lives here.

Kenosis makes smaller standard `.onnx` model files. On Depth-Anything-V2-Small (31.6 MB) and BGE-small-en-v1.5 (34.4 MB), the same `.onnx` file runs on CPU in both ONNX Runtime and OpenVINO. Kenosis Runtime runs supported Kenosis `.onnx` files directly on CPU. Public Kenosis models live at [huggingface.co/CoreEpoch](https://huggingface.co/CoreEpoch), and benchmark questions go to `contact@coreepoch.dev` ([coreepoch.dev](https://coreepoch.dev)).

Every 4-vCPU machine assigned across the committed runs is shown below, including where another runtime leads:

| Model | Processor | Fastest (4 threads) | Lowest peak RAM (4t) | Fastest load (4t) |
|---|---|---|---|---|
| Kokoro-82M | AMD EPYC 9V74 (VNNI) | Kenosis Runtime | Kenosis Runtime | Kenosis Runtime |
| Kokoro-82M | AMD EPYC 7763 (no VNNI) | ONNX Runtime (Kenosis `.onnx`) | Kenosis Runtime | Kenosis Runtime |
| Whisper-small | Intel Xeon Platinum 8573C (VNNI) | Kenosis Runtime | whisper.cpp | whisper.cpp |
| Depth-Anything-V2-Small | AMD EPYC 9V74 (VNNI) | Kenosis Runtime | Kenosis Runtime | Kenosis Runtime |
| BGE-small-en-v1.5 (1x128) | Intel Xeon 6975P-C (VNNI and AMX) | OpenVINO (34.4 MB Kenosis file) | Kenosis Runtime | Kenosis Runtime |

Full 1-thread and 4-thread timings, load times, and round ranges are in each result JSON.

## Kokoro-82M

Text-to-speech model (`hexgrad/Kokoro-82M`, Apache-2.0), with 13,981,691 downloads in 30 days on Hugging Face (checked 2026-12-12 UTC).

### AMD EPYC 9V74 (VNNI)

![Kokoro-82M CPU benchmark on AMD EPYC 9V74](results/chart_kokoro_82m_full_amd_epyc_9v74.svg)

| Runtime and model | Size | 1 thread | 4 threads (speed) | Load (4t) | Peak RAM (4t) | Word error (25 clips) |
|---|---:|---:|---:|---:|---:|---:|
| **Kenosis Runtime + Kenosis `.onnx`** | **82.8 MB** | **1,582 ms** | **767 ms (12.26x RT)** | **338.5 ms** | **323.7 MiB** | **2.42% (17/703)** |
| ONNX Runtime + Kenosis `.onnx` (same) | 82.8 MB | 2,710 ms | 1,966 ms (4.82x RT) | 749.8 ms | 815.9 MiB | 2.56% (18/703) |
| ONNX Runtime + public uint8 | 177.5 MB | 4,924 ms | 2,988 ms (3.22x RT) | 731.5 ms | 689.6 MiB | 3.41% (24/703) |
| ONNX Runtime + public quantized | 92.4 MB | 4,780 ms | 3,052 ms (3.09x RT) | 447.4 ms | 588.8 MiB | 2.99% (21/703) |
| ONNX Runtime + Original (FP32) | 325.5 MB | 6,017 ms | 3,480 ms (2.70x RT) | 713.5 ms | 819.8 MiB | 3.13% (22/703) |
| audio.cpp (Q8_0 GGUF) | 189.6 MB | 13,305 ms | 6,457 ms (1.46x RT) | 601.7 ms | 1,262.9 MiB | 2.42% (17/703) |

- **Machine:** `AMD EPYC 9V74 80-Core Processor` (4 vCPUs, `avx512_vnni`, `avx512_bf16`), measured 2026-12-13 UTC in run `49045338145` ([result JSON](results/result_kokoro_82m_full_amd_epyc_9v74.json)). No entries overlap across the three rounds.

### AMD EPYC 7763 (no VNNI)

![Kokoro-82M CPU benchmark on AMD EPYC 7763](results/chart_kokoro_82m_full_amd_epyc_7763.svg)

| Runtime and model | Size | 1 thread | 4 threads (speed) | Load (4t) | Peak RAM (4t) | Word error (25 clips) |
|---|---:|---:|---:|---:|---:|---:|
| ONNX Runtime + Kenosis `.onnx` (same) | 82.8 MB | 4,458 ms | 2,920 ms (3.24x RT) | 830.0 ms | 806.8 MiB | 2.84% (20/703) |
| **Kenosis Runtime + Kenosis `.onnx`** | **82.8 MB** | **6,056 ms** | **3,046 ms (3.09x RT)** | **437.1 ms** | **323.5 MiB** | **2.42% (17/703)** |
| ONNX Runtime + public quantized | 92.4 MB | 5,733 ms | 3,565 ms (2.64x RT) | 477.7 ms | 589.7 MiB | 2.56% (18/703) |
| ONNX Runtime + public uint8 | 177.5 MB | 6,394 ms | 3,701 ms (2.60x RT) | 797.4 ms | 689.5 MiB | 3.13% (22/703) |
| ONNX Runtime + Original (FP32) | 325.5 MB | 7,255 ms | 4,101 ms (2.29x RT) | 850.7 ms | 820.8 MiB | 3.13% (22/703) |
| audio.cpp (Q8_0 GGUF) | 189.6 MB | 15,599 ms | 7,537 ms (1.25x RT) | 707.2 ms | 1,266.7 MiB | 2.56% (18/703) |

- **Machine:** `AMD EPYC 7763 64-Core Processor` (4 vCPUs, `avx2`, no VNNI), measured 2026-12-13 UTC in run `49041656695` ([result JSON](results/result_kokoro_82m_full_amd_epyc_7763.json)). No entries overlap across the three rounds. An additional run on `AMD EPYC 9V74` without VNNI exposed (run `49037851924`) remains in Actions artifacts because it shared the `amd_epyc_9v74` filename with run `49045338145`.
- **Input:** One spoken line (voice `bm_george`) using identical IPA phonemes across every engine. RT divides each engine's audio length (9.40 to 9.63 s) by its runtime.
- **Accuracy, load, and size:** Word error rate (WER) scores 25 LibriSpeech `test-clean` (CC BY 4.0) sentences with `faster-whisper base.en`. Sizes exclude the shared `bm_george.bin` voice file (522 KB) and tokenizer (`audio.cpp` bundles voices in its GGUF file). Kenosis Runtime load time includes model loading and worker thread setup. On the timing line, Kenosis Runtime output is bit-identical across 1 and 4 threads on both CPUs.

## Whisper-small

Speech-to-text model (`openai/whisper-small` and `Systran/faster-whisper-small`), with 4,881,161 and 9,155,105 downloads in 30 days on Hugging Face (checked 2026-12-12 UTC).

### Intel Xeon Platinum 8573C (VNNI)

![Whisper-small CPU benchmark on Intel Xeon Platinum 8573C](results/chart_whisper_small_full_intel_xeon_platinum_8573c.svg)

| Runtime and model | Size | 1 thread | 4 threads (speed) | Load (4t) | Peak RAM (4t) | Word error (25 clips) |
|---|---:|---:|---:|---:|---:|---:|
| **Kenosis Runtime + Kenosis `.onnx`** | **249.3 MB** | **1,925 ms** | **945 ms (17.82x RT)** | **1,178.9 ms** | **554.7 MiB** | **2.42% (17/703)** |
| OpenVINO GenAI (public INT8) | 248.4 MB | 2,999 ms | 1,582 ms (10.64x RT) | 991.3 ms | 728.5 MiB | 2.13% (15/703) |
| faster-whisper (INT8) | 483.5 MB | 3,464 ms | 2,378 ms (7.08x RT) | 961.7 ms | 825.8 MiB | 2.42% (17/703) |
| ONNX Runtime (public INT8) | 249.1 MB | 4,382 ms | 2,953 ms (5.70x RT) | 1,172.2 ms | 1,050.4 MiB | 3.27% (23/703) |
| ONNX Runtime + Original (FP32) | 968.2 MB | 5,534 ms | 2,985 ms (5.64x RT) | 2,850.6 ms | 2,641.4 MiB | 2.13% (15/703) |
| whisper.cpp (Q8_0) | 264.5 MB | 10,278 ms | 4,477 ms (3.76x RT) | 201.6 ms | 420.8 MiB | 2.13% (15/703) |

- **Machine:** `INTEL(R) XEON(R) PLATINUM 8573C` (4 vCPUs, `avx512_vnni`), measured 2026-12-12 UTC in run `49037854254` ([result JSON](results/result_whisper_small_full_intel_xeon_platinum_8573c.json)).
- **Input:** One 16.84 s recorded speech WAV clip (`6930-75918-0014`, LibriSpeech `test-clean`, CC BY 4.0). Every engine runs English greedy decoding (`beam_size=1`, no timestamps).
- **Accuracy, decode, and size:** WER is measured over 25 LibriSpeech `test-clean` clips (703 words). Sizes sum model weights only (`faster-whisper` stores FP16 on disk; `whisper.cpp` bundles its tokenizer). External tokenizer files add 2.5 to 2.7 MB, or 8.3 MB with OpenVINO's source files. Every runtime loads its tokenizer and decodes text inside its timed process (`whisper.cpp` sets its thread count when decoding starts, after model load). On the 16.84 s timing clip, Kenosis Runtime produces identical tokens at 1 and 4 threads. No entries overlap across the three rounds.

## Depth-Anything-V2-Small

Monocular depth model (`depth-anything/Depth-Anything-V2-Small-hf`, Apache-2.0), with 1,375,988 downloads in 30 days on Hugging Face (checked 2026-12-12 UTC).

### AMD EPYC 9V74 (VNNI)

![Depth-Anything-V2-Small CPU benchmark on AMD EPYC 9V74](results/chart_depth_anything_v2_small_full_amd_epyc_9v74.svg)

| Runtime and model | Size | 1 thread | 4 threads (fps) | Load (4t) | Peak RAM (4t) | Median SNR / delta1 |
|---|---:|---:|---:|---:|---:|---:|
| **Kenosis Runtime + Kenosis `.onnx`** | **27.0 MB** | **177.04 ms** | **84.27 ms (11.87 fps)** | **92.7 ms** | **110.7 MiB** | **37.70 dB / 0.9992** |
| OpenVINO + Kenosis `.onnx` (31.6 MB) | 31.6 MB | 169.26 ms | 88.33 ms (11.32 fps) | 5,074.0 ms | 309.3 MiB | 30.53 dB / 0.9896 |
| OpenVINO + Kenosis `.onnx` (27.0 MB) | 27.0 MB | 230.01 ms | 116.56 ms (8.58 fps) | 4,695.4 ms | 279.8 MiB | 39.89 dB / 0.9993 |
| OpenVINO + Original (FP32) | 99.1 MB | 241.03 ms | 124.93 ms (8.00 fps) | 4,762.6 ms | 425.4 MiB | 47.49 dB / 0.9996 |
| ONNX Runtime + Kenosis `.onnx` (31.6 MB) | 31.6 MB | 268.39 ms | 142.36 ms (7.02 fps) | 224.5 ms | 223.4 MiB | 31.12 dB / 0.9906 |
| ONNX Runtime + Kenosis `.onnx` (27.0 MB) | 27.0 MB | 466.79 ms | 245.74 ms (4.07 fps) | 229.1 ms | 237.1 MiB | 40.94 dB / 0.9996 |
| ONNX Runtime + public uint8 | 27.3 MB | 440.20 ms | 261.60 ms (3.82 fps) | 160.2 ms | 306.9 MiB | 30.73 dB / 0.9803 |
| OpenVINO + public uint8 | 27.3 MB | 503.45 ms | 270.05 ms (3.70 fps) | 5,743.6 ms | 620.4 MiB | 29.03 dB / 0.9778 |
| ONNX Runtime + Original (FP32) | 99.1 MB | 521.32 ms | 301.51 ms (3.32 fps) | 256.7 ms | 328.4 MiB | Reference |

- **Machine:** `AMD EPYC 9V74 80-Core Processor` (4 vCPUs, `avx512_vnni`, `avx512_bf16`), measured 2026-12-12 UTC in run `49038213453` ([result JSON](results/result_depth_anything_v2_small_full_amd_epyc_9v74.json)). No entries overlap across the three rounds.
- **Input:** One 364x364 RGB image (`000000078565.jpg`, COCO val2017, tagged Flickr Commons No known copyright restrictions).
- **Accuracy and load:** Accuracy is measured across 24 COCO val2017 images tagged CC BY 2.0 or Flickr Commons in COCO metadata. Signal-to-noise ratio (SNR, higher is closer to FP32) and `delta1` (share of pixels with depth ratio under 1.25 vs FP32) report medians. Kenosis Runtime load time includes model loading, worker thread setup, and buffer allocation (OpenVINO creates its inference request after load timing). On the timing image, Kenosis Runtime output is bit-identical across 1 and 4 threads.

## BGE-small-en-v1.5

Text embedding model (`BAAI/bge-small-en-v1.5`, MIT), with 39,409,442 downloads in 30 days on Hugging Face (checked 2026-12-12 UTC).

### Intel Xeon 6975P-C (VNNI and AMX)

![BGE-small-en-v1.5 CPU benchmark on Intel Xeon 6975P-C](results/chart_bge_small_en_v1_5_full_intel_xeon_6975p_c.svg)

| Runtime and model | Size | 1t (1x128) | 4t (1x128) | 4t (16x128) | Load (1x128, 4t) | Peak RAM (1x128, 4t) | Mean cosine vs FP32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| OpenVINO + Kenosis `.onnx` (34.4 MB) | 34.4 MB | 8.46 ms | 5.47 ms | 65.50 ms | 741.9 ms | 255.5 MiB | 0.9915 |
| OpenVINO + Original (FP32) | 133.1 MB | 9.02 ms | 6.07 ms | 69.46 ms | 419.3 ms | 374.4 MiB | >0.9999 |
| **Kenosis Runtime + Kenosis `.onnx`** | **34.0 MB** | **19.03 ms** | **10.21 ms** | **153.36 ms** | **93.3 ms** | **83.1 MiB** | **0.9995** |
| ONNX Runtime + Xenova quantized | 34.0 MB | 19.98 ms | 12.09 ms | 139.43 ms | 118.8 ms | 132.8 MiB | 0.9959 |
| ONNX Runtime + public INT8 (Xenova) | 33.8 MB | 24.89 ms | 12.43 ms | 162.58 ms (tied) | 113.2 ms | 136.9 MiB | 0.9790 |
| ONNX Runtime + Kenosis `.onnx` (34.4 MB) | 34.4 MB | 21.24 ms | 13.69 ms | 161.14 ms (tied) | 149.3 ms | 133.9 MiB | 0.9915 |
| ONNX Runtime + Original (FP32) | 133.1 MB | 45.48 ms | 22.95 ms | 322.68 ms | 236.5 ms | 253.0 MiB | Reference |
| ONNX Runtime + Qdrant optimized | 66.5 MB | 50.94 ms | 23.75 ms | 382.99 ms | 171.7 ms | 241.4 MiB | >0.9999 |

- **Machine:** `Intel(R) Xeon(R) 6975P-C` (4 vCPUs, `avx_vnni`, `avx512_vnni`, `avx512_bf16`, `amx_int8`), measured 2026-12-12 UTC in run `49037856577` ([result JSON](results/result_bge_small_en_v1_5_full_intel_xeon_6975p_c.json)).
- **Tied at 4t (16x128):** ONNX Runtime 34.4 MB and ONNX Runtime public INT8 (Xenova). No entries overlap at 1t (1x128), 4t (1x128), or 1t (16x128).
- **Input:** Tokenized English text from [`data/bert_sentences_64.json`](data/bert_sentences_64.json) (1x128 and 16x128 tokens, 3 alternating rounds).
- **Accuracy and load:** Mean cosine similarity against ONNX Runtime FP32 across 64 sentences at 64 tokens (1.0 is identical). Kenosis Runtime load time includes model loading and worker thread setup. On both timing inputs (1x128 and 16x128), Kenosis Runtime output is bit-identical across 1 and 4 threads.

## Protocol and Verification

- **Process isolation:** Each runtime runs in a fresh child process with one warmup pass and three timed runs.
- **Alternating rounds:** Full runs execute three alternating rounds (round two reverses engine order) and report the median across rounds. Entries in a chart or table whose three round timings overlap are marked tied.
- **Hardware disclosure:** Every result JSON logs the CPU model, logical CPU count, `/proc/cpuinfo` flags, compared runtime versions, and model file SHA-256 hashes. The private asset release tag and archive SHA-256 are pinned in [`models.json`](models.json).
- **Dependency pinning:** Every direct and transitive Python package is pinned to an exact version and SHA-256 wheel hash in [`requirements.txt`](requirements.txt) and installed with `pip install --require-hashes --only-binary=:all:`.
- **Verification:** Verify committed results from the repository root with `sha256sum -c results/SHA256SUMS.txt`. Every committed result JSON and SVG chart carries a GitHub Artifact Attestation recorded in Sigstore's Rekor transparency log, verifiable with `gh attestation verify results/<file> --owner CoreEpoch`.

## Limits

- Benchmarks run on Linux x64 only (no ARM binary yet).
- All five committed result JSONs ran on commit `92d1d3c` on public 4-vCPU GitHub-hosted Linux runners with Sigstore artifact attestations; the SVG charts are rendered from those JSONs by [`scripts/render_charts.py`](scripts/render_charts.py).
- Kenosis Runtime source code and compiled binaries remain private in `CoreEpoch/kenosis`.
- Compared runtimes are pinned in [`models.json`](models.json) and [`requirements.txt`](requirements.txt):
  - `onnxruntime 1.32.0`
  - `openvino 2026.5.1`, `openvino-genai 2026.5.1.0`, `openvino-tokenizers 2026.5.1.0`
  - `faster-whisper 1.2.1`, `ctranslate2 4.9.2`
  - `whisper.cpp v1.9.6`, `audio.cpp v0.9.8`

## Licenses

- Benchmark scripts, configurations, original test sentences, result JSONs, SVG charts, and checksums: Apache License 2.0 ([`LICENSE`](LICENSE)).
- COCO metadata subset ([`data/coco_val2017_ccby24.json`](data/coco_val2017_ccby24.json)): CC BY 4.0 (COCO Consortium; filtered subset).
- Proprietary scope: The licenses in this repository cover the published repository files only. They grant no rights in Kenosis, Kenosis Runtime, or Core Epoch's private benchmark binaries, which remain proprietary to Core Epoch LLC. The seven Kenosis `.onnx` files in that private benchmark bundle are derived from upstream Apache-2.0 and MIT models (listed in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)) and are not distributed by this repository.
- Third-party models, runtimes, and datasets: see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
