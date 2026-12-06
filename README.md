# Kenosis Runtime CPU Benchmarks

Core Epoch builds Kenosis, a Rust quantizer, and Kenosis Runtime, a private Rust CPU runtime. This repository runs head-to-head CPU benchmarks on GitHub-hosted Linux machines against ONNX Runtime, OpenVINO, faster-whisper, whisper.cpp, and audio.cpp. Every benchmark script, public test manifest, hash-pinned dependency lockfile, result JSON, and SVG chart lives here.

Kenosis makes smaller standard `.onnx` model files. On Depth-Anything-V2-Small (31.6 MB) and BGE-small-en-v1.5 (34.4 MB), the same `.onnx` file runs on CPU in both ONNX Runtime and OpenVINO. Public Kenosis models live at [huggingface.co/CoreEpoch](https://huggingface.co/CoreEpoch), and evaluation inquiries go to `contact@coreepoch.dev` ([coreepoch.dev](https://coreepoch.dev)).

Every machine assigned by GitHub-hosted Linux runners is shown below, including where another runtime leads or ties:

| Model | Processor | Fastest (2 threads) | Lowest peak RAM (2t) | Fastest load (2t) |
|---|---|---|---|---|
| Kokoro-82M | Intel Xeon 6975P-C (AMX) | Kenosis Runtime | Kenosis Runtime | Kenosis Runtime |
| Whisper-small | Intel Xeon Platinum 8370C | Kenosis Runtime | whisper.cpp | whisper.cpp |
| Depth-Anything-V2-Small | AMD EPYC 9V45 | OpenVINO (31.6 MB Kenosis file) | Kenosis Runtime | Kenosis Runtime |
| Depth-Anything-V2-Small | Intel Xeon 6975P-C (AMX) | OpenVINO (31.6 MB Kenosis file, tied FP32) | Kenosis Runtime | Kenosis Runtime |
| BGE-small-en-v1.5 (1x128) | AMD EPYC 9V74 | OpenVINO (34.4 MB Kenosis file) | Kenosis Runtime | Kenosis Runtime |
| BGE-small-en-v1.5 (1x128) | AMD EPYC 7763 (no VNNI) | ONNX Runtime (Xenova quantized) | Kenosis Runtime | Kenosis Runtime |

Full 1-thread and 2-thread timings, load times, and round ranges are in each result JSON.

## Kokoro-82M

Text-to-speech model (`hexgrad/Kokoro-82M`, Apache-2.0), with 13,718,511 downloads in 30 days on Hugging Face (checked 2026-12-06 UTC).

### Intel Xeon 6975P-C (VNNI and AMX)

![Kokoro-82M CPU benchmark on Intel Xeon 6975P-C](results/chart_kokoro_82m_full_intel_xeon_6975p_c.svg)

| Runtime and model | Size | 1 thread | 2 threads (speed) | Load (2t) | Peak RAM (2t) | Word error (25 clips) |
|---|---:|---:|---:|---:|---:|---:|
| **Kenosis Runtime + Kenosis `.onnx`** | **82.8 MB** | **1,266 ms** | **1,151 ms (8.17x RT)** | **403.2 ms** | **323.7 MiB** | **2.42% (17/703)** |
| ONNX Runtime + Kenosis `.onnx` (same) | 82.8 MB | 2,338 ms | 2,469 ms (3.84x RT) | 802.2 ms | 805.5 MiB | 2.56% (18/703) |
| ONNX Runtime + public uint8 | 177.5 MB | 3,756 ms | 3,748 ms (2.57x RT) | 758.8 ms | 694.9 MiB | 3.41% (24/703) |
| ONNX Runtime + Original (FP32) | 325.5 MB | 4,432 ms | 4,398 ms (2.14x RT) | 736.0 ms | 819.9 MiB | 3.13% (22/703) |
| ONNX Runtime + public quantized | 92.4 MB | 5,079 ms | 4,840 ms (1.95x RT) | 459.9 ms | 588.4 MiB | 2.99% (21/703) |
| audio.cpp (Q8_0 GGUF) | 189.6 MB | 13,430 ms | 12,689 ms (0.74x RT) | 627.3 ms | 1,262.9 MiB | 2.56% (18/703) |

- **Machine:** `Intel(R) Xeon(R) 6975P-C` (2 vCPUs, `avx_vnni`, `avx512_vnni`, `amx_int8`), measured 2026-12-06 UTC in run `47666596176` ([result JSON](results/result_kokoro_82m_full_intel_xeon_6975p_c.json)).
- **Input:** One spoken line (voice `bm_george`) using identical IPA phonemes across every engine. RT divides each engine's audio length (9.40 to 9.63 s) by its runtime.
- **Accuracy, load, and size:** Word error rate (WER) scores 25 LibriSpeech `test-clean` (CC BY 4.0) sentences with `faster-whisper base.en`. Sizes exclude the shared `bm_george.bin` voice file (522 KB) and tokenizer (`audio.cpp` bundles voices in its GGUF file). Kenosis Runtime load time includes model loading and worker thread setup. On the timing line, Kenosis Runtime output is bit-identical across 1 and 2 threads. No entries overlap across the three rounds.

## Whisper-small

Speech-to-text model (`openai/whisper-small` and `Systran/faster-whisper-small`), with 4,314,518 and 8,149,885 downloads in 30 days on Hugging Face (checked 2026-12-06 UTC).

### Intel Xeon Platinum 8370C (VNNI)

![Whisper-small CPU benchmark on Intel Xeon Platinum 8370C](results/chart_whisper_small_full_intel_xeon_platinum_8370c.svg)

| Runtime and model | Size | 1 thread | 2 threads (speed) | Load (2t) | Peak RAM (2t) | Word error (25 clips) |
|---|---:|---:|---:|---:|---:|---:|
| **Kenosis Runtime + Kenosis `.onnx`** | **249.3 MB** | **2,324 ms** | **2,129 ms (7.91x RT)** | **1,066.2 ms** | **554.7 MiB** | **2.42% (17/703)** |
| OpenVINO GenAI (public INT8) | 248.4 MB | 3,636 ms | 3,627 ms (4.64x RT) | 1,088.1 ms | 719.8 MiB | 2.13% (15/703) |
| faster-whisper (INT8) | 483.5 MB | 4,008 ms | 3,966 ms (4.25x RT) | 1,132.8 ms | 826.4 MiB | 2.42% (17/703) |
| ONNX Runtime (public INT8) | 249.1 MB | 4,743 ms | 4,675 ms (3.60x RT) | 1,330.7 ms | 1,048.1 MiB | 3.27% (23/703) |
| ONNX Runtime + Original (FP32) | 968.2 MB | 6,500 ms | 6,518 ms (2.58x RT) | 3,035.7 ms | 2,638.2 MiB | 2.13% (15/703) |
| whisper.cpp (Q8_0) | 264.5 MB | 10,641 ms | 10,879 ms (1.55x RT) | 189.7 ms | 420.8 MiB | 2.13% (15/703) |

- **Machine:** `Intel(R) Xeon(R) Platinum 8370C CPU @ 2.80GHz` (2 vCPUs, `avx512_vnni`), measured 2026-12-06 UTC in run `47666593115` ([result JSON](results/result_whisper_small_full_intel_xeon_platinum_8370c.json)).
- **Input:** One 16.84 s recorded speech WAV clip (`6930-75918-0014`, LibriSpeech `test-clean`, CC BY 4.0). Every engine runs English greedy decoding (`beam_size=1`, no timestamps).
- **Accuracy, decode, and size:** WER is measured over 25 LibriSpeech `test-clean` clips (703 words). Sizes sum model weights only (`faster-whisper` stores FP16 on disk; `whisper.cpp` bundles its tokenizer, while other runtimes use 2.5 to 2.7 MB of external tokenizer files, or 8.3 MB including OpenVINO's source files). Every runtime loads its tokenizer and decodes text inside its timed process (`whisper.cpp` sets its thread count when decoding starts, after model load). On the 16.84 s timing clip, Kenosis Runtime produces identical tokens at 1 and 2 threads. No entries overlap across the three rounds.

## Depth-Anything-V2-Small

Monocular depth model (`depth-anything/Depth-Anything-V2-Small-hf`, Apache-2.0), with 1,226,566 downloads in 30 days on Hugging Face (checked 2026-12-06 UTC).

### AMD EPYC 9V45 (VNNI)

![Depth-Anything-V2-Small CPU benchmark on AMD EPYC 9V45](results/chart_depth_anything_v2_small_full_amd_epyc_9v45.svg)

| Runtime and model | Size | 1 thread | 2 threads (fps) | Load (2t) | Peak RAM (2t) | Median SNR / delta1 |
|---|---:|---:|---:|---:|---:|---:|
| OpenVINO + Kenosis `.onnx` (31.6 MB) | 31.6 MB | 82.87 ms | 82.25 ms (12.16 fps) | 4,341.0 ms | 308.3 MiB | 30.53 dB / 0.9896 |
| **Kenosis Runtime + Kenosis `.onnx`** | **27.0 MB** | **97.35 ms** | **88.77 ms (11.27 fps)** | **106.8 ms** | **110.6 MiB** | **37.70 dB / 0.9992** |
| OpenVINO + Kenosis `.onnx` (27.0 MB) | 27.0 MB | 109.70 ms (tied) | 111.21 ms (8.99 fps, tied) | 3,987.4 ms | 279.5 MiB | 39.89 dB / 0.9993 |
| OpenVINO + Original (FP32) | 99.1 MB | 113.74 ms (tied) | 115.62 ms (8.65 fps, tied) | 4,047.0 ms | 424.6 MiB | 47.49 dB / 0.9996 |
| ONNX Runtime + Kenosis `.onnx` (31.6 MB) | 31.6 MB | 146.09 ms | 137.69 ms (7.26 fps) | 192.5 ms | 221.8 MiB | 31.12 dB / 0.9906 |
| ONNX Runtime + Kenosis `.onnx` (27.0 MB) | 27.0 MB | 255.79 ms (tied) | 240.45 ms (4.16 fps, tied) | 192.7 ms | 236.5 MiB | 40.94 dB / 0.9996 |
| ONNX Runtime + public uint8 | 27.3 MB | 237.78 ms (tied) | 241.00 ms (4.15 fps, tied) | 146.3 ms | 306.4 MiB | 30.73 dB / 0.9803 |
| ONNX Runtime + Original (FP32) | 99.1 MB | 265.31 ms (tied) | 267.97 ms (3.73 fps, tied) | 206.9 ms | 330.4 MiB | Reference |
| OpenVINO + public uint8 | 27.3 MB | 262.43 ms (tied) | 271.43 ms (3.68 fps, tied) | 5,118.8 ms | 620.9 MiB | 29.03 dB / 0.9778 |

- **Machine:** `AMD EPYC 9V45 96-Core Processor` (2 vCPUs, `avx_vnni`, `avx512_vnni`, `avx512_bf16`), measured 2026-12-06 UTC in run `47667258508` ([result JSON](results/result_depth_anything_v2_small_full_amd_epyc_9v45.json)).
- **Tied at 1t:** OpenVINO 27.0 MB and OpenVINO FP32. ONNX Runtime 27.0 MB ties ONNX Runtime public uint8, OpenVINO public uint8, and ONNX Runtime FP32 (the last two also tie).
- **Tied at 2t:** OpenVINO 27.0 MB and OpenVINO FP32. ONNX Runtime 27.0 MB and ONNX Runtime public uint8. ONNX Runtime FP32 and OpenVINO public uint8.

### Intel Xeon 6975P-C (VNNI and AMX)

![Depth-Anything-V2-Small CPU benchmark on Intel Xeon 6975P-C](results/chart_depth_anything_v2_small_full_intel_xeon_6975p_c.svg)

| Runtime and model | Size | 1 thread | 2 threads (fps) | Load (2t) | Peak RAM (2t) | Median SNR / delta1 |
|---|---:|---:|---:|---:|---:|---:|
| OpenVINO + Kenosis `.onnx` (31.6 MB) | 31.6 MB | 64.94 ms (tied) | 64.79 ms (15.43 fps, tied) | 5,857.0 ms | 324.9 MiB | 30.62 dB / 0.9887 |
| OpenVINO + Original (FP32) | 99.1 MB | 64.87 ms (tied) | 64.86 ms (15.42 fps, tied) | 5,443.7 ms | 429.9 MiB | 47.88 dB / 0.9998 |
| OpenVINO + Kenosis `.onnx` (27.0 MB) | 27.0 MB | 87.25 ms | 87.56 ms (11.42 fps) | 5,406.5 ms | 283.6 MiB | 40.05 dB / 0.9993 |
| **Kenosis Runtime + Kenosis `.onnx`** | **27.0 MB** | **138.24 ms** | **131.40 ms (7.61 fps)** | **108.4 ms** | **110.6 MiB** | **35.98 dB / 0.9989** |
| ONNX Runtime + Kenosis `.onnx` (31.6 MB) | 31.6 MB | 168.05 ms | 164.21 ms (6.09 fps) | 238.0 ms | 220.8 MiB | 31.12 dB / 0.9906 |
| ONNX Runtime + Original (FP32) | 99.1 MB | 323.46 ms | 332.43 ms (3.01 fps) | 241.8 ms | 328.1 MiB | Reference |
| OpenVINO + public uint8 | 27.3 MB | 355.53 ms | 355.59 ms (2.81 fps) | 6,361.6 ms | 622.4 MiB | 28.94 dB / 0.9779 |
| ONNX Runtime + Kenosis `.onnx` (27.0 MB) | 27.0 MB | 377.22 ms | 366.92 ms (2.73 fps) | 209.0 ms | 236.7 MiB | 40.94 dB / 0.9996 |
| ONNX Runtime + public uint8 | 27.3 MB | 386.94 ms | 378.50 ms (2.64 fps) | 173.9 ms | 306.6 MiB | 30.73 dB / 0.9803 |

- **Machine:** `Intel(R) Xeon(R) 6975P-C` (2 vCPUs, `avx_vnni`, `avx512_vnni`, `amx_int8`), measured 2026-12-06 UTC in run `47666590072` ([result JSON](results/result_depth_anything_v2_small_full_intel_xeon_6975p_c.json)).
- **Tied at 1t and 2t:** OpenVINO 31.6 MB and OpenVINO FP32.
- **Input:** One 364x364 RGB image (`000000078565.jpg`, COCO val2017, tagged Flickr Commons No known copyright restrictions).
- **Files, accuracy, and load:** Kenosis Runtime uses the 27.0 MB file; ONNX Runtime and OpenVINO use the 31.6 MB file (the 27.0 MB file is also timed in both runtimes). Accuracy is measured across 24 COCO val2017 images tagged CC BY 2.0 or Flickr Commons in COCO metadata. Signal-to-noise ratio (SNR, higher is closer to FP32) and `delta1` (share of pixels with depth ratio under 1.25 vs FP32) report medians. Kenosis Runtime load time includes model loading, worker thread setup, and buffer allocation (OpenVINO creates its inference request after load timing). On the timing image, Kenosis Runtime output is bit-identical across 1 and 2 threads on both CPUs.

## BGE-small-en-v1.5

Text embedding model (`BAAI/bge-small-en-v1.5`, MIT), with 40,832,675 downloads in 30 days on Hugging Face (checked 2026-12-06 UTC).

### AMD EPYC 9V74 (VNNI)

![BGE-small-en-v1.5 CPU benchmark on AMD EPYC 9V74](results/chart_bge_small_en_v1_5_full_amd_epyc_9v74.svg)

| Runtime and model | Size | 1t (1x128) | 2t (1x128) | 2t (16x128) | Load (1x128, 2t) | Peak RAM (1x128, 2t) | Mean cosine vs FP32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| OpenVINO + Kenosis `.onnx` (34.4 MB) | 34.4 MB | 18.55 ms | 18.68 ms | 281.61 ms | 767.6 ms | 250.9 MiB | 0.9915 |
| **Kenosis Runtime + Kenosis `.onnx`** | **34.0 MB** | **23.38 ms (tied)** | **21.94 ms (tied)** | **360.83 ms (tied)** | **88.9 ms** | **83.0 MiB** | **0.9995** |
| ONNX Runtime + Xenova quantized | 34.0 MB | 22.05 ms | 22.00 ms (tied) | 349.50 ms | 110.0 ms | 132.3 MiB | 0.9959 |
| ONNX Runtime + Kenosis `.onnx` (34.4 MB) | 34.4 MB | 23.15 ms (tied) | 24.68 ms (tied) | 364.06 ms (tied) | 137.9 ms | 133.2 MiB | 0.9915 |
| ONNX Runtime + public INT8 (Xenova) | 33.8 MB | 26.89 ms | 24.75 ms (tied) | 385.07 ms | 110.3 ms | 135.1 MiB | 0.9790 |
| OpenVINO + Original (FP32) | 133.1 MB | 30.31 ms | 30.36 ms | 461.52 ms | 493.6 ms | 372.5 MiB | >0.9999 |
| ONNX Runtime + Original (FP32) | 133.1 MB | 58.30 ms | 57.90 ms | 923.97 ms | 240.9 ms | 252.6 MiB | Reference |
| ONNX Runtime + Qdrant optimized | 66.5 MB | 63.47 ms | 59.87 ms | 972.32 ms | 189.3 ms | 240.9 MiB | >0.9999 |

- **Machine:** `AMD EPYC 9V74 80-Core Processor` (2 vCPUs, `avx512_vnni`, `avx512_bf16`), measured 2026-12-06 UTC in run `47666586572` ([result JSON](results/result_bge_small_en_v1_5_full_amd_epyc_9v74.json)).
- **Tied at 1t (1x128):** Kenosis Runtime and ONNX Runtime 34.4 MB.
- **Tied at 2t (1x128):** Kenosis Runtime and ONNX Runtime Xenova quantized. ONNX Runtime 34.4 MB and ONNX Runtime public INT8 (Xenova).
- **Tied at 2t (16x128):** Kenosis Runtime and ONNX Runtime 34.4 MB.

### AMD EPYC 7763 (no VNNI)

![BGE-small-en-v1.5 CPU benchmark on AMD EPYC 7763](results/chart_bge_small_en_v1_5_full_amd_epyc_7763.svg)

| Runtime and model | Size | 1t (1x128) | 2t (1x128) | 2t (16x128) | Load (1x128, 2t) | Peak RAM (1x128, 2t) | Mean cosine vs FP32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ONNX Runtime + Xenova quantized | 34.0 MB | 42.38 ms | 43.72 ms | 677.80 ms | 139.3 ms | 131.3 MiB | 0.9960 |
| ONNX Runtime + Kenosis `.onnx` (34.4 MB) | 34.4 MB | 43.42 ms | 45.97 ms (tied) | 684.96 ms | 168.9 ms | 132.3 MiB | 0.9915 |
| ONNX Runtime + public INT8 (Xenova) | 33.8 MB | 47.62 ms | 46.36 ms (tied) | 712.72 ms | 135.3 ms | 134.0 MiB | 0.9791 |
| ONNX Runtime + Original (FP32) | 133.1 MB | 70.45 ms | 69.01 ms (tied) | 1,071.78 ms (tied) | 322.7 ms | 251.3 MiB | Reference |
| OpenVINO + Original (FP32) | 133.1 MB | 69.80 ms | 69.57 ms (tied) | 1,066.49 ms (tied) | 593.1 ms | 371.1 MiB | 1.0000 |
| ONNX Runtime + Qdrant optimized | 66.5 MB | 77.14 ms | 71.78 ms (tied) | 1,138.99 ms | 228.3 ms | 239.7 MiB | >0.9999 |
| **Kenosis Runtime + Kenosis `.onnx`** | **34.0 MB** | **72.04 ms** | **71.90 ms (tied)** | **1,160.14 ms** | **121.9 ms** | **82.9 MiB** | **0.9995** |
| OpenVINO + Kenosis `.onnx` (34.4 MB) | 34.4 MB | 81.36 ms | 81.39 ms | 1,250.19 ms | 967.6 ms | 251.5 MiB | 0.9915 |

- **Machine:** `AMD EPYC 7763 64-Core Processor` (2 vCPUs, `avx2`, no VNNI), measured 2026-12-06 UTC in run `47667051532` ([result JSON](results/result_bge_small_en_v1_5_full_amd_epyc_7763.json)).
- **Tied at 2t (1x128):** ONNX Runtime 34.4 MB and ONNX Runtime public INT8 (Xenova). ONNX Runtime FP32 and OpenVINO FP32. ONNX Runtime Qdrant optimized and Kenosis Runtime. (No entries overlap at 1t 1x128.)
- **Tied at 2t (16x128):** OpenVINO FP32 and ONNX Runtime FP32.
- **Input and files:** Tokenized English text from [`data/bert_sentences_64.json`](data/bert_sentences_64.json) (1x128 and 16x128 tokens, 3 alternating rounds). Kenosis Runtime runs the 34.0 MB file; ONNX Runtime and OpenVINO run the 34.4 MB file.
- **Accuracy and load:** Mean cosine similarity against ONNX Runtime FP32 across 64 sentences at 64 tokens (1.0 is identical). Kenosis Runtime load time includes model loading and worker thread setup. On both timing inputs (1x128 and 16x128), Kenosis Runtime output is bit-identical across 1 and 2 threads on both CPUs.

## Protocol and Verification

- **Process isolation:** Each runtime runs in a fresh child process with one warmup pass and three timed runs.
- **Alternating rounds:** Full runs execute three alternating rounds (round two reverses engine order) and report the median across rounds. Entries in a chart or table whose three round timings overlap are marked tied.
- **Hardware disclosure:** Every result JSON logs the CPU model, logical CPU count, `/proc/cpuinfo` flags, compared runtime versions, and model file SHA-256 hashes. The private asset release tag and archive SHA-256 are pinned in [`models.json`](models.json).
- **Dependency pinning:** Every direct and transitive Python package is pinned to an exact version and SHA-256 wheel hash in [`requirements.txt`](requirements.txt) and installed with `pip install --require-hashes --only-binary=:all:`.
- **Verification:** Verify committed results from the repository root with `sha256sum -c results/SHA256SUMS.txt`. On public runs, GitHub Artifact Attestations record provenance in Sigstore's transparency log, verifiable with `gh attestation verify results/<file> --owner CoreEpoch`.

## Limits

- Benchmarks run on Linux x64 only (no ARM binary yet).
- All six committed result JSONs ran on commit `480787d` on 2-vCPU GitHub-hosted Linux runners; the SVG charts are rendered from those JSONs by [`scripts/render_charts.py`](scripts/render_charts.py).
- Kenosis Runtime source code and compiled binaries remain private in `CoreEpoch/kenosis`.
- Compared runtimes are pinned in [`models.json`](models.json) and [`requirements.txt`](requirements.txt):
  - `onnxruntime 1.32.0`
  - `openvino 2026.5.0`, `openvino-genai 2026.5.0.0`, `openvino-tokenizers 2026.5.0.0`
  - `faster-whisper 1.2.1`, `ctranslate2 4.9.2`
  - `whisper.cpp v1.9.6`, `audio.cpp v0.9.7`

## Licenses

- Benchmark scripts, configurations, original test sentences, result JSONs, SVG charts, and checksums: Apache License 2.0 ([`LICENSE`](LICENSE)).
- COCO metadata subset ([`data/coco_val2017_ccby24.json`](data/coco_val2017_ccby24.json)): CC BY 4.0 (COCO Consortium; filtered subset).
- Proprietary scope: The licenses in this repository cover the published repository files only. They grant no rights in Kenosis, Kenosis Runtime, or Core Epoch's private benchmark binaries, which remain proprietary to Core Epoch LLC. The seven Kenosis `.onnx` files in that private benchmark bundle are derived from upstream Apache-2.0 and MIT models (listed in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)) and are not distributed by this repository.
- Third-party models, runtimes, and datasets: see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
