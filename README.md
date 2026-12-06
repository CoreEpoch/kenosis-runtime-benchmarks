# Kenosis Runtime CPU Benchmarks

Core Epoch builds Kenosis, a Rust quantizer, and Kenosis Runtime, a private Rust CPU runtime. This repository runs head-to-head CPU benchmarks on GitHub-hosted Linux machines against ONNX Runtime, OpenVINO, faster-whisper, whisper.cpp, and audio.cpp. Every benchmark script, public test manifest, hash-pinned dependency lockfile, result JSON, and SVG chart lives here.

Kenosis produces smaller standard `.onnx` model files. On Depth-Anything-V2-Small and BGE-small-en-v1.5, the same `.onnx` file runs on CPU in both ONNX Runtime and OpenVINO.

Every machine assigned by GitHub-hosted Linux runners is shown below, including where another runtime leads:

- **Speed:** Kenosis Runtime leads on VNNI CPUs without AMX, except OpenVINO on our 31.6 MB Depth-Anything-V2-Small file (AMD EPYC 9V74). On Intel Xeon 6975P-C (AMX), Kenosis Runtime leads Whisper-small, while OpenVINO leads BGE-small-en-v1.5 and ONNX Runtime (Xenova quantized) also beats Kenosis Runtime there. On AMD EPYC 7763 (no VNNI), ONNX Runtime, OpenVINO, and faster-whisper beat Kenosis Runtime on speed.
- **Peak memory:** Kenosis Runtime uses less peak memory than every rival except whisper.cpp on Whisper-small (Intel Xeon 6975P-C and AMD EPYC 7763).
- **Load time:** Kenosis Runtime loads fastest across all runs only on Depth-Anything-V2-Small (weight load before state setup; see note below). On Whisper-small, whisper.cpp, OpenVINO GenAI, faster-whisper, and ONNX Runtime public INT8 (AMD EPYC 7763) load faster. On Kokoro-82M, ONNX Runtime public quantized loads faster on Intel Xeon Platinum 8573C and AMD EPYC 7763. On BGE-small-en-v1.5, ONNX Runtime with Xenova's files loads faster on some runs across all three CPUs.

## Kokoro-82M

Text-to-speech model (`hexgrad/Kokoro-82M`, Apache-2.0), with 13,768,540 downloads in 30 days on Hugging Face (checked 2026-12-06 UTC).

### Intel Xeon Platinum 8573C (VNNI)

![Kokoro-82M CPU benchmark on Intel Xeon Platinum 8573C](results/chart_kokoro_82m_full_intel_xeon_platinum_8573c.svg)

| Runtime and model | Size | 1 thread | 2 threads (speed) | Load (2t) | Peak RAM (2t) | Word error (25 clips) |
|---|---:|---:|---:|---:|---:|---:|
| **Kenosis Runtime + Kenosis `.onnx`** | **82.8 MB** | **1,308 ms** | **1,236 ms (7.60x RT)** | **468.0 ms** | **323.7 MiB** | **2.42% (17/703)** |
| ONNX Runtime + Kenosis `.onnx` (same) | 82.8 MB | 2,752 ms | 2,793 ms (3.39x RT) | 765.6 ms | 805.5 MiB | 2.56% (18/703) |
| ONNX Runtime + public uint8 | 177.5 MB | 4,310 ms | 4,216 ms (2.28x RT) | 725.0 ms | 694.3 MiB | 3.41% (24/703) |
| ONNX Runtime + Original (FP32) | 325.5 MB | 5,065 ms | 5,100 ms (1.84x RT) | 745.2 ms | 815.0 MiB | 3.13% (22/703) |
| ONNX Runtime + public quantized | 92.4 MB | 5,570 ms | 5,397 ms (1.75x RT) | 428.1 ms | 588.3 MiB | 2.99% (21/703) |
| audio.cpp (Q8_0 GGUF) | 189.6 MB | 16,041 ms | 15,349 ms (0.61x RT) | 676.0 ms | 1,262.7 MiB | 2.56% (18/703) |

- **Machine:** `INTEL(R) XEON(R) PLATINUM 8573C` (2 vCPUs, `avx512_vnni`), measured 2026-12-06 UTC in run `47596838867` ([result JSON](results/result_kokoro_82m_full_intel_xeon_platinum_8573c.json)).

### AMD EPYC 7763 (no VNNI)

![Kokoro-82M CPU benchmark on AMD EPYC 7763](results/chart_kokoro_82m_full_amd_epyc_7763.svg)

| Runtime and model | Size | 1 thread | 2 threads (speed) | Load (2t) | Peak RAM (2t) | Word error (25 clips) |
|---|---:|---:|---:|---:|---:|---:|
| ONNX Runtime + Kenosis `.onnx` (same) | 82.8 MB | 4,458 ms | 4,682 ms (2.02x RT) | 807.6 ms | 806.5 MiB | 2.84% (20/703) |
| ONNX Runtime + public quantized | 92.4 MB | 5,708 ms | 5,763 ms (1.64x RT) | 448.6 ms | 589.3 MiB | 2.56% (18/703) |
| **Kenosis Runtime + Kenosis `.onnx`** | **82.8 MB** | **6,071 ms** | **5,948 ms (1.58x RT)** | **437.4 ms** | **323.5 MiB** | **2.42% (17/703)** |
| ONNX Runtime + public uint8 | 177.5 MB | 6,361 ms | 6,234 ms (1.54x RT) | 755.3 ms | 694.1 MiB | 3.13% (22/703) |
| ONNX Runtime + Original (FP32) | 325.5 MB | 7,261 ms | 6,990 ms (1.34x RT) | 830.4 ms | 815.4 MiB | 3.13% (22/703) |
| audio.cpp (Q8_0 GGUF) | 189.6 MB | 15,689 ms | 14,720 ms (0.64x RT) | 696.0 ms | 1,266.5 MiB | 2.56% (18/703) |

- **Machine:** `AMD EPYC 7763 64-Core Processor` (2 vCPUs, `avx2`, no VNNI), measured 2026-12-06 UTC in run `47592089165` ([result JSON](results/result_kokoro_82m_full_amd_epyc_7763.json)).
- **Input:** One spoken line (voice `bm_george`) using identical IPA phonemes across every engine. RT divides each engine's audio length (9.40 to 9.63 s) by its runtime.
- **Accuracy and size:** Word error rate (WER) scores 25 LibriSpeech `test-clean` (CC BY 4.0) sentences with `faster-whisper base.en`. Sizes exclude the shared `bm_george.bin` voice file (522 KB) and tokenizer (`audio.cpp` bundles voices in its GGUF file). On the timing line, Kenosis Runtime output is bit-identical across 1 and 2 threads on both CPUs. In the committed runs, Kenosis Runtime load time measures weight loading before worker thread pool setup.

## Whisper-small

Speech-to-text model (`openai/whisper-small` and `Systran/faster-whisper-small`), with 4,282,072 and 8,061,937 downloads in 30 days on Hugging Face (checked 2026-12-06 UTC).

### Intel Xeon 6975P-C (VNNI and AMX)

![Whisper-small CPU benchmark on Intel Xeon 6975P-C](results/chart_whisper_small_full_intel_xeon_6975p_c.svg)

| Runtime and model | Size | 1 thread | 2 threads (speed) | Load (2t) | Peak RAM (2t) | Word error (25 clips) |
|---|---:|---:|---:|---:|---:|---:|
| **Kenosis Runtime + Kenosis `.onnx`** | **249.3 MB** | **1,879 ms** | **1,664 ms (10.12x RT)** | **967.4 ms** | **551.6 MiB** | **2.42% (17/703)** |
| OpenVINO GenAI (public INT8) | 248.4 MB | 1,947 ms | 1,941 ms (8.68x RT) | 813.1 ms | 810.4 MiB | 2.13% (15/703) |
| faster-whisper (INT8) | 483.5 MB | 2,675 ms | 2,612 ms (6.45x RT) | 931.4 ms | 825.9 MiB | 2.42% (17/703) |
| whisper.cpp (Q8_0) | 264.5 MB | 3,949 ms | 3,171 ms (5.31x RT) | 166.7 ms | 447.1 MiB | 2.28% (16/703) |
| ONNX Runtime (public INT8) | 249.1 MB | 3,508 ms | 3,926 ms (4.29x RT) | 1,202.3 ms | 1,049.2 MiB | 3.27% (23/703) |
| ONNX Runtime + Original (FP32) | 968.2 MB | 4,903 ms | 5,108 ms (3.30x RT) | 2,727.7 ms | 2,638.1 MiB | 2.13% (15/703) |

- **Machine:** `Intel(R) Xeon(R) 6975P-C` (2 vCPUs, `avx_vnni`, `avx512_vnni`, `amx_int8`), measured 2026-12-06 UTC in run `47596374907` ([result JSON](results/result_whisper_small_full_intel_xeon_6975p_c.json)).

### AMD EPYC 7763 (no VNNI)

![Whisper-small CPU benchmark on AMD EPYC 7763](results/chart_whisper_small_full_amd_epyc_7763.svg)

| Runtime and model | Size | 1 thread | 2 threads (speed) | Load (2t) | Peak RAM (2t) | Word error (25 clips) |
|---|---:|---:|---:|---:|---:|---:|
| faster-whisper (INT8) | 483.5 MB | 5,196 ms | 4,628 ms (3.64x RT) | 1,033.6 ms | 626.6 MiB | 1.99% (14/703) |
| ONNX Runtime (public INT8) | 249.1 MB | 4,677 ms | 4,799 ms (3.51x RT) | 1,088.3 ms | 1,048.1 MiB | 3.56% (25/703) |
| **Kenosis Runtime + Kenosis `.onnx`** | **249.3 MB** | **5,448 ms** | **5,213 ms (3.23x RT)** | **1,083.1 ms** | **551.4 MiB** | **2.42% (17/703)** |
| OpenVINO GenAI (public INT8) | 248.4 MB | 6,027 ms | 6,016 ms (2.80x RT) | 991.8 ms | 721.8 MiB | 2.13% (15/703) |
| ONNX Runtime + Original (FP32) | 968.2 MB | 6,267 ms | 6,164 ms (2.73x RT) | 2,767.5 ms | 2,624.4 MiB | 2.13% (15/703) |
| whisper.cpp (Q8_0) | 264.5 MB | 10,782 ms | 9,717 ms (1.73x RT) | 207.0 ms | 420.7 MiB | 2.13% (15/703) |

- **Machine:** `AMD EPYC 7763 64-Core Processor` (2 vCPUs, `avx2`, no VNNI), measured 2026-12-06 UTC in run `47591725041` ([result JSON](results/result_whisper_small_full_amd_epyc_7763.json)).
- **Input:** One 16.84 s recorded speech WAV clip (`6930-75918-0014`, LibriSpeech `test-clean`, CC BY 4.0). Every engine runs English greedy decoding (`beam_size=1`, no timestamps).
- **Accuracy and size:** WER is measured over 25 LibriSpeech `test-clean` clips (703 words). Sizes sum model weights only (`faster-whisper` stores FP16 on disk; `whisper.cpp` bundles its tokenizer, while other runtimes use 2.2 to 2.7 MB of external tokenizer files). Kenosis Runtime outputs raw token IDs decoded in the parent harness, so its load time, runtime, and peak RAM exclude tokenizer load and decode. On the 16.84 s timing clip, Kenosis Runtime produces identical tokens at 1 and 2 threads on both CPUs.

## Depth-Anything-V2-Small

Monocular depth model (`depth-anything/Depth-Anything-V2-Small-hf`, Apache-2.0), with 1,201,248 downloads in 30 days on Hugging Face (checked 2026-12-06 UTC).

### AMD EPYC 9V74 (VNNI)

![Depth-Anything-V2-Small CPU benchmark on AMD EPYC 9V74](results/chart_depth_anything_v2_small_full_amd_epyc_9v74.svg)

| Runtime and model | Size | 1 thread | 2 threads (fps) | Load (2t) | Peak RAM (2t) | Median SNR / delta1 |
|---|---:|---:|---:|---:|---:|---:|
| **Kenosis Runtime + Kenosis `.onnx`** | **27.0 MB** | **182 ms** | **169 ms (5.93 fps)** | **92.3 ms** | **110.6 MiB** | **37.70 dB / 0.9992** |
| OpenVINO + Kenosis `.onnx` (31.6 MB) | 31.6 MB | 171 ms | 172 ms (5.81 fps) | 5,517.7 ms | 308.3 MiB | 30.53 dB / 0.9896 |
| OpenVINO + Kenosis `.onnx` (27.0 MB) | 27.0 MB | 236 ms | 237 ms (4.21 fps) | 5,004.0 ms | 279.4 MiB | 39.89 dB / 0.9993 |
| OpenVINO + Original (FP32) | 99.1 MB | 247 ms | 248 ms (4.04 fps) | 5,044.4 ms | 424.6 MiB | 47.49 dB / 0.9996 |
| ONNX Runtime + Kenosis `.onnx` (31.6 MB) | 31.6 MB | 273 ms | 263 ms (3.80 fps) | 248.5 ms | 220.2 MiB | 31.12 dB / 0.9906 |
| ONNX Runtime + public uint8 | 27.3 MB | 450 ms | 453 ms (2.21 fps) | 179.8 ms | 305.4 MiB | 30.73 dB / 0.9803 |
| ONNX Runtime + Kenosis `.onnx` (27.0 MB) | 27.0 MB | 477 ms | 456 ms (2.19 fps) | 236.3 ms | 235.8 MiB | 40.94 dB / 0.9996 |
| OpenVINO + public uint8 | 27.3 MB | 523 ms | 531 ms (1.88 fps) | 6,273.2 ms | 620.9 MiB | 29.03 dB / 0.9778 |
| ONNX Runtime + Original (FP32) | 99.1 MB | 529 ms | 551 ms (1.81 fps) | 240.0 ms | 328.1 MiB | Reference |

- **Machine:** `AMD EPYC 9V74 80-Core Processor` (2 vCPUs, `avx512_vnni`, `avx512_bf16`), measured 2026-12-06 UTC in run `47590989231` ([result JSON](results/result_depth_anything_v2_small_full_amd_epyc_9v74.json)).
- **Input:** One 364x364 RGB image (`000000078565.jpg`, COCO val2017, tagged Flickr Commons No known copyright restrictions).
- **Accuracy:** Measured across 24 COCO val2017 images tagged CC BY 2.0 or Flickr Commons in COCO metadata. Signal-to-noise ratio (SNR, higher is closer to FP32) and `delta1` (share of pixels with depth ratio under 1.25 vs FP32) report medians. On the timing image, Kenosis Runtime output is bit-identical across 1 and 2 threads. In the committed runs, Kenosis Runtime load time measures weight loading before worker thread pool and buffer setup.

## BGE-small-en-v1.5

Text embedding model (`BAAI/bge-small-en-v1.5`, MIT), with 41,027,160 downloads in 30 days on Hugging Face (checked 2026-12-06 UTC).

### Intel Xeon Platinum 8573C (VNNI)

![BGE-small-en-v1.5 CPU benchmark on Intel Xeon Platinum 8573C](results/chart_bge_small_en_v1_5_full_intel_xeon_platinum_8573c.svg)

| Runtime and model | Size | 1t (1x128) | 2t (1x128) | 2t (16x128) | Load (1x128, 2t) | Peak RAM (1x128, 2t) | Mean cosine vs FP32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Kenosis Runtime + Kenosis `.onnx`** | **34.0 MB** | **23.94 ms** | **22.38 ms** | **373.12 ms** | **113.7 ms** | **83.0 MiB** | **0.9995** |
| OpenVINO + Kenosis `.onnx` (same) | 34.0 MB | 25.96 ms | 24.04 ms | 386.62 ms | 504.2 ms | 221.1 MiB | 0.9997 |
| ONNX Runtime + Xenova quantized | 34.0 MB | 32.14 ms | 26.63 ms | 415.71 ms | 119.3 ms | 132.6 MiB | 0.9959 |
| ONNX Runtime + public INT8 (Xenova) | 33.8 MB | 38.65 ms | 29.67 ms | 485.06 ms | 121.8 ms | 136.1 MiB | 0.9790 |
| OpenVINO + Original (FP32) | 133.1 MB | 44.16 ms | 43.27 ms | 641.29 ms | 556.0 ms | 373.5 MiB | 1.0000 |
| ONNX Runtime + Original (FP32) | 133.1 MB | 59.37 ms | 51.01 ms | 806.50 ms | 261.0 ms | 252.6 MiB | Reference |
| ONNX Runtime + Qdrant optimized | 66.5 MB | 66.40 ms | 54.91 ms | 961.36 ms | 199.4 ms | 240.9 MiB | >0.9999 |
| ONNX Runtime + Kenosis `.onnx` (same) | 34.0 MB | 70.05 ms | 64.56 ms | 1,056.82 ms | 190.7 ms | 142.8 MiB | 0.9997 |

- **Machine:** `INTEL(R) XEON(R) PLATINUM 8573C` (2 vCPUs, `avx512_vnni`), measured 2026-12-06 UTC in run `47591599520` ([result JSON](results/result_bge_small_en_v1_5_full_intel_xeon_platinum_8573c.json)).

### Intel Xeon 6975P-C (VNNI and AMX)

![BGE-small-en-v1.5 CPU benchmark on Intel Xeon 6975P-C](results/chart_bge_small_en_v1_5_full_intel_xeon_6975p_c.svg)

| Runtime and model | Size | 1t (1x128) | 2t (1x128) | 2t (16x128) | Load (1x128, 2t) | Peak RAM (1x128, 2t) | Mean cosine vs FP32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| OpenVINO + Original (FP32) | 133.1 MB | 9.12 ms | 9.18 ms | 125.32 ms | 435.5 ms | 373.3 MiB | >0.9999 |
| OpenVINO + Kenosis `.onnx` (same) | 34.0 MB | 9.62 ms | 9.54 ms | 155.96 ms | 396.4 ms | 223.2 MiB | 0.9998 |
| ONNX Runtime + Xenova quantized | 34.0 MB | 19.65 ms | 16.06 ms | 253.40 ms | 114.8 ms | 131.0 MiB | 0.9959 |
| **Kenosis Runtime + Kenosis `.onnx`** | **34.0 MB** | **18.90 ms** | **17.40 ms** | **279.41 ms** | **89.0 ms** | **83.1 MiB** | **0.9995** |
| ONNX Runtime + public INT8 (Xenova) | 33.8 MB | 24.41 ms | 18.56 ms | 304.90 ms | 112.4 ms | 136.3 MiB | 0.9790 |
| ONNX Runtime + Original (FP32) | 133.1 MB | 44.74 ms | 40.22 ms | 616.14 ms | 240.0 ms | 254.8 MiB | Reference |
| ONNX Runtime + Qdrant optimized | 66.5 MB | 50.71 ms | 43.61 ms | 727.56 ms | 177.5 ms | 241.1 MiB | >0.9999 |
| ONNX Runtime + Kenosis `.onnx` (same) | 34.0 MB | 52.78 ms | 48.81 ms | 755.13 ms | 142.8 ms | 142.9 MiB | 0.9997 |

- **Machine:** `Intel(R) Xeon(R) 6975P-C` (2 vCPUs, `avx_vnni`, `avx512_vnni`, `amx_int8`), measured 2026-12-06 UTC in run `47591605990` ([result JSON](results/result_bge_small_en_v1_5_full_intel_xeon_6975p_c.json)).

### AMD EPYC 7763 (no VNNI)

![BGE-small-en-v1.5 CPU benchmark on AMD EPYC 7763](results/chart_bge_small_en_v1_5_full_amd_epyc_7763.svg)

| Runtime and model | Size | 1t (1x128) | 2t (1x128) | 2t (16x128) | Load (1x128, 2t) | Peak RAM (1x128, 2t) | Mean cosine vs FP32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ONNX Runtime + Xenova quantized | 34.0 MB | 42.14 ms | 43.46 ms | 696.69 ms | 139.4 ms | 130.4 MiB | 0.9960 |
| ONNX Runtime + public INT8 (Xenova) | 33.8 MB | 47.79 ms | 45.79 ms | 727.55 ms | 136.5 ms | 135.5 MiB | 0.9791 |
| ONNX Runtime + Original (FP32) | 133.1 MB | 70.53 ms | 69.31 ms | 1,085.02 ms | 328.5 ms | 253.5 MiB | Reference |
| OpenVINO + Original (FP32) | 133.1 MB | 69.84 ms | 70.59 ms | 1,103.24 ms | 624.7 ms | 371.1 MiB | 1.0000 |
| OpenVINO + Kenosis `.onnx` (same) | 34.0 MB | 71.85 ms | 72.03 ms | 1,149.79 ms | 544.0 ms | 222.1 MiB | 0.9998 |
| ONNX Runtime + Qdrant optimized | 66.5 MB | 78.12 ms | 72.22 ms | 1,170.47 ms | 231.0 ms | 239.8 MiB | >0.9999 |
| **Kenosis Runtime + Kenosis `.onnx`** | **34.0 MB** | **73.20 ms** | **72.50 ms** | **1,190.28 ms** | **121.5 ms** | **83.0 MiB** | **0.9995** |
| ONNX Runtime + Kenosis `.onnx` (same) | 34.0 MB | 107.42 ms | 106.79 ms | 1,722.39 ms | 223.2 ms | 141.6 MiB | 0.9997 |

- **Machine:** `AMD EPYC 7763 64-Core Processor` (2 vCPUs, `avx2`, no VNNI), measured 2026-12-06 UTC in run `47590994763` ([result JSON](results/result_bge_small_en_v1_5_full_amd_epyc_7763.json)).
- **Input:** Tokenized English text from [`data/bert_sentences_64.json`](data/bert_sentences_64.json) (1x128 and 16x128 tokens, 3 alternating rounds).
- **Accuracy:** Mean cosine similarity against ONNX Runtime FP32 across 64 sentences at 64 tokens (1.0 is identical). On both timing inputs (1x128 and 16x128), Kenosis Runtime output is bit-identical across 1 and 2 threads on all three CPUs.

## Protocol and Verification

- **Process isolation:** Each runtime runs in a fresh child process with one warmup pass and three timed runs.
- **Alternating rounds:** Full runs execute three alternating rounds (round two reverses engine order) and report the median across rounds.
- **Hardware disclosure:** Every result JSON logs the CPU model, logical CPU count, `/proc/cpuinfo` flags, compared runtime versions, and model file SHA-256 hashes. The private asset release tag and archive SHA-256 are pinned in [`models.json`](models.json).
- **Dependency pinning:** Every direct and transitive Python package is pinned to an exact version and SHA-256 wheel hash in [`requirements.txt`](requirements.txt) and installed with `pip install --require-hashes --only-binary=:all:`.
- **Verification:** Verify committed results with `sha256sum -c results/SHA256SUMS.txt`. On public runs, GitHub Artifact Attestations record provenance in Sigstore's transparency log, verifiable with `gh attestation verify results/<file> --owner CoreEpoch`.

## Limits

- Benchmarks run on Linux x64 only (no ARM binary yet).
- All eight committed full results ran on commit `da8a6ff` on 2-vCPU GitHub-hosted Linux runners.
- Kenosis Runtime source code and compiled binaries remain private in `CoreEpoch/kenosis`.
- Compared runtimes are pinned in [`models.json`](models.json) and [`requirements.txt`](requirements.txt):
  - `onnxruntime 1.32.0`
  - `openvino 2026.5.0`, `openvino-genai 2026.5.0.0`, `openvino-tokenizers 2026.5.0.0`
  - `faster-whisper 1.2.1`, `ctranslate2 4.9.2`
  - `whisper.cpp v1.9.6`, `audio.cpp v0.9.7`

## Licenses

- Benchmark scripts, configurations, original test sentences, result JSONs, SVG charts, and checksums: Apache License 2.0 ([`LICENSE`](LICENSE)).
- COCO metadata subset ([`data/coco_val2017_ccby24.json`](data/coco_val2017_ccby24.json)): CC BY 4.0 (COCO Consortium; filtered subset).
- Proprietary scope: The licenses in this repository cover the published repository files only. They grant no rights in Kenosis, Kenosis Runtime, or Core Epoch's private benchmark binaries, which remain proprietary to Core Epoch LLC. The six quantized `.onnx` files in that private benchmark bundle are derived from upstream Apache-2.0 and MIT models (listed in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)) and are not distributed by this repository.
- Third-party models, runtimes, and datasets: see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
