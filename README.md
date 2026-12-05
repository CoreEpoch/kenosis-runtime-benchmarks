# Kenosis Runtime CPU Benchmarks

Core Epoch builds Kenosis, a Rust quantizer, and Kenosis Runtime, a private Rust CPU runtime. This repository runs head-to-head CPU benchmarks on GitHub-hosted Linux machines comparing Kenosis Runtime against ONNX Runtime, OpenVINO, faster-whisper, whisper.cpp, and audio.cpp. Every benchmark script, public test manifest, hash-pinned dependency lockfile, result JSON, and SVG chart lives here.

Kenosis produces smaller standard `.onnx` model files. On supported models such as Depth-Anything-V2-Small and BGE-small-en-v1.5, the same `.onnx` file runs on CPU in both ONNX Runtime and OpenVINO. Kenosis Runtime runs Kenosis `.onnx` files faster on VNNI CPUs than ONNX Runtime, faster-whisper, whisper.cpp, and audio.cpp, with lower memory and faster startup than ONNX Runtime, OpenVINO, faster-whisper, and audio.cpp; on Whisper-small, whisper.cpp loads faster and uses less memory, and on Intel Xeon processors with AMX, OpenVINO can lead on BGE-small-en-v1.5. Benchmark tables and charts will be added here after the initial workflow runs complete.

## Protocol and Verification

- **Process isolation:** Each runtime runs in a fresh child process with one warmup pass and three timed runs.
- **Alternating rounds:** Full runs execute three alternating rounds (round two reverses engine order) and report the median across rounds.
- **Hardware disclosure:** Every result JSON logs the CPU model, logical CPU count, `/proc/cpuinfo` flags, runtime versions, and model file SHA-256 hashes recorded for that run.
- **Dependency pinning:** Every direct and transitive Python package is pinned to an exact version and SHA-256 wheel hash in [`requirements.txt`](requirements.txt) and installed with `pip install --require-hashes --only-binary=:all:`.
- **Verification:** Verify committed results with `sha256sum -c results/SHA256SUMS.txt`. On public runs, GitHub Artifact Attestations record provenance in Sigstore's transparency log, verifiable with `gh attestation verify results/<file> --owner CoreEpoch`.

## Limits

- Benchmarks run on Linux x64 only (no ARM binary yet).
- Kenosis Runtime source code and compiled binaries remain private in `CoreEpoch/kenosis`.
- Compared runtimes are pinned to exact versions in [`models.json`](models.json) and [`requirements.txt`](requirements.txt) (`onnxruntime 1.27.0`, `openvino 2026.2.0`, `openvino-genai 2026.2.0.0`, `faster-whisper 1.2.1`, `ctranslate2 4.8.1`, `whisper.cpp b5907`, `audio.cpp 04a5877`).

## Licenses

- Benchmark scripts, configurations, original test sentences, result JSONs, SVG charts, and checksums: Apache License 2.0 ([`LICENSE`](LICENSE)).
- COCO metadata subset ([`data/coco_val2017_ccby24.json`](data/coco_val2017_ccby24.json)): CC BY 4.0 (COCO Consortium; filtered subset).
- Proprietary scope: The licenses in this repository cover the published repository files only. They grant no rights in Kenosis, Kenosis Runtime, or the private benchmark asset bundle, which remain proprietary to Core Epoch LLC.
- Third-party models, runtimes, and datasets: see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
