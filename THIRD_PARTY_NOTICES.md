# Third-Party Notices and Dataset Licenses

The benchmark scripts, configurations, original test sentences (`data/bert_sentences_64.json`), generated SVG charts (`results/chart_*.svg`), result JSON files (`results/result_*.json`), and checksums (`results/SHA256SUMS.txt`) authored by Core Epoch LLC are licensed under the Apache License, Version 2.0 (see `LICENSE`).

The licenses in this repository cover the published repository files only. They grant no rights in Kenosis, Kenosis Runtime, or Core Epoch's benchmark binaries fetched at workflow runtime, which remain proprietary to Core Epoch LLC. The seven Kenosis `.onnx` files in the private benchmark archive are derived from the upstream Apache-2.0 and MIT models listed in Section 2 below and are not distributed by this repository.

`data/coco_val2017_ccby24.json` and the per-image manifest table in Section 1 below redistribute a filtered subset of COCO Consortium annotation metadata under CC BY 4.0, not the root Apache-2.0 license.

This repository downloads third-party open-weight models, open-source runtimes, and public test datasets at workflow runtime. Each component retains its own license and attribution below.

## 1. Public Test Datasets

### LibriSpeech ASR Corpus (`test-clean`)
- **Source:** `openslr/librispeech_asr` (Hugging Face revision `71cacbfb7e2354c4226d01e70d77d5fca3d04ba1`), split `test.clean`
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0), https://creativecommons.org/licenses/by/4.0/
- **Attribution:** Vassil Panayotov, Guoguo Chen, Daniel Povey, and Sanjeev Khudanpur, "Librispeech: An ASR corpus based on public domain audio books," ICASSP 2015, pp. 5206-5210 (OpenSLR SLR12).
- **Use in benchmarks:** Human speech WAV clips (Whisper-small timing and 25-clip word-error evaluation) and 25 reference English sentences (Kokoro-82M word-error evaluation). Audio files are downloaded at runtime and not redistributed in this repository.

### COCO 2017 Validation Metadata Subset (`data/coco_val2017_ccby24.json`)
- **Attribution and source:** COCO Consortium (`http://cocodataset.org`; Lin et al., ECCV 2014), `annotations/instances_val2017.json`.
- **Metadata license and modifications:** `data/coco_val2017_ccby24.json` is a modified (filtered) 24-image subset of COCO Consortium's `annotations/instances_val2017.json` metadata, redistributed under Creative Commons Attribution 4.0 International (CC BY 4.0: https://creativecommons.org/licenses/by/4.0/).
- **Image terms:** Selected solely by COCO 2017 metadata tags `license_id = 7` ("No known copyright restrictions", Flickr Commons: https://www.flickr.com/commons/usage/) or `license_id = 4` ("Attribution License" / CC BY 2.0: https://creativecommons.org/licenses/by/2.0/), excluding NonCommercial, NoDerivs, and ShareAlike tags. As stated in the COCO Terms of Use (`http://cocodataset.org/#termsofuse`), the COCO Consortium does not own the copyright of the images, use of the images must abide by the Flickr Terms of Use, and users accept full responsibility for use of the dataset. As stated on Flickr Commons (`https://www.flickr.com/commons/usage/`), asserting "no known copyright restrictions" does not guarantee public-domain status and carries no expressed or implied warranty. Images are downloaded at runtime from `images.cocodataset.org` and are not redistributed in this repository.
- **COCO Terms of Use warranty disclaimer:**
  > THIS SOFTWARE AND ANNOTATIONS ARE PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
- **Per-image manifest (`data/coco_val2017_ccby24.json`):**

| File | COCO ID | Image License | License URL | Original Flickr URL |
|---|---:|---|---|---|
| `000000078565.jpg` | 78565 | No known copyright restrictions | http://flickr.com/commons/usage/ | http://farm2.staticflickr.com/1299/4603303064_8d415a5200_z.jpg |
| `000000274219.jpg` | 274219 | No known copyright restrictions | http://flickr.com/commons/usage/ | http://farm9.staticflickr.com/8471/8143525766_b2ccbd2728_z.jpg |
| `000000427077.jpg` | 427077 | No known copyright restrictions | http://flickr.com/commons/usage/ | http://farm3.staticflickr.com/2718/4050450705_9a047be8de_z.jpg |
| `000000560880.jpg` | 560880 | No known copyright restrictions | http://flickr.com/commons/usage/ | http://farm4.staticflickr.com/3544/4603281590_fbf40d4e92_z.jpg |
| `000000567197.jpg` | 567197 | No known copyright restrictions | http://flickr.com/commons/usage/ | http://farm4.staticflickr.com/3044/3110606120_36aa6bdc13_z.jpg |
| `000000000285.jpg` | 285 | Attribution License | http://creativecommons.org/licenses/by/2.0/ | http://farm8.staticflickr.com/7434/9138147604_c6225224b8_z.jpg |
| `000000000785.jpg` | 785 | Attribution License | http://creativecommons.org/licenses/by/2.0/ | http://farm8.staticflickr.com/7015/6795644157_f019453ae7_z.jpg |
| `000000000872.jpg` | 872 | Attribution License | http://creativecommons.org/licenses/by/2.0/ | http://farm9.staticflickr.com/8447/7805810128_605424213d_z.jpg |
| `000000000885.jpg` | 885 | Attribution License | http://creativecommons.org/licenses/by/2.0/ | http://farm4.staticflickr.com/3715/9639200419_ee41490b2a_z.jpg |
| `000000001000.jpg` | 1000 | Attribution License | http://creativecommons.org/licenses/by/2.0/ | http://farm5.staticflickr.com/4115/4906536419_6113bd7de4_z.jpg |
| `000000001268.jpg` | 1268 | Attribution License | http://creativecommons.org/licenses/by/2.0/ | http://farm6.staticflickr.com/5454/9413846304_881d5e5c3b_z.jpg |
| `000000001993.jpg` | 1993 | Attribution License | http://creativecommons.org/licenses/by/2.0/ | http://farm4.staticflickr.com/3413/3223600591_25cb6f12c6_z.jpg |
| `000000002473.jpg` | 2473 | Attribution License | http://creativecommons.org/licenses/by/2.0/ | http://farm5.staticflickr.com/4027/4377710907_7b97c2464d_z.jpg |
| `000000005001.jpg` | 5001 | Attribution License | http://creativecommons.org/licenses/by/2.0/ | http://farm6.staticflickr.com/5298/5457068434_0929d78491_z.jpg |
| `000000006012.jpg` | 6012 | Attribution License | http://creativecommons.org/licenses/by/2.0/ | http://farm5.staticflickr.com/4030/4281955635_f02ce45926_z.jpg |
| `000000006818.jpg` | 6818 | Attribution License | http://creativecommons.org/licenses/by/2.0/ | http://farm3.staticflickr.com/2318/2068039201_b967c69504_z.jpg |
| `000000007281.jpg` | 7281 | Attribution License | http://creativecommons.org/licenses/by/2.0/ | http://farm5.staticflickr.com/4112/5022207571_74aab92fd5_z.jpg |
| `000000007574.jpg` | 7574 | Attribution License | http://creativecommons.org/licenses/by/2.0/ | http://farm8.staticflickr.com/7054/6924897347_7266fd119c_z.jpg |
| `000000007991.jpg` | 7991 | Attribution License | http://creativecommons.org/licenses/by/2.0/ | http://farm6.staticflickr.com/5283/5355551637_6638017f91_z.jpg |
| `000000008021.jpg` | 8021 | Attribution License | http://creativecommons.org/licenses/by/2.0/ | http://farm7.staticflickr.com/6117/6240308255_77782d0723_z.jpg |
| `000000008762.jpg` | 8762 | Attribution License | http://creativecommons.org/licenses/by/2.0/ | http://farm5.staticflickr.com/4006/4466652187_5ba02f2ba9_z.jpg |
| `000000009483.jpg` | 9483 | Attribution License | http://creativecommons.org/licenses/by/2.0/ | http://farm4.staticflickr.com/3179/2986591710_d76622fdf0_z.jpg |
| `000000011149.jpg` | 11149 | Attribution License | http://creativecommons.org/licenses/by/2.0/ | http://farm4.staticflickr.com/3625/3323418866_ea5017538d_z.jpg |
| `000000012062.jpg` | 12062 | Attribution License | http://creativecommons.org/licenses/by/2.0/ | http://farm4.staticflickr.com/3775/9086068242_2064357878_z.jpg |

### Text Embedding Sentences (`data/bert_sentences_64.json`) and Kokoro Timing Line
- **Author:** Core Epoch LLC (original English prose written for this benchmark suite)
- **License:** Apache-2.0

## 2. Upstream Models

| Model | Upstream Repository | Pinned Revision | License |
|---|---|---|---|
| Kokoro-82M (weights, voice `bm_george`, tokenizer) | `hexgrad/Kokoro-82M` / `onnx-community/Kokoro-82M-v1.0-ONNX` | `1939ad2a8e416c0acfeecc08a694d14ef25f2231` | Apache-2.0 |
| Kokoro-82M GGUF (`kokoro-82m-q8_0.gguf`) | `audio-cpp/audio.cpp-gguf` (`Kokoro-82M-GGUF`) | `680397a54fcb7164b8bbcbb6c124b15f225f0806` | Apache-2.0 (per model table) |
| Whisper-small (ONNX) | `openai/whisper-small` / `onnx-community/whisper-small` | `36050c46d777d46dc4b5f43f6d90574fc38f8732` | MIT (`openai/whisper`, Copyright 2022 OpenAI); Apache-2.0 listed on `openai/whisper-small` HF card |
| Whisper-small (OpenVINO INT8) | `OpenVINO/whisper-small-int8-ov` | `5b831719e093f86e1970be663e524fe001489f9b` | Apache-2.0 |
| Whisper-small (CTranslate2) | `Systran/faster-whisper-small` | `536b0662742c02347bc0e980a01041f333bce120` | MIT |
| Whisper-small (GGML Q8_0) | `ggerganov/whisper.cpp` | `5359861c739e955e79d9a303bcbc70fb988958b1` | MIT |
| Whisper-base.en (Kokoro WER scorer) | `Systran/faster-whisper-base.en` (conversion of `openai/whisper-base.en`) | `3d3d5dee26484f91867d81cb899cfcf72b96be6c` | MIT (`Systran/faster-whisper-base.en`, `openai/whisper`); Apache-2.0 listed on `openai/whisper-base.en` HF card |
| Depth-Anything-V2-Small | `depth-anything/Depth-Anything-V2-Small-hf` / `onnx-community/depth-anything-v2-small` | `4472b7362082ad9968fee890ca0f1e5aca36b93d` | Apache-2.0 |
| BGE-small-en-v1.5 (FP32) | `BAAI/bge-small-en-v1.5` | `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` | MIT |
| BGE-small-en-v1.5 (Qdrant optimized) | `Qdrant/bge-small-en-v1.5-onnx-Q` | `aa8f8b060edb00e03bfdd08813a2949946c8ba55` | MIT |
| BGE-small-en-v1.5 (Xenova quantized/INT8) | `Xenova/bge-small-en-v1.5` | `ea104dacec62c0de699686887e3f920caeb4f3e3` | MIT (conversion of `BAAI/bge-small-en-v1.5`) |

## 3. Compared Runtimes and Benchmark Tools

Every direct and transitive Python package installed by `.github/workflows/benchmark.yml` is pinned to an exact version and SHA-256 wheel hash in `requirements.txt` and installed with `pip install --require-hashes --only-binary=:all:`. Ubuntu 24.04 system packages (`espeak-ng`, `ninja-build`) install from the runner's Ubuntu apt repository.

| Component | Source / Package | Version / Commit | License |
|---|---|---|---|
| ONNX Runtime | `onnxruntime` (Microsoft) | `1.32.0` (pinned) | MIT |
| OpenVINO, OpenVINO GenAI & OpenVINO Tokenizers | `openvino`, `openvino-genai`, `openvino-tokenizers` (Intel) | `2026.5.1` / `2026.5.1.0` (pinned) | Apache-2.0 |
| faster-whisper & CTranslate2 | `faster-whisper`, `ctranslate2` | `1.2.1` / `4.9.2` (pinned) | MIT |
| whisper.cpp | `https://github.com/ggml-org/whisper.cpp` | `96ec4d9823e9d0211944172da35f9f29134af990` (`v1.9.6`, pinned) | MIT |
| audio.cpp | `https://github.com/0xShug0/audio.cpp` | `423d43fc58b0ba993bbf23348b1bf2176c6f9c26` (`v0.9.8`, pinned) | Apache-2.0 (Copyright 2026 ShugoAI LLC) |
| misaki (eSpeak-to-IPA rules adapted in `scripts/races/kokoro_race.py`) | `https://github.com/hexgrad/misaki` (`misaki/espeak.py`) | Adapted by Core Epoch LLC for standalone subprocess use | Apache-2.0 (hexgrad) |
| whisper-normalizer | `whisper-normalizer` | `1.0.1` (pinned) | MIT |
| espeak-ng | Ubuntu `espeak-ng` system CLI (invoked strictly as a separate subprocess for IPA text conversion, never linked) | Ubuntu 24.04 package (version logged per run in Kokoro result JSONs) | GPL-3.0-or-later |

## 4. Trademarks

ONNX is a registered trademark of LF Projects, LLC. Other product names, runtime names, hardware names, and trademarks mentioned in this repository are the property of their respective owners.
