# Arkuna (`2026-12-snapshot` / `v0.1.0-preview`)

**Bare-metal HIP / C++20 inference engine for `Muse-Glimmer-1.5-30B` on AMD Radeon AI PRO R9700 (`gfx1201` / RDNA 4, 32 GB, Linux).**

[日本語版 README はこちら (README.ja.md)](README.ja.md)

---

## Status & Design Focus (PoC Snapshot)

This repository is a **proof-of-concept (PoC) snapshot** extracted from the implementation as of late December 2026.  
**No ongoing maintenance, feature updates, or support (including Issues and Pull Requests) are planned for this repository.**

### Core Focus

Rather than building a general-purpose serving framework, this project explores **where to draw the boundary between an agent harness and an inference engine**.

Conventional local LLM setups decouple the agent and inference server over a text-based OpenAI-compatible HTTP API. For coding agents with multi-turn tool loops, conversation branching (`/tree`), and context compaction, that text boundary often introduces repeated re-tokenization, accidental KV-cache invalidation, and coarse control over reasoning and tool syntax.

Arkuna co-designs the inference engine (`arkuna_serve`) specifically around a **direct harness path** such as `pi_extension/arkuna-direct.ts`, connecting the two sides across three primitives:

1. **Unix Domain Socket (UDS) IPC** — direct local transport without HTTP/JSON serialization overhead
2. **Token-In / Token-Out (TITO)** — passes incrementally tokenized token IDs directly from the harness, eliminating token-boundary drift and unintended KV cache misses
3. **Explicit KV State Slot Management** — `SAVE_SLOT` / `GEN_FROM_SLOT` / `SET_SLOT_TAG` for zero-reprefill resume across system prompts, conversation branches, and compaction, alongside in-loop reasoning-budget and tool-syntax control

*(An OpenAI-compatible HTTP wrapper `pi_extension/openai-server.ts` is also included for standalone testing and external clients, but the direct harness boundary above is the primary design focus.)*

---

## Overview & Scope

Arkuna is a single-architecture, zero-framework inference engine written directly in HIP/C++20 for **AMD Radeon AI PRO R9700 (`gfx1201`, 32 GB)** on Linux.

- **Supported model**: `meta-models/Muse-Glimmer-1.5-30B` (+ `meta-models/Muse-Glimmer-1.5-30B-assistant` DFlash-2 drafter)
- **Supported hardware**: `1×` (`TP=1`) or `2×` (`TP=2`, PCIe P2P without atomics) AMD Radeon AI PRO R9700 (`gfx1201`, 32 GB, Linux + ROCm)
- **Quantization & KV**: `ROCmFP4` (`WPERM`) + middle-40-layer `3-bit WPERM + FWHT128` (`15.45 GiB`), `gfx1201` native `FP8 E4M3FN` global KV cache, and 2-bit screened DFlash-2 speculative decoding
- **Serving**: OpenAI-compatible HTTP server (`/v1/chat/completions`, `/v1/responses`, `/v1/models`, `/health`) + Unix-socket Token-ID daemon (`arkuna_serve`) + `pi` coding-agent extension (`pi_extension/`)
- **Out of scope**: Non-`gfx1201` GPUs, 16 GB cards, Windows, vision/image inputs (text-only; image blocks are safely replaced with a placeholder), pre-packaged model weights, and issue/PR support (code-only public release)

---

## Performance Snapshot (`Radeon AI PRO R9700`)

| Configuration | Quantization / KV | `B=1` Decode | Speculative (`DFlash-2` / Hybrid) | Mini-Thought Fork (`K=8`) | Prefill (`B=256`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`TP=2` (`2× R9700`, 210W + 300W on 850W PSU)** | `3-bit WPERM + FWHT128` (`15.45 GiB`) + Native FP8 Global KV + Sharded DFlash-2 (GPU 0 `12.28 GiB`, GPU 1 `7.03 GiB` @ 32K) | **73.5 tok/s** | **117.9 tok/s** 4-domain avg (JSON **148.1**, JA **140.2**, Hybrid **185.5–347.9**) | **377.4 tok/s** (`3.42×`) | **2,522 tok/s** (`128K`: `1,240`, `256K`: `878`) |
| **`TP=1` (`1× R9700`, 300W)** | Interleaved `WPERM` + Native FP8 Global KV + DFlash-2 | **39.1 tok/s** | **96.9–98.1 tok/s** (Hybrid **117.7**) | **233.9 tok/s** (`3.36×`) | **1,840 tok/s** |

Full tables and 4K–256K long-context measurements are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

---

## Quick Start

### 1. Prerequisites

- Linux with ROCm (`hipcc` supporting `--offload-arch=gfx1201`), CMake `>= 3.22`, C++20 compiler
- Node.js `>= 22.19` (for `pi_extension/openai-server.ts` and `pi` integration)
- Python `>= 3.10` with `numpy` and `safetensors` (for offline `.r9700bin` conversion; no PyTorch required)
- [ROCmFPX](https://github.com/charlie12345/ROCmFPX) CPU library (`libggml-base.so`) for offline `ROCmFP4` weight quantization

### 2. Build

```bash
export ROCM_PATH=/opt/rocm          # or your custom ROCm path
make build
./build/check_env                   # verifies gfx1201 GPU(s), power cap, and DPM level
```

### 3. Convert Weights (`safetensors` -> `.r9700bin`)

Download `meta-models/Muse-Glimmer-1.5-30B` (and optionally `meta-models/Muse-Glimmer-1.5-30B-assistant` for DFlash-2) from Hugging Face into `$ARKUNA_MODEL_DIR` (e.g. `./models`), build `ROCmFPX` (`libggml-base.so`), and run:

```bash
pip install -r requirements.txt

python3 tools/convert/muse_glimmer_to_r9700bin.py \
  --model-dir ./models/Muse-Glimmer-1.5-30B \
  --output ./models/muse_glimmer_15_30b_q2_3bit.r9700bin \
  --preset q2_3bit \
  --rocmfpx-lib /path/to/ROCmFPX/build-cpu/bin/libggml-base.so
```

*(For pure 4.25-bit `ROCmFP4` without 3-bit middle layers, pass `--preset rocmfp4` and output `muse_glimmer_15_30b_rocmfp4.r9700bin`.)*

### 4. Install Node Tokenizer Dependencies

```bash
cd pi_extension && npm install && cd ..
```

### 5. Run OpenAI-Compatible HTTP Server (Standalone, No `pi` Required)

```bash
export ARKUNA_MODEL_DIR=./models

# Dual R9700 (TP=2, default)
./run_arkuna_web.sh --tp 2 --devices 0,1 --max-seq-len 131072

# Single R9700 (TP=1)
./run_arkuna_web.sh --device 0 --max-seq-len 32768
```

Test the endpoint:

```bash
curl -s http://127.0.0.1:8096/health | jq .
curl -s http://127.0.0.1:8096/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Muse-Glimmer-1.5-30B","messages":[{"role":"user","content":"Hello!"}],"max_tokens":128}'
```

### 6. Direct `pi` Coding-Agent Integration (Zero-HTTP UDS + Token-ID)

Requires the upstream `@earendil-works/pi-coding-agent` (`pi` CLI) installed separately (no custom patches to `pi` are required).

First start the resident Unix-socket daemon:

```bash
# Dual R9700 (TP=2)
TP=2 DEVICES=0,1 MAX_SEQ_LEN=131072 ARKUNA_MODEL_DIR=./models ./run_arkuna_muse_glimmer.sh

# Single R9700 (TP=1)
TP=1 DEVICE=0 MAX_SEQ_LEN=32768 ARKUNA_MODEL_DIR=./models ./run_arkuna_muse_glimmer.sh
```

Then launch `pi` with `pi_extension/arkuna-direct.ts`:

```bash
ARKUNA_MODEL_DIR=./models \
pi -e ./pi_extension/arkuna-direct.ts \
  --provider arkuna-direct \
  --model Muse-Glimmer-1.5-30B-ROCmFP4
```

---

## Hardware & Power Note (Dual R9700 on 850W PSU)

`arkuna_serve` prints the current Linux `amdgpu` power cap and DPM level at startup (`[Arkuna] GPU ... power_cap=...W dpm=...`). On an 850W PSU with two R9700 cards, capping the display GPU (`GPU 0`) to `210W` while keeping `GPU 1` at stock `300W` avoids transient OCP trips while retaining full `TP=2` throughput. Arkuna never requires `sudo` and never writes to `sysfs`.

---

## License & Attribution

- Engine source code: [MIT License](LICENSE)
- Third-party notices and upstream model links: [NOTICE](NOTICE)
