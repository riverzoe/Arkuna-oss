# Arkuna Benchmarks (`Muse-Glimmer-1.5-30B` on Radeon AI PRO R9700)

Measured on **AMD Radeon AI PRO R9700 (`gfx1201`, 32 GB GDDR6, Linux, ROCm)**.
- **`TP=1`**: Single headless GPU (`device=1`, stock `300W`)
- **`TP=2`**: Asymmetric Dual R9700 (`GPU 0` display-attached capped at `210W` + `GPU 1` headless stock `300W` on an `850W` PSU), with `HSA_FORCE_FINE_GRAIN_PCIE=1 GPU_MAX_HW_QUEUES=2 HIP_FORCE_DEV_KERNARG=1 HSA_NO_SCRATCH_RECLAIM=1`

---

## 1. Summary

| Configuration | Quantization / KV | `B=1` Decode | Speculative (`DFlash-2` / Hybrid) | Mini-Thought Fork (`K=8`) | Prefill (`B=256` / `B=128`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`TP=2` (`2× R9700`, 210W + 300W)** | `3-bit WPERM + FWHT128` middle 40 layers + `ROCmFP4` edges (`15.45 GiB`) + Native FP8 Global KV + Sharded DFlash-2 (GPU 0 `12.28 GiB`, GPU 1 `7.03 GiB` @ 32K) | **73.5 tok/s** (`13.6 ms`) | **117.9 tok/s** 4-domain avg (JSON **148.1**, JA **140.2**, Hybrid **185.5–347.9**) | **377.4 tok/s** (`3.42×`) | **2,522 tok/s** / **1,745–1,982 tok/s** |
| **`TP=1` (`1× R9700`, 300W)** | Interleaved `WPERM` + Native FP8 Global KV + 2-bit screened DFlash-2 | **39.1 tok/s** (`613 GB/s`) | **96.9–98.1 tok/s** (`D=7`, Hybrid **117.7**) | **233.9 tok/s** (`3.36×`) | **1,840 tok/s** |

---

## 2. Long-Context 4K–256K Prefill & 128K Decode (`TP=1` vs `TP=2`)

Measured end-to-end via `arkuna_serve --arch muse_glimmer --max-seq-len 263168` on a non-repeating 262,144-token technical corpus (`T=0.0`).

![Muse-Glimmer-1.5-30B TP=1 vs TP=2 4K-256K Benchmark](arkuna_muse_glimmer_tp2_256k.png)

| Category | Workload | `1× R9700` (300W) | `2× R9700 TP=2` (210W + 300W) | `TP=2 / TP=1` |
| :--- | :--- | :---: | :---: | :---: |
| **VRAM** | Resident at `max_seq_len = 263,168` (`FP16` Global KV) | `23.97 GiB` | GPU 0 `15.64 GiB` + GPU 1 `9.64 GiB` | — |
| **Prefill** | `pp4096` (4K) | `1,364.6 tok/s` (`3.00 s`) | **`1,908.0 tok/s` (`2.15 s`)** | `1.40×` |
| **Prefill** | `pp16384` (16K) | `1,385.7 tok/s` (`11.82 s`) | **`1,923.0 tok/s` (`8.52 s`)** | `1.39×` |
| **Prefill** | `pp65536` (64K) | `1,166.9 tok/s` (`56.16 s`) | **`1,563.2 tok/s` (`41.92 s`)** | `1.34×` |
| **Prefill** | `pp131072` (128K) | `957.0 tok/s` (`2m 17.0s`) | **`1,239.9 tok/s` (`1m 45.7s`)** | `1.30×` |
| **Prefill** | `pp262144` (256K) | `705.3 tok/s` (`6m 11.7s`) | **`878.3 tok/s` (`4m 58.5s`)** | `1.25×` |
| **Decode @ 128K** | `B=1` Baseline (`D=0`, Split-K Flash-Decoding) | `26.95 tok/s` | **`42.92 tok/s`** (`23.3 ms/tok`) | `1.59×` |
| **Decode @ 128K** | Code Edit (`Suffix + DFlash-2`, `D=11`) | `70.41 tok/s` | **`113.31 tok/s`** (`avg_acc=7.94`) | `1.61×` |
| **Decode @ 128K** | Code Gen (`Python DFlash-2`, `D=11`) | `36.18 tok/s` | **`58.53 tok/s`** (`avg_acc=3.10`) | `1.62×` |
| **Decode @ 128K** | Japanese Analysis (`D=11`) | `40.83 tok/s` | **`47.70 tok/s`** | `1.17×` |

---

## 3. Native FP8 Global KV & 3-Bit WPERM + FWHT128 A/B (`TP=2`, `max_seq=32K`)

### Native FP8 E4M3FN Global KV (`muse_glimmer_15_30b_rocmfp4`)

| Setting | Full-Attn KV / GPU 0 VRAM | `4.2K` Long-KV Drift (`mean / med KLD`, `Top-1 / Top-5`) | `Prefill B=128` | 4-Domain `DFlash-2` | `20K` Slot `save / restore` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `FP16` Global KV | `251.9 MiB/GPU` / `13.38 GiB` | `0.0000` (baseline) | `1,788.1 tok/s` | `90.70 tok/s` | `7.46 / 8.36 ms` |
| **Native `FP8` Global KV (default)** | **`151.1 MiB/GPU` (`-40.0%`)** / **`13.29 GiB`** | **`0.00606 / 0.00041`** (`97.66% / 100.00%`) | **`1,981.6 tok/s`** (`+10.8%`) | **`93.96 tok/s`** (`+3.6%`) | **`5.10 / 5.69 ms`** (`-31.6% / -31.9%`) |

### Middle-40-Layer `3-Bit WPERM + FWHT128` (`muse_glimmer_15_30b_q2_3bit`)

| Recipe | `.r9700bin` / `TP=2` VRAM (`GPU0 \| GPU1`) | `4.25 bpw` Ref `mean / med KLD` (`Top-1 / Top-5`) | `4.2K` Long-KV `mean / med KLD` (`Top-1 / Top-5`) | 4-Domain `B=1` | 4-Domain `DFlash-2` (`JSON` / `JA`) | `ms/step` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ROCmFP4` (`4.25 bpw`) | `17.47 GiB` / `13.29 \| 8.04 GiB` | `0.0000` (ref) | `0.0000` (ref) | `64.89 tok/s` | `94.83 tok/s` (`98.3 / 80.2`) | `21.60 ms` |
| **`q2_3bit` (default)** | **`15.45 GiB` (`-2.01 GiB`)** / **`12.28 \| 7.03 GiB`** | **`0.0447 / 0.0050`** (`94.53% / 99.22%`) | **`0.0686 / 0.0058`** (`96.09% / 100.00%`) | **`73.46 tok/s`** (`+13.2%`) | **`117.93 tok/s`** (`+24.4%`, `148.1 / 140.2`) | **`20.51 ms`** (`-5.0%`) |

---

## 4. Shared-Prefix Mini-Thought Fork (`K=4 / K=8`, `T=0.8`, `max_new=128`)

Parallel lockstep decoding over a zero-copy shared prefix KV + lazily allocated branch-delta KV arena (`FORK_GEN_FROM_SLOT` / `COMMIT_FORK` and OpenAI `/v1/chat/completions` `n > 1`):

| Configuration | `K` | Serial `DFlash-2 × K` | **`FORK_GEN_FROM_SLOT 0 K`** | Speedup | Active VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`TP=2` (`2× R9700`)** | `4` | `129.8 tok/s` (`3.94 s`) | **`216.2 tok/s`** (`2.39 s`, `18.5 ms/step`) | **`1.65×`** | GPU 0 `13.46 GiB` / GPU 1 `7.07 GiB` |
| **`TP=2` (`2× R9700`)** | `8` | `109.4 tok/s` (`9.36 s`) | **`377.4 tok/s`** (`2.59 s`, `20.1 ms/step`) | **`3.42×`** | Same |
| **`TP=1` (`1× R9700`)** | `4` | `85.0 tok/s` (`6.03 s`) | **`126.6 tok/s`** (`4.07 s`, `31.6 ms/step`) | **`1.48×`** | GPU 1 `18.87 GiB` |
| **`TP=1` (`1× R9700`)** | `8` | `69.1 tok/s` (`14.14 s`) | **`233.9 tok/s`** (`4.41 s`, `34.2 ms/step`) | **`3.36×`** | Same |
