# Arkuna (`2026-12-snapshot` / `v0.1.0-preview`)

**AMD Radeon AI PRO R9700 (`gfx1201` / RDNA 4, 32 GB, Linux) 専用・`Muse-Glimmer-1.5-30B` ベアメタル HIP / C++20 推論エンジン。**

[English README is available here (README.md)](README.md)

---

## 位置づけ（PoC スナップショットについて）

本リポジトリは、**2026年12月末時点の実装を切り出した概念実証（PoC）スナップショット**です。  
**このリポジトリに対する継続的なメンテナンス・機能追加・サポート（Issue / Pull Request を含む）は予定していません。**

### この実装の主眼

本プロジェクトの主眼は、汎用的な推論フレームワークを作ることではなく、**エージェントハーネスと推論エンジンの境界をどう切るか**という設計の検証にあります。

一般的なローカル LLM 構成では、エージェントと推論サーバーの間を OpenAI 互換 HTTP API（テキストベース）で疎結合につなぎますが、マルチターンや分岐（`/tree`）、コンテキスト圧縮を伴うコーディングエージェントでは「毎ターンの再トークナイズ」「KV キャッシュの意図しない失効」「思考・ツール呼び出し制御の遅延」がボトルネックになりがちです。

Arkuna は `pi_extension/arkuna-direct.ts` のような **ハーネス直結パスを前提として推論エンジン側（`arkuna_serve`）まで一体で設計** し、両者の境界を次の 3 要素で直接つなぐ構成を実証しています：

1. **Unix ドメインソケット（UDS）による低遅延 IPC** — HTTP / JSON シリアライズを挟まず直接通信
2. **Token-In / Token-Out（TITO）** — ハーネス側で増分トークナイズしたトークン ID 列をそのまま受け渡し、プロンプト境界のトークンずれによる KV 失効を防止
3. **明示的な KV 状態スロット管理** — `SAVE_SLOT` / `GEN_FROM_SLOT` / `SET_SLOT_TAG` によるシステムプロンプト・会話分岐・コンパクション時のゼロ再プレフィル再開、および推論ループ内での思考予算・ツール構文制御

*（単体動作確認や外部クライアント連携用に OpenAI 互換 HTTP ラッパー `pi_extension/openai-server.ts` も同梱していますが、設計の中心は上記の直結パスにあります。）*

---

## 概要と対象範囲

Arkuna は外部推論フレームワークを使わず、**AMD Radeon AI PRO R9700 (`gfx1201`, 32 GB)** のハードウェア特性に合わせて HIP / C++20 で直接実装した推論エンジンです。

- **対応モデル**: `meta-models/Muse-Glimmer-1.5-30B`（＋ `meta-models/Muse-Glimmer-1.5-30B-assistant` DFlash-2 ドラフター）
- **対応ハードウェア**: AMD Radeon AI PRO R9700 (`gfx1201`, 32 GB, Linux + ROCm) 単体 (`TP=1`) または 2 基 (`TP=2`, PCIe Atomic 不使用 P2P)
- **量子化・KV 構成**: `ROCmFP4` (`WPERM`) ＋ 中間 40 層 `3-bit WPERM + FWHT128` (`15.45 GiB`)、`gfx1201` ネイティブ `FP8 E4M3FN` Global KV キャッシュ、2-bit スクリーニング付き DFlash-2 投機デコード
- **サービング**: OpenAI 互換 HTTP サーバー (`/v1/chat/completions`, `/v1/responses`, `/v1/models`, `/health`) ＋ Unix ソケット Token-ID デーモン (`arkuna_serve`) ＋ `pi` コーディングエージェント拡張 (`pi_extension/`)
- **対象外**: `gfx1201` 以外の GPU、16 GB VRAM カード、Windows、画像入力（テキスト専用。画像ブロックはプレースホルダへ安全置換）、モデル重み自体の同梱、および Issue・PR・個別サポート（コード公開専用）

---

## 実測パフォーマンス（`Radeon AI PRO R9700`）

| 構成 | 量子化 / KV | `B=1` Decode | Speculative (`DFlash-2` / Hybrid) | Mini-Thought Fork (`K=8`) | Prefill (`B=256`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`TP=2` (`2× R9700`, 210W + 300W / 850W PSU)** | `3-bit WPERM + FWHT128` (`15.45 GiB`) + Native FP8 Global KV + Sharded DFlash-2（GPU 0 `12.28 GiB`, GPU 1 `7.03 GiB` @ 32K） | **73.5 tok/s** | **117.9 tok/s**（4 ドメイン平均、JSON **148.1**、日本語 **140.2**、Hybrid **185.5–347.9**） | **377.4 tok/s** (`3.42×`) | **2,522 tok/s**（`128K`: `1,240`、`256K`: `878`） |
| **`TP=1` (`1× R9700`, 300W)** | Interleaved `WPERM` + Native FP8 Global KV + DFlash-2 | **39.1 tok/s** | **96.9–98.1 tok/s**（Hybrid **117.7**） | **233.9 tok/s** (`3.36×`) | **1,840 tok/s** |

詳細な数値と 4K–256K 長文脈計測は [docs/BENCHMARKS.md](docs/BENCHMARKS.md) を参照してください。

---

## クイックスタート

### 1. 前提環境

- Linux + ROCm（`--offload-arch=gfx1201` 対応 `hipcc`）、CMake `>= 3.22`、C++20 コンパイラ
- Node.js `>= 22.19`（`pi_extension/openai-server.ts` および `pi` 連携用）
- Python `>= 3.10` ＋ `numpy`・`safetensors`（オフライン `.r9700bin` 変換用。PyTorch 不要）
- [ROCmFPX](https://github.com/charlie12345/ROCmFPX) の CPU ライブラリ（`libggml-base.so`、`ROCmFP4` オフライン量子化用）

### 2. ビルド

```bash
export ROCM_PATH=/opt/rocm          # カスタム ROCm パスの場合は書き換え
make build
./build/check_env                   # gfx1201 GPU・電力上限・DPM 状態を確認
```

### 3. モデル変換（`safetensors` -> `.r9700bin`）

Hugging Face から `meta-models/Muse-Glimmer-1.5-30B`（および任意で DFlash-2 用の `meta-models/Muse-Glimmer-1.5-30B-assistant`）を `$ARKUNA_MODEL_DIR`（例: `./models`）へ配置し、`ROCmFPX`（`libggml-base.so`）をビルドした上で変換します。

```bash
pip install -r requirements.txt

python3 tools/convert/muse_glimmer_to_r9700bin.py \
  --model-dir ./models/Muse-Glimmer-1.5-30B \
  --output ./models/muse_glimmer_15_30b_q2_3bit.r9700bin \
  --preset q2_3bit \
  --rocmfpx-lib /path/to/ROCmFPX/build-cpu/bin/libggml-base.so
```

*（中間層 3-bit 化を使わず 4.25-bit `ROCmFP4` にする場合は `--preset rocmfp4`、出力ファイル名を `muse_glimmer_15_30b_rocmfp4.r9700bin` に指定してください。）*

### 4. Node トークナイザ依存パッケージのインストール

```bash
cd pi_extension && npm install && cd ..
```

### 5. OpenAI 互換 HTTP サーバーの起動（`pi` 不要・単体動作）

```bash
export ARKUNA_MODEL_DIR=./models

# Dual R9700 (TP=2, 既定)
./run_arkuna_web.sh --tp 2 --devices 0,1 --max-seq-len 131072

# Single R9700 (TP=1)
./run_arkuna_web.sh --device 0 --max-seq-len 32768
```

動作確認:

```bash
curl -s http://127.0.0.1:8096/health | jq .
curl -s http://127.0.0.1:8096/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Muse-Glimmer-1.5-30B","messages":[{"role":"user","content":"こんにちは"}],"max_tokens":128}'
```

### 6. `pi` コーディングエージェント直結（Unix ソケット + Token-ID）

標準の `@earendil-works/pi-coding-agent`（`pi` CLI）を別途インストールした環境で動作します（`pi` 本体への独自パッチは不要です）。

まず常駐デーモンを起動します:

```bash
# Dual R9700 (TP=2)
TP=2 DEVICES=0,1 MAX_SEQ_LEN=131072 ARKUNA_MODEL_DIR=./models ./run_arkuna_muse_glimmer.sh

# Single R9700 (TP=1)
TP=1 DEVICE=0 MAX_SEQ_LEN=32768 ARKUNA_MODEL_DIR=./models ./run_arkuna_muse_glimmer.sh
```

別ターミナルから `pi_extension/arkuna-direct.ts` を拡張として読み込んで起動します:

```bash
ARKUNA_MODEL_DIR=./models \
pi -e ./pi_extension/arkuna-direct.ts \
  --provider arkuna-direct \
  --model Muse-Glimmer-1.5-30B-ROCmFP4
```

---

## 消費電力・電源容量に関する注意（Dual R9700 / 850W PSU）

`arkuna_serve` は起動時に Linux `amdgpu` `sysfs` から現在の電力上限と DPM 状態を読み取り表示します（`[Arkuna] GPU ... power_cap=...W dpm=...`）。850W 電源で R9700 を 2 基搭載する環境では、画面出力側の `GPU 0` を `210W` 上限、計算側の `GPU 1` を標準 `300W` に抑えることで過電流保護（OCP）トリップを回避しつつ `TP=2` 性能を維持できます。Arkuna 自体は `sudo` を要求せず、`sysfs` への書き込みも行いません。

---

## ライセンス・謝辞

- エンジン本体ソースコード: [MIT License](LICENSE)
- サードパーティ表記および元モデルリンク: [NOTICE](NOTICE)
