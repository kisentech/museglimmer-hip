# museglimmer-hip

[English README](README.md)

**`Muse-Glimmer-1.5-30B-INT4`**（**DFlash-2** 投機的デコーディングおよび **ViT-G/14** Vision 対応）を `llama.cpp` や Python/vLLM に依存せず、`safetensors` チェックポイントから直接推論する単一 C++20/HIP 推論エンジン＋OpenAI 互換 HTTP/SSE サーバです。

対象環境: 非対称デュアル GPU **RX 7800 XT (`ROCm0`, `gfx1101`, 16 GB, PCIe Gen3 x4) + RX 9060 XT (`ROCm1`, `gfx1200`, 16 GB, PCIe Gen4 x16) / ROCm 10**

## 主な特徴

- **`safetensors` 直読み（GGUF 変換不要）**:
  - `Muse-Glimmer-1.5-30B-INT4`（52 層: ローカル SWA-2048 39 層 + グローバル 13 層、hidden 6656、FFN 19968、32 Q / 2 KV ヘッド、語彙 202048）を直接ロード。
  - **DFlash-2** 投機的ドラフタ（`Muse-Glimmer-1.5-30B-INT4-assistant`、5 層、block size 16）と **ViT-G/14** Vision エンコーダ（50 層、GPU 1 配置）をサポート。
- **BIA-TP（帯域比に応じた非対称テンソル並列）**:
  - メモリ帯域比に合わせて計算・重みを分割（`FFN 12544:7424`、`Q 20:12`、`vocab 126976:75072`、`DFlash-2 KV 5:3`）。K/V ヘッドは両カードに複製保持し、カード間の KV 同期を排除。
  - PCIe P2P 不要のホストステージング Coherent AllReduce を使用。B ≤ 4 では 1 ブロックではなく 16〜32 ブロックで同時に送受信し、Gen3 x4 側の Decode/Verify の AllReduce を約 86 µs → 約 43 µs に短縮（出力はビット一致）。`MUSE_AR_MULTI=0` で旧単一ブロックカーネルに戻せます。
- **FQ4 グローバル KV キャッシュ（最大 1M コンテキスト）& GQA 共有 HIP カーネル**:
  - グローバル KV キャッシュは `fq4`（group size 32、4.06 KiB/tok、ローカル SWA-2048 は FP16 維持）または `f16`（13.0 KiB/tok）を選択可能。
  - **Prefill（GQA 共有 WMMA）**: 1 CTA あたり 4 Q ヘッドで `[16, 128]` LDS K/V タイルを共有し、`uint32` Q4 / `uint4` FP16 ベクトルロードを実行（42k 深度でグローバル Attention 約 2.6 倍高速化）。
  - **Decode（GQA 共有 WMMA FlashDecoding）**: FQ4 の B=4 では 1 CTA が同じ KV ヘッドに属する最大 8 Q ヘッドを処理し、Q をレジスタに保持。時間方向の分割は深度別の HIP Graph（`SPLIT_BUCKETS`、既定 `16,64,256`）を使用。`MUSE_ATTN_COMPACT=0` で従来の最大 16 ヘッド方式に戻せる。
  - **DFlash-2**: B=4 で Draft の Q/K/V と FFN Gate/Up、Inject の K/V をそれぞれ統合。`MUSE_DF_GROUPED=0` で個別起動に戻せる。
- **OpenAI 互換 HTTP/SSE サーバ & 信頼性設計**:
  - エンドポイント: `/health`、`/v1/models`、`/v1/chat/completions`（SSE ストリーミング、tool calls、マルチモーダル画像、thinking/reasoning effort、`stream_options.include_usage` 対応）。
  - **リクエスト経路の非同期コピーからページング可能メモリを排除**: `save_state`、`restore_state`、画像埋め込みスプライス、`VisionEncoder::encode_image_rgb` はすべてデバイス別ピン留めリングバッファ（`PinnedStager`）経由で転送し、`main()` で `PR_SET_THP_DISABLE` を設定。リクエスト経路の HIP エラーは `handle_chat` の `try/catch` で安全に捕捉。
  - **上限付き AllReduce / broadcast スピン**: `wall_clock64()` による 10 秒上限と `ar_error` 短絡で、バスハングの代わりに終了コード 3 で抜け、`supervise.sh` により復旧可能。
  - **認証・入力検証**: ボディ読み込み前にヘッダと `Authorization` を検証し、非ループバックバインド時に `api.key` が無ければフェイルクローズ。呼び出し側テキストの特殊トークン偽造を無害化。
  - **プレフィックスキャッシュ**: ホスト RAM 上で既定 **16 GiB / 32 スロット**（`CACHE_RAM_MB` / `CACHE_SLOTS` で調整可能）。同一会話の古い中間スナップショットを優先退避するスマート LRU を採用し、トークン ID 列と 128-bit 画像ハッシュの両方を追跡。

## 実測ベンチマーク（`CTX=1048576`, `kv=fq4`, DFlash-2 B=4 graph）

計測環境: RX 7800 XT (PCIe Gen3 x4) + RX 9060 XT (PCIe Gen4 x16) / ROCm 10.2.0。Cold Prefill および Short Decode は 3 回の fresh load × 2 ラウンド（`n = 6`, `MUSE_FUSE_AR=1`, `VISION=1`）で計測。深度別・Needle・品質・VRAM は `bench/compare_glimmer.py`, `bench/depth_tg.py` の結果。

| 項目 | `museglimmer-hip` (DFlash-2, `fq4`, 1M ctx) | `llama.cpp` INT4-Q4_K (no draft) |
|---|---:|---:|
| Cold Prefill（4,717 トークン, `n = 6`） | **662.6 tok/s**（範囲 661.4–664.6, `s² = 1.18`） | 560.6 tok/s |
| 深度別 Prefill（21.5k / 43.4k / 122–130k トークン） | **600 / 541–554 / 388–399 tok/s** | — |
| Short Decode, `temp=0`（prose / coding / fiction, `n = 6`） | **53.2 / 73.4 / 44.1 tok/s**（平均 **56.9**、23.23 vsteps/s） | 30.8 / 30.8 / 30.8 tok/s（平均 30.8） |
| Short Decode, `temp=1.0`（prose / coding / fiction, `n = 6`） | **49.1 / 70.1 / 41.1 tok/s**（平均 **53.4**、22.95 vsteps/s） | — |
| 深度別 Decode ステップ時間（5.4k / 43.2k / 130k トークン） | **51.6 / 55.3 / 64.9–65.2 ms/step**（122–130k で **48.9–49.7 tok/s**） | — |
| Needle 検索（8k & 43k 5/50/95%、130k 50%） | **PASS** | — |
| 品質 / コーディング / Vision 検証（`temp=0`） | 品質 **3/3**、コード **3/3**、Vision **PASS**（792 ms） | 品質 3/3、コード 3/3 |
| トークナイザ照合（`bench/tokenizer_check.py`） | **0 / 13,889** 行不一致（189,879 トークン完全一致） | — |
| ピーク VRAM（Vision 込, RX 7800 XT / RX 9060 XT） | **14,550 / 13,430 MiB**（空き 1,818 / 2,874 MiB） | 8,878 / 8,680 MiB |

DFlash-2 および ViT-G/14 Vision 有効時のフルロード所要時間は約 7.7–7.9 秒です。

2027-01-01: マルチブロック化した AllReduce / broadcast（[PERF-20261230.md](bench/PERF-20261230.md)）により、出力がビット一致のまま Decode が約 12.5% 高速化しています（fresh load、temp 0: 平均 66.5 → 74.8 tok/s、27.3 → 30.7 vsteps/s）。上の表は変更前の基準値です。

### 分散の内訳（3 回の fresh load × 2 ラウンド、`n = 6`）

各タスク 256 トークン生成時の不偏分散（`s²`, `ddof = 1`）・標本分散（`σ²`, `ddof = 0`）・標準偏差（`s`）・変動係数（CV）（`temp=1.0` は毎回異なるシード、Cold Prefill は毎回ユニークな先頭タグを付与）。

| 指標 | 平均 | `s²` (`ddof=1`) | `σ²` (`ddof=0`) | `s` (CV) | 最小 – 最大 |
|---|---:|---:|---:|---:|---:|
| Cold Prefill（`4,717 tok`, tok/s） | 662.56 | 1.1787 | 0.9822 | 1.09 (0.16%) | 661.43 – 664.61 |
| Cold Prefill 時間（ms） | 7119.39 | 135.6070 | 113.0058 | 11.65 (0.16%) | 7097.40 – 7131.56 |
| `temp=0` ラウンド平均 `tg`（tok/s） | 56.92 | 0.1145 | 0.0954 | 0.34 (0.59%) | 56.57 – 57.25 |
| `temp=0` ラウンド平均 `vsteps/s` | 23.234 | 0.0003 | 0.0002 | 0.016 (0.07%) | 23.220 – 23.264 |
| `temp=0` prose / coding / fiction `tg`（tok/s） | 53.25 / 73.38 / 44.13 | 6.97 / 8.61 / 0.51 | — | 2.64 / 2.93 / 0.72 | — |
| `temp=0` prose / coding / fiction `step_ms` | 43.01 / 43.13 / 42.98 | 0.0016 / 0.0013 / 0.0004 | — | 0.04 / 0.04 / 0.02 | — |
| `temp=1.0` ラウンド平均 `tg`（tok/s） | 53.45 | 3.4754 | 2.8962 | 1.86 (3.49%) | 50.56 – 55.68 |
| `temp=1.0` ラウンド平均 `vsteps/s` | 22.954 | 0.0004 | 0.0003 | 0.020 (0.09%) | 22.931 – 22.979 |
| `temp=1.0` prose / coding / fiction `tg`（tok/s） | 49.11 / 70.14 / 41.08 | 7.37 / 31.38 / 1.45 | — | 2.71 / 5.60 / 1.20 | — |
| `temp=1.0` prose / coding / fiction 採択率（%） | 37.9 / 69.3 / 26.1 | 15.80 / 70.60 / 2.87 | — | 3.98 / 8.40 / 1.69 | — |

エンジン自体の実行時間は安定しています（Prefill の CV は `0.16%`、`verify_steps/s` の CV は `0.05–0.18%`）。`temp=1.0` の `tg` 分散は主に DFlash-2 ドラフト採択率の変動に由来します。`temp=0` では、Round 1（部分 Prefill）同士・Round 2（`n_prompt - 1` スナップショットからの `restore_state`）同士でそれぞれ 3 ロードすべてのドラフト採択数が完全一致し（各ラウンド内 `s² = 0.0001–0.0040`, CV `0.02–0.09%`）、Round 1 と Round 2 の間で決定論的な差が出ています（prose `55.66 vs 50.84`、coding `70.70 vs 76.06`、fiction `43.48 vs 44.79`）。

## ビルド

ROCm / HIP（`amdclang++`）、CMake >= 3.24、`libjpeg`、`libpng` が必要です。ROCm が `/opt/rocm` または `$HOME/rocm-10/install` 以外にある場合は `ROCM_PATH` を、対象 GPU アーキテクチャを変更する場合は `CMAKE_HIP_ARCHITECTURES`（既定: `gfx1101;gfx1200`）を指定してください。

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j $(nproc)
```

## 起動 / 停止

`./start.sh` と `./stop.sh` を使用してください（`start.sh` はピン留めコヒーレントバッファが zram へスワップされないよう、`systemd-run --user --scope -p MemorySwapMax=0` 配下で `supervise.sh` を起動し、非 0 終了時に自動再起動します）。

```bash
export MODEL_DIR=/path/to/Muse-Glimmer-1.5-30B-INT4
export DFLASH_DIR=/path/to/Muse-Glimmer-1.5-30B-INT4-assistant  # 空で無効化
./start.sh
./stop.sh
```

環境固有のパスを固定したい場合は、`.gitignore` 対象の `start.local.sh` を作成し、`MODEL_DIR` / `DFLASH_DIR` / `API_KEY_FILE` を export して `exec ./start.sh "$@"` を呼ぶと便利です。

### `start.sh` 環境変数

| 変数 | 既定値 | 用途 |
|---|---|---|
| `MODEL_DIR` | `./Muse-Glimmer-1.5-30B-INT4` | Safetensors モデルディレクトリ |
| `DFLASH_DIR` | `./Muse-Glimmer-1.5-30B-INT4-assistant` | DFlash-2 アシスタントディレクトリ（空で無効化） |
| `CTX` | `1048576` | 最大コンテキスト長 |
| `KV` | `fq4` | グローバル KV キャッシュ形式（`fq4` または `f16`） |
| `VISION` | `1` | GPU 1 上で ViT-G/14 Vision エンコーダを有効化 |
| `MAX_IMG_TOK` | `1024` | 1 画像あたりの最大画像トークン数 |
| `HOST` / `PORT` | `0.0.0.0` / `8080` | バインドアドレスとポート |
| `API_KEY_FILE` | `./api.key` | Bearer トークンファイル（非ループバック時は必須、`ALLOW_NO_AUTH=1` で回避可） |
| `ALLOW_NO_AUTH` | `0` | `1` で API キー無しでも非ループバックバインドを許可 |
| `CACHE_RAM_MB` | `16384` | ホスト RAM プレフィックスキャッシュ上限 MiB（`0` で無効化） |
| `CACHE_SLOTS` | `32` | プレフィックスキャッシュ最大スロット数 |
| `SPLIT_BUCKETS` | `16,64,256` | Split-KV デコードバケット（`<32k`, `<128k`, `>=128k`） |
| `LOG_CACHE_MISS` | `0` | `1` でプレフィックスキャッシュミス時のスニペットを記録 |

## ベンチマーク・セルフテスト

- `./build/museglimmer-hip --probe` — VRAM/PCIe 帯域、`wall_clock64` レート、AllReduce レイテンシ計測
- `MODEL_DIR=/path/to/model DFLASH_DIR=/path/to/assistant bench/restore_selftest.sh` — メモリ負荷下での `--selftest-restore` ストレステストとカーネルフォールト検査
- `bench/switch_thrash.py` — 会話切替ストレステスト
- `MODEL_DIR=/path/to/model bench/tokenizer_check.py` — `o200k_base` プリトークナイザ＋BPE オラクル照合（`--tokenize-stdin`）
- `bench/compare_glimmer.py` — 4.7k prefill、実タスク decode（`verify_steps`）、品質・コーディング、4 Hz VRAM 計測
- `bench/ar_bench.sh` — Decode 経路の AllReduce / broadcast カーネル、生の PCIe リンク、実形状での B=4 重みストリームの単体計測（`BUILD_DIR` でビルドツリーを指定。`MUSE_AR_MULTI=0` などの環境スイッチを変えて 2 回実行して比較）。
- [長文キャッシュと Verify の実測結果・再現手順](bench/PERF-20261230.md) — `bench/long_cache.py`、`bench/verify_ab.py`、`bench/verify_kernels.sh`
- `bench/depth_tg.py` — 8k〜128k 深度での prefill / decode / needle 検索
- `bench/sampling_check.py` — 温度 0.2〜2.0 での事実回答精度スイープ

## ライセンス

[MIT](LICENSE)
