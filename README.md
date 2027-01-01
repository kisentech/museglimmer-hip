# museglimmer-hip

[日本語版 README はこちら (README.ja.md)](README.ja.md)

A standalone C++20/HIP inference engine and OpenAI-compatible HTTP/SSE server for **`Muse-Glimmer-1.5-30B-INT4`** (with **DFlash-2** speculative decoding and **ViT-G/14** vision), running directly from the `safetensors` checkpoint without `llama.cpp`, Python, or vLLM.

Designed for asymmetric dual-GPU consumer AMD hardware: **RX 7800 XT (`ROCm0`, `gfx1101`, 16 GB, PCIe Gen3 x4) + RX 9060 XT (`ROCm1`, `gfx1200`, 16 GB, PCIe Gen4 x16)** on **ROCm 10**.

## Highlights

- **Direct `safetensors` loading (no GGUF conversion)**:
  - Loads native `Muse-Glimmer-1.5-30B-INT4` (52 layers: 39 local SWA-2048 + 13 global, hidden 6656, FFN 19968, 32 Q / 2 KV heads, vocab 202048) directly.
  - Supports **DFlash-2** speculative decoding (`Muse-Glimmer-1.5-30B-INT4-assistant`, 5 layers, block size 16) and **ViT-G/14** vision encoder (50 layers on GPU 1).
- **Bandwidth-Intensity-Aware Asymmetric Tensor Parallelism (BIA-TP)**:
  - Splits compute/weights proportional to memory bandwidth (`FFN 12544:7424`, `Q 20:12`, `vocab 126976:75072`, `DFlash-2 KV 5:3`) with replicated K/V heads to avoid KV synchronization across cards.
  - Uses host-staged coherent AllReduce across the asymmetric PCIe links (no P2P required). For B ≤ 4 the exchange runs from 16–32 workgroups instead of one, cutting a decode/verify AllReduce from ~86 µs to ~43 µs on the Gen3 x4 card with bit-identical outputs. `MUSE_AR_MULTI=0` restores the single-block kernels.
- **FQ4 global KV cache (up to 1M context) & GQA-shared HIP kernels**:
  - Global KV cache supports `fq4` (group size 32, 4.06 KiB/tok global; local SWA-2048 rings stay FP16) or `f16` (13.0 KiB/tok global).
  - **Prefill (GQA-shared WMMA)**: 4 Q heads per CTA share one `[16, 128]` LDS K/V tile with vectorized `uint32` Q4 / `uint4` FP16 loads (~2.6× faster global attention at 42k).
  - **Decode (GQA-shared WMMA FlashDecoding)**: At B=4, FQ4 groups up to eight Q heads sharing one KV head per CTA and keeps Q in registers. HIP Graphs retain depth-dependent Split-KV buckets (`SPLIT_BUCKETS`, default `16,64,256`). Set `MUSE_ATTN_COMPACT=0` to restore the original layout of up to 16 heads.
  - **DFlash-2**: At B=4, grouped projections combine draft Q/K/V, FFN gate/up, and inject K/V. Set `MUSE_DF_GROUPED=0` to use separate launches.
- **OpenAI-compatible HTTP/SSE server & engineering safeguards**:
  - Endpoints: `/health`, `/v1/models`, `/v1/chat/completions` (streaming SSE, tool calls, multimodal images, thinking/reasoning effort, `stream_options.include_usage`).
  - **No pageable memory in request-path async copies**: `save_state`, `restore_state`, image embedding splice, and `VisionEncoder::encode_image_rgb` stage through per-device pinned ring buffers (`PinnedStager`), and `main()` sets `PR_SET_THP_DISABLE`. Request-path HIP failures throw into `handle_chat`'s `try/catch` instead of terminating the process.
  - **Bounded AllReduce / broadcast spins**: inter-GPU spins use `wall_clock64()` (10 s bound) with short-circuiting on `ar_error`, exiting with code 3 for `supervise.sh` rather than hanging the bus.
  - **Auth & validation**: headers are read and `Authorization` is checked before reading the body; off-loopback binding fails closed when `api.key` is missing; caller text is neutralized so it cannot forge special tokens.
  - **Prefix cache & snapshots**: configurable host RAM prefix cache (default **16 GiB / 32 slots**, `CACHE_RAM_MB` / `CACHE_SLOTS`) with superseded-ancestor-first LRU eviction, tracking both token IDs and 128-bit image hashes.

## Benchmarks (`CTX=1048576`, `kv=fq4`, DFlash-2 B=4 graph)

Hardware: RX 7800 XT (PCIe Gen3 x4) + RX 9060 XT (PCIe Gen4 x16), ROCm 10.2.0. Cold prefill and short decode were measured across 3 fresh loads × 2 rounds (`n = 6`, `MUSE_FUSE_AR=1`, `VISION=1`); depth, needle, quality, and VRAM rows come from `bench/compare_glimmer.py` and `bench/depth_tg.py`.

| Metric | `museglimmer-hip` (DFlash-2, `fq4`, 1M ctx) | `llama.cpp` INT4-Q4_K (no draft) |
|---|---:|---:|
| Cold prefill (4,717 tokens, `n = 6`) | **662.6 tok/s** (range 661.4–664.6, `s² = 1.18`) | 560.6 tok/s |
| Depth prefill (21.5k / 43.4k / 122–130k tokens) | **600 / 541–554 / 388–399 tok/s** | — |
| Short decode, `temp=0` (prose / coding / fiction, `n = 6`) | **53.2 / 73.4 / 44.1 tok/s** (avg **56.9**, 23.23 vsteps/s) | 30.8 / 30.8 / 30.8 tok/s (avg 30.8) |
| Short decode, `temp=1.0` (prose / coding / fiction, `n = 6`) | **49.1 / 70.1 / 41.1 tok/s** (avg **53.4**, 22.95 vsteps/s) | — |
| Depth decode step time (5.4k / 43.2k / 130k tokens) | **51.6 / 55.3 / 64.9–65.2 ms/step** (**48.9–49.7 tok/s** at 122–130k) | — |
| Needle retrieval (8k & 43k 5/50/95%, 130k 50%) | **PASS** | — |
| Quality / coding / vision checks (`temp=0`) | **3/3** quality, **3/3** code, **PASS** vision (792 ms) | 3/3 quality, 3/3 code |
| Tokenizer oracle (`bench/tokenizer_check.py`) | **0 / 13,889** line mismatches (189,879 tokens) | — |
| Peak VRAM with vision (RX 7800 XT / RX 9060 XT) | **14,550 / 13,430 MiB** (1,818 / 2,874 MiB free) | 8,878 / 8,680 MiB |

With DFlash-2 and ViT-G/14 vision enabled, full model load takes ~7.7–7.9 s.

2027-01-01: the multi-block AllReduce/broadcast exchange (see [PERF-20261230.md](bench/PERF-20261230.md)) raises decode by ~12.5% at bit-identical outputs (fresh load, temp 0: avg 66.5 → 74.8 tok/s, 27.3 → 30.7 vsteps/s); the table above is the pre-change baseline.

### Variance breakdown (3 fresh loads × 2 rounds, `n = 6`)

Unbiased sample variance (`s²`, `ddof = 1`), population variance (`σ²`, `ddof = 0`), standard deviation (`s`), and coefficient of variation (CV) across 256-token generations per task (distinct seeds for `temp=1.0`; unique prompt tags for cold prefill):

| Metric | Mean | `s²` (`ddof=1`) | `σ²` (`ddof=0`) | `s` (CV) | Min – Max |
|---|---:|---:|---:|---:|---:|
| Cold prefill (`4,717 tok`, tok/s) | 662.56 | 1.1787 | 0.9822 | 1.09 (0.16%) | 661.43 – 664.61 |
| Cold prefill latency (ms) | 7119.39 | 135.6070 | 113.0058 | 11.65 (0.16%) | 7097.40 – 7131.56 |
| `temp=0` round avg `tg` (tok/s) | 56.92 | 0.1145 | 0.0954 | 0.34 (0.59%) | 56.57 – 57.25 |
| `temp=0` round avg `vsteps/s` | 23.234 | 0.0003 | 0.0002 | 0.016 (0.07%) | 23.220 – 23.264 |
| `temp=0` prose / coding / fiction `tg` (tok/s) | 53.25 / 73.38 / 44.13 | 6.97 / 8.61 / 0.51 | — | 2.64 / 2.93 / 0.72 | — |
| `temp=0` prose / coding / fiction `step_ms` | 43.01 / 43.13 / 42.98 | 0.0016 / 0.0013 / 0.0004 | — | 0.04 / 0.04 / 0.02 | — |
| `temp=1.0` round avg `tg` (tok/s) | 53.45 | 3.4754 | 2.8962 | 1.86 (3.49%) | 50.56 – 55.68 |
| `temp=1.0` round avg `vsteps/s` | 22.954 | 0.0004 | 0.0003 | 0.020 (0.09%) | 22.931 – 22.979 |
| `temp=1.0` prose / coding / fiction `tg` (tok/s) | 49.11 / 70.14 / 41.08 | 7.37 / 31.38 / 1.45 | — | 2.71 / 5.60 / 1.20 | — |
| `temp=1.0` prose / coding / fiction accept (%) | 37.9 / 69.3 / 26.1 | 15.80 / 70.60 / 2.87 | — | 3.98 / 8.40 / 1.69 | — |

Engine execution timing is stable (`prefill` CV `0.16%`, `verify_steps/s` CV `0.05–0.18%`). At `temp=1.0`, `tg` variance is dominated by DFlash-2 draft acceptance variance. At `temp=0`, Round 1 (partial prefill) and Round 2 (`restore_state` from the `n_prompt - 1` snapshot) each produced identical draft counts across all 3 loads (`s² = 0.0001–0.0040`, CV `0.02–0.09%` within each round), with a deterministic shift between Round 1 and Round 2 (`55.66 vs 50.84` prose, `70.70 vs 76.06` coding, `43.48 vs 44.79` fiction).

## Build

Requires ROCm / HIP (`amdclang++`), CMake >= 3.24, `libjpeg`, and `libpng`. Set `ROCM_PATH` if ROCm is not in `/opt/rocm` or `$HOME/rocm-10/install`, and adjust `CMAKE_HIP_ARCHITECTURES` for your GPUs if needed (default: `gfx1101;gfx1200`).

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j $(nproc)
```

## Run / Stop

Use `./start.sh` and `./stop.sh` (`start.sh` launches `supervise.sh` inside `systemd-run --user --scope -p MemorySwapMax=0` to keep pinned coherent buffers out of zram, and restarts on non-zero exit):

```bash
export MODEL_DIR=/path/to/Muse-Glimmer-1.5-30B-INT4
export DFLASH_DIR=/path/to/Muse-Glimmer-1.5-30B-INT4-assistant  # empty disables
./start.sh
./stop.sh
```

For personal paths, you can create a local gitignored `start.local.sh` wrapper that exports `MODEL_DIR`, `DFLASH_DIR`, and `API_KEY_FILE` and runs `exec ./start.sh "$@"`.

### `start.sh` Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `MODEL_DIR` | `./Muse-Glimmer-1.5-30B-INT4` | Safetensors model directory |
| `DFLASH_DIR` | `./Muse-Glimmer-1.5-30B-INT4-assistant` | DFlash-2 assistant directory (empty disables) |
| `CTX` | `1048576` | Max context length |
| `KV` | `fq4` | Global KV cache mode (`fq4` or `f16`) |
| `VISION` | `1` | Enable ViT-G/14 vision encoder on GPU 1 |
| `MAX_IMG_TOK` | `1024` | Max image tokens per image |
| `HOST` / `PORT` | `0.0.0.0` / `8080` | Bind address and port |
| `API_KEY_FILE` | `./api.key` | Bearer token file (required off-loopback unless `ALLOW_NO_AUTH=1`) |
| `ALLOW_NO_AUTH` | `0` | Set `1` to allow non-loopback binding without an API key file |
| `CACHE_RAM_MB` | `16384` | Host RAM prefix-cache cap in MiB (`0` disables) |
| `CACHE_SLOTS` | `32` | Max prefix-cache snapshot slots |
| `SPLIT_BUCKETS` | `16,64,256` | Split-KV decode buckets (`<32k`, `<128k`, `>=128k`) |
| `LOG_CACHE_MISS` | `0` | Set `1` to log prompt snippets on prefix-cache misses |

## Benchmarks & Self-Tests

- `./build/museglimmer-hip --probe` — VRAM/PCIe bandwidth, `wall_clock64` rate, AllReduce latency.
- `MODEL_DIR=/path/to/model DFLASH_DIR=/path/to/assistant bench/restore_selftest.sh` — `--selftest-restore` stress under host memory churn + kernel fault check.
- `bench/switch_thrash.py` — alternating conversation switch stress test.
- `MODEL_DIR=/path/to/model bench/tokenizer_check.py` — `o200k_base` pre-tokenizer + BPE oracle check (`--tokenize-stdin`).
- `bench/compare_glimmer.py` — 4.7k prefill, real-task decode (`verify_steps`), quality, coding, 4 Hz VRAM.
- `bench/ar_bench.sh` — per-op timing of the decode-path AllReduce/broadcast kernels, the raw PCIe link and the B=4 weight streams with the engine's shapes (`BUILD_DIR` selects the build tree; run it twice to compare an env switch such as `MUSE_AR_MULTI=0`).
- [Long-context cache and Verify measurements (Japanese)](bench/PERF-20261230.md) — `bench/long_cache.py`, `bench/verify_ab.py`, and `bench/verify_kernels.sh`.
- `bench/depth_tg.py` — prefill, decode (`verify_steps`), and needle retrieval across 8k–128k depths.
- `bench/sampling_check.py` — factual accuracy sweep across temperatures 0.2–2.0.

## License

[MIT](LICENSE)
