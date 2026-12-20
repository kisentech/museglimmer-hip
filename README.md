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
  - Uses host-staged coherent AllReduce across the asymmetric PCIe links (no P2P required).
- **FQ4 global KV cache (up to 1M context)**:
  - Global KV cache supports `fq4` (group size 32, 4.06 KiB/tok global; local SWA-2048 rings stay FP16) or `f16` (13.0 KiB/tok global).
  - Configurable Split-KV decode buckets (`SPLIT_BUCKETS`, default `16,64,256`) and HIP Graph support.
- **OpenAI-compatible HTTP/SSE server & engineering safeguards**:
  - Endpoints: `/health`, `/v1/models`, `/v1/chat/completions` (streaming SSE, tool calls, multimodal images, thinking/reasoning effort).
  - **No pageable memory in request-path async copies**: `save_state`, `restore_state`, image embedding splice, and `VisionEncoder::encode_image_rgb` stage through per-device pinned ring buffers (`PinnedStager`), and `main()` sets `PR_SET_THP_DISABLE`.
  - **Bounded AllReduce / broadcast spins**: inter-GPU spins use `wall_clock64()` (10 s bound) with short-circuiting on `ar_error`, exiting with code 3 for `supervise.sh` rather than hanging the bus.
  - **Auth & validation**: headers are read and `Authorization` is checked before reading the body; off-loopback binding fails closed when `api.key` is missing; caller text is neutralized so it cannot forge special tokens.
  - **Prefix cache & snapshots**: host RAM prefix cache is capped at 4 GiB (LRU evicted before allocating new snapshots) and tracks both token IDs and 128-bit image hashes.

## Benchmarks (`CTX=1048576`, `kv=fq4`, DFlash-2 B=4 graph)

Hardware: RX 7800 XT (PCIe Gen3 x4) + RX 9060 XT (PCIe Gen4 x16). Measured with `bench/compare_glimmer.py`.

| Metric | `museglimmer-hip` (DFlash-2, `fq4`, 1M ctx) | `llama.cpp` INT4-Q4_K (no draft) |
|---|---:|---:|
| Cold prefill (~4.7k tokens) | **596.1 tok/s** | 560.6 tok/s |
| Short decode, `temp=0` (prose / coding / fiction) | **56.9 / 74.5 / 45.3 tok/s** (avg **58.9**) | 30.8 / 30.8 / 30.8 tok/s (avg 30.8) |
| Draft acceptance, `temp=0` (prose / coding / fiction) | 48.1% / 73.3% / 31.2% | — |
| Short decode, `temp=1.0` (prose / coding / fiction) | **51.5 / 71.0 / 42.1 tok/s** (avg **54.9**) | — |
| Quality / coding checks (`temp=0`) | **3/3** quality, **3/3** code | 3/3 quality, 3/3 code |
| Peak VRAM (short bench, RX 7800 XT / RX 9060 XT) | **14,462 / 11,532 MiB** (1,906 / 4,772 MiB free) | 8,878 / 8,680 MiB |

With DFlash-2 and ViT-G/14 vision enabled, full model load takes ~7.85 s.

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
| `SPLIT_BUCKETS` | `16,64,256` | Split-KV decode buckets (`<32k`, `<128k`, `>=128k`) |
| `LOG_CACHE_MISS` | `0` | Set `1` to log prompt snippets on prefix-cache misses |

## Benchmarks & Self-Tests

- `./build/museglimmer-hip --probe` — VRAM/PCIe bandwidth, `wall_clock64` rate, AllReduce latency.
- `MODEL_DIR=/path/to/model DFLASH_DIR=/path/to/assistant bench/restore_selftest.sh` — `--selftest-restore` stress under host memory churn + kernel fault check.
- `bench/switch_thrash.py` — alternating conversation switch stress test.
- `MODEL_DIR=/path/to/model bench/tokenizer_check.py` — `o200k_base` pre-tokenizer + BPE oracle check (`--tokenize-stdin`).
- `bench/compare_glimmer.py` — 4.7k prefill, real-task decode (`verify_steps`), quality, coding, 4 Hz VRAM.
- `bench/depth_tg.py` — prefill, decode (`verify_steps`), and needle retrieval across 8k–128k depths.
- `bench/sampling_check.py` — factual accuracy sweep across temperatures 0.2–2.0.

## License

[MIT](LICENSE)
