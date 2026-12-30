#pragma once

#include "museglimmer/config.hpp"
#include "museglimmer/kernels.hpp"
#include "museglimmer/model.hpp"

#include <hip/hip_runtime.h>
#include <cstdint>
#include <string>
#include <vector>

namespace museglimmer {

// Lightweight BF16/F32 matrix on GPU for DFlash-2 conv projections & selector hidden projection.
struct Bf16Matrix {
    __half * data = nullptr; // stored in FP16 for fast coalesced reads (conv proj / selector proj)
    int32_t  rows = 0;
    int32_t  cols = 0;
};

struct DflashLayerWeights {
    float *    input_ln   = nullptr; // [H]
    float *    post_ln    = nullptr; // [H]
    float *    q_norm     = nullptr; // [HD]
    float *    k_norm     = nullptr; // [HD]

    WTileFq4 * wq         = nullptr; // [q_local, H]
    WTileFq4 * wk         = nullptr; // [kv_local, H]
    WTileFq4 * wv         = nullptr; // [kv_local, H]
    WTileFq4 * wo         = nullptr; // [H, q_local]
    WTileFq4 * ffn_gate   = nullptr; // [F_local, H]
    WTileFq4 * ffn_up     = nullptr; // [F_local, H]
    WTileFq4 * ffn_down   = nullptr; // [H, F_local]

    float *    attn_conv_base = nullptr; // [2, 2, H]
    Bf16Matrix attn_conv_proj;           // [1664, H]
    float *    mlp_conv_base  = nullptr; // [2, 2, H]
    Bf16Matrix mlp_conv_proj;            // [1664, H]
};

struct DflashDeviceWeights {
    int dev_id = -1;
    // fc [H, 5*H] lives on GPU 1 (~110 MiB); its projected [batch, H] output is broadcast to GPU 0.
    WTileFq4 * fc          = nullptr; // GPU 1 only: [H, 5*H] (~110 MiB)
    float *    hidden_norm = nullptr; // [H]
    float *    final_norm  = nullptr; // [H]
    Bf16Matrix sel_hidden_proj;       // GPU 1 only: [256, H] FP16 (3.4 MiB -> 80x faster selector!)
    std::vector<DflashLayerWeights> layers;
    std::vector<void *> allocations;

    ~DflashDeviceWeights() { free_all(); }
    void free_all();
};

// Host-side candidate selector (tiny: ~0.05 ms per draft block, saves 206 MiB VRAM!).
struct DflashSelectorHost {
    int32_t rank  = ModelConfig::kDflashSelRank;  // 256
    int32_t top_k = ModelConfig::kDflashSelTopK;  // 16
    int32_t vocab = ModelConfig::kVocabSize;
    std::vector<float> hidden_proj; // [256, 6656]
    std::vector<uint16_t> prev_cb_bf16; // [vocab, 256]
    std::vector<uint16_t> next_cb_bf16; // [vocab, 256]
};

// Kernel launchers in src/kernels/dflash2_ops.hip
void launch_bf16_gemm_f32(const __half * w_f16, const float * x, float * y,
                          int32_t rows, int32_t cols, int32_t batch, hipStream_t stream);

void launch_dflash2_conv(const float * hidden, const float * dyn_coeff, const float * base_kernel,
                         float * out, int32_t hidden_size, int32_t block_size,
                         int32_t conv_kernel, int32_t conv_group, int32_t side, hipStream_t stream);

void launch_dflash2_attn_prep(const float * q_in, const float * k_in, const float * v_in,
                              const float * q_norm_w, const float * k_norm_w,
                              float * q_out, __half * k_out, __half * v_out,
                              int32_t n_head_local, int32_t n_kv_local, float eps,
                              const StepParams * params, int32_t batch, hipStream_t stream);

// Write context K/V into draft SWA-2048 ring buffer at positions [pos_start .. pos_start + batch)
void launch_dflash2_kv_store_ring(const float * k_in, const float * v_in,
                                  const float * k_norm_w,
                                  __half * k_ring, __half * v_ring,
                                  int32_t n_kv_local, float eps,
                                  const StepParams * params, int32_t batch, hipStream_t stream);

// Non-causal SWA-2048 attention for noise block [block_size=16] attending to:
//   context ring buffer [max(0, pos0 - 2047) .. pos0 - 1]  U  current block [k_blk, v_blk] (16 tokens)
void launch_dflash2_block_attn(const float * q_blk,
                               const __half * k_ring, const __half * v_ring,
                               const __half * k_blk, const __half * v_blk,
                               float * out,
                               int32_t n_head_local, int32_t n_kv_local,
                               const StepParams * params, int32_t block_size, hipStream_t stream);

void launch_rmsnorm_f32(const float * x, const float * w, float * y,
                        int32_t dim, float eps, int32_t batch, hipStream_t stream);

void launch_residual_add_f32(float * x_res, const float * delta, int32_t n_elems, hipStream_t stream);

// Extract top-k (16) candidates & logits per token from [batch, vocab_local]
struct Top16Row {
    int32_t idx[16];
    float   val[16];
};
void launch_top16_rows(const float * logits, Top16Row * out,
                       int32_t vocab_local, int32_t vocab_offset, int32_t batch, hipStream_t stream);

void launch_argmax_rows(const float * logits, ArgmaxResult * out,
                        int32_t vocab_local, int32_t vocab_offset, int32_t batch, hipStream_t stream);

bool load_dflash2_to_gpus(const std::string & assistant_dir, const TpSplitPlan & plan,
                          DflashDeviceWeights dev[2], DflashSelectorHost & sel, std::string & err);

} // namespace museglimmer
