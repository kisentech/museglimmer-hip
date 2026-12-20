#pragma once

#include "museglimmer/config.hpp"
#include "museglimmer/kernels.hpp"
#include "museglimmer/safetensors.hpp"

#include <hip/hip_runtime.h>
#include <cstdint>
#include <string>
#include <vector>

namespace museglimmer {

struct RuntimeMeta {
    float rms_eps         = 1e-5f;
    float post_norm_eps   = ModelConfig::kPostNormEps;
    float rope_theta_local = ModelConfig::kRopeThetaLocal;
    float qk_scale_fac    = 1.0f;
    float logit_scale     = 1.0f;
    float logit_softcap   = 20.0f;
    bool  norm_plus_one   = true;  // Muse Glimmer HF checkpoints store weight = gamma - 1
    bool  has_output_mul  = false;
};

struct LayerWeights {
    float *    attn_norm      = nullptr; // [hidden] (already +1 folded!)
    float *    attn_post_norm = nullptr; // [hidden] (already +1 folded!)
    float *    attn_q_norm    = nullptr; // [head_dim] (with qk_scale_factor folded!)
    float *    attn_k_norm    = nullptr; // [head_dim] (ones)
    float *    ffn_norm       = nullptr; // [hidden]
    float *    ffn_post_norm  = nullptr; // [hidden]

    WTileFq4 * wq             = nullptr; // [q_local, hidden]
    WTileFq4 * wk             = nullptr; // [kv_dim,  hidden] (replicated)
    WTileFq4 * wv             = nullptr; // [kv_dim,  hidden] (replicated)
    WTileFq4 * wgate          = nullptr; // [q_local, hidden]
    WTileFq4 * wo             = nullptr; // [hidden,  q_local] (column-split across GPUs)

    WTileFq4 * ffn_gate       = nullptr; // [ffn_local, hidden]
    WTileFq4 * ffn_up         = nullptr; // [ffn_local, hidden]
    WTileFq4 * ffn_down       = nullptr; // [hidden, ffn_local]
};

struct DeviceWeights {
    int dev_id = -1;

    // GPU 1 owns embed_tokens (raw packed fq4 for cheap row lookup!)
    uint8_t * embd_packed = nullptr;
    __half *  embd_scale  = nullptr;
    __half *  embd_off    = nullptr;

    float *    output_norm = nullptr;
    WTileFq4 * lm_head     = nullptr; // [vocab_local, hidden]

    std::vector<LayerWeights> layers;
    std::vector<void *>       allocations;

    ~DeviceWeights() { free_all(); }
    void free_all();
};

// CPU repacking helper: converts HF fractional_q4 row-major slice [row_beg..row_beg+out_rows, col_beg..col_beg+in_cols]
// into WTileFq4 tiles. Both row_beg+out_rows <= N, in_cols % 256 == 0, col_beg % 256 == 0.
void repack_fq4_slice(const uint8_t * src_packed, const uint16_t * src_scale_f16, const uint16_t * src_off_f16,
                      int64_t full_k, int64_t row_beg, int64_t out_rows,
                      int64_t col_beg, int64_t in_cols,
                      std::vector<WTileFq4> & out_tiles);

bool load_runtime_meta(const std::string & model_dir, RuntimeMeta & meta, std::string & err);

bool load_model_to_gpus(const SafetensorsModel & st, const TpSplitPlan & plan,
                        const RuntimeMeta & meta, DeviceWeights dev[2], std::string & err);

} // namespace museglimmer
