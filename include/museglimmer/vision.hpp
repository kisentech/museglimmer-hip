#pragma once

#include "museglimmer/pinned_copy.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdint>
#include <string>
#include <vector>

namespace museglimmer {

struct VisionConfig {
    static constexpr int32_t kHiddenSize   = 1536;
    static constexpr int32_t kFfnSize      = 8960;
    static constexpr int32_t kNumHeads     = 16;
    static constexpr int32_t kHeadDim      = 96;   // 1536 / 16
    static constexpr int32_t kNumLayers    = 50;
    static constexpr int32_t kPatchSize    = 14;
    static constexpr int32_t kPatchTemp    = 2;
    static constexpr int32_t kMergeSize    = 2;
    static constexpr int32_t kPosGridSide  = 32;   // 1024 = 32 x 32
    static constexpr int32_t kWindowSize   = 32;   // 32 x 32 patches per window
    static constexpr int32_t kSparseFactor = 4;    // every 4th + last layer global
    static constexpr int32_t kOutDim       = 6144; // 1536 * 2 * 2
    static constexpr int32_t kAdapterDim   = 4096;
    static constexpr int32_t kLlmDim       = 6656;
    static constexpr float   kLnEps        = 1e-5f;
    static constexpr float   kRopeTheta    = 10000.0f;

    static constexpr int32_t kImageStartTokenId = 200080;
    static constexpr int32_t kImageEndTokenId   = 200081;
    static constexpr int32_t kPatchTokenId      = 200092;

    static constexpr bool is_global_layer(int l) {
        return (l == kNumLayers - 1) || ((l + 1) % kSparseFactor == 0);
    }
};

struct VisionQ4Linear {
    uint8_t * packed  = nullptr; // [rows, cols/2] (Q4_1: even low nibble, odd high nibble)
    __half *  scale   = nullptr; // [rows, cols/32]
    __half *  min_val = nullptr; // [rows, cols/32]
    int32_t   rows    = 0;
    int32_t   cols    = 0;
};

struct VisionQ8Linear {
    int8_t * weight = nullptr; // [rows, cols] (Q8_0 symmetric)
    __half * scale  = nullptr; // [rows, cols/32]
    int32_t  rows   = 0;
    int32_t  cols   = 0;
};

struct VisionLayerWeights {
    float * norm1_w = nullptr;
    float * norm1_b = nullptr;
    float * norm2_w = nullptr;
    float * norm2_b = nullptr;

    VisionQ4Linear q, k, proj, fc1;
    VisionQ8Linear v, fc2;

    float * q_b    = nullptr;
    float * k_b    = nullptr;
    float * v_b    = nullptr;
    float * proj_b = nullptr;
    float * fc1_b  = nullptr;
    float * fc2_b  = nullptr;
};

class VisionEncoder {
public:
    VisionEncoder() = default;
    ~VisionEncoder();

    bool load(const std::string & model_dir, int dev_id, int32_t max_image_tokens, std::string & err);
    void free_all();
    void set_stager(PinnedStager * stager) { ext_stager_ = stager; }
    bool is_loaded() const { return loaded_; }
    int32_t max_image_tokens() const { return max_image_tokens_; }

    // Decodes JPEG or PNG bytes into tightly packed RGB uint8 buffer [h, w, 3].
    static bool decode_image_bytes(const std::vector<uint8_t> & bytes,
                                   std::vector<uint8_t> & rgb, int & w, int & h, std::string & err);

    // Encodes RGB uint8 image [h, w, 3] -> out_embd [out_n_tokens * 6656] F32 on host.
    bool encode_image_rgb(const uint8_t * rgb, int w, int h,
                          std::vector<float> & out_embd, int32_t & out_n_tokens, std::string & err);

private:
    void ensure_scratch(int32_t n_tok, int32_t n_out);

    int     dev_id_           = 1;
    int32_t max_image_tokens_ = 1024;
    bool    loaded_           = false;
    hipStream_t stream_       = nullptr;
    PinnedStager * ext_stager_ = nullptr;
    PinnedStager   own_stager_;

    // Host copy of patch_embedder (tiny: 3.6 MB + 6.3 MB) for fast patchify + bilinear pos resize
    std::vector<float> h_patch_w_;   // [1536, 588] (temporal slabs summed!)
    std::vector<float> h_pos_table_; // [32*32, 1536]

    // GPU weights
    float * ln_pre_w_  = nullptr;
    float * ln_pre_b_  = nullptr;
    float * ln_post_w_ = nullptr;
    float * ln_post_b_ = nullptr;
    __half * mm_fc1_w_ = nullptr; // [4096, 6144]
    __half * mm_fc2_w_ = nullptr; // [4096, 4096]
    __half * mm_proj_w_ = nullptr; // [6656, 4096]

    std::vector<VisionLayerWeights> layers_;
    std::vector<void *> allocations_;

    // Reusable scratch on GPU (sized lazily up to peak n_tok / n_out)
    int32_t cap_tok_ = 0;
    int32_t cap_out_ = 0;
    __half * w_tmp_f16_   = nullptr; // [8960, 1536] or [6656, 4096] (~55 MiB max)
    float *  x_buf_       = nullptr; // [cap_tok, 1536]
    float *  x_alt_       = nullptr; // [cap_tok, 1536]
    float *  norm_buf_    = nullptr; // [cap_tok, 1536]
    __half * norm_f16_    = nullptr; // [cap_tok, 6144] (largest linear K is 6144 for adapter fc1)
    float *  q_buf_       = nullptr; // [cap_tok, 1536]
    float *  k_buf_       = nullptr; // [cap_tok, 1536]
    float *  v_buf_       = nullptr; // [cap_tok, 1536]
    float *  attn_buf_    = nullptr; // [cap_tok, 1536]
    float *  ffn_buf_     = nullptr; // [cap_tok, 8960]
    float *  shuf_buf_    = nullptr; // [cap_out, 6144]
    float *  ad1_buf_     = nullptr; // [cap_out, 4096]
    float *  ad2_buf_     = nullptr; // [cap_out, 4096]
    float *  out_buf_     = nullptr; // [cap_out, 6656]
    int32_t * d_perm_     = nullptr; // [cap_tok]
    int32_t * d_pos_w_    = nullptr; // [cap_tok]
    int32_t * d_pos_h_    = nullptr; // [cap_tok]
    int32_t * d_win_off_  = nullptr; // [cap_tok] (window start per token)
    int32_t * d_win_end_  = nullptr; // [cap_tok] (window end per token)
};

// Kernel launchers (src/kernels/vision_ops.hip)
void launch_dequant_q4_1_to_f16(const uint8_t * packed, const __half * scale, const __half * min_val,
                                __half * out_f16, int32_t rows, int32_t cols, hipStream_t stream);
void launch_dequant_q8_0_to_f16(const int8_t * weight, const __half * scale,
                                __half * out_f16, int32_t rows, int32_t cols, hipStream_t stream);
void launch_f32_to_f16(const float * in, __half * out, int64_t n, hipStream_t stream);
void launch_vit_gemm_f16_wmma(const __half * a_f16, const __half * b_f16, const float * bias,
                              float * c_f32, int32_t M, int32_t N, int32_t K, hipStream_t stream);
void launch_vit_layernorm(const float * x, const float * w, const float * b,
                          float * y, int32_t M, int32_t dim, float eps, hipStream_t stream);
void launch_vit_rope_2d_hf(float * q, float * k, const int32_t * pos_w, const int32_t * pos_h,
                           int32_t M, int32_t n_heads, int32_t head_dim, float theta, hipStream_t stream);
void launch_vit_attention(const float * q, const float * k, const float * v,
                          const int32_t * win_off, const int32_t * win_end,
                          float * out, int32_t M, int32_t n_heads, int32_t head_dim,
                          bool is_global, hipStream_t stream);
void launch_vit_gelu_erf(float * x, int64_t n, hipStream_t stream);
void launch_vit_add_inplace(float * dst, const float * src, int64_t n, hipStream_t stream);
void launch_vit_gather_rows(const float * src, const int32_t * perm, float * dst,
                            int32_t M, int32_t dim, hipStream_t stream);
void launch_vit_pixel_shuffle(const float * src, const int32_t * ds_perm, float * dst,
                              int32_t n_out, int32_t dim, int32_t ds, hipStream_t stream);

} // namespace museglimmer
