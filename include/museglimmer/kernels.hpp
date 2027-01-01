#pragma once

#include "museglimmer/config.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdint>

namespace museglimmer {

constexpr int32_t kMaxBatch = 512;

// Dynamic per-token symmetric INT8 activation buffer (exact Meta QAT recipe).
// Layout in VRAM:
//   qs[batch, K]        : int8_t   (contiguous K per token)
//   scale[batch]        : float    (fp16-rounded scale = max(amax/127, 2^-24))
//   qsum[batch, K/256]  : int32_t  (sum of qs in each 256-elem group for fractional_q4 offset term)
struct ActI8 {
    int8_t *  qs    = nullptr;
    float *   scale = nullptr;
    int32_t * qsum  = nullptr;
};

// Repacked fractional_q4 16x256 tile for coalesced GEMV AND zero-transpose 16x16x16 WMMA!
// Each tile covers 16 output rows x 256 input columns (1 exact fq4 group per row).
// Within each 32-col sub-block (8 per 256-col group), byte j in [0..15] packs:
//   low nibble  = col s*32 + j       (first 16 cols -> exact WMMA K=16 slice)
//   high nibble = col s*32 + 16 + j  (next  16 cols -> exact WMMA K=16 slice)
struct alignas(16) WTileFq4 {
    __half  d[16];          // fp16 scale per row (32 B)
    __half  off[16];        // fp16 fractional zero point per row (32 B)
    uint8_t qlh[8][16][16]; // [sub_32][row_16][byte_16] (2048 B)
};
static_assert(sizeof(WTileFq4) == 2112, "WTileFq4 must be 2112 bytes");

struct StepParams {
    int32_t  tokens[kMaxBatch];
    int32_t  pos_start;
    int32_t  batch;
    uint32_t ar_seq_base;
    uint64_t ar_timeout_ticks;
    uint64_t * ar_wait_ticks; // Optional mapped verify timing array indexed by seq_off.
};

struct ArgmaxResult {
    int32_t idx;
    float   val;
};

constexpr int32_t kTopKCandidates = 1024;
struct TopKResult {
    int32_t count;
    int32_t raw_count; // true survivor count before bisection/clamping
    float   max_val;
    int32_t indices[kTopKCandidates];
    float   values[kTopKCandidates];
};

// --- Embedding & Coherent Dual-GPU Broadcast / AllReduce ---
// Per-GPU VRAM scratch for the multi-block AllReduce / broadcast kernels (batch <= 4).
// Zero-initialised once; every kernel leaves it zeroed again before it exits.
struct ArSync {
    uint32_t arrive;      // blocks that published their payload
    uint32_t go;          // 0 = waiting, 1 = peer payload visible, 2 = aborted
    uint32_t depart;      // blocks that finished the invocation
    float    part[16][8]; // per-row wave partials of the post-norm sum of squares
    uint32_t row_arrive[16];
};

void launch_embed_lookup_fq4(const uint8_t * embd_packed, const __half * embd_scale, const __half * embd_off,
                             const int32_t * d_tokens, const StepParams * d_params,
                             int32_t hidden_size, int32_t batch, float * out, hipStream_t stream);

void launch_rmsnorm_unit(const float * x, float * y_f32, int32_t dim, float eps, int32_t batch, hipStream_t stream);

// `sync` is the scratch of the device the kernel runs on (the receiver for *_recv).
void launch_bcast_send_f16(const float * src_f32, __half * mapped_f16, uint32_t * flag,
                           const StepParams * d_params, uint32_t seq_off, int32_t n_elems,
                           ArSync * sync, hipStream_t stream);

void launch_bcast_recv_f16(float * dst_f32, const __half * mapped_f16, const uint32_t * flag,
                           uint32_t * ar_error,
                           const StepParams * d_params, uint32_t seq_off, int32_t n_elems,
                           ArSync * sync, hipStream_t stream);

// Post-norm(eps=1e-8) + residual add fused AFTER AllReduce!
void launch_ar_sum_f16(float * ar_sum, const __half * local_f16,
                       __half * self_mapped_f16, const __half * peer_mapped_f16,
                       uint32_t * flag_self, const uint32_t * flag_peer,
                       uint32_t * ar_error,
                       const StepParams * d_params, uint32_t seq_off, int32_t n_elems,
                       ArSync * sync, hipStream_t stream);

void launch_ar_post_rmsnorm_add_f16(float * x_res, float * ar_sum, const __half * local_f16,
                                    __half * self_mapped_f16, const __half * peer_mapped_f16,
                                    uint32_t * flag_self, const uint32_t * flag_peer,
                                    uint32_t * ar_error, const float * post_w,
                                    const StepParams * d_params, uint32_t seq_off,
                                    int32_t dim, float eps, int32_t batch,
                                    ArSync * sync, hipStream_t stream);

void launch_post_rmsnorm_add(float * x_res, const float * branch_out, const float * post_w,
                             int32_t dim, float eps, int32_t batch, hipStream_t stream);

// --- Norms & Activations + Dynamic INT8 Quantization ---
void launch_rmsnorm_act_i8(const float * x, const float * w, float * y_f32, ActI8 y_i8,
                           int32_t dim, float eps, int32_t batch, hipStream_t stream);

void launch_quantize_act_i8(const float * x, ActI8 y_i8, int32_t dim, int32_t batch, hipStream_t stream);

void launch_swiglu_act_i8(const float * gate, const float * up, ActI8 out_i8,
                          int32_t ffn_local, int32_t batch, hipStream_t stream);

// --- Fractional Q4 GEMV (B <= 4) & RDNA3/RDNA4 Native INT8 WMMA GEMM (B > 4) ---
void launch_fq4_gemm_f16(const WTileFq4 * tiles, ActI8 x, __half * y_f16,
                         int32_t rows, int32_t cols, int32_t batch, hipStream_t stream);

void launch_fq4_gemm_f32(const WTileFq4 * tiles, ActI8 x, float * y_f32,
                         int32_t rows, int32_t cols, int32_t batch, hipStream_t stream);

// Independent B=4 projections with the same quantized input. Rows are
// multiples of 16. The optional last pair is used for K/V. With K/V,
// main.second and main.out_second may be null for DFlash Q/K/V.
struct ProjectionPair {
    const WTileFq4 * first;
    const WTileFq4 * second;
    float * out_first;
    float * out_second;
    int32_t rows;
};

void launch_verify_projections(ActI8 x, int32_t cols, ProjectionPair main,
                               ProjectionPair kv, hipStream_t stream);

// --- Muse Glimmer Attention (QK-Norm + rotate_half RoPE on local only + SWA-2048 + Gated SDPA) ---
// Prepares Q (in-place -> q_out) and writes K, V to ring buffer (local SWA) or linear cache (global).
void launch_glimmer_attn_prep(const float * q_in, const float * k_in, const float * v_in,
                              const float * q_norm_w, const float * k_norm_w,
                              float * q_out,
                              __half * k_cache_f16, __half * v_cache_f16,
                              uint8_t * k_cache_q4, __half * k_scale_q4, __half * k_off_q4,
                              uint8_t * v_cache_q4, __half * v_scale_q4, __half * v_off_q4,
                              int32_t n_head_local, int32_t n_kv, int32_t kv_cap,
                              int32_t is_global, KvCacheMode kv_mode, float eps,
                              const StepParams * d_params, int32_t batch, hipStream_t stream);

void launch_glimmer_attn_decode_gated(const float * q, const float * gate,
                                      const __half * k_cache_f16, const __half * v_cache_f16,
                                      const uint8_t * k_cache_q4, const __half * k_scale_q4, const __half * k_off_q4,
                                      const uint8_t * v_cache_q4, const __half * v_scale_q4, const __half * v_off_q4,
                                      float * split_o, float * split_ml, float * out,
                                      int32_t n_head_local, int32_t q_head_off, int32_t n_kv, int32_t qpkv_global, int32_t kv_cap,
                                      int32_t is_global, KvCacheMode kv_mode,
                                      int32_t n_splits, const StepParams * d_params, int32_t batch, hipStream_t stream);

void launch_glimmer_attn_prefill_gated(const float * q, const float * gate,
                                       const __half * k_cache_f16, const __half * v_cache_f16,
                                       const uint8_t * k_cache_q4, const __half * k_scale_q4, const __half * k_off_q4,
                                       const uint8_t * v_cache_q4, const __half * v_scale_q4, const __half * v_off_q4,
                                       float * out,
                                       int32_t n_head_local, int32_t q_head_off, int32_t n_kv, int32_t qpkv_global, int32_t kv_cap,
                                       int32_t is_global, KvCacheMode kv_mode,
                                       const StepParams * d_params, int32_t batch, hipStream_t stream);

// --- Output Scale + Tanh Softcap + Sampling ---
void launch_logit_scale_softcap(float * logits, int32_t n_elems, float logit_scale, float softcap, hipStream_t stream);
void launch_argmax_f32(const float * logits, ArgmaxResult * out, int32_t n_elems, int32_t id_offset, hipStream_t stream);
void launch_topk_filter_f32(const float * logits, TopKResult * out, int32_t n_elems, int32_t id_offset,
                            float top_val_hint, float inv_temp, int32_t top_k, hipStream_t stream);

} // namespace museglimmer
