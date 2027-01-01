#pragma once

#include "museglimmer/config.hpp"
#include "museglimmer/proposal.hpp"
#include "museglimmer/dflash2.hpp"
#include "museglimmer/kernels.hpp"
#include "museglimmer/model.hpp"
#include "museglimmer/pinned_copy.hpp"
#include "museglimmer/vision.hpp"

#include <hip/hip_runtime.h>
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace museglimmer {

struct SamplingParams {
    float   temperature = 1.0f;
    float   top_p       = 0.95f;
    int32_t top_k       = 64;
    float   min_p       = 0.0f;
    uint64_t seed       = 0;
};

enum class StopReason : uint8_t {
    Stop        = 0,
    Length      = 1,
    ContextFull = 2,
    Aborted     = 3,
};

struct GenTimings {
    int32_t    prompt_tokens   = 0;
    int32_t    cached_tokens   = 0;
    int32_t    output_tokens   = 0;
    double     prefill_ms      = 0.0;
    double     decode_ms       = 0.0;
    double     ttft_ms         = 0.0;
    int32_t    verify_steps    = 0;
    int32_t    drafted_tokens  = 0;
    int32_t    accepted_tokens = 0;
    StopReason stop_reason     = StopReason::Stop;
};

struct ImageHash {
    uint64_t lo = 0;
    uint64_t hi = 0;
    bool operator==(const ImageHash & o) const { return lo == o.lo && hi == o.hi; }
    bool operator!=(const ImageHash & o) const { return !(*this == o); }
};

struct ImageMark {
    int32_t   token_offset = 0;
    int32_t   n_tokens     = 0;
    ImageHash hash;
};

struct PromptImageSpan {
    int32_t   token_offset = 0;      // starting index inside prompt_ids
    int32_t   n_tokens     = 0;      // must equal number of VisionConfig::kPatchTokenId placeholders
    ImageHash hash;
    std::shared_ptr<const std::vector<float>> embd; // [n_tokens * kHiddenSize] F32 on host
};

// Host-RAM snapshot of target KV caches (+ DFlash-2 ring buffers) at an exact token boundary.
// Intermediate checkpoints can retain both GPU copies to preserve device-specific rounding.
struct EngineStateSnapshot {
    int32_t                cur_pos    = 0;
    KvCacheMode            kv_mode    = KvCacheMode::FP16;
    bool                   per_device = false;
    bool                   has_dflash = false;
    std::vector<int32_t>   tokens;
    std::vector<ImageMark> images;

    // Local SWA-2048 ring buffers: 39 x [min(cur_pos, kLocalKvCap), kKvDim] FP16
    std::vector<uint8_t> local_k;
    std::vector<uint8_t> local_v;

    // Global caches: 13 x [cur_pos, ...]
    std::vector<uint8_t> global_k_f16;
    std::vector<uint8_t> global_v_f16;
    std::vector<uint8_t> global_k_q4;
    std::vector<uint8_t> global_k_qs;
    std::vector<uint8_t> global_k_qo;
    std::vector<uint8_t> global_v_q4;
    std::vector<uint8_t> global_v_qs;
    std::vector<uint8_t> global_v_qo;

    // DFlash-2 SWA-2048 ring buffers (split across GPU 0 / GPU 1): 5 x [min(cur_pos, 2048), df_kv_dim[d]] FP16
    std::vector<uint8_t> df_k[2];
    std::vector<uint8_t> df_v[2];

    size_t ram_bytes() const {
        return tokens.size() * sizeof(int32_t)
             + local_k.size() + local_v.size()
             + global_k_f16.size() + global_v_f16.size()
             + global_k_q4.size() + global_k_qs.size() + global_k_qo.size()
             + global_v_q4.size() + global_v_qs.size() + global_v_qo.size()
             + df_k[0].size() + df_v[0].size()
             + df_k[1].size() + df_v[1].size();
    }
};

struct EngineConfig {
    int32_t     max_ctx          = 131072;
    KvCacheMode kv_mode          = KvCacheMode::FP16;
    bool        use_graphs       = true;
    int32_t     ubatch           = 512;
    std::string dflash_dir;        // optional DFlash-2 assistant directory
    int32_t     dflash_draft     = 3; // optimal draft tokens per block on asymmetric dual-GPU (vlen=4 -> k_fq4_gemv<4>)
    bool        enable_vision    = false;
    int32_t     max_image_tokens = 1024;
};

class Engine {
public:
    Engine() = default;
    ~Engine();

    bool init(const std::string & model_dir, const EngineConfig & cfg, const TpSplitPlan & plan, std::string & err);
    void shutdown();

    void reset_cache();
    const std::vector<int32_t> &   cached_tokens() const { return cached_tokens_; }
    const std::vector<ImageMark> & cached_images() const { return cached_images_; }

    // Safe prefix LCP accounting for both image marks and SWA-2048 ring-buffer safety.
    static size_t safe_prefix_lcp(const std::vector<int32_t> &   cached_toks,
                                  const std::vector<ImageMark> & cached_imgs,
                                  const std::vector<int32_t> &   prompt_toks,
                                  const std::vector<ImageMark> & prompt_imgs);

    // Save/restore target KV caches (+ DFlash-2 ring buffers) to/from Host RAM.
    bool   save_state(EngineStateSnapshot & out, bool per_device = false);
    bool   restore_state(const EngineStateSnapshot & snap);
    size_t estimate_state_bytes(bool per_device = false) const;
    bool   run_restore_selftest(int32_t n_tokens, int32_t iters);

    // Generates completion for prompt_ids, streaming each token ID via callback (return false to stop).
    // If on_prefill_done is provided, it is invoked once prefill completes (before decode starts),
    // allowing callers to snapshot the prompt-end KV state.
    // If should_abort is provided, it is polled between prefill ubatches to stop early on disconnect.
    std::vector<int32_t> generate(const std::vector<int32_t> & prompt_ids,
                                  int32_t max_new_tokens,
                                  const SamplingParams & sp,
                                  const std::vector<int32_t> & stop_ids,
                                  const std::function<bool(int32_t)> & on_token,
                                  GenTimings & timings,
                                  const std::vector<PromptImageSpan> * images = nullptr,
                                  const std::function<void()> & on_prefill_done = nullptr,
                                  const std::function<bool()> & should_abort = nullptr,
                                  const std::function<void()> & on_checkpoint = nullptr);

    VisionEncoder * vision() { return vision_.is_loaded() ? &vision_ : nullptr; }
    bool has_vision() const { return vision_.is_loaded(); }

    int32_t     max_ctx() const { return cfg_.max_ctx; }
    KvCacheMode kv_mode() const { return cfg_.kv_mode; }
    const RuntimeMeta & meta() const { return meta_; }
    size_t      free_vram_mib(int dev) const;

private:
    struct DevScratch {
        hipStream_t stream = nullptr;
        PinnedStager stager;
        StepParams * d_params = nullptr;
        StepParams * h_params = nullptr;

        float * x_res     = nullptr; // [kMaxBatch, hidden]
        float * norm_f32  = nullptr; // [kMaxBatch, hidden]
        float * ar_sum    = nullptr; // [kMaxBatch, hidden]
        __half * local_f16 = nullptr; // [kMaxBatch, hidden]

        ActI8 act_h;                 // [kMaxBatch, hidden]
        ActI8 act_o;                 // [kMaxBatch, attn_local]
        ActI8 act_ffn;               // [kMaxBatch, ffn_local]

        float * q_buf     = nullptr; // [kMaxBatch, attn_local]
        float * k_buf     = nullptr; // [kMaxBatch, kv_dim]
        float * v_buf     = nullptr; // [kMaxBatch, kv_dim]
        float * gate_buf  = nullptr; // [kMaxBatch, attn_local]
        float * attn_out  = nullptr; // [kMaxBatch, attn_local]
        float * ffn_g_buf = nullptr; // [kMaxBatch, ffn_local]
        float * ffn_u_buf = nullptr; // [kMaxBatch, ffn_local]

        float * split_o   = nullptr; // [4, n_head_local, n_splits, head_dim]
        float * split_ml  = nullptr; // [4, n_head_local, n_splits, 2]

        // Per-layer KV caches
        std::vector<__half *>  k_local_f16, v_local_f16;   // 39 ring buffers of [2048, kv_dim]
        std::vector<__half *>  k_global_f16, v_global_f16; // 13 caches of [max_ctx, kv_dim]
        std::vector<uint8_t *> k_global_q4, v_global_q4;   // 13 packed Q4 caches
        std::vector<__half *>  k_global_qs, v_global_qs;   // 13 fp16 scales
        std::vector<__half *>  k_global_qo, v_global_qo;   // 13 fp16 offsets

        float * logits       = nullptr; // [16, vocab_local] (supports B=16 target verify!)
        ArgmaxResult * d_am  = nullptr;
        ArgmaxResult * h_am  = nullptr;
        ArgmaxResult * d_am_rows = nullptr; // [16]
        ArgmaxResult * h_am_rows = nullptr;
        Top16Row *     d_top16   = nullptr; // [16]
        Top16Row *     h_top16   = nullptr;
        TopKResult *   d_tk  = nullptr;
        TopKResult *   h_tk  = nullptr;
        int32_t * d_tokens   = nullptr;

        // DFlash-2 scratch & SWA-2048 context ring buffers
        ActI8    df_taps_act;         // GPU 1: [kMaxBatch, 5 * H] temp INT8 act for fc projection
        float *  df_taps     = nullptr; // GPU 1: [5 * kMaxBatch * H] target hidden states for layers [1,13,25,37,49]
        float *  df_ctx_h    = nullptr; // [kMaxBatch * H] projected context hidden state (post fc + hidden_norm)
        float *  df_x        = nullptr; // [16 * H]
        float *  df_tmp      = nullptr; // [16 * H]
        float *  df_conv_dyn = nullptr; // [16 * 1664]
        float *  df_q        = nullptr; // [16 * q_local * HD]
        float *  df_k        = nullptr; // [kMaxBatch * kv_local * HD]
        float *  df_v        = nullptr; // [kMaxBatch * kv_local * HD]
        __half * df_k_blk    = nullptr; // [16 * kv_local * HD]
        __half * df_v_blk    = nullptr; // [16 * kv_local * HD]
        float *  df_attn_out = nullptr; // [16 * q_local * HD]
        float *  df_h_final  = nullptr; // [16 * H] (GPU 1 copied to host for selector gate)
        float *  df_h_final_h = nullptr;
        std::vector<__half *> df_k_ring, df_v_ring; // 5 x [2048, kv_local * HD]

        // Mapped coherent AllReduce ping-pong buffers (4 slots)
        __half *   ar_mapped_f16 = nullptr;
        uint32_t * ar_flag       = nullptr;
        uint64_t * ar_wait_ticks = nullptr;
        uint32_t * ar_error      = nullptr;
        __half *   bcast_mapped  = nullptr;
        uint32_t * bcast_flag    = nullptr;
        ArSync *   ar_sync       = nullptr; // VRAM barriers of the multi-block AllReduce / broadcast kernels (zeroed)
        uint64_t   ar_timeout_ticks = 1000000000ULL; // 10s fallback at 100 MHz wall clock

        // Optional per-layer prefill profiling events (allocated lazily when MUSE_PROFILE_PREFILL=1)
        struct ProfEvents {
            hipEvent_t e_start = nullptr;
            hipEvent_t e_qkv   = nullptr;
            hipEvent_t e_attn  = nullptr;
            hipEvent_t e_o     = nullptr;
            hipEvent_t e_ar1   = nullptr;
            hipEvent_t e_ffn   = nullptr;
            hipEvent_t e_ar2   = nullptr;
        };
        std::vector<ProfEvents> prof_ev;

        // Static HIP graphs per split-KV depth bucket (0: <32k, 1: <128k, 2: >=128k)
        static constexpr int kNumSplitBuckets = 3;
        // Index 0 for draft B=4, indices 1..4 for inject.
        hipGraphExec_t df_exec[5] = {};
        hipGraph_t     graph_b1[kNumSplitBuckets]      = {};
        hipGraphExec_t graph_exec_b1[kNumSplitBuckets] = {};
        hipGraph_t     graph_b4[kNumSplitBuckets]      = {};
        hipGraphExec_t graph_exec_b4[kNumSplitBuckets] = {};
    };

    void allocate_scratch(int dev);
    void free_scratch(int dev);
    int  split_bucket_for_pos(int32_t pos_start) const;
    void build_forward(int dev, int32_t batch, bool compute_logits, bool use_bcast_from_d1,
                       bool all_logits = false, bool capture_taps = false,
                       const std::vector<PromptImageSpan> * images = nullptr, int32_t pos_start = 0,
                       int32_t global_n_splits = 16);
    void capture_decode_graph();
    struct VerifyWait {
        double host[2] = {};
        double peer[2] = {};
        double global_attn[2] = {};
    };
    void run_forward_step(const int32_t * tokens, int32_t pos_start, int32_t batch,
                          bool compute_logits, bool all_logits = false, bool capture_taps = false,
                          const std::vector<PromptImageSpan> * images = nullptr, VerifyWait * wait = nullptr);
    void dispatch_dflash(int slot, const std::function<void()> & enqueue);
    void run_dflash_inject(int32_t pos_start, int32_t batch);
    void run_dflash_draft(int32_t anchor_tok, int32_t pos0, int32_t n_draft, std::vector<int32_t> & out_drafts,
                          DraftProposal * proposals, double temperature, std::mt19937_64 & rng);
    void check_ar_error();
    struct SampleCand {
        int32_t id;
        float   val;
    };
    void build_row_dist(int32_t row_idx, float best_val, const SamplingParams & sp,
                        std::vector<SampleCand> & cands, std::vector<double> & probs);
    int32_t sample_next_token(const SamplingParams & sp, std::mt19937_64 & rng);

    EngineConfig  cfg_;
    TpSplitPlan   plan_;
    RuntimeMeta   meta_;
    DeviceWeights weights_[2];
    DevScratch    sc_[2];

    bool                dflash_enabled_ = false;
    DflashDeviceWeights df_weights_[2];
    DflashSelectorHost  df_sel_;
    VisionEncoder       vision_;

    uint32_t ar_seq_counter_    = 0;
    static constexpr int32_t kLocalSplits    = 16;
    static constexpr int32_t kMaxSplits      = 256;
    int32_t  split_buckets_[3]  = { 16, 64, 256 };

    uint64_t sampling_steps_     = 0;
    uint64_t sampling_truncated_ = 0;

    // Prefix KV reuse history (exact token IDs and image marks currently stored in VRAM KV caches)
    std::vector<int32_t>   cached_tokens_;
    std::vector<ImageMark> cached_images_;
    bool initialized_ = false;
};

} // namespace museglimmer
