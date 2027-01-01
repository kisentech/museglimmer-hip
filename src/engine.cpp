#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <thread>

#include "museglimmer/engine.hpp"
#include "museglimmer/hip_utils.hpp"
#include "museglimmer/safetensors.hpp"

namespace museglimmer {

namespace {

constexpr size_t kArBufElems = 4ull * static_cast<size_t>(kMaxBatch) * ModelConfig::kHiddenSize;

void alloc_act_i8(ActI8 & a, int32_t max_batch, int32_t max_dim) {
    HIP_CHECK(hipMalloc(&a.qs, static_cast<size_t>(max_batch) * max_dim * sizeof(int8_t)));
    HIP_CHECK(hipMalloc(&a.scale, static_cast<size_t>(max_batch) * sizeof(float)));
    HIP_CHECK(hipMalloc(&a.qsum, static_cast<size_t>(max_batch) * (max_dim >> 8) * sizeof(int32_t)));
}

void free_act_i8(ActI8 & a) {
    if (a.qs)    { (void)hipFree(a.qs); a.qs = nullptr; }
    if (a.scale) { (void)hipFree(a.scale); a.scale = nullptr; }
    if (a.qsum)  { (void)hipFree(a.qsum); a.qsum = nullptr; }
}

} // namespace

Engine::~Engine() {
    shutdown();
}

void Engine::allocate_scratch(int dev) {
    HIP_CHECK(hipSetDevice(dev));
    auto & s = sc_[dev];
    HIP_CHECK(hipStreamCreateWithFlags(&s.stream, hipStreamNonBlocking));
    s.stager.init(dev);

    HIP_CHECK(hipHostMalloc(reinterpret_cast<void **>(&s.h_params), sizeof(StepParams), hipHostMallocDefault));
    HIP_CHECK(hipMalloc(&s.d_params, sizeof(StepParams)));

    const int32_t H = ModelConfig::kHiddenSize;
    const int32_t A = plan_.attn_dim(dev);
    const int32_t F = plan_.ffn_dim[dev];
    const int32_t V = plan_.vocab_dim[dev];
    const int32_t K = ModelConfig::kKvDim;
    const int32_t B = kMaxBatch;

    HIP_CHECK(hipMalloc(&s.x_res,     static_cast<size_t>(B) * H * sizeof(float)));
    HIP_CHECK(hipMalloc(&s.norm_f32,  static_cast<size_t>(B) * H * sizeof(float)));
    HIP_CHECK(hipMalloc(&s.ar_sum,    static_cast<size_t>(B) * H * sizeof(float)));
    HIP_CHECK(hipMalloc(&s.local_f16, static_cast<size_t>(B) * H * sizeof(__half)));

    alloc_act_i8(s.act_h,   B, H);
    alloc_act_i8(s.act_o,   B, A);
    alloc_act_i8(s.act_ffn, B, F);

    HIP_CHECK(hipMalloc(&s.q_buf,     static_cast<size_t>(B) * A * sizeof(float)));
    HIP_CHECK(hipMalloc(&s.k_buf,     static_cast<size_t>(B) * K * sizeof(float)));
    HIP_CHECK(hipMalloc(&s.v_buf,     static_cast<size_t>(B) * K * sizeof(float)));
    HIP_CHECK(hipMalloc(&s.gate_buf,  static_cast<size_t>(B) * A * sizeof(float)));
    HIP_CHECK(hipMalloc(&s.attn_out,  static_cast<size_t>(B) * A * sizeof(float)));
    HIP_CHECK(hipMalloc(&s.ffn_g_buf, static_cast<size_t>(B) * F * sizeof(float)));
    HIP_CHECK(hipMalloc(&s.ffn_u_buf, static_cast<size_t>(B) * F * sizeof(float)));

    HIP_CHECK(hipMalloc(&s.split_o,  4ull * plan_.attn_q_heads[dev] * kMaxSplits * ModelConfig::kHeadDim * sizeof(float)));
    HIP_CHECK(hipMalloc(&s.split_ml, 4ull * plan_.attn_q_heads[dev] * kMaxSplits * 2 * sizeof(float)));

    // Local SWA-2048 ring buffers (39 layers fixed, +16 slots slack for DFlash-2 verify)
    s.k_local_f16.resize(ModelConfig::kNumLocalLayers, nullptr);
    s.v_local_f16.resize(ModelConfig::kNumLocalLayers, nullptr);
    const size_t local_elems = static_cast<size_t>(ModelConfig::kLocalKvCap) * K;
    for (int i = 0; i < ModelConfig::kNumLocalLayers; ++i) {
        HIP_CHECK(hipMalloc(&s.k_local_f16[i], local_elems * sizeof(__half)));
        HIP_CHECK(hipMalloc(&s.v_local_f16[i], local_elems * sizeof(__half)));
    }

    // Global caches (13 layers)
    if (cfg_.kv_mode == KvCacheMode::FP16) {
        s.k_global_f16.resize(ModelConfig::kNumGlobalLayers, nullptr);
        s.v_global_f16.resize(ModelConfig::kNumGlobalLayers, nullptr);
        const size_t g_elems = static_cast<size_t>(cfg_.max_ctx) * K;
        for (int i = 0; i < ModelConfig::kNumGlobalLayers; ++i) {
            HIP_CHECK(hipMalloc(&s.k_global_f16[i], g_elems * sizeof(__half)));
            HIP_CHECK(hipMalloc(&s.v_global_f16[i], g_elems * sizeof(__half)));
        }
    } else {
        s.k_global_q4.resize(ModelConfig::kNumGlobalLayers, nullptr);
        s.k_global_qs.resize(ModelConfig::kNumGlobalLayers, nullptr);
        s.k_global_qo.resize(ModelConfig::kNumGlobalLayers, nullptr);
        s.v_global_q4.resize(ModelConfig::kNumGlobalLayers, nullptr);
        s.v_global_qs.resize(ModelConfig::kNumGlobalLayers, nullptr);
        s.v_global_qo.resize(ModelConfig::kNumGlobalLayers, nullptr);
        const size_t p_bytes = static_cast<size_t>(cfg_.max_ctx) * (K >> 1);
        const size_t g_cnt   = static_cast<size_t>(cfg_.max_ctx) * (K >> 5); // gs=32
        for (int i = 0; i < ModelConfig::kNumGlobalLayers; ++i) {
            HIP_CHECK(hipMalloc(&s.k_global_q4[i], p_bytes));
            HIP_CHECK(hipMalloc(&s.k_global_qs[i], g_cnt * sizeof(__half)));
            HIP_CHECK(hipMalloc(&s.k_global_qo[i], g_cnt * sizeof(__half)));
            HIP_CHECK(hipMalloc(&s.v_global_q4[i], p_bytes));
            HIP_CHECK(hipMalloc(&s.v_global_qs[i], g_cnt * sizeof(__half)));
            HIP_CHECK(hipMalloc(&s.v_global_qo[i], g_cnt * sizeof(__half)));
        }
    }

    HIP_CHECK(hipMalloc(&s.logits,    16ull * V * sizeof(float)));
    HIP_CHECK(hipMalloc(&s.d_am,      sizeof(ArgmaxResult)));
    HIP_CHECK(hipHostMalloc(reinterpret_cast<void **>(&s.h_am), sizeof(ArgmaxResult), hipHostMallocDefault));
    HIP_CHECK(hipMalloc(&s.d_am_rows, 16 * sizeof(ArgmaxResult)));
    HIP_CHECK(hipHostMalloc(reinterpret_cast<void **>(&s.h_am_rows), 16 * sizeof(ArgmaxResult), hipHostMallocDefault));
    HIP_CHECK(hipMalloc(&s.d_top16,   16 * sizeof(Top16Row)));
    HIP_CHECK(hipHostMalloc(reinterpret_cast<void **>(&s.h_top16), 16 * sizeof(Top16Row), hipHostMallocDefault));
    HIP_CHECK(hipMalloc(&s.d_tk,      sizeof(TopKResult)));
    HIP_CHECK(hipHostMalloc(reinterpret_cast<void **>(&s.h_tk), sizeof(TopKResult), hipHostMallocDefault));
    HIP_CHECK(hipMalloc(&s.d_tokens,  static_cast<size_t>(B) * sizeof(int32_t)));

    if (dflash_enabled_) {
        const int32_t dkv = plan_.df_kv_heads[dev] * ModelConfig::kHeadDim;
        const int32_t dq  = plan_.df_kv_heads[dev] * 4 * ModelConfig::kHeadDim;
        if (dev == 1) {
            alloc_act_i8(s.df_taps_act, B, 5 * H);
            HIP_CHECK(hipMalloc(&s.df_taps, static_cast<size_t>(B) * 5 * H * sizeof(float)));
            HIP_CHECK(hipMalloc(&s.df_h_final, 16ull * H * sizeof(float)));
            HIP_CHECK(hipHostMalloc(reinterpret_cast<void **>(&s.df_h_final_h), 16ull * H * sizeof(float), hipHostMallocDefault));
        }
        HIP_CHECK(hipMalloc(&s.df_ctx_h,    static_cast<size_t>(B) * H * sizeof(float)));
        HIP_CHECK(hipMalloc(&s.df_x,        16ull * H * sizeof(float)));
        HIP_CHECK(hipMalloc(&s.df_tmp,      16ull * H * sizeof(float)));
        HIP_CHECK(hipMalloc(&s.df_conv_dyn, 16ull * 1664 * sizeof(float)));
        HIP_CHECK(hipMalloc(&s.df_q,        16ull * dq * sizeof(float)));
        HIP_CHECK(hipMalloc(&s.df_k,        static_cast<size_t>(B) * dkv * sizeof(float)));
        HIP_CHECK(hipMalloc(&s.df_v,        static_cast<size_t>(B) * dkv * sizeof(float)));
        HIP_CHECK(hipMalloc(&s.df_k_blk,    16ull * dkv * sizeof(__half)));
        HIP_CHECK(hipMalloc(&s.df_v_blk,    16ull * dkv * sizeof(__half)));
        HIP_CHECK(hipMalloc(&s.df_attn_out, 16ull * dq * sizeof(float)));
        s.df_k_ring.resize(ModelConfig::kDflashNumLayers, nullptr);
        s.df_v_ring.resize(ModelConfig::kDflashNumLayers, nullptr);
        const size_t ring_elems = static_cast<size_t>(ModelConfig::kSlidingWindow) * dkv;
        for (int l = 0; l < ModelConfig::kDflashNumLayers; ++l) {
            HIP_CHECK(hipMalloc(&s.df_k_ring[l], ring_elems * sizeof(__half)));
            HIP_CHECK(hipMalloc(&s.df_v_ring[l], ring_elems * sizeof(__half)));
        }
    }

    // Coherent zero-copy host buffers for inter-GPU AllReduce & Broadcast
    HIP_CHECK(hipHostMalloc(reinterpret_cast<void **>(&s.ar_mapped_f16), kArBufElems * sizeof(__half), hipHostMallocMapped | hipHostMallocCoherent));
    HIP_CHECK(hipHostMalloc(reinterpret_cast<void **>(&s.ar_flag), sizeof(uint32_t), hipHostMallocMapped | hipHostMallocCoherent));
    *s.ar_flag = 0;
    HIP_CHECK(hipHostMalloc(reinterpret_cast<void **>(&s.ar_error), sizeof(uint32_t), hipHostMallocMapped | hipHostMallocCoherent));
    *s.ar_error = 0;
    s.h_params->ar_wait_ticks = nullptr;
    if (std::getenv("MUSE_PROFILE_DF2")) {
        HIP_CHECK(hipHostMalloc(reinterpret_cast<void **>(&s.ar_wait_ticks), 128 * sizeof(uint64_t),
                                hipHostMallocMapped | hipHostMallocCoherent));
    }
    HIP_CHECK(hipHostMalloc(reinterpret_cast<void **>(&s.bcast_mapped), kArBufElems * sizeof(__half), hipHostMallocMapped | hipHostMallocCoherent));
    HIP_CHECK(hipHostMalloc(reinterpret_cast<void **>(&s.bcast_flag), sizeof(uint32_t), hipHostMallocMapped | hipHostMallocCoherent));
    *s.bcast_flag = 0;
    HIP_CHECK(hipMalloc(&s.ar_sync, sizeof(ArSync)));
    HIP_CHECK(hipMemset(s.ar_sync, 0, sizeof(ArSync)));

    int wall_khz = 0;
    if (hipDeviceGetAttribute(&wall_khz, hipDeviceAttributeWallClockRate, dev) == hipSuccess && wall_khz > 0) {
        s.ar_timeout_ticks = static_cast<uint64_t>(wall_khz) * 10000ULL; // 10 seconds
    } else {
        s.ar_timeout_ticks = 1000000000ULL; // 10 s at 100 MHz fallback
    }
}

void Engine::free_scratch(int dev) {
    HIP_CHECK(hipSetDevice(dev));
    auto & s = sc_[dev];
    for (auto & exec : s.df_exec) {
        if (exec) { (void)hipGraphExecDestroy(exec); exec = nullptr; }
    }
    for (int b = 0; b < DevScratch::kNumSplitBuckets; ++b) {
        if (s.graph_exec_b1[b]) { (void)hipGraphExecDestroy(s.graph_exec_b1[b]); s.graph_exec_b1[b] = nullptr; }
        if (s.graph_b1[b])      { (void)hipGraphDestroy(s.graph_b1[b]); s.graph_b1[b] = nullptr; }
        if (s.graph_exec_b4[b]) { (void)hipGraphExecDestroy(s.graph_exec_b4[b]); s.graph_exec_b4[b] = nullptr; }
        if (s.graph_b4[b])      { (void)hipGraphDestroy(s.graph_b4[b]); s.graph_b4[b] = nullptr; }
    }

    auto f = [](auto *& p) { if (p) { (void)hipFree(p); p = nullptr; } };
    auto fh = [](auto *& p) { if (p) { (void)hipHostFree(p); p = nullptr; } };

    f(s.d_params); fh(s.h_params);
    f(s.x_res); f(s.norm_f32); f(s.ar_sum); f(s.local_f16);
    free_act_i8(s.act_h); free_act_i8(s.act_o); free_act_i8(s.act_ffn);
    f(s.q_buf); f(s.k_buf); f(s.v_buf); f(s.gate_buf); f(s.attn_out);
    f(s.ffn_g_buf); f(s.ffn_u_buf); f(s.split_o); f(s.split_ml);

    for (auto *& p : s.k_local_f16) f(p);
    for (auto *& p : s.v_local_f16) f(p);
    for (auto *& p : s.k_global_f16) f(p);
    for (auto *& p : s.v_global_f16) f(p);
    for (auto *& p : s.k_global_q4) f(p);
    for (auto *& p : s.k_global_qs) f(p);
    for (auto *& p : s.k_global_qo) f(p);
    for (auto *& p : s.v_global_q4) f(p);
    for (auto *& p : s.v_global_qs) f(p);
    for (auto *& p : s.v_global_qo) f(p);
    s.k_local_f16.clear(); s.v_local_f16.clear();
    s.k_global_f16.clear(); s.v_global_f16.clear();
    s.k_global_q4.clear(); s.k_global_qs.clear(); s.k_global_qo.clear();
    s.v_global_q4.clear(); s.v_global_qs.clear(); s.v_global_qo.clear();

    f(s.logits); f(s.d_am); fh(s.h_am); f(s.d_am_rows); fh(s.h_am_rows); f(s.d_top16); fh(s.h_top16);
    f(s.d_tk); fh(s.h_tk); f(s.d_tokens);
    free_act_i8(s.df_taps_act);
    f(s.df_taps); f(s.df_ctx_h); f(s.df_x); f(s.df_tmp); f(s.df_conv_dyn);
    f(s.df_q); f(s.df_k); f(s.df_v); f(s.df_k_blk); f(s.df_v_blk); f(s.df_attn_out);
    f(s.df_h_final); fh(s.df_h_final_h);
    for (auto *& p : s.df_k_ring) f(p);
    for (auto *& p : s.df_v_ring) f(p);
    s.df_k_ring.clear(); s.df_v_ring.clear();
    for (auto & pe : s.prof_ev) {
        if (pe.e_start) (void)hipEventDestroy(pe.e_start);
        if (pe.e_qkv)   (void)hipEventDestroy(pe.e_qkv);
        if (pe.e_attn)  (void)hipEventDestroy(pe.e_attn);
        if (pe.e_o)     (void)hipEventDestroy(pe.e_o);
        if (pe.e_ar1)   (void)hipEventDestroy(pe.e_ar1);
        if (pe.e_ffn)   (void)hipEventDestroy(pe.e_ffn);
        if (pe.e_ar2)   (void)hipEventDestroy(pe.e_ar2);
    }
    s.prof_ev.clear();
    fh(s.ar_mapped_f16); fh(s.ar_flag); fh(s.ar_error); fh(s.ar_wait_ticks); fh(s.bcast_mapped); fh(s.bcast_flag);
    f(s.ar_sync);
    s.stager.destroy();
    if (s.stream) { (void)hipStreamDestroy(s.stream); s.stream = nullptr; }
}

bool Engine::init(const std::string & model_dir, const EngineConfig & cfg, const TpSplitPlan & plan, std::string & err) {
    shutdown();
    cfg_  = cfg;
    plan_ = plan;

    if (!load_runtime_meta(model_dir, meta_, err)) return false;

    std::printf("Loading Muse-Glimmer-1.5-30B-INT4 from %s ...\n", model_dir.c_str());
    std::printf("  meta: rms_eps=%.2e qk_scale=%.4f logit_scale=%.4f softcap=%.1f norm+1=%d kv=%s ctx=%d\n",
                meta_.rms_eps, meta_.qk_scale_fac, meta_.logit_scale, meta_.logit_softcap,
                meta_.norm_plus_one ? 1 : 0,
                cfg_.kv_mode == KvCacheMode::FQ4 ? "fq4-gs32" : "f16", cfg_.max_ctx);

    auto t0 = std::chrono::steady_clock::now();
    SafetensorsModel st;
    if (!st.open(model_dir, err)) return false;
    if (!load_model_to_gpus(st, plan_, meta_, weights_, err)) return false;
    st.close(); // release mmap page cache immediately

    if (!cfg_.dflash_dir.empty()) {
        std::printf("Loading DFlash-2 assistant from %s ...\n", cfg_.dflash_dir.c_str());
        if (!load_dflash2_to_gpus(cfg_.dflash_dir, plan_, df_weights_, df_sel_, err)) return false;
        dflash_enabled_ = true;
    }

    if (cfg_.enable_vision) {
        std::printf("Loading Vision encoder from %s (GPU 1) ...\n", model_dir.c_str());
        if (!vision_.load(model_dir, 1, cfg_.max_image_tokens, err)) return false;
    }

    split_buckets_[0] = 16;
    split_buckets_[1] = 64;
    split_buckets_[2] = 256;
    if (const char * sb = std::getenv("SPLIT_BUCKETS"); sb && *sb) {
        int b0 = 16, b1 = 64, b2 = 256;
        if (std::sscanf(sb, "%d,%d,%d", &b0, &b1, &b2) == 3) {
            split_buckets_[0] = std::max(1, std::min<int>(kMaxSplits, b0));
            split_buckets_[1] = std::max(1, std::min<int>(kMaxSplits, b1));
            split_buckets_[2] = std::max(1, std::min<int>(kMaxSplits, b2));
        }
    }

    allocate_scratch(0);
    allocate_scratch(1);
    if (vision_.is_loaded()) {
        vision_.set_stager(&sc_[1].stager);
    }

    if (cfg_.use_graphs) capture_decode_graph();

    auto t1 = std::chrono::steady_clock::now();
    const double load_s = std::chrono::duration<double>(t1 - t0).count();
    std::printf("Loaded in %.2f s | VRAM free: GPU0=%zu MiB, GPU1=%zu MiB | graphs=%s | dflash2=%s | vision=%s\n",
                load_s, free_vram_mib(0), free_vram_mib(1),
                cfg_.use_graphs ? "ON" : "OFF", dflash_enabled_ ? "ON" : "OFF",
                vision_.is_loaded() ? "ON" : "OFF");

    initialized_ = true;
    return true;
}

void Engine::shutdown() {
    if (initialized_) {
        vision_.set_stager(nullptr);
        free_scratch(0);
        free_scratch(1);
        vision_.free_all();
        df_weights_[0].free_all();
        df_weights_[1].free_all();
        dflash_enabled_ = false;
        weights_[0].free_all();
        weights_[1].free_all();
        cached_tokens_.clear();
        initialized_ = false;
    }
}

size_t Engine::free_vram_mib(int dev) const {
    HIP_CHECK(hipSetDevice(dev));
    size_t fb = 0, tb = 0;
    HIP_CHECK(hipMemGetInfo(&fb, &tb));
    return fb / (1024 * 1024);
}

void Engine::reset_cache() {
    cached_tokens_.clear();
    cached_images_.clear();
}

size_t Engine::safe_prefix_lcp(const std::vector<int32_t> &   cached_toks,
                               const std::vector<ImageMark> & cached_imgs,
                               const std::vector<int32_t> &   prompt_toks,
                               const std::vector<ImageMark> & prompt_imgs) {
    if (cached_toks.empty() || prompt_toks.empty()) return 0;
    // 1. Raw token LCP
    const size_t max_cmp = std::min(cached_toks.size(), prompt_toks.size());
    size_t lcp = 0;
    while (lcp < max_cmp && cached_toks[lcp] == prompt_toks[lcp]) ++lcp;

    // 2. Cut at the first image mark starting below lcp that is missing, differing, or straddling lcp.
    size_t ci = 0, pi = 0;
    while (lcp > 0) {
        const bool has_c = (ci < cached_imgs.size() && static_cast<size_t>(cached_imgs[ci].token_offset) < lcp);
        const bool has_p = (pi < prompt_imgs.size() && static_cast<size_t>(prompt_imgs[pi].token_offset) < lcp);
        if (!has_c && !has_p) break;
        if (has_c && has_p) {
            const auto & cm = cached_imgs[ci];
            const auto & pm = prompt_imgs[pi];
            if (cm.token_offset == pm.token_offset && cm.n_tokens == pm.n_tokens && cm.hash == pm.hash) {
                const size_t end_off = static_cast<size_t>(cm.token_offset) + static_cast<size_t>(cm.n_tokens);
                if (end_off > lcp) {
                    lcp = static_cast<size_t>(cm.token_offset);
                    break;
                }
                ++ci;
                ++pi;
            } else {
                lcp = static_cast<size_t>(std::min(cm.token_offset, pm.token_offset));
                break;
            }
        } else if (has_c) {
            lcp = static_cast<size_t>(cached_imgs[ci].token_offset);
            break;
        } else {
            lcp = static_cast<size_t>(prompt_imgs[pi].token_offset);
            break;
        }
    }

    // 3. Always leave at least the last prompt token to compute logits.
    if (lcp == prompt_toks.size()) lcp = prompt_toks.size() - 1;

    // 4. SWA-2048 ring-buffer safety check MUST run LAST.
    const bool ring_safe = (lcp == cached_toks.size()) ||
                           (cached_toks.size() <= static_cast<size_t>(ModelConfig::kSlidingWindow));
    return ring_safe ? lcp : 0;
}

size_t Engine::estimate_state_bytes(bool per_device) const {
    if (!initialized_ || cached_tokens_.empty()) return 0;
    const int32_t cur_pos = static_cast<int32_t>(cached_tokens_.size());
    const int32_t K = ModelConfig::kKvDim;
    const size_t local_rows = static_cast<size_t>(std::min(cur_pos, ModelConfig::kLocalKvCap));
    size_t total = cached_tokens_.size() * sizeof(int32_t);
    total += 2ull * ModelConfig::kNumLocalLayers * local_rows * K * sizeof(__half);
    if (cfg_.kv_mode == KvCacheMode::FP16) {
        total += 2ull * ModelConfig::kNumGlobalLayers * static_cast<size_t>(cur_pos) * K * sizeof(__half);
    } else {
        const size_t p_bytes = static_cast<size_t>(cur_pos) * (K >> 1);
        const size_t s_bytes = static_cast<size_t>(cur_pos) * (K >> 5) * sizeof(__half);
        total += 2ull * ModelConfig::kNumGlobalLayers * (p_bytes + 2 * s_bytes);
    }
    if (per_device) total += total - cached_tokens_.size() * sizeof(int32_t);
    if (dflash_enabled_) {
        const size_t df_rows = static_cast<size_t>(std::min(cur_pos, ModelConfig::kSlidingWindow));
        for (int d = 0; d < 2; ++d) {
            total += 2ull * ModelConfig::kDflashNumLayers * df_rows * plan_.df_kv_heads[d] * ModelConfig::kHeadDim * sizeof(__half);
        }
    }
    return total;
}

bool Engine::save_state(EngineStateSnapshot & out, bool per_device) {
    if (!initialized_ || cached_tokens_.empty()) return false;
    const int32_t cur_pos = static_cast<int32_t>(cached_tokens_.size());
    if (cur_pos <= 0 || cur_pos > cfg_.max_ctx) return false;

    const int32_t K = ModelConfig::kKvDim;
    const size_t local_rows = static_cast<size_t>(std::min(cur_pos, ModelConfig::kLocalKvCap));
    const size_t local_bytes_per_layer = local_rows * K * sizeof(__half);
    const size_t df_local_rows = static_cast<size_t>(std::min(cur_pos, ModelConfig::kSlidingWindow));

    out = EngineStateSnapshot{};
    out.cur_pos    = cur_pos;
    out.kv_mode    = cfg_.kv_mode;
    out.has_dflash = dflash_enabled_;
    out.tokens     = cached_tokens_;
    out.images     = cached_images_;

    // Ensure both GPUs have finished writing KV caches before copying out.
    for (int d = 0; d < 2; ++d) {
        HIP_CHECK_THROW(hipSetDevice(d));
        HIP_CHECK_THROW(hipStreamSynchronize(sc_[d].stream));
    }

    // Queue GPU 0's small DFlash-2 split ring first so it overlaps with GPU 1's target KV download.
    if (dflash_enabled_) {
        HIP_CHECK_THROW(hipSetDevice(0));
        const size_t dkv_bytes = df_local_rows * plan_.df_kv_heads[0] * ModelConfig::kHeadDim * sizeof(__half);
        out.df_k[0].resize(ModelConfig::kDflashNumLayers * dkv_bytes);
        out.df_v[0].resize(ModelConfig::kDflashNumLayers * dkv_bytes);
        for (int l = 0; l < ModelConfig::kDflashNumLayers; ++l) {
            sc_[0].stager.download(sc_[0].stream, out.df_k[0].data() + l * dkv_bytes,
                                   sc_[0].df_k_ring[l], dkv_bytes);
            sc_[0].stager.download(sc_[0].stream, out.df_v[0].data() + l * dkv_bytes,
                                   sc_[0].df_v_ring[l], dkv_bytes);
        }
    }

    out.per_device = per_device;
    const int copies = per_device ? 2 : 1;
    for (int copy = 0; copy < copies; ++copy) {
        const int d = 1 - copy;
        HIP_CHECK_THROW(hipSetDevice(d));
        out.local_k.resize(copies * ModelConfig::kNumLocalLayers * local_bytes_per_layer);
        out.local_v.resize(copies * ModelConfig::kNumLocalLayers * local_bytes_per_layer);
        for (int i = 0; i < ModelConfig::kNumLocalLayers; ++i) {
            sc_[d].stager.download(sc_[d].stream, out.local_k.data() + (i + copy * ModelConfig::kNumLocalLayers) * local_bytes_per_layer,
                                   sc_[d].k_local_f16[i], local_bytes_per_layer);
            sc_[d].stager.download(sc_[d].stream, out.local_v.data() + (i + copy * ModelConfig::kNumLocalLayers) * local_bytes_per_layer,
                                   sc_[d].v_local_f16[i], local_bytes_per_layer);
        }

        if (cfg_.kv_mode == KvCacheMode::FP16) {
            const size_t g_bytes = static_cast<size_t>(cur_pos) * K * sizeof(__half);
            out.global_k_f16.resize(copies * ModelConfig::kNumGlobalLayers * g_bytes);
            out.global_v_f16.resize(copies * ModelConfig::kNumGlobalLayers * g_bytes);
            for (int i = 0; i < ModelConfig::kNumGlobalLayers; ++i) {
                sc_[d].stager.download(sc_[d].stream, out.global_k_f16.data() + (i + copy * ModelConfig::kNumGlobalLayers) * g_bytes,
                                       sc_[d].k_global_f16[i], g_bytes);
                sc_[d].stager.download(sc_[d].stream, out.global_v_f16.data() + (i + copy * ModelConfig::kNumGlobalLayers) * g_bytes,
                                       sc_[d].v_global_f16[i], g_bytes);
            }
        } else {
            const size_t p_bytes = static_cast<size_t>(cur_pos) * (K >> 1);
            const size_t s_bytes = static_cast<size_t>(cur_pos) * (K >> 5) * sizeof(__half);
            out.global_k_q4.resize(copies * ModelConfig::kNumGlobalLayers * p_bytes);
            out.global_k_qs.resize(copies * ModelConfig::kNumGlobalLayers * s_bytes);
            out.global_k_qo.resize(copies * ModelConfig::kNumGlobalLayers * s_bytes);
            out.global_v_q4.resize(copies * ModelConfig::kNumGlobalLayers * p_bytes);
            out.global_v_qs.resize(copies * ModelConfig::kNumGlobalLayers * s_bytes);
            out.global_v_qo.resize(copies * ModelConfig::kNumGlobalLayers * s_bytes);
            for (int i = 0; i < ModelConfig::kNumGlobalLayers; ++i) {
                sc_[d].stager.download(sc_[d].stream, out.global_k_q4.data() + (i + copy * ModelConfig::kNumGlobalLayers) * p_bytes,
                                       sc_[d].k_global_q4[i], p_bytes);
                sc_[d].stager.download(sc_[d].stream, out.global_k_qs.data() + (i + copy * ModelConfig::kNumGlobalLayers) * s_bytes,
                                       sc_[d].k_global_qs[i], s_bytes);
                sc_[d].stager.download(sc_[d].stream, out.global_k_qo.data() + (i + copy * ModelConfig::kNumGlobalLayers) * s_bytes,
                                       sc_[d].k_global_qo[i], s_bytes);
                sc_[d].stager.download(sc_[d].stream, out.global_v_q4.data() + (i + copy * ModelConfig::kNumGlobalLayers) * p_bytes,
                                       sc_[d].v_global_q4[i], p_bytes);
                sc_[d].stager.download(sc_[d].stream, out.global_v_qs.data() + (i + copy * ModelConfig::kNumGlobalLayers) * s_bytes,
                                       sc_[d].v_global_qs[i], s_bytes);
                sc_[d].stager.download(sc_[d].stream, out.global_v_qo.data() + (i + copy * ModelConfig::kNumGlobalLayers) * s_bytes,
                                       sc_[d].v_global_qo[i], s_bytes);
            }
        }
    }
    HIP_CHECK_THROW(hipSetDevice(1));

    if (dflash_enabled_) {
        const size_t dkv_bytes = df_local_rows * plan_.df_kv_heads[1] * ModelConfig::kHeadDim * sizeof(__half);
        out.df_k[1].resize(ModelConfig::kDflashNumLayers * dkv_bytes);
        out.df_v[1].resize(ModelConfig::kDflashNumLayers * dkv_bytes);
        for (int l = 0; l < ModelConfig::kDflashNumLayers; ++l) {
            sc_[1].stager.download(sc_[1].stream, out.df_k[1].data() + l * dkv_bytes,
                                   sc_[1].df_k_ring[l], dkv_bytes);
            sc_[1].stager.download(sc_[1].stream, out.df_v[1].data() + l * dkv_bytes,
                                   sc_[1].df_v_ring[l], dkv_bytes);
        }
    }

    for (int d = 0; d < 2; ++d) {
        HIP_CHECK_THROW(hipSetDevice(d));
        sc_[d].stager.wait_all();
        HIP_CHECK_THROW(hipStreamSynchronize(sc_[d].stream));
    }
    return true;
}

bool Engine::restore_state(const EngineStateSnapshot & snap) {
    if (!initialized_) return false;
    if (snap.cur_pos <= 0 || snap.cur_pos > cfg_.max_ctx) return false;
    if (snap.cur_pos != static_cast<int32_t>(snap.tokens.size())) return false;
    if (snap.kv_mode != cfg_.kv_mode || snap.has_dflash != dflash_enabled_) return false;

    const int32_t cur_pos = snap.cur_pos;
    const int32_t K = ModelConfig::kKvDim;
    const size_t local_rows = static_cast<size_t>(std::min(cur_pos, ModelConfig::kLocalKvCap));
    const size_t local_bytes_per_layer = local_rows * K * sizeof(__half);
    const size_t df_local_rows = static_cast<size_t>(std::min(cur_pos, ModelConfig::kSlidingWindow));

    const int copies = snap.per_device ? 2 : 1;
    if (snap.local_k.size() != copies * ModelConfig::kNumLocalLayers * local_bytes_per_layer ||
        snap.local_v.size() != copies * ModelConfig::kNumLocalLayers * local_bytes_per_layer) {
        return false;
    }
    if (cfg_.kv_mode == KvCacheMode::FP16) {
        const size_t g_bytes = static_cast<size_t>(cur_pos) * K * sizeof(__half);
        if (snap.global_k_f16.size() != copies * ModelConfig::kNumGlobalLayers * g_bytes ||
            snap.global_v_f16.size() != copies * ModelConfig::kNumGlobalLayers * g_bytes) {
            return false;
        }
    } else {
        const size_t p_bytes = static_cast<size_t>(cur_pos) * (K >> 1);
        const size_t s_bytes = static_cast<size_t>(cur_pos) * (K >> 5) * sizeof(__half);
        if (snap.global_k_q4.size() != copies * ModelConfig::kNumGlobalLayers * p_bytes ||
            snap.global_k_qs.size() != copies * ModelConfig::kNumGlobalLayers * s_bytes ||
            snap.global_k_qo.size() != copies * ModelConfig::kNumGlobalLayers * s_bytes ||
            snap.global_v_q4.size() != copies * ModelConfig::kNumGlobalLayers * p_bytes ||
            snap.global_v_qs.size() != copies * ModelConfig::kNumGlobalLayers * s_bytes ||
            snap.global_v_qo.size() != copies * ModelConfig::kNumGlobalLayers * s_bytes) {
            return false;
        }
    }
    if (dflash_enabled_) {
        for (int d = 0; d < 2; ++d) {
            const size_t dkv_bytes = df_local_rows * plan_.df_kv_heads[d] * ModelConfig::kHeadDim * sizeof(__half);
            if (snap.df_k[d].size() != ModelConfig::kDflashNumLayers * dkv_bytes ||
                snap.df_v[d].size() != ModelConfig::kDflashNumLayers * dkv_bytes) {
                return false;
            }
        }
    }

    auto upload_device = [&](int d) {
        HIP_CHECK_THROW(hipSetDevice(d));
        auto & st = sc_[d].stager;
        const int local_base = (copies - 1) * (1 - d) * ModelConfig::kNumLocalLayers;
        const int global_base = (copies - 1) * (1 - d) * ModelConfig::kNumGlobalLayers;
        auto   sm = sc_[d].stream;
        for (int i = 0; i < ModelConfig::kNumLocalLayers; ++i) {
            st.upload(sm, sc_[d].k_local_f16[i], snap.local_k.data() + (local_base + i) * local_bytes_per_layer, local_bytes_per_layer);
            st.upload(sm, sc_[d].v_local_f16[i], snap.local_v.data() + (local_base + i) * local_bytes_per_layer, local_bytes_per_layer);
        }

        if (cfg_.kv_mode == KvCacheMode::FP16) {
            const size_t g_bytes = static_cast<size_t>(cur_pos) * K * sizeof(__half);
            for (int i = 0; i < ModelConfig::kNumGlobalLayers; ++i) {
                st.upload(sm, sc_[d].k_global_f16[i], snap.global_k_f16.data() + (global_base + i) * g_bytes, g_bytes);
                st.upload(sm, sc_[d].v_global_f16[i], snap.global_v_f16.data() + (global_base + i) * g_bytes, g_bytes);
            }
        } else {
            const size_t p_bytes = static_cast<size_t>(cur_pos) * (K >> 1);
            const size_t s_bytes = static_cast<size_t>(cur_pos) * (K >> 5) * sizeof(__half);
            for (int i = 0; i < ModelConfig::kNumGlobalLayers; ++i) {
                st.upload(sm, sc_[d].k_global_q4[i], snap.global_k_q4.data() + (global_base + i) * p_bytes, p_bytes);
                st.upload(sm, sc_[d].k_global_qs[i], snap.global_k_qs.data() + (global_base + i) * s_bytes, s_bytes);
                st.upload(sm, sc_[d].k_global_qo[i], snap.global_k_qo.data() + (global_base + i) * s_bytes, s_bytes);
                st.upload(sm, sc_[d].v_global_q4[i], snap.global_v_q4.data() + (global_base + i) * p_bytes, p_bytes);
                st.upload(sm, sc_[d].v_global_qs[i], snap.global_v_qs.data() + (global_base + i) * s_bytes, s_bytes);
                st.upload(sm, sc_[d].v_global_qo[i], snap.global_v_qo.data() + (global_base + i) * s_bytes, s_bytes);
            }
        }

        if (dflash_enabled_) {
            const size_t dkv_bytes = df_local_rows * plan_.df_kv_heads[d] * ModelConfig::kHeadDim * sizeof(__half);
            for (int l = 0; l < ModelConfig::kDflashNumLayers; ++l) {
                st.upload(sm, sc_[d].df_k_ring[l], snap.df_k[d].data() + l * dkv_bytes, dkv_bytes);
                st.upload(sm, sc_[d].df_v_ring[l], snap.df_v[d].data() + l * dkv_bytes, dkv_bytes);
            }
        }
        st.wait_all();
        HIP_CHECK_THROW(hipStreamSynchronize(sm));
    };

    // Run both PCIe buses concurrently (GPU 0 Gen3 x4 and GPU 1 Gen4 x16).
    std::exception_ptr ex1;
    std::thread t1([&]() {
        try {
            upload_device(1);
        } catch (...) {
            ex1 = std::current_exception();
        }
    });
    std::exception_ptr ex0;
    try {
        upload_device(0);
    } catch (...) {
        ex0 = std::current_exception();
    }
    t1.join();
    if (ex0) std::rethrow_exception(ex0);
    if (ex1) std::rethrow_exception(ex1);

    cached_tokens_ = snap.tokens;
    cached_images_ = snap.images;
    return true;
}

bool Engine::run_restore_selftest(int32_t n_tokens, int32_t iters) {
    if (!initialized_ || n_tokens <= 0 || n_tokens > cfg_.max_ctx || iters <= 0) return false;
    const int32_t K = ModelConfig::kKvDim;
    const size_t local_rows = static_cast<size_t>(std::min(n_tokens, ModelConfig::kLocalKvCap));
    const size_t local_bytes = local_rows * K * sizeof(__half);
    const size_t df_rows = static_cast<size_t>(std::min(n_tokens, ModelConfig::kSlidingWindow));

    EngineStateSnapshot snap;
    snap.cur_pos    = n_tokens;
    snap.kv_mode    = cfg_.kv_mode;
    snap.has_dflash = dflash_enabled_;
    snap.tokens.resize(static_cast<size_t>(n_tokens));
    for (int32_t i = 0; i < n_tokens; ++i) snap.tokens[i] = (i * 131 + 7) % ModelConfig::kVocabSize;

    auto fill_rand = [](std::vector<uint8_t> & v, size_t n, uint64_t seed) {
        v.resize(n);
        uint64_t x = seed ? seed : 0x9e3779b97f4a7c15ULL;
        size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
            uint64_t r = x * 2685821657736338717ULL;
            std::memcpy(v.data() + i, &r, 8);
        }
        for (; i < n; ++i) v[i] = static_cast<uint8_t>((x >> ((i & 7) * 8)) & 0xFF);
    };

    fill_rand(snap.local_k, ModelConfig::kNumLocalLayers * local_bytes, 1);
    fill_rand(snap.local_v, ModelConfig::kNumLocalLayers * local_bytes, 2);
    if (cfg_.kv_mode == KvCacheMode::FP16) {
        const size_t g_bytes = static_cast<size_t>(n_tokens) * K * sizeof(__half);
        fill_rand(snap.global_k_f16, ModelConfig::kNumGlobalLayers * g_bytes, 3);
        fill_rand(snap.global_v_f16, ModelConfig::kNumGlobalLayers * g_bytes, 4);
    } else {
        const size_t p_bytes = static_cast<size_t>(n_tokens) * (K >> 1);
        const size_t s_bytes = static_cast<size_t>(n_tokens) * (K >> 5) * sizeof(__half);
        fill_rand(snap.global_k_q4, ModelConfig::kNumGlobalLayers * p_bytes, 5);
        fill_rand(snap.global_k_qs, ModelConfig::kNumGlobalLayers * s_bytes, 6);
        fill_rand(snap.global_k_qo, ModelConfig::kNumGlobalLayers * s_bytes, 7);
        fill_rand(snap.global_v_q4, ModelConfig::kNumGlobalLayers * p_bytes, 8);
        fill_rand(snap.global_v_qs, ModelConfig::kNumGlobalLayers * s_bytes, 9);
        fill_rand(snap.global_v_qo, ModelConfig::kNumGlobalLayers * s_bytes, 10);
    }
    if (dflash_enabled_) {
        for (int d = 0; d < 2; ++d) {
            const size_t dkv_bytes = df_rows * plan_.df_kv_heads[d] * ModelConfig::kHeadDim * sizeof(__half);
            fill_rand(snap.df_k[d], ModelConfig::kDflashNumLayers * dkv_bytes, 11 + d * 2);
            fill_rand(snap.df_v[d], ModelConfig::kDflashNumLayers * dkv_bytes, 12 + d * 2);
        }
    }

    const double mb = static_cast<double>(snap.ram_bytes()) / (1024.0 * 1024.0);
    std::printf("[selftest-restore] N=%d K=%d snapshot=%.1f MiB ...\n", n_tokens, iters, mb);
    std::fflush(stdout);

    double sum_r = 0.0, max_r = 0.0;
    for (int i = 0; i < iters; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        if (!restore_state(snap)) {
            std::fprintf(stderr, "[selftest-restore] restore_state failed at iter %d\n", i);
            return false;
        }
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        sum_r += ms;
        if (ms > max_r) max_r = ms;
    }

    double sum_s = 0.0, max_s = 0.0;
    EngineStateSnapshot saved;
    for (int i = 0; i < iters; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        if (!save_state(saved)) {
            std::fprintf(stderr, "[selftest-restore] save_state failed at iter %d\n", i);
            return false;
        }
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        sum_s += ms;
        if (ms > max_s) max_s = ms;
    }

    const bool match = (saved.local_k == snap.local_k && saved.local_v == snap.local_v &&
                        saved.global_k_f16 == snap.global_k_f16 && saved.global_v_f16 == snap.global_v_f16 &&
                        saved.global_k_q4 == snap.global_k_q4 && saved.global_k_qs == snap.global_k_qs &&
                        saved.global_k_qo == snap.global_k_qo && saved.global_v_q4 == snap.global_v_q4 &&
                        saved.global_v_qs == snap.global_v_qs && saved.global_v_qo == snap.global_v_qo &&
                        saved.df_k[0] == snap.df_k[0] && saved.df_v[0] == snap.df_v[0] &&
                        saved.df_k[1] == snap.df_k[1] && saved.df_v[1] == snap.df_v[1]);
    std::printf("[selftest-restore] PASS=%d | restore avg=%.1f ms max=%.1f ms | save avg=%.1f ms max=%.1f ms\n",
                match ? 1 : 0, sum_r / iters, max_r, sum_s / iters, max_s);
    std::fflush(stdout);
    return match;
}

int Engine::split_bucket_for_pos(int32_t pos_start) const {
    if (pos_start < 32768)  return 0;
    if (pos_start < 131072) return 1;
    return 2;
}

void Engine::build_forward(int dev, int32_t batch, bool compute_logits, bool use_bcast_from_d1,
                           bool all_logits, bool capture_taps,
                           const std::vector<PromptImageSpan> * images, int32_t pos_start,
                           int32_t global_n_splits) {
    auto & s = sc_[dev];
    const auto & w = weights_[dev];
    const int32_t H = ModelConfig::kHiddenSize;
    const int32_t A = plan_.attn_dim(dev);
    const int32_t F = plan_.ffn_dim[dev];
    const int32_t V = plan_.vocab_dim[dev];
    const int32_t nH = plan_.attn_q_heads[dev];
    const int32_t nKV = ModelConfig::kNumKvHeads;
    const int32_t n_elems_H = batch * H;

    // 1. Token embedding (GPU 1) + optional vision embedding splice + unweighted embd_norm + broadcast to GPU 0
    if (use_bcast_from_d1) {
        if (dev == 1) {
            launch_embed_lookup_fq4(w.embd_packed, w.embd_scale, w.embd_off, nullptr, s.d_params,
                                    H, batch, s.ar_sum, s.stream);
            if (images && !images->empty()) {
                for (const auto & span : *images) {
                    const int32_t ov_beg = std::max(pos_start, span.token_offset);
                    const int32_t ov_end = std::min(pos_start + batch, span.token_offset + span.n_tokens);
                    if (ov_beg < ov_end) {
                        const int32_t cnt = ov_end - ov_beg;
                        const size_t dst_off = static_cast<size_t>(ov_beg - pos_start) * H;
                        const size_t src_off = static_cast<size_t>(ov_beg - span.token_offset) * H;
                        if (span.embd) {
                            s.stager.upload(s.stream, s.ar_sum + dst_off, span.embd->data() + src_off,
                                            static_cast<size_t>(cnt) * H * sizeof(float));
                        }
                    }
                }
            }
            launch_rmsnorm_unit(s.ar_sum, s.x_res, H, meta_.rms_eps, batch, s.stream);
            launch_bcast_send_f16(s.x_res, sc_[1].bcast_mapped, sc_[1].bcast_flag,
                                  s.d_params, 1, n_elems_H, s.ar_sync, s.stream);
        } else {
            launch_bcast_recv_f16(s.x_res, sc_[1].bcast_mapped, sc_[1].bcast_flag,
                                  sc_[dev].ar_error, s.d_params, 1, n_elems_H, s.ar_sync, s.stream);
        }
    }

    const int peer = 1 - dev;
    const bool fault_skip_ar = (dev == 1 && std::getenv("MUSE_FAULT_INJECT_AR") != nullptr &&
                                std::strcmp(std::getenv("MUSE_FAULT_INJECT_AR"), "1") == 0);
    const bool prof_prefill  = (batch > 4 && std::getenv("MUSE_PROFILE_PREFILL") != nullptr &&
                                std::strcmp(std::getenv("MUSE_PROFILE_PREFILL"), "1") == 0);
    if (prof_prefill && s.prof_ev.empty()) {
        s.prof_ev.resize(ModelConfig::kNumLayers);
        for (auto & pe : s.prof_ev) {
            HIP_CHECK(hipEventCreate(&pe.e_start));
            HIP_CHECK(hipEventCreate(&pe.e_qkv));
            HIP_CHECK(hipEventCreate(&pe.e_attn));
            HIP_CHECK(hipEventCreate(&pe.e_o));
            HIP_CHECK(hipEventCreate(&pe.e_ar1));
            HIP_CHECK(hipEventCreate(&pe.e_ffn));
            HIP_CHECK(hipEventCreate(&pe.e_ar2));
        }
    }
    uint32_t seq_off = 1;

    const char * grouped = std::getenv("MUSE_VERIFY_GROUPED");
    const bool group_verify = batch == 4 && all_logits && capture_taps &&
                              (!grouped || std::strcmp(grouped, "0") != 0);

    // 2. 52 dense transformer layers
    for (int i = 0; i < ModelConfig::kNumLayers; ++i) {
        if (capture_taps && dev == 1 && dflash_enabled_) {
            for (int ti = 0; ti < 5; ++ti) {
                if (ModelConfig::kDflashTargetLayers[ti] == i) {
                    HIP_CHECK(hipMemcpy2DAsync(
                        s.df_taps + static_cast<size_t>(ti) * H,
                        static_cast<size_t>(5 * H) * sizeof(float),
                        s.x_res,
                        static_cast<size_t>(H) * sizeof(float),
                        static_cast<size_t>(H) * sizeof(float),
                        static_cast<size_t>(batch),
                        hipMemcpyDeviceToDevice, s.stream));
                }
            }
        }
        const auto & lw = w.layers[i];
        const bool is_glob = ModelConfig::is_global_layer(i);
        const int  kv_idx  = is_glob ? ModelConfig::global_layer_idx(i) : ModelConfig::local_layer_idx(i);
        const int  kv_cap  = is_glob ? cfg_.max_ctx : ModelConfig::kLocalKvCap;

        __half *  k_f16 = is_glob ? (cfg_.kv_mode == KvCacheMode::FP16 ? s.k_global_f16[kv_idx] : nullptr) : s.k_local_f16[kv_idx];
        __half *  v_f16 = is_glob ? (cfg_.kv_mode == KvCacheMode::FP16 ? s.v_global_f16[kv_idx] : nullptr) : s.v_local_f16[kv_idx];
        uint8_t * k_q4  = (is_glob && cfg_.kv_mode == KvCacheMode::FQ4) ? s.k_global_q4[kv_idx] : nullptr;
        __half *  ks_q4 = (is_glob && cfg_.kv_mode == KvCacheMode::FQ4) ? s.k_global_qs[kv_idx] : nullptr;
        __half *  ko_q4 = (is_glob && cfg_.kv_mode == KvCacheMode::FQ4) ? s.k_global_qo[kv_idx] : nullptr;
        uint8_t * v_q4  = (is_glob && cfg_.kv_mode == KvCacheMode::FQ4) ? s.v_global_q4[kv_idx] : nullptr;
        __half *  vs_q4 = (is_glob && cfg_.kv_mode == KvCacheMode::FQ4) ? s.v_global_qs[kv_idx] : nullptr;
        __half *  vo_q4 = (is_glob && cfg_.kv_mode == KvCacheMode::FQ4) ? s.v_global_qo[kv_idx] : nullptr;

        if (prof_prefill) HIP_CHECK(hipEventRecord(s.prof_ev[i].e_start, s.stream));

        // Pre-attention RMSNorm + INT8 act quant
        launch_rmsnorm_act_i8(s.x_res, lw.attn_norm, nullptr, s.act_h, H, meta_.rms_eps, batch, s.stream);

        // Q, K, V, Gate projections
        if (group_verify) {
            launch_verify_projections(s.act_h, H,
                {lw.wq, lw.wgate, s.q_buf, s.gate_buf, A},
                {lw.wk, lw.wv, s.k_buf, s.v_buf, ModelConfig::kKvDim}, s.stream);
        } else {
            launch_fq4_gemm_f32(lw.wq,    s.act_h, s.q_buf,    A, H, batch, s.stream);
            launch_fq4_gemm_f32(lw.wk,    s.act_h, s.k_buf,    ModelConfig::kKvDim, H, batch, s.stream);
            launch_fq4_gemm_f32(lw.wv,    s.act_h, s.v_buf,    ModelConfig::kKvDim, H, batch, s.stream);
            launch_fq4_gemm_f32(lw.wgate, s.act_h, s.gate_buf, A, H, batch, s.stream);
        }

        // QK-norm + rotate_half RoPE (local only) + KV cache store
        launch_glimmer_attn_prep(s.q_buf, s.k_buf, s.v_buf, lw.attn_q_norm, lw.attn_k_norm,
                                 s.q_buf, k_f16, v_f16,
                                 k_q4, ks_q4, ko_q4, v_q4, vs_q4, vo_q4,
                                 nH, nKV, kv_cap, is_glob ? 1 : 0, cfg_.kv_mode,
                                 meta_.rms_eps, s.d_params, batch, s.stream);
        if (prof_prefill) HIP_CHECK(hipEventRecord(s.prof_ev[i].e_qkv, s.stream));

        // Gated SDPA
        constexpr int32_t kQpkvGlobal = ModelConfig::kNumAttnHeads / ModelConfig::kNumKvHeads;
        if (batch <= 4) {
            const int32_t layer_splits = is_glob ? global_n_splits : kLocalSplits;
            launch_glimmer_attn_decode_gated(s.q_buf, s.gate_buf, k_f16, v_f16,
                                             k_q4, ks_q4, ko_q4, v_q4, vs_q4, vo_q4,
                                             s.split_o, s.split_ml, s.attn_out,
                                             nH, plan_.q_head_off(dev), nKV, kQpkvGlobal, kv_cap, is_glob ? 1 : 0, cfg_.kv_mode,
                                             layer_splits, s.d_params, batch, s.stream);
        } else {
            launch_glimmer_attn_prefill_gated(s.q_buf, s.gate_buf, k_f16, v_f16,
                                              k_q4, ks_q4, ko_q4, v_q4, vs_q4, vo_q4,
                                              s.attn_out, nH, plan_.q_head_off(dev), nKV, kQpkvGlobal, kv_cap, is_glob ? 1 : 0, cfg_.kv_mode,
                                              s.d_params, batch, s.stream);
        }
        if (prof_prefill) HIP_CHECK(hipEventRecord(s.prof_ev[i].e_attn, s.stream));

        // Quantize gated attn_out -> O projection -> AllReduce sum -> Post-RMSNorm(1e-8) + residual
        launch_quantize_act_i8(s.attn_out, s.act_o, A, batch, s.stream);
        launch_fq4_gemm_f16(lw.wo, s.act_o, s.local_f16, H, A, batch, s.stream);
        if (prof_prefill) HIP_CHECK(hipEventRecord(s.prof_ev[i].e_o, s.stream));
        if (!fault_skip_ar) {
            launch_ar_post_rmsnorm_add_f16(s.x_res, s.ar_sum, s.local_f16,
                                           sc_[dev].ar_mapped_f16, sc_[peer].ar_mapped_f16,
                                           sc_[dev].ar_flag, sc_[peer].ar_flag, sc_[dev].ar_error,
                                           lw.attn_post_norm, s.d_params, seq_off,
                                           H, meta_.post_norm_eps, batch, s.ar_sync, s.stream);
        } else {
            launch_post_rmsnorm_add(s.x_res, s.ar_sum, lw.attn_post_norm, H, meta_.post_norm_eps, batch, s.stream);
        }
        seq_off++;
        if (prof_prefill) HIP_CHECK(hipEventRecord(s.prof_ev[i].e_ar1, s.stream));

        // Pre-FFN RMSNorm + SwiGLU FFN -> AllReduce sum -> Post-RMSNorm(1e-8) + residual
        launch_rmsnorm_act_i8(s.x_res, lw.ffn_norm, nullptr, s.act_h, H, meta_.rms_eps, batch, s.stream);
        if (group_verify) {
            launch_verify_projections(s.act_h, H,
                {lw.ffn_gate, lw.ffn_up, s.ffn_g_buf, s.ffn_u_buf, F}, {}, s.stream);
        } else {
            launch_fq4_gemm_f32(lw.ffn_gate, s.act_h, s.ffn_g_buf, F, H, batch, s.stream);
            launch_fq4_gemm_f32(lw.ffn_up,   s.act_h, s.ffn_u_buf, F, H, batch, s.stream);
        }
        launch_swiglu_act_i8(s.ffn_g_buf, s.ffn_u_buf, s.act_ffn, F, batch, s.stream);
        launch_fq4_gemm_f16(lw.ffn_down, s.act_ffn, s.local_f16, H, F, batch, s.stream);
        if (prof_prefill) HIP_CHECK(hipEventRecord(s.prof_ev[i].e_ffn, s.stream));
        if (!fault_skip_ar) {
            launch_ar_post_rmsnorm_add_f16(s.x_res, s.ar_sum, s.local_f16,
                                           sc_[dev].ar_mapped_f16, sc_[peer].ar_mapped_f16,
                                           sc_[dev].ar_flag, sc_[peer].ar_flag, sc_[dev].ar_error,
                                           lw.ffn_post_norm, s.d_params, seq_off,
                                           H, meta_.post_norm_eps, batch, s.ar_sync, s.stream);
        } else {
            launch_post_rmsnorm_add(s.x_res, s.ar_sum, lw.ffn_post_norm, H, meta_.post_norm_eps, batch, s.stream);
        }
        seq_off++;
        if (prof_prefill) HIP_CHECK(hipEventRecord(s.prof_ev[i].e_ar2, s.stream));
    }

    // 3. Final RMSNorm + LM Head + Logit Scale / Softcap + Argmax
    if (compute_logits) {
        if (all_logits) {
            launch_rmsnorm_act_i8(s.x_res, w.output_norm, nullptr, s.act_h, H, meta_.rms_eps, batch, s.stream);
            launch_fq4_gemm_f32(w.lm_head, s.act_h, s.logits, V, H, batch, s.stream);
            launch_logit_scale_softcap(s.logits, batch * V, meta_.logit_scale, meta_.logit_softcap, s.stream);
            launch_argmax_rows(s.logits, s.d_am_rows, V, plan_.vocab_off(dev), batch, s.stream);
            HIP_CHECK(hipMemcpyAsync(s.h_am_rows, s.d_am_rows, static_cast<size_t>(batch) * sizeof(ArgmaxResult), hipMemcpyDeviceToHost, s.stream));
        } else {
            const float * x_last = s.x_res + static_cast<size_t>(batch - 1) * H;
            launch_rmsnorm_act_i8(x_last, w.output_norm, nullptr, s.act_h, H, meta_.rms_eps, 1, s.stream);
            launch_fq4_gemm_f32(w.lm_head, s.act_h, s.logits, V, H, 1, s.stream);
            launch_logit_scale_softcap(s.logits, V, meta_.logit_scale, meta_.logit_softcap, s.stream);
            launch_argmax_f32(s.logits, s.d_am, V, plan_.vocab_off(dev), s.stream);
            HIP_CHECK(hipMemcpyAsync(s.h_am, s.d_am, sizeof(ArgmaxResult), hipMemcpyDeviceToHost, s.stream));
        }
    }
}

void Engine::capture_decode_graph() {
    // Capture one graph per depth bucket: B=4 only when DFlash-2 is enabled (graph_b1 is never launched
    // under DFlash-2), or B=1 only when DFlash-2 is disabled.
    if (!dflash_enabled_) {
        for (int d = 0; d < 2; ++d) {
            HIP_CHECK(hipSetDevice(d));
            sc_[d].h_params->tokens[0]        = 0;
            sc_[d].h_params->pos_start        = 0;
            sc_[d].h_params->batch            = 1;
            sc_[d].h_params->ar_seq_base      = ar_seq_counter_;
            sc_[d].h_params->ar_timeout_ticks = sc_[d].ar_timeout_ticks;
            HIP_CHECK(hipMemcpyAsync(sc_[d].d_params, sc_[d].h_params, sizeof(StepParams), hipMemcpyHostToDevice, sc_[d].stream));
            HIP_CHECK(hipStreamSynchronize(sc_[d].stream));
        }
        for (int b = 0; b < DevScratch::kNumSplitBuckets; ++b) {
            for (int d = 0; d < 2; ++d) {
                HIP_CHECK(hipSetDevice(d));
                HIP_CHECK(hipStreamBeginCapture(sc_[d].stream, hipStreamCaptureModeGlobal));
                build_forward(d, 1, true, true, false, false, nullptr, 0, split_buckets_[b]);
                HIP_CHECK(hipStreamEndCapture(sc_[d].stream, &sc_[d].graph_b1[b]));
                HIP_CHECK(hipGraphInstantiate(&sc_[d].graph_exec_b1[b], sc_[d].graph_b1[b], nullptr, nullptr, 0));
            }
        }
    } else {
        for (int d = 0; d < 2; ++d) {
            HIP_CHECK(hipSetDevice(d));
            for (int k = 0; k < 4; ++k) sc_[d].h_params->tokens[k] = 0;
            sc_[d].h_params->pos_start        = 0;
            sc_[d].h_params->batch            = 4;
            sc_[d].h_params->ar_seq_base      = ar_seq_counter_;
            sc_[d].h_params->ar_timeout_ticks = sc_[d].ar_timeout_ticks;
            HIP_CHECK(hipMemcpyAsync(sc_[d].d_params, sc_[d].h_params, sizeof(StepParams), hipMemcpyHostToDevice, sc_[d].stream));
            HIP_CHECK(hipStreamSynchronize(sc_[d].stream));
        }
        for (int b = 0; b < DevScratch::kNumSplitBuckets; ++b) {
            for (int d = 0; d < 2; ++d) {
                HIP_CHECK(hipSetDevice(d));
                HIP_CHECK(hipStreamBeginCapture(sc_[d].stream, hipStreamCaptureModeGlobal));
                build_forward(d, 4, true, true, true, true, nullptr, 0, split_buckets_[b]);
                HIP_CHECK(hipStreamEndCapture(sc_[d].stream, &sc_[d].graph_b4[b]));
                HIP_CHECK(hipGraphInstantiate(&sc_[d].graph_exec_b4[b], sc_[d].graph_b4[b], nullptr, nullptr, 0));
            }
        }
    }
}

void Engine::check_ar_error() {
    for (int d = 0; d < 2; ++d) {
        if (!sc_[d].ar_error) continue;
        const uint32_t seq = __atomic_load_n(sc_[d].ar_error, __ATOMIC_ACQUIRE);
        if (seq != 0) {
            std::fprintf(stderr, "AllReduce peer timeout at seq %u (GPU %d)\n", seq, d);
            std::fflush(stderr);
            std::exit(3);
        }
    }
}

void Engine::run_forward_step(const int32_t * tokens, int32_t pos_start, int32_t batch,
                              bool compute_logits, bool all_logits, bool capture_taps,
                              const std::vector<PromptImageSpan> * images, VerifyWait * wait) {
    const uint32_t seq_base = ar_seq_counter_;
    ar_seq_counter_ += 128;

    for (int d = 0; d < 2; ++d) {
        HIP_CHECK(hipSetDevice(d));
        auto & s = sc_[d];
        std::memcpy(s.h_params->tokens, tokens, static_cast<size_t>(batch) * sizeof(int32_t));
        s.h_params->pos_start        = pos_start;
        s.h_params->batch            = batch;
        s.h_params->ar_seq_base      = seq_base;
        s.h_params->ar_timeout_ticks = s.ar_timeout_ticks;
        s.h_params->ar_wait_ticks = wait ? s.ar_wait_ticks : nullptr;
        if (s.h_params->ar_wait_ticks) std::fill_n(s.ar_wait_ticks, 128, uint64_t{0});
        HIP_CHECK(hipMemcpyAsync(s.d_params, s.h_params, sizeof(StepParams), hipMemcpyHostToDevice, s.stream));
    }

    const int sb = split_bucket_for_pos(pos_start);
    const bool fault_inject = (std::getenv("MUSE_FAULT_INJECT_AR") != nullptr &&
                               std::strcmp(std::getenv("MUSE_FAULT_INJECT_AR"), "1") == 0);
    const bool has_img = (images && !images->empty());
    if (!fault_inject && !has_img && batch == 1 && compute_logits && !all_logits && !capture_taps &&
        cfg_.use_graphs && sc_[0].graph_exec_b1[sb] && sc_[1].graph_exec_b1[sb]) {
        HIP_CHECK(hipSetDevice(0));
        HIP_CHECK(hipGraphLaunch(sc_[0].graph_exec_b1[sb], sc_[0].stream));
        HIP_CHECK(hipSetDevice(1));
        HIP_CHECK(hipGraphLaunch(sc_[1].graph_exec_b1[sb], sc_[1].stream));
    } else if (!fault_inject && !has_img && batch == 4 && compute_logits && all_logits && capture_taps &&
               cfg_.use_graphs && sc_[0].graph_exec_b4[sb] && sc_[1].graph_exec_b4[sb]) {
        HIP_CHECK(hipSetDevice(0));
        HIP_CHECK(hipGraphLaunch(sc_[0].graph_exec_b4[sb], sc_[0].stream));
        HIP_CHECK(hipSetDevice(1));
        HIP_CHECK(hipGraphLaunch(sc_[1].graph_exec_b4[sb], sc_[1].stream));
    } else {
        for (int d = 0; d < 2; ++d) {
            HIP_CHECK(hipSetDevice(d));
            build_forward(d, batch, compute_logits, true, all_logits, capture_taps, images, pos_start, split_buckets_[sb]);
        }
    }

    for (int d = 0; d < 2; ++d) {
        HIP_CHECK(hipSetDevice(d));
        // Sequential host waits overlap GPU execution and are included in verify time.
        auto start = std::chrono::steady_clock::now();
        HIP_CHECK(hipStreamSynchronize(sc_[d].stream));
        if (wait) wait->host[d] += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
        auto & s = sc_[d];
        if (wait && s.ar_wait_ticks) {
            uint64_t ticks = 0;
            for (int i = 0; i < 128; ++i) ticks += s.ar_wait_ticks[i];
            // ar_timeout_ticks represents 10 seconds of the same GPU wall clock.
            wait->peer[d] += ticks * 10000.0 / s.ar_timeout_ticks;
            // Sequence 1 is the first attention reduction, then FFN, etc.
            uint64_t global_ticks = 0;
            for (int i = 0; i < ModelConfig::kNumLayers; ++i)
                if (ModelConfig::is_global_layer(i)) global_ticks += s.ar_wait_ticks[1 + 2*i];
            wait->global_attn[d] += global_ticks * 10000.0 / s.ar_timeout_ticks;
        }
        s.h_params->ar_wait_ticks = nullptr;
    }
    check_ar_error();

    if (batch > 4 && std::getenv("MUSE_PROFILE_PREFILL") != nullptr &&
        std::strcmp(std::getenv("MUSE_PROFILE_PREFILL"), "1") == 0) {
        for (int d = 0; d < 2; ++d) {
            const auto & evs = sc_[d].prof_ev;
            if (evs.size() != ModelConfig::kNumLayers) continue;
            double ms_gemm = 0, ms_attn_loc = 0, ms_attn_glob = 0, ms_ar = 0;
            for (int i = 0; i < ModelConfig::kNumLayers; ++i) {
                float t_qkv = 0, t_attn = 0, t_o = 0, t_ar1 = 0, t_ffn = 0, t_ar2 = 0;
                (void)hipEventElapsedTime(&t_qkv,  evs[i].e_start, evs[i].e_qkv);
                (void)hipEventElapsedTime(&t_attn, evs[i].e_qkv,   evs[i].e_attn);
                (void)hipEventElapsedTime(&t_o,    evs[i].e_attn,  evs[i].e_o);
                (void)hipEventElapsedTime(&t_ar1,  evs[i].e_o,     evs[i].e_ar1);
                (void)hipEventElapsedTime(&t_ffn,  evs[i].e_ar1,   evs[i].e_ffn);
                (void)hipEventElapsedTime(&t_ar2,  evs[i].e_ffn,   evs[i].e_ar2);
                ms_gemm += t_qkv + t_o + t_ffn;
                if (ModelConfig::is_global_layer(i)) ms_attn_glob += t_attn;
                else                                 ms_attn_loc  += t_attn;
                ms_ar   += t_ar1 + t_ar2;
            }
            const double tot = ms_gemm + ms_attn_loc + ms_attn_glob + ms_ar;
            std::printf("[prefill-prof GPU%d pos=%d B=%d] gemm=%.1f ms | attn_glob=%.1f ms | attn_loc=%.1f ms | ar=%.1f ms | sum=%.1f ms\n",
                        d, pos_start, batch, ms_gemm, ms_attn_glob, ms_attn_loc, ms_ar, tot);
            std::fflush(stdout);
        }
    }
}

// Capture the two independent streams together. Cross-device synchronization
// stays inside the broadcast/AR kernels. StepParams is refreshed before replay.
void Engine::dispatch_dflash(int slot, const std::function<void()> & enqueue) {
    const char * enabled = std::getenv("MUSE_DF_GRAPH");
    if (!cfg_.use_graphs || slot < 0 || slot > 4 || !enabled || std::strcmp(enabled, "1") != 0 ||
        std::getenv("MUSE_FAULT_INJECT_AR")) {
        enqueue();
        return;
    }
    if (!sc_[0].df_exec[slot]) {
        for (int d = 0; d < 2; ++d) {
            HIP_CHECK(hipSetDevice(d));
            HIP_CHECK(hipStreamBeginCapture(sc_[d].stream, hipStreamCaptureModeRelaxed));
        }
        enqueue();
        for (int d = 0; d < 2; ++d) {
            HIP_CHECK(hipSetDevice(d));
            hipGraph_t graph = nullptr;
            HIP_CHECK(hipStreamEndCapture(sc_[d].stream, &graph));
            HIP_CHECK(hipGraphInstantiate(&sc_[d].df_exec[slot], graph, nullptr, nullptr, 0));
            HIP_CHECK(hipGraphDestroy(graph));
        }
    }
    for (int d = 0; d < 2; ++d) {
        HIP_CHECK(hipSetDevice(d));
        HIP_CHECK(hipGraphLaunch(sc_[d].df_exec[slot], sc_[d].stream));
    }
}

static bool group_dflash(int batch) {
    static const bool enabled = [] {
        const char * value = std::getenv("MUSE_DF_GROUPED");
        return !value || std::strcmp(value, "0") != 0;
    }();
    return enabled && batch == 4;
}

void Engine::run_dflash_inject(int32_t pos_start, int32_t batch) {
    if (!dflash_enabled_ || batch <= 0) return;
    const int32_t H = ModelConfig::kHiddenSize;
    const uint32_t seq_base = ar_seq_counter_;
    ar_seq_counter_ += 16;

    // Project 5 concatenated target hidden states via fc [H, 5*H] on GPU 1, apply hidden_norm, broadcast to GPU 0.
    for (int d = 0; d < 2; ++d) {
        HIP_CHECK(hipSetDevice(d));
        sc_[d].h_params->pos_start        = pos_start;
        sc_[d].h_params->batch            = batch;
        sc_[d].h_params->ar_seq_base      = seq_base;
        sc_[d].h_params->ar_timeout_ticks = sc_[d].ar_timeout_ticks;
        HIP_CHECK(hipMemcpyAsync(sc_[d].d_params, sc_[d].h_params, sizeof(StepParams), hipMemcpyHostToDevice, sc_[d].stream));
    }

    dispatch_dflash(batch, [&] {
        HIP_CHECK(hipSetDevice(1));
        launch_quantize_act_i8(sc_[1].df_taps, sc_[1].df_taps_act, 5 * H, batch, sc_[1].stream);
        launch_fq4_gemm_f32(df_weights_[1].fc, sc_[1].df_taps_act, sc_[1].df_ctx_h, H, 5 * H, batch, sc_[1].stream);
        launch_rmsnorm_f32(sc_[1].df_ctx_h, df_weights_[1].hidden_norm, sc_[1].df_ctx_h, H, meta_.rms_eps, batch, sc_[1].stream);
        launch_bcast_send_f16(sc_[1].df_ctx_h, sc_[1].bcast_mapped, sc_[1].bcast_flag,
                              sc_[1].d_params, 1, batch * H, sc_[1].ar_sync, sc_[1].stream);

        HIP_CHECK(hipSetDevice(0));
        launch_bcast_recv_f16(sc_[0].df_ctx_h, sc_[1].bcast_mapped, sc_[1].bcast_flag,
                              sc_[0].ar_error, sc_[0].d_params, 1, batch * H, sc_[0].ar_sync, sc_[0].stream);

        for (int d = 0; d < 2; ++d) {
            HIP_CHECK(hipSetDevice(d));
            auto & s = sc_[d];
            const int32_t dkv = plan_.df_kv_heads[d] * ModelConfig::kHeadDim;
            launch_quantize_act_i8(s.df_ctx_h, s.act_h, H, batch, s.stream);
            for (int l = 0; l < ModelConfig::kDflashNumLayers; ++l) {
                const auto & lw = df_weights_[d].layers[l];
                if (group_dflash(batch)) {
                    launch_verify_projections(s.act_h, H,
                        {lw.wk, lw.wv, s.df_k, s.df_v, dkv}, {}, s.stream);
                } else {
                    launch_fq4_gemm_f32(lw.wk, s.act_h, s.df_k, dkv, H, batch, s.stream);
                    launch_fq4_gemm_f32(lw.wv, s.act_h, s.df_v, dkv, H, batch, s.stream);
                }
                launch_dflash2_kv_store_ring(s.df_k, s.df_v, lw.k_norm, s.df_k_ring[l], s.df_v_ring[l],
                                             plan_.df_kv_heads[d], meta_.rms_eps, s.d_params, batch, s.stream);
            }
        }
    });
    for (int d = 0; d < 2; ++d) {
        HIP_CHECK(hipSetDevice(d));
        HIP_CHECK(hipStreamSynchronize(sc_[d].stream));
    }
    check_ar_error();

    if (batch > 4 && std::getenv("MUSE_PROFILE_PREFILL") != nullptr &&
        std::strcmp(std::getenv("MUSE_PROFILE_PREFILL"), "1") == 0) {
        for (int d = 0; d < 2; ++d) {
            const auto & evs = sc_[d].prof_ev;
            if (evs.size() != ModelConfig::kNumLayers) continue;
            double ms_gemm = 0, ms_attn_loc = 0, ms_attn_glob = 0, ms_ar = 0;
            for (int i = 0; i < ModelConfig::kNumLayers; ++i) {
                float t_qkv = 0, t_attn = 0, t_o = 0, t_ar1 = 0, t_ffn = 0, t_ar2 = 0;
                (void)hipEventElapsedTime(&t_qkv,  evs[i].e_start, evs[i].e_qkv);
                (void)hipEventElapsedTime(&t_attn, evs[i].e_qkv,   evs[i].e_attn);
                (void)hipEventElapsedTime(&t_o,    evs[i].e_attn,  evs[i].e_o);
                (void)hipEventElapsedTime(&t_ar1,  evs[i].e_o,     evs[i].e_ar1);
                (void)hipEventElapsedTime(&t_ffn,  evs[i].e_ar1,   evs[i].e_ffn);
                (void)hipEventElapsedTime(&t_ar2,  evs[i].e_ffn,   evs[i].e_ar2);
                ms_gemm += t_qkv + t_o + t_ffn;
                if (ModelConfig::is_global_layer(i)) ms_attn_glob += t_attn;
                else                                 ms_attn_loc  += t_attn;
                ms_ar   += t_ar1 + t_ar2;
            }
            const double tot = ms_gemm + ms_attn_loc + ms_attn_glob + ms_ar;
            std::printf("[prefill-prof GPU%d pos=%d B=%d] gemm=%.1f ms | attn_glob=%.1f ms | attn_loc=%.1f ms | ar=%.1f ms | sum=%.1f ms\n",
                        d, pos_start, batch, ms_gemm, ms_attn_glob, ms_attn_loc, ms_ar, tot);
            std::fflush(stdout);
        }
    }
}

void Engine::run_dflash_draft(int32_t anchor_tok, int32_t pos0, int32_t n_draft, std::vector<int32_t> & out_drafts,
                              DraftProposal * proposals, double temperature, std::mt19937_64 & rng) {
    out_drafts.clear();
    if (!dflash_enabled_ || n_draft <= 0) return;
    const int32_t bs = std::min<int32_t>(ModelConfig::kDflashBlockSize, n_draft + 1);
    const int32_t H  = ModelConfig::kHiddenSize;
    const uint32_t seq_base = ar_seq_counter_;
    ar_seq_counter_ += 32;

    int32_t blk_toks[16];
    blk_toks[0] = anchor_tok;
    for (int i = 1; i < bs; ++i) blk_toks[i] = ModelConfig::kDflashMaskTokenId;

    for (int d = 0; d < 2; ++d) {
        HIP_CHECK(hipSetDevice(d));
        std::memcpy(sc_[d].h_params->tokens, blk_toks, static_cast<size_t>(bs) * sizeof(int32_t));
        sc_[d].h_params->pos_start        = pos0;
        sc_[d].h_params->batch            = bs;
        sc_[d].h_params->ar_seq_base      = seq_base;
        sc_[d].h_params->ar_timeout_ticks = sc_[d].ar_timeout_ticks;
        HIP_CHECK(hipMemcpyAsync(sc_[d].d_params, sc_[d].h_params, sizeof(StepParams), hipMemcpyHostToDevice, sc_[d].stream));
    }

    dispatch_dflash(bs == 4 ? 0 : -1, [&] {
        // 1. Target embed_tokens + embd_norm -> broadcast to GPU 0
        HIP_CHECK(hipSetDevice(1));
        launch_embed_lookup_fq4(weights_[1].embd_packed, weights_[1].embd_scale, weights_[1].embd_off,
                                nullptr, sc_[1].d_params, H, bs, sc_[1].ar_sum, sc_[1].stream);
        launch_rmsnorm_unit(sc_[1].ar_sum, sc_[1].df_x, H, meta_.rms_eps, bs, sc_[1].stream);
        launch_bcast_send_f16(sc_[1].df_x, sc_[1].bcast_mapped, sc_[1].bcast_flag,
                              sc_[1].d_params, 1, bs * H, sc_[1].ar_sync, sc_[1].stream);

        HIP_CHECK(hipSetDevice(0));
        launch_bcast_recv_f16(sc_[0].df_x, sc_[1].bcast_mapped, sc_[1].bcast_flag,
                              sc_[0].ar_error, sc_[0].d_params, 1, bs * H, sc_[0].ar_sync, sc_[0].stream);

        // 2. 5 DFlash-2 layers (5:3 KV split = 20:12 Q split, exact 62.5:37.5!)
        uint32_t seq_off = 1;
        for (int l = 0; l < ModelConfig::kDflashNumLayers; ++l) {
            const uint32_t ar_attn = seq_off++;
            const uint32_t ar_ffn  = seq_off++;
            for (int d = 0; d < 2; ++d) {
                HIP_CHECK(hipSetDevice(d));
                auto & s = sc_[d];
                const auto & lw = df_weights_[d].layers[l];
                const int peer = 1 - d;
                const int32_t kv_loc = plan_.df_kv_heads[d];
                const int32_t q_loc  = kv_loc * 4;
                const int32_t dkv    = kv_loc * ModelConfig::kHeadDim;
                const int32_t dq     = q_loc * ModelConfig::kHeadDim;
                const int32_t F      = plan_.ffn_dim[d];

                // Attn sublayer
                launch_rmsnorm_f32(s.df_x, lw.input_ln, s.norm_f32, H, meta_.rms_eps, bs, s.stream);
                launch_bf16_gemm_f32(lw.attn_conv_proj.data, s.norm_f32, s.df_conv_dyn, lw.attn_conv_proj.rows, H, bs, s.stream);
                launch_dflash2_conv(s.norm_f32, s.df_conv_dyn, lw.attn_conv_base, s.df_tmp, H, bs, 2, 16, 0, s.stream);
                launch_quantize_act_i8(s.df_tmp, s.act_h, H, bs, s.stream);
                if (group_dflash(bs)) {
                    launch_verify_projections(s.act_h, H,
                        {lw.wq, nullptr, s.df_q, nullptr, dq},
                        {lw.wk, lw.wv, s.df_k, s.df_v, dkv}, s.stream);
                } else {
                    launch_fq4_gemm_f32(lw.wq, s.act_h, s.df_q, dq, H, bs, s.stream);
                    launch_fq4_gemm_f32(lw.wk, s.act_h, s.df_k, dkv, H, bs, s.stream);
                    launch_fq4_gemm_f32(lw.wv, s.act_h, s.df_v, dkv, H, bs, s.stream);
                }
                launch_dflash2_attn_prep(s.df_q, s.df_k, s.df_v, lw.q_norm, lw.k_norm,
                                         s.df_q, s.df_k_blk, s.df_v_blk, q_loc, kv_loc, meta_.rms_eps, s.d_params, bs, s.stream);
                launch_dflash2_block_attn(s.df_q, s.df_k_ring[l], s.df_v_ring[l], s.df_k_blk, s.df_v_blk,
                                          s.df_attn_out, q_loc, kv_loc, s.d_params, bs, s.stream);
                launch_quantize_act_i8(s.df_attn_out, s.act_o, dq, bs, s.stream);
                launch_fq4_gemm_f16(lw.wo, s.act_o, s.local_f16, H, dq, bs, s.stream);
                launch_ar_sum_f16(s.ar_sum, s.local_f16, sc_[d].ar_mapped_f16, sc_[peer].ar_mapped_f16,
                                  sc_[d].ar_flag, sc_[peer].ar_flag, sc_[d].ar_error, s.d_params, ar_attn, bs * H, s.ar_sync, s.stream);
                launch_dflash2_conv(s.ar_sum, s.df_conv_dyn, lw.attn_conv_base, s.df_tmp, H, bs, 2, 16, 1, s.stream);
                launch_residual_add_f32(s.df_x, s.df_tmp, bs * H, s.stream);

                // MLP sublayer
                launch_rmsnorm_f32(s.df_x, lw.post_ln, s.norm_f32, H, meta_.rms_eps, bs, s.stream);
                launch_bf16_gemm_f32(lw.mlp_conv_proj.data, s.norm_f32, s.df_conv_dyn, lw.mlp_conv_proj.rows, H, bs, s.stream);
                launch_dflash2_conv(s.norm_f32, s.df_conv_dyn, lw.mlp_conv_base, s.df_tmp, H, bs, 2, 16, 0, s.stream);
                launch_quantize_act_i8(s.df_tmp, s.act_h, H, bs, s.stream);
                if (group_dflash(bs)) {
                    launch_verify_projections(s.act_h, H,
                        {lw.ffn_gate, lw.ffn_up, s.ffn_g_buf, s.ffn_u_buf, F}, {}, s.stream);
                } else {
                    launch_fq4_gemm_f32(lw.ffn_gate, s.act_h, s.ffn_g_buf, F, H, bs, s.stream);
                    launch_fq4_gemm_f32(lw.ffn_up,   s.act_h, s.ffn_u_buf, F, H, bs, s.stream);
                }
                launch_swiglu_act_i8(s.ffn_g_buf, s.ffn_u_buf, s.act_ffn, F, bs, s.stream);
                launch_fq4_gemm_f16(lw.ffn_down, s.act_ffn, s.local_f16, H, F, bs, s.stream);
                launch_ar_sum_f16(s.ar_sum, s.local_f16, sc_[d].ar_mapped_f16, sc_[peer].ar_mapped_f16,
                                  sc_[d].ar_flag, sc_[peer].ar_flag, sc_[d].ar_error, s.d_params, ar_ffn, bs * H, s.ar_sync, s.stream);
                launch_dflash2_conv(s.ar_sum, s.df_conv_dyn, lw.mlp_conv_base, s.df_tmp, H, bs, 2, 16, 1, s.stream);
                launch_residual_add_f32(s.df_x, s.df_tmp, bs * H, s.stream);
            }
        }

        // 3. Final norm + shared target lm_head (NO scale, NO softcap!) -> top-16 per row
        for (int d = 0; d < 2; ++d) {
            HIP_CHECK(hipSetDevice(d));
            auto & s = sc_[d];
            const int32_t V = plan_.vocab_dim[d];
            launch_rmsnorm_act_i8(s.df_x, df_weights_[d].final_norm, (d == 1 ? s.df_h_final : nullptr),
                                  s.act_h, H, meta_.rms_eps, bs, s.stream);
            launch_fq4_gemm_f32(weights_[d].lm_head, s.act_h, s.logits, V, H, bs, s.stream);
            launch_top16_rows(s.logits, s.d_top16, V, plan_.vocab_off(d), bs, s.stream);
            HIP_CHECK(hipMemcpyAsync(s.h_top16, s.d_top16, static_cast<size_t>(bs) * sizeof(Top16Row), hipMemcpyDeviceToHost, s.stream));
            if (d == 1) {
                // Compute gate = sel_hidden_proj [256, H] @ df_h_final [bs, H] on GPU 1 (16 KB D2H instead of 426 KB!)
                launch_bf16_gemm_f32(df_weights_[1].sel_hidden_proj.data, s.df_h_final, s.df_conv_dyn,
                                     df_sel_.rank, H, bs, s.stream);
                HIP_CHECK(hipMemcpyAsync(s.df_h_final_h, s.df_conv_dyn,
                                         static_cast<size_t>(bs) * df_sel_.rank * sizeof(float),
                                         hipMemcpyDeviceToHost, s.stream));
            }
        }
    });
    for (int d = 0; d < 2; ++d) {
        HIP_CHECK(hipSetDevice(d));
        HIP_CHECK(hipStreamSynchronize(sc_[d].stream));
    }
    check_ar_error();

    // 4. Host-side DFlash-2 candidate selector walk (rank=256, top_k=16)
    auto t_sel0 = std::chrono::steady_clock::now();
    auto bf16_f = [](uint16_t b) -> float {
        uint32_t u = static_cast<uint32_t>(b) << 16; float f; std::memcpy(&f, &u, 4); return f;
    };
    const int32_t R = df_sel_.rank;
    const int32_t K = df_sel_.top_k;
    int32_t prev_id = anchor_tok;
    out_drafts.reserve(bs - 1);

    std::vector<float> cond(R);
    for (int pos = 1; pos < bs; ++pos) {
        // Merge top-16 from GPU 0 and GPU 1
        struct Cand { int32_t id; float val; };
        Cand pool[32];
        for (int k = 0; k < 16; ++k) {
            pool[k]      = { sc_[0].h_top16[pos].idx[k], sc_[0].h_top16[pos].val[k] };
            pool[16 + k] = { sc_[1].h_top16[pos].idx[k], sc_[1].h_top16[pos].val[k] };
        }
        std::sort(pool, pool + 32, [](const Cand & a, const Cand & b) { return a.val > b.val; });

        // gate[pos] was already computed on GPU 1 (df_h_final_h stores [bs, R])!
        const float * gate = sc_[1].df_h_final_h + static_cast<size_t>(pos) * R;
        const uint16_t * prow = df_sel_.prev_cb_bf16.data() + static_cast<size_t>(prev_id) * R;
        for (int r = 0; r < R; ++r) cond[r] = bf16_f(prow[r]) * gate[r];

        float best_sc = -1e38f;
        int32_t best_id = pool[0].id;
        if (proposals) proposals[pos-1].entries.clear();
        for (int k = 0; k < K; ++k) {
            const int32_t cid = pool[k].id;
            const uint16_t * srow = df_sel_.next_cb_bf16.data() + static_cast<size_t>(cid) * R;
            float dot = 0.0f;
            for (int r = 0; r < R; ++r) dot += bf16_f(srow[r]) * cond[r];
            const float sc_val = pool[k].val + dot;
            if (proposals && std::isfinite(sc_val)) proposals[pos-1].entries.push_back({cid, sc_val});
            if (sc_val > best_sc) { best_sc = sc_val; best_id = cid; }
        }
        if (proposals) {
            auto & q = proposals[pos-1];
            if (q.entries.empty()) q.entries.push_back({best_id, 0});
            best_id = q.sample(temperature, rng);
        }
        out_drafts.push_back(best_id);
        prev_id = best_id;
    }
    if (std::getenv("MUSE_PROFILE_DF2")) {
        double sel_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_sel0).count();
        static double sum_sel = 0; static int cnt_sel = 0; sum_sel += sel_ms; ++cnt_sel;
        if (cnt_sel % 10 == 1) std::printf("[df2-sel %.2f ms avg=%.2f ms] ", sel_ms, sum_sel / cnt_sel);
    }
}

void Engine::build_row_dist(int32_t row_idx, float best_val, const SamplingParams & sp,
                            std::vector<SampleCand> & cands, std::vector<double> & probs) {
    cands.clear();
    probs.clear();
    if (sp.temperature <= 0.0f) return;

    const float inv_temp = 1.0f / sp.temperature;
    for (int d = 0; d < 2; ++d) {
        HIP_CHECK(hipSetDevice(d));
        const int32_t V = plan_.vocab_dim[d];
        launch_topk_filter_f32(sc_[d].logits + static_cast<size_t>(row_idx) * V, sc_[d].d_tk, V,
                               plan_.vocab_off(d), best_val, inv_temp, sp.top_k, sc_[d].stream);
        HIP_CHECK(hipMemcpyAsync(sc_[d].h_tk, sc_[d].d_tk, sizeof(TopKResult), hipMemcpyDeviceToHost, sc_[d].stream));
    }
    for (int d = 0; d < 2; ++d) {
        HIP_CHECK(hipSetDevice(d));
        HIP_CHECK(hipStreamSynchronize(sc_[d].stream));
    }

    ++sampling_steps_;
    if (sc_[0].h_tk->raw_count > kTopKCandidates || sc_[1].h_tk->raw_count > kTopKCandidates) {
        ++sampling_truncated_;
    }
    if ((sampling_steps_ % 1000) == 0 && sampling_truncated_ > 0) {
        std::printf("[sampling] shard truncated %llu of %llu steps\n",
                    static_cast<unsigned long long>(sampling_truncated_),
                    static_cast<unsigned long long>(sampling_steps_));
        std::fflush(stdout);
    }

    cands.reserve(64);
    for (int d = 0; d < 2; ++d) {
        const int cnt = std::min(sc_[d].h_tk->count, kTopKCandidates);
        for (int i = 0; i < cnt; ++i) {
            cands.push_back({ sc_[d].h_tk->indices[i], sc_[d].h_tk->values[i] });
        }
    }
    if (cands.empty()) return;

    std::sort(cands.begin(), cands.end(), [](const SampleCand & a, const SampleCand & b) { return a.val > b.val; });
    if (sp.top_k > 0 && static_cast<int32_t>(cands.size()) > sp.top_k) {
        cands.resize(sp.top_k);
    }

    probs.resize(cands.size());
    double sum = 0.0;
    const double max_v = cands[0].val;
    for (size_t i = 0; i < cands.size(); ++i) {
        probs[i] = std::exp((static_cast<double>(cands[i].val) - max_v) * static_cast<double>(inv_temp));
        sum += probs[i];
    }
    if (sp.min_p > 0.0f) {
        const double thr = static_cast<double>(sp.min_p) * probs[0];
        size_t keep = 0;
        for (size_t i = 0; i < probs.size(); ++i) {
            if (probs[i] >= thr || i == 0) ++keep; else break;
        }
        probs.resize(keep); cands.resize(keep);
        sum = 0.0; for (double p : probs) sum += p;
    }
    for (double & p : probs) p /= sum;

    if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
        double cum = 0.0;
        size_t keep = 0;
        for (size_t i = 0; i < probs.size(); ++i) {
            cum += probs[i];
            ++keep;
            if (cum >= sp.top_p) break;
        }
        probs.resize(keep); cands.resize(keep);
        sum = 0.0; for (double p : probs) sum += p;
        for (double & p : probs) p /= sum;
    }
}

int32_t Engine::sample_next_token(const SamplingParams & sp, std::mt19937_64 & rng) {
    const ArgmaxResult a0 = *sc_[0].h_am;
    const ArgmaxResult a1 = *sc_[1].h_am;
    const ArgmaxResult best = (a0.val >= a1.val) ? a0 : a1;
    if (sp.temperature <= 0.0f) return best.idx;

    std::vector<SampleCand> cands;
    std::vector<double> probs;
    build_row_dist(0, best.val, sp, cands, probs);
    if (cands.empty()) return best.idx;

    std::uniform_real_distribution<double> dist(0.0, 1.0);
    const double r = dist(rng);
    double cum = 0.0;
    for (size_t i = 0; i < probs.size(); ++i) {
        cum += probs[i];
        if (r <= cum) return cands[i].id;
    }
    return cands.back().id;
}

std::vector<int32_t> Engine::generate(const std::vector<int32_t> & prompt_ids,
                                      int32_t max_new_tokens,
                                      const SamplingParams & sp,
                                      const std::vector<int32_t> & stop_ids,
                                      const std::function<bool(int32_t)> & on_token,
                                      GenTimings & timings,
                                      const std::vector<PromptImageSpan> * images,
                                      const std::function<void()> & on_prefill_done,
                                      const std::function<bool()> & should_abort,
                                      const std::function<void()> & on_checkpoint) {
    timings = GenTimings{};
    timings.prompt_tokens = static_cast<int32_t>(prompt_ids.size());
    if (prompt_ids.empty() || max_new_tokens <= 0) return {};
    if (timings.prompt_tokens >= cfg_.max_ctx) {
        std::fprintf(stderr, "Prompt length (%d) exceeds max_ctx (%d); aborting generation to prevent KV OOB write.\n",
                     timings.prompt_tokens, cfg_.max_ctx);
        timings.stop_reason = StopReason::ContextFull;
        return {};
    }

    std::mt19937_64 rng(sp.seed ? sp.seed : static_cast<uint64_t>(std::chrono::high_resolution_clock::now().time_since_epoch().count()));

    // Prefix KV reuse (safe with SWA-2048 ring buffers AND images via ImageMark hashes):
    std::vector<ImageMark> prompt_marks;
    if (images && !images->empty()) {
        prompt_marks.reserve(images->size());
        for (const auto & sp_img : *images) {
            prompt_marks.push_back({ sp_img.token_offset, sp_img.n_tokens, sp_img.hash });
        }
    }
    const int32_t lcp = static_cast<int32_t>(safe_prefix_lcp(cached_tokens_, cached_images_, prompt_ids, prompt_marks));

    timings.cached_tokens = lcp;
    cached_tokens_.assign(prompt_ids.begin(), prompt_ids.begin() + lcp);
    cached_images_.erase(
        std::remove_if(cached_images_.begin(), cached_images_.end(),
                       [lcp](const ImageMark & m) { return m.token_offset + m.n_tokens > lcp; }),
        cached_images_.end());

    auto t_start = std::chrono::steady_clock::now();
    const bool use_df2 = dflash_enabled_;
    // Checkpoint at (total_p - 1) before evaluating the final prompt token so both exact-prompt
    // retries (>SWA-2048 ring_safe) and cold-vs-cached greedy runs hit the same final-token path.
    const int32_t total_p = static_cast<int32_t>(prompt_ids.size());
    const bool split_last_tok = (total_p > 1) && static_cast<bool>(on_prefill_done);
    const int32_t prefill_end = split_last_tok ? std::max(lcp, total_p - 1) : total_p;

    auto append_cached_marks = [&](int32_t pos, int32_t new_end) {
        for (const auto & pm : prompt_marks) {
            if (pm.token_offset + pm.n_tokens > pos && pm.token_offset + pm.n_tokens <= new_end) {
                cached_images_.push_back(pm);
            }
        }
    };

    // Reuse the server snapshot callback only at complete text chunk boundaries.
    const char * interval = std::getenv("MUSE_CACHE_INTERVAL");
    const long stride = interval ? std::strtol(interval, nullptr, 10) : 0;
    int32_t last_checkpoint = lcp;
    // Prefill remaining prompt in chunks up to cfg_.ubatch
    for (int32_t pos = lcp; pos < prefill_end; pos += cfg_.ubatch) {
        if (should_abort && should_abort()) {
            timings.stop_reason = StopReason::Aborted;
            timings.prefill_ms  = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
            timings.ttft_ms     = timings.prefill_ms;
            return {};
        }
        const int32_t chunk = std::min(cfg_.ubatch, prefill_end - pos);
        const bool is_last  = (!split_last_tok) && (pos + chunk == total_p);
        run_forward_step(prompt_ids.data() + pos, pos, chunk, is_last, false, use_df2, images);
        if (use_df2) run_dflash_inject(pos, chunk);
        cached_tokens_.insert(cached_tokens_.end(), prompt_ids.begin() + pos, prompt_ids.begin() + pos + chunk);
        append_cached_marks(pos, static_cast<int32_t>(cached_tokens_.size()));
        const int32_t end = pos + chunk;
        if (stride > 0 && on_checkpoint && split_last_tok && prompt_marks.empty() &&
            end - last_checkpoint >= stride && prefill_end - end >= cfg_.ubatch) {
            on_checkpoint();
            last_checkpoint = end;
        }
    }

    if (split_last_tok) {
        auto t_pre_ckpt = std::chrono::steady_clock::now();
        on_prefill_done();
        if (should_abort && should_abort()) {
            timings.stop_reason = StopReason::Aborted;
            timings.prefill_ms  = std::chrono::duration<double, std::milli>(t_pre_ckpt - t_start).count();
            timings.ttft_ms     = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
            return {};
        }
        auto t_last0 = std::chrono::steady_clock::now();
        run_forward_step(prompt_ids.data() + (total_p - 1), total_p - 1, 1, true, false, use_df2, images);
        if (use_df2) run_dflash_inject(total_p - 1, 1);
        cached_tokens_.push_back(prompt_ids[total_p - 1]);
        append_cached_marks(total_p - 1, static_cast<int32_t>(cached_tokens_.size()));
        auto t_prefill = std::chrono::steady_clock::now();
        timings.prefill_ms = std::chrono::duration<double, std::milli>(t_pre_ckpt - t_start).count()
                           + std::chrono::duration<double, std::milli>(t_prefill - t_last0).count();
        timings.ttft_ms    = std::chrono::duration<double, std::milli>(t_prefill - t_start).count();
    } else {
        auto t_prefill = std::chrono::steady_clock::now();
        timings.prefill_ms = std::chrono::duration<double, std::milli>(t_prefill - t_start).count();
        timings.ttft_ms    = timings.prefill_ms;
        if (on_prefill_done) {
            on_prefill_done();
        }
    }
    auto t_decode_start = std::chrono::steady_clock::now();

    std::vector<int32_t> generated;
    generated.reserve(max_new_tokens);

    int32_t next_tok = sample_next_token(sp, rng);
    if (use_df2) {
        std::vector<int32_t> drafts;
        int32_t verify_toks[16];
        DraftProposal proposals[ModelConfig::kDflashBlockSize];
        const char * setting = std::getenv("MUSE_DRAFT_TEMP");
        const double draft_temp = setting ? std::strtod(setting, nullptr) : 0;
        const bool stochastic = sp.temperature > 0 && std::isfinite(draft_temp) && draft_temp > 0;
        const bool prof = std::getenv("MUSE_PROFILE_DF2") != nullptr;
        double draft_ms=0, verify_ms=0, sample_ms=0, emit_ms=0, inject_ms=0;
        VerifyWait wait;
        int steps = 0;
        while (static_cast<int32_t>(generated.size()) < max_new_tokens) {
            if (std::find(stop_ids.begin(), stop_ids.end(), next_tok) != stop_ids.end()) {
                timings.stop_reason = StopReason::Stop;
                break;
            }
            generated.push_back(next_tok);
            if (on_token && !on_token(next_tok)) {
                timings.stop_reason = StopReason::Aborted;
                break;
            }
            if (static_cast<int32_t>(generated.size()) >= max_new_tokens) {
                timings.stop_reason = StopReason::Length;
                break;
            }
            const int32_t cur_pos = static_cast<int32_t>(cached_tokens_.size());
            const int32_t ctx_rem = cfg_.max_ctx - 1 - cur_pos;
            if (ctx_rem <= 0) {
                timings.stop_reason = StopReason::ContextFull;
                break;
            }

            const int32_t n_draft = std::min<int32_t>({ cfg_.dflash_draft,
                                                        max_new_tokens - static_cast<int32_t>(generated.size()),
                                                        ctx_rem });
            auto tp0 = std::chrono::steady_clock::now();
            run_dflash_draft(next_tok, cur_pos, n_draft, drafts, stochastic ? proposals : nullptr, draft_temp, rng);
            auto tp1 = std::chrono::steady_clock::now();
            const int32_t vlen = 1 + static_cast<int32_t>(drafts.size());
            verify_toks[0] = next_tok;
            for (int k = 0; k < static_cast<int32_t>(drafts.size()); ++k) verify_toks[1 + k] = drafts[k];

            run_forward_step(verify_toks, cur_pos, vlen, true, true, true, nullptr, prof ? &wait : nullptr);
            auto tp2 = std::chrono::steady_clock::now();
            ++timings.verify_steps;
            timings.drafted_tokens += static_cast<int32_t>(drafts.size());

            int32_t n_acc = 0;
            int32_t bonus_tok = 0;
            if (sp.temperature <= 0.0f) {
                for (int k = 0; k < vlen; ++k) {
                    const ArgmaxResult a0 = sc_[0].h_am_rows[k];
                    const ArgmaxResult a1 = sc_[1].h_am_rows[k];
                    const int32_t target_tok = (a0.val >= a1.val) ? a0.idx : a1.idx;
                    if (k < static_cast<int32_t>(drafts.size()) && target_tok == drafts[k]) {
                        ++n_acc;
                    } else {
                        bonus_tok = target_tok;
                        break;
                    }
                }
            } else {
                // A greedy proposal is a point mass. Stochastic proposals retain
                // their full selector distribution for residual sampling.
                std::vector<SampleCand> cands;
                std::vector<double> probs;
                std::uniform_real_distribution<double> udist(0.0, 1.0);
                for (int k = 0; k < vlen; ++k) {
                    const ArgmaxResult a0 = sc_[0].h_am_rows[k];
                    const ArgmaxResult a1 = sc_[1].h_am_rows[k];
                    const float   best_v  = (a0.val >= a1.val) ? a0.val : a1.val;
                    const int32_t best_id = (a0.val >= a1.val) ? a0.idx : a1.idx;
                    build_row_dist(k, best_v, sp, cands, probs);
                    if (cands.empty()) {
                        if (k < static_cast<int32_t>(drafts.size()) && best_id == drafts[k]) {
                            ++n_acc; continue;
                        }
                        bonus_tok = best_id; break;
                    }
                    if (k < static_cast<int32_t>(drafts.size())) {
                        const int32_t dk = drafts[k];
                        if (stochastic) {
                            if (proposals[k].accept(dk, cands, probs, udist(rng))) {
                                ++n_acc;
                                continue;
                            }
                        } else {
                            double p_d = 0;
                            for (size_t i = 0; i < cands.size(); ++i) {
                                if (cands[i].id == dk) { p_d = probs[i]; probs[i] = 0; break; }
                            }
                            if (p_d >= 1.0 - 1e-12 || udist(rng) < p_d) {
                                ++n_acc;
                                continue;
                            }
                        }
                        double rem = 0.0;
                        int32_t fallback_id = dk;
                        for (size_t i = 0; i < probs.size(); ++i) {
                            if (probs[i] > 0.0) { rem += probs[i]; fallback_id = cands[i].id; }
                        }
                        if (rem <= 1e-15) { bonus_tok = dk; break; }
                        const double r = udist(rng) * rem;
                        double cum = 0.0;
                        bonus_tok = fallback_id;
                        for (size_t i = 0; i < probs.size(); ++i) {
                            if (probs[i] <= 0.0) continue;
                            cum += probs[i];
                            if (r <= cum) { bonus_tok = cands[i].id; break; }
                        }
                        break;
                    } else {
                        const double r = udist(rng);
                        double cum = 0.0;
                        bonus_tok = cands.back().id;
                        for (size_t i = 0; i < probs.size(); ++i) {
                            cum += probs[i];
                            if (r <= cum) { bonus_tok = cands[i].id; break; }
                        }
                        break;
                    }
                }
            }
            auto sampled = std::chrono::steady_clock::now();
            // Emit accepted draft tokens and determine exact committed length BEFORE updating cached_tokens_ / DFlash ring,
            // so tokens after a stop token or max_new_tokens never pollute cached_tokens_ and break ring_safe.
            bool stopped = false;
            int32_t emit_acc = 0;
            for (int k = 0; k < n_acc; ++k) {
                if (static_cast<int32_t>(generated.size()) >= max_new_tokens) {
                    timings.stop_reason = StopReason::Length;
                    stopped = true;
                    break;
                }
                const int32_t dt = drafts[k];
                if (std::find(stop_ids.begin(), stop_ids.end(), dt) != stop_ids.end()) {
                    timings.stop_reason = StopReason::Stop;
                    stopped = true;
                    break;
                }
                generated.push_back(dt);
                ++emit_acc;
                if (on_token && !on_token(dt)) {
                    timings.stop_reason = StopReason::Aborted;
                    stopped = true;
                    break;
                }
            }
            if (!stopped && static_cast<int32_t>(generated.size()) >= max_new_tokens) {
                timings.stop_reason = StopReason::Length;
                stopped = true;
            }
            timings.accepted_tokens += emit_acc;
            const int32_t commit = 1 + emit_acc;
            auto emitted = std::chrono::steady_clock::now();
            run_dflash_inject(cur_pos, commit);
            auto tp3 = std::chrono::steady_clock::now();
            if (prof) {
                auto ms = [](auto dt) { return std::chrono::duration<double, std::milli>(dt).count(); };
                draft_ms += ms(tp1-tp0);
                verify_ms += ms(tp2-tp1);
                sample_ms += ms(sampled-tp2);
                emit_ms += ms(emitted-sampled);
                inject_ms += ms(tp3-emitted);
                ++steps;
            }
            for (int k = 0; k < commit; ++k) cached_tokens_.push_back(verify_toks[k]);
            if (stopped) break;
            next_tok = bonus_tok;
        }
        if (prof && steps) {
            std::fprintf(stderr, "\n[DF2 n=%d ms/step] draft=%.3f verify=%.3f sample=%.3f emit=%.3f inject=%.3f verify_host_wait0=%.3f verify_host_wait1=%.3f ar_peer0=%.3f ar_peer1=%.3f global_wait0=%.3f global_wait1=%.3f\n",
                         steps, draft_ms/steps, verify_ms/steps, sample_ms/steps, emit_ms/steps,
                         inject_ms/steps, wait.host[0]/steps, wait.host[1]/steps,
                         wait.peer[0]/steps, wait.peer[1]/steps, wait.global_attn[0]/steps, wait.global_attn[1]/steps);
        }
    } else {
        for (int32_t step = 0; step < max_new_tokens; ++step) {
            if (std::find(stop_ids.begin(), stop_ids.end(), next_tok) != stop_ids.end()) {
                timings.stop_reason = StopReason::Stop;
                break;
            }
            generated.push_back(next_tok);
            if (on_token && !on_token(next_tok)) {
                timings.stop_reason = StopReason::Aborted;
                break;
            }

            if (step + 1 >= max_new_tokens) {
                timings.stop_reason = StopReason::Length;
                break;
            }
            if (static_cast<int32_t>(cached_tokens_.size()) >= cfg_.max_ctx - 1) {
                timings.stop_reason = StopReason::ContextFull;
                break;
            }

            const int32_t cur_pos = static_cast<int32_t>(cached_tokens_.size());
            run_forward_step(&next_tok, cur_pos, 1, true);
            ++timings.verify_steps;
            cached_tokens_.push_back(next_tok);
            next_tok = sample_next_token(sp, rng);
        }
    }

    auto t_end = std::chrono::steady_clock::now();
    timings.output_tokens = static_cast<int32_t>(generated.size());
    timings.decode_ms     = std::chrono::duration<double, std::milli>(t_end - t_decode_start).count();
    return generated;
}

} // namespace museglimmer
