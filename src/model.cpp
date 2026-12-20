#include "museglimmer/model.hpp"
#include "museglimmer/hip_utils.hpp"
#include "museglimmer/json.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <thread>

namespace museglimmer {

namespace {

float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

float fp16_to_f32(uint16_t h) {
    const uint32_t sign = (h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) u = sign;
        else {
            exp = 127 - 15 + 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x03FFu;
            u = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

uint16_t f32_to_fp16(float f) {
    __half h = __float2half_rn(f);
    uint16_t u = 0;
    std::memcpy(&u, &h, sizeof(u));
    return u;
}

bool read_file_str(const std::string & path, std::string & out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    std::ostringstream oss;
    oss << ifs.rdbuf();
    out = oss.str();
    return true;
}

template <typename T>
T * gpu_alloc_upload(DeviceWeights & dw, const T * host_ptr, size_t count) {
    T * d_ptr = nullptr;
    const size_t bytes = count * sizeof(T);
    HIP_CHECK(hipSetDevice(dw.dev_id));
    HIP_CHECK(hipMalloc(&d_ptr, bytes));
    HIP_CHECK(hipMemcpy(d_ptr, host_ptr, bytes, hipMemcpyHostToDevice));
    dw.allocations.push_back(d_ptr);
    return d_ptr;
}

std::vector<float> load_norm_vec(const SafetensorsModel & st, const std::string & name,
                                 int64_t expected_len, bool plus_one, float scale_mul,
                                 std::string & err) {
    const TensorEntry * e = st.find(name);
    if (!e) { err = "Missing norm tensor: " + name; return {}; }
    if (e->numel() != expected_len) { err = "Norm size mismatch: " + name; return {}; }
    const void * ptr = st.data_ptr(*e);
    std::vector<float> out(static_cast<size_t>(expected_len));
    if (e->dtype == TensorDtype::BF16) {
        const auto * p = static_cast<const uint16_t *>(ptr);
        for (int64_t i = 0; i < expected_len; ++i) out[i] = (bf16_to_f32(p[i]) + (plus_one ? 1.0f : 0.0f)) * scale_mul;
    } else if (e->dtype == TensorDtype::F16) {
        const auto * p = static_cast<const uint16_t *>(ptr);
        for (int64_t i = 0; i < expected_len; ++i) out[i] = (fp16_to_f32(p[i]) + (plus_one ? 1.0f : 0.0f)) * scale_mul;
    } else if (e->dtype == TensorDtype::F32) {
        const auto * p = static_cast<const float *>(ptr);
        for (int64_t i = 0; i < expected_len; ++i) out[i] = (p[i] + (plus_one ? 1.0f : 0.0f)) * scale_mul;
    } else {
        err = "Unsupported norm dtype for " + name;
        return {};
    }
    return out;
}

WTileFq4 * upload_fq4_linear(DeviceWeights & dw, const SafetensorsModel & st,
                             const std::string & prefix,
                             int64_t row_beg, int64_t out_rows,
                             int64_t col_beg, int64_t in_cols,
                             std::vector<WTileFq4> & scratch,
                             std::string & err) {
    const TensorEntry * ep = st.find(prefix + ".weight_packed");
    const TensorEntry * es = st.find(prefix + ".weight_scale");
    const TensorEntry * eo = st.find(prefix + ".weight_offset");
    if (!ep || !es || !eo) {
        err = "Missing fractional_q4 tensors for " + prefix;
        return nullptr;
    }
    if (ep->dtype != TensorDtype::U8 || es->dtype != TensorDtype::F16 || eo->dtype != TensorDtype::F16) {
        err = "Unexpected fractional_q4 dtype for " + prefix;
        return nullptr;
    }
    if (ep->shape.size() != 2 || es->shape.size() != 2 || eo->shape.size() != 2) {
        err = "Bad shape rank for " + prefix;
        return nullptr;
    }
    const int64_t full_n = ep->shape[0];
    const int64_t full_k = ep->shape[1] * 2;
    if (row_beg + out_rows > full_n || col_beg + in_cols > full_k) {
        err = "Slice out of bounds for " + prefix;
        return nullptr;
    }
    repack_fq4_slice(static_cast<const uint8_t *>(st.data_ptr(*ep)),
                     static_cast<const uint16_t *>(st.data_ptr(*es)),
                     static_cast<const uint16_t *>(st.data_ptr(*eo)),
                     full_k, row_beg, out_rows, col_beg, in_cols, scratch);
    return gpu_alloc_upload(dw, scratch.data(), scratch.size());
}

} // namespace

void DeviceWeights::free_all() {
    if (dev_id >= 0) (void)hipSetDevice(dev_id);
    for (void * p : allocations) {
        if (p) (void)hipFree(p);
    }
    allocations.clear();
    layers.clear();
    embd_packed = nullptr;
    embd_scale  = nullptr;
    embd_off    = nullptr;
    output_norm = nullptr;
    lm_head     = nullptr;
}

void repack_fq4_slice(const uint8_t * src_packed, const uint16_t * src_scale_f16, const uint16_t * src_off_f16,
                      int64_t full_k, int64_t row_beg, int64_t out_rows,
                      int64_t col_beg, int64_t in_cols,
                      std::vector<WTileFq4> & out_tiles) {
    const int64_t full_k_bytes = full_k >> 1;
    const int64_t full_groups  = full_k >> 8;
    const int64_t g_beg        = col_beg >> 8;
    const int64_t n_groups     = in_cols >> 8;
    const int64_t n_rt         = (out_rows + 15) >> 4;

    out_tiles.resize(static_cast<size_t>(n_rt) * n_groups);
    std::memset(out_tiles.data(), 0, out_tiles.size() * sizeof(WTileFq4));

    const int n_threads = std::min<int>(6, std::max<int>(1, static_cast<int>(n_rt)));
    auto worker = [&](int tid) {
        for (int64_t rt = tid; rt < n_rt; rt += n_threads) {
            const int64_t rows_here = std::min<int64_t>(16, out_rows - rt * 16);
            for (int64_t g = 0; g < n_groups; ++g) {
                WTileFq4 & tile = out_tiles[static_cast<size_t>(rt) * n_groups + g];
                const int64_t src_g = g_beg + g;
                for (int64_t r = 0; r < rows_here; ++r) {
                    const int64_t src_r = row_beg + rt * 16 + r;
                    uint16_t d_u = src_scale_f16[src_r * full_groups + src_g];
                    uint16_t o_u = src_off_f16[src_r * full_groups + src_g];
                    std::memcpy(&tile.d[r], &d_u, 2);
                    std::memcpy(&tile.off[r], &o_u, 2);

                    const uint8_t * srow = src_packed + src_r * full_k_bytes + src_g * 128;
                    // Unpack HF (low=even, high=odd) into planar-per-32-col (low=j, high=j+16)
                    for (int s = 0; s < 8; ++s) {
                        const uint8_t * sb = srow + s * 16;
                        uint8_t q[32];
                        for (int b = 0; b < 16; ++b) {
                            q[b * 2 + 0] = sb[b] & 0x0Fu;
                            q[b * 2 + 1] = sb[b] >> 4;
                        }
                        uint8_t * dst = tile.qlh[s][r];
                        for (int j = 0; j < 16; ++j) {
                            dst[j] = static_cast<uint8_t>(q[j] | (q[j + 16] << 4));
                        }
                    }
                }
            }
        }
    };

    if (n_threads <= 1) {
        worker(0);
    } else {
        std::vector<std::thread> ts;
        ts.reserve(n_threads);
        for (int t = 0; t < n_threads; ++t) ts.emplace_back(worker, t);
        for (auto & th : ts) th.join();
    }
}

bool load_runtime_meta(const std::string & model_dir, RuntimeMeta & meta, std::string & err) {
    std::string text;
    if (!read_file_str(model_dir + "/config.json", text)) {
        err = "Failed to read config.json in " + model_dir;
        return false;
    }
    Json root;
    if (!Json::parse(text, root) || !root.is_object()) {
        err = "Failed to parse config.json";
        return false;
    }
    const Json * tc = root.find("text_config");
    if (!tc || !tc->is_object()) tc = &root;

    auto check_const = [&](const char * key, int64_t expected) -> bool {
        if (auto * j = tc->find(key); j && j->is_number()) {
            const int64_t got = j->as_int(-1);
            if (got != expected) {
                err = std::string("config.json mismatch for ") + key +
                      ": got " + std::to_string(got) + ", expected " + std::to_string(expected);
                return false;
            }
        }
        return true;
    };
    if (!check_const("num_hidden_layers", ModelConfig::kNumLayers) ||
        !check_const("hidden_size", ModelConfig::kHiddenSize) ||
        !check_const("intermediate_size", ModelConfig::kIntermediateSize) ||
        !check_const("num_attention_heads", ModelConfig::kNumAttnHeads) ||
        !check_const("num_key_value_heads", ModelConfig::kNumKvHeads) ||
        !check_const("head_dim", ModelConfig::kHeadDim) ||
        !check_const("vocab_size", ModelConfig::kVocabSize) ||
        !check_const("sliding_window", ModelConfig::kSlidingWindow)) {
        return false;
    }

    if (auto * j = tc->find("rms_norm_eps")) meta.rms_eps = static_cast<float>(j->as_number(meta.rms_eps));
    if (auto * j = tc->find("post_norm_eps")) meta.post_norm_eps = static_cast<float>(j->as_number(meta.post_norm_eps));
    if (auto * rp = tc->find("rope_parameters"); rp && rp->is_object()) {
        if (auto * rt = rp->find("rope_theta")) meta.rope_theta_local = static_cast<float>(rt->as_number(meta.rope_theta_local));
    }
    if (auto * j = tc->find("final_logit_softcapping")) meta.logit_softcap = static_cast<float>(j->as_number(meta.logit_softcap));
    if (auto * j = tc->find("qk_scale_factor")) meta.qk_scale_fac = static_cast<float>(j->as_number(1.0));
    if (auto * j = tc->find("output_multiplier")) {
        meta.logit_scale    = static_cast<float>(j->as_number(1.0));
        meta.has_output_mul = true;
    } else if (auto * j2 = tc->find("logit_scale")) {
        meta.logit_scale    = static_cast<float>(j2->as_number(1.0));
        meta.has_output_mul = true;
    } else {
        meta.logit_scale    = 1.0f;
    }

    (void)f32_to_fp16;
    return true;
}

bool load_model_to_gpus(const SafetensorsModel & st, const TpSplitPlan & plan,
                        const RuntimeMeta & meta, DeviceWeights dev[2], std::string & err) {
    dev[0].dev_id = 0;
    dev[1].dev_id = 1;
    dev[0].layers.resize(ModelConfig::kNumLayers);
    dev[1].layers.resize(ModelConfig::kNumLayers);

    // 1. Upload raw fractional_q4 embed_tokens onto GPU 1 (keeps GPU 0 lighter for 62.5% TP)
    {
        const std::string epref = "model.language_model.embed_tokens";
        const auto * ep = st.find(epref + ".weight_packed");
        const auto * es = st.find(epref + ".weight_scale");
        const auto * eo = st.find(epref + ".weight_offset");
        if (!ep || !es || !eo) { err = "Missing embed_tokens fractional_q4 tensors"; return false; }
        if (ep->dtype != TensorDtype::U8 || es->dtype != TensorDtype::F16 || eo->dtype != TensorDtype::F16) {
            err = "Unexpected embed_tokens fractional_q4 dtype";
            return false;
        }
        dev[1].embd_packed = gpu_alloc_upload(dev[1], static_cast<const uint8_t *>(st.data_ptr(*ep)), ep->nbytes);
        dev[1].embd_scale  = gpu_alloc_upload(dev[1], static_cast<const __half *>(st.data_ptr(*es)), es->nbytes / 2);
        dev[1].embd_off    = gpu_alloc_upload(dev[1], static_cast<const __half *>(st.data_ptr(*eo)), eo->nbytes / 2);
    }

    // 2. Output norm (replicated on both GPUs; final norm does NOT use +1 shift!)
    {
        auto on = load_norm_vec(st, "model.language_model.norm.weight", ModelConfig::kHiddenSize,
                                false, 1.0f, err);
        if (on.empty()) return false;
        dev[0].output_norm = gpu_alloc_upload(dev[0], on.data(), on.size());
        dev[1].output_norm = gpu_alloc_upload(dev[1], on.data(), on.size());
    }

    // 3. Asymmetric LM Head
    std::vector<WTileFq4> scratch;
    for (int d = 0; d < 2; ++d) {
        dev[d].lm_head = upload_fq4_linear(dev[d], st, "lm_head",
                                           plan.vocab_off(d), plan.vocab_dim[d],
                                           0, ModelConfig::kHiddenSize, scratch, err);
        if (!dev[d].lm_head) return false;
    }

    // QK-norm vectors (synthesized just like llama.cpp convert_hf_to_gguf:
    //   q_norm = qk_scale_factor across head_dim, k_norm = ones)
    std::vector<float> qn_vec(ModelConfig::kHeadDim, meta.qk_scale_fac);
    std::vector<float> kn_vec(ModelConfig::kHeadDim, 1.0f);

    // 4. All 52 dense transformer layers
    for (int i = 0; i < ModelConfig::kNumLayers; ++i) {
        const std::string p = "model.language_model.layers." + std::to_string(i);

        auto an = load_norm_vec(st, p + ".input_layernorm.weight", ModelConfig::kHiddenSize, meta.norm_plus_one, 1.0f, err);
        if (an.empty()) return false;
        auto apn = load_norm_vec(st, p + ".post_attention_layernorm.weight", ModelConfig::kHiddenSize, meta.norm_plus_one, 1.0f, err);
        if (apn.empty()) return false;
        auto fn = load_norm_vec(st, p + ".pre_feedforward_layernorm.weight", ModelConfig::kHiddenSize, meta.norm_plus_one, 1.0f, err);
        if (fn.empty()) return false;
        auto fpn = load_norm_vec(st, p + ".post_feedforward_layernorm.weight", ModelConfig::kHiddenSize, meta.norm_plus_one, 1.0f, err);
        if (fpn.empty()) return false;

        // Check if checkpoint also contains explicit q_norm / k_norm weights (fallback otherwise)
        std::vector<float> qn = qn_vec, kn = kn_vec;
        if (st.find(p + ".self_attn.q_norm.weight")) {
            qn = load_norm_vec(st, p + ".self_attn.q_norm.weight", ModelConfig::kHeadDim, meta.norm_plus_one, meta.qk_scale_fac, err);
            if (qn.empty()) return false;
        }
        if (st.find(p + ".self_attn.k_norm.weight")) {
            kn = load_norm_vec(st, p + ".self_attn.k_norm.weight", ModelConfig::kHeadDim, meta.norm_plus_one, 1.0f, err);
            if (kn.empty()) return false;
        }

        for (int d = 0; d < 2; ++d) {
            auto & lw = dev[d].layers[i];
            lw.attn_norm      = gpu_alloc_upload(dev[d], an.data(), an.size());
            lw.attn_post_norm = gpu_alloc_upload(dev[d], apn.data(), apn.size());
            lw.ffn_norm       = gpu_alloc_upload(dev[d], fn.data(), fn.size());
            lw.ffn_post_norm  = gpu_alloc_upload(dev[d], fpn.data(), fpn.size());
            lw.attn_q_norm    = gpu_alloc_upload(dev[d], qn.data(), qn.size());
            lw.attn_k_norm    = gpu_alloc_upload(dev[d], kn.data(), kn.size());

            const int64_t q_off = plan.q_head_off(d) * ModelConfig::kHeadDim;
            const int64_t q_dim = plan.attn_dim(d);
            const int64_t f_off = plan.ffn_off(d);
            const int64_t f_dim = plan.ffn_dim[d];

            lw.wq = upload_fq4_linear(dev[d], st, p + ".self_attn.q_proj", q_off, q_dim, 0, ModelConfig::kHiddenSize, scratch, err);
            if (!lw.wq) return false;
            lw.wk = upload_fq4_linear(dev[d], st, p + ".self_attn.k_proj", 0, ModelConfig::kKvDim, 0, ModelConfig::kHiddenSize, scratch, err);
            if (!lw.wk) return false;
            lw.wv = upload_fq4_linear(dev[d], st, p + ".self_attn.v_proj", 0, ModelConfig::kKvDim, 0, ModelConfig::kHiddenSize, scratch, err);
            if (!lw.wv) return false;
            lw.wgate = upload_fq4_linear(dev[d], st, p + ".self_attn.gate_proj", q_off, q_dim, 0, ModelConfig::kHiddenSize, scratch, err);
            if (!lw.wgate) return false;
            lw.wo = upload_fq4_linear(dev[d], st, p + ".self_attn.o_proj", 0, ModelConfig::kHiddenSize, q_off, q_dim, scratch, err);
            if (!lw.wo) return false;

            lw.ffn_gate = upload_fq4_linear(dev[d], st, p + ".mlp.gate_proj", f_off, f_dim, 0, ModelConfig::kHiddenSize, scratch, err);
            if (!lw.ffn_gate) return false;
            lw.ffn_up = upload_fq4_linear(dev[d], st, p + ".mlp.up_proj", f_off, f_dim, 0, ModelConfig::kHiddenSize, scratch, err);
            if (!lw.ffn_up) return false;
            lw.ffn_down = upload_fq4_linear(dev[d], st, p + ".mlp.down_proj", 0, ModelConfig::kHiddenSize, f_off, f_dim, scratch, err);
            if (!lw.ffn_down) return false;
        }

        if ((i + 1) % 13 == 0) {
            std::printf("  loaded %d / %d layers (BIA-TP %d:%d FFN, %d:%d Q)\n",
                        i + 1, ModelConfig::kNumLayers,
                        plan.ffn_dim[0], plan.ffn_dim[1],
                        plan.attn_q_heads[0], plan.attn_q_heads[1]);
        }
    }

    return true;
}

} // namespace museglimmer
