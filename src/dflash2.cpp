#include "museglimmer/dflash2.hpp"
#include "museglimmer/hip_utils.hpp"
#include "museglimmer/safetensors.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>

namespace museglimmer {

namespace {

float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

template <typename T>
T * gpu_upload(DflashDeviceWeights & dw, const T * ptr, size_t count) {
    T * d = nullptr;
    const size_t bytes = count * sizeof(T);
    HIP_CHECK(hipSetDevice(dw.dev_id));
    HIP_CHECK(hipMalloc(&d, bytes));
    HIP_CHECK(hipMemcpy(d, ptr, bytes, hipMemcpyHostToDevice));
    dw.allocations.push_back(d);
    return d;
}

std::vector<float> load_bf16_f32(const SafetensorsModel & st, const std::string & name, int64_t exp_n, std::string & err) {
    const TensorEntry * e = st.find(name);
    if (!e) { err = "Missing DFlash2 tensor: " + name; return {}; }
    if (e->numel() != exp_n || e->dtype != TensorDtype::BF16) { err = "Bad dtype/shape for " + name; return {}; }
    const auto * p = static_cast<const uint16_t *>(st.data_ptr(*e));
    std::vector<float> out(static_cast<size_t>(exp_n));
    for (int64_t i = 0; i < exp_n; ++i) out[i] = bf16_to_f32(p[i]);
    return out;
}

Bf16Matrix upload_bf16_as_f16(DflashDeviceWeights & dw, const SafetensorsModel & st, const std::string & name, std::string & err) {
    Bf16Matrix m;
    const TensorEntry * e = st.find(name);
    if (!e || e->shape.size() != 2 || e->dtype != TensorDtype::BF16) {
        err = "Missing/bad BF16 matrix: " + name;
        return m;
    }
    m.rows = static_cast<int32_t>(e->shape[0]);
    m.cols = static_cast<int32_t>(e->shape[1]);
    const size_t n = static_cast<size_t>(m.rows) * m.cols;
    const auto * p = static_cast<const uint16_t *>(st.data_ptr(*e));
    std::vector<__half> tmp(n);
    for (size_t i = 0; i < n; ++i) tmp[i] = __float2half_rn(bf16_to_f32(p[i]));
    m.data = gpu_upload(dw, tmp.data(), n);
    return m;
}

WTileFq4 * upload_fq4(DflashDeviceWeights & dw, const SafetensorsModel & st, const std::string & prefix,
                      int64_t row_beg, int64_t out_rows, int64_t col_beg, int64_t in_cols,
                      std::vector<WTileFq4> & scratch, std::string & err) {
    const TensorEntry * ep = st.find(prefix + ".weight_packed");
    const TensorEntry * es = st.find(prefix + ".weight_scale");
    const TensorEntry * eo = st.find(prefix + ".weight_offset");
    if (!ep || !es || !eo) { err = "Missing DFlash2 fq4: " + prefix; return nullptr; }
    if (ep->dtype != TensorDtype::U8 || es->dtype != TensorDtype::F16 || eo->dtype != TensorDtype::F16) {
        err = "Unexpected DFlash2 fq4 dtype for " + prefix;
        return nullptr;
    }
    const int64_t full_k = ep->shape[1] * 2;
    repack_fq4_slice(static_cast<const uint8_t *>(st.data_ptr(*ep)),
                     static_cast<const uint16_t *>(st.data_ptr(*es)),
                     static_cast<const uint16_t *>(st.data_ptr(*eo)),
                     full_k, row_beg, out_rows, col_beg, in_cols, scratch);
    return gpu_upload(dw, scratch.data(), scratch.size());
}

} // namespace

void DflashDeviceWeights::free_all() {
    if (dev_id >= 0) (void)hipSetDevice(dev_id);
    for (void * p : allocations) {
        if (p) (void)hipFree(p);
    }
    allocations.clear();
    layers.clear();
    fc = nullptr;
    hidden_norm = nullptr;
    final_norm = nullptr;
}

bool load_dflash2_to_gpus(const std::string & assistant_dir, const TpSplitPlan & plan,
                          DflashDeviceWeights dev[2], DflashSelectorHost & sel, std::string & err) {
    SafetensorsModel st;
    if (!st.open(assistant_dir, err)) return false;

    const int32_t H = ModelConfig::kHiddenSize;
    const int32_t HD = ModelConfig::kHeadDim;
    std::vector<WTileFq4> scratch;

    dev[0].dev_id = 0;
    dev[1].dev_id = 1;
    dev[0].layers.resize(ModelConfig::kDflashNumLayers);
    dev[1].layers.resize(ModelConfig::kDflashNumLayers);

    // fc [H, 5*H] on GPU 1 (~110 MiB)
    dev[1].fc = upload_fq4(dev[1], st, "fc", 0, H, 0, 5 * H, scratch, err);
    if (!dev[1].fc) return false;

    auto hn = load_bf16_f32(st, "hidden_norm.weight", H, err);
    if (hn.empty()) return false;
    auto fn = load_bf16_f32(st, "norm.weight", H, err);
    if (fn.empty()) return false;
    for (int d = 0; d < 2; ++d) {
        dev[d].hidden_norm = gpu_upload(dev[d], hn.data(), hn.size());
        dev[d].final_norm  = gpu_upload(dev[d], fn.data(), fn.size());
    }

    // 5 draft layers split 5:3 KV heads (20:12 Q heads = 62.5:37.5 exact!) and 12544:7424 FFN
    for (int i = 0; i < ModelConfig::kDflashNumLayers; ++i) {
        const std::string p = "layers." + std::to_string(i);
        auto in_ln = load_bf16_f32(st, p + ".input_layernorm.weight", H, err);
        if (in_ln.empty()) return false;
        auto po_ln = load_bf16_f32(st, p + ".post_attention_layernorm.weight", H, err);
        if (po_ln.empty()) return false;
        auto qn = load_bf16_f32(st, p + ".self_attn.q_norm.weight", HD, err);
        if (qn.empty()) return false;
        auto kn = load_bf16_f32(st, p + ".self_attn.k_norm.weight", HD, err);
        if (kn.empty()) return false;
        auto acb = load_bf16_f32(st, p + ".attention_conv.base_kernel", 2 * 2 * H, err);
        if (acb.empty()) return false;
        auto mcb = load_bf16_f32(st, p + ".mlp_conv.base_kernel", 2 * 2 * H, err);
        if (mcb.empty()) return false;

        for (int d = 0; d < 2; ++d) {
            auto & lw = dev[d].layers[i];
            lw.input_ln = gpu_upload(dev[d], in_ln.data(), in_ln.size());
            lw.post_ln  = gpu_upload(dev[d], po_ln.data(), po_ln.size());
            lw.q_norm   = gpu_upload(dev[d], qn.data(), qn.size());
            lw.k_norm   = gpu_upload(dev[d], kn.data(), kn.size());
            lw.attn_conv_base = gpu_upload(dev[d], acb.data(), acb.size());
            lw.mlp_conv_base  = gpu_upload(dev[d], mcb.data(), mcb.size());

            lw.attn_conv_proj = upload_bf16_as_f16(dev[d], st, p + ".attention_conv.kernel_projection.weight", err);
            if (!lw.attn_conv_proj.data) return false;
            lw.mlp_conv_proj  = upload_bf16_as_f16(dev[d], st, p + ".mlp_conv.kernel_projection.weight", err);
            if (!lw.mlp_conv_proj.data) return false;

            const int32_t kv_local = plan.df_kv_heads[d];
            const int32_t kv_off   = (d == 0) ? 0 : plan.df_kv_heads[0];
            const int32_t q_local  = kv_local * 4; // 20 / 12 (GQA 4:1)
            const int32_t q_off    = kv_off * 4;   // 0 / 20
            const int32_t f_local  = plan.ffn_dim[d];
            const int32_t f_off    = plan.ffn_off(d);

            lw.wq = upload_fq4(dev[d], st, p + ".self_attn.q_proj", q_off * HD, q_local * HD, 0, H, scratch, err);
            lw.wk = upload_fq4(dev[d], st, p + ".self_attn.k_proj", kv_off * HD, kv_local * HD, 0, H, scratch, err);
            lw.wv = upload_fq4(dev[d], st, p + ".self_attn.v_proj", kv_off * HD, kv_local * HD, 0, H, scratch, err);
            lw.wo = upload_fq4(dev[d], st, p + ".self_attn.o_proj", 0, H, q_off * HD, q_local * HD, scratch, err);
            lw.ffn_gate = upload_fq4(dev[d], st, p + ".mlp.gate_proj", f_off, f_local, 0, H, scratch, err);
            lw.ffn_up   = upload_fq4(dev[d], st, p + ".mlp.up_proj",   f_off, f_local, 0, H, scratch, err);
            lw.ffn_down = upload_fq4(dev[d], st, p + ".mlp.down_proj", 0, H, f_off, f_local, scratch, err);
            if (!lw.wq || !lw.wk || !lw.wv || !lw.wo || !lw.ffn_gate || !lw.ffn_up || !lw.ffn_down) return false;
        }
    }

    // Host-side candidate selector codebooks (saves 206 MiB VRAM); hidden_proj on GPU 1 (3.4 MiB -> <0.25 ms!)
    dev[1].sel_hidden_proj = upload_bf16_as_f16(dev[1], st, "candidate_selector.hidden_projection.weight", err);
    if (!dev[1].sel_hidden_proj.data) return false;
    sel.hidden_proj.clear();

    const auto * e_prev = st.find("candidate_selector.predecessor_codebook");
    const auto * e_next = st.find("candidate_selector.successor_codebook");
    if (!e_prev || !e_next) { err = "Missing DFlash2 selector codebooks"; return false; }
    sel.prev_cb_bf16.resize(e_prev->nbytes / 2);
    sel.next_cb_bf16.resize(e_next->nbytes / 2);
    std::memcpy(sel.prev_cb_bf16.data(), st.data_ptr(*e_prev), e_prev->nbytes);
    std::memcpy(sel.next_cb_bf16.data(), st.data_ptr(*e_next), e_next->nbytes);

    st.close();
    return true;
}

} // namespace museglimmer
