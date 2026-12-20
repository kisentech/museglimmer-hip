#pragma once

#include <cstdint>

namespace museglimmer {

// Compile-time constants for Muse-Glimmer-1.5-30B (muse_glimmer architecture).
struct ModelConfig {
    static constexpr int32_t kNumLayers        = 52;
    static constexpr int32_t kSwaPattern       = 4;       // [local, local, local, global] x 13
    static constexpr int32_t kNumGlobalLayers  = 13;      // 3, 7, 11, ..., 51
    static constexpr int32_t kNumLocalLayers   = 39;
    static constexpr int32_t kSlidingWindow    = 2048;
    // Extra ring-buffer slack so DFlash-2 verify (up to 16 speculative tokens) never
    // overwrites live slots inside the active 2048-token sliding window when rejected.
    static constexpr int32_t kLocalKvCap       = kSlidingWindow + 16;

    static constexpr int32_t kVocabSize        = 202048;
    static constexpr int32_t kHiddenSize       = 6656;    // 26 * 256
    static constexpr int32_t kIntermediateSize = 19968;   // 78 * 256

    static constexpr int32_t kNumAttnHeads     = 32;
    static constexpr int32_t kNumKvHeads       = 2;
    static constexpr int32_t kHeadDim          = 128;
    static constexpr int32_t kAttnDim          = kNumAttnHeads * kHeadDim; // 4096
    static constexpr int32_t kKvDim            = kNumKvHeads * kHeadDim;   // 256

    static constexpr int32_t kFq4GroupSize     = 256;     // weight group size
    static constexpr int32_t kKvQ4GroupSize    = 32;      // global KV cache group size

    static constexpr float   kRopeThetaLocal   = 500000.0f;
    static constexpr float   kPostNormEps      = 1e-8f;
    static constexpr float   kLogitSoftcap     = 20.0f;
    static constexpr float   kAttnScale        = 0.08838834764831845f; // 1 / sqrt(128)

    static constexpr int32_t kBosTokenId       = 200000;
    static constexpr int32_t kEosTokenId       = 200008;
    static constexpr int32_t kEomTokenId       = 200007;
    static constexpr int32_t kPadTokenId       = 200018;
    static constexpr int32_t kImageTokenId     = 200092;

    // DFlash-2 speculative drafter (Muse-Glimmer-1.5-30B-INT4-assistant)
    static constexpr int32_t kDflashNumLayers   = 5;
    static constexpr int32_t kDflashNumKvHeads  = 8;
    static constexpr int32_t kDflashBlockSize   = 16;
    static constexpr int32_t kDflashMaskTokenId = 201818;
    static constexpr int32_t kDflashConvKernel  = 2;
    static constexpr int32_t kDflashConvGroup   = 16;
    static constexpr int32_t kDflashSelRank     = 256;
    static constexpr int32_t kDflashSelTopK     = 16;
    static constexpr int32_t kDflashTargetLayers[5] = { 1, 13, 25, 37, 49 };

    static constexpr bool is_global_layer(int32_t layer) {
        return (layer % kSwaPattern) == (kSwaPattern - 1);
    }

    static constexpr int32_t global_layer_idx(int32_t layer) {
        return layer / kSwaPattern;
    }

    static constexpr int32_t local_layer_idx(int32_t layer) {
        return layer - (layer / kSwaPattern) - (is_global_layer(layer) ? 1 : 0);
    }
};

// Bandwidth-Intensity-Aware Asymmetric 2-GPU Tensor Parallelism (BIA-TP).
// Target hardware: GPU 0 = RX 7800 XT (~500 GB/s, 63.2%), GPU 1 = RX 9060 XT (~291 GB/s, 36.8%).
// Replicating K/V (87.2 MiB total for 52 layers) allows 20:12 Q/Gate/O split with zero KV sync!
struct TpSplitPlan {
    int32_t ffn_dim[2]       = { 12544, 7424 };     // 62.82% / 37.18% (multiples of 256)
    int32_t attn_q_heads[2]  = { 20, 12 };          // 62.50% / 37.50% (2560 / 1536, multiples of 256)
    int32_t vocab_dim[2]     = { 126976, 75072 };   // 62.84% / 37.16% (multiples of 64)
    int32_t df_kv_heads[2]   = { 5, 3 };            // 62.50% / 37.50% for DFlash-2 (8 KV heads -> 20:12 Q)
    bool    kv_replicated    = true;                // true: K,V replicated on both cards (87.2 MiB total)

    // Pre-computed derived dims
    int32_t attn_dim(int dev) const { return attn_q_heads[dev] * ModelConfig::kHeadDim; }
    int32_t q_head_off(int dev) const { return dev == 0 ? 0 : attn_q_heads[0]; }
    int32_t ffn_off(int dev) const { return dev == 0 ? 0 : ffn_dim[0]; }
    int32_t vocab_off(int dev) const { return dev == 0 ? 0 : vocab_dim[0]; }
};

enum class KvCacheMode : uint8_t {
    FP16 = 0, // 13.0 KiB/tok global (78 MiB fixed local SWA-2048)
    FQ4  = 1, // 4.06 KiB/tok global (Meta QAT fractional_q4 gs=32; local stays FP16)
};

} // namespace museglimmer
