#include "museglimmer/dflash2.hpp"

#include <cmath>
#include <cstdio>

namespace museglimmer {

namespace {

constexpr int kWaveSize = 32;

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, kWaveSize);
    return v;
}

__global__ void k_f16_mat_gemm(const __half * __restrict__ w,
                               const float * __restrict__ x,
                               float * __restrict__ y,
                               int32_t rows, int32_t cols, int32_t batch) {
    const int row  = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int bt   = blockIdx.y;
    if (row >= rows || bt >= batch) return;

    const __half * wr = w + static_cast<size_t>(row) * cols;
    const float *  xr = x + static_cast<size_t>(bt) * cols;
    float acc = 0.0f;
    for (int k = lane; k < cols; k += 32) {
        acc = fmaf(__half2float(wr[k]), xr[k], acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[static_cast<size_t>(bt) * rows + row] = acc;
}

__global__ void k_dflash2_conv(const float * __restrict__ hidden,
                               const float * __restrict__ dyn_coeff,
                               const float * __restrict__ base_kernel,
                               float * __restrict__ out,
                               int32_t hidden_size, int32_t /*block_size*/,
                               int32_t conv_kernel, int32_t conv_group, int32_t side) {
    const int t = blockIdx.y; // [0, block_size)
    const int n_groups = hidden_size / conv_group;
    const int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= hidden_size) return;

    const int g = h / conv_group;
    // base_kernel layout from safetensors: [side=2, tap=2, hidden]
    // dyn_coeff layout from linear projection: [block_size, side=2, tap=2, n_groups]
    float sum = 0.0f;
    const int n_taps = min(conv_kernel, t + 1);
    for (int tap = 0; tap < n_taps; ++tap) {
        const float bk = base_kernel[(static_cast<size_t>(side) * conv_kernel + tap) * hidden_size + h];
        const float dc = dyn_coeff[((static_cast<size_t>(t) * 2 + side) * conv_kernel + tap) * n_groups + g];
        const float x  = hidden[static_cast<size_t>(t - tap) * hidden_size + h];
        sum = fmaf(bk + dc, x, sum);
    }
    out[static_cast<size_t>(t) * hidden_size + h] = sum;
}

__global__ void k_dflash2_attn_prep(const float * __restrict__ q_in,
                                    const float * __restrict__ k_in,
                                    const float * __restrict__ v_in,
                                    const float * __restrict__ q_norm_w,
                                    const float * __restrict__ k_norm_w,
                                    float * __restrict__ q_out,
                                    __half * __restrict__ k_out,
                                    __half * __restrict__ v_out,
                                    int32_t n_head_local, int32_t n_kv_local,
                                    float eps, const StepParams * params) {
    constexpr int HD = 128;
    const int bt   = blockIdx.y;
    const int h    = blockIdx.x;
    const int lane = threadIdx.x;
    const int pos  = params->pos_start + bt;
    const int d0 = lane, d1 = lane + 32, d2 = lane + 64, d3 = lane + 96;

    const float f0 = powf(ModelConfig::kRopeThetaLocal, -static_cast<float>(2 * d0) / 128.0f);
    const float f1 = powf(ModelConfig::kRopeThetaLocal, -static_cast<float>(2 * d1) / 128.0f);
    float s0, c0, s1, c1;
    sincosf(static_cast<float>(pos) * f0, &s0, &c0);
    sincosf(static_cast<float>(pos) * f1, &s1, &c1);

    if (h < n_head_local) {
        const size_t off = (static_cast<size_t>(bt) * n_head_local + h) * HD;
        float x0 = q_in[off + d0], x1 = q_in[off + d1], x2 = q_in[off + d2], x3 = q_in[off + d3];
        const float ir = rsqrtf(warp_reduce_sum(x0*x0 + x1*x1 + x2*x2 + x3*x3) / 128.0f + eps);
        x0 *= ir * q_norm_w[d0]; x1 *= ir * q_norm_w[d1];
        x2 *= ir * q_norm_w[d2]; x3 *= ir * q_norm_w[d3];
        q_out[off + d0] = x0 * c0 - x2 * s0;
        q_out[off + d2] = x2 * c0 + x0 * s0;
        q_out[off + d1] = x1 * c1 - x3 * s1;
        q_out[off + d3] = x3 * c1 + x1 * s1;
    } else if (h < n_head_local + n_kv_local) {
        const int kv_h = h - n_head_local;
        const size_t off = (static_cast<size_t>(bt) * n_kv_local + kv_h) * HD;
        float x0 = k_in[off + d0], x1 = k_in[off + d1], x2 = k_in[off + d2], x3 = k_in[off + d3];
        const float ir = rsqrtf(warp_reduce_sum(x0*x0 + x1*x1 + x2*x2 + x3*x3) / 128.0f + eps);
        x0 *= ir * k_norm_w[d0]; x1 *= ir * k_norm_w[d1];
        x2 *= ir * k_norm_w[d2]; x3 *= ir * k_norm_w[d3];
        k_out[off + d0] = __float2half_rn(x0 * c0 - x2 * s0);
        k_out[off + d2] = __float2half_rn(x2 * c0 + x0 * s0);
        k_out[off + d1] = __float2half_rn(x1 * c1 - x3 * s1);
        k_out[off + d3] = __float2half_rn(x3 * c1 + x1 * s1);
    } else {
        const int kv_h = h - n_head_local - n_kv_local;
        const size_t off = (static_cast<size_t>(bt) * n_kv_local + kv_h) * HD;
        v_out[off + d0] = __float2half_rn(v_in[off + d0]);
        v_out[off + d1] = __float2half_rn(v_in[off + d1]);
        v_out[off + d2] = __float2half_rn(v_in[off + d2]);
        v_out[off + d3] = __float2half_rn(v_in[off + d3]);
    }
}

__global__ void k_dflash2_kv_store_ring(const float * __restrict__ k_in,
                                        const float * __restrict__ v_in,
                                        const float * __restrict__ k_norm_w,
                                        __half * __restrict__ k_ring,
                                        __half * __restrict__ v_ring,
                                        int32_t n_kv_local, float eps, const StepParams * params) {
    constexpr int HD = 128;
    const int bt   = blockIdx.y;
    const int kv_h = blockIdx.x;
    const int lane = threadIdx.x;
    const int pos  = params->pos_start + bt;
    const int slot = pos % ModelConfig::kSlidingWindow;
    const int d0 = lane, d1 = lane + 32, d2 = lane + 64, d3 = lane + 96;

    const size_t in_off  = (static_cast<size_t>(bt) * n_kv_local + kv_h) * HD;
    const size_t dst_off = (static_cast<size_t>(slot) * n_kv_local + kv_h) * HD;

    float x0 = k_in[in_off + d0], x1 = k_in[in_off + d1], x2 = k_in[in_off + d2], x3 = k_in[in_off + d3];
    const float ir = rsqrtf(warp_reduce_sum(x0*x0 + x1*x1 + x2*x2 + x3*x3) / 128.0f + eps);
    x0 *= ir * k_norm_w[d0]; x1 *= ir * k_norm_w[d1];
    x2 *= ir * k_norm_w[d2]; x3 *= ir * k_norm_w[d3];

    const float f0 = powf(ModelConfig::kRopeThetaLocal, -static_cast<float>(2 * d0) / 128.0f);
    const float f1 = powf(ModelConfig::kRopeThetaLocal, -static_cast<float>(2 * d1) / 128.0f);
    float s0, c0, s1, c1;
    sincosf(static_cast<float>(pos) * f0, &s0, &c0);
    sincosf(static_cast<float>(pos) * f1, &s1, &c1);

    k_ring[dst_off + d0] = __float2half_rn(x0 * c0 - x2 * s0);
    k_ring[dst_off + d2] = __float2half_rn(x2 * c0 + x0 * s0);
    k_ring[dst_off + d1] = __float2half_rn(x1 * c1 - x3 * s1);
    k_ring[dst_off + d3] = __float2half_rn(x3 * c1 + x1 * s1);

    v_ring[dst_off + d0] = __float2half_rn(v_in[in_off + d0]);
    v_ring[dst_off + d1] = __float2half_rn(v_in[in_off + d1]);
    v_ring[dst_off + d2] = __float2half_rn(v_in[in_off + d2]);
    v_ring[dst_off + d3] = __float2half_rn(v_in[in_off + d3]);
}

// Non-causal SWA-2048 attention for noise block [block_size=16]:
// 1 warp per (q_head, block_pos) — super fast for 5 layers!
__global__ void k_dflash2_block_attn(const float * __restrict__ q_blk,
                                     const __half * __restrict__ k_ring,
                                     const __half * __restrict__ v_ring,
                                     const __half * __restrict__ k_blk,
                                     const __half * __restrict__ v_blk,
                                     float * __restrict__ out,
                                     int32_t n_head_local, int32_t n_kv_local,
                                     const StepParams * params, int32_t block_size) {
    constexpr int   HD    = 128;
    constexpr float SCALE = ModelConfig::kAttnScale;
    constexpr float LOG2E = 1.4426950408889634f;

    const int h    = blockIdx.x;
    const int qt   = blockIdx.y; // [0, block_size)
    const int lane = threadIdx.x;
    const int kv_h = h / (n_head_local / n_kv_local); // 4 Q per KV on both GPUs (20:5 and 12:3!)
    const int d0 = lane, d1 = lane + 32, d2 = lane + 64, d3 = lane + 96;

    const size_t q_off = (static_cast<size_t>(qt) * n_head_local + h) * HD;
    const float q0 = q_blk[q_off + d0] * SCALE;
    const float q1 = q_blk[q_off + d1] * SCALE;
    const float q2 = q_blk[q_off + d2] * SCALE;
    const float q3 = q_blk[q_off + d3] * SCALE;

    float m_max = -1e30f, l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    const size_t kv_stride = static_cast<size_t>(n_kv_local) * HD;
    const int pos0 = params->pos_start;
    const int ctx_lo = max(0, (pos0 + qt) - (ModelConfig::kSlidingWindow - 1));
    // 1. Attend to cached context [ctx_lo .. pos0 - 1]
    // Overlap independent ring loads without reordering the online softmax.
#pragma unroll 8
    for (int p = ctx_lo; p < pos0; ++p) {
        const int slot = p % ModelConfig::kSlidingWindow;
        const size_t off = static_cast<size_t>(slot) * kv_stride + kv_h * HD;
        const float dot = q0 * __half2float(k_ring[off + d0]) + q1 * __half2float(k_ring[off + d1])
                        + q2 * __half2float(k_ring[off + d2]) + q3 * __half2float(k_ring[off + d3]);
        const float sc = warp_reduce_sum(dot);
        const float mn = fmaxf(m_max, sc);
        const float eo = exp2f((m_max - mn) * LOG2E);
        const float ec = exp2f((sc - mn) * LOG2E);
        a0 = fmaf(ec, __half2float(v_ring[off + d0]), a0 * eo);
        a1 = fmaf(ec, __half2float(v_ring[off + d1]), a1 * eo);
        a2 = fmaf(ec, __half2float(v_ring[off + d2]), a2 * eo);
        a3 = fmaf(ec, __half2float(v_ring[off + d3]), a3 * eo);
        l_sum = l_sum * eo + ec;
        m_max = mn;
    }
    // 2. Attend non-causally to all tokens in current noise block [0 .. block_size)
    for (int bt = 0; bt < block_size; ++bt) {
        const size_t off = static_cast<size_t>(bt) * kv_stride + kv_h * HD;
        const float dot = q0 * __half2float(k_blk[off + d0]) + q1 * __half2float(k_blk[off + d1])
                        + q2 * __half2float(k_blk[off + d2]) + q3 * __half2float(k_blk[off + d3]);
        const float sc = warp_reduce_sum(dot);
        const float mn = fmaxf(m_max, sc);
        const float eo = exp2f((m_max - mn) * LOG2E);
        const float ec = exp2f((sc - mn) * LOG2E);
        a0 = fmaf(ec, __half2float(v_blk[off + d0]), a0 * eo);
        a1 = fmaf(ec, __half2float(v_blk[off + d1]), a1 * eo);
        a2 = fmaf(ec, __half2float(v_blk[off + d2]), a2 * eo);
        a3 = fmaf(ec, __half2float(v_blk[off + d3]), a3 * eo);
        l_sum = l_sum * eo + ec;
        m_max = mn;
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    out[q_off + d0] = a0 * inv_l;
    out[q_off + d1] = a1 * inv_l;
    out[q_off + d2] = a2 * inv_l;
    out[q_off + d3] = a3 * inv_l;
}

__global__ void k_rmsnorm_f32(const float * __restrict__ x, const float * __restrict__ w,
                              float * __restrict__ y, int32_t dim, float eps) {
    __shared__ float s_red[8];
    const int bt   = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const float * xr = x + static_cast<size_t>(bt) * dim;
    float *       yr = y + static_cast<size_t>(bt) * dim;

    float ss = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) ss = fmaf(xr[i], xr[i], ss);
    ss = warp_reduce_sum(ss);
    if (lane == 0) s_red[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s_red[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) s_red[0] = rsqrtf(v / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    const float ir = s_red[0];
    for (int i = tid; i < dim; i += blockDim.x) yr[i] = xr[i] * ir * (w ? w[i] : 1.0f);
}

__global__ void k_residual_add_f32(float * __restrict__ x_res, const float * __restrict__ delta, int32_t n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x_res[i] += delta[i];
}

__global__ void k_top16_rows(const float * __restrict__ logits, Top16Row * __restrict__ out,
                             int32_t vocab_local, int32_t vocab_offset) {
    __shared__ float   s_val[8][16];
    __shared__ int32_t s_idx[8][16];
    const int row  = blockIdx.x;
    const int tid  = threadIdx.x; // 256 threads
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const float * lr = logits + static_cast<size_t>(row) * vocab_local;

    // Each thread keeps a sorted top-4; extract warp top-16 via 16 warp max reductions, then merge 8 warps.
    float   lv[4] = { -1e38f, -1e38f, -1e38f, -1e38f };
    int32_t li[4] = { 0, 0, 0, 0 };
    for (int i = tid; i < vocab_local; i += blockDim.x) {
        const float v = lr[i];
        if (v > lv[3]) {
            int p = 3;
            while (p > 0 && v > lv[p - 1]) { lv[p] = lv[p - 1]; li[p] = li[p - 1]; --p; }
            lv[p] = v; li[p] = i;
        }
    }
    // Extract top-16 from this warp via 16 warp max reductions
    int pos_t = 0;
    for (int k = 0; k < 16; ++k) {
        float   bv = (pos_t < 4) ? lv[pos_t] : -1e38f;
        int32_t bi = (pos_t < 4) ? li[pos_t] : -1;
        int     bl = lane;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_xor(bv, off, 32);
            const int32_t oi = __shfl_xor(bi, off, 32);
            const int     ol = __shfl_xor(bl, off, 32);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bl = ol; }
        }
        if (lane == 0) { s_val[wid][k] = bv; s_idx[wid][k] = bi; }
        if (lane == bl && pos_t < 4) ++pos_t;
    }
    __syncthreads();
    if (tid == 0) {
        int cur[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        for (int k = 0; k < 16; ++k) {
            float bv = -1e38f; int bw = 0; int32_t bi = 0;
            for (int w = 0; w < 8; ++w) {
                if (cur[w] < 16 && s_val[w][cur[w]] > bv) {
                    bv = s_val[w][cur[w]]; bi = s_idx[w][cur[w]]; bw = w;
                }
            }
            out[row].idx[k] = bi + vocab_offset;
            out[row].val[k] = bv;
            ++cur[bw];
        }
    }
}

__global__ void k_argmax_rows(const float * __restrict__ logits, ArgmaxResult * __restrict__ out,
                              int32_t vocab_local, int32_t vocab_offset) {
    __shared__ float   s_val[8];
    __shared__ int32_t s_idx[8];
    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const float * lr = logits + static_cast<size_t>(row) * vocab_local;

    float bv = -1e38f; int32_t bi = 0;
    for (int i = tid; i < vocab_local; i += blockDim.x) {
        const float v = lr[i];
        if (v > bv) { bv = v; bi = i; }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov = __shfl_xor(bv, off, 32);
        const int32_t oi = __shfl_xor(bi, off, 32);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { s_val[wid] = bv; s_idx[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
        bv = (lane < 8) ? s_val[lane] : -1e38f;
        bi = (lane < 8) ? s_idx[lane] : 0;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float   ov = __shfl_xor(bv, off, 32);
            const int32_t oi = __shfl_xor(bi, off, 32);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { out[row].idx = bi + vocab_offset; out[row].val = bv; }
    }
}

} // namespace

void launch_bf16_gemm_f32(const __half * w_f16, const float * x, float * y,
                          int32_t rows, int32_t cols, int32_t batch, hipStream_t stream) {
    dim3 grid((rows + 3) >> 2, batch);
    k_f16_mat_gemm<<<grid, 128, 0, stream>>>(w_f16, x, y, rows, cols, batch);
}

void launch_dflash2_conv(const float * hidden, const float * dyn_coeff, const float * base_kernel,
                         float * out, int32_t hidden_size, int32_t block_size,
                         int32_t conv_kernel, int32_t conv_group, int32_t side, hipStream_t stream) {
    dim3 grid((hidden_size + 255) >> 8, block_size);
    k_dflash2_conv<<<grid, 256, 0, stream>>>(hidden, dyn_coeff, base_kernel, out, hidden_size, block_size, conv_kernel, conv_group, side);
}

void launch_dflash2_attn_prep(const float * q_in, const float * k_in, const float * v_in,
                              const float * q_norm_w, const float * k_norm_w,
                              float * q_out, __half * k_out, __half * v_out,
                              int32_t n_head_local, int32_t n_kv_local, float eps,
                              const StepParams * params, int32_t batch, hipStream_t stream) {
    dim3 grid(n_head_local + 2 * n_kv_local, batch);
    k_dflash2_attn_prep<<<grid, 32, 0, stream>>>(q_in, k_in, v_in, q_norm_w, k_norm_w, q_out, k_out, v_out, n_head_local, n_kv_local, eps, params);
}

void launch_dflash2_kv_store_ring(const float * k_in, const float * v_in,
                                  const float * k_norm_w,
                                  __half * k_ring, __half * v_ring,
                                  int32_t n_kv_local, float eps,
                                  const StepParams * params, int32_t batch, hipStream_t stream) {
    dim3 grid(n_kv_local, batch);
    k_dflash2_kv_store_ring<<<grid, 32, 0, stream>>>(k_in, v_in, k_norm_w, k_ring, v_ring, n_kv_local, eps, params);
}

void launch_dflash2_block_attn(const float * q_blk,
                               const __half * k_ring, const __half * v_ring,
                               const __half * k_blk, const __half * v_blk,
                               float * out,
                               int32_t n_head_local, int32_t n_kv_local,
                               const StepParams * params, int32_t block_size, hipStream_t stream) {
    dim3 grid(n_head_local, block_size);
    k_dflash2_block_attn<<<grid, 32, 0, stream>>>(q_blk, k_ring, v_ring, k_blk, v_blk, out, n_head_local, n_kv_local, params, block_size);
}

void launch_rmsnorm_f32(const float * x, const float * w, float * y,
                        int32_t dim, float eps, int32_t batch, hipStream_t stream) {
    k_rmsnorm_f32<<<batch, 256, 0, stream>>>(x, w, y, dim, eps);
}

void launch_residual_add_f32(float * x_res, const float * delta, int32_t n_elems, hipStream_t stream) {
    k_residual_add_f32<<<(n_elems + 255) >> 8, 256, 0, stream>>>(x_res, delta, n_elems);
}

void launch_top16_rows(const float * logits, Top16Row * out,
                       int32_t vocab_local, int32_t vocab_offset, int32_t batch, hipStream_t stream) {
    k_top16_rows<<<batch, 256, 0, stream>>>(logits, out, vocab_local, vocab_offset);
}

void launch_argmax_rows(const float * logits, ArgmaxResult * out,
                        int32_t vocab_local, int32_t vocab_offset, int32_t batch, hipStream_t stream) {
    k_argmax_rows<<<batch, 256, 0, stream>>>(logits, out, vocab_local, vocab_offset);
}

} // namespace museglimmer
