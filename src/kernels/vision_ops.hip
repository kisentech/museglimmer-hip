#include "museglimmer/vision.hpp"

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

using f32x8_t = float __attribute__((ext_vector_type(8)));
#if defined(__gfx1200__) || defined(__gfx1201__)
using f16x8_t = _Float16 __attribute__((ext_vector_type(8)));
__device__ __forceinline__ int wmma_row(int lane, int l) { return (lane >> 4) * 8 + l; }
__device__ __forceinline__ f32x8_t wmma_f16_16x16x16(f16x8_t a, f16x8_t b, f32x8_t c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
}
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__)
using f16x16_t = _Float16 __attribute__((ext_vector_type(16)));
__device__ __forceinline__ int wmma_row(int lane, int l) { return (lane >> 4) + 2 * l; }
__device__ __forceinline__ f32x8_t wmma_f16_16x16x16(f16x16_t a, f16x16_t b, f32x8_t c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}
#else
using f16x16_t = _Float16 __attribute__((ext_vector_type(16)));
__device__ __forceinline__ int wmma_row(int, int) { return 0; }
__device__ __forceinline__ f32x8_t wmma_f16_16x16x16(f16x16_t, f16x16_t, f32x8_t c) { return c; }
#endif

// Q4_1 dequant (gs=32, low nibble even col, high nibble odd col): w = q * scale + min
__global__ void k_dequant_q4_1_to_f16(const uint8_t * __restrict__ packed,
                                      const __half * __restrict__ scale,
                                      const __half * __restrict__ min_val,
                                      __half * __restrict__ out_f16,
                                      int32_t rows, int32_t cols) {
    const int64_t g_total = static_cast<int64_t>(rows) * (cols >> 5);
    const int64_t g = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g >= g_total) return;

    const float sc = __half2float(scale[g]);
    const float mn = __half2float(min_val[g]);
    const uint8_t * src = packed + g * 16;
    __half * dst = out_f16 + g * 32;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const uint8_t b = src[i];
        dst[2 * i + 0] = __float2half_rn(static_cast<float>(b & 0x0F) * sc + mn);
        dst[2 * i + 1] = __float2half_rn(static_cast<float>(b >> 4) * sc + mn);
    }
}

// Q8_0 symmetric dequant (gs=32): w = q * scale
__global__ void k_dequant_q8_0_to_f16(const int8_t * __restrict__ weight,
                                      const __half * __restrict__ scale,
                                      __half * __restrict__ out_f16,
                                      int32_t rows, int32_t cols) {
    const int64_t g_total = static_cast<int64_t>(rows) * (cols >> 5);
    const int64_t g = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g >= g_total) return;

    const float sc = __half2float(scale[g]);
    const int8_t * src = weight + g * 32;
    __half * dst = out_f16 + g * 32;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        dst[i] = __float2half_rn(static_cast<float>(src[i]) * sc);
    }
}

__global__ void k_f32_to_f16(const float * __restrict__ in, __half * __restrict__ out, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half_rn(in[i]);
}

// Tiled 16x16x16 FP16 WMMA GEMM: C[M, N] = A[M, K] @ B[N, K]^T + bias[N]
// Block tile: BM=64, BN=64, BK=16; 4 waves (128 threads), each wave handles 32x32 (2x2 WMMA tiles).
__global__ void k_vit_gemm_f16_wmma(const __half * __restrict__ a_f16,
                                    const __half * __restrict__ b_f16,
                                    const float * __restrict__ bias,
                                    float * __restrict__ c_f32,
                                    int32_t M, int32_t N, int32_t K) {
    constexpr int BM = 64, BN = 64, BK = 16;
    __shared__ _Float16 sA[BM][BK + 8];
    __shared__ _Float16 sB[BN][BK + 8];

    const int m0   = blockIdx.y * BM;
    const int n0   = blockIdx.x * BN;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;   // 0..3
    const int wy   = wid >> 1;   // 0..1
    const int wx   = wid & 1;    // 0..1
    const int lane = tid & 31;
    const int r    = lane & 15;
    [[maybe_unused]] const int kh = lane >> 4;

    f32x8_t acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
            acc[i][j] = { 0, 0, 0, 0, 0, 0, 0, 0 };

    for (int k0 = 0; k0 < K; k0 += BK) {
        // Load A tile [64, 16] and B tile [64, 16] (1024 elems each, 128 threads -> 8 elems each)
#pragma unroll
        for (int i = tid; i < BM * BK; i += 128) {
            const int mr = i >> 4;
            const int kk = i & 15;
            const int gm = m0 + mr;
            sA[mr][kk] = (gm < M && (k0 + kk) < K)
                             ? static_cast<_Float16>(__half2float(a_f16[static_cast<size_t>(gm) * K + k0 + kk]))
                             : static_cast<_Float16>(0.0f);
        }
#pragma unroll
        for (int i = tid; i < BN * BK; i += 128) {
            const int nr = i >> 4;
            const int kk = i & 15;
            const int gn = n0 + nr;
            sB[nr][kk] = (gn < N && (k0 + kk) < K)
                             ? static_cast<_Float16>(__half2float(b_f16[static_cast<size_t>(gn) * K + k0 + kk]))
                             : static_cast<_Float16>(0.0f);
        }
        __syncthreads();

#if defined(__gfx1200__) || defined(__gfx1201__)
        f16x8_t af[2], bf[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int mr = wy * 32 + i * 16 + r;
            const int kk0 = kh * 8;
            for (int l = 0; l < 8; ++l) af[i][l] = sA[mr][kk0 + l];
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int nr = wx * 32 + j * 16 + r;
            const int kk0 = kh * 8;
            for (int l = 0; l < 8; ++l) bf[j][l] = sB[nr][kk0 + l];
        }
#else
        f16x16_t af[2], bf[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int mr = wy * 32 + i * 16 + r;
            for (int l = 0; l < 16; ++l) af[i][l] = sA[mr][l];
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int nr = wx * 32 + j * 16 + r;
            for (int l = 0; l < 16; ++l) bf[j][l] = sB[nr][l];
        }
#endif
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int j = 0; j < 2; ++j)
                acc[i][j] = wmma_f16_16x16x16(bf[j], af[i], acc[i][j]);
        // Wait: double-check operand order!
        // In wmma_f16_16x16x16(A_frag, B_frag, C_frag):
        //   out[r_c][col_c] = sum_k A[r_c][k] * B[col_c][k], where col_c = lane & 15, r_c = wmma_row(lane, l).
        // Passing (bf[j], af[i]) computes C[n][m] with col=m (r), row=n (wmma_row)!
        // Let's write out[m][n] cleanly below matching that exact mapping!
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int gm = m0 + wy * 32 + i * 16 + r;
        if (gm >= M) continue;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int gn = n0 + wx * 32 + j * 16 + wmma_row(lane, l);
                if (gn < N) {
                    const float bv = bias ? bias[gn] : 0.0f;
                    c_f32[static_cast<size_t>(gm) * N + gn] = acc[i][j][l] + bv;
                }
            }
        }
    }
}

__global__ void k_vit_layernorm(const float * __restrict__ x,
                                const float * __restrict__ w,
                                const float * __restrict__ b,
                                float * __restrict__ y,
                                int32_t dim, float eps) {
    __shared__ float s_sum[8];
    __shared__ float s_sq[8];
    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const float * xr = x + static_cast<size_t>(row) * dim;
    float *       yr = y + static_cast<size_t>(row) * dim;

    float sum = 0.0f, sq = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        const float v = xr[i];
        sum += v;
        sq  = fmaf(v, v, sq);
    }
    sum = warp_reduce_sum(sum);
    sq  = warp_reduce_sum(sq);
    if (lane == 0) { s_sum[wid] = sum; s_sq[wid] = sq; }
    __syncthreads();
    if (wid == 0) {
        float vs = (lane < 8) ? s_sum[lane] : 0.0f;
        float vq = (lane < 8) ? s_sq[lane] : 0.0f;
        vs = warp_reduce_sum(vs);
        vq = warp_reduce_sum(vq);
        if (lane == 0) {
            const float inv_n = 1.0f / static_cast<float>(dim);
            const float mean  = vs * inv_n;
            const float var   = fmaxf(vq * inv_n - mean * mean, 0.0f);
            s_sum[0] = mean;
            s_sq[0]  = rsqrtf(var + eps);
        }
    }
    __syncthreads();
    const float mean = s_sum[0];
    const float ir   = s_sq[0];
    for (int i = tid; i < dim; i += blockDim.x) {
        yr[i] = (xr[i] - mean) * ir * w[i] + b[i];
    }
}

// Exact HF 2D RoPE verified against llama.cpp/conversion/muse_glimmer.py `_unpermute_for_rope`:
// Raw HF head vector [96] layout is [w0..w23, h0..h23, w24..w47, h24..h47].
//   d in [0, 24): pair (d,      d + 48) rotates by pos_w * theta^(-2d / 48)
//   d in [0, 24): pair (24 + d, 72 + d) rotates by pos_h * theta^(-2d / 48)
__global__ void k_vit_rope_2d_hf(float * __restrict__ q, float * __restrict__ k,
                                 const int32_t * __restrict__ pos_w,
                                 const int32_t * __restrict__ pos_h,
                                 int32_t n_heads, int32_t head_dim, float theta) {
    const int h   = blockIdx.x;
    const int tok = blockIdx.y;
    const int d   = threadIdx.x; // [0, head_dim/4) = [0, 24)
    const int qd  = head_dim >> 2;
    const int hd  = head_dim >> 1;
    if (d >= qd) return;

    const float inv_freq = powf(theta, -static_cast<float>(2 * d) / static_cast<float>(hd));
    const float pw = static_cast<float>(pos_w[tok]);
    const float ph = static_cast<float>(pos_h[tok]);
    float sw, cw, sh, ch;
    sincosf(pw * inv_freq, &sw, &cw);
    sincosf(ph * inv_freq, &sh, &ch);

    const size_t off = (static_cast<size_t>(tok) * n_heads + h) * head_dim;

    auto rot = [&](float * base) {
        const float wx0 = base[d],      wx1 = base[d + hd];
        const float hx0 = base[qd + d], hx1 = base[qd + d + hd];
        base[d]           = wx0 * cw - wx1 * sw;
        base[d + hd]      = wx1 * cw + wx0 * sw;
        base[qd + d]      = hx0 * ch - hx1 * sh;
        base[qd + d + hd] = hx1 * ch + hx0 * sh;
    };
    rot(q + off);
    rot(k + off);
}

// Exact online-softmax Vision Attention for head_dim=96 (3 dims per lane in wave32).
// Zero N x N mask VRAM: window layers attend strictly to [win_off[qt], win_end[qt]).
__global__ void k_vit_attention_hd96(const float * __restrict__ q,
                                     const float * __restrict__ k,
                                     const float * __restrict__ v,
                                     const int32_t * __restrict__ win_off,
                                     const int32_t * __restrict__ win_end,
                                     float * __restrict__ out,
                                     int32_t M, int32_t n_heads, int32_t is_global) {
    constexpr int HD = 96;
    constexpr float SCALE = 0.10206207261596575f; // 1 / sqrt(96)
    constexpr float LOG2E = 1.4426950408889634f;

    const int qt   = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int h    = blockIdx.y;
    const int lane = threadIdx.x & 31;
    if (qt >= M) return;

    const int t_beg = is_global ? 0 : win_off[qt];
    const int t_end = is_global ? M : win_end[qt];

    const int d0 = lane, d1 = lane + 32, d2 = lane + 64;
    const size_t stride = static_cast<size_t>(n_heads) * HD;
    const size_t q_off  = static_cast<size_t>(qt) * stride + h * HD;

    const float q0 = q[q_off + d0] * SCALE;
    const float q1 = q[q_off + d1] * SCALE;
    const float q2 = q[q_off + d2] * SCALE;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;

    for (int kt = t_beg; kt < t_end; ++kt) {
        const size_t koff = static_cast<size_t>(kt) * stride + h * HD;
        const float dot = q0 * k[koff + d0] + q1 * k[koff + d1] + q2 * k[koff + d2];
        const float sc  = warp_reduce_sum(dot);
        const float mn  = fmaxf(m_max, sc);
        const float eo  = exp2f((m_max - mn) * LOG2E);
        const float ec  = exp2f((sc - mn) * LOG2E);
        a0 = fmaf(ec, v[koff + d0], a0 * eo);
        a1 = fmaf(ec, v[koff + d1], a1 * eo);
        a2 = fmaf(ec, v[koff + d2], a2 * eo);
        l_sum = l_sum * eo + ec;
        m_max = mn;
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    out[q_off + d0] = a0 * inv_l;
    out[q_off + d1] = a1 * inv_l;
    out[q_off + d2] = a2 * inv_l;
}

__global__ void k_vit_gelu_erf(float * __restrict__ x, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const float v = x[i];
        x[i] = 0.5f * v * (1.0f + erff(v * 0.70710678118654752440f));
    }
}

__global__ void k_vit_add_inplace(float * __restrict__ dst, const float * __restrict__ src, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void k_vit_gather_rows(const float * __restrict__ src, const int32_t * __restrict__ perm,
                                  float * __restrict__ dst, int32_t dim) {
    const int row = blockIdx.x;
    const int srow = perm[row];
    const float * sr = src + static_cast<size_t>(srow) * dim;
    float *       dr = dst + static_cast<size_t>(row) * dim;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) dr[i] = sr[i];
}

// Channel-outer, spatial-inner pixel shuffle: dst[o, c*(ds*ds)+s] = src[ds_perm[o*(ds*ds)+s], c]
__global__ void k_vit_pixel_shuffle(const float * __restrict__ src, const int32_t * __restrict__ ds_perm,
                                    float * __restrict__ dst, int32_t dim, int32_t ds2) {
    const int o = blockIdx.x;
    const int base_p = o * ds2;
    float * dr = dst + static_cast<size_t>(o) * dim * ds2;
    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        for (int s = 0; s < ds2; ++s) {
            const int sr = ds_perm[base_p + s];
            dr[c * ds2 + s] = src[static_cast<size_t>(sr) * dim + c];
        }
    }
}

} // namespace

void launch_dequant_q4_1_to_f16(const uint8_t * packed, const __half * scale, const __half * min_val,
                                __half * out_f16, int32_t rows, int32_t cols, hipStream_t stream) {
    const int64_t g = static_cast<int64_t>(rows) * (cols >> 5);
    k_dequant_q4_1_to_f16<<<(g + 255) >> 8, 256, 0, stream>>>(packed, scale, min_val, out_f16, rows, cols);
}

void launch_dequant_q8_0_to_f16(const int8_t * weight, const __half * scale,
                                __half * out_f16, int32_t rows, int32_t cols, hipStream_t stream) {
    const int64_t g = static_cast<int64_t>(rows) * (cols >> 5);
    k_dequant_q8_0_to_f16<<<(g + 255) >> 8, 256, 0, stream>>>(weight, scale, out_f16, rows, cols);
}

void launch_f32_to_f16(const float * in, __half * out, int64_t n, hipStream_t stream) {
    k_f32_to_f16<<<(n + 255) >> 8, 256, 0, stream>>>(in, out, n);
}

void launch_vit_gemm_f16_wmma(const __half * a_f16, const __half * b_f16, const float * bias,
                              float * c_f32, int32_t M, int32_t N, int32_t K, hipStream_t stream) {
    dim3 grid((N + 63) >> 6, (M + 63) >> 6);
    k_vit_gemm_f16_wmma<<<grid, 128, 0, stream>>>(a_f16, b_f16, bias, c_f32, M, N, K);
}

void launch_vit_layernorm(const float * x, const float * w, const float * b,
                          float * y, int32_t M, int32_t dim, float eps, hipStream_t stream) {
    k_vit_layernorm<<<M, 256, 0, stream>>>(x, w, b, y, dim, eps);
}

void launch_vit_rope_2d_hf(float * q, float * k, const int32_t * pos_w, const int32_t * pos_h,
                           int32_t M, int32_t n_heads, int32_t head_dim, float theta, hipStream_t stream) {
    dim3 grid(n_heads, M);
    k_vit_rope_2d_hf<<<grid, head_dim >> 2, 0, stream>>>(q, k, pos_w, pos_h, n_heads, head_dim, theta);
}

void launch_vit_attention(const float * q, const float * k, const float * v,
                          const int32_t * win_off, const int32_t * win_end,
                          float * out, int32_t M, int32_t n_heads, int32_t head_dim,
                          bool is_global, hipStream_t stream) {
    (void)head_dim;
    dim3 grid((M + 3) >> 2, n_heads);
    k_vit_attention_hd96<<<grid, 128, 0, stream>>>(q, k, v, win_off, win_end, out, M, n_heads, is_global ? 1 : 0);
}

void launch_vit_gelu_erf(float * x, int64_t n, hipStream_t stream) {
    k_vit_gelu_erf<<<(n + 255) >> 8, 256, 0, stream>>>(x, n);
}

void launch_vit_add_inplace(float * dst, const float * src, int64_t n, hipStream_t stream) {
    k_vit_add_inplace<<<(n + 255) >> 8, 256, 0, stream>>>(dst, src, n);
}

void launch_vit_gather_rows(const float * src, const int32_t * perm, float * dst,
                            int32_t M, int32_t dim, hipStream_t stream) {
    k_vit_gather_rows<<<M, 256, 0, stream>>>(src, perm, dst, dim);
}

void launch_vit_pixel_shuffle(const float * src, const int32_t * ds_perm, float * dst,
                              int32_t n_out, int32_t dim, int32_t ds, hipStream_t stream) {
    k_vit_pixel_shuffle<<<n_out, 256, 0, stream>>>(src, ds_perm, dst, dim, ds * ds);
}

} // namespace museglimmer
