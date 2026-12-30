#include "museglimmer/kernels.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace museglimmer {

namespace {

constexpr int kWaveSize = 32;

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int off = kWaveSize / 2; off > 0; off >>= 1) v += __shfl_xor(v, off, kWaveSize);
    return v;
}

__device__ __forceinline__ int32_t warp_reduce_sum_i32(int32_t v) {
#pragma unroll
    for (int off = kWaveSize / 2; off > 0; off >>= 1) v += __shfl_xor(v, off, kWaveSize);
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int off = kWaveSize / 2; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, kWaveSize));
    return v;
}

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ int32_t dp4a(uint32_t a, uint32_t b, int32_t c) {
    return __builtin_amdgcn_sudot4(true, static_cast<int32_t>(a), true, static_cast<int32_t>(b), c, false);
}

using i32x8_t = int32_t __attribute__((ext_vector_type(8)));
#if defined(__gfx1200__) || defined(__gfx1201__)
using i32x2_t = int32_t __attribute__((ext_vector_type(2)));
__device__ __forceinline__ int wmma_j(int lane, int l) { return (lane >> 4) * 8 + l; }
__device__ __forceinline__ i32x8_t wmma_i8_16x16x16(uint2 a, uint2 b, i32x8_t c) {
    i32x2_t av = { static_cast<int32_t>(a.x), static_cast<int32_t>(a.y) };
    i32x2_t bv = { static_cast<int32_t>(b.x), static_cast<int32_t>(b.y) };
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, av, true, bv, c, false);
}
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__)
using i32x4_t = int32_t __attribute__((ext_vector_type(4)));
__device__ __forceinline__ int wmma_j(int lane, int l) { return (lane >> 4) + 2 * l; }
__device__ __forceinline__ i32x8_t wmma_i8_16x16x16(uint4 a, uint4 b, i32x8_t c) {
    i32x4_t av = { static_cast<int32_t>(a.x), static_cast<int32_t>(a.y),
                   static_cast<int32_t>(a.z), static_cast<int32_t>(a.w) };
    i32x4_t bv = { static_cast<int32_t>(b.x), static_cast<int32_t>(b.y),
                   static_cast<int32_t>(b.z), static_cast<int32_t>(b.w) };
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av, true, bv, c, false);
}
#else
__device__ __forceinline__ int wmma_j(int, int) { return 0; }
__device__ __forceinline__ i32x8_t wmma_i8_16x16x16(uint4, uint4, i32x8_t c) { return c; }
#endif

// ============================================================================
// Dynamic Per-Token Symmetric INT8 Activation Quantization (+ group qsum)
// Exact Meta QAT formula:
//   scale = fp16(max(amax / 127.0, 2^-24))
//   q     = clamp(rtne(x / scale), -127, 127)
// ============================================================================
// Assign a complete 256-element quantization group to one wave. This
// preserves the scalar rounding and exact integer sum while eliminating
// two block barriers and an LDS round trip per group.
template<class Read>
__device__ __forceinline__ void quantize_groups(int groups, float inv_s, int8_t * qs,
                                                int32_t * sums, Read read) {
    const int lane = threadIdx.x % kWaveSize;
    for (int g = threadIdx.x / kWaveSize; g < groups; g += blockDim.x / kWaveSize) {
        int sum = 0;
#pragma unroll
        for (int i = 0; i < 256; i += kWaveSize) {
            const int idx = g * 256 + i + lane;
            const int q = max(-127, min(127, __float2int_rn(read(idx) * inv_s)));
            qs[idx] = static_cast<int8_t>(q);
            sum += q;
        }
        sum = warp_reduce_sum_i32(sum);
        if (lane == 0) sums[g] = sum;
    }
}

__global__ void k_rmsnorm_act_i8(const float * __restrict__ x, const float * __restrict__ w,
                                 float * __restrict__ y_f32,
                                 int8_t * __restrict__ y_qs, float * __restrict__ y_scale,
                                 int32_t * __restrict__ y_qsum,
                                 int32_t dim, float eps) {
    __shared__ float s_red[8];
    const int bt   = blockIdx.x;
    const int tid  = threadIdx.x; // 256 threads
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const float * xr = x + static_cast<size_t>(bt) * dim;
    float *       yr = y_f32 ? (y_f32 + static_cast<size_t>(bt) * dim) : nullptr;
    int8_t *      qr = y_qs + static_cast<size_t>(bt) * dim;
    const int32_t n_groups = dim >> 8;
    int32_t *     qsr = y_qsum + static_cast<size_t>(bt) * n_groups;

    float sum_sq = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        const float v = xr[i];
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum_sq = warp_reduce_sum(sum_sq);
    if (lane == 0) s_red[wid] = sum_sq;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s_red[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) s_red[0] = rsqrtf(v / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    const float inv_rms = s_red[0];

    // Pass 2: compute normed value, optional write to y_f32, and find amax
    float amax = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        const float v = xr[i] * inv_rms * (w ? w[i] : 1.0f);
        if (yr) yr[i] = v;
        amax = fmaxf(amax, fabsf(v));
    }
    amax = warp_reduce_max(amax);
    if (lane == 0) s_red[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s_red[lane] : 0.0f;
        v = warp_reduce_max(v);
        if (lane == 0) {
            const float raw_s = fmaxf(v / 127.0f, 5.960464477539063e-8f); // 2^-24
            const __half h_s  = __float2half_rn(raw_s);
            const float s     = __half2float(h_s);
            s_red[0] = inv_rms;
            s_red[1] = (s > 0.0f) ? s : raw_s;
            y_scale[bt] = s_red[1];
        }
    }
    __syncthreads();

    const float scale = s_red[1];
    const float inv_s = 1.0f / scale;

    quantize_groups(n_groups, inv_s, qr, qsr, [=](int idx) {
        return yr ? yr[idx] : (xr[idx] * inv_rms * (w ? w[idx] : 1.0f));
    });
}

__global__ void k_quantize_act_i8(const float * __restrict__ x,
                                  int8_t * __restrict__ y_qs, float * __restrict__ y_scale,
                                  int32_t * __restrict__ y_qsum,
                                  int32_t dim) {
    __shared__ float s_red[8];
    const int bt   = blockIdx.x;
    const int tid  = threadIdx.x; // 256 threads
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const float * xr = x + static_cast<size_t>(bt) * dim;
    int8_t *      qr = y_qs + static_cast<size_t>(bt) * dim;
    const int32_t n_groups = dim >> 8;
    int32_t *     qsr = y_qsum + static_cast<size_t>(bt) * n_groups;

    float amax = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) amax = fmaxf(amax, fabsf(xr[i]));
    amax = warp_reduce_max(amax);
    if (lane == 0) s_red[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s_red[lane] : 0.0f;
        v = warp_reduce_max(v);
        if (lane == 0) {
            const float raw_s = fmaxf(v / 127.0f, 5.960464477539063e-8f);
            const float s     = __half2float(__float2half_rn(raw_s));
            s_red[1] = (s > 0.0f) ? s : raw_s;
            y_scale[bt] = s_red[1];
        }
    }
    __syncthreads();
    const float inv_s = 1.0f / s_red[1];

    quantize_groups(n_groups, inv_s, qr, qsr, [=](int idx) {
        return xr[idx];
    });
}

__global__ void k_swiglu_act_i8(const float * __restrict__ gate, const float * __restrict__ up,
                                int8_t * __restrict__ y_qs, float * __restrict__ y_scale,
                                int32_t * __restrict__ y_qsum,
                                int32_t ffn_local) {
    __shared__ float s_red[8];
    const int bt   = blockIdx.x;
    const int tid  = threadIdx.x; // 256 threads
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const float * gr = gate + static_cast<size_t>(bt) * ffn_local;
    const float * ur = up   + static_cast<size_t>(bt) * ffn_local;
    int8_t *      qr = y_qs + static_cast<size_t>(bt) * ffn_local;
    const int32_t n_groups = ffn_local >> 8;
    int32_t *     qsr = y_qsum + static_cast<size_t>(bt) * n_groups;

    float amax = 0.0f;
    for (int i = tid; i < ffn_local; i += blockDim.x) {
        const float v = silu_f(gr[i]) * ur[i];
        amax = fmaxf(amax, fabsf(v));
    }
    amax = warp_reduce_max(amax);
    if (lane == 0) s_red[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s_red[lane] : 0.0f;
        v = warp_reduce_max(v);
        if (lane == 0) {
            const float raw_s = fmaxf(v / 127.0f, 5.960464477539063e-8f);
            const float s     = __half2float(__float2half_rn(raw_s));
            s_red[1] = (s > 0.0f) ? s : raw_s;
            y_scale[bt] = s_red[1];
        }
    }
    __syncthreads();
    const float inv_s = 1.0f / s_red[1];

    quantize_groups(n_groups, inv_s, qr, qsr, [=](int idx) {
        return silu_f(gr[idx]) * ur[idx];
    });
}

// ============================================================================
// Coalesced WTileFq4 GEMV (B = 1..4) — exact W4A8 with sudot4!
// ============================================================================
template <typename OutT, int B>
__device__ __forceinline__ void gemv_tile(int rt, const WTileFq4 * __restrict__ tiles,
                           const int8_t * __restrict__ x_qs,
                           const float * __restrict__ x_scale,
                           const int32_t * __restrict__ x_qsum,
                           OutT * __restrict__ y,
                           int32_t n_groups, int32_t rows, int lane) {
    const int r   = lane & 15;
    const int kh  = lane >> 4; // 0 or 1
    const int row = rt * 16 + r;
    const int32_t cols = n_groups << 8;

    const WTileFq4 * row_tiles = tiles + static_cast<size_t>(rt) * n_groups;

    float xs_cache[B];
#pragma unroll
    for (int t = 0; t < B; ++t) xs_cache[t] = x_scale[t];

    float acc[B];
#pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;

    for (int g = 0; g < n_groups; ++g) {
        const WTileFq4 & tile = row_tiles[g];
        const float wd   = __half2float(tile.d[r]);
        const float woff = __half2float(tile.off[r]);

        int32_t dot_g[B];
#pragma unroll
        for (int t = 0; t < B; ++t) dot_g[t] = 0;

#pragma unroll
        for (int sp = 0; sp < 4; ++sp) {
            const int s = sp * 2 + kh;
            const uint4 wv = *reinterpret_cast<const uint4 *>(tile.qlh[s][r]);
            const uint32_t qlo0 = wv.x & 0x0F0F0F0Fu,        qhi0 = (wv.x >> 4) & 0x0F0F0F0Fu;
            const uint32_t qlo1 = wv.y & 0x0F0F0F0Fu,        qhi1 = (wv.y >> 4) & 0x0F0F0F0Fu;
            const uint32_t qlo2 = wv.z & 0x0F0F0F0Fu,        qhi2 = (wv.z >> 4) & 0x0F0F0F0Fu;
            const uint32_t qlo3 = wv.w & 0x0F0F0F0Fu,        qhi3 = (wv.w >> 4) & 0x0F0F0F0Fu;

            const int col_base = g * 256 + s * 32;
#pragma unroll
            for (int t = 0; t < B; ++t) {
                const int8_t * xp = x_qs + static_cast<size_t>(t) * cols + col_base;
                const uint4 xlo = *reinterpret_cast<const uint4 *>(xp);
                const uint4 xhi = *reinterpret_cast<const uint4 *>(xp + 16);
                int32_t d = dot_g[t];
                d = dp4a(qlo0, xlo.x, d);
                d = dp4a(qlo1, xlo.y, d);
                d = dp4a(qlo2, xlo.z, d);
                d = dp4a(qlo3, xlo.w, d);
                d = dp4a(qhi0, xhi.x, d);
                d = dp4a(qhi1, xhi.y, d);
                d = dp4a(qhi2, xhi.z, d);
                d = dp4a(qhi3, xhi.w, d);
                dot_g[t] = d;
            }
        }

#pragma unroll
        for (int t = 0; t < B; ++t) {
            const int32_t dtot = dot_g[t] + __shfl_xor(dot_g[t], 16, kWaveSize);
            if (kh == 0) {
                const int32_t qsum = x_qsum[static_cast<size_t>(t) * n_groups + g];
                acc[t] = fmaf(wd * xs_cache[t], static_cast<float>(dtot) + woff * static_cast<float>(qsum), acc[t]);
            }
        }
    }

    if (kh == 0 && row < rows) {
#pragma unroll
        for (int t = 0; t < B; ++t) {
            if constexpr (sizeof(OutT) == 2) y[static_cast<size_t>(t) * rows + row] = __float2half(acc[t]);
            else                             y[static_cast<size_t>(t) * rows + row] = acc[t];
        }
    }
}

template <typename OutT, int B>
__global__ void k_fq4_gemv(const WTileFq4 * __restrict__ tiles,
                           const int8_t * __restrict__ x_qs,
                           const float * __restrict__ x_scale,
                           const int32_t * __restrict__ x_qsum,
                           OutT * __restrict__ y,
                           int32_t n_groups, int32_t rows, int32_t n_rt) {
    const int wid  = threadIdx.x / kWaveSize;
    const int lane = threadIdx.x % kWaveSize;
    const int rt   = blockIdx.x * (blockDim.x / kWaveSize) + wid;
    if (rt >= n_rt) return;

    gemv_tile<OutT, B>(rt, tiles, x_qs, x_scale, x_qsum, y, n_groups, rows, lane);
}

// Flatten projections into a single grid so the small K/V matrices do not
// run two separate, underoccupied dispatches. One wave owns one tile.
template<bool WithKV, bool SingleQ = false>
__global__ void k_verify_projections(ActI8 x, int groups, ProjectionPair main, ProjectionPair kv) {
    int tile = (blockIdx.x * blockDim.x + threadIdx.x) / kWaveSize;
    if constexpr (WithKV) {
        const int main_tiles = main.rows / (SingleQ ? 16 : 8);
        if (tile >= main_tiles) {
            tile -= main_tiles;
            main = kv;
        }
    }
    const int count = main.rows / 16;
    if (tile >= 2 * count) return;
    const bool second = tile >= count;
    gemv_tile<float, 4>(second ? tile - count : tile, second ? main.second : main.first,
                        x.qs, x.scale, x.qsum, second ? main.out_second : main.out_first,
                        groups, main.rows, threadIdx.x % kWaveSize);
}

// ============================================================================
// Native RDNA3 & RDNA4 INT8 WMMA (16x16x16) WTileFq4 GEMM (B > 4)
// Accumulates exact int32 per 256-col group, then applies (wd * xs) * (dot + woff * qsum).
// ============================================================================
template <typename OutT, int TB>
__global__ void k_fq4_wmma(const WTileFq4 * __restrict__ tiles,
                           const int8_t * __restrict__ x_qs,
                           const float * __restrict__ x_scale,
                           const int32_t * __restrict__ x_qsum,
                           OutT * __restrict__ y,
                           int32_t n_groups, int32_t rows, int32_t n_rt, int32_t batch) {
    const int wid  = threadIdx.x / kWaveSize;
    const int lane = threadIdx.x % kWaveSize;
    const int rt   = blockIdx.x * 4 + wid;
    if (rt >= n_rt) return;

    const int t0   = blockIdx.y * (16 * TB);
    const int r    = lane & 15;
    [[maybe_unused]] const int kh = lane >> 4;
    const int row  = rt * 16 + r;
    const int32_t cols = n_groups << 8;

    const WTileFq4 * row_tiles = tiles + static_cast<size_t>(rt) * n_groups;

    float acc[TB][8];
#pragma unroll
    for (int tb = 0; tb < TB; ++tb)
#pragma unroll
        for (int l = 0; l < 8; ++l) acc[tb][l] = 0.0f;

    float xs_lane[TB];
#pragma unroll
    for (int tb = 0; tb < TB; ++tb) {
        const int t_idx = t0 + tb * 16 + r;
        xs_lane[tb] = (t_idx < batch) ? x_scale[t_idx] : 0.0f;
    }

    for (int g = 0; g < n_groups; ++g) {
        const WTileFq4 & tile = row_tiles[g];
        const float wd   = __half2float(tile.d[r]);
        const float woff = __half2float(tile.off[r]);

        i32x8_t dot[TB];
#pragma unroll
        for (int tb = 0; tb < TB; ++tb) dot[tb] = { 0, 0, 0, 0, 0, 0, 0, 0 };

        int32_t qsum_lane[TB];
#pragma unroll
        for (int tb = 0; tb < TB; ++tb) {
            const int t_idx = t0 + tb * 16 + r;
            qsum_lane[tb] = (t_idx < batch) ? x_qsum[static_cast<size_t>(t_idx) * n_groups + g] : 0;
        }

        const int gcol = g * 256;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int col_base = gcol + s * 32;
#if defined(__gfx1200__) || defined(__gfx1201__)
            const uint2 wr  = reinterpret_cast<const uint2 *>(tile.qlh[s][r])[kh];
            const uint2 qlo = { wr.x & 0x0F0F0F0Fu,        wr.y & 0x0F0F0F0Fu };
            const uint2 qhi = { (wr.x >> 4) & 0x0F0F0F0Fu, (wr.y >> 4) & 0x0F0F0F0Fu };
#pragma unroll
            for (int tb = 0; tb < TB; ++tb) {
                const int t_idx = t0 + tb * 16 + r;
                uint2 xlo = { 0, 0 }, xhi = { 0, 0 };
                if (t_idx < batch) {
                    const int8_t * xp = x_qs + static_cast<size_t>(t_idx) * cols + col_base;
                    xlo = reinterpret_cast<const uint2 *>(xp)[kh];
                    xhi = reinterpret_cast<const uint2 *>(xp + 16)[kh];
                }
                dot[tb] = wmma_i8_16x16x16(xlo, qlo, dot[tb]);
                dot[tb] = wmma_i8_16x16x16(xhi, qhi, dot[tb]);
            }
#else
            const uint4 wr  = *reinterpret_cast<const uint4 *>(tile.qlh[s][r]);
            const uint4 qlo = { wr.x & 0x0F0F0F0Fu, wr.y & 0x0F0F0F0Fu, wr.z & 0x0F0F0F0Fu, wr.w & 0x0F0F0F0Fu };
            const uint4 qhi = { (wr.x >> 4) & 0x0F0F0F0Fu, (wr.y >> 4) & 0x0F0F0F0Fu,
                                (wr.z >> 4) & 0x0F0F0F0Fu, (wr.w >> 4) & 0x0F0F0F0Fu };
#pragma unroll
            for (int tb = 0; tb < TB; ++tb) {
                const int t_idx = t0 + tb * 16 + r;
                uint4 xlo = { 0, 0, 0, 0 }, xhi = { 0, 0, 0, 0 };
                if (t_idx < batch) {
                    const int8_t * xp = x_qs + static_cast<size_t>(t_idx) * cols + col_base;
                    xlo = *reinterpret_cast<const uint4 *>(xp);
                    xhi = *reinterpret_cast<const uint4 *>(xp + 16);
                }
                dot[tb] = wmma_i8_16x16x16(xlo, qlo, dot[tb]);
                dot[tb] = wmma_i8_16x16x16(xhi, qhi, dot[tb]);
            }
#endif
        }

#pragma unroll
        for (int tb = 0; tb < TB; ++tb) {
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int jl = wmma_j(lane, l);
                const float   xs  = __shfl(xs_lane[tb], jl, kWaveSize);
                const int32_t xqs = __shfl(qsum_lane[tb], jl, kWaveSize);
                acc[tb][l] = fmaf(wd * xs, static_cast<float>(dot[tb][l]) + woff * static_cast<float>(xqs), acc[tb][l]);
            }
        }
    }

    if (row < rows) {
#pragma unroll
        for (int tb = 0; tb < TB; ++tb) {
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int t_out = t0 + tb * 16 + wmma_j(lane, l);
                if (t_out < batch) {
                    if constexpr (sizeof(OutT) == 2) y[static_cast<size_t>(t_out) * rows + row] = __float2half(acc[tb][l]);
                    else                             y[static_cast<size_t>(t_out) * rows + row] = acc[tb][l];
                }
            }
        }
    }
}

int gemv_waves() {
    // One wave per independent row tile. Both GPUs can use different
    // workgroup sizes without changing reduction order.
    static const auto tuning = [] {
        struct Waves { int gpu0 = 4, gpu1 = 4; } w;
        const char * spec = std::getenv("MUSE_GEMV_WAVES");
        auto valid = [](int n) { return n == 1 || n == 2 || n == 4 || n == 8; };
        if (spec && std::sscanf(spec, "%d,%d", &w.gpu0, &w.gpu1) == 2 &&
            valid(w.gpu0) && valid(w.gpu1)) return w;
        return Waves{};
    }();
    int dev = 0;
    if (tuning.gpu0 != tuning.gpu1) (void)hipGetDevice(&dev);
    return dev == 0 ? tuning.gpu0 : tuning.gpu1;
}

template <typename OutT>
void dispatch_fq4_gemm(const WTileFq4 * tiles, ActI8 x, OutT * y,
                       int32_t rows, int32_t cols, int32_t batch, hipStream_t stream) {
    const int32_t n_groups = cols >> 8;
    const int32_t n_rt     = (rows + 15) >> 4;
    if (batch <= 4) {
        const int waves = gemv_waves();
        const dim3 grid((n_rt + waves - 1) / waves);
        const dim3 block(waves * kWaveSize);
        if (batch == 1)      k_fq4_gemv<OutT, 1><<<grid, block, 0, stream>>>(tiles, x.qs, x.scale, x.qsum, y, n_groups, rows, n_rt);
        else if (batch == 2) k_fq4_gemv<OutT, 2><<<grid, block, 0, stream>>>(tiles, x.qs, x.scale, x.qsum, y, n_groups, rows, n_rt);
        else if (batch == 3) k_fq4_gemv<OutT, 3><<<grid, block, 0, stream>>>(tiles, x.qs, x.scale, x.qsum, y, n_groups, rows, n_rt);
        else                 k_fq4_gemv<OutT, 4><<<grid, block, 0, stream>>>(tiles, x.qs, x.scale, x.qsum, y, n_groups, rows, n_rt);
    } else if (batch <= 16) {
        const dim3 grid((n_rt + 3) >> 2, 1);
        const dim3 block(128);
        k_fq4_wmma<OutT, 1><<<grid, block, 0, stream>>>(tiles, x.qs, x.scale, x.qsum, y, n_groups, rows, n_rt, batch);
    } else {
        const dim3 grid((n_rt + 3) >> 2, (batch + 31) >> 5);
        const dim3 block(128);
        k_fq4_wmma<OutT, 2><<<grid, block, 0, stream>>>(tiles, x.qs, x.scale, x.qsum, y, n_groups, rows, n_rt, batch);
    }
}

} // namespace

void launch_verify_projections(ActI8 x, int32_t cols, ProjectionPair main,
                               ProjectionPair kv, hipStream_t stream) {
    const int waves = gemv_waves();
    // DFlash has Q/K/V but no gate projection.
    const int tiles = main.rows / (main.second ? 8 : 16) + kv.rows / 8;
    const int blocks = (tiles + waves - 1) / waves;
    if (!main.second)
        k_verify_projections<true, true><<<blocks, waves * kWaveSize, 0, stream>>>(x, cols / 256, main, kv);
    else if (kv.rows)
        k_verify_projections<true><<<blocks, waves * kWaveSize, 0, stream>>>(x, cols / 256, main, kv);
    else
        k_verify_projections<false><<<blocks, waves * kWaveSize, 0, stream>>>(x, cols / 256, main, kv);
}

void launch_rmsnorm_act_i8(const float * x, const float * w, float * y_f32, ActI8 y_i8,
                           int32_t dim, float eps, int32_t batch, hipStream_t stream) {
    k_rmsnorm_act_i8<<<batch, 256, 0, stream>>>(x, w, y_f32, y_i8.qs, y_i8.scale, y_i8.qsum, dim, eps);
}

void launch_quantize_act_i8(const float * x, ActI8 y_i8, int32_t dim, int32_t batch, hipStream_t stream) {
    k_quantize_act_i8<<<batch, 256, 0, stream>>>(x, y_i8.qs, y_i8.scale, y_i8.qsum, dim);
}

void launch_swiglu_act_i8(const float * gate, const float * up, ActI8 out_i8,
                          int32_t ffn_local, int32_t batch, hipStream_t stream) {
    k_swiglu_act_i8<<<batch, 256, 0, stream>>>(gate, up, out_i8.qs, out_i8.scale, out_i8.qsum, ffn_local);
}

void launch_fq4_gemm_f16(const WTileFq4 * tiles, ActI8 x, __half * y_f16,
                         int32_t rows, int32_t cols, int32_t batch, hipStream_t stream) {
    dispatch_fq4_gemm<__half>(tiles, x, y_f16, rows, cols, batch, stream);
}

void launch_fq4_gemm_f32(const WTileFq4 * tiles, ActI8 x, float * y_f32,
                         int32_t rows, int32_t cols, int32_t batch, hipStream_t stream) {
    dispatch_fq4_gemm<float>(tiles, x, y_f32, rows, cols, batch, stream);
}

} // namespace museglimmer
