#include "museglimmer/kernels.hpp"
#include "museglimmer/hip_utils.hpp"

#include <cmath>
#include <cstdio>

namespace museglimmer {

namespace {

constexpr int kWaveSize = 32;
constexpr size_t kArSlotElems = static_cast<size_t>(kMaxBatch) * ModelConfig::kHiddenSize;

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int off = kWaveSize / 2; off > 0; off >>= 1) v += __shfl_xor(v, off, kWaveSize);
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int off = kWaveSize / 2; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, kWaveSize));
    return v;
}

__device__ __forceinline__ float warp_reduce_min(float v) {
#pragma unroll
    for (int off = kWaveSize / 2; off > 0; off >>= 1) v = fminf(v, __shfl_xor(v, off, kWaveSize));
    return v;
}

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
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

// ============================================================================
// 1. Raw Safetensors fractional_q4 Embedding Lookup + Unweighted embd_norm
// ============================================================================
__global__ void k_embed_lookup_fq4(const uint8_t * __restrict__ packed,
                                   const __half * __restrict__ scale,
                                   const __half * __restrict__ offset,
                                   const int32_t * __restrict__ d_tokens,
                                   const StepParams * __restrict__ d_params,
                                   int32_t hidden_size,
                                   float * __restrict__ out) {
    const int g    = blockIdx.x;  // group index in [0, hidden_size/256)
    const int bt   = blockIdx.y;  // token index in [0, batch)
    const int tid  = threadIdx.x; // 128 threads -> 1 byte (2 cols) each
    const int32_t tok      = d_tokens ? d_tokens[bt] : d_params->tokens[bt];
    const int32_t n_groups = hidden_size >> 8;
    const size_t  gidx     = static_cast<size_t>(tok) * n_groups + g;
    const float   s        = __half2float(scale[gidx]);
    const float   off      = __half2float(offset[gidx]);

    const uint8_t byte = packed[static_cast<size_t>(tok) * (hidden_size >> 1) + g * 128 + tid];
    const int q_even = byte & 0x0F;
    const int q_odd  = byte >> 4;
    float * dst = out + static_cast<size_t>(bt) * hidden_size + g * 256;
    dst[tid * 2 + 0] = (static_cast<float>(q_even) + off) * s;
    dst[tid * 2 + 1] = (static_cast<float>(q_odd)  + off) * s;
}

__global__ void k_rmsnorm_unit(const float * __restrict__ x, float * __restrict__ y,
                               int32_t dim, float eps) {
    __shared__ float s_red[8];
    const int bt   = blockIdx.x;
    const int tid  = threadIdx.x; // 256 threads
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const float * xr = x + static_cast<size_t>(bt) * dim;
    float *       yr = y + static_cast<size_t>(bt) * dim;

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
    for (int i = tid; i < dim; i += blockDim.x) yr[i] = xr[i] * inv_rms;
}

__global__ void k_post_rmsnorm_add(float * __restrict__ x_res,
                                   const float * __restrict__ branch_out,
                                   const float * __restrict__ post_w,
                                   int32_t dim, float eps) {
    __shared__ float s_red[8];
    const int bt   = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    float *       xr = x_res      + static_cast<size_t>(bt) * dim;
    const float * br = branch_out + static_cast<size_t>(bt) * dim;

    float sum_sq = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        const float v = br[i];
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
    for (int i = tid; i < dim; i += blockDim.x) {
        xr[i] += br[i] * inv_rms * post_w[i];
    }
}

// ============================================================================
// 2. Coherent Dual-GPU Broadcast & AllReduce (4-slot ping-pong, no host sync)
// ============================================================================
__global__ void k_bcast_send_f16_single(const float * __restrict__ src_f32,
                                        __half * __restrict__ mapped_f16,
                                        uint32_t * __restrict__ flag,
                                        const StepParams * __restrict__ d_params,
                                        uint32_t seq_off, int32_t n_elems) {
    const uint32_t seq = d_params->ar_seq_base + seq_off;
    __half * dst = mapped_f16 + static_cast<size_t>(seq & 3u) * kArSlotElems;
    const int n4 = n_elems >> 2;
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        const float4 v = reinterpret_cast<const float4 *>(src_f32)[i];
        const __half2 h0 = __float22half2_rn(make_float2(v.x, v.y));
        const __half2 h1 = __float22half2_rn(make_float2(v.z, v.w));
        uint2 u; u.x = *reinterpret_cast<const uint32_t *>(&h0); u.y = *reinterpret_cast<const uint32_t *>(&h1);
        reinterpret_cast<uint2 *>(dst)[i] = u;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        __hip_atomic_store(flag, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

__global__ void k_bcast_recv_f16_single(float * __restrict__ dst_f32,
                                        const __half * __restrict__ mapped_f16,
                                        const uint32_t * __restrict__ flag,
                                        uint32_t * __restrict__ ar_error,
                                        const StepParams * __restrict__ d_params,
                                        uint32_t seq_off, int32_t n_elems) {
    __shared__ int s_abort;
    const uint32_t target = d_params->ar_seq_base + seq_off;
    if (threadIdx.x == 0) {
        if (__hip_atomic_load(ar_error, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0) {
            s_abort = 1;
        } else {
            s_abort = 0;
            const uint64_t t0 = static_cast<uint64_t>(wall_clock64());
            const uint64_t lim = d_params->ar_timeout_ticks;
            while (__hip_atomic_load(flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < target) {
                if (static_cast<uint64_t>(wall_clock64()) - t0 >= lim) {
                    __hip_atomic_store(ar_error, target, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                    s_abort = 1;
                    break;
                }
            }
        }
    }
    __syncthreads();
    if (s_abort) return;
    const __half * src = mapped_f16 + static_cast<size_t>(target & 3u) * kArSlotElems;
    const int n4 = n_elems >> 2;
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        const uint2 u = reinterpret_cast<const uint2 *>(src)[i];
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&u.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&u.y));
        reinterpret_cast<float4 *>(dst_f32)[i] = make_float4(f0.x, f0.y, f1.x, f1.y);
    }
}

__global__ void k_bcast_send_f16_grid(const float * __restrict__ src_f32, __half * __restrict__ mapped_f16,
                                      const StepParams * __restrict__ d_params, uint32_t seq_off, int32_t n_elems) {
    const uint32_t seq = d_params->ar_seq_base + seq_off;
    __half * dst = mapped_f16 + static_cast<size_t>(seq & 3u) * kArSlotElems;
    const int n4 = n_elems >> 2;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x) {
        const float4 v = reinterpret_cast<const float4 *>(src_f32)[i];
        const __half2 h0 = __float22half2_rn(make_float2(v.x, v.y));
        const __half2 h1 = __float22half2_rn(make_float2(v.z, v.w));
        uint2 u; u.x = *reinterpret_cast<const uint32_t *>(&h0); u.y = *reinterpret_cast<const uint32_t *>(&h1);
        reinterpret_cast<uint2 *>(dst)[i] = u;
    }
}

__global__ void k_bcast_signal(uint32_t * __restrict__ flag, const StepParams * __restrict__ d_params, uint32_t seq_off) {
    const uint32_t seq = d_params->ar_seq_base + seq_off;
    __threadfence_system();
    __hip_atomic_store(flag, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__global__ void k_bcast_wait(const uint32_t * __restrict__ flag, uint32_t * __restrict__ ar_error,
                             const StepParams * __restrict__ d_params, uint32_t seq_off) {
    if (__hip_atomic_load(ar_error, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0) return;
    const uint32_t target = d_params->ar_seq_base + seq_off;
    const uint64_t t0 = static_cast<uint64_t>(wall_clock64());
    const uint64_t lim = d_params->ar_timeout_ticks;
    while (__hip_atomic_load(flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < target) {
        if (static_cast<uint64_t>(wall_clock64()) - t0 >= lim) {
            __hip_atomic_store(ar_error, target, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            return;
        }
    }
}

__global__ void k_bcast_recv_f16_grid(float * __restrict__ dst_f32, const __half * __restrict__ mapped_f16,
                                      const StepParams * __restrict__ d_params, uint32_t seq_off, int32_t n_elems) {
    const uint32_t target = d_params->ar_seq_base + seq_off;
    const __half * src = mapped_f16 + static_cast<size_t>(target & 3u) * kArSlotElems;
    const int n4 = n_elems >> 2;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x) {
        const uint2 u = reinterpret_cast<const uint2 *>(src)[i];
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&u.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&u.y));
        reinterpret_cast<float4 *>(dst_f32)[i] = make_float4(f0.x, f0.y, f1.x, f1.y);
    }
}

__global__ void k_ar_sum_f16_single(float * __restrict__ ar_sum,
                                    const __half * __restrict__ local_f16,
                                    __half * __restrict__ self_mapped_f16,
                                    const __half * __restrict__ peer_mapped_f16,
                                    uint32_t * __restrict__ flag_self,
                                    const uint32_t * __restrict__ flag_peer,
                                    uint32_t * __restrict__ ar_error,
                                    const StepParams * __restrict__ d_params,
                                    uint32_t seq_off, int32_t n_elems, int32_t add_to_res) {
    __shared__ int s_abort;
    const int tid = threadIdx.x;
    if (tid == 0) s_abort = (__hip_atomic_load(ar_error, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0) ? 1 : 0;
    __syncthreads();
    if (s_abort) return;

    const uint32_t seq  = d_params->ar_seq_base + seq_off;
    const size_t   slot = static_cast<size_t>(seq & 3u) * kArSlotElems;
    __half *       self_b = self_mapped_f16 + slot;
    const __half * peer_b = peer_mapped_f16 + slot;
    const int n4  = n_elems >> 2;
    for (int i = tid; i < n4; i += blockDim.x) {
        reinterpret_cast<uint2 *>(self_b)[i] = reinterpret_cast<const uint2 *>(local_f16)[i];
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        __hip_atomic_store(flag_self, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        const uint64_t t0 = static_cast<uint64_t>(wall_clock64());
        const uint64_t lim = d_params->ar_timeout_ticks;
        while (__hip_atomic_load(flag_peer, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {
            if (static_cast<uint64_t>(wall_clock64()) - t0 >= lim) {
                __hip_atomic_store(ar_error, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                s_abort = 1;
                break;
            }
        }
        if (d_params->ar_wait_ticks)
            d_params->ar_wait_ticks[seq_off] = static_cast<uint64_t>(wall_clock64()) - t0;
    }
    __syncthreads();
    if (s_abort) return;
    for (int i4 = tid; i4 < n4; i4 += blockDim.x) {
        const uint2 lv = reinterpret_cast<const uint2 *>(local_f16)[i4];
        const uint2 pv = reinterpret_cast<const uint2 *>(peer_b)[i4];
        const float2 l0 = __half22float2(*reinterpret_cast<const __half2 *>(&lv.x));
        const float2 l1 = __half22float2(*reinterpret_cast<const __half2 *>(&lv.y));
        const float2 p0 = __half22float2(*reinterpret_cast<const __half2 *>(&pv.x));
        const float2 p1 = __half22float2(*reinterpret_cast<const __half2 *>(&pv.y));
        float4 res = add_to_res ? reinterpret_cast<float4 *>(ar_sum)[i4] : make_float4(0, 0, 0, 0);
        res.x += l0.x + p0.x; res.y += l0.y + p0.y;
        res.z += l1.x + p1.x; res.w += l1.y + p1.y;
        reinterpret_cast<float4 *>(ar_sum)[i4] = res;
    }
}

// Fused Coherent AllReduce + Post-RMSNorm + Residual Add for decode (batch <= 4, dim <= 7168).
// Eliminates intermediate ar_sum VRAM round-trip and 104 kernel launches per decode/verify step.
__global__ void k_ar_sum_post_rmsnorm_add_single(float * __restrict__ x_res,
                                                 const __half * __restrict__ local_f16,
                                                 __half * __restrict__ self_mapped_f16,
                                                 const __half * __restrict__ peer_mapped_f16,
                                                 uint32_t * __restrict__ flag_self,
                                                 const uint32_t * __restrict__ flag_peer,
                                                 uint32_t * __restrict__ ar_error,
                                                 const float * __restrict__ post_w,
                                                 const StepParams * __restrict__ d_params,
                                                 uint32_t seq_off, int32_t dim, float eps, int32_t batch) {
    __shared__ int   s_abort;
    __shared__ float s_red[8];
    const int tid  = threadIdx.x; // 256 threads
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    if (tid == 0) s_abort = (__hip_atomic_load(ar_error, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0) ? 1 : 0;
    __syncthreads();
    if (s_abort) return;

    const uint32_t seq    = d_params->ar_seq_base + seq_off;
    const size_t   slot   = static_cast<size_t>(seq & 3u) * kArSlotElems;
    __half *       self_b = self_mapped_f16 + slot;
    const __half * peer_b = peer_mapped_f16 + slot;

    const int total_n4 = (batch * dim) >> 2;
    for (int i = tid; i < total_n4; i += blockDim.x) {
        reinterpret_cast<uint2 *>(self_b)[i] = reinterpret_cast<const uint2 *>(local_f16)[i];
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence_system();
        __hip_atomic_store(flag_self, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        const uint64_t t0  = static_cast<uint64_t>(wall_clock64());
        const uint64_t lim = d_params->ar_timeout_ticks;
        while (__hip_atomic_load(flag_peer, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {
            if (static_cast<uint64_t>(wall_clock64()) - t0 >= lim) {
                __hip_atomic_store(ar_error, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                s_abort = 1;
                break;
            }
        }
        if (d_params->ar_wait_ticks)
            d_params->ar_wait_ticks[seq_off] = static_cast<uint64_t>(wall_clock64()) - t0;
    }
    __syncthreads();
    if (s_abort) return;

    constexpr int kMaxV4 = 7; // 7 * 256 * 4 = 7168 >= 6656
    const int dim4 = dim >> 2;
    const float4 * pw4 = reinterpret_cast<const float4 *>(post_w);

    for (int bt = 0; bt < batch; ++bt) {
        const size_t row_off4 = static_cast<size_t>(bt) * dim4;
        const uint2 * loc4    = reinterpret_cast<const uint2 *>(local_f16) + row_off4;
        const uint2 * peer4   = reinterpret_cast<const uint2 *>(peer_b)    + row_off4;
        float4 *      xr4     = reinterpret_cast<float4 *>(x_res)          + row_off4;

        float4 v_reg[kMaxV4];
        float sum_sq = 0.0f;
#pragma unroll
        for (int k = 0; k < kMaxV4; ++k) {
            const int i4 = tid + k * 256;
            if (i4 < dim4) {
                const uint2 lv  = loc4[i4];
                const uint2 pv  = peer4[i4];
                const float2 l0 = __half22float2(*reinterpret_cast<const __half2 *>(&lv.x));
                const float2 l1 = __half22float2(*reinterpret_cast<const __half2 *>(&lv.y));
                const float2 p0 = __half22float2(*reinterpret_cast<const __half2 *>(&pv.x));
                const float2 p1 = __half22float2(*reinterpret_cast<const __half2 *>(&pv.y));
                const float4 v  = make_float4(l0.x + p0.x, l0.y + p0.y, l1.x + p1.x, l1.y + p1.y);
                v_reg[k] = v;
                sum_sq = fmaf(v.x, v.x, sum_sq);
                sum_sq = fmaf(v.y, v.y, sum_sq);
                sum_sq = fmaf(v.z, v.z, sum_sq);
                sum_sq = fmaf(v.w, v.w, sum_sq);
            }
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

#pragma unroll
        for (int k = 0; k < kMaxV4; ++k) {
            const int i4 = tid + k * 256;
            if (i4 < dim4) {
                const float4 w = pw4[i4];
                float4 x       = xr4[i4];
                const float4 v = v_reg[k];
                x.x = fmaf(v.x * inv_rms, w.x, x.x);
                x.y = fmaf(v.y * inv_rms, w.y, x.y);
                x.z = fmaf(v.z * inv_rms, w.z, x.z);
                x.w = fmaf(v.w * inv_rms, w.w, x.w);
                xr4[i4] = x;
            }
        }
        if (bt + 1 < batch) __syncthreads();
    }
}

// ============================================================================
// 2b. Multi-block coherent AllReduce / broadcast (batch <= 4)
//
// The single-block kernels above stream the payload through one workgroup. On the
// RX 7800 XT's PCIe Gen3 x4 link that makes every exchange latency-bound (~86 us
// per AllReduce at B=4). These variants publish and read the payload from 16-32
// workgroups at once (~45 us) without changing a single result: block c of a row
// covers exactly the elements that threads [64c, 64c+64) of the old 256-thread
// block handled, so the per-thread FMA chains and the two-level reduction tree
// are reproduced bit-for-bit.
//
// ArSync is per-GPU VRAM scratch. Every kernel leaves it zeroed again (the last
// block to leave resets it), and stream order guarantees that the reset completes
// before the next launch reads it.
// ============================================================================
constexpr int kArThreads    = 64;  // 2 waves; 4 blocks cover the old 256 threads
constexpr int kBcastBlocks  = 32;
constexpr int kBcastThreads = 128;

// Fast path: the peer already published. Only the slow path pays a second PCIe
// round trip, to notice an exchange that already failed instead of sitting
// through another full timeout.
__device__ __forceinline__ bool ar_wait_peer(const uint32_t * flag_peer, uint32_t seq, uint32_t * ar_error,
                                             uint64_t lim, uint64_t * wait_ticks) {
    if (__hip_atomic_load(flag_peer, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) >= seq) return true;
    if (__hip_atomic_load(ar_error, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0) return false;
    const uint64_t t0 = static_cast<uint64_t>(wall_clock64());
    bool ok = true;
    while (__hip_atomic_load(flag_peer, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {
        if (static_cast<uint64_t>(wall_clock64()) - t0 >= lim) {
            __hip_atomic_store(ar_error, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            ok = false;
            break;
        }
    }
    if (wait_ticks) *wait_ticks = static_cast<uint64_t>(wall_clock64()) - t0;
    return ok;
}

// Last block to leave zeroes the scratch for the next launch. `rows` is the
// batch of the invocation that is finishing.
__device__ __forceinline__ void ar_reset_on_leave(ArSync * sync, uint32_t n_blocks, int rows) {
    __syncthreads();
    if (threadIdx.x != 0) return;
    __threadfence();
    const uint32_t left = __hip_atomic_fetch_add(&sync->depart, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
    if (left == n_blocks) {
        sync->arrive = 0;
        sync->go = 0;
        sync->depart = 0;
        for (int r = 0; r < rows; ++r) sync->row_arrive[r] = 0;
    }
}

template <bool kNorm>
__global__ void k_ar_multi(float * __restrict__ x_res, float * __restrict__ ar_sum,
                           const __half * __restrict__ local_f16,
                           __half * __restrict__ self_mapped_f16, const __half * __restrict__ peer_mapped_f16,
                           uint32_t * __restrict__ flag_self, const uint32_t * __restrict__ flag_peer,
                           uint32_t * __restrict__ ar_error, const float * __restrict__ post_w,
                           const StepParams * __restrict__ d_params,
                           uint32_t seq_off, int32_t dim, float eps, int32_t batch,
                           ArSync * __restrict__ sync) {
    constexpr int kMaxV4 = 7; // 7 * 256 * 4 = 7168 >= 6656
    const int tid  = threadIdx.x;
    const int row  = blockIdx.y;
    const uint32_t n_blocks = gridDim.x * gridDim.y;
    __shared__ int s_go;

    const uint32_t seq  = d_params->ar_seq_base + seq_off;
    const size_t   slot = static_cast<size_t>(seq & 3u) * kArSlotElems;
    const int      dim4 = dim >> 2;
    const int      t    = blockIdx.x * kArThreads + tid; // thread index of the old 256-thread block
    const size_t   row4 = static_cast<size_t>(row) * dim4;
    const uint2 *  loc4 = reinterpret_cast<const uint2 *>(local_f16) + row4;
    uint2 *        self4 = reinterpret_cast<uint2 *>(self_mapped_f16 + slot) + row4;

    // 1. Publish my partial. Every thread fences its own stores before the block arrives.
#pragma unroll
    for (int k = 0; k < kMaxV4; ++k) {
        const int i4 = t + k * 256;
        if (i4 < dim4) self4[i4] = loc4[i4];
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        const uint32_t arrived = __hip_atomic_fetch_add(&sync->arrive, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
        if (arrived == n_blocks) {
            __hip_atomic_store(flag_self, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            const bool ok = ar_wait_peer(flag_peer, seq, ar_error, d_params->ar_timeout_ticks,
                                         d_params->ar_wait_ticks ? d_params->ar_wait_ticks + seq_off : nullptr);
            s_go = ok ? 1 : 2;
            __hip_atomic_store(&sync->go, static_cast<uint32_t>(s_go), __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        } else {
            while (__hip_atomic_load(&sync->go, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) == 0) {}
            s_go = static_cast<int>(__hip_atomic_load(&sync->go, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT));
        }
    }
    __syncthreads();
    if (s_go == 2) { ar_reset_on_leave(sync, n_blocks, batch); return; }

    // 2. Sum with the peer's partial (same elements and conversions as the single-block kernel).
    const uint2 * peer4 = reinterpret_cast<const uint2 *>(peer_mapped_f16 + slot) + row4;
    float4 v_reg[kMaxV4];
    float sum_sq = 0.0f;
#pragma unroll
    for (int k = 0; k < kMaxV4; ++k) {
        const int i4 = t + k * 256;
        if (i4 < dim4) {
            const uint2 lv = loc4[i4];
            const uint2 pv = peer4[i4];
            const float2 l0 = __half22float2(*reinterpret_cast<const __half2 *>(&lv.x));
            const float2 l1 = __half22float2(*reinterpret_cast<const __half2 *>(&lv.y));
            const float2 p0 = __half22float2(*reinterpret_cast<const __half2 *>(&pv.x));
            const float2 p1 = __half22float2(*reinterpret_cast<const __half2 *>(&pv.y));
            const float4 v  = make_float4(l0.x + p0.x, l0.y + p0.y, l1.x + p1.x, l1.y + p1.y);
            if constexpr (kNorm) {
                v_reg[k] = v;
                sum_sq = fmaf(v.x, v.x, sum_sq);
                sum_sq = fmaf(v.y, v.y, sum_sq);
                sum_sq = fmaf(v.z, v.z, sum_sq);
                sum_sq = fmaf(v.w, v.w, sum_sq);
            } else {
                reinterpret_cast<float4 *>(ar_sum)[row4 + i4] = v;
            }
        }
    }
    if constexpr (!kNorm) { ar_reset_on_leave(sync, n_blocks, batch); return; }

    // 3. Post-norm reduction. The wave partials land in the same 8 slots as s_red[0..7] above.
    sum_sq = warp_reduce_sum(sum_sq);
    if ((tid & 31) == 0) sync->part[row][blockIdx.x * (kArThreads / kWaveSize) + (tid >> 5)] = sum_sq;
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        (void)__hip_atomic_fetch_add(&sync->row_arrive[row], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        while (__hip_atomic_load(&sync->row_arrive[row], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < gridDim.x) {}
    }
    __syncthreads();
    const float * p = sync->part[row];
    // Same tree as the 8-wave block reduction: ((s0+s4)+(s2+s6)) + ((s1+s5)+(s3+s7)).
    const float v = ((p[0] + p[4]) + (p[2] + p[6])) + ((p[1] + p[5]) + (p[3] + p[7]));
    const float inv_rms = rsqrtf(v / static_cast<float>(dim) + eps);
    const float4 * pw4 = reinterpret_cast<const float4 *>(post_w);
    float4 *      xr4  = reinterpret_cast<float4 *>(x_res) + row4;
#pragma unroll
    for (int k = 0; k < kMaxV4; ++k) {
        const int i4 = t + k * 256;
        if (i4 < dim4) {
            const float4 w = pw4[i4];
            float4 x = xr4[i4];
            const float4 vr = v_reg[k];
            x.x = fmaf(vr.x * inv_rms, w.x, x.x);
            x.y = fmaf(vr.y * inv_rms, w.y, x.y);
            x.z = fmaf(vr.z * inv_rms, w.z, x.z);
            x.w = fmaf(vr.w * inv_rms, w.w, x.w);
            xr4[i4] = x;
        }
    }
    ar_reset_on_leave(sync, n_blocks, batch);
}

__global__ void k_bcast_send_multi(const float * __restrict__ src_f32, __half * __restrict__ mapped_f16,
                                   uint32_t * __restrict__ flag, const StepParams * __restrict__ d_params,
                                   uint32_t seq_off, int32_t n_elems, ArSync * __restrict__ sync) {
    const uint32_t seq = d_params->ar_seq_base + seq_off;
    __half * dst = mapped_f16 + static_cast<size_t>(seq & 3u) * kArSlotElems;
    const int n4 = n_elems >> 2;
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
        const float4 v = reinterpret_cast<const float4 *>(src_f32)[i];
        const __half2 h0 = __float22half2_rn(make_float2(v.x, v.y));
        const __half2 h1 = __float22half2_rn(make_float2(v.z, v.w));
        uint2 u; u.x = *reinterpret_cast<const uint32_t *>(&h0); u.y = *reinterpret_cast<const uint32_t *>(&h1);
        reinterpret_cast<uint2 *>(dst)[i] = u;
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint32_t arrived = __hip_atomic_fetch_add(&sync->arrive, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
        if (arrived == gridDim.x) {
            __hip_atomic_store(flag, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            sync->arrive = 0;
        }
    }
}

__global__ void k_bcast_recv_multi(float * __restrict__ dst_f32, const __half * __restrict__ mapped_f16,
                                   const uint32_t * __restrict__ flag, uint32_t * __restrict__ ar_error,
                                   const StepParams * __restrict__ d_params, uint32_t seq_off, int32_t n_elems,
                                   ArSync * __restrict__ sync) {
    __shared__ int s_go;
    const uint32_t target = d_params->ar_seq_base + seq_off;
    // One thread polls the host flag; the other blocks (all co-resident) wait on the VRAM relay.
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const bool ok = ar_wait_peer(flag, target, ar_error, d_params->ar_timeout_ticks, nullptr);
        __hip_atomic_store(&sync->go, ok ? 1u : 2u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
    while (__hip_atomic_load(&sync->go, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) == 0) {}
    if (threadIdx.x == 0) s_go = static_cast<int>(__hip_atomic_load(&sync->go, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT));
    __syncthreads();
    if (s_go == 1) {
        const __half * src = mapped_f16 + static_cast<size_t>(target & 3u) * kArSlotElems;
        const int n4 = n_elems >> 2;
        const int stride = gridDim.x * blockDim.x;
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
            const uint2 u = reinterpret_cast<const uint2 *>(src)[i];
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&u.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&u.y));
            reinterpret_cast<float4 *>(dst_f32)[i] = make_float4(f0.x, f0.y, f1.x, f1.y);
        }
    }
    ar_reset_on_leave(sync, gridDim.x, 0);
}

__global__ void k_ar_pack_q8_out(const __half * __restrict__ local_f16,
                                 __half * __restrict__ self_mapped_f16,
                                 const StepParams * __restrict__ d_params,
                                 uint32_t seq_off, int32_t n_blocks) {
    __shared__ int8_t s_q[4][32];
    __shared__ __half s_d[4];
    const int wid  = threadIdx.x / kWaveSize;
    const int lane = threadIdx.x % kWaveSize;
    const int b    = blockIdx.x * 4 + wid;
    if (b >= n_blocks) return;

    const float v    = __half2float(local_f16[static_cast<size_t>(b) * 32 + lane]);
    const float amax = warp_reduce_max(fabsf(v));
    const float d    = amax / 127.0f;
    const float invd = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    s_q[wid][lane]   = static_cast<int8_t>(__float2int_rn(v * invd));
    if (lane == 0) s_d[wid] = __float2half(d);
    __syncthreads();

    const uint32_t seq = d_params->ar_seq_base + seq_off;
    uint8_t * base     = reinterpret_cast<uint8_t *>(self_mapped_f16 + static_cast<size_t>(seq & 3u) * kArSlotElems);
    uint4   * dst_q4   = reinterpret_cast<uint4 *>(base);
    __half  * dst_d    = reinterpret_cast<__half *>(base + static_cast<size_t>(n_blocks) * 32);

    if (threadIdx.x < 8) {
        const int blk_idx = blockIdx.x * 4 + (threadIdx.x >> 1);
        if (blk_idx < n_blocks) {
            dst_q4[static_cast<size_t>(blockIdx.x) * 8 + threadIdx.x] =
                reinterpret_cast<const uint4 *>(s_q)[threadIdx.x];
        }
    }
    if (threadIdx.x == 0) {
        const int b0 = blockIdx.x * 4;
        if (b0 + 3 < n_blocks) {
            reinterpret_cast<uint2 *>(dst_d)[blockIdx.x] = *reinterpret_cast<const uint2 *>(s_d);
        } else {
            for (int k = 0; k < 4 && b0 + k < n_blocks; ++k) dst_d[b0 + k] = s_d[k];
        }
    }
}

__global__ void k_ar_barrier(uint32_t * __restrict__ flag_self, const uint32_t * __restrict__ flag_peer,
                             uint32_t * __restrict__ ar_error,
                             const StepParams * __restrict__ d_params, uint32_t seq_off) {
    if (__hip_atomic_load(ar_error, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0) return;
    const uint32_t seq = d_params->ar_seq_base + seq_off;
    __threadfence_system();
    __hip_atomic_store(flag_self, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    const uint64_t t0 = static_cast<uint64_t>(wall_clock64());
    const uint64_t lim = d_params->ar_timeout_ticks;
    while (__hip_atomic_load(flag_peer, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {
        if (static_cast<uint64_t>(wall_clock64()) - t0 >= lim) {
            __hip_atomic_store(ar_error, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            return;
        }
    }
}

__global__ void k_ar_unpack_q8_sum(float * __restrict__ ar_sum,
                                   const __half * __restrict__ local_f16,
                                   const __half * __restrict__ peer_mapped_f16,
                                   const StepParams * __restrict__ d_params,
                                   uint32_t seq_off, int32_t n_blocks, int32_t add_to_res) {
    __shared__ int8_t s_q[4][32];
    __shared__ __half s_d[4];
    const int wid  = threadIdx.x / kWaveSize;
    const int lane = threadIdx.x % kWaveSize;
    const int b0   = blockIdx.x * 4;
    const int b    = b0 + wid;

    const uint32_t seq    = d_params->ar_seq_base + seq_off;
    const uint8_t * base  = reinterpret_cast<const uint8_t *>(peer_mapped_f16 + static_cast<size_t>(seq & 3u) * kArSlotElems);
    const uint4  * src_q4 = reinterpret_cast<const uint4 *>(base);
    const __half * src_d  = reinterpret_cast<const __half *>(base + static_cast<size_t>(n_blocks) * 32);

    if (threadIdx.x < 8) {
        const int blk_idx = b0 + (threadIdx.x >> 1);
        if (blk_idx < n_blocks) {
            reinterpret_cast<uint4 *>(s_q)[threadIdx.x] = src_q4[static_cast<size_t>(blockIdx.x) * 8 + threadIdx.x];
        }
    }
    if (threadIdx.x == 0) {
        if (b0 + 3 < n_blocks) {
            *reinterpret_cast<uint2 *>(s_d) = reinterpret_cast<const uint2 *>(src_d)[blockIdx.x];
        } else {
            for (int k = 0; k < 4 && b0 + k < n_blocks; ++k) s_d[k] = src_d[b0 + k];
        }
    }
    __syncthreads();

    if (b >= n_blocks) return;
    const size_t idx = static_cast<size_t>(b) * 32 + lane;
    const float pv   = __half2float(s_d[wid]) * static_cast<float>(s_q[wid][lane]);
    const float lv   = __half2float(local_f16[idx]);
    ar_sum[idx] = add_to_res ? (ar_sum[idx] + lv + pv) : (lv + pv);
}

// ============================================================================
// 3. Attention Prep: QK-Norm + rotate_half RoPE (local only) + KV Store
//    (Supports FP16 linear/ring AND fractional_q4 gs=32 for global layers!)
// ============================================================================
__global__ void k_glimmer_attn_prep(const float * __restrict__ q_in,
                                    const float * __restrict__ k_in,
                                    const float * __restrict__ v_in,
                                    const float * __restrict__ q_norm_w,
                                    const float * __restrict__ k_norm_w,
                                    float * __restrict__ q_out,
                                    __half * __restrict__ k_cache_f16,
                                    __half * __restrict__ v_cache_f16,
                                    uint8_t * __restrict__ k_cache_q4,
                                    __half * __restrict__ k_scale_q4,
                                    __half * __restrict__ k_off_q4,
                                    uint8_t * __restrict__ v_cache_q4,
                                    __half * __restrict__ v_scale_q4,
                                    __half * __restrict__ v_off_q4,
                                    int32_t n_head_local, int32_t n_kv, int32_t kv_cap,
                                    int32_t is_global, int32_t use_q4_kv, float eps,
                                    const StepParams * __restrict__ d_params) {
    constexpr int HD = 128;
    const int bt   = blockIdx.y;
    const int h    = blockIdx.x; // [0, n_head_local + n_kv + n_kv)
    const int lane = threadIdx.x; // 0..31 (each lane handles lane, lane+32, lane+64, lane+96)
    const int pos  = d_params->pos_start + bt;

    const int d0 = lane, d1 = lane + 32, d2 = lane + 64, d3 = lane + 96;

    if (h < n_head_local) {
        const size_t off = (static_cast<size_t>(bt) * n_head_local + h) * HD;
        float x0 = q_in[off + d0], x1 = q_in[off + d1], x2 = q_in[off + d2], x3 = q_in[off + d3];
        const float ss = warp_reduce_sum(x0*x0 + x1*x1 + x2*x2 + x3*x3);
        const float ir = rsqrtf(ss / static_cast<float>(HD) + eps);
        x0 *= ir * q_norm_w[d0];
        x1 *= ir * q_norm_w[d1];
        x2 *= ir * q_norm_w[d2];
        x3 *= ir * q_norm_w[d3];
        if (!is_global) {
            // Hugging Face rotate_half RoPE (half-split: pair i with i+64)
            const float f0 = powf(ModelConfig::kRopeThetaLocal, -static_cast<float>(2 * d0) / 128.0f);
            const float f1 = powf(ModelConfig::kRopeThetaLocal, -static_cast<float>(2 * d1) / 128.0f);
            float s0, c0, s1, c1;
            sincosf(static_cast<float>(pos) * f0, &s0, &c0);
            sincosf(static_cast<float>(pos) * f1, &s1, &c1);
            const float y0 = x0 * c0 - x2 * s0;
            const float y2 = x2 * c0 + x0 * s0;
            const float y1 = x1 * c1 - x3 * s1;
            const float y3 = x3 * c1 + x1 * s1;
            x0 = y0; x1 = y1; x2 = y2; x3 = y3;
        }
        q_out[off + d0] = x0;
        q_out[off + d1] = x1;
        q_out[off + d2] = x2;
        q_out[off + d3] = x3;
    } else if (h < n_head_local + n_kv) {
        const int kv_h   = h - n_head_local;
        const size_t in_off = (static_cast<size_t>(bt) * n_kv + kv_h) * HD;
        float x0 = k_in[in_off + d0], x1 = k_in[in_off + d1], x2 = k_in[in_off + d2], x3 = k_in[in_off + d3];
        const float ss = warp_reduce_sum(x0*x0 + x1*x1 + x2*x2 + x3*x3);
        const float ir = rsqrtf(ss / static_cast<float>(HD) + eps);
        x0 *= ir * k_norm_w[d0];
        x1 *= ir * k_norm_w[d1];
        x2 *= ir * k_norm_w[d2];
        x3 *= ir * k_norm_w[d3];
        if (!is_global) {
            const float f0 = powf(ModelConfig::kRopeThetaLocal, -static_cast<float>(2 * d0) / 128.0f);
            const float f1 = powf(ModelConfig::kRopeThetaLocal, -static_cast<float>(2 * d1) / 128.0f);
            float s0, c0, s1, c1;
            sincosf(static_cast<float>(pos) * f0, &s0, &c0);
            sincosf(static_cast<float>(pos) * f1, &s1, &c1);
            const float y0 = x0 * c0 - x2 * s0;
            const float y2 = x2 * c0 + x0 * s0;
            const float y1 = x1 * c1 - x3 * s1;
            const float y3 = x3 * c1 + x1 * s1;
            x0 = y0; x1 = y1; x2 = y2; x3 = y3;
        }
        const int slot = is_global ? pos : (pos % kv_cap);
        if (!use_q4_kv) {
            const size_t dst_off = (static_cast<size_t>(slot) * n_kv + kv_h) * HD;
            k_cache_f16[dst_off + d0] = __float2half_rn(x0);
            k_cache_f16[dst_off + d1] = __float2half_rn(x1);
            k_cache_f16[dst_off + d2] = __float2half_rn(x2);
            k_cache_f16[dst_off + d3] = __float2half_rn(x3);
        } else {
            // Exact Meta QAT fractional_q4 gs=32 (4 groups of 32 per head)
            const float xs[4] = { x0, x1, x2, x3 };
            const size_t g_base = (static_cast<size_t>(slot) * n_kv + kv_h) * 4;
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const float v    = xs[g];
                const float lo   = warp_reduce_min(v);
                const float hi   = warp_reduce_max(v);
                const float span = (hi - lo > 0.0f) ? (hi - lo) : fabsf(hi);
                const float sc_r = fmaxf(span / 15.0f, 5.960464477539063e-8f);
                const float sc   = __half2float(__float2half_rn(sc_r));
                const float sc_s = (sc > 0.0f) ? sc : sc_r;
                const float off  = __half2float(__float2half_rn(lo / sc_s));
                const int   q    = max(0, min(15, __float2int_rn(v / sc_s - off)));
                const int   q_hi = __shfl_down(q, 16, kWaveSize);
                if (lane < 16) {
                    k_cache_q4[(g_base + g) * 16 + lane] = static_cast<uint8_t>((q & 0x0F) | ((q_hi & 0x0F) << 4));
                }
                if (lane == 0) {
                    k_scale_q4[g_base + g] = __float2half_rn(sc_s);
                    k_off_q4[g_base + g]   = __float2half_rn(off);
                }
            }
        }
    } else {
        const int kv_h   = h - n_head_local - n_kv;
        const size_t in_off = (static_cast<size_t>(bt) * n_kv + kv_h) * HD;
        const int slot = is_global ? pos : (pos % kv_cap);
        const float x0 = v_in[in_off + d0], x1 = v_in[in_off + d1], x2 = v_in[in_off + d2], x3 = v_in[in_off + d3];
        if (!use_q4_kv) {
            const size_t dst_off = (static_cast<size_t>(slot) * n_kv + kv_h) * HD;
            v_cache_f16[dst_off + d0] = __float2half_rn(x0);
            v_cache_f16[dst_off + d1] = __float2half_rn(x1);
            v_cache_f16[dst_off + d2] = __float2half_rn(x2);
            v_cache_f16[dst_off + d3] = __float2half_rn(x3);
        } else {
            const float xs[4] = { x0, x1, x2, x3 };
            const size_t g_base = (static_cast<size_t>(slot) * n_kv + kv_h) * 4;
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const float v    = xs[g];
                const float lo   = warp_reduce_min(v);
                const float hi   = warp_reduce_max(v);
                const float span = (hi - lo > 0.0f) ? (hi - lo) : fabsf(hi);
                const float sc_r = fmaxf(span / 15.0f, 5.960464477539063e-8f);
                const float sc   = __half2float(__float2half_rn(sc_r));
                const float sc_s = (sc > 0.0f) ? sc : sc_r;
                const float off  = __half2float(__float2half_rn(lo / sc_s));
                const int   q    = max(0, min(15, __float2int_rn(v / sc_s - off)));
                const int   q_hi = __shfl_down(q, 16, kWaveSize);
                if (lane < 16) {
                    v_cache_q4[(g_base + g) * 16 + lane] = static_cast<uint8_t>((q & 0x0F) | ((q_hi & 0x0F) << 4));
                }
                if (lane == 0) {
                    v_scale_q4[g_base + g] = __float2half_rn(sc_s);
                    v_off_q4[g_base + g]   = __float2half_rn(off);
                }
            }
        }
    }
}

// ============================================================================
// 4. Split-K Decode Attention (FP16 & fractional_q4 gs=32 global KV)
//    1 warp per Q-head; blockIdx.x = kv_h, blockIdx.y = split.
//    4 waves (128 threads) per CTA = 4 Q heads sharing one kv_h in LDS (TK=8 tokens).
//    Each lane holds 4 head dims (d = lane, lane+32, lane+64, lane+96) for exact Q4 alignment.
// ============================================================================
template <int B, bool USE_Q4>
__global__ void k_glimmer_decode_splitk(const float * __restrict__ q,
                                        const __half * __restrict__ k_f16, const __half * __restrict__ v_f16,
                                        const uint8_t * __restrict__ k_q4, const __half * __restrict__ ks_q4, const __half * __restrict__ ko_q4,
                                        const uint8_t * __restrict__ v_q4, const __half * __restrict__ vs_q4, const __half * __restrict__ vo_q4,
                                        float * __restrict__ split_o, float * __restrict__ split_ml,
                                        int32_t n_head_local, int32_t q_head_off, int32_t n_kv, int32_t qpkv_global, int32_t kv_cap,
                                        int32_t is_global, int32_t n_splits,
                                        const StepParams * __restrict__ d_params) {
    constexpr int   HD    = 128;
    constexpr int   TK    = 8;
    constexpr float SCALE = ModelConfig::kAttnScale;
    constexpr float LOG2E = 1.4426950408889634f;

    const int tid      = threadIdx.x;
    const int wid      = tid >> 5;
    const int lane     = tid & 31;
    const int h0       = blockIdx.x * 4;
    const int h        = h0 + wid;
    const int sp       = blockIdx.y;
    const bool active  = (h < n_head_local);
    const int h_last   = min(h0 + 3, n_head_local - 1);
    const int kv_h0    = (q_head_off + h0) / qpkv_global;
    const int kv_h_end = (q_head_off + h_last) / qpkv_global;
    const bool shared_kv = (kv_h0 == kv_h_end);

    const int pos_start = d_params->pos_start;
    const int max_seq   = pos_start + B;
    const int win_lo    = is_global ? 0 : max(0, pos_start + 1 - ModelConfig::kSlidingWindow);
    const int total_len = max_seq - win_lo;
    const int chunk     = (total_len + n_splits - 1) / n_splits;
    const int t_start   = win_lo + sp * chunk;
    const int t_end     = min(max_seq, t_start + chunk);

    if (t_start >= t_end) {
        if (active && lane == 0) {
#pragma unroll
            for (int bt = 0; bt < B; ++bt) {
                const size_t sp_idx = (static_cast<size_t>(bt) * n_head_local + h) * n_splits + sp;
                split_ml[sp_idx * 2 + 0] = -1e30f;
                split_ml[sp_idx * 2 + 1] = 0.0f;
            }
        }
        return;
    }

    const int d0 = lane, d1 = lane + 32, d2 = lane + 64, d3 = lane + 96;
    const size_t q_stride  = static_cast<size_t>(n_head_local) * HD;
    const size_t kv_stride = static_cast<size_t>(n_kv) * HD;

    float qr[B][4], acc[B][4], m_max[B], l_sum[B];
    if (active) {
#pragma unroll
        for (int bt = 0; bt < B; ++bt) {
            const float * qp = q + static_cast<size_t>(bt) * q_stride + h * HD;
            qr[bt][0] = qp[d0] * SCALE; qr[bt][1] = qp[d1] * SCALE;
            qr[bt][2] = qp[d2] * SCALE; qr[bt][3] = qp[d3] * SCALE;
            m_max[bt] = -1e30f; l_sum[bt] = 0.0f;
            acc[bt][0] = acc[bt][1] = acc[bt][2] = acc[bt][3] = 0.0f;
        }
    }

    __shared__ float s_k[TK][HD];
    __shared__ float s_v[TK][HD];

    if (shared_kv) {
        for (int t0 = t_start; t0 < t_end; t0 += TK) {
            const int n_valid = min(TK, t_end - t0);
            if constexpr (USE_Q4) {
                const int grp_id = tid >> 2;      // 0..31 -> 8 tokens x 4 groups
                const int tk     = grp_id >> 2;   // 0..7
                const int g      = grp_id & 3;    // 0..3
                const int sub    = tid & 3;       // 0..3 (4 bytes = 8 nibbles)
                if (tk < n_valid) {
                    const int t = t0 + tk;
                    const int slot = is_global ? t : (t % kv_cap);
                    const size_t gidx = (static_cast<size_t>(slot) * n_kv + kv_h0) * 4 + g;
                    const float ks = __half2float(ks_q4[gidx]);
                    const float ko = __half2float(ko_q4[gidx]);
                    const uint32_t kword = *reinterpret_cast<const uint32_t *>(&k_q4[gidx * 16 + sub * 4]);
                    const float vs = __half2float(vs_q4[gidx]);
                    const float vo = __half2float(vo_q4[gidx]);
                    const uint32_t vword = *reinterpret_cast<const uint32_t *>(&v_q4[gidx * 16 + sub * 4]);
                    const int d_base = g * 32 + sub * 4;
#pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const uint32_t kb = (kword >> (b * 8)) & 0xFFu;
                        s_k[tk][d_base + b]      = (static_cast<float>(kb & 0x0Fu) + ko) * ks;
                        s_k[tk][d_base + 16 + b] = (static_cast<float>(kb >> 4)    + ko) * ks;
                        const uint32_t vb = (vword >> (b * 8)) & 0xFFu;
                        s_v[tk][d_base + b]      = (static_cast<float>(vb & 0x0Fu) + vo) * vs;
                        s_v[tk][d_base + 16 + b] = (static_cast<float>(vb >> 4)    + vo) * vs;
                    }
                }
            } else {
                const int tk = tid >> 4; // 0..7
                const int j  = tid & 15; // 0..15 -> 8 dims
                if (tk < n_valid) {
                    const int t = t0 + tk;
                    const int slot = is_global ? t : (t % kv_cap);
                    const int d_base = j * 8;
                    const size_t off = static_cast<size_t>(slot) * kv_stride + kv_h0 * HD + d_base;
                    const __half2 * kp = reinterpret_cast<const __half2 *>(k_f16 + off);
                    const __half2 * vp = reinterpret_cast<const __half2 *>(v_f16 + off);
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        const float2 kf = __half22float2(kp[u]);
                        const float2 vf = __half22float2(vp[u]);
                        s_k[tk][d_base + u * 2 + 0] = kf.x;
                        s_k[tk][d_base + u * 2 + 1] = kf.y;
                        s_v[tk][d_base + u * 2 + 0] = vf.x;
                        s_v[tk][d_base + u * 2 + 1] = vf.y;
                    }
                }
            }
            __syncthreads();

            if (active) {
                for (int tk = 0; tk < n_valid; ++tk) {
                    const int t = t0 + tk;
                    const float kv0 = s_k[tk][d0], kv1 = s_k[tk][d1], kv2 = s_k[tk][d2], kv3 = s_k[tk][d3];
                    const float vv0 = s_v[tk][d0], vv1 = s_v[tk][d1], vv2 = s_v[tk][d2], vv3 = s_v[tk][d3];
#pragma unroll
                    for (int bt = 0; bt < B; ++bt) {
                        const int pq = pos_start + bt;
                        if (t <= pq && (is_global || (pq - t) < ModelConfig::kSlidingWindow)) {
                            const float dot   = qr[bt][0]*kv0 + qr[bt][1]*kv1 + qr[bt][2]*kv2 + qr[bt][3]*kv3;
                            const float score = warp_reduce_sum(dot);
                            const float m_new = fmaxf(m_max[bt], score);
                            const float eo    = exp2f((m_max[bt] - m_new) * LOG2E);
                            const float ec    = exp2f((score - m_new) * LOG2E);
                            acc[bt][0] = fmaf(ec, vv0, acc[bt][0] * eo);
                            acc[bt][1] = fmaf(ec, vv1, acc[bt][1] * eo);
                            acc[bt][2] = fmaf(ec, vv2, acc[bt][2] * eo);
                            acc[bt][3] = fmaf(ec, vv3, acc[bt][3] * eo);
                            l_sum[bt]  = l_sum[bt] * eo + ec;
                            m_max[bt]  = m_new;
                        }
                    }
                }
            }
            __syncthreads();
        }
    } else if (active) {
        const int kv_h = (q_head_off + h) / qpkv_global;
        const int l16 = lane & 15, hi_nib = lane >> 4;
        for (int t = t_start; t < t_end; ++t) {
            const int slot = is_global ? t : (t % kv_cap);
            float kv0, kv1, kv2, kv3, vv0, vv1, vv2, vv3;
            if constexpr (!USE_Q4) {
                const size_t off = static_cast<size_t>(slot) * kv_stride + kv_h * HD;
                kv0 = __half2float(k_f16[off + d0]); kv1 = __half2float(k_f16[off + d1]);
                kv2 = __half2float(k_f16[off + d2]); kv3 = __half2float(k_f16[off + d3]);
                vv0 = __half2float(v_f16[off + d0]); vv1 = __half2float(v_f16[off + d1]);
                vv2 = __half2float(v_f16[off + d2]); vv3 = __half2float(v_f16[off + d3]);
            } else {
                const size_t gb = (static_cast<size_t>(slot) * n_kv + kv_h) * 4;
                float kd[4], vd[4];
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const uint8_t kb = k_q4[(gb + g) * 16 + l16];
                    const int kq = hi_nib ? (kb >> 4) : (kb & 0x0F);
                    kd[g] = (static_cast<float>(kq) + __half2float(ko_q4[gb + g])) * __half2float(ks_q4[gb + g]);
                    const uint8_t vb = v_q4[(gb + g) * 16 + l16];
                    const int vq = hi_nib ? (vb >> 4) : (vb & 0x0F);
                    vd[g] = (static_cast<float>(vq) + __half2float(vo_q4[gb + g])) * __half2float(vs_q4[gb + g]);
                }
                kv0 = kd[0]; kv1 = kd[1]; kv2 = kd[2]; kv3 = kd[3];
                vv0 = vd[0]; vv1 = vd[1]; vv2 = vd[2]; vv3 = vd[3];
            }
#pragma unroll
            for (int bt = 0; bt < B; ++bt) {
                const int pq = pos_start + bt;
                if (t <= pq && (is_global || (pq - t) < ModelConfig::kSlidingWindow)) {
                    const float dot   = qr[bt][0]*kv0 + qr[bt][1]*kv1 + qr[bt][2]*kv2 + qr[bt][3]*kv3;
                    const float score = warp_reduce_sum(dot);
                    const float m_new = fmaxf(m_max[bt], score);
                    const float eo    = exp2f((m_max[bt] - m_new) * LOG2E);
                    const float ec    = exp2f((score - m_new) * LOG2E);
                    acc[bt][0] = fmaf(ec, vv0, acc[bt][0] * eo);
                    acc[bt][1] = fmaf(ec, vv1, acc[bt][1] * eo);
                    acc[bt][2] = fmaf(ec, vv2, acc[bt][2] * eo);
                    acc[bt][3] = fmaf(ec, vv3, acc[bt][3] * eo);
                    l_sum[bt]  = l_sum[bt] * eo + ec;
                    m_max[bt]  = m_new;
                }
            }
        }
    }

    if (active) {
#pragma unroll
        for (int bt = 0; bt < B; ++bt) {
            const size_t sp_idx = (static_cast<size_t>(bt) * n_head_local + h) * n_splits + sp;
            if (lane == 0) {
                split_ml[sp_idx * 2 + 0] = m_max[bt];
                split_ml[sp_idx * 2 + 1] = l_sum[bt];
            }
            float * dst = split_o + sp_idx * HD;
            dst[d0] = acc[bt][0]; dst[d1] = acc[bt][1];
            dst[d2] = acc[bt][2]; dst[d3] = acc[bt][3];
        }
    }
}

__global__ void k_glimmer_decode_reduce_gated(const float * __restrict__ split_o,
                                              const float * __restrict__ split_ml,
                                              const float * __restrict__ gate,
                                              float * __restrict__ out,
                                              int32_t n_head_local, int32_t n_splits) {
    constexpr int HD = 128;
    const int h = blockIdx.x, bt = blockIdx.y, d = threadIdx.x;
    const size_t base_sp = (static_cast<size_t>(bt) * n_head_local + h) * n_splits;
    float m_max = -1e30f;
    for (int s = 0; s < n_splits; ++s)
        if (split_ml[(base_sp + s) * 2 + 1] > 0.0f) m_max = fmaxf(m_max, split_ml[(base_sp + s) * 2 + 0]);
    float l_sum = 0.0f, acc = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float ls = split_ml[(base_sp + s) * 2 + 1];
        if (ls > 0.0f) {
            const float w = expf(split_ml[(base_sp + s) * 2 + 0] - m_max);
            l_sum += ls * w;
            acc   += split_o[(base_sp + s) * HD + d] * w;
        }
    }
    const size_t oidx = (static_cast<size_t>(bt) * n_head_local + h) * HD + d;
    out[oidx] = (acc / l_sum) * sigmoid_f(gate[oidx]);
}

// ============================================================================
// 4b. GQA-Shared FP16 WMMA FlashDecoding (Split-KV for Global Layers)
//     Each CTA covers one KV head and up to 8 (compact) or 16 local Q heads.
//     8 waves = 256 threads = 2 query-tile groups (wg=0..1) x 4 waves/group (32 dims/wave).
//     Each CTA reads a [16,128] K/V tile once for its assigned queries.
// ============================================================================
template <int B, bool USE_Q4, bool Compact = false>
__global__ void k_glimmer_decode_splitk_wmma(const float * __restrict__ q,
                                             const __half * __restrict__ k_f16, const __half * __restrict__ v_f16,
                                             const uint8_t * __restrict__ k_q4, const __half * __restrict__ ks_q4, const __half * __restrict__ ko_q4,
                                             const uint8_t * __restrict__ v_q4, const __half * __restrict__ vs_q4, const __half * __restrict__ vo_q4,
                                             float * __restrict__ split_o, float * __restrict__ split_ml,
                                             int32_t n_head_local, int32_t q_head_off, int32_t n_kv, int32_t qpkv_global, int32_t kv_cap,
                                             int32_t is_global, int32_t n_splits,
                                             const StepParams * __restrict__ d_params) {
    constexpr int   HD    = 128;
    constexpr float SCALE = ModelConfig::kAttnScale;
    constexpr float LOG2E = 1.4426950408889634f;

    // Compact blocks process eight Q heads at B=4. Split at global
    // eight-head boundaries so a block never straddles two KV heads.
    constexpr int MaxQueries = Compact ? 32 : 64;
    const int heads_per_block = Compact ? 8 : qpkv_global;
    const int group = q_head_off / heads_per_block + blockIdx.x;
    const int kv_h = (group * heads_per_block) / qpkv_global;
    const int h_beg = max(0, group * heads_per_block - q_head_off);
    const int h_end = min(n_head_local, (group + 1) * heads_per_block - q_head_off);
    const int n_h      = h_end - h_beg;
    const int M        = n_h * B; // <= 64
    const int sp       = blockIdx.y;

    const int pos_start = d_params->pos_start;
    const int max_seq   = pos_start + B;
    const int win_lo    = is_global ? 0 : max(0, pos_start + 1 - ModelConfig::kSlidingWindow);
    const int total_len = max_seq - win_lo;
    const int chunk     = (total_len + n_splits - 1) / n_splits;
    const int t_start   = win_lo + sp * chunk;
    const int t_end     = min(max_seq, t_start + chunk);

    const int tid  = threadIdx.x; // 0..255
    if (t_start >= t_end) {
        if (tid < M) {
            const int bt = tid % B;
            const int h  = h_beg + (tid / B);
            const size_t sp_idx = (static_cast<size_t>(bt) * n_head_local + h) * n_splits + sp;
            split_ml[sp_idx * 2 + 0] = -1e30f;
            split_ml[sp_idx * 2 + 1] = 0.0f;
        }
        return;
    }

    __shared__ _Float16 s_q[Compact ? 1 : MaxQueries][HD + 8];
    __shared__ _Float16 s_k[16][HD + 8];
    __shared__ _Float16 s_v[16][HD + 8];
    __shared__ float    s_sc[2][4][16][16];
    __shared__ _Float16 s_p[2][16][16];
    __shared__ float    s_m[MaxQueries];
    __shared__ float    s_l[MaxQueries];
    __shared__ float    s_eo[2][16];

    const int wg   = tid >> 7;       // 0..1
    const int wid  = (tid >> 5) & 3; // 0..3 (32 dims per wave)
    const int lane = tid & 31;
    const int r    = lane & 15;
    [[maybe_unused]] const int kh = lane >> 4;

    const size_t q_stride  = static_cast<size_t>(n_head_local) * HD;
    const size_t kv_stride = static_cast<size_t>(n_kv) * HD;

    // In the single-pass layout each wave can hold its Q fragments in
    // registers across all KV tiles. Match the WMMA operand layout on RDNA3/4.
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr int fragment = 8;
    f16x8_t query[2] = {};
#else
    constexpr int fragment = 16;
    f16x16_t query[2] = {};
#endif
    if constexpr (Compact) {
        const int m = wg * 16 + r;
        if (m < M) {
            const int h = h_beg + m / B;
            const size_t base = (m % B) * q_stride + h * HD + wid * 32 + (kh * fragment) % 16;
#pragma unroll
            for (int di = 0; di < 2; ++di) {
#pragma unroll
                for (int j = 0; j < fragment; ++j)
                    query[di][j] = static_cast<_Float16>(q[base + di * 16 + j] * SCALE);
            }
        }
    } else {
        for (int idx = tid; idx < MaxQueries * HD; idx += 256) {
            const int m = idx >> 7;
            const int d = idx & 127;
            if (m < M) {
                const int bt = m % B;
                const int h  = h_beg + (m / B);
                s_q[m][d] = static_cast<_Float16>(q[static_cast<size_t>(bt) * q_stride + h * HD + d] * SCALE);
            } else {
                s_q[m][d] = static_cast<_Float16>(0.0f);
            }
        }
    }
    if (tid < MaxQueries) {
        s_m[tid] = -1e30f;
        s_l[tid] = 0.0f;
    }
    __syncthreads();

    f32x8_t o_acc[MaxQueries / 32][2];
#pragma unroll
    for (int pass = 0; pass < MaxQueries / 32; ++pass) {
        o_acc[pass][0] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        o_acc[pass][1] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    }

    const int d_wave  = wid * 32;
    const int n_pass  = (!Compact && M > 32) ? 2 : 1;

    for (int t0 = t_start; t0 < t_end; t0 += 16) {
        const int n_valid = min(16, t_end - t0);
        if constexpr (USE_Q4) {
            const int grp_id = tid >> 2;    // 0..63 -> 16 tokens x 4 groups
            const int kv     = grp_id >> 2; // 0..15
            const int gr     = grp_id & 3;  // 0..3
            const int sub    = tid & 3;     // 0..3 (4 bytes = 8 nibbles)
            const int d_base = gr * 32 + sub * 4;
            if (kv < n_valid) {
                const int t    = t0 + kv;
                const int slot = is_global ? t : (t % kv_cap);
                const size_t gidx = (static_cast<size_t>(slot) * n_kv + kv_h) * 4 + gr;
                const float ks = __half2float(ks_q4[gidx]);
                const float ko = __half2float(ko_q4[gidx]);
                const uint32_t kword = *reinterpret_cast<const uint32_t *>(&k_q4[gidx * 16 + sub * 4]);
                const float vs = __half2float(vs_q4[gidx]);
                const float vo = __half2float(vo_q4[gidx]);
                const uint32_t vword = *reinterpret_cast<const uint32_t *>(&v_q4[gidx * 16 + sub * 4]);
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const uint32_t kb = (kword >> (b * 8)) & 0xFFu;
                    s_k[kv][d_base + b]      = static_cast<_Float16>((static_cast<float>(kb & 0x0Fu) + ko) * ks);
                    s_k[kv][d_base + 16 + b] = static_cast<_Float16>((static_cast<float>(kb >> 4)    + ko) * ks);
                    const uint32_t vb = (vword >> (b * 8)) & 0xFFu;
                    s_v[kv][d_base + b]      = static_cast<_Float16>((static_cast<float>(vb & 0x0Fu) + vo) * vs);
                    s_v[kv][d_base + 16 + b] = static_cast<_Float16>((static_cast<float>(vb >> 4)    + vo) * vs);
                }
            } else {
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    s_k[kv][d_base + b]      = static_cast<_Float16>(0.0f);
                    s_k[kv][d_base + 16 + b] = static_cast<_Float16>(0.0f);
                    s_v[kv][d_base + b]      = static_cast<_Float16>(0.0f);
                    s_v[kv][d_base + 16 + b] = static_cast<_Float16>(0.0f);
                }
            }
        } else {
            const int kv     = tid >> 4; // 0..15
            const int j      = tid & 15; // 0..15 -> 8 dims
            const int d_base = j * 8;
            if (kv < n_valid) {
                const int t    = t0 + kv;
                const int slot = is_global ? t : (t % kv_cap);
                const size_t off = static_cast<size_t>(slot) * kv_stride + kv_h * HD + d_base;
                *reinterpret_cast<uint4 *>(&s_k[kv][d_base]) = *reinterpret_cast<const uint4 *>(k_f16 + off);
                *reinterpret_cast<uint4 *>(&s_v[kv][d_base]) = *reinterpret_cast<const uint4 *>(v_f16 + off);
            } else {
                const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4 *>(&s_k[kv][d_base]) = zero;
                *reinterpret_cast<uint4 *>(&s_v[kv][d_base]) = zero;
            }
        }
        __syncthreads();

        for (int pass = 0; pass < n_pass; ++pass) {
            const int qb     = pass * 2 + wg;
            const int q_base = qb * 16;

            // S = K[16 kv x 16 d] @ Q[16 q x 16 d]^T -> D[row = kv, col = q_tok]
            f32x8_t sc = { 0, 0, 0, 0, 0, 0, 0, 0 };
#pragma unroll
            for (int di = 0; di < 2; ++di) {
                const int d0 = d_wave + di * 16;
#if defined(__gfx1200__) || defined(__gfx1201__)
                const f16x8_t ka   = *reinterpret_cast<const f16x8_t *>(&s_k[r][d0 + kh * 8]);
                const f16x8_t qb_v = Compact ? query[di] : *reinterpret_cast<const f16x8_t *>(&s_q[q_base + r][d0 + kh * 8]);
#else
                const f16x16_t ka   = *reinterpret_cast<const f16x16_t *>(&s_k[r][d0]);
                const f16x16_t qb_v = Compact ? query[di] : *reinterpret_cast<const f16x16_t *>(&s_q[q_base + r][d0]);
#endif
                sc = wmma_f16_16x16x16(ka, qb_v, sc);
            }
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                s_sc[wg][wid][wmma_row(lane, l)][r] = sc[l];
            }
            __syncthreads();

            // Online softmax: 2 groups x 16 queries = 32 threads in parallel
            if (wid == 0 && lane < 16) {
                const int qt    = lane;
                const int m_idx = q_base + qt;
                if (m_idx < M) {
                    const int bt = m_idx % B;
                    const int pq = pos_start + bt;
                    float m_tile = -1e30f;
                    float vals[16];
#pragma unroll
                    for (int kv = 0; kv < 16; ++kv) {
                        const int pk = t0 + kv;
                        const bool ok = (kv < n_valid) && (pk <= pq) && (is_global || (pq - pk) < ModelConfig::kSlidingWindow);
                        if (ok) {
                            const float v = s_sc[wg][0][kv][qt] + s_sc[wg][1][kv][qt] +
                                            s_sc[wg][2][kv][qt] + s_sc[wg][3][kv][qt];
                            vals[kv] = v;
                            m_tile = fmaxf(m_tile, v);
                        } else {
                            vals[kv] = -1e30f;
                        }
                    }
                    const float m_old = s_m[m_idx];
                    const float m_new = fmaxf(m_old, m_tile);
                    const float eo    = (m_old > -1e29f) ? exp2f((m_old - m_new) * LOG2E) : 0.0f;
                    float ls = s_l[m_idx] * eo;
#pragma unroll
                    for (int kv = 0; kv < 16; ++kv) {
                        const float p = (vals[kv] > -1e29f) ? exp2f((vals[kv] - m_new) * LOG2E) : 0.0f;
                        s_p[wg][qt][kv] = static_cast<_Float16>(p);
                        ls += p;
                    }
                    s_eo[wg][qt] = eo;
                    s_m[m_idx]   = m_new;
                    s_l[m_idx]   = ls;
                } else {
                    s_eo[wg][qt] = 1.0f;
#pragma unroll
                    for (int kv = 0; kv < 16; ++kv) s_p[wg][qt][kv] = static_cast<_Float16>(0.0f);
                }
            }
            __syncthreads();

            // Rescale o_acc by eo and accumulate O += P[16 q x 16 kv] @ V[16 kv x 16 d]
#pragma unroll
            for (int c = 0; c < 2; ++c) {
#pragma unroll
                for (int l = 0; l < 8; ++l) o_acc[pass][c][l] *= s_eo[wg][wmma_row(lane, l)];
            }
#if defined(__gfx1200__) || defined(__gfx1201__)
            const f16x8_t pa = *reinterpret_cast<const f16x8_t *>(&s_p[wg][r][kh * 8]);
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                f16x8_t vb;
                const int dcol = d_wave + c * 16 + r;
#pragma unroll
                for (int i = 0; i < 8; ++i) vb[i] = s_v[kh * 8 + i][dcol];
                o_acc[pass][c] = wmma_f16_16x16x16(pa, vb, o_acc[pass][c]);
            }
#else
            const f16x16_t pa = *reinterpret_cast<const f16x16_t *>(&s_p[wg][r][0]);
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                f16x16_t vb;
                const int dcol = d_wave + c * 16 + r;
#pragma unroll
                for (int i = 0; i < 16; ++i) vb[i] = s_v[i][dcol];
                o_acc[pass][c] = wmma_f16_16x16x16(pa, vb, o_acc[pass][c]);
            }
#endif
            __syncthreads();
        }
    }

    // Write split_o and split_ml
    for (int pass = 0; pass < n_pass; ++pass) {
        const int qb     = pass * 2 + wg;
        const int q_base = qb * 16;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int dcol = d_wave + c * 16 + r;
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int m_idx = q_base + wmma_row(lane, l);
                if (m_idx < M) {
                    const int bt = m_idx % B;
                    const int h  = h_beg + (m_idx / B);
                    const size_t sp_idx = (static_cast<size_t>(bt) * n_head_local + h) * n_splits + sp;
                    split_o[sp_idx * HD + dcol] = o_acc[pass][c][l];
                }
            }
        }
    }
    if (tid < M) {
        const int bt = tid % B;
        const int h  = h_beg + (tid / B);
        const size_t sp_idx = (static_cast<size_t>(bt) * n_head_local + h) * n_splits + sp;
        split_ml[sp_idx * 2 + 0] = s_m[tid];
        split_ml[sp_idx * 2 + 1] = s_l[tid];
    }
}

// ============================================================================
// 5. Native RDNA3 & RDNA4 FP16 WMMA FlashAttention-2 Prefill (head_dim=128)
//    4 waves = 128 threads, 32 head dims per wave (2 x 16x16 tiles).
//    Templated over BQ (16 * BQ queries per CTA) to amortise K/V tile reads 2x-4x.
//    Supports Local SWA-2048 ring buffer AND Global FP16 / fractional_q4 gs=32.
// ============================================================================
template <bool USE_Q4, int BQ>
__global__ void k_glimmer_prefill_wmma(const float * __restrict__ q,
                                       const float * __restrict__ gate,
                                       const __half * __restrict__ k_f16, const __half * __restrict__ v_f16,
                                       const uint8_t * __restrict__ k_q4, const __half * __restrict__ ks_q4, const __half * __restrict__ ko_q4,
                                       const uint8_t * __restrict__ v_q4, const __half * __restrict__ vs_q4, const __half * __restrict__ vo_q4,
                                       float * __restrict__ out,
                                       int32_t n_head_local, int32_t q_head_off, int32_t n_kv, int32_t qpkv_global, int32_t kv_cap,
                                       int32_t is_global, const StepParams * __restrict__ d_params,
                                       int32_t batch) {
    constexpr int   HD    = 128;
    constexpr int   QT    = 16 * BQ;
    constexpr float SCALE = ModelConfig::kAttnScale;
    constexpr float LOG2E = 1.4426950408889634f;

    __shared__ _Float16 s_q[QT][HD + 8];
    __shared__ _Float16 s_k[16][HD + 8];
    __shared__ _Float16 s_v[16][HD + 8];
    __shared__ float    s_sc[4][16][16];
    __shared__ _Float16 s_p[16][16];
    __shared__ float    s_m[QT];
    __shared__ float    s_l[QT];
    __shared__ float    s_eo[16];

    const int h    = blockIdx.x;
    const int kv_h = (q_head_off + h) / qpkv_global;
    const int bt0  = blockIdx.y * QT;
    const int n_q  = min(QT, batch - bt0);

    const int tid  = threadIdx.x; // 0..127
    const int wid  = tid >> 5;    // 0..3 (32 dims per wave)
    const int lane = tid & 31;
    const int r    = lane & 15;
    [[maybe_unused]] const int kh = lane >> 4;

    const size_t q_stride  = static_cast<size_t>(n_head_local) * HD;
    const size_t kv_stride = static_cast<size_t>(n_kv) * HD;

    for (int idx = tid; idx < QT * HD; idx += 128) {
        const int qt = idx >> 7;
        const int d  = idx & 127;
        s_q[qt][d] = (qt < n_q) ? static_cast<_Float16>(q[static_cast<size_t>(bt0 + qt) * q_stride + h * HD + d] * SCALE)
                                : static_cast<_Float16>(0.0f);
    }
    if (tid < QT) { s_m[tid] = -1e30f; s_l[tid] = 0.0f; }
    __syncthreads();

    f32x8_t o_acc[BQ][2];
#pragma unroll
    for (int qb = 0; qb < BQ; ++qb) {
        o_acc[qb][0] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        o_acc[qb][1] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    }

    const int d_wave     = wid * 32;
    const int pos_q0     = d_params->pos_start + bt0;
    const int max_kv_len = pos_q0 + n_q;
    const int min_kv_pos = is_global ? 0 : max(0, pos_q0 - (ModelConfig::kSlidingWindow - 1));
    const int t_begin    = (min_kv_pos / 16) * 16;

    for (int t0 = t_begin; t0 < max_kv_len; t0 += 16) {
        const int n_valid = min(16, max_kv_len - t0);
        // Load K & V tiles [16, 128] into shared memory ONCE for all 16 * BQ queries
        for (int idx = tid; idx < 16 * HD; idx += 128) {
            const int kv = idx >> 7;
            const int d  = idx & 127;
            if (kv < n_valid && (t0 + kv) >= min_kv_pos) {
                const int slot = is_global ? (t0 + kv) : ((t0 + kv) % kv_cap);
                if constexpr (!USE_Q4) {
                    const size_t off = static_cast<size_t>(slot) * kv_stride + kv_h * HD + d;
                    s_k[kv][d] = static_cast<_Float16>(__half2float(k_f16[off]));
                    s_v[kv][d] = static_cast<_Float16>(__half2float(v_f16[off]));
                } else {
                    const int g = d >> 5, j = d & 31;
                    const int jb = j & 15, hi = j >> 4;
                    const size_t gidx = (static_cast<size_t>(slot) * n_kv + kv_h) * 4 + g;
                    const uint8_t kb = k_q4[gidx * 16 + jb];
                    const int kq = hi ? (kb >> 4) : (kb & 0x0F);
                    s_k[kv][d] = static_cast<_Float16>((static_cast<float>(kq) + __half2float(ko_q4[gidx])) * __half2float(ks_q4[gidx]));
                    const uint8_t vb = v_q4[gidx * 16 + jb];
                    const int vq = hi ? (vb >> 4) : (vb & 0x0F);
                    s_v[kv][d] = static_cast<_Float16>((static_cast<float>(vq) + __half2float(vo_q4[gidx])) * __half2float(vs_q4[gidx]));
                }
            } else {
                s_k[kv][d] = static_cast<_Float16>(0.0f);
                s_v[kv][d] = static_cast<_Float16>(0.0f);
            }
        }
        __syncthreads();

#pragma unroll
        for (int qb = 0; qb < BQ; ++qb) {
            const int q_base  = qb * 16;
            const int n_q_sub = min(16, max(0, n_q - q_base));
            if (n_q_sub <= 0 || t0 >= pos_q0 + q_base + n_q_sub) continue;

            // S = K[16 kv x 16 d] @ Q[16 q x 16 d]^T -> D[row = kv, col = q_tok]
            f32x8_t sc = { 0, 0, 0, 0, 0, 0, 0, 0 };
#pragma unroll
            for (int di = 0; di < 2; ++di) {
                const int d0 = d_wave + di * 16;
#if defined(__gfx1200__) || defined(__gfx1201__)
                const f16x8_t ka = *reinterpret_cast<const f16x8_t *>(&s_k[r][d0 + kh * 8]);
                const f16x8_t qb_v = *reinterpret_cast<const f16x8_t *>(&s_q[q_base + r][d0 + kh * 8]);
#else
                const f16x16_t ka = *reinterpret_cast<const f16x16_t *>(&s_k[r][d0]);
                const f16x16_t qb_v = *reinterpret_cast<const f16x16_t *>(&s_q[q_base + r][d0]);
#endif
                sc = wmma_f16_16x16x16(ka, qb_v, sc);
            }
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                s_sc[wid][wmma_row(lane, l)][r] = sc[l]; // [kv][q]
            }
            __syncthreads();

            // Online softmax per query token (16 threads, 1 per query)
            if (tid < 16) {
                const int qt = tid;
                if (qt < n_q_sub) {
                    const int pq = pos_q0 + q_base + qt;
                    float m_tile = -1e30f;
                    float vals[16];
                    for (int kv = 0; kv < 16; ++kv) {
                        const int pk = t0 + kv;
                        const bool ok = (kv < n_valid) && (pk <= pq) && (is_global || (pq - pk) < ModelConfig::kSlidingWindow);
                        if (ok) {
                            const float v = s_sc[0][kv][qt] + s_sc[1][kv][qt] + s_sc[2][kv][qt] + s_sc[3][kv][qt];
                            vals[kv] = v;
                            m_tile = fmaxf(m_tile, v);
                        } else {
                            vals[kv] = -1e30f;
                        }
                    }
                    const float m_old = s_m[q_base + qt];
                    const float m_new = fmaxf(m_old, m_tile);
                    const float eo    = (m_old > -1e29f) ? exp2f((m_old - m_new) * LOG2E) : 0.0f;
                    float ls = s_l[q_base + qt] * eo;
                    for (int kv = 0; kv < 16; ++kv) {
                        const float p = (vals[kv] > -1e29f) ? exp2f((vals[kv] - m_new) * LOG2E) : 0.0f;
                        s_p[qt][kv] = static_cast<_Float16>(p);
                        ls += p;
                    }
                    s_eo[qt]          = eo;
                    s_m[q_base + qt]  = m_new;
                    s_l[q_base + qt]  = ls;
                } else {
                    s_eo[qt] = 1.0f;
                    for (int kv = 0; kv < 16; ++kv) s_p[qt][kv] = static_cast<_Float16>(0.0f);
                }
            }
            __syncthreads();

            // Rescale o_acc by eo and accumulate O += P[16 q x 16 kv] @ V[16 kv x 16 d]
#pragma unroll
            for (int c = 0; c < 2; ++c) {
#pragma unroll
                for (int l = 0; l < 8; ++l) o_acc[qb][c][l] *= s_eo[wmma_row(lane, l)];
            }
#if defined(__gfx1200__) || defined(__gfx1201__)
            const f16x8_t pa = *reinterpret_cast<const f16x8_t *>(&s_p[r][kh * 8]);
            for (int c = 0; c < 2; ++c) {
                f16x8_t vb;
                const int dcol = d_wave + c * 16 + r;
                for (int i = 0; i < 8; ++i) vb[i] = s_v[kh * 8 + i][dcol];
                o_acc[qb][c] = wmma_f16_16x16x16(pa, vb, o_acc[qb][c]);
            }
#else
            const f16x16_t pa = *reinterpret_cast<const f16x16_t *>(&s_p[r][0]);
            for (int c = 0; c < 2; ++c) {
                f16x16_t vb;
                const int dcol = d_wave + c * 16 + r;
                for (int i = 0; i < 16; ++i) vb[i] = s_v[i][dcol];
                o_acc[qb][c] = wmma_f16_16x16x16(pa, vb, o_acc[qb][c]);
            }
#endif
            __syncthreads();
        }
    }

    // Write gated normalized output: (o_acc / l) * sigmoid(gate)
#pragma unroll
    for (int qb = 0; qb < BQ; ++qb) {
        const int q_base = qb * 16;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int dcol = d_wave + c * 16 + r;
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int qt = q_base + wmma_row(lane, l);
                if (qt < n_q) {
                    const float inv_l = (s_l[qt] > 0.0f) ? (1.0f / s_l[qt]) : 0.0f;
                    const size_t oidx = (static_cast<size_t>(bt0 + qt) * n_head_local + h) * HD + dcol;
                    out[oidx] = (o_acc[qb][c][l] * inv_l) * sigmoid_f(gate[oidx]);
                }
            }
        }
    }
}

// ============================================================================
// 5b. GQA-Shared FP16 WMMA FlashAttention-2 Prefill (Step 8c: 4 Q heads share K/V tile)
//     8 waves = 256 threads = 4 Q heads x 2 waves/head (64 dims per wave = 4 x 16x16 tiles).
//     Loads each [16, 128] K/V tile ONCE (vectorized uint32 Q4 or f16x8 FP16) for 4*16*BQ Q*H pairs.
// ============================================================================
template <bool USE_Q4, int BQ>
__global__ void k_glimmer_prefill_wmma_gqa(const float * __restrict__ q,
                                           const float * __restrict__ gate,
                                           const __half * __restrict__ k_f16, const __half * __restrict__ v_f16,
                                           const uint8_t * __restrict__ k_q4, const __half * __restrict__ ks_q4, const __half * __restrict__ ko_q4,
                                           const uint8_t * __restrict__ v_q4, const __half * __restrict__ vs_q4, const __half * __restrict__ vo_q4,
                                           float * __restrict__ out,
                                           int32_t n_head_local, int32_t q_head_off, int32_t n_kv, int32_t qpkv_global, int32_t kv_cap,
                                           int32_t is_global, const StepParams * __restrict__ d_params,
                                           int32_t batch) {
    constexpr int   G     = 4;
    constexpr int   HD    = 128;
    constexpr int   QT    = 16 * BQ;
    constexpr float SCALE = ModelConfig::kAttnScale;
    constexpr float LOG2E = 1.4426950408889634f;

    __shared__ _Float16 s_q[G][QT][HD + 8];
    __shared__ _Float16 s_k[16][HD + 8];
    __shared__ _Float16 s_v[16][HD + 8];
    __shared__ float    s_sc[G][2][16][16];
    __shared__ _Float16 s_p[G][16][16];
    __shared__ float    s_m[G][QT];
    __shared__ float    s_l[G][QT];
    __shared__ float    s_eo[G][16];

    const int tid  = threadIdx.x;    // 0..255
    const int g    = tid >> 6;       // 0..3 (Q head index inside group)
    const int wid  = (tid >> 5) & 1; // 0..1 (64 dims per wave)
    const int lane = tid & 31;
    const int ltid = tid & 63;       // 0..63 within head
    const int r    = lane & 15;
    [[maybe_unused]] const int kh = lane >> 4;

    const int h0   = blockIdx.x * G;
    const int h    = h0 + g;
    const int kv_h = (q_head_off + h0) / qpkv_global;
    const int bt0  = blockIdx.y * QT;
    const int n_q  = min(QT, batch - bt0);

    const size_t q_stride  = static_cast<size_t>(n_head_local) * HD;
    const size_t kv_stride = static_cast<size_t>(n_kv) * HD;

    for (int idx = ltid; idx < QT * HD; idx += 64) {
        const int qt = idx >> 7;
        const int d  = idx & 127;
        s_q[g][qt][d] = (qt < n_q) ? static_cast<_Float16>(q[static_cast<size_t>(bt0 + qt) * q_stride + h * HD + d] * SCALE)
                                   : static_cast<_Float16>(0.0f);
    }
    if (ltid < QT) {
        s_m[g][ltid] = -1e30f;
        s_l[g][ltid] = 0.0f;
    }
    __syncthreads();

    f32x8_t o_acc[BQ][4];
#pragma unroll
    for (int qb = 0; qb < BQ; ++qb) {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            o_acc[qb][c] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        }
    }

    const int d_wave     = wid * 64;
    const int pos_q0     = d_params->pos_start + bt0;
    const int max_kv_len = pos_q0 + n_q;
    const int min_kv_pos = is_global ? 0 : max(0, pos_q0 - (ModelConfig::kSlidingWindow - 1));
    const int t_begin    = (min_kv_pos / 16) * 16;

    for (int t0 = t_begin; t0 < max_kv_len; t0 += 16) {
        const int n_valid = min(16, max_kv_len - t0);
        // All 256 threads cooperatively load and dequantize the [16, 128] K & V tiles ONCE for all 4 Q heads.
        if constexpr (USE_Q4) {
            const int grp_id = tid >> 2;    // 0..63 -> 16 tokens x 4 groups
            const int kv     = grp_id >> 2; // 0..15
            const int gr     = grp_id & 3;  // 0..3
            const int sub    = tid & 3;     // 0..3 (4 bytes = 8 nibbles)
            const int d_base = gr * 32 + sub * 4;
            if (kv < n_valid && (t0 + kv) >= min_kv_pos) {
                const int slot = is_global ? (t0 + kv) : ((t0 + kv) % kv_cap);
                const size_t gidx = (static_cast<size_t>(slot) * n_kv + kv_h) * 4 + gr;
                const float ks = __half2float(ks_q4[gidx]);
                const float ko = __half2float(ko_q4[gidx]);
                const uint32_t kword = *reinterpret_cast<const uint32_t *>(&k_q4[gidx * 16 + sub * 4]);
                const float vs = __half2float(vs_q4[gidx]);
                const float vo = __half2float(vo_q4[gidx]);
                const uint32_t vword = *reinterpret_cast<const uint32_t *>(&v_q4[gidx * 16 + sub * 4]);
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const uint32_t kb = (kword >> (b * 8)) & 0xFFu;
                    s_k[kv][d_base + b]      = static_cast<_Float16>((static_cast<float>(kb & 0x0Fu) + ko) * ks);
                    s_k[kv][d_base + 16 + b] = static_cast<_Float16>((static_cast<float>(kb >> 4)    + ko) * ks);
                    const uint32_t vb = (vword >> (b * 8)) & 0xFFu;
                    s_v[kv][d_base + b]      = static_cast<_Float16>((static_cast<float>(vb & 0x0Fu) + vo) * vs);
                    s_v[kv][d_base + 16 + b] = static_cast<_Float16>((static_cast<float>(vb >> 4)    + vo) * vs);
                }
            } else {
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    s_k[kv][d_base + b]      = static_cast<_Float16>(0.0f);
                    s_k[kv][d_base + 16 + b] = static_cast<_Float16>(0.0f);
                    s_v[kv][d_base + b]      = static_cast<_Float16>(0.0f);
                    s_v[kv][d_base + 16 + b] = static_cast<_Float16>(0.0f);
                }
            }
        } else {
            const int kv     = tid >> 4; // 0..15
            const int j      = tid & 15; // 0..15 -> 8 dims
            const int d_base = j * 8;
            if (kv < n_valid && (t0 + kv) >= min_kv_pos) {
                const int slot = is_global ? (t0 + kv) : ((t0 + kv) % kv_cap);
                const size_t off = static_cast<size_t>(slot) * kv_stride + kv_h * HD + d_base;
                *reinterpret_cast<uint4 *>(&s_k[kv][d_base]) = *reinterpret_cast<const uint4 *>(k_f16 + off);
                *reinterpret_cast<uint4 *>(&s_v[kv][d_base]) = *reinterpret_cast<const uint4 *>(v_f16 + off);
            } else {
                const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4 *>(&s_k[kv][d_base]) = zero;
                *reinterpret_cast<uint4 *>(&s_v[kv][d_base]) = zero;
            }
        }
        __syncthreads();

#pragma unroll
        for (int qb = 0; qb < BQ; ++qb) {
            const int q_base  = qb * 16;
            const int n_q_sub = min(16, max(0, n_q - q_base));
            if (n_q_sub <= 0 || t0 >= pos_q0 + q_base + n_q_sub) continue;

            // S = K[16 kv x 16 d] @ Q[16 q x 16 d]^T -> D[row = kv, col = q_tok]
            f32x8_t sc = { 0, 0, 0, 0, 0, 0, 0, 0 };
#pragma unroll
            for (int di = 0; di < 4; ++di) {
                const int d0 = d_wave + di * 16;
#if defined(__gfx1200__) || defined(__gfx1201__)
                const f16x8_t ka   = *reinterpret_cast<const f16x8_t *>(&s_k[r][d0 + kh * 8]);
                const f16x8_t qb_v = *reinterpret_cast<const f16x8_t *>(&s_q[g][q_base + r][d0 + kh * 8]);
#else
                const f16x16_t ka   = *reinterpret_cast<const f16x16_t *>(&s_k[r][d0]);
                const f16x16_t qb_v = *reinterpret_cast<const f16x16_t *>(&s_q[g][q_base + r][d0]);
#endif
                sc = wmma_f16_16x16x16(ka, qb_v, sc);
            }
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                s_sc[g][wid][wmma_row(lane, l)][r] = sc[l];
            }
            __syncthreads();

            // Online softmax: 4 heads x 16 queries = 64 threads in parallel
            if (wid == 0 && lane < 16) {
                const int qt = lane;
                if (qt < n_q_sub) {
                    const int pq = pos_q0 + q_base + qt;
                    float m_tile = -1e30f;
                    float vals[16];
#pragma unroll
                    for (int kv = 0; kv < 16; ++kv) {
                        const int pk = t0 + kv;
                        const bool ok = (kv < n_valid) && (pk <= pq) && (is_global || (pq - pk) < ModelConfig::kSlidingWindow);
                        if (ok) {
                            const float v = s_sc[g][0][kv][qt] + s_sc[g][1][kv][qt];
                            vals[kv] = v;
                            m_tile = fmaxf(m_tile, v);
                        } else {
                            vals[kv] = -1e30f;
                        }
                    }
                    const float m_old = s_m[g][q_base + qt];
                    const float m_new = fmaxf(m_old, m_tile);
                    const float eo    = (m_old > -1e29f) ? exp2f((m_old - m_new) * LOG2E) : 0.0f;
                    float ls = s_l[g][q_base + qt] * eo;
#pragma unroll
                    for (int kv = 0; kv < 16; ++kv) {
                        const float p = (vals[kv] > -1e29f) ? exp2f((vals[kv] - m_new) * LOG2E) : 0.0f;
                        s_p[g][qt][kv] = static_cast<_Float16>(p);
                        ls += p;
                    }
                    s_eo[g][qt]          = eo;
                    s_m[g][q_base + qt]  = m_new;
                    s_l[g][q_base + qt]  = ls;
                } else {
                    s_eo[g][qt] = 1.0f;
#pragma unroll
                    for (int kv = 0; kv < 16; ++kv) s_p[g][qt][kv] = static_cast<_Float16>(0.0f);
                }
            }
            __syncthreads();

            // Rescale o_acc by eo and accumulate O += P[16 q x 16 kv] @ V[16 kv x 16 d]
#pragma unroll
            for (int c = 0; c < 4; ++c) {
#pragma unroll
                for (int l = 0; l < 8; ++l) o_acc[qb][c][l] *= s_eo[g][wmma_row(lane, l)];
            }
#if defined(__gfx1200__) || defined(__gfx1201__)
            const f16x8_t pa = *reinterpret_cast<const f16x8_t *>(&s_p[g][r][kh * 8]);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                f16x8_t vb;
                const int dcol = d_wave + c * 16 + r;
#pragma unroll
                for (int i = 0; i < 8; ++i) vb[i] = s_v[kh * 8 + i][dcol];
                o_acc[qb][c] = wmma_f16_16x16x16(pa, vb, o_acc[qb][c]);
            }
#else
            const f16x16_t pa = *reinterpret_cast<const f16x16_t *>(&s_p[g][r][0]);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                f16x16_t vb;
                const int dcol = d_wave + c * 16 + r;
#pragma unroll
                for (int i = 0; i < 16; ++i) vb[i] = s_v[i][dcol];
                o_acc[qb][c] = wmma_f16_16x16x16(pa, vb, o_acc[qb][c]);
            }
#endif
            __syncthreads();
        }
    }

    // Write gated normalized output: (o_acc / l) * sigmoid(gate)
#pragma unroll
    for (int qb = 0; qb < BQ; ++qb) {
        const int q_base = qb * 16;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int dcol = d_wave + c * 16 + r;
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int qt = q_base + wmma_row(lane, l);
                if (qt < n_q) {
                    const float inv_l = (s_l[g][qt] > 0.0f) ? (1.0f / s_l[g][qt]) : 0.0f;
                    const size_t oidx = (static_cast<size_t>(bt0 + qt) * n_head_local + h) * HD + dcol;
                    out[oidx] = (o_acc[qb][c][l] * inv_l) * sigmoid_f(gate[oidx]);
                }
            }
        }
    }
}

// ============================================================================
// 6. Final Logit Scale + Tanh Softcap + Argmax / Top-K
// ============================================================================
__global__ void k_logit_scale_softcap(float * __restrict__ logits, int32_t n_elems,
                                      float logit_scale, float softcap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_elems) return;
    float v = logits[i] * logit_scale;
    if (softcap > 0.0f) v = tanhf(v / softcap) * softcap;
    logits[i] = v;
}

__global__ void k_argmax_f32(const float * __restrict__ logits, ArgmaxResult * __restrict__ out,
                             int32_t n_elems, int32_t id_offset) {
    __shared__ float   s_val[8];
    __shared__ int32_t s_idx[8];
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    float   best_v = -1e38f;
    int32_t best_i = 0;
    for (int i = tid; i < n_elems; i += blockDim.x) {
        const float v = logits[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov = __shfl_xor(best_v, off, kWaveSize);
        const int32_t oi = __shfl_xor(best_i, off, kWaveSize);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) { s_val[wid] = best_v; s_idx[wid] = best_i; }
    __syncthreads();
    if (wid == 0) {
        best_v = (lane < 8) ? s_val[lane] : -1e38f;
        best_i = (lane < 8) ? s_idx[lane] : 0;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float   ov = __shfl_xor(best_v, off, kWaveSize);
            const int32_t oi = __shfl_xor(best_i, off, kWaveSize);
            if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        }
        if (lane == 0) { out->idx = best_i + id_offset; out->val = best_v; }
    }
}

__global__ void k_topk_filter_f32(const float * __restrict__ logits, TopKResult * __restrict__ out,
                                  int32_t n_elems, int32_t id_offset,
                                  float top_val_hint, float inv_temp, int32_t top_k) {
    __shared__ int32_t s_warp[8];
    __shared__ int32_t s_total;
    __shared__ float   s_cut;

    const int tid  = threadIdx.x; // 256 threads, 1 block
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    auto block_count_ge = [&](float thr) -> int32_t {
        int32_t c = 0;
        for (int i = tid; i < n_elems; i += blockDim.x) {
            if (logits[i] >= thr) ++c;
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) c += __shfl_xor(c, off, kWaveSize);
        if (lane == 0) s_warp[wid] = c;
        __syncthreads();
        if (tid == 0) {
            int32_t tot = 0;
            for (int w = 0; w < 8; ++w) tot += s_warp[w];
            s_total = tot;
        }
        __syncthreads();
        return s_total;
    };

    const float base_thresh = top_val_hint - 9.21034f / fmaxf(inv_temp, 1e-4f);
    const int32_t raw_cnt = block_count_ge(base_thresh);
    if (tid == 0) {
        out->count     = 0;
        out->raw_count = raw_cnt;
        out->max_val   = top_val_hint;
        s_cut          = base_thresh;
    }
    __syncthreads();

    if (raw_cnt > kTopKCandidates) {
        const int32_t lo_target = (top_k > 0 && top_k < kTopKCandidates) ? top_k : 512;
        float lo = base_thresh;
        float hi = top_val_hint;
        float best_cut = hi;
        for (int iter = 0; iter < 20 && (hi - lo) > 1e-6f; ++iter) {
            const float mid = 0.5f * (lo + hi);
            const int32_t cnt = block_count_ge(mid);
            if (cnt > kTopKCandidates) {
                lo = mid;
            } else {
                best_cut = mid;
                hi = mid;
                if (cnt >= lo_target) break;
            }
        }
        if (tid == 0) s_cut = best_cut;
        __syncthreads();
    }

    const float cut = s_cut;
    // Pass 1: strictly above cut (or >= base_thresh in the common non-truncated case)
    if (raw_cnt <= kTopKCandidates) {
        for (int i = tid; i < n_elems; i += blockDim.x) {
            const float v = logits[i];
            if (v >= cut) {
                const int slot = atomicAdd(&out->count, 1);
                if (slot < kTopKCandidates) {
                    out->indices[slot] = i + id_offset;
                    out->values[slot]  = v;
                }
            }
        }
    } else {
        for (int i = tid; i < n_elems; i += blockDim.x) {
            const float v = logits[i];
            if (v > cut) {
                const int slot = atomicAdd(&out->count, 1);
                if (slot < kTopKCandidates) {
                    out->indices[slot] = i + id_offset;
                    out->values[slot]  = v;
                }
            }
        }
        __syncthreads();
        // Pass 2: fill any remaining slots with ties at cut
        for (int i = tid; i < n_elems; i += blockDim.x) {
            const float v = logits[i];
            if (v == cut) {
                const int slot = atomicAdd(&out->count, 1);
                if (slot < kTopKCandidates) {
                    out->indices[slot] = i + id_offset;
                    out->values[slot]  = v;
                }
            }
        }
    }
    __syncthreads();
    if (tid == 0 && out->count > kTopKCandidates) out->count = kTopKCandidates;
}

} // namespace

void launch_embed_lookup_fq4(const uint8_t * embd_packed, const __half * embd_scale, const __half * embd_off,
                             const int32_t * d_tokens, const StepParams * d_params,
                             int32_t hidden_size, int32_t batch, float * out, hipStream_t stream) {
    dim3 grid(hidden_size >> 8, batch);
    k_embed_lookup_fq4<<<grid, 128, 0, stream>>>(embd_packed, embd_scale, embd_off, d_tokens, d_params, hidden_size, out);
}

void launch_rmsnorm_unit(const float * x, float * y_f32, int32_t dim, float eps, int32_t batch, hipStream_t stream) {
    k_rmsnorm_unit<<<batch, 256, 0, stream>>>(x, y_f32, dim, eps);
}

// MUSE_AR_MULTI=0 restores the single-block exchange kernels.
static bool ar_multi_enabled() {
    static const bool enabled = [] {
        const char * s = std::getenv("MUSE_AR_MULTI");
        return !(s && s[0] == '0' && s[1] == '\0');
    }();
    return enabled;
}

void launch_bcast_send_f16(const float * src_f32, __half * mapped_f16, uint32_t * flag,
                           const StepParams * d_params, uint32_t seq_off, int32_t n_elems,
                           ArSync * sync, hipStream_t stream) {
    if (n_elems <= 4 * ModelConfig::kHiddenSize) {
        if (sync && ar_multi_enabled())
            k_bcast_send_multi<<<kBcastBlocks, kBcastThreads, 0, stream>>>(src_f32, mapped_f16, flag, d_params, seq_off, n_elems, sync);
        else
            k_bcast_send_f16_single<<<1, 256, 0, stream>>>(src_f32, mapped_f16, flag, d_params, seq_off, n_elems);
    } else {
        k_bcast_send_f16_grid<<<32, 256, 0, stream>>>(src_f32, mapped_f16, d_params, seq_off, n_elems);
        k_bcast_signal<<<1, 1, 0, stream>>>(flag, d_params, seq_off);
    }
}

void launch_bcast_recv_f16(float * dst_f32, const __half * mapped_f16, const uint32_t * flag,
                           uint32_t * ar_error,
                           const StepParams * d_params, uint32_t seq_off, int32_t n_elems,
                           ArSync * sync, hipStream_t stream) {
    if (n_elems <= 4 * ModelConfig::kHiddenSize) {
        if (sync && ar_multi_enabled())
            k_bcast_recv_multi<<<kBcastBlocks, kBcastThreads, 0, stream>>>(dst_f32, mapped_f16, flag, ar_error, d_params, seq_off, n_elems, sync);
        else
            k_bcast_recv_f16_single<<<1, 256, 0, stream>>>(dst_f32, mapped_f16, flag, ar_error, d_params, seq_off, n_elems);
    } else {
        k_bcast_wait<<<1, 1, 0, stream>>>(flag, ar_error, d_params, seq_off);
        k_bcast_recv_f16_grid<<<32, 256, 0, stream>>>(dst_f32, mapped_f16, d_params, seq_off, n_elems);
    }
}

void launch_ar_sum_f16(float * ar_sum, const __half * local_f16,
                       __half * self_mapped_f16, const __half * peer_mapped_f16,
                       uint32_t * flag_self, const uint32_t * flag_peer,
                       uint32_t * ar_error,
                       const StepParams * d_params, uint32_t seq_off, int32_t n_elems,
                       ArSync * sync, hipStream_t stream) {
    if (n_elems <= 4 * ModelConfig::kHiddenSize) {
        // The multi-block kernel is row-major like the fused variant, so it needs whole rows.
        if (sync && ar_multi_enabled() && n_elems % ModelConfig::kHiddenSize == 0) {
            const int rows = n_elems / ModelConfig::kHiddenSize;
            k_ar_multi<false><<<dim3(256 / kArThreads, rows), kArThreads, 0, stream>>>(
                nullptr, ar_sum, local_f16, self_mapped_f16, peer_mapped_f16, flag_self, flag_peer, ar_error, nullptr,
                d_params, seq_off, ModelConfig::kHiddenSize, 0.0f, rows, sync);
        } else {
            k_ar_sum_f16_single<<<1, 256, 0, stream>>>(ar_sum, local_f16, self_mapped_f16, peer_mapped_f16,
                                                        flag_self, flag_peer, ar_error, d_params, seq_off, n_elems, 0);
        }
    } else {
        const int32_t n_blocks = n_elems >> 5;
        const int32_t grid     = (n_blocks + 3) >> 2;
        k_ar_pack_q8_out<<<grid, 128, 0, stream>>>(local_f16, self_mapped_f16, d_params, seq_off, n_blocks);
        k_ar_barrier<<<1, 1, 0, stream>>>(flag_self, flag_peer, ar_error, d_params, seq_off);
        k_ar_unpack_q8_sum<<<grid, 128, 0, stream>>>(ar_sum, local_f16, peer_mapped_f16, d_params, seq_off, n_blocks, 0);
    }
}

void launch_ar_post_rmsnorm_add_f16(float * x_res, float * ar_sum, const __half * local_f16,
                                    __half * self_mapped_f16, const __half * peer_mapped_f16,
                                    uint32_t * flag_self, const uint32_t * flag_peer,
                                    uint32_t * ar_error, const float * post_w,
                                    const StepParams * d_params, uint32_t seq_off,
                                    int32_t dim, float eps, int32_t batch,
                                    ArSync * sync, hipStream_t stream) {
    static const bool env_fuse_ar = []() {
        const char * s = std::getenv("MUSE_FUSE_AR");
        return !(s && s[0] == '0' && s[1] == '\0');
    }();
    if (env_fuse_ar && batch <= 4 && dim <= 7 * 256 * 4 && (dim & 3) == 0) {
        if (sync && ar_multi_enabled()) {
            k_ar_multi<true><<<dim3(256 / kArThreads, batch), kArThreads, 0, stream>>>(
                x_res, ar_sum, local_f16, self_mapped_f16, peer_mapped_f16,
                flag_self, flag_peer, ar_error, post_w, d_params, seq_off, dim, eps, batch, sync);
        } else {
            k_ar_sum_post_rmsnorm_add_single<<<1, 256, 0, stream>>>(
                x_res, local_f16, self_mapped_f16, peer_mapped_f16,
                flag_self, flag_peer, ar_error, post_w, d_params, seq_off, dim, eps, batch);
        }
        return;
    }
    launch_ar_sum_f16(ar_sum, local_f16, self_mapped_f16, peer_mapped_f16,
                      flag_self, flag_peer, ar_error, d_params, seq_off, batch * dim, sync, stream);
    launch_post_rmsnorm_add(x_res, ar_sum, post_w, dim, eps, batch, stream);
}

void launch_post_rmsnorm_add(float * x_res, const float * branch_out, const float * post_w,
                             int32_t dim, float eps, int32_t batch, hipStream_t stream) {
    k_post_rmsnorm_add<<<batch, 256, 0, stream>>>(x_res, branch_out, post_w, dim, eps);
}

void launch_glimmer_attn_prep(const float * q_in, const float * k_in, const float * v_in,
                              const float * q_norm_w, const float * k_norm_w,
                              float * q_out,
                              __half * k_cache_f16, __half * v_cache_f16,
                              uint8_t * k_cache_q4, __half * k_scale_q4, __half * k_off_q4,
                              uint8_t * v_cache_q4, __half * v_scale_q4, __half * v_off_q4,
                              int32_t n_head_local, int32_t n_kv, int32_t kv_cap,
                              int32_t is_global, KvCacheMode kv_mode, float eps,
                              const StepParams * d_params, int32_t batch, hipStream_t stream) {
    const int32_t use_q4 = (is_global && kv_mode == KvCacheMode::FQ4) ? 1 : 0;
    dim3 grid(n_head_local + 2 * n_kv, batch);
    k_glimmer_attn_prep<<<grid, 32, 0, stream>>>(
        q_in, k_in, v_in, q_norm_w, k_norm_w, q_out,
        k_cache_f16, v_cache_f16,
        k_cache_q4, k_scale_q4, k_off_q4,
        v_cache_q4, v_scale_q4, v_off_q4,
        n_head_local, n_kv, kv_cap, is_global, use_q4, eps, d_params);
}

void launch_glimmer_attn_decode_gated(const float * q, const float * gate,
                                      const __half * k_cache_f16, const __half * v_cache_f16,
                                      const uint8_t * k_cache_q4, const __half * k_scale_q4, const __half * k_off_q4,
                                      const uint8_t * v_cache_q4, const __half * v_scale_q4, const __half * v_off_q4,
                                      float * split_o, float * split_ml, float * out,
                                      int32_t n_head_local, int32_t q_head_off, int32_t n_kv, int32_t qpkv_global, int32_t kv_cap,
                                      int32_t is_global, KvCacheMode kv_mode,
                                      int32_t n_splits, const StepParams * d_params, int32_t batch, hipStream_t stream) {
    static const bool env_dec_wmma = []() {
        const char * s = std::getenv("MUSE_DECODE_WMMA");
        return !(s && s[0] == '0' && s[1] == '\0');
    }();
    const bool use_q4 = (is_global && kv_mode == KvCacheMode::FQ4);

    if (env_dec_wmma && is_global && qpkv_global * batch <= 64) {
        const int32_t first_kv    = q_head_off / qpkv_global;
        const int32_t last_kv     = (q_head_off + n_head_local - 1) / qpkv_global;
        const int32_t n_kv_active = last_kv - first_kv + 1;
        const dim3 grid(n_kv_active, n_splits);
        if (!use_q4) {
            if (batch == 1)      k_glimmer_decode_splitk_wmma<1, false><<<grid, 256, 0, stream>>>(q, k_cache_f16, v_cache_f16, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, split_o, split_ml, n_head_local, q_head_off, n_kv, qpkv_global, kv_cap, is_global, n_splits, d_params);
            else if (batch == 2) k_glimmer_decode_splitk_wmma<2, false><<<grid, 256, 0, stream>>>(q, k_cache_f16, v_cache_f16, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, split_o, split_ml, n_head_local, q_head_off, n_kv, qpkv_global, kv_cap, is_global, n_splits, d_params);
            else if (batch == 3) k_glimmer_decode_splitk_wmma<3, false><<<grid, 256, 0, stream>>>(q, k_cache_f16, v_cache_f16, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, split_o, split_ml, n_head_local, q_head_off, n_kv, qpkv_global, kv_cap, is_global, n_splits, d_params);
            else                 k_glimmer_decode_splitk_wmma<4, false><<<grid, 256, 0, stream>>>(q, k_cache_f16, v_cache_f16, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, split_o, split_ml, n_head_local, q_head_off, n_kv, qpkv_global, kv_cap, is_global, n_splits, d_params);
        } else {
            if (batch == 1)      k_glimmer_decode_splitk_wmma<1, true><<<grid, 256, 0, stream>>>(q, nullptr, nullptr, k_cache_q4, k_scale_q4, k_off_q4, v_cache_q4, v_scale_q4, v_off_q4, split_o, split_ml, n_head_local, q_head_off, n_kv, qpkv_global, kv_cap, is_global, n_splits, d_params);
            else if (batch == 2) k_glimmer_decode_splitk_wmma<2, true><<<grid, 256, 0, stream>>>(q, nullptr, nullptr, k_cache_q4, k_scale_q4, k_off_q4, v_cache_q4, v_scale_q4, v_off_q4, split_o, split_ml, n_head_local, q_head_off, n_kv, qpkv_global, kv_cap, is_global, n_splits, d_params);
            else if (batch == 3) k_glimmer_decode_splitk_wmma<3, true><<<grid, 256, 0, stream>>>(q, nullptr, nullptr, k_cache_q4, k_scale_q4, k_off_q4, v_cache_q4, v_scale_q4, v_off_q4, split_o, split_ml, n_head_local, q_head_off, n_kv, qpkv_global, kv_cap, is_global, n_splits, d_params);
            else {
                // Bit mask for the 20:12 layout: bit 0 for the shard starting at Q0,
                // bit 1 for the other shard. Keep the original time-axis reduction.
                const char * mode = std::getenv("MUSE_ATTN_COMPACT");
                const int mask = mode ? std::atoi(mode) : 3;
                if (qpkv_global == 16 && (mask & (q_head_off == 0 ? 1 : 2))) {
                    const int blocks = (q_head_off % 8 + n_head_local + 7) / 8;
                    const dim3 compact_grid(blocks, n_splits);
                    k_glimmer_decode_splitk_wmma<4, true, true><<<compact_grid, 256, 0, stream>>>(q, nullptr, nullptr, k_cache_q4, k_scale_q4, k_off_q4, v_cache_q4, v_scale_q4, v_off_q4, split_o, split_ml, n_head_local, q_head_off, n_kv, qpkv_global, kv_cap, is_global, n_splits, d_params);
                } else {
                    k_glimmer_decode_splitk_wmma<4, true><<<grid, 256, 0, stream>>>(q, nullptr, nullptr, k_cache_q4, k_scale_q4, k_off_q4, v_cache_q4, v_scale_q4, v_off_q4, split_o, split_ml, n_head_local, q_head_off, n_kv, qpkv_global, kv_cap, is_global, n_splits, d_params);
                }
            }
        }
        k_glimmer_decode_reduce_gated<<<dim3(n_head_local, batch), 128, 0, stream>>>(split_o, split_ml, gate, out, n_head_local, n_splits);
        return;
    }

    const dim3 grid((n_head_local + 3) >> 2, n_splits);
    const int32_t block = 128;

    if (!use_q4) {
        if (batch == 1)      k_glimmer_decode_splitk<1, false><<<grid, block, 0, stream>>>(q, k_cache_f16, v_cache_f16, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, split_o, split_ml, n_head_local, q_head_off, n_kv, qpkv_global, kv_cap, is_global, n_splits, d_params);
        else if (batch == 2) k_glimmer_decode_splitk<2, false><<<grid, block, 0, stream>>>(q, k_cache_f16, v_cache_f16, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, split_o, split_ml, n_head_local, q_head_off, n_kv, qpkv_global, kv_cap, is_global, n_splits, d_params);
        else if (batch == 3) k_glimmer_decode_splitk<3, false><<<grid, block, 0, stream>>>(q, k_cache_f16, v_cache_f16, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, split_o, split_ml, n_head_local, q_head_off, n_kv, qpkv_global, kv_cap, is_global, n_splits, d_params);
        else                 k_glimmer_decode_splitk<4, false><<<grid, block, 0, stream>>>(q, k_cache_f16, v_cache_f16, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, split_o, split_ml, n_head_local, q_head_off, n_kv, qpkv_global, kv_cap, is_global, n_splits, d_params);
    } else {
        if (batch == 1)      k_glimmer_decode_splitk<1, true><<<grid, block, 0, stream>>>(q, nullptr, nullptr, k_cache_q4, k_scale_q4, k_off_q4, v_cache_q4, v_scale_q4, v_off_q4, split_o, split_ml, n_head_local, q_head_off, n_kv, qpkv_global, kv_cap, is_global, n_splits, d_params);
        else if (batch == 2) k_glimmer_decode_splitk<2, true><<<grid, block, 0, stream>>>(q, nullptr, nullptr, k_cache_q4, k_scale_q4, k_off_q4, v_cache_q4, v_scale_q4, v_off_q4, split_o, split_ml, n_head_local, q_head_off, n_kv, qpkv_global, kv_cap, is_global, n_splits, d_params);
        else if (batch == 3) k_glimmer_decode_splitk<3, true><<<grid, block, 0, stream>>>(q, nullptr, nullptr, k_cache_q4, k_scale_q4, k_off_q4, v_cache_q4, v_scale_q4, v_off_q4, split_o, split_ml, n_head_local, q_head_off, n_kv, qpkv_global, kv_cap, is_global, n_splits, d_params);
        else                 k_glimmer_decode_splitk<4, true><<<grid, block, 0, stream>>>(q, nullptr, nullptr, k_cache_q4, k_scale_q4, k_off_q4, v_cache_q4, v_scale_q4, v_off_q4, split_o, split_ml, n_head_local, q_head_off, n_kv, qpkv_global, kv_cap, is_global, n_splits, d_params);
    }
    k_glimmer_decode_reduce_gated<<<dim3(n_head_local, batch), 128, 0, stream>>>(split_o, split_ml, gate, out, n_head_local, n_splits);
}

void launch_glimmer_attn_prefill_gated(const float * q, const float * gate,
                                       const __half * k_cache_f16, const __half * v_cache_f16,
                                       const uint8_t * k_cache_q4, const __half * k_scale_q4, const __half * k_off_q4,
                                       const uint8_t * v_cache_q4, const __half * v_scale_q4, const __half * v_off_q4,
                                       float * out,
                                       int32_t n_head_local, int32_t q_head_off, int32_t n_kv, int32_t qpkv_global, int32_t kv_cap,
                                       int32_t is_global, KvCacheMode kv_mode,
                                       const StepParams * d_params, int32_t batch, hipStream_t stream) {
    static const bool env_gqa = []() {
        const char * s = std::getenv("MUSE_PREFILL_GQA");
        return !(s && s[0] == '0' && s[1] == '\0');
    }();
    static const int env_qtile = []() {
        const char * s = std::getenv("MUSE_PREFILL_QTILE");
        if (!s || !*s) return 0;
        int v = std::atoi(s);
        return (v == 16 || v == 32 || v == 64) ? v : 0;
    }();
    const bool use_q4 = (is_global && kv_mode == KvCacheMode::FQ4);
    const bool can_gqa = env_gqa && (env_qtile != 64) &&
                         (n_head_local > 0) && ((n_head_local & 3) == 0) &&
                         ((qpkv_global & 3) == 0) && (((q_head_off % qpkv_global) & 3) == 0);
    if (can_gqa) {
        int bq = (batch >= 32) ? 2 : 1;
        if (env_qtile == 16) bq = 1;
        else if (env_qtile == 32) bq = 2;
        const int qt = 16 * bq;
        dim3 grid(n_head_local >> 2, (batch + qt - 1) / qt);
        if (!use_q4) {
            if (bq == 2) {
                k_glimmer_prefill_wmma_gqa<false, 2><<<grid, 256, 0, stream>>>(
                    q, gate, k_cache_f16, v_cache_f16,
                    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                    out, n_head_local, q_head_off, n_kv, qpkv_global, kv_cap, is_global, d_params, batch);
            } else {
                k_glimmer_prefill_wmma_gqa<false, 1><<<grid, 256, 0, stream>>>(
                    q, gate, k_cache_f16, v_cache_f16,
                    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                    out, n_head_local, q_head_off, n_kv, qpkv_global, kv_cap, is_global, d_params, batch);
            }
        } else {
            if (bq == 2) {
                k_glimmer_prefill_wmma_gqa<true, 2><<<grid, 256, 0, stream>>>(
                    q, gate, nullptr, nullptr,
                    k_cache_q4, k_scale_q4, k_off_q4, v_cache_q4, v_scale_q4, v_off_q4,
                    out, n_head_local, q_head_off, n_kv, qpkv_global, kv_cap, is_global, d_params, batch);
            } else {
                k_glimmer_prefill_wmma_gqa<true, 1><<<grid, 256, 0, stream>>>(
                    q, gate, nullptr, nullptr,
                    k_cache_q4, k_scale_q4, k_off_q4, v_cache_q4, v_scale_q4, v_off_q4,
                    out, n_head_local, q_head_off, n_kv, qpkv_global, kv_cap, is_global, d_params, batch);
            }
        }
        return;
    }

    int bq = 1;
    if (is_global) {
        bq = (batch >= 32) ? 2 : 1;
    }
    if (env_qtile == 16) bq = 1;
    else if (env_qtile == 32) bq = 2;
    else if (env_qtile == 64) bq = 4;

    const int qt = 16 * bq;
    dim3 grid(n_head_local, (batch + qt - 1) / qt);
    if (!use_q4) {
        if (bq == 4) {
            k_glimmer_prefill_wmma<false, 4><<<grid, 128, 0, stream>>>(
                q, gate, k_cache_f16, v_cache_f16,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                out, n_head_local, q_head_off, n_kv, qpkv_global, kv_cap, is_global, d_params, batch);
        } else if (bq == 2) {
            k_glimmer_prefill_wmma<false, 2><<<grid, 128, 0, stream>>>(
                q, gate, k_cache_f16, v_cache_f16,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                out, n_head_local, q_head_off, n_kv, qpkv_global, kv_cap, is_global, d_params, batch);
        } else {
            k_glimmer_prefill_wmma<false, 1><<<grid, 128, 0, stream>>>(
                q, gate, k_cache_f16, v_cache_f16,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                out, n_head_local, q_head_off, n_kv, qpkv_global, kv_cap, is_global, d_params, batch);
        }
    } else {
        if (bq == 4) {
            k_glimmer_prefill_wmma<true, 4><<<grid, 128, 0, stream>>>(
                q, gate, nullptr, nullptr,
                k_cache_q4, k_scale_q4, k_off_q4, v_cache_q4, v_scale_q4, v_off_q4,
                out, n_head_local, q_head_off, n_kv, qpkv_global, kv_cap, is_global, d_params, batch);
        } else if (bq == 2) {
            k_glimmer_prefill_wmma<true, 2><<<grid, 128, 0, stream>>>(
                q, gate, nullptr, nullptr,
                k_cache_q4, k_scale_q4, k_off_q4, v_cache_q4, v_scale_q4, v_off_q4,
                out, n_head_local, q_head_off, n_kv, qpkv_global, kv_cap, is_global, d_params, batch);
        } else {
            k_glimmer_prefill_wmma<true, 1><<<grid, 128, 0, stream>>>(
                q, gate, nullptr, nullptr,
                k_cache_q4, k_scale_q4, k_off_q4, v_cache_q4, v_scale_q4, v_off_q4,
                out, n_head_local, q_head_off, n_kv, qpkv_global, kv_cap, is_global, d_params, batch);
        }
    }
}

void launch_logit_scale_softcap(float * logits, int32_t n_elems, float logit_scale, float softcap, hipStream_t stream) {
    k_logit_scale_softcap<<<(n_elems + 255) >> 8, 256, 0, stream>>>(logits, n_elems, logit_scale, softcap);
}

void launch_argmax_f32(const float * logits, ArgmaxResult * out, int32_t n_elems, int32_t id_offset, hipStream_t stream) {
    k_argmax_f32<<<1, 256, 0, stream>>>(logits, out, n_elems, id_offset);
}

void launch_topk_filter_f32(const float * logits, TopKResult * out, int32_t n_elems, int32_t id_offset,
                            float top_val_hint, float inv_temp, int32_t top_k, hipStream_t stream) {
    k_topk_filter_f32<<<1, 256, 0, stream>>>(logits, out, n_elems, id_offset, top_val_hint, inv_temp, top_k);
}

} // namespace museglimmer
