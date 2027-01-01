// Micro-benchmarks for the decode path: the coherent AllReduce and broadcast
// kernels, the raw PCIe link, and the B=4 weight streams with the engine's real
// shapes. Links with the engine's compiled kernel objects. See ar_bench.sh.
// Run it twice to compare an env switch, e.g. MUSE_AR_MULTI=0.
#include "museglimmer/kernels.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

using namespace museglimmer;

namespace {

constexpr int kH = ModelConfig::kHiddenSize;
constexpr int kArsPerStep = 2 * ModelConfig::kNumLayers;
constexpr size_t kSlotElems = static_cast<size_t>(kMaxBatch) * kH;
constexpr int kSteps = 40;
constexpr float kEps = 1e-8f;

void check(hipError_t status) {
    if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}

double ms_now() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Raw link probes: grid-stride, one uint4 (16 B) per thread iteration.
__global__ void k_write_out(const __half * __restrict__ src, __half * __restrict__ dst, int n16) {
    const int nthreads = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += nthreads)
        reinterpret_cast<uint4 *>(dst)[i] = reinterpret_cast<const uint4 *>(src)[i];
}

__global__ void k_read_in(const __half * __restrict__ src, __half * __restrict__ dst, int n16) {
    const int nthreads = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += nthreads)
        reinterpret_cast<uint4 *>(dst)[i] = reinterpret_cast<const uint4 *>(src)[i];
}

struct Dev {
    hipStream_t stream = nullptr;
    StepParams *d_params = nullptr;
    StepParams *h_params = nullptr;
    float *x_res = nullptr;
    float *ar_sum = nullptr;
    float *post_w = nullptr;
    float *f32_buf = nullptr;
    __half *local_f16[4] = {};
    __half *peer_sink = nullptr;
    __half *ar_mapped = nullptr;
    __half *bcast_mapped = nullptr;
    uint32_t *ar_flag = nullptr;
    uint32_t *bcast_flag = nullptr;
    uint32_t *ar_error = nullptr;
    ArSync *ar_sync = nullptr;   // as Engine::DevScratch::ar_sync
    uint64_t timeout_ticks = 0;
};

void init_dev(Dev &d) {
    check(hipStreamCreateWithFlags(&d.stream, hipStreamNonBlocking));
    check(hipHostMalloc(reinterpret_cast<void **>(&d.h_params), sizeof(StepParams), hipHostMallocDefault));
    check(hipMalloc(&d.d_params, sizeof(StepParams)));
    check(hipMalloc(&d.x_res, 4 * kH * sizeof(float)));
    check(hipMalloc(&d.ar_sum, 4 * kH * sizeof(float)));
    check(hipMalloc(&d.post_w, kH * sizeof(float)));
    check(hipMalloc(&d.f32_buf, 4 * kH * sizeof(float)));
    for (auto &p : d.local_f16) check(hipMalloc(&p, 4 * kH * sizeof(__half)));
    check(hipMalloc(&d.peer_sink, 4 * kH * sizeof(__half)));
    check(hipHostMalloc(reinterpret_cast<void **>(&d.ar_mapped), 4 * kSlotElems * sizeof(__half),
                        hipHostMallocMapped | hipHostMallocCoherent));
    check(hipHostMalloc(reinterpret_cast<void **>(&d.ar_flag), sizeof(uint32_t), hipHostMallocMapped | hipHostMallocCoherent));
    *d.ar_flag = 0;
    check(hipHostMalloc(reinterpret_cast<void **>(&d.bcast_mapped), 4 * kSlotElems * sizeof(__half),
                        hipHostMallocMapped | hipHostMallocCoherent));
    check(hipHostMalloc(reinterpret_cast<void **>(&d.bcast_flag), sizeof(uint32_t), hipHostMallocMapped | hipHostMallocCoherent));
    *d.bcast_flag = 0;
    check(hipHostMalloc(reinterpret_cast<void **>(&d.ar_error), sizeof(uint32_t), hipHostMallocMapped | hipHostMallocCoherent));
    *d.ar_error = 0;
    check(hipMalloc(&d.ar_sync, sizeof(ArSync)));
    check(hipMemset(d.ar_sync, 0, sizeof(ArSync)));

    int wall_khz = 0, cur = 0;
    check(hipGetDevice(&cur));
    check(hipDeviceGetAttribute(&wall_khz, hipDeviceAttributeWallClockRate, cur));
    d.timeout_ticks = static_cast<uint64_t>(wall_khz) * 10000ULL;

    std::mt19937 rng(7 + cur);
    std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
    std::vector<float> f(4 * kH);
    for (float &v : f) v = uni(rng);
    check(hipMemcpy(d.x_res, f.data(), f.size() * sizeof(float), hipMemcpyHostToDevice));
    check(hipMemcpy(d.f32_buf, f.data(), f.size() * sizeof(float), hipMemcpyHostToDevice));
    std::fill(f.begin(), f.end(), 1.0f);
    check(hipMemcpy(d.post_w, f.data(), kH * sizeof(float), hipMemcpyHostToDevice));
    std::vector<__half> h(4 * kH);
    for (auto p : d.local_f16) {
        for (__half &v : h) v = __float2half(uni(rng));
        check(hipMemcpy(p, h.data(), h.size() * sizeof(__half), hipMemcpyHostToDevice));
    }
    std::memset(d.h_params, 0, sizeof(StepParams));
    d.h_params->ar_timeout_ticks = d.timeout_ticks;
}

void destroy_dev(Dev &d) {
    (void)hipStreamDestroy(d.stream);
    (void)hipFree(d.d_params);          (void)hipHostFree(d.h_params);
    (void)hipFree(d.x_res);             (void)hipFree(d.post_w);
    (void)hipFree(d.f32_buf);          (void)hipFree(d.ar_sum);
    for (auto p : d.local_f16) (void)hipFree(p);
    (void)hipFree(d.peer_sink);         (void)hipFree(d.ar_sync);
    (void)hipHostFree(d.ar_mapped);     (void)hipHostFree(d.bcast_mapped);     (void)hipHostFree(d.ar_flag);
    (void)hipHostFree(d.bcast_flag);    (void)hipHostFree(d.ar_error);
}

void set_params(Dev &d, int batch, uint32_t seq_base) {
    d.h_params->pos_start = 0;
    d.h_params->batch = batch;
    d.h_params->ar_seq_base = seq_base;
    d.h_params->ar_timeout_ticks = d.timeout_ticks;
    d.h_params->ar_wait_ticks = nullptr;
    check(hipMemcpyAsync(d.d_params, d.h_params, sizeof(StepParams), hipMemcpyHostToDevice, d.stream));
}

void sync_both(Dev *dev) {
    for (int d = 0; d < 2; ++d) {
        check(hipSetDevice(d));
        check(hipStreamSynchronize(dev[d].stream));
    }
    for (int d = 0; d < 2; ++d) {
        if (__atomic_load_n(dev[d].ar_error, __ATOMIC_ACQUIRE) != 0)
            throw std::runtime_error("AllReduce peer timeout");
    }
}

using Op = void (*)(Dev *, int, uint32_t);

// --- Engine's AllReduce + post-norm and GPU 1 -> GPU 0 broadcast, as launched by Engine::build_forward ---
void op_ar(Dev *dev, int d, uint32_t seq_off) {
    check(hipSetDevice(d));
    launch_ar_post_rmsnorm_add_f16(dev[d].x_res, dev[d].ar_sum, dev[d].local_f16[0], dev[d].ar_mapped, dev[1 - d].ar_mapped,
                                   dev[d].ar_flag, dev[1 - d].ar_flag, dev[d].ar_error, dev[d].post_w,
                                   dev[d].d_params, seq_off, kH, kEps, dev[d].h_params->batch, dev[d].ar_sync, dev[d].stream);
}

void op_bcast(Dev *dev, int d, uint32_t seq_off) {
    const int n = dev[d].h_params->batch * kH;
    check(hipSetDevice(d));
    if (d == 1) launch_bcast_send_f16(dev[1].f32_buf, dev[1].bcast_mapped, dev[1].bcast_flag, dev[1].d_params, seq_off, n, dev[1].ar_sync, dev[1].stream);
    else        launch_bcast_recv_f16(dev[0].x_res, dev[1].bcast_mapped, dev[1].bcast_flag, dev[0].ar_error, dev[0].d_params, seq_off, n, dev[0].ar_sync, dev[0].stream);
}

// Withhold the peer, then reuse the same scratch for the normal exchange tests.
void verify_timeout(Dev *dev, uint32_t &seq) {
    auto &a = dev[0];
    check(hipSetDevice(0));
    const uint64_t normal_timeout = a.timeout_ticks;
    a.timeout_ticks = 10000;
    for (Op op : {op_bcast, op_ar}) {
        set_params(a, 4, seq);
        op(dev, 0, 1);
        check(hipStreamSynchronize(a.stream));
        ++seq;
        if (__atomic_load_n(a.ar_error, __ATOMIC_ACQUIRE) != seq)
            throw std::runtime_error("Missing peer did not trigger the expected timeout");
        __atomic_store_n(a.ar_error, 0u, __ATOMIC_RELEASE);
    }
    a.timeout_ticks = normal_timeout;
    std::puts("PASS: missing broadcast and AllReduce peer");
}

// Compare mixed batches against the single-block kernels on the same inputs.
// Synchronize between rounds so the sender cannot reuse a live broadcast slot.
void verify_exchange(Dev *dev, uint32_t &seq) {
    for (int batch : {4, 1, 3, 2, 4}) {
        const int n = batch * kH;
        std::vector<float> ref[2];
        check(hipSetDevice(1));
        std::vector<float> payload(n);
        for (int i = 0; i < n; ++i) payload[i] = (i % 127 - 63) * 0.013f + seq;
        check(hipMemcpy(dev[1].f32_buf, payload.data(), n * sizeof(float), hipMemcpyHostToDevice));
        for (bool reference : {true, false}) {
            for (int d = 0; d < 2; ++d) {
                check(hipSetDevice(d));
                auto &a = dev[d];
                auto &p = dev[1 - d];
                ArSync *sync = reference ? nullptr : a.ar_sync;
                set_params(a, batch, seq);
                check(hipMemcpyAsync(a.x_res, a.f32_buf, n * sizeof(float), hipMemcpyDeviceToDevice, a.stream));
                if (d == 1)
                    launch_bcast_send_f16(a.f32_buf, a.bcast_mapped, a.bcast_flag, a.d_params, 1, n, sync, a.stream);
                else
                    launch_bcast_recv_f16(a.x_res, p.bcast_mapped, p.bcast_flag, a.ar_error, a.d_params, 1, n, sync, a.stream);
                launch_ar_post_rmsnorm_add_f16(a.x_res, a.ar_sum, a.local_f16[batch-1], a.ar_mapped, p.ar_mapped,
                                               a.ar_flag, p.ar_flag, a.ar_error, a.post_w, a.d_params, 2, kH,
                                               kEps, batch, sync, a.stream);
                launch_ar_sum_f16(a.ar_sum, a.local_f16[4-batch], a.ar_mapped, p.ar_mapped, a.ar_flag,
                                  p.ar_flag, a.ar_error, a.d_params, 3, n, sync, a.stream);
            }
            sync_both(dev);
            seq += 3;
            for (int d = 0; d < 2; ++d) {
                check(hipSetDevice(d));
                std::vector<float> out(2 * n);
                check(hipMemcpy(out.data(), dev[d].x_res, n * sizeof(float), hipMemcpyDeviceToHost));
                check(hipMemcpy(out.data() + n, dev[d].ar_sum, n * sizeof(float), hipMemcpyDeviceToHost));
                if (reference) ref[d] = out;
                else if (std::memcmp(ref[d].data(), out.data(), out.size() * sizeof(float)))
                    throw std::runtime_error("AllReduce / broadcast bitwise mismatch");
            }
        }
    }
    std::puts("PASS: broadcast, AllReduce and post-norm (B=1..4)");
}

// Time `ops_per_step` back-to-back ops from HIP graphs on both devices, like the decode step.
double bench_graph(Dev *dev, int batch, Op op, uint32_t &seq) {
    // Broadcast has no reverse acknowledgment. Use each of the four slots once per replay.
    const int ops_per_step = op == op_bcast ? 4 : kArsPerStep;
    hipGraphExec_t exec[2] = {};
    for (int d = 0; d < 2; ++d) {
        check(hipSetDevice(d));
        set_params(dev[d], batch, 0);
        check(hipStreamSynchronize(dev[d].stream));
        check(hipStreamBeginCapture(dev[d].stream, hipStreamCaptureModeGlobal));
        for (int i = 1; i <= ops_per_step; ++i) op(dev, d, static_cast<uint32_t>(i));
        hipGraph_t graph = nullptr;
        check(hipStreamEndCapture(dev[d].stream, &graph));
        check(hipGraphInstantiate(&exec[d], graph, nullptr, nullptr, 0));
        check(hipGraphDestroy(graph));
    }
    auto replay = [&] {
        for (int d = 0; d < 2; ++d) { check(hipSetDevice(d)); set_params(dev[d], batch, seq); }
        for (int d = 0; d < 2; ++d) { check(hipSetDevice(d)); check(hipGraphLaunch(exec[d], dev[d].stream)); }
        sync_both(dev);
        seq += ops_per_step;
    };
    for (int s = 0; s < 3; ++s) replay();
    const double t0 = ms_now();
    for (int s = 3; s < 3 + kSteps; ++s) replay();
    const double us = (ms_now() - t0) * 1000.0 / (kSteps * ops_per_step);
    for (int d = 0; d < 2; ++d) { check(hipSetDevice(d)); (void)hipGraphExecDestroy(exec[d]); }
    return us;
}

// --- Raw PCIe link: VRAM <-> mapped host memory, no peer synchronization ---
double bench_link(Dev &d, bool write_out, int n16, int blocks) {
    hipGraphExec_t exec = nullptr;
    check(hipStreamBeginCapture(d.stream, hipStreamCaptureModeGlobal));
    for (int i = 0; i < 64; ++i) {
        __half *slot = d.ar_mapped + static_cast<size_t>(i & 3) * kSlotElems;
        if (write_out) k_write_out<<<blocks, 256, 0, d.stream>>>(d.local_f16[0], slot, n16);
        else            k_read_in<<<blocks, 256, 0, d.stream>>>(slot, d.peer_sink, n16);
    }
    hipGraph_t graph = nullptr;
    check(hipStreamEndCapture(d.stream, &graph));
    check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    check(hipGraphDestroy(graph));
    for (int r = 0; r < 3; ++r) { check(hipGraphLaunch(exec, d.stream)); check(hipStreamSynchronize(d.stream)); }
    const double t0 = ms_now();
    const int reps = 10;
    for (int r = 0; r < reps; ++r) check(hipGraphLaunch(exec, d.stream));
    check(hipStreamSynchronize(d.stream));
    const double us = (ms_now() - t0) * 1000.0 / (reps * 64);
    (void)hipGraphExecDestroy(exec);
    return us;
}

// --- B=4 weight streams for the engine's real shapes, launched as in Engine::build_forward ---
template <class Launch>
double bench_shape(Launch launch, hipStream_t stream) {
    check(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    for (int i = 0; i < 8; ++i) launch(i);
    hipGraph_t graph = nullptr;
    check(hipStreamEndCapture(stream, &graph));
    hipGraphExec_t exec = nullptr;
    check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    check(hipGraphDestroy(graph));
    for (int r = 0; r < 2; ++r) { check(hipGraphLaunch(exec, stream)); check(hipStreamSynchronize(stream)); }
    const double t0 = ms_now();
    for (int r = 0; r < 5; ++r) check(hipGraphLaunch(exec, stream));
    check(hipStreamSynchronize(stream));
    const double us = (ms_now() - t0) * 1000.0 / (5 * 8);
    (void)hipGraphExecDestroy(exec);
    return us;
}

struct Tiles {
    size_t bytes = 0, n_tiles = 0;
    std::vector<WTileFq4 *> copies;
    Tiles() = default;
    Tiles(int rows, int cols, std::mt19937 & rng) {
        n_tiles = static_cast<size_t>(rows / 16) * (cols / 256);
        bytes = n_tiles * sizeof(WTileFq4);
        // Enough copies that consecutive launches never hit the same weights in L2.
        const size_t n = std::min<size_t>(64, std::max<size_t>(1, (320ull << 20) / bytes));
        std::vector<WTileFq4> h(n_tiles);
        for (auto &t : h) {
            for (int i = 0; i < 16; ++i) { t.d[i] = __float2half(1.0f / 2048.0f); t.off[i] = __float2half(0.0f); }
            for (auto &sub : t.qlh) for (auto &row : sub) for (auto &b : row) b = static_cast<uint8_t>(rng() & 0xFF);
        }
        for (size_t i = 0; i < n; ++i) {
            WTileFq4 *p = nullptr;
            check(hipMalloc(&p, bytes));
            check(hipMemcpy(p, h.data(), bytes, hipMemcpyHostToDevice));
            copies.push_back(p);
        }
    }
    ~Tiles() { for (auto p : copies) (void)hipFree(p); }
    const WTileFq4 *operator[](int i) const { return copies[i % copies.size()]; }
};

} // namespace

int main(int argc, char **argv) {
    Dev dev[2];
    for (int d = 0; d < 2; ++d) { check(hipSetDevice(d)); init_dev(dev[d]); }

    uint32_t seq = 0;
    verify_timeout(dev, seq);
    verify_exchange(dev, seq);
    std::printf("\nper-op time inside HIP graphs (us):\n");
    for (int batch : {1, 2, 3, 4}) {
        const double ar = bench_graph(dev, batch, op_ar, seq);
        const double bcast = bench_graph(dev, batch, op_bcast, seq);
        std::printf("  batch=%d  allreduce=%.1f  bcast=%.1f\n", batch, ar, bcast);
        std::fflush(stdout);
    }
    if (argc == 2 && std::strcmp(argv[1], "--exchange-only") == 0) {
        for (int d = 0; d < 2; ++d) { check(hipSetDevice(d)); destroy_dev(dev[d]); }
        return 0;
    }

    std::printf("\nraw link (no peer sync), us per copy:\n");
    for (int d = 0; d < 2; ++d) {
        check(hipSetDevice(d));
        for (int batch : {1, 4}) {
            const int n16 = batch * kH / 8;
            std::printf("  GPU%d B=%d (%d KiB):", d, batch, batch * kH * 2 / 1024);
            for (int blocks : {1, 4, 16, 64, 256}) {
                std::printf("  [%d blk] w=%.1f r=%.1f", blocks,
                            bench_link(dev[d], true, n16, blocks), bench_link(dev[d], false, n16, blocks));
            }
            std::printf("\n");
        }
    }

    std::fflush(stdout);
    std::printf("\nB=4 weight streams (random weights, cold L2), launched as in build_forward:\n");
    {
        std::mt19937 rng(3);
        for (int d = 0; d < 2; ++d) {
            check(hipSetDevice(d));
            int8_t *qs = nullptr; float *scale = nullptr; int32_t *qsum = nullptr; float *y = nullptr;
            const int32_t max_dim = 131072;
            check(hipMalloc(&qs, 4 * max_dim));
            check(hipMalloc(&scale, 4 * sizeof(float)));
            check(hipMalloc(&qsum, 4 * (max_dim / 256) * sizeof(int32_t)));
            check(hipMalloc(&y, 4 * max_dim * sizeof(float)));
            std::vector<int8_t> q(4 * max_dim);
            for (int8_t &v : q) v = static_cast<int8_t>(std::uniform_int_distribution<int>(-100, 100)(rng));
            check(hipMemcpy(qs, q.data(), q.size(), hipMemcpyHostToDevice));
            std::vector<float> sc(4, 1.0f / 127.0f);
            check(hipMemcpy(scale, sc.data(), sc.size() * sizeof(float), hipMemcpyHostToDevice));
            std::vector<int32_t> sums(4 * (max_dim / 256), 0);
            for (int b = 0; b < 4; ++b)
                for (int g = 0; g < max_dim / 256; ++g)
                    for (int i = 0; i < 256; ++i) sums[b * (max_dim / 256) + g] += q[b * max_dim + g * 256 + i];
            check(hipMemcpy(qsum, sums.data(), sums.size() * sizeof(int32_t), hipMemcpyHostToDevice));
            const ActI8 x{qs, scale, qsum};
            const int a = d == 0 ? 20 * 128 : 12 * 128;      // attn_dim (Q and gate rows)
            const int f = d == 0 ? 12544 : 7424;             // ffn_dim
            const int v = d == 0 ? 126976 : 75072;           // vocab_dim
            // wkv holds K then V (16 row tiles each), as two ProjectionPair halves.
            const Tiles wq(a, kH, rng), wgate(a, kH, rng), wkv(2 * ModelConfig::kKvDim, kH, rng), wo(kH, a, rng),
                        wg(f, kH, rng), wu(f, kH, rng), wd(kH, f, rng), wl(v, kH, rng);
            struct Row { const char *name; size_t bytes; double us; };
            std::vector<Row> rows;
            auto add = [&](const char *name, size_t bytes, double us) { rows.push_back({name, bytes, us}); std::printf("  GPU%d %-10s %7.1f us  %6.1f GB/s\n", d, name, us, bytes / (us * 1000.0)); };
            add("QKV", wq.bytes + wgate.bytes + wkv.bytes, bench_shape([&](int i) {
                launch_verify_projections(x, kH, {wq[i], wgate[i], y, y + 4 * a, a},
                                          {wkv[i], wkv[i] + wkv.n_tiles / 2, y + 8 * a, y + 8 * a + 1024, ModelConfig::kKvDim}, dev[d].stream);
            }, dev[d].stream));
            add("O", wo.bytes, bench_shape([&](int i) { launch_fq4_gemm_f16(wo[i], x, dev[d].peer_sink, kH, a, 4, dev[d].stream); }, dev[d].stream));
            add("gate+up", wg.bytes + wu.bytes, bench_shape([&](int i) {
                launch_verify_projections(x, kH, {wg[i], wu[i], y, y + 4 * f, f}, {}, dev[d].stream);
            }, dev[d].stream));
            add("down", wd.bytes, bench_shape([&](int i) { launch_fq4_gemm_f16(wd[i], x, dev[d].peer_sink, kH, f, 4, dev[d].stream); }, dev[d].stream));
            add("lm_head", wl.bytes, bench_shape([&](int i) { launch_fq4_gemm_f32(wl[i], x, y, v, kH, 4, dev[d].stream); }, dev[d].stream));
            double layer_us = 0;
            for (size_t i = 0; i + 1 < rows.size(); ++i) layer_us += rows[i].us;
            std::printf("  GPU%d per layer: %.1f us -> x52 = %.2f ms; + lm_head = %.2f ms per step\n", d, layer_us, layer_us * 52 / 1000.0, (layer_us * 52 + rows.back().us) / 1000.0);
            check(hipFree(qs)); check(hipFree(scale)); check(hipFree(qsum)); check(hipFree(y));
        }
    }
    std::fflush(stdout);
    for (int d = 0; d < 2; ++d) { check(hipSetDevice(d)); destroy_dev(dev[d]); }
    return 0;
}
