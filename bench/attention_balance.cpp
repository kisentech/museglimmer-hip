// Link against the project's glimmer_ops.hip object with the HIP compiler.
#include "museglimmer/kernels.hpp"
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

using namespace museglimmer;
static void check(hipError_t e) {
    if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
}

template<class T> struct Buffer {
    T *p;
    explicit Buffer(size_t n) { check(hipMalloc(reinterpret_cast<void **>(&p), n * sizeof(T))); }
    ~Buffer() { (void)hipFree(p); }
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
    void put(const std::vector<T> &v) { check(hipMemcpy(p, v.data(), v.size()*sizeof(T), hipMemcpyHostToDevice)); }
};

int main() {
    constexpr int cap = 131072, batch = 4, reps = 60;
    std::mt19937 rng(2026);
    for (int d : {0, 1}) {
        check(hipSetDevice(d));
        const int heads = d ? 12 : 20, off = d ? 20 : 0;
        const int rows = batch * heads, n = rows * 128;
        Buffer<float> q(n), gate(n), result(n), partial(n * 256), ml(2 * rows * 256);
        Buffer<uint8_t> k(cap * 128), v(cap * 128);
        Buffer<__half> scale(cap * 8), zero(cap * 8);
        Buffer<StepParams> params(1);
        std::vector<float> values(n), ref(n);
        for (auto dst : {&q, &gate}) {
            for (float &x : values) x = std::uniform_real_distribution<float>(-0.3, 0.3)(rng);
            dst->put(values);
        }
        std::vector<uint8_t> bytes(cap * 128);
        for (auto dst : {&k, &v}) {
            for (auto &x : bytes) x = rng();
            dst->put(bytes);
        }
        scale.put(std::vector<__half>(cap*8, __float2half(0.05f)));
        zero.put(std::vector<__half>(cap*8, __float2half(-7.5f)));
        hipEvent_t start, end;
        check(hipEventCreate(&start));
        check(hipEventCreate(&end));
        for (int pos : {5101, 38180, 65539, 130003}) {
            StepParams step{};
            step.pos_start = pos;
            step.batch = batch;
            params.put({step});
            const int splits = pos < 32768 ? 16 : 64;
            auto run = [&] {
                launch_glimmer_attn_decode_gated(q.p, gate.p, nullptr, nullptr,
                    k.p, scale.p, zero.p, v.p, scale.p, zero.p,
                    partial.p, ml.p, result.p, heads, off, 2, 16, cap, 1,
                    KvCacheMode::FQ4, splits, params.p, batch, nullptr);
            };
            for (int mask : {0, 3, 3, 0}) {
                setenv("MUSE_ATTN_COMPACT", mask ? "3" : "0", 1);
                check(hipMemset(result.p, 0xff, n*sizeof(float)));
                for (int j = 0; j < 5; ++j) run();
                check(hipEventRecord(start));
                for (int j = 0; j < reps; ++j) run();
                check(hipEventRecord(end));
                check(hipEventSynchronize(end));
                float ms;
                check(hipEventElapsedTime(&ms, start, end));
                check(hipMemcpy(values.data(), result.p, n*sizeof(float), hipMemcpyDeviceToHost));
                for (float x : values) if (!std::isfinite(x)) throw std::runtime_error("non-finite attention");
                if (!mask) ref = values;
                else if (std::memcmp(values.data(), ref.data(), n*sizeof(float)))
                    throw std::runtime_error("attention output mismatch");
                std::printf("gpu=%d pos=%d compact=%d us=%.2f\n", d, pos, mask != 0, ms*1000/reps);
                std::fflush(stdout);
            }
        }
        check(hipEventDestroy(start));
        check(hipEventDestroy(end));
    }
}
