// Link with both the candidate and a reference fq4_gemm.hip object. See verify_kernels.sh.
#include "museglimmer/kernels.hpp"
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

using namespace museglimmer;
namespace museglimmer {
extern decltype(launch_quantize_act_i8) reference_quant;
extern decltype(launch_swiglu_act_i8) reference_swiglu;
extern decltype(launch_rmsnorm_act_i8) reference_norm;
extern decltype(launch_fq4_gemm_f32) reference_gemv;
extern decltype(launch_fq4_gemm_f16) reference_half;
extern decltype(launch_verify_projections) reference_proj;
}

static void check(hipError_t status) {
    if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}

template<class T> struct Buffer {
    T *p = nullptr;
    explicit Buffer(size_t count) { check(hipMalloc(reinterpret_cast<void **>(&p), count * sizeof(T))); }
    ~Buffer() { (void)hipFree(p); }
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
    void put(const std::vector<T> &v) { check(hipMemcpy(p, v.data(), v.size()*sizeof(T), hipMemcpyHostToDevice)); }
    void compare(const Buffer &other, size_t count) {
        std::vector<T> a(count), b(count);
        check(hipMemcpy(a.data(), p, count*sizeof(T), hipMemcpyDeviceToHost));
        check(hipMemcpy(b.data(), other.p, count*sizeof(T), hipMemcpyDeviceToHost));
        if (std::memcmp(a.data(), b.data(), count*sizeof(T))) throw std::runtime_error("bitwise mismatch");
    }
};

struct Activation {
    Buffer<int8_t> x;
    Buffer<float> scale;
    Buffer<int32_t> sum;
    Activation(int n, int b) : x(n*b), scale(b), sum(n*b/256) {}
    ActI8 view() { return {x.p, scale.p, sum.p}; }
    void compare(Activation &ref, int n, int b) {
        x.compare(ref.x, n*b);
        scale.compare(ref.scale, b);
        sum.compare(ref.sum, n*b/256);
    }
};

int main() {
    std::mt19937 rng(42);
    for (int device : {0, 1}) {
        check(hipSetDevice(device));
        for (int dim : {256, 1536, 2560, 6656, 7424, 12544, 33280}) {
            for (int batch : {1, 2, 3, 4, 17, 512}) {
                std::vector<float> values(dim * batch);
                Buffer<float> x(values.size()), w(values.size()), norm(values.size()), ref_norm(values.size());
                for (auto dst : {&x, &w}) {
                    for (float &v : values) v = std::uniform_real_distribution<float>(-3, 3)(rng);
                    dst->put(values);
                }
                Activation ref(dim, batch), act(dim, batch);
                reference_quant(x.p, ref.view(), dim, batch, nullptr);
                launch_quantize_act_i8(x.p, act.view(), dim, batch, nullptr);
                act.compare(ref, dim, batch);
                reference_swiglu(x.p, w.p, ref.view(), dim, batch, nullptr);
                launch_swiglu_act_i8(x.p, w.p, act.view(), dim, batch, nullptr);
                act.compare(ref, dim, batch);
                for (bool output : {false, true}) {
                    reference_norm(x.p, w.p, output ? ref_norm.p : nullptr, ref.view(), dim, 1e-5f, batch, nullptr);
                    launch_rmsnorm_act_i8(x.p, w.p, output ? norm.p : nullptr, act.view(), dim, 1e-5f, batch, nullptr);
                    act.compare(ref, dim, batch);
                    if (output) norm.compare(ref_norm, dim * batch);
                }
                if (dim != 6656 || batch != 4) continue;
                const int q = device ? 1536 : 2560;
                const int dkv = device ? 384 : 640;
                struct Shape { int rows, second, kv; };
                const int f = device ? 7424 : 12544;
                for (auto [rows, second, kv] : {Shape{f, f, 0}, Shape{q, q, 256},
                                                Shape{q, 0, dkv}, Shape{dkv, dkv, 0}}) {
                    int total = rows + second + 2*kv;
                    std::vector<WTileFq4> tiles(total / 16 * (dim/256));
                    for (auto &tile : tiles) {
                        for (auto &v : tile.d) v = __float2half(0.01f);
                        for (auto &v : tile.off) v = __float2half(-7.5f);
                        for (auto &s : tile.qlh) for (auto &r : s) for (auto &v : r) v = rng();
                    }
                    Buffer<WTileFq4> weights(tiles.size());
                    weights.put(tiles);
                    Buffer<float> result(total*batch), expected(total*batch);
                    auto matrix = [&](int offset) { return weights.p + offset/16*(dim/256); };
                    int offset = 0;
                    for (int n : {rows, second, kv, kv}) {
                        if (n) reference_gemv(matrix(offset), act.view(), expected.p+batch*offset, n, dim, batch, nullptr);
                        offset += n;
                    }
                    auto pair = [&](int start, int n) -> ProjectionPair {
                        return {matrix(start), matrix(start+n), result.p+batch*start, result.p+batch*(start+n), n};
                    };
                    auto main = pair(0, rows);
                    if (!second) {
                        main.second = nullptr;
                        main.out_second = nullptr;
                    }
                    // The grouped launch must match the per-matrix reference products,
                    // and the committed grouped launch, bit for bit.
                    launch_verify_projections(act.view(), dim, main, pair(rows+second, kv), nullptr);
                    result.compare(expected, total * batch);
#ifdef HAVE_REFERENCE_PROJ
                    Buffer<float> grouped(total*batch);
                    auto pair_into = [&](float * out, int start, int n) {
                        return ProjectionPair{matrix(start), matrix(start+n), out+batch*start, out+batch*(start+n), n};
                    };
                    auto main_into = pair_into(grouped.p, 0, rows);
                    if (!second) { main_into.second = nullptr; main_into.out_second = nullptr; }
                    reference_proj(act.view(), dim, main_into, pair_into(grouped.p, rows+second, kv), nullptr);
                    grouped.compare(expected, total * batch);
#endif
                }
            }
        }
        std::printf("GPU %d PASS: quant, SwiGLU, RMSNorm, attention and FFN projections\n", device);
    }
}
