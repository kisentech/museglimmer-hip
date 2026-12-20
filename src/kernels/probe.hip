#include <chrono>
#include <cstdio>

#include "museglimmer/hip_utils.hpp"

namespace museglimmer {

namespace {

__global__ void vram_copy_kernel(const float4 * __restrict__ src,
                                 float4 * __restrict__ dst,
                                 size_t n_vec4) {
    const size_t idx    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n_vec4; i += stride) {
        dst[i] = src[i];
    }
}

double measure_vram_bandwidth_gbps(int device_id, size_t bytes, int iters) {
    HIP_CHECK(hipSetDevice(device_id));
    float4 * d_src = nullptr;
    float4 * d_dst = nullptr;
    HIP_CHECK(hipMalloc(&d_src, bytes));
    HIP_CHECK(hipMalloc(&d_dst, bytes));
    HIP_CHECK(hipMemset(d_src, 1, bytes));

    const size_t n_vec4 = bytes / sizeof(float4);
    hipLaunchKernelGGL(vram_copy_kernel, dim3(1024), dim3(256), 0, 0, d_src, d_dst, n_vec4);
    HIP_CHECK(hipDeviceSynchronize());

    hipEvent_t ev_start, ev_stop;
    HIP_CHECK(hipEventCreate(&ev_start));
    HIP_CHECK(hipEventCreate(&ev_stop));
    HIP_CHECK(hipEventRecord(ev_start, 0));
    for (int i = 0; i < iters; ++i) {
        hipLaunchKernelGGL(vram_copy_kernel, dim3(1024), dim3(256), 0, 0, d_src, d_dst, n_vec4);
    }
    HIP_CHECK(hipEventRecord(ev_stop, 0));
    HIP_CHECK(hipEventSynchronize(ev_stop));

    float ms = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&ms, ev_start, ev_stop));
    HIP_CHECK(hipEventDestroy(ev_start));
    HIP_CHECK(hipEventDestroy(ev_stop));
    HIP_CHECK(hipFree(d_src));
    HIP_CHECK(hipFree(d_dst));

    return (2.0 * static_cast<double>(bytes) * static_cast<double>(iters)) / (static_cast<double>(ms) * 1e6);
}

void measure_pcie_bandwidth(int device_id, size_t bytes, int iters, double & h2d_gbps, double & d2h_gbps) {
    HIP_CHECK(hipSetDevice(device_id));
    void * h_buf = nullptr;
    void * d_buf = nullptr;
    HIP_CHECK(hipHostMalloc(&h_buf, bytes, hipHostMallocDefault));
    HIP_CHECK(hipMalloc(&d_buf, bytes));

    HIP_CHECK(hipMemcpy(d_buf, h_buf, bytes, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(h_buf, d_buf, bytes, hipMemcpyDeviceToHost));
    HIP_CHECK(hipDeviceSynchronize());

    hipEvent_t ev0, ev1;
    HIP_CHECK(hipEventCreate(&ev0));
    HIP_CHECK(hipEventCreate(&ev1));

    HIP_CHECK(hipEventRecord(ev0, 0));
    for (int i = 0; i < iters; ++i) HIP_CHECK(hipMemcpyAsync(d_buf, h_buf, bytes, hipMemcpyHostToDevice, 0));
    HIP_CHECK(hipEventRecord(ev1, 0));
    HIP_CHECK(hipEventSynchronize(ev1));
    float ms_h2d = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&ms_h2d, ev0, ev1));

    HIP_CHECK(hipEventRecord(ev0, 0));
    for (int i = 0; i < iters; ++i) HIP_CHECK(hipMemcpyAsync(h_buf, d_buf, bytes, hipMemcpyDeviceToHost, 0));
    HIP_CHECK(hipEventRecord(ev1, 0));
    HIP_CHECK(hipEventSynchronize(ev1));
    float ms_d2h = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&ms_d2h, ev0, ev1));

    HIP_CHECK(hipEventDestroy(ev0));
    HIP_CHECK(hipEventDestroy(ev1));
    HIP_CHECK(hipFree(d_buf));
    HIP_CHECK(hipHostFree(h_buf));

    h2d_gbps = (static_cast<double>(bytes) * iters) / (static_cast<double>(ms_h2d) * 1e6);
    d2h_gbps = (static_cast<double>(bytes) * iters) / (static_cast<double>(ms_d2h) * 1e6);
}

double measure_allreduce_us(size_t bytes, int iters) {
    void * d0 = nullptr, * d1 = nullptr, * h0 = nullptr, * h1 = nullptr;
    hipStream_t s0, s1;
    HIP_CHECK(hipHostMalloc(&h0, bytes, hipHostMallocDefault));
    HIP_CHECK(hipHostMalloc(&h1, bytes, hipHostMallocDefault));
    HIP_CHECK(hipSetDevice(0));
    HIP_CHECK(hipMalloc(&d0, bytes));
    HIP_CHECK(hipStreamCreate(&s0));
    HIP_CHECK(hipSetDevice(1));
    HIP_CHECK(hipMalloc(&d1, bytes));
    HIP_CHECK(hipStreamCreate(&s1));

    auto run_once = [&]() {
        HIP_CHECK(hipSetDevice(0));
        HIP_CHECK(hipMemcpyAsync(h0, d0, bytes, hipMemcpyDeviceToHost, s0));
        HIP_CHECK(hipSetDevice(1));
        HIP_CHECK(hipMemcpyAsync(h1, d1, bytes, hipMemcpyDeviceToHost, s1));
        HIP_CHECK(hipStreamSynchronize(s0));
        HIP_CHECK(hipStreamSynchronize(s1));
        HIP_CHECK(hipSetDevice(0));
        HIP_CHECK(hipMemcpyAsync(d0, h1, bytes, hipMemcpyHostToDevice, s0));
        HIP_CHECK(hipSetDevice(1));
        HIP_CHECK(hipMemcpyAsync(d1, h0, bytes, hipMemcpyHostToDevice, s1));
        HIP_CHECK(hipStreamSynchronize(s0));
        HIP_CHECK(hipStreamSynchronize(s1));
    };

    for (int i = 0; i < 10; ++i) run_once();
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) run_once();
    auto t1 = std::chrono::steady_clock::now();

    HIP_CHECK(hipSetDevice(0));
    HIP_CHECK(hipStreamDestroy(s0));
    HIP_CHECK(hipFree(d0));
    HIP_CHECK(hipSetDevice(1));
    HIP_CHECK(hipStreamDestroy(s1));
    HIP_CHECK(hipFree(d1));
    HIP_CHECK(hipHostFree(h0));
    HIP_CHECK(hipHostFree(h1));

    return std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(iters);
}

__global__ void spin_rate_kernel(const uint32_t * __restrict__ flag, uint64_t * __restrict__ out_ticks, uint32_t iters) {
    const uint64_t t0 = static_cast<uint64_t>(wall_clock64());
    uint32_t acc = 0;
    for (uint32_t i = 0; i < iters; ++i) {
        acc += __hip_atomic_load(flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    const uint64_t t1 = static_cast<uint64_t>(wall_clock64());
    out_ticks[0] = t1 - t0;
    out_ticks[1] = acc;
}

void measure_spin_rate(int device_id, int & wall_khz, double & iters_per_sec) {
    HIP_CHECK(hipSetDevice(device_id));
    wall_khz = 0;
    (void)hipDeviceGetAttribute(&wall_khz, hipDeviceAttributeWallClockRate, device_id);
    uint32_t * h_flag = nullptr;
    uint64_t * h_out  = nullptr;
    HIP_CHECK(hipHostMalloc(reinterpret_cast<void **>(&h_flag), sizeof(uint32_t), hipHostMallocMapped | hipHostMallocCoherent));
    HIP_CHECK(hipHostMalloc(reinterpret_cast<void **>(&h_out), 2 * sizeof(uint64_t), hipHostMallocMapped | hipHostMallocCoherent));
    *h_flag = 0;
    const uint32_t iters = 200000;
    auto t0 = std::chrono::steady_clock::now();
    hipLaunchKernelGGL(spin_rate_kernel, dim3(1), dim3(1), 0, 0, h_flag, h_out, iters);
    HIP_CHECK(hipDeviceSynchronize());
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    iters_per_sec = (sec > 0.0) ? (iters / sec) : 0.0;
    HIP_CHECK(hipHostFree(h_flag));
    HIP_CHECK(hipHostFree(h_out));
}

} // namespace

GpuInfo query_gpu_info(int device_id) {
    hipDeviceProp_t prop {};
    HIP_CHECK(hipGetDeviceProperties(&prop, device_id));
    HIP_CHECK(hipSetDevice(device_id));
    size_t free_b = 0, total_b = 0;
    HIP_CHECK(hipMemGetInfo(&free_b, &total_b));
    GpuInfo info;
    info.device_id  = device_id;
    info.name       = prop.name;
    info.gcn_arch   = prop.gcnArchName;
    info.total_vram = total_b;
    info.free_vram  = free_b;
    info.cu_count   = prop.multiProcessorCount;
    info.warp_size  = prop.warpSize;
    info.pci_bus_id = prop.pciBusID;
    return info;
}

void run_dual_gpu_probe() {
    int count = 0;
    HIP_CHECK(hipGetDeviceCount(&count));
    std::printf("=== HIP Devices (%d) ===\n", count);
    for (int i = 0; i < count; ++i) {
        GpuInfo g = query_gpu_info(i);
        double vram_gbps = measure_vram_bandwidth_gbps(i, 256ull * 1024 * 1024, 20);
        double h2d = 0.0, d2h = 0.0;
        measure_pcie_bandwidth(i, 64ull * 1024 * 1024, 10, h2d, d2h);
        std::printf("  ROCm%d [PCI %02x:00.0] %s (%s) | CUs=%d wave=%d | VRAM %.0f/%.0f MiB free\n",
                    g.device_id, g.pci_bus_id, g.name.c_str(), g.gcn_arch.c_str(),
                    g.cu_count, g.warp_size,
                    g.free_vram / (1024.0 * 1024.0), g.total_vram / (1024.0 * 1024.0));
        int wall_khz = 0;
        double spin_ips = 0.0;
        measure_spin_rate(i, wall_khz, spin_ips);
        std::printf("         VRAM copy: %.1f GB/s | PCIe H2D: %.2f GB/s, D2H: %.2f GB/s | wall=%d kHz, spin=%.2f M/s\n",
                    vram_gbps, h2d, d2h, wall_khz, spin_ips / 1e6);
    }
    if (count >= 2) {
        int p2p01 = 0, p2p10 = 0;
        HIP_CHECK(hipDeviceCanAccessPeer(&p2p01, 0, 1));
        HIP_CHECK(hipDeviceCanAccessPeer(&p2p10, 1, 0));
        std::printf("\n=== Dual-GPU Communication ===\n");
        std::printf("  P2P access: 0->1=%d, 1->0=%d\n", p2p01, p2p10);
        const double ar_1  = measure_allreduce_us(1 * 6656 * 2, 200);
        const double ar_16 = measure_allreduce_us(16 * 6656 * 2, 200);
        std::printf("  Host-staged AllReduce (FP16, hidden=6656):\n");
        std::printf("    1 tok  ( 13 KiB): %7.1f us  (104x = %.2f ms/step)\n", ar_1, ar_1 * 104.0 / 1000.0);
        std::printf("    16 tok (208 KiB): %7.1f us  (104x = %.2f ms/step)\n", ar_16, ar_16 * 104.0 / 1000.0);
    }
}

} // namespace museglimmer
