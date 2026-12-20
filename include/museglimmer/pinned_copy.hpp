#pragma once

#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>

namespace museglimmer {

// Per-device pinned-memory ring stager for async H2D / D2H transfers from/to pageable host buffers.
// Avoids handing pageable heap addresses to SDMA / hipMemcpyAsync.
class PinnedStager {
public:
    static constexpr int    kNumSlots         = 4;
    static constexpr size_t kDefaultChunkSize = 8ull * 1024 * 1024; // 8 MiB x 4 = 32 MiB

    PinnedStager() = default;
    ~PinnedStager() { destroy(); }

    PinnedStager(const PinnedStager &) = delete;
    PinnedStager & operator=(const PinnedStager &) = delete;

    void init(int dev_id, size_t chunk_bytes = kDefaultChunkSize);
    void destroy();
    bool is_initialized() const { return base_ != nullptr; }

    // Async host->device copy via pinned ring; returns once src_host has been copied into pinned RAM.
    void upload(hipStream_t stream, void * dst_dev, const void * src_host, size_t bytes);

    // Pipelined device->host copy via pinned ring; data is guaranteed in dst_host after wait_all().
    void download(hipStream_t stream, void * dst_host, const void * src_dev, size_t bytes);

    // Drains all pending downloads into their host destinations and waits for all uploads to finish.
    void wait_all();

private:
    struct Slot {
        uint8_t *  ptr           = nullptr;
        hipEvent_t ev            = nullptr;
        bool       in_use        = false;
        void *     pending_dst   = nullptr;
        size_t     pending_bytes = 0;
    };

    void drain_slot(Slot & sl);

    int       dev_id_      = -1;
    uint8_t * base_        = nullptr;
    size_t    chunk_bytes_ = 0;
    int       next_slot_   = 0;
    Slot      slots_[kNumSlots];
};

} // namespace museglimmer
