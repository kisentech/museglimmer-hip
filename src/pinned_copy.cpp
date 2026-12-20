#include "museglimmer/pinned_copy.hpp"
#include "museglimmer/hip_utils.hpp"

#include <algorithm>
#include <cstring>

namespace museglimmer {

void PinnedStager::init(int dev_id, size_t chunk_bytes) {
    destroy();
    dev_id_      = dev_id;
    chunk_bytes_ = chunk_bytes;
    next_slot_   = 0;

    HIP_CHECK_THROW(hipSetDevice(dev_id_));
    HIP_CHECK_THROW(hipHostMalloc(reinterpret_cast<void **>(&base_),
                                  static_cast<size_t>(kNumSlots) * chunk_bytes_,
                                  hipHostMallocDefault));
    for (int i = 0; i < kNumSlots; ++i) {
        slots_[i].ptr           = base_ + static_cast<size_t>(i) * chunk_bytes_;
        slots_[i].in_use        = false;
        slots_[i].pending_dst   = nullptr;
        slots_[i].pending_bytes = 0;
        HIP_CHECK_THROW(hipEventCreateWithFlags(&slots_[i].ev, hipEventDisableTiming));
    }
}

void PinnedStager::destroy() {
    if (!base_) return;
    if (dev_id_ >= 0) (void)hipSetDevice(dev_id_);
    for (int i = 0; i < kNumSlots; ++i) {
        if (slots_[i].ev) {
            (void)hipEventDestroy(slots_[i].ev);
            slots_[i].ev = nullptr;
        }
        slots_[i].ptr           = nullptr;
        slots_[i].in_use        = false;
        slots_[i].pending_dst   = nullptr;
        slots_[i].pending_bytes = 0;
    }
    (void)hipHostFree(base_);
    base_        = nullptr;
    chunk_bytes_ = 0;
    next_slot_   = 0;
    dev_id_      = -1;
}

void PinnedStager::drain_slot(Slot & sl) {
    if (!sl.in_use) return;
    HIP_CHECK_THROW(hipEventSynchronize(sl.ev));
    if (sl.pending_dst && sl.pending_bytes > 0) {
        std::memcpy(sl.pending_dst, sl.ptr, sl.pending_bytes);
    }
    sl.in_use        = false;
    sl.pending_dst   = nullptr;
    sl.pending_bytes = 0;
}

void PinnedStager::upload(hipStream_t stream, void * dst_dev, const void * src_host, size_t bytes) {
    if (bytes == 0) return;
    auto *       dst = static_cast<uint8_t *>(dst_dev);
    const auto * src = static_cast<const uint8_t *>(src_host);
    size_t off = 0;
    while (off < bytes) {
        const size_t len = std::min(chunk_bytes_, bytes - off);
        Slot & sl = slots_[next_slot_];
        next_slot_ = (next_slot_ + 1) % kNumSlots;
        drain_slot(sl);

        std::memcpy(sl.ptr, src + off, len);
        HIP_CHECK_THROW(hipMemcpyAsync(dst + off, sl.ptr, len, hipMemcpyHostToDevice, stream));
        HIP_CHECK_THROW(hipEventRecord(sl.ev, stream));
        sl.in_use        = true;
        sl.pending_dst   = nullptr;
        sl.pending_bytes = 0;
        off += len;
    }
}

void PinnedStager::download(hipStream_t stream, void * dst_host, const void * src_dev, size_t bytes) {
    if (bytes == 0) return;
    auto *       dst = static_cast<uint8_t *>(dst_host);
    const auto * src = static_cast<const uint8_t *>(src_dev);
    size_t off = 0;
    while (off < bytes) {
        const size_t len = std::min(chunk_bytes_, bytes - off);
        Slot & sl = slots_[next_slot_];
        next_slot_ = (next_slot_ + 1) % kNumSlots;
        drain_slot(sl);

        HIP_CHECK_THROW(hipMemcpyAsync(sl.ptr, src + off, len, hipMemcpyDeviceToHost, stream));
        HIP_CHECK_THROW(hipEventRecord(sl.ev, stream));
        sl.in_use        = true;
        sl.pending_dst   = dst + off;
        sl.pending_bytes = len;
        off += len;
    }
}

void PinnedStager::wait_all() {
    for (int i = 0; i < kNumSlots; ++i) {
        drain_slot(slots_[i]);
    }
}

} // namespace museglimmer
