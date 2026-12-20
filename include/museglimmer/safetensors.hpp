#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace museglimmer {

enum class TensorDtype : uint8_t {
    Unknown = 0,
    BF16,
    F16,
    F32,
    U8,
    I8,
    I32,
    I64,
};

struct TensorEntry {
    std::string          name;
    int                  shard_idx = -1;
    TensorDtype          dtype     = TensorDtype::Unknown;
    std::vector<int64_t> shape;
    size_t               data_off  = 0;
    size_t               nbytes    = 0;

    int64_t numel() const {
        int64_t n = 1;
        for (int64_t d : shape) n *= d;
        return n;
    }
};

// Multi-shard or single-file safetensors reader with mmap and explicit munmap release.
class SafetensorsModel {
public:
    SafetensorsModel() = default;
    ~SafetensorsModel();

    SafetensorsModel(const SafetensorsModel &)            = delete;
    SafetensorsModel & operator=(const SafetensorsModel &) = delete;

    // Open model_dir (reads model.safetensors.index.json if present, else model.safetensors).
    bool open(const std::string & model_dir, std::string & err);
    void close();

    bool is_open() const { return !shards_.empty(); }

    const TensorEntry * find(const std::string & name) const;
    const void *        data_ptr(const TensorEntry & entry) const;
    const void *        data_ptr(const std::string & name) const;

    size_t tensor_count() const { return entries_.size(); }
    size_t shard_count()  const { return shards_.size(); }
    const std::unordered_map<std::string, TensorEntry> & entries() const { return entries_; }

private:
    bool open_shard_file(const std::string & path, std::string & err);

    struct Shard {
        std::string path;
        int         fd   = -1;
        void *      base = nullptr;
        size_t      size = 0;
    };

    std::vector<Shard>                           shards_;
    std::unordered_map<std::string, TensorEntry> entries_;
};

const char * dtype_name(TensorDtype dt);

} // namespace museglimmer
