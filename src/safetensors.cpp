#include "museglimmer/safetensors.hpp"

#include "museglimmer/json.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstring>
#include <fstream>
#include <set>
#include <sstream>

namespace museglimmer {

namespace {

TensorDtype parse_dtype(const std::string & s) {
    if (s == "BF16") return TensorDtype::BF16;
    if (s == "F16")  return TensorDtype::F16;
    if (s == "F32")  return TensorDtype::F32;
    if (s == "U8")   return TensorDtype::U8;
    if (s == "I8")   return TensorDtype::I8;
    if (s == "I32")  return TensorDtype::I32;
    if (s == "I64")  return TensorDtype::I64;
    return TensorDtype::Unknown;
}

bool read_file_to_string(const std::string & path, std::string & out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    std::ostringstream oss;
    oss << ifs.rdbuf();
    out = oss.str();
    return true;
}

} // namespace

const char * dtype_name(TensorDtype dt) {
    switch (dt) {
        case TensorDtype::BF16: return "BF16";
        case TensorDtype::F16:  return "F16";
        case TensorDtype::F32:  return "F32";
        case TensorDtype::U8:   return "U8";
        case TensorDtype::I8:   return "I8";
        case TensorDtype::I32:  return "I32";
        case TensorDtype::I64:  return "I64";
        default:                return "UNKNOWN";
    }
}

SafetensorsModel::~SafetensorsModel() {
    close();
}

void SafetensorsModel::close() {
    for (auto & sh : shards_) {
        if (sh.base && sh.base != MAP_FAILED) {
            munmap(sh.base, sh.size);
        }
        if (sh.fd >= 0) {
            ::close(sh.fd);
        }
        sh.base = nullptr;
        sh.fd   = -1;
        sh.size = 0;
    }
    shards_.clear();
}

bool SafetensorsModel::open_shard_file(const std::string & path, std::string & err) {
    Shard sh;
    sh.path = path;
    sh.fd   = ::open(sh.path.c_str(), O_RDONLY);
    if (sh.fd < 0) {
        err = "Failed to open shard " + sh.path;
        return false;
    }
    struct stat st {};
    if (fstat(sh.fd, &st) != 0 || st.st_size < 8) {
        err = "Failed to stat shard " + sh.path;
        ::close(sh.fd);
        return false;
    }
    sh.size = static_cast<size_t>(st.st_size);
    sh.base = mmap(nullptr, sh.size, PROT_READ, MAP_PRIVATE, sh.fd, 0);
    if (sh.base == MAP_FAILED) {
        err = "mmap failed for shard " + sh.path;
        ::close(sh.fd);
        return false;
    }

    uint64_t hlen = 0;
    std::memcpy(&hlen, sh.base, 8);
    if (8 + hlen > sh.size) {
        err = "Invalid header length in shard " + sh.path;
        munmap(sh.base, sh.size);
        ::close(sh.fd);
        return false;
    }

    std::string hdr_str(static_cast<const char *>(sh.base) + 8, static_cast<size_t>(hlen));
    Json hdr_json;
    if (!Json::parse(hdr_str, hdr_json) || !hdr_json.is_object()) {
        err = "Failed to parse safetensors header in " + sh.path;
        munmap(sh.base, sh.size);
        ::close(sh.fd);
        return false;
    }

    const int    shard_idx = static_cast<int>(shards_.size());
    const size_t data_base = 8 + static_cast<size_t>(hlen);
    shards_.push_back(sh);

    for (const auto & kv : hdr_json.as_object()) {
        if (kv.first == "__metadata__") continue;
        if (!kv.second.is_object()) continue;

        const Json * j_dt  = kv.second.find("dtype");
        const Json * j_shp = kv.second.find("shape");
        const Json * j_off = kv.second.find("data_offsets");
        if (!j_dt || !j_shp || !j_off || !j_shp->is_array() || !j_off->is_array() ||
            j_off->as_array().size() != 2) {
            continue;
        }

        TensorEntry te;
        te.name      = kv.first;
        te.shard_idx = shard_idx;
        te.dtype     = parse_dtype(j_dt->as_string());
        for (const auto & d : j_shp->as_array()) {
            te.shape.push_back(d.as_int());
        }
        const size_t off0 = static_cast<size_t>(j_off->as_array()[0].as_int());
        const size_t off1 = static_cast<size_t>(j_off->as_array()[1].as_int());
        te.data_off = data_base + off0;
        te.nbytes   = off1 - off0;
        entries_.emplace(te.name, std::move(te));
    }

    return true;
}

bool SafetensorsModel::open(const std::string & model_dir, std::string & err) {
    close();
    entries_.clear();

    const std::string index_path = model_dir + "/model.safetensors.index.json";
    std::string index_text;
    if (read_file_to_string(index_path, index_text)) {
        Json index_json;
        if (!Json::parse(index_text, index_json) || !index_json.is_object()) {
            err = "Failed to parse JSON in " + index_path;
            return false;
        }
        const Json * wm = index_json.find("weight_map");
        if (!wm || !wm->is_object()) {
            err = "Missing weight_map in " + index_path;
            return false;
        }
        std::set<std::string> shard_names;
        for (const auto & kv : wm->as_object()) {
            if (kv.second.is_string()) {
                shard_names.insert(kv.second.as_string());
            }
        }
        if (shard_names.empty()) {
            err = "No shards listed in " + index_path;
            return false;
        }
        shards_.reserve(shard_names.size());
        for (const auto & sname : shard_names) {
            if (!open_shard_file(model_dir + "/" + sname, err)) {
                close();
                return false;
            }
        }
        return true;
    }

    const std::string single_path = model_dir + "/model.safetensors";
    struct stat st {};
    if (stat(single_path.c_str(), &st) == 0) {
        return open_shard_file(single_path, err);
    }

    err = "Neither model.safetensors.index.json nor model.safetensors found in " + model_dir;
    return false;
}

const TensorEntry * SafetensorsModel::find(const std::string & name) const {
    auto it = entries_.find(name);
    if (it == entries_.end()) return nullptr;
    return &it->second;
}

const void * SafetensorsModel::data_ptr(const TensorEntry & entry) const {
    if (entry.shard_idx < 0 || entry.shard_idx >= static_cast<int>(shards_.size())) return nullptr;
    const auto & sh = shards_[entry.shard_idx];
    if (!sh.base || entry.data_off + entry.nbytes > sh.size) return nullptr;
    return static_cast<const uint8_t *>(sh.base) + entry.data_off;
}

const void * SafetensorsModel::data_ptr(const std::string & name) const {
    const TensorEntry * e = find(name);
    return e ? data_ptr(*e) : nullptr;
}

} // namespace museglimmer
