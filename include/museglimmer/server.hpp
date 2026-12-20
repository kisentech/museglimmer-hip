#pragma once

#include "museglimmer/engine.hpp"
#include "museglimmer/tokenizer.hpp"

#include <string>

namespace museglimmer {

struct ServerConfig {
    std::string host            = "0.0.0.0";
    int         port            = 8080;
    std::string api_key;
    std::string model_name      = "Muse-Glimmer-1.5-30B-INT4";
    size_t      cache_ram_mb    = 16384; // 16 GiB default host RAM prefix cache (0 disables)
    size_t      cache_max_slots = 32;
};

bool run_http_server(Engine & engine, const Tokenizer & tok, const ServerConfig & scfg);

} // namespace museglimmer
