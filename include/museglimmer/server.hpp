#pragma once

#include "museglimmer/engine.hpp"
#include "museglimmer/tokenizer.hpp"

#include <string>

namespace museglimmer {

struct ServerConfig {
    std::string host                     = "0.0.0.0";
    int         port                     = 8080;
    std::string api_key;
    std::string model_name               = "Muse-Glimmer-1.5-30B-INT4";
    size_t      cache_ram_mb             = 16384; // 16 GiB default host RAM prefix cache (0 disables)
    size_t      cache_max_slots          = 32;
    float       default_temperature      = 1.0f;
    float       default_top_p            = 0.95f;
    int32_t     default_top_k            = 64;
    float       default_min_p            = 0.0f;
    int32_t     default_max_tokens       = 16384;
    std::string default_reasoning_effort = "xhigh";
};

// Apply MUSEGLIMMER_DEFAULT_{TEMP,TOP_P,TOP_K,MIN_P,MAX_TOKENS,REASONING_EFFORT} env overrides to cfg.
void apply_server_config_env(ServerConfig & cfg);

bool run_http_server(Engine & engine, const Tokenizer & tok, const ServerConfig & scfg);
bool run_chat_codec_self_test();

} // namespace museglimmer
