#include <signal.h>
#include <sys/prctl.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "museglimmer/config.hpp"
#include "museglimmer/engine.hpp"
#include "museglimmer/hip_utils.hpp"
#include "museglimmer/safetensors.hpp"
#include "museglimmer/server.hpp"
#include "museglimmer/tokenizer.hpp"

namespace {

std::string read_key_file(const std::string & path) {
    std::ifstream ifs(path);
    if (!ifs) { std::fprintf(stderr, "Failed to read API key file: %s\n", path.c_str()); std::exit(1); }
    std::string k;
    std::getline(ifs, k);
    while (!k.empty() && (k.back() == '\r' || k.back() == '\n' || k.back() == ' ')) k.pop_back();
    return k;
}

void inspect_safetensors(const std::string & dir) {
    museglimmer::RuntimeMeta meta;
    std::string err;
    if (museglimmer::load_runtime_meta(dir, meta, err)) {
        std::printf("\n=== Runtime Meta ===\n");
        std::printf("  rms_eps=%.2e qk_scale=%.4f logit_scale=%.4f softcap=%.1f\n",
                    meta.rms_eps, meta.qk_scale_fac, meta.logit_scale, meta.logit_softcap);
    }
    museglimmer::SafetensorsModel st;
    if (!st.open(dir, err)) {
        std::fprintf(stderr, "Failed to open safetensors: %s\n", err.c_str());
        std::exit(1);
    }
    std::printf("  Shards: %zu | Tensors: %zu\n", st.shard_count(), st.tensor_count());
}

} // namespace

int main(int argc, char ** argv) {
    // Prevent THP from collapsing/splitting process heap pages under GPU mappings.
    (void)prctl(PR_SET_THP_DISABLE, 1, 0, 0, 0);

    bool probe      = false;
    bool do_selftest = false;
    bool do_serve   = false;
    bool do_chat    = false;
    bool do_det     = false;
    bool do_tok_stdin = false;
    bool no_graphs  = false;
    bool symmetric  = false;
    uint64_t seed = 0;
    int32_t max_new = 128;
    int32_t ctx_len = 131072;
    int32_t ubatch  = 512;
    float   temp    = 1.0f;
    float   top_p   = 0.95f;
    int32_t top_k   = 64;
    float   min_p   = 0.0f;
    std::string kv_mode_s = "f16";
    std::string effort    = "xhigh";
    museglimmer::ServerConfig scfg;
    museglimmer::apply_server_config_env(scfg);
    std::string host      = scfg.host;
    int         port      = scfg.port;
    size_t      cache_ram_mb    = scfg.cache_ram_mb;
    size_t      cache_max_slots = scfg.cache_max_slots;
    if (const char * v = std::getenv("CACHE_RAM_MB"); v && *v) cache_ram_mb = static_cast<size_t>(std::max(0L, std::atol(v)));
    if (const char * v = std::getenv("CACHE_SLOTS"); v && *v)  cache_max_slots = static_cast<size_t>(std::max(0L, std::atol(v)));
    std::string key_file;
    std::string model_dir;
    if (const char * v = std::getenv("MODEL_DIR"); v && *v) model_dir = v;
    std::string dflash_dir;
    int32_t     dflash_draft = 3;
    bool        enable_vision = false;
    int32_t     max_image_tokens = 1024;
    std::string selftest_restore;
    std::string prompt_str = "What is 17 * 23? Answer with the final number.";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--probe") probe = true;
        else if (a == "--self-test") do_selftest = true;
        else if (a == "--serve") do_serve = true;
        else if (a == "--chat") do_chat = true;
        else if (a == "--determinism-test") do_det = true;
        else if (a == "--tokenize-stdin") do_tok_stdin = true;
        else if (a == "--no-graphs") no_graphs = true;
        else if (a == "--symmetric") symmetric = true;
        else if (a == "--vision") enable_vision = true;
        else if (a == "--max-image-tokens" && i + 1 < argc) max_image_tokens = std::stoi(argv[++i]);
        else if (a == "--kv" && i + 1 < argc) kv_mode_s = argv[++i];
        else if (a == "--dflash" && i + 1 < argc) dflash_dir = argv[++i];
        else if (a == "--draft-max" && i + 1 < argc) dflash_draft = std::stoi(argv[++i]);
        else if ((a == "--effort" || a == "--reasoning-effort") && i + 1 < argc) {
            effort = argv[++i];
            scfg.default_reasoning_effort = effort;
        }
        else if (a == "--prompt" && i + 1 < argc) prompt_str = argv[++i];
        else if (a == "--seed" && i + 1 < argc) seed = std::stoull(argv[++i]);
        else if (a == "--gen" && i + 1 < argc) max_new = std::stoi(argv[++i]);
        else if (a == "--max-tokens" && i + 1 < argc) {
            int32_t mt = std::stoi(argv[++i]);
            if (mt > 0) scfg.default_max_tokens = mt;
        }
        else if (a == "--ctx" && i + 1 < argc) ctx_len = std::stoi(argv[++i]);
        else if (a == "--ubatch" && i + 1 < argc) ubatch = std::stoi(argv[++i]);
        else if (a == "--temp" && i + 1 < argc) {
            temp = std::stof(argv[++i]);
            scfg.default_temperature = temp;
        }
        else if (a == "--top-p" && i + 1 < argc) {
            top_p = std::stof(argv[++i]);
            scfg.default_top_p = top_p;
        }
        else if (a == "--top-k" && i + 1 < argc) {
            top_k = std::stoi(argv[++i]);
            scfg.default_top_k = top_k;
        }
        else if (a == "--min-p" && i + 1 < argc) {
            min_p = std::stof(argv[++i]);
            scfg.default_min_p = min_p;
        }
        else if (a == "--host" && i + 1 < argc) host = argv[++i];
        else if (a == "--port" && i + 1 < argc) port = std::stoi(argv[++i]);
        else if (a == "--cache-ram-mb" && i + 1 < argc) cache_ram_mb = static_cast<size_t>(std::max(0L, std::atol(argv[++i])));
        else if (a == "--cache-slots" && i + 1 < argc) cache_max_slots = static_cast<size_t>(std::max(0L, std::atol(argv[++i])));
        else if (a == "--api-key-file" && i + 1 < argc) key_file = argv[++i];
        else if (a == "--selftest-restore" && i + 1 < argc) selftest_restore = argv[++i];
        else if (a[0] != '-') model_dir = a;
    }

    if (do_selftest) {
        bool ok = museglimmer::run_chat_codec_self_test();
        if (ok && !model_dir.empty()) {
            museglimmer::Tokenizer tok_st;
            std::string err_st;
            if (!tok_st.load_from_dir(model_dir, err_st)) {
                std::fprintf(stderr, "Tokenizer self-test error: %s\n", err_st.c_str());
                return 1;
            }
            std::printf("[PASS] tokenizer loaded from %s (vocab=%zu)\n", model_dir.c_str(), tok_st.vocab_size());
        }
        return ok ? 0 : 1;
    }

    if (probe) {
        museglimmer::run_dual_gpu_probe();
        if (!model_dir.empty()) inspect_safetensors(model_dir);
        return 0;
    }

    if (model_dir.empty()) {
        std::fprintf(stderr, "Usage: %s <model_dir> [--serve|--chat] [--ctx N] [--kv f16|fq4] [--temp F] [--no-graphs]\n", argv[0]);
        return 1;
    }

    museglimmer::Tokenizer tok;
    std::string err;
    if (!tok.load_from_dir(model_dir, err)) {
        std::fprintf(stderr, "Tokenizer error: %s\n", err.c_str());
        return 1;
    }

    if (do_tok_stdin) {
        std::string line;
        while (std::getline(std::cin, line)) {
            auto ids = tok.encode(line, false);
            for (size_t i = 0; i < ids.size(); ++i) {
                if (i > 0) std::putchar(' ');
                std::printf("%d", ids[i]);
            }
            std::putchar('\n');
        }
        return 0;
    }

    museglimmer::TpSplitPlan plan;
    if (symmetric) {
        plan.ffn_dim[0] = 9984; plan.ffn_dim[1] = 9984;
        plan.attn_q_heads[0] = 16; plan.attn_q_heads[1] = 16;
        plan.vocab_dim[0] = 101024; plan.vocab_dim[1] = 101024;
        plan.df_kv_heads[0] = 4; plan.df_kv_heads[1] = 4;
    }

    if (const char * value = std::getenv("MUSE_FFN_GPU0")) {
        char * end = nullptr;
        const long rows = std::strtol(value, &end, 10);
        if (symmetric || *end || rows < 11264 || rows > 13056 || rows % 256 != 0) {
            std::fprintf(stderr, "MUSE_FFN_GPU0 requires a multiple of 256 in [11264,13056] without --symmetric\n");
            return 1;
        }
        plan.ffn_dim[0] = static_cast<int32_t>(rows);
        plan.ffn_dim[1] = museglimmer::ModelConfig::kIntermediateSize - plan.ffn_dim[0];
    }

    museglimmer::EngineConfig ecfg;
    ecfg.max_ctx      = ctx_len;
    ecfg.use_graphs   = !no_graphs;
    ecfg.ubatch       = ubatch;
    ecfg.dflash_dir       = dflash_dir;
    ecfg.dflash_draft     = dflash_draft;
    ecfg.enable_vision    = enable_vision;
    ecfg.max_image_tokens = max_image_tokens;
    ecfg.kv_mode          = (kv_mode_s == "fq4" || kv_mode_s == "q4") ? museglimmer::KvCacheMode::FQ4 : museglimmer::KvCacheMode::FP16;

    museglimmer::Engine engine;
    if (!engine.init(model_dir, ecfg, plan, err)) {
        std::fprintf(stderr, "Engine init failed: %s\n", err.c_str());
        return 1;
    }

    if (!selftest_restore.empty()) {
        size_t comma = selftest_restore.find(',');
        if (comma == std::string::npos) {
            std::fprintf(stderr, "Expected --selftest-restore N,K\n");
            return 1;
        }
        int32_t n_tok = std::stoi(selftest_restore.substr(0, comma));
        int32_t k_rep = std::stoi(selftest_restore.substr(comma + 1));
        return engine.run_restore_selftest(n_tok, k_rep) ? 0 : 1;
    }

    if (do_serve) {
        const pid_t orig_ppid = getppid();
        (void)prctl(PR_SET_PDEATHSIG, SIGTERM);
        if (getppid() != orig_ppid) {
            return 0;
        }
        scfg.host            = host;
        scfg.port            = port;
        scfg.cache_ram_mb    = cache_ram_mb;
        scfg.cache_max_slots = cache_max_slots;
        if (!key_file.empty()) scfg.api_key = read_key_file(key_file);
        return museglimmer::run_http_server(engine, tok, scfg) ? 0 : 1;
    }

    std::string full_prompt = prompt_str;
    if (do_chat) {
        std::vector<museglimmer::ChatMessage> msgs;
        museglimmer::ChatMessage m;
        m.role = "user";
        m.content = prompt_str;
        msgs.push_back(std::move(m));
        full_prompt = tok.format_chat(msgs, effort, true);
    }

    auto ids = tok.encode(full_prompt, true);
    museglimmer::SamplingParams sp;
    sp.seed = seed;
    sp.temperature = temp;
    sp.top_p       = top_p;
    sp.top_k       = top_k;
    sp.min_p       = min_p;
    std::vector<int32_t> stops = { tok.eos_id(), tok.end_of_text_id() };
    museglimmer::GenTimings timings;

    std::printf("Prompt (%zu tokens): ", ids.size());
    std::fflush(stdout);
    auto out = engine.generate(ids, max_new, sp, stops, [&](int32_t id) {
        std::string s = tok.decode_token(id);
        std::fwrite(s.data(), 1, s.size(), stdout);
        std::fflush(stdout);
        return true;
    }, timings);
    std::printf("\n\n--- stats: pp=%d (%.1f ms, %.1f t/s) | gen=%d (%.1f ms, %.2f t/s) | draft=%d/%d (vsteps=%d) ---\n",
                timings.prompt_tokens, timings.prefill_ms,
                timings.prefill_ms > 0 ? (timings.prompt_tokens - timings.cached_tokens) * 1000.0 / timings.prefill_ms : 0.0,
                timings.output_tokens, timings.decode_ms,
                timings.decode_ms > 0 ? timings.output_tokens * 1000.0 / timings.decode_ms : 0.0,
                timings.accepted_tokens, timings.drafted_tokens, timings.verify_steps);

    if (do_det) {
        std::printf("\n=== Determinism Re-run ===\n");
        engine.reset_cache();
        museglimmer::GenTimings timings2;
        auto out2 = engine.generate(ids, max_new, sp, stops, nullptr, timings2);
        const size_t n = std::min(out.size(), out2.size());
        size_t mismatches = (out.size() > out2.size()) ? (out.size() - out2.size()) : (out2.size() - out.size());
        for (size_t i = 0; i < n; ++i) {
            if (out[i] != out2[i]) ++mismatches;
        }
        std::printf("  Determinism check: %zu/%zu mismatches (%s)\n",
                    mismatches, out.size(), mismatches == 0 ? "PASS" : "FAIL");
        if (mismatches != 0) return 1;
    }
    return 0;
}
