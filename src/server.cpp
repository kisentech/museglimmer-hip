#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <exception>
#include <string>
#include <vector>

#include "museglimmer/server.hpp"
#include "museglimmer/json.hpp"
#include "web_ui_html.hpp"

namespace museglimmer {

namespace {

bool base64_decode(const std::string & in, std::vector<uint8_t> & out) {
    static const int8_t T[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };
    out.clear();
    out.reserve(in.size() * 3 / 4);
    uint32_t acc = 0;
    int bits = 0;
    for (unsigned char c : in) {
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
        int8_t v = T[c];
        if (v == -2) break;
        if (v < 0) return false;
        acc = (acc << 6) | static_cast<uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<uint8_t>((acc >> bits) & 0xFF));
        }
    }
    return !out.empty();
}

bool send_all(int fd, const void * data, size_t len) {
    const auto * p = static_cast<const char *>(data);
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = send(fd, p + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return false;
        }
        sent += static_cast<size_t>(n);
    }
    return true;
}

void send_http(int fd, int status, const char * status_text, const std::string & content_type, const std::string & body) {
    char hdr[512];
    int hlen = std::snprintf(hdr, sizeof(hdr),
                             "HTTP/1.1 %d %s\r\n"
                             "Content-Type: %s\r\n"
                             "Content-Length: %zu\r\n"
                             "Connection: close\r\n"
                             "Access-Control-Allow-Origin: *\r\n\r\n",
                             status, status_text, content_type.c_str(), body.size());
    send_all(fd, hdr, static_cast<size_t>(hlen));
    if (!body.empty()) send_all(fd, body.data(), body.size());
}

void send_http_html(int fd, const unsigned char * data, size_t len) {
    char hdr[512];
    int hlen = std::snprintf(hdr, sizeof(hdr),
                             "HTTP/1.1 200 OK\r\n"
                             "Content-Type: text/html; charset=utf-8\r\n"
                             "Content-Length: %zu\r\n"
                             "Cache-Control: no-cache\r\n"
                             "Connection: close\r\n\r\n",
                             len);
    send_all(fd, hdr, static_cast<size_t>(hlen));
    send_all(fd, data, len);
}

void send_json_error(int fd, int status, const char * status_text, const std::string & msg) {
    Json err = Json::object();
    err.set("error", msg);
    send_http(fd, status, status_text, "application/json", err.dump());
}

bool send_sse_chunk(int fd, const std::string & data_json) {
    std::string chunk = "data: " + data_json + "\n\n";
    return send_all(fd, chunk.data(), chunk.size());
}

std::string lower_str(std::string s) {
    for (char & c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

bool is_client_disconnected(int fd) {
    struct pollfd pfd {};
    pfd.fd     = fd;
    pfd.events = POLLIN | POLLERR | POLLHUP;
#ifdef POLLRDHUP
    pfd.events |= POLLRDHUP;
#endif
    int r = poll(&pfd, 1, 0);
    if (r < 0) return errno != EINTR;
    if (r == 0) return false;
    if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) return true;
#ifdef POLLRDHUP
    if (pfd.revents & POLLRDHUP) return true;
#endif
    if (pfd.revents & POLLIN) {
        char b = 0;
        ssize_t n = recv(fd, &b, 1, MSG_PEEK | MSG_DONTWAIT);
        if (n == 0) return true;
        if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return true;
    }
    return false;
}

bool recv_with_deadline(int fd, char * dst, size_t cap,
                        std::chrono::steady_clock::time_point deadline, ssize_t & out_n) {
    while (true) {
        auto now = std::chrono::steady_clock::now();
        if (now >= deadline) return false;
        auto rem_ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
        if (rem_ms <= 0) return false;
        struct pollfd pfd {};
        pfd.fd     = fd;
        pfd.events = POLLIN;
        int pr = poll(&pfd, 1, static_cast<int>(std::min<int64_t>(rem_ms, 60000)));
        if (pr < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (pr == 0) continue;
        ssize_t n = recv(fd, dst, cap, 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        out_n = n;
        return true;
    }
}

bool read_http_headers(int fd, std::string & method, std::string & path, std::string & auth_hdr,
                       size_t & content_len, std::string & body_prefix) {
    static constexpr size_t kMaxHeaderBytes = 64 * 1024;
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);

    std::string buf;
    buf.reserve(4096);
    char tmp[4096];
    size_t hdr_end = std::string::npos;
    while (hdr_end == std::string::npos) {
        ssize_t n = 0;
        if (!recv_with_deadline(fd, tmp, sizeof(tmp), deadline, n)) return false;
        buf.append(tmp, static_cast<size_t>(n));
        hdr_end = buf.find("\r\n\r\n");
        if (hdr_end == std::string::npos && buf.size() > kMaxHeaderBytes) return false;
        if (hdr_end != std::string::npos && hdr_end > kMaxHeaderBytes) return false;
    }

    size_t first_line_end = buf.find("\r\n");
    std::string req_line = buf.substr(0, first_line_end);
    size_t sp1 = req_line.find(' ');
    size_t sp2 = req_line.find(' ', sp1 == std::string::npos ? 0 : sp1 + 1);
    if (sp1 == std::string::npos || sp2 == std::string::npos) return false;
    method = req_line.substr(0, sp1);
    path   = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
    if (size_t q = path.find('?'); q != std::string::npos) path.resize(q);

    content_len = 0;
    size_t p = first_line_end + 2;
    while (p < hdr_end) {
        size_t e = buf.find("\r\n", p);
        std::string line = buf.substr(p, e - p);
        size_t col = line.find(':');
        if (col != std::string::npos) {
            std::string k = lower_str(line.substr(0, col));
            std::string v = line.substr(col + 1);
            while (!v.empty() && (v[0] == ' ' || v[0] == '\t')) v.erase(v.begin());
            while (!v.empty() && (v.back() == ' ' || v.back() == '\t')) v.pop_back();
            if (k == "content-length") {
                char * endp = nullptr;
                unsigned long long cl = std::strtoull(v.c_str(), &endp, 10);
                if (endp == v.c_str() || *endp != '\0') return false;
                content_len = static_cast<size_t>(cl);
            } else if (k == "authorization") {
                auth_hdr = v;
            }
        }
        p = e + 2;
    }

    static constexpr size_t kMaxContentLen = 64 * 1024 * 1024;
    if (content_len > kMaxContentLen) return false;

    size_t body_start = hdr_end + 4;
    body_prefix = buf.substr(body_start);
    return true;
}

bool read_http_body(int fd, size_t content_len, std::string & body_prefix, std::string & body) {
    static constexpr size_t kMaxContentLen = 64 * 1024 * 1024;
    if (content_len > kMaxContentLen) return false;
    if (content_len == 0) {
        body.clear();
        return true;
    }
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(300);
    std::string buf = std::move(body_prefix);
    buf.reserve(content_len);
    char tmp[16384];
    while (buf.size() < content_len) {
        size_t need = content_len - buf.size();
        ssize_t n = 0;
        if (!recv_with_deadline(fd, tmp, std::min(sizeof(tmp), need), deadline, n)) return false;
        buf.append(tmp, static_cast<size_t>(n));
    }
    buf.resize(content_len);
    body = std::move(buf);
    return true;
}

ImageHash hash_image_bytes(const std::vector<uint8_t> & bytes, int32_t max_img_tok) {
    // 128-bit double-FNV1a + SplitMix64 avalanche over base64-decoded bytes + max_img_tok.
    uint64_t h1 = 0xcbf29ce484222325ULL ^ static_cast<uint64_t>(max_img_tok);
    uint64_t h2 = 0x84222325cbf29ce4ULL ^ (static_cast<uint64_t>(bytes.size()) * 0x9e3779b97f4a7c15ULL);
    for (size_t i = 0; i < bytes.size(); ++i) {
        h1 ^= bytes[i];
        h1 *= 0x100000001b3ULL;
        h2 ^= static_cast<uint64_t>(bytes[i]) + (i & 0xFFu);
        h2 *= 0x9e3779b97f4a7c15ULL;
        h2 ^= h2 >> 29;
    }
    auto mix64 = [](uint64_t z) {
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    };
    return { mix64(h1 ^ (h2 >> 17)), mix64(h2 ^ (h1 << 13)) };
}

struct ImageEmbdCache {
    struct Entry {
        ImageHash hash;
        int32_t   n_tokens = 0;
        std::shared_ptr<const std::vector<float>> embd;
        uint64_t  last_used = 0;
        size_t    bytes() const { return embd ? embd->size() * sizeof(float) : 0; }
    };
    static constexpr size_t kMaxEntries = 8;
    static constexpr size_t kMaxBytes   = 256ull * 1024 * 1024;

    std::vector<Entry> entries;
    uint64_t           tick = 0;

    bool find(const ImageHash & h, std::shared_ptr<const std::vector<float>> & out_embd, int32_t & out_n_tokens) {
        for (auto & e : entries) {
            if (e.hash == h) {
                e.last_used = ++tick;
                out_embd     = e.embd;
                out_n_tokens = e.n_tokens;
                return true;
            }
        }
        return false;
    }

    void put(const ImageHash & h, int32_t n_tokens, std::shared_ptr<const std::vector<float>> embd) {
        const size_t nb = embd ? embd->size() * sizeof(float) : 0;
        if (nb == 0 || nb > kMaxBytes) return;
        for (auto & e : entries) {
            if (e.hash == h) {
                e.n_tokens  = n_tokens;
                e.embd      = std::move(embd);
                e.last_used = ++tick;
                return;
            }
        }
        auto total_bytes = [&]() {
            size_t sum = 0;
            for (const auto & e : entries) sum += e.bytes();
            return sum;
        };
        while (!entries.empty() && (entries.size() >= kMaxEntries || total_bytes() + nb > kMaxBytes)) {
            auto victim = std::min_element(entries.begin(), entries.end(),
                                           [](const Entry & a, const Entry & b) { return a.last_used < b.last_used; });
            entries.erase(victim);
        }
        entries.push_back({ h, n_tokens, std::move(embd), ++tick });
    }
};

struct PrefixCache {
    struct Slot {
        EngineStateSnapshot snap;
        uint64_t            last_used = 0;
    };
    size_t max_bytes = 16ull * 1024 * 1024 * 1024;
    size_t max_slots = 32;

    std::vector<Slot> slots;
    uint64_t          req_seq = 0;

    static bool imgs_equal(const std::vector<ImageMark> & a, const std::vector<ImageMark> & b) {
        if (a.size() != b.size()) return false;
        for (size_t i = 0; i < a.size(); ++i) {
            if (a[i].token_offset != b[i].token_offset || a[i].n_tokens != b[i].n_tokens || a[i].hash != b[i].hash) return false;
        }
        return true;
    }

    static bool is_strict_prefix(const std::vector<int32_t> &   a_toks,
                                 const std::vector<ImageMark> & a_imgs,
                                 const std::vector<int32_t> &   b_toks,
                                 const std::vector<ImageMark> & b_imgs) {
        if (a_toks.size() >= b_toks.size()) return false;
        if (std::memcmp(a_toks.data(), b_toks.data(), a_toks.size() * sizeof(int32_t)) != 0) return false;
        if (a_imgs.size() > b_imgs.size()) return false;
        for (size_t i = 0; i < a_imgs.size(); ++i) {
            if (a_imgs[i].token_offset != b_imgs[i].token_offset ||
                a_imgs[i].n_tokens != b_imgs[i].n_tokens ||
                a_imgs[i].hash != b_imgs[i].hash) {
                return false;
            }
        }
        if (b_imgs.size() > a_imgs.size()) {
            const int32_t next_off = b_imgs[a_imgs.size()].token_offset;
            if (static_cast<size_t>(next_off) < a_toks.size()) return false;
        }
        return true;
    }

    static size_t safe_lcp(const std::vector<int32_t> &   cached,
                           const std::vector<ImageMark> & cached_imgs,
                           const std::vector<int32_t> &   prompt,
                           const std::vector<ImageMark> & prompt_imgs) {
        return Engine::safe_prefix_lcp(cached, cached_imgs, prompt, prompt_imgs);
    }

    void save_checkpoint(Engine & engine, uint64_t seq, bool intermediate = false) {
        if (max_bytes == 0 || max_slots == 0) return;
        const auto & toks = engine.cached_tokens();
        const auto & imgs = engine.cached_images();
        if (toks.size() < 64) return;
        for (auto & s : slots) {
            if (s.snap.tokens.size() == toks.size() &&
                std::memcmp(s.snap.tokens.data(), toks.data(), toks.size() * sizeof(int32_t)) == 0 &&
                imgs_equal(s.snap.images, imgs)) {
                s.last_used = seq;
                return;
            }
        }
        const size_t est_bytes = engine.estimate_state_bytes(intermediate);
        if (est_bytes == 0 || est_bytes > max_bytes) return;

        auto total_bytes = [&]() {
            size_t sum = 0;
            for (const auto & s : slots) sum += s.snap.ram_bytes();
            return sum;
        };
        // Evict BEFORE allocating the new snapshot to avoid a 2x transient RAM spike.
        // Prefer evicting the oldest superseded ancestor checkpoint (strict prefix of another live
        // slot or the incoming checkpoint) before evicting active branch tips.
        while (!slots.empty() && (slots.size() >= max_slots || total_bytes() + est_bytes > max_bytes)) {
            int best_sup = -1;
            for (int i = 0; i < static_cast<int>(slots.size()); ++i) {
                bool superseded = is_strict_prefix(slots[i].snap.tokens, slots[i].snap.images, toks, imgs);
                for (int j = 0; !superseded && j < static_cast<int>(slots.size()); ++j) {
                    if (i == j) continue;
                    if (is_strict_prefix(slots[i].snap.tokens, slots[i].snap.images,
                                         slots[j].snap.tokens, slots[j].snap.images)) {
                        superseded = true;
                    }
                }
                if (superseded && (best_sup < 0 || slots[i].last_used < slots[best_sup].last_used)) {
                    best_sup = i;
                }
            }
            if (best_sup >= 0) {
                slots.erase(slots.begin() + best_sup);
            } else {
                auto victim = std::min_element(slots.begin(), slots.end(),
                                               [](const Slot & a, const Slot & b) { return a.last_used < b.last_used; });
                slots.erase(victim);
            }
        }

        Slot cs;
        cs.last_used = seq;
        if (!engine.save_state(cs.snap, intermediate)) return;
        slots.push_back(std::move(cs));
    }
};

Json make_timings_json(const GenTimings & t) {
    Json tj = Json::object();
    tj.set("prompt_n", t.prompt_tokens - t.cached_tokens);
    tj.set("cache_n", t.cached_tokens);
    tj.set("prompt_ms", t.prefill_ms);
    tj.set("prompt_per_second", t.prefill_ms > 0 ? (t.prompt_tokens - t.cached_tokens) * 1000.0 / t.prefill_ms : 0.0);
    tj.set("predicted_n", t.output_tokens);
    tj.set("predicted_ms", t.decode_ms);
    tj.set("predicted_per_second", t.decode_ms > 0 ? t.output_tokens * 1000.0 / t.decode_ms : 0.0);
    tj.set("draft_n", t.drafted_tokens);
    tj.set("draft_n_accepted", t.accepted_tokens);
    tj.set("verify_steps", t.verify_steps);
    return tj;
}

// Schema lookup helper: returns true if parameter `param` of `tool_name` may be a string
// (so we keep raw text rather than coercing e.g. "123" to an integer).
bool param_allows_string(const std::vector<ToolDef> & tools,
                         const std::string & tool_name,
                         const std::string & param_name,
                         bool & out_found) {
    out_found = false;
    for (const auto & t : tools) {
        if (t.name != tool_name) continue;
        Json pj;
        if (!Json::parse(t.parameters_json, pj) || !pj.is_object()) return true;
        const Json * props = pj.find("properties");
        if (!props || !props->is_object()) return true;
        const Json * ps = props->find(param_name);
        if (!ps || !ps->is_object()) return true;
        out_found = true;
        const Json * ty = ps->find("type");
        if (!ty) {
            if (const Json * any_of = ps->find("anyOf"); any_of && any_of->is_array()) {
                for (const auto & s : any_of->as_array()) {
                    if (const Json * st = s.find("type"); st && st->is_string() && st->as_string() == "string") return true;
                }
                return false;
            }
            return true;
        }
        if (ty->is_string()) return ty->as_string() == "string";
        if (ty->is_array()) {
            for (const auto & x : ty->as_array()) {
                if (x.is_string() && x.as_string() == "string") return true;
            }
            return false;
        }
        return true;
    }
    return true;
}

bool parse_atem_block(const std::string & text,
                      const std::string & header_recipient,
                      const std::vector<ToolDef> & tools,
                      std::vector<ToolCall> & out_calls,
                      size_t & next_call_id,
                      const std::string & call_id_prefix = "call_") {
    const std::string inv_open  = "<atem:invoke name=\"";
    const std::string inv_close = "</atem:invoke>";
    const std::string par_open  = "<atem:parameter name=\"";
    const std::string par_close = "</atem:parameter>";

    bool parsed_any = false;
    size_t pos = 0;
    while (true) {
        size_t i0 = text.find(inv_open, pos);
        if (i0 == std::string::npos) break;
        size_t n0 = i0 + inv_open.size();
        size_t n1 = text.find('"', n0);
        if (n1 == std::string::npos) break;
        std::string fn_name = text.substr(n0, n1 - n0);
        if (fn_name.empty()) fn_name = header_recipient;

        size_t tag_end = text.find('>', n1);
        if (tag_end == std::string::npos) break;
        size_t body_beg = tag_end + 1;
        size_t body_end = text.find(inv_close, body_beg);
        if (body_end == std::string::npos) body_end = text.size();

        Json args = Json::object();
        size_t p = body_beg;
        while (p < body_end) {
            size_t p0 = text.find(par_open, p);
            if (p0 == std::string::npos || p0 >= body_end) break;
            size_t pn0 = p0 + par_open.size();
            size_t pn1 = text.find('"', pn0);
            if (pn1 == std::string::npos || pn1 >= body_end) break;
            std::string pname = text.substr(pn0, pn1 - pn0);
            size_t pgt = text.find('>', pn1);
            if (pgt == std::string::npos || pgt >= body_end) break;
            size_t pv0 = pgt + 1;
            size_t pv1 = text.find(par_close, pv0);
            if (pv1 == std::string::npos || pv1 > body_end) pv1 = body_end;
            std::string pval = text.substr(pv0, pv1 - pv0);

            bool found_schema = false;
            bool allow_str = param_allows_string(tools, fn_name, pname, found_schema);
            Json parsed_val;
            if (!allow_str && found_schema && Json::parse(pval, parsed_val)) {
                args.set(pname, std::move(parsed_val));
            } else {
                args.set(pname, Json(pval));
            }
            p = (pv1 + par_close.size() <= body_end) ? (pv1 + par_close.size()) : body_end;
        }

        ToolCall tc;
        tc.id = call_id_prefix + std::to_string(next_call_id++);
        tc.name = std::move(fn_name);
        tc.arguments_json = args.dump();
        out_calls.push_back(std::move(tc));
        parsed_any = true;
        pos = (body_end + inv_close.size() <= text.size()) ? (body_end + inv_close.size()) : text.size();
    }
    return parsed_any;
}

std::string extract_recipient(const std::string & hdr) {
    size_t t = hdr.find("to=");
    if (t == std::string::npos) return "user";
    std::string r = hdr.substr(t + 3);
    while (!r.empty() && (r.back() == ' ' || r.back() == '\t' || r.back() == '\r' || r.back() == '\n')) r.pop_back();
    while (!r.empty() && (r.front() == ' ' || r.front() == '\t')) r.erase(r.begin());
    return r.empty() ? "user" : r;
}

// Extract the longest prefix of `buf` that ends on a complete UTF-8 codepoint boundary,
// leaving only a valid incomplete trailing UTF-8 sequence (1..3 bytes) in `buf`.
// Any genuinely invalid byte sequence is emitted immediately so streaming never stalls.
std::string extract_complete_utf8(std::string & buf) {
    size_t i = 0;
    const size_t n = buf.size();
    while (i < n) {
        const unsigned char b0 = static_cast<unsigned char>(buf[i]);
        if (b0 < 0x80) {
            ++i;
            continue;
        }
        size_t need = 0;
        if (b0 >= 0xC2 && b0 <= 0xDF) need = 2;
        else if (b0 >= 0xE0 && b0 <= 0xEF) need = 3;
        else if (b0 >= 0xF0 && b0 <= 0xF4) need = 4;
        else {
            // Invalid lead/continuation byte: emit as-is rather than stalling
            ++i;
            continue;
        }
        const size_t avail = std::min(need, n - i);
        bool cont_ok = true;
        for (size_t k = 1; k < avail; ++k) {
            if ((static_cast<unsigned char>(buf[i + k]) & 0xC0) != 0x80) {
                cont_ok = false;
                break;
            }
        }
        if (!cont_ok) {
            ++i;
            continue;
        }
        if (avail < need) {
            // Valid incomplete UTF-8 sequence at end of buffer: wait for next token
            break;
        }
        i += need;
    }
    if (i == 0) return {};
    std::string ready = buf.substr(0, i);
    buf.erase(0, i);
    return ready;
}

// Streaming state-machine parser for Muse Glimmer 1.5 assistant output:
//   " to=self<|message|>{reasoning}<|eom|><|start|>assistant to=<tool><|message|><atem:function_calls>...</atem:function_calls><|eom|>"
//   " to=user<|message|>{content}<|eot|>"
struct MuseGlimmerStreamParser {
    enum class State { Header, Body };
    enum class Mode  { Reasoning, Content, Tool };

    const std::vector<ToolDef> & tools;
    std::function<void(const std::string &)> on_reasoning;
    std::function<void(const std::string &)> on_content;

    State state = State::Header;
    Mode  mode  = Mode::Content;
    std::string recipient;
    std::string buf;
    std::string hold;
    std::string tool_buf;
    std::string pending_reasoning_utf8;
    std::string pending_content_utf8;

    std::string reasoning;
    std::string content;
    std::vector<ToolCall> tool_calls;
    size_t next_call_id = 0;
    std::string call_id_prefix = "call_";

    explicit MuseGlimmerStreamParser(const std::vector<ToolDef> & t,
                                      std::function<void(const std::string &)> on_r = nullptr,
                                      std::function<void(const std::string &)> on_c = nullptr,
                                      std::string id_prefix = "call_")
        : tools(t), on_reasoning(std::move(on_r)), on_content(std::move(on_c)),
          call_id_prefix(std::move(id_prefix)) {}

    void emit_reasoning(const std::string & s) {
        if (s.empty()) return;
        reasoning += s;
        if (on_reasoning) {
            pending_reasoning_utf8 += s;
            std::string ready = extract_complete_utf8(pending_reasoning_utf8);
            if (!ready.empty()) on_reasoning(ready);
        }
    }

    void emit_content(const std::string & s) {
        if (s.empty()) return;
        content += s;
        if (on_content) {
            pending_content_utf8 += s;
            std::string ready = extract_complete_utf8(pending_content_utf8);
            if (!ready.empty()) on_content(ready);
        }
    }

    void flush_utf8() {
        if (!pending_reasoning_utf8.empty()) {
            if (on_reasoning) on_reasoning(pending_reasoning_utf8);
            pending_reasoning_utf8.clear();
        }
        if (!pending_content_utf8.empty()) {
            if (on_content) on_content(pending_content_utf8);
            pending_content_utf8.clear();
        }
    }

    void flush_hold_as_content() {
        if (!hold.empty()) {
            emit_content(hold);
            hold.clear();
        }
    }

    void feed_content_safe(const std::string & s) {
        // Hold back only if text might be starting an accidental "<atem:function_calls>" block.
        static const std::string kTag = "<atem:function_calls>";
        hold += s;
        while (!hold.empty()) {
            if (hold.size() >= kTag.size()) {
                size_t p = hold.find(kTag);
                if (p != std::string::npos) {
                    if (p > 0) emit_content(hold.substr(0, p));
                    tool_buf = hold.substr(p);
                    hold.clear();
                    mode = Mode::Tool;
                    return;
                }
            }
            size_t lt = hold.find('<');
            if (lt == std::string::npos) {
                emit_content(hold);
                hold.clear();
                return;
            }
            if (lt > 0) {
                emit_content(hold.substr(0, lt));
                hold.erase(0, lt);
            }
            if (hold.size() < kTag.size()) {
                if (kTag.compare(0, hold.size(), hold) == 0) return; // keep waiting
                emit_content(hold.substr(0, 1));
                hold.erase(0, 1);
            } else {
                emit_content(hold.substr(0, 1));
                hold.erase(0, 1);
            }
        }
    }

    void end_message() {
        if (state == State::Body) {
            if (mode == Mode::Tool) {
                if (!parse_atem_block(tool_buf, recipient, tools, tool_calls, next_call_id, call_id_prefix)) {
                    // Fallback: if non-tool text leaked, preserve as content
                    if (!tool_buf.empty() && recipient != "self") emit_content(tool_buf);
                }
                tool_buf.clear();
            } else if (mode == Mode::Content) {
                flush_hold_as_content();
            }
        }
        flush_utf8();
        buf.clear();
        hold.clear();
        recipient.clear();
        state = State::Header;
        mode  = Mode::Content;
    }

    void feed(const std::string & piece) {
        if (piece == "<|eom|>" || piece == "<|eot|>" || piece == "<|end_of_text|>") {
            end_message();
            return;
        }
        if (piece == "<|start|>") {
            if (state == State::Body) end_message();
            buf.clear();
            state = State::Header;
            return;
        }
        if (piece == "<|message|>") {
            recipient = extract_recipient(buf);
            buf.clear();
            state = State::Body;
            if (recipient == "self") mode = Mode::Reasoning;
            else if (recipient == "user" || recipient == "commentary") mode = Mode::Content;
            else mode = Mode::Tool;
            tool_buf.clear();
            hold.clear();
            return;
        }
        if (state == State::Header) {
            buf += piece;
            return;
        }
        if (mode == Mode::Reasoning) emit_reasoning(piece);
        else if (mode == Mode::Content) feed_content_safe(piece);
        else tool_buf += piece;
    }

    void finish() {
        end_message();
    }
};

Json tool_calls_to_json(const std::vector<ToolCall> & tcs, bool with_index) {
    Json arr = Json::array();
    for (size_t i = 0; i < tcs.size(); ++i) {
        Json fn = Json::object();
        fn.set("name", tcs[i].name);
        fn.set("arguments", tcs[i].arguments_json);
        Json item = Json::object();
        if (with_index) item.set("index", static_cast<int>(i));
        item.set("id", tcs[i].id);
        item.set("type", "function");
        item.set("function", std::move(fn));
        arr.push_back(std::move(item));
    }
    return arr;
}

void handle_chat_impl(int fd, Engine & engine, const Tokenizer & tok, const ServerConfig & scfg,
                      PrefixCache & pcache, ImageEmbdCache & icache, const Json & req, bool & headers_sent) {
    static constexpr size_t  kMaxImagesPerReq      = 16;
    static constexpr int32_t kMaxImageTokensPerReq = 8192;
    int32_t total_image_tokens = 0;

    std::vector<ToolDef> tools;
    bool suppress_tools = false;
    if (const Json * tc = req.find("tool_choice"); tc && tc->is_string() && tc->as_string() == "none") {
        suppress_tools = true;
    }
    if (!suppress_tools) {
        if (const Json * tarr = req.find("tools"); tarr && tarr->is_array()) {
            for (const auto & item : tarr->as_array()) {
                if (!item.is_object()) continue;
                const Json * fn = item.find("function");
                const Json & fobj = (fn && fn->is_object()) ? *fn : item;
                ToolDef td;
                if (const Json * n = fobj.find("name"); n && n->is_string()) td.name = n->as_string();
                if (td.name.empty()) continue;
                if (const Json * d = fobj.find("description"); d && d->is_string()) td.description = d->as_string();
                if (const Json * p = fobj.find("parameters"); p && p->is_object()) td.parameters_json = p->dump();
                tools.push_back(std::move(td));
            }
        }
    }

    std::vector<ChatMessage> msgs;
    std::vector<PromptImageSpan> img_spans;
    if (const Json * arr = req.find("messages"); arr && arr->is_array()) {
        for (const auto & item : arr->as_array()) {
            if (!item.is_object()) continue;
            ChatMessage m;
            if (const Json * r = item.find("role"); r && r->is_string()) m.role = r->as_string();
            if (m.role != "system" && m.role != "developer" && m.role != "user" &&
                m.role != "assistant" && m.role != "tool") {
                send_json_error(fd, 400, "Bad Request", "unsupported message role: " + m.role);
                return;
            }
            if (const Json * rc = item.find("reasoning_content"); rc && rc->is_string()) m.reasoning_content = rc->as_string();
            else if (const Json * rs = item.find("reasoning"); rs && rs->is_string()) m.reasoning_content = rs->as_string();
            if (const Json * nm = item.find("name"); nm && nm->is_string()) m.tool_name = nm->as_string();
            if (const Json * tcid = item.find("tool_call_id"); tcid && tcid->is_string()) m.tool_call_id = tcid->as_string();
            if (const Json * tcs = item.find("tool_calls"); tcs && tcs->is_array()) {
                for (const auto & tci : tcs->as_array()) {
                    if (!tci.is_object()) continue;
                    ToolCall tc;
                    if (const Json * id = tci.find("id"); id && id->is_string()) tc.id = id->as_string();
                    if (const Json * fn = tci.find("function"); fn && fn->is_object()) {
                        if (const Json * n = fn->find("name"); n && n->is_string()) tc.name = n->as_string();
                        if (const Json * a = fn->find("arguments")) {
                            tc.arguments_json = a->is_string() ? a->as_string() : a->dump();
                        }
                    }
                    if (!tc.name.empty()) m.tool_calls.push_back(std::move(tc));
                }
            }
            if (const Json * c = item.find("content")) {
                if (c->is_string()) m.content = c->as_string();
                else if (c->is_array()) {
                    for (const auto & p : c->as_array()) {
                        if (!p.is_object()) continue;
                        std::string ptype;
                        if (const Json * ty = p.find("type"); ty && ty->is_string()) ptype = ty->as_string();
                        if (ptype == "image_url" || ptype == "image" || ptype == "input_image") {
                            if (!engine.has_vision()) {
                                send_http(fd, 500, "Internal Server Error", "application/json",
                                          "{\"error\":\"vision encoder not loaded; start server with VISION=1 (--vision)\"}");
                                return;
                            }
                            std::string url;
                            if (const Json * iu = p.find("image_url")) {
                                if (iu->is_string()) url = iu->as_string();
                                else if (iu->is_object()) {
                                    if (const Json * u = iu->find("url"); u && u->is_string()) url = u->as_string();
                                }
                            } else if (const Json * u = p.find("url"); u && u->is_string()) {
                                url = u->as_string();
                            }
                            size_t comma = url.find(";base64,");
                            if (url.rfind("data:", 0) != 0 || comma == std::string::npos) {
                                send_http(fd, 400, "Bad Request", "application/json",
                                          "{\"error\":\"only data:image/...;base64,... URLs are supported\"}");
                                return;
                            }
                            if (img_spans.size() >= kMaxImagesPerReq) {
                                send_json_error(fd, 400, "Bad Request", "too many images in request (max 16)");
                                return;
                            }
                            std::vector<uint8_t> img_bytes;
                            if (!base64_decode(url.substr(comma + 8), img_bytes)) {
                                send_http(fd, 400, "Bad Request", "application/json", "{\"error\":\"invalid base64 image\"}");
                                return;
                            }
                            const ImageHash ihash = hash_image_bytes(img_bytes, engine.vision()->max_image_tokens());
                            PromptImageSpan span;
                            span.hash = ihash;
                            if (!icache.find(ihash, span.embd, span.n_tokens)) {
                                std::vector<uint8_t> rgb;
                                int iw = 0, ih = 0;
                                std::string err;
                                if (!VisionEncoder::decode_image_bytes(img_bytes, rgb, iw, ih, err)) {
                                    send_json_error(fd, 400, "Bad Request", err);
                                    return;
                                }
                                auto embd_vec = std::make_shared<std::vector<float>>();
                                if (!engine.vision()->encode_image_rgb(rgb.data(), iw, ih, *embd_vec, span.n_tokens, err)) {
                                    send_json_error(fd, 500, "Internal Server Error", err);
                                    return;
                                }
                                span.embd = embd_vec;
                                icache.put(ihash, span.n_tokens, span.embd);
                            }
                            total_image_tokens += span.n_tokens;
                            if (total_image_tokens > kMaxImageTokensPerReq) {
                                send_json_error(fd, 400, "Bad Request", "total image tokens exceed limit (max 8192)");
                                return;
                            }
                            img_spans.push_back(std::move(span));
                            m.parts.push_back({ true, "" });
                        } else if (const Json * t = p.find("text"); t && t->is_string()) {
                            m.parts.push_back({ false, t->as_string() });
                        }
                    }
                }
            }
            if (!m.role.empty()) msgs.push_back(std::move(m));
        }
    }

    std::string effort = scfg.default_reasoning_effort;
    if (const Json * e = req.find("reasoning_effort"); e && e->is_string()) effort = e->as_string();
    if (const Json * kw = req.find("chat_template_kwargs"); kw && kw->is_object()) {
        if (const Json * e = kw->find("reasoning_effort"); e && e->is_string()) effort = e->as_string();
        if (const Json * et = kw->find("enable_thinking"); et && et->is_bool() && !et->as_bool()) effort.clear();
    }
    if (effort == "none" || effort == "off") effort.clear();

    std::string rf_schema_json;
    if (const Json * rf = req.find("response_format"); rf && rf->is_object()) {
        const Json * rtype = rf->find("type");
        if (rtype && rtype->is_string() && rtype->as_string() == "json_schema") {
            if (const Json * js = rf->find("json_schema"); js && js->is_object()) {
                if (const Json * inner = js->find("schema"); inner && inner->is_object()) {
                    rf_schema_json = inner->dump_spaced();
                }
            }
        }
    }

    std::string prompt = tok.format_chat(msgs, effort, true, tools, rf_schema_json);
    auto raw_prompt_ids = tok.encode(prompt, true);
    std::vector<int32_t> prompt_ids;
    if (img_spans.empty()) {
        prompt_ids = std::move(raw_prompt_ids);
    } else {
        size_t extra = 0;
        for (const auto & s : img_spans) extra += s.n_tokens;
        prompt_ids.reserve(raw_prompt_ids.size() + extra);
        size_t img_idx = 0;
        for (int32_t id : raw_prompt_ids) {
            if (id == VisionConfig::kPatchTokenId && img_idx < img_spans.size()) {
                img_spans[img_idx].token_offset = static_cast<int32_t>(prompt_ids.size());
                prompt_ids.insert(prompt_ids.end(), img_spans[img_idx].n_tokens, VisionConfig::kPatchTokenId);
                ++img_idx;
            } else {
                prompt_ids.push_back(id);
            }
        }
        if (img_idx != img_spans.size()) {
            send_http(fd, 500, "Internal Server Error", "application/json",
                      "{\"error\":\"image placeholder token mismatch\"}");
            return;
        }
    }
    const auto * img_ptr = img_spans.empty() ? nullptr : &img_spans;

    if (static_cast<int32_t>(prompt_ids.size()) >= engine.max_ctx()) {
        send_json_error(fd, 400, "Bad Request",
                        "prompt length (" + std::to_string(prompt_ids.size()) +
                        ") exceeds context limit (" + std::to_string(engine.max_ctx()) + ")");
        return;
    }

    if (const Json * v = req.find("n"); v && v->is_number() && v->as_int() != 1) {
        send_json_error(fd, 400, "Bad Request", "only n=1 is supported");
        return;
    }

    SamplingParams sp;
    sp.temperature = scfg.default_temperature;
    sp.top_p       = scfg.default_top_p;
    sp.top_k       = scfg.default_top_k;
    sp.min_p       = scfg.default_min_p;
    if (const Json * v = req.find("temperature"); v && v->is_number()) sp.temperature = static_cast<float>(v->as_number());
    if (const Json * v = req.find("top_p"); v && v->is_number()) sp.top_p = static_cast<float>(v->as_number());
    if (const Json * v = req.find("top_k"); v && v->is_number()) sp.top_k = static_cast<int32_t>(v->as_int());
    if (const Json * v = req.find("min_p"); v && v->is_number()) sp.min_p = static_cast<float>(v->as_number());
    if (const Json * eb = req.find("extra_body"); eb && eb->is_object()) {
        if (const Json * v = eb->find("min_p"); v && v->is_number()) sp.min_p = static_cast<float>(v->as_number());
    }
    if (const Json * v = req.find("seed"); v && v->is_number()) sp.seed = static_cast<uint64_t>(v->as_int());

    if (!std::isfinite(sp.temperature) || sp.temperature < 0.0f || sp.temperature > 4.0f) {
        send_json_error(fd, 400, "Bad Request", "temperature must be in [0, 4]");
        return;
    }
    if (!std::isfinite(sp.top_p) || sp.top_p <= 0.0f || sp.top_p > 1.0f) {
        send_json_error(fd, 400, "Bad Request", "top_p must be in (0, 1]");
        return;
    }
    if (sp.top_k < 0 || sp.top_k > kTopKCandidates) {
        send_json_error(fd, 400, "Bad Request", "top_k must be in [0, 1024]");
        return;
    }
    if (!std::isfinite(sp.min_p) || sp.min_p < 0.0f || sp.min_p > 1.0f) {
        send_json_error(fd, 400, "Bad Request", "min_p must be in [0, 1]");
        return;
    }

    int32_t max_tokens = scfg.default_max_tokens;
    if (const Json * v = req.find("max_tokens"); v && v->is_number()) max_tokens = static_cast<int32_t>(v->as_int());
    else if (const Json * v2 = req.find("max_completion_tokens"); v2 && v2->is_number()) max_tokens = static_cast<int32_t>(v2->as_int());
    if (max_tokens < 1) {
        send_json_error(fd, 400, "Bad Request", "max_tokens must be >= 1");
        return;
    }
    const int32_t max_allowed = std::max<int32_t>(1, engine.max_ctx() - static_cast<int32_t>(prompt_ids.size()));
    if (max_tokens > max_allowed) max_tokens = max_allowed;

    bool stream = false;
    if (const Json * v = req.find("stream"); v && v->is_bool()) stream = v->as_bool();
    bool include_usage = false;
    if (const Json * so = req.find("stream_options"); so && so->is_object()) {
        if (const Json * iu = so->find("include_usage"); iu && iu->is_bool()) include_usage = iu->as_bool();
    }

    const uint64_t cur_req_id = ++pcache.req_seq;
    const std::string comp_id = "chatcmpl-mg-" + std::to_string(cur_req_id);
    const int64_t created_ts  = static_cast<int64_t>(std::time(nullptr));
    const std::string call_id_prefix = "call_" + std::to_string(created_ts) + "_" + std::to_string(cur_req_id) + "_";

    bool client_alive = true;
    if (stream) {
        headers_sent = true;
        const char * hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream\r\n"
            "Cache-Control: no-cache\r\n"
            "X-Accel-Buffering: no\r\n"
            "Connection: close\r\n"
            "Access-Control-Allow-Origin: *\r\n\r\n"
            ": keepalive\n\n";
        client_alive = send_all(fd, hdr, std::strlen(hdr));
        if (!client_alive) {
            std::printf("[req #%llu] client disconnected before generation (prompt=%zu)\n",
                        static_cast<unsigned long long>(cur_req_id), prompt_ids.size());
            std::fflush(stdout);
            return;
        }
    }

    auto snippet_around = [&](const std::vector<int32_t> & ids, size_t pos) -> std::string {
        const size_t beg = (pos > 8) ? (pos - 8) : 0;
        const size_t end = std::min(ids.size(), pos + 16);
        std::string raw;
        for (size_t i = beg; i < end; ++i) raw += tok.decode_token(ids[i]);
        std::string out;
        out.reserve(raw.size());
        for (char c : raw) {
            if (c == '\n') out += "\\n";
            else if (c == '\r') out += "\\r";
            else if (c == '\t') out += "\\t";
            else out.push_back(c);
        }
        return out;
    };

    std::vector<ImageMark> prompt_marks;
    prompt_marks.reserve(img_spans.size());
    for (const auto & sp_img : img_spans) {
        prompt_marks.push_back({ sp_img.token_offset, sp_img.n_tokens, sp_img.hash });
    }

    double restore_ms = 0.0;
    {
        const size_t best_live = PrefixCache::safe_lcp(engine.cached_tokens(), engine.cached_images(), prompt_ids, prompt_marks);
        int    best_slot = -1;
        size_t best_slot_lcp = 0;
        for (int si = 0; si < static_cast<int>(pcache.slots.size()); ++si) {
            const size_t lcp = PrefixCache::safe_lcp(pcache.slots[si].snap.tokens, pcache.slots[si].snap.images, prompt_ids, prompt_marks);
            if (lcp > best_slot_lcp) {
                best_slot_lcp = lcp;
                best_slot     = si;
            }
        }
        if (std::getenv("MUSE_PROFILE_CACHE")) {
            size_t raw = 0;
            auto measure = [&](const auto & tokens) {
                auto m = std::mismatch(tokens.begin(), tokens.end(), prompt_ids.begin(), prompt_ids.end());
                raw = std::max(raw, static_cast<size_t>(m.first - tokens.begin()));
            };
            measure(engine.cached_tokens());
            for (const auto & slot : pcache.slots) measure(slot.snap.tokens);
            std::fprintf(stderr, "[cache] prompt=%zu raw=%zu safe=%zu slots=%zu\n",
                         prompt_ids.size(), raw, std::max(best_live, best_slot_lcp), pcache.slots.size());
        }
        if (best_slot >= 0 && best_slot_lcp > best_live) {
            auto tr0 = std::chrono::steady_clock::now();
            if (engine.restore_state(pcache.slots[best_slot].snap)) {
                restore_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count();
                pcache.slots[best_slot].last_used = cur_req_id;
            }
        } else if (best_live == 0 && (!engine.cached_tokens().empty() || !pcache.slots.empty())) {
            const bool log_miss = (std::getenv("LOG_CACHE_MISS") != nullptr &&
                                   std::strcmp(std::getenv("LOG_CACHE_MISS"), "1") == 0);
            if (log_miss) {
                size_t best_raw_lcp = 0;
                const std::vector<int32_t> * best_cached = nullptr;
                auto check_raw = [&](const std::vector<int32_t> & c) {
                    const size_t n = std::min(c.size(), prompt_ids.size());
                    size_t k = 0;
                    while (k < n && c[k] == prompt_ids[k]) ++k;
                    if (!best_cached || k > best_raw_lcp) {
                        best_raw_lcp = k;
                        best_cached  = &c;
                    }
                };
                if (!engine.cached_tokens().empty()) check_raw(engine.cached_tokens());
                for (const auto & sl : pcache.slots) {
                    if (!sl.snap.tokens.empty()) check_raw(sl.snap.tokens);
                }
                if (best_cached) {
                    std::printf("[req #%llu] cache miss: prompt=%zu best_raw_lcp=%zu/%zu (slots=%zu)\n"
                                "  cached: \"%s\"\n"
                                "  prompt: \"%s\"\n",
                                static_cast<unsigned long long>(cur_req_id),
                                prompt_ids.size(), best_raw_lcp, best_cached->size(), pcache.slots.size(),
                                snippet_around(*best_cached, best_raw_lcp).c_str(),
                                snippet_around(prompt_ids, best_raw_lcp).c_str());
                    std::fflush(stdout);
                }
            }
        }
    }

    auto on_prefill_done = [&]() {
        pcache.save_checkpoint(engine, cur_req_id);
    };
    auto on_checkpoint = [&]() {
        pcache.save_checkpoint(engine, cur_req_id, true);
    };

    auto log_req = [&](const GenTimings & t, const char * finish_reason, bool aborted) {
        const double tg_tps = t.decode_ms > 0.0 ? t.output_tokens * 1000.0 / t.decode_ms : 0.0;
        std::printf("[req #%llu] prompt=%d (reused=%d, restore=%.1f ms, pp=%.1f ms) | gen=%d (%.1f ms, %.2f tok/s) | draft=%d/%d | finish=%s%s\n",
                    static_cast<unsigned long long>(cur_req_id),
                    t.prompt_tokens, t.cached_tokens, restore_ms, t.prefill_ms,
                    t.output_tokens, t.decode_ms, tg_tps,
                    t.accepted_tokens, t.drafted_tokens,
                    finish_reason, aborted ? " [aborted]" : "");
        std::fflush(stdout);
    };

    std::vector<int32_t> stops = { tok.eos_id(), tok.end_of_text_id() };
    GenTimings timings;

    auto last_ka = std::chrono::steady_clock::now();
    auto should_abort = [&]() -> bool {
        if (!client_alive) return true;
        if (is_client_disconnected(fd)) {
            client_alive = false;
            return true;
        }
        if (stream) {
            auto now = std::chrono::steady_clock::now();
            if (std::chrono::duration<double>(now - last_ka).count() >= 5.0) {
                last_ka = now;
                if (!send_all(fd, ": keepalive\n\n", 13)) {
                    client_alive = false;
                    return true;
                }
            }
        }
        return false;
    };

    auto save_partial_prefill_if_safe = [&]() {
        const size_t cur_len = engine.cached_tokens().size();
        if (cur_len < 64) return;
        for (const auto & pm : prompt_marks) {
            const size_t beg = static_cast<size_t>(pm.token_offset);
            const size_t end = beg + static_cast<size_t>(pm.n_tokens);
            if (cur_len > beg && cur_len < end) return;
        }
        pcache.save_checkpoint(engine, cur_req_id);
    };

    auto resolve_finish_reason = [](const std::vector<ToolCall> & tcs, const GenTimings & t, int32_t max_tok) -> const char * {
        if (!tcs.empty()) return "tool_calls";
        if (t.stop_reason == StopReason::Length || t.stop_reason == StopReason::ContextFull || t.output_tokens >= max_tok) {
            return "length";
        }
        return "stop";
    };

    if (stream) {
        auto emit_delta = [&](Json delta) -> bool {
            if (!client_alive) return false;
            Json choice = Json::object();
            choice.set("index", 0);
            choice.set("delta", std::move(delta));
            choice.set("finish_reason", nullptr);
            Json choices = Json::array();
            choices.push_back(std::move(choice));
            Json chunk = Json::object();
            chunk.set("id", comp_id);
            chunk.set("object", "chat.completion.chunk");
            chunk.set("created", created_ts);
            chunk.set("model", scfg.model_name);
            chunk.set("choices", std::move(choices));
            if (!send_sse_chunk(fd, chunk.dump())) {
                client_alive = false;
                return false;
            }
            last_ka = std::chrono::steady_clock::now();
            return true;
        };

        MuseGlimmerStreamParser parser(
            tools,
            [&](const std::string & dr) {
                Json delta = Json::object();
                delta.set("reasoning", dr);
                delta.set("reasoning_content", dr);
                emit_delta(std::move(delta));
            },
            [&](const std::string & dc) {
                Json delta = Json::object();
                delta.set("content", dc);
                emit_delta(std::move(delta));
            },
            call_id_prefix);

        if (client_alive) {
            engine.generate(prompt_ids, max_tokens, sp, stops, [&](int32_t id) {
                parser.feed(tok.decode_token(id));
                if (!client_alive) return false;
                return !should_abort();
            }, timings, img_ptr, on_prefill_done, should_abort, on_checkpoint);
        }
        parser.finish();

        if (client_alive) {
            pcache.save_checkpoint(engine, cur_req_id);
        } else if (timings.stop_reason == StopReason::Aborted) {
            save_partial_prefill_if_safe();
        }

        if (client_alive && !parser.tool_calls.empty()) {
            Json delta = Json::object();
            delta.set("tool_calls", tool_calls_to_json(parser.tool_calls, true));
            emit_delta(std::move(delta));
        }

        const char * finish_reason = resolve_finish_reason(parser.tool_calls, timings, max_tokens);
        log_req(timings, finish_reason, !client_alive);
        if (!client_alive) return;

        Json fin = Json::object();
        fin.set("id", comp_id);
        fin.set("object", "chat.completion.chunk");
        fin.set("created", created_ts);
        fin.set("model", scfg.model_name);
        Json choice = Json::object();
        choice.set("index", 0);
        choice.set("delta", Json::object());
        choice.set("finish_reason", finish_reason);
        Json choices = Json::array();
        choices.push_back(std::move(choice));
        fin.set("choices", std::move(choices));
        fin.set("timings", make_timings_json(timings));
        bool ok = send_sse_chunk(fd, fin.dump());
        if (ok && include_usage) {
            Json usage = Json::object();
            usage.set("prompt_tokens", timings.prompt_tokens);
            usage.set("completion_tokens", timings.output_tokens);
            usage.set("total_tokens", timings.prompt_tokens + timings.output_tokens);
            Json uchunk = Json::object();
            uchunk.set("id", comp_id);
            uchunk.set("object", "chat.completion.chunk");
            uchunk.set("created", created_ts);
            uchunk.set("model", scfg.model_name);
            uchunk.set("choices", Json::array());
            uchunk.set("usage", std::move(usage));
            ok = send_sse_chunk(fd, uchunk.dump());
        }
        if (ok) {
            send_all(fd, "data: [DONE]\n\n", 14);
        }
        return;
    }

    int32_t nonstream_tok_cnt = 0;
    auto out_ids = engine.generate(prompt_ids, max_tokens, sp, stops, [&](int32_t) {
        if ((++nonstream_tok_cnt & 7) == 0 && is_client_disconnected(fd)) {
            client_alive = false;
            return false;
        }
        return true;
    }, timings, img_ptr, on_prefill_done, should_abort, on_checkpoint);
    if (!client_alive) {
        if (timings.stop_reason == StopReason::Aborted) {
            save_partial_prefill_if_safe();
        }
        log_req(timings, "stop", true);
        return;
    }
    pcache.save_checkpoint(engine, cur_req_id);
    MuseGlimmerStreamParser parser(tools, nullptr, nullptr, call_id_prefix);
    for (int32_t id : out_ids) parser.feed(tok.decode_token(id));
    parser.finish();

    Json msg = Json::object();
    msg.set("role", "assistant");
    if (!parser.reasoning.empty()) {
        msg.set("reasoning", parser.reasoning);
        msg.set("reasoning_content", parser.reasoning);
    }
    if (parser.content.empty() && !parser.tool_calls.empty()) msg.set("content", Json(nullptr));
    else msg.set("content", parser.content);
    if (!parser.tool_calls.empty()) msg.set("tool_calls", tool_calls_to_json(parser.tool_calls, false));

    const char * finish_reason = resolve_finish_reason(parser.tool_calls, timings, max_tokens);
    log_req(timings, finish_reason, false);
    Json choice = Json::object();
    choice.set("index", 0);
    choice.set("message", std::move(msg));
    choice.set("finish_reason", finish_reason);
    Json choices = Json::array();
    choices.push_back(std::move(choice));

    Json usage = Json::object();
    usage.set("prompt_tokens", timings.prompt_tokens);
    usage.set("completion_tokens", timings.output_tokens);
    usage.set("total_tokens", timings.prompt_tokens + timings.output_tokens);

    Json resp = Json::object();
    resp.set("id", comp_id);
    resp.set("object", "chat.completion");
    resp.set("created", created_ts);
    resp.set("model", scfg.model_name);
    resp.set("choices", std::move(choices));
    resp.set("usage", std::move(usage));
    resp.set("timings", make_timings_json(timings));
    headers_sent = true;
    send_http(fd, 200, "OK", "application/json", resp.dump());
}

void handle_chat(int fd, Engine & engine, const Tokenizer & tok, const ServerConfig & scfg,
                 PrefixCache & pcache, ImageEmbdCache & icache, const Json & req) {
    bool headers_sent = false;
    try {
        handle_chat_impl(fd, engine, tok, scfg, pcache, icache, req, headers_sent);
    } catch (const std::exception & ex) {
        std::fprintf(stderr, "[server] exception in handle_chat: %s\n", ex.what());
        std::fflush(stderr);
        engine.reset_cache();
        if (!headers_sent) {
            send_json_error(fd, 500, "Internal Server Error", std::string("internal error: ") + ex.what());
        }
    } catch (...) {
        std::fprintf(stderr, "[server] unknown exception in handle_chat\n");
        std::fflush(stderr);
        engine.reset_cache();
        if (!headers_sent) {
            send_json_error(fd, 500, "Internal Server Error", "internal server error");
        }
    }
}

bool parse_env_float(const char * name, float & out, float min_val, float max_val, bool min_inclusive) {
    const char * raw = std::getenv(name);
    if (!raw || raw[0] == '\0') return false;
    char * end = nullptr;
    errno = 0;
    float v = std::strtof(raw, &end);
    while (end && *end && std::isspace(static_cast<unsigned char>(*end))) ++end;
    const bool ok_min = min_inclusive ? (v >= min_val) : (v > min_val);
    if (errno != 0 || end == raw || (end && *end != '\0') || !std::isfinite(v) || !ok_min || v > max_val) {
        std::fprintf(stderr, "[server] warning: ignoring invalid %s='%s'\n", name, raw);
        return false;
    }
    out = v;
    return true;
}

bool parse_env_int32(const char * name, int32_t & out, int32_t min_val, int32_t max_val) {
    const char * raw = std::getenv(name);
    if (!raw || raw[0] == '\0') return false;
    char * end = nullptr;
    errno = 0;
    long v = std::strtol(raw, &end, 10);
    while (end && *end && std::isspace(static_cast<unsigned char>(*end))) ++end;
    if (errno != 0 || end == raw || (end && *end != '\0') || v < min_val || v > max_val) {
        std::fprintf(stderr, "[server] warning: ignoring invalid %s='%s'\n", name, raw);
        return false;
    }
    out = static_cast<int32_t>(v);
    return true;
}

std::string trim_ws(const char * s) {
    if (!s) return {};
    const char * b = s;
    while (*b && std::isspace(static_cast<unsigned char>(*b))) ++b;
    const char * e = b + std::strlen(b);
    while (e > b && std::isspace(static_cast<unsigned char>(*(e - 1)))) --e;
    return std::string(b, static_cast<size_t>(e - b));
}

} // namespace

void apply_server_config_env(ServerConfig & cfg) {
    parse_env_float("MUSEGLIMMER_DEFAULT_TEMP",       cfg.default_temperature, 0.0f, 4.0f, true);
    parse_env_float("MUSEGLIMMER_DEFAULT_TOP_P",      cfg.default_top_p,       0.0f, 1.0f, false);
    parse_env_int32("MUSEGLIMMER_DEFAULT_TOP_K",      cfg.default_top_k,       0, kTopKCandidates);
    parse_env_float("MUSEGLIMMER_DEFAULT_MIN_P",      cfg.default_min_p,       0.0f, 1.0f, true);
    parse_env_int32("MUSEGLIMMER_DEFAULT_MAX_TOKENS", cfg.default_max_tokens,  1, 10000000);
    if (const char * raw = std::getenv("MUSEGLIMMER_DEFAULT_REASONING_EFFORT")) {
        std::string v = trim_ws(raw);
        if (!v.empty() && v != "low" && v != "medium" && v != "high" && v != "xhigh" && v != "none" && v != "off") {
            std::fprintf(stderr, "[server] warning: unusual MUSEGLIMMER_DEFAULT_REASONING_EFFORT='%s' (expected low|medium|high|xhigh|off or empty)\n",
                         v.c_str());
        }
        cfg.default_reasoning_effort = v;
    }
}

bool run_http_server(Engine & engine, const Tokenizer & tok, const ServerConfig & scfg) {
    int sfd = socket(AF_INET, SOCK_STREAM, 0);
    if (sfd < 0) { std::perror("socket"); return false; }
    int opt = 1;
    setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr {};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(static_cast<uint16_t>(scfg.port));
    if (inet_pton(AF_INET, scfg.host.c_str(), &addr.sin_addr) <= 0) {
        std::fprintf(stderr, "Invalid host: %s\n", scfg.host.c_str());
        close(sfd);
        return false;
    }
    if (bind(sfd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) {
        std::perror("bind"); close(sfd); return false;
    }
    if (listen(sfd, 16) != 0) {
        std::perror("listen"); close(sfd); return false;
    }

    std::printf("museglimmer-hip HTTP server listening on http://%s:%d (model=%s, ctx=%d, cache_ram=%zu MiB, cache_slots=%zu, defaults: temp=%.3g top_p=%.3g top_k=%d min_p=%.4g max_tokens=%d effort=%s)\n",
                scfg.host.c_str(), scfg.port, scfg.model_name.c_str(), engine.max_ctx(),
                scfg.cache_ram_mb, scfg.cache_max_slots,
                scfg.default_temperature, scfg.default_top_p, scfg.default_top_k, scfg.default_min_p,
                scfg.default_max_tokens,
                scfg.default_reasoning_effort.empty() ? "(none)" : scfg.default_reasoning_effort.c_str());
    std::fflush(stdout);

    PrefixCache    pcache;
    pcache.max_bytes = scfg.cache_ram_mb * 1024ull * 1024ull;
    pcache.max_slots = scfg.cache_max_slots;
    ImageEmbdCache icache;

    while (true) {
        int cfd = accept(sfd, nullptr, nullptr);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            continue;
        }
        struct timeval rcv_tv {};
        rcv_tv.tv_sec = 30;
        rcv_tv.tv_usec = 0;
        setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &rcv_tv, sizeof(rcv_tv));
        struct timeval snd_tv {};
        snd_tv.tv_sec = 60;
        snd_tv.tv_usec = 0;
        setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &snd_tv, sizeof(snd_tv));
        int nodelay = 1;
        setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
        int ka = 1, ka_idle = 60, ka_intvl = 10, ka_cnt = 6;
        setsockopt(cfd, SOL_SOCKET, SO_KEEPALIVE, &ka, sizeof(ka));
        setsockopt(cfd, IPPROTO_TCP, TCP_KEEPIDLE, &ka_idle, sizeof(ka_idle));
        setsockopt(cfd, IPPROTO_TCP, TCP_KEEPINTVL, &ka_intvl, sizeof(ka_intvl));
        setsockopt(cfd, IPPROTO_TCP, TCP_KEEPCNT, &ka_cnt, sizeof(ka_cnt));

        std::string method, path, auth, body_prefix, body;
        size_t content_len = 0;
        if (!read_http_headers(cfd, method, path, auth, content_len, body_prefix)) { close(cfd); continue; }

        if (method == "OPTIONS") {
            const char * cors =
                "HTTP/1.1 204 No Content\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
                "Connection: close\r\n\r\n";
            send_all(cfd, cors, std::strlen(cors));
            close(cfd);
            continue;
        }
        // /health and built-in Web UI (/, /index.html, /favicon.ico) are auth-exempt
        if (path == "/health") {
            send_http(cfd, 200, "OK", "application/json", "{\"status\":\"ok\"}");
            close(cfd);
            continue;
        }
        if (method == "GET" && (path == "/" || path == "/index.html")) {
            send_http_html(cfd, kWebUiHtml, kWebUiHtmlSize);
            close(cfd);
            continue;
        }
        if (method == "GET" && path == "/favicon.ico") {
            const char * no_content =
                "HTTP/1.1 204 No Content\r\n"
                "Connection: close\r\n\r\n";
            send_all(cfd, no_content, std::strlen(no_content));
            close(cfd);
            continue;
        }
        if (!scfg.api_key.empty()) {
            const std::string expected = "Bearer " + scfg.api_key;
            if (auth != expected) {
                send_http(cfd, 401, "Unauthorized", "application/json", "{\"error\":\"unauthorized\"}");
                close(cfd);
                continue;
            }
        }
        if (path == "/v1/models") {
            Json m = Json::object();
            m.set("id", scfg.model_name);
            m.set("object", "model");
            m.set("created", static_cast<int64_t>(std::time(nullptr)));
            m.set("owned_by", "museglimmer-hip");
            Json arr = Json::array();
            arr.push_back(std::move(m));
            Json resp = Json::object();
            resp.set("object", "list");
            resp.set("data", std::move(arr));
            send_http(cfd, 200, "OK", "application/json", resp.dump());
            close(cfd);
            continue;
        }
        if (path == "/v1/chat/completions" && method == "POST") {
            if (!read_http_body(cfd, content_len, body_prefix, body)) {
                send_json_error(cfd, 400, "Bad Request", "failed to read request body");
                close(cfd);
                continue;
            }
            Json req;
            if (!Json::parse(body, req) || !req.is_object()) {
                send_http(cfd, 400, "Bad Request", "application/json", "{\"error\":\"invalid json\"}");
            } else {
                handle_chat(cfd, engine, tok, scfg, pcache, icache, req);
            }
            close(cfd);
            continue;
        }
        send_http(cfd, 404, "Not Found", "application/json", "{\"error\":\"not found\"}");
        close(cfd);
    }
    close(sfd);
    return true;
}

bool run_chat_codec_self_test() {
    bool ok = true;

    // 1. JSON RFC 8259 control-char rejection, is_int(), and dump_spaced()
    {
        Json jbad;
        ok = ok && !Json::parse(std::string("{\"a\":\"x\ny\"}"), jbad);
        Json jok;
        ok = ok && Json::parse("{\"i\":1,\"f\":1.0,\"s\":\"ok\"}", jok);
        if (ok) {
            const Json * ji = jok.find("i");
            const Json * jf = jok.find("f");
            ok = ok && ji && ji->is_int() && jf && !jf->is_int();
            ok = ok && (jok.dump_spaced() == "{\"i\": 1, \"f\": 1.0, \"s\": \"ok\"}");
        }
    }

    // 2. MuseGlimmerStreamParser: reasoning + ATEM tool calls (typed params) + UTF-8 streaming boundary
    {
        std::vector<ToolDef> tools;
        ToolDef td;
        td.name = "search";
        td.description = "Search files";
        td.parameters_json =
            "{\"type\":\"object\",\"properties\":{"
            "\"query\":{\"type\":\"string\"},"
            "\"limit\":{\"type\":\"integer\"},"
            "\"exact\":{\"type\":\"boolean\"}"
            "}}";
        tools.push_back(std::move(td));

        std::string streamed_r, streamed_c;
        MuseGlimmerStreamParser parser(
            tools,
            [&](const std::string & dr) { streamed_r += dr; },
            [&](const std::string & dc) { streamed_c += dc; });

        // Feed split UTF-8 kanji ('緒' = E7 B7 92) across pieces + ATEM tool call
        const std::vector<std::string> pieces = {
            " to=self", "<|message|>",
            std::string("\xE4\xB8\x80\xE7\xB7", 5),
            std::string("\x92\xE3\x81\xAB", 4),
            "<|eom|>",
            "<|start|>", "assistant to=search", "<|message|>",
            "<atem:function_calls>\n<atem:invoke name=\"search\">\n"
            "<atem:parameter name=\"query\">123</atem:parameter>\n"
            "<atem:parameter name=\"limit\">5</atem:parameter>\n"
            "<atem:parameter name=\"exact\">true</atem:parameter>\n"
            "</atem:invoke>\n</atem:function_calls>",
            "<|eot|>"
        };
        for (const auto & p : pieces) parser.feed(p);
        parser.finish();

        ok = ok && (parser.reasoning == "\xE4\xB8\x80\xE7\xB7\x92\xE3\x81\xAB") &&
                   (streamed_r == parser.reasoning) &&
                   parser.content.empty() && streamed_c.empty() &&
                   parser.tool_calls.size() == 1 &&
                   parser.tool_calls[0].name == "search" &&
                   parser.tool_calls[0].arguments_json == "{\"query\":\"123\",\"limit\":5,\"exact\":true}";
    }

    // 3. UTF-8 boundary buffering helper directly
    {
        std::string buf("\xE4\xB8\x80\xE7\xB7", 5);
        std::string d1 = extract_complete_utf8(buf);
        buf.append("\x92\xE3\x81\xAB", 4);
        std::string d2 = extract_complete_utf8(buf);
        ok = ok && (d1 == "\xE4\xB8\x80" && d2 == "\xE7\xB7\x92\xE3\x81\xAB" && buf.empty());
    }

    // 4. Per-request unique tool_call_id prefix & chronological duplicate call_0 resolution
    {
        std::vector<ToolDef> tools;
        MuseGlimmerStreamParser p1(tools, nullptr, nullptr, "call_100_1_");
        p1.feed(" to=read_file"); p1.feed("<|message|>");
        p1.feed("<atem:function_calls><atem:invoke name=\"read_file\"><atem:parameter name=\"path\">a.txt</atem:parameter></atem:invoke></atem:function_calls>");
        p1.feed("<|eot|>");
        p1.finish();

        MuseGlimmerStreamParser p2(tools, nullptr, nullptr, "call_100_2_");
        p2.feed(" to=bash"); p2.feed("<|message|>");
        p2.feed("<atem:function_calls><atem:invoke name=\"bash\"><atem:parameter name=\"cmd\">ls</atem:parameter></atem:invoke></atem:function_calls>");
        p2.feed("<|eot|>");
        p2.finish();

        ok = ok && p1.tool_calls.size() == 1 && p1.tool_calls[0].id == "call_100_1_0" &&
                   p2.tool_calls.size() == 1 && p2.tool_calls[0].id == "call_100_2_0";

        // Even when legacy conversation history reuses "call_0" across turns, earlier tool outputs
        // must keep their original tool name and remain prefix-invariant.
        Tokenizer dummy_tok;
        ChatMessage u; u.role = "user"; u.content = "hi";
        ChatMessage a1; a1.role = "assistant";
        a1.tool_calls.push_back({"call_0", "read_file", "{\"path\":\"a.txt\"}"});
        ChatMessage t1; t1.role = "tool"; t1.tool_call_id = "call_0"; t1.content = "hello";
        ChatMessage a2; a2.role = "assistant";
        a2.tool_calls.push_back({"call_0", "bash", "{\"cmd\":\"ls\"}"});
        ChatMessage t2; t2.role = "tool"; t2.tool_call_id = "call_0"; t2.content = "a.txt";

        std::string f1 = dummy_tok.format_chat({u, a1, t1}, "high", false);
        std::string f2 = dummy_tok.format_chat({u, a1, t1, a2, t2}, "high", false);
        ok = ok && (f2.compare(0, f1.size(), f1) == 0) &&
                   (f2.find("<|start|>tool read_file<|message|><tool_output name=\"read_file\">") != std::string::npos) &&
                   (f2.find("<|start|>tool bash<|message|><tool_output name=\"bash\">") != std::string::npos);
    }

    // 5. Client disconnect detection on graceful FIN (recv == 0)
    {
        int sv[2] = { -1, -1 };
        if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0) {
            bool alive_before = !is_client_disconnected(sv[0]);
            close(sv[1]);
            bool dead_after = is_client_disconnected(sv[0]);
            close(sv[0]);
            ok = ok && alive_before && dead_after;
        } else {
            ok = false;
        }
    }

    std::printf("[%s] museglimmer chat codec & JSON self-test\n", ok ? "PASS" : "FAIL");
    return ok;
}

} // namespace museglimmer
