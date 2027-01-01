#include "museglimmer/tokenizer.hpp"
#include "museglimmer/config.hpp"
#include "museglimmer/json.hpp"
#include "museglimmer/unicode_ranges.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <limits>
#include <sstream>

namespace museglimmer {

namespace {

std::string cp_to_utf8(uint32_t cp) {
    std::string s;
    if (cp < 0x80) s.push_back(static_cast<char>(cp));
    else if (cp < 0x800) {
        s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        s.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        s.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return s;
}

size_t decode_utf8(const std::string & s, size_t pos, uint32_t & cp) {
    const size_t n = s.size();
    const unsigned char c0 = static_cast<unsigned char>(s[pos]);
    if (c0 < 0x80) { cp = c0; return 1; }
    if ((c0 & 0xE0) == 0xC0 && pos + 1 < n) {
        cp = ((static_cast<uint32_t>(c0 & 0x1F) << 6) | static_cast<uint32_t>(static_cast<unsigned char>(s[pos + 1]) & 0x3F));
        return 2;
    }
    if ((c0 & 0xF0) == 0xE0 && pos + 2 < n) {
        cp = ((static_cast<uint32_t>(c0 & 0x0F) << 12) |
              (static_cast<uint32_t>(static_cast<unsigned char>(s[pos + 1]) & 0x3F) << 6) |
              static_cast<uint32_t>(static_cast<unsigned char>(s[pos + 2]) & 0x3F));
        return 3;
    }
    if ((c0 & 0xF8) == 0xF0 && pos + 3 < n) {
        cp = ((static_cast<uint32_t>(c0 & 0x07) << 18) |
              (static_cast<uint32_t>(static_cast<unsigned char>(s[pos + 1]) & 0x3F) << 12) |
              (static_cast<uint32_t>(static_cast<unsigned char>(s[pos + 2]) & 0x3F) << 6) |
              static_cast<uint32_t>(static_cast<unsigned char>(s[pos + 3]) & 0x3F));
        return 4;
    }
    cp = c0; return 1;
}

bool is_nl_cp(uint32_t cp)     { return cp == '\r' || cp == '\n'; }
bool is_ws_cp(uint32_t cp)     { return unicode::is_whitespace(cp); }
bool is_num_cp(uint32_t cp)    { return unicode::is_number(cp); }
bool is_letter_cp(uint32_t cp) { return unicode::is_letter(cp); }
bool is_u_cp(uint32_t cp)      { return unicode::is_u_class(cp); }
bool is_l_cp(uint32_t cp)      { return unicode::is_l_class(cp); }

// Match optional ASCII contraction suffix (?i:'s|'t|'re|'ve|'m|'ll|'d) at pos.
size_t match_contraction_suffix(const std::string & text, size_t pos) {
    const size_t n = text.size();
    if (pos + 1 >= n || text[pos] != '\'') return 0;
    const char c1 = static_cast<char>(std::tolower(static_cast<unsigned char>(text[pos + 1])));
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
    if (pos + 2 < n) {
        const char c2 = static_cast<char>(std::tolower(static_cast<unsigned char>(text[pos + 2])));
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
    }
    return 0;
}

// Match [Lu Lt Lm Lo M]* [Ll Lm Lo M]+ starting at s. Returns end pos, or std::string::npos on no match.
size_t match_alt1_body(const std::string & text, size_t s) {
    const size_t n = text.size();
    size_t j = s;
    bool last_u_was_l = false;
    while (j < n) {
        uint32_t cp = 0;
        size_t cl = decode_utf8(text, j, cp);
        if (!is_u_cp(cp)) break;
        last_u_was_l = is_l_cp(cp);
        j += cl;
    }
    size_t l_start = j;
    while (j < n) {
        uint32_t cp = 0;
        size_t cl = decode_utf8(text, j, cp);
        if (!is_l_cp(cp)) break;
        j += cl;
    }
    if (j > l_start) return j;
    // Backtrack 1 char from U* into L+ if the last U char was also in L (Lm/Lo/M).
    if (j > s && last_u_was_l) return j;
    return std::string::npos;
}

// Match [Lu Lt Lm Lo M]+ [Ll Lm Lo M]* starting at s. Returns end pos, or std::string::npos on no match.
size_t match_alt2_body(const std::string & text, size_t s) {
    const size_t n = text.size();
    size_t j = s;
    while (j < n) {
        uint32_t cp = 0;
        size_t cl = decode_utf8(text, j, cp);
        if (!is_u_cp(cp)) break;
        j += cl;
    }
    if (j == s) return std::string::npos;
    while (j < n) {
        uint32_t cp = 0;
        size_t cl = decode_utf8(text, j, cp);
        if (!is_l_cp(cp)) break;
        j += cl;
    }
    return j;
}

// Exact o200k_base pre-tokenizer from Muse-Glimmer-1.5 tokenizer.json:
//   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
// | [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
// | \p{N}{1,3}
// |  ?[^\s\p{L}\p{N}]+[\r\n/]*
// | \s*[\r\n]+
// | \s+(?!\S)
// | \s+
std::vector<std::string> pretokenize_o200k(const std::string & text) {
    std::vector<std::string> chunks;
    const size_t n = text.size();
    size_t i = 0;
    while (i < n) {
        uint32_t cp = 0;
        const size_t clen = decode_utf8(text, i, cp);
        const bool can_prefix = !is_nl_cp(cp) && !is_letter_cp(cp) && !is_num_cp(cp);

        // Alternative 1: [^\r\n\p{L}\p{N}]? U* L+ (?i:'s|...)?
        {
            size_t end = std::string::npos;
            if (can_prefix && i + clen < n) end = match_alt1_body(text, i + clen);
            if (end == std::string::npos)   end = match_alt1_body(text, i);
            if (end != std::string::npos) {
                end += match_contraction_suffix(text, end);
                chunks.push_back(text.substr(i, end - i));
                i = end;
                continue;
            }
        }

        // Alternative 2: [^\r\n\p{L}\p{N}]? U+ L* (?i:'s|...)?
        {
            size_t end = std::string::npos;
            if (can_prefix && i + clen < n) end = match_alt2_body(text, i + clen);
            if (end == std::string::npos)   end = match_alt2_body(text, i);
            if (end != std::string::npos) {
                end += match_contraction_suffix(text, end);
                chunks.push_back(text.substr(i, end - i));
                i = end;
                continue;
            }
        }

        // Alternative 3: \p{N}{1,3}
        if (is_num_cp(cp)) {
            size_t j = i + clen;
            int cnt = 1;
            while (j < n && cnt < 3) {
                uint32_t ncp = 0;
                size_t nl = decode_utf8(text, j, ncp);
                if (!is_num_cp(ncp)) break;
                j += nl;
                ++cnt;
            }
            chunks.push_back(text.substr(i, j - i));
            i = j;
            continue;
        }

        // Alternative 4:  ?[^\s\p{L}\p{N}]+[\r\n/]*
        {
            size_t p_start = i;
            bool ok = false;
            if (text[i] == ' ' && i + 1 < n) {
                uint32_t ncp = 0;
                decode_utf8(text, i + 1, ncp);
                if (!is_ws_cp(ncp) && !is_letter_cp(ncp) && !is_num_cp(ncp)) {
                    p_start = i + 1;
                    ok = true;
                }
            }
            if (!ok && !is_ws_cp(cp) && !is_letter_cp(cp) && !is_num_cp(cp)) {
                p_start = i;
                ok = true;
            }
            if (ok) {
                size_t j = p_start;
                while (j < n) {
                    uint32_t ncp = 0;
                    size_t nl = decode_utf8(text, j, ncp);
                    if (is_ws_cp(ncp) || is_letter_cp(ncp) || is_num_cp(ncp)) break;
                    j += nl;
                }
                while (j < n && (text[j] == '\r' || text[j] == '\n' || text[j] == '/')) ++j;
                chunks.push_back(text.substr(i, j - i));
                i = j;
                continue;
            }
        }

        // Alternatives 5-7: \s*[\r\n]+ | \s+(?!\S) | \s+
        if (is_ws_cp(cp)) {
            size_t j = i;
            size_t last_nl = std::string::npos;
            size_t prev = i;
            size_t wc = 0;
            while (j < n) {
                uint32_t ncp = 0;
                size_t nl = decode_utf8(text, j, ncp);
                if (!is_ws_cp(ncp)) break;
                prev = j;
                j += nl;
                ++wc;
                if (is_nl_cp(ncp)) last_nl = j;
            }
            if (last_nl != std::string::npos) {
                chunks.push_back(text.substr(i, last_nl - i));
                i = last_nl;
            } else if (j < n && wc > 1) {
                chunks.push_back(text.substr(i, prev - i));
                i = prev;
            } else {
                chunks.push_back(text.substr(i, j - i));
                i = j;
            }
            continue;
        }

        // Fallback (should never be reached): advance by 1 codepoint
        chunks.push_back(text.substr(i, clen));
        i += clen;
    }
    return chunks;
}

bool read_file_str(const std::string & path, std::string & out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    std::ostringstream oss;
    oss << ifs.rdbuf();
    out = oss.str();
    return true;
}

} // namespace

bool Tokenizer::load_from_dir(const std::string & model_dir, std::string & err) {
    // Build standard GPT-2 byte-to-unicode table
    bool in_bs[256] = {};
    for (int b = '!'; b <= '~'; ++b) in_bs[b] = true;
    for (int b = 0xA1; b <= 0xAC; ++b) in_bs[b] = true;
    for (int b = 0xAE; b <= 0xFF; ++b) in_bs[b] = true;
    int extra = 0;
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = in_bs[b] ? static_cast<uint32_t>(b) : static_cast<uint32_t>(256 + extra++);
        byte_to_utf8_[b] = cp_to_utf8(cp);
        utf8_to_byte_[byte_to_utf8_[b]] = static_cast<uint8_t>(b);
    }

    std::string text;
    if (!read_file_str(model_dir + "/tokenizer.json", text)) {
        err = "Failed to read tokenizer.json in " + model_dir;
        return false;
    }
    Json root;
    if (!Json::parse(text, root) || !root.is_object()) {
        err = "Failed to parse tokenizer.json";
        return false;
    }

    const Json * model = root.find("model");
    if (!model || !model->is_object()) { err = "tokenizer.json missing model object"; return false; }

    const Json * vocab = model->find("vocab");
    if (!vocab || !vocab->is_object()) { err = "tokenizer.json missing model.vocab"; return false; }

    int64_t max_id = 0;
    for (const auto & kv : vocab->as_object()) {
        if (kv.second.is_number()) max_id = std::max(max_id, kv.second.as_int());
    }
    const Json * added = root.find("added_tokens");
    if (added && added->is_array()) {
        for (const auto & tok : added->as_array()) {
            if (const auto * jid = tok.find("id"); jid && jid->is_number()) {
                max_id = std::max(max_id, jid->as_int());
            }
        }
    }

    id_to_tok_.assign(static_cast<size_t>(std::max<int64_t>(max_id + 1, ModelConfig::kVocabSize)), "");
    tok_to_id_.clear();
    special_to_id_.clear();
    special_sorted_.clear();
    bpe_ranks_.clear();

    for (const auto & kv : vocab->as_object()) {
        if (!kv.second.is_number()) continue;
        int32_t id = static_cast<int32_t>(kv.second.as_int());
        if (id >= 0 && static_cast<size_t>(id) < id_to_tok_.size()) {
            id_to_tok_[id] = kv.first;
            tok_to_id_[kv.first] = id;
        }
    }

    if (added && added->is_array()) {
        for (const auto & tok : added->as_array()) {
            const Json * jid = tok.find("id");
            const Json * jc  = tok.find("content");
            const Json * jsp = tok.find("special");
            if (!jid || !jc || !jid->is_number() || !jc->is_string()) continue;
            int32_t id = static_cast<int32_t>(jid->as_int());
            std::string s = jc->as_string();
            if (id >= 0 && static_cast<size_t>(id) < id_to_tok_.size()) {
                id_to_tok_[id] = s;
                tok_to_id_[s]  = id;
            }
            if ((jsp && jsp->as_bool()) || (s.size() >= 4 && s.rfind("<|", 0) == 0)) {
                special_to_id_[s] = id;
                special_sorted_.emplace_back(s, id);
            }
        }
    }
    std::sort(special_sorted_.begin(), special_sorted_.end(),
              [](const auto & a, const auto & b) { return a.first.size() > b.first.size(); });

    const Json * merges = model->find("merges");
    if (merges && merges->is_array()) {
        int32_t rank = 0;
        for (const auto & m : merges->as_array()) {
            if (m.is_string()) {
                const std::string & ms = m.as_string();
                size_t sp = ms.find(' ');
                if (sp != std::string::npos) {
                    std::string key = ms.substr(0, sp);
                    key.push_back('\x1f');
                    key += ms.substr(sp + 1);
                    bpe_ranks_.emplace(std::move(key), rank++);
                }
            } else if (m.is_array() && m.as_array().size() == 2) {
                std::string key = m.as_array()[0].as_string();
                key.push_back('\x1f');
                key += m.as_array()[1].as_string();
                bpe_ranks_.emplace(std::move(key), rank++);
            }
        }
    }

    if (auto it = tok_to_id_.find("<|begin_of_text|>"); it != tok_to_id_.end()) bos_id_ = it->second;
    if (auto it = tok_to_id_.find("<|eot|>"); it != tok_to_id_.end()) eos_id_ = it->second;
    if (auto it = tok_to_id_.find("<|eom|>"); it != tok_to_id_.end()) eom_id_ = it->second;
    if (auto it = tok_to_id_.find("<|end_of_text|>"); it != tok_to_id_.end()) end_of_text_id_ = it->second;
    return true;
}

std::vector<int32_t> Tokenizer::bpe_piece(const std::string & piece) const {
    if (piece.empty()) return {};
    if (auto it = tok_to_id_.find(piece); it != tok_to_id_.end()) return { it->second };

    std::vector<std::string> syms;
    size_t pos = 0;
    while (pos < piece.size()) {
        uint32_t cp = 0;
        size_t cl = decode_utf8(piece, pos, cp);
        syms.push_back(piece.substr(pos, cl));
        pos += cl;
    }
    if (syms.size() <= 1) {
        if (syms.size() == 1) {
            if (auto it = tok_to_id_.find(syms[0]); it != tok_to_id_.end()) return { it->second };
        }
        return {};
    }

    std::string key;
    while (syms.size() > 1) {
        int32_t best_rank = std::numeric_limits<int32_t>::max();
        size_t  best_idx  = std::string::npos;
        for (size_t i = 0; i + 1 < syms.size(); ++i) {
            key.clear();
            key += syms[i];
            key.push_back('\x1f');
            key += syms[i + 1];
            auto it = bpe_ranks_.find(key);
            if (it != bpe_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_idx  = i;
            }
        }
        if (best_idx == std::string::npos) break;
        syms[best_idx] += syms[best_idx + 1];
        syms.erase(syms.begin() + static_cast<ptrdiff_t>(best_idx + 1));
    }

    std::vector<int32_t> out;
    out.reserve(syms.size());
    for (const auto & s : syms) {
        if (auto it = tok_to_id_.find(s); it != tok_to_id_.end()) out.push_back(it->second);
    }
    return out;
}

std::vector<int32_t> Tokenizer::encode_plain_chunk(const std::string & text) const {
    std::vector<int32_t> out;
    auto chunks = pretokenize_o200k(text);
    std::string mapped;
    for (const auto & ch : chunks) {
        mapped.clear();
        for (unsigned char c : ch) mapped += byte_to_utf8_[c];
        auto ids = bpe_piece(mapped);
        out.insert(out.end(), ids.begin(), ids.end());
    }
    return out;
}

std::vector<int32_t> Tokenizer::encode(const std::string & text, bool add_bos) const {
    std::vector<int32_t> out;
    if (add_bos) out.push_back(bos_id_);
    size_t pos = 0;
    size_t plain_start = 0;
    while (pos < text.size()) {
        bool matched = false;
        if (text[pos] == '<') {
            for (const auto & sp : special_sorted_) {
                if (pos + sp.first.size() <= text.size() &&
                    text.compare(pos, sp.first.size(), sp.first) == 0) {
                    if (pos > plain_start) {
                        auto ids = encode_plain_chunk(text.substr(plain_start, pos - plain_start));
                        out.insert(out.end(), ids.begin(), ids.end());
                    }
                    out.push_back(sp.second);
                    pos += sp.first.size();
                    plain_start = pos;
                    matched = true;
                    break;
                }
            }
        }
        if (!matched) ++pos;
    }
    if (plain_start < text.size()) {
        auto ids = encode_plain_chunk(text.substr(plain_start));
        out.insert(out.end(), ids.begin(), ids.end());
    }
    return out;
}

std::string Tokenizer::decode_token(int32_t id) const {
    if (id < 0 || static_cast<size_t>(id) >= id_to_tok_.size()) return "";
    const std::string & tok = id_to_tok_[id];
    if (special_to_id_.count(tok)) return tok;

    std::string out;
    size_t pos = 0;
    while (pos < tok.size()) {
        uint32_t cp = 0;
        size_t cl = decode_utf8(tok, pos, cp);
        std::string sub = tok.substr(pos, cl);
        auto it = utf8_to_byte_.find(sub);
        if (it != utf8_to_byte_.end()) out.push_back(static_cast<char>(it->second));
        else out += sub;
        pos += cl;
    }
    return out;
}

std::string Tokenizer::decode(const std::vector<int32_t> & ids) const {
    std::string out;
    for (int32_t id : ids) out += decode_token(id);
    return out;
}

namespace {

std::string replace_all_str(std::string s, const std::string & from, const std::string & to) {
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
    return s;
}

std::string neutralise_text(const std::string & in) {
    std::string s = replace_all_str(in, "<|", "< |");
    s = replace_all_str(s, "<image>", "< image>");
    s = replace_all_str(s, "<video>", "< video>");
    return s;
}

std::string neutralise_header(const std::string & in) {
    std::string s = neutralise_text(in);
    for (char & c : s) {
        if (c == '\r' || c == '\n') c = ' ';
    }
    return s;
}

std::string neutralise_attr(const std::string & in) {
    std::string s = neutralise_header(in);
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if (c == '&')      out += "&amp;";
        else if (c == '"') out += "&quot;";
        else if (c == '\'') out += "&#39;";
        else if (c == '<') out += "&lt;";
        else if (c == '>') out += "&gt;";
        else out.push_back(c);
    }
    return out;
}

std::string render_msg_content(const ChatMessage & m) {
    if (!m.parts.empty()) {
        std::string out;
        for (const auto & p : m.parts) {
            if (p.is_image) out += "<|image_start|><|patch|><|image_end|>";
            else            out += neutralise_text(p.text);
        }
        return out;
    }
    return neutralise_text(m.content);
}

std::string render_atem_call(const ToolCall & tc) {
    std::string out = "<atem:function_calls>\n<atem:invoke name=\"" + neutralise_attr(tc.name) + "\">\n";
    Json args;
    if (Json::parse(tc.arguments_json, args) && args.is_object()) {
        for (const auto & kv : args.as_object()) {
            out += "<atem:parameter name=\"" + neutralise_attr(kv.first) + "\">";
            if (kv.second.is_string())    out += neutralise_text(kv.second.as_string());
            else if (kv.second.is_bool()) out += kv.second.as_bool() ? "true" : "false";
            else if (kv.second.is_null()) out += "null";
            else                          out += neutralise_text(kv.second.dump_spaced());
            out += "</atem:parameter>\n";
        }
    }
    out += "</atem:invoke>\n</atem:function_calls>";
    return out;
}

std::string render_tool_defs_glimmer(const std::vector<ToolDef> & tools) {
    std::string out =
        "In this environment you have access to a set of tools you can use to answer the user's question.\n\n"
        "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n"
        "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n"
        "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n"
        "</atem:invoke>\n</atem:function_calls>\n\n"
        "String and scalar parameters should be specified as is, while lists and objects should use JSON format. "
        "Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n"
        "Here are the functions available in JSONSchema format:\n"
        "// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n// Function schemas";

    for (const auto & t : tools) {
        std::string p_json = "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}";
        if (!t.parameters_json.empty()) {
            Json pj;
            if (Json::parse(t.parameters_json, pj) && pj.is_object()) {
                if (!pj.as_object().empty()) {
                    if (!pj.contains("additionalProperties")) pj.set("additionalProperties", Json(false));
                    p_json = pj.dump_spaced();
                }
            } else {
                p_json = t.parameters_json;
            }
        }
        out += "\n{\"name\": " + neutralise_text(Json(t.name).dump_spaced()) +
               ", \"description\": " + neutralise_text(Json(t.description).dump_spaced()) +
               ", \"parameters\": " + neutralise_text(p_json) + "}";
    }

    out += "\n\nHere are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n"
           "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n"
           "to=example_tool_name_1.example_function_name_1\n\n"
           "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n"
           "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n"
           "</atem:invoke>\n</atem:function_calls>\n\n"
           "to=example_tool_name_2.example_function_name_2\n\n"
           "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n"
           "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n"
           "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n"
           "</atem:invoke>\n</atem:function_calls>\n\n"
           "Tool Use Constraints:\n"
           "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.";
    return out;
}

} // namespace

std::string Tokenizer::format_chat(const std::vector<ChatMessage> & msgs,
                                   const std::string & reasoning_effort,
                                   bool add_generation_prompt,
                                   const std::vector<ToolDef> & tools,
                                   const std::string & response_format_schema_json) const {
    auto effort_strength = [](const std::string & eff) -> int {
        if (eff == "low")    return 8;
        if (eff == "medium") return 32;
        if (eff == "high")   return 256;
        return 512; // xhigh default
    };

    auto replace_all = [](std::string s, const char * from, const char * to) -> std::string {
        const size_t flen = std::strlen(from);
        const size_t tlen = std::strlen(to);
        size_t pos = 0;
        while ((pos = s.find(from, pos)) != std::string::npos) {
            s.replace(pos, flen, to);
            pos += tlen;
        }
        return s;
    };

    std::string sys_instructions;
    size_t start_idx = 0;
    if (!msgs.empty() && (msgs[0].role == "system" || msgs[0].role == "developer")) {
        sys_instructions = render_msg_content(msgs[0]);
        sys_instructions = replace_all(std::move(sys_instructions), "Reasoning effort", "Reasoning strength");
        sys_instructions = replace_all(std::move(sys_instructions), "Reasoning Effort", "Reasoning Strength");
        sys_instructions = replace_all(std::move(sys_instructions), "reasoning effort", "reasoning strength");
        sys_instructions = replace_all(std::move(sys_instructions), "REASONING EFFORT", "REASONING STRENGTH");
        start_idx = 1;
    }

    std::string sys = "You are an open source large language model trained by Meta Superintelligence Labs\n\n";
    sys += "Knowledge cutoff: 2026-02-28.\n\n";
    if (!(std::getenv("MUSE_OMIT_CURRENT_DATE") && std::strcmp(std::getenv("MUSE_OMIT_CURRENT_DATE"), "1") == 0)) {
        const std::time_t now = std::time(nullptr);
        std::tm lt {};
        if (localtime_r(&now, &lt)) {
            char dbuf[32];
            if (std::strftime(dbuf, sizeof(dbuf), "%Y-%m-%d", &lt) > 0) {
                sys += std::string("Current date: ") + dbuf + ".\n\n";
            }
        }
    }
    if (!sys_instructions.empty()) {
        sys += sys_instructions + "\n\n";
    }
    if (!tools.empty()) {
        sys += render_tool_defs_glimmer(tools) + "\n\n";
    }
    if (!response_format_schema_json.empty()) {
        Json sj;
        std::string s_str = (Json::parse(response_format_schema_json, sj) && sj.is_object())
                            ? sj.dump_spaced()
                            : response_format_schema_json;
        sys += "In your final response to the user's latest message the output must adhere to the following json schema: " +
               neutralise_text(s_str) + "\n\n";
    }
    bool has_reasoning_strength = false;
    if (!sys_instructions.empty()) {
        std::string low = sys_instructions;
        for (char & c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        has_reasoning_strength = (low.find("reasoning strength:") != std::string::npos);
    }
    if (!reasoning_effort.empty() && !has_reasoning_strength) {
        sys += "Reasoning strength: " + std::to_string(effort_strength(reasoning_effort)) + ".\n\n";
    }
    sys += "Use the appropriate recipient for each message:\n\n"
           "- \"self\": private reasoning and tool planning.\n"
           "- \"commentary\": user-visible intermediate updates while the assistant will continue working, "
           "including messages sent to the user before or between tool calls.\n";
    if (!tools.empty()) {
        sys += "- \"tool\" or \"[tool name]\": the name of the tool to call.\n";
    }
    sys += "- \"user\": messages that end the assistant turn, such as a completed response or clarification "
           "question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n"
           "# Valid recipients: \"self\", \"commentary\"";
    if (!tools.empty()) {
        sys += ", \"[func_name] (e.g., " + neutralise_header(tools[0].name) + ")\"";
    }
    sys += ", \"user\".";

    // Build fallback tool_call_id -> function name map (first occurrence) while resolving
    // chronologically per assistant turn so duplicate IDs (e.g. legacy "call_0") never
    // rewrite earlier tool outputs and invalidate the KV prefix cache.
    std::unordered_map<std::string, std::string> fallback_call_id_to_name;
    for (const auto & m : msgs) {
        for (const auto & tc : m.tool_calls) {
            if (!tc.id.empty() && !tc.name.empty()) {
                fallback_call_id_to_name.emplace(tc.id, tc.name);
            }
        }
    }
    std::unordered_map<std::string, std::string> active_call_id_to_name;

    std::string out = "<|start|>system<|message|>" + sys + "<|eot|>";
    for (size_t i = start_idx; i < msgs.size(); ++i) {
        const auto & m = msgs[i];
        const bool next_same_role = (i + 1 < msgs.size() && msgs[i + 1].role == m.role);
        const char * end_token = next_same_role ? "<|eom|>" : "<|eot|>";

        if (m.role == "assistant") {
            const std::string body = render_msg_content(m);
            if (!m.reasoning_content.empty()) {
                out += "<|start|>assistant to=self<|message|>" + neutralise_text(m.reasoning_content) + "<|eom|>";
            }
            if (!m.tool_calls.empty()) {
                if (!body.empty()) {
                    out += "<|start|>assistant to=commentary<|message|>" + body + "<|eom|>";
                }
                for (size_t k = 0; k < m.tool_calls.size(); ++k) {
                    const auto & tc = m.tool_calls[k];
                    if (!tc.id.empty() && !tc.name.empty()) {
                        active_call_id_to_name[tc.id] = tc.name;
                    }
                    out += "<|start|>assistant to=" + neutralise_header(tc.name) + "<|message|>" + render_atem_call(tc);
                    out += (k + 1 < m.tool_calls.size()) ? "<|eom|>" : end_token;
                }
            } else if (!body.empty() || m.reasoning_content.empty()) {
                out += "<|start|>assistant to=user<|message|>" + body + "<|eot|>";
            }
        } else if (m.role == "tool") {
            std::string tname = m.tool_name;
            if (tname.empty() && !m.tool_call_id.empty()) {
                if (auto it = active_call_id_to_name.find(m.tool_call_id); it != active_call_id_to_name.end()) {
                    tname = it->second;
                } else if (auto fit = fallback_call_id_to_name.find(m.tool_call_id); fit != fallback_call_id_to_name.end()) {
                    tname = fit->second;
                } else {
                    tname = m.tool_call_id;
                }
            }
            out += "<|start|>tool " + neutralise_header(tname) + "<|message|><tool_output name=\"" + neutralise_attr(tname) + "\">\n" +
                   render_msg_content(m) + "\n</tool_output><|eot|>";
        } else {
            out += "<|start|>" + neutralise_header(m.role) + "<|message|>" + render_msg_content(m) + "<|eot|>";
        }
    }
    if (add_generation_prompt) {
        out += "<|start|>assistant";
    }
    return out;
}

} // namespace museglimmer
