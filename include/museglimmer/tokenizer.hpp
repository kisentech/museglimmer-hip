#pragma once

#include "museglimmer/config.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace museglimmer {

struct ToolCall {
    std::string id;
    std::string name;
    std::string arguments_json; // JSON object string
};

struct ToolDef {
    std::string name;
    std::string description;
    std::string parameters_json; // raw JSON schema object string
};

struct ChatMessage {
    struct Part {
        bool        is_image = false;
        std::string text;
    };
    std::string role;
    std::string content;
    std::string reasoning_content;
    std::string tool_name;
    std::string tool_call_id;
    std::vector<ToolCall> tool_calls;
    std::vector<Part>     parts; // if non-empty, rendered instead of `content`
};

// Zero-dependency BPE tokenizer loading Hugging Face tokenizer.json directly.
class Tokenizer {
public:
    bool load_from_dir(const std::string & model_dir, std::string & err);

    std::vector<int32_t> encode(const std::string & text, bool add_bos = false) const;
    std::string          decode_token(int32_t id) const;
    std::string          decode(const std::vector<int32_t> & ids) const;

    // Muse Glimmer 1.5 chat format:
    //   <|start|>system<|message|>...<|eot|>
    //   <|start|>user<|message|>...<|eot|>
    //   <|start|>assistant to=self<|message|>...<|eom|><|start|>assistant to=user<|message|>...<|eot|>
    //   generation prompt: <|start|>assistant
    std::string format_chat(const std::vector<ChatMessage> & msgs,
                            const std::string & reasoning_effort = "xhigh",
                            bool add_generation_prompt = true,
                            const std::vector<ToolDef> & tools = {},
                            const std::string & response_format_schema_json = "") const;

    int32_t bos_id() const { return bos_id_; }
    int32_t eos_id() const { return eos_id_; }
    int32_t eom_id() const { return eom_id_; }
    int32_t end_of_text_id() const { return end_of_text_id_; }
    size_t  vocab_size() const { return id_to_tok_.size(); }
    bool    is_stop_token(int32_t id) const { return id == eos_id_ || id == eom_id_ || id == end_of_text_id_; }

private:
    std::vector<int32_t> encode_plain_chunk(const std::string & text) const;
    std::vector<int32_t> bpe_piece(const std::string & piece_bpe_str) const;

    int32_t bos_id_         = ModelConfig::kBosTokenId;
    int32_t eos_id_         = ModelConfig::kEosTokenId;
    int32_t eom_id_         = ModelConfig::kEomTokenId;
    int32_t end_of_text_id_ = 200001;

    std::vector<std::string>                     id_to_tok_;
    std::unordered_map<std::string, int32_t>     tok_to_id_;
    std::unordered_map<std::string, int32_t>     special_to_id_;
    std::vector<std::pair<std::string, int32_t>> special_sorted_;
    std::unordered_map<std::string, int32_t>     bpe_ranks_;
    std::string                                  byte_to_utf8_[256];
    std::unordered_map<std::string, uint8_t>     utf8_to_byte_;
};

} // namespace museglimmer
