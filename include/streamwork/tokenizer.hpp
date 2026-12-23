#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "streamwork/types.hpp"

namespace streamwork {

class Tokenizer {
public:
    Tokenizer() = default;

    // Loads Hugging Face tokenizer.json (extracts model.vocab & added_tokens)
    Status load_hf_json(const std::string& path);

    // Initializes a deterministic 256-byte fallback tokenizer for synthetic test models
    void init_byte_fallback(int32_t vocab_size = 256);

    std::vector<int32_t> encode(const std::string& text) const;
    std::string decode(const std::vector<int32_t>& ids) const;
    std::string decode_token(int32_t id) const;

    int32_t vocab_size() const { return static_cast<int32_t>(id_to_token_.size()); }
    int32_t eos_id() const { return eos_id_; }
    const std::string& mode() const { return mode_; }

private:
    std::string mode_ = "uninitialized";
    int32_t eos_id_ = 2;
    std::vector<std::string> id_to_token_;
    std::unordered_map<std::string, int32_t> token_to_id_;
};

}  // namespace streamwork
