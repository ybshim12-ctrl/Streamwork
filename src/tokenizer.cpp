#include "streamwork/tokenizer.hpp"

#include <algorithm>
#include <fstream>
#include <sstream>

namespace streamwork {

void Tokenizer::init_byte_fallback(int32_t vocab_size) {
    mode_ = "byte-fallback";
    id_to_token_.clear();
    token_to_id_.clear();
    const int32_t n = std::max<int32_t>(256, vocab_size);
    id_to_token_.resize(static_cast<size_t>(n));
    for (int32_t i = 0; i < 256; ++i) {
        std::string s(1, static_cast<char>(i));
        id_to_token_[static_cast<size_t>(i)] = s;
        token_to_id_[s] = i;
    }
    for (int32_t i = 256; i < n; ++i) {
        std::string s = "<tok_" + std::to_string(i) + ">";
        id_to_token_[static_cast<size_t>(i)] = s;
        token_to_id_[s] = i;
    }
    eos_id_ = 0;
}

Status Tokenizer::load_hf_json(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) return Status::IoError;
    std::ostringstream ss;
    ss << ifs.rdbuf();
    const std::string text = ss.str();

    // Locate "vocab":{...} inside tokenizer.json
    size_t pos = text.find("\"vocab\"");
    if (pos == std::string::npos) return Status::FormatError;
    pos = text.find('{', pos);
    if (pos == std::string::npos) return Status::FormatError;
    ++pos;

    std::unordered_map<std::string, int32_t> vocab;
    int32_t max_id = -1;

    auto skip_ws = [&]() {
        while (pos < text.size() && (text[pos] == ' ' || text[pos] == '\t' || text[pos] == '\r' || text[pos] == '\n'))
            ++pos;
    };

    while (pos < text.size()) {
        skip_ws();
        if (pos >= text.size() || text[pos] == '}') break;
        if (text[pos] != '"') return Status::FormatError;
        ++pos;
        std::string tok;
        while (pos < text.size()) {
            char c = text[pos++];
            if (c == '"') break;
            if (c == '\\' && pos < text.size()) {
                char e = text[pos++];
                if (e == 'n') tok.push_back('\n');
                else if (e == 't') tok.push_back('\t');
                else if (e == 'r') tok.push_back('\r');
                else if (e == '"' || e == '\\' || e == '/') tok.push_back(e);
                else if (e == 'u' && pos + 4 <= text.size()) {
                    unsigned cp = std::strtoul(text.substr(pos, 4).c_str(), nullptr, 16);
                    pos += 4;
                    if (cp < 0x80) tok.push_back(static_cast<char>(cp));
                }
            } else {
                tok.push_back(c);
            }
        }
        skip_ws();
        if (pos >= text.size() || text[pos] != ':') return Status::FormatError;
        ++pos;
        skip_ws();
        size_t num_start = pos;
        if (pos < text.size() && text[pos] == '-') ++pos;
        while (pos < text.size() && text[pos] >= '0' && text[pos] <= '9') ++pos;
        int32_t id = std::stoi(text.substr(num_start, pos - num_start));
        vocab[tok] = id;
        if (id > max_id) max_id = id;
        skip_ws();
        if (pos < text.size() && text[pos] == ',') ++pos;
    }

    if (max_id < 0) return Status::FormatError;
    id_to_token_.assign(static_cast<size_t>(max_id + 1), "");
    token_to_id_ = std::move(vocab);
    for (const auto& kv : token_to_id_) {
        if (kv.second >= 0 && kv.second <= max_id) {
            id_to_token_[static_cast<size_t>(kv.second)] = kv.first;
        }
    }
    if (auto it = token_to_id_.find("<|endoftext|>"); it != token_to_id_.end()) eos_id_ = it->second;
    else if (auto it2 = token_to_id_.find("</s>"); it2 != token_to_id_.end()) eos_id_ = it2->second;
    else eos_id_ = 2;

    mode_ = "hf-tokenizer.json";
    return Status::Ok;
}

std::vector<int32_t> Tokenizer::encode(const std::string& text) const {
    std::vector<int32_t> ids;
    if (text.empty()) return ids;
    if (mode_ == "byte-fallback") {
        ids.reserve(text.size());
        for (unsigned char c : text) ids.push_back(static_cast<int32_t>(c));
        return ids;
    }

    // Greedy longest-match over loaded vocab (works for BPE/SentencePiece vocabs)
    size_t i = 0;
    while (i < text.size()) {
        size_t max_len = std::min<size_t>(24, text.size() - i);
        bool matched = false;
        for (size_t len = max_len; len >= 1; --len) {
            auto it = token_to_id_.find(text.substr(i, len));
            if (it != token_to_id_.end()) {
                ids.push_back(it->second);
                i += len;
                matched = true;
                break;
            }
        }
        if (!matched) {
            ids.push_back(static_cast<unsigned char>(text[i]) % std::max<int32_t>(1, vocab_size()));
            ++i;
        }
    }
    return ids;
}

std::string Tokenizer::decode_token(int32_t id) const {
    if (id < 0 || id >= static_cast<int32_t>(id_to_token_.size())) return "";
    std::string s = id_to_token_[static_cast<size_t>(id)];
    if (mode_ == "byte-fallback") {
        unsigned char c = static_cast<unsigned char>(id & 0xFF);
        if (c >= 32 && c <= 126) return std::string(1, static_cast<char>(c));
        return "[" + std::to_string(id) + "]";
    }
    return s;
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids) const {
    std::string out;
    for (int32_t id : ids) out += decode_token(id);
    return out;
}

}  // namespace streamwork
