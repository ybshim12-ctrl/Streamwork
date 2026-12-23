#include "streamwork/safetensors.hpp"

#include <cstdlib>
#include <cstring>

namespace streamwork {

namespace {

DType parse_st_dtype(const std::string& s) {
    if (s == "BF16") return DType::BF16;
    if (s == "F16") return DType::F16;
    if (s == "F32") return DType::F32;
    if (s == "I8") return DType::I8;
    if (s == "U8") return DType::U8;
    if (s == "I16") return DType::I16;
    if (s == "U16") return DType::U16;
    if (s == "I32") return DType::I32;
    if (s == "U32") return DType::U32;
    if (s == "I64") return DType::I64;
    if (s == "U64") return DType::U64;
    if (s == "BOOL") return DType::Bool;
    if (s == "F8_E4M3") return DType::F8_E4M3;
    if (s == "F8_E5M2") return DType::F8_E5M2;
    return DType::Invalid;
}

class StJsonScanner {
public:
    explicit StJsonScanner(const std::string& s) : s_(s) {}

    bool parse_root(std::unordered_map<std::string, SafetensorRecord>& out) {
        skip_ws();
        if (!consume('{')) return false;
        skip_ws();
        if (peek() == '}') { ++pos_; return true; }

        while (pos_ < s_.size()) {
            std::string key;
            if (!parse_string(key)) return false;
            skip_ws();
            if (!consume(':')) return false;
            skip_ws();

            if (key == "__metadata__") {
                if (!skip_value()) return false;
            } else {
                SafetensorRecord rec;
                rec.name = key;
                if (!parse_tensor_obj(rec)) return false;
                out.emplace(rec.name, std::move(rec));
            }
            skip_ws();
            if (peek() == ',') { ++pos_; skip_ws(); continue; }
            if (peek() == '}') { ++pos_; return true; }
            return false;
        }
        return false;
    }

private:
    const std::string& s_;
    size_t pos_ = 0;

    char peek() const { return pos_ < s_.size() ? s_[pos_] : '\0'; }
    void skip_ws() {
        while (pos_ < s_.size() && (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\r' || s_[pos_] == '\n'))
            ++pos_;
    }
    bool consume(char c) {
        skip_ws();
        if (peek() != c) return false;
        ++pos_;
        return true;
    }

    bool parse_string(std::string& out) {
        skip_ws();
        if (peek() != '"') return false;
        ++pos_;
        out.clear();
        while (pos_ < s_.size()) {
            char c = s_[pos_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos_ >= s_.size()) return false;
                char e = s_[pos_++];
                if (e == 'u' && pos_ + 4 <= s_.size()) { pos_ += 4; out.push_back('?'); }
                else out.push_back(e);
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_int64(int64_t& val) {
        skip_ws();
        size_t start = pos_;
        if (peek() == '-') ++pos_;
        while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        if (pos_ == start) return false;
        val = std::strtoll(s_.substr(start, pos_ - start).c_str(), nullptr, 10);
        return true;
    }

    bool skip_value() {
        skip_ws();
        char c = peek();
        if (c == '"') { std::string tmp; return parse_string(tmp); }
        if (c == '{') {
            ++pos_;
            skip_ws();
            if (peek() == '}') { ++pos_; return true; }
            while (pos_ < s_.size()) {
                std::string k;
                if (!parse_string(k) || !consume(':') || !skip_value()) return false;
                skip_ws();
                if (peek() == ',') { ++pos_; continue; }
                if (peek() == '}') { ++pos_; return true; }
                return false;
            }
            return false;
        }
        if (c == '[') {
            ++pos_;
            skip_ws();
            if (peek() == ']') { ++pos_; return true; }
            while (pos_ < s_.size()) {
                if (!skip_value()) return false;
                skip_ws();
                if (peek() == ',') { ++pos_; continue; }
                if (peek() == ']') { ++pos_; return true; }
                return false;
            }
            return false;
        }
        while (pos_ < s_.size() && s_[pos_] != ',' && s_[pos_] != '}' && s_[pos_] != ']' &&
               s_[pos_] != ' ' && s_[pos_] != '\n' && s_[pos_] != '\r' && s_[pos_] != '\t') {
            ++pos_;
        }
        return true;
    }

    bool parse_tensor_obj(SafetensorRecord& rec) {
        if (!consume('{')) return false;
        skip_ws();
        if (peek() == '}') { ++pos_; return true; }
        while (pos_ < s_.size()) {
            std::string k;
            if (!parse_string(k) || !consume(':')) return false;
            skip_ws();
            if (k == "dtype") {
                if (!parse_string(rec.dtype_str)) return false;
                rec.dtype = parse_st_dtype(rec.dtype_str);
            } else if (k == "shape") {
                if (!consume('[')) return false;
                skip_ws();
                if (peek() != ']') {
                    while (pos_ < s_.size()) {
                        int64_t d = 0;
                        if (!parse_int64(d)) return false;
                        rec.shape.push_back(d);
                        skip_ws();
                        if (peek() == ',') { ++pos_; continue; }
                        break;
                    }
                }
                if (!consume(']')) return false;
            } else if (k == "data_offsets") {
                int64_t a = 0, b = 0;
                if (!consume('[') || !parse_int64(a) || !consume(',') || !parse_int64(b) || !consume(']'))
                    return false;
                if (b < a) return false;
                rec.data_offset = static_cast<uint64_t>(a);
                rec.nbytes = static_cast<uint64_t>(b - a);
            } else {
                if (!skip_value()) return false;
            }
            skip_ws();
            if (peek() == ',') { ++pos_; continue; }
            if (peek() == '}') { ++pos_; return true; }
            return false;
        }
        return false;
    }
};

}  // namespace

Status SafetensorsFile::open(const std::string& path) {
    close();
    Status st = reader_.open(path);
    if (!ok(st)) return st;
    if (reader_.file_size() < 8) return Status::FormatError;

    uint64_t hdr_len = 0;
    st = reader_.read_at(0, &hdr_len, 8);
    if (!ok(st)) return st;
    if (hdr_len == 0 || 8 + hdr_len > reader_.file_size() || hdr_len > 256ULL * 1024ULL * 1024ULL) {
        return Status::FormatError;
    }

    std::string hdr(static_cast<size_t>(hdr_len), '\0');
    st = reader_.read_at(8, hdr.data(), hdr.size());
    if (!ok(st)) return st;

    StJsonScanner scanner(hdr);
    if (!scanner.parse_root(tensors_)) return Status::FormatError;

    path_ = path;
    payload_offset_ = 8 + hdr_len;
    return Status::Ok;
}

void SafetensorsFile::close() {
    reader_.close();
    path_.clear();
    payload_offset_ = 0;
    tensors_.clear();
}

const SafetensorRecord* SafetensorsFile::find_tensor(const std::string& name) const {
    auto it = tensors_.find(name);
    return it != tensors_.end() ? &it->second : nullptr;
}

Status SafetensorsFile::read_tensor(const SafetensorRecord& rec, std::vector<uint8_t>& out) const {
    out.resize(static_cast<size_t>(rec.nbytes));
    return reader_.read_at(payload_offset_ + rec.data_offset, out.data(), out.size());
}

Status SafetensorsFile::read_tensor_into(const SafetensorRecord& rec, void* dst_buf, size_t bytes) const {
    if (!dst_buf || bytes < rec.nbytes) return Status::InvalidArg;
    return reader_.read_at(payload_offset_ + rec.data_offset, dst_buf, static_cast<size_t>(rec.nbytes));
}

}  // namespace streamwork
