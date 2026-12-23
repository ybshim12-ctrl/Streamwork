#include "streamwork/fitq_format.hpp"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>

namespace streamwork {

namespace {

// -------------------- FITQ v1.0 Code Table (FORMAT.md §6.1–§6.6) --------------------
constexpr FitqCodeSpec kFitqCodes[] = {
    {FitqCodeType::T2,   "t2",   4, 32,  8, 16, 32347, 0, 0, 0, 0u, 0u},
    {FitqCodeType::T2P5, "t2p5", 4, 32, 10, 20, 32347, 0, 0, 0, 0u, 0u},
    {FitqCodeType::T3,   "t3",   4, 32, 12, 24, 32347, 0, 0, 0, 0u, 0u},
    {FitqCodeType::T3P5, "t3p5", 4, 24, 14, 28,  5376, 6, 2, 1, 1u, 4u},
    {FitqCodeType::T4,   "t4",   4, 32, 16, 32,  7296, 8, 2, 0, 1u, 4u},
    {FitqCodeType::T5,   "t5",   4, 32, 20, 40, 29312, 8, 3, 0, 4u, 7u},
    {FitqCodeType::T6,   "t6",   4, 32, 24, 48, 28800, 8, 4, 0, 4u, 3u},
};

inline uint32_t stream_bit_cpu(const uint32_t* w, int64_t B, int64_t x) noexcept {
    x %= B;
    if (x < 0) x += B;
    return (w[x >> 5] >> (31 - (x & 31))) & 1u;
}

inline uint32_t window_cpu(const uint32_t* w, int64_t B, int64_t e, int L) noexcept {
    uint32_t s = 0;
    for (int i = 0; i < L; ++i) {
        s = (s << 1) | stream_bit_cpu(w, B, e - L + i);
    }
    return s;
}

inline uint32_t word_syav_cpu(uint32_t x, int t) noexcept {
    static constexpr uint32_t K[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
    uint32_t r1 = x * K[t & 3];
    return (r1 & 0x87878787u) * 0x11u + r1;
}

static constexpr uint32_t kFitqK0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
static constexpr uint32_t kFitqK1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

inline uint32_t coarse_q2_cpu(uint32_t x, int phase) noexcept {
    uint32_t A = x * kFitqK0[phase & 3];
    return (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
}

inline uint32_t coarse_q3_cpu(uint32_t x, int phase) noexcept {
    uint32_t A = x * kFitqK0[phase & 3];
    uint32_t B = x * kFitqK1[phase & 3];
    return (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
}

inline uint32_t fine_word_cpu(const uint32_t* wf, int t, int f_bits) noexcept {
    if (f_bits == 2) return (wf[t >> 2] >> (2 * (t & 3))) & 0x03030303u;
    if (f_bits == 3) {
        int g = t >> 3;
        int s = t & 7;
        switch (s) {
            case 0: return wf[3 * g + 0] & 0x07070707u;
            case 1: return (wf[3 * g + 0] >> 3) & 0x07070707u;
            case 2: return wf[3 * g + 1] & 0x07070707u;
            case 3: return (wf[3 * g + 1] >> 3) & 0x07070707u;
            case 4: return wf[3 * g + 2] & 0x07070707u;
            case 5: return (wf[3 * g + 2] >> 3) & 0x07070707u;
            case 6: return ((wf[3 * g + 0] >> 6) & 0x03030303u) | ((wf[3 * g + 1] >> 4) & 0x04040404u);
            default: return ((wf[3 * g + 1] >> 7) & 0x01010101u) | ((wf[3 * g + 2] >> 5) & 0x06060606u);
        }
    }
    if (f_bits == 4) {
        uint32_t u = wf[t >> 1];
        return (t & 1) ? ((u >> 4) & 0x0F0F0F0Fu) : (u & 0x0F0F0F0Fu);
    }
    return 0u;
}

// -------------------- Minimal Zero-Dependency JSON Parser for FITQ Headers --------------------
struct JsonValue {
    enum class Type { Null, Bool, Int, Double, String, Array, Object };
    Type type = Type::Null;
    bool bval = false;
    int64_t ival = 0;
    double dval = 0.0;
    std::string sval;
    std::vector<JsonValue> arr;
    std::unordered_map<std::string, JsonValue> obj;

    const JsonValue* get(const std::string& k) const {
        if (type != Type::Object) return nullptr;
        auto it = obj.find(k);
        return it != obj.end() ? &it->second : nullptr;
    }
};

class JsonParser {
public:
    explicit JsonParser(const std::string& s) : s_(s) {}

    bool parse(JsonValue& out) {
        skip_ws();
        if (!parse_value(out)) return false;
        skip_ws();
        return pos_ == s_.size();
    }

private:
    const std::string& s_;
    size_t pos_ = 0;

    void skip_ws() {
        while (pos_ < s_.size() && (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\r' || s_[pos_] == '\n')) {
            ++pos_;
        }
    }

    bool parse_value(JsonValue& out) {
        skip_ws();
        if (pos_ >= s_.size()) return false;
        char c = s_[pos_];
        if (c == '{') return parse_object(out);
        if (c == '[') return parse_array(out);
        if (c == '"') {
            out.type = JsonValue::Type::String;
            return parse_string(out.sval);
        }
        if (c == 't' && s_.compare(pos_, 4, "true") == 0) {
            pos_ += 4;
            out.type = JsonValue::Type::Bool;
            out.bval = true;
            return true;
        }
        if (c == 'f' && s_.compare(pos_, 5, "false") == 0) {
            pos_ += 5;
            out.type = JsonValue::Type::Bool;
            out.bval = false;
            return true;
        }
        if (c == 'n' && s_.compare(pos_, 4, "null") == 0) {
            pos_ += 4;
            out.type = JsonValue::Type::Null;
            return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number(out);
        return false;
    }

    bool parse_string(std::string& out) {
        if (pos_ >= s_.size() || s_[pos_] != '"') return false;
        ++pos_;
        out.clear();
        while (pos_ < s_.size()) {
            char c = s_[pos_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos_ >= s_.size()) return false;
                char e = s_[pos_++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4 > s_.size()) return false;
                        unsigned cp = std::strtoul(s_.substr(pos_, 4).c_str(), nullptr, 16);
                        pos_ += 4;
                        if (cp < 0x80) out.push_back(static_cast<char>(cp));
                        else out.push_back('?');
                        break;
                    }
                    default: return false;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_number(JsonValue& out) {
        size_t start = pos_;
        if (s_[pos_] == '-') ++pos_;
        bool is_float = false;
        while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        if (pos_ < s_.size() && s_[pos_] == '.') {
            is_float = true;
            ++pos_;
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            is_float = true;
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        }
        std::string tok = s_.substr(start, pos_ - start);
        if (is_float) {
            out.type = JsonValue::Type::Double;
            out.dval = std::strtod(tok.c_str(), nullptr);
        } else {
            out.type = JsonValue::Type::Int;
            out.ival = std::strtoll(tok.c_str(), nullptr, 10);
            out.dval = static_cast<double>(out.ival);
        }
        return true;
    }

    bool parse_array(JsonValue& out) {
        ++pos_;  // '['
        out.type = JsonValue::Type::Array;
        out.arr.clear();
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == ']') {
            ++pos_;
            return true;
        }
        while (pos_ < s_.size()) {
            JsonValue elem;
            if (!parse_value(elem)) return false;
            out.arr.push_back(std::move(elem));
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (pos_ < s_.size() && s_[pos_] == ']') {
                ++pos_;
                return true;
            }
            return false;
        }
        return false;
    }

    bool parse_object(JsonValue& out) {
        ++pos_;  // '{'
        out.type = JsonValue::Type::Object;
        out.obj.clear();
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == '}') {
            ++pos_;
            return true;
        }
        while (pos_ < s_.size()) {
            skip_ws();
            std::string key;
            if (!parse_string(key)) return false;
            skip_ws();
            if (pos_ >= s_.size() || s_[pos_] != ':') return false;
            ++pos_;
            JsonValue val;
            if (!parse_value(val)) return false;
            if (out.obj.find(key) != out.obj.end()) return false;  // duplicate key forbidden (§3.2)
            out.obj.emplace(std::move(key), std::move(val));
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (pos_ < s_.size() && s_[pos_] == '}') {
                ++pos_;
                return true;
            }
            return false;
        }
        return false;
    }
};

FitqKind parse_kind(const std::string& s) {
    if (s == "packed") return FitqKind::Packed;
    if (s == "plain8") return FitqKind::Plain8;
    if (s == "int8row") return FitqKind::Int8Row;
    if (s == "packedrow") return FitqKind::PackedRow;
    if (s == "exact") return FitqKind::Exact;
    if (s == "signs") return FitqKind::Signs;
    return FitqKind::Unknown;
}

}  // namespace

const FitqCodeSpec* fitq_code_spec(FitqCodeType type) noexcept {
    for (const auto& c : kFitqCodes) {
        if (c.type == type) return &c;
    }
    return nullptr;
}

const FitqCodeSpec* fitq_code_spec_by_name(const std::string& name) noexcept {
    for (const auto& c : kFitqCodes) {
        if (name == c.name) return &c;
    }
    return nullptr;
}

void fitq_decode_ring_cpu(const FitqCodeSpec& spec, const uint32_t* words, int nvals, uint8_t* q_out) {
    const int n_steps = nvals / spec.V;
    if (spec.f_bits) {
        const int64_t B_c = static_cast<int64_t>(n_steps) * spec.kS_c;
        const int W_c = static_cast<int>((B_c + 31) / 32);
        const uint32_t* wf = words + W_c;
        for (int t = 0; t < n_steps; ++t) {
            uint32_t x = window_cpu(words, B_c, static_cast<int64_t>(t + 1) * spec.kS_c, spec.L);
            uint32_t cv = spec.is_q2 ? coarse_q2_cpu(x, t) : coarse_q3_cpu(x, t);
            uint32_t fv = fine_word_cpu(wf, t, spec.f_bits);
            uint32_t r = spec.sc * cv + spec.delta * fv;
            for (int v = 0; v < 4; ++v) q_out[4 * t + v] = static_cast<uint8_t>(r >> (8 * v));
        }
        return;
    }
    const int64_t B = static_cast<int64_t>(n_steps) * spec.kS;
    for (int t = 0; t < n_steps; ++t) {
        uint32_t x = window_cpu(words, B, static_cast<int64_t>(t + 1) * spec.kS, spec.L);
        uint32_t r = word_syav_cpu(x, t);
        for (int v = 0; v < 4; ++v) q_out[4 * t + v] = static_cast<uint8_t>(r >> (8 * v));
    }
}

void fitq_decode_tile_cpu(const FitqCodeSpec& spec, const uint32_t* words, uint8_t q_out[256]) {
    fitq_decode_ring_cpu(spec, words, 256, q_out);
}

float fitq_packed_weight_cpu(const FitqCodeSpec& spec, uint8_t q, float unit, uint16_t s_row_f16) {
    float v = (static_cast<float>(q) - static_cast<float>(spec.centre256 / 256.0)) * unit;
    return v * f16_to_f32(s_row_f16);
}

void fitq_apply_hadamard_block_f64(double* vec, size_t n, size_t block_size) {
    if (block_size <= 1) return;
    const double inv_sqrt_b = 1.0 / std::sqrt(static_cast<double>(block_size));
    for (size_t base = 0; base < n; base += block_size) {
        for (size_t h = 1; h < block_size; h <<= 1) {
            for (size_t i = base; i < base + block_size; i += (h << 1)) {
                for (size_t j = i; j < i + h; ++j) {
                    double a = vec[j];
                    double b = vec[j + h];
                    vec[j] = a + b;
                    vec[j + h] = a - b;
                }
            }
        }
        for (size_t i = base; i < base + block_size; ++i) {
            vec[i] *= inv_sqrt_b;
        }
    }
}

// -------------------- FitqFile --------------------

Status FitqFile::open(const std::string& path) {
    close();
    Status st = reader_.open(path);
    if (!ok(st)) return st;
    if (reader_.file_size() < 16) return Status::FormatError;

    uint8_t preamble[16]{};
    st = reader_.read_at(0, preamble, 16);
    if (!ok(st)) return st;

    if (std::memcmp(preamble, "FITQ", 4) != 0) return Status::FormatError;
    uint32_t ver = 0;
    uint64_t hdr_len = 0;
    std::memcpy(&ver, preamble + 4, 4);
    std::memcpy(&hdr_len, preamble + 8, 8);
    if (ver != 1 || hdr_len == 0 || 16 + hdr_len > reader_.file_size() || ((16 + hdr_len) % 64) != 0) {
        return Status::FormatError;
    }

    std::string raw_hdr(hdr_len, '\0');
    st = reader_.read_at(16, raw_hdr.data(), hdr_len);
    if (!ok(st)) return st;

    // Strip trailing ASCII spaces (0x20)
    while (!raw_hdr.empty() && raw_hdr.back() == ' ') raw_hdr.pop_back();
    if (raw_hdr.empty() || raw_hdr.back() != '}') return Status::FormatError;

    JsonValue root;
    JsonParser parser(raw_hdr);
    if (!parser.parse(root) || root.type != JsonValue::Type::Object) return Status::FormatError;

    const JsonValue* fmt = root.get("format");
    const JsonValue* jver = root.get("version");
    const JsonValue* jtensors = root.get("tensors");
    if (!fmt || fmt->sval != "FITQ" || !jver || jver->ival != 1 || !jtensors ||
        jtensors->type != JsonValue::Type::Object) {
        return Status::FormatError;
    }

    version_ = ver;
    payload_offset_ = 16 + hdr_len;
    header_json_ = std::move(raw_hdr);

    for (const auto& kv : jtensors->obj) {
        const JsonValue& jrec = kv.second;
        if (jrec.type != JsonValue::Type::Object) continue;

        FitqTensorRecord rec;
        rec.name = kv.first;
        if (auto* v = jrec.get("kind")) rec.kind = parse_kind(v->sval);
        if (auto* v = jrec.get("layer")) rec.layer = static_cast<int32_t>(v->ival);
        if (auto* v = jrec.get("role")) rec.role = v->sval;
        if (auto* v = jrec.get("shape"); v && v->type == JsonValue::Type::Array) {
            for (const auto& d : v->arr) rec.shape.push_back(d.ival);
        }
        if (auto* v = jrec.get("parts"); v && v->type == JsonValue::Type::Object) {
            for (const auto& pk : v->obj) {
                if (pk.second.type == JsonValue::Type::Array && pk.second.arr.size() == 2) {
                    rec.parts[pk.first] = FitqPart{
                        static_cast<uint64_t>(pk.second.arr[0].ival),
                        static_cast<uint64_t>(pk.second.arr[1].ival),
                    };
                }
            }
        }
        if (auto* v = jrec.get("code")) {
            if (const FitqCodeSpec* sp = fitq_code_spec_by_name(v->sval)) rec.code = sp->type;
        }
        if (auto* v = jrec.get("unit")) rec.unit = static_cast<float>(v->dval);
        if (auto* v = jrec.get("rot_in")) rec.rot_in = static_cast<int32_t>(v->ival);
        if (auto* v = jrec.get("rot_out")) rec.rot_out = static_cast<int32_t>(v->ival);
        if (auto* v = jrec.get("sign_in"); v && v->type == JsonValue::Type::String) rec.sign_in = v->sval;
        if (auto* v = jrec.get("dtype"); v && v->type == JsonValue::Type::String) rec.dtype = v->sval;
        if (auto* v = jrec.get("block")) rec.block = static_cast<int32_t>(v->ival);

        tensors_.emplace(rec.name, std::move(rec));
    }

    return Status::Ok;
}

void FitqFile::close() {
    reader_.close();
    version_ = 0;
    payload_offset_ = 0;
    header_json_.clear();
    tensors_.clear();
}

const FitqTensorRecord* FitqFile::find_tensor(const std::string& name) const {
    auto it = tensors_.find(name);
    return it != tensors_.end() ? &it->second : nullptr;
}

Status FitqFile::read_part(const FitqTensorRecord& rec, const std::string& part_name, std::vector<uint8_t>& out) const {
    auto it = rec.parts.find(part_name);
    if (it == rec.parts.end()) return Status::NotFound;
    out.resize(static_cast<size_t>(it->second.nbytes));
    return reader_.read_at(payload_offset_ + it->second.offset, out.data(), out.size());
}

Status FitqFile::read_part_into(const FitqTensorRecord& rec, const std::string& part_name, void* dst_buf, size_t bytes) const {
    auto it = rec.parts.find(part_name);
    if (it == rec.parts.end()) return Status::NotFound;
    if (bytes < it->second.nbytes) return Status::InvalidArg;
    return reader_.read_at(payload_offset_ + it->second.offset, dst_buf, static_cast<size_t>(it->second.nbytes));
}

Status FitqFile::decode_packed_rotated_f32(const FitqTensorRecord& rec, std::vector<float>& out) const {
    if (rec.kind != FitqKind::Packed || rec.shape.size() != 2) return Status::InvalidArg;
    const FitqCodeSpec* spec = fitq_code_spec(rec.code);
    if (!spec) return Status::Unsupported;

    const int64_t N = rec.shape[0];
    const int64_t K = rec.shape[1];
    if (N <= 0 || K <= 0 || (N % 16) != 0 || (K % 16) != 0) return Status::ShapeError;

    std::vector<uint8_t> streams_raw, srow_raw;
    Status st = read_part(rec, "streams", streams_raw);
    if (!ok(st)) return st;
    st = read_part(rec, "s_row", srow_raw);
    if (!ok(st)) return st;

    const auto* streams_u32 = reinterpret_cast<const uint32_t*>(streams_raw.data());
    const auto* s_row = reinterpret_cast<const uint16_t*>(srow_raw.data());

    out.assign(static_cast<size_t>(N * K), 0.0f);
    const int64_t tiles_n = N / 16;
    const int64_t tiles_k = K / 16;
    uint8_t q_tile[256];

    for (int64_t ti = 0; ti < tiles_n; ++ti) {
        for (int64_t tj = 0; tj < tiles_k; ++tj) {
            const uint32_t* tile_words = streams_u32 + (ti * tiles_k + tj) * spec->W;
            fitq_decode_tile_cpu(*spec, tile_words, q_tile);
            for (int r = 0; r < 16; ++r) {
                const int64_t row = ti * 16 + r;
                const uint16_t sr = s_row[row];
                for (int c = 0; c < 16; ++c) {
                    const int64_t col = tj * 16 + c;
                    out[static_cast<size_t>(row * K + col)] =
                        fitq_packed_weight_cpu(*spec, q_tile[r * 16 + c], rec.unit, sr);
                }
            }
        }
    }
    return Status::Ok;
}

}  // namespace streamwork
