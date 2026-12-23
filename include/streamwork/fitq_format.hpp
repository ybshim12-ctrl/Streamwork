#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "streamwork/runtime.hpp"
#include "streamwork/types.hpp"

namespace streamwork {

// FITQ v1.0 seven unified trellis code types (FORMAT.md §6.1)
enum class FitqCodeType : uint8_t {
    Unknown = 0,
    T2      = 1,  // 2.0 bpw, SyAv, L=32, kS=8,  W=16
    T2P5    = 2,  // 2.5 bpw, SyAv, L=32, kS=10, W=20
    T3      = 3,  // 3.0 bpw, SyAv, L=32, kS=12, W=24
    T3P5    = 4,  // 3.5 bpw, Q2 split-trellis, L=24, kS=14 (6+8),  W=28 (12+16)
    T4      = 5,  // 4.0 bpw, Q3 split-trellis, L=32, kS=16 (8+8),  W=32 (16+16)
    T5      = 6,  // 5.0 bpw, Q3 split-trellis, L=32, kS=20 (8+12), W=40 (16+24)
    T6      = 7,  // 6.0 bpw, Q3 split-trellis, L=32, kS=24 (8+16), W=48 (16+32)
};

struct FitqCodeSpec {
    FitqCodeType type;
    const char*  name;
    int          V;          // always 4
    int          L;          // state window width (24 or 32)
    int          kS;         // total bits per 4-weight step
    int          W;          // u32 words per 16x16 tile (256 values)
    int32_t      centre256;  // centre c = centre256 / 256.0
    int          kS_c;       // coarse bits/step (0 for monolithic SyAv)
    int          f_bits;     // fine bits/weight (0 for monolithic SyAv)
    int          is_q2;      // 1 for Q2 (t3p5), 0 for Q3 (t4, t5, t6)
    uint32_t     sc;         // coarse scale multiplier
    uint32_t     delta;      // fine scale multiplier
};

const FitqCodeSpec* fitq_code_spec(FitqCodeType type) noexcept;
const FitqCodeSpec* fitq_code_spec_by_name(const std::string& name) noexcept;

enum class FitqKind : uint8_t {
    Unknown = 0,
    Packed,
    Plain8,
    Int8Row,
    PackedRow,
    Exact,
    Signs,
};

struct FitqPart {
    uint64_t offset = 0;  // relative to payload start (16 + header_len)
    uint64_t nbytes = 0;
};

struct FitqTensorRecord {
    std::string name;
    FitqKind    kind = FitqKind::Unknown;
    int32_t     layer = -1;
    std::string role;
    std::vector<int64_t> shape;
    std::unordered_map<std::string, FitqPart> parts;

    // Kind-specific fields
    FitqCodeType code = FitqCodeType::Unknown;
    float        unit = 0.0f;
    int32_t      rot_in = 1;
    int32_t      rot_out = 1;
    std::string  sign_in;
    std::string  dtype;     // for Exact
    int32_t      block = 1; // for Signs
};

// Reference CPU decoders matching FORMAT.md §6.6 bit-for-bit
void fitq_decode_ring_cpu(const FitqCodeSpec& spec, const uint32_t* words, int nvals, uint8_t* q_out);
void fitq_decode_tile_cpu(const FitqCodeSpec& spec, const uint32_t* words, uint8_t q_out[256]);
float fitq_packed_weight_cpu(const FitqCodeSpec& spec, uint8_t q, float unit, uint16_t s_row_f16);
void fitq_apply_hadamard_block_f64(double* vec, size_t n, size_t block_size);

// Standalone FITQ Container v1 reader backed by DirectIOReader
class FitqFile {
public:
    FitqFile() = default;
    ~FitqFile() = default;

    Status open(const std::string& path);
    void close();

    uint32_t version() const { return version_; }
    uint64_t payload_offset() const { return payload_offset_; }
    const std::string& header_json() const { return header_json_; }
    const std::unordered_map<std::string, FitqTensorRecord>& tensors() const { return tensors_; }
    const FitqTensorRecord* find_tensor(const std::string& name) const;

    // Reads a named part of a tensor record into dst_buf
    Status read_part(const FitqTensorRecord& rec, const std::string& part_name, std::vector<uint8_t>& out) const;
    Status read_part_into(const FitqTensorRecord& rec, const std::string& part_name, void* dst_buf, size_t bytes) const;

    // Convenience CPU reference decode for packed matrix -> rotated basis FP32 [N, K]
    Status decode_packed_rotated_f32(const FitqTensorRecord& rec, std::vector<float>& out) const;

private:
    DirectIOReader reader_;
    uint32_t version_ = 0;
    uint64_t payload_offset_ = 0;
    std::string header_json_;
    std::unordered_map<std::string, FitqTensorRecord> tensors_;
};

}  // namespace streamwork
