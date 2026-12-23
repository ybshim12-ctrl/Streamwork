#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "streamwork/runtime.hpp"
#include "streamwork/types.hpp"

namespace streamwork {

struct SafetensorRecord {
    std::string name;
    std::string dtype_str;
    DType dtype = DType::Invalid;
    std::vector<int64_t> shape;
    uint64_t data_offset = 0;  // relative to payload start (8 + header_len)
    uint64_t nbytes = 0;
};

class SafetensorsFile {
public:
    SafetensorsFile() = default;
    ~SafetensorsFile() = default;

    Status open(const std::string& path);
    void close();

    uint64_t file_size() const { return reader_.file_size(); }
    uint64_t payload_offset() const { return payload_offset_; }
    const std::string& path() const { return path_; }
    const std::unordered_map<std::string, SafetensorRecord>& tensors() const { return tensors_; }
    const SafetensorRecord* find_tensor(const std::string& name) const;

    Status read_tensor(const SafetensorRecord& rec, std::vector<uint8_t>& out) const;
    Status read_tensor_into(const SafetensorRecord& rec, void* dst_buf, size_t bytes) const;

private:
    DirectIOReader reader_;
    std::string path_;
    uint64_t payload_offset_ = 0;
    std::unordered_map<std::string, SafetensorRecord> tensors_;
};

}  // namespace streamwork
