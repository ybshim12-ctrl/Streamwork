#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace streamwork {

enum class Status : int32_t {
    Ok          =  0,
    InvalidArg  = -1,
    ShapeError  = -2,
    DTypeError  = -3,
    OutOfMemory = -4,
    DeviceError = -5,
    IoError     = -6,
    FormatError = -7,
    NotFound    = -8,
    Unsupported = -9,
};

inline bool ok(Status s) noexcept { return s == Status::Ok; }

enum class DType : uint8_t {
    Invalid = 0,
    F32,
    F16,
    BF16,
    F8_E4M3,
    F8_E5M2,
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
    Bool,
};

inline float f16_to_f32(uint16_t h) noexcept {
    uint32_t s = static_cast<uint32_t>(h >> 15) << 31;
    uint32_t e = (h >> 10) & 31u;
    uint32_t m = h & 1023u;
    uint32_t f = 0;
    if (e == 31u) {
        f = s | 0x7F800000u | (m << 13);
    } else if (e != 0u) {
        f = s | ((e + 112u) << 23) | (m << 13);
    } else if (m == 0u) {
        f = s;
    } else {
        e = 113u;
        while ((m & 1024u) == 0u) {
            m <<= 1;
            --e;
        }
        f = s | (e << 23) | ((m & 1023u) << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

inline uint16_t f32_to_bf16(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

inline float bf16_to_f32(uint16_t h) noexcept {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

}  // namespace streamwork
