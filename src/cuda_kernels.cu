#include "streamwork/kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <mutex>

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace streamwork {

namespace {

// -------------------- Pre-allocated Workspaces (Zero Hot-Path Allocations) --------------------

struct AllReduceStagingRing {
    static constexpr int kSlots = 4;
    static constexpr size_t kDefaultSlotBytes = 4ULL * 1024ULL * 1024ULL;

    std::mutex mu;
    void* slots[kSlots] = {nullptr, nullptr, nullptr, nullptr};
    cudaEvent_t done_events[kSlots] = {nullptr, nullptr, nullptr, nullptr};
    size_t slot_bytes = 0;
    int next_slot = 0;

    bool ensure(size_t required_bytes) {
        std::lock_guard<std::mutex> lk(mu);
        if (slot_bytes >= required_bytes && slots[0] != nullptr) return true;
        size_t target = std::max(required_bytes, kDefaultSlotBytes);
        release_locked();
        for (int i = 0; i < kSlots; ++i) {
            if (cudaMalloc(&slots[i], target) != cudaSuccess ||
                cudaEventCreateWithFlags(&done_events[i], cudaEventDisableTiming) != cudaSuccess) {
                release_locked();
                return false;
            }
        }
        slot_bytes = target;
        next_slot = 0;
        return true;
    }

    int acquire_slot(size_t required_bytes, cudaStream_t stream, void** out_ptr, cudaEvent_t* out_ev) {
        std::lock_guard<std::mutex> lk(mu);
        if (slot_bytes < required_bytes || !slots[0]) {
            size_t target = std::max(required_bytes, kDefaultSlotBytes);
            release_locked();
            for (int i = 0; i < kSlots; ++i) {
                if (cudaMalloc(&slots[i], target) != cudaSuccess ||
                    cudaEventCreateWithFlags(&done_events[i], cudaEventDisableTiming) != cudaSuccess) {
                    release_locked();
                    return -1;
                }
            }
            slot_bytes = target;
            next_slot = 0;
        }
        int idx = next_slot;
        next_slot = (next_slot + 1) % kSlots;
        cudaStreamWaitEvent(stream, done_events[idx], 0);
        *out_ptr = slots[idx];
        *out_ev = done_events[idx];
        return idx;
    }

    void release() {
        std::lock_guard<std::mutex> lk(mu);
        release_locked();
    }

private:
    void release_locked() {
        for (int i = 0; i < kSlots; ++i) {
            if (done_events[i]) { cudaEventDestroy(done_events[i]); done_events[i] = nullptr; }
            if (slots[i]) { cudaFree(slots[i]); slots[i] = nullptr; }
        }
        slot_bytes = 0;
        next_slot = 0;
    }
};

struct DeviceWorkspace {
    std::mutex mu;
    void* buf = nullptr;
    size_t cap = 0;

    void* ensure(size_t bytes, size_t min_alloc = 16ULL * 1024ULL * 1024ULL) {
        std::lock_guard<std::mutex> lk(mu);
        if (cap >= bytes && buf != nullptr) return buf;
        if (buf) { cudaFree(buf); buf = nullptr; cap = 0; }
        size_t alloc_bytes = std::max(bytes, min_alloc);
        if (cudaMalloc(&buf, alloc_bytes) != cudaSuccess) return nullptr;
        cap = alloc_bytes;
        return buf;
    }

    void release() {
        std::lock_guard<std::mutex> lk(mu);
        if (buf) { cudaFree(buf); buf = nullptr; cap = 0; }
    }
};

AllReduceStagingRing g_ar_ring;
DeviceWorkspace g_weight_ws;
DeviceWorkspace g_act_ws;

cublasStatus_t run_cublaslt_gemm_bf16(const void* a_dev,
                                      const void* b_dev,
                                      void* y_dev,
                                      int64_t M,
                                      int64_t N,
                                      int64_t K,
                                      cudaStream_t stream) {
    static thread_local cublasLtHandle_t lt_handle = nullptr;
    if (!lt_handle) {
        cublasStatus_t cst = cublasLtCreate(&lt_handle);
        if (cst != CUBLAS_STATUS_SUCCESS) return cst;
    }

    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr, b_desc = nullptr, c_desc = nullptr;
    cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasOperation_t trans_t = CUBLAS_OP_T;
    cublasOperation_t trans_n = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_t, sizeof(trans_t));
    cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_n, sizeof(trans_n));

    cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_16BF, K, N, K);
    cublasLtMatrixLayoutCreate(&b_desc, CUDA_R_16BF, K, M, K);
    cublasLtMatrixLayoutCreate(&c_desc, CUDA_R_16BF, N, M, N);

    const float alpha = 1.0f;
    const float beta = 0.0f;
    cublasStatus_t st = cublasLtMatmul(
        lt_handle, op_desc, &alpha,
        b_dev, a_desc,
        a_dev, b_desc,
        &beta,
        y_dev, c_desc,
        y_dev, c_desc,
        nullptr, nullptr, 0,
        stream);

    cublasLtMatrixLayoutDestroy(a_desc);
    cublasLtMatrixLayoutDestroy(b_desc);
    cublasLtMatrixLayoutDestroy(c_desc);
    cublasLtMatmulDescDestroy(op_desc);
    return st;
}

// -------------------- Device Reduction Helpers --------------------

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val) {
    __shared__ float shared[32];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) shared[wid] = val;
    __syncthreads();
    val = (threadIdx.x < (blockDim.x + 31) / 32) ? shared[lane] : 0.0f;
    if (wid == 0) val = warp_reduce_sum(val);
    return val;
}

// -------------------- FITQ v1.0 Device Decoder Primitives (FORMAT.md §6) --------------------

__device__ __forceinline__ uint32_t fitq_extract_window(const uint32_t* w, int B, int e, int L) {
    // Fast word-level circular MSB-first bit extraction matching FORMAT.md §6.1 bit-for-bit.
    // B is always a multiple of 32 for 256-value 16x16 tiles (W_c * 32 == B).
    int start = e - L;
    if (start < 0) start += B;
    int word_idx = start >> 5;
    int bit_off = start & 31;
    int num_words = B >> 5;

    uint32_t hi = w[word_idx];
    uint32_t val;
    if (bit_off == 0) {
        val = hi;
    } else {
        uint32_t lo = w[(word_idx + 1 == num_words) ? 0 : (word_idx + 1)];
        val = __funnelshift_l(lo, hi, bit_off);
    }
    return (L == 32) ? val : (val >> (32 - L));
}

__device__ __forceinline__ uint32_t fitq_word_syav(uint32_t x, int t) {
    constexpr uint32_t K[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
    uint32_t r1 = x * K[t & 3];
    return (r1 & 0x87878787u) * 0x11u + r1;
}

__device__ __forceinline__ uint32_t fitq_coarse_q2(uint32_t x, int t) {
    constexpr uint32_t K0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
    uint32_t A = x * K0[t & 3];
    return (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
}

__device__ __forceinline__ uint32_t fitq_coarse_q3(uint32_t x, int t) {
    constexpr uint32_t K0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
    constexpr uint32_t K1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};
    uint32_t A = x * K0[t & 3];
    uint32_t B = x * K1[t & 3];
    return (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
}

__device__ __forceinline__ uint32_t fitq_fine_word_dev(const uint32_t* wf, int t, int f_bits) {
    if (f_bits == 2) return (wf[t >> 2] >> (2 * (t & 3))) & 0x03030303u;
    if (f_bits == 3) {
        int g = t >> 3;
        int s = t & 7;
        uint32_t u0 = wf[3 * g + 0];
        uint32_t u1 = wf[3 * g + 1];
        uint32_t u2 = wf[3 * g + 2];
        switch (s) {
            case 0: return u0 & 0x07070707u;
            case 1: return (u0 >> 3) & 0x07070707u;
            case 2: return u1 & 0x07070707u;
            case 3: return (u1 >> 3) & 0x07070707u;
            case 4: return u2 & 0x07070707u;
            case 5: return (u2 >> 3) & 0x07070707u;
            case 6: return ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
            default: return ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
        }
    }
    if (f_bits == 4) {
        uint32_t u = wf[t >> 1];
        return (t & 1) ? ((u >> 4) & 0x0F0F0F0Fu) : (u & 0x0F0F0F0Fu);
    }
    return 0u;
}

struct DevCodeParams {
    int L, kS, W, kS_c, f_bits, is_q2;
    uint32_t sc, delta;
    float centre;
};

__device__ __forceinline__ uint32_t fitq_decode_step_u32(const DevCodeParams& p,
                                                         const uint32_t* tile_w,
                                                         int t) {
    if (p.f_bits > 0) {
        const int B_c = 64 * p.kS_c;
        const int W_c = B_c >> 5;
        uint32_t x = fitq_extract_window(tile_w, B_c, (t + 1) * p.kS_c, p.L);
        uint32_t cv = p.is_q2 ? fitq_coarse_q2(x, t) : fitq_coarse_q3(x, t);
        uint32_t fv = fitq_fine_word_dev(tile_w + W_c, t, p.f_bits);
        return p.sc * cv + p.delta * fv;
    } else {
        const int B = 64 * p.kS;
        uint32_t x = fitq_extract_window(tile_w, B, (t + 1) * p.kS, p.L);
        return fitq_word_syav(x, t);
    }
}

__global__ void fitq_decode_tiles_u8_kernel(DevCodeParams p,
                                            const uint32_t* __restrict__ streams,
                                            uint8_t* __restrict__ q_out,
                                            int tiles_n,
                                            int tiles_k,
                                            int K) {
    // 1 block = 1 tile (64 threads, 1 step = 4 weights per thread)
    const int tile_idx = blockIdx.x;
    const int total_tiles = tiles_n * tiles_k;
    if (tile_idx >= total_tiles) return;

    const int ti = tile_idx / tiles_k;
    const int tj = tile_idx - ti * tiles_k;
    const int t = threadIdx.x;  // 0..63

    const uint32_t* tile_w = streams + static_cast<size_t>(tile_idx) * p.W;
    uint32_t r = fitq_decode_step_u32(p, tile_w, t);

    const int local_r = t >> 2;         // 0..15
    const int local_c4 = (t & 3) << 2;  // 0, 4, 8, 12
    const int row = ti * 16 + local_r;
    const int col = tj * 16 + local_c4;

    uint8_t* dst = q_out + static_cast<size_t>(row) * K + col;
    dst[0] = static_cast<uint8_t>(r & 0xFFu);
    dst[1] = static_cast<uint8_t>((r >> 8) & 0xFFu);
    dst[2] = static_cast<uint8_t>((r >> 16) & 0xFFu);
    dst[3] = static_cast<uint8_t>((r >> 24) & 0xFFu);
}

__global__ void fitq_dequant_to_bf16_kernel(DevCodeParams p,
                                            const uint32_t* __restrict__ streams,
                                            const uint16_t* __restrict__ s_row_f16,
                                            __nv_bfloat16* __restrict__ w_out,
                                            int tiles_n,
                                            int tiles_k,
                                            int K,
                                            float unit) {
    const int tile_idx = blockIdx.x;
    const int total_tiles = tiles_n * tiles_k;
    if (tile_idx >= total_tiles) return;

    const int ti = tile_idx / tiles_k;
    const int tj = tile_idx - ti * tiles_k;
    const int t = threadIdx.x;  // 0..63

    const uint32_t* tile_w = streams + static_cast<size_t>(tile_idx) * p.W;
    uint32_t r = fitq_decode_step_u32(p, tile_w, t);

    const int local_r = t >> 2;
    const int local_c4 = (t & 3) << 2;
    const int row = ti * 16 + local_r;
    const int col = tj * 16 + local_c4;

    __half h_sr = *reinterpret_cast<const __half*>(&s_row_f16[row]);
    const float s_row = __half2float(h_sr);

    __nv_bfloat16* dst = w_out + static_cast<size_t>(row) * K + col;
    #pragma unroll
    for (int v = 0; v < 4; ++v) {
        float q = static_cast<float>((r >> (8 * v)) & 0xFFu);
        float w_val = ((q - p.centre) * unit) * s_row;
        dst[v] = __float2bfloat16(w_val);
    }
}

// Fused on-the-fly FITQ decode GEMV for M <= 8 (zero W_tilde VRAM materialization!)
// Grid: (tiles_n, M), Block: 256 threads (16 rows x 16 threads per row)
__global__ void fitq_fused_gemv_bf16_kernel(DevCodeParams p,
                                            const __nv_bfloat16* __restrict__ x_rot,
                                            const uint32_t* __restrict__ streams,
                                            const uint16_t* __restrict__ s_row_f16,
                                            __nv_bfloat16* __restrict__ y_out,
                                            int M,
                                            int N,
                                            int K,
                                            float unit) {
    const int ti = blockIdx.x;  // tile row index (16 output rows)
    const int m = blockIdx.y;
    if (m >= M) return;

    const int local_r = threadIdx.y;  // 0..15
    const int lane_k = threadIdx.x;   // 0..15 (handles tiles along K)
    const int row = ti * 16 + local_r;
    if (row >= N) return;

    const int tiles_k = K >> 4;
    const __nv_bfloat16* x_row = x_rot + static_cast<size_t>(m) * K;
    float acc = 0.0f;

    for (int tj = lane_k; tj < tiles_k; tj += 16) {
        const uint32_t* tile_w = streams + (static_cast<size_t>(ti) * tiles_k + tj) * p.W;
        const int base_col = tj << 4;
        #pragma unroll
        for (int s4 = 0; s4 < 4; ++s4) {
            const int step = local_r * 4 + s4;
            uint32_t r = fitq_decode_step_u32(p, tile_w, step);
            const int c0 = base_col + (s4 << 2);
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                float q = static_cast<float>((r >> (8 * v)) & 0xFFu);
                float w_unscaled = (q - p.centre) * unit;
                acc += __bfloat162float(x_row[c0 + v]) * w_unscaled;
            }
        }
    }

    // Reduce across 16 threads in threadIdx.x (half-warp reduction)
    for (int offset = 8; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, offset, 16);
    }

    if (lane_k == 0) {
        __half h_sr = *reinterpret_cast<const __half*>(&s_row_f16[row]);
        y_out[static_cast<size_t>(m) * N + row] = __float2bfloat16(acc * __half2float(h_sr));
    }
}

// Block-Hadamard FWHT + Sign Rotation on BF16 rows [M, D]
// Supports block_size power-of-two from 2 up to 4096.
__global__ void fitq_hadamard_bf16_kernel(const __nv_bfloat16* __restrict__ x,
                                          const uint32_t* __restrict__ sign_bits,
                                          __nv_bfloat16* __restrict__ out,
                                          int D,
                                          int block_size,
                                          bool inverse) {
    extern __shared__ float smem[];  // block_size floats
    const int row = blockIdx.y;
    const int blk = blockIdx.x;
    const int base = blk * block_size;
    const __nv_bfloat16* x_row = x + static_cast<size_t>(row) * D + base;
    __nv_bfloat16* out_row = out + static_cast<size_t>(row) * D + base;

    for (int i = threadIdx.x; i < block_size; i += blockDim.x) {
        float v = __bfloat162float(x_row[i]);
        if (!inverse && sign_bits) {
            int gidx = base + i;
            if ((sign_bits[gidx >> 5] >> (gidx & 31)) & 1u) v = -v;
        }
        smem[i] = v;
    }
    __syncthreads();

    for (int h = 1; h < block_size; h <<= 1) {
        const int half_pairs = block_size >> 1;
        for (int p = threadIdx.x; p < half_pairs; p += blockDim.x) {
            int grp = p / h;
            int off = p - grp * h;
            int idx0 = grp * (h << 1) + off;
            int idx1 = idx0 + h;
            float a = smem[idx0];
            float b = smem[idx1];
            smem[idx0] = a + b;
            smem[idx1] = a - b;
        }
        __syncthreads();
    }

    const float inv_sqrt_b = rsqrtf(static_cast<float>(block_size));
    for (int i = threadIdx.x; i < block_size; i += blockDim.x) {
        float v = smem[i] * inv_sqrt_b;
        if (inverse && sign_bits) {
            int gidx = base + i;
            if ((sign_bits[gidx >> 5] >> (gidx & 31)) & 1u) v = -v;
        }
        out_row[i] = __float2bfloat16(v);
    }
}

// -------------------- Core Transformer Kernels --------------------

__global__ void rmsnorm_bf16_kernel(const __nv_bfloat16* __restrict__ x,
                                    const __nv_bfloat16* __restrict__ weight,
                                    __nv_bfloat16* __restrict__ out,
                                    int hidden_dim,
                                    float eps,
                                    float wadd,
                                    float mult) {
    const int row = blockIdx.x;
    const __nv_bfloat16* x_row = x + static_cast<size_t>(row) * hidden_dim;
    __nv_bfloat16* out_row = out + static_cast<size_t>(row) * hidden_dim;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < hidden_dim; i += blockDim.x) {
        float v = __bfloat162float(x_row[i]);
        sum_sq += v * v;
    }
    sum_sq = block_reduce_sum(sum_sq);
    __shared__ float inv_rms;
    if (threadIdx.x == 0) inv_rms = rsqrtf(sum_sq / static_cast<float>(hidden_dim) + eps);
    __syncthreads();

    const float scale = inv_rms * mult;
    for (int i = threadIdx.x; i < hidden_dim; i += blockDim.x) {
        float g = weight ? (__bfloat162float(weight[i]) + wadd) : 1.0f;
        out_row[i] = __float2bfloat16(__bfloat162float(x_row[i]) * scale * g);
    }
}

__global__ void silu_mul_bf16_kernel(const __nv_bfloat16* __restrict__ gate_up,
                                     __nv_bfloat16* __restrict__ out,
                                     int64_t rows,
                                     int64_t n) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= rows * n) return;
    const int64_t r = idx / n;
    const int64_t c = idx - r * n;
    const __nv_bfloat16* row_in = gate_up + r * (2 * n);
    float g = __bfloat162float(row_in[c]);
    float u = __bfloat162float(row_in[n + c]);
    out[idx] = __float2bfloat16((g / (1.0f + __expf(-g))) * u);
}

__global__ void rope_neox_bf16_kernel(__nv_bfloat16* __restrict__ qkv,
                                      const int32_t* __restrict__ positions,
                                      int row_stride_elems,
                                      int head_dim,
                                      int rotary_dim,
                                      float theta,
                                      float pos_scale) {
    const int token_idx = blockIdx.x;
    const int head_idx = blockIdx.y;
    const int half = rotary_dim >> 1;
    const int i = threadIdx.x;
    if (i >= half) return;

    const float pos = static_cast<float>(positions[token_idx]) * pos_scale;
    const float freq = 1.0f / powf(theta, (2.0f * static_cast<float>(i)) / static_cast<float>(rotary_dim));
    float s, c;
    __sincosf(pos * freq, &s, &c);

    __nv_bfloat16* base = qkv + static_cast<size_t>(token_idx) * row_stride_elems +
                          static_cast<size_t>(head_idx) * head_dim;
    float x0 = __bfloat162float(base[i]);
    float x1 = __bfloat162float(base[i + half]);
    base[i] = __float2bfloat16(x0 * c - x1 * s);
    base[i + half] = __float2bfloat16(x0 * s + x1 * c);
}

__global__ void gqa_decode_paged_kv_kernel(const __nv_bfloat16* __restrict__ q,
                                           const __nv_bfloat16* __restrict__ k_blocks,
                                           const __nv_bfloat16* __restrict__ v_blocks,
                                           __nv_bfloat16* __restrict__ out,
                                           int n_heads,
                                           int n_kv_heads,
                                           int head_dim,
                                           int num_selected_tokens,
                                           float attn_scale) {
    const int head = blockIdx.x;
    const int kv_head = head / (n_heads / n_kv_heads);

    extern __shared__ float smem[];
    const __nv_bfloat16* q_vec = q + static_cast<size_t>(head) * head_dim;

    for (int t = threadIdx.x; t < num_selected_tokens; t += blockDim.x) {
        const __nv_bfloat16* k_vec =
            k_blocks + (static_cast<size_t>(t) * n_kv_heads + kv_head) * head_dim;
        float dot = 0.0f;
        for (int d = 0; d < head_dim; ++d) {
            dot += __bfloat162float(q_vec[d]) * __bfloat162float(k_vec[d]);
        }
        smem[t] = dot * attn_scale;
    }
    __syncthreads();

    __shared__ float s_max;
    if (threadIdx.x == 0) {
        float m = -1e30f;
        for (int t = 0; t < num_selected_tokens; ++t) m = fmaxf(m, smem[t]);
        s_max = m;
    }
    __syncthreads();

    float sum_exp = 0.0f;
    for (int t = threadIdx.x; t < num_selected_tokens; t += blockDim.x) {
        float e = __expf(smem[t] - s_max);
        smem[t] = e;
        sum_exp += e;
    }
    sum_exp = block_reduce_sum(sum_exp);
    __shared__ float s_inv_sum;
    if (threadIdx.x == 0) s_inv_sum = 1.0f / (sum_exp + 1e-12f);
    __syncthreads();

    __nv_bfloat16* out_vec = out + static_cast<size_t>(head) * head_dim;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int t = 0; t < num_selected_tokens; ++t) {
            const __nv_bfloat16* v_vec =
                v_blocks + (static_cast<size_t>(t) * n_kv_heads + kv_head) * head_dim;
            acc += (smem[t] * s_inv_sum) * __bfloat162float(v_vec[d]);
        }
        out_vec[d] = __float2bfloat16(acc);
    }
}

__global__ void tp_allreduce_p2p_bf16_kernel(__nv_bfloat16* __restrict__ local_buf,
                                             const __nv_bfloat16* __restrict__ peer_buf,
                                             int64_t n) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float sum = __bfloat162float(local_buf[idx]) + __bfloat162float(peer_buf[idx]);
    local_buf[idx] = __float2bfloat16(sum);
}

// -------------------- Inference Loop Kernels --------------------

__global__ void embed_lookup_int8row_bf16_kernel(const int32_t* __restrict__ token_ids,
                                                 const uint8_t* __restrict__ u8_table,
                                                 const uint16_t* __restrict__ scale_f16,
                                                 __nv_bfloat16* __restrict__ out,
                                                 int64_t M,
                                                 int64_t dim,
                                                 int64_t vocab_size) {
    const int64_t m = blockIdx.y;
    const int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (m >= M || c >= dim) return;
    int32_t tok = token_ids[m];
    if (tok < 0 || tok >= vocab_size) {
        out[m * dim + c] = __float2bfloat16(0.0f);
        return;
    }
    __half hs = *reinterpret_cast<const __half*>(&scale_f16[tok]);
    float sc = __half2float(hs);
    float q = static_cast<float>(static_cast<int>(u8_table[static_cast<size_t>(tok) * dim + c]) - 128);
    out[m * dim + c] = __float2bfloat16(sc * q);
}

__global__ void embed_lookup_bf16_kernel(const int32_t* __restrict__ token_ids,
                                         const __nv_bfloat16* __restrict__ wte,
                                         __nv_bfloat16* __restrict__ out,
                                         int64_t M,
                                         int64_t dim,
                                         int64_t vocab_size) {
    const int64_t m = blockIdx.y;
    const int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (m >= M || c >= dim) return;
    int32_t tok = token_ids[m];
    out[m * dim + c] = (tok >= 0 && tok < vocab_size)
                           ? wte[static_cast<size_t>(tok) * dim + c]
                           : __float2bfloat16(0.0f);
}

__global__ void add_bf16_kernel(const __nv_bfloat16* __restrict__ a,
                                const __nv_bfloat16* __restrict__ b,
                                __nv_bfloat16* __restrict__ out,
                                int64_t n) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    out[idx] = __float2bfloat16(__bfloat162float(a[idx]) + __bfloat162float(b[idx]));
}

__global__ void kv_store_bf16_kernel(const __nv_bfloat16* __restrict__ k_in,
                                     const __nv_bfloat16* __restrict__ v_in,
                                     const int32_t* __restrict__ positions,
                                     __nv_bfloat16* __restrict__ k_cache,
                                     __nv_bfloat16* __restrict__ v_cache,
                                     int64_t M,
                                     int64_t kv_stride,
                                     int64_t max_seq_len) {
    const int64_t m = blockIdx.y;
    const int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (m >= M || c >= kv_stride) return;
    int32_t pos = positions[m];
    if (pos < 0 || pos >= max_seq_len) return;
    k_cache[static_cast<size_t>(pos) * kv_stride + c] = k_in[static_cast<size_t>(m) * kv_stride + c];
    v_cache[static_cast<size_t>(pos) * kv_stride + c] = v_in[static_cast<size_t>(m) * kv_stride + c];
}

__global__ void gqa_causal_bf16_kernel(const __nv_bfloat16* __restrict__ q,
                                       const __nv_bfloat16* __restrict__ k_cache,
                                       const __nv_bfloat16* __restrict__ v_cache,
                                       const int32_t* __restrict__ q_positions,
                                       __nv_bfloat16* __restrict__ out,
                                       int n_heads,
                                       int n_kv_heads,
                                       int head_dim,
                                       int kv_len,
                                       float attn_scale) {
    const int head = blockIdx.x;
    const int m = blockIdx.y;
    const int kv_head = head / (n_heads / n_kv_heads);
    const int q_pos = q_positions[m];
    const int limit = (q_pos + 1 < kv_len) ? (q_pos + 1) : kv_len;

    extern __shared__ float smem[];  // size: kv_len
    const __nv_bfloat16* q_vec = q + (static_cast<size_t>(m) * n_heads + head) * head_dim;

    for (int t = threadIdx.x; t < limit; t += blockDim.x) {
        const __nv_bfloat16* k_vec =
            k_cache + (static_cast<size_t>(t) * n_kv_heads + kv_head) * head_dim;
        float dot = 0.0f;
        for (int d = 0; d < head_dim; ++d) {
            dot += __bfloat162float(q_vec[d]) * __bfloat162float(k_vec[d]);
        }
        smem[t] = dot * attn_scale;
    }
    __syncthreads();

    __shared__ float s_max;
    if (threadIdx.x == 0) {
        float mx = -1e30f;
        for (int t = 0; t < limit; ++t) mx = fmaxf(mx, smem[t]);
        s_max = mx;
    }
    __syncthreads();

    float sum_exp = 0.0f;
    for (int t = threadIdx.x; t < limit; t += blockDim.x) {
        float e = __expf(smem[t] - s_max);
        smem[t] = e;
        sum_exp += e;
    }
    sum_exp = block_reduce_sum(sum_exp);
    __shared__ float s_inv_sum;
    if (threadIdx.x == 0) s_inv_sum = 1.0f / (sum_exp + 1e-12f);
    __syncthreads();

    __nv_bfloat16* out_vec = out + (static_cast<size_t>(m) * n_heads + head) * head_dim;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int t = 0; t < limit; ++t) {
            const __nv_bfloat16* v_vec =
                v_cache + (static_cast<size_t>(t) * n_kv_heads + kv_head) * head_dim;
            acc += (smem[t] * s_inv_sum) * __bfloat162float(v_vec[d]);
        }
        out_vec[d] = __float2bfloat16(acc);
    }
}

__global__ void argmax_bf16_kernel(const __nv_bfloat16* __restrict__ logits,
                                   int32_t* __restrict__ out_id,
                                   int64_t vocab_size) {
    __shared__ float s_val[256];
    __shared__ int32_t s_idx[256];

    float best_v = -1e30f;
    int32_t best_i = 0;
    for (int64_t i = threadIdx.x; i < vocab_size; i += blockDim.x) {
        float v = __bfloat162float(logits[i]);
        if (v > best_v || (v == best_v && static_cast<int32_t>(i) < best_i)) {
            best_v = v;
            best_i = static_cast<int32_t>(i);
        }
    }
    s_val[threadIdx.x] = best_v;
    s_idx[threadIdx.x] = best_i;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            float rv = s_val[threadIdx.x + stride];
            int32_t ri = s_idx[threadIdx.x + stride];
            if (rv > s_val[threadIdx.x] || (rv == s_val[threadIdx.x] && ri < s_idx[threadIdx.x])) {
                s_val[threadIdx.x] = rv;
                s_idx[threadIdx.x] = ri;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) *out_id = s_idx[0];
}

__global__ void silu_mul_split_bf16_kernel(const __nv_bfloat16* __restrict__ gate,
                                           const __nv_bfloat16* __restrict__ up,
                                           __nv_bfloat16* __restrict__ out,
                                           int64_t n) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float g = __bfloat162float(gate[idx]);
    float u = __bfloat162float(up[idx]);
    out[idx] = __float2bfloat16((g / (1.0f + __expf(-g))) * u);
}

__global__ void dequant_i8_perrow_to_bf16_kernel(const int8_t* __restrict__ w_i8,
                                                 const float* __restrict__ w_scale,
                                                 __nv_bfloat16* __restrict__ w_bf16,
                                                 int64_t N,
                                                 int64_t K) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= N * K) return;
    const int64_t row = idx / K;
    const float sc = w_scale ? w_scale[row] : 1.0f;
    w_bf16[idx] = __float2bfloat16(static_cast<float>(w_i8[idx]) * sc);
}

bool make_dev_code_params(FitqCodeType code, DevCodeParams& out) {
    const FitqCodeSpec* sp = fitq_code_spec(code);
    if (!sp) return false;
    out.L = sp->L;
    out.kS = sp->kS;
    out.W = sp->W;
    out.kS_c = sp->kS_c;
    out.f_bits = sp->f_bits;
    out.is_q2 = sp->is_q2;
    out.sc = sp->sc;
    out.delta = sp->delta;
    out.centre = static_cast<float>(sp->centre256 / 256.0);
    return true;
}

}  // namespace

// -------------------- Public Streamwork Kernel API --------------------

void init_kernel_caches() {
    g_ar_ring.ensure(AllReduceStagingRing::kDefaultSlotBytes);
}

void release_kernel_caches() {
    g_ar_ring.release();
    g_weight_ws.release();
    g_act_ws.release();
}

Status launch_fitq_decode_tiles_u8(FitqCodeType code,
                                   const uint32_t* streams_dev,
                                   uint8_t* q_out_dev,
                                   int64_t N,
                                   int64_t K,
                                   void* stream) {
    if (!streams_dev || !q_out_dev) return Status::InvalidArg;
    if (N <= 0 || K <= 0 || (N % 16) != 0 || (K % 16) != 0) return Status::ShapeError;
    DevCodeParams p{};
    if (!make_dev_code_params(code, p)) return Status::Unsupported;

    const int tiles_n = static_cast<int>(N / 16);
    const int tiles_k = static_cast<int>(K / 16);
    fitq_decode_tiles_u8_kernel<<<tiles_n * tiles_k, 64, 0, static_cast<cudaStream_t>(stream)>>>(
        p, streams_dev, q_out_dev, tiles_n, tiles_k, static_cast<int>(K));
    return cudaGetLastError() == cudaSuccess ? Status::Ok : Status::DeviceError;
}

Status launch_fitq_dequant_to_bf16(FitqCodeType code,
                                   const uint32_t* streams_dev,
                                   const uint16_t* s_row_f16_dev,
                                   void* w_bf16_out_dev,
                                   int64_t N,
                                   int64_t K,
                                   float unit,
                                   void* stream) {
    if (!streams_dev || !s_row_f16_dev || !w_bf16_out_dev) return Status::InvalidArg;
    if (N <= 0 || K <= 0 || (N % 16) != 0 || (K % 16) != 0) return Status::ShapeError;
    DevCodeParams p{};
    if (!make_dev_code_params(code, p)) return Status::Unsupported;

    const int tiles_n = static_cast<int>(N / 16);
    const int tiles_k = static_cast<int>(K / 16);
    fitq_dequant_to_bf16_kernel<<<tiles_n * tiles_k, 64, 0, static_cast<cudaStream_t>(stream)>>>(
        p, streams_dev, s_row_f16_dev, static_cast<__nv_bfloat16*>(w_bf16_out_dev),
        tiles_n, tiles_k, static_cast<int>(K), unit);
    return cudaGetLastError() == cudaSuccess ? Status::Ok : Status::DeviceError;
}

Status launch_fitq_hadamard_bf16(const void* x_bf16_dev,
                                 const uint32_t* sign_bits_dev,
                                 void* out_bf16_dev,
                                 int64_t M,
                                 int64_t D,
                                 int32_t block_size,
                                 bool inverse,
                                 void* stream) {
    if (!x_bf16_dev || !out_bf16_dev) return Status::InvalidArg;
    if (M <= 0 || D <= 0 || block_size < 1 || block_size > 4096 || (block_size & (block_size - 1)) != 0 ||
        (D % block_size) != 0) {
        return Status::ShapeError;
    }
    auto cu_stream = static_cast<cudaStream_t>(stream);
    if (block_size == 1) {
        if (x_bf16_dev != out_bf16_dev) {
            cudaMemcpyAsync(out_bf16_dev, x_bf16_dev, static_cast<size_t>(M * D) * sizeof(__nv_bfloat16),
                            cudaMemcpyDeviceToDevice, cu_stream);
        }
        return cudaGetLastError() == cudaSuccess ? Status::Ok : Status::DeviceError;
    }

    const int n_blocks = static_cast<int>(D / block_size);
    const int threads = std::min(256, std::max(32, block_size / 2));
    const size_t smem_bytes = static_cast<size_t>(block_size) * sizeof(float);
    dim3 grid(static_cast<unsigned>(n_blocks), static_cast<unsigned>(M));
    fitq_hadamard_bf16_kernel<<<grid, threads, smem_bytes, cu_stream>>>(
        static_cast<const __nv_bfloat16*>(x_bf16_dev),
        sign_bits_dev,
        static_cast<__nv_bfloat16*>(out_bf16_dev),
        static_cast<int>(D),
        block_size,
        inverse);
    return cudaGetLastError() == cudaSuccess ? Status::Ok : Status::DeviceError;
}

Status launch_fitq_linear_bf16(FitqCodeType code,
                               const void* x_bf16_dev,
                               const uint32_t* streams_dev,
                               const uint16_t* s_row_f16_dev,
                               const uint32_t* sign_in_dev,
                               const uint32_t* sign_out_dev,
                               void* y_bf16_dev,
                               int64_t M,
                               int64_t N,
                               int64_t K,
                               float unit,
                               int32_t rot_in,
                               int32_t rot_out,
                               void* stream) {
    if (!x_bf16_dev || !streams_dev || !s_row_f16_dev || !y_bf16_dev) return Status::InvalidArg;
    if (M <= 0 || N <= 0 || K <= 0 || (N % 16) != 0 || (K % 16) != 0) return Status::ShapeError;
    DevCodeParams p{};
    if (!make_dev_code_params(code, p)) return Status::Unsupported;

    auto cu_stream = static_cast<cudaStream_t>(stream);

    // 1. Input rotation R_in(x) = had_{rot_in}(sign_in * x)
    const void* x_in = x_bf16_dev;
    if (rot_in > 1) {
        size_t act_bytes = static_cast<size_t>(M * K) * sizeof(__nv_bfloat16);
        void* x_rot = g_act_ws.ensure(act_bytes, 4ULL * 1024ULL * 1024ULL);
        if (!x_rot) return Status::OutOfMemory;
        Status st = launch_fitq_hadamard_bf16(x_bf16_dev, sign_in_dev, x_rot, M, K, rot_in, false, stream);
        if (!ok(st)) return st;
        x_in = x_rot;
    }

    // 2. Matmul in rotated basis: z = W_tilde * x_in
    if (M <= 8) {
        dim3 grid(static_cast<unsigned>(N / 16), static_cast<unsigned>(M));
        dim3 block(16, 16);
        fitq_fused_gemv_bf16_kernel<<<grid, block, 0, cu_stream>>>(
            p,
            static_cast<const __nv_bfloat16*>(x_in),
            streams_dev,
            s_row_f16_dev,
            static_cast<__nv_bfloat16*>(y_bf16_dev),
            static_cast<int>(M),
            static_cast<int>(N),
            static_cast<int>(K),
            unit);
        if (cudaGetLastError() != cudaSuccess) return Status::DeviceError;
    } else {
        size_t w_bytes = static_cast<size_t>(N * K) * sizeof(__nv_bfloat16);
        void* w_bf16 = g_weight_ws.ensure(w_bytes);
        if (!w_bf16) return Status::OutOfMemory;
        Status st = launch_fitq_dequant_to_bf16(code, streams_dev, s_row_f16_dev, w_bf16, N, K, unit, stream);
        if (!ok(st)) return st;
        cublasStatus_t cst = run_cublaslt_gemm_bf16(x_in, w_bf16, y_bf16_dev, M, N, K, cu_stream);
        if (cst != CUBLAS_STATUS_SUCCESS) return Status::DeviceError;
    }

    // 3. Output inverse rotation R_out^-1(z) = sign_out * had_{rot_out}(z)
    if (rot_out > 1) {
        Status st = launch_fitq_hadamard_bf16(y_bf16_dev, sign_out_dev, y_bf16_dev, M, N, rot_out, true, stream);
        if (!ok(st)) return st;
    }
    return Status::Ok;
}

Status launch_rmsnorm_bf16(const void* x_dev,
                           const void* w_dev,
                           void* y_dev,
                           int64_t M,
                           int64_t n,
                           float eps,
                           float wadd,
                           float mult,
                           void* stream) {
    if (!x_dev || !y_dev) return Status::InvalidArg;
    if (M <= 0 || n <= 0) return Status::ShapeError;
    const int threads = (n >= 1024) ? 512 : 256;
    rmsnorm_bf16_kernel<<<static_cast<unsigned>(M), threads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(x_dev),
        static_cast<const __nv_bfloat16*>(w_dev),
        static_cast<__nv_bfloat16*>(y_dev),
        static_cast<int>(n), eps, wadd, mult);
    return cudaGetLastError() == cudaSuccess ? Status::Ok : Status::DeviceError;
}

Status launch_silu_mul_bf16(const void* gate_up_dev, void* y_dev, int64_t M, int64_t n, void* stream) {
    if (!gate_up_dev || !y_dev) return Status::InvalidArg;
    if (M <= 0 || n <= 0) return Status::ShapeError;
    const int64_t total = M * n;
    const int threads = 256;
    const int blocks = static_cast<int>((total + threads - 1) / threads);
    silu_mul_bf16_kernel<<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(gate_up_dev), static_cast<__nv_bfloat16*>(y_dev), M, n);
    return cudaGetLastError() == cudaSuccess ? Status::Ok : Status::DeviceError;
}

Status launch_rope_neox_bf16(void* qkv_dev,
                             const int32_t* positions_dev,
                             int64_t M,
                             int64_t n_head,
                             int64_t n_head_kv,
                             int64_t head_dim,
                             int64_t rotary_dim,
                             float theta,
                             float pos_scale,
                             void* stream) {
    if (!qkv_dev || !positions_dev) return Status::InvalidArg;
    if (M <= 0 || n_head <= 0 || head_dim <= 0 || rotary_dim <= 0 || (rotary_dim & 1)) return Status::ShapeError;
    const int64_t rot_heads = n_head + n_head_kv;
    const int64_t row_stride = (n_head + 2 * n_head_kv) * head_dim;
    dim3 grid(static_cast<unsigned>(M), static_cast<unsigned>(rot_heads));
    rope_neox_bf16_kernel<<<grid, static_cast<int>(rotary_dim / 2), 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<__nv_bfloat16*>(qkv_dev), positions_dev, static_cast<int>(row_stride),
        static_cast<int>(head_dim), static_cast<int>(rotary_dim), theta, pos_scale);
    return cudaGetLastError() == cudaSuccess ? Status::Ok : Status::DeviceError;
}

Status launch_gemm_nt_bf16(const void* a_dev, const void* b_dev, void* y_dev,
                           int64_t M, int64_t N, int64_t K, void* stream) {
    if (!a_dev || !b_dev || !y_dev) return Status::InvalidArg;
    if (M <= 0 || N <= 0 || K <= 0) return Status::ShapeError;
    return run_cublaslt_gemm_bf16(a_dev, b_dev, y_dev, M, N, K, static_cast<cudaStream_t>(stream)) == CUBLAS_STATUS_SUCCESS
               ? Status::Ok
               : Status::DeviceError;
}

Status launch_gqa_decode_paged_bf16(const void* q_dev, const void* k_blocks_dev, const void* v_blocks_dev,
                                    void* out_dev, int64_t n_heads, int64_t n_kv_heads, int64_t head_dim,
                                    int64_t num_selected_tokens, float attn_scale, void* stream) {
    if (!q_dev || !k_blocks_dev || !v_blocks_dev || !out_dev) return Status::InvalidArg;
    if (n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 || num_selected_tokens <= 0) return Status::ShapeError;
    const size_t smem_bytes = static_cast<size_t>(num_selected_tokens) * sizeof(float);
    gqa_decode_paged_kv_kernel<<<static_cast<unsigned>(n_heads), 256, smem_bytes, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(q_dev), static_cast<const __nv_bfloat16*>(k_blocks_dev),
        static_cast<const __nv_bfloat16*>(v_blocks_dev), static_cast<__nv_bfloat16*>(out_dev),
        static_cast<int>(n_heads), static_cast<int>(n_kv_heads), static_cast<int>(head_dim),
        static_cast<int>(num_selected_tokens), attn_scale);
    return cudaGetLastError() == cudaSuccess ? Status::Ok : Status::DeviceError;
}

Status launch_all_reduce_p2p_bf16(void* local_dev, const void* peer_dev, int64_t numel, void* stream) {
    if (!local_dev || !peer_dev || numel <= 0) return Status::InvalidArg;
    const int threads = 256;
    const int blocks = static_cast<int>((numel + threads - 1) / threads);
    tp_allreduce_p2p_bf16_kernel<<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<__nv_bfloat16*>(local_dev), static_cast<const __nv_bfloat16*>(peer_dev), numel);
    return cudaGetLastError() == cudaSuccess ? Status::Ok : Status::DeviceError;
}

Status launch_all_reduce_host_bf16(void* local_dev, const void* pinned_peer_host, int64_t numel, void* stream) {
    if (!local_dev || !pinned_peer_host || numel <= 0) return Status::InvalidArg;
    auto cu_stream = static_cast<cudaStream_t>(stream);
    const size_t bytes = static_cast<size_t>(numel) * sizeof(__nv_bfloat16);
    void* dev_stage = nullptr;
    cudaEvent_t done_ev = nullptr;
    if (g_ar_ring.acquire_slot(bytes, cu_stream, &dev_stage, &done_ev) < 0) return Status::OutOfMemory;
    cudaMemcpyAsync(dev_stage, pinned_peer_host, bytes, cudaMemcpyHostToDevice, cu_stream);
    const int threads = 256;
    const int blocks = static_cast<int>((numel + threads - 1) / threads);
    tp_allreduce_p2p_bf16_kernel<<<blocks, threads, 0, cu_stream>>>(
        static_cast<__nv_bfloat16*>(local_dev), static_cast<const __nv_bfloat16*>(dev_stage), numel);
    cudaEventRecord(done_ev, cu_stream);
    return cudaGetLastError() == cudaSuccess ? Status::Ok : Status::DeviceError;
}

Status launch_embed_lookup_int8row_bf16(const int32_t* token_ids_dev,
                                        const uint8_t* u8_table_dev,
                                        const uint16_t* scale_f16_dev,
                                        void* out_bf16_dev,
                                        int64_t M,
                                        int64_t dim,
                                        int64_t vocab_size,
                                        void* stream) {
    if (!token_ids_dev || !u8_table_dev || !scale_f16_dev || !out_bf16_dev) return Status::InvalidArg;
    if (M <= 0 || dim <= 0 || vocab_size <= 0) return Status::ShapeError;
    const int threads = 256;
    dim3 grid(static_cast<unsigned>((dim + threads - 1) / threads), static_cast<unsigned>(M));
    embed_lookup_int8row_bf16_kernel<<<grid, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        token_ids_dev, u8_table_dev, scale_f16_dev, static_cast<__nv_bfloat16*>(out_bf16_dev),
        M, dim, vocab_size);
    return cudaGetLastError() == cudaSuccess ? Status::Ok : Status::DeviceError;
}

Status launch_embed_lookup_bf16(const int32_t* token_ids_dev,
                                const void* wte_bf16_dev,
                                void* out_bf16_dev,
                                int64_t M,
                                int64_t dim,
                                int64_t vocab_size,
                                void* stream) {
    if (!token_ids_dev || !wte_bf16_dev || !out_bf16_dev) return Status::InvalidArg;
    if (M <= 0 || dim <= 0 || vocab_size <= 0) return Status::ShapeError;
    const int threads = 256;
    dim3 grid(static_cast<unsigned>((dim + threads - 1) / threads), static_cast<unsigned>(M));
    embed_lookup_bf16_kernel<<<grid, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        token_ids_dev, static_cast<const __nv_bfloat16*>(wte_bf16_dev),
        static_cast<__nv_bfloat16*>(out_bf16_dev), M, dim, vocab_size);
    return cudaGetLastError() == cudaSuccess ? Status::Ok : Status::DeviceError;
}

Status launch_add_bf16(const void* a_dev, const void* b_dev, void* out_dev, int64_t numel, void* stream) {
    if (!a_dev || !b_dev || !out_dev || numel <= 0) return Status::InvalidArg;
    const int threads = 256;
    const int blocks = static_cast<int>((numel + threads - 1) / threads);
    add_bf16_kernel<<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(a_dev), static_cast<const __nv_bfloat16*>(b_dev),
        static_cast<__nv_bfloat16*>(out_dev), numel);
    return cudaGetLastError() == cudaSuccess ? Status::Ok : Status::DeviceError;
}

Status launch_kv_store_bf16(const void* k_in_dev,
                            const void* v_in_dev,
                            const int32_t* positions_dev,
                            void* k_cache_dev,
                            void* v_cache_dev,
                            int64_t M,
                            int64_t n_kv_heads,
                            int64_t head_dim,
                            int64_t max_seq_len,
                            void* stream) {
    if (!k_in_dev || !v_in_dev || !positions_dev || !k_cache_dev || !v_cache_dev) return Status::InvalidArg;
    if (M <= 0 || n_kv_heads <= 0 || head_dim <= 0 || max_seq_len <= 0) return Status::ShapeError;
    const int64_t kv_stride = n_kv_heads * head_dim;
    const int threads = 256;
    dim3 grid(static_cast<unsigned>((kv_stride + threads - 1) / threads), static_cast<unsigned>(M));
    kv_store_bf16_kernel<<<grid, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(k_in_dev), static_cast<const __nv_bfloat16*>(v_in_dev),
        positions_dev, static_cast<__nv_bfloat16*>(k_cache_dev), static_cast<__nv_bfloat16*>(v_cache_dev),
        M, kv_stride, max_seq_len);
    return cudaGetLastError() == cudaSuccess ? Status::Ok : Status::DeviceError;
}

Status launch_gqa_causal_bf16(const void* q_dev,
                              const void* k_cache_dev,
                              const void* v_cache_dev,
                              const int32_t* q_positions_dev,
                              void* out_dev,
                              int64_t M,
                              int64_t n_heads,
                              int64_t n_kv_heads,
                              int64_t head_dim,
                              int64_t kv_len,
                              float attn_scale,
                              void* stream) {
    if (!q_dev || !k_cache_dev || !v_cache_dev || !q_positions_dev || !out_dev) return Status::InvalidArg;
    if (M <= 0 || n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 || kv_len <= 0) return Status::ShapeError;
    const size_t smem_bytes = static_cast<size_t>(kv_len) * sizeof(float);
    dim3 grid(static_cast<unsigned>(n_heads), static_cast<unsigned>(M));
    gqa_causal_bf16_kernel<<<grid, 256, smem_bytes, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(q_dev), static_cast<const __nv_bfloat16*>(k_cache_dev),
        static_cast<const __nv_bfloat16*>(v_cache_dev), q_positions_dev,
        static_cast<__nv_bfloat16*>(out_dev), static_cast<int>(n_heads), static_cast<int>(n_kv_heads),
        static_cast<int>(head_dim), static_cast<int>(kv_len), attn_scale);
    return cudaGetLastError() == cudaSuccess ? Status::Ok : Status::DeviceError;
}

Status launch_argmax_bf16(const void* logits_bf16_dev,
                          int32_t* out_token_id_dev,
                          int64_t vocab_size,
                          void* stream) {
    if (!logits_bf16_dev || !out_token_id_dev || vocab_size <= 0) return Status::InvalidArg;
    argmax_bf16_kernel<<<1, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(logits_bf16_dev), out_token_id_dev, vocab_size);
    return cudaGetLastError() == cudaSuccess ? Status::Ok : Status::DeviceError;
}

Status launch_silu_mul_split_bf16(const void* gate_dev, const void* up_dev, void* y_dev,
                                  int64_t numel, void* stream) {
    if (!gate_dev || !up_dev || !y_dev || numel <= 0) return Status::InvalidArg;
    const int threads = 256;
    const int blocks = static_cast<int>((numel + threads - 1) / threads);
    silu_mul_split_bf16_kernel<<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(gate_dev), static_cast<const __nv_bfloat16*>(up_dev),
        static_cast<__nv_bfloat16*>(y_dev), numel);
    return cudaGetLastError() == cudaSuccess ? Status::Ok : Status::DeviceError;
}

Status launch_gemm_nt_i8_perrow_bf16(const void* a_bf16_dev,
                                     const int8_t* w_i8_dev,
                                     const float* w_scale_f32_dev,
                                     void* y_bf16_dev,
                                     int64_t M,
                                     int64_t N,
                                     int64_t K,
                                     void* stream) {
    if (!a_bf16_dev || !w_i8_dev || !y_bf16_dev) return Status::InvalidArg;
    if (M <= 0 || N <= 0 || K <= 0) return Status::ShapeError;
    const size_t w_bytes = static_cast<size_t>(N * K) * sizeof(__nv_bfloat16);
    void* w_bf16 = g_weight_ws.ensure(w_bytes);
    if (!w_bf16) return Status::OutOfMemory;

    auto cu_stream = static_cast<cudaStream_t>(stream);
    const int threads = 256;
    const int blocks = static_cast<int>((N * K + threads - 1) / threads);
    dequant_i8_perrow_to_bf16_kernel<<<blocks, threads, 0, cu_stream>>>(
        w_i8_dev, w_scale_f32_dev, static_cast<__nv_bfloat16*>(w_bf16), N, K);
    if (cudaGetLastError() != cudaSuccess) return Status::DeviceError;
    return run_cublaslt_gemm_bf16(a_bf16_dev, w_bf16, y_bf16_dev, M, N, K, cu_stream) == CUBLAS_STATUS_SUCCESS
               ? Status::Ok
               : Status::DeviceError;
}

}  // namespace streamwork
