#pragma once

#include <cstddef>
#include <cstdint>

#include "streamwork/fitq_format.hpp"
#include "streamwork/types.hpp"

namespace streamwork {

// Lifecycle for pre-allocated GPU workspaces (AllReduce staging ring + FITQ dequant workspace)
void init_kernel_caches();
void release_kernel_caches();

// -------------------- FITQ v1.0 Native CUDA Kernels --------------------

// Decode 16x16 FITQ packed tiles into raw uint8 q[N, K] (row-major) — bit-exact to FORMAT.md §6.6
Status launch_fitq_decode_tiles_u8(FitqCodeType code,
                                   const uint32_t* streams_dev,
                                   uint8_t* q_out_dev,
                                   int64_t N,
                                   int64_t K,
                                   void* stream);

// Dequantize 16x16 FITQ packed tiles directly into rotated-basis BF16 W_tilde[N, K]
Status launch_fitq_dequant_to_bf16(FitqCodeType code,
                                   const uint32_t* streams_dev,
                                   const uint16_t* s_row_f16_dev,
                                   void* w_bf16_out_dev,
                                   int64_t N,
                                   int64_t K,
                                   float unit,
                                   void* stream);

// Block-Hadamard rotation + sign flip on BF16 rows [M, D]:
//   forward  (R_in):      out = had_b(sigma * x)
//   inverse  (R_out^-1):  out = sigma * had_b(x)
// Supports block_size in {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024} (up to 4096 via shared mem)
Status launch_fitq_hadamard_bf16(const void* x_bf16_dev,
                                 const uint32_t* sign_bits_dev,  // nullptr if block_size == 1
                                 void* out_bf16_dev,
                                 int64_t M,
                                 int64_t D,
                                 int32_t block_size,
                                 bool inverse,
                                 void* stream);

// Complete FITQ Linear Layer: y[M, N] = R_out^-1( W_tilde[N, K] * R_in(x[M, K]) )
// Uses fused on-the-fly trellis GEMV for M <= 8, and dequant+cuBLASLt Tensor Core GEMM for M >= 9.
Status launch_fitq_linear_bf16(FitqCodeType code,
                               const void* x_bf16_dev,
                               const uint32_t* streams_dev,
                               const uint16_t* s_row_f16_dev,
                               const uint32_t* sign_in_dev,   // nullptr if rot_in == 1
                               const uint32_t* sign_out_dev,  // nullptr if rot_out == 1
                               void* y_bf16_dev,
                               int64_t M,
                               int64_t N,
                               int64_t K,
                               float unit,
                               int32_t rot_in,
                               int32_t rot_out,
                               void* stream);

// -------------------- Core Transformer CUDA Kernels --------------------

Status launch_rmsnorm_bf16(const void* x_dev,
                           const void* w_dev,  // optional (nullptr => gain 1)
                           void* y_dev,
                           int64_t M,
                           int64_t n,
                           float eps,
                           float wadd,
                           float mult,
                           void* stream);

Status launch_silu_mul_bf16(const void* gate_up_dev,  // [M, 2*n]
                            void* y_dev,              // [M, n]
                            int64_t M,
                            int64_t n,
                            void* stream);

Status launch_rope_neox_bf16(void* qkv_dev,
                             const int32_t* positions_dev,
                             int64_t M,
                             int64_t n_head,
                             int64_t n_head_kv,
                             int64_t head_dim,
                             int64_t rotary_dim,
                             float theta,
                             float pos_scale,
                             void* stream);

Status launch_gemm_nt_bf16(const void* a_dev,
                           const void* b_dev,
                           void* y_dev,
                           int64_t M,
                           int64_t N,
                           int64_t K,
                           void* stream);

Status launch_gqa_decode_paged_bf16(const void* q_dev,
                                    const void* k_blocks_dev,
                                    const void* v_blocks_dev,
                                    void* out_dev,
                                    int64_t n_heads,
                                    int64_t n_kv_heads,
                                    int64_t head_dim,
                                    int64_t num_selected_tokens,
                                    float attn_scale,
                                    void* stream);

Status launch_all_reduce_p2p_bf16(void* local_dev,
                                  const void* peer_dev,
                                  int64_t numel,
                                  void* stream);

Status launch_all_reduce_host_bf16(void* local_dev,
                                   const void* pinned_peer_host,
                                   int64_t numel,
                                   void* stream);

// -------------------- Inference Loop Kernels (Embed, KV Store, Prefill Attn, Sampler) --------------------

// FITQ `int8row` embedding lookup: out[m, c] = scale_f16[tok] * (u8[tok, c] - 128)
Status launch_embed_lookup_int8row_bf16(const int32_t* token_ids_dev,
                                        const uint8_t* u8_table_dev,
                                        const uint16_t* scale_f16_dev,
                                        void* out_bf16_dev,
                                        int64_t M,
                                        int64_t dim,
                                        int64_t vocab_size,
                                        void* stream);

// Standard BF16 embedding lookup: out[m, c] = wte_bf16[tok, c]
Status launch_embed_lookup_bf16(const int32_t* token_ids_dev,
                                const void* wte_bf16_dev,
                                void* out_bf16_dev,
                                int64_t M,
                                int64_t dim,
                                int64_t vocab_size,
                                void* stream);

// Elementwise residual add: out = a + b
Status launch_add_bf16(const void* a_dev,
                       const void* b_dev,
                       void* out_dev,
                       int64_t numel,
                       void* stream);

// Store K and V [M, n_kv_heads, head_dim] into KV cache at token positions[M]
Status launch_kv_store_bf16(const void* k_in_dev,
                            const void* v_in_dev,
                            const int32_t* positions_dev,
                            void* k_cache_dev,
                            void* v_cache_dev,
                            int64_t M,
                            int64_t n_kv_heads,
                            int64_t head_dim,
                            int64_t max_seq_len,
                            void* stream);

// Causal GQA prefill/decode attention over contiguous KV cache [max_seq_len, n_kv_heads, head_dim]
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
                              void* stream);

// GPU greedy / temperature-scaled argmax sampler on last-token logits [vocab_size]
Status launch_argmax_bf16(const void* logits_bf16_dev,
                          int32_t* out_token_id_dev,
                          int64_t vocab_size,
                          void* stream);

// Split-input SwiGLU: out[i] = silu(gate[i]) * up[i] (for Qwen / ACE-Step separate gate_proj & up_proj)
Status launch_silu_mul_split_bf16(const void* gate_dev,
                                  const void* up_dev,
                                  void* y_dev,
                                  int64_t numel,
                                  void* stream);

// Per-row INT8 (ComfyUI int8_convrot) dequantize + cuBLASLt BF16 Tensor Core GEMM
Status launch_gemm_nt_i8_perrow_bf16(const void* a_bf16_dev,
                                     const int8_t* w_i8_dev,
                                     const float* w_scale_f32_dev,
                                     void* y_bf16_dev,
                                     int64_t M,
                                     int64_t N,
                                     int64_t K,
                                     void* stream);

}  // namespace streamwork
