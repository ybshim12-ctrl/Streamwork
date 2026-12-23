#include "streamwork/model_runner.hpp"
#include "streamwork/kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>

#include <cuda_runtime.h>

namespace streamwork {

namespace {

void free_fitq_matrix(FitqMatrixGpu& m) {
    if (m.streams_dev) { cudaFree(m.streams_dev); m.streams_dev = nullptr; }
    if (m.s_row_dev) { cudaFree(m.s_row_dev); m.s_row_dev = nullptr; }
    if (m.owns_sign_in && m.sign_in_dev) { cudaFree(m.sign_in_dev); m.sign_in_dev = nullptr; }
    if (m.sign_out_dev) { cudaFree(m.sign_out_dev); m.sign_out_dev = nullptr; }
}

Status init_synthetic_fitq_matrix(FitqMatrixGpu& m, FitqCodeType code, int64_t N, int64_t K,
                                  int32_t rot_in, int32_t rot_out, uint32_t seed) {
    const FitqCodeSpec* sp = fitq_code_spec(code);
    if (!sp || (N % 16) != 0 || (K % 16) != 0) return Status::ShapeError;

    m.code = code;
    m.N = N;
    m.K = K;
    m.unit = (code == FitqCodeType::T2) ? 0.01878815f : 0.12019884f;
    m.rot_in = rot_in;
    m.rot_out = rot_out;
    m.owns_sign_in = true;

    const size_t n_tiles = static_cast<size_t>((N / 16) * (K / 16));
    std::vector<uint32_t> h_streams(n_tiles * static_cast<size_t>(sp->W));
    uint32_t x = seed ? seed : 0x12345678u;
    for (auto& w : h_streams) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        w = x;
    }
    // Small FP16 row scale (~0.02 -> 0x251E) so activations stay well-scaled across layers
    std::vector<uint16_t> h_srow(static_cast<size_t>(N), 0x251Eu);

    if (cudaMalloc(&m.streams_dev, h_streams.size() * 4) != cudaSuccess ||
        cudaMalloc(&m.s_row_dev, h_srow.size() * 2) != cudaSuccess) {
        free_fitq_matrix(m);
        return Status::OutOfMemory;
    }
    cudaMemcpy(m.streams_dev, h_streams.data(), h_streams.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(m.s_row_dev, h_srow.data(), h_srow.size() * 2, cudaMemcpyHostToDevice);

    if (rot_in > 1) {
        std::vector<uint32_t> h_sin(static_cast<size_t>((K + 31) / 32), 0xAAAAAAAAu);
        if (cudaMalloc(&m.sign_in_dev, h_sin.size() * 4) != cudaSuccess) {
            free_fitq_matrix(m);
            return Status::OutOfMemory;
        }
        cudaMemcpy(m.sign_in_dev, h_sin.data(), h_sin.size() * 4, cudaMemcpyHostToDevice);
    }
    if (rot_out > 1) {
        std::vector<uint32_t> h_sout(static_cast<size_t>((N + 31) / 32), 0x55555555u);
        if (cudaMalloc(&m.sign_out_dev, h_sout.size() * 4) != cudaSuccess) {
            free_fitq_matrix(m);
            return Status::OutOfMemory;
        }
        cudaMemcpy(m.sign_out_dev, h_sout.data(), h_sout.size() * 4, cudaMemcpyHostToDevice);
    }
    return Status::Ok;
}

}  // namespace

ModelRunner::ModelRunner(DeviceContext* ctx) : ctx_(ctx) {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) {
        gpu_name_ = prop.name;
    } else {
        gpu_name_ = "NVIDIA CUDA GPU";
    }
}

ModelRunner::~ModelRunner() {
    unload();
}

Status ModelRunner::alloc_activations() {
    free_activations();
    const size_t max_m = static_cast<size_t>(cfg_.max_seq_len);
    const size_t h = static_cast<size_t>(cfg_.hidden_size);
    const size_t inter = static_cast<size_t>(cfg_.intermediate_size);
    const size_t q_dim = static_cast<size_t>(cfg_.num_heads * cfg_.head_dim);
    const size_t kv_dim = static_cast<size_t>(cfg_.num_kv_heads * cfg_.head_dim);
    const size_t v = static_cast<size_t>(cfg_.vocab_size);

    auto alloc = [](void** p, size_t bytes) -> bool {
        return cudaMalloc(p, bytes) == cudaSuccess;
    };

    if (!alloc(reinterpret_cast<void**>(&d_tokens_), max_m * sizeof(int32_t)) ||
        !alloc(reinterpret_cast<void**>(&d_positions_), max_m * sizeof(int32_t)) ||
        !alloc(reinterpret_cast<void**>(&d_next_tok_), sizeof(int32_t)) ||
        !alloc(&d_x_, max_m * h * 2) ||
        !alloc(&d_norm_, max_m * h * 2) ||
        !alloc(&d_q_, max_m * q_dim * 2) ||
        !alloc(&d_k_, max_m * kv_dim * 2) ||
        !alloc(&d_v_, max_m * kv_dim * 2) ||
        !alloc(&d_attn_out_, max_m * q_dim * 2) ||
        !alloc(&d_proj_, max_m * h * 2) ||
        !alloc(&d_gate_up_, max_m * 2 * inter * 2) ||
        !alloc(&d_swiglu_, max_m * inter * 2) ||
        !alloc(&d_logits_, v * 2)) {
        free_activations();
        return Status::OutOfMemory;
    }
    return Status::Ok;
}

void ModelRunner::free_activations() {
    auto safe_free = [](auto*& p) {
        if (p) { cudaFree(p); p = nullptr; }
    };
    safe_free(d_tokens_);
    safe_free(d_positions_);
    safe_free(d_next_tok_);
    safe_free(d_x_);
    safe_free(d_norm_);
    safe_free(d_q_);
    safe_free(d_k_);
    safe_free(d_v_);
    safe_free(d_attn_out_);
    safe_free(d_proj_);
    safe_free(d_gate_up_);
    safe_free(d_swiglu_);
    safe_free(d_logits_);
}

void ModelRunner::unload() {
    std::lock_guard<std::mutex> lk(mu_);
    free_activations();
    if (emb_u8_dev_) { cudaFree(emb_u8_dev_); emb_u8_dev_ = nullptr; }
    if (emb_scale_dev_) { cudaFree(emb_scale_dev_); emb_scale_dev_ = nullptr; }
    if (final_norm_w_) { cudaFree(final_norm_w_); final_norm_w_ = nullptr; }
    free_fitq_matrix(lm_head_);
    for (auto& l : layers_) {
        if (l.attn_norm_w) cudaFree(l.attn_norm_w);
        if (l.ffn_norm_w) cudaFree(l.ffn_norm_w);
        if (l.k_cache) cudaFree(l.k_cache);
        if (l.v_cache) cudaFree(l.v_cache);
        free_fitq_matrix(l.w_q);
        free_fitq_matrix(l.w_k);
        free_fitq_matrix(l.w_v);
        free_fitq_matrix(l.w_o);
        free_fitq_matrix(l.w_gate_up);
        free_fitq_matrix(l.w_down);
    }
    layers_.clear();
    loaded_ = false;
}

Status ModelRunner::load_synthetic_fitq(const ModelConfig& cfg) {
    unload();
    std::lock_guard<std::mutex> lk(mu_);
    cfg_ = cfg;
    cfg_.mode = "synthetic-fitq";
    tokenizer_.init_byte_fallback(cfg_.vocab_size);

    Status st = alloc_activations();
    if (!ok(st)) return st;

    // 1. FITQ int8row embedding
    const size_t emb_elems = static_cast<size_t>(cfg_.vocab_size) * static_cast<size_t>(cfg_.hidden_size);
    std::vector<uint8_t> h_emb_u8(emb_elems);
    for (size_t i = 0; i < emb_elems; ++i) h_emb_u8[i] = static_cast<uint8_t>((i * 37 + 13) & 0xFF);
    std::vector<uint16_t> h_emb_sc(static_cast<size_t>(cfg_.vocab_size), 0x251Eu);  // ~0.02

    if (cudaMalloc(&emb_u8_dev_, h_emb_u8.size()) != cudaSuccess ||
        cudaMalloc(&emb_scale_dev_, h_emb_sc.size() * 2) != cudaSuccess) {
        return Status::OutOfMemory;
    }
    cudaMemcpy(emb_u8_dev_, h_emb_u8.data(), h_emb_u8.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(emb_scale_dev_, h_emb_sc.data(), h_emb_sc.size() * 2, cudaMemcpyHostToDevice);

    // 2. Final RMSNorm weight (BF16 1.0 = 0x3F80)
    std::vector<uint16_t> ones_bf16(static_cast<size_t>(cfg_.hidden_size), 0x3F80u);
    if (cudaMalloc(&final_norm_w_, ones_bf16.size() * 2) != cudaSuccess) return Status::OutOfMemory;
    cudaMemcpy(final_norm_w_, ones_bf16.data(), ones_bf16.size() * 2, cudaMemcpyHostToDevice);

    // 3. LM Head (FITQ packed)
    const int32_t rot_in_h = std::min<int32_t>(cfg_.hidden_size, 128);
    st = init_synthetic_fitq_matrix(lm_head_, cfg_.primary_code, cfg_.vocab_size, cfg_.hidden_size, rot_in_h, 1, 0x9999u);
    if (!ok(st)) return st;

    // 4. Transformer layers (FITQ rotated Q/K/V/O + GateUp/Down + KV Cache)
    const int64_t q_dim = static_cast<int64_t>(cfg_.num_heads) * cfg_.head_dim;
    const int64_t kv_dim = static_cast<int64_t>(cfg_.num_kv_heads) * cfg_.head_dim;
    const size_t kv_cache_bytes = static_cast<size_t>(cfg_.max_seq_len) * static_cast<size_t>(kv_dim) * 2;

    layers_.resize(static_cast<size_t>(cfg_.num_layers));
    for (int i = 0; i < cfg_.num_layers; ++i) {
        auto& l = layers_[static_cast<size_t>(i)];
        if (cudaMalloc(&l.attn_norm_w, ones_bf16.size() * 2) != cudaSuccess ||
            cudaMalloc(&l.ffn_norm_w, ones_bf16.size() * 2) != cudaSuccess ||
            cudaMalloc(&l.k_cache, kv_cache_bytes) != cudaSuccess ||
            cudaMalloc(&l.v_cache, kv_cache_bytes) != cudaSuccess) {
            return Status::OutOfMemory;
        }
        cudaMemcpy(l.attn_norm_w, ones_bf16.data(), ones_bf16.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(l.ffn_norm_w, ones_bf16.data(), ones_bf16.size() * 2, cudaMemcpyHostToDevice);
        cudaMemset(l.k_cache, 0, kv_cache_bytes);
        cudaMemset(l.v_cache, 0, kv_cache_bytes);

        uint32_t base_seed = 0x1000u + static_cast<uint32_t>(i) * 17u;
        const int32_t rot_out_q = std::min<int32_t>(static_cast<int32_t>(q_dim), 128);
        const int32_t rot_out_kv = std::min<int32_t>(static_cast<int32_t>(kv_dim), 64);
        const int32_t rot_inter = std::min<int32_t>(cfg_.intermediate_size, 128);

        if (!ok(init_synthetic_fitq_matrix(l.w_q, cfg_.primary_code, q_dim, cfg_.hidden_size, rot_in_h, rot_out_q, base_seed + 1)) ||
            !ok(init_synthetic_fitq_matrix(l.w_k, cfg_.primary_code, kv_dim, cfg_.hidden_size, rot_in_h, rot_out_kv, base_seed + 2)) ||
            !ok(init_synthetic_fitq_matrix(l.w_v, cfg_.primary_code, kv_dim, cfg_.hidden_size, rot_in_h, rot_out_kv, base_seed + 3)) ||
            !ok(init_synthetic_fitq_matrix(l.w_o, cfg_.primary_code, cfg_.hidden_size, q_dim, rot_out_q, rot_in_h, base_seed + 4)) ||
            !ok(init_synthetic_fitq_matrix(l.w_gate_up, cfg_.primary_code, 2 * cfg_.intermediate_size, cfg_.hidden_size, rot_in_h, rot_inter, base_seed + 5)) ||
            !ok(init_synthetic_fitq_matrix(l.w_down, cfg_.primary_code, cfg_.hidden_size, cfg_.intermediate_size, rot_inter, rot_in_h, base_seed + 6))) {
            return Status::OutOfMemory;
        }
    }

    loaded_ = true;
    return Status::Ok;
}

Status ModelRunner::load_fitq_file(const std::string& fitq_path, const std::string& tokenizer_path) {
    FitqFile ff;
    Status st = ff.open(fitq_path);
    if (!ok(st)) return st;
    if (!tokenizer_path.empty()) {
        st = tokenizer_.load_hf_json(tokenizer_path);
        if (!ok(st)) return st;
    } else {
        tokenizer_.init_byte_fallback(512);
    }
    // Validate container is readable; full checkpoint mapping requires matching model architecture tensors
    if (ff.tensors().empty()) return Status::FormatError;
    return Status::Unsupported;  // Full checkpoint weight-name mapping added per architecture
}

Status ModelRunner::forward_tokens(const std::vector<int32_t>& token_ids, int32_t start_pos, int32_t& next_token_out) {
    const int64_t M = static_cast<int64_t>(token_ids.size());
    if (M <= 0 || start_pos + M > cfg_.max_seq_len) return Status::ShapeError;

    auto stream = ctx_->streams().compute_stream;
    auto cu_stream = static_cast<cudaStream_t>(stream);

    std::vector<int32_t> h_pos(static_cast<size_t>(M));
    for (int64_t i = 0; i < M; ++i) h_pos[static_cast<size_t>(i)] = start_pos + static_cast<int32_t>(i);

    cudaMemcpyAsync(d_tokens_, token_ids.data(), static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyHostToDevice, cu_stream);
    cudaMemcpyAsync(d_positions_, h_pos.data(), static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyHostToDevice, cu_stream);

    // 1. Embedding lookup (FITQ int8row)
    Status st = launch_embed_lookup_int8row_bf16(
        d_tokens_, emb_u8_dev_, emb_scale_dev_, d_x_, M, cfg_.hidden_size, cfg_.vocab_size, stream);
    if (!ok(st)) return st;

    const int64_t h = cfg_.hidden_size;
    const int64_t inter = cfg_.intermediate_size;
    const int64_t kv_len = start_pos + M;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg_.head_dim));

    // 2. Transformer layers
    for (auto& l : layers_) {
        // Pre-attention RMSNorm
        st = launch_rmsnorm_bf16(d_x_, l.attn_norm_w, d_norm_, M, h, cfg_.rms_norm_eps, 0.0f, 1.0f, stream);
        if (!ok(st)) return st;

        // Q / K / V FITQ rotated projections
        st = launch_fitq_linear_bf16(l.w_q.code, d_norm_, l.w_q.streams_dev, l.w_q.s_row_dev,
                                     l.w_q.sign_in_dev, l.w_q.sign_out_dev, d_q_,
                                     M, l.w_q.N, l.w_q.K, l.w_q.unit, l.w_q.rot_in, l.w_q.rot_out, stream);
        if (!ok(st)) return st;
        st = launch_fitq_linear_bf16(l.w_k.code, d_norm_, l.w_k.streams_dev, l.w_k.s_row_dev,
                                     l.w_k.sign_in_dev, l.w_k.sign_out_dev, d_k_,
                                     M, l.w_k.N, l.w_k.K, l.w_k.unit, l.w_k.rot_in, l.w_k.rot_out, stream);
        if (!ok(st)) return st;
        st = launch_fitq_linear_bf16(l.w_v.code, d_norm_, l.w_v.streams_dev, l.w_v.s_row_dev,
                                     l.w_v.sign_in_dev, l.w_v.sign_out_dev, d_v_,
                                     M, l.w_v.N, l.w_v.K, l.w_v.unit, l.w_v.rot_in, l.w_v.rot_out, stream);
        if (!ok(st)) return st;

        // NeoX RoPE on Q and K
        st = launch_rope_neox_bf16(d_q_, d_positions_, M, cfg_.num_heads, 0, cfg_.head_dim, cfg_.head_dim,
                                   cfg_.rope_theta, 1.0f, stream);
        if (!ok(st)) return st;
        st = launch_rope_neox_bf16(d_k_, d_positions_, M, cfg_.num_kv_heads, 0, cfg_.head_dim, cfg_.head_dim,
                                   cfg_.rope_theta, 1.0f, stream);
        if (!ok(st)) return st;

        // Store K, V into layer KV cache
        st = launch_kv_store_bf16(d_k_, d_v_, d_positions_, l.k_cache, l.v_cache,
                                  M, cfg_.num_kv_heads, cfg_.head_dim, cfg_.max_seq_len, stream);
        if (!ok(st)) return st;

        // Causal GQA Attention
        st = launch_gqa_causal_bf16(d_q_, l.k_cache, l.v_cache, d_positions_, d_attn_out_,
                                    M, cfg_.num_heads, cfg_.num_kv_heads, cfg_.head_dim, kv_len, attn_scale, stream);
        if (!ok(st)) return st;

        // O projection + Residual Add
        st = launch_fitq_linear_bf16(l.w_o.code, d_attn_out_, l.w_o.streams_dev, l.w_o.s_row_dev,
                                     l.w_o.sign_in_dev, l.w_o.sign_out_dev, d_proj_,
                                     M, l.w_o.N, l.w_o.K, l.w_o.unit, l.w_o.rot_in, l.w_o.rot_out, stream);
        if (!ok(st)) return st;
        st = launch_add_bf16(d_x_, d_proj_, d_x_, M * h, stream);
        if (!ok(st)) return st;

        // Pre-FFN RMSNorm
        st = launch_rmsnorm_bf16(d_x_, l.ffn_norm_w, d_norm_, M, h, cfg_.rms_norm_eps, 0.0f, 1.0f, stream);
        if (!ok(st)) return st;

        // Fused GateUp -> SwiGLU -> Down -> Residual Add
        st = launch_fitq_linear_bf16(l.w_gate_up.code, d_norm_, l.w_gate_up.streams_dev, l.w_gate_up.s_row_dev,
                                     l.w_gate_up.sign_in_dev, l.w_gate_up.sign_out_dev, d_gate_up_,
                                     M, l.w_gate_up.N, l.w_gate_up.K, l.w_gate_up.unit, l.w_gate_up.rot_in, l.w_gate_up.rot_out, stream);
        if (!ok(st)) return st;
        st = launch_silu_mul_bf16(d_gate_up_, d_swiglu_, M, inter, stream);
        if (!ok(st)) return st;
        st = launch_fitq_linear_bf16(l.w_down.code, d_swiglu_, l.w_down.streams_dev, l.w_down.s_row_dev,
                                     l.w_down.sign_in_dev, l.w_down.sign_out_dev, d_proj_,
                                     M, l.w_down.N, l.w_down.K, l.w_down.unit, l.w_down.rot_in, l.w_down.rot_out, stream);
        if (!ok(st)) return st;
        st = launch_add_bf16(d_x_, d_proj_, d_x_, M * h, stream);
        if (!ok(st)) return st;
    }

    // 3. Final RMSNorm on last token only -> LM Head -> GPU Argmax Sampler
    const auto* last_x = static_cast<const uint16_t*>(d_x_) + static_cast<size_t>((M - 1) * h);
    st = launch_rmsnorm_bf16(last_x, final_norm_w_, d_norm_, 1, h, cfg_.rms_norm_eps, 0.0f, 1.0f, stream);
    if (!ok(st)) return st;

    st = launch_fitq_linear_bf16(lm_head_.code, d_norm_, lm_head_.streams_dev, lm_head_.s_row_dev,
                                 lm_head_.sign_in_dev, lm_head_.sign_out_dev, d_logits_,
                                 1, lm_head_.N, lm_head_.K, lm_head_.unit, lm_head_.rot_in, lm_head_.rot_out, stream);
    if (!ok(st)) return st;

    st = launch_argmax_bf16(d_logits_, d_next_tok_, cfg_.vocab_size, stream);
    if (!ok(st)) return st;

    cudaMemcpyAsync(&next_token_out, d_next_tok_, sizeof(int32_t), cudaMemcpyDeviceToHost, cu_stream);
    return ctx_->sync_stream(stream);
}

Status ModelRunner::generate(const std::string& prompt, int max_new_tokens, GenerateResult& out) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!loaded_) return Status::InvalidArg;
    max_new_tokens = std::clamp(max_new_tokens, 1, 256);

    out = {};
    out.prompt_tokens = tokenizer_.encode(prompt.empty() ? "Hello" : prompt);
    if (static_cast<int32_t>(out.prompt_tokens.size()) + max_new_tokens > cfg_.max_seq_len) {
        out.prompt_tokens.resize(static_cast<size_t>(std::max(1, cfg_.max_seq_len - max_new_tokens)));
    }

    auto cu_stream = static_cast<cudaStream_t>(ctx_->streams().compute_stream);
    cudaEvent_t ev_start, ev_prefill, ev_end;
    cudaEventCreate(&ev_start);
    cudaEventCreate(&ev_prefill);
    cudaEventCreate(&ev_end);

    cudaEventRecord(ev_start, cu_stream);
    int32_t next_tok = 0;
    Status st = forward_tokens(out.prompt_tokens, 0, next_tok);
    if (!ok(st)) {
        cudaEventDestroy(ev_start); cudaEventDestroy(ev_prefill); cudaEventDestroy(ev_end);
        return st;
    }
    cudaEventRecord(ev_prefill, cu_stream);
    out.output_tokens.push_back(next_tok);

    int32_t cur_pos = static_cast<int32_t>(out.prompt_tokens.size());
    for (int step = 1; step < max_new_tokens; ++step) {
        if (next_tok == tokenizer_.eos_id()) break;
        std::vector<int32_t> one = {next_tok};
        st = forward_tokens(one, cur_pos++, next_tok);
        if (!ok(st)) break;
        out.output_tokens.push_back(next_tok);
    }

    cudaEventRecord(ev_end, cu_stream);
    cudaEventSynchronize(ev_end);

    float ms_ttft = 0.0f, ms_total = 0.0f;
    cudaEventElapsedTime(&ms_ttft, ev_start, ev_prefill);
    cudaEventElapsedTime(&ms_total, ev_start, ev_end);
    cudaEventDestroy(ev_start);
    cudaEventDestroy(ev_prefill);
    cudaEventDestroy(ev_end);

    out.ttft_ms = ms_ttft;
    out.total_ms = ms_total;
    out.prefill_tok_s = (ms_ttft > 0.0f) ? (static_cast<double>(out.prompt_tokens.size()) * 1000.0 / ms_ttft) : 0.0;
    double decode_ms = std::max(0.001, static_cast<double>(ms_total - ms_ttft));
    size_t dec_toks = out.output_tokens.size() > 1 ? (out.output_tokens.size() - 1) : 1;
    out.decode_tok_s = static_cast<double>(dec_toks) * 1000.0 / decode_ms;
    out.text = tokenizer_.decode(out.output_tokens);

    ++total_requests_;
    total_prompt_tokens_ += out.prompt_tokens.size();
    total_generated_tokens_ += out.output_tokens.size();
    last_ttft_ms_ = out.ttft_ms;
    last_prefill_tok_s_ = out.prefill_tok_s;
    last_decode_tok_s_ = out.decode_tok_s;
    return st;
}

Status ModelRunner::run_live_benchmark(BenchSnapshot& out) {
    std::lock_guard<std::mutex> lk(mu_);
    auto stream = ctx_->streams().compute_stream;
    auto cu_stream = static_cast<cudaStream_t>(stream);

    const int64_t N = 4096, K = 4096;
    const FitqCodeSpec* sp4 = fitq_code_spec(FitqCodeType::T4);
    const FitqCodeSpec* sp2 = fitq_code_spec(FitqCodeType::T2);
    const size_t n_tiles = static_cast<size_t>((N / 16) * (K / 16));

    uint32_t *d_st4 = nullptr, *d_st2 = nullptr, *d_sin = nullptr, *d_sout = nullptr;
    uint16_t* d_srow = nullptr;
    void *dx1 = nullptr, *dx64 = nullptr, *dy1 = nullptr, *dy64 = nullptr;

    cudaMalloc(&d_st4, n_tiles * sp4->W * 4);
    cudaMalloc(&d_st2, n_tiles * sp2->W * 4);
    cudaMalloc(&d_sin, (K / 32) * 4);
    cudaMalloc(&d_sout, (N / 32) * 4);
    cudaMalloc(&d_srow, N * 2);
    cudaMalloc(&dx1, K * 2);
    cudaMalloc(&dx64, 64 * K * 2);
    cudaMalloc(&dy1, N * 2);
    cudaMalloc(&dy64, 64 * N * 2);
    cudaMemset(d_st4, 0x5A, n_tiles * sp4->W * 4);
    cudaMemset(d_st2, 0x5A, n_tiles * sp2->W * 4);
    cudaMemset(d_sin, 0xAA, (K / 32) * 4);
    cudaMemset(d_sout, 0x55, (N / 32) * 4);
    cudaMemset(d_srow, 0x3C, N * 2);
    cudaMemset(dx1, 0, K * 2);
    cudaMemset(dx64, 0, 64 * K * 2);

    cudaEvent_t t0, t1;
    cudaEventCreate(&t0);
    cudaEventCreate(&t1);
    const int iters = 15;

    // FITQ t4 decode
    launch_fitq_linear_bf16(FitqCodeType::T4, dx1, d_st4, d_srow, d_sin, d_sout, dy1, 1, N, K, 0.12f, 4096, 128, stream);
    ctx_->sync_stream(stream);
    cudaEventRecord(t0, cu_stream);
    for (int i = 0; i < iters; ++i)
        launch_fitq_linear_bf16(FitqCodeType::T4, dx1, d_st4, d_srow, d_sin, d_sout, dy1, 1, N, K, 0.12f, 4096, 128, stream);
    cudaEventRecord(t1, cu_stream);
    cudaEventSynchronize(t1);
    float ms_t4_m1 = 0.0f;
    cudaEventElapsedTime(&ms_t4_m1, t0, t1);

    // FITQ t2 decode
    launch_fitq_linear_bf16(FitqCodeType::T2, dx1, d_st2, d_srow, d_sin, d_sout, dy1, 1, N, K, 0.018f, 4096, 128, stream);
    ctx_->sync_stream(stream);
    cudaEventRecord(t0, cu_stream);
    for (int i = 0; i < iters; ++i)
        launch_fitq_linear_bf16(FitqCodeType::T2, dx1, d_st2, d_srow, d_sin, d_sout, dy1, 1, N, K, 0.018f, 4096, 128, stream);
    cudaEventRecord(t1, cu_stream);
    cudaEventSynchronize(t1);
    float ms_t2_m1 = 0.0f;
    cudaEventElapsedTime(&ms_t2_m1, t0, t1);

    // FITQ t4 prefill M=64
    launch_fitq_linear_bf16(FitqCodeType::T4, dx64, d_st4, d_srow, d_sin, d_sout, dy64, 64, N, K, 0.12f, 4096, 128, stream);
    ctx_->sync_stream(stream);
    cudaEventRecord(t0, cu_stream);
    for (int i = 0; i < iters; ++i)
        launch_fitq_linear_bf16(FitqCodeType::T4, dx64, d_st4, d_srow, d_sin, d_sout, dy64, 64, N, K, 0.12f, 4096, 128, stream);
    cudaEventRecord(t1, cu_stream);
    cudaEventSynchronize(t1);
    float ms_t4_m64 = 0.0f;
    cudaEventElapsedTime(&ms_t4_m64, t0, t1);

    // PCIe H2D Expert Streaming (4 x 16 MiB = 64 MiB)
    const size_t exp_bytes = 16ULL * 1024ULL * 1024ULL;
    PinnedHostPool bpool(4 * exp_bytes);
    ExpertStreamingCache bcache(ctx_, 2, exp_bytes);
    for (uint32_t e = 0; e < 4; ++e) {
        void* hp = bpool.acquire("b_" + std::to_string(e), exp_bytes, true);
        std::memset(hp, static_cast<int>(e + 1), exp_bytes);
        bcache.register_host_expert(0, e, hp);
    }
    cudaEventRecord(t0, static_cast<cudaStream_t>(ctx_->streams().h2d_stream));
    for (uint32_t e = 0; e < 4; ++e) {
        bcache.fetch_expert_async(0, e);
        bcache.wait_expert_ready(0, e, stream);
        bcache.mark_expert_consumed(0, e, stream);
    }
    cudaEventRecord(t1, static_cast<cudaStream_t>(ctx_->streams().h2d_stream));
    cudaEventSynchronize(t1);
    float ms_pcie = 0.0f;
    cudaEventElapsedTime(&ms_pcie, t0, t1);

    out.fitq_t4_decode_ms = ms_t4_m1 / iters;
    out.fitq_t4_decode_gbps = (static_cast<double>(n_tiles * sp4->W * 4)) / (out.fitq_t4_decode_ms * 1e6);
    out.fitq_t2_decode_ms = ms_t2_m1 / iters;
    out.fitq_t2_decode_gbps = (static_cast<double>(n_tiles * sp2->W * 4)) / (out.fitq_t2_decode_ms * 1e6);
    out.fitq_t4_prefill_ms = ms_t4_m64 / iters;
    out.fitq_t4_prefill_tflops = (2.0 * 64.0 * N * K) / (out.fitq_t4_prefill_ms * 1e9);
    out.pcie_h2d_ms = ms_pcie;
    out.pcie_h2d_gbps = (4.0 * static_cast<double>(exp_bytes)) / (ms_pcie * 1e6);
    out.valid = true;
    last_bench_ = out;

    cudaFree(d_st4); cudaFree(d_st2); cudaFree(d_sin); cudaFree(d_sout); cudaFree(d_srow);
    cudaFree(dx1); cudaFree(dx64); cudaFree(dy1); cudaFree(dy64);
    cudaEventDestroy(t0); cudaEventDestroy(t1);
    return Status::Ok;
}

TelemetrySnapshot ModelRunner::telemetry() const {
    std::lock_guard<std::mutex> lk(mu_);
    TelemetrySnapshot snap;
    snap.gpu_name = gpu_name_;
    snap.sm_major = ctx_->facts().sm_major;
    snap.sm_minor = ctx_->facts().sm_minor;
    snap.p2p_available = ctx_->facts().p2p_available;

    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        snap.vram_total_bytes = total_b;
        snap.vram_used_bytes = total_b - free_b;
    } else {
        snap.vram_total_bytes = ctx_->facts().vram_bytes;
        snap.vram_used_bytes = 0;
    }

    snap.model = cfg_;
    snap.tokenizer_mode = tokenizer_.mode();
    snap.model_loaded = loaded_;
    snap.total_requests = total_requests_;
    snap.total_prompt_tokens = total_prompt_tokens_;
    snap.total_generated_tokens = total_generated_tokens_;
    snap.last_ttft_ms = last_ttft_ms_;
    snap.last_prefill_tok_s = last_prefill_tok_s_;
    snap.last_decode_tok_s = last_decode_tok_s_;
    snap.last_bench = last_bench_;
    return snap;
}

}  // namespace streamwork
