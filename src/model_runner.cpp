#include "streamwork/model_runner.hpp"
#include "streamwork/kernels.hpp"

#include <algorithm>
#include <chrono>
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

    auto alloc = [&](void** p, size_t bytes) -> bool {
        return ok(ctx_->vram_alloc(p, bytes));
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
    auto safe_free = [&](auto*& p) {
        if (p) { ctx_->vram_free(p); p = nullptr; }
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
    if (emb_u8_dev_) { ctx_->vram_free(emb_u8_dev_); emb_u8_dev_ = nullptr; }
    if (emb_scale_dev_) { ctx_->vram_free(emb_scale_dev_); emb_scale_dev_ = nullptr; }
    if (lm_head_bf16_dev_ && lm_head_bf16_dev_ != emb_bf16_dev_) { ctx_->vram_free(lm_head_bf16_dev_); }
    lm_head_bf16_dev_ = nullptr;
    if (emb_bf16_dev_) { ctx_->vram_free(emb_bf16_dev_); emb_bf16_dev_ = nullptr; }
    if (final_norm_w_) { ctx_->vram_free(final_norm_w_); final_norm_w_ = nullptr; }
    free_fitq_matrix(lm_head_);
    for (int s = 0; s < 2; ++s) {
        if (layer_slab_dev_[s]) { ctx_->vram_free(layer_slab_dev_[s]); layer_slab_dev_[s] = nullptr; }
        if (slab_ready_ev_[s]) { ctx_->destroy_event(slab_ready_ev_[s]); slab_ready_ev_[s] = nullptr; }
        if (slab_done_ev_[s]) { ctx_->destroy_event(slab_done_ev_[s]); slab_done_ev_[s] = nullptr; }
    }
    for (auto& l : layers_) {
        if (l.host_slab) cudaFreeHost(l.host_slab);
        if (l.attn_norm_w) ctx_->vram_free(l.attn_norm_w);
        if (l.ffn_norm_w) ctx_->vram_free(l.ffn_norm_w);
        if (l.q_norm_w) ctx_->vram_free(l.q_norm_w);
        if (l.k_norm_w) ctx_->vram_free(l.k_norm_w);
        if (l.bf16_q) ctx_->vram_free(l.bf16_q);
        if (l.bf16_k) ctx_->vram_free(l.bf16_k);
        if (l.bf16_v) ctx_->vram_free(l.bf16_v);
        if (l.bf16_o) ctx_->vram_free(l.bf16_o);
        if (l.bf16_gate) ctx_->vram_free(l.bf16_gate);
        if (l.bf16_up) ctx_->vram_free(l.bf16_up);
        if (l.bf16_down) ctx_->vram_free(l.bf16_down);
        if (l.k_cache) ctx_->vram_free(l.k_cache);
        if (l.v_cache) ctx_->vram_free(l.v_cache);
        free_fitq_matrix(l.w_q);
        free_fitq_matrix(l.w_k);
        free_fitq_matrix(l.w_v);
        free_fitq_matrix(l.w_o);
        free_fitq_matrix(l.w_gate_up);
        free_fitq_matrix(l.w_down);
    }
    layers_.clear();
    slab_layout_ = {};
    resident_layers_ = 0;
    streamed_layers_ = 0;
    bf16_weights_mode_ = false;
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
    if (ff.tensors().empty()) return Status::FormatError;
    return Status::Unsupported;
}

Status ModelRunner::load_qwen_safetensors(const std::string& safetensors_path, const std::string& tokenizer_path) {
    unload();
    std::lock_guard<std::mutex> lk(mu_);

    SafetensorsFile sf;
    Status st = sf.open(safetensors_path);
    if (!ok(st)) return st;

    const SafetensorRecord* emb_rec = sf.find_tensor("model.embed_tokens.weight");
    const SafetensorRecord* norm_rec = sf.find_tensor("model.norm.weight");
    const SafetensorRecord* q0_rec = sf.find_tensor("model.layers.0.self_attn.q_proj.weight");
    const SafetensorRecord* k0_rec = sf.find_tensor("model.layers.0.self_attn.k_proj.weight");
    const SafetensorRecord* g0_rec = sf.find_tensor("model.layers.0.mlp.gate_proj.weight");
    if (!emb_rec || !norm_rec || !q0_rec || !k0_rec || !g0_rec ||
        emb_rec->dtype != DType::BF16 || q0_rec->dtype != DType::BF16) {
        return Status::FormatError;
    }

    int32_t num_layers = 0;
    while (sf.find_tensor("model.layers." + std::to_string(num_layers) + ".input_layernorm.weight") != nullptr) {
        ++num_layers;
    }
    if (num_layers <= 0) return Status::FormatError;

    const SafetensorRecord* qn0 = sf.find_tensor("model.layers.0.self_attn.q_norm.weight");
    const int32_t head_dim = (qn0 && !qn0->shape.empty()) ? static_cast<int32_t>(qn0->shape[0]) : 128;

    cfg_ = {};
    size_t slash = safetensors_path.find_last_of("/\\");
    cfg_.name = (slash != std::string::npos) ? safetensors_path.substr(slash + 1) : safetensors_path;
    cfg_.mode = "safetensors-bf16-llm";
    cfg_.vocab_size = static_cast<int32_t>(emb_rec->shape[0]);
    cfg_.hidden_size = static_cast<int32_t>(emb_rec->shape[1]);
    cfg_.intermediate_size = static_cast<int32_t>(g0_rec->shape[0]);
    cfg_.num_layers = num_layers;
    cfg_.head_dim = head_dim;
    cfg_.num_heads = static_cast<int32_t>(q0_rec->shape[0]) / head_dim;
    cfg_.num_kv_heads = static_cast<int32_t>(k0_rec->shape[0]) / head_dim;
    cfg_.max_seq_len = 1024;
    cfg_.rms_norm_eps = 1e-6f;
    cfg_.rope_theta = 1000000.0f;

    if (!tokenizer_path.empty()) {
        if (!ok(tokenizer_.load_hf_json(tokenizer_path))) tokenizer_.init_byte_fallback(cfg_.vocab_size);
    } else {
        tokenizer_.init_byte_fallback(cfg_.vocab_size);
    }

    st = alloc_activations();
    if (!ok(st)) return st;

    auto upload_bf16 = [&](const std::string& name, void** dst_dev) -> Status {
        const SafetensorRecord* r = sf.find_tensor(name);
        if (!r || r->dtype != DType::BF16) return Status::NotFound;
        std::vector<uint8_t> buf;
        Status rs = sf.read_tensor(*r, buf);
        if (!ok(rs)) return rs;
        rs = ctx_->vram_alloc(dst_dev, buf.size());
        if (!ok(rs)) return rs;
        if (cudaMemcpy(*dst_dev, buf.data(), buf.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
            return Status::DeviceError;
        }
        return Status::Ok;
    };

    if (!ok(upload_bf16("model.embed_tokens.weight", &emb_bf16_dev_)) ||
        !ok(upload_bf16("model.norm.weight", &final_norm_w_))) {
        return Status::DeviceError;
    }
    if (sf.find_tensor("lm_head.weight") != nullptr) {
        if (!ok(upload_bf16("lm_head.weight", &lm_head_bf16_dev_))) return Status::DeviceError;
    } else {
        lm_head_bf16_dev_ = emb_bf16_dev_;  // tied embeddings (Qwen3)
    }

    // Compute contiguous layer slab layout for pinned-RAM -> 2-slot VRAM streaming
    auto align256 = [](size_t x) { return (x + 255u) & ~size_t(255u); };
    auto rec_bytes = [&](const std::string& name) -> size_t {
        const SafetensorRecord* r = sf.find_tensor(name);
        return r ? static_cast<size_t>(r->nbytes) : 0;
    };
    slab_layout_ = {};
    size_t off = 0;
    auto add_field = [&](size_t sz, size_t& f_off, size_t& f_sz) {
        f_off = off;
        f_sz = sz;
        off = align256(off + sz);
    };
    add_field(rec_bytes("model.layers.0.input_layernorm.weight"), slab_layout_.off_attn_norm, slab_layout_.sz_attn_norm);
    add_field(rec_bytes("model.layers.0.post_attention_layernorm.weight"), slab_layout_.off_ffn_norm, slab_layout_.sz_ffn_norm);
    add_field(rec_bytes("model.layers.0.self_attn.q_norm.weight"), slab_layout_.off_q_norm, slab_layout_.sz_q_norm);
    add_field(rec_bytes("model.layers.0.self_attn.k_norm.weight"), slab_layout_.off_k_norm, slab_layout_.sz_k_norm);
    add_field(rec_bytes("model.layers.0.self_attn.q_proj.weight"), slab_layout_.off_q, slab_layout_.sz_q);
    add_field(rec_bytes("model.layers.0.self_attn.k_proj.weight"), slab_layout_.off_k, slab_layout_.sz_k);
    add_field(rec_bytes("model.layers.0.self_attn.v_proj.weight"), slab_layout_.off_v, slab_layout_.sz_v);
    add_field(rec_bytes("model.layers.0.self_attn.o_proj.weight"), slab_layout_.off_o, slab_layout_.sz_o);
    add_field(rec_bytes("model.layers.0.mlp.gate_proj.weight"), slab_layout_.off_gate, slab_layout_.sz_gate);
    add_field(rec_bytes("model.layers.0.mlp.up_proj.weight"), slab_layout_.off_up, slab_layout_.sz_up);
    add_field(rec_bytes("model.layers.0.mlp.down_proj.weight"), slab_layout_.off_down, slab_layout_.sz_down);
    slab_layout_.total_bytes = off;

    const int64_t kv_dim = static_cast<int64_t>(cfg_.num_kv_heads) * cfg_.head_dim;
    const size_t kv_bytes = static_cast<size_t>(cfg_.max_seq_len) * static_cast<size_t>(kv_dim) * 2;
    layers_.resize(static_cast<size_t>(num_layers));

    // Pre-allocate KV caches for all layers first (small & persistent)
    for (int i = 0; i < num_layers; ++i) {
        auto& l = layers_[static_cast<size_t>(i)];
        if (!ok(ctx_->vram_alloc(&l.k_cache, kv_bytes)) ||
            !ok(ctx_->vram_alloc(&l.v_cache, kv_bytes))) {
            return Status::OutOfMemory;
        }
        cudaMemset(l.k_cache, 0, kv_bytes);
        cudaMemset(l.v_cache, 0, kv_bytes);
    }

    // Decide how many layers fit permanently in VRAM vs stream from pinned host RAM
    int32_t max_resident = num_layers;
    if (ctx_->vram_budget_bytes() > 0) {
        const uint64_t used = ctx_->vram_allocated_bytes();
        const uint64_t budget = ctx_->vram_budget_bytes();
        const uint64_t all_layers_bytes = static_cast<uint64_t>(num_layers) * slab_layout_.total_bytes;
        if (used + all_layers_bytes > budget) {
            // Reserve 2 VRAM slab slots for double-buffered async streaming + 64 MiB safety headroom
            const uint64_t slab_reserve = 2ULL * slab_layout_.total_bytes + 64ULL * 1024ULL * 1024ULL;
            if (used + slab_reserve > budget) return Status::OutOfMemory;
            max_resident = static_cast<int32_t>((budget - used - slab_reserve) / slab_layout_.total_bytes);
        }
    }

    if (max_resident < num_layers) {
        for (int s = 0; s < 2; ++s) {
            if (!ok(ctx_->vram_alloc(&layer_slab_dev_[s], slab_layout_.total_bytes))) return Status::OutOfMemory;
            slab_ready_ev_[s] = ctx_->create_event();
            slab_done_ev_[s] = ctx_->create_event();
        }
    }

    resident_layers_ = 0;
    streamed_layers_ = 0;
    for (int i = 0; i < num_layers; ++i) {
        auto& l = layers_[static_cast<size_t>(i)];
        std::string pfx = "model.layers." + std::to_string(i) + ".";
        if (i < max_resident) {
            l.streamed = false;
            if (!ok(upload_bf16(pfx + "input_layernorm.weight", &l.attn_norm_w)) ||
                !ok(upload_bf16(pfx + "post_attention_layernorm.weight", &l.ffn_norm_w)) ||
                !ok(upload_bf16(pfx + "self_attn.q_proj.weight", &l.bf16_q)) ||
                !ok(upload_bf16(pfx + "self_attn.k_proj.weight", &l.bf16_k)) ||
                !ok(upload_bf16(pfx + "self_attn.v_proj.weight", &l.bf16_v)) ||
                !ok(upload_bf16(pfx + "self_attn.o_proj.weight", &l.bf16_o)) ||
                !ok(upload_bf16(pfx + "mlp.gate_proj.weight", &l.bf16_gate)) ||
                !ok(upload_bf16(pfx + "mlp.up_proj.weight", &l.bf16_up)) ||
                !ok(upload_bf16(pfx + "mlp.down_proj.weight", &l.bf16_down))) {
                return Status::DeviceError;
            }
            if (sf.find_tensor(pfx + "self_attn.q_norm.weight")) upload_bf16(pfx + "self_attn.q_norm.weight", &l.q_norm_w);
            if (sf.find_tensor(pfx + "self_attn.k_norm.weight")) upload_bf16(pfx + "self_attn.k_norm.weight", &l.k_norm_w);
            ++resident_layers_;
        } else {
            l.streamed = true;
            if (cudaHostAlloc(&l.host_slab, slab_layout_.total_bytes, cudaHostAllocDefault) != cudaSuccess) {
                return Status::OutOfMemory;
            }
            auto* base = static_cast<uint8_t*>(l.host_slab);
            auto read_into_slab = [&](const std::string& name, size_t f_off, size_t f_sz) -> Status {
                if (f_sz == 0) return Status::Ok;
                const SafetensorRecord* r = sf.find_tensor(name);
                if (!r) return Status::NotFound;
                return sf.read_tensor_into(*r, base + f_off, f_sz);
            };
            if (!ok(read_into_slab(pfx + "input_layernorm.weight", slab_layout_.off_attn_norm, slab_layout_.sz_attn_norm)) ||
                !ok(read_into_slab(pfx + "post_attention_layernorm.weight", slab_layout_.off_ffn_norm, slab_layout_.sz_ffn_norm)) ||
                !ok(read_into_slab(pfx + "self_attn.q_norm.weight", slab_layout_.off_q_norm, slab_layout_.sz_q_norm)) ||
                !ok(read_into_slab(pfx + "self_attn.k_norm.weight", slab_layout_.off_k_norm, slab_layout_.sz_k_norm)) ||
                !ok(read_into_slab(pfx + "self_attn.q_proj.weight", slab_layout_.off_q, slab_layout_.sz_q)) ||
                !ok(read_into_slab(pfx + "self_attn.k_proj.weight", slab_layout_.off_k, slab_layout_.sz_k)) ||
                !ok(read_into_slab(pfx + "self_attn.v_proj.weight", slab_layout_.off_v, slab_layout_.sz_v)) ||
                !ok(read_into_slab(pfx + "self_attn.o_proj.weight", slab_layout_.off_o, slab_layout_.sz_o)) ||
                !ok(read_into_slab(pfx + "mlp.gate_proj.weight", slab_layout_.off_gate, slab_layout_.sz_gate)) ||
                !ok(read_into_slab(pfx + "mlp.up_proj.weight", slab_layout_.off_up, slab_layout_.sz_up)) ||
                !ok(read_into_slab(pfx + "mlp.down_proj.weight", slab_layout_.off_down, slab_layout_.sz_down))) {
                return Status::IoError;
            }
            ++streamed_layers_;
        }
    }

    if (streamed_layers_ > 0) cfg_.mode = "safetensors-bf16-streamed";
    bf16_weights_mode_ = true;
    loaded_ = true;
    return Status::Ok;
}

Status ModelRunner::probe_safetensors_gpu(const std::string& safetensors_path, SafetensorsProbeResult& out) {
    out = {};
    out.path = safetensors_path;

    SafetensorsFile sf;
    Status st = sf.open(safetensors_path);
    if (!ok(st)) return st;

    out.file_bytes = sf.file_size();
    out.tensor_count = sf.tensors().size();

    // Pick a large representative 2D projection weight (preferring BF16 or I8 with weight_scale)
    const SafetensorRecord* best = nullptr;
    for (const auto& kv : sf.tensors()) {
        const auto& r = kv.second;
        if (r.shape.size() != 2) continue;
        if (r.dtype != DType::BF16 && r.dtype != DType::I8) continue;
        if (r.shape[0] < 512 || r.shape[1] < 512) continue;
        if ((r.shape[0] % 16) != 0 || (r.shape[1] % 16) != 0) continue;
        if (!best || (r.nbytes > best->nbytes && r.nbytes <= 128ULL * 1024ULL * 1024ULL)) {
            best = &r;
        }
    }
    if (!best) return Status::NotFound;

    out.tested_tensor = best->name;
    out.tested_dtype = best->dtype_str;
    out.N = best->shape[0];
    out.K = best->shape[1];

    // Stream from NVMe (DirectIOReader) -> PinnedHostPool -> RTX 5090 VRAM over PCIe
    PinnedHostPool pool(best->nbytes + 1024 * 1024);
    void* h_pinned = pool.acquire("probe_w", static_cast<size_t>(best->nbytes), true);
    if (!h_pinned) return Status::OutOfMemory;

    void* d_w = nullptr;
    if (!ok(ctx_->vram_alloc(&d_w, static_cast<size_t>(best->nbytes)))) return Status::OutOfMemory;

    auto t_io0 = std::chrono::steady_clock::now();
    st = sf.read_tensor_into(*best, h_pinned, static_cast<size_t>(best->nbytes));
    if (!ok(st)) { ctx_->vram_free(d_w); return st; }
    st = ctx_->memcpy_h2d_async(d_w, h_pinned, static_cast<size_t>(best->nbytes), ctx_->streams().h2d_stream);
    if (!ok(st)) { ctx_->vram_free(d_w); return st; }
    ctx_->sync_stream(ctx_->streams().h2d_stream);
    auto t_io1 = std::chrono::steady_clock::now();

    out.io_stream_ms = std::chrono::duration<double, std::milli>(t_io1 - t_io0).count();
    out.io_stream_gbps = (out.io_stream_ms > 0.0) ? (static_cast<double>(best->nbytes) / (out.io_stream_ms * 1e6)) : 0.0;

    // Optional per-row scale for I8 weights (ComfyUI int8_convrot)
    float* d_scale = nullptr;
    if (best->dtype == DType::I8) {
        std::string sc_name = best->name;
        size_t pos = sc_name.rfind(".weight");
        if (pos != std::string::npos) sc_name.replace(pos, 7, ".weight_scale");
        const SafetensorRecord* sc_rec = sf.find_tensor(sc_name);
        if (sc_rec && sc_rec->dtype == DType::F32 && sc_rec->nbytes >= static_cast<uint64_t>(out.N) * 4) {
            std::vector<uint8_t> sc_buf;
            if (ok(sf.read_tensor(*sc_rec, sc_buf))) {
                if (ok(ctx_->vram_alloc(reinterpret_cast<void**>(&d_scale), sc_buf.size()))) {
                    cudaMemcpy(d_scale, sc_buf.data(), sc_buf.size(), cudaMemcpyHostToDevice);
                }
            }
        }
    }

    // Execute real GPU Tensor Core GEMM (M=16) against the streamed weights
    const int64_t M = 16;
    std::vector<uint16_t> h_a(static_cast<size_t>(M * out.K), f32_to_bf16(0.125f));
    void *d_a = nullptr, *d_y = nullptr;
    if (!ok(ctx_->vram_alloc(&d_a, h_a.size() * 2)) ||
        !ok(ctx_->vram_alloc(&d_y, static_cast<size_t>(M * out.N) * 2))) {
        if (d_a) ctx_->vram_free(d_a);
        if (d_scale) ctx_->vram_free(d_scale);
        ctx_->vram_free(d_w);
        return Status::OutOfMemory;
    }
    cudaMemcpy(d_a, h_a.data(), h_a.size() * 2, cudaMemcpyHostToDevice);

    auto stream = ctx_->streams().compute_stream;
    auto cu_stream = static_cast<cudaStream_t>(stream);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);

    auto run_op = [&]() -> Status {
        if (best->dtype == DType::BF16) {
            return launch_gemm_nt_bf16(d_a, d_w, d_y, M, out.N, out.K, stream);
        }
        return launch_gemm_nt_i8_perrow_bf16(d_a, static_cast<const int8_t*>(d_w), d_scale, d_y, M, out.N, out.K, stream);
    };

    st = run_op();  // warmup
    ctx_->sync_stream(stream);
    const int iters = 10;
    cudaEventRecord(e0, cu_stream);
    for (int i = 0; i < iters; ++i) st = run_op();
    cudaEventRecord(e1, cu_stream);
    cudaEventSynchronize(e1);

    float gemm_ms = 0.0f;
    cudaEventElapsedTime(&gemm_ms, e0, e1);
    out.gpu_gemm_ms = gemm_ms / iters;
    out.gpu_gemm_tflops = (2.0 * M * out.N * out.K) / (out.gpu_gemm_ms * 1e9);

    std::vector<uint16_t> h_y(static_cast<size_t>(M * out.N));
    cudaMemcpy(h_y.data(), d_y, h_y.size() * 2, cudaMemcpyDeviceToHost);
    double l2_sq = 0.0;
    bool all_finite = true;
    for (uint16_t v : h_y) {
        float f = bf16_to_f32(v);
        if (!std::isfinite(f)) { all_finite = false; break; }
        l2_sq += static_cast<double>(f) * f;
    }
    out.output_l2 = std::sqrt(l2_sq);
    out.finite_ok = ok(st) && all_finite && out.output_l2 > 0.0;

    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    ctx_->vram_free(d_a);
    ctx_->vram_free(d_y);
    if (d_scale) ctx_->vram_free(d_scale);
    ctx_->vram_free(d_w);
    return out.finite_ok ? Status::Ok : Status::DeviceError;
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

    // 1. Embedding lookup (BF16 Safetensors or FITQ int8row)
    Status st = bf16_weights_mode_
        ? launch_embed_lookup_bf16(d_tokens_, emb_bf16_dev_, d_x_, M, cfg_.hidden_size, cfg_.vocab_size, stream)
        : launch_embed_lookup_int8row_bf16(d_tokens_, emb_u8_dev_, emb_scale_dev_, d_x_, M, cfg_.hidden_size, cfg_.vocab_size, stream);
    if (!ok(st)) return st;

    const int64_t h = cfg_.hidden_size;
    const int64_t inter = cfg_.intermediate_size;
    const int64_t q_dim = static_cast<int64_t>(cfg_.num_heads) * cfg_.head_dim;
    const int64_t kv_dim = static_cast<int64_t>(cfg_.num_kv_heads) * cfg_.head_dim;
    const int64_t kv_len = start_pos + M;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg_.head_dim));

    // 2. Transformer layers (supports hybrid resident + double-buffered async PCIe layer streaming)
    auto h2d_stream = ctx_->streams().h2d_stream;
    int first_streamed = -1;
    for (int i = 0; i < static_cast<int>(layers_.size()); ++i) {
        if (layers_[static_cast<size_t>(i)].streamed) { first_streamed = i; break; }
    }
    if (first_streamed >= 0) {
        ctx_->memcpy_h2d_async(layer_slab_dev_[0], layers_[static_cast<size_t>(first_streamed)].host_slab,
                               slab_layout_.total_bytes, h2d_stream);
        ctx_->record_event(slab_ready_ev_[0], h2d_stream);
    }

    for (int li = 0; li < static_cast<int>(layers_.size()); ++li) {
        auto& l = layers_[static_cast<size_t>(li)];
        int slot = -1;
        void *w_attn_norm = l.attn_norm_w, *w_ffn_norm = l.ffn_norm_w;
        void *w_q_norm = l.q_norm_w, *w_k_norm = l.k_norm_w;
        void *w_q = l.bf16_q, *w_k = l.bf16_k, *w_v = l.bf16_v, *w_o = l.bf16_o;
        void *w_gate = l.bf16_gate, *w_up = l.bf16_up, *w_down = l.bf16_down;

        if (l.streamed) {
            slot = (li - first_streamed) & 1;
            // Prefetch next streamed layer into the alternate VRAM slab slot while computing this layer
            if (li + 1 < static_cast<int>(layers_.size()) && layers_[static_cast<size_t>(li + 1)].streamed) {
                int next_slot = slot ^ 1;
                if (li > first_streamed) ctx_->wait_event(h2d_stream, slab_done_ev_[next_slot]);
                ctx_->memcpy_h2d_async(layer_slab_dev_[next_slot], layers_[static_cast<size_t>(li + 1)].host_slab,
                                       slab_layout_.total_bytes, h2d_stream);
                ctx_->record_event(slab_ready_ev_[next_slot], h2d_stream);
            }
            ctx_->wait_event(stream, slab_ready_ev_[slot]);
            auto* sb = static_cast<uint8_t*>(layer_slab_dev_[slot]);
            w_attn_norm = sb + slab_layout_.off_attn_norm;
            w_ffn_norm  = sb + slab_layout_.off_ffn_norm;
            w_q_norm    = slab_layout_.sz_q_norm ? (sb + slab_layout_.off_q_norm) : nullptr;
            w_k_norm    = slab_layout_.sz_k_norm ? (sb + slab_layout_.off_k_norm) : nullptr;
            w_q         = sb + slab_layout_.off_q;
            w_k         = sb + slab_layout_.off_k;
            w_v         = sb + slab_layout_.off_v;
            w_o         = sb + slab_layout_.off_o;
            w_gate      = sb + slab_layout_.off_gate;
            w_up        = sb + slab_layout_.off_up;
            w_down      = sb + slab_layout_.off_down;
        }

        st = launch_rmsnorm_bf16(d_x_, w_attn_norm, d_norm_, M, h, cfg_.rms_norm_eps, 0.0f, 1.0f, stream);
        if (!ok(st)) return st;

        if (bf16_weights_mode_) {
            st = launch_gemm_nt_bf16(d_norm_, w_q, d_q_, M, q_dim, h, stream);
            if (!ok(st)) return st;
            st = launch_gemm_nt_bf16(d_norm_, w_k, d_k_, M, kv_dim, h, stream);
            if (!ok(st)) return st;
            st = launch_gemm_nt_bf16(d_norm_, w_v, d_v_, M, kv_dim, h, stream);
            if (!ok(st)) return st;
            if (w_q_norm) {
                st = launch_rmsnorm_bf16(d_q_, w_q_norm, d_q_, M * cfg_.num_heads, cfg_.head_dim, cfg_.rms_norm_eps, 0.0f, 1.0f, stream);
                if (!ok(st)) return st;
            }
            if (w_k_norm) {
                st = launch_rmsnorm_bf16(d_k_, w_k_norm, d_k_, M * cfg_.num_kv_heads, cfg_.head_dim, cfg_.rms_norm_eps, 0.0f, 1.0f, stream);
                if (!ok(st)) return st;
            }
        } else {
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
        }

        st = launch_rope_neox_bf16(d_q_, d_positions_, M, cfg_.num_heads, 0, cfg_.head_dim, cfg_.head_dim,
                                   cfg_.rope_theta, 1.0f, stream);
        if (!ok(st)) return st;
        st = launch_rope_neox_bf16(d_k_, d_positions_, M, cfg_.num_kv_heads, 0, cfg_.head_dim, cfg_.head_dim,
                                   cfg_.rope_theta, 1.0f, stream);
        if (!ok(st)) return st;

        st = launch_kv_store_bf16(d_k_, d_v_, d_positions_, l.k_cache, l.v_cache,
                                  M, cfg_.num_kv_heads, cfg_.head_dim, cfg_.max_seq_len, stream);
        if (!ok(st)) return st;

        st = launch_gqa_causal_bf16(d_q_, l.k_cache, l.v_cache, d_positions_, d_attn_out_,
                                    M, cfg_.num_heads, cfg_.num_kv_heads, cfg_.head_dim, kv_len, attn_scale, stream);
        if (!ok(st)) return st;

        if (bf16_weights_mode_) {
            st = launch_gemm_nt_bf16(d_attn_out_, w_o, d_proj_, M, h, q_dim, stream);
        } else {
            st = launch_fitq_linear_bf16(l.w_o.code, d_attn_out_, l.w_o.streams_dev, l.w_o.s_row_dev,
                                         l.w_o.sign_in_dev, l.w_o.sign_out_dev, d_proj_,
                                         M, l.w_o.N, l.w_o.K, l.w_o.unit, l.w_o.rot_in, l.w_o.rot_out, stream);
        }
        if (!ok(st)) return st;
        st = launch_add_bf16(d_x_, d_proj_, d_x_, M * h, stream);
        if (!ok(st)) return st;

        st = launch_rmsnorm_bf16(d_x_, w_ffn_norm, d_norm_, M, h, cfg_.rms_norm_eps, 0.0f, 1.0f, stream);
        if (!ok(st)) return st;

        if (bf16_weights_mode_) {
            auto* d_up_half = static_cast<uint16_t*>(d_gate_up_) + static_cast<size_t>(M * inter);
            st = launch_gemm_nt_bf16(d_norm_, w_gate, d_gate_up_, M, inter, h, stream);
            if (!ok(st)) return st;
            st = launch_gemm_nt_bf16(d_norm_, w_up, d_up_half, M, inter, h, stream);
            if (!ok(st)) return st;
            st = launch_silu_mul_split_bf16(d_gate_up_, d_up_half, d_swiglu_, M * inter, stream);
            if (!ok(st)) return st;
            st = launch_gemm_nt_bf16(d_swiglu_, w_down, d_proj_, M, h, inter, stream);
            if (!ok(st)) return st;
        } else {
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
        }
        st = launch_add_bf16(d_x_, d_proj_, d_x_, M * h, stream);
        if (!ok(st)) return st;

        if (slot >= 0) ctx_->record_event(slab_done_ev_[slot], stream);
    }

    // 3. Final RMSNorm on last token only -> LM Head -> GPU Argmax Sampler
    const auto* last_x = static_cast<const uint16_t*>(d_x_) + static_cast<size_t>((M - 1) * h);
    st = launch_rmsnorm_bf16(last_x, final_norm_w_, d_norm_, 1, h, cfg_.rms_norm_eps, 0.0f, 1.0f, stream);
    if (!ok(st)) return st;

    if (bf16_weights_mode_) {
        st = launch_gemm_nt_bf16(d_norm_, lm_head_bf16_dev_, d_logits_, 1, cfg_.vocab_size, h, stream);
    } else {
        st = launch_fitq_linear_bf16(lm_head_.code, d_norm_, lm_head_.streams_dev, lm_head_.s_row_dev,
                                     lm_head_.sign_in_dev, lm_head_.sign_out_dev, d_logits_,
                                     1, lm_head_.N, lm_head_.K, lm_head_.unit, lm_head_.rot_in, lm_head_.rot_out, stream);
    }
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

    snap.vram_budget_bytes = ctx_->vram_budget_bytes();
    snap.vram_tracked_bytes = ctx_->vram_allocated_bytes();
    snap.vram_peak_bytes = ctx_->vram_peak_bytes();
    snap.resident_layers = resident_layers_;
    snap.streamed_layers = streamed_layers_;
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
