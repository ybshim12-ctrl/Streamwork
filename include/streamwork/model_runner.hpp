#pragma once

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

#include "streamwork/fitq_format.hpp"
#include "streamwork/runtime.hpp"
#include "streamwork/safetensors.hpp"
#include "streamwork/tokenizer.hpp"
#include "streamwork/types.hpp"

namespace streamwork {

struct ModelConfig {
    std::string name = "streamwork-synthetic-fitq";
    std::string mode = "synthetic-fitq";  // "fitq-checkpoint" or "synthetic-fitq"
    FitqCodeType primary_code = FitqCodeType::T4;
    int32_t vocab_size = 512;
    int32_t hidden_size = 512;
    int32_t intermediate_size = 1024;
    int32_t num_layers = 4;
    int32_t num_heads = 8;
    int32_t num_kv_heads = 2;
    int32_t head_dim = 64;
    int32_t max_seq_len = 2048;
    float   rms_norm_eps = 1e-6f;
    float   rope_theta = 1000000.0f;
};

struct GenerateResult {
    std::string text;
    std::vector<int32_t> prompt_tokens;
    std::vector<int32_t> output_tokens;
    double ttft_ms = 0.0;
    double total_ms = 0.0;
    double prefill_tok_s = 0.0;
    double decode_tok_s = 0.0;
};

struct BenchSnapshot {
    double fitq_t4_decode_ms = 0.0;
    double fitq_t4_decode_gbps = 0.0;
    double fitq_t2_decode_ms = 0.0;
    double fitq_t2_decode_gbps = 0.0;
    double fitq_t4_prefill_ms = 0.0;
    double fitq_t4_prefill_tflops = 0.0;
    double pcie_h2d_ms = 0.0;
    double pcie_h2d_gbps = 0.0;
    bool   valid = false;
};

struct SafetensorsProbeResult {
    std::string path;
    uint64_t file_bytes = 0;
    size_t tensor_count = 0;
    std::string tested_tensor;
    std::string tested_dtype;
    int64_t N = 0;
    int64_t K = 0;
    double io_stream_ms = 0.0;
    double io_stream_gbps = 0.0;
    double gpu_gemm_ms = 0.0;
    double gpu_gemm_tflops = 0.0;
    double output_l2 = 0.0;
    bool finite_ok = false;
};

struct TelemetrySnapshot {
    std::string gpu_name;
    int32_t sm_major = 0;
    int32_t sm_minor = 0;
    uint64_t vram_total_bytes = 0;
    uint64_t vram_used_bytes = 0;
    uint64_t vram_budget_bytes = 0;
    uint64_t vram_tracked_bytes = 0;
    uint64_t vram_peak_bytes = 0;
    int32_t  resident_layers = 0;
    int32_t  streamed_layers = 0;
    int32_t p2p_available = 0;

    ModelConfig model;
    std::string tokenizer_mode;
    bool model_loaded = false;

    uint64_t total_requests = 0;
    uint64_t total_prompt_tokens = 0;
    uint64_t total_generated_tokens = 0;
    double last_ttft_ms = 0.0;
    double last_prefill_tok_s = 0.0;
    double last_decode_tok_s = 0.0;
    BenchSnapshot last_bench;
};

struct FitqMatrixGpu {
    FitqCodeType code = FitqCodeType::T4;
    int64_t N = 0;
    int64_t K = 0;
    float unit = 0.12019884f;
    int32_t rot_in = 1;
    int32_t rot_out = 1;
    uint32_t* streams_dev = nullptr;
    uint16_t* s_row_dev = nullptr;
    uint32_t* sign_in_dev = nullptr;
    uint32_t* sign_out_dev = nullptr;
    bool owns_sign_in = true;
};

struct LayerSlabLayout {
    size_t total_bytes = 0;
    size_t off_attn_norm = 0, sz_attn_norm = 0;
    size_t off_ffn_norm = 0,  sz_ffn_norm = 0;
    size_t off_q_norm = 0,    sz_q_norm = 0;
    size_t off_k_norm = 0,    sz_k_norm = 0;
    size_t off_q = 0,         sz_q = 0;
    size_t off_k = 0,         sz_k = 0;
    size_t off_v = 0,         sz_v = 0;
    size_t off_o = 0,         sz_o = 0;
    size_t off_gate = 0,      sz_gate = 0;
    size_t off_up = 0,        sz_up = 0;
    size_t off_down = 0,      sz_down = 0;
};

struct LayerGpu {
    bool streamed = false;
    void* host_slab = nullptr;    // pinned host RAM slab when streamed == true
    void* attn_norm_w = nullptr;  // BF16 [hidden]
    void* ffn_norm_w = nullptr;   // BF16 [hidden]
    void* q_norm_w = nullptr;     // optional BF16 [head_dim] (Qwen3)
    void* k_norm_w = nullptr;     // optional BF16 [head_dim] (Qwen3)
    FitqMatrixGpu w_q, w_k, w_v, w_o;
    FitqMatrixGpu w_gate_up, w_down;
    // Direct BF16 weights (for Safetensors BF16 LLM checkpoints like Qwen3-0.6B / Qwen3-4B)
    void* bf16_q = nullptr;
    void* bf16_k = nullptr;
    void* bf16_v = nullptr;
    void* bf16_o = nullptr;
    void* bf16_gate = nullptr;
    void* bf16_up = nullptr;
    void* bf16_down = nullptr;
    void* k_cache = nullptr;      // BF16 [max_seq_len, n_kv_heads * head_dim]
    void* v_cache = nullptr;      // BF16 [max_seq_len, n_kv_heads * head_dim]
};

class ModelRunner {
public:
    explicit ModelRunner(DeviceContext* ctx);
    ~ModelRunner();

    ModelRunner(const ModelRunner&) = delete;
    ModelRunner& operator=(const ModelRunner&) = delete;

    // Load a synthetic FITQ v1.0 GPU model (real FITQ trellis weights + int8row embed) for E2E bringup/bench
    Status load_synthetic_fitq(const ModelConfig& cfg);

    // Load a real FITQ v1.0 container (.fitq) + optional tokenizer.json
    Status load_fitq_file(const std::string& fitq_path, const std::string& tokenizer_path = "");

    // Load a real pretrained Qwen3 BF16 .safetensors LLM (e.g. qwen_0.6b_ace15.safetensors)
    Status load_qwen_safetensors(const std::string& safetensors_path, const std::string& tokenizer_path = "");

    // Stream & execute a real GPU Tensor Core probe on any .safetensors file (LLM / Music / Image / Video)
    Status probe_safetensors_gpu(const std::string& safetensors_path, SafetensorsProbeResult& out);

    void unload();

    Status generate(const std::string& prompt, int max_new_tokens, GenerateResult& out);
    Status run_live_benchmark(BenchSnapshot& out);

    TelemetrySnapshot telemetry() const;
    const ModelConfig& config() const { return cfg_; }
    bool is_loaded() const { return loaded_; }

private:
    Status alloc_activations();
    void free_activations();
    Status forward_tokens(const std::vector<int32_t>& token_ids, int32_t start_pos, int32_t& next_token_out);

    DeviceContext* ctx_ = nullptr;
    Tokenizer tokenizer_;
    ModelConfig cfg_{};
    bool loaded_ = false;
    std::string gpu_name_;

    // Embedding (FITQ int8row or BF16 Safetensors) + Final Norm + LM Head
    bool      bf16_weights_mode_ = false;
    uint8_t*  emb_u8_dev_ = nullptr;
    uint16_t* emb_scale_dev_ = nullptr;
    void*     emb_bf16_dev_ = nullptr;
    void*     final_norm_w_ = nullptr;
    FitqMatrixGpu lm_head_{};
    void*     lm_head_bf16_dev_ = nullptr;
    std::vector<LayerGpu> layers_;
    LayerSlabLayout slab_layout_{};
    void*     layer_slab_dev_[2] = {nullptr, nullptr};
    void*     slab_ready_ev_[2] = {nullptr, nullptr};
    void*     slab_done_ev_[2] = {nullptr, nullptr};
    int32_t   resident_layers_ = 0;
    int32_t   streamed_layers_ = 0;

    // Reusable activation buffers on GPU
    int32_t* d_tokens_ = nullptr;
    int32_t* d_positions_ = nullptr;
    int32_t* d_next_tok_ = nullptr;
    void* d_x_ = nullptr;
    void* d_norm_ = nullptr;
    void* d_q_ = nullptr;
    void* d_k_ = nullptr;
    void* d_v_ = nullptr;
    void* d_attn_out_ = nullptr;
    void* d_proj_ = nullptr;
    void* d_gate_up_ = nullptr;
    void* d_swiglu_ = nullptr;
    void* d_logits_ = nullptr;

    mutable std::mutex mu_;
    uint64_t total_requests_ = 0;
    uint64_t total_prompt_tokens_ = 0;
    uint64_t total_generated_tokens_ = 0;
    double last_ttft_ms_ = 0.0;
    double last_prefill_tok_s_ = 0.0;
    double last_decode_tok_s_ = 0.0;
    BenchSnapshot last_bench_{};
};

}  // namespace streamwork
