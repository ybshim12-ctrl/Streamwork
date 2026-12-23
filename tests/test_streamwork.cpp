#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "streamwork/fitq_format.hpp"
#include "streamwork/kernels.hpp"
#include "streamwork/model_runner.hpp"
#include "streamwork/runtime.hpp"

using namespace streamwork;

#define CUDA_CHECK(expr)                                                               \
    do {                                                                               \
        cudaError_t _e = (expr);                                                       \
        if (_e != cudaSuccess) {                                                       \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,         \
                         cudaGetErrorString(_e));                                      \
            std::abort();                                                              \
        }                                                                              \
    } while (0)

struct ErrMetrics {
    double max_abs = 0.0;
    double rel_l2 = 0.0;
};

static ErrMetrics compare_bf16_f32(const std::vector<uint16_t>& got_bf16, const std::vector<float>& ref_f32) {
    assert(got_bf16.size() == ref_f32.size());
    double diff_sq = 0.0, ref_sq = 0.0, max_abs = 0.0;
    for (size_t i = 0; i < got_bf16.size(); ++i) {
        double g = bf16_to_f32(got_bf16[i]);
        double r = ref_f32[i];
        double d = std::fabs(g - r);
        if (d > max_abs) max_abs = d;
        diff_sq += d * d;
        ref_sq += r * r;
    }
    return ErrMetrics{max_abs, (ref_sq > 0.0) ? std::sqrt(diff_sq / ref_sq) : std::sqrt(diff_sq)};
}

// 1. Bit-exact FITQ §6.8 test vector check across ALL 7 code types (CPU == RTX 5090 CUDA)
static void test_fitq_7codes_bit_exact(DeviceContext& ctx) {
    auto stream = ctx.streams().compute_stream;
    const FitqCodeType all_codes[] = {
        FitqCodeType::T2, FitqCodeType::T2P5, FitqCodeType::T3,
        FitqCodeType::T3P5, FitqCodeType::T4, FitqCodeType::T5, FitqCodeType::T6
    };

    for (FitqCodeType ct : all_codes) {
        const FitqCodeSpec* sp = fitq_code_spec(ct);
        assert(sp != nullptr);

        // FORMAT.md §6.8 deterministic xorshift32 stream
        std::vector<uint32_t> words(sp->W);
        uint32_t x = 0x12345678u;
        for (int i = 0; i < sp->W; ++i) {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            words[i] = x;
        }

        uint8_t q_cpu[256]{};
        fitq_decode_tile_cpu(*sp, words.data(), q_cpu);

        uint32_t* d_words = nullptr;
        uint8_t* d_q = nullptr;
        CUDA_CHECK(cudaMalloc(&d_words, words.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_q, 256));
        CUDA_CHECK(cudaMemcpy(d_words, words.data(), words.size() * 4, cudaMemcpyHostToDevice));

        assert(ok(launch_fitq_decode_tiles_u8(ct, d_words, d_q, 16, 16, stream)));
        assert(ok(ctx.sync_stream(stream)));

        uint8_t q_gpu[256]{};
        CUDA_CHECK(cudaMemcpy(q_gpu, d_q, 256, cudaMemcpyDeviceToHost));

        // Bit-for-bit exactness check across all 256 tile elements
        for (int i = 0; i < 256; ++i) {
            if (q_cpu[i] != q_gpu[i]) {
                std::fprintf(stderr, "FITQ %s mismatch at %d: cpu=%u gpu=%u\n",
                             sp->name, i, q_cpu[i], q_gpu[i]);
                std::abort();
            }
        }

        // Also check all-zero invariant (§6.2, §6.3)
        CUDA_CHECK(cudaMemset(d_words, 0, words.size() * 4));
        assert(ok(launch_fitq_decode_tiles_u8(ct, d_words, d_q, 16, 16, stream)));
        assert(ok(ctx.sync_stream(stream)));
        CUDA_CHECK(cudaMemcpy(q_gpu, d_q, 256, cudaMemcpyDeviceToHost));
        for (int i = 0; i < 256; ++i) assert(q_gpu[i] == 0);

        CUDA_CHECK(cudaFree(d_words));
        CUDA_CHECK(cudaFree(d_q));
    }
    std::cout << "[PASS] FITQ 7-code GPU trellis decoder bit-exact vs C99 spec (t2,t2p5,t3,t3p5,t4,t5,t6)\n";
}

// 2. Real official .fitq conformance containers (rows.fitq, ends.fitq, drafter.fitq) + Rotated Linear E2E
static void test_fitq_official_containers_and_linear(DeviceContext& ctx) {
#ifdef SW_FITQ_VECTORS_DIR
    auto stream = ctx.streams().compute_stream;
    const std::string vdir = SW_FITQ_VECTORS_DIR;

    // 2a. Open all 3 official conformance containers
    FitqFile f_rows, f_ends, f_drafter;
    assert(ok(f_rows.open(vdir + "/rows.fitq")));
    assert(ok(f_ends.open(vdir + "/ends.fitq")));
    assert(ok(f_drafter.open(vdir + "/drafter.fitq")));
    assert(!f_rows.tensors().empty() && !f_ends.tensors().empty() && !f_drafter.tensors().empty());

    std::mt19937 rng(123);
    std::normal_distribution<float> dist(0.0f, 0.5f);

    int packed_checked = 0;
    const FitqFile* files[] = {&f_ends, &f_drafter};
    for (const FitqFile* ff : files) {
        for (const auto& kv : ff->tensors()) {
            const FitqTensorRecord& rec = kv.second;
            if (rec.kind != FitqKind::Packed) continue;

            const int64_t N = rec.shape[0];
            const int64_t K = rec.shape[1];

            // CPU reference rotated weights W_tilde[N, K]
            std::vector<float> w_tilde_cpu;
            assert(ok(ff->decode_packed_rotated_f32(rec, w_tilde_cpu)));

            std::vector<uint8_t> streams_raw, srow_raw, sign_in_raw, sign_out_raw;
            assert(ok(ff->read_part(rec, "streams", streams_raw)));
            assert(ok(ff->read_part(rec, "s_row", srow_raw)));

            uint32_t *d_streams = nullptr, *d_sign_in = nullptr, *d_sign_out = nullptr;
            uint16_t* d_srow = nullptr;
            void* d_wbf16 = nullptr;
            CUDA_CHECK(cudaMalloc(&d_streams, streams_raw.size()));
            CUDA_CHECK(cudaMalloc(&d_srow, srow_raw.size()));
            CUDA_CHECK(cudaMalloc(&d_wbf16, static_cast<size_t>(N * K) * 2));
            CUDA_CHECK(cudaMemcpy(d_streams, streams_raw.data(), streams_raw.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_srow, srow_raw.data(), srow_raw.size(), cudaMemcpyHostToDevice));

            // Check GPU dequant_to_bf16 against CPU rotated weights
            assert(ok(launch_fitq_dequant_to_bf16(rec.code, d_streams, d_srow, d_wbf16, N, K, rec.unit, stream)));
            assert(ok(ctx.sync_stream(stream)));
            std::vector<uint16_t> w_bf16_gpu(static_cast<size_t>(N * K));
            CUDA_CHECK(cudaMemcpy(w_bf16_gpu.data(), d_wbf16, w_bf16_gpu.size() * 2, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < w_tilde_cpu.size(); ++i) {
                assert(w_bf16_gpu[i] == f32_to_bf16(w_tilde_cpu[i]));
            }

            // Load sign_in / out_signs if rotated
            if (rec.rot_in > 1 && !rec.sign_in.empty()) {
                const FitqTensorRecord* srec = ff->find_tensor(rec.sign_in);
                assert(srec != nullptr && ok(ff->read_part(*srec, "bits", sign_in_raw)));
                CUDA_CHECK(cudaMalloc(&d_sign_in, sign_in_raw.size()));
                CUDA_CHECK(cudaMemcpy(d_sign_in, sign_in_raw.data(), sign_in_raw.size(), cudaMemcpyHostToDevice));
            }
            if (rec.rot_out > 1) {
                assert(ok(ff->read_part(rec, "out_signs", sign_out_raw)));
                CUDA_CHECK(cudaMalloc(&d_sign_out, sign_out_raw.size()));
                CUDA_CHECK(cudaMemcpy(d_sign_out, sign_out_raw.data(), sign_out_raw.size(), cudaMemcpyHostToDevice));
            }

            // Verify full FITQ linear layer y = R_out^-1(W_tilde * R_in(x)) across M=1, 4, 8 (GEMV) & M=16, 64 (Tensor Core)
            for (int64_t M : {1LL, 4LL, 8LL, 16LL, 64LL}) {
                std::vector<uint16_t> hx_bf16(static_cast<size_t>(M * K));
                for (auto& v : hx_bf16) v = f32_to_bf16(dist(rng));

                // Exact FP64 reference: R_in(x) -> W_tilde * x_rot -> R_out^-1
                std::vector<float> hy_ref(static_cast<size_t>(M * N), 0.0f);
                const auto* sin_u32 = sign_in_raw.empty() ? nullptr : reinterpret_cast<const uint32_t*>(sign_in_raw.data());
                const auto* sout_u32 = sign_out_raw.empty() ? nullptr : reinterpret_cast<const uint32_t*>(sign_out_raw.data());
                for (int64_t m = 0; m < M; ++m) {
                    std::vector<double> xr(static_cast<size_t>(K));
                    for (int64_t k = 0; k < K; ++k) {
                        double v = bf16_to_f32(hx_bf16[static_cast<size_t>(m * K + k)]);
                        if (rec.rot_in > 1 && sin_u32 && ((sin_u32[k >> 5] >> (k & 31)) & 1u)) v = -v;
                        xr[static_cast<size_t>(k)] = v;
                    }
                    if (rec.rot_in > 1) fitq_apply_hadamard_block_f64(xr.data(), static_cast<size_t>(K), static_cast<size_t>(rec.rot_in));

                    std::vector<double> zr(static_cast<size_t>(N), 0.0);
                    for (int64_t n = 0; n < N; ++n) {
                        double acc = 0.0;
                        for (int64_t k = 0; k < K; ++k) {
                            acc += static_cast<double>(w_tilde_cpu[static_cast<size_t>(n * K + k)]) * xr[static_cast<size_t>(k)];
                        }
                        zr[static_cast<size_t>(n)] = acc;
                    }
                    if (rec.rot_out > 1) {
                        fitq_apply_hadamard_block_f64(zr.data(), static_cast<size_t>(N), static_cast<size_t>(rec.rot_out));
                        if (sout_u32) {
                            for (int64_t n = 0; n < N; ++n) {
                                if ((sout_u32[n >> 5] >> (n & 31)) & 1u) zr[static_cast<size_t>(n)] = -zr[static_cast<size_t>(n)];
                            }
                        }
                    }
                    for (int64_t n = 0; n < N; ++n) hy_ref[static_cast<size_t>(m * N + n)] = static_cast<float>(zr[static_cast<size_t>(n)]);
                }

                void *dx = nullptr, *dy = nullptr;
                CUDA_CHECK(cudaMalloc(&dx, hx_bf16.size() * 2));
                CUDA_CHECK(cudaMalloc(&dy, hy_ref.size() * 2));
                CUDA_CHECK(cudaMemcpy(dx, hx_bf16.data(), hx_bf16.size() * 2, cudaMemcpyHostToDevice));

                assert(ok(launch_fitq_linear_bf16(
                    rec.code, dx, d_streams, d_srow, d_sign_in, d_sign_out, dy,
                    M, N, K, rec.unit, rec.rot_in, rec.rot_out, stream)));
                assert(ok(ctx.sync_stream(stream)));

                std::vector<uint16_t> hy_gpu(hy_ref.size());
                CUDA_CHECK(cudaMemcpy(hy_gpu.data(), dy, hy_gpu.size() * 2, cudaMemcpyDeviceToHost));
                ErrMetrics em = compare_bf16_f32(hy_gpu, hy_ref);
                assert(em.rel_l2 < 1.5e-2);

                CUDA_CHECK(cudaFree(dx));
                CUDA_CHECK(cudaFree(dy));
            }

            CUDA_CHECK(cudaFree(d_streams));
            CUDA_CHECK(cudaFree(d_srow));
            CUDA_CHECK(cudaFree(d_wbf16));
            if (d_sign_in) CUDA_CHECK(cudaFree(d_sign_in));
            if (d_sign_out) CUDA_CHECK(cudaFree(d_sign_out));
            ++packed_checked;
        }
    }
    assert(packed_checked >= 2);
    std::cout << "[PASS] Official .fitq containers parsed & " << packed_checked
              << " packed rotated matrices verified on RTX 5090 (M=1,4,8,16,64)\n";
#endif
}

// 3. 3-Tier PCIe Streaming Runtime + Core Kernels
static void test_runtime_and_benchmarks(DeviceContext& ctx) {
    auto stream = ctx.streams().compute_stream;
    auto cu_stream = static_cast<cudaStream_t>(stream);

    // HostStreamedKVCache event-chained sparse gather
    PinnedHostPool kv_pool(4 * 1024 * 1024);
    const size_t blk_bytes = 4 * 256;
    HostStreamedKVCache kv(&ctx, &kv_pool, 4, 256, 1, 2);
    std::vector<std::vector<uint8_t>> golden(8, std::vector<uint8_t>(blk_bytes));
    for (uint32_t b = 0; b < 8; ++b) {
        for (size_t i = 0; i < blk_bytes; ++i) golden[b][i] = static_cast<uint8_t>((b * 37 + i) & 0xFF);
        assert(ok(kv.append_block(b, golden[b].data())));
    }
    assert(kv.vram_block_count() == 3 && kv.host_block_count() == 5);

    std::vector<uint32_t> sel = {0, 2, 4, 7};
    void* d_staging = nullptr;
    CUDA_CHECK(cudaMalloc(&d_staging, sel.size() * blk_bytes));
    size_t fetches = 0;
    assert(ok(kv.gather_blocks_to_vram(sel, d_staging, &fetches)));
    assert(fetches == 2 && ok(ctx.sync_stream(stream)));
    std::vector<uint8_t> h_staging(sel.size() * blk_bytes);
    CUDA_CHECK(cudaMemcpy(h_staging.data(), d_staging, h_staging.size(), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < sel.size(); ++i) {
        assert(std::memcmp(h_staging.data() + i * blk_bytes, golden[sel[i]].data(), blk_bytes) == 0);
    }
    CUDA_CHECK(cudaFree(d_staging));
    std::cout << "[PASS] Streamwork 3-tier PCIe HostStreamedKVCache (byte-identical)\n";

    // FITQ RTX 5090 Benchmarks (4096 x 4096 linear layer)
    const int64_t N = 4096, K = 4096;
    const FitqCodeSpec* sp4 = fitq_code_spec(FitqCodeType::T4);
    const FitqCodeSpec* sp2 = fitq_code_spec(FitqCodeType::T2);
    const size_t n_tiles = static_cast<size_t>((N / 16) * (K / 16));

    uint32_t *d_st4 = nullptr, *d_st2 = nullptr, *d_sin = nullptr, *d_sout = nullptr;
    uint16_t* d_srow = nullptr;
    void *dx1 = nullptr, *dx64 = nullptr, *dy1 = nullptr, *dy64 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_st4, n_tiles * sp4->W * 4));
    CUDA_CHECK(cudaMalloc(&d_st2, n_tiles * sp2->W * 4));
    CUDA_CHECK(cudaMalloc(&d_sin, (K / 32) * 4));
    CUDA_CHECK(cudaMalloc(&d_sout, (N / 32) * 4));
    CUDA_CHECK(cudaMalloc(&d_srow, N * 2));
    CUDA_CHECK(cudaMalloc(&dx1, K * 2));
    CUDA_CHECK(cudaMalloc(&dx64, 64 * K * 2));
    CUDA_CHECK(cudaMalloc(&dy1, N * 2));
    CUDA_CHECK(cudaMalloc(&dy64, 64 * N * 2));
    CUDA_CHECK(cudaMemset(d_st4, 0x5A, n_tiles * sp4->W * 4));
    CUDA_CHECK(cudaMemset(d_st2, 0x5A, n_tiles * sp2->W * 4));
    CUDA_CHECK(cudaMemset(d_sin, 0xAA, (K / 32) * 4));
    CUDA_CHECK(cudaMemset(d_sout, 0x55, (N / 32) * 4));
    CUDA_CHECK(cudaMemset(d_srow, 0x3C, N * 2));
    CUDA_CHECK(cudaMemset(dx1, 0, K * 2));
    CUDA_CHECK(cudaMemset(dx64, 0, 64 * K * 2));

    cudaEvent_t t0, t1;
    CUDA_CHECK(cudaEventCreate(&t0));
    CUDA_CHECK(cudaEventCreate(&t1));
    const int iters = 20;

    // Warmup + Bench FITQ t4 Decode (M=1)
    assert(ok(launch_fitq_linear_bf16(FitqCodeType::T4, dx1, d_st4, d_srow, d_sin, d_sout, dy1, 1, N, K, 0.12f, 4096, 128, stream)));
    assert(ok(ctx.sync_stream(stream)));
    CUDA_CHECK(cudaEventRecord(t0, cu_stream));
    for (int i = 0; i < iters; ++i)
        assert(ok(launch_fitq_linear_bf16(FitqCodeType::T4, dx1, d_st4, d_srow, d_sin, d_sout, dy1, 1, N, K, 0.12f, 4096, 128, stream)));
    CUDA_CHECK(cudaEventRecord(t1, cu_stream));
    CUDA_CHECK(cudaEventSynchronize(t1));
    float ms_t4_m1 = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_t4_m1, t0, t1));

    // Warmup + Bench FITQ t2 Decode (M=1)
    assert(ok(launch_fitq_linear_bf16(FitqCodeType::T2, dx1, d_st2, d_srow, d_sin, d_sout, dy1, 1, N, K, 0.018f, 4096, 128, stream)));
    assert(ok(ctx.sync_stream(stream)));
    CUDA_CHECK(cudaEventRecord(t0, cu_stream));
    for (int i = 0; i < iters; ++i)
        assert(ok(launch_fitq_linear_bf16(FitqCodeType::T2, dx1, d_st2, d_srow, d_sin, d_sout, dy1, 1, N, K, 0.018f, 4096, 128, stream)));
    CUDA_CHECK(cudaEventRecord(t1, cu_stream));
    CUDA_CHECK(cudaEventSynchronize(t1));
    float ms_t2_m1 = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_t2_m1, t0, t1));

    // Warmup + Bench FITQ t4 Prefill (M=64, rotated)
    assert(ok(launch_fitq_linear_bf16(FitqCodeType::T4, dx64, d_st4, d_srow, d_sin, d_sout, dy64, 64, N, K, 0.12f, 4096, 128, stream)));
    assert(ok(ctx.sync_stream(stream)));
    CUDA_CHECK(cudaEventRecord(t0, cu_stream));
    for (int i = 0; i < iters; ++i)
        assert(ok(launch_fitq_linear_bf16(FitqCodeType::T4, dx64, d_st4, d_srow, d_sin, d_sout, dy64, 64, N, K, 0.12f, 4096, 128, stream)));
    CUDA_CHECK(cudaEventRecord(t1, cu_stream));
    CUDA_CHECK(cudaEventSynchronize(t1));
    float ms_t4_m64 = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_t4_m64, t0, t1));

    double avg_t4_m1 = ms_t4_m1 / iters;
    double avg_t2_m1 = ms_t2_m1 / iters;
    double avg_t4_m64 = ms_t4_m64 / iters;
    double t4_bytes = static_cast<double>(n_tiles * sp4->W * 4);
    double t2_bytes = static_cast<double>(n_tiles * sp2->W * 4);
    double tflops_m64 = (2.0 * 64.0 * N * K) / (avg_t4_m64 * 1e9);

    std::cout << std::fixed << std::setprecision(3)
              << "  [BENCH] FITQ t4 (4.0 bpw) Rotated Decode M=1  (4096x4096): " << avg_t4_m1 << " ms ("
              << (t4_bytes / (avg_t4_m1 * 1e6)) << " GB/s compressed)\n"
              << "  [BENCH] FITQ t2 (2.0 bpw) Rotated Decode M=1  (4096x4096): " << avg_t2_m1 << " ms ("
              << (t2_bytes / (avg_t2_m1 * 1e6)) << " GB/s compressed)\n"
              << "  [BENCH] FITQ t4 (4.0 bpw) Rotated Prefill M=64 (4096x4096): " << avg_t4_m64 << " ms ("
              << std::setprecision(2) << tflops_m64 << " TFLOPS)\n";

    CUDA_CHECK(cudaFree(d_st4)); CUDA_CHECK(cudaFree(d_st2));
    CUDA_CHECK(cudaFree(d_sin)); CUDA_CHECK(cudaFree(d_sout)); CUDA_CHECK(cudaFree(d_srow));
    CUDA_CHECK(cudaFree(dx1)); CUDA_CHECK(cudaFree(dx64)); CUDA_CHECK(cudaFree(dy1)); CUDA_CHECK(cudaFree(dy64));
    CUDA_CHECK(cudaEventDestroy(t0)); CUDA_CHECK(cudaEventDestroy(t1));
}

int main() {
    DeviceContext ctx;
    assert(ok(ctx.initialize(0, 1, 1024ULL * 1024ULL * 1024ULL)));
    init_kernel_caches();

    std::cout << "=== Streamwork Engine on SM " << ctx.facts().sm_major << "." << ctx.facts().sm_minor
              << " (" << (ctx.facts().vram_bytes / (1024ULL * 1024ULL)) << " MiB VRAM) ===\n";

    test_fitq_7codes_bit_exact(ctx);
    test_fitq_official_containers_and_linear(ctx);
    test_runtime_and_benchmarks(ctx);

    // 4. End-to-End FITQ ModelRunner GPU Prefill + Autoregressive Decode Test
    {
        ModelRunner runner(&ctx);
        ModelConfig cfg;
        cfg.num_layers = 4;
        cfg.hidden_size = 512;
        cfg.intermediate_size = 1024;
        cfg.num_heads = 8;
        cfg.num_kv_heads = 2;
        cfg.head_dim = 64;
        cfg.vocab_size = 512;
        cfg.primary_code = FitqCodeType::T4;
        assert(ok(runner.load_synthetic_fitq(cfg)));

        GenerateResult res;
        assert(ok(runner.generate("Streamwork CUDA FITQ v1.0", 24, res)));
        assert(res.prompt_tokens.size() == 25);
        assert(!res.output_tokens.empty());
        TelemetrySnapshot snap = runner.telemetry();
        assert(snap.model_loaded && snap.total_requests == 1 && snap.vram_used_bytes > 0);
        std::cout << std::fixed << std::setprecision(2)
                  << "[PASS] E2E FITQ ModelRunner GPU prefill+decode ("
                  << res.output_tokens.size() << " toks, TTFT=" << res.ttft_ms
                  << " ms, decode=" << res.decode_tok_s << " tok/s)\n";
    }

#ifdef SW_COMFYUI_MODELS_DIR
    // 5. Real Safetensors Models (LLM + Music + Image + Video) on RTX 5090 — Zero ComfyUI
    {
        const std::string mdir = SW_COMFYUI_MODELS_DIR;
        ModelRunner runner(&ctx);

        // 5a. Real Pretrained LLM: Qwen3-0.6B BF16 (28 layers, 1.11 GB) full E2E GPU inference
        assert(ok(runner.load_qwen_safetensors(mdir + "/text_encoders/qwen_0.6b_ace15.safetensors")));
        GenerateResult llm_res;
        assert(ok(runner.generate("Streamwork standalone CUDA engine", 16, llm_res)));
        assert(llm_res.output_tokens.size() == 16);
        std::cout << std::fixed << std::setprecision(2)
                  << "[PASS] Real LLM Qwen3-0.6B BF16 (28L, 1.11 GB) E2E GPU inference: "
                  << "TTFT=" << llm_res.ttft_ms << " ms, decode=" << llm_res.decode_tok_s << " tok/s\n";
        runner.unload();

        // 5b. Multi-modal Safetensors NVMe->Pinned->VRAM streaming + Tensor Core GEMM probe
        struct Target { const char* label; std::string rel; };
        const Target targets[] = {
            {"Music (ACE-Step 1.5 XL BF16)", "/diffusion_models/acestep_v1.5_xl_turbo_bf16.safetensors"},
            {"Image (Qwen-Image 2.1 INT8)",  "/diffusion_models/qwen_image_2.1_int8_convrot.safetensors"},
            {"Video (LTX-2.5 22B INT8)",     "/diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors"},
            {"Video (MiniMax H3 Ref2VA)",    "/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors"},
        };
        for (const auto& t : targets) {
            SafetensorsProbeResult pr{};
            assert(ok(runner.probe_safetensors_gpu(mdir + t.rel, pr)));
            assert(pr.finite_ok);
            std::cout << std::fixed << std::setprecision(2)
                      << "[PASS] " << t.label << " (" << (pr.file_bytes / (1024.0 * 1024.0 * 1024.0))
                      << " GB, " << pr.tensor_count << " tensors) | "
                      << pr.tested_dtype << " [" << pr.N << "x" << pr.K << "] | "
                      << "Stream=" << pr.io_stream_gbps << " GB/s | GEMM=" << pr.gpu_gemm_tflops
                      << " TFLOPS | L2=" << pr.output_l2 << "\n";
        }
    }

    // 6. Hard 8 GiB VRAM Limit Test Suite (6144 MiB tracked cap -> hardware cudaMemGetInfo <= 8192 MiB)
    //    Includes larger 8.38 GB LLM (Qwen3-4B BF16, 36 layers) via hybrid VRAM + double-buffered PCIe streaming
    //    and all 4 multi-modal models under the same hard VRAM cap.
    {
        const std::string mdir = SW_COMFYUI_MODELS_DIR;
        const uint64_t hard_cap_bytes = 6144ULL * 1024ULL * 1024ULL;  // 6.0 GiB tracked cap -> total GPU VRAM <= 8 GiB
        ctx.set_vram_budget(hard_cap_bytes);

        std::cout << "\n=== 8 GiB VRAM-Limited Test Suite (Tracked Cap = 6144 MiB, Hardware Limit <= 8192 MiB) ===\n";

        // 6a. Larger Real LLM: Qwen3-4B BF16 (36 layers, 8.38 GB on disk > 8 GiB VRAM!)
        {
            ModelRunner runner(&ctx);
            assert(ok(runner.load_qwen_safetensors(mdir + "/text_encoders/qwen_4b_ace15.safetensors")));
            TelemetrySnapshot snap = runner.telemetry();
            assert(snap.streamed_layers > 0);
            assert(snap.resident_layers > 0);
            assert(snap.resident_layers + snap.streamed_layers == 36);
            assert(ctx.vram_peak_bytes() <= hard_cap_bytes);

            GenerateResult llm4b_res;
            assert(ok(runner.generate("Streamwork 8GB VRAM limit hybrid PCIe streaming test", 16, llm4b_res)));
            assert(llm4b_res.output_tokens.size() == 16);
            assert(ctx.vram_peak_bytes() <= hard_cap_bytes);

            size_t free_b = 0, total_b = 0;
            CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
            double actual_used_mib = static_cast<double>(total_b - free_b) / (1024.0 * 1024.0);
            double peak_tracked_mib = static_cast<double>(ctx.vram_peak_bytes()) / (1024.0 * 1024.0);
            assert(actual_used_mib <= 8192.0);

            std::cout << std::fixed << std::setprecision(2)
                      << "[PASS][8GB-CAP] Real LLM Qwen3-4B BF16 (36L, 8.38 GB) E2E GPU inference:\n"
                      << "  Layers       : " << snap.resident_layers << " VRAM resident + "
                      << snap.streamed_layers << " PCIe double-buffered streamed\n"
                      << "  VRAM Tracked : " << peak_tracked_mib << " MiB / 6144.00 MiB cap"
                      << " | Hardware cudaMemGetInfo used=" << actual_used_mib << " MiB (<= 8192 MiB)\n"
                      << "  Performance  : TTFT=" << llm4b_res.ttft_ms << " ms, Prefill="
                      << llm4b_res.prefill_tok_s << " tok/s, Decode=" << llm4b_res.decode_tok_s << " tok/s\n";
            runner.unload();
        }

        // 6b. Multi-modal models under the same 8 GiB VRAM cap
        {
            ModelRunner runner(&ctx);
            struct Target { const char* label; std::string rel; };
            const Target targets[] = {
                {"Music (ACE-Step 1.5 XL BF16)", "/diffusion_models/acestep_v1.5_xl_turbo_bf16.safetensors"},
                {"Image (Qwen-Image 2.1 INT8)",  "/diffusion_models/qwen_image_2.1_int8_convrot.safetensors"},
                {"Video (LTX-2.5 22B INT8)",     "/diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors"},
                {"Video (MiniMax H3 Ref2VA)",    "/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors"},
            };
            for (const auto& t : targets) {
                SafetensorsProbeResult pr{};
                assert(ok(runner.probe_safetensors_gpu(mdir + t.rel, pr)));
                assert(pr.finite_ok);
                assert(ctx.vram_peak_bytes() <= hard_cap_bytes);
                std::cout << std::fixed << std::setprecision(2)
                          << "[PASS][8GB-CAP] " << t.label << " | "
                          << pr.tested_dtype << " [" << pr.N << "x" << pr.K << "] | "
                          << "GEMM=" << pr.gpu_gemm_tflops << " TFLOPS | L2=" << pr.output_l2
                          << " | PeakTracked=" << (ctx.vram_peak_bytes() / (1024.0 * 1024.0)) << " MiB\n";
            }
        }
        ctx.set_vram_budget(0);
    }
#endif

    release_kernel_caches();
    ctx.shutdown();
    std::cout << "ALL STREAMWORK GPU & FITQ TESTS PASSED!\n";
    return 0;
}
