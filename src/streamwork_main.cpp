#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <csignal>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>

#include "streamwork/fitq_format.hpp"
#include "streamwork/kernels.hpp"
#include "streamwork/model_runner.hpp"
#include "streamwork/runtime.hpp"

using namespace streamwork;

namespace {

volatile std::sig_atomic_t g_stop = 0;

void handle_signal(int) {
    g_stop = 1;
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

std::string extract_json_string(const std::string& body, const std::string& key, const std::string& dflt) {
    std::string pat = "\"" + key + "\"";
    size_t pos = body.find(pat);
    if (pos == std::string::npos) return dflt;
    pos = body.find(':', pos + pat.size());
    if (pos == std::string::npos) return dflt;
    pos = body.find('"', pos + 1);
    if (pos == std::string::npos) return dflt;
    ++pos;
    std::string out;
    while (pos < body.size()) {
        char c = body[pos++];
        if (c == '"') break;
        if (c == '\\' && pos < body.size()) {
            char e = body[pos++];
            if (e == 'n') out.push_back('\n');
            else if (e == 't') out.push_back('\t');
            else out.push_back(e);
        } else {
            out.push_back(c);
        }
    }
    return out;
}

int extract_json_int(const std::string& body, const std::string& key, int dflt) {
    std::string pat = "\"" + key + "\"";
    size_t pos = body.find(pat);
    if (pos == std::string::npos) return dflt;
    pos = body.find(':', pos + pat.size());
    if (pos == std::string::npos) return dflt;
    ++pos;
    while (pos < body.size() && (body[pos] == ' ' || body[pos] == '\t')) ++pos;
    try {
        return std::stoi(body.substr(pos));
    } catch (...) {
        return dflt;
    }
}

std::string build_status_json(const TelemetrySnapshot& t) {
    const FitqCodeSpec* sp = fitq_code_spec(t.model.primary_code);
    std::ostringstream os;
    os << std::fixed << std::setprecision(3)
       << "{"
       << "\"engine\":\"Streamwork\",\"version\":\"0.4.0\","
       << "\"gpu\":{"
       << "\"name\":\"" << json_escape(t.gpu_name) << "\","
       << "\"sm_major\":" << t.sm_major << ","
       << "\"sm_minor\":" << t.sm_minor << ","
       << "\"vram_total_bytes\":" << t.vram_total_bytes << ","
       << "\"vram_used_bytes\":" << t.vram_used_bytes << ","
       << "\"vram_budget_bytes\":" << t.vram_budget_bytes << ","
       << "\"vram_tracked_bytes\":" << t.vram_tracked_bytes << ","
       << "\"vram_peak_bytes\":" << t.vram_peak_bytes << ","
       << "\"p2p\":" << t.p2p_available
       << "},"
       << "\"model\":{"
       << "\"loaded\":" << (t.model_loaded ? "true" : "false") << ","
       << "\"name\":\"" << json_escape(t.model.name) << "\","
       << "\"mode\":\"" << json_escape(t.model.mode) << "\","
       << "\"fitq_code\":\"" << (sp ? sp->name : "unknown") << "\","
       << "\"num_layers\":" << t.model.num_layers << ","
       << "\"resident_layers\":" << t.resident_layers << ","
       << "\"streamed_layers\":" << t.streamed_layers << ","
       << "\"hidden_size\":" << t.model.hidden_size << ","
       << "\"num_heads\":" << t.model.num_heads << ","
       << "\"num_kv_heads\":" << t.model.num_kv_heads << ","
       << "\"vocab_size\":" << t.model.vocab_size
       << "},"
       << "\"tokenizer_mode\":\"" << json_escape(t.tokenizer_mode) << "\","
       << "\"stats\":{"
       << "\"total_requests\":" << t.total_requests << ","
       << "\"total_prompt_tokens\":" << t.total_prompt_tokens << ","
       << "\"total_generated_tokens\":" << t.total_generated_tokens << ","
       << "\"last_ttft_ms\":" << t.last_ttft_ms << ","
       << "\"last_prefill_tok_s\":" << t.last_prefill_tok_s << ","
       << "\"last_decode_tok_s\":" << t.last_decode_tok_s
       << "},"
       << "\"bench\":{"
       << "\"valid\":" << (t.last_bench.valid ? "true" : "false") << ","
       << "\"fitq_t4_decode_ms\":" << t.last_bench.fitq_t4_decode_ms << ","
       << "\"fitq_t4_decode_gbps\":" << t.last_bench.fitq_t4_decode_gbps << ","
       << "\"fitq_t2_decode_ms\":" << t.last_bench.fitq_t2_decode_ms << ","
       << "\"fitq_t2_decode_gbps\":" << t.last_bench.fitq_t2_decode_gbps << ","
       << "\"fitq_t4_prefill_ms\":" << t.last_bench.fitq_t4_prefill_ms << ","
       << "\"fitq_t4_prefill_tflops\":" << t.last_bench.fitq_t4_prefill_tflops << ","
       << "\"pcie_h2d_ms\":" << t.last_bench.pcie_h2d_ms << ","
       << "\"pcie_h2d_gbps\":" << t.last_bench.pcie_h2d_gbps
       << "}"
       << "}";
    return os.str();
}

void send_http(int fd, int status_code, const char* status_text, const char* content_type, const std::string& body) {
    std::ostringstream hdr;
    hdr << "HTTP/1.1 " << status_code << " " << status_text << "\r\n"
        << "Content-Type: " << content_type << "\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Connection: close\r\n\r\n";
    std::string resp = hdr.str() + body;
    ssize_t sent = 0;
    while (sent < static_cast<ssize_t>(resp.size())) {
        ssize_t n = ::send(fd, resp.data() + sent, resp.size() - static_cast<size_t>(sent), 0);
        if (n <= 0) break;
        sent += n;
    }
}

std::string load_file_str(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) return "";
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return ss.str();
}

}  // namespace

int main(int argc, char** argv) {
    int port = 8080;
    bool cli_mode = false;
    std::string prompt = "Streamwork CUDA FITQ v1.0";
    int max_tokens = 32;
    std::string dashboard_path = SW_DEFAULT_DASHBOARD_PATH;
    std::string qwen_safetensors_path;
    std::string tokenizer_path;
    std::string probe_path;
    uint64_t vram_limit_mb = 0;
    ModelConfig cfg;
    cfg.name = "streamwork-fitq-t4-demo";
    cfg.primary_code = FitqCodeType::T4;
    cfg.num_layers = 4;
    cfg.hidden_size = 512;
    cfg.intermediate_size = 1024;
    cfg.num_heads = 8;
    cfg.num_kv_heads = 2;
    cfg.head_dim = 64;
    cfg.vocab_size = 512;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--port" && i + 1 < argc) port = std::stoi(argv[++i]);
        else if (arg == "--cli") cli_mode = true;
        else if (arg == "--prompt" && i + 1 < argc) prompt = argv[++i];
        else if (arg == "--max-tokens" && i + 1 < argc) max_tokens = std::stoi(argv[++i]);
        else if (arg == "--dashboard" && i + 1 < argc) dashboard_path = argv[++i];
        else if (arg == "--qwen-safetensors" && i + 1 < argc) qwen_safetensors_path = argv[++i];
        else if (arg == "--tokenizer" && i + 1 < argc) tokenizer_path = argv[++i];
        else if (arg == "--probe" && i + 1 < argc) probe_path = argv[++i];
        else if (arg == "--vram-limit-mb" && i + 1 < argc) vram_limit_mb = std::stoull(argv[++i]);
        else if (arg == "--layers" && i + 1 < argc) cfg.num_layers = std::stoi(argv[++i]);
        else if (arg == "--hidden" && i + 1 < argc) cfg.hidden_size = std::stoi(argv[++i]);
        else if (arg == "--code" && i + 1 < argc) {
            if (const FitqCodeSpec* sp = fitq_code_spec_by_name(argv[++i])) cfg.primary_code = sp->type;
        }
    }

    DeviceContext ctx;
    if (!ok(ctx.initialize(0, 1, 1024ULL * 1024ULL * 1024ULL))) {
        std::cerr << "[Streamwork] Failed to initialize CUDA device.\n";
        return 1;
    }
    if (vram_limit_mb > 0) {
        ctx.set_vram_budget(vram_limit_mb * 1024ULL * 1024ULL);
        std::cout << "[Streamwork] Hard VRAM budget enforced: " << vram_limit_mb << " MiB\n";
    }
    init_kernel_caches();

    ModelRunner runner(&ctx);
    if (!probe_path.empty()) {
        SafetensorsProbeResult pr{};
        if (!ok(runner.probe_safetensors_gpu(probe_path, pr))) {
            std::cerr << "[Streamwork] Failed to probe safetensors: " << probe_path << "\n";
            release_kernel_caches();
            ctx.shutdown();
            return 1;
        }
        std::cout << std::fixed << std::setprecision(2)
                  << "=== Streamwork Safetensors GPU Probe ===\n"
                  << "File          : " << pr.path << " (" << (pr.file_bytes / (1024.0 * 1024.0 * 1024.0)) << " GB)\n"
                  << "Tensors       : " << pr.tensor_count << "\n"
                  << "Tested Weight : " << pr.tested_tensor << " [" << pr.N << "x" << pr.K << "] (" << pr.tested_dtype << ")\n"
                  << "NVMe->VRAM    : " << pr.io_stream_ms << " ms (" << pr.io_stream_gbps << " GB/s)\n"
                  << "RTX GEMM M=16 : " << pr.gpu_gemm_ms << " ms (" << pr.gpu_gemm_tflops << " TFLOPS)\n"
                  << "Output L2     : " << pr.output_l2 << " (finite=" << (pr.finite_ok ? "YES" : "NO") << ")\n";
        release_kernel_caches();
        ctx.shutdown();
        return 0;
    }

    Status load_st = !qwen_safetensors_path.empty()
                         ? runner.load_qwen_safetensors(qwen_safetensors_path, tokenizer_path)
                         : runner.load_synthetic_fitq(cfg);
    if (!ok(load_st)) {
        std::cerr << "[Streamwork] Failed to load model onto GPU.\n";
        release_kernel_caches();
        ctx.shutdown();
        return 1;
    }

    if (cli_mode) {
        GenerateResult res;
        if (!ok(runner.generate(prompt, max_tokens, res))) {
            std::cerr << "[Streamwork] Generation failed.\n";
            return 1;
        }
        TelemetrySnapshot snap = runner.telemetry();
        std::cout << "=== Streamwork CLI (" << snap.model.name << ") ===\n"
                  << "Layers        : " << snap.resident_layers << " VRAM resident / "
                  << snap.streamed_layers << " PCIe streamed\n"
                  << "VRAM Peak     : " << std::fixed << std::setprecision(1)
                  << (snap.vram_peak_bytes / (1024.0 * 1024.0)) << " MiB"
                  << (snap.vram_budget_bytes > 0 ? (" / " + std::to_string(snap.vram_budget_bytes / (1024ULL * 1024ULL)) + " MiB budget") : "") << "\n"
                  << "Prompt tokens : " << res.prompt_tokens.size() << "\n"
                  << "Output tokens : " << res.output_tokens.size() << "\n"
                  << "TTFT          : " << std::fixed << std::setprecision(2) << res.ttft_ms << " ms\n"
                  << "Prefill       : " << res.prefill_tok_s << " tok/s\n"
                  << "Decode        : " << res.decode_tok_s << " tok/s\n"
                  << "Decoded text  : " << res.text << "\n";
        runner.unload();
        release_kernel_caches();
        ctx.shutdown();
        return 0;
    }

    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    int server_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (server_fd < 0) {
        std::cerr << "[Streamwork] socket() failed.\n";
        return 1;
    }
    int opt = 1;
    ::setsockopt(server_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (::bind(server_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0 ||
        ::listen(server_fd, 16) < 0) {
        std::cerr << "[Streamwork] Failed to bind/listen on port " << port << "\n";
        ::close(server_fd);
        return 1;
    }

    std::cout << "[Streamwork] Server & Dashboard listening on http://127.0.0.1:" << port << "\n"
              << "[Streamwork] Dashboard HTML: " << dashboard_path << "\n"
              << std::flush;

    while (!g_stop) {
        sockaddr_in cli{};
        socklen_t clen = sizeof(cli);
        int cfd = ::accept(server_fd, reinterpret_cast<sockaddr*>(&cli), &clen);
        if (cfd < 0) continue;

        std::string req(16384, '\0');
        ssize_t n = ::recv(cfd, req.data(), req.size(), 0);
        if (n <= 0) { ::close(cfd); continue; }
        req.resize(static_cast<size_t>(n));

        std::istringstream line_ss(req);
        std::string method, path;
        line_ss >> method >> path;

        size_t body_pos = req.find("\r\n\r\n");
        std::string body = (body_pos != std::string::npos) ? req.substr(body_pos + 4) : "";

        if (method == "GET" && (path == "/" || path == "/index.html")) {
            std::string html = load_file_str(dashboard_path);
            if (html.empty()) send_http(cfd, 404, "Not Found", "text/plain", "Dashboard index.html not found");
            else send_http(cfd, 200, "OK", "text/html; charset=utf-8", html);
        } else if (method == "GET" && path == "/api/status") {
            send_http(cfd, 200, "OK", "application/json", build_status_json(runner.telemetry()));
        } else if (method == "POST" && path == "/api/bench") {
            BenchSnapshot b{};
            if (ok(runner.run_live_benchmark(b))) {
                send_http(cfd, 200, "OK", "application/json", build_status_json(runner.telemetry()));
            } else {
                send_http(cfd, 500, "Internal Server Error", "application/json", "{\"error\":\"bench failed\"}");
            }
        } else if (method == "POST" && path == "/api/probe") {
            std::string st_path = extract_json_string(body, "path", "");
            SafetensorsProbeResult pr{};
            if (!st_path.empty() && ok(runner.probe_safetensors_gpu(st_path, pr))) {
                std::ostringstream os;
                os << std::fixed << std::setprecision(3)
                   << "{\"ok\":true,\"path\":\"" << json_escape(pr.path) << "\","
                   << "\"file_gb\":" << (pr.file_bytes / (1024.0 * 1024.0 * 1024.0)) << ","
                   << "\"tensor_count\":" << pr.tensor_count << ","
                   << "\"tested_tensor\":\"" << json_escape(pr.tested_tensor) << "\","
                   << "\"tested_dtype\":\"" << json_escape(pr.tested_dtype) << "\","
                   << "\"N\":" << pr.N << ",\"K\":" << pr.K << ","
                   << "\"io_stream_ms\":" << pr.io_stream_ms << ","
                   << "\"io_stream_gbps\":" << pr.io_stream_gbps << ","
                   << "\"gpu_gemm_ms\":" << pr.gpu_gemm_ms << ","
                   << "\"gpu_gemm_tflops\":" << pr.gpu_gemm_tflops << ","
                   << "\"output_l2\":" << pr.output_l2 << "}";
                send_http(cfd, 200, "OK", "application/json", os.str());
            } else {
                send_http(cfd, 400, "Bad Request", "application/json", "{\"ok\":false,\"error\":\"probe failed or invalid path\"}");
            }
        } else if (method == "POST" && (path == "/api/generate" || path == "/v1/chat/completions")) {
            std::string p = extract_json_string(body, "prompt", "");
            if (p.empty()) p = extract_json_string(body, "content", "Streamwork");
            int mt = extract_json_int(body, "max_tokens", 32);
            GenerateResult res;
            if (!ok(runner.generate(p, mt, res))) {
                send_http(cfd, 500, "Internal Server Error", "application/json", "{\"error\":\"generation failed\"}");
            } else if (path == "/v1/chat/completions") {
                std::ostringstream os;
                os << "{\"id\":\"sw-cmpl-1\",\"object\":\"chat.completion\",\"model\":\""
                   << json_escape(runner.config().name) << "\",\"choices\":[{\"index\":0,"
                   << "\"message\":{\"role\":\"assistant\",\"content\":\"" << json_escape(res.text)
                   << "\"},\"finish_reason\":\"length\"}],\"usage\":{\"prompt_tokens\":"
                   << res.prompt_tokens.size() << ",\"completion_tokens\":" << res.output_tokens.size()
                   << ",\"total_tokens\":" << (res.prompt_tokens.size() + res.output_tokens.size()) << "}}";
                send_http(cfd, 200, "OK", "application/json", os.str());
            } else {
                std::ostringstream os;
                os << std::fixed << std::setprecision(3)
                   << "{\"text\":\"" << json_escape(res.text) << "\","
                   << "\"prompt_tokens\":" << res.prompt_tokens.size() << ","
                   << "\"generated_tokens\":" << res.output_tokens.size() << ","
                   << "\"ttft_ms\":" << res.ttft_ms << ","
                   << "\"total_ms\":" << res.total_ms << ","
                   << "\"prefill_tok_s\":" << res.prefill_tok_s << ","
                   << "\"decode_tok_s\":" << res.decode_tok_s << "}";
                send_http(cfd, 200, "OK", "application/json", os.str());
            }
        } else {
            send_http(cfd, 404, "Not Found", "application/json", "{\"error\":\"not found\"}");
        }
        ::close(cfd);
    }

    ::close(server_fd);
    runner.unload();
    release_kernel_caches();
    ctx.shutdown();
    return 0;
}
