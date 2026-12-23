# Streamwork

**Streamwork** is a standalone C++20/CUDA inference engine built natively for NVIDIA GPUs (Ampere / Ada / Hopper / Blackwell `sm_120`), combining:

- **FITQ v1.0 (Fewest-Instruction Trellis Quantization)** — branchless 32-bit integer GPU decoders for all 7 trellis code types (`t2`, `t2p5`, `t3`, `t3p5`, `t4`, `t5`, `t6`), block-Hadamard FWHT rotations (`rot_in`, `rot_out`), and `.fitq` container streaming.
- **3-Tier PCIe Memory Streaming** — `DirectIOReader` (`O_DIRECT` NVMe), `PinnedHostPool` (LRU `cudaHostAlloc`), `ExpertStreamingCache` (MoE VRAM slab cache with bidirectional `cudaEvent` compute/H2D overlap), and `HostStreamedKVCache` (Sink+Tail VRAM + pinned RAM middle blocks + event-chained sparse PCIe gather).
- **High-Throughput CUDA Kernels** — RMSNorm, SwiGLU, NeoX RoPE, cuBLASLt BF16 Tensor Core GEMM, FITQ decode GEMV & Tensor Core prefill GEMM, Paged GQA Decode Attention, and P2P / 4-slot ring-buffered host-staged AllReduce.

## Build & Verify (Linux / WSL2 with CUDA Toolkit 12/13)

```bash
cmake -S . -B build -G Ninja -DSW_CUDA_ARCHS="120" -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build build
ctest --test-dir build --output-on-failure
```
