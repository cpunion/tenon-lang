# Tenon AI Bench — 100% Pure-Tenon Metal vs. Python PyTorch MPS

Apples-to-apples performance & memory benchmark comparing two architectures running the **exact same real weights** on Apple Silicon:

1. **100% Pure-Tenon Edition (`pure_tenon/` + `kernels/` + `formats/`)**:
   - **Zero** `MPSGraph`, **zero** `MPSMatrixMultiplication`, **zero** `moe_stream_shim.m`, **zero** `llama.cpp`, **zero** Python/PyTorch/diffusers.
   - Only a generic 288-line Metal compute driver (`pure_tenon/metal_compute.m` — zero AI/math/shader code) plus **48 formally verified GPU compute shaders written in pure Tenon `@kernel`** (`kernels/ai_kernels.tn`) compiled by Tenon's own `gpu_shader.rs` into Apple Metal MSL using hardware `simdgroup_matrix` MMA intrinsics (`gpu_mma_*`, `gpu_simd_barrier`, `gpu_u16_bits_to_f16`).
   - Key pure-Tenon GPU algorithms:
     - **LLM Prefill (`Llama-3.2-1B-Instruct-Q8_0`)**: Split-K hardware `simdgroup_float8x8` MMA (`k_q8_0_gemm_mma` + `k_splitk_reduce`) reading 2-byte-aligned `UInt16` Q8_0 blocks directly with FP16 activation pipeline (`k_rmsnorm_f16`, `k_gqa_prefill_attn`, `k_swiglu_mul_f16`).
     - **SD-Turbo (`stabilityai/sd-turbo`, 100% FP16 NHWC)**: Direct-device zero-barrier `simdgroup_load` FP16 GEMM (`k_gemm_f16_tiled` / `k_gemm_f16_small`, single & batched), stripped **Winograd F(2×2, 3×3)** (`H=32..512`, 20–23 eff. TFLOPS, `<= 32 MiB` strip buffers), 360-TG **Split-Tap MMA** (`k_conv2d_h8_splittap` + `k_conv2d_h8_reduce9` for UNet `H=8`), Direct-L1 3×3 Conv2D (`H=16` & stride-2), **Direct FlashAttention-2** (`k_flash_attn_d64_mma`), 3-stage MMA VAE mid-attention, and 2-pass coalesced NHWC GroupNorm with fused SiLU & 1px zero-padding.
   - Pure-Tenon GGUF v3 & `.safetensors` parsers (`formats/`), pure-Tenon Llama-3 & CLIP BPE tokenizers, pure-Tenon Llama-3.2-1B-Instruct engine, pure-Tenon `stabilityai/sd-turbo` (CLIP ViT-H/14 + SD-2.1 UNet + AutoencoderKL VAE + Euler Discrete Scheduler), and pure-Tenon RFC 2083 PNG encoder — all compiled into a single **282 KiB** native binary!
2. **Python PyTorch MPS Interop Edition (`python_interop/`)**:
   - Tenon HTTP/1.1 client (`tenon_py_client.tn`, 69 KiB) calling Python PyTorch 2.15 MPS workers (`py_llm_worker.py` loading the exact same GGUF into FP16 MPS, and `py_sd_worker.py` running `diffusers` `AutoPipelineForText2Image` on MPS).

## Measured Results (Apple M4 Max, macOS ARM64)

### 1. LLM — `Llama-3.2-1B-Instruct-Q8_0.gguf` (1.24B, 16L, 128k vocab, 39-tok prompt, 62 generated tokens, 100% char-identical output)

| Metric | Pure-Tenon Baseline (PR #19) | **Pure-Tenon MMA (`@kernel` MSL)** | Python PyTorch 2.15 MPS (same GGUF → FP16) | Pure-Tenon MMA vs. Python |
|---|---:|---:|---:|---|
| Cold Load | 134.0 ms | **70.5 ms** | 1,327.8 ms | **Pure-Tenon 18.8× faster** |
| Private Memory (`phys_footprint`) | 211 MiB | **297 MiB** | 6,176 MiB | **Pure-Tenon 20.8× lower** |
| Warm Prefill TTFT (39 tok) | 116.7 ms | **13.0 ms** (**9.0× speedup**) | 18.6 ms | **Pure-Tenon 1.43× faster** |
| Warm Decode Throughput | 224.3 tok/s | **253.6 tok/s** | 105.7 tok/s | **Pure-Tenon 2.40× faster** |
| End-to-End 62-tok Latency | ~389 ms | **~258 ms** | ~605 ms (656.1 ms via HTTP IPC) | **Pure-Tenon 2.35× faster (2.55× vs IPC)** |
| Deployment Footprint | 217 KiB | **282 KiB** (LLM + SD + 48 shaders + PNG) | 870 MiB Python venv | **~3,160× smaller** |

### 2. Image Generation — `stabilityai/sd-turbo` (FP16 `.safetensors`, 512×512 PNG)

| Metric | Pure-Tenon Baseline (PR #19) | **Pure-Tenon MMA (`@kernel` MSL)** | Python PyTorch 2.15 MPS (`diffusers`) | Pure-Tenon MMA vs. Python |
|---|---:|---:|---:|---|
| Cold Load | 104.6 ms | **98.7 ms** | 846.2 ms | **Pure-Tenon 8.6× faster** |
| Cold 1st Image (Load + Cold 1-step) | 2,506.8 ms | **618.8 ms** (**4.05× speedup**) | 1,344.1 ms | **Pure-Tenon 2.17× faster** |
| Private Memory (`phys_footprint`) | 1,061 MiB | **764 MiB** | 5,008 MiB | **Pure-Tenon 6.6× lower** |
| Warm 1-step 512×512 | 1,420.6 ms | **248.7 ms** (**5.71× speedup**; CLIP 10.5 / UNet 91.6 / VAE 137.6 / PNG 9.0) | 258.6 ms (316.0 ms via HTTP IPC) | **Pure-Tenon 1.04× faster (1.27× vs IPC)** |
| Warm 4-step 512×512 | 2,717.4 ms | **524.4 ms** (**5.18× speedup**; CLIP 10.5 / UNet 366.3 / VAE 137.9 / PNG 9.7) | **498.0 ms** (503.3 ms via HTTP IPC) | Within 5% of closed-source MPSGraph |
| 512×512 PNG Encode | 8.9 ms | **9.0 ms** (pure-Tenon RFC 2083) | 12.2 ms (Pillow) | **Pure-Tenon 1.36× faster** |

## Running

```bash
# Cross-platform unit tests & @kernel formal verification (Linux & macOS)
./target/release/tenon check --mir-verify apps/tenon-ai-bench/kernels/ai_kernels.tn
./target/release/tenon test apps/tenon-ai-bench/formats

# Full Apple Silicon head-to-head benchmark (requires local GGUF + cached sd-turbo + .venv)
./apps/tenon-ai-bench/bench_compare.sh
```
