# Tenon AI Bench — 100% Pure-Tenon Metal vs. Python PyTorch MPS

Apples-to-apples performance & memory benchmark comparing two architectures running the **exact same real weights** on Apple Silicon:

1. **100% Pure-Tenon Edition (`pure_tenon/` + `kernels/` + `formats/`)**:
   - **Zero** `moe_stream_shim.m`, **zero** `llama.cpp`, **zero** Python/PyTorch/diffusers.
   - Only a generic 284-line Metal compute driver (`pure_tenon/metal_compute.m` — zero AI/math/shader code) plus **25 GPU compute shaders written in pure Tenon `@kernel`** (`kernels/ai_kernels.tn`) compiled by Tenon's own `gpu_shader.rs` into Apple Metal MSL.
   - Pure-Tenon GGUF v3 & `.safetensors` parsers (`formats/`), pure-Tenon Llama-3 & CLIP BPE tokenizers, pure-Tenon Llama-3.2-1B-Instruct engine, pure-Tenon `stabilityai/sd-turbo` (CLIP ViT-H/14 + SD-2.1 UNet + AutoencoderKL VAE + Euler Discrete Scheduler), and pure-Tenon RFC 2083 PNG encoder — all compiled into a single **217 KiB** native binary!
2. **Python PyTorch MPS Interop Edition (`python_interop/`)**:
   - Tenon HTTP/1.1 client (`tenon_py_client.tn`, 69 KiB) calling Python PyTorch 2.15 MPS workers (`py_llm_worker.py` loading the exact same GGUF into FP16 MPS, and `py_sd_worker.py` running `diffusers` `AutoPipelineForText2Image` on MPS).

## Measured Results (Apple M4 Max, macOS ARM64)

### 1. LLM — `Llama-3.2-1B-Instruct-Q8_0.gguf` (1.24B, 16L, 128k vocab, 62 generated tokens, 100% token-identical output)

| Metric | 100% Pure-Tenon (`@kernel` MSL) | Python PyTorch MPS (same GGUF → FP16) | Delta |
|---|---:|---:|---|
| Cold Load | **134.0 ms** | 1,458.1 ms | **Pure-Tenon 10.9× faster** |
| Private Memory (`phys_footprint`) | **211 MiB** | 6,177 MiB | **Pure-Tenon 29.3× lower** |
| Warm Decode Throughput | **224.3 tok/s** | 104.7 tok/s | **Pure-Tenon 2.14× faster** |
| Warm Prefill TTFT (39 tok) | 116.7 ms | **19.2 ms** | Python 6.1× faster (batched GEMM) |
| End-to-End 62-tok Latency | **~389 ms** | ~602 ms (659.7 ms via HTTP IPC) | **Pure-Tenon 1.7× faster** |
| Deployment Footprint | **217 KiB** (LLM + SD + PNG) | 870 MiB Python venv | **~4,050× smaller** |

### 2. Image Generation — `stabilityai/sd-turbo` (FP16 `.safetensors`, 512×512 PNG)

| Metric | 100% Pure-Tenon (`@kernel` MSL) | Python PyTorch MPS (`diffusers`) | Delta |
|---|---:|---:|---|
| Cold Load | **104.6 ms** | 1,094.0 ms | **Pure-Tenon 10.5× faster** |
| Cold 1st Image (Load + Cold 1-step) | **2,506.8 ms** | 3,893.7 ms | **Pure-Tenon 1.55× faster** |
| Private Memory (`phys_footprint`) | **1,061 MiB** | 5,008 MiB | **Pure-Tenon 4.7× lower** |
| Warm 1-step 512×512 | 1,420.6 ms (CLIP 32.7 / UNet 429.4 / VAE 949.0 / PNG 9.5) | **260.3 ms** (324.7 ms via HTTP IPC) | Python/MPSGraph 5.5× faster |
| Warm 4-step 512×512 | 2,717.4 ms (CLIP 32.8 / UNet 1,723.5 / VAE 952.2 / PNG 8.9) | **499.6 ms** (503.2 ms via HTTP IPC) | Python/MPSGraph 5.4× faster |
| 512×512 PNG Encode | **8.9 ms** (pure-Tenon RFC 2083) | 12.3 ms (Pillow) | **Pure-Tenon 1.4× faster** |

## Running

```bash
# Cross-platform unit tests & @kernel formal verification (Linux & macOS)
./target/release/tenon check --mir-verify apps/tenon-ai-bench/kernels/ai_kernels.tn
./target/release/tenon test apps/tenon-ai-bench/formats

# Full Apple Silicon head-to-head benchmark (requires local GGUF + cached sd-turbo + .venv)
./apps/tenon-ai-bench/bench_compare.sh
```
