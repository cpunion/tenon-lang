# Tenon AI Bench — 100% Pure-Tenon Metal vs. PyTorch MPS & 7-Engine LLM Serving Arena

Apples-to-apples performance, concurrency, and memory benchmark running **real model weights** on Apple Silicon (`Apple M4 Max`, macOS ARM64):

1. **100% Pure-Tenon Edition (`pure_tenon/` + `kernels/` + `formats/`)**:
   - **Zero** `MPSGraph`, **zero** `MPSMatrixMultiplication`, **zero** `llama.cpp`, **zero** `whisper.cpp`, **zero** Python/PyTorch/diffusers/transformers.
   - Generic 288-line Metal compute driver (`pure_tenon/metal_compute.m` — zero AI/math/shader code) plus **62 formally verified GPU compute shaders written in pure Tenon `@kernel`** (`kernels/ai_kernels.tn`), compiled by Tenon's own `gpu_shader.rs` into Apple Metal MSL with hardware `simdgroup_matrix` MMA intrinsics (`gpu_mma_*`, `gpu_simd_barrier`, `gpu_u16_bits_to_f16`).
   - **PyTorch / Candle-Style Composable GPU Module Framework (`formats/tensor_nn.tn` + `pure_tenon/gpu_nn.tn`)**:
     - `GpuTensor` (typed strided Metal buffer view), `ArenaAlloc` (O(1) 256B-aligned bump scratch allocator with `mark()`/`rewind()`), `VarBuilder` (hierarchical `.pp("blk").pp("0")` unifying GGUF v3 & `.safetensors`).
     - `pub interface GpuModule` + heterogeneous `Sequential { layers List[dyn GpuModule] }` + `Residual`, `RMSNorm`, `LayerNorm`, `Conv1d`, `SiLU`, `GELU`, `GELUExact`, `Q8Linear`, `Linear` (auto-dispatches `M=1` FP16 GEMV vs `64×64`/`32×32` hardware MMA), `LoRALinear`, `EmbeddingQ8`, `SwiGLUMLP`, `PagedGQAAttn`, `LlamaBlock`, `LlamaModel`, `WhisperEncoderBlock`, and `WhisperDecoderBlock`.
   - **Pure-Tenon vLLM-Grade Serving Engine (`formats/vllm_scheduler.tn` + `pure_tenon/pure_vllm.tn`)**:
     - Block-level **PagedAttention** (`KV_BLOCK_SIZE = 16`, 384 blocks = 6,144 tokens) with flipped `BM=16, BN=64` hardware MMA (`k_q8_0_gemm_batch_mma`), 64-bit chain-hashed **Radix Prefix KV Cache** with refcounting & LRU eviction, **Iteration-Level Continuous Batching**, and a non-blocking `kqueue`/`epoll` OpenAI HTTP/1.1 + SSE server — all compiled with LLM + SD-Turbo + Whisper ASR into a single **665 KiB** native binary linking only Apple's 4 OS frameworks (`libSystem`, `Metal`, `Foundation`, `libobjc`).
   - **SD-Turbo (`stabilityai/sd-turbo`, 100% FP16 NHWC)**: Direct-device zero-barrier `simdgroup_load` FP16 GEMM, stripped Winograd F(2×2, 3×3), 360-TG Split-Tap MMA (`H=8`), Direct-L1 3×3 Conv2D, Direct FlashAttention-2 (`k_flash_attn_d64_mma`), 3-stage MMA VAE mid-attention, and pure-Tenon RFC 2083 PNG encoder.
   - **Whisper ASR (`openai/whisper-tiny`, 100% FP16 Metal, `pure_tenon/pure_whisper.tn` + `formats/whisper_audio.tn`)**: Pure-Tenon RIFF/WAVE PCM16 parser, GPU STFT + Slaney 80-bin Log-Mel Spectrogram (`99.94%` bit-exact FP16 vs HuggingFace `WhisperFeatureExtractor`), 10-layer Encoder composed in ONE `Sequential` (`Conv1d -> GELUExact -> Conv1d -> GELUExact -> WhisperPosAdd -> 4× WhisperEncoderBlock -> LayerNorm`), 4-layer Decoder `Sequential` with zero-copy self-attn KV cache & precomputed cross-attn K/V cache, tied `embed_tokens` FP16→FP32 GEMV + 2-stage GPU Argmax, and pure-Tenon GPT-2 byte-level BPE decoder (`Perceus live_objects=0`).
2. **Python PyTorch MPS Interop Edition (`python_interop/`)**:
   - Tenon HTTP/1.1 client (`tenon_py_client.tn`, 69 KiB) calling Python PyTorch 2.15 MPS workers (`py_llm_worker.py` and `py_sd_worker.py`).
3. **7-Engine OpenAI HTTP/1.1 SSE Serving Arena (`bench_llm_arena.py`)**:
   - Benchmarks `pure-tenon-vllm`, `llama.cpp` (`llama-server`), `Ollama 0.19.0`, `mistral.rs 0.9.5`, `vllm-mlx 0.5.0`, `mlx-lm 0.32.2`, and `Modular MAX 26.7 / Mojo 1.2` sequentially on identical prompts (`temperature=0.0`, `max_tokens=64`, streaming SSE).

## Measured Results (Apple M4 Max, macOS ARM64)

### 1. Single-Stream LLM — `Llama-3.2-1B-Instruct-Q8_0.gguf` (1.24B, 16L, 128k vocab, 39-tok prompt, 62 generated tokens, 100% char-identical output)

| Metric | Pure-Tenon Baseline (PR #19) | **Pure-Tenon MMA (`@kernel` MSL)** | Python PyTorch 2.15 MPS (same GGUF → FP16) | Pure-Tenon MMA vs. Python |
|---|---:|---:|---:|---|
| Cold Load | 134.0 ms | **70.5 ms** | 1,327.8 ms | **Pure-Tenon 18.8× faster** |
| Private Memory (`phys_footprint`) | 211 MiB | **297 MiB** | 6,176 MiB | **Pure-Tenon 20.8× lower** |
| Warm Prefill TTFT (39 tok) | 116.7 ms | **13.0 ms** (**9.0× speedup**) | 18.6 ms | **Pure-Tenon 1.43× faster** |
| Warm Decode Throughput | 224.3 tok/s | **253.6 tok/s** | 105.7 tok/s | **Pure-Tenon 2.40× faster** |
| End-to-End 62-tok Latency | ~389 ms | **~258 ms** | ~605 ms (656.1 ms via HTTP IPC) | **Pure-Tenon 2.35× faster (2.55× vs IPC)** |
| Deployment Footprint | 217 KiB | **282 KiB** (520 KiB w/ vLLM) | 870 MiB Python venv | **~1,700–3,160× smaller** |

### 2. Multi-Concurrency LLM Serving Arena (OpenAI HTTP/1.1 + SSE, `Llama-3.2-1B-Instruct`)

All HTTP E2E throughput columns measure end-to-end streaming completion throughput over localhost HTTP/1.1 SSE (`bench_llm_arena.py`). In-process kernel throughput for `pure-tenon-vllm` (`PURE_BENCH_MODE=vllm`, zero HTTP framing) is reported separately below to avoid mixing HTTP E2E and kernel-only metrics.

> **Token counting note**: `bench_llm_arena.py` requests `stream_options: {"include_usage": true}` and records `tok_source` (`"usage"` when the server returns `usage.completion_tokens`, or `"sse_chunks"` fallback when a server omits streaming `usage`). Earlier 5-engine baseline rows (`pure-tenon-vllm`, `llama.cpp`, `ollama`, `mistral.rs`, `vllm-mlx`) were collected prior to `include_usage`, where `pure-tenon-vllm` and `llama.cpp` emitted `usage` while `ollama`/`mistral.rs`/`vllm-mlx` used 1-token-per-SSE-chunk fallback; re-running `bench_llm_arena.py` now records `tok_source` per engine in `JSON_ARENA`.

| Engine | Weights / Backend | Footprint | Ready (ms) | `B=1` HTTP TTFT | `B=1` HTTP Dec | `B=4` HTTP Agg | `B=8` HTTP Agg | `B=16` HTTP Agg | Prefix Cache (`Cold → Warm`) | RSS (MiB) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Pure-Tenon vLLM (`gpu_nn.tn`)** | Q8_0 GGUF · Metal (`@kernel` MSL) | **520 KiB** (OS libs only) | **573.8** | **13.5 ms** | **230.5 tok/s** | 390–484† | **671–835**† | **612.9** | **184.3 → 47.6 ms** *(3.87×, high-load run)* | **315** *(337 pre-compact)* |
| **llama.cpp (`llama-server -np 16 -fa on`)** | Q8_0 GGUF · Metal GGML | 41 MiB | 6,443.7 | 39.8 ms | 219.4 tok/s | **539.6** | 671.2 | 416.8 | 29.8 → 14.8 ms | 1,743 |
| **Ollama 0.19.0** | Q8_0 GGUF · Metal | 73 MiB | — *(daemon)* | 125.4 ms | 183.4 tok/s | 116–122 | 116–122 | 116–122 | — | 2,064 |
| **mistral.rs 0.9.5** | Q8_0 GGUF · Rust+Candle Metal | 155 MiB | 29,789 | 40.8 ms | 130.7 tok/s | 124.4 | 140.6 | 190.6 | — | 2,843 |
| **vllm-mlx 0.5.0** | MLX 8-bit · Metal | 1.5 GiB venv | 52,962 | 100.0 ms | 104.7 tok/s | 155.1 | 261.2 | 364.7 | — | 1,857 |
| **mlx-lm 0.32.2** *(high host load)* | MLX 8-bit · Metal | 1.5 GiB venv | 46,654 | 263.4 ms | 77.1 tok/s | 98.5 | 172.8 | `503` | 617.9 → 106.8 ms | 1,737 |
| **Modular MAX 26.7 / Mojo 1.2** *(Metal GPU)* | BF16 · KGEN→Metal | 1.4 GiB + 839 MB MetalToolchain | **>480 s timeout** *(1st compile)* | — | — | — | — | — | — | — |
| **Modular MAX 26.7 / Mojo 1.2** *(CPU fallback)* | FP32 · CPU | 1.4 GiB venv | 158,646 | 1,158.8 ms | 1.9 tok/s | 1.7 | — *(skipped)* | — *(skipped)* | 1,111.6 → 526.4 ms | 10,648 |

† *In-process kernel-only throughput (`PURE_BENCH_MODE=vllm`, zero HTTP framing, quiet host): `B=1` **245.6 tok/s**, `B=4` **617.8 tok/s**, `B=8` **1,276.9 tok/s**, `B=16` **1,798–1,992 tok/s** (`0.20 ms` CPU encode + `8.90 ms` GPU step across 16 `Sequential(dyn LlamaBlock)` layers), Radix Prefix Cache Cold **28.1 ms → Warm 10.7 ms** (96 tokens saved).*

#### Mojo 1.2 Native AOT & Python Interop Microbenchmark (Apple M4 Max)
- **Mojo 1.2 → Python in-process C-API (`std.python.Python`)**: `numpy` import `733.1 ms`, `sum(1M float32)` `0.845 ms` (zero IPC serialization overhead).
- **Mojo 1.2 native Metal kernel (`max.gpu.host.DeviceContext`, 10-line `vec_add`)**: AOT compile time **`46.80 s`**, binary `216 KiB` dynamically linking `@rpath/libKGENCompilerRTShared.dylib` + `@rpath/libAsyncRTMojoBindings.dylib` (1.4 GiB Modular runtime + 839 MB Xcode `MetalToolchain`), Metal init `750.2 ms`, cold kernel `19.26 ms`, warm 4M-float add `0.559 ms`.
- **Contrast with Tenon**: Tenon compiles 54 formally verified `@kernel` MSL shaders via Apple's built-in `MTLDevice newLibraryWithSource:` (zero Xcode `MetalToolchain` dependency) in ~110 ms and produces a 520 KiB binary linking only OS frameworks.

### 3. Image Generation — `stabilityai/sd-turbo` (FP16 `.safetensors`, 512×512 PNG)

| Metric | Pure-Tenon Baseline (PR #19) | **Pure-Tenon MMA (`@kernel` MSL)** | Python PyTorch 2.15 MPS (`diffusers`) | Pure-Tenon MMA vs. Python |
|---|---:|---:|---:|---|
| Cold Load | 104.6 ms | **98.7 ms** | 846.2 ms | **Pure-Tenon 8.6× faster** |
| Cold 1st Image (Load + Cold 1-step) | 2,506.8 ms | **618.8 ms** (**4.05× speedup**) | 1,344.1 ms | **Pure-Tenon 2.17× faster** |
| Private Memory (`phys_footprint`) | 1,061 MiB | **764 MiB** | 5,008 MiB | **Pure-Tenon 6.6× lower** |
| Warm 1-step 512×512 | 1,420.6 ms | **248.7 ms** (**5.71× speedup**; CLIP 10.5 / UNet 91.6 / VAE 137.6 / PNG 9.0) | 258.6 ms (316.0 ms via HTTP IPC) | **Pure-Tenon 1.04× faster (1.27× vs IPC)** |
| Warm 4-step 512×512 | 2,717.4 ms | **524.4 ms** (**5.18× speedup**; CLIP 10.5 / UNet 366.3 / VAE 137.9 / PNG 9.7) | **498.0 ms** (503.3 ms via HTTP IPC) | Within 5% of closed-source MPSGraph |
| 512×512 PNG Encode | 8.9 ms | **9.0 ms** (pure-Tenon RFC 2083) | 12.2 ms (Pillow) | **Pure-Tenon 1.36× faster** |

### 4. Automatic Speech Recognition — `openai/whisper-tiny` (FP16 Metal, Greedy Decoding, 4-Engine Benchmark)

Exact same model (`openai/whisper-tiny` / `ggml-tiny.bin`), fixed greedy decoding (`temperature=0.0`, `beam_size=1`, `language="en"`, `task="transcribe"`, `no_timestamps=True`, forced prefix `[50258, 50259, 50359, 50363]`, max 224 new tokens, stop on `50257`), warm median of 5 runs, Peak RSS measured via `/usr/bin/time -l` (`maximum resident set size`):

#### Audio 1: `jfk.wav` (11.00s real human speech, 16 kHz mono 16-bit PCM)
| Engine | Token Match (vs PyTorch MPS) | WER (GT) | WER (Ref) | Cold-Start Wall (ms) | Warm Median (ms) | Mel+Enc (ms) | Decode (ms) | RTF | xRT | Peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Pure-Tenon Metal (`gpu_nn.tn`, 665 KiB)** | **28/28 (100%)** | **0.00%** | **0.00%** | **274.8** | **107.43** | **14.01** | **89.12** | **0.0098** | **102.4×** | **147.6** |
| **`whisper.cpp` Metal (`ggml-tiny.bin`)** | N/A (CLI, char-identical) | 0.00% | 0.00% | 989.5 | 343.32 | 159.69 | 173.61 | 0.0312 | 32.0× | 223.4 |
| **PyTorch MPS (FP16)** | 28/28 (ref) | 0.00% | 0.00% | 9,695.5 | 391.64 | 34.48 | 357.42 | 0.0356 | 28.1× | 654.5 |
| **PyTorch CPU (FP32)** | 28/28 (100%) | 0.00% | 0.00% | 9,093.7 | 624.85 | 169.74 | 410.67 | 0.0568 | 17.6× | 651.2 |

#### Audio 2: `speech_30s.wav` (27.90s clean speech, full 30s single-window)
| Engine | Token Match (vs PyTorch MPS) | WER (GT) | WER (Ref) | Cold-Start Wall (ms) | Warm Median (ms) | Mel+Enc (ms) | Decode (ms) | RTF | xRT | Peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Pure-Tenon Metal (`gpu_nn.tn`, 665 KiB)** | **91/91 (100%)** | **2.82%** | **0.00%** | **527.6** | **335.13** | **13.90** | **314.84** | **0.0120** | **83.3×** | **152.2** |
| **`whisper.cpp` Metal (`ggml-tiny.bin`)** | N/A (CLI, char-identical) | 2.82% | 0.00% | 881.1 | 674.53 | 81.86 | 498.16 | 0.0242 | 41.4× | 226.1 |
| **PyTorch MPS (FP16)** | 91/91 (ref) | 2.82% | 0.00% | 5,464.4 | 907.56 | 25.94 | 883.25 | 0.0325 | 30.7× | 659.8 |
| **PyTorch CPU (FP32)** | 91/91 (100%) | 2.82% | 0.00% | 8,172.0 | 758.08 | 109.08 | 621.81 | 0.0272 | 36.8× | 657.7 |

- **GPU Mel Parity vs HuggingFace `WhisperFeatureExtractor`**: **99.94%** bit-exact FP16 bins on `jfk.wav` (`99.67%` on `speech_30s.wav`), max diff vs HF FP16 = `4.883e-4` (exact 1 FP16 ULP), mean diff = `4.52e-8`.
- **Perceus Deterministic Zero-Leak Proof**: `TENON_PRINT_STATS=1` verifies `live_objects=0` on both `jfk.wav` and `speech_30s.wav`.

## Running

```bash
# Cross-platform unit tests & @kernel formal verification (Linux & macOS)
./target/release/tenon check --mir-verify apps/tenon-ai-bench/kernels/ai_kernels.tn
./target/release/tenon test apps/tenon-ai-bench/formats

# Build & run pure-Tenon unified native binary (Llama / vLLM / SD-Turbo / Whisper ASR)
./target/release/tenon build --opt O3 -o /tmp/pure_tenon_ai apps/tenon-ai-bench/pure_tenon/main.tn
PURE_BENCH_MODE=vllm /tmp/pure_tenon_ai
PURE_BENCH_MODE=vllm_serve TENON_VLLM_ADDR=127.0.0.1:18910 /tmp/pure_tenon_ai
TENON_PRINT_STATS=1 PURE_BENCH_MODE=whisper PURE_WHISPER_MODEL=/tmp/models/whisper-tiny PURE_WHISPER_AUDIO=/opt/homebrew/share/whisper-cpp/jfk.wav /tmp/pure_tenon_ai

# 4-engine Whisper ASR Benchmark (Pure-Tenon Metal vs whisper.cpp Metal vs PyTorch MPS vs PyTorch CPU)
apps/tenon-ai-bench/.venv/bin/python apps/tenon-ai-bench/bench_whisper_asr.py --runs 5

# Multi-engine HTTP/1.1 SSE Arena (requires local GGUF + engine binaries / venvs)
apps/tenon-ai-bench/.venv/bin/python apps/tenon-ai-bench/bench_llm_arena.py
```
