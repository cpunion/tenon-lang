# Tenon AI Bench — 100% Pure-Tenon Metal vs. PyTorch MPS & 7-Engine LLM Serving Arena

Apples-to-apples performance, concurrency, and memory benchmark running **real model weights** on Apple Silicon (`Apple M4 Max`, macOS ARM64):

1. **100% Pure-Tenon Edition (`pure_tenon/` + `kernels/` + `formats/`)**:
   - **Zero** `MPSGraph`, **zero** `MPSMatrixMultiplication`, **zero** `llama.cpp`, **zero** `whisper.cpp`, **zero** Python/PyTorch/diffusers/transformers.
   - Generic 288-line Metal compute driver (`pure_tenon/metal_compute.m` — zero AI/math/shader code) plus **116 formally verified GPU compute shaders written in pure Tenon `@kernel`** (`kernels/ai_kernels.tn`), compiled by Tenon's own `gpu_shader.rs` into Apple Metal MSL with hardware `simdgroup_matrix` MMA intrinsics (`gpu_mma_*`, `gpu_simd_barrier`, `gpu_u16_bits_to_f16`).
   - **PyTorch / Candle-Style Composable GPU Module Framework (`formats/tensor_nn.tn` + `pure_tenon/gpu_nn.tn`)**:
     - `GpuTensor` (typed strided Metal buffer view), `ArenaAlloc` (O(1) 256B-aligned multi-slab bump scratch allocator with `mark()`/`rewind()`), `VarBuilder` (hierarchical `.pp("blk").pp("0")` unifying GGUF v3 & `.safetensors`).
     - `pub interface GpuModule` + heterogeneous `Sequential { layers List[dyn GpuModule] }` + `Residual`, `RMSNorm`, `RMSNormF16`, `LayerNorm`, `LayerNormF32`, `Conv1d`, `Conv1dF32`, `SiLU`, `GELU`, `GELUExact`, `GELUTanhF32`, `LeakyReLUF32`, `Q8Linear`, `Linear` (auto-dispatches `M=1` 128B-coalesced packed-U32 FP16 GEMV vs `32×32`/`64×64` hardware MMA), `LinearF32`, `LoRALinear`, `EmbeddingQ8`, `SwiGLUMLP`, `PagedGQAAttn`, `LlamaBlock`, `LlamaModel`, `WhisperEncoderBlock`, `WhisperDecoderBlock`, Kokoro-82M modules (`KokoroAlbert`, `KokoroPredictor`, `KokoroTextEnc`, `KokoroDecoderPre`, `KokoroGenerator`), and SmolVLM2-500M modules (`VlmPatchEmbed`, `SiglipEncoderBlock`, `VlmPixelShuffle`, `SmolLm2Block`).
   - **Pure-Tenon vLLM-Grade Serving Engine (`formats/vllm_scheduler.tn` + `pure_tenon/pure_vllm.tn`)**:
     - Block-level **PagedAttention** (`KV_BLOCK_SIZE = 16`, 384 blocks = 6,144 tokens) with flipped `BM=16, BN=64` hardware MMA (`k_q8_0_gemm_batch_mma`), 64-bit chain-hashed **Radix Prefix KV Cache** with refcounting & LRU eviction, **Iteration-Level Continuous Batching**, and a non-blocking `kqueue`/`epoll` OpenAI HTTP/1.1 + SSE server — all compiled with LLM + SD-Turbo + Whisper ASR + Kokoro-82M TTS + SmolVLM2-500M VLM into a single **1,156.7 KiB** native binary linking only Apple's 4 OS frameworks (`libSystem`, `Metal`, `Foundation`, `libobjc`).
   - **SD-Turbo (`stabilityai/sd-turbo`, 100% FP16 NHWC)**: Direct-device zero-barrier `simdgroup_load` FP16 GEMM, stripped Winograd F(2×2, 3×3), 360-TG Split-Tap MMA (`H=8`), Direct-L1 3×3 Conv2D, Direct FlashAttention-2 (`k_flash_attn_d64_mma`), 3-stage MMA VAE mid-attention, and pure-Tenon RFC 2083 PNG encoder.
   - **Whisper ASR (`openai/whisper-tiny`, 100% FP16 Metal, `pure_tenon/pure_whisper.tn` + `formats/whisper_audio.tn`)**: Pure-Tenon RIFF/WAVE PCM16 parser, GPU STFT + Slaney 80-bin Log-Mel Spectrogram (`99.94%` bit-exact FP16 vs HuggingFace `WhisperFeatureExtractor`), 10-layer Encoder composed in ONE `Sequential` (`Conv1d -> GELUExact -> Conv1d -> GELUExact -> WhisperPosAdd -> 4× WhisperEncoderBlock -> LayerNorm`), 4-layer Decoder `Sequential` with zero-copy self-attn KV cache & precomputed cross-attn K/V cache, tied `embed_tokens` FP16→FP32 GEMV + 2-stage GPU Argmax, and pure-Tenon GPT-2 byte-level BPE decoder (`Perceus live_objects=0`).
   - **Kokoro-82M TTS (`hexgrad/Kokoro-82M`, `af_heart`, 24 kHz mono PCM16 WAV, `pure_tenon/pure_kokoro.tn` + `formats/kokoro_g2p.tn`)**: 100% Pure-Tenon English G2P frontend (zero Python/espeak at inference; 183,561-entry zero-copy byte-slice lexicon + punctuation/contractions/numbers/acronyms/morphology/LTS), exact FP32 ALBERT + BiLSTMs + TextEncoder + Predictor + 2-stage parallel AdaIN1d + Snake1D + GPU SineGen/SourceModuleHnNSF + 20-pt periodic Hann STFT/ISTFT paired with 64×64 zero-barrier `simdgroup_half8x8` MMA dilated `Conv1d` across all 48 Generator `AdaINResBlock1` convolutions, and pure-Tenon RIFF/WAVE PCM16 encoder (`Perceus live_objects=0`).
   - **SmolVLM2-500M Multimodal VLM (`HuggingFaceTB/SmolVLM2-500M-Video-Instruct`, 100% FP16 Metal, `pure_tenon/pure_vlm.tn` + `formats/vlm_io.tn`)**: Zero-Python PPM (P6) / BMP (24/32-bit) image decoder + center-aligned bilinear resizer, pure-Tenon HuggingFace `tokenizer.json` BPE encoder (`Digits` + GPT-2 `ByteLevel` + integer-hashed rank-ordered merges + 64-slot `<image>` chat template) & UTF-8 decoder, zero-copy FP16 `.safetensors` mmap, 12-layer SigLIP ViT (`k_gemm_f16_tiled` + hardware MMA `k_flash_attn_d64_mma`), 4×4 PixelShuffle connector (`[1024, 768] → [64, 960]`), and 32-layer SmolLM2-360M GQA (15:5) Llama-arch decoder with split-half RoPE, fused zero-barrier packed-U32 QKV/SwiGLU GEMVs, untied 49,280-vocab LM head, and 8-step GPU-pipelined CommandBuffers (`Perceus live_objects=0`).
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

### 5. Text-to-Speech — `hexgrad/Kokoro-82M` (`af_heart`, 24 kHz Mono PCM16 WAV, 3-Engine Benchmark)

Exact same 82M-parameter `KModel` weights (89 `weight_norm` layers folded offline in exact FP32 → 457 FP32 tensors, 309.6 MiB `.safetensors`), fixed voice `af_heart`, warm median of 5 runs, Peak RSS measured via `/usr/bin/time -l` (`maximum resident set size`, measured under concurrent host CPU load `load avg ~22`):

#### Stage A — Controlled Tensor Parity (Identical Phoneme IDs + Shared `SineGen` Noise Tensor vs PyTorch FP32)
| Test Sentence | Duration (`pred_dur`) | `F0` Cos / MAE | `N` Cos / MAE | `dec_out` Cos | Waveform Cos / MAE / RMSE | 80-bin Log-Mel Cos / MAE / L2 | PyTorch Self-Variance (Seed 1234 vs 5678) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Short** (6.20s, 248 frames) | **101/101 (100%)** | **1.000000** / `6.18e-5` | **1.000000** / `1.63e-6` | **1.000000** | **0.999589** / `6.22e-4` / `1.38e-3` | **0.999981** / `0.0218` / `0.0394` | `cos=0.999749` / `MAE=0.0873` / `L2=0.1446` |
| **Long** (13.60s, 544 frames) | **218/218 (100%)** | **1.000000** / `4.88e-5` | **1.000000** / `1.25e-6` | **1.000000** | **0.999480** / `7.12e-4` / `1.69e-3` | **0.999971** / `0.0251` / `0.0472` | `cos=0.999686` / `MAE=0.0962` / `L2=0.1555` |

#### Stage B & C — End-to-End Text → Pure-Tenon G2P → Metal Kokoro-82M → 24 kHz WAV
- **Short (6.20s, 148,800 samples)**: `"The quick brown fox jumps over the lazy dog, while Tenon compiles verified kernels to Metal."`
  - **Pure-Tenon G2P vs Official `misaki`**: **100/101 (99.01%)** exact token match (single vowel reduction `ə` vs `ᵻ` in `"verified"`, 0 frame difference).
  - **Audio Health**: `peak=0.3750`, `rms=-26.36 dBFS`, `dc=5.28e-6`, `0` clipped, `0` NaN/Inf; End-to-End Log-Mel vs ref `cos=0.987334` (shared RNG) / `0.987205` (stochastic).

| Engine | Cold-Start Wall (ms) | Load (ms) | G2P (ms) | Warm Median (ms) | RTF | xRT | Peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Pure-Tenon Metal (`gpu_nn.tn`, 993 KiB)** | **286.5** | **188.91** | **0.04** | **70.76** | **0.0114** | **87.6×** | **485.9** *(phys 637, arena 129)* |
| **PyTorch MPS (FP32)** | 11,535.8 | 2,042.65 | 4.57 | 292.20 | 0.0471 | 21.2× | 1,414.5 |
| **PyTorch CPU (FP32)** | 7,519.1 | 1,660.04 | 2.18 | 715.38 | 0.1154 | 8.7× | 1,801.9 |

- **Long (13.60s, 326,400 samples)**: `"Welcome to Tenon, a verified systems language. In 2026, it doesn't need garbage collection; it runs speech synthesis on Apple Silicon with predictable memory and native Metal compute shaders."`
  - **Pure-Tenon G2P vs Official `misaki`**: **217/218 (99.54%)** exact token match (same single `ə` vs `ᵻ` in `"verified"`, 0 frame difference).
  - **Audio Health & Whisper Round-Trip ASR**: `peak=0.6016`, `rms=-25.61 dBFS`, `dc=1.17e-5`, `0` clipped, `0` NaN/Inf; End-to-End Log-Mel vs ref `cos=0.998952` (shared RNG) / `0.998809` (stochastic); `whisper-tiny` round-trip ASR is **100% character-identical (`0.00%` WER vs PyTorch Ref)**.

| Engine | Cold-Start Wall (ms) | Load (ms) | G2P (ms) | Warm Median (ms) | RTF | xRT | Peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Pure-Tenon Metal (`gpu_nn.tn`, 993 KiB)** | **369.4** | **195.36** | **0.06** | **202.45** | **0.0149** | **67.2×** | **488.5** *(phys 639, arena 283)* |
| **PyTorch MPS (FP32)** | 13,457.5 | 2,758.16 | 6.54 | 799.05 | 0.0588 | 17.0× | 1,413.0 |
| **PyTorch CPU (FP32)** | 9,497.5 | 1,657.87 | 3.74 | 1,660.32 | 0.1221 | 8.2× | 2,293.3 |

- **Pure-Tenon GPU Stage Profile**:
  - Short: `albert=9.01 | dur=7.25 | txt_enc=4.74 | f0n=6.51 | dec_res=11.00 | sine_stft=0.36 | gen_s0=15.00 | gen_s1=22.69 | istft=1.81 ms`
  - Long: `albert=20.91 | dur=23.93 | txt_enc=14.17 | f0n=25.24 | dec_res=30.81 | sine_stft=8.87 | gen_s0=56.77 | gen_s1=81.60 | istft=5.99 ms`
- **Perceus Deterministic Zero-Leak Proof**: `TENON_PRINT_STATS=1` verifies `live_objects=0` on both Short and Long passages, plus all 20 unit tests in `apps/tenon-ai-bench/formats` (`live=0`).

### 6. Multimodal Vision-Language Model — `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` (FP16 Metal, 4-Engine Benchmark)

Exact same 500M-parameter model (489 FP16 tensors, 1,015.0 MiB `.safetensors`), fixed single-tile 512×512 input (`do_image_splitting=False`, `size={"longest_edge": 512}` → 64 visual tokens), fixed greedy decoding (`do_sample=False`, `temperature=0.0`, `max_new_tokens=64`), warm median of 5 runs (`--cpu-runs 2`), Peak RSS via `/usr/bin/time -l` (measured under concurrent host CPU load `load avg ~11–19`):

#### Stage A & B — Layer-by-Layer Tensor Parity & Pure-Tenon Frontend vs PyTorch MPS (FP16) & CPU (FP32)
| Test Image | Prompt Token Match | `vision_embeds` Cos / MAE | `vision_hidden` Cos / MAE | `image_embeds` Cos / MAE | `prefill_logits` Cos / MAE / Top-5 | Greedy 64-Tok Match |
|---|---:|---:|---:|---:|---:|---:|
| **`scene_bee`** (natural photo) | **85/85 (100%)** | **1.000000** / `4.27e-8` | **0.999995** / `1.52e-3` | **0.999999** / `4.98e-3` | **0.999998** / `8.20e-3` / **5/5** | **64/64 (100%)** |
| **`chart_metrics`** (bar chart OCR) | **84/84 (100%)** | **1.000000** / `2.46e-8` | **0.999995** / `1.35e-3` | **0.999999** / `4.81e-3` | **0.999997** / `6.34e-3` / **5/5** | **64/64 (100%)** |

#### Stage C — 4-Engine End-to-End Benchmark (`scene_bee.ppm/.png`, `"Describe what you see in this image in detail."`)
| Engine | Token Match (vs PyTorch MPS) | Cold-Start Wall (ms) | Warm Vision (ms) | Warm TTFT (ms) | Warm Decode (`tok/s`) | Warm E2E (ms) | Peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Pure-Tenon Metal (`gpu_nn.tn`, 1,156.7 KiB)** | **64/64 (100%)** | **556.2** | 28.02 *(23.3 quiet)* | **48.29** *(39.5 quiet)* | **244.74** *(260.0 quiet)* | **305.70** *(285.8 quiet)* | **103.4** *(phys 251)* |
| **Apple MLX (`mlx_vlm`, FP16)** | 64/64 (100%) | 4,725.1 | **21.61** | 118.90 *(42.4 quiet)* | 135.56 *(383 quiet)* | 628.49 *(221 quiet)* | 1,464.2 |
| **PyTorch MPS (FP16)** | 64/64 (ref) | 6,917.4 | 52.97 | 99.13 | 47.71 | 1,445.74 | 3,323.2 |
| **PyTorch CPU (FP32)** | 64/64 (100%) | 11,187.0 | 397.32 | 787.12 | 17.64 | 4,429.33 | 2,260.7 |

#### Stage C — 4-Engine End-to-End Benchmark (`chart_metrics.ppm/.png`, `"Read the chart and describe the values shown."`)
| Engine | Token Match (vs PyTorch MPS) | Cold-Start Wall (ms) | Warm Vision (ms) | Warm TTFT (ms) | Warm Decode (`tok/s`) | Warm E2E (ms) | Peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Pure-Tenon Metal (`gpu_nn.tn`, 1,156.7 KiB)** | **64/64 (100%)** | **1,559.9** *(701–839 warm cache)* | **33.28** *(23.3 quiet)* | **59.82** *(39.8 quiet)* | **195.45** *(250.9 quiet)* | **382.23** *(290.8 quiet)* | **99.8** *(phys 250)* |
| **Apple MLX (`mlx_vlm`, FP16)** | 64/64 (100%) | 9,843.0 | 34.07 | 97.73 | 94.13 | 780.31 | 1,463.9 |
| **PyTorch MPS (FP16)** | 64/64 (ref) | 8,150.7 | 46.87 | 85.58 | 48.07 | 1,396.04 | 3,323.5 |
| **PyTorch CPU (FP32)** | 64/64 (100%) | 7,679.4 | 330.16 | 514.59 | 27.52 | 2,809.59 | 2,255.6 |

- **Pure-Tenon GPU Stage Profile (quiet GPU)**: `vision_embed=0.30 | vision_blocks=22.39 (FlashAttention-2 MMA vs 36.98 ms MHA) | connector=0.63 | prefill=13.98 | decode=245.07 ms`.
- **Perceus Deterministic Zero-Leak Proof**: `TENON_PRINT_STATS=1` verifies `live_objects=0` on both `scene_bee` and `chart_metrics`, plus all 20 unit tests in `apps/tenon-ai-bench/formats` (`live=0`).

## Running

```bash
# Cross-platform unit tests & @kernel formal verification (Linux & macOS)
./target/release/tenon check --mir-verify apps/tenon-ai-bench/kernels/ai_kernels.tn
./target/release/tenon test apps/tenon-ai-bench/formats

# Build & run pure-Tenon unified native binary (Llama / vLLM / SD-Turbo / Whisper ASR / Kokoro-82M TTS / SmolVLM2-500M VLM)
./target/release/tenon build --opt O3 -o /tmp/pure_tenon_ai apps/tenon-ai-bench/pure_tenon/main.tn
PURE_BENCH_MODE=vllm /tmp/pure_tenon_ai
PURE_BENCH_MODE=vllm_serve TENON_VLLM_ADDR=127.0.0.1:18910 /tmp/pure_tenon_ai
TENON_PRINT_STATS=1 PURE_BENCH_MODE=whisper PURE_WHISPER_MODEL=/tmp/models/whisper-tiny PURE_WHISPER_AUDIO=/opt/homebrew/share/whisper-cpp/jfk.wav /tmp/pure_tenon_ai

# Export Kokoro-82M weights (folded FP32 weight_norm + af_heart + Misaki US lexicon) & run Pure-Tenon TTS
apps/tenon-ai-bench/.venv/bin/python apps/tenon-ai-bench/export_kokoro.py --out-dir /tmp/models/kokoro-82m
TENON_PRINT_STATS=1 PURE_BENCH_MODE=kokoro PURE_KOKORO_MODEL=/tmp/models/kokoro-82m PURE_KOKORO_TEXT="Hello from Tenon on Apple Silicon." PURE_KOKORO_OUT=/tmp/hello.wav /tmp/pure_tenon_ai

# Export SmolVLM2-500M FP16 weights, deterministic 512x512 test images & PyTorch parity dumps, then run Pure-Tenon VLM
apps/tenon-ai-bench/.venv/bin/python apps/tenon-ai-bench/export_vlm.py --model-dir /tmp/models/smolvlm2-500m
TENON_PRINT_STATS=1 PURE_BENCH_MODE=vlm PURE_VLM_MODEL=/tmp/models/smolvlm2-500m PURE_VLM_IMAGE=/tmp/models/smolvlm2-500m/samples/scene_bee.ppm PURE_VLM_PROMPT="Describe what you see in this image in detail." /tmp/pure_tenon_ai

# 4-engine SmolVLM2-500M VLM Benchmark (Pure-Tenon Metal vs Apple MLX vs PyTorch MPS vs PyTorch CPU)
apps/tenon-ai-bench/.venv/bin/python apps/tenon-ai-bench/bench_vlm.py --runs 5

# 3-engine Kokoro-82M TTS Staged Acceptance & Benchmark (Pure-Tenon Metal vs PyTorch MPS vs PyTorch CPU)
apps/tenon-ai-bench/.venv/bin/python apps/tenon-ai-bench/bench_kokoro_tts.py --runs 5

# 4-engine Whisper ASR Benchmark (Pure-Tenon Metal vs whisper.cpp Metal vs PyTorch MPS vs PyTorch CPU)
apps/tenon-ai-bench/.venv/bin/python apps/tenon-ai-bench/bench_whisper_asr.py --runs 5

# Multi-engine HTTP/1.1 SSE Arena (requires local GGUF + engine binaries / venvs)
apps/tenon-ai-bench/.venv/bin/python apps/tenon-ai-bench/bench_llm_arena.py
```
