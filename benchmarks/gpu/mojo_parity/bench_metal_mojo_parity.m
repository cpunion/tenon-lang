// benchmarks/gpu/mojo_parity/bench_metal_mojo_parity.m
// Reproducible Physical Apple Silicon GPU Mojo-Parity Ceiling Benchmark:
//   1. Taut Tile-IR Autotuned FP16 `simdgroup_float8x8` GEMM (`std/gpu/metal/tile_gemm_f16_generated.h`, 1024^3 & 2048^3) vs Apple MPSMatrixMultiplication
//   2. Taut Tile-IR Generated Fused FP32 `float4` SIMD RMSNorm (`std/gpu/metal/tile_rmsnorm_generated.h`)
//   3. Taut Tile-IR Generated Quantized `Q4_0` GEMV (`std/gpu/metal/tile_q4_0_gemv_generated.h`)
//
// Build & Run (macOS Apple Silicon):
//   clang -O3 -fobjc-arc -Wall -Wextra -framework Metal -framework MetalPerformanceShaders \
//     -framework Foundation benchmarks/gpu/mojo_parity/bench_metal_mojo_parity.m -o /tmp/taut_gpu_mojo_parity \
//     && /tmp/taut_gpu_mojo_parity

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../../../std/gpu/metal/tile_gemm_f16_generated.h"
#include "../../../std/gpu/metal/tile_flash_attn_generated.h"
#include "../../../std/gpu/metal/tile_rmsnorm_generated.h"
#include "../../../std/gpu/metal/tile_q4_0_gemv_generated.h"
#include "../../../std/gpu/metal/tile_gqa_decode_generated.h"
#include "../../../std/gpu/metal/tile_moe_swiglu_generated.h"
#include "../../../std/gpu/metal/tile_flash_attn_bwd_generated.h"

static int cmp_double(const void* a, const void* b) {
    double da = *(const double*)a, db = *(const double*)b;
    return (da < db) ? -1 : (da > db ? 1 : 0);
}

static double median_of(double* arr, int n) {
    qsort(arr, (size_t)n, sizeof(double), cmp_double);
    return arr[n / 2];
}

typedef struct { uint32_t M, N, K; } GemmArgs;
typedef struct { uint32_t num_heads, seq_len, head_dim; float scale; uint32_t causal; } FlashAttnArgs;
typedef struct { uint32_t dim, n_groups; float eps; uint32_t shared_w; } TautTileNormArgs;
typedef struct { uint32_t out_dim, in_dim, add_res; } TautTileQ4GemvArgs;
typedef struct { uint32_t num_q_heads, num_kv_heads, kv_len, head_dim, num_splits; float scale; } GqaDecodeArgs;
typedef struct { uint32_t hidden_dim, inter_dim, top_k, num_experts; } MoeSwigluArgs;
typedef struct { uint32_t num_heads, seq_len, head_dim; float scale; uint32_t causal; } FlashAttnBwdArgs;

static void bench_gemm(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLComputePipelineState> pso, uint32_t N) {
    size_t elems = (size_t)N * (size_t)N;
    size_t bytes = elems * sizeof(_Float16);
    id<MTLBuffer> bufA = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufB = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufC_taut = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufC_mps = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];

    _Float16* pA = (_Float16*)bufA.contents;
    _Float16* pB = (_Float16*)bufB.contents;
    for (size_t i = 0; i < elems; ++i) {
        pA[i] = (_Float16)((((int)(i % 31) - 15) * 0.03f));
        pB[i] = (_Float16)((((int)((i * 7) % 29) - 14) * 0.03f));
    }

    MPSMatrixDescriptor* desc = [MPSMatrixDescriptor matrixDescriptorWithRows:N columns:N rowBytes:N * sizeof(_Float16) dataType:MPSDataTypeFloat16];
    MPSMatrix* mA = [[MPSMatrix alloc] initWithBuffer:bufA descriptor:desc];
    MPSMatrix* mB = [[MPSMatrix alloc] initWithBuffer:bufB descriptor:desc];
    MPSMatrix* mC = [[MPSMatrix alloc] initWithBuffer:bufC_mps descriptor:desc];
    MPSMatrixMultiplication* mps = [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:NO resultRows:N resultColumns:N interiorColumns:N alpha:1.0 beta:0.0];

    GemmArgs args = { N, N, N };
    uint32_t gx = (N + kTautTileGemmF16BN - 1u) / kTautTileGemmF16BN;
    uint32_t gy = (N + kTautTileGemmF16BM - 1u) / kTautTileGemmF16BM;
    MTLSize grid = MTLSizeMake(gx, gy, 1);
    MTLSize tg = MTLSizeMake(kTautTileGemmF16ThreadsPerTg, 1, 1);
    (void)kTautTileGemmF16BK;
    (void)kTautTileGemmF16SmemBytes;

    // Steady-state GPU DVFS pre-heat (single CB with back-to-back dispatches so both Taut & MPS
    // execute at identical peak GPU boost clocks with zero mid-run P-state transition bias).
    {
        int preheat = (N <= 1024u) ? 48 : 12;
        id<MTLCommandBuffer> pcb = [q commandBuffer];
        for (int p = 0; p < preheat; ++p) {
            [mps encodeToCommandBuffer:pcb leftMatrix:mA rightMatrix:mB resultMatrix:mC];
            id<MTLComputeCommandEncoder> enc = [pcb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:bufA offset:0 atIndex:0];
            [enc setBuffer:bufB offset:0 atIndex:1];
            [enc setBuffer:bufC_taut offset:0 atIndex:2];
            [enc setBytes:&args length:sizeof(args) atIndex:3];
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
            [enc endEncoding];
        }
        [pcb commit];
        [pcb waitUntilCompleted];
    }

    const int warmup = 6;
    const int reps = 15;
    double taut_ms[reps], mps_ms[reps];

    for (int r = -warmup; r < reps; ++r) {
        for (int order = 0; order < 2; ++order) {
            int run_taut = ((r & 1) == 0) ? (order == 0) : (order == 1);
            id<MTLCommandBuffer> cb = [q commandBuffer];
            if (run_taut) {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso];
                [enc setBuffer:bufA offset:0 atIndex:0];
                [enc setBuffer:bufB offset:0 atIndex:1];
                [enc setBuffer:bufC_taut offset:0 atIndex:2];
                [enc setBytes:&args length:sizeof(args) atIndex:3];
                [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
                [enc endEncoding];
            } else {
                [mps encodeToCommandBuffer:cb leftMatrix:mA rightMatrix:mB resultMatrix:mC];
            }
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted || cb.error != nil) {
                fprintf(stderr, "Metal GEMM failed: %s\n", cb.error ? cb.error.localizedDescription.UTF8String : "unknown");
                exit(1);
            }
            double dt_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
            if (r >= 0) {
                if (run_taut) taut_ms[r] = dt_ms;
                else mps_ms[r] = dt_ms;
            }
        }
    }

    // Verify numerical parity across sampled outputs against Apple MPS
    const _Float16* cT = (const _Float16*)bufC_taut.contents;
    const _Float16* cM = (const _Float16*)bufC_mps.contents;
    double max_err = 0.0;
    for (size_t i = 0; i < elems; i += 97) {
        double a = (double)cT[i], b = (double)cM[i];
        if (!isfinite(a)) { fprintf(stderr, "Non-finite GEMM output at %zu\n", i); exit(1); }
        double e = fabs(a - b);
        if (e > max_err) max_err = e;
    }
    if (max_err > 0.25) {
        fprintf(stderr, "GEMM parity failed for N=%u: max_err=%f\n", N, max_err);
        exit(1);
    }

    double med_taut = median_of(taut_ms, reps);
    double med_mps = median_of(mps_ms, reps);
    double flops = 2.0 * (double)N * (double)N * (double)N;
    double tflops_taut = flops / (med_taut * 1e-3) / 1e12;
    double tflops_mps = flops / (med_mps * 1e-3) / 1e12;
    double pct_mps = (tflops_taut / tflops_mps) * 100.0;
    printf("GEMM_F16|%u|%.4f|%.2f|%.4f|%.2f|%.1f|%.5f\n",
           N, med_taut, tflops_taut, med_mps, tflops_mps, pct_mps, max_err);
}

static void bench_rmsnorm(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLComputePipelineState> pso) {
    const uint32_t rows = 4096, dim = 4096;
    size_t elems = (size_t)rows * (size_t)dim;
    id<MTLBuffer> bx = [dev newBufferWithLength:elems * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bw = [dev newBufferWithLength:dim * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bo = [dev newBufferWithLength:elems * 4 options:MTLResourceStorageModeShared];
    float* px = (float*)bx.contents;
    float* pw = (float*)bw.contents;
    for (size_t i = 0; i < elems; ++i) px[i] = ((float)((int)(i % 97) - 48)) * 0.05f;
    for (uint32_t i = 0; i < dim; ++i) pw[i] = 0.75f + (float)(i % 13) * 0.02f;

    TautTileNormArgs args = { dim, rows, 1e-5f, 1u };
    const int warmup = 3, reps = 11;
    double ms[reps];
    for (int r = -warmup; r < reps; ++r) {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:bx offset:0 atIndex:0];
        [enc setBuffer:bw offset:0 atIndex:1];
        [enc setBuffer:bo offset:0 atIndex:2];
        [enc setBytes:&args length:sizeof(args) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted || cb.error != nil) exit(1);
        if (r >= 0) ms[r] = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    }
    const float* po = (const float*)bo.contents;
    double sq = 0.0;
    for (uint32_t c = 0; c < dim; ++c) sq += (double)px[c] * (double)px[c];
    double inv = 1.0 / sqrt(sq / (double)dim + 1e-5);
    double max_err = 0.0;
    for (uint32_t c = 0; c < dim; ++c) {
        double ref = ((double)px[c] * inv) * (double)pw[c];
        double e = fabs((double)po[c] - ref);
        if (e > max_err) max_err = e;
    }
    if (max_err > 1e-4) { fprintf(stderr, "RMSNorm parity failed: %g\n", max_err); exit(1); }
    double med = median_of(ms, reps);
    // Read X + write Out = 2 * elems * 4 bytes (shared W fits in L1/SLC)
    double bytes = (double)elems * 4.0 * 2.0 + (double)dim * 4.0;
    double gbps = bytes / (med * 1e-3) / 1e9;
    printf("RMSNORM_F32|%ux%u|%.4f|%.1f|%.6f\n", rows, dim, med, gbps, max_err);
}

static void bench_q4_gemv(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLComputePipelineState> pso) {
    const uint32_t out_dim = 8192, in_dim = 4096;
    size_t row_bytes = (size_t)(in_dim / 32) * 18;
    size_t w_bytes = (size_t)out_dim * row_bytes;
    id<MTLBuffer> bw = [dev newBufferWithLength:w_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> bx = [dev newBufferWithLength:in_dim * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> by = [dev newBufferWithLength:out_dim * 4 options:MTLResourceStorageModeShared];
    uint8_t* pw = (uint8_t*)bw.contents;
    float* px = (float*)bx.contents;
    for (size_t i = 0; i < w_bytes; i += 18) {
        _Float16 d = (_Float16)0.025f;
        memcpy(pw + i, &d, 2);
        for (int b = 2; b < 18; ++b) pw[i + b] = (uint8_t)((i + b) & 0xFF);
    }
    for (uint32_t i = 0; i < in_dim; ++i) px[i] = 0.1f * (float)((int)(i % 19) - 9);

    TautTileQ4GemvArgs args = { out_dim, in_dim, 0u };
    uint32_t tgs = (out_dim + kTautTileQ4GemvRowsPerTg - 1) / kTautTileQ4GemvRowsPerTg;
    const int warmup = 3, reps = 15;
    double ms[reps];
    for (int r = -warmup; r < reps; ++r) {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:bw offset:0 atIndex:0];
        [enc setBuffer:bx offset:0 atIndex:1];
        [enc setBuffer:by offset:0 atIndex:2];
        [enc setBytes:&args length:sizeof(args) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(kTautTileQ4GemvThreadsPerTg, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted || cb.error != nil) exit(1);
        if (r >= 0) ms[r] = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    }
    const float* py = (const float*)by.contents;
    for (uint32_t i = 0; i < out_dim; ++i) {
        if (!isfinite(py[i])) { fprintf(stderr, "Non-finite Q4 GEMV output\n"); exit(1); }
    }
    double med = median_of(ms, reps);
    double bytes = (double)w_bytes + (double)in_dim * 4.0 + (double)out_dim * 4.0;
    double gbps = bytes / (med * 1e-3) / 1e9;
    printf("Q4_0_GEMV|%ux%u|%.4f|%.1f\n", out_dim, in_dim, med, gbps);
}

static void bench_flash_attn(
    id<MTLDevice> dev,
    id<MTLCommandQueue> q,
    id<MTLComputePipelineState> pso,
    uint32_t H,
    uint32_t N,
    uint32_t D,
    uint32_t br,
    uint32_t tptg
) {
    size_t elems = (size_t)H * (size_t)N * (size_t)D;
    id<MTLBuffer> bQ = [dev newBufferWithLength:elems * sizeof(_Float16) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bK = [dev newBufferWithLength:elems * sizeof(_Float16) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bV = [dev newBufferWithLength:elems * sizeof(_Float16) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bO = [dev newBufferWithLength:elems * sizeof(_Float16) options:MTLResourceStorageModeShared];
    _Float16* pQ = (_Float16*)bQ.contents;
    _Float16* pK = (_Float16*)bK.contents;
    _Float16* pV = (_Float16*)bV.contents;
    for (size_t i = 0; i < elems; ++i) {
        pQ[i] = (_Float16)(((int)(i % 23) - 11) * 0.04f);
        pK[i] = (_Float16)(((int)((i * 5) % 29) - 14) * 0.04f);
        pV[i] = (_Float16)(((int)((i * 7) % 19) - 9) * 0.05f);
    }
    FlashAttnArgs args = { H, N, D, 1.0f / sqrtf((float)D), 1u };
    MTLSize grid = MTLSizeMake((N + br - 1u) / br, H, 1);
    MTLSize tg = MTLSizeMake(tptg, 1, 1);

    // Steady-state GPU DVFS pre-heat
    {
        int preheat = (N <= 1024u) ? 24 : 8;
        id<MTLCommandBuffer> pcb = [q commandBuffer];
        for (int p = 0; p < preheat; ++p) {
            id<MTLComputeCommandEncoder> e = [pcb computeCommandEncoder];
            [e setComputePipelineState:pso];
            [e setBuffer:bQ offset:0 atIndex:0];
            [e setBuffer:bK offset:0 atIndex:1];
            [e setBuffer:bV offset:0 atIndex:2];
            [e setBuffer:bO offset:0 atIndex:3];
            [e setBytes:&args length:sizeof(args) atIndex:4];
            [e dispatchThreadgroups:grid threadsPerThreadgroup:tg];
            [e endEncoding];
        }
        [pcb commit];
        [pcb waitUntilCompleted];
    }

    const int warmup = 5, reps = 13;
    double ms[reps];
    for (int r = -warmup; r < reps; ++r) {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:pso];
        [e setBuffer:bQ offset:0 atIndex:0];
        [e setBuffer:bK offset:0 atIndex:1];
        [e setBuffer:bV offset:0 atIndex:2];
        [e setBuffer:bO offset:0 atIndex:3];
        [e setBytes:&args length:sizeof(args) atIndex:4];
        [e dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted || cb.error != nil) {
            fprintf(stderr, "Metal FlashAttn failed\n");
            exit(1);
        }
        if (r >= 0) ms[r] = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    }

    // Verify numerical parity against exact FP64 CPU causal attention reference
    const _Float16* pO = (const _Float16*)bO.contents;
    double scale = 1.0 / sqrt((double)D);
    double max_err = 0.0;
    uint32_t check_heads[2] = { 0, H - 1 };
    uint32_t check_qs[5] = { 0, 17, 33, N / 2, N - 1 };
    double* scores = (double*)malloc((size_t)N * sizeof(double));
    for (int hi = 0; hi < 2; ++hi) {
        uint32_t h = check_heads[hi];
        const _Float16* Qh = pQ + (size_t)h * N * D;
        const _Float16* Kh = pK + (size_t)h * N * D;
        const _Float16* Vh = pV + (size_t)h * N * D;
        const _Float16* Oh = pO + (size_t)h * N * D;
        for (int qi = 0; qi < 5; ++qi) {
            uint32_t qidx = check_qs[qi];
            uint32_t lim = qidx + 1u;
            double mx = -1e30;
            for (uint32_t k = 0; k < lim; ++k) {
                double dot = 0.0;
                for (uint32_t d = 0; d < D; ++d) dot += (double)Qh[(size_t)qidx * D + d] * (double)Kh[(size_t)k * D + d];
                scores[k] = dot * scale;
                if (scores[k] > mx) mx = scores[k];
            }
            double denom = 0.0;
            for (uint32_t k = 0; k < lim; ++k) { scores[k] = exp(scores[k] - mx); denom += scores[k]; }
            for (uint32_t d = 0; d < D; ++d) {
                double ref = 0.0;
                for (uint32_t k = 0; k < lim; ++k) ref += (scores[k] / denom) * (double)Vh[(size_t)k * D + d];
                double got = (double)Oh[(size_t)qidx * D + d];
                if (!isfinite(got)) { fprintf(stderr, "Non-finite FlashAttn output\n"); exit(1); }
                double e = fabs(got - ref);
                if (e > max_err) max_err = e;
            }
        }
    }
    free(scores);
    if (max_err > 0.02) {
        fprintf(stderr, "FlashAttn parity failed for H=%u N=%u D=%u: max_err=%f\n", H, N, D, max_err);
        exit(1);
    }

    double med = median_of(ms, reps);
    // Causal FlashAttention-2 FLOPs = 2 * H * N^2 * D
    double flops = 2.0 * (double)H * (double)N * (double)N * (double)D;
    double tflops = flops / (med * 1e-3) / 1e12;
    printf("FLASH_ATTN_F16|%ux%ux%u|%.4f|%.2f|%.5f\n", H, N, D, med, tflops, max_err);
}

static void bench_gqa_decode(
    id<MTLDevice> dev,
    id<MTLCommandQueue> q,
    id<MTLComputePipelineState> psoSplit,
    id<MTLComputePipelineState> psoReduce,
    uint32_t Hq,
    uint32_t Hkv,
    uint32_t kv_len,
    uint32_t D,
    uint32_t num_splits,
    uint32_t tptg
) {
    size_t q_elems = (size_t)Hq * D;
    size_t kv_elems = (size_t)Hkv * kv_len * D;
    size_t part_slots = (size_t)Hq * num_splits;
    id<MTLBuffer> bQ = [dev newBufferWithLength:q_elems * sizeof(_Float16) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bK = [dev newBufferWithLength:kv_elems * sizeof(_Float16) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bV = [dev newBufferWithLength:kv_elems * sizeof(_Float16) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bPm = [dev newBufferWithLength:part_slots * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bPl = [dev newBufferWithLength:part_slots * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bPa = [dev newBufferWithLength:part_slots * D * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bO = [dev newBufferWithLength:q_elems * sizeof(_Float16) options:MTLResourceStorageModeShared];
    _Float16* pQ = (_Float16*)bQ.contents;
    _Float16* pK = (_Float16*)bK.contents;
    _Float16* pV = (_Float16*)bV.contents;
    for (size_t i = 0; i < q_elems; ++i) pQ[i] = (_Float16)(((int)(i % 23) - 11) * 0.04f);
    for (size_t i = 0; i < kv_elems; ++i) {
        pK[i] = (_Float16)(((int)((i * 5) % 29) - 14) * 0.04f);
        pV[i] = (_Float16)(((int)((i * 7) % 19) - 9) * 0.05f);
    }
    GqaDecodeArgs args = { Hq, Hkv, kv_len, D, num_splits, 1.0f / sqrtf((float)D) };
    MTLSize gridSplit = MTLSizeMake(num_splits, Hkv, 1);
    MTLSize tgSplit = MTLSizeMake(tptg, 1, 1);
    MTLSize gridRed = MTLSizeMake(Hq, 1, 1);
    MTLSize tgRed = MTLSizeMake(32, 1, 1);

    const int warmup = 4, reps = 15;
    double ms[reps];
    for (int r = -warmup; r < reps; ++r) {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        {
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:psoSplit];
            [e setBuffer:bQ offset:0 atIndex:0];
            [e setBuffer:bK offset:0 atIndex:1];
            [e setBuffer:bV offset:0 atIndex:2];
            [e setBuffer:bPm offset:0 atIndex:3];
            [e setBuffer:bPl offset:0 atIndex:4];
            [e setBuffer:bPa offset:0 atIndex:5];
            [e setBytes:&args length:sizeof(args) atIndex:6];
            [e dispatchThreadgroups:gridSplit threadsPerThreadgroup:tgSplit];
            [e endEncoding];
        }
        {
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:psoReduce];
            [e setBuffer:bPm offset:0 atIndex:0];
            [e setBuffer:bPl offset:0 atIndex:1];
            [e setBuffer:bPa offset:0 atIndex:2];
            [e setBuffer:bO offset:0 atIndex:3];
            [e setBytes:&args length:sizeof(args) atIndex:4];
            [e dispatchThreadgroups:gridRed threadsPerThreadgroup:tgRed];
            [e endEncoding];
        }
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted || cb.error != nil) {
            fprintf(stderr, "Metal GQA decode failed\n");
            exit(1);
        }
        if (r >= 0) ms[r] = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    }

    // Exact FP64 CPU reference check across sampled query heads
    const _Float16* pO = (const _Float16*)bO.contents;
    double scale = 1.0 / sqrt((double)D);
    double max_err = 0.0;
    double* scores = (double*)malloc((size_t)kv_len * sizeof(double));
    uint32_t ratio = Hq / Hkv;
    uint32_t check_h[3] = { 0, Hq / 2, Hq - 1 };
    for (int ci = 0; ci < 3; ++ci) {
        uint32_t h = check_h[ci];
        uint32_t kvh = h / ratio;
        const _Float16* Qh = pQ + (size_t)h * D;
        const _Float16* Kh = pK + (size_t)kvh * kv_len * D;
        const _Float16* Vh = pV + (size_t)kvh * kv_len * D;
        const _Float16* Oh = pO + (size_t)h * D;
        double mx = -1e30;
        for (uint32_t t = 0; t < kv_len; ++t) {
            double dot = 0.0;
            for (uint32_t d = 0; d < D; ++d) dot += (double)Qh[d] * (double)Kh[(size_t)t * D + d];
            scores[t] = dot * scale;
            if (scores[t] > mx) mx = scores[t];
        }
        double denom = 0.0;
        for (uint32_t t = 0; t < kv_len; ++t) { scores[t] = exp(scores[t] - mx); denom += scores[t]; }
        for (uint32_t d = 0; d < D; ++d) {
            double ref = 0.0;
            for (uint32_t t = 0; t < kv_len; ++t) ref += (scores[t] / denom) * (double)Vh[(size_t)t * D + d];
            double got = (double)Oh[d];
            if (!isfinite(got)) { fprintf(stderr, "Non-finite GQA decode output\n"); exit(1); }
            double e = fabs(got - ref);
            if (e > max_err) max_err = e;
        }
    }
    free(scores);
    if (max_err > 0.01) {
        fprintf(stderr, "GQA decode parity failed: max_err=%f\n", max_err);
        exit(1);
    }
    double med = median_of(ms, reps);
    // Unique KV cache bytes read (K+V) + Q + Out
    double bytes = ((double)kv_elems * 2.0 + (double)q_elems * 2.0) * (double)sizeof(_Float16);
    double gbps = bytes / (med * 1e-3) / 1e9;
    printf("GQA_DECODE_F16|%uq_%ukv_x%ux%u|%.4f|%.1f|%.5f\n", Hq, Hkv, kv_len, D, med, gbps, max_err);
}

static void bench_moe_swiglu(
    id<MTLDevice> dev,
    id<MTLCommandQueue> q,
    id<MTLComputePipelineState> pso
) {
    const uint32_t hidden = 4096, inter = 2048, top_k = 2, num_experts = 8;
    size_t w_elems = (size_t)num_experts * inter * hidden;
    id<MTLBuffer> bx = [dev newBufferWithLength:(size_t)hidden * sizeof(_Float16) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bwg = [dev newBufferWithLength:w_elems * sizeof(_Float16) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bwu = [dev newBufferWithLength:w_elems * sizeof(_Float16) options:MTLResourceStorageModeShared];
    id<MTLBuffer> beids = [dev newBufferWithLength:top_k * sizeof(uint32_t) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bews = [dev newBufferWithLength:top_k * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bout = [dev newBufferWithLength:(size_t)top_k * inter * sizeof(_Float16) options:MTLResourceStorageModeShared];

    _Float16* px = (_Float16*)bx.contents;
    _Float16* pwg = (_Float16*)bwg.contents;
    _Float16* pwu = (_Float16*)bwu.contents;
    uint32_t* peids = (uint32_t*)beids.contents;
    float* pews = (float*)bews.contents;
    for (uint32_t i = 0; i < hidden; ++i) px[i] = (_Float16)(((int)(i % 19) - 9) * 0.03f);
    peids[0] = 2u; peids[1] = 6u;
    pews[0] = 0.65f; pews[1] = 0.35f;
    // Populate routed experts + spot entries so init stays fast
    for (uint32_t slot = 0; slot < top_k; ++slot) {
        size_t base = (size_t)peids[slot] * inter * hidden;
        for (size_t i = 0; i < (size_t)inter * hidden; ++i) {
            pwg[base + i] = (_Float16)(((int)((i * 3 + slot) % 23) - 11) * 0.01f);
            pwu[base + i] = (_Float16)(((int)((i * 5 + slot) % 29) - 14) * 0.01f);
        }
    }

    MoeSwigluArgs args = { hidden, inter, top_k, num_experts };
    MTLSize grid = MTLSizeMake((inter + kTautTileMoeSwigluRowsPerTg - 1u) / kTautTileMoeSwigluRowsPerTg, top_k, 1);
    MTLSize tg = MTLSizeMake(kTautTileMoeSwigluThreadsPerTg, 1, 1);

    const int warmup = 4, reps = 15;
    double ms[reps];
    for (int r = -warmup; r < reps; ++r) {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:pso];
        [e setBuffer:bx offset:0 atIndex:0];
        [e setBuffer:bwg offset:0 atIndex:1];
        [e setBuffer:bwu offset:0 atIndex:2];
        [e setBuffer:beids offset:0 atIndex:3];
        [e setBuffer:bews offset:0 atIndex:4];
        [e setBuffer:bout offset:0 atIndex:5];
        [e setBytes:&args length:sizeof(args) atIndex:6];
        [e dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted || cb.error != nil) {
            fprintf(stderr, "Metal MoE SwiGLU failed\n");
            exit(1);
        }
        if (r >= 0) ms[r] = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    }

    const _Float16* pout = (const _Float16*)bout.contents;
    double max_err = 0.0;
    uint32_t check_rows[4] = { 0, 17, 513, inter - 1 };
    for (uint32_t slot = 0; slot < top_k; ++slot) {
        size_t ebase = (size_t)peids[slot] * inter * hidden;
        for (int ci = 0; ci < 4; ++ci) {
            uint32_t row = check_rows[ci];
            double g = 0.0, u = 0.0;
            for (uint32_t k = 0; k < hidden; ++k) {
                double xv = (double)px[k];
                g += xv * (double)pwg[ebase + (size_t)row * hidden + k];
                u += xv * (double)pwu[ebase + (size_t)row * hidden + k];
            }
            double ref = (g / (1.0 + exp(-g))) * u * (double)pews[slot];
            double got = (double)pout[(size_t)slot * inter + row];
            if (!isfinite(got)) { fprintf(stderr, "Non-finite MoE SwiGLU output\n"); exit(1); }
            double e = fabs(got - ref);
            if (e > max_err) max_err = e;
        }
    }
    if (max_err > 0.02) {
        fprintf(stderr, "MoE SwiGLU parity failed: max_err=%f\n", max_err);
        exit(1);
    }
    double med = median_of(ms, reps);
    // Active routed weights streamed: top_k * 2 (gate + up) * inter * hidden * 2B + x + out
    double bytes = (double)top_k * 2.0 * (double)inter * (double)hidden * 2.0
                 + ((double)hidden + (double)top_k * (double)inter) * 2.0;
    double gbps = bytes / (med * 1e-3) / 1e9;
    printf("MOE_SWIGLU_F16|E%u_top%u_%ux%u|%.4f|%.1f|%.5f\n", num_experts, top_k, hidden, inter, med, gbps, max_err);
}

static void bench_flash_attn_bwd(
    id<MTLDevice> dev,
    id<MTLCommandQueue> q,
    id<MTLComputePipelineState> psoPrep,
    id<MTLComputePipelineState> psoDq,
    id<MTLComputePipelineState> psoDkv,
    uint32_t H,
    uint32_t N,
    uint32_t D,
    uint32_t rptg,
    uint32_t tptg
) {
    size_t elems = (size_t)H * N * D;
    size_t hn = (size_t)H * N;
    id<MTLBuffer> bQ = [dev newBufferWithLength:elems * sizeof(_Float16) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bK = [dev newBufferWithLength:elems * sizeof(_Float16) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bV = [dev newBufferWithLength:elems * sizeof(_Float16) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bO = [dev newBufferWithLength:elems * sizeof(_Float16) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bdO = [dev newBufferWithLength:elems * sizeof(_Float16) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bL = [dev newBufferWithLength:hn * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bD = [dev newBufferWithLength:hn * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bdQ = [dev newBufferWithLength:elems * sizeof(_Float16) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bdK = [dev newBufferWithLength:elems * sizeof(_Float16) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bdV = [dev newBufferWithLength:elems * sizeof(_Float16) options:MTLResourceStorageModeShared];

    _Float16* pQ = (_Float16*)bQ.contents;
    _Float16* pK = (_Float16*)bK.contents;
    _Float16* pV = (_Float16*)bV.contents;
    _Float16* pO = (_Float16*)bO.contents;
    _Float16* pdO = (_Float16*)bdO.contents;
    float* pL = (float*)bL.contents;
    for (size_t i = 0; i < elems; ++i) {
        pQ[i] = (_Float16)(((int)(i % 17) - 8) * 0.04f);
        pK[i] = (_Float16)(((int)((i * 3) % 19) - 9) * 0.04f);
        pV[i] = (_Float16)(((int)((i * 5) % 13) - 6) * 0.05f);
        pdO[i] = (_Float16)(((int)((i * 7) % 15) - 7) * 0.04f);
    }

    // Compute exact forward O and logsumexp L (and FP64 reference dQ, dK, dV for head 0)
    double scale = 1.0 / sqrt((double)D);
    double* scores = (double*)malloc((size_t)N * sizeof(double));
    double* probs0 = (double*)calloc((size_t)N * N, sizeof(double));
    double* Dref0 = (double*)calloc((size_t)N, sizeof(double));
    for (uint32_t h = 0; h < H; ++h) {
        const _Float16* Qh = pQ + (size_t)h * N * D;
        const _Float16* Kh = pK + (size_t)h * N * D;
        const _Float16* Vh = pV + (size_t)h * N * D;
        _Float16* Oh = pO + (size_t)h * N * D;
        float* Lh = pL + (size_t)h * N;
        for (uint32_t i = 0; i < N; ++i) {
            double mx = -1e30;
            for (uint32_t j = 0; j <= i; ++j) {
                double dot = 0.0;
                for (uint32_t d = 0; d < D; ++d) dot += (double)Qh[(size_t)i * D + d] * (double)Kh[(size_t)j * D + d];
                scores[j] = dot * scale;
                if (scores[j] > mx) mx = scores[j];
            }
            double sum_e = 0.0;
            for (uint32_t j = 0; j <= i; ++j) { scores[j] = exp(scores[j] - mx); sum_e += scores[j]; }
            Lh[i] = (float)(mx + log(sum_e));
            for (uint32_t d = 0; d < D; ++d) {
                double ov = 0.0;
                for (uint32_t j = 0; j <= i; ++j) ov += (scores[j] / sum_e) * (double)Vh[(size_t)j * D + d];
                Oh[(size_t)i * D + d] = (_Float16)ov;
            }
            if (h == 0u) {
                for (uint32_t j = 0; j <= i; ++j) probs0[(size_t)i * N + j] = scores[j] / sum_e;
                double dv = 0.0;
                for (uint32_t d = 0; d < D; ++d) dv += (double)pdO[(size_t)i * D + d] * (double)Oh[(size_t)i * D + d];
                Dref0[i] = dv;
            }
        }
    }

    FlashAttnBwdArgs args = { H, N, D, (float)scale, 1u };
    MTLSize grid = MTLSizeMake((N + rptg - 1u) / rptg, H, 1);
    MTLSize tg = MTLSizeMake(tptg, 1, 1);

    const int warmup = 3, reps = 11;
    double ms[reps];
    for (int r = -warmup; r < reps; ++r) {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        {
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:psoPrep];
            [e setBuffer:bO offset:0 atIndex:0];
            [e setBuffer:bdO offset:0 atIndex:1];
            [e setBuffer:bD offset:0 atIndex:2];
            [e setBytes:&args length:sizeof(args) atIndex:3];
            [e dispatchThreadgroups:grid threadsPerThreadgroup:tg];
            [e endEncoding];
        }
        {
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:psoDq];
            [e setBuffer:bQ offset:0 atIndex:0];
            [e setBuffer:bK offset:0 atIndex:1];
            [e setBuffer:bV offset:0 atIndex:2];
            [e setBuffer:bdO offset:0 atIndex:3];
            [e setBuffer:bL offset:0 atIndex:4];
            [e setBuffer:bD offset:0 atIndex:5];
            [e setBuffer:bdQ offset:0 atIndex:6];
            [e setBytes:&args length:sizeof(args) atIndex:7];
            [e dispatchThreadgroups:grid threadsPerThreadgroup:tg];
            [e endEncoding];
        }
        {
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:psoDkv];
            [e setBuffer:bQ offset:0 atIndex:0];
            [e setBuffer:bK offset:0 atIndex:1];
            [e setBuffer:bV offset:0 atIndex:2];
            [e setBuffer:bdO offset:0 atIndex:3];
            [e setBuffer:bL offset:0 atIndex:4];
            [e setBuffer:bD offset:0 atIndex:5];
            [e setBuffer:bdK offset:0 atIndex:6];
            [e setBuffer:bdV offset:0 atIndex:7];
            [e setBytes:&args length:sizeof(args) atIndex:8];
            [e dispatchThreadgroups:grid threadsPerThreadgroup:tg];
            [e endEncoding];
        }
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted || cb.error != nil) {
            fprintf(stderr, "Metal FlashAttn backward failed\n");
            exit(1);
        }
        if (r >= 0) ms[r] = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    }

    // Verify exact FP64 analytical dQ, dK, dV on sampled rows of head 0
    const _Float16* pdQ = (const _Float16*)bdQ.contents;
    const _Float16* pdK = (const _Float16*)bdK.contents;
    const _Float16* pdV = (const _Float16*)bdV.contents;
    double max_err = 0.0;
    uint32_t check_rows[4] = { 0, 17, N / 2, N - 1 };
    for (int ci = 0; ci < 4; ++ci) {
        uint32_t i = check_rows[ci];
        for (uint32_t d = 0; d < D; ++d) {
            double dq_ref = 0.0;
            for (uint32_t j = 0; j <= i; ++j) {
                double dp = 0.0;
                for (uint32_t k = 0; k < D; ++k) dp += (double)pdO[(size_t)i * D + k] * (double)pV[(size_t)j * D + k];
                double ds = probs0[(size_t)i * N + j] * (dp - Dref0[i]) * scale;
                dq_ref += ds * (double)pK[(size_t)j * D + d];
            }
            double got_q = (double)pdQ[(size_t)i * D + d];
            if (!isfinite(got_q)) { fprintf(stderr, "Non-finite dQ\n"); exit(1); }
            double eq = fabs(got_q - dq_ref);
            if (eq > max_err) max_err = eq;

            double dk_ref = 0.0, dv_ref = 0.0;
            for (uint32_t r_i = i; r_i < N; ++r_i) {
                double p = probs0[(size_t)r_i * N + i];
                double dp = 0.0;
                for (uint32_t k = 0; k < D; ++k) dp += (double)pdO[(size_t)r_i * D + k] * (double)pV[(size_t)i * D + k];
                double ds = p * (dp - Dref0[r_i]) * scale;
                dv_ref += p * (double)pdO[(size_t)r_i * D + d];
                dk_ref += ds * (double)pQ[(size_t)r_i * D + d];
            }
            double got_k = (double)pdK[(size_t)i * D + d];
            double got_v = (double)pdV[(size_t)i * D + d];
            if (!isfinite(got_k) || !isfinite(got_v)) { fprintf(stderr, "Non-finite dK/dV\n"); exit(1); }
            double ek = fabs(got_k - dk_ref);
            double ev = fabs(got_v - dv_ref);
            if (ek > max_err) max_err = ek;
            if (ev > max_err) max_err = ev;
        }
    }
    free(scores);
    free(probs0);
    free(Dref0);
    if (max_err > 0.02) {
        fprintf(stderr, "FlashAttn backward parity failed: max_err=%f\n", max_err);
        exit(1);
    }
    double med = median_of(ms, reps);
    // Causal FlashAttention-2 backward FLOPs = 5 * H * N^2 * D (2.5x forward)
    double flops = 5.0 * (double)H * (double)N * (double)N * (double)D;
    double tflops = flops / (med * 1e-3) / 1e12;
    printf("FLASH_ATTN_BWD_F16|%ux%ux%u|%.4f|%.2f|%.5f\n", H, N, D, med, tflops, max_err);
}

int main(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { fprintf(stderr, "No Metal GPU device available\n"); return 2; }
        printf("DEVICE|%s\n", dev.name.UTF8String);
        id<MTLCommandQueue> q = [dev newCommandQueue];
        NSError* err = nil;

        id<MTLLibrary> libGemm = [dev newLibraryWithSource:kTautTileGemmF16Msl options:nil error:&err];
        if (!libGemm) { fprintf(stderr, "GEMM MSL compile error: %s\n", err.localizedDescription.UTF8String); return 1; }
        id<MTLComputePipelineState> psoGemm = [dev newComputePipelineStateWithFunction:[libGemm newFunctionWithName:@"taut_tile_gemm_f16"] error:&err];

        id<MTLLibrary> libRms = [dev newLibraryWithSource:kTautTileRmsNormMsl options:nil error:&err];
        if (!libRms) { fprintf(stderr, "RMSNorm MSL compile error: %s\n", err.localizedDescription.UTF8String); return 1; }
        id<MTLComputePipelineState> psoRms = [dev newComputePipelineStateWithFunction:[libRms newFunctionWithName:@"taut_tile_rmsnorm"] error:&err];

        id<MTLLibrary> libQ4 = [dev newLibraryWithSource:kTautTileQ4GemvMsl options:nil error:&err];
        if (!libQ4) { fprintf(stderr, "Q4 GEMV MSL compile error: %s\n", err.localizedDescription.UTF8String); return 1; }
        id<MTLComputePipelineState> psoQ4 = [dev newComputePipelineStateWithFunction:[libQ4 newFunctionWithName:@"taut_tile_gemv_q4_0"] error:&err];

        id<MTLLibrary> libFa = [dev newLibraryWithSource:kTautTileFlashAttnMsl options:nil error:&err];
        if (!libFa) { fprintf(stderr, "FlashAttn MSL compile error: %s\n", err.localizedDescription.UTF8String); return 1; }
        id<MTLComputePipelineState> psoFa64 = [dev newComputePipelineStateWithFunction:[libFa newFunctionWithName:@"taut_tile_flash_attn_f16_d64"] error:&err];
        id<MTLComputePipelineState> psoFa128 = [dev newComputePipelineStateWithFunction:[libFa newFunctionWithName:@"taut_tile_flash_attn_f16_d128"] error:&err];
        (void)kTautTileFlashAttnD64Bc;
        (void)kTautTileFlashAttnD64SmemBytes;
        (void)kTautTileFlashAttnD128Bc;
        (void)kTautTileFlashAttnD128SmemBytes;

        id<MTLLibrary> libGqa = [dev newLibraryWithSource:kTautTileGqaDecodeMsl options:nil error:&err];
        if (!libGqa) { fprintf(stderr, "GQA decode MSL compile error: %s\n", err.localizedDescription.UTF8String); return 1; }
        id<MTLComputePipelineState> psoGqaSplit128 = [dev newComputePipelineStateWithFunction:[libGqa newFunctionWithName:@"taut_tile_gqa_decode_split_f16_d128"] error:&err];
        id<MTLComputePipelineState> psoGqaRed128 = [dev newComputePipelineStateWithFunction:[libGqa newFunctionWithName:@"taut_tile_gqa_decode_reduce_f16_d128"] error:&err];
        (void)kTautTileGqaDecodeD64ThreadsPerTg;
        (void)kTautTileGqaDecodeD64NumSplits;
        (void)kTautTileGqaDecodeD64SmemBytes;
        (void)kTautTileGqaDecodeD128SmemBytes;

        id<MTLLibrary> libMoe = [dev newLibraryWithSource:kTautTileMoeSwigluMsl options:nil error:&err];
        if (!libMoe) { fprintf(stderr, "MoE SwiGLU MSL compile error: %s\n", err.localizedDescription.UTF8String); return 1; }
        id<MTLComputePipelineState> psoMoe = [dev newComputePipelineStateWithFunction:[libMoe newFunctionWithName:@"taut_tile_moe_swiglu_f16"] error:&err];

        id<MTLLibrary> libFaBwd = [dev newLibraryWithSource:kTautTileFlashAttnBwdMsl options:nil error:&err];
        if (!libFaBwd) { fprintf(stderr, "FlashAttn Bwd MSL compile error: %s\n", err.localizedDescription.UTF8String); return 1; }
        id<MTLComputePipelineState> psoBwdPrep128 = [dev newComputePipelineStateWithFunction:[libFaBwd newFunctionWithName:@"taut_tile_flash_attn_bwd_prep_f16_d128"] error:&err];
        id<MTLComputePipelineState> psoBwdDq128 = [dev newComputePipelineStateWithFunction:[libFaBwd newFunctionWithName:@"taut_tile_flash_attn_bwd_dq_f16_d128"] error:&err];
        id<MTLComputePipelineState> psoBwdDkv128 = [dev newComputePipelineStateWithFunction:[libFaBwd newFunctionWithName:@"taut_tile_flash_attn_bwd_dkv_f16_d128"] error:&err];
        (void)kTautTileFlashAttnBwdD64RowsPerTg;
        (void)kTautTileFlashAttnBwdD64ThreadsPerTg;
        (void)kTautTileFlashAttnBwdD64SmemBytes;
        (void)kTautTileFlashAttnBwdD128SmemBytes;

        bench_gemm(dev, q, psoGemm, 1024);
        bench_gemm(dev, q, psoGemm, 2048);
        bench_flash_attn(dev, q, psoFa64, 16, 2048, 64, kTautTileFlashAttnD64Br, kTautTileFlashAttnD64ThreadsPerTg);
        bench_flash_attn(dev, q, psoFa128, 16, 2048, 128, kTautTileFlashAttnD128Br, kTautTileFlashAttnD128ThreadsPerTg);
        bench_flash_attn_bwd(dev, q, psoBwdPrep128, psoBwdDq128, psoBwdDkv128, 8, 512, 128, kTautTileFlashAttnBwdD128RowsPerTg, kTautTileFlashAttnBwdD128ThreadsPerTg);
        bench_gqa_decode(dev, q, psoGqaSplit128, psoGqaRed128, 32, 8, 4096, 128, kTautTileGqaDecodeD128NumSplits, kTautTileGqaDecodeD128ThreadsPerTg);
        bench_moe_swiglu(dev, q, psoMoe);
        bench_rmsnorm(dev, q, psoRms);
        bench_q4_gemv(dev, q, psoQ4);
    }
    return 0;
}
