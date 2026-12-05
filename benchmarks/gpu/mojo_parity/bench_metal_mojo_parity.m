// benchmarks/gpu/mojo_parity/bench_metal_mojo_parity.m
// Reproducible Physical Apple Silicon GPU Mojo-Parity Ceiling Benchmark:
//   1. FP16 Tiled Double-Buffered `simdgroup_half8x8` GEMM (1024^3 & 2048^3) vs Apple MPSMatrixMultiplication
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

#include "../../../std/gpu/metal/tile_rmsnorm_generated.h"
#include "../../../std/gpu/metal/tile_q4_0_gemv_generated.h"

static NSString* const kTautTileGemmF16Msl = @(
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct GemmArgs { uint M; uint N; uint K; };\n"
    "// 64x64x32 Double-Buffered + 128-bit uint4 Coalesced + L2-Swizzled simdgroup_float8x8 GEMM\n"
    "kernel void taut_tile_gemm_f16(\n"
    "    device const half* A [[buffer(0)]],\n"
    "    device const half* B [[buffer(1)]],\n"
    "    device half* C [[buffer(2)]],\n"
    "    constant GemmArgs& p [[buffer(3)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    uint2 num_tg [[threadgroups_per_grid]],\n"
    "    uint lid [[thread_index_in_threadgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]]\n"
    ") {\n"
    "    constexpr uint BM = 64, BN = 64, BK = 32;\n"
    "    constexpr uint AS = 40, BS = 72; // 16-byte aligned + bank-conflict-free padding\n"
    "    threadgroup half sA[2][BM * AS];\n"
    "    threadgroup half sB[2][BK * BS];\n"
    "    // 2D L2/SLC tile swizzling (GROUP_M = 8)\n"
    "    uint linear_id = tgid.y * num_tg.x + tgid.x;\n"
    "    constexpr uint GROUP_M = 8;\n"
    "    uint group_size = GROUP_M * num_tg.x;\n"
    "    uint group_id = linear_id / group_size;\n"
    "    uint first_m = group_id * GROUP_M;\n"
    "    uint rem_m = min(num_tg.y - first_m, GROUP_M);\n"
    "    uint in_group = linear_id % group_size;\n"
    "    uint tile_m = first_m + (in_group % rem_m);\n"
    "    uint tile_n = in_group / rem_m;\n"
    "    uint row_base = tile_m * BM;\n"
    "    uint col_base = tile_n * BN;\n"
    "    uint sg_r = (sg >> 1) * 32u;\n"
    "    uint sg_c = (sg & 1u) * 32u;\n"
    "    simdgroup_float8x8 acc[4][4];\n"
    "    #pragma unroll\n"
    "    for (uint i = 0; i < 4; ++i)\n"
    "        #pragma unroll\n"
    "        for (uint j = 0; j < 4; ++j)\n"
    "            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    // 128 threads x 2 uint4 (8 halfs each) = 64*32 = 2048 halfs for A and B\n"
    "    uint a_r0 = (lid >> 2); uint a_c0 = (lid & 3u) << 3;\n"
    "    uint a_r1 = a_r0 + 32u;\n"
    "    uint b_r0 = (lid >> 3); uint b_c0 = (lid & 7u) << 3;\n"
    "    uint b_r1 = b_r0 + 16u;\n"
    "    // Prefetch stage 0\n"
    "    *(threadgroup uint4*)(&sA[0][a_r0 * AS + a_c0]) = *(device const uint4*)(&A[(row_base + a_r0) * p.K + a_c0]);\n"
    "    *(threadgroup uint4*)(&sA[0][a_r1 * AS + a_c0]) = *(device const uint4*)(&A[(row_base + a_r1) * p.K + a_c0]);\n"
    "    *(threadgroup uint4*)(&sB[0][b_r0 * BS + b_c0]) = *(device const uint4*)(&B[b_r0 * p.N + col_base + b_c0]);\n"
    "    *(threadgroup uint4*)(&sB[0][b_r1 * BS + b_c0]) = *(device const uint4*)(&B[b_r1 * p.N + col_base + b_c0]);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint stage = 0;\n"
    "    for (uint k0 = 0; k0 < p.K; k0 += BK) {\n"
    "        uint next_stage = stage ^ 1u;\n"
    "        uint next_k = k0 + BK;\n"
    "        if (next_k < p.K) {\n"
    "            *(threadgroup uint4*)(&sA[next_stage][a_r0 * AS + a_c0]) = *(device const uint4*)(&A[(row_base + a_r0) * p.K + next_k + a_c0]);\n"
    "            *(threadgroup uint4*)(&sA[next_stage][a_r1 * AS + a_c0]) = *(device const uint4*)(&A[(row_base + a_r1) * p.K + next_k + a_c0]);\n"
    "            *(threadgroup uint4*)(&sB[next_stage][b_r0 * BS + b_c0]) = *(device const uint4*)(&B[(next_k + b_r0) * p.N + col_base + b_c0]);\n"
    "            *(threadgroup uint4*)(&sB[next_stage][b_r1 * BS + b_c0]) = *(device const uint4*)(&B[(next_k + b_r1) * p.N + col_base + b_c0]);\n"
    "        }\n"
    "        #pragma unroll\n"
    "        for (uint kk = 0; kk < BK; kk += 8) {\n"
    "            simdgroup_half8x8 fa[4];\n"
    "            simdgroup_half8x8 fb[4];\n"
    "            #pragma unroll\n"
    "            for (uint i = 0; i < 4; ++i)\n"
    "                simdgroup_load(fa[i], &sA[stage][(sg_r + i * 8) * AS + kk], AS);\n"
    "            #pragma unroll\n"
    "            for (uint j = 0; j < 4; ++j)\n"
    "                simdgroup_load(fb[j], &sB[stage][kk * BS + sg_c + j * 8], BS);\n"
    "            #pragma unroll\n"
    "            for (uint i = 0; i < 4; ++i)\n"
    "                #pragma unroll\n"
    "                for (uint j = 0; j < 4; ++j)\n"
    "                    simdgroup_multiply_accumulate(acc[i][j], fa[i], fb[j], acc[i][j]);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        stage = next_stage;\n"
    "    }\n"
    "    threadgroup float scratch[4][64];\n"
    "    uint lane = lid & 31u;\n"
    "    #pragma unroll\n"
    "    for (uint i = 0; i < 4; ++i) {\n"
    "        #pragma unroll\n"
    "        for (uint j = 0; j < 4; ++j) {\n"
    "            simdgroup_store(acc[i][j], &scratch[sg][0], 8);\n"
    "            uint er0 = (lane * 2u) >> 3; uint ec0 = (lane * 2u) & 7u;\n"
    "            *(device half2*)(&C[(row_base + sg_r + i * 8 + er0) * p.N + col_base + sg_c + j * 8 + ec0]) = half2(scratch[sg][lane * 2u], scratch[sg][lane * 2u + 1u]);\n"
    "        }\n"
    "    }\n"
    "}\n"
);

static int cmp_double(const void* a, const void* b) {
    double da = *(const double*)a, db = *(const double*)b;
    return (da < db) ? -1 : (da > db ? 1 : 0);
}

static double median_of(double* arr, int n) {
    qsort(arr, (size_t)n, sizeof(double), cmp_double);
    return arr[n / 2];
}

typedef struct { uint32_t M, N, K; } GemmArgs;
typedef struct { uint32_t dim, n_groups; float eps; uint32_t shared_w; } TautTileNormArgs;
typedef struct { uint32_t out_dim, in_dim, add_res; } TautTileQ4GemvArgs;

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
    MTLSize grid = MTLSizeMake(N / 64, N / 64, 1);
    MTLSize tg = MTLSizeMake(128, 1, 1);

    const int warmup = 3;
    const int reps = 11;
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

        bench_gemm(dev, q, psoGemm, 1024);
        bench_gemm(dev, q, psoGemm, 2048);
        bench_rmsnorm(dev, q, psoRms);
        bench_q4_gemv(dev, q, psoQ4);
    }
    return 0;
}
