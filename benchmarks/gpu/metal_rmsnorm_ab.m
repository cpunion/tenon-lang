// benchmarks/gpu/metal_rmsnorm_ab.m
// Single-Operator GPU A/B Experiment on Apple Silicon Metal:
//   Handwritten Metal Shim RMSNorm (`moe_rmsnorm` from `std/gpu/metal/moe_stream_shim.m`)
//   vs
//   Tile-IR Compiler-Generated Metal RMSNorm (`tenon_tile_rmsnorm` from `std/gpu/metal/tile_rmsnorm_generated.h`, zero hand edits)
//
// Build & Run (macOS Apple Silicon):
//   clang -O3 -fobjc-arc -framework Metal -framework Foundation benchmarks/gpu/metal_rmsnorm_ab.m -o /tmp/metal_rmsnorm_ab && /tmp/metal_rmsnorm_ab

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../../std/gpu/metal/tile_rmsnorm_generated.h"

// Verbatim handwritten `moe_rmsnorm` from `std/gpu/metal/moe_stream_shim.m` lines 1278-1306
static NSString* const kHandwrittenRmsNormMsl = @(
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct MoeNormArgs { uint dim; uint n_groups; float eps; uint shared_w; };\n"
    "kernel void moe_rmsnorm(\n"
    "    const device float* x [[buffer(0)]],\n"
    "    const device float* w [[buffer(1)]],\n"
    "    device float* out [[buffer(2)]],\n"
    "    constant MoeNormArgs& p [[buffer(3)]],\n"
    "    uint g [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_index_in_threadgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint lane [[thread_index_in_simdgroup]]\n"
    ") {\n"
    "    if (g >= p.n_groups) return;\n"
    "    threadgroup float s_sq[8];\n"
    "    uint base = g * p.dim;\n"
    "    float lsq = 0.0f;\n"
    "    for (uint i = lid; i < p.dim; i += 256u) {\n"
    "        float v = x[base + i];\n"
    "        lsq = fma(v, v, lsq);\n"
    "    }\n"
    "    lsq = simd_sum(lsq);\n"
    "    if (lane == 0u) s_sq[sg] = lsq;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    float tot = 0.0f;\n"
    "    for (uint s = 0; s < 8u; s++) tot += s_sq[s];\n"
    "    float inv = rsqrt(tot / float(p.dim) + p.eps);\n"
    "    uint wbase = p.shared_w ? 0u : base;\n"
    "    for (uint i = lid; i < p.dim; i += 256u) {\n"
    "        out[base + i] = x[base + i] * inv * w[wbase + i];\n"
    "    }\n"
    "}\n"
);

typedef struct {
    uint32_t dim;
    uint32_t n_groups;
    float eps;
    uint32_t shared_w;
} NormArgs;

static int cmp_double(const void* a, const void* b) {
    double da = *(const double*)a;
    double db = *(const double*)b;
    return (da < db) ? -1 : (da > db ? 1 : 0);
}

static double bench_pso_median_us(
    id<MTLCommandQueue> q,
    id<MTLComputePipelineState> pso,
    id<MTLBuffer> bx,
    id<MTLBuffer> bw,
    id<MTLBuffer> bout,
    NormArgs args,
    int warmup_batches,
    int timed_batches,
    int dispatches_per_batch
) {
    MTLSize grid = MTLSizeMake(args.n_groups, 1, 1);
    MTLSize tg = MTLSizeMake(256, 1, 1);
    for (int w = 0; w < warmup_batches; w++) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:bx offset:0 atIndex:0];
            [enc setBuffer:bw offset:0 atIndex:1];
            [enc setBuffer:bout offset:0 atIndex:2];
            [enc setBytes:&args length:sizeof(args) atIndex:3];
            for (int d = 0; d < dispatches_per_batch; d++) {
                [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
    }
    double* samples = (double*)malloc((size_t)timed_batches * sizeof(double));
    for (int t = 0; t < timed_batches; t++) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:bx offset:0 atIndex:0];
            [enc setBuffer:bw offset:0 atIndex:1];
            [enc setBuffer:bout offset:0 atIndex:2];
            [enc setBytes:&args length:sizeof(args) atIndex:3];
            for (int d = 0; d < dispatches_per_batch; d++) {
                [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            double gpu_s = cb.GPUEndTime - cb.GPUStartTime;
            samples[t] = (gpu_s * 1e6) / (double)dispatches_per_batch;
        }
    }
    qsort(samples, (size_t)timed_batches, sizeof(double), cmp_double);
    double med = samples[timed_batches / 2];
    free(samples);
    return med;
}

int main(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            fprintf(stderr, "ERROR: no Metal GPU device available\n");
            return 1;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        NSError* err = nil;
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        opts.fastMathEnabled = YES;
#pragma clang diagnostic pop

        id<MTLLibrary> lib_hw = [dev newLibraryWithSource:kHandwrittenRmsNormMsl options:opts error:&err];
        if (!lib_hw) {
            fprintf(stderr, "ERROR compiling handwritten MSL: %s\n", [[err localizedDescription] UTF8String]);
            return 1;
        }
        id<MTLLibrary> lib_tile = [dev newLibraryWithSource:kTenonTileRmsNormMsl options:opts error:&err];
        if (!lib_tile) {
            fprintf(stderr, "ERROR compiling Tile-IR MSL: %s\n", [[err localizedDescription] UTF8String]);
            return 1;
        }
        id<MTLComputePipelineState> pso_hw = [dev newComputePipelineStateWithFunction:[lib_hw newFunctionWithName:@"moe_rmsnorm"] error:&err];
        id<MTLComputePipelineState> pso_tile = [dev newComputePipelineStateWithFunction:[lib_tile newFunctionWithName:@"tenon_tile_rmsnorm"] error:&err];
        if (!pso_hw || !pso_tile) {
            fprintf(stderr, "ERROR creating PSOs\n");
            return 1;
        }

        // Pre-warm Apple GPU DVFS clocks before the first measured shape so `1x1024` isn't cold-clocked.
        {
            id<MTLBuffer> wx = [dev newBufferWithLength:(size_t)512 * 4096 * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> ww = [dev newBufferWithLength:(size_t)4096 * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> wo = [dev newBufferWithLength:(size_t)512 * 4096 * sizeof(float) options:MTLResourceStorageModeShared];
            NormArgs wargs = { 4096u, 512u, 1e-5f, 1u };
            (void)bench_pso_median_us(q, pso_hw, wx, ww, wo, wargs, 8, 5, 16);
            (void)bench_pso_median_us(q, pso_tile, wx, ww, wo, wargs, 8, 5, 16);
        }

        printf("Device: %s\n", [[dev name] UTF8String]);
        printf("%-12s | %-10s | %-10s | %-8s | %-10s | %-10s | %-11s | %-11s | %-11s\n",
               "Shape", "HW_us", "TileIR_us", "Speedup", "HW_GB/s", "Tile_GB/s", "Tile_AbsErr", "Tile_RelErr", "HW_vs_Tile");
        printf("-------------+------------+------------+----------+------------+------------+-------------+-------------+------------\n");

        const uint32_t shapes[][2] = {
            {1, 1024}, {1, 2048}, {1, 4096}, {1, 8192},
            {32, 1024}, {32, 2048}, {32, 4096}, {32, 8192},
            {512, 1024}, {512, 2048}, {512, 4096}, {512, 8192},
            {32, 1027} // non-multiple-of-4 scalar tail correctness check
        };
        const size_t n_shapes = sizeof(shapes) / sizeof(shapes[0]);
        const float eps = 1e-5f;
        int any_fail = 0;

        for (size_t s = 0; s < n_shapes; s++) {
            uint32_t rows = shapes[s][0];
            uint32_t dim = shapes[s][1];
            size_t total = (size_t)rows * (size_t)dim;

            id<MTLBuffer> bx = [dev newBufferWithLength:total * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bw = [dev newBufferWithLength:(size_t)dim * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bout_hw = [dev newBufferWithLength:total * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bout_tile = [dev newBufferWithLength:total * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> binplace = [dev newBufferWithLength:total * sizeof(float) options:MTLResourceStorageModeShared];

            float* hx = (float*)bx.contents;
            float* hw = (float*)bw.contents;
            float* h_inpl = (float*)binplace.contents;
            uint32_t rng = 0x12345678u ^ (rows * 977u + dim);
            for (size_t i = 0; i < total; i++) {
                rng = rng * 1664525u + 1013904223u;
                float v = ((float)((int32_t)(rng >> 8)) / 8388608.0f) * 2.5f;
                hx[i] = v;
                h_inpl[i] = v;
            }
            for (uint32_t c = 0; c < dim; c++) {
                rng = rng * 1664525u + 1013904223u;
                hw[c] = 0.5f + ((float)(rng & 0xFFFFu) / 65535.0f);
            }

            // CPU FP64 reference
            double* ref = (double*)malloc(total * sizeof(double));
            for (uint32_t r = 0; r < rows; r++) {
                double sum_sq = 0.0;
                for (uint32_t c = 0; c < dim; c++) {
                    double v = (double)hx[(size_t)r * dim + c];
                    sum_sq += v * v;
                }
                double inv = 1.0 / sqrt(sum_sq / (double)dim + (double)eps);
                for (uint32_t c = 0; c < dim; c++) {
                    ref[(size_t)r * dim + c] = (double)hx[(size_t)r * dim + c] * inv * (double)hw[c];
                }
            }

            NormArgs args = { dim, rows, eps, 1u };
            // 1. Run single correctness dispatch for HW, Tile-IR out-of-place, and Tile-IR in-place (`out == x`)
            {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                MTLSize grid = MTLSizeMake(rows, 1, 1);
                MTLSize tg = MTLSizeMake(256, 1, 1);

                [enc setComputePipelineState:pso_hw];
                [enc setBuffer:bx offset:0 atIndex:0];
                [enc setBuffer:bw offset:0 atIndex:1];
                [enc setBuffer:bout_hw offset:0 atIndex:2];
                [enc setBytes:&args length:sizeof(args) atIndex:3];
                [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];

                [enc setComputePipelineState:pso_tile];
                [enc setBuffer:bx offset:0 atIndex:0];
                [enc setBuffer:bw offset:0 atIndex:1];
                [enc setBuffer:bout_tile offset:0 atIndex:2];
                [enc setBytes:&args length:sizeof(args) atIndex:3];
                [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];

                // In-place aliasing check (`out == x`)
                [enc setComputePipelineState:pso_tile];
                [enc setBuffer:binplace offset:0 atIndex:0];
                [enc setBuffer:bw offset:0 atIndex:1];
                [enc setBuffer:binplace offset:0 atIndex:2];
                [enc setBytes:&args length:sizeof(args) atIndex:3];
                [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];

                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }

            const float* ohw = (const float*)bout_hw.contents;
            const float* otile = (const float*)bout_tile.contents;
            const float* oinpl = (const float*)binplace.contents;
            double max_abs_tile = 0.0, max_rel_tile = 0.0, max_diff_hw_tile = 0.0, max_diff_inpl = 0.0;
            for (size_t i = 0; i < total; i++) {
                double rval = ref[i];
                double ae = fabs((double)otile[i] - rval);
                double re = ae / fmax(fabs(rval), 1e-6);
                if (ae > max_abs_tile) max_abs_tile = ae;
                if (re > max_rel_tile) max_rel_tile = re;
                double d_ht = fabs((double)otile[i] - (double)ohw[i]);
                if (d_ht > max_diff_hw_tile) max_diff_hw_tile = d_ht;
                double d_ip = fabs((double)otile[i] - (double)oinpl[i]);
                if (d_ip > max_diff_inpl) max_diff_inpl = d_ip;
            }
            if (max_abs_tile > 1e-4 || max_diff_inpl > 0.0) {
                fprintf(stderr, "ERROR accuracy/inplace failure on %ux%u: abs=%.3e inpl=%.3e\n",
                        rows, dim, max_abs_tile, max_diff_inpl);
                any_fail = 1;
            }
            free(ref);

            // 2. Benchmark median GPU latency (interleaved order to eliminate thermal drift)
            int dispatches = (rows >= 512 && dim >= 4096) ? 16 : 64;
            double hw_us = bench_pso_median_us(q, pso_hw, bx, bw, bout_hw, args, 5, 21, dispatches);
            double tile_us = bench_pso_median_us(q, pso_tile, bx, bw, bout_tile, args, 5, 21, dispatches);
            double bytes = (double)(2 * total + dim) * 4.0;
            double hw_gbs = bytes / (hw_us * 1e-6) / 1e9;
            double tile_gbs = bytes / (tile_us * 1e-6) / 1e9;
            double speedup = hw_us / tile_us;

            char sbuf[32];
            snprintf(sbuf, sizeof(sbuf), "%ux%u", rows, dim);
            printf("%-12s | %10.2f | %10.2f | %7.2fx | %10.1f | %10.1f | %11.3e | %11.3e | %11.3e\n",
                   sbuf, hw_us, tile_us, speedup, hw_gbs, tile_gbs, max_abs_tile, max_rel_tile, max_diff_hw_tile);
        }
        return any_fail;
    }
}
