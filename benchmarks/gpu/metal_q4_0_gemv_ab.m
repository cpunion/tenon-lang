// benchmarks/gpu/metal_q4_0_gemv_ab.m
// Single-Operator GPU A/B Experiment on Apple Silicon Metal:
//   Handwritten Metal Shim Q4_0 GEMV (`moe_gemv_q4` from `std/gpu/metal/moe_stream_shim.m`)
//   vs
//   Tile-IR Compiler-Generated Metal Q4_0 GEMV (`tenon_tile_gemv_q4_0` from `std/gpu/metal/tile_q4_0_gemv_generated.h`, zero hand edits)
//
// Scientific controls:
//   - Strict `MTLCommandBufferStatusCompleted` + `cb.error == nil` verification before reading ANY result or timestamp
//   - Strict `isfinite()` check on EVERY output element + CPU FP64 GGUF Q4_0 reference (`max_abs_err`, `max_rel_err`, `HW_vs_Tile`)
//   - Verifies BOTH `add_res = 0` (overwrite) and `add_res = 1` (residual accumulate) AND non-multiple-of-8 `out_dim` tails
//   - 21 paired alternating timing rounds (even: HW -> TileIR; odd: TileIR -> HW) reporting median, IQR, paired speedup, and effective GB/s
//
// Build & Run (macOS Apple Silicon):
//   clang -O3 -fobjc-arc -Wall -Wextra -framework Metal -framework Foundation benchmarks/gpu/metal_q4_0_gemv_ab.m -o /tmp/metal_q4_0_gemv_ab && /tmp/metal_q4_0_gemv_ab

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../../std/gpu/metal/tile_q4_0_gemv_generated.h"

// Verbatim handwritten `moe_gemv_q4` from `std/gpu/metal/moe_stream_shim.m` lines 1398-1441
static NSString* const kHandwrittenQ4GemvMsl = @(
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct MoeGemvArgs { uint out_dim; uint in_dim; uint add_res; };\n"
    "kernel void moe_gemv_q4(\n"
    "    const device uchar* w [[buffer(0)]],\n"
    "    const device float* x [[buffer(1)]],\n"
    "    device float* y [[buffer(2)]],\n"
    "    constant MoeGemvArgs& p [[buffer(3)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint lane [[thread_index_in_simdgroup]]\n"
    ") {\n"
    "    uint row0 = (tgid * 2u + sg) * 4u;\n"
    "    if (row0 >= p.out_dim) return;\n"
    "    uint nb = p.in_dim >> 5;\n"
    "    ulong rb = (ulong)nb * 18ul;\n"
    "    const device uchar* wp0 = w + (ulong)row0 * rb;\n"
    "    const device uchar* wp1 = (row0 + 1u < p.out_dim) ? (wp0 + rb) : wp0;\n"
    "    const device uchar* wp2 = (row0 + 2u < p.out_dim) ? (wp0 + rb * 2ul) : wp0;\n"
    "    const device uchar* wp3 = (row0 + 3u < p.out_dim) ? (wp0 + rb * 3ul) : wp0;\n"
    "    uint sub = lane & 3u, qoff = sub * 4u;\n"
    "    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;\n"
    "    for (uint b = (lane >> 2); b < nb; b += 8u) {\n"
    "        const device float4* xf = (const device float4*)(x + (b << 5));\n"
    "        half4 xl = half4(xf[sub]), xh = half4(xf[sub + 4u]);\n"
    "        half4 sm = xl + xh;\n"
    "        half xs = -8.0h * ((sm.x + sm.y) + (sm.z + sm.w));\n"
    "        xh *= 0.0625h;\n"
    "        ulong boff = (ulong)b * 18ul;\n"
    "        #define Q4_4TPB(WP, ACC) do { \\\n"
    "            const device uchar* bp = (WP) + boff; \\\n"
    "            half d = *(const device half*)bp; \\\n"
    "            uchar4 c = as_type<uchar4>(*(const device packed_ushort2*)(bp + 2u + qoff)); \\\n"
    "            half4 s = fma(half4(c & uchar4(0x0Fu)), xl, half4(c & uchar4(0xF0u)) * xh); \\\n"
    "            (ACC) += float(d * (((s.x + s.y) + (s.z + s.w)) + xs)); \\\n"
    "        } while (0)\n"
    "        Q4_4TPB(wp0, a0); Q4_4TPB(wp1, a1); Q4_4TPB(wp2, a2); Q4_4TPB(wp3, a3);\n"
    "        #undef Q4_4TPB\n"
    "    }\n"
    "    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);\n"
    "    if (lane == 0u) {\n"
    "        y[row0] = p.add_res ? (y[row0] + a0) : a0;\n"
    "        if (row0 + 1u < p.out_dim) y[row0 + 1u] = p.add_res ? (y[row0 + 1u] + a1) : a1;\n"
    "        if (row0 + 2u < p.out_dim) y[row0 + 2u] = p.add_res ? (y[row0 + 2u] + a2) : a2;\n"
    "        if (row0 + 3u < p.out_dim) y[row0 + 3u] = p.add_res ? (y[row0 + 3u] + a3) : a3;\n"
    "    }\n"
    "}\n"
);

typedef struct {
    uint32_t out_dim;
    uint32_t in_dim;
    uint32_t add_res;
} GemvArgs;

static uint16_t float_to_f16_bits(float v) {
    __fp16 h = (__fp16)v;
    uint16_t bits = 0;
    memcpy(&bits, &h, sizeof(bits));
    return bits;
}

static float f16_bits_to_float(uint16_t bits) {
    __fp16 h = 0;
    memcpy(&h, &bits, sizeof(h));
    return (float)h;
}

static int cmp_double(const void* a, const void* b) {
    double da = *(const double*)a;
    double db = *(const double*)b;
    return (da < db) ? -1 : (da > db ? 1 : 0);
}

static int run_single_batch_us(
    id<MTLCommandQueue> q,
    id<MTLComputePipelineState> pso,
    id<MTLBuffer> bw,
    id<MTLBuffer> bx,
    id<MTLBuffer> by,
    GemvArgs args,
    uint32_t rows_per_tg,
    uint32_t tptg,
    int dispatches_per_batch,
    double* out_us
) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:bw offset:0 atIndex:0];
        [enc setBuffer:bx offset:0 atIndex:1];
        [enc setBuffer:by offset:0 atIndex:2];
        [enc setBytes:&args length:sizeof(args) atIndex:3];
        MTLSize grid = MTLSizeMake((args.out_dim + rows_per_tg - 1u) / rows_per_tg, 1, 1);
        MTLSize tg = MTLSizeMake(tptg, 1, 1);
        for (int d = 0; d < dispatches_per_batch; d++) {
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted || cb.error != nil) {
            fprintf(stderr, "ERROR: Metal command buffer failed (status=%ld, err=%s)\n",
                    (long)cb.status, cb.error ? [[cb.error localizedDescription] UTF8String] : "none");
            return 0;
        }
        double gpu_s = cb.GPUEndTime - cb.GPUStartTime;
        if (!isfinite(gpu_s) || gpu_s <= 0.0) {
            fprintf(stderr, "ERROR: invalid GPU timestamp delta %.6e\n", gpu_s);
            return 0;
        }
        if (out_us) {
            *out_us = (gpu_s * 1e6) / (double)dispatches_per_batch;
        }
        return 1;
    }
}

typedef struct {
    double hw_med_us;
    double hw_iqr_us;
    double tile_med_us;
    double tile_iqr_us;
    double paired_speedup_med;
} PairedBenchStats;

static int bench_paired_alternating(
    id<MTLCommandQueue> q,
    id<MTLComputePipelineState> pso_hw,
    id<MTLComputePipelineState> pso_tile,
    id<MTLBuffer> bw,
    id<MTLBuffer> bx,
    id<MTLBuffer> by_hw,
    id<MTLBuffer> by_tile,
    GemvArgs args,
    int warmup_pairs,
    int timed_pairs,
    int dispatches_per_batch,
    PairedBenchStats* out
) {
    for (int w = 0; w < warmup_pairs; w++) {
        if (!run_single_batch_us(q, pso_hw, bw, bx, by_hw, args, 8u, 64u, dispatches_per_batch, NULL)) return 0;
        if (!run_single_batch_us(q, pso_tile, bw, bx, by_tile, args, kTenonTileQ4GemvRowsPerTg, kTenonTileQ4GemvThreadsPerTg, dispatches_per_batch, NULL)) return 0;
    }
    double* hw_s = (double*)malloc((size_t)timed_pairs * sizeof(double));
    double* tl_s = (double*)malloc((size_t)timed_pairs * sizeof(double));
    double* sp_s = (double*)malloc((size_t)timed_pairs * sizeof(double));
    for (int t = 0; t < timed_pairs; t++) {
        double h_us = 0.0, t_us = 0.0;
        if ((t & 1) == 0) {
            if (!run_single_batch_us(q, pso_hw, bw, bx, by_hw, args, 8u, 64u, dispatches_per_batch, &h_us)) return 0;
            if (!run_single_batch_us(q, pso_tile, bw, bx, by_tile, args, kTenonTileQ4GemvRowsPerTg, kTenonTileQ4GemvThreadsPerTg, dispatches_per_batch, &t_us)) return 0;
        } else {
            if (!run_single_batch_us(q, pso_tile, bw, bx, by_tile, args, kTenonTileQ4GemvRowsPerTg, kTenonTileQ4GemvThreadsPerTg, dispatches_per_batch, &t_us)) return 0;
            if (!run_single_batch_us(q, pso_hw, bw, bx, by_hw, args, 8u, 64u, dispatches_per_batch, &h_us)) return 0;
        }
        hw_s[t] = h_us;
        tl_s[t] = t_us;
        sp_s[t] = h_us / t_us;
    }
    qsort(hw_s, (size_t)timed_pairs, sizeof(double), cmp_double);
    qsort(tl_s, (size_t)timed_pairs, sizeof(double), cmp_double);
    qsort(sp_s, (size_t)timed_pairs, sizeof(double), cmp_double);
    int q1 = timed_pairs / 4;
    int q3 = (timed_pairs * 3) / 4;
    out->hw_med_us = hw_s[timed_pairs / 2];
    out->hw_iqr_us = hw_s[q3] - hw_s[q1];
    out->tile_med_us = tl_s[timed_pairs / 2];
    out->tile_iqr_us = tl_s[q3] - tl_s[q1];
    out->paired_speedup_med = sp_s[timed_pairs / 2];
    free(hw_s);
    free(tl_s);
    free(sp_s);
    return 1;
}

static void cpu_q4_0_gemv_ref(
    const uint8_t* w,
    const float* x,
    double* y_ref,
    uint32_t out_dim,
    uint32_t in_dim,
    const float* res_init
) {
    uint32_t nb = in_dim >> 5;
    size_t row_bytes = (size_t)nb * 18u;
    for (uint32_t r = 0; r < out_dim; r++) {
        const uint8_t* wp = w + (size_t)r * row_bytes;
        double acc = res_init ? (double)res_init[r] : 0.0;
        for (uint32_t b = 0; b < nb; b++) {
            const uint8_t* bp = wp + (size_t)b * 18u;
            uint16_t dbits = 0;
            memcpy(&dbits, bp, 2);
            double d = (double)f16_bits_to_float(dbits);
            const float* xp = x + (size_t)b * 32u;
            double bsum = 0.0;
            for (uint32_t j = 0; j < 16u; j++) {
                uint8_t byte = bp[2u + j];
                int q_lo = (int)(byte & 0x0Fu) - 8;
                int q_hi = (int)(byte >> 4) - 8;
                bsum += (double)q_lo * (double)xp[j] + (double)q_hi * (double)xp[j + 16u];
            }
            acc += d * bsum;
        }
        y_ref[r] = acc;
    }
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

        id<MTLLibrary> lib_hw = [dev newLibraryWithSource:kHandwrittenQ4GemvMsl options:opts error:&err];
        if (!lib_hw) {
            fprintf(stderr, "ERROR compiling handwritten Q4_0 MSL: %s\n", [[err localizedDescription] UTF8String]);
            return 1;
        }
        id<MTLLibrary> lib_tile = [dev newLibraryWithSource:kTenonTileQ4GemvMsl options:opts error:&err];
        if (!lib_tile) {
            fprintf(stderr, "ERROR compiling Tile-IR Q4_0 MSL: %s\n", [[err localizedDescription] UTF8String]);
            return 1;
        }
        id<MTLComputePipelineState> pso_hw = [dev newComputePipelineStateWithFunction:[lib_hw newFunctionWithName:@"moe_gemv_q4"] error:&err];
        id<MTLComputePipelineState> pso_tile = [dev newComputePipelineStateWithFunction:[lib_tile newFunctionWithName:@"tenon_tile_gemv_q4_0"] error:&err];
        if (!pso_hw || !pso_tile) {
            fprintf(stderr, "ERROR creating PSOs\n");
            return 1;
        }

        // Pre-warm Apple Silicon GPU clocks before first measured shape
        {
            size_t wbytes = (size_t)4096u * (4096u / 32u) * 18u;
            id<MTLBuffer> ww = [dev newBufferWithLength:wbytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> wx = [dev newBufferWithLength:4096u * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> wy_hw = [dev newBufferWithLength:4096u * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> wy_tl = [dev newBufferWithLength:4096u * sizeof(float) options:MTLResourceStorageModeShared];
            memset(ww.contents, 0x33, wbytes);
            memset(wx.contents, 0, 4096u * sizeof(float));
            GemvArgs wargs = { 4096u, 4096u, 0u };
            PairedBenchStats wst;
            if (!bench_paired_alternating(q, pso_hw, pso_tile, ww, wx, wy_hw, wy_tl, wargs, 6, 4, 8, &wst)) {
                return 1;
            }
        }

        printf("Device: %s (21 paired alternating rounds: even HW->TileIR, odd TileIR->HW)\n", [[dev name] UTF8String]);
        printf("%-13s | %-16s | %-16s | %-8s | %-9s | %-9s | %-10s | %-10s | %-10s\n",
               "Shape(M,K)", "HW_med(IQR)us", "Tile_med(IQR)us", "PairSpd", "HW_GB/s", "Tile_GB/s", "HW_AbsErr", "Tile_AbsEr", "Tile_RelEr");
        printf("--------------+------------------+------------------+----------+-----------+-----------+------------+------------+-----------\n");

        const uint32_t shapes[][2] = {
            {2048, 2048},
            {8192, 2048},
            {2048, 8192},
            {4096, 4096},
            {14336, 4096},
            {4096, 14336},
            {32000, 2048},
            {128256, 2048},
            {2051, 2048} // non-multiple-of-8 tail rows check
        };
        const size_t n_shapes = sizeof(shapes) / sizeof(shapes[0]);
        int any_fail = 0;

        for (size_t s = 0; s < n_shapes; s++) {
            uint32_t M = shapes[s][0];
            uint32_t K = shapes[s][1];
            uint32_t nb = K >> 5;
            size_t wbytes = (size_t)M * (size_t)nb * 18u;

            id<MTLBuffer> bw = [dev newBufferWithLength:wbytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> bx = [dev newBufferWithLength:(size_t)K * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> by_hw = [dev newBufferWithLength:(size_t)M * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> by_tile = [dev newBufferWithLength:(size_t)M * sizeof(float) options:MTLResourceStorageModeShared];

            uint8_t* hw_ptr = (uint8_t*)bw.contents;
            float* hx_ptr = (float*)bx.contents;
            uint32_t rng = 0x9E3779B9u ^ (M * 131u + K);
            for (uint32_t k = 0; k < K; k++) {
                rng = rng * 1664525u + 1013904223u;
                hx_ptr[k] = ((float)((int32_t)(rng >> 8)) / 8388608.0f) * 1.5f;
            }
            for (uint32_t r = 0; r < M; r++) {
                uint8_t* rp = hw_ptr + (size_t)r * (size_t)nb * 18u;
                for (uint32_t b = 0; b < nb; b++) {
                    uint8_t* bp = rp + (size_t)b * 18u;
                    rng = rng * 1664525u + 1013904223u;
                    float scale = 0.002f + ((float)(rng & 0xFFFFu) / 65535.0f) * 0.05f;
                    uint16_t d16 = float_to_f16_bits(scale);
                    memcpy(bp, &d16, 2);
                    for (uint32_t j = 0; j < 16u; j += 4u) {
                        rng = rng * 1664525u + 1013904223u;
                        memcpy(bp + 2u + j, &rng, 4);
                    }
                }
            }

            // 1. Correctness check (add_res = 0) against CPU FP64 reference
            GemvArgs args0 = { M, K, 0u };
            if (!run_single_batch_us(q, pso_hw, bw, bx, by_hw, args0, 8u, 64u, 1, NULL) ||
                !run_single_batch_us(q, pso_tile, bw, bx, by_tile, args0, kTenonTileQ4GemvRowsPerTg, kTenonTileQ4GemvThreadsPerTg, 1, NULL)) {
                return 1;
            }

            double* y_ref = (double*)malloc((size_t)M * sizeof(double));
            // Full CPU FP64 check for shapes up to 32K rows; check first 2048 + last 2048 rows against
            // CPU FP64 for >32K shapes AND verify Tile-vs-Handwritten agreement across ALL M rows!
            uint32_t head_rows = (M <= 32768u) ? M : 2048u;
            uint32_t tail_start = (M <= 32768u) ? M : (M - 2048u);
            cpu_q4_0_gemv_ref(hw_ptr, hx_ptr, y_ref, head_rows, K, NULL);
            if (tail_start < M) {
                size_t row_bytes = (size_t)nb * 18u;
                cpu_q4_0_gemv_ref(
                    hw_ptr + (size_t)tail_start * row_bytes,
                    hx_ptr,
                    y_ref + tail_start,
                    M - tail_start,
                    K,
                    NULL
                );
            }
            const float* out_hw = (const float*)by_hw.contents;
            const float* out_tl = (const float*)by_tile.contents;
            double hw_max_abs = 0.0, tl_max_abs = 0.0, ref_max_mag = 0.0;
            double max_hw_vs_tl = 0.0, hw_max_mag = 0.0;
            for (uint32_t r = 0; r < M; r++) {
                if (!isfinite(out_hw[r]) || !isfinite(out_tl[r])) {
                    fprintf(stderr, "ERROR: non-finite output at (%u,%u) row=%u (hw=%g tile=%g)\n", M, K, r, out_hw[r], out_tl[r]);
                    any_fail = 1;
                    break;
                }
                double hmag = fabs((double)out_hw[r]);
                if (hmag > hw_max_mag) hw_max_mag = hmag;
                double diff_ht = fabs((double)out_hw[r] - (double)out_tl[r]);
                if (!isfinite(diff_ht) || diff_ht > max_hw_vs_tl) max_hw_vs_tl = diff_ht;
                if (r < head_rows || r >= tail_start) {
                    double eh = fabs((double)out_hw[r] - y_ref[r]);
                    double et = fabs((double)out_tl[r] - y_ref[r]);
                    double mag = fabs(y_ref[r]);
                    if (mag > ref_max_mag) ref_max_mag = mag;
                    if (!isfinite(eh) || eh > hw_max_abs) hw_max_abs = eh;
                    if (!isfinite(et) || et > tl_max_abs) tl_max_abs = et;
                }
            }
            double tl_rel_linf = tl_max_abs / (ref_max_mag + 1e-6);
            double ht_rel_linf = max_hw_vs_tl / (hw_max_mag + 1e-6);
            // FP16 half4 inner dot over K elements has ~1e-3 L-inf relative rounding; verify:
            //  1) CPU FP64 accuracy on checked rows (<= 5e-3 rel and <= hw_abs + 1e-2), AND
            //  2) Full-row (0..M) Tile-vs-Handwritten agreement (<= 5e-3 rel, catches any tail corruption!).
            if (!isfinite(tl_rel_linf) || !isfinite(ht_rel_linf) || !isfinite(tl_max_abs) || !isfinite(hw_max_abs)
                || tl_rel_linf > 5e-3 || tl_max_abs > hw_max_abs + 1e-2 || ht_rel_linf > 5e-3) {
                fprintf(stderr, "ERROR: accuracy violation on (%u,%u): tl_abs=%.3e hw_abs=%.3e tl_rel=%.3e ht_abs=%.3e ht_rel=%.3e\n",
                        M, K, tl_max_abs, hw_max_abs, tl_rel_linf, max_hw_vs_tl, ht_rel_linf);
                any_fail = 1;
            }

            // 2. Residual add_res = 1 verification on first shape & tail shape
            if (s == 0 || s == n_shapes - 1) {
                float* res_init = (float*)malloc((size_t)M * sizeof(float));
                for (uint32_t r = 0; r < M; r++) {
                    res_init[r] = ((float)(int)(r % 17) - 8.0f) * 0.25f;
                }
                memcpy(by_hw.contents, res_init, (size_t)M * sizeof(float));
                memcpy(by_tile.contents, res_init, (size_t)M * sizeof(float));
                GemvArgs args1 = { M, K, 1u };
                if (!run_single_batch_us(q, pso_hw, bw, bx, by_hw, args1, 8u, 64u, 1, NULL) ||
                    !run_single_batch_us(q, pso_tile, bw, bx, by_tile, args1, kTenonTileQ4GemvRowsPerTg, kTenonTileQ4GemvThreadsPerTg, 1, NULL)) {
                    return 1;
                }
                cpu_q4_0_gemv_ref(hw_ptr, hx_ptr, y_ref, M, K, res_init);
                const float* res_hw = (const float*)by_hw.contents;
                const float* res_tl = (const float*)by_tile.contents;
                double res_err_tl = 0.0, res_err_hw = 0.0, res_mag = 0.0;
                int res_nonfinite = 0;
                for (uint32_t r = 0; r < M; r++) {
                    if (!isfinite(res_hw[r]) || !isfinite(res_tl[r])) {
                        fprintf(stderr, "ERROR: non-finite add_res=1 output at (%u,%u) row=%u (hw=%g tile=%g)\n",
                                M, K, r, res_hw[r], res_tl[r]);
                        res_nonfinite = 1;
                        any_fail = 1;
                        break;
                    }
                    double et = fabs((double)res_tl[r] - y_ref[r]);
                    double eh = fabs((double)res_hw[r] - y_ref[r]);
                    double mg = fabs(y_ref[r]);
                    if (!isfinite(et) || et > res_err_tl) res_err_tl = et;
                    if (!isfinite(eh) || eh > res_err_hw) res_err_hw = eh;
                    if (mg > res_mag) res_mag = mg;
                }
                if (!res_nonfinite && (!isfinite(res_err_tl) || !isfinite(res_err_hw)
                    || res_err_tl / (res_mag + 1e-6) > 5e-3 || res_err_tl > res_err_hw + 1e-2)) {
                    fprintf(stderr, "ERROR: add_res=1 violation on (%u,%u): tl=%.3e hw=%.3e\n", M, K, res_err_tl, res_err_hw);
                    any_fail = 1;
                }
                free(res_init);
            }
            free(y_ref);

            // 3. 21 paired alternating timing rounds
            int dispatches = (wbytes < 4ull * 1024ull * 1024ull) ? 128 : ((wbytes < 20ull * 1024ull * 1024ull) ? 32 : 8);
            PairedBenchStats st;
            if (!bench_paired_alternating(q, pso_hw, pso_tile, bw, bx, by_hw, by_tile, args0, 4, 21, dispatches, &st)) {
                return 1;
            }
            double total_bytes = (double)wbytes + (double)((size_t)K + (size_t)M) * sizeof(float);
            double hw_gbs = (total_bytes / 1e9) / (st.hw_med_us / 1e6);
            double tl_gbs = (total_bytes / 1e9) / (st.tile_med_us / 1e6);
            char sh[32];
            snprintf(sh, sizeof(sh), "%ux%u", M, K);
            printf("%-13s | %8.2f (%4.2f)  | %8.2f (%4.2f)  | %7.3fx | %9.1f | %9.1f | %10.2e | %10.2e | %10.2e\n",
                   sh, st.hw_med_us, st.hw_iqr_us, st.tile_med_us, st.tile_iqr_us,
                   st.paired_speedup_med, hw_gbs, tl_gbs, hw_max_abs, tl_max_abs, tl_rel_linf);
        }

        if (any_fail) {
            fprintf(stderr, "FAIL: one or more correctness checks failed!\n");
            return 1;
        }
        printf("PASS: all 9 shapes (incl. 128K vocab, non-multiple-of-8 tail, add_res=0/1) verified finite & accurate!\n");
        return 0;
    }
}
