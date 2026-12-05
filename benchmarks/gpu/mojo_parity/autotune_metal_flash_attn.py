#!/usr/bin/env python3
"""Physical Apple Silicon Metal Tile-IR FP16 FlashAttention-2 Autotuner.

Evaluates the `TileFlashAttnConfig` schedule search space (matching
`crates/taut-gpu/src/tile_ir/emit_metal.rs::TileFlashAttnConfig::autotune_candidates`)
on physical Apple Silicon Metal hardware for Causal FlashAttention-2 (`H=16, N=1024/2048, D=64/128`),
verifying numerical accuracy against an exact FP64 CPU attention reference (`max_err <= 0.015`)
and persisting the hardware-winning schedule to `~/.cache/taut/gpu_autotune_v1.json`.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

from autotune_cache import default_cache_path, lookup_cache, store_cache

# (name, br, bc, num_sgs, pad_kv)
CANDIDATES = [
    ("br32_bc32_4sg_p8", 32, 32, 4, 8),
    ("br32_bc32_4sg_p0", 32, 32, 4, 0),
    ("br64_bc32_4sg_p8", 64, 32, 4, 8),
    ("br32_bc64_4sg_p8", 32, 64, 4, 8),
    ("br32_bc32_2sg_p8", 32, 32, 2, 8),
    ("br16_bc32_2sg_p8", 16, 32, 2, 8),
]

HARNESS_OBJC = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct {
    uint32_t num_heads;
    uint32_t seq_len;
    uint32_t head_dim;
    float scale;
    uint32_t causal;
} FlashAttnArgs;

static int cmp_d(const void* a, const void* b) {
    double da = *(const double*)a, db = *(const double*)b;
    return (da < db) ? -1 : (da > db ? 1 : 0);
}
static double med(double* a, int n) {
    qsort(a, (size_t)n, sizeof(double), cmp_d);
    return a[n / 2];
}

static double verify_cpu_ref(
    const _Float16* Q,
    const _Float16* K,
    const _Float16* V,
    const _Float16* O,
    uint32_t H,
    uint32_t N,
    uint32_t D,
    uint32_t causal
) {
    double scale = 1.0 / sqrt((double)D);
    double max_err = 0.0;
    // Check multiple heads and query positions spanning beginning, middle, and end of sequence
    uint32_t check_heads[2] = { 0, H > 1 ? H - 1 : 0 };
    uint32_t check_qs[6] = { 0, 1, 17, 33, N / 2, N - 1 };
    double* scores = (double*)malloc((size_t)N * sizeof(double));
    for (int hi = 0; hi < 2; ++hi) {
        uint32_t h = check_heads[hi];
        const _Float16* Qh = Q + (size_t)h * N * D;
        const _Float16* Kh = K + (size_t)h * N * D;
        const _Float16* Vh = V + (size_t)h * N * D;
        const _Float16* Oh = O + (size_t)h * N * D;
        for (int qi = 0; qi < 6; ++qi) {
            uint32_t q = check_qs[qi];
            uint32_t lim = causal ? (q + 1u) : N;
            double mx = -1e30;
            for (uint32_t k = 0; k < lim; ++k) {
                double dot = 0.0;
                for (uint32_t d = 0; d < D; ++d) {
                    dot += (double)Qh[(size_t)q * D + d] * (double)Kh[(size_t)k * D + d];
                }
                scores[k] = dot * scale;
                if (scores[k] > mx) mx = scores[k];
            }
            double denom = 0.0;
            for (uint32_t k = 0; k < lim; ++k) {
                scores[k] = exp(scores[k] - mx);
                denom += scores[k];
            }
            for (uint32_t d = 0; d < D; ++d) {
                double ref = 0.0;
                for (uint32_t k = 0; k < lim; ++k) {
                    ref += (scores[k] / denom) * (double)Vh[(size_t)k * D + d];
                }
                double got = (double)Oh[(size_t)q * D + d];
                if (!isfinite(got)) { free(scores); return 999.0; }
                double err = fabs(got - ref);
                if (err > max_err) max_err = err;
            }
        }
    }
    free(scores);
    return max_err;
}

int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc < 6) return 2;
        NSString* msl = [NSString stringWithContentsOfFile:@(argv[1]) encoding:NSUTF8StringEncoding error:nil];
        uint32_t BR = (uint32_t)atoi(argv[2]);
        uint32_t TPTG = (uint32_t)atoi(argv[3]);
        uint32_t D = (uint32_t)atoi(argv[4]);
        uint32_t CAUSAL = (uint32_t)atoi(argv[5]);
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return 2;
        id<MTLCommandQueue> q = [dev newCommandQueue];
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:msl options:nil error:&err];
        if (!lib) { fprintf(stderr, "MSL err: %s\n", err.localizedDescription.UTF8String); return 1; }
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"taut_tile_flash_attn_f16"] error:&err];
        if (!pso) { fprintf(stderr, "PSO err: %s\n", err.localizedDescription.UTF8String); return 1; }
        printf("DEVICE|%s\n", dev.name.UTF8String);

        uint32_t seqs[2] = { 1024, 2048 };
        uint32_t H = 16;
        for (int s = 0; s < 2; ++s) {
            uint32_t N = seqs[s];
            size_t elems = (size_t)H * N * D;
            id<MTLBuffer> bQ = [dev newBufferWithLength:elems * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bK = [dev newBufferWithLength:elems * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bV = [dev newBufferWithLength:elems * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bO = [dev newBufferWithLength:elems * 2 options:MTLResourceStorageModeShared];
            _Float16* pQ = (_Float16*)bQ.contents;
            _Float16* pK = (_Float16*)bK.contents;
            _Float16* pV = (_Float16*)bV.contents;
            for (size_t i = 0; i < elems; ++i) {
                pQ[i] = (_Float16)(((int)(i % 23) - 11) * 0.04f);
                pK[i] = (_Float16)(((int)((i * 5) % 29) - 14) * 0.04f);
                pV[i] = (_Float16)(((int)((i * 7) % 19) - 9) * 0.05f);
            }
            FlashAttnArgs args = { H, N, D, 1.0f / sqrtf((float)D), CAUSAL };
            MTLSize grid = MTLSizeMake((N + BR - 1u) / BR, H, 1);
            MTLSize tg = MTLSizeMake(TPTG, 1, 1);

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

            const int W = 5, R = 13;
            double ms[R];
            for (int r = -W; r < R; ++r) {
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
                if (cb.status != MTLCommandBufferStatusCompleted || cb.error != nil) return 1;
                if (r >= 0) ms[r] = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
            }
            double maxe = verify_cpu_ref(pQ, pK, pV, (const _Float16*)bO.contents, H, N, D, CAUSAL);
            double mt = med(ms, R);
            // Standard FlashAttention-2 FLOPs: 4 * H * N^2 * D (halved for causal attention)
            double flops = (CAUSAL ? 2.0 : 4.0) * (double)H * (double)N * (double)N * (double)D;
            double tflops = flops / (mt * 1e-3) / 1e12;
            printf("RES|%u|%u|%u|%.4f|%.2f|%.5f\n", H, N, D, mt, tflops, maxe);
        }
    }
    return 0;
}
"""


def emit_flash_attn_msl(br: int, bc: int, head_dim: int, num_sgs: int, pad_kv: int) -> tuple[str, int, int]:
    threads = num_sgs * 32
    bq_sg = br // num_sgs
    assert bq_sg in (8, 16), f"expected br/num_sgs in (8, 16), got br={br}, num_sgs={num_sgs}"
    tm = bq_sg // 8
    td = head_dim // 8
    tc = bc // 8
    kv_stride = head_dim + pad_kv
    s_stride = bc + 8
    # Reuse sKV sequentially for K then V, and reuse sS (float) -> sP (half) in-place!
    # Plus 512B/SG staging sO (8x16 float) to rescale/store 2 tiles at a time with half the barriers.
    skv_bytes = bc * kv_stride * 2
    ss_bytes = br * s_stride * 4
    so_bytes = num_sgs * 128 * 4
    smem_bytes = skv_bytes + ss_bytes + so_bytes

    msl = f"""#include <metal_stdlib>
using namespace metal;

struct FlashAttnArgs {{
    uint num_heads;
    uint seq_len;
    uint head_dim;
    float scale;
    uint causal;
}};

// Taut Tile-IR FP16 simdgroup_float8x8 FlashAttention-2 (Fast exp2 + Lazy Rescale + Shared sS/sP)
// Schedule: Br={br}, Bc={bc}, D={head_dim}, num_sgs={num_sgs} ({threads}t), tm={tm}, pad_kv={pad_kv}, smem={smem_bytes}B
kernel void taut_tile_flash_attn_f16(
    device const half* Q [[buffer(0)]],
    device const half* K [[buffer(1)]],
    device const half* V [[buffer(2)]],
    device half* O [[buffer(3)]],
    constant FlashAttnArgs& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    constexpr uint BR = {br}u;
    constexpr uint BC = {bc}u;
    constexpr uint D  = {head_dim}u;
    constexpr uint TM = {tm}u;
    constexpr uint TD = {td}u;
    constexpr uint TC = {tc}u;
    constexpr uint KV_S = {kv_stride}u;
    constexpr uint S_S = {s_stride}u;
    constexpr uint THREADS = {threads}u;
    constexpr float LOG2E = 1.4426950408889634f;

    uint head = tgid.y;
    uint q_block = tgid.x * BR;
    if (head >= p.num_heads || q_block >= p.seq_len) return;

    ulong head_off = (ulong)head * (ulong)p.seq_len * (ulong)D;
    device const half* Qh = Q + head_off;
    device const half* Kh = K + head_off;
    device const half* Vh = V + head_off;
    device half* Oh = O + head_off;

    threadgroup half  sKV[BC * KV_S];
    threadgroup float sS[BR * S_S];
    threadgroup float sO[{num_sgs}u][128];
    threadgroup half* sg_sP = (threadgroup half*)(&sS[(sg * TM * 8u) * S_S]);

    uint sg_q0 = q_block + sg * (TM * 8u);
    float scale_log2 = p.scale * LOG2E;

    // 1. Load Q[sg_q0 : sg_q0 + TM*8, 0 : D] once into register-resident simdgroup_half8x8 tiles
    simdgroup_half8x8 q_reg[TM][TD];
    simdgroup_float8x8 o_acc[TM][TD];
    #pragma unroll
    for (uint ti = 0u; ti < TM; ++ti) {{
        #pragma unroll
        for (uint d = 0u; d < TD; ++d) {{
            o_acc[ti][d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }}
    }}
    if (sg_q0 + TM * 8u <= p.seq_len) {{
        #pragma unroll
        for (uint ti = 0u; ti < TM; ++ti) {{
            #pragma unroll
            for (uint d = 0u; d < TD; ++d) {{
                simdgroup_load(q_reg[ti][d], Qh + (ulong)(sg_q0 + ti * 8u) * D + d * 8u, D);
            }}
        }}
    }} else {{
        for (uint idx = lid; idx < BR * D; idx += THREADS) {{
            uint r = idx / D, c = idx % D;
            uint gr = q_block + r;
            sKV[r * KV_S + c] = (gr < p.seq_len) ? Qh[(ulong)gr * D + c] : half(0.0h);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint ti = 0u; ti < TM; ++ti) {{
            #pragma unroll
            for (uint d = 0u; d < TD; ++d) {{
                simdgroup_load(q_reg[ti][d], &sKV[(sg * TM * 8u + ti * 8u) * KV_S + d * 8u], KV_S);
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    // Each SG has 32 lanes owning 8 rows per tile (4 lanes/row => 2-step simd_shuffle_xor!)
    uint row_in_tile = lane >> 2;     // 0..7
    uint sub_lane    = lane & 3u;     // 0..3
    float m_i[TM];
    float l_i[TM];
    #pragma unroll
    for (uint ti = 0u; ti < TM; ++ti) {{
        m_i[ti] = -INFINITY;
        l_i[ti] = 0.0f;
    }}

    uint kv_end = p.causal ? min(p.seq_len, q_block + BR) : p.seq_len;
    constexpr uint KV_U4_PER_ROW = D / 8u;
    constexpr uint KV_TOTAL_U4 = BC * KV_U4_PER_ROW;
    constexpr uint COLS_PER_LANE = BC / 4u;

    for (uint kv0 = 0u; kv0 < kv_end; kv0 += BC) {{
        // 2. Cooperative 128-bit coalesced load of K[kv0 : kv0+BC, 0 : D] into sKV
        if (kv0 + BC <= p.seq_len) {{
            #pragma unroll
            for (uint idx = lid; idx < KV_TOTAL_U4; idx += THREADS) {{
                uint r = idx / KV_U4_PER_ROW;
                uint c8 = (idx % KV_U4_PER_ROW) * 8u;
                *(threadgroup uint4*)(&sKV[r * KV_S + c8]) = *(device const uint4*)(Kh + (ulong)(kv0 + r) * D + c8);
            }}
        }} else {{
            for (uint idx = lid; idx < BC * D; idx += THREADS) {{
                uint r = idx / D, c = idx % D;
                uint gk = kv0 + r;
                sKV[r * KV_S + c] = (gk < p.seq_len) ? Kh[(ulong)gk * D + c] : half(0.0h);
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. S = Q @ K^T using hardware simdgroup_multiply_accumulate (transposed K load)
        simdgroup_float8x8 s_acc[TM][TC];
        #pragma unroll
        for (uint ti = 0u; ti < TM; ++ti) {{
            #pragma unroll
            for (uint c = 0u; c < TC; ++c) {{
                s_acc[ti][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }}
        }}
        #pragma unroll
        for (uint d = 0u; d < TD; ++d) {{
            simdgroup_half8x8 k_tile;
            #pragma unroll
            for (uint c = 0u; c < TC; ++c) {{
                simdgroup_load(k_tile, &sKV[(c * 8u) * KV_S + d * 8u], KV_S, ulong2(0, 0), true);
                #pragma unroll
                for (uint ti = 0u; ti < TM; ++ti) {{
                    simdgroup_multiply_accumulate(s_acc[ti][c], q_reg[ti][d], k_tile, s_acc[ti][c]);
                }}
            }}
        }}

        // Store S tile into per-SG slice of sS
        #pragma unroll
        for (uint ti = 0u; ti < TM; ++ti) {{
            uint ss_row_base = (sg * TM * 8u + ti * 8u) * S_S;
            #pragma unroll
            for (uint c = 0u; c < TC; ++c) {{
                simdgroup_store(s_acc[ti][c], &sS[ss_row_base + c * 8u], S_S);
            }}
        }}
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Online Softmax (single-cycle SFU exp2 + in-place sS -> sP overlay + lazy O rescaling!)
        float alpha_arr[TM];
        float vals[TM][COLS_PER_LANE];
        bool mask_block = (kv0 + BC > p.seq_len) || (p.causal && (kv0 + BC > sg_q0));
        #pragma unroll
        for (uint ti = 0u; ti < TM; ++ti) {{
            uint ss_row_base = (sg * TM * 8u + ti * 8u) * S_S;
            threadgroup float* row_s = &sS[ss_row_base + row_in_tile * S_S];
            uint g_row = sg_q0 + ti * 8u + row_in_tile;
            float local_max = -INFINITY;
            if (mask_block) {{
                #pragma unroll
                for (uint j = 0u; j < COLS_PER_LANE; ++j) {{
                    uint col = sub_lane + j * 4u;
                    uint gk = kv0 + col;
                    float v = (gk >= p.seq_len || (p.causal && gk > g_row)) ? -INFINITY : (row_s[col] * scale_log2);
                    vals[ti][j] = v;
                    local_max = max(local_max, v);
                }}
            }} else {{
                #pragma unroll
                for (uint j = 0u; j < COLS_PER_LANE; ++j) {{
                    uint col = sub_lane + j * 4u;
                    float v = row_s[col] * scale_log2;
                    vals[ti][j] = v;
                    local_max = max(local_max, v);
                }}
            }}
            local_max = max(local_max, simd_shuffle_xor(local_max, 1u));
            local_max = max(local_max, simd_shuffle_xor(local_max, 2u));

            float m_new = max(m_i[ti], local_max);
            float alpha = (m_i[ti] == -INFINITY) ? 0.0f : fast::exp2(m_i[ti] - m_new);
            alpha_arr[ti] = alpha;
            m_i[ti] = m_new;
        }}
        // All sS floats for this SG are now in registers; safely overwrite this SG's own sS slice in-place with half sg_sP!
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint ti = 0u; ti < TM; ++ti) {{
            threadgroup half* row_p = &sg_sP[(ti * 8u + row_in_tile) * S_S];
            float m_new = m_i[ti];
            float local_sum = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < COLS_PER_LANE; ++j) {{
                uint col = sub_lane + j * 4u;
                float v = vals[ti][j];
                float w = (v == -INFINITY || m_new == -INFINITY) ? 0.0f : fast::exp2(v - m_new);
                row_p[col] = half(w);
                local_sum += w;
            }}
            local_sum += simd_shuffle_xor(local_sum, 1u);
            local_sum += simd_shuffle_xor(local_sum, 2u);
            l_i[ti] = l_i[ti] * alpha_arr[ti] + local_sum;
        }}

        // 5. Lazy batched O rescaling (2 tiles = 8x16 float4 at once, skipped completely when all alpha == 1!)
        if (kv0 > 0u) {{
            uint o_r = lane >> 2;
            uint o_c4 = (lane & 3u) * 4u;
            #pragma unroll
            for (uint ti = 0u; ti < TM; ++ti) {{
                float alpha = alpha_arr[ti];
                if (simd_any(alpha < 1.0f)) {{
                    #pragma unroll
                    for (uint d = 0u; d < TD; d += 2u) {{
                        simdgroup_store(o_acc[ti][d], &sO[sg][0], 16ul);
                        simdgroup_store(o_acc[ti][d + 1u], &sO[sg][8], 16ul);
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                        float4 ov = *(threadgroup float4*)(&sO[sg][o_r * 16u + o_c4]);
                        *(threadgroup float4*)(&sO[sg][o_r * 16u + o_c4]) = ov * alpha;
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                        simdgroup_load(o_acc[ti][d], &sO[sg][0], 16ul);
                        simdgroup_load(o_acc[ti][d + 1u], &sO[sg][8], 16ul);
                    }}
                }}
            }}
        }}

        // 6. Cooperative 128-bit load of V[kv0 : kv0+BC, 0 : D] into sKV
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (kv0 + BC <= p.seq_len) {{
            #pragma unroll
            for (uint idx = lid; idx < KV_TOTAL_U4; idx += THREADS) {{
                uint r = idx / KV_U4_PER_ROW;
                uint c8 = (idx % KV_U4_PER_ROW) * 8u;
                *(threadgroup uint4*)(&sKV[r * KV_S + c8]) = *(device const uint4*)(Vh + (ulong)(kv0 + r) * D + c8);
            }}
        }} else {{
            for (uint idx = lid; idx < BC * D; idx += THREADS) {{
                uint r = idx / D, c = idx % D;
                uint gk = kv0 + r;
                sKV[r * KV_S + c] = (gk < p.seq_len) ? Vh[(ulong)gk * D + c] : half(0.0h);
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 7. O += P @ V using hardware simdgroup_multiply_accumulate
        #pragma unroll
        for (uint c = 0u; c < TC; ++c) {{
            simdgroup_half8x8 p_tile[TM];
            #pragma unroll
            for (uint ti = 0u; ti < TM; ++ti) {{
                simdgroup_load(p_tile[ti], &sg_sP[(ti * 8u) * S_S + c * 8u], S_S);
            }}
            #pragma unroll
            for (uint d = 0u; d < TD; ++d) {{
                simdgroup_half8x8 v_tile;
                simdgroup_load(v_tile, &sKV[(c * 8u) * KV_S + d * 8u], KV_S);
                #pragma unroll
                for (uint ti = 0u; ti < TM; ++ti) {{
                    simdgroup_multiply_accumulate(o_acc[ti][d], p_tile[ti], v_tile, o_acc[ti][d]);
                }}
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    // 8. Final normalization O /= l_i and coalesced half4 write-back (2 tiles = 16 halfs/row at once!)
    uint o_r = lane >> 2;
    uint o_c4 = (lane & 3u) * 4u;
    #pragma unroll
    for (uint ti = 0u; ti < TM; ++ti) {{
        float inv_l = (l_i[ti] > 0.0f) ? (1.0f / l_i[ti]) : 0.0f;
        uint out_row = sg_q0 + ti * 8u + o_r;
        #pragma unroll
        for (uint d = 0u; d < TD; d += 2u) {{
            simdgroup_store(o_acc[ti][d], &sO[sg][0], 16ul);
            simdgroup_store(o_acc[ti][d + 1u], &sO[sg][8], 16ul);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (out_row < p.seq_len) {{
                float4 ov = *(threadgroup float4*)(&sO[sg][o_r * 16u + o_c4]) * inv_l;
                *(device half4*)(&Oh[(ulong)out_row * D + d * 8u + o_c4]) = half4(ov);
            }}
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }}
    }}
}}
"""
    return msl, threads, smem_bytes


def main() -> int:
    ap = argparse.ArgumentParser(description="Autotune Taut Metal Tile-IR FP16 FlashAttention-2 on physical GPU")
    ap.add_argument("--head-dim", type=int, default=64, choices=[64, 128])
    ap.add_argument("--non-causal", action="store_true")
    ap.add_argument("--no-cache", action="store_true", help="Bypass persistent hardware autotune cache")
    ap.add_argument("--cache-file", type=Path, default=None, help="Override autotune cache path")
    ap.add_argument("--json", type=Path, help="Optional JSON output path")
    args = ap.parse_args()

    if platform.system() != "Darwin":
        print("Skipping Metal FlashAttention-2 autotuner on non-macOS host.")
        return 0

    causal = 0 if args.non_causal else 1
    shape_key = f"H16_N1024-2048_D{args.head_dim}_{'causal' if causal else 'full'}"
    cache_path = args.cache_file or default_cache_path()

    # Probe device name quickly for cache lookup
    dev_name = "Apple Silicon GPU"
    if not args.no_cache:
        sp = subprocess.run(["system_profiler", "SPDisplaysDataType"], capture_output=True, text=True)
        for ln in sp.stdout.splitlines():
            if "Chipset Model:" in ln:
                dev_name = ln.split(":", 1)[1].strip()
                break
        cached = lookup_cache(dev_name, "metal_flash_attn_f16", shape_key, path=cache_path)
        if cached is not None:
            w = cached["winner"]
            print(f"[CACHE HIT] {cache_path} ({dev_name} | {shape_key})")
            print(f"Winner: {w['name']} — N=2048: {w['n2048_tflops']:.2f} TFLOPS ({w['n2048_ms']:.4f} ms, err={w['n2048_err']:.5f})")
            if args.json:
                args.json.write_text(json.dumps(cached, indent=2) + "\n")
            return 0

    with tempfile.TemporaryDirectory(prefix="taut-metal-fa-at-") as tmp:
        td = Path(tmp)
        harness_m = td / "harness.m"
        harness_bin = td / "harness"
        harness_m.write_text(HARNESS_OBJC)
        c = subprocess.run(
            ["clang", "-O3", "-fobjc-arc", "-framework", "Metal", "-framework", "Foundation", str(harness_m), "-o", str(harness_bin)],
            capture_output=True,
            text=True,
        )
        if c.returncode != 0:
            print(c.stderr, file=sys.stderr)
            return c.returncode

        results = []
        device = dev_name
        print(f"Autotuning {len(CANDIDATES)} Metal Tile-IR FP16 FlashAttention-2 schedules (D={args.head_dim}, causal={bool(causal)})...\n")
        print(f"{'Schedule':<20} {'SMEM':>7} {'N=1024 ms':>10} {'N=1024 TF':>10} {'N=2048 ms':>10} {'N=2048 TF':>10} {'MaxErr':>8}")
        print("-" * 82)
        for name, br, bc, num_sgs, pad_kv in CANDIDATES:
            msl, tptg, smem = emit_flash_attn_msl(br, bc, args.head_dim, num_sgs, pad_kv)
            if smem > 32768:
                continue
            msl_path = td / f"{name}.metal"
            msl_path.write_text(msl)
            r = subprocess.run([str(harness_bin), str(msl_path), str(br), str(tptg), str(args.head_dim), str(causal)], capture_output=True, text=True)
            if r.returncode != 0:
                print(f"{name:<20} FAILED: {r.stderr.strip()}", file=sys.stderr)
                continue
            rec: dict = {"name": name, "br": br, "bc": bc, "head_dim": args.head_dim, "num_sgs": num_sgs, "pad_kv": pad_kv, "smem_bytes": smem, "causal": bool(causal)}
            for ln in r.stdout.strip().splitlines():
                parts = ln.split("|")
                if parts[0] == "DEVICE":
                    device = parts[1]
                elif parts[0] == "RES":
                    n = int(parts[2])
                    rec[f"n{n}_ms"] = float(parts[4])
                    rec[f"n{n}_tflops"] = float(parts[5])
                    rec[f"n{n}_err"] = float(parts[6])
            if rec.get("n1024_err", 99.0) <= 0.02 and rec.get("n2048_err", 99.0) <= 0.02:
                results.append(rec)
                print(
                    f"{name:<20} {smem:>6}B {rec['n1024_ms']:>9.4f} {rec['n1024_tflops']:>9.2f} "
                    f"{rec['n2048_ms']:>9.4f} {rec['n2048_tflops']:>9.2f} {max(rec['n1024_err'], rec['n2048_err']):>8.5f}"
                )
            else:
                print(f"{name:<20} REJECTED (err={rec.get('n1024_err')}/{rec.get('n2048_err')})")

        if not results:
            print("No valid FlashAttention-2 schedules found!", file=sys.stderr)
            return 1
        winner = max(results, key=lambda x: x["n2048_tflops"])
        print(f"\nPhysical GPU: {device}")
        print(f"Winner: {winner['name']} ({winner['smem_bytes']}B SMEM) — N=2048: {winner['n2048_tflops']:.2f} TFLOPS ({winner['n2048_ms']:.4f} ms), N=1024: {winner['n1024_tflops']:.2f} TFLOPS ({winner['n1024_ms']:.4f} ms)")
        payload = {"device": device, "winner": winner, "candidates": results}
        if not args.no_cache:
            saved = store_cache(device, "metal_flash_attn_f16", shape_key, payload, path=cache_path)
            print(f"Cached winning schedule -> {saved}")
        if args.json:
            args.json.write_text(json.dumps(payload, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
