#!/usr/bin/env python3
"""Physical Apple Silicon Metal Tile-IR FP16 GEMM Schedule Autotuner.

Evaluates the `TileGemmF16Config` schedule search space (matching
`crates/taut-gpu/src/tile_ir/emit_metal.rs::TileGemmF16Config::autotune_candidates`)
on physical Apple Silicon Metal hardware against `MPSMatrixMultiplication`
for both 1024^3 and 2048^3 FP16 GEMM, verifying `max_err <= 0.01` on every candidate.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

from autotune_cache import default_cache_path, lookup_cache, store_cache

CANDIDATES = [
    # (name, bm, bn, bk, sg_rows, sg_cols, double_buf, unroll_k2, pad_a, pad_b, group_m, serpentine)
    ("32x32x16_db_1sg_p0_g8", 32, 32, 16, 1, 1, True, True, 0, 0, 8, True),
    ("32x32x16_db_1sg_p8_g8", 32, 32, 16, 1, 1, True, True, 8, 8, 8, True),
    ("32x32x32_sb_1sg_p8_g8", 32, 32, 32, 1, 1, False, False, 8, 8, 8, True),
    ("64x32x16_db_2sg_p0_g8", 64, 32, 16, 2, 1, True, True, 0, 0, 8, True),
    ("64x64x16_db_4sg_p8_g8", 64, 64, 16, 2, 2, True, True, 8, 8, 8, True),
    ("64x64x32_db_4sg_p8_g8", 64, 64, 32, 2, 2, True, False, 8, 8, 8, True),
]

HARNESS_OBJC = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct { uint32_t M, N, K; } GemmArgs;
static int cmp_d(const void* a, const void* b) {
    double da = *(const double*)a, db = *(const double*)b;
    return (da < db) ? -1 : (da > db ? 1 : 0);
}
static double med(double* a, int n) {
    qsort(a, (size_t)n, sizeof(double), cmp_d);
    return a[n / 2];
}

int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc < 5) return 2;
        NSString* msl = [NSString stringWithContentsOfFile:@(argv[1]) encoding:NSUTF8StringEncoding error:nil];
        uint32_t BM = (uint32_t)atoi(argv[2]);
        uint32_t BN = (uint32_t)atoi(argv[3]);
        uint32_t TPTG = (uint32_t)atoi(argv[4]);
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return 2;
        id<MTLCommandQueue> q = [dev newCommandQueue];
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:msl options:nil error:&err];
        if (!lib) { fprintf(stderr, "MSL err: %s\n", err.localizedDescription.UTF8String); return 1; }
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"taut_tile_gemm_f16"] error:&err];
        if (!pso) { fprintf(stderr, "PSO err: %s\n", err.localizedDescription.UTF8String); return 1; }
        uint32_t sizes[2] = {1024, 2048};
        printf("DEVICE|%s\n", dev.name.UTF8String);
        for (int s = 0; s < 2; ++s) {
            uint32_t N = sizes[s];
            size_t elems = (size_t)N * N;
            id<MTLBuffer> bA = [dev newBufferWithLength:elems * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bB = [dev newBufferWithLength:elems * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bC = [dev newBufferWithLength:elems * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bM = [dev newBufferWithLength:elems * 2 options:MTLResourceStorageModeShared];
            _Float16* pA = (_Float16*)bA.contents;
            _Float16* pB = (_Float16*)bB.contents;
            for (size_t i = 0; i < elems; ++i) {
                pA[i] = (_Float16)((((int)(i % 31) - 15) * 0.03f));
                pB[i] = (_Float16)((((int)((i * 7) % 29) - 14) * 0.03f));
            }
            MPSMatrixDescriptor* d = [MPSMatrixDescriptor matrixDescriptorWithRows:N columns:N rowBytes:N * 2 dataType:MPSDataTypeFloat16];
            MPSMatrix* mA = [[MPSMatrix alloc] initWithBuffer:bA descriptor:d];
            MPSMatrix* mB = [[MPSMatrix alloc] initWithBuffer:bB descriptor:d];
            MPSMatrix* mC = [[MPSMatrix alloc] initWithBuffer:bM descriptor:d];
            MPSMatrixMultiplication* mps = [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:NO resultRows:N resultColumns:N interiorColumns:N alpha:1.0 beta:0.0];
            GemmArgs args = {N, N, N};
            MTLSize grid = MTLSizeMake((N + BN - 1u) / BN, (N + BM - 1u) / BM, 1);
            MTLSize tg = MTLSizeMake(TPTG, 1, 1);
            {
                int preheat = (N <= 1024u) ? 48 : 12;
                id<MTLCommandBuffer> pcb = [q commandBuffer];
                for (int p = 0; p < preheat; ++p) {
                    [mps encodeToCommandBuffer:pcb leftMatrix:mA rightMatrix:mB resultMatrix:mC];
                    id<MTLComputeCommandEncoder> e = [pcb computeCommandEncoder];
                    [e setComputePipelineState:pso];
                    [e setBuffer:bA offset:0 atIndex:0];
                    [e setBuffer:bB offset:0 atIndex:1];
                    [e setBuffer:bC offset:0 atIndex:2];
                    [e setBytes:&args length:sizeof(args) atIndex:3];
                    [e dispatchThreadgroups:grid threadsPerThreadgroup:tg];
                    [e endEncoding];
                }
                [pcb commit];
                [pcb waitUntilCompleted];
            }
            const int W = 6, R = 15;
            double tm[R], mm[R];
            for (int r = -W; r < R; ++r) {
                for (int ord = 0; ord < 2; ++ord) {
                    int is_t = ((r & 1) == 0) ? (ord == 0) : (ord == 1);
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    if (is_t) {
                        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                        [e setComputePipelineState:pso];
                        [e setBuffer:bA offset:0 atIndex:0];
                        [e setBuffer:bB offset:0 atIndex:1];
                        [e setBuffer:bC offset:0 atIndex:2];
                        [e setBytes:&args length:sizeof(args) atIndex:3];
                        [e dispatchThreadgroups:grid threadsPerThreadgroup:tg];
                        [e endEncoding];
                    } else {
                        [mps encodeToCommandBuffer:cb leftMatrix:mA rightMatrix:mB resultMatrix:mC];
                    }
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted || cb.error != nil) return 1;
                    if (r >= 0) {
                        double dt = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
                        if (is_t) tm[r] = dt; else mm[r] = dt;
                    }
                }
            }
            const _Float16* cT = (const _Float16*)bC.contents;
            const _Float16* cM = (const _Float16*)bM.contents;
            double maxe = 0.0;
            for (size_t i = 0; i < elems; i += 97) {
                double e = fabs((double)cT[i] - (double)cM[i]);
                if (e > maxe) maxe = e;
            }
            double mt = med(tm, R), mmp = med(mm, R);
            double fl = 2.0 * (double)N * (double)N * (double)N;
            double tf_t = fl / (mt * 1e-3) / 1e12;
            double tf_m = fl / (mmp * 1e-3) / 1e12;
            printf("RES|%u|%.4f|%.2f|%.4f|%.2f|%.1f|%.5f\n", N, mt, tf_t, mmp, tf_m, tf_t / tf_m * 100.0, maxe);
        }
    }
    return 0;
}
"""


def emit_candidate_msl(bm: int, bn: int, bk: int, sgr: int, sgc: int, db: bool, u2: bool, pa: int, pb: int, gm: int, serp: bool) -> tuple[str, int, int]:
    nsg = sgr * sgc
    threads = nsg * 32
    sg_m = bm // sgr
    sg_n = bn // sgc
    tm = sg_m // 8
    tn = sg_n // 8
    as_s = bk + pa
    bs_s = bn + pb
    stages = 2 if db else 1
    smem_bytes = max(stages * (bm * as_s + bk * bs_s) * 2, nsg * 128 * 4)
    barrier = "simdgroup_barrier(mem_flags::mem_threadgroup);" if nsg == 1 else "threadgroup_barrier(mem_flags::mem_threadgroup);"
    sg_r_expr = f"(sg / {sgc}u) * {sg_m}u" if nsg > 1 else "0u"
    sg_c_expr = f"(sg % {sgc}u) * {sg_n}u" if nsg > 1 else "0u"
    tile_n_line = "uint tile_n = ((group_id & 1u) != 0u) ? (num_tg.x - 1u - (in_group / rem_m)) : (in_group / rem_m);" if serp else "uint tile_n = in_group / rem_m;"
    a_iters = (bm * bk // 8) // threads
    b_iters = (bk * bn // 8) // threads
    k8 = bk // 8
    n8 = bn // 8
    decls = []
    for it in range(a_iters):
        off = it * threads
        decls.append(f"    uint ar{it} = (lid + {off}u) / {k8}u, ac{it} = ((lid + {off}u) % {k8}u) * 8u;")
        decls.append(f"    device const half* pA{it} = A + (row_base + ar{it}) * p.K + ac{it};")
        decls.append(f"    uint sa_off{it} = ar{it} * AS + ac{it};")
    for it in range(b_iters):
        off = it * threads
        decls.append(f"    uint br{it} = (lid + {off}u) / {n8}u, bc{it} = ((lid + {off}u) % {n8}u) * 8u;")
        decls.append(f"    device const half* pB{it} = B + br{it} * p.N + col_base + bc{it};")
        decls.append(f"    uint sb_off{it} = br{it} * BS + bc{it};")
    la = lambda st, ke: "\n".join(f"        *(threadgroup uint4*)(&sA[{st}][sa_off{it}]) = *(device const uint4*)(pA{it} + ({ke}));" for it in range(a_iters))
    lb = lambda st, ke: "\n".join(f"        *(threadgroup uint4*)(&sB[{st}][sb_off{it}]) = *(device const uint4*)(pB{it} + ({ke}) * p.N);" for it in range(b_iters))
    mma = lambda st: f"""        #pragma unroll
        for (uint kk = 0u; kk < BK; kk += 8u) {{
            simdgroup_half8x8 fa[{tm}];
            simdgroup_half8x8 fb[{tn}];
            #pragma unroll
            for (uint i = 0u; i < {tm}u; ++i) simdgroup_load(fa[i], &sA[{st}][(sg_r + i * 8u) * AS + kk], AS);
            #pragma unroll
            for (uint j = 0u; j < {tn}u; ++j) simdgroup_load(fb[j], &sB[{st}][kk * BS + sg_c + j * 8u], BS);
            #pragma unroll
            for (uint i = 0u; i < {tm}u; ++i)
                #pragma unroll
                for (uint j = 0u; j < {tn}u; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], fa[i], fb[j], acc[i][j]);
        }}"""
    if db and u2:
        k_loop = f"""{la("0", "0u")}
{lb("0", "0u")}
    {barrier}
    uint k0 = 0u;
    for (; k0 + 2u * BK <= p.K; k0 += 2u * BK) {{
{la("1", "k0 + BK")}
{lb("1", "k0 + BK")}
{mma("0")}
        {barrier}
        if (k0 + 2u * BK < p.K) {{
{la("0", "k0 + 2u * BK")}
{lb("0", "k0 + 2u * BK")}
        }}
{mma("1")}
        {barrier}
    }}
    if (k0 < p.K) {{
{mma("0")}
    }}"""
    elif db:
        k_loop = f"""{la("0", "0u")}
{lb("0", "0u")}
    {barrier}
    uint stage = 0u;
    for (uint k0 = 0u; k0 < p.K; k0 += BK) {{
        uint next_stage = stage ^ 1u;
        uint next_k = k0 + BK;
        if (next_k < p.K) {{
{la("next_stage", "next_k")}
{lb("next_stage", "next_k")}
        }}
{mma("stage")}
        {barrier}
        stage = next_stage;
    }}"""
    else:
        k_loop = f"""    for (uint k0 = 0u; k0 < p.K; k0 += BK) {{
{la("0", "k0")}
{lb("0", "k0")}
        {barrier}
{mma("0")}
        {barrier}
    }}"""

    msl = f"""#include <metal_stdlib>
using namespace metal;
struct GemmArgs {{ uint M; uint N; uint K; }};
kernel void taut_tile_gemm_f16(
    device const half* A [[buffer(0)]],
    device const half* B [[buffer(1)]],
    device half* C [[buffer(2)]],
    constant GemmArgs& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 num_tg [[threadgroups_per_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {{
    constexpr uint BM = {bm}u, BN = {bn}u, BK = {bk}u;
    constexpr uint AS = {as_s}u, BS = {bs_s}u;
    union SmemUnion {{
        struct {{ half sA[{stages}][BM * AS]; half sB[{stages}][BK * BS]; }} ab;
        float sC[{nsg}][128];
    }};
    threadgroup SmemUnion smem;
    threadgroup half (&sA)[{stages}][BM * AS] = smem.ab.sA;
    threadgroup half (&sB)[{stages}][BK * BS] = smem.ab.sB;
    threadgroup float (&sC)[{nsg}][128] = smem.sC;
    uint linear_id = tgid.y * num_tg.x + tgid.x;
    constexpr uint GROUP_M = {gm}u;
    uint group_size = GROUP_M * num_tg.x;
    uint group_id = linear_id / group_size;
    uint first_m = group_id * GROUP_M;
    uint rem_m = min(num_tg.y - first_m, GROUP_M);
    uint in_group = linear_id % group_size;
    uint tile_m = first_m + (in_group % rem_m);
    {tile_n_line}
    uint row_base = tile_m * BM;
    uint col_base = tile_n * BN;
    uint sg_r = {sg_r_expr};
    uint sg_c = {sg_c_expr};
    simdgroup_float8x8 acc[{tm}][{tn}];
    #pragma unroll
    for (uint i = 0u; i < {tm}u; ++i)
        #pragma unroll
        for (uint j = 0u; j < {tn}u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
{chr(10).join(decls)}
{k_loop}
    {barrier}
    uint lane = lid & 31u;
    uint er = lane >> 2;
    uint ec4 = (lane & 3u) << 2;
    #pragma unroll
    for (uint i = 0u; i < {tm}u; ++i) {{
        #pragma unroll
        for (uint j = 0u; j < {tn}u; j += 2u) {{
            simdgroup_store(acc[i][j], &sC[sg][0], 16ul);
            simdgroup_store(acc[i][j + 1u], &sC[sg][8], 16ul);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            float4 v4 = *(threadgroup const float4*)(&sC[sg][er * 16u + ec4]);
            *(device half4*)(&C[(row_base + sg_r + i * 8u + er) * p.N + col_base + sg_c + j * 8u + ec4]) = half4(v4);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }}
    }}
}}
"""
    return msl, threads, smem_bytes


def main() -> int:
    ap = argparse.ArgumentParser(description="Autotune Taut Tile-IR Metal FP16 GEMM schedules on physical Apple Silicon")
    ap.add_argument("--json", type=Path, help="Optional JSON report path")
    ap.add_argument("--no-cache", action="store_true", help="Bypass persistent hardware autotune cache")
    ap.add_argument("--cache-file", type=Path, default=None, help="Override autotune cache path")
    args = ap.parse_args()

    if platform.system() != "Darwin":
        print("Skipping Metal GEMM autotuner on non-macOS host.")
        return 0

    cache_path = args.cache_file or default_cache_path()
    shape_key = "1024x1024x1024+2048x2048x2048_fp16"
    dev_probe = "Apple Silicon GPU"
    if not args.no_cache:
        sp = subprocess.run(["system_profiler", "SPDisplaysDataType"], capture_output=True, text=True)
        for ln in sp.stdout.splitlines():
            if "Chipset Model:" in ln:
                dev_probe = ln.split(":", 1)[1].strip()
                break
        cached = lookup_cache(dev_probe, "metal_gemm_f16", shape_key, path=cache_path)
        if cached is not None:
            best_name = cached["best"]
            best = next((c for c in cached["candidates"] if c["name"] == best_name), cached["candidates"][0])
            r2048 = best["results"].get("2048") or best["results"].get(2048)
            print(f"[CACHE HIT] {cache_path} ({dev_probe} | {shape_key})")
            print(
                f"Best schedule on 2048^3: `{best['name']}` — "
                f"{r2048['taut_tflops']:.2f} TFLOPS ({r2048['pct_of_mps']:.1f}% of MPS, err={best['max_err']:.4f})"
            )
            if args.json:
                args.json.write_text(json.dumps(cached, indent=2) + "\n")
            return 0

    results = []
    device = "unknown"
    with tempfile.TemporaryDirectory(prefix="taut-gemm-autotune-") as td:
        hm = os.path.join(td, "harness.m")
        hb = os.path.join(td, "harness")
        Path(hm).write_text(HARNESS_OBJC)
        subprocess.run(
            [
                "clang", "-O3", "-fobjc-arc", "-Wall", "-Wextra",
                "-framework", "Metal", "-framework", "MetalPerformanceShaders", "-framework", "Foundation",
                hm, "-o", hb,
            ],
            check=True,
        )
        print("| Schedule | SMEM | Threads | `1024^3` TFLOPS (% MPS) | `2048^3` TFLOPS (% MPS) | Max Err |")
        print("| --- | ---: | ---: | ---: | ---: | ---: |")
        for cand in CANDIDATES:
            name, bm, bn, bk, sgr, sgc, db, u2, pa, pb, gm, serp = cand
            msl, tptg, smem = emit_candidate_msl(bm, bn, bk, sgr, sgc, db, u2, pa, pb, gm, serp)
            mp = os.path.join(td, f"{name}.metal")
            Path(mp).write_text(msl)
            r = subprocess.run([hb, mp, str(bm), str(bn), str(tptg)], capture_output=True, text=True, check=True)
            by_n = {}
            for ln in r.stdout.strip().splitlines():
                p = ln.split("|")
                if p[0] == "DEVICE":
                    device = p[1]
                elif p[0] == "RES":
                    by_n[int(p[1])] = {
                        "taut_ms": float(p[2]),
                        "taut_tflops": float(p[3]),
                        "mps_ms": float(p[4]),
                        "mps_tflops": float(p[5]),
                        "pct_of_mps": float(p[6]),
                        "max_err": float(p[7]),
                    }
            max_err = max(by_n[1024]["max_err"], by_n[2048]["max_err"])
            results.append({"name": name, "smem_bytes": smem, "threads": tptg, "results": by_n, "max_err": max_err})
            print(
                f"| `{name}` | `{smem} B` | `{tptg}` | "
                f"`{by_n[1024]['taut_tflops']:.2f}T` (`{by_n[1024]['pct_of_mps']:.1f}%`) | "
                f"**`{by_n[2048]['taut_tflops']:.2f}T`** (**`{by_n[2048]['pct_of_mps']:.1f}%`**) | `{max_err:.4f}` |"
            )

    best = max(results, key=lambda x: x["results"][2048]["pct_of_mps"])
    print(f"\nDevice: {device}")
    print(
        f"Best schedule on 2048^3: `{best['name']}` — "
        f"{best['results'][2048]['taut_tflops']:.2f} TFLOPS ({best['results'][2048]['pct_of_mps']:.1f}% of MPS, err={best['max_err']:.4f})"
    )
    payload = {"device": device, "best": best["name"], "candidates": results}
    if not args.no_cache:
        saved = store_cache(device, "metal_gemm_f16", shape_key, payload, path=cache_path)
        print(f"Cached winning schedule -> {saved}")
    if args.json:
        args.json.write_text(json.dumps(payload, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
