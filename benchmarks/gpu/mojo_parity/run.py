#!/usr/bin/env python3
"""Reproducible Apple Silicon Metal Mojo-Parity GPU Benchmark Runner.

Compiles and executes `bench_metal_mojo_parity.m` on physical Apple Silicon Metal hardware,
measuring Taut Tile-IR GEMM FP16 TFLOPS vs Apple MPSMatrixMultiplication, plus Taut
compiler-generated RMSNorm FP32 GB/s and Q4_0 GEMV GB/s.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "bench_metal_mojo_parity.m"


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Mojo-parity Apple Metal GPU ceiling benchmark")
    ap.add_argument("--json", type=Path, help="Optional JSON output path")
    ap.add_argument("--autotune", action="store_true", help="Run physical-hardware Tile-IR GEMM & FlashAttention-2 autotuners first")
    ap.add_argument("--no-cache", action="store_true", help="Bypass persistent hardware autotune cache when --autotune is set")
    args = ap.parse_args()

    if platform.system() != "Darwin":
        print("Skipping Metal Mojo-parity benchmark on non-macOS host.")
        return 0

    if args.autotune:
        extra = ["--no-cache"] if args.no_cache else []
        for script, s_args in [
            ("autotune_metal_gemm.py", extra),
            ("autotune_metal_flash_attn.py", ["--head-dim", "64", *extra]),
            ("autotune_metal_flash_attn.py", ["--head-dim", "128", *extra]),
        ]:
            at = subprocess.run([sys.executable, str(HERE / script), *s_args], check=False)
            if at.returncode != 0:
                return at.returncode
            print()

    with tempfile.TemporaryDirectory(prefix="taut-metal-mojo-") as tmp:
        bin_path = Path(tmp) / "bench_metal_mojo_parity"
        c = subprocess.run(
            [
                "clang",
                "-O3",
                "-fobjc-arc",
                "-Wall",
                "-Wextra",
                "-framework",
                "Metal",
                "-framework",
                "MetalPerformanceShaders",
                "-framework",
                "Foundation",
                str(SRC),
                "-o",
                str(bin_path),
            ],
            capture_output=True,
            text=True,
        )
        if c.returncode != 0:
            print(c.stderr, file=sys.stderr)
            return c.returncode

        r = subprocess.run([str(bin_path)], capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stderr, file=sys.stderr)
            return r.returncode

    report: dict = {
        "device": "unknown",
        "gemm_f16": [],
        "flash_attn_f16": [],
        "flash_attn_bwd_f16": None,
        "gqa_decode_f16": None,
        "moe_swiglu_f16": None,
        "rmsnorm_f32": None,
        "q4_0_gemv": None,
    }
    for ln in r.stdout.strip().splitlines():
        parts = ln.split("|")
        tag = parts[0]
        if tag == "DEVICE":
            report["device"] = parts[1]
        elif tag == "GEMM_F16":
            report["gemm_f16"].append(
                {
                    "n": int(parts[1]),
                    "taut_ms": float(parts[2]),
                    "taut_tflops": float(parts[3]),
                    "mps_ms": float(parts[4]),
                    "mps_tflops": float(parts[5]),
                    "pct_of_mps": float(parts[6]),
                    "max_err": float(parts[7]),
                }
            )
        elif tag == "FLASH_ATTN_F16":
            report["flash_attn_f16"].append(
                {
                    "shape": parts[1],
                    "ms": float(parts[2]),
                    "tflops": float(parts[3]),
                    "max_err": float(parts[4]),
                }
            )
        elif tag == "FLASH_ATTN_BWD_F16":
            report["flash_attn_bwd_f16"] = {
                "shape": parts[1],
                "ms": float(parts[2]),
                "tflops": float(parts[3]),
                "max_err": float(parts[4]),
            }
        elif tag == "GQA_DECODE_F16":
            report["gqa_decode_f16"] = {
                "shape": parts[1],
                "ms": float(parts[2]),
                "gbps": float(parts[3]),
                "max_err": float(parts[4]),
            }
        elif tag == "MOE_SWIGLU_F16":
            report["moe_swiglu_f16"] = {
                "shape": parts[1],
                "ms": float(parts[2]),
                "gbps": float(parts[3]),
                "max_err": float(parts[4]),
            }
        elif tag == "RMSNORM_F32":
            report["rmsnorm_f32"] = {
                "shape": parts[1],
                "ms": float(parts[2]),
                "gbps": float(parts[3]),
                "max_err": float(parts[4]),
            }
        elif tag == "Q4_0_GEMV":
            report["q4_0_gemv"] = {
                "shape": parts[1],
                "ms": float(parts[2]),
                "gbps": float(parts[3]),
            }

    print(f"Physical GPU Device: {report['device']}\n")
    print("| Kernel | Shape | Taut Tile-IR | Baseline / Ref | Throughput | Efficiency / Parity |")
    print("| --- | --- | ---: | ---: | ---: | ---: |")
    for g in report["gemm_f16"]:
        print(
            f"| FP16 `simdgroup_float8x8` Tile-IR Autotuned GEMM (`tile_gemm_f16_generated.h`) | `{g['n']}x{g['n']}x{g['n']}` | "
            f"`{g['taut_ms']:.4f} ms` | MPS `{g['mps_ms']:.4f} ms` | "
            f"**`{g['taut_tflops']:.2f} TFLOPS`** (MPS `{g['mps_tflops']:.2f}`) | **`{g['pct_of_mps']:.1f}%` of MPS** (err `{g['max_err']:.4f}`) |"
        )
    for fa in report["flash_attn_f16"]:
        print(
            f"| FP16 Causal FlashAttention-2 (`tile_flash_attn_generated.h`) | `{fa['shape']}` | "
            f"`{fa['ms']:.4f} ms` | FP64 CPU ref | "
            f"**`{fa['tflops']:.2f} TFLOPS`** | exact err `{fa['max_err']:.5f}` |"
        )
    if report["flash_attn_bwd_f16"]:
        fb = report["flash_attn_bwd_f16"]
        print(
            f"| FP16 Causal FlashAttention-2 Backward `dQ/dK/dV` (`tile_flash_attn_bwd_generated.h`) | `{fb['shape']}` | "
            f"`{fb['ms']:.4f} ms` | FP64 CPU exact grad | "
            f"**`{fb['tflops']:.2f} TFLOPS`** | zero-atomic err `{fb['max_err']:.5f}` |"
        )
    if report["gqa_decode_f16"]:
        gq = report["gqa_decode_f16"]
        print(
            f"| FP16 GQA KV-Cache FlashDecoding (`tile_gqa_decode_generated.h`) | `{gq['shape']}` | "
            f"`{gq['ms']:.4f} ms` | FP64 CPU ref | "
            f"**`{gq['gbps']:.1f} GB/s`** | err `{gq['max_err']:.5f}` |"
        )
    if report["moe_swiglu_f16"]:
        mo = report["moe_swiglu_f16"]
        print(
            f"| FP16 Fused SwiGLU + Sparse MoE Top-K (`tile_moe_swiglu_generated.h`) | `{mo['shape']}` | "
            f"`{mo['ms']:.4f} ms` | FP64 CPU ref | "
            f"**`{mo['gbps']:.1f} GB/s`** | err `{mo['max_err']:.5f}` |"
        )
    if report["rmsnorm_f32"]:
        rm = report["rmsnorm_f32"]
        print(
            f"| Fused FP32 `float4` RMSNorm (`tile_rmsnorm_generated.h`) | `{rm['shape']}` | "
            f"`{rm['ms']:.4f} ms` | FP64 CPU ref | **`{rm['gbps']:.1f} GB/s`** | err `{rm['max_err']:.6f}` |"
        )
    if report["q4_0_gemv"]:
        q4 = report["q4_0_gemv"]
        print(
            f"| Quantized `Q4_0` GEMV (`tile_q4_0_gemv_generated.h`) | `{q4['shape']}` | "
            f"`{q4['ms']:.4f} ms` | Memory-BW ceiling | **`{q4['gbps']:.1f} GB/s`** | finite verified |"
        )

    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n")
        print(f"\nSaved JSON -> {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
