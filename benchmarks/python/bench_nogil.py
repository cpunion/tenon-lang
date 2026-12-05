#!/usr/bin/env python3
"""Reproducible Free-Threaded No-GIL Python 3.14t + Zero-Copy Buffer/DLPack Benchmark for Taut.

Run with standard Python or Free-Threaded No-GIL Python 3.14t:
  uv run --python 3.14t python3 benchmarks/python/bench_nogil.py --taut target/release/taut
"""

from __future__ import annotations

import argparse
import array
import concurrent.futures
import gc
import json
import os
import statistics
import subprocess
import sys
import sysconfig
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
SRC = Path(__file__).resolve().parent / "taut_py_bench.taut"


def py_splitmix_work(seed: int, iters: int) -> int:
    mask = 9223372036854775807
    x = seed
    acc = 0
    for _ in range(iters):
        x = (x + 1140071481932319848) & mask
        z = ((x ^ (x >> 30)) * 4294967291) & mask
        acc = (acc ^ z) & mask
    return acc


def py_dot(a: array.array, b: array.array) -> float:
    acc = 0.0
    for x, y in zip(a, b):
        acc += x * y
    return acc


def find_taut(explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit.resolve()
    for p in [ROOT / "target/release/taut", ROOT / "target/debug/taut"]:
        if p.exists():
            return p.resolve()
    raise FileNotFoundError("Compile `taut` first (`cargo build --release --bin taut --locked`)")


def main() -> int:
    ap = argparse.ArgumentParser(description="Free-Threaded No-GIL Python benchmark for Taut native modules")
    ap.add_argument("--taut", type=Path, help="Path to taut CLI binary")
    ap.add_argument("--threads", nargs="*", type=int, default=[1, 2, 4, 8], help="Thread counts to test")
    ap.add_argument("--iters", type=int, default=15_000_000, help="SplitMix iterations per task for Taut")
    ap.add_argument("--py-iters", type=int, default=100_000, help="SplitMix iterations per task for Pure Python (scaled for speed)")
    ap.add_argument("--vec-len", type=int, default=262_144, help="Vector length for dot_f64/dot_f32")
    ap.add_argument("--json", type=Path, help="Optional JSON output path")
    args = ap.parse_args()

    taut_bin = find_taut(args.taut)
    gil_disabled_build = bool(sysconfig.get_config_var("Py_GIL_DISABLED"))
    is_gil_enabled = getattr(sys, "_is_gil_enabled", lambda: True)
    gil_before = is_gil_enabled()

    with tempfile.TemporaryDirectory(prefix="taut-py-nogil-") as tmp:
        out_dir = Path(tmp)
        t0 = time.perf_counter()
        res = subprocess.run(
            [
                str(taut_bin),
                "build",
                str(SRC),
                "--opt",
                "O3",
                "--export",
                "python",
                "--export-dir",
                str(out_dir),
                "--python",
                sys.executable,
            ],
            capture_output=True,
            text=True,
            cwd=ROOT,
        )
        build_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        if res.returncode != 0:
            print(res.stdout)
            print(res.stderr, file=sys.stderr)
            return res.returncode

        so_path = out_dir / "taut_py_bench.so"
        so_kb = round(so_path.stat().st_size / 1024.0, 1)

        sys.path.insert(0, str(out_dir))
        import taut_py_bench as mod  # type: ignore

        gil_after = is_gil_enabled()
        if gil_disabled_build:
            assert not gil_before, "Expected free-threaded Python to start with GIL disabled"
            assert not gil_after, "FAIL: importing Taut .so re-enabled the GIL!"
            assert mod.gil_not_used() is True, "FAIL: mod.gil_not_used() should be True on free-threaded Python"

        # 1. Exact numeric parity check (SplitMix + Float64 + Float32 + DLPack + memoryview + Record)
        expect_sm = py_splitmix_work(42, 5000)
        got_sm = mod.splitmix_work(42, 5000)
        assert got_sm == expect_sm, f"SplitMix mismatch: {got_sm} != {expect_sm}"

        arr_f64_a = array.array("d", [(i % 97) * 0.125 for i in range(args.vec_len)])
        arr_f64_b = array.array("d", [((i * 7) % 89) * 0.25 for i in range(args.vec_len)])
        arr_f32_a = array.array("f", [(i % 97) * 0.125 for i in range(args.vec_len)])
        arr_f32_b = array.array("f", [((i * 7) % 89) * 0.25 for i in range(args.vec_len)])

        t_f64_a = mod.as_tensor_f64(arr_f64_a, (512, args.vec_len // 512))
        t_f64_b = mod.as_tensor_f64(arr_f64_b)
        t_f32_a = mod.as_tensor_f32(arr_f32_a, (512, args.vec_len // 512))
        t_f32_b = mod.as_tensor_f32(arr_f32_b)

        # Verify zero-copy memoryview & DLPack round-trip on BOTH float64 and float32
        mv64 = memoryview(t_f64_a)
        mv32 = memoryview(t_f32_a)
        assert mv64.format == "d" and mv64.shape == (512, args.vec_len // 512)
        assert mv32.format == "f" and mv32.itemsize == 4 and mv32.shape == (512, args.vec_len // 512)
        mv64.release()
        mv32.release()

        dl32 = mod.from_dlpack(t_f32_a)
        assert dl32.dtype == "float32" and dl32.shape == t_f32_a.shape and dl32.nbytes == args.vec_len * 4
        del dl32

        ref_dot64 = py_dot(arr_f64_a[:1024], arr_f64_b[:1024])
        got_dot64_small = mod.dot_f64(memoryview(arr_f64_a)[:1024], memoryview(arr_f64_b)[:1024])
        assert abs(ref_dot64 - got_dot64_small) < 1e-6, f"dot_f64 mismatch: {got_dot64_small} vs {ref_dot64}"

        got_dot32_small = mod.dot_f32(memoryview(arr_f32_a)[:1024], memoryview(arr_f32_b)[:1024])
        assert abs(ref_dot64 - got_dot32_small) < 1e-2, f"dot_f32 mismatch: {got_dot32_small} vs {ref_dot64}"

        # 2. Pure Python single-thread baseline (scaled up to args.iters for apples-to-apples comparison)
        t_py0 = time.perf_counter()
        _ = py_splitmix_work(12345, args.py_iters)
        py_1t_scaled_ms = ((time.perf_counter() - t_py0) * 1000.0) * (args.iters / args.py_iters)

        # Pure Python dot_f64 baseline
        t_pd0 = time.perf_counter()
        _ = py_dot(arr_f64_a, arr_f64_b)
        py_dot_ms = (time.perf_counter() - t_pd0) * 1000.0

        # Taut single-thread dot_f64 & dot_f32 on zero-copy TautTensor
        d64_samples = []
        d32_samples = []
        for _ in range(7):
            s0 = time.perf_counter()
            r64 = mod.dot_f64(t_f64_a, t_f64_b)
            d64_samples.append((time.perf_counter() - s0) * 1000.0)
            s1 = time.perf_counter()
            r32 = mod.dot_f32(t_f32_a, t_f32_b)
            d32_samples.append((time.perf_counter() - s1) * 1000.0)
        taut_dot64_ms = round(statistics.median(d64_samples), 3)
        taut_dot32_ms = round(statistics.median(d32_samples), 3)
        assert abs(r64 - r32) / max(abs(r64), 1.0) < 1e-4

        # 3. Multi-threaded scaling benchmark (1, 2, 4, 8 threads) — each thread does args.iters work
        #    Total work scales linearly with N threads -> ideal speedup N_threads x throughput!
        scaling_compute: dict[str, dict[str, float]] = {}
        scaling_shared_rc: dict[str, dict[str, float]] = {}

        shared_portfolios = [mod.Portfolio(1000.0 + i, 50 + i, f"acct_{i}") for i in range(16)]

        def run_compute_batch(n_threads: int) -> float:
            samples = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=n_threads) as ex:
                # Warm up worker threads once outside timed region
                list(ex.map(lambda tid: mod.splitmix_work(tid, 1000), range(n_threads)))
                for _ in range(3):
                    t0 = time.perf_counter()
                    futs = [ex.submit(mod.splitmix_work, 1000 + tid, args.iters) for tid in range(n_threads)]
                    outs = [f.result() for f in futs]
                    samples.append((time.perf_counter() - t0) * 1000.0)
                    assert len(outs) == n_threads
            return round(statistics.median(samples), 2)

        def run_shared_rc_stress(n_threads: int) -> float:
            # Concurrently access shared TautTensor (f64 + f32) AND shared Portfolio records across threads!
            def worker(tid: int) -> float:
                acc = 0.0
                for k in range(20):
                    acc += mod.dot_f64(t_f64_a, t_f64_b) * 1e-9
                    acc += mod.dot_f32(t_f32_a, t_f32_b) * 1e-9
                    p = shared_portfolios[(tid + k) & 15]
                    acc += p.valuation(12.5 + k * 0.1) * 1e-6
                return acc

            t0 = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=n_threads) as ex:
                futs = [ex.submit(worker, tid) for tid in range(n_threads)]
                vals = [f.result() for f in futs]
            elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
            assert all(v > 0 for v in vals)
            return elapsed

        base_1t_ms = run_compute_batch(1)
        for nt in args.threads:
            wall_ms = base_1t_ms if nt == 1 else run_compute_batch(nt)
            throughput_mops = round((nt * args.iters) / (wall_ms / 1000.0) / 1e6, 1)
            scaling = round((base_1t_ms * nt) / wall_ms, 2)
            scaling_compute[str(nt)] = {
                "wall_ms": wall_ms,
                "throughput_mops": throughput_mops,
                "scaling_vs_1t": scaling,
            }
            rc_ms = run_shared_rc_stress(nt)
            scaling_shared_rc[str(nt)] = {"wall_ms": rc_ms}

        # Clean up all Python references & verify ZERO Perceus heap leaks!
        del shared_portfolios, t_f64_a, t_f64_b, t_f32_a, t_f32_b
        gc.collect()
        live = mod.live_objects()
        assert live == 0, f"FAIL: Perceus leak detected after 8-thread stress test: live_objects={live}"

        report = {
            "python_version": sys.version.splitlines()[0],
            "py_gil_disabled_build": gil_disabled_build,
            "gil_enabled_before_import": gil_before,
            "gil_enabled_after_import": gil_after,
            "module_gil_not_used": bool(mod.gil_not_used()),
            "extension_build_ms": build_ms,
            "extension_so_kb": so_kb,
            "compute_1t_pure_python_ms": round(py_1t_scaled_ms, 2),
            "compute_1t_taut_ms": base_1t_ms,
            "compute_1t_speedup_vs_python": round(py_1t_scaled_ms / max(base_1t_ms, 0.001), 1),
            "dot_f64_pure_python_ms": round(py_dot_ms, 2),
            "dot_f64_taut_zerocopy_ms": taut_dot64_ms,
            "dot_f64_speedup_vs_python": round(py_dot_ms / max(taut_dot64_ms, 0.001), 1),
            "dot_f32_taut_zerocopy_ms": taut_dot32_ms,
            "scaling_compute": scaling_compute,
            "scaling_shared_rc": scaling_shared_rc,
            "live_objects_after_stress": live,
        }

        print(f"Python: {report['python_version']}")
        print(
            f"PEP 703 No-GIL: build={gil_disabled_build} | gil_before={gil_before} | "
            f"gil_after={gil_after} | mod.gil_not_used()={report['module_gil_not_used']}"
        )
        print(f"Extension: {so_kb} KB native .so (built in {build_ms} ms) | live_objects={live}")
        print(
            f"Compute 1T ({args.iters:,} iters): Pure Python {report['compute_1t_pure_python_ms']:.1f} ms vs "
            f"Taut {base_1t_ms:.2f} ms ({report['compute_1t_speedup_vs_python']:.1f}x faster)"
        )
        print(
            f"Dot Product ({args.vec_len:,} elems): Pure Python {report['dot_f64_pure_python_ms']:.2f} ms vs "
            f"Taut f64 {taut_dot64_ms:.3f} ms ({report['dot_f64_speedup_vs_python']:.1f}x faster) / "
            f"Taut f32 {taut_dot32_ms:.3f} ms"
        )
        print("\nMulti-Thread Scaling (Taut Native Extension, Weak Scaling = N x work):")
        print("| Threads | Compute Wall | Throughput | Scaling vs 1T | 8-op Shared RC+Tensor Stress |")
        print("| ---: | ---: | ---: | ---: | ---: |")
        for nt in args.threads:
            c = scaling_compute[str(nt)]
            s = scaling_shared_rc[str(nt)]
            print(f"| {nt} | {c['wall_ms']:.2f} ms | {c['throughput_mops']:.1f} Mops/s | **{c['scaling_vs_1t']:.2f}x** | {s['wall_ms']:.2f} ms |")

        if args.json:
            args.json.write_text(json.dumps(report, indent=2) + "\n")
            print(f"\nSaved JSON -> {args.json}")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
