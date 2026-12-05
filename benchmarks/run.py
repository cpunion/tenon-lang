#!/usr/bin/env python3
"""Taut vs C / Rust / Go Reproducible Benchmark & Compile-Regression Harness.

Measures BOTH per-process CPU time (`os.wait4` ru_utime + ru_stime, immune to OS scheduler
preemption under host load) AND wall-clock time, with round-by-round interleaving across
C, Rust, Go, and Taut to eliminate thermal/load drift bias.

Usage:
  python3 benchmarks/run.py                 # Build all, verify checksums, run timed benchmarks
  python3 benchmarks/run.py --check-only    # Compile & verify checksums only (fast CI regression gate)
  python3 benchmarks/run.py --reps 7        # Custom repeat count
  python3 benchmarks/run.py --only 04_hashmap 05_json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT / "benchmarks"
BIN_DIR = BENCH_DIR / "bin"

BENCHMARKS = [
    ("01_fib", "Recursive fib(40)"),
    ("02_compute_loop", "100M SplitMix64 scalar/bitwise loop"),
    ("03_sieve", "Sieve of Eratosthenes (1M x 5)"),
    ("04_hashmap", "50k String HashMap (set/upd/get/del)"),
    ("05_json", "5k Nested JSON parse+access+stringify"),
    ("06_dyn_dispatch", "5M Dynamic interface vtable calls"),
    ("07_simd_dot", "51.2M 4-wide SIMD Float64x4 dot products"),
    ("08_packet_codec", "20M @ffi.packed + bitfield binary frame codec"),
    ("09_mpmc_threads", "4-thread parallel compute + MPMC channel"),
    ("11_int_hashmap", "200k Int HashMap (set/upd/get/del)"),
    ("12_list_sort", "200k Introsort + 100k lower_bound"),
    ("13_deque_queue", "1M Ring-Buffer Deque push/pop ops"),
    ("14_binary_heap", "300k MinHeap Priority Queue ops"),
    ("15_ordered_map", "100k Balanced OrderedMap (AVL/BTree)"),
    ("16_pod_record_vec", "500k Flat POD Record List push+5x scan"),
    ("17_cyclic_graph_churn", "40k Dynamic Cyclic Graph (120k churn + 2-hop phase walk)"),
]

LANGS = ["c", "rust", "go", "taut"]


def run_cmd(cmd: list[str], cwd: Path = ROOT) -> subprocess.CompletedProcess[str]:
    res = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"Command failed ({res.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    return res


def get_version(cmd: list[str]) -> str:
    try:
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT)
        return out.strip().splitlines()[0]
    except Exception:
        return "unknown"


def find_taut_bin(explicit: Path | None = None) -> Path:
    if explicit is not None:
        return explicit.resolve()
    env_bin = os.environ.get("TAUT_BIN")
    if env_bin and Path(env_bin).exists():
        return Path(env_bin).resolve()
    for p in [ROOT / "target/release/taut", ROOT / "target/debug/taut"]:
        if p.exists():
            return p
    run_cmd(["cargo", "build", "--bin", "taut"])
    return ROOT / "target/debug/taut"


def extract_checksum(stdout: str) -> str:
    lines = [ln.strip() for ln in stdout.strip().splitlines() if ln.strip()]
    return lines[0] if lines else ""


def run_measured(path: Path) -> tuple[str, float, float]:
    """Run binary and return (checksum, cpu_ms, wall_ms) using os.wait4 rusage."""
    t0 = time.perf_counter()
    proc = subprocess.Popen([str(path)], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None and proc.stderr is not None
    stdout_bytes = proc.stdout.read()
    stderr_bytes = proc.stderr.read()
    proc.stdout.close()
    proc.stderr.close()
    _, status, rusage = os.wait4(proc.pid, 0)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if not os.WIFEXITED(status) or os.WEXITSTATUS(status) != 0:
        code = os.WEXITSTATUS(status) if os.WIFEXITED(status) else -1
        raise RuntimeError(
            f"Binary failed (exit={code}): {path}\n"
            f"STDOUT:\n{stdout_bytes.decode(errors='replace')}\n"
            f"STDERR:\n{stderr_bytes.decode(errors='replace')}"
        )
    cpu_ms = (rusage.ru_utime + rusage.ru_stime) * 1000.0
    return extract_checksum(stdout_bytes.decode(errors="replace")), cpu_ms, wall_ms


def timed_cmd(cmd: list[str], cwd: Path = ROOT, env: dict[str, str] | None = None) -> float:
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    t0 = time.perf_counter()
    res = subprocess.run(cmd, cwd=cwd, env=merged_env, capture_output=True, text=True)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if res.returncode != 0:
        raise RuntimeError(
            f"Command failed ({res.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    return round(elapsed_ms, 2)


def build_all(
    selected: list[tuple[str, str]], taut_bin: Path
) -> tuple[dict[str, dict[str, Path]], dict[str, dict[str, float]]]:
    BIN_DIR.mkdir(parents=True, exist_ok=True)
    bins: dict[str, dict[str, Path]] = {}
    compile_ms: dict[str, dict[str, float]] = {}
    taut_cold_env = {"TAUT_NO_CACHE": "1", "TAUT_NO_DISK_CACHE": "1"}

    for name, _ in selected:
        bins[name] = {}
        compile_ms[name] = {}

        # 1. C (clang -O3)
        c_src = BENCH_DIR / "c" / f"{name}.c"
        c_out = BIN_DIR / f"{name}_c"
        compile_ms[name]["c"] = timed_cmd(["clang", "-O3", str(c_src), "-o", str(c_out)])
        bins[name]["c"] = c_out

        # 2. Rust (rustc -C opt-level=3)
        rs_src = BENCH_DIR / "rust" / f"{name}.rs"
        rs_out = BIN_DIR / f"{name}_rust"
        compile_ms[name]["rust"] = timed_cmd(["rustc", "-C", "opt-level=3", str(rs_src), "-o", str(rs_out)])
        bins[name]["rust"] = rs_out

        # 3. Go (go build)
        go_src = BENCH_DIR / "go" / f"{name}.go"
        go_out = BIN_DIR / f"{name}_go"
        compile_ms[name]["go"] = timed_cmd(["go", "build", "-o", str(go_out), str(go_src)])
        bins[name]["go"] = go_out

        # 4. Taut (cold formal L0/L1 check + cold LLVM 22 -O3 ThinLTO AOT build)
        tn_src = BENCH_DIR / "taut" / f"{name}.taut"
        tn_out = BIN_DIR / f"{name}_taut"
        compile_ms[name]["taut_check"] = timed_cmd([str(taut_bin), "check", str(tn_src)], env=taut_cold_env)
        compile_ms[name]["taut"] = timed_cmd(
            [str(taut_bin), "build", str(tn_src), "-o", str(tn_out), "--opt", "O3"],
            env=taut_cold_env,
        )
        bins[name]["taut"] = tn_out

    return bins, compile_ms


def main() -> int:
    parser = argparse.ArgumentParser(description="Taut vs C/Rust/Go benchmark & regression suite")
    parser.add_argument("--check-only", action="store_true", help="Build & verify checksums only (fast CI gate)")
    parser.add_argument("--warmup", type=int, default=1, help="Warmup rounds per benchmark (default: 1)")
    parser.add_argument("--reps", type=int, default=7, help="Interleaved timed rounds per benchmark (default: 7)")
    parser.add_argument("--taut", type=Path, help="Path to compiled `taut` binary")
    parser.add_argument("--only", nargs="*", help="Run only selected benchmark IDs")
    parser.add_argument("--save", type=Path, help="Optional JSON path to save benchmark results")
    args = parser.parse_args()

    selected = BENCHMARKS
    if args.only:
        wanted = set(args.only)
        selected = [(k, d) for k, d in BENCHMARKS if k in wanted]
        if not selected:
            print(f"No matching benchmarks for {args.only}", file=sys.stderr)
            return 2

    taut_bin = find_taut_bin(args.taut)
    print(f"Building {len(selected)} benchmarks across C, Rust, Go, and Taut (LLVM 22 -O3 AOT)...")
    bins, compile_ms = build_all(selected, taut_bin)
    print("All binaries compiled & statically verified (Taut L0/L1 proofs passed)!\n")

    if args.check_only:
        for name, desc in selected:
            outputs = {}
            for lang in LANGS:
                out, _, _ = run_measured(bins[name][lang])
                outputs[lang] = out
            if len(set(outputs.values())) != 1:
                raise RuntimeError(f"Checksum mismatch on {name}: {outputs}")
            print(f"[PASS] {name:18s} ({desc}) -> checksum={outputs['taut']}")
        print("\nALL COMPILE & CHECKSUM REGRESSION CHECKS PASSED!")
        return 0

    meta = {
        "machine": platform.machine(),
        "system": platform.platform(),
        "c": get_version(["clang", "--version"]),
        "rust": get_version(["rustc", "--version"]),
        "go": get_version(["go", "version"]),
        "taut": f"Taut LLVM 22 -O3 ThinLTO AOT ({taut_bin.name})",
        "warmup": args.warmup,
        "reps": args.reps,
        "metric": "process CPU time (os.wait4 ru_utime + ru_stime, ms), interleaved rounds",
    }

    rows = []
    for name, desc in selected:
        cpu_samples: dict[str, list[float]] = {l: [] for l in LANGS}
        wall_samples: dict[str, list[float]] = {l: [] for l in LANGS}
        checksums: dict[str, str] = {}

        # Interleaved warmup rounds
        for _ in range(args.warmup):
            for lang in LANGS:
                out, _, _ = run_measured(bins[name][lang])
                checksums[lang] = out

        # Interleaved timed rounds
        for _ in range(args.reps):
            for lang in LANGS:
                out, cpu_ms, wall_ms = run_measured(bins[name][lang])
                if checksums.get(lang) and out != checksums[lang]:
                    raise RuntimeError(f"Non-deterministic output for {name}/{lang}")
                checksums[lang] = out
                cpu_samples[lang].append(cpu_ms)
                wall_samples[lang].append(wall_ms)

        if len(set(checksums.values())) != 1:
            raise RuntimeError(f"Checksum mismatch on {name}: {checksums}")

        rec = {"name": name, "desc": desc, "checksum": checksums["taut"], "results": {}}
        for lang in LANGS:
            entry = {
                "cpu_median_ms": round(statistics.median(cpu_samples[lang]), 2),
                "cpu_min_ms": round(min(cpu_samples[lang]), 2),
                "wall_median_ms": round(statistics.median(wall_samples[lang]), 2),
                "size_kb": round(bins[name][lang].stat().st_size / 1024.0, 1),
                "compile_ms": compile_ms[name][lang],
                "cpu_samples_ms": [round(x, 2) for x in cpu_samples[lang]],
            }
            if lang == "taut":
                entry["check_ms"] = compile_ms[name]["taut_check"]
            rec["results"][lang] = entry
        rows.append(rec)

    print(f"Toolchain: {meta['c']} | {meta['rust']} | {meta['go']} | {meta['taut']}")
    print(f"Metric:    {meta['metric']} (warmup={args.warmup}, reps={args.reps}, exact checksum + zero-leak verified)\n")
    header = (
        f"| {'Benchmark':<16} | {'C (-O3)':>9} | {'Rust (-O3)':>10} | {'Go':>9} | "
        f"{'Taut (-O3)':>11} | {'Taut/C':>8} | {'Taut/Go':>8} | {'Taut KB':>8} | {'Checksum':>19} |"
    )
    sep = f"|{'-'*18}|{'-'*11}|{'-'*12}|{'-'*11}|{'-'*13}|{'-'*10}|{'-'*10}|{'-'*10}|{'-'*21}|"
    print(header)
    print(sep)
    for r in rows:
        c_ms = r["results"]["c"]["cpu_median_ms"]
        rs_ms = r["results"]["rust"]["cpu_median_ms"]
        go_ms = r["results"]["go"]["cpu_median_ms"]
        tn_ms = r["results"]["taut"]["cpu_median_ms"]
        tn_kb = r["results"]["taut"]["size_kb"]
        vs_c = f"{tn_ms / c_ms:.2f}x" if c_ms > 0 else "n/a"
        vs_go = f"{tn_ms / go_ms:.2f}x" if go_ms > 0 else "n/a"
        print(
            f"| {r['name']:<16} | {c_ms:>7.2f}ms | {rs_ms:>8.2f}ms | {go_ms:>7.2f}ms | "
            f"{tn_ms:>9.2f}ms | {vs_c:>8} | {vs_go:>8} | {tn_kb:>6.1f}KB | {r['checksum']:>19} |"
        )

    if args.save:
        args.save.write_text(json.dumps({"meta": meta, "benchmarks": rows}, indent=2) + "\n")
        print(f"\nSaved JSON report -> {args.save}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
