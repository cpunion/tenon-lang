#!/usr/bin/env python3
"""10k-LOC Multi-File Synthetic Compiler Scalability Benchmark for Taut.

Generates a deterministic 20-module (~10,500 LOC) Taut project in a temporary
directory with refined types, records, interfaces, L0/L1 Z3 SMT pre/post-condition
proofs, and verified loops (`invariant` + `decreases`), then benchmarks:

  1. Cold serial verification   (TAUT_NO_CACHE=1 TAUT_NO_DISK_CACHE=1 TAUT_SERIAL_VERIFY=1)
  2. Cold parallel verification (TAUT_NO_CACHE=1 TAUT_NO_DISK_CACHE=1)
  3. 1-function edit re-verify  (span-shifting body edit in 1/20 modules -> fn_v2 early cutoff)
  4. 1-pure-fn edit re-verify   (pure fn body edit in 1/20 modules -> fn_v2 transitive dep-graph cutoff)
  5. Full warm unchanged check  (verify_v17 whole-program cache hit)
  6. Cold vs fastbin_v1 warm AOT build (`taut build --opt O2`) + native execution check

Usage:
  python3 benchmarks/compiler_scale/run_scale_bench.py [--taut /path/to/taut] [--modules 20] [--funcs-per-mod 16] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def generate_module(mod_idx: int, funcs_per_mod: int, edit_variant: int = 0) -> str:
    """Generate one ~500-LOC Taut module with refined types, interfaces, L0/L1 proofs & loops."""
    lines: list[str] = [
        f"// Auto-generated compiler scalability benchmark module {mod_idx:02d}",
        f"pub type PosInt{mod_idx} = Int where self > 0",
        f"pub type Pct{mod_idx} = Int where self >= 0 && self <= 100",
        f"pub type Slot{mod_idx} = Int where self >= 0 && self < 64",
        "",
        f"pub record Account{mod_idx} {{",
        "    id Int",
        "    balance Int",
        "    fee_bps Int",
        "    weight Int",
        "}",
        "",
        f"pub interface Evaluable{mod_idx} {{",
        "    pure fn eval_score(self) Int",
        "}",
        "",
        f"impl Evaluable{mod_idx} for Account{mod_idx} {{",
        "    pure fn eval_score(self) Int {",
        "        let safe_fee = if self.fee_bps < 0 { 0 } else { if self.fee_bps > 1000 { 1000 } else { self.fee_bps } }",
        "        let net = self.balance - (self.balance * safe_fee) / 10000",
        "        return net + self.weight * 3",
        "    }",
        "}",
        "",
    ]

    for fn_idx in range(funcs_per_mod):
        base = (mod_idx + 1) * 7 + (fn_idx + 1) * 3
        denom = (fn_idx % 9) + 2
        bound = 8 + (fn_idx % 7)

        # 1. Pure refined-type + division-safety + postcondition proof function (~16 lines)
        pure_edit_bump = 1 if (edit_variant == 2 and mod_idx == 10 and fn_idx == 0) else 0
        lines.extend(
            [
                f"pub pure fn ratio_m{mod_idx:02d}_f{fn_idx:02d}(a Int, b Int) Int",
                f"    requires a >= 0 && a <= 100000 && b >= {denom} && b <= 1000",
                "    ensures result >= 0",
                "{",
                f"    let scaled = a * {denom} + {base + pure_edit_bump}",
                "    let q = scaled / b",
                "    let r = scaled % b",
                "    let clamped = if r < 0 { 0 } else { r }",
                "    let adj = if q > 0 { q } else { 0 }",
                "    let merged = adj + clamped / b",
                "    return merged",
                "}",
                "",
            ]
        )

        # 2. Loop-verified accumulator function with invariant & decreases (~18 lines)
        lines.extend(
            [
                f"pub pure fn loop_m{mod_idx:02d}_f{fn_idx:02d}(n Int, seed Int) Int",
                f"    requires n >= 0 && n <= {bound} && seed >= 0 && seed <= 1000",
                "    ensures result >= seed",
                "{",
                "    var i = 0",
                "    var acc = seed",
                "    while i < n",
                "        invariant i >= 0 && i <= n && acc >= seed",
                "        decreases n - i",
                "    {",
                f"        let step = (i + {denom}) / {denom}",
                "        acc = acc + step",
                "        i = i + 1",
                "    }",
                "    return acc",
                "}",
                "",
            ]
        )

    # Module-level aggregator combining records, interface dispatch, and all functions
    mod_edit_bump = 7 if (edit_variant > 0 and mod_idx == 10) else 0
    lines.extend(
        [
            f"pub fn run_module_{mod_idx:02d}(seed Int) Int",
            "    requires seed >= 1 && seed <= 500",
            "{",
        ]
    )
    if mod_edit_bump > 0:
        lines.append("    // incremental edit variant: modifies non-pure fn body + shifts spans")
    lines.extend(
        [
            f"    let acct = Account{mod_idx} {{",
            f"        id = {mod_idx + 1},",
            f"        balance = seed * 100 + {mod_idx * 17 + mod_edit_bump},",
            f"        fee_bps = {(mod_idx * 13) % 250},",
            f"        weight = {(mod_idx % 5) + 1}",
            "    }",
            "    var total = acct.eval_score()",
        ]
    )
    for fn_idx in range(funcs_per_mod):
        denom = (fn_idx % 9) + 2
        bound = 8 + (fn_idx % 7)
        lines.append(
            f"    let r{fn_idx} = ratio_m{mod_idx:02d}_f{fn_idx:02d}(seed + {fn_idx * 11}, {denom + 1})"
        )
        lines.append(
            f"    let l{fn_idx} = loop_m{mod_idx:02d}_f{fn_idx:02d}({bound - 1}, r{fn_idx} % 100)"
        )
        lines.append(f"    total = total + r{fn_idx} + l{fn_idx}")
    lines.extend(
        [
            "    return total",
            "}",
            "",
        ]
    )
    return "\n".join(lines)


def generate_main(num_modules: int) -> str:
    lines: list[str] = [
        "// Entry module aggregating all synthetic scale benchmark modules",
        "import std.os.io",
    ]
    for m in range(num_modules):
        lines.append(f"import mod_{m:02d}")
    lines.extend(
        [
            "",
            "pub fn aggregate_all(seed Int) Int",
            "    requires seed >= 1 && seed <= 500",
            "{",
            "    var sum = 0",
        ]
    )
    for m in range(num_modules):
        lines.append(f"    sum = sum + mod_{m:02d}.run_module_{m:02d}(seed)")
    lines.extend(
        [
            "    return sum",
            "}",
            "",
            "pub fn main() Int {",
            "    let checksum = aggregate_all(42)",
            "    io.println(checksum)",
            "    return 0",
            "}",
            "",
        ]
    )
    return "\n".join(lines)


def generate_project(root: Path, num_modules: int, funcs_per_mod: int) -> dict[str, int]:
    root.mkdir(parents=True, exist_ok=True)
    (root / "taut.toml").write_text(
        '[package]\nname = "scale_bench"\nversion = "0.2.0"\n', encoding="utf-8"
    )
    total_lines = 0
    total_files = 0
    for m in range(num_modules):
        src = generate_module(m, funcs_per_mod, edit_variant=0)
        p = root / f"mod_{m:02d}.taut"
        p.write_text(src, encoding="utf-8")
        total_lines += src.count("\n")
        total_files += 1
    main_src = generate_main(num_modules)
    (root / "main.taut").write_text(main_src, encoding="utf-8")
    total_lines += main_src.count("\n")
    total_files += 1
    return {
        "files": total_files,
        "modules": num_modules,
        "functions": num_modules * (funcs_per_mod * 2 + 2) + 2,
        "loc": total_lines,
    }


def run_timed(cmd: list[str], cwd: Path, env: dict[str, str]) -> tuple[float, str, str]:
    t0 = time.perf_counter()
    res = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    if res.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={res.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    return dt_ms, res.stdout, res.stderr


def parse_proofs(output: str) -> tuple[int, int]:
    m = re.search(r"(\d+)\s+L0-fast,\s+(\d+)\s+L1-Z3", output)
    if m:
        return int(m.group(1)), int(m.group(2))
    m2 = re.search(r"(\d+)\s+L0,\s+(\d+)\s+L1\s+proved", output)
    if m2:
        return int(m2.group(1)), int(m2.group(2))
    m3 = re.search(r"(\d+)\s+proofs?\s+verified", output)
    return (int(m3.group(1)), 0) if m3 else (0, 0)


def main() -> int:
    ap = argparse.ArgumentParser(description="Taut 10k-LOC Compiler Scalability Benchmark")
    ap.add_argument(
        "--taut",
        default=os.environ.get(
            "TAUT_BIN",
            str(Path(__file__).resolve().parents[2] / "target/release/taut"),
        ),
        help="Path to release taut binary",
    )
    ap.add_argument("--modules", type=int, default=20, help="Number of modules (default: 20)")
    ap.add_argument(
        "--funcs-per-mod",
        type=int,
        default=15,
        help="Function pairs per module (default: 15 -> ~11k LOC across 20 modules)",
    )
    ap.add_argument("--warm-iters", type=int, default=3, help="Iterations for warm measurements")
    ap.add_argument("--json", type=str, default="", help="Optional path to write JSON results")
    args = ap.parse_args()

    taut_bin = Path(args.taut).resolve()
    if not taut_bin.is_file():
        print(f"error: taut binary not found at `{taut_bin}`", file=sys.stderr)
        return 2

    repo_root = Path(__file__).resolve().parents[2]
    std_dir = repo_root / "std"

    base_env = os.environ.copy()
    for k in ("TAUT_NO_CACHE", "TAUT_NO_DISK_CACHE", "TAUT_SERIAL_VERIFY"):
        base_env.pop(k, None)
    if std_dir.is_dir():
        base_env.setdefault("TAUT_STD_DIR", str(std_dir))

    with tempfile.TemporaryDirectory(prefix="taut-scale-10k-") as td:
        proj = Path(td) / "scale_bench"
        base_env["TAUT_CACHE_DIR"] = str(Path(td) / "taut_cache")
        base_env["TAUT_CACHE_NO_AUTO_GC"] = "1"
        stats = generate_project(proj, args.modules, args.funcs_per_mod)
        main_file = str(proj / "main.taut")

        print(
            f"Generated synthetic project: {stats['files']} files, "
            f"{stats['loc']:,} LOC, {stats['functions']} functions"
        )

        # 1. Cold serial verification
        env_serial = base_env.copy()
        env_serial["TAUT_NO_CACHE"] = "1"
        env_serial["TAUT_NO_DISK_CACHE"] = "1"
        env_serial["TAUT_SERIAL_VERIFY"] = "1"
        serial_ms, out_serial, err_serial = run_timed(
            [str(taut_bin), "check", main_file], proj, env_serial
        )
        l0_proofs, l1_proofs = parse_proofs(out_serial + "\n" + err_serial)
        proofs = l0_proofs + l1_proofs
        print(
            f"  1. Cold serial `taut check`:     {serial_ms:8.1f} ms "
            f"({proofs} proofs: {l0_proofs} L0 + {l1_proofs} L1)"
        )

        # 2. Cold parallel verification (no cache)
        env_par = base_env.copy()
        env_par["TAUT_NO_CACHE"] = "1"
        env_par["TAUT_NO_DISK_CACHE"] = "1"
        par_ms, out_par, err_par = run_timed(
            [str(taut_bin), "check", main_file], proj, env_par
        )
        par_speedup = serial_ms / par_ms if par_ms > 0 else 0.0
        print(
            f"  2. Cold parallel `taut check`:   {par_ms:8.1f} ms ({par_speedup:.2f}x vs serial)"
        )

        # 3. Seed disk cache (fn_v1 + verify_v16)
        seed_ms, _, _ = run_timed([str(taut_bin), "check", main_file], proj, base_env)
        print(f"  3. Seed disk cache `taut check`: {seed_ms:8.1f} ms")

        # 4. Full warm unchanged `taut check` (median of warm_iters)
        warm_samples: list[float] = []
        for _ in range(args.warm_iters):
            ms, _, _ = run_timed([str(taut_bin), "check", main_file], proj, base_env)
            warm_samples.append(ms)
        warm_ms = statistics.median(warm_samples)
        warm_speedup = serial_ms / warm_ms if warm_ms > 0 else 0.0
        print(
            f"  4. Full warm `taut check`:       {warm_ms:8.1f} ms "
            f"(median of {args.warm_iters}, {warm_speedup:.1f}x vs cold serial)"
        )

        # 5. Single-function span-shifting body edit in mod_10.taut -> fn_v2 incremental re-verify
        mod10_path = proj / "mod_10.taut"
        mod10_path.write_text(
            generate_module(10, args.funcs_per_mod, edit_variant=1), encoding="utf-8"
        )
        inc_ms, _, _ = run_timed([str(taut_bin), "check", main_file], proj, base_env)
        inc_speedup_serial = serial_ms / inc_ms if inc_ms > 0 else 0.0
        inc_speedup_par = par_ms / inc_ms if inc_ms > 0 else 0.0
        print(
            f"  5. 1-fn edit incremental check:  {inc_ms:8.1f} ms "
            f"({inc_speedup_serial:.1f}x vs serial, {inc_speedup_par:.1f}x vs cold parallel)"
        )

        # 5b. Single pure-fn body edit in mod_10.taut -> fn_v2 transitive call-graph dep cutoff
        mod10_path.write_text(
            generate_module(10, args.funcs_per_mod, edit_variant=2), encoding="utf-8"
        )
        inc_pure_ms, _, _ = run_timed([str(taut_bin), "check", main_file], proj, base_env)
        inc_pure_speedup_serial = serial_ms / inc_pure_ms if inc_pure_ms > 0 else 0.0
        inc_pure_speedup_par = par_ms / inc_pure_ms if inc_pure_ms > 0 else 0.0
        print(
            f"  5b. 1-pure-fn edit (fn_v2):      {inc_pure_ms:8.1f} ms "
            f"({inc_pure_speedup_serial:.1f}x vs serial, {inc_pure_speedup_par:.1f}x vs cold parallel)"
        )

        # 6. Cold vs fastbin_v1 warm AOT native build (`taut build --opt O2`)
        out_bin = proj / "scale_bench_bin"
        build_cold_ms, _, _ = run_timed(
            [str(taut_bin), "build", "--opt", "O2", "-o", str(out_bin), main_file],
            proj,
            env_par,
        )
        # Seed fastbin_v1 cache
        build_seed_ms, _, _ = run_timed(
            [str(taut_bin), "build", "--opt", "O2", "-o", str(out_bin), main_file],
            proj,
            base_env,
        )
        build_warm_samples: list[float] = []
        for _ in range(args.warm_iters):
            ms, _, _ = run_timed(
                [str(taut_bin), "build", "--opt", "O2", "-o", str(out_bin), main_file],
                proj,
                base_env,
            )
            build_warm_samples.append(ms)
        build_warm_ms = statistics.median(build_warm_samples)
        build_speedup = build_cold_ms / build_warm_ms if build_warm_ms > 0 else 0.0

        # Execute compiled native binary to confirm runtime correctness
        run_ms, run_out, _ = run_timed([str(out_bin)], proj, base_env)
        checksum = run_out.strip()
        print(
            f"  6. Cold `taut build --opt O2`:   {build_cold_ms:8.1f} ms\n"
            f"     Warm `fastbin_v1` O2 build:   {build_warm_ms:8.1f} ms "
            f"({build_speedup:.1f}x vs cold build)\n"
            f"     Native binary execution:      {run_ms:8.1f} ms (checksum={checksum})"
        )

        report = {
            "project": {
                **stats,
                "proofs_verified": proofs,
                "native_checksum": checksum,
            },
            "timings_ms": {
                "cold_serial_check": round(serial_ms, 2),
                "cold_parallel_check": round(par_ms, 2),
                "seed_disk_cache_check": round(seed_ms, 2),
                "incremental_1fn_edit_check": round(inc_ms, 2),
                "incremental_1pure_fn_edit_check": round(inc_pure_ms, 2),
                "warm_unchanged_check_median": round(warm_ms, 2),
                "cold_aot_build_o2": round(build_cold_ms, 2),
                "seed_aot_build_o2": round(build_seed_ms, 2),
                "warm_fastbin_aot_build_o2_median": round(build_warm_ms, 2),
                "native_exec": round(run_ms, 2),
            },
            "speedups": {
                "parallel_vs_serial_cold": round(par_speedup, 2),
                "incremental_1fn_vs_cold_serial": round(inc_speedup_serial, 2),
                "incremental_1fn_vs_cold_parallel": round(inc_speedup_par, 2),
                "incremental_1pure_fn_vs_cold_serial": round(inc_pure_speedup_serial, 2),
                "incremental_1pure_fn_vs_cold_parallel": round(inc_pure_speedup_par, 2),
                "warm_vs_cold_serial": round(warm_speedup, 2),
                "fastbin_vs_cold_aot_build": round(build_speedup, 2),
            },
        }
        if args.json:
            Path(args.json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(f"\nWrote JSON report to `{args.json}`")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
