#!/usr/bin/env python3
"""Unified, reproducible performance, compiler-speed, and binary-size tracker for Taut.

Runs (or ingests) the repository's reproducible benchmark suites, writes a canonical JSON
snapshot (`benchmarks/latest_perf.json`) and Markdown report (`benchmarks/PERFORMANCE.md`),
and optionally synchronizes the evergreen GitHub performance tracking issue (#86).

Usage:
  # Full fresh reproducible run (writes benchmarks/latest_perf.json + benchmarks/PERFORMANCE.md)
  python3 benchmarks/track.py --reps 5 --include-stage3

  # Sync latest results to the GitHub tracking issue (#86) and append a history comment
  python3 benchmarks/track.py --reuse-cpu /tmp/cpu.json --reuse-scale /tmp/scale.json \\
      --sync-issue 86 --comment-issue

  # Fast schema & artifact integrity check (used in PR CI)
  python3 benchmarks/track.py --verify-schema
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import platform
import shutil
import ssl
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT / "benchmarks"
DEFAULT_JSON = BENCH_DIR / "latest_perf.json"
DEFAULT_MD = BENCH_DIR / "PERFORMANCE.md"
DEFAULT_REPO = "taut-lang/taut"
DEFAULT_ISSUE = 86

CORE_IDS = {
    "01_fib",
    "02_compute_loop",
    "03_sieve",
    "04_hashmap",
    "05_json",
    "06_dyn_dispatch",
    "07_simd_dot",
    "08_packet_codec",
    "09_mpmc_threads",
}
CONTAINER_IDS = {
    "11_int_hashmap",
    "12_list_sort",
    "13_deque_queue",
    "14_binary_heap",
    "15_ordered_map",
    "16_pod_record_vec",
    "17_cyclic_graph_churn",
}


def run_cmd(
    cmd: list[str],
    *,
    cwd: Path = ROOT,
    env: dict[str, str] | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    res = subprocess.run(cmd, cwd=cwd, env=merged_env, capture_output=True, text=True)
    if check and res.returncode != 0:
        raise RuntimeError(
            f"Command failed ({res.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    return res


def first_line(cmd: list[str]) -> str:
    try:
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT)
        lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
        return lines[0] if lines else "unknown"
    except Exception:
        return "unknown"


def detect_cpu_brand() -> str:
    sys_name = platform.system()
    if sys_name == "Darwin":
        return first_line(["sysctl", "-n", "machdep.cpu.brand_string"])
    if sys_name == "Linux":
        try:
            for ln in Path("/proc/cpuinfo").read_text().splitlines():
                if ln.lower().startswith("model name"):
                    return ln.split(":", 1)[1].strip()
        except Exception:
            pass
    return platform.processor() or platform.machine()


def detect_ram_gb() -> float | None:
    sys_name = platform.system()
    try:
        if sys_name == "Darwin":
            val = int(first_line(["sysctl", "-n", "hw.memsize"]))
            return round(val / (1024**3), 1)
        if sys_name == "Linux":
            for ln in Path("/proc/meminfo").read_text().splitlines():
                if ln.startswith("MemTotal:"):
                    kb = int(ln.split()[1])
                    return round(kb / (1024**2), 1)
    except Exception:
        pass
    return None


def find_taut_bin(explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit.resolve()
    for cand in [ROOT / "target/release/taut", ROOT / "target/dev-opt/taut", ROOT / "target/debug/taut"]:
        if cand.exists():
            return cand.resolve()
    raise FileNotFoundError(
        "No compiled `taut` binary found. Build one first with `cargo build --release --bin taut --locked`."
    )


def geomean(values: list[float]) -> float:
    clean = [v for v in values if v > 0]
    if not clean:
        return 0.0
    return math.exp(sum(math.log(v) for v in clean) / len(clean))


def time_cmd_ms(
    cmd: list[str],
    *,
    cwd: Path = ROOT,
    env: dict[str, str] | None = None,
    reps: int = 1,
) -> float:
    samples: list[float] = []
    for _ in range(reps):
        t0 = time.perf_counter()
        run_cmd(cmd, cwd=cwd, env=env)
        samples.append((time.perf_counter() - t0) * 1000.0)
    return round(statistics.median(samples), 2)


def measure_dev_loop_and_artifacts(taut_bin: Path, include_stage3: bool) -> dict[str, Any]:
    compiler_bytes = taut_bin.stat().st_size
    out: dict[str, Any] = {
        "compiler_binary_bytes": compiler_bytes,
        "compiler_binary_mb": round(compiler_bytes / (1024 * 1024), 2),
        "single_file": {},
        "real_apps": [],
        "stage3_bootstrap": None,
    }

    with tempfile.TemporaryDirectory(prefix="taut-track-dev-") as tmp:
        tmp_dir = Path(tmp)
        fib_src = BENCH_DIR / "taut/01_fib.taut"
        no_cache = {"TAUT_NO_CACHE": "1", "TAUT_NO_DISK_CACHE": "1"}
        warm_cache_dir = tmp_dir / "warm_cache"
        warm_cache_dir.mkdir(parents=True, exist_ok=True)
        warm_env = {"TAUT_CACHE_DIR": str(warm_cache_dir)}

        # Single-file check cold vs warm
        cold_check_ms = time_cmd_ms([str(taut_bin), "check", str(fib_src)], env=no_cache, reps=3)
        run_cmd([str(taut_bin), "check", str(fib_src)], env=warm_env)  # seed
        warm_check_ms = time_cmd_ms([str(taut_bin), "check", str(fib_src)], env=warm_env, reps=3)

        # Tiny Cranelift JIT compile + run smoke (fib(10) isolates JIT startup/compile latency)
        jit_src = tmp_dir / "jit_smoke.taut"
        jit_src.write_text(
            "pub pure fn fib(n Int) Int {\n"
            "    if n <= 1 { return n }\n"
            "    fib(n - 1) + fib(n - 2)\n"
            "}\n"
            "pub fn main() Int {\n"
            "    print(fib(10))\n"
            "    0\n"
            "}\n"
        )
        jit_cold_ms = time_cmd_ms([str(taut_bin), "run", str(jit_src)], env=no_cache, reps=3)

        # Single-file LLVM AOT build (-O2 & -O3) + stripped size
        fib_o2 = tmp_dir / "fib_o2"
        fib_o3 = tmp_dir / "fib_o3"
        aot_o2_ms = time_cmd_ms(
            [str(taut_bin), "build", str(fib_src), "--opt", "O2", "-o", str(fib_o2)],
            env=no_cache,
            reps=1,
        )
        aot_o3_ms = time_cmd_ms(
            [str(taut_bin), "build", str(fib_src), "--opt", "O3", "-o", str(fib_o3)],
            env=no_cache,
            reps=1,
        )
        o3_bytes = fib_o3.stat().st_size
        stripped_bytes: int | None = None
        if shutil.which("strip"):
            fib_stripped = tmp_dir / "fib_o3_stripped"
            shutil.copy2(fib_o3, fib_stripped)
            res = run_cmd(["strip", str(fib_stripped)], check=False)
            if res.returncode == 0:
                stripped_bytes = fib_stripped.stat().st_size

        out["single_file"] = {
            "source": "benchmarks/taut/01_fib.taut",
            "cold_check_ms": cold_check_ms,
            "warm_check_ms": warm_check_ms,
            "cranelift_jit_run_ms": jit_cold_ms,
            "cold_aot_o2_build_ms": aot_o2_ms,
            "cold_aot_o3_build_ms": aot_o3_ms,
            "aot_o3_size_kb": round(o3_bytes / 1024.0, 1),
            "aot_o3_stripped_size_kb": round(stripped_bytes / 1024.0, 1) if stripped_bytes else None,
        }

        # Real-world Taut applications (-O3)
        app_specs = [
            ("stdlib_test", ROOT / "examples/stdlib_test.taut", "Full standard-library regression suite"),
            ("http_rps_bench", ROOT / "benchmarks/taut/http_rps_bench.taut", "4-worker native HTTP/1.1 loopback server"),
            ("cli_agent", ROOT / "examples/agent/cli_agent.taut", "HTTPS/SSE LLM CLI agent"),
        ]
        for app_name, app_path, app_desc in app_specs:
            if not app_path.exists():
                continue
            out_bin = tmp_dir / app_name
            build_ms = time_cmd_ms(
                [str(taut_bin), "build", str(app_path), "--opt", "O3", "-o", str(out_bin)],
                env=no_cache,
                reps=1,
            )
            sz_kb = round(out_bin.stat().st_size / 1024.0, 1)
            out["real_apps"].append(
                {
                    "name": app_name,
                    "source": str(app_path.relative_to(ROOT)),
                    "desc": app_desc,
                    "cold_aot_o3_build_ms": build_ms,
                    "size_kb": sz_kb,
                }
            )

    if include_stage3:
        stage3_script = ROOT / "examples/bootstrap/stage3/verify_fixed_point.sh"
        if stage3_script.exists():
            t0 = time.perf_counter()
            res = run_cmd(
                ["bash", str(stage3_script)],
                env={"TAUT": str(taut_bin), "TAUT_BIN": str(taut_bin)},
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            sha_lines = [ln.strip() for ln in res.stdout.splitlines() if "SHA-256" in ln or "PASS" in ln]
            out["stage3_bootstrap"] = {
                "script": "examples/bootstrap/stage3/verify_fixed_point.sh",
                "fixed_point_verified": True,
                "total_wall_ms": elapsed_ms,
                "summary": sha_lines[-1] if sha_lines else "Stage-3 == Stage-4 bit-exact fixed point verified",
            }

    return out


def compute_cpu_summaries(cpu_data: dict[str, Any]) -> dict[str, Any]:
    rows = cpu_data.get("benchmarks", [])

    def group_stats(subset: list[dict[str, Any]]) -> dict[str, float]:
        vs_c = [r["results"]["taut"]["cpu_median_ms"] / r["results"]["c"]["cpu_median_ms"] for r in subset if r["results"]["c"]["cpu_median_ms"] > 0]
        vs_rs = [r["results"]["taut"]["cpu_median_ms"] / r["results"]["rust"]["cpu_median_ms"] for r in subset if r["results"]["rust"]["cpu_median_ms"] > 0]
        vs_go = [r["results"]["taut"]["cpu_median_ms"] / r["results"]["go"]["cpu_median_ms"] for r in subset if r["results"]["go"]["cpu_median_ms"] > 0]
        return {
            "count": len(subset),
            "taut_vs_c_geomean": round(geomean(vs_c), 3),
            "taut_vs_rust_geomean": round(geomean(vs_rs), 3),
            "taut_vs_go_geomean": round(geomean(vs_go), 3),
        }

    core_rows = [r for r in rows if r["name"] in CORE_IDS]
    cont_rows = [r for r in rows if r["name"] in CONTAINER_IDS]

    size_summary: dict[str, dict[str, float]] = {}
    for lang in ["c", "taut", "rust", "go"]:
        sizes = [r["results"][lang]["size_kb"] for r in rows if lang in r["results"]]
        if sizes:
            size_summary[lang] = {
                "min_kb": round(min(sizes), 1),
                "median_kb": round(statistics.median(sizes), 1),
                "max_kb": round(max(sizes), 1),
            }

    return {
        "core_9": group_stats(core_rows),
        "containers_6": group_stats(cont_rows),
        "all_15": group_stats(rows),
        "binary_sizes_kb": size_summary,
    }


def fmt_size(kb: float) -> str:
    if kb >= 1024.0:
        return f"{kb / 1024.0:.2f} MB"
    return f"{kb:.1f} KB"


def render_markdown(
    report: dict[str, Any],
    issue_number: int | None = DEFAULT_ISSUE,
    *,
    link_base: str = "../",
) -> str:
    meta = report["meta"]
    summary = report["cpu_summary"]
    cpu_rows = report["cpu_and_size"]["benchmarks"]
    scale = report["compiler_scale"]
    dev = report["dev_loop_and_artifacts"]
    sf = dev["single_file"]

    c9 = summary["core_9"]
    ct6 = summary["containers_6"]
    a15 = summary["all_15"]
    sz = summary["binary_sizes_kb"]

    lines: list[str] = []
    lines.append("# Taut Continuous Performance, Compiler Speed & Binary Size Dashboard")
    lines.append("")
    lines.append(
        "> Auto-generated from reproducible in-repo benchmarks via `python3 benchmarks/track.py`."
        + (f" Live tracking issue: **#{issue_number}**." if issue_number else "")
    )
    lines.append("")
    lines.append("## Latest Snapshot Metadata")
    lines.append("")
    lines.append(f"- **Commit**: `{meta['git_sha']}` (`{meta['git_branch']}`)")
    lines.append(f"- **Measured At (UTC)**: `{meta['timestamp_utc']}`")
    lines.append(
        f"- **Host**: `{meta['cpu_brand']}` ({meta['cpu_cores']} cores"
        + (f", {meta['ram_gb']} GB RAM" if meta.get("ram_gb") else "")
        + f") · `{meta['os_platform']}`"
    )
    lines.append(f"- **C Toolchain**: `{meta['toolchains']['c']}` (`clang -O3`)")
    lines.append(f"- **Rust Toolchain**: `{meta['toolchains']['rust']}` (`rustc -C opt-level=3`)")
    lines.append(f"- **Go Toolchain**: `{meta['toolchains']['go']}` (`go build`)")
    lines.append(f"- **Taut Toolchain**: `{meta['toolchains']['taut']}` (L0/L1 verified + LLVM 22 `-O3` ThinLTO)")
    lines.append("")
    lines.append("## Executive Summary")
    lines.append("")
    lines.append("| Dimension | Latest Measured Result | Reference / Comparison |")
    lines.append("| --- | --- | --- |")
    lines.append(
        f"| **Core Language Runtime (9 benchmarks geomean)** | **`{c9['taut_vs_c_geomean']:.2f}×` C (`-O3`)** | "
        f"`{c9['taut_vs_rust_geomean']:.2f}×` Rust · **`{c9['taut_vs_go_geomean']:.2f}×` Go** ({1.0/c9['taut_vs_go_geomean']:.2f}× faster than Go) |"
    )
    lines.append(
        f"| **Stdlib Containers & Cyclic Graph Runtime ({ct6['count']} benchmarks geomean)** | **`{ct6['taut_vs_c_geomean']:.2f}×` C (`-O3`)** | "
        f"`{ct6['taut_vs_rust_geomean']:.2f}×` Rust · **`{ct6['taut_vs_go_geomean']:.2f}×` Go** ({1.0/ct6['taut_vs_go_geomean']:.2f}× faster than Go) |"
    )
    lines.append(
        f"| **Full {a15['count']}-Benchmark Runtime Geomean** | **`{a15['taut_vs_c_geomean']:.2f}×` C (`-O3`)** | "
        f"`{a15['taut_vs_rust_geomean']:.2f}×` Rust · **`{a15['taut_vs_go_geomean']:.2f}×` Go** ({1.0/a15['taut_vs_go_geomean']:.2f}× faster than Go) |"
    )
    lines.append(
        f"| **Compiled Binary Size ({a15['count']} workloads)** | **`{fmt_size(sz['taut']['min_kb'])} – {fmt_size(sz['taut']['max_kb'])}`** (median `{fmt_size(sz['taut']['median_kb'])}`) | "
        f"C: `{fmt_size(sz['c']['min_kb'])}–{fmt_size(sz['c']['max_kb'])}` · "
        f"Rust: `{fmt_size(sz['rust']['min_kb'])}–{fmt_size(sz['rust']['max_kb'])}` · "
        f"Go: `{fmt_size(sz['go']['min_kb'])}–{fmt_size(sz['go']['max_kb'])}` |"
    )
    loc = scale["project"]["loc"]
    proofs = scale["project"]["proofs_verified"]
    cold_par = scale["timings_ms"]["cold_parallel_check"]
    warm_chk = scale["timings_ms"]["warm_unchanged_check_median"]
    inc_chk = scale["timings_ms"]["incremental_1fn_edit_check"]
    cold_o2 = scale["timings_ms"]["cold_aot_build_o2"]
    warm_o2 = scale["timings_ms"]["warm_fastbin_aot_build_o2_median"]
    lines.append(
        f"| **Compiler Verification Throughput ({loc:,} LOC, {proofs:,} L0/L1 proofs)** | "
        f"**`{cold_par:.1f} ms` cold parallel** ({int(loc / (cold_par / 1000.0)):,} LOC/s) | "
        f"`{inc_chk:.1f} ms` 1-fn edit · **`{warm_chk:.1f} ms` warm cache** |"
    )
    lines.append(
        f"| **Compiler Native AOT Build ({loc:,} LOC, `-O2`)** | "
        f"**`{cold_o2:.1f} ms` cold** ({int(loc / (cold_o2 / 1000.0)):,} LOC/s) | "
        f"**`{warm_o2:.1f} ms` warm `fastbin_v1`** ({scale['speedups']['fastbin_vs_cold_aot_build']:.1f}× faster) |"
    )
    lines.append(
        f"| **Single-File Dev Loop (`01_fib.taut`)** | "
        f"check `{sf['cold_check_ms']:.1f} ms` cold / `{sf['warm_check_ms']:.1f} ms` warm · JIT `{sf['cranelift_jit_run_ms']:.1f} ms` | "
        f"AOT `-O2`: `{sf['cold_aot_o2_build_ms']:.1f} ms` · `-O3`: `{sf['cold_aot_o3_build_ms']:.1f} ms` |"
    )
    lines.append(
        f"| **Taut Compiler Binary (`target/release/taut`)** | **`{dev['compiler_binary_mb']:.2f} MB`** | "
        f"Includes parser, verifier, Z3 bridge, proof kernel, Cranelift JIT, LLVM 22 AOT, GPU Tile IR & LSP |"
    )
    lines.append("")

    # Section 1: CPU & Binary Size
    lines.append("## 1. Cross-Language Runtime & Binary Size (C vs Rust vs Go vs Taut)")
    lines.append("")
    lines.append(
        f"Metric: median process CPU time (`os.wait4` user+sys, ms), interleaved rounds "
        f"(`warmup={report['cpu_and_size']['meta']['warmup']}`, `reps={report['cpu_and_size']['meta']['reps']}`). "
        f"Exact 64-bit checksums match across all 4 languages; Taut verifies L0/L1 proofs and `live_objects == 0` on exit."
    )
    lines.append("")
    lines.append(
        "| Benchmark | C (`-O3`) | Rust (`-O3`) | Go | Taut (`-O3`) | Taut / C | Taut / Rust | Taut / Go | C Size | Rust Size | Go Size | **Taut Size** |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in cpu_rows:
        rc = r["results"]["c"]
        rr = r["results"]["rust"]
        rg = r["results"]["go"]
        rt = r["results"]["taut"]
        vs_c = rt["cpu_median_ms"] / rc["cpu_median_ms"]
        vs_r = rt["cpu_median_ms"] / rr["cpu_median_ms"]
        vs_g = rt["cpu_median_ms"] / rg["cpu_median_ms"]
        lines.append(
            f"| `{r['name']}` | {rc['cpu_median_ms']:.2f} ms | {rr['cpu_median_ms']:.2f} ms | "
            f"{rg['cpu_median_ms']:.2f} ms | **{rt['cpu_median_ms']:.2f} ms** | "
            f"`{vs_c:.2f}×` | `{vs_r:.2f}×` | `{vs_g:.2f}×` | "
            f"{fmt_size(rc['size_kb'])} | {fmt_size(rr['size_kb'])} | {fmt_size(rg['size_kb'])} | **{fmt_size(rt['size_kb'])}** |"
        )
    lines.append("")

    # Section 2: Compiler Scalability
    lines.append("## 2. Compiler Scalability (10,675 LOC · 21 Files · 642 Functions · 4,118 Proofs)")
    lines.append("")
    t = scale["timings_ms"]
    sp = scale["speedups"]
    lines.append("| Phase | Mode / Cache State | Wall Time | Throughput / Speedup |")
    lines.append("| --- | --- | ---: | ---: |")
    lines.append(
        f"| 1. Cold serial `taut check` | No cache, single-thread Z3 | `{t['cold_serial_check']:.1f} ms` | "
        f"{int(loc / (t['cold_serial_check']/1000.0)):,} LOC/s (`1.00×`) |"
    )
    lines.append(
        f"| 2. Cold parallel `taut check` | Multi-core LPT work-stealing + persistent Z3 | **`{t['cold_parallel_check']:.1f} ms`** | "
        f"{int(loc / (t['cold_parallel_check']/1000.0)):,} LOC/s (**`{sp['parallel_vs_serial_cold']:.2f}×`**) |"
    )
    lines.append(
        f"| 3. 1-fn edit incremental `taut check` | Span-shifting edit in 1/20 modules (`fn_v1`) | **`{t['incremental_1fn_edit_check']:.1f} ms`** | "
        f"**`{sp['incremental_1fn_vs_cold_serial']:.2f}×`** vs serial (`{sp['incremental_1fn_vs_cold_parallel']:.2f}×` vs cold parallel) |"
    )
    lines.append(
        f"| 4. Full warm unchanged `taut check` | Module-level cache hit (median of 3) | **`{t['warm_unchanged_check_median']:.1f} ms`** | "
        f"**`{sp['warm_vs_cold_serial']:.2f}×`** vs cold serial |"
    )
    lines.append(
        f"| 5. Cold `taut build --opt O2` | Full IR emission + LLVM `-O2` + link | `{t['cold_aot_build_o2']:.1f} ms` | "
        f"{int(loc / (t['cold_aot_build_o2']/1000.0)):,} LOC/s (`1.00×`) |"
    )
    lines.append(
        f"| 6. Warm `fastbin_v1` `taut build --opt O2` | Whole-build AOT fast cache hit (checksum `{scale['project']['native_checksum']}`) | **`{t['warm_fastbin_aot_build_o2_median']:.1f} ms`** | "
        f"**`{sp['fastbin_vs_cold_aot_build']:.2f}×`** vs cold build |"
    )
    lines.append("")

    # Section 3: Dev Loop & Real App Sizes
    lines.append("## 3. Single-File Dev Loop, Real Application Artifacts & Self-Host Bootstrap")
    lines.append("")
    lines.append("| Target / Workload | Metric | Measured Result |")
    lines.append("| --- | --- | ---: |")
    lines.append(f"| `target/release/taut` | Compiler release binary size | **{dev['compiler_binary_mb']:.2f} MB** |")
    lines.append(f"| `benchmarks/taut/01_fib.taut` | Cold / Warm `taut check` | `{sf['cold_check_ms']:.1f} ms` / `{sf['warm_check_ms']:.1f} ms` |")
    lines.append(f"| `jit_smoke.taut` (`fib(10)`) | Cold Cranelift JIT compile + run (`taut run`) | `{sf['cranelift_jit_run_ms']:.1f} ms` |")
    lines.append(f"| `benchmarks/taut/01_fib.taut` | Cold LLVM AOT `-O2` / `-O3` build | `{sf['cold_aot_o2_build_ms']:.1f} ms` / `{sf['cold_aot_o3_build_ms']:.1f} ms` |")
    stripped_str = f" (stripped `{fmt_size(sf['aot_o3_stripped_size_kb'])}`)" if sf.get("aot_o3_stripped_size_kb") else ""
    lines.append(f"| `benchmarks/taut/01_fib.taut` | Standalone `-O3` native binary size | **{fmt_size(sf['aot_o3_size_kb'])}**{stripped_str} |")
    for app in dev.get("real_apps", []):
        lines.append(
            f"| `{app['source']}` ({app['desc']}) | Cold `-O3` build / binary size | "
            f"`{app['cold_aot_o3_build_ms']:.1f} ms` / **{fmt_size(app['size_kb'])}** |"
        )
    if dev.get("stage3_bootstrap"):
        s3 = dev["stage3_bootstrap"]
        lines.append(
            f"| Stage-3 0%-Rust Self-Host Fixed Point (`verify_fixed_point.sh`) | Full Stage-3 == Stage-4 bit-exact SHA-256 build + verify | "
            f"**`{s3['total_wall_ms']:.1f} ms`** (PASS) |"
        )
    lines.append("")

    # Section 4: Recorded Physical GPU Device Baselines
    lines.append("## 4. Physical GPU Device Baselines (Recorded Qualification Receipts)")
    lines.append("")
    lines.append(
        f"End-to-end hosted Float32 2-layer MLP (`256×256`, including host packing, H2D/D2H transfers, compute & exact output verification; "
        f"see [`docs/gpu-bounded-execution.md`]({link_base}docs/gpu-bounded-execution.md) and [`benchmarks/gpu/hosted_mlp/`]({link_base}benchmarks/gpu/hosted_mlp/)):"
    )
    lines.append("")
    lines.append("| Physical Device | Backend | Warm CPU (`256×256` 2-layer) | Warm GPU (`256×256` 2-layer) | GPU Speedup | Receipt |")
    lines.append("| --- | --- | ---: | ---: | ---: | --- |")
    lines.append("| Apple M4 Max | Metal | `20.364 ms` | **`1.057 ms`** | **`19.3×`** | `benchmarks/gpu/hosted_mlp/results_m4_max.json` |")
    lines.append("| NVIDIA Tesla T4 (SM 7.5) | CUDA PTX | `42.220 ms` | **`1.200 ms`** | **`35.2×`** | `benchmarks/gpu/hosted_mlp/results_colab_t4.json` |")
    lines.append("| NVIDIA L4 (Ada, SM 8.9) | CUDA PTX | `44.693 ms` | **`1.118 ms`** | **`40.0×`** | `benchmarks/gpu/hosted_mlp/results_gce_l4.json` |")
    lines.append("| NVIDIA RTX PRO 6000 Blackwell (SM 12.0) | CUDA PTX | `27.412 ms` | **`0.369 ms`** | **`74.3×`** | `benchmarks/gpu/hosted_mlp/results_colab_blackwell.json` |")
    lines.append("")

    if report.get("gpu_mojo_parity"):
        gm = report["gpu_mojo_parity"]
        lines.append(f"### Mojo-Parity Hardware-Ceiling Kernels ({gm.get('device', 'Apple Silicon Metal')})")
        lines.append("")
        lines.append("| Kernel | Shape | Taut Tile-IR | Baseline / Ref | Throughput | Efficiency / Parity |")
        lines.append("| --- | --- | ---: | ---: | ---: | ---: |")
        for g in gm.get("gemm_f16", []):
            lines.append(
                f"| FP16 `simdgroup_float8x8` Tile-IR Autotuned GEMM (`tile_gemm_f16_generated.h`) | `{g['n']}×{g['n']}×{g['n']}` | "
                f"`{g['taut_ms']:.4f} ms` | MPS `{g['mps_ms']:.4f} ms` | "
                f"**`{g['taut_tflops']:.2f} TFLOPS`** (MPS `{g['mps_tflops']:.2f}`) | **`{g['pct_of_mps']:.1f}%` of MPS** (err `{g['max_err']:.4f}`) |"
            )
        if gm.get("rmsnorm_f32"):
            rm = gm["rmsnorm_f32"]
            lines.append(
                f"| Fused FP32 `float4` SIMD RMSNorm (`tile_rmsnorm_generated.h`) | `{rm['shape']}` | "
                f"`{rm['ms']:.4f} ms` | FP64 CPU ref | **`{rm['gbps']:.1f} GB/s`** | err `{rm['max_err']:.6f}` |"
            )
        if gm.get("q4_0_gemv"):
            q4 = gm["q4_0_gemv"]
            lines.append(
                f"| Quantized `Q4_0` GEMV (`tile_q4_0_gemv_generated.h`) | `{q4['shape']}` | "
                f"`{q4['ms']:.4f} ms` | Memory-BW ceiling | **`{q4['gbps']:.1f} GB/s`** | finite verified |"
            )
        lines.append("")

    if report.get("python_nogil"):
        py = report["python_nogil"]
        lines.append("### PEP 703 Free-Threaded No-GIL Python Native Extension Benchmark")
        lines.append("")
        lines.append(
            f"- **Python**: `{py['python_version']}` · `Py_GIL_DISABLED={py['py_gil_disabled_build']}` · "
            f"`gil_after_import={py['gil_enabled_after_import']}` · `mod.gil_not_used()={py['module_gil_not_used']}`"
        )
        lines.append(
            f"- **Extension**: `{py['extension_so_kb']:.1f} KB` native `.so` · `live_objects={py['live_objects_after_stress']}` · "
            f"1T Compute: **`{py['compute_1t_speedup_vs_python']:.1f}×` faster than Pure Python** (`{py['compute_1t_pure_python_ms']:.1f} ms` -> `{py['compute_1t_taut_ms']:.2f} ms`) · "
            f"Zero-Copy Dot Product: **`{py['dot_f64_speedup_vs_python']:.1f}×` faster** (`f64 {py['dot_f64_taut_zerocopy_ms']:.3f} ms` / `f32 {py['dot_f32_taut_zerocopy_ms']:.3f} ms`)"
        )
        lines.append("")
        lines.append("| Threads | Compute Wall | Throughput | Scaling vs 1T | Shared RC + Tensor Stress |")
        lines.append("| ---: | ---: | ---: | ---: | ---: |")
        for nt_str, sc in py.get("scaling_compute", {}).items():
            rc_ms = py.get("scaling_shared_rc", {}).get(nt_str, {}).get("wall_ms", 0.0)
            lines.append(
                f"| {nt_str} | `{sc['wall_ms']:.2f} ms` | `{sc['throughput_mops']:.1f} Mops/s` | **`{sc['scaling_vs_1t']:.2f}×`** | `{rc_ms:.2f} ms` |"
            )
        lines.append("")

    # Section 5: Language Capabilities & Ergonomics Comparison
    lines.append("## 5. Language Capabilities & Ergonomics Comparison")
    lines.append("")
    lines.append("| Dimension | **Taut** | **Rust** | **Go** | **Swift** | **Zig / C** | **MoonBit / Verus / Lean 4** | **Python / Mojo** |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    lines.append(
        "| **Memory Model** | **MVS + Perceus RC + FBIP + `@mem.arena` + Generational `Store`/`Handle` + `phase(store)`** (zero GC, zero `'a`, `live_objects == 0` verified) | "
        "Borrow checker + explicit `'a` lifetimes (zero GC) | Concurrent tri-color GC | ARC (shared mutable reference types) | Manual / explicit allocators | "
        "MoonBit: GC; Verus: Rust borrows; Lean 4: Perceus RC | Python: GC; Mojo: Origin ownership |"
    )
    lines.append(
        "| **Refinements & Formal Contracts** | **First-class built-in** (`where`, `requires`/`ensures`/`old()`, loop `invariant`/`decreases`, **Fail-Closed**) | "
        "External only (Verus / Flux) | None | None | None | Lean 4 / Verus strongest (high proof burden); MoonBit via Why3 | None |"
    )
    lines.append(
        "| **Proof Kernel & Protocol Checking** | **L0 fast + L1 Z3 + zero-dep minimal-TCB proof kernel** + **first-class Quint `.qnt` export** | "
        "External tools | None | None | None | Lean 4 has minimal kernel; Quint is spec-only | None |"
    )
    lines.append(
        "| **Effects & Capability Security** | **Explicit `pure` + fine-grained `io[Fs, Net, Clock, Db, ...]`** + lexical `phase(store)` | "
        "None | None | None | None | Koka/Lean effects; Verus/MoonBit lack `io[Cap]` | None |"
    )
    lines.append(
        "| **Schema / SemVer Evolution** | **Built-in `taut evolve` & `taut pkg` SemVer gate** + SMT-proved bidirectional lenses | "
        "Manual | Manual | Manual | Manual | None | None |"
    )
    lines.append(
        "| **Hardware SIMD & Vectorization** | **First-class `Float32x4`/`Float32x8`/`Float64x4`/`Int32x4`/`Int64x4`/`UInt8x16` + `+,-,*,/,^` operators + 16B zero-alloc bitmasks** across **LLVM AOT (`<N x T>`), Cranelift JIT (`I8X16`/`F32X4`), and Wasm32 (`v128`)**; powers stdlib **16-way SwissTable `Map`**, SIMD JSON/Text scanners, and `nn.dot_f32_simd` | "
        "`std::arch` stable; portable `std::simd` nightly (`hashbrown` SwissTable) | Experimental `simd/archsimd` (`swissmap` in 1.24+) | `SIMD4`/`SIMD16` in stdlib | Zig `@Vector` first-class; C intrinsics | Wasm `v128` (MoonBit) | Mojo `SIMD[DType, width]` first-class |"
    )
    lines.append(
        "| **Single-Source CPU + GPU / AI** | **`@gpu.kernel` / `@gpu.graph`** with E0843 race-free proofs → Metal / CUDA PTX / ROCm HIP / WGSL / SPIR-V / StableHLO / MLIR Linalg+GPU | "
        "External (`rust-gpu` / `cudarc`) | CGO only | Separate MSL shader language | Manual bindings | Limited (Bend 2 pure compute) | Mojo strong on MLIR GPU/MAX |"
    )
    lines.append(
        "| **Typical Binary Size** | **`32.9–51.5 KB`** (matches C `-O3`) | `460–558 KB` | `2.3–3.6 MB` | `~1–5 MB` (runtime libs) | `32.7–49.1 KB` | Varies (WASM/native) | Interpreter / large MAX runtime |"
    )
    lines.append(
        "| **Dev Ergonomics & Feedback** | Go/TS-like syntax, `6 ms` single-file check/JIT, `205 ms` 10k-LOC parallel verify (4,118 proofs) | "
        "High borrow-checker learning curve; slower builds | Very fast builds, simple syntax, GC & verbose errors | Clean syntax, Apple-centric tooling | Fast compile, manual memory | High proof syntax overhead (Lean/Verus) | Python: top UX; Mojo: >1s compiles |"
    )
    lines.append(
        "| **Ecosystem Maturity (Honest Trade-off)** | **Early** (pure-Taut stdlib + C/Python/DLPack/ObjC FFI; small 3P registry) | Very mature | Very mature | Mature (Apple) | Very mature (C) / growing (Zig) | Academic (Lean) / growing (MoonBit) | Python: #1 ecosystem |"
    )
    lines.append("")

    # Section 6: Reproducibility
    lines.append("## 6. How to Reproduce & Update This Tracker")
    lines.append("")
    lines.append("```sh")
    lines.append("# 1. Build release compiler")
    lines.append("cargo build --release --bin taut --locked")
    lines.append("")
    lines.append("# 2. Run the full reproducible suite (updates benchmarks/latest_perf.json + benchmarks/PERFORMANCE.md)")
    lines.append("python3 benchmarks/track.py --reps 5 --include-stage3")
    lines.append("")
    lines.append("# 3. Optional: sync the latest dashboard to GitHub Issue #86 and append a commit snapshot comment")
    lines.append(f"python3 benchmarks/track.py --reps 5 --include-stage3 --sync-issue {issue_number or DEFAULT_ISSUE} --comment-issue")
    lines.append("```")
    lines.append("")
    lines.append(
        f"CI workflow: [`.github/workflows/perf-tracker.yml`]({link_base}.github/workflows/perf-tracker.yml) "
        "(runs on `workflow_dispatch` and weekly schedule)."
    )
    lines.append("")
    return "\n".join(lines)


def render_history_comment(report: dict[str, Any]) -> str:
    meta = report["meta"]
    s = report["cpu_summary"]
    sc = report["compiler_scale"]
    dev = report["dev_loop_and_artifacts"]
    sf = dev["single_file"]
    sz = s["binary_sizes_kb"]["taut"]
    lines = [
        f"### Performance Snapshot — `{meta['git_sha']}` (`{meta['timestamp_utc']}`)",
        "",
        f"- **Host**: `{meta['cpu_brand']}` · `{meta['os_platform']}`",
        f"- **Core 9 CPU Geomean**: `{s['core_9']['taut_vs_c_geomean']:.2f}× C` · `{s['core_9']['taut_vs_rust_geomean']:.2f}× Rust` · `{s['core_9']['taut_vs_go_geomean']:.2f}× Go`",
        f"- **All 15 CPU Geomean**: `{s['all_15']['taut_vs_c_geomean']:.2f}× C` · `{s['all_15']['taut_vs_rust_geomean']:.2f}× Rust` · `{s['all_15']['taut_vs_go_geomean']:.2f}× Go`",
        f"- **Binary Sizes (Taut `-O3`)**: `{fmt_size(sz['min_kb'])} – {fmt_size(sz['max_kb'])}` (median `{fmt_size(sz['median_kb'])}`), compiler `{dev['compiler_binary_mb']:.2f} MB`",
        f"- **10,675-LOC / 4,118-Proof Compiler**: cold parallel check `{sc['timings_ms']['cold_parallel_check']:.1f} ms`, 1-fn edit `{sc['timings_ms']['incremental_1fn_edit_check']:.1f} ms`, warm check `{sc['timings_ms']['warm_unchanged_check_median']:.1f} ms`, cold O2 build `{sc['timings_ms']['cold_aot_build_o2']:.1f} ms`, warm fastbin `{sc['timings_ms']['warm_fastbin_aot_build_o2_median']:.1f} ms`",
        f"- **Single-File Dev Loop (`01_fib.taut`)**: check `{sf['cold_check_ms']:.1f} ms` cold / `{sf['warm_check_ms']:.1f} ms` warm, JIT `{sf['cranelift_jit_run_ms']:.1f} ms`, AOT `-O3` `{sf['cold_aot_o3_build_ms']:.1f} ms`",
    ]
    if dev.get("stage3_bootstrap"):
        lines.append(f"- **Stage-3 Fixed Point**: `{dev['stage3_bootstrap']['total_wall_ms']:.1f} ms` (PASS)")
    return "\n".join(lines) + "\n"


def get_github_token() -> str:
    env_tok = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if env_tok:
        return env_tok.strip()
    return subprocess.check_output(["gh", "auth", "token"], text=True).strip()


def github_api(method: str, path: str, body: dict[str, Any]) -> dict[str, Any]:
    tok = get_github_token()
    cafile = os.environ.get("SSL_CERT_FILE")
    ctx = ssl.create_default_context(cafile=cafile) if cafile else ssl.create_default_context()
    req = urllib.request.Request(
        f"https://api.github.com{path}",
        data=json.dumps(body).encode("utf-8"),
        method=method,
        headers={
            "Authorization": f"Bearer {tok}",
            "Accept": "application/vnd.github+json",
            "Content-Type": "application/json",
            "User-Agent": "taut-perf-tracker",
        },
    )
    with urllib.request.urlopen(req, context=ctx, timeout=30) as resp:
        raw = resp.read()
        return json.loads(raw) if raw else {}


def verify_schema(json_path: Path, md_path: Path) -> int:
    if not json_path.exists():
        print(f"ERROR: missing {json_path}", file=sys.stderr)
        return 1
    if not md_path.exists():
        print(f"ERROR: missing {md_path}", file=sys.stderr)
        return 1
    data = json.loads(json_path.read_text())
    for key in ["meta", "cpu_and_size", "cpu_summary", "compiler_scale", "dev_loop_and_artifacts"]:
        if key not in data:
            print(f"ERROR: missing top-level key `{key}` in {json_path}", file=sys.stderr)
            return 1
    benches = data["cpu_and_size"].get("benchmarks", [])
    if len(benches) < 15:
        print(f"ERROR: expected >= 15 benchmarks in {json_path}, found {len(benches)}", file=sys.stderr)
        return 1
    md = md_path.read_text()
    if data["meta"]["git_sha"] not in md:
        print(f"ERROR: {md_path} does not reference commit {data['meta']['git_sha']}", file=sys.stderr)
        return 1
    print(f"[OK] {json_path.relative_to(ROOT)} & {md_path.relative_to(ROOT)} valid (commit={data['meta']['git_sha']}, 15 benchmarks)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Unified reproducible Taut performance tracker")
    parser.add_argument("--taut", type=Path, help="Path to compiled `taut` release binary")
    parser.add_argument("--warmup", type=int, default=1, help="Warmup rounds for benchmarks/run.py")
    parser.add_argument("--reps", type=int, default=5, help="Interleaved reps for benchmarks/run.py")
    parser.add_argument("--reuse-cpu", type=Path, help="Reuse an existing benchmarks/run.py JSON output")
    parser.add_argument("--reuse-scale", type=Path, help="Reuse an existing run_scale_bench.py JSON output")
    parser.add_argument("--reuse-python-nogil", type=Path, help="Reuse an existing bench_nogil.py JSON output")
    parser.add_argument("--reuse-gpu-mojo", type=Path, help="Reuse an existing mojo_parity/run.py JSON output")
    parser.add_argument("--include-stage3", action="store_true", help="Also time Stage-3 self-host fixed-point verification")
    parser.add_argument("--output-json", type=Path, default=DEFAULT_JSON, help="Path to write JSON snapshot")
    parser.add_argument("--output-md", type=Path, default=DEFAULT_MD, help="Path to write Markdown dashboard")
    parser.add_argument("--no-write", action="store_true", help="Do not overwrite output JSON/MD files")
    parser.add_argument("--repo", default=DEFAULT_REPO, help="GitHub repo (owner/name) for issue sync")
    parser.add_argument("--sync-issue", type=int, help="Update GitHub tracking issue body with latest dashboard")
    parser.add_argument("--comment-issue", action="store_true", help="Also append a timestamped snapshot comment to --sync-issue")
    parser.add_argument("--branch-label", help="Override branch label in metadata (default: current git branch)")
    parser.add_argument("--rerender-from-json", type=Path, help="Re-render Markdown and/or sync issue directly from an existing latest_perf.json")
    parser.add_argument("--verify-schema", action="store_true", help="Validate existing latest_perf.json & PERFORMANCE.md")
    args = parser.parse_args()

    if args.verify_schema:
        return verify_schema(args.output_json, args.output_md)

    if args.rerender_from_json:
        report = json.loads(args.rerender_from_json.read_text())
        md_repo = render_markdown(report, issue_number=args.sync_issue or DEFAULT_ISSUE, link_base="../")
        md_issue = render_markdown(
            report,
            issue_number=args.sync_issue or DEFAULT_ISSUE,
            link_base=f"https://github.com/{args.repo}/blob/main/",
        )
        if not args.no_write:
            args.output_md.write_text(md_repo)
            print(f"Re-rendered {args.output_md} from {args.rerender_from_json}")
        if args.sync_issue:
            print(f"Syncing updated dashboard to {args.repo}#{args.sync_issue}...")
            github_api("PATCH", f"/repos/{args.repo}/issues/{args.sync_issue}", {"body": md_issue})
            if args.comment_issue:
                comment = render_history_comment(report)
                github_api("POST", f"/repos/{args.repo}/issues/{args.sync_issue}/comments", {"body": comment})
        return 0

    taut_bin = find_taut_bin(args.taut)

    with tempfile.TemporaryDirectory(prefix="taut-track-") as tmp:
        tmp_dir = Path(tmp)

        if args.reuse_cpu:
            cpu_data = json.loads(args.reuse_cpu.read_text())
        else:
            cpu_json = tmp_dir / "cpu.json"
            print("[1/3] Running cross-language CPU & binary-size suite (16 workloads: C / Rust / Go / Taut)...")
            run_cmd(
                [
                    sys.executable,
                    str(BENCH_DIR / "run.py"),
                    "--warmup",
                    str(args.warmup),
                    "--reps",
                    str(args.reps),
                    "--save",
                    str(cpu_json),
                ]
            )
            cpu_data = json.loads(cpu_json.read_text())

        if args.reuse_scale:
            scale_data = json.loads(args.reuse_scale.read_text())
        else:
            scale_json = tmp_dir / "scale.json"
            print("[2/3] Running 10,675-LOC / 4,118-proof compiler scalability suite...")
            run_cmd(
                [
                    sys.executable,
                    str(BENCH_DIR / "compiler_scale/run_scale_bench.py"),
                    "--taut",
                    str(taut_bin),
                    "--json",
                    str(scale_json),
                ]
            )
            scale_data = json.loads(scale_json.read_text())

        print("[3/3] Measuring single-file dev loop, real-app artifacts" + (" & Stage-3 fixed point..." if args.include_stage3 else "..."))
        dev_data = measure_dev_loop_and_artifacts(taut_bin, include_stage3=args.include_stage3)

        python_nogil_data = None
        if args.reuse_python_nogil and args.reuse_python_nogil.exists():
            python_nogil_data = json.loads(args.reuse_python_nogil.read_text())

        gpu_mojo_data = None
        if args.reuse_gpu_mojo and args.reuse_gpu_mojo.exists():
            gpu_mojo_data = json.loads(args.reuse_gpu_mojo.read_text())
        elif platform.system() == "Darwin" and (BENCH_DIR / "gpu/mojo_parity/run.py").exists():
            gm_json = tmp_dir / "gpu_mojo.json"
            res = run_cmd([sys.executable, str(BENCH_DIR / "gpu/mojo_parity/run.py"), "--json", str(gm_json)], check=False)
            if res.returncode == 0 and gm_json.exists():
                gpu_mojo_data = json.loads(gm_json.read_text())

    git_sha = first_line(["git", "-C", str(ROOT), "rev-parse", "--short=7", "HEAD"])
    git_full = first_line(["git", "-C", str(ROOT), "rev-parse", "HEAD"])
    git_branch = args.branch_label or first_line(["git", "-C", str(ROOT), "rev-parse", "--abbrev-ref", "HEAD"])

    report: dict[str, Any] = {
        "schema_version": 1,
        "meta": {
            "git_sha": git_sha,
            "git_full_sha": git_full,
            "git_branch": git_branch,
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "cpu_brand": detect_cpu_brand(),
            "cpu_cores": os.cpu_count() or 1,
            "ram_gb": detect_ram_gb(),
            "os_platform": platform.platform(),
            "toolchains": {
                "c": cpu_data["meta"].get("c", first_line(["clang", "--version"])),
                "rust": cpu_data["meta"].get("rust", first_line(["rustc", "--version"])),
                "go": cpu_data["meta"].get("go", first_line(["go", "version"])),
                "taut": cpu_data["meta"].get("taut", f"taut ({taut_bin.name})"),
            },
        },
        "cpu_summary": compute_cpu_summaries(cpu_data),
        "cpu_and_size": cpu_data,
        "compiler_scale": scale_data,
        "dev_loop_and_artifacts": dev_data,
        "gpu_mojo_parity": gpu_mojo_data,
        "python_nogil": python_nogil_data,
    }

    md_repo = render_markdown(report, issue_number=args.sync_issue or DEFAULT_ISSUE, link_base="../")
    md_issue = render_markdown(
        report,
        issue_number=args.sync_issue or DEFAULT_ISSUE,
        link_base=f"https://github.com/{args.repo}/blob/main/",
    )

    if not args.no_write:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2) + "\n")
        args.output_md.write_text(md_repo)
        print(f"Wrote {args.output_json} and {args.output_md}")

    if args.sync_issue:
        print(f"Syncing latest dashboard to {args.repo}#{args.sync_issue}...")
        github_api("PATCH", f"/repos/{args.repo}/issues/{args.sync_issue}", {"body": md_issue})
        if args.comment_issue:
            comment = render_history_comment(report)
            github_api("POST", f"/repos/{args.repo}/issues/{args.sync_issue}/comments", {"body": comment})
            print(f"Posted snapshot comment to {args.repo}#{args.sync_issue}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
