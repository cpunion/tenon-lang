# Tenon vs C / Rust / Go — Core Language & Standard Library Container Performance Report

## 1. Test Environment & Methodology

- **Hardware / OS**: Apple Silicon M4 Max, macOS (`arm64`)
- **Toolchains**:
  - **C**: `Homebrew clang version 22.1.8` (`clang -O3`)
  - **Rust**: `rustc 1.100.0 (0ef1bc386 2026-11-09)` (`rustc -C opt-level=3`)
  - **Go**: `go version go1.27.3 darwin/arm64` (`go build`)
  - **Tenon**: LLVM 22 `-O3` ThinLTO AOT (`tenon check` L0/L1 formal verification + `tenon build --opt O3`)
- **Measurement Protocol**:
  - Executed via [benchmarks/run.py](run.py) (`python3 benchmarks/run.py --reps 7 --save benchmarks/results_core_and_containers.json`).
  - **Metric**: Per-process CPU time (`os.wait4` `ru_utime + ru_stime`, ms), **1 warmup + 7 round-by-round interleaved timed iterations** across all 4 languages to eliminate thermal/load drift.
  - **Correctness**: Exact 64-bit checksum equality verified across all 4 languages on all 15 benchmarks; Tenon additionally verifies all static L0/L1 contracts and reports Perceus `live_objects == 0` on every benchmark.

---

## 2. Core Language Baseline (9 Benchmarks: `01_fib` – `09_mpmc_threads`)

| Benchmark | Workload | C (`-O3`) | Rust (`-O3`) | Go | Tenon (`-O3`) | Tenon / C | Tenon / Rust | Tenon / Go | Tenon Size |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `01_fib` | Recursive `fib(40)` | 253.80 ms | 243.25 ms | 334.49 ms | **239.69 ms** | `0.94×` | `0.99×` | `0.72×` | 33.1 KB |
| `02_compute_loop` | 100M SplitMix64 scalar/bitwise loop | 89.26 ms | 94.19 ms | 124.85 ms | **87.44 ms** | `0.98×` | `0.93×` | `0.70×` | 33.1 KB |
| `03_sieve` | Sieve of Eratosthenes (`1M × 5`) | 11.15 ms | 11.39 ms | 18.17 ms | **11.30 ms** | `1.01×` | `0.99×` | `0.62×` | 33.4 KB |
| `04_hashmap` | 50k String `Map[Text, Text]` (set/upd/get/del) | 23.15 ms | 23.86 ms | 22.20 ms | **22.18 ms** | `0.96×` | `0.93×` | `1.00×` | 34.4 KB |
| `05_json` | 5k nested JSON parse + access + stringify | 8.95 ms | 8.84 ms | 21.69 ms | **9.74 ms** | `1.09×` | `1.10×` | `0.45×` | 51.0 KB |
| `06_dyn_dispatch` | 5M dynamic interface vtable calls | 7.67 ms | 7.83 ms | 11.04 ms | **7.73 ms** | `1.01×` | `0.99×` | `0.70×` | 33.7 KB |
| `07_simd_dot` | 51.2M 4-wide SIMD `Float64x4` dot products | 50.90 ms | 53.44 ms | 56.72 ms | **55.10 ms** | `1.08×` | `1.03×` | `0.97×` | 33.5 KB |
| `08_packet_codec` | 20M `@packed` + bitfield binary codec | 49.37 ms | 52.47 ms | 38.47 ms | **51.72 ms** | `1.05×` | `0.99×` | `1.34×` | 33.7 KB |
| `09_mpmc_threads` | 4-thread parallel compute + MPMC channel | 95.25 ms | 91.83 ms | 134.95 ms | **93.35 ms** | `0.98×` | `1.02×` | `0.69×` | 51.8 KB |

**Core Language Takeaway**: Across all 9 core language benchmarks, Tenon LLVM AOT (`-O3`) achieves a geometric mean of **`1.01×` C (`-O3`)**, **`0.99×` Rust (`-O3`)**, and **`0.76×` Go** (~1.32× faster than Go), while producing ~33–52 KB standalone native binaries with static formal verification.

---

## 3. Standard Library Containers & Algorithms (6 Benchmarks: `11` – `16`)

All 6 Tenon container benchmarks directly import and execute Tenon's pure-Tenon standard library (`std/collections/{map,algo,deque,heap,ordered_map}.tn` + flat POD `List[Order]` + `std/random/rng.tn`).

| Benchmark | Stdlib Container & Workload | C (`-O3`) | Rust (`-O3`) | Go | Tenon (`-O3`) | Tenon / C | Tenon / Rust | Tenon / Go | Tenon Allocs / COW / Live |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `11_int_hashmap` | `Map[Int, Int]` 200k set + 50k upd + 400k get + 100k del + 200k get | 19.39 ms | 22.14 ms¹ | 35.29 ms | **30.44 ms** | `1.57×` | `1.37×`¹ | `0.86×` | `24` / `0` / `0` |
| `12_list_sort` | `algo.sort` (`List[Int]` 200k pdqsort/BlockQuicksort) + 100k `lower_bound` | 18.68 ms | 7.39 ms² | 27.70 ms | **16.15 ms** | `0.86×` | `2.19×`² | `0.58×` | `8` / `0` / `0` |
| `13_deque_queue` | `Deque[Int]` 1M alternating push/pop + front/back reads | 3.52 ms | 6.95 ms | 9.76 ms | **5.84 ms** | `1.66×` | `0.84×` | `0.60×` | `13` / `0` / `0` |
| `14_binary_heap` | `MinHeap[Int]` 100k push + 200k pop+push + 100k sorted drain | 20.76 ms | 24.51 ms | 66.62 ms³ | **24.25 ms** | `1.17×` | `0.99×` | `0.36×` | `3` / `0` / `0` |
| `15_ordered_map` | `OrderedMap[Int, Int]` 50k set + 100k get + 25k rem + 2k `floor_key` | 25.45 ms | 19.84 ms⁴ | 46.20 ms | **32.02 ms** | `1.26×` | `1.61×`⁴ | `0.69×` | `13` / `0` / `0` |
| `16_pod_record_vec` | Flat unboxed `List[Order]` (32B POD) 500k push + 5× scan/mutate | 6.89 ms | 7.68 ms | 23.62 ms | **9.16 ms** | `1.33×` | `1.19×` | `0.39×` | `2` / `0` / `0` |

**Container Suite Summary**:
- **6-Container Geometric Mean**: **`1.28×` C (`-O3`)** (improved from `1.64×`), **`1.30×` Rust (`-O3`)** (improved from `1.70×`), and **`0.56×` Go** (improved from `0.73×`; **1.79× faster than Go**, beating Go on all 6/6 container benchmarks!).
- **15-Benchmark Full-Suite Geometric Mean**: **`1.11×` C (`-O3`)**, **`1.11×` Rust (`-O3`)**, and **`0.67×` Go** (**1.49× faster than Go**).
- **Perceus Memory Efficiency**: All 6 container benchmarks report **`cow_clones = 0`**, **`live_objects = 0`**, and `2–24` total heap allocations across 100k–1M operations.

### Before / After Optimization Sprint Comparison (Relative Ratios vs C / Rust / Go)

| Benchmark | Prior Tenon/C -> New Tenon/C | Prior Tenon/Rust -> New Tenon/Rust | Prior Tenon/Go -> New Tenon/Go | Prior Allocs -> New Allocs |
|---|---:|---:|---:|---:|
| `11_int_hashmap` | `1.52× -> 1.57×` | `1.49× -> 1.37×` | `0.99× -> 0.86×` | `75 -> 24` |
| `12_list_sort` | `1.19× -> 0.86×` | `3.05× -> 2.19×` | `0.80× -> 0.58×` | `5 -> 8` |
| `13_deque_queue` | `2.10× -> 1.66×` | `0.97× -> 0.84×` | `0.73× -> 0.60×` | `13 -> 13` |
| `14_binary_heap` | `1.45× -> 1.17×` | `1.20× -> 0.99×` | `0.45× -> 0.36×` | `19 -> 3` |
| `15_ordered_map` | `1.90× -> 1.26×` | `2.51× -> 1.61×` | `1.09× -> 0.69×` | `102 -> 13` |
| `16_pod_record_vec` | `1.83× -> 1.33×` | `1.73× -> 1.19×` | `0.52× -> 0.39×` | `20 -> 2` |

### Transparency Notes on Cross-Language Comparisons

1. **HashMap hasher fairness (`04_hashmap` & `11_int_hashmap`)**:
   - Rust's default `std::collections::HashMap` uses cryptographic SipHash-1-3 (HashDoS-resistant), whereas Tenon's default `Map.new()` and the C baseline use fast non-cryptographic FNV-1a/SplitMix64 (Tenon also offers keyed HashDoS-resistant `Map.with_seed` / `Map.with_random_seed` for untrusted network inputs).
   - On `04_hashmap` (50k `Text -> Text`), Tenon (`22.18 ms`) now runs slightly ahead of C (`23.15 ms`), Rust (`23.86 ms`), and Go (`22.20 ms`).
   - On `11_int_hashmap`, Rust's SIMD 16-way SwissTable remains faster on dense integer probes, while Tenon (`30.44 ms`) beats Go's runtime `map` (`35.29 ms`) by `14%`.
2. **Sort algorithm (`12_list_sort`)**:
   - Tenon's pure-Tenon `algo.sort` now uses **pdqsort with branchless 64-element BlockQuicksort partitioning** and Z3-verified unchecked inner scan loops, beating C's Introsort (`18.68 ms`) by `14%` (`0.86× C`) and Go's `slices.Sort` (`27.70 ms`) by `42%` (`0.58× Go`). Rust's `slice::sort_unstable` (`driftsort`/`ipnsort` with 8-way sorting networks) remains `2.19×` faster (`7.39 ms`).
3. **Go Priority Queue (`14_binary_heap`)**:
   - Go's `container/heap` uses `any` interface boxing (`66.62 ms`). Tenon's monomorphized `MinHeap[Int]` (`24.25 ms`) now beats Rust `BinaryHeap` (`24.51 ms`, `0.99× Rust`) and runs **`2.75×` faster than Go** with only 3 heap allocations.
4. **OrderedMap (`15_ordered_map`)**:
   - Rust's `BTreeMap` (`19.84 ms`) uses 11-key cache-dense B-tree nodes rather than binary AVL nodes (`C AVL 25.45 ms`, `Go AVL 46.20 ms`, `Tenon AVL 32.02 ms`). Switching Tenon's `OrderedMap` to 4-byte `List[Int32]` indices + early-exit AVL rebalancing improved Tenon from `1.90× C` -> **`1.26× C`** and from `1.09× Go` -> **`0.69× Go`**.

---

## 4. Compiler & Stdlib Optimizations Implemented

1. **Consuming In-Place Field `push` / `list_pop_shrink` & Unboxed `Option[Scalar]` Method Fusion** (`llvm_aot.rs`, `lib.rs`):
   - Eliminated spurious O(N) COW clones on `self.xs = push(self.xs, v)` / `list_pop_shrink` and zero-boxed `Option[Scalar]` methods (`unwrap_or`/`is_some`/`is_none`).
2. **Always-Inline LLVM IR Push/Pop Fast Paths + Safe `realloc` Growth** (`llvm_aot_rt.rs`, `llvm_runtime.rs`, `llvm_aot.rs`):
   - Added `@__tn_list_push`, `@__tn_flat_list_push`, `@__tn_flat_pod_list_push`, and `@__tn_list_pop_shrink` (`alwaysinline` in both single-threaded and biased-RC MT modes) with `cold`-marked C fallbacks.
   - Added safe `realloc` growth for uniquely-owned heap `TenonObj` (`rc == 1`, strictly excluding `@arena`/`rc == -2`, static constants, and shared objects), reducing `16_pod_record_vec` from `20 -> 2` allocs and `1.83× -> 1.33× C`.
3. **BitAnd Mask Bounds-Check Elimination & Masked Loop Auto-Invariants** (`checker.rs`, `llvm_aot.rs`):
   - Proved algebraically `0 <= (x & m) <= m < len(buf)` when `0 <= m < len(buf)` and synthesized inductive `0 <= v <= mask` invariants for ring-buffer / hash-probe loops.
   - Wired `proved_safe_indices` unchecked stores and flat 2/4-byte scalar stores into record-field index writes `self.field[i] = v`.
4. **Guarded Loop-Invariant `rc_ensure_unique` Hoisting** (`llvm_aot.rs`):
   - For pure-condition loops mutating `xs[i]` or `self.field[i]` without aliasing, hoists a single `@__tn_rc_ensure_unique` into a guarded preheader (0 COW clones on 0-iteration loops), eliminating per-iteration uniqueness checks in `MinHeap`, `algo.sort`, `OrderedMap`, `Map`, and `Deque`.
5. **Compact 4-Byte `List[Int32]` Backing & Algorithm Upgrades** (`ordered_map.tn`, `map.tn`, `deque.tn`, `algo.tn`):
   - Upgraded `OrderedMap` child/height/path arrays and `Map.buckets` to flat 4-byte `List[Int32]`, added early-exit AVL rebalancing, `@cold`/`@inline` annotations on `Deque`/`Map`/`OrderedMap`, and upgraded `algo.sort` / `algo.sort_by` to branchless 64-element BlockQuicksort / pdqsort with Z3-verified unchecked inner scan loops.

## Shared snapshot update latency

A separate LLVM AOT `-O3` benchmark updates 4,096 integer price levels (32 KiB) using the same index sequence in every mode. Each fresh process times 32,768 updates and checks both the prior snapshot value and the new live value. Six rounds rotate process order. The table gives the median of the six per-process nearest-rank quantiles, including timer and update overhead, on the Apple M4 Max running macOS 27.0.1.

| Snapshot during write | COW clones per process | p99 (ns) | p99.9 (ns) |
|---|---:|---:|---:|
| None | 0 | 42 | 42 |
| Every 16th update | 2,048 | 437.5 | 500 |
| Every update | 32,768 | 542 | 667 |

All 18 processes returned checksum 262,144 with zero live objects at exit. Some unique writes fit within one clock tick and record zero elapsed nanoseconds. These measurements cover single-threaded snapshot retention on this host. The mixed-mode quantiles include all updates. The timing window ends before recording the sample or writing it to stdout.

Reproduce with `python3 benchmarks/snapshots/run.py`. [Benchmark source](snapshots/update.tn) · [Per-trial results](snapshots/results_m4_max.json)
