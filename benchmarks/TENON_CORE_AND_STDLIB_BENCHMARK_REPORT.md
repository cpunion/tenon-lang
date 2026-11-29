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
| `01_fib` | Recursive `fib(40)` | 184.07 ms | 180.31 ms | 238.23 ms | **177.47 ms** | `0.96×` | `0.98×` | `0.74×` | 33.1 KB |
| `02_compute_loop` | 100M SplitMix64 scalar/bitwise loop | 65.76 ms | 65.79 ms | 92.12 ms | **66.00 ms** | `1.00×` | `1.00×` | `0.72×` | 33.1 KB |
| `03_sieve` | Sieve of Eratosthenes (`1M × 5`) | 8.17 ms | 8.28 ms | 13.64 ms | **8.83 ms** | `1.08×` | `1.07×` | `0.65×` | 33.4 KB |
| `04_hashmap` | 50k String `Map[Text, Text]` (set/upd/get/del) | 16.00 ms | 14.50 ms | 15.35 ms | **15.71 ms** | `0.98×` | `1.08×` | `1.02×` | 34.4 KB |
| `05_json` | 5k nested JSON parse + access + stringify | 6.33 ms | 6.09 ms | 14.72 ms | **5.96 ms** | `0.94×` | `0.98×` | `0.40×` | 51.0 KB |
| `06_dyn_dispatch` | 5M dynamic interface vtable calls | 5.14 ms | 5.43 ms | 7.44 ms | **5.18 ms** | `1.01×` | `0.95×` | `0.70×` | 33.7 KB |
| `07_simd_dot` | 51.2M 4-wide SIMD `Float64x4` dot products | 36.78 ms | 37.83 ms | 38.48 ms | **39.17 ms** | `1.06×` | `1.04×` | `1.02×` | 33.5 KB |
| `08_packet_codec` | 20M `@packed` + bitfield binary codec | 37.45 ms | 37.63 ms | 28.13 ms | **37.80 ms** | `1.01×` | `1.00×` | `1.34×` | 33.7 KB |
| `09_mpmc_threads` | 4-thread parallel compute + MPMC channel | 66.66 ms | 66.73 ms | 92.36 ms | **65.90 ms** | `0.99×` | `0.99×` | `0.71×` | 51.8 KB |

**Core Language Takeaway**: Across all 9 core language benchmarks, Tenon LLVM AOT (`-O3`) matches C (`-O3`) and Rust (`-O3`) within **`0.94×–1.08×`** (geometric mean **`1.00×` C**, **`1.01×` Rust**, and **`0.77×` Go** / ~1.30× faster than Go), while producing ~33–52 KB standalone native binaries with static formal verification.

---

## 3. Standard Library Containers & Algorithms (6 New Benchmarks: `11` – `16`)

All 6 Tenon container benchmarks directly import and execute Tenon's pure-Tenon standard library (`std/collections/{map,algo,deque,heap,ordered_map}.tn` + flat POD `List[Order]` + `std/random/rng.tn`).

| Benchmark | Stdlib Container & Workload | C (`-O3`) | Rust (`-O3`) | Go | Tenon (`-O3`) | Tenon / C | Tenon / Rust | Tenon / Go | Tenon Allocs / COW / Live |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `11_int_hashmap` | `Map[Int, Int]` 200k set + 50k upd + 400k get + 100k del + 200k get | 13.55 ms | 13.84 ms¹ | 20.84 ms | **20.61 ms** | `1.52×` | `1.49×`¹ | `0.99×` | `75` / `0` / `0` |
| `12_list_sort` | `algo.sort` (`List[Int]` 200k Introsort) + 100k `lower_bound` | 13.19 ms | 5.16 ms² | 19.59 ms | **15.74 ms** | `1.19×` | `3.05×`² | `0.80×` | `5` / `0` / `0` |
| `13_deque_queue` | `Deque[Int]` 1M alternating push/pop + front/back reads | 2.27 ms | 4.94 ms | 6.56 ms | **4.77 ms** | `2.10×` | `0.97×` | `0.73×` | `13` / `0` / `0` |
| `14_binary_heap` | `MinHeap[Int]` 100k push + 200k pop+push + 100k sorted drain | 14.09 ms | 17.04 ms | 45.37 ms³ | **20.45 ms** | `1.45×` | `1.20×` | `0.45×` | `19` / `0` / `0` |
| `15_ordered_map` | `OrderedMap[Int, Int]` 50k set + 100k get + 25k rem + 2k `floor_key` | 17.36 ms | 13.15 ms⁴ | 30.19 ms | **32.95 ms** | `1.90×` | `2.51×`⁴ | `1.09×` | `102` / `0` / `0` |
| `16_pod_record_vec` | Flat unboxed `List[Order]` (32B POD) 500k push + 5× scan/mutate | 4.55 ms | 4.81 ms | 16.03 ms | **8.33 ms** | `1.83×` | `1.73×` | `0.52×` | `20` / `0` / `0` |

### Transparency Notes on Cross-Language Comparisons

1. **HashMap hasher fairness (`04_hashmap` & `11_int_hashmap`)**:
   - Rust's default `std::collections::HashMap` uses cryptographic SipHash-1-3 (HashDoS-resistant), whereas Tenon's `std/collections/map.tn` and the C baseline use fast non-cryptographic FNV-1a/SplitMix64.
   - To keep the comparison transparent, we ran a dedicated 7-round interleaved side-check comparing Rust's default SipHash vs Rust's `HashMap` configured with the exact same non-crypto FNV/SplitMix64 `BuildHasher`:
     - **`04_hashmap` (50k `String -> String`)**: C `20.30 ms` | Rust FNV `20.91 ms` | **Tenon `20.93 ms`** | Rust default SipHash `22.16 ms` | Go `25.63 ms`. (String allocation/formatting dominates; Tenon matches Rust+FNV at `1.00×`.)
     - **`11_int_hashmap` (200k `Int -> Int`)**: Rust SwissTable + SplitMix `9.40 ms` | C linear-probing SoA `13.59 ms` | Rust default SipHash `14.51 ms` | **Tenon `21.01 ms`** | Go `21.54 ms`. (With integer keys, Rust's SIMD 16-way SwissTable + SplitMix is `2.23×` faster than Tenon's pure-Tenon linear-probing `Map`, while Tenon matches Go's runtime `map` at `0.98×`.)
2. **Sort algorithm (`12_list_sort`)**:
   - Rust's `slice::sort_unstable` uses `driftsort`/`ipnsort` (branchless block partitioning, `5.16 ms`). Against the same Introsort algorithm in C (`13.19 ms`), Tenon (`15.74 ms`) is `1.19×` C and `1.24×` faster than Go's `slices.Sort` (`19.59 ms`).
3. **Go Priority Queue (`14_binary_heap`)**:
   - Go's standard library `container/heap` uses `any` interface boxing on `Push`/`Pop` (`45.37 ms`). Tenon's monomorphized `MinHeap[Int]` (`20.45 ms`) has zero boxing and runs **`2.22×` faster than Go** (`1.20×` Rust `BinaryHeap`, `1.45×` C).
4. **OrderedMap (`15_ordered_map`)**:
   - Rust's `std::collections::BTreeMap` (`13.15 ms`) uses cache-dense 11-key B-tree nodes rather than binary AVL nodes (`C AVL 17.36 ms`, `Go AVL 30.19 ms`, `Tenon AVL 32.95 ms`). Additionally, C and Go use 4-byte `int32_t` child/height indices (24B metadata/node), whereas Tenon `OrderedMap` currently uses 8-byte `Int` indices (48B metadata/node).

---

## 4. Real Bottlenecks Found & Fixed During Benchmarking

Benchmarking the actual standard library exposed three concrete compiler/stdlib bottlenecks that were fixed in this branch:

1. **Spurious O(N) COW Clones on Record-Field `push` / `list_pop_shrink`** (`crates/tenon-codegen/src/llvm_aot.rs` & `lib.rs`):
   - *Diagnosis*: `self.keys = push(self.keys, k)` and `self.keys = list_pop_shrink(self.keys)` evaluated `self.keys` with an extra `rc_inc` (`rc: 1 -> 2`), forcing an O(N) COW clone on every single append/pop inside `Map`, `Set`, `MinHeap`, `OrderedMap`, `LruCache`, and `Store`.
   - *Fix*: Added consuming in-place field `push` / `list_pop_shrink` / `bytes_*` lowering in both LLVM AOT and Cranelift JIT (preserving full COW isolation when aliased).
   - *Observed Effect* (`std/stdlib_collections_test.tn`): LLVM AOT `cow_clones` dropped **`1,690 -> 16`** (105× reduction, remaining 16 are explicit alias-snapshot tests), `allocs` dropped **`2,297 -> 402`** (`live_objects == 0`).
2. **Boxed `Option[Scalar]` Allocations on `.unwrap_or` / `.is_some` / `.is_none`** (`crates/tenon-codegen/src/llvm_aot.rs`):
   - *Diagnosis*: `dq.pop_front().unwrap_or(0)` and `h.pop().unwrap_or(0)` bypassed the already-emitted `{ i1, i64 }` `.opt_unboxed` entry point and boxed `Some(v)` on the heap (`1,129,109` allocs in `13_deque_queue`, `300,019` allocs in `14_binary_heap`).
   - *Fix*: Fused `f(...).unwrap_or(def)`, `f(...).is_some()`, and `f(...).is_none()` directly onto `@tenon_fn.<f>.opt_unboxed` (`select` / `zext`, zero allocation).
   - *Observed Effect*:
     - `13_deque_queue`: `1,129,109 -> 13` allocs, **`9.27 ms -> 4.77 ms` (1.94× faster, slightly ahead of Rust `VecDeque` `4.94 ms`)**.
     - `14_binary_heap`: `300,019 -> 19` allocs.
     - `15_ordered_map`: `26,788 -> 102` allocs.
3. **Outer-Record Indirection in `MinHeap` Sift Loops & Scratch Lists in `OrderedMap`** (`std/collections/heap.tn`, `std/collections/ordered_map.tn`):
   - *Fix*: Hoisted `heap_sift_down_*` / `heap_sift_up_*` onto `inout data List[T]` (eliminating per-level `self` derefs & `ensure_unique(self)`) and reused 64-slot `path_node`/`path_dir` scratch buffers inside `OrderedMap`.
   - *Observed Effect*: `14_binary_heap` dropped **`27.02 ms -> 20.45 ms` (1.32× faster)**.

---

## 5. Remaining Gap Analysis & Next Optimization Targets

Where Tenon containers still trail C/Rust by `1.4×–2.5×`, the root causes are clear and well-scoped:

| Container | Observed Ratio vs C / Rust | Primary Root Cause | Next Concrete Step |
|---|---|---|---|
| `11_int_hashmap` | `1.52× C`, `2.23× Rust+SplitMix` | Runtime bounds checks on hash-probe indices (`buckets[slot]`, `hashes[idx]`, `keys[idx]`) + linear probing vs SIMD SwissTable | Hoist loop-invariant `ensure_unique` on `inout` locals; evaluate `Int32` bucket indices / SwissTable control bytes |
| `12_list_sort` | `1.19× C`, `3.05× Rust` | Classical Hoare Introsort vs Rust's branchless block-partitioning `driftsort` | Upgrade `std/collections/algo.tn` partitioner to branchless BlockQuicksort / pdqsort |
| `13_deque_queue` | `2.10× C`, `0.97× Rust` | Per-op `ensure_unique` + bounds check on `self.buf[idx]` (`inout self` record indirection) | Loop-invariant uniqueness hoisting + bounds-check elimination from `idx = ... & (cap - 1)` power-of-2 proof |
| `15_ordered_map` | `1.90× C`, `2.51× Rust BTreeMap` | Binary AVL tree (vs cache-dense B-tree) + 8-byte `Int` child/height indices (vs 4-byte `Int32`) + per-level bounds checks | Switch internal AVL `left`/`right`/`height` to flat 4-byte `List[Int32]`, or add `BTreeMap` in Phase 2 |
| `16_pod_record_vec` | `1.83× C`, `1.73× Rust` | External C call `tenon_flat_pod_list_push` per push + `malloc`/`memcpy`/`free` growth (instead of `realloc`) | Fast-path inline capacity check for `tenon_flat_pod_list_push` + `realloc` when uniquely owned (`rc == 1`) |
