# Taut Standard Library (`std/`) — Architecture Blueprint & Roadmap

The Taut Standard Library follows a **layered, pure-Taut-first, formally verified** design:

- **Zero-FFI Core & Collections**: Every data structure (`List` methods, `Map`, `Set`, `Deque`, `MinHeap`/`MaxHeap`, `OrderedMap`, `OrderedSet`, `BitVec`, `LruCache`, `Store`, `Bytes`, `algo`, `math`, `random`, `text`, `unicode`, `path`, `time`, `base64`, `toml`, `args`, `log`, `assert`) is implemented in pure Taut on top of minimal runtime primitives and Perceus COW value semantics.
- **Zero Cyclic RC References**: Tree, cache, and graph containers (`OrderedMap`, `OrderedSet`, `LruCache`, `Store`) use flat parallel index arenas with `free_list` reuse — guaranteeing deterministic deallocation (`live_objects == 0`) with zero GC pauses and zero per-node heap allocations.
- **Refinement Contracts at API Boundaries**: Domain invariants (`NonNegative`, `Positive`, `UnitInterval`, `ByteVal`, `Port`, `SliceRange`, `SafeRelPath`) are verified statically by L0/L1 (Z3) so bounds and division checks are eliminated at compile time wherever proved.
- **Value Semantics with In-Place Reuse**: Mutating container operations take `inout self` (and `mutate self { ... }` when preserving record invariants). When a container is uniquely owned (`rc == 1`), Perceus mutates backing buffers in place; when aliased (`rc > 1`), COW preserves full value isolation.

---

## Layered Module Map & Maturity Matrix

| Layer | Module | Primary Types & APIs | Status | Backing Representation |
|---|---|---|---|---|
| **L0 · Core** | `std/core/types.taut` | `NonNegative`, `Positive`, `NonZero`, `ByteVal`, `HexNibble`, `MaxBytes`, `FiniteFloat`, `NonNegFloat`, `PositiveFloat`, `UnitFloat`, `SliceRange`, byte classifiers, `clamp_non_neg`, `div_exact`, `signum_int` | **Stable** | Refined scalars & POD records |
| **L0 · Core** | `std/core/ops.taut` | `Eq`, `Ord`, `PartialOrd`, `Zero`, `Hash`, `Display`, `Add`/`Sub`/`Mul`/`Div`/`Neg`/`Index`, `Drop`, `StateMachine`, `replay`, `NonNegativeOf[T Zero + PartialOrd]`; ergonomic methods on `List[T]`, `Option[T]`, `Result[T, E]`, `Weak[T]` | **Stable** | Monomorphized static dispatch + associated types + deterministic RAII |
| **L0 · Core** | `std/core/iter.taut` | `Iterator` (`type Item`), `RangeIter`, `ListIter`, `BytesIter`, lazy `TakeIter`/`SkipIter`/`MapIter`/`FilterIter`/`ZipIter`/`EnumerateIter`, `iter_fold`/`iter_collect`/`iter_count`/`iter_any`/`iter_all`/`iter_find`/`iter_nth` | **Stable** | Zero-intermediate-allocation monomorphized lazy adapters |
| **L0 · Core** | `std/core/freestanding.taut` | `@no_heap_alloc` fixed-capacity ring buffer, aligned bump arena arithmetic, IEEE CRC-32 / CRC-16-CCITT, Q16.16 fixed-point | **Stable** | Strictly register/stack-only (`E0701`-verified for `rp2040`/`esp32c3`/bare-metal) |
| **L1 · Collections** | `std/collections/map.taut` | `Map[K Hash + Eq, V]` (`new`, `with_capacity`, `with_seed`, `with_random_seed`, `set`, `insert`, `get`, `get_or`, `has`, `remove`, `keys`, `values`, `extend`, `retain`, `clear`) + `siphash13_bytes_raw` / `siphash13_text` | **Stable** | Compact 4B `List[Int32]` open-addressing + SoA + optional HashDoS keyed hashing |
| **L1 · Collections** | `std/collections/set.taut` | `Set[T Hash + Eq]` (`new`, `with_capacity`, `with_seed`, `with_random_seed`, `insert`, `contains`, `remove`, `union_with`, `intersection`, `difference`, `is_subset`, `is_disjoint`, `items`) | **Stable** | Direct compact 4B `List[Int32]` hash set + optional HashDoS keyed hashing |
| **L1 · Collections** | `std/collections/deque.taut` | `Deque[T]` (`push_front`, `push_back`, `pop_front`, `pop_back`, `front`, `back`, `get`, `get_or`, `set`, `rotate_left`, `rotate_right`, `to_list`) | **Stable** | Power-of-2 ring buffer (`& mask`, BCE-verified) |
| **L1 · Collections** | `std/collections/heap.taut` | `MinHeap[T Ord]`, `MaxHeap[T Ord]` (`from_list` O(n) Floyd, `push`, `pop`, `peek`, `replace`, `into_sorted_list`, `clear`) | **Stable** | Array-backed binary heap (hole-sifting) |
| **L1 · Collections** | `std/collections/ordered_map.taut` | `OrderedMap[K Ord, V]` (`get`, `get_or`, `set`, `remove`, `min_entry`, `max_entry`, `floor_key`, `ceil_key`, `range_keys`, `keys`, `values`) | **Stable** | Flat-arena 4B `List[Int32]` iterative AVL tree (early-exit rebalance, zero cycles) |
| **L1 · Collections** | `std/collections/ordered_set.taut` | `OrderedSet[T Ord]` (`new`, `from_list`, `insert`, `contains`, `remove`, `min_item`, `max_item`, `floor`, `ceil`, `range`, `union_with`, `intersection`, `difference`, `to_list`) | **Stable** | Thin balanced sorted set backed by `OrderedMap[T, Bool]` |
| **L1 · Collections** | `std/collections/bitvec.taut` | `BitVec` (`new`, `with_bits`, `filled`, `get`, `set`, `clear_bit`, `toggle`, `push_bit`, `count_ones`, `count_zeros`, `any`, `all`, `first_set`, `and_with`, `or_with`, `xor_with`, `not_in_place`, `to_indices`) | **Stable** | Compact 64-bit word-packed bitset (`popcnt`/`ctz`, automatic tail masking) |
| **L1 · Collections** | `std/collections/lru.taut` | `LruCache[K Hash + Eq, V]` (`new`, `get`, `peek`, `put` -> evicted `Option[(K, V)]`, `remove`, `keys_mru`, `clear`) | **Stable** | `Map[K, Int]` + flat doubly-linked arena |
| **L1 · Collections** | `std/collections/store.taut` | `Store[T]`, `Handle` (`insert`, `get`, `set`, `remove`, `is_valid`, `values`, `clear`) | **Stable** | Dense Generational SlotMap (O(1), ABA-safe, immediate RC release on `remove` & `clear`) |
| **L1 · Collections** | `std/collections/bytes.taut` | `Bytes`, `BytesSlice` (`from_text`, `append`, `equals`, `find_byte`, `to_hex`, `from_hex`, LE/BE `u16`/`u32`/`u64` I/O) | **Stable** | Compact 1-byte RC buffer + zero-copy slice |
| **L1 · Algorithms** | `std/collections/algo.taut` | `sort[T Ord]`, `sort_by[T]`, `binary_search`, `lower_bound`, `upper_bound`, `is_sorted`, `dedup`, `min_item`, `max_item` | **Stable** | Pattern-Defeating BlockQuicksort (`pdqsort`, branchless 64-elem partition, Heapsort fallback) |
| **L1 · Numerics** | `std/math/math.taut`, `numerics.taut`, `linalg.taut`, `fft.taut`, `decimal.taut` | Overloaded & variadic `abs`/`min`/`max`/`clamp`/`sqrt`/`floor`/`ceil`/`round`/`sum`/`mean`, `variance`, integer/bit intrinsics, Array-API dtype promotion (`promote_dtype`), `matmul_f32_contract`, Kahan reduction, `ExecutionPlan`/`StageReceipt`, dense `lu_solve`/`cholesky_solve` with scaled residual, Cooley-Tukey `fft_radix2`/`dft_reference`, fixed-point `Decimal` | **Stable** | Pure Taut + hardware bit intrinsics + Z3 contracts |
| **L1 · Random** | `std/random/rng.taut` | `Rng` (`from_seed`, `next_int`, `next_non_neg`, `next_bool`, `next_bounded`, `range_int`, `next_float01`, `shuffle[T]`, `choose[T]`) | **Stable** | Deterministic SplitMix64 (non-crypto; use `std/crypto` for CSPRNG) |
| **L1 · Text** | `std/text/text.taut`, `builder.taut`, `unicode.taut` | `Text` methods, `TextBuilder`, RFC 3629 UTF-8 codec, Unicode SpecialCasing full case folding (`utf8_case_fold`, `utf8_eq_ignore_case`, `utf8_to_upper`), UAX #29 extended grapheme cluster segmentation (`utf8_graphemes`, `utf8_grapheme_count`) | **Stable** | UTF-8 byte buffer + strict RFC 3629 / UAX #29 / SpecialCasing |
| **L1 · Regex** | `std/regex/regex.taut` | Thompson NFA linear-time regex engine (`is_match`, `find`) | **Stable** | Pure Taut NFA (immune to ReDoS) |
| **L1 · SIMD** | `std/simd/simd.taut` | `Float32x4`, `Float64x4`, `Int32x4`, `Int64x4`, `UInt8x16` wrappers | **Stable** | Native LLVM SIMD vector registers |
| **L2 · OS & Time** | `std/os/{env,fs,io,net,path,process,args}.taut` | `Path`, `SafeRelPath`, `CliArgs`, overloaded `io.print`/`println`/`eprintln`, Pythonic `fs.{read,write,open,exists,read_bytes,write_bytes}` + RAII `Drop` streaming `File` (`ByteReader`/`ByteWriter`), FS metadata/dir walk, `set_env`, direct non-shell `exec_args`, RAII `Drop` TCP/UDP/DNS/Unix domain sockets, cross-platform `kqueue`/`epoll`/`WSAPoll` RAII `Reactor` | **Stable (Frozen)** | Pure lexical path & CLI parser + full POSIX/Win32 OS syscall layer + `AtomicInt`-guarded RAII `Drop` |
| **L2 · OS & Time** | `std/time/time.taut` | `Duration`, `Instant`, `DateTime`, `TimeZone` (UTC/Fixed/Local/IANA + US & EU DST), `ZonedDateTime`, Howard Hinnant O(1) civil calendar, `weekday`, `format_rfc3339` / `parse_rfc3339` | **Stable (Frozen)** | Pure Taut calendar & TZ/DST + `time_now_ns`/`time_unix_secs`/`time_local_offset_secs` |
| **L2 · Encoding** | `std/encoding/{json,csv,url,dotenv,base64,toml,compress}.taut` | JSON DOM + `@derive(ToJson, FromJson, JsonSchema)`, RFC 4180 CSV, URL encoding, `.env`, strict RFC 4648 Base64/Base64URL, TOML v1.0 parser, pure Taut RFC 1951/1952/1950 Deflate/GZIP/Zlib (`crc32`, `adler32`, `gzip_compress`/`decompress`, `zlib_compress`/`decompress`) | **Stable (Frozen)** | Pure Taut zero-FFI parsers & codecs (interop-verified with `/usr/bin/gzip`) |
| **L2 · Logging & Testing** | `std/log/log.taut`, `std/testing/assert.taut` | `Logger` (leveled text & JSON + RFC 3339 timestamps), structured assertions (`assert_eq`, `assert_ne`, `assert_approx_eq`, `assert_some_eq`, `assert_ok_eq`, `assert_list_eq`) | **Stable (Frozen)** | Pure Taut |
| **L2 · Crypto** | `std/crypto/crypto.taut` | SHA-256, SHA-1, HMAC-SHA256, PBKDF2, JWT HS256, constant-time compare | **Stable (Frozen)** | Pure Taut |
| **L2 · Concurrency & Async** | `std/sync/{sync,sched}.taut`, `std/net/{reactor,async_net}.taut` | `AtomicInt`, `Mutex[T]`, `Channel[T]`, work-stealing scheduler, `Future[T]`, `CancelToken`, multi-task OS Reactor `AsyncExecutor` (`run_all`, `join2`, `select2`, `with_timeout`, non-blocking timers & TCP I/O) | **Stable (Frozen)** | Native OS threads + CFG stackless coroutines + `kqueue`/`epoll`/`WSAPoll` |
| **L3 · Net & Web (Legacy Base)** | `std/net/*`, `std/web/*`, `std/db/*` | HTTP/1.1, SSE, WebSocket, RAII `Drop` TLS, Router/Middleware, RAII `Drop` SQLite + Postgres + Pool (new domain features evolve in standalone `packages/taut-web`) | **Beta** | Pure Taut protocol logic + thin socket/DB shims |
| **L4 · GPU/AI/UI (Legacy Base)** | `std/gpu/*`, `std/nn/*`, `std/ui/*` | Metal/CUDA/ROCm/Vulkan/TPU HAL, unified PyTorch-style OOP `std/nn` with compile-time `Matrix[R, C]` & `Tensor[R, C]` shape proofs (`Linear`, `SelfAttention`, `TransformerEncoderLayer`, `MixedPrecisionLinear`, `AdamW`, `SGD`, `GradScaler`), DLPack/SafeTensors/GGUF, VDOM/TUI/GPUI/OpenUI (new domain ecosystems evolve in standalone `packages/taut-ai`, `packages/taut-desktop`, `packages/taut-game`) | **Beta** | Tile-IR / Native GPU shims + verified tensor shapes |

---

## Independent First-Party Ecosystem Packages (`packages/`, ADR-0008)

Per [ADR-0008](../docs/adr/0008-stdlib-stability-and-ecosystem-architecture.md), Core `std/` (L0–L2) is frozen for long-term additive-only stability (avoiding Python stdlib bloat and Rust/Go migration churn), while fast-evolving vertical ecosystems live as standalone `taut.toml` packages under root `[workspace]` (`packages/*`), ready to be extracted to independent public or private Git repositories with zero code changes:

| Package | Path | Domain & Formal Verification + Metaprogramming Value |
|---|---|---|
| `taut_ai` | `packages/taut-ai` | Verified dense AI kernels (`ai_dot`, `verified_matmul`, `ai_rmsnorm`, `ai_softmax`, `verified_layernorm`, `ai_gelu`, `verified_adamw_step`), `comptime` tiling, and zero-copy Python C-API (`TautTensor` PEP 3118 + `__dlpack__`) + Node/C++/Rust/Zig polyglot export |
| `taut_web` | `packages/taut-web` | Dependent-invariant `RateLimiter`, injection-safe parameterized `SafeSqlQuery`, `@derive(ToJson, FromJson, JsonSchema)` DTOs, and verified `StateMachine` order workflows |
| `taut_desktop` | `packages/taut-desktop` | Hybrid Native GUI + WebView (`WKWebView`/`WebView2`/`WebKitGTK` C ABI header) with fail-closed `@derive(ToJson, FromJson)` IPC dispatch and deterministic `StateMachine` UI state |
| `taut_game` | `packages/taut-game` | 2D/3D engine core from scratch: GPU-aligned `@repr(C)` math (`Vec2f`/`Vec4f`/`Quatf`/`Mat4f`), `@no_heap_alloc`-proved frame hot paths, Generational `Store` ECS World, fixed-timestep loop, AABB collision & verified `RenderPassSpec` |

---

## API & Style Conventions

1. **Naming**:
   - Constructors: `Type.new()`, `Type.with_capacity(n)`, `Type.with_seed(s)`, `Type.with_random_seed()`, `Type.from_list(xs)`, `Type.from_seed(seed)`.
   - Queries: `len(self) NonNegative`, `is_empty(self) Bool`, `contains` / `has`, `get(key) Option[V]`, `get_or(key, default) V` (zero-Option fast path when desired).
   - Mutations: `inout self` methods (`set`, `remove`, `push`, `pop`, `clear`); pure functional transforms return new values (`union_with`, `intersection`, `difference`, `to_list`).
   - Avoid Taut reserved keywords in method names (e.g., `union_with` instead of `union`, `get` instead of `test`).
2. **Error Handling**:
   - Expected absence -> `Option[T]` (`get`, `pop`, `peek`, `find`, `extension`, `first_set`).
   - Parse / I/O / domain failures -> `Result[T, Text]` (`parse_int`, `parse_rfc3339`, `parse_toml`, `base64_decode`, `utf8_chars`, `Bytes.from_hex`, `SafeRelPath.parse`).
   - Programming bugs / contract violations -> static refinement types (`Positive`, `NonNegative`, `requires lo < hi`) verified at compile time.
3. **Performance Rules for Stdlib Containers**:
   - Keep hot loops allocation-free (reuse scratch buffers inside flat arenas; avoid allocating temporary `List`s per `set`/`get`/`pop`).
   - Prefer 4-byte `List[Int32]` for index/metadata tables (`Map.buckets`, `Set.buckets`, `OrderedMap`, `Store`) and scalar/POD fields so LLVM AOT applies `__sret` return-value optimization, flat unboxed `List[PodRecord]`, and `{ i1, i64 }` unboxed `Option[Scalar]` ABI automatically.

---

## Completed Roadmap Milestones (2026-12)

- **Language-Coupled Zero-Cost Iterators (`std/core/iter.taut`)**: Implemented atop ADR-0004 generic associated types (`Iterator { type Item }`), providing lazy `take`/`skip`/`map`/`filter`/`zip`/`enumerate`/`fold`/`collect`/`any`/`all`/`find`/`nth` without intermediate `List` allocations, integrated across `List.iter()`, `Deque.iter()`, `Map.{iter,keys_iter,values_iter}()`, `Set.iter()`, and O(log n)-space in-order `OrderedMap.iter()` / `OrderedSet.iter()`.
- **Unicode Extended Tables (`std/text/unicode.taut`)**: Implemented Unicode SpecialCasing full case folding (`ß` -> `"ss"`, `ﬁ` -> `"fi"`, Greek final sigma `ς` -> `σ`) and UAX #29 extended grapheme cluster segmentation (CRLF, combining marks, Hangul Jamo/syllables, regional indicator pairs, ZWJ emoji sequences).
- **Freestanding / Embedded Profile (`std/core/freestanding.taut`)**: Implemented formal `@no_heap_alloc` ring buffer, bump arena offset allocator, CRC-16/CRC-32, and Q16.16 fixed-point arithmetic statically verified by Taut's `E0701` checker.
- **General-Purpose Language Completeness (ADR-0007)**: Completed general `for ... in` `Iterator` protocol, `Add`/`Sub`/`Mul`/`Div`/`Neg`/`Index` operator overloading, shared RC-cell mutable closure capture, full OS/FS/UDP/DNS/Unix/Windows `WSAPoll`/GZIP+Zlib/IANA `TimeZone`, `panic(msg)` + zero-alloc stack backtraces, CFG-level `async/await` across arbitrary control flow, deterministic RAII `Drop` + `Weak[T]`, full C ABI by-value `@repr(C)` structs + `c_fn_ptr` callbacks, and package-level incremental `.o` build cache + HTTP/Git remote `taut pkg` registry.
