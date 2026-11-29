# Tenon Standard Library (`std/`) — Architecture Blueprint & Roadmap

The Tenon Standard Library follows a **layered, pure-Tenon-first, formally verified** design:

- **Zero-FFI Core & Collections**: Every data structure (`List` methods, `Map`, `Set`, `Deque`, `MinHeap`/`MaxHeap`, `OrderedMap`, `LruCache`, `Store`, `Bytes`, `algo`, `math`, `random`, `text`, `path`, `time`) is implemented in pure Tenon on top of minimal runtime primitives and Perceus COW value semantics.
- **Zero Cyclic RC References**: Tree, cache, and graph containers (`OrderedMap`, `LruCache`, `Store`) use flat parallel index arenas with `free_list` reuse — guaranteeing deterministic deallocation (`live_objects == 0`) with zero GC pauses and zero per-node heap allocations.
- **Refinement Contracts at API Boundaries**: Domain invariants (`NonNegative`, `Positive`, `UnitInterval`, `ByteVal`, `Port`, `SliceRange`, `SafeRelPath`) are verified statically by L0/L1 (Z3) so bounds and division checks are eliminated at compile time wherever proved.
- **Value Semantics with In-Place Reuse**: Mutating container operations take `inout self` (and `mutate self { ... }` when preserving record invariants). When a container is uniquely owned (`rc == 1`), Perceus mutates backing buffers in place; when aliased (`rc > 1`), COW preserves full value isolation.

---

## Layered Module Map & Maturity Matrix

| Layer | Module | Primary Types & APIs | Status | Backing Representation |
|---|---|---|---|---|
| **L0 · Core** | `std/core/types.tn` | `NonNegative`, `Positive`, `UnitInterval`, `ByteVal`, `Percentage`, `Port`, `SliceRange`, `Ordering`, `clamp_int`, `abs_int`, `signum_int`, `min_int`, `max_int` | **Stable** | Refined scalars & POD records |
| **L0 · Core** | `std/core/ops.tn` | `Eq`, `Ord`, `Hash`, `Display` (+ impls for `Int`/`Bool`/`Float`/`Text`); ergonomic methods on `List[T]`, `Option[T]`, `Result[T, E]` | **Stable** | Monomorphized static dispatch |
| **L1 · Collections** | `std/collections/map.tn` | `Map[K Hash + Eq, V]` (`new`, `with_capacity`, `set`, `get`, `get_or`, `has`, `remove`, `keys`, `values`, `entries`, `extend`, `clear`) | **Stable** | Compact open-addressing + index table (insertion-ordered) |
| **L1 · Collections** | `std/collections/set.tn` | `Set[T Hash + Eq]` (`new`, `with_capacity`, `insert`, `contains`, `remove`, `union_with`, `intersection`, `difference`, `is_subset`, `is_disjoint`, `to_list`) | **Stable** | Direct compact open-addressing hash set |
| **L1 · Collections** | `std/collections/deque.tn` | `Deque[T]` (`push_front`, `push_back`, `pop_front`, `pop_back`, `front`, `back`, `get`, `get_or`, `set`, `rotate_left`, `rotate_right`, `to_list`) | **Stable** | Power-of-2 ring buffer (`& mask`) |
| **L1 · Collections** | `std/collections/heap.tn` | `MinHeap[T Ord]`, `MaxHeap[T Ord]` (`from_list` O(n) Floyd, `push`, `pop`, `peek`, `replace`, `into_sorted_list`, `clear`) | **Stable** | Array-backed binary heap (hole-sifting) |
| **L1 · Collections** | `std/collections/ordered_map.tn` | `OrderedMap[K Ord, V]` (`get`, `get_or`, `set`, `remove`, `min_entry`, `max_entry`, `floor_key`, `ceil_key`, `range_keys`, `keys`, `values`) | **Stable** | Flat-arena iterative AVL tree (zero cycles) |
| **L1 · Collections** | `std/collections/lru.tn` | `LruCache[K Hash + Eq, V]` (`new`, `get`, `peek`, `put` -> evicted `Option[(K, V)]`, `remove`, `keys_mru`, `clear`) | **Stable** | `Map[K, Int]` + flat doubly-linked arena |
| **L1 · Collections** | `std/collections/store.tn` | `Store[T]`, `Handle` (`insert`, `get`, `set`, `remove`, `is_valid`, `values`, `clear`) | **Stable** | Generational SlotMap (O(1), ABA-safe) |
| **L1 · Collections** | `std/collections/bytes.tn` | `Bytes`, `BytesSlice` (`from_text`, `append`, `equals`, `find_byte`, `to_hex`, `from_hex`, LE/BE `u16`/`u32`/`u64` I/O) | **Stable** | Compact 1-byte RC buffer + zero-copy slice |
| **L1 · Algorithms** | `std/collections/algo.tn` | `sort[T Ord]`, `sort_by[T]`, `binary_search`, `lower_bound`, `upper_bound`, `is_sorted`, `dedup_sorted`, `min_item`, `max_item` | **Stable** | Iterative Introsort (median-of-3 Hoare + Heapsort fallback + Insertion sort) |
| **L1 · Numerics** | `std/math/math.tn` | `gcd`, `lcm`, `is_pow2`, `next_pow2`, `ilog2`, `ipow`, `div_ceil`, `div_floor`, `mod_euclid`, `midpoint`, `bit_count`, `leading_zeros`, `trailing_zeros`, `sqrt_float`, `floor_float`, `ceil_float`, `round_float`, `lerp`, `approx_eq`, `mean_float`, `variance_float` | **Stable** | Pure Tenon + hardware bit intrinsics (`clz`/`ctz`/`popcnt`) |
| **L1 · Numerics** | `std/math/decimal.tn` | Fixed-point `Decimal` financial arithmetic | **Stable** | Scaled `Int` with Z3 overflow guards |
| **L1 · Random** | `std/random/rng.tn` | `Rng` (`from_seed`, `next_int`, `next_non_neg`, `next_bool`, `next_bounded`, `range_int`, `next_float01`, `shuffle[T]`, `choose[T]`) | **Stable** | Deterministic SplitMix64 (non-crypto; use `std/crypto` for CSPRNG) |
| **L1 · Text** | `std/text/text.tn`, `builder.tn` | `Text` methods (`slice`, `trim*`, `starts_with`/`ends_with`, `strip_prefix`/`strip_suffix`, `find`/`rfind`, `split`, `lines`, `join_text`, `replace_*`, `to_ascii_*`, `repeat`, `pad_*`, `parse_int`/`parse_float`), `TextBuilder` | **Stable** | UTF-8 byte buffer (`buf_new` O(n) builder) |
| **L1 · Regex** | `std/regex/regex.tn` | Thompson NFA linear-time regex engine (`is_match`, `find`) | **Stable** | Pure Tenon NFA (immune to ReDoS) |
| **L1 · SIMD** | `std/simd/simd.tn` | `Float32x4`, `Float64x4`, `Int32x4`, `Int64x4`, `UInt8x16` wrappers | **Stable** | Native LLVM SIMD vector registers |
| **L2 · OS & Time** | `std/os/{env,fs,io,net,path,process}.tn` | `Path` (`join`, `parent`, `file_name`, `file_stem`, `extension`, `with_extension`, `normalize`, `is_absolute`, `shell_quote`), `SafeRelPath`, FS/Env/Process/IO | **Stable** | Pure lexical path + thin OS syscall layer |
| **L2 · OS & Time** | `std/time/time.tn` | `Duration`, `Instant`, `DateTime`, Howard Hinnant O(1) civil calendar, `weekday`, `format_rfc3339` / `parse_rfc3339`, monotonic clocks | **Stable** | Pure Tenon calendar + `time_now_ns`/`time_now_ms` |
| **L2 · Encoding** | `std/encoding/{json,csv,url,dotenv}.tn` | JSON DOM + `@derive(ToJson, FromJson, JsonSchema)`, RFC 4180 CSV, URL percent/query encoding, `.env` | **Stable** | Pure Tenon zero-FFI parsers |
| **L2 · Crypto** | `std/crypto/crypto.tn` | SHA-256, HMAC-SHA256, constant-time compare, hex/base64 helpers | **Stable** | Pure Tenon |
| **L2 · Concurrency** | `std/sync/{sync,sched}.tn` | `AtomicInt`, `Mutex[T]`, `Channel[T]`, work-stealing scheduler | **Stable** | Native OS threads + lock-free / MPMC runtime |
| **L3 · Net & Web** | `std/net/*`, `std/web/*`, `std/db/*` | Reactor (`kqueue`/`epoll`), HTTP/1.1, SSE, WebSocket, TLS, Router/Middleware, SQLite + Postgres + Pool | **Beta** | Pure Tenon protocol logic + thin socket/DB shims |
| **L4 · GPU/AI/UI** | `std/gpu/*`, `std/nn/*`, `std/ui/*` | Metal/CUDA/ROCm/Vulkan/TPU HAL, Tensor/Autograd/GGUF/Safetensors, VDOM/TUI/GPUI/OpenUI | **Beta** | Tile-IR / Native GPU shims + verified tensor shapes |

---

## API & Style Conventions

1. **Naming**:
   - Constructors: `Type.new()`, `Type.with_capacity(n)`, `Type.from_list(xs)`, `Type.from_seed(seed)`.
   - Queries: `len(self) NonNegative`, `is_empty(self) Bool`, `contains` / `has`, `get(key) Option[V]`, `get_or(key, default) V` (zero-Option fast path when desired).
   - Mutations: `inout self` methods (`set`, `remove`, `push`, `pop`, `clear`); pure functional transforms return new values (`union_with`, `intersection`, `difference`, `to_list`).
   - Avoid Tenon reserved keywords in method names (e.g., `union_with` instead of `union`).
2. **Error Handling**:
   - Expected absence -> `Option[T]` (`get`, `pop`, `peek`, `find`, `extension`).
   - Parse / I/O / domain failures -> `Result[T, Text]` (`parse_int`, `parse_rfc3339`, `Bytes.from_hex`, `SafeRelPath.parse`).
   - Programming bugs / contract violations -> static refinement types (`Positive`, `NonNegative`, `requires lo < hi`) verified at compile time.
3. **Performance Rules for Stdlib Containers**:
   - Keep hot loops allocation-free (reuse scratch buffers inside flat arenas; avoid allocating temporary `List`s per `set`/`get`/`pop`).
   - Prefer scalar/POD fields so LLVM AOT applies `__sret` return-value optimization, flat unboxed `List[PodRecord]`, and `{ i1, i64 }` unboxed `Option[Scalar]` ABI automatically.

---

## Planned Next Additions (Roadmap)

### Phase 1 (Near-Term — Ergonomics & Everyday Completeness)
- `std/collections/bitvec.tn`: Compact 64-bit word `BitSet` / `BitVec` (`set`, `clear`, `test`, `count_ones` via `popcnt`, bitwise `and`/`or`/`xor`).
- `std/collections/ordered_set.tn`: Thin zero-overhead wrapper over `OrderedMap[T, Bool]` (or specialized AVL set) for sorted set operations (`min`, `max`, `range`, `floor`, `ceil`).
- `std/encoding/base64.tn` & `std/encoding/toml.tn`: Standard Base64 (RFC 4648 std + URL-safe) and TOML parser (unifying `tenon.toml` config parsing).
- `std/testing/assert.tn`: Structured test assertions (`assert_eq`, `assert_ne`, `assert_approx_eq`, `assert_some`, `assert_ok`) with formatted failure messages.

### Phase 2 (Language-Coupled — Zero-Cost Abstraction & Ergonomics)
- **Iterator Protocol (`std/core/iter.tn`)**: Once language-level associated types / generator-style borrowing lands, unify lazy `map`/`filter`/`take`/`zip`/`fold`/`collect` across `List`, `Deque`, `Map`, `Set`, and `OrderedMap` without intermediate `List` allocations.
- **Unicode (`std/text/unicode.tn`)**: UTF-8 codepoint decoding/validation (`chars`, `is_valid_utf8`), full case folding, and grapheme boundaries (complementing current ASCII byte operations).
- **Structured Logging & CLI (`std/log/log.tn`, `std/os/args.tn`)**: Leveled JSON/text logger and declarative flag parser.

### Phase 3 (Systems & Hardening)
- **HashDoS Protection**: Optional keyed SipHash-1-3 / WyHash hasher mode (`Map.with_random_seed`) for untrusted network-facing hash tables alongside the default fast non-crypto `Hash`.
- **Freestanding / Embedded Subset (`std/core` + `std/math` + `std/collections/bytes`)**: Formal `@no_heap_alloc` / bounded-arena profile for `rp2040` / `esp32c3` / bare-metal targets.
