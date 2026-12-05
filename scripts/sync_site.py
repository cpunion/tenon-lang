#!/usr/bin/env python3
"""Deterministic auto-generator and CI drift guard for Taut's website & README.

Single Sources of Truth -> Auto-Generated Targets:
  1. `std/**/*.taut`                 -> `site/stdlib/index.html`, `site/syntax/index.html` (domain attrs),
                                        `site/references/index.html` (domain attrs), `README.md` (stdlib line)
  2. `crates/taut-syntax/src/lexer.rs` -> `site/syntax/index.html` (keywords/ops), `site/site.js` (highlighter)
  3. `crates/taut-cli/src/main.rs`   -> `site/references/index.html` (CLI subcommands & flags)
  4. `crates/**/*.rs` (error codes)  -> `site/references/index.html` (live error code catalog)
  5. `docs/adr/*.md`                 -> `site/references/index.html` (ADR index)
  6. `benchmarks/latest_perf.json`   -> `site/charts/bench_cpu_languages.svg`, `site/index.html`
                                        (benchmarks intro, cards, GPU/Formal/Python panel, full table),
                                        `README.md` (performance summary)

Usage:
  python3 scripts/sync_site.py           # Regenerate all synced sections & SVG chart
  python3 scripts/sync_site.py --check   # Fail non-zero if any generated section has drifted (CI guard)
"""

from __future__ import annotations

import argparse
import html
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO_URL = "https://github.com/taut-lang/taut"

# Curated category + title + concise summary per std/ namespace.
# Any brand-new std/<ns>/ directory automatically falls back to category="core" and auto-extracted comments.
STDLIB_META: dict[str, tuple[str, str, str]] = {
    "core": (
        "core",
        "Core Primitives & Interfaces",
        "<code>Option</code>, <code>Result</code>, refined types (<code>Positive</code>, <code>NonNegative</code>), <code>Eq</code>/<code>Ord</code>/<code>Hash</code>, <code>StateMachine</code>, and iterators.",
    ),
    "collections": (
        "core",
        "Value-Semantic Collections & Cyclic Graph",
        "Zero-GC 16-way SwissTable <code>Map</code>, 32-way flat-arena B-Tree <code>OrderedMap</code>, 4-ary <code>Heap</code>, ring-buffer <code>Deque</code>, generational <code>Store</code>, and flat-POD <code>CyclicGraph</code>.",
    ),
    "text": (
        "core",
        "Text, Builder & Unicode",
        "SIMD-accelerated scanning, linear-time string builder, UTF-8 rune utilities, splitting, trimming, and formatting.",
    ),
    "math": (
        "core",
        "Math, Numerics, FFT & Linear Algebra",
        "Fixed-precision <code>Decimal</code>, IEEE-754 numerics, radix-2 FFT, verified square roots, and linear algebra kernels.",
    ),
    "encoding": (
        "core",
        "Serialization & Compression",
        "SIMD-scanned JSON, TOML, CSV, Base64, URL encoding, <code>.env</code> parsing, and lossless compression.",
    ),
    "regex": (
        "core",
        "Regular Expressions",
        "Linear-time zero-backtracking regular expression matching and capture groups.",
    ),
    "time": (
        "core",
        "Time, Clocks & Durations",
        "Monotonic and wall clocks, durations, RFC-3339 timestamps, and timezone helpers.",
    ),
    "random": (
        "core",
        "Deterministic PRNG",
        "Seedable SplitMix64 / Xoshiro256** random generators and distribution samplers.",
    ),
    "testing": (
        "core",
        "Assertions & Test Harness",
        "Typed equality assertions, float tolerance checks, and stdlib regression helpers.",
    ),
    "verify": (
        "verify",
        "Formal Verification Attributes",
        "Importable <code>@verify.model_check</code>, <code>@verify.lemma</code>, <code>@verify.checkfree</code>, and <code>@verify.strict_match</code> with compile-time validation.",
    ),
    "lock": (
        "verify",
        "Deadlock-Free Lock Lattice",
        "100% pure-Taut <code>@comptime.check</code> verifier for <code>@lock.lattice</code> and <code>@lock.acquires</code> catching direct and transitive lock inversions (<code>E0953</code>).",
    ),
    "evolve": (
        "verify",
        "Verified Schema Evolution",
        "Importable <code>@evolve.schema</code>, <code>@evolve.field</code>, and <code>@evolve.migration</code> for SMT-proved bidirectional lenses and expand/contract SQL.",
    ),
    "mem": (
        "verify",
        "Memory & Reuse Contracts",
        "Importable <code>@mem.no_heap</code>, <code>@mem.arena</code>, and <code>@mem.fip</code> static allocation and Functional-In-Place reuse contracts.",
    ),
    "ffi": (
        "verify",
        "C-ABI Layout & Linkage",
        "Importable <code>@ffi.repr(C)</code>, <code>@ffi.packed</code>, <code>@ffi.align</code>, <code>@ffi.export</code>, <code>@ffi.link</code>, and <code>@ffi.c_src</code>.",
    ),
    "ai": (
        "ai",
        "100% Pure-Taut LLM & MoE Inference",
        "Cross-backend quantized GGUF LLM &amp; sparse MoE inference (Q4_0/Q4_1/Q6_K/Q8_0), unified Metal/CUDA HAL, streaming CLI, and OpenAI SSE server.",
    ),
    "nn": (
        "ai",
        "Neural Nets, Autograd & GPU Training",
        "PyTorch-style statically shape-checked <code>Linear</code>, <code>TransformerEncoderLayer</code>, reverse-mode autograd, AdamW/AMP training, SafeTensors, GGUF, and DLPack.",
    ),
    "gpu": (
        "ai",
        "Single-Source GPU & Tensor Runtime",
        "<code>@gpu.kernel</code> / <code>@gpu.graph</code> attributes, statically shaped <code>Matrix[R, C]</code>, Metal/MPS, CUDA, Vulkan, ROCm, TPU StableHLO, and GPU windowing.",
    ),
    "simd": (
        "ai",
        "First-Class Hardware SIMD",
        "Portable <code>Float32x4</code>, <code>Float32x8</code>, <code>Float64x4</code>, <code>Int32x4</code>, <code>Int64x4</code>, <code>UInt8x16</code> + 16B bitmask probes across LLVM AOT, Cranelift JIT, and Wasm32 <code>v128</code>.",
    ),
    "os": (
        "systems",
        "OS, Filesystem, Process & Sockets",
        "Files, directories, paths, environment variables, CLI args, subprocesses, stdio, and blocking sockets.",
    ),
    "net": (
        "systems",
        "Async Reactor, HTTP/1.1–2, TLS, WS & SSE",
        "Non-blocking OS reactor, Slowloris-hardened C10K HTTP/1.1, HTTP/2 framing, TLS, WebSockets, and Server-Sent Events.",
    ),
    "db": (
        "systems",
        "SQLite, PostgreSQL, Pools & Typed DDL",
        "Embedded SQLite, PostgreSQL wire client, connection pooling, and <code>@ddl.table</code> / <code>@ddl.col</code> typed schema definitions.",
    ),
    "sync": (
        "systems",
        "Concurrency, Channels, Scheduler & Topology",
        "Mutexes, atomics, MPMC channels, N-way <code>select</code>, structured task scheduling, and pure-Taut <code>@sync.*</code> stream/view topology checks.",
    ),
    "crypto": (
        "systems",
        "Cryptography & Hashing",
        "SHA-256, HMAC, CSPRNG, constant-time equality, and cryptographic building blocks.",
    ),
    "log": (
        "systems",
        "Structured Logging",
        "Zero-allocation leveled structured logging with key-value fields.",
    ),
    "web": (
        "app",
        "Web Application Framework",
        "Typed <code>@web.get</code>/<code>@web.post</code>/<code>@web.ws</code>/<code>@web.sse</code> routing, middleware pipeline, and static asset serving.",
    ),
    "ui": (
        "app",
        "GPU Desktop UI, OpenUI Web & TUI",
        "Unified declarative VDOM, flexbox layout engine, GPU scene graph &amp; font rasterization, native desktop <code>gpui_app</code>, OpenUI Web, and terminal UI.",
    ),
    "interop": (
        "app",
        "Python & Objective-C Native Interop",
        "Dynamic <code>libpython3</code> bridge with zero-copy <code>memoryview</code> / PEP 703 No-GIL support, plus native Apple Objective-C runtime interop.",
    ),
}

NAMESPACE_ORDER = [
    "core", "collections", "text", "math", "encoding", "regex", "time", "random", "testing",
    "verify", "lock", "evolve", "mem", "ffi",
    "ai", "nn", "gpu", "simd",
    "os", "net", "db", "sync", "crypto", "log",
    "web", "ui", "interop",
]

ATTR_DOMAIN_META: dict[str, tuple[str, str, str]] = {
    "std/verify/verify.taut": (
        "import std.verify",
        "<code>fn</code> / <code>impl</code>",
        "Shared-MIR BFS + Tarjan-SCC WF/SF liveness on <code>StateMachine</code>, proof lemmas, bounds-check elimination, and wildcard-free matches",
    ),
    "std/gpu/attr.taut": (
        "import std.nn.gpu (or std.gpu.attr)",
        "<code>fn</code> / <code>record</code>",
        "Static bounds, <code>E0842</code> barrier uniformity &amp; <code>E0843</code> disjoint-write proofs; compiles to Metal, CUDA, Vulkan SPIR-V, WGSL, ROCm, StableHLO &amp; MLIR",
    ),
    "std/ffi/ffi.taut": (
        "import std.ffi",
        "<code>record</code> / <code>union</code> / <code>fn</code>",
        "Deterministic C-ABI layout (<code>size_of</code> / <code>offset_of</code>), stack-promoted SROA on <code>@ffi.packed</code>, symbol export, and native library linking",
    ),
    "std/mem/mem.taut": (
        "import std.mem",
        "<code>fn</code>",
        "Static zero-heap-allocation, arena-scoped allocation, or Functional-In-Place (<code>@mem.fip</code>) constant-space reuse contracts",
    ),
    "std/lock/lock.taut": (
        "import std.lock",
        "<code>enum</code> / <code>fn</code>",
        "Pure-Taut <code>@comptime.check</code> deadlock-free lock lattice verifying direct &amp; transitive call-graph lock ordering (<code>E0953</code>)",
    ),
    "std/evolve/evolve.taut": (
        "import std.evolve",
        "<code>record</code> / <code>pure fn</code>",
        "SMT-verified bidirectional schema evolution lenses, capability compatibility gates, and zero-downtime Expand/Contract SQL generation",
    ),
    "std/sync/topology.taut": (
        "import std.sync.topology as sync",
        "<code>record</code>",
        "Pure-Taut <code>@comptime.check</code> topology solver verifying bounded offline recovery (<code>P2014</code>/<code>P2019</code>) and emitting SyncKernel manifests",
    ),
    "std/web/app.taut": (
        "import std.web.app as web",
        "<code>fn</code>",
        "Declarative HTTP/1.1–2, WebSocket, and Server-Sent Event route registration verified at compile time",
    ),
    "std/db/ddl.taut": (
        "import std.db.ddl",
        "<code>record</code> / field",
        "Typed SQL table, column, primary-key, and uniqueness annotations for SQLite &amp; PostgreSQL migrations",
    ),
}

ERROR_FAMILY_META: list[tuple[str, str, str, str]] = [
    ("E00", "E0001", "Lexer &amp; Syntax", "Lexical/token error or malformed syntax recovered by the parser"),
    ("E01", "E0105&ndash;E0109", "Imports &amp; Resolution", "Private symbol access (<code>E0105</code>), missing module item (<code>E0106</code>), test-only dependency (<code>E0107</code>), unqualified imported symbol (<code>E0108</code>), legacy string-path import rejected (<code>E0109</code>)"),
    ("E02", "E0201&ndash;E0216", "Name, Scope &amp; Attributes", "Undefined symbol, duplicate declaration, immutable reassignment, unknown or unimported attribute (<code>E0216</code>)"),
    ("E03", "E0301&ndash;E0302", "Static Types &amp; Interfaces", "Type mismatch, missing interface method, unsatisfiable trait bound"),
    ("E04", "E0401&ndash;E0443", "Refinements, Contracts &amp; Bounds", "<code>E0410</code> refinement violation, <code>E0411</code>/<code>E0440</code> precondition <code>requires</code> (incl. tensor shape mismatch), <code>E0412</code> postcondition <code>ensures</code>, <code>E0416</code> disjoint cast, <code>E0420+</code> array bounds / div-by-zero / overflow, <code>E0430+</code> loop invariant / termination"),
    ("E05", "E0500&ndash;E0506", "Match &amp; Control Flow", "Non-exhaustive <code>match</code>, wildcard forbidden under <code>@verify.strict_match</code>, invalid <code>return</code> / <code>?</code> propagation"),
    ("E06", "E0601&ndash;E0622", "Purity, <code>io[Cap]</code> Effects &amp; Memory", "Impure call in <code>pure fn</code>, missing <code>io[Cap]</code> capability, <code>@mem.no_heap</code> / <code>@mem.fip</code> / <code>@mem.arena</code> contract violation, <code>phase(store)</code> escape"),
    ("E07", "E0701&ndash;E0704", "Linear Tokens &amp; Ghost", "<code>E0701</code>/<code>E0702</code> linear resource discipline, <strong><code>E0703</code> ghost field non-interference leak</strong>, <code>E0704</code> ghost misuse"),
    ("E08", "E0800&ndash;E0863", "GPU Kernels, Resources &amp; Sync", "<code>E0821</code>/<code>E0822</code> <code>@linear</code> &amp; <code>@must_use</code> violations, <strong><code>E0842</code> GPU barrier uniformity</strong>, <strong><code>E0843</code> GPU disjoint-write race</strong>, <code>E0844</code> portable GPU Float64 rejection, <code>E0860+</code> capability/sandbox rules"),
    ("E09", "E0901&ndash;E0953", "Evolution, Model Checking &amp; Locks", "<code>E0901</code> schema lens law failure, <code>E0950</code> protocol invariant violated, <code>E0951</code> fail-closed <code>Unknown</code>, <code>E0952</code> negative control not triggered, <code>E0953</code> lock lattice inversion"),
    ("M04", "M0401&ndash;M0403", "MIR Hybrid Verifier", "<code>M0401</code> MIR-level static refutation (nested records, ADTs, lists, IEEE-754 floats, <code>inout</code>/<code>old</code>), <code>M0403</code> MIR contract unknown"),
    ("P20", "P2014&ndash;P2019", "Pure-Taut Sync Topology", "Emitted via <code>@comptime.check</code> in <code>std/sync/topology.taut</code> for offline recovery / dead-stream contradictions"),
]

# Contextual keywords & built-in types synced into site/site.js alongside lexer.rs core keywords.
CONTEXTUAL_KEYWORDS = [
    "discard", "requires", "ensures", "decreases", "invariant",
    "ghost", "macro", "attr", "quote", "unquote",
    "forall", "exists", "old", "self", "result",
    "phase", "select", "io",
]

BUILTIN_TYPES = [
    "Int", "Int8", "Int16", "Int32", "Int64",
    "UInt8", "UInt16", "UInt32", "UInt64", "USize",
    "Float", "Float16", "Float32", "Float64", "BFloat16",
    "Float32x4", "Float32x8", "Float64x4", "Int32x4", "Int64x4", "UInt8x16",
    "Bool", "Text", "Bytes", "Unit", "Any", "Self",
    "List", "Map", "Set", "OrderedMap", "OrderedSet", "Deque", "Heap",
    "Store", "Handle", "CyclicGraph",
    "Option", "Result", "Future", "AsyncIterator", "Matrix", "Tensor",
    "StateMachine", "Ptr", "MutPtr", "CVoid",
]


def esc(s: str) -> str:
    return html.escape(str(s), quote=True)


def replace_block(content: str, marker: str, replacement: str, *, style: str = "html") -> str:
    if style == "js":
        begin = f"/* BEGIN AUTO-GENERATED:{marker} */"
        end = f"/* END AUTO-GENERATED:{marker} */"
    else:
        begin = f"<!-- BEGIN AUTO-GENERATED:{marker} -->"
        end = f"<!-- END AUTO-GENERATED:{marker} -->"
    start_idx = content.find(begin)
    end_idx = content.find(end)
    if start_idx == -1 or end_idx == -1 or end_idx < start_idx:
        raise RuntimeError(f"Missing marker pair {begin} ... {end}")
    before = content[: start_idx + len(begin)]
    after = content[end_idx:]
    if "\n" in replacement or style == "js":
        return f"{before}\n{replacement}\n{after}"
    return f"{before}{replacement}{after}"


# ============================================================================
# 1. Extractors from Live Compiler & Stdlib Source Code
# ============================================================================

def extract_lexer_inventory() -> tuple[list[str], list[str], list[str]]:
    lexer_src = (ROOT / "crates/taut-syntax/src/lexer.rs").read_text(encoding="utf-8")
    kw_block_m = re.search(r"let kind = match word \{(.*?)\n\s*_ => TokenKind::Ident", lexer_src, re.S)
    assert kw_block_m, "Failed to parse keyword table in crates/taut-syntax/src/lexer.rs"
    keywords = re.findall(r'"([a-z_]+)"\s*=>\s*TokenKind::', kw_block_m.group(1))

    multi_ops = re.findall(r'rem\.starts_with\("([^"]+)"\)', lexer_src)
    single_ops_block = re.search(r"match ch \{(.*?)other =>", lexer_src, re.S)
    assert single_ops_block, "Failed to parse single-char operators in lexer.rs"
    single_ops = re.findall(r"'(.)'\s*=>\s*\(TokenKind::", single_ops_block.group(1))
    return keywords, multi_ops, single_ops


def extract_std_inventory() -> list[dict]:
    std_root = ROOT / "std"
    dirs = sorted(p.name for p in std_root.iterdir() if p.is_dir())
    ordered = [ns for ns in NAMESPACE_ORDER if ns in dirs] + [ns for ns in dirs if ns not in NAMESPACE_ORDER]

    result = []
    pub_sym_re = re.compile(
        r"^\s*pub\s+(?:(?:pure|async|unsafe|comptime|distinct)\s+)*"
        r"(?:fn|record|enum|union|type|interface|attr|const|macro)\s+([A-Za-z_][A-Za-z0-9_]*)",
        re.M,
    )
    for ns in ordered:
        ns_dir = std_root / ns
        mods = sorted(
            p for p in ns_dir.rglob("*.taut")
            if not p.name.endswith("_test.taut")
        )
        mod_entries = []
        search_tokens: list[str] = [f"std/{ns}", ns]
        fallback_doc = ""
        for m in mods:
            rel_in_ns = m.relative_to(ns_dir).as_posix()
            label = rel_in_ns[:-5]  # strip .taut
            repo_rel = m.relative_to(ROOT).as_posix()
            txt = m.read_text(encoding="utf-8")
            syms = sorted(set(pub_sym_re.findall(txt)))
            mod_entries.append({
                "label": label,
                "repo_rel": repo_rel,
                "symbols": syms,
            })
            search_tokens.append(label)
            search_tokens.extend(syms[:24])
            if not fallback_doc:
                for line in txt.splitlines()[:5]:
                    s = line.strip()
                    if s.startswith("//") and len(s) > 4 and "Standard Library" not in s:
                        fallback_doc = esc(s.lstrip("/").strip())
                        break

        cat, title, summary = STDLIB_META.get(
            ns,
            ("core", f"std/{ns}", fallback_doc or f"Standard library modules under <code>std/{esc(ns)}</code>."),
        )
        # Deduplicate search string while keeping deterministic order
        seen = set()
        uniq_tokens = []
        for t in search_tokens:
            tl = t.lower()
            if tl not in seen:
                seen.add(tl)
                uniq_tokens.append(t)
        result.append({
            "ns": ns,
            "category": cat,
            "title": title,
            "summary": summary,
            "modules": mod_entries,
            "search": " ".join(uniq_tokens),
        })
    return result


def extract_domain_attrs() -> list[dict]:
    attr_re = re.compile(r"^\s*pub\s+attr\s+([A-Za-z_][A-Za-z0-9_]*)\(([^)]*)\)", re.M)
    groups: list[dict] = []
    # Keep deterministic order from ATTR_DOMAIN_META, then any newly discovered files
    std_files = sorted(
        p.relative_to(ROOT).as_posix()
        for p in (ROOT / "std").rglob("*.taut")
        if not p.name.endswith("_test.taut")
    )
    ordered_files = [f for f in ATTR_DOMAIN_META if f in std_files] + [
        f for f in std_files if f not in ATTR_DOMAIN_META
    ]
    for rel in ordered_files:
        txt = (ROOT / rel).read_text(encoding="utf-8")
        found = attr_re.findall(txt)
        if not found:
            continue
        mod_prefix = rel.split("/")[1]
        if rel == "std/web/app.taut":
            mod_prefix = "web"
        elif rel == "std/db/ddl.taut":
            mod_prefix = "ddl"
        elif rel == "std/sync/topology.taut":
            mod_prefix = "sync"
        imp, applies, effect = ATTR_DOMAIN_META.get(
            rel,
            (f"import {rel[:-5].replace('/', '.')}", "<code>fn</code> / <code>record</code>", f"Domain attributes declared in <code>{rel}</code>."),
        )
        groups.append({
            "file": rel,
            "prefix": mod_prefix,
            "import_stmt": imp,
            "applies": applies,
            "effect": effect,
            "attrs": [(name, sig.strip()) for name, sig in found],
        })
    return groups


def extract_cli_commands() -> list[dict]:
    main_rs = (ROOT / "crates/taut-cli/src/main.rs").read_text(encoding="utf-8")
    m = re.search(r'fn print_usage\(\)\s*\{\s*println!\(\s*r#"(.*?)"#\s*\);', main_rs, re.S)
    assert m, "Failed to locate print_usage() in crates/taut-cli/src/main.rs"
    usage = m.group(1)

    lines = usage.splitlines()
    entries: list[tuple[str, str]] = []
    in_usage = False
    cur_cmd_parts: list[str] = []
    cur_desc_parts: list[str] = []

    def flush() -> None:
        if cur_cmd_parts:
            cmd = " ".join(cur_cmd_parts).strip()
            desc = " ".join(cur_desc_parts).strip()
            entries.append((cmd, desc))
            cur_cmd_parts.clear()
            cur_desc_parts.clear()

    for line in lines:
        if line.strip() == "USAGE:":
            in_usage = True
            continue
        if not in_usage or not line.strip():
            continue
        if line.startswith("  taut "):
            flush()
            body = line[2:]
            parts = re.split(r"\s{2,}", body.strip(), maxsplit=1)
            cur_cmd_parts.append(parts[0])
            if len(parts) > 1:
                cur_desc_parts.append(parts[1])
        elif line.startswith("        "):
            stripped = line.strip()
            if stripped.startswith("[") or stripped.startswith("-"):
                cur_cmd_parts.append(stripped)
            else:
                cur_desc_parts.append(stripped)
    flush()

    parsed = []
    for raw_cmd, desc in entries:
        # Split base command + positional args vs bracketed flags
        flag_start = raw_cmd.find("[--")
        alt_flag = raw_cmd.find("[-")
        split_at = min(x for x in (flag_start, alt_flag, len(raw_cmd)) if x >= 0)
        cmd_head = raw_cmd[:split_at].strip()
        flags = raw_cmd[split_at:].strip()
        parsed.append({"cmd": cmd_head, "flags": flags, "desc": desc})
    return parsed


def extract_error_codes() -> dict[str, list[str]]:
    code_re = re.compile(r'"((?:E0|M0)\d{3}|P\d{4})"')
    codes: set[str] = set()
    for p in (ROOT / "crates").rglob("*.rs"):
        txt = p.read_text(encoding="utf-8", errors="ignore")
        codes.update(code_re.findall(txt))
    # Also scan std/ @comptime.check diagnostics (e.g. P2014 / E0953)
    for p in (ROOT / "std").rglob("*.taut"):
        txt = p.read_text(encoding="utf-8", errors="ignore")
        codes.update(code_re.findall(txt))

    grouped: dict[str, list[str]] = {}
    for code in sorted(codes):
        prefix = code[:3]
        grouped.setdefault(prefix, []).append(code)
    return grouped


def extract_adrs() -> list[dict]:
    adr_dir = ROOT / "docs/adr"
    adrs = []
    for p in sorted(adr_dir.glob("*.md")):
        first_line = p.read_text(encoding="utf-8").splitlines()[0].lstrip("#").strip()
        m = re.match(r"(ADR-\d{4})[:：\s\u3000]*(.*)", first_line)
        adr_id = m.group(1) if m else p.stem.upper()
        title = m.group(2).strip() if m and m.group(2).strip() else first_line
        adrs.append({
            "id": adr_id,
            "file": p.relative_to(ROOT).as_posix(),
            "title": title,
        })
    return adrs


# ============================================================================
# 2. Renderers (HTML, JS, SVG, README)
# ============================================================================

def render_stdlib_section(std_ns: list[dict]) -> tuple[str, str]:
    total_ns = len(std_ns)
    total_mods = sum(len(x["modules"]) for x in std_ns)
    counts_inline = f"{total_ns} namespaces &middot; {total_mods} modules"

    cat_counts: dict[str, int] = {}
    for item in std_ns:
        cat_counts[item["category"]] = cat_counts.get(item["category"], 0) + 1

    chips = [
        ("all", f"All ({total_ns})", True),
        ("core", f"Core &amp; Data ({cat_counts.get('core', 0)})", False),
        ("verify", f"Formal, Memory &amp; FFI ({cat_counts.get('verify', 0)})", False),
        ("ai", f"GPU, SIMD &amp; AI ({cat_counts.get('ai', 0)})", False),
        ("systems", f"OS, Net, Sync &amp; DB ({cat_counts.get('systems', 0)})", False),
        ("app", f"Web, UI &amp; Interop ({cat_counts.get('app', 0)})", False),
    ]

    lines = [
        '        <div class="filter-bar">',
        '          <input class="filter-input" type="search" placeholder="Search namespaces, modules, or symbols (e.g. cyclic_graph, llm, map, farkas, http2, gpu)..." aria-label="Search standard library" data-filter-input>',
        '          <div class="filter-chips" role="group" aria-label="Filter by category">',
    ]
    for key, label, pressed in chips:
        pstr = "true" if pressed else "false"
        lines.append(
            f'            <button type="button" class="chip" aria-pressed="{pstr}" data-filter-chip="{key}">{label}</button>'
        )
    lines.extend([
        '          </div>',
        '          <span style="font-family:var(--mono);font-size:.82rem;color:var(--muted);" data-filter-count></span>',
        '        </div>',
        '',
        '        <div class="stdlib-grid">',
    ])

    for item in std_ns:
        ns = item["ns"]
        nmods = len(item["modules"])
        mod_word = "module" if nmods == 1 else "modules"
        lines.extend([
            f'          <article class="stdlib-card" data-filter-item data-category="{item["category"]}" data-search="{esc(item["search"])}">',
            '            <div class="stdlib-head">',
            f'              <span class="language-token">std/{esc(ns)}</span>',
            f'              <a href="{REPO_URL}/tree/main/std/{esc(ns)}">{nmods} {mod_word} &rarr;</a>',
            '            </div>',
            f'            <h3>{esc(item["title"])}</h3>',
            f'            <p class="stdlib-summary">{item["summary"]}</p>',
            '            <div class="mod-pills">',
        ])
        for mod in item["modules"]:
            lines.append(
                f'              <a class="mod-pill" href="{REPO_URL}/blob/main/{esc(mod["repo_rel"])}">{esc(mod["label"])}</a>'
            )
        lines.extend([
            '            </div>',
            '          </article>',
        ])

    lines.append('        </div>')
    return counts_inline, "\n".join(lines)


def render_syntax_lexer_block(keywords: list[str], multi_ops: list[str], single_ops: list[str]) -> str:
    kw_spans = " ".join(f"<code>{esc(k)}</code>" for k in keywords)
    ctx_spans = " ".join(f"<code>{esc(k)}</code>" for k in CONTEXTUAL_KEYWORDS)
    mop_spans = " ".join(f"<code>{esc(o)}</code>" for o in multi_ops)
    sop_spans = " ".join(f"<code>{esc(o)}</code>" for o in single_ops)
    return "\n".join([
        f'          <p><strong>Core reserved keywords ({len(keywords)}, extracted from <code>crates/taut-syntax/src/lexer.rs</code>):</strong><br>{kw_spans}</p>',
        f'          <p><strong>Contextual contract, effect &amp; metaprogramming keywords ({len(CONTEXTUAL_KEYWORDS)}):</strong><br>{ctx_spans}</p>',
        f'          <p><strong>Multi-character operators ({len(multi_ops)}):</strong> {mop_spans}</p>',
        f'          <p><strong>Single-character punctuation &amp; operators ({len(single_ops)}):</strong> {sop_spans}</p>',
    ])


def render_syntax_attrs_block(attr_groups: list[dict]) -> str:
    total_attrs = sum(len(g["attrs"]) for g in attr_groups)
    rows = []
    for g in attr_groups:
        attr_list = " · ".join(
            f"<code>@{esc(g['prefix'])}.{esc(name)}({esc(sig)})</code>" if sig else f"<code>@{esc(g['prefix'])}.{esc(name)}</code>"
            for name, sig in g["attrs"]
        )
        rows.append(
            f'              <tr><td><code>{esc(g["import_stmt"])}</code></td>'
            f'<td>{attr_list}</td>'
            f'<td><a href="{REPO_URL}/blob/main/{esc(g["file"])}"><code>{esc(g["file"])}</code></a></td></tr>'
        )
    return "\n".join([
        f'          <p>All <strong>{total_attrs} importable domain attributes</strong> across <strong>{len(attr_groups)} standard-library modules</strong> (auto-extracted from <code>pub attr</code> declarations in <code>std/</code>):</p>',
        '          <div class="table-wrapper" tabindex="0" role="region" aria-label="Auto-generated importable domain attributes">',
        '            <table class="data-table stack-mobile">',
        '              <thead><tr><th>Import</th><th>Declared <code>pub attr</code> Symbols</th><th>Source</th></tr></thead>',
        '              <tbody>',
        *rows,
        '              </tbody>',
        '            </table>',
        '          </div>',
    ])


def render_site_js_lexer(keywords: list[str]) -> str:
    all_kw = list(dict.fromkeys(keywords + CONTEXTUAL_KEYWORDS))
    def fmt_set(name: str, items: list[str], per_line: int = 8) -> list[str]:
        out = [f"  const {name} = new Set(["]
        for i in range(0, len(items), per_line):
            chunk = ", ".join(f'"{x}"' for x in items[i : i + per_line])
            comma = "," if i + per_line < len(items) else ""
            out.append(f"    {chunk}{comma}")
        out.append("  ]);")
        return out
    return "\n".join(fmt_set("TAUT_KEYWORDS", all_kw) + [""] + fmt_set("TAUT_BUILTIN_TYPES", BUILTIN_TYPES, 6))


def render_references_cli(cli_cmds: list[dict]) -> str:
    rows = []
    for item in cli_cmds:
        flags_html = f"<code>{esc(item['flags'])}</code>" if item["flags"] else "—"
        rows.append(
            f'              <tr><td data-label="Command"><code>{esc(item["cmd"])}</code></td>'
            f'<td data-label="Purpose">{esc(item["desc"])}</td>'
            f'<td data-label="Key Flags">{flags_html}</td></tr>'
        )
    return "\n".join([
        '        <p class="muted" style="font-size:.88rem;margin-top:-.35rem;">Auto-extracted directly from <code>crates/taut-cli/src/main.rs</code> (<code>taut --help</code>) via <code>scripts/sync_site.py</code>.</p>',
        '        <div class="table-wrapper" tabindex="0" role="region" aria-label="Taut CLI commands">',
        '          <table class="data-table stack-mobile">',
        '            <thead>',
        '              <tr><th>Command</th><th>Purpose</th><th>Flags &amp; Options</th></tr>',
        '            </thead>',
        '            <tbody>',
        *rows,
        '            </tbody>',
        '          </table>',
        '        </div>',
    ])


def render_references_errors(grouped: dict[str, list[str]]) -> str:
    total = sum(len(v) for v in grouped.values())
    rows = []
    for prefix, range_html, domain, desc in ERROR_FAMILY_META:
        codes = grouped.get(prefix, [])
        if not codes:
            continue
        code_pills = ", ".join(f"<code>{c}</code>" for c in codes)
        rows.append(
            f'              <tr><td data-label="Code Range"><code>{range_html}</code> <span class="badge badge-neutral" style="margin-left:.25rem;">{len(codes)}</span></td>'
            f'<td data-label="Domain">{domain}</td>'
            f'<td data-label="Diagnostics">{desc}<br><span style="font-size:.8rem;color:var(--muted);">Active codes: {code_pills}</span></td></tr>'
        )
    return "\n".join([
        f'        <p class="muted" style="font-size:.88rem;margin-top:-.35rem;">Auto-scanned across <code>crates/</code> &amp; <code>std/</code>: <strong>{total} active diagnostic codes</strong>.</p>',
        '        <div class="table-wrapper" tabindex="0" role="region" aria-label="Error code families">',
        '          <table class="data-table stack-mobile">',
        '            <thead>',
        '              <tr><th>Code Range</th><th>Domain</th><th>Representative Diagnostics &amp; Active Codes</th></tr>',
        '            </thead>',
        '            <tbody>',
        *rows,
        '            </tbody>',
        '          </table>',
        '        </div>',
    ])


def render_references_attrs(attr_groups: list[dict]) -> str:
    rows = [
        '              <tr><td data-label="Attribute"><code>@test</code> / <code>@ghost</code> / <code>@must_use</code> / <code>@linear</code> / <code>@bitfield</code> / <code>@bits(N)</code> / <code>@derive(...)</code> / <code>@comptime.check</code> / <code>@cfg(...)</code> / <code>@inline</code> / <code>@cold</code> / <code>@preemptible</code></td><td data-label="Applies To">Core (no import)</td><td data-label="Effect">Built-in language attributes for unit tests, erased proof fields (<code>E0703</code>), mandatory use (<code>E0822</code>), linear tokens (<code>E0821</code>), bit-packed layouts, derives, compile-time verification hooks, and target cfg</td></tr>'
    ]
    for g in attr_groups:
        attrs_html = " / ".join(f"<code>@{esc(g['prefix'])}.{esc(name)}</code>" for name, _ in g["attrs"])
        rows.append(
            f'              <tr><td data-label="Attribute">{attrs_html}<br><span style="font-size:.8rem;color:var(--muted);"><code>{esc(g["import_stmt"])}</code></span></td>'
            f'<td data-label="Applies To">{g["applies"]}</td>'
            f'<td data-label="Effect">{g["effect"]}</td></tr>'
        )
    return "\n".join([
        '        <p class="muted" style="font-size:.88rem;margin-top:-.35rem;">Auto-extracted from <code>pub attr</code> declarations across <code>std/**/*.taut</code> + built-in core compiler attributes.</p>',
        '        <div class="table-wrapper" tabindex="0" role="region" aria-label="Taut attributes">',
        '          <table class="data-table stack-mobile">',
        '            <thead>',
        '              <tr><th>Attribute</th><th>Applies To</th><th>Effect</th></tr>',
        '            </thead>',
        '            <tbody>',
        *rows,
        '            </tbody>',
        '          </table>',
        '        </div>',
    ])


def render_references_adrs(adrs: list[dict]) -> str:
    items = [
        f'          <li><a href="{REPO_URL}/blob/main/{esc(a["file"])}">{esc(a["id"])}</a>: {esc(a["title"])}</li>'
        for a in adrs
    ]
    items.append(
        f'          <li>Deep-dive specs: <a href="{REPO_URL}/blob/main/docs/cross-target-semantics.md">Cross-Target Semantics</a> &middot; <a href="{REPO_URL}/blob/main/docs/gpu-bounded-execution.md">GPU Bounded Execution</a> &middot; <a href="{REPO_URL}/blob/main/docs/numerics-and-ml-portability.md">Numerics &amp; ML Portability</a> &middot; <a href="{REPO_URL}/blob/main/benchmarks/PERFORMANCE.md">Live Performance &amp; Formal Verification Dashboard</a></li>'
    )
    return "        <ul>\n" + "\n".join(items) + "\n        </ul>"


def render_bench_cpu_svg(perf: dict) -> str:
    meta = perf["meta"]
    csum = perf["cpu_summary"]
    fc_bench = perf["formal_coverage"]["benchmarks"]["totals"]
    benches = {b["name"]: b for b in perf["cpu_and_size"]["benchmarks"]}
    apps = {a["name"]: a for a in perf["dev_loop_and_artifacts"]["real_apps"]}

    featured = [
        ("12_list_sort", "12_list_sort (pdqsort)"),
        ("15_ordered_map", "15_ordered_map (B-Tree)"),
        ("14_binary_heap", "14_binary_heap (4-ary)"),
        ("11_int_hashmap", "11_int_hashmap (Swiss)"),
        ("04_hashmap", "04_hashmap (50k Str)"),
        ("17_cyclic_graph_churn", "17_cyclic_graph (POD)"),
        ("09_mpmc_threads", "09_mpmc_threads (4T)"),
        ("05_json", "05_json (5k nested)"),
    ]

    # Layout constants
    W, H = 980, 540
    x0 = 204.0
    scale = 122.0  # 1.0x = 122px; 3.0x = 366px -> max bar x = 570 (56px margin inside 626px box)
    max_ratio_vis = 3.0

    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="Taut vs C, Rust, and Go 16-benchmark runtime and binary size comparison">',
        f'<rect x="0.5" y="0.5" width="{W - 1}" height="{H - 1}" rx="12" fill="#f8f7f3" stroke="#d9dbd1"/>',
        f'<text x="26" y="34" font-family="system-ui, -apple-system, BlinkMacSystemFont, \'Segoe UI\', sans-serif" font-size="17.5" font-weight="750" fill="#20241d">Systems &amp; Stdlib Performance ({esc(meta["cpu_brand"])})</text>',
        f'<text x="26" y="54" font-family="system-ui, -apple-system, BlinkMacSystemFont, \'Segoe UI\', sans-serif" font-size="12" fill="#50574a">LLVM 22 -O3 ThinLTO · 16 benchmarks · 0.00% annotations ({fc_bench["zero_annotation_proofs"]:,} auto-proved) · live_objects = 0 · commit {esc(meta["git_sha"])}</text>',
        '<rect x="540" y="22" width="11" height="11" rx="2.5" fill="#a9441d"/>',
        '<text x="556" y="32" font-family="system-ui, -apple-system, BlinkMacSystemFont, \'Segoe UI\', sans-serif" font-size="11.5" font-weight="600" fill="#20241d">Taut -O3</text>',
        '<rect x="648" y="22" width="11" height="11" rx="2.5" fill="#3d4a3a"/>',
        '<text x="664" y="32" font-family="system-ui, -apple-system, BlinkMacSystemFont, \'Segoe UI\', sans-serif" font-size="11.5" font-weight="600" fill="#20241d">C (clang -O3)</text>',
        '<rect x="756" y="22" width="11" height="11" rx="2.5" fill="#768471"/>',
        '<text x="772" y="32" font-family="system-ui, -apple-system, BlinkMacSystemFont, \'Segoe UI\', sans-serif" font-size="11.5" font-weight="600" fill="#20241d">Rust -O3</text>',
        '<rect x="864" y="22" width="11" height="11" rx="2.5" fill="#b2baa9"/>',
        '<text x="880" y="32" font-family="system-ui, -apple-system, BlinkMacSystemFont, \'Segoe UI\', sans-serif" font-size="11.5" font-weight="600" fill="#20241d">Go 1.27</text>',
        # Left panel
        '<rect x="24" y="72" width="602" height="444" rx="8" fill="#ffffff" stroke="#d9dbd1"/>',
        '<text x="40" y="96" font-family="system-ui, -apple-system, BlinkMacSystemFont, \'Segoe UI\', sans-serif" font-size="13.5" font-weight="700" fill="#20241d">Execution Time Relative to C (1.00× = C -O3 · lower is faster)</text>',
    ]

    # Gridlines 0.0x to 3.0x
    for tick in [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]:
        gx = x0 + tick * scale
        if tick == 1.0:
            svg.append(f'<line x1="{gx:.1f}" y1="108" x2="{gx:.1f}" y2="488" stroke="#c98b72" stroke-width="1.4"/>')
        else:
            svg.append(f'<line x1="{gx:.1f}" y1="108" x2="{gx:.1f}" y2="488" stroke="#e8e9e1" stroke-width="1" stroke-dasharray="3,3"/>')
        svg.append(
            f'<text x="{gx:.1f}" y="504" text-anchor="middle" font-family="ui-monospace, SFMono-Regular, Consolas, monospace" font-size="10.5" fill="#50574a">{tick:.1f}×</text>'
        )

    def draw_row(y_top: float, label: str, r_taut: float, r_c: float, r_rust: float, r_go: float, bold: bool = False) -> None:
        fw = "750" if bold else "600"
        svg.append(
            f'<text x="{x0 - 8:.0f}" y="{y_top + 17:.1f}" text-anchor="end" font-family="ui-monospace, SFMono-Regular, Consolas, monospace" font-size="10.8" font-weight="{fw}" fill="#20241d">{esc(label)}</text>'
        )
        bars = [
            (r_taut, "#a9441d", True, "#a9441d"),
            (r_c, "#3d4a3a", False, "#50574a"),
            (r_rust, "#768471", False, "#50574a"),
            (r_go, "#b2baa9", r_go >= 1.35, "#50574a"),
        ]
        for idx, (ratio, fill, show_lbl, lbl_fill) in enumerate(bars):
            by = y_top + idx * 7.5
            clamped = min(ratio, max_ratio_vis)
            bw = max(2.0, clamped * scale)
            svg.append(f'<rect x="{x0:.0f}" y="{by:.1f}" width="{bw:.1f}" height="6" rx="1.8" fill="{fill}"/>')
            if show_lbl:
                suffix = "×" if ratio <= max_ratio_vis else "×▸"
                tx = x0 + bw + 4.5
                svg.append(
                    f'<text x="{tx:.1f}" y="{by + 5.6:.1f}" font-family="ui-monospace, SFMono-Regular, Consolas, monospace" font-size="9.2" font-weight="700" fill="{lbl_fill}">{ratio:.2f}{suffix}</text>'
                )

    y = 114.0
    for key, lbl in featured:
        res = benches[key]["results"]
        c_ms = res["c"]["cpu_median_ms"]
        draw_row(
            y,
            lbl,
            res["taut"]["cpu_median_ms"] / c_ms,
            1.0,
            res["rust"]["cpu_median_ms"] / c_ms,
            res["go"]["cpu_median_ms"] / c_ms,
        )
        y += 37.5

    # Divider before summary geomeans
    svg.append(f'<line x1="36" y1="{y - 2:.1f}" x2="612" y2="{y - 2:.1f}" stroke="#d9dbd1" stroke-width="1"/>')
    y += 5.0

    # Containers (7) geomean
    c7 = csum["containers_6"]
    c7_taut = c7["taut_vs_c_geomean"]
    c7_rust = c7_taut / c7["taut_vs_rust_geomean"]
    c7_go = c7_taut / c7["taut_vs_go_geomean"]
    draw_row(y, f'Containers ({c7["count"]}) Geo-Mean', c7_taut, 1.0, c7_rust, c7_go, bold=True)
    y += 37.5

    # All 16 geomean
    a16 = csum["all_15"]
    a16_taut = a16["taut_vs_c_geomean"]
    a16_rust = a16_taut / a16["taut_vs_rust_geomean"]
    a16_go = a16_taut / a16["taut_vs_go_geomean"]
    draw_row(y, f'All {a16["count"]} Geo-Mean', a16_taut, 1.0, a16_rust, a16_go, bold=True)

    # Right panel: Binary sizes + Formal/Compile pill
    bs = csum["binary_sizes_kb"]
    http_kb = apps["http_rps_bench"]["size_kb"]
    c_med = bs["c"]["median_kb"]
    t_min, t_med, t_max = bs["taut"]["min_kb"], bs["taut"]["median_kb"], bs["taut"]["max_kb"]
    r_min, r_max = bs["rust"]["min_kb"], bs["rust"]["max_kb"]
    g_min, g_max = bs["go"]["min_kb"] / 1024.0, bs["go"]["max_kb"] / 1024.0

    def log_bar(kb: float) -> float:
        # Log10 scale from 10 KB to 4500 KB across 282 px
        v = (math.log10(max(kb, 10.0)) - math.log10(10.0)) / (math.log10(4500.0) - math.log10(10.0))
        return max(12.0, min(282.0, v * 282.0))

    svg.extend([
        '<rect x="642" y="72" width="314" height="444" rx="8" fill="#ffffff" stroke="#d9dbd1"/>',
        '<text x="658" y="96" font-family="system-ui, -apple-system, BlinkMacSystemFont, \'Segoe UI\', sans-serif" font-size="13.5" font-weight="700" fill="#20241d">Native Binary Size (lower is smaller)</text>',
        '<text x="658" y="114" font-family="system-ui, -apple-system, BlinkMacSystemFont, \'Segoe UI\', sans-serif" font-size="11" fill="#50574a">Same 16 compute &amp; stdlib workloads (log-scaled)</text>',
    ])

    size_rows = [
        ("C (-O3)", f'{bs["c"]["min_kb"]:.1f}–{bs["c"]["max_kb"]:.1f} KB', c_med, "#3d4a3a", "#50574a"),
        ("Taut (-O3 ThinLTO)", f"{t_min:.1f}–{t_max:.1f} KB", t_med, "#a9441d", "#a9441d"),
        ("Taut C10K HTTP Server", f"{http_kb:.1f} KB", http_kb, "#c65c32", "#50574a"),
        ("Rust (-O3)", f"{r_min:.0f}–{r_max:.0f} KB", bs["rust"]["median_kb"], "#768471", "#50574a"),
        ("Go 1.27", f"{g_min:.2f}–{g_max:.2f} MB", bs["go"]["median_kb"], "#b2baa9", "#50574a"),
    ]
    sy = 142
    for label, val_txt, kb_val, bar_col, txt_col in size_rows:
        bw = log_bar(kb_val)
        svg.extend([
            f'<text x="658" y="{sy}" font-family="system-ui, -apple-system, BlinkMacSystemFont, \'Segoe UI\', sans-serif" font-size="11.5" font-weight="650" fill="#20241d">{esc(label)}</text>',
            f'<text x="940" y="{sy}" text-anchor="end" font-family="ui-monospace, SFMono-Regular, Consolas, monospace" font-size="11.2" font-weight="700" fill="{txt_col}">{esc(val_txt)}</text>',
            f'<rect x="658" y="{sy + 6}" width="282" height="15" rx="3.5" fill="#e8e9e1"/>',
            f'<rect x="658" y="{sy + 6}" width="{bw:.1f}" height="15" rx="3.5" fill="{bar_col}"/>',
        ])
        sy += 54

    # Summary badges at bottom of right panel
    svg.extend([
        '<rect x="658" y="422" width="282" height="36" rx="6" fill="#fae9de"/>',
        f'<text x="799" y="438" text-anchor="middle" font-family="system-ui, -apple-system, BlinkMacSystemFont, \'Segoe UI\', sans-serif" font-size="11" font-weight="700" fill="#893613">16 Benches: {a16_taut:.2f}× C · {a16["taut_vs_rust_geomean"]:.2f}× Rust · {a16["taut_vs_go_geomean"]:.2f}× Go</text>',
        f'<text x="799" y="452" text-anchor="middle" font-family="ui-monospace, SFMono-Regular, Consolas, monospace" font-size="10" fill="#893613">Median size {t_med:.1f} KB · 14× smaller than Rust · 70× than Go</text>',
        '<rect x="658" y="466" width="282" height="36" rx="6" fill="#e6f2ea"/>',
        f'<text x="799" y="482" text-anchor="middle" font-family="system-ui, -apple-system, BlinkMacSystemFont, \'Segoe UI\', sans-serif" font-size="11" font-weight="700" fill="#1d5430">Zero-Annotation Formal Safety (0.00% annot)</text>',
        f'<text x="799" y="496" text-anchor="middle" font-family="ui-monospace, SFMono-Regular, Consolas, monospace" font-size="10" fill="#1d5430">{fc_bench["zero_annotation_proofs"]:,} auto proofs ({fc_bench["bounds_checks_elided"]} bounds · {fc_bench["overflow_free_ops"]} nsw · {fc_bench["farkas_kernel_audited"]} Farkas)</text>',
        "</svg>",
    ])
    return "\n".join(svg) + "\n"


def render_index_benchmarks(perf: dict) -> dict[str, str]:
    meta = perf["meta"]
    csum = perf["cpu_summary"]
    comp = perf["compile_summary"]
    fc_b = perf["formal_coverage"]["benchmarks"]["totals"]
    fc_s = perf["formal_coverage"]["stdlib_collections"]["totals"]
    scale = perf["compiler_scale"]
    dev = perf["dev_loop_and_artifacts"]
    gpu = perf["gpu_mojo_parity"]
    py = perf["python_nogil"]
    benches = {b["name"]: b["results"] for b in perf["cpu_and_size"]["benchmarks"]}

    a16 = csum["all_15"]
    c7 = csum["containers_6"]
    bs = csum["binary_sizes_kb"]
    gemm2k = [g for g in gpu["gemm_f16"] if g["n"] == 2048][0]
    fa128 = [f for f in gpu["flash_attn_f16"] if f["shape"].endswith("128")][0]
    rms = gpu["rmsnorm_f32"]
    q4 = gpu["q4_0_gemv"]
    http_app = [a for a in dev["real_apps"] if a["name"] == "http_rps_bench"][0]

    intro_html = (
        f'          <p>Measured on {esc(meta["cpu_brand"])} (commit <code>{esc(meta["git_sha"])}</code>): '
        f'<strong>{a16["taut_vs_c_geomean"]:.2f}&times; C (<code>clang -O3</code>)</strong>, '
        f'<strong>{a16["taut_vs_rust_geomean"]:.2f}&times; Rust</strong>, and '
        f'<strong>{a16["taut_vs_go_geomean"]:.2f}&times; Go</strong> (<strong>{1.0 / a16["taut_vs_go_geomean"]:.2f}&times; faster than Go</strong>) '
        f'across all <strong>{a16["count"]} CPU &amp; stdlib benchmarks</strong> with <strong>{bs["taut"]["min_kb"]:.1f}&ndash;{bs["taut"]["max_kb"]:.1f} KB</strong> binaries, '
        f'<strong>{fc_b["zero_annotation_proofs"]:,} zero-annotation auto proofs</strong>, '
        f'<strong>{gemm2k["pct_of_mps"]:.1f}% of Apple MPS</strong> on compiler-generated Metal Tile-IR FP16 GEMM, '
        f'and <strong>{py["compute_1t_speedup_vs_python"]:.1f}&times; / {py["scaling_compute"]["8"]["scaling_vs_1t"]:.2f}&times; 8T</strong> on Python 3.14t No-GIL. '
        f'Live reproducible tracker: <a href="{REPO_URL}/blob/main/benchmarks/PERFORMANCE.md"><code>benchmarks/PERFORMANCE.md</code></a> &middot; <a href="{REPO_URL}/issues/86">Issue #86</a>.</p>'
    )

    def bar_card(title_html: str, sub: str, rows: list[tuple[str, str, float, str]]) -> str:
        mx = max(v for _, _, v, _ in rows) or 1.0
        out = [
            '              <div class="chart-card">',
            f'                <h3>{title_html}</h3>',
            f'                <p class="chart-sub">{sub}</p>',
            '                <div class="bar-list">',
        ]
        for label, val_str, val, cls in rows:
            pct = max(2.0, min(100.0, (val / mx) * 100.0))
            c_attr = f" {cls}" if cls else ""
            lbl_tag = f"<strong>{label}</strong>" if cls == "is-taut" else f"<span>{label}</span>"
            out.append(
                f'                  <div class="bar-row{c_attr}"><div class="bar-meta">{lbl_tag}<span class="val">{val_str}</span></div><div class="bar-track"><div class="bar-fill" style="--pct:{pct:.1f}%;"></div></div></div>'
            )
        out.extend(['                </div>', '              </div>'])
        return "\n".join(out)

    om = benches["15_ordered_map"]
    cg = benches["17_cyclic_graph_churn"]
    js = benches["05_json"]
    mp = benches["09_mpmc_threads"]

    cpu_cards = "\n".join([
        '            <div class="chart-grid">',
        bar_card(
            "32-Way Flat-Arena B-Tree (<code>15_ordered_map</code>)",
            "Insert/lookup/delete · ms (lower is faster)",
            [
                ("Taut (-O3 ThinLTO)", f'{om["taut"]["cpu_median_ms"]:.2f} ms ({om["taut"]["cpu_median_ms"]/om["c"]["cpu_median_ms"]:.2f}&times; C)', om["taut"]["cpu_median_ms"], "is-taut"),
                ("Rust (-O3)", f'{om["rust"]["cpu_median_ms"]:.2f} ms', om["rust"]["cpu_median_ms"], ""),
                ("C (clang -O3)", f'{om["c"]["cpu_median_ms"]:.2f} ms', om["c"]["cpu_median_ms"], "is-c"),
                ("Go 1.27", f'{om["go"]["cpu_median_ms"]:.2f} ms', om["go"]["cpu_median_ms"], "is-go"),
            ],
        ),
        bar_card(
            "Zero-GC Dynamic Cyclic Graph (<code>17_cyclic_graph_churn</code>)",
            "Flat-POD <code>Store</code>/<code>CyclicGraph</code> churn · ms (lower is faster)",
            [
                ("Taut (-O3 ThinLTO)", f'{cg["taut"]["cpu_median_ms"]:.2f} ms ({cg["go"]["cpu_median_ms"]/cg["taut"]["cpu_median_ms"]:.1f}&times; faster than Go)', cg["taut"]["cpu_median_ms"], "is-taut"),
                ("C (clang -O3)", f'{cg["c"]["cpu_median_ms"]:.2f} ms', cg["c"]["cpu_median_ms"], "is-c"),
                ("Rust (-O3)", f'{cg["rust"]["cpu_median_ms"]:.2f} ms', cg["rust"]["cpu_median_ms"], ""),
                ("Go 1.27 (GC)", f'{cg["go"]["cpu_median_ms"]:.2f} ms', cg["go"]["cpu_median_ms"], "is-go"),
            ],
        ),
        bar_card(
            "JSON Parse + Mutate + Serialize (<code>05_json</code>)",
            "SIMD scanner · 5,000 nested objects · ms (lower is faster)",
            [
                ("Rust (-O3)", f'{js["rust"]["cpu_median_ms"]:.2f} ms', js["rust"]["cpu_median_ms"], ""),
                ("C (clang -O3)", f'{js["c"]["cpu_median_ms"]:.2f} ms', js["c"]["cpu_median_ms"], "is-c"),
                ("Taut (-O3 ThinLTO)", f'{js["taut"]["cpu_median_ms"]:.2f} ms ({js["taut"]["cpu_median_ms"]/js["c"]["cpu_median_ms"]:.2f}&times; C)', js["taut"]["cpu_median_ms"], "is-taut"),
                ("Go 1.27", f'{js["go"]["cpu_median_ms"]:.2f} ms', js["go"]["cpu_median_ms"], "is-go"),
            ],
        ),
        bar_card(
            "4-Thread MPMC Channel (<code>09_mpmc_threads</code>)",
            "100M SplitMix64 iterations · ms (lower is faster)",
            [
                ("Taut (-O3 ThinLTO)", f'{mp["taut"]["cpu_median_ms"]:.2f} ms ({mp["taut"]["cpu_median_ms"]/mp["c"]["cpu_median_ms"]:.2f}&times; C)', mp["taut"]["cpu_median_ms"], "is-taut"),
                ("C (clang -O3)", f'{mp["c"]["cpu_median_ms"]:.2f} ms', mp["c"]["cpu_median_ms"], "is-c"),
                ("Rust (-O3)", f'{mp["rust"]["cpu_median_ms"]:.2f} ms', mp["rust"]["cpu_median_ms"], ""),
                ("Go 1.27", f'{mp["go"]["cpu_median_ms"]:.2f} ms', mp["go"]["cpu_median_ms"], "is-go"),
            ],
        ),
        '            </div>',
    ])

    gpu_python_panel = "\n".join([
        '            <div class="chart-grid">',
        bar_card(
            "Apple M4 Max Metal Tile-IR Utilization (% Hardware Ceiling)",
            "Compiler-generated <code>tile_*_generated.h</code> autotuned on hardware (higher is better)",
            [
                ("FP16 GEMM 2048&sup3; (14.70 TFLOPS)", f'{gemm2k["pct_of_mps"]:.1f}% of Apple MPS', gemm2k["pct_of_mps"], "is-taut"),
                ("Fused RMSNorm 4096&sup2; (473.1 GB/s)", f'{rms["gbps"] / 546.0 * 100.0:.1f}% of 546 GB/s BW', rms["gbps"] / 546.0 * 100.0, "is-taut"),
                ("Causal FlashAttn-2 D=128 (10.09 TFLOPS)", f'{fa128["tflops"] / gemm2k["mps_tflops"] * 100.0:.1f}% of dense MPS peak', fa128["tflops"] / gemm2k["mps_tflops"] * 100.0, "is-c"),
                ("Q4_0 GEMV 8192&times;4096 (SLC-assisted)", f'{q4["gbps"]:.1f} GB/s', 100.0, "is-taut"),
            ],
        ),
        bar_card(
            "Python 3.14t Free-Threaded No-GIL Scaling (<code>--export python</code>)",
            f'{py["compute_1t_speedup_vs_python"]:.1f}&times; vs Pure Python (1T) · {py["dot_f64_speedup_vs_python"]:.1f}&times; zero-copy dot · live_objects=0',
            [
                ("8 Threads (13,889 Mops/s)", f'{py["scaling_compute"]["8"]["scaling_vs_1t"]:.2f}&times; linear', py["scaling_compute"]["8"]["scaling_vs_1t"], "is-taut"),
                ("4 Threads (6,961 Mops/s)", f'{py["scaling_compute"]["4"]["scaling_vs_1t"]:.2f}&times; linear', py["scaling_compute"]["4"]["scaling_vs_1t"], "is-c"),
                ("2 Threads (3,505 Mops/s)", f'{py["scaling_compute"]["2"]["scaling_vs_1t"]:.2f}&times; linear', py["scaling_compute"]["2"]["scaling_vs_1t"], ""),
                ("1 Thread (1,748 Mops/s)", "1.00&times; baseline", 1.0, "is-go"),
            ],
        ),
        '            </div>',
        '            <div class="table-wrapper" tabindex="0" role="region" aria-label="Zero-annotation formal verification and multi-vendor GPU receipts" style="margin-top:1rem;">',
        '              <table class="data-table stack-mobile">',
        '                <thead>',
        '                  <tr><th>Dimension</th><th>Workload / Target</th><th class="num-col">Annotations / Cost</th><th class="num-col">Measured Result</th><th>Proof / Receipt</th></tr>',
        '                </thead>',
        '                <tbody>',
        f'                  <tr class="highlight-row"><td data-label="Dimension"><strong>Zero-Annotation Formal</strong></td><td data-label="Workload">All 16 CPU benchmarks ({fc_b["loc"]} LOC)</td><td data-label="Annotations" class="num-col"><strong>0.00%</strong> (0 lines)</td><td data-label="Result" class="num-col"><strong>{fc_b["zero_annotation_proofs"]:,} auto proofs</strong></td><td data-label="Receipt">{fc_b["bounds_checks_elided"]} bounds elided · {fc_b["overflow_free_ops"]} <code>nsw</code> · {fc_b["nonzero_divs_proved"]} div!=0 · {fc_b["farkas_kernel_audited"]} <code>FarkasUnsat</code></td></tr>',
        f'                  <tr><td data-label="Dimension"><strong>Stdlib Collections</strong></td><td data-label="Workload">5 core modules ({fc_s["loc"]:,} LOC)</td><td data-label="Annotations" class="num-col">{fc_s["annotation_density_pct"]:.2f}% ({fc_s["annotation_lines"]} lines)</td><td data-label="Result" class="num-col"><strong>{fc_s["zero_annotation_proofs"]:,} auto</strong> + {fc_s["contract_proofs"]} contract</td><td data-label="Receipt">{fc_s["bounds_checks_elided"]} bounds elided · <strong>{fc_s["farkas_kernel_audited"]} <code>FarkasUnsat</code></strong> kernel-audited</td></tr>',
        '                  <tr><td data-label="Dimension"><strong>CUDA Physical GPU</strong></td><td data-label="Workload">Hosted 2-layer FP32 MLP (256&times;256)</td><td data-label="Annotations" class="num-col">Single-source <code>@gpu.graph</code></td><td data-label="Result" class="num-col"><strong>74.3&times;</strong> Blackwell · <strong>40.0&times;</strong> L4 · <strong>35.2&times;</strong> T4</td><td data-label="Receipt"><code>0.369 ms</code> RTX PRO 6000 (SM120) · <code>1.118 ms</code> L4 · <code>1.200 ms</code> T4 · <code>live=0</code></td></tr>',
        f'                  <tr><td data-label="Dimension"><strong>Cold Compile Speed</strong></td><td data-label="Workload">16 benchmarks median (<code>TAUT_NO_CACHE=1</code>)</td><td data-label="Annotations" class="num-col">Includes L0/L1 verify</td><td data-label="Result" class="num-col">check <strong>{comp["per_lang_ms"]["taut_check"]["median_ms"]:.1f} ms</strong> · AOT <strong>{comp["per_lang_ms"]["taut"]["median_ms"]:.1f} ms</strong></td><td data-label="Receipt">vs C <code>{comp["per_lang_ms"]["c"]["median_ms"]:.1f} ms</code> · Rust <code>{comp["per_lang_ms"]["rust"]["median_ms"]:.1f} ms</code> · Go <code>{comp["per_lang_ms"]["go"]["median_ms"]:.1f} ms</code></td></tr>',
        '                </tbody>',
        '              </table>',
        '            </div>',
    ])

    full_table = "\n".join([
        '            <div class="table-wrapper" tabindex="0" role="region" aria-label="Full systems, compiler, formal verification, GPU, Python and AI benchmarks">',
        '              <table class="data-table stack-mobile">',
        '                <thead>',
        '                  <tr>',
        '                    <th>Workload</th>',
        '                    <th>Model / Suite</th>',
        '                    <th>Parity / Verification</th>',
        '                    <th class="num-col">Cold / Latency</th>',
        '                    <th class="num-col">Warm Speed</th>',
        '                    <th class="num-col">Peak RSS / Size</th>',
        '                    <th>Comparison</th>',
        '                  </tr>',
        '                </thead>',
        '                <tbody>',
        f'                  <tr class="highlight-row"><td data-label="Workload"><strong>CPU + Stdlib (16x)</strong></td><td data-label="Model"><code>benchmarks/</code> (Core 9 + 7 Containers)</td><td data-label="Parity">Exact checksums · <strong>{fc_b["zero_annotation_proofs"]:,}</strong> auto proofs · <code>live=0</code></td><td data-label="Cold" class="num-col">{comp["per_lang_ms"]["taut_check"]["median_ms"]:.1f} ms check</td><td data-label="Warm" class="num-col"><strong>{a16["taut_vs_c_geomean"]:.2f}&times; C</strong> ({c7["taut_vs_c_geomean"]:.2f}&times; containers)</td><td data-label="Size" class="num-col">{bs["taut"]["min_kb"]:.1f}&ndash;{bs["taut"]["max_kb"]:.1f} KB (med {bs["taut"]["median_kb"]:.1f})</td><td data-label="Comparison"><strong>{a16["taut_vs_rust_geomean"]:.2f}&times; Rust</strong> · <strong>{1.0 / a16["taut_vs_go_geomean"]:.2f}&times; faster than Go</strong> · HTTP C10K {http_app["size_kb"]:.1f} KB</td></tr>',
        f'                  <tr class="highlight-row"><td data-label="Workload"><strong>Metal Tile-IR GPU</strong></td><td data-label="Model"><code>tile_*_generated.h</code> (Apple M4 Max)</td><td data-label="Parity">err <code>0.0000</code> GEMM / <code>0.00002</code> FlashAttn-2</td><td data-label="Cold" class="num-col">{gemm2k["taut_ms"]:.2f} ms (2048&sup3;)</td><td data-label="Warm" class="num-col"><strong>{gemm2k["taut_tflops"]:.2f} TFLOPS</strong> GEMM · <strong>{fa128["tflops"]:.2f}</strong> FlashAttn-2</td><td data-label="Size" class="num-col">{rms["gbps"]:.1f} / {q4["gbps"]:.1f} GB/s</td><td data-label="Comparison"><strong>{gemm2k["pct_of_mps"]:.1f}% of Apple MPS</strong> · <strong>{rms["gbps"]/546.0*100.0:.1f}% BW</strong> RMSNorm · CUDA SM89/90/120</td></tr>',
        f'                  <tr><td data-label="Workload"><strong>Python 3.14t No-GIL</strong></td><td data-label="Model"><code>--export python</code> (PEP 703 + PEP 517)</td><td data-label="Parity"><code>gil_not_used=True</code> · <code>live=0</code></td><td data-label="Cold" class="num-col">{py["extension_build_ms"]:.0f} ms build</td><td data-label="Warm" class="num-col"><strong>{py["compute_1t_speedup_vs_python"]:.1f}&times;</strong> 1T · <strong>{py["scaling_compute"]["8"]["scaling_vs_1t"]:.2f}&times;</strong> 8T</td><td data-label="Size" class="num-col">{py["extension_so_kb"]:.1f} KB <code>.so</code></td><td data-label="Comparison"><strong>{py["dot_f64_speedup_vs_python"]:.1f}&times;</strong> zero-copy dot · self-contained <code>pyproject.toml</code> wheel</td></tr>',
        '                  <tr><td data-label="Workload"><strong>LLM Serving (B=16)</strong></td><td data-label="Model"><code>Llama-3.2-1B-Q8</code> (Pure-Taut Metal)</td><td data-label="Parity">100% char-identical SSE</td><td data-label="Cold" class="num-col">574 ms</td><td data-label="Warm" class="num-col"><strong>612.9 tok/s</strong> (415+ Q4_0 1-req)</td><td data-label="Size" class="num-col">315 MiB</td><td data-label="Comparison"><strong>1.47&times; faster</strong> &amp; <strong>5.5&times; lower RSS</strong> than <code>llama.cpp</code></td></tr>',
        '                  <tr><td data-label="Workload"><strong>Multimodal VLM</strong></td><td data-label="Model"><code>SmolVLM2-500M</code></td><td data-label="Parity">64/64 exact tokens, cos 0.999998</td><td data-label="Cold" class="num-col">556 ms</td><td data-label="Warm" class="num-col">260 tok/s (39.5 ms TTFT)</td><td data-label="Size" class="num-col">103.4 MiB</td><td data-label="Comparison"><strong>14&times; lower RSS</strong> than MLX, <strong>32&times; lower</strong> &amp; <strong>5.1&times; faster</strong> than PyTorch MPS</td></tr>',
        '                  <tr><td data-label="Workload"><strong>Speech TTS &amp; ASR</strong></td><td data-label="Model"><code>Kokoro-82M</code> &amp; <code>Whisper-Tiny</code></td><td data-label="Parity">Mel cos 0.999981 · 0% WER</td><td data-label="Cold" class="num-col">275–286 ms</td><td data-label="Warm" class="num-col">87.6&times; RT TTS · 102.4&times; RT ASR</td><td data-label="Size" class="num-col">148–486 MiB</td><td data-label="Comparison"><strong>4.0&times; faster</strong> than PyTorch MPS (TTS) · <strong>3.2&times;</strong> than <code>whisper.cpp</code> (ASR)</td></tr>',
        '                  <tr><td data-label="Workload"><strong>Formal Protocol</strong></td><td data-label="Model"><code>EffectBudgetProtocol</code></td><td data-label="Parity">1,846/1,846 states vs TLC 2.19</td><td data-label="Cold" class="num-col">&lt; 50 ms</td><td data-label="Warm" class="num-col">Shared-MIR BFS + Tarjan SCC</td><td data-label="Size" class="num-col">0 B ghost</td><td data-label="Comparison">7 invariants + SF liveness + TLA+ / Quint export on prod MIR</td></tr>',
        f'                  <tr class="highlight-row"><td data-label="Workload"><strong>Compiler Scale (10.7k LOC)</strong></td><td data-label="Model"><code>benchmarks/compiler_scale/</code> ({scale["project"]["functions"]} fns)</td><td data-label="Parity">{scale["project"]["proofs_verified"]:,} proofs verified</td><td data-label="Cold" class="num-col">{scale["timings_ms"]["cold_parallel_check"]:.1f} ms par</td><td data-label="Warm" class="num-col"><strong>{scale["timings_ms"]["incremental_1fn_edit_check"]:.1f} ms</strong> 1-fn · <strong>{scale["timings_ms"]["warm_unchanged_check_median"]:.1f} ms</strong> warm</td><td data-label="Size" class="num-col">{scale["timings_ms"]["warm_fastbin_aot_build_o2_median"]:.1f} ms O2</td><td data-label="Comparison"><strong>{scale["speedups"]["parallel_vs_serial_cold"]:.2f}&times;</strong> par · <strong>{scale["speedups"]["warm_vs_cold_serial"]:.1f}&times;</strong> warm · <strong>{scale["speedups"]["fastbin_vs_cold_aot_build"]:.1f}&times;</strong> <code>fastbin_v1</code></td></tr>',
        f'                  <tr><td data-label="Workload"><strong>Stage-3 Self-Host</strong></td><td data-label="Model"><code>verify_fixed_point.sh</code> (0% Rust)</td><td data-label="Parity">SHA-256(Stage-3) == SHA-256(Stage-4)</td><td data-label="Cold" class="num-col">{dev["stage3_bootstrap"]["total_wall_ms"]:.0f} ms</td><td data-label="Warm" class="num-col">Bit-exact fixed point</td><td data-label="Size" class="num-col">{dev["compiler_binary_mb"]:.2f} MB <code>taut</code></td><td data-label="Comparison">Full self-hosted compiler + CI fixed-point gate on Linux &amp; macOS</td></tr>',
        '                </tbody>',
        '              </table>',
        '            </div>',
    ])

    return {
        "BENCH_INTRO": intro_html,
        "BENCH_CPU_CARDS": cpu_cards,
        "BENCH_GPU_PYTHON_PANEL": gpu_python_panel,
        "BENCH_FULL_TABLE": full_table,
    }


def render_readme_blocks(perf: dict, std_ns: list[dict]) -> tuple[str, str]:
    a16 = perf["cpu_summary"]["all_15"]
    c7 = perf["cpu_summary"]["containers_6"]
    bs = perf["cpu_summary"]["binary_sizes_kb"]
    fc_b = perf["formal_coverage"]["benchmarks"]["totals"]
    fc_s = perf["formal_coverage"]["stdlib_collections"]["totals"]
    gpu = perf["gpu_mojo_parity"]
    py = perf["python_nogil"]
    gemm2k = [g for g in gpu["gemm_f16"] if g["n"] == 2048][0]
    fa128 = [f for f in gpu["flash_attn_f16"] if f["shape"].endswith("128")][0]
    rms = gpu["rmsnorm_f32"]

    perf_md = "\n".join([
        f'- **Zero-Annotation Automatic Safety + C-Class Performance ([`benchmarks/PERFORMANCE.md`](benchmarks/PERFORMANCE.md) · [Issue #86]({REPO_URL}/issues/86))**: Geometric mean **{a16["taut_vs_c_geomean"]:.2f}× C (`clang -O3`)**, **{a16["taut_vs_rust_geomean"]:.2f}× Rust (`-O3`)**, and **{a16["taut_vs_go_geomean"]:.2f}× Go ({1.0 / a16["taut_vs_go_geomean"]:.2f}× faster than Go)** across **all {a16["count"]} CPU, stdlib container (`{c7["taut_vs_c_geomean"]:.2f}× C`), and zero-GC cyclic-graph workloads** on Apple M4 Max with **{bs["taut"]["min_kb"]:.1f}–{bs["taut"]["max_kb"]:.1f} KB** native binaries (median `{bs["taut"]["median_kb"]:.1f} KB`), `live_objects = 0`, and **{fc_b["zero_annotation_proofs"]:,} automatic safety proofs at `0.00%` annotations** ({fc_b["bounds_checks_elided"]} bounds checks elided, {fc_b["overflow_free_ops"]} `nsw` overflow-free ops, plus {fc_s["farkas_kernel_audited"]} in-process `FarkasUnsat` kernel-audited stdlib bounds).',
        f'- **Hardware-Ceiling GPU Tile-IR & PEP 703 Free-Threaded Python 3.14t**: Compiler-generated Metal Tile-IR achieves **{gemm2k["taut_tflops"]:.2f} TFLOPS FP16 GEMM ({gemm2k["pct_of_mps"]:.1f}% of Apple MPS)**, **{fa128["tflops"]:.2f} TFLOPS Causal FlashAttention-2**, and **{rms["gbps"]:.1f} GB/s fused RMSNorm ({rms["gbps"] / 546.0 * 100.0:.1f}% BW)** alongside CUDA SM89/SM90/SM120 codegen & persistent hardware autotune cache; `taut build --export python` builds self-contained **PEP 517 wheels** and **PEP 703 No-GIL** extensions (**{py["compute_1t_speedup_vs_python"]:.1f}×** 1T vs Pure Python, **{py["scaling_compute"]["8"]["scaling_vs_1t"]:.2f}×** 8-thread scaling, **{py["dot_f64_speedup_vs_python"]:.1f}×** zero-copy dot).',
    ])

    total_ns = len(std_ns)
    total_mods = sum(len(x["modules"]) for x in std_ns)
    ns_list = ", ".join(f"`{x['ns']}`" for x in std_ns)
    stdlib_md = (
        f"- **{total_ns} Pure-Taut `std/` Namespaces ({total_mods} modules)**: {ns_list}."
    )
    return perf_md, stdlib_md


# ============================================================================
# 3. Main Orchestrator & --check Drift Guard
# ============================================================================

def sync_all(check_only: bool = False) -> int:
    perf = json.loads((ROOT / "benchmarks/latest_perf.json").read_text(encoding="utf-8"))
    keywords, multi_ops, single_ops = extract_lexer_inventory()
    std_ns = extract_std_inventory()
    attr_groups = extract_domain_attrs()
    cli_cmds = extract_cli_commands()
    error_groups = extract_error_codes()
    adrs = extract_adrs()

    outputs: dict[Path, str] = {}

    # 1. site/charts/bench_cpu_languages.svg
    outputs[ROOT / "site/charts/bench_cpu_languages.svg"] = render_bench_cpu_svg(perf)

    # 2. site/stdlib/index.html
    stdlib_path = ROOT / "site/stdlib/index.html"
    stdlib_counts, stdlib_grid = render_stdlib_section(std_ns)
    s_txt = stdlib_path.read_text(encoding="utf-8")
    s_txt = replace_block(s_txt, "STDLIB_COUNTS", stdlib_counts)
    s_txt = replace_block(s_txt, "STDLIB", stdlib_grid)
    outputs[stdlib_path] = s_txt

    # 3. site/syntax/index.html
    syntax_path = ROOT / "site/syntax/index.html"
    syn_txt = syntax_path.read_text(encoding="utf-8")
    syn_txt = replace_block(syn_txt, "SYNTAX_LEXER", render_syntax_lexer_block(keywords, multi_ops, single_ops))
    syn_txt = replace_block(syn_txt, "SYNTAX_ATTRS", render_syntax_attrs_block(attr_groups))
    outputs[syntax_path] = syn_txt

    # 4. site/site.js
    site_js_path = ROOT / "site/site.js"
    js_txt = site_js_path.read_text(encoding="utf-8")
    js_txt = replace_block(js_txt, "TAUT_LEXER", render_site_js_lexer(keywords), style="js")
    outputs[site_js_path] = js_txt

    # 5. site/references/index.html
    ref_path = ROOT / "site/references/index.html"
    ref_txt = ref_path.read_text(encoding="utf-8")
    ref_txt = replace_block(ref_txt, "CLI_TABLE", render_references_cli(cli_cmds))
    ref_txt = replace_block(ref_txt, "ERROR_CATALOG", render_references_errors(error_groups))
    ref_txt = replace_block(ref_txt, "ATTR_TABLE", render_references_attrs(attr_groups))
    ref_txt = replace_block(ref_txt, "ADR_LIST", render_references_adrs(adrs))
    outputs[ref_path] = ref_txt

    # 6. site/index.html
    idx_path = ROOT / "site/index.html"
    idx_txt = idx_path.read_text(encoding="utf-8")
    for marker, html_frag in render_index_benchmarks(perf).items():
        idx_txt = replace_block(idx_txt, marker, html_frag)
    outputs[idx_path] = idx_txt

    # 7. README.md
    readme_path = ROOT / "README.md"
    rd_txt = readme_path.read_text(encoding="utf-8")
    readme_perf, readme_stdlib = render_readme_blocks(perf, std_ns)
    rd_txt = replace_block(rd_txt, "README_PERF", readme_perf)
    rd_txt = replace_block(rd_txt, "README_STDLIB", readme_stdlib)
    outputs[readme_path] = rd_txt

    drifted: list[Path] = []
    for path, expected in outputs.items():
        current = path.read_text(encoding="utf-8") if path.exists() else ""
        if current != expected:
            drifted.append(path)
            if not check_only:
                path.write_text(expected, encoding="utf-8")
                print(f"  [SYNC] updated {path.relative_to(ROOT)}")
        else:
            print(f"  [OK]   up-to-date {path.relative_to(ROOT)}")

    if check_only and drifted:
        print("\nERROR: Generated website/README artifacts have drifted from repo sources!", file=sys.stderr)
        for p in drifted:
            print(f"  - {p.relative_to(ROOT)}", file=sys.stderr)
        print("Run `python3 scripts/sync_site.py` to regenerate them.", file=sys.stderr)
        return 1

    total_mods = sum(len(x["modules"]) for x in std_ns)
    total_attrs = sum(len(g["attrs"]) for g in attr_groups)
    total_errs = sum(len(v) for v in error_groups.values())
    print(
        f"\nSite sync {'CHECK PASSED' if check_only else 'COMPLETE'}: "
        f"{len(std_ns)} stdlib namespaces ({total_mods} modules), "
        f"{len(keywords)} lexer keywords, {total_attrs} domain attrs, "
        f"{len(cli_cmds)} CLI commands, {total_errs} error codes, "
        f"{len(adrs)} ADRs, {perf['cpu_summary']['all_15']['count']} benchmarks."
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Auto-generate Taut website & README synced sections.")
    ap.add_argument("--check", action="store_true", help="Verify generated files match repo sources (CI drift guard)")
    args = ap.parse_args()
    return sync_all(check_only=args.check)


if __name__ == "__main__":
    sys.exit(main())
