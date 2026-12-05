use crate::llvm_aot_rt::{
    TAUT_AOT_HTTP_C, TAUT_AOT_MAIN_CLI_C, TAUT_AOT_MAIN_STATS_C, TAUT_AOT_OS_C,
    TAUT_INLINE_IR_HELPERS, TAUT_NONATOMIC_RC_IR_HELPERS, TAUT_TBAA_METADATA, taut_aot_runtime_c,
};
use crate::llvm_runtime::{
    TAUT_AOT_NET_C, TAUT_AOT_SYNC_C, TAUT_AOT_SYSTEMS_CORE_C, TAUT_ATOMIC_RC_IR_HELPERS,
};
pub use crate::llvm_runtime::emit_c_header;
use crate::lower_interfaces::DynInterfaceLayout;
use crate::perceus::{
    RC_MASK_ALL, TAG_CLOSURE, TAG_DYN, TAG_ERR, TAG_LIST, TAG_NONE, TAG_OK, TAG_SOME, TAG_TUPLE,
};
use crate::targets::{ResolvedTarget, TAUT_AOT_FREESTANDING_RT_C};
use crate::{
    CORE_SYSCALLS, expr_safe_for_consuming_in_place, generic_ty, is_consuming_cow_builtin,
    is_f32_type_expr, is_float_type_expr, is_rc_type_expr, is_text_type_expr, named_ty,
    parse_syscall_ret_ty, resolve_alias_ty, scalar_kind_of_ty,
};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use taut_syntax::*;

static AOT_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputKind {
    Executable,
    StaticLib,
    SharedLib,
    Object,
}

#[derive(Debug, Clone)]
pub struct BuildOptions {
    pub opt_level: String,
    pub output_kind: OutputKind,
    pub emit_ll_path: Option<PathBuf>,
    pub emit_header_path: Option<PathBuf>,
    pub debug_info: bool,
    pub link_libs: Vec<String>,
    pub link_dirs: Vec<String>,
    pub extra_c_sources: Vec<PathBuf>,
    /// Span start offsets of `List`/`Bytes` index reads/writes statically proved in-bounds (`0 <= i < len(xs)`) by `taut-verify`.
    pub proved_safe_indices: BTreeSet<usize>,
    /// Span start offsets of integer `+`/`-`/`*` statically proved overflow-free by `taut-verify` (`VerifiedMir`).
    pub proved_no_overflow: BTreeSet<usize>,
    /// Per-function local variables proved non-escaping (Tier-2 escape analysis -> eliminates COW uniqueness checks).
    pub non_escaping_vars: BTreeMap<String, BTreeSet<String>>,
    /// Per-function local immutable scalar-only records proved safe for zero-malloc LLVM stack `alloca` promotion.
    pub stack_promotable_vars: BTreeMap<String, BTreeSet<String>>,
    /// Per-function span offsets of owned RC local reads proved by `taut-mir` liveness to be Last-Use Moves.
    pub last_use_move_spans: BTreeMap<String, BTreeSet<usize>>,
    /// Emit checked signed integer overflow traps for arithmetic NOT statically proved overflow-free.
    pub checked_overflow: bool,
    /// Optional target triple override for cross-compilation (e.g. `x86_64-unknown-linux-gnu`).
    pub target_triple: Option<String>,
    /// Optional resolved declarative target spec (from `targets/*.json` or built-in registry).
    pub resolved_target: Option<ResolvedTarget>,
    /// Optional cross-compilation sysroot directory (`--sysroot`).
    pub sysroot: Option<PathBuf>,
    /// Optional explicit linker override (`-fuse-ld=...`).
    pub linker: Option<String>,
    /// Optional PGO instrumentation output directory (`--pgo-gen <dir>` -> `-fprofile-instr-generate`).
    pub pgo_gen: Option<PathBuf>,
    /// Optional PGO profile data path (`--pgo-use <profdata>` -> `-fprofile-instr-use`).
    pub pgo_use: Option<PathBuf>,
    /// Optional persistent directory for content-addressed incremental `.o` build cache.
    pub build_cache_dir: Option<PathBuf>,
    /// Optimize aggressively for minimal output binary size (`-Oz`, section GC, dead-strip, symbol strip).
    pub optimize_size: bool,
    /// Strip local/debug symbols from the linked binary (`--strip`).
    pub strip_symbols: bool,
    /// Optional precomputed verified MIR passed down from the caller to eliminate duplicate
    /// verification passes during lowering and embedded GPU shader inlining.
    pub verified_mir: Option<taut_verify::VerifiedMir>,
}

impl Default for BuildOptions {
    fn default() -> Self {
        Self {
            opt_level: "O3".into(),
            output_kind: OutputKind::Executable,
            emit_ll_path: None,
            emit_header_path: None,
            debug_info: false,
            link_libs: Vec::new(),
            link_dirs: Vec::new(),
            extra_c_sources: Vec::new(),
            proved_safe_indices: BTreeSet::new(),
            proved_no_overflow: BTreeSet::new(),
            non_escaping_vars: BTreeMap::new(),
            stack_promotable_vars: BTreeMap::new(),
            last_use_move_spans: BTreeMap::new(),
            checked_overflow: false,
            target_triple: None,
            resolved_target: None,
            sysroot: None,
            linker: None,
            pgo_gen: None,
            pgo_use: None,
            build_cache_dir: None,
            optimize_size: false,
            strip_symbols: false,
            verified_mir: None,
        }
    }
}

impl BuildOptions {
    /// Applies all proof-guided optimization facts from `taut_verify::VerifiedMir`.
    pub fn apply_verified_mir(&mut self, mir: &taut_verify::VerifiedMir) {
        self.proved_safe_indices = mir.proved_safe_indices.clone();
        self.proved_no_overflow = mir.proved_no_overflow.clone();
        self.non_escaping_vars = mir.non_escaping_vars.clone();
        self.stack_promotable_vars = mir.stack_promotable_vars.clone();
        self.verified_mir = Some(mir.clone());
    }

    /// Applies SSA/CFG liveness Last-Use Move spans from `taut_mir::MirProgram`.
    pub fn apply_ssa_mir(&mut self, mir: &taut_mir::MirProgram) {
        self.last_use_move_spans = taut_mir::collect_last_use_move_spans(mir);
    }
}

#[derive(Debug, Clone)]
pub struct BuildArtifact {
    pub output_path: String,
    pub llvm_ir_bytes: usize,
    pub binary_bytes: u64,
    pub opt_level: String,
    pub cached_objects: usize,
    pub compiled_objects: usize,
}

use taut_lower::layout::{
    EnumVariantLayout as LlvmEnumVariantLayout, FieldLayout as LlvmFieldLayout,
    FnMeta as LlvmFnMeta, LayoutTable, RecordLayout as LlvmRecordLayout,
};
use taut_lower::ownership::OwnershipPlan;

fn ir_uses_os_syscalls(ir: &str) -> bool {
    ir.contains("call i64 @taut_sys_")
}

fn ir_uses_http_syscalls(ir: &str) -> bool {
    ir.contains("call i64 @taut_sys_http_")
}

fn ir_uses_sync_runtime(ir: &str) -> bool {
    ir.contains("call i64 @taut_thread_")
        || ir.contains("call i64 @taut_atomic_")
        || ir.contains("call i64 @taut_mutex_")
        || ir.contains("call i64 @taut_chan_")
        || ir.contains("call i64 @taut_sched_")
        || ir.contains("call void @taut_sched_")
        || ir.contains("@taut_preempt_flag")
}

fn ir_uses_net_runtime(ir: &str) -> bool {
    ir.contains("call i64 @taut_net_")
        || ir.contains("call i64 @taut_reactor_")
        || ir.contains("call i64 @taut_time_")
}

fn sha256_hex_parts(parts: &[&[u8]]) -> String {
    let mut h = Sha256::new();
    for p in parts {
        h.update(p);
        h.update(b"\x00");
    }
    format!("{:x}", h.finalize())
}

/// Returns the default persistent `.o` incremental build cache directory.
pub fn default_build_cache_dir() -> PathBuf {
    if let Ok(d) = std::env::var("TAUT_BUILD_CACHE_DIR") {
        if !d.trim().is_empty() {
            return PathBuf::from(d);
        }
    }
    std::env::temp_dir().join("taut_build_cache")
}

/// Computes `(file_count, total_bytes)` for an intermediate/cache directory.
pub fn cache_dir_stats(dir: &Path) -> (usize, u64) {
    let Ok(rd) = fs::read_dir(dir) else {
        return (0, 0);
    };
    let mut files = 0usize;
    let mut bytes = 0u64;
    for e in rd.flatten() {
        let p = e.path();
        if p.is_file() {
            files += 1;
            bytes += e.metadata().map(|m| m.len()).unwrap_or(0);
        }
    }
    (files, bytes)
}

/// Prunes orphan `*_tmp_*` intermediate files and LRU-evicts oldest cache entries until total
/// directory size is `<= max_bytes`. Returns `(removed_files, freed_bytes)`.
pub fn prune_build_cache(dir: &Path, max_bytes: u64) -> Result<(usize, u64), String> {
    if !dir.is_dir() {
        return Ok((0, 0));
    }
    let mut entries: Vec<(PathBuf, u64, std::time::SystemTime)> = Vec::new();
    let mut removed_files = 0usize;
    let mut freed_bytes = 0u64;
    let mut total_bytes = 0u64;

    let rd = fs::read_dir(dir).map_err(|e| format!("failed to read `{}`: {}", dir.display(), e))?;
    for e in rd.flatten() {
        let p = e.path();
        if !p.is_file() {
            continue;
        }
        let meta = match e.metadata() {
            Ok(m) => m,
            Err(_) => continue,
        };
        let sz = meta.len();
        let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if fname.contains("_tmp_") || fname.ends_with(".tmp") || fname.ends_with(".ll") {
            if fs::remove_file(&p).is_ok() {
                removed_files += 1;
                freed_bytes += sz;
            }
            continue;
        }
        let mtime = meta.modified().unwrap_or(std::time::UNIX_EPOCH);
        total_bytes += sz;
        entries.push((p, sz, mtime));
    }

    if total_bytes > max_bytes {
        // Evict oldest modified entries first (LRU)
        entries.sort_by_key(|(_, _, mtime)| *mtime);
        for (p, sz, _) in entries {
            if total_bytes <= max_bytes {
                break;
            }
            if fs::remove_file(&p).is_ok() {
                removed_files += 1;
                freed_bytes += sz;
                total_bytes = total_bytes.saturating_sub(sz);
            }
        }
    }
    Ok((removed_files, freed_bytes))
}

fn resolve_build_cache_dir(opts: &BuildOptions) -> Option<PathBuf> {
    if std::env::var("TAUT_NO_CACHE").is_ok_and(|v| v == "1")
        || std::env::var("TAUT_NO_DISK_CACHE").is_ok_and(|v| v == "1")
    {
        return None;
    }
    if let Some(d) = &opts.build_cache_dir {
        return Some(d.clone());
    }
    Some(default_build_cache_dir())
}

fn strip_llvm_param_names(params: &str) -> String {
    if params.trim().is_empty() {
        return String::new();
    }
    let mut out_parts = Vec::new();
    for raw in params.split(',') {
        let mut kept = Vec::new();
        for tok in raw.split_whitespace() {
            if !tok.starts_with('%') {
                kept.push(tok);
            }
        }
        out_parts.push(kept.join(" "));
    }
    out_parts.join(", ")
}

fn extract_sym_decls_from_ir(ir_chunk: &str) -> Vec<(String, String)> {
    let mut decls = Vec::new();
    for line in ir_chunk.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("define ") {
            let after_link = rest
                .strip_prefix("internal ")
                .or_else(|| rest.strip_prefix("hidden "))
                .or_else(|| rest.strip_prefix("private "))
                .or_else(|| rest.strip_prefix("dso_local "))
                .unwrap_or(rest);
            if let Some(at_pos) = after_link.find('@') {
                let ret_ty = after_link[..at_pos].trim();
                let from_at = &after_link[at_pos..];
                if let Some(lparen) = from_at.find('(') {
                    let sym = from_at[..lparen].trim();
                    let after_lp = &from_at[lparen + 1..];
                    if let Some(rparen) = after_lp.find(')') {
                        let params_clean = strip_llvm_param_names(&after_lp[..rparen]);
                        decls.push((
                            sym.to_string(),
                            format!("declare {} {}({})\n", ret_ty, sym, params_clean),
                        ));
                    }
                }
            }
        } else if trimmed.starts_with("@__vtable__") {
            if let Some((sym_part, rhs)) = trimmed.split_once('=') {
                let sym = sym_part.trim();
                if let Some(cpos) = rhs.find("constant ") {
                    let after_c = &rhs[cpos + "constant ".len()..];
                    if let Some(rbrack) = after_c.find(']') {
                        let arr_ty = &after_c[..=rbrack];
                        decls.push((
                            sym.to_string(),
                            format!("{} = external constant {}\n", sym, arr_ty),
                        ));
                    }
                }
            }
        }
    }
    decls
}

fn ir_mentions_sym(ir: &str, sym: &str) -> bool {
    let bytes = ir.as_bytes();
    let mut start = 0;
    while let Some(pos) = ir[start..].find(sym) {
        let abs = start + pos;
        let end = abs + sym.len();
        let boundary_ok = end >= bytes.len()
            || !matches!(bytes[end], b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'_' | b'.');
        if boundary_ok {
            return true;
        }
        start = abs + 1;
    }
    false
}

fn hash_c_source_tree(csrc: &Path, visited: &mut BTreeSet<PathBuf>, h: &mut Sha256) {
    let canon = fs::canonicalize(csrc).unwrap_or_else(|_| csrc.to_path_buf());
    if !visited.insert(canon.clone()) {
        return;
    }
    h.update(canon.to_string_lossy().as_bytes());
    h.update(b"\x00");
    if let Ok(bytes) = fs::read(&canon) {
        h.update(&bytes);
        h.update(b"\x00");
        if let Some(parent) = canon.parent() {
            let text = String::from_utf8_lossy(&bytes);
            for line in text.lines() {
                let t = line.trim();
                if let Some(rest) = t.strip_prefix("#include \"") {
                    if let Some((inc, _)) = rest.split_once('"') {
                        let cand = parent.join(inc);
                        if cand.is_file() {
                            hash_c_source_tree(&cand, visited, h);
                        }
                    }
                }
            }
        }
    }
}

fn ir_uses_systems_core(ir: &str) -> bool {
    ir.contains("call i64 @taut_bytes_")
        || ir.contains("call i64 @taut_list_data_ptr")
        || ir.contains("call i64 @taut_slice_")
        || ir.contains("call i64 @taut_cstruct_")
        || ir.contains("call i64 @taut_raw_")
        || ir.contains("call i64 @taut_f32_")
        || ir.contains("call i64 @taut_parse_f32")
        || ir.contains("call i64 @taut_text_cstr_")
        || ir.contains("call i64 @taut_cstr_")
        || ir.contains("call i64 @taut_text_to_bytes")
        || ir.contains("call i64 @taut_clz")
        || ir.contains("call i64 @taut_ctz")
        || ir.contains("call i64 @taut_popcnt")
        || ir.contains("call i64 @taut_bswap")
        || ir.contains("call i64 @taut_rot")
        || ir.contains("call i64 @taut_gpu_")
        || ir.contains("call i64 @taut_sys_fs_")
        || ir_uses_net_runtime(ir)
}

pub fn compile_to_native_binary(
    program: &Program,
    output_path: &Path,
    emit_ll_path: Option<&Path>,
    opt_level: &str,
) -> Result<BuildArtifact, String> {
    let opts = BuildOptions {
        opt_level: opt_level.to_string(),
        output_kind: OutputKind::Executable,
        emit_ll_path: emit_ll_path.map(PathBuf::from),
        ..BuildOptions::default()
    };
    compile_with_options(program, output_path, &opts)
}

fn runtime_c_templates_digest() -> &'static str {
    static DIGEST: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    DIGEST.get_or_init(|| {
        sha256_hex_parts(&[
            env!("CARGO_PKG_VERSION").as_bytes(),
            taut_aot_runtime_c().as_bytes(),
            TAUT_AOT_SYSTEMS_CORE_C.as_bytes(),
            TAUT_AOT_SYNC_C.as_bytes(),
            TAUT_AOT_NET_C.as_bytes(),
            TAUT_AOT_OS_C.as_bytes(),
            TAUT_AOT_HTTP_C.as_bytes(),
            TAUT_AOT_MAIN_CLI_C.as_bytes(),
            TAUT_AOT_MAIN_STATS_C.as_bytes(),
        ])
    })
}

fn compute_fast_whole_build_key(program: &Program, opts: &BuildOptions, opt_flag: &str) -> String {
    let mut h = Sha256::new();
    h.update(b"fastbin-v1\x00");
    h.update(runtime_c_templates_digest().as_bytes());
    h.update(b"\x00");
    h.update(taut_verify::program_full_hash(program).as_bytes());
    h.update(b"\x00");
    let opts_sig = format!(
        "opt={}|kind={:?}|dbg={}|size={}|strip={}|chk_ov={}|triple={:?}|rt={:?}|sysroot={:?}|linker={:?}|L={:?}|l={:?}|safe={:?}|noov={:?}|nesc={:?}|stack={:?}|lum={:?}",
        opt_flag,
        opts.output_kind,
        opts.debug_info,
        opts.optimize_size,
        opts.strip_symbols,
        opts.checked_overflow,
        opts.target_triple,
        opts.resolved_target,
        opts.sysroot,
        opts.linker,
        opts.link_dirs,
        opts.link_libs,
        opts.proved_safe_indices,
        opts.proved_no_overflow,
        opts.non_escaping_vars,
        opts.stack_promotable_vars,
        opts.last_use_move_spans,
    );
    h.update(opts_sig.as_bytes());
    h.update(b"\x00");

    // Hash contents of every companion C/ObjC source file (`@ffi.c_src` and `extra_c_sources`)
    let target_os_tag = if cfg!(target_os = "macos") {
        "macos"
    } else if cfg!(target_os = "windows") {
        "windows"
    } else {
        "linux"
    };
    let mut c_sources: Vec<PathBuf> = Vec::new();
    for item in &program.items {
        let (attrs_opt, span_fid) = match item {
            Item::ExternFn(e) => (Some(&e.attrs), e.span.file_id),
            Item::Fn(f) => (Some(&f.attrs), f.span.file_id),
            Item::Record(r) => (Some(&r.attrs), r.span.file_id),
            _ => (None, 0),
        };
        if let Some(attrs) = attrs_opt {
            let src_dir = program
                .source_files
                .get(span_fid as usize)
                .and_then(|sf| Path::new(sf).parent().map(|p| p.to_path_buf()));
            for rel in taut_syntax::layout::extract_c_sources_for_os(attrs, target_os_tag) {
                let candidate = if let Some(dir) = &src_dir {
                    let p = dir.join(&rel);
                    if p.exists() { p } else { PathBuf::from(&rel) }
                } else {
                    PathBuf::from(&rel)
                };
                let canon = fs::canonicalize(&candidate).unwrap_or(candidate);
                if !c_sources.contains(&canon) {
                    c_sources.push(canon);
                }
            }
        }
    }
    for csrc in &opts.extra_c_sources {
        let canon = fs::canonicalize(csrc).unwrap_or_else(|_| csrc.clone());
        if !c_sources.contains(&canon) {
            c_sources.push(canon);
        }
    }
    let mut visited = BTreeSet::new();
    for csrc in &c_sources {
        hash_c_source_tree(csrc, &mut visited, &mut h);
    }
    format!("{:x}", h.finalize())
}


mod analysis;
mod c_abi;
mod driver;
mod exprs;
mod fn_gen;
mod ir_module;
pub mod lowered_emit;
mod stmts;

pub use driver::{compile_and_run_for_test, compile_with_options, has_llvm_lli, run_c_driver_against_taut_lib_for_test};
pub use ir_module::{emit_llvm_ir, emit_llvm_ir_units_with_build_options, emit_llvm_ir_with_build_options, emit_llvm_ir_with_options};
pub(crate) use ir_module::emit_llvm_ir_and_prepared;
pub use lowered_emit::{compile_and_run_lowered_aot, emit_llvm_ir_from_lowered};
use analysis::*;
use c_abi::*;

struct LlvmLoopCtx {
    hdr_lbl: String,
    exit_lbl: String,
    rc_scope_depth: usize,
    temp_scope_depth: usize,
}

struct LlvmSavedLexical {
    var_ptrs: BTreeMap<String, String>,
    var_types: BTreeMap<String, TypeExpr>,
    owned_rc_vars: BTreeSet<String>,
    borrowed_rc_vars: BTreeSet<String>,
    stack_record_allocas: BTreeMap<String, (String, usize)>,
    stack_cstruct_allocas: BTreeMap<String, (String, usize)>,
}

struct LlvmFnGen<'a> {
    alias_bases: &'a BTreeMap<String, TypeExpr>,
    records: &'a BTreeMap<String, LlvmRecordLayout>,
    record_names: &'a BTreeSet<String>,
    enum_names: &'a BTreeSet<String>,
    field_to_idx: &'a BTreeMap<String, usize>,
    enum_tags: &'a BTreeMap<String, i64>,
    enum_variants: &'a BTreeMap<String, LlvmEnumVariantLayout>,
    fn_metas: &'a BTreeMap<String, LlvmFnMeta>,
    syscall_map: &'a BTreeMap<String, &'static str>,
    layout_engine: &'a LayoutEngine,
    extern_fns: &'a BTreeMap<String, ExternFnDecl>,
    dyn_interfaces: &'a BTreeMap<String, DynInterfaceLayout>,
    vtable_ifaces: &'a BTreeMap<String, String>,
    proved_safe_indices: &'a BTreeSet<usize>,
    proved_no_overflow: &'a BTreeSet<usize>,
    non_escaping_vars: &'a BTreeMap<String, BTreeSet<String>>,
    stack_promotable_vars: &'a BTreeMap<String, BTreeSet<String>>,
    last_use_move_spans: &'a BTreeMap<String, BTreeSet<usize>>,
    non_escaping_pod_params: &'a BTreeSet<(String, usize)>,
    sret_pod_fns: &'a BTreeMap<String, LlvmRecordLayout>,
    opt_unboxed_fns: &'a BTreeSet<String>,
    opt_unboxed_methods: &'a BTreeMap<String, OptUnboxedMethodKind>,
    checked_overflow: bool,
    string_globals: &'a mut Vec<(String, String)>,
    string_intern: &'a mut BTreeMap<String, String>,
    unit_enum_tags: &'a mut BTreeSet<i64>,
    rcmask_globals: &'a mut Vec<(String, Vec<u64>)>,
    debug_sp_id: Option<u32>,
    dbg_locs: &'a mut Vec<(u32, u32, u32, u32)>,
    next_md_id: &'a mut u32,
    tmp: usize,
    lbl: usize,
    slot_id: usize,
    entry_allocas: String,
    code: String,
    var_ptrs: BTreeMap<String, String>,
    var_types: BTreeMap<String, TypeExpr>,
    inout_vars: BTreeSet<String>,
    owned_rc_vars: BTreeSet<String>,
    borrowed_rc_vars: BTreeSet<String>,
    always_unique_vars: BTreeSet<String>,
    fresh_heap_unique_vars: BTreeSet<String>,
    always_unique_fields: BTreeSet<(String, String)>,
    pending_inout_unique_hoists: BTreeMap<usize, Vec<String>>,
    stack_promoted_locals: BTreeSet<String>,
    stack_record_allocas: BTreeMap<String, (String, usize)>,
    stack_cstruct_allocas: BTreeMap<String, (String, usize)>,
    interproc_uniqueness: &'a InterprocUniqueness,
    cur_stack_promotable: BTreeSet<String>,
    cur_last_use_move_spans: BTreeSet<usize>,
    active_arena_mark: Option<String>,
    rc_scopes: Vec<Vec<(String, String)>>,
    stack_rc_scopes: Vec<Vec<(String, LlvmRecordLayout)>>,
    temp_rc_scopes: Vec<Vec<String>>,
    loop_stack: Vec<LlvmLoopCtx>,
    fn_returns_rc: bool,
    fn_ret_ty: Option<TypeExpr>,
    sret_out: Option<(String, LlvmRecordLayout)>,
    opt_unboxed_ret: bool,
    self_var: Option<String>,
    cur_fn_preemptible: bool,
    source_files: &'a [String],
    drop_tags: &'a BTreeSet<i64>,
    has_drops: bool,
    c_abi_arch: CAbiArch,
    cross_unit_linkage: bool,
    string_prefix: String,
    enable_trace: bool,
    trace_active: bool,
    target_cpu_attr: bool,
    terminated: bool,
}

static EMPTY_DROP_TAGS: BTreeSet<i64> = BTreeSet::new();
static EMPTY_INTERPROC_UNIQUENESS: InterprocUniqueness = InterprocUniqueness {
    fresh_unique_fns: BTreeSet::new(),
    fresh_unique_fields: BTreeMap::new(),
    non_escaping_params: BTreeSet::new(),
    non_escaping_record_fields: BTreeSet::new(),
};

#[derive(Clone, Copy)]
enum DirectCallMode<'a> {
    Sret(&'a str),
    OptUnboxed,
}


