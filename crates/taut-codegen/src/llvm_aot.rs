use crate::llvm_aot_rt::{
    TAUT_AOT_HTTP_C, TAUT_AOT_MAIN_CLI_C, TAUT_AOT_MAIN_STATS_C, TAUT_AOT_OS_C,
    TAUT_AOT_RUNTIME_C, TAUT_INLINE_IR_HELPERS, TAUT_NONATOMIC_RC_IR_HELPERS,
    TAUT_TBAA_METADATA,
};
use crate::llvm_runtime::{
    TAUT_AOT_NET_C, TAUT_AOT_SYNC_C, TAUT_AOT_SYSTEMS_CORE_C, TAUT_ATOMIC_RC_IR_HELPERS,
};
pub use crate::llvm_runtime::emit_c_header;
use crate::lower_interfaces::{DynInterfaceLayout, prepare_program_for_codegen};
use crate::perceus::{
    RC_MASK_ALL, TAG_CLOSURE, TAG_CSTRUCT, TAG_DYN, TAG_ENUM_BASE, TAG_ERR, TAG_LIST, TAG_NONE,
    TAG_OK, TAG_RECORD_BASE, TAG_SOME, TAG_TUPLE,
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

#[derive(Debug, Clone)]
struct LlvmFieldLayout {
    name: String,
    ty: TypeExpr,
    preds: Vec<Expr>,
    is_rc: bool,
}

#[derive(Debug, Clone)]
struct LlvmRecordLayout {
    tag: i64,
    fields: Vec<LlvmFieldLayout>,
    rc_mask: i64,
    where_clauses: Vec<Expr>,
    c_layout: Option<StructByteLayout>,
    has_drop: bool,
}

#[derive(Debug, Clone)]
struct LlvmEnumVariantLayout {
    enum_name: String,
    payload_tys: Vec<TypeExpr>,
}

#[derive(Debug, Clone)]
struct LlvmFnMeta {
    params_inout: Vec<bool>,
    param_tys: Vec<TypeExpr>,
    ret_ty: Option<TypeExpr>,
    returns_rc: bool,
}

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
            TAUT_AOT_RUNTIME_C.as_bytes(),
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

pub fn compile_with_options(
    program: &Program,
    output_path: &Path,
    opts: &BuildOptions,
) -> Result<BuildArtifact, String> {
    if let Some(hpath) = &opts.emit_header_path {
        if let Some(parent) = hpath.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let header = emit_c_header(program);
        fs::write(hpath, header).map_err(|e| e.to_string())?;
    }

    let pid = std::process::id();
    let seq = AOT_TMP_SEQ.fetch_add(1, Ordering::SeqCst);
    let tmp_ll = std::env::temp_dir().join(format!("taut_aot_{}_{}.ll", pid, seq));
    let tmp_rt = std::env::temp_dir().join(format!("taut_rt_{}_{}.c", pid, seq));

    let is_freestanding = opts
        .resolved_target
        .as_ref()
        .is_some_and(|t| t.freestanding);
    let is_host_target = opts
        .resolved_target
        .as_ref()
        .map(|t| t.is_host())
        .unwrap_or_else(|| opts.target_triple.is_none());
    let emit_obj_only_early = output_path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e == "o" || e == "obj");
    let split_by_package = opts.output_kind == OutputKind::Executable
        && is_host_target
        && !is_freestanding
        && !emit_obj_only_early
        && opts.emit_ll_path.is_none()
        && opts.pgo_gen.is_none()
        && opts.pgo_use.is_none();

    let fast_opt_flag = if opts.optimize_size {
        "-Oz"
    } else {
        match opts.opt_level.as_str() {
            "O0" | "-O0" => "-O0",
            "O1" | "-O1" => "-O1",
            "O2" | "-O2" => "-O2",
            "Os" | "-Os" => "-Os",
            "Oz" | "-Oz" => "-Oz",
            _ => "-O3",
        }
    };

    // Whole-build fast-path cache: when program AST, MIR hints, build flags & companion C sources
    // are 100% unchanged, skip `lower_interfaces`, LLVM IR emission, `clang -c`, and linking!
    let fast_bin_paths: Option<(PathBuf, PathBuf)> = if split_by_package {
        resolve_build_cache_dir(opts).map(|cd| {
            let _ = fs::create_dir_all(&cd);
            let fkey = compute_fast_whole_build_key(program, opts, fast_opt_flag);
            (
                cd.join(format!("fastbin_v1_{}.out", &fkey[..24])),
                cd.join(format!("fastbin_v1_{}.meta", &fkey[..24])),
            )
        })
    } else {
        None
    };
    if let Some((ref fbin, ref fmeta)) = fast_bin_paths
        && fbin.is_file()
        && fmeta.is_file()
    {
        if let Ok(meta_txt) = fs::read_to_string(fmeta) {
            let mut parts = meta_txt.split_whitespace();
            if let (Some(ir_s), Some(units_s)) = (parts.next(), parts.next())
                && let (Ok(ir_bytes), Ok(total_units)) =
                    (ir_s.parse::<usize>(), units_s.parse::<usize>())
            {
                if let Some(parent) = output_path.parent() {
                    let _ = fs::create_dir_all(parent);
                }
                fs::copy(fbin, output_path).map_err(|e| e.to_string())?;
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    let _ = fs::set_permissions(output_path, fs::Permissions::from_mode(0o755));
                }
                let binary_bytes = fs::metadata(output_path).map(|m| m.len()).unwrap_or(0);
                return Ok(BuildArtifact {
                    output_path: output_path.display().to_string(),
                    llvm_ir_bytes: ir_bytes,
                    binary_bytes,
                    opt_level: fast_opt_flag.to_string(),
                    cached_objects: total_units.max(1),
                    compiled_objects: 0,
                });
            }
        }
    }

    let ir_units = emit_llvm_ir_units_with_build_options(program, opts, split_by_package)?;
    let total_ir_bytes: usize = ir_units.iter().map(|(_, u)| u.len()).sum();
    let ir = if ir_units.len() == 1 {
        ir_units[0].1.clone()
    } else {
        String::new()
    };
    if ir_units.len() == 1 {
        fs::write(&tmp_ll, &ir).map_err(|e| e.to_string())?;
    }
    let uses_os = ir_units.iter().any(|(_, u)| ir_uses_os_syscalls(u));
    let uses_http = ir_units.iter().any(|(_, u)| ir_uses_http_syscalls(u));
    let uses_sync = ir_units.iter().any(|(_, u)| ir_uses_sync_runtime(u));
    let uses_net = ir_units.iter().any(|(_, u)| ir_uses_net_runtime(u));
    let uses_sys_core = ir_units.iter().any(|(_, u)| ir_uses_systems_core(u));

    let target_clang_args: Vec<String> = if let Some(rt) = &opts.resolved_target {
        rt.clang_compile_args()
    } else if let Some(triple) = &opts.target_triple {
        vec![format!("--target={}", triple)]
    } else {
        Vec::new()
    };

    let mut rt_c = String::with_capacity(TAUT_AOT_RUNTIME_C.len() + 16384);
    if is_freestanding {
        rt_c.push_str(TAUT_AOT_FREESTANDING_RT_C);
    } else {
        if opts.optimize_size && !opts.debug_info {
            rt_c.push_str("#define TAUT_RT_MINIMAL_SIZE 1\n");
        }
        if uses_sync {
            rt_c.push_str("#define TAUT_THREAD_SAFE 1\n#define TAUT_USE_SYNC 1\n");
        }
        rt_c.push_str(TAUT_AOT_RUNTIME_C);
        if uses_sys_core {
            rt_c.push_str(TAUT_AOT_SYSTEMS_CORE_C);
        }
        if uses_sync {
            rt_c.push_str(TAUT_AOT_SYNC_C);
        }
        if uses_net {
            rt_c.push_str(TAUT_AOT_NET_C);
        }
        if uses_os {
            rt_c.push_str(TAUT_AOT_OS_C);
        }
        if uses_http {
            rt_c.push_str(TAUT_AOT_HTTP_C);
        }
        if opts.output_kind == OutputKind::Executable {
            if uses_os {
                rt_c.push_str(TAUT_AOT_MAIN_CLI_C);
            } else {
                rt_c.push_str(TAUT_AOT_MAIN_STATS_C);
            }
        }
    }
    fs::write(&tmp_rt, &rt_c).map_err(|e| e.to_string())?;

    if let Some(p) = &opts.emit_ll_path {
        if let Some(parent) = p.parent() {
            let _ = fs::create_dir_all(parent);
        }
        fs::write(p, &ir).map_err(|e| e.to_string())?;
    }
    if let Some(parent) = output_path.parent() {
        let _ = fs::create_dir_all(parent);
    }

    let opt_flag = if opts.optimize_size {
        "-Oz"
    } else {
        match opts.opt_level.as_str() {
            "O0" | "-O0" => "-O0",
            "O1" | "-O1" => "-O1",
            "O2" | "-O2" => "-O2",
            "Os" | "-Os" => "-Os",
            "Oz" | "-Oz" => "-Oz",
            _ => "-O3",
        }
    };
    let use_gc_sections = !is_freestanding
        && (opts.optimize_size || (!opts.debug_info && opt_flag != "-O0"));
    let do_strip = opts.strip_symbols || (opts.optimize_size && !opts.debug_info);

    let apple_target = opts.resolved_target.as_ref().map(|t| t.is_apple()).unwrap_or_else(||
        opts.target_triple.as_deref().map_or(cfg!(target_vendor = "apple"), |t| t.contains("-apple-")));
    let windows_target = opts.resolved_target.as_ref().map(|t| t.is_windows()).unwrap_or_else(||
        opts.target_triple.as_deref().map_or(cfg!(target_os = "windows"), |t| t.contains("windows")));
    let target_os_tag = if apple_target {
        "macos"
    } else if windows_target {
        "windows"
    } else {
        "linux"
    };

    // Collect `@ffi.link("lib")`, `@ffi.link(framework = "Metal")`, and `@ffi.c_src("companion.m")` attributes
    let mut all_link_libs: Vec<String> = Vec::new();
    let mut all_link_frameworks: Vec<String> = Vec::new();
    let mut all_c_sources: Vec<PathBuf> = Vec::new();
    for item in &program.items {
        let (attrs_opt, span_fid) = match item {
            Item::ExternFn(ef) => (Some(&ef.attrs), ef.span.file_id),
            Item::Fn(f) => (Some(&f.attrs), f.span.file_id),
            _ => (None, 0),
        };
        if let Some(attrs) = attrs_opt {
            for lib in taut_syntax::layout::extract_link_libs_for_os(attrs, target_os_tag) {
                if !all_link_libs.contains(&lib) {
                    all_link_libs.push(lib);
                }
            }
            for fw in taut_syntax::layout::extract_link_frameworks_for_os(attrs, target_os_tag) {
                if !all_link_frameworks.contains(&fw) {
                    all_link_frameworks.push(fw);
                }
            }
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
                if !all_c_sources.contains(&canon) {
                    all_c_sources.push(canon);
                }
            }
        }
    }
    for lib in &opts.link_libs {
        if !all_link_libs.contains(lib) {
            all_link_libs.push(lib.clone());
        }
    }
    for csrc in &opts.extra_c_sources {
        let canon = fs::canonicalize(csrc).unwrap_or_else(|_| csrc.clone());
        if !all_c_sources.contains(&canon) {
            all_c_sources.push(canon);
        }
    }

    let has_objc_sources = all_c_sources.iter().any(|p| {
        p.extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e == "m" || e == "mm")
    });

    let has_thin_lto_linker = cfg!(target_os = "macos")
        || Command::new("ld.lld")
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success());
    let use_thin_lto = opts.output_kind == OutputKind::Executable
        && (opt_flag == "-O3" || opts.optimize_size)
        && !opts.debug_info
        && opts.target_triple.is_none()
        && !has_objc_sources
        && has_thin_lto_linker;

    // Content-addressed SHA-256 incremental object cache (respects TAUT_NO_CACHE=1 / TAUT_NO_DISK_CACHE=1)
    let cache_dir = resolve_build_cache_dir(opts);
    if let Some(cd) = &cache_dir {
        let _ = fs::create_dir_all(cd);
    }
    let flags_sig = format!(
        "opt={}|dbg={}|lto={}|gc={}|triple={}|args={}|sysroot={}",
        opt_flag,
        opts.debug_info,
        use_thin_lto,
        use_gc_sections,
        opts.target_triple.as_deref().unwrap_or("host"),
        target_clang_args.join(" "),
        opts.sysroot
            .as_ref()
            .map(|p| p.to_string_lossy().to_string())
            .unwrap_or_default()
    );

    let mut cached_objects = 0usize;
    let mut compiled_objects = 0usize;
    let mut temp_objs_to_clean: Vec<PathBuf> = Vec::new();

    let rt_input_path = if opts.output_kind == OutputKind::Executable && is_host_target {
        if let Some(cd) = &cache_dir {
            let rt_key = sha256_hex_parts(&[b"rt-v1", rt_c.as_bytes(), flags_sig.as_bytes()]);
            let rt_cache_obj = cd.join(format!("rt_{}.o", &rt_key[..24]));
            if rt_cache_obj.is_file() {
                cached_objects += 1;
                rt_cache_obj
            } else {
                let rt_tmp_obj = cd.join(format!("rt_tmp_{}_{}.o", pid, seq));
                let mut crt = Command::new("clang");
                crt.arg(opt_flag).arg("-c");
                if use_gc_sections {
                    crt.args(["-ffunction-sections", "-fdata-sections"]);
                }
                if use_thin_lto {
                    crt.arg("-flto=thin");
                }
                for ta in &target_clang_args {
                    crt.arg(ta);
                }
                if let Some(sr) = &opts.sysroot {
                    crt.arg("--sysroot").arg(sr);
                }
                if opts.debug_info {
                    crt.arg("-g");
                }
                crt.args([tmp_rt.to_str().unwrap(), "-o", rt_tmp_obj.to_str().unwrap()]);
                if crt.output().is_ok_and(|o| o.status.success()) {
                    compiled_objects += 1;
                    let _ = fs::rename(&rt_tmp_obj, &rt_cache_obj);
                }
                if rt_cache_obj.is_file() {
                    rt_cache_obj
                } else {
                    tmp_rt.clone()
                }
            }
        } else {
            compiled_objects += 1;
            tmp_rt.clone()
        }
    } else {
        compiled_objects += 1;
        tmp_rt.clone()
    };

    let res = match opts.output_kind {
        OutputKind::Object => {
            let mut c1 = Command::new("clang");
            c1.arg(opt_flag).arg("-c").arg("-Wno-override-module");
            for ta in &target_clang_args {
                c1.arg(ta);
            }
            if let Some(sr) = &opts.sysroot {
                c1.arg("--sysroot").arg(sr);
            }
            if opts.debug_info {
                c1.arg("-g");
            }
            c1.args([tmp_ll.to_str().unwrap(), "-o", output_path.to_str().unwrap()]);
            let o1 = c1.output().map_err(|e| format!("clang failed: {}", e))?;
            if !o1.status.success() {
                Err(format!(
                    "LLVM clang -c (target object) failed:\n{}",
                    String::from_utf8_lossy(&o1.stderr)
                ))
            } else {
                Ok(())
            }
        }
        OutputKind::StaticLib => {
            let tmp_obj_ll = std::env::temp_dir().join(format!("taut_ll_{}_{}.o", pid, seq));
            let tmp_obj_rt = std::env::temp_dir().join(format!("taut_rt_{}_{}.o", pid, seq));
            let mut extra_objs: Vec<PathBuf> = Vec::new();

            let mut c1 = Command::new("clang");
            c1.arg(opt_flag).arg("-c").arg("-Wno-override-module");
            for ta in &target_clang_args {
                c1.arg(ta);
            }
            if let Some(sr) = &opts.sysroot {
                c1.arg("--sysroot").arg(sr);
            }
            if opts.debug_info {
                c1.arg("-g");
            }
            c1.args([tmp_ll.to_str().unwrap(), "-o", tmp_obj_ll.to_str().unwrap()]);
            let o1 = c1.output().map_err(|e| format!("clang failed: {}", e))?;
            if !o1.status.success() {
                let _ = fs::remove_file(&tmp_ll);
                let _ = fs::remove_file(&tmp_rt);
                return Err(format!(
                    "LLVM clang -c (IR) failed:\n{}",
                    String::from_utf8_lossy(&o1.stderr)
                ));
            }

            let compile_rt = is_host_target || is_freestanding || opts.sysroot.is_some();
            if compile_rt {
                let mut c2 = Command::new("clang");
                c2.arg(opt_flag).arg("-c");
                for ta in &target_clang_args {
                    c2.arg(ta);
                }
                if let Some(sr) = &opts.sysroot {
                    c2.arg("--sysroot").arg(sr);
                }
                if opts.debug_info {
                    c2.arg("-g");
                }
                c2.args([tmp_rt.to_str().unwrap(), "-o", tmp_obj_rt.to_str().unwrap()]);
                let o2 = c2.output().map_err(|e| format!("clang failed: {}", e))?;
                if !o2.status.success() {
                    let _ = fs::remove_file(&tmp_ll);
                    let _ = fs::remove_file(&tmp_rt);
                    let _ = fs::remove_file(&tmp_obj_ll);
                    return Err(format!(
                        "LLVM clang -c (RT) failed:\n{}",
                        String::from_utf8_lossy(&o2.stderr)
                    ));
                }
            }

            for (idx, csrc) in all_c_sources.iter().enumerate() {
                let eo = std::env::temp_dir().join(format!("taut_ex_{}_{}_{}.o", pid, seq, idx));
                let mut ce = Command::new("clang");
                ce.arg(opt_flag).arg("-c");
                for ta in &target_clang_args {
                    ce.arg(ta);
                }
                if let Some(sr) = &opts.sysroot {
                    ce.arg("--sysroot").arg(sr);
                }
                if apple_target && csrc.extension().and_then(|e| e.to_str()).is_some_and(|e| e == "m" || e == "mm") {
                    ce.arg("-fobjc-arc");
                }
                if opts.debug_info {
                    ce.arg("-g");
                }
                ce.args([csrc.to_str().unwrap(), "-o", eo.to_str().unwrap()]);
                let oe = ce.output().map_err(|e| format!("clang failed: {}", e))?;
                if !oe.status.success() {
                    return Err(format!(
                        "LLVM clang -c ({}) failed:\n{}",
                        csrc.display(),
                        String::from_utf8_lossy(&oe.stderr)
                    ));
                }
                extra_objs.push(eo);
            }

            let _ = fs::remove_file(output_path);
            let ar_tool = if !is_host_target {
                if Command::new("llvm-ar").arg("--version").output().is_ok_and(|o| o.status.success()) {
                    "llvm-ar"
                } else if Path::new("/opt/homebrew/opt/llvm/bin/llvm-ar").exists() {
                    "/opt/homebrew/opt/llvm/bin/llvm-ar"
                } else {
                    "ar"
                }
            } else {
                "ar"
            };
            let mut ar = Command::new(ar_tool);
            ar.args(["rcs", output_path.to_str().unwrap(), tmp_obj_ll.to_str().unwrap()]);
            if compile_rt {
                ar.arg(tmp_obj_rt.to_str().unwrap());
            }
            for eo in &extra_objs {
                ar.arg(eo.to_str().unwrap());
            }
            let oar = ar.output().map_err(|e| format!("ar rcs failed: {}", e))?;
            let _ = fs::remove_file(&tmp_obj_ll);
            let _ = fs::remove_file(&tmp_obj_rt);
            for eo in &extra_objs {
                let _ = fs::remove_file(eo);
            }
            if !oar.status.success() {
                Err(format!("ar rcs failed:\n{}", String::from_utf8_lossy(&oar.stderr)))
            } else {
                Ok(())
            }
        }
        OutputKind::SharedLib | OutputKind::Executable => {
            let emit_obj_only = output_path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e == "o" || e == "obj");
            let is_target_gpu_bundle = opts.resolved_target.as_ref().is_some_and(|t| {
                (t.os == "linux" || t.os == "windows")
                    && t.build_tags
                        .iter()
                        .any(|b| b == "cuda" || b == "rocm" || b == "vulkan")
            });
            let is_target_win_bundle = opts
                .resolved_target
                .as_ref()
                .is_some_and(|t| t.os == "windows");
            let cross_gpu_bundle = opts.output_kind == OutputKind::Executable
                && !emit_obj_only
                && is_target_gpu_bundle
                && !is_host_target
                && opts.sysroot.is_none();
            if cross_gpu_bundle {
                // Cross-compiling a standalone Zero-Rust Linux/Windows GPU (CUDA/ROCm/Vulkan) binary without a target sysroot:
                // emit target-compiled object (`<out>.o`/`.obj`), cross-OS C runtime `<out>_rt.c`, and 1-command link script!
                let out_str = output_path.to_string_lossy().to_string();
                let obj_ext = if is_target_win_bundle { "obj" } else { "o" };
                let obj_path = PathBuf::from(format!("{}.{}", out_str, obj_ext));
                let rt_out_path = PathBuf::from(format!("{}_rt.c", out_str));
                let script_path = PathBuf::from(format!(
                    "{}_link.{}",
                    out_str,
                    if is_target_win_bundle { "bat" } else { "sh" }
                ));
                let mut c1 = Command::new("clang");
                c1.arg(opt_flag).arg("-c").arg("-Wno-override-module");
                for ta in &target_clang_args {
                    c1.arg(ta);
                }
                if opts.debug_info {
                    c1.arg("-g");
                }
                c1.args([tmp_ll.to_str().unwrap(), "-o", obj_path.to_str().unwrap()]);
                let o1 = c1.output().map_err(|e| format!("clang failed: {}", e))?;
                if !o1.status.success() {
                    Err(format!(
                        "LLVM clang -c (cross GPU object) failed:\n{}",
                        String::from_utf8_lossy(&o1.stderr)
                    ))
                } else {
                    fs::write(&rt_out_path, &rt_c).map_err(|e| e.to_string())?;
                    let obj_fname = obj_path.file_name().and_then(|s| s.to_str()).unwrap_or("app.o");
                    let rt_fname = rt_out_path.file_name().and_then(|s| s.to_str()).unwrap_or("app_rt.c");
                    let out_name = output_path
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("taut_gpu_app");
                    // Bundle all companion `@ffi.c_src` files AND their local `#include "..."` headers
                    // into a self-contained sibling `<out>_src/` directory and emit strictly relative paths
                    // (ZERO host build-machine absolute paths in `_link.bat` / `_link.sh`!).
                    let out_parent = output_path.parent().unwrap_or_else(|| Path::new("."));
                    let bundle_dir_name = format!("{}_src", out_name.trim_end_matches(".exe"));
                    let bundle_dir = out_parent.join(&bundle_dir_name);
                    let bundled_rel_csrcs = bundle_companion_c_sources(&all_c_sources, &bundle_dir)?;
                    let link_cmd = if is_target_win_bundle {
                        let exe_name = format!("{}.exe", out_name.trim_end_matches(".exe"));
                        let mut clang_args = format!(
                            "{} \"%DIR%{}\" \"%DIR%{}\"",
                            opt_flag, obj_fname, rt_fname
                        );
                        let mut msvc_args = format!("\"%DIR%{}\" \"%DIR%{}\"", obj_fname, rt_fname);
                        for rel in &bundled_rel_csrcs {
                            let win_rel = rel.replace('/', "\\");
                            clang_args.push_str(&format!(" \"%DIR%{}\\{}\"", bundle_dir_name, win_rel));
                            msvc_args.push_str(&format!(" \"%DIR%{}\\{}\"", bundle_dir_name, win_rel));
                        }
                        clang_args.push_str(" -lws2_32");
                        msvc_args.push_str(" ws2_32.lib");
                        for lib in &all_link_libs {
                            clang_args.push_str(&format!(" -l{}", lib));
                            msvc_args.push_str(&format!(" {}.lib", lib));
                        }
                        format!(
                            "@echo off\r\nsetlocal\r\nset \"DIR=%~dp0\"\r\nif \"%CC%\"==\"\" (\r\n  where clang >nul 2>nul && (set \"CC=clang\") || (set \"CC=cl\")\r\n)\r\nif /I \"%CC%\"==\"cl\" (\r\n  cl /nologo /O2 /MD {} /Fe:\"%DIR%{}\"\r\n) else (\r\n  \"%CC%\" {} -o \"%DIR%{}\"\r\n)\r\n",
                            msvc_args, exe_name, clang_args, exe_name
                        )
                    } else {
                        let mut s = format!(
                            "#!/usr/bin/env sh\nset -eu\nDIR=\"$(CDPATH= cd -- \"$(dirname -- \"$0\")\" && pwd)\"\nCC=\"${{CC:-clang}}\"\n\"$CC\" {} -s \"$DIR/{}\" \"$DIR/{}\"",
                            opt_flag, obj_fname, rt_fname
                        );
                        for rel in &bundled_rel_csrcs {
                            s.push_str(&format!(" \"$DIR/{}/{}\"", bundle_dir_name, rel));
                        }
                        s.push_str(" -lm -ldl -lpthread -lrt");
                        for lib in &all_link_libs {
                            s.push_str(&format!(" -l{}", lib));
                        }
                        s.push_str(&format!(" -o \"$DIR/{}\"\n", out_name));
                        s
                    };
                    fs::write(&script_path, &link_cmd).map_err(|e| e.to_string())?;
                    fs::copy(&obj_path, output_path).map_err(|e| e.to_string())?;
                    Ok(())
                }
            } else {
            // Package-level & single-unit content-addressed `.o` incremental compilation
            let mut compiled_ir_inputs: Vec<PathBuf> = Vec::new();
            let mut compiled_c_inputs: Vec<PathBuf> = Vec::new();
            let use_obj_cache = !emit_obj_only
                && opts.output_kind == OutputKind::Executable
                && is_host_target
                && opts.pgo_gen.is_none()
                && opts.pgo_use.is_none()
                && (cache_dir.is_some() || ir_units.len() > 1);

            if use_obj_cache {
                // Parallel compilation of uncached IR package units & companion C/ObjC sources!
                let ir_results: Vec<Result<(PathBuf, bool, bool), String>> = std::thread::scope(|s| {
                    let mut handles = Vec::with_capacity(ir_units.len());
                    for (u_idx, (pkg_id, unit_ir)) in ir_units.iter().enumerate() {
                        let pkg_id = *pkg_id;
                        let unit_ir = unit_ir.as_str();
                        let flags_sig_ref = flags_sig.as_str();
                        let cache_dir_ref = cache_dir.as_ref();
                        let target_args_ref = &target_clang_args;
                        let sysroot_ref = opts.sysroot.as_ref();
                        let debug_info = opts.debug_info;
                        handles.push(s.spawn(move || -> Result<(PathBuf, bool, bool), String> {
                            let ukey = sha256_hex_parts(&[b"ir-v1", unit_ir.as_bytes(), flags_sig_ref.as_bytes()]);
                            if let Some(cd) = cache_dir_ref {
                                let cached_o = cd.join(format!("unit_{}_{}.o", pkg_id, &ukey[..24]));
                                if cached_o.is_file() {
                                    return Ok((cached_o, true, false));
                                }
                                let tmp_u_ll = cd.join(format!("unit_tmp_{}_{}_{}.ll", pid, seq, u_idx));
                                let tmp_u_o = cd.join(format!("unit_tmp_{}_{}_{}.o", pid, seq, u_idx));
                                fs::write(&tmp_u_ll, unit_ir).map_err(|e| e.to_string())?;
                                let mut cu = Command::new("clang");
                                cu.arg(opt_flag).arg("-c").arg("-Wno-override-module");
                                if use_gc_sections {
                                    cu.args(["-ffunction-sections", "-fdata-sections"]);
                                }
                                if use_thin_lto {
                                    cu.arg("-flto=thin");
                                }
                                for ta in target_args_ref {
                                    cu.arg(ta);
                                }
                                if let Some(sr) = sysroot_ref {
                                    cu.arg("--sysroot").arg(sr);
                                }
                                if debug_info {
                                    cu.arg("-g");
                                }
                                cu.args([tmp_u_ll.to_str().unwrap(), "-o", tmp_u_o.to_str().unwrap()]);
                                let ou = cu.output().map_err(|e| format!("failed to invoke LLVM clang -c: {}", e))?;
                                let _ = fs::remove_file(&tmp_u_ll);
                                if !ou.status.success() {
                                    let _ = fs::remove_file(&tmp_u_o);
                                    return Err(format!(
                                        "LLVM clang -c (unit pkg={}) failed:\nstdout: {}\nstderr: {}",
                                        pkg_id,
                                        String::from_utf8_lossy(&ou.stdout),
                                        String::from_utf8_lossy(&ou.stderr)
                                    ));
                                }
                                let _ = fs::rename(&tmp_u_o, &cached_o);
                                Ok((cached_o, false, false))
                            } else {
                                let tmp_u_ll = std::env::temp_dir().join(format!("taut_u_{}_{}_{}.ll", pid, seq, u_idx));
                                let tmp_u_o = std::env::temp_dir().join(format!("taut_u_{}_{}_{}.o", pid, seq, u_idx));
                                fs::write(&tmp_u_ll, unit_ir).map_err(|e| e.to_string())?;
                                let mut cu = Command::new("clang");
                                cu.arg(opt_flag).arg("-c").arg("-Wno-override-module");
                                if use_gc_sections {
                                    cu.args(["-ffunction-sections", "-fdata-sections"]);
                                }
                                if use_thin_lto {
                                    cu.arg("-flto=thin");
                                }
                                for ta in target_args_ref {
                                    cu.arg(ta);
                                }
                                if let Some(sr) = sysroot_ref {
                                    cu.arg("--sysroot").arg(sr);
                                }
                                if debug_info {
                                    cu.arg("-g");
                                }
                                cu.args([tmp_u_ll.to_str().unwrap(), "-o", tmp_u_o.to_str().unwrap()]);
                                let ou = cu.output().map_err(|e| format!("failed to invoke LLVM clang -c: {}", e))?;
                                let _ = fs::remove_file(&tmp_u_ll);
                                if !ou.status.success() {
                                    let _ = fs::remove_file(&tmp_u_o);
                                    return Err(format!(
                                        "LLVM clang -c (unit pkg={}) failed:\nstdout: {}\nstderr: {}",
                                        pkg_id,
                                        String::from_utf8_lossy(&ou.stdout),
                                        String::from_utf8_lossy(&ou.stderr)
                                    ));
                                }
                                Ok((tmp_u_o, false, true))
                            }
                        }));
                    }
                    handles.into_iter().map(|h| h.join().unwrap_or_else(|_| Err("unit compile thread panicked".into()))).collect()
                });
                for item in ir_results {
                    let (obj_p, was_cached, is_tmp) = item?;
                    if was_cached {
                        cached_objects += 1;
                    } else {
                        compiled_objects += 1;
                    }
                    if is_tmp {
                        temp_objs_to_clean.push(obj_p.clone());
                    }
                    compiled_ir_inputs.push(obj_p);
                }

                let c_results: Vec<Result<(PathBuf, bool), String>> = std::thread::scope(|s| {
                    let mut handles = Vec::with_capacity(all_c_sources.len());
                    for (c_idx, csrc) in all_c_sources.iter().enumerate() {
                        let flags_sig_ref = flags_sig.as_str();
                        let cache_dir_ref = cache_dir.as_ref();
                        let target_args_ref = &target_clang_args;
                        let sysroot_ref = opts.sysroot.as_ref();
                        let debug_info = opts.debug_info;
                        handles.push(s.spawn(move || -> Result<(PathBuf, bool), String> {
                            if let Some(cd) = cache_dir_ref {
                                let mut h = Sha256::new();
                                h.update(b"csrc-v1\x00");
                                h.update(flags_sig_ref.as_bytes());
                                h.update(b"\x00");
                                let mut visited = BTreeSet::new();
                                hash_c_source_tree(csrc, &mut visited, &mut h);
                                let ckey = format!("{:x}", h.finalize());
                                let cached_co = cd.join(format!("csrc_{}.o", &ckey[..24]));
                                if cached_co.is_file() {
                                    return Ok((cached_co, true));
                                }
                                let tmp_co = cd.join(format!("csrc_tmp_{}_{}_{}.o", pid, seq, c_idx));
                                let mut cc = Command::new("clang");
                                cc.arg(opt_flag).arg("-c");
                                if use_gc_sections {
                                    cc.args(["-ffunction-sections", "-fdata-sections"]);
                                }
                                for ta in target_args_ref {
                                    cc.arg(ta);
                                }
                                if let Some(sr) = sysroot_ref {
                                    cc.arg("--sysroot").arg(sr);
                                }
                                if apple_target && csrc.extension().and_then(|e| e.to_str()).is_some_and(|e| e == "m" || e == "mm") {
                                    cc.arg("-fobjc-arc");
                                }
                                if debug_info {
                                    cc.arg("-g");
                                }
                                cc.args([csrc.to_str().unwrap(), "-o", tmp_co.to_str().unwrap()]);
                                let oc = cc.output().map_err(|e| format!("clang -c ({}) failed: {}", csrc.display(), e))?;
                                if !oc.status.success() {
                                    let _ = fs::remove_file(&tmp_co);
                                    return Err(format!(
                                        "LLVM clang -c ({}) failed:\n{}",
                                        csrc.display(),
                                        String::from_utf8_lossy(&oc.stderr)
                                    ));
                                }
                                let _ = fs::rename(&tmp_co, &cached_co);
                                Ok((cached_co, false))
                            } else {
                                Ok((csrc.clone(), false))
                            }
                        }));
                    }
                    handles.into_iter().map(|h| h.join().unwrap_or_else(|_| Err("csrc compile thread panicked".into()))).collect()
                });
                for item in c_results {
                    let (obj_p, was_cached) = item?;
                    if was_cached {
                        cached_objects += 1;
                    } else {
                        compiled_objects += 1;
                    }
                    compiled_c_inputs.push(obj_p);
                }
            } else {
                compiled_objects += 1 + all_c_sources.len();
            }

            let mut cmd = Command::new("clang");
            cmd.arg(opt_flag);
            for ta in &target_clang_args {
                cmd.arg(ta);
            }
            if let Some(sr) = &opts.sysroot {
                cmd.arg("--sysroot").arg(sr);
            }
            if let Some(ld) = &opts.linker {
                cmd.arg(format!("-fuse-ld={}", ld));
            }
            if let Some(pg) = &opts.pgo_gen {
                cmd.arg(format!("-fprofile-instr-generate={}", pg.display()));
            }
            if let Some(pu) = &opts.pgo_use {
                cmd.arg(format!("-fprofile-instr-use={}", pu.display()));
            }
            if opts.debug_info {
                cmd.arg("-g");
            }
            if emit_obj_only {
                cmd.args(["-c", "-Wno-override-module", tmp_ll.to_str().unwrap()]);
            } else {
                if opts.output_kind == OutputKind::SharedLib {
                    cmd.args(["-shared", "-fPIC"]);
                } else if use_thin_lto {
                    cmd.arg("-flto=thin");
                    if cfg!(target_os = "linux") && opts.linker.is_none() {
                        cmd.arg("-fuse-ld=lld");
                    }
                }
                if has_objc_sources && apple_target && !use_obj_cache {
                    cmd.arg("-fobjc-arc");
                }
                if is_target_gpu_bundle && !is_target_win_bundle && opts.output_kind == OutputKind::Executable && !opts.debug_info {
                    cmd.arg("-s");
                }
                if use_gc_sections {
                    if apple_target {
                        cmd.arg("-Wl,-dead_strip");
                    } else {
                        cmd.arg("-Wl,--gc-sections");
                    }
                }
                if do_strip {
                    if apple_target {
                        cmd.args(["-Wl,-x", "-Wl,-S"]);
                    } else {
                        cmd.arg("-Wl,-s");
                    }
                }
                cmd.arg("-Wno-override-module");
                if use_obj_cache {
                    for uo in &compiled_ir_inputs {
                        cmd.arg(uo.to_str().unwrap());
                    }
                    cmd.arg(rt_input_path.to_str().unwrap());
                    for co in &compiled_c_inputs {
                        cmd.arg(co.to_str().unwrap());
                    }
                } else {
                    cmd.args([
                        tmp_ll.to_str().unwrap(),
                        rt_input_path.to_str().unwrap(),
                    ]);
                    for csrc in &all_c_sources {
                        cmd.arg(csrc.to_str().unwrap());
                    }
                }
                for dir in &opts.link_dirs {
                    cmd.arg(format!("-L{}", dir));
                }
                if is_target_win_bundle {
                    cmd.arg("-lws2_32");
                } else {
                    if uses_http {
                        cmd.args(["-lcurl", "-lpthread"]);
                    } else if (uses_sync || is_target_gpu_bundle) && !is_freestanding {
                        cmd.arg("-lpthread");
                    }
                    if ((cfg!(target_os = "linux") && is_host_target) || is_target_gpu_bundle) && !is_freestanding {
                        cmd.args(["-lm", "-ldl"]);
                    }
                }
                for lib in &all_link_libs {
                    cmd.arg(format!("-l{}", lib));
                }
                if apple_target {
                    for fw in &all_link_frameworks { cmd.args(["-framework", fw]); }
                }
                if let Some(rt) = &opts.resolved_target {
                    for ldf in &rt.ldflags {
                        cmd.arg(format!("-Wl,{}", ldf));
                    }
                }
            }
            // Full linked-binary cache when all inputs are content-addressed `.o` units in `cache_dir`:
            // if nothing changed (same IR unit hashes, runtime obj, C/ObjC shim objs, link flags & libs),
            // skip `clang`/`ld` completely and copy the cached executable in ~1ms!
            let cached_bin_path: Option<PathBuf> = if use_obj_cache {
                cache_dir.as_ref().map(|cd| {
                    let mut parts: Vec<String> = Vec::new();
                    parts.push("bin-v1".into());
                    parts.push(flags_sig.clone());
                    for uo in &compiled_ir_inputs {
                        parts.push(uo.file_name().and_then(|s| s.to_str()).unwrap_or("").to_string());
                    }
                    parts.push(
                        rt_input_path
                            .file_name()
                            .and_then(|s| s.to_str())
                            .unwrap_or("")
                            .to_string(),
                    );
                    for co in &compiled_c_inputs {
                        parts.push(co.file_name().and_then(|s| s.to_str()).unwrap_or("").to_string());
                    }
                    parts.push(format!(
                        "L:{:?}|l:{:?}|fw:{:?}|http:{}|sync:{}|gpu:{}",
                        opts.link_dirs,
                        all_link_libs,
                        all_link_frameworks,
                        uses_http,
                        uses_sync,
                        is_target_gpu_bundle
                    ));
                    let joined = parts.join("\n");
                    let bkey = sha256_hex_parts(&[joined.as_bytes()]);
                    cd.join(format!("bin_{}.out", &bkey[..24]))
                })
            } else {
                None
            };
            if let Some(ref cbin) = cached_bin_path
                && cbin.is_file()
            {
                fs::copy(cbin, output_path).map_err(|e| e.to_string())?;
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    let _ = fs::set_permissions(output_path, fs::Permissions::from_mode(0o755));
                }
                Ok(())
            } else {
                cmd.args(["-o", output_path.to_str().unwrap()]);
                let out = cmd
                    .output()
                    .map_err(|e| format!("failed to invoke LLVM clang: {}", e))?;
                if !out.status.success() {
                    Err(format!(
                        "LLVM clang compilation failed:\nstdout: {}\nstderr: {}",
                        String::from_utf8_lossy(&out.stdout),
                        String::from_utf8_lossy(&out.stderr)
                    ))
                } else {
                    if let Some(ref cbin) = cached_bin_path {
                        let tmp_bin = cbin.with_extension(format!("{}.tmp", pid));
                        if fs::copy(output_path, &tmp_bin).is_ok() {
                            let _ = fs::rename(&tmp_bin, cbin);
                        }
                    }
                    Ok(())
                }
            }
            }
        }
    };

    let _ = fs::remove_file(&tmp_ll);
    let _ = fs::remove_file(&tmp_rt);
    for p in &temp_objs_to_clean {
        let _ = fs::remove_file(p);
    }
    res?;

    if let Some((ref fbin, ref fmeta)) = fast_bin_paths {
        let total_units = (cached_objects + compiled_objects).max(1);
        let tmp_fb = fbin.with_extension(format!("{}.{}.tmp", pid, seq));
        if fs::copy(output_path, &tmp_fb).is_ok() {
            let _ = fs::rename(&tmp_fb, fbin);
            let tmp_fm = fmeta.with_extension(format!("{}.{}.tmp", pid, seq));
            if fs::write(&tmp_fm, format!("{} {}", total_ir_bytes, total_units)).is_ok() {
                let _ = fs::rename(&tmp_fm, fmeta);
            }
        }
    }

    let binary_bytes = fs::metadata(output_path).map(|m| m.len()).unwrap_or(0);
    Ok(BuildArtifact {
        output_path: output_path.display().to_string(),
        llvm_ir_bytes: total_ir_bytes,
        binary_bytes,
        opt_level: opt_flag.to_string(),
        cached_objects,
        compiled_objects,
    })
}

/// Returns true if LLVM's `lli` JIT executor is available on PATH (e.g. Homebrew LLVM 22).
pub fn has_llvm_lli() -> bool {
    static HAS_LLI: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *HAS_LLI.get_or_init(|| {
        Command::new("lli")
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success())
    })
}

fn resolve_dylib_for_lli(lib: &str, link_dirs: &[String]) -> Option<PathBuf> {
    let fname = format!("lib{}.dylib", lib);
    for dir in link_dirs {
        let p = Path::new(dir).join(&fname);
        if p.exists() {
            return Some(p);
        }
    }
    for sys_dir in ["/opt/homebrew/lib", "/usr/local/lib", "/usr/lib"] {
        let p = Path::new(sys_dir).join(&fname);
        if p.exists() {
            return Some(p);
        }
    }
    // On modern macOS, system dylibs (e.g. libsqlite3.dylib, libcurl.dylib) live inside the
    // dyld shared cache so Path::exists() is false, yet dlopen("/usr/lib/libX.dylib") succeeds.
    Some(PathBuf::from(format!("/usr/lib/{}", fname)))
}

fn build_or_get_cached_rt_bc(rt_c: &str, pid: u32, seq: u64) -> Result<PathBuf, String> {
    let mut rt_hash: u64 = 0xcbf29ce484222325;
    for &b in rt_c.as_bytes() {
        rt_hash ^= b as u64;
        rt_hash = rt_hash.wrapping_mul(0x100000001b3);
    }
    let cache_bc = std::env::temp_dir().join(format!("taut_rt_cache_lli_{:016x}.bc", rt_hash));
    if !cache_bc.exists() {
        let tmp_c = std::env::temp_dir().join(format!("taut_rt_bc_{}_{}.c", pid, seq));
        let tmp_bc = std::env::temp_dir().join(format!("taut_rt_bc_{}_{}.bc", pid, seq));
        fs::write(&tmp_c, rt_c).map_err(|e| e.to_string())?;
        let out = Command::new("clang")
            .args([
                "-O1",
                "-DTAUT_LLI_MODE=1",
                "-emit-llvm",
                "-c",
                tmp_c.to_str().unwrap(),
                "-o",
                tmp_bc.to_str().unwrap(),
            ])
            .output()
            .map_err(|e| format!("clang -emit-llvm failed: {}", e))?;
        let _ = fs::remove_file(&tmp_c);
        if !out.status.success() {
            let _ = fs::remove_file(&tmp_bc);
            return Err(format!(
                "clang -emit-llvm for runtime failed:\n{}",
                String::from_utf8_lossy(&out.stderr)
            ));
        }
        let _ = fs::rename(&tmp_bc, &cache_bc);
    }
    Ok(cache_bc)
}

/// Runs a C driver file linked against a Taut library program via `lli` (fast macOS test mode)
/// or executes `native_bin` directly when `TAUT_TEST_NATIVE_EXEC=1` or on non-macOS hosts.
pub fn run_c_driver_against_taut_lib_for_test(
    taut_lib: &Program,
    c_main_path: &Path,
    native_bin: &Path,
    opts: &BuildOptions,
) -> Result<std::process::Output, String> {
    let use_lli = cfg!(target_os = "macos")
        && std::env::var("TAUT_TEST_NATIVE_EXEC").as_deref() != Ok("1")
        && has_llvm_lli();
    if !use_lli {
        return Command::new(native_bin)
            .output()
            .map_err(|e| format!("failed to run {}: {}", native_bin.display(), e));
    }
    let pid = std::process::id();
    let seq = AOT_TMP_SEQ.fetch_add(1, Ordering::SeqCst);
    let ir = emit_llvm_ir_with_build_options(taut_lib, opts)?;
    if ir_uses_sync_runtime(&ir) {
        return Command::new(native_bin)
            .output()
            .map_err(|e| format!("failed to run {}: {}", native_bin.display(), e));
    }
    let tmp_ll = std::env::temp_dir().join(format!("taut_lli_lib_{}_{}.ll", pid, seq));
    let tmp_c_bc = std::env::temp_dir().join(format!("taut_lli_cdrv_{}_{}.bc", pid, seq));
    fs::write(&tmp_ll, &ir).map_err(|e| e.to_string())?;
    let cc = Command::new("clang")
        .args([
            "-O1",
            "-emit-llvm",
            "-c",
            c_main_path.to_str().unwrap(),
            "-o",
            tmp_c_bc.to_str().unwrap(),
        ])
        .output()
        .map_err(|e| format!("clang -emit-llvm c_driver failed: {}", e))?;
    if !cc.status.success() {
        let _ = fs::remove_file(&tmp_ll);
        return Err(format!(
            "clang -emit-llvm c_driver failed:\n{}",
            String::from_utf8_lossy(&cc.stderr)
        ));
    }
    let mut rt_src = String::from(TAUT_AOT_RUNTIME_C);
    if ir_uses_systems_core(&ir) {
        rt_src.push_str(TAUT_AOT_SYSTEMS_CORE_C);
    }
    let rt_bc = build_or_get_cached_rt_bc(&rt_src, pid, seq)?;
    let out = Command::new("lli")
        .arg(format!("--extra-module={}", tmp_ll.display()))
        .arg(format!("--extra-module={}", rt_bc.display()))
        .arg(&tmp_c_bc)
        .output()
        .map_err(|e| format!("lli failed: {}", e));
    let _ = fs::remove_file(&tmp_ll);
    let _ = fs::remove_file(&tmp_c_bc);
    out
}

/// Compiles a Taut program to a real native binary with `clang` (verifying full IR emission,
/// optimization, and native linking) and executes it for test verification.
/// On macOS, executes the exact emitted LLVM IR + cached C runtime bitcode through LLVM's `lli`
/// ORC JIT (unless `TAUT_TEST_NATIVE_EXEC=1`), bypassing the ~4.3s/binary macOS `syspolicyd`
/// first-launch scan while preserving 100% real ARM64 LLVM execution and native `clang` link verification.
pub fn compile_and_run_for_test(
    program: &Program,
    bin_path: &Path,
    opts: &BuildOptions,
) -> Result<(BuildArtifact, std::process::Output), String> {
    let use_lli = cfg!(target_os = "macos")
        && std::env::var("TAUT_TEST_NATIVE_EXEC").as_deref() != Ok("1")
        && has_llvm_lli();

    let pid = std::process::id();
    let seq = AOT_TMP_SEQ.fetch_add(1, Ordering::SeqCst);
    let tmp_keep_ll = if use_lli && opts.emit_ll_path.is_none() {
        Some(std::env::temp_dir().join(format!("taut_lli_prog_{}_{}.ll", pid, seq)))
    } else {
        None
    };
    let mut build_opts = opts.clone();
    if let Some(p) = &tmp_keep_ll {
        build_opts.emit_ll_path = Some(p.clone());
    }

    // 1. Always verify full real native compilation & linking with `clang`!
    let art = compile_with_options(program, bin_path, &build_opts)?;

    if !use_lli {
        let out = Command::new(bin_path)
            .output()
            .map_err(|e| format!("failed to execute {}: {}", bin_path.display(), e))?;
        let _ = fs::remove_file(bin_path);
        return Ok((art, out));
    }

    // 2. Execute the exact emitted LLVM IR + cached runtime bitcode via `lli` (20-40ms in parallel!).
    let ll_path = build_opts.emit_ll_path.as_ref().unwrap();
    let ir = fs::read_to_string(ll_path).map_err(|e| e.to_string())?;
    let uses_os = ir_uses_os_syscalls(&ir);
    let uses_http = ir_uses_http_syscalls(&ir);
    let uses_sync = ir_uses_sync_runtime(&ir);
    let uses_net = ir_uses_net_runtime(&ir);
    let uses_sys_core = ir_uses_systems_core(&ir);

    if uses_sync {
        // Multithreaded Biased RC uses native Mach-O TLS (`__thread taut_tls_owner_tid`),
        // which LLVM ORC JIT (`lli`) does not emulate; run the already-compiled native binary!
        let out = Command::new(bin_path)
            .output()
            .map_err(|e| format!("failed to execute {}: {}", bin_path.display(), e))?;
        let _ = fs::remove_file(bin_path);
        if let Some(p) = &tmp_keep_ll {
            let _ = fs::remove_file(p);
        }
        return Ok((art, out));
    }

    let mut rt_c = String::with_capacity(TAUT_AOT_RUNTIME_C.len() + 16384);
    if uses_sync {
        rt_c.push_str("#define TAUT_THREAD_SAFE 1\n#define TAUT_USE_SYNC 1\n");
    }
    rt_c.push_str(TAUT_AOT_RUNTIME_C);
    if uses_sys_core {
        rt_c.push_str(TAUT_AOT_SYSTEMS_CORE_C);
    }
    if uses_sync {
        rt_c.push_str(TAUT_AOT_SYNC_C);
    }
    if uses_net {
        rt_c.push_str(TAUT_AOT_NET_C);
    }
    if uses_os {
        rt_c.push_str(TAUT_AOT_OS_C);
    }
    if uses_http {
        rt_c.push_str(TAUT_AOT_HTTP_C);
    }
    if uses_os {
        rt_c.push_str(TAUT_AOT_MAIN_CLI_C);
    } else {
        rt_c.push_str(TAUT_AOT_MAIN_STATS_C);
    }

    let rt_bc = build_or_get_cached_rt_bc(&rt_c, pid, seq)?;

    let mut extra_bcs: Vec<PathBuf> = Vec::new();
    for (idx, csrc) in opts.extra_c_sources.iter().enumerate() {
        let ebc = std::env::temp_dir().join(format!("taut_lli_ex_{}_{}_{}.bc", pid, seq, idx));
        let co = Command::new("clang")
            .args([
                "-O1",
                "-emit-llvm",
                "-c",
                csrc.to_str().unwrap(),
                "-o",
                ebc.to_str().unwrap(),
            ])
            .output()
            .map_err(|e| format!("clang -emit-llvm extra C failed: {}", e))?;
        if !co.status.success() {
            let _ = fs::remove_file(bin_path);
            if let Some(p) = &tmp_keep_ll {
                let _ = fs::remove_file(p);
            }
            return Err(format!(
                "clang -emit-llvm ({}) failed:\n{}",
                csrc.display(),
                String::from_utf8_lossy(&co.stderr)
            ));
        }
        extra_bcs.push(ebc);
    }

    // Collect `@ffi.link("lib")` libraries + load `crypto` before `ssl` for clean symbol resolution.
    let mut all_libs: Vec<String> = Vec::new();
    for item in &program.items {
        let attrs_opt = match item {
            Item::ExternFn(ef) => Some(&ef.attrs),
            Item::Fn(f) => Some(&f.attrs),
            _ => None,
        };
        if let Some(attrs) = attrs_opt {
            for lib in extract_link_libs(attrs) {
                if !all_libs.contains(&lib) {
                    all_libs.push(lib);
                }
            }
        }
    }
    for lib in &opts.link_libs {
        if !all_libs.contains(lib) {
            all_libs.push(lib.clone());
        }
    }
    if uses_http && !all_libs.iter().any(|l| l == "curl") {
        all_libs.push("curl".into());
    }
    all_libs.sort_by_key(|l| if l == "crypto" { 0 } else if l == "ssl" { 1 } else { 2 });

    let mut lli = Command::new("lli");
    for lib in &all_libs {
        if let Some(dylib) = resolve_dylib_for_lli(lib, &opts.link_dirs) {
            lli.arg(format!("--dlopen={}", dylib.display()));
        }
    }
    lli.arg(format!("--extra-module={}", ll_path.display()));
    for ebc in &extra_bcs {
        lli.arg(format!("--extra-module={}", ebc.display()));
    }
    lli.arg(&rt_bc);

    let out = lli
        .output()
        .map_err(|e| format!("failed to run lli: {}", e))?;

    let _ = fs::remove_file(bin_path);
    if let Some(p) = &tmp_keep_ll {
        let _ = fs::remove_file(p);
    }
    for ebc in &extra_bcs {
        let _ = fs::remove_file(ebc);
    }
    Ok((art, out))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CAbiArch {
    Aarch64,
    X86_64SysV,
    X86_64Win64,
}

impl CAbiArch {
    fn from_triple(triple: Option<&str>) -> Self {
        if let Some(t) = triple {
            let tl = t.to_ascii_lowercase();
            if tl.contains("aarch64") || tl.contains("arm64") {
                return Self::Aarch64;
            }
            if tl.contains("windows") || tl.contains("msvc") || tl.contains("mingw") {
                return Self::X86_64Win64;
            }
            if tl.contains("x86_64") || tl.contains("amd64") {
                return Self::X86_64SysV;
            }
        }
        if cfg!(target_arch = "aarch64") {
            Self::Aarch64
        } else if cfg!(target_os = "windows") {
            Self::X86_64Win64
        } else {
            Self::X86_64SysV
        }
    }
}

#[derive(Debug, Clone)]
enum CAbiStructMode {
    /// Passed and returned directly as a single LLVM register value (e.g. `i64`, `[2 x i64]`, `[2 x double]`, `[4 x float]`).
    Direct { llvm_ty: String, slot_bytes: usize },
    /// SysV x86_64 two-eightbyte register pair: passed as 2 scalar params `(eb0, eb1)`, returned as `{ eb0, eb1 }`.
    Pair { eb0: String, eb1: String },
    /// Indirect memory pass: param via `ptr` (or `ptr byval([size x i8]) align <align>` on SysV x86_64);
    /// return via hidden first `ptr sret([size x i8]) align <align>` parameter with `void` return.
    Indirect { size: usize, align: usize, use_byval: bool },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CAbiLeafKind {
    F32,
    F64,
    Int,
}

fn collect_c_abi_leaves(
    ty: &TypeExpr,
    base_off: usize,
    aliases: &BTreeMap<String, TypeExpr>,
    records: &BTreeMap<String, LlvmRecordLayout>,
    out: &mut Vec<(usize, usize, CAbiLeafKind)>,
) {
    let resolved = resolve_alias_ty(ty, aliases);
    match resolved {
        TypeExpr::Named { name, args, .. } => {
            if let Some(sk) = ScalarKind::from_name(&name) {
                let kind = match sk {
                    ScalarKind::F32 => CAbiLeafKind::F32,
                    ScalarKind::F64 => CAbiLeafKind::F64,
                    _ => CAbiLeafKind::Int,
                };
                out.push((base_off, sk.byte_size(), kind));
            } else if name == "Bool" {
                out.push((base_off, 1, CAbiLeafKind::Int));
            } else if matches!(name.as_str(), "Ptr" | "MutPtr" | "CStr") {
                out.push((base_off, 8, CAbiLeafKind::Int));
            } else if args.is_empty() {
                if let Some(cl) = records.get(&name).and_then(|r| r.c_layout.as_ref()) {
                    for f in &cl.fields {
                        collect_c_abi_leaves(&f.ty, base_off + f.byte_offset, aliases, records, out);
                    }
                } else {
                    out.push((base_off, 8, CAbiLeafKind::Int));
                }
            } else {
                out.push((base_off, 8, CAbiLeafKind::Int));
            }
        }
        TypeExpr::Array { elem, len, .. } => {
            let mut one = Vec::new();
            collect_c_abi_leaves(&elem, 0, aliases, records, &mut one);
            let elem_sz = one
                .iter()
                .map(|(o, s, _)| o + s)
                .max()
                .unwrap_or(8);
            for i in 0..len {
                for &(o, s, k) in &one {
                    out.push((base_off + i * elem_sz + o, s, k));
                }
            }
        }
        _ => out.push((base_off, 8, CAbiLeafKind::Int)),
    }
}

fn c_struct_layout_of_ty(
    ty: &TypeExpr,
    aliases: &BTreeMap<String, TypeExpr>,
    records: &BTreeMap<String, LlvmRecordLayout>,
) -> Option<StructByteLayout> {
    match resolve_alias_ty(ty, aliases) {
        TypeExpr::Named { name, args, .. } if args.is_empty() => {
            records.get(&name).and_then(|r| r.c_layout.clone())
        }
        _ => None,
    }
}

fn classify_c_struct_abi(
    arch: CAbiArch,
    lay: &StructByteLayout,
    aliases: &BTreeMap<String, TypeExpr>,
    records: &BTreeMap<String, LlvmRecordLayout>,
) -> CAbiStructMode {
    let sz = lay.size.max(1);
    let align = lay.align.max(1);
    let mut leaves = Vec::new();
    for f in &lay.fields {
        collect_c_abi_leaves(&f.ty, f.byte_offset, aliases, records, &mut leaves);
    }
    match arch {
        CAbiArch::Aarch64 => {
            if !lay.is_packed && !lay.is_union && !leaves.is_empty() && leaves.len() <= 4 {
                if leaves.iter().all(|&(_, _, k)| k == CAbiLeafKind::F32) && sz == leaves.len() * 4 {
                    let ty = if leaves.len() == 1 {
                        "float".to_string()
                    } else {
                        format!("[{} x float]", leaves.len())
                    };
                    return CAbiStructMode::Direct { llvm_ty: ty, slot_bytes: sz };
                }
                if leaves.iter().all(|&(_, _, k)| k == CAbiLeafKind::F64) && sz == leaves.len() * 8 {
                    let ty = if leaves.len() == 1 {
                        "double".to_string()
                    } else {
                        format!("[{} x double]", leaves.len())
                    };
                    return CAbiStructMode::Direct { llvm_ty: ty, slot_bytes: sz };
                }
            }
            if sz <= 1 {
                CAbiStructMode::Direct { llvm_ty: "i8".into(), slot_bytes: 1 }
            } else if sz <= 2 {
                CAbiStructMode::Direct { llvm_ty: "i16".into(), slot_bytes: 2 }
            } else if sz <= 4 {
                CAbiStructMode::Direct { llvm_ty: "i32".into(), slot_bytes: 4 }
            } else if sz <= 8 {
                CAbiStructMode::Direct { llvm_ty: "i64".into(), slot_bytes: 8 }
            } else if sz <= 16 {
                CAbiStructMode::Direct { llvm_ty: "[2 x i64]".into(), slot_bytes: 16 }
            } else {
                CAbiStructMode::Indirect { size: sz, align, use_byval: false }
            }
        }
        CAbiArch::X86_64SysV => {
            if sz > 16 || lay.is_packed {
                return CAbiStructMode::Indirect { size: sz, align, use_byval: true };
            }
            let classify_eb = |eb_idx: usize| -> String {
                let start = eb_idx * 8;
                let end = sz.min(start + 8);
                let mut any_int = false;
                let mut f32_cnt = 0usize;
                let mut f64_cnt = 0usize;
                let mut max_end = start;
                for &(off, lsz, kind) in &leaves {
                    let lend = off + lsz;
                    if lend > start && off < end {
                        if lend.min(end) > max_end {
                            max_end = lend.min(end);
                        }
                        match kind {
                            CAbiLeafKind::Int => any_int = true,
                            CAbiLeafKind::F32 => f32_cnt += 1,
                            CAbiLeafKind::F64 => f64_cnt += 1,
                        }
                    }
                }
                if !any_int && (f32_cnt > 0 || f64_cnt > 0) {
                    if f64_cnt > 0 {
                        "double".to_string()
                    } else if f32_cnt >= 2 {
                        "<2 x float>".to_string()
                    } else {
                        "float".to_string()
                    }
                } else {
                    let span = (max_end.saturating_sub(start)).max(1);
                    if span <= 1 {
                        "i8".to_string()
                    } else if span <= 2 {
                        "i16".to_string()
                    } else if span <= 4 {
                        "i32".to_string()
                    } else {
                        "i64".to_string()
                    }
                }
            };
            let eb0 = classify_eb(0);
            if sz <= 8 {
                CAbiStructMode::Direct { llvm_ty: eb0, slot_bytes: 8 }
            } else {
                let eb1 = classify_eb(1);
                CAbiStructMode::Pair { eb0, eb1 }
            }
        }
        CAbiArch::X86_64Win64 => match sz {
            1 => CAbiStructMode::Direct { llvm_ty: "i8".into(), slot_bytes: 1 },
            2 => CAbiStructMode::Direct { llvm_ty: "i16".into(), slot_bytes: 2 },
            4 => CAbiStructMode::Direct { llvm_ty: "i32".into(), slot_bytes: 4 },
            8 => CAbiStructMode::Direct { llvm_ty: "i64".into(), slot_bytes: 8 },
            _ => CAbiStructMode::Indirect { size: sz, align, use_byval: false },
        },
    }
}

fn llvm_c_abi_type(ty: &TypeExpr, aliases: &BTreeMap<String, TypeExpr>) -> &'static str {
    match resolve_alias_ty(ty, aliases) {
        TypeExpr::Named { name, .. } => match ScalarKind::from_name(&name) {
            Some(ScalarKind::I8 | ScalarKind::U8) => "i8",
            Some(ScalarKind::I16 | ScalarKind::U16 | ScalarKind::F16 | ScalarKind::BF16) => "i16",
            Some(ScalarKind::I32 | ScalarKind::U32) => "i32",
            Some(ScalarKind::I64 | ScalarKind::U64) => "i64",
            Some(ScalarKind::F32) => "float",
            Some(ScalarKind::F64) => "double",
            None => match name.as_str() {
                "Bool" => "i1",
                "CVoid" => "void",
                "Ptr" | "MutPtr" | "CStr" => "ptr",
                _ => "i64",
            },
        },
        _ => "i64",
    }
}

fn llvm_c_decl_sig(
    params: &[ParamDecl],
    ret_ty: Option<&TypeExpr>,
    is_variadic: bool,
    arch: CAbiArch,
    aliases: &BTreeMap<String, TypeExpr>,
    records: &BTreeMap<String, LlvmRecordLayout>,
) -> (String, Vec<String>) {
    let mut ptypes: Vec<String> = Vec::new();
    let ret_llvm = if let Some(rt) = ret_ty {
        if let Some(lay) = c_struct_layout_of_ty(rt, aliases, records) {
            match classify_c_struct_abi(arch, &lay, aliases, records) {
                CAbiStructMode::Direct { llvm_ty, .. } => llvm_ty,
                CAbiStructMode::Pair { eb0, eb1 } => format!("{{ {}, {} }}", eb0, eb1),
                CAbiStructMode::Indirect { size, align, .. } => {
                    ptypes.push(format!("ptr sret([{} x i8]) align {}", size, align));
                    "void".to_string()
                }
            }
        } else {
            llvm_c_abi_type(rt, aliases).to_string()
        }
    } else {
        "void".to_string()
    };
    for p in params {
        if let Some(lay) = c_struct_layout_of_ty(&p.ty, aliases, records) {
            match classify_c_struct_abi(arch, &lay, aliases, records) {
                CAbiStructMode::Direct { llvm_ty, .. } => ptypes.push(llvm_ty),
                CAbiStructMode::Pair { eb0, eb1 } => {
                    ptypes.push(eb0);
                    ptypes.push(eb1);
                }
                CAbiStructMode::Indirect { size, align, use_byval } => {
                    if use_byval {
                        ptypes.push(format!("ptr byval([{} x i8]) align {}", size, align));
                    } else {
                        ptypes.push("ptr".to_string());
                    }
                }
            }
        } else {
            ptypes.push(llvm_c_abi_type(&p.ty, aliases).to_string());
        }
    }
    if is_variadic {
        ptypes.push("...".to_string());
    }
    (ret_llvm, ptypes)
}

fn emit_c_abi_wrapper(
    f: &FnDecl,
    cname: &str,
    linkage: &str,
    arch: CAbiArch,
    aliases: &BTreeMap<String, TypeExpr>,
    records: &BTreeMap<String, LlvmRecordLayout>,
    has_drops: bool,
) -> String {
    let mut sig_params = Vec::new();
    let mut conv_lines = String::new();
    let mut call_args = Vec::new();
    let mut temp_objs: Vec<String> = Vec::new();

    if has_drops {
        conv_lines.push_str("  call void @__taut_init_drops()\n");
    }

    let ret_struct = f
        .ret_ty
        .as_ref()
        .and_then(|rt| c_struct_layout_of_ty(rt, aliases, records))
        .map(|lay| {
            let mode = classify_c_struct_abi(arch, &lay, aliases, records);
            (lay, mode)
        });

    let (ret_llvm, has_sret) = match &ret_struct {
        Some((_, CAbiStructMode::Direct { llvm_ty, .. })) => (llvm_ty.clone(), false),
        Some((_, CAbiStructMode::Pair { eb0, eb1 })) => (format!("{{ {}, {} }}", eb0, eb1), false),
        Some((_, CAbiStructMode::Indirect { size, align, .. })) => {
            sig_params.push(format!("ptr sret([{} x i8]) align {} %c_sret", size, align));
            ("void".to_string(), true)
        }
        None => (
            match &f.ret_ty {
                Some(rt) => llvm_c_abi_type(rt, aliases).to_string(),
                None => "void".to_string(),
            },
            false,
        ),
    };

    for (i, p) in f.params.iter().enumerate() {
        if let Some(lay) = c_struct_layout_of_ty(&p.ty, aliases, records) {
            let mode = classify_c_struct_abi(arch, &lay, aliases, records);
            let obj = format!("%tn_obj_{}", i);
            let dp_i = format!("%tn_dpi_{}", i);
            let dp = format!("%tn_dp_{}", i);
            conv_lines.push_str(&format!(
                "  {} = call i64 @taut_cstruct_alloc(i64 {})\n  {} = call i64 @taut_cstruct_data_ptr(i64 {})\n  {} = inttoptr i64 {} to ptr\n",
                obj, lay.size, dp_i, obj, dp, dp_i
            ));
            match mode {
                CAbiStructMode::Direct { llvm_ty, slot_bytes } => {
                    let arg = format!("%c_arg_{}", i);
                    sig_params.push(format!("{} {}", llvm_ty, arg));
                    let tmp = format!("%c_tmp_{}", i);
                    let alloc_sz = slot_bytes.max(lay.size).max(8);
                    conv_lines.push_str(&format!(
                        "  {} = alloca [{} x i8], align {}\n  store {} {}, ptr {}\n  call void @llvm.memcpy.p0.p0.i64(ptr {}, ptr {}, i64 {}, i1 false)\n",
                        tmp, alloc_sz, lay.align.max(8), llvm_ty, arg, tmp, dp, tmp, lay.size
                    ));
                }
                CAbiStructMode::Pair { eb0, eb1 } => {
                    let a0 = format!("%c_arg_{}_0", i);
                    let a1 = format!("%c_arg_{}_1", i);
                    sig_params.push(format!("{} {}", eb0, a0));
                    sig_params.push(format!("{} {}", eb1, a1));
                    let tmp = format!("%c_tmp_{}", i);
                    let p1 = format!("%c_tmp1_{}", i);
                    conv_lines.push_str(&format!(
                        "  {} = alloca [16 x i8], align 8\n  store {} {}, ptr {}\n  {} = getelementptr i8, ptr {}, i64 8\n  store {} {}, ptr {}\n  call void @llvm.memcpy.p0.p0.i64(ptr {}, ptr {}, i64 {}, i1 false)\n",
                        tmp, eb0, a0, tmp, p1, tmp, eb1, a1, p1, dp, tmp, lay.size
                    ));
                }
                CAbiStructMode::Indirect { size, align, use_byval } => {
                    let arg = format!("%c_arg_{}", i);
                    if use_byval {
                        sig_params.push(format!("ptr byval([{} x i8]) align {} {}", size, align, arg));
                    } else {
                        sig_params.push(format!("ptr {}", arg));
                    }
                    conv_lines.push_str(&format!(
                        "  call void @llvm.memcpy.p0.p0.i64(ptr {}, ptr {}, i64 {}, i1 false)\n",
                        dp, arg, lay.size
                    ));
                }
            }
            call_args.push(format!("i64 {}", obj));
            temp_objs.push(obj);
            continue;
        }
        let cty = llvm_c_abi_type(&p.ty, aliases);
        let arg = format!("%c_arg_{}", i);
        sig_params.push(format!("{} {}", cty, arg));
        let sk = scalar_kind_of_ty(&p.ty, aliases);
        let tn_val = format!("%tn_arg_{}", i);
        match cty {
            "i8" | "i16" | "i32" => {
                let ext = if sk.is_some_and(|k| k.is_unsigned()) { "zext" } else { "sext" };
                conv_lines.push_str(&format!("  {} = {} {} {} to i64\n", tn_val, ext, cty, arg));
            }
            "i1" => {
                conv_lines.push_str(&format!("  {} = zext i1 {} to i64\n", tn_val, arg));
            }
            "float" => {
                let b32 = format!("%fb32_{}", i);
                conv_lines.push_str(&format!(
                    "  {} = bitcast float {} to i32\n  {} = zext i32 {} to i64\n",
                    b32, arg, tn_val, b32
                ));
            }
            "double" => {
                conv_lines.push_str(&format!("  {} = bitcast double {} to i64\n", tn_val, arg));
            }
            "ptr" => {
                conv_lines.push_str(&format!("  {} = ptrtoint ptr {} to i64\n", tn_val, arg));
            }
            _ => {
                call_args.push(format!("i64 {}", arg));
                continue;
            }
        }
        call_args.push(format!("i64 {}", tn_val));
    }

    let mut body = conv_lines;
    body.push_str(&format!(
        "  %raw_ret = call i64 @taut_fn_{}({})\n",
        sanitize(&f.name),
        call_args.join(", ")
    ));
    for t in &temp_objs {
        body.push_str(&format!("  call void @__tn_rc_dec(i64 {})\n", t));
    }

    if let Some((lay, mode)) = ret_struct {
        body.push_str(
            "  %ret_dpi = call i64 @taut_cstruct_data_ptr(i64 %raw_ret)\n  %ret_dp = inttoptr i64 %ret_dpi to ptr\n",
        );
        match mode {
            CAbiStructMode::Direct { llvm_ty, slot_bytes } => {
                let alloc_sz = slot_bytes.max(lay.size).max(8);
                body.push_str(&format!(
                    "  %ret_tmp = alloca [{} x i8], align {}\n  store [{} x i8] zeroinitializer, ptr %ret_tmp\n  call void @llvm.memcpy.p0.p0.i64(ptr %ret_tmp, ptr %ret_dp, i64 {}, i1 false)\n  %out = load {}, ptr %ret_tmp\n  call void @__tn_rc_dec(i64 %raw_ret)\n  ret {} %out\n",
                    alloc_sz, lay.align.max(8), alloc_sz, lay.size, llvm_ty, llvm_ty
                ));
            }
            CAbiStructMode::Pair { eb0, eb1 } => {
                body.push_str(&format!(
                    "  %ret_tmp = alloca [16 x i8], align 8\n  store [16 x i8] zeroinitializer, ptr %ret_tmp\n  call void @llvm.memcpy.p0.p0.i64(ptr %ret_tmp, ptr %ret_dp, i64 {}, i1 false)\n  %r0 = load {}, ptr %ret_tmp\n  %ret_p1 = getelementptr i8, ptr %ret_tmp, i64 8\n  %r1 = load {}, ptr %ret_p1\n  %agg0 = insertvalue {{ {}, {} }} undef, {} %r0, 0\n  %agg1 = insertvalue {{ {}, {} }} %agg0, {} %r1, 1\n  call void @__tn_rc_dec(i64 %raw_ret)\n  ret {{ {}, {} }} %agg1\n",
                    lay.size, eb0, eb1, eb0, eb1, eb0, eb0, eb1, eb1, eb0, eb1
                ));
            }
            CAbiStructMode::Indirect { .. } => {
                let _ = has_sret;
                body.push_str(&format!(
                    "  call void @llvm.memcpy.p0.p0.i64(ptr %c_sret, ptr %ret_dp, i64 {}, i1 false)\n  call void @__tn_rc_dec(i64 %raw_ret)\n  ret void\n",
                    lay.size
                ));
            }
        }
    } else {
        match ret_llvm.as_str() {
            "void" => body.push_str("  ret void\n"),
            "i8" | "i16" | "i32" => {
                body.push_str(&format!(
                    "  %out = trunc i64 %raw_ret to {}\n  ret {} %out\n",
                    ret_llvm, ret_llvm
                ));
            }
            "i1" => {
                body.push_str("  %out = icmp ne i64 %raw_ret, 0\n  ret i1 %out\n");
            }
            "float" => {
                body.push_str(
                    "  %r32 = trunc i64 %raw_ret to i32\n  %out = bitcast i32 %r32 to float\n  ret float %out\n",
                );
            }
            "double" => {
                body.push_str("  %out = bitcast i64 %raw_ret to double\n  ret double %out\n");
            }
            "ptr" => {
                body.push_str("  %out = inttoptr i64 %raw_ret to ptr\n  ret ptr %out\n");
            }
            _ => {
                body.push_str("  ret i64 %raw_ret\n");
            }
        }
    }
    format!(
        "define {}{} @{}({}) {{\nentry:\n{}}}\n",
        linkage,
        ret_llvm,
        cname,
        sig_params.join(", "),
        body
    )
}

pub fn emit_llvm_ir(program: &Program) -> Result<String, String> {
    emit_llvm_ir_with_build_options(program, &BuildOptions::default())
}

pub fn emit_llvm_ir_with_options(program: &Program, debug_info: bool) -> Result<String, String> {
    let mut opts = BuildOptions::default();
    opts.debug_info = debug_info;
    emit_llvm_ir_with_build_options(program, &opts)
}

pub fn emit_llvm_ir_with_build_options(
    program: &Program,
    opts: &BuildOptions,
) -> Result<String, String> {
    let mut units = emit_llvm_ir_units_with_build_options(program, opts, false)?;
    Ok(units.pop().map(|(_, ir)| ir).unwrap_or_default())
}

pub fn emit_llvm_ir_units_with_build_options(
    program: &Program,
    opts: &BuildOptions,
    split_by_package: bool,
) -> Result<Vec<(u32, String)>, String> {
    let debug_info = opts.debug_info;
    let proved_safe_indices = &opts.proved_safe_indices;
    let proved_no_overflow = &opts.proved_no_overflow;
    let non_escaping_vars = &opts.non_escaping_vars;
    let stack_promotable_vars = &opts.stack_promotable_vars;
    let last_use_move_spans = &opts.last_use_move_spans;
    let checked_overflow = opts.checked_overflow;
    let target_triple = opts.target_triple.as_deref();
    let prepared = prepare_program_for_codegen(program)?;
    let program = &prepared.program;
    let layout_engine = LayoutEngine::from_program(program);
    let vtable_ifaces: BTreeMap<String, String> = prepared
        .vtables
        .iter()
        .map(|v| (v.sym_name.clone(), v.interface.clone()))
        .collect();
    let dyn_interfaces = &prepared.dyn_interfaces;
    let mut alias_preds: BTreeMap<String, Expr> = BTreeMap::new();
    let mut alias_bases: BTreeMap<String, TypeExpr> = BTreeMap::new();
    for item in &program.items {
        if let Item::TypeAlias(ta) = item {
            alias_bases.insert(ta.name.clone(), ta.base.clone());
            if let Some(p) = &ta.predicate {
                alias_preds.insert(ta.name.clone(), p.clone());
            }
        }
    }

    let record_names: BTreeSet<String> = program
        .items
        .iter()
        .filter_map(|i| match i {
            Item::Record(r) if r.type_params.is_empty() => Some(r.name.clone()),
            Item::Union(u) => Some(u.name.clone()),
            _ => None,
        })
        .collect();
    let enum_names: BTreeSet<String> = program
        .items
        .iter()
        .filter_map(|i| match i {
            Item::Enum(e) => Some(e.name.clone()),
            _ => None,
        })
        .collect();

    let mut records: BTreeMap<String, LlvmRecordLayout> = BTreeMap::new();
    let mut field_to_idx: BTreeMap<String, usize> = BTreeMap::new();
    let mut enum_tags: BTreeMap<String, i64> = BTreeMap::new();
    let mut enum_variants: BTreeMap<String, LlvmEnumVariantLayout> = BTreeMap::new();
    let mut extern_fns: BTreeMap<String, ExternFnDecl> = BTreeMap::new();
    enum_tags.insert("Err".into(), TAG_ERR);
    enum_tags.insert("Ok".into(), TAG_OK);
    enum_tags.insert("None".into(), TAG_NONE);
    enum_tags.insert("Some".into(), TAG_SOME);

    let drop_types: BTreeSet<String> = prepared
        .drop_impls
        .iter()
        .map(|d| d.target_type.clone())
        .collect();
    let mut next_rec_tag = TAG_RECORD_BASE;
    let mut next_enum_tag = TAG_ENUM_BASE;
    for item in &program.items {
        match item {
            Item::Record(r) if r.type_params.is_empty() => {
                let c_layout = if is_c_layout_attrs(&r.attrs) {
                    layout_engine.struct_layout(&r.name)
                } else {
                    None
                };
                let mut fields = Vec::new();
                let mut rc_mask = 0u64;
                for (idx, f) in r.fields.iter().enumerate() {
                    let tname = f.ty.display_name();
                    let mut preds = Vec::new();
                    if let Some(ap) = alias_preds.get(&tname) {
                        preds.push(ap.clone());
                    }
                    if let Some(fp) = &f.predicate {
                        preds.push(fp.clone());
                    }
                    let is_rc = c_layout.is_none()
                        && is_rc_type_expr(&f.ty, &alias_bases, &record_names, &enum_names);
                    if is_rc {
                        if idx >= 64 {
                            return Err(format!(
                                "E0705: record `{}` RC field `{}` at slot {} exceeds 64-slot inline RC mask limit",
                                r.name, f.name, idx
                            ));
                        }
                        rc_mask |= 1u64 << idx;
                    }
                    fields.push(LlvmFieldLayout {
                        name: f.name.clone(),
                        ty: f.ty.clone(),
                        preds,
                        is_rc,
                    });
                    field_to_idx.entry(f.name.clone()).or_insert(idx);
                }
                records.insert(
                    r.name.clone(),
                    LlvmRecordLayout {
                        tag: next_rec_tag,
                        fields,
                        rc_mask: rc_mask as i64,
                        where_clauses: r.where_clauses.clone(),
                        c_layout,
                        has_drop: drop_types.contains(&r.name),
                    },
                );
                next_rec_tag += 1;
            }
            Item::Union(u) => {
                let c_layout = layout_engine.union_layout(&u.name);
                let mut fields = Vec::new();
                for (idx, f) in u.fields.iter().enumerate() {
                    fields.push(LlvmFieldLayout {
                        name: f.name.clone(),
                        ty: f.ty.clone(),
                        preds: Vec::new(),
                        is_rc: false,
                    });
                    field_to_idx.entry(f.name.clone()).or_insert(idx);
                }
                records.insert(
                    u.name.clone(),
                    LlvmRecordLayout {
                        tag: TAG_CSTRUCT,
                        fields,
                        rc_mask: 0,
                        where_clauses: Vec::new(),
                        c_layout,
                        has_drop: false,
                    },
                );
            }
            Item::ExternFn(ef) => {
                extern_fns.insert(ef.name.clone(), ef.clone());
            }
            Item::Enum(e) => {
                for v in &e.variants {
                    let payload_tys: Vec<TypeExpr> =
                        v.fields.iter().map(|f| f.ty.clone()).collect();
                    let vl = LlvmEnumVariantLayout {
                        enum_name: e.name.clone(),
                        payload_tys,
                    };
                    enum_tags.insert(v.name.clone(), next_enum_tag);
                    enum_tags.insert(format!("{}.{}", e.name, v.name), next_enum_tag);
                    enum_variants.insert(v.name.clone(), vl.clone());
                    enum_variants.insert(format!("{}.{}", e.name, v.name), vl);
                    next_enum_tag += 1;
                }
            }
            _ => {}
        }
    }

    let sync_fns: Vec<&FnDecl> = program
        .items
        .iter()
        .filter_map(|i| match i {
            Item::Fn(f) if !f.is_async && f.type_params.is_empty() => Some(f),
            _ => None,
        })
        .collect();
    let async_fns: Vec<&FnDecl> = program
        .items
        .iter()
        .filter_map(|i| match i {
            Item::Fn(f) if f.is_async && f.type_params.is_empty() => Some(f),
            _ => None,
        })
        .collect();

    let mut fn_metas: BTreeMap<String, LlvmFnMeta> = BTreeMap::new();
    let mut syscall_map: BTreeMap<String, &'static str> = BTreeMap::new();
    for spec in CORE_SYSCALLS {
        syscall_map.insert(spec.taut_name.to_string(), spec.c_symbol);
        fn_metas.insert(
            spec.taut_name.to_string(),
            LlvmFnMeta {
                params_inout: vec![false; spec.arity],
                param_tys: vec![named_ty("Any"); spec.arity],
                ret_ty: Some(parse_syscall_ret_ty(spec.ret_ty)),
                returns_rc: spec.returns_rc,
            },
        );
    }
    let c_abi_arch = CAbiArch::from_triple(target_triple);
    for (ename, ef) in &extern_fns {
        let ret_is_cstruct = ef
            .ret_ty
            .as_ref()
            .is_some_and(|rt| c_struct_layout_of_ty(rt, &alias_bases, &records).is_some());
        fn_metas.insert(
            ename.clone(),
            LlvmFnMeta {
                params_inout: vec![false; ef.params.len()],
                param_tys: ef.params.iter().map(|p| p.ty.clone()).collect(),
                ret_ty: ef.ret_ty.clone(),
                returns_rc: ret_is_cstruct,
            },
        );
    }
    for f in &sync_fns {
        fn_metas.insert(
            f.name.clone(),
            LlvmFnMeta {
                params_inout: f.params.iter().map(|p| p.is_inout).collect(),
                param_tys: f.params.iter().map(|p| p.ty.clone()).collect(),
                ret_ty: f.ret_ty.clone(),
                returns_rc: f.ret_ty.as_ref().is_some_and(|t| {
                    is_rc_type_expr(t, &alias_bases, &record_names, &enum_names)
                }),
            },
        );
    }
    for f in &async_fns {
        fn_metas.insert(
            f.name.clone(),
            LlvmFnMeta {
                params_inout: vec![false; f.params.len()],
                param_tys: f.params.iter().map(|p| p.ty.clone()).collect(),
                ret_ty: f.ret_ty.clone(),
                returns_rc: true,
            },
        );
    }
    for (rname, layout) in &records {
        if !layout.fields.is_empty() && layout.c_layout.is_none() {
            fn_metas.insert(
                format!("{}__parse", rname),
                LlvmFnMeta {
                    params_inout: vec![false; layout.fields.len()],
                    param_tys: layout.fields.iter().map(|f| f.ty.clone()).collect(),
                    ret_ty: Some(generic_ty("Result", vec![named_ty(rname), named_ty("Int")])),
                    returns_rc: true,
                },
            );
        }
    }

    let mut string_globals: Vec<(String, String)> = Vec::new();
    let mut string_intern: BTreeMap<String, String> = BTreeMap::new();
    let mut unit_enum_tags: BTreeSet<i64> = BTreeSet::new();
    let mut fn_defs = String::new();

    // DWARF debug info metadata builder (allocated IDs >= 100 so TBAA !0..!10 stay untouched!)
    let mut next_md_id: u32 = 110;
    let mut dbg_files: Vec<(u32, String, String)> = Vec::new();
    if debug_info {
        let files = if program.source_files.is_empty() {
            vec!["main.taut".to_string()]
        } else {
            program.source_files.clone()
        };
        for fpath in files {
            let p = Path::new(&fpath);
            let fname = p
                .file_name()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| fpath.clone());
            let dir = p
                .parent()
                .map(|d| d.to_string_lossy().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| ".".to_string());
            let fid = next_md_id;
            next_md_id += 1;
            dbg_files.push((fid, fname, dir));
        }
    }
    let dbg_unit_md_start = next_md_id;

    let mut drop_registrations: Vec<(i64, String, bool)> = Vec::new();
    let mut drop_tags: BTreeSet<i64> = BTreeSet::new();
    for ds in &prepared.drop_impls {
        if !fn_metas.contains_key(&ds.fn_name) {
            continue;
        }
        if let Some(rl) = records.get(&ds.target_type) {
            if rl.c_layout.is_none() {
                drop_tags.insert(rl.tag);
                drop_registrations.push((rl.tag, ds.fn_name.clone(), ds.is_inout_self));
            }
        }
        for (vname, vl) in &enum_variants {
            if !vname.contains('.') && vl.enum_name == ds.target_type {
                if let Some(&vtag) = enum_tags.get(vname) {
                    drop_tags.insert(vtag);
                    drop_registrations.push((vtag, ds.fn_name.clone(), ds.is_inout_self));
                }
            }
        }
    }

    // Module-level value-layout analysis:
    // 1. `non_escaping_pod_params`: `(fn_name, param_idx)` where a POD record param is ONLY read via `.field`.
    // 2. `sret_pod_fns`: functions returning a small POD record (1..=8 scalar fields) eligible for zero-alloc `__sret`.
    // 3. `opt_unboxed_fns`: functions returning `Option[Scalar]` eligible for zero-alloc `{ i1, i64 }` `__opt_unboxed`.
    // 4. `opt_unboxed_methods`: resolved `Option[Scalar]` functions whose AST body is proven equivalent to
    //    `is_some`, `is_none`, or `unwrap_or` (never matched by symbol name alone).
    let mut non_escaping_pod_params: BTreeSet<(String, usize)> = BTreeSet::new();
    let mut sret_pod_fns: BTreeMap<String, LlvmRecordLayout> = BTreeMap::new();
    let mut opt_unboxed_fns: BTreeSet<String> = BTreeSet::new();
    let mut opt_unboxed_methods: BTreeMap<String, OptUnboxedMethodKind> = BTreeMap::new();
    for f in &sync_fns {
        for (pidx, p) in f.params.iter().enumerate() {
            if !p.is_inout
                && pod_record_layout_of_ty(&p.ty, &alias_bases, &records).is_some()
                && param_only_used_for_field_reads(&p.name, &f.body)
            {
                non_escaping_pod_params.insert((f.name.clone(), pidx));
            }
        }
        if f.name != "main"
            && f.type_params.is_empty()
            && extract_export_name(&f.attrs, &f.name).is_none()
            && !f.attrs.iter().any(|a| a.name == "mem.arena")
        {
            if let Some(rt) = &f.ret_ty {
                if let Some(lay) = pod_record_layout_of_ty(rt, &alias_bases, &records) {
                    sret_pod_fns.insert(f.name.clone(), lay);
                } else if option_scalar_elem_ty(rt, &alias_bases, &record_names, &enum_names).is_some()
                {
                    opt_unboxed_fns.insert(f.name.clone());
                }
            }
        }
        if let Some(kind) =
            classify_opt_unboxed_method(f, &alias_bases, &record_names, &enum_names)
        {
            opt_unboxed_methods.insert(f.name.clone(), kind);
        }
    }

    struct IrUnitAcc {
        fn_defs: String,
        string_globals: Vec<(String, String)>,
        string_intern: BTreeMap<String, String>,
        unit_enum_tags: BTreeSet<i64>,
        dbg_subprograms: Vec<(u32, String, String, u32, u32)>,
        dbg_locs: Vec<(u32, u32, u32, u32)>,
        next_md_id: u32,
    }

    let pkg_of_fn = |f: &FnDecl| -> u32 {
        program
            .file_packages
            .get(f.span.file_id as usize)
            .copied()
            .unwrap_or(0)
    };
    let mut distinct_pkgs: BTreeSet<u32> = BTreeSet::new();
    if split_by_package {
        for f in &sync_fns {
            distinct_pkgs.insert(pkg_of_fn(f));
        }
        for f in &async_fns {
            distinct_pkgs.insert(pkg_of_fn(f));
        }
    }
    let multi_unit = split_by_package && distinct_pkgs.len() >= 2;
    let root_pkg_id = if multi_unit {
        sync_fns
            .iter()
            .find(|f| f.name == "main")
            .map(|f| pkg_of_fn(f))
            .or_else(|| distinct_pkgs.iter().next_back().copied())
            .unwrap_or(0)
    } else {
        0
    };
    let mut units: BTreeMap<u32, IrUnitAcc> = BTreeMap::new();
    fn get_unit<'a>(
        units: &'a mut BTreeMap<u32, IrUnitAcc>,
        pkg_id: u32,
        md_start: u32,
    ) -> &'a mut IrUnitAcc {
        units.entry(pkg_id).or_insert_with(|| IrUnitAcc {
            fn_defs: String::new(),
            string_globals: Vec::new(),
            string_intern: BTreeMap::new(),
            unit_enum_tags: BTreeSet::new(),
            dbg_subprograms: Vec::new(),
            dbg_locs: Vec::new(),
            next_md_id: md_start,
        })
    }
    let _ = get_unit(&mut units, root_pkg_id, dbg_unit_md_start);
    // Keep unused single-unit scratch vars eliminated cleanly
    let _ = (&mut fn_defs, &mut string_globals, &mut string_intern, &mut unit_enum_tags);

    let is_bare_target = opts.output_kind == OutputKind::Object
        || opts
            .resolved_target
            .as_ref()
            .is_some_and(|t| t.freestanding || t.is_wasm());
    let enable_trace_flag = !is_bare_target
        && !opts.optimize_size
        && !matches!(opts.opt_level.as_str(), "O3" | "-O3" | "Os" | "-Os" | "Oz" | "-Oz")
        || (!is_bare_target && debug_info);

    for f in &sync_fns {
        let uid = if multi_unit { pkg_of_fn(f) } else { 0 };
        let spfx = if multi_unit {
            format!(".u{}.str.", uid)
        } else {
            ".str.".to_string()
        };
        let acc = get_unit(&mut units, uid, dbg_unit_md_start);
        let sp_id = if debug_info {
            let id = acc.next_md_id;
            acc.next_md_id += 1;
            let file_md = dbg_files
                .get(f.span.file_id as usize)
                .or_else(|| dbg_files.first())
                .map(|(id, _, _)| *id)
                .unwrap_or(110);
            let line = f.span.line.max(1) as u32;
            acc.dbg_subprograms.push((
                id,
                f.name.clone(),
                format!("taut_fn_{}", sanitize(&f.name)),
                file_md,
                line,
            ));
            Some(id)
        } else {
            None
        };
        let mut cg = LlvmFnGen::new(
            &alias_bases,
            &records,
            &record_names,
            &enum_names,
            &field_to_idx,
            &enum_tags,
            &enum_variants,
            &fn_metas,
            &syscall_map,
            &layout_engine,
            &extern_fns,
            dyn_interfaces,
            &vtable_ifaces,
            proved_safe_indices,
            proved_no_overflow,
            non_escaping_vars,
            stack_promotable_vars,
            last_use_move_spans,
            &non_escaping_pod_params,
            &sret_pod_fns,
            &opt_unboxed_fns,
            &opt_unboxed_methods,
            checked_overflow,
            &mut acc.string_globals,
            &mut acc.string_intern,
            &mut acc.unit_enum_tags,
            sp_id,
            &mut acc.dbg_locs,
            &mut acc.next_md_id,
        );
        cg.source_files = &program.source_files;
        cg.drop_tags = &drop_tags;
        cg.has_drops = !drop_registrations.is_empty();
        cg.c_abi_arch = c_abi_arch;
        cg.cross_unit_linkage = multi_unit;
        cg.string_prefix = spfx.clone();
        cg.enable_trace = enable_trace_flag;
        let is_user_pub_method = f.is_pub
            && f.name.starts_with("__m__")
            && (f.span.file_id == 0
                || program.file_packages.get(f.span.file_id as usize).copied() == Some(1)
                || program
                    .source_files
                    .get(f.span.file_id as usize)
                    .is_some_and(|p| !p.contains("/std/") && !p.starts_with("std/")));
        acc.fn_defs.push_str(&cg.emit_sync_fn(f, is_user_pub_method)?);
        acc.fn_defs.push('\n');
        if let Some(sret_lay) = sret_pod_fns.get(&f.name).cloned() {
            let mut cg_sret = LlvmFnGen::new(
                &alias_bases,
                &records,
                &record_names,
                &enum_names,
                &field_to_idx,
                &enum_tags,
                &enum_variants,
                &fn_metas,
                &syscall_map,
                &layout_engine,
                &extern_fns,
                dyn_interfaces,
                &vtable_ifaces,
                proved_safe_indices,
                proved_no_overflow,
                non_escaping_vars,
                stack_promotable_vars,
                last_use_move_spans,
                &non_escaping_pod_params,
                &sret_pod_fns,
                &opt_unboxed_fns,
                &opt_unboxed_methods,
                checked_overflow,
                &mut acc.string_globals,
                &mut acc.string_intern,
                &mut acc.unit_enum_tags,
                None,
                &mut acc.dbg_locs,
                &mut acc.next_md_id,
            );
            cg_sret.drop_tags = &drop_tags;
            cg_sret.c_abi_arch = c_abi_arch;
            cg_sret.cross_unit_linkage = multi_unit;
            cg_sret.string_prefix = spfx.clone();
            acc.fn_defs.push_str(&cg_sret.emit_sret_pod_fn(f, &sret_lay)?);
            acc.fn_defs.push('\n');
        }
        if opt_unboxed_fns.contains(&f.name) {
            let mut cg_opt = LlvmFnGen::new(
                &alias_bases,
                &records,
                &record_names,
                &enum_names,
                &field_to_idx,
                &enum_tags,
                &enum_variants,
                &fn_metas,
                &syscall_map,
                &layout_engine,
                &extern_fns,
                dyn_interfaces,
                &vtable_ifaces,
                proved_safe_indices,
                proved_no_overflow,
                non_escaping_vars,
                stack_promotable_vars,
                last_use_move_spans,
                &non_escaping_pod_params,
                &sret_pod_fns,
                &opt_unboxed_fns,
                &opt_unboxed_methods,
                checked_overflow,
                &mut acc.string_globals,
                &mut acc.string_intern,
                &mut acc.unit_enum_tags,
                None,
                &mut acc.dbg_locs,
                &mut acc.next_md_id,
            );
            cg_opt.drop_tags = &drop_tags;
            cg_opt.c_abi_arch = c_abi_arch;
            cg_opt.cross_unit_linkage = multi_unit;
            cg_opt.string_prefix = spfx.clone();
            acc.fn_defs.push_str(&cg_opt.emit_opt_unboxed_fn(f)?);
            acc.fn_defs.push('\n');
        }
        if let Some(cname) = extract_export_name(&f.attrs, &f.name) {
            acc.fn_defs.push_str(&emit_c_abi_wrapper(
                f,
                &cname,
                "",
                c_abi_arch,
                &alias_bases,
                &records,
                !drop_registrations.is_empty(),
            ));
            acc.fn_defs.push('\n');
        }
        if prepared.c_callbacks.contains(&f.name) {
            let ccb_sym = format!("__taut_ccb_{}", sanitize(&f.name));
            let ccb_link = if multi_unit { "hidden " } else { "internal " };
            acc.fn_defs.push_str(&emit_c_abi_wrapper(
                f,
                &ccb_sym,
                ccb_link,
                c_abi_arch,
                &alias_bases,
                &records,
                false,
            ));
            acc.fn_defs.push('\n');
        }
    }

    for (rname, layout) in &records {
        if layout.fields.is_empty() || layout.c_layout.is_some() {
            continue;
        }
        let acc = get_unit(&mut units, root_pkg_id, dbg_unit_md_start);
        let spfx = if multi_unit {
            format!(".u{}.str.", root_pkg_id)
        } else {
            ".str.".to_string()
        };
        let mut cg = LlvmFnGen::new(
            &alias_bases,
            &records,
            &record_names,
            &enum_names,
            &field_to_idx,
            &enum_tags,
            &enum_variants,
            &fn_metas,
            &syscall_map,
            &layout_engine,
            &extern_fns,
            dyn_interfaces,
            &vtable_ifaces,
            proved_safe_indices,
            proved_no_overflow,
            non_escaping_vars,
            stack_promotable_vars,
            last_use_move_spans,
            &non_escaping_pod_params,
            &sret_pod_fns,
            &opt_unboxed_fns,
            &opt_unboxed_methods,
            checked_overflow,
            &mut acc.string_globals,
            &mut acc.string_intern,
            &mut acc.unit_enum_tags,
            None,
            &mut acc.dbg_locs,
            &mut acc.next_md_id,
        );
        cg.drop_tags = &drop_tags;
        cg.c_abi_arch = c_abi_arch;
        cg.cross_unit_linkage = multi_unit;
        cg.string_prefix = spfx;
        acc.fn_defs.push_str(&cg.emit_record_parser(rname, layout)?);
        acc.fn_defs.push('\n');
    }

    for f in &async_fns {
        let uid = if multi_unit { pkg_of_fn(f) } else { 0 };
        let spfx = if multi_unit {
            format!(".u{}.str.", uid)
        } else {
            ".str.".to_string()
        };
        let acc = get_unit(&mut units, uid, dbg_unit_md_start);
        let mut cg = LlvmFnGen::new(
            &alias_bases,
            &records,
            &record_names,
            &enum_names,
            &field_to_idx,
            &enum_tags,
            &enum_variants,
            &fn_metas,
            &syscall_map,
            &layout_engine,
            &extern_fns,
            dyn_interfaces,
            &vtable_ifaces,
            proved_safe_indices,
            proved_no_overflow,
            non_escaping_vars,
            stack_promotable_vars,
            last_use_move_spans,
            &non_escaping_pod_params,
            &sret_pod_fns,
            &opt_unboxed_fns,
            &opt_unboxed_methods,
            checked_overflow,
            &mut acc.string_globals,
            &mut acc.string_intern,
            &mut acc.unit_enum_tags,
            None,
            &mut acc.dbg_locs,
            &mut acc.next_md_id,
        );
        cg.drop_tags = &drop_tags;
        cg.has_drops = !drop_registrations.is_empty();
        cg.c_abi_arch = c_abi_arch;
        cg.cross_unit_linkage = multi_unit;
        cg.string_prefix = spfx;
        acc.fn_defs.push_str(&cg.emit_async_fn(f)?);
        acc.fn_defs.push('\n');
    }

    let uses_sync = units.values().any(|u| ir_uses_sync_runtime(&u.fn_defs));

    let mut root_extra_defs = String::new();
    for vt in &prepared.vtables {
        let entries: Vec<String> = vt
            .fn_names
            .iter()
            .map(|fn_name| format!("ptr @taut_fn_{}", sanitize(fn_name)))
            .collect();
        let vt_link = if multi_unit { "hidden" } else { "private" };
        root_extra_defs.push_str(&format!(
            "@{} = {} constant [{} x ptr] [{}]\n",
            sanitize(&vt.sym_name),
            vt_link,
            entries.len(),
            entries.join(", ")
        ));
    }
    if !prepared.vtables.is_empty() {
        root_extra_defs.push('\n');
    }
    if !drop_registrations.is_empty() {
        let drop_link = if multi_unit { "hidden" } else { "internal" };
        root_extra_defs.push_str(&format!("define {} void @__taut_init_drops() {{\nentry:\n", drop_link));
        for (i, (tag, fn_name, is_inout)) in drop_registrations.iter().enumerate() {
            let ptmp = format!("%dp{}", i);
            root_extra_defs.push_str(&format!(
                "  {} = ptrtoint ptr @taut_fn_{} to i64\n",
                ptmp,
                sanitize(fn_name)
            ));
            root_extra_defs.push_str(&format!(
                "  call void @taut_rc_register_drop(i64 {}, i64 {}, i64 {})\n",
                tag,
                ptmp,
                if *is_inout { 1 } else { 0 }
            ));
        }
        root_extra_defs.push_str("  ret void\n}\n\n");
    }

    let mut all_sym_decls: BTreeMap<String, String> = BTreeMap::new();
    let mut unit_defined_syms: BTreeMap<u32, BTreeSet<String>> = BTreeMap::new();
    if multi_unit {
        for (&uid, acc) in &units {
            let mut defs = BTreeSet::new();
            for (sym, decl) in extract_sym_decls_from_ir(&acc.fn_defs) {
                defs.insert(sym.clone());
                all_sym_decls.entry(sym).or_insert(decl);
            }
            if uid == root_pkg_id {
                for (sym, decl) in extract_sym_decls_from_ir(&root_extra_defs) {
                    defs.insert(sym.clone());
                    all_sym_decls.entry(sym).or_insert(decl);
                }
            }
            unit_defined_syms.insert(uid, defs);
        }
    }

    let optional_intrinsics: &[(&str, &str)] = &[
        ("@llvm.ctlz.i64", "declare i64 @llvm.ctlz.i64(i64, i1)\n"),
        ("@llvm.cttz.i64", "declare i64 @llvm.cttz.i64(i64, i1)\n"),
        ("@llvm.ctpop.i64", "declare i64 @llvm.ctpop.i64(i64)\n"),
        ("@llvm.bswap.i16", "declare i16 @llvm.bswap.i16(i16)\n"),
        ("@llvm.bswap.i32", "declare i32 @llvm.bswap.i32(i32)\n"),
        ("@llvm.bswap.i64", "declare i64 @llvm.bswap.i64(i64)\n"),
        ("@llvm.fshl.i64", "declare i64 @llvm.fshl.i64(i64, i64, i64)\n"),
        ("@llvm.fshr.i64", "declare i64 @llvm.fshr.i64(i64, i64, i64)\n"),
        ("@llvm.sadd.sat.i8", "declare i8 @llvm.sadd.sat.i8(i8, i8)\n"),
        ("@llvm.uadd.sat.i8", "declare i8 @llvm.uadd.sat.i8(i8, i8)\n"),
        ("@llvm.ssub.sat.i8", "declare i8 @llvm.ssub.sat.i8(i8, i8)\n"),
        ("@llvm.usub.sat.i8", "declare i8 @llvm.usub.sat.i8(i8, i8)\n"),
        ("@llvm.sadd.sat.i16", "declare i16 @llvm.sadd.sat.i16(i16, i16)\n"),
        ("@llvm.uadd.sat.i16", "declare i16 @llvm.uadd.sat.i16(i16, i16)\n"),
        ("@llvm.ssub.sat.i16", "declare i16 @llvm.ssub.sat.i16(i16, i16)\n"),
        ("@llvm.usub.sat.i16", "declare i16 @llvm.usub.sat.i16(i16, i16)\n"),
        ("@llvm.sadd.sat.i32", "declare i32 @llvm.sadd.sat.i32(i32, i32)\n"),
        ("@llvm.uadd.sat.i32", "declare i32 @llvm.uadd.sat.i32(i32, i32)\n"),
        ("@llvm.ssub.sat.i32", "declare i32 @llvm.ssub.sat.i32(i32, i32)\n"),
        ("@llvm.usub.sat.i32", "declare i32 @llvm.usub.sat.i32(i32, i32)\n"),
        ("@llvm.sadd.sat.i64", "declare i64 @llvm.sadd.sat.i64(i64, i64)\n"),
        ("@llvm.uadd.sat.i64", "declare i64 @llvm.uadd.sat.i64(i64, i64)\n"),
        ("@llvm.ssub.sat.i64", "declare i64 @llvm.ssub.sat.i64(i64, i64)\n"),
        ("@llvm.usub.sat.i64", "declare i64 @llvm.usub.sat.i64(i64, i64)\n"),
        ("@llvm.fma.v4f32", "declare <4 x float> @llvm.fma.v4f32(<4 x float>, <4 x float>, <4 x float>)\n"),
        ("@llvm.fma.v4f64", "declare <4 x double> @llvm.fma.v4f64(<4 x double>, <4 x double>, <4 x double>)\n"),
        ("@llvm.minnum.v4f32", "declare <4 x float> @llvm.minnum.v4f32(<4 x float>, <4 x float>)\n"),
        ("@llvm.maxnum.v4f32", "declare <4 x float> @llvm.maxnum.v4f32(<4 x float>, <4 x float>)\n"),
        ("@llvm.minnum.v4f64", "declare <4 x double> @llvm.minnum.v4f64(<4 x double>, <4 x double>)\n"),
        ("@llvm.maxnum.v4f64", "declare <4 x double> @llvm.maxnum.v4f64(<4 x double>, <4 x double>)\n"),
        ("@llvm.vector.reduce.fadd.v4f32", "declare float @llvm.vector.reduce.fadd.v4f32(float, <4 x float>)\n"),
        ("@llvm.vector.reduce.fadd.v4f64", "declare double @llvm.vector.reduce.fadd.v4f64(double, <4 x double>)\n"),
        ("@llvm.vector.reduce.add.v4i32", "declare i32 @llvm.vector.reduce.add.v4i32(<4 x i32>)\n"),
        ("@llvm.vector.reduce.add.v4i64", "declare i64 @llvm.vector.reduce.add.v4i64(<4 x i64>)\n"),
        ("@llvm.sadd.with.overflow.i64", "declare { i64, i1 } @llvm.sadd.with.overflow.i64(i64, i64)\n"),
        ("@llvm.ssub.with.overflow.i64", "declare { i64, i1 } @llvm.ssub.with.overflow.i64(i64, i64)\n"),
        ("@llvm.smul.with.overflow.i64", "declare { i64, i1 } @llvm.smul.with.overflow.i64(i64, i64)\n"),
        ("@llvm.vector.reduce.add.v16i8", "declare i8 @llvm.vector.reduce.add.v16i8(<16 x i8>)\n"),
    ];

    let mut out_units: Vec<(u32, String)> = Vec::with_capacity(units.len());
    for (uid, acc) in units {
        let mut ir = String::new();
        ir.push_str("; Generated by Taut LLVM 22 AOT Release Backend\n");
        if let Some(triple) = target_triple {
            ir.push_str(&format!("target triple = \"{}\"\n", triple));
        }
        ir.push('\n');
        ir.push_str("declare void @llvm.assume(i1)\n");
        ir.push_str("declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)\n");
        ir.push_str("declare i32 @memcmp(ptr, ptr, i64)\n");
        for (needle, decl) in optional_intrinsics {
            if acc.fn_defs.contains(needle) {
                ir.push_str(decl);
            }
        }
        ir.push_str("declare void @taut_rt_assert_fail(i64) cold\n");
        ir.push_str("declare void @taut_rt_overflow_trap(i64) cold\n");
        ir.push_str("declare i64 @taut_rt_panic(i64, i64, i64) cold\n");
        ir.push_str("declare void @taut_trace_push(i64, i64, i64)\n");
        ir.push_str("declare void @taut_trace_pop()\n");
        ir.push_str("declare i64 @taut_rt_print_int(i64)\n");
        ir.push_str("declare i64 @taut_rt_print_float(i64)\n");
        ir.push_str("declare i64 @taut_rt_print_bool(i64)\n");
        ir.push_str("declare i64 @taut_rt_print_text(i64)\n");
        ir.push_str("declare i64 @taut_rt_print_int_part(i64)\n");
        ir.push_str("declare i64 @taut_rt_print_float_part(i64)\n");
        ir.push_str("declare i64 @taut_rt_print_bool_part(i64)\n");
        ir.push_str("declare i64 @taut_rt_print_text_part(i64)\n");
        ir.push_str("declare i64 @taut_rc_alloc(i64, i64)\n");
        ir.push_str("declare void @taut_rc_set_rc_mask(i64, i64)\n");
        ir.push_str("declare i64 @taut_rc_inc(i64)\n");
        ir.push_str("declare void @taut_rc_dec(i64)\n");
        ir.push_str("declare void @taut_rc_free_obj(i64) cold\n");
        ir.push_str("declare i64 @taut_rc_ensure_unique(i64) cold\n");
        ir.push_str("declare i64 @taut_rc_get_field(i64, i64)\n");
        ir.push_str("declare void @taut_rc_set_field(i64, i64, i64)\n");
        ir.push_str("declare void @taut_rc_set_field_raw(i64, i64, i64)\n");
        ir.push_str("declare i64 @taut_rc_get_tag(i64)\n");
        ir.push_str("declare i64 @taut_rc_get_len(i64)\n");
        ir.push_str("declare void @taut_rc_register_drop(i64, i64, i64)\n");
        ir.push_str("declare i64 @taut_text_new(i64, i64)\n");
        ir.push_str("declare i64 @taut_text_eq(i64, i64)\n");
        ir.push_str("declare i64 @taut_list_push(i64, i64) cold\n");
        ir.push_str("declare i64 @taut_list_filled(i64, i64, i64)\n");
        ir.push_str("declare i64 @taut_flat_list_filled(i64, i64, ptr)\n");
        ir.push_str("declare i64 @taut_flat_list_push(i64, i64, ptr) cold\n");
        ir.push_str("declare i64 @taut_flat_pod_list_filled(i64, i64, ptr)\n");
        ir.push_str("declare i64 @taut_flat_pod_list_push(i64, i64, ptr) cold\n");
        ir.push_str("declare i64 @taut_arena_enter()\n");
        ir.push_str("declare void @taut_arena_exit(i64)\n");
        ir.push_str("declare i64 @taut_list_pop_shrink(i64) cold\n");
        ir.push_str("declare i64 @taut_async_frame_alloc(i64, i64)\n");
        ir.push_str("declare i64 @taut_async_yield_create(i64)\n");
        ir.push_str("declare i64 @taut_async_poll_frame(i64)\n");
        ir.push_str("declare i64 @taut_async_block_on(i64)\n");
        ir.push_str("declare i64 @taut_async_take_result(i64)\n");
        ir.push_str("declare i64 @taut_async_wait_hint(i64)\n");
        ir.push_str("declare i64 @taut_cstruct_alloc(i64)\n");
        ir.push_str("declare i64 @taut_cstruct_data_ptr(i64)\n");
        if acc.fn_defs.contains("@taut_preempt_flag") {
            ir.push_str("@taut_preempt_flag = external global i32\n");
            ir.push_str("declare void @taut_sched_preempt_point() cold\n");
        }
        if acc.fn_defs.contains("@taut_sched_spawn_owned") {
            ir.push_str("declare i64 @taut_sched_spawn_owned(i64)\n");
        }
        for spec in CORE_SYSCALLS {
            let params = vec!["i64"; spec.arity].join(", ");
            ir.push_str(&format!("declare i64 @{}({})\n", spec.c_symbol, params));
        }
        for ef in extern_fns.values() {
            let (ret_llvm, ptypes) = llvm_c_decl_sig(
                &ef.params,
                ef.ret_ty.as_ref(),
                ef.is_variadic,
                c_abi_arch,
                &alias_bases,
                &records,
            );
            ir.push_str(&format!(
                "declare {} @{}({})\n",
                ret_llvm,
                ef.name,
                ptypes.join(", ")
            ));
        }
        if multi_unit {
            let defined = unit_defined_syms.get(&uid);
            let combined_ref = if uid == root_pkg_id {
                format!("{}\n{}", acc.fn_defs, root_extra_defs)
            } else {
                acc.fn_defs.clone()
            };
            for (sym, decl_line) in &all_sym_decls {
                if !defined.is_some_and(|d| d.contains(sym)) && ir_mentions_sym(&combined_ref, sym) {
                    ir.push_str(decl_line);
                }
            }
        }
        if uses_sync {
            ir.push_str(TAUT_ATOMIC_RC_IR_HELPERS);
        } else {
            ir.push_str(TAUT_NONATOMIC_RC_IR_HELPERS);
        }
        ir.push_str(TAUT_INLINE_IR_HELPERS);
        ir.push('\n');

        for (gname, text) in &acc.string_globals {
            let blen = text.len();
            let words = ((blen + 8) / 8).max(1);
            if blen == 0 {
                ir.push_str(&format!(
                    "@{} = private unnamed_addr constant {{ i64, i64, i64, i64, i64, [1 x i8] }} {{ i64 -1, i64 5, i64 0, i64 1, i64 0, [1 x i8] zeroinitializer }}, align 8\n",
                    gname
                ));
            } else {
                let escaped = escape_llvm_bytes(text.as_bytes());
                ir.push_str(&format!(
                    "@{} = private unnamed_addr constant {{ i64, i64, i64, i64, i64, [{} x i8] }} {{ i64 -1, i64 5, i64 {}, i64 {}, i64 0, [{} x i8] c\"{}\\00\" }}, align 8\n",
                    gname,
                    blen + 1,
                    blen,
                    words,
                    blen + 1,
                    escaped
                ));
            }
        }
        if !acc.string_globals.is_empty() {
            ir.push('\n');
        }

        for &tag in &acc.unit_enum_tags {
            ir.push_str(&format!(
                "@.unit_enum.{} = private unnamed_addr constant {{ i64, i64, i64, i64, i64, i64 }} {{ i64 -1, i64 {}, i64 0, i64 1, i64 0, i64 0 }}, align 8\n",
                tag, tag
            ));
        }
        if !acc.unit_enum_tags.is_empty() {
            ir.push('\n');
        }

        if uid == root_pkg_id {
            ir.push_str(&root_extra_defs);
        }

        ir.push_str(&acc.fn_defs);
        ir.push_str(TAUT_TBAA_METADATA);

        if debug_info {
            let primary_file_id = dbg_files.first().map(|(id, _, _)| *id).unwrap_or(110);
            ir.push_str("\n!llvm.dbg.cu = !{!100}\n");
            ir.push_str("!llvm.module.flags = !{!101, !102}\n");
            ir.push_str(&format!(
                "!100 = distinct !DICompileUnit(language: DW_LANG_C99, file: !{}, producer: \"Taut LLVM 22 AOT\", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)\n",
                primary_file_id
            ));
            ir.push_str("!101 = !{i32 7, !\"Dwarf Version\", i32 4}\n");
            ir.push_str("!102 = !{i32 2, !\"Debug Info Version\", i32 3}\n");
            ir.push_str("!103 = !DISubroutineType(types: !104)\n");
            ir.push_str("!104 = !{null}\n");
            for (fid, fname, dir) in &dbg_files {
                ir.push_str(&format!(
                    "!{} = !DIFile(filename: \"{}\", directory: \"{}\")\n",
                    fid,
                    fname.replace('\\', "\\\\").replace('"', "\\\""),
                    dir.replace('\\', "\\\\").replace('"', "\\\"")
                ));
            }
            for (sp_id, name, linkage, file_id, line) in &acc.dbg_subprograms {
                ir.push_str(&format!(
                    "!{} = distinct !DISubprogram(name: \"{}\", linkageName: \"{}\", scope: !{}, file: !{}, line: {}, type: !103, scopeLine: {}, spFlags: DISPFlagDefinition, unit: !100)\n",
                    sp_id, name, linkage, file_id, file_id, line, line
                ));
            }
            for (loc_id, line, col, scope_id) in &acc.dbg_locs {
                ir.push_str(&format!(
                    "!{} = !DILocation(line: {}, column: {}, scope: !{})\n",
                    loc_id, line, col, scope_id
                ));
            }
        }
        out_units.push((uid, ir));
    }

    Ok(out_units)
}

fn escape_llvm_bytes(bytes: &[u8]) -> String {
    let mut out = String::new();
    for &b in bytes {
        if (0x20..=0x7E).contains(&b) && b != b'"' && b != b'\\' {
            out.push(b as char);
        } else {
            out.push_str(&format!("\\{:02X}", b));
        }
    }
    out
}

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
    always_unique_fields: BTreeSet<(String, String)>,
    cur_stack_promotable: BTreeSet<String>,
    cur_last_use_move_spans: BTreeSet<usize>,
    active_arena_mark: Option<String>,
    rc_scopes: Vec<Vec<(String, String)>>,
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
    terminated: bool,
}

static EMPTY_DROP_TAGS: BTreeSet<i64> = BTreeSet::new();

#[derive(Clone, Copy)]
enum DirectCallMode<'a> {
    Sret(&'a str),
    OptUnboxed,
}

impl<'a> LlvmFnGen<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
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
        debug_sp_id: Option<u32>,
        dbg_locs: &'a mut Vec<(u32, u32, u32, u32)>,
        next_md_id: &'a mut u32,
    ) -> Self {
        Self {
            alias_bases,
            records,
            record_names,
            enum_names,
            field_to_idx,
            enum_tags,
            enum_variants,
            fn_metas,
            syscall_map,
            layout_engine,
            extern_fns,
            dyn_interfaces,
            vtable_ifaces,
            proved_safe_indices,
            proved_no_overflow,
            non_escaping_vars,
            stack_promotable_vars,
            last_use_move_spans,
            non_escaping_pod_params,
            sret_pod_fns,
            opt_unboxed_fns,
            opt_unboxed_methods,
            checked_overflow,
            string_globals,
            string_intern,
            unit_enum_tags,
            debug_sp_id,
            dbg_locs,
            next_md_id,
            tmp: 0,
            lbl: 0,
            slot_id: 0,
            entry_allocas: String::new(),
            code: String::new(),
            var_ptrs: BTreeMap::new(),
            var_types: BTreeMap::new(),
            inout_vars: BTreeSet::new(),
            owned_rc_vars: BTreeSet::new(),
            borrowed_rc_vars: BTreeSet::new(),
            always_unique_vars: BTreeSet::new(),
            always_unique_fields: BTreeSet::new(),
            cur_stack_promotable: BTreeSet::new(),
            cur_last_use_move_spans: BTreeSet::new(),
            active_arena_mark: None,
            rc_scopes: Vec::new(),
            temp_rc_scopes: Vec::new(),
            loop_stack: Vec::new(),
            fn_returns_rc: false,
            fn_ret_ty: None,
            sret_out: None,
            opt_unboxed_ret: false,
            self_var: None,
            cur_fn_preemptible: false,
            source_files: &[],
            drop_tags: &EMPTY_DROP_TAGS,
            has_drops: false,
            c_abi_arch: CAbiArch::from_triple(None),
            cross_unit_linkage: false,
            string_prefix: ".str.".to_string(),
            enable_trace: false,
            trace_active: false,
            terminated: false,
        }
    }

    fn emit_cstr_ptr_i64(&mut self, s: &str) -> String {
        let g = self.intern_string_global(s);
        let p = self.fresh_tmp();
        let i = self.fresh_tmp();
        self.code.push_str(&format!(
            "  {} = getelementptr inbounds i8, ptr @{}, i64 40\n  {} = ptrtoint ptr {} to i64\n",
            p, g, i, p
        ));
        i
    }

    fn source_file_for_span(&self, span: Span) -> String {
        self.source_files
            .get(span.file_id as usize)
            .cloned()
            .unwrap_or_else(|| "<input>".to_string())
    }

    fn save_lexical(&self) -> LlvmSavedLexical {
        LlvmSavedLexical {
            var_ptrs: self.var_ptrs.clone(),
            var_types: self.var_types.clone(),
            owned_rc_vars: self.owned_rc_vars.clone(),
            borrowed_rc_vars: self.borrowed_rc_vars.clone(),
        }
    }

    fn restore_lexical(&mut self, saved: LlvmSavedLexical) {
        self.var_ptrs = saved.var_ptrs;
        self.var_types = saved.var_types;
        self.owned_rc_vars = saved.owned_rc_vars;
        self.borrowed_rc_vars = saved.borrowed_rc_vars;
    }

    fn fresh_tmp(&mut self) -> String {
        self.tmp += 1;
        format!("%t{}", self.tmp)
    }

    fn fresh_lbl(&mut self, prefix: &str) -> String {
        self.lbl += 1;
        format!("{}_{}", prefix, self.lbl)
    }

    fn fresh_var_slot(&mut self, name: &str) -> String {
        self.slot_id += 1;
        let slot = format!("%v_{}_{}", sanitize(name), self.slot_id);
        self.entry_allocas
            .push_str(&format!("  {} = alloca i64\n  store i64 0, ptr {}\n", slot, slot));
        self.var_ptrs.insert(name.to_string(), slot.clone());
        slot
    }

    fn ensure_var_slot(&mut self, name: &str) -> String {
        if let Some(p) = self.var_ptrs.get(name) {
            return p.clone();
        }
        self.fresh_var_slot(name)
    }

    fn intern_string_global(&mut self, s: &str) -> String {
        if let Some(g) = self.string_intern.get(s) {
            return g.clone();
        }
        let gname = format!("{}{}", self.string_prefix, self.string_globals.len());
        self.string_globals.push((gname.clone(), s.to_string()));
        self.string_intern.insert(s.to_string(), gname.clone());
        gname
    }

    fn emit_unit_enum_const(&mut self, tag: i64) -> String {
        if self.drop_tags.contains(&tag) {
            let o = self.fresh_tmp();
            self.code.push_str(&format!(
                "  {} = call i64 @taut_rc_alloc(i64 {}, i64 0)\n",
                o, tag
            ));
            return o;
        }
        self.unit_enum_tags.insert(tag);
        let o = self.fresh_tmp();
        self.code.push_str(&format!(
            "  {} = ptrtoint ptr @.unit_enum.{} to i64\n",
            o, tag
        ));
        o
    }

    fn flush_temps(&mut self, temps: &[String]) {
        for v in temps.iter().rev() {
            self.code
                .push_str(&format!("  call void @__tn_rc_dec(i64 {})\n", v));
        }
    }

    fn emit_cleanup_scopes_from(&mut self, from_depth: usize, skip_slot: Option<&str>) {
        let scopes: Vec<Vec<(String, String)>> = self.rc_scopes[from_depth..].to_vec();
        for scope in scopes.iter().rev() {
            for (_, slot) in scope.iter().rev() {
                if skip_slot == Some(slot.as_str()) {
                    continue;
                }
                let h = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = load i64, ptr {}\n  call void @__tn_rc_dec(i64 {})\n",
                    h, slot, h
                ));
            }
        }
    }

    fn emit_cleanup_temp_scopes_from(&mut self, from_depth: usize) {
        let scopes: Vec<Vec<String>> = self.temp_rc_scopes[from_depth..].to_vec();
        for scope in scopes.iter().rev() {
            for val in scope.iter().rev() {
                self.code
                    .push_str(&format!("  call void @__tn_rc_dec(i64 {})\n", val));
            }
        }
    }

    fn find_owned_slot_in_scopes(&self, slot: &str, from_depth: usize) -> bool {
        self.rc_scopes[from_depth..]
            .iter()
            .any(|sc| sc.iter().any(|(_, s)| s == slot))
    }

    fn type_is_rc(&self, ty: &TypeExpr) -> bool {
        is_rc_type_expr(ty, self.alias_bases, self.record_names, self.enum_names)
    }

    fn dbg_suffix(&mut self, span: Span) -> String {
        if let Some(sp_id) = self.debug_sp_id {
            let line = span.line.max(1) as u32;
            let col = span.col.max(1) as u32;
            let loc_id = *self.next_md_id;
            *self.next_md_id += 1;
            self.dbg_locs.push((loc_id, line, col, sp_id));
            format!(", !dbg !{}", loc_id)
        } else {
            String::new()
        }
    }

    fn list_elem_ty(&self, ty: &TypeExpr) -> Option<TypeExpr> {
        let resolved = resolve_alias_ty(ty, self.alias_bases);
        match resolved {
            TypeExpr::Array { elem, .. } => Some(*elem),
            TypeExpr::Named { name, args, .. } if name == "List" && !args.is_empty() => {
                Some(args[0].clone())
            }
            _ => None,
        }
    }

    fn array_layout(&self, ty: &TypeExpr) -> Option<(TypeExpr, usize, usize, bool)> {
        if let TypeExpr::Array { elem, len, .. } = resolve_alias_ty(ty, self.alias_bases) {
            let is_rc = self.type_is_rc(&elem) && !self.is_c_value_type(&elem);
            let stride = if is_rc {
                8
            } else {
                self.layout_engine.size_and_align(&elem).0.max(1)
            };
            return Some((*elem, len, stride, is_rc));
        }
        None
    }

    fn is_c_value_type(&self, ty: &TypeExpr) -> bool {
        match resolve_alias_ty(ty, self.alias_bases) {
            TypeExpr::Named { name, .. } => self
                .records
                .get(&name)
                .is_some_and(|r| r.c_layout.is_some()),
            TypeExpr::Array { elem, .. } => !self.type_is_rc(&elem) || self.is_c_value_type(&elem),
            _ => false,
        }
    }

    fn ptr_pointee_ty(&self, ty: &TypeExpr) -> Option<TypeExpr> {
        if let TypeExpr::Named { name, args, .. } = resolve_alias_ty(ty, self.alias_bases) {
            if (name == "Ptr" || name == "MutPtr") && !args.is_empty() {
                return Some(args[0].clone());
            }
            if name == "CStr" {
                return Some(named_ty("UInt8"));
            }
        }
        None
    }

    fn scalar_kind_of_expr(&self, expr: &Expr) -> Option<ScalarKind> {
        let ty = self.infer_expr_type(expr);
        if let Some(sk) = scalar_kind_of_ty(&ty, self.alias_bases) {
            return Some(sk);
        }
        match &expr.kind {
            ExprKind::Float(_) => Some(ScalarKind::F64),
            ExprKind::Cast { ty, .. } => scalar_kind_of_ty(ty, self.alias_bases),
            ExprKind::TryCast { .. } => None,
            ExprKind::Unary { op: UnOp::Neg | UnOp::BitNot, expr: inner } => {
                self.scalar_kind_of_expr(inner)
            }
            ExprKind::Binary { op, left, right }
                if matches!(
                    op,
                    BinOp::Add
                        | BinOp::Sub
                        | BinOp::Mul
                        | BinOp::Div
                        | BinOp::Mod
                        | BinOp::BitAnd
                        | BinOp::BitOr
                        | BinOp::BitXor
                        | BinOp::Shl
                        | BinOp::Shr
                ) =>
            {
                let lk = self.scalar_kind_of_expr(left);
                let rk = self.scalar_kind_of_expr(right);
                match (lk, rk) {
                    (Some(ScalarKind::I64), Some(k)) if k != ScalarKind::I64 && matches!(left.kind, ExprKind::Int(_)) => Some(k),
                    (Some(k), _) => Some(k),
                    (None, k) => k,
                }
            }
            _ => None,
        }
    }

    fn normalize_scalar(&mut self, val: &str, kind: ScalarKind) -> String {
        match kind {
            ScalarKind::I8 | ScalarKind::U8 | ScalarKind::I16 | ScalarKind::U16 | ScalarKind::I32 | ScalarKind::U32 => {
                let ity = match kind {
                    ScalarKind::I8 | ScalarKind::U8 => "i8",
                    ScalarKind::I16 | ScalarKind::U16 => "i16",
                    _ => "i32",
                };
                let ext = if kind.is_unsigned() { "zext" } else { "sext" };
                let tr = self.fresh_tmp();
                let ex = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = trunc i64 {} to {}\n  {} = {} {} {} to i64\n",
                    tr, val, ity, ex, ext, ity, tr
                ));
                ex
            }
            ScalarKind::I64 | ScalarKind::U64 | ScalarKind::F16 | ScalarKind::BF16 | ScalarKind::F32 | ScalarKind::F64 => val.to_string(),
        }
    }

    fn emit_mem_load(
        &mut self,
        base_ptr_i64: &str,
        byte_off: i64,
        ty: &TypeExpr,
        volatile: bool,
    ) -> Result<String, String> {
        let resolved = resolve_alias_ty(ty, self.alias_bases);
        let bp = self.fresh_tmp();
        self.code
            .push_str(&format!("  {} = inttoptr i64 {} to ptr\n", bp, base_ptr_i64));
        let ptr = if byte_off == 0 {
            bp
        } else {
            let gp = self.fresh_tmp();
            self.code.push_str(&format!(
                "  {} = getelementptr inbounds i8, ptr {}, i64 {}\n",
                gp, bp, byte_off
            ));
            gp
        };
        if self.is_c_value_type(&resolved) {
            let (sz, _) = self.layout_engine.size_and_align(&resolved);
            let obj = self.fresh_tmp();
            let dst_i = self.fresh_tmp();
            let dst_p = self.fresh_tmp();
            self.code.push_str(&format!(
                "  {} = call i64 @taut_cstruct_alloc(i64 {})\n  {} = call i64 @__tn_cstruct_data_ptr(i64 {})\n  {} = inttoptr i64 {} to ptr\n  call void @llvm.memcpy.p0.p0.i64(ptr {}, ptr {}, i64 {}, i1 false)\n",
                obj, sz, dst_i, obj, dst_p, dst_i, dst_p, ptr, sz
            ));
            return Ok(obj);
        }
        let vol = if volatile { "volatile " } else { "" };
        let sk = scalar_kind_of_ty(&resolved, self.alias_bases);
        let (ity, ext) = match sk {
            Some(ScalarKind::I8) => ("i8", Some("sext")),
            Some(ScalarKind::U8) => ("i8", Some("zext")),
            Some(ScalarKind::I16) => ("i16", Some("sext")),
            Some(ScalarKind::U16 | ScalarKind::F16 | ScalarKind::BF16) => ("i16", Some("zext")),
            Some(ScalarKind::I32) => ("i32", Some("sext")),
            Some(ScalarKind::U32 | ScalarKind::F32) => ("i32", Some("zext")),
            None if matches!(&resolved, TypeExpr::Named { name, .. } if name == "Bool") => {
                ("i8", Some("zext"))
            }
            _ => ("i64", None),
        };
        let ld = self.fresh_tmp();
        self.code.push_str(&format!(
            "  {} = load {}{}, ptr {}, align 1\n",
            ld, vol, ity, ptr
        ));
        if let Some(ex_op) = ext {
            let out = self.fresh_tmp();
            self.code.push_str(&format!(
                "  {} = {} {} {} to i64\n",
                out, ex_op, ity, ld
            ));
            Ok(out)
        } else {
            Ok(ld)
        }
    }

    fn emit_mem_store(
        &mut self,
        base_ptr_i64: &str,
        byte_off: i64,
        val_i64: &str,
        ty: &TypeExpr,
        volatile: bool,
    ) -> Result<(), String> {
        let resolved = resolve_alias_ty(ty, self.alias_bases);
        let bp = self.fresh_tmp();
        self.code
            .push_str(&format!("  {} = inttoptr i64 {} to ptr\n", bp, base_ptr_i64));
        let ptr = if byte_off == 0 {
            bp
        } else {
            let gp = self.fresh_tmp();
            self.code.push_str(&format!(
                "  {} = getelementptr inbounds i8, ptr {}, i64 {}\n",
                gp, bp, byte_off
            ));
            gp
        };
        if self.is_c_value_type(&resolved) {
            let (sz, _) = self.layout_engine.size_and_align(&resolved);
            let src_i = self.fresh_tmp();
            let src_p = self.fresh_tmp();
            self.code.push_str(&format!(
                "  {} = call i64 @__tn_cstruct_data_ptr(i64 {})\n  {} = inttoptr i64 {} to ptr\n  call void @llvm.memcpy.p0.p0.i64(ptr {}, ptr {}, i64 {}, i1 false)\n",
                src_i, val_i64, src_p, src_i, ptr, src_p, sz
            ));
            return Ok(());
        }
        let vol = if volatile { "volatile " } else { "" };
        let sk = scalar_kind_of_ty(&resolved, self.alias_bases);
        let ity = match sk {
            Some(ScalarKind::I8 | ScalarKind::U8) => "i8",
            Some(ScalarKind::I16 | ScalarKind::U16 | ScalarKind::F16 | ScalarKind::BF16) => "i16",
            Some(ScalarKind::I32 | ScalarKind::U32 | ScalarKind::F32) => "i32",
            None if matches!(&resolved, TypeExpr::Named { name, .. } if name == "Bool") => "i8",
            _ => "i64",
        };
        if ity == "i64" {
            self.code.push_str(&format!(
                "  store {}i64 {}, ptr {}, align 1\n",
                vol, val_i64, ptr
            ));
        } else {
            let tr = self.fresh_tmp();
            self.code.push_str(&format!(
                "  {} = trunc i64 {} to {}\n  store {}{} {}, ptr {}, align 1\n",
                tr, val_i64, ity, vol, ity, tr, ptr
            ));
        }
        Ok(())
    }

    fn emit_f16_to_float(&mut self, val_i64: &str) -> String {
        let t = self.fresh_tmp();
        let h = self.fresh_tmp();
        let f = self.fresh_tmp();
        self.code.push_str(&format!(
            "  {} = trunc i64 {} to i16\n  {} = bitcast i16 {} to half\n  {} = fpext half {} to float\n",
            t, val_i64, h, t, f, h
        ));
        f
    }

    fn emit_float_to_f16(&mut self, val_f32: &str) -> String {
        let h = self.fresh_tmp();
        let b = self.fresh_tmp();
        let z = self.fresh_tmp();
        self.code.push_str(&format!(
            "  {} = fptrunc float {} to half\n  {} = bitcast half {} to i16\n  {} = zext i16 {} to i64\n",
            h, val_f32, b, h, z, b
        ));
        z
    }

    fn emit_bf16_to_float(&mut self, val_i64: &str) -> String {
        let t = self.fresh_tmp();
        let z = self.fresh_tmp();
        let s = self.fresh_tmp();
        let f = self.fresh_tmp();
        self.code.push_str(&format!(
            "  {} = trunc i64 {} to i16\n  {} = zext i16 {} to i32\n  {} = shl i32 {}, 16\n  {} = bitcast i32 {} to float\n",
            t, val_i64, z, t, s, z, f, s
        ));
        f
    }

    fn emit_float_to_bf16(&mut self, val_f32: &str) -> String {
        let b = self.fresh_tmp();
        let hi = self.fresh_tmp();
        let lsb = self.fresh_tmp();
        let bias = self.fresh_tmp();
        let rnd = self.fresh_tmp();
        let sh = self.fresh_tmp();
        let m = self.fresh_tmp();
        let z = self.fresh_tmp();
        self.code.push_str(&format!(
            "  {} = bitcast float {} to i32\n  {} = lshr i32 {}, 16\n  {} = and i32 {}, 1\n  {} = add i32 {}, 32767\n  {} = add i32 {}, {}\n  {} = lshr i32 {}, 16\n  {} = and i32 {}, 65535\n  {} = zext i32 {} to i64\n",
            b, val_f32, hi, b, lsb, hi, bias, lsb, rnd, b, bias, sh, rnd, m, sh, z, m
        ));
        z
    }

    fn emit_cast(&mut self, val: &str, src_ty: &TypeExpr, dst_ty: &TypeExpr) -> String {
        let src_base = resolve_alias_ty(src_ty, self.alias_bases);
        let dst_base = resolve_alias_ty(dst_ty, self.alias_bases);
        let src_sk = scalar_kind_of_ty(&src_base, self.alias_bases);
        let dst_sk = scalar_kind_of_ty(&dst_base, self.alias_bases);

        if matches!(&dst_base, TypeExpr::Named { name, .. } if name == "Bool") {
            let c = self.fresh_tmp();
            let z = self.fresh_tmp();
            self.code.push_str(&format!(
                "  {} = icmp ne i64 {}, 0\n  {} = zext i1 {} to i64\n",
                c, val, z, c
            ));
            return z;
        }
        match (src_sk, dst_sk) {
            (Some(ScalarKind::F16), Some(ScalarKind::F16))
            | (Some(ScalarKind::BF16), Some(ScalarKind::BF16)) => val.to_string(),
            (Some(ScalarKind::F16), Some(ScalarKind::F32)) => {
                let f = self.emit_f16_to_float(val);
                let b = self.fresh_tmp();
                let z = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = bitcast float {} to i32\n  {} = zext i32 {} to i64\n",
                    b, f, z, b
                ));
                z
            }
            (Some(ScalarKind::BF16), Some(ScalarKind::F32)) => {
                let f = self.emit_bf16_to_float(val);
                let b = self.fresh_tmp();
                let z = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = bitcast float {} to i32\n  {} = zext i32 {} to i64\n",
                    b, f, z, b
                ));
                z
            }
            (Some(ScalarKind::F16), Some(ScalarKind::F64)) => {
                let f = self.emit_f16_to_float(val);
                let d = self.fresh_tmp();
                let b = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = fpext float {} to double\n  {} = bitcast double {} to i64\n",
                    d, f, b, d
                ));
                b
            }
            (Some(ScalarKind::BF16), Some(ScalarKind::F64)) => {
                let f = self.emit_bf16_to_float(val);
                let d = self.fresh_tmp();
                let b = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = fpext float {} to double\n  {} = bitcast double {} to i64\n",
                    d, f, b, d
                ));
                b
            }
            (Some(ScalarKind::F64), Some(ScalarKind::F16)) => {
                let d = self.fresh_tmp();
                let f = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = bitcast i64 {} to double\n  {} = fptrunc double {} to float\n",
                    d, val, f, d
                ));
                self.emit_float_to_f16(&f)
            }
            (Some(ScalarKind::F64), Some(ScalarKind::BF16)) => {
                let d = self.fresh_tmp();
                let f = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = bitcast i64 {} to double\n  {} = fptrunc double {} to float\n",
                    d, val, f, d
                ));
                self.emit_float_to_bf16(&f)
            }
            (Some(ScalarKind::F32), Some(ScalarKind::F16)) => {
                let t = self.fresh_tmp();
                let f = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = trunc i64 {} to i32\n  {} = bitcast i32 {} to float\n",
                    t, val, f, t
                ));
                self.emit_float_to_f16(&f)
            }
            (Some(ScalarKind::F32), Some(ScalarKind::BF16)) => {
                let t = self.fresh_tmp();
                let f = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = trunc i64 {} to i32\n  {} = bitcast i32 {} to float\n",
                    t, val, f, t
                ));
                self.emit_float_to_bf16(&f)
            }
            (Some(ScalarKind::F16), Some(ScalarKind::BF16)) => {
                let f = self.emit_f16_to_float(val);
                self.emit_float_to_bf16(&f)
            }
            (Some(ScalarKind::BF16), Some(ScalarKind::F16)) => {
                let f = self.emit_bf16_to_float(val);
                self.emit_float_to_f16(&f)
            }
            (Some(ScalarKind::F16), Some(dk)) if dk.is_int() => {
                let f = self.emit_f16_to_float(val);
                let i = self.fresh_tmp();
                let op = if dk.is_unsigned() { "fptoui" } else { "fptosi" };
                self.code.push_str(&format!("  {} = {} float {} to i64\n", i, op, f));
                self.normalize_scalar(&i, dk)
            }
            (Some(ScalarKind::BF16), Some(dk)) if dk.is_int() => {
                let f = self.emit_bf16_to_float(val);
                let i = self.fresh_tmp();
                let op = if dk.is_unsigned() { "fptoui" } else { "fptosi" };
                self.code.push_str(&format!("  {} = {} float {} to i64\n", i, op, f));
                self.normalize_scalar(&i, dk)
            }
            (sk, Some(ScalarKind::F16)) if sk != Some(ScalarKind::F16) => {
                let f = self.fresh_tmp();
                let op = if sk.is_some_and(|k| k.is_unsigned()) { "uitofp" } else { "sitofp" };
                self.code.push_str(&format!("  {} = {} i64 {} to float\n", f, op, val));
                self.emit_float_to_f16(&f)
            }
            (sk, Some(ScalarKind::BF16)) if sk != Some(ScalarKind::BF16) => {
                let f = self.fresh_tmp();
                let op = if sk.is_some_and(|k| k.is_unsigned()) { "uitofp" } else { "sitofp" };
                self.code.push_str(&format!("  {} = {} i64 {} to float\n", f, op, val));
                self.emit_float_to_bf16(&f)
            }
            (Some(ScalarKind::F64), Some(ScalarKind::F32)) => {
                let d = self.fresh_tmp();
                let f = self.fresh_tmp();
                let b = self.fresh_tmp();
                let z = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = bitcast i64 {} to double\n  {} = fptrunc double {} to float\n  {} = bitcast float {} to i32\n  {} = zext i32 {} to i64\n",
                    d, val, f, d, b, f, z, b
                ));
                z
            }
            (Some(ScalarKind::F32), Some(ScalarKind::F64)) => {
                let t = self.fresh_tmp();
                let f = self.fresh_tmp();
                let d = self.fresh_tmp();
                let b = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = trunc i64 {} to i32\n  {} = bitcast i32 {} to float\n  {} = fpext float {} to double\n  {} = bitcast double {} to i64\n",
                    t, val, f, t, d, f, b, d
                ));
                b
            }
            (Some(ScalarKind::F64), Some(dk)) if dk.is_int() => {
                let d = self.fresh_tmp();
                let i = self.fresh_tmp();
                let op = if dk.is_unsigned() { "fptoui" } else { "fptosi" };
                self.code.push_str(&format!(
                    "  {} = bitcast i64 {} to double\n  {} = {} double {} to i64\n",
                    d, val, i, op, d
                ));
                self.normalize_scalar(&i, dk)
            }
            (Some(ScalarKind::F32), Some(dk)) if dk.is_int() => {
                let t = self.fresh_tmp();
                let f = self.fresh_tmp();
                let i = self.fresh_tmp();
                let op = if dk.is_unsigned() { "fptoui" } else { "fptosi" };
                self.code.push_str(&format!(
                    "  {} = trunc i64 {} to i32\n  {} = bitcast i32 {} to float\n  {} = {} float {} to i64\n",
                    t, val, f, t, i, op, f
                ));
                self.normalize_scalar(&i, dk)
            }
            (sk, Some(ScalarKind::F64)) if sk != Some(ScalarKind::F64) => {
                let d = self.fresh_tmp();
                let b = self.fresh_tmp();
                let op = if sk.is_some_and(|k| k.is_unsigned()) { "uitofp" } else { "sitofp" };
                self.code.push_str(&format!(
                    "  {} = {} i64 {} to double\n  {} = bitcast double {} to i64\n",
                    d, op, val, b, d
                ));
                b
            }
            (sk, Some(ScalarKind::F32)) if sk != Some(ScalarKind::F32) => {
                let f = self.fresh_tmp();
                let b = self.fresh_tmp();
                let z = self.fresh_tmp();
                let op = if sk.is_some_and(|k| k.is_unsigned()) { "uitofp" } else { "sitofp" };
                self.code.push_str(&format!(
                    "  {} = {} i64 {} to float\n  {} = bitcast float {} to i32\n  {} = zext i32 {} to i64\n",
                    f, op, val, b, f, z, b
                ));
                z
            }
            (_, Some(dk)) => self.normalize_scalar(val, dk),
            _ => val.to_string(),
        }
    }

    fn emit_extern_c_call(
        &mut self,
        ef: &ExternFnDecl,
        args: &[CallArg],
    ) -> Result<String, String> {
        let tscope = self.temp_rc_scopes.len();
        self.temp_rc_scopes.push(Vec::new());
        let mut c_args = Vec::with_capacity(args.len() + 2);

        let ret_struct = ef
            .ret_ty
            .as_ref()
            .and_then(|rt| c_struct_layout_of_ty(rt, self.alias_bases, self.records))
            .map(|lay| {
                let mode = classify_c_struct_abi(self.c_abi_arch, &lay, self.alias_bases, self.records);
                (lay, mode)
            });

        let mut sret_slot: Option<(String, usize)> = None;
        if let Some((lay, CAbiStructMode::Indirect { size, align, .. })) = &ret_struct {
            self.slot_id += 1;
            let sret_p = format!("%csret_{}", self.slot_id);
            self.entry_allocas.push_str(&format!(
                "  {} = alloca [{} x i8], align {}\n",
                sret_p, size, align
            ));
            c_args.push(format!("ptr sret([{} x i8]) align {} {}", size, align, sret_p));
            sret_slot = Some((sret_p, lay.size));
        }

        for (i, a) in args.iter().enumerate() {
            let mut atemps = Vec::new();
            let raw = self.lower_expr_borrowed(&a.value, &mut atemps)?;
            if self.terminated {
                self.temp_rc_scopes.pop();
                return Ok("0".into());
            }
            self.temp_rc_scopes[tscope].extend(atemps);
            if let Some(p) = ef.params.get(i) {
                if let Some(lay) = c_struct_layout_of_ty(&p.ty, self.alias_bases, self.records) {
                    let mode = classify_c_struct_abi(self.c_abi_arch, &lay, self.alias_bases, self.records);
                    let dpi = self.fresh_tmp();
                    let dp = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = call i64 @taut_cstruct_data_ptr(i64 {})\n  {} = inttoptr i64 {} to ptr\n",
                        dpi, raw, dp, dpi
                    ));
                    match mode {
                        CAbiStructMode::Direct { llvm_ty, slot_bytes } => {
                            let alloc_sz = slot_bytes.max(lay.size).max(8);
                            self.slot_id += 1;
                            let tmp = format!("%carg_s_{}", self.slot_id);
                            self.entry_allocas.push_str(&format!(
                                "  {} = alloca [{} x i8], align {}\n",
                                tmp,
                                alloc_sz,
                                lay.align.max(8)
                            ));
                            let val = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  store [{} x i8] zeroinitializer, ptr {}\n  call void @llvm.memcpy.p0.p0.i64(ptr {}, ptr {}, i64 {}, i1 false)\n  {} = load {}, ptr {}\n",
                                alloc_sz, tmp, tmp, dp, lay.size, val, llvm_ty, tmp
                            ));
                            c_args.push(format!("{} {}", llvm_ty, val));
                        }
                        CAbiStructMode::Pair { eb0, eb1 } => {
                            self.slot_id += 1;
                            let tmp = format!("%carg_p_{}", self.slot_id);
                            self.entry_allocas.push_str(&format!(
                                "  {} = alloca [16 x i8], align 8\n",
                                tmp
                            ));
                            let v0 = self.fresh_tmp();
                            let p1 = self.fresh_tmp();
                            let v1 = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  store [16 x i8] zeroinitializer, ptr {}\n  call void @llvm.memcpy.p0.p0.i64(ptr {}, ptr {}, i64 {}, i1 false)\n  {} = load {}, ptr {}\n  {} = getelementptr i8, ptr {}, i64 8\n  {} = load {}, ptr {}\n",
                                tmp, tmp, dp, lay.size, v0, eb0, tmp, p1, tmp, v1, eb1, p1
                            ));
                            c_args.push(format!("{} {}", eb0, v0));
                            c_args.push(format!("{} {}", eb1, v1));
                        }
                        CAbiStructMode::Indirect { size, align, use_byval } => {
                            self.slot_id += 1;
                            let tmp = format!("%carg_b_{}", self.slot_id);
                            self.entry_allocas.push_str(&format!(
                                "  {} = alloca [{} x i8], align {}\n",
                                tmp, size, align
                            ));
                            self.code.push_str(&format!(
                                "  call void @llvm.memcpy.p0.p0.i64(ptr {}, ptr {}, i64 {}, i1 false)\n",
                                tmp, dp, lay.size
                            ));
                            if use_byval {
                                c_args.push(format!("ptr byval([{} x i8]) align {} {}", size, align, tmp));
                            } else {
                                c_args.push(format!("ptr {}", tmp));
                            }
                        }
                    }
                    continue;
                }
            }
            let cty = if let Some(p) = ef.params.get(i) {
                llvm_c_abi_type(&p.ty, self.alias_bases)
            } else {
                // Variadic extra argument: promote C default promotions
                let aty = self.infer_expr_type(&a.value);
                match llvm_c_abi_type(&aty, self.alias_bases) {
                    "float" => "double",
                    "i8" | "i16" | "i1" => "i32",
                    other => other,
                }
            };
            let cv = match cty {
                "i8" | "i16" | "i32" => {
                    let t = self.fresh_tmp();
                    self.code.push_str(&format!("  {} = trunc i64 {} to {}\n", t, raw, cty));
                    t
                }
                "i1" => {
                    let t = self.fresh_tmp();
                    self.code.push_str(&format!("  {} = icmp ne i64 {}, 0\n", t, raw));
                    t
                }
                "float" => {
                    let t = self.fresh_tmp();
                    let f = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = trunc i64 {} to i32\n  {} = bitcast i32 {} to float\n",
                        t, raw, f, t
                    ));
                    f
                }
                "double" => {
                    let d = self.fresh_tmp();
                    self.code.push_str(&format!("  {} = bitcast i64 {} to double\n", d, raw));
                    d
                }
                "ptr" => {
                    let p = self.fresh_tmp();
                    self.code.push_str(&format!("  {} = inttoptr i64 {} to ptr\n", p, raw));
                    p
                }
                _ => raw,
            };
            c_args.push(format!("{} {}", cty, cv));
        }
        let temps = self.temp_rc_scopes.pop().unwrap();
        let (ret_llvm, decl_ptypes) = llvm_c_decl_sig(
            &ef.params,
            ef.ret_ty.as_ref(),
            ef.is_variadic,
            self.c_abi_arch,
            self.alias_bases,
            self.records,
        );
        let sig_str = if ef.is_variadic {
            format!("{} ({})", ret_llvm, decl_ptypes.join(", "))
        } else {
            ret_llvm.clone()
        };

        let out = if let Some((lay, mode)) = ret_struct {
            let res_obj = self.fresh_tmp();
            let dst_dpi = self.fresh_tmp();
            let dst_dp = self.fresh_tmp();
            match mode {
                CAbiStructMode::Direct { llvm_ty, slot_bytes } => {
                    let rv = self.fresh_tmp();
                    self.slot_id += 1;
                    let tmp = format!("%cret_s_{}", self.slot_id);
                    let alloc_sz = slot_bytes.max(lay.size).max(8);
                    self.entry_allocas.push_str(&format!(
                        "  {} = alloca [{} x i8], align {}\n",
                        tmp,
                        alloc_sz,
                        lay.align.max(8)
                    ));
                    self.code.push_str(&format!(
                        "  {} = call {} @{}({})\n  store {} {}, ptr {}\n  {} = call i64 @taut_cstruct_alloc(i64 {})\n  {} = call i64 @taut_cstruct_data_ptr(i64 {})\n  {} = inttoptr i64 {} to ptr\n  call void @llvm.memcpy.p0.p0.i64(ptr {}, ptr {}, i64 {}, i1 false)\n",
                        rv, sig_str, ef.name, c_args.join(", "),
                        llvm_ty, rv, tmp,
                        res_obj, lay.size,
                        dst_dpi, res_obj,
                        dst_dp, dst_dpi,
                        dst_dp, tmp, lay.size
                    ));
                    res_obj
                }
                CAbiStructMode::Pair { eb0, eb1 } => {
                    let rv = self.fresh_tmp();
                    let r0 = self.fresh_tmp();
                    let r1 = self.fresh_tmp();
                    let p1 = self.fresh_tmp();
                    self.slot_id += 1;
                    let tmp = format!("%cret_p_{}", self.slot_id);
                    self.entry_allocas.push_str(&format!(
                        "  {} = alloca [16 x i8], align 8\n",
                        tmp
                    ));
                    self.code.push_str(&format!(
                        "  {} = call {} @{}({})\n  {} = extractvalue {{ {}, {} }} {}, 0\n  {} = extractvalue {{ {}, {} }} {}, 1\n  store {} {}, ptr {}\n  {} = getelementptr i8, ptr {}, i64 8\n  store {} {}, ptr {}\n  {} = call i64 @taut_cstruct_alloc(i64 {})\n  {} = call i64 @taut_cstruct_data_ptr(i64 {})\n  {} = inttoptr i64 {} to ptr\n  call void @llvm.memcpy.p0.p0.i64(ptr {}, ptr {}, i64 {}, i1 false)\n",
                        rv, sig_str, ef.name, c_args.join(", "),
                        r0, eb0, eb1, rv,
                        r1, eb0, eb1, rv,
                        eb0, r0, tmp,
                        p1, tmp,
                        eb1, r1, p1,
                        res_obj, lay.size,
                        dst_dpi, res_obj,
                        dst_dp, dst_dpi,
                        dst_dp, tmp, lay.size
                    ));
                    res_obj
                }
                CAbiStructMode::Indirect { .. } => {
                    let (sret_p, copy_sz) = sret_slot.unwrap();
                    self.code.push_str(&format!(
                        "  call {} @{}({})\n  {} = call i64 @taut_cstruct_alloc(i64 {})\n  {} = call i64 @taut_cstruct_data_ptr(i64 {})\n  {} = inttoptr i64 {} to ptr\n  call void @llvm.memcpy.p0.p0.i64(ptr {}, ptr {}, i64 {}, i1 false)\n",
                        sig_str, ef.name, c_args.join(", "),
                        res_obj, copy_sz,
                        dst_dpi, res_obj,
                        dst_dp, dst_dpi,
                        dst_dp, sret_p, copy_sz
                    ));
                    res_obj
                }
            }
        } else if ret_llvm == "void" {
            self.code.push_str(&format!(
                "  call {} @{}({})\n",
                sig_str,
                ef.name,
                c_args.join(", ")
            ));
            "0".to_string()
        } else {
            let rv = self.fresh_tmp();
            self.code.push_str(&format!(
                "  {} = call {} @{}({})\n",
                rv,
                sig_str,
                ef.name,
                c_args.join(", ")
            ));
            let sk = ef
                .ret_ty
                .as_ref()
                .and_then(|t| scalar_kind_of_ty(t, self.alias_bases));
            match ret_llvm.as_str() {
                "i8" | "i16" | "i32" => {
                    let ext = if sk.is_some_and(|k| k.is_unsigned()) { "zext" } else { "sext" };
                    let o = self.fresh_tmp();
                    self.code.push_str(&format!("  {} = {} {} {} to i64\n", o, ext, ret_llvm, rv));
                    o
                }
                "i1" => {
                    let o = self.fresh_tmp();
                    self.code.push_str(&format!("  {} = zext i1 {} to i64\n", o, rv));
                    o
                }
                "float" => {
                    let b = self.fresh_tmp();
                    let o = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = bitcast float {} to i32\n  {} = zext i32 {} to i64\n",
                        b, rv, o, b
                    ));
                    o
                }
                "double" => {
                    let o = self.fresh_tmp();
                    self.code.push_str(&format!("  {} = bitcast double {} to i64\n", o, rv));
                    o
                }
                "ptr" => {
                    let o = self.fresh_tmp();
                    self.code.push_str(&format!("  {} = ptrtoint ptr {} to i64\n", o, rv));
                    o
                }
                _ => rv,
            }
        };
        self.flush_temps(&temps);
        Ok(out)
    }

    /// Returns `(llvm_vec_ty, elem_byte_size, flat_tag)` if `ty` is `List[SimdVec]`
    /// eligible for contiguous unboxed value-type specialization (zero pointer chasing, zero child RC).
    fn flat_simd_list_info(&self, ty: &TypeExpr) -> Option<(&'static str, usize, i64)> {
        let elem = self.list_elem_ty(ty)?;
        self.simd_elem_info(&elem)
    }

    /// Returns `Some(is_signed)` if `ty` is a compact 2-byte scalar list
    /// (`List[Float16]`, `List[BFloat16]`, `List[Int16]`, `List[UInt16]`, stored flat with tag 20, 2 bytes/elem).
    fn flat_scalar2_list_info(&self, ty: &TypeExpr) -> Option<bool> {
        let elem = self.list_elem_ty(ty)?;
        self.scalar2_elem_info(&elem)
    }

    fn scalar2_elem_info(&self, ty: &TypeExpr) -> Option<bool> {
        match resolve_alias_ty(ty, self.alias_bases) {
            TypeExpr::Named { name, .. } => match name.as_str() {
                "Int16" => Some(true),
                "UInt16" | "Float16" | "BFloat16" => Some(false),
                _ => None,
            },
            _ => None,
        }
    }

    fn emit_flat_scalar2_load(
        &mut self,
        list_val: &str,
        idx_val: &str,
        is_signed: bool,
        is_safe: bool,
    ) -> String {
        let ext = if is_signed { "sext" } else { "zext" };
        if is_safe {
            let base = self.fresh_tmp();
            let data = self.fresh_tmp();
            let ep = self.fresh_tmp();
            let v16 = self.fresh_tmp();
            let res = self.fresh_tmp();
            self.code.push_str(&format!(
                "  {} = inttoptr i64 {} to ptr\n  {} = getelementptr inbounds i8, ptr {}, i64 40\n  {} = getelementptr inbounds i16, ptr {}, i64 {}\n  {} = load i16, ptr {}, align 2, !tbaa !10\n  {} = {} i16 {} to i64\n",
                base, list_val, data, base, ep, data, idx_val, v16, ep, res, ext, v16
            ));
            res
        } else {
            self.slot_id += 1;
            let rslot = format!("%fs2_{}", self.slot_id);
            self.entry_allocas.push_str(&format!("  {} = alloca i64, align 8\n", rslot));
            let chk_l = self.fresh_lbl("fs2_chk");
            let ok_l = self.fresh_lbl("fs2_ok");
            let oob_l = self.fresh_lbl("fs2_oob");
            let end_l = self.fresh_lbl("fs2_end");
            let nz = self.fresh_tmp();
            let base = self.fresh_tmp();
            let lp = self.fresh_tmp();
            let len_v = self.fresh_tmp();
            let in_b = self.fresh_tmp();
            let data = self.fresh_tmp();
            let ep = self.fresh_tmp();
            let v16 = self.fresh_tmp();
            let v64 = self.fresh_tmp();
            let out = self.fresh_tmp();
            self.code.push_str(&format!(
                "  {} = icmp ne i64 {}, 0\n  br i1 {}, label %{}, label %{}\n{}:\n  {} = inttoptr i64 {} to ptr\n  {} = getelementptr inbounds i8, ptr {}, i64 16\n  {} = load i64, ptr {}, align 8, !tbaa !8\n  {} = icmp ult i64 {}, {}\n  br i1 {}, label %{}, label %{}\n{}:\n  {} = getelementptr inbounds i8, ptr {}, i64 40\n  {} = getelementptr inbounds i16, ptr {}, i64 {}\n  {} = load i16, ptr {}, align 2, !tbaa !10\n  {} = {} i16 {} to i64\n  store i64 {}, ptr {}, align 8\n  br label %{}\n{}:\n  store i64 0, ptr {}, align 8\n  br label %{}\n{}:\n  {} = load i64, ptr {}, align 8\n",
                nz, list_val, nz, chk_l, oob_l,
                chk_l, base, list_val, lp, base, len_v, lp, in_b, idx_val, len_v, in_b, ok_l, oob_l,
                ok_l, data, base, ep, data, idx_val, v16, ep, v64, ext, v16, v64, rslot, end_l,
                oob_l, rslot, end_l,
                end_l, out, rslot
            ));
            out
        }
    }

    fn emit_flat_scalar2_store(
        &mut self,
        list_val: &str,
        idx_val: &str,
        val_i64: &str,
        is_safe: bool,
    ) {
        let v16 = self.fresh_tmp();
        self.code.push_str(&format!("  {} = trunc i64 {} to i16\n", v16, val_i64));
        let base = self.fresh_tmp();
        let data = self.fresh_tmp();
        let ep = self.fresh_tmp();
        if is_safe {
            self.code.push_str(&format!(
                "  {} = inttoptr i64 {} to ptr\n  {} = getelementptr inbounds i8, ptr {}, i64 40\n  {} = getelementptr inbounds i16, ptr {}, i64 {}\n  store i16 {}, ptr {}, align 2, !tbaa !10\n",
                base, list_val, data, base, ep, data, idx_val, v16, ep
            ));
        } else {
            let ok_l = self.fresh_lbl("fs2s_ok");
            let end_l = self.fresh_lbl("fs2s_end");
            let lp = self.fresh_tmp();
            let len_v = self.fresh_tmp();
            let in_b = self.fresh_tmp();
            self.code.push_str(&format!(
                "  {} = inttoptr i64 {} to ptr\n  {} = getelementptr inbounds i8, ptr {}, i64 16\n  {} = load i64, ptr {}, align 8, !tbaa !8\n  {} = icmp ult i64 {}, {}\n  br i1 {}, label %{}, label %{}\n{}:\n  {} = getelementptr inbounds i8, ptr {}, i64 40\n  {} = getelementptr inbounds i16, ptr {}, i64 {}\n  store i16 {}, ptr {}, align 2, !tbaa !10\n  br label %{}\n{}:\n",
                base, list_val, lp, base, len_v, lp, in_b, idx_val, len_v, in_b, ok_l, end_l,
                ok_l, data, base, ep, data, idx_val, v16, ep, end_l, end_l
            ));
        }
    }

    /// Returns `Some(is_signed)` if `ty` is a compact 4-byte scalar list
    /// (`List[Int32]`, `List[UInt32]`, or `List[Float32]`, stored flat with tag 19, 4 bytes/elem).
    fn flat_scalar4_list_info(&self, ty: &TypeExpr) -> Option<bool> {
        let elem = self.list_elem_ty(ty)?;
        self.scalar4_elem_info(&elem)
    }

    fn scalar4_elem_info(&self, ty: &TypeExpr) -> Option<bool> {
        match resolve_alias_ty(ty, self.alias_bases) {
            TypeExpr::Named { name, .. } => match name.as_str() {
                "Int32" => Some(true),
                "UInt32" | "Float32" => Some(false),
                _ => None,
            },
            _ => None,
        }
    }

    fn emit_flat_scalar4_load(
        &mut self,
        list_val: &str,
        idx_val: &str,
        is_signed: bool,
        is_safe: bool,
    ) -> String {
        let ext = if is_signed { "sext" } else { "zext" };
        if is_safe {
            let base = self.fresh_tmp();
            let data = self.fresh_tmp();
            let ep = self.fresh_tmp();
            let v32 = self.fresh_tmp();
            let res = self.fresh_tmp();
            self.code.push_str(&format!(
                "  {} = inttoptr i64 {} to ptr\n  {} = getelementptr inbounds i8, ptr {}, i64 40\n  {} = getelementptr inbounds i32, ptr {}, i64 {}\n  {} = load i32, ptr {}, align 4, !tbaa !10\n  {} = {} i32 {} to i64\n",
                base, list_val, data, base, ep, data, idx_val, v32, ep, res, ext, v32
            ));
            res
        } else {
            self.slot_id += 1;
            let rslot = format!("%fs4_{}", self.slot_id);
            self.entry_allocas.push_str(&format!("  {} = alloca i64, align 8\n", rslot));
            let chk_l = self.fresh_lbl("fs4_chk");
            let ok_l = self.fresh_lbl("fs4_ok");
            let oob_l = self.fresh_lbl("fs4_oob");
            let end_l = self.fresh_lbl("fs4_end");
            let nz = self.fresh_tmp();
            let base = self.fresh_tmp();
            let lp = self.fresh_tmp();
            let len_v = self.fresh_tmp();
            let in_b = self.fresh_tmp();
            let data = self.fresh_tmp();
            let ep = self.fresh_tmp();
            let v32 = self.fresh_tmp();
            let v64 = self.fresh_tmp();
            let out = self.fresh_tmp();
            self.code.push_str(&format!(
                "  {} = icmp ne i64 {}, 0\n  br i1 {}, label %{}, label %{}\n{}:\n  {} = inttoptr i64 {} to ptr\n  {} = getelementptr inbounds i8, ptr {}, i64 16\n  {} = load i64, ptr {}, align 8, !tbaa !8\n  {} = icmp ult i64 {}, {}\n  br i1 {}, label %{}, label %{}\n{}:\n  {} = getelementptr inbounds i8, ptr {}, i64 40\n  {} = getelementptr inbounds i32, ptr {}, i64 {}\n  {} = load i32, ptr {}, align 4, !tbaa !10\n  {} = {} i32 {} to i64\n  store i64 {}, ptr {}, align 8\n  br label %{}\n{}:\n  store i64 0, ptr {}, align 8\n  br label %{}\n{}:\n  {} = load i64, ptr {}, align 8\n",
                nz, list_val, nz, chk_l, oob_l,
                chk_l, base, list_val, lp, base, len_v, lp, in_b, idx_val, len_v, in_b, ok_l, oob_l,
                ok_l, data, base, ep, data, idx_val, v32, ep, v64, ext, v32, v64, rslot, end_l,
                oob_l, rslot, end_l,
                end_l, out, rslot
            ));
            out
        }
    }

    fn emit_flat_scalar4_store(
        &mut self,
        list_val: &str,
        idx_val: &str,
        val_i64: &str,
        is_safe: bool,
    ) {
        let v32 = self.fresh_tmp();
        self.code.push_str(&format!("  {} = trunc i64 {} to i32\n", v32, val_i64));
        let base = self.fresh_tmp();
        let data = self.fresh_tmp();
        let ep = self.fresh_tmp();
        if is_safe {
            self.code.push_str(&format!(
                "  {} = inttoptr i64 {} to ptr\n  {} = getelementptr inbounds i8, ptr {}, i64 40\n  {} = getelementptr inbounds i32, ptr {}, i64 {}\n  store i32 {}, ptr {}, align 4, !tbaa !10\n",
                base, list_val, data, base, ep, data, idx_val, v32, ep
            ));
        } else {
            let ok_l = self.fresh_lbl("fs4s_ok");
            let end_l = self.fresh_lbl("fs4s_end");
            let lp = self.fresh_tmp();
            let len_v = self.fresh_tmp();
            let in_b = self.fresh_tmp();
            self.code.push_str(&format!(
                "  {} = inttoptr i64 {} to ptr\n  {} = getelementptr inbounds i8, ptr {}, i64 16\n  {} = load i64, ptr {}, align 8, !tbaa !8\n  {} = icmp ult i64 {}, {}\n  br i1 {}, label %{}, label %{}\n{}:\n  {} = getelementptr inbounds i8, ptr {}, i64 40\n  {} = getelementptr inbounds i32, ptr {}, i64 {}\n  store i32 {}, ptr {}, align 4, !tbaa !10\n  br label %{}\n{}:\n",
                base, list_val, lp, base, len_v, lp, in_b, idx_val, len_v, in_b, ok_l, end_l,
                ok_l, data, base, ep, data, idx_val, v32, ep, end_l, end_l
            ));
        }
    }

    fn pod_record_elem_info(&self, ty: &TypeExpr) -> Option<LlvmRecordLayout> {
        pod_record_layout_of_ty(ty, self.alias_bases, self.records)
    }

    /// Returns `Some(layout)` if `ty` is `List[PodRecord]` where `PodRecord` has 1..=8 pure scalar
    /// (non-RC, non-`repr(C)`) fields, stored contiguously inline with `TAG_FLAT_POD_LIST = 21`.
    fn flat_pod_record_list_info(&self, ty: &TypeExpr) -> Option<LlvmRecordLayout> {
        match resolve_alias_ty(ty, self.alias_bases) {
            TypeExpr::Named { name, args, .. } if name == "List" && args.len() == 1 => {
                self.pod_record_elem_info(&args[0])
            }
            _ => None,
        }
    }

    /// Allocates an entry-block stack `TautObj` (`rc = -2`, immortal sentinel) for a non-escaping
    /// small POD record, returning `(obj_i64_ptrtoint, fields_ptr)`.
    fn emit_alloc_stack_pod_record(&mut self, layout: &LlvmRecordLayout) -> (String, String) {
        let nfields = layout.fields.len();
        let nwords = 5 + nfields.max(1);
        self.slot_id += 1;
        let stk_arr = format!("%stkrec_{}", self.slot_id);
        self.entry_allocas
            .push_str(&format!("  {} = alloca [{} x i64], align 8\n", stk_arr, nwords));
        let p_rc = self.fresh_tmp();
        let p_tag = self.fresh_tmp();
        let p_len = self.fresh_tmp();
        let p_cap = self.fresh_tmp();
        let p_mask = self.fresh_tmp();
        let fields_ptr = self.fresh_tmp();
        let obj = self.fresh_tmp();
        self.code.push_str(&format!(
            "  {} = getelementptr inbounds [{} x i64], ptr {}, i64 0, i64 0\n  store i64 -2, ptr {}, align 8\n  {} = getelementptr inbounds [{} x i64], ptr {}, i64 0, i64 1\n  store i64 {}, ptr {}, align 8\n  {} = getelementptr inbounds [{} x i64], ptr {}, i64 0, i64 2\n  store i64 {}, ptr {}, align 8\n  {} = getelementptr inbounds [{} x i64], ptr {}, i64 0, i64 3\n  store i64 {}, ptr {}, align 8\n  {} = getelementptr inbounds [{} x i64], ptr {}, i64 0, i64 4\n  store i64 0, ptr {}, align 8\n  {} = getelementptr inbounds [{} x i64], ptr {}, i64 0, i64 5\n  {} = ptrtoint ptr {} to i64\n",
            p_rc, nwords, stk_arr, p_rc,
            p_tag, nwords, stk_arr, layout.tag, p_tag,
            p_len, nwords, stk_arr, nfields, p_len,
            p_cap, nwords, stk_arr, nfields.max(1), p_cap,
            p_mask, nwords, stk_arr, p_mask,
            fields_ptr, nwords, stk_arr,
            obj, stk_arr
        ));
        (obj, fields_ptr)
    }

    fn emit_flat_pod_load_to_fields_ptr(
        &mut self,
        list_val: &str,
        idx_val: &str,
        fields_ptr: &str,
        nfields: usize,
        is_safe: bool,
    ) {
        if is_safe {
            let base = self.fresh_tmp();
            let data = self.fresh_tmp();
            let elem_off = self.fresh_tmp();
            self.code.push_str(&format!(
                "  {} = inttoptr i64 {} to ptr\n  {} = getelementptr inbounds i8, ptr {}, i64 40\n  {} = mul i64 {}, {}\n",
                base, list_val, data, base, elem_off, idx_val, nfields
            ));
            for fi in 0..nfields {
                let widx = if fi == 0 {
                    elem_off.clone()
                } else {
                    let t = self.fresh_tmp();
                    self.code
                        .push_str(&format!("  {} = add i64 {}, {}\n", t, elem_off, fi));
                    t
                };
                let sp = self.fresh_tmp();
                let fv = self.fresh_tmp();
                let dp = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = getelementptr inbounds i64, ptr {}, i64 {}\n  {} = load i64, ptr {}, align 8, !tbaa !10\n  {} = getelementptr inbounds i64, ptr {}, i64 {}\n  store i64 {}, ptr {}, align 8, !tbaa !10\n",
                    sp, data, widx, fv, sp, dp, fields_ptr, fi, fv, dp
                ));
            }
        } else {
            let chk_l = self.fresh_lbl("fpod_chk");
            let ok_l = self.fresh_lbl("fpod_ok");
            let oob_l = self.fresh_lbl("fpod_oob");
            let end_l = self.fresh_lbl("fpod_end");
            let nz = self.fresh_tmp();
            let base = self.fresh_tmp();
            let lp = self.fresh_tmp();
            let len_v = self.fresh_tmp();
            let in_b = self.fresh_tmp();
            let data = self.fresh_tmp();
            let elem_off = self.fresh_tmp();
            self.code.push_str(&format!(
                "  {} = icmp ne i64 {}, 0\n  br i1 {}, label %{}, label %{}\n{}:\n  {} = inttoptr i64 {} to ptr\n  {} = getelementptr inbounds i8, ptr {}, i64 16\n  {} = load i64, ptr {}, align 8, !tbaa !8\n  {} = icmp ult i64 {}, {}\n  br i1 {}, label %{}, label %{}\n{}:\n  {} = getelementptr inbounds i8, ptr {}, i64 40\n  {} = mul i64 {}, {}\n",
                nz, list_val, nz, chk_l, oob_l,
                chk_l, base, list_val, lp, base, len_v, lp, in_b, idx_val, len_v, in_b, ok_l, oob_l,
                ok_l, data, base, elem_off, idx_val, nfields
            ));
            for fi in 0..nfields {
                let widx = if fi == 0 {
                    elem_off.clone()
                } else {
                    let t = self.fresh_tmp();
                    self.code
                        .push_str(&format!("  {} = add i64 {}, {}\n", t, elem_off, fi));
                    t
                };
                let sp = self.fresh_tmp();
                let fv = self.fresh_tmp();
                let dp = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = getelementptr inbounds i64, ptr {}, i64 {}\n  {} = load i64, ptr {}, align 8, !tbaa !10\n  {} = getelementptr inbounds i64, ptr {}, i64 {}\n  store i64 {}, ptr {}, align 8, !tbaa !10\n",
                    sp, data, widx, fv, sp, dp, fields_ptr, fi, fv, dp
                ));
            }
            self.code.push_str(&format!("  br label %{}\n{}:\n", end_l, oob_l));
            for fi in 0..nfields {
                let dp = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = getelementptr inbounds i64, ptr {}, i64 {}\n  store i64 0, ptr {}, align 8, !tbaa !10\n",
                    dp, fields_ptr, fi, dp
                ));
            }
            self.code.push_str(&format!("  br label %{}\n{}:\n", end_l, end_l));
        }
    }

    fn emit_flat_pod_load_heap(
        &mut self,
        list_val: &str,
        idx_val: &str,
        layout: &LlvmRecordLayout,
        is_safe: bool,
    ) -> String {
        let nfields = layout.fields.len();
        let obj = self.fresh_tmp();
        let obj_ptr = self.fresh_tmp();
        let fields_ptr = self.fresh_tmp();
        self.code.push_str(&format!(
            "  {} = call i64 @taut_rc_alloc(i64 {}, i64 {})\n  {} = inttoptr i64 {} to ptr\n  {} = getelementptr inbounds i8, ptr {}, i64 40\n",
            obj, layout.tag, nfields, obj_ptr, obj, fields_ptr, obj_ptr
        ));
        self.emit_flat_pod_load_to_fields_ptr(list_val, idx_val, &fields_ptr, nfields, is_safe);
        obj
    }

    fn emit_flat_pod_field_load(
        &mut self,
        list_val: &str,
        idx_val: &str,
        nfields: usize,
        fidx: usize,
        is_safe: bool,
    ) -> String {
        if is_safe {
            let base = self.fresh_tmp();
            let data = self.fresh_tmp();
            let elem_off = self.fresh_tmp();
            self.code.push_str(&format!(
                "  {} = inttoptr i64 {} to ptr\n  {} = getelementptr inbounds i8, ptr {}, i64 40\n  {} = mul i64 {}, {}\n",
                base, list_val, data, base, elem_off, idx_val, nfields
            ));
            let widx = if fidx == 0 {
                elem_off
            } else {
                let t = self.fresh_tmp();
                self.code
                    .push_str(&format!("  {} = add i64 {}, {}\n", t, elem_off, fidx));
                t
            };
            let sp = self.fresh_tmp();
            let fv = self.fresh_tmp();
            self.code.push_str(&format!(
                "  {} = getelementptr inbounds i64, ptr {}, i64 {}\n  {} = load i64, ptr {}, align 8, !tbaa !10\n",
                sp, data, widx, fv, sp
            ));
            fv
        } else {
            self.slot_id += 1;
            let rslot = format!("%fpf_{}", self.slot_id);
            self.entry_allocas
                .push_str(&format!("  {} = alloca i64, align 8\n", rslot));
            let chk_l = self.fresh_lbl("fpf_chk");
            let ok_l = self.fresh_lbl("fpf_ok");
            let oob_l = self.fresh_lbl("fpf_oob");
            let end_l = self.fresh_lbl("fpf_end");
            let nz = self.fresh_tmp();
            let base = self.fresh_tmp();
            let lp = self.fresh_tmp();
            let len_v = self.fresh_tmp();
            let in_b = self.fresh_tmp();
            let data = self.fresh_tmp();
            let elem_off = self.fresh_tmp();
            self.code.push_str(&format!(
                "  {} = icmp ne i64 {}, 0\n  br i1 {}, label %{}, label %{}\n{}:\n  {} = inttoptr i64 {} to ptr\n  {} = getelementptr inbounds i8, ptr {}, i64 16\n  {} = load i64, ptr {}, align 8, !tbaa !8\n  {} = icmp ult i64 {}, {}\n  br i1 {}, label %{}, label %{}\n{}:\n  {} = getelementptr inbounds i8, ptr {}, i64 40\n  {} = mul i64 {}, {}\n",
                nz, list_val, nz, chk_l, oob_l,
                chk_l, base, list_val, lp, base, len_v, lp, in_b, idx_val, len_v, in_b, ok_l, oob_l,
                ok_l, data, base, elem_off, idx_val, nfields
            ));
            let widx = if fidx == 0 {
                elem_off
            } else {
                let t = self.fresh_tmp();
                self.code
                    .push_str(&format!("  {} = add i64 {}, {}\n", t, elem_off, fidx));
                t
            };
            let sp = self.fresh_tmp();
            let fv = self.fresh_tmp();
            let out = self.fresh_tmp();
            self.code.push_str(&format!(
                "  {} = getelementptr inbounds i64, ptr {}, i64 {}\n  {} = load i64, ptr {}, align 8, !tbaa !10\n  store i64 {}, ptr {}, align 8\n  br label %{}\n{}:\n  store i64 0, ptr {}, align 8\n  br label %{}\n{}:\n  {} = load i64, ptr {}, align 8\n",
                sp, data, widx, fv, sp, fv, rslot, end_l,
                oob_l, rslot, end_l,
                end_l, out, rslot
            ));
            out
        }
    }

    fn emit_flat_pod_store_from_fields_ptr(
        &mut self,
        list_val: &str,
        idx_val: &str,
        fields_ptr: &str,
        nfields: usize,
        is_safe: bool,
    ) {
        let base = self.fresh_tmp();
        let data = self.fresh_tmp();
        let elem_off = self.fresh_tmp();
        if is_safe {
            self.code.push_str(&format!(
                "  {} = inttoptr i64 {} to ptr\n  {} = getelementptr inbounds i8, ptr {}, i64 40\n  {} = mul i64 {}, {}\n",
                base, list_val, data, base, elem_off, idx_val, nfields
            ));
            for fi in 0..nfields {
                let sp = self.fresh_tmp();
                let fv = self.fresh_tmp();
                let widx = if fi == 0 {
                    elem_off.clone()
                } else {
                    let t = self.fresh_tmp();
                    self.code
                        .push_str(&format!("  {} = add i64 {}, {}\n", t, elem_off, fi));
                    t
                };
                let dp = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = getelementptr inbounds i64, ptr {}, i64 {}\n  {} = load i64, ptr {}, align 8, !tbaa !10\n  {} = getelementptr inbounds i64, ptr {}, i64 {}\n  store i64 {}, ptr {}, align 8, !tbaa !10\n",
                    sp, fields_ptr, fi, fv, sp, dp, data, widx, fv, dp
                ));
            }
        } else {
            let ok_l = self.fresh_lbl("fpods_ok");
            let end_l = self.fresh_lbl("fpods_end");
            let lp = self.fresh_tmp();
            let len_v = self.fresh_tmp();
            let in_b = self.fresh_tmp();
            self.code.push_str(&format!(
                "  {} = inttoptr i64 {} to ptr\n  {} = getelementptr inbounds i8, ptr {}, i64 16\n  {} = load i64, ptr {}, align 8, !tbaa !8\n  {} = icmp ult i64 {}, {}\n  br i1 {}, label %{}, label %{}\n{}:\n  {} = getelementptr inbounds i8, ptr {}, i64 40\n  {} = mul i64 {}, {}\n",
                base, list_val, lp, base, len_v, lp, in_b, idx_val, len_v, in_b, ok_l, end_l,
                ok_l, data, base, elem_off, idx_val, nfields
            ));
            for fi in 0..nfields {
                let sp = self.fresh_tmp();
                let fv = self.fresh_tmp();
                let widx = if fi == 0 {
                    elem_off.clone()
                } else {
                    let t = self.fresh_tmp();
                    self.code
                        .push_str(&format!("  {} = add i64 {}, {}\n", t, elem_off, fi));
                    t
                };
                let dp = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = getelementptr inbounds i64, ptr {}, i64 {}\n  {} = load i64, ptr {}, align 8, !tbaa !10\n  {} = getelementptr inbounds i64, ptr {}, i64 {}\n  store i64 {}, ptr {}, align 8, !tbaa !10\n",
                    sp, fields_ptr, fi, fv, sp, dp, data, widx, fv, dp
                ));
            }
            self.code.push_str(&format!("  br label %{}\n{}:\n", end_l, end_l));
        }
    }

    /// Evaluates a POD record expression directly into `fields_ptr` (`[nfields x i64]`) with ZERO
    /// heap allocation whenever the expression is a `RecordLit`, an `__sret` call, or a flat
    /// `List[PodRecord]` index.
    fn emit_eval_pod_into_fields_ptr(
        &mut self,
        expr: &Expr,
        fields_ptr: &str,
        layout: &LlvmRecordLayout,
    ) -> Result<(), String> {
        let nfields = layout.fields.len();
        match &expr.kind {
            ExprKind::RecordLit { fields, .. } => {
                // Zero-initialize any omitted fields defensively, then write provided fields
                let mut written = vec![false; nfields];
                for (fname, fexpr) in fields {
                    if let Some((idx, _)) = layout
                        .fields
                        .iter()
                        .enumerate()
                        .find(|(_, f)| f.name == *fname)
                    {
                        let mut temps = Vec::new();
                        let fv = self.lower_expr_borrowed(fexpr, &mut temps)?;
                        if self.terminated {
                            return Ok(());
                        }
                        self.flush_temps(&temps);
                        let dp = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = getelementptr inbounds i64, ptr {}, i64 {}\n  store i64 {}, ptr {}, align 8, !tbaa !10\n",
                            dp, fields_ptr, idx, fv, dp
                        ));
                        written[idx] = true;
                    }
                }
                for (idx, w) in written.into_iter().enumerate() {
                    if !w {
                        let dp = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = getelementptr inbounds i64, ptr {}, i64 {}\n  store i64 0, ptr {}, align 8, !tbaa !10\n",
                            dp, fields_ptr, idx, dp
                        ));
                    }
                }
                Ok(())
            }
            ExprKind::Call { callee, args }
                if matches!(&callee.kind, ExprKind::Ident(fname) if self.sret_pod_fns.get(fname).is_some_and(|l| l.tag == layout.tag && l.fields.len() == nfields)) =>
            {
                let ExprKind::Ident(fname) = &callee.kind else {
                    unreachable!()
                };
                let _ = self.emit_direct_call_common(fname, args, DirectCallMode::Sret(fields_ptr))?;
                Ok(())
            }
            ExprKind::Index { target, index }
                if self
                    .flat_pod_record_list_info(&self.infer_expr_type(target))
                    .is_some_and(|l| l.tag == layout.tag && l.fields.len() == nfields) =>
            {
                let mut ttemps = Vec::new();
                let t = self.lower_expr_borrowed(target, &mut ttemps)?;
                if self.terminated {
                    return Ok(());
                }
                self.temp_rc_scopes.push(ttemps);
                let mut itemps = Vec::new();
                let i = self.lower_expr_borrowed(index, &mut itemps)?;
                let ttemps = self.temp_rc_scopes.pop().unwrap();
                if self.terminated {
                    return Ok(());
                }
                let is_safe = self.proved_safe_indices.contains(&expr.span.start);
                self.emit_flat_pod_load_to_fields_ptr(&t, &i, fields_ptr, nfields, is_safe);
                self.flush_temps(&itemps);
                self.flush_temps(&ttemps);
                Ok(())
            }
            _ => {
                let mut temps = Vec::new();
                let v = self.lower_expr_borrowed(expr, &mut temps)?;
                if self.terminated {
                    return Ok(());
                }
                let ok_l = self.fresh_lbl("cpod_ok");
                let nil_l = self.fresh_lbl("cpod_nil");
                let end_l = self.fresh_lbl("cpod_end");
                let nz = self.fresh_tmp();
                let obj_p = self.fresh_tmp();
                let src_f = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = icmp ne i64 {}, 0\n  br i1 {}, label %{}, label %{}\n{}:\n  {} = inttoptr i64 {} to ptr\n  {} = getelementptr inbounds i8, ptr {}, i64 40\n",
                    nz, v, nz, ok_l, nil_l, ok_l, obj_p, v, src_f, obj_p
                ));
                for fi in 0..nfields {
                    let sp = self.fresh_tmp();
                    let fv = self.fresh_tmp();
                    let dp = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = getelementptr inbounds i64, ptr {}, i64 {}\n  {} = load i64, ptr {}, align 8, !tbaa !10\n  {} = getelementptr inbounds i64, ptr {}, i64 {}\n  store i64 {}, ptr {}, align 8, !tbaa !10\n",
                        sp, src_f, fi, fv, sp, dp, fields_ptr, fi, fv, dp
                    ));
                }
                self.code.push_str(&format!("  br label %{}\n{}:\n", end_l, nil_l));
                for fi in 0..nfields {
                    let dp = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = getelementptr inbounds i64, ptr {}, i64 {}\n  store i64 0, ptr {}, align 8, !tbaa !10\n",
                        dp, fields_ptr, fi, dp
                    ));
                }
                self.code.push_str(&format!("  br label %{}\n{}:\n", end_l, end_l));
                self.flush_temps(&temps);
                Ok(())
            }
        }
    }

    /// Evaluates an `Option[Scalar]` expression into unboxed `(is_some: i1, payload: i64)` with
    /// ZERO heap allocation for `None`, `Some(x)`, and `__opt_unboxed` calls.
    fn emit_eval_opt_scalar(&mut self, expr: &Expr) -> Result<(String, String), String> {
        match &expr.kind {
            ExprKind::Ident(s) if s == "None" => Ok(("false".into(), "0".into())),
            ExprKind::Call { callee, args }
                if matches!(&callee.kind, ExprKind::Ident(s) if s == "Some") && args.len() == 1 =>
            {
                let mut temps = Vec::new();
                let v = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                if !self.terminated {
                    self.flush_temps(&temps);
                }
                Ok(("true".into(), v))
            }
            ExprKind::Call { callee, args }
                if matches!(&callee.kind, ExprKind::Ident(fname) if self.opt_unboxed_fns.contains(fname)) =>
            {
                let ExprKind::Ident(fname) = &callee.kind else {
                    unreachable!()
                };
                let opt = self.emit_direct_call_common(fname, args, DirectCallMode::OptUnboxed)?;
                if self.terminated {
                    return Ok(("false".into(), "0".into()));
                }
                let is_some = self.fresh_tmp();
                let payload = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = extractvalue {{ i1, i64 }} {}, 0\n  {} = extractvalue {{ i1, i64 }} {}, 1\n",
                    is_some, opt, payload, opt
                ));
                Ok((is_some, payload))
            }
            _ => {
                let mut temps = Vec::new();
                let obj = self.lower_expr_borrowed(expr, &mut temps)?;
                if self.terminated {
                    return Ok(("false".into(), "0".into()));
                }
                self.slot_id += 1;
                let tslot = format!("%uopt_t_{}", self.slot_id);
                let vslot = format!("%uopt_v_{}", self.slot_id);
                self.entry_allocas.push_str(&format!(
                    "  {} = alloca i1\n  {} = alloca i64\n",
                    tslot, vslot
                ));
                let chk_l = self.fresh_lbl("uopt_chk");
                let some_l = self.fresh_lbl("uopt_some");
                let none_l = self.fresh_lbl("uopt_none");
                let end_l = self.fresh_lbl("uopt_end");
                let nz = self.fresh_tmp();
                let tag = self.fresh_tmp();
                let is_s = self.fresh_tmp();
                let pv = self.fresh_tmp();
                let out_t = self.fresh_tmp();
                let out_v = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = icmp ne i64 {}, 0\n  br i1 {}, label %{}, label %{}\n{}:\n  {} = call i64 @taut_rc_get_tag(i64 {})\n  {} = icmp eq i64 {}, {}\n  br i1 {}, label %{}, label %{}\n{}:\n  {} = call i64 @__tn_slot_get(i64 {}, i64 0)\n  store i1 true, ptr {}\n  store i64 {}, ptr {}\n  br label %{}\n{}:\n  store i1 false, ptr {}\n  store i64 0, ptr {}\n  br label %{}\n{}:\n  {} = load i1, ptr {}\n  {} = load i64, ptr {}\n",
                    nz, obj, nz, chk_l, none_l,
                    chk_l, tag, obj, is_s, tag, TAG_SOME, is_s, some_l, none_l,
                    some_l, pv, obj, tslot, pv, vslot, end_l,
                    none_l, tslot, vslot, end_l,
                    end_l, out_t, tslot, out_v, vslot
                ));
                self.flush_temps(&temps);
                Ok((out_t, out_v))
            }
        }
    }

    fn emit_direct_call_common(
        &mut self,
        fname: &str,
        args: &[CallArg],
        mode: DirectCallMode<'_>,
    ) -> Result<String, String> {
        let meta = self.fn_metas.get(fname).cloned();
        let mut avals = Vec::new();
        let mut writebacks: Vec<(String, String)> = Vec::new();
        let mut field_writebacks: Vec<(String, usize, String)> = Vec::new();
        if let DirectCallMode::Sret(out_ptr) = mode {
            avals.push(format!("ptr {}", out_ptr));
        }
        let tscope = self.temp_rc_scopes.len();
        self.temp_rc_scopes.push(Vec::new());
        for (idx, a) in args.iter().enumerate() {
            let is_inout = meta
                .as_ref()
                .and_then(|m| m.params_inout.get(idx).copied())
                .unwrap_or(false);
            let pty = meta.as_ref().and_then(|m| m.param_tys.get(idx));
            if is_inout {
                match &a.value.kind {
                    ExprKind::Ident(vn) => {
                        let cur = self.load_ident_val(vn)?;
                        self.slot_id += 1;
                        let tmp_slot = format!("%io_{}_{}", self.slot_id, idx);
                        self.entry_allocas
                            .push_str(&format!("  {} = alloca i64\n", tmp_slot));
                        let addr_i = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  store i64 {}, ptr {}\n  {} = ptrtoint ptr {} to i64\n",
                            cur, tmp_slot, addr_i, tmp_slot
                        ));
                        avals.push(format!("i64 {}", addr_i));
                        writebacks.push((vn.clone(), tmp_slot));
                    }
                    ExprKind::Field { target: obj, field }
                        if matches!(&obj.kind, ExprKind::Ident(_)) =>
                    {
                        let ExprKind::Ident(vn) = &obj.kind else {
                            unreachable!()
                        };
                        let (fidx, _) = self.resolve_field_layout(obj, field)?;
                        let cur_obj = self.load_ident_val(vn)?;
                        let uniq_obj = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = call i64 @__tn_rc_ensure_unique(i64 {})\n",
                            uniq_obj, cur_obj
                        ));
                        let vslot = self.var_ptrs[vn].clone();
                        if self.inout_vars.contains(vn) {
                            let ai = self.fresh_tmp();
                            let ap = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = load i64, ptr {}\n  {} = inttoptr i64 {} to ptr\n  store i64 {}, ptr {}\n",
                                ai, vslot, ap, ai, uniq_obj, ap
                            ));
                        } else {
                            self.code.push_str(&format!(
                                "  store i64 {}, ptr {}\n",
                                uniq_obj, vslot
                            ));
                        }
                        let cur_fv = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = call i64 @__tn_slot_get(i64 {}, i64 {})\n",
                            cur_fv, uniq_obj, fidx
                        ));
                        self.slot_id += 1;
                        let tmp_slot = format!("%iof_{}_{}", self.slot_id, idx);
                        self.entry_allocas
                            .push_str(&format!("  {} = alloca i64\n", tmp_slot));
                        let addr_i = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  store i64 {}, ptr {}\n  {} = ptrtoint ptr {} to i64\n",
                            cur_fv, tmp_slot, addr_i, tmp_slot
                        ));
                        avals.push(format!("i64 {}", addr_i));
                        field_writebacks.push((uniq_obj, fidx, tmp_slot));
                    }
                    _ => {
                        self.temp_rc_scopes.pop();
                        return Err("inout arg must be variable or record field".into());
                    }
                }
            } else if matches!(&a.value.kind, ExprKind::List(es) if es.is_empty()) && pty.is_some()
            {
                let lv = self.lower_expr_owned(&a.value, pty)?;
                if self.terminated {
                    self.temp_rc_scopes.pop();
                    return Ok("0".into());
                }
                self.temp_rc_scopes[tscope].push(lv.clone());
                avals.push(format!("i64 {}", lv));
            } else {
                let mut atemps = Vec::new();
                let av = self.lower_expr_borrowed(&a.value, &mut atemps)?;
                if self.terminated {
                    self.temp_rc_scopes.pop();
                    return Ok("0".into());
                }
                self.temp_rc_scopes[tscope].extend(atemps);
                avals.push(format!("i64 {}", av));
            }
        }
        let temps = self.temp_rc_scopes.pop().unwrap();
        let ret_tmp = match mode {
            DirectCallMode::Sret(_) => {
                self.code.push_str(&format!(
                    "  call void @{}({})\n",
                    llvm_sret_symbol(fname),
                    avals.join(", ")
                ));
                "0".into()
            }
            DirectCallMode::OptUnboxed => {
                let res = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = call {{ i1, i64 }} @{}({})\n",
                    res,
                    llvm_opt_unboxed_symbol(fname),
                    avals.join(", ")
                ));
                res
            }
        };
        self.flush_temps(&temps);
        for (vn, tmp_slot) in writebacks {
            let updated = self.fresh_tmp();
            let vslot = self.var_ptrs[&vn].clone();
            self.code
                .push_str(&format!("  {} = load i64, ptr {}\n", updated, tmp_slot));
            if self.inout_vars.contains(&vn) {
                let ai = self.fresh_tmp();
                let ap = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = load i64, ptr {}\n  {} = inttoptr i64 {} to ptr\n  store i64 {}, ptr {}\n",
                    ai, vslot, ap, ai, updated, ap
                ));
            } else {
                self.code
                    .push_str(&format!("  store i64 {}, ptr {}\n", updated, vslot));
            }
        }
        for (uniq_obj, fidx, tmp_slot) in field_writebacks {
            let updated = self.fresh_tmp();
            self.code.push_str(&format!(
                "  {} = load i64, ptr {}\n  call void @__tn_slot_set_prim(i64 {}, i64 {}, i64 {})\n",
                updated, tmp_slot, uniq_obj, fidx, updated
            ));
        }
        Ok(ret_tmp)
    }

    fn simd_elem_info(&self, ty: &TypeExpr) -> Option<(&'static str, usize, i64)> {
        match resolve_alias_ty(ty, self.alias_bases) {
            TypeExpr::Named { name, .. } => match name.as_str() {
                "Float64x4" => Some(("<4 x double>", 32, 18)),
                "Int64x4" => Some(("<4 x i64>", 32, 18)),
                "Float32x4" => Some(("<4 x float>", 16, 17)),
                "Float16x8" => Some(("<8 x half>", 16, 17)),
                "Int32x4" => Some(("<4 x i32>", 16, 17)),
                "UInt8x16" => Some(("<16 x i8>", 16, 17)),
                _ => None,
            },
            _ => None,
        }
    }

    /// Evaluates a SIMD vector expression directly into an LLVM vector SSA register (`<4 x double>`, etc.)
    /// without intermediate heap boxing:
    /// - `a[j]` on a flat `List[SimdVec]` emits a direct contiguous vector `load` (`!tbaa !10`)!
    /// - `simd_*_new(...)` / `simd_*_splat(...)` constructs the vector directly in registers!
    fn lower_simd_vec_reg(
        &mut self,
        expr: &Expr,
        vec_ty: &str,
        elem_bytes: usize,
        temps: &mut Vec<String>,
    ) -> Result<String, String> {
        // Fast path 1: contiguous unboxed vector load from flat `List[SimdVec]`
        if let ExprKind::Index { target, index } = &expr.kind {
            let tty = self.infer_expr_type(target);
            if let Some((f_vty, f_bytes, _)) = self.flat_simd_list_info(&tty) {
                if f_vty == vec_ty && f_bytes == elem_bytes {
                    let t = self.lower_expr_borrowed(target, temps)?;
                    let idx = self.lower_expr_borrowed(index, temps)?;
                    let is_safe = self.proved_safe_indices.contains(&expr.span.start);
                    if is_safe {
                        let base = self.fresh_tmp();
                        let data = self.fresh_tmp();
                        let ep = self.fresh_tmp();
                        let v = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = inttoptr i64 {} to ptr\n  {} = getelementptr inbounds i8, ptr {}, i64 40\n  {} = getelementptr inbounds {}, ptr {}, i64 {}\n  {} = load {}, ptr {}, align 8, !tbaa !10\n",
                            base, t, data, base, ep, vec_ty, data, idx, v, vec_ty, ep
                        ));
                        return Ok(v);
                    } else {
                        let res_slot = format!("%fsimd_{}", { self.slot_id += 1; self.slot_id });
                        self.entry_allocas
                            .push_str(&format!("  {} = alloca {}, align 8\n", res_slot, vec_ty));
                        let ok_l = self.fresh_lbl("fsimd_ok");
                        let oob_l = self.fresh_lbl("fsimd_oob");
                        let end_l = self.fresh_lbl("fsimd_end");
                        let nz = self.fresh_tmp();
                        let base = self.fresh_tmp();
                        let lp = self.fresh_tmp();
                        let len_v = self.fresh_tmp();
                        let in_b = self.fresh_tmp();
                        let ok_all = self.fresh_tmp();
                        let data = self.fresh_tmp();
                        let ep = self.fresh_tmp();
                        let lv = self.fresh_tmp();
                        let out = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = icmp ne i64 {}, 0\n  br i1 {}, label %{}_chk, label %{}\n{}_chk:\n  {} = inttoptr i64 {} to ptr\n  {} = getelementptr inbounds i8, ptr {}, i64 16\n  {} = load i64, ptr {}, align 8, !tbaa !8\n  {} = icmp ult i64 {}, {}\n  {} = and i1 {}, {}\n  br i1 {}, label %{}, label %{}\n{}:\n  {} = getelementptr inbounds i8, ptr {}, i64 40\n  {} = getelementptr inbounds {}, ptr {}, i64 {}\n  {} = load {}, ptr {}, align 8, !tbaa !10\n  store {} {}, ptr {}, align 8\n  br label %{}\n{}:\n  store {} zeroinitializer, ptr {}, align 8\n  br label %{}\n{}:\n  {} = load {}, ptr {}, align 8\n",
                            nz, t, nz, ok_l, oob_l,
                            ok_l, base, t, lp, base, len_v, lp, in_b, idx, len_v, ok_all, nz, in_b, ok_all, ok_l, oob_l,
                            ok_l, data, base, ep, vec_ty, data, idx, lv, vec_ty, ep, vec_ty, lv, res_slot, end_l,
                            oob_l, vec_ty, res_slot, end_l,
                            end_l, out, vec_ty, res_slot
                        ));
                        return Ok(out);
                    }
                }
            }
        }
        // Fast path 2: construct SIMD vector directly in registers (zero heap allocation!)
        if let ExprKind::Call { callee, args } = &expr.kind {
            if let ExprKind::Ident(fname) = &callee.kind {
                match (fname.as_str(), vec_ty) {
                    ("simd_f64x4_new", "<4 x double>") if args.len() == 4 => {
                        let mut ds = Vec::new();
                        for a in args {
                            let raw = self.lower_expr_borrowed(&a.value, temps)?;
                            let d = self.fresh_tmp();
                            self.code.push_str(&format!("  {} = bitcast i64 {} to double\n", d, raw));
                            ds.push(d);
                        }
                        let v0 = self.fresh_tmp();
                        let v1 = self.fresh_tmp();
                        let v2 = self.fresh_tmp();
                        let v3 = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = insertelement <4 x double> undef, double {}, i32 0\n  {} = insertelement <4 x double> {}, double {}, i32 1\n  {} = insertelement <4 x double> {}, double {}, i32 2\n  {} = insertelement <4 x double> {}, double {}, i32 3\n",
                            v0, ds[0], v1, v0, ds[1], v2, v1, ds[2], v3, v2, ds[3]
                        ));
                        return Ok(v3);
                    }
                    ("simd_f64x4_splat", "<4 x double>") if args.len() == 1 => {
                        let raw = self.lower_expr_borrowed(&args[0].value, temps)?;
                        let d = self.fresh_tmp();
                        let v0 = self.fresh_tmp();
                        let vs = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = bitcast i64 {} to double\n  {} = insertelement <4 x double> undef, double {}, i32 0\n  {} = shufflevector <4 x double> {}, <4 x double> undef, <4 x i32> zeroinitializer\n",
                            d, raw, v0, d, vs, v0
                        ));
                        return Ok(vs);
                    }
                    ("simd_f32x4_new", "<4 x float>") if args.len() == 4 => {
                        let mut fs = Vec::new();
                        for a in args {
                            let raw = self.lower_expr_borrowed(&a.value, temps)?;
                            let t = self.fresh_tmp();
                            let f = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = trunc i64 {} to i32\n  {} = bitcast i32 {} to float\n",
                                t, raw, f, t
                            ));
                            fs.push(f);
                        }
                        let v0 = self.fresh_tmp();
                        let v1 = self.fresh_tmp();
                        let v2 = self.fresh_tmp();
                        let v3 = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = insertelement <4 x float> undef, float {}, i32 0\n  {} = insertelement <4 x float> {}, float {}, i32 1\n  {} = insertelement <4 x float> {}, float {}, i32 2\n  {} = insertelement <4 x float> {}, float {}, i32 3\n",
                            v0, fs[0], v1, v0, fs[1], v2, v1, fs[2], v3, v2, fs[3]
                        ));
                        return Ok(v3);
                    }
                    ("simd_f32x4_splat", "<4 x float>") if args.len() == 1 => {
                        let raw = self.lower_expr_borrowed(&args[0].value, temps)?;
                        let t = self.fresh_tmp();
                        let f = self.fresh_tmp();
                        let v0 = self.fresh_tmp();
                        let vs = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = trunc i64 {} to i32\n  {} = bitcast i32 {} to float\n  {} = insertelement <4 x float> undef, float {}, i32 0\n  {} = shufflevector <4 x float> {}, <4 x float> undef, <4 x i32> zeroinitializer\n",
                            t, raw, f, t, v0, f, vs, v0
                        ));
                        return Ok(vs);
                    }
                    ("simd_i64x4_new", "<4 x i64>") if args.len() == 4 => {
                        let mut vs = Vec::new();
                        for a in args {
                            vs.push(self.lower_expr_borrowed(&a.value, temps)?);
                        }
                        let v0 = self.fresh_tmp();
                        let v1 = self.fresh_tmp();
                        let v2 = self.fresh_tmp();
                        let v3 = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = insertelement <4 x i64> undef, i64 {}, i32 0\n  {} = insertelement <4 x i64> {}, i64 {}, i32 1\n  {} = insertelement <4 x i64> {}, i64 {}, i32 2\n  {} = insertelement <4 x i64> {}, i64 {}, i32 3\n",
                            v0, vs[0], v1, v0, vs[1], v2, v1, vs[2], v3, v2, vs[3]
                        ));
                        return Ok(v3);
                    }
                    ("simd_i64x4_splat", "<4 x i64>") if args.len() == 1 => {
                        let raw = self.lower_expr_borrowed(&args[0].value, temps)?;
                        let v0 = self.fresh_tmp();
                        let vs = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = insertelement <4 x i64> undef, i64 {}, i32 0\n  {} = shufflevector <4 x i64> {}, <4 x i64> undef, <4 x i32> zeroinitializer\n",
                            v0, raw, vs, v0
                        ));
                        return Ok(vs);
                    }
                    ("simd_i32x4_new", "<4 x i32>") if args.len() == 4 => {
                        let mut vs = Vec::new();
                        for a in args {
                            let raw = self.lower_expr_borrowed(&a.value, temps)?;
                            let t = self.fresh_tmp();
                            self.code.push_str(&format!("  {} = trunc i64 {} to i32\n", t, raw));
                            vs.push(t);
                        }
                        let v0 = self.fresh_tmp();
                        let v1 = self.fresh_tmp();
                        let v2 = self.fresh_tmp();
                        let v3 = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = insertelement <4 x i32> undef, i32 {}, i32 0\n  {} = insertelement <4 x i32> {}, i32 {}, i32 1\n  {} = insertelement <4 x i32> {}, i32 {}, i32 2\n  {} = insertelement <4 x i32> {}, i32 {}, i32 3\n",
                            v0, vs[0], v1, v0, vs[1], v2, v1, vs[2], v3, v2, vs[3]
                        ));
                        return Ok(v3);
                    }
                    ("simd_i32x4_splat", "<4 x i32>") if args.len() == 1 => {
                        let raw = self.lower_expr_borrowed(&args[0].value, temps)?;
                        let t = self.fresh_tmp();
                        let v0 = self.fresh_tmp();
                        let vs = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = trunc i64 {} to i32\n  {} = insertelement <4 x i32> undef, i32 {}, i32 0\n  {} = shufflevector <4 x i32> {}, <4 x i32> undef, <4 x i32> zeroinitializer\n",
                            t, raw, v0, t, vs, v0
                        ));
                        return Ok(vs);
                    }
                    ("simd_u8x16_splat", "<16 x i8>") if args.len() == 1 => {
                        let raw = self.lower_expr_borrowed(&args[0].value, temps)?;
                        let t = self.fresh_tmp();
                        let v0 = self.fresh_tmp();
                        let vs = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = trunc i64 {} to i8\n  {} = insertelement <16 x i8> undef, i8 {}, i32 0\n  {} = shufflevector <16 x i8> {}, <16 x i8> undef, <16 x i32> zeroinitializer\n",
                            t, raw, v0, t, vs, v0
                        ));
                        return Ok(vs);
                    }
                    _ => {}
                }
            }
        }
        // Fallback: load vector from boxed SIMD handle
        let vh = self.lower_expr_borrowed(expr, temps)?;
        let di = self.fresh_tmp();
        let dp = self.fresh_tmp();
        let v = self.fresh_tmp();
        self.code.push_str(&format!(
            "  {} = call i64 @__tn_cstruct_data_ptr(i64 {})\n  {} = inttoptr i64 {} to ptr\n  {} = load {}, ptr {}, align 8\n",
            di, vh, dp, di, v, vec_ty, dp
        ));
        Ok(v)
    }

    /// Native LLVM SIMD Vector IR emitter (`<4 x float>`, `<4 x double>`, `<4 x i32>`, `<4 x i64>`, `<16 x i8>`).
    fn try_emit_simd_builtin(
        &mut self,
        fname: &str,
        args: &[CallArg],
        expected_ty: Option<&TypeExpr>,
    ) -> Result<Option<String>, String> {
        if !fname.starts_with("simd_") {
            return Ok(None);
        }
        let mut temps = Vec::new();
        let alloc_vec = |cg: &mut Self, bytes: usize| -> (String, String) {
            let obj = cg.fresh_tmp();
            let di = cg.fresh_tmp();
            let dp = cg.fresh_tmp();
            cg.code.push_str(&format!(
                "  {} = call i64 @taut_cstruct_alloc(i64 {})\n  {} = call i64 @__tn_cstruct_data_ptr(i64 {})\n  {} = inttoptr i64 {} to ptr\n",
                obj, bytes, di, obj, dp, di
            ));
            (obj, dp)
        };
        let load_vec = |cg: &mut Self, h: &str, vty: &str| -> String {
            let di = cg.fresh_tmp();
            let dp = cg.fresh_tmp();
            let v = cg.fresh_tmp();
            cg.code.push_str(&format!(
                "  {} = call i64 @__tn_cstruct_data_ptr(i64 {})\n  {} = inttoptr i64 {} to ptr\n  {} = load {}, ptr {}, align 8\n",
                di, h, dp, di, v, vty, dp
            ));
            v
        };

        let out = match fname {
            "simd_f32x4_new" if args.len() == 4 => {
                let mut fs = Vec::new();
                for a in args {
                    let raw = self.lower_expr_borrowed(&a.value, &mut temps)?;
                    let t = self.fresh_tmp();
                    let f = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = trunc i64 {} to i32\n  {} = bitcast i32 {} to float\n",
                        t, raw, f, t
                    ));
                    fs.push(f);
                }
                let (obj, dp) = alloc_vec(self, 16);
                let v0 = self.fresh_tmp();
                let v1 = self.fresh_tmp();
                let v2 = self.fresh_tmp();
                let v3 = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = insertelement <4 x float> undef, float {}, i32 0\n  {} = insertelement <4 x float> {}, float {}, i32 1\n  {} = insertelement <4 x float> {}, float {}, i32 2\n  {} = insertelement <4 x float> {}, float {}, i32 3\n  store <4 x float> {}, ptr {}, align 8\n",
                    v0, fs[0], v1, v0, fs[1], v2, v1, fs[2], v3, v2, fs[3], v3, dp
                ));
                obj
            }
            "simd_f32x4_splat" if args.len() == 1 => {
                let raw = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                let t = self.fresh_tmp();
                let f = self.fresh_tmp();
                let v0 = self.fresh_tmp();
                let vs = self.fresh_tmp();
                let (obj, dp) = alloc_vec(self, 16);
                self.code.push_str(&format!(
                    "  {} = trunc i64 {} to i32\n  {} = bitcast i32 {} to float\n  {} = insertelement <4 x float> undef, float {}, i32 0\n  {} = shufflevector <4 x float> {}, <4 x float> undef, <4 x i32> zeroinitializer\n  store <4 x float> {}, ptr {}, align 8\n",
                    t, raw, f, t, v0, f, vs, v0, vs, dp
                ));
                obj
            }
            "simd_f32x4_lane" if args.len() == 2 => {
                let v = self.lower_simd_vec_reg(&args[0].value, "<4 x float>", 16, &mut temps)?;
                let idx = self.lower_expr_borrowed(&args[1].value, &mut temps)?;
                let i32x = self.fresh_tmp();
                let f = self.fresh_tmp();
                let b = self.fresh_tmp();
                let z = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = trunc i64 {} to i32\n  {} = extractelement <4 x float> {}, i32 {}\n  {} = bitcast float {} to i32\n  {} = zext i32 {} to i64\n",
                    i32x, idx, f, v, i32x, b, f, z, b
                ));
                z
            }
            "simd_f32x4_binop" if args.len() == 3 => {
                let va = self.lower_simd_vec_reg(&args[0].value, "<4 x float>", 16, &mut temps)?;
                let vb = self.lower_simd_vec_reg(&args[1].value, "<4 x float>", 16, &mut temps)?;
                let (obj, dp) = alloc_vec(self, 16);
                let op_const = match &args[2].value.kind {
                    ExprKind::Int(n) => Some(*n),
                    _ => None,
                };
                let res = self.fresh_tmp();
                match op_const {
                    Some(0) => self.code.push_str(&format!("  {} = fadd <4 x float> {}, {}\n", res, va, vb)),
                    Some(1) => self.code.push_str(&format!("  {} = fsub <4 x float> {}, {}\n", res, va, vb)),
                    Some(2) => self.code.push_str(&format!("  {} = fmul <4 x float> {}, {}\n", res, va, vb)),
                    Some(3) => self.code.push_str(&format!("  {} = fdiv <4 x float> {}, {}\n", res, va, vb)),
                    Some(4) => self.code.push_str(&format!("  {} = call <4 x float> @llvm.minnum.v4f32(<4 x float> {}, <4 x float> {})\n", res, va, vb)),
                    Some(_) => self.code.push_str(&format!("  {} = call <4 x float> @llvm.maxnum.v4f32(<4 x float> {}, <4 x float> {})\n", res, va, vb)),
                    None => {
                        let opv = self.lower_expr_borrowed(&args[2].value, &mut temps)?;
                        let r0 = self.fresh_tmp();
                        let r1 = self.fresh_tmp();
                        let r2 = self.fresh_tmp();
                        let r3 = self.fresh_tmp();
                        let r4 = self.fresh_tmp();
                        let r5 = self.fresh_tmp();
                        let c0 = self.fresh_tmp();
                        let c1 = self.fresh_tmp();
                        let c2 = self.fresh_tmp();
                        let c3 = self.fresh_tmp();
                        let c4 = self.fresh_tmp();
                        let s1 = self.fresh_tmp();
                        let s2 = self.fresh_tmp();
                        let s3 = self.fresh_tmp();
                        let s4 = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = fadd <4 x float> {}, {}\n  {} = fsub <4 x float> {}, {}\n  {} = fmul <4 x float> {}, {}\n  {} = fdiv <4 x float> {}, {}\n  {} = call <4 x float> @llvm.minnum.v4f32(<4 x float> {}, <4 x float> {})\n  {} = call <4 x float> @llvm.maxnum.v4f32(<4 x float> {}, <4 x float> {})\n  {} = icmp eq i64 {}, 0\n  {} = icmp eq i64 {}, 1\n  {} = icmp eq i64 {}, 2\n  {} = icmp eq i64 {}, 3\n  {} = icmp eq i64 {}, 4\n  {} = select i1 {}, <4 x float> {}, <4 x float> {}\n  {} = select i1 {}, <4 x float> {}, <4 x float> {}\n  {} = select i1 {}, <4 x float> {}, <4 x float> {}\n  {} = select i1 {}, <4 x float> {}, <4 x float> {}\n  {} = select i1 {}, <4 x float> {}, <4 x float> {}\n",
                            r0, va, vb, r1, va, vb, r2, va, vb, r3, va, vb, r4, va, vb, r5, va, vb,
                            c0, opv, c1, opv, c2, opv, c3, opv, c4, opv,
                            s1, c4, r4, r5, s2, c3, r3, s1, s3, c2, r2, s2, s4, c1, r1, s3, res, c0, r0, s4
                        ));
                    }
                }
                self.code.push_str(&format!("  store <4 x float> {}, ptr {}, align 8\n", res, dp));
                obj
            }
            "simd_f32x4_fma" if args.len() == 3 => {
                let va = self.lower_simd_vec_reg(&args[0].value, "<4 x float>", 16, &mut temps)?;
                let vb = self.lower_simd_vec_reg(&args[1].value, "<4 x float>", 16, &mut temps)?;
                let vc = self.lower_simd_vec_reg(&args[2].value, "<4 x float>", 16, &mut temps)?;
                let (obj, dp) = alloc_vec(self, 16);
                let res = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = call <4 x float> @llvm.fma.v4f32(<4 x float> {}, <4 x float> {}, <4 x float> {})\n  store <4 x float> {}, ptr {}, align 8\n",
                    res, va, vb, vc, res, dp
                ));
                obj
            }
            "simd_f32x4_reduce_sum" if args.len() == 1 => {
                let v = self.lower_simd_vec_reg(&args[0].value, "<4 x float>", 16, &mut temps)?;
                let sum = self.fresh_tmp();
                let b = self.fresh_tmp();
                let z = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = call float @llvm.vector.reduce.fadd.v4f32(float -0.0, <4 x float> {})\n  {} = bitcast float {} to i32\n  {} = zext i32 {} to i64\n",
                    sum, v, b, sum, z, b
                ));
                z
            }
            "simd_f32x4_dot" if args.len() == 2 => {
                let va = self.lower_simd_vec_reg(&args[0].value, "<4 x float>", 16, &mut temps)?;
                let vb = self.lower_simd_vec_reg(&args[1].value, "<4 x float>", 16, &mut temps)?;
                let prod = self.fresh_tmp();
                let lo = self.fresh_tmp();
                let hi = self.fresh_tmp();
                let p2 = self.fresh_tmp();
                let e0 = self.fresh_tmp();
                let e1 = self.fresh_tmp();
                let sum = self.fresh_tmp();
                let b = self.fresh_tmp();
                let z = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = fmul <4 x float> {}, {}\n  {} = shufflevector <4 x float> {}, <4 x float> poison, <2 x i32> <i32 0, i32 1>\n  {} = shufflevector <4 x float> {}, <4 x float> poison, <2 x i32> <i32 2, i32 3>\n  {} = fadd <2 x float> {}, {}\n  {} = extractelement <2 x float> {}, i32 0\n  {} = extractelement <2 x float> {}, i32 1\n  {} = fadd float {}, {}\n  {} = bitcast float {} to i32\n  {} = zext i32 {} to i64\n",
                    prod, va, vb, lo, prod, hi, prod, p2, lo, hi, e0, p2, e1, p2, sum, e0, e1, b, sum, z, b
                ));
                z
            }
            "simd_f64x4_new" if args.len() == 4 => {
                let mut ds = Vec::new();
                for a in args {
                    let raw = self.lower_expr_borrowed(&a.value, &mut temps)?;
                    let d = self.fresh_tmp();
                    self.code.push_str(&format!("  {} = bitcast i64 {} to double\n", d, raw));
                    ds.push(d);
                }
                let (obj, dp) = alloc_vec(self, 32);
                let v0 = self.fresh_tmp();
                let v1 = self.fresh_tmp();
                let v2 = self.fresh_tmp();
                let v3 = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = insertelement <4 x double> undef, double {}, i32 0\n  {} = insertelement <4 x double> {}, double {}, i32 1\n  {} = insertelement <4 x double> {}, double {}, i32 2\n  {} = insertelement <4 x double> {}, double {}, i32 3\n  store <4 x double> {}, ptr {}, align 8\n",
                    v0, ds[0], v1, v0, ds[1], v2, v1, ds[2], v3, v2, ds[3], v3, dp
                ));
                obj
            }
            "simd_f64x4_splat" if args.len() == 1 => {
                let raw = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                let d = self.fresh_tmp();
                let v0 = self.fresh_tmp();
                let vs = self.fresh_tmp();
                let (obj, dp) = alloc_vec(self, 32);
                self.code.push_str(&format!(
                    "  {} = bitcast i64 {} to double\n  {} = insertelement <4 x double> undef, double {}, i32 0\n  {} = shufflevector <4 x double> {}, <4 x double> undef, <4 x i32> zeroinitializer\n  store <4 x double> {}, ptr {}, align 8\n",
                    d, raw, v0, d, vs, v0, vs, dp
                ));
                obj
            }
            "simd_f64x4_lane" if args.len() == 2 => {
                let v = self.lower_simd_vec_reg(&args[0].value, "<4 x double>", 32, &mut temps)?;
                let idx = self.lower_expr_borrowed(&args[1].value, &mut temps)?;
                let i32x = self.fresh_tmp();
                let d = self.fresh_tmp();
                let b = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = trunc i64 {} to i32\n  {} = extractelement <4 x double> {}, i32 {}\n  {} = bitcast double {} to i64\n",
                    i32x, idx, d, v, i32x, b, d
                ));
                b
            }
            "simd_f64x4_binop" if args.len() == 3 => {
                let va = self.lower_simd_vec_reg(&args[0].value, "<4 x double>", 32, &mut temps)?;
                let vb = self.lower_simd_vec_reg(&args[1].value, "<4 x double>", 32, &mut temps)?;
                let (obj, dp) = alloc_vec(self, 32);
                let op_const = match &args[2].value.kind {
                    ExprKind::Int(n) => Some(*n),
                    _ => None,
                };
                let res = self.fresh_tmp();
                match op_const {
                    Some(0) => self.code.push_str(&format!("  {} = fadd <4 x double> {}, {}\n", res, va, vb)),
                    Some(1) => self.code.push_str(&format!("  {} = fsub <4 x double> {}, {}\n", res, va, vb)),
                    Some(2) => self.code.push_str(&format!("  {} = fmul <4 x double> {}, {}\n", res, va, vb)),
                    Some(3) => self.code.push_str(&format!("  {} = fdiv <4 x double> {}, {}\n", res, va, vb)),
                    Some(4) => self.code.push_str(&format!("  {} = call <4 x double> @llvm.minnum.v4f64(<4 x double> {}, <4 x double> {})\n", res, va, vb)),
                    Some(_) => self.code.push_str(&format!("  {} = call <4 x double> @llvm.maxnum.v4f64(<4 x double> {}, <4 x double> {})\n", res, va, vb)),
                    None => {
                        let opv = self.lower_expr_borrowed(&args[2].value, &mut temps)?;
                        let r0 = self.fresh_tmp();
                        let r1 = self.fresh_tmp();
                        let r2 = self.fresh_tmp();
                        let r3 = self.fresh_tmp();
                        let r4 = self.fresh_tmp();
                        let r5 = self.fresh_tmp();
                        let c0 = self.fresh_tmp();
                        let c1 = self.fresh_tmp();
                        let c2 = self.fresh_tmp();
                        let c3 = self.fresh_tmp();
                        let c4 = self.fresh_tmp();
                        let s1 = self.fresh_tmp();
                        let s2 = self.fresh_tmp();
                        let s3 = self.fresh_tmp();
                        let s4 = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = fadd <4 x double> {}, {}\n  {} = fsub <4 x double> {}, {}\n  {} = fmul <4 x double> {}, {}\n  {} = fdiv <4 x double> {}, {}\n  {} = call <4 x double> @llvm.minnum.v4f64(<4 x double> {}, <4 x double> {})\n  {} = call <4 x double> @llvm.maxnum.v4f64(<4 x double> {}, <4 x double> {})\n  {} = icmp eq i64 {}, 0\n  {} = icmp eq i64 {}, 1\n  {} = icmp eq i64 {}, 2\n  {} = icmp eq i64 {}, 3\n  {} = icmp eq i64 {}, 4\n  {} = select i1 {}, <4 x double> {}, <4 x double> {}\n  {} = select i1 {}, <4 x double> {}, <4 x double> {}\n  {} = select i1 {}, <4 x double> {}, <4 x double> {}\n  {} = select i1 {}, <4 x double> {}, <4 x double> {}\n  {} = select i1 {}, <4 x double> {}, <4 x double> {}\n",
                            r0, va, vb, r1, va, vb, r2, va, vb, r3, va, vb, r4, va, vb, r5, va, vb,
                            c0, opv, c1, opv, c2, opv, c3, opv, c4, opv,
                            s1, c4, r4, r5, s2, c3, r3, s1, s3, c2, r2, s2, s4, c1, r1, s3, res, c0, r0, s4
                        ));
                    }
                }
                self.code.push_str(&format!("  store <4 x double> {}, ptr {}, align 8\n", res, dp));
                obj
            }
            "simd_f64x4_fma" if args.len() == 3 => {
                let va = self.lower_simd_vec_reg(&args[0].value, "<4 x double>", 32, &mut temps)?;
                let vb = self.lower_simd_vec_reg(&args[1].value, "<4 x double>", 32, &mut temps)?;
                let vc = self.lower_simd_vec_reg(&args[2].value, "<4 x double>", 32, &mut temps)?;
                let (obj, dp) = alloc_vec(self, 32);
                let res = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = call <4 x double> @llvm.fma.v4f64(<4 x double> {}, <4 x double> {}, <4 x double> {})\n  store <4 x double> {}, ptr {}, align 8\n",
                    res, va, vb, vc, res, dp
                ));
                obj
            }
            "simd_f64x4_reduce_sum" if args.len() == 1 => {
                let v = self.lower_simd_vec_reg(&args[0].value, "<4 x double>", 32, &mut temps)?;
                let sum = self.fresh_tmp();
                let b = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = call double @llvm.vector.reduce.fadd.v4f64(double -0.0, <4 x double> {})\n  {} = bitcast double {} to i64\n",
                    sum, v, b, sum
                ));
                b
            }
            "simd_f64x4_dot" if args.len() == 2 => {
                let va = self.lower_simd_vec_reg(&args[0].value, "<4 x double>", 32, &mut temps)?;
                let vb = self.lower_simd_vec_reg(&args[1].value, "<4 x double>", 32, &mut temps)?;
                let prod = self.fresh_tmp();
                let lo = self.fresh_tmp();
                let hi = self.fresh_tmp();
                let p2 = self.fresh_tmp();
                let e0 = self.fresh_tmp();
                let e1 = self.fresh_tmp();
                let sum = self.fresh_tmp();
                let b = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = fmul <4 x double> {}, {}\n  {} = shufflevector <4 x double> {}, <4 x double> poison, <2 x i32> <i32 0, i32 1>\n  {} = shufflevector <4 x double> {}, <4 x double> poison, <2 x i32> <i32 2, i32 3>\n  {} = fadd <2 x double> {}, {}\n  {} = extractelement <2 x double> {}, i32 0\n  {} = extractelement <2 x double> {}, i32 1\n  {} = fadd double {}, {}\n  {} = bitcast double {} to i64\n",
                    prod, va, vb, lo, prod, hi, prod, p2, lo, hi, e0, p2, e1, p2, sum, e0, e1, b, sum
                ));
                b
            }
            "simd_i32x4_new" if args.len() == 4 => {
                let mut vs = Vec::new();
                for a in args {
                    let raw = self.lower_expr_borrowed(&a.value, &mut temps)?;
                    let t = self.fresh_tmp();
                    self.code.push_str(&format!("  {} = trunc i64 {} to i32\n", t, raw));
                    vs.push(t);
                }
                let (obj, dp) = alloc_vec(self, 16);
                let v0 = self.fresh_tmp();
                let v1 = self.fresh_tmp();
                let v2 = self.fresh_tmp();
                let v3 = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = insertelement <4 x i32> undef, i32 {}, i32 0\n  {} = insertelement <4 x i32> {}, i32 {}, i32 1\n  {} = insertelement <4 x i32> {}, i32 {}, i32 2\n  {} = insertelement <4 x i32> {}, i32 {}, i32 3\n  store <4 x i32> {}, ptr {}, align 8\n",
                    v0, vs[0], v1, v0, vs[1], v2, v1, vs[2], v3, v2, vs[3], v3, dp
                ));
                obj
            }
            "simd_i32x4_splat" if args.len() == 1 => {
                let raw = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                let t = self.fresh_tmp();
                let v0 = self.fresh_tmp();
                let vs = self.fresh_tmp();
                let (obj, dp) = alloc_vec(self, 16);
                self.code.push_str(&format!(
                    "  {} = trunc i64 {} to i32\n  {} = insertelement <4 x i32> undef, i32 {}, i32 0\n  {} = shufflevector <4 x i32> {}, <4 x i32> undef, <4 x i32> zeroinitializer\n  store <4 x i32> {}, ptr {}, align 8\n",
                    t, raw, v0, t, vs, v0, vs, dp
                ));
                obj
            }
            "simd_i32x4_lane" if args.len() == 2 => {
                let v = self.lower_simd_vec_reg(&args[0].value, "<4 x i32>", 16, &mut temps)?;
                let idx = self.lower_expr_borrowed(&args[1].value, &mut temps)?;
                let i32x = self.fresh_tmp();
                let el = self.fresh_tmp();
                let ex = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = trunc i64 {} to i32\n  {} = extractelement <4 x i32> {}, i32 {}\n  {} = sext i32 {} to i64\n",
                    i32x, idx, el, v, i32x, ex, el
                ));
                ex
            }
            "simd_i32x4_binop" if args.len() == 3 => {
                let va = self.lower_simd_vec_reg(&args[0].value, "<4 x i32>", 16, &mut temps)?;
                let vb = self.lower_simd_vec_reg(&args[1].value, "<4 x i32>", 16, &mut temps)?;
                let (obj, dp) = alloc_vec(self, 16);
                let op_const = match &args[2].value.kind {
                    ExprKind::Int(n) => Some(*n),
                    _ => None,
                };
                let res = self.fresh_tmp();
                match op_const {
                    Some(0) => self.code.push_str(&format!("  {} = add <4 x i32> {}, {}\n", res, va, vb)),
                    Some(1) => self.code.push_str(&format!("  {} = sub <4 x i32> {}, {}\n", res, va, vb)),
                    Some(_) => self.code.push_str(&format!("  {} = mul <4 x i32> {}, {}\n", res, va, vb)),
                    None => {
                        let opv = self.lower_expr_borrowed(&args[2].value, &mut temps)?;
                        let r0 = self.fresh_tmp();
                        let r1 = self.fresh_tmp();
                        let r2 = self.fresh_tmp();
                        let c0 = self.fresh_tmp();
                        let c1 = self.fresh_tmp();
                        let s1 = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = add <4 x i32> {}, {}\n  {} = sub <4 x i32> {}, {}\n  {} = mul <4 x i32> {}, {}\n  {} = icmp eq i64 {}, 0\n  {} = icmp eq i64 {}, 1\n  {} = select i1 {}, <4 x i32> {}, <4 x i32> {}\n  {} = select i1 {}, <4 x i32> {}, <4 x i32> {}\n",
                            r0, va, vb, r1, va, vb, r2, va, vb, c0, opv, c1, opv, s1, c1, r1, r2, res, c0, r0, s1
                        ));
                    }
                }
                self.code.push_str(&format!("  store <4 x i32> {}, ptr {}, align 8\n", res, dp));
                obj
            }
            "simd_i32x4_reduce_sum" if args.len() == 1 => {
                let v = self.lower_simd_vec_reg(&args[0].value, "<4 x i32>", 16, &mut temps)?;
                let sum = self.fresh_tmp();
                let ex = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = call i32 @llvm.vector.reduce.add.v4i32(<4 x i32> {})\n  {} = sext i32 {} to i64\n",
                    sum, v, ex, sum
                ));
                ex
            }
            "simd_i64x4_new" if args.len() == 4 => {
                let mut vs = Vec::new();
                for a in args {
                    vs.push(self.lower_expr_borrowed(&a.value, &mut temps)?);
                }
                let (obj, dp) = alloc_vec(self, 32);
                let v0 = self.fresh_tmp();
                let v1 = self.fresh_tmp();
                let v2 = self.fresh_tmp();
                let v3 = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = insertelement <4 x i64> undef, i64 {}, i32 0\n  {} = insertelement <4 x i64> {}, i64 {}, i32 1\n  {} = insertelement <4 x i64> {}, i64 {}, i32 2\n  {} = insertelement <4 x i64> {}, i64 {}, i32 3\n  store <4 x i64> {}, ptr {}, align 8\n",
                    v0, vs[0], v1, v0, vs[1], v2, v1, vs[2], v3, v2, vs[3], v3, dp
                ));
                obj
            }
            "simd_i64x4_splat" if args.len() == 1 => {
                let raw = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                let v0 = self.fresh_tmp();
                let vs = self.fresh_tmp();
                let (obj, dp) = alloc_vec(self, 32);
                self.code.push_str(&format!(
                    "  {} = insertelement <4 x i64> undef, i64 {}, i32 0\n  {} = shufflevector <4 x i64> {}, <4 x i64> undef, <4 x i32> zeroinitializer\n  store <4 x i64> {}, ptr {}, align 8\n",
                    v0, raw, vs, v0, vs, dp
                ));
                obj
            }
            "simd_i64x4_lane" if args.len() == 2 => {
                let v = self.lower_simd_vec_reg(&args[0].value, "<4 x i64>", 32, &mut temps)?;
                let idx = self.lower_expr_borrowed(&args[1].value, &mut temps)?;
                let i32x = self.fresh_tmp();
                let el = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = trunc i64 {} to i32\n  {} = extractelement <4 x i64> {}, i32 {}\n",
                    i32x, idx, el, v, i32x
                ));
                el
            }
            "simd_i64x4_binop" if args.len() == 3 => {
                let va = self.lower_simd_vec_reg(&args[0].value, "<4 x i64>", 32, &mut temps)?;
                let vb = self.lower_simd_vec_reg(&args[1].value, "<4 x i64>", 32, &mut temps)?;
                let (obj, dp) = alloc_vec(self, 32);
                let op_const = match &args[2].value.kind {
                    ExprKind::Int(n) => Some(*n),
                    _ => None,
                };
                let res = self.fresh_tmp();
                match op_const {
                    Some(0) => self.code.push_str(&format!("  {} = add <4 x i64> {}, {}\n", res, va, vb)),
                    Some(1) => self.code.push_str(&format!("  {} = sub <4 x i64> {}, {}\n", res, va, vb)),
                    Some(_) => self.code.push_str(&format!("  {} = mul <4 x i64> {}, {}\n", res, va, vb)),
                    None => {
                        let opv = self.lower_expr_borrowed(&args[2].value, &mut temps)?;
                        let r0 = self.fresh_tmp();
                        let r1 = self.fresh_tmp();
                        let r2 = self.fresh_tmp();
                        let c0 = self.fresh_tmp();
                        let c1 = self.fresh_tmp();
                        let s1 = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = add <4 x i64> {}, {}\n  {} = sub <4 x i64> {}, {}\n  {} = mul <4 x i64> {}, {}\n  {} = icmp eq i64 {}, 0\n  {} = icmp eq i64 {}, 1\n  {} = select i1 {}, <4 x i64> {}, <4 x i64> {}\n  {} = select i1 {}, <4 x i64> {}, <4 x i64> {}\n",
                            r0, va, vb, r1, va, vb, r2, va, vb, c0, opv, c1, opv, s1, c1, r1, r2, res, c0, r0, s1
                        ));
                    }
                }
                self.code.push_str(&format!("  store <4 x i64> {}, ptr {}, align 8\n", res, dp));
                obj
            }
            "simd_i64x4_reduce_sum" if args.len() == 1 => {
                let v = self.lower_simd_vec_reg(&args[0].value, "<4 x i64>", 32, &mut temps)?;
                let sum = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = call i64 @llvm.vector.reduce.add.v4i64(<4 x i64> {})\n",
                    sum, v
                ));
                sum
            }
            "simd_u8x16_splat" if args.len() == 1 => {
                let raw = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                let t = self.fresh_tmp();
                let v0 = self.fresh_tmp();
                let vs = self.fresh_tmp();
                let (obj, dp) = alloc_vec(self, 16);
                self.code.push_str(&format!(
                    "  {} = trunc i64 {} to i8\n  {} = insertelement <16 x i8> undef, i8 {}, i32 0\n  {} = shufflevector <16 x i8> {}, <16 x i8> undef, <16 x i32> zeroinitializer\n  store <16 x i8> {}, ptr {}, align 8\n",
                    t, raw, v0, t, vs, v0, vs, dp
                ));
                obj
            }
            "simd_u8x16_lane" if args.len() == 2 => {
                let vh = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                let idx = self.lower_expr_borrowed(&args[1].value, &mut temps)?;
                let v = load_vec(self, &vh, "<16 x i8>");
                let i32x = self.fresh_tmp();
                let el = self.fresh_tmp();
                let ex = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = trunc i64 {} to i32\n  {} = extractelement <16 x i8> {}, i32 {}\n  {} = zext i8 {} to i64\n",
                    i32x, idx, el, v, i32x, ex, el
                ));
                ex
            }
            "simd_u8x16_set_lane" if args.len() == 3 => {
                let vh = self.lower_expr_owned(&args[0].value, expected_ty)?;
                let idx = self.lower_expr_borrowed(&args[1].value, &mut temps)?;
                let val = self.lower_expr_borrowed(&args[2].value, &mut temps)?;
                let uniq = self.fresh_tmp();
                let di = self.fresh_tmp();
                let dp = self.fresh_tmp();
                let ep = self.fresh_tmp();
                let b8 = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = call i64 @__tn_rc_ensure_unique(i64 {})\n  {} = call i64 @__tn_cstruct_data_ptr(i64 {})\n  {} = inttoptr i64 {} to ptr\n  {} = getelementptr inbounds i8, ptr {}, i64 {}\n  {} = trunc i64 {} to i8\n  store i8 {}, ptr {}, align 1\n",
                    uniq, vh, di, uniq, dp, di, ep, dp, idx, b8, val, b8, ep
                ));
                uniq
            }
            "simd_u8x16_binop" if args.len() == 3 => {
                let ah = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                let bh = self.lower_expr_borrowed(&args[1].value, &mut temps)?;
                let va = load_vec(self, &ah, "<16 x i8>");
                let vb = load_vec(self, &bh, "<16 x i8>");
                let (obj, dp) = alloc_vec(self, 16);
                let op_const = match &args[2].value.kind {
                    ExprKind::Int(n) => Some(*n),
                    _ => None,
                };
                let res = self.fresh_tmp();
                match op_const {
                    Some(0) => self.code.push_str(&format!("  {} = add <16 x i8> {}, {}\n", res, va, vb)),
                    Some(1) => self.code.push_str(&format!("  {} = sub <16 x i8> {}, {}\n", res, va, vb)),
                    Some(_) => self.code.push_str(&format!("  {} = xor <16 x i8> {}, {}\n", res, va, vb)),
                    None => {
                        let opv = self.lower_expr_borrowed(&args[2].value, &mut temps)?;
                        let r0 = self.fresh_tmp();
                        let r1 = self.fresh_tmp();
                        let r2 = self.fresh_tmp();
                        let c0 = self.fresh_tmp();
                        let c1 = self.fresh_tmp();
                        let s1 = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = add <16 x i8> {}, {}\n  {} = sub <16 x i8> {}, {}\n  {} = xor <16 x i8> {}, {}\n  {} = icmp eq i64 {}, 0\n  {} = icmp eq i64 {}, 1\n  {} = select i1 {}, <16 x i8> {}, <16 x i8> {}\n  {} = select i1 {}, <16 x i8> {}, <16 x i8> {}\n",
                            r0, va, vb, r1, va, vb, r2, va, vb, c0, opv, c1, opv, s1, c1, r1, r2, res, c0, r0, s1
                        ));
                    }
                }
                self.code.push_str(&format!("  store <16 x i8> {}, ptr {}, align 8\n", res, dp));
                obj
            }
            "simd_u8x16_reduce_sum" if args.len() == 1 => {
                let vh = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                let v = load_vec(self, &vh, "<16 x i8>");
                let ext = self.fresh_tmp();
                // Zero-extend <16 x i8> -> <16 x i32> so sum doesn't wrap at 255!
                let sum32 = self.fresh_tmp();
                let sum64 = self.fresh_tmp();
                let mut acc = "0".to_string();
                self.code.push_str(&format!("  {} = zext <16 x i8> {} to <16 x i32>\n", ext, v));
                for lane in 0..16 {
                    let el = self.fresh_tmp();
                    let nxt = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = extractelement <16 x i32> {}, i32 {}\n  {} = add i32 {}, {}\n",
                        el, ext, lane, nxt, acc, el
                    ));
                    acc = nxt;
                }
                self.code.push_str(&format!(
                    "  {} = add i32 {}, 0\n  {} = zext i32 {} to i64\n",
                    sum32, acc, sum64, sum32
                ));
                sum64
            }
            _ => return Ok(None),
        };
        self.flush_temps(&temps);
        Ok(Some(out))
    }

    fn infer_expr_type(&self, expr: &Expr) -> TypeExpr {
        self.infer_expr_type_with(expr, &BTreeMap::new())
    }

    fn infer_expr_type_with(&self, expr: &Expr, extra_vars: &BTreeMap<String, TypeExpr>) -> TypeExpr {
        match &expr.kind {
            ExprKind::Int(_) => named_ty("Int"),
            ExprKind::Float(_) => named_ty("Float"),
            ExprKind::Bool(_) => named_ty("Bool"),
            ExprKind::Str(_) => named_ty("Text"),
            ExprKind::Ident(s) => {
                if s == "None" {
                    return generic_ty("Option", vec![named_ty("Any")]);
                }
                if let Some(ty) = extra_vars.get(s) {
                    return ty.clone();
                }
                if let Some(ty) = self.var_types.get(s) {
                    return ty.clone();
                }
                if let Some(vl) = self.enum_variants.get(s) {
                    return named_ty(&vl.enum_name);
                }
                named_ty("Any")
            }
            ExprKind::RecordLit { name, .. } => named_ty(name),
            ExprKind::List(elems) => {
                if let Some(first) = elems.first() {
                    generic_ty("List", vec![self.infer_expr_type_with(first, extra_vars)])
                } else {
                    generic_ty("List", vec![named_ty("Any")])
                }
            }
            ExprKind::Tuple(elems) => TypeExpr::Tuple(
                elems.iter().map(|e| self.infer_expr_type_with(e, extra_vars)).collect(),
                expr.span,
            ),
            ExprKind::TupleIndex { target, index } => {
                let tt = resolve_alias_ty(&self.infer_expr_type_with(target, extra_vars), self.alias_bases);
                if let TypeExpr::Tuple(es, _) = tt {
                    if let Some(et) = es.get(*index) {
                        return et.clone();
                    }
                }
                named_ty("Any")
            }
            ExprKind::Cast { ty, .. } => ty.clone(),
            ExprKind::TryCast { ty, .. } => generic_ty("Result", vec![ty.clone(), named_ty("Text")]),
            ExprKind::ArrayRepeat { value, len } => TypeExpr::Array {
                elem: Box::new(self.infer_expr_type_with(value, extra_vars)),
                len: *len,
                span: expr.span,
            },
            ExprKind::Unsafe(b) => self.infer_block_type_with(b, extra_vars),
            ExprKind::Binary { op: BinOp::Concat, .. } => named_ty("Text"),
            ExprKind::Binary {
                op: BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::And | BinOp::Or,
                ..
            } => named_ty("Bool"),
            ExprKind::Binary { op, left, right } => {
                let lt = self.infer_expr_type_with(left, extra_vars);
                let rt = self.infer_expr_type_with(right, extra_vars);
                if matches!(left.kind, ExprKind::Int(_) | ExprKind::Float(_))
                    && scalar_kind_of_ty(&rt, self.alias_bases).is_some()
                {
                    rt
                } else if scalar_kind_of_ty(&lt, self.alias_bases).is_some() {
                    lt
                } else if scalar_kind_of_ty(&rt, self.alias_bases).is_some() {
                    rt
                } else if matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod)
                    && (is_float_type_expr(&lt, self.alias_bases)
                        || is_float_type_expr(&rt, self.alias_bases))
                {
                    named_ty("Float")
                } else {
                    named_ty("Int")
                }
            }
            ExprKind::Unary { op: UnOp::Not, .. } => named_ty("Bool"),
            ExprKind::Unary { op: op @ (UnOp::Neg | UnOp::BitNot), expr: inner } => {
                let it = self.infer_expr_type_with(inner, extra_vars);
                if scalar_kind_of_ty(&it, self.alias_bases).is_some() {
                    it
                } else if matches!(op, UnOp::Neg) && is_float_type_expr(&it, self.alias_bases) {
                    named_ty("Float")
                } else {
                    named_ty("Int")
                }
            }
            ExprKind::Field { target, field } => {
                if let ExprKind::Ident(ename) = &target.kind {
                    if let Some(vl) = self.enum_variants.get(&format!("{}.{}", ename, field)) {
                        return named_ty(&vl.enum_name);
                    }
                }
                let obj_ty = resolve_alias_ty(&self.infer_expr_type_with(target, extra_vars), self.alias_bases);
                if let TypeExpr::Named { name: rname, .. } = obj_ty {
                    if let Some(layout) = self.records.get(&rname) {
                        if let Some(fl) = layout.fields.iter().find(|f| f.name == *field) {
                            return fl.ty.clone();
                        }
                    }
                }
                named_ty("Any")
            }
            ExprKind::Index { target, .. } => {
                let tt = self.infer_expr_type_with(target, extra_vars);
                self.list_elem_ty(&tt).unwrap_or_else(|| named_ty("Any"))
            }
            ExprKind::Call { callee, args } => match &callee.kind {
                ExprKind::Field { target, field } if field == "parse" => {
                    if let ExprKind::Ident(rname) = &target.kind {
                        return generic_ty("Result", vec![named_ty(rname), named_ty("Int")]);
                    }
                    named_ty("Any")
                }
                ExprKind::Field { target, field } => {
                    if let ExprKind::Ident(ename) = &target.kind {
                        if let Some(vl) = self.enum_variants.get(&format!("{}.{}", ename, field)) {
                            return named_ty(&vl.enum_name);
                        }
                    }
                    let recv_ty = resolve_alias_ty(
                        &self.infer_expr_type_with(target, extra_vars),
                        self.alias_bases,
                    );
                    if let TypeExpr::Dyn { interface, .. } = recv_ty {
                        if let Some(layout) = self.dyn_interfaces.get(&interface) {
                            if let Some(dm) = layout.methods.iter().find(|m| m.name == *field) {
                                return dm.ret_ty.clone().unwrap_or_else(|| named_ty("Any"));
                            }
                        }
                    }
                    named_ty("Any")
                }
                ExprKind::Ident(f) => {
                    if f == "__make_closure" {
                        if let Some(a0) = args.first() {
                            if let ExprKind::Str(csym) = &a0.value.kind {
                                if let Some(meta) = self.fn_metas.get(csym) {
                                    return TypeExpr::Fn {
                                        params: meta.param_tys.iter().skip(1).cloned().collect(),
                                        ret: meta.ret_ty.clone().map(Box::new),
                                        span: expr.span,
                                    };
                                }
                            }
                        }
                    }
                    if f == "__call_closure" {
                        if let Some(a0) = args.first() {
                            let cty = resolve_alias_ty(
                                &self.infer_expr_type_with(&a0.value, extra_vars),
                                self.alias_bases,
                            );
                            if let TypeExpr::Fn { ret, .. } = cty {
                                return ret.map(|r| *r).unwrap_or_else(|| named_ty("Any"));
                            }
                        }
                    }
                    if f == "__box_dyn" {
                        if let Some(a1) = args.get(1) {
                            if let ExprKind::Str(vsym) = &a1.value.kind {
                                if let Some(iface) = self.vtable_ifaces.get(vsym) {
                                    return TypeExpr::Dyn {
                                        interface: iface.clone(),
                                        args: vec![],
                                        span: expr.span,
                                    };
                                }
                            }
                        }
                    }
                    if f == "Ok" && args.len() == 1 && !self.fn_metas.contains_key(f) {
                        return generic_ty("Result", vec![self.infer_expr_type_with(&args[0].value, extra_vars), named_ty("Any")]);
                    }
                    if f == "Err" && args.len() == 1 && !self.fn_metas.contains_key(f) {
                        return generic_ty("Result", vec![named_ty("Any"), self.infer_expr_type_with(&args[0].value, extra_vars)]);
                    }
                    if f == "Some" && args.len() == 1 && !self.fn_metas.contains_key(f) {
                        return generic_ty("Option", vec![self.infer_expr_type_with(&args[0].value, extra_vars)]);
                    }
                    if f == "push" && args.len() == 2 {
                        let lt = self.infer_expr_type_with(&args[0].value, extra_vars);
                        if self.list_elem_ty(&lt).is_some_and(|e| e.display_name() != "Any") {
                            return lt;
                        }
                        return generic_ty("List", vec![self.infer_expr_type_with(&args[1].value, extra_vars)]);
                    }
                    if f == "list_filled" && args.len() == 2 {
                        return generic_ty("List", vec![self.infer_expr_type_with(&args[1].value, extra_vars)]);
                    }
                    if f == "list_pop_shrink" && args.len() == 1 {
                        return self.infer_expr_type_with(&args[0].value, extra_vars);
                    }
                    if f == "block_on" && args.len() == 1 {
                        return self.infer_expr_type_with(&args[0].value, extra_vars);
                    }
                    if f == "async_task" && args.len() == 1 {
                        return generic_ty("Future", vec![self.infer_expr_type_with(&args[0].value, extra_vars)]);
                    }
                    if f == "future_poll" && args.len() == 1 {
                        return named_ty("Bool");
                    }
                    if f == "future_wait_hint" && args.len() == 1 {
                        return named_ty("Int");
                    }
                    if f == "future_result" && args.len() == 1 {
                        if let TypeExpr::Named { name, args: fa, .. } =
                            resolve_alias_ty(&self.infer_expr_type_with(&args[0].value, extra_vars), self.alias_bases)
                        {
                            if name == "Future" && !fa.is_empty() {
                                return fa[0].clone();
                            }
                        }
                        return named_ty("Any");
                    }
                    if (f == "mutex_get" || f == "__cell_get") && args.len() == 1 {
                        if let TypeExpr::Named { name, args: ma, .. } =
                            resolve_alias_ty(&self.infer_expr_type_with(&args[0].value, extra_vars), self.alias_bases)
                        {
                            if (name == "Mutex" || name == "Cell") && !ma.is_empty() {
                                return ma[0].clone();
                            }
                        }
                    }
                    if (f == "chan_recv" || f == "chan_try_recv") && args.len() == 1 {
                        if let TypeExpr::Named { name, args: ca, .. } =
                            resolve_alias_ty(&self.infer_expr_type_with(&args[0].value, extra_vars), self.alias_bases)
                        {
                            if name == "Channel" && !ca.is_empty() {
                                return generic_ty("Option", vec![ca[0].clone()]);
                            }
                        }
                        return generic_ty("Option", vec![named_ty("Any")]);
                    }
                    if f == "weak_new" && args.len() == 1 {
                        return generic_ty("Weak", vec![self.infer_expr_type_with(&args[0].value, extra_vars)]);
                    }
                    if f == "weak_upgrade" && args.len() == 1 {
                        if let TypeExpr::Named { name, args: wa, .. } =
                            resolve_alias_ty(&self.infer_expr_type_with(&args[0].value, extra_vars), self.alias_bases)
                        {
                            if name == "Weak" && !wa.is_empty() {
                                return generic_ty("Option", vec![wa[0].clone()]);
                            }
                        }
                        return generic_ty("Option", vec![named_ty("Any")]);
                    }
                    if f == "weak_is_alive" && args.len() == 1 {
                        return named_ty("Bool");
                    }
                    if f == "c_fn_ptr" && args.len() == 1 {
                        return generic_ty("Ptr", vec![named_ty("CVoid")]);
                    }
                    if (f == "ptr_read" || f == "volatile_read") && args.len() == 1 {
                        let pty = self.infer_expr_type_with(&args[0].value, extra_vars);
                        if let Some(elem) = self.ptr_pointee_ty(&pty) {
                            return elem;
                        }
                    }
                    if (f == "__ptr_add" || f == "ptr_add") && !args.is_empty() {
                        return self.infer_expr_type_with(&args[0].value, extra_vars);
                    }
                    if (f == "ptr_of" || f == "mut_ptr_of") && args.len() == 1 {
                        let raw_inner = self.infer_expr_type_with(&args[0].value, extra_vars);
                        let inner = match resolve_alias_ty(&raw_inner, self.alias_bases) {
                            TypeExpr::Array { elem, .. } => *elem,
                            _ => raw_inner,
                        };
                        let pname = if f == "mut_ptr_of" { "MutPtr" } else { "Ptr" };
                        return generic_ty(pname, vec![inner]);
                    }
                    if matches!(
                        f.as_str(),
                        "wrapping_add" | "wrapping_sub" | "wrapping_mul" | "saturating_add" | "saturating_sub"
                    ) && !args.is_empty()
                    {
                        return self.infer_expr_type_with(&args[0].value, extra_vars);
                    }
                    if let Some(meta) = self.fn_metas.get(f) {
                        if let Some(rt) = &meta.ret_ty {
                            return rt.clone();
                        }
                    }
                    if let Some(vl) = self.enum_variants.get(f) {
                        return named_ty(&vl.enum_name);
                    }
                    named_ty("Any")
                }
                _ => named_ty("Any"),
            },
            ExprKind::If { then_block, else_branch, .. } => {
                let then_ty = self.infer_block_type_with(then_block, extra_vars);
                if then_ty.display_name() != "Any" {
                    return then_ty;
                }
                if let Some(eb) = else_branch {
                    return self.infer_expr_type_with(eb, extra_vars);
                }
                named_ty("Any")
            }
            ExprKind::Match { scrutinee, arms } => {
                let st = self.infer_expr_type_with(scrutinee, extra_vars);
                for arm in arms {
                    let mut arm_vars = extra_vars.clone();
                    for p in &arm.patterns {
                        self.bind_pattern_types_for_infer(&st, p, &mut arm_vars);
                    }
                    let t = self.infer_expr_type_with(&arm.body, &arm_vars);
                    if t.display_name() != "Any" {
                        return t;
                    }
                }
                named_ty("Any")
            }
            ExprKind::Block(blk) => self.infer_block_type_with(blk, extra_vars),
            _ => named_ty("Any"),
        }
    }

    fn bind_pattern_types_for_infer(&self, sty: &TypeExpr, pat: &Pattern, out: &mut BTreeMap<String, TypeExpr>) {
        let base = resolve_alias_ty(sty, self.alias_bases);
        match pat {
            Pattern::Ident(s, _) if s != "_" => {
                out.insert(s.clone(), sty.clone());
            }
            Pattern::Tuple(ps, _) => {
                let elems = match &base {
                    TypeExpr::Tuple(es, _) => es.clone(),
                    _ => Vec::new(),
                };
                for (i, sp) in ps.iter().enumerate() {
                    let ety = elems.get(i).cloned().unwrap_or_else(|| named_ty("Any"));
                    self.bind_pattern_types_for_infer(&ety, sp, out);
                }
            }
            Pattern::Variant { name, binding: Some(b), .. } if b != "_" => {
                let ptys = self.resolve_variant_payload_tys(&base, name);
                out.insert(b.clone(), ptys.into_iter().next().unwrap_or_else(|| named_ty("Any")));
            }
            Pattern::VariantMulti { name, patterns, .. } => {
                let ptys = self.resolve_variant_payload_tys(&base, name);
                for (i, sp) in patterns.iter().enumerate() {
                    let pty = ptys.get(i).cloned().unwrap_or_else(|| named_ty("Any"));
                    self.bind_pattern_types_for_infer(&pty, sp, out);
                }
            }
            _ => {}
        }
    }

    fn infer_block_type_with(&self, blk: &Block, extra_vars: &BTreeMap<String, TypeExpr>) -> TypeExpr {
        let mut local = extra_vars.clone();
        for s in &blk.stmts {
            if let Stmt::Let { name, ty, value, .. } = s {
                let lt = ty.clone().unwrap_or_else(|| self.infer_expr_type_with(value, &local));
                local.insert(name.clone(), lt);
            }
        }
        blk.tail
            .as_deref()
            .map(|t| self.infer_expr_type_with(t, &local))
            .unwrap_or_else(|| named_ty("Any"))
    }

    fn resolve_field_layout(
        &self,
        obj_expr: &Expr,
        field: &str,
    ) -> Result<(usize, Option<LlvmFieldLayout>), String> {
        let obj_ty = resolve_alias_ty(&self.infer_expr_type(obj_expr), self.alias_bases);
        if let TypeExpr::Named { name: rname, .. } = obj_ty {
            if let Some(layout) = self.records.get(&rname) {
                if let Some((pos, fl)) = layout
                    .fields
                    .iter()
                    .enumerate()
                    .find(|(_, f)| f.name == field)
                {
                    return Ok((pos, Some(fl.clone())));
                }
            }
        }
        let idx = self
            .field_to_idx
            .get(field)
            .copied()
            .ok_or_else(|| format!("unknown field `{}` in LLVM codegen", field))?;
        Ok((idx, None))
    }

    fn is_rc_ident(&self, s: &str) -> bool {
        self.owned_rc_vars.contains(s)
            || self.borrowed_rc_vars.contains(s)
            || self.var_types.get(s).is_some_and(|t| self.type_is_rc(t))
    }

    fn expr_produces_rc(&self, expr: &Expr) -> bool {
        if self.type_is_rc(&self.infer_expr_type(expr)) {
            return true;
        }
        match &expr.kind {
            ExprKind::RecordLit { .. }
            | ExprKind::List(_)
            | ExprKind::ArrayRepeat { .. }
            | ExprKind::Tuple(_)
            | ExprKind::Str(_) => true,
            ExprKind::Binary { op: BinOp::Concat, .. } => true,
            ExprKind::Ident(s) => {
                s == "None"
                    || self.is_rc_ident(s)
                    || (self.enum_tags.contains_key(s) && !self.var_ptrs.contains_key(s))
            }
            ExprKind::TupleIndex { target, index } => {
                let tt = resolve_alias_ty(&self.infer_expr_type(target), self.alias_bases);
                if let TypeExpr::Tuple(es, _) = tt {
                    es.get(*index).is_some_and(|et| self.type_is_rc(et))
                } else {
                    false
                }
            }
            ExprKind::Field { target, field } => {
                if let ExprKind::Ident(ename) = &target.kind {
                    if self.enum_tags.contains_key(&format!("{}.{}", ename, field)) {
                        return true;
                    }
                }
                if let TypeExpr::Named { name: rname, .. } =
                    resolve_alias_ty(&self.infer_expr_type(target), self.alias_bases)
                {
                    if let Some(cfl) = self
                        .records
                        .get(&rname)
                        .and_then(|rl| rl.c_layout.as_ref())
                        .and_then(|cl| cl.fields.iter().find(|f| f.name == *field))
                    {
                        return self.is_c_value_type(&cfl.ty);
                    }
                }
                if let Ok((_, Some(fl))) = self.resolve_field_layout(target, field) {
                    return fl.is_rc;
                }
                false
            }
            ExprKind::Index { target, .. } => {
                let tt = self.infer_expr_type(target);
                self.list_elem_ty(&tt).is_some_and(|et| self.type_is_rc(&et))
            }
            ExprKind::Call { callee, args } => match &callee.kind {
                ExprKind::Ident(f) => {
                    if f == "block_on" {
                        return args
                            .first()
                            .is_some_and(|a| self.type_is_rc(&self.infer_expr_type(&a.value)));
                    }
                    if f == "future_result" {
                        if let Some(a0) = args.first() {
                            if let TypeExpr::Named { name, args: fa, .. } =
                                resolve_alias_ty(&self.infer_expr_type(&a0.value), self.alias_bases)
                            {
                                if name == "Future" && !fa.is_empty() {
                                    return self.type_is_rc(&fa[0]);
                                }
                            }
                        }
                        return false;
                    }
                    if f == "mutex_get" || f == "__cell_get" {
                        if let Some(a0) = args.first() {
                            if let TypeExpr::Named { name, args: ma, .. } =
                                resolve_alias_ty(&self.infer_expr_type(&a0.value), self.alias_bases)
                            {
                                if (name == "Mutex" || name == "Cell") && !ma.is_empty() {
                                    return self.type_is_rc(&ma[0]);
                                }
                            }
                        }
                        return false;
                    }
                    if f == "ptr_read" || f == "volatile_read" {
                        if let Some(a0) = args.first() {
                            let pty = self.infer_expr_type(&a0.value);
                            if let Some(pt) = self.ptr_pointee_ty(&pty) {
                                return self.is_c_value_type(&pt);
                            }
                        }
                        return false;
                    }
                    matches!(
                        f.as_str(),
                        "Ok" | "Err" | "Some" | "push" | "list_filled" | "list_pop_shrink" | "yield_val" | "async_task" | "__box_dyn" | "__make_closure"
                    )
                        || (self.enum_tags.contains_key(f) && !self.fn_metas.contains_key(f))
                        || self.fn_metas.get(f).is_some_and(|m| m.returns_rc)
                }
                ExprKind::Field { target, field } => {
                    if field == "parse"
                        || matches!(&target.kind, ExprKind::Ident(e) if self.enum_tags.contains_key(&format!("{}.{}", e, field)))
                    {
                        return true;
                    }
                    let recv_ty = resolve_alias_ty(&self.infer_expr_type(target), self.alias_bases);
                    if let TypeExpr::Dyn { interface, .. } = recv_ty {
                        if let Some(layout) = self.dyn_interfaces.get(&interface) {
                            if let Some(dm) = layout.methods.iter().find(|m| m.name == *field) {
                                return dm.returns_rc;
                            }
                        }
                    }
                    false
                }
                _ => false,
            },
            ExprKind::If { then_block, else_branch, .. } => {
                else_branch.is_some()
                    && (then_block.tail.as_deref().is_some_and(|t| self.expr_produces_rc(t))
                        || else_branch.as_deref().is_some_and(|e| self.expr_produces_rc(e)))
            }
            ExprKind::Match { arms, .. } => arms.iter().any(|a| self.expr_produces_rc(&a.body)),
            ExprKind::Block(blk) => blk.tail.as_deref().is_some_and(|t| self.expr_produces_rc(t)),
            _ => false,
        }
    }

    fn is_text_expr(&self, expr: &Expr) -> bool {
        let ty = self.infer_expr_type(expr);
        if is_text_type_expr(&ty, self.alias_bases) {
            return true;
        }
        match &expr.kind {
            ExprKind::Str(_) | ExprKind::Binary { op: BinOp::Concat, .. } => true,
            ExprKind::If { then_block, else_branch, .. } => {
                then_block.tail.as_deref().is_some_and(|t| self.is_text_expr(t))
                    || else_branch.as_deref().is_some_and(|e| self.is_text_expr(e))
            }
            ExprKind::Match { arms, .. } => arms.iter().any(|a| self.is_text_expr(&a.body)),
            ExprKind::Block(blk) => blk.tail.as_deref().is_some_and(|t| self.is_text_expr(t)),
            _ => false,
        }
    }

    fn is_float_expr(&self, expr: &Expr) -> bool {
        let ty = self.infer_expr_type(expr);
        if is_float_type_expr(&ty, self.alias_bases) {
            return true;
        }
        match &expr.kind {
            ExprKind::Float(_) => true,
            ExprKind::Unary { op: UnOp::Neg, expr: inner } => self.is_float_expr(inner),
            ExprKind::Binary { op, left, right }
                if matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod) =>
            {
                self.is_float_expr(left) || self.is_float_expr(right)
            }
            ExprKind::If { then_block, else_branch, .. } => {
                then_block.tail.as_deref().is_some_and(|t| self.is_float_expr(t))
                    || else_branch.as_deref().is_some_and(|e| self.is_float_expr(e))
            }
            ExprKind::Match { arms, .. } => arms.iter().any(|a| self.is_float_expr(&a.body)),
            ExprKind::Block(blk) => blk.tail.as_deref().is_some_and(|t| self.is_float_expr(t)),
            _ => false,
        }
    }

    fn resolve_variant_payload_tys(&self, scrutinee_base: &TypeExpr, variant_name: &str) -> Vec<TypeExpr> {
        if variant_name == "Some" {
            if let TypeExpr::Named { name, args, .. } = scrutinee_base {
                if name == "Option" && !args.is_empty() {
                    return vec![args[0].clone()];
                }
            }
            return vec![named_ty("Any")];
        }
        if variant_name == "Ok" {
            if let TypeExpr::Named { name, args, .. } = scrutinee_base {
                if name == "Result" && !args.is_empty() {
                    return vec![args[0].clone()];
                }
            }
            return vec![named_ty("Any")];
        }
        if variant_name == "Err" {
            if let TypeExpr::Named { name, args, .. } = scrutinee_base {
                if name == "Result" && args.len() >= 2 {
                    return vec![args[1].clone()];
                }
            }
            return vec![named_ty("Any")];
        }
        if let Some(vl) = self.enum_variants.get(variant_name) {
            return vl.payload_tys.clone();
        }
        Vec::new()
    }

    fn emit_compound_op(
        &mut self,
        cur: &str,
        rhs: &str,
        op: AssignOp,
        is_float: bool,
        sk: Option<ScalarKind>,
    ) -> String {
        if matches!(sk, Some(ScalarKind::F16 | ScalarKind::BF16)) {
            let fop = match op {
                AssignOp::AddSet => "fadd",
                AssignOp::SubSet => "fsub",
                AssignOp::MulSet => "fmul",
                AssignOp::DivSet => "fdiv",
                _ => return rhs.to_string(),
            };
            let is_f16 = sk == Some(ScalarKind::F16);
            let cf = if is_f16 { self.emit_f16_to_float(cur) } else { self.emit_bf16_to_float(cur) };
            let rf = if is_f16 { self.emit_f16_to_float(rhs) } else { self.emit_bf16_to_float(rhs) };
            let fres = self.fresh_tmp();
            self.code.push_str(&format!("  {} = {} float {}, {}\n", fres, fop, cf, rf));
            return if is_f16 { self.emit_float_to_f16(&fres) } else { self.emit_float_to_bf16(&fres) };
        }
        if sk == Some(ScalarKind::F32) {
            let fop = match op {
                AssignOp::AddSet => "fadd",
                AssignOp::SubSet => "fsub",
                AssignOp::MulSet => "fmul",
                AssignOp::DivSet => "fdiv",
                _ => return rhs.to_string(),
            };
            let c32 = self.fresh_tmp();
            let r32 = self.fresh_tmp();
            let cf = self.fresh_tmp();
            let rf = self.fresh_tmp();
            let fres = self.fresh_tmp();
            let b32 = self.fresh_tmp();
            let res = self.fresh_tmp();
            self.code.push_str(&format!(
                "  {} = trunc i64 {} to i32\n  {} = trunc i64 {} to i32\n  {} = bitcast i32 {} to float\n  {} = bitcast i32 {} to float\n  {} = {} float {}, {}\n  {} = bitcast float {} to i32\n  {} = zext i32 {} to i64\n",
                c32, cur, r32, rhs, cf, c32, rf, r32, fres, fop, cf, rf, b32, fres, res, b32
            ));
            return res;
        }
        if is_float {
            let cf = self.fresh_tmp();
            let rf = self.fresh_tmp();
            let fop = match op {
                AssignOp::AddSet => "fadd",
                AssignOp::SubSet => "fsub",
                AssignOp::MulSet => "fmul",
                AssignOp::DivSet => "fdiv",
                _ => return rhs.to_string(),
            };
            let fres = self.fresh_tmp();
            let res = self.fresh_tmp();
            self.code.push_str(&format!(
                "  {} = bitcast i64 {} to double\n  {} = bitcast i64 {} to double\n  {} = {} double {}, {}\n  {} = bitcast double {} to i64\n",
                cf, cur, rf, rhs, fres, fop, cf, rf, res, fres
            ));
            return res;
        }
        let is_unsigned = sk.is_some_and(|k| k.is_unsigned());
        let is_signed_narrow = matches!(sk, Some(ScalarKind::I8 | ScalarKind::I16 | ScalarKind::I32));
        let iop = match op {
            AssignOp::Set => return rhs.to_string(),
            AssignOp::AddSet => "add",
            AssignOp::SubSet => "sub",
            AssignOp::MulSet => "mul",
            AssignOp::DivSet => if is_unsigned { "udiv" } else { "sdiv" },
            AssignOp::BitAndSet => "and",
            AssignOp::BitOrSet => "or",
            AssignOp::BitXorSet => "xor",
            AssignOp::ShlSet => "shl",
            AssignOp::ShrSet => if is_signed_narrow { "ashr" } else { "lshr" },
        };
        let res = self.fresh_tmp();
        self.code
            .push_str(&format!("  {} = {} i64 {}, {}\n", res, iop, cur, rhs));
        if let Some(k) = sk {
            self.normalize_scalar(&res, k)
        } else {
            res
        }
    }

    fn infer_match_binding_type(&self, scrutinee_ty: &TypeExpr, variant_name: &str) -> TypeExpr {
        let base = resolve_alias_ty(scrutinee_ty, self.alias_bases);
        if variant_name == "Some" {
            if let TypeExpr::Named { name, args, .. } = &base {
                if name == "Option" && !args.is_empty() {
                    return args[0].clone();
                }
            }
        }
        if variant_name == "Ok" {
            if let TypeExpr::Named { name, args, .. } = &base {
                if name == "Result" && !args.is_empty() {
                    return args[0].clone();
                }
            }
        }
        if variant_name == "Err" {
            if let TypeExpr::Named { name, args, .. } = &base {
                if name == "Result" && args.len() >= 2 {
                    return args[1].clone();
                }
            }
        }
        if let Some(vl) = self.enum_variants.get(variant_name) {
            if let Some(pty) = vl.payload_tys.first() {
                return pty.clone();
            }
        }
        named_ty("Any")
    }

    fn emit_sync_fn(&mut self, f: &FnDecl, export_external: bool) -> Result<String, String> {
        let mut param_list = Vec::new();
        for (i, p) in f.params.iter().enumerate() {
            let pname = format!("%arg_{}", i);
            param_list.push(format!("i64 {}", pname));
            let slot = self.fresh_var_slot(&p.name);
            self.code
                .push_str(&format!("  store i64 {}, ptr {}\n", pname, slot));
            self.var_types.insert(p.name.clone(), p.ty.clone());
            if self.type_is_rc(&p.ty) {
                self.borrowed_rc_vars.insert(p.name.clone());
            }
            if p.is_inout {
                self.inout_vars.insert(p.name.clone());
            }
        }

        self.fn_returns_rc = self.fn_metas.get(&f.name).is_some_and(|m| m.returns_rc);
        self.fn_ret_ty = f.ret_ty.clone();
        self.always_unique_vars = collect_always_unique_locals(&f.body);
        self.always_unique_fields.clear();
        if let Some(ne) = self.non_escaping_vars.get(&f.name) {
            self.always_unique_vars.extend(ne.iter().cloned());
        }
        self.cur_stack_promotable = self
            .stack_promotable_vars
            .get(&f.name)
            .cloned()
            .unwrap_or_default();
        self.cur_last_use_move_spans = self
            .last_use_move_spans
            .get(&f.name)
            .cloned()
            .unwrap_or_default();
        self.cur_fn_preemptible = llvm_fn_is_preemptible(f);
        if f.attrs.iter().any(|a| a.name == "mem.arena") {
            let am = self.fresh_tmp();
            self.code
                .push_str(&format!("  {} = call i64 @taut_arena_enter()\n", am));
            self.active_arena_mark = Some(am);
        } else {
            self.active_arena_mark = None;
        }
        let skip_trace_attr = f.attrs.iter().any(|a| {
            matches!(a.name.as_str(), "mem.no_heap" | "mem.fip" | "inline")
        });
        self.trace_active = self.enable_trace && !f.name.starts_with("__") && !skip_trace_attr;
        if self.trace_active {
            let fn_p = self.emit_cstr_ptr_i64(&f.name);
            let file_s = self.source_file_for_span(f.span);
            let file_p = self.emit_cstr_ptr_i64(&file_s);
            self.code.push_str(&format!(
                "  call void @taut_trace_push(i64 {}, i64 {}, i64 {})\n",
                fn_p, file_p, f.span.line
            ));
        }
        if f.name == "main" && self.has_drops {
            self.code.push_str("  call void @__taut_init_drops()\n");
        }

        let ret_val = self.lower_block(&f.body, self.fn_returns_rc, f.ret_ty.as_ref())?;
        if !self.terminated {
            if let Some(am) = &self.active_arena_mark {
                self.code
                    .push_str(&format!("  call void @taut_arena_exit(i64 {})\n", am));
            }
            if self.trace_active {
                self.code.push_str("  call void @taut_trace_pop()\n");
            }
            let dbg = self.dbg_suffix(f.body.span);
            self.code.push_str(&format!("  ret i64 {}{}\n", ret_val, dbg));
        }

        let linkage = if f.name == "main" || export_external {
            ""
        } else if self.cross_unit_linkage {
            "hidden "
        } else {
            "internal "
        };
        let mut fn_attrs = String::new();
        for attr in &f.attrs {
            if attr.name == "inline" {
                match attr.args.first().map(|a| &a.value.kind) {
                    Some(ExprKind::Ident(s) | ExprKind::Str(s)) if s == "always" => {
                        fn_attrs.push_str(" alwaysinline");
                    }
                    Some(ExprKind::Ident(s) | ExprKind::Str(s)) if s == "never" => {
                        fn_attrs.push_str(" noinline");
                    }
                    None => fn_attrs.push_str(" alwaysinline"),
                    _ => {}
                }
            } else if attr.name == "cold" {
                fn_attrs.push_str(" cold");
            }
        }
        let sp_dbg = self
            .debug_sp_id
            .map(|id| format!(" !dbg !{}", id))
            .unwrap_or_default();
        if self.debug_sp_id.is_some() {
            // LLVM 22 requires every inlinable `call` inside a `!DISubprogram` function to carry `!dbg !LOC`,
            // otherwise LLVM strips the module's DWARF metadata. Propagate the nearest source `!dbg` location!
            let default_loc = self.dbg_suffix(f.span);
            let mut cur_dbg = default_loc.clone();
            let mut fixed = String::with_capacity(self.code.len() + 256);
            for line in self.code.lines() {
                if let Some(pos) = line.rfind(", !dbg !") {
                    cur_dbg = line[pos..].to_string();
                    fixed.push_str(line);
                } else if line.contains("call ") && !cur_dbg.is_empty() {
                    fixed.push_str(line);
                    fixed.push_str(&cur_dbg);
                } else {
                    fixed.push_str(line);
                }
                fixed.push('\n');
            }
            self.code = fixed;
        }
        Ok(format!(
            "define {}i64 @taut_fn_{}({}){}{} {{\nentry:\n{}{}}}\n",
            linkage,
            sanitize(&f.name),
            param_list.join(", "),
            fn_attrs,
            sp_dbg,
            self.entry_allocas,
            self.code
        ))
    }

    fn emit_sret_pod_fn(
        &mut self,
        f: &FnDecl,
        layout: &LlvmRecordLayout,
    ) -> Result<String, String> {
        let mut param_list = vec!["ptr noalias %__sret_out".to_string()];
        for (i, p) in f.params.iter().enumerate() {
            let pname = format!("%arg_{}", i);
            param_list.push(format!("i64 {}", pname));
            let slot = self.fresh_var_slot(&p.name);
            self.code
                .push_str(&format!("  store i64 {}, ptr {}\n", pname, slot));
            self.var_types.insert(p.name.clone(), p.ty.clone());
            if self.type_is_rc(&p.ty) {
                self.borrowed_rc_vars.insert(p.name.clone());
            }
            if p.is_inout {
                self.inout_vars.insert(p.name.clone());
            }
        }
        self.fn_returns_rc = true;
        self.fn_ret_ty = f.ret_ty.clone();
        self.sret_out = Some(("%__sret_out".to_string(), layout.clone()));
        self.opt_unboxed_ret = false;
        self.always_unique_vars = collect_always_unique_locals(&f.body);
        self.always_unique_fields.clear();
        if let Some(ne) = self.non_escaping_vars.get(&f.name) {
            self.always_unique_vars.extend(ne.iter().cloned());
        }
        self.cur_stack_promotable = self
            .stack_promotable_vars
            .get(&f.name)
            .cloned()
            .unwrap_or_default();
        self.cur_last_use_move_spans = self
            .last_use_move_spans
            .get(&f.name)
            .cloned()
            .unwrap_or_default();
        self.cur_fn_preemptible = llvm_fn_is_preemptible(f);
        self.active_arena_mark = None;

        let mut synth_stmts = f.body.stmts.clone();
        if let Some(tail) = &f.body.tail {
            synth_stmts.push(Stmt::Return {
                value: Some((**tail).clone()),
                span: f.body.span,
            });
        }
        let synth_body = Block {
            stmts: synth_stmts,
            tail: None,
            span: f.body.span,
        };
        let _ = self.lower_block(&synth_body, false, None)?;
        if !self.terminated {
            for fi in 0..layout.fields.len() {
                let dp = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = getelementptr inbounds i64, ptr %__sret_out, i64 {}\n  store i64 0, ptr {}, align 8\n",
                    dp, fi, dp
                ));
            }
            self.code.push_str("  ret void\n");
        }
        let fn_attrs = llvm_specialized_fn_attrs(f);
        let linkage = if self.cross_unit_linkage { "hidden " } else { "internal " };
        Ok(format!(
            "define {}void @{}({}){} {{\nentry:\n{}{}}}\n",
            linkage,
            llvm_sret_symbol(&f.name),
            param_list.join(", "),
            fn_attrs,
            self.entry_allocas,
            self.code
        ))
    }

    fn emit_opt_unboxed_fn(&mut self, f: &FnDecl) -> Result<String, String> {
        let mut param_list = Vec::new();
        for (i, p) in f.params.iter().enumerate() {
            let pname = format!("%arg_{}", i);
            param_list.push(format!("i64 {}", pname));
            let slot = self.fresh_var_slot(&p.name);
            self.code
                .push_str(&format!("  store i64 {}, ptr {}\n", pname, slot));
            self.var_types.insert(p.name.clone(), p.ty.clone());
            if self.type_is_rc(&p.ty) {
                self.borrowed_rc_vars.insert(p.name.clone());
            }
            if p.is_inout {
                self.inout_vars.insert(p.name.clone());
            }
        }
        self.fn_returns_rc = true;
        self.fn_ret_ty = f.ret_ty.clone();
        self.sret_out = None;
        self.opt_unboxed_ret = true;
        self.always_unique_vars = collect_always_unique_locals(&f.body);
        self.always_unique_fields.clear();
        if let Some(ne) = self.non_escaping_vars.get(&f.name) {
            self.always_unique_vars.extend(ne.iter().cloned());
        }
        self.cur_stack_promotable = self
            .stack_promotable_vars
            .get(&f.name)
            .cloned()
            .unwrap_or_default();
        self.cur_last_use_move_spans = self
            .last_use_move_spans
            .get(&f.name)
            .cloned()
            .unwrap_or_default();
        self.cur_fn_preemptible = llvm_fn_is_preemptible(f);
        self.active_arena_mark = None;

        let mut synth_stmts = f.body.stmts.clone();
        if let Some(tail) = &f.body.tail {
            synth_stmts.push(Stmt::Return {
                value: Some((**tail).clone()),
                span: f.body.span,
            });
        }
        let synth_body = Block {
            stmts: synth_stmts,
            tail: None,
            span: f.body.span,
        };
        let _ = self.lower_block(&synth_body, false, None)?;
        if !self.terminated {
            self.code
                .push_str("  ret { i1, i64 } { i1 false, i64 0 }\n");
        }
        let fn_attrs = llvm_specialized_fn_attrs(f);
        let linkage = if self.cross_unit_linkage { "hidden " } else { "internal " };
        Ok(format!(
            "define {}{{ i1, i64 }} @{}({}){} {{\nentry:\n{}{}}}\n",
            linkage,
            llvm_opt_unboxed_symbol(&f.name),
            param_list.join(", "),
            fn_attrs,
            self.entry_allocas,
            self.code
        ))
    }

    fn emit_record_parser(
        &mut self,
        rname: &str,
        layout: &LlvmRecordLayout,
    ) -> Result<String, String> {
        let mut param_list = Vec::new();
        for (i, fl) in layout.fields.iter().enumerate() {
            let pname = format!("%arg_{}", i);
            param_list.push(format!("i64 {}", pname));
            let slot = self.fresh_var_slot(&fl.name);
            self.code
                .push_str(&format!("  store i64 {}, ptr {}\n", pname, slot));
            self.var_types.insert(fl.name.clone(), fl.ty.clone());
            if fl.is_rc {
                self.borrowed_rc_vars.insert(fl.name.clone());
            }
        }

        for (idx, fl) in layout.fields.iter().enumerate() {
            for pred in &fl.preds {
                self.self_var = Some(fl.name.clone());
                let mut temps = Vec::new();
                let cv = self.lower_expr_borrowed(pred, &mut temps)?;
                self.flush_temps(&temps);
                self.self_var = None;
                let cond = self.fresh_tmp();
                let fail_l = self.fresh_lbl("pfail");
                let ok_l = self.fresh_lbl("pok");
                self.code.push_str(&format!(
                    "  {} = icmp ne i64 {}, 0\n  br i1 {}, label %{}, label %{}\n",
                    cond, cv, cond, ok_l, fail_l
                ));
                self.code.push_str(&format!("{}:\n", fail_l));
                let eo = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = call i64 @taut_rc_alloc(i64 {}, i64 1)\n  call void @__tn_slot_set_prim(i64 {}, i64 0, i64 {})\n  ret i64 {}\n",
                    eo, TAG_ERR, eo, idx + 1, eo
                ));
                self.code.push_str(&format!("{}:\n", ok_l));
            }
        }

        let rec_field_names: BTreeSet<String> =
            layout.fields.iter().map(|f| f.name.clone()).collect();
        for wc in &layout.where_clauses {
            let rewritten_wc = crate::rewrite_self_fields_to_idents(wc, &rec_field_names);
            let mut temps = Vec::new();
            let cv = self.lower_expr_borrowed(&rewritten_wc, &mut temps)?;
            self.flush_temps(&temps);
            let cond = self.fresh_tmp();
            let fail_l = self.fresh_lbl("wfail");
            let ok_l = self.fresh_lbl("wok");
            self.code.push_str(&format!(
                "  {} = icmp ne i64 {}, 0\n  br i1 {}, label %{}, label %{}\n",
                cond, cv, cond, ok_l, fail_l
            ));
            self.code.push_str(&format!("{}:\n", fail_l));
            let eo = self.fresh_tmp();
            self.code.push_str(&format!(
                "  {} = call i64 @taut_rc_alloc(i64 {}, i64 1)\n  call void @__tn_slot_set_prim(i64 {}, i64 0, i64 99)\n  ret i64 {}\n",
                eo, TAG_ERR, eo, eo
            ));
            self.code.push_str(&format!("{}:\n", ok_l));
        }

        let rec = self.fresh_tmp();
        self.code.push_str(&format!(
            "  {} = call i64 @taut_rc_alloc(i64 {}, i64 {})\n",
            rec,
            layout.tag,
            layout.fields.len()
        ));
        if layout.rc_mask != 0 {
            self.code.push_str(&format!(
                "  call void @__tn_rc_set_rc_mask(i64 {}, i64 {})\n",
                rec, layout.rc_mask
            ));
        }
        for (idx, fl) in layout.fields.iter().enumerate() {
            let slot = self.var_ptrs[&fl.name].clone();
            let mut fv = self.fresh_tmp();
            self.code
                .push_str(&format!("  {} = load i64, ptr {}\n", fv, slot));
            if fl.is_rc {
                let inc = self.fresh_tmp();
                self.code
                    .push_str(&format!("  {} = call i64 @__tn_rc_inc(i64 {})\n", inc, fv));
                fv = inc;
            }
            self.code.push_str(&format!(
                "  call void @__tn_slot_set_prim(i64 {}, i64 {}, i64 {})\n",
                rec, idx, fv
            ));
        }
        let ok_obj = self.fresh_tmp();
        self.code.push_str(&format!(
            "  {} = call i64 @taut_rc_alloc(i64 {}, i64 1)\n  call void @__tn_rc_set_rc_mask(i64 {}, i64 1)\n  call void @__tn_slot_set_prim(i64 {}, i64 0, i64 {})\n  ret i64 {}\n",
            ok_obj, TAG_OK, ok_obj, ok_obj, rec, ok_obj
        ));

        let linkage = if self.cross_unit_linkage { "hidden " } else { "internal " };
        Ok(format!(
            "define {}i64 @taut_fn_{}__parse({}) {{\nentry:\n{}{}}}\n",
            linkage,
            sanitize(rname),
            param_list.join(", "),
            self.entry_allocas,
            self.code
        ))
    }

    fn emit_async_fn(&mut self, f: &FnDecl) -> Result<String, String> {
        let fn_ret_tys: BTreeMap<String, Option<TypeExpr>> = self
            .fn_metas
            .iter()
            .map(|(k, m)| (k.clone(), m.ret_ty.clone()))
            .collect();
        let cfg = crate::async_cfg::build_async_cfg(
            f,
            self.alias_bases,
            self.record_names,
            self.enum_names,
            self.enum_tags,
            &fn_ret_tys,
        );
        let fn_returns_rc = f
            .ret_ty
            .as_ref()
            .is_some_and(|t| self.type_is_rc(t));
        self.fn_returns_rc = fn_returns_rc;
        self.fn_ret_ty = f.ret_ty.clone();
        self.var_types = cfg.var_types.clone();
        self.owned_rc_vars = cfg.rc_vars.clone();
        self.borrowed_rc_vars.clear();
        let sname = sanitize(&f.name);

        let mut ctor_params = Vec::new();
        let mut ctor_body = String::new();
        ctor_body.push_str(&format!(
            "  %pp = ptrtoint ptr @taut_fn_{}__poll to i64\n  %fr = call i64 @taut_async_frame_alloc(i64 {}, i64 %pp)\n",
            sname, cfg.total_slots
        ));
        if let Some((vname, slot)) = &cfg.rc_slot_overflow {
            return Err(format!(
                "E0705: async fn `{}` RC frame local `{}` at slot {} exceeds 64-slot inline RC mask limit",
                f.name, vname, slot
            ));
        }
        if cfg.rc_mask != 0 {
            ctor_body.push_str(&format!(
                "  call void @__tn_rc_set_rc_mask(i64 %fr, i64 {})\n",
                cfg.rc_mask as i64
            ));
        }
        for (i, p) in f.params.iter().enumerate() {
            ctor_params.push(format!("i64 %arg_{}", i));
            if cfg.rc_vars.contains(&p.name) {
                ctor_body.push_str(&format!(
                    "  %inc_{} = call i64 @__tn_rc_inc(i64 %arg_{})\n",
                    i, i
                ));
            }
            ctor_body.push_str(&format!(
                "  call void @__tn_slot_set_prim(i64 %fr, i64 {}, i64 %arg_{})\n",
                cfg.frame_slots[&p.name], i
            ));
        }
        ctor_body.push_str("  ret i64 %fr\n");
        let linkage = if self.cross_unit_linkage { "hidden " } else { "internal " };
        let ctor_ir = format!(
            "define {}i64 @taut_fn_{}({}) {{\nentry:\n{}}}\n\n",
            linkage,
            sname,
            ctor_params.join(", "),
            ctor_body
        );

        for (vname, &slot) in &cfg.frame_slots {
            let vp = self.ensure_var_slot(vname);
            let lv = self.fresh_tmp();
            self.code.push_str(&format!(
                "  {} = call i64 @__tn_slot_get(i64 %frame, i64 {})\n  store i64 {}, ptr {}\n",
                lv, slot, lv, vp
            ));
        }
        let cur_st = self.fresh_tmp();
        self.code
            .push_str(&format!("  {} = call i64 @__tn_slot_get(i64 %frame, i64 0)\n", cur_st));

        let mut poll_states: BTreeMap<usize, (i64, String)> = BTreeMap::new();
        let mut next_poll_state = 1i64;
        for (bi, blk) in cfg.blocks.iter().enumerate() {
            if matches!(blk.term, crate::async_cfg::AsyncCfgTerm::Await { .. }) {
                poll_states.insert(bi, (next_poll_state, format!("st_poll_{}", bi)));
                next_poll_state += 1;
            }
        }
        let done_lbl = "st_done".to_string();

        self.code
            .push_str(&format!("  switch i64 {}, label %{} [\n", cur_st, done_lbl));
        self.code.push_str("    i64 0, label %st_bb_0\n");
        for (pstate, plbl) in poll_states.values() {
            self.code
                .push_str(&format!("    i64 {}, label %{}\n", pstate, plbl));
        }
        self.code.push_str("  ]\n");
        self.code.push_str(&format!("{}:\n  ret i64 1\n", done_lbl));

        for (bi, blk) in cfg.blocks.iter().enumerate() {
            self.code.push_str(&format!("st_bb_{}:\n", bi));
            self.terminated = false;
            let sync_blk = Block {
                stmts: blk.stmts.clone(),
                tail: None,
                span: f.span,
            };
            let _ = self.lower_block(&sync_blk, false, None)?;
            if self.terminated {
                continue;
            }
            match &blk.term {
                crate::async_cfg::AsyncCfgTerm::Goto(target) => {
                    self.code.push_str(&format!("  br label %st_bb_{}\n", target));
                }
                crate::async_cfg::AsyncCfgTerm::Branch {
                    cond,
                    then_bb,
                    else_bb,
                } => {
                    let mut ctemps = Vec::new();
                    let cv = self.lower_expr_borrowed(cond, &mut ctemps)?;
                    if !self.terminated {
                        self.flush_temps(&ctemps);
                        let cmp = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = icmp ne i64 {}, 0\n  br i1 {}, label %st_bb_{}, label %st_bb_{}\n",
                            cmp, cv, cmp, then_bb, else_bb
                        ));
                    }
                }
                crate::async_cfg::AsyncCfgTerm::Await {
                    child_expr,
                    bind_var,
                    next_bb,
                } => {
                    let (pstate, plbl) = &poll_states[&bi];
                    for (vname, &slot) in &cfg.frame_slots {
                        let vp = self.var_ptrs[vname].clone();
                        let lv = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = load i64, ptr {}\n  call void @__tn_slot_set_prim(i64 %frame, i64 {}, i64 {})\n",
                            lv, vp, slot, lv
                        ));
                    }
                    let cframe = self.lower_expr_owned(child_expr, None)?;
                    if self.terminated {
                        continue;
                    }
                    self.code.push_str(&format!(
                        "  call void @__tn_slot_set_prim(i64 %frame, i64 3, i64 {})\n  call void @__tn_slot_set_prim(i64 %frame, i64 0, i64 {})\n  br label %{}\n",
                        cframe, pstate, plbl
                    ));

                    self.code.push_str(&format!("{}:\n", plbl));
                    self.terminated = false;
                    let cf = self.fresh_tmp();
                    let rdy = self.fresh_tmp();
                    let cmp = self.fresh_tmp();
                    let pend_l = self.fresh_lbl("pend");
                    let res_l = self.fresh_lbl("res");
                    self.code.push_str(&format!(
                        "  {} = call i64 @__tn_slot_get(i64 %frame, i64 3)\n  {} = call i64 @taut_async_poll_frame(i64 {})\n  {} = icmp ne i64 {}, 0\n  br i1 {}, label %{}, label %{}\n",
                        cf, rdy, cf, cmp, rdy, cmp, res_l, pend_l
                    ));
                    self.code.push_str(&format!("{}:\n  ret i64 0\n", pend_l));
                    self.code.push_str(&format!("{}:\n", res_l));
                    let cres = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = call i64 @__tn_slot_get(i64 {}, i64 2)\n  call void @__tn_rc_dec(i64 {})\n  call void @__tn_slot_set_prim(i64 %frame, i64 3, i64 0)\n",
                        cres, cf, cf
                    ));
                    if let Some(bname) = bind_var {
                        let slot = cfg.frame_slots[bname];
                        let vp = self.var_ptrs[bname].clone();
                        if cfg.rc_vars.contains(bname) {
                            let old_v = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = load i64, ptr {}\n  call void @__tn_slot_set_prim(i64 %frame, i64 {}, i64 {})\n  store i64 {}, ptr {}\n  call void @__tn_rc_dec(i64 {})\n",
                                old_v, vp, slot, cres, cres, vp, old_v
                            ));
                        } else {
                            self.code.push_str(&format!(
                                "  call void @__tn_slot_set_prim(i64 %frame, i64 {}, i64 {})\n  store i64 {}, ptr {}\n",
                                slot, cres, cres, vp
                            ));
                        }
                    }
                    self.code.push_str(&format!("  br label %st_bb_{}\n", next_bb));
                }
                crate::async_cfg::AsyncCfgTerm::Return(val_opt) => {
                    let fval = match val_opt {
                        Some(e) => {
                            if fn_returns_rc {
                                self.lower_expr_owned(e, f.ret_ty.as_ref())?
                            } else {
                                let mut temps = Vec::new();
                                let v = self.lower_expr_borrowed(e, &mut temps)?;
                                if !self.terminated {
                                    self.flush_temps(&temps);
                                }
                                v
                            }
                        }
                        None => "0".to_string(),
                    };
                    if self.terminated {
                        continue;
                    }
                    for (vname, &slot) in &cfg.frame_slots {
                        let vp = self.var_ptrs[vname].clone();
                        let lv = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = load i64, ptr {}\n  call void @__tn_slot_set_prim(i64 %frame, i64 {}, i64 {})\n",
                            lv, vp, slot, lv
                        ));
                    }
                    self.code.push_str(&format!(
                        "  call void @__tn_slot_set_prim(i64 %frame, i64 2, i64 {})\n  call void @__tn_slot_set_prim(i64 %frame, i64 0, i64 -1)\n  ret i64 1\n",
                        fval
                    ));
                }
            }
        }

        let poll_ir = format!(
            "define {}i64 @taut_fn_{}__poll(i64 %frame) {{\nentry:\n{}{}}}\n",
            linkage, sname, self.entry_allocas, self.code
        );
        Ok(format!("{}{}", ctor_ir, poll_ir))
    }

    fn load_ident_val(&mut self, s: &str) -> Result<String, String> {
        let slot = self
            .var_ptrs
            .get(s)
            .cloned()
            .ok_or_else(|| format!("undefined variable `{}` in LLVM codegen", s))?;
        if self.inout_vars.contains(s) {
            let ai = self.fresh_tmp();
            let ap = self.fresh_tmp();
            let v = self.fresh_tmp();
            self.code.push_str(&format!(
                "  {} = load i64, ptr {}\n  {} = inttoptr i64 {} to ptr\n  {} = load i64, ptr {}\n",
                ai, slot, ap, ai, v, ap
            ));
            Ok(v)
        } else {
            let v = self.fresh_tmp();
            self.code
                .push_str(&format!("  {} = load i64, ptr {}\n", v, slot));
            Ok(v)
        }
    }

    fn lower_block(
        &mut self,
        blk: &Block,
        want_owned_tail: bool,
        expected_tail_ty: Option<&TypeExpr>,
    ) -> Result<String, String> {
        let saved = self.save_lexical();
        let scope_idx = self.rc_scopes.len();
        self.rc_scopes.push(Vec::new());

        let mut last = "0".to_string();
        for (stmt_idx, stmt) in blk.stmts.iter().enumerate() {
            if self.terminated {
                break;
            }
            match stmt {
                Stmt::Let {
                    name, ty, value, is_mut, span, ..
                } => {
                    // Unboxed discarded `Option[Scalar]` call: `let _ = m.remove(k)` / `let _ = xs.pop()` -> ZERO heap alloc!
                    if name == "_" {
                        if let ExprKind::Call { callee, args } = &value.kind {
                            if let ExprKind::Ident(fname) = &callee.kind {
                                if self.opt_unboxed_fns.contains(fname) {
                                    let _ = self.emit_direct_call_common(
                                        fname,
                                        args,
                                        DirectCallMode::OptUnboxed,
                                    )?;
                                    continue;
                                }
                            }
                        }
                    }
                    let effective_ty = ty.clone().unwrap_or_else(|| self.infer_expr_type(value));
                    // Value-Layout Stack Promotion: non-escaping immutable small POD record bound
                    // from a `RecordLit`, an `__sret` call, or a flat `List[PodRecord]` index ->
                    // entry-block stack `TautObj` (`rc = -2`) with ZERO heap allocation & ZERO RC!
                    if !*is_mut && name != "_" {
                        if let Some(layout) = self.pod_record_elem_info(&effective_ty) {
                            let rhs_supports_stack = matches!(&value.kind, ExprKind::RecordLit { .. })
                                || matches!(
                                    &value.kind,
                                    ExprKind::Call { callee, .. }
                                    if matches!(&callee.kind, ExprKind::Ident(fname) if self.sret_pod_fns.get(fname).is_some_and(|l| l.tag == layout.tag && l.fields.len() == layout.fields.len()))
                                )
                                || matches!(
                                    &value.kind,
                                    ExprKind::Index { target, .. }
                                    if self.flat_pod_record_list_info(&self.infer_expr_type(target)).is_some_and(|l| l.tag == layout.tag && l.fields.len() == layout.fields.len())
                                );
                            if rhs_supports_stack
                                && (self.cur_stack_promotable.contains(name)
                                    || local_pod_is_stack_safe(
                                        name,
                                        &blk.stmts[stmt_idx + 1..],
                                        blk.tail.as_deref(),
                                        self.non_escaping_pod_params,
                                        &self.var_types,
                                        self.records,
                                        self.alias_bases,
                                    ))
                            {
                                let (obj, fields_ptr) = self.emit_alloc_stack_pod_record(&layout);
                                self.emit_eval_pod_into_fields_ptr(value, &fields_ptr, &layout)?;
                                if self.terminated {
                                    break;
                                }
                                let slot = self.fresh_var_slot(name);
                                let dbg = self.dbg_suffix(*span);
                                self.code.push_str(&format!(
                                    "  store i64 {}, ptr {}{}\n",
                                    obj, slot, dbg
                                ));
                                self.var_types.insert(name.clone(), effective_ty);
                                self.owned_rc_vars.remove(name);
                                self.borrowed_rc_vars.insert(name.clone());
                                continue;
                            }
                        }
                    }
                    // Tier-2 Stack Promotion fallback for larger scalar-only RecordLits (> 8 fields)
                    if self.cur_stack_promotable.contains(name) {
                        if let ExprKind::RecordLit {
                            name: rname,
                            fields,
                            ..
                        } = &value.kind
                        {
                            if let Some(layout) = self.records.get(rname).cloned() {
                                if layout.rc_mask == 0 && layout.c_layout.is_none() && !layout.has_drop {
                                    let nwords = 5 + layout.fields.len().max(1);
                                    self.slot_id += 1;
                                    let stk_arr = format!("%stkrec_{}", self.slot_id);
                                    self.entry_allocas.push_str(&format!(
                                        "  {} = alloca [{} x i64], align 8\n",
                                        stk_arr, nwords
                                    ));
                                    let obj = self.fresh_tmp();
                                    let p_rc = self.fresh_tmp();
                                    let p_tag = self.fresh_tmp();
                                    let p_len = self.fresh_tmp();
                                    let p_cap = self.fresh_tmp();
                                    let p_mask = self.fresh_tmp();
                                    self.code.push_str(&format!(
                                        "  {} = getelementptr inbounds [{} x i64], ptr {}, i64 0, i64 0\n  store i64 -2, ptr {}, align 8\n  {} = getelementptr inbounds [{} x i64], ptr {}, i64 0, i64 1\n  store i64 {}, ptr {}, align 8\n  {} = getelementptr inbounds [{} x i64], ptr {}, i64 0, i64 2\n  store i64 {}, ptr {}, align 8\n  {} = getelementptr inbounds [{} x i64], ptr {}, i64 0, i64 3\n  store i64 {}, ptr {}, align 8\n  {} = getelementptr inbounds [{} x i64], ptr {}, i64 0, i64 4\n  store i64 0, ptr {}, align 8\n",
                                        p_rc, nwords, stk_arr, p_rc,
                                        p_tag, nwords, stk_arr, layout.tag, p_tag,
                                        p_len, nwords, stk_arr, layout.fields.len(), p_len,
                                        p_cap, nwords, stk_arr, layout.fields.len().max(1), p_cap,
                                        p_mask, nwords, stk_arr, p_mask
                                    ));
                                    for (fname, fexpr) in fields {
                                        if let Some((idx, _)) = layout
                                            .fields
                                            .iter()
                                            .enumerate()
                                            .find(|(_, f)| f.name == *fname)
                                        {
                                            let mut temps = Vec::new();
                                            let fv = self.lower_expr_borrowed(fexpr, &mut temps)?;
                                            if self.terminated {
                                                break;
                                            }
                                            self.flush_temps(&temps);
                                            let fp = self.fresh_tmp();
                                            self.code.push_str(&format!(
                                                "  {} = getelementptr inbounds [{} x i64], ptr {}, i64 0, i64 {}\n  store i64 {}, ptr {}, align 8, !tbaa !10\n",
                                                fp, nwords, stk_arr, 5 + idx, fv, fp
                                            ));
                                        }
                                    }
                                    if self.terminated {
                                        break;
                                    }
                                    self.code.push_str(&format!(
                                        "  {} = ptrtoint ptr {} to i64\n",
                                        obj, stk_arr
                                    ));
                                    let slot = self.fresh_var_slot(name);
                                    let dbg = self.dbg_suffix(*span);
                                    self.code.push_str(&format!(
                                        "  store i64 {}, ptr {}{}\n",
                                        obj, slot, dbg
                                    ));
                                    self.var_types.insert(name.clone(), effective_ty);
                                    self.owned_rc_vars.remove(name);
                                    self.borrowed_rc_vars.insert(name.clone());
                                    continue;
                                }
                            }
                        }
                    }
                    let produces_rc = self.type_is_rc(&effective_ty) || self.expr_produces_rc(value);
                    let mut v = if produces_rc {
                        self.lower_expr_owned(value, ty.as_ref().or(Some(&effective_ty)))?
                    } else {
                        let mut temps = Vec::new();
                        let val = self.lower_expr_borrowed(value, &mut temps)?;
                        if !self.terminated {
                            self.flush_temps(&temps);
                        }
                        val
                    };
                    if self.terminated {
                        break;
                    }
                    if let Some(sk) = scalar_kind_of_ty(&effective_ty, self.alias_bases) {
                        if sk.is_int() {
                            v = self.normalize_scalar(&v, sk);
                        }
                    }
                    let slot = self.fresh_var_slot(name);
                    let dbg = self.dbg_suffix(*span);
                    self.code
                        .push_str(&format!("  store i64 {}, ptr {}{}\n", v, slot, dbg));

                    self.var_types.insert(name.clone(), effective_ty);
                    self.owned_rc_vars.remove(name);
                    self.borrowed_rc_vars.remove(name);
                    if produces_rc {
                        self.owned_rc_vars.insert(name.clone());
                        self.rc_scopes[scope_idx].push((name.clone(), slot));
                    }
                }
                Stmt::Assign {
                    target, op, value, ..
                } => match &target.kind {
                    ExprKind::Ident(name) => {
                        let consuming_push = *op == AssignOp::Set
                            && matches!(
                                &value.kind,
                                ExprKind::Call { callee, args }
                                if matches!(&callee.kind, ExprKind::Ident(f) if f == "push")
                                    && args.len() == 2
                                    && args.first().is_some_and(|a| matches!(&a.value.kind, ExprKind::Ident(s) if s == name))
                                    && expr_safe_for_consuming_in_place(&args[1].value, name)
                            );
                        let consuming_pop = *op == AssignOp::Set
                            && matches!(
                                &value.kind,
                                ExprKind::Call { callee, args }
                                if matches!(&callee.kind, ExprKind::Ident(f) if f == "list_pop_shrink")
                                    && args.len() == 1
                                    && args.first().is_some_and(|a| matches!(&a.value.kind, ExprKind::Ident(s) if s == name))
                            );
                        let consuming_cow = *op == AssignOp::Set
                            && matches!(
                                &value.kind,
                                ExprKind::Call { callee, args }
                                if matches!(&callee.kind, ExprKind::Ident(f) if is_consuming_cow_builtin(f))
                                    && !args.is_empty()
                                    && args.first().is_some_and(|a| matches!(&a.value.kind, ExprKind::Ident(s) if s == name))
                                    && args[1..].iter().all(|a| expr_safe_for_consuming_in_place(&a.value, name))
                            );
                        let consuming_in_place = consuming_push || consuming_pop || consuming_cow;
                        let target_ty = self.var_types.get(name).cloned();
                        let is_inout = self.inout_vars.contains(name);
                        let target_is_rc = self.owned_rc_vars.contains(name);
                        let inout_is_rc = is_inout
                            && target_ty.as_ref().is_some_and(|t| self.type_is_rc(t));
                        let rhs = if consuming_push {
                            let ExprKind::Call { args, .. } = &value.kind else {
                                unreachable!()
                            };
                            if let Some((vec_ty, elem_bytes, _)) = target_ty
                                .as_ref()
                                .and_then(|t| self.flat_simd_list_info(t))
                                .or_else(|| self.simd_elem_info(&self.infer_expr_type(&args[1].value)))
                            {
                                let xs_val = self.load_ident_val(name)?;
                                let mut temps = Vec::new();
                                let vv = self.lower_simd_vec_reg(&args[1].value, vec_ty, elem_bytes, &mut temps)?;
                                self.slot_id += 1;
                                let vslot = format!("%fpush_{}", self.slot_id);
                                self.entry_allocas
                                    .push_str(&format!("  {} = alloca {}, align 8\n", vslot, vec_ty));
                                let res = self.fresh_tmp();
                                let tag = if elem_bytes == 16 { 17 } else { 18 };
                                self.code.push_str(&format!(
                                    "  store {} {}, ptr {}, align 8\n  {} = call i64 @__tn_flat_list_push(i64 {}, i64 {}, i64 {}, ptr {})\n",
                                    vec_ty, vv, vslot, res, xs_val, tag, elem_bytes, vslot
                                ));
                                self.flush_temps(&temps);
                                res
                            } else if target_ty
                                .as_ref()
                                .and_then(|t| self.flat_scalar2_list_info(t))
                                .or_else(|| self.scalar2_elem_info(&self.infer_expr_type(&args[1].value)))
                                .is_some()
                            {
                                let xs_val = self.load_ident_val(name)?;
                                let mut temps = Vec::new();
                                let vv = self.lower_expr_borrowed(&args[1].value, &mut temps)?;
                                let v16 = self.fresh_tmp();
                                self.slot_id += 1;
                                let vslot = format!("%fs2push_{}", self.slot_id);
                                self.entry_allocas.push_str(&format!("  {} = alloca i16, align 2\n", vslot));
                                let res = self.fresh_tmp();
                                self.code.push_str(&format!(
                                    "  {} = trunc i64 {} to i16\n  store i16 {}, ptr {}, align 2\n  {} = call i64 @__tn_flat_list_push(i64 {}, i64 20, i64 2, ptr {})\n",
                                    v16, vv, v16, vslot, res, xs_val, vslot
                                ));
                                self.flush_temps(&temps);
                                res
                            } else if target_ty
                                .as_ref()
                                .and_then(|t| self.flat_scalar4_list_info(t))
                                .or_else(|| self.scalar4_elem_info(&self.infer_expr_type(&args[1].value)))
                                .is_some()
                            {
                                let xs_val = self.load_ident_val(name)?;
                                let mut temps = Vec::new();
                                let vv = self.lower_expr_borrowed(&args[1].value, &mut temps)?;
                                let v32 = self.fresh_tmp();
                                self.slot_id += 1;
                                let vslot = format!("%fs4push_{}", self.slot_id);
                                self.entry_allocas.push_str(&format!("  {} = alloca i32, align 4\n", vslot));
                                let res = self.fresh_tmp();
                                self.code.push_str(&format!(
                                    "  {} = trunc i64 {} to i32\n  store i32 {}, ptr {}, align 4\n  {} = call i64 @__tn_flat_list_push(i64 {}, i64 19, i64 4, ptr {})\n",
                                    v32, vv, v32, vslot, res, xs_val, vslot
                                ));
                                self.flush_temps(&temps);
                                res
                            } else if let Some(pod_lay) = target_ty
                                .as_ref()
                                .and_then(|t| self.flat_pod_record_list_info(t))
                                .or_else(|| self.pod_record_elem_info(&self.infer_expr_type(&args[1].value)))
                            {
                                let nfields = pod_lay.fields.len();
                                let elem_bytes = nfields * 8;
                                let xs_val = self.load_ident_val(name)?;
                                self.slot_id += 1;
                                let vslot = format!("%fpodpush_{}", self.slot_id);
                                self.entry_allocas.push_str(&format!(
                                    "  {} = alloca [{} x i64], align 8\n",
                                    vslot, nfields
                                ));
                                let fptr = self.fresh_tmp();
                                self.code.push_str(&format!(
                                    "  {} = getelementptr inbounds [{} x i64], ptr {}, i64 0, i64 0\n",
                                    fptr, nfields, vslot
                                ));
                                self.emit_eval_pod_into_fields_ptr(&args[1].value, &fptr, &pod_lay)?;
                                if self.terminated {
                                    break;
                                }
                                let res = self.fresh_tmp();
                                self.code.push_str(&format!(
                                    "  {} = call i64 @__tn_flat_pod_list_push(i64 {}, i64 {}, ptr {})\n",
                                    res, xs_val, elem_bytes, fptr
                                ));
                                res
                            } else {
                            let elem_is_rc = target_ty
                                .as_ref()
                                .and_then(|t| self.list_elem_ty(t))
                                .is_some_and(|et| self.type_is_rc(&et))
                                || self.expr_produces_rc(&args[1].value);
                            let xs_val = self.load_ident_val(name)?;
                            let val_v = if elem_is_rc {
                                self.code.push_str(&format!(
                                    "  call void @__tn_rc_set_rc_mask(i64 {}, i64 {})\n",
                                    xs_val, RC_MASK_ALL as i64
                                ));
                                self.lower_expr_owned(&args[1].value, None)?
                            } else {
                                let mut temps = Vec::new();
                                let v = self.lower_expr_borrowed(&args[1].value, &mut temps)?;
                                self.flush_temps(&temps);
                                v
                            };
                            let res = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = call i64 @__tn_list_push(i64 {}, i64 {})\n",
                                res, xs_val, val_v
                            ));
                            res
                            }
                        } else if consuming_pop {
                            let xs_val = self.load_ident_val(name)?;
                            let res = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = call i64 @__tn_list_pop_shrink(i64 {})\n",
                                res, xs_val
                            ));
                            res
                        } else if consuming_cow {
                            let ExprKind::Call { callee, args } = &value.kind else {
                                unreachable!()
                            };
                            let ExprKind::Ident(fname) = &callee.kind else {
                                unreachable!()
                            };
                            if fname == "simd_u8x16_set_lane" && args.len() == 3 {
                                let vh = self.load_ident_val(name)?;
                                let mut temps = Vec::new();
                                let idx = self.lower_expr_borrowed(&args[1].value, &mut temps)?;
                                let val = self.lower_expr_borrowed(&args[2].value, &mut temps)?;
                                let uniq = self.fresh_tmp();
                                let di = self.fresh_tmp();
                                let dp = self.fresh_tmp();
                                let ep = self.fresh_tmp();
                                let b8 = self.fresh_tmp();
                                self.code.push_str(&format!(
                                    "  {} = call i64 @__tn_rc_ensure_unique(i64 {})\n  {} = call i64 @__tn_cstruct_data_ptr(i64 {})\n  {} = inttoptr i64 {} to ptr\n  {} = getelementptr inbounds i8, ptr {}, i64 {}\n  {} = trunc i64 {} to i8\n  store i8 {}, ptr {}, align 1\n",
                                    uniq, vh, di, uniq, dp, di, ep, dp, idx, b8, val, b8, ep
                                ));
                                self.flush_temps(&temps);
                                uniq
                            } else {
                                let csym = *self
                                    .syscall_map
                                    .get(fname)
                                    .ok_or_else(|| format!("unknown cow builtin `{}`", fname))?;
                                let mut temps = Vec::new();
                                let mut avals = Vec::with_capacity(args.len());
                                avals.push(format!("i64 {}", self.load_ident_val(name)?));
                                for a in &args[1..] {
                                    avals.push(format!(
                                        "i64 {}",
                                        self.lower_expr_borrowed(&a.value, &mut temps)?
                                    ));
                                }
                                let res = self.fresh_tmp();
                                self.code.push_str(&format!(
                                    "  {} = call i64 @{}({})\n",
                                    res,
                                    csym,
                                    avals.join(", ")
                                ));
                                self.flush_temps(&temps);
                                res
                            }
                        } else if (target_is_rc || inout_is_rc) && *op == AssignOp::Set {
                            self.lower_expr_owned(value, target_ty.as_ref())?
                        } else {
                            let mut temps = Vec::new();
                            let v = self.lower_expr_borrowed(value, &mut temps)?;
                            if !self.terminated {
                                self.flush_temps(&temps);
                            }
                            v
                        };
                        if self.terminated {
                            break;
                        }
                        let slot = self
                            .var_ptrs
                            .get(name)
                            .cloned()
                            .ok_or_else(|| format!("undefined variable `{}` in LLVM assign", name))?;
                        let sk = target_ty
                            .as_ref()
                            .and_then(|t| scalar_kind_of_ty(t, self.alias_bases))
                            .or_else(|| self.scalar_kind_of_expr(value));
                        if target_is_rc && !consuming_in_place && !is_inout {
                            let old = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = load i64, ptr {}\n  store i64 {}, ptr {}\n  call void @__tn_rc_dec(i64 {})\n",
                                old, slot, rhs, slot, old
                            ));
                        } else if is_inout {
                            let ai = self.fresh_tmp();
                            let ap = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = load i64, ptr {}\n  {} = inttoptr i64 {} to ptr\n",
                                ai, slot, ap, ai
                            ));
                            if inout_is_rc && !consuming_in_place && *op == AssignOp::Set {
                                let old = self.fresh_tmp();
                                self.code.push_str(&format!(
                                    "  {} = load i64, ptr {}\n  store i64 {}, ptr {}\n  call void @__tn_rc_dec(i64 {})\n",
                                    old, ap, rhs, ap, old
                                ));
                            } else {
                                let is_flt = target_ty
                                    .as_ref()
                                    .is_some_and(|t| is_float_type_expr(t, self.alias_bases))
                                    || self.is_float_expr(value);
                                let new_v = if *op == AssignOp::Set {
                                    if let Some(k) = sk {
                                        if k.is_int() { self.normalize_scalar(&rhs, k) } else { rhs }
                                    } else {
                                        rhs
                                    }
                                } else {
                                    let cur = self.fresh_tmp();
                                    self.code.push_str(&format!("  {} = load i64, ptr {}\n", cur, ap));
                                    self.emit_compound_op(&cur, &rhs, *op, is_flt, sk)
                                };
                                self.code
                                    .push_str(&format!("  store i64 {}, ptr {}\n", new_v, ap));
                            }
                        } else {
                            let is_flt = target_ty
                                .as_ref()
                                .is_some_and(|t| is_float_type_expr(t, self.alias_bases))
                                || self.is_float_expr(value);
                            let new_v = if *op == AssignOp::Set {
                                if let Some(k) = sk {
                                    if k.is_int() { self.normalize_scalar(&rhs, k) } else { rhs }
                                } else {
                                    rhs
                                }
                            } else {
                                let cur = self.fresh_tmp();
                                self.code.push_str(&format!("  {} = load i64, ptr {}\n", cur, slot));
                                self.emit_compound_op(&cur, &rhs, *op, is_flt, sk)
                            };
                            self.code
                                .push_str(&format!("  store i64 {}, ptr {}\n", new_v, slot));
                        }
                    }
                    ExprKind::Field { target: obj, field } => {
                        if let ExprKind::Ident(vname) = &obj.kind {
                            let c_field_info = match resolve_alias_ty(&self.infer_expr_type(obj), self.alias_bases) {
                                TypeExpr::Named { name: rname, .. } => self
                                    .records
                                    .get(&rname)
                                    .and_then(|rl| rl.c_layout.as_ref())
                                    .and_then(|cl| cl.fields.iter().find(|f| f.name == *field))
                                    .cloned(),
                                _ => None,
                            };
                            if let Some(cfl) = c_field_info {
                                let mut temps = Vec::new();
                                let rhs = self.lower_expr_borrowed(value, &mut temps)?;
                                if self.terminated {
                                    break;
                                }
                                let cur_h = self.load_ident_val(vname)?;
                                let uniq = self.fresh_tmp();
                                self.code.push_str(&format!(
                                    "  {} = call i64 @__tn_rc_ensure_unique(i64 {})\n",
                                    uniq, cur_h
                                ));
                                let slot = self.var_ptrs[vname].clone();
                                if self.inout_vars.contains(vname) {
                                    let addr_i = self.fresh_tmp();
                                    let addr_p = self.fresh_tmp();
                                    self.code.push_str(&format!(
                                        "  {} = load i64, ptr {}\n  {} = inttoptr i64 {} to ptr\n  store i64 {}, ptr {}\n",
                                        addr_i, slot, addr_p, addr_i, uniq, addr_p
                                    ));
                                } else {
                                    self.code.push_str(&format!("  store i64 {}, ptr {}\n", uniq, slot));
                                }
                                let base = self.fresh_tmp();
                                self.code.push_str(&format!(
                                    "  {} = call i64 @__tn_cstruct_data_ptr(i64 {})\n",
                                    base, uniq
                                ));
                                let sk = scalar_kind_of_ty(&cfl.ty, self.alias_bases);
                                let is_flt = is_float_type_expr(&cfl.ty, self.alias_bases) || self.is_float_expr(value);
                                let new_fv = if *op == AssignOp::Set {
                                    rhs
                                } else {
                                    let cf = self.emit_mem_load(&base, cfl.byte_offset as i64, &cfl.ty, false)?;
                                    self.emit_compound_op(&cf, &rhs, *op, is_flt, sk)
                                };
                                self.emit_mem_store(&base, cfl.byte_offset as i64, &new_fv, &cfl.ty, false)?;
                                self.flush_temps(&temps);
                            } else {
                                let (fidx, fl) = self.resolve_field_layout(obj, field)?;
                                let field_is_rc = fl.as_ref().is_some_and(|f| f.is_rc);
                                let field_ty = fl.as_ref().map(|f| f.ty.clone());
                                let is_same_field = |e: &Expr| -> bool {
                                    matches!(
                                        &e.kind,
                                        ExprKind::Field { target: t, field: f }
                                        if f == field
                                            && matches!(&t.kind, ExprKind::Ident(vn) if vn == vname)
                                    )
                                };
                                let consuming_field_push = *op == AssignOp::Set
                                    && matches!(
                                        &value.kind,
                                        ExprKind::Call { callee, args }
                                        if matches!(&callee.kind, ExprKind::Ident(f) if f == "push")
                                            && args.len() == 2
                                            && is_same_field(&args[0].value)
                                            && expr_safe_for_consuming_in_place(&args[1].value, vname)
                                    );
                                let consuming_field_pop = *op == AssignOp::Set
                                    && matches!(
                                        &value.kind,
                                        ExprKind::Call { callee, args }
                                        if matches!(&callee.kind, ExprKind::Ident(f) if f == "list_pop_shrink")
                                            && args.len() == 1
                                            && is_same_field(&args[0].value)
                                    );
                                let consuming_field_cow = *op == AssignOp::Set
                                    && matches!(
                                        &value.kind,
                                        ExprKind::Call { callee, args }
                                        if matches!(&callee.kind, ExprKind::Ident(f) if is_consuming_cow_builtin(f) && self.syscall_map.contains_key(f))
                                            && !args.is_empty()
                                            && is_same_field(&args[0].value)
                                            && args[1..].iter().all(|a| expr_safe_for_consuming_in_place(&a.value, vname))
                                    );

                                let ensure_unique_field_owner = |this: &mut Self| -> String {
                                    let slot = this.var_ptrs[vname].clone();
                                    let is_inout = this.inout_vars.contains(vname);
                                    let cur_h = if is_inout {
                                        let addr_i = this.fresh_tmp();
                                        let addr_p = this.fresh_tmp();
                                        let val = this.fresh_tmp();
                                        this.code.push_str(&format!(
                                            "  {} = load i64, ptr {}\n  {} = inttoptr i64 {} to ptr\n  {} = load i64, ptr {}\n",
                                            addr_i, slot, addr_p, addr_i, val, addr_p
                                        ));
                                        val
                                    } else {
                                        let val = this.fresh_tmp();
                                        this.code
                                            .push_str(&format!("  {} = load i64, ptr {}\n", val, slot));
                                        val
                                    };
                                    let is_always_uniq = this.always_unique_vars.contains(vname)
                                        || this.cur_stack_promotable.contains(vname);
                                    if is_always_uniq {
                                        cur_h
                                    } else {
                                        let u = this.fresh_tmp();
                                        this.code.push_str(&format!(
                                            "  {} = call i64 @__tn_rc_ensure_unique(i64 {})\n",
                                            u, cur_h
                                        ));
                                        if is_inout {
                                            let addr_i = this.fresh_tmp();
                                            let addr_p = this.fresh_tmp();
                                            this.code.push_str(&format!(
                                                "  {} = load i64, ptr {}\n  {} = inttoptr i64 {} to ptr\n  store i64 {}, ptr {}\n",
                                                addr_i, slot, addr_p, addr_i, u, addr_p
                                            ));
                                        } else {
                                            this.code.push_str(&format!(
                                                "  store i64 {}, ptr {}\n",
                                                u, slot
                                            ));
                                        }
                                        u
                                    }
                                };

                                if consuming_field_push {
                                    let ExprKind::Call { args, .. } = &value.kind else {
                                        unreachable!()
                                    };
                                    if let Some((vec_ty, elem_bytes, _)) = field_ty
                                        .as_ref()
                                        .and_then(|t| self.flat_simd_list_info(t))
                                        .or_else(|| self.simd_elem_info(&self.infer_expr_type(&args[1].value)))
                                    {
                                        let mut temps = Vec::new();
                                        let vv = self.lower_simd_vec_reg(&args[1].value, vec_ty, elem_bytes, &mut temps)?;
                                        self.flush_temps(&temps);
                                        let uniq = ensure_unique_field_owner(self);
                                        let xs_val = self.fresh_tmp();
                                        self.code.push_str(&format!(
                                            "  {} = call i64 @__tn_slot_get(i64 {}, i64 {})\n",
                                            xs_val, uniq, fidx
                                        ));
                                        self.slot_id += 1;
                                        let vslot = format!("%ffpush_{}", self.slot_id);
                                        self.entry_allocas
                                            .push_str(&format!("  {} = alloca {}, align 8\n", vslot, vec_ty));
                                        let res = self.fresh_tmp();
                                        let tag = if elem_bytes == 16 { 17 } else { 18 };
                                        self.code.push_str(&format!(
                                            "  store {} {}, ptr {}, align 8\n  {} = call i64 @__tn_flat_list_push(i64 {}, i64 {}, i64 {}, ptr {})\n  call void @__tn_slot_set_prim(i64 {}, i64 {}, i64 {})\n",
                                            vec_ty, vv, vslot, res, xs_val, tag, elem_bytes, vslot, uniq, fidx, res
                                        ));
                                    } else if field_ty
                                        .as_ref()
                                        .and_then(|t| self.flat_scalar2_list_info(t))
                                        .or_else(|| self.scalar2_elem_info(&self.infer_expr_type(&args[1].value)))
                                        .is_some()
                                    {
                                        let mut temps = Vec::new();
                                        let vv = self.lower_expr_borrowed(&args[1].value, &mut temps)?;
                                        self.flush_temps(&temps);
                                        let uniq = ensure_unique_field_owner(self);
                                        let xs_val = self.fresh_tmp();
                                        self.code.push_str(&format!(
                                            "  {} = call i64 @__tn_slot_get(i64 {}, i64 {})\n",
                                            xs_val, uniq, fidx
                                        ));
                                        let v16 = self.fresh_tmp();
                                        self.slot_id += 1;
                                        let vslot = format!("%ffs2push_{}", self.slot_id);
                                        self.entry_allocas.push_str(&format!("  {} = alloca i16, align 2\n", vslot));
                                        let res = self.fresh_tmp();
                                        self.code.push_str(&format!(
                                            "  {} = trunc i64 {} to i16\n  store i16 {}, ptr {}, align 2\n  {} = call i64 @__tn_flat_list_push(i64 {}, i64 20, i64 2, ptr {})\n  call void @__tn_slot_set_prim(i64 {}, i64 {}, i64 {})\n",
                                            v16, vv, v16, vslot, res, xs_val, vslot, uniq, fidx, res
                                        ));
                                    } else if field_ty
                                        .as_ref()
                                        .and_then(|t| self.flat_scalar4_list_info(t))
                                        .or_else(|| self.scalar4_elem_info(&self.infer_expr_type(&args[1].value)))
                                        .is_some()
                                    {
                                        let mut temps = Vec::new();
                                        let vv = self.lower_expr_borrowed(&args[1].value, &mut temps)?;
                                        self.flush_temps(&temps);
                                        let uniq = ensure_unique_field_owner(self);
                                        let xs_val = self.fresh_tmp();
                                        self.code.push_str(&format!(
                                            "  {} = call i64 @__tn_slot_get(i64 {}, i64 {})\n",
                                            xs_val, uniq, fidx
                                        ));
                                        let v32 = self.fresh_tmp();
                                        self.slot_id += 1;
                                        let vslot = format!("%ffs4push_{}", self.slot_id);
                                        self.entry_allocas.push_str(&format!("  {} = alloca i32, align 4\n", vslot));
                                        let res = self.fresh_tmp();
                                        self.code.push_str(&format!(
                                            "  {} = trunc i64 {} to i32\n  store i32 {}, ptr {}, align 4\n  {} = call i64 @__tn_flat_list_push(i64 {}, i64 19, i64 4, ptr {})\n  call void @__tn_slot_set_prim(i64 {}, i64 {}, i64 {})\n",
                                            v32, vv, v32, vslot, res, xs_val, vslot, uniq, fidx, res
                                        ));
                                    } else if let Some(pod_lay) = field_ty
                                        .as_ref()
                                        .and_then(|t| self.flat_pod_record_list_info(t))
                                        .or_else(|| self.pod_record_elem_info(&self.infer_expr_type(&args[1].value)))
                                    {
                                        let nfields = pod_lay.fields.len();
                                        let elem_bytes = nfields * 8;
                                        self.slot_id += 1;
                                        let vslot = format!("%ffpodpush_{}", self.slot_id);
                                        self.entry_allocas.push_str(&format!(
                                            "  {} = alloca [{} x i64], align 8\n",
                                            vslot, nfields
                                        ));
                                        let fptr = self.fresh_tmp();
                                        self.code.push_str(&format!(
                                            "  {} = getelementptr inbounds [{} x i64], ptr {}, i64 0, i64 0\n",
                                            fptr, nfields, vslot
                                        ));
                                        self.emit_eval_pod_into_fields_ptr(&args[1].value, &fptr, &pod_lay)?;
                                        if self.terminated {
                                            break;
                                        }
                                        let uniq = ensure_unique_field_owner(self);
                                        let xs_val = self.fresh_tmp();
                                        self.code.push_str(&format!(
                                            "  {} = call i64 @__tn_slot_get(i64 {}, i64 {})\n",
                                            xs_val, uniq, fidx
                                        ));
                                        let res = self.fresh_tmp();
                                        self.code.push_str(&format!(
                                            "  {} = call i64 @__tn_flat_pod_list_push(i64 {}, i64 {}, ptr {})\n  call void @__tn_slot_set_prim(i64 {}, i64 {}, i64 {})\n",
                                            res, xs_val, elem_bytes, fptr, uniq, fidx, res
                                        ));
                                    } else {
                                        let elem_is_rc = field_ty
                                            .as_ref()
                                            .and_then(|t| self.list_elem_ty(t))
                                            .is_some_and(|et| self.type_is_rc(&et))
                                            || self.expr_produces_rc(&args[1].value);
                                        let val_v = if elem_is_rc {
                                            self.lower_expr_owned(&args[1].value, None)?
                                        } else {
                                            let mut temps = Vec::new();
                                            let v = self.lower_expr_borrowed(&args[1].value, &mut temps)?;
                                            self.flush_temps(&temps);
                                            v
                                        };
                                        let uniq = ensure_unique_field_owner(self);
                                        let xs_val = self.fresh_tmp();
                                        self.code.push_str(&format!(
                                            "  {} = call i64 @__tn_slot_get(i64 {}, i64 {})\n",
                                            xs_val, uniq, fidx
                                        ));
                                        if elem_is_rc {
                                            self.code.push_str(&format!(
                                                "  call void @__tn_rc_set_rc_mask(i64 {}, i64 {})\n",
                                                xs_val, RC_MASK_ALL as i64
                                            ));
                                        }
                                        let res = self.fresh_tmp();
                                        self.code.push_str(&format!(
                                            "  {} = call i64 @__tn_list_push(i64 {}, i64 {})\n  call void @__tn_slot_set_prim(i64 {}, i64 {}, i64 {})\n",
                                            res, xs_val, val_v, uniq, fidx, res
                                        ));
                                    }
                                } else if consuming_field_pop {
                                    let uniq = ensure_unique_field_owner(self);
                                    let xs_val = self.fresh_tmp();
                                    let res = self.fresh_tmp();
                                    self.code.push_str(&format!(
                                        "  {} = call i64 @__tn_slot_get(i64 {}, i64 {})\n  {} = call i64 @__tn_list_pop_shrink(i64 {})\n  call void @__tn_slot_set_prim(i64 {}, i64 {}, i64 {})\n",
                                        xs_val, uniq, fidx, res, xs_val, uniq, fidx, res
                                    ));
                                } else if consuming_field_cow {
                                    let ExprKind::Call { callee, args } = &value.kind else {
                                        unreachable!()
                                    };
                                    let ExprKind::Ident(fname) = &callee.kind else {
                                        unreachable!()
                                    };
                                    let csym = *self
                                        .syscall_map
                                        .get(fname)
                                        .ok_or_else(|| format!("unknown cow builtin `{}`", fname))?;
                                    let mut temps = Vec::new();
                                    let mut tail_vals = Vec::with_capacity(args.len().saturating_sub(1));
                                    for a in &args[1..] {
                                        tail_vals.push(self.lower_expr_borrowed(&a.value, &mut temps)?);
                                    }
                                    self.flush_temps(&temps);
                                    let uniq = ensure_unique_field_owner(self);
                                    let xs_val = self.fresh_tmp();
                                    self.code.push_str(&format!(
                                        "  {} = call i64 @__tn_slot_get(i64 {}, i64 {})\n",
                                        xs_val, uniq, fidx
                                    ));
                                    let mut avals = Vec::with_capacity(args.len());
                                    avals.push(format!("i64 {}", xs_val));
                                    for tv in tail_vals {
                                        avals.push(format!("i64 {}", tv));
                                    }
                                    let res = self.fresh_tmp();
                                    self.code.push_str(&format!(
                                        "  {} = call i64 @{}({})\n  call void @__tn_slot_set_prim(i64 {}, i64 {}, i64 {})\n",
                                        res, csym, avals.join(", "), uniq, fidx, res
                                    ));
                                } else {
                                    let rhs = if field_is_rc && *op == AssignOp::Set {
                                        self.lower_expr_owned(value, field_ty.as_ref())?
                                    } else {
                                        let mut temps = Vec::new();
                                        let v = self.lower_expr_borrowed(value, &mut temps)?;
                                        if !self.terminated {
                                            self.flush_temps(&temps);
                                        }
                                        v
                                    };
                                    if self.terminated {
                                        break;
                                    }
                                    let uniq = ensure_unique_field_owner(self);
                                    let sk = field_ty.as_ref().and_then(|t| scalar_kind_of_ty(t, self.alias_bases));
                                    let is_flt = field_ty
                                        .as_ref()
                                        .is_some_and(|t| is_float_type_expr(t, self.alias_bases))
                                        || self.is_float_expr(value);
                                    let new_fv = if *op == AssignOp::Set {
                                        rhs
                                    } else {
                                        let cf = self.fresh_tmp();
                                        self.code.push_str(&format!(
                                            "  {} = call i64 @__tn_slot_get(i64 {}, i64 {})\n",
                                            cf, uniq, fidx
                                        ));
                                        self.emit_compound_op(&cf, &rhs, *op, is_flt, sk)
                                    };
                                    let setter = if *op != AssignOp::Set {
                                        "@__tn_slot_set_prim"
                                    } else if let Some(ref f) = fl {
                                        if f.is_rc {
                                            "@__tn_slot_set_rc"
                                        } else {
                                            "@__tn_slot_set_prim"
                                        }
                                    } else {
                                        "@taut_rc_set_field"
                                    };
                                    self.code.push_str(&format!(
                                        "  call void {}(i64 {}, i64 {}, i64 {})\n",
                                        setter, uniq, fidx, new_fv
                                    ));
                                }
                            }
                        } else {
                            // Arbitrary-depth nested field assignment (`a.b.c = val`, `a.b.c += val`)
                            // with full Perceus COW uniqueness cascade down the ownership chain!
                            let mut rev_steps: Vec<(&Expr, &str)> = vec![(obj, field.as_str())];
                            let mut cur_e: &Expr = obj;
                            let root_var: Option<String> = loop {
                                match &cur_e.kind {
                                    ExprKind::Ident(vn) => break Some(vn.clone()),
                                    ExprKind::Field { target: parent, field: pf } => {
                                        rev_steps.push((parent, pf.as_str()));
                                        cur_e = parent;
                                    }
                                    _ => break None,
                                }
                            };
                            let Some(vname) = root_var else {
                                return Err("unsupported nested field assignment target in LLVM codegen".into());
                            };
                            rev_steps.reverse();
                            let mut resolved = Vec::with_capacity(rev_steps.len());
                            for (step_obj, step_field) in rev_steps {
                                resolved.push(self.resolve_field_layout(step_obj, step_field)?);
                            }
                            let (leaf_fidx, leaf_fl) = resolved.pop().unwrap();
                            let leaf_is_rc = leaf_fl.as_ref().is_some_and(|f| f.is_rc);
                            let leaf_ty = leaf_fl.as_ref().map(|f| f.ty.clone());
                            let rhs = if leaf_is_rc && *op == AssignOp::Set {
                                self.lower_expr_owned(value, leaf_ty.as_ref())?
                            } else {
                                let mut temps = Vec::new();
                                let v = self.lower_expr_borrowed(value, &mut temps)?;
                                if !self.terminated {
                                    self.flush_temps(&temps);
                                }
                                v
                            };
                            if self.terminated {
                                break;
                            }
                            // Ensure unique root owner and update root slot
                            let cur_root = self.load_ident_val(&vname)?;
                            let mut cur_h = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = call i64 @__tn_rc_ensure_unique(i64 {})\n",
                                cur_h, cur_root
                            ));
                            let rslot = self.var_ptrs[&vname].clone();
                            if self.inout_vars.contains(&vname) {
                                let ai = self.fresh_tmp();
                                let ap = self.fresh_tmp();
                                self.code.push_str(&format!(
                                    "  {} = load i64, ptr {}\n  {} = inttoptr i64 {} to ptr\n  store i64 {}, ptr {}\n",
                                    ai, rslot, ap, ai, cur_h, ap
                                ));
                            } else {
                                self.code
                                    .push_str(&format!("  store i64 {}, ptr {}\n", cur_h, rslot));
                            }
                            // Cascade COW uniqueness through each intermediate record field
                            for (mid_fidx, _) in resolved {
                                let child = self.fresh_tmp();
                                let uniq_child = self.fresh_tmp();
                                self.code.push_str(&format!(
                                    "  {} = call i64 @__tn_slot_get(i64 {}, i64 {})\n  {} = call i64 @__tn_rc_ensure_unique(i64 {})\n  call void @__tn_slot_set_prim(i64 {}, i64 {}, i64 {})\n",
                                    child, cur_h, mid_fidx,
                                    uniq_child, child,
                                    cur_h, mid_fidx, uniq_child
                                ));
                                cur_h = uniq_child;
                            }
                            let sk = leaf_ty.as_ref().and_then(|t| scalar_kind_of_ty(t, self.alias_bases));
                            let is_flt = leaf_ty
                                .as_ref()
                                .is_some_and(|t| is_float_type_expr(t, self.alias_bases))
                                || self.is_float_expr(value);
                            let new_fv = if *op == AssignOp::Set {
                                rhs
                            } else {
                                let cf = self.fresh_tmp();
                                self.code.push_str(&format!(
                                    "  {} = call i64 @__tn_slot_get(i64 {}, i64 {})\n",
                                    cf, cur_h, leaf_fidx
                                ));
                                self.emit_compound_op(&cf, &rhs, *op, is_flt, sk)
                            };
                            let setter = if *op != AssignOp::Set {
                                "@__tn_slot_set_prim"
                            } else if leaf_is_rc {
                                "@__tn_slot_set_rc"
                            } else {
                                "@__tn_slot_set_prim"
                            };
                            self.code.push_str(&format!(
                                "  call void {}(i64 {}, i64 {}, i64 {})\n",
                                setter, cur_h, leaf_fidx, new_fv
                            ));
                        }
                    }
                    ExprKind::Index {
                        target: list_expr,
                        index,
                    } => {
                        let mut idx_temps = Vec::new();
                        let idx_v = self.lower_expr_borrowed(index, &mut idx_temps)?;
                        if self.terminated {
                            break;
                        }
                        self.flush_temps(&idx_temps);
                        match &list_expr.kind {
                            ExprKind::Ident(vname) => {
                                let arr_info = self
                                    .var_types
                                    .get(vname)
                                    .cloned()
                                    .and_then(|t| self.array_layout(&t));
                                if let Some((elem_ty, _len, stride, false)) = arr_info {
                                    let mut temps = Vec::new();
                                    let rhs = self.lower_expr_borrowed(value, &mut temps)?;
                                    if self.terminated {
                                        break;
                                    }
                                    let cur_arr = self.load_ident_val(vname)?;
                                    let uniq_arr = self.fresh_tmp();
                                    self.code.push_str(&format!(
                                        "  {} = call i64 @__tn_rc_ensure_unique(i64 {})\n",
                                        uniq_arr, cur_arr
                                    ));
                                    let vslot = self.var_ptrs[vname].clone();
                                    if self.inout_vars.contains(vname) {
                                        let ai = self.fresh_tmp();
                                        let ap = self.fresh_tmp();
                                        self.code.push_str(&format!(
                                            "  {} = load i64, ptr {}\n  {} = inttoptr i64 {} to ptr\n  store i64 {}, ptr {}\n",
                                            ai, vslot, ap, ai, uniq_arr, ap
                                        ));
                                    } else {
                                        self.code.push_str(&format!(
                                            "  store i64 {}, ptr {}\n",
                                            uniq_arr, vslot
                                        ));
                                    }
                                    let base = self.fresh_tmp();
                                    let boff = self.fresh_tmp();
                                    let eptr = self.fresh_tmp();
                                    self.code.push_str(&format!(
                                        "  {} = call i64 @__tn_cstruct_data_ptr(i64 {})\n  {} = mul i64 {}, {}\n  {} = add i64 {}, {}\n",
                                        base, uniq_arr, boff, idx_v, stride, eptr, base, boff
                                    ));
                                    let sk = scalar_kind_of_ty(&elem_ty, self.alias_bases);
                                    let is_flt = is_float_type_expr(&elem_ty, self.alias_bases) || self.is_float_expr(value);
                                    let new_val = if *op == AssignOp::Set {
                                        rhs
                                    } else {
                                        let ce = self.emit_mem_load(&eptr, 0, &elem_ty, false)?;
                                        self.emit_compound_op(&ce, &rhs, *op, is_flt, sk)
                                    };
                                    self.emit_mem_store(&eptr, 0, &new_val, &elem_ty, false)?;
                                    self.flush_temps(&temps);
                                } else if let Some((vec_ty, elem_bytes, _)) = self
                                    .var_types
                                    .get(vname)
                                    .and_then(|t| self.flat_simd_list_info(t))
                                {
                                    // Unboxed contiguous flat `List[SimdVec]` element store (zero heap boxing!)
                                    let mut temps = Vec::new();
                                    let vv = self.lower_simd_vec_reg(value, vec_ty, elem_bytes, &mut temps)?;
                                    if self.terminated {
                                        break;
                                    }
                                    let cur_list = self.load_ident_val(vname)?;
                                    let is_always_uniq = self.always_unique_vars.contains(vname);
                                    let uniq_list = if is_always_uniq {
                                        cur_list
                                    } else {
                                        let u = self.fresh_tmp();
                                        self.code.push_str(&format!(
                                            "  {} = call i64 @__tn_rc_ensure_unique(i64 {})\n",
                                            u, cur_list
                                        ));
                                        let vslot = self.var_ptrs[vname].clone();
                                        if self.inout_vars.contains(vname) {
                                            let ai = self.fresh_tmp();
                                            let ap = self.fresh_tmp();
                                            self.code.push_str(&format!(
                                                "  {} = load i64, ptr {}\n  {} = inttoptr i64 {} to ptr\n  store i64 {}, ptr {}\n",
                                                ai, vslot, ap, ai, u, ap
                                            ));
                                        } else {
                                            self.code.push_str(&format!(
                                                "  store i64 {}, ptr {}\n",
                                                u, vslot
                                            ));
                                        }
                                        u
                                    };
                                    let base = self.fresh_tmp();
                                    let data = self.fresh_tmp();
                                    let ep = self.fresh_tmp();
                                    if self.proved_safe_indices.contains(&target.span.start) {
                                        self.code.push_str(&format!(
                                            "  {} = inttoptr i64 {} to ptr\n  {} = getelementptr inbounds i8, ptr {}, i64 40\n  {} = getelementptr inbounds {}, ptr {}, i64 {}\n  store {} {}, ptr {}, align 8, !tbaa !10\n",
                                            base, uniq_list, data, base, ep, vec_ty, data, idx_v, vec_ty, vv, ep
                                        ));
                                    } else {
                                        let ok_l = self.fresh_lbl("fset_ok");
                                        let end_l = self.fresh_lbl("fset_end");
                                        let lp = self.fresh_tmp();
                                        let len_v = self.fresh_tmp();
                                        let in_b = self.fresh_tmp();
                                        self.code.push_str(&format!(
                                            "  {} = inttoptr i64 {} to ptr\n  {} = getelementptr inbounds i8, ptr {}, i64 16\n  {} = load i64, ptr {}, align 8, !tbaa !8\n  {} = icmp ult i64 {}, {}\n  br i1 {}, label %{}, label %{}\n{}:\n  {} = getelementptr inbounds i8, ptr {}, i64 40\n  {} = getelementptr inbounds {}, ptr {}, i64 {}\n  store {} {}, ptr {}, align 8, !tbaa !10\n  br label %{}\n{}:\n",
                                            base, uniq_list, lp, base, len_v, lp, in_b, idx_v, len_v, in_b, ok_l, end_l,
                                            ok_l, data, base, ep, vec_ty, data, idx_v, vec_ty, vv, ep, end_l, end_l
                                        ));
                                    }
                                    self.flush_temps(&temps);
                                } else if let Some(is_signed) = self
                                    .var_types
                                    .get(vname)
                                    .and_then(|t| self.flat_scalar2_list_info(t))
                                {
                                    let elem_ty = self
                                        .var_types
                                        .get(vname)
                                        .and_then(|t| self.list_elem_ty(t));
                                    let mut temps = Vec::new();
                                    let rhs = self.lower_expr_borrowed(value, &mut temps)?;
                                    if self.terminated {
                                        break;
                                    }
                                    let cur_list = self.load_ident_val(vname)?;
                                    let is_always_uniq = self.always_unique_vars.contains(vname);
                                    let uniq_list = if is_always_uniq {
                                        cur_list
                                    } else {
                                        let u = self.fresh_tmp();
                                        self.code.push_str(&format!(
                                            "  {} = call i64 @__tn_rc_ensure_unique(i64 {})\n",
                                            u, cur_list
                                        ));
                                        let vslot = self.var_ptrs[vname].clone();
                                        if self.inout_vars.contains(vname) {
                                            let ai = self.fresh_tmp();
                                            let ap = self.fresh_tmp();
                                            self.code.push_str(&format!(
                                                "  {} = load i64, ptr {}\n  {} = inttoptr i64 {} to ptr\n  store i64 {}, ptr {}\n",
                                                ai, vslot, ap, ai, u, ap
                                            ));
                                        } else {
                                            self.code.push_str(&format!(
                                                "  store i64 {}, ptr {}\n",
                                                u, vslot
                                            ));
                                        }
                                        u
                                    };
                                    let is_safe = self.proved_safe_indices.contains(&target.span.start);
                                    let final_v = if *op == AssignOp::Set {
                                        rhs
                                    } else {
                                        let cur = self.emit_flat_scalar2_load(&uniq_list, &idx_v, is_signed, is_safe);
                                        let sk = elem_ty.as_ref().and_then(|t| scalar_kind_of_ty(t, self.alias_bases));
                                        let is_flt = elem_ty.as_ref().is_some_and(|t| is_float_type_expr(t, self.alias_bases));
                                        self.emit_compound_op(&cur, &rhs, *op, is_flt, sk)
                                    };
                                    self.emit_flat_scalar2_store(&uniq_list, &idx_v, &final_v, is_safe);
                                    self.flush_temps(&temps);
                                } else if let Some(is_signed) = self
                                    .var_types
                                    .get(vname)
                                    .and_then(|t| self.flat_scalar4_list_info(t))
                                {
                                    let elem_ty = self
                                        .var_types
                                        .get(vname)
                                        .and_then(|t| self.list_elem_ty(t));
                                    let mut temps = Vec::new();
                                    let rhs = self.lower_expr_borrowed(value, &mut temps)?;
                                    if self.terminated {
                                        break;
                                    }
                                    let cur_list = self.load_ident_val(vname)?;
                                    let is_always_uniq = self.always_unique_vars.contains(vname);
                                    let uniq_list = if is_always_uniq {
                                        cur_list
                                    } else {
                                        let u = self.fresh_tmp();
                                        self.code.push_str(&format!(
                                            "  {} = call i64 @__tn_rc_ensure_unique(i64 {})\n",
                                            u, cur_list
                                        ));
                                        let vslot = self.var_ptrs[vname].clone();
                                        if self.inout_vars.contains(vname) {
                                            let ai = self.fresh_tmp();
                                            let ap = self.fresh_tmp();
                                            self.code.push_str(&format!(
                                                "  {} = load i64, ptr {}\n  {} = inttoptr i64 {} to ptr\n  store i64 {}, ptr {}\n",
                                                ai, vslot, ap, ai, u, ap
                                            ));
                                        } else {
                                            self.code.push_str(&format!(
                                                "  store i64 {}, ptr {}\n",
                                                u, vslot
                                            ));
                                        }
                                        u
                                    };
                                    let is_safe = self.proved_safe_indices.contains(&target.span.start);
                                    let final_v = if *op == AssignOp::Set {
                                        rhs
                                    } else {
                                        let cur = self.emit_flat_scalar4_load(&uniq_list, &idx_v, is_signed, is_safe);
                                        let sk = elem_ty.as_ref().and_then(|t| scalar_kind_of_ty(t, self.alias_bases));
                                        let is_flt = elem_ty.as_ref().is_some_and(|t| is_float_type_expr(t, self.alias_bases));
                                        self.emit_compound_op(&cur, &rhs, *op, is_flt, sk)
                                    };
                                    self.emit_flat_scalar4_store(&uniq_list, &idx_v, &final_v, is_safe);
                                    self.flush_temps(&temps);
                                } else if let Some(pod_lay) = self
                                    .var_types
                                    .get(vname)
                                    .and_then(|t| self.flat_pod_record_list_info(t))
                                {
                                    let nfields = pod_lay.fields.len();
                                    self.slot_id += 1;
                                    let tmp_arr = format!("%fpodst_{}", self.slot_id);
                                    self.entry_allocas.push_str(&format!(
                                        "  {} = alloca [{} x i64], align 8\n",
                                        tmp_arr, nfields
                                    ));
                                    let fptr = self.fresh_tmp();
                                    self.code.push_str(&format!(
                                        "  {} = getelementptr inbounds [{} x i64], ptr {}, i64 0, i64 0\n",
                                        fptr, nfields, tmp_arr
                                    ));
                                    self.emit_eval_pod_into_fields_ptr(value, &fptr, &pod_lay)?;
                                    if self.terminated {
                                        break;
                                    }
                                    let cur_list = self.load_ident_val(vname)?;
                                    let is_always_uniq = self.always_unique_vars.contains(vname);
                                    let uniq_list = if is_always_uniq {
                                        cur_list
                                    } else {
                                        let u = self.fresh_tmp();
                                        self.code.push_str(&format!(
                                            "  {} = call i64 @__tn_rc_ensure_unique(i64 {})\n",
                                            u, cur_list
                                        ));
                                        let vslot = self.var_ptrs[vname].clone();
                                        if self.inout_vars.contains(vname) {
                                            let ai = self.fresh_tmp();
                                            let ap = self.fresh_tmp();
                                            self.code.push_str(&format!(
                                                "  {} = load i64, ptr {}\n  {} = inttoptr i64 {} to ptr\n  store i64 {}, ptr {}\n",
                                                ai, vslot, ap, ai, u, ap
                                            ));
                                        } else {
                                            self.code.push_str(&format!(
                                                "  store i64 {}, ptr {}\n",
                                                u, vslot
                                            ));
                                        }
                                        u
                                    };
                                    let is_safe = self.proved_safe_indices.contains(&target.span.start);
                                    self.emit_flat_pod_store_from_fields_ptr(
                                        &uniq_list, &idx_v, &fptr, nfields, is_safe,
                                    );
                                } else {
                                    let elem_ty = self
                                        .var_types
                                        .get(vname)
                                        .and_then(|t| self.list_elem_ty(t));
                                    let elem_is_rc = elem_ty
                                        .as_ref()
                                        .is_some_and(|et| self.type_is_rc(et))
                                        || self.expr_produces_rc(value);
                                    let rhs = if elem_is_rc && *op == AssignOp::Set {
                                        self.lower_expr_owned(value, elem_ty.as_ref())?
                                    } else {
                                        let mut temps = Vec::new();
                                        let v = self.lower_expr_borrowed(value, &mut temps)?;
                                        if !self.terminated {
                                            self.flush_temps(&temps);
                                        }
                                        v
                                    };
                                    if self.terminated {
                                        break;
                                    }
                                    let cur_list = self.load_ident_val(vname)?;
                                    let is_always_uniq = self.always_unique_vars.contains(vname);
                                    let uniq_list = if is_always_uniq {
                                        cur_list
                                    } else {
                                        let u = self.fresh_tmp();
                                        self.code.push_str(&format!(
                                            "  {} = call i64 @__tn_rc_ensure_unique(i64 {})\n",
                                            u, cur_list
                                        ));
                                        let vslot = self.var_ptrs[vname].clone();
                                        if self.inout_vars.contains(vname) {
                                            let ai = self.fresh_tmp();
                                            let ap = self.fresh_tmp();
                                            self.code.push_str(&format!(
                                                "  {} = load i64, ptr {}\n  {} = inttoptr i64 {} to ptr\n  store i64 {}, ptr {}\n",
                                                ai, vslot, ap, ai, u, ap
                                            ));
                                        } else {
                                            self.code.push_str(&format!(
                                                "  store i64 {}, ptr {}\n",
                                                u, vslot
                                            ));
                                        }
                                        u
                                    };
                                    if elem_is_rc {
                                        self.code.push_str(&format!(
                                            "  call void @__tn_rc_set_rc_mask(i64 {}, i64 {})\n",
                                            uniq_list, RC_MASK_ALL as i64
                                        ));
                                    }
                                    let is_proved_safe =
                                        self.proved_safe_indices.contains(&target.span.start);
                                    let getter = if is_proved_safe {
                                        "@__tn_list_get_unchecked"
                                    } else if is_always_uniq {
                                        "@__tn_list_get_nonnull"
                                    } else {
                                        "@__tn_list_get"
                                    };
                                    let sk = elem_ty.as_ref().and_then(|t| scalar_kind_of_ty(t, self.alias_bases));
                                    let is_flt = elem_ty
                                        .as_ref()
                                        .is_some_and(|t| is_float_type_expr(t, self.alias_bases))
                                        || self.is_float_expr(value);
                                    let new_val = if *op == AssignOp::Set {
                                        rhs
                                    } else {
                                        let ce = self.fresh_tmp();
                                        self.code.push_str(&format!(
                                            "  {} = call i64 {}(i64 {}, i64 {})\n",
                                            ce, getter, uniq_list, idx_v
                                        ));
                                        self.emit_compound_op(&ce, &rhs, *op, is_flt, sk)
                                    };
                                    let setter = if *op != AssignOp::Set {
                                        if is_proved_safe {
                                            "@__tn_list_set_prim_unchecked"
                                        } else if is_always_uniq {
                                            "@__tn_list_set_prim_nonnull"
                                        } else {
                                            "@__tn_list_set_prim"
                                        }
                                    } else if elem_is_rc {
                                        "@__tn_list_set_rc"
                                    } else if elem_ty
                                        .as_ref()
                                        .is_some_and(|et| et.display_name() != "Any")
                                    {
                                        if is_proved_safe {
                                            "@__tn_list_set_prim_unchecked"
                                        } else if is_always_uniq {
                                            "@__tn_list_set_prim_nonnull"
                                        } else {
                                            "@__tn_list_set_prim"
                                        }
                                    } else {
                                        "@taut_rc_set_field"
                                    };
                                    self.code.push_str(&format!(
                                        "  call void {}(i64 {}, i64 {}, i64 {})\n",
                                        setter, uniq_list, idx_v, new_val
                                    ));
                                }
                            }
                            ExprKind::Field { target: obj, field }
                                if matches!(&obj.kind, ExprKind::Ident(_)) =>
                            {
                                let ExprKind::Ident(vname) = &obj.kind else {
                                    unreachable!()
                                };
                                let (fidx, fl) = self.resolve_field_layout(obj, field)?;
                                let ensure_unique_owner_and_list = |this: &mut Self| -> Result<String, String> {
                                    let cur_obj = this.load_ident_val(vname)?;
                                    let owner_uniq = this.always_unique_vars.contains(vname)
                                        || this.cur_stack_promotable.contains(vname);
                                    let uniq_obj = if owner_uniq {
                                        cur_obj
                                    } else {
                                        let u = this.fresh_tmp();
                                        this.code.push_str(&format!(
                                            "  {} = call i64 @__tn_rc_ensure_unique(i64 {})\n",
                                            u, cur_obj
                                        ));
                                        let vslot = this.var_ptrs[vname].clone();
                                        if this.inout_vars.contains(vname) {
                                            let ai = this.fresh_tmp();
                                            let ap = this.fresh_tmp();
                                            this.code.push_str(&format!(
                                                "  {} = load i64, ptr {}\n  {} = inttoptr i64 {} to ptr\n  store i64 {}, ptr {}\n",
                                                ai, vslot, ap, ai, u, ap
                                            ));
                                        } else {
                                            this.code.push_str(&format!(
                                                "  store i64 {}, ptr {}\n",
                                                u, vslot
                                            ));
                                        }
                                        u
                                    };
                                    let cur_list = this.fresh_tmp();
                                    this.code.push_str(&format!(
                                        "  {} = call i64 @__tn_slot_get(i64 {}, i64 {})\n",
                                        cur_list, uniq_obj, fidx
                                    ));
                                    if this.always_unique_fields.contains(&(vname.clone(), field.clone())) {
                                        Ok(cur_list)
                                    } else {
                                        let uniq_list = this.fresh_tmp();
                                        this.code.push_str(&format!(
                                            "  {} = call i64 @__tn_rc_ensure_unique(i64 {})\n  call void @__tn_slot_set_prim(i64 {}, i64 {}, i64 {})\n",
                                            uniq_list, cur_list, uniq_obj, fidx, uniq_list
                                        ));
                                        Ok(uniq_list)
                                    }
                                };
                                let is_safe = self.proved_safe_indices.contains(&target.span.start);
                                if let Some(is_signed) =
                                    fl.as_ref().and_then(|f| self.flat_scalar2_list_info(&f.ty))
                                {
                                    let elem_ty = fl.as_ref().and_then(|f| self.list_elem_ty(&f.ty));
                                    let mut temps = Vec::new();
                                    let rhs = self.lower_expr_borrowed(value, &mut temps)?;
                                    if self.terminated {
                                        break;
                                    }
                                    let uniq_list = ensure_unique_owner_and_list(self)?;
                                    let final_v = if *op == AssignOp::Set {
                                        rhs
                                    } else {
                                        let cur = self.emit_flat_scalar2_load(&uniq_list, &idx_v, is_signed, is_safe);
                                        let sk = elem_ty.as_ref().and_then(|t| scalar_kind_of_ty(t, self.alias_bases));
                                        let is_flt = elem_ty.as_ref().is_some_and(|t| is_float_type_expr(t, self.alias_bases));
                                        self.emit_compound_op(&cur, &rhs, *op, is_flt, sk)
                                    };
                                    self.emit_flat_scalar2_store(&uniq_list, &idx_v, &final_v, is_safe);
                                    self.flush_temps(&temps);
                                } else if let Some(is_signed) =
                                    fl.as_ref().and_then(|f| self.flat_scalar4_list_info(&f.ty))
                                {
                                    let elem_ty = fl.as_ref().and_then(|f| self.list_elem_ty(&f.ty));
                                    let mut temps = Vec::new();
                                    let rhs = self.lower_expr_borrowed(value, &mut temps)?;
                                    if self.terminated {
                                        break;
                                    }
                                    let uniq_list = ensure_unique_owner_and_list(self)?;
                                    let final_v = if *op == AssignOp::Set {
                                        rhs
                                    } else {
                                        let cur = self.emit_flat_scalar4_load(&uniq_list, &idx_v, is_signed, is_safe);
                                        let sk = elem_ty.as_ref().and_then(|t| scalar_kind_of_ty(t, self.alias_bases));
                                        let is_flt = elem_ty.as_ref().is_some_and(|t| is_float_type_expr(t, self.alias_bases));
                                        self.emit_compound_op(&cur, &rhs, *op, is_flt, sk)
                                    };
                                    self.emit_flat_scalar4_store(&uniq_list, &idx_v, &final_v, is_safe);
                                    self.flush_temps(&temps);
                                } else if let Some(pod_lay) =
                                    fl.as_ref().and_then(|f| self.flat_pod_record_list_info(&f.ty))
                                {
                                    let nfields = pod_lay.fields.len();
                                    self.slot_id += 1;
                                    let tmp_arr = format!("%fpodfst_{}", self.slot_id);
                                    self.entry_allocas.push_str(&format!(
                                        "  {} = alloca [{} x i64], align 8\n",
                                        tmp_arr, nfields
                                    ));
                                    let fptr = self.fresh_tmp();
                                    self.code.push_str(&format!(
                                        "  {} = getelementptr inbounds [{} x i64], ptr {}, i64 0, i64 0\n",
                                        fptr, nfields, tmp_arr
                                    ));
                                    self.emit_eval_pod_into_fields_ptr(value, &fptr, &pod_lay)?;
                                    if self.terminated {
                                        break;
                                    }
                                    let uniq_list = ensure_unique_owner_and_list(self)?;
                                    self.emit_flat_pod_store_from_fields_ptr(
                                        &uniq_list, &idx_v, &fptr, nfields, is_safe,
                                    );
                                } else {
                                    let elem_ty = fl.as_ref().and_then(|f| self.list_elem_ty(&f.ty));
                                    let elem_is_rc = elem_ty
                                        .as_ref()
                                        .is_some_and(|et| self.type_is_rc(et))
                                        || self.expr_produces_rc(value);
                                    let rhs = if elem_is_rc && *op == AssignOp::Set {
                                        self.lower_expr_owned(value, elem_ty.as_ref())?
                                    } else {
                                        let mut temps = Vec::new();
                                        let v = self.lower_expr_borrowed(value, &mut temps)?;
                                        if !self.terminated {
                                            self.flush_temps(&temps);
                                        }
                                        v
                                    };
                                    if self.terminated {
                                        break;
                                    }
                                    let uniq_list = ensure_unique_owner_and_list(self)?;
                                    if elem_is_rc {
                                        self.code.push_str(&format!(
                                            "  call void @__tn_rc_set_rc_mask(i64 {}, i64 {})\n",
                                            uniq_list, RC_MASK_ALL as i64
                                        ));
                                    }
                                    let sk = elem_ty.as_ref().and_then(|t| scalar_kind_of_ty(t, self.alias_bases));
                                    let is_flt = elem_ty
                                        .as_ref()
                                        .is_some_and(|t| is_float_type_expr(t, self.alias_bases))
                                        || self.is_float_expr(value);
                                    let getter = if is_safe {
                                        "@__tn_list_get_unchecked"
                                    } else {
                                        "@__tn_list_get"
                                    };
                                    let new_val = if *op == AssignOp::Set {
                                        rhs
                                    } else {
                                        let ce = self.fresh_tmp();
                                        self.code.push_str(&format!(
                                            "  {} = call i64 {}(i64 {}, i64 {})\n",
                                            ce, getter, uniq_list, idx_v
                                        ));
                                        self.emit_compound_op(&ce, &rhs, *op, is_flt, sk)
                                    };
                                    let setter = if *op != AssignOp::Set {
                                        if is_safe { "@__tn_list_set_prim_unchecked" } else { "@__tn_list_set_prim" }
                                    } else if elem_is_rc {
                                        "@__tn_list_set_rc"
                                    } else if elem_ty
                                        .as_ref()
                                        .is_some_and(|et| et.display_name() != "Any")
                                    {
                                        if is_safe { "@__tn_list_set_prim_unchecked" } else { "@__tn_list_set_prim" }
                                    } else {
                                        "@taut_rc_set_field"
                                    };
                                    self.code.push_str(&format!(
                                        "  call void {}(i64 {}, i64 {}, i64 {})\n",
                                        setter, uniq_list, idx_v, new_val
                                    ));
                                }
                            }
                            _ => {}
                        }
                    }
                    _ => {}
                },
                Stmt::Mutate { body, .. } => {
                    let _ = self.lower_block(body, false, None)?;
                }
                Stmt::Return { value, .. } => {
                    if let Some((sret_ptr, sret_lay)) = self.sret_out.clone() {
                        if let Some(e) = value {
                            self.emit_eval_pod_into_fields_ptr(e, &sret_ptr, &sret_lay)?;
                            if self.terminated {
                                break;
                            }
                        }
                        self.emit_cleanup_temp_scopes_from(0);
                        self.emit_cleanup_scopes_from(0, None);
                        if let Some(am) = &self.active_arena_mark {
                            self.code
                                .push_str(&format!("  call void @taut_arena_exit(i64 {})\n", am));
                        }
                        self.code.push_str("  ret void\n");
                        self.terminated = true;
                        break;
                    }
                    if self.opt_unboxed_ret {
                        let (is_some, payload) = match value {
                            Some(e) => {
                                let pair = self.emit_eval_opt_scalar(e)?;
                                if self.terminated {
                                    break;
                                }
                                pair
                            }
                            None => ("false".into(), "0".into()),
                        };
                        self.emit_cleanup_temp_scopes_from(0);
                        self.emit_cleanup_scopes_from(0, None);
                        if let Some(am) = &self.active_arena_mark {
                            self.code
                                .push_str(&format!("  call void @taut_arena_exit(i64 {})\n", am));
                        }
                        let r0 = self.fresh_tmp();
                        let r1 = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = insertvalue {{ i1, i64 }} undef, i1 {}, 0\n  {} = insertvalue {{ i1, i64 }} {}, i64 {}, 1\n  ret {{ i1, i64 }} {}\n",
                            r0, is_some, r1, r0, payload, r1
                        ));
                        self.terminated = true;
                        break;
                    }
                    let mut move_skip_slot: Option<String> = None;
                    let ret_ty_opt = self.fn_ret_ty.clone();
                    let v = match value {
                        Some(e) => {
                            if self.fn_returns_rc {
                                if let ExprKind::Ident(rname) = &e.kind {
                                    if !self.inout_vars.contains(rname) {
                                        if let Some(slot) = self.var_ptrs.get(rname).cloned() {
                                            if self.find_owned_slot_in_scopes(&slot, 0) {
                                                move_skip_slot = Some(slot.clone());
                                                let lv = self.fresh_tmp();
                                                self.code.push_str(&format!(
                                                    "  {} = load i64, ptr {}\n",
                                                    lv, slot
                                                ));
                                                lv
                                            } else {
                                                self.lower_expr_owned(e, ret_ty_opt.as_ref())?
                                            }
                                        } else {
                                            self.lower_expr_owned(e, ret_ty_opt.as_ref())?
                                        }
                                    } else {
                                        self.lower_expr_owned(e, ret_ty_opt.as_ref())?
                                    }
                                } else {
                                    self.lower_expr_owned(e, ret_ty_opt.as_ref())?
                                }
                            } else {
                                let mut temps = Vec::new();
                                let val = self.lower_expr_borrowed(e, &mut temps)?;
                                if !self.terminated {
                                    self.flush_temps(&temps);
                                }
                                val
                            }
                        }
                        None => "0".into(),
                    };
                    if self.terminated {
                        break;
                    }
                    self.emit_cleanup_temp_scopes_from(0);
                    self.emit_cleanup_scopes_from(0, move_skip_slot.as_deref());
                    if let Some(am) = &self.active_arena_mark {
                        self.code
                            .push_str(&format!("  call void @taut_arena_exit(i64 {})\n", am));
                    }
                    if self.trace_active {
                        self.code.push_str("  call void @taut_trace_pop()\n");
                    }
                    self.code.push_str(&format!("  ret i64 {}\n", v));
                    self.terminated = true;
                    last = v;
                    break;
                }
                Stmt::Break { .. } => {
                    let (exit_lbl, rc_depth, temp_depth) = self
                        .loop_stack
                        .last()
                        .map(|l| (l.exit_lbl.clone(), l.rc_scope_depth, l.temp_scope_depth))
                        .ok_or_else(|| "`break` used outside of `while` loop".to_string())?;
                    self.emit_cleanup_temp_scopes_from(temp_depth);
                    self.emit_cleanup_scopes_from(rc_depth, None);
                    self.code.push_str(&format!("  br label %{}\n", exit_lbl));
                    self.terminated = true;
                    break;
                }
                Stmt::Continue { .. } => {
                    let (hdr_lbl, rc_depth, temp_depth) = self
                        .loop_stack
                        .last()
                        .map(|l| (l.hdr_lbl.clone(), l.rc_scope_depth, l.temp_scope_depth))
                        .ok_or_else(|| "`continue` used outside of `while` loop".to_string())?;
                    self.emit_cleanup_temp_scopes_from(temp_depth);
                    self.emit_cleanup_scopes_from(rc_depth, None);
                    self.code.push_str(&format!("  br label %{}\n", hdr_lbl));
                    self.terminated = true;
                    break;
                }
                Stmt::Assert { cond, span } => {
                    let mut temps = Vec::new();
                    let c = self.lower_expr_borrowed(cond, &mut temps)?;
                    if self.terminated {
                        break;
                    }
                    self.flush_temps(&temps);
                    let ok = self.fresh_tmp();
                    let fl = self.fresh_lbl("afail");
                    let cl = self.fresh_lbl("acont");
                    self.code.push_str(&format!(
                        "  {} = icmp ne i64 {}, 0\n  br i1 {}, label %{}, label %{}\n{}:\n  call void @taut_rt_assert_fail(i64 {})\n  br label %{}\n{}:\n",
                        ok, c, ok, cl, fl, fl, span.line, cl, cl
                    ));
                }
                Stmt::While { cond, body, .. } => {
                    // Guarded loop-invariant `rc_ensure_unique` hoisting:
                    // When `cond` is side-effect-free and `body` mutates `xs[i] = ...` or
                    // `rec.field[i] = ...` without ever aliasing or reassigning those containers,
                    // hoist a SINGLE `@__tn_rc_ensure_unique` into a guarded preheader (entered
                    // only if `cond` holds on iteration 0 -> zero COW on 0-iteration loops!) and
                    // mark them unique inside the loop body.
                    let mut hoist_vars: Vec<String> = Vec::new();
                    let mut hoist_fields: Vec<(String, String, usize)> = Vec::new();
                    if expr_is_pure_loop_cond(cond) {
                        let mut cand_vars = BTreeSet::new();
                        let mut cand_fields = BTreeSet::new();
                        collect_loop_index_mutated_targets(body, &mut cand_vars, &mut cand_fields);
                        for v in cand_vars {
                            if !self.always_unique_vars.contains(&v)
                                && self.var_ptrs.contains_key(&v)
                                && self.var_types.get(&v).is_some_and(|t| self.list_elem_ty(t).is_some())
                                && expr_keeps_unique(cond, &v)
                                && block_keeps_unique(body, &v)
                            {
                                hoist_vars.push(v);
                            }
                        }
                        for (owner, field) in cand_fields {
                            if self.always_unique_fields.contains(&(owner.clone(), field.clone()))
                                || !self.var_ptrs.contains_key(&owner)
                            {
                                continue;
                            }
                            let owner_expr = Expr {
                                kind: ExprKind::Ident(owner.clone()),
                                span: cond.span,
                            };
                            let Ok((fidx, Some(fl))) = self.resolve_field_layout(&owner_expr, &field) else {
                                continue;
                            };
                            if self.list_elem_ty(&fl.ty).is_none() {
                                continue;
                            }
                            if expr_keeps_unique(cond, &owner)
                                && block_keeps_unique(body, &owner)
                                && field_keeps_unique_in_expr(cond, &owner, &field)
                                && field_keeps_unique_in_block(body, &owner, &field)
                            {
                                hoist_fields.push((owner, field, fidx));
                            }
                        }
                    }

                    let hdr = self.fresh_lbl("whdr");
                    let lp = self.fresh_lbl("wbody");
                    let ex = self.fresh_lbl("wexit");
                    let prev_unique_vars = self.always_unique_vars.clone();
                    let prev_unique_fields = self.always_unique_fields.clone();

                    if !hoist_vars.is_empty() || !hoist_fields.is_empty() {
                        let prehdr = self.fresh_lbl("wpre");
                        let mut e_temps = Vec::new();
                        let ec = self.lower_expr_borrowed(cond, &mut e_temps)?;
                        if self.terminated {
                            break;
                        }
                        self.flush_temps(&e_temps);
                        let ecmp = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = icmp ne i64 {}, 0\n  br i1 {}, label %{}, label %{}\n{}:\n",
                            ecmp, ec, ecmp, prehdr, ex, prehdr
                        ));
                        let mut hoisted_owners = BTreeSet::new();
                        for v in &hoist_vars {
                            let cur = self.load_ident_val(v)?;
                            let u = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = call i64 @__tn_rc_ensure_unique(i64 {})\n",
                                u, cur
                            ));
                            let vslot = self.var_ptrs[v].clone();
                            if self.inout_vars.contains(v) {
                                let ai = self.fresh_tmp();
                                let ap = self.fresh_tmp();
                                self.code.push_str(&format!(
                                    "  {} = load i64, ptr {}\n  {} = inttoptr i64 {} to ptr\n  store i64 {}, ptr {}\n",
                                    ai, vslot, ap, ai, u, ap
                                ));
                            } else {
                                self.code.push_str(&format!("  store i64 {}, ptr {}\n", u, vslot));
                            }
                            self.always_unique_vars.insert(v.clone());
                        }
                        for (owner, field, fidx) in &hoist_fields {
                            let uniq_owner = if self.always_unique_vars.contains(owner)
                                || self.cur_stack_promotable.contains(owner)
                                || hoisted_owners.contains(owner)
                            {
                                self.load_ident_val(owner)?
                            } else {
                                let cur = self.load_ident_val(owner)?;
                                let u = self.fresh_tmp();
                                self.code.push_str(&format!(
                                    "  {} = call i64 @__tn_rc_ensure_unique(i64 {})\n",
                                    u, cur
                                ));
                                let vslot = self.var_ptrs[owner].clone();
                                if self.inout_vars.contains(owner) {
                                    let ai = self.fresh_tmp();
                                    let ap = self.fresh_tmp();
                                    self.code.push_str(&format!(
                                        "  {} = load i64, ptr {}\n  {} = inttoptr i64 {} to ptr\n  store i64 {}, ptr {}\n",
                                        ai, vslot, ap, ai, u, ap
                                    ));
                                } else {
                                    self.code.push_str(&format!("  store i64 {}, ptr {}\n", u, vslot));
                                }
                                hoisted_owners.insert(owner.clone());
                                self.always_unique_vars.insert(owner.clone());
                                u
                            };
                            let cur_l = self.fresh_tmp();
                            let uniq_l = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = call i64 @__tn_slot_get(i64 {}, i64 {})\n  {} = call i64 @__tn_rc_ensure_unique(i64 {})\n  call void @__tn_slot_set_prim(i64 {}, i64 {}, i64 {})\n",
                                cur_l, uniq_owner, fidx, uniq_l, cur_l, uniq_owner, fidx, uniq_l
                            ));
                            self.always_unique_fields.insert((owner.clone(), field.clone()));
                        }
                        self.code.push_str(&format!("  br label %{}\n{}:\n", lp, hdr));
                        let mut ctemps = Vec::new();
                        let c = self.lower_expr_borrowed(cond, &mut ctemps)?;
                        if self.terminated {
                            self.always_unique_vars = prev_unique_vars;
                            self.always_unique_fields = prev_unique_fields;
                            break;
                        }
                        self.flush_temps(&ctemps);
                        let cmp = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = icmp ne i64 {}, 0\n  br i1 {}, label %{}, label %{}\n{}:\n",
                            cmp, c, cmp, lp, ex, lp
                        ));
                    } else {
                        self.code.push_str(&format!("  br label %{}\n{}:\n", hdr, hdr));
                        let mut ctemps = Vec::new();
                        let c = self.lower_expr_borrowed(cond, &mut ctemps)?;
                        if self.terminated {
                            break;
                        }
                        self.flush_temps(&ctemps);
                        let cmp = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = icmp ne i64 {}, 0\n  br i1 {}, label %{}, label %{}\n{}:\n",
                            cmp, c, cmp, lp, ex, lp
                        ));
                    }

                    self.loop_stack.push(LlvmLoopCtx {
                        hdr_lbl: hdr.clone(),
                        exit_lbl: ex.clone(),
                        rc_scope_depth: self.rc_scopes.len(),
                        temp_scope_depth: self.temp_rc_scopes.len(),
                    });
                    let _ = self.lower_block(body, false, None)?;
                    self.loop_stack.pop();
                    self.always_unique_vars = prev_unique_vars;
                    self.always_unique_fields = prev_unique_fields;
                    if !self.terminated {
                        if self.cur_fn_preemptible {
                            let pf = self.fresh_tmp();
                            let need = self.fresh_tmp();
                            let pslow = self.fresh_lbl("preempt_slow");
                            self.code.push_str(&format!(
                                "  {} = load atomic i32, ptr @taut_preempt_flag monotonic, align 4\n  {} = icmp ne i32 {}, 0\n  br i1 {}, label %{}, label %{}\n{}:\n  call void @taut_sched_preempt_point()\n  br label %{}\n",
                                pf, need, pf, need, pslow, hdr, pslow, hdr
                            ));
                        } else {
                            self.code.push_str(&format!("  br label %{}, !llvm.loop !99\n", hdr));
                        }
                    }
                    self.terminated = false;
                    self.code.push_str(&format!("{}:\n", ex));
                }
                Stmt::Expr { expr, .. } => {
                    last = self.lower_expr_discarded(expr)?;
                }
                Stmt::LetTuple { .. } | Stmt::For { .. } | Stmt::Defer { .. } | Stmt::Ghost { .. } => {}
            }
        }

        let mut move_skip_slot: Option<String> = None;
        if !self.terminated {
            if let Some(tail) = &blk.tail {
                if want_owned_tail {
                    if let ExprKind::Ident(tname) = &tail.kind {
                        if !self.inout_vars.contains(tname) {
                            if let Some(slot) = self.var_ptrs.get(tname).cloned() {
                                if self.find_owned_slot_in_scopes(&slot, scope_idx) {
                                    move_skip_slot = Some(slot.clone());
                                    let lv = self.fresh_tmp();
                                    self.code.push_str(&format!(
                                        "  {} = load i64, ptr {}\n",
                                        lv, slot
                                    ));
                                    last = lv;
                                } else {
                                    last = self.lower_expr_owned(tail, expected_tail_ty)?;
                                }
                            } else {
                                last = self.lower_expr_owned(tail, expected_tail_ty)?;
                            }
                        } else {
                            last = self.lower_expr_owned(tail, expected_tail_ty)?;
                        }
                    } else {
                        last = self.lower_expr_owned(tail, expected_tail_ty)?;
                    }
                } else {
                    last = self.lower_expr_discarded(tail)?;
                }
            }
            if !self.terminated {
                self.emit_cleanup_scopes_from(scope_idx, move_skip_slot.as_deref());
            }
        }

        self.rc_scopes.pop();
        self.restore_lexical(saved);
        Ok(last)
    }

    fn lower_expr_owned(
        &mut self,
        expr: &Expr,
        expected_ty: Option<&TypeExpr>,
    ) -> Result<String, String> {
        match &expr.kind {
            ExprKind::Ident(s) => {
                if s == "self" {
                    if let Some(sv) = self.self_var.clone() {
                        let slot = self.var_ptrs[&sv].clone();
                        let v = self.fresh_tmp();
                        self.code
                            .push_str(&format!("  {} = load i64, ptr {}\n", v, slot));
                        return Ok(v);
                    }
                }
                if s == "None" {
                    return Ok(self.emit_unit_enum_const(TAG_NONE));
                }
                if let Some(&tag) = self.enum_tags.get(s) {
                    if !self.var_ptrs.contains_key(s) {
                        return Ok(self.emit_unit_enum_const(tag));
                    }
                }
                let v = self.load_ident_val(s)?;
                let any_into_rc = self
                    .var_types
                    .get(s)
                    .is_some_and(|t| matches!(t, TypeExpr::Named { name, .. } if name == "Any"))
                    && expected_ty.is_some_and(|et| self.type_is_rc(et));
                if self.is_rc_ident(s) || any_into_rc {
                    if self.owned_rc_vars.contains(s)
                        && !self.inout_vars.contains(s)
                        && expr.span.start > 0
                        && self.cur_last_use_move_spans.contains(&expr.span.start)
                    {
                        if let Some(slot) = self.var_ptrs.get(s) {
                            self.code.push_str(&format!("  store i64 0, ptr {}\n", slot));
                        }
                        return Ok(v);
                    }
                    let inc = self.fresh_tmp();
                    self.code
                        .push_str(&format!("  {} = call i64 @__tn_rc_inc(i64 {})\n", inc, v));
                    Ok(inc)
                } else {
                    Ok(v)
                }
            }
            ExprKind::Field { target, field } => {
                if let ExprKind::Ident(ename) = &target.kind {
                    let key = format!("{}.{}", ename, field);
                    if let Some(&tag) = self.enum_tags.get(&key) {
                        return Ok(self.emit_unit_enum_const(tag));
                    }
                }
                let c_field_info = match resolve_alias_ty(&self.infer_expr_type(target), self.alias_bases) {
                    TypeExpr::Named { name: rname, .. } => self
                        .records
                        .get(&rname)
                        .and_then(|rl| rl.c_layout.as_ref())
                        .and_then(|cl| cl.fields.iter().find(|f| f.name == *field))
                        .cloned(),
                    _ => None,
                };
                if let Some(cfl) = c_field_info {
                    let mut temps = Vec::new();
                    let obj = self.lower_expr_borrowed(target, &mut temps)?;
                    if self.terminated {
                        return Ok("0".into());
                    }
                    let base = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = call i64 @__tn_cstruct_data_ptr(i64 {})\n",
                        base, obj
                    ));
                    let val = self.emit_mem_load(&base, cfl.byte_offset as i64, &cfl.ty, false)?;
                    self.flush_temps(&temps);
                    return Ok(val);
                }
                let (idx, fl) = self.resolve_field_layout(target, field)?;
                let mut temps = Vec::new();
                let obj = self.lower_expr_borrowed(target, &mut temps)?;
                if self.terminated {
                    return Ok("0".into());
                }
                let mut res = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = call i64 @__tn_slot_get(i64 {}, i64 {})\n",
                    res, obj, idx
                ));
                if fl.as_ref().is_some_and(|f| f.is_rc) {
                    let inc = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = call i64 @__tn_rc_inc(i64 {})\n",
                        inc, res
                    ));
                    res = inc;
                }
                self.flush_temps(&temps);
                Ok(res)
            }
            ExprKind::Index { target, index } => {
                let target_ty = self.infer_expr_type(target);
                if let Some((elem_ty, _len, stride, false)) = self.array_layout(&target_ty) {
                    let mut ttemps = Vec::new();
                    let t = self.lower_expr_borrowed(target, &mut ttemps)?;
                    if self.terminated {
                        return Ok("0".into());
                    }
                    self.temp_rc_scopes.push(ttemps);
                    let mut itemps = Vec::new();
                    let i = self.lower_expr_borrowed(index, &mut itemps)?;
                    let ttemps = self.temp_rc_scopes.pop().unwrap();
                    if self.terminated {
                        return Ok("0".into());
                    }
                    let base = self.fresh_tmp();
                    let boff = self.fresh_tmp();
                    let eptr = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = call i64 @__tn_cstruct_data_ptr(i64 {})\n  {} = mul i64 {}, {}\n  {} = add i64 {}, {}\n",
                        base, t, boff, i, stride, eptr, base, boff
                    ));
                    let res = self.emit_mem_load(&eptr, 0, &elem_ty, false)?;
                    self.flush_temps(&itemps);
                    self.flush_temps(&ttemps);
                    return Ok(res);
                }
                if let Some((vec_ty, elem_bytes, _)) = self.flat_simd_list_info(&target_ty) {
                    let mut temps = Vec::new();
                    let vv = self.lower_simd_vec_reg(expr, vec_ty, elem_bytes, &mut temps)?;
                    if self.terminated {
                        return Ok("0".into());
                    }
                    let obj = self.fresh_tmp();
                    let di = self.fresh_tmp();
                    let dp = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = call i64 @taut_cstruct_alloc(i64 {})\n  {} = call i64 @__tn_cstruct_data_ptr(i64 {})\n  {} = inttoptr i64 {} to ptr\n  store {} {}, ptr {}, align 8\n",
                        obj, elem_bytes, di, obj, dp, di, vec_ty, vv, dp
                    ));
                    self.flush_temps(&temps);
                    return Ok(obj);
                }
                if let Some(is_signed) = self.flat_scalar2_list_info(&target_ty) {
                    let mut ttemps = Vec::new();
                    let t = self.lower_expr_borrowed(target, &mut ttemps)?;
                    if self.terminated {
                        return Ok("0".into());
                    }
                    self.temp_rc_scopes.push(ttemps);
                    let mut itemps = Vec::new();
                    let i = self.lower_expr_borrowed(index, &mut itemps)?;
                    let ttemps = self.temp_rc_scopes.pop().unwrap();
                    if self.terminated {
                        return Ok("0".into());
                    }
                    let is_safe = self.proved_safe_indices.contains(&expr.span.start);
                    let res = self.emit_flat_scalar2_load(&t, &i, is_signed, is_safe);
                    self.flush_temps(&itemps);
                    self.flush_temps(&ttemps);
                    return Ok(res);
                }
                if let Some(is_signed) = self.flat_scalar4_list_info(&target_ty) {
                    let mut ttemps = Vec::new();
                    let t = self.lower_expr_borrowed(target, &mut ttemps)?;
                    if self.terminated {
                        return Ok("0".into());
                    }
                    self.temp_rc_scopes.push(ttemps);
                    let mut itemps = Vec::new();
                    let i = self.lower_expr_borrowed(index, &mut itemps)?;
                    let ttemps = self.temp_rc_scopes.pop().unwrap();
                    if self.terminated {
                        return Ok("0".into());
                    }
                    let is_safe = self.proved_safe_indices.contains(&expr.span.start);
                    let res = self.emit_flat_scalar4_load(&t, &i, is_signed, is_safe);
                    self.flush_temps(&itemps);
                    self.flush_temps(&ttemps);
                    return Ok(res);
                }
                if let Some(pod_lay) = self.flat_pod_record_list_info(&target_ty) {
                    let mut ttemps = Vec::new();
                    let t = self.lower_expr_borrowed(target, &mut ttemps)?;
                    if self.terminated {
                        return Ok("0".into());
                    }
                    self.temp_rc_scopes.push(ttemps);
                    let mut itemps = Vec::new();
                    let i = self.lower_expr_borrowed(index, &mut itemps)?;
                    let ttemps = self.temp_rc_scopes.pop().unwrap();
                    if self.terminated {
                        return Ok("0".into());
                    }
                    let is_safe = self.proved_safe_indices.contains(&expr.span.start);
                    let res = self.emit_flat_pod_load_heap(&t, &i, &pod_lay, is_safe);
                    self.flush_temps(&itemps);
                    self.flush_temps(&ttemps);
                    return Ok(res);
                }
                let elem_is_rc = self
                    .list_elem_ty(&target_ty)
                    .is_some_and(|et| self.type_is_rc(&et));
                let mut ttemps = Vec::new();
                let t = self.lower_expr_borrowed(target, &mut ttemps)?;
                if self.terminated {
                    return Ok("0".into());
                }
                self.temp_rc_scopes.push(ttemps);
                let mut itemps = Vec::new();
                let i = self.lower_expr_borrowed(index, &mut itemps)?;
                let ttemps = self.temp_rc_scopes.pop().unwrap();
                if self.terminated {
                    return Ok("0".into());
                }
                let mut res = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = call i64 @__tn_list_get(i64 {}, i64 {})\n",
                    res, t, i
                ));
                if elem_is_rc {
                    let inc = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = call i64 @__tn_rc_inc(i64 {})\n",
                        inc, res
                    ));
                    res = inc;
                }
                self.flush_temps(&itemps);
                self.flush_temps(&ttemps);
                Ok(res)
            }
            ExprKind::TupleIndex { target, index } => {
                let elem_is_rc = match resolve_alias_ty(&self.infer_expr_type(target), self.alias_bases) {
                    TypeExpr::Tuple(es, _) => es.get(*index).is_some_and(|et| self.type_is_rc(et)),
                    _ => expected_ty.is_some_and(|t| self.type_is_rc(t)),
                };
                let mut temps = Vec::new();
                let t = self.lower_expr_borrowed(target, &mut temps)?;
                if self.terminated {
                    return Ok("0".into());
                }
                let mut res = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = call i64 @__tn_slot_get(i64 {}, i64 {})\n",
                    res, t, index
                ));
                if elem_is_rc {
                    let inc = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = call i64 @__tn_rc_inc(i64 {})\n",
                        inc, res
                    ));
                    res = inc;
                }
                self.flush_temps(&temps);
                Ok(res)
            }
            ExprKind::Call { callee, args }
                if matches!(&callee.kind, ExprKind::Ident(f) if f == "__closure_get") && args.len() == 2 =>
            {
                let mut ttemps = Vec::new();
                let env = self.lower_expr_borrowed(&args[0].value, &mut ttemps)?;
                if self.terminated {
                    return Ok("0".into());
                }
                self.temp_rc_scopes.push(ttemps);
                let mut itemps = Vec::new();
                let idx = self.lower_expr_borrowed(&args[1].value, &mut itemps)?;
                let ttemps = self.temp_rc_scopes.pop().unwrap();
                if self.terminated {
                    return Ok("0".into());
                }
                let mut res = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = call i64 @__tn_slot_get(i64 {}, i64 {})\n",
                    res, env, idx
                ));
                if expected_ty.is_some_and(|t| self.type_is_rc(t)) {
                    let inc = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = call i64 @__tn_rc_inc(i64 {})\n",
                        inc, res
                    ));
                    res = inc;
                }
                self.flush_temps(&itemps);
                self.flush_temps(&ttemps);
                Ok(res)
            }
            ExprKind::If {
                cond,
                then_block,
                else_branch,
            } => {
                let fallback = expected_ty.is_none().then(|| self.infer_expr_type(expr));
                self.lower_if(
                    cond,
                    then_block,
                    else_branch.as_deref(),
                    true,
                    expected_ty.or(fallback.as_ref()),
                )
            }
            ExprKind::Match { scrutinee, arms } => {
                let fallback = expected_ty.is_none().then(|| self.infer_expr_type(expr));
                self.lower_match(scrutinee, arms, true, expected_ty.or(fallback.as_ref()))
            }
            ExprKind::Block(blk) | ExprKind::Unsafe(blk) => self.lower_block(blk, true, expected_ty),
            _ => self.lower_expr_fresh(expr, expected_ty),
        }
    }

    fn lower_expr_discarded(&mut self, expr: &Expr) -> Result<String, String> {
        match &expr.kind {
            ExprKind::If {
                cond,
                then_block,
                else_branch,
            } => self.lower_if(cond, then_block, else_branch.as_deref(), false, None),
            ExprKind::Match { scrutinee, arms } => self.lower_match(scrutinee, arms, false, None),
            ExprKind::Block(blk) | ExprKind::Unsafe(blk) => self.lower_block(blk, false, None),
            ExprKind::Call { callee, args }
                if matches!(&callee.kind, ExprKind::Ident(fname) if self.opt_unboxed_fns.contains(fname)) =>
            {
                if let ExprKind::Ident(fname) = &callee.kind {
                    let _ = self.emit_direct_call_common(fname, args, DirectCallMode::OptUnboxed)?;
                }
                Ok("0".into())
            }
            _ => {
                let mut temps = Vec::new();
                let v = self.lower_expr_borrowed(expr, &mut temps)?;
                if !self.terminated {
                    self.flush_temps(&temps);
                }
                Ok(v)
            }
        }
    }

    fn lower_expr_borrowed(
        &mut self,
        expr: &Expr,
        temps: &mut Vec<String>,
    ) -> Result<String, String> {
        match &expr.kind {
            ExprKind::Int(n) => Ok(n.to_string()),
            ExprKind::Float(x) => Ok((x.to_bits() as i64).to_string()),
            ExprKind::Bool(b) => Ok(if *b { "1" } else { "0" }.into()),
            ExprKind::Str(s) => {
                let gname = self.intern_string_global(s);
                let obj = self.fresh_tmp();
                self.code
                    .push_str(&format!("  {} = ptrtoint ptr @{} to i64\n", obj, gname));
                Ok(obj)
            }
            ExprKind::Ident(s) => {
                if s == "self" {
                    if let Some(sv) = self.self_var.clone() {
                        let slot = self.var_ptrs[&sv].clone();
                        let v = self.fresh_tmp();
                        self.code
                            .push_str(&format!("  {} = load i64, ptr {}\n", v, slot));
                        return Ok(v);
                    }
                }
                if s == "None" {
                    return Ok(self.emit_unit_enum_const(TAG_NONE));
                }
                if let Some(&tag) = self.enum_tags.get(s) {
                    if !self.var_ptrs.contains_key(s) {
                        let v = self.emit_unit_enum_const(tag);
                        if self.drop_tags.contains(&tag) {
                            temps.push(v.clone());
                        }
                        return Ok(v);
                    }
                }
                self.load_ident_val(s)
            }
            ExprKind::Field { target, field } => {
                if let ExprKind::Ident(ename) = &target.kind {
                    let key = format!("{}.{}", ename, field);
                    if let Some(&tag) = self.enum_tags.get(&key) {
                        let v = self.emit_unit_enum_const(tag);
                        if self.drop_tags.contains(&tag) {
                            temps.push(v.clone());
                        }
                        return Ok(v);
                    }
                }
                let c_field_info = match resolve_alias_ty(&self.infer_expr_type(target), self.alias_bases) {
                    TypeExpr::Named { name: rname, .. } => self
                        .records
                        .get(&rname)
                        .and_then(|rl| rl.c_layout.as_ref())
                        .and_then(|cl| cl.fields.iter().find(|f| f.name == *field))
                        .cloned(),
                    _ => None,
                };
                if let Some(cfl) = c_field_info {
                    let obj = self.lower_expr_borrowed(target, temps)?;
                    if self.terminated {
                        return Ok("0".into());
                    }
                    let base = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = call i64 @__tn_cstruct_data_ptr(i64 {})\n",
                        base, obj
                    ));
                    let val = self.emit_mem_load(&base, cfl.byte_offset as i64, &cfl.ty, false)?;
                    if self.is_c_value_type(&cfl.ty) {
                        temps.push(val.clone());
                    }
                    return Ok(val);
                }
                // Direct scalar field load from flat inline `List[PodRecord]` (`xs[i].field`) -> ZERO record allocation!
                if let ExprKind::Index { target: list_e, index: idx_e } = &target.kind {
                    if let Some(pod_lay) = self.flat_pod_record_list_info(&self.infer_expr_type(list_e)) {
                        if let Some((fidx, _)) = pod_lay
                            .fields
                            .iter()
                            .enumerate()
                            .find(|(_, f)| f.name == *field)
                        {
                            let mut ttemps = Vec::new();
                            let t = self.lower_expr_borrowed(list_e, &mut ttemps)?;
                            if self.terminated {
                                return Ok("0".into());
                            }
                            self.temp_rc_scopes.push(ttemps);
                            let mut itemps = Vec::new();
                            let i = self.lower_expr_borrowed(idx_e, &mut itemps)?;
                            let ttemps = self.temp_rc_scopes.pop().unwrap();
                            if self.terminated {
                                return Ok("0".into());
                            }
                            temps.extend(ttemps);
                            temps.extend(itemps);
                            let is_safe = self.proved_safe_indices.contains(&target.span.start);
                            return Ok(self.emit_flat_pod_field_load(
                                &t,
                                &i,
                                pod_lay.fields.len(),
                                fidx,
                                is_safe,
                            ));
                        }
                    }
                }
                let (idx, _) = self.resolve_field_layout(target, field)?;
                let obj = self.lower_expr_borrowed(target, temps)?;
                if self.terminated {
                    return Ok("0".into());
                }
                let res = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = call i64 @__tn_slot_get(i64 {}, i64 {})\n",
                    res, obj, idx
                ));
                Ok(res)
            }
            ExprKind::Index { target, index } => {
                let target_ty = self.infer_expr_type(target);
                if let Some((elem_ty, _len, stride, false)) = self.array_layout(&target_ty) {
                    let mut ttemps = Vec::new();
                    let t = self.lower_expr_borrowed(target, &mut ttemps)?;
                    if self.terminated {
                        return Ok("0".into());
                    }
                    self.temp_rc_scopes.push(ttemps);
                    let mut itemps = Vec::new();
                    let i = self.lower_expr_borrowed(index, &mut itemps)?;
                    let ttemps = self.temp_rc_scopes.pop().unwrap();
                    if self.terminated {
                        return Ok("0".into());
                    }
                    temps.extend(ttemps);
                    temps.extend(itemps);
                    let base = self.fresh_tmp();
                    let boff = self.fresh_tmp();
                    let eptr = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = call i64 @__tn_cstruct_data_ptr(i64 {})\n  {} = mul i64 {}, {}\n  {} = add i64 {}, {}\n",
                        base, t, boff, i, stride, eptr, base, boff
                    ));
                    let val = self.emit_mem_load(&eptr, 0, &elem_ty, false)?;
                    if self.is_c_value_type(&elem_ty) {
                        temps.push(val.clone());
                    }
                    return Ok(val);
                }
                if let Some((vec_ty, elem_bytes, _)) = self.flat_simd_list_info(&target_ty) {
                    let vv = self.lower_simd_vec_reg(expr, vec_ty, elem_bytes, temps)?;
                    if self.terminated {
                        return Ok("0".into());
                    }
                    let obj = self.fresh_tmp();
                    let di = self.fresh_tmp();
                    let dp = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = call i64 @taut_cstruct_alloc(i64 {})\n  {} = call i64 @__tn_cstruct_data_ptr(i64 {})\n  {} = inttoptr i64 {} to ptr\n  store {} {}, ptr {}, align 8\n",
                        obj, elem_bytes, di, obj, dp, di, vec_ty, vv, dp
                    ));
                    temps.push(obj.clone());
                    return Ok(obj);
                }
                if let Some(is_signed) = self.flat_scalar2_list_info(&target_ty) {
                    let mut ttemps = Vec::new();
                    let t = self.lower_expr_borrowed(target, &mut ttemps)?;
                    if self.terminated {
                        return Ok("0".into());
                    }
                    self.temp_rc_scopes.push(ttemps);
                    let mut itemps = Vec::new();
                    let i = self.lower_expr_borrowed(index, &mut itemps)?;
                    let ttemps = self.temp_rc_scopes.pop().unwrap();
                    if self.terminated {
                        return Ok("0".into());
                    }
                    temps.extend(ttemps);
                    temps.extend(itemps);
                    let is_safe = self.proved_safe_indices.contains(&expr.span.start);
                    return Ok(self.emit_flat_scalar2_load(&t, &i, is_signed, is_safe));
                }
                if let Some(is_signed) = self.flat_scalar4_list_info(&target_ty) {
                    let mut ttemps = Vec::new();
                    let t = self.lower_expr_borrowed(target, &mut ttemps)?;
                    if self.terminated {
                        return Ok("0".into());
                    }
                    self.temp_rc_scopes.push(ttemps);
                    let mut itemps = Vec::new();
                    let i = self.lower_expr_borrowed(index, &mut itemps)?;
                    let ttemps = self.temp_rc_scopes.pop().unwrap();
                    if self.terminated {
                        return Ok("0".into());
                    }
                    temps.extend(ttemps);
                    temps.extend(itemps);
                    let is_safe = self.proved_safe_indices.contains(&expr.span.start);
                    return Ok(self.emit_flat_scalar4_load(&t, &i, is_signed, is_safe));
                }
                if let Some(pod_lay) = self.flat_pod_record_list_info(&target_ty) {
                    let mut ttemps = Vec::new();
                    let t = self.lower_expr_borrowed(target, &mut ttemps)?;
                    if self.terminated {
                        return Ok("0".into());
                    }
                    self.temp_rc_scopes.push(ttemps);
                    let mut itemps = Vec::new();
                    let i = self.lower_expr_borrowed(index, &mut itemps)?;
                    let ttemps = self.temp_rc_scopes.pop().unwrap();
                    if self.terminated {
                        return Ok("0".into());
                    }
                    temps.extend(ttemps);
                    temps.extend(itemps);
                    let is_safe = self.proved_safe_indices.contains(&expr.span.start);
                    let obj = self.emit_flat_pod_load_heap(&t, &i, &pod_lay, is_safe);
                    temps.push(obj.clone());
                    return Ok(obj);
                }
                let is_proved_safe = self.proved_safe_indices.contains(&expr.span.start);
                let is_nonnull = matches!(&target.kind, ExprKind::Ident(n) if self.always_unique_vars.contains(n));
                let mut ttemps = Vec::new();
                let t = self.lower_expr_borrowed(target, &mut ttemps)?;
                if self.terminated {
                    return Ok("0".into());
                }
                self.temp_rc_scopes.push(ttemps);
                let mut itemps = Vec::new();
                let i = self.lower_expr_borrowed(index, &mut itemps)?;
                let ttemps = self.temp_rc_scopes.pop().unwrap();
                if self.terminated {
                    return Ok("0".into());
                }
                temps.extend(ttemps);
                temps.extend(itemps);
                let res = self.fresh_tmp();
                let getter = if is_proved_safe {
                    "@__tn_list_get_unchecked"
                } else if is_nonnull {
                    "@__tn_list_get_nonnull"
                } else {
                    "@__tn_list_get"
                };
                self.code.push_str(&format!(
                    "  {} = call i64 {}(i64 {}, i64 {})\n",
                    res, getter, t, i
                ));
                Ok(res)
            }
            ExprKind::TupleIndex { target, index } => {
                let t = self.lower_expr_borrowed(target, temps)?;
                if self.terminated {
                    return Ok("0".into());
                }
                let res = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = call i64 @__tn_slot_get(i64 {}, i64 {})\n",
                    res, t, index
                ));
                Ok(res)
            }
            ExprKind::If {
                cond,
                then_block,
                else_branch,
            } => {
                let want_owned = self.expr_produces_rc(expr);
                let v = self.lower_if(cond, then_block, else_branch.as_deref(), want_owned, None)?;
                if want_owned && !self.terminated {
                    temps.push(v.clone());
                }
                Ok(v)
            }
            ExprKind::Match { scrutinee, arms } => {
                let want_owned = self.expr_produces_rc(expr);
                let inferred = want_owned.then(|| self.infer_expr_type(expr));
                let v = self.lower_match(scrutinee, arms, want_owned, inferred.as_ref())?;
                if want_owned && !self.terminated {
                    temps.push(v.clone());
                }
                Ok(v)
            }
            ExprKind::Block(blk) | ExprKind::Unsafe(blk) => {
                let want_owned = self.expr_produces_rc(expr);
                let v = self.lower_block(blk, want_owned, None)?;
                if want_owned && !self.terminated {
                    temps.push(v.clone());
                }
                Ok(v)
            }
            ExprKind::Call { callee, args }
                if args.len() == 1
                    && matches!(
                        &callee.kind,
                        ExprKind::Ident(f) if f == "text_cstr_ptr" || f == "bytes_ptr" || f == "list_data_ptr"
                    ) =>
            {
                let ExprKind::Ident(fname) = &callee.kind else {
                    unreachable!()
                };
                // Keep the backing Text/Bytes/List temporary alive in caller's `temps`
                // until the enclosing call completes (prevents UAF on dynamic buffers)!
                let arg_v = self.lower_expr_borrowed(&args[0].value, temps)?;
                if self.terminated {
                    return Ok("0".into());
                }
                let csym = if fname == "text_cstr_ptr" {
                    "taut_text_cstr_ptr"
                } else if fname == "list_data_ptr" {
                    "taut_list_data_ptr"
                } else {
                    "taut_bytes_ptr"
                };
                let res = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = call i64 @{}(i64 {})\n",
                    res, csym, arg_v
                ));
                Ok(res)
            }
            _ => {
                let v = self.lower_expr_fresh(expr, None)?;
                if self.expr_produces_rc(expr) && !self.terminated {
                    temps.push(v.clone());
                }
                Ok(v)
            }
        }
    }

    fn lower_if(
        &mut self,
        cond: &Expr,
        then_block: &Block,
        else_branch: Option<&Expr>,
        want_owned: bool,
        expected_ty: Option<&TypeExpr>,
    ) -> Result<String, String> {
        let mut ctemps = Vec::new();
        let c = self.lower_expr_borrowed(cond, &mut ctemps)?;
        if self.terminated {
            return Ok(c);
        }
        self.flush_temps(&ctemps);

        let cmp = self.fresh_tmp();
        self.slot_id += 1;
        let res_slot = format!("%ifres_{}", self.slot_id);
        self.entry_allocas.push_str(&format!(
            "  {} = alloca i64\n  store i64 0, ptr {}\n",
            res_slot, res_slot
        ));
        let tl = self.fresh_lbl("then");
        let el = self.fresh_lbl("else");
        let ml = self.fresh_lbl("endif");
        self.code.push_str(&format!(
            "  {} = icmp ne i64 {}, 0\n  br i1 {}, label %{}, label %{}\n{}:\n",
            cmp, c, cmp, tl, el, tl
        ));
        let tv = self.lower_block(then_block, want_owned, expected_ty)?;
        let then_term = self.terminated;
        if !then_term {
            self.code.push_str(&format!(
                "  store i64 {}, ptr {}\n  br label %{}\n",
                tv, res_slot, ml
            ));
        }
        self.terminated = false;
        self.code.push_str(&format!("{}:\n", el));
        let ev = match else_branch {
            Some(eb) => {
                if want_owned {
                    self.lower_expr_owned(eb, expected_ty)?
                } else {
                    let mut etemps = Vec::new();
                    let v = self.lower_expr_borrowed(eb, &mut etemps)?;
                    if !self.terminated {
                        self.flush_temps(&etemps);
                    }
                    v
                }
            }
            None => "0".into(),
        };
        let else_term = self.terminated;
        if !else_term {
            self.code.push_str(&format!(
                "  store i64 {}, ptr {}\n  br label %{}\n",
                ev, res_slot, ml
            ));
        }
        self.code.push_str(&format!("{}:\n", ml));
        if then_term && else_term {
            self.code.push_str("  unreachable\n");
            self.terminated = true;
            return Ok("0".into());
        }
        self.terminated = false;
        let out = self.fresh_tmp();
        self.code
            .push_str(&format!("  {} = load i64, ptr {}\n", out, res_slot));
        Ok(out)
    }

    fn emit_pattern_check(
        &mut self,
        val: &str,
        ty: &TypeExpr,
        pat: &Pattern,
        fail_lbl: &str,
        bindings: &mut Vec<(String, String, TypeExpr)>,
    ) -> Result<(), String> {
        let base = resolve_alias_ty(ty, self.alias_bases);
        match pat {
            Pattern::Wildcard(_) => Ok(()),
            Pattern::Ident(name, _) => {
                if name != "_" {
                    bindings.push((name.clone(), val.to_string(), ty.clone()));
                }
                Ok(())
            }
            Pattern::Int(n, _) => {
                let eq = self.fresh_tmp();
                let ok_l = self.fresh_lbl("pok");
                self.code.push_str(&format!(
                    "  {} = icmp eq i64 {}, {}\n  br i1 {}, label %{}, label %{}\n{}:\n",
                    eq, val, n, eq, ok_l, fail_lbl, ok_l
                ));
                Ok(())
            }
            Pattern::Bool(b, _) => {
                let eq = self.fresh_tmp();
                let ok_l = self.fresh_lbl("pok");
                self.code.push_str(&format!(
                    "  {} = icmp eq i64 {}, {}\n  br i1 {}, label %{}, label %{}\n{}:\n",
                    eq,
                    val,
                    if *b { 1 } else { 0 },
                    eq,
                    ok_l,
                    fail_lbl,
                    ok_l
                ));
                Ok(())
            }
            Pattern::Str(s, _) => {
                let gname = self.intern_string_global(s);
                let ptxt = self.fresh_tmp();
                let teq = self.fresh_tmp();
                let eq = self.fresh_tmp();
                let ok_l = self.fresh_lbl("pok");
                self.code.push_str(&format!(
                    "  {} = ptrtoint ptr @{} to i64\n  {} = call i64 @__tn_text_eq(i64 {}, i64 {})\n  {} = icmp ne i64 {}, 0\n  br i1 {}, label %{}, label %{}\n{}:\n",
                    ptxt, gname, teq, val, ptxt, eq, teq, eq, ok_l, fail_lbl, ok_l
                ));
                Ok(())
            }
            Pattern::Tuple(subpats, _) => {
                let elems = match &base {
                    TypeExpr::Tuple(es, _) => es.clone(),
                    _ => Vec::new(),
                };
                for (idx, sp) in subpats.iter().enumerate() {
                    if matches!(sp, Pattern::Wildcard(_)) {
                        continue;
                    }
                    let ev = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = call i64 @__tn_slot_get(i64 {}, i64 {})\n",
                        ev, val, idx
                    ));
                    let ety = elems.get(idx).cloned().unwrap_or_else(|| named_ty("Any"));
                    self.emit_pattern_check(&ev, &ety, sp, fail_lbl, bindings)?;
                }
                Ok(())
            }
            Pattern::Variant { name, binding, .. } => {
                let t = *self
                    .enum_tags
                    .get(name)
                    .ok_or_else(|| format!("unknown variant `{}` in LLVM match", name))?;
                let tg = self.fresh_tmp();
                let eq = self.fresh_tmp();
                let ok_l = self.fresh_lbl("vok");
                self.code.push_str(&format!(
                    "  {} = call i64 @__tn_rc_tag(i64 {})\n  {} = icmp eq i64 {}, {}\n  br i1 {}, label %{}, label %{}\n{}:\n",
                    tg, val, eq, tg, t, eq, ok_l, fail_lbl, ok_l
                ));
                if let Some(bn) = binding {
                    if bn != "_" {
                        let pay = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = call i64 @__tn_slot_get(i64 {}, i64 0)\n",
                            pay, val
                        ));
                        let bty = self.infer_match_binding_type(ty, name);
                        bindings.push((bn.clone(), pay, bty));
                    }
                }
                Ok(())
            }
            Pattern::VariantMulti { name, patterns, .. } => {
                let t = *self
                    .enum_tags
                    .get(name)
                    .ok_or_else(|| format!("unknown variant `{}` in LLVM match", name))?;
                let tg = self.fresh_tmp();
                let eq = self.fresh_tmp();
                let ok_l = self.fresh_lbl("vok");
                self.code.push_str(&format!(
                    "  {} = call i64 @__tn_rc_tag(i64 {})\n  {} = icmp eq i64 {}, {}\n  br i1 {}, label %{}, label %{}\n{}:\n",
                    tg, val, eq, tg, t, eq, ok_l, fail_lbl, ok_l
                ));
                let ptys = self.resolve_variant_payload_tys(&base, name);
                for (idx, sp) in patterns.iter().enumerate() {
                    if matches!(sp, Pattern::Wildcard(_)) {
                        continue;
                    }
                    let fv = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = call i64 @__tn_slot_get(i64 {}, i64 {})\n",
                        fv, val, idx
                    ));
                    let pty = ptys.get(idx).cloned().unwrap_or_else(|| named_ty("Any"));
                    self.emit_pattern_check(&fv, &pty, sp, fail_lbl, bindings)?;
                }
                Ok(())
            }
        }
    }

    fn lower_match(
        &mut self,
        scrutinee: &Expr,
        arms: &[MatchArm],
        want_owned: bool,
        expected_ty: Option<&TypeExpr>,
    ) -> Result<String, String> {
        let scrutinee_ty = self.infer_expr_type(scrutinee);

        // Unboxed `Option[Scalar]` fast path: `match f(args...) { Some(x) => ..., None => ... }`
        // calls `@f__opt_unboxed -> { i1, i64 }` directly with ZERO heap allocation!
        if let ExprKind::Call { callee, args } = &scrutinee.kind {
            if let ExprKind::Ident(fname) = &callee.kind {
                if self.opt_unboxed_fns.contains(fname) && can_lower_unboxed_opt_match(arms) {
                    let opt = self.emit_direct_call_common(
                        fname,
                        args,
                        DirectCallMode::OptUnboxed,
                    )?;
                    if self.terminated {
                        return Ok("0".into());
                    }
                    let is_some = self.fresh_tmp();
                    let payload = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = extractvalue {{ i1, i64 }} {}, 0\n  {} = extractvalue {{ i1, i64 }} {}, 1\n",
                        is_some, opt, payload, opt
                    ));
                    let payload_ty = self.infer_match_binding_type(&scrutinee_ty, "Some");

                    self.slot_id += 1;
                    let res_slot = format!("%mres_{}", self.slot_id);
                    self.entry_allocas.push_str(&format!(
                        "  {} = alloca i64\n  store i64 0, ptr {}\n",
                        res_slot, res_slot
                    ));
                    let end_l = self.fresh_lbl("mend");
                    let mut any_reachable = false;

                    for arm in arms {
                        let pat = &arm.patterns[0];
                        let is_wild = arm.guard.is_none() && matches!(pat, Pattern::Wildcard(_));
                        if is_wild {
                            let v = if want_owned {
                                self.lower_expr_owned(&arm.body, expected_ty)?
                            } else {
                                let mut atemps = Vec::new();
                                let av = self.lower_expr_borrowed(&arm.body, &mut atemps)?;
                                if !self.terminated {
                                    self.flush_temps(&atemps);
                                }
                                av
                            };
                            if !self.terminated {
                                self.code.push_str(&format!(
                                    "  store i64 {}, ptr {}\n  br label %{}\n",
                                    v, res_slot, end_l
                                ));
                                any_reachable = true;
                            }
                            self.terminated = false;
                            self.code.push_str(&format!("{}:\n", end_l));
                            if !any_reachable {
                                self.code.push_str("  unreachable\n");
                                self.terminated = true;
                                return Ok("0".into());
                            }
                            let out = self.fresh_tmp();
                            self.code
                                .push_str(&format!("  {} = load i64, ptr {}\n", out, res_slot));
                            return Ok(out);
                        }

                        let nxt_l = self.fresh_lbl("mnxt");
                        let saved_arm = self.save_lexical();
                        match pat {
                            Pattern::Wildcard(_) => {}
                            Pattern::Variant { name, binding, .. } if name == "Some" => {
                                let ok_l = self.fresh_lbl("mopt_ok");
                                self.code.push_str(&format!(
                                    "  br i1 {}, label %{}, label %{}\n{}:\n",
                                    is_some, ok_l, nxt_l, ok_l
                                ));
                                if let Some(bname) = binding {
                                    if bname != "_" {
                                        let bslot = self.fresh_var_slot(bname);
                                        self.code.push_str(&format!(
                                            "  store i64 {}, ptr {}\n",
                                            payload, bslot
                                        ));
                                        self.owned_rc_vars.remove(bname);
                                        self.borrowed_rc_vars.remove(bname);
                                        self.var_types.insert(bname.clone(), payload_ty.clone());
                                    }
                                }
                            }
                            Pattern::Variant { name, .. } if name == "None" => {
                                let ok_l = self.fresh_lbl("mopt_none");
                                self.code.push_str(&format!(
                                    "  br i1 {}, label %{}, label %{}\n{}:\n",
                                    is_some, nxt_l, ok_l, ok_l
                                ));
                            }
                            _ => unreachable!("validated by can_lower_unboxed_opt_match"),
                        }
                        if let Some(guard_expr) = &arm.guard {
                            let mut gtemps = Vec::new();
                            let gv = self.lower_expr_borrowed(guard_expr, &mut gtemps)?;
                            if self.terminated {
                                self.restore_lexical(saved_arm);
                                self.terminated = false;
                                self.code.push_str(&format!("{}:\n", nxt_l));
                                continue;
                            }
                            self.flush_temps(&gtemps);
                            let gc = self.fresh_tmp();
                            let body_l = self.fresh_lbl("mgbody");
                            self.code.push_str(&format!(
                                "  {} = icmp ne i64 {}, 0\n  br i1 {}, label %{}, label %{}\n{}:\n",
                                gc, gv, gc, body_l, nxt_l, body_l
                            ));
                        }
                        let av = if want_owned {
                            self.lower_expr_owned(&arm.body, expected_ty)?
                        } else {
                            let mut atemps = Vec::new();
                            let v = self.lower_expr_borrowed(&arm.body, &mut atemps)?;
                            if !self.terminated {
                                self.flush_temps(&atemps);
                            }
                            v
                        };
                        self.restore_lexical(saved_arm);
                        if !self.terminated {
                            self.code.push_str(&format!(
                                "  store i64 {}, ptr {}\n  br label %{}\n",
                                av, res_slot, end_l
                            ));
                            any_reachable = true;
                        }
                        self.terminated = false;
                        self.code.push_str(&format!("{}:\n", nxt_l));
                    }

                    self.code
                        .push_str(&format!("  br label %{}\n{}:\n", end_l, end_l));
                    let out = self.fresh_tmp();
                    self.code
                        .push_str(&format!("  {} = load i64, ptr {}\n", out, res_slot));
                    return Ok(out);
                }
            }
        }

        let mut mtemps = Vec::new();
        let sv = self.lower_expr_borrowed(scrutinee, &mut mtemps)?;
        if self.terminated {
            return Ok("0".into());
        }
        let temp_idx = self.temp_rc_scopes.len();
        self.temp_rc_scopes.push(mtemps);

        self.slot_id += 1;
        let res_slot = format!("%mres_{}", self.slot_id);
        self.entry_allocas.push_str(&format!(
            "  {} = alloca i64\n  store i64 0, ptr {}\n",
            res_slot, res_slot
        ));
        let end_l = self.fresh_lbl("mend");
        let mut any_reachable = false;

        for arm in arms {
            let is_wild = arm.guard.is_none()
                && arm.patterns.len() == 1
                && matches!(arm.patterns[0], Pattern::Wildcard(_));
            if is_wild {
                let v = if want_owned {
                    self.lower_expr_owned(&arm.body, expected_ty)?
                } else {
                    let mut atemps = Vec::new();
                    let av = self.lower_expr_borrowed(&arm.body, &mut atemps)?;
                    if !self.terminated {
                        self.flush_temps(&atemps);
                    }
                    av
                };
                if !self.terminated {
                    self.code.push_str(&format!(
                        "  store i64 {}, ptr {}\n  br label %{}\n",
                        v, res_slot, end_l
                    ));
                    any_reachable = true;
                }
                self.terminated = false;
                self.code.push_str(&format!("{}:\n", end_l));
                let mt = self.temp_rc_scopes.pop().unwrap();
                if !any_reachable {
                    self.code.push_str("  unreachable\n");
                    self.terminated = true;
                    return Ok("0".into());
                }
                self.flush_temps(&mt);
                let out = self.fresh_tmp();
                self.code
                    .push_str(&format!("  {} = load i64, ptr {}\n", out, res_slot));
                return Ok(out);
            }

            let nxt_l = self.fresh_lbl("mnxt");
            let mut bindings: Vec<(String, String, TypeExpr)> = Vec::new();

            if arm.patterns.len() == 1 {
                self.emit_pattern_check(&sv, &scrutinee_ty, &arm.patterns[0], &nxt_l, &mut bindings)?;
            } else {
                let mat_l = self.fresh_lbl("marm");
                for (pi, p) in arm.patterns.iter().enumerate() {
                    let fail_target = if pi + 1 < arm.patterns.len() {
                        self.fresh_lbl("mor")
                    } else {
                        nxt_l.clone()
                    };
                    let mut pbinds = Vec::new();
                    self.emit_pattern_check(&sv, &scrutinee_ty, p, &fail_target, &mut pbinds)?;
                    self.code.push_str(&format!("  br label %{}\n", mat_l));
                    if pi + 1 < arm.patterns.len() {
                        self.code.push_str(&format!("{}:\n", fail_target));
                    }
                }
                self.code.push_str(&format!("{}:\n", mat_l));
            }

            let saved_arm = self.save_lexical();
            for (bn, bval, bty) in bindings {
                let bslot = self.fresh_var_slot(&bn);
                self.code
                    .push_str(&format!("  store i64 {}, ptr {}\n", bval, bslot));
                self.owned_rc_vars.remove(&bn);
                if self.type_is_rc(&bty) {
                    self.borrowed_rc_vars.insert(bn.clone());
                } else {
                    self.borrowed_rc_vars.remove(&bn);
                }
                self.var_types.insert(bn, bty);
            }
            if let Some(guard_expr) = &arm.guard {
                let mut gtemps = Vec::new();
                let gv = self.lower_expr_borrowed(guard_expr, &mut gtemps)?;
                if self.terminated {
                    self.restore_lexical(saved_arm);
                    self.terminated = false;
                    self.code.push_str(&format!("{}:\n", nxt_l));
                    continue;
                }
                self.flush_temps(&gtemps);
                let gc = self.fresh_tmp();
                let body_l = self.fresh_lbl("mgbody");
                self.code.push_str(&format!(
                    "  {} = icmp ne i64 {}, 0\n  br i1 {}, label %{}, label %{}\n{}:\n",
                    gc, gv, gc, body_l, nxt_l, body_l
                ));
            }
            let av = if want_owned {
                self.lower_expr_owned(&arm.body, expected_ty)?
            } else {
                let mut atemps = Vec::new();
                let v = self.lower_expr_borrowed(&arm.body, &mut atemps)?;
                if !self.terminated {
                    self.flush_temps(&atemps);
                }
                v
            };
            self.restore_lexical(saved_arm);
            if !self.terminated {
                self.code.push_str(&format!(
                    "  store i64 {}, ptr {}\n  br label %{}\n",
                    av, res_slot, end_l
                ));
                any_reachable = true;
            }
            self.terminated = false;
            self.code.push_str(&format!("{}:\n", nxt_l));
        }

        self.code
            .push_str(&format!("  br label %{}\n{}:\n", end_l, end_l));
        let mt = self.temp_rc_scopes.remove(temp_idx);
        self.flush_temps(&mt);
        let out = self.fresh_tmp();
        self.code
            .push_str(&format!("  {} = load i64, ptr {}\n", out, res_slot));
        Ok(out)
    }

    fn lower_expr_fresh(
        &mut self,
        expr: &Expr,
        expected_ty: Option<&TypeExpr>,
    ) -> Result<String, String> {
        match &expr.kind {
            ExprKind::Int(n) => Ok(n.to_string()),
            ExprKind::Float(x) => Ok((x.to_bits() as i64).to_string()),
            ExprKind::Bool(b) => Ok(if *b { "1" } else { "0" }.into()),
            ExprKind::Str(s) => {
                let gname = self.intern_string_global(s);
                let obj = self.fresh_tmp();
                self.code
                    .push_str(&format!("  {} = ptrtoint ptr @{} to i64\n", obj, gname));
                Ok(obj)
            }
            ExprKind::RecordLit { name, fields, .. } => {
                let layout = self
                    .records
                    .get(name)
                    .cloned()
                    .ok_or_else(|| format!("unknown record `{}`", name))?;
                if let Some(c_lay) = &layout.c_layout {
                    let obj = self.fresh_tmp();
                    let base = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = call i64 @taut_cstruct_alloc(i64 {})\n  {} = call i64 @__tn_cstruct_data_ptr(i64 {})\n",
                        obj, c_lay.size, base, obj
                    ));
                    self.temp_rc_scopes.push(vec![obj.clone()]);
                    for (fname, fexpr) in fields {
                        if let Some(cfl) = c_lay.fields.iter().find(|f| f.name == *fname) {
                            let mut temps = Vec::new();
                            let v = self.lower_expr_borrowed(fexpr, &mut temps)?;
                            if self.terminated {
                                self.temp_rc_scopes.pop();
                                return Ok("0".into());
                            }
                            self.emit_mem_store(&base, cfl.byte_offset as i64, &v, &cfl.ty, false)?;
                            self.flush_temps(&temps);
                        }
                    }
                    self.temp_rc_scopes.pop();
                    return Ok(obj);
                }
                let obj = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = call i64 @taut_rc_alloc(i64 {}, i64 {})\n",
                    obj,
                    layout.tag,
                    layout.fields.len()
                ));
                if layout.rc_mask != 0 {
                    self.code.push_str(&format!(
                        "  call void @__tn_rc_set_rc_mask(i64 {}, i64 {})\n",
                        obj, layout.rc_mask
                    ));
                }
                self.temp_rc_scopes.push(vec![obj.clone()]);
                for (fname, fexpr) in fields {
                    if let Some((idx, fl)) = layout
                        .fields
                        .iter()
                        .enumerate()
                        .find(|(_, f)| f.name == *fname)
                    {
                        let fv = if fl.is_rc {
                            self.lower_expr_owned(fexpr, Some(&fl.ty))?
                        } else {
                            let mut temps = Vec::new();
                            let v = self.lower_expr_borrowed(fexpr, &mut temps)?;
                            if !self.terminated {
                                self.flush_temps(&temps);
                            }
                            v
                        };
                        if self.terminated {
                            self.temp_rc_scopes.pop();
                            return Ok("0".into());
                        }
                        self.code.push_str(&format!(
                            "  call void @__tn_slot_set_prim(i64 {}, i64 {}, i64 {})\n",
                            obj, idx, fv
                        ));
                    }
                }
                self.temp_rc_scopes.pop();
                Ok(obj)
            }
            ExprKind::ArrayRepeat { value, len } => {
                let arr_ty = expected_ty
                    .cloned()
                    .filter(|t| matches!(resolve_alias_ty(t, self.alias_bases), TypeExpr::Array { .. }))
                    .unwrap_or_else(|| TypeExpr::Array {
                        elem: Box::new(self.infer_expr_type(value)),
                        len: *len,
                        span: expr.span,
                    });
                let (elem_ty, alen, stride, elem_is_rc) = self.array_layout(&arr_ty).unwrap();
                if !elem_is_rc {
                    let mut temps = Vec::new();
                    let val = self.lower_expr_borrowed(value, &mut temps)?;
                    if self.terminated {
                        return Ok("0".into());
                    }
                    let total_bytes = alen * stride;
                    let obj = self.fresh_tmp();
                    let base = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = call i64 @taut_cstruct_alloc(i64 {})\n  {} = call i64 @__tn_cstruct_data_ptr(i64 {})\n",
                        obj, total_bytes, base, obj
                    ));
                    if alen <= 16 {
                        for idx in 0..alen {
                            self.emit_mem_store(&base, (idx * stride) as i64, &val, &elem_ty, false)?;
                        }
                    } else {
                        self.slot_id += 1;
                        let islot = format!("%arrep_{}", self.slot_id);
                        self.entry_allocas.push_str(&format!("  {} = alloca i64\n", islot));
                        let hdr = self.fresh_lbl("arr_hdr");
                        let bdy = self.fresh_lbl("arr_bdy");
                        let end = self.fresh_lbl("arr_end");
                        self.code.push_str(&format!(
                            "  store i64 0, ptr {}\n  br label %{}\n{}:\n",
                            islot, hdr, hdr
                        ));
                        let cur = self.fresh_tmp();
                        let cmp = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = load i64, ptr {}\n  {} = icmp slt i64 {}, {}\n  br i1 {}, label %{}, label %{}\n{}:\n",
                            cur, islot, cmp, cur, alen, cmp, bdy, end, bdy
                        ));
                        let boff = self.fresh_tmp();
                        let eptr = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = mul i64 {}, {}\n  {} = add i64 {}, {}\n",
                            boff, cur, stride, eptr, base, boff
                        ));
                        self.emit_mem_store(&eptr, 0, &val, &elem_ty, false)?;
                        let nxt = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = add i64 {}, 1\n  store i64 {}, ptr {}\n  br label %{}\n{}:\n",
                            nxt, cur, nxt, islot, hdr, end
                        ));
                    }
                    self.flush_temps(&temps);
                    return Ok(obj);
                }
                let mut temps = Vec::new();
                let init_v = self.lower_expr_borrowed(value, &mut temps)?;
                if self.terminated {
                    return Ok("0".into());
                }
                let res = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = call i64 @taut_list_filled(i64 {}, i64 {}, i64 1)\n",
                    res, alen, init_v
                ));
                self.flush_temps(&temps);
                Ok(res)
            }
            ExprKind::Cast { expr: inner, ty } | ExprKind::TryCast { expr: inner, ty } => {
                if let ExprKind::Float(x) = &inner.kind {
                    if is_f32_type_expr(ty, self.alias_bases) {
                        return Ok(((*x as f32).to_bits() as i64).to_string());
                    }
                }
                let src_ty = self.infer_expr_type(inner);
                let mut temps = Vec::new();
                let v = self.lower_expr_borrowed(inner, &mut temps)?;
                if self.terminated {
                    return Ok("0".into());
                }
                self.flush_temps(&temps);
                Ok(self.emit_cast(&v, &src_ty, ty))
            }
            ExprKind::List(elems) => {
                if let Some(exp) = expected_ty {
                    if let Some((elem_ty, alen, stride, false)) = self.array_layout(exp) {
                        let total_bytes = alen * stride;
                        let obj = self.fresh_tmp();
                        let base = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = call i64 @taut_cstruct_alloc(i64 {})\n  {} = call i64 @__tn_cstruct_data_ptr(i64 {})\n",
                            obj, total_bytes, base, obj
                        ));
                        self.temp_rc_scopes.push(vec![obj.clone()]);
                        for (idx, e) in elems.iter().enumerate() {
                            let mut temps = Vec::new();
                            let v = self.lower_expr_borrowed(e, &mut temps)?;
                            if self.terminated {
                                self.temp_rc_scopes.pop();
                                return Ok("0".into());
                            }
                            self.emit_mem_store(&base, (idx * stride) as i64, &v, &elem_ty, false)?;
                            self.flush_temps(&temps);
                        }
                        self.temp_rc_scopes.pop();
                        return Ok(obj);
                    }
                }
                if let Some((vec_ty, elem_bytes, _)) = expected_ty
                    .and_then(|t| self.flat_simd_list_info(t))
                    .or_else(|| elems.first().and_then(|e| self.simd_elem_info(&self.infer_expr_type(e))))
                {
                    let obj = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = call i64 @taut_flat_list_filled(i64 {}, i64 {}, ptr null)\n",
                        obj,
                        elems.len(),
                        elem_bytes
                    ));
                    let base = self.fresh_tmp();
                    let data = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = inttoptr i64 {} to ptr\n  {} = getelementptr inbounds i8, ptr {}, i64 40\n",
                        base, obj, data, base
                    ));
                    self.temp_rc_scopes.push(vec![obj.clone()]);
                    for (idx, e) in elems.iter().enumerate() {
                        let mut temps = Vec::new();
                        let vv = self.lower_simd_vec_reg(e, vec_ty, elem_bytes, &mut temps)?;
                        if self.terminated {
                            self.temp_rc_scopes.pop();
                            return Ok("0".into());
                        }
                        let ep = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = getelementptr inbounds {}, ptr {}, i64 {}\n  store {} {}, ptr {}, align 8, !tbaa !10\n",
                            ep, vec_ty, data, idx, vec_ty, vv, ep
                        ));
                        self.flush_temps(&temps);
                    }
                    self.temp_rc_scopes.pop();
                    return Ok(obj);
                }
                if expected_ty
                    .and_then(|t| self.flat_scalar2_list_info(t))
                    .or_else(|| elems.first().and_then(|e| self.scalar2_elem_info(&self.infer_expr_type(e))))
                    .is_some()
                {
                    let obj = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = call i64 @taut_flat_list_filled(i64 {}, i64 2, ptr null)\n",
                        obj,
                        elems.len()
                    ));
                    let base = self.fresh_tmp();
                    let data = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = inttoptr i64 {} to ptr\n  {} = getelementptr inbounds i8, ptr {}, i64 40\n",
                        base, obj, data, base
                    ));
                    self.temp_rc_scopes.push(vec![obj.clone()]);
                    for (idx, e) in elems.iter().enumerate() {
                        let mut temps = Vec::new();
                        let vv = self.lower_expr_borrowed(e, &mut temps)?;
                        if self.terminated {
                            self.temp_rc_scopes.pop();
                            return Ok("0".into());
                        }
                        let v16 = self.fresh_tmp();
                        let ep = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = trunc i64 {} to i16\n  {} = getelementptr inbounds i16, ptr {}, i64 {}\n  store i16 {}, ptr {}, align 2, !tbaa !10\n",
                            v16, vv, ep, data, idx, v16, ep
                        ));
                        self.flush_temps(&temps);
                    }
                    self.temp_rc_scopes.pop();
                    return Ok(obj);
                }
                if expected_ty
                    .and_then(|t| self.flat_scalar4_list_info(t))
                    .or_else(|| elems.first().and_then(|e| self.scalar4_elem_info(&self.infer_expr_type(e))))
                    .is_some()
                {
                    let obj = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = call i64 @taut_flat_list_filled(i64 {}, i64 4, ptr null)\n",
                        obj,
                        elems.len()
                    ));
                    let base = self.fresh_tmp();
                    let data = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = inttoptr i64 {} to ptr\n  {} = getelementptr inbounds i8, ptr {}, i64 40\n",
                        base, obj, data, base
                    ));
                    self.temp_rc_scopes.push(vec![obj.clone()]);
                    for (idx, e) in elems.iter().enumerate() {
                        let mut temps = Vec::new();
                        let vv = self.lower_expr_borrowed(e, &mut temps)?;
                        if self.terminated {
                            self.temp_rc_scopes.pop();
                            return Ok("0".into());
                        }
                        let v32 = self.fresh_tmp();
                        let ep = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = trunc i64 {} to i32\n  {} = getelementptr inbounds i32, ptr {}, i64 {}\n  store i32 {}, ptr {}, align 4, !tbaa !10\n",
                            v32, vv, ep, data, idx, v32, ep
                        ));
                        self.flush_temps(&temps);
                    }
                    self.temp_rc_scopes.pop();
                    return Ok(obj);
                }
                if let Some(pod_lay) = expected_ty
                    .and_then(|t| self.flat_pod_record_list_info(t))
                    .or_else(|| elems.first().and_then(|e| self.pod_record_elem_info(&self.infer_expr_type(e))))
                {
                    let nfields = pod_lay.fields.len();
                    let elem_bytes = nfields * 8;
                    let obj = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = call i64 @taut_flat_pod_list_filled(i64 {}, i64 {}, ptr null)\n",
                        obj,
                        elems.len(),
                        elem_bytes
                    ));
                    if !elems.is_empty() {
                        let base = self.fresh_tmp();
                        let data = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = inttoptr i64 {} to ptr\n  {} = getelementptr inbounds i8, ptr {}, i64 40\n",
                            base, obj, data, base
                        ));
                        self.temp_rc_scopes.push(vec![obj.clone()]);
                        for (idx, e) in elems.iter().enumerate() {
                            let ep = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = getelementptr inbounds i64, ptr {}, i64 {}\n",
                                ep, data, idx * nfields
                            ));
                            self.emit_eval_pod_into_fields_ptr(e, &ep, &pod_lay)?;
                            if self.terminated {
                                self.temp_rc_scopes.pop();
                                return Ok("0".into());
                            }
                        }
                        self.temp_rc_scopes.pop();
                    }
                    return Ok(obj);
                }
                let exp_elem_ty = expected_ty.and_then(|t| self.list_elem_ty(t));
                let elem_is_rc = exp_elem_ty
                    .as_ref()
                    .is_some_and(|et| self.type_is_rc(et))
                    || elems.iter().any(|e| self.expr_produces_rc(e));
                let obj = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = call i64 @taut_rc_alloc(i64 {}, i64 {})\n",
                    obj,
                    TAG_LIST,
                    elems.len()
                ));
                if elem_is_rc {
                    self.code.push_str(&format!(
                        "  call void @__tn_rc_set_rc_mask(i64 {}, i64 {})\n",
                        obj, RC_MASK_ALL as i64
                    ));
                }
                self.temp_rc_scopes.push(vec![obj.clone()]);
                for (idx, e) in elems.iter().enumerate() {
                    let ev = if elem_is_rc {
                        self.lower_expr_owned(e, exp_elem_ty.as_ref())?
                    } else {
                        let mut temps = Vec::new();
                        let v = self.lower_expr_borrowed(e, &mut temps)?;
                        if !self.terminated {
                            self.flush_temps(&temps);
                        }
                        v
                    };
                    if self.terminated {
                        self.temp_rc_scopes.pop();
                        return Ok("0".into());
                    }
                    self.code.push_str(&format!(
                        "  call void @__tn_slot_set_prim(i64 {}, i64 {}, i64 {})\n",
                        obj, idx, ev
                    ));
                }
                self.temp_rc_scopes.pop();
                Ok(obj)
            }
            ExprKind::Tuple(elems) => {
                let exp_elems = expected_ty.and_then(|t| match resolve_alias_ty(t, self.alias_bases) {
                    TypeExpr::Tuple(es, _) => Some(es),
                    _ => None,
                });
                let obj = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = call i64 @taut_rc_alloc(i64 {}, i64 {})\n",
                    obj,
                    TAG_TUPLE,
                    elems.len()
                ));
                let mut rc_mask = 0u64;
                for (idx, e) in elems.iter().enumerate() {
                    let ety = exp_elems.as_ref().and_then(|es| es.get(idx));
                    let is_rc = ety.is_some_and(|t| self.type_is_rc(t)) || self.expr_produces_rc(e);
                    if is_rc {
                        if idx >= 64 {
                            return Err(format!(
                                "E0705: tuple RC element at slot {} exceeds 64-slot inline RC mask limit",
                                idx
                            ));
                        }
                        rc_mask |= 1u64 << idx;
                    }
                }
                if rc_mask != 0 {
                    self.code.push_str(&format!(
                        "  call void @__tn_rc_set_rc_mask(i64 {}, i64 {})\n",
                        obj, rc_mask as i64
                    ));
                }
                self.temp_rc_scopes.push(vec![obj.clone()]);
                for (idx, e) in elems.iter().enumerate() {
                    let ety = exp_elems.as_ref().and_then(|es| es.get(idx));
                    let is_rc = ety.is_some_and(|t| self.type_is_rc(t)) || self.expr_produces_rc(e);
                    let ev = if is_rc {
                        self.lower_expr_owned(e, ety)?
                    } else {
                        let mut temps = Vec::new();
                        let v = self.lower_expr_borrowed(e, &mut temps)?;
                        if !self.terminated {
                            self.flush_temps(&temps);
                        }
                        v
                    };
                    if self.terminated {
                        self.temp_rc_scopes.pop();
                        return Ok("0".into());
                    }
                    self.code.push_str(&format!(
                        "  call void @__tn_slot_set_prim(i64 {}, i64 {}, i64 {})\n",
                        obj, idx, ev
                    ));
                }
                self.temp_rc_scopes.pop();
                Ok(obj)
            }
            ExprKind::Unary { op, expr } => {
                let sk = self.scalar_kind_of_expr(expr);
                let is_flt = self.is_float_expr(expr);
                let mut temps = Vec::new();
                let v = self.lower_expr_borrowed(expr, &mut temps)?;
                if self.terminated {
                    return Ok("0".into());
                }
                self.flush_temps(&temps);
                let r = self.fresh_tmp();
                match op {
                    UnOp::Neg => {
                        if matches!(sk, Some(ScalarKind::F16 | ScalarKind::BF16)) {
                            self.code.push_str(&format!("  {} = xor i64 {}, 32768\n", r, v));
                        } else if sk == Some(ScalarKind::F32) {
                            let t32 = self.fresh_tmp();
                            let fv = self.fresh_tmp();
                            let nf = self.fresh_tmp();
                            let b32 = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = trunc i64 {} to i32\n  {} = bitcast i32 {} to float\n  {} = fneg float {}\n  {} = bitcast float {} to i32\n  {} = zext i32 {} to i64\n",
                                t32, v, fv, t32, nf, fv, b32, nf, r, b32
                            ));
                        } else if is_flt {
                            let fv = self.fresh_tmp();
                            let nf = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = bitcast i64 {} to double\n  {} = fneg double {}\n  {} = bitcast double {} to i64\n",
                                fv, v, nf, fv, r, nf
                            ));
                        } else {
                            self.code.push_str(&format!("  {} = sub i64 0, {}\n", r, v));
                            if let Some(k) = sk {
                                return Ok(self.normalize_scalar(&r, k));
                            }
                        }
                    }
                    UnOp::BitNot => {
                        self.code.push_str(&format!("  {} = xor i64 {}, -1\n", r, v));
                        if let Some(k) = sk {
                            return Ok(self.normalize_scalar(&r, k));
                        }
                    }
                    UnOp::Not => {
                        let c = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = icmp eq i64 {}, 0\n  {} = zext i1 {} to i64\n",
                            c, v, r, c
                        ));
                    }
                }
                Ok(r)
            }
            ExprKind::Binary {
                op: BinOp::And,
                left,
                right,
            } => {
                self.slot_id += 1;
                let slot = format!("%and_{}", self.slot_id);
                self.entry_allocas.push_str(&format!(
                    "  {} = alloca i64\n  store i64 0, ptr {}\n",
                    slot, slot
                ));
                let mut ltemps = Vec::new();
                let l = self.lower_expr_borrowed(left, &mut ltemps)?;
                if self.terminated {
                    return Ok(l);
                }
                self.flush_temps(&ltemps);
                let lb = self.fresh_tmp();
                let rhs_l = self.fresh_lbl("and_rhs");
                let end_l = self.fresh_lbl("and_end");
                self.code.push_str(&format!(
                    "  store i64 0, ptr {}\n  {} = icmp ne i64 {}, 0\n  br i1 {}, label %{}, label %{}\n{}:\n",
                    slot, lb, l, lb, rhs_l, end_l, rhs_l
                ));
                let mut rtemps = Vec::new();
                let r = self.lower_expr_borrowed(right, &mut rtemps)?;
                if !self.terminated {
                    self.flush_temps(&rtemps);
                    let rb = self.fresh_tmp();
                    let rz = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = icmp ne i64 {}, 0\n  {} = zext i1 {} to i64\n  store i64 {}, ptr {}\n  br label %{}\n",
                        rb, r, rz, rb, rz, slot, end_l
                    ));
                }
                self.terminated = false;
                self.code.push_str(&format!("{}:\n", end_l));
                let out = self.fresh_tmp();
                self.code
                    .push_str(&format!("  {} = load i64, ptr {}\n", out, slot));
                Ok(out)
            }
            ExprKind::Binary {
                op: BinOp::Or,
                left,
                right,
            } => {
                self.slot_id += 1;
                let slot = format!("%or_{}", self.slot_id);
                self.entry_allocas.push_str(&format!(
                    "  {} = alloca i64\n  store i64 0, ptr {}\n",
                    slot, slot
                ));
                let mut ltemps = Vec::new();
                let l = self.lower_expr_borrowed(left, &mut ltemps)?;
                if self.terminated {
                    return Ok(l);
                }
                self.flush_temps(&ltemps);
                let lb = self.fresh_tmp();
                let rhs_l = self.fresh_lbl("or_rhs");
                let end_l = self.fresh_lbl("or_end");
                self.code.push_str(&format!(
                    "  store i64 1, ptr {}\n  {} = icmp ne i64 {}, 0\n  br i1 {}, label %{}, label %{}\n{}:\n",
                    slot, lb, l, lb, end_l, rhs_l, rhs_l
                ));
                let mut rtemps = Vec::new();
                let r = self.lower_expr_borrowed(right, &mut rtemps)?;
                if !self.terminated {
                    self.flush_temps(&rtemps);
                    let rb = self.fresh_tmp();
                    let rz = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = icmp ne i64 {}, 0\n  {} = zext i1 {} to i64\n  store i64 {}, ptr {}\n  br label %{}\n",
                        rb, r, rz, rb, rz, slot, end_l
                    ));
                }
                self.terminated = false;
                self.code.push_str(&format!("{}:\n", end_l));
                let out = self.fresh_tmp();
                self.code
                    .push_str(&format!("  {} = load i64, ptr {}\n", out, slot));
                Ok(out)
            }
            ExprKind::Binary {
                op: BinOp::Implies,
                left,
                right,
            } => {
                self.slot_id += 1;
                let slot = format!("%imp_{}", self.slot_id);
                self.entry_allocas.push_str(&format!(
                    "  {} = alloca i64\n  store i64 0, ptr {}\n",
                    slot, slot
                ));
                let mut ltemps = Vec::new();
                let l = self.lower_expr_borrowed(left, &mut ltemps)?;
                if self.terminated {
                    return Ok(l);
                }
                self.flush_temps(&ltemps);
                let lb = self.fresh_tmp();
                let rhs_l = self.fresh_lbl("imp_rhs");
                let end_l = self.fresh_lbl("imp_end");
                // `left => right`: store 1 (true); if `left != 0`, branch to `rhs_l`, else short-circuit to `end_l`!
                self.code.push_str(&format!(
                    "  store i64 1, ptr {}\n  {} = icmp ne i64 {}, 0\n  br i1 {}, label %{}, label %{}\n{}:\n",
                    slot, lb, l, lb, rhs_l, end_l, rhs_l
                ));
                let mut rtemps = Vec::new();
                let r = self.lower_expr_borrowed(right, &mut rtemps)?;
                if !self.terminated {
                    self.flush_temps(&rtemps);
                    let rb = self.fresh_tmp();
                    let rz = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = icmp ne i64 {}, 0\n  {} = zext i1 {} to i64\n  store i64 {}, ptr {}\n  br label %{}\n",
                        rb, r, rz, rb, rz, slot, end_l
                    ));
                }
                self.terminated = false;
                self.code.push_str(&format!("{}:\n", end_l));
                let out = self.fresh_tmp();
                self.code
                    .push_str(&format!("  {} = load i64, ptr {}\n", out, slot));
                Ok(out)
            }
            ExprKind::Binary { op, left, right } => {
                let tcmp = self.is_text_expr(left) || self.is_text_expr(right);
                let lk = self.scalar_kind_of_expr(left);
                let rk = self.scalar_kind_of_expr(right);
                let eff_sk = match (lk, rk) {
                    (Some(ScalarKind::I64), Some(k)) if k != ScalarKind::I64 && matches!(left.kind, ExprKind::Int(_)) => Some(k),
                    (Some(ScalarKind::F32), _) | (_, Some(ScalarKind::F32)) => Some(ScalarKind::F32),
                    (Some(ScalarKind::F16), _) | (_, Some(ScalarKind::F16)) => Some(ScalarKind::F16),
                    (Some(ScalarKind::BF16), _) | (_, Some(ScalarKind::BF16)) => Some(ScalarKind::BF16),
                    (Some(k), _) => Some(k),
                    (None, k) => k,
                };
                let float_op = self.is_float_expr(left) || self.is_float_expr(right);
                let mut ltemps = Vec::new();
                let l = self.lower_expr_borrowed(left, &mut ltemps)?;
                if self.terminated {
                    return Ok("0".into());
                }
                self.temp_rc_scopes.push(ltemps);
                let mut rtemps = Vec::new();
                let r = self.lower_expr_borrowed(right, &mut rtemps)?;
                let mut temps = self.temp_rc_scopes.pop().unwrap();
                if self.terminated {
                    return Ok("0".into());
                }
                temps.extend(rtemps);
                if *op == BinOp::Concat {
                    let res = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = call i64 @taut_str_concat(i64 {}, i64 {})\n",
                        res, l, r
                    ));
                    self.flush_temps(&temps);
                    return Ok(res);
                }
                if tcmp && matches!(op, BinOp::Eq | BinOp::Ne) {
                    let eq = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = call i64 @__tn_text_eq(i64 {}, i64 {})\n",
                        eq, l, r
                    ));
                    self.flush_temps(&temps);
                    if *op == BinOp::Eq {
                        return Ok(eq);
                    }
                    let c = self.fresh_tmp();
                    let res = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = icmp eq i64 {}, 0\n  {} = zext i1 {} to i64\n",
                        c, eq, res, c
                    ));
                    return Ok(res);
                }
                self.flush_temps(&temps);
                if matches!(eff_sk, Some(ScalarKind::F16 | ScalarKind::BF16)) {
                    let is_f16 = eff_sk == Some(ScalarKind::F16);
                    let lf = if is_f16 { self.emit_f16_to_float(&l) } else { self.emit_bf16_to_float(&l) };
                    let rf = if is_f16 { self.emit_f16_to_float(&r) } else { self.emit_bf16_to_float(&r) };
                    match op {
                        BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div => {
                            let fop = match op {
                                BinOp::Add => "fadd",
                                BinOp::Sub => "fsub",
                                BinOp::Mul => "fmul",
                                BinOp::Div => "fdiv",
                                _ => unreachable!(),
                            };
                            let fres = self.fresh_tmp();
                            self.code.push_str(&format!("  {} = {} float {}, {}\n", fres, fop, lf, rf));
                            let out = if is_f16 {
                                self.emit_float_to_f16(&fres)
                            } else {
                                self.emit_float_to_bf16(&fres)
                            };
                            return Ok(out);
                        }
                        BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                            let pred = match op {
                                BinOp::Eq => "oeq",
                                BinOp::Ne => "une",
                                BinOp::Lt => "olt",
                                BinOp::Le => "ole",
                                BinOp::Gt => "ogt",
                                BinOp::Ge => "oge",
                                _ => unreachable!(),
                            };
                            let c = self.fresh_tmp();
                            let res = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = fcmp {} float {}, {}\n  {} = zext i1 {} to i64\n",
                                c, pred, lf, rf, res, c
                            ));
                            return Ok(res);
                        }
                        other => return Err(format!("unsupported float16/bfloat16 op {:?} in LLVM codegen", other)),
                    }
                }
                if eff_sk == Some(ScalarKind::F32) {
                    let l32 = self.fresh_tmp();
                    let r32 = self.fresh_tmp();
                    let lf = self.fresh_tmp();
                    let rf = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = trunc i64 {} to i32\n  {} = trunc i64 {} to i32\n  {} = bitcast i32 {} to float\n  {} = bitcast i32 {} to float\n",
                        l32, l, r32, r, lf, l32, rf, r32
                    ));
                    let res = self.fresh_tmp();
                    match op {
                        BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div => {
                            let fop = match op {
                                BinOp::Add => "fadd",
                                BinOp::Sub => "fsub",
                                BinOp::Mul => "fmul",
                                BinOp::Div => "fdiv",
                                _ => unreachable!(),
                            };
                            let fres = self.fresh_tmp();
                            let b32 = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = {} float {}, {}\n  {} = bitcast float {} to i32\n  {} = zext i32 {} to i64\n",
                                fres, fop, lf, rf, b32, fres, res, b32
                            ));
                        }
                        BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                            let pred = match op {
                                BinOp::Eq => "oeq",
                                BinOp::Ne => "une",
                                BinOp::Lt => "olt",
                                BinOp::Le => "ole",
                                BinOp::Gt => "ogt",
                                BinOp::Ge => "oge",
                                _ => unreachable!(),
                            };
                            let c = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = fcmp {} float {}, {}\n  {} = zext i1 {} to i64\n",
                                c, pred, lf, rf, res, c
                            ));
                        }
                        other => return Err(format!("unsupported float32 op {:?} in LLVM codegen", other)),
                    }
                    return Ok(res);
                }
                if float_op {
                    let lf = self.fresh_tmp();
                    let rf = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = bitcast i64 {} to double\n  {} = bitcast i64 {} to double\n",
                        lf, l, rf, r
                    ));
                    let res = self.fresh_tmp();
                    match op {
                        BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div => {
                            let fop = match op {
                                BinOp::Add => "fadd",
                                BinOp::Sub => "fsub",
                                BinOp::Mul => "fmul",
                                BinOp::Div => "fdiv",
                                _ => unreachable!(),
                            };
                            let fres = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = {} double {}, {}\n  {} = bitcast double {} to i64\n",
                                fres, fop, lf, rf, res, fres
                            ));
                        }
                        BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                            let pred = match op {
                                BinOp::Eq => "oeq",
                                BinOp::Ne => "une",
                                BinOp::Lt => "olt",
                                BinOp::Le => "ole",
                                BinOp::Gt => "ogt",
                                BinOp::Ge => "oge",
                                _ => unreachable!(),
                            };
                            let c = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = fcmp {} double {}, {}\n  {} = zext i1 {} to i64\n",
                                c, pred, lf, rf, res, c
                            ));
                        }
                        other => return Err(format!("unsupported float op {:?} in LLVM codegen", other)),
                    }
                    return Ok(res);
                }
                let is_unsigned = eff_sk.is_some_and(|k| k.is_unsigned());
                let is_signed_narrow = matches!(eff_sk, Some(ScalarKind::I8 | ScalarKind::I16 | ScalarKind::I32));
                let is_cmp = matches!(
                    op,
                    BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge
                );
                let is_i64_signed = matches!(eff_sk, None | Some(ScalarKind::I64));
                let is_proved_no_ov = self.proved_no_overflow.contains(&expr.span.start);
                let emit_checked_i64 = self.checked_overflow && !is_proved_no_ov && is_i64_signed;
                let res = self.fresh_tmp();
                match op {
                    BinOp::Add => {
                        if emit_checked_i64 {
                            let ov_tup = self.fresh_tmp();
                            let ov_bit = self.fresh_tmp();
                            let ok_lbl = self.fresh_lbl("ov_ok");
                            let trap_lbl = self.fresh_lbl("ov_trap");
                            self.code.push_str(&format!(
                                "  {} = call {{ i64, i1 }} @llvm.sadd.with.overflow.i64(i64 {}, i64 {})\n  {} = extractvalue {{ i64, i1 }} {}, 1\n  br i1 {}, label %{}, label %{}\n{}:\n  call void @taut_rt_overflow_trap(i64 {})\n  unreachable\n{}:\n  {} = extractvalue {{ i64, i1 }} {}, 0\n",
                                ov_tup, l, r, ov_bit, ov_tup, ov_bit, trap_lbl, ok_lbl, trap_lbl, expr.span.line, ok_lbl, res, ov_tup
                            ));
                        } else if is_proved_no_ov && is_i64_signed {
                            self.code.push_str(&format!("  {} = add nsw i64 {}, {}\n", res, l, r));
                        } else {
                            self.code.push_str(&format!("  {} = add i64 {}, {}\n", res, l, r));
                        }
                    }
                    BinOp::Sub => {
                        if emit_checked_i64 {
                            let ov_tup = self.fresh_tmp();
                            let ov_bit = self.fresh_tmp();
                            let ok_lbl = self.fresh_lbl("ov_ok");
                            let trap_lbl = self.fresh_lbl("ov_trap");
                            self.code.push_str(&format!(
                                "  {} = call {{ i64, i1 }} @llvm.ssub.with.overflow.i64(i64 {}, i64 {})\n  {} = extractvalue {{ i64, i1 }} {}, 1\n  br i1 {}, label %{}, label %{}\n{}:\n  call void @taut_rt_overflow_trap(i64 {})\n  unreachable\n{}:\n  {} = extractvalue {{ i64, i1 }} {}, 0\n",
                                ov_tup, l, r, ov_bit, ov_tup, ov_bit, trap_lbl, ok_lbl, trap_lbl, expr.span.line, ok_lbl, res, ov_tup
                            ));
                        } else if is_proved_no_ov && is_i64_signed {
                            self.code.push_str(&format!("  {} = sub nsw i64 {}, {}\n", res, l, r));
                        } else {
                            self.code.push_str(&format!("  {} = sub i64 {}, {}\n", res, l, r));
                        }
                    }
                    BinOp::Mul => {
                        if emit_checked_i64 {
                            let ov_tup = self.fresh_tmp();
                            let ov_bit = self.fresh_tmp();
                            let ok_lbl = self.fresh_lbl("ov_ok");
                            let trap_lbl = self.fresh_lbl("ov_trap");
                            self.code.push_str(&format!(
                                "  {} = call {{ i64, i1 }} @llvm.smul.with.overflow.i64(i64 {}, i64 {})\n  {} = extractvalue {{ i64, i1 }} {}, 1\n  br i1 {}, label %{}, label %{}\n{}:\n  call void @taut_rt_overflow_trap(i64 {})\n  unreachable\n{}:\n  {} = extractvalue {{ i64, i1 }} {}, 0\n",
                                ov_tup, l, r, ov_bit, ov_tup, ov_bit, trap_lbl, ok_lbl, trap_lbl, expr.span.line, ok_lbl, res, ov_tup
                            ));
                        } else if is_proved_no_ov && is_i64_signed {
                            self.code.push_str(&format!("  {} = mul nsw i64 {}, {}\n", res, l, r));
                        } else {
                            self.code.push_str(&format!("  {} = mul i64 {}, {}\n", res, l, r));
                        }
                    }
                    BinOp::Div => {
                        let iop = if is_unsigned { "udiv" } else { "sdiv" };
                        self.code.push_str(&format!("  {} = {} i64 {}, {}\n", res, iop, l, r));
                    }
                    BinOp::Mod => {
                        let iop = if is_unsigned { "urem" } else { "srem" };
                        self.code.push_str(&format!("  {} = {} i64 {}, {}\n", res, iop, l, r));
                    }
                    BinOp::BitAnd => self.code.push_str(&format!("  {} = and i64 {}, {}\n", res, l, r)),
                    BinOp::BitOr => self.code.push_str(&format!("  {} = or i64 {}, {}\n", res, l, r)),
                    BinOp::BitXor => self.code.push_str(&format!("  {} = xor i64 {}, {}\n", res, l, r)),
                    BinOp::Shl => self.code.push_str(&format!("  {} = shl i64 {}, {}\n", res, l, r)),
                    BinOp::Shr => {
                        let iop = if is_signed_narrow { "ashr" } else { "lshr" };
                        self.code.push_str(&format!("  {} = {} i64 {}, {}\n", res, iop, l, r));
                    }
                    BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                        let pred = match op {
                            BinOp::Eq => "eq",
                            BinOp::Ne => "ne",
                            BinOp::Lt => if is_unsigned { "ult" } else { "slt" },
                            BinOp::Le => if is_unsigned { "ule" } else { "sle" },
                            BinOp::Gt => if is_unsigned { "ugt" } else { "sgt" },
                            BinOp::Ge => if is_unsigned { "uge" } else { "sge" },
                            _ => unreachable!(),
                        };
                        let c = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = icmp {} i64 {}, {}\n  {} = zext i1 {} to i64\n",
                            c, pred, l, r, res, c
                        ));
                    }
                    other => return Err(format!("unsupported op {:?} in LLVM codegen", other)),
                }
                if !is_cmp {
                    if let Some(k) = eff_sk {
                        return Ok(self.normalize_scalar(&res, k));
                    }
                }
                Ok(res)
            }
            ExprKind::Call { callee, args } => match &callee.kind {
                ExprKind::Field { target, field } if field == "parse" => {
                    if let ExprKind::Ident(rname) = &target.kind {
                        let tscope = self.temp_rc_scopes.len();
                        self.temp_rc_scopes.push(Vec::new());
                        let mut avals = Vec::new();
                        for a in args {
                            let mut atemps = Vec::new();
                            let av = self.lower_expr_borrowed(&a.value, &mut atemps)?;
                            if self.terminated {
                                self.temp_rc_scopes.pop();
                                return Ok("0".into());
                            }
                            self.temp_rc_scopes[tscope].extend(atemps);
                            avals.push(format!("i64 {}", av));
                        }
                        let temps = self.temp_rc_scopes.pop().unwrap();
                        let res = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = call i64 @taut_fn_{}__parse({})\n",
                            res,
                            sanitize(rname),
                            avals.join(", ")
                        ));
                        self.flush_temps(&temps);
                        return Ok(res);
                    }
                    Err("unsupported `.parse()` target in LLVM".into())
                }
                ExprKind::Field { target, field } => {
                    if let ExprKind::Ident(ename) = &target.kind {
                        let key = format!("{}.{}", ename, field);
                        if let Some(&tag) = self.enum_tags.get(&key) {
                            let ptys = self
                                .enum_variants
                                .get(&key)
                                .map(|vl| vl.payload_tys.clone())
                                .unwrap_or_default();
                            return self.lower_enum_ctor(tag, &ptys, args);
                        }
                    }
                    // Dynamic interface method dispatch: `d.method(args)` where `d: dyn Interface`!
                    let recv_ty = resolve_alias_ty(&self.infer_expr_type(target), self.alias_bases);
                    if let TypeExpr::Dyn { interface, .. } = recv_ty {
                        let dm = self
                            .dyn_interfaces
                            .get(&interface)
                            .and_then(|l| l.methods.iter().find(|m| m.name == *field))
                            .cloned()
                            .ok_or_else(|| {
                                format!("unknown method `{}` on `dyn {}` in LLVM codegen", field, interface)
                            })?;
                        let tscope = self.temp_rc_scopes.len();
                        self.temp_rc_scopes.push(Vec::new());
                        let mut dtemps = Vec::new();
                        let mut d_val = self.lower_expr_borrowed(target, &mut dtemps)?;
                        if self.terminated {
                            self.temp_rc_scopes.pop();
                            return Ok("0".into());
                        }
                        self.temp_rc_scopes[tscope].extend(dtemps);
                        let mut call_args = Vec::new();
                        let mut inout_dyn_slot: Option<(String, String, Option<String>)> = None;

                        if dm.is_inout_self {
                            let d_uniq = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = call i64 @__tn_rc_ensure_unique(i64 {})\n",
                                d_uniq, d_val
                            ));
                            if let ExprKind::Ident(vname) = &target.kind {
                                if let Some(ptr) = self.var_ptrs.get(vname).cloned() {
                                    if self.inout_vars.contains(vname) {
                                        let slot_addr = self.fresh_tmp();
                                        let p = self.fresh_tmp();
                                        self.code.push_str(&format!(
                                            "  {} = load i64, ptr {}\n  {} = inttoptr i64 {} to ptr\n  store i64 {}, ptr {}\n",
                                            slot_addr, ptr, p, slot_addr, d_uniq, p
                                        ));
                                    } else {
                                        self.code
                                            .push_str(&format!("  store i64 {}, ptr {}\n", d_uniq, ptr));
                                    }
                                }
                            }
                            d_val = d_uniq.clone();
                            let data_val = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = call i64 @__tn_slot_get(i64 {}, i64 0)\n",
                                data_val, d_val
                            ));
                            self.slot_id += 1;
                            let slot = format!("%dyn_inout_{}", self.slot_id);
                            self.entry_allocas.push_str(&format!(
                                "  {} = alloca i64\n  store i64 0, ptr {}\n",
                                slot, slot
                            ));
                            let slot_i64 = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  store i64 {}, ptr {}\n  {} = ptrtoint ptr {} to i64\n",
                                data_val, slot, slot_i64, slot
                            ));
                            call_args.push(format!("i64 {}", slot_i64));
                            inout_dyn_slot = Some((d_uniq, slot, None));
                        } else {
                            let data_val = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = call i64 @__tn_slot_get(i64 {}, i64 0)\n",
                                data_val, d_val
                            ));
                            call_args.push(format!("i64 {}", data_val));
                        }

                        let mut writebacks: Vec<(String, String)> = Vec::new();
                        let mut field_writebacks: Vec<(String, usize, String)> = Vec::new();
                        for (idx, a) in args.iter().enumerate() {
                            let is_inout = dm.params_inout.get(idx).copied().unwrap_or(false);
                            if is_inout {
                                match &a.value.kind {
                                    ExprKind::Ident(vn) => {
                                        let cur = self.load_ident_val(vn)?;
                                        self.slot_id += 1;
                                        let tmp_slot = format!("%dyn_io_{}_{}", self.slot_id, idx);
                                        self.entry_allocas.push_str(&format!(
                                            "  {} = alloca i64\n  store i64 0, ptr {}\n",
                                            tmp_slot, tmp_slot
                                        ));
                                        let addr_i = self.fresh_tmp();
                                        self.code.push_str(&format!(
                                            "  store i64 {}, ptr {}\n  {} = ptrtoint ptr {} to i64\n",
                                            cur, tmp_slot, addr_i, tmp_slot
                                        ));
                                        call_args.push(format!("i64 {}", addr_i));
                                        writebacks.push((vn.clone(), tmp_slot));
                                    }
                                    ExprKind::Field { target: obj, field }
                                        if matches!(&obj.kind, ExprKind::Ident(_)) =>
                                    {
                                        let ExprKind::Ident(vn) = &obj.kind else {
                                            unreachable!()
                                        };
                                        let (fidx, _) = self.resolve_field_layout(obj, field)?;
                                        let cur_obj = self.load_ident_val(vn)?;
                                        let uniq_obj = self.fresh_tmp();
                                        self.code.push_str(&format!(
                                            "  {} = call i64 @__tn_rc_ensure_unique(i64 {})\n",
                                            uniq_obj, cur_obj
                                        ));
                                        let vslot = self.var_ptrs[vn].clone();
                                        if self.inout_vars.contains(vn) {
                                            let ai = self.fresh_tmp();
                                            let ap = self.fresh_tmp();
                                            self.code.push_str(&format!(
                                                "  {} = load i64, ptr {}\n  {} = inttoptr i64 {} to ptr\n  store i64 {}, ptr {}\n",
                                                ai, vslot, ap, ai, uniq_obj, ap
                                            ));
                                        } else {
                                            self.code.push_str(&format!(
                                                "  store i64 {}, ptr {}\n",
                                                uniq_obj, vslot
                                            ));
                                        }
                                        let cur_fv = self.fresh_tmp();
                                        self.code.push_str(&format!(
                                            "  {} = call i64 @__tn_slot_get(i64 {}, i64 {})\n",
                                            cur_fv, uniq_obj, fidx
                                        ));
                                        self.slot_id += 1;
                                        let tmp_slot = format!("%dyn_iof_{}_{}", self.slot_id, idx);
                                        self.entry_allocas.push_str(&format!(
                                            "  {} = alloca i64\n  store i64 0, ptr {}\n",
                                            tmp_slot, tmp_slot
                                        ));
                                        let addr_i = self.fresh_tmp();
                                        self.code.push_str(&format!(
                                            "  store i64 {}, ptr {}\n  {} = ptrtoint ptr {} to i64\n",
                                            cur_fv, tmp_slot, addr_i, tmp_slot
                                        ));
                                        call_args.push(format!("i64 {}", addr_i));
                                        field_writebacks.push((uniq_obj, fidx, tmp_slot));
                                    }
                                    _ => {
                                        self.temp_rc_scopes.pop();
                                        return Err("dyn method inout arg must be variable or record field".into());
                                    }
                                }
                            } else {
                                let mut atemps = Vec::new();
                                let av = self.lower_expr_borrowed(&a.value, &mut atemps)?;
                                if self.terminated {
                                    self.temp_rc_scopes.pop();
                                    return Ok("0".into());
                                }
                                self.temp_rc_scopes[tscope].extend(atemps);
                                call_args.push(format!("i64 {}", av));
                            }
                        }
                        let temps = self.temp_rc_scopes.pop().unwrap();

                        let vt_i64 = self.fresh_tmp();
                        let vt_ptr = self.fresh_tmp();
                        let slot_ptr = self.fresh_tmp();
                        let fn_ptr = self.fresh_tmp();
                        let res = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = call i64 @__tn_slot_get(i64 {}, i64 1)\n  {} = inttoptr i64 {} to ptr\n  {} = getelementptr inbounds ptr, ptr {}, i64 {}\n  {} = load ptr, ptr {}\n  {} = call i64 {}({})\n",
                            vt_i64, d_val,
                            vt_ptr, vt_i64,
                            slot_ptr, vt_ptr, dm.slot_idx,
                            fn_ptr, slot_ptr,
                            res, fn_ptr, call_args.join(", ")
                        ));
                        if let Some((d_uniq, slot, _)) = inout_dyn_slot {
                            let updated = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = load i64, ptr {}\n  call void @__tn_slot_set_prim(i64 {}, i64 0, i64 {})\n",
                                updated, slot, d_uniq, updated
                            ));
                        }
                        self.flush_temps(&temps);
                        for (vn, tmp_slot) in writebacks {
                            let updated = self.fresh_tmp();
                            let vslot = self.var_ptrs[&vn].clone();
                            self.code
                                .push_str(&format!("  {} = load i64, ptr {}\n", updated, tmp_slot));
                            if self.inout_vars.contains(&vn) {
                                let ai = self.fresh_tmp();
                                let ap = self.fresh_tmp();
                                self.code.push_str(&format!(
                                    "  {} = load i64, ptr {}\n  {} = inttoptr i64 {} to ptr\n  store i64 {}, ptr {}\n",
                                    ai, vslot, ap, ai, updated, ap
                                ));
                            } else {
                                self.code
                                    .push_str(&format!("  store i64 {}, ptr {}\n", updated, vslot));
                            }
                        }
                        for (uniq_obj, fidx, tmp_slot) in field_writebacks {
                            let updated = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = load i64, ptr {}\n  call void @__tn_slot_set_prim(i64 {}, i64 {}, i64 {})\n",
                                updated, tmp_slot, uniq_obj, fidx, updated
                            ));
                        }
                        return Ok(res);
                    }
                    Err(format!(
                        "unsupported method call `{}` on `{}` in LLVM codegen",
                        field,
                        recv_ty.display_name()
                    ))
                }
                ExprKind::Ident(fname) => {
                    if fname == "__make_closure" && args.len() >= 2 {
                        let csym = match &args[0].value.kind {
                            ExprKind::Str(s) => s.clone(),
                            _ => return Err("__make_closure expects closure fn symbol".into()),
                        };
                        let rc_mask = match &args[1].value.kind {
                            ExprKind::Int(m) => *m,
                            _ => 0,
                        };
                        let captures = &args[2..];
                        let obj = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = call i64 @taut_rc_alloc(i64 {}, i64 {})\n",
                            obj,
                            TAG_CLOSURE,
                            1 + captures.len()
                        ));
                        if rc_mask != 0 {
                            self.code.push_str(&format!(
                                "  call void @__tn_rc_set_rc_mask(i64 {}, i64 {})\n",
                                obj, rc_mask
                            ));
                        }
                        let fptr = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = ptrtoint ptr @taut_fn_{} to i64\n  call void @__tn_slot_set_prim(i64 {}, i64 0, i64 {})\n",
                            fptr,
                            sanitize(&csym),
                            obj,
                            fptr
                        ));
                        self.temp_rc_scopes.push(vec![obj.clone()]);
                        for (k, cap) in captures.iter().enumerate() {
                            let bit = 1i64.checked_shl((k + 1) as u32).unwrap_or(0);
                            let is_rc = (rc_mask & bit) != 0;
                            let cv = if is_rc {
                                self.lower_expr_owned(&cap.value, None)?
                            } else {
                                let mut temps = Vec::new();
                                let v = self.lower_expr_borrowed(&cap.value, &mut temps)?;
                                if !self.terminated {
                                    self.flush_temps(&temps);
                                }
                                v
                            };
                            if self.terminated {
                                self.temp_rc_scopes.pop();
                                return Ok("0".into());
                            }
                            self.code.push_str(&format!(
                                "  call void @__tn_slot_set_prim(i64 {}, i64 {}, i64 {})\n",
                                obj,
                                k + 1,
                                cv
                            ));
                        }
                        self.temp_rc_scopes.pop();
                        return Ok(obj);
                    }
                    if fname == "__closure_get" && args.len() == 2 {
                        let mut etemps = Vec::new();
                        let env = self.lower_expr_borrowed(&args[0].value, &mut etemps)?;
                        if self.terminated {
                            return Ok("0".into());
                        }
                        self.temp_rc_scopes.push(etemps);
                        let mut itemps = Vec::new();
                        let idx = self.lower_expr_borrowed(&args[1].value, &mut itemps)?;
                        let etemps = self.temp_rc_scopes.pop().unwrap();
                        if self.terminated {
                            return Ok("0".into());
                        }
                        let res = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = call i64 @__tn_slot_get(i64 {}, i64 {})\n",
                            res, env, idx
                        ));
                        self.flush_temps(&itemps);
                        self.flush_temps(&etemps);
                        return Ok(res);
                    }
                    if fname == "__call_closure" && !args.is_empty() {
                        let tscope = self.temp_rc_scopes.len();
                        self.temp_rc_scopes.push(Vec::new());
                        let mut ctemps = Vec::new();
                        let cl_val = self.lower_expr_borrowed(&args[0].value, &mut ctemps)?;
                        if self.terminated {
                            self.temp_rc_scopes.pop();
                            return Ok("0".into());
                        }
                        self.temp_rc_scopes[tscope].extend(ctemps);
                        let mut call_args = Vec::with_capacity(args.len());
                        call_args.push(format!("i64 {}", cl_val));
                        for a in &args[1..] {
                            let mut atemps = Vec::new();
                            let av = self.lower_expr_borrowed(&a.value, &mut atemps)?;
                            if self.terminated {
                                self.temp_rc_scopes.pop();
                                return Ok("0".into());
                            }
                            self.temp_rc_scopes[tscope].extend(atemps);
                            call_args.push(format!("i64 {}", av));
                        }
                        let temps = self.temp_rc_scopes.pop().unwrap();
                        let fn_i64 = self.fresh_tmp();
                        let fn_ptr = self.fresh_tmp();
                        let res = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = call i64 @__tn_slot_get(i64 {}, i64 0)\n  {} = inttoptr i64 {} to ptr\n  {} = call i64 {}({})\n",
                            fn_i64,
                            cl_val,
                            fn_ptr,
                            fn_i64,
                            res,
                            fn_ptr,
                            call_args.join(", ")
                        ));
                        self.flush_temps(&temps);
                        return Ok(res);
                    }
                    if fname == "__box_dyn" && args.len() == 3 {
                        let vsym = match &args[1].value.kind {
                            ExprKind::Str(s) => s.clone(),
                            _ => return Err("__box_dyn expects vtable symbol string".into()),
                        };
                        let data_is_rc = matches!(&args[2].value.kind, ExprKind::Int(n) if *n != 0);
                        let data_val = if data_is_rc {
                            self.lower_expr_owned(&args[0].value, None)?
                        } else {
                            let mut temps = Vec::new();
                            let v = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                            if !self.terminated {
                                self.flush_temps(&temps);
                            }
                            v
                        };
                        if self.terminated {
                            return Ok("0".into());
                        }
                        let obj = self.fresh_tmp();
                        let vt_i64 = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = call i64 @taut_rc_alloc(i64 {}, i64 2)\n",
                            obj, TAG_DYN
                        ));
                        if data_is_rc {
                            self.code.push_str(&format!(
                                "  call void @__tn_rc_set_rc_mask(i64 {}, i64 1)\n",
                                obj
                            ));
                        }
                        self.code.push_str(&format!(
                            "  call void @__tn_slot_set_prim(i64 {}, i64 0, i64 {})\n  {} = ptrtoint ptr @{} to i64\n  call void @__tn_slot_set_prim(i64 {}, i64 1, i64 {})\n",
                            obj, data_val,
                            vt_i64, sanitize(&vsym),
                            obj, vt_i64
                        ));
                        return Ok(obj);
                    }
                    if matches!(
                        fname.as_str(),
                        "__print_int"
                            | "__print_float"
                            | "__print_bool"
                            | "__print_text"
                            | "__print_int_part"
                            | "__print_float_part"
                            | "__print_bool_part"
                            | "__print_text_part"
                    ) && args.len() == 1
                    {
                        let rt_sym = match fname.as_str() {
                            "__print_int" => "@taut_rt_print_int",
                            "__print_float" => "@taut_rt_print_float",
                            "__print_bool" => "@taut_rt_print_bool",
                            "__print_text" => "@taut_rt_print_text",
                            "__print_int_part" => "@taut_rt_print_int_part",
                            "__print_float_part" => "@taut_rt_print_float_part",
                            "__print_bool_part" => "@taut_rt_print_bool_part",
                            "__print_text_part" => "@taut_rt_print_text_part",
                            _ => unreachable!(),
                        };
                        let mut temps = Vec::new();
                        let v = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                        if self.terminated {
                            return Ok("0".into());
                        }
                        let res = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = call i64 {}(i64 {})\n",
                            res, rt_sym, v
                        ));
                        self.flush_temps(&temps);
                        return Ok(res);
                    }
                    if fname == "len" && args.len() == 1 {
                        let arg_ty = self.infer_expr_type(&args[0].value);
                        if let Some((_, alen, _, _)) = self.array_layout(&arg_ty) {
                            let mut temps = Vec::new();
                            let _ = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                            if self.terminated {
                                return Ok("0".into());
                            }
                            self.flush_temps(&temps);
                            return Ok(alen.to_string());
                        }
                        if matches!(resolve_alias_ty(&arg_ty, self.alias_bases), TypeExpr::Named { ref name, .. } if name == "BytesSlice") {
                            let mut temps = Vec::new();
                            let v = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                            if self.terminated {
                                return Ok("0".into());
                            }
                            let res = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = call i64 @taut_slice_len(i64 {})\n",
                                res, v
                            ));
                            self.flush_temps(&temps);
                            return Ok(res);
                        }
                        let mut temps = Vec::new();
                        let v = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                        if self.terminated {
                            return Ok("0".into());
                        }
                        let res = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = call i64 @__tn_rc_len(i64 {})\n",
                            res, v
                        ));
                        self.flush_temps(&temps);
                        return Ok(res);
                    }
                    // Native LLVM SIMD vector IR (takes priority over scalar syscall fallback!)
                    if let Some(simd_res) = self.try_emit_simd_builtin(fname, args, expected_ty)? {
                        return Ok(simd_res);
                    }
                    // Native LLVM hardware bit intrinsics
                    if matches!(
                        fname.as_str(),
                        "clz" | "ctz" | "popcnt" | "bswap16" | "bswap32" | "bswap64"
                    ) && args.len() == 1
                    {
                        let mut temps = Vec::new();
                        let v = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                        if self.terminated {
                            return Ok("0".into());
                        }
                        self.flush_temps(&temps);
                        let res = self.fresh_tmp();
                        match fname.as_str() {
                            "clz" => self.code.push_str(&format!(
                                "  {} = call i64 @llvm.ctlz.i64(i64 {}, i1 false)\n",
                                res, v
                            )),
                            "ctz" => self.code.push_str(&format!(
                                "  {} = call i64 @llvm.cttz.i64(i64 {}, i1 false)\n",
                                res, v
                            )),
                            "popcnt" => self.code.push_str(&format!(
                                "  {} = call i64 @llvm.ctpop.i64(i64 {})\n",
                                res, v
                            )),
                            "bswap16" => {
                                let t = self.fresh_tmp();
                                let b = self.fresh_tmp();
                                self.code.push_str(&format!(
                                    "  {} = trunc i64 {} to i16\n  {} = call i16 @llvm.bswap.i16(i16 {})\n  {} = zext i16 {} to i64\n",
                                    t, v, b, t, res, b
                                ));
                            }
                            "bswap32" => {
                                let t = self.fresh_tmp();
                                let b = self.fresh_tmp();
                                self.code.push_str(&format!(
                                    "  {} = trunc i64 {} to i32\n  {} = call i32 @llvm.bswap.i32(i32 {})\n  {} = zext i32 {} to i64\n",
                                    t, v, b, t, res, b
                                ));
                            }
                            _ => self.code.push_str(&format!(
                                "  {} = call i64 @llvm.bswap.i64(i64 {})\n",
                                res, v
                            )),
                        }
                        return Ok(res);
                    }
                    if (fname == "rotl64" || fname == "rotr64") && args.len() == 2 {
                        let mut xtemps = Vec::new();
                        let x = self.lower_expr_borrowed(&args[0].value, &mut xtemps)?;
                        if self.terminated {
                            return Ok("0".into());
                        }
                        self.temp_rc_scopes.push(xtemps);
                        let mut ntemps = Vec::new();
                        let n = self.lower_expr_borrowed(&args[1].value, &mut ntemps)?;
                        let xtemps = self.temp_rc_scopes.pop().unwrap();
                        if self.terminated {
                            return Ok("0".into());
                        }
                        self.flush_temps(&ntemps);
                        self.flush_temps(&xtemps);
                        let res = self.fresh_tmp();
                        let intr = if fname == "rotl64" { "@llvm.fshl.i64" } else { "@llvm.fshr.i64" };
                        self.code.push_str(&format!(
                            "  {} = call i64 {}(i64 {}, i64 {}, i64 {})\n",
                            res, intr, x, x, n
                        ));
                        return Ok(res);
                    }
                    if matches!(
                        fname.as_str(),
                        "wrapping_add" | "wrapping_sub" | "wrapping_mul" | "saturating_add" | "saturating_sub"
                    ) && args.len() == 2
                    {
                        let sk = self
                            .scalar_kind_of_expr(&args[0].value)
                            .or_else(|| self.scalar_kind_of_expr(&args[1].value))
                            .unwrap_or(ScalarKind::I64);
                        let mut atemps = Vec::new();
                        let a = self.lower_expr_borrowed(&args[0].value, &mut atemps)?;
                        if self.terminated {
                            return Ok("0".into());
                        }
                        self.temp_rc_scopes.push(atemps);
                        let mut btemps = Vec::new();
                        let b = self.lower_expr_borrowed(&args[1].value, &mut btemps)?;
                        let atemps = self.temp_rc_scopes.pop().unwrap();
                        if self.terminated {
                            return Ok("0".into());
                        }
                        self.flush_temps(&btemps);
                        self.flush_temps(&atemps);
                        if matches!(fname.as_str(), "wrapping_add" | "wrapping_sub" | "wrapping_mul") {
                            let iop = match fname.as_str() {
                                "wrapping_add" => "add",
                                "wrapping_sub" => "sub",
                                _ => "mul",
                            };
                            let r = self.fresh_tmp();
                            self.code.push_str(&format!("  {} = {} i64 {}, {}\n", r, iop, a, b));
                            return Ok(self.normalize_scalar(&r, sk));
                        }
                        let (ity, bits) = match sk {
                            ScalarKind::I8 | ScalarKind::U8 => ("i8", 8),
                            ScalarKind::I16 | ScalarKind::U16 => ("i16", 16),
                            ScalarKind::I32 | ScalarKind::U32 => ("i32", 32),
                            _ => ("i64", 64),
                        };
                        let prefix = match (fname.as_str(), sk.is_unsigned()) {
                            ("saturating_add", false) => "sadd",
                            ("saturating_add", true) => "uadd",
                            (_, false) => "ssub",
                            (_, true) => "usub",
                        };
                        let res = self.fresh_tmp();
                        if bits == 64 {
                            self.code.push_str(&format!(
                                "  {} = call i64 @llvm.{}.sat.i64(i64 {}, i64 {})\n",
                                res, prefix, a, b
                            ));
                        } else {
                            let ta = self.fresh_tmp();
                            let tb = self.fresh_tmp();
                            let sv = self.fresh_tmp();
                            let ext = if sk.is_unsigned() { "zext" } else { "sext" };
                            self.code.push_str(&format!(
                                "  {} = trunc i64 {} to {}\n  {} = trunc i64 {} to {}\n  {} = call {} @llvm.{}.sat.{}({} {}, {} {})\n  {} = {} {} {} to i64\n",
                                ta, a, ity, tb, b, ity, sv, ity, prefix, ity, ity, ta, ity, tb, res, ext, ity, sv
                            ));
                        }
                        return Ok(res);
                    }
                    if is_consuming_cow_builtin(fname) && !args.is_empty() {
                        let csym = *self
                            .syscall_map
                            .get(fname)
                            .ok_or_else(|| format!("unknown cow builtin `{}`", fname))?;
                        let mut avals = Vec::with_capacity(args.len());
                        let a0 = self.lower_expr_owned(&args[0].value, expected_ty)?;
                        if self.terminated {
                            return Ok("0".into());
                        }
                        avals.push(format!("i64 {}", a0));
                        let tscope = self.temp_rc_scopes.len();
                        self.temp_rc_scopes.push(vec![a0]);
                        for a in &args[1..] {
                            let mut atemps = Vec::new();
                            let av = self.lower_expr_borrowed(&a.value, &mut atemps)?;
                            if self.terminated {
                                self.temp_rc_scopes.pop();
                                return Ok("0".into());
                            }
                            self.temp_rc_scopes[tscope].extend(atemps);
                            avals.push(format!("i64 {}", av));
                        }
                        let mut all_temps = self.temp_rc_scopes.pop().unwrap();
                        all_temps.remove(0); // `a0` is consumed by the COW builtin
                        let res = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = call i64 @{}({})\n",
                            res,
                            csym,
                            avals.join(", ")
                        ));
                        self.flush_temps(&all_temps);
                        return Ok(res);
                    }
                    if fname == "task_spawn" && args.len() == 1 {
                        let cl = self.lower_expr_owned(&args[0].value, None)?;
                        if self.terminated {
                            return Ok("0".into());
                        }
                        let res = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = call i64 @taut_sched_spawn_owned(i64 {})\n",
                            res, cl
                        ));
                        return Ok(res);
                    }
                    if fname == "null_ptr" && args.is_empty() {
                        return Ok("0".to_string());
                    }
                    if fname == "ptr_is_null" && args.len() == 1 {
                        let mut temps = Vec::new();
                        let p = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                        if self.terminated {
                            return Ok("0".into());
                        }
                        self.flush_temps(&temps);
                        let c = self.fresh_tmp();
                        let r = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = icmp eq i64 {}, 0\n  {} = zext i1 {} to i64\n",
                            c, p, r, c
                        ));
                        return Ok(r);
                    }
                    if (fname == "ptr_of" || fname == "mut_ptr_of") && args.len() == 1 {
                        let arg = &args[0].value;
                        let aty = self.infer_expr_type(arg);
                        let abase = resolve_alias_ty(&aty, self.alias_bases);
                        let is_buf = self.is_c_value_type(&abase)
                            || matches!(&abase, TypeExpr::Named { name, .. } if name == "Bytes" || name == "Text");
                        if is_buf {
                            if fname == "mut_ptr_of" {
                                if let ExprKind::Ident(vname) = &arg.kind {
                                    let cur = self.load_ident_val(vname)?;
                                    let uniq = self.fresh_tmp();
                                    let dp = self.fresh_tmp();
                                    self.code.push_str(&format!(
                                        "  {} = call i64 @__tn_rc_ensure_unique(i64 {})\n",
                                        uniq, cur
                                    ));
                                    let vslot = self.var_ptrs[vname].clone();
                                    if self.inout_vars.contains(vname) {
                                        let ai = self.fresh_tmp();
                                        let ap = self.fresh_tmp();
                                        self.code.push_str(&format!(
                                            "  {} = load i64, ptr {}\n  {} = inttoptr i64 {} to ptr\n  store i64 {}, ptr {}\n",
                                            ai, vslot, ap, ai, uniq, ap
                                        ));
                                    } else {
                                        self.code.push_str(&format!(
                                            "  store i64 {}, ptr {}\n",
                                            uniq, vslot
                                        ));
                                    }
                                    self.code.push_str(&format!(
                                        "  {} = call i64 @__tn_cstruct_data_ptr(i64 {})\n",
                                        dp, uniq
                                    ));
                                    return Ok(dp);
                                }
                            }
                            let mut temps = Vec::new();
                            let v = self.lower_expr_borrowed(arg, &mut temps)?;
                            if self.terminated {
                                return Ok("0".into());
                            }
                            let dp = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = call i64 @__tn_cstruct_data_ptr(i64 {})\n",
                                dp, v
                            ));
                            self.flush_temps(&temps);
                            return Ok(dp);
                        }
                        if let ExprKind::Ident(vname) = &arg.kind {
                            if let Some(slot) = self.var_ptrs.get(vname).cloned() {
                                if self.inout_vars.contains(vname) {
                                    let p = self.fresh_tmp();
                                    self.code.push_str(&format!("  {} = load i64, ptr {}\n", p, slot));
                                    return Ok(p);
                                }
                                let p = self.fresh_tmp();
                                self.code.push_str(&format!("  {} = ptrtoint ptr {} to i64\n", p, slot));
                                return Ok(p);
                            }
                        }
                        let mut temps = Vec::new();
                        let v = self.lower_expr_borrowed(arg, &mut temps)?;
                        if self.terminated {
                            return Ok("0".into());
                        }
                        self.slot_id += 1;
                        let s = format!("%ptrof_{}", self.slot_id);
                        self.entry_allocas.push_str(&format!("  {} = alloca i64\n", s));
                        let p = self.fresh_tmp();
                        self.code.push_str(&format!("  {} = ptrtoint ptr {} to i64\n", p, s));
                        self.emit_mem_store(&p, 0, &v, &abase, false)?;
                        self.flush_temps(&temps);
                        return Ok(p);
                    }
                    if fname == "__ptr_add" && args.len() == 3 {
                        let tscope = self.temp_rc_scopes.len();
                        self.temp_rc_scopes.push(Vec::new());
                        let mut t0 = Vec::new();
                        let p = self.lower_expr_borrowed(&args[0].value, &mut t0)?;
                        if self.terminated {
                            self.temp_rc_scopes.pop();
                            return Ok("0".into());
                        }
                        self.temp_rc_scopes[tscope].extend(t0);
                        let mut t1 = Vec::new();
                        let n = self.lower_expr_borrowed(&args[1].value, &mut t1)?;
                        if self.terminated {
                            self.temp_rc_scopes.pop();
                            return Ok("0".into());
                        }
                        self.temp_rc_scopes[tscope].extend(t1);
                        let mut t2 = Vec::new();
                        let sz = self.lower_expr_borrowed(&args[2].value, &mut t2)?;
                        let mut temps = self.temp_rc_scopes.pop().unwrap();
                        if self.terminated {
                            return Ok("0".into());
                        }
                        temps.extend(t2);
                        self.flush_temps(&temps);
                        let off = self.fresh_tmp();
                        let res = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = mul i64 {}, {}\n  {} = add i64 {}, {}\n",
                            off, n, sz, res, p, off
                        ));
                        return Ok(res);
                    }
                    if (fname == "ptr_read" || fname == "volatile_read") && args.len() == 1 {
                        let pty = self.infer_expr_type(&args[0].value);
                        let elem_ty = self
                            .ptr_pointee_ty(&pty)
                            .unwrap_or_else(|| named_ty("Int64"));
                        let mut temps = Vec::new();
                        let p = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                        if self.terminated {
                            return Ok("0".into());
                        }
                        let v = self.emit_mem_load(&p, 0, &elem_ty, fname == "volatile_read")?;
                        self.flush_temps(&temps);
                        return Ok(v);
                    }
                    if (fname == "ptr_write" || fname == "volatile_write") && args.len() == 2 {
                        let pty = self.infer_expr_type(&args[0].value);
                        let elem_ty = self
                            .ptr_pointee_ty(&pty)
                            .unwrap_or_else(|| self.infer_expr_type(&args[1].value));
                        let mut ptemps = Vec::new();
                        let p = self.lower_expr_borrowed(&args[0].value, &mut ptemps)?;
                        if self.terminated {
                            return Ok("0".into());
                        }
                        self.temp_rc_scopes.push(ptemps);
                        let mut vtemps = Vec::new();
                        let v = self.lower_expr_borrowed(&args[1].value, &mut vtemps)?;
                        let ptemps = self.temp_rc_scopes.pop().unwrap();
                        if self.terminated {
                            return Ok("0".into());
                        }
                        self.emit_mem_store(&p, 0, &v, &elem_ty, fname == "volatile_write")?;
                        self.flush_temps(&vtemps);
                        self.flush_temps(&ptemps);
                        return Ok("0".into());
                    }
                    if fname == "c_fn_ptr" && args.len() == 1 {
                        if let ExprKind::Ident(target) = &args[0].value.kind {
                            let res = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = ptrtoint ptr @__taut_ccb_{} to i64\n",
                                res,
                                sanitize(target)
                            ));
                            return Ok(res);
                        }
                        return Err("`c_fn_ptr` requires a top-level function identifier".into());
                    }
                    if let Some(ef) = self.extern_fns.get(fname).cloned() {
                        return self.emit_extern_c_call(&ef, args);
                    }
                    if fname == "push" && args.len() == 2 {
                        let xs_ty = self.infer_expr_type(&args[0].value);
                        if let Some((vec_ty, elem_bytes, _)) = self
                            .flat_simd_list_info(&xs_ty)
                            .or_else(|| expected_ty.and_then(|t| self.flat_simd_list_info(t)))
                            .or_else(|| self.simd_elem_info(&self.infer_expr_type(&args[1].value)))
                        {
                            let xs = self.lower_expr_owned(&args[0].value, expected_ty)?;
                            if self.terminated {
                                return Ok("0".into());
                            }
                            self.temp_rc_scopes.push(vec![xs.clone()]);
                            let mut temps = Vec::new();
                            let vv = self.lower_simd_vec_reg(&args[1].value, vec_ty, elem_bytes, &mut temps)?;
                            self.temp_rc_scopes.pop();
                            if self.terminated {
                                return Ok("0".into());
                            }
                            self.slot_id += 1;
                            let vslot = format!("%fpush_{}", self.slot_id);
                            self.entry_allocas
                                .push_str(&format!("  {} = alloca {}, align 8\n", vslot, vec_ty));
                            let res = self.fresh_tmp();
                            let tag = if elem_bytes == 16 { 17 } else { 18 };
                            self.code.push_str(&format!(
                                "  store {} {}, ptr {}, align 8\n  {} = call i64 @__tn_flat_list_push(i64 {}, i64 {}, i64 {}, ptr {})\n",
                                vec_ty, vv, vslot, res, xs, tag, elem_bytes, vslot
                            ));
                            self.flush_temps(&temps);
                            return Ok(res);
                        }
                        if self
                            .flat_scalar2_list_info(&xs_ty)
                            .or_else(|| expected_ty.and_then(|t| self.flat_scalar2_list_info(t)))
                            .or_else(|| self.scalar2_elem_info(&self.infer_expr_type(&args[1].value)))
                            .is_some()
                        {
                            let xs = self.lower_expr_owned(&args[0].value, expected_ty)?;
                            if self.terminated {
                                return Ok("0".into());
                            }
                            self.temp_rc_scopes.push(vec![xs.clone()]);
                            let mut temps = Vec::new();
                            let vv = self.lower_expr_borrowed(&args[1].value, &mut temps)?;
                            self.temp_rc_scopes.pop();
                            if self.terminated {
                                return Ok("0".into());
                            }
                            let v16 = self.fresh_tmp();
                            self.slot_id += 1;
                            let vslot = format!("%fs2push_{}", self.slot_id);
                            self.entry_allocas.push_str(&format!("  {} = alloca i16, align 2\n", vslot));
                            let res = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = trunc i64 {} to i16\n  store i16 {}, ptr {}, align 2\n  {} = call i64 @__tn_flat_list_push(i64 {}, i64 20, i64 2, ptr {})\n",
                                v16, vv, v16, vslot, res, xs, vslot
                            ));
                            self.flush_temps(&temps);
                            return Ok(res);
                        }
                        if self
                            .flat_scalar4_list_info(&xs_ty)
                            .or_else(|| expected_ty.and_then(|t| self.flat_scalar4_list_info(t)))
                            .or_else(|| self.scalar4_elem_info(&self.infer_expr_type(&args[1].value)))
                            .is_some()
                        {
                            let xs = self.lower_expr_owned(&args[0].value, expected_ty)?;
                            if self.terminated {
                                return Ok("0".into());
                            }
                            self.temp_rc_scopes.push(vec![xs.clone()]);
                            let mut temps = Vec::new();
                            let vv = self.lower_expr_borrowed(&args[1].value, &mut temps)?;
                            self.temp_rc_scopes.pop();
                            if self.terminated {
                                return Ok("0".into());
                            }
                            let v32 = self.fresh_tmp();
                            self.slot_id += 1;
                            let vslot = format!("%fs4push_{}", self.slot_id);
                            self.entry_allocas.push_str(&format!("  {} = alloca i32, align 4\n", vslot));
                            let res = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = trunc i64 {} to i32\n  store i32 {}, ptr {}, align 4\n  {} = call i64 @__tn_flat_list_push(i64 {}, i64 19, i64 4, ptr {})\n",
                                v32, vv, v32, vslot, res, xs, vslot
                            ));
                            self.flush_temps(&temps);
                            return Ok(res);
                        }
                        if let Some(pod_lay) = self
                            .flat_pod_record_list_info(&xs_ty)
                            .or_else(|| expected_ty.and_then(|t| self.flat_pod_record_list_info(t)))
                            .or_else(|| self.pod_record_elem_info(&self.infer_expr_type(&args[1].value)))
                        {
                            let nfields = pod_lay.fields.len();
                            let elem_bytes = nfields * 8;
                            let xs = self.lower_expr_owned(&args[0].value, expected_ty)?;
                            if self.terminated {
                                return Ok("0".into());
                            }
                            self.slot_id += 1;
                            let vslot = format!("%fpodpush_{}", self.slot_id);
                            self.entry_allocas.push_str(&format!(
                                "  {} = alloca [{} x i64], align 8\n",
                                vslot, nfields
                            ));
                            let fptr = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = getelementptr inbounds [{} x i64], ptr {}, i64 0, i64 0\n",
                                fptr, nfields, vslot
                            ));
                            self.temp_rc_scopes.push(vec![xs.clone()]);
                            self.emit_eval_pod_into_fields_ptr(&args[1].value, &fptr, &pod_lay)?;
                            self.temp_rc_scopes.pop();
                            if self.terminated {
                                return Ok("0".into());
                            }
                            let res = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = call i64 @__tn_flat_pod_list_push(i64 {}, i64 {}, ptr {})\n",
                                res, xs, elem_bytes, fptr
                            ));
                            return Ok(res);
                        }
                        let elem_is_rc = self
                            .list_elem_ty(&xs_ty)
                            .is_some_and(|et| self.type_is_rc(&et))
                            || self.expr_produces_rc(&args[1].value);
                        let xs = self.lower_expr_owned(&args[0].value, expected_ty)?;
                        if self.terminated {
                            return Ok("0".into());
                        }
                        self.temp_rc_scopes.push(vec![xs.clone()]);
                        let val = if elem_is_rc {
                            self.lower_expr_owned(&args[1].value, None)?
                        } else {
                            let mut temps = Vec::new();
                            let v = self.lower_expr_borrowed(&args[1].value, &mut temps)?;
                            if !self.terminated {
                                self.flush_temps(&temps);
                            }
                            v
                        };
                        self.temp_rc_scopes.pop();
                        if self.terminated {
                            return Ok("0".into());
                        }
                        if elem_is_rc {
                            self.code.push_str(&format!(
                                "  call void @__tn_rc_set_rc_mask(i64 {}, i64 {})\n",
                                xs, RC_MASK_ALL as i64
                            ));
                        }
                        let res = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = call i64 @__tn_list_push(i64 {}, i64 {})\n",
                            res, xs, val
                        ));
                        return Ok(res);
                    }
                    if fname == "list_filled" && args.len() == 2 {
                        if let Some((vec_ty, elem_bytes, _)) = expected_ty
                            .and_then(|t| self.flat_simd_list_info(t))
                            .or_else(|| self.simd_elem_info(&self.infer_expr_type(&args[1].value)))
                        {
                            let mut ctemps = Vec::new();
                            let count_v = self.lower_expr_borrowed(&args[0].value, &mut ctemps)?;
                            if self.terminated {
                                return Ok("0".into());
                            }
                            self.temp_rc_scopes.push(ctemps);
                            let mut vtemps = Vec::new();
                            let vv = self.lower_simd_vec_reg(&args[1].value, vec_ty, elem_bytes, &mut vtemps)?;
                            let ctemps = self.temp_rc_scopes.pop().unwrap();
                            if self.terminated {
                                return Ok("0".into());
                            }
                            self.slot_id += 1;
                            let islot = format!("%ffill_{}", self.slot_id);
                            self.entry_allocas
                                .push_str(&format!("  {} = alloca {}, align 8\n", islot, vec_ty));
                            let res = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  store {} {}, ptr {}, align 8\n  {} = call i64 @taut_flat_list_filled(i64 {}, i64 {}, ptr {})\n",
                                vec_ty, vv, islot, res, count_v, elem_bytes, islot
                            ));
                            let lf_pos = self.fresh_tmp();
                            let lf_exp = self.fresh_tmp();
                            let lf_nz = self.fresh_tmp();
                            let lf_obj = self.fresh_tmp();
                            let lf_lp = self.fresh_tmp();
                            let lf_len = self.fresh_tmp();
                            let lf_eq = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = icmp sgt i64 {}, 0\n  {} = select i1 {}, i64 {}, i64 0\n  {} = icmp ne i64 {}, 0\n  call void @llvm.assume(i1 {})\n  {} = inttoptr i64 {} to ptr\n  {} = getelementptr inbounds i8, ptr {}, i64 16\n  {} = load i64, ptr {}, align 8, !tbaa !8\n  {} = icmp eq i64 {}, {}\n  call void @llvm.assume(i1 {})\n",
                                lf_pos, count_v,
                                lf_exp, lf_pos, count_v,
                                lf_nz, res,
                                lf_nz,
                                lf_obj, res,
                                lf_lp, lf_obj,
                                lf_len, lf_lp,
                                lf_eq, lf_len, lf_exp,
                                lf_eq
                            ));
                            self.flush_temps(&vtemps);
                            self.flush_temps(&ctemps);
                            return Ok(res);
                        }
                        if expected_ty
                            .and_then(|t| self.flat_scalar2_list_info(t))
                            .or_else(|| self.scalar2_elem_info(&self.infer_expr_type(&args[1].value)))
                            .is_some()
                        {
                            let mut ctemps = Vec::new();
                            let count_v = self.lower_expr_borrowed(&args[0].value, &mut ctemps)?;
                            if self.terminated {
                                return Ok("0".into());
                            }
                            self.temp_rc_scopes.push(ctemps);
                            let mut vtemps = Vec::new();
                            let vv = self.lower_expr_borrowed(&args[1].value, &mut vtemps)?;
                            let ctemps = self.temp_rc_scopes.pop().unwrap();
                            if self.terminated {
                                return Ok("0".into());
                            }
                            let v16 = self.fresh_tmp();
                            self.slot_id += 1;
                            let islot = format!("%fs2fill_{}", self.slot_id);
                            self.entry_allocas.push_str(&format!("  {} = alloca i16, align 2\n", islot));
                            let res = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = trunc i64 {} to i16\n  store i16 {}, ptr {}, align 2\n  {} = call i64 @taut_flat_list_filled(i64 {}, i64 2, ptr {})\n",
                                v16, vv, v16, islot, res, count_v, islot
                            ));
                            self.flush_temps(&vtemps);
                            self.flush_temps(&ctemps);
                            return Ok(res);
                        }
                        if expected_ty
                            .and_then(|t| self.flat_scalar4_list_info(t))
                            .or_else(|| self.scalar4_elem_info(&self.infer_expr_type(&args[1].value)))
                            .is_some()
                        {
                            let mut ctemps = Vec::new();
                            let count_v = self.lower_expr_borrowed(&args[0].value, &mut ctemps)?;
                            if self.terminated {
                                return Ok("0".into());
                            }
                            self.temp_rc_scopes.push(ctemps);
                            let mut vtemps = Vec::new();
                            let vv = self.lower_expr_borrowed(&args[1].value, &mut vtemps)?;
                            let ctemps = self.temp_rc_scopes.pop().unwrap();
                            if self.terminated {
                                return Ok("0".into());
                            }
                            let v32 = self.fresh_tmp();
                            self.slot_id += 1;
                            let islot = format!("%fs4fill_{}", self.slot_id);
                            self.entry_allocas.push_str(&format!("  {} = alloca i32, align 4\n", islot));
                            let res = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = trunc i64 {} to i32\n  store i32 {}, ptr {}, align 4\n  {} = call i64 @taut_flat_list_filled(i64 {}, i64 4, ptr {})\n",
                                v32, vv, v32, islot, res, count_v, islot
                            ));
                            self.flush_temps(&vtemps);
                            self.flush_temps(&ctemps);
                            return Ok(res);
                        }
                        if let Some(pod_lay) = expected_ty
                            .and_then(|t| self.flat_pod_record_list_info(t))
                            .or_else(|| self.pod_record_elem_info(&self.infer_expr_type(&args[1].value)))
                        {
                            let nfields = pod_lay.fields.len();
                            let elem_bytes = nfields * 8;
                            let mut ctemps = Vec::new();
                            let count_v = self.lower_expr_borrowed(&args[0].value, &mut ctemps)?;
                            if self.terminated {
                                return Ok("0".into());
                            }
                            self.slot_id += 1;
                            let islot = format!("%fpodfill_{}", self.slot_id);
                            self.entry_allocas.push_str(&format!(
                                "  {} = alloca [{} x i64], align 8\n",
                                islot, nfields
                            ));
                            let fptr = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = getelementptr inbounds [{} x i64], ptr {}, i64 0, i64 0\n",
                                fptr, nfields, islot
                            ));
                            self.temp_rc_scopes.push(ctemps);
                            self.emit_eval_pod_into_fields_ptr(&args[1].value, &fptr, &pod_lay)?;
                            let ctemps = self.temp_rc_scopes.pop().unwrap();
                            if self.terminated {
                                return Ok("0".into());
                            }
                            let res = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = call i64 @taut_flat_pod_list_filled(i64 {}, i64 {}, ptr {})\n",
                                res, count_v, elem_bytes, fptr
                            ));
                            self.flush_temps(&ctemps);
                            return Ok(res);
                        }
                        let elem_is_rc = expected_ty
                            .and_then(|t| self.list_elem_ty(t))
                            .is_some_and(|et| self.type_is_rc(&et))
                            || self.type_is_rc(&self.infer_expr_type(&args[1].value))
                            || self.expr_produces_rc(&args[1].value);
                        let mut ctemps = Vec::new();
                        let count_v = self.lower_expr_borrowed(&args[0].value, &mut ctemps)?;
                        if self.terminated {
                            return Ok("0".into());
                        }
                        self.temp_rc_scopes.push(ctemps);
                        let mut itemps = Vec::new();
                        let init_v = self.lower_expr_borrowed(&args[1].value, &mut itemps)?;
                        let ctemps = self.temp_rc_scopes.pop().unwrap();
                        if self.terminated {
                            return Ok("0".into());
                        }
                        let res = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = call i64 @taut_list_filled(i64 {}, i64 {}, i64 {})\n",
                            res,
                            count_v,
                            init_v,
                            if elem_is_rc { 1 } else { 0 }
                        ));
                        let lf_pos = self.fresh_tmp();
                        let lf_exp = self.fresh_tmp();
                        let lf_nz = self.fresh_tmp();
                        let lf_obj = self.fresh_tmp();
                        let lf_lp = self.fresh_tmp();
                        let lf_len = self.fresh_tmp();
                        let lf_eq = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = icmp sgt i64 {}, 0\n  {} = select i1 {}, i64 {}, i64 0\n  {} = icmp ne i64 {}, 0\n  call void @llvm.assume(i1 {})\n  {} = inttoptr i64 {} to ptr\n  {} = getelementptr inbounds i8, ptr {}, i64 16\n  {} = load i64, ptr {}, align 8, !tbaa !8\n  {} = icmp eq i64 {}, {}\n  call void @llvm.assume(i1 {})\n",
                            lf_pos, count_v,
                            lf_exp, lf_pos, count_v,
                            lf_nz, res,
                            lf_nz,
                            lf_obj, res,
                            lf_lp, lf_obj,
                            lf_len, lf_lp,
                            lf_eq, lf_len, lf_exp,
                            lf_eq
                        ));
                        self.flush_temps(&itemps);
                        self.flush_temps(&ctemps);
                        return Ok(res);
                    }
                    if fname == "list_pop_shrink" && args.len() == 1 {
                        let xs = self.lower_expr_owned(&args[0].value, expected_ty)?;
                        if self.terminated {
                            return Ok("0".into());
                        }
                        let res = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = call i64 @__tn_list_pop_shrink(i64 {})\n",
                            res, xs
                        ));
                        return Ok(res);
                    }
                    if fname == "__rc_tag" && args.len() == 1 {
                        let mut temps = Vec::new();
                        let v = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                        if self.terminated {
                            return Ok("0".into());
                        }
                        let res = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = call i64 @taut_rc_get_tag(i64 {})\n",
                            res, v
                        ));
                        self.flush_temps(&temps);
                        return Ok(res);
                    }
                    if fname == "panic" && args.len() == 1 {
                        let mut temps = Vec::new();
                        let msg = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                        if self.terminated {
                            return Ok("0".into());
                        }
                        let file_s = self.source_file_for_span(expr.span);
                        let file_p = self.emit_cstr_ptr_i64(&file_s);
                        let res = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = call i64 @taut_rt_panic(i64 {}, i64 {}, i64 {})\n",
                            res, msg, file_p, expr.span.line
                        ));
                        self.flush_temps(&temps);
                        return Ok(res);
                    }
                    if fname == "yield_val" && args.len() == 1 {
                        let mut temps = Vec::new();
                        let v = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                        if self.terminated {
                            return Ok("0".into());
                        }
                        self.flush_temps(&temps);
                        let res = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = call i64 @taut_async_yield_create(i64 {})\n",
                            res, v
                        ));
                        return Ok(res);
                    }
                    if fname == "block_on" && args.len() == 1 {
                        let f = self.lower_expr_owned(&args[0].value, None)?;
                        if self.terminated {
                            return Ok("0".into());
                        }
                        let res = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = call i64 @taut_async_block_on(i64 {})\n",
                            res, f
                        ));
                        return Ok(res);
                    }
                    if fname == "async_task" && args.len() == 1 {
                        return self.lower_expr_owned(&args[0].value, None);
                    }
                    if fname == "future_poll" && args.len() == 1 {
                        let mut temps = Vec::new();
                        let fut = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                        if self.terminated {
                            return Ok("0".into());
                        }
                        let rdy = self.fresh_tmp();
                        let cmp = self.fresh_tmp();
                        let out = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = call i64 @taut_async_poll_frame(i64 {})\n  {} = icmp ne i64 {}, 0\n  {} = zext i1 {} to i64\n",
                            rdy, fut, cmp, rdy, out, cmp
                        ));
                        self.flush_temps(&temps);
                        return Ok(out);
                    }
                    if fname == "future_result" && args.len() == 1 {
                        let mut temps = Vec::new();
                        let fut = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                        if self.terminated {
                            return Ok("0".into());
                        }
                        let res = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = call i64 @taut_async_take_result(i64 {})\n",
                            res, fut
                        ));
                        self.flush_temps(&temps);
                        return Ok(res);
                    }
                    if fname == "future_wait_hint" && args.len() == 1 {
                        let mut temps = Vec::new();
                        let fut = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                        if self.terminated {
                            return Ok("0".into());
                        }
                        let hint = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = call i64 @taut_async_wait_hint(i64 {})\n",
                            hint, fut
                        ));
                        self.flush_temps(&temps);
                        return Ok(hint);
                    }
                    if let Some(&csym) = self.syscall_map.get(fname) {
                        let tscope = self.temp_rc_scopes.len();
                        self.temp_rc_scopes.push(Vec::new());
                        let mut avals = Vec::new();
                        for a in args {
                            let mut atemps = Vec::new();
                            let av = self.lower_expr_borrowed(&a.value, &mut atemps)?;
                            if self.terminated {
                                self.temp_rc_scopes.pop();
                                return Ok("0".into());
                            }
                            self.temp_rc_scopes[tscope].extend(atemps);
                            avals.push(format!("i64 {}", av));
                        }
                        let temps = self.temp_rc_scopes.pop().unwrap();
                        let res = self.fresh_tmp();
                        let target_sym = match csym {
                            "taut_byte_at" => "__tn_byte_at",
                            "taut_buf_push_byte" => "__tn_buf_push_byte",
                            _ => csym,
                        };
                        self.code.push_str(&format!(
                            "  {} = call i64 @{}({})\n",
                            res,
                            target_sym,
                            avals.join(", ")
                        ));
                        self.flush_temps(&temps);
                        return Ok(res);
                    }
                    if let Some(&tag) = self.enum_tags.get(fname) {
                        if !self.fn_metas.contains_key(fname) {
                            let mut ptys = self
                                .enum_variants
                                .get(fname)
                                .map(|vl| vl.payload_tys.clone())
                                .unwrap_or_default();
                            if ptys.is_empty() {
                                if let Some(exp) = expected_ty {
                                    let resolved = resolve_alias_ty(exp, self.alias_bases);
                                    if let TypeExpr::Named { name: tn, args: targs, .. } = resolved {
                                        if fname == "Some" && tn == "Option" && !targs.is_empty() {
                                            ptys.push(targs[0].clone());
                                        } else if fname == "Ok" && tn == "Result" && !targs.is_empty() {
                                            ptys.push(targs[0].clone());
                                        } else if fname == "Err" && tn == "Result" && targs.len() >= 2 {
                                            ptys.push(targs[1].clone());
                                        }
                                    }
                                }
                            }
                            return self.lower_enum_ctor(tag, &ptys, args);
                        }
                    }

                    // Unboxed `Option[Scalar]` method fusion:
                    // `f(...).unwrap_or(def)`, `f(...).is_some()`, `f(...).is_none()` where:
                    //   1. `fname` is proven from its resolved `FnDecl` AST body in `opt_unboxed_methods`
                    //      (never matched by symbol name alone, so user-defined overrides are respected), and
                    //   2. `f` is in `opt_unboxed_fns` -> call `@taut_fn.<f>.opt_unboxed -> { i1, i64 }`
                    //      directly with ZERO heap allocation and ZERO RC traffic!
                    if let Some(opt_kind) = self.opt_unboxed_methods.get(fname).copied() {
                        let expected_arity = match opt_kind {
                            OptUnboxedMethodKind::IsSome | OptUnboxedMethodKind::IsNone => 1,
                            OptUnboxedMethodKind::UnwrapOr => 2,
                        };
                        if args.len() == expected_arity {
                            if let ExprKind::Call {
                                callee: inner_callee,
                                args: inner_args,
                            } = &args[0].value.kind
                            {
                                if let ExprKind::Ident(inner_fn) = &inner_callee.kind {
                                    if self.opt_unboxed_fns.contains(inner_fn) {
                                        let opt = self.emit_direct_call_common(
                                            inner_fn,
                                            inner_args,
                                            DirectCallMode::OptUnboxed,
                                        )?;
                                        if self.terminated {
                                            return Ok("0".into());
                                        }
                                        let is_some = self.fresh_tmp();
                                        self.code.push_str(&format!(
                                            "  {} = extractvalue {{ i1, i64 }} {}, 0\n",
                                            is_some, opt
                                        ));
                                        match opt_kind {
                                            OptUnboxedMethodKind::UnwrapOr => {
                                                let payload = self.fresh_tmp();
                                                self.code.push_str(&format!(
                                                    "  {} = extractvalue {{ i1, i64 }} {}, 1\n",
                                                    payload, opt
                                                ));
                                                let mut dtemps = Vec::new();
                                                let def_v = self
                                                    .lower_expr_borrowed(&args[1].value, &mut dtemps)?;
                                                if !self.terminated {
                                                    self.flush_temps(&dtemps);
                                                }
                                                if self.terminated {
                                                    return Ok("0".into());
                                                }
                                                let res = self.fresh_tmp();
                                                self.code.push_str(&format!(
                                                    "  {} = select i1 {}, i64 {}, i64 {}\n",
                                                    res, is_some, payload, def_v
                                                ));
                                                return Ok(res);
                                            }
                                            OptUnboxedMethodKind::IsSome => {
                                                let res = self.fresh_tmp();
                                                self.code.push_str(&format!(
                                                    "  {} = zext i1 {} to i64\n",
                                                    res, is_some
                                                ));
                                                return Ok(res);
                                            }
                                            OptUnboxedMethodKind::IsNone => {
                                                let not_some = self.fresh_tmp();
                                                let res = self.fresh_tmp();
                                                self.code.push_str(&format!(
                                                    "  {} = xor i1 {}, true\n  {} = zext i1 {} to i64\n",
                                                    not_some, is_some, res, not_some
                                                ));
                                                return Ok(res);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    let meta = self.fn_metas.get(fname).cloned();
                    let tscope = self.temp_rc_scopes.len();
                    self.temp_rc_scopes.push(Vec::new());
                    let mut avals = Vec::new();
                    let mut writebacks: Vec<(String, String)> = Vec::new();
                    let mut field_writebacks: Vec<(String, usize, String)> = Vec::new();
                    for (idx, a) in args.iter().enumerate() {
                        let is_inout = meta
                            .as_ref()
                            .and_then(|m| m.params_inout.get(idx).copied())
                            .unwrap_or(false);
                        let pty = meta.as_ref().and_then(|m| m.param_tys.get(idx));
                        if is_inout {
                            match &a.value.kind {
                                ExprKind::Ident(vn) => {
                                    let cur = self.load_ident_val(vn)?;
                                    self.slot_id += 1;
                                    let tmp_slot = format!("%io_{}_{}", self.slot_id, idx);
                                    self.entry_allocas
                                        .push_str(&format!("  {} = alloca i64\n", tmp_slot));
                                    let addr_i = self.fresh_tmp();
                                    self.code.push_str(&format!(
                                        "  store i64 {}, ptr {}\n  {} = ptrtoint ptr {} to i64\n",
                                        cur, tmp_slot, addr_i, tmp_slot
                                    ));
                                    avals.push(format!("i64 {}", addr_i));
                                    writebacks.push((vn.clone(), tmp_slot));
                                }
                                ExprKind::Field { target: obj, field }
                                    if matches!(&obj.kind, ExprKind::Ident(_)) =>
                                {
                                    let ExprKind::Ident(vn) = &obj.kind else {
                                        unreachable!()
                                    };
                                    let (fidx, _) = self.resolve_field_layout(obj, field)?;
                                    let cur_obj = self.load_ident_val(vn)?;
                                    let uniq_obj = self.fresh_tmp();
                                    self.code.push_str(&format!(
                                        "  {} = call i64 @__tn_rc_ensure_unique(i64 {})\n",
                                        uniq_obj, cur_obj
                                    ));
                                    let vslot = self.var_ptrs[vn].clone();
                                    if self.inout_vars.contains(vn) {
                                        let ai = self.fresh_tmp();
                                        let ap = self.fresh_tmp();
                                        self.code.push_str(&format!(
                                            "  {} = load i64, ptr {}\n  {} = inttoptr i64 {} to ptr\n  store i64 {}, ptr {}\n",
                                            ai, vslot, ap, ai, uniq_obj, ap
                                        ));
                                    } else {
                                        self.code.push_str(&format!(
                                            "  store i64 {}, ptr {}\n",
                                            uniq_obj, vslot
                                        ));
                                    }
                                    let cur_fv = self.fresh_tmp();
                                    self.code.push_str(&format!(
                                        "  {} = call i64 @__tn_slot_get(i64 {}, i64 {})\n",
                                        cur_fv, uniq_obj, fidx
                                    ));
                                    self.slot_id += 1;
                                    let tmp_slot = format!("%iof_{}_{}", self.slot_id, idx);
                                    self.entry_allocas
                                        .push_str(&format!("  {} = alloca i64\n", tmp_slot));
                                    let addr_i = self.fresh_tmp();
                                    self.code.push_str(&format!(
                                        "  store i64 {}, ptr {}\n  {} = ptrtoint ptr {} to i64\n",
                                        cur_fv, tmp_slot, addr_i, tmp_slot
                                    ));
                                    avals.push(format!("i64 {}", addr_i));
                                    field_writebacks.push((uniq_obj, fidx, tmp_slot));
                                }
                                _ => {
                                    self.temp_rc_scopes.pop();
                                    return Err("inout arg must be variable or record field".into());
                                }
                            }
                        } else if matches!(&a.value.kind, ExprKind::List(es) if es.is_empty())
                            && pty.is_some()
                        {
                            let lv = self.lower_expr_owned(&a.value, pty)?;
                            if self.terminated {
                                self.temp_rc_scopes.pop();
                                return Ok("0".into());
                            }
                            self.temp_rc_scopes[tscope].push(lv.clone());
                            avals.push(format!("i64 {}", lv));
                        } else {
                            let mut atemps = Vec::new();
                            let av = self.lower_expr_borrowed(&a.value, &mut atemps)?;
                            if self.terminated {
                                self.temp_rc_scopes.pop();
                                return Ok("0".into());
                            }
                            self.temp_rc_scopes[tscope].extend(atemps);
                            avals.push(format!("i64 {}", av));
                        }
                    }
                    let temps = self.temp_rc_scopes.pop().unwrap();
                    let res = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = call i64 @taut_fn_{}({})\n",
                        res,
                        sanitize(fname),
                        avals.join(", ")
                    ));
                    self.flush_temps(&temps);
                    for (vn, tmp_slot) in writebacks {
                        let updated = self.fresh_tmp();
                        let vslot = self.var_ptrs[&vn].clone();
                        self.code
                            .push_str(&format!("  {} = load i64, ptr {}\n", updated, tmp_slot));
                        if self.inout_vars.contains(&vn) {
                            let ai = self.fresh_tmp();
                            let ap = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = load i64, ptr {}\n  {} = inttoptr i64 {} to ptr\n  store i64 {}, ptr {}\n",
                                ai, vslot, ap, ai, updated, ap
                            ));
                        } else {
                            self.code
                                .push_str(&format!("  store i64 {}, ptr {}\n", updated, vslot));
                        }
                    }
                    for (uniq_obj, fidx, tmp_slot) in field_writebacks {
                        let updated = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = load i64, ptr {}\n  call void @__tn_slot_set_prim(i64 {}, i64 {}, i64 {})\n",
                            updated, tmp_slot, uniq_obj, fidx, updated
                        ));
                    }
                    Ok(res)
                }
                _ => Err("unsupported call target in LLVM codegen".into()),
            },
            _ => Ok("0".into()),
        }
    }

    fn lower_enum_ctor(
        &mut self,
        tag: i64,
        payload_tys: &[TypeExpr],
        args: &[CallArg],
    ) -> Result<String, String> {
        if args.is_empty() {
            return Ok(self.emit_unit_enum_const(tag));
        }
        let o = self.fresh_tmp();
        self.code.push_str(&format!(
            "  {} = call i64 @taut_rc_alloc(i64 {}, i64 {})\n",
            o,
            tag,
            args.len()
        ));
        let mut rc_mask = 0u64;
        for (i, a) in args.iter().enumerate() {
            let pty = payload_tys.get(i);
            let is_rc = pty.is_some_and(|t| self.type_is_rc(t)) || self.expr_produces_rc(&a.value);
            if is_rc {
                if i >= 64 {
                    return Err(format!(
                        "E0705: enum variant RC payload at slot {} exceeds 64-slot inline RC mask limit",
                        i
                    ));
                }
                rc_mask |= 1u64 << i;
            }
        }
        if rc_mask != 0 {
            self.code.push_str(&format!(
                "  call void @__tn_rc_set_rc_mask(i64 {}, i64 {})\n",
                o, rc_mask as i64
            ));
        }
        self.temp_rc_scopes.push(vec![o.clone()]);
        for (i, a) in args.iter().enumerate() {
            let pty = payload_tys.get(i);
            let is_rc = pty.is_some_and(|t| self.type_is_rc(t)) || self.expr_produces_rc(&a.value);
            let av = if is_rc {
                self.lower_expr_owned(&a.value, pty)?
            } else {
                let mut temps = Vec::new();
                let v = self.lower_expr_borrowed(&a.value, &mut temps)?;
                if !self.terminated {
                    self.flush_temps(&temps);
                }
                v
            };
            if self.terminated {
                self.temp_rc_scopes.pop();
                return Ok("0".into());
            }
            self.code.push_str(&format!(
                "  call void @__tn_slot_set_prim(i64 {}, i64 {}, i64 {})\n",
                o, i, av
            ));
        }
        self.temp_rc_scopes.pop();
        Ok(o)
    }
}

fn collect_always_unique_locals(body: &Block) -> BTreeSet<String> {
    let mut candidates: Vec<(usize, String)> = Vec::new();
    for (idx, stmt) in body.stmts.iter().enumerate() {
        if let Stmt::Let { name, value, .. } = stmt {
            let is_fresh_unique = match &value.kind {
                ExprKind::List(_) | ExprKind::RecordLit { .. } => true,
                ExprKind::Call { callee, .. } => matches!(&callee.kind, ExprKind::Ident(f) if f == "list_filled"),
                _ => false,
            };
            if is_fresh_unique {
                candidates.push((idx, name.clone()));
            }
        }
    }
    let mut result = BTreeSet::new();
    for (decl_idx, name) in candidates {
        let mut ok = true;
        for stmt in &body.stmts[(decl_idx + 1)..] {
            if !stmt_keeps_unique(stmt, &name) {
                ok = false;
                break;
            }
        }
        if ok {
            if let Some(tail) = &body.tail {
                if !expr_keeps_unique(tail, &name) {
                    ok = false;
                }
            }
        }
        if ok {
            result.insert(name);
        }
    }
    result
}

fn block_keeps_unique(blk: &Block, name: &str) -> bool {
    for stmt in &blk.stmts {
        if !stmt_keeps_unique(stmt, name) {
            return false;
        }
    }
    blk.tail.as_deref().is_none_or(|t| expr_keeps_unique(t, name))
}

fn stmt_keeps_unique(stmt: &Stmt, name: &str) -> bool {
    match stmt {
        Stmt::Let { name: ln, value, .. } => ln != name && expr_keeps_unique(value, name),
        Stmt::Assign { target, op, value, .. } => match &target.kind {
            ExprKind::Ident(vn) if vn == name => {
                if *op != AssignOp::Set {
                    return false;
                }
                match &value.kind {
                    ExprKind::Call { callee, args }
                        if matches!(&callee.kind, ExprKind::Ident(f) if f == "push")
                            && args.len() == 2
                            && matches!(&args[0].value.kind, ExprKind::Ident(s) if s == name) =>
                    {
                        expr_keeps_unique(&args[1].value, name)
                    }
                    ExprKind::Call { callee, args }
                        if matches!(&callee.kind, ExprKind::Ident(f) if f == "list_pop_shrink")
                            && args.len() == 1
                            && matches!(&args[0].value.kind, ExprKind::Ident(s) if s == name) =>
                    {
                        true
                    }
                    _ => false,
                }
            }
            ExprKind::Index { target: lt, index } => {
                let t_ok = matches!(&lt.kind, ExprKind::Ident(s) if s == name)
                    || expr_keeps_unique(lt, name);
                t_ok && expr_keeps_unique(index, name) && expr_keeps_unique(value, name)
            }
            ExprKind::Field { target: ot, .. } => {
                let t_ok = matches!(&ot.kind, ExprKind::Ident(s) if s == name)
                    || expr_keeps_unique(ot, name);
                t_ok && expr_keeps_unique(value, name)
            }
            _ => expr_keeps_unique(target, name) && expr_keeps_unique(value, name),
        },
        Stmt::Mutate { body, .. } => block_keeps_unique(body, name),
        Stmt::Return { value, .. } => value.as_ref().is_none_or(|e| expr_keeps_unique(e, name)),
        Stmt::Assert { cond, .. } => expr_keeps_unique(cond, name),
        Stmt::While { cond, body, .. } => {
            expr_keeps_unique(cond, name) && block_keeps_unique(body, name)
        }
        Stmt::Expr { expr, .. } => expr_keeps_unique(expr, name),
        Stmt::Break { .. } | Stmt::Continue { .. } => true,
        Stmt::Defer { body, .. } | Stmt::Ghost { body, .. } => block_keeps_unique(body, name),
        Stmt::LetTuple { .. } | Stmt::For { .. } => false,
    }
}

fn pattern_mentions_name(pat: &Pattern, name: &str) -> bool {
    match pat {
        Pattern::Ident(s, _) => s == name,
        Pattern::Variant { binding: Some(b), .. } => b == name,
        Pattern::VariantMulti { patterns, .. } | Pattern::Tuple(patterns, _) => {
            patterns.iter().any(|p| pattern_mentions_name(p, name))
        }
        _ => false,
    }
}

fn expr_keeps_unique(expr: &Expr, name: &str) -> bool {
    match &expr.kind {
        ExprKind::Ident(s) => s != name,
        ExprKind::Int(_) | ExprKind::Float(_) | ExprKind::Bool(_) | ExprKind::Str(_) => true,
        ExprKind::Index { target, index } => {
            let t_ok = matches!(&target.kind, ExprKind::Ident(s) if s == name)
                || expr_keeps_unique(target, name);
            t_ok && expr_keeps_unique(index, name)
        }
        ExprKind::Field { target, .. } | ExprKind::TupleIndex { target, .. } => {
            matches!(&target.kind, ExprKind::Ident(s) if s == name)
                || expr_keeps_unique(target, name)
        }
        ExprKind::Call { callee, args } => {
            if matches!(&callee.kind, ExprKind::Ident(f) if f == "len")
                && args.len() == 1
                && matches!(&args[0].value.kind, ExprKind::Ident(s) if s == name)
            {
                return true;
            }
            expr_keeps_unique(callee, name)
                && args.iter().all(|a| expr_keeps_unique(&a.value, name))
        }
        ExprKind::Unary { expr: inner, .. } => expr_keeps_unique(inner, name),
        ExprKind::Binary { left, right, .. } => {
            expr_keeps_unique(left, name) && expr_keeps_unique(right, name)
        }
        ExprKind::RecordLit { fields, .. } => {
            fields.iter().all(|(_, e)| expr_keeps_unique(e, name))
        }
        ExprKind::List(es) | ExprKind::Tuple(es) => es.iter().all(|e| expr_keeps_unique(e, name)),
        ExprKind::If {
            cond,
            then_block,
            else_branch,
        } => {
            expr_keeps_unique(cond, name)
                && block_keeps_unique(then_block, name)
                && else_branch
                    .as_deref()
                    .is_none_or(|e| expr_keeps_unique(e, name))
        }
        ExprKind::Match { scrutinee, arms } => {
            if !expr_keeps_unique(scrutinee, name) {
                return false;
            }
            arms.iter().all(|a| {
                let shadows = a.patterns.iter().any(|p| pattern_mentions_name(p, name));
                !shadows
                    && a.guard.as_ref().is_none_or(|g| expr_keeps_unique(g, name))
                    && expr_keeps_unique(&a.body, name)
            })
        }
        ExprKind::Block(blk) | ExprKind::Unsafe(blk) => block_keeps_unique(blk, name),
        ExprKind::Cast { expr: e, .. }
        | ExprKind::TryCast { expr: e, .. }
        | ExprKind::ArrayRepeat { value: e, .. }
        | ExprKind::Await(e) => expr_keeps_unique(e, name),
        _ => false,
    }
}

fn expr_is_pure_loop_cond(e: &Expr) -> bool {
    match &e.kind {
        ExprKind::Int(_) | ExprKind::Float(_) | ExprKind::Bool(_) | ExprKind::Str(_) | ExprKind::Ident(_) => true,
        ExprKind::Unary { expr: inner, .. }
        | ExprKind::Field { target: inner, .. }
        | ExprKind::TupleIndex { target: inner, .. }
        | ExprKind::Cast { expr: inner, .. } => expr_is_pure_loop_cond(inner),
        ExprKind::Binary { left, right, .. }
        | ExprKind::Index { target: left, index: right } => {
            expr_is_pure_loop_cond(left) && expr_is_pure_loop_cond(right)
        }
        ExprKind::Call { callee, args } => {
            matches!(&callee.kind, ExprKind::Ident(f) if f == "len")
                && args.len() == 1
                && expr_is_pure_loop_cond(&args[0].value)
        }
        _ => false,
    }
}

fn collect_loop_index_mutated_targets(
    blk: &Block,
    vars: &mut BTreeSet<String>,
    fields: &mut BTreeSet<(String, String)>,
) {
    fn visit_expr(e: &Expr, vars: &mut BTreeSet<String>, fields: &mut BTreeSet<(String, String)>) {
        match &e.kind {
            ExprKind::If { then_block, else_branch, .. } => {
                collect_loop_index_mutated_targets(then_block, vars, fields);
                if let Some(eb) = else_branch {
                    visit_expr(eb, vars, fields);
                }
            }
            ExprKind::Match { arms, .. } => {
                for a in arms {
                    visit_expr(&a.body, vars, fields);
                }
            }
            ExprKind::Block(b) | ExprKind::Unsafe(b) => {
                collect_loop_index_mutated_targets(b, vars, fields);
            }
            _ => {}
        }
    }
    for s in &blk.stmts {
        match s {
            Stmt::Assign { target, .. } => {
                if let ExprKind::Index { target: lt, .. } = &target.kind {
                    match &lt.kind {
                        ExprKind::Ident(v) => {
                            vars.insert(v.clone());
                        }
                        ExprKind::Field { target: obj, field } => {
                            if let ExprKind::Ident(o) = &obj.kind {
                                fields.insert((o.clone(), field.clone()));
                            }
                        }
                        _ => {}
                    }
                }
            }
            Stmt::While { body, .. } | Stmt::For { body, .. } | Stmt::Mutate { body, .. } => {
                collect_loop_index_mutated_targets(body, vars, fields);
            }
            Stmt::Expr { expr, .. } => visit_expr(expr, vars, fields),
            _ => {}
        }
    }
    if let Some(t) = &blk.tail {
        visit_expr(t, vars, fields);
    }
}

fn is_owner_field_expr(e: &Expr, owner: &str, field: &str) -> bool {
    matches!(
        &e.kind,
        ExprKind::Field { target, field: f }
            if f == field && matches!(&target.kind, ExprKind::Ident(o) if o == owner)
    )
}

fn field_keeps_unique_in_block(blk: &Block, owner: &str, field: &str) -> bool {
    blk.stmts.iter().all(|s| field_keeps_unique_in_stmt(s, owner, field))
        && blk.tail.as_deref().is_none_or(|t| field_keeps_unique_in_expr(t, owner, field))
}

fn field_keeps_unique_in_stmt(stmt: &Stmt, owner: &str, field: &str) -> bool {
    match stmt {
        Stmt::Let { name, value, .. } => name != owner && field_keeps_unique_in_expr(value, owner, field),
        Stmt::Assign { target, value, .. } => {
            if is_owner_field_expr(target, owner, field) {
                return false;
            }
            let target_ok = match &target.kind {
                ExprKind::Index { target: lt, index } => {
                    (is_owner_field_expr(lt, owner, field) || field_keeps_unique_in_expr(lt, owner, field))
                        && field_keeps_unique_in_expr(index, owner, field)
                }
                _ => field_keeps_unique_in_expr(target, owner, field),
            };
            target_ok && field_keeps_unique_in_expr(value, owner, field)
        }
        Stmt::Mutate { body, .. } | Stmt::Defer { body, .. } | Stmt::Ghost { body, .. } => {
            field_keeps_unique_in_block(body, owner, field)
        }
        Stmt::While { cond, body, .. } => {
            field_keeps_unique_in_expr(cond, owner, field)
                && field_keeps_unique_in_block(body, owner, field)
        }
        Stmt::Return { value, .. } => value.as_ref().is_none_or(|e| field_keeps_unique_in_expr(e, owner, field)),
        Stmt::Assert { cond, .. } => field_keeps_unique_in_expr(cond, owner, field),
        Stmt::Expr { expr, .. } => field_keeps_unique_in_expr(expr, owner, field),
        Stmt::Break { .. } | Stmt::Continue { .. } => true,
        Stmt::LetTuple { .. } | Stmt::For { .. } => false,
    }
}

fn field_keeps_unique_in_expr(expr: &Expr, owner: &str, field: &str) -> bool {
    if is_owner_field_expr(expr, owner, field) {
        return false;
    }
    match &expr.kind {
        ExprKind::Int(_) | ExprKind::Float(_) | ExprKind::Bool(_) | ExprKind::Str(_) | ExprKind::Ident(_) => true,
        ExprKind::Index { target, index } => {
            (is_owner_field_expr(target, owner, field) || field_keeps_unique_in_expr(target, owner, field))
                && field_keeps_unique_in_expr(index, owner, field)
        }
        ExprKind::Field { target, .. } | ExprKind::TupleIndex { target, .. } => {
            field_keeps_unique_in_expr(target, owner, field)
        }
        ExprKind::Call { callee, args } => {
            if matches!(&callee.kind, ExprKind::Ident(f) if f == "len")
                && args.len() == 1
                && is_owner_field_expr(&args[0].value, owner, field)
            {
                return true;
            }
            field_keeps_unique_in_expr(callee, owner, field)
                && args.iter().all(|a| field_keeps_unique_in_expr(&a.value, owner, field))
        }
        ExprKind::Unary { expr: e, .. }
        | ExprKind::Cast { expr: e, .. }
        | ExprKind::TryCast { expr: e, .. }
        | ExprKind::ArrayRepeat { value: e, .. }
        | ExprKind::Await(e) => field_keeps_unique_in_expr(e, owner, field),
        ExprKind::Binary { left, right, .. } => {
            field_keeps_unique_in_expr(left, owner, field)
                && field_keeps_unique_in_expr(right, owner, field)
        }
        ExprKind::RecordLit { fields, .. } => {
            fields.iter().all(|(_, e)| field_keeps_unique_in_expr(e, owner, field))
        }
        ExprKind::List(es) | ExprKind::Tuple(es) => {
            es.iter().all(|e| field_keeps_unique_in_expr(e, owner, field))
        }
        ExprKind::If { cond, then_block, else_branch } => {
            field_keeps_unique_in_expr(cond, owner, field)
                && field_keeps_unique_in_block(then_block, owner, field)
                && else_branch.as_deref().is_none_or(|e| field_keeps_unique_in_expr(e, owner, field))
        }
        ExprKind::Match { scrutinee, arms } => {
            field_keeps_unique_in_expr(scrutinee, owner, field)
                && arms.iter().all(|a| {
                    !a.patterns.iter().any(|p| pattern_mentions_name(p, owner))
                        && a.guard.as_ref().is_none_or(|g| field_keeps_unique_in_expr(g, owner, field))
                        && field_keeps_unique_in_expr(&a.body, owner, field)
                })
        }
        ExprKind::Block(b) | ExprKind::Unsafe(b) => field_keeps_unique_in_block(b, owner, field),
        _ => false,
    }
}

/// Bundles companion `@ffi.c_src` files and all recursively referenced local `#include "..."` headers
/// into `bundle_dir`, preserving their relative directory layout from their common ancestor root.
/// Returns forward-slash relative paths (within `bundle_dir`) for the top-level C sources.
fn bundle_companion_c_sources(
    c_sources: &[PathBuf],
    bundle_dir: &Path,
) -> Result<Vec<String>, String> {
    if c_sources.is_empty() {
        return Ok(Vec::new());
    }
    let mut visited: Vec<PathBuf> = Vec::new();
    let mut queue: Vec<PathBuf> = Vec::new();
    for src in c_sources {
        let canon = fs::canonicalize(src).unwrap_or_else(|_| src.clone());
        if !visited.contains(&canon) {
            visited.push(canon.clone());
            queue.push(canon);
        }
    }
    while let Some(file) = queue.pop() {
        let Ok(txt) = fs::read_to_string(&file) else {
            continue;
        };
        let parent = file.parent().unwrap_or_else(|| Path::new("."));
        for line in txt.lines() {
            let trimmed = line.trim_start();
            if let Some(rest) = trimmed.strip_prefix("#include") {
                let rest = rest.trim_start();
                if let Some(after_q) = rest.strip_prefix('"') {
                    if let Some(end_q) = after_q.find('"') {
                        let inc_rel = &after_q[..end_q];
                        let cand = parent.join(inc_rel);
                        if cand.exists() {
                            let canon = fs::canonicalize(&cand).unwrap_or(cand);
                            if !visited.contains(&canon) {
                                visited.push(canon.clone());
                                queue.push(canon);
                            }
                        }
                    }
                }
            }
        }
    }
    // Compute deepest common ancestor directory of all visited source & local header files
    let mut common_comps: Vec<std::path::Component<'_>> = visited[0]
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .components()
        .collect();
    for f in &visited[1..] {
        let comps: Vec<std::path::Component<'_>> = f
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .components()
            .collect();
        let mut keep = 0usize;
        while keep < common_comps.len() && keep < comps.len() && common_comps[keep] == comps[keep] {
            keep += 1;
        }
        common_comps.truncate(keep);
    }
    let common_root: PathBuf = common_comps.iter().collect();
    fs::create_dir_all(bundle_dir).map_err(|e| e.to_string())?;
    for f in &visited {
        let rel = f
            .strip_prefix(&common_root)
            .ok()
            .filter(|p| !p.as_os_str().is_empty())
            .map(|p| p.to_path_buf())
            .unwrap_or_else(|| PathBuf::from(f.file_name().unwrap_or_default()));
        let dst = bundle_dir.join(&rel);
        if let Some(p) = dst.parent() {
            fs::create_dir_all(p).map_err(|e| e.to_string())?;
        }
        fs::copy(f, &dst).map_err(|e| {
            format!(
                "failed to bundle companion source {} -> {}: {}",
                f.display(),
                dst.display(),
                e
            )
        })?;
    }
    let mut rel_csrcs = Vec::with_capacity(c_sources.len());
    for src in c_sources {
        let canon = fs::canonicalize(src).unwrap_or_else(|_| src.clone());
        let rel = canon
            .strip_prefix(&common_root)
            .ok()
            .filter(|p| !p.as_os_str().is_empty())
            .map(|p| p.to_path_buf())
            .unwrap_or_else(|| PathBuf::from(canon.file_name().unwrap_or_default()));
        rel_csrcs.push(rel.to_string_lossy().replace('\\', "/"));
    }
    Ok(rel_csrcs)
}

fn pod_record_layout_of_ty(
    ty: &TypeExpr,
    alias_bases: &BTreeMap<String, TypeExpr>,
    records: &BTreeMap<String, LlvmRecordLayout>,
) -> Option<LlvmRecordLayout> {
    match resolve_alias_ty(ty, alias_bases) {
        TypeExpr::Named { name, args, .. } if args.is_empty() => {
            let lay = records.get(&name)?;
            if lay.c_layout.is_none()
                && !lay.has_drop
                && lay.rc_mask == 0
                && !lay.fields.is_empty()
                && lay.fields.len() <= 8
            {
                Some(lay.clone())
            } else {
                None
            }
        }
        _ => None,
    }
}

fn option_scalar_elem_ty(
    ty: &TypeExpr,
    alias_bases: &BTreeMap<String, TypeExpr>,
    record_names: &BTreeSet<String>,
    enum_names: &BTreeSet<String>,
) -> Option<TypeExpr> {
    match resolve_alias_ty(ty, alias_bases) {
        TypeExpr::Named { name, args, .. } if name == "Option" && args.len() == 1 => {
            let elem = &args[0];
            let resolved_elem = resolve_alias_ty(elem, alias_bases);
            if resolved_elem.display_name() != "Any"
                && !is_rc_type_expr(&resolved_elem, alias_bases, record_names, enum_names)
            {
                Some(elem.clone())
            } else {
                None
            }
        }
        _ => None,
    }
}

fn pattern_binds_name(pat: &Pattern, name: &str) -> bool {
    match pat {
        Pattern::Ident(s, _) => s == name,
        Pattern::Variant { binding: Some(b), .. } => b == name,
        Pattern::VariantMulti { patterns, .. } | Pattern::Tuple(patterns, _) => {
            patterns.iter().any(|p| pattern_binds_name(p, name))
        }
        _ => false,
    }
}

fn param_only_used_for_field_reads(param: &str, blk: &Block) -> bool {
    let empty_ne = BTreeSet::new();
    let empty_vt = BTreeMap::new();
    let empty_rec = BTreeMap::new();
    let empty_al = BTreeMap::new();
    local_pod_is_stack_safe(
        param,
        &blk.stmts,
        blk.tail.as_deref(),
        &empty_ne,
        &empty_vt,
        &empty_rec,
        &empty_al,
    )
}

fn local_pod_is_stack_safe(
    var: &str,
    stmts: &[Stmt],
    tail: Option<&Expr>,
    non_escaping_pod_params: &BTreeSet<(String, usize)>,
    var_types: &BTreeMap<String, TypeExpr>,
    records: &BTreeMap<String, LlvmRecordLayout>,
    alias_bases: &BTreeMap<String, TypeExpr>,
) -> bool {
    for st in stmts {
        match st {
            Stmt::Let { name, value, .. } => {
                if !expr_pod_var_safe(var, value, non_escaping_pod_params, var_types, records, alias_bases) {
                    return false;
                }
                if name == var {
                    // Shadowed for the rest of this block!
                    return true;
                }
            }
            Stmt::LetTuple { names, value, .. } => {
                if !expr_pod_var_safe(var, value, non_escaping_pod_params, var_types, records, alias_bases) {
                    return false;
                }
                if names.iter().any(|n| n == var) {
                    return true;
                }
            }
            Stmt::Assign { target, op, value, .. } => {
                // Reject mutating `var` or `var.field` directly!
                match &target.kind {
                    ExprKind::Ident(n) if n == var => return false,
                    ExprKind::Field { target: obj, .. }
                        if matches!(&obj.kind, ExprKind::Ident(n) if n == var) =>
                    {
                        return false;
                    }
                    ExprKind::Index { target: arr, index } => {
                        if !expr_pod_var_safe(var, arr, non_escaping_pod_params, var_types, records, alias_bases)
                            || !expr_pod_var_safe(var, index, non_escaping_pod_params, var_types, records, alias_bases)
                        {
                            return false;
                        }
                        // Assigning `book[idx] = var` into a flat POD list copies scalar fields by value!
                        let flat_pod_dst = *op == AssignOp::Set
                            && matches!(&value.kind, ExprKind::Ident(vn) if vn == var)
                            && matches!(&arr.kind, ExprKind::Ident(an) if var_types.get(an).and_then(|t| match resolve_alias_ty(t, alias_bases) {
                                TypeExpr::Named { name, args, .. } if name == "List" && args.len() == 1 => {
                                    pod_record_layout_of_ty(&args[0], alias_bases, records)
                                }
                                _ => None,
                            }).is_some());
                        if !flat_pod_dst
                            && !expr_pod_var_safe(var, value, non_escaping_pod_params, var_types, records, alias_bases)
                        {
                            return false;
                        }
                        continue;
                    }
                    _ => {
                        if !expr_pod_var_safe(var, target, non_escaping_pod_params, var_types, records, alias_bases) {
                            return false;
                        }
                    }
                }
                if !expr_pod_var_safe(var, value, non_escaping_pod_params, var_types, records, alias_bases) {
                    return false;
                }
            }
            Stmt::Return { value, .. } => {
                if let Some(v) = value {
                    if !expr_pod_var_safe(var, v, non_escaping_pod_params, var_types, records, alias_bases) {
                        return false;
                    }
                }
            }
            Stmt::Expr { expr, .. } | Stmt::Assert { cond: expr, .. } => {
                if !expr_pod_var_safe(var, expr, non_escaping_pod_params, var_types, records, alias_bases) {
                    return false;
                }
            }
            Stmt::While { cond, body, .. } => {
                if !expr_pod_var_safe(var, cond, non_escaping_pod_params, var_types, records, alias_bases)
                    || !local_pod_is_stack_safe(
                        var,
                        &body.stmts,
                        body.tail.as_deref(),
                        non_escaping_pod_params,
                        var_types,
                        records,
                        alias_bases,
                    )
                {
                    return false;
                }
            }
            Stmt::For { binding, iter, body, .. } => {
                if !expr_pod_var_safe(var, iter, non_escaping_pod_params, var_types, records, alias_bases) {
                    return false;
                }
                let shadowed = match binding {
                    ForBinding::Ident(v) => v == var,
                    ForBinding::Tuple(vs) => vs.iter().any(|v| v == var),
                };
                if !shadowed
                    && !local_pod_is_stack_safe(
                        var,
                        &body.stmts,
                        body.tail.as_deref(),
                        non_escaping_pod_params,
                        var_types,
                        records,
                        alias_bases,
                    )
                {
                    return false;
                }
            }
            Stmt::Mutate { target, body, .. } => {
                if target == var
                    || !local_pod_is_stack_safe(
                        var,
                        &body.stmts,
                        body.tail.as_deref(),
                        non_escaping_pod_params,
                        var_types,
                        records,
                        alias_bases,
                    )
                {
                    return false;
                }
            }
            Stmt::Defer { .. } => return false,
            Stmt::Break { .. } | Stmt::Continue { .. } | Stmt::Ghost { .. } => {}
        }
    }
    if let Some(t) = tail {
        return expr_pod_var_safe(var, t, non_escaping_pod_params, var_types, records, alias_bases);
    }
    true
}

fn expr_pod_var_safe(
    var: &str,
    expr: &Expr,
    non_escaping_pod_params: &BTreeSet<(String, usize)>,
    var_types: &BTreeMap<String, TypeExpr>,
    records: &BTreeMap<String, LlvmRecordLayout>,
    alias_bases: &BTreeMap<String, TypeExpr>,
) -> bool {
    match &expr.kind {
        ExprKind::Ident(s) => s != var,
        ExprKind::Field { target, .. } => {
            if matches!(&target.kind, ExprKind::Ident(s) if s == var) {
                return true;
            }
            expr_pod_var_safe(var, target, non_escaping_pod_params, var_types, records, alias_bases)
        }
        ExprKind::Int(_) | ExprKind::Float(_) | ExprKind::Bool(_) | ExprKind::Str(_)
        | ExprKind::UnitValue { .. } => true,
        ExprKind::Unary { expr: e, .. }
        | ExprKind::TupleIndex { target: e, .. }
        | ExprKind::Cast { expr: e, .. }
        | ExprKind::TryCast { expr: e, .. }
        | ExprKind::Try(e)
        | ExprKind::Await(e)
        | ExprKind::GenericInst { expr: e, .. }
        | ExprKind::Old(e)
        | ExprKind::ArrayRepeat { value: e, .. } => {
            expr_pod_var_safe(var, e, non_escaping_pod_params, var_types, records, alias_bases)
        }
        ExprKind::Binary { left, right, .. }
        | ExprKind::Index { target: left, index: right }
        | ExprKind::Range { start: left, end: right } => {
            expr_pod_var_safe(var, left, non_escaping_pod_params, var_types, records, alias_bases)
                && expr_pod_var_safe(var, right, non_escaping_pod_params, var_types, records, alias_bases)
        }
        ExprKind::Call { callee, args } => {
            if !expr_pod_var_safe(var, callee, non_escaping_pod_params, var_types, records, alias_bases) {
                return false;
            }
            let direct_fname = match &callee.kind {
                ExprKind::Ident(f) => Some(f.as_str()),
                _ => None,
            };
            for (idx, a) in args.iter().enumerate() {
                if matches!(&a.value.kind, ExprKind::Ident(s) if s == var) {
                    let ok = direct_fname
                        .is_some_and(|f| non_escaping_pod_params.contains(&(f.to_string(), idx)));
                    if !ok {
                        return false;
                    }
                } else if !expr_pod_var_safe(var, &a.value, non_escaping_pod_params, var_types, records, alias_bases) {
                    return false;
                }
            }
            true
        }
        ExprKind::RecordLit { fields, .. } => fields
            .iter()
            .all(|(_, v)| expr_pod_var_safe(var, v, non_escaping_pod_params, var_types, records, alias_bases)),
        ExprKind::List(es) | ExprKind::Tuple(es) | ExprKind::MacroCall { args: es, .. } => es
            .iter()
            .all(|e| expr_pod_var_safe(var, e, non_escaping_pod_params, var_types, records, alias_bases)),
        ExprKind::If { cond, then_block, else_branch }
        | ExprKind::ComptimeIf { cond, then_block, else_branch } => {
            expr_pod_var_safe(var, cond, non_escaping_pod_params, var_types, records, alias_bases)
                && local_pod_is_stack_safe(
                    var,
                    &then_block.stmts,
                    then_block.tail.as_deref(),
                    non_escaping_pod_params,
                    var_types,
                    records,
                    alias_bases,
                )
                && else_branch.as_deref().is_none_or(|eb| {
                    expr_pod_var_safe(var, eb, non_escaping_pod_params, var_types, records, alias_bases)
                })
        }
        ExprKind::Block(b) | ExprKind::Unsafe(b) | ExprKind::Comptime(b) => local_pod_is_stack_safe(
            var,
            &b.stmts,
            b.tail.as_deref(),
            non_escaping_pod_params,
            var_types,
            records,
            alias_bases,
        ),
        ExprKind::Match { scrutinee, arms } => {
            if !expr_pod_var_safe(var, scrutinee, non_escaping_pod_params, var_types, records, alias_bases) {
                return false;
            }
            for arm in arms {
                if arm.patterns.iter().any(|p| pattern_binds_name(p, var)) {
                    continue;
                }
                if let Some(g) = &arm.guard {
                    if !expr_pod_var_safe(var, g, non_escaping_pod_params, var_types, records, alias_bases) {
                        return false;
                    }
                }
                if !expr_pod_var_safe(var, &arm.body, non_escaping_pod_params, var_types, records, alias_bases) {
                    return false;
                }
            }
            true
        }
        ExprKind::Lambda { params, body, .. } => {
            if params.iter().any(|p| p.name == var) {
                true
            } else {
                // Conservatively reject any mention of `var` inside a closure (may escape!)
                !expr_mentions_ident(var, body)
            }
        }
        _ => false,
    }
}

fn expr_mentions_ident(name: &str, expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::Ident(s) => s == name,
        ExprKind::Binary { left, right, .. }
        | ExprKind::Index { target: left, index: right }
        | ExprKind::Range { start: left, end: right } => {
            expr_mentions_ident(name, left) || expr_mentions_ident(name, right)
        }
        ExprKind::Unary { expr: e, .. }
        | ExprKind::Field { target: e, .. }
        | ExprKind::TupleIndex { target: e, .. }
        | ExprKind::Cast { expr: e, .. }
        | ExprKind::TryCast { expr: e, .. }
        | ExprKind::Try(e)
        | ExprKind::Await(e)
        | ExprKind::GenericInst { expr: e, .. }
        | ExprKind::Old(e)
        | ExprKind::ArrayRepeat { value: e, .. } => expr_mentions_ident(name, e),
        ExprKind::Call { callee, args } => {
            expr_mentions_ident(name, callee)
                || args.iter().any(|a| expr_mentions_ident(name, &a.value))
        }
        ExprKind::RecordLit { fields, .. } => {
            fields.iter().any(|(_, v)| expr_mentions_ident(name, v))
        }
        ExprKind::List(es) | ExprKind::Tuple(es) | ExprKind::MacroCall { args: es, .. } => {
            es.iter().any(|e| expr_mentions_ident(name, e))
        }
        ExprKind::If { cond, then_block, else_branch } => {
            expr_mentions_ident(name, cond)
                || block_mentions_ident(name, then_block)
                || else_branch
                    .as_deref()
                    .is_some_and(|e| expr_mentions_ident(name, e))
        }
        ExprKind::Block(b) | ExprKind::Unsafe(b) | ExprKind::Comptime(b) => {
            block_mentions_ident(name, b)
        }
        ExprKind::Match { scrutinee, arms } => {
            expr_mentions_ident(name, scrutinee)
                || arms.iter().any(|a| {
                    a.guard.as_ref().is_some_and(|g| expr_mentions_ident(name, g))
                        || expr_mentions_ident(name, &a.body)
                })
        }
        ExprKind::Lambda { body, .. } => expr_mentions_ident(name, body),
        _ => false,
    }
}

fn block_mentions_ident(name: &str, blk: &Block) -> bool {
    blk.stmts.iter().any(|s| match s {
        Stmt::Let { value, .. } | Stmt::LetTuple { value, .. } => expr_mentions_ident(name, value),
        Stmt::Assign { target, value, .. } => {
            expr_mentions_ident(name, target) || expr_mentions_ident(name, value)
        }
        Stmt::Return { value: Some(v), .. } | Stmt::Expr { expr: v, .. } | Stmt::Assert { cond: v, .. } => {
            expr_mentions_ident(name, v)
        }
        Stmt::While { cond, body, .. } => {
            expr_mentions_ident(name, cond) || block_mentions_ident(name, body)
        }
        Stmt::For { iter, body, .. } => {
            expr_mentions_ident(name, iter) || block_mentions_ident(name, body)
        }
        Stmt::Mutate { target, body, .. } => target == name || block_mentions_ident(name, body),
        Stmt::Defer { body, .. } => block_mentions_ident(name, body),
        _ => false,
    }) || blk.tail.as_deref().is_some_and(|t| expr_mentions_ident(name, t))
}

fn llvm_sret_symbol(fname: &str) -> String {
    // Dot-delimited LLVM IR symbol cannot collide with any Taut source function
    // (`taut_fn_<sanitized>`) or C `extern fn` identifier.
    format!("taut_fn.{}.sret", sanitize(fname))
}

fn llvm_opt_unboxed_symbol(fname: &str) -> String {
    format!("taut_fn.{}.opt_unboxed", sanitize(fname))
}

fn llvm_fn_is_preemptible(f: &FnDecl) -> bool {
    f.attrs.iter().any(|a| a.name == "preemptible") || f.name.starts_with("__closure_")
}

fn llvm_specialized_fn_attrs(f: &FnDecl) -> String {
    let mut fn_attrs = String::new();
    let mut has_explicit_inline = false;
    let mut is_cold = false;
    for attr in &f.attrs {
        if attr.name == "inline" {
            has_explicit_inline = true;
            match attr.args.first().map(|a| &a.value.kind) {
                Some(ExprKind::Ident(s) | ExprKind::Str(s)) if s == "always" => {
                    fn_attrs.push_str(" alwaysinline");
                }
                Some(ExprKind::Ident(s) | ExprKind::Str(s)) if s == "never" => {
                    fn_attrs.push_str(" noinline");
                }
                None => fn_attrs.push_str(" alwaysinline"),
                _ => {}
            }
        } else if attr.name == "cold" {
            is_cold = true;
            fn_attrs.push_str(" cold");
        }
    }
    if !has_explicit_inline && !is_cold && fn_is_small_non_recursive_leaf(f) {
        fn_attrs.push_str(" alwaysinline");
    }
    fn_attrs
}

fn fn_is_small_non_recursive_leaf(f: &FnDecl) -> bool {
    fn count_block(b: &Block, fname: &str, count: &mut usize) -> bool {
        for s in &b.stmts {
            *count += 1;
            if *count > 32 {
                return false;
            }
            match s {
                Stmt::While { .. } | Stmt::For { .. } | Stmt::Defer { .. } => return false,
                Stmt::Let { value, .. }
                | Stmt::LetTuple { value, .. }
                | Stmt::Return { value: Some(value), .. }
                | Stmt::Expr { expr: value, .. }
                | Stmt::Assert { cond: value, .. } => {
                    if !count_expr(value, fname, count) {
                        return false;
                    }
                }
                Stmt::Assign { target, value, .. } => {
                    if !count_expr(target, fname, count) || !count_expr(value, fname, count) {
                        return false;
                    }
                }
                Stmt::Mutate { body, .. } => {
                    if !count_block(body, fname, count) {
                        return false;
                    }
                }
                _ => {}
            }
        }
        if let Some(t) = &b.tail {
            return count_expr(t, fname, count);
        }
        true
    }
    fn count_expr(e: &Expr, fname: &str, count: &mut usize) -> bool {
        *count += 1;
        if *count > 32 {
            return false;
        }
        match &e.kind {
            ExprKind::Call { callee, args } => {
                if matches!(&callee.kind, ExprKind::Ident(c) if c == fname) {
                    return false;
                }
                count_expr(callee, fname, count)
                    && args.iter().all(|a| count_expr(&a.value, fname, count))
            }
            ExprKind::Binary { left, right, .. }
            | ExprKind::Index { target: left, index: right } => {
                count_expr(left, fname, count) && count_expr(right, fname, count)
            }
            ExprKind::Unary { expr: inner, .. }
            | ExprKind::Field { target: inner, .. }
            | ExprKind::TupleIndex { target: inner, .. } => count_expr(inner, fname, count),
            ExprKind::RecordLit { fields, .. } => {
                fields.iter().all(|(_, v)| count_expr(v, fname, count))
            }
            ExprKind::If { cond, then_block, else_branch } => {
                count_expr(cond, fname, count)
                    && count_block(then_block, fname, count)
                    && else_branch
                        .as_deref()
                        .is_none_or(|eb| count_expr(eb, fname, count))
            }
            ExprKind::Block(b) => count_block(b, fname, count),
            _ => true,
        }
    }
    let mut c = 0usize;
    count_block(&f.body, &f.name, &mut c)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OptUnboxedMethodKind {
    IsSome,
    IsNone,
    UnwrapOr,
}

fn unwrap_trivial_expr(mut expr: &Expr) -> &Expr {
    loop {
        match &expr.kind {
            ExprKind::Block(b) if b.stmts.is_empty() => {
                if let Some(tail) = &b.tail {
                    expr = tail;
                } else {
                    return expr;
                }
            }
            _ => return expr,
        }
    }
}

/// Inspects a resolved `FnDecl`'s signature and AST body to prove whether calling `f`
/// is semantically identical to an unboxed `Option[Scalar]` `is_some`, `is_none`, or
/// `unwrap_or` operation. Never relies on method symbol names.
fn classify_opt_unboxed_method(
    f: &FnDecl,
    alias_bases: &BTreeMap<String, TypeExpr>,
    record_names: &BTreeSet<String>,
    enum_names: &BTreeSet<String>,
) -> Option<OptUnboxedMethodKind> {
    if f.is_async
        || !f.type_params.is_empty()
        || !f.requires.is_empty()
        || !f.ensures.is_empty()
        || f.attrs
            .iter()
            .any(|a| a.name == "preemptible" || a.name == "mem.arena")
        || f.params.is_empty()
        || f.params.iter().any(|p| p.is_inout)
        || !f.body.stmts.is_empty()
    {
        return None;
    }
    let elem_ty = option_scalar_elem_ty(&f.params[0].ty, alias_bases, record_names, enum_names)?;
    let tail = unwrap_trivial_expr(f.body.tail.as_ref()?);
    let ExprKind::Match { scrutinee, arms } = &tail.kind else {
        return None;
    };
    if !matches!(&unwrap_trivial_expr(scrutinee).kind, ExprKind::Ident(s) if s == &f.params[0].name)
    {
        return None;
    }
    if arms.len() != 2 || !arms.iter().all(|a| a.guard.is_none() && a.patterns.len() == 1) {
        return None;
    }
    enum OptPat<'a> {
        Some(Option<&'a str>),
        None,
        Wildcard,
    }
    fn classify_pat(p: &Pattern) -> Option<OptPat<'_>> {
        match p {
            Pattern::Variant { name, binding, .. }
                if name == "Some" || name == "Option.Some" =>
            {
                Some(OptPat::Some(binding.as_deref()))
            }
            Pattern::Variant {
                name,
                binding: None,
                ..
            } if name == "None" || name == "Option.None" => Some(OptPat::None),
            Pattern::Wildcard(_) => Some(OptPat::Wildcard),
            _ => None,
        }
    }
    let p0 = classify_pat(&arms[0].patterns[0])?;
    let p1 = classify_pat(&arms[1].patterns[0])?;
    let (some_binding, some_body, none_body) = match (p0, p1) {
        (OptPat::Some(b), OptPat::None | OptPat::Wildcard) => (
            b,
            unwrap_trivial_expr(&arms[0].body),
            unwrap_trivial_expr(&arms[1].body),
        ),
        (OptPat::None, OptPat::Some(b)) => (
            b,
            unwrap_trivial_expr(&arms[1].body),
            unwrap_trivial_expr(&arms[0].body),
        ),
        (OptPat::None, OptPat::Wildcard) => (
            None,
            unwrap_trivial_expr(&arms[1].body),
            unwrap_trivial_expr(&arms[0].body),
        ),
        _ => return None,
    };

    let ret_ty = f.ret_ty.as_ref()?;
    let resolved_ret = resolve_alias_ty(ret_ty, alias_bases);
    match f.params.len() {
        1 => {
            if !matches!(&resolved_ret, TypeExpr::Named { name, args, .. } if name == "Bool" && args.is_empty())
            {
                return None;
            }
            match (&some_body.kind, &none_body.kind) {
                (ExprKind::Bool(true), ExprKind::Bool(false)) => {
                    Some(OptUnboxedMethodKind::IsSome)
                }
                (ExprKind::Bool(false), ExprKind::Bool(true)) => {
                    Some(OptUnboxedMethodKind::IsNone)
                }
                _ => None,
            }
        }
        2 => {
            let elem_name = resolve_alias_ty(&elem_ty, alias_bases).display_name();
            let fallback_name = resolve_alias_ty(&f.params[1].ty, alias_bases).display_name();
            if fallback_name != elem_name || resolved_ret.display_name() != elem_name {
                return None;
            }
            let bind_name = some_binding.filter(|b| *b != "_")?;
            if matches!(&some_body.kind, ExprKind::Ident(s) if s == bind_name)
                && matches!(&none_body.kind, ExprKind::Ident(s) if s == &f.params[1].name)
            {
                Some(OptUnboxedMethodKind::UnwrapOr)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn can_lower_unboxed_opt_match(arms: &[MatchArm]) -> bool {
    !arms.is_empty()
        && arms.iter().all(|arm| {
            arm.patterns.len() == 1
                && match &arm.patterns[0] {
                    Pattern::Wildcard(_) => true,
                    Pattern::Variant { name, .. } if name == "Some" => true,
                    Pattern::Variant { name, binding: None, .. } if name == "None" => true,
                    _ => false,
                }
        })
}

fn sanitize(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

#[cfg(test)]
#[path = "llvm_aot_tests.rs"]
mod tests;
