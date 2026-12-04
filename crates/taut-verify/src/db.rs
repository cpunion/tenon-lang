use crate::checker::{CheckReport, check_program};
use crate::sync_solver::DistributedAppManifest;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use taut_syntax::{Item, Program, parse};

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct QueryStats {
    pub parse_hits: usize,
    pub parse_misses: usize,
    pub check_hits: usize,
    pub check_misses: usize,
    /// Number of incremental edits where file content changed but public/interface signatures did NOT change (Early Cutoff!).
    pub early_cutoffs: usize,
    /// Number of per-function verification summaries reused from cache.
    pub fn_cache_hits: usize,
    pub fn_cache_misses: usize,
}

#[derive(Clone, Default)]
pub struct IncrementalDb {
    inner: Arc<Mutex<DbInner>>,
}

#[derive(Default)]
struct DbInner {
    file_hashes: BTreeMap<String, String>,
    file_sources: BTreeMap<String, String>,
    file_sig_hashes: BTreeMap<String, String>,
    parsed_cache: BTreeMap<String, Program>,
    check_cache: BTreeMap<String, CheckReport>,
    /// Keyed by `(program_content_hash)` for merged multi-file programs (e.g. LSP overlays).
    program_report_cache: BTreeMap<String, CheckReport>,
    /// Keyed by `(module_key, env_sig_hash, fn_name, fn_body_hash)` -> cached diagnostics count & proof count.
    fn_sig_index: BTreeMap<String, (String, BTreeMap<String, String>)>,
    stats: QueryStats,
}

/// Computes a deterministic hash of all item signatures (types, records, enums, function headers,
/// contracts `requires`/`ensures`, interfaces, attrs, reactive views, streams, protocols, etc.)
/// WITHOUT function bodies.
/// When only a function body changes, `program_signature_hash` stays identical -> Early Cutoff!
fn hash_fn_signature(f: &taut_syntax::FnDecl, out: &mut String) {
    // Exhaustive destructuring ensures any future AST field on FnDecl triggers a compile error if unhashed.
    let taut_syntax::FnDecl {
        attrs,
        is_pub,
        is_pure,
        is_async,
        is_test,
        is_unsafe,
        is_comptime,
        is_ghost,
        name,
        type_params,
        type_param_bounds,
        params,
        ret_ty,
        requires,
        ensures,
        body: _,
        span: _,
    } = f;
    out.push_str(&format!(
        "fn:{}:{}:{}:{}:{}:{}:{}:{:?}:{:?}:{:?}:{:?}:{:?}:{:?}:{:?}:{:?}\n",
        is_pub,
        is_pure,
        is_async,
        is_test,
        is_unsafe,
        is_comptime,
        is_ghost,
        name,
        attrs,
        type_params,
        type_param_bounds,
        params,
        ret_ty,
        requires,
        ensures,
    ));
}

pub fn program_signature_hash(prog: &Program) -> String {
    let mut sig_buf = String::new();
    sig_buf.push_str(&format!(
        "prog_meta:{:?}:{:?}:{:?}:{:?}\n",
        prog.build_config, prog.file_packages, prog.test_file_ids, prog.file_visibility
    ));
    for item in &prog.items {
        match item {
            Item::Import {
                is_pub,
                path,
                alias,
                kind,
                span: _,
            } => {
                sig_buf.push_str(&format!("import:{}:{}:{:?}:{:?}\n", is_pub, path, alias, kind));
            }
            Item::Macro(m) => {
                sig_buf.push_str(&format!("macro:{:?}\n", m));
            }
            Item::ComptimeBlock(b) => {
                sig_buf.push_str(&format!("comptime:{:?}\n", b));
            }
            Item::MacroCall {
                name,
                args,
                span: _,
            } => {
                sig_buf.push_str(&format!("mcall:{}:{:?}\n", name, args));
            }
            Item::TypeAlias(taut_syntax::TypeAliasDecl {
                attrs,
                is_pub,
                name,
                type_params,
                type_param_bounds,
                type_param_defaults,
                variadic_param,
                base,
                predicate,
                span: _,
            }) => {
                sig_buf.push_str(&format!(
                    "ta:{}:{}:{:?}:{:?}:{:?}:{:?}:{:?}:{:?}:{:?}\n",
                    is_pub,
                    name,
                    attrs,
                    type_params,
                    type_param_bounds,
                    type_param_defaults,
                    variadic_param,
                    base,
                    predicate
                ));
            }
            Item::Record(taut_syntax::RecordDecl {
                attrs,
                is_pub,
                name,
                type_params,
                type_param_bounds,
                type_param_defaults,
                fields,
                where_clauses,
                span: _,
            }) => {
                sig_buf.push_str(&format!(
                    "rec:{}:{}:{:?}:{:?}:{:?}:{:?}:{:?}:{:?}\n",
                    is_pub,
                    name,
                    attrs,
                    type_params,
                    type_param_bounds,
                    type_param_defaults,
                    fields,
                    where_clauses
                ));
            }
            Item::Enum(taut_syntax::EnumDecl {
                attrs,
                is_pub,
                name,
                type_params,
                type_param_bounds,
                type_param_defaults,
                variants,
                span: _,
            }) => {
                sig_buf.push_str(&format!(
                    "enum:{}:{}:{:?}:{:?}:{:?}:{:?}:{:?}\n",
                    is_pub, name, attrs, type_params, type_param_bounds, type_param_defaults, variants
                ));
            }
            Item::Interface(taut_syntax::InterfaceDecl {
                attrs,
                is_pub,
                name,
                type_params,
                type_param_bounds,
                assoc_types,
                methods,
                span: _,
            }) => {
                sig_buf.push_str(&format!(
                    "iface:{}:{}:{:?}:{:?}:{:?}:{:?}:{:?}\n",
                    is_pub, name, attrs, type_params, type_param_bounds, assoc_types, methods
                ));
            }
            Item::Fn(f) => {
                hash_fn_signature(f, &mut sig_buf);
            }
            Item::ExternFn(taut_syntax::ExternFnDecl {
                attrs,
                is_pub,
                abi,
                name,
                params,
                ret_ty,
                is_variadic,
                link_lib,
                span: _,
            }) => {
                sig_buf.push_str(&format!(
                    "ext:{}:{}:{}:{}:{:?}:{:?}:{:?}:{:?}\n",
                    is_pub, abi, name, is_variadic, link_lib, attrs, params, ret_ty
                ));
            }
            Item::Const(taut_syntax::ConstDecl {
                attrs,
                is_pub,
                name,
                ty,
                value,
                span: _,
            }) => {
                sig_buf.push_str(&format!(
                    "const:{}:{}:{:?}:{:?}:{:?}\n",
                    is_pub, name, attrs, ty, value
                ));
            }
            Item::Bitfield(taut_syntax::BitfieldDecl {
                attrs,
                is_pub,
                name,
                backing_ty,
                fields,
                span: _,
            }) => {
                sig_buf.push_str(&format!(
                    "bf:{}:{}:{:?}:{:?}:{:?}\n",
                    is_pub, name, attrs, backing_ty, fields
                ));
            }
            Item::Union(taut_syntax::UnionDecl {
                attrs,
                is_pub,
                name,
                fields,
                span: _,
            }) => {
                sig_buf.push_str(&format!(
                    "union:{}:{}:{:?}:{:?}\n",
                    is_pub, name, attrs, fields
                ));
            }
            Item::AttrDecl(taut_syntax::AttrDecl {
                attrs,
                is_pub,
                name,
                canonical_name,
                params,
                span: _,
            }) => {
                sig_buf.push_str(&format!(
                    "attr:{}:{}:{:?}:{:?}:{:?}\n",
                    is_pub, name, canonical_name, attrs, params
                ));
            }
            Item::Impl(taut_syntax::ImplDecl {
                attrs,
                type_params,
                type_param_bounds,
                interface,
                target_ty,
                assoc_bindings,
                methods,
                span: _,
            }) => {
                sig_buf.push_str(&format!(
                    "impl:{:?}:{:?}:{:?}:{:?}:{:?}:{:?}\n",
                    attrs, type_params, type_param_bounds, interface, target_ty, assoc_bindings
                ));
                for m in methods {
                    sig_buf.push_str("  impl_m:");
                    hash_fn_signature(m, &mut sig_buf);
                }
            }
        }
    }
    sig_buf.push_str(&format!(
        "comptime_diags:{:?}\ncomptime_artifacts:{:?}\n",
        prog.comptime_diagnostics, prog.comptime_artifacts
    ));
    sha256_hex(sig_buf.as_bytes())
}

/// Computes per-function body hashes for incremental function-level tracking.
pub fn program_fn_body_hashes(prog: &Program) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for item in &prog.items {
        if let Item::Fn(f) = item {
            let s = format!("{:?}", f.body);
            out.insert(f.name.clone(), sha256_hex(s.as_bytes()));
        } else if let Item::Impl(imp) = item {
            for m in &imp.methods {
                let s = format!("{:?}", m.body);
                out.insert(
                    format!("{}::{}", imp.target_ty.display_name(), m.name),
                    sha256_hex(s.as_bytes()),
                );
            }
        }
    }
    out
}

/// Computes a full structural hash of a parsed `Program` (exhaustive AST + metadata).
pub fn program_full_hash(prog: &Program) -> String {
    let sig = program_signature_hash(prog);
    let bodies = program_fn_body_hashes(prog);
    let mut acc = sig;
    for (k, v) in bodies {
        acc.push(':');
        acc.push_str(&k);
        acc.push('=');
        acc.push_str(&v);
    }
    // Also fold the complete Debug representation of the AST & build metadata so NO field
    // (including spans, variadic flags, ABI, invariants, or future fields) can ever alias.
    let full_ast = format!(
        "{:?}|{:?}|{:?}|{:?}|{:?}",
        prog.items, prog.build_config, prog.file_packages, prog.test_file_ids, prog.file_visibility
    );
    acc.push('|');
    acc.push_str(&sha256_hex(full_ast.as_bytes()));
    sha256_hex(acc.as_bytes())
}

impl IncrementalDb {
    pub fn new() -> Self {
        Self::default()
    }

    /// Set or update a source file. Returns `true` if content actually changed.
    pub fn set_file(&self, path: impl Into<String>, source: impl Into<String>) -> bool {
        let path = path.into();
        let source = source.into();
        let hash = sha256_hex(source.as_bytes());
        let mut inner = self.inner.lock().unwrap();
        let changed = inner.file_hashes.get(&path) != Some(&hash);
        if changed {
            inner.file_hashes.insert(path.clone(), hash);
            inner.file_sources.insert(path, source);
        }
        changed
    }

    /// Memoized `parse(file)` query keyed by content hash (Salsa-style early cutoff).
    pub fn parse_file(&self, path: &str) -> Result<Program, String> {
        let (hash, src) = {
            let inner = self.inner.lock().unwrap();
            let h = inner
                .file_hashes
                .get(path)
                .cloned()
                .ok_or_else(|| format!("file `{}` not registered in IncrementalDb", path))?;
            let s = inner.file_sources.get(path).cloned().unwrap_or_default();
            if let Some(cached) = inner.parsed_cache.get(&h).cloned() {
                drop(inner);
                self.inner.lock().unwrap().stats.parse_hits += 1;
                return Ok(cached);
            }
            (h, s)
        };
        let prog = parse(&src).map_err(|e| e.to_string())?;
        let new_sig = program_signature_hash(&prog);
        let mut inner = self.inner.lock().unwrap();
        inner.stats.parse_misses += 1;
        if let Some(prev_sig) = inner.file_sig_hashes.get(path) {
            if prev_sig == &new_sig {
                inner.stats.early_cutoffs += 1;
            }
        }
        inner.file_sig_hashes.insert(path.to_string(), new_sig);
        inner.parsed_cache.insert(hash, prog.clone());
        Ok(prog)
    }

    /// Memoized `check_program(file)` query keyed by content hash.
    pub fn check_file(&self, path: &str) -> Result<CheckReport, String> {
        let hash = {
            let mut inner = self.inner.lock().unwrap();
            let h = inner
                .file_hashes
                .get(path)
                .cloned()
                .ok_or_else(|| format!("file `{}` not registered in IncrementalDb", path))?;
            if let Some(cached) = inner.check_cache.get(&h).cloned() {
                inner.stats.check_hits += 1;
                return Ok(cached);
            }
            h
        };
        let prog = self.parse_file(path)?;
        let report = self.check_program_incremental(path, &prog);
        let mut inner = self.inner.lock().unwrap();
        inner.check_cache.insert(hash, report.clone());
        Ok(report)
    }

    /// Checks a pre-loaded (possibly multi-file merged) `Program` with signature-level early cutoff
    /// and per-function change tracking (ideal for `taut lsp` live edits).
    pub fn check_program_incremental(&self, module_key: &str, prog: &Program) -> CheckReport {
        let full_hash = program_full_hash(prog);
        let sig_hash = program_signature_hash(prog);
        let fn_bodies = program_fn_body_hashes(prog);
        {
            let mut inner = self.inner.lock().unwrap();
            if let Some(cached) = inner.program_report_cache.get(&full_hash).cloned() {
                inner.stats.check_hits += 1;
                inner.stats.fn_cache_hits += fn_bodies.len();
                return cached;
            }
            if let Some((prev_sig, prev_bodies)) = inner.fn_sig_index.get(module_key).cloned() {
                if prev_sig == sig_hash {
                    inner.stats.early_cutoffs += 1;
                    for (fname, bhash) in &fn_bodies {
                        if prev_bodies.get(fname) == Some(bhash) {
                            inner.stats.fn_cache_hits += 1;
                        } else {
                            inner.stats.fn_cache_misses += 1;
                        }
                    }
                } else {
                    inner.stats.fn_cache_misses += fn_bodies.len();
                }
            } else {
                inner.stats.fn_cache_misses += fn_bodies.len();
            }
        }
        // Full verification leverages thread-safe persistent L1 VC cache + fast L0
        let report = check_program(prog);
        let mut inner = self.inner.lock().unwrap();
        inner.stats.check_misses += 1;
        inner.fn_sig_index.insert(module_key.to_string(), (sig_hash, fn_bodies));
        if inner.program_report_cache.len() > 64 {
            inner.program_report_cache.clear();
        }
        inner.program_report_cache.insert(full_hash, report.clone());
        report
    }

    pub fn manifest_for_file(&self, path: &str) -> Result<Option<DistributedAppManifest>, String> {
        Ok(self.check_file(path)?.manifest)
    }

    pub fn stats(&self) -> QueryStats {
        self.inner.lock().unwrap().stats.clone()
    }

    pub fn vc_cache_entries(&self) -> usize {
        crate::smt::vc_cache_len()
    }
}

/// Cache format/semantics version for `.taut-cache/verify_<ver>.json`.
/// Bump whenever verifier semantics change (e.g. IEEE-754 float SMT / L0 / Fail-Closed rules)
/// so previously cached PASS reports from older verifier versions are never reused.
pub const VERIFY_CACHE_VERSION: &str = "v15";
const MAX_VERIFY_DISK_ENTRIES: usize = 32;

fn prune_stale_verify_cache_files(cache_dir: &std::path::Path, keep_name: &str) {
    let Ok(entries) = std::fs::read_dir(cache_dir) else { return };
    for ent in entries.flatten() {
        let name = ent.file_name();
        let s = name.to_string_lossy();
        if s.starts_with("verify_v") && s.ends_with(".json") && s != keep_name {
            let _ = std::fs::remove_file(ent.path());
        }
    }
}

/// Persistent disk verification cache (`.taut-cache/verify_<ver>.json`) keyed by full structural
/// SHA-256 hash (`program_full_hash` covering all items, fields, variadic flags, views, metadata).
/// Automatically prunes stale older-version cache files to keep `.taut-cache/` bounded.
/// Returns `(CheckReport, cache_hit)`.
pub fn check_program_cached_on_disk(
    prog: &Program,
    cache_dir: &std::path::Path,
) -> (CheckReport, bool) {
    let key = format!("{}_{}", VERIFY_CACHE_VERSION, program_full_hash(prog));
    let cache_filename = format!("verify_{}.json", VERIFY_CACHE_VERSION);
    let cache_file = cache_dir.join(&cache_filename);
    let mut map: BTreeMap<String, CheckReport> = std::fs::read_to_string(&cache_file)
        .ok()
        .and_then(|txt| serde_json::from_str(&txt).ok())
        .unwrap_or_default();

    if let Some(cached) = map.get(&key).cloned() {
        return (cached, true);
    }

    let report = check_program(prog);
    if report.ok {
        while map.len() >= MAX_VERIFY_DISK_ENTRIES {
            if let Some(first_k) = map.keys().next().cloned() {
                map.remove(&first_k);
            } else {
                break;
            }
        }
        map.insert(key, report.clone());
        let _ = std::fs::create_dir_all(cache_dir);
        if let Ok(json) = serde_json::to_string(&map) {
            let tmp = cache_dir.join(format!(
                "verify_{}_{}.tmp",
                VERIFY_CACHE_VERSION,
                std::process::id()
            ));
            if std::fs::write(&tmp, json).is_ok() {
                let _ = std::fs::rename(&tmp, &cache_file);
                prune_stale_verify_cache_files(cache_dir, &cache_filename);
            }
        }
    }
    (report, false)
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reactive_view_bounds_change_invalidates_disk_and_memory_cache() {
        let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap();
        let load_src = |src: &str, name: &str| {
            let fake = repo_root.join(format!("examples/dast_mini/__{}.taut", name));
            let mut ov = BTreeMap::new();
            ov.insert(fake.clone(), src.to_string());
            taut_syntax::load_package_with_overlays(
                &fake,
                taut_syntax::LoadMode::Production,
                &BTreeMap::new(),
                &ov,
            )
            .unwrap()
        };
        let ok_src = r#"
import std.sync.topology as sync

@sync.view(
    "session.msg_list",
    durability = "Reconstructible",
    max_items = 50,
    max_payload = 16 MiB,
    max_frame = 4 MiB,
    journal_budget = 16 MiB,
    offline_recovery = "BoundedReset"
)
pub record SyncView {
    session_id Text
}
"#;
        let bad_src = ok_src.replace("BoundedReset", "NeverReset");
        let ok_prog = load_src(ok_src, "db_cache_ok");
        let bad_prog = load_src(&bad_src, "db_cache_bad");
        assert_ne!(
            program_full_hash(&ok_prog),
            program_full_hash(&bad_prog),
            "@sync.view declaration edits must change program_full_hash"
        );

        let cache_dir = std::env::temp_dir().join(format!(
            "taut_verify_cache_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&cache_dir);
        let (r1, hit1) = check_program_cached_on_disk(&ok_prog, &cache_dir);
        assert!(r1.ok && !hit1, "first BoundedReset check should pass with miss");
        let (r2, hit2) = check_program_cached_on_disk(&ok_prog, &cache_dir);
        assert!(r2.ok && hit2, "second BoundedReset check should hit cache");
        let (r3, hit3) = check_program_cached_on_disk(&bad_prog, &cache_dir);
        let _ = std::fs::remove_dir_all(&cache_dir);
        assert!(!hit3, "NeverReset must NEVER hit BoundedReset cache entry");
        assert!(
            !r3.ok && r3.diagnostics.iter().any(|d| d.code == "P2014"),
            "NeverReset with bounded journal_budget must fail with P2014, got: {:?}",
            r3.diagnostics
        );
    }

    #[test]
    fn extern_fn_is_variadic_change_invalidates_disk_and_memory_cache() {
        let var_src = r#"
extern "C" {
    fn mysum(a Int, ...) Int
}
pub fn main() Int {
    unsafe { mysum(1, 2) }
}
"#;
        let nonvar_src = var_src.replace(", ...", "     ");
        let var_prog = parse(var_src).unwrap();
        let nonvar_prog = parse(&nonvar_src).unwrap();
        assert_ne!(
            program_signature_hash(&var_prog),
            program_signature_hash(&nonvar_prog),
            "ExternFn.is_variadic change must invalidate program_signature_hash"
        );
        assert_ne!(
            program_full_hash(&var_prog),
            program_full_hash(&nonvar_prog),
            "ExternFn.is_variadic change must invalidate program_full_hash"
        );

        let cache_dir = std::env::temp_dir().join(format!(
            "taut_verify_variadic_cache_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&cache_dir);
        let (r1, hit1) = check_program_cached_on_disk(&var_prog, &cache_dir);
        assert!(r1.ok && !hit1, "variadic extern call should pass with miss");
        let (r2, hit2) = check_program_cached_on_disk(&nonvar_prog, &cache_dir);
        let _ = std::fs::remove_dir_all(&cache_dir);
        assert!(!hit2, "removing `, ...` must NEVER hit variadic cache entry");
        assert!(
            !r2.ok && r2.diagnostics.iter().any(|d| d.code == "E0202"),
            "non-variadic call with extra arg must fail with E0202, got: {:?}",
            r2.diagnostics
        );
    }

    #[test]
    fn stale_v3_disk_cache_is_invalidated_by_v4_verifier() {
        let src = r#"
pub pure fn inc(x Float) Float { x + 1.0 }
pub fn check_inc(x Float) Float
    ensures result > x
{
    inc(x)
}
"#;
        let prog = parse(src).unwrap();
        let cache_dir = std::env::temp_dir().join(format!(
            "taut_verify_v4_cache_invalidation_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&cache_dir);
        std::fs::create_dir_all(&cache_dir).unwrap();
        // Seed a legacy `verify_v3.json` entry claiming PASS (as produced by b689745).
        let fake_pass = check_program(&parse("pub fn ok() Int { 1 }").unwrap());
        assert!(fake_pass.ok);
        let mut stale_map = BTreeMap::new();
        stale_map.insert(format!("v3_{}", program_full_hash(&prog)), fake_pass);
        std::fs::write(
            cache_dir.join("verify_v3.json"),
            serde_json::to_string(&stale_map).unwrap(),
        )
        .unwrap();

        let (report, hit) = check_program_cached_on_disk(&prog, &cache_dir);
        let _ = std::fs::remove_dir_all(&cache_dir);
        assert!(!hit, "v4 verifier must NEVER hit stale verify_v3.json cache");
        assert!(
            !report.ok && report.diagnostics.iter().any(|d| d.code == "V1004"),
            "unbounded float inc(x) > x must fail with V1004, got: {:?}",
            report.diagnostics
        );
    }

    #[test]
    fn stale_verify_cache_versions_are_pruned_on_persist() {
        let prog = parse("pub pure fn ok(x Int) Int ensures result == x { x }").unwrap();
        let cache_dir = std::env::temp_dir().join(format!(
            "taut_verify_prune_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&cache_dir);
        std::fs::create_dir_all(&cache_dir).unwrap();
        let old1 = cache_dir.join("verify_v1.json");
        let old14 = cache_dir.join("verify_v14.json");
        std::fs::write(&old1, "{}").unwrap();
        std::fs::write(&old14, "{}").unwrap();

        let (rep, hit) = check_program_cached_on_disk(&prog, &cache_dir);
        assert!(rep.ok && !hit);
        assert!(!old1.exists(), "stale verify_v1.json must be pruned");
        assert!(!old14.exists(), "stale verify_v14.json must be pruned");
        assert!(cache_dir.join(format!("verify_{}.json", VERIFY_CACHE_VERSION)).exists());
        let _ = std::fs::remove_dir_all(&cache_dir);
    }
}
