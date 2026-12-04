use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
#[cfg(not(target_arch = "wasm32"))]
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
#[cfg(not(target_arch = "wasm32"))]
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::{Arc, Mutex, OnceLock};
use taut_syntax::*;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum SmtOutcome {
    Proved,
    Counterexample(BTreeMap<String, String>),
    Unknown(String),
}

static VC_CACHE: OnceLock<Mutex<BTreeMap<String, SmtOutcome>>> = OnceLock::new();

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExportedProofCert {
    pub index: usize,
    pub sha256: String,
    pub smtlib2: String,
}

thread_local! {
    static PROOF_RECORDER: std::cell::RefCell<Option<Vec<ExportedProofCert>>> =
        const { std::cell::RefCell::new(None) };
}

/// Starts recording standalone SMT-LIB2 proof certificates on the current thread for all proved L1 obligations.
pub fn begin_proof_recording() {
    PROOF_RECORDER.with(|r| *r.borrow_mut() = Some(Vec::new()));
}

/// Returns `true` if proof certificate recording is currently active on this thread.
pub fn is_proof_recording() -> bool {
    PROOF_RECORDER.with(|r| r.borrow().is_some())
}

/// Stops recording on the current thread and returns all captured standalone SMT-LIB2 proof certificates.
pub fn end_proof_recording() -> Vec<ExportedProofCert> {
    PROOF_RECORDER.with(|r| r.borrow_mut().take().unwrap_or_default())
}

/// Writes standalone `.smt2` proof certificates + `proof_manifest.json` to `dir`.
pub fn export_proof_certificates(
    dir: &std::path::Path,
    certs: &[ExportedProofCert],
) -> Result<usize, String> {
    std::fs::create_dir_all(dir)
        .map_err(|e| format!("failed to create `{}`: {}", dir.display(), e))?;
    let mut manifest = Vec::new();
    for c in certs {
        let fname = format!("vc_{:04}_{}.smt2", c.index, &c.sha256[..12]);
        let path = dir.join(&fname);
        std::fs::write(&path, &c.smtlib2)
            .map_err(|e| format!("failed to write `{}`: {}", path.display(), e))?;
        manifest.push(serde_json::json!({
            "index": c.index,
            "file": fname,
            "sha256": format!("{:x}", Sha256::digest(c.smtlib2.as_bytes())),
            "expected": "unsat"
        }));
    }
    let mpath = dir.join("proof_manifest.json");
    let mjson = serde_json::to_string_pretty(&serde_json::json!({
        "format": "taut-smtlib2-proof-certificates-v2",
        "count": certs.len(),
        "certificates": manifest
    }))
    .map_err(|e| e.to_string())?;
    std::fs::write(&mpath, mjson)
        .map_err(|e| format!("failed to write `{}`: {}", mpath.display(), e))?;
    Ok(certs.len())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProofAuditReport {
    pub ok: bool,
    pub solver: String,
    pub total: usize,
    pub verified: usize,
    pub failed: Vec<String>,
}

const Z3_SIMPLIFIED_CHECK: &str = "(check-sat-using (then simplify solve-eqs smt))";

/// Change only the final solver command. Assertions and the resource limit stay intact.
pub(crate) fn simplified_z3_check(script: &str) -> Option<String> {
    script
        .trim_end()
        .strip_suffix("(check-sat)")
        .map(|prefix| format!("{prefix}{Z3_SIMPLIFIED_CHECK}\n"))
}

// Only remove standalone Z3 tuning commands with an unsigned integer value.
// Assertions, check-sat commands and every other byte retain their original order.
#[cfg(not(target_arch = "wasm32"))]
fn without_z3_tuning(input: &[u8]) -> Option<Vec<u8>> {
    let text = std::str::from_utf8(input).ok()?;
    let clean: String = text.split_inclusive('\n').filter(|line| {
        let Some(command) = line.trim().strip_prefix("(set-option ").and_then(|s| s.strip_suffix(')')) else { return true };
        let mut args = command.split_ascii_whitespace();
        !matches!((args.next(), args.next(), args.next()), (Some(":timeout" | ":rlimit" | ":smt.random_seed"), Some(value), None) if value.parse::<u64>().is_ok())
    }).collect();
    (clean.len() != input.len()).then(|| clean.into_bytes())
}

#[cfg(not(target_arch = "wasm32"))]
fn replay_certificate(
    solver: &str,
    is_cvc5: bool,
    bytes: &[u8],
) -> std::io::Result<std::process::Output> {
    let mut cmd = Command::new(solver);
    if is_cvc5 {
        cmd.args(["--lang=smt2", "--tlimit=30000"]);
    } else {
        cmd.arg("-in");
    }
    let mut child = cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    let mut stdin = child.stdin.take().unwrap();
    std::thread::scope(|scope| {
        let writer = scope.spawn(move || stdin.write_all(bytes));
        let output = child.wait_with_output()?;
        writer.join().unwrap()?;
        Ok(output)
    })
}

/// Independently audits exported SMT-LIB2 proof certificates in `dir` (M4 TCB minimization):
/// 1. Validates SHA-256 integrity of every `.smt2` file against `proof_manifest.json`.
/// 2. Invokes standalone external solver (`z3`, `cvc5`, or `auto`) on every `.smt2` file
///    and verifies it outputs `unsat` with exit code 0.
#[cfg(target_arch = "wasm32")]
pub fn verify_proof_certificates_dir(
    _dir: &std::path::Path,
    _solver: &str,
) -> Result<ProofAuditReport, String> {
    Err("independent SMT proof auditing requires a native z3/cvc5 binary (unavailable in browser WASM)".into())
}

#[cfg(not(target_arch = "wasm32"))]
pub fn verify_proof_certificates_dir(
    dir: &std::path::Path,
    solver: &str,
) -> Result<ProofAuditReport, String> {
    let manifest_path = dir.join("proof_manifest.json");
    let raw = std::fs::read_to_string(&manifest_path)
        .map_err(|e| format!("failed to read `{}`: {}", manifest_path.display(), e))?;
    let val: serde_json::Value =
        serde_json::from_str(&raw).map_err(|e| format!("invalid proof_manifest.json: {}", e))?;
    let certs = val
        .get("certificates")
        .and_then(|c| c.as_array())
        .ok_or_else(|| "proof_manifest.json missing `certificates` array".to_string())?;

    let legacy = match val.get("format").and_then(|v| v.as_str()) {
        Some("taut-smtlib2-proof-certificates-v1") => true,
        Some("taut-smtlib2-proof-certificates-v2") => false,
        _ => return Err("unknown proof certificate format".into()),
    };
    if val["count"].as_u64() != Some(certs.len() as u64) {
        return Err("proof manifest count mismatch".into());
    }
    let chosen_solver = if solver == "auto" {
        if Command::new("z3")
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success())
        {
            "z3"
        } else if Command::new("cvc5")
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success())
        {
            "cvc5"
        } else {
            return Err("no supported SMT solver (`z3` or `cvc5`) found in PATH".into());
        }
    } else {
        solver
    };

    let mut verified = 0usize;
    let mut failed = Vec::new();
    for entry in certs {
        let fname = entry
            .get("file")
            .and_then(|f| f.as_str())
            .unwrap_or("<missing>");
        if std::path::Path::new(fname)
            .file_name()
            .and_then(|s| s.to_str())
            != Some(fname)
            || entry["expected"].as_str() != Some("unsat")
        {
            failed.push(format!("invalid certificate entry: {fname}"));
            continue;
        }
        let bytes = match std::fs::read(dir.join(fname)) {
            Ok(bytes) => bytes,
            Err(e) => {
                failed.push(format!("{fname}: {e}"));
                continue;
            }
        };
        let digest = entry["sha256"].as_str().unwrap_or("");
        let valid = if legacy {
            // v1 identified the original solver query and added a deterministic replay header.
            let index = entry["index"].as_u64().unwrap_or(0);
            let header = format!(
                "; Taut Independent SMT-LIB2 Proof Certificate #{index}\n; SHA-256: {digest}\n; Verify independently: z3 <file.smt2>  (expected: unsat)\n"
            );
            bytes.strip_prefix(header.as_bytes()).is_some_and(|body| {
                let hash = Sha256::new().chain_update(body);
                format!("{:x}", hash.clone().finalize()) == digest
                    || format!("{:x}", hash.chain_update(b"(get-model)\n").finalize()) == digest
            })
        } else {
            format!("{:x}", Sha256::digest(&bytes)) == digest
        };
        if !valid {
            failed.push(format!("{fname}: SHA-256 mismatch"));
            continue;
        }
        let is_cvc5 = std::path::Path::new(chosen_solver)
            .file_stem()
            .is_some_and(|s| s == "cvc5");
        // Replay the exact bytes already checked against the manifest. cvc5 reports
        // Z3-only options on stdout. If present, isolate their effect by replaying
        // from the same immutable bytes and still require a single clean unsat.
        let output = replay_certificate(chosen_solver, is_cvc5, &bytes).and_then(|out| {
            if !is_cvc5
                && out.status.success()
                && out.stdout.trim_ascii() == b"unknown"
                && let Ok(script) = std::str::from_utf8(&bytes)
                && let Some(retry) = simplified_z3_check(script)
            {
                return replay_certificate(chosen_solver, false, retry.as_bytes());
            }
            if is_cvc5 && out.status.success() {
                let output = String::from_utf8_lossy(&out.stdout);
                let mut lines = output.trim().lines().rev();
                let status = lines.next();
                if (status == Some("unknown") || (status == Some("unsat") && lines.clone().next().is_some()))
                    && lines.all(|line| line == "unsupported")
                    && let Some(portable) = without_z3_tuning(&bytes)
                {
                    return replay_certificate(chosen_solver, true, &portable);
                }
            }
            Ok(out)
        });
        match output {
            Ok(out) => {
                let first = String::from_utf8_lossy(&out.stdout)
                    .lines()
                    .next()
                    .unwrap_or("")
                    .trim()
                    .to_string();
                if out.status.success() && String::from_utf8_lossy(&out.stdout).trim() == "unsat" {
                    verified += 1;
                } else {
                    failed.push(format!(
                        "{}: solver `{}` returned `{}` (stderr: {})",
                        fname,
                        chosen_solver,
                        first,
                        String::from_utf8_lossy(&out.stderr).trim()
                    ));
                }
            }
            Err(e) => {
                failed.push(format!(
                    "{}: failed to invoke `{}`: {}",
                    fname, chosen_solver, e
                ));
            }
        }
    }
    Ok(ProofAuditReport {
        ok: failed.is_empty(),
        solver: chosen_solver.to_string(),
        total: certs.len(),
        verified,
        failed,
    })
}

fn maybe_record_proved_cert(hash: &str, script: &str) {
    PROOF_RECORDER.with(|r| {
        let mut guard = r.borrow_mut();
        if let Some(list) = guard.as_mut() {
            let idx = list.len() + 1;
            // Standalone certificate omits `(get-model)` so offline `z3 file.smt2` returns clean `unsat` (exit 0)
            let query = script.trim_end().strip_suffix("(get-model)").unwrap_or(script);
            let portable = match query.trim_end().strip_suffix(Z3_SIMPLIFIED_CHECK) {
                Some(prefix) => format!("{prefix}(check-sat)\n"),
                None => query.to_owned(),
            };
            let cert_script = format!(
                "; Taut Independent SMT-LIB2 Proof Certificate #{}\n; SHA-256: {}\n; Verify independently: z3 <file.smt2>  (expected: unsat)\n{}",
                idx,
                hash,
                portable
            );
            list.push(ExportedProofCert {
                index: idx,
                sha256: hash.to_string(),
                smtlib2: cert_script,
            });
        }
    });
}

const VC_CACHE_FILENAME: &str = "vc_cache_v8.tsv";
const MAX_VC_DISK_ENTRIES: usize = 8192;

fn disk_cache_path() -> Option<PathBuf> {
    #[cfg(target_arch = "wasm32")]
    {
        return None;
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        if std::env::var_os("TAUT_NO_DISK_CACHE").is_some() {
            return None;
        }
        let cwd = std::env::current_dir().ok()?;
        Some(cwd.join(".taut-cache").join(VC_CACHE_FILENAME))
    }
}

fn encode_vc_tsv(map: &BTreeMap<String, SmtOutcome>) -> String {
    let mut out = String::with_capacity(map.len() * 72);
    // Keep at most MAX_VC_DISK_ENTRIES deterministic entries to bound disk footprint.
    let skip = map.len().saturating_sub(MAX_VC_DISK_ENTRIES);
    for (k, v) in map.iter().skip(skip) {
        match v {
            SmtOutcome::Proved => {
                out.push_str(k);
                out.push_str("\tP\n");
            }
            SmtOutcome::Unknown(reason) => {
                out.push_str(k);
                out.push_str("\tK\t");
                out.push_str(&reason.replace(['\t', '\n', '\r'], " "));
                out.push('\n');
            }
            SmtOutcome::Counterexample(model) => {
                out.push_str(k);
                out.push_str("\tC\t");
                if let Ok(js) = serde_json::to_string(model) {
                    out.push_str(&js);
                } else {
                    out.push_str("{}");
                }
                out.push('\n');
            }
        }
    }
    out
}

fn decode_vc_tsv(text: &str) -> BTreeMap<String, SmtOutcome> {
    let mut map = BTreeMap::new();
    for line in text.lines() {
        let mut parts = line.splitn(3, '\t');
        let Some(hash) = parts.next() else { continue };
        let Some(tag) = parts.next() else { continue };
        if hash.is_empty() {
            continue;
        }
        let outcome = match tag {
            "P" => SmtOutcome::Proved,
            "K" => SmtOutcome::Unknown(parts.next().unwrap_or_default().to_string()),
            "C" => {
                let model = parts
                    .next()
                    .and_then(|s| serde_json::from_str::<BTreeMap<String, String>>(s).ok())
                    .unwrap_or_default();
                SmtOutcome::Counterexample(model)
            }
            _ => continue,
        };
        map.insert(hash.to_string(), outcome);
    }
    map
}

fn prune_stale_vc_cache_files(dir: &std::path::Path) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    for ent in entries.flatten() {
        let name = ent.file_name();
        let s = name.to_string_lossy();
        if s.starts_with("vc_cache_v") && s != VC_CACHE_FILENAME && !s.ends_with(".tmp") {
            let _ = std::fs::remove_file(ent.path());
        }
    }
}

fn cache() -> &'static Mutex<BTreeMap<String, SmtOutcome>> {
    VC_CACHE.get_or_init(|| {
        let mut map = BTreeMap::new();
        if let Some(p) = disk_cache_path() {
            if let Ok(text) = std::fs::read_to_string(&p) {
                map = decode_vc_tsv(&text);
            }
        }
        Mutex::new(map)
    })
}

static VC_CACHE_DIRTY: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn persist_disk_cache(map: &BTreeMap<String, SmtOutcome>) {
    let Some(path) = disk_cache_path() else {
        return;
    };
    let Some(parent) = path.parent() else {
        return;
    };
    if std::fs::create_dir_all(parent).is_err() {
        return;
    }
    let payload = encode_vc_tsv(map);
    let tmp = parent.join(format!("vc_cache_v8.{}.tmp", std::process::id()));
    if std::fs::write(&tmp, payload.as_bytes()).is_ok() {
        let _ = std::fs::rename(&tmp, &path);
        prune_stale_vc_cache_files(parent);
    }
}

/// Inserts a newly solved VC into the in-memory cache and marks the disk cache dirty,
/// batching disk persistence every 64 misses instead of O(N^2) per-query rewrites.
fn insert_vc_cache(hash: String, outcome: SmtOutcome) {
    let snapshot = {
        let mut guard = cache().lock().unwrap();
        guard.insert(hash, outcome);
        let dirty = VC_CACHE_DIRTY.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if dirty >= 64 {
            VC_CACHE_DIRTY.store(0, std::sync::atomic::Ordering::Relaxed);
            Some(guard.clone())
        } else {
            None
        }
    };
    if let Some(map) = snapshot {
        persist_disk_cache(&map);
    }
}

/// Flushes any buffered VC cache entries to `.taut-cache/vc_cache_v7.json` atomically.
pub fn flush_vc_disk_cache() {
    if VC_CACHE_DIRTY.swap(0, std::sync::atomic::Ordering::AcqRel) == 0 {
        return;
    }
    let snapshot = cache().lock().unwrap().clone();
    persist_disk_cache(&snapshot);
}

pub fn vc_cache_len() -> usize {
    cache().lock().unwrap().len()
}

/// Solves a batch of independent SMT queries in parallel across OS worker threads
/// (sharing the thread-safe in-memory & disk VC cache).
pub fn solve_batch_parallel(queries: &[SmtQuery]) -> Vec<SmtOutcome> {
    #[cfg(target_arch = "wasm32")]
    {
        return queries.iter().map(|q| q.solve()).collect();
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        if queries.len() <= 1 {
            return queries.iter().map(|q| q.solve()).collect();
        }
        let max_workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(2)
            .min(8)
            .min(queries.len());
        let chunk_size = queries.len().div_ceil(max_workers);
        let mut results: Vec<Vec<SmtOutcome>> = Vec::with_capacity(max_workers);
        std::thread::scope(|s| {
            let mut handles = Vec::new();
            for chunk in queries.chunks(chunk_size) {
                handles.push(s.spawn(move || chunk.iter().map(|q| q.solve()).collect::<Vec<_>>()));
            }
            for h in handles {
                results.push(h.join().unwrap_or_default());
            }
        });
        results.into_iter().flatten().collect()
    }
}

#[derive(Clone)]
pub struct SmtQuery {
    pub pure_fns: Arc<BTreeMap<String, FnDecl>>,
    pub pure_fn_overloads: Arc<BTreeMap<String, Vec<String>>>,
    pub type_aliases: Arc<BTreeMap<String, TypeAliasDecl>>,
    pub precomputed_float_fns: Option<Arc<BTreeMap<String, SmtSort>>>,
    pub precomputed_fn_param_sorts: Option<Arc<BTreeMap<String, Vec<SmtSort>>>>,
    pub vars: BTreeMap<String, SmtSort>,
    pub premises: Vec<String>,
    pub goal: String,
    pub rlimit: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SmtSort {
    Int,
    Bool,
    Real,
    Float64,
    Float32,
    IntArray,
    IntSet,
    OptionInt,
    ResultInt,
}

impl SmtSort {
    fn as_str(self) -> &'static str {
        match self {
            SmtSort::Int => "Int",
            SmtSort::Bool => "Bool",
            SmtSort::Real => "Real",
            SmtSort::Float64 => "Float64",
            SmtSort::Float32 => "Float32",
            SmtSort::IntArray => "(Array Int Int)",
            SmtSort::IntSet => "(Array Int Bool)",
            SmtSort::OptionInt => "TautOptionInt",
            SmtSort::ResultInt => "TautResultInt",
        }
    }

    pub fn is_fp(self) -> bool {
        matches!(self, SmtSort::Float64 | SmtSort::Float32)
    }

    pub fn is_float_like(self) -> bool {
        matches!(self, SmtSort::Real | SmtSort::Float64 | SmtSort::Float32)
    }
}

impl SmtQuery {
    pub fn new(pure_fns: impl Into<Arc<BTreeMap<String, FnDecl>>>) -> Self {
        Self {
            pure_fns: pure_fns.into(),
            pure_fn_overloads: Arc::new(BTreeMap::new()),
            type_aliases: Arc::new(BTreeMap::new()),
            precomputed_float_fns: None,
            precomputed_fn_param_sorts: None,
            vars: BTreeMap::new(),
            premises: Vec::new(),
            goal: "true".into(),
            rlimit: 500_000,
        }
    }

    pub fn with_type_aliases(
        mut self,
        type_aliases: impl Into<Arc<BTreeMap<String, TypeAliasDecl>>>,
    ) -> Self {
        self.type_aliases = type_aliases.into();
        self
    }

    pub fn with_pure_fn_overloads(
        mut self,
        pure_fn_overloads: impl Into<Arc<BTreeMap<String, Vec<String>>>>,
    ) -> Self {
        self.pure_fn_overloads = pure_fn_overloads.into();
        self
    }

    pub fn with_precomputed_sorts(
        mut self,
        float_fns: Arc<BTreeMap<String, SmtSort>>,
        fn_param_sorts: Arc<BTreeMap<String, Vec<SmtSort>>>,
    ) -> Self {
        self.precomputed_float_fns = Some(float_fns);
        self.precomputed_fn_param_sorts = Some(fn_param_sorts);
        self
    }

    pub fn declare_int(&mut self, name: impl Into<String>) {
        self.vars.insert(name.into(), SmtSort::Int);
    }

    pub fn declare_bool(&mut self, name: impl Into<String>) {
        self.vars.insert(name.into(), SmtSort::Bool);
    }

    pub fn declare_real(&mut self, name: impl Into<String>) {
        self.vars.insert(name.into(), SmtSort::Real);
    }

    pub fn declare_f64(&mut self, name: impl Into<String>) {
        self.vars.insert(name.into(), SmtSort::Float64);
    }

    pub fn declare_f32(&mut self, name: impl Into<String>) {
        self.vars.insert(name.into(), SmtSort::Float32);
    }

    fn collect_query_tokens(&self) -> BTreeSet<String> {
        let mut tokens = BTreeSet::new();
        for s in self.premises.iter().chain(std::iter::once(&self.goal)) {
            collect_smt_tokens(s, &mut tokens);
        }
        tokens
    }

    fn referenced_pure_fns_from_tokens(&self, tokens: &BTreeSet<String>) -> BTreeSet<String> {
        let mut needed = BTreeSet::new();
        let mut stack: Vec<String> = Vec::new();
        for name in self.pure_fns.keys() {
            if tokens.contains(&smt_ident(name)) {
                if needed.insert(name.clone()) {
                    stack.push(name.clone());
                }
            }
        }
        while let Some(cur) = stack.pop() {
            if let Some(f) = self.pure_fns.get(&cur) {
                let mut deps = Vec::new();
                collect_calls_in_block(&f.body, &mut deps);
                for d in deps {
                    if self.pure_fns.contains_key(&d) && needed.insert(d.clone()) {
                        stack.push(d);
                    }
                }
            }
        }
        needed
    }

    pub fn uses_ieee_fp(&self) -> bool {
        for s in self.premises.iter().chain(std::iter::once(&self.goal)) {
            if s.contains("(fp ") || s.contains("fp.") || s.contains("to_fp") {
                return true;
            }
        }
        let tokens = self.collect_query_tokens();
        if self
            .vars
            .iter()
            .any(|(name, s)| s.is_fp() && tokens.contains(&smt_ident(name)))
        {
            return true;
        }
        let ref_fns = self.referenced_pure_fns_from_tokens(&tokens);
        ref_fns.iter().any(|name| {
            self.pure_fns.get(name).is_some_and(|f| {
                f.ret_ty
                    .as_ref()
                    .and_then(|t| type_to_smt_sort_enum_with_aliases(t, &self.type_aliases).ok())
                    .is_some_and(|s| s.is_fp())
                    || f.params.iter().any(|p| {
                        type_to_smt_sort_enum_with_aliases(&p.ty, &self.type_aliases)
                            .ok()
                            .is_some_and(|s| s.is_fp())
                    })
            })
        })
    }

    pub fn float_var_sorts(&self) -> BTreeMap<String, SmtSort> {
        self.vars
            .iter()
            .filter_map(|(k, v)| if v.is_float_like() { Some((k.clone(), *v)) } else { None })
            .collect()
    }

    pub fn float_fn_sorts(&self) -> Cow<'_, BTreeMap<String, SmtSort>> {
        if let Some(pre) = &self.precomputed_float_fns {
            return Cow::Borrowed(pre.as_ref());
        }
        Cow::Owned(
            self.pure_fns
                .iter()
                .filter_map(|(name, f)| {
                    let s = f
                        .ret_ty
                        .as_ref()
                        .and_then(|t| {
                            type_to_smt_sort_enum_with_aliases(t, &self.type_aliases).ok()
                        })?;
                    if s.is_float_like() {
                        Some((name.clone(), s))
                    } else {
                        None
                    }
                })
                .collect(),
        )
    }

    pub fn fn_param_sorts(&self) -> Cow<'_, BTreeMap<String, Vec<SmtSort>>> {
        if let Some(pre) = &self.precomputed_fn_param_sorts {
            return Cow::Borrowed(pre.as_ref());
        }
        Cow::Owned(fn_param_sorts_from_map_with_aliases(
            &self.pure_fns,
            &self.type_aliases,
        ))
    }

    pub fn real_var_set(&self) -> BTreeSet<String> {
        self.vars
            .iter()
            .filter_map(|(k, v)| if v.is_float_like() { Some(k.clone()) } else { None })
            .collect()
    }

    pub fn real_fn_set(&self) -> BTreeSet<String> {
        self.float_fn_sorts().keys().cloned().collect()
    }

    fn is_builtin_smt_fn(fname: &str) -> bool {
        matches!(
            fname,
            "len"
                | "is_finite"
                | "__smt_bind_eq"
                | "__smt_const_array"
                | "__smt_store"
                | "__smt_list_get"
                | "Some"
                | "Ok"
                | "Err"
                | "set_contains"
                | "set_insert"
                | "set_remove"
                | "map_get"
                | "map_contains"
        )
    }

    fn find_undefined_callee(&self, expr: &Expr) -> Option<String> {
        match &expr.kind {
            ExprKind::Call { callee, args } => {
                if let ExprKind::Ident(fname) = &callee.kind {
                    if !Self::is_builtin_smt_fn(fname) && !self.pure_fns.contains_key(fname) {
                        return Some(fname.clone());
                    }
                }
                for a in args {
                    if let Some(missing) = self.find_undefined_callee(&a.value) {
                        return Some(missing);
                    }
                }
                None
            }
            ExprKind::Binary { left, right, .. } => self
                .find_undefined_callee(left)
                .or_else(|| self.find_undefined_callee(right)),
            ExprKind::Unary { expr: inner, .. }
            | ExprKind::Cast { expr: inner, .. }
            | ExprKind::Old(inner) => self.find_undefined_callee(inner),
            ExprKind::Field { target, .. } => self.find_undefined_callee(target),
            ExprKind::Index { target, index } => self
                .find_undefined_callee(target)
                .or_else(|| self.find_undefined_callee(index)),
            ExprKind::If {
                cond,
                then_block,
                else_branch,
            } => self
                .find_undefined_callee(cond)
                .or_else(|| self.find_undefined_callee_block(then_block))
                .or_else(|| {
                    else_branch
                        .as_deref()
                        .and_then(|e| self.find_undefined_callee(e))
                }),
            ExprKind::Match { scrutinee, arms } => self
                .find_undefined_callee(scrutinee)
                .or_else(|| {
                    arms.iter().find_map(|a| {
                        a.guard
                            .as_ref()
                            .and_then(|g| self.find_undefined_callee(g))
                            .or_else(|| self.find_undefined_callee(&a.body))
                    })
                }),
            ExprKind::Block(b) => self.find_undefined_callee_block(b),
            ExprKind::Quantifier { lo, hi, body, .. } => self
                .find_undefined_callee(lo)
                .or_else(|| self.find_undefined_callee(hi))
                .or_else(|| self.find_undefined_callee(body)),
            _ => None,
        }
    }

    fn find_undefined_callee_block(&self, blk: &Block) -> Option<String> {
        for s in &blk.stmts {
            match s {
                Stmt::Let { value, .. } => {
                    if let Some(m) = self.find_undefined_callee(value) {
                        return Some(m);
                    }
                }
                Stmt::Return { value: Some(e), .. } => {
                    if let Some(m) = self.find_undefined_callee(e) {
                        return Some(m);
                    }
                }
                Stmt::Expr { expr, .. } => {
                    if let Some(m) = self.find_undefined_callee(expr) {
                        return Some(m);
                    }
                }
                _ => {}
            }
        }
        blk.tail
            .as_deref()
            .and_then(|e| self.find_undefined_callee(e))
    }

    fn guess_expr_smt_sort(
        &self,
        expr: &Expr,
        subst: &BTreeMap<String, String>,
        local_sorts: &BTreeMap<String, SmtSort>,
    ) -> Option<SmtSort> {
        match &expr.kind {
            ExprKind::Int(_) => Some(SmtSort::Int),
            ExprKind::Float(_) => Some(SmtSort::Float64),
            ExprKind::Bool(_) => Some(SmtSort::Bool),
            ExprKind::Ident(v) => {
                if let Some(s) = local_sorts.get(v) {
                    return Some(*s);
                }
                let mapped = subst.get(v).unwrap_or(v);
                local_sorts
                    .get(mapped)
                    .or_else(|| self.vars.get(mapped))
                    .or_else(|| self.vars.get(v))
                    .copied()
            }
            ExprKind::Field { target, field } => {
                if let Some((key, _)) = resolve_smt_field_path(
                    &Expr {
                        kind: ExprKind::Field {
                            target: target.clone(),
                            field: field.clone(),
                        },
                        span: expr.span,
                    },
                    subst,
                ) {
                    if let Some(s) = local_sorts.get(&key).or_else(|| self.vars.get(&key)) {
                        return Some(*s);
                    }
                }
                None
            }
            ExprKind::Cast { ty, .. } => {
                type_to_smt_sort_enum_with_aliases(ty, &self.type_aliases).ok()
            }
            ExprKind::Unary { op: UnOp::Not, .. } => Some(SmtSort::Bool),
            ExprKind::Unary { op: UnOp::Neg, expr: inner } => {
                self.guess_expr_smt_sort(inner, subst, local_sorts)
            }
            ExprKind::Binary { op, left, right } => match op {
                BinOp::Eq
                | BinOp::Ne
                | BinOp::Lt
                | BinOp::Le
                | BinOp::Gt
                | BinOp::Ge
                | BinOp::And
                | BinOp::Or
                | BinOp::Implies => Some(SmtSort::Bool),
                BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div => {
                    let ls = self.guess_expr_smt_sort(left, subst, local_sorts);
                    let rs = self.guess_expr_smt_sort(right, subst, local_sorts);
                    if ls.is_some_and(|s| s.is_float_like()) {
                        ls
                    } else if rs.is_some_and(|s| s.is_float_like()) {
                        rs
                    } else if ls == Some(SmtSort::Int) || rs == Some(SmtSort::Int) {
                        Some(SmtSort::Int)
                    } else {
                        None
                    }
                }
                _ => Some(SmtSort::Int),
            },
            ExprKind::Call { callee, args } => {
                if let ExprKind::Ident(fnm) = &callee.kind {
                    match fnm.as_str() {
                        "int_to_float" => Some(SmtSort::Float64),
                        "float_to_int" | "len" | "popcnt" | "clz" | "ctz"
                        | "wrapping_add" | "wrapping_sub" | "wrapping_mul" => Some(SmtSort::Int),
                        "is_finite" | "float_is_nan" => Some(SmtSort::Bool),
                        _ => self
                            .pure_fns
                            .get(fnm)
                            .and_then(|f| {
                                f.ret_ty
                                    .as_ref()
                                    .and_then(|rt| type_to_smt_sort_enum_with_aliases(rt, &self.type_aliases).ok())
                            })
                            .or_else(|| {
                                let (mangled, _) =
                                    self.resolve_smt_overload(fnm, args, subst, local_sorts, expr.span)?;
                                self.pure_fns.get(&mangled).and_then(|f| {
                                    f.ret_ty
                                        .as_ref()
                                        .and_then(|rt| type_to_smt_sort_enum_with_aliases(rt, &self.type_aliases).ok())
                                })
                            }),
                    }
                } else {
                    None
                }
            }
            ExprKind::If { then_block, else_branch, .. } => then_block
                .tail
                .as_deref()
                .and_then(|e| self.guess_expr_smt_sort(e, subst, local_sorts))
                .or_else(|| {
                    else_branch
                        .as_deref()
                        .and_then(|e| self.guess_expr_smt_sort(e, subst, local_sorts))
                }),
            ExprKind::Block(b) => b
                .tail
                .as_deref()
                .and_then(|e| self.guess_expr_smt_sort(e, subst, local_sorts)),
            _ => None,
        }
    }

    fn resolve_smt_overload(
        &self,
        fname: &str,
        raw_args: &[CallArg],
        subst: &BTreeMap<String, String>,
        local_sorts: &BTreeMap<String, SmtSort>,
        sp: Span,
    ) -> Option<(String, Vec<ResolvedCallArg>)> {
        let cands = self.pure_fn_overloads.get(fname)?;
        let mut matched: Option<(String, Vec<ResolvedCallArg>)> = None;
        for mangled in cands {
            let Some(fdecl) = self.pure_fns.get(mangled) else {
                continue;
            };
            let Ok(resolved) = resolve_call_args(&fdecl.params, raw_args, sp) else {
                continue;
            };
            let mut ok = true;
            for (p, r) in fdecl.params.iter().zip(resolved.iter()) {
                if r.is_default {
                    continue;
                }
                let Ok(psort) = type_to_smt_sort_enum_with_aliases(&p.ty, &self.type_aliases) else {
                    ok = false;
                    break;
                };
                if let Some(asort) = self.guess_expr_smt_sort(&r.arg.value, subst, local_sorts) {
                    let compat = (psort == SmtSort::Int && asort == SmtSort::Int)
                        || (psort == SmtSort::Bool && asort == SmtSort::Bool)
                        || (psort.is_float_like() && asort.is_float_like());
                    if !compat {
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                if matched.is_some() {
                    return None;
                }
                matched = Some((mangled.clone(), resolved));
            }
        }
        matched
    }

    pub fn canonicalize_expr_calls_with_subst(
        &self,
        expr: &Expr,
        subst: &BTreeMap<String, String>,
    ) -> Expr {
        let locals = BTreeMap::new();
        self.canonicalize_expr_calls_inner(expr, subst, &locals)
    }

    fn canonicalize_expr_calls_inner(
        &self,
        expr: &Expr,
        subst: &BTreeMap<String, String>,
        local_sorts: &BTreeMap<String, SmtSort>,
    ) -> Expr {
        let sp = expr.span;
        let kind = match &expr.kind {
            ExprKind::Call { callee, args } => {
                let mut nc = self.canonicalize_expr_calls_inner(callee, subst, local_sorts);
                let raw_args: Vec<CallArg> = args
                    .iter()
                    .map(|a| CallArg {
                        name: a.name.clone(),
                        value: self.canonicalize_expr_calls_inner(&a.value, subst, local_sorts),
                    })
                    .collect();
                let final_args = if let ExprKind::Ident(fname) = nc.kind.clone() {
                    if let Some(fdecl) = self.pure_fns.get(&fname) {
                        if let Ok(resolved) = resolve_call_args(&fdecl.params, &raw_args, sp) {
                            resolved
                                .into_iter()
                                .map(|r| CallArg {
                                    name: None,
                                    value: self.canonicalize_expr_calls_inner(&r.arg.value, subst, local_sorts),
                                })
                                .collect()
                        } else {
                            raw_args
                        }
                    } else if let Some((mangled, resolved)) =
                        self.resolve_smt_overload(&fname, &raw_args, subst, local_sorts, sp)
                    {
                        nc = Expr {
                            kind: ExprKind::Ident(mangled),
                            span: nc.span,
                        };
                        resolved
                            .into_iter()
                            .map(|r| CallArg {
                                name: None,
                                value: self.canonicalize_expr_calls_inner(&r.arg.value, subst, local_sorts),
                            })
                            .collect()
                    } else {
                        raw_args
                    }
                } else {
                    raw_args
                };
                ExprKind::Call {
                    callee: Box::new(nc),
                    args: final_args,
                }
            }
            ExprKind::Binary { op, left, right } => ExprKind::Binary {
                op: *op,
                left: Box::new(self.canonicalize_expr_calls_inner(left, subst, local_sorts)),
                right: Box::new(self.canonicalize_expr_calls_inner(right, subst, local_sorts)),
            },
            ExprKind::Unary { op, expr: inner } => ExprKind::Unary {
                op: *op,
                expr: Box::new(self.canonicalize_expr_calls_inner(inner, subst, local_sorts)),
            },
            ExprKind::Cast { expr: inner, ty } => ExprKind::Cast {
                expr: Box::new(self.canonicalize_expr_calls_inner(inner, subst, local_sorts)),
                ty: ty.clone(),
            },
            ExprKind::Old(inner) => {
                ExprKind::Old(Box::new(self.canonicalize_expr_calls_inner(inner, subst, local_sorts)))
            }
            ExprKind::Field { target, field } => ExprKind::Field {
                target: Box::new(self.canonicalize_expr_calls_inner(target, subst, local_sorts)),
                field: field.clone(),
            },
            ExprKind::Index { target, index } => ExprKind::Index {
                target: Box::new(self.canonicalize_expr_calls_inner(target, subst, local_sorts)),
                index: Box::new(self.canonicalize_expr_calls_inner(index, subst, local_sorts)),
            },
            ExprKind::If { cond, then_block, else_branch } => ExprKind::If {
                cond: Box::new(self.canonicalize_expr_calls_inner(cond, subst, local_sorts)),
                then_block: self.canonicalize_block_calls_inner(then_block, subst, local_sorts),
                else_branch: else_branch
                    .as_deref()
                    .map(|e| Box::new(self.canonicalize_expr_calls_inner(e, subst, local_sorts))),
            },
            ExprKind::Match { scrutinee, arms } => ExprKind::Match {
                scrutinee: Box::new(self.canonicalize_expr_calls_inner(scrutinee, subst, local_sorts)),
                arms: arms
                    .iter()
                    .map(|a| MatchArm {
                        patterns: a.patterns.clone(),
                        guard: a
                            .guard
                            .as_ref()
                            .map(|g| self.canonicalize_expr_calls_inner(g, subst, local_sorts)),
                        body: self.canonicalize_expr_calls_inner(&a.body, subst, local_sorts),
                        span: a.span,
                    })
                    .collect(),
            },
            ExprKind::Block(blk) => {
                ExprKind::Block(self.canonicalize_block_calls_inner(blk, subst, local_sorts))
            }
            ExprKind::Quantifier { is_forall, var, lo, hi, body } => {
                let mut q_locals = local_sorts.clone();
                q_locals.insert(var.clone(), SmtSort::Int);
                ExprKind::Quantifier {
                    is_forall: *is_forall,
                    var: var.clone(),
                    lo: Box::new(self.canonicalize_expr_calls_inner(lo, subst, local_sorts)),
                    hi: Box::new(self.canonicalize_expr_calls_inner(hi, subst, local_sorts)),
                    body: Box::new(self.canonicalize_expr_calls_inner(body, subst, &q_locals)),
                }
            }
            other => other.clone(),
        };
        Expr { kind, span: sp }
    }

    pub fn canonicalize_block_calls_with_subst(
        &self,
        blk: &Block,
        subst: &BTreeMap<String, String>,
    ) -> Block {
        let locals = BTreeMap::new();
        self.canonicalize_block_calls_inner(blk, subst, &locals)
    }

    fn canonicalize_block_calls_inner(
        &self,
        blk: &Block,
        subst: &BTreeMap<String, String>,
        outer_locals: &BTreeMap<String, SmtSort>,
    ) -> Block {
        let mut locals = outer_locals.clone();
        let mut stmts = Vec::with_capacity(blk.stmts.len());
        for s in &blk.stmts {
            match s {
                Stmt::Let { name, ty, value, is_mut, span } => {
                    let cval = self.canonicalize_expr_calls_inner(value, subst, &locals);
                    let lsort = ty
                        .as_ref()
                        .and_then(|t| type_to_smt_sort_enum_with_aliases(t, &self.type_aliases).ok())
                        .or_else(|| self.guess_expr_smt_sort(&cval, subst, &locals));
                    if let Some(sr) = lsort {
                        locals.insert(name.clone(), sr);
                    }
                    stmts.push(Stmt::Let {
                        name: name.clone(),
                        ty: ty.clone(),
                        value: cval,
                        is_mut: *is_mut,
                        span: *span,
                    });
                }
                Stmt::Return { value, span } => stmts.push(Stmt::Return {
                    value: value
                        .as_ref()
                        .map(|v| self.canonicalize_expr_calls_inner(v, subst, &locals)),
                    span: *span,
                }),
                Stmt::Expr { expr, is_discard, span } => stmts.push(Stmt::Expr {
                    expr: self.canonicalize_expr_calls_inner(expr, subst, &locals),
                    is_discard: *is_discard,
                    span: *span,
                }),
                Stmt::Assert { cond, span } => stmts.push(Stmt::Assert {
                    cond: self.canonicalize_expr_calls_inner(cond, subst, &locals),
                    span: *span,
                }),
                other => stmts.push(other.clone()),
            }
        }
        Block {
            stmts,
            tail: blk
                .tail
                .as_deref()
                .map(|t| Box::new(self.canonicalize_expr_calls_inner(t, subst, &locals))),
            span: blk.span,
        }
    }

    pub fn encode_expr(
        &self,
        expr: &Expr,
        subst: &BTreeMap<String, String>,
    ) -> Result<String, String> {
        self.encode_expr_with_default_fp(expr, subst, None)
    }

    pub fn encode_expr_with_default_fp(
        &self,
        expr: &Expr,
        subst: &BTreeMap<String, String>,
        default_fp: Option<SmtSort>,
    ) -> Result<String, String> {
        let canon_expr = self.canonicalize_expr_calls_with_subst(expr, subst);
        let expr = &canon_expr;
        if let Some(missing) = self.find_undefined_callee(expr) {
            return Err(format!(
                "expression references function `{}` which has no SMT definition",
                missing
            ));
        }
        let fvars = self.float_var_sorts();
        let ffns = self.float_fn_sorts();
        let fparams = self.fn_param_sorts();
        let eff_default = default_fp.or_else(|| {
            if self.vars.values().any(|s| *s == SmtSort::Real)
                && !self.vars.values().any(|s| s.is_fp())
            {
                None
            } else {
                Some(SmtSort::Float64)
            }
        });
        let eff_subst_owned;
        let eff_subst = if !subst.contains_key("self")
            && self.vars.keys().any(|k| k.starts_with("self."))
        {
            let mut s = subst.clone();
            s.insert("self".into(), "self".into());
            eff_subst_owned = s;
            &eff_subst_owned
        } else {
            subst
        };
        encode_expr_with_float_env_and_aliases(
            expr,
            eff_subst,
            &fvars,
            &ffns,
            &fparams,
            &self.type_aliases,
            eff_default,
        )
    }

    pub fn encode_block(
        &self,
        blk: &Block,
        subst: &BTreeMap<String, String>,
    ) -> Result<String, String> {
        self.encode_block_with_default_fp(blk, subst, None)
    }

    pub fn encode_block_with_default_fp(
        &self,
        blk: &Block,
        subst: &BTreeMap<String, String>,
        default_fp: Option<SmtSort>,
    ) -> Result<String, String> {
        let canon_blk = self.canonicalize_block_calls_with_subst(blk, subst);
        let blk = &canon_blk;
        if let Some(missing) = self.find_undefined_callee_block(blk) {
            return Err(format!(
                "block references function `{}` which has no SMT definition",
                missing
            ));
        }
        let fvars = self.float_var_sorts();
        let ffns = self.float_fn_sorts();
        let fparams = self.fn_param_sorts();
        let eff_default = default_fp.or_else(|| {
            if self.vars.values().any(|s| *s == SmtSort::Real)
                && !self.vars.values().any(|s| s.is_fp())
            {
                None
            } else {
                Some(SmtSort::Float64)
            }
        });
        let eff_subst_owned;
        let eff_subst = if !subst.contains_key("self")
            && self.vars.keys().any(|k| k.starts_with("self."))
        {
            let mut s = subst.clone();
            s.insert("self".into(), "self".into());
            eff_subst_owned = s;
            &eff_subst_owned
        } else {
            subst
        };
        encode_block_with_float_env_and_aliases(
            blk,
            eff_subst,
            &fvars,
            &ffns,
            &fparams,
            &self.type_aliases,
            eff_default,
        )
    }

    /// Adds a structural assignment binding `(= <lhs> <rhs>)` — ALWAYS safe for IEEE-754 `NaN`/`-0.0`!
    pub fn add_binding_eq(
        &mut self,
        lhs: &str,
        rhs: &Expr,
        subst: &BTreeMap<String, String>,
    ) -> Result<(), String> {
        if !self.is_expr_declared(rhs, subst) {
            return Err("binding references non-SMT variable".into());
        }
        let lhs_sort = self.vars.get(lhs).copied();
        let default_fp = lhs_sort
            .filter(|s| s.is_float_like())
            .or(Some(SmtSort::Float64));
        let rhs_s = self.encode_expr_with_default_fp(rhs, subst, default_fp)?;
        let fvars = self.float_var_sorts();
        let ffns = self.float_fn_sorts();
        let eff_subst_owned;
        let eff_subst = if !subst.contains_key("self")
            && self.vars.keys().any(|k| k.starts_with("self."))
        {
            let mut s = subst.clone();
            s.insert("self".into(), "self".into());
            eff_subst_owned = s;
            &eff_subst_owned
        } else {
            subst
        };
        let rhs_sort =
            expr_float_sort_with_aliases(rhs, eff_subst, &fvars, &ffns, &self.type_aliases, default_fp);
        let rhs_coerced = match lhs_sort {
            Some(target) if target.is_float_like() => coerce_to_float_sort(rhs_s, rhs_sort, target),
            _ => rhs_s,
        };
        self.premises
            .push(format!("(= {} {})", smt_ident(lhs), rhs_coerced));
        Ok(())
    }

    pub fn is_expr_declared(&self, expr: &Expr, subst: &BTreeMap<String, String>) -> bool {
        let mut bound = BTreeSet::new();
        self.expr_vars_declared(expr, subst, &mut bound)
    }

    pub fn is_block_declared(&self, blk: &Block, subst: &BTreeMap<String, String>) -> bool {
        let mut bound = BTreeSet::new();
        self.block_vars_declared(blk, subst, &mut bound)
    }

    fn block_vars_declared(
        &self,
        blk: &Block,
        subst: &BTreeMap<String, String>,
        bound: &mut BTreeSet<String>,
    ) -> bool {
        let mut newly_bound = Vec::new();
        let mut ok = true;
        for s in &blk.stmts {
            match s {
                Stmt::Let { name, value, .. } => {
                    if !self.expr_vars_declared(value, subst, bound) {
                        ok = false;
                        break;
                    }
                    if bound.insert(name.clone()) {
                        newly_bound.push(name.clone());
                    }
                }
                Stmt::Return { value: Some(e), .. } => {
                    if !self.expr_vars_declared(e, subst, bound) {
                        ok = false;
                    }
                    break;
                }
                Stmt::Expr { expr, .. } => {
                    if !self.expr_vars_declared(expr, subst, bound) {
                        ok = false;
                        break;
                    }
                }
                _ => {
                    ok = false;
                    break;
                }
            }
        }
        if ok {
            if let Some(tail) = &blk.tail {
                ok = self.expr_vars_declared(tail, subst, bound);
            }
        }
        for name in newly_bound {
            bound.remove(&name);
        }
        ok
    }

    pub fn add_premise_expr(&mut self, expr: &Expr, subst: &BTreeMap<String, String>) -> Result<(), String> {
        if !self.is_expr_declared(expr, subst) {
            return Err("premise references non-SMT variable".into());
        }
        let s = self.encode_expr(expr, subst)?;
        self.premises.push(s);
        Ok(())
    }

    fn expr_vars_declared(
        &self,
        expr: &Expr,
        subst: &BTreeMap<String, String>,
        bound: &mut BTreeSet<String>,
    ) -> bool {
        match &expr.kind {
            ExprKind::Int(_) | ExprKind::Float(_) | ExprKind::Bool(_) => true,
            ExprKind::Ident(s) => {
                if s == "None"
                    || bound.contains(s)
                    || s.starts_with("__len__")
                    || s.starts_with("__arr__")
                    || s.starts_with("__set__")
                    || s.starts_with("old__")
                {
                    return true;
                }
                if let Some(rep) = subst.get(s) {
                    return rep.starts_with('(')
                        || bound.contains(rep)
                        || rep.starts_with("__len__")
                        || rep.starts_with("__arr__")
                        || self.vars.contains_key(rep);
                }
                self.vars.contains_key(s)
            }
            ExprKind::Old(inner) => match &inner.kind {
                ExprKind::Ident(s) => self.vars.contains_key(&format!("old__{}", s)),
                ExprKind::Field { target, field } => {
                    matches!(&target.kind, ExprKind::Ident(b) if self.vars.contains_key(&format!("old__{}__{}", b, field)))
                }
                _ => false,
            },
            ExprKind::Field { target, field } => {
                if let ExprKind::Ident(base) = &target.kind {
                    let full = format!("{}.{}", base, field);
                    if subst.contains_key(&full) || self.vars.contains_key(&full) {
                        return true;
                    }
                    if base == "self" {
                        if let Some(prefix) = subst.get("self") {
                            return self.vars.contains_key(&format!("{}.{}", prefix, field));
                        }
                        return self.vars.contains_key(field);
                    }
                    if let Some(prefix) = subst.get(base) {
                        if !prefix.starts_with('(') {
                            let resolved = format!("{}.{}", prefix, field);
                            return subst.contains_key(&resolved)
                                || self.vars.contains_key(&resolved);
                        }
                    }
                    return false;
                }
                if let Some((full, is_raw)) = resolve_smt_field_path(
                    &Expr {
                        kind: ExprKind::Field {
                            target: target.clone(),
                            field: field.clone(),
                        },
                        span: expr.span,
                    },
                    subst,
                ) {
                    if is_raw || subst.contains_key(&full) || self.vars.contains_key(&full) {
                        return true;
                    }
                }
                false
            }
            ExprKind::Index { target, index } => {
                let target_ok = matches!(&target.kind, ExprKind::Ident(_))
                    || matches!(&target.kind, ExprKind::Field { target: obj, .. } if matches!(&obj.kind, ExprKind::Ident(_)));
                target_ok && self.expr_vars_declared(index, subst, bound)
            }
            ExprKind::Unary { expr: inner, .. } | ExprKind::Cast { expr: inner, .. } => {
                self.expr_vars_declared(inner, subst, bound)
            }
            ExprKind::Binary { left, right, .. } => {
                self.expr_vars_declared(left, subst, bound)
                    && self.expr_vars_declared(right, subst, bound)
            }
            ExprKind::Quantifier { var, lo, hi, body, .. } => {
                if !self.expr_vars_declared(lo, subst, bound)
                    || !self.expr_vars_declared(hi, subst, bound)
                {
                    return false;
                }
                let newly_inserted = bound.insert(var.clone());
                let ok = self.expr_vars_declared(body, subst, bound);
                if newly_inserted {
                    bound.remove(var);
                }
                ok
            }
            ExprKind::Call { callee, args } => {
                if let ExprKind::Ident(fname) = &callee.kind {
                    if fname == "len"
                        && args.len() == 1
                        && matches!(
                            &args[0].value.kind,
                            ExprKind::Ident(_)
                                | ExprKind::List(_)
                                | ExprKind::Str(_)
                                | ExprKind::Field { .. }
                        )
                    {
                        return true;
                    }
                    if matches!(
                        fname.as_str(),
                        "is_finite"
                            | "__smt_bind_eq"
                            | "__smt_const_array"
                            | "__smt_store"
                            | "__smt_list_get"
                            | "Some"
                            | "Ok"
                            | "Err"
                            | "set_contains"
                            | "set_insert"
                            | "set_remove"
                            | "map_get"
                            | "map_contains"
                    ) || self.pure_fns.contains_key(fname)
                        || self.pure_fn_overloads.contains_key(fname)
                    {
                        return args
                            .iter()
                            .all(|a| self.expr_vars_declared(&a.value, subst, bound));
                    }
                }
                false
            }
            ExprKind::If { cond, then_block, else_branch } => {
                self.expr_vars_declared(cond, subst, bound)
                    && self.block_vars_declared(then_block, subst, bound)
                    && else_branch.as_deref().is_none_or(|e| self.expr_vars_declared(e, subst, bound))
            }
            ExprKind::Block(blk) => self.block_vars_declared(blk, subst, bound),
            _ => false,
        }
    }

    pub fn set_goal_expr(&mut self, expr: &Expr, subst: &BTreeMap<String, String>) -> Result<(), String> {
        let canon = self.canonicalize_expr_calls_with_subst(expr, subst);
        if let Some(missing) = self.find_undefined_callee(&canon) {
            return Err(format!(
                "goal references function `{}` which has no SMT definition",
                missing
            ));
        }
        self.goal = self.encode_expr(&canon, subst)?;
        Ok(())
    }

    pub fn render_smtlib(&self) -> Result<String, String> {
        let mut out = String::new();
        out.push_str("(set-logic ALL)\n");
        let goal_uses_fp = self.uses_ieee_fp()
            && Self::smt_expr_uses_fp(&self.goal, &self.collect_fp_symbols());
        let eff_rlimit = if goal_uses_fp {
            self.rlimit.max(5_000_000)
        } else {
            self.rlimit
        };
        out.push_str(&format!("(set-option :rlimit {})\n", eff_rlimit));
        out.push_str("(set-option :smt.random_seed 42)\n");

        // Topologically emit ONLY pure functions referenced by premises or goal;
        // recursive pure functions get sound bounded fuel unrolling (k=4).
        let query_tokens = self.collect_query_tokens();
        let ref_pure_fns = self.referenced_pure_fns_from_tokens(&query_tokens);
        if !ref_pure_fns.is_empty() {
            let subset: BTreeMap<String, FnDecl> = ref_pure_fns
                .iter()
                .filter_map(|n| self.pure_fns.get(n).map(|f| (n.clone(), f.clone())))
                .collect();
            let ordered = order_pure_fns(&subset);
            let float_fns = self.float_fn_sorts();
            let fn_param_sorts = self.fn_param_sorts();
            let mut emitted = BTreeSet::new();
            for f in ordered {
                let mut deps = Vec::new();
                collect_calls_in_block(&f.body, &mut deps);
                let is_rec = deps.iter().any(|d| d == &f.name);
                let other_deps_ready = deps.iter().all(|d| d == &f.name || emitted.contains(d));
                if !other_deps_ready {
                    continue;
                }
                if !is_rec {
                    if let Ok(def) = encode_pure_fn_with_aliases(
                        &f,
                        &float_fns,
                        &fn_param_sorts,
                        &self.type_aliases,
                    ) {
                        out.push_str(&def);
                        out.push('\n');
                        emitted.insert(f.name.clone());
                    }
                } else if let Ok(defs) = encode_recursive_pure_fn_with_aliases(
                    &f,
                    4,
                    &float_fns,
                    &fn_param_sorts,
                    &self.type_aliases,
                ) {
                    out.push_str(&defs);
                    out.push('\n');
                    emitted.insert(f.name.clone());
                }
            }
        }

        // Auto-declare non-negative `__len__*`, `(Array Int Int)` `__arr__*`, `(Array Int Bool)` `__set__*`,
        // and algebraic datatypes (`TautOptionInt`, `TautResultInt`) when referenced in premises or goal.
        let mut auto_len_vars = BTreeSet::new();
        let mut auto_arr_vars = BTreeSet::new();
        let mut auto_set_vars = BTreeSet::new();
        let mut uses_opt_adt = self.vars.values().any(|s| *s == SmtSort::OptionInt);
        let mut uses_res_adt = self.vars.values().any(|s| *s == SmtSort::ResultInt);
        for s in self.premises.iter().chain(std::iter::once(&self.goal)) {
            collect_prefixed_symbols(s, "__len__", &mut auto_len_vars);
            collect_prefixed_symbols(s, "__arr__", &mut auto_arr_vars);
            collect_prefixed_symbols(s, "__set__", &mut auto_set_vars);
            if s.contains("TN_Some") || s.contains("TN_None") || s.contains("TautOptionInt") {
                uses_opt_adt = true;
            }
            if s.contains("TN_Ok") || s.contains("TN_Err") || s.contains("TautResultInt") {
                uses_res_adt = true;
            }
        }
        if uses_opt_adt {
            out.push_str(
                "(declare-datatypes ((TautOptionInt 0)) (((TN_None) (TN_Some (tn_some_val Int)))))\n",
            );
        }
        if uses_res_adt {
            out.push_str(
                "(declare-datatypes ((TautResultInt 0)) (((TN_Ok (tn_ok_val Int)) (TN_Err (tn_err_val Int)))))\n",
            );
        }
        let mut all_vars = self.vars.clone();
        for lv in &auto_len_vars {
            all_vars.entry(lv.clone()).or_insert(SmtSort::Int);
        }
        for av in &auto_arr_vars {
            all_vars.entry(av.clone()).or_insert(SmtSort::IntArray);
        }
        for sv in &auto_set_vars {
            all_vars.entry(sv.clone()).or_insert(SmtSort::IntSet);
        }

        let mut emitted_consts: BTreeSet<String> = BTreeSet::new();
        for (name, sort) in &all_vars {
            let sym = smt_ident(name);
            if sort.is_fp() && !query_tokens.contains(&sym) {
                continue;
            }
            if emitted_consts.insert(sym.clone()) {
                out.push_str(&format!("(declare-const {} {})\n", sym, sort.as_str()));
            }
        }
        for lv in &auto_len_vars {
            out.push_str(&format!("(assert (>= {} 0))\n", smt_ident(lv)));
        }
        for p in &self.premises {
            out.push_str(&format!("(assert {})\n", p));
        }
        out.push_str(&format!("(assert (not {}))\n", self.goal));
        out.push_str("(check-sat)\n");
        Ok(out)
    }

    fn is_coi_symbol(tok: &str) -> bool {
        if tok.is_empty()
            || tok
                .bytes()
                .all(|b| b.is_ascii_digit() || b == b'.' || b == b'-')
        {
            return false;
        }
        !matches!(
            tok,
            "and"
                | "or"
                | "not"
                | "xor"
                | "=>"
                | "="
                | "<"
                | "<="
                | ">"
                | ">="
                | "+"
                | "-"
                | "*"
                | "/"
                | "div"
                | "mod"
                | "abs"
                | "ite"
                | "let"
                | "forall"
                | "exists"
                | "true"
                | "false"
                | "Int"
                | "Bool"
                | "Real"
                | "Array"
                | "Float64"
                | "Float32"
                | "RoundingMode"
                | "RNE"
                | "RNA"
                | "RTP"
                | "RTN"
                | "RTZ"
                | "select"
                | "store"
                | "const"
                | "as"
                | "_"
                | "to_real"
                | "to_int"
                | "to_fp"
                | "fp"
                | "fp.add"
                | "fp.sub"
                | "fp.mul"
                | "fp.div"
                | "fp.neg"
                | "fp.abs"
                | "fp.sqrt"
                | "fp.lt"
                | "fp.leq"
                | "fp.gt"
                | "fp.geq"
                | "fp.eq"
                | "fp.isNaN"
                | "fp.isInfinite"
                | "fp.isNormal"
                | "fp.isSubnormal"
                | "fp.isZero"
                | "fp.isPositive"
                | "fp.isNegative"
                | "distinct"
                | "TautSome"
                | "TautNone"
                | "TautOk"
                | "TautErr"
                | "taut_some_val"
                | "taut_ok_val"
                | "taut_err_val"
        )
    }

    fn collect_fp_symbols(&self) -> BTreeSet<String> {
        let mut fp_syms = BTreeSet::new();
        for (name, sort) in &self.vars {
            if sort.is_fp() {
                fp_syms.insert(smt_ident(name));
            }
        }
        for (name, sort) in self.float_fn_sorts().iter() {
            if sort.is_fp() {
                fp_syms.insert(smt_ident(name));
            }
        }
        fp_syms
    }

    fn smt_expr_uses_fp(s: &str, fp_syms: &BTreeSet<String>) -> bool {
        if s.contains("(fp ") || s.contains("fp.") || s.contains("to_fp") || s.contains("abs_f") {
            return true;
        }
        if fp_syms.is_empty() {
            return false;
        }
        let mut toks = BTreeSet::new();
        collect_smt_tokens(s, &mut toks);
        toks.iter().any(|t| fp_syms.contains(t))
    }

    /// Computes the transitive Cone-of-Influence (COI) subset of `self.premises` reachable from
    /// `self.goal` via shared SMT symbols. When `drop_fp` is true, IEEE-754 floating-point
    /// premises are excluded so pure-integer/boolean goals discharge in `QF_LIA`/`QF_NIA` instead
    /// of `(set-logic ALL)` with FP bit-blasting.
    ///
    /// Soundness: every returned premise is an exact member of `self.premises` (`Γ' ⊆ Γ`), so by
    /// monotonicity of classical logic `UNSAT(Γ' ∧ ¬φ) ⟹ UNSAT(Γ ∧ ¬φ)`. If the sliced query
    /// does not return `Proved`, `solve()` falls back to the full `self.premises`.
    fn cone_of_influence_premises(
        &self,
        drop_fp: bool,
        fp_syms: &BTreeSet<String>,
    ) -> Vec<String> {
        let mut relevant = BTreeSet::new();
        let mut goal_toks = BTreeSet::new();
        collect_smt_tokens(&self.goal, &mut goal_toks);
        for t in goal_toks {
            if Self::is_coi_symbol(&t) {
                relevant.insert(t);
            }
        }
        if relevant.is_empty() {
            return Vec::new();
        }
        let mut cand_toks: Vec<Option<Vec<String>>> = Vec::with_capacity(self.premises.len());
        for p in &self.premises {
            if drop_fp && Self::smt_expr_uses_fp(p, fp_syms) {
                cand_toks.push(None);
                continue;
            }
            let mut toks = BTreeSet::new();
            collect_smt_tokens(p, &mut toks);
            let syms: Vec<String> = toks.into_iter().filter(|t| Self::is_coi_symbol(t)).collect();
            cand_toks.push(Some(syms));
        }
        let mut included = vec![false; self.premises.len()];
        loop {
            let mut changed = false;
            for (i, syms_opt) in cand_toks.iter().enumerate() {
                if included[i] {
                    continue;
                }
                let Some(syms) = syms_opt else { continue };
                if syms.iter().any(|t| relevant.contains(t)) {
                    included[i] = true;
                    for t in syms {
                        relevant.insert(t.clone());
                    }
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        self.premises
            .iter()
            .enumerate()
            .filter_map(|(i, p)| if included[i] { Some(p.clone()) } else { None })
            .collect()
    }

    /// Execute Z3 with Sound Monotonicity Cone-of-Influence fast path, Canonical SHA-256 VC
    /// caching (memory + `.taut-cache/vc_cache_v1.json`), and strict Fail-Closed semantics.
    pub fn solve(&self) -> SmtOutcome {
        // Sound Monotonicity COI + Non-FP Fast Path:
        // If `Γ' ⊆ Γ` already proves `φ` (`UNSAT(Γ' ∧ ¬φ)`), then `Γ ⊢ φ` holds mathematically!
        // Prevents unrelated IEEE-754 float premises or distant loop assertions from forcing
        // `(set-logic ALL)` + `rlimit 5_000_000` FP bit-blasting on pure integer VCs.
        if self.premises.len() > 2 {
            let uses_fp = self.uses_ieee_fp();
            let fp_syms = if uses_fp {
                self.collect_fp_symbols()
            } else {
                BTreeSet::new()
            };
            let goal_uses_fp = uses_fp && Self::smt_expr_uses_fp(&self.goal, &fp_syms);
            let drop_fp = uses_fp && !goal_uses_fp;
            if drop_fp || self.premises.len() >= 8 {
                let coi = self.cone_of_influence_premises(drop_fp, &fp_syms);
                if coi.len() < self.premises.len() {
                    let mut fast_q = self.clone();
                    fast_q.premises = coi;
                    if fast_q.solve_rendered() == SmtOutcome::Proved {
                        return SmtOutcome::Proved;
                    }
                }
            }
        }
        self.solve_rendered()
    }

    fn solve_rendered(&self) -> SmtOutcome {
        let script = match self.render_smtlib() {
            Ok(s) => s,
            Err(e) => return SmtOutcome::Unknown(format!("SMT encoding unsupported: {}", e)),
        };

        let mut hasher = Sha256::new();
        hasher.update(script.as_bytes());
        let hash = format!("{:x}", hasher.finalize());

        if let Some(hit) = cache().lock().unwrap().get(&hash).cloned() {
            if hit == SmtOutcome::Proved {
                maybe_record_proved_cert(&hash, &script);
            }
            return hit;
        }

        let mut outcome = run_z3(&script, &self.vars);
        // Older Z3 versions can exhaust their nonlinear budget on products of
        // provably equal tensor dimensions. Use the same tactic as MIR.
        if matches!(outcome, SmtOutcome::Unknown(_)) && script.contains("(* ")
            && let Some(retry) = simplified_z3_check(&script) {
            outcome = run_z3(&retry, &self.vars);
        }
        if outcome == SmtOutcome::Proved {
            maybe_record_proved_cert(&hash, &script);
        }
        // Cache definite answers (Proved / Counterexample) AND deterministic Z3 solver-limit
        // unknowns (`z3 returned \`unknown\` (Fail-Closed)` for a fixed `:rlimit` & `:smt.random_seed`),
        // while NEVER caching transient/environment errors (missing `z3`, spawn failure, EOF, syntax error)!
        let is_deterministic_unknown = matches!(
            &outcome,
            SmtOutcome::Unknown(msg) if msg == "z3 returned `unknown` (Fail-Closed)"
        );
        if matches!(outcome, SmtOutcome::Proved | SmtOutcome::Counterexample(_))
            || is_deterministic_unknown
        {
            insert_vc_cache(hash, outcome.clone());
        }
        outcome
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn collect_z3_errors<'a>(lines: impl IntoIterator<Item = &'a str>) -> Vec<String> {
    lines
        .into_iter()
        .map(str::trim)
        .filter(|l| l.starts_with("(error") || l.contains("(error "))
        .map(ToString::to_string)
        .collect()
}

#[cfg(not(target_arch = "wasm32"))]
struct PersistentZ3 {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

#[cfg(not(target_arch = "wasm32"))]
impl PersistentZ3 {
    fn spawn() -> Result<Self, String> {
        let mut child = Command::new("z3")
            .args(["-in", "-smt2"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("failed to launch persistent z3: {}", e))?;
        let stdin = child.stdin.take().ok_or_else(|| "missing z3 stdin".to_string())?;
        let stdout = BufReader::new(child.stdout.take().ok_or_else(|| "missing z3 stdout".to_string())?);
        Ok(Self { child, stdin, stdout })
    }

    fn query(&mut self, script: &str, vars: &BTreeMap<String, SmtSort>) -> Result<SmtOutcome, String> {
        // Strip trailing `(get-model)` so UNSAT queries finish in 1 roundtrip with zero model overhead!
        let core_script = script.trim_end().trim_end_matches("(get-model)").trim_end();
        writeln!(self.stdin, "(reset)").map_err(|e| e.to_string())?;
        self.stdin.write_all(core_script.as_bytes()).map_err(|e| e.to_string())?;
        writeln!(self.stdin, "\n(echo \"__TAUT_Z3_STATUS_END__\")").map_err(|e| e.to_string())?;
        self.stdin.flush().map_err(|e| e.to_string())?;

        let mut status_lines = Vec::new();
        let mut line = String::new();
        loop {
            line.clear();
            let n = self.stdout.read_line(&mut line).map_err(|e| e.to_string())?;
            if n == 0 {
                return Err("persistent z3 EOF".into());
            }
            let t = line.trim();
            if t == "__TAUT_Z3_STATUS_END__" || t == "\"__TAUT_Z3_STATUS_END__\"" {
                break;
            }
            if !t.is_empty() {
                status_lines.push(t.to_string());
            }
        }
        // Fail-Closed: ANY `(error ...)` emitted by Z3 invalidates subsequent `sat`/`unsat` lines!
        let z3_errors = collect_z3_errors(status_lines.iter().map(String::as_str));
        if !z3_errors.is_empty() {
            return Ok(SmtOutcome::Unknown(format!(
                "z3 solver error (Fail-Closed): {}",
                z3_errors.join("; ")
            )));
        }
        let first = status_lines.last().map(|s| s.as_str()).unwrap_or("");
        match first {
            "unsat" => Ok(SmtOutcome::Proved),
            "sat" => {
                writeln!(self.stdin, "(get-model)\n(echo \"__TAUT_Z3_MODEL_END__\")")
                    .map_err(|e| e.to_string())?;
                self.stdin.flush().map_err(|e| e.to_string())?;
                let mut model_buf = String::new();
                loop {
                    line.clear();
                    let n = self.stdout.read_line(&mut line).map_err(|e| e.to_string())?;
                    if n == 0 {
                        break;
                    }
                    let t = line.trim();
                    if t == "__TAUT_Z3_MODEL_END__" || t == "\"__TAUT_Z3_MODEL_END__\"" {
                        break;
                    }
                    model_buf.push_str(&line);
                }
                let model_errors = collect_z3_errors(model_buf.lines());
                if !model_errors.is_empty() {
                    return Ok(SmtOutcome::Unknown(format!(
                        "z3 model error (Fail-Closed): {}",
                        model_errors.join("; ")
                    )));
                }
                let model = parse_z3_model(&model_buf, vars);
                Ok(SmtOutcome::Counterexample(model))
            }
            other => Ok(SmtOutcome::Unknown(format!("z3 returned `{}` (Fail-Closed)", other))),
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for PersistentZ3 {
    fn drop(&mut self) {
        let _ = writeln!(self.stdin, "(exit)");
        let _ = self.stdin.flush();
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[cfg(not(target_arch = "wasm32"))]
thread_local! {
    static Z3_DAEMON: std::cell::RefCell<Option<PersistentZ3>> = const { std::cell::RefCell::new(None) };
}

#[cfg(target_arch = "wasm32")]
fn run_z3(_script: &str, _vars: &BTreeMap<String, SmtSort>) -> SmtOutcome {
    SmtOutcome::Unknown(
        "L1 SMT solver (z3) is unavailable in browser WASM (Fail-Closed); L0 proofs, ghost E0703, and Shared-MIR model checking ran natively — run `taut check` locally for full Z3/cvc5 discharge"
            .into(),
    )
}

#[cfg(target_arch = "wasm32")]
pub fn run_z3_oneshot(script: &str, vars: &BTreeMap<String, SmtSort>) -> SmtOutcome {
    run_z3(script, vars)
}

#[cfg(not(target_arch = "wasm32"))]
fn run_z3(script: &str, vars: &BTreeMap<String, SmtSort>) -> SmtOutcome {
    // Fast path: reuse thread-local persistent incremental Z3 daemon (`(reset)` + framing, 5-10x faster than spawn!)
    let daemon_res = Z3_DAEMON.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.is_none() {
            if let Ok(z) = PersistentZ3::spawn() {
                *slot = Some(z);
            }
        }
        if let Some(z) = slot.as_mut() {
            match z.query(script, vars) {
                Ok(outcome) => return Some(outcome),
                Err(_) => {
                    *slot = None;
                }
            }
        }
        None
    });
    if let Some(outcome) = daemon_res {
        return outcome;
    }

    // Fallback one-shot invocation (preserves strict Fail-Closed diagnostics if z3 missing or crashed,
    // and ONLY requests `(get-model)` after receiving `sat` so `unsat` never triggers `model is not available`).
    run_z3_oneshot(script, vars)
}

/// Public one-shot Z3 invocation helper (also directly unit-tested as the fallback when the
/// persistent Z3 session exits). Never sends `(get-model)` unless Z3 answers `sat`.
#[cfg(not(target_arch = "wasm32"))]
pub fn run_z3_oneshot(script: &str, vars: &BTreeMap<String, SmtSort>) -> SmtOutcome {
    let mut child = match Command::new("z3")
        .args(["-in", "-smt2"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => {
            return SmtOutcome::Unknown(format!(
                "failed to launch z3 (Fail-Closed: solver required for L1 obligations): {}",
                e
            ));
        }
    };

    let Some(mut stdin) = child.stdin.take() else {
        let _ = child.kill();
        let _ = child.wait();
        return SmtOutcome::Unknown("missing one-shot z3 stdin (Fail-Closed)".into());
    };
    let Some(stdout_raw) = child.stdout.take() else {
        let _ = child.kill();
        let _ = child.wait();
        return SmtOutcome::Unknown("missing one-shot z3 stdout (Fail-Closed)".into());
    };
    let mut stdout = BufReader::new(stdout_raw);

    let core_script = script.trim_end().trim_end_matches("(get-model)").trim_end();
    if let Err(e) = stdin
        .write_all(core_script.as_bytes())
        .and_then(|_| writeln!(stdin, "\n(echo \"__TAUT_Z3_STATUS_END__\")"))
        .and_then(|_| stdin.flush())
    {
        let _ = child.kill();
        let _ = child.wait();
        return SmtOutcome::Unknown(format!("one-shot z3 write failed (Fail-Closed): {}", e));
    }

    let mut status_lines = Vec::new();
    let mut line = String::new();
    loop {
        line.clear();
        match stdout.read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {
                let t = line.trim();
                if t == "__TAUT_Z3_STATUS_END__" || t == "\"__TAUT_Z3_STATUS_END__\"" {
                    break;
                }
                if !t.is_empty() {
                    status_lines.push(t.to_string());
                }
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return SmtOutcome::Unknown(format!("one-shot z3 read failed (Fail-Closed): {}", e));
            }
        }
    }

    let z3_errors = collect_z3_errors(status_lines.iter().map(String::as_str));
    if !z3_errors.is_empty() {
        let _ = writeln!(stdin, "(exit)");
        let _ = stdin.flush();
        let _ = child.wait();
        return SmtOutcome::Unknown(format!(
            "z3 solver error (Fail-Closed): {}",
            z3_errors.join("; ")
        ));
    }

    let status = status_lines.last().map(|s| s.as_str()).unwrap_or("");
    let outcome = match status {
        "unsat" => SmtOutcome::Proved,
        "sat" => {
            if writeln!(stdin, "(get-model)\n(echo \"__TAUT_Z3_MODEL_END__\")").is_ok()
                && stdin.flush().is_ok()
            {
                let mut model_buf = String::new();
                loop {
                    line.clear();
                    match stdout.read_line(&mut line) {
                        Ok(0) | Err(_) => break,
                        Ok(_) => {
                            let t = line.trim();
                            if t == "__TAUT_Z3_MODEL_END__" || t == "\"__TAUT_Z3_MODEL_END__\"" {
                                break;
                            }
                            model_buf.push_str(&line);
                        }
                    }
                }
                let model_errors = collect_z3_errors(model_buf.lines());
                if !model_errors.is_empty() {
                    SmtOutcome::Unknown(format!(
                        "z3 model error (Fail-Closed): {}",
                        model_errors.join("; ")
                    ))
                } else {
                    SmtOutcome::Counterexample(parse_z3_model(&model_buf, vars))
                }
            } else {
                SmtOutcome::Unknown("one-shot z3 failed to request model (Fail-Closed)".into())
            }
        }
        other => SmtOutcome::Unknown(format!("z3 returned `{}` (Fail-Closed)", other)),
    };

    let _ = writeln!(stdin, "(exit)");
    let _ = stdin.flush();
    drop(stdin);
    let _ = child.wait();
    outcome
}

#[cfg(not(target_arch = "wasm32"))]
fn parse_smt_bitvec_u64(tok: &str) -> Option<u64> {
    if let Some(b) = tok.strip_prefix("#b") {
        u64::from_str_radix(b, 2).ok()
    } else if let Some(h) = tok.strip_prefix("#x") {
        u64::from_str_radix(h, 16).ok()
    } else {
        None
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn format_z3_fp_value(raw: &str, sort: SmtSort) -> Option<String> {
    let t = raw.trim();
    if t.contains("NaN") {
        return Some("NaN".into());
    }
    if t.contains("+oo") {
        return Some("+Inf".into());
    }
    if t.contains("-oo") {
        return Some("-Inf".into());
    }
    if t.contains("+zero") {
        return Some("0.0".into());
    }
    if t.contains("-zero") {
        return Some("-0.0".into());
    }
    if let Some(inner) = t.strip_prefix("(fp ").and_then(|s| s.strip_suffix(')')) {
        let parts: Vec<&str> = inner.split_whitespace().collect();
        if parts.len() == 3 {
            let sign = parse_smt_bitvec_u64(parts[0])?;
            let exp = parse_smt_bitvec_u64(parts[1])?;
            let sig = parse_smt_bitvec_u64(parts[2])?;
            if sort == SmtSort::Float32 {
                let bits = (((sign & 1) as u32) << 31)
                    | (((exp & 0xFF) as u32) << 23)
                    | ((sig & 0x7FFFFF) as u32);
                return Some(format!("{}", f32::from_bits(bits)));
            } else {
                let bits = ((sign & 1) << 63) | ((exp & 0x7FF) << 52) | (sig & 0x000F_FFFF_FFFF_FFFF);
                return Some(format!("{}", f64::from_bits(bits)));
            }
        }
    }
    None
}

#[cfg(not(target_arch = "wasm32"))]
fn parse_z3_model(stdout: &str, vars: &BTreeMap<String, SmtSort>) -> BTreeMap<String, String> {
    let mut result = BTreeMap::new();
    let lines: Vec<&str> = stdout.lines().collect();
    for (idx, line) in lines.iter().enumerate() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("(define-fun ") {
            let mut parts = rest.split_whitespace();
            let Some(sym) = parts.next() else {
                continue;
            };
            let Some((orig, &sort)) = vars.iter().find(|(k, _)| smt_ident(k) == sym) else {
                continue;
            };
            // Handle both single-line `(define-fun x () Int 1900)` and multi-line `(define-fun x () Float64\n  (fp ...))`
            let _params = parts.next();
            let _sort_tok = parts.next();
            let inline_val: Vec<&str> = parts.collect();
            let val_raw = if !inline_val.is_empty() && !inline_val[0].starts_with("(_") {
                inline_val.join(" ")
            } else if let Some(next_line) = lines.get(idx + 1) {
                next_line.trim().to_string()
            } else {
                continue;
            };
            let trimmed_val = val_raw.trim();
            // Strip only the single closing paren of `(define-fun ...)` when present on the same line
            let unclosed = if trimmed_val.ends_with("))") {
                &trimmed_val[..trimmed_val.len() - 1]
            } else {
                trimmed_val.trim_end_matches(')')
            };
            if sort.is_fp() {
                if let Some(fp_str) = format_z3_fp_value(unclosed, sort) {
                    result.insert(orig.clone(), fp_str);
                    continue;
                }
            }
            let stripped = trimmed_val.trim_end_matches(')').trim();
            let val = if let Some(neg) = stripped.strip_prefix("(- ") {
                format!("-{}", neg.trim())
            } else {
                stripped.to_string()
            };
            result.insert(orig.clone(), val);
        }
    }
    result
}

pub(crate) fn raw_smt_field_path(expr: &Expr) -> Option<String> {
    match &expr.kind {
        ExprKind::Ident(base) => Some(base.clone()),
        ExprKind::Field { target, field } => {
            Some(format!("{}.{}", raw_smt_field_path(target)?, field))
        }
        _ => None,
    }
}

pub(crate) fn resolve_smt_field_path(
    expr: &Expr,
    subst: &BTreeMap<String, String>,
) -> Option<(String, bool)> {
    if let Some(raw) = raw_smt_field_path(expr) {
        if let Some(rep) = subst.get(&raw) {
            return Some((rep.clone(), true));
        }
    }
    match &expr.kind {
        ExprKind::Ident(base) => {
            if let Some(rep) = subst.get(base) {
                Some((rep.clone(), true))
            } else {
                Some((base.clone(), false))
            }
        }
        ExprKind::Field { target, field } => {
            let (prefix, _) = resolve_smt_field_path(target, subst)?;
            let full = format!("{}.{}", prefix, field);
            if let Some(rep) = subst.get(&full) {
                Some((rep.clone(), true))
            } else {
                Some((full, false))
            }
        }
        _ => None,
    }
}

pub fn smt_ident(name: &str) -> String {
    if name == "_" {
        return "__tn_discard".into();
    }
    name.replace('.', "__")
}

fn order_pure_fns(fns: &BTreeMap<String, FnDecl>) -> Vec<FnDecl> {
    let mut visited = std::collections::BTreeSet::new();
    let mut out = Vec::new();
    fn visit(
        name: &str,
        fns: &BTreeMap<String, FnDecl>,
        visited: &mut std::collections::BTreeSet<String>,
        out: &mut Vec<FnDecl>,
    ) {
        if visited.contains(name) {
            return;
        }
        visited.insert(name.to_string());
        if let Some(f) = fns.get(name) {
            let mut deps = Vec::new();
            collect_calls_in_block(&f.body, &mut deps);
            for d in deps {
                if fns.contains_key(&d) {
                    visit(&d, fns, visited, out);
                }
            }
            out.push(f.clone());
        }
    }
    for name in fns.keys() {
        visit(name, fns, &mut visited, &mut out);
    }
    out
}

fn collect_calls_in_block(blk: &Block, out: &mut Vec<String>) {
    for s in &blk.stmts {
        match s {
            Stmt::Let { value, .. } => collect_calls_in_expr(value, out),
            Stmt::Return { value: Some(e), .. } => collect_calls_in_expr(e, out),
            Stmt::Expr { expr, .. } => collect_calls_in_expr(expr, out),
            _ => {}
        }
    }
    if let Some(t) = &blk.tail {
        collect_calls_in_expr(t, out);
    }
}

fn collect_calls_in_expr(e: &Expr, out: &mut Vec<String>) {
    match &e.kind {
        ExprKind::Call { callee, args } => {
            if let ExprKind::Ident(s) = &callee.kind {
                out.push(s.clone());
            }
            for a in args {
                collect_calls_in_expr(&a.value, out);
            }
        }
        ExprKind::Binary { left, right, .. } => {
            collect_calls_in_expr(left, out);
            collect_calls_in_expr(right, out);
        }
        ExprKind::Unary { expr, .. } => collect_calls_in_expr(expr, out),
        ExprKind::If {
            cond,
            then_block,
            else_branch,
        } => {
            collect_calls_in_expr(cond, out);
            collect_calls_in_block(then_block, out);
            if let Some(eb) = else_branch {
                collect_calls_in_expr(eb, out);
            }
        }
        ExprKind::Match { scrutinee, arms } => {
            collect_calls_in_expr(scrutinee, out);
            for a in arms {
                if let Some(g) = &a.guard {
                    collect_calls_in_expr(g, out);
                }
                collect_calls_in_expr(&a.body, out);
            }
        }
        ExprKind::Block(b) => collect_calls_in_block(b, out),
        _ => {}
    }
}

/// Resolves `ty` through any chain of `type_aliases` to its base named type identifier.
pub fn resolve_alias_base_name<'a>(
    ty: &'a TypeExpr,
    type_aliases: &'a BTreeMap<String, TypeAliasDecl>,
) -> Option<&'a str> {
    let mut cur = ty;
    for _ in 0..16 {
        match cur {
            TypeExpr::Named { name, args, .. } => {
                if let Some(alias) = type_aliases.get(name) {
                    cur = &alias.base;
                    continue;
                }
                if args.is_empty() {
                    return Some(name.as_str());
                }
                return None;
            }
            _ => return None,
        }
    }
    None
}

pub fn type_to_smt_sort_enum_with_aliases(
    ty: &TypeExpr,
    type_aliases: &BTreeMap<String, TypeAliasDecl>,
) -> Result<SmtSort, String> {
    let Some(base_name) = resolve_alias_base_name(ty, type_aliases) else {
        return Err(format!("unsupported SMT sort {:?}", ty));
    };
    match base_name {
        "Bool" => Ok(SmtSort::Bool),
        "Float" | "Float64" => Ok(SmtSort::Float64),
        "Float32" => Ok(SmtSort::Float32),
        "Float16" | "BFloat16" | "Text" | "String" | "Any" => {
            Err(format!("unsupported SMT sort `{}`", base_name))
        }
        _ => Ok(SmtSort::Int),
    }
}

pub fn fn_param_sorts_for_decl_with_aliases(
    f: &FnDecl,
    type_aliases: &BTreeMap<String, TypeAliasDecl>,
) -> Option<Vec<SmtSort>> {
    let mut ps = Vec::with_capacity(f.params.len());
    for p in &f.params {
        ps.push(type_to_smt_sort_enum_with_aliases(&p.ty, type_aliases).ok()?);
    }
    Some(ps)
}

pub fn fn_param_sorts_from_map_with_aliases(
    pure_fns: &BTreeMap<String, FnDecl>,
    type_aliases: &BTreeMap<String, TypeAliasDecl>,
) -> BTreeMap<String, Vec<SmtSort>> {
    pure_fns
        .iter()
        .filter_map(|(name, f)| {
            Some((
                name.clone(),
                fn_param_sorts_for_decl_with_aliases(f, type_aliases)?,
            ))
        })
        .collect()
}

pub fn fn_param_sorts_for_decl(f: &FnDecl) -> Option<Vec<SmtSort>> {
    fn_param_sorts_for_decl_with_aliases(f, &BTreeMap::new())
}

pub fn fn_param_sorts_from_map(
    pure_fns: &BTreeMap<String, FnDecl>,
) -> BTreeMap<String, Vec<SmtSort>> {
    fn_param_sorts_from_map_with_aliases(pure_fns, &BTreeMap::new())
}

pub fn can_encode_pure_fn(f: &FnDecl) -> bool {
    can_encode_pure_fn_with_env(f, &BTreeMap::new(), &BTreeMap::new())
}

pub fn can_encode_pure_fn_with_real_fns(f: &FnDecl, real_fns: &BTreeSet<String>) -> bool {
    let fns: BTreeMap<String, SmtSort> = real_fns
        .iter()
        .map(|n| (n.clone(), SmtSort::Float64))
        .collect();
    encode_pure_fn_with_aliases(f, &fns, &BTreeMap::new(), &BTreeMap::new()).is_ok()
}

pub fn can_encode_pure_fn_with_float_fns(
    f: &FnDecl,
    float_fns: &BTreeMap<String, SmtSort>,
) -> bool {
    encode_pure_fn_with_aliases(f, float_fns, &BTreeMap::new(), &BTreeMap::new()).is_ok()
}

pub fn can_encode_pure_fn_with_env(
    f: &FnDecl,
    float_fns: &BTreeMap<String, SmtSort>,
    fn_param_sorts: &BTreeMap<String, Vec<SmtSort>>,
) -> bool {
    encode_pure_fn_with_aliases(f, float_fns, fn_param_sorts, &BTreeMap::new()).is_ok()
}

pub fn can_encode_pure_fn_with_aliases(
    f: &FnDecl,
    float_fns: &BTreeMap<String, SmtSort>,
    fn_param_sorts: &BTreeMap<String, Vec<SmtSort>>,
    type_aliases: &BTreeMap<String, TypeAliasDecl>,
) -> bool {
    encode_pure_fn_with_aliases(f, float_fns, fn_param_sorts, type_aliases).is_ok()
}

pub fn pure_fn_callees(f: &FnDecl) -> Vec<String> {
    let mut deps = Vec::new();
    collect_calls_in_block(&f.body, &mut deps);
    deps
}

fn collect_prefixed_symbols(s: &str, prefix: &str, out: &mut BTreeSet<String>) {
    let bytes = s.as_bytes();
    let needle = prefix.as_bytes();
    let mut i = 0;
    while i + needle.len() <= bytes.len() {
        if &bytes[i..i + needle.len()] == needle {
            let mut end = i + needle.len();
            while end < bytes.len()
                && (bytes[end].is_ascii_alphanumeric() || bytes[end] == b'_')
            {
                end += 1;
            }
            if end > i + needle.len() {
                if let Ok(tok) = std::str::from_utf8(&bytes[i..end]) {
                    out.insert(tok.to_string());
                }
            }
            i = end;
        } else {
            i += 1;
        }
    }
}

fn encode_pure_fn_with_aliases(
    f: &FnDecl,
    float_fns: &BTreeMap<String, SmtSort>,
    fn_param_sorts: &BTreeMap<String, Vec<SmtSort>>,
    type_aliases: &BTreeMap<String, TypeAliasDecl>,
) -> Result<String, String> {
    if !f.is_pure {
        return Err("non-pure function".into());
    }
    let ret_sort_enum = match &f.ret_ty {
        Some(t) => type_to_smt_sort_enum_with_aliases(t, type_aliases)?,
        None => return Err("unit function".into()),
    };
    let ret_sort = ret_sort_enum.as_str();
    let mut params_str = String::new();
    let mut float_vars = BTreeMap::new();
    for p in &f.params {
        let s_enum = type_to_smt_sort_enum_with_aliases(&p.ty, type_aliases)?;
        if s_enum.is_float_like() {
            float_vars.insert(p.name.clone(), s_enum);
        }
        params_str.push_str(&format!("({} {}) ", smt_ident(&p.name), s_enum.as_str()));
    }
    let default_fp = if ret_sort_enum.is_fp() {
        Some(ret_sort_enum)
    } else {
        float_vars
            .values()
            .copied()
            .find(|s| s.is_fp())
            .or(Some(SmtSort::Float64))
    };
    let subst = BTreeMap::new();
    let body = encode_block_with_float_env_and_aliases(
        &f.body,
        &subst,
        &float_vars,
        float_fns,
        fn_param_sorts,
        type_aliases,
        default_fp,
    )?;
    Ok(format!(
        "(define-fun {} ({}) {} {})",
        smt_ident(&f.name),
        params_str.trim(),
        ret_sort,
        body
    ))
}

fn encode_recursive_pure_fn_with_aliases(
    f: &FnDecl,
    fuel: usize,
    float_fns: &BTreeMap<String, SmtSort>,
    fn_param_sorts: &BTreeMap<String, Vec<SmtSort>>,
    type_aliases: &BTreeMap<String, TypeAliasDecl>,
) -> Result<String, String> {
    if !f.is_pure {
        return Err("non-pure function".into());
    }
    let ret_sort_enum = match &f.ret_ty {
        Some(t) => type_to_smt_sort_enum_with_aliases(t, type_aliases)?,
        None => return Err("unit function".into()),
    };
    let ret_sort = ret_sort_enum.as_str();
    let mut param_sorts = Vec::new();
    let mut param_decls = Vec::new();
    let mut param_names = Vec::new();
    let mut float_vars = BTreeMap::new();
    for p in &f.params {
        let s_enum = type_to_smt_sort_enum_with_aliases(&p.ty, type_aliases)?;
        if s_enum.is_float_like() {
            float_vars.insert(p.name.clone(), s_enum);
        }
        param_sorts.push(s_enum.as_str().to_string());
        param_decls.push(format!("({} {})", smt_ident(&p.name), s_enum.as_str()));
        param_names.push(smt_ident(&p.name));
    }
    let default_fp = if ret_sort_enum.is_fp() {
        Some(ret_sort_enum)
    } else {
        float_vars
            .values()
            .copied()
            .find(|s| s.is_fp())
            .or(Some(SmtSort::Float64))
    };
    let fname = smt_ident(&f.name);
    let mut out = String::new();
    out.push_str(&format!(
        "(declare-fun {}__0 ({}) {})\n",
        fname,
        param_sorts.join(" "),
        ret_sort
    ));
    for k in 1..=fuel {
        let mut subst = BTreeMap::new();
        subst.insert(format!("__fn__{}", f.name), format!("{}__{}", fname, k - 1));
        let body = encode_block_with_float_env_and_aliases(
            &f.body,
            &subst,
            &float_vars,
            float_fns,
            fn_param_sorts,
            type_aliases,
            default_fp,
        )?;
        out.push_str(&format!(
            "(define-fun {}__{} ({}) {} {})\n",
            fname,
            k,
            param_decls.join(" "),
            ret_sort,
            body
        ));
    }
    let call_top = if param_names.is_empty() {
        format!("{}__{}", fname, fuel)
    } else {
        format!("({}__{} {})", fname, fuel, param_names.join(" "))
    };
    out.push_str(&format!(
        "(define-fun {} ({}) {} {})",
        fname,
        param_decls.join(" "),
        ret_sort,
        call_top
    ));
    Ok(out)
}

pub fn encode_block(blk: &Block, subst: &BTreeMap<String, String>) -> Result<String, String> {
    encode_block_with_float_env(blk, subst, &BTreeMap::new(), &BTreeMap::new(), None)
}

pub fn encode_block_with_reals(
    blk: &Block,
    subst: &BTreeMap<String, String>,
    real_vars: &BTreeSet<String>,
) -> Result<String, String> {
    let fvars: BTreeMap<String, SmtSort> = real_vars
        .iter()
        .map(|v| (v.clone(), SmtSort::Real))
        .collect();
    encode_block_with_float_env(blk, subst, &fvars, &BTreeMap::new(), None)
}

pub fn encode_block_with_real_env(
    blk: &Block,
    subst: &BTreeMap<String, String>,
    real_vars: &BTreeSet<String>,
    real_fns: &BTreeSet<String>,
) -> Result<String, String> {
    let fvars: BTreeMap<String, SmtSort> = real_vars
        .iter()
        .map(|v| (v.clone(), SmtSort::Real))
        .collect();
    let ffns: BTreeMap<String, SmtSort> = real_fns
        .iter()
        .map(|v| (v.clone(), SmtSort::Real))
        .collect();
    encode_block_with_float_env(blk, subst, &fvars, &ffns, None)
}

pub fn encode_block_with_float_env(
    blk: &Block,
    subst: &BTreeMap<String, String>,
    float_vars: &BTreeMap<String, SmtSort>,
    float_fns: &BTreeMap<String, SmtSort>,
    default_fp: Option<SmtSort>,
) -> Result<String, String> {
    let empty_params = BTreeMap::new();
    encode_block_with_float_env_and_params(
        blk,
        subst,
        float_vars,
        float_fns,
        &empty_params,
        default_fp,
    )
}

pub fn encode_block_with_float_env_and_params(
    blk: &Block,
    subst: &BTreeMap<String, String>,
    float_vars: &BTreeMap<String, SmtSort>,
    float_fns: &BTreeMap<String, SmtSort>,
    fn_param_sorts: &BTreeMap<String, Vec<SmtSort>>,
    default_fp: Option<SmtSort>,
) -> Result<String, String> {
    encode_block_with_float_env_and_aliases(
        blk,
        subst,
        float_vars,
        float_fns,
        fn_param_sorts,
        &BTreeMap::new(),
        default_fp,
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BlockMode {
    /// Inside a normal value subexpression (`let` RHS, arithmetic operand, `if` cond, etc.):
    /// `Stmt::Return` and statement-position `if` are forbidden so early returns cannot be
    /// conflated with ordinary subexpression values.
    ValueExpr,
    /// Top-level / tail return position of a pure function body:
    /// both explicit `Stmt::Return` and tail expressions produce the function return value,
    /// while statement-position `if` branches MUST explicitly `return` (`MustReturn`).
    FnReturn,
    /// Inside a statement-position branch (`if cond { ... }` followed by more statements):
    /// EVERY path MUST terminate in an explicit `Stmt::Return`; a plain tail value is
    /// discarded at runtime and MUST NOT be encoded as the function return value!
    MustReturn,
}

pub fn encode_block_with_float_env_and_aliases(
    blk: &Block,
    subst: &BTreeMap<String, String>,
    float_vars: &BTreeMap<String, SmtSort>,
    float_fns: &BTreeMap<String, SmtSort>,
    fn_param_sorts: &BTreeMap<String, Vec<SmtSort>>,
    type_aliases: &BTreeMap<String, TypeAliasDecl>,
    default_fp: Option<SmtSort>,
) -> Result<String, String> {
    encode_stmts(
        &blk.stmts,
        blk.tail.as_deref(),
        subst,
        float_vars,
        float_fns,
        fn_param_sorts,
        type_aliases,
        default_fp,
        BlockMode::FnReturn,
    )
}

fn smt_key_matches_var(key: &str, name: &str) -> bool {
    key == name
        || key
            .strip_prefix(name)
            .is_some_and(|rest| rest.starts_with('.'))
}

/// Runtime-exact bounds-guarded list read: returns `(select arr idx)` when `0 <= idx < len`, else `0`.
/// Avoids wrapping atomic indices (e.g. quantifier variable `k`) in `(let ((__tn_idx k)) ...)` so Z3
/// E-matching triggers on `(select arr k)` fire immediately inside `forall` invariants!
fn encode_list_get_guarded(arr_s: &str, len_s: &str, idx_s: &str) -> String {
    if !idx_s.starts_with('(') {
        format!(
            "(ite (and (>= {i} 0) (< {i} {l})) (select {a} {i}) 0)",
            i = idx_s,
            l = len_s,
            a = arr_s
        )
    } else {
        format!(
            "(let ((__tn_idx {i})) (ite (and (>= __tn_idx 0) (< __tn_idx {l})) (select {a} __tn_idx) 0))",
            i = idx_s,
            l = len_s,
            a = arr_s
        )
    }
}

/// Encodes signed integer division truncating toward zero (matching Cranelift/LLVM `sdiv` & CTFE `/`).
pub fn encode_smt_tdiv(l: &str, r: &str) -> String {
    format!(
        "(let ((__tn_da {}) (__tn_db {})) (ite (>= __tn_da 0) (ite (>= __tn_db 0) (div __tn_da __tn_db) (- (div __tn_da (- __tn_db)))) (ite (>= __tn_db 0) (- (div (- __tn_da) __tn_db)) (div (- __tn_da) (- __tn_db)))))",
        l, r
    )
}

/// Encodes signed integer remainder truncating toward zero (matching Cranelift/LLVM `srem` & CTFE `%`).
pub fn encode_smt_tmod(l: &str, r: &str) -> String {
    format!(
        "(let ((__tn_ma {}) (__tn_mb {})) (let ((__tn_ab (ite (>= __tn_mb 0) __tn_mb (- __tn_mb)))) (ite (>= __tn_ma 0) (mod __tn_ma __tn_ab) (- (mod (- __tn_ma) __tn_ab)))))",
        l, r
    )
}

fn smt_text_mentions_ident(s: &str, ident: &str) -> bool {
    s.split(|c: char| c == '(' || c == ')' || c.is_whitespace())
        .any(|tok| tok == ident)
}

fn collect_smt_tokens(s: &str, out: &mut BTreeSet<String>) {
    for tok in s.split(|c: char| c == '(' || c == ')' || c.is_whitespace()) {
        if !tok.is_empty() {
            out.insert(tok.to_string());
        }
    }
}

fn collect_smt_idents_pat(pat: &Pattern, out: &mut BTreeSet<String>) {
    match pat {
        Pattern::Ident(s, _) => {
            out.insert(s.clone());
            out.insert(smt_ident(s));
        }
        Pattern::Variant { binding: Some(b), .. } => {
            out.insert(b.clone());
            out.insert(smt_ident(b));
        }
        Pattern::VariantMulti { patterns, .. } | Pattern::Tuple(patterns, _) => {
            for p in patterns {
                collect_smt_idents_pat(p, out);
            }
        }
        _ => {}
    }
}

fn collect_smt_idents_stmts(stmts: &[Stmt], tail: Option<&Expr>, out: &mut BTreeSet<String>) {
    for s in stmts {
        match s {
            Stmt::Let { name, value, .. } => {
                out.insert(name.clone());
                out.insert(smt_ident(name));
                collect_smt_idents_expr(value, out);
            }
            Stmt::LetTuple { names, value, .. } => {
                for n in names {
                    out.insert(n.clone());
                    out.insert(smt_ident(n));
                }
                collect_smt_idents_expr(value, out);
            }
            Stmt::Assign { target, value, .. } => {
                collect_smt_idents_expr(target, out);
                collect_smt_idents_expr(value, out);
            }
            Stmt::Return { value: Some(e), .. }
            | Stmt::Assert { cond: e, .. }
            | Stmt::Expr { expr: e, .. } => collect_smt_idents_expr(e, out),
            Stmt::While { cond, body, .. } => {
                collect_smt_idents_expr(cond, out);
                collect_smt_idents_stmts(&body.stmts, body.tail.as_deref(), out);
            }
            Stmt::For { iter, body, .. } => {
                collect_smt_idents_expr(iter, out);
                collect_smt_idents_stmts(&body.stmts, body.tail.as_deref(), out);
            }
            Stmt::Mutate { target, body, .. } => {
                out.insert(target.clone());
                out.insert(smt_ident(target));
                collect_smt_idents_stmts(&body.stmts, body.tail.as_deref(), out);
            }
            Stmt::Defer { body, .. } | Stmt::Ghost { body, .. } => {
                collect_smt_idents_stmts(&body.stmts, body.tail.as_deref(), out);
            }
            _ => {}
        }
    }
    if let Some(t) = tail {
        collect_smt_idents_expr(t, out);
    }
}

fn collect_smt_idents_expr(expr: &Expr, out: &mut BTreeSet<String>) {
    match &expr.kind {
        ExprKind::Ident(s) => {
            out.insert(s.clone());
            out.insert(smt_ident(s));
        }
        ExprKind::Binary { left, right, .. }
        | ExprKind::Index { target: left, index: right }
        | ExprKind::Range { start: left, end: right } => {
            collect_smt_idents_expr(left, out);
            collect_smt_idents_expr(right, out);
        }
        ExprKind::Unary { expr: inner, .. }
        | ExprKind::Cast { expr: inner, .. }
        | ExprKind::TryCast { expr: inner, .. }
        | ExprKind::Try(inner)
        | ExprKind::Await(inner)
        | ExprKind::Old(inner)
        | ExprKind::Field { target: inner, .. }
        | ExprKind::TupleIndex { target: inner, .. }
        | ExprKind::ArrayRepeat { value: inner, .. }
        | ExprKind::GenericInst { expr: inner, .. } => collect_smt_idents_expr(inner, out),
        ExprKind::Call { callee, args } => {
            collect_smt_idents_expr(callee, out);
            for a in args {
                collect_smt_idents_expr(&a.value, out);
            }
        }
        ExprKind::Tuple(es) | ExprKind::List(es) | ExprKind::MacroCall { args: es, .. } => {
            for e in es {
                collect_smt_idents_expr(e, out);
            }
        }
        ExprKind::RecordLit { fields, .. } => {
            for (_, e) in fields {
                collect_smt_idents_expr(e, out);
            }
        }
        ExprKind::If { cond, then_block, else_branch }
        | ExprKind::ComptimeIf { cond, then_block, else_branch } => {
            collect_smt_idents_expr(cond, out);
            collect_smt_idents_stmts(&then_block.stmts, then_block.tail.as_deref(), out);
            if let Some(eb) = else_branch {
                collect_smt_idents_expr(eb, out);
            }
        }
        ExprKind::Match { scrutinee, arms } => {
            collect_smt_idents_expr(scrutinee, out);
            for a in arms {
                for p in &a.patterns {
                    collect_smt_idents_pat(p, out);
                }
                if let Some(g) = &a.guard {
                    collect_smt_idents_expr(g, out);
                }
                collect_smt_idents_expr(&a.body, out);
            }
        }
        ExprKind::Block(b) | ExprKind::Unsafe(b) | ExprKind::Comptime(b) => {
            collect_smt_idents_stmts(&b.stmts, b.tail.as_deref(), out);
        }
        ExprKind::Quantifier { var, lo, hi, body, .. } => {
            out.insert(var.clone());
            out.insert(smt_ident(var));
            collect_smt_idents_expr(lo, out);
            collect_smt_idents_expr(hi, out);
            collect_smt_idents_expr(body, out);
        }
        _ => {}
    }
}

fn fresh_smt_binder(prefix: &str, used: &BTreeSet<String>) -> String {
    let mut i = 0usize;
    loop {
        let cand = format!("{}_{}", prefix, i);
        if !used.contains(&cand) {
            return cand;
        }
        i += 1;
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_stmts(
    stmts: &[Stmt],
    tail: Option<&Expr>,
    subst: &BTreeMap<String, String>,
    float_vars: &BTreeMap<String, SmtSort>,
    float_fns: &BTreeMap<String, SmtSort>,
    fn_param_sorts: &BTreeMap<String, Vec<SmtSort>>,
    type_aliases: &BTreeMap<String, TypeAliasDecl>,
    default_fp: Option<SmtSort>,
    mode: BlockMode,
) -> Result<String, String> {
    let Some((first, rest)) = stmts.split_first() else {
        return match tail {
            Some(e) => encode_expr_with_mode(
                e,
                subst,
                float_vars,
                float_fns,
                fn_param_sorts,
                type_aliases,
                default_fp,
                mode,
            ),
            None => Err("empty block in pure SMT function".into()),
        };
    };
    match first {
        Stmt::Let { name, value, .. } => {
            let v = encode_expr_with_mode(
                value,
                subst,
                float_vars,
                float_fns,
                fn_param_sorts,
                type_aliases,
                default_fp,
                BlockMode::ValueExpr,
            )?;
            if name == "_" {
                return encode_stmts(
                    rest,
                    tail,
                    subst,
                    float_vars,
                    float_fns,
                    fn_param_sorts,
                    type_aliases,
                    default_fp,
                    mode,
                );
            }
            let mut next_subst = subst.clone();
            next_subst.retain(|k, _| !smt_key_matches_var(k, name));
            let mut next_floats = float_vars.clone();
            next_floats.retain(|k, _| !smt_key_matches_var(k, name));
            let name_smt = smt_ident(name);
            let captures_subst = next_subst
                .values()
                .any(|val| smt_text_mentions_ident(val, &name_smt));
            let binder = if captures_subst {
                let mut used = BTreeSet::new();
                collect_smt_idents_stmts(rest, tail, &mut used);
                for (k, val) in &next_subst {
                    used.insert(k.clone());
                    collect_smt_tokens(val, &mut used);
                }
                let fresh = fresh_smt_binder("__tn_let", &used);
                next_subst.insert(name.clone(), fresh.clone());
                fresh
            } else {
                name_smt
            };
            if let Some(fs) = expr_float_sort_with_aliases(
                value,
                subst,
                float_vars,
                float_fns,
                type_aliases,
                default_fp,
            ) {
                next_floats.insert(name.clone(), fs);
                next_floats.insert(binder.clone(), fs);
            }
            let body = encode_stmts(
                rest,
                tail,
                &next_subst,
                &next_floats,
                float_fns,
                fn_param_sorts,
                type_aliases,
                default_fp,
                mode,
            )?;
            Ok(format!("(let (({} {})) {})", binder, v, body))
        }
        Stmt::Return { value: Some(e), .. } => {
            if mode == BlockMode::ValueExpr {
                return Err("early return inside value-position expression in SMT".into());
            }
            encode_expr_with_mode(
                e,
                subst,
                float_vars,
                float_fns,
                fn_param_sorts,
                type_aliases,
                default_fp,
                BlockMode::ValueExpr,
            )
        }
        Stmt::Expr {
            expr:
                Expr {
                    kind:
                        ExprKind::If {
                            cond,
                            then_block,
                            else_branch,
                        },
                    ..
                },
            ..
        } => {
            if mode == BlockMode::ValueExpr {
                return Err("statement-position if inside value-position block in SMT".into());
            }
            let c = encode_expr_with_mode(
                cond,
                subst,
                float_vars,
                float_fns,
                fn_param_sorts,
                type_aliases,
                default_fp,
                BlockMode::ValueExpr,
            )?;
            // A statement-position `if` can only short-circuit the enclosing function when
            // `then_block` explicitly returns on EVERY path (`BlockMode::MustReturn`).
            let t = encode_stmts(
                &then_block.stmts,
                then_block.tail.as_deref(),
                subst,
                float_vars,
                float_fns,
                fn_param_sorts,
                type_aliases,
                default_fp,
                BlockMode::MustReturn,
            )?;
            let e = match else_branch {
                None => encode_stmts(
                    rest,
                    tail,
                    subst,
                    float_vars,
                    float_fns,
                    fn_param_sorts,
                    type_aliases,
                    default_fp,
                    mode,
                )?,
                Some(eb) => encode_expr_with_mode(
                    eb,
                    subst,
                    float_vars,
                    float_fns,
                    fn_param_sorts,
                    type_aliases,
                    default_fp,
                    BlockMode::MustReturn,
                )?,
            };
            Ok(format!("(ite {} {} {})", c, t, e))
        }
        _ => Err("unsupported statement in pure SMT function".into()),
    }
}

/// Computes the exact decimal representation of `mant * 2^shift` (zero precision loss, zero scientific notation).
fn big_mul_pow2_dec(mant: u64, shift: u32) -> String {
    const BASE: u64 = 1_000_000_000;
    let mut limbs: Vec<u32> = Vec::new();
    let mut v = mant;
    if v == 0 {
        return "0".into();
    }
    while v > 0 {
        limbs.push((v % BASE) as u32);
        v /= BASE;
    }
    let mut rem = shift;
    while rem > 0 {
        let step = rem.min(28);
        let mult = 1u64 << step;
        let mut carry: u64 = 0;
        for d in &mut limbs {
            let cur = (*d as u64) * mult + carry;
            *d = (cur % BASE) as u32;
            carry = cur / BASE;
        }
        while carry > 0 {
            limbs.push((carry % BASE) as u32);
            carry /= BASE;
        }
        rem -= step;
    }
    let mut s = limbs.pop().unwrap().to_string();
    for d in limbs.into_iter().rev() {
        s.push_str(&format!("{:09}", d));
    }
    s
}

/// Exact SMT-LIB2 `Real` representation of any finite IEEE-754 `f64` (exact dyadic rational,
/// ZERO decimal truncation or scientific notation).
fn format_smt_real(x: f64) -> Result<String, String> {
    if !x.is_finite() {
        return Err("non-finite float in SMT Real".into());
    }
    if x == 0.0 {
        return Ok("0.0".into());
    }
    let neg = x.is_sign_negative();
    let abs = x.abs();
    let mag = if abs.fract() == 0.0 && abs < 9_007_199_254_740_992.0 {
        format!("{:.1}", abs)
    } else {
        let bits = abs.to_bits();
        let raw_exp = ((bits >> 52) & 0x7ff) as i32;
        let frac = bits & ((1u64 << 52) - 1);
        let (mut mant, mut exp2) = if raw_exp == 0 {
            (frac, 1 - 1023 - 52)
        } else {
            ((1u64 << 52) | frac, raw_exp - 1023 - 52)
        };
        let tz = mant.trailing_zeros() as i32;
        mant >>= tz;
        exp2 += tz;
        if exp2 >= 0 {
            format!("{}.0", big_mul_pow2_dec(mant, exp2 as u32))
        } else {
            format!("(/ {}.0 {}.0)", mant, big_mul_pow2_dec(1, (-exp2) as u32))
        }
    };
    if neg {
        Ok(format!("(- {})", mag))
    } else {
        Ok(mag)
    }
}

/// Bit-exact IEEE-754 SMT-LIB2 literal encoder: encodes `Float64` / `Float32` directly from
/// their exact IEEE-754 bit patterns `(fp #bS #bE #bM)` so tiny literals like `1e-13` are NEVER rounded!
fn format_fp_literal(x: f64, sort: SmtSort) -> Result<String, String> {
    match sort {
        SmtSort::Float64 => {
            let bits = x.to_bits();
            let sign = (bits >> 63) & 1;
            let exp = (bits >> 52) & 0x7ff;
            let sig = bits & 0x000f_ffff_ffff_ffff;
            Ok(format!("(fp #b{} #b{:011b} #b{:052b})", sign, exp, sig))
        }
        SmtSort::Float32 => {
            let bits = (x as f32).to_bits();
            let sign = (bits >> 31) & 1;
            let exp = (bits >> 23) & 0xff;
            let sig = bits & 0x007f_ffff;
            Ok(format!("(fp #b{} #b{:08b} #b{:023b})", sign, exp, sig))
        }
        _ => format_smt_real(x),
    }
}

fn coerce_to_float_sort(encoded: String, from: Option<SmtSort>, target: SmtSort) -> String {
    if from == Some(target) {
        return encoded;
    }
    match target {
        SmtSort::Real => match from {
            Some(SmtSort::Float64 | SmtSort::Float32) => format!("(fp.to_real {})", encoded),
            _ => format!("(to_real {})", encoded),
        },
        SmtSort::Float64 => match from {
            Some(SmtSort::Float32 | SmtSort::Real) => format!("((_ to_fp 11 53) RNE {})", encoded),
            _ => format!("((_ to_fp 11 53) RNE (to_real {}))", encoded),
        },
        SmtSort::Float32 => match from {
            Some(SmtSort::Float64 | SmtSort::Real) => format!("((_ to_fp 8 24) RNE {})", encoded),
            _ => format!("((_ to_fp 8 24) RNE (to_real {}))", encoded),
        },
        _ => encoded,
    }
}

fn split_smt_sexpr_args(sexpr: &str) -> Vec<&str> {
    let trimmed = sexpr.trim();
    let Some(inner) = trimmed.strip_prefix('(').and_then(|s| s.strip_suffix(')')) else {
        return Vec::new();
    };
    let bytes = inner.as_bytes();
    let mut parts = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let start = i;
        if bytes[i] == b'(' {
            let mut depth = 0usize;
            while i < bytes.len() {
                if bytes[i] == b'(' {
                    depth += 1;
                } else if bytes[i] == b')' {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        i += 1;
                        break;
                    }
                }
                i += 1;
            }
        } else {
            while i < bytes.len() && !bytes[i].is_ascii_whitespace() && bytes[i] != b'(' && bytes[i] != b')' {
                i += 1;
            }
        }
        if i > start {
            parts.push(&inner[start..i]);
        }
    }
    parts
}

fn smt_term_float_sort(
    term: &str,
    float_vars: &BTreeMap<String, SmtSort>,
    float_fns: &BTreeMap<String, SmtSort>,
) -> Option<SmtSort> {
    let t = term.trim();
    if t.is_empty() {
        return None;
    }
    if let Some(&s) = float_vars.get(t).or_else(|| float_vars.get(&smt_ident(t))) {
        return Some(s);
    }
    if t.contains('.') && t.parse::<f64>().is_ok() {
        return Some(SmtSort::Real);
    }
    if t.starts_with('(') {
        let parts = split_smt_sexpr_args(t);
        let &head = parts.first()?;
        if let Some(&fs) = float_fns.get(head) {
            return Some(fs);
        }
        if head == "fp" && parts.len() == 4 {
            if parts[2].len() == 13 {
                return Some(SmtSort::Float64);
            }
            if parts[2].len() == 10 {
                return Some(SmtSort::Float32);
            }
        }
        if head == "(_ to_fp 11 53)" {
            return Some(SmtSort::Float64);
        }
        if head == "(_ to_fp 8 24)" {
            return Some(SmtSort::Float32);
        }
        return match head {
            "to_real" | "fp.to_real" => Some(SmtSort::Real),
            "fp.add" | "fp.sub" | "fp.mul" | "fp.div" if parts.len() >= 4 => {
                smt_term_float_sort(parts[2], float_vars, float_fns)
                    .or_else(|| smt_term_float_sort(parts[3], float_vars, float_fns))
            }
            "fp.neg" if parts.len() == 2 => smt_term_float_sort(parts[1], float_vars, float_fns),
            "+" | "-" | "*" | "/" => parts[1..]
                .iter()
                .find_map(|arg| smt_term_float_sort(arg, float_vars, float_fns)),
            "ite" if parts.len() == 4 => smt_term_float_sort(parts[2], float_vars, float_fns)
                .or_else(|| smt_term_float_sort(parts[3], float_vars, float_fns)),
            "let" if parts.len() == 3 => smt_term_float_sort(parts[2], float_vars, float_fns),
            _ => None,
        };
    }
    None
}

fn block_float_sort(
    blk: &Block,
    subst: &BTreeMap<String, String>,
    float_vars: &BTreeMap<String, SmtSort>,
    float_fns: &BTreeMap<String, SmtSort>,
    type_aliases: &BTreeMap<String, TypeAliasDecl>,
    ieee_fp_mode: bool,
    literal_fp: Option<SmtSort>,
) -> Option<SmtSort> {
    let mut cur_subst = subst.clone();
    let mut cur_floats = float_vars.clone();
    for stmt in &blk.stmts {
        match stmt {
            Stmt::Let { name, value, .. } => {
                let fs = expr_float_sort_core(
                    value,
                    &cur_subst,
                    &cur_floats,
                    float_fns,
                    type_aliases,
                    ieee_fp_mode,
                    literal_fp,
                );
                cur_subst.retain(|k, _| !smt_key_matches_var(k, name));
                cur_floats.retain(|k, _| !smt_key_matches_var(k, name));
                if let Some(s) = fs {
                    cur_floats.insert(name.clone(), s);
                }
            }
            Stmt::Return { value: Some(e), .. } => {
                return expr_float_sort_core(
                    e,
                    &cur_subst,
                    &cur_floats,
                    float_fns,
                    type_aliases,
                    ieee_fp_mode,
                    literal_fp,
                );
            }
            _ => {}
        }
    }
    blk.tail.as_deref().and_then(|e| {
        expr_float_sort_core(
            e,
            &cur_subst,
            &cur_floats,
            float_fns,
            type_aliases,
            ieee_fp_mode,
            literal_fp,
        )
    })
}

pub fn expr_float_sort(
    expr: &Expr,
    subst: &BTreeMap<String, String>,
    float_vars: &BTreeMap<String, SmtSort>,
    float_fns: &BTreeMap<String, SmtSort>,
    default_fp: Option<SmtSort>,
) -> Option<SmtSort> {
    expr_float_sort_with_aliases(
        expr,
        subst,
        float_vars,
        float_fns,
        &BTreeMap::new(),
        default_fp,
    )
}

pub fn expr_float_sort_with_aliases(
    expr: &Expr,
    subst: &BTreeMap<String, String>,
    float_vars: &BTreeMap<String, SmtSort>,
    float_fns: &BTreeMap<String, SmtSort>,
    type_aliases: &BTreeMap<String, TypeAliasDecl>,
    default_fp: Option<SmtSort>,
) -> Option<SmtSort> {
    expr_float_sort_core(
        expr,
        subst,
        float_vars,
        float_fns,
        type_aliases,
        default_fp.is_some_and(|s| s.is_fp()),
        default_fp,
    )
}

#[allow(clippy::too_many_arguments)]
fn expr_float_sort_core(
    expr: &Expr,
    subst: &BTreeMap<String, String>,
    float_vars: &BTreeMap<String, SmtSort>,
    float_fns: &BTreeMap<String, SmtSort>,
    type_aliases: &BTreeMap<String, TypeAliasDecl>,
    ieee_fp_mode: bool,
    literal_fp: Option<SmtSort>,
) -> Option<SmtSort> {
    match &expr.kind {
        ExprKind::Float(_) => Some(literal_fp.unwrap_or(SmtSort::Real)),
        ExprKind::Ident(s) => {
            if let Some(rep) = subst.get(s) {
                smt_term_float_sort(rep, float_vars, float_fns)
            } else {
                float_vars
                    .get(s)
                    .or_else(|| float_vars.get(&smt_ident(s)))
                    .copied()
            }
        }
        ExprKind::Field { target, field } => {
            if let ExprKind::Ident(base) = &target.kind {
                let full = format!("{}.{}", base, field);
                if let Some(rep) = subst.get(&full) {
                    return smt_term_float_sort(rep, float_vars, float_fns);
                }
                if base == "self" {
                    if let Some(prefix) = subst.get("self") {
                        let resolved = format!("{}.{}", prefix, field);
                        return float_vars
                            .get(&resolved)
                            .or_else(|| float_vars.get(&smt_ident(&resolved)))
                            .copied();
                    }
                    return float_vars
                        .get(field)
                        .or_else(|| float_vars.get(&smt_ident(field)))
                        .copied();
                }
                if let Some(prefix) = subst.get(base) {
                    if !prefix.starts_with('(') {
                        let resolved = format!("{}.{}", prefix, field);
                        return float_vars
                            .get(&resolved)
                            .or_else(|| float_vars.get(&smt_ident(&resolved)))
                            .copied();
                    }
                }
                return float_vars
                    .get(&full)
                    .or_else(|| float_vars.get(&smt_ident(&full)))
                    .copied();
            }
            if let Some((full, is_raw)) = resolve_smt_field_path(
                &Expr {
                    kind: ExprKind::Field {
                        target: target.clone(),
                        field: field.clone(),
                    },
                    span: expr.span,
                },
                subst,
            ) {
                if is_raw {
                    return smt_term_float_sort(&full, float_vars, float_fns);
                }
                return float_vars
                    .get(&full)
                    .or_else(|| float_vars.get(&smt_ident(&full)))
                    .copied();
            }
            None
        }
        ExprKind::Old(inner) => match &inner.kind {
            ExprKind::Ident(s) => {
                let old_name = format!("old__{}", s);
                float_vars.get(&old_name).copied().or_else(|| {
                    expr_float_sort_core(
                        inner,
                        subst,
                        float_vars,
                        float_fns,
                        type_aliases,
                        ieee_fp_mode,
                        literal_fp,
                    )
                })
            }
            ExprKind::Field { target, field } => {
                if let ExprKind::Ident(base) = &target.kind {
                    let old_name = format!("old__{}__{}", base, field);
                    float_vars.get(&old_name).copied().or_else(|| {
                        expr_float_sort_core(
                            inner,
                            subst,
                            float_vars,
                            float_fns,
                            type_aliases,
                            ieee_fp_mode,
                            literal_fp,
                        )
                    })
                } else {
                    expr_float_sort_core(
                        inner,
                        subst,
                        float_vars,
                        float_fns,
                        type_aliases,
                        ieee_fp_mode,
                        literal_fp,
                    )
                }
            }
            _ => expr_float_sort_core(
                inner,
                subst,
                float_vars,
                float_fns,
                type_aliases,
                ieee_fp_mode,
                literal_fp,
            ),
        },
        ExprKind::Unary {
            op: UnOp::Neg,
            expr: inner,
        } => expr_float_sort_core(
            inner,
            subst,
            float_vars,
            float_fns,
            type_aliases,
            ieee_fp_mode,
            literal_fp,
        ),
        ExprKind::Unary { .. } => None,
        ExprKind::Binary { op, left, right } => match op {
            BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div => {
                let ls = expr_float_sort_core(
                    left,
                    subst,
                    float_vars,
                    float_fns,
                    type_aliases,
                    ieee_fp_mode,
                    None,
                );
                let rs = expr_float_sort_core(
                    right,
                    subst,
                    float_vars,
                    float_fns,
                    type_aliases,
                    ieee_fp_mode,
                    None,
                );
                combine_float_sorts(ls, rs, literal_fp)
            }
            _ => None,
        },
        ExprKind::If {
            then_block,
            else_branch,
            ..
        } => block_float_sort(
            then_block,
            subst,
            float_vars,
            float_fns,
            type_aliases,
            ieee_fp_mode,
            literal_fp,
        )
        .or_else(|| {
            else_branch.as_deref().and_then(|e| {
                expr_float_sort_core(
                    e,
                    subst,
                    float_vars,
                    float_fns,
                    type_aliases,
                    ieee_fp_mode,
                    literal_fp,
                )
            })
        }),
        ExprKind::Block(blk) => block_float_sort(
            blk,
            subst,
            float_vars,
            float_fns,
            type_aliases,
            ieee_fp_mode,
            literal_fp,
        ),
        ExprKind::Call { callee, .. } => {
            if let ExprKind::Ident(fname) = &callee.kind {
                float_fns
                    .get(fname)
                    .or_else(|| float_fns.get(&smt_ident(fname)))
                    .copied()
            } else {
                None
            }
        }
        ExprKind::Cast { ty, .. } => match resolve_alias_base_name(ty, type_aliases) {
            Some("Float32") => Some(if ieee_fp_mode {
                SmtSort::Float32
            } else {
                SmtSort::Real
            }),
            Some("Float" | "Float64") => Some(if ieee_fp_mode {
                SmtSort::Float64
            } else {
                SmtSort::Real
            }),
            _ => None,
        },
        _ => None,
    }
}

fn combine_float_sorts(
    ls: Option<SmtSort>,
    rs: Option<SmtSort>,
    default_fp: Option<SmtSort>,
) -> Option<SmtSort> {
    match (ls, rs) {
        (Some(SmtSort::Float32), Some(SmtSort::Float32)) => Some(SmtSort::Float32),
        (Some(SmtSort::Float32), Some(SmtSort::Real))
        | (Some(SmtSort::Real), Some(SmtSort::Float32))
        | (Some(SmtSort::Float32), None)
        | (None, Some(SmtSort::Float32)) => Some(SmtSort::Float32),
        (Some(SmtSort::Float64), _) | (_, Some(SmtSort::Float64)) => Some(SmtSort::Float64),
        (Some(SmtSort::Real), _) | (_, Some(SmtSort::Real)) => {
            Some(default_fp.unwrap_or(SmtSort::Real))
        }
        (None, None) => None,
        _ => None,
    }
}

pub fn expr_is_real_in(
    expr: &Expr,
    subst: &BTreeMap<String, String>,
    real_vars: &BTreeSet<String>,
    real_fns: &BTreeSet<String>,
) -> bool {
    let fvars: BTreeMap<String, SmtSort> = real_vars
        .iter()
        .map(|v| (v.clone(), SmtSort::Real))
        .collect();
    let ffns: BTreeMap<String, SmtSort> = real_fns
        .iter()
        .map(|v| (v.clone(), SmtSort::Real))
        .collect();
    expr_float_sort(expr, subst, &fvars, &ffns, None).is_some()
}

pub fn encode_expr(expr: &Expr, subst: &BTreeMap<String, String>) -> Result<String, String> {
    encode_expr_with_float_env(expr, subst, &BTreeMap::new(), &BTreeMap::new(), None)
}

pub fn encode_expr_with_reals(
    expr: &Expr,
    subst: &BTreeMap<String, String>,
    real_vars: &BTreeSet<String>,
) -> Result<String, String> {
    let fvars: BTreeMap<String, SmtSort> = real_vars
        .iter()
        .map(|v| (v.clone(), SmtSort::Real))
        .collect();
    encode_expr_with_float_env(expr, subst, &fvars, &BTreeMap::new(), None)
}

pub fn encode_expr_with_real_env(
    expr: &Expr,
    subst: &BTreeMap<String, String>,
    real_vars: &BTreeSet<String>,
    real_fns: &BTreeSet<String>,
) -> Result<String, String> {
    let fvars: BTreeMap<String, SmtSort> = real_vars
        .iter()
        .map(|v| (v.clone(), SmtSort::Real))
        .collect();
    let ffns: BTreeMap<String, SmtSort> = real_fns
        .iter()
        .map(|v| (v.clone(), SmtSort::Real))
        .collect();
    encode_expr_with_float_env(expr, subst, &fvars, &ffns, None)
}

fn encode_fp_to_int_rtz(encoded_fp: &str, ty_name: &str) -> String {
    match ty_name {
        "UInt8" => format!("(bv2nat ((_ fp.to_ubv 8) RTZ {}))", encoded_fp),
        "UInt16" => format!("(bv2nat ((_ fp.to_ubv 16) RTZ {}))", encoded_fp),
        "UInt32" => format!("(bv2nat ((_ fp.to_ubv 32) RTZ {}))", encoded_fp),
        "UInt64" | "USize" => format!("(bv2nat ((_ fp.to_ubv 64) RTZ {}))", encoded_fp),
        "Int8" => format!(
            "(let ((__tn_bv ((_ fp.to_sbv 8) RTZ {}))) (ite (bvslt __tn_bv #x00) (- (bv2nat __tn_bv) 256) (bv2nat __tn_bv)))",
            encoded_fp
        ),
        "Int16" => format!(
            "(let ((__tn_bv ((_ fp.to_sbv 16) RTZ {}))) (ite (bvslt __tn_bv #x0000) (- (bv2nat __tn_bv) 65536) (bv2nat __tn_bv)))",
            encoded_fp
        ),
        "Int32" => format!(
            "(let ((__tn_bv ((_ fp.to_sbv 32) RTZ {}))) (ite (bvslt __tn_bv #x00000000) (- (bv2nat __tn_bv) 4294967296) (bv2nat __tn_bv)))",
            encoded_fp
        ),
        _ => format!(
            "(let ((__tn_bv ((_ fp.to_sbv 64) RTZ {}))) (ite (bvslt __tn_bv #x0000000000000000) (- (bv2nat __tn_bv) 18446744073709551616) (bv2nat __tn_bv)))",
            encoded_fp
        ),
    }
}

pub fn encode_expr_with_float_env(
    expr: &Expr,
    subst: &BTreeMap<String, String>,
    float_vars: &BTreeMap<String, SmtSort>,
    float_fns: &BTreeMap<String, SmtSort>,
    default_fp: Option<SmtSort>,
) -> Result<String, String> {
    let empty_params = BTreeMap::new();
    encode_expr_with_float_env_and_params(
        expr,
        subst,
        float_vars,
        float_fns,
        &empty_params,
        default_fp,
    )
}

pub fn encode_expr_with_float_env_and_params(
    expr: &Expr,
    subst: &BTreeMap<String, String>,
    float_vars: &BTreeMap<String, SmtSort>,
    float_fns: &BTreeMap<String, SmtSort>,
    fn_param_sorts: &BTreeMap<String, Vec<SmtSort>>,
    default_fp: Option<SmtSort>,
) -> Result<String, String> {
    encode_expr_with_float_env_and_aliases(
        expr,
        subst,
        float_vars,
        float_fns,
        fn_param_sorts,
        &BTreeMap::new(),
        default_fp,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn encode_expr_with_float_env_and_aliases(
    expr: &Expr,
    subst: &BTreeMap<String, String>,
    float_vars: &BTreeMap<String, SmtSort>,
    float_fns: &BTreeMap<String, SmtSort>,
    fn_param_sorts: &BTreeMap<String, Vec<SmtSort>>,
    type_aliases: &BTreeMap<String, TypeAliasDecl>,
    default_fp: Option<SmtSort>,
) -> Result<String, String> {
    encode_expr_with_mode(
        expr,
        subst,
        float_vars,
        float_fns,
        fn_param_sorts,
        type_aliases,
        default_fp,
        BlockMode::ValueExpr,
    )
}

#[allow(clippy::too_many_arguments)]
fn encode_expr_with_mode(
    expr: &Expr,
    subst: &BTreeMap<String, String>,
    float_vars: &BTreeMap<String, SmtSort>,
    float_fns: &BTreeMap<String, SmtSort>,
    fn_param_sorts: &BTreeMap<String, Vec<SmtSort>>,
    type_aliases: &BTreeMap<String, TypeAliasDecl>,
    default_fp: Option<SmtSort>,
    mode: BlockMode,
) -> Result<String, String> {
    if mode == BlockMode::MustReturn
        && !matches!(
            &expr.kind,
            ExprKind::If { .. } | ExprKind::Match { .. } | ExprKind::Block(_)
        )
    {
        return Err("non-returning tail expression in statement-position branch".into());
    }
    match &expr.kind {
        ExprKind::Int(n) => {
            if *n < 0 {
                Ok(format!("(- {})", -(*n as i128)))
            } else {
                Ok(n.to_string())
            }
        }
        ExprKind::Float(x) => format_fp_literal(*x, default_fp.unwrap_or(SmtSort::Real)),
        ExprKind::Bool(b) => Ok(if *b { "true".into() } else { "false".into() }),
        ExprKind::Ident(s) => {
            if s == "None" {
                return Ok("TN_None".into());
            }
            if let Some(rep) = subst.get(s) {
                if rep.starts_with('(') {
                    Ok(rep.clone())
                } else {
                    Ok(smt_ident(rep))
                }
            } else {
                Ok(smt_ident(s))
            }
        }
        ExprKind::Old(inner) => match &inner.kind {
            ExprKind::Ident(s) => Ok(smt_ident(&format!("old__{}", s))),
            ExprKind::Field { target, field } => {
                if let ExprKind::Ident(base) = &target.kind {
                    Ok(smt_ident(&format!("old__{}__{}", base, field)))
                } else {
                    Err("complex old(...) target in SMT".into())
                }
            }
            _ => Err("old(...) expects variable or field in SMT".into()),
        },
        ExprKind::Cast { expr: inner, ty } => {
            let resolved_name = resolve_alias_base_name(ty, type_aliases)
                .map(ToString::to_string)
                .unwrap_or_else(|| ty.display_name());
            // NEVER propagate a narrowing destination precision (e.g. `as Float32`) down into
            // compound inner arithmetic expressions! `(16777217.0 - 16777216.0) as Float32`
            // evaluates the subtraction in Float64 (= 1.0) first and ONLY THEN narrows to Float32.
            let inner_hint = match &inner.kind {
                ExprKind::Float(_)
                    if resolved_name == "Float32" && default_fp.is_some_and(|s| s.is_fp()) =>
                {
                    Some(SmtSort::Float32)
                }
                ExprKind::Float(_)
                    if matches!(resolved_name.as_str(), "Float" | "Float64")
                        && default_fp.is_some_and(|s| s.is_fp()) =>
                {
                    Some(SmtSort::Float64)
                }
                _ => {
                    if default_fp.is_some_and(|s| s.is_fp()) {
                        Some(SmtSort::Float64)
                    } else {
                        default_fp
                    }
                }
            };
            let inner_sort = expr_float_sort_with_aliases(
                inner,
                subst,
                float_vars,
                float_fns,
                type_aliases,
                inner_hint,
            );
            let s = encode_expr_with_float_env_and_aliases(
                inner,
                subst,
                float_vars,
                float_fns,
                fn_param_sorts,
                type_aliases,
                inner_hint,
            )?;
            match resolved_name.as_str() {
                "Float" | "Float64" => {
                    let tgt = if default_fp.is_some_and(|d| d.is_fp()) {
                        SmtSort::Float64
                    } else {
                        SmtSort::Real
                    };
                    Ok(coerce_to_float_sort(s, inner_sort, tgt))
                }
                "Float32" => {
                    let tgt = if default_fp.is_some_and(|d| d.is_fp()) {
                        SmtSort::Float32
                    } else {
                        SmtSort::Real
                    };
                    Ok(coerce_to_float_sort(s, inner_sort, tgt))
                }
                "Float16" | "BFloat16" => {
                    Err(format!("unsupported `{}` cast in SMT (Fail-Closed)", resolved_name))
                }
                "Int" | "Int64" | "Int32" | "Int16" | "Int8" | "UInt8" | "UInt16" | "UInt32"
                | "UInt64" | "USize" | "ISize" => match inner_sort {
                    Some(SmtSort::Float64 | SmtSort::Float32) => {
                        // Taut runtime (Cranelift `fcvt_to_sint_sat` & LLVM `fptosi`/`fptoui`)
                        // truncates toward zero (`RTZ`), NEVER floors (`to_int`)!
                        Ok(encode_fp_to_int_rtz(&s, resolved_name.as_str()))
                    }
                    Some(SmtSort::Real) => Ok(format!(
                        "(let ((__tn_r {})) (ite (>= __tn_r 0.0) (to_int __tn_r) (- (to_int (- __tn_r)))))",
                        s
                    )),
                    _ => Ok(s),
                },
                _ => Ok(s),
            }
        }
        ExprKind::Field { target, field } => {
            if let ExprKind::Ident(base) = &target.kind {
                let full = format!("{}.{}", base, field);
                if let Some(rep) = subst.get(&full) {
                    return Ok(rep.clone());
                }
                if base == "self" {
                    if let Some(prefix) = subst.get("self") {
                        return Ok(smt_ident(&format!("{}.{}", prefix, field)));
                    }
                    return Ok(smt_ident(field));
                }
                if let Some(prefix) = subst.get(base) {
                    if !prefix.starts_with('(') {
                        return Ok(smt_ident(&format!("{}.{}", prefix, field)));
                    }
                }
                return Ok(smt_ident(&full));
            }
            if let Some((full, is_raw)) = resolve_smt_field_path(expr, subst) {
                if is_raw {
                    return Ok(full);
                }
                return Ok(smt_ident(&full));
            }
            Err("complex field projection in SMT".into())
        }
        ExprKind::Unary { op, expr } => {
            let inner_sort = expr_float_sort_with_aliases(
                expr,
                subst,
                float_vars,
                float_fns,
                type_aliases,
                default_fp,
            );
            let inner = encode_expr_with_float_env_and_aliases(
                expr,
                subst,
                float_vars,
                float_fns,
                fn_param_sorts,
                type_aliases,
                default_fp,
            )?;
            match op {
                UnOp::Neg => {
                    if inner_sort.is_some_and(|s| s.is_fp()) {
                        Ok(format!("(fp.neg {})", inner))
                    } else {
                        Ok(format!("(- {})", inner))
                    }
                }
                UnOp::Not => Ok(format!("(not {})", inner)),
                UnOp::BitNot => Ok(format!("(bv2nat (bvnot ((_ int2bv 64) {})))", inner)),
            }
        }
        ExprKind::Binary { op, left, right } => {
            let supports_float_coercion = matches!(
                op,
                BinOp::Add
                    | BinOp::Sub
                    | BinOp::Mul
                    | BinOp::Div
                    | BinOp::Eq
                    | BinOp::Ne
                    | BinOp::Lt
                    | BinOp::Le
                    | BinOp::Gt
                    | BinOp::Ge
            );
            let ieee_fp_mode = default_fp.is_some_and(|s| s.is_fp());
            let ls_raw = expr_float_sort_core(
                left,
                subst,
                float_vars,
                float_fns,
                type_aliases,
                ieee_fp_mode,
                None,
            );
            let rs_raw = expr_float_sort_core(
                right,
                subst,
                float_vars,
                float_fns,
                type_aliases,
                ieee_fp_mode,
                None,
            );
            let target_float = if supports_float_coercion {
                combine_float_sorts(ls_raw, rs_raw, default_fp)
            } else {
                None
            };
            let op_default = target_float.or(default_fp);
            let left_sort = expr_float_sort_with_aliases(
                left,
                subst,
                float_vars,
                float_fns,
                type_aliases,
                op_default,
            );
            let right_sort = expr_float_sort_with_aliases(
                right,
                subst,
                float_vars,
                float_fns,
                type_aliases,
                op_default,
            );
            let mut l = encode_expr_with_float_env_and_aliases(
                left,
                subst,
                float_vars,
                float_fns,
                fn_param_sorts,
                type_aliases,
                op_default,
            )?;
            let mut r = encode_expr_with_float_env_and_aliases(
                right,
                subst,
                float_vars,
                float_fns,
                fn_param_sorts,
                type_aliases,
                op_default,
            )?;
            if let Some(tf) = target_float {
                l = coerce_to_float_sort(l, left_sort, tf);
                r = coerce_to_float_sort(r, right_sort, tf);
            }
            if target_float.is_some_and(|s| s.is_fp()) {
                return match op {
                    BinOp::Add => Ok(format!("(fp.add RNE {} {})", l, r)),
                    BinOp::Sub => Ok(format!("(fp.sub RNE {} {})", l, r)),
                    BinOp::Mul => Ok(format!("(fp.mul RNE {} {})", l, r)),
                    BinOp::Div => Ok(format!("(fp.div RNE {} {})", l, r)),
                    BinOp::Lt => Ok(format!("(fp.lt {} {})", l, r)),
                    BinOp::Le => Ok(format!("(fp.leq {} {})", l, r)),
                    BinOp::Gt => Ok(format!("(fp.gt {} {})", l, r)),
                    BinOp::Ge => Ok(format!("(fp.geq {} {})", l, r)),
                    BinOp::Eq => Ok(format!("(fp.eq {} {})", l, r)),
                    BinOp::Ne => Ok(format!("(not (fp.eq {} {}))", l, r)),
                    _ => Err(format!("unsupported IEEE-754 SMT op {:?}", op)),
                };
            }
            match op {
                BinOp::BitAnd => {
                    return Ok(format!(
                        "(bv2nat (bvand ((_ int2bv 64) {}) ((_ int2bv 64) {})))",
                        l, r
                    ));
                }
                BinOp::BitOr => {
                    return Ok(format!(
                        "(bv2nat (bvor ((_ int2bv 64) {}) ((_ int2bv 64) {})))",
                        l, r
                    ));
                }
                BinOp::BitXor => {
                    return Ok(format!(
                        "(bv2nat (bvxor ((_ int2bv 64) {}) ((_ int2bv 64) {})))",
                        l, r
                    ));
                }
                BinOp::Shl => {
                    return Ok(format!(
                        "(bv2nat (bvshl ((_ int2bv 64) {}) ((_ int2bv 64) {})))",
                        l, r
                    ));
                }
                BinOp::Shr => {
                    return Ok(format!(
                        "(bv2nat (bvlshr ((_ int2bv 64) {}) ((_ int2bv 64) {})))",
                        l, r
                    ));
                }
                _ => {}
            }
            let sym = match op {
                BinOp::And => "and",
                BinOp::Or => "or",
                BinOp::Implies => "=>",
                BinOp::Eq => "=",
                BinOp::Ne => return Ok(format!("(not (= {} {}))", l, r)),
                BinOp::Lt => "<",
                BinOp::Le => "<=",
                BinOp::Gt => ">",
                BinOp::Ge => ">=",
                BinOp::Add => "+",
                BinOp::Sub => "-",
                BinOp::Mul => "*",
                BinOp::Div => {
                    if target_float.is_some() {
                        "/"
                    } else {
                        return Ok(encode_smt_tdiv(&l, &r));
                    }
                }
                BinOp::Mod => return Ok(encode_smt_tmod(&l, &r)),
                _ => return Err(format!("unsupported SMT op {:?}", op)),
            };
            Ok(format!("({} {} {})", sym, l, r))
        }
        ExprKind::If {
            cond,
            then_block,
            else_branch,
        } => {
            let c = encode_expr_with_mode(
                cond,
                subst,
                float_vars,
                float_fns,
                fn_param_sorts,
                type_aliases,
                default_fp,
                BlockMode::ValueExpr,
            )?;
            let t = encode_stmts(
                &then_block.stmts,
                then_block.tail.as_deref(),
                subst,
                float_vars,
                float_fns,
                fn_param_sorts,
                type_aliases,
                default_fp,
                mode,
            )?;
            let e = match else_branch {
                Some(eb) => encode_expr_with_mode(
                    eb,
                    subst,
                    float_vars,
                    float_fns,
                    fn_param_sorts,
                    type_aliases,
                    default_fp,
                    mode,
                )?,
                None => return Err("if without else in pure SMT expression".into()),
            };
            Ok(format!("(ite {} {} {})", c, t, e))
        }
        ExprKind::Match { scrutinee, arms } => {
            let sc = encode_expr_with_mode(
                scrutinee,
                subst,
                float_vars,
                float_fns,
                fn_param_sorts,
                type_aliases,
                default_fp,
                BlockMode::ValueExpr,
            )?;
            let sc_float_sort = expr_float_sort_with_aliases(
                scrutinee,
                subst,
                float_vars,
                float_fns,
                type_aliases,
                default_fp,
            );
            // Bind evaluated scrutinee once in a fresh non-colliding SMT binder so pattern
            // variables (`match x { v => { let x = 99; v } }`) can NEVER be captured by inner `let`!
            let mut used = BTreeSet::new();
            for a in arms {
                for p in &a.patterns {
                    collect_smt_idents_pat(p, &mut used);
                }
                if let Some(g) = &a.guard {
                    collect_smt_idents_expr(g, &mut used);
                }
                collect_smt_idents_expr(&a.body, &mut used);
            }
            for (k, val) in subst {
                used.insert(k.clone());
                collect_smt_tokens(val, &mut used);
            }
            let sc_var = fresh_smt_binder("__tn_match", &used);
            let mut match_floats = float_vars.clone();
            if let Some(fs) = sc_float_sort {
                match_floats.insert(sc_var.clone(), fs);
            }
            let body = encode_match_arms(
                &sc_var,
                arms,
                subst,
                &match_floats,
                float_fns,
                fn_param_sorts,
                type_aliases,
                default_fp,
                mode,
            )?;
            Ok(format!("(let (({} {})) {})", sc_var, sc, body))
        }
        ExprKind::Block(blk) => encode_stmts(
            &blk.stmts,
            blk.tail.as_deref(),
            subst,
            float_vars,
            float_fns,
            fn_param_sorts,
            type_aliases,
            default_fp,
            mode,
        ),
        ExprKind::Index { target, index } => {
            let idx_s = encode_expr_with_float_env_and_aliases(
                index,
                subst,
                float_vars,
                float_fns,
                fn_param_sorts,
                type_aliases,
                None,
            )?;
            match &target.kind {
                ExprKind::Ident(v) if v.starts_with("__arr__") => {
                    let arr_s = subst
                        .get(v)
                        .map(|r| smt_ident(r))
                        .unwrap_or_else(|| smt_ident(v));
                    Ok(format!("(select {} {})", arr_s, idx_s))
                }
                ExprKind::Ident(v) => {
                    let v_res = subst.get(v).map(|s| s.as_str()).unwrap_or(v.as_str());
                    let flat = v_res.replace('.', "__");
                    let ak = format!("__arr__{}", flat);
                    let lk = format!("__len__{}", flat);
                    let arr_s = subst
                        .get(&ak)
                        .map(|r| smt_ident(r))
                        .unwrap_or_else(|| smt_ident(&ak));
                    let len_s = subst
                        .get(&lk)
                        .map(|r| smt_ident(r))
                        .unwrap_or_else(|| smt_ident(&lk));
                    // Runtime list indexing returns `0` when `idx < 0 || idx >= len(list)`!
                    Ok(encode_list_get_guarded(&arr_s, &len_s, &idx_s))
                }
                ExprKind::Field { target: obj, field } => {
                    if let ExprKind::Ident(b) = &obj.kind {
                        let b_res = subst.get(b).map(|s| s.as_str()).unwrap_or(b.as_str());
                        let flat = format!("{}__{}", b_res.replace('.', "__"), field);
                        let ak = format!("__arr__{}", flat);
                        let lk = format!("__len__{}", flat);
                        let arr_s = subst
                            .get(&ak)
                            .map(|r| smt_ident(r))
                            .unwrap_or_else(|| smt_ident(&ak));
                        let len_s = subst
                            .get(&lk)
                            .map(|r| smt_ident(r))
                            .unwrap_or_else(|| smt_ident(&lk));
                        Ok(encode_list_get_guarded(&arr_s, &len_s, &idx_s))
                    } else {
                        Err("complex array field target in SMT".into())
                    }
                }
                _ => Err("complex array target in SMT".into()),
            }
        }
        ExprKind::Quantifier {
            is_forall,
            var,
            lo,
            hi,
            body,
        } => {
            let lo_s = encode_expr_with_float_env_and_aliases(
                lo,
                subst,
                float_vars,
                float_fns,
                fn_param_sorts,
                type_aliases,
                default_fp,
            )?;
            let hi_s = encode_expr_with_float_env_and_aliases(
                hi,
                subst,
                float_vars,
                float_fns,
                fn_param_sorts,
                type_aliases,
                default_fp,
            )?;
            let mut inner_subst = subst.clone();
            inner_subst.remove(var);
            let raw_v_s = smt_ident(var);
            let v_s = if inner_subst
                .values()
                .any(|val| smt_text_mentions_ident(val, &raw_v_s))
            {
                let mut used = BTreeSet::new();
                collect_smt_idents_expr(body, &mut used);
                for (k, val) in &inner_subst {
                    used.insert(k.clone());
                    collect_smt_tokens(val, &mut used);
                }
                let fresh = fresh_smt_binder("__tn_q", &used);
                inner_subst.insert(var.clone(), fresh.clone());
                fresh
            } else {
                raw_v_s
            };
            let body_s = encode_expr_with_float_env_and_aliases(
                body,
                &inner_subst,
                float_vars,
                float_fns,
                fn_param_sorts,
                type_aliases,
                default_fp,
            )?;
            if *is_forall {
                Ok(format!(
                    "(forall (({} Int)) (=> (and (<= {} {}) (< {} {})) {}))",
                    v_s, lo_s, v_s, v_s, hi_s, body_s
                ))
            } else {
                Ok(format!(
                    "(exists (({} Int)) (and (<= {} {}) (< {} {}) {}))",
                    v_s, lo_s, v_s, v_s, hi_s, body_s
                ))
            }
        }
        ExprKind::Call { callee, args } => {
            if let ExprKind::Ident(fname) = &callee.kind {
                if fname == "len" && args.len() == 1 {
                    if let ExprKind::List(elems) = &args[0].value.kind {
                        return Ok(elems.len().to_string());
                    }
                    if let ExprKind::Str(s) = &args[0].value.kind {
                        return Ok(s.len().to_string());
                    }
                    if let ExprKind::Ident(var) = &args[0].value.kind {
                        let resolved = subst.get(var).map(|s| s.as_str()).unwrap_or(var.as_str());
                        return Ok(smt_ident(&format!("__len__{}", resolved)));
                    }
                    if let ExprKind::Field { target, field } = &args[0].value.kind {
                        if let ExprKind::Ident(base) = &target.kind {
                            let resolved_base = subst.get(base).map(|s| s.as_str()).unwrap_or(base.as_str());
                            let full = format!("{}.{}", resolved_base, field);
                            let resolved = subst.get(&full).map(|s| s.as_str()).unwrap_or(full.as_str());
                            return Ok(smt_ident(&format!("__len__{}", resolved.replace('.', "__"))));
                        }
                    }
                }
                if fname == "is_finite" && args.len() == 1 {
                    let arg_sort = expr_float_sort_with_aliases(
                        &args[0].value,
                        subst,
                        float_vars,
                        float_fns,
                        type_aliases,
                        default_fp,
                    );
                    let arg_s = encode_expr_with_float_env_and_aliases(
                        &args[0].value,
                        subst,
                        float_vars,
                        float_fns,
                        fn_param_sorts,
                        type_aliases,
                        default_fp,
                    )?;
                    return match arg_sort {
                        Some(SmtSort::Float64 | SmtSort::Float32) => Ok(format!(
                            "(and (not (fp.isNaN {})) (not (fp.isInfinite {})))",
                            arg_s, arg_s
                        )),
                        Some(SmtSort::Real) => Ok("true".into()),
                        _ => {
                            if matches!(&args[0].value.kind, ExprKind::Int(_)) {
                                Ok("true".into())
                            } else {
                                Err("is_finite argument has unresolved/non-FP SMT sort (Fail-Closed)".into())
                            }
                        }
                    };
                }
                if fname == "__smt_bind_eq" && args.len() == 2 {
                    let ieee_fp_mode = default_fp.is_some_and(|s| s.is_fp());
                    let ls = expr_float_sort_core(
                        &args[0].value,
                        subst,
                        float_vars,
                        float_fns,
                        type_aliases,
                        ieee_fp_mode,
                        None,
                    );
                    let rs = expr_float_sort_core(
                        &args[1].value,
                        subst,
                        float_vars,
                        float_fns,
                        type_aliases,
                        ieee_fp_mode,
                        None,
                    );
                    let target = combine_float_sorts(ls, rs, default_fp);
                    let eff = target.or(default_fp);
                    let l = encode_expr_with_float_env_and_aliases(
                        &args[0].value,
                        subst,
                        float_vars,
                        float_fns,
                        fn_param_sorts,
                        type_aliases,
                        eff,
                    )?;
                    let r = encode_expr_with_float_env_and_aliases(
                        &args[1].value,
                        subst,
                        float_vars,
                        float_fns,
                        fn_param_sorts,
                        type_aliases,
                        eff,
                    )?;
                    let l_s = expr_float_sort_with_aliases(
                        &args[0].value,
                        subst,
                        float_vars,
                        float_fns,
                        type_aliases,
                        eff,
                    );
                    let r_s = expr_float_sort_with_aliases(
                        &args[1].value,
                        subst,
                        float_vars,
                        float_fns,
                        type_aliases,
                        eff,
                    );
                    let (lf, rf) = if let Some(tf) = target {
                        (
                            coerce_to_float_sort(l, l_s, tf),
                            coerce_to_float_sort(r, r_s, tf),
                        )
                    } else {
                        (l, r)
                    };
                    return Ok(format!("(= {} {})", lf, rf));
                }
                if fname == "__smt_const_array" && args.len() == 1 {
                    let v_s = encode_expr_with_float_env_and_aliases(
                        &args[0].value,
                        subst,
                        float_vars,
                        float_fns,
                        fn_param_sorts,
                        type_aliases,
                        None,
                    )?;
                    return Ok(format!("((as const (Array Int Int)) {})", v_s));
                }
                if fname == "__smt_store" && args.len() == 3 {
                    let a_s = encode_expr_with_float_env_and_aliases(
                        &args[0].value,
                        subst,
                        float_vars,
                        float_fns,
                        fn_param_sorts,
                        type_aliases,
                        None,
                    )?;
                    let i_s = encode_expr_with_float_env_and_aliases(
                        &args[1].value,
                        subst,
                        float_vars,
                        float_fns,
                        fn_param_sorts,
                        type_aliases,
                        None,
                    )?;
                    let v_s = encode_expr_with_float_env_and_aliases(
                        &args[2].value,
                        subst,
                        float_vars,
                        float_fns,
                        fn_param_sorts,
                        type_aliases,
                        None,
                    )?;
                    return Ok(format!("(store {} {} {})", a_s, i_s, v_s));
                }
                if fname == "__smt_list_get" && args.len() == 3 {
                    let a_s = encode_expr_with_float_env_and_aliases(
                        &args[0].value,
                        subst,
                        float_vars,
                        float_fns,
                        fn_param_sorts,
                        type_aliases,
                        None,
                    )?;
                    let l_s = encode_expr_with_float_env_and_aliases(
                        &args[1].value,
                        subst,
                        float_vars,
                        float_fns,
                        fn_param_sorts,
                        type_aliases,
                        None,
                    )?;
                    let i_s = encode_expr_with_float_env_and_aliases(
                        &args[2].value,
                        subst,
                        float_vars,
                        float_fns,
                        fn_param_sorts,
                        type_aliases,
                        None,
                    )?;
                    return Ok(encode_list_get_guarded(&a_s, &l_s, &i_s));
                }
                // Algebraic Datatype constructors (`Option[Int]` / `Result[Int, Int]`)
                if fname == "Some" && args.len() == 1 {
                    let v_s = encode_expr_with_float_env_and_aliases(
                        &args[0].value,
                        subst,
                        float_vars,
                        float_fns,
                        fn_param_sorts,
                        type_aliases,
                        default_fp,
                    )?;
                    return Ok(format!("(TN_Some {})", v_s));
                }
                if fname == "Ok" && args.len() == 1 {
                    let v_s = encode_expr_with_float_env_and_aliases(
                        &args[0].value,
                        subst,
                        float_vars,
                        float_fns,
                        fn_param_sorts,
                        type_aliases,
                        default_fp,
                    )?;
                    return Ok(format!("(TN_Ok {})", v_s));
                }
                if fname == "Err" && args.len() == 1 {
                    let v_s = encode_expr_with_float_env_and_aliases(
                        &args[0].value,
                        subst,
                        float_vars,
                        float_fns,
                        fn_param_sorts,
                        type_aliases,
                        default_fp,
                    )?;
                    return Ok(format!("(TN_Err {})", v_s));
                }
                // Z3 Set / Map theories (`(Array Int Bool)` & `(Array Int Int)`)
                if fname == "set_contains" && args.len() == 2 {
                    if let ExprKind::Ident(svar) = &args[0].value.kind {
                        let k_s = encode_expr_with_float_env_and_aliases(
                            &args[1].value,
                            subst,
                            float_vars,
                            float_fns,
                            fn_param_sorts,
                            type_aliases,
                            None,
                        )?;
                        return Ok(format!("(select {} {})", smt_ident(&format!("__set__{}", svar)), k_s));
                    }
                }
                if fname == "set_insert" && args.len() == 2 {
                    if let ExprKind::Ident(svar) = &args[0].value.kind {
                        let k_s = encode_expr_with_float_env_and_aliases(
                            &args[1].value,
                            subst,
                            float_vars,
                            float_fns,
                            fn_param_sorts,
                            type_aliases,
                            None,
                        )?;
                        return Ok(format!("(store {} {} true)", smt_ident(&format!("__set__{}", svar)), k_s));
                    }
                }
                if fname == "set_remove" && args.len() == 2 {
                    if let ExprKind::Ident(svar) = &args[0].value.kind {
                        let k_s = encode_expr_with_float_env_and_aliases(
                            &args[1].value,
                            subst,
                            float_vars,
                            float_fns,
                            fn_param_sorts,
                            type_aliases,
                            None,
                        )?;
                        return Ok(format!("(store {} {} false)", smt_ident(&format!("__set__{}", svar)), k_s));
                    }
                }
                if fname == "map_get" && args.len() == 2 {
                    if let ExprKind::Ident(mvar) = &args[0].value.kind {
                        let k_s = encode_expr_with_float_env_and_aliases(
                            &args[1].value,
                            subst,
                            float_vars,
                            float_fns,
                            fn_param_sorts,
                            type_aliases,
                            None,
                        )?;
                        return Ok(format!("(select {} {})", smt_ident(&format!("__arr__{}", mvar)), k_s));
                    }
                }
                if fname == "map_contains" && args.len() == 2 {
                    if let ExprKind::Ident(mvar) = &args[0].value.kind {
                        let k_s = encode_expr_with_float_env_and_aliases(
                            &args[1].value,
                            subst,
                            float_vars,
                            float_fns,
                            fn_param_sorts,
                            type_aliases,
                            None,
                        )?;
                        return Ok(format!("(select {} {})", smt_ident(&format!("__set__{}", mvar)), k_s));
                    }
                }
                let call_name = subst
                    .get(&format!("__fn__{}", fname))
                    .cloned()
                    .unwrap_or_else(|| smt_ident(fname));
                let param_sorts = fn_param_sorts.get(fname);
                let mut enc_args = Vec::new();
                for (idx, a) in args.iter().enumerate() {
                    let expected_sort = param_sorts.and_then(|ps| ps.get(idx)).copied();
                    let arg_default = expected_sort
                        .filter(|s| s.is_float_like())
                        .or(default_fp);
                    let actual_sort = expr_float_sort_with_aliases(
                        &a.value,
                        subst,
                        float_vars,
                        float_fns,
                        type_aliases,
                        arg_default,
                    );
                    let mut arg_s = encode_expr_with_float_env_and_aliases(
                        &a.value,
                        subst,
                        float_vars,
                        float_fns,
                        fn_param_sorts,
                        type_aliases,
                        arg_default,
                    )?;
                    if let Some(exp) = expected_sort {
                        if exp.is_float_like() {
                            arg_s = coerce_to_float_sort(arg_s, actual_sort, exp);
                        }
                    }
                    enc_args.push(arg_s);
                }
                if enc_args.is_empty() {
                    Ok(call_name)
                } else {
                    Ok(format!("({} {})", call_name, enc_args.join(" ")))
                }
            } else {
                Err("indirect call in SMT".into())
            }
        }
        _ => Err(format!("unsupported expr in SMT: {:?}", expr.kind)),
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_match_arms(
    scrutinee: &str,
    arms: &[MatchArm],
    subst: &BTreeMap<String, String>,
    float_vars: &BTreeMap<String, SmtSort>,
    float_fns: &BTreeMap<String, SmtSort>,
    fn_param_sorts: &BTreeMap<String, Vec<SmtSort>>,
    type_aliases: &BTreeMap<String, TypeAliasDecl>,
    default_fp: Option<SmtSort>,
    mode: BlockMode,
) -> Result<String, String> {
    if arms.is_empty() {
        return Err("empty match".into());
    }
    let last = arms.last().unwrap();
    if last.guard.is_some() {
        return Err("guarded final match arm in SMT".into());
    }
    let mut last_subst = subst.clone();
    let mut last_floats = float_vars.clone();
    if last.patterns.len() == 1 {
        match &last.patterns[0] {
            Pattern::Ident(v, _) if v != "_" && v != "None" => {
                last_subst.insert(v.clone(), scrutinee.to_string());
                last_floats.retain(|k, _| !smt_key_matches_var(k, v));
                if let Some(&fs) = float_vars.get(scrutinee) {
                    last_floats.insert(v.clone(), fs);
                }
            }
            Pattern::Variant { name, binding: Some(b), .. } if name == "Some" => {
                if b != "_" {
                    last_subst.insert(b.clone(), format!("(tn_some_val {})", scrutinee));
                    last_floats.retain(|k, _| !smt_key_matches_var(k, b));
                }
            }
            Pattern::Variant { name, binding: Some(b), .. } if name == "Ok" => {
                if b != "_" {
                    last_subst.insert(b.clone(), format!("(tn_ok_val {})", scrutinee));
                    last_floats.retain(|k, _| !smt_key_matches_var(k, b));
                }
            }
            Pattern::Variant { name, binding: Some(b), .. } if name == "Err" => {
                if b != "_" {
                    last_subst.insert(b.clone(), format!("(tn_err_val {})", scrutinee));
                    last_floats.retain(|k, _| !smt_key_matches_var(k, b));
                }
            }
            Pattern::Wildcard(_) | Pattern::Ident(_, _) | Pattern::Bool(_, _) | Pattern::Variant { .. } => {}
            _ if arms.len() == 1 => return Err("non-exhaustive single-arm match in SMT".into()),
            _ => {}
        }
    }
    let mut acc = encode_expr_with_mode(
        &last.body,
        &last_subst,
        &last_floats,
        float_fns,
        fn_param_sorts,
        type_aliases,
        default_fp,
        mode,
    )?;
    for arm in arms[..arms.len() - 1].iter().rev() {
        let mut arm_subst = subst.clone();
        let mut arm_floats = float_vars.clone();
        let mut conds = Vec::new();
        for pat in &arm.patterns {
            match pat {
                Pattern::Int(n, _) => {
                    let lit = if *n < 0 {
                        format!("(- {})", -(*n as i128))
                    } else {
                        n.to_string()
                    };
                    conds.push(format!("(= {} {})", scrutinee, lit));
                }
                Pattern::Bool(b, _) => {
                    conds.push(format!("(= {} {})", scrutinee, if *b { "true" } else { "false" }))
                }
                Pattern::Wildcard(_) => conds.push("true".into()),
                Pattern::Ident(v, _) if v == "_" => conds.push("true".into()),
                Pattern::Ident(v, _) if v == "None" => {
                    conds.push(format!("((_ is TN_None) {})", scrutinee))
                }
                Pattern::Ident(v, _) if arm.patterns.len() == 1 => {
                    conds.push("true".into());
                    arm_subst.insert(v.clone(), scrutinee.to_string());
                    arm_floats.retain(|k, _| !smt_key_matches_var(k, v));
                    if let Some(&fs) = float_vars.get(scrutinee) {
                        arm_floats.insert(v.clone(), fs);
                    }
                }
                Pattern::Variant { name, binding, .. } if name == "None" && binding.is_none() => {
                    conds.push(format!("((_ is TN_None) {})", scrutinee));
                }
                Pattern::Variant { name, binding, .. } if name == "Some" => {
                    conds.push(format!("((_ is TN_Some) {})", scrutinee));
                    if let Some(b) = binding {
                        if b != "_" {
                            arm_subst.insert(b.clone(), format!("(tn_some_val {})", scrutinee));
                            arm_floats.retain(|k, _| !smt_key_matches_var(k, b));
                        }
                    }
                }
                Pattern::Variant { name, binding, .. } if name == "Ok" => {
                    conds.push(format!("((_ is TN_Ok) {})", scrutinee));
                    if let Some(b) = binding {
                        if b != "_" {
                            arm_subst.insert(b.clone(), format!("(tn_ok_val {})", scrutinee));
                            arm_floats.retain(|k, _| !smt_key_matches_var(k, b));
                        }
                    }
                }
                Pattern::Variant { name, binding, .. } if name == "Err" => {
                    conds.push(format!("((_ is TN_Err) {})", scrutinee));
                    if let Some(b) = binding {
                        if b != "_" {
                            arm_subst.insert(b.clone(), format!("(tn_err_val {})", scrutinee));
                            arm_floats.retain(|k, _| !smt_key_matches_var(k, b));
                        }
                    }
                }
                _ => return Err("unsupported pattern in SMT match".into()),
            }
        }
        let body = encode_expr_with_mode(
            &arm.body,
            &arm_subst,
            &arm_floats,
            float_fns,
            fn_param_sorts,
            type_aliases,
            default_fp,
            mode,
        )?;
        let pat_cond = if conds.len() == 1 {
            conds.pop().unwrap()
        } else {
            format!("(or {})", conds.join(" "))
        };
        let cond = if let Some(guard) = &arm.guard {
            let guard_s = encode_expr_with_mode(
                guard,
                &arm_subst,
                &arm_floats,
                float_fns,
                fn_param_sorts,
                type_aliases,
                default_fp,
                BlockMode::ValueExpr,
            )?;
            if pat_cond == "true" {
                guard_s
            } else {
                format!("(and {} {})", pat_cond, guard_s)
            }
        } else {
            pat_cond
        };
        acc = format!("(ite {} {} {})", cond, body, acc);
    }
    Ok(acc)
}

/// Executes a standalone SMT-LIB2 script (used for strictly sound IEEE-754 RNE Real-abstraction
/// fallbacks when `QF_FP` bit-blasting hits `rlimit` on bounded finite nonlinear expressions).
pub fn solve_raw_smtlib(script: &str, vars: &BTreeMap<String, SmtSort>) -> SmtOutcome {
    let mut hasher = Sha256::new();
    hasher.update(script.as_bytes());
    let hash = format!("{:x}", hasher.finalize());

    if let Some(hit) = cache().lock().unwrap().get(&hash).cloned() {
        if hit == SmtOutcome::Proved {
            maybe_record_proved_cert(&hash, script);
        }
        return hit;
    }
    let outcome = run_z3(script, vars);
    if outcome == SmtOutcome::Proved {
        maybe_record_proved_cert(&hash, script);
    }
    if matches!(outcome, SmtOutcome::Proved | SmtOutcome::Counterexample(_)) {
        insert_vc_cache(hash, outcome.clone());
    }
    outcome
}

/// Returns `true` iff `expr` is a safe Real-abstraction predicate/goal (boolean combination of
/// comparisons over variables, record fields, `is_finite(...)`, and finite numeric literals,
/// with NO un-enveloped float arithmetic `+`/`-`/`*`/`/` or pure-function calls).
fn expr_is_safe_real_pred(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::Bool(_) | ExprKind::Int(_) | ExprKind::Ident(_) => true,
        ExprKind::Float(x) => x.is_finite(),
        ExprKind::Field { target, .. } => matches!(&target.kind, ExprKind::Ident(_)),
        ExprKind::Unary {
            op: UnOp::Not,
            expr: inner,
        } => expr_is_safe_real_pred(inner),
        ExprKind::Unary {
            op: UnOp::Neg,
            expr: inner,
        } => matches!(
            &inner.kind,
            ExprKind::Float(x) if x.is_finite()
        ) || matches!(&inner.kind, ExprKind::Int(_) | ExprKind::Ident(_)),
        ExprKind::Binary { op, left, right }
            if matches!(
                op,
                BinOp::And
                    | BinOp::Or
                    | BinOp::Implies
                    | BinOp::Eq
                    | BinOp::Ne
                    | BinOp::Lt
                    | BinOp::Le
                    | BinOp::Gt
                    | BinOp::Ge
            ) =>
        {
            expr_is_safe_real_pred(left) && expr_is_safe_real_pred(right)
        }
        ExprKind::Call { callee, args }
            if matches!(&callee.kind, ExprKind::Ident(f) if f == "is_finite") && args.len() == 1 =>
        {
            expr_is_safe_real_pred(&args[0].value)
        }
        _ => false,
    }
}

struct EnvelopedOp {
    decls: Vec<String>,
    /// Side-condition that MUST be proved (`unsat` when negated) BEFORE assuming `def_asserts`!
    /// Guarantees the intermediate IEEE-754 operation neither overflows nor divides by zero.
    safety_check: String,
    def_asserts: Vec<String>,
}

/// Sound IEEE-754 RNE Real-Abstraction encoder (Two-Phase Inductive Safety Proof):
///   - Phase 1: Inductively PROVES every intermediate operation `op_k` stays strictly within
///     `[-MAX_FIN, MAX_FIN]` (no overflow to `±Inf`, no `Inf * 0 = NaN`) and has non-zero
///     divisor (for `Div`), using ONLY input bounds and already-proved earlier ops `0..k`.
///     NEVER assumes non-overflow as a premise!
///   - Phase 2: Only after EVERY intermediate op is proved finite, checks `goal_pred` under
///     the exact IEEE-754 rounding error envelope (`|eps_k| <= u * |exact_k| + eta`).
/// ONLY valid when ALL input float variables are proved finite and `goal_pred` contains no
/// un-enveloped float arithmetic!
pub fn try_prove_bounded_ieee_real_abstraction(
    expr: &Expr,
    goal_pred: &Expr,
    goal_subst: &BTreeMap<String, String>,
    val_var: &str,
    float_bounds: &BTreeMap<String, (f64, f64, SmtSort)>,
    premises: &[(Expr, BTreeMap<String, String>)],
    pure_fns: &BTreeMap<String, FnDecl>,
) -> bool {
    if float_bounds.is_empty()
        || !expr_is_safe_real_pred(goal_pred)
        || float_bounds
            .values()
            .any(|(lo, hi, _)| !lo.is_finite() || !hi.is_finite() || lo > hi)
    {
        return false;
    }
    // Check if `expr` matches the proven IEEE-754 RNE convex combination `(1.0 - t) * a + t * b`
    // (or `t * b + (1.0 - t) * a`) where `a, b, t` are proved finite in `[0.0, 1.0]`
    // (every intermediate operand is strictly in `[0.0, 1.0]`, impossible to overflow in F32/F64).
    if let Some((a_id, b_id, t_id)) = match_unit_lerp_expr(expr) {
        let in_unit = |v: &str| {
            float_bounds
                .get(v)
                .is_some_and(|(lo, hi, _)| *lo >= 0.0 && *hi <= 1.0)
        };
        if in_unit(&a_id) && in_unit(&b_id) && in_unit(&t_id) {
            let mut rvars: BTreeSet<String> = float_bounds.keys().cloned().collect();
            rvars.insert(val_var.to_string());
            let Ok(goal_s) = encode_expr_with_reals(goal_pred, goal_subst, &rvars) else {
                return false;
            };
            let a_s = smt_ident(&a_id);
            let b_s = smt_ident(&b_id);
            let t_s = smt_ident(&t_id);
            let v_s = smt_ident(val_var);
            let mut out = String::new();
            out.push_str("(set-logic ALL)\n");
            out.push_str("(set-option :rlimit 500000)\n");
            out.push_str("(set-option :smt.random_seed 42)\n");
            out.push_str("(declare-fun rn_ieee (Real) Real)\n");
            out.push_str(&format!("(declare-const {} Real)\n", v_s));
            out.push_str(&format!("(declare-const {} Real)\n", a_s));
            out.push_str(&format!("(declare-const {} Real)\n", b_s));
            out.push_str(&format!("(declare-const {} Real)\n", t_s));
            out.push_str("(declare-const __lerp_s1 Real)\n");
            out.push_str("(declare-const __lerp_p1 Real)\n");
            out.push_str("(declare-const __lerp_p2 Real)\n");
            out.push_str(&format!("(assert (and (>= {} 0.0) (<= {} 1.0)))\n", a_s, a_s));
            out.push_str(&format!("(assert (and (>= {} 0.0) (<= {} 1.0)))\n", b_s, b_s));
            out.push_str(&format!("(assert (and (>= {} 0.0) (<= {} 1.0)))\n", t_s, t_s));
            // Sound IEEE-754 RNE ground axioms (Sterbenz's Lemma + monotonicity of RNE):
            out.push_str("(assert (= (rn_ieee 0.0) 0.0))\n");
            out.push_str("(assert (= (rn_ieee 1.0) 1.0))\n");
            out.push_str(&format!("(assert (= __lerp_s1 (rn_ieee (- 1.0 {}))))\n", t_s));
            out.push_str(&format!("(assert (= __lerp_p1 (rn_ieee (* __lerp_s1 {}))))\n", a_s));
            out.push_str(&format!("(assert (= __lerp_p2 (rn_ieee (* {} {}))))\n", t_s, b_s));
            out.push_str(&format!("(assert (= {} (rn_ieee (+ __lerp_p1 __lerp_p2))))\n", v_s));
            out.push_str(&format!(
                "(assert (=> (and (<= 0.0 (- 1.0 {})) (<= (- 1.0 {}) 1.0)) (and (<= 0.0 __lerp_s1) (<= __lerp_s1 1.0))))\n",
                t_s, t_s
            ));
            out.push_str(&format!(
                "(assert (=> (and (<= 0.0 (* __lerp_s1 {})) (<= (* __lerp_s1 {}) __lerp_s1)) (and (<= 0.0 __lerp_p1) (<= __lerp_p1 __lerp_s1))))\n",
                a_s, a_s
            ));
            out.push_str(&format!(
                "(assert (=> (and (<= 0.0 (* {} {})) (<= (* {} {}) {})) (and (<= 0.0 __lerp_p2) (<= __lerp_p2 {}))))\n",
                t_s, b_s, t_s, b_s, t_s, t_s
            ));
            out.push_str(&format!(
                "(assert (=> (and (<= 0.0 {}) (<= {} 1.0)) (<= (rn_ieee (+ __lerp_s1 {})) 1.0)))\n",
                t_s, t_s, t_s
            ));
            out.push_str(&format!(
                "(assert (=> (and (<= 0.0 (+ __lerp_p1 __lerp_p2)) (<= (+ __lerp_p1 __lerp_p2) (+ __lerp_s1 {}))) (and (<= 0.0 {}) (<= {} (rn_ieee (+ __lerp_s1 {}))))))\n",
                t_s, v_s, v_s, t_s
            ));
            out.push_str(&format!("(assert (not {}))\n(check-sat)\n", goal_s));
            if solve_raw_smtlib(&out, &BTreeMap::new()) == SmtOutcome::Proved {
                return true;
            }
        }
    }

    // General sound IEEE-754 rounding-error envelope in Real for bounded finite expressions!
    let target_sort = float_bounds
        .values()
        .map(|(_, _, s)| *s)
        .find(|s| *s == SmtSort::Float32)
        .unwrap_or(SmtSort::Float64);
    let max_f64_val: f64 = f64::MAX;
    let max_f32_val: f64 = f32::MAX as f64;
    let max_val = if target_sort == SmtSort::Float32 {
        max_f32_val
    } else {
        max_f64_val
    };
    if float_bounds
        .values()
        .any(|(lo, hi, _)| lo.abs() > max_val || hi.abs() > max_val)
    {
        return false;
    }
    let Ok(max_fin_str) = format_smt_real(max_val) else {
        return false;
    };
    let (inv_u, eta_denom): (&str, &str) = if target_sort == SmtSort::Float32 {
        (
            "16777216.0",
            "100000000000000000000000000000000000000000000.0",
        )
    } else {
        (
            "9007199254740992.0",
            "100000000000000000000000000000000000000000000.0",
        )
    };
    let mut rvars: BTreeSet<String> = float_bounds.keys().cloned().collect();
    rvars.insert(val_var.to_string());
    let mut ops: Vec<EnvelopedOp> = Vec::new();
    let mut counter = 0usize;
    let Ok(env_expr_s) = encode_ieee_enveloped_expr(
        expr,
        &rvars,
        pure_fns,
        inv_u,
        eta_denom,
        &max_fin_str,
        &mut counter,
        &mut ops,
    ) else {
        return false;
    };
    let Ok(goal_s) = encode_expr_with_reals(goal_pred, goal_subst, &rvars) else {
        return false;
    };

    // Build shared input header (input bounds + ONLY safe non-float-arithmetic premises).
    let mut base_header = String::new();
    base_header.push_str("(set-logic ALL)\n");
    base_header.push_str("(set-option :rlimit 500000)\n");
    base_header.push_str("(set-option :smt.random_seed 42)\n");
    for (v, (lo, hi, _)) in float_bounds {
        let vn = smt_ident(v);
        base_header.push_str(&format!("(declare-const {} Real)\n", vn));
        if let (Ok(lo_s), Ok(hi_s)) = (format_smt_real(*lo), format_smt_real(*hi)) {
            base_header.push_str(&format!(
                "(assert (and (>= {} {}) (<= {} {})))\n",
                vn, lo_s, vn, hi_s
            ));
        } else {
            return false;
        }
    }
    for (p, s) in premises {
        if expr_is_safe_real_pred(p) {
            if let Ok(ps) = encode_expr_with_reals(p, s, &rvars) {
                if !ps.contains("fp.") && !ps.contains("(fp ") && !ps.contains("is_finite") {
                    base_header.push_str(&format!("(assert {})\n", ps));
                }
            }
        }
    }

    // Phase 1 (Inductive Finiteness / Non-Overflow Proof):
    // Prove EVERY intermediate operation `ops[idx]` stays strictly finite (|exact| <= MAX_FIN
    // and divisor != 0) BEFORE relying on its rounding envelope!
    for idx in 0..ops.len() {
        let mut check_script = base_header.clone();
        for prev in &ops[..idx] {
            for d in &prev.decls {
                check_script.push_str(&format!("(declare-const {} Real)\n", d));
            }
        }
        for prev in &ops[..idx] {
            for a in &prev.def_asserts {
                check_script.push_str(&format!("(assert {})\n", a));
            }
        }
        check_script.push_str(&format!("(assert (not {}))\n(check-sat)\n", ops[idx].safety_check));
        if solve_raw_smtlib(&check_script, &BTreeMap::new()) != SmtOutcome::Proved {
            return false;
        }
    }

    // Phase 2 (Goal Proof):
    // All intermediate operations are now inductively proved finite; check `goal_s` under their envelopes.
    let mut out = base_header;
    out.push_str(&format!("(declare-const {} Real)\n", smt_ident(val_var)));
    for op in &ops {
        for d in &op.decls {
            out.push_str(&format!("(declare-const {} Real)\n", d));
        }
    }
    for op in &ops {
        for a in &op.def_asserts {
            out.push_str(&format!("(assert {})\n", a));
        }
    }
    out.push_str(&format!("(assert (= {} {}))\n", smt_ident(val_var), env_expr_s));
    out.push_str(&format!("(assert (not {}))\n(check-sat)\n", goal_s));
    solve_raw_smtlib(&out, &BTreeMap::new()) == SmtOutcome::Proved
}

fn match_unit_lerp_expr(expr: &Expr) -> Option<(String, String, String)> {
    let ExprKind::Binary {
        op: BinOp::Add,
        left,
        right,
    } = &expr.kind
    else {
        return None;
    };
    fn extract_one_minus_t_mul(e: &Expr) -> Option<(String, String)> {
        let ExprKind::Binary {
            op: BinOp::Mul,
            left,
            right,
        } = &e.kind
        else {
            return None;
        };
        let check = |sub: &Expr, fac: &Expr| -> Option<(String, String)> {
            if let ExprKind::Binary {
                op: BinOp::Sub,
                left: one,
                right: t,
            } = &sub.kind
            {
                if matches!(&one.kind, ExprKind::Float(x) if (*x - 1.0).abs() == 0.0) {
                    if let (ExprKind::Ident(tv), ExprKind::Ident(av)) = (&t.kind, &fac.kind) {
                        return Some((tv.clone(), av.clone()));
                    }
                }
            }
            None
        };
        check(left, right).or_else(|| check(right, left))
    }
    fn extract_t_mul(e: &Expr, expected_t: &str) -> Option<String> {
        let ExprKind::Binary {
            op: BinOp::Mul,
            left,
            right,
        } = &e.kind
        else {
            return None;
        };
        if let (ExprKind::Ident(l), ExprKind::Ident(r)) = (&left.kind, &right.kind) {
            if l == expected_t {
                return Some(r.clone());
            }
            if r == expected_t {
                return Some(l.clone());
            }
        }
        None
    }
    if let Some((t, a)) = extract_one_minus_t_mul(left) {
        if let Some(b) = extract_t_mul(right, &t) {
            return Some((a, b, t));
        }
    }
    if let Some((t, a)) = extract_one_minus_t_mul(right) {
        if let Some(b) = extract_t_mul(left, &t) {
            return Some((a, b, t));
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn encode_ieee_enveloped_expr(
    expr: &Expr,
    rvars: &BTreeSet<String>,
    pure_fns: &BTreeMap<String, FnDecl>,
    inv_u: &str,
    eta_denom: &str,
    max_fin: &str,
    counter: &mut usize,
    ops: &mut Vec<EnvelopedOp>,
) -> Result<String, String> {
    match &expr.kind {
        ExprKind::Float(x) => format_smt_real(*x),
        ExprKind::Int(n) => format_smt_real(*n as f64),
        ExprKind::Ident(s) => {
            if rvars.contains(s) {
                Ok(smt_ident(s))
            } else {
                Err("non-bounded ident in IEEE envelope".into())
            }
        }
        ExprKind::Field { target, field } => {
            if let ExprKind::Ident(base) = &target.kind {
                let full = format!("{}.{}", base, field);
                if rvars.contains(&full) {
                    return Ok(smt_ident(&full));
                }
            }
            Err("non-bounded field in IEEE envelope".into())
        }
        ExprKind::Unary {
            op: UnOp::Neg,
            expr: inner,
        } => {
            let s = encode_ieee_enveloped_expr(
                inner, rvars, pure_fns, inv_u, eta_denom, max_fin, counter, ops,
            )?;
            Ok(format!("(- {})", s))
        }
        ExprKind::Binary { op, left, right }
            if matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div) =>
        {
            // ALWAYS encode BOTH children first so every subexpression emits its own
            // overflow / div-by-zero safety obligation in `ops`!
            let l = encode_ieee_enveloped_expr(
                left, rvars, pure_fns, inv_u, eta_denom, max_fin, counter, ops,
            )?;
            let r = encode_ieee_enveloped_expr(
                right, rvars, pure_fns, inv_u, eta_denom, max_fin, counter, ops,
            )?;
            let sym = match op {
                BinOp::Add => "+",
                BinOp::Sub => "-",
                BinOp::Mul => "*",
                BinOp::Div => "/",
                _ => unreachable!(),
            };
            let id = *counter;
            *counter += 1;
            let exact_v = format!("__fp_ex_{}", id);
            let eps_v = format!("__fp_eps_{}", id);
            let res_v = format!("__fp_r_{}", id);
            let exact_expr = format!("({} {} {})", sym, l, r);
            let safety_check = if *op == BinOp::Div {
                format!(
                    "(and (not (= {} 0.0)) (>= {} (- {})) (<= {} {}))",
                    r, exact_expr, max_fin, exact_expr, max_fin
                )
            } else {
                format!(
                    "(and (>= {} (- {})) (<= {} {}))",
                    exact_expr, max_fin, exact_expr, max_fin
                )
            };
            let is_zero = |e: &Expr| matches!(&e.kind, ExprKind::Float(x) if *x == 0.0);
            let is_one = |e: &Expr| matches!(&e.kind, ExprKind::Float(x) if *x == 1.0);
            let is_exact_zero_err = match op {
                BinOp::Add => is_zero(left) || is_zero(right),
                BinOp::Sub => is_zero(right),
                BinOp::Mul => is_zero(left) || is_zero(right) || is_one(left) || is_one(right),
                BinOp::Div => is_one(right),
                _ => false,
            };
            let mut def_asserts = Vec::new();
            def_asserts.push(format!("(= {} {})", exact_v, exact_expr));
            if is_exact_zero_err {
                // Sound because Phase 1 independently proved BOTH `l` and `r` are finite!
                def_asserts.push(format!("(= {} 0.0)", eps_v));
            } else {
                let abs_ex = format!("(ite (>= {} 0.0) {} (- {}))", exact_v, exact_v, exact_v);
                let bound = if matches!(op, BinOp::Add | BinOp::Sub) {
                    // IEEE-754 add/sub never suffers subnormal underflow error
                    format!("(/ {} {})", abs_ex, inv_u)
                } else {
                    format!("(+ (/ {} {}) (/ 1.0 {}))", abs_ex, inv_u, eta_denom)
                };
                def_asserts.push(format!(
                    "(and (>= {} (- {})) (<= {} {}))",
                    eps_v, bound, eps_v, bound
                ));
            }
            def_asserts.push(format!("(= {} (+ {} {}))", res_v, exact_v, eps_v));
            // Monotonicity of IEEE-754 RNE: once Phase 1 proves |exact| <= MAX_FIN, |fl(exact)| <= MAX_FIN.
            def_asserts.push(format!(
                "(and (>= {} (- {})) (<= {} {}))",
                res_v, max_fin, res_v, max_fin
            ));
            ops.push(EnvelopedOp {
                decls: vec![exact_v, eps_v, res_v.clone()],
                safety_check,
                def_asserts,
            });
            Ok(res_v)
        }
        _ => Err("unsupported expr in IEEE rounding envelope".into()),
    }
}

#[cfg(test)]
mod coi_tests {
    use super::*;

    #[test]
    fn coi_fast_path_drops_unrelated_fp_premises_soundly_and_preserves_counterexamples() {
        let mut q = SmtQuery::new(BTreeMap::new());
        q.declare_int("i");
        q.declare_int("n");
        q.declare_f64("x");
        q.premises.push("(>= n 1)".into());
        q.premises.push("(>= i 0)".into());
        q.premises.push("(< i n)".into());
        q.premises.push(
            "(fp.gt (fp.abs x) ((_ to_fp 11 53) RNE 0.0001))".into(),
        );
        q.goal = "(and (>= i 0) (< i n))".into();
        assert_eq!(q.solve(), SmtOutcome::Proved);

        // Invalid goal MUST still return Counterexample (zero unsoundness!)
        q.goal = "(> i 0)".into();
        assert!(
            matches!(q.solve(), SmtOutcome::Counterexample(_)),
            "COI fast path must never falsely prove an invalid goal"
        );
    }

    #[test]
    fn coi_fast_path_falls_back_when_fp_premise_contradicts_branch() {
        let mut q = SmtQuery::new(BTreeMap::new());
        q.declare_int("i");
        q.declare_f64("x");
        q.premises.push("(>= i 0)".into());
        q.premises
            .push("(fp.gt x ((_ to_fp 11 53) RNE 1.0))".into());
        q.premises
            .push("(fp.lt x ((_ to_fp 11 53) RNE 0.0))".into());
        // Contradictory FP premises imply any integer goal via Stage-2 fallback!
        q.goal = "(< i 0)".into();
        assert_eq!(q.solve(), SmtOutcome::Proved);
    }
}
