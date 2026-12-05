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

pub(super) const Z3_SIMPLIFIED_CHECK: &str = "(check-sat-using (then simplify solve-eqs smt))";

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
pub(super) fn without_z3_tuning(input: &[u8]) -> Option<Vec<u8>> {
    let text = std::str::from_utf8(input).ok()?;
    let clean: String = text.split_inclusive('\n').filter(|line| {
        let Some(command) = line.trim().strip_prefix("(set-option ").and_then(|s| s.strip_suffix(')')) else { return true };
        let mut args = command.split_ascii_whitespace();
        !matches!((args.next(), args.next(), args.next()), (Some(":timeout" | ":rlimit" | ":smt.random_seed"), Some(value), None) if value.parse::<u64>().is_ok())
    }).collect();
    (clean.len() != input.len()).then(|| clean.into_bytes())
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) fn replay_certificate(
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
    dir: &std::path::Path,
    solver: &str,
) -> Result<ProofAuditReport, String> {
    if solver == "kernel" {
        return crate::proof_kernel::verify_kernel_proof_bundle_dir(dir);
    }
    Err("independent SMT proof auditing requires a native z3/cvc5 binary (use `--solver kernel` in WASM)".into())
}

#[cfg(not(target_arch = "wasm32"))]
pub fn verify_proof_certificates_dir(
    dir: &std::path::Path,
    solver: &str,
) -> Result<ProofAuditReport, String> {
    if solver == "kernel" {
        return crate::proof_kernel::verify_kernel_proof_bundle_dir(dir);
    }
    if solver == "all" {
        let k_rep = crate::proof_kernel::verify_kernel_proof_bundle_dir(dir)?;
        let s_rep = verify_proof_certificates_dir(dir, "auto")?;
        let mut failed = k_rep.failed;
        failed.extend(s_rep.failed);
        return Ok(ProofAuditReport {
            ok: failed.is_empty(),
            solver: format!("{}+{}", k_rep.solver, s_rep.solver),
            total: k_rep.total + s_rep.total,
            verified: k_rep.verified + s_rep.verified,
            failed,
        });
    }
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

pub(super) fn maybe_record_proved_cert(hash: &str, script: &str) {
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

pub(super) const VC_CACHE_FILENAME: &str = "vc_cache_v8.tsv";
pub(super) const MAX_VC_DISK_ENTRIES: usize = 8192;

pub(super) fn disk_cache_path() -> Option<PathBuf> {
    #[cfg(target_arch = "wasm32")]
    {
        return None;
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        if taut_syntax::cache::disk_cache_disabled() {
            return None;
        }
        Some(taut_syntax::cache::smt_cache_dir().join(VC_CACHE_FILENAME))
    }
}

pub(super) fn encode_vc_tsv(map: &BTreeMap<String, SmtOutcome>) -> String {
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

pub(super) fn decode_vc_tsv(text: &str) -> BTreeMap<String, SmtOutcome> {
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

pub(super) fn prune_stale_vc_cache_files(dir: &std::path::Path) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    for ent in entries.flatten() {
        let name = ent.file_name();
        let s = name.to_string_lossy();
        if s.starts_with("vc_cache_v") && s != VC_CACHE_FILENAME && !s.ends_with(".tmp") {
            let _ = std::fs::remove_file(ent.path());
        }
    }
}

pub(super) fn cache() -> &'static Mutex<BTreeMap<String, SmtOutcome>> {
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

pub(super) fn persist_disk_cache(map: &BTreeMap<String, SmtOutcome>) {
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
pub(super) fn insert_vc_cache(hash: String, outcome: SmtOutcome) {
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
    /// When `true`, marks an optimization-only query (e.g. speculative bounds-check elision)
    /// where returning `Unknown`/`Counterexample` safely falls back to a runtime check.
    /// Avoids multi-second nonlinear retries on unprovable speculative checks while keeping
    /// mandatory contract verification at full solver budget.
    pub speculative: bool,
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
    pub(super) fn as_str(self) -> &'static str {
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


mod encode;
mod query;
mod real_abs;
mod z3_driver;

pub use encode::*;
pub use real_abs::try_prove_bounded_ieee_real_abstraction;
pub use z3_driver::{run_z3_oneshot, solve_raw_smtlib};
use z3_driver::*;
