//! Pure-WASM Taut compiler, static verifier, Shared-MIR evaluator, and model checker.
//!
//! Compiles directly to `wasm32-unknown-unknown` with zero server backend and zero
//! JS-bindgen dependencies. Exposes a tiny linear-memory UTF-8 JSON ABI:
//! - `taut_wasm_alloc(len: usize) -> *mut u8`
//! - `taut_wasm_free(ptr: *mut u8, len: usize)`
//! - `taut_wasm_exec(req_ptr: *const u8, req_len: usize, out_ptr: *mut u32, out_len: *mut u32) -> i32`

use serde::{Deserialize, Serialize};
use std::alloc::{Layout, alloc, dealloc};
use std::collections::BTreeMap;
use taut_mir::{eval_mir_fn_with_output, format_mir, lower_program_to_mir, verify_mir_program};
use taut_syntax::{
    Item, LayoutEngine, Program, eval_cfg_attrs, expand_comptime_and_macros, expand_derives,
    format_taut_source, parse, parse_with_file_id, virtual_std::resolve_virtual_std_imports,
};
use taut_verify::{
    Diagnostic, ModelCheckCaseResult, ProofTier, check_program, check_program_protocols,
    ghost::check_ghost_field_non_interference, render_program_quint_specs,
    render_program_tla_specs,
};

#[derive(Debug, Deserialize)]
struct PlaygroundRequest {
    action: String,
    #[serde(default)]
    source: String,
    #[serde(default)]
    filename: Option<String>,
    #[serde(default)]
    entry: Option<String>,
}

#[derive(Debug, Serialize)]
struct ParseErrorOut {
    message: String,
    line: usize,
    col: usize,
    start: usize,
    end: usize,
}

#[derive(Debug, Serialize)]
struct ProofOut {
    obligation: String,
    tier: String,
    line: usize,
    col: usize,
}

#[derive(Debug, Serialize)]
struct DiagnosticOut {
    code: String,
    message: String,
    line: usize,
    col: usize,
    notes: Vec<String>,
    counterexample: BTreeMap<String, String>,
    wasm_smt_deferred: bool,
}

#[derive(Debug, Serialize)]
struct GhostErasureRecordOut {
    record: String,
    total_fields: usize,
    runtime_fields: usize,
    ghost_fields: Vec<String>,
    runtime_size_bytes: Option<usize>,
    runtime_align_bytes: Option<usize>,
}

#[derive(Debug, Serialize)]
struct TlaSpecOut {
    name: String,
    tla: String,
    cfg: String,
}

#[derive(Debug, Serialize)]
struct QuintSpecOut {
    name: String,
    quint: String,
    scope: String,
}

#[derive(Debug, Serialize)]
struct CheckSummaryOut {
    l0_proofs: usize,
    l1_proofs: usize,
    zero_annotation_proofs: usize,
    bounds_checks_elided: usize,
    overflow_free_ops: usize,
    nonzero_divs_proved: usize,
    farkas_kernel_audited: usize,
    modelcheck_cases: usize,
    modelcheck_states: usize,
    diagnostic_count: usize,
    wasm_smt_deferred_count: usize,
    ghost_records: Vec<GhostErasureRecordOut>,
}

#[derive(Debug, Serialize)]
struct PlaygroundResponse {
    ok: bool,
    action: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    version: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    target: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    smt_mode: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    parse_error: Option<ParseErrorOut>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    summary: Option<CheckSummaryOut>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    proofs: Vec<ProofOut>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    diagnostics: Vec<DiagnosticOut>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    model_check_cases: Vec<ModelCheckCaseResult>,
    #[serde(skip_serializing_if = "Option::is_none")]
    run_entry: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    run_value: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    stdout: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    mir_text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    mir_verified: Option<bool>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tla_specs: Vec<TlaSpecOut>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    quint_specs: Vec<QuintSpecOut>,
    #[serde(skip_serializing_if = "Option::is_none")]
    formatted: Option<String>,
}

impl PlaygroundResponse {
    fn base(action: &str) -> Self {
        Self {
            ok: false,
            action: action.to_string(),
            version: None,
            target: None,
            smt_mode: None,
            parse_error: None,
            error: None,
            summary: None,
            proofs: Vec::new(),
            diagnostics: Vec::new(),
            model_check_cases: Vec::new(),
            run_entry: None,
            run_value: None,
            stdout: Vec::new(),
            mir_text: None,
            mir_verified: None,
            tla_specs: Vec::new(),
            quint_specs: Vec::new(),
            formatted: None,
        }
    }
}

fn is_wasm_smt_deferred(d: &Diagnostic) -> bool {
    d.message.contains("unavailable in browser WASM")
        || d.notes
            .iter()
            .any(|n| n.contains("unavailable in browser WASM"))
}

fn map_diag(d: &Diagnostic) -> DiagnosticOut {
    DiagnosticOut {
        code: d.code.clone(),
        message: d.message.clone(),
        line: d.span.line,
        col: d.span.col,
        notes: d.notes.clone(),
        counterexample: d.counterexample.clone(),
        wasm_smt_deferred: is_wasm_smt_deferred(d),
    }
}

fn collect_ghost_records(prog: &Program) -> Vec<GhostErasureRecordOut> {
    let layout = LayoutEngine::from_program(prog);
    let mut out = Vec::new();
    for item in &prog.items {
        if let Item::Record(r) = item {
            let ghost_fields: Vec<String> = r
                .fields
                .iter()
                .filter(|f| f.is_ghost)
                .map(|f| f.name.clone())
                .collect();
            if ghost_fields.is_empty() {
                continue;
            }
            let runtime_fields = r.fields.len().saturating_sub(ghost_fields.len());
            let (sz, al) = layout
                .struct_layout(&r.name)
                .map(|sl| (Some(sl.size), Some(sl.align)))
                .unwrap_or((None, None));
            out.push(GhostErasureRecordOut {
                record: r.name.clone(),
                total_fields: r.fields.len(),
                runtime_fields,
                ghost_fields,
                runtime_size_bytes: sz,
                runtime_align_bytes: al,
            });
        }
    }
    out
}

fn parse_and_expand(source: &str, resp: &mut PlaygroundResponse) -> Option<Program> {
    let mut prog = match parse_with_file_id(source, 0) {
        Ok(p) => p,
        Err(e) => {
            resp.parse_error = Some(ParseErrorOut {
                message: e.message,
                line: e.span.line,
                col: e.span.col,
                start: e.span.start,
                end: e.span.end,
            });
            return None;
        }
    };
    if let Err(e) = resolve_virtual_std_imports(&mut prog) {
        resp.error = Some(e);
        return None;
    }
    eval_cfg_attrs(&mut prog);
    if let Err(e) = expand_comptime_and_macros(&mut prog) {
        resp.error = Some(format!("comptime/macro expansion error: {}", e));
        return None;
    }
    expand_derives(&mut prog);
    Some(prog)
}

fn handle_info() -> PlaygroundResponse {
    let mut r = PlaygroundResponse::base("info");
    r.ok = true;
    r.version = Some(env!("CARGO_PKG_VERSION").to_string());
    r.target = Some(std::env::consts::ARCH.to_string());
    r.smt_mode = Some(
        if cfg!(target_arch = "wasm32") {
            "wasm-l0-and-mir-modelcheck"
        } else {
            "native-z3"
        }
        .to_string(),
    );
    r
}

fn handle_check(source: &str) -> PlaygroundResponse {
    let mut resp = PlaygroundResponse::base("check");
    let Some(prog) = parse_and_expand(source, &mut resp) else {
        return resp;
    };

    let report = check_program(&prog);
    let mc_report = check_program_protocols(&prog);
    let ghost_records = collect_ghost_records(&prog);

    let mut l0_proofs = 0usize;
    let mut l1_proofs = 0usize;
    for p in &report.proofs {
        match p.tier {
            ProofTier::L0Fast => l0_proofs += 1,
            ProofTier::L1Smt => l1_proofs += 1,
        }
        resp.proofs.push(ProofOut {
            obligation: p.obligation.clone(),
            tier: match p.tier {
                ProofTier::L0Fast => "L0Fast".into(),
                ProofTier::L1Smt => "L1Smt".into(),
            },
            line: p.span.line,
            col: p.span.col,
        });
    }

    let mut deferred = 0usize;
    for d in &report.diagnostics {
        let out = map_diag(d);
        if out.wasm_smt_deferred {
            deferred += 1;
        }
        resp.diagnostics.push(out);
    }

    let mc_states: usize = mc_report.cases.iter().map(|c| c.states_explored).sum();
    resp.summary = Some(CheckSummaryOut {
        l0_proofs,
        l1_proofs,
        zero_annotation_proofs: report.summary.zero_annotation_proofs,
        bounds_checks_elided: report.summary.bounds_checks_elided,
        overflow_free_ops: report.summary.overflow_free_ops,
        nonzero_divs_proved: report.summary.nonzero_divs_proved,
        farkas_kernel_audited: report.summary.farkas_kernel_audited,
        modelcheck_cases: mc_report.cases.len(),
        modelcheck_states: mc_states,
        diagnostic_count: resp.diagnostics.len(),
        wasm_smt_deferred_count: deferred,
        ghost_records,
    });
    resp.model_check_cases = mc_report.cases;
    resp.ok = report.ok;
    resp
}

fn handle_modelcheck(source: &str) -> PlaygroundResponse {
    let mut resp = PlaygroundResponse::base("modelcheck");
    let Some(prog) = parse_and_expand(source, &mut resp) else {
        return resp;
    };

    let ghost_diags = check_ghost_field_non_interference(&prog);
    for d in &ghost_diags {
        resp.diagnostics.push(map_diag(d));
    }
    for cd in &prog.comptime_diagnostics {
        let d = Diagnostic {
            code: cd.code.clone(),
            message: cd.message.clone(),
            span: cd.span,
            notes: cd.notes.clone(),
            counterexample: BTreeMap::new(),
        };
        resp.diagnostics.push(map_diag(&d));
    }

    let mc_report = check_program_protocols(&prog);
    let ghost_records = collect_ghost_records(&prog);
    let mc_states: usize = mc_report.cases.iter().map(|c| c.states_explored).sum();

    resp.summary = Some(CheckSummaryOut {
        l0_proofs: 0,
        l1_proofs: mc_report.cases.iter().filter(|c| c.passed).count(),
        zero_annotation_proofs: 0,
        bounds_checks_elided: 0,
        overflow_free_ops: 0,
        nonzero_divs_proved: 0,
        farkas_kernel_audited: 0,
        modelcheck_cases: mc_report.cases.len(),
        modelcheck_states: mc_states,
        diagnostic_count: resp.diagnostics.len(),
        wasm_smt_deferred_count: 0,
        ghost_records,
    });
    resp.ok = ghost_diags.is_empty() && prog.comptime_diagnostics.is_empty() && mc_report.ok;
    resp.model_check_cases = mc_report.cases;
    resp
}

fn handle_run(source: &str, entry_req: Option<&str>) -> PlaygroundResponse {
    let mut resp = PlaygroundResponse::base("run");
    let Some(prog) = parse_and_expand(source, &mut resp) else {
        return resp;
    };

    // Run full static verification first; allow MIR execution if the only diagnostics are
    // browser-deferred L1 SMT queries, but fail closed on any real type/refinement/ghost/protocol error.
    let report = check_program(&prog);
    let mut hard_errors = 0usize;
    let mut deferred = 0usize;
    for d in &report.diagnostics {
        let out = map_diag(d);
        if out.wasm_smt_deferred {
            deferred += 1;
        } else {
            hard_errors += 1;
        }
        resp.diagnostics.push(out);
    }
    for p in &report.proofs {
        resp.proofs.push(ProofOut {
            obligation: p.obligation.clone(),
            tier: match p.tier {
                ProofTier::L0Fast => "L0Fast".into(),
                ProofTier::L1Smt => "L1Smt".into(),
            },
            line: p.span.line,
            col: p.span.col,
        });
    }
    if hard_errors > 0 {
        resp.error = Some(format!(
            "execution blocked: {} static verification error(s) found",
            hard_errors
        ));
        return resp;
    }

    let mir = lower_program_to_mir(&prog);
    if let Err(errs) = verify_mir_program(&mir) {
        resp.mir_verified = Some(false);
        resp.error = Some(format!(
            "MIR verifier error: {}",
            errs.into_iter()
                .map(|e| e.to_string())
                .collect::<Vec<_>>()
                .join("; ")
        ));
        return resp;
    }
    resp.mir_verified = Some(true);

    let entry = if let Some(name) = entry_req {
        name.to_string()
    } else if mir.functions.iter().any(|f| f.name == "main" && f.params.is_empty()) {
        "main".to_string()
    } else if let Some(f) = mir.functions.iter().find(|f| f.params.is_empty()) {
        f.name.clone()
    } else {
        resp.error = Some(
            "no zero-argument entry function found (define `pub fn main() Int { ... }`)".into(),
        );
        return resp;
    };

    resp.run_entry = Some(entry.clone());
    match eval_mir_fn_with_output(&mir, &entry, &[]) {
        Ok((val, stdout)) => {
            resp.ok = true;
            resp.run_value = Some(val.format_taut_expr());
            resp.stdout = stdout;
            let ghost_records = collect_ghost_records(&prog);
            resp.summary = Some(CheckSummaryOut {
                l0_proofs: report
                    .proofs
                    .iter()
                    .filter(|p| p.tier == ProofTier::L0Fast)
                    .count(),
                l1_proofs: report
                    .proofs
                    .iter()
                    .filter(|p| p.tier == ProofTier::L1Smt)
                    .count(),
                zero_annotation_proofs: report.summary.zero_annotation_proofs,
                bounds_checks_elided: report.summary.bounds_checks_elided,
                overflow_free_ops: report.summary.overflow_free_ops,
                nonzero_divs_proved: report.summary.nonzero_divs_proved,
                farkas_kernel_audited: report.summary.farkas_kernel_audited,
                modelcheck_cases: 0,
                modelcheck_states: 0,
                diagnostic_count: resp.diagnostics.len(),
                wasm_smt_deferred_count: deferred,
                ghost_records,
            });
        }
        Err(e) => {
            resp.error = Some(e);
        }
    }
    resp
}

fn handle_mir(source: &str) -> PlaygroundResponse {
    let mut resp = PlaygroundResponse::base("mir");
    let Some(prog) = parse_and_expand(source, &mut resp) else {
        return resp;
    };
    let mir = lower_program_to_mir(&prog);
    let verified = verify_mir_program(&mir).is_ok();
    resp.mir_verified = Some(verified);
    resp.mir_text = Some(format_mir(&mir));
    resp.summary = Some(CheckSummaryOut {
        l0_proofs: 0,
        l1_proofs: 0,
        zero_annotation_proofs: 0,
        bounds_checks_elided: 0,
        overflow_free_ops: 0,
        nonzero_divs_proved: 0,
        farkas_kernel_audited: 0,
        modelcheck_cases: 0,
        modelcheck_states: 0,
        diagnostic_count: 0,
        wasm_smt_deferred_count: 0,
        ghost_records: collect_ghost_records(&prog),
    });
    resp.ok = verified;
    if !verified {
        resp.error = Some("MIR static verification failed".into());
    }
    resp
}

fn handle_tla(source: &str) -> PlaygroundResponse {
    let mut resp = PlaygroundResponse::base("tla");
    let Some(prog) = parse_and_expand(source, &mut resp) else {
        return resp;
    };
    let specs = render_program_tla_specs(&prog);
    resp.tla_specs = specs
        .into_iter()
        .map(|(name, tla, cfg)| TlaSpecOut { name, tla, cfg })
        .collect();
    resp.ok = true;
    resp
}

fn handle_quint(source: &str) -> PlaygroundResponse {
    let mut resp = PlaygroundResponse::base("quint");
    let Some(prog) = parse_and_expand(source, &mut resp) else {
        return resp;
    };
    let specs = render_program_quint_specs(&prog);
    resp.quint_specs = specs
        .into_iter()
        .map(|(name, quint, scope)| QuintSpecOut { name, quint, scope })
        .collect();
    resp.ok = true;
    resp
}

fn handle_format(source: &str) -> PlaygroundResponse {
    let mut resp = PlaygroundResponse::base("format");
    if let Err(e) = parse(source) {
        resp.parse_error = Some(ParseErrorOut {
            message: e.message,
            line: e.span.line,
            col: e.span.col,
            start: e.span.start,
            end: e.span.end,
        });
        return resp;
    }
    resp.formatted = Some(format_taut_source(source));
    resp.ok = true;
    resp
}

/// Core entry point shared by native Rust tests and the `wasm32-unknown-unknown` ABI.
pub fn execute_request_json(req_json: &str) -> String {
    let req: PlaygroundRequest = match serde_json::from_str(req_json) {
        Ok(r) => r,
        Err(e) => {
            let mut r = PlaygroundResponse::base("invalid");
            r.error = Some(format!("invalid JSON request: {}", e));
            return serde_json::to_string(&r).unwrap_or_else(|_| "{\"ok\":false}".into());
        }
    };
    let effective_src: std::borrow::Cow<'_, str> = if req
        .filename
        .as_deref()
        .is_some_and(|f| taut_syntax::is_markdown_path(std::path::Path::new(f)))
    {
        std::borrow::Cow::Owned(taut_syntax::extract_literate_taut(&req.source))
    } else {
        std::borrow::Cow::Borrowed(&req.source)
    };
    let resp = match req.action.as_str() {
        "info" => handle_info(),
        "check" => handle_check(&effective_src),
        "run" => handle_run(&effective_src, req.entry.as_deref()),
        "modelcheck" => handle_modelcheck(&effective_src),
        "mir" => handle_mir(&effective_src),
        "tla" => handle_tla(&effective_src),
        "quint" => handle_quint(&effective_src),
        "format" => handle_format(&effective_src),
        other => {
            let mut r = PlaygroundResponse::base(other);
            r.error = Some(format!("unknown playground action `{}`", other));
            r
        }
    };
    serde_json::to_string(&resp).unwrap_or_else(|_| "{\"ok\":false}".into())
}

// ============================================================================
// Linear-memory WebAssembly ABI (`wasm32-unknown-unknown`)
// ============================================================================

#[unsafe(no_mangle)]
pub extern "C" fn taut_wasm_alloc(len: usize) -> *mut u8 {
    let size = len.max(1);
    let Ok(layout) = Layout::from_size_align(size, 1) else {
        return std::ptr::null_mut();
    };
    // SAFETY: `size >= 1` and alignment 1 is always valid.
    unsafe { alloc(layout) }
}

/// # Safety
/// `ptr` must have been allocated by `taut_wasm_alloc(len)` and not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn taut_wasm_free(ptr: *mut u8, len: usize) {
    if ptr.is_null() {
        return;
    }
    let size = len.max(1);
    if let Ok(layout) = Layout::from_size_align(size, 1) {
        unsafe { dealloc(ptr, layout) };
    }
}

/// Executes a UTF-8 JSON request in WASM linear memory and allocates a UTF-8 JSON response buffer.
/// Writes response `(ptr, len)` into `(out_ptr_slot, out_len_slot)`. Caller frees via `taut_wasm_free`.
///
/// # Safety
/// `req_ptr` must be valid for `req_len` bytes; `out_ptr_slot` and `out_len_slot` must be valid writable `u32` pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn taut_wasm_exec(
    req_ptr: *const u8,
    req_len: usize,
    out_ptr_slot: *mut u32,
    out_len_slot: *mut u32,
) -> i32 {
    if out_ptr_slot.is_null() || out_len_slot.is_null() {
        return -1;
    }
    let req_str = if req_ptr.is_null() || req_len == 0 {
        ""
    } else {
        let slice = unsafe { std::slice::from_raw_parts(req_ptr, req_len) };
        match std::str::from_utf8(slice) {
            Ok(s) => s,
            Err(_) => return -2,
        }
    };
    let resp_json = execute_request_json(req_str);
    let bytes = resp_json.as_bytes();
    let out_ptr = taut_wasm_alloc(bytes.len());
    if out_ptr.is_null() {
        return -3;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), out_ptr, bytes.len());
        *out_ptr_slot = out_ptr as u32;
        *out_len_slot = bytes.len() as u32;
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn call(action: &str, source: &str) -> serde_json::Value {
        let req = serde_json::json!({ "action": action, "source": source }).to_string();
        let raw = execute_request_json(&req);
        serde_json::from_str(&raw).expect("valid json response")
    }

    #[test]
    fn wasm_playground_l0_refinement_pass_and_fail() {
        let good = r#"
pub type Percent = Int where 0 <= self && self <= 100

pub pure fn clamp_percent(x Int) Percent {
    if x < 0 { 0 } else if x > 100 { 100 } else { x }
}

pub fn main() Int {
    let p Percent = clamp_percent(42)
    print(p)
    p
}
"#;
        let res = call("check", good);
        assert_eq!(res["ok"], true, "check failed: {}", res);
        assert!(res["summary"]["l0_proofs"].as_u64().unwrap_or(0) >= 1);

        let run = call("run", good);
        assert_eq!(run["ok"], true, "run failed: {}", run);
        assert_eq!(run["run_value"], "42");
        assert_eq!(run["stdout"], serde_json::json!(["42"]));

        let bad = r#"
pub type Percent = Int where 0 <= self && self <= 100
pub fn main() Percent { 150 }
"#;
        let bad_res = call("check", bad);
        assert_eq!(bad_res["ok"], false);
        assert!(
            bad_res["diagnostics"]
                .as_array()
                .unwrap()
                .iter()
                .any(|d| d["code"] == "E0410"),
            "expected E0410, got {}",
            bad_res
        );
    }

    #[test]
    fn wasm_playground_ghost_noninterference_and_erasure() {
        let good = r#"
pub record Ledger {
    balance Int
    @ghost ever_overdrawn Bool
}

pub pure fn deposit(l Ledger, amount Int) Ledger {
    Ledger {
        balance = l.balance + amount,
        ever_overdrawn = l.ever_overdrawn
    }
}
"#;
        let ok = call("check", good);
        assert_eq!(ok["ok"], true, "expected valid ghost record: {}", ok);
        let ghost_recs = ok["summary"]["ghost_records"].as_array().unwrap();
        assert_eq!(ghost_recs.len(), 1);
        assert_eq!(ghost_recs[0]["total_fields"], 2);
        assert_eq!(ghost_recs[0]["runtime_fields"], 1);
        assert_eq!(ghost_recs[0]["ghost_fields"], serde_json::json!(["ever_overdrawn"]));

        let leaky = r#"
pub record Ledger {
    balance Int
    @ghost ever_overdrawn Bool
}

pub pure fn bad_branch(l Ledger) Int {
    if l.ever_overdrawn { 0 } else { l.balance }
}
"#;
        let fail = call("check", leaky);
        assert_eq!(fail["ok"], false);
        assert!(
            fail["diagnostics"]
                .as_array()
                .unwrap()
                .iter()
                .any(|d| d["code"] == "E0703"),
            "expected E0703, got {}",
            fail
        );
    }

    #[test]
    fn wasm_playground_shared_mir_modelcheck_and_tla_and_format() {
        let sm = r#"
import std.verify
pub enum LeaseEvent {
    Acquire
    Revoke
}

pub enum LeaseReject {
    Disabled
}

pub record Lease {
    owner Int
    epoch Int
    allow_reopen_bug Bool
    @ghost ever_revoked Bool
}

pub pure fn init_safe() Lease {
    Lease { owner = 0, epoch = 0, allow_reopen_bug = false, ever_revoked = false }
}

pub pure fn init_buggy() Lease {
    Lease { owner = 0, epoch = 0, allow_reopen_bug = true, ever_revoked = false }
}

pub pure fn lease_events(s Lease) List[LeaseEvent] {
    [Acquire, Revoke]
}

impl StateMachine for Lease {
    type Event = LeaseEvent
    type Rejection = LeaseReject

    pub pure fn step(self, event LeaseEvent) Result[Lease, LeaseReject] {
        match event {
            Acquire => {
                if self.owner == 0 && self.epoch < 2 && (self.allow_reopen_bug || self.epoch == 0) {
                    var next = self
                    mutate next {
                        next.owner = 1
                        next.epoch = self.epoch + 1
                    }
                    Ok(next)
                } else {
                    Err(Disabled)
                }
            }
            Revoke => {
                if self.owner == 1 {
                    var next = self
                    mutate next {
                        next.owner = 0
                        next.ever_revoked = true
                    }
                    Ok(next)
                } else {
                    Err(Disabled)
                }
            }
        }
    }
}

pub pure fn revoked_never_reacquires(s Lease) Bool {
    !(s.ever_revoked && s.owner == 1)
}

@verify.model_check(
    init = init_safe,
    events = lease_events,
    invariants = [revoked_never_reacquires],
    max_states = 64
)
pub pure fn verify_lease_safe() Bool { true }

@verify.model_check(
    baseline = verify_lease_safe,
    init = init_buggy,
    events = lease_events,
    invariants = [revoked_never_reacquires],
    expect_violation = "revoked_never_reacquires",
    max_states = 64
)
pub pure fn verify_lease_reopen_bug_caught() Bool { true }
"#;
        let mc = call("modelcheck", sm);
        assert_eq!(mc["ok"], true, "modelcheck failed: {}", mc);
        let cases = mc["model_check_cases"].as_array().unwrap();
        assert_eq!(cases.len(), 2);
        assert_eq!(cases[0]["passed"], true);
        assert_eq!(cases[1]["passed"], true);
        assert_eq!(cases[1]["fault_traversed"], true);

        let tla = call("tla", sm);
        assert_eq!(tla["ok"], true);
        assert_eq!(tla["tla_specs"].as_array().unwrap().len(), 1);

        let qnt = call("quint", sm);
        assert_eq!(qnt["ok"], true);
        assert_eq!(qnt["quint_specs"].as_array().unwrap().len(), 1);
        assert!(qnt["quint_specs"][0]["quint"].as_str().unwrap().contains("module Lease"));

        let mir = call("mir", sm);
        assert_eq!(mir["ok"], true);
        assert!(mir["mir_text"].as_str().unwrap().contains("Lease.step"));

        let fmt = call("format", "pub fn main() Int {\nlet x Int = 1\nx\n}");
        assert_eq!(fmt["ok"], true);
        assert!(fmt["formatted"].as_str().unwrap().contains("    let x Int = 1"));
    }

    #[test]
    fn wasm_playground_supports_literate_markdown_sources() {
        let md = "# Literate Demo\n\n```taut\npub pure fn answer() Int { 42 }\npub fn main() Int { answer() }\n```\n";
        let req = serde_json::json!({
            "action": "run",
            "filename": "demo.md",
            "source": md,
        });
        let raw = execute_request_json(&req.to_string());
        let res: serde_json::Value = serde_json::from_str(&raw).unwrap();
        assert_eq!(res["ok"], true, "literate markdown run failed: {}", res);
        assert_eq!(res["run_value"], "42");
    }

    #[test]
    fn wasm_playground_reports_zero_annotation_auto_proofs() {
        let src = r#"
pub pure fn sum_rev(xs List[Int]) Int {
    var acc = 0
    var i = len(xs)
    while i > 0 {
        i -= 1
        acc += xs[i]
    }
    acc
}

pub fn main() Int {
    sum_rev([10, 20, 12])
}
"#;
        let res = call("check", src);
        assert_eq!(res["ok"], true, "zero-annotation check failed: {}", res);
        assert!(
            res["summary"]["bounds_checks_elided"].as_u64().unwrap_or(0) >= 1,
            "expected countdown bounds elision, got {}",
            res["summary"]
        );
        assert!(
            res["summary"]["zero_annotation_proofs"].as_u64().unwrap_or(0) >= 1,
            "expected zero_annotation_proofs >= 1, got {}",
            res["summary"]
        );
    }
}
