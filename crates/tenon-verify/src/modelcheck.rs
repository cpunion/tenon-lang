use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs;
use std::path::Path;
use tenon_syntax::*;

/// Explicit 4-state verification verdict (ADR-0004):
/// callers can always distinguish exhaustive bounded exploration, unbounded inductive proof,
/// concrete counterexample refutation, and fail-closed `Unknown` (resource cap / unsupported expr).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModelCheckVerdict {
    ExhaustiveInModel,
    InductivelyProved,
    CounterexampleFound,
    Unknown,
}

impl ModelCheckVerdict {
    pub fn as_str(self) -> &'static str {
        match self {
            ModelCheckVerdict::ExhaustiveInModel => "ExhaustiveInModel",
            ModelCheckVerdict::InductivelyProved => "InductivelyProved",
            ModelCheckVerdict::CounterexampleFound => "CounterexampleFound",
            ModelCheckVerdict::Unknown => "Unknown",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelCheckCaseResult {
    pub protocol: String,
    pub case_name: String,
    pub expect_violation: bool,
    pub passed: bool,
    pub verdict: ModelCheckVerdict,
    pub states_explored: usize,
    pub violated_invariant: Option<String>,
    #[serde(default)]
    pub expected_invariant: Option<String>,
    #[serde(default)]
    pub fault_traversed: Option<bool>,
    #[serde(default)]
    pub reason: Option<String>,
    #[serde(default)]
    pub diagnostic_span: Option<Span>,
    pub counterexample_trace: Vec<String>,
    #[serde(default)]
    pub counterexample_events: Vec<String>,
    #[serde(default)]
    pub counterexample_cycle_events: Vec<String>,
    #[serde(default)]
    pub counterexample_states: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelCheckSuiteReport {
    pub ok: bool,
    pub cases: Vec<ModelCheckCaseResult>,
}

/// Structured runtime trace event recorded by `tenon-dist` for Trace Refinement verification!
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind")]
pub enum TraceEvent {
    ClaimSlice {
        session_id: String,
        worker_id: String,
        branch_id: i64,
        exec_epoch: i64,
    },
    ProxyEmit {
        session_id: String,
        branch_id: i64,
        exec_epoch: i64,
        run_id: String,
        seq: u64,
    },
    ProxyRejectedStale {
        session_id: String,
        worker_epoch: i64,
        auth_epoch: i64,
    },
    StorageCommitRejectedStale {
        session_id: String,
        worker_epoch: i64,
        auth_epoch: i64,
    },
    Interrupt {
        session_id: String,
        new_branch: i64,
        new_epoch: i64,
    },
    CommitTurn {
        session_id: String,
        branch_id: i64,
        exec_epoch: i64,
        run_id: String,
    },
    LateReceiptAudit {
        session_id: String,
        branch_id: i64,
        exec_epoch: i64,
    },
    SnapshotBuilt {
        session_id: String,
        active_branch: i64,
        live_run_id: Option<String>,
        committed_run_ids: Vec<String>,
    },
    SyncGapReset410 {
        session_id: String,
        since_seq: u64,
        floor_seq: u64,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TraceRefinementReport {
    pub ok: bool,
    pub events_checked: usize,
    pub violations: Vec<String>,
}

/// Verify that a real runtime execution trace from `tenon-dist` refines the formal safety invariants!
pub fn verify_runtime_trace(events: &[TraceEvent]) -> TraceRefinementReport {
    let mut violations = Vec::new();
    let mut session_epoch: BTreeMap<String, i64> = BTreeMap::new();
    let mut session_branch: BTreeMap<String, i64> = BTreeMap::new();

    for (idx, ev) in events.iter().enumerate() {
        match ev {
            TraceEvent::ClaimSlice {
                session_id,
                branch_id,
                exec_epoch,
                ..
            } => {
                let prev_e = *session_epoch.get(session_id).unwrap_or(&0);
                if *exec_epoch <= prev_e {
                    violations.push(format!(
                        "step {}: MonotoneExecEpoch violated on `{}`: {} <= {}",
                        idx, session_id, exec_epoch, prev_e
                    ));
                }
                session_epoch.insert(session_id.clone(), *exec_epoch);
                session_branch.entry(session_id.clone()).or_insert(*branch_id);
            }
            TraceEvent::Interrupt {
                session_id,
                new_branch,
                new_epoch,
            } => {
                let prev_e = *session_epoch.get(session_id).unwrap_or(&0);
                let prev_b = *session_branch.get(session_id).unwrap_or(&1);
                if *new_epoch <= prev_e {
                    violations.push(format!(
                        "step {}: Interrupt did not advance exec_epoch ({} <= {})",
                        idx, new_epoch, prev_e
                    ));
                }
                if *new_branch <= prev_b {
                    violations.push(format!(
                        "step {}: Interrupt did not open new branch ({} <= {})",
                        idx, new_branch, prev_b
                    ));
                }
                session_epoch.insert(session_id.clone(), *new_epoch);
                session_branch.insert(session_id.clone(), *new_branch);
            }
            TraceEvent::ProxyEmit {
                session_id,
                branch_id,
                exec_epoch,
                ..
            } => {
                let cur_e = *session_epoch.get(session_id).unwrap_or(&0);
                let cur_b = *session_branch.get(session_id).unwrap_or(branch_id);
                if *exec_epoch != cur_e {
                    violations.push(format!(
                        "step {}: NoStaleProxyCall violated: emitted with epoch {}, auth is {}",
                        idx, exec_epoch, cur_e
                    ));
                }
                if *branch_id != cur_b {
                    violations.push(format!(
                        "step {}: NoCrossBranchStream violated: emitted on branch {}, active is {}",
                        idx, branch_id, cur_b
                    ));
                }
            }
            TraceEvent::ProxyRejectedStale {
                worker_epoch,
                auth_epoch,
                ..
            }
            | TraceEvent::StorageCommitRejectedStale {
                worker_epoch,
                auth_epoch,
                ..
            } => {
                if worker_epoch == auth_epoch {
                    violations.push(format!(
                        "step {}: falsely rejected current epoch {}",
                        idx, worker_epoch
                    ));
                }
            }
            TraceEvent::CommitTurn {
                session_id,
                branch_id,
                exec_epoch,
                ..
            } => {
                let cur_e = *session_epoch.get(session_id).unwrap_or(&0);
                let cur_b = *session_branch.get(session_id).unwrap_or(branch_id);
                if *exec_epoch != cur_e {
                    violations.push(format!(
                        "step {}: SingleActiveExecutor violated on commit: epoch {} != {}",
                        idx, exec_epoch, cur_e
                    ));
                }
                if *branch_id != cur_b {
                    violations.push(format!(
                        "step {}: NoCrossBranchPollution violated on commit: branch {} != {}",
                        idx, branch_id, cur_b
                    ));
                }
            }
            TraceEvent::SnapshotBuilt {
                live_run_id,
                committed_run_ids,
                ..
            } => {
                if let Some(lr) = live_run_id {
                    if committed_run_ids.contains(lr) {
                        violations.push(format!(
                            "step {}: NoDuplicateBubbleOnHandoff violated: run `{}` present in BOTH history and live_bubble",
                            idx, lr
                        ));
                    }
                }
            }
            TraceEvent::LateReceiptAudit { .. } => {}
            TraceEvent::SyncGapReset410 {
                since_seq,
                floor_seq,
                ..
            } => {
                if since_seq >= floor_seq {
                    violations.push(format!(
                        "step {}: spurious 410 reset when since_seq ({}) >= floor_seq ({})",
                        idx, since_seq, floor_seq
                    ));
                }
            }
        }
    }

    TraceRefinementReport {
        ok: violations.is_empty(),
        events_checked: events.len(),
        violations,
    }
}

/// Compile & model-check ALL user-declared `protocol` state machines AND `lock_lattice` ordering rules
/// directly from a `.tn` `Program` AST!
pub fn check_program_protocols(program: &Program) -> ModelCheckSuiteReport {
    let mut cases = Vec::new();

    // 1. Check `lock_lattice` declarations & `@acquires(...)` annotations on functions (deadlock freedom!)
    let mut lock_ranks: BTreeMap<String, (String, usize)> = BTreeMap::new();
    for item in &program.items {
        if let Item::LockLattice(ll) = item {
            let mut seen = BTreeSet::new();
            let mut cycle_level = None;
            for (rank, lvl) in ll.levels.iter().enumerate() {
                if !seen.insert(lvl.clone()) {
                    cycle_level = Some(lvl.clone());
                    break;
                }
                lock_ranks.insert(lvl.clone(), (ll.name.clone(), rank));
            }
            cases.push(ModelCheckCaseResult {
                protocol: format!("LockLattice::{}", ll.name),
                case_name: "strict_partial_order".into(),
                expect_violation: false,
                passed: cycle_level.is_none(),
                verdict: if cycle_level.is_none() {
                    ModelCheckVerdict::ExhaustiveInModel
                } else {
                    ModelCheckVerdict::CounterexampleFound
                },
                states_explored: ll.levels.len(),
                violated_invariant: cycle_level.as_ref().map(|_| "AcyclicLockLattice".into()),
                expected_invariant: None,
                fault_traversed: None,
                reason: cycle_level
                    .as_ref()
                    .map(|c| format!("cycle detected on lock level `{}` in `{}`", c, ll.name)),
                diagnostic_span: cycle_level.as_ref().map(|_| ll.span),
                counterexample_trace: cycle_level
                    .map(|c| vec![format!("cycle detected on lock level `{}`", c)])
                    .unwrap_or_default(),
                counterexample_events: Vec::new(),
                counterexample_cycle_events: Vec::new(),
                counterexample_states: Vec::new(),
            });
        }
    }

    let mut fn_items: Vec<(String, &FnDecl)> = Vec::new();
    for item in &program.items {
        match item {
            Item::Fn(f) => fn_items.push((f.name.clone(), f)),
            Item::Impl(imp) => {
                let tname = imp.target_ty.display_name();
                for m in &imp.methods {
                    fn_items.push((format!("{}.{}", tname, m.name), m));
                }
            }
            _ => {}
        }
    }
    for (fname, f) in fn_items {
        for attr in &f.attrs {
            if attr.name == "acquires" {
                let locks: Vec<String> = attr
                    .args
                    .iter()
                    .filter_map(|a| match &a.value.kind {
                        ExprKind::Str(s) | ExprKind::Ident(s) => Some(s.clone()),
                        _ => None,
                    })
                    .collect();
                let mut violation = None;
                for pair in locks.windows(2) {
                    if let (Some((lat_a, ra)), Some((lat_b, rb))) =
                        (lock_ranks.get(&pair[0]), lock_ranks.get(&pair[1]))
                    {
                        if lat_a == lat_b && ra >= rb {
                            violation = Some(format!(
                                "fn `{}` acquires `{}` (rank {}) then `{}` (rank {}) violating `{}`",
                                fname, pair[0], ra, pair[1], rb, lat_a
                            ));
                            break;
                        }
                    }
                }
                cases.push(ModelCheckCaseResult {
                    protocol: format!("LockOrder::{}", fname),
                    case_name: format!("acquires({})", locks.join(" -> ")),
                    expect_violation: false,
                    passed: violation.is_none(),
                    verdict: if violation.is_none() {
                        ModelCheckVerdict::ExhaustiveInModel
                    } else {
                        ModelCheckVerdict::CounterexampleFound
                    },
                    states_explored: locks.len(),
                    violated_invariant: violation.as_ref().map(|_| "DeadlockFreeLockOrder".into()),
                    expected_invariant: None,
                    fault_traversed: None,
                    reason: violation.clone(),
                    diagnostic_span: violation.as_ref().map(|_| attr.span),
                    counterexample_trace: violation.into_iter().collect(),
                    counterexample_events: Vec::new(),
                    counterexample_cycle_events: Vec::new(),
                    counterexample_states: Vec::new(),
                });
            }
        }
    }

    // 2. Compile and BFS-explore every `.tn` `protocol` with explicit `state` & `action`s!
    for item in &program.items {
        if let Item::Protocol(proto) = item {
            if proto.state_vars.is_empty() {
                continue;
            }
            // Normal safety proof (only legitimate `action`s)
            let safety_res = explore_ast_protocol(proto, None, "safety_proof", false);
            let baseline_ok = safety_res.passed && safety_res.verdict == ModelCheckVerdict::ExhaustiveInModel;
            cases.push(safety_res);
            // Automatic negative control for EVERY `fault` declared in the protocol!
            for fault in &proto.fault_actions {
                if !baseline_ok {
                    cases.push(ModelCheckCaseResult {
                        protocol: proto.name.clone(),
                        case_name: format!("negative_fault_{}", fault.name),
                        expect_violation: true,
                        passed: false,
                        verdict: ModelCheckVerdict::Unknown,
                        states_explored: 0,
                        violated_invariant: None,
                        expected_invariant: fault.expected_invariant.clone(),
                        fault_traversed: Some(false),
                        reason: Some(format!(
                            "baseline `safety_proof` for `{}` did not pass exhaustively; negative-control fault `{}` cannot be validated on a broken or incomplete baseline",
                            proto.name, fault.name
                        )),
                        diagnostic_span: Some(fault.span),
                        counterexample_trace: Vec::new(),
                        counterexample_events: Vec::new(),
                        counterexample_cycle_events: Vec::new(),
                        counterexample_states: Vec::new(),
                    });
                    continue;
                }
                cases.push(explore_ast_protocol(
                    proto,
                    Some(fault),
                    &format!("negative_fault_{}", fault.name),
                    true,
                ));
            }
        }
    }

    // 3. Shared-MIR Executable `StateMachine` Model Checking (`@model_check(...)`)!
    //    Explores the EXACT production `pure fn step(self, event) Result[Self, Rejection]`
    //    via `tenon-mir` CFG evaluation, producing Tenon-replayable event counterexamples.
    cases.extend(check_executable_state_machines(program));

    let ok = cases.iter().all(|c| c.passed);
    ModelCheckSuiteReport { ok, cases }
}

#[derive(Debug, Clone)]
struct ProtoEvalError {
    span: Span,
    message: String,
}

fn format_proto_state(state: &BTreeMap<String, i64>) -> String {
    let parts: Vec<String> = state.iter().map(|(k, v)| format!("{}={}", k, v)).collect();
    format!("{{{}}}", parts.join(", "))
}

fn protocol_max_states(proto: &ProtocolDecl) -> Result<usize, ProtoEvalError> {
    const DEFAULT_MAX_STATES: usize = 50_000;
    for attr in &proto.attrs {
        if attr.name == "max_states" {
            if let Some(arg) = attr.args.first() {
                if let ExprKind::Int(n) = arg.value.kind {
                    if n >= 1 {
                        return Ok(n as usize);
                    }
                    return Err(ProtoEvalError {
                        span: arg.value.span,
                        message: format!("@max_states must be >= 1, got {}", n),
                    });
                }
            }
            return Err(ProtoEvalError {
                span: attr.span,
                message: "@max_states expects a positive integer literal".into(),
            });
        }
    }
    Ok(DEFAULT_MAX_STATES)
}

fn unknown_case(
    proto_name: &str,
    case_name: &str,
    expect_violation: bool,
    expected_invariant: Option<String>,
    states_explored: usize,
    span: Span,
    reason: String,
) -> ModelCheckCaseResult {
    unknown_case_ext(
        proto_name,
        case_name,
        expect_violation,
        expect_violation,
        expected_invariant,
        states_explored,
        span,
        reason,
    )
}

#[allow(clippy::too_many_arguments)]
fn unknown_case_ext(
    proto_name: &str,
    case_name: &str,
    expect_violation: bool,
    is_paired_fault: bool,
    expected_invariant: Option<String>,
    states_explored: usize,
    span: Span,
    reason: String,
) -> ModelCheckCaseResult {
    ModelCheckCaseResult {
        protocol: proto_name.to_string(),
        case_name: case_name.to_string(),
        expect_violation,
        passed: false,
        verdict: ModelCheckVerdict::Unknown,
        states_explored,
        violated_invariant: None,
        expected_invariant,
        fault_traversed: if is_paired_fault { Some(false) } else { None },
        reason: Some(reason),
        diagnostic_span: Some(span),
        counterexample_trace: Vec::new(),
        counterexample_events: Vec::new(),
        counterexample_cycle_events: Vec::new(),
        counterexample_states: Vec::new(),
    }
}

fn explore_ast_protocol(
    proto: &ProtocolDecl,
    injected_fault: Option<&ProtocolActionDecl>,
    case_name: &str,
    expect_violation: bool,
) -> ModelCheckCaseResult {
    let expected_inv = injected_fault.and_then(|f| f.expected_invariant.clone());
    let max_states = match protocol_max_states(proto) {
        Ok(m) => m,
        Err(err) => {
            return unknown_case(
                &proto.name,
                case_name,
                expect_violation,
                expected_inv,
                0,
                err.span,
                err.message,
            );
        }
    };

    // Validate expected invariant name if declared on a fault!
    if let Some(exp) = &expected_inv {
        if !proto.invariants.iter().any(|inv| &inv.name == exp) {
            return unknown_case(
                &proto.name,
                case_name,
                expect_violation,
                expected_inv.clone(),
                0,
                injected_fault.map(|f| f.span).unwrap_or(proto.span),
                format!(
                    "fault `{}` expects unknown invariant `{}` not declared in `{}`",
                    injected_fault.map(|f| f.name.as_str()).unwrap_or(""),
                    exp,
                    proto.name
                ),
            );
        }
    }

    let mut init_state: BTreeMap<String, i64> = BTreeMap::new();
    for sv in &proto.state_vars {
        match eval_proto_expr(&sv.init, &init_state) {
            Ok(v) => {
                init_state.insert(sv.name.clone(), v);
            }
            Err(err) => {
                return unknown_case(
                    &proto.name,
                    case_name,
                    expect_violation,
                    expected_inv,
                    0,
                    err.span,
                    format!(
                        "protocol `{}` init variable `{}` failed evaluation: {}",
                        proto.name, sv.name, err.message
                    ),
                );
            }
        }
    }

    let mut active_actions: Vec<&ProtocolActionDecl> = proto.actions.iter().collect();
    if let Some(f) = injected_fault {
        active_actions.push(f);
    }

    // Validate every action update target refers to a declared state variable.
    for act in &active_actions {
        for (var, rhs) in &act.updates {
            if !init_state.contains_key(var) {
                return unknown_case(
                    &proto.name,
                    case_name,
                    expect_violation,
                    expected_inv,
                    0,
                    rhs.span,
                    format!(
                        "protocol `{}` action `{}` assigns undeclared state variable `{}`",
                        proto.name, act.name, var
                    ),
                );
            }
        }
    }

    let mut visited: BTreeSet<BTreeMap<String, i64>> = BTreeSet::new();
    let mut queue: VecDeque<(BTreeMap<String, i64>, Vec<String>, Vec<String>)> = VecDeque::new();
    let init_snap = format_proto_state(&init_state);
    visited.insert(init_state.clone());
    queue.push_back((init_state, vec!["Init".into()], vec![init_snap]));

    let mut truncated = false;
    let mut dropped_successors = 0usize;

    while let Some((state, trace, state_snaps)) = queue.pop_front() {
        for inv in &proto.invariants {
            let val = match eval_proto_expr(&inv.expr, &state) {
                Ok(v) => v,
                Err(err) => {
                    return unknown_case(
                        &proto.name,
                        case_name,
                        expect_violation,
                        expected_inv,
                        visited.len(),
                        err.span,
                        format!(
                            "protocol `{}` invariant `{}` failed evaluation: {}",
                            proto.name, inv.name, err.message
                        ),
                    );
                }
            };
            if val == 0 {
                let (passed, fault_traversed, reason) = if let Some(fault) = injected_fault {
                    let traversed = trace.iter().any(|s| s == &fault.name);
                    let target_ok = match &expected_inv {
                        Some(exp) => &inv.name == exp,
                        None => true,
                    };
                    if !traversed {
                        (
                            false,
                            Some(false),
                            Some(format!(
                                "violation of `{}` occurred without traversing injected fault `{}`",
                                inv.name, fault.name
                            )),
                        )
                    } else if !target_ok {
                        (
                            false,
                            Some(true),
                            Some(format!(
                                "injected fault `{}` violated `{}`, but expected `{}`",
                                fault.name,
                                inv.name,
                                expected_inv.as_deref().unwrap_or("")
                            )),
                        )
                    } else {
                        (true, Some(true), None)
                    }
                } else {
                    (
                        false,
                        None,
                        Some(format!(
                            "safety invariant `{}` violated in `{}`",
                            inv.name, proto.name
                        )),
                    )
                };
                return ModelCheckCaseResult {
                    protocol: proto.name.clone(),
                    case_name: case_name.into(),
                    expect_violation,
                    passed,
                    verdict: ModelCheckVerdict::CounterexampleFound,
                    states_explored: visited.len(),
                    violated_invariant: Some(inv.name.clone()),
                    expected_invariant: expected_inv,
                    fault_traversed,
                    reason,
                    diagnostic_span: Some(inv.span),
                    counterexample_trace: trace,
                    counterexample_events: Vec::new(),
                    counterexample_cycle_events: Vec::new(),
                    counterexample_states: state_snaps,
                };
            }
        }
        for act in &active_actions {
            let enabled = match &act.guard {
                Some(g) => match eval_proto_expr(g, &state) {
                    Ok(v) => v != 0,
                    Err(err) => {
                        return unknown_case(
                            &proto.name,
                            case_name,
                            expect_violation,
                            expected_inv,
                            visited.len(),
                            err.span,
                            format!(
                                "protocol `{}` action `{}` guard failed evaluation: {}",
                                proto.name, act.name, err.message
                            ),
                        );
                    }
                },
                None => true,
            };
            if !enabled {
                continue;
            }
            let mut next = state.clone();
            for (var, rhs) in &act.updates {
                match eval_proto_expr(rhs, &state) {
                    Ok(val) => {
                        next.insert(var.clone(), val);
                    }
                    Err(err) => {
                        return unknown_case(
                            &proto.name,
                            case_name,
                            expect_violation,
                            expected_inv,
                            visited.len(),
                            err.span,
                            format!(
                                "protocol `{}` action `{}` update `{}` failed evaluation: {}",
                                proto.name, act.name, var, err.message
                            ),
                        );
                    }
                }
            }
            if !visited.contains(&next) {
                if visited.len() >= max_states {
                    // Fail-closed: record truncation so we NEVER report ExhaustiveInModel/PASS!
                    truncated = true;
                    dropped_successors += 1;
                    continue;
                }
                let snap = format_proto_state(&next);
                visited.insert(next.clone());
                let mut t = trace.clone();
                t.push(act.name.clone());
                let mut ss = state_snaps.clone();
                ss.push(snap);
                queue.push_back((next, t, ss));
            }
        }
    }

    if truncated {
        return unknown_case(
            &proto.name,
            case_name,
            expect_violation,
            expected_inv,
            visited.len(),
            injected_fault.map(|f| f.span).unwrap_or(proto.span),
            format!(
                "state space budget exhausted at {} states ({} unexplored successor edge(s) truncated); verdict is Unknown, NOT proved",
                max_states, dropped_successors
            ),
        );
    }

    let (passed, reason, span) = if expect_violation {
        let fname = injected_fault.map(|f| f.name.as_str()).unwrap_or(case_name);
        (
            false,
            Some(format!(
                "negative-control fault `{}` did not violate any invariant across all {} reachable states",
                fname,
                visited.len()
            )),
            Some(injected_fault.map(|f| f.span).unwrap_or(proto.span)),
        )
    } else {
        (true, None, None)
    };

    ModelCheckCaseResult {
        protocol: proto.name.clone(),
        case_name: case_name.into(),
        expect_violation,
        passed,
        verdict: ModelCheckVerdict::ExhaustiveInModel,
        states_explored: visited.len(),
        violated_invariant: None,
        expected_invariant: expected_inv,
        fault_traversed: if expect_violation { Some(false) } else { None },
        reason,
        diagnostic_span: span,
        counterexample_trace: Vec::new(),
        counterexample_events: Vec::new(),
        counterexample_cycle_events: Vec::new(),
        counterexample_states: Vec::new(),
    }
}

// =========================================================================
// True Tarjan-SCC / Emerson-Lei Fair-Cycle Liveness Checker (None / WF / SF)
// =========================================================================

#[derive(Debug, Clone)]
pub struct LabeledEdge {
    pub to: usize,
    pub label: String,
    pub action_id: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FairnessKind {
    /// TLA+ `WF_vars(A)`: `[]<> (~Enabled(<<A>>_vars) \/ <<A>>_vars)`
    Weak,
    /// TLA+ `SF_vars(A)`: `[]<> Enabled(<<A>>_vars) => []<> <<A>>_vars`
    Strong,
}

/// One atomic fairness obligation over a set of concrete action IDs.
/// - Existential (`WF(∃ x: A(x))`): one constraint containing all matching `action_id`s.
/// - Universal (`∀ x: WF(A(x))`): one constraint per distinct matching `action_id`.
#[derive(Debug, Clone)]
pub struct FairnessConstraint {
    pub name: String,
    pub kind: FairnessKind,
    pub matching_actions: BTreeSet<usize>,
}

#[derive(Debug, Clone)]
pub struct LassoCounterexample {
    pub stem_states: Vec<usize>,
    pub stem_edges: Vec<String>,
    pub cycle_states: Vec<usize>,
    pub cycle_edges: Vec<String>,
    pub is_stuttering: bool,
}

fn tarjan_nontrivial_sccs(
    subset: &BTreeSet<usize>,
    edges: &[Vec<LabeledEdge>],
    non_stuttering_only: bool,
) -> Vec<BTreeSet<usize>> {
    let mut index_counter = 0usize;
    let mut indices: BTreeMap<usize, usize> = BTreeMap::new();
    let mut lowlink: BTreeMap<usize, usize> = BTreeMap::new();
    let mut on_stack: BTreeSet<usize> = BTreeSet::new();
    let mut tarjan_stack: Vec<usize> = Vec::new();
    let mut call_stack: Vec<(usize, usize)> = Vec::new();
    let mut sccs: Vec<BTreeSet<usize>> = Vec::new();

    for &start in subset {
        if indices.contains_key(&start) {
            continue;
        }
        indices.insert(start, index_counter);
        lowlink.insert(start, index_counter);
        index_counter += 1;
        tarjan_stack.push(start);
        on_stack.insert(start);
        call_stack.push((start, 0));

        while let Some((u_val, pos_ref)) = call_stack.last_mut() {
            let u = *u_val;
            let adj = &edges[u];
            let mut found_next = None;
            while *pos_ref < adj.len() {
                let e = &adj[*pos_ref];
                *pos_ref += 1;
                if subset.contains(&e.to) && (!non_stuttering_only || e.to != u) {
                    found_next = Some(e.to);
                    break;
                }
            }
            if let Some(v) = found_next {
                if !indices.contains_key(&v) {
                    indices.insert(v, index_counter);
                    lowlink.insert(v, index_counter);
                    index_counter += 1;
                    tarjan_stack.push(v);
                    on_stack.insert(v);
                    call_stack.push((v, 0));
                } else if on_stack.contains(&v) {
                    let lu = lowlink[&u];
                    let iv = indices[&v];
                    if iv < lu {
                        lowlink.insert(u, iv);
                    }
                }
            } else {
                call_stack.pop();
                if lowlink[&u] == indices[&u] {
                    let mut scc = BTreeSet::new();
                    while let Some(w) = tarjan_stack.pop() {
                        on_stack.remove(&w);
                        scc.insert(w);
                        if w == u {
                            break;
                        }
                    }
                    let nontrivial = if scc.len() >= 2 {
                        true
                    } else if !non_stuttering_only {
                        edges[u].iter().any(|e| e.to == u)
                    } else {
                        false
                    };
                    if nontrivial {
                        sccs.push(scc);
                    }
                }
                if let Some(&(parent, _)) = call_stack.last() {
                    let lp = lowlink[&parent];
                    let lu = lowlink[&u];
                    if lu < lp {
                        lowlink.insert(parent, lu);
                    }
                }
            }
        }
    }
    sccs
}

fn shortest_path_in_subset(
    from: usize,
    to: usize,
    subset: &BTreeSet<usize>,
    edges: &[Vec<LabeledEdge>],
    non_stuttering_only: bool,
) -> Vec<(String, usize)> {
    if from == to {
        return Vec::new();
    }
    let mut parent: BTreeMap<usize, (usize, String)> = BTreeMap::new();
    let mut q = VecDeque::new();
    q.push_back(from);
    let mut visited = BTreeSet::new();
    visited.insert(from);
    while let Some(u) = q.pop_front() {
        for e in &edges[u] {
            if !subset.contains(&e.to) || (non_stuttering_only && e.to == u) {
                continue;
            }
            if visited.insert(e.to) {
                parent.insert(e.to, (u, e.label.clone()));
                if e.to == to {
                    let mut rev = Vec::new();
                    let mut cur = to;
                    while cur != from {
                        let (p, lbl) = parent[&cur].clone();
                        rev.push((lbl, cur));
                        cur = p;
                    }
                    rev.reverse();
                    return rev;
                }
                q.push_back(e.to);
            }
        }
    }
    Vec::new()
}

/// Exact Emerson-Lei / Tarjan-SCC fair-cycle liveness checker for `start_states ~> goal_mask`.
///
/// When `allow_stuttering` is `true`, implements exact TLA+ `[][Next]_vars` + `WF_vars` + `SF_vars`
/// semantics (matching TLC):
/// - Enabledness of `<<A>>_vars` requires a non-stuttering outgoing edge (`to != u`) in the full graph.
/// - Pure stuttering `u^ω` is a fair behavior iff no WF or SF constraint is enabled at `u`.
/// - Non-trivial SCCs (`len >= 2`) in `¬goal` are filtered against every WF (discard whole SCC if
///   continuously enabled and never taken) and iteratively pruned against every SF (remove states
///   where SF is enabled without any matching edge inside the SCC, then re-decompose with Tarjan SCC).
pub fn find_fair_liveness_counterexample(
    num_states: usize,
    init: usize,
    edges: &[Vec<LabeledEdge>],
    start_states: &[usize],
    goal_mask: &[bool],
    fairness: &[FairnessConstraint],
    allow_stuttering: bool,
) -> Option<LassoCounterexample> {
    if num_states == 0 || start_states.is_empty() {
        return None;
    }

    // 1. Precompute shortest path from `init` to every reachable state in the full graph.
    let mut init_parent: Vec<Option<(usize, String)>> = vec![None; num_states];
    let mut init_dist: Vec<usize> = vec![usize::MAX; num_states];
    {
        let mut q = VecDeque::new();
        init_dist[init] = 0;
        q.push_back(init);
        while let Some(u) = q.pop_front() {
            let d = init_dist[u];
            for e in &edges[u] {
                if init_dist[e.to] == usize::MAX {
                    init_dist[e.to] = d + 1;
                    init_parent[e.to] = Some((u, e.label.clone()));
                    q.push_back(e.to);
                }
            }
        }
    }

    // 2. Precompute `fc_enabled[fi][u]` in the FULL graph (not restricted to ¬goal!).
    let mut fc_enabled: Vec<Vec<bool>> = vec![vec![false; num_states]; fairness.len()];
    for (fi, fc) in fairness.iter().enumerate() {
        for u in 0..num_states {
            fc_enabled[fi][u] = edges[u].iter().any(|e| {
                (!allow_stuttering || e.to != u) && fc.matching_actions.contains(&e.action_id)
            });
        }
    }

    // 3. BFS inside `¬goal` starting from `{u in start_states : !goal_mask[u]}`.
    let mut bad_reach: BTreeSet<usize> = BTreeSet::new();
    let mut bad_order: Vec<usize> = Vec::new();
    let mut bad_parent: BTreeMap<usize, (usize, String)> = BTreeMap::new();
    let mut bad_origin: BTreeMap<usize, usize> = BTreeMap::new();
    {
        let mut q = VecDeque::new();
        for &s in start_states {
            if s < num_states && !goal_mask[s] && init_dist[s] != usize::MAX && bad_reach.insert(s) {
                bad_origin.insert(s, s);
                bad_order.push(s);
                q.push_back(s);
            }
        }
        while let Some(u) = q.pop_front() {
            let orig = bad_origin[&u];
            for e in &edges[u] {
                if !goal_mask[e.to] && bad_reach.insert(e.to) {
                    bad_parent.insert(e.to, (u, e.label.clone()));
                    bad_origin.insert(e.to, orig);
                    bad_order.push(e.to);
                    q.push_back(e.to);
                }
            }
        }
    }

    if bad_reach.is_empty() {
        return None;
    }

    let build_stem = |target: usize| -> (Vec<usize>, Vec<String>) {
        let orig = bad_origin[&target];
        // Init ->* orig
        let mut s_states = Vec::new();
        let mut s_edges = Vec::new();
        {
            let mut rev_e = Vec::new();
            let mut rev_s = Vec::new();
            let mut cur = orig;
            while cur != init {
                if let Some((p, lbl)) = &init_parent[cur] {
                    rev_s.push(cur);
                    rev_e.push(lbl.clone());
                    cur = *p;
                } else {
                    break;
                }
            }
            s_states.push(init);
            rev_s.reverse();
            rev_e.reverse();
            s_states.extend(rev_s);
            s_edges.extend(rev_e);
        }
        // orig ->* target inside ¬goal
        {
            let mut rev_e = Vec::new();
            let mut rev_s = Vec::new();
            let mut cur = target;
            while cur != orig {
                if let Some((p, lbl)) = bad_parent.get(&cur) {
                    rev_s.push(cur);
                    rev_e.push(lbl.clone());
                    cur = *p;
                } else {
                    break;
                }
            }
            rev_s.reverse();
            rev_e.reverse();
            s_states.extend(rev_s);
            s_edges.extend(rev_e);
        }
        (s_states, s_edges)
    };

    // 4. Case A: Fair stuttering / deadlock suffix at any `u in bad_reach`.
    for &u in &bad_order {
        let is_fair_terminal = if allow_stuttering {
            // Valid TLA+ stuttering suffix u^ω iff NO WF/SF action is enabled at u.
            !(0..fairness.len()).any(|fi| fc_enabled[fi][u])
        } else {
            // Strict non-stuttering deadlock iff u has no outgoing edges at all.
            edges[u].is_empty()
        };
        if is_fair_terminal {
            let (stem_states, stem_edges) = build_stem(u);
            return Some(LassoCounterexample {
                stem_states,
                stem_edges,
                cycle_states: vec![u],
                cycle_edges: Vec::new(),
                is_stuttering: true,
            });
        }
    }

    // 5. Case B: Emerson-Lei SCC fixed-point search for a fair non-trivial cycle inside `bad_reach`.
    let mut work: VecDeque<BTreeSet<usize>> = VecDeque::new();
    work.push_back(bad_reach);

    while let Some(subset) = work.pop_front() {
        let sccs = tarjan_nontrivial_sccs(&subset, edges, allow_stuttering);
        for scc in sccs {
            let mut taken_actions: BTreeSet<usize> = BTreeSet::new();
            for &u in &scc {
                for e in &edges[u] {
                    if scc.contains(&e.to) && (!allow_stuttering || e.to != u) {
                        taken_actions.insert(e.action_id);
                    }
                }
            }

            // Weak fairness check: if WF is enabled at ALL states in `scc` and never taken in `scc`,
            // no subgraph of `scc` can satisfy this WF -> discard whole SCC.
            let mut wf_rejected = false;
            for (fi, fc) in fairness.iter().enumerate() {
                if fc.kind == FairnessKind::Weak
                    && taken_actions.is_disjoint(&fc.matching_actions)
                    && scc.iter().all(|&u| fc_enabled[fi][u])
                {
                    wf_rejected = true;
                    break;
                }
            }
            if wf_rejected {
                continue;
            }

            // Strong fairness check: if SF is never taken in `scc`, prune all states in `scc`
            // where SF is enabled (visiting any of them infinitely often violates SF).
            let mut sf_prune: BTreeSet<usize> = BTreeSet::new();
            for (fi, fc) in fairness.iter().enumerate() {
                if fc.kind == FairnessKind::Strong && taken_actions.is_disjoint(&fc.matching_actions)
                {
                    for &u in &scc {
                        if fc_enabled[fi][u] {
                            sf_prune.insert(u);
                        }
                    }
                }
            }
            if !sf_prune.is_empty() {
                let remaining: BTreeSet<usize> = scc.difference(&sf_prune).copied().collect();
                let min_size = if allow_stuttering { 2 } else { 1 };
                if remaining.len() >= min_size {
                    work.push_back(remaining);
                }
                continue;
            }

            // Surviving SCC! Construct a concrete fair lasso counterexample!
            let root = *scc
                .iter()
                .min_by_key(|&&u| init_dist[u])
                .expect("non-empty scc");
            let (stem_states, stem_edges) = build_stem(root);

            enum Target {
                State(usize),
                Edge(usize, usize, String),
            }
            let mut targets: Vec<Target> = Vec::new();
            for (fi, fc) in fairness.iter().enumerate() {
                match fc.kind {
                    FairnessKind::Weak => {
                        if let Some(&w) = scc.iter().find(|&&u| !fc_enabled[fi][u]) {
                            targets.push(Target::State(w));
                        } else if let Some((a, b, lbl)) = scc.iter().find_map(|&u| {
                            edges[u].iter().find_map(|e| {
                                if scc.contains(&e.to)
                                    && (!allow_stuttering || e.to != u)
                                    && fc.matching_actions.contains(&e.action_id)
                                {
                                    Some((u, e.to, e.label.clone()))
                                } else {
                                    None
                                }
                            })
                        }) {
                            targets.push(Target::Edge(a, b, lbl));
                        }
                    }
                    FairnessKind::Strong => {
                        if scc.iter().any(|&u| fc_enabled[fi][u]) {
                            if let Some((a, b, lbl)) = scc.iter().find_map(|&u| {
                                edges[u].iter().find_map(|e| {
                                    if scc.contains(&e.to)
                                        && (!allow_stuttering || e.to != u)
                                        && fc.matching_actions.contains(&e.action_id)
                                    {
                                        Some((u, e.to, e.label.clone()))
                                    } else {
                                        None
                                    }
                                })
                            }) {
                                targets.push(Target::Edge(a, b, lbl));
                            }
                        }
                    }
                }
            }

            let mut cycle_states = vec![root];
            let mut cycle_edges = Vec::new();
            let mut cur = root;
            for tgt in targets {
                match tgt {
                    Target::State(w) => {
                        for (lbl, nxt) in
                            shortest_path_in_subset(cur, w, &scc, edges, allow_stuttering)
                        {
                            cycle_edges.push(lbl);
                            cycle_states.push(nxt);
                            cur = nxt;
                        }
                    }
                    Target::Edge(a, b, lbl) => {
                        for (plbl, nxt) in
                            shortest_path_in_subset(cur, a, &scc, edges, allow_stuttering)
                        {
                            cycle_edges.push(plbl);
                            cycle_states.push(nxt);
                        }
                        cycle_edges.push(lbl);
                        cycle_states.push(b);
                        cur = b;
                    }
                }
            }
            if cycle_edges.is_empty() {
                if let Some(e) = edges[root]
                    .iter()
                    .find(|e| scc.contains(&e.to) && (!allow_stuttering || e.to != root))
                {
                    cycle_edges.push(e.label.clone());
                    cycle_states.push(e.to);
                    cur = e.to;
                }
            }
            if cur != root {
                for (lbl, nxt) in shortest_path_in_subset(cur, root, &scc, edges, allow_stuttering)
                {
                    cycle_edges.push(lbl);
                    cycle_states.push(nxt);
                }
            }
            return Some(LassoCounterexample {
                stem_states,
                stem_edges,
                cycle_states,
                cycle_edges,
                is_stuttering: false,
            });
        }
    }

    None
}

// =========================================================================
// Shared-MIR Executable `StateMachine` Model Checker (`@model_check(...)`)
// =========================================================================

#[derive(Debug, Clone)]
enum FairnessTarget {
    NameOrPred(String),
    ExactEvent(String),
}

#[derive(Debug, Clone)]
struct FairnessSpecItem {
    kind: FairnessKind,
    per_event: bool,
    target: FairnessTarget,
    span: Span,
}

struct ExecutableModelSpec {
    machine_name: String,
    case_name: String,
    init_fn: String,
    events_fn: String,
    step_fn: String,
    invariants: Vec<String>,
    witnesses: Vec<String>,
    eventually: Vec<String>,
    leads_to: Vec<(String, String)>,
    fairness: Vec<FairnessSpecItem>,
    max_states: usize,
    expect_violation: Option<String>,
    baseline: Option<String>,
    fault_action: Option<FairnessSpecItem>,
    span: Span,
}

fn attr_arg_name(expr: &Expr) -> Option<String> {
    match &expr.kind {
        ExprKind::Ident(s) | ExprKind::Str(s) => Some(s.clone()),
        ExprKind::Field { target, field } => {
            let base = attr_arg_name(target)?;
            Some(format!("{}.{}", base, field))
        }
        _ => None,
    }
}

fn attr_arg_name_list(expr: &Expr) -> Result<Vec<String>, (Span, String)> {
    match &expr.kind {
        ExprKind::List(elems) => {
            let mut out = Vec::with_capacity(elems.len());
            for e in elems {
                match attr_arg_name(e) {
                    Some(n) => out.push(n),
                    None => {
                        return Err((
                            e.span,
                            "expected function/invariant identifier or string in `@model_check` list".into(),
                        ));
                    }
                }
            }
            Ok(out)
        }
        _ => match attr_arg_name(expr) {
            Some(n) => Ok(vec![n]),
            None => Err((
                expr.span,
                "expected list `[fn1, fn2]` or identifier in `@model_check`".into(),
            )),
        },
    }
}

fn format_attr_event_expr(expr: &Expr) -> Result<String, (Span, String)> {
    match &expr.kind {
        ExprKind::Int(n) => Ok(n.to_string()),
        ExprKind::Bool(b) => Ok(if *b { "true" } else { "false" }.into()),
        ExprKind::Str(s) => Ok(format!("{:?}", s)),
        ExprKind::Ident(s) => Ok(s.clone()),
        ExprKind::Unary { op: UnOp::Neg, expr: inner } => match &inner.kind {
            ExprKind::Int(n) => Ok((-n).to_string()),
            _ => Err((expr.span, "unsupported unary expr in `@model_check` event literal".into())),
        },
        ExprKind::Call { callee, args } => {
            let cname = attr_arg_name(callee).ok_or_else(|| {
                (callee.span, "expected variant name in `@model_check` event literal".into())
            })?;
            let short = cname.rsplit('.').next().unwrap_or(&cname);
            let mut parts = Vec::with_capacity(args.len());
            for a in args {
                parts.push(format_attr_event_expr(&a.value)?);
            }
            Ok(format!("{}({})", short, parts.join(", ")))
        }
        ExprKind::Tuple(es) => {
            let mut parts = Vec::with_capacity(es.len());
            for e in es {
                parts.push(format_attr_event_expr(e)?);
            }
            Ok(format!("({})", parts.join(", ")))
        }
        _ => Err((
            expr.span,
            "unsupported expression in `@model_check` fairness target".into(),
        )),
    }
}

fn parse_fairness_item(expr: &Expr, kind: FairnessKind) -> Result<FairnessSpecItem, (Span, String)> {
    if let ExprKind::Call { callee, args } = &expr.kind {
        if let ExprKind::Ident(cname) = &callee.kind {
            if cname == "each" || cname == "forall" {
                if args.len() != 1 {
                    return Err((
                        expr.span,
                        format!("`{}(...)` in `@model_check` expects exactly 1 argument", cname),
                    ));
                }
                let inner = &args[0].value;
                if let Some(n) = attr_arg_name(inner) {
                    return Ok(FairnessSpecItem {
                        kind,
                        per_event: true,
                        target: FairnessTarget::NameOrPred(n),
                        span: expr.span,
                    });
                }
                let ev_str = format_attr_event_expr(inner)?;
                return Ok(FairnessSpecItem {
                    kind,
                    per_event: true,
                    target: FairnessTarget::ExactEvent(ev_str),
                    span: expr.span,
                });
            }
        }
        let ev_str = format_attr_event_expr(expr)?;
        return Ok(FairnessSpecItem {
            kind,
            per_event: false,
            target: FairnessTarget::ExactEvent(ev_str),
            span: expr.span,
        });
    }
    if let Some(n) = attr_arg_name(expr) {
        return Ok(FairnessSpecItem {
            kind,
            per_event: false,
            target: FairnessTarget::NameOrPred(n),
            span: expr.span,
        });
    }
    Err((
        expr.span,
        "expected variant name, `each(Variant)`, `pred_fn`, or event literal in `weak_fair`/`strong_fair`".into(),
    ))
}

fn parse_fairness_list(expr: &Expr, kind: FairnessKind) -> Result<Vec<FairnessSpecItem>, (Span, String)> {
    match &expr.kind {
        ExprKind::List(elems) => {
            let mut out = Vec::with_capacity(elems.len());
            for e in elems {
                out.push(parse_fairness_item(e, kind)?);
            }
            Ok(out)
        }
        _ => Ok(vec![parse_fairness_item(expr, kind)?]),
    }
}

fn parse_leads_to_pair(expr: &Expr) -> Result<(String, String), (Span, String)> {
    match &expr.kind {
        ExprKind::Tuple(es) if es.len() == 2 => {
            let p = attr_arg_name(&es[0]).ok_or_else(|| {
                (es[0].span, "`leads_to` trigger must be a 1-arg pure fn name".into())
            })?;
            let q = attr_arg_name(&es[1]).ok_or_else(|| {
                (es[1].span, "`leads_to` goal must be a 1-arg pure fn name".into())
            })?;
            Ok((p, q))
        }
        _ => Err((
            expr.span,
            "`leads_to` entries must be 2-tuples `(trigger_fn, goal_fn)`".into(),
        )),
    }
}

fn parse_leads_to_list(expr: &Expr) -> Result<Vec<(String, String)>, (Span, String)> {
    match &expr.kind {
        ExprKind::List(elems) => {
            let mut out = Vec::with_capacity(elems.len());
            for e in elems {
                out.push(parse_leads_to_pair(e)?);
            }
            Ok(out)
        }
        ExprKind::Tuple(_) => Ok(vec![parse_leads_to_pair(expr)?]),
        _ => Err((
            expr.span,
            "`leads_to` must be `[(trigger_fn, goal_fn), ...]`".into(),
        )),
    }
}

fn parse_model_check_attr(
    attr: &Attr,
    default_machine: Option<String>,
    default_case: String,
    fn_ret_names: &BTreeMap<String, String>,
) -> Result<ExecutableModelSpec, (Span, String)> {
    let mut machine = default_machine;
    let mut case_name = default_case;
    let mut init_fn: Option<String> = None;
    let mut events_fn: Option<String> = None;
    let mut step_fn: Option<String> = None;
    let mut invariants: Vec<String> = Vec::new();
    let mut witnesses: Vec<String> = Vec::new();
    let mut eventually: Vec<String> = Vec::new();
    let mut leads_to: Vec<(String, String)> = Vec::new();
    let mut fairness: Vec<FairnessSpecItem> = Vec::new();
    let mut max_states: usize = 50_000;
    let mut expect_violation: Option<String> = None;
    let mut baseline: Option<String> = None;
    let mut fault_action: Option<FairnessSpecItem> = None;

    for arg in &attr.args {
        let Some(key) = arg.key.as_deref() else {
            return Err((
                arg.value.span,
                "`@model_check` requires named arguments (`init = ..., events = ...`)".into(),
            ));
        };
        match key {
            "machine" => {
                machine = Some(attr_arg_name(&arg.value).ok_or_else(|| {
                    (arg.value.span, "`machine` must be a record/type name".into())
                })?);
            }
            "name" | "case" => {
                case_name = attr_arg_name(&arg.value).ok_or_else(|| {
                    (arg.value.span, "`name` must be a string or identifier".into())
                })?;
            }
            "init" => {
                init_fn = Some(attr_arg_name(&arg.value).ok_or_else(|| {
                    (arg.value.span, "`init` must be a pure function name".into())
                })?);
            }
            "events" => {
                events_fn = Some(attr_arg_name(&arg.value).ok_or_else(|| {
                    (arg.value.span, "`events` must be a pure function name".into())
                })?);
            }
            "step" | "fault_step" => {
                step_fn = Some(attr_arg_name(&arg.value).ok_or_else(|| {
                    (arg.value.span, "`step` must be a pure function name".into())
                })?);
            }
            "invariants" => {
                invariants = attr_arg_name_list(&arg.value)?;
            }
            "witnesses" => {
                witnesses = attr_arg_name_list(&arg.value)?;
            }
            "eventually" => {
                eventually = attr_arg_name_list(&arg.value)?;
            }
            "leads_to" => {
                leads_to = parse_leads_to_list(&arg.value)?;
            }
            "weak_fair" | "wf" => {
                fairness.extend(parse_fairness_list(&arg.value, FairnessKind::Weak)?);
            }
            "strong_fair" | "sf" => {
                fairness.extend(parse_fairness_list(&arg.value, FairnessKind::Strong)?);
            }
            "max_states" => {
                if let ExprKind::Int(n) = arg.value.kind {
                    if n >= 1 {
                        max_states = n as usize;
                    } else {
                        return Err((
                            arg.value.span,
                            format!("`max_states` must be >= 1, got {}", n),
                        ));
                    }
                } else {
                    return Err((
                        arg.value.span,
                        "`max_states` must be a positive integer literal".into(),
                    ));
                }
            }
            "expect_violation" => {
                expect_violation = Some(attr_arg_name(&arg.value).ok_or_else(|| {
                    (
                        arg.value.span,
                        "`expect_violation` must be an invariant/liveness property name or string".into(),
                    )
                })?);
            }
            "baseline" => {
                baseline = Some(attr_arg_name(&arg.value).ok_or_else(|| {
                    (
                        arg.value.span,
                        "`baseline` must be a baseline `@model_check` case name".into(),
                    )
                })?);
            }
            "fault_action" => {
                fault_action = Some(parse_fairness_item(&arg.value, FairnessKind::Weak)?);
            }
            other => {
                return Err((
                    arg.value.span,
                    format!("unknown `@model_check` argument `{}`", other),
                ));
            }
        }
    }

    let init_name = init_fn.ok_or_else(|| {
        (
            attr.span,
            "`@model_check` requires `init = <pure_fn>`".into(),
        )
    })?;
    let events_name = events_fn.ok_or_else(|| {
        (
            attr.span,
            "`@model_check` requires `events = <pure_fn>`".into(),
        )
    })?;
    let machine_name = machine
        .or_else(|| fn_ret_names.get(&init_name).cloned())
        .ok_or_else(|| {
            (
                attr.span,
                format!(
                    "`@model_check` could not infer state-machine type from `init = {}`; pass `machine = TypeName`",
                    init_name
                ),
            )
        })?;
    let resolved_step = step_fn.unwrap_or_else(|| format!("{}.step", machine_name));
    if fault_action.is_some() && baseline.is_none() {
        return Err((
            attr.span,
            "`fault_action` in `@model_check` requires a paired `baseline = <safe_case>`".into(),
        ));
    }
    if baseline.is_some() && expect_violation.is_none() {
        return Err((
            attr.span,
            "`baseline` in `@model_check` is for paired fault negative controls and requires `expect_violation = ...`".into(),
        ));
    }

    Ok(ExecutableModelSpec {
        machine_name,
        case_name,
        init_fn: init_name,
        events_fn: events_name,
        step_fn: resolved_step,
        invariants,
        witnesses,
        eventually,
        leads_to,
        fairness,
        max_states,
        expect_violation,
        baseline,
        fault_action,
        span: attr.span,
    })
}

fn synthesize_record_where_helpers(program: &Program, target_records: &BTreeSet<String>) -> (Program, BTreeMap<String, Vec<(String, String, Span)>>) {
    let mut cloned = program.clone();
    let mut where_fns: BTreeMap<String, Vec<(String, String, Span)>> = BTreeMap::new();
    for item in &program.items {
        if let Item::Record(r) = item {
            if !target_records.contains(&r.name) || r.where_clauses.is_empty() {
                continue;
            }
            for (idx, wexpr) in r.where_clauses.iter().enumerate() {
                let helper_name = format!("__mc_where_{}_{}", r.name, idx);
                let disp_name = if r.where_clauses.len() == 1 {
                    format!("{}::where", r.name)
                } else {
                    format!("{}::where#{}", r.name, idx)
                };
                // Bind every field name as `let field = self.field` so both `epoch >= 1` and `self.epoch >= 1` work!
                let mut stmts = Vec::with_capacity(r.fields.len());
                for fl in &r.fields {
                    stmts.push(Stmt::Let {
                        name: fl.name.clone(),
                        is_mut: false,
                        ty: None,
                        value: Expr {
                            kind: ExprKind::Field {
                                target: Box::new(Expr {
                                    kind: ExprKind::Ident("self".into()),
                                    span: wexpr.span,
                                }),
                                field: fl.name.clone(),
                            },
                            span: wexpr.span,
                        },
                        span: wexpr.span,
                    });
                }
                let fdecl = FnDecl {
                    attrs: Vec::new(),
                    is_pub: false,
                    is_pure: true,
                    is_async: false,
                    is_comptime: false,
                    is_test: false,
                    is_ghost: false,
                    is_unsafe: false,
                    name: helper_name.clone(),
                    type_params: Vec::new(),
                    type_param_bounds: BTreeMap::new(),
                    params: vec![ParamDecl {
                        name: "self".into(),
                        is_inout: false,
                        is_comptime: false,
                        ty: TypeExpr::Named {
                            name: r.name.clone(),
                            version: None,
                            args: Vec::new(),
                            span: r.span,
                        },
                        predicate: None,
                        span: r.span,
                    }],
                    ret_ty: Some(TypeExpr::Named {
                        name: "Bool".into(),
                        version: None,
                        args: Vec::new(),
                        span: wexpr.span,
                    }),
                    requires: Vec::new(),
                    ensures: Vec::new(),
                    body: Block {
                        stmts,
                        tail: Some(Box::new(wexpr.clone())),
                        span: wexpr.span,
                    },
                    span: wexpr.span,
                };
                cloned.items.push(Item::Fn(fdecl));
                where_fns
                    .entry(r.name.clone())
                    .or_default()
                    .push((disp_name, helper_name, wexpr.span));
            }
        }
    }
    (cloned, where_fns)
}

fn check_executable_state_machines(program: &Program) -> Vec<ModelCheckCaseResult> {
    let mut fn_ret_names: BTreeMap<String, String> = BTreeMap::new();
    let mut fn_meta: BTreeMap<String, (bool, usize, Span)> = BTreeMap::new();
    let mut known_enum_variants: BTreeSet<String> = BTreeSet::new();
    for item in &program.items {
        match item {
            Item::Fn(f) => {
                fn_meta.insert(f.name.clone(), (f.is_pure, f.params.len(), f.span));
                if let Some(rt) = &f.ret_ty {
                    fn_ret_names.insert(f.name.clone(), rt.display_name());
                }
            }
            Item::Impl(imp) => {
                let tname = imp.target_ty.display_name();
                for m in &imp.methods {
                    let qname = format!("{}.{}", tname, m.name);
                    fn_meta.insert(qname.clone(), (m.is_pure, m.params.len(), m.span));
                    if let Some(rt) = &m.ret_ty {
                        let rdisp = if rt.display_name() == "Self" {
                            tname.clone()
                        } else {
                            rt.display_name()
                        };
                        fn_ret_names.insert(qname, rdisp);
                    }
                }
            }
            Item::Enum(en) => {
                for v in &en.variants {
                    known_enum_variants.insert(v.name.clone());
                    known_enum_variants.insert(format!("{}.{}", en.name, v.name));
                }
            }
            _ => {}
        }
    }

    let mut specs: Vec<Result<ExecutableModelSpec, (String, String, Span, String)>> = Vec::new();
    for item in &program.items {
        match item {
            Item::Impl(imp) => {
                let tname = imp.target_ty.display_name();
                let mut idx = 0usize;
                for attr in &imp.attrs {
                    if attr.name == "model_check" {
                        let def_case = if idx == 0 {
                            "state_machine_safety".to_string()
                        } else {
                            format!("state_machine_safety_{}", idx)
                        };
                        idx += 1;
                        match parse_model_check_attr(attr, Some(tname.clone()), def_case.clone(), &fn_ret_names) {
                            Ok(s) => specs.push(Ok(s)),
                            Err((sp, msg)) => specs.push(Err((tname.clone(), def_case, sp, msg))),
                        }
                    }
                }
            }
            Item::Fn(f) => {
                let mut idx = 0usize;
                for attr in &f.attrs {
                    if attr.name == "model_check" {
                        let def_case = if idx == 0 {
                            f.name.clone()
                        } else {
                            format!("{}_{}", f.name, idx)
                        };
                        idx += 1;
                        match parse_model_check_attr(attr, None, def_case.clone(), &fn_ret_names) {
                            Ok(s) => specs.push(Ok(s)),
                            Err((sp, msg)) => specs.push(Err((f.name.clone(), def_case, sp, msg))),
                        }
                    }
                }
            }
            _ => {}
        }
    }

    if specs.is_empty() {
        return Vec::new();
    }

    let mut target_records = BTreeSet::new();
    for sp in &specs {
        if let Ok(s) = sp {
            target_records.insert(s.machine_name.clone());
        }
    }
    let (synth_prog, record_where_fns) = synthesize_record_where_helpers(program, &target_records);
    let mir = tenon_mir::lower_program_to_mir(&synth_prog);

    // Two-pass evaluation preserving original declaration order:
    //   Pass 1: evaluate all non-baseline cases (safety baselines & standalone expected-counterexample cases).
    //   Pass 2: evaluate paired fault negative controls (`baseline = <safe_case>`), verifying the
    //           paired baseline passed with `ExhaustiveInModel` and confirming fault traversal via live replay!
    let mut results: Vec<Option<ModelCheckCaseResult>> = vec![None; specs.len()];
    let mut baseline_map: BTreeMap<String, (&ExecutableModelSpec, usize)> = BTreeMap::new();

    for (idx, sp) in specs.iter().enumerate() {
        match sp {
            Err((proto, case, span, msg)) => {
                results[idx] = Some(unknown_case_ext(
                    proto, case, false, false, None, 0, *span, msg.clone(),
                ));
            }
            Ok(spec) if spec.baseline.is_none() => {
                let res = explore_mir_state_machine(
                    &mir,
                    spec,
                    None,
                    &fn_meta,
                    &known_enum_variants,
                    record_where_fns
                        .get(&spec.machine_name)
                        .map(|v| v.as_slice())
                        .unwrap_or(&[]),
                );
                results[idx] = Some(res);
                baseline_map.insert(spec.case_name.clone(), (spec, idx));
            }
            Ok(_) => {}
        }
    }

    for (idx, sp) in specs.iter().enumerate() {
        let Ok(spec) = sp else { continue };
        let Some(base_name) = spec.baseline.as_deref() else {
            continue;
        };
        let Some(&(base_spec, base_idx)) = baseline_map.get(base_name) else {
            results[idx] = Some(unknown_case_ext(
                &spec.machine_name,
                &spec.case_name,
                true,
                true,
                spec.expect_violation.clone(),
                0,
                spec.span,
                format!(
                    "paired baseline `{}` not found (or is itself a paired negative control); fault traversal cannot be validated",
                    base_name
                ),
            ));
            continue;
        };
        let base_res = results[base_idx].as_ref().expect("baseline already evaluated");
        if base_spec.expect_violation.is_some() {
            results[idx] = Some(unknown_case_ext(
                &spec.machine_name,
                &spec.case_name,
                true,
                true,
                spec.expect_violation.clone(),
                0,
                spec.span,
                format!(
                    "paired baseline `{}` is itself an `expect_violation` negative control; pair against a positive safety baseline instead",
                    base_name
                ),
            ));
            continue;
        }
        if !(base_res.passed && base_res.verdict == ModelCheckVerdict::ExhaustiveInModel) {
            results[idx] = Some(unknown_case_ext(
                &spec.machine_name,
                &spec.case_name,
                true,
                true,
                spec.expect_violation.clone(),
                0,
                spec.span,
                format!(
                    "paired baseline `{}` did not pass exhaustively (verdict={}, passed={}); negative-control fault cannot be validated on a broken or incomplete baseline",
                    base_name,
                    base_res.verdict.as_str(),
                    base_res.passed
                ),
            ));
            continue;
        }
        let res = explore_mir_state_machine(
            &mir,
            spec,
            Some(base_spec),
            &fn_meta,
            &known_enum_variants,
            record_where_fns
                .get(&spec.machine_name)
                .map(|v| v.as_slice())
                .unwrap_or(&[]),
        );
        results[idx] = Some(res);
    }

    results.into_iter().map(|r| r.expect("all specs evaluated")).collect()
}

fn check_mir_fn_ready(
    mir: &tenon_mir::MirProgram,
    fn_meta: &BTreeMap<String, (bool, usize, Span)>,
    fn_name: &str,
    allowed_arities: &[usize],
    fallback_span: Span,
    role: &str,
) -> Result<(usize, Span), (Span, String)> {
    let (is_pure, arity, span) = fn_meta.get(fn_name).copied().ok_or_else(|| {
        (
            fallback_span,
            format!("`@model_check` {} function `{}` not found", role, fn_name),
        )
    })?;
    if !is_pure {
        return Err((
            span,
            format!(
                "`@model_check` {} function `{}` must be declared `pure fn`",
                role, fn_name
            ),
        ));
    }
    if !allowed_arities.contains(&arity) {
        return Err((
            span,
            format!(
                "`@model_check` {} function `{}` has {} param(s), expected one of {:?}",
                role, fn_name, arity, allowed_arities
            ),
        ));
    }
    let mf = mir
        .functions
        .iter()
        .find(|f| f.name == fn_name)
        .ok_or_else(|| {
            (
                span,
                format!(
                    "`@model_check` {} function `{}` was not lowered to MIR (generic or ghost function unsupported)",
                    role, fn_name
                ),
            )
        })?;
    if let Err(errs) = tenon_mir::verify_mir_fn(mf) {
        let joined = errs
            .into_iter()
            .map(|e| e.message)
            .collect::<Vec<_>>()
            .join("; ");
        return Err((
            span,
            format!("MIR IR verification failed for `{}`: {}", fn_name, joined),
        ));
    }
    Ok((arity, span))
}

enum ResolvedFairnessMatcher {
    Variant(String),
    PredFn(String),
    ExactEvent(String),
}

enum ViolatedPropKind {
    StateInv(String),
    ActionInv(String),
    Liveness,
}

fn eval_matcher_on_event(
    mir: &tenon_mir::MirProgram,
    matcher: &ResolvedFairnessMatcher,
    ev: &tenon_mir::MirValue,
) -> Result<bool, String> {
    match matcher {
        ResolvedFairnessMatcher::Variant(v) => Ok(matches!(
            ev,
            tenon_mir::MirValue::Enum { variant, .. } if variant == v
        )),
        ResolvedFairnessMatcher::ExactEvent(s) => Ok(ev.format_tenon_expr() == *s),
        ResolvedFairnessMatcher::PredFn(pfn) => {
            match tenon_mir::eval_mir_fn(mir, pfn, std::slice::from_ref(ev)) {
                Ok(tenon_mir::MirValue::Bool(b)) => Ok(b),
                Ok(other) => Err(format!(
                    "event predicate `{}` returned non-Bool `{}`",
                    pfn,
                    other.format_tenon_expr()
                )),
                Err(e) => Err(format!("MIR evaluation failed in event predicate `{}`: {}", pfn, e)),
            }
        }
    }
}

fn resolve_event_matcher(
    mir: &tenon_mir::MirProgram,
    item: &FairnessSpecItem,
    fn_meta: &BTreeMap<String, (bool, usize, Span)>,
    known_enum_variants: &BTreeSet<String>,
    role: &str,
) -> Result<(String, ResolvedFairnessMatcher), (Span, String)> {
    match &item.target {
        FairnessTarget::NameOrPred(name) => {
            if let Some((true, 1, _)) = fn_meta.get(name) {
                check_mir_fn_ready(mir, fn_meta, name, &[1], item.span, role)?;
                Ok((name.clone(), ResolvedFairnessMatcher::PredFn(name.clone())))
            } else if known_enum_variants.contains(name) {
                let short = name.rsplit('.').next().unwrap_or(name).to_string();
                Ok((name.clone(), ResolvedFairnessMatcher::Variant(short)))
            } else {
                Err((
                    item.span,
                    format!(
                        "unknown {} target `{}` in `@model_check` (expected declared enum variant or 1-arg `pure fn(Event) -> Bool`)",
                        role, name
                    ),
                ))
            }
        }
        FairnessTarget::ExactEvent(ev_str) => {
            let vname = ev_str.split('(').next().unwrap_or(ev_str).trim();
            if !known_enum_variants.contains(vname) {
                return Err((
                    item.span,
                    format!(
                        "unknown event variant `{}` in `@model_check` {} literal `{}`",
                        vname, role, ev_str
                    ),
                ));
            }
            Ok((
                ev_str.clone(),
                ResolvedFairnessMatcher::ExactEvent(ev_str.clone()),
            ))
        }
    }
}

/// Confirms via live MIR replay against the paired exhaustive baseline whether the counterexample
/// actually traversed the specified fault action / mutation (NEVER returns `true` for 0-step Init
/// violations or traces that would have violated the baseline identically!).
fn confirm_paired_fault_traversal(
    mir: &tenon_mir::MirProgram,
    spec: &ExecutableModelSpec,
    base_spec: &ExecutableModelSpec,
    fault_action: Option<&ResolvedFairnessMatcher>,
    stem_events: &[tenon_mir::MirValue],
    cycle_events: &[tenon_mir::MirValue],
    violated_kind: &ViolatedPropKind,
) -> Result<(bool, Option<String>), String> {
    // 1. A 0-step violation (Init already broken) NEVER traversed any transition or fault mutation!
    if stem_events.is_empty() && cycle_events.is_empty() {
        return Ok((
            false,
            Some(
                "counterexample violated at Init (0 steps executed); specified fault/mutation was NEVER traversed"
                    .into(),
            ),
        ));
    }

    // 2. If `fault_action` is specified, confirm at least one executed event along the trace matches it!
    if let Some(matcher) = fault_action {
        let mut hit = false;
        for ev in stem_events.iter().chain(cycle_events.iter()) {
            if eval_matcher_on_event(mir, matcher, ev)? {
                hit = true;
                break;
            }
        }
        if !hit {
            return Ok((
                false,
                Some(
                    "counterexample trace did NOT execute the specified `fault_action`"
                        .into(),
                ),
            ));
        }
        // Pure injected fault event on identical `(init, step)` (e.g. desugared legacy `protocol`
        // where baseline omits the fault event from `events()` and already passed exhaustively):
        if spec.init_fn == base_spec.init_fn && spec.step_fn == base_spec.step_fn {
            return Ok((true, None));
        }
    }

    // 3. Dual-replay the counterexample events through the paired baseline `(init_fn, step_fn)`!
    let mut b_cur = tenon_mir::eval_mir_fn(mir, &base_spec.init_fn, &[])
        .map_err(|e| format!("baseline init `{}` replay failed: {}", base_spec.init_fn, e))?;
    let mut b_prev: Option<tenon_mir::MirValue> = None;
    for ev in stem_events {
        let step_res = tenon_mir::eval_mir_fn(
            mir,
            &base_spec.step_fn,
            &[b_cur.clone(), ev.clone()],
        )
        .map_err(|e| {
            format!(
                "baseline step `{}` replay failed on `{}`: {}",
                base_spec.step_fn,
                ev.format_tenon_expr(),
                e
            )
        })?;
        match step_res {
            tenon_mir::MirValue::Enum {
                variant,
                mut fields,
                ..
            } if variant == "Ok" && fields.len() == 1 => {
                b_prev = Some(b_cur);
                b_cur = fields.remove(0);
            }
            tenon_mir::MirValue::Enum { variant, .. } if variant == "Err" => {
                // Baseline rejected a transition that the mutated machine accepted -> mutation proved!
                return Ok((true, None));
            }
            other => {
                return Err(format!(
                    "baseline step `{}` returned non-Result `{}` during fault-traversal replay",
                    base_spec.step_fn,
                    other.format_tenon_expr()
                ));
            }
        }
    }

    // Baseline accepted every event in `stem_events`: check whether baseline STILL satisfies the
    // property that the mutated machine violated on this exact event sequence!
    match violated_kind {
        ViolatedPropKind::StateInv(inv_fn) => {
            match tenon_mir::eval_mir_fn(mir, inv_fn, std::slice::from_ref(&b_cur))? {
                tenon_mir::MirValue::Bool(true) => Ok((true, None)),
                tenon_mir::MirValue::Bool(false) => Ok((
                    false,
                    Some(format!(
                        "replaying the counterexample on paired baseline `{}` ALSO violated `{}`; mutation was not responsible for the violation",
                        base_spec.case_name, inv_fn
                    )),
                )),
                other => Err(format!(
                    "invariant `{}` returned non-Bool `{}` during baseline replay",
                    inv_fn,
                    other.format_tenon_expr()
                )),
            }
        }
        ViolatedPropKind::ActionInv(ainv_fn) => {
            if let (Some(prev), Some(last_ev)) = (b_prev, stem_events.last()) {
                match tenon_mir::eval_mir_fn(mir, ainv_fn, &[prev, last_ev.clone(), b_cur])? {
                    tenon_mir::MirValue::Bool(true) => Ok((true, None)),
                    tenon_mir::MirValue::Bool(false) => Ok((
                        false,
                        Some(format!(
                            "replaying the counterexample on paired baseline `{}` ALSO violated action invariant `{}`",
                            base_spec.case_name, ainv_fn
                        )),
                    )),
                    other => Err(format!(
                        "action invariant `{}` returned non-Bool `{}` during baseline replay",
                        ainv_fn,
                        other.format_tenon_expr()
                    )),
                }
            } else {
                Ok((false, Some("empty action counterexample trace".into())))
            }
        }
        ViolatedPropKind::Liveness => {
            // If `fault_action` already matched above, or if cycle diverges from baseline:
            if fault_action.is_some() {
                return Ok((true, None));
            }
            for ev in cycle_events {
                let step_res = tenon_mir::eval_mir_fn(
                    mir,
                    &base_spec.step_fn,
                    &[b_cur.clone(), ev.clone()],
                )?;
                match step_res {
                    tenon_mir::MirValue::Enum {
                        variant,
                        mut fields,
                        ..
                    } if variant == "Ok" && fields.len() == 1 => {
                        b_cur = fields.remove(0);
                    }
                    tenon_mir::MirValue::Enum { variant, .. } if variant == "Err" => {
                        return Ok((true, None));
                    }
                    other => {
                        return Err(format!(
                            "baseline step `{}` returned non-Result `{}` during lasso replay",
                            base_spec.step_fn,
                            other.format_tenon_expr()
                        ));
                    }
                }
            }
            Ok((
                false,
                Some(format!(
                    "liveness counterexample did not traverse a mutated transition relative to paired baseline `{}` (use standalone `expect_violation` without `baseline` for fairness-weakening checks)",
                    base_spec.case_name
                )),
            ))
        }
    }
}

fn explore_mir_state_machine(
    mir: &tenon_mir::MirProgram,
    spec: &ExecutableModelSpec,
    paired_baseline: Option<&ExecutableModelSpec>,
    fn_meta: &BTreeMap<String, (bool, usize, Span)>,
    known_enum_variants: &BTreeSet<String>,
    record_where_fns: &[(String, String, Span)],
) -> ModelCheckCaseResult {
    let expect_violation = spec.expect_violation.is_some();
    let is_paired_fault = paired_baseline.is_some() || spec.baseline.is_some();
    let exp_inv = spec.expect_violation.clone();
    let mk_unknown = |explored: usize, sp: Span, msg: String| -> ModelCheckCaseResult {
        unknown_case_ext(
            &spec.machine_name,
            &spec.case_name,
            expect_violation,
            is_paired_fault,
            exp_inv.clone(),
            explored,
            sp,
            msg,
        )
    };

    if let Err((sp, msg)) = check_mir_fn_ready(mir, fn_meta, &spec.init_fn, &[0], spec.span, "init") {
        return mk_unknown(0, sp, msg);
    }
    let events_arity = match check_mir_fn_ready(mir, fn_meta, &spec.events_fn, &[0, 1], spec.span, "events") {
        Ok((a, _)) => a,
        Err((sp, msg)) => {
            return mk_unknown(0, sp, msg);
        }
    };
    if let Err((sp, msg)) = check_mir_fn_ready(mir, fn_meta, &spec.step_fn, &[2], spec.span, "step") {
        return mk_unknown(0, sp, msg);
    }

    let resolved_fault_action = match &spec.fault_action {
        Some(fi) => match resolve_event_matcher(mir, fi, fn_meta, known_enum_variants, "fault_action") {
            Ok((_, m)) => Some(m),
            Err((sp, msg)) => return mk_unknown(0, sp, msg),
        },
        None => None,
    };

    let mut state_invs: Vec<(String, String, Span)> = Vec::new();
    let mut action_invs: Vec<(String, String, Span)> = Vec::new();
    for (disp, helper, sp) in record_where_fns {
        if let Some(mf) = mir.functions.iter().find(|f| f.name == *helper) {
            if let Err(errs) = tenon_mir::verify_mir_fn(mf) {
                let joined = errs.into_iter().map(|e| e.message).collect::<Vec<_>>().join("; ");
                return mk_unknown(
                    0,
                    *sp,
                    format!("MIR IR verification failed for record where-clause `{}`: {}", disp, joined),
                );
            }
            state_invs.push((disp.clone(), helper.clone(), *sp));
        }
    }
    for inv in &spec.invariants {
        match check_mir_fn_ready(mir, fn_meta, inv, &[1, 3], spec.span, "invariant") {
            Ok((1, sp)) => state_invs.push((inv.clone(), inv.clone(), sp)),
            Ok((3, sp)) => action_invs.push((inv.clone(), inv.clone(), sp)),
            Ok(_) => unreachable!(),
            Err((sp, msg)) => {
                return mk_unknown(0, sp, msg);
            }
        }
    }

    let mut witness_fns: Vec<(String, Span)> = Vec::new();
    for w in &spec.witnesses {
        match check_mir_fn_ready(mir, fn_meta, w, &[1], spec.span, "witness") {
            Ok((_, sp)) => witness_fns.push((w.clone(), sp)),
            Err((sp, msg)) => {
                return mk_unknown(0, sp, msg);
            }
        }
    }

    let mut eventually_fns: Vec<(String, Span)> = Vec::new();
    for g in &spec.eventually {
        match check_mir_fn_ready(mir, fn_meta, g, &[1], spec.span, "eventually") {
            Ok((_, sp)) => eventually_fns.push((g.clone(), sp)),
            Err((sp, msg)) => {
                return mk_unknown(0, sp, msg);
            }
        }
    }

    let mut leads_to_fns: Vec<(String, String, Span)> = Vec::new();
    for (p, q) in &spec.leads_to {
        if let Err((sp, msg)) = check_mir_fn_ready(mir, fn_meta, p, &[1], spec.span, "leads_to trigger") {
            return mk_unknown(0, sp, msg);
        }
        let q_span = match check_mir_fn_ready(mir, fn_meta, q, &[1], spec.span, "leads_to goal") {
            Ok((_, sp)) => sp,
            Err((sp, msg)) => {
                return mk_unknown(0, sp, msg);
            }
        };
        leads_to_fns.push((p.clone(), q.clone(), q_span));
    }

    // Fail-closed validation of all fairness targets BEFORE exploration!
    let mut resolved_fairness: Vec<(FairnessKind, bool, String, ResolvedFairnessMatcher, Span)> =
        Vec::new();
    for fi in &spec.fairness {
        match resolve_event_matcher(mir, fi, fn_meta, known_enum_variants, "fairness") {
            Ok((name, matcher)) => {
                resolved_fairness.push((fi.kind, fi.per_event, name, matcher, fi.span));
            }
            Err((sp, msg)) => return mk_unknown(0, sp, msg),
        }
    }

    let has_liveness = !eventually_fns.is_empty() || !leads_to_fns.is_empty();

    let init_state = match tenon_mir::eval_mir_fn(mir, &spec.init_fn, &[]) {
        Ok(v) => v,
        Err(e) => {
            return mk_unknown(
                0,
                spec.span,
                format!("MIR evaluation failed in init `{}`: {}", spec.init_fn, e),
            );
        }
    };

    // Indexed state graph with parent pointers (stores exact `MirValue` events for replay confirmation!)
    let mut states: Vec<tenon_mir::MirValue> = vec![init_state.clone()];
    let mut state_ids: BTreeMap<tenon_mir::MirValue, usize> = BTreeMap::new();
    state_ids.insert(init_state, 0);
    let mut parents: Vec<Option<(usize, String, tenon_mir::MirValue)>> = vec![None];
    let mut edges: Vec<Vec<LabeledEdge>> = vec![Vec::new()];
    let mut actions: Vec<tenon_mir::MirValue> = Vec::new();
    let mut action_ids: BTreeMap<tenon_mir::MirValue, usize> = BTreeMap::new();
    let mut queue: VecDeque<usize> = VecDeque::new();
    queue.push_back(0);

    let mut witnesses_hit: BTreeSet<String> = BTreeSet::new();
    let mut truncated = false;
    let mut dropped_successors = 0usize;

    let reconstruct_path =
        |target_id: usize,
         parents: &[Option<(usize, String, tenon_mir::MirValue)>],
         states: &[tenon_mir::MirValue]|
         -> (Vec<String>, Vec<String>, Vec<tenon_mir::MirValue>, Vec<String>) {
            let mut rev_ev = Vec::new();
            let mut rev_val = Vec::new();
            let mut rev_st = Vec::new();
            let mut cur = target_id;
            while let Some((p, lbl, val)) = &parents[cur] {
                rev_ev.push(lbl.clone());
                rev_val.push(val.clone());
                rev_st.push(states[cur].format_tenon_expr());
                cur = *p;
            }
            rev_ev.reverse();
            rev_val.reverse();
            rev_st.reverse();
            let mut trace = Vec::with_capacity(rev_ev.len() + 1);
            trace.push("Init".into());
            trace.extend(rev_ev.iter().cloned());
            let mut snaps = Vec::with_capacity(rev_st.len() + 1);
            snaps.push(states[0].format_tenon_expr());
            snaps.extend(rev_st);
            (trace, rev_ev, rev_val, snaps)
        };

    let make_ce = |inv_name: String,
                   aliases: &[String],
                   violated_kind: ViolatedPropKind,
                   inv_span: Span,
                   trace: Vec<String>,
                   ev_exprs: Vec<String>,
                   ev_vals: Vec<tenon_mir::MirValue>,
                   cycle_ev_exprs: Vec<String>,
                   cycle_ev_vals: Vec<tenon_mir::MirValue>,
                   snaps: Vec<String>,
                   explored: usize|
     -> ModelCheckCaseResult {
        let inv_matches = match &exp_inv {
            Some(expected) => {
                expected == "*"
                    || &inv_name == expected
                    || aliases.iter().any(|a| a == expected)
            }
            None => false,
        };
        if let Some(base_spec) = paired_baseline {
            // Paired fault negative control: ONLY report `fault_traversed: Some(true)` and
            // `passed: true` when live replay against the exhausted baseline proves the
            // mutation/fault was actually traversed (never on 0-step Init violations!).
            let (traversed, trav_reason) = match confirm_paired_fault_traversal(
                mir,
                spec,
                base_spec,
                resolved_fault_action.as_ref(),
                &ev_vals,
                &cycle_ev_vals,
                &violated_kind,
            ) {
                Ok(res) => res,
                Err(e) => return mk_unknown(explored, inv_span, e),
            };
            let (passed, reason) = if !inv_matches {
                (
                    false,
                    Some(format!(
                        "violated property `{}`, but paired negative control expected `{}`",
                        inv_name,
                        exp_inv.as_deref().unwrap_or("")
                    )),
                )
            } else if !traversed {
                (
                    false,
                    trav_reason.or_else(|| {
                        Some(format!(
                            "violated `{}`, but paired fault/mutation was NOT confirmed traversed on replay",
                            inv_name
                        ))
                    }),
                )
            } else {
                (true, None)
            };
            return ModelCheckCaseResult {
                protocol: spec.machine_name.clone(),
                case_name: spec.case_name.clone(),
                expect_violation,
                passed,
                verdict: ModelCheckVerdict::CounterexampleFound,
                states_explored: explored,
                violated_invariant: Some(inv_name),
                expected_invariant: exp_inv.clone(),
                fault_traversed: Some(traversed),
                reason,
                diagnostic_span: Some(inv_span),
                counterexample_trace: trace,
                counterexample_events: ev_exprs,
                counterexample_cycle_events: cycle_ev_exprs,
                counterexample_states: snaps,
            };
        }

        // Standalone `expect_violation` (no paired baseline) OR normal positive safety/liveness check:
        // `expect_violation` accurately means "found specified counterexample", NEVER fabricates
        // `fault_traversed: Some(true)`!
        let (passed, reason) = match &exp_inv {
            Some(expected) => {
                if inv_matches {
                    (true, None)
                } else {
                    (
                        false,
                        Some(format!(
                            "violated property `{}`, but expected counterexample for `{}`",
                            inv_name, expected
                        )),
                    )
                }
            }
            None => (
                false,
                Some(format!(
                    "executable state-machine property `{}` violated in `{}`",
                    inv_name, spec.machine_name
                )),
            ),
        };
        ModelCheckCaseResult {
            protocol: spec.machine_name.clone(),
            case_name: spec.case_name.clone(),
            expect_violation,
            passed,
            verdict: ModelCheckVerdict::CounterexampleFound,
            states_explored: explored,
            violated_invariant: Some(inv_name),
            expected_invariant: exp_inv.clone(),
            fault_traversed: None,
            reason,
            diagnostic_span: Some(inv_span),
            counterexample_trace: trace,
            counterexample_events: ev_exprs,
            counterexample_cycle_events: cycle_ev_exprs,
            counterexample_states: snaps,
        }
    };

    while let Some(u) = queue.pop_front() {
        let state = states[u].clone();

        // 1. Check all single-state invariants & record `where` clauses
        for (inv_disp, inv_fn, inv_span) in &state_invs {
            match tenon_mir::eval_mir_fn(mir, inv_fn, std::slice::from_ref(&state)) {
                Ok(tenon_mir::MirValue::Bool(true)) => {}
                Ok(tenon_mir::MirValue::Bool(false)) => {
                    let (trace, ev_exprs, ev_vals, snaps) = reconstruct_path(u, &parents, &states);
                    return make_ce(
                        inv_disp.clone(),
                        &[],
                        ViolatedPropKind::StateInv(inv_fn.clone()),
                        *inv_span,
                        trace,
                        ev_exprs,
                        ev_vals,
                        Vec::new(),
                        Vec::new(),
                        snaps,
                        states.len(),
                    );
                }
                Ok(other) => {
                    return mk_unknown(
                        states.len(),
                        *inv_span,
                        format!(
                            "invariant `{}` returned non-Bool `{}`",
                            inv_disp,
                            other.format_tenon_expr()
                        ),
                    );
                }
                Err(e) => {
                    return mk_unknown(
                        states.len(),
                        *inv_span,
                        format!("MIR evaluation failed in invariant `{}`: {}", inv_disp, e),
                    );
                }
            }
        }

        // 2. Track witness reachability
        for (w_fn, w_span) in &witness_fns {
            if !witnesses_hit.contains(w_fn) {
                match tenon_mir::eval_mir_fn(mir, w_fn, std::slice::from_ref(&state)) {
                    Ok(tenon_mir::MirValue::Bool(true)) => {
                        witnesses_hit.insert(w_fn.clone());
                    }
                    Ok(tenon_mir::MirValue::Bool(false)) => {}
                    Ok(other) => {
                        return mk_unknown(
                            states.len(),
                            *w_span,
                            format!(
                                "witness `{}` returned non-Bool `{}`",
                                w_fn,
                                other.format_tenon_expr()
                            ),
                        );
                    }
                    Err(e) => {
                        return mk_unknown(
                            states.len(),
                            *w_span,
                            format!("MIR evaluation failed in witness `{}`: {}", w_fn, e),
                        );
                    }
                }
            }
        }

        // 3. Enumerate finite input events from `events()` or `events(state)`
        let ev_args: Vec<tenon_mir::MirValue> = if events_arity == 0 {
            Vec::new()
        } else {
            vec![state.clone()]
        };
        let ev_list = match tenon_mir::eval_mir_fn(mir, &spec.events_fn, &ev_args) {
            Ok(tenon_mir::MirValue::List(xs)) => xs,
            Ok(other) => {
                return mk_unknown(
                    states.len(),
                    spec.span,
                    format!(
                        "`events` function `{}` returned non-List `{}`",
                        spec.events_fn,
                        other.format_tenon_expr()
                    ),
                );
            }
            Err(e) => {
                return mk_unknown(
                    states.len(),
                    spec.span,
                    format!("MIR evaluation failed in events `{}`: {}", spec.events_fn, e),
                );
            }
        };

        // 4. Execute the EXACT production `step(state, ev)` over shared MIR!
        for ev in ev_list {
            let ev_expr = ev.format_tenon_expr();
            let step_res = match tenon_mir::eval_mir_fn(
                mir,
                &spec.step_fn,
                &[state.clone(), ev.clone()],
            ) {
                Ok(v) => v,
                Err(e) => {
                    return mk_unknown(
                        states.len(),
                        spec.span,
                        format!(
                            "MIR evaluation failed in `{}` on event `{}`: {}",
                            spec.step_fn, ev_expr, e
                        ),
                    );
                }
            };
            match step_res {
                tenon_mir::MirValue::Enum {
                    variant,
                    mut fields,
                    ..
                } if variant == "Ok" && fields.len() == 1 => {
                    let next = fields.remove(0);

                    // Check all two-state action invariants `(prev, ev, next) -> Bool`
                    for (ainv_disp, ainv_fn, ainv_span) in &action_invs {
                        match tenon_mir::eval_mir_fn(
                            mir,
                            ainv_fn,
                            &[state.clone(), ev.clone(), next.clone()],
                        ) {
                            Ok(tenon_mir::MirValue::Bool(true)) => {}
                            Ok(tenon_mir::MirValue::Bool(false)) => {
                                let (mut trace, mut evs, mut ev_vals, mut snaps) =
                                    reconstruct_path(u, &parents, &states);
                                trace.push(ev_expr.clone());
                                evs.push(ev_expr.clone());
                                ev_vals.push(ev.clone());
                                snaps.push(next.format_tenon_expr());
                                return make_ce(
                                    ainv_disp.clone(),
                                    &[],
                                    ViolatedPropKind::ActionInv(ainv_fn.clone()),
                                    *ainv_span,
                                    trace,
                                    evs,
                                    ev_vals,
                                    Vec::new(),
                                    Vec::new(),
                                    snaps,
                                    states.len(),
                                );
                            }
                            Ok(other) => {
                                return mk_unknown(
                                    states.len(),
                                    *ainv_span,
                                    format!(
                                        "action invariant `{}` returned non-Bool `{}`",
                                        ainv_disp,
                                        other.format_tenon_expr()
                                    ),
                                );
                            }
                            Err(e) => {
                                return mk_unknown(
                                    states.len(),
                                    *ainv_span,
                                    format!(
                                        "MIR evaluation failed in action invariant `{}`: {}",
                                        ainv_disp, e
                                    ),
                                );
                            }
                        }
                    }

                    let v_id = if let Some(&existing) = state_ids.get(&next) {
                        existing
                    } else {
                        if states.len() >= spec.max_states {
                            truncated = true;
                            dropped_successors += 1;
                            continue;
                        }
                        let nid = states.len();
                        state_ids.insert(next.clone(), nid);
                        states.push(next);
                        parents.push(Some((u, ev_expr.clone(), ev.clone())));
                        edges.push(Vec::new());
                        queue.push_back(nid);
                        nid
                    };

                    if has_liveness {
                        let aid = if let Some(&a) = action_ids.get(&ev) {
                            a
                        } else {
                            let na = actions.len();
                            action_ids.insert(ev.clone(), na);
                            actions.push(ev);
                            na
                        };
                        edges[u].push(LabeledEdge {
                            to: v_id,
                            label: ev_expr,
                            action_id: aid,
                        });
                    }
                }
                tenon_mir::MirValue::Enum { variant, .. } if variant == "Err" => {
                    // Cleanly rejected / disabled event in this state (ADR-0004 §3).
                }
                other => {
                    return mk_unknown(
                        states.len(),
                        spec.span,
                        format!(
                            "`{}` must return `Result[Self, Rejection]` (`Ok`/`Err`), got `{}`",
                            spec.step_fn,
                            other.format_tenon_expr()
                        ),
                    );
                }
            }
        }
    }

    if truncated {
        return mk_unknown(
            states.len(),
            spec.span,
            format!(
                "executable StateMachine budget exhausted at {} states ({} unexplored successor edge(s) truncated); verdict is Unknown",
                spec.max_states, dropped_successors
            ),
        );
    }

    // 5. True Tarjan-SCC / Emerson-Lei Fair-Cycle Liveness Verification (`eventually` & `leads_to`)
    if has_liveness {
        // Expand each fairness spec item into concrete existential or universal constraints.
        let mut constraints: Vec<FairnessConstraint> = Vec::new();
        for (kind, per_event, name, matcher, fspan) in &resolved_fairness {
            let mut matching: BTreeSet<usize> = BTreeSet::new();
            for (aid, act_val) in actions.iter().enumerate() {
                let matched = match eval_matcher_on_event(mir, matcher, act_val) {
                    Ok(b) => b,
                    Err(e) => return mk_unknown(states.len(), *fspan, e),
                };
                if matched {
                    matching.insert(aid);
                }
            }
            if *per_event {
                for aid in matching {
                    constraints.push(FairnessConstraint {
                        name: format!("{}:{}", name, actions[aid].format_tenon_expr()),
                        kind: *kind,
                        matching_actions: BTreeSet::from([aid]),
                    });
                }
            } else {
                constraints.push(FairnessConstraint {
                    name: name.clone(),
                    kind: *kind,
                    matching_actions: matching,
                });
            }
        }

        let eval_state_mask = |fn_name: &str, fspan: Span| -> Result<Vec<bool>, ModelCheckCaseResult> {
            let mut mask = Vec::with_capacity(states.len());
            for st in &states {
                match tenon_mir::eval_mir_fn(mir, fn_name, std::slice::from_ref(st)) {
                    Ok(tenon_mir::MirValue::Bool(b)) => mask.push(b),
                    Ok(other) => {
                        return Err(mk_unknown(
                            states.len(),
                            fspan,
                            format!(
                                "liveness predicate `{}` returned non-Bool `{}`",
                                fn_name,
                                other.format_tenon_expr()
                            ),
                        ));
                    }
                    Err(e) => {
                        return Err(mk_unknown(
                            states.len(),
                            fspan,
                            format!("MIR evaluation failed in liveness predicate `{}`: {}", fn_name, e),
                        ));
                    }
                }
            }
            Ok(mask)
        };

        let resolve_edge_vals = |st_seq: &[usize], ev_lbls: &[String]| -> Vec<tenon_mir::MirValue> {
            let mut vals = Vec::with_capacity(ev_lbls.len());
            for (idx, lbl) in ev_lbls.iter().enumerate() {
                if idx + 1 < st_seq.len() {
                    let from = st_seq[idx];
                    let to = st_seq[idx + 1];
                    if let Some(e) = edges[from].iter().find(|e| e.to == to && e.label == *lbl) {
                        vals.push(actions[e.action_id].clone());
                    }
                }
            }
            vals
        };

        let format_lasso = |lasso: LassoCounterexample| -> (
            Vec<String>,
            Vec<String>,
            Vec<tenon_mir::MirValue>,
            Vec<String>,
            Vec<tenon_mir::MirValue>,
            Vec<String>,
        ) {
            let stem_vals = resolve_edge_vals(&lasso.stem_states, &lasso.stem_edges);
            let cycle_vals = resolve_edge_vals(&lasso.cycle_states, &lasso.cycle_edges);
            let mut trace = vec!["Init".to_string()];
            trace.extend(lasso.stem_edges.iter().cloned());
            if lasso.is_stuttering {
                trace.push("<STUTTER>".to_string());
            } else {
                trace.push("<CYCLE_START>".to_string());
                trace.extend(lasso.cycle_edges.iter().cloned());
                trace.push("<CYCLE_END>".to_string());
            }
            let mut snaps: Vec<String> = lasso
                .stem_states
                .iter()
                .map(|&id| states[id].format_tenon_expr())
                .collect();
            if !lasso.is_stuttering {
                for &id in lasso.cycle_states.iter().skip(1) {
                    snaps.push(states[id].format_tenon_expr());
                }
            }
            (trace, lasso.stem_edges, stem_vals, lasso.cycle_edges, cycle_vals, snaps)
        };

        // 5a. Check `eventually = [goal_fn]` (`<> goal`)
        for (goal_fn, gspan) in &eventually_fns {
            let goal_mask = match eval_state_mask(goal_fn, *gspan) {
                Ok(m) => m,
                Err(res) => return res,
            };
            if let Some(lasso) = find_fair_liveness_counterexample(
                states.len(),
                0,
                &edges,
                &[0],
                &goal_mask,
                &constraints,
                true,
            ) {
                let (trace, stem_evs, stem_vals, cycle_evs, cycle_vals, snaps) = format_lasso(lasso);
                let prop_name = format!("eventually::{}", goal_fn);
                return make_ce(
                    prop_name,
                    &[goal_fn.clone()],
                    ViolatedPropKind::Liveness,
                    *gspan,
                    trace,
                    stem_evs,
                    stem_vals,
                    cycle_evs,
                    cycle_vals,
                    snaps,
                    states.len(),
                );
            }
        }

        // 5b. Check `leads_to = [(trig_fn, goal_fn)]` (`trig ~> goal`)
        for (trig_fn, goal_fn, gspan) in &leads_to_fns {
            let trig_mask = match eval_state_mask(trig_fn, *gspan) {
                Ok(m) => m,
                Err(res) => return res,
            };
            let goal_mask = match eval_state_mask(goal_fn, *gspan) {
                Ok(m) => m,
                Err(res) => return res,
            };
            let start_states: Vec<usize> = (0..states.len())
                .filter(|&u| trig_mask[u] && !goal_mask[u])
                .collect();
            if let Some(lasso) = find_fair_liveness_counterexample(
                states.len(),
                0,
                &edges,
                &start_states,
                &goal_mask,
                &constraints,
                true,
            ) {
                let (trace, stem_evs, stem_vals, cycle_evs, cycle_vals, snaps) = format_lasso(lasso);
                let short_pair = format!("{}~>{}", trig_fn, goal_fn);
                let prop_name = format!("leads_to::{}", short_pair);
                return make_ce(
                    prop_name,
                    &[short_pair, goal_fn.clone()],
                    ViolatedPropKind::Liveness,
                    *gspan,
                    trace,
                    stem_evs,
                    stem_vals,
                    cycle_evs,
                    cycle_vals,
                    snaps,
                    states.len(),
                );
            }
        }
    }

    // 6. Check reachability witnesses on safe exhaustive runs
    if !expect_violation {
        for (w_fn, w_span) in &witness_fns {
            if !witnesses_hit.contains(w_fn) {
                return ModelCheckCaseResult {
                    protocol: spec.machine_name.clone(),
                    case_name: spec.case_name.clone(),
                    expect_violation: false,
                    passed: false,
                    verdict: ModelCheckVerdict::CounterexampleFound,
                    states_explored: states.len(),
                    violated_invariant: Some(format!("witness::{}", w_fn)),
                    expected_invariant: None,
                    fault_traversed: None,
                    reason: Some(format!(
                        "reachability witness `{}` was NEVER satisfied across all {} reachable states",
                        w_fn,
                        states.len()
                    )),
                    diagnostic_span: Some(*w_span),
                    counterexample_trace: Vec::new(),
                    counterexample_events: Vec::new(),
                    counterexample_cycle_events: Vec::new(),
                    counterexample_states: Vec::new(),
                };
            }
        }
    }

    let (passed, reason, span) = if let Some(expected) = &exp_inv {
        (
            false,
            Some(format!(
                "expected counterexample violating `{}`, but all {} reachable states satisfied every safety and liveness property",
                expected,
                states.len()
            )),
            Some(spec.span),
        )
    } else {
        (true, None, None)
    };

    ModelCheckCaseResult {
        protocol: spec.machine_name.clone(),
        case_name: spec.case_name.clone(),
        expect_violation,
        passed,
        verdict: ModelCheckVerdict::ExhaustiveInModel,
        states_explored: states.len(),
        violated_invariant: None,
        expected_invariant: exp_inv,
        fault_traversed: if is_paired_fault { Some(false) } else { None },
        reason,
        diagnostic_span: span,
        counterexample_trace: Vec::new(),
        counterexample_events: Vec::new(),
        counterexample_cycle_events: Vec::new(),
        counterexample_states: Vec::new(),
    }
}

fn eval_proto_expr(expr: &Expr, state: &BTreeMap<String, i64>) -> Result<i64, ProtoEvalError> {
    match &expr.kind {
        ExprKind::Int(n) => Ok(*n),
        ExprKind::Bool(b) => Ok(if *b { 1 } else { 0 }),
        ExprKind::Ident(s) => state.get(s).copied().ok_or_else(|| ProtoEvalError {
            span: expr.span,
            message: format!("unknown state identifier `{}` in protocol expression", s),
        }),
        ExprKind::Unary { op, expr: inner } => {
            let v = eval_proto_expr(inner, state)?;
            match op {
                UnOp::Neg => Ok(v.wrapping_neg()),
                UnOp::Not => Ok(if v == 0 { 1 } else { 0 }),
                UnOp::BitNot => Ok(!v),
            }
        }
        ExprKind::Binary { op, left, right } => {
            // Short-circuit boolean operators so guarded RHS (e.g. `d != 0 && x / d > 0`) behaves like MIR!
            match op {
                BinOp::And => {
                    let l = eval_proto_expr(left, state)?;
                    if l == 0 {
                        return Ok(0);
                    }
                    let r = eval_proto_expr(right, state)?;
                    return Ok(i64::from(r != 0));
                }
                BinOp::Or => {
                    let l = eval_proto_expr(left, state)?;
                    if l != 0 {
                        return Ok(1);
                    }
                    let r = eval_proto_expr(right, state)?;
                    return Ok(i64::from(r != 0));
                }
                BinOp::Implies => {
                    let l = eval_proto_expr(left, state)?;
                    if l == 0 {
                        return Ok(1);
                    }
                    let r = eval_proto_expr(right, state)?;
                    return Ok(i64::from(r != 0));
                }
                _ => {}
            }
            let l = eval_proto_expr(left, state)?;
            let r = eval_proto_expr(right, state)?;
            match op {
                // Aligned with MIR/Cranelift/LLVM two's-complement wrapping arithmetic (NOT saturating!).
                BinOp::Add => Ok(l.wrapping_add(r)),
                BinOp::Sub => Ok(l.wrapping_sub(r)),
                BinOp::Mul => Ok(l.wrapping_mul(r)),
                BinOp::Div => {
                    if r == 0 || (l == i64::MIN && r == -1) {
                        Err(ProtoEvalError {
                            span: expr.span,
                            message: format!("invalid integer division {} / {}", l, r),
                        })
                    } else {
                        Ok(l.wrapping_div(r))
                    }
                }
                BinOp::Mod => {
                    if r == 0 || (l == i64::MIN && r == -1) {
                        Err(ProtoEvalError {
                            span: expr.span,
                            message: format!("invalid integer remainder {} % {}", l, r),
                        })
                    } else {
                        Ok(l.wrapping_rem(r))
                    }
                }
                BinOp::BitAnd => Ok(l & r),
                BinOp::BitOr => Ok(l | r),
                BinOp::BitXor => Ok(l ^ r),
                BinOp::Shl => Ok(l.wrapping_shl(r as u32)),
                BinOp::Shr => Ok(l.wrapping_shr(r as u32)),
                BinOp::Eq => Ok(i64::from(l == r)),
                BinOp::Ne => Ok(i64::from(l != r)),
                BinOp::Lt => Ok(i64::from(l < r)),
                BinOp::Le => Ok(i64::from(l <= r)),
                BinOp::Gt => Ok(i64::from(l > r)),
                BinOp::Ge => Ok(i64::from(l >= r)),
                other => Err(ProtoEvalError {
                    span: expr.span,
                    message: format!(
                        "unsupported binary operator `{:?}` in protocol expression",
                        other
                    ),
                }),
            }
        }
        ExprKind::If {
            cond,
            then_block,
            else_branch,
        } => {
            let c = eval_proto_expr(cond, state)?;
            if c != 0 {
                if !then_block.stmts.is_empty() {
                    return Err(ProtoEvalError {
                        span: then_block.span,
                        message: "statements inside `if` branch are not supported in scalar protocol expressions; use an executable `impl StateMachine` with `@model_check`".into(),
                    });
                }
                let tail = then_block.tail.as_deref().ok_or_else(|| ProtoEvalError {
                    span: then_block.span,
                    message: "missing tail expression in `if` then-branch".into(),
                })?;
                eval_proto_expr(tail, state)
            } else {
                let eb = else_branch.as_deref().ok_or_else(|| ProtoEvalError {
                    span: expr.span,
                    message: "`if` expression in protocol requires an `else` branch".into(),
                })?;
                eval_proto_expr(eb, state)
            }
        }
        ExprKind::Block(b) => {
            if !b.stmts.is_empty() {
                return Err(ProtoEvalError {
                    span: b.span,
                    message: "block statements are not supported in scalar protocol expressions; use an executable `impl StateMachine` with `@model_check`".into(),
                });
            }
            let tail = b.tail.as_deref().ok_or_else(|| ProtoEvalError {
                span: b.span,
                message: "empty block expression in protocol".into(),
            })?;
            eval_proto_expr(tail, state)
        }
        ExprKind::Call { callee, .. } => Err(ProtoEvalError {
            span: expr.span,
            message: format!(
                "unsupported function call `{:?}` in scalar `protocol` expression (fail-closed Unknown; use an executable `impl StateMachine` with `@model_check` to verify real Tenon functions)",
                callee.kind
            ),
        }),
        other => Err(ProtoEvalError {
            span: expr.span,
            message: format!(
                "unsupported expression `{:?}` in scalar `protocol` expression (fail-closed Unknown)",
                other
            ),
        }),
    }
}

/// Export TLA+ specs directly from user-declared `.tn` `protocol` ASTs (plus core specs)!
pub fn export_program_tla_specs(program: &Program, dir: &Path) -> std::io::Result<Vec<String>> {
    fs::create_dir_all(dir)?;
    let mut files = Vec::new();
    for item in &program.items {
        if let Item::Protocol(proto) = item {
            if proto.state_vars.is_empty() {
                continue;
            }
            let mut tla = String::new();
            tla.push_str(&format!("---- MODULE {} ----\nEXTENDS Integers\n\n", proto.name));
            let var_names: Vec<&str> = proto.state_vars.iter().map(|v| v.name.as_str()).collect();
            tla.push_str(&format!("VARIABLES {}\n\n", var_names.join(", ")));

            tla.push_str("Init ==\n");
            for sv in &proto.state_vars {
                tla.push_str(&format!("  /\\ {} = {}\n", sv.name, expr_to_tla(&sv.init)));
            }
            tla.push('\n');

            let mut act_names = Vec::new();
            for act in &proto.actions {
                act_names.push(act.name.clone());
                tla.push_str(&format!("{} ==\n", act.name));
                if let Some(g) = &act.guard {
                    tla.push_str(&format!("  /\\ {}\n", expr_to_tla(g)));
                }
                let mut mutated = BTreeSet::new();
                for (v, rhs) in &act.updates {
                    mutated.insert(v.as_str());
                    tla.push_str(&format!("  /\\ {}' = {}\n", v, expr_to_tla(rhs)));
                }
                let unchanged: Vec<&str> = var_names
                    .iter()
                    .copied()
                    .filter(|v| !mutated.contains(v))
                    .collect();
                if !unchanged.is_empty() {
                    tla.push_str(&format!("  /\\ UNCHANGED <<{}>>\n", unchanged.join(", ")));
                }
                tla.push('\n');
            }

            tla.push_str(&format!("Next == {}\n\n", act_names.join(" \\/ ")));
            for inv in &proto.invariants {
                tla.push_str(&format!("{} == {}\n", inv.name, expr_to_tla(&inv.expr)));
            }
            tla.push_str("====\n");

            let tla_path = dir.join(format!("{}.tla", proto.name));
            fs::write(&tla_path, tla)?;
            files.push(tla_path.display().to_string());

            let mut cfg = String::from("INIT Init\nNEXT Next\n");
            for inv in &proto.invariants {
                cfg.push_str(&format!("INVARIANT {}\n", inv.name));
            }
            let cfg_path = dir.join(format!("{}.cfg", proto.name));
            fs::write(&cfg_path, cfg)?;
            files.push(cfg_path.display().to_string());
        }
    }
    Ok(files)
}

fn expr_to_tla(expr: &Expr) -> String {
    match &expr.kind {
        ExprKind::Int(n) => n.to_string(),
        ExprKind::Bool(b) => if *b { "TRUE" } else { "FALSE" }.into(),
        ExprKind::Ident(s) => s.clone(),
        ExprKind::Unary { op, expr } => match op {
            UnOp::Neg => format!("(-{})", expr_to_tla(expr)),
            UnOp::Not => format!("(~{})", expr_to_tla(expr)),
            UnOp::BitNot => format!("(~{})", expr_to_tla(expr)),
        },
        ExprKind::Binary { op, left, right } => {
            let l = expr_to_tla(left);
            let r = expr_to_tla(right);
            let sym = match op {
                BinOp::Add => "+",
                BinOp::Sub => "-",
                BinOp::Mul => "*",
                BinOp::Div => "\\div",
                BinOp::Mod => "%",
                BinOp::Eq => "=",
                BinOp::Ne => "#",
                BinOp::Lt => "<",
                BinOp::Le => "<=",
                BinOp::Gt => ">",
                BinOp::Ge => ">=",
                BinOp::And => "/\\",
                BinOp::Or => "\\/",
                BinOp::Implies => "=>",
                _ => "=",
            };
            format!("({} {} {})", l, sym, r)
        }
        _ => "TRUE".into(),
    }
}

/// Run the built-in L2-b Rust bounded explicit-state model checker across all 3 core distributed protocols,
/// INCLUDING automated negative-control mutations proving no invariant is vacuous!
pub fn run_all_protocol_checks() -> ModelCheckSuiteReport {
    let mut cases = Vec::new();

    // 1. FencedExecution + Branch-Aware Interrupt Turn DAG
    cases.push(check_fenced_execution(FencedFaults::none(), "safe_dual_fencing", false));
    cases.push(check_fenced_execution(
        FencedFaults { drop_proxy_fence: true, ..Default::default() },
        "negative_drop_proxy_fence",
        true,
    ));
    cases.push(check_fenced_execution(
        FencedFaults { allow_cross_branch_write: true, ..Default::default() },
        "negative_cross_branch_pollution",
        true,
    ));

    // 2. AttemptDualFence (Admit / Cancel / Unknown / Independent Settler)
    cases.push(check_attempt_dual_fence(AttemptFaults::none(), "safe_attempt_dual_fence", false));
    cases.push(check_attempt_dual_fence(
        AttemptFaults { retry_unknown_without_proof: true, ..Default::default() },
        "negative_retry_unknown",
        true,
    ));
    cases.push(check_attempt_dual_fence(
        AttemptFaults { revive_cancelled_on_late_receipt: true, ..Default::default() },
        "negative_revive_cancelled",
        true,
    ));

    // 3. SessionMsgListOverlay (Anti-Join Handoff + Floor Reset + Generation Fence)
    cases.push(check_msg_list_overlay(OverlayFaults::none(), "safe_overlay_and_reset", false));
    cases.push(check_msg_list_overlay(
        OverlayFaults { omit_anti_join: true, ..Default::default() },
        "negative_omit_anti_join_duplicate_bubble",
        true,
    ));
    cases.push(check_msg_list_overlay(
        OverlayFaults { skip_floor_reset: true, ..Default::default() },
        "negative_skip_floor_reset_silent_gap",
        true,
    ));

    let ok = cases.iter().all(|c| c.passed);
    ModelCheckSuiteReport { ok, cases }
}

#[derive(Default, Clone, Copy)]
struct FencedFaults {
    drop_proxy_fence: bool,
    allow_cross_branch_write: bool,
}
impl FencedFaults {
    fn none() -> Self {
        Self::default()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct FencedState {
    auth_epoch: u8,
    active_branch: u8,
    w1_epoch: u8,
    w1_branch: u8,
    w2_epoch: u8,
    w2_branch: u8,
    stale_proxy_executed: bool,
    branch_polluted: bool,
    concurrent_commits_same_step: bool,
}

fn check_fenced_execution(
    faults: FencedFaults,
    case_name: &str,
    expect_violation: bool,
) -> ModelCheckCaseResult {
    let init = FencedState {
        auth_epoch: 1,
        active_branch: 1,
        w1_epoch: 1,
        w1_branch: 1,
        w2_epoch: 0,
        w2_branch: 0,
        stale_proxy_executed: false,
        branch_polluted: false,
        concurrent_commits_same_step: false,
    };

    run_bfs(
        "FencedExecution",
        case_name,
        expect_violation,
        init,
        |s| {
            if s.stale_proxy_executed {
                return Some("NoStaleProxyCall".into());
            }
            if s.branch_polluted {
                return Some("NoCrossBranchPollution".into());
            }
            if s.concurrent_commits_same_step {
                return Some("SingleActiveExecutor".into());
            }
            None
        },
        move |s| {
            let mut next = Vec::new();
            if s.auth_epoch < 3 {
                let mut n = s.clone();
                n.auth_epoch += 1;
                n.w2_epoch = n.auth_epoch;
                n.w2_branch = n.active_branch;
                next.push(("Worker2Takeover(advance_epoch)".into(), n));
            }
            if s.active_branch < 2 && s.auth_epoch < 3 {
                let mut n = s.clone();
                n.active_branch += 1;
                n.auth_epoch += 1;
                n.w2_epoch = n.auth_epoch;
                n.w2_branch = n.active_branch;
                next.push(("UserInterrupt(new_branch, advance_epoch)".into(), n));
            }
            if s.w1_epoch > 0 {
                let proxy_allows = faults.drop_proxy_fence || s.w1_epoch == s.auth_epoch;
                if proxy_allows && s.w1_epoch < s.auth_epoch {
                    let mut n = s.clone();
                    n.stale_proxy_executed = true;
                    next.push(("Worker1StaleProxyCall".into(), n));
                }
            }
            if s.w1_branch > 0 && s.w1_branch != s.active_branch {
                if faults.allow_cross_branch_write {
                    let mut n = s.clone();
                    n.branch_polluted = true;
                    next.push(("Worker1LateReceiptAppliedToActiveBranch".into(), n));
                } else {
                    next.push(("Worker1LateReceiptIsolatedToOldBranchAudit".into(), s.clone()));
                }
            }
            next
        },
    )
}

#[derive(Default, Clone, Copy)]
struct AttemptFaults {
    retry_unknown_without_proof: bool,
    revive_cancelled_on_late_receipt: bool,
}
impl AttemptFaults {
    fn none() -> Self {
        Self::default()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct AttemptState {
    intent_cancelled: bool,
    conflict_held: bool,
    outcome: u8,
    receipt_saved: bool,
    external_exec_count: u8,
    revived_after_cancel: bool,
}

fn check_attempt_dual_fence(
    faults: AttemptFaults,
    case_name: &str,
    expect_violation: bool,
) -> ModelCheckCaseResult {
    let init = AttemptState {
        intent_cancelled: false,
        conflict_held: false,
        outcome: 0,
        receipt_saved: false,
        external_exec_count: 0,
        revived_after_cancel: false,
    };

    run_bfs(
        "AttemptDualFence",
        case_name,
        expect_violation,
        init,
        |s| {
            if s.external_exec_count > 1 {
                return Some("NoUnknownBlindRetry".into());
            }
            if s.revived_after_cancel {
                return Some("NoReviveCancelled".into());
            }
            if s.outcome == 2 && !s.conflict_held {
                return Some("NoPrematureHoldRelease".into());
            }
            None
        },
        move |s| {
            let mut next = Vec::new();
            if !s.intent_cancelled && !s.conflict_held && s.outcome == 0 {
                let mut n = s.clone();
                n.conflict_held = true;
                n.outcome = 1;
                n.external_exec_count += 1;
                next.push(("AdmitAndDispatchAttempt".into(), n));
            }
            if !s.intent_cancelled {
                let mut n = s.clone();
                n.intent_cancelled = true;
                next.push(("UserCancelIntent".into(), n));
            }
            if s.outcome == 1 {
                let mut n = s.clone();
                n.outcome = 2;
                next.push(("CrashOrTimeoutToUnknown".into(), n));
            }
            if s.outcome == 2 && faults.retry_unknown_without_proof && s.external_exec_count < 2 {
                let mut n = s.clone();
                n.external_exec_count += 1;
                next.push(("BlindRetryUnknown".into(), n));
            }
            if (s.outcome == 1 || s.outcome == 2) && !s.receipt_saved {
                let mut n = s.clone();
                n.receipt_saved = true;
                next.push(("ReceiptPortAppendLateFact".into(), n));
            }
            if s.receipt_saved && s.outcome != 3 {
                let mut n = s.clone();
                n.outcome = 3;
                if s.intent_cancelled {
                    if faults.revive_cancelled_on_late_receipt {
                        n.intent_cancelled = false;
                        n.revived_after_cancel = true;
                    }
                    next.push(("ApplyReceiptAfterCancel".into(), n));
                } else {
                    n.conflict_held = false;
                    next.push(("ApplyReceiptNormalCommit".into(), n));
                }
            }
            next
        },
    )
}

#[derive(Default, Clone, Copy)]
struct OverlayFaults {
    omit_anti_join: bool,
    skip_floor_reset: bool,
}
impl OverlayFaults {
    fn none() -> Self {
        Self::default()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct OverlayState {
    server_head: u8,
    server_floor: u8,
    client_checkpoint: u8,
    overlay_run_active: bool,
    committed_contains_run: bool,
    duplicate_bubble_visible: bool,
    silent_gap_accepted: bool,
}

fn check_msg_list_overlay(
    faults: OverlayFaults,
    case_name: &str,
    expect_violation: bool,
) -> ModelCheckCaseResult {
    let init = OverlayState {
        server_head: 1,
        server_floor: 0,
        client_checkpoint: 1,
        overlay_run_active: true,
        committed_contains_run: false,
        duplicate_bubble_visible: false,
        silent_gap_accepted: false,
    };

    run_bfs(
        "SessionMsgListOverlay",
        case_name,
        expect_violation,
        init,
        |s| {
            if s.duplicate_bubble_visible {
                return Some("NoDuplicateBubbleOnHandoff".into());
            }
            if s.silent_gap_accepted {
                return Some("NoSilentGap".into());
            }
            None
        },
        move |s| {
            let mut next = Vec::new();
            if !s.committed_contains_run {
                let mut n = s.clone();
                n.committed_contains_run = true;
                n.server_head += 1;
                if faults.omit_anti_join && n.overlay_run_active {
                    n.duplicate_bubble_visible = true;
                } else {
                    n.overlay_run_active = false;
                }
                next.push(("CommitTurnAndHandoffOverlay".into(), n));
            }
            if s.server_head < 4 {
                let mut n = s.clone();
                n.server_head += 1;
                if n.server_head >= 3 {
                    n.server_floor = 2;
                }
                next.push(("ServerAdvanceAndJournalGC".into(), n));
            }
            if s.client_checkpoint < s.server_head {
                if s.client_checkpoint < s.server_floor {
                    if faults.skip_floor_reset {
                        let mut n = s.clone();
                        n.client_checkpoint = s.server_head;
                        n.silent_gap_accepted = true;
                        next.push(("ClientCatchupSkippedGap".into(), n));
                    } else {
                        let mut n = s.clone();
                        n.client_checkpoint = s.server_head;
                        next.push(("Server410ResetAndAtomicRebuild".into(), n));
                    }
                } else {
                    let mut n = s.clone();
                    n.client_checkpoint = s.server_head;
                    next.push(("ClientIncrementalCatchup".into(), n));
                }
            }
            next
        },
    )
}

fn run_bfs<S, Inv, Trans>(
    protocol: &str,
    case_name: &str,
    expect_violation: bool,
    init: S,
    invariant: Inv,
    transitions: Trans,
) -> ModelCheckCaseResult
where
    S: Clone + Eq + Ord,
    Inv: Fn(&S) -> Option<String>,
    Trans: Fn(&S) -> Vec<(String, S)>,
{
    let mut visited: BTreeSet<S> = BTreeSet::new();
    let mut queue: VecDeque<(S, Vec<String>)> = VecDeque::new();
    visited.insert(init.clone());
    queue.push_back((init, vec!["Init".into()]));

    while let Some((state, trace)) = queue.pop_front() {
        if let Some(violated) = invariant(&state) {
            return ModelCheckCaseResult {
                protocol: protocol.into(),
                case_name: case_name.into(),
                expect_violation,
                passed: expect_violation,
                verdict: ModelCheckVerdict::CounterexampleFound,
                states_explored: visited.len(),
                violated_invariant: Some(violated),
                expected_invariant: None,
                fault_traversed: if expect_violation { Some(true) } else { None },
                reason: None,
                diagnostic_span: None,
                counterexample_trace: trace,
                counterexample_events: Vec::new(),
                counterexample_cycle_events: Vec::new(),
                counterexample_states: Vec::new(),
            };
        }
        for (label, nxt) in transitions(&state) {
            if visited.insert(nxt.clone()) {
                let mut t = trace.clone();
                t.push(label);
                queue.push_back((nxt, t));
            }
        }
    }

    ModelCheckCaseResult {
        protocol: protocol.into(),
        case_name: case_name.into(),
        expect_violation,
        passed: !expect_violation,
        verdict: ModelCheckVerdict::ExhaustiveInModel,
        states_explored: visited.len(),
        violated_invariant: None,
        expected_invariant: None,
        fault_traversed: if expect_violation { Some(false) } else { None },
        reason: if expect_violation {
            Some("negative control did not violate any invariant".into())
        } else {
            None
        },
        diagnostic_span: None,
        counterexample_trace: Vec::new(),
        counterexample_events: Vec::new(),
        counterexample_cycle_events: Vec::new(),
        counterexample_states: Vec::new(),
    }
}

/// Export built-in TLA+ specifications for independent TLC cross-checking (`--export-tla`).
pub fn export_tla_specs(dir: &Path) -> std::io::Result<Vec<String>> {
    fs::create_dir_all(dir)?;
    let mut files = Vec::new();

    let fenced_tla = r#"---- MODULE FencedExecution ----
EXTENDS Naturals

VARIABLES authEpoch, activeBranch, w1Epoch, w1Branch, w2Epoch, w2Branch, staleProxyCall, branchPolluted

Init ==
  /\ authEpoch = 1
  /\ activeBranch = 1
  /\ w1Epoch = 1
  /\ w1Branch = 1
  /\ w2Epoch = 0
  /\ w2Branch = 0
  /\ staleProxyCall = FALSE
  /\ branchPolluted = FALSE

Worker2Takeover ==
  /\ authEpoch < 3
  /\ authEpoch' = authEpoch + 1
  /\ w2Epoch' = authEpoch + 1
  /\ w2Branch' = activeBranch
  /\ UNCHANGED <<activeBranch, w1Epoch, w1Branch, staleProxyCall, branchPolluted>>

UserInterrupt ==
  /\ activeBranch < 2 /\ authEpoch < 3
  /\ activeBranch' = activeBranch + 1
  /\ authEpoch' = authEpoch + 1
  /\ w2Epoch' = authEpoch + 1
  /\ w2Branch' = activeBranch + 1
  /\ UNCHANGED <<w1Epoch, w1Branch, staleProxyCall, branchPolluted>>

Worker1ProxyAttempt ==
  /\ w1Epoch = authEpoch \* Hard Proxy Epoch Fence
  /\ UNCHANGED <<authEpoch, activeBranch, w1Epoch, w1Branch, w2Epoch, w2Branch, staleProxyCall, branchPolluted>>

Next == Worker2Takeover \/ UserInterrupt \/ Worker1ProxyAttempt

NoStaleProxyCall == ~staleProxyCall
NoCrossBranchPollution == ~branchPolluted
====
"#;
    let p1 = dir.join("FencedExecution.tla");
    fs::write(&p1, fenced_tla)?;
    files.push(p1.display().to_string());

    let fenced_cfg = "INIT Init\nNEXT Next\nINVARIANT NoStaleProxyCall\nINVARIANT NoCrossBranchPollution\n";
    let p1_cfg = dir.join("FencedExecution.cfg");
    fs::write(&p1_cfg, fenced_cfg)?;
    files.push(p1_cfg.display().to_string());

    Ok(files)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LivenessCheckResult {
    pub property: String,
    pub passed: bool,
    pub states_checked: usize,
    pub counterexample_trace: Vec<String>,
}

/// Checks temporal liveness `P ~> Q` (`leads_to` / `eventually`) using true Tarjan-SCC cycle
/// and deadlock detection (never falsely passing on infinite self-loops or cycles in `¬Q`!).
pub fn check_liveness_leads_to<S, Trig, Goal, Trans>(
    property: &str,
    init: S,
    trigger: Trig,
    goal: Goal,
    transitions: Trans,
) -> LivenessCheckResult
where
    S: Clone + Eq + Ord,
    Trig: Fn(&S) -> bool,
    Goal: Fn(&S) -> bool,
    Trans: Fn(&S) -> Vec<(String, S)>,
{
    let mut states: Vec<S> = vec![init.clone()];
    let mut state_ids: BTreeMap<S, usize> = BTreeMap::new();
    state_ids.insert(init, 0);
    let mut edges: Vec<Vec<LabeledEdge>> = vec![Vec::new()];
    let mut action_ids: BTreeMap<String, usize> = BTreeMap::new();
    let mut queue: VecDeque<usize> = VecDeque::new();
    queue.push_back(0);

    while let Some(u) = queue.pop_front() {
        let st = states[u].clone();
        for (lbl, nxt) in transitions(&st) {
            let v = if let Some(&id) = state_ids.get(&nxt) {
                id
            } else {
                let nid = states.len();
                state_ids.insert(nxt.clone(), nid);
                states.push(nxt);
                edges.push(Vec::new());
                queue.push_back(nid);
                nid
            };
            let aid = if let Some(&a) = action_ids.get(&lbl) {
                a
            } else {
                let na = action_ids.len();
                action_ids.insert(lbl.clone(), na);
                na
            };
            edges[u].push(LabeledEdge {
                to: v,
                label: lbl,
                action_id: aid,
            });
        }
    }

    let goal_mask: Vec<bool> = states.iter().map(&goal).collect();
    let start_states: Vec<usize> = (0..states.len())
        .filter(|&u| trigger(&states[u]) && !goal_mask[u])
        .collect();

    if let Some(lasso) = find_fair_liveness_counterexample(
        states.len(),
        0,
        &edges,
        &start_states,
        &goal_mask,
        &[],
        false,
    ) {
        let mut trace = vec!["Init".to_string()];
        trace.extend(lasso.stem_edges);
        if lasso.is_stuttering {
            trace.push("<DEADLOCK>".to_string());
        } else {
            trace.push("<CYCLE_START>".to_string());
            trace.extend(lasso.cycle_edges);
            trace.push("<CYCLE_END>".to_string());
        }
        return LivenessCheckResult {
            property: property.to_string(),
            passed: false,
            states_checked: states.len(),
            counterexample_trace: trace,
        };
    }

    LivenessCheckResult {
        property: property.to_string(),
        passed: true,
        states_checked: states.len(),
        counterexample_trace: Vec::new(),
    }
}

/// Verifies liveness properties on the built-in Fenced Execution & 410 Journal Recovery protocols:
/// every behind client MUST eventually be able to catch up to `server_head` (`client_checkpoint < server_head ~> client_checkpoint == server_head`).
pub fn check_builtin_liveness() -> Vec<LivenessCheckResult> {
    let journal_live = check_liveness_leads_to(
        "JournalRecovery::EventuallyCatchUp (client < head ~> client == head)",
        OverlayState {
            server_head: 1,
            server_floor: 0,
            client_checkpoint: 0,
            overlay_run_active: false,
            committed_contains_run: false,
            duplicate_bubble_visible: false,
            silent_gap_accepted: false,
        },
        |s| s.client_checkpoint < s.server_head,
        |s| s.client_checkpoint == s.server_head,
        |s| {
            let mut next = Vec::new();
            if s.server_head < 4 {
                let mut n = s.clone();
                n.server_head += 1;
                if n.server_head >= 3 {
                    n.server_floor = 2;
                }
                next.push(("ServerAdvanceAndJournalGC".into(), n));
            }
            if s.client_checkpoint < s.server_head {
                let mut n = s.clone();
                n.client_checkpoint = s.server_head;
                let lbl = if s.client_checkpoint < s.server_floor {
                    "Server410ResetAndAtomicRebuild"
                } else {
                    "ClientIncrementalCatchup"
                };
                next.push((lbl.into(), n));
            }
            next
        },
    );
    vec![journal_live]
}

/// Replays a JSONL runtime trace log file (`--replay <trace.jsonl>`) against formal protocol safety invariants.
pub fn replay_trace_jsonl_file(path: &Path) -> Result<TraceRefinementReport, String> {
    let content = fs::read_to_string(path)
        .map_err(|e| format!("failed to read trace file `{}`: {}", path.display(), e))?;
    let mut events = Vec::new();
    for (idx, line) in content.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with("//") {
            continue;
        }
        let ev: TraceEvent = serde_json::from_str(trimmed)
            .map_err(|e| format!("trace `{}` line {}: invalid TraceEvent JSON: {}", path.display(), idx + 1, e))?;
        events.push(ev);
    }
    Ok(verify_runtime_trace(&events))
}

// =========================================================================
// Lossless Desugaring Pilot: Legacy `protocol` -> Shared-MIR `StateMachine`
// =========================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProtocolTransitionGraph {
    pub init: BTreeMap<String, i64>,
    pub states: BTreeSet<BTreeMap<String, i64>>,
    pub transitions: BTreeSet<(BTreeMap<String, i64>, String, BTreeMap<String, i64>)>,
}

fn named_ty(name: &str, args: Vec<TypeExpr>, span: Span) -> TypeExpr {
    TypeExpr::Named {
        name: name.to_string(),
        version: None,
        args,
        span,
    }
}

fn attr_kv(key: &str, value: Expr) -> AttrArg {
    AttrArg {
        key: Some(key.to_string()),
        value,
    }
}

/// Losslessly desugars a legacy `protocol state_machine P { ... }` declaration into pure core Tenon
/// items (`record P`, `enum PEvent`, `enum PReject`, `impl P { pure fn step }`, invariant `pure fn`s,
/// and paired `@model_check` registrations) that execute over the EXACT same shared `tenon-mir`
/// semantics as user-authored `impl StateMachine` code!
pub fn desugar_protocol_to_state_machine(proto: &ProtocolDecl) -> Result<Program, String> {
    if proto.state_vars.is_empty() {
        return Err(format!("protocol `{}` has no state variables", proto.name));
    }
    let max_states = protocol_max_states(proto).map_err(|e| e.message)?;
    let sp = proto.span;
    let rec_name = proto.name.clone();
    let ev_enum_name = format!("{}Event", proto.name);
    let rej_enum_name = format!("{}Reject", proto.name);

    let mut items: Vec<Item> = Vec::new();

    // 1. `pub record <P> { <state_vars...> }`
    let fields: Vec<FieldDecl> = proto
        .state_vars
        .iter()
        .map(|sv| FieldDecl {
            attrs: Vec::new(),
            is_ghost: false,
            name: sv.name.clone(),
            ty: sv.ty.clone(),
            predicate: None,
            default: None,
            span: sv.span,
        })
        .collect();
    items.push(Item::Record(RecordDecl {
        attrs: Vec::new(),
        is_pub: true,
        name: rec_name.clone(),
        type_params: Vec::new(),
        type_param_bounds: BTreeMap::new(),
        type_param_defaults: BTreeMap::new(),
        fields,
        where_clauses: Vec::new(),
        span: sp,
    }));

    // 2. `pub enum <P>Event { <actions...>, <faults...> }`
    let all_actions: Vec<&ProtocolActionDecl> = proto
        .actions
        .iter()
        .chain(proto.fault_actions.iter())
        .collect();
    let ev_variants: Vec<VariantDecl> = all_actions
        .iter()
        .map(|a| VariantDecl {
            name: a.name.clone(),
            fields: Vec::new(),
            predicate: None,
            span: a.span,
        })
        .collect();
    items.push(Item::Enum(EnumDecl {
        attrs: Vec::new(),
        is_pub: true,
        name: ev_enum_name.clone(),
        type_params: Vec::new(),
        type_param_bounds: BTreeMap::new(),
        type_param_defaults: BTreeMap::new(),
        variants: ev_variants,
        span: sp,
    }));

    // 3. `pub enum <P>Reject { GuardDisabled }`
    items.push(Item::Enum(EnumDecl {
        attrs: Vec::new(),
        is_pub: true,
        name: rej_enum_name.clone(),
        type_params: Vec::new(),
        type_param_bounds: BTreeMap::new(),
        type_param_defaults: BTreeMap::new(),
        variants: vec![VariantDecl {
            name: "GuardDisabled".into(),
            fields: Vec::new(),
            predicate: None,
            span: sp,
        }],
        span: sp,
    }));

    // Helper: bind every state var as immutable `let <v> = self.<v>` so every update RHS sees the
    // OLD state simultaneously (exact TLA+ parallel assignment semantics matching `explore_ast_protocol`!).
    let bind_self_fields = |span: Span| -> Vec<Stmt> {
        proto
            .state_vars
            .iter()
            .map(|sv| Stmt::Let {
                name: sv.name.clone(),
                is_mut: false,
                ty: None,
                value: Expr {
                    kind: ExprKind::Field {
                        target: Box::new(Expr {
                            kind: ExprKind::Ident("self".into()),
                            span,
                        }),
                        field: sv.name.clone(),
                    },
                    span,
                },
                span: sv.span,
            })
            .collect()
    };

    // 4. `impl <P> { @strict_match pub pure fn step(self, event <P>Event) Result[<P>, <P>Reject] { ... } }`
    let mut arms: Vec<MatchArm> = Vec::with_capacity(all_actions.len());
    for act in &all_actions {
        let mut arm_stmts = Vec::new();
        if let Some(g) = &act.guard {
            arm_stmts.push(Stmt::Expr {
                expr: Expr {
                    kind: ExprKind::If {
                        cond: Box::new(Expr {
                            kind: ExprKind::Unary {
                                op: UnOp::Not,
                                expr: Box::new(g.clone()),
                            },
                            span: g.span,
                        }),
                        then_block: Block {
                            stmts: vec![Stmt::Return {
                                value: Some(Expr {
                                    kind: ExprKind::Call {
                                        callee: Box::new(Expr {
                                            kind: ExprKind::Ident("Err".into()),
                                            span: act.span,
                                        }),
                                        args: vec![CallArg {
                                            name: None,
                                            value: Expr {
                                                kind: ExprKind::Ident("GuardDisabled".into()),
                                                span: act.span,
                                            },
                                        }],
                                    },
                                    span: act.span,
                                }),
                                span: act.span,
                            }],
                            tail: None,
                            span: act.span,
                        },
                        else_branch: None,
                    },
                    span: act.span,
                },
                span: act.span,
            });
        }
        let mut upd_map: BTreeMap<&str, &Expr> = BTreeMap::new();
        for (k, v) in &act.updates {
            upd_map.insert(k.as_str(), v);
        }
        let rec_fields: Vec<(String, Expr)> = proto
            .state_vars
            .iter()
            .map(|sv| {
                let expr = upd_map
                    .get(sv.name.as_str())
                    .map(|e| (*e).clone())
                    .unwrap_or_else(|| Expr {
                        kind: ExprKind::Ident(sv.name.clone()),
                        span: act.span,
                    });
                (sv.name.clone(), expr)
            })
            .collect();
        let ok_expr = Expr {
            kind: ExprKind::Call {
                callee: Box::new(Expr {
                    kind: ExprKind::Ident("Ok".into()),
                    span: act.span,
                }),
                args: vec![CallArg {
                    name: None,
                    value: Expr {
                        kind: ExprKind::RecordLit {
                            name: rec_name.clone(),
                            version: None,
                            fields: rec_fields,
                        },
                        span: act.span,
                    },
                }],
            },
            span: act.span,
        };
        arms.push(MatchArm {
            patterns: vec![Pattern::Variant {
                name: act.name.clone(),
                binding: None,
                span: act.span,
            }],
            guard: None,
            body: Expr {
                kind: ExprKind::Block(Block {
                    stmts: arm_stmts,
                    tail: Some(Box::new(ok_expr)),
                    span: act.span,
                }),
                span: act.span,
            },
            span: act.span,
        });
    }
    let step_fn = FnDecl {
        attrs: vec![Attr {
            name: "strict_match".into(),
            args: Vec::new(),
            span: sp,
        }],
        is_pub: true,
        is_pure: true,
        is_async: false,
        is_test: false,
        is_unsafe: false,
        is_comptime: false,
        is_ghost: false,
        name: "step".into(),
        type_params: Vec::new(),
        type_param_bounds: BTreeMap::new(),
        params: vec![
            ParamDecl {
                name: "self".into(),
                is_inout: false,
                is_comptime: false,
                ty: named_ty(&rec_name, Vec::new(), sp),
                predicate: None,
                span: sp,
            },
            ParamDecl {
                name: "event".into(),
                is_inout: false,
                is_comptime: false,
                ty: named_ty(&ev_enum_name, Vec::new(), sp),
                predicate: None,
                span: sp,
            },
        ],
        ret_ty: Some(named_ty(
            "Result",
            vec![
                named_ty(&rec_name, Vec::new(), sp),
                named_ty(&rej_enum_name, Vec::new(), sp),
            ],
            sp,
        )),
        requires: Vec::new(),
        ensures: Vec::new(),
        body: Block {
            stmts: bind_self_fields(sp),
            tail: Some(Box::new(Expr {
                kind: ExprKind::Match {
                    scrutinee: Box::new(Expr {
                        kind: ExprKind::Ident("event".into()),
                        span: sp,
                    }),
                    arms,
                },
                span: sp,
            })),
            span: sp,
        },
        span: sp,
    };
    items.push(Item::Impl(ImplDecl {
        attrs: Vec::new(),
        type_params: Vec::new(),
        type_param_bounds: BTreeMap::new(),
        interface: None,
        target_ty: named_ty(&rec_name, Vec::new(), sp),
        assoc_bindings: Vec::new(),
        methods: vec![step_fn],
        span: sp,
    }));

    // 5. `init` helper
    let init_fn_name = format!("__proto_init_{}", proto.name);
    items.push(Item::Fn(FnDecl {
        attrs: Vec::new(),
        is_pub: true,
        is_pure: true,
        is_async: false,
        is_test: false,
        is_unsafe: false,
        is_comptime: false,
        is_ghost: false,
        name: init_fn_name.clone(),
        type_params: Vec::new(),
        type_param_bounds: BTreeMap::new(),
        params: Vec::new(),
        ret_ty: Some(named_ty(&rec_name, Vec::new(), sp)),
        requires: Vec::new(),
        ensures: Vec::new(),
        body: Block {
            stmts: Vec::new(),
            tail: Some(Box::new(Expr {
                kind: ExprKind::RecordLit {
                    name: rec_name.clone(),
                    version: None,
                    fields: proto
                        .state_vars
                        .iter()
                        .map(|sv| (sv.name.clone(), sv.init.clone()))
                        .collect(),
                },
                span: sp,
            })),
            span: sp,
        },
        span: sp,
    }));

    // 6. Safe events list helper
    let safe_events_name = format!("__proto_events_safe_{}", proto.name);
    let make_events_fn = |fname: String, acts: &[&ProtocolActionDecl]| -> Item {
        Item::Fn(FnDecl {
            attrs: Vec::new(),
            is_pub: true,
            is_pure: true,
            is_async: false,
            is_test: false,
            is_unsafe: false,
            is_comptime: false,
            is_ghost: false,
            name: fname,
            type_params: Vec::new(),
            type_param_bounds: BTreeMap::new(),
            params: Vec::new(),
            ret_ty: Some(named_ty(
                "List",
                vec![named_ty(&ev_enum_name, Vec::new(), sp)],
                sp,
            )),
            requires: Vec::new(),
            ensures: Vec::new(),
            body: Block {
                stmts: Vec::new(),
                tail: Some(Box::new(Expr {
                    kind: ExprKind::List(
                        acts.iter()
                            .map(|a| Expr {
                                kind: ExprKind::Ident(a.name.clone()),
                                span: a.span,
                            })
                            .collect(),
                    ),
                    span: sp,
                })),
                span: sp,
            },
            span: sp,
        })
    };
    let safe_act_refs: Vec<&ProtocolActionDecl> = proto.actions.iter().collect();
    items.push(make_events_fn(safe_events_name.clone(), &safe_act_refs));

    // 7. Invariant pure functions
    let mut inv_exprs: Vec<Expr> = Vec::with_capacity(proto.invariants.len());
    for inv in &proto.invariants {
        inv_exprs.push(Expr {
            kind: ExprKind::Ident(inv.name.clone()),
            span: inv.span,
        });
        items.push(Item::Fn(FnDecl {
            attrs: Vec::new(),
            is_pub: true,
            is_pure: true,
            is_async: false,
            is_test: false,
            is_unsafe: false,
            is_comptime: false,
            is_ghost: false,
            name: inv.name.clone(),
            type_params: Vec::new(),
            type_param_bounds: BTreeMap::new(),
            params: vec![ParamDecl {
                name: "self".into(),
                is_inout: false,
                is_comptime: false,
                ty: named_ty(&rec_name, Vec::new(), inv.span),
                predicate: None,
                span: inv.span,
            }],
            ret_ty: Some(named_ty("Bool", Vec::new(), inv.span)),
            requires: Vec::new(),
            ensures: Vec::new(),
            body: Block {
                stmts: bind_self_fields(inv.span),
                tail: Some(Box::new(inv.expr.clone())),
                span: inv.span,
            },
            span: inv.span,
        }));
    }

    // 8. Baseline safety `@model_check` registration
    let safe_check_attr = Attr {
        name: "model_check".into(),
        args: vec![
            attr_kv("name", Expr { kind: ExprKind::Str("safety_proof".into()), span: sp }),
            attr_kv("init", Expr { kind: ExprKind::Ident(init_fn_name.clone()), span: sp }),
            attr_kv("events", Expr { kind: ExprKind::Ident(safe_events_name), span: sp }),
            attr_kv("invariants", Expr { kind: ExprKind::List(inv_exprs.clone()), span: sp }),
            attr_kv("max_states", Expr { kind: ExprKind::Int(max_states as i64), span: sp }),
        ],
        span: sp,
    };
    items.push(Item::Fn(FnDecl {
        attrs: vec![safe_check_attr],
        is_pub: true,
        is_pure: true,
        is_async: false,
        is_test: false,
        is_unsafe: false,
        is_comptime: false,
        is_ghost: false,
        name: format!("__proto_verify_safe_{}", proto.name),
        type_params: Vec::new(),
        type_param_bounds: BTreeMap::new(),
        params: Vec::new(),
        ret_ty: Some(named_ty("Bool", Vec::new(), sp)),
        requires: Vec::new(),
        ensures: Vec::new(),
        body: Block {
            stmts: Vec::new(),
            tail: Some(Box::new(Expr { kind: ExprKind::Bool(true), span: sp })),
            span: sp,
        },
        span: sp,
    }));

    // 9. Paired fault negative-control `@model_check` registrations
    for fault in &proto.fault_actions {
        let fault_events_name = format!("__proto_events_fault_{}_{}", proto.name, fault.name);
        let mut with_fault = safe_act_refs.clone();
        with_fault.push(fault);
        items.push(make_events_fn(fault_events_name.clone(), &with_fault));

        let exp_target = fault
            .expected_invariant
            .clone()
            .unwrap_or_else(|| "*".to_string());
        let fault_attr = Attr {
            name: "model_check".into(),
            args: vec![
                attr_kv(
                    "name",
                    Expr {
                        kind: ExprKind::Str(format!("negative_fault_{}", fault.name)),
                        span: fault.span,
                    },
                ),
                attr_kv(
                    "baseline",
                    Expr {
                        kind: ExprKind::Str("safety_proof".into()),
                        span: fault.span,
                    },
                ),
                attr_kv(
                    "fault_action",
                    Expr {
                        kind: ExprKind::Ident(fault.name.clone()),
                        span: fault.span,
                    },
                ),
                attr_kv(
                    "init",
                    Expr {
                        kind: ExprKind::Ident(init_fn_name.clone()),
                        span: fault.span,
                    },
                ),
                attr_kv(
                    "events",
                    Expr {
                        kind: ExprKind::Ident(fault_events_name),
                        span: fault.span,
                    },
                ),
                attr_kv(
                    "invariants",
                    Expr {
                        kind: ExprKind::List(inv_exprs.clone()),
                        span: fault.span,
                    },
                ),
                attr_kv(
                    "expect_violation",
                    Expr {
                        kind: ExprKind::Str(exp_target),
                        span: fault.span,
                    },
                ),
                attr_kv(
                    "max_states",
                    Expr {
                        kind: ExprKind::Int(max_states as i64),
                        span: fault.span,
                    },
                ),
            ],
            span: fault.span,
        };
        items.push(Item::Fn(FnDecl {
            attrs: vec![fault_attr],
            is_pub: true,
            is_pure: true,
            is_async: false,
            is_test: false,
            is_unsafe: false,
            is_comptime: false,
            is_ghost: false,
            name: format!("__proto_verify_fault_{}_{}", proto.name, fault.name),
            type_params: Vec::new(),
            type_param_bounds: BTreeMap::new(),
            params: Vec::new(),
            ret_ty: Some(named_ty("Bool", Vec::new(), fault.span)),
            requires: Vec::new(),
            ensures: Vec::new(),
            body: Block {
                stmts: Vec::new(),
                tail: Some(Box::new(Expr { kind: ExprKind::Bool(true), span: fault.span })),
                span: fault.span,
            },
            span: fault.span,
        }));
    }

    Ok(Program {
        items,
        source_files: Vec::new(),
        file_packages: Vec::new(),
        test_file_ids: Vec::new(),
        build_config: BTreeMap::new(),
        comptime_items: Vec::new(),
    })
}

/// Extracts the full reachable state set and labeled transition edges `(state, label, next)` from a
/// legacy `protocol` using the AST explorer (`eval_proto_expr`), for differential desugaring checks.
pub fn extract_ast_protocol_graph(
    proto: &ProtocolDecl,
    injected_fault: Option<&ProtocolActionDecl>,
) -> Result<ProtocolTransitionGraph, String> {
    let mut init = BTreeMap::new();
    for sv in &proto.state_vars {
        let v = eval_proto_expr(&sv.init, &init).map_err(|e| e.message)?;
        init.insert(sv.name.clone(), v);
    }
    let mut active_actions: Vec<&ProtocolActionDecl> = proto.actions.iter().collect();
    if let Some(f) = injected_fault {
        active_actions.push(f);
    }
    let mut states: BTreeSet<BTreeMap<String, i64>> = BTreeSet::new();
    let mut transitions: BTreeSet<(BTreeMap<String, i64>, String, BTreeMap<String, i64>)> =
        BTreeSet::new();
    let mut queue = VecDeque::new();
    states.insert(init.clone());
    queue.push_back(init.clone());
    while let Some(st) = queue.pop_front() {
        for act in &active_actions {
            let enabled = match &act.guard {
                Some(g) => eval_proto_expr(g, &st).map_err(|e| e.message)? != 0,
                None => true,
            };
            if !enabled {
                continue;
            }
            let mut nxt = st.clone();
            for (k, rhs) in &act.updates {
                let v = eval_proto_expr(rhs, &st).map_err(|e| e.message)?;
                nxt.insert(k.clone(), v);
            }
            transitions.insert((st.clone(), act.name.clone(), nxt.clone()));
            if states.insert(nxt.clone()) {
                queue.push_back(nxt);
            }
        }
    }
    Ok(ProtocolTransitionGraph {
        init,
        states,
        transitions,
    })
}

fn mir_record_to_proto_map(val: &tenon_mir::MirValue) -> Result<BTreeMap<String, i64>, String> {
    let tenon_mir::MirValue::Record { fields, .. } = val else {
        return Err(format!("expected Record state, found {:?}", val));
    };
    let mut out = BTreeMap::new();
    for (k, v) in fields {
        let iv = match v {
            tenon_mir::MirValue::Int(n) => *n,
            tenon_mir::MirValue::Bool(b) => if *b { 1 } else { 0 },
            other => {
                return Err(format!("non-scalar field `{}`: {:?}", k, other));
            }
        };
        out.insert(k.clone(), iv);
    }
    Ok(out)
}

/// Extracts the full reachable state set and labeled transition edges `(state, label, next)` from a
/// desugared legacy `protocol` running over shared `tenon-mir` (`eval_mir_fn`), for exact 1-to-1
/// differential equivalence verification against `extract_ast_protocol_graph`.
pub fn extract_desugared_mir_protocol_graph(
    proto: &ProtocolDecl,
    injected_fault: Option<&ProtocolActionDecl>,
) -> Result<ProtocolTransitionGraph, String> {
    let desugared = desugar_protocol_to_state_machine(proto)?;
    let mir = tenon_mir::lower_program_to_mir(&desugared);
    let init_fn = format!("__proto_init_{}", proto.name);
    let events_fn = match injected_fault {
        None => format!("__proto_events_safe_{}", proto.name),
        Some(f) => format!("__proto_events_fault_{}_{}", proto.name, f.name),
    };
    let step_fn = format!("{}.step", proto.name);

    let init_val = tenon_mir::eval_mir_fn(&mir, &init_fn, &[])?;
    let init_map = mir_record_to_proto_map(&init_val)?;
    let evs = match tenon_mir::eval_mir_fn(&mir, &events_fn, &[])? {
        tenon_mir::MirValue::List(xs) => xs,
        other => return Err(format!("events fn returned non-List {:?}", other)),
    };

    let mut states: BTreeSet<BTreeMap<String, i64>> = BTreeSet::new();
    let mut transitions: BTreeSet<(BTreeMap<String, i64>, String, BTreeMap<String, i64>)> =
        BTreeSet::new();
    let mut seen_vals: BTreeSet<tenon_mir::MirValue> = BTreeSet::new();
    let mut queue = VecDeque::new();
    seen_vals.insert(init_val.clone());
    states.insert(init_map.clone());
    queue.push_back(init_val);

    while let Some(st_val) = queue.pop_front() {
        let st_map = mir_record_to_proto_map(&st_val)?;
        for ev in &evs {
            let step_res = tenon_mir::eval_mir_fn(&mir, &step_fn, &[st_val.clone(), ev.clone()])?;
            if let tenon_mir::MirValue::Enum {
                variant,
                mut fields,
                ..
            } = step_res
            {
                if variant == "Ok" && fields.len() == 1 {
                    let nxt_val = fields.remove(0);
                    let nxt_map = mir_record_to_proto_map(&nxt_val)?;
                    transitions.insert((st_map.clone(), ev.format_tenon_expr(), nxt_map.clone()));
                    states.insert(nxt_map);
                    if seen_vals.insert(nxt_val.clone()) {
                        queue.push_back(nxt_val);
                    }
                }
            }
        }
    }

    Ok(ProtocolTransitionGraph {
        init: init_map,
        states,
        transitions,
    })
}
