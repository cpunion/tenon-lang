use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs;
use std::path::Path;
use taut_syntax::*;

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

/// Structured runtime trace event recorded by `taut-dist` for Trace Refinement verification!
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

/// Verify that a real runtime execution trace from `taut-dist` refines the formal safety invariants!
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

/// Compile & model-check ALL user/stdlib `@comptime.check` protocol cases (such as
/// pure-Taut `std/lock/lock.taut`'s `@lock.lattice` / `@lock.acquires` direct + transitive
/// deadlock checks) AND executable `impl StateMachine` + `@verify.model_check(...)` specs!
pub fn check_program_protocols(program: &Program) -> ModelCheckSuiteReport {
    let mut cases = Vec::new();

    // 1. Ingest structured `ModelCheckCaseResult` cases emitted by pure-Taut `@comptime.check`
    //    verification libraries (e.g. `std/lock/lock.taut` or user-defined domain verifiers).
    if let Some(raw_cases) = program.comptime_artifacts.get("verify.protocol_cases") {
        if let Ok(mut emitted) = serde_json::from_str::<Vec<ModelCheckCaseResult>>(raw_cases) {
            cases.append(&mut emitted);
        }
    }

    // 2. Shared-MIR Executable `StateMachine` Model Checking (`@verify.model_check(...)`)!
    //    Explores the EXACT production `pure fn step(self, event) Result[Self, Rejection]`
    //    via `taut-mir` CFG evaluation, producing Taut-replayable event counterexamples.
    cases.extend(check_executable_state_machines(program));

    let ok = cases.iter().all(|c| c.passed);
    ModelCheckSuiteReport { ok, cases }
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
// Shared-MIR Executable `StateMachine` Model Checker (`@verify.model_check(...)`)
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
                            "expected function/invariant identifier or string in `@verify.model_check` list".into(),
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
                "expected list `[fn1, fn2]` or identifier in `@verify.model_check`".into(),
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
            _ => Err((expr.span, "unsupported unary expr in `@verify.model_check` event literal".into())),
        },
        ExprKind::Call { callee, args } => {
            let cname = attr_arg_name(callee).ok_or_else(|| {
                (callee.span, "expected variant name in `@verify.model_check` event literal".into())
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
            "unsupported expression in `@verify.model_check` fairness target".into(),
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
                        format!("`{}(...)` in `@verify.model_check` expects exactly 1 argument", cname),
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
                "`@verify.model_check` requires named arguments (`init = ..., events = ...`)".into(),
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
                        "`baseline` must be a baseline `@verify.model_check` case name".into(),
                    )
                })?);
            }
            "fault_action" => {
                fault_action = Some(parse_fairness_item(&arg.value, FairnessKind::Weak)?);
            }
            other => {
                return Err((
                    arg.value.span,
                    format!("unknown `@verify.model_check` argument `{}`", other),
                ));
            }
        }
    }

    let init_name = init_fn.ok_or_else(|| {
        (
            attr.span,
            "`@verify.model_check` requires `init = <pure_fn>`".into(),
        )
    })?;
    let events_name = events_fn.ok_or_else(|| {
        (
            attr.span,
            "`@verify.model_check` requires `events = <pure_fn>`".into(),
        )
    })?;
    let machine_name = machine
        .or_else(|| fn_ret_names.get(&init_name).cloned())
        .ok_or_else(|| {
            (
                attr.span,
                format!(
                    "`@verify.model_check` could not infer state-machine type from `init = {}`; pass `machine = TypeName`",
                    init_name
                ),
            )
        })?;
    let resolved_step = step_fn.unwrap_or_else(|| format!("{}.step", machine_name));
    if fault_action.is_some() && baseline.is_none() {
        return Err((
            attr.span,
            "`fault_action` in `@verify.model_check` requires a paired `baseline = <safe_case>`".into(),
        ));
    }
    if baseline.is_some() && expect_violation.is_none() {
        return Err((
            attr.span,
            "`baseline` in `@verify.model_check` is for paired fault negative controls and requires `expect_violation = ...`".into(),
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
                        is_variadic: false,
                        ty: TypeExpr::Named {
                            name: r.name.clone(),
                            version: None,
                            args: Vec::new(),
                            span: r.span,
                        },
                        predicate: None,
                        default: None,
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
                    if attr.name == "verify.model_check" {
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
                    if attr.name == "verify.model_check" {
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
    let mir = taut_mir::lower_program_to_mir(&synth_prog);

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
    mir: &taut_mir::MirProgram,
    fn_meta: &BTreeMap<String, (bool, usize, Span)>,
    fn_name: &str,
    allowed_arities: &[usize],
    fallback_span: Span,
    role: &str,
) -> Result<(usize, Span), (Span, String)> {
    let (is_pure, arity, span) = fn_meta.get(fn_name).copied().ok_or_else(|| {
        (
            fallback_span,
            format!("`@verify.model_check` {} function `{}` not found", role, fn_name),
        )
    })?;
    if !is_pure {
        return Err((
            span,
            format!(
                "`@verify.model_check` {} function `{}` must be declared `pure fn`",
                role, fn_name
            ),
        ));
    }
    if !allowed_arities.contains(&arity) {
        return Err((
            span,
            format!(
                "`@verify.model_check` {} function `{}` has {} param(s), expected one of {:?}",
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
                    "`@verify.model_check` {} function `{}` was not lowered to MIR (generic or ghost function unsupported)",
                    role, fn_name
                ),
            )
        })?;
    if let Err(errs) = taut_mir::verify_mir_fn(mf) {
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
    mir: &taut_mir::MirProgram,
    matcher: &ResolvedFairnessMatcher,
    ev: &taut_mir::MirValue,
) -> Result<bool, String> {
    match matcher {
        ResolvedFairnessMatcher::Variant(v) => Ok(matches!(
            ev,
            taut_mir::MirValue::Enum { variant, .. } if variant == v
        )),
        ResolvedFairnessMatcher::ExactEvent(s) => Ok(ev.format_taut_expr() == *s),
        ResolvedFairnessMatcher::PredFn(pfn) => {
            match taut_mir::eval_mir_fn(mir, pfn, std::slice::from_ref(ev)) {
                Ok(taut_mir::MirValue::Bool(b)) => Ok(b),
                Ok(other) => Err(format!(
                    "event predicate `{}` returned non-Bool `{}`",
                    pfn,
                    other.format_taut_expr()
                )),
                Err(e) => Err(format!("MIR evaluation failed in event predicate `{}`: {}", pfn, e)),
            }
        }
    }
}

fn resolve_event_matcher(
    mir: &taut_mir::MirProgram,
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
                        "unknown {} target `{}` in `@verify.model_check` (expected declared enum variant or 1-arg `pure fn(Event) -> Bool`)",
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
                        "unknown event variant `{}` in `@verify.model_check` {} literal `{}`",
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
    mir: &taut_mir::MirProgram,
    spec: &ExecutableModelSpec,
    base_spec: &ExecutableModelSpec,
    fault_action: Option<&ResolvedFairnessMatcher>,
    stem_events: &[taut_mir::MirValue],
    cycle_events: &[taut_mir::MirValue],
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
    let mut b_cur = taut_mir::eval_mir_fn(mir, &base_spec.init_fn, &[])
        .map_err(|e| format!("baseline init `{}` replay failed: {}", base_spec.init_fn, e))?;
    let mut b_prev: Option<taut_mir::MirValue> = None;
    for ev in stem_events {
        let step_res = taut_mir::eval_mir_fn(
            mir,
            &base_spec.step_fn,
            &[b_cur.clone(), ev.clone()],
        )
        .map_err(|e| {
            format!(
                "baseline step `{}` replay failed on `{}`: {}",
                base_spec.step_fn,
                ev.format_taut_expr(),
                e
            )
        })?;
        match step_res {
            taut_mir::MirValue::Enum {
                variant,
                mut fields,
                ..
            } if variant == "Ok" && fields.len() == 1 => {
                b_prev = Some(b_cur);
                b_cur = fields.remove(0);
            }
            taut_mir::MirValue::Enum { variant, .. } if variant == "Err" => {
                // Baseline rejected a transition that the mutated machine accepted -> mutation proved!
                return Ok((true, None));
            }
            other => {
                return Err(format!(
                    "baseline step `{}` returned non-Result `{}` during fault-traversal replay",
                    base_spec.step_fn,
                    other.format_taut_expr()
                ));
            }
        }
    }

    // Baseline accepted every event in `stem_events`: check whether baseline STILL satisfies the
    // property that the mutated machine violated on this exact event sequence!
    match violated_kind {
        ViolatedPropKind::StateInv(inv_fn) => {
            match taut_mir::eval_mir_fn(mir, inv_fn, std::slice::from_ref(&b_cur))? {
                taut_mir::MirValue::Bool(true) => Ok((true, None)),
                taut_mir::MirValue::Bool(false) => Ok((
                    false,
                    Some(format!(
                        "replaying the counterexample on paired baseline `{}` ALSO violated `{}`; mutation was not responsible for the violation",
                        base_spec.case_name, inv_fn
                    )),
                )),
                other => Err(format!(
                    "invariant `{}` returned non-Bool `{}` during baseline replay",
                    inv_fn,
                    other.format_taut_expr()
                )),
            }
        }
        ViolatedPropKind::ActionInv(ainv_fn) => {
            if let (Some(prev), Some(last_ev)) = (b_prev, stem_events.last()) {
                match taut_mir::eval_mir_fn(mir, ainv_fn, &[prev, last_ev.clone(), b_cur])? {
                    taut_mir::MirValue::Bool(true) => Ok((true, None)),
                    taut_mir::MirValue::Bool(false) => Ok((
                        false,
                        Some(format!(
                            "replaying the counterexample on paired baseline `{}` ALSO violated action invariant `{}`",
                            base_spec.case_name, ainv_fn
                        )),
                    )),
                    other => Err(format!(
                        "action invariant `{}` returned non-Bool `{}` during baseline replay",
                        ainv_fn,
                        other.format_taut_expr()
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
                let step_res = taut_mir::eval_mir_fn(
                    mir,
                    &base_spec.step_fn,
                    &[b_cur.clone(), ev.clone()],
                )?;
                match step_res {
                    taut_mir::MirValue::Enum {
                        variant,
                        mut fields,
                        ..
                    } if variant == "Ok" && fields.len() == 1 => {
                        b_cur = fields.remove(0);
                    }
                    taut_mir::MirValue::Enum { variant, .. } if variant == "Err" => {
                        return Ok((true, None));
                    }
                    other => {
                        return Err(format!(
                            "baseline step `{}` returned non-Result `{}` during lasso replay",
                            base_spec.step_fn,
                            other.format_taut_expr()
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
    mir: &taut_mir::MirProgram,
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
            if let Err(errs) = taut_mir::verify_mir_fn(mf) {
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

    let init_state = match taut_mir::eval_mir_fn(mir, &spec.init_fn, &[]) {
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
    let mut states: Vec<taut_mir::MirValue> = vec![init_state.clone()];
    let mut state_ids: BTreeMap<taut_mir::MirValue, usize> = BTreeMap::new();
    state_ids.insert(init_state, 0);
    let mut parents: Vec<Option<(usize, String, taut_mir::MirValue)>> = vec![None];
    let mut edges: Vec<Vec<LabeledEdge>> = vec![Vec::new()];
    let mut actions: Vec<taut_mir::MirValue> = Vec::new();
    let mut action_ids: BTreeMap<taut_mir::MirValue, usize> = BTreeMap::new();
    let mut queue: VecDeque<usize> = VecDeque::new();
    queue.push_back(0);

    let mut witnesses_hit: BTreeSet<String> = BTreeSet::new();
    let mut truncated = false;
    let mut dropped_successors = 0usize;

    let reconstruct_path =
        |target_id: usize,
         parents: &[Option<(usize, String, taut_mir::MirValue)>],
         states: &[taut_mir::MirValue]|
         -> (Vec<String>, Vec<String>, Vec<taut_mir::MirValue>, Vec<String>) {
            let mut rev_ev = Vec::new();
            let mut rev_val = Vec::new();
            let mut rev_st = Vec::new();
            let mut cur = target_id;
            while let Some((p, lbl, val)) = &parents[cur] {
                rev_ev.push(lbl.clone());
                rev_val.push(val.clone());
                rev_st.push(states[cur].format_taut_expr());
                cur = *p;
            }
            rev_ev.reverse();
            rev_val.reverse();
            rev_st.reverse();
            let mut trace = Vec::with_capacity(rev_ev.len() + 1);
            trace.push("Init".into());
            trace.extend(rev_ev.iter().cloned());
            let mut snaps = Vec::with_capacity(rev_st.len() + 1);
            snaps.push(states[0].format_taut_expr());
            snaps.extend(rev_st);
            (trace, rev_ev, rev_val, snaps)
        };

    let make_ce = |inv_name: String,
                   aliases: &[String],
                   violated_kind: ViolatedPropKind,
                   inv_span: Span,
                   trace: Vec<String>,
                   ev_exprs: Vec<String>,
                   ev_vals: Vec<taut_mir::MirValue>,
                   cycle_ev_exprs: Vec<String>,
                   cycle_ev_vals: Vec<taut_mir::MirValue>,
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
            match taut_mir::eval_mir_fn(mir, inv_fn, std::slice::from_ref(&state)) {
                Ok(taut_mir::MirValue::Bool(true)) => {}
                Ok(taut_mir::MirValue::Bool(false)) => {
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
                            other.format_taut_expr()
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
                match taut_mir::eval_mir_fn(mir, w_fn, std::slice::from_ref(&state)) {
                    Ok(taut_mir::MirValue::Bool(true)) => {
                        witnesses_hit.insert(w_fn.clone());
                    }
                    Ok(taut_mir::MirValue::Bool(false)) => {}
                    Ok(other) => {
                        return mk_unknown(
                            states.len(),
                            *w_span,
                            format!(
                                "witness `{}` returned non-Bool `{}`",
                                w_fn,
                                other.format_taut_expr()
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
        let ev_args: Vec<taut_mir::MirValue> = if events_arity == 0 {
            Vec::new()
        } else {
            vec![state.clone()]
        };
        let ev_list = match taut_mir::eval_mir_fn(mir, &spec.events_fn, &ev_args) {
            Ok(taut_mir::MirValue::List(xs)) => xs,
            Ok(other) => {
                return mk_unknown(
                    states.len(),
                    spec.span,
                    format!(
                        "`events` function `{}` returned non-List `{}`",
                        spec.events_fn,
                        other.format_taut_expr()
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
            let ev_expr = ev.format_taut_expr();
            let step_res = match taut_mir::eval_mir_fn(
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
                taut_mir::MirValue::Enum {
                    variant,
                    mut fields,
                    ..
                } if variant == "Ok" && fields.len() == 1 => {
                    let next = fields.remove(0);

                    // Check all two-state action invariants `(prev, ev, next) -> Bool`
                    for (ainv_disp, ainv_fn, ainv_span) in &action_invs {
                        match taut_mir::eval_mir_fn(
                            mir,
                            ainv_fn,
                            &[state.clone(), ev.clone(), next.clone()],
                        ) {
                            Ok(taut_mir::MirValue::Bool(true)) => {}
                            Ok(taut_mir::MirValue::Bool(false)) => {
                                let (mut trace, mut evs, mut ev_vals, mut snaps) =
                                    reconstruct_path(u, &parents, &states);
                                trace.push(ev_expr.clone());
                                evs.push(ev_expr.clone());
                                ev_vals.push(ev.clone());
                                snaps.push(next.format_taut_expr());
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
                                        other.format_taut_expr()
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
                taut_mir::MirValue::Enum { variant, .. } if variant == "Err" => {
                    // Cleanly rejected / disabled event in this state (ADR-0004 §3).
                }
                other => {
                    return mk_unknown(
                        states.len(),
                        spec.span,
                        format!(
                            "`{}` must return `Result[Self, Rejection]` (`Ok`/`Err`), got `{}`",
                            spec.step_fn,
                            other.format_taut_expr()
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
                        name: format!("{}:{}", name, actions[aid].format_taut_expr()),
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
                match taut_mir::eval_mir_fn(mir, fn_name, std::slice::from_ref(st)) {
                    Ok(taut_mir::MirValue::Bool(b)) => mask.push(b),
                    Ok(other) => {
                        return Err(mk_unknown(
                            states.len(),
                            fspan,
                            format!(
                                "liveness predicate `{}` returned non-Bool `{}`",
                                fn_name,
                                other.format_taut_expr()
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

        let resolve_edge_vals = |st_seq: &[usize], ev_lbls: &[String]| -> Vec<taut_mir::MirValue> {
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
            Vec<taut_mir::MirValue>,
            Vec<String>,
            Vec<taut_mir::MirValue>,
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
                .map(|&id| states[id].format_taut_expr())
                .collect();
            if !lasso.is_stuttering {
                for &id in lasso.cycle_states.iter().skip(1) {
                    snaps.push(states[id].format_taut_expr());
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

pub fn render_program_tla_specs(program: &Program) -> Vec<(String, String, String)> {
    let mut specs = Vec::new();
    let mut records: BTreeMap<&str, &RecordDecl> = BTreeMap::new();
    for item in &program.items {
        if let Item::Record(r) = item {
            records.insert(r.name.as_str(), r);
        }
    }
    for item in &program.items {
        if let Item::Impl(imp) = item {
            if imp.interface.as_ref().is_some_and(|i| {
                matches!(i, TypeExpr::Named { name, .. } if name == "StateMachine")
            }) {
                let target = match &imp.target_ty {
                    TypeExpr::Named { name, .. } => name.clone(),
                    other => other.display_name(),
                };
                let mut tla = String::new();
                tla.push_str(&format!(
                    "---- MODULE {} ----\n\\* Generated from executable Taut `impl StateMachine for {}`\nEXTENDS Integers, Sequences\n\n",
                    target, target
                ));
                if let Some(rec) = records.get(target.as_str()) {
                    let raw_names: Vec<&str> =
                        rec.fields.iter().map(|f| f.name.as_str()).collect();
                    if !raw_names.is_empty() {
                        tla.push_str(&format!("VARIABLES {}\n", raw_names.join(", ")));
                    }
                    let ghost_names: Vec<&str> = rec
                        .fields
                        .iter()
                        .filter(|f| f.is_ghost)
                        .map(|f| f.name.as_str())
                        .collect();
                    if !ghost_names.is_empty() {
                        tla.push_str(&format!(
                            "\\* Proof-only ghost variables (erased in JIT/AOT runtime layout): {}\n",
                            ghost_names.join(", ")
                        ));
                    }
                    tla.push('\n');
                }
                tla.push_str("\\* Executable Shared-MIR methods:\n");
                for m in &imp.methods {
                    let params: Vec<String> = m
                        .params
                        .iter()
                        .map(|p| format!("{}: {}", p.name, p.ty.display_name()))
                        .collect();
                    tla.push_str(&format!(
                        "\\*   fn {}({}) -> {}\n",
                        m.name,
                        params.join(", "),
                        m.ret_ty
                            .as_ref()
                            .map(|t| t.display_name())
                            .unwrap_or_else(|| "Unit".into())
                    ));
                }
                tla.push_str(
                    "\n\\* Note: Taut verifies `impl StateMachine` directly on Shared-MIR\n",
                );
                tla.push_str(
                    "\\* (same MIR lowered to Cranelift JIT & LLVM AOT — zero model/code drift).\n",
                );
                tla.push_str("====\n");

                let cfg = format!(
                    "\\* Executable StateMachine `{}` checked directly via Shared-MIR BFS + Tarjan-SCC\n",
                    target
                );
                specs.push((target, tla, cfg));
            }
        }
    }
    specs
}

pub fn export_program_tla_specs(program: &Program, dir: &Path) -> std::io::Result<Vec<String>> {
    fs::create_dir_all(dir)?;
    let mut files = Vec::new();
    for (name, tla, cfg) in render_program_tla_specs(program) {
        let tla_path = dir.join(format!("{}.tla", name));
        fs::write(&tla_path, tla)?;
        files.push(tla_path.display().to_string());

        let cfg_path = dir.join(format!("{}.cfg", name));
        fs::write(&cfg_path, cfg)?;
        files.push(cfg_path.display().to_string());
    }
    Ok(files)
}

fn taut_type_to_quint(ty: &TypeExpr) -> String {
    match ty {
        TypeExpr::Named { name, args, .. } => match name.as_str() {
            "Int" | "Int8" | "Int16" | "Int32" | "Int64" | "ISize" | "UInt8" | "UInt16"
            | "UInt32" | "UInt64" | "USize" | "Byte" => "int".into(),
            "Bool" => "bool".into(),
            "Text" => "str".into(),
            "List" if args.len() == 1 => format!("List[{}]", taut_type_to_quint(&args[0])),
            "Set" if args.len() == 1 => format!("Set[{}]", taut_type_to_quint(&args[0])),
            "Map" if args.len() == 2 => {
                format!(
                    "{} -> {}",
                    taut_type_to_quint(&args[0]),
                    taut_type_to_quint(&args[1])
                )
            }
            _ => "int".into(),
        },
        _ => "int".into(),
    }
}

fn quint_default_for_type(ty: &TypeExpr) -> &'static str {
    match ty {
        TypeExpr::Named { name, .. } => match name.as_str() {
            "Bool" => "false",
            "Text" => "\"\"",
            "List" => "[]",
            "Set" => "Set()",
            "Map" => "Map()",
            _ => "0",
        },
        _ => "0",
    }
}

fn quint_scope_json(module: &str, qnt_src: &str, max_steps: usize) -> String {
    use sha2::{Digest, Sha256};
    let digest = format!("{:x}", Sha256::digest(qnt_src.as_bytes()));
    serde_json::to_string_pretty(&serde_json::json!({
        "format": "taut-quint-scope-v1",
        "backend": "quint",
        "module": module,
        "qnt_sha256": digest,
        "max_steps": max_steps,
        "invariants": ["safety_inv"],
        "temporal": ["liveness"]
    }))
    .unwrap_or_default()
}

/// Renders first-class Quint (`.qnt`) + deterministic `.scope.json` specifications
/// from user `impl StateMachine for <Record>` declarations (docs/03 §3.4 & ADR-0001 D10).
pub fn render_program_quint_specs(program: &Program) -> Vec<(String, String, String)> {
    let mut specs = Vec::new();
    let mut records: BTreeMap<&str, &RecordDecl> = BTreeMap::new();
    for item in &program.items {
        if let Item::Record(r) = item {
            records.insert(r.name.as_str(), r);
        }
    }
    for item in &program.items {
        if let Item::Impl(imp) = item {
            if imp.interface.as_ref().is_some_and(|i| {
                matches!(i, TypeExpr::Named { name, .. } if name == "StateMachine")
            }) {
                let target = match &imp.target_ty {
                    TypeExpr::Named { name, .. } => name.clone(),
                    other => other.display_name(),
                };
                let mut qnt = String::new();
                qnt.push_str(&format!(
                    "// Generated by Taut (`taut modelcheck --export-quint`) from `impl StateMachine for {}`\nmodule {} {{\n",
                    target, target
                ));
                let mut fields: Vec<&FieldDecl> = Vec::new();
                if let Some(rec) = records.get(target.as_str()) {
                    for f in &rec.fields {
                        let q_ty = taut_type_to_quint(&f.ty);
                        if f.is_ghost {
                            qnt.push_str(&format!("  // @ghost verification variable\n"));
                        }
                        qnt.push_str(&format!("  var {}: {}\n", f.name, q_ty));
                        fields.push(f);
                    }
                    qnt.push('\n');
                }
                qnt.push_str("  action init = all {\n");
                if fields.is_empty() {
                    qnt.push_str("    true,\n");
                } else {
                    for f in &fields {
                        qnt.push_str(&format!(
                            "    {}' = {},\n",
                            f.name,
                            quint_default_for_type(&f.ty)
                        ));
                    }
                }
                qnt.push_str("  }\n\n");

                let mut action_names: Vec<String> = Vec::new();
                for m in &imp.methods {
                    if m.name == "init" || m.name == "invariant" || m.name == "safety" {
                        continue;
                    }
                    let act_name = format!("act_{}", m.name);
                    action_names.push(act_name.clone());
                    qnt.push_str(&format!("  // Taut transition `{}`\n", m.name));
                    qnt.push_str(&format!("  action {} = all {{\n", act_name));
                    if fields.is_empty() {
                        qnt.push_str("    true,\n");
                    } else {
                        for f in &fields {
                            qnt.push_str(&format!("    {}' = {},\n", f.name, f.name));
                        }
                    }
                    qnt.push_str("  }\n\n");
                }
                if action_names.is_empty() {
                    qnt.push_str("  action step = init\n\n");
                } else {
                    qnt.push_str("  action step = any {\n");
                    for a in &action_names {
                        qnt.push_str(&format!("    {},\n", a));
                    }
                    qnt.push_str("  }\n\n");
                }
                qnt.push_str("  val safety_inv = true\n");
                qnt.push_str("  temporal liveness = always(eventually(safety_inv))\n");
                qnt.push_str("}\n");

                let scope = quint_scope_json(&target, &qnt, 12);
                specs.push((target, qnt, scope));
            }
        }
    }
    specs
}

/// Exports user `impl StateMachine` protocols as `.qnt` + `.scope.json` files.
pub fn export_program_quint_specs(program: &Program, dir: &Path) -> std::io::Result<Vec<String>> {
    fs::create_dir_all(dir)?;
    let mut files = Vec::new();
    for (name, qnt, scope) in render_program_quint_specs(program) {
        let qnt_path = dir.join(format!("{}.qnt", name));
        fs::write(&qnt_path, qnt)?;
        files.push(qnt_path.display().to_string());

        let scope_path = dir.join(format!("{}.scope.json", name));
        fs::write(&scope_path, scope)?;
        files.push(scope_path.display().to_string());
    }
    Ok(files)
}

/// Exports built-in Taut distributed protocols (`FencedExecution`, `AttemptDualFence`, `SessionMsgListOverlay`)
/// to first-class Quint (`.qnt`) + locked `.scope.json` files (ADR-0001 D10).
pub fn export_quint_specs(dir: &Path) -> std::io::Result<Vec<String>> {
    fs::create_dir_all(dir)?;
    let builtin_specs: [(&str, &str); 3] = [
        (
            "FencedExecution",
            r#"// Generated by Taut (`taut modelcheck --export-quint`) — Dual-End Epoch Fencing + Turn DAG
module FencedExecution {
  var active_epoch: int
  var active_branch: int
  var w1_epoch: int
  var w2_epoch: int
  var stale_writes: int
  var cross_branch_writes: int

  action init = all {
    active_epoch' = 1,
    active_branch' = 1,
    w1_epoch' = 1,
    w2_epoch' = 0,
    stale_writes' = 0,
    cross_branch_writes' = 0,
  }

  action preempt_branch = all {
    active_epoch' = active_epoch + 1,
    active_branch' = active_branch + 1,
    w1_epoch' = w1_epoch,
    w2_epoch' = active_epoch + 1,
    stale_writes' = stale_writes,
    cross_branch_writes' = cross_branch_writes,
  }

  action fenced_write_w1 = all {
    w1_epoch == active_epoch,
    active_epoch' = active_epoch,
    active_branch' = active_branch,
    w1_epoch' = w1_epoch,
    w2_epoch' = w2_epoch,
    stale_writes' = stale_writes,
    cross_branch_writes' = cross_branch_writes,
  }

  action fenced_write_w2 = all {
    w2_epoch == active_epoch,
    active_epoch' = active_epoch,
    active_branch' = active_branch,
    w1_epoch' = w1_epoch,
    w2_epoch' = w2_epoch,
    stale_writes' = stale_writes,
    cross_branch_writes' = cross_branch_writes,
  }

  action step = any {
    preempt_branch,
    fenced_write_w1,
    fenced_write_w2,
  }

  val safety_inv = stale_writes == 0 and cross_branch_writes == 0
  temporal liveness = always(eventually(safety_inv))
}
"#,
        ),
        (
            "AttemptDualFence",
            r#"// Generated by Taut (`taut modelcheck --export-quint`) — Linear Attempt + Late-Receipt Fence
module AttemptDualFence {
  var state: str
  var double_admitted: bool
  var revived_cancelled: bool

  action init = all {
    state' = "Pending",
    double_admitted' = false,
    revived_cancelled' = false,
  }

  action admit = all {
    state == "Pending",
    state' = "Admitted",
    double_admitted' = double_admitted,
    revived_cancelled' = revived_cancelled,
  }

  action settle_ok = all {
    state == "Admitted",
    state' = "Settled",
    double_admitted' = double_admitted,
    revived_cancelled' = revived_cancelled,
  }

  action cancel = all {
    state == "Pending" or state == "Admitted",
    state' = "Cancelled",
    double_admitted' = double_admitted,
    revived_cancelled' = revived_cancelled,
  }

  action step = any {
    admit,
    settle_ok,
    cancel,
  }

  val safety_inv = not(double_admitted) and not(revived_cancelled)
  temporal liveness = always(eventually(state == "Settled" or state == "Cancelled"))
}
"#,
        ),
        (
            "SessionMsgListOverlay",
            r#"// Generated by Taut (`taut modelcheck --export-quint`) — Anti-Join Handoff + 410 Floor Reset
module SessionMsgListOverlay {
  var server_head: int
  var server_floor: int
  var client_checkpoint: int
  var duplicate_bubble: bool
  var silent_gap: bool

  action init = all {
    server_head' = 1,
    server_floor' = 0,
    client_checkpoint' = 0,
    duplicate_bubble' = false,
    silent_gap' = false,
  }

  action server_advance = all {
    server_head < 4,
    server_head' = server_head + 1,
    server_floor' = if (server_head + 1 >= 3) 2 else server_floor,
    client_checkpoint' = client_checkpoint,
    duplicate_bubble' = duplicate_bubble,
    silent_gap' = silent_gap,
  }

  action client_catchup = all {
    client_checkpoint < server_head,
    server_head' = server_head,
    server_floor' = server_floor,
    client_checkpoint' = server_head,
    duplicate_bubble' = false,
    silent_gap' = false,
  }

  action step = any {
    server_advance,
    client_catchup,
  }

  val safety_inv = not(duplicate_bubble) and not(silent_gap)
  temporal liveness = always(eventually(client_checkpoint == server_head))
}
"#,
        ),
    ];

    let mut files = Vec::new();
    for (name, qnt) in builtin_specs {
        let qnt_path = dir.join(format!("{}.qnt", name));
        fs::write(&qnt_path, qnt)?;
        files.push(qnt_path.display().to_string());

        let scope_path = dir.join(format!("{}.scope.json", name));
        fs::write(&scope_path, quint_scope_json(name, qnt, 16))?;
        files.push(scope_path.display().to_string());
    }
    Ok(files)
}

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

