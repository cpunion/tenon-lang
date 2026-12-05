    use taut_verify::*;
    use std::collections::BTreeMap;
    use taut_syntax::parse;

    #[test]
    fn proves_odd_plus_odd_and_date_in_l0_without_z3() {
        let src = r#"
pub type Odd  = Int64 where self % 2 != 0
pub type Even = Int64 where self % 2 == 0

pub pure fn add_odds(a Odd, b Odd) Even {
    a + b
}

pub pure fn is_leap_year(y Int) Bool {
    (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0)
}

pub pure fn days_in_month(y Int, m Int where 1 <= self && self <= 12) Int
    ensures 28 <= result && result <= 31
{
    match m {
        2 => if is_leap_year(y) { 29 } else { 28 }
        4 | 6 | 9 | 11 => 30
        _ => 31
    }
}

pub record Date {
    year  Int where 1 <= self && self <= 9999
    month Int where 1 <= self && self <= 12
    day   Int where 1 <= self && self <= days_in_month(year, month)
}

pub fn valid_leap() Date {
    Date { year = 2024, month = 2, day = 29 }
}
"#;
        let prog = parse(src).unwrap();
        let report = check_program(&prog);
        assert!(report.ok, "unexpected diagnostics: {:?}", report.diagnostics);
        assert!(
            report.proofs.iter().any(|p| p.tier == ProofTier::L0Fast && p.obligation.contains("Even")),
            "Odd + Odd -> Even must be proved in L0"
        );
        assert!(
            report.proofs.iter().any(|p| p.tier == ProofTier::L0Fast && p.obligation.contains("Date")),
            "Date 2024-02-29 must be proved in L0"
        );
    }

    #[test]
    fn rejects_invalid_non_leap_feb_29() {
        let src = r#"
pub pure fn is_leap_year(y Int) Bool {
    (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0)
}

pub pure fn days_in_month(y Int, m Int where 1 <= self && self <= 12) Int {
    match m {
        2 => if is_leap_year(y) { 29 } else { 28 }
        4 | 6 | 9 | 11 => 30
        _ => 31
    }
}

pub record Date {
    year  Int where 1 <= self && self <= 9999
    month Int where 1 <= self && self <= 12
    day   Int where 1 <= self && self <= days_in_month(year, month)
}

pub fn bad_date() Date {
    Date { year = 2023, month = 2, day = 29 }
}
"#;
        let prog = parse(src).unwrap();
        let report = check_program(&prog);
        assert!(!report.ok, "2023-02-29 must be rejected");
        assert!(report.diagnostics[0].notes.iter().any(|n| n.contains("29 <= 28")));
    }

    #[test]
    fn protocol_model_checker_passes_all_positive_and_negative_controls() {
        let rep = run_all_protocol_checks();
        assert!(rep.ok, "modelcheck failed: {:?}", rep.cases);
        assert_eq!(rep.cases.len(), 9);
    }

    #[test]
    fn z3_proves_safe_mutate_and_rejects_buggy_mutate() {
        let safe_src = r#"
pub pure fn is_leap_year(y Int) Bool {
    (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0)
}
pub pure fn days_in_month(y Int, m Int where 1 <= self && self <= 12) Int {
    match m {
        2 => if is_leap_year(y) { 29 } else { 28 }
        4 | 6 | 9 | 11 => 30
        _ => 31
    }
}
pub record Date {
    year  Int where 1 <= self && self <= 9999
    month Int where 1 <= self && self <= 12
    day   Int where 1 <= self && self <= days_in_month(year, month)
}
pub fn shift_safe(inout d Date)
    requires d.year > 1
{
    mutate d {
        d.year -= 1
        if d.month == 2 && d.day == 29 && !is_leap_year(d.year) {
            d.day = 28
        }
    }
}
"#;
        let rep = check_program(&parse(safe_src).unwrap());
        assert!(rep.ok, "safe mutate should verify cleanly: {:?}", rep.diagnostics);

        let buggy_src = safe_src.replace(
            "if d.month == 2 && d.day == 29 && !is_leap_year(d.year) {\n            d.day = 28\n        }",
            "",
        );
        let bad_rep = check_program(&parse(&buggy_src).unwrap());
        assert!(!bad_rep.ok, "buggy mutate without Feb-29 clamp MUST be rejected by Z3!");
        assert!(bad_rep.diagnostics.iter().any(|d| d.code == "E0421"));
    }

    #[test]
    fn incremental_db_memoizes_and_invalidates_on_change() {
        let db = IncrementalDb::new();
        let src = "pub type Odd = Int64 where self % 2 != 0\npub pure fn id_odd(x Odd) Odd { x }\n";
        assert!(db.set_file("a.taut", src));
        let r1 = db.check_file("a.taut").unwrap();
        assert!(r1.ok);
        let r2 = db.check_file("a.taut").unwrap();
        assert!(r2.ok);
        let st = db.stats();
        assert_eq!(st.check_misses, 1);
        assert_eq!(st.check_hits, 1);
        assert!(!db.set_file("a.taut", src)); // unchanged -> early cutoff
        assert!(db.set_file("a.taut", "pub type Even = Int64 where self % 2 == 0\n"));
        let _ = db.check_file("a.taut").unwrap();
        assert_eq!(db.stats().check_misses, 2);
    }

    #[test]
    fn custom_tn_protocol_ast_bfs_lock_lattice_and_trace_refinement() {
        let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap();
        let load_inline = |name: &str, src: &str| {
            let fake = repo_root.join(format!("examples/protocols/__{}.taut", name));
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
        let src = r#"
import std.verify
import std.lock

@lock.lattice
pub enum KernelLocks {
    SessionLock
    StorageTxnLock
    ReceiptLock
}

@lock.acquires("SessionLock", "StorageTxnLock")
pub fn ok_locks(x Int) Int { x }

pub enum LeaseEv { Takeover, DropFence }
pub enum LeaseRej { Disabled }

pub record CustomFencedLease {
    auth_epoch   Int
    w1_epoch     Int
    stale_commit Bool
}

pub pure fn init_custom_lease() CustomFencedLease {
    CustomFencedLease { auth_epoch = 1, w1_epoch = 1, stale_commit = false }
}
pub pure fn safe_lease_evs(s CustomFencedLease) List[LeaseEv] { [Takeover] }
pub pure fn fault_lease_evs(s CustomFencedLease) List[LeaseEv] { [Takeover, DropFence] }
pub pure fn no_stale(s CustomFencedLease) Bool { !s.stale_commit }

@verify.model_check(name = "safety_proof", init = init_custom_lease, events = safe_lease_evs, invariants = [no_stale], max_states = 64)
@verify.model_check(name = "negative_fault_DropFence", baseline = safety_proof, fault_action = DropFence, init = init_custom_lease, events = fault_lease_evs, invariants = [no_stale], expect_violation = "no_stale", max_states = 64)
impl StateMachine for CustomFencedLease {
    type Event = LeaseEv
    type Rejection = LeaseRej
    pub pure fn step(self, ev LeaseEv) Result[CustomFencedLease, LeaseRej] {
        match ev {
            Takeover => if self.auth_epoch < 3 {
                Ok(CustomFencedLease { auth_epoch = self.auth_epoch + 1, w1_epoch = self.w1_epoch, stale_commit = self.stale_commit })
            } else { Err(Disabled) }
            DropFence => if self.w1_epoch < self.auth_epoch {
                Ok(CustomFencedLease { auth_epoch = self.auth_epoch, w1_epoch = self.w1_epoch, stale_commit = true })
            } else { Err(Disabled) }
        }
    }
}
"#;
        let prog = load_inline("lock_ok", src);
        let rep = check_program_protocols(&prog);
        assert!(rep.ok, "StateMachine protocol checks failed: {:?}", rep.cases);
        assert!(rep.cases.iter().any(|c| c.protocol == "LockLattice::KernelLocks" && c.passed));
        assert!(rep.cases.iter().any(|c| c.protocol == "CustomFencedLease" && c.case_name == "safety_proof" && c.passed));
        assert!(rep.cases.iter().any(|c| c.protocol == "CustomFencedLease" && c.case_name == "negative_fault_DropFence" && c.passed));

        // Negative control 1: direct bad lock order MUST fail via pure-Taut `std/lock/lock.taut`!
        let bad_lock = load_inline("lock_bad_direct", r#"
import std.lock

@lock.lattice
pub enum KernelLocks {
    SessionLock
    StorageTxnLock
}
@lock.acquires("StorageTxnLock", "SessionLock")
pub fn bad_fn(x Int) Int { x }
"#);
        let bad_rep = check_program_protocols(&bad_lock);
        assert!(!bad_rep.ok, "inverted lock acquisition order must fail");
        let bad_chk = check_program(&bad_lock);
        assert!(!bad_chk.ok && bad_chk.diagnostics.iter().any(|d| d.code == "E0953"));

        // Negative control 2: cross-function transitive deadlock caught via `callees_of(fi)` in `std/lock/lock.taut`!
        let bad_trans = load_inline("lock_bad_transitive", r#"
import std.lock

@lock.lattice
pub enum KernelLocks {
    SessionLock
    StorageTxnLock
}
@lock.acquires(KernelLocks.SessionLock)
pub fn inner_session(x Int) Int { x + 1 }

@lock.acquires(KernelLocks.StorageTxnLock)
pub fn outer_txn(x Int) Int { inner_session(x) }
"#);
        let trans_rep = check_program_protocols(&bad_trans);
        assert!(!trans_rep.ok, "cross-function transitive lock inversion must fail");
        let trans_chk = check_program(&bad_trans);
        assert!(
            !trans_chk.ok && trans_chk.diagnostics.iter().any(|d| d.code == "E0953" && d.message.contains("inner_session")),
            "expected E0953 transitive lock inversion naming inner_session, got {:?}",
            trans_chk.diagnostics
        );

        // Runtime Trace Refinement positive + negative check!
        let good_trace = vec![
            TraceEvent::ClaimSlice { session_id: "s1".into(), worker_id: "w1".into(), branch_id: 1, exec_epoch: 1 },
            TraceEvent::ProxyEmit { session_id: "s1".into(), branch_id: 1, exec_epoch: 1, run_id: "r1".into(), seq: 1 },
            TraceEvent::CommitTurn { session_id: "s1".into(), branch_id: 1, exec_epoch: 1, run_id: "r1".into() },
            TraceEvent::SnapshotBuilt { session_id: "s1".into(), active_branch: 1, live_run_id: None, committed_run_ids: vec!["r1".into()] },
        ];
        assert!(verify_runtime_trace(&good_trace).ok);

        let bad_trace = vec![
            TraceEvent::ClaimSlice { session_id: "s1".into(), worker_id: "w1".into(), branch_id: 1, exec_epoch: 1 },
            TraceEvent::ClaimSlice { session_id: "s1".into(), worker_id: "w2".into(), branch_id: 1, exec_epoch: 2 },
            TraceEvent::ProxyEmit { session_id: "s1".into(), branch_id: 1, exec_epoch: 1, run_id: "r1".into(), seq: 2 },
        ];
        let bad_tr = verify_runtime_trace(&bad_trace);
        assert!(!bad_tr.ok);
        assert!(bad_tr.violations[0].contains("NoStaleProxyCall"));
    }

    #[test]
    fn p0_modelcheck_soundness_state_cap_unsupported_init_and_fault_targeting() {
        // 1. State cap exhaustion MUST return Unknown (NEVER false PASS!), even when violating state is just past the cap.
        let cap_src = r#"
import std.verify
pub enum CapEv { Inc }
pub enum CapRej { Done }
pub record ReachPastCap { x Int }
pub pure fn init_cap() ReachPastCap { ReachPastCap { x = 0 } }
pub pure fn cap_evs(s ReachPastCap) List[CapEv] { [Inc] }
pub pure fn below_cap(s ReachPastCap) Bool { s.x < 50 }
@verify.model_check(name = "cap_check", init = init_cap, events = cap_evs, invariants = [below_cap], max_states = 50)
impl StateMachine for ReachPastCap {
    type Event = CapEv
    type Rejection = CapRej
    pub pure fn step(self, ev CapEv) Result[ReachPastCap, CapRej] {
        match ev { Inc => if self.x < 100 { Ok(ReachPastCap { x = self.x + 1 }) } else { Err(Done) } }
    }
}
"#;
        let cap_prog = parse(cap_src).unwrap();
        let cap_rep = check_program_protocols(&cap_prog);
        assert!(!cap_rep.ok, "state cap exhaustion must fail closed, got: {:?}", cap_rep);
        assert_eq!(cap_rep.cases[0].verdict, ModelCheckVerdict::Unknown);
        assert!(cap_rep.cases[0].diagnostic_span.is_some());
        let cap_check = check_program(&cap_prog);
        assert!(!cap_check.ok, "`taut check` must reject Unknown state-cap protocol");
        assert!(cap_check.diagnostics.iter().any(|d| d.code == "E0951"));

        // 2. Pure helper call `increment(self.x)` executes faithfully on Shared-MIR and catches the real violation!
        let call_src = r#"
import std.verify
pub pure fn increment(v Int) Int { v + 1 }
pub enum CallEv { Step }
pub enum CallRej { Done }
pub record HelperCallProto { x Int }
pub pure fn init_call() HelperCallProto { HelperCallProto { x = 0 } }
pub pure fn call_evs(s HelperCallProto) List[CallEv] { [Step] }
pub pure fn bounded(s HelperCallProto) Bool { s.x < 2 }
@verify.model_check(name = "helper_call", init = init_call, events = call_evs, invariants = [bounded], max_states = 32)
impl StateMachine for HelperCallProto {
    type Event = CallEv
    type Rejection = CallRej
    pub pure fn step(self, ev CallEv) Result[HelperCallProto, CallRej] {
        match ev { Step => if self.x < 5 { Ok(HelperCallProto { x = increment(self.x) }) } else { Err(Done) } }
    }
}
"#;
        let call_prog = parse(call_src).unwrap();
        let call_rep = check_program_protocols(&call_prog);
        assert!(!call_rep.ok, "helper call reaching x=2 must violate bounded: {:?}", call_rep);
        assert_eq!(call_rep.cases[0].verdict, ModelCheckVerdict::CounterexampleFound);
        assert_eq!(call_rep.cases[0].violated_invariant.as_deref(), Some("bounded"));
        let call_check = check_program(&call_prog);
        assert!(!call_check.ok);
        assert!(call_check.diagnostics.iter().any(|d| d.code == "E0950"));

        // 3. Init-state invariant violation MUST fail BOTH `taut modelcheck` AND `taut check`,
        //    and MUST NOT let a paired fault case pass vacuously!
        let init_bad_src = r#"
import std.verify
pub enum InitEv { Reset, Bump }
pub enum InitRej { Done }
pub record BrokenInit { x Int }
pub pure fn init_bad() BrokenInit { BrokenInit { x = 10 } }
pub pure fn safe_init_evs(s BrokenInit) List[InitEv] { [Reset] }
pub pure fn fault_init_evs(s BrokenInit) List[InitEv] { [Reset, Bump] }
pub pure fn small(s BrokenInit) Bool { s.x < 5 }
@verify.model_check(name = "baseline_safe", init = init_bad, events = safe_init_evs, invariants = [small], max_states = 32)
@verify.model_check(name = "negative_fault_Bump", baseline = baseline_safe, fault_action = Bump, init = init_bad, events = fault_init_evs, invariants = [small], expect_violation = "small", max_states = 32)
impl StateMachine for BrokenInit {
    type Event = InitEv
    type Rejection = InitRej
    pub pure fn step(self, ev InitEv) Result[BrokenInit, InitRej] {
        match ev {
            Reset => if self.x > 0 { Ok(BrokenInit { x = 0 }) } else { Err(Done) }
            Bump => if self.x >= 0 { Ok(BrokenInit { x = self.x + 1 }) } else { Err(Done) }
        }
    }
}
"#;
        let init_prog = parse(init_bad_src).unwrap();
        let init_rep = check_program_protocols(&init_prog);
        assert!(!init_rep.ok);
        assert_eq!(init_rep.cases[0].verdict, ModelCheckVerdict::CounterexampleFound);
        assert_eq!(init_rep.cases[0].violated_invariant.as_deref(), Some("small"));
        let fault_case = init_rep.cases.iter().find(|c| c.case_name == "negative_fault_Bump").unwrap();
        assert!(!fault_case.passed, "fault cannot pass on broken baseline: {:?}", fault_case);
        assert_eq!(fault_case.verdict, ModelCheckVerdict::Unknown);
        let init_check = check_program(&init_prog);
        assert!(!init_check.ok, "`taut check` must fail on Init-violating protocol");
        assert!(init_check.diagnostics.iter().any(|d| d.code == "E0950"));

        // 4. Fault targeting via `expect_violation`: wrong invariant fails (`E0952`), exact target passes!
        let wrong_target_src = r#"
import std.verify
pub enum TargEv { Tick, BreakA }
pub enum TargRej { Done }
pub record TargetedFaults { a Int, b Int }
pub pure fn init_t() TargetedFaults { TargetedFaults { a = 0, b = 0 } }
pub pure fn safe_t_evs(s TargetedFaults) List[TargEv] { [Tick] }
pub pure fn fault_t_evs(s TargetedFaults) List[TargEv] { [Tick, BreakA] }
pub pure fn inv_a(s TargetedFaults) Bool { s.a <= 1 }
pub pure fn inv_b(s TargetedFaults) Bool { s.b == 0 }
@verify.model_check(name = "safe_t", init = init_t, events = safe_t_evs, invariants = [inv_a, inv_b], max_states = 32)
@verify.model_check(name = "fault_break_a", baseline = safe_t, fault_action = BreakA, init = init_t, events = fault_t_evs, invariants = [inv_a, inv_b], expect_violation = "inv_b", max_states = 32)
impl StateMachine for TargetedFaults {
    type Event = TargEv
    type Rejection = TargRej
    pub pure fn step(self, ev TargEv) Result[TargetedFaults, TargRej] {
        match ev {
            Tick => if self.a < 1 { Ok(TargetedFaults { a = 1, b = self.b }) } else { Err(Done) }
            BreakA => if self.a == 1 { Ok(TargetedFaults { a = 2, b = self.b }) } else { Err(Done) }
        }
    }
}
"#;
        let wt_prog = parse(wrong_target_src).unwrap();
        let wt_rep = check_program_protocols(&wt_prog);
        assert!(!wt_rep.ok, "fault violating inv_a while expecting inv_b must fail: {:?}", wt_rep);
        let wt_check = check_program(&wt_prog);
        assert!(!wt_check.ok);
        assert!(wt_check.diagnostics.iter().any(|d| d.code == "E0952"));

        let right_target_src = wrong_target_src.replace("expect_violation = \"inv_b\"", "expect_violation = \"inv_a\"");
        let rt_prog = parse(&right_target_src).unwrap();
        let rt_rep = check_program_protocols(&rt_prog);
        assert!(rt_rep.ok, "fault violating expected inv_a must pass: {:?}", rt_rep);
        assert_eq!(rt_rep.cases[0].verdict, ModelCheckVerdict::ExhaustiveInModel);
        assert_eq!(rt_rep.cases[1].verdict, ModelCheckVerdict::CounterexampleFound);
        assert_eq!(rt_rep.cases[1].fault_traversed, Some(true));
        assert!(check_program(&rt_prog).ok);

        // 5. MIR-aligned wrapping integer arithmetic (NOT saturating!): i64::MAX + 1 wraps to negative!
        let wrap_src = r#"
import std.verify
pub enum WrapEv { Wrap }
pub enum WrapRej { Done }
pub record WrappingArith { x Int }
pub pure fn init_wrap() WrappingArith { WrappingArith { x = 9223372036854775807 } }
pub pure fn wrap_evs(s WrappingArith) List[WrapEv] { [Wrap] }
pub pure fn non_neg(s WrappingArith) Bool { s.x >= 0 }
@verify.model_check(name = "wrap_check", init = init_wrap, events = wrap_evs, invariants = [non_neg], max_states = 16)
impl StateMachine for WrappingArith {
    type Event = WrapEv
    type Rejection = WrapRej
    pub pure fn step(self, ev WrapEv) Result[WrappingArith, WrapRej] {
        match ev { Wrap => if self.x > 0 { Ok(WrappingArith { x = self.x + 1 }) } else { Err(Done) } }
    }
}
"#;
        let wrap_prog = parse(wrap_src).unwrap();
        let wrap_rep = check_program_protocols(&wrap_prog);
        assert!(!wrap_rep.ok, "wrapping overflow to i64::MIN must violate NonNeg");
        assert_eq!(wrap_rep.cases[0].verdict, ModelCheckVerdict::CounterexampleFound);
    }

    #[test]
    fn enforces_async_effect_discipline_and_no_heap_alloc_contract() {
        let bad = parse(r#"
import std.mem
pub record Point { x Int, y Int }
pub async fn a(v Int) Int { await yield_val(v) }
pub fn bad_sync(v Int) Int { await a(v) }
@mem.no_heap
pub fn bad_alloc(v Int) Point { Point { x = v, y = v } }
"#).unwrap();
        let rep = check_program(&bad);
        assert!(!rep.ok);
        assert!(rep.diagnostics.iter().any(|d| d.code == "E0601"));
        assert!(rep.diagnostics.iter().any(|d| d.code == "E0701"));
    }

    #[test]
    fn enforces_exhaustiveness_requires_purity_immutability_and_type_checks() {
        // 1. Positive: exhaustive enum/Option/Result match + diverging-if narrowing + call-site requires + pure fn!
        let good = parse(r#"
import std.mem
pub type NonNegative = Int where self >= 0

pub enum JsonVal {
    JNull
    JInt(Int)
    JStr(Text)
}

@mem.no_heap
pub pure fn clamp_non_neg(n Int) NonNegative
    ensures result >= 0
{
    if n < 0 {
        return 0
    }
    n
}

pub pure fn slice_len(start NonNegative, end NonNegative) NonNegative
    requires start <= end
    ensures result >= 0
{
    end - start
}

pub pure fn describe(v JsonVal) Text {
    match v {
        JNull => "null"
        JInt(_) => "int"
        JStr(s) => s
    }
}

pub fn ok_caller(x Int) NonNegative {
    let a = clamp_non_neg(x)
    slice_len(a, a + 5)
}
"#).unwrap();
        let good_rep = check_program(&good);
        assert!(
            good_rep.ok,
            "valid contracts + exhaustive match should pass: {:?}",
            good_rep.diagnostics
        );
        assert!(good_rep.proofs.iter().any(|p| p.obligation.contains("exhaustive match on `JsonVal`")));
        assert!(good_rep.proofs.iter().any(|p| p.obligation.contains("precondition `requires` of `slice_len`")));

        // 2. Negative: missing variant in match (E0301), violated call-site requires (E0440),
        //    impure syscall in pure fn (E0610), immutable assign (E0203), type mismatch (E0205), undefined fn (E0201)!
        let bad = parse(r#"
pub type NonNegative = Int where self >= 0
pub enum JsonVal { JNull, JInt(Int), JStr(Text) }

pub pure fn slice_len(start NonNegative, end NonNegative) NonNegative
    requires start <= end
{
    end - start
}

pub pure fn bad_pure() Text {
    sys_cwd()
}

pub fn bad_checks(v JsonVal) Int {
    let x = 10
    x = 20
    let _ = slice_len(10, 3)
    let _ = unknown_fn(1)
    let _ Int = "not_an_int"
    match v {
        JNull => 0
        JInt(n) => n
    }
}
"#).unwrap();
        let bad_rep = check_program(&bad);
        assert!(!bad_rep.ok);
        let codes: Vec<&str> = bad_rep.diagnostics.iter().map(|d| d.code.as_str()).collect();
        assert!(codes.contains(&"E0610"), "expected E0610 purity error, got {:?}", codes);
        assert!(codes.contains(&"E0203"), "expected E0203 immutability error, got {:?}", codes);
        assert!(codes.contains(&"E0440"), "expected E0440 requires violation, got {:?}", codes);
        assert!(codes.contains(&"E0201"), "expected E0201 undefined fn, got {:?}", codes);
        assert!(codes.contains(&"E0205"), "expected E0205 type mismatch, got {:?}", codes);
        assert!(codes.contains(&"E0301"), "expected E0301 non-exhaustive match, got {:?}", codes);
    }

    #[test]
    fn rejects_stdlib_v2_contract_violations() {
        let bad = parse(r#"
import std.mem
pub type NonNegative = Int where self >= 0
pub type HexNibble   = Int where 0 <= self && self <= 15
pub type MaxBytes    = Int where self >= 64

pub record SliceRange {
    start NonNegative
    end   NonNegative
    where start <= end
}

pub enum JsonValue {
    JNull
    JStr(Text)
}

pub pure fn hex_nibble(n HexNibble) Text {
    byte_to_text(48 + n)
}

pub pure fn truncate_output(s Text, max_bytes MaxBytes) Text {
    str_slice(s, 0, max_bytes)
}

@mem.no_heap
pub pure fn bad_no_heap(a Text, b Text) JsonValue {
    JStr(a ++ b)
}

pub fn bad_uses(opt Option[Int]) Int {
    let _ = SliceRange { start = 8, end = 3 }
    let _ = SliceRange { start = 0 }
    let _ = hex_nibble(20)
    let _ = truncate_output("hello", 10)
    let _ = hex_nibble(1, 2)
    match opt {
        Some(v) => v
    }
}
"#).unwrap();
        let rep = check_program(&bad);
        assert!(!rep.ok);
        let codes: Vec<&str> = rep.diagnostics.iter().map(|d| d.code.as_str()).collect();
        assert!(codes.contains(&"E0701"), "expected E0701 @mem.no_heap violation, got {:?}", codes);
        assert!(codes.contains(&"E0414"), "expected E0414 SliceRange invariant violation, got {:?}", codes);
        assert!(codes.contains(&"E0204"), "expected E0204 missing record field, got {:?}", codes);
        assert!(codes.contains(&"E0410"), "expected E0410 HexNibble/MaxBytes violation, got {:?}", codes);
        assert!(codes.contains(&"E0202"), "expected E0202 arity mismatch, got {:?}", codes);
        assert!(codes.contains(&"E0301"), "expected E0301 non-exhaustive Option match, got {:?}", codes);
    }

    #[test]
    fn verifies_interfaces_impls_liskov_contracts_static_bounds_and_dyn_object_safety() {
        // 1. Positive: interface with `ensures`, `pure`, static `[T Scorer]` AND `dyn Scorer`!
        let good = parse(r#"
pub type NonNegative = Int where self >= 0

pub interface Scorer {
    pure fn score(self, bonus NonNegative) Int
        ensures result >= 0
}

pub record FlatScorer {
    base NonNegative
}

impl Scorer for FlatScorer {
    pure fn score(self, bonus NonNegative) Int {
        self.base + bonus
    }
}

pub pure fn run_static[T Scorer](s T, b NonNegative) Int {
    s.score(b)
}

pub pure fn run_dynamic(s dyn Scorer, b NonNegative) Int {
    s.score(b)
}

pub fn demo() Int {
    let f = FlatScorer { base = 10 }
    let a = run_static(f, 5)
    let d dyn Scorer = f
    let b = run_dynamic(d, 3)
    var list List[dyn Scorer] = []
    list = push(list, f)
    a + b
}
"#).unwrap();
        let good_rep = check_program(&good);
        assert!(
            good_rep.ok,
            "valid interface + static bound + dyn dispatch should pass: {:?}",
            good_rep.diagnostics
        );
        assert!(good_rep
            .proofs
            .iter()
            .any(|p| p.obligation.contains("impl `Scorer` for `FlatScorer`")));

        // 2. Negative controls: missing method (E0501), purity mismatch (E0503),
        //    Liskov ensures violation (V1004), unsatisfied bound / dyn coercion (E0505),
        //    non-object-safe dyn (E0506)!
        let bad = parse(r#"
pub interface Scorer {
    pure fn score(self, x Int) Int
        ensures result >= 0
}

pub interface Factory {
    pure fn make() Self
}

pub record MissingImpl { v Int }
pub record ImpureImpl { v Int }
pub record BadContractImpl { v Int }
pub record NoImpl { v Int }

impl Scorer for MissingImpl {}

impl Scorer for ImpureImpl {
    fn score(self, x Int) Int { 1 }
}

impl Scorer for BadContractImpl {
    pure fn score(self, x Int) Int { -1 }
}

pub fn run_static[T Scorer](s T) Int { s.score(1) }

pub fn bad_uses(f dyn Factory) Int {
    let n = NoImpl { v = 1 }
    let _ = run_static(n)
    let _ dyn Scorer = n
    0
}
"#).unwrap();
        let bad_rep = check_program(&bad);
        assert!(!bad_rep.ok);
        let codes: Vec<&str> = bad_rep.diagnostics.iter().map(|d| d.code.as_str()).collect();
        assert!(codes.contains(&"E0501"), "expected E0501 missing method, got {:?}", codes);
        assert!(codes.contains(&"E0503"), "expected E0503 purity mismatch, got {:?}", codes);
        assert!(codes.contains(&"V1004"), "expected V1004 Liskov ensures violation, got {:?}", codes);
        assert!(codes.contains(&"E0505"), "expected E0505 unsatisfied interface bound/dyn, got {:?}", codes);
        assert!(codes.contains(&"E0506"), "expected E0506 non-object-safe dyn, got {:?}", codes);
    }

    #[test]
    fn enforces_oop_list_push_mutability_and_dyn_element_bounds() {
        let src = r#"
pub interface Tool {
    pure fn name(self) Text
}

pub record GoodTool { id Int }
pub record NotATool { id Int }

impl Tool for GoodTool {
    pure fn name(self) Text { "good" }
}

impl[T] List[T] {
    pub pure fn push(inout self, item T) {
        self = push(self, item)
    }
}

pub record Holder {
    tools List[dyn Tool]
}

impl Holder {
    pub pure fn bad_imm_field(self, t dyn Tool) {
        self.tools.push(t)
    }
}

pub fn bad_uses() Int {
    let frozen List[dyn Tool] = []
    frozen.push(GoodTool { id = 1 })

    var ok List[dyn Tool] = []
    ok.push(NotATool { id = 2 })
    0
}
"#;
        let prog = parse(src).unwrap();
        let rep = check_program(&prog);
        assert!(!rep.ok);
        let codes: Vec<&str> = rep.diagnostics.iter().map(|d| d.code.as_str()).collect();
        let e0203_count = codes.iter().filter(|&&c| c == "E0203").count();
        assert!(
            e0203_count >= 2,
            "expected >=2 E0203 (immutable `let` and immutable `self.tools.push`), got {:?}",
            rep.diagnostics
        );
        assert!(
            codes.contains(&"E0505"),
            "expected E0505 when pushing non-Tool into List[dyn Tool], got {:?}",
            rep.diagnostics
        );
    }

    #[test]
    fn enforces_index_assignment_mutability_and_type_checks() {
        let src = r#"
pub interface Item {
    pure fn id(self) Int
}
pub record GoodItem { v Int }
pub record BadItem  { v Int }

impl Item for GoodItem {
    pure fn id(self) Int { self.v }
}

pub fn bad_index_assign() Int {
    let frozen List[Int] = [1, 2, 3]
    frozen[0] = 99

    var xs List[Int] = [1, 2]
    xs[0] = "wrong_type"

    var dyn_xs List[dyn Item] = []
    dyn_xs[0] = BadItem { v = 7 }
    0
}
"#;
        let prog = parse(src).unwrap();
        let rep = check_program(&prog);
        assert!(!rep.ok);
        let codes: Vec<&str> = rep.diagnostics.iter().map(|d| d.code.as_str()).collect();
        assert!(codes.contains(&"E0203"), "expected E0203 on immutable index assign, got {:?}", codes);
        assert!(codes.contains(&"E0205"), "expected E0205 on mismatched element type, got {:?}", codes);
        assert!(codes.contains(&"E0505"), "expected E0505 on non-Item into List[dyn Item], got {:?}", codes);
    }

    #[test]
    fn benchmarks_taut_compile_and_verify_regression() {
        let ws_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .expect("workspace root");
        let bench_dir = ws_root.join("benchmarks/taut");
        let files = [
            "01_fib.taut",
            "02_compute_loop.taut",
            "03_sieve.taut",
            "04_hashmap.taut",
            "05_json.taut",
            "06_dyn_dispatch.taut",
            "07_simd_dot.taut",
            "08_packet_codec.taut",
            "09_mpmc_threads.taut",
            "http_rps_bench.taut",
        ];
        for f in files {
            let path = bench_dir.join(f);
            let prog = taut_syntax::load_program_with_imports(&path)
                .unwrap_or_else(|e| panic!("failed to load benchmark `{}`: {}", f, e));
            let rep = check_program(&prog);
            assert!(
                rep.ok,
                "benchmark `{}` failed static verification: {:?}",
                f, rep.diagnostics
            );
        }
    }

    #[test]
    fn enforces_generic_record_interface_bounds() {
        let src = r#"
pub interface Eq {
    pure fn eq(self, other Self) Bool
}

pub interface Hash {
    pure fn hash(self) Int
}

pub record GoodKey { id Int }
impl Eq for GoodKey {
    pub pure fn eq(self, other GoodKey) Bool { self.id == other.id }
}
impl Hash for GoodKey {
    pub pure fn hash(self) Int { self.id }
}

pub record BadKey { id Int }

pub record BoxMap[K Hash + Eq, V] {
    ks List[K]
    vs List[V]
}

impl[K Hash + Eq, V] BoxMap[K, V] {
    pub pure fn new() BoxMap[K, V] {
        let ek List[K] = []
        let ev List[V] = []
        BoxMap { ks = ek, vs = ev }
    }
}

pub fn ok_usage() Int {
    let m1 = BoxMap[GoodKey, Int].new()
    let m2 BoxMap[GoodKey, Int] = BoxMap.new()
    m1.ks.len() + m2.vs.len()
}

pub fn bad_usage() Int {
    let bad1 = BoxMap[BadKey, Int].new()
    let bad2 BoxMap[BadKey, Int] = BoxMap.new()
    bad1.ks.len() + bad2.vs.len()
}
"#;
        let prog = parse(src).unwrap();
        let rep = check_program(&prog);
        assert!(!rep.ok, "expected E0505 for BadKey missing Hash + Eq");
        let e0505_count = rep.diagnostics.iter().filter(|d| d.code == "E0505").count();
        assert!(
            e0505_count >= 4,
            "expected E0505 for both Hash and Eq on both bad1 and bad2, got {:?}",
            rep.diagnostics
        );
    }

    #[test]
    fn verifies_p0_expressiveness_positive_and_negative_controls() {
        // 1. Positive suite: Float, closures + untyped param inference, for loops, `?`, tuples,
        //    generic enum + nested exhaustive match, f-strings, compound ops, @derive(Eq, Hash) + `==`
        let good = parse(r#"
pub type NonNegative = Int where self >= 0

pub interface Display {
    pure fn display(self) Text
}
pub interface Eq {
    pure fn eq(self, other Self) Bool
}
pub interface Hash {
    pure fn hash(self) NonNegative
}

impl Display for Int {
    pub pure fn display(self) Text { "int" }
}
impl Display for Text {
    pub pure fn display(self) Text { self }
}
impl Eq for Int {
    pub pure fn eq(self, other Int) Bool { self == other }
}
impl Hash for Int {
    pub pure fn hash(self) NonNegative { self & 9223372036854775807 }
}
impl Eq for Text {
    pub pure fn eq(self, other Text) Bool { self == other }
}
impl Hash for Text {
    pub pure fn hash(self) NonNegative { len(self) }
}

@derive(Eq, Hash)
pub record PairRec {
    id   Int
    name Text
}

pub enum Tree[T] {
    Empty
    Leaf(T)
    Node(Tree[T], T, Tree[T])
}

pub pure fn apply_fn(x Int, f fn(Int) Int) Int {
    f(x)
}

pub pure fn try_res(r Result[Int, Text]) Result[Int, Text] {
    let v = r?
    Ok(v + 1)
}

pub pure fn try_opt(o Option[Int]) Option[Int] {
    let v = o?
    Some(v * 2)
}

pub pure fn ok_all() Int {
    var f = 1.5
    f += 2.5
    f *= 2.0
    f /= 4.0
    let _ = f < 3.0 && -f < 0.0

    let base = 10
    let y = apply_fn(5, |x| x + base)
    let adder fn(Int) Int = |a Int| a + 1
    let z = adder(y)

    var s = 0
    for i in 0..5 {
        s += i
    }
    let xs = [1, 2, 3]
    for x in xs {
        s += x
    }
    s *= 2
    s /= 2
    s |= 1
    s &= 255
    s ^= 0
    s <<= 1
    s >>= 1

    let t = (10, "hi", 2.0)
    let (a, b, _) = t
    let msg = f"{b}:{a}:{t.0}"
    let _ = len(msg)

    let tr Tree[Int] = Node(Leaf(1), 2, Leaf(3))
    let tv = match tr {
        Empty => 0
        Leaf(v) => v
        Node(Leaf(l), v, Leaf(r)) => l + v + r
        Node(_, v, _) => v
    }

    let nested Option[Result[(Int, Text), Text]] = Some(Ok((7, "ok")))
    let nv = match nested {
        Some(Ok((n, txt))) => n + len(txt)
        Some(Err(_)) => 0
        None => 0
    }

    let p1 = PairRec { id = 1, name = "a" }
    let p2 = PairRec { id = 1, name = "a" }
    let eq_ok = p1 == p2 && !(p1 != p2)
    if eq_ok { z + s + tv + nv } else { 0 }
}
"#)
        .unwrap();
        let mut good_exp = good;
        taut_syntax::expand_derives(&mut good_exp);
        let good_rep = check_program(&good_exp);
        assert!(
            good_rep.ok,
            "valid P0 expressiveness suite should verify cleanly, got: {:?}",
            good_rep.diagnostics
        );

        // 2. Negative controls: Float+Int (E0205), `?` return mismatch (E0208),
        //    non-exhaustive nested match (E0301), `==` without Eq (E0505), tuple OOB (E0206)
        let bad = parse(r#"
pub record NoEq { x Int }

pub fn bad_float_mix() Float {
    1.5 + 2
}

pub fn bad_try_in_int(r Result[Int, Text]) Int {
    let v = r?
    v
}

pub fn bad_try_opt_in_res(o Option[Int]) Result[Int, Text] {
    let v = o?
    Ok(v)
}

pub fn bad_nested_match(o Option[Result[Int, Text]]) Int {
    match o {
        Some(Ok(v)) => v
        None => 0
    }
}

pub fn bad_eq_and_tuple() Int {
    let a = NoEq { x = 1 }
    let b = NoEq { x = 2 }
    let _ = a == b
    let t = (1, 2)
    t.2
}
"#)
        .unwrap();
        let bad_rep = check_program(&bad);
        assert!(!bad_rep.ok);
        let codes: Vec<&str> = bad_rep.diagnostics.iter().map(|d| d.code.as_str()).collect();
        assert!(codes.contains(&"E0205"), "expected E0205 on Float+Int, got {:?}", codes);
        assert!(
            codes.iter().filter(|&&c| c == "E0208").count() >= 2,
            "expected >=2 E0208 on invalid `?`, got {:?}",
            bad_rep.diagnostics
        );
        assert!(codes.contains(&"E0301"), "expected E0301 on non-exhaustive nested match, got {:?}", codes);
        assert!(codes.contains(&"E0505"), "expected E0505 on `==` without Eq, got {:?}", codes);
        assert!(codes.contains(&"E0206"), "expected E0206 on tuple index out of bounds, got {:?}", codes);
    }

    #[test]
    fn verifies_systems_suite_positive_and_negative_controls() {
        // 1. Positive control: full S1 + S2 + S3 systems syntax verifies cleanly
        let good = parse(r#"
import std.ffi
pub const MAX_N USize = 4
pub type UnitFloat = Float where 0.0 <= self && self <= 1.0

@ffi.repr(C)
pub record CPoint {
    tag UInt8
    x   Int32
    y   Float32
}

@ffi.packed
pub record PackedHdr {
    ver  UInt8
    port UInt16
    seq  UInt32
}

@bitfield(UInt8)
pub record Flags {
    @bits(1) read UInt8
    @bits(1) write UInt8
    @bits(1) exec UInt8
    @bits(5) pad UInt8
}

pub union FloatBits {
    f Float32
    u UInt32
}

extern "C" {
    fn strlen(s CStr) USize
}

pub fn ok_systems() Int {
    let a UInt8 = 200
    let b UInt8 = 55
    let _w = wrapping_add(a, b)
    let _u UnitFloat = 0.75
    let f1 Float32 = 1.5
    let f2 Float32 = 2.5
    let _f3 Float32 = f1 + f2

    var arr [Int32; 4] = [1; 4]
    arr[3] = 9
    let _e = arr[3]

    let _sz = size_of[CPoint]() + align_of[PackedHdr]() + offset_of(CPoint, "x")
    let fl = Flags { read = 1, write = 1 }
    let _r = fl.read

    let fb = FloatBits { f = 1.5 }
    let _bits = unsafe {
        let p = mut_ptr_of(arr)
        let p1 = ptr_add(p, 1)
        volatile_write(p1, 42 as Int32)
        let _v = volatile_read(p1)
        let _n = strlen(text_cstr_ptr("ok"))
        fb.u
    }
    var acc = 0
    defer { acc += 1 }
    acc
}
"#)
        .unwrap();
        let good_rep = check_program(&good);
        assert!(
            good_rep.ok,
            "valid systems programming suite should verify cleanly, got: {:?}",
            good_rep.diagnostics
        );

        // 2. Negative controls:
        //    - UInt8 overflow (E0410)
        //    - Mixed int widths UInt8 + Int32 (E0205)
        //    - Mixed float widths Float32 + Float64 (E0205)
        //    - Float refinement violation UnitFloat = 1.5 (E0410)
        //    - Bitfield width overflow > 8 bits (E0610)
        //    - Fixed array constant OOB arr[4] on [Int32; 4] (E0410)
        //    - Unsafe operations outside `unsafe`: union read, ptr_read, extern call (E0800)
        //    - Unknown field in `offset_of` (E0206)
        let bad = parse(r#"
import std.ffi
pub type UnitFloat = Float where 0.0 <= self && self <= 1.0

@ffi.repr(C)
pub record CPoint {
    x Int32
}

@bitfield(UInt8)
pub record TooWide {
    @bits(5) lo UInt8
    @bits(4) hi UInt8
}

pub union RawU {
    a Int32
    b UInt32
}

extern "C" {
    fn strlen(s CStr) USize
}

pub fn bad_systems() Int {
    let over UInt8 = 256
    let u8_v UInt8 = 1
    let i32_v Int32 = 2
    let _mix_i = u8_v + i32_v
    let f32_v Float32 = 1.0
    let f64_v Float64 = 2.0
    let _mix_f = f32_v + f64_v
    let _bad_uf UnitFloat = 1.5
    let arr [Int32; 4] = [0; 4]
    let _oob = arr[4]
    let u = RawU { a = 1 }
    let _ur = u.b
    let p = null_ptr[Int32]()
    let _pr = ptr_read(p)
    let _sl = strlen(text_cstr_ptr("hi"))
    let _bad_off = offset_of(CPoint, "missing")
    over as Int
}
"#)
        .unwrap();
        let bad_rep = check_program(&bad);
        assert!(!bad_rep.ok);
        let codes: Vec<&str> = bad_rep.diagnostics.iter().map(|d| d.code.as_str()).collect();
        assert!(
            codes.iter().filter(|&&c| c == "E0410").count() >= 3,
            "expected >=3 E0410 (UInt8 overflow, UnitFloat, fixed array OOB), got {:?}",
            bad_rep.diagnostics
        );
        assert!(
            codes.iter().filter(|&&c| c == "E0205").count() >= 2,
            "expected >=2 E0205 (mixed int widths & mixed float widths), got {:?}",
            bad_rep.diagnostics
        );
        assert!(codes.contains(&"E0610"), "expected E0610 on bitfield overflow, got {:?}", codes);
        assert!(
            codes.iter().filter(|&&c| c == "E0800").count() >= 3,
            "expected >=3 E0800 (union read, ptr_read, extern call outside unsafe), got {:?}",
            bad_rep.diagnostics
        );
        assert!(codes.contains(&"E0206"), "expected E0206 on unknown offset_of field, got {:?}", codes);

        // 3. Cross-module `pub` visibility check (E0105)
        let mut mod_a = parse("fn secret_helper() Int { 7 }\npub fn pub_helper() Int { 1 }").unwrap();
        for it in &mut mod_a.items {
            if let taut_syntax::Item::Fn(f) = it {
                f.span.file_id = 1;
            }
        }
        let mut mod_b = parse("pub fn main() Int { secret_helper() + pub_helper() }").unwrap();
        for it in &mut mod_b.items {
            if let taut_syntax::Item::Fn(f) = it {
                f.span.file_id = 2;
            }
        }
        mod_a.items.extend(mod_b.items);
        let vis_rep = check_program(&mod_a);
        assert!(!vis_rep.ok);
        let vis_codes: Vec<&str> = vis_rep.diagnostics.iter().map(|d| d.code.as_str()).collect();
        assert!(
            vis_codes.contains(&"E0105"),
            "expected E0105 on cross-module private call, got {:?}",
            vis_rep.diagnostics
        );
    }

    #[test]
    fn enforces_package_visibility_test_isolation_and_thread_send() {
        // 1. Two files in the SAME package (file_packages[1] == file_packages[2] == 1):
        //    private helper call is ALLOWED!
        let mut same_pkg = parse("fn pkg_secret() Int { 9 }").unwrap();
        for it in &mut same_pkg.items {
            if let taut_syntax::Item::Fn(f) = it {
                f.span.file_id = 1;
            }
        }
        let mut sibling = parse("pub fn main() Int { pkg_secret() }").unwrap();
        for it in &mut sibling.items {
            if let taut_syntax::Item::Fn(f) = it {
                f.span.file_id = 2;
            }
        }
        same_pkg.items.extend(sibling.items);
        same_pkg.file_packages = vec![0, 1, 1];
        let rep_same = check_program(&same_pkg);
        assert!(
            rep_same.ok,
            "same-package private call must succeed, got {:?}",
            rep_same.diagnostics
        );

        // 2. Production file (file_id 2) calling helper defined in `*_test.taut` (file_id 1):
        //    MUST be rejected with E0107!
        same_pkg.test_file_ids = vec![1];
        let rep_iso = check_program(&same_pkg);
        assert!(!rep_iso.ok);
        assert!(
            rep_iso.diagnostics.iter().any(|d| d.code == "E0107"),
            "expected E0107 for production calling test-only helper, got {:?}",
            rep_iso.diagnostics
        );

        // 3. MVS Send check (E0810): capturing raw `MutPtr` in `thread_spawn` outside `unsafe` MUST fail!
        let bad_send = parse(r#"
pub fn spawn_raw_ptr() Int {
    let p = null_ptr[Int32]()
    let t = thread_spawn(|| {
        if ptr_is_null(p) { 1 } else { 0 }
    })
    thread_join(t)
}
"#)
        .unwrap();
        let rep_send = check_program(&bad_send);
        assert!(!rep_send.ok);
        assert!(
            rep_send.diagnostics.iter().any(|d| d.code == "E0810"),
            "expected E0810 on capturing raw MutPtr across thread_start, got {:?}",
            rep_send.diagnostics
        );
    }

    #[test]
    fn verifies_while_invariants_decreases_and_exit_propagation() {
        // Positive: Base Case + Inductive Step + decreases + exit propagation + list bounds elimination
        let good = parse(r#"
pub fn sum_verified(n Int where self >= 1 && self <= 32) Int {
    var xs List[Int] = list_filled(n, 1)
    var i = 0
    var acc = 0
    while i < n
        invariant 0 <= i && i <= n
        decreases n - i
    {
        xs[i] = i
        acc += xs[i]
        i += 1
    }
    ghost {
        assert i == n
    }
    acc
}
"#)
        .unwrap();
        let rep = check_program(&good);
        assert!(rep.ok, "valid while verification failed: {:?}", rep.diagnostics);
        assert!(
            rep.proved_safe_indices.len() >= 2,
            "expected >= 2 proved safe indices (write + read), got {:?}",
            rep.proved_safe_indices
        );

        // Negative 1: Bad Base Case (`i = -1` violates `0 <= i`) -> E0431
        let bad_base = parse(r#"
pub fn bad_base(n Int where self >= 1) Int {
    var i = -1
    while i < n
        invariant 0 <= i && i <= n
    {
        i += 1
    }
    i
}
"#)
        .unwrap();
        let r_base = check_program(&bad_base);
        assert!(!r_base.ok);
        assert!(
            r_base.diagnostics.iter().any(|d| d.code == "E0431"),
            "expected E0431 for bad while invariant base case, got {:?}",
            r_base.diagnostics
        );

        // Negative 2: Bad Inductive Step (`i += 2` violates `i <= n`) -> E0432
        let bad_step = parse(r#"
pub fn bad_step(n Int where self >= 1) Int {
    var i = 0
    while i < n
        invariant 0 <= i && i <= n
    {
        i += 2
    }
    i
}
"#)
        .unwrap();
        let r_step = check_program(&bad_step);
        assert!(!r_step.ok);
        assert!(
            r_step.diagnostics.iter().any(|d| d.code == "E0432"),
            "expected E0432 for bad while invariant inductive step, got {:?}",
            r_step.diagnostics
        );

        // Negative 3: Non-decreasing `decreases` (`i += 0`) -> E0433
        let bad_dec = parse(r#"
pub fn bad_dec(n Int where self >= 1) Int {
    var i = 0
    while i < n
        invariant 0 <= i && i <= n
        decreases n - i
    {
        i += 0
    }
    i
}
"#)
        .unwrap();
        let r_dec = check_program(&bad_dec);
        assert!(!r_dec.ok);
        assert!(
            r_dec.diagnostics.iter().any(|d| d.code == "E0433"),
            "expected E0433 for non-decreasing while decreases clause, got {:?}",
            r_dec.diagnostics
        );
    }

    #[test]
    fn verifies_inout_old_ghost_lemma_float_real_bitvec_and_recursive_fuel() {
        let ws_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .expect("workspace root");
        let adv_path = ws_root.join("examples/refinements/advanced_verification.taut");
        let prog = taut_syntax::load_program_with_imports(&adv_path).unwrap();
        let db = IncrementalDb::new();
        db.set_file("advanced_verification.taut", std::fs::read_to_string(&adv_path).unwrap());
        let rep = db.check_file("advanced_verification.taut").unwrap();
        assert!(rep.ok, "advanced_verification.taut failed: {:?}", rep.diagnostics);
        assert!(rep.proved_safe_indices.len() >= 2);
        assert!(db.vc_cache_entries() > 0, "expected persistent VC cache entries > 0");
        let _ = prog;

        // Negative controls:
        // 1. Wrong `old(x)` postcondition -> V1004
        // 2. Runtime mutation inside `ghost { ... }` -> E0702
        // 3. Unsound `ghost { assert ... }` -> E0434
        // 4. Symbolic Float refinement violation (`a + b` can be 2.0 > 1.0) -> E0410 with Z3 counterexample
        let bad = parse(r#"
pub type UnitFloat = Float where self >= 0.0 && self <= 1.0

pub fn bad_bump(inout x Int)
    ensures x == old(x) + 2
{
    x += 1
}

pub fn bad_ghost() Int {
    var x = 1
    ghost {
        x += 1
        assert 1 == 2
    }
    x
}

pub pure fn bad_float_sum(a UnitFloat, b UnitFloat) UnitFloat {
    a + b
}
"#)
        .unwrap();
        let r_bad = check_program(&bad);
        assert!(!r_bad.ok);
        let codes: Vec<&str> = r_bad.diagnostics.iter().map(|d| d.code.as_str()).collect();
        assert!(codes.contains(&"V1004"), "expected V1004 for bad old(x) ensures, got {:?}", codes);
        assert!(codes.contains(&"E0702"), "expected E0702 for ghost runtime mutation, got {:?}", codes);
        assert!(codes.contains(&"E0434"), "expected E0434 for unsound ghost assert, got {:?}", codes);
        assert!(codes.contains(&"E0410"), "expected E0410 for UnitFloat sum > 1.0, got {:?}", codes);
    }

    #[test]
    fn verifies_refinement_casts_as_try_cast_refine_cast_and_is_subtype() {
        let good = parse(r#"
pub type Range3to5 = Int where self >= 3 && self <= 5
pub type Range2to6 = Int where self >= 2 && self <= 6
pub type Range2to4 = Int where self >= 2 && self <= 4

pub pure fn ok_casts(x Range3to5) Int {
    let w1 Range2to6 = x as Range2to6
    let w2 = refine_cast[Range2to6](x)
    let _ Range2to6 = w2
    let n1 Result[Range2to4, Text] = refine_cast[Range2to4](x)
    let n2 Result[Range2to4, Text] = x as? Range2to4
    let sub = comptime if is_subtype[Range3to5, Range2to6]() { 1 } else { 0 }
    let v1 = match n1 { Ok(v) => v  Err(_) => 0 }
    let v2 = match n2 { Ok(v) => v  Err(_) => 0 }
    w1 + w2 + v1 + v2 + sub
}
"#)
        .unwrap();
        let rep = check_program(&good);
        assert!(rep.ok, "valid refinement casts failed: {:?}", rep.diagnostics);
        let rc_vals: Vec<&str> = rep.refine_cast_types.values().map(|s| s.as_str()).collect();
        assert!(rc_vals.contains(&"Range2to6"), "expected Range2to6 in refine_cast_types: {:?}", rc_vals);
        assert!(
            rc_vals.contains(&"Result[Range2to4, Text]"),
            "expected Result[Range2to4, Text] in refine_cast_types: {:?}",
            rc_vals
        );

        // Negative controls:
        // 1. Narrowing `Range3to5 as Range2to4` without `as?` or `refine_cast` -> E0410
        // 2. Disjoint `Range3to5 -> Range10to20` rejected with E0416 on `as`, `as?`, and `refine_cast`!
        let bad = parse(r#"
pub type Range3to5   = Int where self >= 3 && self <= 5
pub type Range2to4   = Int where self >= 2 && self <= 4
pub type Range10to20 = Int where self >= 10 && self <= 20

pub pure fn bad_casts(x Range3to5) Int {
    let a Range2to4 = x as Range2to4
    let b Range10to20 = x as Range10to20
    let c = x as? Range10to20
    let d = refine_cast[Range10to20](x)
    let _ = c
    let _ = d
    a + b
}
"#)
        .unwrap();
        let r_bad = check_program(&bad);
        assert!(!r_bad.ok);
        assert!(
            r_bad.diagnostics.iter().any(|d| d.code == "E0410"),
            "expected E0410 for narrowing Range3to5 as Range2to4, got {:?}",
            r_bad.diagnostics
        );
        let e0416_count = r_bad.diagnostics.iter().filter(|d| d.code == "E0416").count();
        assert!(
            e0416_count >= 3,
            "expected >= 3 E0416 diagnostics for disjoint Range3to5 -> Range10to20 casts, got {:?}",
            r_bad.diagnostics
        );
    }

    #[test]
    fn verifies_mir_overflow_proofs_escape_analysis_and_fip_contract() {
        let good = parse(r#"
import std.mem
pub type Small = Int where self >= 0 && self <= 1000
pub record Pair { a Int  b Int }

@mem.fip
pub pure fn swap_pair_in_place(p Pair) Pair {
    Pair { a = p.b, b = p.a }
}

pub pure fn bounded_sum(a Small, b Small) Int {
    let local = Pair { a = a + b, b = a * b }
    local.a + local.b
}
"#)
        .unwrap();
        let rep = check_program(&good);
        assert!(rep.ok, "valid MIR/@mem.fip program failed: {:?}", rep.diagnostics);
        assert!(
            rep.mir.fip_verified_fns.contains("swap_pair_in_place"),
            "expected swap_pair_in_place to be @mem.fip verified"
        );
        assert!(
            rep.mir.proved_no_overflow.len() >= 2,
            "expected bounded `a + b` and `a * b` to be proved overflow-free, got {:?}",
            rep.mir.proved_no_overflow
        );
        assert!(
            rep.mir
                .non_escaping_vars
                .get("bounded_sum")
                .is_some_and(|s| s.contains("local")),
            "expected `local` to be proved non-escaping in bounded_sum, got {:?}",
            rep.mir.non_escaping_vars
        );

        // Negative `@mem.fip` violations -> E0620
        let bad = parse(r#"
import std.mem
pub record Pair { a Int  b Int }

@mem.fip
pub pure fn bad_fip_alloc(x Int) Pair {
    let xs = [x, x]
    let _ = xs
    Pair { a = x, b = x }
}
"#)
        .unwrap();
        let r_bad = check_program(&bad);
        assert!(!r_bad.ok);
        let e0620_count = r_bad.diagnostics.iter().filter(|d| d.code == "E0620").count();
        assert!(
            e0620_count >= 2,
            "expected >= 2 E0620 diagnostics for bad @mem.fip (List + uncredited Record), got {:?}",
            r_bad.diagnostics
        );
    }

    #[test]
    fn verifies_const_param_refinements_quantifiers_arrays_and_higher_order_contracts() {
        // 1. Const-parameterized `Range[LO, HI]` + `refine_cast` + `is_subtype` + Z3 `forall`/`exists` Array invariants + HOF contracts
        let good = parse(r#"
pub type Range[LO Int, HI Int] = Int where self >= LO && self <= HI

pub pure fn widen_range(x Range[3, 5]) Range[2, 6] {
    let w = refine_cast[Range[2, 6]](x)
    let _ Range[2, 6] = w
    w
}

pub pure fn narrow_range(x Range[3, 5]) Result[Range[2, 4], Text] {
    refine_cast[Range[2, 4]](x)
}

pub pure fn neg_range(x Range[-5, -1]) Range[-10, 0] {
    x as Range[-10, 0]
}

pub pure fn comptime_param_sub() Int {
    let a = comptime if is_subtype[Range[3, 5], Range[2, 6]]() { 1 } else { 0 }
    let b = comptime if is_subtype[Range[3, 5], Range[2, 4]]() { 10 } else { 0 }
    a + b
}

pub fn fill_positive(n Int where self >= 1 && self <= 64) Int {
    var xs List[Int] = list_filled(n, 0)
    ghost {
        assert forall k in 0..n: xs[k] == 0
    }
    var i = 0
    while i < n
        invariant 0 <= i && i <= n
        invariant forall k in 0..i: xs[k] >= 1
        decreases n - i
    {
        xs[i] = i + 1
        i += 1
    }
    ghost {
        assert forall k in 0..n: xs[k] >= 1
        assert exists k in 0..n: xs[k] >= 1
    }
    xs[0]
}

pub pure fn apply_refined(x Range[1, 10], f fn(Range[1, 10]) Range[2, 20]) Range[2, 20] {
    f(x)
}

pub pure fn use_hof(x Range[1, 10]) Range[2, 20] {
    apply_refined(x, |v| v + 1)
}
"#)
        .unwrap();
        let rep = check_program(&good);
        assert!(
            rep.ok,
            "const refinements / quantifiers / HOF program failed: {:?}",
            rep.diagnostics
        );
        let rc_vals: Vec<&str> = rep.refine_cast_types.values().map(|s| s.as_str()).collect();
        assert!(rc_vals.contains(&"Range[2, 6]"), "got {:?}", rc_vals);
        assert!(rc_vals.contains(&"Result[Range[2, 4], Text]"), "got {:?}", rc_vals);

        // 2. Negative controls:
        //    - Disjoint `Range[3, 5]` -> `Range[10, 20]` -> E0416
        //    - Bad `forall` inductive invariant -> E0432
        //    - Bad HOF lambda return (`|v| v - 5` violates `Range[2, 20]`) -> E0410
        //    - Bad indirect HOF call (`f(0)` violates `Range[1, 10]`) -> E0410
        let bad = parse(r#"
pub type Range[LO Int, HI Int] = Int where self >= LO && self <= HI

pub pure fn bad_disjoint(x Range[3, 5]) Int {
    let _ = refine_cast[Range[10, 20]](x)
    0
}

pub fn bad_quant_loop(n Int where self >= 1) Int {
    var xs List[Int] = list_filled(n, 0)
    var i = 0
    while i < n
        invariant 0 <= i && i <= n
        invariant forall k in 0..i: xs[k] >= 5
    {
        xs[i] = 1
        i += 1
    }
    0
}

pub pure fn apply_refined(x Range[1, 10], f fn(Range[1, 10]) Range[2, 20]) Range[2, 20] {
    let _ = f(0)
    f(x)
}

pub pure fn bad_hof(x Range[1, 10]) Range[2, 20] {
    apply_refined(x, |v| v - 5)
}
"#)
        .unwrap();
        let r_bad = check_program(&bad);
        assert!(!r_bad.ok);
        let codes: Vec<&str> = r_bad.diagnostics.iter().map(|d| d.code.as_str()).collect();
        assert!(codes.contains(&"E0416"), "expected E0416 for disjoint Range[3,5]->Range[10,20], got {:?}", codes);
        assert!(codes.contains(&"E0432"), "expected E0432 for bad forall loop invariant, got {:?}", codes);
        assert!(
            codes.iter().filter(|c| **c == "E0410").count() >= 2,
            "expected >= 2 E0410 for HOF lambda return and HOF call arg violations, got {:?}",
            r_bad.diagnostics
        );
    }

    #[test]
    fn exports_independent_smtlib2_proof_certificates_verified_offline_by_z3_and_evolve_migration() {
        let ws_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .expect("workspace root");
        let adv_path = ws_root.join("examples/refinements/advanced_verification.taut");
        let prog = taut_syntax::load_program_with_imports(&adv_path).unwrap();

        begin_proof_recording();
        let rep = check_program(&prog);
        let certs = end_proof_recording();
        assert!(rep.ok);
        assert!(
            certs.len() >= 5,
            "expected >= 5 exported L1 SMT-LIB2 proof certificates, got {}",
            certs.len()
        );

        let cert_dir = std::env::temp_dir().join(format!("taut_proof_certs_{}", std::process::id()));
        let count = export_proof_certificates(&cert_dir, &certs).unwrap();
        assert_eq!(count, certs.len());
        assert!(cert_dir.join("proof_manifest.json").is_file());

        // Independently re-verify exported `.smt2` certificates directly with `z3` (TCB minimization)!
        for c in certs.iter().take(4) {
            let f = cert_dir.join(format!("vc_{:04}_{}.smt2", c.index, &c.sha256[..12]));
            let out = std::process::Command::new("z3").arg(&f).output().unwrap();
            let stdout = String::from_utf8_lossy(&out.stdout);
            assert!(
                out.status.success() && stdout.trim() == "unsat",
                "independent Z3 re-check of {} failed: stdout={} stderr={}",
                f.display(),
                stdout,
                String::from_utf8_lossy(&out.stderr)
            );
        }
        let _ = std::fs::remove_dir_all(&cert_dir);
    }

    #[test]
    fn verifies_tier2_stack_promotion_arena_safety_incremental_early_cutoff_and_parallel_smt() {
        let src_ok = r#"
import std.mem
pub record Pair {
    x Int
    y Int
}

@mem.arena
pub fn arena_sum(n Int where self >= 0 && self <= 100) Int {
    var xs = list_filled(n, 3)
    var i = 0
    var acc = 0
    while i < n invariant i >= 0 && i <= n {
        let p = Pair { x = xs[i], y = i }
        acc = acc + p.x + p.y
        i += 1
    }
    acc
}
"#;
        let prog = parse(src_ok).unwrap();
        let rep = check_program(&prog);
        assert!(rep.ok, "unexpected diags: {:?}", rep.diagnostics);
        assert!(rep.mir.arena_verified_fns.contains("arena_sum"));
        assert!(
            rep.mir
                .stack_promotable_vars
                .get("arena_sum")
                .is_some_and(|s| s.contains("p")),
            "expected local immutable scalar record `p` to be stack-promotable, got {:?}",
            rep.mir.stack_promotable_vars
        );

        // Negative test: `@mem.arena` function returning heap type `Pair` must fail with E0621
        let src_bad = r#"
import std.mem
pub record Pair {
    x Int
    y Int
}

@mem.arena
pub fn bad_arena_escape() Pair {
    Pair { x = 1, y = 2 }
}
"#;
        let rep_bad = check_program(&parse(src_bad).unwrap());
        assert!(!rep_bad.ok);
        assert!(
            rep_bad.diagnostics.iter().any(|d| d.code == "E0621"),
            "expected E0621 for @mem.arena returning heap type, got {:?}",
            rep_bad.diagnostics
        );

        // Signature-level Early Cutoff in IncrementalDb: edit function body only, keep signature identical!
        let db = IncrementalDb::new();
        let v1 = "pub pure fn add1(x Int) Int { x + 1 }\npub pure fn add2(x Int) Int { x + 2 }\n";
        let v2 = "pub pure fn add1(x Int) Int { x + 1 }\npub pure fn add2(x Int) Int { x + 1 + 1 }\n";
        db.set_file("inc.taut", v1);
        let r1 = db.check_file("inc.taut").unwrap();
        assert!(r1.ok);
        assert_eq!(program_signature_hash(&parse(v1).unwrap()), program_signature_hash(&parse(v2).unwrap()));
        db.set_file("inc.taut", v2);
        let r2 = db.check_file("inc.taut").unwrap();
        assert!(r2.ok);
        let st = db.stats();
        assert!(
            st.early_cutoffs >= 1 && st.fn_cache_hits >= 1,
            "expected early cutoff and unchanged fn cache hit, got {:?}",
            st
        );

        // Parallel Z3 VC batch solver
        let mut qs = Vec::new();
        for k in 1..=4 {
            let mut q = smt::SmtQuery::new(std::collections::BTreeMap::new());
            q.vars.insert("x".into(), smt::SmtSort::Int);
            q.premises.push(format!("(> x {})", k));
            q.goal = format!("(>= x {})", k + 1);
            qs.push(q);
        }
        let outcomes = solve_batch_parallel(&qs);
        assert_eq!(outcomes.len(), 4);
        assert!(outcomes.iter().all(|o| *o == smt::SmtOutcome::Proved));
    }

    #[test]
    fn verifies_effect_polymorphism_z3_adt_sets_proof_audit_repro_test_and_l2_liveness() {
        // 1. Effect Polymorphism (ADR-0001 D04): `[T, U, effect E] / E` works in both pure & impure callers!
        let eff_ok = r#"
pub fn apply_eff[T, U, effect E](x T, f fn(T) U / E) U / E {
    f(x)
}

pub fn log_val(x Int) Int / io {
    let _ = print(x)
    x
}

pub pure fn pure_caller(v Int) Int {
    apply_eff(v, |n| n + 1)
}

pub fn impure_caller(v Int) Int / io {
    apply_eff(v, |n| log_val(n))
}
"#;
        let rep_eff = check_program(&parse(eff_ok).unwrap());
        assert!(rep_eff.ok, "effect polymorphism failed: {:?}", rep_eff.diagnostics);

        // Negative control: calling `/ io` inside `pure fn` MUST fail with E0610
        let eff_bad = r#"
pub fn log_val(x Int) Int / io {
    let _ = print(x)
    x
}

pub pure fn illegal_pure(v Int) Int {
    log_val(v)
}
"#;
        let rep_bad = check_program(&parse(eff_bad).unwrap());
        assert!(!rep_bad.ok && rep_bad.diagnostics.iter().any(|d| d.code == "E0610"));

        // 2. Z3 Algebraic Datatype (`Option[Int]`) & Set (`(Array Int Bool)`) SMT Theories!
        let mut q_adt = smt::SmtQuery::new(std::collections::BTreeMap::new());
        q_adt.vars.insert("x".into(), smt::SmtSort::Int);
        q_adt.vars.insert("opt".into(), smt::SmtSort::OptionInt);
        q_adt.premises.push("(> x 5)".into());
        q_adt.premises.push("(= opt (TN_Some x))".into());
        q_adt.goal = "(and ((_ is TN_Some) opt) (> (tn_some_val opt) 5))".into();
        assert_eq!(q_adt.solve(), smt::SmtOutcome::Proved);

        let mut q_set = smt::SmtQuery::new(std::collections::BTreeMap::new());
        q_set.vars.insert("k".into(), smt::SmtSort::Int);
        q_set.vars.insert("__set__s".into(), smt::SmtSort::IntSet);
        q_set.vars.insert("__set__s2".into(), smt::SmtSort::IntSet);
        q_set.premises.push("(= __set__s2 (store __set__s k true))".into());
        q_set.goal = "(select __set__s2 k)".into();
        assert_eq!(q_set.solve(), smt::SmtOutcome::Proved);

        // 3. Independent Multi-Solver Proof Certificate Auditor (`verify_proof_certificates_dir`)
        let cert_dir = std::env::temp_dir().join(format!("taut_audit_p2_{}", std::process::id()));
        begin_proof_recording();
        let _ = q_adt.solve();
        let _ = q_set.solve();
        let certs = end_proof_recording();
        assert!(!certs.is_empty());
        let _ = export_proof_certificates(&cert_dir, &certs).unwrap();
        let audit = verify_proof_certificates_dir(&cert_dir, "auto").unwrap();
        let first = &certs[0];
        let path = cert_dir.join(format!("vc_{:04}_{}.smt2", first.index, &first.sha256[..12]));
        std::fs::write(&path, format!("{}\n; replay annotation\n", first.smtlib2)).unwrap();
        let changed = verify_proof_certificates_dir(&cert_dir, "auto").unwrap();
        assert!(!changed.ok && changed.failed.iter().any(|s| s.contains("SHA-256 mismatch")));
        let _ = std::fs::remove_dir_all(&cert_dir);
        assert!(audit.ok && audit.verified == audit.total && audit.total >= 2, "audit failed: {:?}", audit);

        // 4. Counterexample-to-Test synthesis
        let bad_prog = parse("pub pure fn bad_inc(x Int) Int ensures result > 10 { x + 1 }").unwrap();
        let bad_rep = check_program(&bad_prog);
        assert!(!bad_rep.ok);
        let repro_src = emit_repro_test_from_diagnostics("bad.taut", Some(&bad_prog), &bad_rep.diagnostics);
        assert!(
            repro_src.contains("@test fn repro_bad_inc_1()")
                && repro_src.contains("bad_inc(ce_x)")
                && !repro_src.contains("TODO"),
            "expected concrete runnable repro test without TODO, got:\n{}",
            repro_src
        );

        // 5. L2 Temporal Liveness (`eventually` / `leads_to`) & JSONL Trace Replay
        let live_results = check_builtin_liveness();
        assert!(!live_results.is_empty() && live_results.iter().all(|r| r.passed));
        let trace_path = std::env::temp_dir().join(format!("taut_trace_p2_{}.jsonl", std::process::id()));
        let trace_lines = [
            serde_json::to_string(&TraceEvent::ClaimSlice {
                session_id: "s1".into(),
                worker_id: "w1".into(),
                branch_id: 1,
                exec_epoch: 1,
            }).unwrap(),
            serde_json::to_string(&TraceEvent::ProxyEmit {
                session_id: "s1".into(),
                branch_id: 1,
                exec_epoch: 1,
                run_id: "r1".into(),
                seq: 1,
            }).unwrap(),
        ];
        std::fs::write(&trace_path, trace_lines.join("\n")).unwrap();
        let tr = replay_trace_jsonl_file(&trace_path).unwrap();
        let _ = std::fs::remove_file(&trace_path);
        assert!(tr.ok && tr.events_checked == 2);
    }

    #[test]
    fn verifies_r2_checkfree_linear_tokens_exclusivity_no_await_in_locks_and_repro() {
        // 1. `@verify.checkfree` positive control: all indices proved safe & all ops proved overflow-free + nonzero div
        let cf_ok = parse(
            r#"
import std.verify
@verify.checkfree
pub pure fn safe_kernel(a Int where 0 <= self && self <= 100, b Int where 1 <= self && self <= 100) Int {
    let xs = list_filled(4, 1)
    var s = a + b
    var i = 0
    while i < 4 invariant 0 <= i && i <= 4 && 0 <= s && s <= 200 + 10 * i {
        let v = xs[i]
        if 0 <= v && v <= 10 {
            s = s + v
        }
        i = i + 1
    }
    s / b
}
"#,
        )
        .unwrap();
        let cf_ok_rep = check_program(&cf_ok);
        assert!(cf_ok_rep.ok, "@verify.checkfree positive failed: {:?}", cf_ok_rep.diagnostics);
        assert!(cf_ok_rep.mir.checkfree_verified_fns.contains("safe_kernel"));

        // 2. `@verify.checkfree` negative control: unproved bounds & unproved overflow -> E0622
        let cf_bad = parse(
            r#"
import std.verify
@verify.checkfree
pub pure fn unsafe_kernel(xs List[Int], i Int, x Int, y Int) Int {
    let v = xs[i]
    v + x + y
}
"#,
        )
        .unwrap();
        let cf_bad_rep = check_program(&cf_bad);
        assert!(!cf_bad_rep.ok);
        assert!(
            cf_bad_rep.diagnostics.iter().any(|d| d.code == "E0622"),
            "expected E0622 for unproved @verify.checkfree ops, got {:?}",
            cf_bad_rep.diagnostics
        );

        // 3. `@linear` / `@must_use` resource tokens: positive (consumed) vs negative (dropped / double-consumed -> E0821)
        let lin_ok = parse(
            r#"
@linear
pub record TxToken {
    id Int
}

@consume
pub fn commit(t TxToken) Int {
    t.id
}

pub fn good_tx() Int {
    let tx = TxToken { id = 7 }
    let id_peek = tx.id
    commit(tx) + id_peek
}
"#,
        )
        .unwrap();
        let lin_ok_rep = check_program(&lin_ok);
        assert!(lin_ok_rep.ok, "linear positive failed: {:?}", lin_ok_rep.diagnostics);

        let lin_drop = parse(
            r#"
@linear
pub record TxToken {
    id Int
}

pub fn leak_tx() Int {
    let tx = TxToken { id = 7 }
    tx.id
}
"#,
        )
        .unwrap();
        let lin_drop_rep = check_program(&lin_drop);
        assert!(
            lin_drop_rep.diagnostics.iter().any(|d| d.code == "E0821" && d.message.contains("dropped without being consumed")),
            "expected E0821 dropped linear token, got {:?}",
            lin_drop_rep.diagnostics
        );

        let lin_double = parse(
            r#"
@linear
pub record TxToken {
    id Int
}

@consume
pub fn commit(t TxToken) Int { t.id }

pub fn double_tx() Int {
    let tx = TxToken { id = 7 }
    let a = commit(tx)
    let b = commit(tx)
    a + b
}
"#,
        )
        .unwrap();
        let lin_double_rep = check_program(&lin_double);
        assert!(
            lin_double_rep.diagnostics.iter().any(|d| d.code == "E0821" && d.message.contains("use-after-consume")),
            "expected E0821 double-consume, got {:?}",
            lin_double_rep.diagnostics
        );

        // 4. Law of Exclusivity (`E0820`): disjoint fields ok, overlapping `inout` projections & `inout`+read rejected
        let excl_prog = parse(
            r#"
pub record Pair {
    a Int
    b Int
}

pub fn bump_both(inout x Int, inout y Int) {
    x += 1
    y += 1
}

pub fn bump_pair_and_field(inout p Pair, inout x Int) {
    p.a += 1
    x += 1
}

pub fn bump_pair_and_read(inout p Pair, q Pair) Int {
    p.a += 1
    q.a
}

pub fn ok_disjoint() {
    var p = Pair { a = 1, b = 2 }
    bump_both(p.a, p.b)
}

pub fn bad_overlap() Int {
    var p = Pair { a = 1, b = 2 }
    bump_pair_and_field(p, p.a)
    bump_pair_and_read(p, p)
}
"#,
        )
        .unwrap();
        let excl_rep = check_program(&excl_prog);
        let e0820_count = excl_rep.diagnostics.iter().filter(|d| d.code == "E0820").count();
        assert!(
            e0820_count >= 2,
            "expected >=2 E0820 exclusivity errors (projection overlap + read alias), got {:?}",
            excl_rep.diagnostics
        );

        // 5. No-`await` inside `mutate` / `mutex_lock` critical sections (`E0603`)
        let crit_prog = parse(
            r#"
pub record Counter {
    n Int where self >= 0
}

pub async fn bad_await_in_mutate_and_lock() Int {
    var c = Counter { n = 1 }
    mutate c {
        let v = await yield_val(1)
        c.n = c.n + v
    }
    let m = mutex_new(10)
    mutex_lock(m)
    let w = await yield_val(2)
    mutex_unlock(m)
    c.n + w
}
"#,
        )
        .unwrap();
        let crit_rep = check_program(&crit_prog);
        let e0603_count = crit_rep.diagnostics.iter().filter(|d| d.code == "E0603").count();
        assert!(
            e0603_count >= 2,
            "expected >=2 E0603 errors (mutate + mutex_lock), got {:?}",
            crit_rep.diagnostics
        );
    }

    #[test]
    fn verifies_g0_contextual_keywords_linear_borrow_match_2d_bounds_and_auto_invariants() {
        // 1. De-reserved domain keywords work cleanly as ordinary variable/field/param/pattern names
        let kw_prog = parse(
            r#"
pub record LayoutBox {
    bounds Int
    output Int
    view Int
    stream Int
    protocol Int
    reactive Int
    subscriber Int
    policy Int
    from Int
    bind Int
}

pub pure fn use_domain_names(protocol Int, view Int, bounds Int, output Int, stream Int) Int {
    let reactive = protocol + view
    let subscriber = bounds + output
    let policy = stream + reactive
    let box = LayoutBox {
        bounds = bounds,
        output = output,
        view = view,
        stream = stream,
        protocol = protocol,
        reactive = reactive,
        subscriber = subscriber,
        policy = policy,
        from = 1,
        bind = 2,
    }
    match Some(box.view) {
        Some(from) => from + box.protocol + box.bounds + box.output + box.stream + box.bind,
        None => 0,
    }
}
"#,
        )
        .unwrap();
        let kw_rep = check_program(&kw_prog);
        assert!(kw_rep.ok, "contextual keywords failed: {:?}", kw_rep.diagnostics);

        // 2. `@linear` borrow (`inout self` / `@borrow`) vs consume (by-value) + `Result[LinearT, E]` in `match`
        let lin_borrow_ok = parse(
            r#"
@linear
pub record RenderPass {
    draws Int
}

impl RenderPass {
    pub fn draw(inout self, count Int) {
        self.draws = self.draws + count
    }

    pub fn end_pass(self) Int {
        self.draws
    }
}

@borrow
pub fn inspect_pass(p RenderPass) Int {
    p.draws
}

pub fn open_pass(ok Bool) Result[RenderPass, Int] {
    if ok {
        Ok(RenderPass { draws = 0 })
    } else {
        Err(1)
    }
}

pub fn good_render(ok Bool) Int {
    let res = open_pass(ok)
    match res {
        Ok(p) => {
            var pass = p
            pass.draw(3)
            let d = inspect_pass(pass)
            pass.draw(2)
            pass.end_pass() + d
        },
        Err(e) => e,
    }
}
"#,
        )
        .unwrap();
        let lin_borrow_rep = check_program(&lin_borrow_ok);
        assert!(
            lin_borrow_rep.ok,
            "linear borrow + match Result[LinearT, E] positive failed: {:?}",
            lin_borrow_rep.diagnostics
        );

        // Negative control: dropping linear payload inside `match Result.Ok(p)` OR using after `end_pass()` -> E0821
        let lin_borrow_bad = parse(
            r#"
@linear
pub record RenderPass {
    draws Int
}

impl RenderPass {
    pub fn draw(inout self, count Int) {
        self.draws = self.draws + count
    }

    pub fn end_pass(self) Int {
        self.draws
    }
}

pub fn open_pass() Result[RenderPass, Int] {
    Ok(RenderPass { draws = 0 })
}

pub fn bad_drop_in_match() Int {
    match open_pass() {
        Ok(p) => {
            var pass = p
            pass.draw(1)
            42
        },
        Err(e) => e,
    }
}

pub fn bad_use_after_end() Int {
    var pass = RenderPass { draws = 0 }
    let n = pass.end_pass()
    pass.draw(1)
    n
}
"#,
        )
        .unwrap();
        let lin_bad_rep = check_program(&lin_borrow_bad);
        let e0821_count = lin_bad_rep.diagnostics.iter().filter(|d| d.code == "E0821").count();
        assert!(
            e0821_count >= 2,
            "expected >=2 E0821 errors (dropped in match + use after consume), got {:?}",
            lin_bad_rep.diagnostics
        );

        // 3. 2D grid bounds (`0 <= y < h && 0 <= x < w => 0 <= y * w + x < len(grid)`) + canonical loop auto-invariants + `List[RefinedT]`
        let grid_prog = parse(
            r#"
pub type PosInt = Int where self > 0

pub record Grid2D {
    width Int where self > 0
    height Int where self > 0
    cells List[PosInt]
}

pub pure fn grid_read_and_div(
    grid List[PosInt],
    w Int where 1 <= self && self <= 1024,
    h Int where 1 <= self && self <= 1024,
) Int
    requires len(grid) == w * h
{
    var acc = 0
    var y = 0
    while y < h {
        var x = 0
        while x < w {
            let cell = grid[y * w + x]
            acc = acc + 1000 / cell
            x += 1
        }
        y += 1
    }
    acc
}

pub pure fn sum_auto_inv(xs List[Int]) Int {
    var total = 0
    var i = 0
    while i < len(xs) {
        total = total + xs[i]
        i += 1
    }
    total
}
"#,
        )
        .unwrap();
        let grid_rep = check_program(&grid_prog);
        assert!(
            grid_rep.ok,
            "2D grid + List[PosInt] + auto-invariants failed: {:?}",
            grid_rep.diagnostics
        );
        // Both `grid[y * w + x]` AND `xs[i]` must be proved safe without manual `invariant` annotations!
        assert!(
            grid_rep.mir.proved_safe_indices.len() >= 2,
            "expected >=2 proved safe indices (2D grid + auto-inv loop), got {:?}",
            grid_rep.mir.proved_safe_indices
        );
        // `1000 / cell` must also be proved nonzero from `List[PosInt]` (no E0401)!
        assert!(
            grid_rep.proofs.iter().any(|p| p.obligation.contains("!= 0") || p.obligation.contains("div")),
            "expected `1000 / cell` nonzero divisor proof via List[PosInt], proofs={:?}",
            grid_rep.proofs
        );
    }

    #[test]
    fn verifies_g1_gpu_struct_pod_layout_finite_float_and_tensor_shape_proofs() {
        // 1. `@gpu.struct` positive (POD layout proof) vs negative (RC field -> E0830)
        let gpu_ok = parse(
            r#"
import std.nn.gpu
@gpu.struct("std430")
pub record QuadInstance {
    x      Float32
    y      Float32
    w      Float32
    h      Float32
    r      Float32
    g      Float32
    b      Float32
    a      Float32
    radius Float32
    _pad1  Float32
    _pad2  Float32
    _pad3  Float32
}

pub pure fn ok_quad() Int { 48 }
"#,
        )
        .unwrap();
        let gpu_ok_rep = check_program(&gpu_ok);
        assert!(gpu_ok_rep.ok, "@gpu.struct positive failed: {:?}", gpu_ok_rep.diagnostics);
        assert!(
            gpu_ok_rep.proofs.iter().any(|p| p.obligation.contains("@gpu.struct(std430)") && p.obligation.contains("48B")),
            "expected @gpu.struct 48B layout proof, got {:?}",
            gpu_ok_rep.proofs
        );

        let gpu_bad = parse(
            r#"
import std.nn.gpu
@gpu.struct("std430")
pub record BadGpuStruct {
    label Text
    items List[Float32]
}
"#,
        )
        .unwrap();
        let gpu_bad_rep = check_program(&gpu_bad);
        let e0830 = gpu_bad_rep.diagnostics.iter().filter(|d| d.code == "E0830").count();
        assert!(e0830 >= 2, "expected >=2 E0830 diagnostics for RC fields in @gpu.struct, got {:?}", gpu_bad_rep.diagnostics);

        // 2. `is_finite(x)` / `FiniteFloat` NaN-freedom positive & negative
        let flt_ok = parse(
            r#"
pub type FiniteFloat = Float where is_finite(self)
pub type NonNegFloat = Float where is_finite(self) && self >= 0.0

pub pure fn flex_share(total NonNegFloat, n FiniteFloat where self >= 1.0) FiniteFloat {
    let half = total * 0.5
    half / n
}
"#,
        )
        .unwrap();
        let flt_ok_rep = check_program(&flt_ok);
        assert!(flt_ok_rep.ok, "FiniteFloat positive failed: {:?}", flt_ok_rep.diagnostics);

        // 3. Dependent-shape Tensor2D matmul: compile-time rejection of mismatched shapes (`2x3 * 4x2`)!
        let tensor_bad = parse(
            r#"
pub record Tensor2D {
    rows Int where self >= 1
    cols Int where self >= 1
    data List[Float32]
}

pub pure fn matmul_checked(a Tensor2D, b Tensor2D) Int
    requires a.cols == b.rows
{
    a.rows * b.cols
}

pub pure fn bad_dims() Int {
    let a = Tensor2D { rows = 2, cols = 3, data = list_filled(6, 1.0 as Float32) }
    let b = Tensor2D { rows = 4, cols = 2, data = list_filled(8, 1.0 as Float32) }
    matmul_checked(a, b)
}
"#,
        )
        .unwrap();
        let tensor_bad_rep = check_program(&tensor_bad);
        assert!(
            !tensor_bad_rep.ok,
            "expected mismatched Tensor2D matmul dimensions (2x3 * 4x2) to fail at compile time!"
        );

        // 4. `@gpu.graph` RAW/WAW hazard rejection (`E0841`)
        let gpu_hazard = parse(
            r#"
import std.nn.gpu
@gpu.kernel("elementwise")
pub fn scale_buf(src List[Float32], inout dst List[Float32]) {
    let i = gpu_global_id_x()
    dst[i] = src[i]
}

@gpu.graph
pub fn bad_aliased_graph(a List[Float32]) List[Float32] {
    var buf = a
    scale_buf(buf, buf)
    buf
}
"#,
        )
        .unwrap();
        let gpu_haz_rep = check_program(&gpu_hazard);
        assert!(
            gpu_haz_rep.diagnostics.iter().any(|d| d.code == "E0841" || d.code == "E0820"),
            "expected E0841/E0820 data hazard on aliased read+inout GPU buffer, got {:?}",
            gpu_haz_rep.diagnostics
        );
    }

    #[test]
    fn verifies_h3_const_generic_matrix_auto_accumulator_invariants_and_disk_cache() {
        // 1. Auto-synthesized accumulator loop invariant (NO manual `invariant` clause!)
        let src = r#"
pub type Positive = Int where self >= 1
pub type Percentage = Int where 0 <= self && self <= 100

pub record Tensor2D {
    rows Positive
    cols Positive
    data List[Float32]
}

pub type Matrix[R Int, C Int] = Tensor2D where self.rows == R && self.cols == C && len(self.data) == R * C

pub pure fn average_no_manual_inv(scores List[Percentage]) Percentage
    requires len(scores) >= 1 && len(scores) <= 10000
{
    var sum = 0
    var i = 0
    while i < len(scores) {
        sum = sum + scores[i]
        i += 1
    }
    sum / len(scores)
}

pub pure fn mat_mul_2x3_3x2(a Matrix[2, 3], b Matrix[3, 2]) Matrix[2, 2] {
    var out List[Float32] = list_filled(4, 0.0 as Float32)
    Tensor2D { rows = 2, cols = 2, data = out }
}

pub pure fn ok_matrix_call(a Matrix[2, 3], b Matrix[3, 2]) Int {
    let c = mat_mul_2x3_3x2(a, b)
    c.rows + c.cols
}
"#;
        let prog = parse(src).unwrap();
        let rep = check_program(&prog);
        assert!(
            rep.ok,
            "expected H3 auto-synthesized accumulator invariant & const-generic Matrix[R,C] to verify: {:?}",
            rep.diagnostics
        );

        // 2. Negative control: mismatched const-generic Matrix[4, 2] passed where Matrix[3, 2] expected!
        let bad_src = format!(
            "{}\npub pure fn bad_matrix_call(a Matrix[2, 3], wrong Matrix[4, 2]) Int {{\n    let c = mat_mul_2x3_3x2(a, wrong)\n    c.rows\n}}\n",
            src
        );
        let bad_rep = check_program(&parse(&bad_src).unwrap());
        assert!(
            !bad_rep.ok,
            "expected Matrix[4, 2] passed as Matrix[3, 2] to fail static verification!"
        );

        // 3. Persistent disk verification cache (miss -> hit with identical proofs)
        let cache_dir = std::env::temp_dir().join(format!("taut_h3_cache_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&cache_dir);
        let (r1, hit1) = check_program_cached_on_disk(&prog, &cache_dir);
        let (r2, hit2) = check_program_cached_on_disk(&prog, &cache_dir);
        let _ = std::fs::remove_dir_all(&cache_dir);
        assert!(r1.ok && !hit1, "first disk cache lookup should be a miss");
        assert!(r2.ok && hit2, "second disk cache lookup should be a hit");
        assert_eq!(r1.proofs.len(), r2.proofs.len());
    }

    #[test]
    fn verifies_i4_interprocedural_summary_inference_and_chained_matrix_matmul() {
        let src = r#"
pub type Pct = Int where 0 <= self && self <= 100
pub type Pos = Int where self >= 1

// ZERO manual `ensures` clause — I4 infers `[0..=100]` automatically from branch intervals!
pure fn clamp_pct(x Int) Int {
    if x < 0 { 0 } else if x > 100 { 100 } else { x }
}

// ZERO manual `ensures` clause — I4 infers `[1..=16]` automatically, proving caller division safe!
pure fn safe_divisor(x Int) Int {
    if x < 1 { 1 } else if x > 16 { 16 } else { x }
}

pub pure fn caller_uses_inferred_summaries(raw Int, step Int) Pct {
    let p = clamp_pct(raw)
    let d = safe_divisor(step)
    let _q = 1000 / d
    p
}

// Chained 3-matrix multiplication shape propagation: [2, 3] * [3, 4] * [4, 2] -> [2, 2]!
pub record Tensor2D {
    rows Pos
    cols Pos
    data List[Float32]
}
pub type Matrix[R Int, C Int] = Tensor2D where self.rows == R && self.cols == C && len(self.data) == R * C

pub pure fn matmul_stub(a Tensor2D, b Tensor2D) Tensor2D
    requires a.cols == b.rows
    ensures result.rows == a.rows && result.cols == b.cols && len(result.data) == a.rows * b.cols
{
    let out List[Float32] = list_filled(a.rows * b.cols, 0.0 as Float32)
    Tensor2D { rows = a.rows, cols = b.cols, data = out }
}

pub pure fn chained_mlp_dims(a Matrix[2, 3], b Matrix[3, 4], c Matrix[4, 2]) Int
    ensures result == 4
{
    let ab = matmul_stub(a, b)
    let abc = matmul_stub(ab, c)
    abc.rows + abc.cols
}
"#;
        let prog = parse(src).unwrap();
        let rep = check_program(&prog);
        assert!(
            rep.ok,
            "expected I4 interprocedural summary inference & chained matrix matmul to verify: {:?}",
            rep.diagnostics
        );
        assert_eq!(
            rep.mir.fn_summaries.get("clamp_pct").and_then(|s| s.inferred_ret_interval),
            Some((0, 100)),
            "expected clamp_pct inferred summary [0..=100]"
        );
        assert_eq!(
            rep.mir.fn_summaries.get("safe_divisor").and_then(|s| s.inferred_ret_interval),
            Some((1, 16)),
            "expected safe_divisor inferred summary [1..=16]"
        );

        // Negative control: broken chain [2, 3] * [3, 5] * [4, 2] must be rejected at compile time!
        let bad_chain = format!(
            "{}\npub pure fn broken_chain(a Matrix[2, 3], b Matrix[3, 5], c Matrix[4, 2]) Int {{\n    let ab = matmul_stub(a, b)\n    let abc = matmul_stub(ab, c)\n    abc.rows\n}}\n",
            src
        );
        let bad_rep = check_program(&parse(&bad_chain).unwrap());
        assert!(
            !bad_rep.ok,
            "expected broken 3-matrix chain ([2,3]*[3,5]*[4,2]) to fail static verification!"
        );
    }

    #[test]
    fn verifies_keyword_optional_dtype_and_variadic_tensor_shapes() {
        let base = r#"
pub type Positive = Int where self >= 1
pub record Tensor2D[DType = Float32] {
    rows Positive
    cols Positive
    data List[DType]
}
pub type Matrix[R Int, C Int, DType = Float32] =
    Tensor2D[DType] where self.rows == R && self.cols == C && len(self.data) == R * C

pub record NdTensor[DType = Float32] {
    shape List[Positive]
    data  List[DType]
}
pub type Tensor[...Shape Int, DType = Float32] =
    NdTensor[DType] where len(self.shape) == len(Shape) && len(self.data) == prod(Shape)

pub type LastDim[...Shape Int] = Int where self == Shape[-1]
pub type BatchProd[...Shape Int] = Int where self == init_prod(Shape)

pub pure fn check_neg_axis() (LastDim[2, 16, 64], BatchProd[2, 16, 64]) {
    (64, 32)
}

pub pure fn nd_reshape[DType](t NdTensor[DType], new_shape List[Positive]) NdTensor[DType]
    ensures len(result.shape) == len(new_shape) && len(result.data) == len(t.data)
{
    NdTensor { shape = new_shape, data = t.data }
}

pub pure fn take_f32(m Matrix[4, 8]) Int { m.rows }
pub pure fn take_f16(m Matrix[4, 8, DType = Float16]) Int { m.rows }
pub pure fn take_bf16(m Matrix[4, 8, DType = BFloat16]) Int { m.rows }
pub pure fn take_1d(t Tensor[4]) Int { len(t.data) }
pub pure fn take_2d(t Tensor[4, 8]) Int { len(t.data) }

pub pure fn reshape_ok(t Tensor[1, 1, 2, 3, 4]) Tensor[6, 4] {
    nd_reshape(t, [6, 4])
}

pub pure fn reshape_ok_f16(t Tensor[1, 1, 2, 3, 4, DType = Float16]) Tensor[2, 3, 4, DType = Float16] {
    nd_reshape(t, [2, 3, 4])
}

pub pure fn accept_default_and_named(a Matrix[4, 8], b Matrix[4, 8, Float32], c Matrix[4, 8, DType = Float32]) Int {
    take_f32(a) + take_f32(b) + take_f32(c)
}

pub pure fn accept_fp16_pos_and_named(a Matrix[4, 8, Float16], b Matrix[4, 8, DType = Float16]) Int {
    take_f16(a) + take_f16(b)
}
"#;
        let rep = check_program(&parse(base).unwrap());
        assert!(
            rep.ok,
            "expected keyword optional DType & variadic Tensor shapes to verify: {:?}",
            rep.diagnostics
        );

        // Negative control 1: Passing `Matrix[4, 8, DType = Float16]` into `Matrix[4, 8]` (Float32) must fail E0205!
        let bad_dtype = format!(
            "{}\npub pure fn bad_dtype_mix(m Matrix[4, 8, DType = Float16]) Int {{ take_f32(m) }}\n",
            base
        );
        let rep_dtype = check_program(&parse(&bad_dtype).unwrap());
        assert!(
            !rep_dtype.ok && rep_dtype.diagnostics.iter().any(|d| d.code == "E0205"),
            "expected E0205 for Float16 vs Float32 matrix mismatch, got {:?}",
            rep_dtype.diagnostics
        );

        // Negative control 2: `Tensor[1, 1, 2, 3, 4]` (24 elems) reshaped to `Tensor[5, 5]` (25 elems) must fail E0410!
        let bad_reshape = format!(
            "{}\npub pure fn reshape_bad(t Tensor[1, 1, 2, 3, 4]) Tensor[5, 5] {{ nd_reshape(t, [5, 5]) }}\n",
            base
        );
        let rep_reshape = check_program(&parse(&bad_reshape).unwrap());
        assert!(
            !rep_reshape.ok && rep_reshape.diagnostics.iter().any(|d| d.code == "E0410"),
            "expected E0410 for 24 != 25 variadic Tensor reshape, got {:?}",
            rep_reshape.diagnostics
        );
    }

    #[test]
    fn verifies_mutable_stack_promotion_and_float_field_refinement() {
        let src = r#"
pub type SafeScale = Float where self >= 1.0 && self <= 1000000.0
pub type PosFloat  = Float where self > 0.0

pub record Vec3 {
    x Int
    y Int
    z Int
}

pub record Scaler {
    scale SafeScale
    factor SafeScale
}

pub pure fn mut_record_unboxed(n Int) Int {
    var p = Vec3 { x = 1, y = 2, z = 3 }
    var i = 0
    while i < n {
        p.x = p.x + p.y
        p.y = p.y + 1
        p.z = p.z + p.x
        i += 1
    }
    p.x + p.y + p.z
}

pub pure fn scaler_step(s Scaler) PosFloat {
    s.scale * s.factor
}
"#;
        let rep = check_program(&parse(src).unwrap());
        assert!(
            rep.ok,
            "expected mutable record & bounded IEEE-754 float field refinement to verify cleanly: {:?}",
            rep.diagnostics
        );
        let promoted = rep
            .mir
            .stack_promotable_vars
            .get("mut_record_unboxed")
            .expect("mut_record_unboxed should have stack_promotable_vars");
        assert!(
            promoted.contains("p"),
            "expected mutable non-escaping scalar record `p` to be stack-promoted, got {:?}",
            promoted
        );
    }

    #[test]
    fn lerp_unit_emits_no_redundant_to_real_on_real_vars() {
        let src = r#"
pub type UnitFloat = Float where self >= 0.0 && self <= 1.0

pub pure fn lerp_unit(a UnitFloat, b UnitFloat, t UnitFloat) UnitFloat {
    (1.0 - t) * a + t * b
}
"#;
        let prog = parse(src).unwrap();
        begin_proof_recording();
        let rep = check_program(&prog);
        let certs = end_proof_recording();
        assert!(
            rep.ok,
            "expected lerp_unit to verify cleanly under sound IEEE-754 RNE semantics: {:?}",
            rep.diagnostics
        );
        let lerp_cert = certs
            .iter()
            .find(|c| c.smtlib2.contains("(declare-const __val Real)") || c.smtlib2.contains("(declare-const __val Float64)"))
            .expect("expected Z3 SMT-LIB2 proof certificate for lerp_unit");
        assert!(
            !lerp_cert.smtlib2.contains("(to_real "),
            "unexpected redundant `(to_real ...)` in lerp_unit proof:\n{}",
            lerp_cert.smtlib2
        );

        // Confirm Bool && Float never coerces Bool operands, Int -> Real still coerces Int,
        // and Real-substituted `self` never gets redundant `(to_real ...)`.
        let p_expr = parse("pub pure fn f() Bool { ok && self >= 0.0 }").unwrap();
        let taut_syntax::Item::Fn(fn_decl) = &p_expr.items[0] else {
            panic!("expected fn");
        };
        let expr = fn_decl.body.tail.as_ref().unwrap();

        let mut q_int = smt::SmtQuery::new(std::collections::BTreeMap::new());
        q_int.declare_bool("ok");
        q_int.declare_int("n");
        let mut subst_int = std::collections::BTreeMap::new();
        subst_int.insert("self".into(), "n".into());
        q_int.add_premise_expr(expr, &subst_int).unwrap();
        let rendered_int = q_int.render_smtlib().unwrap();
        assert!(
            rendered_int.contains("(and ok (fp.geq ((_ to_fp 11 53) RNE (to_real n)) (fp #b0 ")
                && !rendered_int.contains("(to_real ok)"),
            "expected Bool `ok` untouched and Int `n` promoted to IEEE-754 Float64, got:\n{}",
            rendered_int
        );

        let mut q_real = smt::SmtQuery::new(std::collections::BTreeMap::new());
        q_real.declare_bool("ok");
        q_real.declare_real("x");
        let mut subst_real = std::collections::BTreeMap::new();
        subst_real.insert("self".into(), "x".into());
        q_real.add_premise_expr(expr, &subst_real).unwrap();
        let rendered_real = q_real.render_smtlib().unwrap();
        assert!(
            rendered_real.contains("(and ok (>= x 0.0))") && !rendered_real.contains("(to_real "),
            "expected `(and ok (>= x 0.0))` without `to_real`, got:\n{}",
            rendered_real
        );
    }

    #[test]
    fn grid_2d_index_proof_omits_unrelated_forall_quantifier() {
        let src = r#"
pub type PosInt = Int where self > 0

pub pure fn grid_read_and_div(
    grid List[PosInt],
    w Int where 1 <= self && self <= 1024,
    h Int where 1 <= self && self <= 1024,
) Int
    requires len(grid) == w * h
{
    var acc = 0
    var y = 0
    while y < h {
        var x = 0
        while x < w {
            let cell = grid[y * w + x]
            acc = acc + 1000 / cell
            x += 1
        }
        y += 1
    }
    acc
}
"#;
        let prog = parse(src).unwrap();
        begin_proof_recording();
        let rep = check_program(&prog);
        let certs = end_proof_recording();
        assert!(rep.ok, "2D grid failed: {:?}", rep.diagnostics);
        assert!(
            !rep.mir.proved_safe_indices.is_empty(),
            "expected `grid[y * w + x]` to be proved safe"
        );
        let idx_cert = certs
            .iter()
            .find(|c| c.smtlib2.contains("(< (+ (* y w) x) __len__grid)"))
            .expect("expected SMT-LIB2 proof certificate for `grid[y * w + x]`");
        assert!(
            !idx_cert.smtlib2.contains("(forall "),
            "2D index bounds proof should not include unrelated `forall` element constraints:\n{}",
            idx_cert.smtlib2
        );
    }

    #[test]
    fn float_ensures_identity_float_pure_fn_and_z3_error_fail_closed() {
        // 1. Finite IEEE-754 Float64 identity `x + 0.0 == x`, pure `fid(x) == x`, and bounded `inc(x) > x`
        //    must all verify cleanly under true IEEE-754 `Float64` / `Float32` semantics!
        let src_ok = r#"
pub type FiniteFloat = Float where is_finite(self)
pub type SmallFloat  = Float where -1000000.0 <= self && self <= 1000000.0
pub type SmallF32    = Float32 where -1000.0 <= self && self <= 1000.0

pub pure fn identity(x FiniteFloat) Float
    ensures result == x
{
    x + 0.0
}

pub pure fn fid(x Float) Float {
    x
}

pub pure fn uses_fid(x FiniteFloat) Float
    ensures fid(x) == x
{
    x
}

pub pure fn inc(x Float) Float {
    x + 1.0
}

pub pure fn inc_bounded_ok(x SmallFloat) Float
    ensures result > x
{
    inc(x)
}

pub pure fn inc32(x Float32) Float32 {
    x + 1.0
}

pub pure fn inc32_bounded_ok(x SmallF32) Float32
    ensures result > x
{
    inc32(x)
}
"#;
        let prog_ok = parse(src_ok).unwrap();
        begin_proof_recording();
        let rep_ok = check_program(&prog_ok);
        let certs_ok = end_proof_recording();
        assert!(
            rep_ok.ok,
            "expected finite IEEE-754 `identity`, `uses_fid`, `inc_bounded_ok`, `inc32_bounded_ok` to verify cleanly: {:?}",
            rep_ok.diagnostics
        );
        for c in &certs_ok {
            assert!(
                !c.smtlib2.contains("(to_real "),
                "unexpected `(to_real ...)` in IEEE-754 float ensures proof:\n{}",
                c.smtlib2
            );
        }
        assert!(
            certs_ok.iter().any(|c| c.smtlib2.contains("(define-fun fid ((x Float64)) Float64 x)")),
            "expected IEEE-754 Float64 pure fn `fid` in SMT proof certificates"
        );
        assert!(
            certs_ok.iter().any(|c| c.smtlib2.contains("(fp.add RNE x (fp #b0 #b01111111111 #b0000000000000000000000000000000000000000000000000000))")),
            "expected exact IEEE-754 Float64 bit-pattern `fp.add RNE` for `inc` in SMT proof certificates"
        );

        // 2. SOUNDNESS: Unbounded `inc(x) > x` (even with `is_finite(x)`!) MUST be rejected with V1004
        //    because IEEE-754 Float64 rounds `9007199254740992.0 + 1.0 == 9007199254740992.0`!
        let src_unsound_inc = r#"
pub type FiniteFloat = Float where is_finite(self)
pub pure fn inc(x Float) Float { x + 1.0 }

pub pure fn bad_inc_cross_fn(x FiniteFloat) Float
    ensures result > x
{
    inc(x)
}

pub pure fn bad_inc_direct(x Float) Float
    ensures result > x
{
    x + 1.0
}
"#;
        let rep_inc = check_program(&parse(src_unsound_inc).unwrap());
        assert!(
            !rep_inc.ok
                && rep_inc
                    .diagnostics
                    .iter()
                    .filter(|d| d.code == "V1004")
                    .count()
                    == 2,
            "expected IEEE-754 rounding counterexamples (V1004 x2) for unbounded inc, got {:?}",
            rep_inc.diagnostics
        );

        // 3. Goal referencing a non-SMT-encodable function must fail-closed (V1005), NEVER V1004 counterexample!
        let src_undef = r#"
pub fn impure_f(x Float) Float { x }

pub fn bad_ens(x Float) Float
    ensures impure_f(x) == x
{
    x
}
"#;
        let rep_undef = check_program(&parse(src_undef).unwrap());
        assert!(
            !rep_undef.ok
                && rep_undef.diagnostics.iter().any(|d| d.code == "V1005")
                && !rep_undef.diagnostics.iter().any(|d| d.code == "V1004"),
            "expected V1005 Fail-Closed (not V1004 counterexample) for undefined SMT fn, got {:?}",
            rep_undef.diagnostics
        );

        // 4. Persistent Z3 session MUST return `SmtOutcome::Unknown` (preserving Z3's `(error ...)`
        //    message) whenever Z3 emits `(error ...)` followed by `sat` — NEVER `Counterexample`!
        let mut q_err = smt::SmtQuery::new(std::collections::BTreeMap::new());
        q_err.declare_f64("x");
        q_err.goal = "(= (missing_z3_fn x) x)".into();
        match q_err.solve() {
            smt::SmtOutcome::Unknown(msg) => {
                assert!(
                    msg.contains("error") && msg.contains("missing_z3_fn"),
                    "expected Z3 error detail to be preserved in Unknown message, got: {}",
                    msg
                );
            }
            other => panic!(
                "expected SmtOutcome::Unknown on Z3 `(error ...)` + `sat`, got {:?}",
                other
            ),
        }

        // 5. One-shot Z3 fallback (`run_z3_oneshot`) must NEVER send `(get-model)` on `unsat`,
        //    must return `Counterexample` on `sat`, and must return `Unknown` on `(error ...)`!
        let mut q_ok_oneshot = smt::SmtQuery::new(std::collections::BTreeMap::new());
        q_ok_oneshot.declare_f64("x");
        q_ok_oneshot.declare_f64("result");
        q_ok_oneshot.premises.push("(and (not (fp.isNaN x)) (not (fp.isInfinite x)))".into());
        q_ok_oneshot.premises.push("(= result (fp.add RNE x ((_ to_fp 11 53) RNE 0.0)))".into());
        q_ok_oneshot.goal = "(fp.eq result x)".into();
        let script_ok = q_ok_oneshot.render_smtlib().unwrap();
        assert!(
            !script_ok.contains("(get-model)"),
            "render_smtlib should not unconditionally emit (get-model):\n{}",
            script_ok
        );
        assert_eq!(
            smt::run_z3_oneshot(&script_ok, &q_ok_oneshot.vars),
            smt::SmtOutcome::Proved,
            "one-shot Z3 fallback must return Proved on unsat without `model is not available` error"
        );
        let mut q_sat_oneshot = smt::SmtQuery::new(std::collections::BTreeMap::new());
        q_sat_oneshot.declare_int("x");
        q_sat_oneshot.goal = "(> x 0)".into();
        let script_sat = q_sat_oneshot.render_smtlib().unwrap();
        assert!(
            matches!(
                smt::run_z3_oneshot(&script_sat, &q_sat_oneshot.vars),
                smt::SmtOutcome::Counterexample(_)
            ),
            "one-shot Z3 fallback must return Counterexample on sat"
        );
        let script_err = q_err.render_smtlib().unwrap();
        assert!(
            matches!(
                smt::run_z3_oneshot(&script_err, &q_err.vars),
                smt::SmtOutcome::Unknown(ref m) if m.contains("missing_z3_fn")
            ),
            "one-shot Z3 fallback must return Unknown on solver error"
        );
    }

    #[test]
    fn bool_ensures_params_fields_and_float_list_filled_discard_bindings() {
        let src = r#"
pub record Flag {
    up Bool
    tag Int
}

pub pure fn bool_id(b Bool) Bool
    ensures result == b
{
    b
}

pub pure fn make_flag() Flag
    ensures !result.up && result.tag == 7
{
    Flag { up = false, tag = 7 }
}

pub pure fn tensor_fill_and_discard(n Int where self >= 1, factor Float) Int
    ensures result == n
{
    let _ = factor
    let _ = n
    let out List[Float32] = list_filled(n, 0.0 as Float32)
    var i = 0
    while i < n invariant len(out) == n {
        i += 1
    }
    len(out)
}
"#;
        let rep = check_program(&parse(src).unwrap());
        assert!(
            rep.ok,
            "expected Bool ensures (param + record field), Float32 list_filled, and `_` discards to verify cleanly: {:?}",
            rep.diagnostics
        );
    }

    #[test]
    fn round7_float_soundness_fail_closed_overflow_literal_rtz_and_bool_pure_fn() {
        // 1. P1-1: Float refinement `NoZero` MUST fail-closed (never silently pass on Z3 unknown)
        //    and non-convex `self != 0.0` on `[-1.0, 1.0]` must also be rejected.
        let nozero_src = r#"
pub type NoZero = Float where self != 0.0
pub type UnitSym = Float where -1.0 <= self && self <= 1.0

pub fn bad_mul(x Float, y Float) NoZero {
    x * y
}

pub fn bad_sym(x UnitSym) NoZero {
    x
}
"#;
        let rep_nz = check_program(&parse(nozero_src).unwrap());
        assert!(
            !rep_nz.ok && rep_nz.diagnostics.len() >= 2,
            "expected both bad_mul and bad_sym to fail with E0410/E0411, got: {:?}",
            rep_nz.diagnostics
        );
        assert!(
            rep_nz
                .diagnostics
                .iter()
                .all(|d| d.code == "E0410" || d.code == "E0411"),
            "expected E0410/E0411 diagnostics, got: {:?}",
            rep_nz.diagnostics
        );

        // 2. P1-2: Intermediate overflow `(x * y) * 0.0` on `[1.0, 1e308]` can produce `Inf * 0.0 = NaN`
        //    so `ensures result == 0.0` MUST be rejected! Whereas safe `[1.0, 1000.0]` MUST pass.
        let overflow_bad = r#"
pub type HugePos = Float where self >= 1.0 && self <= 1e308

pub fn mul_overflow_zero(x HugePos, y HugePos) Float
    ensures result == 0.0
{
    (x * y) * 0.0
}
"#;
        let rep_ovf = check_program(&parse(overflow_bad).unwrap());
        assert!(
            !rep_ovf.ok
                && rep_ovf
                    .diagnostics
                    .iter()
                    .any(|d| d.code == "V1004" || d.code == "V1005"),
            "expected intermediate overflow `(x * y) * 0.0 == 0.0` on [1, 1e308] to fail, got: {:?}",
            rep_ovf.diagnostics
        );

        let safe_mul_zero = r#"
pub type SmallPos = Float where self >= 1.0 && self <= 1000.0

pub fn mul_safe_zero(x SmallPos, y SmallPos) Float
    ensures result == 0.0
{
    (x * y) * 0.0
}
"#;
        let rep_safe = check_program(&parse(safe_mul_zero).unwrap());
        assert!(
            rep_safe.ok,
            "expected non-overflowing `(x * y) * 0.0 == 0.0` on [1, 1000] to pass: {:?}",
            rep_safe.diagnostics
        );

        // 3. P1-3: Tiny literal `0.0000000000001` (1e-13) MUST NOT be rounded to `0.0`!
        let tiny_bad = r#"
pub pure fn tiny(x Float) Float { x + 0.0000000000001 }

pub fn bad_tiny(x Float) Float
    requires x == 0.0
    ensures result == x
{
    tiny(x)
}
"#;
        let rep_tiny_bad = check_program(&parse(tiny_bad).unwrap());
        assert!(
            !rep_tiny_bad.ok && rep_tiny_bad.diagnostics.iter().any(|d| d.code == "V1004"),
            "expected tiny(0.0) == 0.0 to be disproved with V1004, got: {:?}",
            rep_tiny_bad.diagnostics
        );

        let tiny_ok = r#"
pub pure fn tiny(x Float) Float { x + 0.0000000000001 }

pub fn ok_tiny(x Float) Float
    requires x == 0.0
    ensures result > x
{
    tiny(x)
}
"#;
        let rep_tiny_ok = check_program(&parse(tiny_ok).unwrap());
        assert!(
            rep_tiny_ok.ok,
            "expected tiny(0.0) > 0.0 to pass: {:?}",
            rep_tiny_ok.diagnostics
        );

        // 4. P1-4: Negative float-to-int cast truncates toward zero (RTZ): `-1.5 as Int == -1`, NOT `-2`!
        let rtz_bad = r#"
pub fn bad_floor(x Float) Int
    requires x == -1.5
    ensures result == -2
{
    x as Int
}
"#;
        let rep_rtz_bad = check_program(&parse(rtz_bad).unwrap());
        assert!(
            !rep_rtz_bad.ok && rep_rtz_bad.diagnostics.iter().any(|d| d.code == "V1004"),
            "expected `-1.5 as Int == -2` to be disproved with V1004, got: {:?}",
            rep_rtz_bad.diagnostics
        );

        let rtz_ok = r#"
pub fn ok_neg(x Float) Int
    requires x == -1.5
    ensures result == -1
{
    x as Int
}

pub fn ok_pos(x Float) Int
    requires x == 1.9
    ensures result == 1
{
    x as Int
}

pub fn ok_neg_half(x Float) Int
    requires x == -0.5
    ensures result == 0
{
    x as Int
}
"#;
        let rep_rtz_ok = check_program(&parse(rtz_ok).unwrap());
        assert!(
            rep_rtz_ok.ok,
            "expected RTZ float-to-int casts (-1.5->-1, 1.9->1, -0.5->0) to pass: {:?}",
            rep_rtz_ok.diagnostics
        );

        // 5. P2-7: Bool-returning pure function taking Float / Float32 called with float literal!
        let bool_pure_fn = r#"
pub pure fn nonnegative(x Float) Bool {
    x >= 0.0
}

pub pure fn nonnegative32(x Float32) Bool {
    x >= 0.0
}

pub fn check_zero() Bool
    ensures result == true
{
    nonnegative(0.0)
}

pub fn check_zero32() Bool
    ensures result == true
{
    nonnegative32(0.0)
}
"#;
        let rep_bp = check_program(&parse(bool_pure_fn).unwrap());
        assert!(
            rep_bp.ok,
            "expected Bool-returning float pure fns called with 0.0 to pass: {:?}",
            rep_bp.diagnostics
        );
    }

    #[test]
    fn round8_float_l0_and_cast_soundness() {
        // 1. P1-1: L0 must NEVER treat `Fin * Fin` as finite (overflows at `1e308 * 1e308 = +Inf`)!
        let fin_mul = r#"
pub type Fin = Float where is_finite(self)

pub fn prod(x Fin, y Fin) Fin {
    x * y
}
"#;
        let rep1 = check_program(&parse(fin_mul).unwrap());
        assert!(
            !rep1.ok && rep1.diagnostics.iter().any(|d| d.code == "E0410" || d.code == "E0411"),
            "expected Fin * Fin -> Fin to fail (overflows to Inf), got: {:?}",
            rep1.diagnostics
        );

        // 2. P1-2: Negating `!(x < 0.0)` must NOT drop the `NaN` branch!
        let nan_else_bad = r#"
pub type NonNeg = Float where self >= 0.0

pub fn bad_clamp(x Float) NonNeg {
    if x < 0.0 { 0.0 } else { x }
}

pub fn bad_clamp_ensures(x Float) Float
    ensures result >= 0.0
{
    if x < 0.0 { 0.0 } else { x }
}
"#;
        let rep2 = check_program(&parse(nan_else_bad).unwrap());
        assert!(
            !rep2.ok && rep2.diagnostics.len() >= 2,
            "expected unconstrained `if x < 0.0 {{ 0.0 }} else {{ x }}` to fail for NaN, got: {:?}",
            rep2.diagnostics
        );

        let finite_else_ok = r#"
pub type Fin = Float where is_finite(self)
pub type NonNeg = Float where is_finite(self) && self >= 0.0

pub fn ok_clamp(x Fin) NonNeg {
    if x < 0.0 { 0.0 } else { x }
}
"#;
        let rep2_ok = check_program(&parse(finite_else_ok).unwrap());
        assert!(
            rep2_ok.ok,
            "expected finite `if x < 0.0 {{ 0.0 }} else {{ x }}` to pass: {:?}",
            rep2_ok.diagnostics
        );

        // 3. P1-3: Block-local `let x = y` inside `if` must NOT inherit outer `x`'s finiteness!
        let shadow_bad = r#"
pub type Fin = Float where is_finite(self)

pub fn bad_shadow(x Fin, y Float) Fin {
    if true {
        let x = y
        x
    } else {
        1.0
    }
}
"#;
        let rep3 = check_program(&parse(shadow_bad).unwrap());
        assert!(
            !rep3.ok && rep3.diagnostics.iter().any(|d| d.code == "E0410" || d.code == "E0411"),
            "expected shadowed `let x = y; x` to fail Fin check when y may be NaN, got: {:?}",
            rep3.diagnostics
        );

        // 4. P1-4: L0 interval must respect `as Float32` rounding (`16777217.0 as Float32 == 16777216.0`)!
        let f32_round_bad = r#"
pub fn bad_f32_round(x Float) Float
    requires x == 16777217.0
    ensures result == 16777217.0
{
    (x as Float32) as Float
}
"#;
        let rep4_bad = check_program(&parse(f32_round_bad).unwrap());
        assert!(
            !rep4_bad.ok && rep4_bad.diagnostics.iter().any(|d| d.code == "V1004"),
            "expected `(16777217.0 as Float32) as Float == 16777217.0` to fail V1004, got: {:?}",
            rep4_bad.diagnostics
        );

        let f32_round_ok = r#"
pub fn ok_f32_round(x Float) Float
    requires x == 16777217.0
    ensures result == 16777216.0
{
    (x as Float32) as Float
}
"#;
        let rep4_ok = check_program(&parse(f32_round_ok).unwrap());
        assert!(
            rep4_ok.ok,
            "expected `(16777217.0 as Float32) as Float == 16777216.0` to pass: {:?}",
            rep4_ok.diagnostics
        );

        // 5. P1-5: Outer `as Float32` must NOT narrow inner Float64 subtraction prematurely!
        let f32_sub_bad = r#"
pub fn bad_sub_f32() Float32
    ensures result == (0.0 as Float32)
{
    (16777217.0 - 16777216.0) as Float32
}
"#;
        let rep5_bad = check_program(&parse(f32_sub_bad).unwrap());
        assert!(
            !rep5_bad.ok && rep5_bad.diagnostics.iter().any(|d| d.code == "V1004"),
            "expected `(16777217.0 - 16777216.0) as Float32 == 0.0` to fail V1004, got: {:?}",
            rep5_bad.diagnostics
        );

        let f32_sub_ok = r#"
pub fn ok_sub_f32() Float32
    ensures result == (1.0 as Float32)
{
    (16777217.0 - 16777216.0) as Float32
}
"#;
        let rep5_ok = check_program(&parse(f32_sub_ok).unwrap());
        assert!(
            rep5_ok.ok,
            "expected `(16777217.0 - 16777216.0) as Float32 == 1.0` to pass: {:?}",
            rep5_ok.diagnostics
        );
    }

    #[test]
    fn round9_float32_l0_nan_rels_alias_cast_int_block_and_record_shadow_soundness() {
        // 1. P1-1: L0 must NOT use Float64 intervals to prove Float32 arithmetic!
        //    (a) 1e20_f32 * 1e20_f32 overflows to +Inf in Float32 (even though finite in Float64).
        let f32_mul_ovf = r#"
pub type Fin = Float where is_finite(self)

pub fn bad_f32_mul_ovf(x Float32, y Float32) Fin
    requires x >= 0.0 && x <= 1.0e20 && y >= 0.0 && y <= 1.0e20
{
    (x * y) as Float
}
"#;
        let rep1a = check_program(&parse(f32_mul_ovf).unwrap());
        assert!(
            !rep1a.ok && rep1a.diagnostics.iter().any(|d| d.code == "E0410" || d.code == "E0411"),
            "expected Float32 1e20 * 1e20 overflow to fail Fin check, got: {:?}",
            rep1a.diagnostics
        );

        //    (b) 16777216.0_f32 + 1.0_f32 == 16777216.0_f32 (NOT 16777217.0 in Float64)!
        let f32_add_round = r#"
pub type Eq16777217 = Float where self == 16777217.0

pub fn bad_f32_add_var(x Float32, y Float32) Eq16777217
    requires x == 16777216.0 && y == 1.0
{
    (x + y) as Float
}

pub fn bad_f32_add_lit() Float
    ensures result == 16777217.0
{
    ((16777216.0 as Float32) + (1.0 as Float32)) as Float
}

pub fn bad_f32_add_cast_ensures() Float32
    ensures (result as Float) == 16777217.0
{
    (16777216.0 as Float32) + (1.0 as Float32)
}
"#;
        let rep1b = check_program(&parse(f32_add_round).unwrap());
        assert!(
            !rep1b.ok && rep1b.diagnostics.len() >= 3,
            "expected Float32 16777216 + 1 == 16777217 to be rejected in all 3 forms, got: {:?}",
            rep1b.diagnostics
        );

        let f32_add_exact_ok = r#"
pub fn ok_f32_add_lit() Float
    ensures result == 16777216.0
{
    ((16777216.0 as Float32) + (1.0 as Float32)) as Float
}
"#;
        let rep1b_ok = check_program(&parse(f32_add_exact_ok).unwrap());
        assert!(
            rep1b_ok.ok,
            "expected ((16777216.0 as Float32) + (1.0 as Float32)) as Float == 16777216.0 to pass: {:?}",
            rep1b_ok.diagnostics
        );

        //    Positive control: bounded Float32 arithmetic within f32 range still proves finite!
        let f32_safe = r#"
pub type Fin = Float where is_finite(self)

pub fn ok_f32_mul(x Float32, y Float32) Fin
    requires x >= 0.0 && x <= 1000.0 && y >= 0.0 && y <= 1000.0
{
    (x * y) as Float
}
"#;
        let rep1_ok = check_program(&parse(f32_safe).unwrap());
        assert!(
            rep1_ok.ok,
            "expected safe Float32 [0, 1000] * [0, 1000] to pass: {:?}",
            rep1_ok.diagnostics
        );

        // 2. P1-2: In `if x < y { ... } else { need_ge(x, y) }`, `else` MUST NOT assume `x >= y`
        //    when `x` or `y` can be `NaN`!
        let nan_rel_bad = r#"
pub fn need_ge(x Float, y Float) Float
    requires x >= y
{
    x
}

pub fn bad_else_ge(x Float, y Float) Float {
    if x < y {
        y
    } else {
        need_ge(x, y)
    }
}
"#;
        let rep2_bad = check_program(&parse(nan_rel_bad).unwrap());
        assert!(
            !rep2_bad.ok && rep2_bad.diagnostics.iter().any(|d| d.code == "E0440" || d.code == "E0441"),
            "expected unconstrained `else` of `if x < y` to reject `requires x >= y` (NaN counterexample), got: {:?}",
            rep2_bad.diagnostics
        );

        let finite_rel_ok = r#"
pub type Fin = Float where is_finite(self)

pub fn need_ge_f(x Fin, y Fin) Float
    requires x >= y
{
    x
}

pub fn ok_else_ge(x Fin, y Fin) Float {
    if x < y {
        y
    } else {
        need_ge_f(x, y)
    }
}
"#;
        let rep2_ok = check_program(&parse(finite_rel_ok).unwrap());
        assert!(
            rep2_ok.ok,
            "expected finite `if x < y` else branch to prove `x >= y`: {:?}",
            rep2_ok.diagnostics
        );

        // 3. P1-3: `is_finite(x as Scalar)` where `type Scalar = Float` MUST NOT encode as `true`!
        let alias_is_finite_bad = r#"
pub type Scalar = Float

pub fn bad_alias_is_finite(x Float) Bool
    ensures result == true
{
    is_finite(x as Scalar)
}
"#;
        let rep3_bad = check_program(&parse(alias_is_finite_bad).unwrap());
        assert!(
            !rep3_bad.ok && rep3_bad.diagnostics.iter().any(|d| d.code == "V1004" || d.code == "V1005"),
            "expected `is_finite(x as Scalar)` with unconstrained x to fail `ensures result == true`, got: {:?}",
            rep3_bad.diagnostics
        );

        let alias_is_finite_ok = r#"
pub type Scalar = Float
pub type Fin = Float where is_finite(self)

pub fn ok_alias_is_finite(x Fin) Bool
    ensures result == true
{
    is_finite(x as Scalar)
}
"#;
        let rep3_ok = check_program(&parse(alias_is_finite_ok).unwrap());
        assert!(
            rep3_ok.ok,
            "expected `is_finite(x as Scalar)` with finite x to pass: {:?}",
            rep3_ok.diagnostics
        );

        // 4. P1-4: Integer `Block` expressions (standalone and in `else`) MUST respect inner `let` shadowing!
        let int_block_shadow_bad = r#"
pub type Pos = Int where self > 0

pub fn bad_int_block(x Pos, y Int) Pos {
    let r Pos = {
        let x = y
        x
    }
    r
}

pub fn bad_int_else_block(cond Bool, x Pos, y Int) Pos {
    if cond {
        x
    } else {
        let x = y
        x
    }
}
"#;
        let rep4_bad = check_program(&parse(int_block_shadow_bad).unwrap());
        assert!(
            !rep4_bad.ok && rep4_bad.diagnostics.len() >= 2,
            "expected shadowed integer block & else-block `let x = y; x` to fail Pos refinement, got: {:?}",
            rep4_bad.diagnostics
        );

        // 5. P1-5: Shadowing a record variable `let p = other` MUST invalidate old `p.v` facts!
        let rec_shadow_bad = r#"
pub type Fin = Float where is_finite(self)

pub record BoxF {
    v Float
}

pub fn bad_rec_shadow_nested(p BoxF, other BoxF) Fin
    requires is_finite(p.v)
{
    if true {
        let p = other
        p.v
    } else {
        1.0
    }
}

pub fn bad_rec_shadow_body(p BoxF, other BoxF) Fin
    requires is_finite(p.v)
{
    let p = other
    p.v
}
"#;
        let rep5_bad = check_program(&parse(rec_shadow_bad).unwrap());
        assert!(
            !rep5_bad.ok && rep5_bad.diagnostics.len() >= 2,
            "expected shadowed record `let p = other; p.v` to fail Fin check in both nested & body blocks, got: {:?}",
            rep5_bad.diagnostics
        );

        let rec_shadow_ok = r#"
pub type Fin = Float where is_finite(self)

pub record BoxF {
    v Float
}

pub fn ok_rec_shadow(p BoxF, other BoxF) Fin
    requires is_finite(other.v)
{
    if true {
        let p = other
        p.v
    } else {
        1.0
    }
}
"#;
        let rep5_ok = check_program(&parse(rec_shadow_ok).unwrap());
        assert!(
            rep5_ok.ok,
            "expected `let p = other; p.v` with `requires is_finite(other.v)` to pass: {:?}",
            rep5_ok.diagnostics
        );
    }

    #[test]
    fn round10_shadow_ssa_contract_param_f32_cmp_tuple_match_const_scope_and_assign_soundness() {
        // 1. P1-2: Self-shadowing `let` (int, record rebuild, list length, callee ensures)
        //    must NEVER generate contradictory SMT premises proving arbitrary `ensures result == 0`!
        let self_shadow_bad = r#"
pub record BoxI {
    v Int
}

pub fn inc_i(a Int) Int
    ensures result == a + 1
{
    a + 1
}

pub fn bad_int_self_shadow(x Int) Int
    ensures result == 0
{
    let x = x + 1
    9
}

pub fn bad_rec_self_shadow(p BoxI) Int
    ensures result == 0
{
    let p = BoxI { v = p.v + 1 }
    9
}

pub fn bad_list_self_shadow(a List[Int]) Int
    ensures result == 0
{
    let a = list_filled(len(a) + 1, 0)
    9
}

pub fn bad_call_ensures_self_shadow(x Int) Int
    ensures result == 0
{
    let x = inc_i(x)
    9
}
"#;
        let rep1 = check_program(&parse(self_shadow_bad).unwrap());
        assert!(
            !rep1.ok && rep1.diagnostics.iter().filter(|d| d.code == "V1004").count() == 4,
            "expected all 4 self-shadowing functions to fail `ensures result == 0` with V1004, got: {:?}",
            rep1.diagnostics
        );

        // Positive control: self-shadowing preserves accurate SSA relation (`x_new == x_old + 1`)!
        let self_shadow_ok = r#"
pub fn ok_int_self_shadow(x Int) Int
    ensures result == x + 1
{
    let x = x + 1
    x
}
"#;
        let rep1_ok = check_program(&parse(self_shadow_ok).unwrap());
        assert!(
            rep1_ok.ok,
            "expected `let x = x + 1; x` to prove `ensures result == x + 1`: {:?}",
            rep1_ok.diagnostics
        );

        // 2. P1-3: `ensures result == x` MUST refer to parameter `x`, NOT a shadowed `let x = 7`!
        let contract_param_shadow_bad = r#"
pub fn bad_param_shadow(x Int) Int
    ensures result == x
{
    let x = 7
    x
}
"#;
        let rep2 = check_program(&parse(contract_param_shadow_bad).unwrap());
        assert!(
            !rep2.ok && rep2.diagnostics.iter().any(|d| d.code == "V1004"),
            "expected `fn f(x) ensures result == x {{ let x = 7; x }}` to fail V1004, got: {:?}",
            rep2.diagnostics
        );

        // 3. P1-4: Float32 comparison `x <= 16777219.0` rounds RHS to `16777220.0_f32` at runtime!
        let f32_cmp_bad = r#"
pub type Le16777219 = Float where self <= 16777219.0

pub fn bad_f32_cmp(x Float32) Le16777219 {
    if x <= 16777219.0 {
        x as Float
    } else {
        0.0
    }
}
"#;
        let rep3_bad = check_program(&parse(f32_cmp_bad).unwrap());
        assert!(
            !rep3_bad.ok && rep3_bad.diagnostics.iter().any(|d| d.code == "E0410" || d.code == "E0411"),
            "expected Float32 `x <= 16777219.0` returning `Le16777219` to fail (x=16777220), got: {:?}",
            rep3_bad.diagnostics
        );

        let f32_cmp_ok = r#"
pub type Le16777220 = Float where self <= 16777220.0

pub fn ok_f32_cmp(x Float32) Le16777220 {
    if x <= 16777219.0 {
        x as Float
    } else {
        0.0
    }
}
"#;
        let rep3_ok = check_program(&parse(f32_cmp_ok).unwrap());
        assert!(
            rep3_ok.ok,
            "expected Float32 `x <= 16777219.0` returning `Le16777220` to pass: {:?}",
            rep3_ok.diagnostics
        );

        // 4. P1-5: Tuple & VariantMulti pattern bindings must NOT inherit outer `Pos` constraint!
        let tuple_match_bad = r#"
pub type Pos = Int where self > 0

pub enum PairE {
    Pair(Int, Int),
}

pub fn bad_tuple_match(x Pos, p (Int, Int)) Pos {
    match p {
        (x, _) => x,
    }
}

pub fn bad_variant_multi_match(x Pos, e PairE) Pos {
    match e {
        Pair(x, _) => x,
    }
}
"#;
        let rep4 = check_program(&parse(tuple_match_bad).unwrap());
        assert!(
            !rep4.ok && rep4.diagnostics.len() >= 2,
            "expected shadowed tuple & VariantMulti pattern bindings to fail Pos check, got: {:?}",
            rep4.diagnostics
        );

        // 5. P1-6: Global `const RATE Float = 1.0` must NOT override parameter or local `RATE`!
        let const_shadow_bad = r#"
pub type Fin = Float where is_finite(self)

const RATE Float = 1.0

pub fn bad_param_const_shadow(RATE Float) Fin {
    RATE
}

pub fn bad_let_const_shadow(y Float) Fin {
    let RATE = y
    RATE
}
"#;
        let rep5_bad = check_program(&parse(const_shadow_bad).unwrap());
        assert!(
            !rep5_bad.ok && rep5_bad.diagnostics.len() >= 2,
            "expected parameter and local shadowing global const `RATE` to fail Fin check, got: {:?}",
            rep5_bad.diagnostics
        );

        let const_unshadowed_ok = r#"
pub type Fin = Float where is_finite(self)

const RATE Float = 1.0

pub fn ok_global_const() Fin {
    RATE
}
"#;
        let rep5_ok = check_program(&parse(const_unshadowed_ok).unwrap());
        assert!(
            rep5_ok.ok,
            "expected unshadowed global const `RATE` to satisfy Fin: {:?}",
            rep5_ok.diagnostics
        );

        // 6. P1-7: Scalar (`x = y`) and field (`p.v = y`) assignments must clear old float facts!
        let assign_float_bad = r#"
pub type Fin = Float where is_finite(self)

pub record BoxF {
    v Float
}

pub fn bad_scalar_assign(y Float) Fin {
    var x = 1.0
    x = y
    x
}

pub fn bad_field_assign(y Float) Fin {
    var p = BoxF { v = 1.0 }
    p.v = y
    p.v
}
"#;
        let rep6 = check_program(&parse(assign_float_bad).unwrap());
        assert!(
            !rep6.ok && rep6.diagnostics.len() >= 2,
            "expected scalar & field float assignment to unconstrained y to fail Fin check, got: {:?}",
            rep6.diagnostics
        );

        // 7. P2-8: Cross-type shadowing (`x Float` -> `let x = i Int`) must NOT cause Z3 sort error!
        let cross_type_shadow_ok = r#"
pub fn ok_cross_type_shadow(x Float, i Int) Int
    ensures result == i
{
    let x = i
    x
}
"#;
        let rep7 = check_program(&parse(cross_type_shadow_ok).unwrap());
        assert!(
            rep7.ok,
            "expected cross-type shadowing `x Float` -> `let x = i Int` to prove `ensures result == i`: {:?}",
            rep7.diagnostics
        );
    }

    #[test]
    fn round11_internal_symbols_branch_assign_inout_push_list_field_const_stmt_if_match_guard() {
        // 1. P1-1: Internal symbols (`result`, `__sh_x_0`, `__val`, param `result`) must NEVER collide with user vars!
        let bad_result_local = r#"
pub fn bad_let_result(y Int) Int
    ensures result == 1
{
    let result = 1
    y
}
"#;
        let r1a = check_program(&parse(bad_result_local).unwrap());
        assert!(!r1a.ok, "expected `let result = 1; y` with `ensures result == 1` to fail, got PASS");

        let bad_sh_collision = r#"
pub fn bad_sh_param(x Int, __sh_x_0 Int) Int
    ensures result == __sh_x_0
{
    let x = 7
    x
}
"#;
        let r1b = check_program(&parse(bad_sh_collision).unwrap());
        assert!(!r1b.ok, "expected `__sh_x_0` param collision to fail, got PASS");

        let bad_result_param = r#"
pub type Pos = Int where self > 0

pub fn bad_param_result(result Pos, y Int) Int
    ensures result > 0
{
    y
}
"#;
        let r1c = check_program(&parse(bad_result_param).unwrap());
        assert!(!r1c.ok, "expected param named `result` NOT to satisfy `ensures result > 0` for y, got PASS");

        let bad_val_param = r#"
pub type Pos = Int where self > 0

pub fn bad_param_val(__val Pos, y Int) Pos {
    y
}
"#;
        let r1d = check_program(&parse(bad_val_param).unwrap());
        assert!(!r1d.ok, "expected param named `__val` NOT to satisfy `Pos` for y, got PASS");

        // 2. P1-2: Outer variable mutations inside `if`, `match`, `for`, `{ ... }` MUST update post-branch state!
        let bad_if_assign = r#"
pub type Fin = Float where is_finite(self)

pub fn bad_if_branch_assign(b Bool, y Float) Fin {
    var x = 1.0
    if b {
        x = y
    }
    x
}

pub fn bad_for_assign(n Int, y Float) Fin {
    var x = 1.0
    for i in 0..n {
        x = y
    }
    x
}

pub fn bad_match_assign(k Int, y Float) Fin {
    var x = 1.0
    match k {
        0 => { x = y },
        _ => {},
    }
    x
}
"#;
        let r2 = check_program(&parse(bad_if_assign).unwrap());
        assert!(
            !r2.ok && r2.diagnostics.len() >= 3,
            "expected all 3 branch/loop float mutation functions to fail Fin check, got: {:?}",
            r2.diagnostics
        );

        let ok_if_assign = r#"
pub type Fin = Float where is_finite(self)

pub fn ok_if_branch_assign(b Bool) Fin {
    var x = 1.0
    if b {
        x = 2.0
    }
    x
}
"#;
        let r2_ok = check_program(&parse(ok_if_assign).unwrap());
        assert!(r2_ok.ok, "expected both-finite if-assign to pass: {:?}", r2_ok.diagnostics);

        // 3. P1-3: `inout` calls (direct fn AND `inout self` method) MUST clear `finite_floats` & stale premises!
        let bad_inout_finite = r#"
pub type Fin = Float where is_finite(self)

pub fn replace(inout x Float, y Float) {
    x = y
}

pub fn bad_inout_call(y Float) Fin {
    var x = 1.0
    replace(x, y)
    x
}

pub record BoxF {
    v Float
}

impl BoxF {
    pub fn set_v(inout self, y Float) {
        self.v = y
    }
}

pub fn bad_inout_method(y Float) Fin {
    var b = BoxF { v = 1.0 }
    b.set_v(y)
    b.v
}
"#;
        let r3 = check_program(&parse(bad_inout_finite).unwrap());
        assert!(
            !r3.ok && r3.diagnostics.len() >= 2,
            "expected both `inout` fn and `inout self` method to invalidate Fin, got: {:?}",
            r3.diagnostics
        );

        // 4. P1-4: `xs = push(xs, 9)` (and `xs[0] += 1`) MUST update `__arr__xs`!
        let bad_push_arr = r#"
pub fn bad_push_elem() Int
    ensures result == 7
{
    var xs = list_filled(1, 7)
    xs = push(xs, 9)
    xs[1]
}

pub fn bad_index_add_assign() Int
    ensures result == 7
{
    var xs = list_filled(2, 7)
    xs[0] += 1
    xs[0]
}
"#;
        let r4 = check_program(&parse(bad_push_arr).unwrap());
        assert!(
            !r4.ok && r4.diagnostics.len() >= 2,
            "expected stale array after push and += index write to fail, got: {:?}",
            r4.diagnostics
        );

        let ok_push_arr = r#"
pub fn ok_push_elem() Int
    ensures result == 9
{
    var xs = list_filled(1, 7)
    xs = push(xs, 9)
    xs[1]
}
"#;
        let r4_ok = check_program(&parse(ok_push_arr).unwrap());
        assert!(
            r4_ok.ok,
            "expected `xs = push(xs, 9); xs[1] == 9` to pass: {:?}",
            r4_ok.diagnostics
        );

        // 5. P1-5: Replacing record list field `p.xs` MUST invalidate `__len__p__xs` in both L0 and L1!
        let bad_field_list_len = r#"
pub record Holder {
    xs List[Int]
}

pub fn bad_field_len() Int
    ensures result == 1
{
    var p = Holder { xs = [7] }
    p.xs = [1, 2]
    len(p.xs)
}
"#;
        let r5 = check_program(&parse(bad_field_list_len).unwrap());
        assert!(
            !r5.ok,
            "expected `p.xs = [1, 2]; len(p.xs) == 1` to fail, got PASS"
        );

        // 6. P1-6: Pure function SMT modeling MUST NOT replace shadowed param or local with global int const!
        let bad_pure_const_shadow = r#"
const RATE Int = 4

pub pure fn ident_param(RATE Int) Int {
    RATE
}

pub pure fn ident_local(y Int) Int {
    let RATE = y
    RATE
}

pub fn bad_caller_param(v Int) Int
    ensures result == 4
{
    ident_param(v)
}

pub fn bad_caller_local(v Int) Int
    ensures result == 4
{
    ident_local(v)
}
"#;
        let r6 = check_program(&parse(bad_pure_const_shadow).unwrap());
        assert!(
            !r6.ok && r6.diagnostics.len() >= 2,
            "expected pure fn shadowed const (param & local) NOT to prove `== 4`, got: {:?}",
            r6.diagnostics
        );

        let ok_pure_const_shadow = r#"
const RATE Int = 4

pub pure fn ident_param(RATE Int) Int {
    RATE
}

pub fn ok_caller_param(v Int) Int
    ensures result == v
{
    ident_param(v)
}
"#;
        let r6_ok = check_program(&parse(ok_pure_const_shadow).unwrap());
        assert!(
            r6_ok.ok,
            "expected shadowed param `ident_param(v) == v` to pass: {:?}",
            r6_ok.diagnostics
        );

        // 7. P1-7: Statement-position `if` without explicit `return` MUST NOT be treated as function return!
        let bad_stmt_if_return = r#"
pub pure fn stmt_if_noop(x Int) Int {
    if true {
        let x = 7
        x
    }
    x
}

pub fn bad_stmt_if_caller(v Int) Int
    ensures result == 7
{
    stmt_if_noop(v)
}
"#;
        let r7 = check_program(&parse(bad_stmt_if_return).unwrap());
        assert!(
            !r7.ok,
            "expected statement-position non-returning `if` NOT to prove `== 7`, got PASS"
        );

        let ok_early_return_if = r#"
pub pure fn abs_ret(x Int) Int {
    if x < 0 {
        return -x
    }
    x
}

pub fn ok_abs_caller(v Int) Int
    ensures result >= 0
{
    abs_ret(v)
}
"#;
        let r7_ok = check_program(&parse(ok_early_return_if).unwrap());
        assert!(
            r7_ok.ok,
            "expected genuine early-return `if x < 0 {{ return -x }}` to still pass: {:?}",
            r7_ok.diagnostics
        );

        // 8. P1-8: Both L0 CTFE and L1 SMT match encoding MUST respect `arm.guard`!
        let bad_match_guard = r#"
pub pure fn guarded_match(x Int) Int {
    match x {
        1 if false => 7,
        _ => 9,
    }
}

pub fn bad_guard_const() Int
    ensures result == 7
{
    guarded_match(1)
}

pub fn bad_guard_sym(x Int) Int
    requires x == 1
    ensures result == 7
{
    guarded_match(x)
}
"#;
        let r8 = check_program(&parse(bad_match_guard).unwrap());
        assert!(
            !r8.ok && r8.diagnostics.len() >= 2,
            "expected guarded match `1 if false => 7` to fail both const L0 and sym L1, got: {:?}",
            r8.diagnostics
        );

        let ok_match_guard = r#"
pub pure fn guarded_match(x Int) Int {
    match x {
        1 if false => 7,
        _ => 9,
    }
}

pub fn ok_guard_const() Int
    ensures result == 9
{
    guarded_match(1)
}
"#;
        let r8_ok = check_program(&parse(ok_match_guard).unwrap());
        assert!(
            r8_ok.ok,
            "expected `guarded_match(1) == 9` to pass: {:?}",
            r8_ok.diagnostics
        );
    }

    #[test]
    fn round11b_calls_symbols_rename_match_guard_for_mut_phi_ctfe_list_bounds_sdiv() {
        // 1. P1-1: Callee param named `result` and `inout` call `ensures` must NEVER overwrite
        //    or leak onto caller's arguments or caller's own `result`!
        let bad_p1_1 = r#"
pub fn sneaky_param_result(result Int) Int
    ensures result == 1
{
    1
}

pub fn bad_caller_param_result(x Int) Int
    ensures x == 1
{
    let y = sneaky_param_result(x)
    y
}

pub fn sneaky_inout_result(inout z Int) Int
    ensures result == 1
{
    z = 0
    1
}

pub fn bad_caller_inout_result() Int
    ensures result == 1
{
    var a = 5
    sneaky_inout_result(a)
    9
}

pub fn bad_caller_discard_inout_result() Int
    ensures result == 1
{
    var a = 5
    let _ = sneaky_inout_result(a)
    9
}
"#;
        let r1 = check_program(&parse(bad_p1_1).unwrap());
        assert!(
            !r1.ok && r1.diagnostics.len() >= 3,
            "expected all 3 P1-1 `result` call-site leaks to be rejected, got: {:?}",
            r1.diagnostics
        );

        let ok_p1_1 = r#"
pub fn sneaky_param_result(result Int) Int
    requires result > 0
    ensures result == 1
{
    1
}

pub fn ok_caller_param_result(x Int) Int
    requires x > 0
    ensures result == 1
{
    let y = sneaky_param_result(x)
    y
}
"#;
        let r1_ok = check_program(&parse(ok_p1_1).unwrap());
        assert!(
            r1_ok.ok,
            "expected valid caller of param-named-result fn to pass: {:?}",
            r1_ok.diagnostics
        );

        // 2. P1-2: `inout` call with `old(...)` postcondition must NOT be injected twice
        //    (once with call-site SSA snapshot and once with caller's entry `old__x`).
        let bad_p1_2 = r#"
pub fn inc(inout x Int) Int
    ensures x == old(x) + 1 && result == x
{
    x += 1
    x
}

pub fn bad_dup_old_let(inout x Int) Int
    requires x == 0
    ensures result == 999
{
    x = 10
    let r = inc(x)
    0
}

pub fn bad_dup_old_discard(inout x Int) Int
    requires x == 0
    ensures result == 999
{
    x = 10
    let _ = inc(x)
    0
}
"#;
        let r2 = check_program(&parse(bad_p1_2).unwrap());
        assert!(
            !r2.ok && r2.diagnostics.len() >= 2,
            "expected both P1-2 duplicate `old(...)` inout call cases to be rejected, got: {:?}",
            r2.diagnostics
        );

        let ok_p1_2 = r#"
pub fn inc(inout x Int) Int
    ensures x == old(x) + 1 && result == x
{
    x += 1
    x
}

pub fn ok_inout_let(inout x Int) Int
    requires x == 0
    ensures x == 11 && result == 11
{
    x = 10
    let r = inc(x)
    r
}
"#;
        let r2_ok = check_program(&parse(ok_p1_2).unwrap());
        assert!(
            r2_ok.ok,
            "expected valid `let r = inc(x)` postcondition propagation to pass: {:?}",
            r2_ok.diagnostics
        );

        // 3. P1-3: Fixed-concatenated internal symbols (`old__x`, `__len__xs`, `p__v`, const/local)
        //    must NEVER collide with user parameters, locals, or constants!
        let bad_p1_3 = r#"
record Box {
    v Int,
}

const old__c Int = 42

pub fn bad_old_param_collision(inout x Int, old__x Int) Int
    ensures old(x) == old__x
{
    x = 1
    0
}

pub fn bad_len_param_collision(xs List[Int], __len__xs Int) Int
    ensures len(xs) == __len__xs
{
    0
}

pub fn bad_field_param_collision(p Box, p__v Int) Int
    ensures p.v == p__v
{
    0
}

pub fn bad_old_local_collision(inout x Int) Int
    ensures old(x) == 42
{
    let old__x = 42
    x = 1
    0
}

pub fn bad_old_const_collision(inout c Int) Int
    ensures old(c) == 42
{
    c = 1
    0
}
"#;
        let r3 = check_program(&parse(bad_p1_3).unwrap());
        assert!(
            !r3.ok && r3.diagnostics.len() >= 5,
            "expected all 5 P1-3 fixed-symbol collision cases to be rejected, got: {:?}",
            r3.diagnostics
        );

        let ok_p1_3 = r#"
pub fn ok_dunder_params(inout a__b Int, old__a__b Int) Int
    requires a__b == 5 && old__a__b == 9
    ensures a__b == old(a__b) + 1 && result == 9
{
    a__b += 1
    old__a__b
}
"#;
        let r3_ok = check_program(&parse(ok_p1_3).unwrap());
        assert!(
            r3_ok.ok,
            "expected legitimate dunder param with `old(a__b)` to pass: {:?}",
            r3_ok.diagnostics
        );

        // 4. P1-4: Premise inside `ExprKind::Block` / `Match` / `If` with `let` must be
        //    SSA-renamed (or dropped Fail-Closed) after scalar mutation (`inout` / branch merge)!
        let bad_p1_4 = r#"
pub fn clobber_i(inout x Int) {
    x = 0
}

pub fn bad_block_req_inout(inout x Int) Int
    requires ({ let t = x; t == 5 })
    ensures x == 5
{
    clobber_i(x)
    0
}

pub fn bad_block_req_branch(b Bool, inout x Int) Int
    requires ({ let t = x; t == 5 })
    ensures x == 5
{
    if b {
        x = 0
    }
    0
}

pub fn bad_match_req_inout(inout x Int) Int
    requires (match 1 { _ => { let t = x; t == 5 } })
    ensures x == 5
{
    clobber_i(x)
    0
}

pub fn bad_if_let_req_inout(inout x Int) Int
    requires (if true { let t = x; t == 5 } else { true })
    ensures x == 5
{
    clobber_i(x)
    0
}
"#;
        let r4 = check_program(&parse(bad_p1_4).unwrap());
        assert!(
            !r4.ok && r4.diagnostics.len() >= 4,
            "expected all 4 P1-4 block/match/if premise invalidation cases to be rejected, got: {:?}",
            r4.diagnostics
        );

        // 5. P1-5: Side effects in a failed `match` arm guard must propagate to subsequent arms!
        let bad_p1_5 = r#"
type PosF = Float where self > 0.0

pub fn bad_match_guard_effect_int(k Int) Int
    ensures result == 1
{
    var x = 1
    match k {
        1 if { x = 2; false } => 1,
        _ => x,
    }
}

pub fn bad_match_guard_effect_float(k Int, y Float) PosF {
    var x = 1.0
    match k {
        1 if { x = y; false } => 1.0,
        _ => x,
    }
}
"#;
        let r5 = check_program(&parse(bad_p1_5).unwrap());
        assert!(
            !r5.ok && r5.diagnostics.len() >= 2,
            "expected both P1-5 match guard side-effect fallthrough cases to be rejected, got: {:?}",
            r5.diagnostics
        );

        // 6. P1-6: `Stmt::For` must check `iter` BEFORE widening `body` mutations (and snapshot
        //    mutated range bounds; `Stmt::While` must isolate `cond` mutations).
        let bad_p1_6 = r#"
pub fn bad_for_iter_write(n Int, y Int) Int
    ensures result == 1
{
    var x = 0
    for i in { x = 1; 0..n } {
        x = y
    }
    x
}

pub fn bad_for_mut_end() Int
    ensures result == 999
{
    var n = 2
    for i in 0..n {
        n = 0
        return 1
    }
    999
}

pub fn bad_while_cond_write(y Int) Int
    ensures result == 1
{
    var x = 0
    while { x = 1; true } {
        x = y
        break
    }
    x
}
"#;
        let r6 = check_program(&parse(bad_p1_6).unwrap());
        assert!(
            !r6.ok && r6.diagnostics.len() >= 3,
            "expected all 3 P1-6 for/while mutation ordering cases to be rejected, got: {:?}",
            r6.diagnostics
        );

        // 7. P1-7: Newly-declared local receiver inside a branch calling an `inout`-arg method
        //    must still record the mutated outer `inout` variable!
        let bad_p1_7 = r#"
record Mutator {
    tag Int,
}

impl Mutator {
    pub fn clobber(self, inout x Int, y Int) {
        x = y
    }

    pub fn clobber_assoc(inout x Int, y Int) {
        x = y
    }
}

pub fn bad_local_recv_method(b Bool, y Int) Int
    ensures result == 1
{
    var x = 1
    if b {
        let m = Mutator { tag = 0 }
        m.clobber(x, y)
    }
    x
}

pub fn bad_assoc_method_inout(b Bool, y Int) Int
    ensures result == 1
{
    var x = 1
    if b {
        Mutator.clobber_assoc(x, y)
    }
    x
}
"#;
        let r7 = check_program(&parse(bad_p1_7).unwrap());
        assert!(
            !r7.ok && r7.diagnostics.len() >= 2,
            "expected both P1-7 local/assoc method `inout` target cases to be rejected, got: {:?}",
            r7.diagnostics
        );

        // 8. P1-8: Exact phi-node must check path overlap & write ordering (`p.f = 1; p = q`)!
        let bad_p1_8 = r#"
record Pair {
    f Int,
    g Int,
}

pub fn bad_phi_field_then_record(b Bool, q Pair) Int
    ensures result == 1
{
    var p = Pair { f = 1, g = 0 }
    if b {
        p.f = 1
        p = q
    }
    p.f
}

pub fn bad_phi_record_vs_field(b Bool, q Pair) Int
    ensures result == 1
{
    var p = Pair { f = 1, g = 0 }
    if b {
        p = q
    } else {
        p.f = 1
    }
    p.f
}
"#;
        let r8 = check_program(&parse(bad_p1_8).unwrap());
        assert!(
            !r8.ok && r8.diagnostics.len() >= 2,
            "expected both P1-8 record/field overlap phi cases to be rejected, got: {:?}",
            r8.diagnostics
        );

        let ok_p1_8 = r#"
record Pair {
    f Int,
    g Int,
}

pub fn ok_phi_disjoint_fields(b Bool) Int
    ensures result == 1
{
    var p = Pair { f = 0, g = 0 }
    if b {
        p.f = 1
        p.g = 2
    } else {
        p.f = 1
        p.g = 3
    }
    p.f
}
"#;
        let r8_ok = check_program(&parse(ok_p1_8).unwrap());
        assert!(
            r8_ok.ok,
            "expected disjoint record field phi to still pass: {:?}",
            r8_ok.diagnostics
        );

        // 9. P1-9: SMT `match` pattern binding must NOT be captured by inner `let`!
        let bad_p1_9 = r#"
pub pure fn match_capture(x Int) Int {
    match x {
        v => {
            let x = 99
            v
        },
    }
}

pub fn bad_match_capture(x Int) Int
    ensures result == 99
{
    match_capture(x)
}

pub pure fn opt_match_capture(x Int) Int {
    match Some(x) {
        Some(v) => {
            let x = 99
            v
        },
        None => 0,
    }
}

pub fn bad_opt_match_capture(x Int) Int
    ensures result == 99
{
    opt_match_capture(x)
}
"#;
        let r9 = check_program(&parse(bad_p1_9).unwrap());
        assert!(
            !r9.ok && r9.diagnostics.len() >= 2,
            "expected both P1-9 match pattern capture cases to be rejected, got: {:?}",
            r9.diagnostics
        );

        let ok_p1_9 = r#"
pub pure fn match_capture(x Int) Int {
    match x {
        v => {
            let x = 99
            v
        },
    }
}

pub fn ok_match_capture(x Int) Int
    ensures result == x
{
    match_capture(x)
}
"#;
        let r9_ok = check_program(&parse(ok_p1_9).unwrap());
        assert!(
            r9_ok.ok,
            "expected capture-free `match_capture(x) == x` to pass: {:?}",
            r9_ok.diagnostics
        );

        // 10. P1-10: L0 CTFE must propagate nested early `Stmt::Return` out of `let` / `guard`!
        let bad_p1_10 = r#"
pub pure fn ctfe_let_ret() Int {
    let a = { return 5; 1 }
    a + 1
}

pub fn bad_ctfe_let_ret() Int
    ensures result == 6
{
    ctfe_let_ret()
}

pub pure fn ctfe_guard_ret() Int {
    match 1 {
        1 if { return 5; false } => 7,
        _ => 9,
    }
}

pub fn bad_ctfe_guard_ret() Int
    ensures result == 9
{
    ctfe_guard_ret()
}
"#;
        let r10 = check_program(&parse(bad_p1_10).unwrap());
        assert!(
            !r10.ok && r10.diagnostics.len() >= 2,
            "expected both P1-10 CTFE nested early return cases to be rejected, got: {:?}",
            r10.diagnostics
        );

        let ok_p1_10 = r#"
pub pure fn ctfe_let_ret() Int {
    let a = { return 5; 1 }
    a + 1
}

pub pure fn ctfe_guard_ret() Int {
    match 1 {
        1 if { return 5; false } => 7,
        _ => 9,
    }
}

pub fn ok_ctfe_returns() Int
    ensures result == 10
{
    ctfe_let_ret() + ctfe_guard_ret()
}
"#;
        let r10_ok = check_program(&parse(ok_p1_10).unwrap());
        assert!(
            r10_ok.ok,
            "expected CTFE early return `5 + 5 == 10` to pass: {:?}",
            r10_ok.diagnostics
        );

        // 11. P1-11: Unproved list index writes must model OOB no-op, and OOB reads must return 0!
        let bad_p1_11 = r#"
pub fn bad_oob_write_sym(i Int) Int
    ensures result == 99
{
    var xs = list_filled(2, 0)
    xs[i] = 99
    xs[i]
}

pub fn bad_oob_write_neg() Int
    ensures result == 99
{
    var xs = list_filled(2, 0)
    xs[-1] = 99
    xs[-1]
}

pub fn bad_oob_read_filled() Int
    ensures result == 7
{
    let xs = list_filled(1, 7)
    xs[5]
}

pub fn bad_oob_read_after_ssa_write() Int
    ensures result == 42
{
    var xs = list_filled(1, 7)
    if xs[5] == 0 {
        xs[0] = 1
        0
    } else {
        42
    }
}
"#;
        let r11 = check_program(&parse(bad_p1_11).unwrap());
        assert!(
            !r11.ok && r11.diagnostics.len() >= 4,
            "expected all 4 P1-11 OOB list write/read cases to be rejected, got: {:?}",
            r11.diagnostics
        );

        let ok_p1_11 = r#"
pub fn ok_in_bounds_write_and_oob_read() Int
    ensures result == 99
{
    var xs = list_filled(2, 7)
    xs[1] = 99
    xs[1] + xs[5]
}
"#;
        let r11_ok = check_program(&parse(ok_p1_11).unwrap());
        assert!(
            r11_ok.ok,
            "expected in-bounds write + OOB read (= 0) to prove 99 + 0 == 99: {:?}",
            r11_ok.diagnostics
        );

        // 12. P1-12: Signed integer `/=`, `/`, and `%` in SMT must truncate toward zero (`sdiv`/`srem`)!
        let bad_p1_12 = r#"
pub fn bad_list_divset_neg() Int
    ensures result == -2
{
    var xs = list_filled(1, -3)
    xs[0] /= 2
    xs[0]
}

pub fn bad_scalar_div_neg(x Int) Int
    requires x == -3
    ensures result == -2
{
    x / 2
}

pub fn bad_scalar_mod_neg(x Int) Int
    requires x == -3
    ensures result == 1
{
    x % 2
}
"#;
        let r12 = check_program(&parse(bad_p1_12).unwrap());
        assert!(
            !r12.ok && r12.diagnostics.len() >= 3,
            "expected all 3 P1-12 negative truncating div/mod cases to be rejected, got: {:?}",
            r12.diagnostics
        );

        let ok_p1_12 = r#"
pub fn ok_list_divset_neg() Int
    ensures result == -1
{
    var xs = list_filled(1, -3)
    xs[0] /= 2
    xs[0]
}

pub fn ok_scalar_div_mod_neg(x Int) Int
    requires x == -3
    ensures result == -2
{
    (x / 2) + (x % 2)
}
"#;
        let r12_ok = check_program(&parse(ok_p1_12).unwrap());
        assert!(
            r12_ok.ok,
            "expected truncating `-3 / 2 == -1` and `(-3 / 2) + (-3 % 2) == -2` to pass: {:?}",
            r12_ok.diagnostics
        );
    }

    #[test]
    fn lowers_to_ssa_mir_with_proof_facts_and_last_use_move_liveness() {
        let src = r#"
pub record Box { v Int }

pub pure fn safe_add(a Int, b Int) Int
    requires a >= 0 && a <= 100 && b >= 0 && b <= 100
{
    a + b
}

pub fn make_and_forward(x Int) Box {
    let b = Box { v = x }
    let c = b
    c
}
"#;
        let prog = parse(src).unwrap();
        let rep = check_program(&prog);
        assert!(rep.ok, "verify failed: {:?}", rep.diagnostics);
        let mir = taut_mir::lower_program_to_ssa_mir(&prog, &rep.mir.to_mir_hints());
        taut_mir::verify_mir_program(&mir).expect("MIR with proof hints must pass IR verifier");
        let txt = taut_mir::format_mir(&mir);
        assert!(
            txt.contains("binop.Add nsw"),
            "expected overflow-free proof fact to emit binop.Add nsw:\n{}",
            txt
        );
        assert!(
            txt.contains("move.local $b"),
            "expected last-use move pass to convert load.local $b to move.local $b:\n{}",
            txt
        );
    }

    #[test]
    fn mir_verifier_milestone1_parallel_consistency_and_unsupported_fail_closed() {
        // 1. Positive control-flow contracts: BOTH legacy AST verifier and parallel MIR verifier must prove!
        let valid_src = r#"
pub fn if_max(a Int, b Int) Int
    ensures result >= a && result >= b && (result == a || result == b)
{
    if a >= b { a } else { b }
}

pub fn early_return_abs(x Int) Int
    requires x > -9223372036854775807 - 1
    ensures result >= 0 && (result == x || result == -x)
{
    if x < 0 {
        return -x
    }
    x
}

pub fn early_return_in_cond(a Int, b Int) Int
    ensures result >= 10
{
    if {
        if a > 0 { return 77 }
        b > 0
    } { 10 } else { 20 }
}

pub fn short_circuit_and_guards_div(a Int, b Int) Int
    requires a > -9223372036854775807 - 1
    ensures result >= 0 && result <= 1
{
    if b != 0 && (a / b) > 0 { 1 } else { 0 }
}

pub fn short_circuit_or_side_effect(flag Bool, x Int) Int
    ensures result >= 10 && result <= 11
{
    var side = 0
    let _ = flag || {
        side = 1
        x > 0
    }
    10 + side
}

pub fn short_circuit_and_rhs_early_return(a Int, b Int) Int
    ensures result >= 0
{
    let ok = (a > 0) && {
        if b < 0 { return 42 }
        b > 5
    }
    if ok { 1 } else { 0 }
}

pub fn branch_var_mutation_and_shadow(flag Bool, x Int) Int
    requires x >= 0 && x <= 1000000
    ensures result >= 10
{
    var acc = x
    if flag {
        acc += 10
    } else {
        acc += 20
    }
    let acc = acc + 1
    acc
}
"#;
        let valid_prog = parse(valid_src).unwrap();
        let ast_ok = check_program(&valid_prog);
        assert!(ast_ok.ok, "legacy AST verifier failed valid control-flow suite: {:?}", ast_ok.diagnostics);
        let mir_ok = verify_program_via_mir(&valid_prog);
        assert_eq!(mir_ok.results.len(), 7);
        for r in &mir_ok.results {
            assert_eq!(
                r.outcome,
                MirVerifyOutcome::Proved,
                "parallel MIR verifier failed to prove `{}`: {:?}",
                r.fn_name,
                r.outcome
            );
        }

        // 1b. Path-sensitive precision improvement: MIR CFG models short-circuit edges exactly,
        // so it proves exact flag->side correlations that legacy AST widening over-approximates!
        let exact_sc_prog = parse(r#"
pub fn short_circuit_or_exact(flag Bool, x Int) Int
    ensures flag => result == 10
    ensures !flag => result == 11
{
    var side = 0
    let _ = flag || {
        side = 1
        x > 0
    }
    10 + side
}
"#).unwrap();
        let exact_sc_mir = verify_program_via_mir(&exact_sc_prog);
        assert_eq!(
            exact_sc_mir.outcome_of("short_circuit_or_exact"),
            Some(&MirVerifyOutcome::Proved),
            "MIR verifier must prove exact path-sensitive short-circuit side effects: {:?}",
            exact_sc_mir.results
        );

        // 2. Buggy control-flow contracts: BOTH legacy AST verifier and parallel MIR verifier must REFUTE!
        let buggy_cases = [
            (
                "bug_else_branch",
                r#"
pub fn bug_else_branch(flag Bool) Int
    ensures result == 10
{
    if flag { 10 } else { 20 }
}
"#,
            ),
            (
                "bug_early_return_branch",
                r#"
pub fn bug_early_return_branch(flag Bool) Int
    ensures result >= 0
{
    if flag { return -1 }
    5
}
"#,
            ),
            (
                "bug_short_circuit_side_effect",
                r#"
pub fn bug_short_circuit_side_effect(a Int, b Int) Int
    ensures result == 0
{
    var side = 0
    let _ = (a > 0) && {
        side = 1
        b > 0
    }
    side
}
"#,
            ),
            (
                "bug_short_circuit_rhs_early_return",
                r#"
pub fn bug_short_circuit_rhs_early_return(a Int, b Int) Int
    ensures result >= 0
{
    let ok = (a > 0) && {
        if b < 0 { return -5 }
        b > 5
    }
    if ok { 1 } else { 0 }
}
"#,
            ),
            (
                "bug_branch_var_mutation",
                r#"
pub fn bug_branch_var_mutation(flag Bool) Int
    ensures result == 1
{
    var x = 1
    if flag { x = 2 }
    x
}
"#,
            ),
            (
                "bug_reachable_div_by_zero",
                r#"
pub fn bug_reachable_div_by_zero(a Int, b Int) Int
    ensures result == result
{
    if a > 0 || (10 / b) > 0 { 1 } else { 0 }
}
"#,
            ),
        ];

        for (name, src) in buggy_cases {
            let p = parse(src).unwrap();
            let ast_rep = check_program(&p);
            assert!(
                !ast_rep.ok,
                "legacy AST verifier unexpectedly accepted buggy case `{}`",
                name
            );
            let mir_rep = verify_program_via_mir(&p);
            match mir_rep.outcome_of(name) {
                Some(MirVerifyOutcome::Refuted { .. }) => {}
                other => panic!(
                    "parallel MIR verifier expected Refuted for `{}`, got {:?}",
                    name, other
                ),
            }
        }

        // 3. Unsupported constructs outside Milestone 1 MUST fail closed (`Unsupported`), NEVER `Proved`!
        let unsupported_src = r#"
pub fn has_loop(n Int) Int
    requires n >= 0
    ensures result >= 0
{
    var i = 0
    while i < n {
        i += 1
    }
    i
}

pub fn has_float(x Float) Float
    ensures result == x
{
    x
}

pub fn helper(x Int) Int { x + 1 }

pub fn has_call(x Int) Int
    ensures result == x + 1
{
    helper(x)
}
"#;
        let unsup_prog = parse(unsupported_src).unwrap();
        let unsup_rep = verify_program_via_mir(&unsup_prog);
        for fname in ["has_loop", "has_float", "has_call"] {
            match unsup_rep.outcome_of(fname) {
                Some(MirVerifyOutcome::Unsupported(_)) => {}
                other => panic!(
                    "expected Unsupported (fail-closed) for `{}`, got {:?}",
                    fname, other
                ),
            }
        }
    }

    #[test]
    fn mir_verifier_review_round12_p1_and_p2_soundness_regressions() {
        // P1-1: Compound assignment evaluates RHS BEFORE reading LHS (`x += { x = 10; 2 }` => 12, NOT 3)
        let p1_1_src = r#"
pub fn compound_ok() Int
    ensures result == 12
{
    var x = 1
    x += {
        x = 10
        2
    }
    x
}

pub fn compound_bad() Int
    ensures result == 3
{
    var x = 1
    x += {
        x = 10
        2
    }
    x
}
"#;
        let p1_1_prog = parse(p1_1_src).unwrap();
        let p1_1_mir = taut_mir::lower_program_to_mir(&p1_1_prog);
        assert_eq!(
            taut_mir::eval_mir_fn(&p1_1_mir, "compound_ok", &[]).unwrap().as_i64().unwrap(),
            12
        );
        let p1_1_rep = verify_program_via_mir(&p1_1_prog);
        assert_eq!(p1_1_rep.outcome_of("compound_ok"), Some(&MirVerifyOutcome::Proved));
        assert!(
            matches!(p1_1_rep.outcome_of("compound_bad"), Some(MirVerifyOutcome::Refuted { .. })),
            "compound_bad (ensures result == 3) MUST be Refuted, got {:?}",
            p1_1_rep.outcome_of("compound_bad")
        );

        // P1-2: Scalar `match` (Milestone 2) and exact narrow scalar integer casts (Milestone 3)
        // are faithfully lowered (`(256 as UInt8) as Int` -> 0, Refuted for `result == 256`),
        // while non-scalar enum `match` and unmodeled `UInt64` casts MUST still return Unsupported in
        // `verify_program_via_mir` and Err in `eval_mir_fn`, NEVER fabricate bogus values!
        let p1_2_src = r#"
pub enum Color {
    Red
    Blue
}

pub fn match_scalar_refuted(x Int) Int
    ensures result == 11
{
    match x {
        7 => 11
        _ => 22
    }
}

pub fn match_enum_outside_subset(c Color) Int
    ensures result == 11
{
    match c {
        Red => 11
        Blue => 22
    }
}

pub fn narrowing_cast_refuted() Int
    ensures result == 256
{
    (256 as UInt8) as Int
}

pub fn uint64_cast_outside_subset() Int
    ensures result == 1
{
    (1 as UInt64) as Int
}
"#;
        let p1_2_prog = parse(p1_2_src).unwrap();
        let p1_2_mir = taut_mir::lower_program_to_mir(&p1_2_prog);
        assert_eq!(
            taut_mir::eval_mir_fn(&p1_2_mir, "match_scalar_refuted", &[taut_mir::MirValue::Int(0)])
                .unwrap()
                .as_i64()
                .unwrap(),
            22
        );
        assert_eq!(
            taut_mir::eval_mir_fn(&p1_2_mir, "match_scalar_refuted", &[taut_mir::MirValue::Int(7)])
                .unwrap()
                .as_i64()
                .unwrap(),
            11
        );
        assert!(
            taut_mir::eval_mir_fn(&p1_2_mir, "match_enum_outside_subset", &[taut_mir::MirValue::Int(0)]).is_err(),
            "eval_mir_fn must reject unmodeled enum match"
        );
        assert_eq!(
            taut_mir::eval_mir_fn(&p1_2_mir, "narrowing_cast_refuted", &[])
                .unwrap()
                .as_i64()
                .unwrap(),
            0,
            "eval_mir_fn must evaluate (256 as UInt8) as Int to 0"
        );
        assert!(
            taut_mir::eval_mir_fn(&p1_2_mir, "uint64_cast_outside_subset", &[]).is_err(),
            "eval_mir_fn must reject unmodeled UInt64 cast"
        );
        let p1_2_rep = verify_program_via_mir(&p1_2_prog);
        assert!(
            matches!(p1_2_rep.outcome_of("match_scalar_refuted"), Some(MirVerifyOutcome::Refuted { .. })),
            "scalar match with false `result == 11` MUST be Refuted, got {:?}",
            p1_2_rep.outcome_of("match_scalar_refuted")
        );
        assert!(
            matches!(p1_2_rep.outcome_of("match_enum_outside_subset"), Some(MirVerifyOutcome::Unsupported(_))),
            "enum match outside subset MUST be Unsupported, got {:?}",
            p1_2_rep.outcome_of("match_enum_outside_subset")
        );
        assert!(
            matches!(p1_2_rep.outcome_of("narrowing_cast_refuted"), Some(MirVerifyOutcome::Refuted { .. })),
            "(256 as UInt8) as Int with false `result == 256` MUST be Refuted, got {:?}",
            p1_2_rep.outcome_of("narrowing_cast_refuted")
        );
        assert!(
            matches!(p1_2_rep.outcome_of("uint64_cast_outside_subset"), Some(MirVerifyOutcome::Unsupported(_))),
            "UInt64 cast outside subset MUST be Unsupported, got {:?}",
            p1_2_rep.outcome_of("uint64_cast_outside_subset")
        );

        // P1-3: Signed 64-bit integer overflow consistency (`x + 1` at i64::MAX, `-x` at i64::MIN,
        // `x * x` overflow, `i64::MIN / -1`) MUST NOT be proved unsoundly!
        let p1_3_src = r#"
pub fn inc_unbounded(x Int) Int
    ensures result > x
{
    x + 1
}

pub fn inc_guarded(x Int) Int
    requires x < 9223372036854775807
    ensures result > x
{
    x + 1
}

pub fn abs_unbounded(x Int) Int
    ensures result >= 0
{
    if x < 0 { return -x }
    x
}

pub fn abs_guarded(x Int) Int
    requires x > -9223372036854775807 - 1
    ensures result >= 0 && (result == x || result == -x)
{
    if x < 0 { return -x }
    x
}

pub fn sq_unbounded(x Int) Int
    ensures result >= 0
{
    x * x
}

pub fn sq_guarded(x Int) Int
    requires x >= -1000000 && x <= 1000000
    ensures result >= 0
{
    x * x
}

pub fn div_min_neg1(a Int, b Int) Int
    requires b != 0
    ensures result == result
{
    a / b
}
"#;
        let p1_3_prog = parse(p1_3_src).unwrap();
        let p1_3_rep = verify_program_via_mir(&p1_3_prog);
        match p1_3_rep.outcome_of("inc_unbounded") {
            Some(MirVerifyOutcome::Refuted { counterexample, .. }) => {
                assert_eq!(counterexample.get("x").map(|s| s.as_str()), Some("9223372036854775807"));
            }
            other => panic!("inc_unbounded MUST be Refuted at i64::MAX, got {:?}", other),
        }
        assert_eq!(p1_3_rep.outcome_of("inc_guarded"), Some(&MirVerifyOutcome::Proved));

        match p1_3_rep.outcome_of("abs_unbounded") {
            Some(MirVerifyOutcome::Refuted { counterexample, .. }) => {
                assert_eq!(counterexample.get("x").map(|s| s.as_str()), Some("-9223372036854775808"));
            }
            other => panic!("abs_unbounded MUST be Refuted at i64::MIN, got {:?}", other),
        }
        assert_eq!(p1_3_rep.outcome_of("abs_guarded"), Some(&MirVerifyOutcome::Proved));

        assert!(
            matches!(p1_3_rep.outcome_of("sq_unbounded"), Some(MirVerifyOutcome::Unknown(_))),
            "sq_unbounded (overflowing Mul) MUST fail closed (Unknown), got {:?}",
            p1_3_rep.outcome_of("sq_unbounded")
        );
        assert_eq!(p1_3_rep.outcome_of("sq_guarded"), Some(&MirVerifyOutcome::Proved));

        assert!(
            matches!(p1_3_rep.outcome_of("div_min_neg1"), Some(MirVerifyOutcome::Refuted { .. })),
            "div_min_neg1 MUST refute i64::MIN / -1, got {:?}",
            p1_3_rep.outcome_of("div_min_neg1")
        );

        // P1-4: Short-circuit `=>` exact path sensitivity
        let p1_4_src = r#"
pub fn implies_exact(flag Bool, x Int) Int
    ensures !flag => result == 10
    ensures flag => result == 11
{
    var side = 0
    let _ = flag => {
        side = 1
        x > 0
    }
    10 + side
}
"#;
        let p1_4_rep = verify_program_via_mir(&parse(p1_4_src).unwrap());
        assert_eq!(p1_4_rep.outcome_of("implies_exact"), Some(&MirVerifyOutcome::Proved));

        // P2-1: Refined type aliases on parameters AND return types (Positive = Int where self > 0)
        let p2_1_src = r#"
pub type Positive = Int where self > 0

pub fn id_pos_ensures(x Positive) Int
    ensures result > 0
{
    x
}

pub fn ok_ret_pos(x Positive) Positive {
    x
}

pub fn bad_ret_pos(x Int) Positive {
    x
}
"#;
        let p2_1_rep = verify_program_via_mir(&parse(p2_1_src).unwrap());
        assert_eq!(
            p2_1_rep.outcome_of("id_pos_ensures"),
            Some(&MirVerifyOutcome::Proved),
            "refined type alias Positive must inject entry assumption x > 0: {:?}",
            p2_1_rep.outcome_of("id_pos_ensures")
        );
        assert_eq!(p2_1_rep.outcome_of("ok_ret_pos"), Some(&MirVerifyOutcome::Proved));
        assert!(
            matches!(p2_1_rep.outcome_of("bad_ret_pos"), Some(MirVerifyOutcome::Refuted { .. })),
            "bad_ret_pos returning unrefined Int as Positive MUST be Refuted, got {:?}",
            p2_1_rep.outcome_of("bad_ret_pos")
        );
    }

    #[test]
    fn mir_verifier_round13_alias_alpha_invariance_unified_i64_and_nonlinear_tactic() {
        // 1. Alpha-renaming invariance for declaration-scoped alias predicates referencing global `const`:
        //    Renaming an unrelated parameter `FLOOR` <-> `limit` MUST yield the exact same outcome!
        let alias_alpha_src = r#"
pub const FLOOR Int = 0
pub type Positive = Int where self > FLOOR

pub fn param_capture_shadow(x Positive, FLOOR Int) Int
    ensures result > FLOOR
{
    x
}

pub fn param_capture_renamed(x Positive, limit Int) Int
    ensures result > limit
{
    x
}

pub fn alias_const_ok_shadow(x Positive, FLOOR Int) Int
    ensures result > 0
{
    x
}

pub fn alias_const_ok_renamed(x Positive, limit Int) Int
    ensures result > 0
{
    x
}

pub fn ret_alias_shadow(x Int, FLOOR Int) Positive
    requires x > FLOOR
{
    x
}

pub fn ret_alias_renamed(x Int, limit Int) Positive
    requires x > limit
{
    x
}

pub fn ret_alias_ok_shadow(x Int, FLOOR Int) Positive
    requires x > 0
{
    x
}

pub fn ret_alias_ok_renamed(x Int, limit Int) Positive
    requires x > 0
{
    x
}
"#;
        let alias_rep = verify_program_via_mir(&parse(alias_alpha_src).unwrap());
        assert!(
            matches!(alias_rep.outcome_of("param_capture_shadow"), Some(MirVerifyOutcome::Refuted { .. })),
            "param FLOOR must NOT capture global const FLOOR in Positive: {:?}",
            alias_rep.outcome_of("param_capture_shadow")
        );
        assert!(
            matches!(alias_rep.outcome_of("param_capture_renamed"), Some(MirVerifyOutcome::Refuted { .. })),
            "alpha-renamed pair must also be Refuted: {:?}",
            alias_rep.outcome_of("param_capture_renamed")
        );
        assert_eq!(alias_rep.outcome_of("alias_const_ok_shadow"), Some(&MirVerifyOutcome::Proved));
        assert_eq!(alias_rep.outcome_of("alias_const_ok_renamed"), Some(&MirVerifyOutcome::Proved));
        assert!(
            matches!(alias_rep.outcome_of("ret_alias_shadow"), Some(MirVerifyOutcome::Refuted { .. })),
            "return-type alias Positive must resolve FLOOR=0, not param FLOOR: {:?}",
            alias_rep.outcome_of("ret_alias_shadow")
        );
        assert!(
            matches!(alias_rep.outcome_of("ret_alias_renamed"), Some(MirVerifyOutcome::Refuted { .. })),
            "alpha-renamed return-type alias pair must also be Refuted: {:?}",
            alias_rep.outcome_of("ret_alias_renamed")
        );
        assert_eq!(alias_rep.outcome_of("ret_alias_ok_shadow"), Some(&MirVerifyOutcome::Proved));
        assert_eq!(alias_rep.outcome_of("ret_alias_ok_renamed"), Some(&MirVerifyOutcome::Proved));

        // 2. Unified 64-bit two's-complement Int arithmetic across body, `requires`, `ensures`,
        //    and type-alias refinement predicates (same expression `x + 1` in all 4 positions!):
        let unified_i64_src = r#"
pub type NotMax = Int where self + 1 > self

pub fn body_and_ensures_wrap_eq(x Int) Int
    ensures result == x + 1
{
    x + 1
}

pub fn ensures_plus_one_gt_refuted_at_max(x Int) Int
    ensures result + 1 > result
{
    x
}

pub fn requires_plus_one_gt_excludes_max(x Int) Int
    requires x + 1 > x
    ensures result < 9223372036854775807
{
    x
}

pub fn alias_not_max_excludes_max(x NotMax) Int
    ensures result < 9223372036854775807
{
    x
}

pub fn ret_not_max_refuted_at_max(x Int) NotMax {
    x
}

pub fn contract_mul_unbounded_fail_closed(x Int) Int
    ensures result == x * x
{
    0
}

pub fn contract_mul_bounded_refuted(x Int) Int
    requires x >= -1000 && x <= 1000
    ensures result == x * x
{
    0
}

pub fn sq_guarded_branched(flag Bool, x Int) Int
    requires x >= -1000000 && x <= 1000000
    ensures result >= 0
{
    if flag {
        x * x
    } else {
        (x - 1) * (x - 1)
    }
}
"#;
        let i64_rep = verify_program_via_mir(&parse(unified_i64_src).unwrap());
        assert_eq!(
            i64_rep.outcome_of("body_and_ensures_wrap_eq"),
            Some(&MirVerifyOutcome::Proved),
            "x + 1 in body and x + 1 in ensures must agree at i64::MAX: {:?}",
            i64_rep.outcome_of("body_and_ensures_wrap_eq")
        );
        match i64_rep.outcome_of("ensures_plus_one_gt_refuted_at_max") {
            Some(MirVerifyOutcome::Refuted { counterexample, .. }) => {
                assert_eq!(counterexample.get("x").map(|s| s.as_str()), Some("9223372036854775807"));
            }
            other => panic!("ensures result + 1 > result MUST be Refuted at i64::MAX, got {:?}", other),
        }
        assert_eq!(
            i64_rep.outcome_of("requires_plus_one_gt_excludes_max"),
            Some(&MirVerifyOutcome::Proved)
        );
        assert_eq!(
            i64_rep.outcome_of("alias_not_max_excludes_max"),
            Some(&MirVerifyOutcome::Proved)
        );
        match i64_rep.outcome_of("ret_not_max_refuted_at_max") {
            Some(MirVerifyOutcome::Refuted { counterexample, .. }) => {
                assert_eq!(counterexample.get("x").map(|s| s.as_str()), Some("9223372036854775807"));
            }
            other => panic!("ret_not_max_refuted_at_max MUST be Refuted at i64::MAX, got {:?}", other),
        }
        assert!(
            matches!(i64_rep.outcome_of("contract_mul_unbounded_fail_closed"), Some(MirVerifyOutcome::Unknown(_))),
            "overflowing Mul in ensures must fail closed (Unknown), got {:?}",
            i64_rep.outcome_of("contract_mul_unbounded_fail_closed")
        );
        assert!(
            matches!(i64_rep.outcome_of("contract_mul_bounded_refuted"), Some(MirVerifyOutcome::Refuted { .. })),
            "bounded Mul in ensures must refute 0 == x * x, got {:?}",
            i64_rep.outcome_of("contract_mul_bounded_refuted")
        );
        assert_eq!(
            i64_rep.outcome_of("sq_guarded_branched"),
            Some(&MirVerifyOutcome::Proved),
            "branched guarded square must be Proved (including Z3 4.13.3 nonlinear tactic): {:?}",
            i64_rep.outcome_of("sq_guarded_branched")
        );
    }

    #[test]
    fn mir_verify_milestone2_scalar_match_and_inductive_while_suite() {
        let src = r#"
pub fn match_scalar_proved(x Int) Int
    ensures (x == 1 || x == 2) => result == 10
    ensures (x > 5) => result == 100
    ensures result == 10 || result == 100 || result == -1
{
    match x {
        1 | 2 => 10
        n if n > 5 => 100
        _ => -1
    }
}

pub fn match_guard_fallthrough_refuted(x Int) Int
    ensures result == 100
{
    match x {
        n if n > 0 => 100
        _ => 200
    }
}

pub fn match_bool_exhaustive_proved(b Bool) Int
    ensures (b => result == 1) && (!b => result == 0)
{
    match b {
        true => 1
        false => 0
    }
}

pub fn match_non_exhaustive_unsupported(x Int) Int
    requires x == 1 || x == 2
    ensures result == 10 || result == 20
{
    match x {
        1 => 10
        2 => 20
    }
}

pub fn while_sum_proved(n Int) Int
    requires n >= 0 && n <= 100
    ensures result == n * 2
{
    var i = 0
    var acc = 0
    while i < n
        invariant i >= 0 && i <= n && acc == i * 2
        decreases n - i
    {
        i = i + 1
        acc = acc + 2
    }
    acc
}

pub fn while_sum_alpha_renamed(limit Int) Int
    requires limit >= 0 && limit <= 100
    ensures result == limit * 2
{
    var step = 0
    var total = 0
    while step < limit
        invariant step >= 0 && step <= limit && total == step * 2
        decreases limit - step
    {
        step = step + 1
        total = total + 2
    }
    total
}

pub fn while_invariant_false_never_vacuous(n Int) Int
    requires n >= 0 && n <= 10
    ensures result == 999
{
    var i = 0
    while i < n
        invariant false
        decreases n - i
    {
        i = i + 1
    }
    i
}

pub fn while_broken_base_case(n Int) Int
    requires n >= 0 && n <= 10
    ensures result == n
{
    var i = -1
    while i < n
        invariant i >= 0 && i <= n
        decreases n - i
    {
        i = i + 1
    }
    i
}

pub fn while_broken_inductive_step(n Int) Int
    requires n == 5
    ensures result == n
{
    var i = 0
    while i < n
        invariant i >= 0 && i <= n
        decreases n - i
    {
        i = i + 2
    }
    i
}

pub fn while_broken_decreases_non_decreasing(n Int) Int
    requires n >= 0 && n <= 10
    ensures result >= 0
{
    var i = 0
    while i < n
        invariant i >= 0 && i <= n
        decreases n - i
    {
        i = i
    }
    i
}

pub fn while_broken_decreases_negative(n Int) Int
    requires n >= 0 && n <= 10
    ensures result >= 0
{
    var i = 0
    while i < n
        invariant i >= 0 && i <= n
        decreases -1 - i
    {
        i = i + 1
    }
    i
}

pub fn while_i64_wrap_inside_body_refuted() Int
    ensures result >= 9223372036854775806
{
    var x = 9223372036854775806
    var k = 0
    while k < 3
        invariant k >= 0 && k <= 3 && x >= 9223372036854775806
        decreases 3 - k
    {
        x = x + 1
        k = k + 1
    }
    x
}

pub fn while_continue_proved(n Int) Int
    requires n >= 0 && n <= 100
    ensures result == n
{
    var i = 0
    while i < n
        invariant i >= 0 && i <= n
        decreases n - i
    {
        i = i + 1
        if i == 3 {
            continue
        }
    }
    i
}

pub fn while_continue_breaks_decreases_refuted(n Int) Int
    requires n >= 0 && n <= 100
    ensures result == n
{
    var i = 0
    while i < n
        invariant i >= 0 && i <= n
        decreases n - i
    {
        if i == 3 {
            continue
        }
        i = i + 1
    }
    i
}

pub fn while_break_exact_disjunction_proved() Int
    ensures result == 5 || result == 10
{
    var i = 0
    while i < 10
        invariant i >= 0 && i <= 10
        decreases 10 - i
    {
        i = i + 1
        if i == 5 {
            break
        }
    }
    i
}

pub fn while_break_too_strong_refuted() Int
    ensures result == 10
{
    var i = 0
    while i < 10
        invariant i >= 0 && i <= 10
        decreases 10 - i
    {
        i = i + 1
        if i == 5 {
            break
        }
    }
    i
}

pub fn while_shadowed_loop_slot_proved(n Int) Int
    requires n >= 0 && n <= 50
    ensures result == 999 + n
{
    var i = 999
    let inner_res = {
        var i = 0
        while i < n
            invariant i >= 0 && i <= n
            decreases n - i
        {
            let i = 777
            i = i
            break
        }
        0
    }
    let inner_res2 = {
        var i = 0
        while i < n
            invariant i >= 0 && i <= n
            decreases n - i
        {
            i = i + 1
        }
        i
    }
    i + inner_res + inner_res2
}

pub fn while_early_return_violates_ensures_refuted(n Int, abort Bool) Int
    requires n >= 0 && n <= 20
    ensures result >= 0
{
    var i = 0
    while i < n
        invariant i >= 0 && i <= n
        decreases n - i
    {
        if abort {
            return -1
        }
        i = i + 1
    }
    i
}

pub fn while_missing_decreases_unsupported(n Int) Int
    requires n >= 0 && n <= 10
    ensures result == n
{
    var i = 0
    while i < n
        invariant i >= 0 && i <= n
    {
        i = i + 1
    }
    i
}

pub fn while_nested_unsupported(n Int) Int
    requires n >= 0 && n <= 5
    ensures result >= 0
{
    var i = 0
    while i < n
        invariant i >= 0 && i <= n
        decreases n - i
    {
        var j = 0
        while j < n
            invariant j >= 0 && j <= n
            decreases n - j
        {
            j = j + 1
        }
        i = i + 1
    }
    i
}

pub fn while_side_effect_cond_unsupported(n Int) Int
    requires n >= 0 && n <= 5
    ensures result >= 0
{
    var i = 0
    while { i = i + 1; i <= n }
        invariant i >= 0 && i <= n + 1
        decreases n + 1 - i
    {
        let dummy = i
    }
    i
}

pub fn match_ident_shadows_param_refuted(n Int) Int
    requires n > 0
    ensures result == n
{
    match 1 {
        n => n
    }
}

pub fn match_guard_side_effect_fallthrough_proved(x Int) Int
    ensures result == 11
{
    var s = 1
    match x {
        n if { s = 10; false } => 999
        _ => s + 1
    }
}

pub fn while_decreases_i64_wrap_refuted(n Int) Int
    requires n == 9223372036854775807
    ensures result == n
{
    var i = -1
    while i < n
        invariant i >= -1 && i <= n
        decreases n - i
    {
        i = i + 1
    }
    i
}
"#;
        let prog = parse(src).unwrap();
        let rep = verify_program_via_mir(&prog);

        // Scalar match tests
        assert_eq!(rep.outcome_of("match_scalar_proved"), Some(&MirVerifyOutcome::Proved));
        assert!(
            matches!(rep.outcome_of("match_guard_fallthrough_refuted"), Some(MirVerifyOutcome::Refuted { .. })),
            "expected Refuted, got {:?}",
            rep.outcome_of("match_guard_fallthrough_refuted")
        );
        assert_eq!(rep.outcome_of("match_bool_exhaustive_proved"), Some(&MirVerifyOutcome::Proved));
        assert!(
            matches!(rep.outcome_of("match_non_exhaustive_unsupported"), Some(MirVerifyOutcome::Unsupported(_))),
            "expected Unsupported for non-exhaustive match, got {:?}",
            rep.outcome_of("match_non_exhaustive_unsupported")
        );

        // Inductive while tests: positive + alpha-renamed pair
        assert_eq!(rep.outcome_of("while_sum_proved"), Some(&MirVerifyOutcome::Proved));
        assert_eq!(rep.outcome_of("while_sum_alpha_renamed"), Some(&MirVerifyOutcome::Proved));

        // Soundness negative tests (base case, vacuity, induction, decreases, overflow, continue, break, early return)
        assert!(
            matches!(rep.outcome_of("while_invariant_false_never_vacuous"), Some(MirVerifyOutcome::Refuted { .. })),
            "`invariant false` MUST be Refuted at base case, NEVER Proved! Got {:?}",
            rep.outcome_of("while_invariant_false_never_vacuous")
        );
        assert!(
            matches!(rep.outcome_of("while_broken_base_case"), Some(MirVerifyOutcome::Refuted { .. })),
            "broken base case must be Refuted, got {:?}",
            rep.outcome_of("while_broken_base_case")
        );
        assert!(
            matches!(rep.outcome_of("while_broken_inductive_step"), Some(MirVerifyOutcome::Refuted { .. })),
            "broken inductive step must be Refuted, got {:?}",
            rep.outcome_of("while_broken_inductive_step")
        );
        assert!(
            matches!(rep.outcome_of("while_broken_decreases_non_decreasing"), Some(MirVerifyOutcome::Refuted { .. })),
            "non-decreasing loop must be Refuted, got {:?}",
            rep.outcome_of("while_broken_decreases_non_decreasing")
        );
        assert!(
            matches!(rep.outcome_of("while_broken_decreases_negative"), Some(MirVerifyOutcome::Refuted { .. })),
            "negative decreases must be Refuted, got {:?}",
            rep.outcome_of("while_broken_decreases_negative")
        );
        assert!(
            matches!(rep.outcome_of("while_i64_wrap_inside_body_refuted"), Some(MirVerifyOutcome::Refuted { .. })),
            "i64 wrapping overflow inside loop body must be Refuted, got {:?}",
            rep.outcome_of("while_i64_wrap_inside_body_refuted")
        );
        assert_eq!(rep.outcome_of("while_continue_proved"), Some(&MirVerifyOutcome::Proved));
        assert!(
            matches!(rep.outcome_of("while_continue_breaks_decreases_refuted"), Some(MirVerifyOutcome::Refuted { .. })),
            "`continue` before increment must refute decreases, got {:?}",
            rep.outcome_of("while_continue_breaks_decreases_refuted")
        );
        assert_eq!(rep.outcome_of("while_break_exact_disjunction_proved"), Some(&MirVerifyOutcome::Proved));
        assert!(
            matches!(rep.outcome_of("while_break_too_strong_refuted"), Some(MirVerifyOutcome::Refuted { .. })),
            "`break` at i==5 must refute `result == 10`, got {:?}",
            rep.outcome_of("while_break_too_strong_refuted")
        );
        assert_eq!(
            rep.outcome_of("while_shadowed_loop_slot_proved"),
            Some(&MirVerifyOutcome::Proved),
            "shadowed loop slots must resolve by lexical identity, got {:?}",
            rep.outcome_of("while_shadowed_loop_slot_proved")
        );
        assert!(
            matches!(rep.outcome_of("while_early_return_violates_ensures_refuted"), Some(MirVerifyOutcome::Refuted { .. })),
            "early return -1 inside loop must refute result >= 0, got {:?}",
            rep.outcome_of("while_early_return_violates_ensures_refuted")
        );

        // Fail-Closed Unsupported loop boundaries
        assert!(
            matches!(rep.outcome_of("while_missing_decreases_unsupported"), Some(MirVerifyOutcome::Unsupported(_))),
            "missing decreases must be Unsupported, got {:?}",
            rep.outcome_of("while_missing_decreases_unsupported")
        );
        assert!(
            matches!(rep.outcome_of("while_nested_unsupported"), Some(MirVerifyOutcome::Unsupported(_))),
            "nested while must be Unsupported, got {:?}",
            rep.outcome_of("while_nested_unsupported")
        );
        assert!(
            matches!(rep.outcome_of("while_side_effect_cond_unsupported"), Some(MirVerifyOutcome::Unsupported(_))),
            "side-effecting while cond must be Unsupported, got {:?}",
            rep.outcome_of("while_side_effect_cond_unsupported")
        );

        // Adversarial boundary & lexical isolation checks
        assert!(
            matches!(rep.outcome_of("match_ident_shadows_param_refuted"), Some(MirVerifyOutcome::Refuted { .. })),
            "match binding `n` shadowing param `n` must refute `result == n`, got {:?}",
            rep.outcome_of("match_ident_shadows_param_refuted")
        );
        assert_eq!(
            rep.outcome_of("match_guard_side_effect_fallthrough_proved"),
            Some(&MirVerifyOutcome::Proved),
            "side effect in failed match guard must persist into fallback arm, got {:?}",
            rep.outcome_of("match_guard_side_effect_fallthrough_proved")
        );
        assert!(
            matches!(rep.outcome_of("while_decreases_i64_wrap_refuted"), Some(MirVerifyOutcome::Refuted { .. })),
            "wrapping `decreases` (`i64::MAX - (-1) == i64::MIN`) must be Refuted, got {:?}",
            rep.outcome_of("while_decreases_i64_wrap_refuted")
        );
    }

    #[test]
    fn mir_verify_round14_zero_iter_unconfirmed_standalone_loop_and_pure_cond_bindings() {
        let src = r#"
// P1-2a: Zero-iteration loop must preserve entry state (`i == 0`), NEVER report unreachable widened state as Refuted!
pub fn while_false_zero_iter_proved() Int
    ensures result == 0
{
    var i = 0
    while false
        invariant true
        decreases 0
    {
        i = 1
    }
    i
}

// P1-2b: Conditional 0-iteration loop preserves exact entry value `i == 7` when `x <= 0`.
pub fn while_cond_zero_iter_entry_proved(x Int) Int
    requires x <= 0
    ensures result == 7
{
    var i = 7
    while x > 0
        invariant i >= 0
        decreases x
    {
        i = 0
    }
    i
}

// P1-2c: Early return inside an unreachable `while false` body is unreachable.
pub fn while_false_early_return_unreachable_proved() Int
    ensures result == 0
{
    var i = 0
    while false
        invariant true
        decreases 0
    {
        return -1
    }
    i
}

// P1-2d: Weak invariant (`i >= 0`) proves termination (`10 - i >= 0`), cannot prove `result == 10`
// because exit state allows `i >= 10`, BUT concrete execution DOES return 10 -> MUST return `Unknown`,
// NEVER a bogus `Refuted` counterexample!
pub fn while_weak_invariant_returns_unknown_not_refuted() Int
    ensures result == 10
{
    var i = 0
    while i < 10
        invariant i >= 0
        decreases 10 - i
    {
        i = i + 1
    }
    i
}

// P1-2d2: Even weaker `invariant true` fails `decreases 10 - i >= 0` due to unreachable `i = i64::MIN`;
// concrete execution never violates `decreases`, so it MUST also return `Unknown`, NEVER `Refuted`!
pub fn while_true_invariant_returns_unknown_not_refuted() Int
    ensures result == 10
{
    var i = 0
    while i < 10
        invariant true
        decreases 10 - i
    {
        i = i + 1
    }
    i
}

// P1-2e: Weak invariant (`i >= 0`) with genuinely FALSE `ensures result == 9` IS confirmed by
// concrete execution (`result == 10`), reporting confirmed `result = 10` (not widened `11`)!
pub fn while_weak_inv_real_bug_confirmed_refuted() Int
    ensures result == 9
{
    var i = 0
    while i < 10
        invariant i >= 0
        decreases 10 - i
    {
        i = i + 1
    }
    i
}

// P2-2a: Standalone loop obligation in a function with NO `ensures` and NO return refinement MUST NOT be skipped!
pub fn standalone_loop_invariant_false() Int {
    var i = 0
    while i < 5
        invariant false
        decreases 5 - i
    {
        i = i + 1
    }
    i
}

// P2-2b: Standalone valid loop obligation with NO `ensures` MUST be verified and return `Proved`.
pub fn standalone_loop_valid(n Int) Int
    requires n >= 0 && n <= 20
{
    var i = 0
    while i < n
        invariant i >= 0 && i <= n
        decreases n - i
    {
        i = i + 1
    }
    i
}

// P2-3a/b/c: Pure local bindings inside `while` condition (`match` binding and block `let`) MUST NOT be
// rejected as loop-condition side effects!
pub fn countdown_plain(n Int) Int
    requires n >= 0 && n <= 20
    ensures result == 0
{
    var i = n
    while i > 0
        invariant i >= 0
        decreases i
    {
        i = i - 1
    }
    i
}

pub fn countdown_match_cond(n Int) Int
    requires n >= 0 && n <= 20
    ensures result == 0
{
    var i = n
    while match i { v => v > 0 }
        invariant i >= 0
        decreases i
    {
        i = i - 1
    }
    i
}

pub fn countdown_let_cond(n Int) Int
    requires n >= 0 && n <= 20
    ensures result == 0
{
    var i = n
    while { let j = i; j > 0 }
        invariant i >= 0
        decreases i
    {
        i = i - 1
    }
    i
}

// P2-3d: Actual mutation of outer slot inside `while` condition MUST STILL be rejected as Unsupported.
pub fn countdown_mutating_cond(n Int) Int
    requires n >= 0 && n <= 20
    ensures result >= -1
{
    var i = n
    while { i = i - 1; i >= 0 }
        invariant i >= -1
        decreases i + 1
    {
        let _ = i
    }
    i
}
"#;
        let prog = parse(src).expect("parse round14 mir_verify suite");
        let rep = verify_program_via_mir(&prog);

        assert_eq!(rep.outcome_of("while_false_zero_iter_proved"), Some(&MirVerifyOutcome::Proved));
        assert_eq!(rep.outcome_of("while_cond_zero_iter_entry_proved"), Some(&MirVerifyOutcome::Proved));
        assert_eq!(rep.outcome_of("while_false_early_return_unreachable_proved"), Some(&MirVerifyOutcome::Proved));
        assert!(
            matches!(
                rep.outcome_of("while_weak_invariant_returns_unknown_not_refuted"),
                Some(MirVerifyOutcome::Unknown(_))
            ),
            "weak invariant on true contract MUST be Unknown (never false Refuted), got {:?}",
            rep.outcome_of("while_weak_invariant_returns_unknown_not_refuted")
        );
        assert!(
            matches!(
                rep.outcome_of("while_true_invariant_returns_unknown_not_refuted"),
                Some(MirVerifyOutcome::Unknown(_))
            ),
            "`invariant true` on true contract MUST be Unknown (never false Refuted), got {:?}",
            rep.outcome_of("while_true_invariant_returns_unknown_not_refuted")
        );
        match rep.outcome_of("while_weak_inv_real_bug_confirmed_refuted") {
            Some(MirVerifyOutcome::Refuted { counterexample, .. }) => {
                assert_eq!(
                    counterexample.get("result").map(|s| s.as_str()),
                    Some("10"),
                    "confirmed counterexample must carry actual concrete result 10, got {:?}",
                    counterexample
                );
            }
            other => panic!("expected confirmed Refuted with result=10, got {:?}", other),
        }

        // P2-2 standalone loop obligations
        assert!(
            matches!(
                rep.outcome_of("standalone_loop_invariant_false"),
                Some(MirVerifyOutcome::Refuted { .. })
            ),
            "standalone `invariant false` without `ensures` must be checked & Refuted, got {:?}",
            rep.outcome_of("standalone_loop_invariant_false")
        );
        assert_eq!(
            rep.outcome_of("standalone_loop_valid"),
            Some(&MirVerifyOutcome::Proved),
            "standalone valid loop without `ensures` must be checked & Proved, got {:?}",
            rep.outcome_of("standalone_loop_valid")
        );

        // P2-3 pure bindings vs outer mutation in `while` condition + MIR eval parity
        assert_eq!(rep.outcome_of("countdown_plain"), Some(&MirVerifyOutcome::Proved));
        assert_eq!(rep.outcome_of("countdown_match_cond"), Some(&MirVerifyOutcome::Proved));
        assert_eq!(rep.outcome_of("countdown_let_cond"), Some(&MirVerifyOutcome::Proved));
        assert!(
            matches!(
                rep.outcome_of("countdown_mutating_cond"),
                Some(MirVerifyOutcome::Unsupported(_))
            ),
            "mutating outer slot in while cond must stay Unsupported, got {:?}",
            rep.outcome_of("countdown_mutating_cond")
        );
        let mir = taut_mir::lower_program_to_mir(&prog);
        for fname in ["countdown_plain", "countdown_match_cond", "countdown_let_cond"] {
            let v = taut_mir::eval_mir_fn(&mir, fname, &[taut_mir::eval::MirValue::Int(7)])
                .unwrap_or_else(|e| panic!("eval {} failed: {}", fname, e));
            assert_eq!(v, taut_mir::eval::MirValue::Int(0), "{} must evaluate to 0", fname);
        }
        assert_eq!(
            taut_mir::eval_mir_fn(&mir, "while_false_zero_iter_proved", &[]).unwrap(),
            taut_mir::eval::MirValue::Int(0)
        );
    }

    #[test]
    fn mir_verify_round15_nested_loop_spec_discovery_and_spec_div_fault_confirmation() {
        let src = r#"
pub type BadDiv = Int where 1 / self > 0

pub fn plain_helper(x Int) Int {
    x + 1
}

// P2-1a: Standalone loop spec wrapped inside `(...) as Int` is now verified in Milestone 3 (Refuted!),
// while wrapping inside an unsupported cast `(...) as UInt64` MUST enter report as Unsupported, NOT None!
pub fn loop_spec_in_cast() Int {
    ({
        var i = 0
        while i < 5
            invariant false
            decreases 5 - i
        {
            i = i + 1
        }
        i
    }) as Int
}

pub fn loop_spec_in_unsupported_cast() Int {
    (({
        var i = 0
        while i < 5
            invariant false
            decreases 5 - i
        {
            i = i + 1
        }
        i
    }) as UInt64) as Int
}

// P2-1b: Standalone loop spec wrapped inside Tuple / Call / Assert MUST enter report as Unsupported!
pub fn loop_spec_in_tuple() Int {
    let t = ({
        var i = 0
        while i < 5
            invariant false
            decreases 5 - i
        {
            i = i + 1
        }
        i
    }, 1)
    t.0
}

pub fn loop_spec_in_call() Int {
    plain_helper({
        var i = 0
        while i < 5
            invariant false
            decreases 5 - i
        {
            i = i + 1
        }
        i
    })
}

pub fn loop_spec_in_assert() Int {
    assert {
        var i = 0
        while i < 5
            invariant false
            decreases 5 - i
        {
            i = i + 1
        }
        i == 0
    }
    0
}

// P2-2a: Direct invariant div-by-zero -> Refuted
pub fn inv_base_div_zero_direct() Int {
    var i = 0
    while i < 1
        invariant 1 / i > 0
        decreases 1 - i
    {
        i = i + 1
    }
    i
}

// P2-2b: Same invariant div-by-zero preceded by a 0-iteration `while false` -> MUST still be Refuted!
pub fn inv_base_div_zero_after_zero_iter_loop() Int {
    var i = 0
    while false
        invariant true
        decreases 0
    {
        i = 1
    }
    while i < 1
        invariant 1 / i > 0
        decreases 1 - i
    {
        i = i + 1
    }
    i
}

// P2-2c: Reachable loop-step invariant div-by-zero on backedge -> Refuted
pub fn inv_step_div_zero_after_loop() Int {
    var i = 1
    while false
        invariant true
        decreases 0
    {
        i = 2
    }
    while i > 0
        invariant 1 / i >= 0
        decreases i
    {
        i = i - 1
    }
    i
}

// P2-2d: Reachable `decreases` pre-state div-by-zero on backedge -> Refuted
pub fn dec_pre_div_zero_after_loop() Int {
    var i = 0
    while false
        invariant true
        decreases 0
    {
        i = 1
    }
    while i < 1
        invariant true
        decreases 1 / i
    {
        i = i + 1
    }
    i
}

// P2-2e: Reachable `decreases` post-state div-by-zero on backedge -> Refuted
pub fn dec_post_div_zero_after_loop() Int {
    var i = 1
    while false
        invariant true
        decreases 0
    {
        i = 2
    }
    while i > 0
        invariant i >= 0
        decreases 1 / i
    {
        i = i - 1
    }
    i
}

// P2-2f: Reachable `ensures` div-by-zero after loop -> Refuted (with concrete result=0)
pub fn ensures_div_zero_after_loop() Int
    ensures 1 / result > 0
{
    var i = 0
    while false
        invariant true
        decreases 0
    {
        i = 1
    }
    i
}

// P2-2g: Reachable return-type refinement div-by-zero after loop -> Refuted (with concrete result=0)
pub fn ret_alias_div_zero_after_loop() BadDiv {
    var i = 0
    while false
        invariant true
        decreases 0
    {
        i = 1
    }
    i
}

// P2-2h: Unentered 0-iteration loop with `decreases 1 / i` at `i = 0` MUST stay Proved (no spurious DivFault)
pub fn zero_iter_decreases_div_zero_stays_proved() Int
    ensures result == 0
{
    var i = 0
    while i > 0
        invariant i >= 0
        decreases 1 / i
    {
        i = i - 1
    }
    i
}

// P2-2i: Widened unreachable `i == 0` causes solver to flag `1 / i >= 0`, but concrete trace
// keeps `i == 1` everywhere -> MUST stay Unknown (never false Refuted)!
pub fn unreachable_widened_inv_div_zero_stays_unknown() Int {
    var i = 1
    var k = 0
    while k < 5
        invariant k >= 0 && k <= 5
        decreases 5 - k
    {
        if k < 0 {
            i = 0
        }
        k = k + 1
    }
    while k < 6
        invariant 1 / i >= 0
        decreases 6 - k
    {
        k = k + 1
    }
    i
}

// P2-2j: Three-loop cross-site regression:
// Loop 1 widens `i` (concrete `i == 1`), Loop 2 checks `invariant 1 / i >= 0` (unreachable widened 0),
// Loop 3 has a REAL `invariant 1 / z >= 0` with `z == 0`.
// Concrete confirmation MUST NOT confirm Loop 2's obligation using Loop 3's div-by-zero!
pub fn three_loop_later_div_zero_must_not_refute_earlier_loop() Int {
    var i = 1
    var k = 0
    var z = 0
    while k < 5
        invariant k >= 0 && k <= 5
        decreases 5 - k
    {
        if k < 0 {
            i = 0
        }
        k = k + 1
    }
    while k < 6
        invariant 1 / i >= 0
        decreases 6 - k
    {
        k = k + 1
    }
    while k < 7
        invariant 1 / z >= 0
        decreases 7 - k
    {
        k = k + 1
    }
    i
}

// P2-2k: Two divisions in the SAME invariant: `1 / i >= 0 && 1 / z >= 0` where `1 / i` is only
// widened to 0 (concrete `i == 1`) while `1 / z` genuinely faults (`z == 0`).
// Checking `1 / i` MUST NOT be falsely confirmed as Refuted using the span of `1 / z`!
pub fn same_inv_two_divs_must_match_exact_span() Int {
    var i = 1
    var k = 0
    var z = 0
    while k < 5
        invariant k >= 0 && k <= 5
        decreases 5 - k
    {
        if k < 0 {
            i = 0
        }
        k = k + 1
    }
    while k < 6
        invariant 1 / i >= 0 && 1 / z >= 0
        decreases 6 - k
    {
        k = k + 1
    }
    i
}

// P2-2l: Real MIR body division-by-zero after a loop MUST still be confirmed (same MirInst site)!
pub fn body_div_zero_after_loop_confirmed() Int
    ensures result >= 0
{
    var i = 0
    while false
        invariant true
        decreases 0
    {
        i = 1
    }
    1 / i
}
"#;
        let prog = parse(src).expect("parse round15 mir_verify suite");
        let rep = verify_program_via_mir(&prog);

        assert_eq!(rep.outcome_of("plain_helper"), None);

        // P2-1: `(...) as Int` now enters and verifies `invariant false` -> Refuted!
        // All remaining unsupported wrappers MUST enter the report as Unsupported (never None).
        assert!(
            matches!(rep.outcome_of("loop_spec_in_cast"), Some(MirVerifyOutcome::Refuted { .. })),
            "P2-1 Milestone 3: `loop_spec_in_cast` with `invariant false` should now be Refuted, got {:?}",
            rep.outcome_of("loop_spec_in_cast")
        );
        for fname in [
            "loop_spec_in_unsupported_cast",
            "loop_spec_in_tuple",
            "loop_spec_in_call",
            "loop_spec_in_assert",
        ] {
            assert!(
                matches!(rep.outcome_of(fname), Some(MirVerifyOutcome::Unsupported(_))),
                "P2-1 regression: `{}` with nested loop spec must report Unsupported (not None), got {:?}",
                fname,
                rep.outcome_of(fname)
            );
        }

        // P2-2: All reachable spec div-by-zero errors MUST report Refuted (never Unknown)
        for fname in [
            "inv_base_div_zero_direct",
            "inv_base_div_zero_after_zero_iter_loop",
            "inv_step_div_zero_after_loop",
            "dec_pre_div_zero_after_loop",
            "dec_post_div_zero_after_loop",
            "body_div_zero_after_loop_confirmed",
        ] {
            assert!(
                matches!(rep.outcome_of(fname), Some(MirVerifyOutcome::Refuted { .. })),
                "P2-2 regression: `{}` reachable div-by-zero must return Refuted, got {:?}",
                fname,
                rep.outcome_of(fname)
            );
        }
        for fname in ["ensures_div_zero_after_loop", "ret_alias_div_zero_after_loop"] {
            match rep.outcome_of(fname) {
                Some(MirVerifyOutcome::Refuted { counterexample, .. }) => {
                    assert_eq!(
                        counterexample.get("result").map(|s| s.as_str()),
                        Some("0"),
                        "`{}` must report confirmed concrete result=0, got {:?}",
                        fname,
                        counterexample
                    );
                }
                other => panic!(
                    "P2-2 regression: `{}` must return Refuted with result=0, got {:?}",
                    fname, other
                ),
            }
        }
        assert_eq!(
            rep.outcome_of("zero_iter_decreases_div_zero_stays_proved"),
            Some(&MirVerifyOutcome::Proved),
            "0-iter loop with `decreases 1 / i` must stay Proved"
        );
        for fname in [
            "unreachable_widened_inv_div_zero_stays_unknown",
            "three_loop_later_div_zero_must_not_refute_earlier_loop",
            "same_inv_two_divs_must_match_exact_span",
        ] {
            assert!(
                matches!(rep.outcome_of(fname), Some(MirVerifyOutcome::Unknown(_))),
                "cross-site / unreachable widened div-by-zero `{}` must stay Unknown (never blame earlier site), got {:?}",
                fname,
                rep.outcome_of(fname)
            );
        }
    }

    #[test]
    fn mir_verify_milestone3_casts_records_and_pure_calls_suite() {
        let src = r#"
pub type Pos = Int where self > 0

pub record Point {
    x Int
    y Int
}

pub record BytePair {
    lo UInt8
    hi UInt8
}

pub record BadInvRec {
    x Int
    where x >= 0
}

// --- 1. Exact two's-complement scalar integer casts & narrow widths ---
pub fn cast_u8_wrap_proved() Int
    ensures result == 0
{
    (256 as UInt8) as Int
}

pub fn cast_neg1_u8_proved() Int
    ensures result == 255
{
    (-1 as UInt8) as Int
}

pub fn cast_128_i8_proved() Int
    ensures result == -128
{
    (128 as Int8) as Int
}

pub fn cast_u8_range_proved(x Int) Int
    ensures result >= 0 && result <= 255
{
    (x as UInt8) as Int
}

pub fn cast_i16_range_proved(x Int) Int
    ensures result >= -32768 && result <= 32767
{
    (x as Int16) as Int
}

pub fn narrow_u8_add_proved(a UInt8, b UInt8) Int
    ensures result >= 0 && result <= 255
{
    (a + b) as Int
}

pub fn narrow_u8_inc_wraps_refuted(a UInt8) Int
    ensures result > (a as Int)
{
    (a + (1 as UInt8)) as Int
}

pub fn narrow_i8_after_loop_refuted(a Int8) Int
    ensures a + 1 == (a as Int) + 1
{
    var k = 0
    while false
        invariant true
        decreases 0
    {
        k = 1
    }
    a as Int
}

pub fn refined_alias_cast_unsupported(x Int) Int
    ensures result > 0
{
    (x as Pos) as Int
}

// --- 2. Flat scalar records, value semantics, branch merges & loop mutation ---
pub fn record_value_copy_proved(x Int, y Int) Int
    requires x >= -1000 && x <= 1000 && y >= -1000 && y <= 1000
    ensures result == x + 100 + y + 5
{
    let a = Point { x = x, y = y }
    var b = a
    b.x = 100
    b.y += 5
    a.x + b.x + b.y
}

pub fn record_swap_proved(p Point) Point
    ensures result.x == p.y && result.y == p.x
{
    Point { x = p.y, y = p.x }
}

pub fn record_swap_bug_refuted(p Point) Point
    ensures result.x == p.x
{
    Point { x = p.y, y = p.x }
}

pub fn record_branch_merge_proved(flag Bool) Int
    ensures result == 10 || result == 20
{
    let p = if flag { Point { x = 4, y = 6 } } else { Point { x = 9, y = 11 } }
    p.x + p.y
}

pub fn record_while_loop_proved(n Int) Int
    requires n >= 0 && n <= 1000
    ensures result == n + n
{
    var p = Point { x = 0, y = 0 }
    while p.x < n
        invariant p.x >= 0 && p.x <= n && p.y == p.x + p.x
        decreases n - p.x
    {
        p.x += 1
        p.y += 2
    }
    p.y
}

pub fn record_narrow_field_proved(x Int) Int
    ensures result >= 0 && result <= 255
{
    let bp = BytePair { lo = x as UInt8, hi = 0 as UInt8 }
    bp.lo as Int
}

pub fn record_with_invariant_unsupported(r BadInvRec) Int
    ensures result >= 0
{
    r.x
}

// --- 3. Interprocedural pure fn calls with contract summaries & concrete confirmation ---
pub pure fn double_nonneg(x Int) Int
    requires x >= 0 && x <= 1000
    ensures result == x + x
{
    x + x
}

pub pure fn shift_point(p Point, dx Int) Point
    requires p.x >= -1000 && p.x <= 1000 && dx >= -1000 && dx <= 1000
    ensures result.x == p.x + dx && result.y == p.y
{
    Point { x = p.x + dx, y = p.y }
}

pub pure fn need_pos(x Pos) Int
    ensures result == x
{
    x
}

pub pure fn weak_five() Int
    ensures result >= 0
{
    5
}

pub pure fn absurd_callee(x Int) Int
    requires x > 0
    ensures false
{
    0
}

pub fn impure_helper(x Int) Int {
    x + 1
}

pub pure fn rec_self(n Int) Int
    ensures result == 0
{
    if n <= 0 { 0 } else { rec_self(n - 1) }
}

pub pure fn mut_ping(n Int) Int
    ensures result == 0
{
    if n <= 0 { 0 } else { mut_pong(n - 1) }
}

pub pure fn mut_pong(n Int) Int
    ensures result == 0
{
    if n <= 0 { 0 } else { mut_ping(n - 1) }
}

pub fn caller_double_proved(a Int) Int
    requires a >= 0 && a <= 500
    ensures result == a + a + 1
{
    double_nonneg(a) + 1
}

pub fn caller_shift_record_proved(p Point) Int
    requires p.x >= 0 && p.x <= 100 && p.y >= 0 && p.y <= 100
    ensures result == p.x + 10 + p.y
{
    let q = shift_point(p, 10)
    q.x + q.y
}

pub fn caller_violates_requires_refuted(a Int) Int
    ensures result >= 0
{
    double_nonneg(a)
}

pub fn caller_violates_alias_param_refuted(a Int) Int
    ensures result >= 0
{
    need_pos(a)
}

// Weak callee contract `result >= 0` cannot prove `result == 5`,
// MUST return Unknown (NEVER spurious Refuted) because concrete execution returns 5!
pub fn caller_weak_summary_stays_unknown() Int
    ensures result == 5
{
    weak_five()
}

// Real bug after weak callee contract MUST be confirmed Refuted with concrete result=5!
pub fn caller_weak_summary_real_bug_refuted() Int
    ensures result == 99
{
    weak_five()
}

// Conservative extension: callee's `ensures false` MUST NOT vacuously prove callee's `requires x > 0`!
pub fn caller_absurd_callee_still_refutes_precond() Int
    ensures result == 0
{
    absurd_callee(-1)
}

pub fn caller_impure_unsupported(x Int) Int
    ensures result == x + 1
{
    impure_helper(x)
}
"#;
        let prog = parse(src).expect("parse Milestone 3 mir_verify suite");
        let rep = verify_program_via_mir(&prog);

        // 1. Casts & narrow ints
        for fname in [
            "cast_u8_wrap_proved",
            "cast_neg1_u8_proved",
            "cast_128_i8_proved",
            "cast_u8_range_proved",
            "cast_i16_range_proved",
            "narrow_u8_add_proved",
        ] {
            assert_eq!(
                rep.outcome_of(fname),
                Some(&MirVerifyOutcome::Proved),
                "`{}` must be Proved, got {:?}",
                fname,
                rep.outcome_of(fname)
            );
        }
        match rep.outcome_of("narrow_u8_inc_wraps_refuted") {
            Some(MirVerifyOutcome::Refuted { counterexample, .. }) => {
                assert_eq!(counterexample.get("a").map(|s| s.as_str()), Some("255"));
            }
            other => panic!("narrow_u8_inc_wraps_refuted must be Refuted at a=255, got {:?}", other),
        }
        match rep.outcome_of("narrow_i8_after_loop_refuted") {
            Some(MirVerifyOutcome::Refuted { counterexample, .. }) => {
                assert_eq!(counterexample.get("a").map(|s| s.as_str()), Some("127"));
            }
            other => panic!("narrow_i8_after_loop_refuted must be Refuted at a=127, got {:?}", other),
        }
        assert!(
            matches!(
                rep.outcome_of("refined_alias_cast_unsupported"),
                Some(MirVerifyOutcome::Unsupported(_))
            ),
            "refined alias cast must stay Unsupported, got {:?}",
            rep.outcome_of("refined_alias_cast_unsupported")
        );

        // 2. Records
        for fname in [
            "record_value_copy_proved",
            "record_swap_proved",
            "record_branch_merge_proved",
            "record_while_loop_proved",
            "record_narrow_field_proved",
        ] {
            assert_eq!(
                rep.outcome_of(fname),
                Some(&MirVerifyOutcome::Proved),
                "`{}` must be Proved, got {:?}",
                fname,
                rep.outcome_of(fname)
            );
        }
        assert!(
            matches!(
                rep.outcome_of("record_swap_bug_refuted"),
                Some(MirVerifyOutcome::Refuted { .. })
            ),
            "record_swap_bug_refuted must be Refuted, got {:?}",
            rep.outcome_of("record_swap_bug_refuted")
        );
        assert!(
            matches!(
                rep.outcome_of("record_with_invariant_unsupported"),
                Some(MirVerifyOutcome::Unsupported(_))
            ),
            "record with invariant must stay Unsupported, got {:?}",
            rep.outcome_of("record_with_invariant_unsupported")
        );

        // 3. Interprocedural pure calls
        for fname in [
            "double_nonneg",
            "shift_point",
            "need_pos",
            "weak_five",
            "caller_double_proved",
            "caller_shift_record_proved",
        ] {
            assert_eq!(
                rep.outcome_of(fname),
                Some(&MirVerifyOutcome::Proved),
                "`{}` must be Proved, got {:?}",
                fname,
                rep.outcome_of(fname)
            );
        }
        for fname in [
            "caller_violates_requires_refuted",
            "caller_violates_alias_param_refuted",
            "caller_absurd_callee_still_refutes_precond",
        ] {
            assert!(
                matches!(rep.outcome_of(fname), Some(MirVerifyOutcome::Refuted { .. })),
                "`{}` must be Refuted, got {:?}",
                fname,
                rep.outcome_of(fname)
            );
        }
        assert!(
            matches!(
                rep.outcome_of("caller_weak_summary_stays_unknown"),
                Some(MirVerifyOutcome::Unknown(_))
            ),
            "weak callee contract on true caller ensures MUST be Unknown (never spurious Refuted), got {:?}",
            rep.outcome_of("caller_weak_summary_stays_unknown")
        );
        match rep.outcome_of("caller_weak_summary_real_bug_refuted") {
            Some(MirVerifyOutcome::Refuted { counterexample, .. }) => {
                assert_eq!(counterexample.get("result").map(|s| s.as_str()), Some("5"));
            }
            other => panic!(
                "caller_weak_summary_real_bug_refuted must be Refuted with result=5, got {:?}",
                other
            ),
        }
        for fname in ["rec_self", "mut_ping", "mut_pong", "caller_impure_unsupported"] {
            assert!(
                matches!(rep.outcome_of(fname), Some(MirVerifyOutcome::Unsupported(_))),
                "`{}` must stay Unsupported, got {:?}",
                fname,
                rep.outcome_of(fname)
            );
        }
    }

    #[test]
    fn gpu_barriers_use_conversion_and_guard_exit_semantics() {
        let cases = [
            ("let n = 16777216 + gpu_local_id_x(); let d = ((n as Float32) as Int) - n; if d == 0 { let _ = gpu_barrier() }", "E0842"),
            ("var x = 0; match 0 { _ if { x = gpu_local_id_x(); false } => {} _ => { if x == 0 { let _ = gpu_barrier() } } }", "E0842"),
            ("match 0 { _ if { if gpu_local_id_x() == 0 { return }; false } => {} _ => { let _ = gpu_barrier() } }", "E0842"),
            ("var x = gpu_global_id_x(); match 0 { _ if { x = 0; false } => {} _ => { out[x] = 1.0 as Float32 } }", "E0843"),
            ("var x = 0; x += { x = gpu_local_id_x(); 0 }; if x == 0 { let _ = gpu_barrier() }", "E0842"),
            ("var x = 0; while { x = gpu_local_id_x(); false } { x = 0 }; if x == 0 { let _ = gpu_barrier() }", "E0842"),
            ("match (1, 2) { 1 => {} _ => {} }", "E0844"),
            ("let pair = (1, 2); let x = match pair { v => v.1 }; out[gpu_global_id_x()] = x as Float32", "E0844"),
        ];
        for (body, code) in cases {
            let src = format!("import std.nn.gpu\n@gpu.kernel\npub fn probe(inout out List[Float32]) {{ {body} }}");
            let report = check_program(&parse(&src).unwrap());
            assert!(report.diagnostics.iter().any(|d| d.code == code), "{body}: {:?}", report.diagnostics);
            if code == "E0842" {
                assert!(!report.proofs.iter().any(|p| p.obligation.contains("barrier-uniformity")));
            }
        }
    }

    #[test]
    fn portable_kernel_rejects_binary64_storage_and_intermediates() {
        let fixtures = [
            ("", "inout out List[Float32]", "let i = gpu_global_id_x(); out[i] = (((16777216 + i) as Float64) - 16777216.0) as Float32"),
            ("", "inout out List[Float32]", "let x = 16777217.0; out[gpu_global_id_x()] = x as Float32"),
            ("", "inout out List[Float32]", "out[gpu_global_id_x()] = (16777217.0 - 16777216.0) as Float32"),
            ("", "inout out List[Float32]", "let v Float64 = 2.0; out[gpu_global_id_x()] = v as Float32"),
            ("type Wide = Float", "input List[Wide], inout out List[Float32]", "let i = gpu_global_id_x(); out[i] = input[i] as Float32"),
            ("@gpu.struct(\"std430\")\npub record Cell { value Float64 }", "input List[Cell], inout out List[Float32]", "let i = gpu_global_id_x(); out[i] = input[i].value as Float32"),
        ];
        for (declarations, params, body) in fixtures {
            let src = format!("import std.nn.gpu\n{declarations}\n@gpu.kernel\npub fn probe({params}) {{ {body} }}");
            let report = check_program(&parse(&src).unwrap());
            assert!(report.diagnostics.iter().any(|d| d.code == "E0844" && d.message.contains("Float64")), "{src}: {:?}", report.diagnostics);
        }
        let src = "import std.nn.gpu\n@gpu.kernel\npub fn probe(input List[Float32], inout out List[Float32]) { let i = gpu_global_id_x(); out[i] = input[i] + 1.0 }\npub fn host(x Float64) Float64 { x + 1.0 }";
        let report = check_program(&parse(src).unwrap());
        assert!(report.ok, "{:?}", report.diagnostics);
    }

    #[test]
    fn p0_gpu_kernel_truthful_proofs_barriers_and_race_rejection() {
        // 1. Legitimate kernels pass check_program and MUST NOT emit any false disjoint-write
        //    race-freedom proof label (only separate barrier-uniformity check proof).
        let ok_src = r#"
import std.nn.gpu
@gpu.kernel("elementwise")
pub pure fn ok_1d(x List[Float32], inout out List[Float32], n UInt32) {
    let i = gpu_global_id_x()
    if i < (n as Int) {
        out[i] = x[i]
    }
}

@gpu.kernel
pub fn ok_2d_and_tiled(a List[Float32], inout c List[Float32], m UInt32, n UInt32) {
    var tile = gpu_shared_f32(16)
    let lx = gpu_local_id_x()
    let ly = gpu_local_id_y()
    let row = gpu_group_id_y() * 4 + ly
    let col = gpu_group_id_x() * 4 + lx
    tile[ly * 4 + lx] = a[row * (n as Int) + col]
    let _ = gpu_barrier()
    if row < (m as Int) && col < (n as Int) {
        c[row * (n as Int) + col] = tile[ly * 4 + lx]
    }
}

@gpu.kernel
pub fn ok_uniform_return_and_group_barrier(inout out List[Float32], n UInt32) {
    if (n as Int) == 0 {
        return
    }
    if gpu_group_id_x() == 0 {
        let _ = gpu_barrier()
    }
    var x = gpu_global_id_x()
    x = 0
    if x == 0 {
        let _ = gpu_barrier()
    }
    var lane = gpu_local_id_x() as Int
    if (n as Int) == 0 {
        lane = 0
    } else {
        lane = 0
    }
    if lane == 0 {
        let _ = gpu_barrier()
    }
    let i = gpu_global_id_x()
    {
        let i = 0
        let _ = i
    }
    out[i] = 1.0 as Float32
}
"#;
        let ok_rep = check_program(&parse(ok_src).expect("parse ok gpu kernels"));
        assert!(ok_rep.ok, "valid kernels should pass, got {:?}", ok_rep.diagnostics);
        assert!(
            !ok_rep.proofs.iter().any(|p| {
                let o = p.obligation.to_lowercase();
                o.contains("race-free") || o.contains("disjoint-write")
            }),
            "MUST NOT emit false disjoint-write / race-freedom proof label, got {:?}",
            ok_rep.proofs
        );
        assert!(
            ok_rep.proofs.iter().any(|p| p.obligation.contains("barrier-uniformity")),
            "expected separate barrier-uniformity proof record, got {:?}",
            ok_rep.proofs
        );

        // 2. E0843: Known non-injective, constant-reassigned, workgroup-local-only, and
        //    cross-write-site colliding GPU writes MUST all be rejected!
        let race_cases: &[(&str, &str)] = &[
            (
                "const_zero",
                r#"
import std.nn.gpu
@gpu.kernel
pub fn bad_const(x List[Float32], inout out List[Float32]) {
    let i = gpu_global_id_x()
    out[0] = x[i]
}
"#,
            ),
            (
                "mod_two",
                r#"
import std.nn.gpu
@gpu.kernel
pub fn bad_mod(x List[Float32], inout out List[Float32]) {
    let i = gpu_global_id_x()
    out[i % 2] = x[i]
}
"#,
            ),
            (
                "div_two",
                r#"
import std.nn.gpu
@gpu.kernel
pub fn bad_div(x List[Float32], inout out List[Float32]) {
    let i = gpu_global_id_x()
    out[i / 2] = x[i]
}
"#,
            ),
            (
                "scaled_div_two",
                r#"
import std.nn.gpu
@gpu.kernel
pub fn bad_scaled_div(x List[Float32], inout out List[Float32]) {
    let i = gpu_global_id_x()
    out[(i / 2) * 2] = x[i]
}
"#,
            ),
            (
                "zero_mul_i",
                r#"
import std.nn.gpu
@gpu.kernel
pub fn bad_zero_mul(x List[Float32], inout out List[Float32]) {
    let i = gpu_global_id_x()
    out[0 * i] = x[i]
}
"#,
            ),
            (
                "i_minus_i",
                r#"
import std.nn.gpu
@gpu.kernel
pub fn bad_sub_self(x List[Float32], inout out List[Float32]) {
    let i = gpu_global_id_x()
    out[i - i] = x[i]
}
"#,
            ),
            (
                "reassigned_to_const",
                r#"
import std.nn.gpu
@gpu.kernel
pub fn bad_reassigned(x List[Float32], inout out List[Float32]) {
    var i = gpu_global_id_x()
    i = 0
    out[i] = x[0]
}
"#,
            ),
            (
                "local_id_cross_workgroup",
                r#"
import std.nn.gpu
@gpu.kernel
pub fn bad_lid(x List[Float32], inout out List[Float32]) {
    let lid = gpu_local_id_x()
    out[lid] = x[lid]
}
"#,
            ),
            (
                "cross_write_site_adjacent",
                r#"
import std.nn.gpu
@gpu.kernel
pub fn bad_cross_site(x List[Float32], inout out List[Float32]) {
    let i = gpu_global_id_x()
    out[i] = x[i]
    out[i + 1] = x[i]
}
"#,
            ),
            (
                "cross_write_site_scaled",
                r#"
import std.nn.gpu
@gpu.kernel
pub fn bad_cross_scaled(x List[Float32], inout out List[Float32]) {
    let i = gpu_global_id_x()
    out[i] = x[i]
    out[2 * i] = x[i]
}
"#,
            ),
            (
                "shadowed_inner_gid_leaves_outer_zero",
                r#"
import std.nn.gpu
@gpu.kernel
pub fn bad_shadow_outer_zero(x List[Float32], inout out List[Float32]) {
    let i = 0
    {
        let i = gpu_global_id_x()
        let _ = i
    }
    out[i] = x[0]
}
"#,
            ),
            (
                "nested_block_unused_gid_no_varid_collision",
                r#"
import std.nn.gpu
@gpu.kernel
pub fn bad_nested_block_write(inout out List[Float32]) {
    let idx Int = {
        let x = 0
        let _ = {
            let unused = gpu_global_id_x() as Int
            unused
        }
        x
    }
    out[idx] = 1.0 as Float32
}
"#,
            ),
            (
                "nested_block_direct_unused_gid_no_varid_collision",
                r#"
import std.nn.gpu
@gpu.kernel
pub fn bad_nested_block_write_direct(inout out List[Float32]) {
    let idx Int = {
        let x = 0
        {
            let unused = gpu_global_id_x() as Int
            let _ = unused
        }
        x
    }
    out[idx] = 1.0 as Float32
}
"#,
            ),
            (
                "assign_index_eval_before_rhs_mutation",
                r#"
import std.nn.gpu
@gpu.kernel
pub fn bad_assign_eval_order(inout out List[Float32]) {
    var i = 0
    out[i] = {
        i = gpu_global_id_x() as Int
        1.0 as Float32
    }
}
"#,
            ),
        ];
        for (name, src) in race_cases {
            let rep = check_program(&parse(src).unwrap_or_else(|e| panic!("parse {}: {}", name, e)));
            assert!(
                !rep.ok && rep.diagnostics.iter().any(|d| d.code == "E0843"),
                "race case `{}` MUST be rejected with E0843, got {:?}",
                name,
                rep.diagnostics
            );
        }

        // 3. E0842: Divergent barriers in `else if`, `match`, nested exprs, early `return`,
        //    and loop-divergent `break`/`return` MUST all be rejected!
        let barrier_cases: &[(&str, &str)] = &[
            (
                "else_if_barrier",
                r#"
import std.nn.gpu
@gpu.kernel
pub fn bad_else_if(inout out List[Float32], n UInt32) {
    let i = gpu_global_id_x()
    if (n as Int) == 0 {
        out[i] = 0.0 as Float32
    } else if i < (n as Int) {
        let _ = gpu_barrier()
        out[i] = 1.0 as Float32
    }
}
"#,
            ),
            (
                "match_barrier",
                r#"
import std.nn.gpu
@gpu.kernel
pub fn bad_match(inout out List[Float32]) {
    let i = gpu_global_id_x()
    match i {
        0 => {
            let _ = gpu_barrier()
        }
        _ => {}
    }
    out[i] = 1.0 as Float32
}
"#,
            ),
            (
                "nested_expr_barrier",
                r#"
import std.nn.gpu
@gpu.kernel
pub fn bad_nested(inout out List[Float32], n UInt32) {
    let i = gpu_global_id_x()
    let v Float32 = if i < (n as Int) {
        let _ = gpu_barrier()
        1.0 as Float32
    } else {
        0.0 as Float32
    }
    out[i] = v
}
"#,
            ),
            (
                "after_divergent_early_return",
                r#"
import std.nn.gpu
@gpu.kernel
pub fn bad_early_ret(inout out List[Float32], n UInt32) {
    let i = gpu_global_id_x()
    if i >= (n as Int) {
        return
    }
    let _ = gpu_barrier()
    out[i] = 1.0 as Float32
}
"#,
            ),
            (
                "loop_with_divergent_break",
                r#"
import std.nn.gpu
@gpu.kernel
pub fn bad_loop_break(inout out List[Float32]) {
    let i = gpu_global_id_x()
    var k = 0
    while k < 4 {
        let _ = gpu_barrier()
        if i == k {
            break
        }
        k += 1
    }
    out[i] = 1.0 as Float32
}
"#,
            ),
            (
                "loop_with_divergent_return",
                r#"
import std.nn.gpu
@gpu.kernel
pub fn bad_loop_ret(inout out List[Float32]) {
    let i = gpu_global_id_x()
    var k = 0
    while k < 4 {
        let _ = gpu_barrier()
        if i == k {
            return
        }
        k += 1
    }
    out[i] = 1.0 as Float32
}
"#,
            ),
            (
                "multi_iter_two_backedge_loop_divergence",
                r#"
import std.nn.gpu
@gpu.kernel
pub fn bad_two_backedge_loop(inout out List[Float32]) {
    let lane = gpu_local_id_x()
    var limit = 2
    var next_limit = 2
    var i = 0
    while i < limit {
        let _ = gpu_barrier()
        limit = next_limit
        next_limit = lane + 1
        i += 1
    }
    out[gpu_global_id_x()] = 1.0 as Float32
}
"#,
            ),
            (
                "multi_iter_four_hop_chain_divergence",
                r#"
import std.nn.gpu
@gpu.kernel
pub fn bad_four_hop_loop(inout out List[Float32]) {
    let lane = gpu_local_id_x()
    var a = 0
    var b = 0
    var c = 0
    var d = 0
    var k = 0
    while k < 8 {
        if a > 0 {
            let _ = gpu_barrier()
        }
        a = b
        b = c
        c = d
        d = lane
        k += 1
    }
    out[gpu_global_id_x()] = 1.0 as Float32
}
"#,
            ),
            (
                "continue_backedge_divergence",
                r#"
import std.nn.gpu
@gpu.kernel
pub fn bad_continue_backedge(inout out List[Float32]) {
    let lane = gpu_local_id_x()
    var x = 0
    var k = 0
    while k < 4 {
        if x > 0 {
            let _ = gpu_barrier()
        }
        if k == 1 {
            x = lane
            k += 1
            continue
        }
        x = 0
        k += 1
    }
    out[gpu_global_id_x()] = 1.0 as Float32
}
"#,
            ),
            (
                "shared_mem_tainted_barrier",
                r#"
import std.nn.gpu
@gpu.kernel
pub fn bad_shared_mem_taint(inout out List[Float32]) {
    var tile = gpu_shared_f32(16)
    let lane = gpu_local_id_x()
    tile[0] = lane as Float32
    if tile[0] > (0.0 as Float32) {
        let _ = gpu_barrier()
    }
    out[gpu_global_id_x()] = tile[0]
}
"#,
            ),
            (
                "unanalyzed_helper_cond_barrier",
                r#"
import std.nn.gpu
pure fn mystery(x Int) Int { x + 1 }

@gpu.kernel
pub fn bad_helper_cond_barrier(inout out List[Float32]) {
    if mystery(0) > 0 {
        let _ = gpu_barrier()
    }
    out[gpu_global_id_x()] = 1.0 as Float32
}
"#,
            ),
            (
                "shadow_let_in_both_if_else_branches",
                r#"
import std.nn.gpu
@gpu.kernel
pub fn shadow_scope(flag UInt32) {
    let lane = gpu_local_id_x() as Int
    if flag == (0 as UInt32) {
        let lane = 0
    } else {
        let lane = 0
    }
    if lane == 0 {
        let _ = gpu_barrier()
    }
}
"#,
            ),
            (
                "shadow_let_in_inner_block",
                r#"
import std.nn.gpu
@gpu.kernel
pub fn shadow_block_scope() {
    let lane = gpu_local_id_x() as Int
    {
        let lane = 0
        let _ = lane
    }
    if lane == 0 {
        let _ = gpu_barrier()
    }
}
"#,
            ),
            (
                "shadow_let_in_one_branch_assign_in_other",
                r#"
import std.nn.gpu
@gpu.kernel
pub fn shadow_then_assign_else(flag UInt32) {
    var lane = gpu_local_id_x() as Int
    if flag == (0 as UInt32) {
        let lane = 0
        let _ = lane
    } else {
        lane = 0
    }
    if lane == 0 {
        let _ = gpu_barrier()
    }
}
"#,
            ),
            (
                "shadow_for_binding_preserves_outer_lane",
                r#"
import std.nn.gpu
@gpu.kernel
pub fn shadow_for_scope() {
    let lane = gpu_local_id_x() as Int
    for lane in 0..4 {
        let _ = lane
    }
    if lane == 0 {
        let _ = gpu_barrier()
    }
}
"#,
            ),
            (
                "shadow_match_pattern_preserves_outer_lane",
                r#"
import std.nn.gpu
@gpu.kernel
pub fn shadow_match_scope(flag UInt32) {
    let lane = gpu_local_id_x() as Int
    match flag as Int {
        lane => { let _ = lane }
    }
    if lane == 0 {
        let _ = gpu_barrier()
    }
}
"#,
            ),
            (
                "divergent_branch_const_assign_outer_var",
                r#"
import std.nn.gpu
@gpu.kernel
pub fn divergent_const_assign() {
    let lane = gpu_local_id_x() as Int
    var x = 0
    if lane == 0 {
        x = 1
    } else {
        x = 2
    }
    if x == 1 {
        let _ = gpu_barrier()
    }
}
"#,
            ),
            (
                "block_expr_shadow_let_reading_outer_lane",
                r#"
import std.nn.gpu
@gpu.kernel
pub fn block_expr_reads_outer_lane() {
    let lane = gpu_local_id_x() as Int
    let v = {
        let x = lane
        x
    }
    if v == 0 {
        let _ = gpu_barrier()
    }
}
"#,
            ),
            (
                "nested_block_unused_zero_no_varid_collision",
                r#"
import std.nn.gpu
@gpu.kernel
pub fn bad_nested_block_barrier() {
    let v Int = {
        let x = gpu_local_id_x() as Int
        {
            let unused = 0
            let _ = unused
        }
        x
    }
    if v == 0 {
        let _ = gpu_barrier()
    }
}
"#,
            ),
            (
                "nested_block_let_unused_zero_no_varid_collision",
                r#"
import std.nn.gpu
@gpu.kernel
pub fn bad_nested_block_let_barrier() {
    let v Int = {
        let x = gpu_local_id_x() as Int
        let _ = {
            let unused = 0
            unused
        }
        x
    }
    if v == 0 {
        let _ = gpu_barrier()
    }
}
"#,
            ),
            (
                "opaque_diff_not_simplified_to_zero",
                r#"
import std.nn.gpu
@gpu.kernel
pub fn bad_opaque_sub_barrier(a List[Float32]) {
    let lane = gpu_local_id_x() as Int
    let d = a[lane] - a[lane + 1]
    if d == (0.0 as Float32) {
        let _ = gpu_barrier()
    }
}
"#,
            ),
            (
                "short_circuit_and_divergent_barrier",
                r#"
import std.nn.gpu
@gpu.kernel
pub fn bad_short_circuit_barrier() {
    let lane = gpu_local_id_x() as Int
    let _ = (lane == 0) && {
        let _ = gpu_barrier()
        true
    }
}
"#,
            ),
            (
                "short_circuit_and_divergent_mutation",
                r#"
import std.nn.gpu
@gpu.kernel
pub fn bad_short_circuit_mutation() {
    let lane = gpu_local_id_x() as Int
    var x = 0
    let _ = (lane == 0) && {
        x = 1
        true
    }
    if x == 1 {
        let _ = gpu_barrier()
    }
}
"#,
            ),
        ];
        for (name, src) in barrier_cases {
            let rep = check_program(&parse(src).unwrap_or_else(|e| panic!("parse {}: {}", name, e)));
            assert!(
                !rep.ok && rep.diagnostics.iter().any(|d| d.code == "E0842"),
                "barrier case `{}` MUST be rejected with E0842, got {:?}",
                name,
                rep.diagnostics
            );
            assert!(
                !rep.proofs.iter().any(|p| p.obligation.contains("barrier-uniformity")),
                "barrier case `{}` MUST NOT emit barrier-uniformity proof, got {:?}",
                name,
                rep.proofs
            );
        }

        // 3b. Positive control: block expression shadowing `lane = 0` produces a uniform `v == 0`.
        let uniform_shadow_block = r#"
import std.nn.gpu
@gpu.kernel
pub fn ok_shadow_block_expr(inout out List[Float32]) {
    let lane = gpu_local_id_x() as Int
    let v Int = {
        let lane = 0
        lane
    }
    if v == 0 {
        let _ = gpu_barrier()
    }
    out[gpu_global_id_x()] = lane as Float32
}
"#;
        let ok_sb = check_program(&parse(uniform_shadow_block).expect("parse ok_shadow_block_expr"));
        assert!(
            ok_sb.ok && ok_sb.proofs.iter().any(|p| p.obligation.contains("barrier-uniformity")),
            "expected shadowed constant block expr to pass E0842 with barrier-uniformity proof, got diags={:?} proofs={:?}",
            ok_sb.diagnostics,
            ok_sb.proofs
        );

        // 4. Unanalyzed callee inside `@gpu.kernel`: MUST NOT falsely claim `workgroup-uniform barriers`.
        let unproved_src = r#"
import std.nn.gpu
pure fn helper_scale(x Float32) Float32 { x * (2.0 as Float32) }

@gpu.kernel
pub fn unproved_helper_kernel(x List[Float32], inout out List[Float32]) {
    let i = gpu_global_id_x()
    out[i] = helper_scale(x[i])
}
"#;
        let unproved_rep = check_program(&parse(unproved_src).expect("parse unproved helper kernel"));
        assert!(
            !unproved_rep
                .proofs
                .iter()
                .any(|p| p.obligation.contains("barrier-uniformity")),
            "kernel with unanalyzed callee MUST NOT claim workgroup-uniform barriers, got {:?}",
            unproved_rep.proofs
        );
    }

    #[test]
    fn proves_list_filled_and_push_loop_ensures_lengths_and_rejects_false_postcondition() {
        let ok_src = r#"
pub pure fn fill_zeros(m Int, n Int) List[Float]
    requires m > 0 && n > 0
    ensures len(result) == m * n
{
    let total = m * n
    var out = list_filled(total, 0.0)
    var i = 0
    while i < total {
        out[i] = 1.0
        i += 1
    }
    out
}

pub pure fn map_scale(x List[Float], s Float) List[Float]
    ensures len(result) == len(x)
{
    let n = len(x)
    var out List[Float] = []
    var i = 0
    while i < n
        invariant i >= 0 && i <= n && len(out) == i
    {
        out = push(out, x[i] * s)
        i += 1
    }
    out
}

pub pure fn chain_scale(x List[Float]) List[Float]
    ensures len(result) == len(x)
{
    let y = map_scale(x, 2.0)
    map_scale(y, 0.5)
}
"#;
        let ok_rep = check_program(&parse(ok_src).expect("parse ok list length ensures"));
        assert!(
            ok_rep.ok,
            "expected list_filled, push-loop, and chained list-length ensures to verify cleanly, got {:?}",
            ok_rep.diagnostics
        );

        let bad_src = r#"
pub pure fn wrong_len(x List[Float]) List[Float]
    ensures len(result) == len(x) + 1
{
    let n = len(x)
    var out List[Float] = []
    var i = 0
    while i < n
        invariant i >= 0 && i <= n && len(out) == i
    {
        out = push(out, x[i])
        i += 1
    }
    out
}
"#;
        let bad_rep = check_program(&parse(bad_src).expect("parse bad list length ensures"));
        assert!(
            !bad_rep.ok && bad_rep.diagnostics.iter().any(|d| d.code == "V1004" || d.code == "V1005"),
            "false `len(result) == len(x) + 1` postcondition MUST be rejected, got {:?}",
            bad_rep.diagnostics
        );
    }

    #[test]
    fn p1_fairness_liveness_none_wf_sf_parameter_scope_and_self_loop_soundness() {
        // 1. Direct regression for `check_liveness_leads_to` on an infinite self-loop in ¬goal
        //    (previously falsely passed under reverse-BFS `AG EF Q`!).
        let self_loop_res = check_liveness_leads_to(
            "SelfLoopInPending",
            0i64,
            |&s| s == 0,
            |&s| s == 1,
            |&s| {
                if s == 0 {
                    vec![("RetrySelf".into(), 0), ("Finish".into(), 1)]
                } else {
                    vec![]
                }
            },
        );
        assert!(
            !self_loop_res.passed,
            "infinite self-loop `0 -> 0` in ¬goal MUST fail liveness: {:?}",
            self_loop_res
        );
        assert!(
            self_loop_res.counterexample_trace.iter().any(|x| x == "RetrySelf"),
            "counterexample must exhibit the self-loop edge: {:?}",
            self_loop_res.counterexample_trace
        );

        // 2. 3-way `None` vs `WF` vs `SF` separation on a Crash/Recover/Finish StateMachine
        //    (exact match to TLA+ `Pending <-> Crashed`, `Finish` enabled only in `Pending`):
        //    - None: fails with `<STUTTER>`
        //    - WF(Recover) + WF(Finish): fails with cycle `[Crash, Recover]` (Finish not continuously enabled!)
        //    - WF(Recover) + SF(Finish): PROVED ExhaustiveInModel!
        let wf_sf_src = r#"
import std.verify
enum Phase { Pending, Crashed, Done }
enum Ev { Crash, Recover, Finish }
enum Rej { Disabled }

record RetryJob {
    phase Phase
}

pure fn is_pending(p Phase) Bool {
    match p { Pending => true, _ => false }
}

pure fn is_crashed(p Phase) Bool {
    match p { Crashed => true, _ => false }
}

pure fn is_done(s RetryJob) Bool {
    match s.phase { Done => true, _ => false }
}

impl RetryJob {
    pure fn step(self, ev Ev) Result[RetryJob, Rej] {
        match ev {
            Crash => if is_pending(self.phase) { Ok(RetryJob { phase = Crashed }) } else { Err(Disabled) }
            Recover => if is_crashed(self.phase) { Ok(RetryJob { phase = Pending }) } else { Err(Disabled) }
            Finish => if is_pending(self.phase) { Ok(RetryJob { phase = Done }) } else { Err(Disabled) }
        }
    }
}

pure fn init_job() RetryJob { RetryJob { phase = Pending } }
pure fn job_events() List[Ev] { [Crash, Recover, Finish] }

@verify.model_check(
    init = init_job,
    events = job_events,
    eventually = [is_done],
    expect_violation = "eventually::is_done"
)
pure fn check_unfair_fails_stutter() Bool { true }

@verify.model_check(
    init = init_job,
    events = job_events,
    eventually = [is_done],
    weak_fair = [Recover, Finish],
    expect_violation = "eventually::is_done"
)
pure fn check_wf_still_starves_finish_via_crash_cycle() Bool { true }

@verify.model_check(
    init = init_job,
    events = job_events,
    eventually = [is_done],
    weak_fair = [Recover],
    strong_fair = [Finish]
)
pure fn check_sf_proves_liveness() Bool { true }
"#;
        let wf_sf_prog = parse(wf_sf_src).expect("parse wf_sf_src");
        let wf_sf_rep = check_program(&wf_sf_prog);
        assert!(
            wf_sf_rep.ok,
            "3-way None/WF/SF program must verify cleanly: {:?}",
            wf_sf_rep.diagnostics
        );
        let mc = check_program_protocols(&wf_sf_prog);
        assert!(mc.ok, "3-way None/WF/SF modelcheck failed: {:?}", mc.cases);
        let c_unfair = mc.cases.iter().find(|c| c.case_name == "check_unfair_fails_stutter").unwrap();
        assert_eq!(c_unfair.verdict, ModelCheckVerdict::CounterexampleFound);
        assert!(c_unfair.counterexample_cycle_events.is_empty(), "unfair must fail via stuttering");
        assert!(c_unfair.counterexample_trace.contains(&"<STUTTER>".to_string()));

        let c_wf = mc.cases.iter().find(|c| c.case_name == "check_wf_still_starves_finish_via_crash_cycle").unwrap();
        assert_eq!(c_wf.verdict, ModelCheckVerdict::CounterexampleFound);
        assert!(
            c_wf.counterexample_cycle_events.contains(&"Crash".to_string())
                && c_wf.counterexample_cycle_events.contains(&"Recover".to_string()),
            "WF must find concrete [Crash, Recover] lasso cycle, got {:?}",
            c_wf.counterexample_cycle_events
        );

        let c_sf = mc.cases.iter().find(|c| c.case_name == "check_sf_proves_liveness").unwrap();
        assert_eq!(c_sf.verdict, ModelCheckVerdict::ExhaustiveInModel);
        assert!(c_sf.passed);

        // 3. Existential `WF(∃ x: Step(x))` (`weak_fair = [Step]`) vs
        //    Universal `∀ x: WF(Step(x))` (`weak_fair = [each(Step)]`) parameter-scope separation!
        let param_src = r#"
import std.verify
enum TaskEv { Step(Int), Reset1 }
enum TaskRej { Nope }

record TwoTasks {
    t1 Bool
    t2 Bool
}

impl TwoTasks {
    pure fn step(self, ev TaskEv) Result[TwoTasks, TaskRej] {
        match ev {
            Step(id) => {
                if id == 1 && !self.t1 && !self.t2 {
                    Ok(TwoTasks { t1 = true, t2 = self.t2 })
                } else if id == 2 && !self.t2 {
                    Ok(TwoTasks { t1 = self.t1, t2 = true })
                } else {
                    Err(Nope)
                }
            }
            Reset1 => {
                if self.t1 && !self.t2 {
                    Ok(TwoTasks { t1 = false, t2 = self.t2 })
                } else {
                    Err(Nope)
                }
            }
        }
    }
}

pure fn init_tasks() TwoTasks { TwoTasks { t1 = false, t2 = false } }
pure fn task_events() List[TaskEv] { [Step(1), Step(2), Reset1] }
pure fn task2_done(s TwoTasks) Bool { s.t2 }

@verify.model_check(
    init = init_tasks,
    events = task_events,
    eventually = [task2_done],
    weak_fair = [Step, Reset1],
    expect_violation = "eventually::task2_done"
)
pure fn existential_wf_allows_task2_starvation() Bool { true }

@verify.model_check(
    init = init_tasks,
    events = task_events,
    eventually = [task2_done],
    weak_fair = [each(Step)]
)
pure fn universal_wf_proves_task2_progress() Bool { true }
"#;
        let param_prog = parse(param_src).expect("parse param_src");
        let param_rep = check_program(&param_prog);
        assert!(
            param_rep.ok,
            "existential vs universal WF program failed: {:?}",
            param_rep.diagnostics
        );
        let pmc = check_program_protocols(&param_prog);
        assert!(pmc.ok, "existential vs universal WF modelcheck failed: {:?}", pmc.cases);
        let c_ex = pmc.cases.iter().find(|c| c.case_name == "existential_wf_allows_task2_starvation").unwrap();
        assert_eq!(c_ex.verdict, ModelCheckVerdict::CounterexampleFound);
        assert!(
            c_ex.counterexample_cycle_events.contains(&"Step(1)".to_string())
                && c_ex.counterexample_cycle_events.contains(&"Reset1".to_string()),
            "existential WF must starve Step(2) via [Step(1), Reset1] cycle: {:?}",
            c_ex.counterexample_cycle_events
        );
        let c_univ = pmc.cases.iter().find(|c| c.case_name == "universal_wf_proves_task2_progress").unwrap();
        assert_eq!(c_univ.verdict, ModelCheckVerdict::ExhaustiveInModel);
        assert!(c_univ.passed);

        // 4. Fail-closed on typo / unknown fairness target -> Unknown + E0951!
        let bad_fair_src = r#"
import std.verify
enum MiniEv { Go }
enum MiniRej { No }
record Mini { done Bool }
impl Mini {
    pure fn step(self, ev MiniEv) Result[Mini, MiniRej] {
        match ev { Go => if !self.done { Ok(Mini { done = true }) } else { Err(No) } }
    }
}
pure fn mini_init() Mini { Mini { done = false } }
pure fn mini_evs() List[MiniEv] { [Go] }
pure fn mini_done(m Mini) Bool { m.done }

@verify.model_check(init = mini_init, events = mini_evs, eventually = [mini_done], weak_fair = [TypoAction])
pure fn bad_fair_check() Bool { true }
"#;
        let bad_fair_prog = parse(bad_fair_src).expect("parse bad_fair_src");
        let bad_fair_mc = check_program_protocols(&bad_fair_prog);
        assert!(!bad_fair_mc.ok);
        assert_eq!(bad_fair_mc.cases[0].verdict, ModelCheckVerdict::Unknown);
        let bad_fair_v = check_program(&bad_fair_prog);
        assert!(
            !bad_fair_v.ok && bad_fair_v.diagnostics.iter().any(|d| d.code == "E0951"),
            "unknown fairness target must fail closed with E0951: {:?}",
            bad_fair_v.diagnostics
        );
    }

    #[test]
    fn p0_modelcheck_negative_control_vs_fault_traversed_semantics() {
        // 1. Exact user repro: standalone `@verify.model_check(..., expect_violation = "non_neg")`
        //    with NO paired baseline and Init ALREADY violating `non_neg` (0 steps executed).
        //    `expect_violation` accurately means "found specified counterexample", so
        //    `passed == true` AND `fault_traversed == None` (NEVER fabricated `Some(true)`!).
        let init_broken_standalone = r#"
import std.verify
enum Ev { Inc }
enum Rej { No }
record Counter { n Int }
impl Counter {
    pure fn step(self, ev Ev) Result[Counter, Rej] {
        match ev { Inc => Ok(Counter { n = self.n + 1 }) }
    }
}
pure fn bad_init() Counter { Counter { n = -1 } }
pure fn evs() List[Ev] { [Inc] }
pure fn non_neg(c Counter) Bool { c.n >= 0 }

@verify.model_check(init = bad_init, events = evs, invariants = [non_neg], expect_violation = "non_neg", max_states = 16)
pure fn only_negative_init_violates() Bool { true }
"#;
        let p1 = parse(init_broken_standalone).unwrap();
        let mc1 = check_program_protocols(&p1);
        assert!(mc1.ok, "standalone expect_violation finding Init violation must pass as expected-counterexample: {:?}", mc1.cases);
        let c1 = &mc1.cases[0];
        assert_eq!(c1.verdict, ModelCheckVerdict::CounterexampleFound);
        assert!(c1.passed);
        assert_eq!(c1.violated_invariant.as_deref(), Some("non_neg"));
        assert!(c1.counterexample_events.is_empty(), "0 steps executed at Init");
        assert_eq!(
            c1.fault_traversed, None,
            "standalone expect_violation without paired baseline MUST NOT claim fault_traversed=Some(true)"
        );

        // 2. Paired `baseline = safe_base` where mutated Init ALREADY violates `non_neg` (0 steps!):
        //    MUST FAIL with `fault_traversed == Some(false)` because no fault step was ever traversed!
        let paired_init_broken = r#"
import std.verify
enum Ev { Inc, FaultDec }
enum Rej { No }
record Counter { n Int }
impl Counter {
    pure fn step(self, ev Ev) Result[Counter, Rej] {
        match ev {
            Inc => if self.n < 2 { Ok(Counter { n = self.n + 1 }) } else { Err(No) }
            FaultDec => Ok(Counter { n = self.n - 1 })
        }
    }
}
pure fn good_init() Counter { Counter { n = 0 } }
pure fn bad_init() Counter { Counter { n = -1 } }
pure fn safe_evs() List[Ev] { [Inc] }
pure fn fault_evs() List[Ev] { [Inc, FaultDec] }
pure fn non_neg(c Counter) Bool { c.n >= 0 }

@verify.model_check(init = good_init, events = safe_evs, invariants = [non_neg], max_states = 16)
pure fn safe_base() Bool { true }

@verify.model_check(baseline = safe_base, init = bad_init, events = fault_evs, invariants = [non_neg], expect_violation = "non_neg", max_states = 16)
pure fn paired_bad_init_0_steps() Bool { true }
"#;
        let p2 = parse(paired_init_broken).unwrap();
        let mc2 = check_program_protocols(&p2);
        assert!(!mc2.ok, "paired negative control violating at Init (0 steps) MUST fail");
        let c2 = mc2.cases.iter().find(|c| c.case_name == "paired_bad_init_0_steps").unwrap();
        assert_eq!(c2.verdict, ModelCheckVerdict::CounterexampleFound);
        assert!(!c2.passed);
        assert_eq!(c2.fault_traversed, Some(false));
        assert!(!check_program(&p2).ok, "taut check must fail closed");

        // 3. Paired `baseline = safe_base, fault_action = UnusedFault` where a DIFFERENT action breaks `non_neg`:
        //    MUST FAIL with `fault_traversed == Some(false)` because `UnusedFault` was never executed!
        let paired_wrong_fault = r#"
import std.verify
enum Ev { Inc, OtherBug, UnusedFault }
enum Rej { No }
record Counter { n Int }
impl Counter {
    pure fn step(self, ev Ev) Result[Counter, Rej] {
        match ev {
            Inc => if self.n < 2 { Ok(Counter { n = self.n + 1 }) } else { Err(No) }
            OtherBug => Ok(Counter { n = -5 })
            UnusedFault => if self.n == 99 { Ok(Counter { n = -9 }) } else { Err(No) }
        }
    }
}
pure fn good_init() Counter { Counter { n = 0 } }
pure fn safe_evs() List[Ev] { [Inc] }
pure fn bug_evs() List[Ev] { [Inc, OtherBug, UnusedFault] }
pure fn non_neg(c Counter) Bool { c.n >= 0 }

@verify.model_check(init = good_init, events = safe_evs, invariants = [non_neg], max_states = 16)
pure fn safe_base() Bool { true }

@verify.model_check(baseline = safe_base, fault_action = UnusedFault, init = good_init, events = bug_evs, invariants = [non_neg], expect_violation = "non_neg", max_states = 16)
pure fn paired_unhit_fault_action() Bool { true }
"#;
        let p3 = parse(paired_wrong_fault).unwrap();
        let mc3 = check_program_protocols(&p3);
        assert!(!mc3.ok);
        let c3 = mc3.cases.iter().find(|c| c.case_name == "paired_unhit_fault_action").unwrap();
        assert!(!c3.passed);
        assert_eq!(c3.fault_traversed, Some(false));

        // 4. Paired `baseline = capped_base` where baseline hits state budget (`Unknown`):
        //    paired fault MUST fail closed with `Unknown` and `fault_traversed == Some(false)`!
        let paired_unknown_base = r#"
import std.verify
enum Ev { Inc, FaultDec }
enum Rej { No }
record Counter { n Int }
impl Counter {
    pure fn step(self, ev Ev) Result[Counter, Rej] {
        match ev {
            Inc => if self.n < 10 { Ok(Counter { n = self.n + 1 }) } else { Err(No) }
            FaultDec => Ok(Counter { n = self.n - 1 })
        }
    }
}
pure fn good_init() Counter { Counter { n = 0 } }
pure fn safe_evs() List[Ev] { [Inc] }
pure fn fault_evs() List[Ev] { [Inc, FaultDec] }
pure fn non_neg(c Counter) Bool { c.n >= 0 }

@verify.model_check(init = good_init, events = safe_evs, invariants = [non_neg], max_states = 2)
pure fn capped_base() Bool { true }

@verify.model_check(baseline = capped_base, fault_action = FaultDec, init = good_init, events = fault_evs, invariants = [non_neg], expect_violation = "non_neg", max_states = 16)
pure fn paired_against_incomplete_base() Bool { true }
"#;
        let p4 = parse(paired_unknown_base).unwrap();
        let mc4 = check_program_protocols(&p4);
        assert!(!mc4.ok);
        let c4 = mc4.cases.iter().find(|c| c.case_name == "paired_against_incomplete_base").unwrap();
        assert_eq!(c4.verdict, ModelCheckVerdict::Unknown);
        assert!(!c4.passed);
        assert_eq!(c4.fault_traversed, Some(false));

        // 5. Valid paired baseline (`ExhaustiveInModel` PASS) + genuine fault step hit:
        //    PASSES with `fault_traversed == Some(true)`!
        let paired_valid = paired_unknown_base.replace("max_states = 2", "max_states = 32");
        let p5 = parse(&paired_valid).unwrap();
        let mc5 = check_program_protocols(&p5);
        assert!(mc5.ok, "valid paired baseline + fault must pass: {:?}", mc5.cases);
        let c5 = mc5.cases.iter().find(|c| c.case_name == "paired_against_incomplete_base").unwrap();
        assert_eq!(c5.verdict, ModelCheckVerdict::CounterexampleFound);
        assert!(c5.passed);
        assert_eq!(c5.fault_traversed, Some(true));
        assert_eq!(c5.counterexample_events, vec!["FaultDec".to_string()]);
    }

    #[test]
    fn executable_state_machine_and_lock_lattice_repo_examples_verify_cleanly() {
        let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap();
        let prog = taut_syntax::load_package(
            &repo_root.join("examples/protocols/fenced_lease.taut"),
            taut_syntax::LoadMode::Production,
        )
        .expect("load fenced_lease.taut");
        let vrep = check_program(&prog);
        assert!(vrep.ok, "fenced_lease.taut must pass check_program: {:?}", vrep.diagnostics);
        let mc = check_program_protocols(&prog);
        assert!(mc.ok, "fenced_lease.taut must pass modelcheck: {:?}", mc.cases);
        assert!(mc.cases.len() >= 4, "expected lock lattice + state machine cases, got {:?}", mc.cases);
    }

    #[test]
    fn ghost_field_ever_settled_non_interference_and_modelcheck() {
        // 1. Contextual syntax disambiguation: ordinary records & impls need zero annotations,
        //    and even an ordinary field literally named `ghost Int` parses with `is_ghost == false`.
        let compat_src = r#"
pub record LegacyNamedGhost {
    ghost Int
    other Bool
}
pub fn use_legacy(r LegacyNamedGhost) Int {
    if r.other { r.ghost + 1 } else { r.ghost }
}
"#;
        let compat_prog = parse(compat_src).expect("parse field literally named ghost");
        let rec = compat_prog
            .items
            .iter()
            .find_map(|it| match it {
                taut_syntax::Item::Record(r) => Some(r),
                _ => None,
            })
            .unwrap();
        assert_eq!(rec.fields[0].name, "ghost");
        assert!(!rec.fields[0].is_ghost);
        let compat_rep = check_program(&compat_prog);
        assert!(compat_rep.ok, "legacy field named `ghost` must pass: {:?}", compat_rep.diagnostics);

        // 2. Real industrial protocol `examples/protocols/effect_budget_protocol.taut` with
        //    `ghost ever_settled Bool`: zero extra annotations on `impl StateMachine` or `record`,
        //    model checker still explores all 1,846 safe states AND catches reopen settled bug!
        let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap();
        let eb_path = repo_root.join("examples/protocols/effect_budget_protocol.taut");
        let eb_prog = taut_syntax::load_package(&eb_path, taut_syntax::LoadMode::Production)
            .expect("load effect_budget_protocol.taut");
        let eb_rec = eb_prog
            .items
            .iter()
            .find_map(|it| match it {
                taut_syntax::Item::Record(r) if r.name == "EffectBudget" => Some(r),
                _ => None,
            })
            .expect("EffectBudget record");
        assert_eq!(eb_rec.fields.len(), 17);
        assert_eq!(
            eb_rec.fields.iter().filter(|f| f.is_ghost).map(|f| f.name.as_str()).collect::<Vec<_>>(),
            vec!["ever_settled"]
        );
        let eb_rep = check_program(&eb_prog);
        assert!(eb_rep.ok, "effect_budget_protocol.taut failed verification: {:?}", eb_rep.diagnostics);
        let eb_mc = check_program_protocols(&eb_prog);
        assert!(eb_mc.ok, "effect_budget_protocol.taut modelcheck failed: {:?}", eb_mc.cases);
        let safe_case = eb_mc
            .cases
            .iter()
            .find(|c| c.case_name == "verify_effect_budget_safe")
            .unwrap();
        assert_eq!(safe_case.verdict, ModelCheckVerdict::ExhaustiveInModel);
        assert_eq!(safe_case.states_explored, 1846);
        let reopen_case = eb_mc
            .cases
            .iter()
            .find(|c| c.case_name == "verify_effect_budget_reopen_settled_bug_caught")
            .unwrap();
        assert!(reopen_case.passed);
        assert_eq!(reopen_case.verdict, ModelCheckVerdict::CounterexampleFound);
        assert_eq!(
            reopen_case.violated_invariant.as_deref(),
            Some("settled_reservation_never_reopens")
        );
        assert_eq!(reopen_case.fault_traversed, Some(true));

        // 3. Allowed pure ghost patterns: multi-step ghost local flowing strictly to ghost field
        //    + `ghost { assert ... }` + `@verify.model_check` invariant reading ghost field.
        let allowed_src = r#"
pub record Ledger {
    settled Bool
    hold Int
    @ghost ever_settled Bool
}
pub pure fn inv_no_reopen(s Ledger) Bool {
    if s.ever_settled { s.settled && s.hold == 0 } else { true }
}
pub pure fn init_ledger() Ledger {
    Ledger { settled = false, hold = 20, ever_settled = false }
}
pub pure fn settle(s Ledger) Ledger {
    let next_ever = s.ever_settled || true
    var next = s
    mutate next {
        next.settled = true
        next.hold = 0
        next.ever_settled = next_ever
    }
    ghost {
        assert next.ever_settled
    }
    next
}
"#;
        let allowed_prog = parse(allowed_src).expect("parse allowed ghost patterns");
        // Note: `inv_no_reopen` is NOT registered in `@verify.model_check` here, so test BOTH:
        // (a) unregistered `inv_no_reopen` MUST be rejected as a production function leaking ghost!
        let unreg_diags = taut_verify::ghost::check_ghost_field_non_interference(&allowed_prog);
        assert!(
            unreg_diags.iter().any(|d| d.code == "E0703" && d.message.contains("inv_no_reopen")),
            "unregistered pure fn returning ghost-dependent value must be rejected with E0703, got: {:?}",
            unreg_diags
        );
        // (b) When `inv_no_reopen` IS registered in `@verify.model_check`, it is allowed as spec-only!
        let allowed_with_mc = format!(
            "{allowed_src}\n@verify.model_check(init = init_ledger, invariants = [inv_no_reopen])\npub pure fn check_l() Bool {{ true }}\n"
        );
        let allowed_mc_prog = parse(&allowed_with_mc).expect("parse allowed with @verify.model_check");
        let allowed_diags = taut_verify::ghost::check_ghost_field_non_interference(&allowed_mc_prog);
        assert!(
            allowed_diags.is_empty(),
            "valid pure ghost update + @verify.model_check invariant must have 0 E0703 diagnostics, got: {:?}",
            allowed_diags
        );

        // 4. Non-interference negative controls: EVERY attempt for `ever_settled` to affect
        //    production branches, loops, non-ghost writes, return values, or effects MUST fail with E0703!
        let base_rec = r#"
import std.verify
pub record Ledger {
    settled Bool
    hold Int
    @ghost ever_settled Bool
}
pub pure fn inv_no_reopen(s Ledger) Bool {
    if s.ever_settled { s.settled && s.hold == 0 } else { true }
}
pub pure fn init_ledger() Ledger {
    Ledger { settled = false, hold = 20, ever_settled = false }
}
@verify.model_check(init = init_ledger, invariants = [inv_no_reopen])
pub pure fn spec_reg() Bool { true }
"#;
        let bad_cases: &[(&str, &str)] = &[
            (
                "production if branch on ghost field",
                r#"
pub fn bad_branch(s Ledger) Int {
    if s.ever_settled { 1 } else { 0 }
}
"#,
            ),
            (
                "production if statement mutating non-ghost field under ghost guard",
                r#"
pub fn bad_guard_write(s Ledger) Ledger {
    var next = s
    if s.ever_settled {
        mutate next {
            next.hold = 0
        }
    }
    next
}
"#,
            ),
            (
                "direct write of ghost field into non-ghost field",
                r#"
pub fn bad_direct_write(s Ledger) Ledger {
    var next = s
    mutate next {
        next.settled = s.ever_settled
    }
    next
}
"#,
            ),
            (
                "ghost field flowing into non-ghost RecordLit field",
                r#"
pub fn bad_record_lit(s Ledger) Ledger {
    Ledger { settled = s.ever_settled, hold = s.hold, ever_settled = s.ever_settled }
}
"#,
            ),
            (
                "indirect taint via local variable into production branch and write",
                r#"
pub fn bad_indirect_taint(s Ledger) Ledger {
    let flag = s.ever_settled
    let h = if flag { 0 } else { s.hold }
    var next = s
    mutate next {
        next.hold = h
    }
    next
}
"#,
            ),
            (
                "production match branch on ghost field",
                r#"
pub fn bad_match(s Ledger) Int {
    match s.ever_settled {
        true => 1
        false => 0
    }
}
"#,
            ),
            (
                "production while loop conditioned on ghost field",
                r#"
pub fn bad_while(s Ledger) Int {
    var i = 0
    while s.ever_settled && i < 1 {
        i += 1
    }
    i
}
"#,
            ),
            (
                "production main calling spec-only ghost-observing invariant in branch",
                r#"
pub fn main() Int {
    let s = init_ledger()
    if inv_no_reopen(s) { 1 } else { 0 }
}
"#,
            ),
            (
                "impure side-effecting call inside ghost field update",
                r#"
pub fn impure_side_effect() Bool {
    let _ = print(1)
    true
}
pub fn bad_impure_ghost_write(s Ledger) Ledger {
    var next = s
    mutate next {
        next.ever_settled = impure_side_effect()
    }
    next
}
"#,
            ),
            (
                "runtime assert depending on ghost field",
                r#"
pub fn bad_runtime_assert(s Ledger) Int {
    assert !s.ever_settled
    0
}
"#,
            ),
        ];

        for (label, snippet) in bad_cases {
            let full = format!("{base_rec}\n{snippet}");
            let p = parse(&full).unwrap_or_else(|e| panic!("parse failed for `{label}`: {e}"));
            let rep = check_program(&p);
            assert!(
                !rep.ok && rep.diagnostics.iter().any(|d| d.code == "E0703"),
                "non-interference negative control `{label}` MUST be rejected with E0703, got ok={} diags={:?}",
                rep.ok,
                rep.diagnostics
            );
        }
    }

    #[test]
    fn unified_state_machine_and_ghost_non_interference_across_repo() {
        let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap();

        for rel in [
            "examples/protocols/fenced_lease.taut",
            "examples/dast_os_kernel/kernel_v2.taut",
        ] {
            let prog = taut_syntax::load_package(
                &repo_root.join(rel),
                taut_syntax::LoadMode::Production,
            )
            .unwrap_or_else(|e| panic!("load {rel}: {e}"));
            let mc = check_program_protocols(&prog);
            assert!(mc.ok, "modelcheck failed for {rel}: {:?}", mc.cases);
        }

        // `@ghost` field non-interference on executable `StateMachine` (`E0703`)
        let ghost_ok = parse(r#"
import std.verify
pub enum Ev { Settle, Reopen }
pub enum Rej { Already }
pub record Hist {
    settled Bool
    hold Int
    @ghost ever_settled Bool
}
pub pure fn init_h() Hist { Hist { settled = false, hold = 20, ever_settled = false } }
pub pure fn safe_evs(s Hist) List[Ev] { [Settle] }
pub pure fn fault_evs(s Hist) List[Ev] { [Settle, Reopen] }
pub pure fn settled_never_reopens(s Hist) Bool { !s.ever_settled || (s.settled && s.hold == 0) }
@verify.model_check(name = "safe", init = init_h, events = safe_evs, invariants = [settled_never_reopens], max_states = 32)
@verify.model_check(name = "fault_reopen", baseline = safe, fault_action = Reopen, init = init_h, events = fault_evs, invariants = [settled_never_reopens], expect_violation = "settled_never_reopens", max_states = 32)
impl StateMachine for Hist {
    type Event = Ev
    type Rejection = Rej
    pub pure fn step(self, ev Ev) Result[Hist, Rej] {
        match ev {
            Settle => if !self.settled { Ok(Hist { settled = true, hold = 0, ever_settled = true }) } else { Err(Already) }
            Reopen => if self.settled { Ok(Hist { settled = false, hold = 20, ever_settled = self.ever_settled }) } else { Err(Already) }
        }
    }
}
"#).unwrap();
        let ok_rep = check_program(&ghost_ok);
        assert!(ok_rep.ok, "valid @ghost state machine must pass: {:?}", ok_rep.diagnostics);
        let ok_mc = check_program_protocols(&ghost_ok);
        assert!(ok_mc.ok && ok_mc.cases[1].fault_traversed == Some(true));

        let ghost_bad_guard = parse(r#"
pub record Hist {
    settled Bool
    @ghost ever_settled Bool
}
pub pure fn leak_guard(s Hist) Hist {
    if !s.ever_settled { Hist { settled = true, ever_settled = true } } else { s }
}
"#).unwrap();
        let pbg_rep = check_program(&ghost_bad_guard);
        assert!(
            !pbg_rep.ok && pbg_rep.diagnostics.iter().any(|d| d.code == "E0703"),
            "branching on @ghost field MUST fail with E0703, got: {:?}",
            pbg_rep.diagnostics
        );

        let ghost_bad_write = parse(r#"
pub record Hist {
    settled Bool
    @ghost ever_settled Bool
}
pub pure fn leak_write(s Hist) Hist {
    Hist { settled = s.ever_settled, ever_settled = true }
}
"#).unwrap();
        let pbw_rep = check_program(&ghost_bad_write);
        assert!(
            !pbw_rep.ok && pbw_rep.diagnostics.iter().any(|d| d.code == "E0703"),
            "writing @ghost field into non-ghost field MUST fail with E0703, got: {:?}",
            pbw_rep.diagnostics
        );
    }

    #[test]
    fn smt_prunes_unreferenced_pure_fns_and_avoids_spurious_fp_rlimit() {
        let prog = parse(
            r#"
pub pure fn float_helper(x Float) Float {
    x + 1.0
}
pub pure fn int_helper(n Int) Int {
    n + 1
}
"#,
        )
        .unwrap();
        let mut pure_fns = std::collections::BTreeMap::new();
        for item in &prog.items {
            if let taut_syntax::Item::Fn(f) = item {
                pure_fns.insert(f.name.clone(), f.clone());
            }
        }
        // Pure integer query should NOT emit `float_helper`, should NOT emit unused float var `unused_f`,
        // and should stay at `:rlimit 500000` (`uses_ieee_fp() == false`).
        let mut q_int = smt::SmtQuery::new(pure_fns.clone());
        q_int.declare_int("n");
        q_int.declare_f64("unused_f");
        q_int.premises.push("(>= n 0)".into());
        q_int.goal = "(>= (int_helper n) 1)".into();
        assert!(!q_int.uses_ieee_fp(), "integer query with unreferenced float helpers must not enable IEEE FP mode");
        let rendered_int = q_int.render_smtlib().unwrap();
        assert!(rendered_int.contains("(set-option :rlimit 500000)"), "got:\n{}", rendered_int);
        assert!(rendered_int.contains("(define-fun int_helper"), "got:\n{}", rendered_int);
        assert!(!rendered_int.contains("(define-fun float_helper"), "got:\n{}", rendered_int);
        assert!(!rendered_int.contains("(declare-const unused_f"), "got:\n{}", rendered_int);
        assert_eq!(q_int.solve(), smt::SmtOutcome::Proved);

        // Query actually calling `float_helper` MUST enable IEEE FP mode and emit `float_helper`.
        let mut q_fp = smt::SmtQuery::new(pure_fns);
        q_fp.declare_f64("x");
        q_fp.goal = "(= (float_helper x) (float_helper x))".into();
        assert!(q_fp.uses_ieee_fp(), "query referencing float pure fn must enable IEEE FP mode");
        let rendered_fp = q_fp.render_smtlib().unwrap();
        assert!(rendered_fp.contains("(set-option :rlimit 5000000)"), "got:\n{}", rendered_fp);
        assert!(rendered_fp.contains("(define-fun float_helper"), "got:\n{}", rendered_fp);
        assert!(!rendered_fp.contains("(define-fun int_helper"), "got:\n{}", rendered_fp);
    }

    #[test]
    fn matmul_operator_named_default_args_and_callable_ctor_sugar() {
        // 1. `@` operator with `requires`/`ensures` compile-time shape verification + chained `(x @ w1) @ w2`
        //    + `X @ W` uppercase ident disambiguation alongside versioned record literal `Order@v1 { ... }`
        let matmul_ok = parse(r#"
pub type Positive = Int where self >= 1
pub record Mat {
    rows Positive
    cols Positive
}
pub type Matrix[R Int, C Int] = Mat where self.rows == R && self.cols == C

impl Mat {
    pub pure fn matmul(self, rhs Mat) Mat
        requires self.cols == rhs.rows
        ensures result.rows == self.rows && result.cols == rhs.cols
    {
        Mat { rows = self.rows, cols = rhs.cols }
    }
}

pub pure fn proj(X Matrix[4, 8], W Matrix[8, 2]) Matrix[4, 2] {
    X @ W
}

pub pure fn chain(x Matrix[4, 8], w1 Matrix[8, 6], w2 Matrix[6, 2]) Matrix[4, 2] {
    let mid Matrix[4, 6] = x @ w1
    let direct Matrix[4, 2] = (x @ w1) @ w2
    let via_mid Matrix[4, 2] = mid @ w2
    let _ = direct
    via_mid
}

pub record Order { id Int }
pub pure fn make_order() Order@v1 {
    Order@v1 { id = 7 }
}
"#).unwrap();
        let rep = check_program(&matmul_ok);
        assert!(rep.ok, "valid @ matmul + versioned literal must verify: {:?}", rep.diagnostics);

        // 2. Mismatched `Matrix[4, 8] @ Matrix[6, 2]` MUST fail closed with E0440
        let matmul_bad = parse(r#"
pub type Positive = Int where self >= 1
pub record Mat {
    rows Positive
    cols Positive
}
pub type Matrix[R Int, C Int] = Mat where self.rows == R && self.cols == C

impl Mat {
    pub pure fn matmul(self, rhs Mat) Mat
        requires self.cols == rhs.rows
        ensures result.rows == self.rows && result.cols == rhs.cols
    {
        Mat { rows = self.rows, cols = rhs.cols }
    }
}

pub pure fn bad_proj(x Matrix[4, 8], w Matrix[6, 2]) Matrix[4, 2] {
    x @ w
}
"#).unwrap();
        let bad_rep = check_program(&matmul_bad);
        assert!(
            !bad_rep.ok && bad_rep.diagnostics.iter().any(|d| d.code == "E0440"),
            "mismatched Matrix[4, 8] @ Matrix[6, 2] MUST emit E0440, got: {:?}",
            bad_rep.diagnostics
        );

        // 3. `@` on type without `matmul` method MUST emit E0205
        let matmul_undef = parse("pub pure fn f(a Int, b Int) Int { a @ b }\n").unwrap();
        let undef_rep = check_program(&matmul_undef);
        assert!(
            !undef_rep.ok && undef_rep.diagnostics.iter().any(|d| d.code == "E0205"),
            "Int @ Int MUST emit E0205, got: {:?}",
            undef_rep.diagnostics
        );

        // 4. Named call args, default param values, record ctor `Type(...)`, and callable `obj(...)` + `self.field(...)`
        let pythonic_ok = parse(r#"
pub type Pos = Int where self >= 1

pub pure fn sub_pair(a Int, b Int = 5) Int
    ensures result == a - b
{
    a - b
}

pub record Affine {
    scale Pos
    bias  Int
}

impl Affine {
    pub pure fn new(scale Pos, bias Int = 0) Affine {
        Affine { scale = scale, bias = bias }
    }

    pub pure fn call(self, x Int, extra Int = 1) Int {
        self.scale * x + self.bias + extra
    }
}

pub record Pipeline {
    layer Affine
}

impl Pipeline {
    pub pure fn run(self, x Int) Int {
        self.layer(x, extra=2)
    }
}

pub type Seven = Int where self == 7
pub type Five  = Int where self == 5

pub pure fn driver() Int {
    let r1 Seven = sub_pair(b=3, a=10)
    let r2 Five  = sub_pair(10)
    let f = Affine(3, bias=4)
    let f2 = Affine(bias=1, scale=2)
    let p = Pipeline { layer = f }
    r1 + r2 + f(10) + f2(5, extra=0) + p.run(2)
}
"#).unwrap();
        let py_rep = check_program(&pythonic_ok);
        assert!(py_rep.ok, "named/default args + ctor + callable must verify: {:?}", py_rep.diagnostics);

        // 5. Named/default argument error cases MUST fail closed
        for (label, bad_src, expected_code) in [
            ("unknown named arg", "pub pure fn f(a Int, b Int = 1) Int { a + b }\npub pure fn g() Int { f(1, c=2) }\n", "E0202"),
            ("duplicate arg", "pub pure fn f(a Int, b Int = 1) Int { a + b }\npub pure fn g() Int { f(1, a=2) }\n", "E0202"),
            ("positional after named", "pub pure fn f(a Int, b Int = 1) Int { a + b }\npub pure fn g() Int { f(a=1, 2) }\n", "E0202"),
            ("missing required arg", "pub pure fn f(a Int, b Int = 1) Int { a + b }\npub pure fn g() Int { f(b=2) }\n", "E0202"),
            ("inout param with default", "pub pure fn f(inout a Int = 1) Int { a }\n", "E0202"),
            ("default violates refinement", "pub type Pos = Int where self >= 1\npub pure fn f(x Pos = 0) Int { x }\n", "E0410"),
        ] {
            let p = parse(bad_src).unwrap();
            let r = check_program(&p);
            assert!(
                !r.ok && r.diagnostics.iter().any(|d| d.code == expected_code),
                "case `{}` must fail with {}, got: {:?}",
                label,
                expected_code,
                r.diagnostics
            );
        }
    }

    #[test]
    fn static_function_and_method_overloading_and_polymorphic_print() {
        // 1. Free function overloads by parameter type + arity, method overloads in `impl`,
        //    named + default args with overloads, L0/SMT contracts on resolved overloads,
        //    and built-in polymorphic `print(...)` on Int/Float/Bool/Text.
        let ok_prog = parse(r#"
pub pure fn abs(n Int) Int
    ensures result >= 0
{
    if n < 0 { -n } else { n }
}

pub pure fn abs(x Float) Float {
    if x < 0.0 { -x } else { x }
}

pub pure fn min(a Int, b Int) Int
    ensures result <= a && result <= b
{
    if a <= b { a } else { b }
}

pub pure fn min(a Float, b Float) Float {
    if a <= b { a } else { b }
}

pub pure fn max(a Int, b Int) Int
    ensures result >= a && result >= b
{
    if a >= b { a } else { b }
}

pub pure fn max(a Float, b Float) Float {
    if a >= b { a } else { b }
}

pub pure fn clamp(x Int, lo Int, hi Int) Int
    requires lo <= hi
    ensures result >= lo && result <= hi
{
    if x < lo { lo } else if x > hi { hi } else { x }
}

pub pure fn clamp(x Float, lo Float, hi Float) Float
    requires lo <= hi
{
    if x < lo { lo } else if x > hi { hi } else { x }
}

pub pure fn sum(xs List[Int]) Int {
    var acc = 0
    var i = 0
    while i < len(xs) {
        acc += xs[i]
        i += 1
    }
    acc
}

pub pure fn sum(xs List[Float]) Float {
    var acc = 0.0
    var i = 0
    while i < len(xs) {
        acc += xs[i]
        i += 1
    }
    acc
}

pub record TensorBox {
    rows Int
    cols Int
    vals List[Float]
}

pub pure fn tensor(data List[Float]) TensorBox {
    TensorBox { rows = 1, cols = len(data), vals = data }
}

pub pure fn tensor(rows Int, cols Int, data List[Float]) TensorBox {
    TensorBox { rows = rows, cols = cols, vals = data }
}

pub record Scaler {
    factor Int
}

impl Scaler {
    pub pure fn scale(self, x Int, offset Int = 0) Int {
        self.factor * x + offset
    }

    pub pure fn scale(self, x Float, offset Float = 0.0) Float {
        int_to_float(self.factor) * x + offset
    }

    pub pure fn make(x Int) Scaler {
        Scaler { factor = x }
    }

    pub pure fn make(a Int, b Int) Scaler {
        Scaler { factor = a + b }
    }
}

pub type NonNeg = Int where self >= 0
pub type Clamped010 = Int where 0 <= self && self <= 10

pub fn driver() Int {
    let a NonNeg = abs(-7)
    let af Float = abs(-2.5)
    let m1 = min(10, 4)
    let m2 = max(10, 4)
    let mf = min(1.5, 2.5) + max(1.5, 2.5)
    let c Clamped010 = clamp(99, 0, 10)
    let cf = clamp(3.5, 0.0, 2.0)
    let si = sum([1, 2, 3, 4])
    let sf = sum([1.0, 2.5, 3.5])
    let t1 = tensor([1.0, 2.0, 3.0])
    let t2 = tensor(2, 2, [1.0, 2.0, 3.0, 4.0])
    let s1 = Scaler.make(3)
    let s2 = Scaler.make(1, 2)
    let v1 = s1.scale(5, offset=2)
    let v2 = s2.scale(2.5)
    print(a)
    print(af + mf + cf + sf + v2)
    print(true)
    print("hello taut")
    a + m1 + m2 + c + si + t1.cols + t2.rows + v1
}
"#).unwrap();
        let rep = check_program(&ok_prog);
        assert!(rep.ok, "overloading + polymorphic print must verify: {:?}", rep.diagnostics);

        // 2. Contract violation on resolved overload (`clamp(5, 10, 2)` violates `lo <= hi`) MUST emit E0440
        let bad_contract = parse(r#"
pub pure fn clamp(x Int, lo Int, hi Int) Int
    requires lo <= hi
    ensures result >= lo && result <= hi
{
    if x < lo { lo } else if x > hi { hi } else { x }
}
pub pure fn clamp(x Float, lo Float, hi Float) Float
    requires lo <= hi
{
    if x < lo { lo } else if x > hi { hi } else { x }
}
pub pure fn bad() Int {
    clamp(5, 10, 2)
}
"#).unwrap();
        let bc_rep = check_program(&bad_contract);
        assert!(
            !bc_rep.ok && bc_rep.diagnostics.iter().any(|d| d.code == "E0440"),
            "contract violation on resolved overload MUST emit E0440, got: {:?}",
            bc_rep.diagnostics
        );

        // 3. Negative controls: duplicate signature, no matching overload, ambiguous overload, bad print type/arity
        for (label, bad_src, expected_code) in [
            (
                "exact duplicate free fn signature",
                "pub pure fn dup(x Int) Int { x }\npub pure fn dup(y Int) Int { y + 1 }\n",
                "E0202",
            ),
            (
                "exact duplicate refinement-erased signature",
                "pub type Pos = Int where self >= 1\npub pure fn dup(x Int) Int { x }\npub pure fn dup(x Pos) Int { x }\n",
                "E0202",
            ),
            (
                "exact duplicate impl method signature",
                "pub record Boxed { v Int }\nimpl Boxed { pub pure fn f(self, x Int) Int { x }\npub pure fn f(self, y Int) Int { y } }\n",
                "E0202",
            ),
            (
                "no matching overload",
                "pub pure fn pick(x Int) Int { x }\npub pure fn pick(x Float) Float { x }\npub pure fn bad() Int { pick(true); 0 }\n",
                "E0202",
            ),
            (
                "ambiguous overload with default args",
                "pub pure fn amb(a Int, b Int = 1) Int { a + b }\npub pure fn amb(a Int, c Float = 1.0) Int { a }\npub pure fn bad() Int { amb(5) }\n",
                "E0202",
            ),
            (
                "ambiguous generic vs specialized overload",
                "pub pure fn pick[T](a T, b Int) Int { b }\npub pure fn pick[T](a Int, b T) Int { a }\npub pure fn bad() Int { pick(1, 2) }\n",
                "E0202",
            ),
            (
                "builtin print rejects unsupported record type",
                "pub record Foo { x Int }\npub fn bad() { print(Foo { x = 1 }) }\n",
                "E0205",
            ),
            (
                "builtin print rejects zero args",
                "pub fn bad() { print() }\n",
                "E0202",
            ),
        ] {
            let p = parse(bad_src).unwrap();
            let r = check_program(&p);
            assert!(
                !r.ok && r.diagnostics.iter().any(|d| d.code == expected_code),
                "case `{}` must fail with {}, got: {:?}",
                label,
                expected_code,
                r.diagnostics
            );
        }
    }

    #[test]
    fn strict_qualified_imports_variadic_functions_and_minimal_builtins() {
        // 1. Core global builtins stay intentionally minimal (<= 12) and math helpers stay out of builtins.
        let core = core_builtin_names();
        assert!(
            core.len() <= 12,
            "expected <= 12 core builtins, got {} ({:?})",
            core.len(),
            core
        );
        for non_builtin in [
            "min", "max", "round", "floor", "ceil", "abs", "clamp", "sqrt", "sum", "print_int",
        ] {
            assert!(
                builtin_tier(non_builtin).is_none(),
                "`{}` must live in std.math / library modules, not global builtins",
                non_builtin
            );
        }

        // 2. Variadic functions, methods, overload priority, multi-arg print, and per-element Z3 refinement proofs!
        let variadic_ok = r#"
pub type Positive = Int where self > 0

pub pure fn total(...xs Int) Int {
    var acc = 0
    for x in xs {
        acc = acc + x
    }
    acc
}

pub pure fn min_i(a Int, b Int) Int
    ensures result <= a && result <= b
{
    if a <= b { a } else { b }
}

pub pure fn min_i(first Int, ...rest Int) Int {
    var best = first
    for x in rest {
        if x < best { best = x }
    }
    best
}

pub pure fn pos_sum(...xs Positive) Int {
    var acc = 0
    for x in xs {
        acc = acc + x
    }
    acc
}

pub record Adder { base Int }
impl Adder {
    pub pure fn add_all(self, ...xs Int) Int {
        var acc = self.base
        for x in xs {
            acc = acc + x
        }
        acc
    }
}

pub fn demo() Int / io {
    let a = total()
    let b = total(1, 2, 3, 4)
    let m2 = min_i(10, 4)
    let m4 = min_i(10, 4, 9, 2)
    let ps = pos_sum(1, 2, 3)
    let adder = Adder { base = 100 }
    let m = adder.add_all(5, 6)
    print("results =", a, b, m2, m4, ps, m, true, 3.5)
    a + b + m2 + m4 + ps + m
}
"#;
        let rep = check_program(&parse(variadic_ok).unwrap());
        assert!(
            rep.ok,
            "variadic functions + multi-arg print must verify cleanly, got: {:?}",
            rep.diagnostics
        );

        // 3. Negative controls for variadics:
        //    (a) Refinement check MUST fire on EVERY variadic element (2nd arg `0` violates `Positive`!)
        let bad_ref = r#"
pub type Positive = Int where self > 0
pub pure fn pos_sum(...xs Positive) Int { len(xs) }
pub pure fn bad() Int { pos_sum(1, 0, 3) }
"#;
        let r_ref = check_program(&parse(bad_ref).unwrap());
        assert!(
            !r_ref.ok && r_ref.diagnostics.iter().any(|d| d.code == "E0410"),
            "variadic element violating Positive refinement must fail with E0410, got: {:?}",
            r_ref.diagnostics
        );

        //    (b) Variadic with leading required parameter rejects 0 args
        let bad_arity = r#"
pub pure fn min_i(first Int, ...rest Int) Int { first }
pub pure fn bad() Int { min_i() }
"#;
        let r_arity = check_program(&parse(bad_arity).unwrap());
        assert!(
            !r_arity.ok && r_arity.diagnostics.iter().any(|d| d.code == "E0202"),
            "min_i() with required first arg must fail with E0202, got: {:?}",
            r_arity.diagnostics
        );

        //    (c) Variadic rejects mismatched element type
        let bad_elem = r#"
pub pure fn total(...xs Int) Int { len(xs) }
pub pure fn bad() Int { total(1, "nope", 3) }
"#;
        let r_elem = check_program(&parse(bad_elem).unwrap());
        assert!(
            !r_elem.ok && r_elem.diagnostics.iter().any(|d| d.code == "E0205"),
            "variadic mismatched element type must fail with E0205, got: {:?}",
            r_elem.diagnostics
        );

        //    (d) Global `min` / `max` / `round` / `print_int` are NOT global builtins
        for call_src in [
            "pub pure fn bad() Int { min(1, 2) }",
            "pub pure fn bad() Int { max(1, 2) }",
            "pub pure fn bad() Float { round(3.7) }",
            "pub fn bad() { print_int(1) }",
        ] {
            let r = check_program(&parse(call_src).unwrap());
            assert!(
                !r.ok && r.diagnostics.iter().any(|d| d.code == "E0201"),
                "`{}` must fail with E0201 (not a global builtin), got: {:?}",
                call_src,
                r.diagnostics
            );
        }

        // 4. Strict default-qualified dotted imports (`import mod` -> `mod.sym` only; `E0108` on unqualified; `E0109` on legacy string path!)
        let tmp = std::env::temp_dir().join(format!("taut_strict_import_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        std::fs::write(
            tmp.join("helpers.taut"),
            r#"pub type Positive = Int where self > 0
pub pure fn double_pos(x Positive) Positive { x + x }
pub const BASE Positive = 10
"#,
        )
        .unwrap();

        // (a) Qualified access passes!
        let ok_qual = tmp.join("ok_qual.taut");
        std::fs::write(
            &ok_qual,
            r#"import helpers
pub pure fn run() helpers.Positive {
    let x helpers.Positive = helpers.BASE
    helpers.double_pos(x)
}
"#,
        )
        .unwrap();
        let prog_qual = taut_syntax::load_package(&ok_qual, taut_syntax::LoadMode::Production).unwrap();
        let r_qual = check_program(&prog_qual);
        assert!(r_qual.ok, "qualified import must pass: {:?}", r_qual.diagnostics);

        // (b) Alias, selective `{...}`, and glob `.*` all pass!
        let ok_forms = tmp.join("ok_forms.taut");
        std::fs::write(
            &ok_forms,
            r#"import helpers as h
pub pure fn a() h.Positive { h.double_pos(h.BASE) }
"#,
        )
        .unwrap();
        let r_alias = check_program(&taut_syntax::load_package(&ok_forms, taut_syntax::LoadMode::Production).unwrap());
        assert!(r_alias.ok, "aliased import must pass: {:?}", r_alias.diagnostics);

        let ok_sel = tmp.join("ok_sel.taut");
        std::fs::write(
            &ok_sel,
            r#"import helpers.{Positive, double_pos}
pub pure fn a(x Positive) Positive { double_pos(x) }
"#,
        )
        .unwrap();
        let r_sel = check_program(&taut_syntax::load_package(&ok_sel, taut_syntax::LoadMode::Production).unwrap());
        assert!(r_sel.ok, "selective import must pass: {:?}", r_sel.diagnostics);

        let ok_glob = tmp.join("ok_glob.taut");
        std::fs::write(
            &ok_glob,
            r#"import helpers.*
pub pure fn a() Positive { double_pos(BASE) }
"#,
        )
        .unwrap();
        let r_glob = check_program(&taut_syntax::load_package(&ok_glob, taut_syntax::LoadMode::Production).unwrap());
        assert!(r_glob.ok, "glob import must pass: {:?}", r_glob.diagnostics);

        // (c) Unqualified access with `import helpers` MUST FAIL with E0108 (both fn AND type AND const)!
        for (label, body) in [
            ("unqualified fn", "import helpers\npub pure fn bad() Int { double_pos(1) }\n"),
            ("unqualified type", "import helpers\npub pure fn bad(x Positive) Int { x }\n"),
            ("unqualified const", "import helpers\npub pure fn bad() Int { BASE }\n"),
            ("non-selected item", "import helpers.{Positive}\npub pure fn bad(x Positive) Int { double_pos(x) }\n"),
        ] {
            let f = tmp.join(format!("bad_{}.taut", label.replace(' ', "_")));
            std::fs::write(&f, body).unwrap();
            let prog = taut_syntax::load_package(&f, taut_syntax::LoadMode::Production).unwrap();
            let rep = check_program(&prog);
            assert!(
                !rep.ok && rep.diagnostics.iter().any(|d| d.code == "E0108"),
                "strict import case `{}` must fail with E0108, got: {:?}",
                label,
                rep.diagnostics
            );
        }

        // (d) Legacy string-path import `import "helpers.taut"` MUST FAIL with E0109!
        let bad_legacy = tmp.join("bad_legacy.taut");
        std::fs::write(&bad_legacy, "import \"helpers.taut\"\npub pure fn bad() Int { 1 }\n").unwrap();
        let err_legacy = taut_syntax::load_package(&bad_legacy, taut_syntax::LoadMode::Production).unwrap_err();
        assert!(
            err_legacy.contains("E0109"),
            "legacy string-path import must fail with E0109, got: {}",
            err_legacy
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn implicit_discard_must_use_and_linear_controls() {
        // 1. Positive controls:
        //    - Non-@must_use return values can be ignored cleanly in statements, Unit function tails
        //      (both omitted return type and explicit `Unit`), while/for/defer/if/match blocks.
        //    - `@must_use` types/functions/methods/externs & `Result[T, E]` can be handled or
        //      explicitly discarded via `discard <expr>` (or backwards-compat `let _ = <expr>`).
        //    - Contextual `discard` does NOT reserve `discard` as an identifier or function name.
        let ok_src = r#"
@must_use("check OS error code")
pub type Errno = Int

@must_use("status must be inspected")
pub record Status { code Int }

@must_use
pub enum IoFlag { Good, Bad }

pub type MyRes = Result[Int, Text]

@must_use("write count matters")
pub fn write_bytes(n Int) Int { n }

extern "C" {
    @must_use("check syscall rc")
    fn mock_sys_call(x Int) Int
}

pub interface Flusher {
    @must_use("flush errors must be checked")
    fn flush(self) Int
}

pub record Buf { sz Int }

impl Buf {
    @must_use
    pub fn reserve(self, n Int) Int { self.sz + n }
    pub fn len_val(self) Int { self.sz }
}

impl Flusher for Buf {
    fn flush(self) Int { self.sz }
}

pub fn make_text(tag Text) Text { "hello-" ++ tag }
pub fn make_int(x Int) Int { x + 1 }
pub fn fallible(ok Bool) Result[Int, Text] { if ok { Ok(42) } else { Err("boom") } }
pub fn get_errno() Errno { 0 }
pub fn get_status() Status { Status { code = 0 } }
pub fn get_flag() IoFlag { Good }
pub fn get_alias_res() MyRes { Ok(7) }

pub fn helper_implicit_unit_tail(x Int) {
    make_int(x)
    make_text("mid")
    make_text("tail")
}

pub fn helper_explicit_unit_tail(x Int) Unit {
    make_int(x)
    make_int(x + 2)
}

pub fn helper_discard_tail(b Buf, d dyn Flusher) Unit {
    discard fallible(true)
    discard get_errno()
    discard get_status()
    discard get_flag()
    discard get_alias_res()
    discard write_bytes(16)
    discard b.reserve(8)
    discard b.flush()
    discard d.flush()
    let _ = fallible(false)
    unsafe {
        discard mock_sys_call(1)
    }
    defer discard fallible(true)
    b.len_val()
    discard fallible(true)
}

pub fn discard(x Int) Int { x * 2 }

pub fn contextual_ident_ok(discard Int) Int {
    let a = discard + 1
    let b = discard - 1
    a + b
}

pub fn main() Int {
    helper_implicit_unit_tail(3)
    helper_explicit_unit_tail(4)
    let b = Buf { sz = 10 }
    helper_discard_tail(b, b)
    let v = discard(5) + contextual_ident_ok(3)
    let mut_i = {
        var acc = 0
        for i in 0..3 {
            make_int(i)
            acc += i
        }
        acc
    }
    v + mut_i
}
"#;
        let ok_prog = parse(ok_src).expect("parse implicit discard & @must_use positive controls");
        let ok_rep = check_program(&ok_prog);
        assert!(
            ok_rep.ok,
            "implicit discard & @must_use positive controls must pass, got: {:?}",
            ok_rep.diagnostics
        );

        // 2. Negative controls: ignoring any `@must_use` value or call MUST fail with E0822!
        let bad_cases: [(&str, &str, Option<&str>); 11] = [
            (
                "bare_result_stmt",
                r#"
fn f() Result[Int, Text] { Ok(1) }
pub fn main() Int { f(); 0 }
"#,
                Some("Result"),
            ),
            (
                "bare_result_unit_tail",
                r#"
fn f() Result[Int, Text] { Ok(1) }
fn g() { f() }
pub fn main() Int { g(); 0 }
"#,
                Some("Result"),
            ),
            (
                "bare_result_inside_if_block",
                r#"
fn f() Result[Int, Text] { Ok(1) }
pub fn main() Int {
    if true {
        let r = f()
        r
    }
    0
}
"#,
                Some("Result"),
            ),
            (
                "bare_result_alias",
                r#"
type MyRes = Result[Int, Text]
fn f() MyRes { Ok(1) }
pub fn main() Int { f(); 0 }
"#,
                Some("Result"),
            ),
            (
                "must_use_type_alias_errno",
                r#"
@must_use("must check errno")
type Errno = Int
fn sysc() Errno { 0 }
pub fn main() Int { sysc(); 0 }
"#,
                Some("must check errno"),
            ),
            (
                "must_use_record",
                r#"
@must_use("inspect status")
record Status { code Int }
fn check_it() Status { Status { code = 0 } }
pub fn main() Int { check_it(); 0 }
"#,
                Some("inspect status"),
            ),
            (
                "must_use_enum",
                r#"
@must_use
enum IoFlag { Good, Bad }
fn probe() IoFlag { Good }
pub fn main() Int { probe(); 0 }
"#,
                None,
            ),
            (
                "must_use_fn",
                r#"
@must_use("write count matters")
fn write_all(n Int) Int { n }
pub fn main() Int { write_all(12); 0 }
"#,
                Some("write count matters"),
            ),
            (
                "must_use_impl_method",
                r#"
record Buf { sz Int }
impl Buf {
    @must_use("reserve return")
    pub fn reserve(self, n Int) Int { self.sz + n }
}
pub fn main() Int {
    let b = Buf { sz = 1 }
    b.reserve(4)
    0
}
"#,
                Some("reserve return"),
            ),
            (
                "must_use_interface_inherited_and_dyn",
                r#"
interface Flusher {
    @must_use("check flush rc")
    fn flush(self) Int
}
record Buf { sz Int }
impl Flusher for Buf {
    fn flush(self) Int { self.sz }
}
pub fn main() Int {
    let b = Buf { sz = 1 }
    b.flush()
    0
}
"#,
                Some("check flush rc"),
            ),
            (
                "must_use_extern_fn",
                r#"
extern "C" {
    @must_use("check C rc")
    fn c_write_raw(x Int) Int
}
pub fn main() Int {
    unsafe { c_write_raw(1) }
    0
}
"#,
                Some("check C rc"),
            ),
        ];

        for (label, src, expected_note) in bad_cases {
            let prog = parse(src).unwrap_or_else(|e| panic!("parse {}: {}", label, e));
            let rep = check_program(&prog);
            let e0822 = rep.diagnostics.iter().find(|d| d.code == "E0822");
            assert!(
                !rep.ok && e0822.is_some(),
                "case `{}` MUST fail with E0822, got: {:?}",
                label,
                rep.diagnostics
            );
            if let Some(note_sub) = expected_note {
                let d = e0822.unwrap();
                let has_note = d.message.contains(note_sub)
                    || d.notes.iter().any(|n| n.contains(note_sub));
                assert!(
                    has_note,
                    "case `{}` E0822 should mention `{}`, got diag={:?}",
                    label, note_sub, d
                );
            }
        }

        // 3. `@linear` MUST remain stricter than `@must_use`: even `discard tok` MUST fail with E0821!
        let bad_linear_discard = r#"
@linear
pub record Token { id Int }

pub fn bad() Int {
    let tok = Token { id = 7 }
    discard tok
    0
}
"#;
        let lin_prog = parse(bad_linear_discard).expect("parse @linear discard negative control");
        let lin_rep = check_program(&lin_prog);
        assert!(
            !lin_rep.ok && lin_rep.diagnostics.iter().any(|d| d.code == "E0821"),
            "`discard` on `@linear` token MUST still fail with E0821, got: {:?}",
            lin_rep.diagnostics
        );
    }

    #[test]
    fn importable_domain_attrs_e0216_collision_free_and_user_comptime_check() {
        let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap();

        // 1. `import std.nn.gpu as g` -> `@g.kernel` resolves cleanly to canonical `"gpu.kernel"`!
        let gpu_path = repo_root.join("examples/showcase/__importable_gpu_attr_test.taut");
        let mut ov = BTreeMap::new();
        ov.insert(
            gpu_path.clone(),
            r#"
import std.nn.gpu as g

@g.kernel(grid_x = 8, grid_y = 1, grid_z = 1, group_x = 4, group_y = 1, group_z = 1)
pub fn clear_buf(inout out List[Float32]) {
    let i = gpu_global_id_x() as Int
    out[i] = 0.0 as Float32
}

pub fn main() Int { 0 }
"#
            .to_string(),
        );
        let gpu_prog = taut_syntax::load_package_with_overlays(
            &gpu_path,
            taut_syntax::LoadMode::Production,
            &BTreeMap::new(),
            &ov,
        )
        .expect("import std.nn.gpu as g should load");
        let clear_fn = gpu_prog
            .items
            .iter()
            .find_map(|it| match it {
                taut_syntax::Item::Fn(f) if f.name == "clear_buf" => Some(f),
                _ => None,
            })
            .expect("clear_buf fn");
        assert_eq!(clear_fn.attrs[0].name, "gpu.kernel");
        assert_eq!(clear_fn.attrs[0].display_name(), "g.kernel");
        let gpu_rep = check_program(&gpu_prog);
        assert!(
            gpu_rep.ok,
            "`import std.nn.gpu as g` + `@g.kernel` must verify cleanly, got: {:?}",
            gpu_rep.diagnostics
        );

        // 2. Strict `E0216` rejects EVERY unimported domain attribute (ZERO legacy fallback!) + typos!
        for (label, bad_src) in [
            ("unimported @gpu.kernel", "@gpu.kernel\npub fn k() { }\n"),
            ("unimported @mem.no_heap", "@mem.no_heap\npub fn f() Int { 0 }\n"),
            ("unimported @ffi.repr(C)", "@ffi.repr(C)\npub record R { x Int }\n"),
            ("unimported @verify.checkfree", "@verify.checkfree\npub fn f() Int { 0 }\n"),
            ("unimported @evolve.schema", "@evolve.schema(\"E\")\npub record E { x Int }\n"),
            ("unimported @lock.lattice", "@lock.lattice\npub enum L { A, B }\n"),
            ("unimported @sync.view", "@sync.view(\"v\")\npub record V { id Text }\n"),
            ("unimported @web.get", "@web.get(\"/x\")\npub fn h() Int { 0 }\n"),
            ("unimported @db.table", "@db.table(\"t\")\npub record T { id Int }\n"),
            ("typo @gpu.kernl", "import std.nn.gpu\n@gpu.kernl\npub fn k() { }\n"),
        ] {
            let p = parse(bad_src).expect(label);
            let r = check_program(&p);
            assert!(
                !r.ok && r.diagnostics.iter().any(|d| d.code == "E0216"),
                "expected E0216 for {}, got: {:?}",
                label,
                r.diagnostics
            );
        }

        // 2b. Per-file import hygiene: File A imports `std.ffi`, File B omits it -> File B MUST STILL fail `E0216`!
        let iso_tmp = std::env::temp_dir().join(format!(
            "taut_attr_isolation_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&iso_tmp);
        std::fs::create_dir_all(&iso_tmp).unwrap();
        std::fs::write(
            iso_tmp.join("taut.toml"),
            "[package]\nname = \"iso_test\"\nversion = \"0.1.0\"\n",
        )
        .unwrap();
        std::fs::write(
            iso_tmp.join("a.taut"),
            "import std.ffi\n\n@ffi.repr(C)\npub record GoodC { x Int }\n",
        )
        .unwrap();
        std::fs::write(
            iso_tmp.join("b.taut"),
            "@ffi.repr(C)\npub record LeakedC { y Int }\n",
        )
        .unwrap();
        let iso_prog =
            taut_syntax::load_package(&iso_tmp, taut_syntax::LoadMode::Production)
                .expect("isolation package must load");
        let iso_rep = check_program(&iso_prog);
        let _ = std::fs::remove_dir_all(&iso_tmp);
        assert!(
            !iso_rep.ok && iso_rep.diagnostics.iter().any(|d| d.code == "E0216"),
            "file B without `import std.ffi` must still fail E0216 even when file A imports `std.ffi`, got: {:?}",
            iso_rep.diagnostics
        );

        // 3. Two independent user packages BOTH declaring `pub attr route(path Text)`:
        //    imported via `as http` and `as rpc` with ZERO collision + clean `attr_id(...)` reflection!
        let tmp = std::env::temp_dir().join(format!(
            "taut_domain_collision_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(tmp.join("acme")).unwrap();
        std::fs::create_dir_all(tmp.join("beta")).unwrap();
        std::fs::write(
            tmp.join("taut.toml"),
            "[package]\nname = \"demo_domains\"\nversion = \"0.1.0\"\n",
        )
        .unwrap();
        std::fs::write(
            tmp.join("acme/http.taut"),
            r#"
pub attr route(path Text)

pub comptime fn http_routes_count() Int {
    len(fns_with_attr(attr_id(route)))
}
"#,
        )
        .unwrap();
        std::fs::write(
            tmp.join("beta/rpc.taut"),
            r#"
pub attr route(path Text)

pub comptime fn rpc_routes_count() Int {
    len(fns_with_attr(attr_id(route)))
}
"#,
        )
        .unwrap();
        std::fs::write(
            tmp.join("main.taut"),
            r#"
import demo_domains.acme.http as http
import demo_domains.beta.rpc as rpc

@http.route("/users")
pub fn get_users() Int { 1 }

@http.route("/orders")
pub fn get_orders() Int { 2 }

@rpc.route("users.list")
pub fn rpc_users() Int { 3 }

pub fn main() Int {
    let hc = comptime { http.http_routes_count() }
    let rc = comptime { rpc.rpc_routes_count() }
    assert hc == 2
    assert rc == 1
    hc * 10 + rc
}
"#,
        )
        .unwrap();
        let col_prog = taut_syntax::load_package(
            &tmp.join("main.taut"),
            taut_syntax::LoadMode::Production,
        )
        .expect("collision-free dual-domain package must load");
        let col_rep = check_program(&col_prog);
        let _ = std::fs::remove_dir_all(&tmp);
        assert!(
            col_rep.ok,
            "dual packages exporting `pub attr route` must verify with zero collision, got: {:?}",
            col_rep.diagnostics
        );

        // 4. User-defined architecture domain (`@layer.domain` / `@layer.infra` + `@comptime.check` + `callees_of`)
        //    proves ANY user can author a custom static verifier domain in pure Taut!
        let user_domain_bad = r#"
pub attr domain()
pub attr infra()

@comptime.check
pub comptime fn check_clean_architecture() {
    let domain_fns = fns_with_attr(attr_id(domain))
    let infra_fns = fns_with_attr(attr_id(infra))
    for df in domain_fns {
        for callee in callees_of(df) {
            for inf in infra_fns {
                if callee == inf.name {
                    compile_error_at(
                        df.span,
                        "ARCH001",
                        "clean-architecture violation: @domain fn `" ++ df.name ++ "` may not call @infra fn `" ++ inf.name ++ "`"
                    )
                }
            }
        }
    }
}

@infra
pub fn raw_sql_exec(x Int) Int { x }

@domain
pub fn calculate_discount(x Int) Int {
    raw_sql_exec(x)
}
"#;
        let ud_prog = parse(user_domain_bad).expect("parse user-defined @comptime.check domain");
        let ud_rep = check_program(&ud_prog);
        assert!(
            !ud_rep.ok
                && ud_rep
                    .diagnostics
                    .iter()
                    .any(|d| d.code == "ARCH001" && d.message.contains("calculate_discount") && d.message.contains("raw_sql_exec")),
            "user-defined @comptime.check domain must emit ARCH001, got: {:?}",
            ud_rep.diagnostics
        );
    }

    #[test]
    fn pub_import_reexports_symbols_and_attrs_without_leaking_private_imports() {
        let tmp = std::env::temp_dir().join(format!(
            "taut_pub_import_reexport_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(tmp.join("internal")).unwrap();
        std::fs::create_dir_all(tmp.join("facade")).unwrap();
        std::fs::write(
            tmp.join("taut.toml"),
            "[package]\nname = \"reexp\"\nversion = \"0.1.0\"\n",
        )
        .unwrap();
        std::fs::write(
            tmp.join("internal/core.taut"),
            r#"
pub attr tagged(label Text)

pub record ItemVal {
    x Int
}

pub pure fn make_item(v Int) ItemVal {
    ItemVal { x = v }
}
"#,
        )
        .unwrap();
        std::fs::write(
            tmp.join("internal/secret.taut"),
            r#"
pub attr hidden_tag(label Text)

pub pure fn secret_num() Int { 99 }
"#,
        )
        .unwrap();
        // `facade/api.taut` publicly re-exports `internal.core` (`pub import`),
        // while keeping `internal.secret` a PRIVATE `import` (must NOT re-export!).
        std::fs::write(
            tmp.join("facade/api.taut"),
            r#"
pub import reexp.internal.core.{tagged, ItemVal, make_item}
import reexp.internal.secret

pub pure fn facade_helper() Int {
    secret.secret_num()
}
"#,
        )
        .unwrap();
        std::fs::write(
            tmp.join("main_ok.taut"),
            r#"
import reexp.facade.api as api

@api.tagged("v1")
pub pure fn build(n Int) api.ItemVal {
    api.make_item(n + api.facade_helper())
}

pub fn main() Int {
    build(1).x
}
"#,
        )
        .unwrap();
        let ok_prog = taut_syntax::load_package(
            &tmp.join("main_ok.taut"),
            taut_syntax::LoadMode::Production,
        )
        .expect("pub import facade consumer must load");
        let ok_rep = check_program(&ok_prog);
        assert!(
            ok_rep.ok,
            "`pub import` re-exported fn, record, and pub attr must verify cleanly, got: {:?}",
            ok_rep.diagnostics
        );

        // Negative control: private `import reexp.internal.secret` inside `facade/api.taut`
        // must NOT leak `@api.hidden_tag` to consumers!
        std::fs::write(
            tmp.join("main_bad_attr.taut"),
            r#"
import reexp.facade.api as api

@api.hidden_tag("leak")
pub fn bad() Int { 0 }
"#,
        )
        .unwrap();
        let bad_prog = taut_syntax::load_package(
            &tmp.join("main_bad_attr.taut"),
            taut_syntax::LoadMode::Production,
        )
        .expect("bad_attr test must parse");
        let bad_rep = check_program(&bad_prog);
        // Multi-file directory sibling order-independence: `pkg/a_user.taut` (alphabetically
        // first) imports `ext.helper`, which imports sibling `pkg/z_facade.taut` (`pub import`).
        // Phase 1b must populate `z_facade.taut`'s re-exports BEFORE `a_user.taut` loads `ext.helper`!
        let _ = std::fs::create_dir_all(tmp.join("dirpkg"));
        let _ = std::fs::create_dir_all(tmp.join("extpkg"));
        std::fs::write(
            tmp.join("dirpkg/z_facade.taut"),
            "pub import reexp.internal.core as core\n",
        )
        .unwrap();
        std::fs::write(
            tmp.join("extpkg/helper.taut"),
            "import reexp.dirpkg.z_facade as zf\n\n@zf.tagged(\"ext\")\npub pure fn ext_val() Int { 7 }\n",
        )
        .unwrap();
        std::fs::write(
            tmp.join("dirpkg/a_user.taut"),
            "import reexp.extpkg.helper\n\npub fn run_dir() Int { helper.ext_val() }\n",
        )
        .unwrap();
        let dir_prog = taut_syntax::load_package(
            &tmp.join("dirpkg/a_user.taut"),
            taut_syntax::LoadMode::Production,
        )
        .expect("multi-file directory pub import order-independence must load");
        let dir_rep = check_program(&dir_prog);
        assert!(
            dir_rep.ok,
            "sibling pub import must be visible regardless of filename order, got: {:?}",
            dir_rep.diagnostics
        );

        let _ = std::fs::remove_dir_all(&tmp);
        assert!(
            !bad_rep.ok && bad_rep.diagnostics.iter().any(|d| d.code == "E0216"),
            "non-pub import must NOT re-export `@api.hidden_tag`, got: {:?}",
            bad_rep.diagnostics
        );
    }

    #[test]
    fn pure_taut_evolve_and_verify_comptime_checks_validate_metadata_and_emit_inventory() {
        // 1. Valid `@evolve.schema` emits structured `evolve.schema_inventory` artifact with 0 errors.
        let valid_evolve = r#"
import std.evolve

@evolve.schema("billing.Invoice")
pub record Invoice {
    @evolve.field(1) id Int
    @evolve.field(2) cents Int
}
"#;
        let prog = parse(valid_evolve).expect("valid evolve parses");
        let rep = check_program(&prog);
        assert!(rep.ok, "valid evolve schema should pass, got: {:?}", rep.diagnostics);
        assert!(
            prog.comptime_artifacts
                .iter()
                .any(|(k, v)| k == "evolve.schema_inventory" && v.contains("Invoice")),
            "expected evolve.schema_inventory artifact, got: {:?}",
            prog.comptime_artifacts
        );

        // 2. Duplicate `@evolve.field(1)` slot and impure `@evolve.migration` caught at `taut check` time by pure-Taut std/evolve!
        let bad_evolve = r#"
import std.evolve

@evolve.schema("billing.Invoice")
pub record Invoice {
    @evolve.field(1) id Int
    @evolve.field(1) dup Int
}

@evolve.migration(entity = "Invoice", bogus_key = 1, down = missing_down)
pub fn impure_up(x Int) Int { x }
"#;
        let bad_ev_prog = parse(bad_evolve).expect("bad evolve parses");
        let bad_ev_rep = check_program(&bad_ev_prog);
        assert!(!bad_ev_rep.ok);
        let ev_msgs: Vec<&str> = bad_ev_rep
            .diagnostics
            .iter()
            .filter(|d| d.code == "E0901")
            .map(|d| d.message.as_str())
            .collect();
        assert!(
            ev_msgs.iter().any(|m| m.contains("duplicate `@evolve.field(1)`")),
            "expected duplicate slot error, got: {:?}",
            ev_msgs
        );
        assert!(
            ev_msgs.iter().any(|m| m.contains("must be declared `pure fn`")),
            "expected impure upgrade fn error, got: {:?}",
            ev_msgs
        );
        assert!(
            ev_msgs.iter().any(|m| m.contains("unknown `@evolve.migration` argument `bogus_key`")),
            "expected unknown migration key error, got: {:?}",
            ev_msgs
        );
        assert!(
            ev_msgs.iter().any(|m| m.contains("unknown `down` function `missing_down`")),
            "expected missing down fn error, got: {:?}",
            ev_msgs
        );

        // 3. Invalid `@verify.model_check` metadata caught immediately at `taut check` time by pure-Taut std/verify!
        let bad_mc = r#"
import std.verify

@verify.model_check(init = init_s, max_states = 0, fault_action = Drop, typo_opt = 1)
pub pure fn spec_bad() Bool { true }
"#;
        let bad_mc_prog = parse(bad_mc).expect("bad mc parses");
        let bad_mc_rep = check_program(&bad_mc_prog);
        assert!(!bad_mc_rep.ok);
        let mc_msgs: Vec<&str> = bad_mc_rep
            .diagnostics
            .iter()
            .filter(|d| d.code == "E0951")
            .map(|d| d.message.as_str())
            .collect();
        assert!(
            mc_msgs.iter().any(|m| m.contains("requires `events = <pure_fn>`")),
            "expected missing events error, got: {:?}",
            mc_msgs
        );
        assert!(
            mc_msgs.iter().any(|m| m.contains("`max_states`")),
            "expected max_states >= 1 error, got: {:?}",
            mc_msgs
        );
        assert!(
            mc_msgs.iter().any(|m| m.contains("`fault_action`")),
            "expected fault_action requires baseline error, got: {:?}",
            mc_msgs
        );
        assert!(
            mc_msgs.iter().any(|m| m.contains("unknown `@verify.model_check` argument `typo_opt`")),
            "expected unknown key error, got: {:?}",
            mc_msgs
        );
    }

    #[test]
    fn multi_var_if_else_if_phi_preserves_loop_invariant_and_stays_sound_on_seq_writes() {
        // Positive case: multi-variable `if / else if` + nested `if` inside verified while loop
        // (same pattern as `examples/dogfood/quant_backtest.taut`).
        let ok_src = r#"
pub fn run_sim(initial Int where self >= 0, n Int where self >= 0 && self <= 64) Int {
    var cash = initial
    var pos = 0
    var i = 0
    while i < n
        invariant 0 <= i && i <= n
        invariant cash >= 0
        invariant pos >= 0
        decreases n - i
    {
        let px = 100 + (i % 10)
        if pos == 0 && cash >= px {
            cash = cash - px
            pos = 1
        } else if pos == 1 {
            if px > 0 {
                cash = cash + px
            }
            pos = 0
        }
        i += 1
    }
    cash
}
"#;
        let ok_prog = parse(ok_src).expect("parse ok multi-var loop");
        let ok_rep = check_program(&ok_prog);
        assert!(
            ok_rep.ok,
            "multi-var if/else-if nested-if loop invariant should verify cleanly, got: {:?}",
            ok_rep.diagnostics
        );

        // Soundness negative control: `x = -1; y = x` inside `then` branch MUST NOT bind `y`
        // to pre-branch `x` (>= 0); it must fail closed and catch `invariant y >= 0` violation!
        let unsound_bait = r#"
pub fn bad_seq(n Int where self >= 1 && self <= 10) Int {
    var x = 5
    var y = 5
    var i = 0
    while i < n
        invariant 0 <= i && i <= n
        invariant x >= 0
        invariant y >= 0
        decreases n - i
    {
        if i == 0 {
            x = -1
            y = x
            x = 1
        }
        i += 1
    }
    y
}
"#;
        let bad_prog = parse(unsound_bait).expect("parse sequential write negative control");
        let bad_rep = check_program(&bad_prog);
        assert!(
            !bad_rep.ok && bad_rep.diagnostics.iter().any(|d| d.code == "E0432"),
            "sequential inter-var dependency `x = -1; y = x` must NOT unsoundly verify `y >= 0`, got: {:?}",
            bad_rep.diagnostics
        );
    }

    #[test]
    fn split_repo_exported_workspace_packages_are_independently_consumable_and_verifiable() {
        let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap();
        let members = taut_syntax::resolve_workspace_member_dirs(repo_root)
            .expect("resolve workspace members");
        assert!(members.len() >= 4);

        let tmp = std::env::temp_dir().join(format!(
            "taut_split_consumer_e2e_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        let exported = tmp.join("exported");
        for m in &members {
            let folder = m.file_name().unwrap();
            let dst = exported.join(folder);
            let (pkg_name, locked, digest) =
                taut_syntax::export_standalone_package_repo(m, &dst)
                    .expect("standalone repo export must succeed");
            assert!(!pkg_name.is_empty() && locked >= 1 && digest.len() == 64);
            let verified = taut_syntax::verify_lockfile(&dst)
                .expect("exported standalone repo lockfile must verify");
            assert!(verified >= 1);
            let audit = taut_syntax::audit_package(&dst).expect("audit_package must succeed");
            assert!(
                audit.errors.is_empty(),
                "exported standalone repo `{}` failed publish audit: {:?}",
                pkg_name,
                audit.errors
            );
        }

        // Build an outside consumer application importing ALL 4 exported standalone repos via path deps!
        let consumer = tmp.join("outside_consumer");
        std::fs::create_dir_all(&consumer).unwrap();
        std::fs::write(
            consumer.join("taut.toml"),
            format!(
                "[package]\nname = \"outside_consumer\"\nversion = \"0.2.0\"\n\n\
                 [dependencies.taut_ai]\npath = \"{}\"\n\n\
                 [dependencies.taut_web]\npath = \"{}\"\n\n\
                 [dependencies.taut_desktop]\npath = \"{}\"\n\n\
                 [dependencies.taut_game]\npath = \"{}\"\n",
                exported.join("taut-ai").display(),
                exported.join("taut-web").display(),
                exported.join("taut-desktop").display(),
                exported.join("taut-game").display(),
            ),
        )
        .unwrap();
        std::fs::write(
            consumer.join("main.taut"),
            r#"
import taut_ai
import taut_web
import taut_desktop
import taut_game

pub fn main() Int {
    let smem = taut_ai.tile_shared_bytes(16, 16, 16, 4)
    let ep = taut_web.endpoint_health()
    let sess = taut_desktop.desktop_app_session_new("Demo")
    let cell = taut_game.spatial_cell_index(2, 3, 8)
    smem + cell + ep.status + len(sess.config.title)
}
"#,
        )
        .unwrap();

        let prog = taut_syntax::load_package(
            &consumer.join("main.taut"),
            taut_syntax::LoadMode::Production,
        )
        .expect("outside consumer importing all 4 exported standalone repos must load");
        let rep = check_program(&prog);
        let _ = std::fs::remove_dir_all(&tmp);
        assert!(
            rep.ok,
            "outside consumer importing exported taut-ai/web/desktop/game must verify cleanly, got: {:?}",
            rep.diagnostics
        );
    }

    #[test]
    fn send_boundary_rejects_mutated_outer_var_cell_and_nested_ptr_across_spawns() {
        // 1. Mutating an outer `var` inside `thread_spawn` / `task_spawn` boxes into non-Send `Cell` -> E0611
        let bad_mut_thread = r#"
pub fn main() Int {
    var count = 0
    let t = thread_spawn(|| {
        count = count + 1
        count
    })
    thread_join(t)
}
"#;
        let rep = check_program(&taut_syntax::parse(bad_mut_thread).unwrap());
        assert!(
            !rep.ok && rep.diagnostics.iter().any(|d| d.code == "E0611"),
            "expected E0611 for mutated outer var in thread_spawn, got: {:?}",
            rep.diagnostics
        );

        let bad_mut_task = r#"
pub fn main() Int {
    var count = 0
    let h = task_spawn(|| {
        count += 1
        count
    })
    task_join(h)
}
"#;
        let rep2 = check_program(&taut_syntax::parse(bad_mut_task).unwrap());
        assert!(
            !rep2.ok && rep2.diagnostics.iter().any(|d| d.code == "E0611"),
            "expected E0611 for mutated outer var in task_spawn, got: {:?}",
            rep2.diagnostics
        );

        // 2. Explicit `Cell[Int]` or nested record containing `Cell[Int]` -> E0611 (even in unsafe)
        let bad_cell = r#"
pub record Holder {
    c Cell[Int]
}
pub fn bad_send(h Holder) Int {
    let t = thread_spawn(|| {
        let _ = h
        1
    })
    thread_join(t)
}
"#;
        let rep3 = check_program(&taut_syntax::parse(bad_cell).unwrap());
        assert!(
            !rep3.ok && rep3.diagnostics.iter().any(|d| d.code == "E0611"),
            "expected E0611 for nested Cell[Int] capture in thread_spawn, got: {:?}",
            rep3.diagnostics
        );

        // 3. Nested raw pointer in record captured by `task_spawn` outside `unsafe` -> E0810
        let bad_ptr = r#"
pub record PtrBox {
    p Ptr[Int]
}
pub fn bad_ptr_send(b PtrBox) Int {
    let h = task_spawn(|| {
        let _ = b
        1
    })
    task_join(h)
}
"#;
        let rep4 = check_program(&taut_syntax::parse(bad_ptr).unwrap());
        assert!(
            !rep4.ok && rep4.diagnostics.iter().any(|d| d.code == "E0810"),
            "expected E0810 for nested Ptr[Int] capture in task_spawn, got: {:?}",
            rep4.diagnostics
        );

        // 4. Positive control: immutable MVS capture + AtomicInt / Mutex / bounded Channel are Send!
        let good_send = r#"
pub fn main() Int {
    let a = atomic_new(0)
    let ch = chan_bounded[Int](2)
    let base = 40
    let h = task_spawn(|| {
        atomic_fetch_add(a, base, 4)
        let _ = chan_try_send(ch, 2)
        1
    })
    let _ = task_join(h)
    atomic_load(a, 4)
}
"#;
        let rep5 = check_program(&taut_syntax::parse(good_send).unwrap());
        assert!(
            rep5.ok,
            "valid Send captures (AtomicInt, Channel, Int) must pass: {:?}",
            rep5.diagnostics
        );
    }

    #[test]
    fn overflow_rc_mask_allows_rc_fields_beyond_slot_64_and_send_checks_async_scope() {
        // 1. 70-field record with RC fields at slots 0, 63, 64, and 69 -> now supported via overflow RC bitmap!
        let mut wide_fields = String::new();
        wide_fields.push_str("    head_rc Text\n");
        for i in 1..63 {
            wide_fields.push_str(&format!("    f{} Int\n", i));
        }
        wide_fields.push_str("    edge_rc Text\n");
        wide_fields.push_str("    overflow_rc Text\n");
        for i in 65..69 {
            wide_fields.push_str(&format!("    s{} Int\n", i));
        }
        wide_fields.push_str("    tail_rc List[Int]\n");
        let wide_src = format!("pub record WideOverflowRecord {{\n{}}}\n", wide_fields);
        let rep_wide = check_program(&taut_syntax::parse(&wide_src).unwrap());
        assert!(
            rep_wide.ok,
            "overflow RC bitmap must allow RC fields at slots >=64: {:?}",
            rep_wide.diagnostics
        );

        // 2. AsyncScope.spawn_async enforces static Send/Cell E0611 check across concurrent boundary!
        let bad_async_scope = r#"
pub record AsyncScope {
    id Int
}
impl AsyncScope {
    pub fn spawn_async(inout self, f fn() Int) {}
}
pub fn bad_async_send(c Cell[Int]) {
    var s = AsyncScope { id = 0 }
    s.spawn_async(|| {
        let _ = c
        1
    })
}
"#;
        let rep_bad_async = check_program(&taut_syntax::parse(bad_async_scope).unwrap());
        assert!(
            !rep_bad_async.ok
                && rep_bad_async.diagnostics.iter().any(|d| d.code == "E0611"),
            "expected E0611 for Cell[Int] capture in AsyncScope.spawn_async, got: {:?}",
            rep_bad_async.diagnostics
        );
    }

    #[test]
    fn pure_taut_mem_and_ffi_comptime_checks_validate_and_emit_artifacts() {
        let root_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap();
        let load_inline = |name: &str, src: &str| {
            let fake = root_dir.join(format!("examples/dast_mini/__{}.taut", name));
            let mut ov = std::collections::BTreeMap::new();
            ov.insert(fake.clone(), src.to_string());
            taut_syntax::load_package_with_overlays(
                &fake,
                taut_syntax::LoadMode::Production,
                &std::collections::BTreeMap::new(),
                &ov,
            )
            .unwrap()
        };

        // 1. Positive control: valid @mem.no_heap, @mem.arena, @ffi.repr(C), @ffi.align(16), @ffi.export
        let good_src = r#"
import std.mem
import std.ffi

@ffi.repr(C)
@ffi.align(16)
pub record AlignedHeader {
    magic Int
    flags Int
}

@mem.no_heap
pub fn fast_add(a Int, b Int) Int {
    a + b
}

@mem.arena
pub fn scratch_list() Int {
    let xs = [1, 2, 3]
    len(xs)
}

@ffi.export
pub fn exported_fn(x Int) Int {
    x + 1
}
"#;
        let p_good = load_inline("p2_mem_ffi_good", good_src);
        let r_good = check_program(&p_good);
        assert!(r_good.ok, "valid @mem/@ffi must pass: {:?}", r_good.diagnostics);
        assert!(
            p_good.comptime_artifacts.contains_key("mem.contracts"),
            "expected mem.contracts artifact, got: {:?}",
            p_good.comptime_artifacts
        );
        assert!(
            p_good.comptime_artifacts.contains_key("ffi.metadata"),
            "expected ffi.metadata artifact, got: {:?}",
            p_good.comptime_artifacts
        );

        // 2. Negative control: conflicting @mem.no_heap + @mem.arena -> E0704
        let bad_mem = r#"
import std.mem

@mem.no_heap
@mem.arena
pub fn conflict_fn() Int { 1 }
"#;
        let r_bad_mem = check_program(&load_inline("p2_mem_conflict", bad_mem));
        assert!(
            !r_bad_mem.ok && r_bad_mem.diagnostics.iter().any(|d| d.code == "E0704"),
            "expected E0704 for conflicting @mem.no_heap + @mem.arena, got: {:?}",
            r_bad_mem.diagnostics
        );

        // 3. Negative control: non-power-of-2 @ffi.align(12) -> E0806
        let bad_align = r#"
import std.ffi

@ffi.repr(C)
@ffi.align(12)
pub record BadAlign {
    x Int
}
"#;
        let r_bad_align = check_program(&load_inline("p2_ffi_bad_align", bad_align));
        assert!(
            !r_bad_align.ok && r_bad_align.diagnostics.iter().any(|d| d.code == "E0806"),
            "expected E0806 for @ffi.align(12), got: {:?}",
            r_bad_align.diagnostics
        );

        // 4. Negative control: empty @ffi.link("") -> E0807
        let bad_link = r#"
import std.ffi

@ffi.link("")
pub fn empty_link_fn() Int { 1 }
"#;
        let r_bad_link = check_program(&load_inline("p2_ffi_bad_link", bad_link));
        assert!(
            !r_bad_link.ok && r_bad_link.diagnostics.iter().any(|d| d.code == "E0807"),
            "expected E0807 for @ffi.link(\"\"), got: {:?}",
            r_bad_link.diagnostics
        );
    }

    #[test]
    fn l0_float_interval_propagation_discharges_pure_fn_summaries_and_stays_fail_closed() {
        // 1. Positive control: pure fn float body unfolding (`clamp01`) & explicit `ensures`
        //    propagate finite intervals `[lo, hi]` directly in L0 (0 L1 SMT FP proofs needed!).
        let good_src = r#"
pub type UnitFloat = Float where is_finite(self) && self >= 0.0 && self <= 1.0

pub pure fn clamp01(x Float where is_finite(self)) Float {
    if x < 0.0 {
        0.0
    } else if x > 1.0 {
        1.0
    } else {
        x
    }
}

pub pure fn bounded_score(x Float where is_finite(self)) Float
    ensures result >= 0.0 && result <= 10.0
{
    clamp01(x) * 10.0
}

pub fn normalize_pipeline(raw Float where is_finite(self)) UnitFloat {
    let c = clamp01(raw)
    let s = bounded_score(raw)
    let avg = (c + s / 10.0) * 0.5
    avg
}
"#;
        let rep_good = check_program(&taut_syntax::parse(good_src).unwrap());
        assert!(
            rep_good.ok,
            "L0 float interval propagation should prove normalize_pipeline: {:?}",
            rep_good.diagnostics
        );
        let l0_count = rep_good
            .proofs
            .iter()
            .filter(|p| p.tier == taut_verify::ProofTier::L0Fast)
            .count();
        let l1_count = rep_good
            .proofs
            .iter()
            .filter(|p| p.tier == taut_verify::ProofTier::L1Smt)
            .count();
        assert!(
            l0_count > 0 && l1_count == 0,
            "expected all finite float interval obligations discharged in L0 without Z3 FP (L0={}, L1={}): {:?}",
            l0_count,
            l1_count,
            rep_good.proofs
        );

        // 2. Negative control (Fail-Closed on potential NaN): `raw` is NOT proved finite,
        //    so `clamp01_unchecked(raw)` MUST NOT be proved finite/in-[0.0, 1.0]!
        let bad_nan_src = r#"
pub type UnitFloat = Float where is_finite(self) && self >= 0.0 && self <= 1.0

pub pure fn clamp01_unchecked(x Float) Float {
    if x < 0.0 {
        0.0
    } else if x > 1.0 {
        1.0
    } else {
        x
    }
}

pub fn bad_nan_pipeline(raw Float) UnitFloat {
    clamp01_unchecked(raw)
}
"#;
        let rep_bad = check_program(&taut_syntax::parse(bad_nan_src).unwrap());
        assert!(
            !rep_bad.ok,
            "unproved-finite float returning from clamp01_unchecked MUST be rejected (NaN leaks through else branch!)"
        );
    }

    #[test]
    fn pr98_formal_type_contract_fusion_end_to_end() {
        // 1. Value-expression `if`, pure-LIA constant bitwise `>>` & `&`, monotonic variable-step
        //    loop synthesis, and De Morgan early-return premise splitting.
        let good_src = r#"
pub record SizedBag {
    xs List[Int]
    n Int
    where len(xs) == n && n >= 0
}

pub pure fn bag_empty() SizedBag {
    SizedBag { xs = [], n = 0 }
}

pub pure fn bag_zeros(k Int) SizedBag
    requires k >= 0
{
    SizedBag { xs = list_filled(k, 0), n = k }
}

pub fn bag_push(inout self SizedBag, v Int) {
    mutate self {
        self.xs = push(self.xs, v)
        self.n = self.n + 1
    }
}

pub fn bag_pop(inout self SizedBag)
    requires self.n > 0
{
    mutate self {
        self.xs = list_pop_shrink(self.xs)
        self.n = self.n - 1
    }
}

pub fn branchless_search_step(xs List[Int], target Int) Int
    requires len(xs) >= 1 && len(xs) <= 1000000
    ensures result >= 0 && result <= len(xs)
{
    var lo = 0
    var hi = len(xs)
    while lo < hi
        invariant lo >= 0 && hi <= len(xs) && lo <= hi
        decreases hi - lo
    {
        let mid = lo + ((hi - lo) >> 1)
        let v = xs[mid]
        lo = if v < target { mid + 1 } else { lo }
        hi = if v < target { hi } else { mid }
    }
    lo
}

pub pure fn mask32_index(table List[Int], x Int) Int
    requires len(table) == 32
{
    let idx = x & 31
    table[idx]
}

pub fn sieve_mark_step(limit Int, p Int) Int
    requires limit >= 4 && limit <= 1000000 && p >= 2 && p * p <= limit
{
    var flags = list_filled(limit + 1, 1)
    var m = p * p
    while m <= limit {
        flags[m] = 0
        m = m + p
    }
    flags[limit]
}

pub pure fn opaque_check(x Int) Bool {
    x == 999
}

pub fn demorgan_guard_index(xs List[Int], i Int) Int
    requires len(xs) == 10 && i >= 0
{
    if opaque_check(i) || i >= 10 {
        return 0
    }
    xs[i]
}
"#;
        let rep_good = check_program(&taut_syntax::parse(good_src).expect("parse good_src"));
        assert!(
            rep_good.ok,
            "PR #98 formal fusion suite must verify cleanly, got: {:?}",
            rep_good.diagnostics
        );

        // 2. Fail-Closed negative control on record `where len(xs) == n` construction.
        let bad_ctor_src = r#"
pub record SizedBag {
    xs List[Int]
    n Int
    where len(xs) == n
}

pub pure fn bad_bag() SizedBag {
    SizedBag { xs = [10, 20], n = 1 }
}
"#;
        let rep_bad_ctor = check_program(&taut_syntax::parse(bad_ctor_src).expect("parse bad_ctor"));
        assert!(
            !rep_bad_ctor.ok && rep_bad_ctor.diagnostics.iter().any(|d| d.code == "E0414"),
            "mismatched len(xs) vs n in RecordLit MUST fail closed with E0414, got: {:?}",
            rep_bad_ctor.diagnostics
        );

        // 3. Fail-Closed negative control on `mutate` violating `where len(xs) == n` + clean counterexample.
        let bad_mutate_src = r#"
pub record SizedBag {
    xs List[Int]
    n Int
    where len(xs) == n
}

pub fn bad_push(inout self SizedBag, v Int) {
    mutate self {
        self.xs = push(self.xs, v)
    }
}
"#;
        let rep_bad_mut = check_program(&taut_syntax::parse(bad_mutate_src).expect("parse bad_mut"));
        assert!(
            !rep_bad_mut.ok && rep_bad_mut.diagnostics.iter().any(|d| d.code == "E0421"),
            "pushing to self.xs without incrementing self.n MUST fail closed with E0421, got: {:?}",
            rep_bad_mut.diagnostics
        );
        let ce_diag = rep_bad_mut
            .diagnostics
            .iter()
            .find(|d| d.code == "E0421")
            .unwrap();
        for key in ce_diag.counterexample.keys() {
            assert!(
                !key.starts_with("__ssa_") && !key.starts_with("__up_") && !key.starts_with("__len__"),
                "counterexample leaked raw internal temp `{}`: {:?}",
                key,
                ce_diag.counterexample
            );
        }
    }

    #[test]
    fn zero_annotation_countdown_loops_and_farkas_kernel_audit_and_compound_nsw() {
        // Ordinary idiomatic countdown loops & compound assignments with ZERO formal annotations:
        // 1. `var i = len(xs) - 1; while i >= 0 { ... xs[i] ...; i -= 1 }` -> automatic bounds elision + Farkas audit
        // 2. `var j = len(xs); while j > 0 { j -= 1; ... xs[j] ... }` -> automatic bounds elision
        // 3. `c.count += 1` inside `if c.count < c.cap` -> automatic compound overflow-free proof (`nsw`)
        let src = r#"
pub record Counter {
    count Int
    cap Int
    where count >= 0
    where count <= cap
}

pub pure fn reverse_sum_post_dec(xs List[Int]) Int {
    var acc = 0
    var i = len(xs) - 1
    while i >= 0 {
        acc = acc + xs[i]
        i -= 1
    }
    acc
}

pub pure fn reverse_sum_pre_dec(xs List[Int]) Int {
    var acc = 0
    var j = len(xs)
    while j > 0 {
        j -= 1
        acc = acc + xs[j]
    }
    acc
}

pub pure fn bump_counter(inout c Counter) {
    if c.count < c.cap {
        mutate c {
            c.count += 1
        }
    }
}
"#;
        let rep = check_program(&parse(src).expect("parse zero-annotation countdown test"));
        assert!(
            rep.ok,
            "expected zero-annotation countdown loops and compound field += to verify cleanly: {:?}",
            rep.diagnostics
        );
        assert!(
            rep.summary.bounds_checks_elided >= 2,
            "expected BOTH countdown loop accesses `xs[i]` and `xs[j]` to be automatically bounds-proved with zero annotations, got summary={:?}",
            rep.summary
        );
        assert!(
            rep.summary.farkas_kernel_audited >= 1,
            "expected minimal-TCB FarkasUnsat kernel to audit at least 1 bounds obligation, got summary={:?}",
            rep.summary
        );
        assert!(
            rep.summary.overflow_free_ops >= 2,
            "expected compound assignments `i -= 1`, `j -= 1`, and `c.count += 1` to be proved overflow-free, got summary={:?}",
            rep.summary
        );
        assert!(
            rep.summary.zero_annotation_proofs >= rep.summary.bounds_checks_elided + rep.summary.overflow_free_ops,
            "expected zero_annotation_proofs to aggregate automatic safety facts: {:?}",
            rep.summary
        );
    }

    #[test]
    fn zero_annotation_multi_hop_dbm_diff_aliases_midpoint_and_farkas_bundle_export() {
        let src = r#"
pub pure fn sort_network_head(xs List[Int], lo Int, hi Int) Int {
    let n = len(xs)
    if lo < 0 || hi >= n || hi <= lo {
        return 0
    }
    let m = hi - lo + 1
    if m == 2 { return xs[lo] + xs[lo + 1] }
    if m == 3 { return xs[lo] + xs[lo + 2] }
    if m == 4 { return xs[lo] + xs[lo + 3] }
    if m == 5 { return xs[lo] + xs[lo + 4] }
    if m == 6 { return xs[lo] + xs[lo + 5] }
    if m == 7 { return xs[lo] + xs[lo + 6] }
    // Here `m >= 8`, so `lo + 7 <= hi < n == len(xs)` purely in L0 + FarkasUnsat!
    xs[lo] + xs[lo + 1] + xs[lo + 7]
}

pub pure fn bsearch_mid_probe(xs List[Int], lo Int, hi Int, denom Int) Int {
    let n = len(xs)
    if lo < 0 || hi > n || lo >= hi || denom <= 0 {
        return 0
    }
    let mid1 = lo + (hi - lo) / 2
    let mid2 = (lo + hi) >> 1
    (xs[mid1] + xs[mid2]) / denom
}
"#;
        let prog = parse(src).expect("parse multi-hop DBM + midpoint test");
        taut_verify::begin_proof_recording();
        let rep = check_program(&prog);
        let smt_certs = taut_verify::end_proof_recording();
        assert!(rep.ok, "expected clean verification: {:?}", rep.diagnostics);
        assert_eq!(
            rep.summary.l1_smt_proofs, 0,
            "expected ALL sort-network offset bounds, midpoints, and div!=0 to discharge in L0 (0 Z3), got summary={:?}",
            rep.summary
        );
        assert!(
            rep.summary.bounds_checks_elided >= 17,
            "expected all 17 bounds accesses in sort_network_head + bsearch_mid_probe elided, got {:?}",
            rep.summary
        );
        assert!(
            rep.summary.farkas_kernel_audited >= 18,
            "expected FarkasUnsat kernel to audit bounds, nsw, and nonzero div obligations, got {:?}",
            rep.summary
        );
        assert!(
            rep.kernel_witnesses.len() >= 18,
            "expected concrete FarkasUnsat witnesses recorded during proof recording, got {}",
            rep.kernel_witnesses.len()
        );

        // Export & verify bundle purely via minimal-TCB kernel (`--solver kernel`), then verify tamper rejection!
        let dir = std::env::temp_dir().join(format!(
            "taut_c1_farkas_bundle_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let exported = taut_verify::export_kernel_proof_bundle_with_witnesses(
            &dir,
            &rep.proofs,
            &smt_certs,
            &rep.kernel_witnesses,
        )
        .expect("export kernel proof bundle with Farkas witnesses");
        assert!(exported >= rep.kernel_witnesses.len());

        let raw = std::fs::read_to_string(dir.join("kernel_proofs.json")).unwrap();
        let bundle: taut_verify::KernelProofBundle = serde_json::from_str(&raw).unwrap();
        let farkas_certs = bundle
            .certificates
            .iter()
            .filter(|c| c.tier == "L0-FarkasKernel")
            .count();
        assert!(
            farkas_certs >= 18,
            "expected >=18 exported L0-FarkasKernel certs, got {}",
            farkas_certs
        );

        let audit = taut_verify::verify_kernel_proof_bundle_dir(&dir).expect("kernel audit");
        assert!(audit.ok, "kernel audit must pass: {:?}", audit);
        assert_eq!(audit.verified, bundle.count);

        // Tamper with a Farkas witness RHS and recompute SHA-256 -> mathematical verifier must still fail closed!
        let mut tampered = bundle.clone();
        let fc = tampered
            .certificates
            .iter_mut()
            .find(|c| c.tier == "L0-FarkasKernel")
            .unwrap();
        if let taut_verify::KernelRule::FarkasUnsat { ref mut constraints, .. } = fc.steps[0] {
            constraints[0].rhs = constraints[0].rhs.saturating_add(1_000_000);
        }
        fc.sha256 = taut_verify::compute_kernel_cert_sha256(&fc.obligation, &fc.tier, &fc.steps);
        std::fs::write(
            dir.join("kernel_proofs.json"),
            serde_json::to_string_pretty(&tampered).unwrap(),
        )
        .unwrap();
        let bad_audit = taut_verify::verify_kernel_proof_bundle_dir(&dir).expect("tampered audit");
        assert!(
            !bad_audit.ok,
            "tampered FarkasUnsat witness (even with recomputed SHA-256) must fail closed!"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn soundness_negative_controls_diff_alias_invalidation_off_by_one_and_shl_wrap() {
        // 1. Off-by-one `xs[lo + 8]` when `m == 8` (only `lo..=lo+7` is valid) MUST NOT be elided!
        // 2. Mutating `hi = lo` after `let m = hi - lo + 1` MUST invalidate `diff_aliases`!
        // 3. Midpoint `(lo + hi) / 2` when `lo <= hi` (possibly `lo == hi == len(xs)`) MUST NOT elide `xs[mid]`!
        let src = r#"
pub pure fn off_by_one_m8(xs List[Int], lo Int, hi Int) Int {
    let n = len(xs)
    if lo < 0 || hi >= n || hi <= lo {
        return 0
    }
    let m = hi - lo + 1
    if m == 8 {
        return xs[lo + 8]
    }
    0
}

pub pure fn mutated_lo_invalidates_alias(xs List[Int], lo_in Int, hi Int) Int {
    let n = len(xs)
    var lo = lo_in
    if lo < 0 || hi >= n || hi <= lo {
        return 0
    }
    let m = hi - lo + 1
    if m >= 8 {
        lo = hi
        return xs[lo + 7]
    }
    0
}

pub pure fn mutated_m_invalidates_alias(xs List[Int], lo Int, hi Int) Int {
    let n = len(xs)
    if lo < 0 || hi >= n || hi <= lo {
        return 0
    }
    var m = hi - lo + 1
    m = 10
    if m >= 8 {
        return xs[lo + 7]
    }
    0
}

pub pure fn equal_bounds_midpoint_oob(xs List[Int], lo Int, hi Int) Int {
    let n = len(xs)
    if lo < 0 || hi > n || lo > hi {
        return 0
    }
    let mid = lo + (hi - lo) / 2
    xs[mid]
}
"#;
        let rep = check_program(&parse(src).expect("parse negative controls"));
        assert!(rep.ok, "well-typed negative controls should compile (keeping runtime bounds checks): {:?}", rep.diagnostics);
        assert_eq!(
            rep.summary.bounds_checks_elided, 0,
            "SOUNDNESS VIOLATION: off-by-one `xs[lo + 8]`, mutated-alias `xs[lo + 7]`, or `lo == hi == n` midpoint was falsely elided! summary={:?}",
            rep.summary
        );

        // 4. `x << 2` for unconstrained `x` can wrap 64-bit unsigned mod 2^64, so `x << 2 == x * 4` MUST be rejected!
        let shl_unsound = r#"
pub pure fn bad_shl_claim(x Int) Int
    requires x >= 0
    ensures result == x * 4
{
    x << 2
}
"#;
        let shl_rep = check_program(&parse(shl_unsound).expect("parse shl wrap test"));
        assert!(
            !shl_rep.ok,
            "SOUNDNESS VIOLATION: unconstrained `x << 2` must NOT prove `x * 4` without upper bound!"
        );
    }
