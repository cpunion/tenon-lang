use std::fs;
use taut_prove::{
    FarkasLinearLe, KERNEL_PROOF_FORMAT, KernelCmp, KernelProofBundle, KernelProofCert, KernelRule,
    export_kernel_proof_bundle, export_program_quint_specs, export_quint_specs,
    run_mir_hybrid_pass, verify_kernel_cert, verify_kernel_rule, verify_proof_certificates_dir,
};
use taut_syntax::parse;

#[test]
fn minimal_proof_kernel_verifies_valid_rules_and_rejects_tampered_or_unsound_fail_closed() {
    let valid_cert = KernelProofCert::new(
        1,
        "Odd + Odd => Even and bounds/termination".into(),
        "L0-Kernel".into(),
        vec![
            KernelRule::CongruenceAdd {
                modulus: 2,
                r1: 1,
                r2: 1,
                r_out: 0,
            },
            KernelRule::IntervalContains {
                lo: 1,
                hi: 100,
                req_lo: Some(0),
                req_hi: Some(255),
            },
            KernelRule::IntervalAdd {
                a_lo: 1,
                a_hi: 10,
                b_lo: 2,
                b_hi: 20,
                sum_lo: 3,
                sum_hi: 30,
            },
            KernelRule::LinearCombination {
                coeffs: vec![2, 3],
                lhs_vals: vec![4, 5],
                rhs_bound: 23,
                cmp: KernelCmp::Eq,
            },
            KernelRule::BoundsIndexSafe {
                idx_lo: 0,
                idx_hi: 7,
                len_lo: 8,
            },
            KernelRule::OctagonTriangle {
                xy_hi: 3,
                yz_hi: 4,
                xz_hi: 7,
            },
            KernelRule::InductionTermination {
                base_ok: true,
                measure_init: 10,
                measure_after: 9,
            },
            KernelRule::EqualSubst {
                lhs: "x".into(),
                rhs: "42".into(),
                template: "x + 1".into(),
                substituted: "42 + 1".into(),
            },
        ],
    );
    assert!(
        verify_kernel_cert(&valid_cert, None).is_ok(),
        "valid algebraic proof certificate must pass minimal kernel"
    );

    // Negative 1: tampered SHA-256 -> Fail-Closed
    let mut tampered = valid_cert.clone();
    tampered.obligation = "forged obligation".into();
    assert!(
        verify_kernel_cert(&tampered, None).is_err(),
        "tampered certificate must be rejected fail-closed"
    );

    // Negative 2: unsound congruence (Odd + Even != Even) -> Fail-Closed
    let bad_cong = KernelProofCert::new(
        2,
        "unsound parity".into(),
        "L0-Kernel".into(),
        vec![KernelRule::CongruenceAdd {
            modulus: 2,
            r1: 1,
            r2: 0,
            r_out: 0,
        }],
    );
    assert!(
        verify_kernel_cert(&bad_cong, None).is_err(),
        "unsound congruence must be rejected fail-closed"
    );

    // Negative 3: out-of-bounds index (idx_hi == len_lo) -> Fail-Closed
    let bad_bounds = KernelProofCert::new(
        3,
        "oob".into(),
        "L0-Kernel".into(),
        vec![KernelRule::BoundsIndexSafe {
            idx_lo: 0,
            idx_hi: 8,
            len_lo: 8,
        }],
    );
    assert!(
        verify_kernel_cert(&bad_bounds, None).is_err(),
        "out-of-bounds index proof must be rejected fail-closed"
    );

    // Negative 4: empty proof steps -> Fail-Closed
    let empty = KernelProofCert::new(4, "empty".into(), "L0-Kernel".into(), vec![]);
    assert!(
        verify_kernel_cert(&empty, None).is_err(),
        "empty proof must be rejected fail-closed"
    );

    // End-to-end directory export + `--solver kernel` verification
    let dir = std::env::temp_dir().join(format!("taut_kernel_audit_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let proofs = vec![taut_prove::ProofRecord {
        obligation: "Odd + Odd => Even (mod 2)".into(),
        tier: taut_prove::ProofTier::L0Fast,
        span: taut_syntax::Span::default(),
    }];
    let count = export_kernel_proof_bundle(&dir, &proofs, &[]).expect("export kernel bundle");
    assert_eq!(count, 1);

    let audit = verify_proof_certificates_dir(&dir, "kernel").expect("kernel audit");
    assert!(audit.ok, "kernel audit should pass: {:?}", audit);
    assert_eq!(audit.verified, 1);
    assert_eq!(audit.solver, "taut-kernel-v1");

    // Corrupt kernel_proofs.json on disk -> must fail closed!
    let mut bundle: KernelProofBundle =
        serde_json::from_str(&fs::read_to_string(dir.join("kernel_proofs.json")).unwrap()).unwrap();
    assert_eq!(bundle.format, KERNEL_PROOF_FORMAT);
    bundle.certificates[0].obligation = "corrupted".into();
    fs::write(
        dir.join("kernel_proofs.json"),
        serde_json::to_string_pretty(&bundle).unwrap(),
    )
    .unwrap();
    let bad_audit = verify_proof_certificates_dir(&dir, "kernel").expect("tampered audit");
    assert!(!bad_audit.ok, "tampered kernel bundle must fail closed");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn quint_protocol_backend_exports_builtin_and_user_state_machines_with_scope_hashes() {
    let dir = std::env::temp_dir().join(format!("taut_quint_export_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);

    // 1. Built-in distributed protocols -> .qnt + .scope.json
    let builtin_files = export_quint_specs(&dir).expect("export builtin quint specs");
    assert_eq!(builtin_files.len(), 6, "expected 3 .qnt + 3 .scope.json files");
    let fenced_qnt = fs::read_to_string(dir.join("FencedExecution.qnt")).unwrap();
    assert!(fenced_qnt.contains("module FencedExecution {"));
    assert!(fenced_qnt.contains("val safety_inv ="));
    assert!(fenced_qnt.contains("temporal liveness ="));
    let fenced_scope: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(dir.join("FencedExecution.scope.json")).unwrap())
            .unwrap();
    assert_eq!(fenced_scope["format"], "taut-quint-scope-v1");
    assert_eq!(fenced_scope["backend"], "quint");
    assert_eq!(fenced_scope["qnt_sha256"].as_str().unwrap().len(), 64);

    // 2. User `impl StateMachine` -> .qnt + .scope.json
    let user_src = r#"
pub record CounterProto {
    count Int
    active Bool
}

impl StateMachine for CounterProto {
    pub fn step_inc(inout self) {
        self.count = self.count + 1
    }
    pub fn step_stop(inout self) {
        self.active = false
    }
}
"#;
    let prog = parse(user_src).expect("parse user state machine");
    let user_files = export_program_quint_specs(&prog, &dir).expect("export user quint specs");
    assert_eq!(user_files.len(), 2);
    let user_qnt = fs::read_to_string(dir.join("CounterProto.qnt")).unwrap();
    assert!(user_qnt.contains("module CounterProto {"));
    assert!(user_qnt.contains("var count: int"));
    assert!(user_qnt.contains("var active: bool"));
    assert!(user_qnt.contains("action act_step_inc ="));
    assert!(user_qnt.contains("action step = any {"));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn mir_hybrid_summary_reports_exact_coverage_percentage() {
    let synthetic = taut_prove::HybridVerifySummary {
        mir_proved: 3,
        mir_refuted: 1,
        mir_unknown: 0,
        mir_unsupported_fallback: 1,
        ..Default::default()
    };
    assert_eq!(synthetic.total_checked(), 5);
    assert!((synthetic.mir_coverage_pct() - 80.0).abs() < 1e-6);

    let has_z3 = std::process::Command::new("z3")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success());
    if !has_z3 {
        return;
    }

    let src = r#"
pub pure fn double_pos(x Int) Int
    requires x >= 0 && x <= 1000
    ensures result >= 0 && result == x + x
{
    x * 2
}

pub pure fn max2(a Int, b Int) Int
    ensures result >= a && result >= b
{
    if a >= b { a } else { b }
}
"#;
    let prog = parse(src).expect("parse");
    let (diags, summary) = run_mir_hybrid_pass(&prog);
    assert!(diags.is_empty(), "unexpected diagnostics: {:?}", diags);
    assert_eq!(summary.mir_proved, 2);
    assert_eq!(summary.total_checked(), 2);
    assert!((summary.mir_coverage_pct() - 100.0).abs() < 1e-6);
}

#[test]
fn farkas_unsat_kernel_audits_linear_contradictions_fail_closed() {
    // 1. Valid 3-cycle contradiction: (x - y <= 0), (y - z <= 0), (z - x <= -1) with [1, 1, 1] -> 0 <= -1
    let valid_cycle = KernelRule::FarkasUnsat {
        constraints: vec![
            FarkasLinearLe {
                terms: vec![("x".into(), 1), ("y".into(), -1)],
                rhs: 0,
            },
            FarkasLinearLe {
                terms: vec![("y".into(), 1), ("z".into(), -1)],
                rhs: 0,
            },
            FarkasLinearLe {
                terms: vec![("z".into(), 1), ("x".into(), -1)],
                rhs: -1,
            },
        ],
        multipliers: vec![1, 1, 1],
    };
    assert!(
        verify_kernel_rule(&valid_cycle, None).is_ok(),
        "valid 3-cycle Farkas UNSAT proof must pass kernel audit"
    );

    // 2. Valid weighted linear contradiction: (2x + y <= 4), (-x <= -2), (-y <= -1) with [1, 2, 1] -> 0 <= -1
    let valid_weighted = KernelRule::FarkasUnsat {
        constraints: vec![
            FarkasLinearLe {
                terms: vec![("x".into(), 2), ("y".into(), 1)],
                rhs: 4,
            },
            FarkasLinearLe {
                terms: vec![("x".into(), -1)],
                rhs: -2,
            },
            FarkasLinearLe {
                terms: vec![("y".into(), -1)],
                rhs: -1,
            },
        ],
        multipliers: vec![1, 2, 1],
    };
    let cert = KernelProofCert::new(
        1,
        "farkas linear contradiction".into(),
        "L1-SMT".into(),
        vec![valid_weighted],
    );
    let bundle = KernelProofBundle {
        format: KERNEL_PROOF_FORMAT.into(),
        count: 1,
        certificates: vec![cert],
    };
    let dir = std::env::temp_dir().join(format!("taut_farkas_kernel_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    fs::write(
        dir.join("kernel_proofs.json"),
        serde_json::to_string_pretty(&bundle).unwrap(),
    )
    .unwrap();
    let audit = verify_proof_certificates_dir(&dir, "kernel").expect("kernel audit");
    assert!(audit.ok, "valid Farkas bundle must audit cleanly: {:?}", audit);

    // 3. Fail-Closed negative controls:
    // (a) Negative multiplier
    let bad_neg_mult = KernelRule::FarkasUnsat {
        constraints: vec![
            FarkasLinearLe {
                terms: vec![("x".into(), 1)],
                rhs: 0,
            },
            FarkasLinearLe {
                terms: vec![("x".into(), 1)],
                rhs: 1,
            },
        ],
        multipliers: vec![1, -1],
    };
    assert!(verify_kernel_rule(&bad_neg_mult, None).is_err());

    // (b) Non-cancelling variable coefficient
    let bad_uncancelled = KernelRule::FarkasUnsat {
        constraints: vec![
            FarkasLinearLe {
                terms: vec![("x".into(), 1), ("y".into(), -1)],
                rhs: -1,
            },
            FarkasLinearLe {
                terms: vec![("y".into(), 1)],
                rhs: 0,
            },
        ],
        multipliers: vec![1, 1],
    };
    assert!(verify_kernel_rule(&bad_uncancelled, None).is_err());

    // (c) Non-negative RHS (0 <= 0 is NOT a contradiction)
    let bad_non_neg_rhs = KernelRule::FarkasUnsat {
        constraints: vec![
            FarkasLinearLe {
                terms: vec![("x".into(), 1)],
                rhs: 5,
            },
            FarkasLinearLe {
                terms: vec![("x".into(), -1)],
                rhs: -5,
            },
        ],
        multipliers: vec![1, 1],
    };
    assert!(verify_kernel_rule(&bad_non_neg_rhs, None).is_err());

    // (d) Mismatched lengths and empty constraints
    let bad_len = KernelRule::FarkasUnsat {
        constraints: vec![FarkasLinearLe {
            terms: vec![],
            rhs: -1,
        }],
        multipliers: vec![1, 2],
    };
    assert!(verify_kernel_rule(&bad_len, None).is_err());
    let bad_empty = KernelRule::FarkasUnsat {
        constraints: vec![],
        multipliers: vec![],
    };
    assert!(verify_kernel_rule(&bad_empty, None).is_err());

    let _ = fs::remove_dir_all(&dir);
}
