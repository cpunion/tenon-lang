pub mod checker;
pub(crate) mod checker_builtins;
pub mod db;
pub mod gpu_graph;
pub mod gpu_writes;
pub mod mir;

pub use taut_prove::{ghost, l0, mir_verify, modelcheck, proof_kernel, smt, sync_solver};

pub use checker::{
    CastVerdict, CheckReport, Diagnostic, ProofRecord, ProofTier, ScopedBindingDef, ScopedVarTypes,
    SemanticIndex, VerificationSummary, check_program,
    check_type_subsumption, emit_repro_test_from_diagnostics,
};
pub use checker_builtins::{BuiltinTier, builtin_tier, core_builtin_names};
pub use db::{
    IncrementalDb, QueryStats, check_program_cached_on_disk,
    check_program_protocols_cached_on_disk, program_full_hash, program_signature_hash,
};
pub use gpu_graph::{GpuFusionPlan, GpuGraphNode, GpuGraphPlan};
pub use mir::{MirFnSummary, VerifiedMir};
pub use taut_prove::mir_verify::{
    HybridVerifySummary, MirFnVerifyResult, MirVerifyOutcome, MirVerifyReport,
    verify_program_via_mir,
};
pub use taut_prove::modelcheck::{
    FairnessConstraint, FairnessKind, LabeledEdge, LassoCounterexample, LivenessCheckResult,
    ModelCheckCaseResult, ModelCheckSuiteReport, ModelCheckVerdict, TraceEvent,
    TraceRefinementReport, check_builtin_liveness, check_liveness_leads_to,
    check_program_protocols, export_program_quint_specs, export_program_tla_specs,
    export_quint_specs, export_tla_specs, find_fair_liveness_counterexample,
    render_program_quint_specs, render_program_tla_specs, replay_trace_jsonl_file,
    run_all_protocol_checks, verify_runtime_trace,
};
pub use taut_prove::proof_kernel::{
    FarkasLinearLe, KERNEL_PROOF_FORMAT, KernelCmp, KernelProofBundle, KernelProofCert, KernelRule,
    build_kernel_proof_bundle, build_kernel_proof_bundle_with_witnesses, compute_kernel_cert_sha256,
    export_kernel_proof_bundle, export_kernel_proof_bundle_with_witnesses, verify_kernel_cert,
    verify_kernel_proof_bundle_dir, verify_kernel_rule,
};
pub use taut_prove::smt::{
    ExportedProofCert, ProofAuditReport, begin_proof_recording, end_proof_recording,
    export_proof_certificates, solve_batch_parallel, verify_proof_certificates_dir,
};
pub use taut_prove::sync_solver::{
    DistributedAppManifest, ResolvedStreamSpec, ResolvedSubscriberSpec, ResolvedViewSpec,
    SyncArchetypeKind,
};

/// Runs the exact MIR CFG verifier alongside the full AST verifier (`check_program`):
/// - Eligible functions proved by MIR are recorded in `HybridVerifySummary`.
/// - Any function refuted by MIR immediately fails closed with an `M0401` diagnostic
///   carrying the concrete confirmed counterexample.
/// - Unsupported functions cleanly fall back to the full AST verifier.
pub fn verify_program_hybrid(
    program: &taut_syntax::Program,
) -> (CheckReport, HybridVerifySummary) {
    let mut report = checker::check_program(program);
    let (mir_diags, summary) = taut_prove::mir_verify::run_mir_hybrid_pass(program);
    if !mir_diags.is_empty() {
        report.ok = false;
        report.diagnostics.extend(mir_diags);
    }
    (report, summary)
}

#[cfg(test)]
mod hybrid_tests {
    use super::*;
    use taut_syntax::parse;

    #[test]
    fn hybrid_verifier_combines_ast_checker_and_mir_prover_fail_closed() {
        let bad_prog = parse(
            r#"
pub record OrderedPair {
    lo Int
    hi Int
    where lo <= hi
}

pub pure fn make_bad_pair(a Int) OrderedPair {
    OrderedPair { lo = a + 1, hi = a }
}
"#,
        )
        .unwrap();
        let (bad_rep, bad_sum) = verify_program_hybrid(&bad_prog);
        assert!(
            !bad_rep.ok,
            "expected invalid OrderedPair construction to be refuted"
        );
        assert!(
            bad_sum.mir_refuted >= 1
                || bad_rep
                    .diagnostics
                    .iter()
                    .any(|d| d.code == "M0401" || d.code.starts_with('E')),
            "expected concrete refutation, got summary={:?} diags={:?}",
            bad_sum,
            bad_rep.diagnostics
        );

        let nan_prog = parse(
            r#"
pub record UnboundedBox {
    lo Float
    hi Float
    where lo <= hi
}
pub pure fn unsafe_width(b UnboundedBox) Float
    ensures result >= 0.0
{
    b.hi - b.lo
}
"#,
        )
        .unwrap();
        let (nan_rep, nan_sum) = verify_program_hybrid(&nan_prog);
        assert!(
            !nan_rep.ok,
            "unbounded Float `-Inf - (-Inf) = NaN` must be rejected"
        );
        assert_eq!(
            nan_sum.mir_proved, 0,
            "extended MIR must NOT falsely prove unbounded Float arithmetic"
        );
    }
}
