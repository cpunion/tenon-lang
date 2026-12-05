//! Taut formal proof, SMT/Z3, MIR CFG verification, model-checking, ghost-erasure,
//! and distributed sync-topology solver engine.
//!
//! Purely depends on `taut-syntax` and `taut-mir` (zero circular dependency with
//! `taut-verify`'s typechecker; 100% `wasm32-unknown-unknown` compatible).

pub mod diag;
pub mod ghost;
pub mod l0;
pub mod mir_verify;
pub(crate) mod mir_verify_ext;
pub mod modelcheck;
pub mod proof_kernel;
pub mod smt;
pub mod sync_solver;

pub use diag::{CastVerdict, Diagnostic, ProofRecord, ProofTier};
pub use mir_verify::{
    HybridVerifySummary, MirFnVerifyResult, MirVerifyOutcome, MirVerifyReport,
    run_mir_hybrid_pass, verify_program_via_mir, verify_program_via_mir_m5,
};
pub use modelcheck::{
    FairnessConstraint, FairnessKind, LabeledEdge, LassoCounterexample, LivenessCheckResult,
    ModelCheckCaseResult, ModelCheckSuiteReport, ModelCheckVerdict, TraceEvent,
    TraceRefinementReport, check_builtin_liveness, check_liveness_leads_to,
    check_program_protocols, export_program_quint_specs, export_program_tla_specs,
    export_quint_specs, export_tla_specs, find_fair_liveness_counterexample,
    render_program_quint_specs, render_program_tla_specs, replay_trace_jsonl_file,
    run_all_protocol_checks, verify_runtime_trace,
};
pub use proof_kernel::{
    FarkasLinearLe, KERNEL_PROOF_FORMAT, KernelCmp, KernelProofBundle, KernelProofCert, KernelRule,
    build_kernel_proof_bundle, build_kernel_proof_bundle_with_witnesses, compute_kernel_cert_sha256,
    export_kernel_proof_bundle, export_kernel_proof_bundle_with_witnesses, verify_kernel_cert,
    verify_kernel_proof_bundle_dir, verify_kernel_rule,
};
pub use smt::{
    ExportedProofCert, ProofAuditReport, begin_proof_recording, end_proof_recording,
    export_proof_certificates, solve_batch_parallel, verify_proof_certificates_dir,
};
pub use sync_solver::{
    DistributedAppManifest, ResolvedStreamSpec, ResolvedSubscriberSpec, ResolvedViewSpec,
    SyncArchetypeKind,
};
