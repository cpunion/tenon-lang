pub mod checker;
pub(crate) mod checker_builtins;
pub mod db;
pub mod evolve;
pub mod ghost;
pub mod gpu_graph;
pub mod gpu_writes;
pub mod l0;
pub mod mir;
pub mod mir_verify;
pub(crate) mod mir_verify_ext;
pub mod modelcheck;
pub mod smt;
pub mod sync_solver;

pub use checker::{
    CastVerdict, CheckReport, Diagnostic, ProofRecord, ProofTier, check_program,
    check_type_subsumption, emit_repro_test_from_diagnostics,
};
pub use checker_builtins::{BuiltinTier, builtin_tier, core_builtin_names};
pub use db::{
    IncrementalDb, QueryStats, check_program_cached_on_disk,
    check_program_protocols_cached_on_disk, program_full_hash, program_signature_hash,
};
pub use evolve::{
    CompatVerdict, EvolutionLockEntry, EvolutionReport, LensVerification, append_evolution_lock,
    check_evolution, emit_expand_contract_sql, verify_pure_migration_fns,
};
pub use gpu_graph::{GpuFusionPlan, GpuGraphNode, GpuGraphPlan};
pub use mir::{MirFnSummary, VerifiedMir};
pub use mir_verify::{
    HybridVerifySummary, MirFnVerifyResult, MirVerifyOutcome, MirVerifyReport,
    verify_program_hybrid, verify_program_via_mir,
};
pub use smt::{
    ExportedProofCert, ProofAuditReport, begin_proof_recording, end_proof_recording,
    export_proof_certificates, solve_batch_parallel, verify_proof_certificates_dir,
};
pub use modelcheck::{
    FairnessConstraint, FairnessKind, LabeledEdge, LassoCounterexample, LivenessCheckResult,
    ModelCheckCaseResult, ModelCheckSuiteReport, ModelCheckVerdict,
    TraceEvent, TraceRefinementReport, check_builtin_liveness, check_liveness_leads_to,
    check_program_protocols, export_program_tla_specs,
    export_tla_specs, find_fair_liveness_counterexample, render_program_tla_specs,
    replay_trace_jsonl_file, run_all_protocol_checks, verify_runtime_trace,
};
pub use sync_solver::{
    DistributedAppManifest, ResolvedStreamSpec, ResolvedSubscriberSpec, ResolvedViewSpec,
    SyncArchetypeKind,
};

#[cfg(test)]
mod tests;
