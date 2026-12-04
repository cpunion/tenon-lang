use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use taut_syntax::Span;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ProofTier {
    L0Fast,
    L1Smt,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProofRecord {
    pub obligation: String,
    pub tier: ProofTier,
    pub span: Span,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Diagnostic {
    pub code: String,
    pub message: String,
    pub span: Span,
    pub notes: Vec<String>,
    pub counterexample: BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum CastVerdict {
    /// Statically proved `src <: dst` (zero runtime check, returns `T`).
    Infallible,
    /// Partial overlap: requires runtime check returning `Result[T, Text]`.
    Fallible,
    /// Provably disjoint (`src ∩ dst == ∅`): cast can never succeed (`E0416`).
    Disjoint(String),
}
