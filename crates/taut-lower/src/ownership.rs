//! Unified backend-agnostic Ownership & POD Optimization Plan.
//!
//! Combines `taut-mir` SSA/CFG liveness (Last-Use Move spans), `taut-verify` Tier-2 escape
//! analysis (non-escaping & stack-promotable locals), and [`LayoutTable`] POD classification
//! into a single immutable plan consumed by Cranelift JIT and LLVM AOT/WASM backends.

use std::collections::{BTreeMap, BTreeSet};
use taut_mir::MirProgram;
use taut_verify::VerifiedMir;

use crate::layout::LayoutTable;

#[derive(Debug, Clone, Default)]
pub struct OwnershipPlan {
    /// Per-function byte offsets (`span.start`) of owned RC local reads proved to be Last-Use Moves.
    pub last_use_move_spans: BTreeMap<String, BTreeSet<usize>>,
    /// Per-function locals proved non-escaping (eliminates COW uniqueness checks).
    pub non_escaping_vars: BTreeMap<String, BTreeSet<String>>,
    /// Per-function immutable scalar-only locals eligible for zero-malloc stack `alloca` promotion.
    pub stack_promotable_vars: BTreeMap<String, BTreeSet<String>>,
    /// Record names classified as scalar-only POD values (no RC fields, no `Drop`, no C layout).
    pub pod_records: BTreeSet<String>,
    /// Record names classified as small POD values (`1..=8` scalar fields) eligible for flat/sret lowering.
    pub small_pod_records: BTreeSet<String>,
}

impl OwnershipPlan {
    /// Builds a unified ownership plan directly from verified MIR facts, SSA liveness MIR, and layouts.
    pub fn from_mir(
        verified: Option<&VerifiedMir>,
        ssa: Option<&MirProgram>,
        layouts: &LayoutTable,
    ) -> Self {
        let non_escaping_vars = verified
            .map(|v| v.non_escaping_vars.clone())
            .unwrap_or_default();
        let stack_promotable_vars = verified
            .map(|v| v.stack_promotable_vars.clone())
            .unwrap_or_default();
        let last_use_move_spans = ssa
            .map(taut_mir::collect_last_use_move_spans)
            .unwrap_or_default();
        Self::from_parts(
            non_escaping_vars,
            stack_promotable_vars,
            last_use_move_spans,
            layouts,
        )
    }

    /// Builds a unified ownership plan from pre-extracted option maps and [`LayoutTable`].
    pub fn from_parts(
        non_escaping_vars: BTreeMap<String, BTreeSet<String>>,
        stack_promotable_vars: BTreeMap<String, BTreeSet<String>>,
        last_use_move_spans: BTreeMap<String, BTreeSet<usize>>,
        layouts: &LayoutTable,
    ) -> Self {
        let mut pod_records = BTreeSet::new();
        let mut small_pod_records = BTreeSet::new();
        for (name, rec) in &layouts.records {
            if rec.is_pod() {
                pod_records.insert(name.clone());
            }
            if rec.is_small_pod() {
                small_pod_records.insert(name.clone());
            }
        }
        Self {
            last_use_move_spans,
            non_escaping_vars,
            stack_promotable_vars,
            pod_records,
            small_pod_records,
        }
    }

    #[inline]
    pub fn is_last_use_move(&self, fn_name: &str, span_start: usize) -> bool {
        self.last_use_move_spans
            .get(fn_name)
            .is_some_and(|s| s.contains(&span_start))
    }

    #[inline]
    pub fn is_non_escaping(&self, fn_name: &str, var_name: &str) -> bool {
        self.non_escaping_vars
            .get(fn_name)
            .is_some_and(|s| s.contains(var_name))
    }

    #[inline]
    pub fn is_stack_promotable(&self, fn_name: &str, var_name: &str) -> bool {
        self.stack_promotable_vars
            .get(fn_name)
            .is_some_and(|s| s.contains(var_name))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lower_interfaces::prepare_program_for_codegen;
    use taut_mir::lower_program_to_mir;
    use taut_syntax::parse;
    use taut_verify::check_program;

    #[test]
    fn ownership_plan_unifies_pod_escape_and_last_use_moves() {
        let src = r#"
pub record Point { x Int, y Int }
pub record Named { label Text, value Int }

pub fn sum_point(a Int, b Int) Int {
    let p = Point { x = a, y = b }
    p.x + p.y
}

pub fn forward_label(s Text) Int {
    let t = s
    len(t)
}
"#;
        let prog = parse(src).unwrap();
        let rep = check_program(&prog);
        assert!(rep.ok, "unexpected diagnostics: {:?}", rep.diagnostics);
        let ssa = lower_program_to_mir(&prog);
        let prep = prepare_program_for_codegen(&prog).unwrap();
        let layouts = LayoutTable::compute(&prep);
        let plan = OwnershipPlan::from_mir(Some(&rep.mir), Some(&ssa), &layouts);

        assert!(plan.pod_records.contains("Point"));
        assert!(plan.small_pod_records.contains("Point"));
        assert!(!plan.pod_records.contains("Named"));
        assert!(plan.is_stack_promotable("sum_point", "p"));
    }
}
