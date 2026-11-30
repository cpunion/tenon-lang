use crate::smt::{SmtOutcome, SmtQuery, SmtSort, encode_smt_tdiv};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use tenon_syntax::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CompatVerdict {
    HotfixCompatible,
    WideningBackwardSafe,
    NarrowingBreaking,
    DivergentBreaking,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EntityCompatReport {
    pub entity_id: String,
    pub record_name: String,
    pub verdict: CompatVerdict,
    pub upgrade_safe: bool,
    pub downgrade_safe: bool,
    pub counterexample: BTreeMap<String, String>,
    pub residual_domain: Option<String>,
    pub added_optional_fields: Vec<String>,
    pub lens_verified: Option<LensVerification>,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LensVerification {
    pub entity: String,
    pub from_ver: String,
    pub to_ver: String,
    pub totality_proved: bool,
    pub roundtrip_proved: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reup_proved: Option<bool>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub counterexample: BTreeMap<String, String>,
    pub retained_fields: Vec<String>,
    pub allow_loss_fields: Vec<String>,
    pub details: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvolutionReport {
    pub v1_receipt_sha256: String,
    pub v2_receipt_sha256: String,
    pub safe_to_release: bool,
    pub entities: Vec<EntityCompatReport>,
    pub capability_checks: Vec<CapabilityCheckResult>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CapabilityCheckResult {
    pub operation: String,
    pub required: Vec<String>,
    pub supported: Vec<String>,
    pub compatible: bool,
}

/// Compare two program revisions (`v1` deployed basis vs `v2` candidate) using SMT compatibility deduction.
pub fn check_evolution(v1: &Program, v2: &Program) -> EvolutionReport {
    let v1_hash = receipt_hash(v1);
    let v2_hash = receipt_hash(v2);

    let v1_pure = collect_pure_fns(v1);
    let v2_pure = collect_pure_fns(v2);
    let v1_aliases = collect_type_aliases(v1);
    let v2_aliases = collect_type_aliases(v2);
    let v2_enums = collect_enums(v2);
    let v2_records = collect_all_records(v2);

    let v1_entities = collect_evolve_records(v1);
    let v2_entities = collect_evolve_records(v2);
    let v2_evolutions = collect_evolutions(v2);

    let mut entity_reports = Vec::new();
    let mut all_safe = true;

    for (eid, rec1) in &v1_entities {
        let Some(rec2) = v2_entities.get(eid) else {
            all_safe = false;
            entity_reports.push(EntityCompatReport {
                entity_id: eid.clone(),
                record_name: rec1.name.clone(),
                verdict: CompatVerdict::DivergentBreaking,
                upgrade_safe: false,
                downgrade_safe: false,
                counterexample: BTreeMap::new(),
                residual_domain: Some("entire entity removed".into()),
                added_optional_fields: Vec::new(),
                lens_verified: None,
                notes: vec![format!("entity `{}` removed in candidate v2", eid)],
            });
            continue;
        };

        let report = compare_record_versions(
            eid,
            rec1,
            rec2,
            &v1_pure,
            &v2_pure,
            &v1_aliases,
            &v2_aliases,
            &v2_enums,
            &v2_records,
            v2_evolutions.get(&rec2.name),
        );
        // If an explicit `evolution` lens is declared, release safety ALWAYS requires that lens
        // to verify cleanly (a widening verdict must never mask a broken declared lens).
        let resolved = if let Some(lens) = &report.lens_verified {
            lens.totality_proved && lens.roundtrip_proved && lens.reup_proved.unwrap_or(true)
        } else {
            matches!(
                report.verdict,
                CompatVerdict::HotfixCompatible | CompatVerdict::WideningBackwardSafe
            )
        };
        if !resolved {
            all_safe = false;
        }
        entity_reports.push(report);
    }

    // Check capability subset compatibility (`required(record, op) ⊆ supported(consumer, op)`)
    let capability_checks = check_capabilities(v1, v2);
    if capability_checks.iter().any(|c| !c.compatible) {
        all_safe = false;
    }

    EvolutionReport {
        v1_receipt_sha256: v1_hash,
        v2_receipt_sha256: v2_hash,
        safe_to_release: all_safe,
        entities: entity_reports,
        capability_checks,
    }
}

/// Verifies ordinary `pure fn` migration functions (`upgrade`, `downgrade`, optional `reup`)
/// between two record definitions in `program` using the exact same Z3 symbolic verifier used
/// for `evolution` blocks (ADR-0002).
#[allow(clippy::too_many_arguments)]
pub fn verify_pure_migration_fns(
    program: &Program,
    v1_record_name: &str,
    v2_record_name: &str,
    up_fn_name: &str,
    down_fn_name: &str,
    reup_fn_name: Option<&str>,
    retain_fields: &[String],
    allow_loss_fields: &[String],
) -> Result<LensVerification, String> {
    let records = collect_all_records(program);
    let rec1 = records
        .get(v1_record_name)
        .ok_or_else(|| format!("v1 record `{}` not found", v1_record_name))?;
    let rec2 = records
        .get(v2_record_name)
        .ok_or_else(|| format!("v2 record `{}` not found", v2_record_name))?;
    let pure_fns = collect_pure_fns(program);
    let up_fn = pure_fns
        .get(up_fn_name)
        .ok_or_else(|| format!("pure fn `{}` not found", up_fn_name))?;
    let down_fn = pure_fns
        .get(down_fn_name)
        .ok_or_else(|| format!("pure fn `{}` not found", down_fn_name))?;
    let reup_fn = match reup_fn_name {
        Some(nm) => Some(
            pure_fns
                .get(nm)
                .ok_or_else(|| format!("pure fn `{}` not found", nm))?,
        ),
        None => None,
    };
    let aliases = collect_type_aliases(program);
    let enums = collect_enums(program);

    let f1_map = index_fields_by_identity(rec1);
    let f2_map = index_fields_by_identity(rec2);
    let added_fields: Vec<String> = f2_map
        .iter()
        .filter(|(slot, _)| !f1_map.contains_key(*slot))
        .map(|(_, f2)| f2.name.clone())
        .collect();

    Ok(verify_lens_core(
        v2_record_name,
        v1_record_name,
        v2_record_name,
        rec1,
        rec2,
        &pure_fns,
        &pure_fns,
        &aliases,
        &aliases,
        &enums,
        &records,
        &[],
        Some(up_fn),
        Some(down_fn),
        reup_fn,
        retain_fields,
        allow_loss_fields,
        &added_fields,
    ))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScalarSort {
    Int(ScalarKind),
    Text,
    Opaque,
    Bool,
}

impl ScalarSort {
    fn to_smt(self) -> SmtSort {
        match self {
            ScalarSort::Int(_) | ScalarSort::Text | ScalarSort::Opaque => SmtSort::Int,
            ScalarSort::Bool => SmtSort::Bool,
        }
    }
}

fn field_scalar_sort(
    ty: &TypeExpr,
    aliases: &BTreeMap<String, TypeAliasDecl>,
) -> Result<ScalarSort, String> {
    let base = resolve_alias_base(ty, aliases);
    let name = base.display_name();
    if name == "Bool" {
        Ok(ScalarSort::Bool)
    } else if let Some(k) = ScalarKind::from_name(&name).filter(|k| k.is_int()) {
        Ok(ScalarSort::Int(k))
    } else if name == "Text" {
        Ok(ScalarSort::Text)
    } else if ScalarKind::from_name(&name).is_some_and(|k| k.is_float()) {
        Err(format!(
            "floating-point field type `{}` is not yet supported in evolution lens SMT",
            name
        ))
    } else {
        // Opaque discrete scalar domain (e.g. distinct ID / String-like type)
        Ok(ScalarSort::Opaque)
    }
}

fn resolve_alias_base<'a>(
    ty: &'a TypeExpr,
    aliases: &'a BTreeMap<String, TypeAliasDecl>,
) -> &'a TypeExpr {
    let mut cur = ty;
    let mut seen = BTreeSet::new();
    while let TypeExpr::Named { name, args, .. } = cur {
        if !args.is_empty() || !seen.insert(name.as_str()) {
            break;
        }
        if let Some(ta) = aliases.get(name) {
            cur = &ta.base;
        } else {
            break;
        }
    }
    cur
}

// A leading 1 byte makes this encoding injective, including for strings starting with NUL.
fn text_term(text: &str) -> String {
    text.bytes()
        .fold("1".to_owned(), |n, byte| format!("(+ (* {n} 256) {byte})"))
}

fn int_domain(kind: ScalarKind, term: &str) -> String {
    let lo = kind.min_i128().expect("integer kind");
    let hi = kind.max_i128().expect("integer kind");
    let lo = if lo < 0 {
        format!("(- {})", -lo)
    } else {
        lo.to_string()
    };
    format!("(and (<= {lo} {term}) (<= {term} {hi}))")
}

fn is_option_type(ty: &TypeExpr) -> bool {
    matches!(ty, TypeExpr::Named { name, .. } if name == "Option")
}

fn option_inner_type(ty: &TypeExpr) -> Option<&TypeExpr> {
    match ty {
        TypeExpr::Named { name, args, .. } if name == "Option" && args.len() == 1 => Some(&args[0]),
        _ => None,
    }
}

fn encode_record_predicates(
    rec: &RecordDecl,
    field_terms: &BTreeMap<String, String>,
    pure_scope: &BTreeMap<String, FnDecl>,
    aliases: &BTreeMap<String, TypeAliasDecl>,
) -> Result<String, String> {
    let enums = BTreeMap::new();
    let records = BTreeMap::new();
    let mut eval = LensEval::new(pure_scope, &enums, &records, &[], aliases);
    let mut env = BTreeMap::new();
    for f in &rec.fields {
        let term = field_terms
            .get(&f.name)
            .ok_or_else(|| format!("missing field `{}`", f.name))?;
        let sort = field_scalar_sort(&f.ty, aliases)?;
        // Constructed types need their full payload to participate in predicates.
        // The term map contains only their tag; leave such references unsupported.
        if sort != ScalarSort::Opaque {
            env.insert(
                f.name.clone(),
                SymVal::Scalar {
                    sort,
                    term: term.clone(),
                },
            );
        }
    }
    for f in &rec.fields {
        if let Some(value) = env.get(&f.name).cloned() {
            eval.require_type(&f.ty, &value, &env)?;
            if let Some(pred) = &f.predicate {
                let mut local = env.clone();
                local.insert("self".into(), value);
                let test = LensEval::expect_bool(&eval.eval_expr(pred, &local)?)?;
                eval.require(test);
            }
        } else if f.predicate.is_some() || aliases.contains_key(&f.ty.display_name()) {
            return Err(format!("unmodeled refined field `{}`", f.name));
        }
    }
    env.insert(
        "self".into(),
        SymVal::Record {
            name: rec.name.clone(),
            fields: env.clone(),
        },
    );
    for pred in rec
        .where_clauses
        .iter()
        .chain(rec.invariants.iter().map(|inv| &inv.expr))
    {
        let test = LensEval::expect_bool(&eval.eval_expr(pred, &env)?)?;
        eval.require(test);
    }
    Ok(conjoin(&eval.safety_obligations))
}

#[allow(clippy::too_many_arguments)]
fn compare_record_versions(
    eid: &str,
    rec1: &RecordDecl,
    rec2: &RecordDecl,
    v1_pure: &BTreeMap<String, FnDecl>,
    v2_pure: &BTreeMap<String, FnDecl>,
    v1_aliases: &BTreeMap<String, TypeAliasDecl>,
    v2_aliases: &BTreeMap<String, TypeAliasDecl>,
    v2_enums: &BTreeMap<String, EnumDecl>,
    v2_records: &BTreeMap<String, RecordDecl>,
    evo_lens: Option<&EvolutionDecl>,
) -> EntityCompatReport {
    let f1_map = index_fields_by_identity(rec1);
    let f2_map = index_fields_by_identity(rec2);

    let mut added_optional = Vec::new();
    let mut added_all = Vec::new();
    let mut breaking_schema_changes = Vec::new();
    let mut notes = Vec::new();

    for (slot, f2) in &f2_map {
        if !f1_map.contains_key(slot) {
            added_all.push(f2.name.clone());
            if f2.default.is_some() || is_option_type(&f2.ty) {
                added_optional.push(f2.name.clone());
                notes.push(format!(
                    "field `{}` added with default/Option: backward-compatible, mark `retain_on_downgrade`",
                    f2.name
                ));
            } else {
                breaking_schema_changes.push(format!(
                    "field `{}` added as required without default",
                    f2.name
                ));
                notes.push(format!(
                    "field `{}` added as required without default: breaking upgrade (requires evolution lens)",
                    f2.name
                ));
            }
        }
    }

    for (slot, f1) in &f1_map {
        match f2_map.get(slot) {
            None => {
                breaking_schema_changes.push(format!("field `{}` removed in v2", f1.name));
                notes.push(format!(
                    "field `{}` removed in v2: breaking schema change (requires evolution lens)",
                    f1.name
                ));
            }
            Some(f2) => {
                let t1 = normalize_base_type_name(&f1.ty, v1_aliases);
                let t2 = normalize_base_type_name(&f2.ty, v2_aliases);
                if t1 != t2 {
                    breaking_schema_changes.push(format!(
                        "field `{}` changed type from `{}` to `{}`",
                        f1.name,
                        f1.ty.display_name(),
                        f2.ty.display_name()
                    ));
                    notes.push(format!(
                        "field `{}` changed type from `{}` to `{}` between versions: requires verified `evolution` lens",
                        f1.name,
                        f1.ty.display_name(),
                        f2.ty.display_name()
                    ));
                }
            }
        }
    }

    // Build shared variable declarations & exact field substitution maps for P1 and P2.
    let mut shared_vars: BTreeMap<String, SmtSort> = BTreeMap::new();
    let mut v1_field_terms: BTreeMap<String, String> = BTreeMap::new();
    let mut v2_field_terms: BTreeMap<String, String> = BTreeMap::new();
    let mut encode_err: Option<String> = None;

    for (slot, f1) in &f1_map {
        let var = f1.name.clone();
        let sort = match field_scalar_sort(&f1.ty, v1_aliases) {
            Ok(s) => s.to_smt(),
            Err(e) => {
                encode_err.get_or_insert(e);
                SmtSort::Int
            }
        };
        shared_vars.insert(var.clone(), sort);
        v1_field_terms.insert(f1.name.clone(), var.clone());
        if let Some(f2) = f2_map.get(slot) {
            v2_field_terms.insert(f2.name.clone(), var);
        }
    }
    // Include newly added v2 fields so v2 predicates over added fields are encoded (not dropped!).
    // When an added field has a default value, use that default term in the upgrade check.
    let mut v2_up_field_terms = v2_field_terms.clone();
    let mut defaults = LensEval::new(v2_pure, v2_enums, v2_records, &[], v2_aliases);
    for (slot, f2) in &f2_map {
        if !f1_map.contains_key(slot) {
            let mut var = format!("v2_added__{}", f2.name);
            while shared_vars.contains_key(&var) {
                var.push('_');
            }
            let sort = if is_option_type(&f2.ty) {
                SmtSort::Int
            } else {
                match field_scalar_sort(&f2.ty, v2_aliases) {
                    Ok(s) => s.to_smt(),
                    Err(e) => {
                        encode_err.get_or_insert(e);
                        SmtSort::Int
                    }
                }
            };
            shared_vars.insert(var.clone(), sort);
            v2_field_terms.insert(f2.name.clone(), var.clone());
            if let Some(def) = &f2.default {
                match defaults.eval_expr(def, &BTreeMap::new()) {
                    Ok(SymVal::Scalar { term, .. }) | Ok(SymVal::Enum { tag: term, .. }) => {
                        v2_up_field_terms.insert(f2.name.clone(), term);
                    }
                    Ok(_) => {
                        encode_err
                            .get_or_insert_with(|| format!("unsupported default for {}", f2.name));
                    }
                    Err(e) => {
                        encode_err.get_or_insert(e);
                    }
                }
            } else {
                v2_up_field_terms.insert(f2.name.clone(), var);
            }
        }
    }

    let p1_res = encode_record_predicates(rec1, &v1_field_terms, v1_pure, v1_aliases);
    let p2_up_res = encode_record_predicates(rec2, &v2_up_field_terms, v2_pure, v2_aliases);
    let p2_res = encode_record_predicates(rec2, &v2_field_terms, v2_pure, v2_aliases);

    let (upgrade_safe, downgrade_safe, counterexample, residual_domain, verdict) = match (
        encode_err, p1_res, p2_up_res, p2_res,
    ) {
        (Some(err), _, _, _)
        | (None, Err(err), _, _)
        | (None, _, Err(err), _)
        | (None, _, _, Err(err)) => {
            notes.push(format!("SMT unencodable predicate (Fail-Closed): {}", err));
            (
                false,
                false,
                BTreeMap::new(),
                Some(format!("unencodable predicate: {}", err)),
                CompatVerdict::DivergentBreaking,
            )
        }
        (None, Ok(p1), Ok(p2_up), Ok(p2)) => {
            let mut q_up = SmtQuery::new(BTreeMap::new());
            for (v, s) in &shared_vars {
                q_up.vars.insert(v.clone(), *s);
            }
            q_up.premises.push(p1.clone());
            defaults.safety_obligations.push(p2_up);
            q_up.goal = conjoin(&defaults.safety_obligations);
            let up_res = q_up.solve();

            let mut q_down = SmtQuery::new(BTreeMap::new());
            for (v, s) in &shared_vars {
                q_down.vars.insert(v.clone(), *s);
            }
            q_down.premises.push(p2.clone());
            q_down.goal = p1.clone();
            let down_res = q_down.solve();

            let up_ok = matches!(up_res, SmtOutcome::Proved) && breaking_schema_changes.is_empty();
            let down_ok = matches!(down_res, SmtOutcome::Proved)
                && added_optional.is_empty()
                && breaking_schema_changes.is_empty();

            let mut ce_out = BTreeMap::new();
            let mut res_dom = None;
            let verdict = if !breaking_schema_changes.is_empty() {
                res_dom = Some(breaking_schema_changes.join("; "));
                CompatVerdict::DivergentBreaking
            } else {
                match (&up_res, &down_res) {
                    (SmtOutcome::Proved, SmtOutcome::Proved) if added_optional.is_empty() => {
                        notes.push(
                            "SMT proved P_v1 <=> P_v2: zero-downtime HotfixCompatible".into(),
                        );
                        CompatVerdict::HotfixCompatible
                    }
                    (SmtOutcome::Proved, _) => {
                        if let SmtOutcome::Counterexample(ce) = down_res {
                            ce_out = ce;
                            notes.push(
                                    "upgrade is safe (P_v1 => P_v2), but downgrade/rolling old-reads-new has counterexample"
                                        .into(),
                                );
                        }
                        CompatVerdict::WideningBackwardSafe
                    }
                    (SmtOutcome::Counterexample(ce), SmtOutcome::Proved) => {
                        ce_out = ce.clone();
                        res_dom = Some(format!("(and {} (not {}))", p1, p2));
                        notes.push(
                                "BREAKING narrowing: P_v1 ⇏ P_v2; requires verified evolution lens covering residual domain Δ"
                                    .into(),
                            );
                        CompatVerdict::NarrowingBreaking
                    }
                    (SmtOutcome::Counterexample(ce), _) => {
                        ce_out = ce.clone();
                        res_dom = Some(format!("(and {} (not {}))", p1, p2));
                        notes.push("BREAKING divergent predicate change".into());
                        CompatVerdict::DivergentBreaking
                    }
                    (SmtOutcome::Unknown(msg), _) => {
                        notes.push(format!("SMT unknown (Fail-Closed): {}", msg));
                        CompatVerdict::DivergentBreaking
                    }
                }
            };
            (up_ok, down_ok, ce_out, res_dom, verdict)
        }
    };

    // If a bidirectional `evolution` lens is declared in v2, statically prove Laws 1, 2, and 3!
    let lens_verified = evo_lens.map(|lens| {
        verify_lens_core(
            &lens.entity,
            &lens.from_ver,
            &lens.to_ver,
            rec1,
            rec2,
            v1_pure,
            v2_pure,
            v1_aliases,
            v2_aliases,
            v2_enums,
            v2_records,
            &lens.archives,
            lens.up.as_ref(),
            lens.down.as_ref(),
            lens.reup.as_ref(),
            &lens.retain_fields,
            &lens.allow_loss_fields,
            &added_all,
        )
    });

    EntityCompatReport {
        entity_id: eid.to_string(),
        record_name: rec2.name.clone(),
        verdict,
        upgrade_safe,
        downgrade_safe,
        counterexample,
        residual_domain,
        added_optional_fields: added_optional,
        lens_verified,
        notes,
    }
}

// ============================================================================
// Sound Symbolic Evaluator & Z3 Verifier for Bidirectional Migration Lenses
// ============================================================================

#[derive(Debug, Clone)]
enum SymVal {
    Scalar {
        sort: ScalarSort,
        term: String,
    },
    /// Unified representation for `Option[T]`, `Result[T, E]`, and user-defined `enum`s.
    /// Each variant name receives a deterministic Int tag; `possible_tags` tracks which
    /// tags can actually occur on feasible paths, and `payloads` maps each constructed
    /// variant name to its symbolic payload values.
    Enum {
        tag: String,
        possible_tags: BTreeSet<i64>,
        payloads: BTreeMap<String, Vec<SymVal>>,
    },
    Record {
        name: String,
        fields: BTreeMap<String, SymVal>,
    },
    Tuple(Vec<SymVal>),
}

struct LensEval<'a> {
    vars: BTreeMap<String, SmtSort>,
    extra_premises: Vec<String>,
    /// Division/modulo non-zero proof obligations collected under current branch path condition.
    safety_obligations: Vec<String>,
    path_cond: String,
    variant_tags: BTreeMap<String, i64>,
    next_tag: i64,
    pure_scope: &'a BTreeMap<String, FnDecl>,
    active_helpers: BTreeSet<String>,
    enums: &'a BTreeMap<String, EnumDecl>,
    records: &'a BTreeMap<String, RecordDecl>,
    archives: BTreeMap<String, RecordDecl>,
    aliases: &'a BTreeMap<String, TypeAliasDecl>,
}

impl<'a> LensEval<'a> {
    fn new(
        pure_scope: &'a BTreeMap<String, FnDecl>,
        enums: &'a BTreeMap<String, EnumDecl>,
        records: &'a BTreeMap<String, RecordDecl>,
        archive_decls: &[RecordDecl],
        aliases: &'a BTreeMap<String, TypeAliasDecl>,
    ) -> Self {
        let mut variant_tags = BTreeMap::new();
        variant_tags.insert("None".into(), 0);
        variant_tags.insert("Some".into(), 1);
        variant_tags.insert("Err".into(), 2);
        variant_tags.insert("Ok".into(), 3);
        let mut next_tag = 4i64;
        for ed in enums.values() {
            for v in &ed.variants {
                if !variant_tags.contains_key(&v.name) {
                    variant_tags.insert(v.name.clone(), next_tag);
                    next_tag += 1;
                }
            }
        }
        let mut archives = BTreeMap::new();
        for a in archive_decls {
            archives.insert(a.name.clone(), a.clone());
        }
        Self {
            vars: BTreeMap::new(),
            extra_premises: Vec::new(),
            safety_obligations: Vec::new(),
            path_cond: "true".into(),
            variant_tags,
            next_tag,
            pure_scope,
            active_helpers: BTreeSet::new(),
            enums,
            records,
            archives,
            aliases,
        }
    }

    fn tag_of(&mut self, variant_name: &str) -> i64 {
        let short = variant_name.rsplit('.').next().unwrap_or(variant_name);
        if let Some(&t) = self.variant_tags.get(short) {
            t
        } else {
            let t = self.next_tag;
            self.next_tag += 1;
            self.variant_tags.insert(short.to_string(), t);
            t
        }
    }

    // Solver identifiers never contain source names or flattened field paths.
    fn fresh_var(&mut self, sort: SmtSort) -> String {
        let name = format!("lens_input_{}", self.vars.len());
        self.vars.insert(name.clone(), sort);
        name
    }

    fn fresh_sym_for_type(
        &mut self,
        ty: &TypeExpr,
        aliases: &BTreeMap<String, TypeAliasDecl>,
    ) -> Result<SymVal, String> {
        if let Some(inner) = option_inner_type(ty) {
            let tag_var = self.fresh_var(SmtSort::Int);
            let none_tag = self.tag_of("None");
            let some_tag = self.tag_of("Some");
            self.extra_premises.push(format!(
                "(or (= {} {}) (= {} {}))",
                tag_var, none_tag, tag_var, some_tag
            ));
            let inner_val = self.fresh_sym_for_type(inner, aliases)?;
            let mut possible_tags = BTreeSet::new();
            possible_tags.insert(none_tag);
            possible_tags.insert(some_tag);
            let mut payloads = BTreeMap::new();
            payloads.insert("Some".into(), vec![inner_val]);
            return Ok(SymVal::Enum {
                tag: tag_var,
                possible_tags,
                payloads,
            });
        }
        let base = resolve_alias_base(ty, aliases);
        if let TypeExpr::Named { name, args, .. } = base {
            if args.is_empty() {
                if let Some(arch) = self.archives.get(name).cloned() {
                    return self.fresh_sym_for_record(&arch, aliases);
                }
                if let Some(rec) = self.records.get(name).cloned() {
                    return self.fresh_sym_for_record(&rec, aliases);
                }
                if let Some(ed) = self.enums.get(name).cloned() {
                    let tag_var = self.fresh_var(SmtSort::Int);
                    let mut possible_tags = BTreeSet::new();
                    let mut tag_disj = Vec::new();
                    let mut payloads = BTreeMap::new();
                    for v in &ed.variants {
                        let t = self.tag_of(&v.name);
                        possible_tags.insert(t);
                        tag_disj.push(format!("(= {} {})", tag_var, t));
                        if !v.fields.is_empty() {
                            let mut pvals = Vec::new();
                            for pf in &v.fields {
                                pvals.push(self.fresh_sym_for_type(&pf.ty, aliases)?);
                            }
                            payloads.insert(v.name.clone(), pvals);
                        }
                    }
                    if !tag_disj.is_empty() {
                        self.extra_premises
                            .push(format!("(or {})", tag_disj.join(" ")));
                    }
                    return Ok(SymVal::Enum {
                        tag: tag_var,
                        possible_tags,
                        payloads,
                    });
                }
            }
        }
        let sort = field_scalar_sort(ty, aliases)?;
        let term = self.fresh_var(sort.to_smt());
        if let ScalarSort::Int(kind) = sort {
            self.extra_premises.push(int_domain(kind, &term));
        }
        Ok(SymVal::Scalar { sort, term })
    }

    fn fresh_sym_for_record(
        &mut self,
        rec: &RecordDecl,
        aliases: &BTreeMap<String, TypeAliasDecl>,
    ) -> Result<SymVal, String> {
        let mut fields = BTreeMap::new();
        for f in &rec.fields {
            let fv = self.fresh_sym_for_type(&f.ty, aliases)?;
            fields.insert(f.name.clone(), fv);
        }
        Ok(SymVal::Record {
            name: rec.name.clone(),
            fields,
        })
    }

    fn sym_eq(&mut self, a: &SymVal, b: &SymVal) -> Result<String, String> {
        match (a, b) {
            (SymVal::Scalar { sort: sa, term: ta }, SymVal::Scalar { sort: sb, term: tb }) => {
                if sa != sb && !matches!((sa, sb), (ScalarSort::Int(_), ScalarSort::Int(_))) {
                    return Err(format!(
                        "cannot compare incompatible scalar sorts {:?} and {:?}",
                        sa, sb
                    ));
                }
                if ta == tb {
                    Ok("true".into())
                } else {
                    Ok(format!("(= {} {})", ta, tb))
                }
            }
            (
                SymVal::Enum {
                    tag: ta,
                    possible_tags: pa,
                    payloads: pla,
                },
                SymVal::Enum {
                    tag: tb,
                    possible_tags: pb,
                    payloads: plb,
                },
            ) => {
                let mut clauses = Vec::new();
                if ta != tb {
                    clauses.push(format!("(= {} {})", ta, tb));
                }
                let shared_tags: BTreeSet<i64> = pa.intersection(pb).copied().collect();
                let mut all_vnames: BTreeSet<String> = pla.keys().cloned().collect();
                all_vnames.extend(plb.keys().cloned());
                for vname in all_vnames {
                    let vt = self.tag_of(&vname);
                    if !shared_tags.contains(&vt) {
                        continue;
                    }
                    if let (Some(va), Some(vb)) = (pla.get(&vname), plb.get(&vname)) {
                        if va.len() != vb.len() {
                            return Err(format!("enum variant `{}` payload arity mismatch", vname));
                        }
                        let mut peqs = Vec::new();
                        for (x, y) in va.iter().zip(vb.iter()) {
                            let eq = self.sym_eq(x, y)?;
                            if eq != "true" {
                                peqs.push(eq);
                            }
                        }
                        if !peqs.is_empty() {
                            clauses.push(format!("(=> (= {} {}) {})", ta, vt, conjoin(&peqs)));
                        }
                    }
                }
                Ok(conjoin(&clauses))
            }
            (SymVal::Record { fields: fa, .. }, SymVal::Record { fields: fb, .. }) => {
                if fa.len() != fb.len() {
                    return Err("record field count mismatch in equality".into());
                }
                let mut clauses = Vec::new();
                for (k, va) in fa {
                    let vb = fb
                        .get(k)
                        .ok_or_else(|| format!("missing field `{}` in record equality", k))?;
                    let eq = self.sym_eq(va, vb)?;
                    if eq != "true" {
                        clauses.push(eq);
                    }
                }
                Ok(conjoin(&clauses))
            }
            (SymVal::Tuple(ta), SymVal::Tuple(tb)) => {
                if ta.len() != tb.len() {
                    return Err("tuple arity mismatch in equality".into());
                }
                let mut clauses = Vec::new();
                for (x, y) in ta.iter().zip(tb.iter()) {
                    let eq = self.sym_eq(x, y)?;
                    if eq != "true" {
                        clauses.push(eq);
                    }
                }
                Ok(conjoin(&clauses))
            }
            _ => Err("cannot compare incompatible symbolic values".into()),
        }
    }

    fn merge_sym(&self, cond: &str, t: SymVal, e: SymVal) -> Result<SymVal, String> {
        if cond == "true" {
            return Ok(t);
        }
        if cond == "false" {
            return Ok(e);
        }
        match (t, e) {
            (
                SymVal::Scalar { sort: st, term: tt },
                SymVal::Scalar { sort: se, term: et },
            ) => {
                if st != se {
                    return Err("branch scalar sort mismatch".into());
                }
                let term = if tt == et {
                    tt
                } else {
                    format!("(ite {} {} {})", cond, tt, et)
                };
                Ok(SymVal::Scalar { sort: st, term })
            }
            (
                SymVal::Enum {
                    tag: tt,
                    possible_tags: pt,
                    payloads: mut plt,
                },
                SymVal::Enum {
                    tag: et,
                    possible_tags: pe,
                    payloads: mut ple,
                },
            ) => {
                let tag = if tt == et {
                    tt
                } else {
                    format!("(ite {} {} {})", cond, tt, et)
                };
                let mut possible_tags = pt;
                possible_tags.extend(pe);
                let mut merged_payloads = BTreeMap::new();
                let mut keys: BTreeSet<String> = plt.keys().cloned().collect();
                keys.extend(ple.keys().cloned());
                for k in keys {
                    match (plt.remove(&k), ple.remove(&k)) {
                        (Some(tv), Some(ev)) => {
                            if tv.len() != ev.len() {
                                return Err(format!("variant `{}` arity mismatch across branches", k));
                            }
                            let mut mv = Vec::with_capacity(tv.len());
                            for (a, b) in tv.into_iter().zip(ev.into_iter()) {
                                mv.push(self.merge_sym(cond, a, b)?);
                            }
                            merged_payloads.insert(k, mv);
                        }
                        (Some(tv), None) => {
                            merged_payloads.insert(k, tv);
                        }
                        (None, Some(ev)) => {
                            merged_payloads.insert(k, ev);
                        }
                        (None, None) => {}
                    }
                }
                Ok(SymVal::Enum {
                    tag,
                    possible_tags,
                    payloads: merged_payloads,
                })
            }
            (
                SymVal::Record {
                    name: tn,
                    fields: mut tf,
                },
                SymVal::Record {
                    fields: mut ef,
                    ..
                },
            ) => {
                if tf.len() != ef.len() {
                    return Err(format!("record `{}` field count mismatch across branches", tn));
                }
                let mut merged = BTreeMap::new();
                for (k, tv) in tf.drain_filter_compat() {
                    let ev = ef
                        .remove(&k)
                        .ok_or_else(|| format!("record `{}` missing field `{}` in else branch", tn, k))?;
                    merged.insert(k, self.merge_sym(cond, tv, ev)?);
                }
                Ok(SymVal::Record {
                    name: tn,
                    fields: merged,
                })
            }
            (SymVal::Tuple(tv), SymVal::Tuple(ev)) => {
                if tv.len() != ev.len() {
                    return Err("tuple arity mismatch across branches".into());
                }
                let mut out = Vec::with_capacity(tv.len());
                for (a, b) in tv.into_iter().zip(ev.into_iter()) {
                    out.push(self.merge_sym(cond, a, b)?);
                }
                Ok(SymVal::Tuple(out))
            }
            _ => Err("incompatible value shapes across branches".into()),
        }
    }

    fn eval_block(
        &mut self,
        blk: &Block,
        env: &BTreeMap<String, SymVal>,
    ) -> Result<SymVal, String> {
        let mut local_env = env.clone();
        for stmt in &blk.stmts {
            match stmt {
                Stmt::Let {
                    name,
                    value,
                    ty,
                    is_mut: false,
                    ..
                } => {
                    let mut v = self.eval_expr(value, &local_env)?;
                    if let Some(ty) = ty {
                        self.require_type(ty, &v, &local_env)?;
                        if let SymVal::Scalar { sort, .. } = &mut v {
                            *sort = field_scalar_sort(ty, self.aliases)?;
                        }
                    }
                    local_env.insert(name.clone(), v);
                }
                Stmt::LetTuple {
                    names,
                    value,
                    ty: None,
                    is_mut: false,
                    ..
                } => {
                    let v = self.eval_expr(value, &local_env)?;
                    let SymVal::Tuple(elems) = v else {
                        return Err("let-tuple destructuring requires tuple value".into());
                    };
                    if elems.len() != names.len() {
                        return Err("let-tuple arity mismatch".into());
                    }
                    for (n, e) in names.iter().zip(elems.into_iter()) {
                        local_env.insert(n.clone(), e);
                    }
                }
                _ => {
                    return Err(
                        "unsupported statement inside migration lens (only immutable `let` bindings and pure expressions are supported)"
                            .into(),
                    );
                }
            }
        }
        let tail = blk
            .tail
            .as_deref()
            .ok_or_else(|| "migration lens block must end with a value expression".to_string())?;
        self.eval_expr(tail, &local_env)
    }

    fn expect_bool(v: &SymVal) -> Result<String, String> {
        match v {
            SymVal::Scalar {
                sort: ScalarSort::Bool,
                term,
            } => Ok(term.clone()),
            _ => Err("expected Bool expression in migration lens".into()),
        }
    }

    fn expect_int(v: &SymVal) -> Result<String, String> {
        match v {
            SymVal::Scalar {
                sort: ScalarSort::Int(_),
                term,
            } => Ok(term.clone()),
            _ => Err("expected Int expression in migration lens".into()),
        }
    }

    fn checked_integer(&mut self, operand: &SymVal, term: String) -> Result<SymVal, String> {
        let SymVal::Scalar {
            sort: ScalarSort::Int(kind),
            ..
        } = operand
        else {
            return Err("expected integer operand".into());
        };
        self.require(int_domain(*kind, &term));
        Ok(SymVal::Scalar {
            sort: ScalarSort::Int(*kind),
            term,
        })
    }

    fn require(&mut self, condition: String) {
        self.safety_obligations
            .push(format!("(=> {} {condition})", self.path_cond));
    }

    fn require_type(
        &mut self,
        ty: &TypeExpr,
        value: &SymVal,
        env: &BTreeMap<String, SymVal>,
    ) -> Result<(), String> {
        let sort = field_scalar_sort(ty, self.aliases)?;
        match (sort, value) {
            (
                ScalarSort::Int(kind),
                SymVal::Scalar {
                    sort: ScalarSort::Int(_),
                    term,
                },
            ) => self.require(int_domain(kind, term)),
            (actual, SymVal::Scalar { sort: given, .. })
                if actual == *given && actual != ScalarSort::Opaque => {}
            _ => {
                return Err(format!(
                    "unsupported migration helper type `{}`",
                    ty.display_name()
                ));
            }
        }
        let mut inner = env.clone();
        inner.insert("self".into(), value.clone());
        let mut current = ty;
        let mut seen = BTreeSet::new();
        while let Some(alias) = self.aliases.get(&current.display_name()) {
            if !seen.insert(&alias.name) {
                return Err("recursive refinement alias".into());
            }
            if let Some(pred) = &alias.predicate {
                let test = Self::expect_bool(&self.eval_expr(pred, &inner)?)?;
                self.require(test);
            }
            current = &alias.base;
        }
        Ok(())
    }

    fn eval_entry(&mut self, f: &FnDecl, env: &BTreeMap<String, SymVal>) -> Result<SymVal, String> {
        if env.len() != f.params.len() {
            return Err(format!(
                "unexpected arity for migration function `{}`",
                f.name
            ));
        }
        for p in &f.params {
            if p.is_inout {
                return Err("inout migration parameters are unsupported".into());
            }
            if let Some(pred) = &p.predicate {
                let mut scope = env.clone();
                scope.insert("self".into(), env[&p.name].clone());
                let ok = Self::expect_bool(&self.eval_expr(pred, &scope)?)?;
                self.require(ok);
            }
        }
        for pred in &f.requires {
            let ok = Self::expect_bool(&self.eval_expr(pred, env)?)?;
            self.require(ok);
        }
        let value = self.eval_block(&f.body, env)?;
        if !f.ensures.is_empty() {
            let mut scope = env.clone();
            scope.insert("result".into(), value.clone());
            for post in &f.ensures {
                let ok = Self::expect_bool(&self.eval_expr(post, &scope)?)?;
                self.require(ok);
            }
        }
        Ok(value)
    }

    fn eval_helper(&mut self, f: &FnDecl, env: BTreeMap<String, SymVal>) -> Result<SymVal, String> {
        for p in &f.params {
            let value = env.get(&p.name).ok_or("missing helper argument")?;
            self.require_type(&p.ty, value, &env)?;
        }
        let value = self.eval_entry(f, &env)?;
        self.require_type(
            f.ret_ty.as_ref().ok_or("expected helper return type")?,
            &value,
            &env,
        )?;
        Ok(value)
    }

    fn eval_expr(&mut self, expr: &Expr, env: &BTreeMap<String, SymVal>) -> Result<SymVal, String> {
        match &expr.kind {
            ExprKind::Int(n) => {
                let term = if *n < 0 {
                    format!("(- {})", -(*n as i128))
                } else {
                    n.to_string()
                };
                Ok(SymVal::Scalar {
                    sort: ScalarSort::Int(ScalarKind::I64),
                    term,
                })
            }
            ExprKind::Bool(b) => Ok(SymVal::Scalar {
                sort: ScalarSort::Bool,
                term: if *b { "true".into() } else { "false".into() },
            }),
            ExprKind::Str(s) => Ok(SymVal::Scalar {
                sort: ScalarSort::Text,
                term: text_term(s),
            }),
            ExprKind::Ident(s) => {
                if let Some(v) = env.get(s) {
                    return Ok(v.clone());
                }
                if s == "None" || self.variant_tags.contains_key(s) {
                    let t = self.tag_of(s);
                    let mut possible_tags = BTreeSet::new();
                    possible_tags.insert(t);
                    return Ok(SymVal::Enum {
                        tag: t.to_string(),
                        possible_tags,
                        payloads: BTreeMap::new(),
                    });
                }
                Err(format!("unresolved identifier `{}` in migration lens", s))
            }
            ExprKind::Field { target, field } => {
                // Qualified zero-arg enum constructor like `Archive.WasZero`
                if let ExprKind::Ident(ename) = &target.kind {
                    if !env.contains_key(ename) && self.enums.contains_key(ename) {
                        let t = self.tag_of(field);
                        let mut possible_tags = BTreeSet::new();
                        possible_tags.insert(t);
                        return Ok(SymVal::Enum {
                            tag: t.to_string(),
                            possible_tags,
                            payloads: BTreeMap::new(),
                        });
                    }
                }
                let tv = self.eval_expr(target, env)?;
                match tv {
                    SymVal::Record { name, fields } => fields
                        .get(field)
                        .cloned()
                        .ok_or_else(|| format!("record `{}` has no field `{}`", name, field)),
                    _ => Err(format!("field access `.{}` on non-record value", field)),
                }
            }
            ExprKind::TupleIndex { target, index } => {
                let tv = self.eval_expr(target, env)?;
                match tv {
                    SymVal::Tuple(elems) => elems
                        .get(*index)
                        .cloned()
                        .ok_or_else(|| format!("tuple index `.{}` out of range", index)),
                    _ => Err(format!("tuple index `.{}` on non-tuple value", index)),
                }
            }
            ExprKind::Tuple(elems) => {
                let mut out = Vec::with_capacity(elems.len());
                for e in elems {
                    out.push(self.eval_expr(e, env)?);
                }
                Ok(SymVal::Tuple(out))
            }
            ExprKind::RecordLit { name, fields, .. } => {
                let mut fvals = BTreeMap::new();
                for (fname, fexpr) in fields {
                    fvals.insert(fname.clone(), self.eval_expr(fexpr, env)?);
                }
                Ok(SymVal::Record {
                    name: name.clone(),
                    fields: fvals,
                })
            }
            ExprKind::Call { callee, args } => {
                let cname = match &callee.kind {
                    ExprKind::Ident(s) => s.as_str(),
                    ExprKind::Field { target, field } => {
                        if let ExprKind::Ident(ename) = &target.kind {
                            if self.enums.contains_key(ename) {
                                field.as_str()
                            } else {
                                return Err("unsupported method call in migration lens".into());
                            }
                        } else {
                            return Err("unsupported callee in migration lens".into());
                        }
                    }
                    _ => return Err("unsupported indirect call in migration lens".into()),
                };

                // Builtin or user enum variant constructor (`Some(x)`, `Ok(x)`, `Err(x)`, `WasZero(...)`)
                if cname == "Some"
                    || cname == "Ok"
                    || cname == "Err"
                    || self.variant_tags.contains_key(cname)
                {
                    let t = self.tag_of(cname);
                    let mut pvals = Vec::with_capacity(args.len());
                    for a in args {
                        pvals.push(self.eval_expr(&a.value, env)?);
                    }
                    let mut possible_tags = BTreeSet::new();
                    possible_tags.insert(t);
                    let mut payloads = BTreeMap::new();
                    if !pvals.is_empty() {
                        payloads.insert(cname.to_string(), pvals);
                    }
                    return Ok(SymVal::Enum {
                        tag: t.to_string(),
                        possible_tags,
                        payloads,
                    });
                }

                if let Some(helper) = self.pure_scope.get(cname) {
                    if helper.params.len() != args.len()
                        || !helper.type_params.is_empty()
                        || helper.is_async
                    {
                        return Err(format!(
                            "unsupported signature or arity for migration helper `{cname}`"
                        ));
                    }
                    let mut bindings = BTreeMap::new();
                    for (index, arg) in args.iter().enumerate() {
                        let param = if let Some(name) = &arg.name {
                            helper
                                .params
                                .iter()
                                .find(|p| p.name == *name)
                                .ok_or_else(|| {
                                    format!("unknown parameter `{name}` for `{cname}`")
                                })?
                        } else {
                            &helper.params[index]
                        };
                        let value = self.eval_expr(&arg.value, env)?;
                        if param.is_inout || bindings.insert(param.name.clone(), value).is_some() {
                            return Err(format!("unsupported argument binding for `{cname}`"));
                        }
                    }
                    if !self.active_helpers.insert(cname.to_owned()) {
                        return Err(format!("recursive migration helper `{cname}`"));
                    }
                    let result = self.eval_helper(helper, bindings);
                    self.active_helpers.remove(cname);
                    return result;
                }

                Err(format!(
                    "unsupported or unanalyzed function call `{}` in migration lens",
                    cname
                ))
            }
            ExprKind::Unary { op, expr: inner } => {
                let iv = self.eval_expr(inner, env)?;
                match op {
                    UnOp::Neg => {
                        let t = Self::expect_int(&iv)?;
                        self.checked_integer(&iv, format!("(- {t})"))
                    }
                    UnOp::Not => {
                        let t = Self::expect_bool(&iv)?;
                        Ok(SymVal::Scalar {
                            sort: ScalarSort::Bool,
                            term: format!("(not {})", t),
                        })
                    }
                    _ => Err("unsupported unary operator in migration lens".into()),
                }
            }
            ExprKind::Binary { op, left, right } => {
                let lv = self.eval_expr(left, env)?;
                let saved = self.path_cond.clone();
                if matches!(op, BinOp::And | BinOp::Or) {
                    let left = Self::expect_bool(&lv)?;
                    let gate = if matches!(op, BinOp::And) {
                        left
                    } else {
                        format!("(not {left})")
                    };
                    self.path_cond = conjoin(&[saved.clone(), gate]);
                }
                let rv = self.eval_expr(right, env)?;
                self.path_cond = saved;
                match op {
                    BinOp::Eq => {
                        let eq = self.sym_eq(&lv, &rv)?;
                        Ok(SymVal::Scalar {
                            sort: ScalarSort::Bool,
                            term: eq,
                        })
                    }
                    BinOp::Ne => {
                        let eq = self.sym_eq(&lv, &rv)?;
                        Ok(SymVal::Scalar {
                            sort: ScalarSort::Bool,
                            term: format!("(not {})", eq),
                        })
                    }
                    BinOp::And => {
                        let l = Self::expect_bool(&lv)?;
                        let r = Self::expect_bool(&rv)?;
                        Ok(SymVal::Scalar {
                            sort: ScalarSort::Bool,
                            term: format!("(and {} {})", l, r),
                        })
                    }
                    BinOp::Or => {
                        let l = Self::expect_bool(&lv)?;
                        let r = Self::expect_bool(&rv)?;
                        Ok(SymVal::Scalar {
                            sort: ScalarSort::Bool,
                            term: format!("(or {} {})", l, r),
                        })
                    }
                    BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                        let l = Self::expect_int(&lv)?;
                        let r = Self::expect_int(&rv)?;
                        let sym = match op {
                            BinOp::Lt => "<",
                            BinOp::Le => "<=",
                            BinOp::Gt => ">",
                            BinOp::Ge => ">=",
                            _ => unreachable!(),
                        };
                        Ok(SymVal::Scalar {
                            sort: ScalarSort::Bool,
                            term: format!("({} {} {})", sym, l, r),
                        })
                    }
                    BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod => {
                        let l = Self::expect_int(&lv)?;
                        let r = Self::expect_int(&rv)?;
                        let term = match op {
                            BinOp::Add => format!("(+ {l} {r})"),
                            BinOp::Sub => format!("(- {l} {r})"),
                            BinOp::Mul => format!("(* {l} {r})"),
                            BinOp::Div | BinOp::Mod => {
                                self.require(format!("(distinct {r} 0)"));
                                let q = encode_smt_tdiv(&l, &r);
                                if *op == BinOp::Div {
                                    q
                                } else {
                                    self.checked_integer(&lv, q.clone())?;
                                    format!("(- {l} (* {r} {q}))")
                                }
                            }
                            _ => unreachable!(),
                        };
                        self.checked_integer(&rv, term.clone())?;
                        self.checked_integer(&lv, term)
                    }
                    _ => Err(format!(
                        "unsupported binary operator `{:?}` in migration lens",
                        op
                    )),
                }
            }
            ExprKind::Cast { expr: inner, ty } => {
                let iv = self.eval_expr(inner, env)?;
                let ScalarSort::Int(kind) = field_scalar_sort(ty, self.aliases)? else {
                    return Err(format!(
                        "unsupported migration cast to `{}`",
                        ty.display_name()
                    ));
                };
                let input = Self::expect_int(&iv)?;
                let modulus = 1u128 << kind.bit_width();
                let bits = format!("(mod {input} {modulus})");
                let term = if kind.is_signed() {
                    let sign = modulus / 2;
                    format!("(let ((bits {bits})) (ite (< bits {sign}) bits (- bits {modulus})))")
                } else {
                    bits
                };
                let value = SymVal::Scalar {
                    sort: ScalarSort::Int(kind),
                    term,
                };
                self.require_type(ty, &value, env)?;
                Ok(value)
            }
            ExprKind::Block(b) => self.eval_block(b, env),
            ExprKind::If {
                cond,
                then_block,
                else_branch,
            } => {
                let cv = self.eval_expr(cond, env)?;
                let c_smt = Self::expect_bool(&cv)?;
                let Some(else_expr) = else_branch.as_deref() else {
                    return Err(
                        "`if` expression in migration lens must have an `else` branch".into(),
                    );
                };
                let saved_pc = self.path_cond.clone();
                self.path_cond = conjoin(&[saved_pc.clone(), c_smt.clone()]);
                let tv = self.eval_block(then_block, env)?;
                self.path_cond = conjoin(&[saved_pc.clone(), format!("(not {})", c_smt)]);
                let ev = self.eval_expr(else_expr, env)?;
                self.path_cond = saved_pc;
                self.merge_sym(&c_smt, tv, ev)
            }
            ExprKind::Match { scrutinee, arms } => {
                let sv = self.eval_expr(scrutinee, env)?;
                self.eval_match(&sv, arms, env)
            }
            _ => Err(format!(
                "unsupported expression in migration lens at line {}",
                expr.span.line
            )),
        }
    }

    /// Matches `pat` against symbolic value `sv`, returning `(cond_smt, bindings)`.
    /// Returns `Ok(None)` when the pattern is statically impossible for `sv` (e.g. `Some(a)` when
    /// `sv` is statically guaranteed to be `None` across all paths).
    fn match_pattern(
        &mut self,
        pat: &Pattern,
        sv: &SymVal,
    ) -> Result<Option<(String, BTreeMap<String, SymVal>)>, String> {
        match pat {
            Pattern::Wildcard(_) => Ok(Some(("true".into(), BTreeMap::new()))),
            Pattern::Ident(name, _) => {
                let mut binds = BTreeMap::new();
                if name != "_" {
                    binds.insert(name.clone(), sv.clone());
                }
                Ok(Some(("true".into(), binds)))
            }
            Pattern::Int(n, _) => {
                let t = Self::expect_int(sv)?;
                let lit = if *n < 0 {
                    format!("(- {})", -(*n as i128))
                } else {
                    n.to_string()
                };
                Ok(Some((format!("(= {} {})", t, lit), BTreeMap::new())))
            }
            Pattern::Bool(b, _) => {
                let t = Self::expect_bool(sv)?;
                let lit = if *b { "true" } else { "false" };
                Ok(Some((format!("(= {} {})", t, lit), BTreeMap::new())))
            }
            Pattern::Str(s, _) => {
                let SymVal::Scalar {
                    sort: ScalarSort::Text,
                    term: t,
                } = sv
                else {
                    return Err("text pattern on non-text scrutinee".into());
                };
                let id = text_term(s);
                Ok(Some((format!("(= {} {})", t, id), BTreeMap::new())))
            }
            Pattern::Variant { name, binding, .. } => {
                let short = name.rsplit('.').next().unwrap_or(name);
                let expected_tag = self.tag_of(short);
                let SymVal::Enum {
                    tag,
                    possible_tags,
                    payloads,
                } = sv
                else {
                    return Err(format!(
                        "variant pattern `{}` matched against non-enum value",
                        name
                    ));
                };
                if !possible_tags.contains(&expected_tag) {
                    // Statically dead arm (e.g. `Some(a)` when `up()` never constructs `Some`).
                    return Ok(None);
                }
                let cond = if possible_tags.len() == 1 {
                    "true".into()
                } else {
                    format!("(= {} {})", tag, expected_tag)
                };
                let mut binds = BTreeMap::new();
                if let Some(bname) = binding {
                    let Some(pvals) = payloads.get(short) else {
                        return Err(format!(
                            "variant `{}` has no payload to bind to `{}`",
                            short, bname
                        ));
                    };
                    if pvals.len() != 1 {
                        return Err(format!(
                            "variant `{}` payload arity mismatch for binding `{}`",
                            short, bname
                        ));
                    }
                    if bname != "_" {
                        binds.insert(bname.clone(), pvals[0].clone());
                    }
                }
                Ok(Some((cond, binds)))
            }
            Pattern::VariantMulti { name, patterns, .. } => {
                let short = name.rsplit('.').next().unwrap_or(name);
                let expected_tag = self.tag_of(short);
                let SymVal::Enum {
                    tag,
                    possible_tags,
                    payloads,
                } = sv
                else {
                    return Err(format!(
                        "variant pattern `{}` matched against non-enum value",
                        name
                    ));
                };
                if !possible_tags.contains(&expected_tag) {
                    return Ok(None);
                }
                let Some(pvals) = payloads.get(short) else {
                    if patterns.is_empty() {
                        let cond = if possible_tags.len() == 1 {
                            "true".into()
                        } else {
                            format!("(= {} {})", tag, expected_tag)
                        };
                        return Ok(Some((cond, BTreeMap::new())));
                    }
                    return Err(format!("variant `{}` has no payload values", short));
                };
                if pvals.len() != patterns.len() {
                    return Err(format!("variant `{}` pattern arity mismatch", short));
                }
                let mut conds = Vec::new();
                if possible_tags.len() > 1 {
                    conds.push(format!("(= {} {})", tag, expected_tag));
                }
                let mut binds = BTreeMap::new();
                for (subp, subv) in patterns.iter().zip(pvals.iter()) {
                    let Some((sc, sb)) = self.match_pattern(subp, subv)? else {
                        return Ok(None);
                    };
                    if sc != "true" {
                        conds.push(sc);
                    }
                    binds.extend(sb);
                }
                Ok(Some((conjoin(&conds), binds)))
            }
            Pattern::Tuple(subpats, _) => {
                let SymVal::Tuple(elems) = sv else {
                    return Err("tuple pattern matched against non-tuple value".into());
                };
                if subpats.len() != elems.len() {
                    return Err("tuple pattern arity mismatch".into());
                }
                let mut conds = Vec::new();
                let mut binds = BTreeMap::new();
                for (subp, subv) in subpats.iter().zip(elems.iter()) {
                    let Some((sc, sb)) = self.match_pattern(subp, subv)? else {
                        return Ok(None);
                    };
                    if sc != "true" {
                        conds.push(sc);
                    }
                    binds.extend(sb);
                }
                Ok(Some((conjoin(&conds), binds)))
            }
        }
    }

    fn eval_match(
        &mut self,
        sv: &SymVal,
        arms: &[MatchArm],
        env: &BTreeMap<String, SymVal>,
    ) -> Result<SymVal, String> {
        let mut reachable_arms: Vec<(String, SymVal)> = Vec::new();
        let mut covered_unconditionally = false;
        let entry_path = self.path_cond.clone();
        let mut remaining = entry_path.clone();

        for arm in arms {
            if covered_unconditionally {
                break;
            }
            self.path_cond = remaining.clone();
            if arm.patterns.len() != 1 {
                // Handle multi-pattern OR arms (no bindings allowed across differing patterns)
                let mut or_conds = Vec::new();
                let mut any_reachable = false;
                for pat in &arm.patterns {
                    if let Some((pc, pb)) = self.match_pattern(pat, sv)? {
                        if !pb.is_empty() {
                            return Err(
                                "bindings in OR-patterns are not supported in migration lens"
                                    .into(),
                            );
                        }
                        any_reachable = true;
                        or_conds.push(pc);
                    }
                }
                if !any_reachable {
                    continue;
                }
                let pat_cond = if or_conds.iter().any(|c| c == "true") {
                    "true".into()
                } else if or_conds.len() == 1 {
                    or_conds.remove(0)
                } else {
                    format!("(or {})", or_conds.join(" "))
                };
                self.path_cond = conjoin(&[remaining.clone(), pat_cond.clone()]);
                let full_cond = if let Some(g) = &arm.guard {
                    let gv = self.eval_expr(g, env)?;
                    let g_smt = Self::expect_bool(&gv)?;
                    if pat_cond == "true" {
                        g_smt
                    } else {
                        format!("(and {} {})", pat_cond, g_smt)
                    }
                } else {
                    pat_cond
                };
                self.path_cond = conjoin(&[remaining.clone(), full_cond.clone()]);
                remaining = conjoin(&[remaining, format!("(not {full_cond})")]);
                let val = self.eval_expr(&arm.body, env)?;
                if full_cond == "true" {
                    covered_unconditionally = true;
                }
                reachable_arms.push((full_cond, val));
                continue;
            }

            let pat = &arm.patterns[0];
            let Some((pat_cond, binds)) = self.match_pattern(pat, sv)? else {
                // Statically unreachable arm — skip safely!
                continue;
            };
            let mut arm_env = env.clone();
            arm_env.extend(binds);
            self.path_cond = conjoin(&[remaining.clone(), pat_cond.clone()]);
            let full_cond = if let Some(g) = &arm.guard {
                let gv = self.eval_expr(g, &arm_env)?;
                let g_smt = Self::expect_bool(&gv)?;
                if pat_cond == "true" {
                    g_smt
                } else {
                    format!("(and {} {})", pat_cond, g_smt)
                }
            } else {
                pat_cond
            };
            if full_cond == "false" {
                continue;
            }
            self.path_cond = conjoin(&[remaining.clone(), full_cond.clone()]);
            remaining = conjoin(&[remaining, format!("(not {full_cond})")]);
            let val = self.eval_expr(&arm.body, &arm_env)?;
            if full_cond == "true" {
                covered_unconditionally = true;
            }
            reachable_arms.push((full_cond, val));
        }

        self.path_cond = entry_path;
        if reachable_arms.is_empty() {
            return Err("match expression in migration lens has no reachable arms".into());
        }
        if !covered_unconditionally {
            let cases: Vec<_> = reachable_arms
                .iter()
                .map(|(cond, _)| cond.as_str())
                .collect();
            self.require(format!("(or {})", cases.join(" ")));
        }

        // Fold reachable arms from back to front: (ite cond_0 val_0 (ite cond_1 val_1 ... last_val))
        let mut iter = reachable_arms.into_iter().rev();
        let (_, mut acc) = iter.next().unwrap();
        for (cond, val) in iter {
            acc = self.merge_sym(&cond, val, acc)?;
        }
        Ok(acc)
    }

    fn extract_scalar_field_terms(rec_val: &SymVal, rec_decl: &RecordDecl) -> Result<BTreeMap<String, String>, String> {
        let SymVal::Record { name, fields } = rec_val else {
            return Err(format!("expected record value for `{}`", rec_decl.name));
        };
        let mut out = BTreeMap::new();
        for f in &rec_decl.fields {
            let fv = fields.get(&f.name).ok_or_else(|| {
                format!(
                    "constructed record `{}` is missing required field `{}`",
                    name, f.name
                )
            })?;
            match fv {
                SymVal::Scalar { term, .. } => {
                    out.insert(f.name.clone(), term.clone());
                }
                SymVal::Enum { tag, .. } => {
                    out.insert(f.name.clone(), tag.clone());
                }
                _ => {
                    return Err(format!(
                        "unsupported nested field value for `{}.{}`",
                        rec_decl.name, f.name
                    ));
                }
            }
        }
        Ok(out)
    }

    /// Encodes archive invariants (e.g. `archive LegacyZero { original_amount Int64 where self == 0 }`)
    /// whenever an archive record variant is active on `arch_val`.
    fn encode_archive_invariants(
        &mut self,
        arch_val: &SymVal,
        pure_scope: &BTreeMap<String, FnDecl>,

        aliases: &BTreeMap<String, TypeAliasDecl>,
    ) -> Result<String, String> {
        match arch_val {
            SymVal::Record { name, .. } => {
                if let Some(adecl) = self
                    .archives
                    .get(name)
                    .or_else(|| self.records.get(name))
                    .cloned()
                {
                    let fterms = Self::extract_scalar_field_terms(arch_val, &adecl)?;
                    encode_record_predicates(&adecl, &fterms, pure_scope, aliases)
                } else {
                    Ok("true".into())
                }
            }
            SymVal::Enum {
                tag,
                possible_tags,
                payloads,
            } => {
                let mut clauses = Vec::new();
                for (vname, pvals) in payloads {
                    let vt = self.tag_of(vname);
                    if !possible_tags.contains(&vt) {
                        continue;
                    }
                    for pv in pvals {
                        let sub = self.encode_archive_invariants(pv, pure_scope, aliases)?;
                        if sub != "true" {
                            clauses.push(format!("(=> (= {} {}) {})", tag, vt, sub));
                        }
                    }
                }
                Ok(conjoin(&clauses))
            }
            _ => Ok("true".into()),
        }
    }
}

trait DrainCompat<K, V> {
    fn drain_filter_compat(&mut self) -> Vec<(K, V)>;
}

impl<K: Ord, V> DrainCompat<K, V> for BTreeMap<K, V> {
    fn drain_filter_compat(&mut self) -> Vec<(K, V)> {
        std::mem::take(self).into_iter().collect()
    }
}

fn split_up_result(val: SymVal) -> Result<(SymVal, Option<SymVal>), String> {
    match val {
        SymVal::Tuple(mut elems) if elems.len() == 2 => {
            let arch = elems.pop().unwrap();
            let rec = elems.pop().unwrap();
            Ok((rec, Some(arch)))
        }
        rec @ SymVal::Record { .. } => Ok((rec, None)),
        _ => Err("migration `up`/`reup` must return `V2Record` or `(V2Record, Archive)`".into()),
    }
}

fn filter_counterexample_to_fields(
    ce: &BTreeMap<String, String>,
    terms: &BTreeMap<String, String>,
) -> BTreeMap<String, String> {
    terms
        .iter()
        .filter_map(|(field, symbol)| ce.get(symbol).map(|value| (field.clone(), value.clone())))
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn verify_lens_core(
    entity: &str,
    from_ver: &str,
    to_ver: &str,
    rec1: &RecordDecl,
    rec2: &RecordDecl,
    v1_pure: &BTreeMap<String, FnDecl>,
    v2_pure: &BTreeMap<String, FnDecl>,

    v1_aliases: &BTreeMap<String, TypeAliasDecl>,
    v2_aliases: &BTreeMap<String, TypeAliasDecl>,
    v2_enums: &BTreeMap<String, EnumDecl>,
    v2_records: &BTreeMap<String, RecordDecl>,
    archive_decls: &[RecordDecl],
    up_fn: Option<&FnDecl>,
    down_fn: Option<&FnDecl>,
    reup_fn: Option<&FnDecl>,
    retain_fields: &[String],
    allow_loss_fields: &[String],
    added_fields: &[String],
) -> LensVerification {
    let mut details = Vec::new();
    let mut totality_proved = false;
    let mut roundtrip_proved = false;
    let mut reup_proved: Option<bool> = None;
    let mut counterexample = BTreeMap::new();

    let Some(up_decl) = up_fn else {
        details.push("Law 1 FAILED: evolution lens is missing `up` function".into());
        return LensVerification {
            entity: entity.to_string(),
            from_ver: from_ver.to_string(),
            to_ver: to_ver.to_string(),
            totality_proved: false,
            roundtrip_proved: false,
            reup_proved: None,
            counterexample,
            retained_fields: retain_fields.to_vec(),
            allow_loss_fields: allow_loss_fields.to_vec(),
            details,
        };
    };

    if up_decl.params.is_empty() {
        details.push("Law 1 FAILED: `up` must take at least one parameter (old record)".into());
        return LensVerification {
            entity: entity.to_string(),
            from_ver: from_ver.to_string(),
            to_ver: to_ver.to_string(),
            totality_proved: false,
            roundtrip_proved: false,
            reup_proved: None,
            counterexample,
            retained_fields: retain_fields.to_vec(),
            allow_loss_fields: allow_loss_fields.to_vec(),
            details,
        };
    }

    let mut eval = LensEval::new(v2_pure, v2_enums, v2_records, archive_decls, v2_aliases);

    // 1. Construct symbolic input `old ∈ V1` and encode `P_v1(old)`
    let old_sym = match eval.fresh_sym_for_record(rec1, v1_aliases) {
        Ok(v) => v,
        Err(e) => {
            details.push(format!("Law 1 UNKNOWN (Fail-Closed): {}", e));
            return LensVerification {
                entity: entity.to_string(),
                from_ver: from_ver.to_string(),
                to_ver: to_ver.to_string(),
                totality_proved: false,
                roundtrip_proved: false,
                reup_proved: None,
                counterexample,
                retained_fields: retain_fields.to_vec(),
                allow_loss_fields: allow_loss_fields.to_vec(),
                details,
            };
        }
    };
    let old_terms = match LensEval::extract_scalar_field_terms(&old_sym, rec1) {
        Ok(t) => t,
        Err(e) => {
            details.push(format!("Law 1 UNKNOWN (Fail-Closed): {}", e));
            return LensVerification {
                entity: entity.to_string(),
                from_ver: from_ver.to_string(),
                to_ver: to_ver.to_string(),
                totality_proved: false,
                roundtrip_proved: false,
                reup_proved: None,
                counterexample,
                retained_fields: retain_fields.to_vec(),
                allow_loss_fields: allow_loss_fields.to_vec(),
                details,
            };
        }
    };
    let p1_old = match encode_record_predicates(rec1, &old_terms, v1_pure, v1_aliases) {
        Ok(p) => p,
        Err(e) => {
            details.push(format!("Law 1 UNKNOWN (Fail-Closed): {}", e));
            return LensVerification {
                entity: entity.to_string(),
                from_ver: from_ver.to_string(),
                to_ver: to_ver.to_string(),
                totality_proved: false,
                roundtrip_proved: false,
                reup_proved: None,
                counterexample,
                retained_fields: retain_fields.to_vec(),
                allow_loss_fields: allow_loss_fields.to_vec(),
                details,
            };
        }
    };

    // 2. Symbolically execute `up(old)` reading actual returned `(v2_rec, archive)`
    let mut up_env = BTreeMap::new();
    up_env.insert(up_decl.params[0].name.clone(), old_sym.clone());
    let up_raw = match eval.eval_entry(up_decl, &up_env) {
        Ok(v) => v,
        Err(e) => {
            details.push(format!(
                "Law 1 UNKNOWN (Fail-Closed) evaluating `up`: {}",
                e
            ));
            return LensVerification {
                entity: entity.to_string(),
                from_ver: from_ver.to_string(),
                to_ver: to_ver.to_string(),
                totality_proved: false,
                roundtrip_proved: false,
                reup_proved: None,
                counterexample,
                retained_fields: retain_fields.to_vec(),
                allow_loss_fields: allow_loss_fields.to_vec(),
                details,
            };
        }
    };
    let (up_v2_rec, up_arch_opt) = match split_up_result(up_raw) {
        Ok(pair) => pair,
        Err(e) => {
            details.push(format!("Law 1 FAILED: {}", e));
            return LensVerification {
                entity: entity.to_string(),
                from_ver: from_ver.to_string(),
                to_ver: to_ver.to_string(),
                totality_proved: false,
                roundtrip_proved: false,
                reup_proved: None,
                counterexample,
                retained_fields: retain_fields.to_vec(),
                allow_loss_fields: allow_loss_fields.to_vec(),
                details,
            };
        }
    };

    // 3. Law 1 (Totality & Target Validity): ∀x ∈ V1. P_v2(up(x).0) ∧ ArchiveValid(up(x).1)
    let up_v2_terms = match LensEval::extract_scalar_field_terms(&up_v2_rec, rec2) {
        Ok(t) => t,
        Err(e) => {
            details.push(format!("Law 1 FAILED: {}", e));
            return LensVerification {
                entity: entity.to_string(),
                from_ver: from_ver.to_string(),
                to_ver: to_ver.to_string(),
                totality_proved: false,
                roundtrip_proved: false,
                reup_proved: None,
                counterexample,
                retained_fields: retain_fields.to_vec(),
                allow_loss_fields: allow_loss_fields.to_vec(),
                details,
            };
        }
    };
    let p2_up = match encode_record_predicates(rec2, &up_v2_terms, v2_pure, v2_aliases) {
        Ok(p) => p,
        Err(e) => {
            details.push(format!("Law 1 UNKNOWN (Fail-Closed): {}", e));
            return LensVerification {
                entity: entity.to_string(),
                from_ver: from_ver.to_string(),
                to_ver: to_ver.to_string(),
                totality_proved: false,
                roundtrip_proved: false,
                reup_proved: None,
                counterexample,
                retained_fields: retain_fields.to_vec(),
                allow_loss_fields: allow_loss_fields.to_vec(),
                details,
            };
        }
    };
    let arch_inv = match &up_arch_opt {
        Some(av) => match eval.encode_archive_invariants(av, v2_pure, v2_aliases) {
            Ok(p) => p,
            Err(e) => {
                details.push(format!(
                    "Law 1 UNKNOWN (Fail-Closed) archive invariant: {}",
                    e
                ));
                return LensVerification {
                    entity: entity.to_string(),
                    from_ver: from_ver.to_string(),
                    to_ver: to_ver.to_string(),
                    totality_proved: false,
                    roundtrip_proved: false,
                    reup_proved: None,
                    counterexample,
                    retained_fields: retain_fields.to_vec(),
                    allow_loss_fields: allow_loss_fields.to_vec(),
                    details,
                };
            }
        },
        None => "true".into(),
    };

    let mut q1_clauses = vec![p2_up, arch_inv];
    q1_clauses.extend(eval.safety_obligations.clone());
    let mut q1 = SmtQuery::new(BTreeMap::new());
    q1.vars = eval.vars.clone();
    q1.premises.push(p1_old.clone());
    q1.premises.extend(eval.extra_premises.clone());
    q1.goal = conjoin(&q1_clauses);
    match q1.solve() {
        SmtOutcome::Proved => {
            totality_proved = true;
            details
                .push("Law 1 (Totality & Target Validity) PROVED by Z3: ∀x∈V1. up(x) ∈ V2".into());
        }
        SmtOutcome::Counterexample(ce) => {
            let clean = filter_counterexample_to_fields(&ce, &old_terms);
            details.push(format!("Law 1 FAILED: counterexample {:?}", clean));
            counterexample = clean;
        }
        SmtOutcome::Unknown(u) => details.push(format!("Law 1 UNKNOWN (Fail-Closed): {}", u)),
    }

    // 4. Law 2 (Round-Trip / PutGet): ∀x ∈ V1. down(up(x).0, up(x).1) == x (all non-allow_loss V1 fields!)
    if let Some(down_decl) = down_fn {
        if down_decl.params.is_empty() {
            details.push("Law 2 FAILED: `down` must take at least one parameter".into());
        } else {
            let mut down_env = BTreeMap::new();
            down_env.insert(down_decl.params[0].name.clone(), up_v2_rec.clone());
            if down_decl.params.len() >= 2 {
                let arch_arg = match &up_arch_opt {
                    Some(av) => av.clone(),
                    None => {
                        let none_tag = eval.tag_of("None");
                        let mut possible_tags = BTreeSet::new();
                        possible_tags.insert(none_tag);
                        SymVal::Enum {
                            tag: none_tag.to_string(),
                            possible_tags,
                            payloads: BTreeMap::new(),
                        }
                    }
                };
                down_env.insert(down_decl.params[1].name.clone(), arch_arg);
            }
            match eval.eval_entry(down_decl, &down_env) {
                Ok(down_v1_rec) => {
                    // Verify ALL fields of V1 (except those explicitly in `allow_loss_fields`) round-trip identically!
                    let eq_res = (|| -> Result<String, String> {
                        let SymVal::Record {
                            fields: down_fields,
                            ..
                        } = &down_v1_rec
                        else {
                            return Err("`down` must return a V1 record value".into());
                        };
                        let SymVal::Record {
                            fields: old_fields, ..
                        } = &old_sym
                        else {
                            unreachable!();
                        };
                        let terms = LensEval::extract_scalar_field_terms(&down_v1_rec, rec1)?;
                        let mut field_eqs =
                            vec![encode_record_predicates(rec1, &terms, v1_pure, v1_aliases)?];
                        for f in &rec1.fields {
                            let Some(df) = down_fields.get(&f.name) else {
                                return Err(format!(
                                    "`down` result is missing V1 field `{}`",
                                    f.name
                                ));
                            };
                            if allow_loss_fields.contains(&f.name) {
                                continue;
                            }
                            let of = old_fields.get(&f.name).unwrap();
                            let eq = eval.sym_eq(df, of)?;
                            field_eqs.push(eq);
                        }
                        Ok(conjoin(&field_eqs))
                    })();

                    match eq_res {
                        Ok(goal_smt) => {
                            let mut q2_clauses = vec![goal_smt];
                            q2_clauses.extend(eval.safety_obligations.clone());
                            let mut q2 = SmtQuery::new(BTreeMap::new());
                            q2.vars = eval.vars.clone();
                            q2.premises.push(p1_old.clone());
                            q2.premises.extend(eval.extra_premises.clone());
                            q2.goal = conjoin(&q2_clauses);
                            match q2.solve() {
                                SmtOutcome::Proved => {
                                    roundtrip_proved = true;
                                    details.push(
                                        "Law 2 (Round-Trip / PutGet) PROVED by Z3: ∀x∈V1. down(up(x)) == x"
                                            .into(),
                                    );
                                }
                                SmtOutcome::Counterexample(ce) => {
                                    let clean = filter_counterexample_to_fields(&ce, &old_terms);
                                    details.push(format!(
                                        "Law 2 FAILED (lossy rollback): counterexample {:?}",
                                        clean
                                    ));
                                    if counterexample.is_empty() {
                                        counterexample = clean;
                                    }
                                }
                                SmtOutcome::Unknown(u) => {
                                    details.push(format!("Law 2 UNKNOWN (Fail-Closed): {}", u));
                                }
                            }
                        }
                        Err(e) => {
                            details.push(format!("Law 2 FAILED: {}", e));
                        }
                    }
                }
                Err(e) => {
                    details.push(format!(
                        "Law 2 UNKNOWN (Fail-Closed) evaluating `down`: {}",
                        e
                    ));
                }
            }
        }
    } else {
        details.push("Law 2 FAILED: evolution lens is missing `down` function".into());
    }

    // A real V2 writer can produce values outside up(V1). Check the V1
    // domain independently on every valid V2 row and well-formed archive.
    if roundtrip_proved && let Some(down) = down_fn {
        let mut arbitrary = LensEval::new(v2_pure, v2_enums, v2_records, archive_decls, v2_aliases);
        let result = (|| -> Result<_, String> {
            let row = arbitrary.fresh_sym_for_record(rec2, v2_aliases)?;
            let terms = LensEval::extract_scalar_field_terms(&row, rec2)?;
            let mut args = BTreeMap::from([(down.params[0].name.clone(), row)]);
            let mut q = SmtQuery::new(BTreeMap::new());
            q.premises
                .push(encode_record_predicates(rec2, &terms, v2_pure, v2_aliases)?);
            if let Some(p) = down.params.get(1) {
                let archive = arbitrary.fresh_sym_for_type(&p.ty, v2_aliases)?;
                q.premises
                    .push(arbitrary.encode_archive_invariants(&archive, v2_pure, v2_aliases)?);
                args.insert(p.name.clone(), archive);
            }
            let output = arbitrary.eval_entry(down, &args)?;
            let output_terms = LensEval::extract_scalar_field_terms(&output, rec1)?;
            let domain = encode_record_predicates(rec1, &output_terms, v1_pure, v1_aliases)?;
            arbitrary.safety_obligations.push(domain);
            q.goal = conjoin(&arbitrary.safety_obligations);
            q.vars = arbitrary.vars;
            q.premises.extend(arbitrary.extra_premises);
            Ok((q.solve(), terms))
        })();
        match result {
            Ok((SmtOutcome::Proved, _)) => {
                details.push("Downgrade target validity PROVED for V2 inputs".into())
            }
            Ok((SmtOutcome::Counterexample(ce), terms)) => {
                roundtrip_proved = false;
                let clean = filter_counterexample_to_fields(&ce, &terms);
                details.push(format!("Downgrade target validity FAILED: {clean:?}"));
                if counterexample.is_empty() {
                    counterexample = clean;
                }
            }
            Err(e) | Ok((SmtOutcome::Unknown(e), _)) => {
                roundtrip_proved = false;
                details.push(format!("Downgrade target validity UNKNOWN: {e}"));
            }
        }
    }

    // 5. Law 3a (Downgrade retention coverage for newly added V2 fields)
    for added in added_fields {
        let retained = retain_fields.contains(added) || allow_loss_fields.contains(added);
        if retained {
            details.push(format!(
                "Law 3a (Retained Downgrade): field `{}` explicitly accounted for on downgrade",
                added
            ));
        } else {
            roundtrip_proved = false;
            details.push(format!(
                "Law 3a FAILED: new field `{}` missing `retain({})` or `allow_loss({})` in down()",
                added, added, added
            ));
        }
    }

    // 6. Law 3b (Option A — Online Rollback Orthogonal Field Retention + v1 Write + `reup` Merge)
    if let Some(reup_decl) = reup_fn {
        let (ok, ce_opt, msg) = verify_reup_law(
            reup_decl,
            down_fn,
            rec1,
            rec2,
            v1_pure,
            v2_pure,
            v1_aliases,
            v2_aliases,
            v2_enums,
            v2_records,
            archive_decls,
            retain_fields,
            allow_loss_fields,
        );
        reup_proved = Some(ok);
        details.extend(msg);
        if !ok {
            if let Some(ce) = ce_opt {
                if counterexample.is_empty() {
                    counterexample = ce;
                }
            }
        }
    }

    LensVerification {
        entity: entity.to_string(),
        from_ver: from_ver.to_string(),
        to_ver: to_ver.to_string(),
        totality_proved,
        roundtrip_proved,
        reup_proved,
        counterexample,
        retained_fields: retain_fields.to_vec(),
        allow_loss_fields: allow_loss_fields.to_vec(),
        details,
    }
}

/// Verifies Option A online rollback + v1 write + re-upgrade (`reup`) contract:
///   1. `P_v1(current) => P_v2(reup(current, retained..., prev_arch).0)` (Target Validity)
///   2. Every `retain`ed v2-only field equals its retained input (`reup(...).0.f == retained_f`)
///   3. Every v1 write is preserved:
///      - If `current` already satisfies `P_v2(current)` (e.g. v1 changed `amount` to `5`),
///        shared fields satisfy `reup(...).0.g == current.g` (v2 sees both original `note` and new `amount`);
///      - And `down(reup(current, retained..., prev_arch)) == current` (a subsequent rollback still
///        recovers v1's mutated state without loss!).
#[allow(clippy::too_many_arguments)]
fn verify_reup_law(
    reup_decl: &FnDecl,
    down_fn: Option<&FnDecl>,
    rec1: &RecordDecl,
    rec2: &RecordDecl,
    v1_pure: &BTreeMap<String, FnDecl>,
    v2_pure: &BTreeMap<String, FnDecl>,

    v1_aliases: &BTreeMap<String, TypeAliasDecl>,
    v2_aliases: &BTreeMap<String, TypeAliasDecl>,
    v2_enums: &BTreeMap<String, EnumDecl>,
    v2_records: &BTreeMap<String, RecordDecl>,
    archive_decls: &[RecordDecl],
    retain_fields: &[String],
    allow_loss_fields: &[String],
) -> (bool, Option<BTreeMap<String, String>>, Vec<String>) {
    let mut details = Vec::new();
    if reup_decl.params.is_empty() {
        details.push("Law 3b FAILED: `reup` must take current V1 record parameter".into());
        return (false, None, details);
    }

    let mut eval = LensEval::new(v2_pure, v2_enums, v2_records, archive_decls, v2_aliases);
    let cur_sym = match eval.fresh_sym_for_record(rec1, v1_aliases) {
        Ok(v) => v,
        Err(e) => {
            details.push(format!("Law 3b UNKNOWN (Fail-Closed): {}", e));
            return (false, None, details);
        }
    };
    let cur_terms = match LensEval::extract_scalar_field_terms(&cur_sym, rec1) {
        Ok(t) => t,
        Err(e) => {
            details.push(format!("Law 3b UNKNOWN (Fail-Closed): {}", e));
            return (false, None, details);
        }
    };
    let p1_cur = match encode_record_predicates(rec1, &cur_terms, v1_pure, v1_aliases) {
        Ok(p) => p,
        Err(e) => {
            details.push(format!("Law 3b UNKNOWN (Fail-Closed): {}", e));
            return (false, None, details);
        }
    };

    let mut reup_env = BTreeMap::new();
    reup_env.insert(reup_decl.params[0].name.clone(), cur_sym.clone());

    // Bind retained field params & optional prev_arch param by matching names / types.
    let mut retained_bindings: BTreeMap<String, SymVal> = BTreeMap::new();
    let mut retained_unassigned: Vec<String> = retain_fields.to_vec();
    for p in reup_decl.params.iter().skip(1) {
        let pv = match eval.fresh_sym_for_type(&p.ty, v2_aliases) {
            Ok(v) => v,
            Err(e) => {
                details.push(format!("Law 3b UNKNOWN (Fail-Closed): {}", e));
                return (false, None, details);
            }
        };
        // Check if this param carries an archive invariant premise
        match eval.encode_archive_invariants(&pv, v2_pure, v2_aliases) {
            Ok(ainv) => eval.extra_premises.push(ainv),
            Err(e) => {
                return (
                    false,
                    None,
                    vec![format!("Law 3b UNKNOWN checking archive input: {e}")],
                );
            }
        }
        // Match param to a retained field name: exact `f`, `retained_<f>`, or first remaining retained field of matching type
        let named = retained_unassigned
            .iter()
            .position(|rf| p.name == *rf || p.name == format!("retained_{rf}"));
        let compatible = |rf: &String| {
            rec2.fields
                .iter()
                .any(|f| f.name == *rf && f.ty.display_name() == p.ty.display_name())
        };
        let matched = match named {
            Some(pos) if compatible(&retained_unassigned[pos]) => Some(pos),
            Some(_) => {
                return (
                    false,
                    None,
                    vec![format!("Law 3b: wrong type for retained input {}", p.name)],
                );
            }
            None => {
                let mut candidates = retained_unassigned
                    .iter()
                    .enumerate()
                    .filter(|(_, f)| compatible(f));
                let first = candidates.next().map(|(pos, _)| pos);
                if candidates.next().is_some() {
                    return (
                        false,
                        None,
                        vec![format!(
                            "Law 3b: ambiguous retained input {}; use retained_<field>",
                            p.name
                        )],
                    );
                }
                first
            }
        };
        if let Some(pos) = matched {
            retained_bindings.insert(retained_unassigned.remove(pos), pv.clone());
        }
        reup_env.insert(p.name.clone(), pv);
    }

    let reup_raw = match eval.eval_entry(reup_decl, &reup_env) {
        Ok(v) => v,
        Err(e) => {
            details.push(format!(
                "Law 3b UNKNOWN (Fail-Closed) evaluating `reup`: {}",
                e
            ));
            return (false, None, details);
        }
    };
    let (reup_v2_rec, reup_arch_opt) = match split_up_result(reup_raw) {
        Ok(pair) => pair,
        Err(e) => {
            details.push(format!("Law 3b FAILED: {}", e));
            return (false, None, details);
        }
    };

    // 1. Target validity of `reup` output + archive invariant
    let reup_v2_terms = match LensEval::extract_scalar_field_terms(&reup_v2_rec, rec2) {
        Ok(t) => t,
        Err(e) => {
            details.push(format!("Law 3b FAILED: {}", e));
            return (false, None, details);
        }
    };
    let p2_reup = match encode_record_predicates(rec2, &reup_v2_terms, v2_pure, v2_aliases) {
        Ok(p) => p,
        Err(e) => {
            details.push(format!("Law 3b UNKNOWN (Fail-Closed): {}", e));
            return (false, None, details);
        }
    };
    let arch_inv = match &reup_arch_opt {
        Some(av) => match eval.encode_archive_invariants(av, v2_pure, v2_aliases) {
            Ok(p) => p,
            Err(e) => {
                details.push(format!(
                    "Law 3b UNKNOWN (Fail-Closed) archive invariant: {}",
                    e
                ));
                return (false, None, details);
            }
        },
        None => "true".into(),
    };

    let mut goal_clauses = vec![p2_reup, arch_inv];

    // 2. Retained v2-only fields MUST be preserved across rollback + v1 write + re-upgrade!
    let SymVal::Record {
        fields: reup_fields,
        ..
    } = &reup_v2_rec
    else {
        details.push("Law 3b FAILED: `reup` must return a V2 record".into());
        return (false, None, details);
    };
    for rf in retain_fields {
        if allow_loss_fields.contains(rf) {
            continue;
        }
        let Some(expected_rv) = retained_bindings.get(rf) else {
            details.push(format!(
                "Law 3b FAILED: `reup` missing retained input parameter for field `{}`",
                rf
            ));
            return (false, None, details);
        };
        let Some(actual_rv) = reup_fields.get(rf) else {
            details.push(format!(
                "Law 3b FAILED: `reup` output missing retained field `{}`",
                rf
            ));
            return (false, None, details);
        };
        match eval.sym_eq(actual_rv, expected_rv) {
            Ok(eq) => goal_clauses.push(eq),
            Err(e) => {
                details.push(format!(
                    "Law 3b FAILED comparing retained field `{}`: {}",
                    rf, e
                ));
                return (false, None, details);
            }
        }
    }

    // 3. v1 write preservation: if `current` already satisfies V2 predicates on shared fields
    //    (e.g. v1 mutated `amount` to `5 > 0`), `reup` must preserve the v1 write in V2!
    let f1_map = index_fields_by_identity(rec1);
    let f2_map = index_fields_by_identity(rec2);
    let mut cur_as_v2_terms = reup_v2_terms.clone();
    let mut shared_eqs = Vec::new();
    let SymVal::Record {
        fields: cur_fields, ..
    } = &cur_sym
    else {
        unreachable!();
    };
    for (slot, f1) in &f1_map {
        if let Some(f2) = f2_map.get(slot) {
            if let Some(t) = cur_terms.get(&f1.name) {
                cur_as_v2_terms.insert(f2.name.clone(), t.clone());
            }
            if !allow_loss_fields.contains(&f1.name) {
                if let (Some(cf), Some(rf)) = (cur_fields.get(&f1.name), reup_fields.get(&f2.name))
                {
                    match eval.sym_eq(rf, cf) {
                        Ok(eq) => shared_eqs.push(eq),
                        Err(e) => {
                            return (
                                false,
                                None,
                                vec![format!("Law 3b UNKNOWN comparing shared field: {e}")],
                            );
                        }
                    }
                }
            }
        }
    }
    if !shared_eqs.is_empty() {
        match encode_record_predicates(rec2, &cur_as_v2_terms, v2_pure, v2_aliases) {
            Ok(p2) => goal_clauses.push(format!("(=> {} {})", p2, conjoin(&shared_eqs))),
            Err(e) => {
                return (
                    false,
                    None,
                    vec![format!("Law 3b UNKNOWN checking shared fields: {e}")],
                );
            }
        }
    }

    // 4. Re-upgrade round-trip: rolling back again after `reup` still recovers `current`!
    if let Some(down_decl) = down_fn {
        if !down_decl.params.is_empty() {
            let mut down_env = BTreeMap::new();
            down_env.insert(down_decl.params[0].name.clone(), reup_v2_rec.clone());
            if down_decl.params.len() >= 2 {
                let arch_arg = match &reup_arch_opt {
                    Some(av) => av.clone(),
                    None => {
                        let none_tag = eval.tag_of("None");
                        let mut possible_tags = BTreeSet::new();
                        possible_tags.insert(none_tag);
                        SymVal::Enum {
                            tag: none_tag.to_string(),
                            possible_tags,
                            payloads: BTreeMap::new(),
                        }
                    }
                };
                down_env.insert(down_decl.params[1].name.clone(), arch_arg);
            }
            match eval.eval_entry(down_decl, &down_env) {
                Ok(value @ SymVal::Record { .. }) => {
                    let domain =
                        LensEval::extract_scalar_field_terms(&value, rec1).and_then(|terms| {
                            encode_record_predicates(rec1, &terms, v1_pure, v1_aliases)
                        });
                    match domain {
                        Ok(p1) => goal_clauses.push(p1),
                        Err(e) => {
                            return (
                                false,
                                None,
                                vec![format!("Law 3b UNKNOWN checking V1 output: {e}")],
                            );
                        }
                    }
                    let SymVal::Record {
                        fields: down_fields,
                        ..
                    } = value
                    else {
                        unreachable!()
                    };
                    for f in &rec1.fields {
                        if allow_loss_fields.contains(&f.name) {
                            continue;
                        }
                        let Some(df) = down_fields.get(&f.name) else {
                            details.push(format!(
                                "Law 3b FAILED: `down(reup(current))` missing field `{}`",
                                f.name
                            ));
                            return (false, None, details);
                        };
                        let cf = cur_fields.get(&f.name).unwrap();
                        match eval.sym_eq(df, cf) {
                            Ok(eq) => goal_clauses.push(eq),
                            Err(e) => {
                                details.push(format!("Law 3b FAILED: {}", e));
                                return (false, None, details);
                            }
                        }
                    }
                }
                Ok(_) => {
                    details.push(
                        "Law 3b FAILED: `down(reup(current))` did not return a V1 record".into(),
                    );
                    return (false, None, details);
                }
                Err(e) => {
                    details.push(format!(
                        "Law 3b UNKNOWN (Fail-Closed) evaluating `down(reup(...))`: {}",
                        e
                    ));
                    return (false, None, details);
                }
            }
        }
    }

    goal_clauses.extend(eval.safety_obligations);
    let mut q3 = SmtQuery::new(BTreeMap::new());
    q3.vars = eval.vars.clone();
    q3.premises.push(p1_cur);
    q3.premises.extend(eval.extra_premises);
    q3.goal = conjoin(&goal_clauses);
    match q3.solve() {
        SmtOutcome::Proved => {
            details.push(
                "Law 3b (Retained Re-Upgrade Merge) PROVED by Z3: v2 invariants, retained new fields, and v1 writes all preserved"
                    .into(),
            );
            (true, None, details)
        }
        SmtOutcome::Counterexample(ce) => {
            let clean = filter_counterexample_to_fields(&ce, &cur_terms);
            details.push(format!(
                "Law 3b FAILED (reup violates v2 invariant, drops retained field, or clobbers v1 write): counterexample {:?}",
                clean
            ));
            (false, Some(clean), details)
        }
        SmtOutcome::Unknown(u) => {
            details.push(format!("Law 3b UNKNOWN (Fail-Closed): {}", u));
            (false, None, details)
        }
    }
}

fn check_capabilities(v1: &Program, v2: &Program) -> Vec<CapabilityCheckResult> {
    // Collect `@requires_cap("op", "cap")` and `@supports_cap("op", "cap")`
    let mut reqs: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut sups: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for prog in [v1, v2] {
        for item in &prog.items {
            let attrs = match item {
                Item::Record(r) => &r.attrs,
                Item::Fn(f) => &f.attrs,
                _ => continue,
            };
            for a in attrs {
                if a.name == "requires_cap" && a.args.len() >= 2 {
                    if let (ExprKind::Str(op), ExprKind::Str(cap)) =
                        (&a.args[0].value.kind, &a.args[1].value.kind)
                    {
                        reqs.entry(op.clone()).or_default().insert(cap.clone());
                    }
                } else if a.name == "supports_cap" && a.args.len() >= 2 {
                    if let (ExprKind::Str(op), ExprKind::Str(cap)) =
                        (&a.args[0].value.kind, &a.args[1].value.kind)
                    {
                        sups.entry(op.clone()).or_default().insert(cap.clone());
                    }
                }
            }
        }
    }
    let mut out = Vec::new();
    for (op, rset) in reqs {
        let sset = sups.get(&op).cloned().unwrap_or_default();
        let ok = rset.is_subset(&sset);
        out.push(CapabilityCheckResult {
            operation: op,
            required: rset.into_iter().collect(),
            supported: sset.into_iter().collect(),
            compatible: ok,
        });
    }
    out
}

fn normalize_base_type_name(ty: &TypeExpr, aliases: &BTreeMap<String, TypeAliasDecl>) -> String {
    let base = resolve_alias_base(ty, aliases);
    let name = base.display_name();
    if let Some(kind) = ScalarKind::from_name(&name) {
        return kind.canonical_name().into();
    }
    name
}

fn index_fields_by_identity(rec: &RecordDecl) -> BTreeMap<String, FieldDecl> {
    let mut map = BTreeMap::new();
    for f in &rec.fields {
        // Priority: explicit binary wire `@field(N)` -> explicit rename `@from("old")` / `@alias("old")` -> field name (default)
        let explicit_slot = f
            .attrs
            .iter()
            .find(|a| a.name == "field")
            .and_then(|a| a.args.first())
            .and_then(|arg| match &arg.value.kind {
                ExprKind::Int(n) => Some(format!("slot#{}", n)),
                _ => None,
            });
        let rename_from = f
            .attrs
            .iter()
            .find(|a| a.name == "from" || a.name == "alias")
            .and_then(|a| a.args.first())
            .and_then(|arg| match &arg.value.kind {
                ExprKind::Str(old) => Some(old.clone()),
                _ => None,
            });
        let key = explicit_slot
            .or(rename_from)
            .unwrap_or_else(|| f.name.clone());
        map.insert(key, f.clone());
    }
    map
}

fn collect_evolve_records(prog: &Program) -> BTreeMap<String, RecordDecl> {
    let mut map = BTreeMap::new();
    for item in &prog.items {
        if let Item::Record(r) = item {
            if let Some(attr) = r.attrs.iter().find(|a| a.name == "evolve") {
                let id = attr
                    .args
                    .first()
                    .and_then(|arg| match &arg.value.kind {
                        ExprKind::Str(s) => Some(s.clone()),
                        _ => None,
                    })
                    .unwrap_or_else(|| r.name.clone());
                map.insert(id, r.clone());
            }
        }
    }
    map
}

fn collect_all_records(prog: &Program) -> BTreeMap<String, RecordDecl> {
    let mut map = BTreeMap::new();
    for item in &prog.items {
        if let Item::Record(r) = item {
            map.insert(r.name.clone(), r.clone());
        }
    }
    map
}

fn collect_enums(prog: &Program) -> BTreeMap<String, EnumDecl> {
    let mut map = BTreeMap::new();
    for item in &prog.items {
        if let Item::Enum(e) = item {
            map.insert(e.name.clone(), e.clone());
        }
    }
    map
}

fn collect_evolutions(prog: &Program) -> BTreeMap<String, EvolutionDecl> {
    let mut map = BTreeMap::new();
    for item in &prog.items {
        if let Item::Evolution(e) = item {
            map.insert(e.entity.clone(), e.clone());
        }
    }
    map
}

fn collect_pure_fns(prog: &Program) -> BTreeMap<String, FnDecl> {
    let mut map = BTreeMap::new();
    for item in &prog.items {
        if let Item::Fn(f) = item {
            if f.is_pure {
                map.insert(f.name.clone(), f.clone());
            }
        }
    }
    map
}

fn collect_type_aliases(prog: &Program) -> BTreeMap<String, TypeAliasDecl> {
    let mut map = BTreeMap::new();
    for item in &prog.items {
        if let Item::TypeAlias(ta) = item {
            map.insert(ta.name.clone(), ta.clone());
        }
    }
    map
}

fn conjoin(clauses: &[String]) -> String {
    let filtered: Vec<&String> = clauses.iter().filter(|c| c.as_str() != "true").collect();
    match filtered.len() {
        0 => "true".into(),
        1 => filtered[0].clone(),
        _ => format!(
            "(and {})",
            filtered.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(" ")
        ),
    }
}

pub fn receipt_hash(prog: &Program) -> String {
    let json = serde_json::to_string(prog).unwrap_or_default();
    let mut h = Sha256::new();
    h.update(json.as_bytes());
    format!("{:x}", h.finalize())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvolutionLockEntry {
    pub seq: usize,
    pub v1_label: String,
    pub v2_label: String,
    pub v1_receipt_sha256: String,
    pub v2_receipt_sha256: String,
    pub safe_to_release: bool,
    pub prev_entry_sha256: String,
    pub entry_sha256: String,
}

/// Appends a hash-chained, tamper-evident deployment receipt into `evolution.lock`.
pub fn append_evolution_lock(
    lock_path: &std::path::Path,
    rep: &EvolutionReport,
    v1_label: &str,
    v2_label: &str,
) -> Result<EvolutionLockEntry, String> {
    let mut entries: Vec<EvolutionLockEntry> = if lock_path.is_file() {
        let raw = std::fs::read_to_string(lock_path)
            .map_err(|e| format!("failed to read `{}`: {}", lock_path.display(), e))?;
        serde_json::from_str(&raw).unwrap_or_default()
    } else {
        Vec::new()
    };
    let prev_hash = entries
        .last()
        .map(|e| e.entry_sha256.clone())
        .unwrap_or_else(|| "genesis".into());
    let seq = entries.len() + 1;
    let mut h = Sha256::new();
    h.update(format!(
        "{}|{}|{}|{}|{}|{}|{}",
        seq,
        v1_label,
        v2_label,
        rep.v1_receipt_sha256,
        rep.v2_receipt_sha256,
        rep.safe_to_release,
        prev_hash
    ));
    let entry = EvolutionLockEntry {
        seq,
        v1_label: v1_label.to_string(),
        v2_label: v2_label.to_string(),
        v1_receipt_sha256: rep.v1_receipt_sha256.clone(),
        v2_receipt_sha256: rep.v2_receipt_sha256.clone(),
        safe_to_release: rep.safe_to_release,
        prev_entry_sha256: prev_hash,
        entry_sha256: format!("{:x}", h.finalize()),
    };
    entries.push(entry.clone());
    if let Some(parent) = lock_path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(parent);
        }
    }
    let json = serde_json::to_string_pretty(&entries).map_err(|e| e.to_string())?;
    std::fs::write(lock_path, json)
        .map_err(|e| format!("failed to write `{}`: {}", lock_path.display(), e))?;
    Ok(entry)
}

/// Emits a verified 3-phase Expand-Backfill-Contract SQL migration script from `(v1, v2, report)`.
pub fn emit_expand_contract_sql(v1: &Program, v2: &Program, rep: &EvolutionReport) -> String {
    let v1_recs = collect_evolve_records(v1);
    let v2_recs = collect_evolve_records(v2);
    let mut out = String::new();
    out.push_str("-- Tenon Verified Expand-Contract Migration Script\n");
    out.push_str(&format!("-- v1 receipt: {}\n", rep.v1_receipt_sha256));
    out.push_str(&format!("-- v2 receipt: {}\n", rep.v2_receipt_sha256));
    out.push_str(&format!("-- safe_to_release: {}\n\n", rep.safe_to_release));
    out.push_str("BEGIN TRANSACTION;\n\n");

    for ent in &rep.entities {
        let table = ent.record_name.to_lowercase();
        out.push_str(&format!(
            "-- Entity `{}` ({}) — verdict: {:?}\n",
            ent.entity_id, ent.record_name, ent.verdict
        ));
        // Phase 1: EXPAND (add new optional columns + archive table if lens present)
        if let Some(r2) = v2_recs.get(&ent.entity_id) {
            let r1_fields: BTreeSet<&str> = v1_recs
                .get(&ent.entity_id)
                .map(|r| r.fields.iter().map(|f| f.name.as_str()).collect())
                .unwrap_or_default();
            for f in &r2.fields {
                if !r1_fields.contains(f.name.as_str()) {
                    let sql_ty = match f.ty.display_name().as_str() {
                        "Int" | "Int64" | "Int32" | "UInt64" | "Bool" => "INTEGER",
                        "Float" | "Float64" | "Float32" => "REAL",
                        _ => "TEXT",
                    };
                    out.push_str(&format!(
                        "ALTER TABLE \"{}\" ADD COLUMN \"{}\" {};\n",
                        table, f.name, sql_ty
                    ));
                }
            }
            if let Some(lens) = &ent.lens_verified {
                out.push_str(&format!(
                    "-- Phase 2 (BACKFILL): verified lens `{} {} <-> {}` (totality={}, roundtrip={})\n",
                    lens.entity, lens.from_ver, lens.to_ver, lens.totality_proved, lens.roundtrip_proved
                ));
                out.push_str(&format!(
                    "CREATE TABLE IF NOT EXISTS \"{}_evolution_archive\" (entity_id INTEGER PRIMARY KEY, payload TEXT NOT NULL, migrated_at TEXT DEFAULT CURRENT_TIMESTAMP);\n",
                    table
                ));
            }
            // Phase 3: CONTRACT (create v2 shadow table with refinement CHECK constraints)
            let checks: Vec<String> = r2
                .where_clauses
                .iter()
                .map(|w| format!("{:?}", w.kind))
                .collect();
            if !checks.is_empty() {
                out.push_str(&format!(
                    "-- Phase 3 (CONTRACT): enforce {} v2 invariant CHECK(s) after backfill verification.\n",
                    checks.len()
                ));
            }
        }
        out.push('\n');
    }
    out.push_str("COMMIT;\n");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Exercise both public entry points with the same fields, bodies and declarations.
    fn check_both(
        old_fields: &str,
        new_fields: &str,
        helpers: &str,
        up: &str,
        down: &str,
        reup: Option<(&str, &str)>,
        retain: &[String],
        loss: &[String],
    ) -> LensVerification {
        let statements = |old: &str, new: &str, pure: bool| {
            let prefix = if pure { "pub pure fn " } else { "" };
            let rules = if pure {
                String::new()
            } else {
                retain
                    .iter()
                    .map(|f| format!(" retain(n.{f})"))
                    .chain(loss.iter().map(|f| format!(" allow_loss(n.{f})")))
                    .collect()
            };
            let mut fns = format!(
                "{prefix}up(o {old}) {new} {{ {up} }}
                {prefix}down(n {new}) {old}{rules} {{ {down} }}"
            );
            if let Some((args, body)) = reup {
                fns.push_str(&format!(" {prefix}reup(o {old}{args}) {new} {{ {body} }}"));
            }
            fns.replace("OLD", old).replace("NEW", new)
        };
        let old = parse(&format!("@evolve(\"E\") pub record E {{ {old_fields} }}")).unwrap();
        let new = parse(&format!(
            "@evolve(\"E\") pub record E {{ {new_fields} }}
            {helpers} evolution E: v1 <-> v2 {{ {} }}",
            statements("E@v1", "E@v2", false)
        ))
        .unwrap();
        let report = check_evolution(&old, &new);
        let lens = report.entities[0].lens_verified.as_ref().unwrap();
        assert_eq!(
            report.safe_to_release,
            lens.totality_proved && lens.roundtrip_proved && lens.reup_proved.unwrap_or(true)
        );
        let pure = parse(&format!(
            "pub record Old {{ {old_fields} }} pub record New {{ {new_fields} }}
            {helpers} {}",
            statements("Old", "New", true)
        ))
        .unwrap();
        let other = verify_pure_migration_fns(
            &pure,
            "Old",
            "New",
            "up",
            "down",
            reup.map(|_| "reup"),
            retain,
            loss,
        )
        .unwrap();
        assert_eq!(
            (
                lens.totality_proved,
                lens.roundtrip_proved,
                lens.reup_proved
            ),
            (
                other.totality_proved,
                other.roundtrip_proved,
                other.reup_proved
            ),
            "{other:?}"
        );
        lens.clone()
    }

    #[test]
    fn migration_keeps_machine_integer_width() {
        let schema =
            |ty: &str| parse(&format!("@evolve(\"E\") pub record E {{ value {ty} }}")).unwrap();
        assert!(!check_evolution(&schema("Int64"), &schema("Int8")).safe_to_release);
        assert!(check_evolution(&schema("Int"), &schema("Int64")).safe_to_release);
        for (domain, valid) in [("self == 256", false), ("self >= 0 && self <= 255", true)] {
            let lens = check_both(
                &format!("value Int64 where {domain}"),
                &format!("value Int64 where {domain}"),
                "",
                "NEW { value = (o.value as UInt8) as Int64 }",
                "OLD { value = n.value }",
                None,
                &[],
                &[],
            );
            assert_eq!(lens.roundtrip_proved, valid, "{lens:?}");
            if !valid {
                assert_eq!(lens.counterexample["value"], "256");
            }
        }
        let lens = check_both(
            "value Int64 where self == 128",
            "value Int64",
            "",
            "NEW { value = (o.value as Int8) as Int64 }",
            "OLD { value = n.value }",
            None,
            &[],
            &[],
        );
        assert!(!lens.roundtrip_proved);
    }

    #[test]
    fn migration_checks_helper_contracts_and_reachable_faults() {
        for (helper, ok) in [
            ("pure fn f(x Int) Int requires x != 3 { x }", false),
            (
                "pure fn f(x Int) Int { let unused = 1 / (x - 3); x }",
                false,
            ),
            (
                "pure fn f(x Int) Int { if x == 3 { x } else { let t = 1 / (x - 3); x } }",
                true,
            ),
            ("pure fn f(x Int where self != 3) Int { x }", false),
            ("pure fn f(x Int) Int { f(x) }", false),
        ] {
            let lens = check_both(
                "value Int where self == 3",
                "value Int",
                helper,
                "NEW { value = f(o.value) }",
                "OLD { value = n.value }",
                None,
                &[],
                &[],
            );
            assert_eq!(lens.totality_proved, ok, "{lens:?}");
        }
        let helper = "pure fn f(x Int) Bool requires x != 3 { true }";
        let v1 = parse("@evolve(\"E\") pub record E { value Int }").unwrap();
        let v2 = parse(&format!(
            "{helper} @evolve(\"E\") pub record E {{ value Int where f(self) }}"
        ))
        .unwrap();
        assert!(!check_evolution(&v1, &v2).safe_to_release);
    }

    #[test]
    fn migration_fresh_symbols_separate_payloads_and_retained_inputs() {
        let fields = "mark Option[Int] mark__some Int";
        let lens = check_both(
            fields,
            fields,
            "",
            "let m = match o.mark { Some(x) => Some(o.mark__some) _ => None }; NEW { mark = m, mark__some = o.mark__some }",
            "OLD { mark = n.mark, mark__some = n.mark__some }",
            None,
            &[],
            &[],
        );
        assert!(!lens.roundtrip_proved);
        let field = "reup_param__retained_note";
        for (expr, ok) in [
            ("retained_note".to_owned(), true),
            (format!("o.{field}"), false),
        ] {
            let lens = check_both(
                &format!("{field} Int"),
                &format!("{field} Int note Int"),
                "",
                &format!("NEW {{ {field} = o.{field}, note = 0 }}"),
                &format!("OLD {{ {field} = n.{field} }}"),
                Some((
                    ", retained_note Int",
                    &format!("NEW {{ {field} = o.{field}, note = {expr} }}"),
                )),
                &["note".into()],
                &[],
            );
            assert_eq!(lens.reup_proved, Some(ok), "{lens:?}");
        }
    }

    #[test]
    fn migration_loss_preserves_domain_and_required_fields_need_a_policy() {
        for (val, valid) in [("-1", false), ("0", true)] {
            let lens = check_both(
                "value Int where self >= 0",
                "value Int",
                "",
                "NEW { value = o.value }",
                &format!("OLD {{ value = {val} }}"),
                Some(("", "NEW { value = o.value }")),
                &[],
                &["value".into()],
            );
            assert_eq!(
                (lens.roundtrip_proved, lens.reup_proved),
                (valid, Some(valid)),
                "{lens:?}"
            );
        }
        // New writers can produce valid V2 rows which were never in the image of up.
        let outside_image = check_both(
            "value Int where self >= 0",
            "value Int",
            "",
            "NEW { value = o.value }",
            "OLD { value = n.value }",
            None,
            &[],
            &[],
        );
        assert!(outside_image.totality_proved && !outside_image.roundtrip_proved);
        for (retain, valid) in [(vec![], false), (vec!["note".into()], true)] {
            let lens = check_both(
                "value Int",
                "value Int note Int",
                "",
                "NEW { value = o.value, note = 0 }",
                "OLD { value = n.value }",
                None,
                &retain,
                &[],
            );
            assert_eq!(lens.roundtrip_proved, valid);
        }
    }

    #[test]
    fn rejects_missing_archive_lossy_rollback_with_zero_counterexample() {
        let v1 = parse(
            r#"
@evolve("billing.Order")
pub record Order {
    @field(1) amount Int64 where self >= 0
}
"#,
        )
        .unwrap();

        // Exact ADR-0002 counterexample: `up` maps 0 -> 1 but omits the archive (`None` in both branches).
        let v2_lossy = parse(
            r#"
@evolve("billing.Order")
pub record Order {
    @field(1) amount Int64 where self > 0
    @field(2) note   Option[Text] = None
}

evolution Order: v1 <-> v2 {
    archive LegacyZero {
        original_amount Int64 where self == 0
    }

    up(old Order@v1) (Order@v2, Option[LegacyZero]) {
        if old.amount == 0 {
            (Order@v2 { amount = 1, note = None }, None)
        } else {
            (Order@v2 { amount = old.amount, note = None }, None)
        }
    }

    down(new Order@v2, arch Option[LegacyZero]) Order@v1
        retain(new.note)
    {
        match arch {
            Some(a) if new.amount == 1 => Order@v1 { amount = a.original_amount }
            _ => Order@v1 { amount = new.amount }
        }
    }
}
"#,
        )
        .unwrap();

        let rep = check_evolution(&v1, &v2_lossy);
        assert!(
            !rep.safe_to_release,
            "omitting archive for 0 -> 1 upgrade MUST block release, got {:?}",
            rep
        );
        let lens = rep.entities[0]
            .lens_verified
            .as_ref()
            .expect("expected lens verification");
        assert!(lens.totality_proved, "up() still produces valid v2");
        assert!(
            !lens.roundtrip_proved,
            "lossy rollback MUST fail roundtrip_proved: {:?}",
            lens
        );
        assert_eq!(
            lens.counterexample.get("amount").map(|s| s.as_str()),
            Some("0"),
            "expected counterexample pointing to old amount = 0, got {:?}",
            lens.counterexample
        );
    }

    #[test]
    fn rejects_wrong_archive_payload_and_checks_archive_invariants() {
        let v1 = parse(
            r#"
@evolve("billing.Order")
pub record Order {
    @field(1) amount Int64 where self >= 0
}
"#,
        )
        .unwrap();

        // Case A: archive has `where self == 0` and `up` writes `original_amount = 99` -> fails BOTH Law 1 and Law 2!
        let v2_bad_arch_inv = parse(
            r#"
@evolve("billing.Order")
pub record Order {
    @field(1) amount Int64 where self > 0
}

evolution Order: v1 <-> v2 {
    archive LegacyZero {
        original_amount Int64 where self == 0
    }

    up(old Order@v1) (Order@v2, Option[LegacyZero]) {
        if old.amount == 0 {
            (Order@v2 { amount = 1 }, Some(LegacyZero { original_amount = 99 }))
        } else {
            (Order@v2 { amount = old.amount }, None)
        }
    }

    down(new Order@v2, arch Option[LegacyZero]) Order@v1 {
        match arch {
            Some(a) if new.amount == 1 => Order@v1 { amount = a.original_amount }
            _ => Order@v1 { amount = new.amount }
        }
    }
}
"#,
        )
        .unwrap();
        let rep_a = check_evolution(&v1, &v2_bad_arch_inv);
        assert!(!rep_a.safe_to_release);
        let lens_a = rep_a.entities[0].lens_verified.as_ref().unwrap();
        assert!(!lens_a.totality_proved, "archive invariant violation must fail Law 1");
        assert!(!lens_a.roundtrip_proved, "wrong archive value must fail Law 2");
        assert_eq!(lens_a.counterexample.get("amount").map(|s| s.as_str()), Some("0"));

        // Case B: unconstrained archive field, `up` still stores wrong value `99` -> Law 1 passes, Law 2 catches `amount = 0`!
        let v2_bad_arch_rt = parse(
            r#"
@evolve("billing.Order")
pub record Order {
    @field(1) amount Int64 where self > 0
}

evolution Order: v1 <-> v2 {
    archive LegacyZero {
        original_amount Int64
    }

    up(old Order@v1) (Order@v2, Option[LegacyZero]) {
        if old.amount == 0 {
            (Order@v2 { amount = 1 }, Some(LegacyZero { original_amount = 99 }))
        } else {
            (Order@v2 { amount = old.amount }, None)
        }
    }

    down(new Order@v2, arch Option[LegacyZero]) Order@v1 {
        match arch {
            Some(a) if new.amount == 1 => Order@v1 { amount = a.original_amount }
            _ => Order@v1 { amount = new.amount }
        }
    }
}
"#,
        )
        .unwrap();
        let rep_b = check_evolution(&v1, &v2_bad_arch_rt);
        assert!(!rep_b.safe_to_release);
        let lens_b = rep_b.entities[0].lens_verified.as_ref().unwrap();
        assert!(lens_b.totality_proved);
        assert!(!lens_b.roundtrip_proved);
        assert_eq!(lens_b.counterexample.get("amount").map(|s| s.as_str()), Some("0"));
    }

    #[test]
    fn checks_all_fields_renamed_fields_and_arbitrary_param_names() {
        let v1 = parse(
            r#"
@evolve("billing.Invoice")
pub record Invoice {
    id    Int64
    total Int64 where self >= 0
}
"#,
        )
        .unwrap();

        // Positive control: non-"amount" renamed field + extra `id` field + custom param names `src`/`dst`/`saved`.
        let v2_ok = parse(
            r#"
@evolve("billing.Invoice")
pub record Invoice {
    id Int64
    @from("total") total_cents Int64 where self > 0
}

evolution Invoice: v1 <-> v2 {
    archive ZeroTotal {
        orig Int64 where self == 0
    }

    up(src Invoice@v1) (Invoice@v2, Option[ZeroTotal]) {
        if src.total == 0 {
            (Invoice@v2 { id = src.id, total_cents = 1 }, Some(ZeroTotal { orig = src.total }))
        } else {
            (Invoice@v2 { id = src.id, total_cents = src.total }, None)
        }
    }

    down(dst Invoice@v2, saved Option[ZeroTotal]) Invoice@v1 {
        match saved {
            Some(z) if dst.total_cents == 1 => Invoice@v1 { id = dst.id, total = z.orig }
            _ => Invoice@v1 { id = dst.id, total = dst.total_cents }
        }
    }
}
"#,
        )
        .unwrap();
        let rep_ok = check_evolution(&v1, &v2_ok);
        assert!(rep_ok.safe_to_release, "valid multi-field renamed lens must pass: {:?}", rep_ok);
        let lens_ok = rep_ok.entities[0].lens_verified.as_ref().unwrap();
        assert!(lens_ok.totality_proved && lens_ok.roundtrip_proved);

        // Negative control: `up()` corrupts `id = 0` while `total_cents` round-trips cleanly!
        let v2_corrupt_id = parse(
            r#"
@evolve("billing.Invoice")
pub record Invoice {
    id Int64
    @from("total") total_cents Int64 where self > 0
}

evolution Invoice: v1 <-> v2 {
    archive ZeroTotal {
        orig Int64 where self == 0
    }

    up(src Invoice@v1) (Invoice@v2, Option[ZeroTotal]) {
        if src.total == 0 {
            (Invoice@v2 { id = 0, total_cents = 1 }, Some(ZeroTotal { orig = src.total }))
        } else {
            (Invoice@v2 { id = 0, total_cents = src.total }, None)
        }
    }

    down(dst Invoice@v2, saved Option[ZeroTotal]) Invoice@v1 {
        match saved {
            Some(z) if dst.total_cents == 1 => Invoice@v1 { id = dst.id, total = z.orig }
            _ => Invoice@v1 { id = dst.id, total = dst.total_cents }
        }
    }
}
"#,
        )
        .unwrap();
        let rep_bad = check_evolution(&v1, &v2_corrupt_id);
        assert!(!rep_bad.safe_to_release, "corrupting `id` must block release");
        let lens_bad = rep_bad.entities[0].lens_verified.as_ref().unwrap();
        assert!(!lens_bad.roundtrip_proved, "corrupting `id` must fail Law 2");
        assert!(
            lens_bad.counterexample.contains_key("id"),
            "expected counterexample with non-zero `id`, got {:?}",
            lens_bad.counterexample
        );
    }

    #[test]
    fn respects_match_arm_order_exhaustiveness_and_widening_broken_lens() {
        let v1 = parse(
            r#"
@evolve("billing.Order")
pub record Order {
    @field(1) amount Int64 where self >= 0
}
"#,
        )
        .unwrap();

        // Swapped match arms: wildcard `_` comes BEFORE `Some(a)` -> `Some(a)` is dead -> loses 0!
        let v2_swapped = parse(
            r#"
@evolve("billing.Order")
pub record Order {
    @field(1) amount Int64 where self > 0
}

evolution Order: v1 <-> v2 {
    archive LegacyZero {
        original_amount Int64 where self == 0
    }

    up(old Order@v1) (Order@v2, Option[LegacyZero]) {
        if old.amount == 0 {
            (Order@v2 { amount = 1 }, Some(LegacyZero { original_amount = old.amount }))
        } else {
            (Order@v2 { amount = old.amount }, None)
        }
    }

    down(new Order@v2, arch Option[LegacyZero]) Order@v1 {
        match arch {
            _ => Order@v1 { amount = new.amount }
            Some(a) if new.amount == 1 => Order@v1 { amount = a.original_amount }
        }
    }
}
"#,
        )
        .unwrap();
        let rep_sw = check_evolution(&v1, &v2_swapped);
        assert!(!rep_sw.safe_to_release);
        let lens_sw = rep_sw.entities[0].lens_verified.as_ref().unwrap();
        assert!(!lens_sw.roundtrip_proved);
        assert_eq!(lens_sw.counterexample.get("amount").map(|s| s.as_str()), Some("0"));

        // Widening schema with a BROKEN declared lens (missing `retain(new.note)`) MUST NOT pass!
        let v1_strict = parse(
            r#"
@evolve("billing.Order")
pub record Order {
    @field(1) amount Int64 where self > 0
}
"#,
        )
        .unwrap();
        let v2_wide_broken_lens = parse(
            r#"
@evolve("billing.Order")
pub record Order {
    @field(1) amount Int64 where self >= 0
    @field(2) note   Option[Text] = None
}

evolution Order: v1 <-> v2 {
    up(old Order@v1) Order@v2 {
        Order@v2 { amount = old.amount, note = None }
    }

    down(new Order@v2) Order@v1 {
        Order@v1 { amount = new.amount }
    }
}
"#,
        )
        .unwrap();
        let rep_wb = check_evolution(&v1_strict, &v2_wide_broken_lens);
        assert!(
            !rep_wb.safe_to_release,
            "WideningBackwardSafe must NOT bypass a declared lens missing retain(note): {:?}",
            rep_wb
        );
    }

    #[test]
    fn verifies_option_a_reup_retains_new_fields_and_preserves_v1_writes() {
        let v1 = parse(
            r#"
@evolve("billing.Order")
pub record Order {
    @field(1) amount Int64 where self >= 0
}
"#,
        )
        .unwrap();

        // Positive control: `reup` preserves BOTH `retained_note` (Option[Text]) AND v1's updated `current.amount`!
        let v2_good_reup = parse(
            r#"
@evolve("billing.Order")
pub record Order {
    @field(1) amount Int64 where self > 0
    @field(2) note   Option[Text] = None
}

evolution Order: v1 <-> v2 {
    archive LegacyZero {
        original_amount Int64 where self == 0
    }

    up(old Order@v1) (Order@v2, Option[LegacyZero]) {
        if old.amount == 0 {
            (Order@v2 { amount = 1, note = None }, Some(LegacyZero { original_amount = old.amount }))
        } else {
            (Order@v2 { amount = old.amount, note = None }, None)
        }
    }

    down(new Order@v2, arch Option[LegacyZero]) Order@v1
        retain(new.note)
    {
        match arch {
            Some(a) if new.amount == 1 => Order@v1 { amount = a.original_amount }
            _ => Order@v1 { amount = new.amount }
        }
    }

    reup(current Order@v1, retained_note Option[Text], prev_arch Option[LegacyZero])
        (Order@v2, Option[LegacyZero])
    {
        if current.amount == 0 {
            (Order@v2 { amount = 1, note = retained_note }, Some(LegacyZero { original_amount = current.amount }))
        } else {
            (Order@v2 { amount = current.amount, note = retained_note }, None)
        }
    }
}
"#,
        )
        .unwrap();
        let rep_ok = check_evolution(&v1, &v2_good_reup);
        assert!(rep_ok.safe_to_release, "valid Option A reup must pass: {:?}", rep_ok);
        let lens_ok = rep_ok.entities[0].lens_verified.as_ref().unwrap();
        assert_eq!(lens_ok.reup_proved, Some(true), "{:?}", lens_ok.details);

        // Negative control 1: `reup` silently drops `retained_note` (sets `note = None`)!
        let v2_drops_note = parse(
            r#"
@evolve("billing.Order")
pub record Order {
    @field(1) amount Int64 where self > 0
    @field(2) note   Option[Text] = None
}

evolution Order: v1 <-> v2 {
    archive LegacyZero {
        original_amount Int64 where self == 0
    }

    up(old Order@v1) (Order@v2, Option[LegacyZero]) {
        if old.amount == 0 {
            (Order@v2 { amount = 1, note = None }, Some(LegacyZero { original_amount = old.amount }))
        } else {
            (Order@v2 { amount = old.amount, note = None }, None)
        }
    }

    down(new Order@v2, arch Option[LegacyZero]) Order@v1
        retain(new.note)
    {
        match arch {
            Some(a) if new.amount == 1 => Order@v1 { amount = a.original_amount }
            _ => Order@v1 { amount = new.amount }
        }
    }

    reup(current Order@v1, retained_note Option[Text], prev_arch Option[LegacyZero])
        (Order@v2, Option[LegacyZero])
    {
        if current.amount == 0 {
            (Order@v2 { amount = 1, note = None }, Some(LegacyZero { original_amount = current.amount }))
        } else {
            (Order@v2 { amount = current.amount, note = None }, None)
        }
    }
}
"#,
        )
        .unwrap();
        let rep_drop = check_evolution(&v1, &v2_drops_note);
        assert!(!rep_drop.safe_to_release, "reup dropping retained_note must block release");
        assert_eq!(
            rep_drop.entities[0].lens_verified.as_ref().unwrap().reup_proved,
            Some(false)
        );

        // Negative control 2: `reup` clobbers v1's updated `amount = 5` back to `1`!
        let v2_clobbers_v1 = parse(
            r#"
@evolve("billing.Order")
pub record Order {
    @field(1) amount Int64 where self > 0
    @field(2) note   Option[Text] = None
}

evolution Order: v1 <-> v2 {
    archive LegacyZero {
        original_amount Int64 where self == 0
    }

    up(old Order@v1) (Order@v2, Option[LegacyZero]) {
        if old.amount == 0 {
            (Order@v2 { amount = 1, note = None }, Some(LegacyZero { original_amount = old.amount }))
        } else {
            (Order@v2 { amount = old.amount, note = None }, None)
        }
    }

    down(new Order@v2, arch Option[LegacyZero]) Order@v1
        retain(new.note)
    {
        match arch {
            Some(a) if new.amount == 1 => Order@v1 { amount = a.original_amount }
            _ => Order@v1 { amount = new.amount }
        }
    }

    reup(current Order@v1, retained_note Option[Text], prev_arch Option[LegacyZero])
        (Order@v2, Option[LegacyZero])
    {
        (Order@v2 { amount = 1, note = retained_note }, Some(LegacyZero { original_amount = 0 }))
    }
}
"#,
        )
        .unwrap();
        let rep_clobber = check_evolution(&v1, &v2_clobbers_v1);
        assert!(!rep_clobber.safe_to_release, "reup clobbering v1 write must block release");
        assert_eq!(
            rep_clobber.entities[0].lens_verified.as_ref().unwrap().reup_proved,
            Some(false)
        );
    }

    #[test]
    fn verifies_adr0002_pure_fn_migration_with_enum_archive() {
        let prog_ok = parse(
            r#"
pub record OrderV1 {
    amount Int64 where self >= 0
}

pub record OrderV2 {
    amount Int64 where self > 0
}

pub enum Archive {
    WasZero
    Unchanged
}

pub pure fn upgrade(old OrderV1) (OrderV2, Archive) {
    if old.amount == 0 {
        (OrderV2 { amount = 1 }, WasZero)
    } else {
        (OrderV2 { amount = old.amount }, Unchanged)
    }
}

pub pure fn downgrade(cur OrderV2, mark Archive) OrderV1 {
    match mark {
        WasZero if cur.amount == 1 => OrderV1 { amount = 0 }
        _ => OrderV1 { amount = cur.amount }
    }
}
"#,
        )
        .unwrap();

        let ok = verify_pure_migration_fns(
            &prog_ok,
            "OrderV1",
            "OrderV2",
            "upgrade",
            "downgrade",
            None,
            &[],
            &[],
        )
        .unwrap();
        assert!(ok.totality_proved && ok.roundtrip_proved, "{:?}", ok);

        // Negative control: `upgrade` omits `WasZero` (returns `Unchanged` for `amount == 0`) -> MUST fail with `amount = 0`!
        let prog_lossy = parse(
            r#"
pub record OrderV1 {
    amount Int64 where self >= 0
}

pub record OrderV2 {
    amount Int64 where self > 0
}

pub enum Archive {
    WasZero
    Unchanged
}

pub pure fn upgrade(old OrderV1) (OrderV2, Archive) {
    if old.amount == 0 {
        (OrderV2 { amount = 1 }, Unchanged)
    } else {
        (OrderV2 { amount = old.amount }, Unchanged)
    }
}

pub pure fn downgrade(cur OrderV2, mark Archive) OrderV1 {
    match mark {
        WasZero if cur.amount == 1 => OrderV1 { amount = 0 }
        _ => OrderV1 { amount = cur.amount }
    }
}
"#,
        )
        .unwrap();

        let bad = verify_pure_migration_fns(
            &prog_lossy,
            "OrderV1",
            "OrderV2",
            "upgrade",
            "downgrade",
            None,
            &[],
            &[],
        )
        .unwrap();
        assert!(bad.totality_proved);
        assert!(!bad.roundtrip_proved, "lossy enum archive must fail roundtrip: {:?}", bad);
        assert_eq!(bad.counterexample.get("amount").map(|s| s.as_str()), Some("0"));
    }

    #[test]
    fn fails_closed_on_unencodable_predicate_and_div_by_zero_in_lens() {
        let v1 = parse(
            r#"
@evolve("billing.Order")
pub record Order {
    @field(1) amount Int64 where self >= 0
}
"#,
        )
        .unwrap();

        // Division by `old.amount` in `up` when `old.amount == 0` -> MUST fail Law 1!
        let v2_div0 = parse(
            r#"
@evolve("billing.Order")
pub record Order {
    @field(1) amount Int64 where self > 0
}

evolution Order: v1 <-> v2 {
    up(old Order@v1) Order@v2 {
        Order@v2 { amount = 10 / old.amount }
    }

    down(new Order@v2) Order@v1 {
        Order@v1 { amount = new.amount }
    }
}
"#,
        )
        .unwrap();
        let rep = check_evolution(&v1, &v2_div0);
        assert!(!rep.safe_to_release);
        let lens = rep.entities[0].lens_verified.as_ref().unwrap();
        assert!(!lens.totality_proved, "division by zero in up() must fail Law 1");
        assert_eq!(lens.counterexample.get("amount").map(|s| s.as_str()), Some("0"));

        // Undefined predicate function in v2 -> MUST fail closed (NOT silently drop predicate)!
        let v2_undef_pred = parse(
            r#"
@evolve("billing.Order")
pub record Order {
    @field(1) amount Int64 where unknown_validator(self)
}
"#,
        )
        .unwrap();
        let rep_u = check_evolution(&v1, &v2_undef_pred);
        assert!(
            !rep_u.safe_to_release && !rep_u.entities[0].upgrade_safe,
            "undefined predicate must fail closed, got {:?}",
            rep_u
        );

        // `None` arm BEFORE `Some(a)` arm in `down()` is valid and MUST pass!
        let v2_none_first = parse(
            r#"
@evolve("billing.Order")
pub record Order {
    @field(1) amount Int64 where self > 0
}

evolution Order: v1 <-> v2 {
    archive LegacyZero {
        original_amount Int64 where self == 0
    }

    up(old Order@v1) (Order@v2, Option[LegacyZero]) {
        if old.amount == 0 {
            (Order@v2 { amount = 1 }, Some(LegacyZero { original_amount = old.amount }))
        } else {
            (Order@v2 { amount = old.amount }, None)
        }
    }

    down(new Order@v2, arch Option[LegacyZero]) Order@v1 {
        match arch {
            None => Order@v1 { amount = new.amount }
            Some(a) if new.amount == 1 => Order@v1 { amount = a.original_amount }
            _ => Order@v1 { amount = new.amount }
        }
    }
}
"#,
        )
        .unwrap();
        let rep_nf = check_evolution(&v1, &v2_none_first);
        assert!(rep_nf.safe_to_release, "valid None-first match in down() must pass: {:?}", rep_nf);
    }
}
