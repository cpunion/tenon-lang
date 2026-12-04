use crate::Diagnostic;
use crate::smt::{SmtOutcome, SmtQuery, SmtSort, encode_smt_tdiv};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use taut_syntax::*;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvolutionFieldPolicy {
    /// Lens method the clause is attached to (`"up"`, `"down"`, `"reup"`).
    pub method: String,
    /// Optional receiver parameter identifier in `@evolve.allow_loss(recv.field)` / `@evolve.retain(recv.field)`.
    pub receiver: Option<String>,
    /// Dotted field/tuple-index path written in the clause (e.g. `"note"`, `"line.note"`, `"pair.2"`).
    pub field: String,
    /// Path segments after the optional receiver (e.g. `["line", "note"]` or `["pair", "2"]`).
    #[serde(default)]
    pub path: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvolutionDecl {
    pub attrs: Vec<Attr>,
    pub entity: String,
    pub from_ver: String,
    pub to_ver: String,
    pub policy: Vec<(String, Expr)>,
    pub archives: Vec<RecordDecl>,
    pub up: Option<FnDecl>,
    pub down: Option<FnDecl>,
    pub retain_fields: Vec<String>,
    pub allow_loss_fields: Vec<String>,
    #[serde(default)]
    pub retain_policies: Vec<EvolutionFieldPolicy>,
    #[serde(default)]
    pub allow_loss_policies: Vec<EvolutionFieldPolicy>,
    pub reup: Option<FnDecl>,
    pub span: Span,
}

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

#[derive(Debug, Clone)]
enum EqImplEntry {
    Method(FnDecl),
    Unsupported(String),
}

#[derive(Clone, Copy)]
struct TypeDefs<'a> {
    pure_fns: &'a BTreeMap<String, FnDecl>,
    aliases: &'a BTreeMap<String, TypeAliasDecl>,
    enums: &'a BTreeMap<String, EnumDecl>,
    records: &'a BTreeMap<String, RecordDecl>,
    archives: &'a BTreeMap<String, RecordDecl>,
    eq_impls: &'a BTreeMap<String, EqImplEntry>,
    eq_trait_types: &'a BTreeSet<String>,
}

/// Compare two program revisions (`v1` deployed basis vs `v2` candidate) using SMT compatibility deduction.
pub fn check_evolution(v1: &Program, v2: &Program) -> EvolutionReport {
    let v1_hash = receipt_hash(v1);
    let v2_hash = receipt_hash(v2);

    // Collect pure-function `@evolve.migration(...)` registrations.
    let (v2_evolutions, migration_fn_names, mut frontend_diags) = collect_attr_migrations(v2);

    // Run the real compiler frontend static checker (`checker.rs`) on `v2` (excluding `@evolve.migration`
    // functions that reference `T@v1` prior to version rewriting) and on each synthesized lens
    // (`up`/`down`/`reup`), so every helper, `impl`, `const`, `record`, and lens body obeys
    // identical E02xx/E03xx/E05xx rules.
    let mut v2_non_mig = v2.clone();
    if !migration_fn_names.is_empty() {
        v2_non_mig
            .items
            .retain(|it| !matches!(it, Item::Fn(f) if migration_fn_names.contains(&f.name)));
    }
    let mut oracle = crate::checker::FrontendTypeOracle::new(&v2_non_mig);
    frontend_diags.extend(oracle.audit_static_diagnostics(&v2_non_mig));
    for ev in v2_evolutions.values() {
        frontend_diags.extend(audit_evolution_block_frontend(v1, &v2_non_mig, ev));
    }

    let v1_pure = collect_pure_fns(v1);
    let v2_pure = collect_pure_fns(v2);
    let v1_aliases = collect_type_aliases(v1);
    let v2_aliases = collect_type_aliases(v2);
    let v1_enums = collect_enums(v1);
    let v2_enums = collect_enums(v2);
    let v1_records = collect_all_records(v1);
    let v2_records = collect_all_records(v2);
    let (v1_eq_impls, v1_eq_trait_types) = collect_eq_impls(v1);
    let (v2_eq_impls, v2_eq_trait_types) = collect_eq_impls(v2);
    let empty_archives = BTreeMap::new();

    let v1_defs = TypeDefs {
        pure_fns: &v1_pure,
        aliases: &v1_aliases,
        enums: &v1_enums,
        records: &v1_records,
        archives: &empty_archives,
        eq_impls: &v1_eq_impls,
        eq_trait_types: &v1_eq_trait_types,
    };
    let v2_defs = TypeDefs {
        pure_fns: &v2_pure,
        aliases: &v2_aliases,
        enums: &v2_enums,
        records: &v2_records,
        archives: &empty_archives,
        eq_impls: &v2_eq_impls,
        eq_trait_types: &v2_eq_trait_types,
    };

    let v1_entities = collect_evolve_records(v1);
    let v2_entities = collect_evolve_records(v2);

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
            v1_defs,
            v2_defs,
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

    if !frontend_diags.is_empty() {
        all_safe = false;
        let summary_notes: Vec<String> = frontend_diags
            .iter()
            .map(|d| format!("frontend {} (line {}): {}", d.code, d.span.line, d.message))
            .collect();
        if let Some(first_ent) = entity_reports.first_mut() {
            first_ent.notes.extend(summary_notes);
            if let Some(lens) = first_ent.lens_verified.as_mut() {
                lens.totality_proved = false;
                lens.roundtrip_proved = false;
                if lens.reup_proved.is_some() {
                    lens.reup_proved = Some(false);
                }
            }
        } else {
            entity_reports.push(EntityCompatReport {
                entity_id: "<frontend>".into(),
                record_name: "<program>".into(),
                verdict: CompatVerdict::DivergentBreaking,
                upgrade_safe: false,
                downgrade_safe: false,
                counterexample: BTreeMap::new(),
                residual_domain: Some("v2 program failed compiler frontend static checks".into()),
                added_optional_fields: Vec::new(),
                lens_verified: None,
                notes: summary_notes,
            });
        }
    }

    EvolutionReport {
        v1_receipt_sha256: v1_hash,
        v2_receipt_sha256: v2_hash,
        safe_to_release: all_safe,
        entities: entity_reports,
        capability_checks,
    }
}

/// Synthesizes a standard Taut `Program` for an `evolution E: v1 <-> v2` block (mapping V1
/// records to distinct `__evolve_v1_<Name>` records, archives to records, and `up`/`down`/`reup`
/// to regular `Item::Fn`s) and runs the real compiler frontend (`checker.rs`) on the lens bodies.
fn audit_evolution_block_frontend(
    v1: &Program,
    v2: &Program,
    ev: &EvolutionDecl,
) -> Vec<crate::Diagnostic> {
    let v1_records = collect_all_records(v1);
    let v2_records = collect_all_records(v2);
    let v1_enums = collect_enums(v1);
    let v2_enums = collect_enums(v2);
    let v1_prefix = "__evolve_v1_";
    let from_ver = ev.from_ver.as_str();
    let to_ver = ev.to_ver.as_str();

    fn rewrite_ty(
        ty: &TypeExpr,
        from_ver: &str,
        to_ver: &str,
        v1_prefix: &str,
        v1_records: &BTreeMap<String, RecordDecl>,
        v2_records: &BTreeMap<String, RecordDecl>,
        v1_enums: &BTreeMap<String, EnumDecl>,
        v2_enums: &BTreeMap<String, EnumDecl>,
        in_v1_scope: bool,
    ) -> TypeExpr {
        match ty {
            TypeExpr::Named {
                name,
                version,
                args,
                span,
            } => {
                let new_args = args
                    .iter()
                    .map(|a| {
                        rewrite_ty(
                            a,
                            from_ver,
                            to_ver,
                            v1_prefix,
                            v1_records,
                            v2_records,
                            v1_enums,
                            v2_enums,
                            in_v1_scope,
                        )
                    })
                    .collect();
                let new_name = match version.as_deref() {
                    Some(v) if v == from_ver && v1_records.contains_key(name) => {
                        format!("{v1_prefix}{name}")
                    }
                    Some(v) if v == to_ver => name.clone(),
                    None if in_v1_scope
                        && v1_records.contains_key(name)
                        && (!v2_records.contains_key(name)
                            || v1_records[name].fields != v2_records[name].fields) =>
                    {
                        format!("{v1_prefix}{name}")
                    }
                    _ => name.clone(),
                };
                TypeExpr::Named {
                    name: new_name,
                    version: None,
                    args: new_args,
                    span: *span,
                }
            }
            TypeExpr::Tuple(es, sp) => TypeExpr::Tuple(
                es.iter()
                    .map(|e| {
                        rewrite_ty(
                            e,
                            from_ver,
                            to_ver,
                            v1_prefix,
                            v1_records,
                            v2_records,
                            v1_enums,
                            v2_enums,
                            in_v1_scope,
                        )
                    })
                    .collect(),
                *sp,
            ),
            TypeExpr::Array { elem, len, span } => TypeExpr::Array {
                elem: Box::new(rewrite_ty(
                    elem,
                    from_ver,
                    to_ver,
                    v1_prefix,
                    v1_records,
                    v2_records,
                    v1_enums,
                    v2_enums,
                    in_v1_scope,
                )),
                len: *len,
                span: *span,
            },
            other => other.clone(),
        }
    }

    fn rewrite_expr(
        expr: &Expr,
        from_ver: &str,
        to_ver: &str,
        v1_prefix: &str,
        v1_records: &BTreeMap<String, RecordDecl>,
        v2_records: &BTreeMap<String, RecordDecl>,
        v1_enums: &BTreeMap<String, EnumDecl>,
        v2_enums: &BTreeMap<String, EnumDecl>,
        allow_v1_unver: bool,
    ) -> Expr {
        let rw_e = |e: &Expr| {
            rewrite_expr(
                e,
                from_ver,
                to_ver,
                v1_prefix,
                v1_records,
                v2_records,
                v1_enums,
                v2_enums,
                allow_v1_unver,
            )
        };
        let rw_t = |t: &TypeExpr| {
            rewrite_ty(
                t,
                from_ver,
                to_ver,
                v1_prefix,
                v1_records,
                v2_records,
                v1_enums,
                v2_enums,
                false,
            )
        };
        let kind = match &expr.kind {
            ExprKind::RecordLit {
                name,
                version,
                fields,
            } => {
                let new_fields: Vec<(String, Expr)> =
                    fields.iter().map(|(k, v)| (k.clone(), rw_e(v))).collect();
                let new_name = match version.as_deref() {
                    Some(v) if v == from_ver && v1_records.contains_key(name) => {
                        format!("{v1_prefix}{name}")
                    }
                    Some(v) if v == to_ver => name.clone(),
                    None if allow_v1_unver => {
                        let matches_v2 = v2_records.get(name).is_some_and(|r| {
                            r.fields.len() == fields.len()
                                && r.fields
                                    .iter()
                                    .all(|f| fields.iter().any(|(fnm, _)| fnm == &f.name))
                        });
                        if !matches_v2 && v1_records.contains_key(name) {
                            format!("{v1_prefix}{name}")
                        } else {
                            name.clone()
                        }
                    }
                    _ => name.clone(),
                };
                ExprKind::RecordLit {
                    name: new_name,
                    version: None,
                    fields: new_fields,
                }
            }
            ExprKind::Tuple(es) => ExprKind::Tuple(es.iter().map(rw_e).collect()),
            ExprKind::TupleIndex { target, index } => ExprKind::TupleIndex {
                target: Box::new(rw_e(target)),
                index: *index,
            },
            ExprKind::Field { target, field } => ExprKind::Field {
                target: Box::new(rw_e(target)),
                field: field.clone(),
            },
            ExprKind::Unary { op, expr: inner } => ExprKind::Unary {
                op: *op,
                expr: Box::new(rw_e(inner)),
            },
            ExprKind::Binary { op, left, right } => ExprKind::Binary {
                op: *op,
                left: Box::new(rw_e(left)),
                right: Box::new(rw_e(right)),
            },
            ExprKind::Cast { expr: inner, ty } => ExprKind::Cast {
                expr: Box::new(rw_e(inner)),
                ty: rw_t(ty),
            },
            ExprKind::Call { callee, args } => ExprKind::Call {
                callee: Box::new(rw_e(callee)),
                args: args
                    .iter()
                    .map(|a| CallArg {
                        name: a.name.clone(),
                        value: rw_e(&a.value),
                    })
                    .collect(),
            },
            ExprKind::Block(b) => ExprKind::Block(rewrite_block(
                b,
                from_ver,
                to_ver,
                v1_prefix,
                v1_records,
                v2_records,
                v1_enums,
                v2_enums,
                allow_v1_unver,
            )),
            ExprKind::If {
                cond,
                then_block,
                else_branch,
            } => ExprKind::If {
                cond: Box::new(rw_e(cond)),
                then_block: rewrite_block(
                    then_block,
                    from_ver,
                    to_ver,
                    v1_prefix,
                    v1_records,
                    v2_records,
                    v1_enums,
                    v2_enums,
                    allow_v1_unver,
                ),
                else_branch: else_branch.as_deref().map(|eb| Box::new(rw_e(eb))),
            },
            ExprKind::Match { scrutinee, arms } => ExprKind::Match {
                scrutinee: Box::new(rw_e(scrutinee)),
                arms: arms
                    .iter()
                    .map(|arm| MatchArm {
                        patterns: arm.patterns.clone(),
                        guard: arm.guard.as_ref().map(rw_e),
                        body: rw_e(&arm.body),
                        span: arm.span,
                    })
                    .collect(),
            },
            other => other.clone(),
        };
        Expr {
            kind,
            span: expr.span,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn rewrite_block(
        blk: &Block,
        from_ver: &str,
        to_ver: &str,
        v1_prefix: &str,
        v1_records: &BTreeMap<String, RecordDecl>,
        v2_records: &BTreeMap<String, RecordDecl>,
        v1_enums: &BTreeMap<String, EnumDecl>,
        v2_enums: &BTreeMap<String, EnumDecl>,
        allow_v1_unver: bool,
    ) -> Block {
        let stmts = blk
            .stmts
            .iter()
            .map(|s| match s {
                Stmt::Let {
                    name,
                    ty,
                    value,
                    is_mut,
                    span,
                } => Stmt::Let {
                    name: name.clone(),
                    ty: ty.as_ref().map(|t| {
                        rewrite_ty(
                            t,
                            from_ver,
                            to_ver,
                            v1_prefix,
                            v1_records,
                            v2_records,
                            v1_enums,
                            v2_enums,
                            false,
                        )
                    }),
                    value: rewrite_expr(
                        value,
                        from_ver,
                        to_ver,
                        v1_prefix,
                        v1_records,
                        v2_records,
                        v1_enums,
                        v2_enums,
                        allow_v1_unver,
                    ),
                    is_mut: *is_mut,
                    span: *span,
                },
                Stmt::LetTuple {
                    names,
                    ty,
                    value,
                    is_mut,
                    span,
                } => Stmt::LetTuple {
                    names: names.clone(),
                    ty: ty.as_ref().map(|t| {
                        rewrite_ty(
                            t,
                            from_ver,
                            to_ver,
                            v1_prefix,
                            v1_records,
                            v2_records,
                            v1_enums,
                            v2_enums,
                            false,
                        )
                    }),
                    value: rewrite_expr(
                        value,
                        from_ver,
                        to_ver,
                        v1_prefix,
                        v1_records,
                        v2_records,
                        v1_enums,
                        v2_enums,
                        allow_v1_unver,
                    ),
                    is_mut: *is_mut,
                    span: *span,
                },
                other => other.clone(),
            })
            .collect();
        let tail = blk.tail.as_deref().map(|t| {
            Box::new(rewrite_expr(
                t,
                from_ver,
                to_ver,
                v1_prefix,
                v1_records,
                v2_records,
                v1_enums,
                v2_enums,
                allow_v1_unver,
            ))
        });
        Block {
            stmts,
            tail,
            span: blk.span,
        }
    }

    let mut lens_raw_names: BTreeSet<&str> = BTreeSet::new();
    if let Some(f) = &ev.up {
        lens_raw_names.insert(f.name.as_str());
    }
    if let Some(f) = &ev.down {
        lens_raw_names.insert(f.name.as_str());
    }
    if let Some(f) = &ev.reup {
        lens_raw_names.insert(f.name.as_str());
    }
    let mut items: Vec<Item> = v2
        .items
        .iter()
        .filter(|it| {
            !matches!(
                it,
                Item::Fn(f)
                    if lens_raw_names.contains(f.name.as_str())
                        || f.attrs.iter().any(|a| a.name == "evolve.migration")
            )
        })
        .cloned()
        .collect();
    // For evolved enums whose variant sets differ between V1 and V2, merge V1's variants into
    // the synthetic enum declaration so `up`/`down` can construct/match both V1 and V2 variants
    // without false E0201/E0205 errors (version-exact exhaustiveness is proved by Z3 in `eval_match`).
    let mut evolved_enum_names: BTreeSet<String> = BTreeSet::new();
    for (ename, edecl) in &v1_enums {
        if let Some(v2_ed) = v2_enums.get(ename) {
            if v2_ed.variants != edecl.variants {
                evolved_enum_names.insert(ename.clone());
                for it in &mut items {
                    if let Item::Enum(e) = it {
                        if &e.name == ename {
                            for v in &edecl.variants {
                                if !e.variants.iter().any(|ev| ev.name == v.name) {
                                    e.variants.push(v.clone());
                                }
                            }
                        }
                    }
                }
            }
        } else {
            evolved_enum_names.insert(ename.clone());
            items.push(Item::Enum(edecl.clone()));
        }
    }
    for (rname, rdecl) in &v1_records {
        let mut r = rdecl.clone();
        r.name = format!("{v1_prefix}{rname}");
        for f in &mut r.fields {
            f.ty = rewrite_ty(
                &f.ty,
                from_ver,
                to_ver,
                v1_prefix,
                &v1_records,
                &v2_records,
                &v1_enums,
                &v2_enums,
                true,
            );
        }
        items.push(Item::Record(r));
    }
    // Add archive records scoped to this evolution (avoiding clobbering existing top-level records).
    let existing_rec_names: BTreeSet<String> = v2_records.keys().cloned().collect();
    for arch in &ev.archives {
        if !existing_rec_names.contains(&arch.name) {
            items.push(Item::Record(arch.clone()));
        }
    }
    let mut lens_fns = Vec::new();
    for (label, f_opt, allow_v1_unver) in [
        ("up", &ev.up, false),
        ("down", &ev.down, true),
        ("reup", &ev.reup, false),
    ] {
        if let Some(f) = f_opt {
            let mut rf = f.clone();
            rf.name = format!("__evolve_lens_{}_{}", ev.entity, label);
            for p in &mut rf.params {
                p.ty = rewrite_ty(
                    &p.ty,
                    from_ver,
                    to_ver,
                    v1_prefix,
                    &v1_records,
                    &v2_records,
                    &v1_enums,
                    &v2_enums,
                    false,
                );
            }
            rf.ret_ty = rf.ret_ty.as_ref().map(|t| {
                rewrite_ty(
                    t,
                    from_ver,
                    to_ver,
                    v1_prefix,
                    &v1_records,
                    &v2_records,
                    &v1_enums,
                    &v2_enums,
                    false,
                )
            });
            rf.body = rewrite_block(
                &rf.body,
                from_ver,
                to_ver,
                v1_prefix,
                &v1_records,
                &v2_records,
                &v1_enums,
                &v2_enums,
                allow_v1_unver,
            );
            lens_fns.push(rf);
        }
    }
    if lens_fns.is_empty() {
        return Vec::new();
    }
    for lf in lens_fns {
        items.push(Item::Fn(lf));
    }
    let mut synth = v2.clone();
    synth.items = items;
    let mut oracle = crate::checker::FrontendTypeOracle::new(&synth);
    // Only report diagnostics originating inside the synthesized lens functions (`up`/`down`/`reup`),
    // since top-level V2 items were already audited directly on `v2`.
    let lens_spans: Vec<Span> = [&ev.up, &ev.down, &ev.reup]
        .iter()
        .filter_map(|o| o.as_ref().map(|f| f.span))
        .collect();
    oracle
        .audit_static_diagnostics(&synth)
        .into_iter()
        .filter(|d| {
            // Version-exact exhaustiveness for evolved enums is verified by Z3 in `eval_match`.
            if d.code == "E0301"
                && evolved_enum_names
                    .iter()
                    .any(|en| d.message.contains(&format!("`{en}`")))
            {
                return false;
            }
            lens_spans.iter().any(|sp| {
                d.span.file_id == sp.file_id
                    && d.span.start >= sp.start
                    && d.span.end <= sp.end
            })
        })
        .collect()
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
    let mut oracle = crate::checker::FrontendTypeOracle::new(program);
    let frontend_diags = oracle.audit_static_diagnostics(program);
    if !frontend_diags.is_empty() {
        let msgs: Vec<String> = frontend_diags
            .iter()
            .map(|d| format!("{} (line {}): {}", d.code, d.span.line, d.message))
            .collect();
        return Err(format!(
            "migration program failed compiler frontend static checks: {}",
            msgs.join("; ")
        ));
    }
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
    let (eq_impls, eq_trait_types) = collect_eq_impls(program);
    let empty_archives = BTreeMap::new();
    let defs = TypeDefs {
        pure_fns: &pure_fns,
        aliases: &aliases,
        enums: &enums,
        records: &records,
        archives: &empty_archives,
        eq_impls: &eq_impls,
        eq_trait_types: &eq_trait_types,
    };

    // Resolve slot-bound policies and validate exact function signatures before running the solver.
    let policies = resolve_field_policies(
        rec1,
        rec2,
        defs,
        defs,
        up_fn,
        Some(down_fn),
        retain_fields,
        allow_loss_fields,
        None,
        None,
    )?;
    validate_lens_signatures(
        rec1,
        rec2,
        None,
        None,
        up_fn,
        down_fn,
        reup_fn,
        &policies,
    )?;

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
        None,
        None,
        rec1,
        rec2,
        defs,
        defs,
        &[],
        Some(up_fn),
        Some(down_fn),
        reup_fn,
        retain_fields,
        allow_loss_fields,
        None,
        None,
        &added_fields,
    ))
}

fn types_equal_exact(a: &TypeExpr, b: &TypeExpr) -> bool {
    match (a, b) {
        (
            TypeExpr::Named {
                name: na,
                version: va,
                args: aa,
                ..
            },
            TypeExpr::Named {
                name: nb,
                version: vb,
                args: ab,
                ..
            },
        ) => {
            let same_name = if na == nb {
                true
            } else if aa.is_empty() && ab.is_empty() && va.is_none() && vb.is_none() {
                matches!(
                    (ScalarKind::from_name(na), ScalarKind::from_name(nb)),
                    (Some(ka), Some(kb)) if ka == kb
                )
            } else {
                false
            };
            same_name
                && va == vb
                && aa.len() == ab.len()
                && aa.iter().zip(ab.iter()).all(|(x, y)| types_equal_exact(x, y))
        }
        (TypeExpr::Tuple(aa, _), TypeExpr::Tuple(ab, _)) => {
            aa.len() == ab.len() && aa.iter().zip(ab.iter()).all(|(x, y)| types_equal_exact(x, y))
        }
        (
            TypeExpr::Array {
                elem: ea, len: la, ..
            },
            TypeExpr::Array {
                elem: eb, len: lb, ..
            },
        ) => la == lb && types_equal_exact(ea, eb),
        (
            TypeExpr::Dyn {
                interface: ia,
                args: aa,
                ..
            },
            TypeExpr::Dyn {
                interface: ib,
                args: ab,
                ..
            },
        ) => {
            ia == ib
                && aa.len() == ab.len()
                && aa.iter().zip(ab.iter()).all(|(x, y)| types_equal_exact(x, y))
        }
        (
            TypeExpr::Fn {
                params: pa,
                ret: ra,
                ..
            },
            TypeExpr::Fn {
                params: pb,
                ret: rb,
                ..
            },
        ) => {
            pa.len() == pb.len()
                && pa.iter().zip(pb.iter()).all(|(x, y)| types_equal_exact(x, y))
                && match (ra, rb) {
                    (Some(x), Some(y)) => types_equal_exact(x, y),
                    (None, None) => true,
                    _ => false,
                }
        }
        _ => false,
    }
}

fn expect_record_type(
    ty: &TypeExpr,
    rec_name: &str,
    expected_ver: Option<&str>,
    role: &str,
) -> Result<(), String> {
    let TypeExpr::Named {
        name,
        version,
        args,
        ..
    } = ty
    else {
        return Err(format!(
            "{role}: expected record type `{rec_name}`, found `{}`",
            ty.display_name()
        ));
    };
    if !args.is_empty() || name != rec_name {
        return Err(format!(
            "{role}: expected record type `{rec_name}`, found `{}`",
            ty.display_name()
        ));
    }
    if let (Some(found_ver), Some(want_ver)) = (version.as_deref(), expected_ver) {
        if found_ver != want_ver {
            return Err(format!(
                "{role}: expected `{rec_name}@{want_ver}`, found `{rec_name}@{found_ver}`"
            ));
        }
    }
    Ok(())
}

fn extract_up_return_types<'a>(
    ret_ty: &'a TypeExpr,
    rec2_name: &str,
    v2_ver: Option<&str>,
    role: &str,
) -> Result<Option<&'a TypeExpr>, String> {
    if let TypeExpr::Tuple(elems, _) = ret_ty {
        if elems.len() != 2 {
            return Err(format!(
                "{role}: expected `{rec2_name}` or `({rec2_name}, Archive)`, found `{}`",
                ret_ty.display_name()
            ));
        }
        expect_record_type(&elems[0], rec2_name, v2_ver, role)?;
        Ok(Some(&elems[1]))
    } else {
        expect_record_type(ret_ty, rec2_name, v2_ver, role)?;
        Ok(None)
    }
}

#[derive(Debug, Clone)]
struct ResolvedRetainedField {
    /// Display path (e.g. `"note"`, `"line.note"`, `"pair.2"`).
    display_path: String,
    /// Field/tuple-index segments on V2 record (e.g. `["line", "note"]`, `["pair", "2"]`).
    segments: Vec<String>,
    /// Stable slot path (e.g. `["slot#1", "slot#2"]`, `["slot#1", ".2"]`).
    slot_path: Vec<String>,
    /// Declared V2 type of the leaf field/element.
    ty: TypeExpr,
    /// Optional leaf field predicate (`f.predicate`).
    predicate: Option<Expr>,
}

#[derive(Debug, Clone)]
struct AddedV2Path {
    display_path: String,
    slot_path: Vec<String>,
    /// True when the path traverses only records/tuples (so `retain(...)` is directly valid);
    /// false when it crosses a conditional `Option`/`Result`/`Enum` variant.
    direct_retainable: bool,
}

#[derive(Debug, Clone)]
struct ResolvedPathTarget {
    slot_path: Vec<String>,
    /// Leaf type when the path ends at a field/element/payload, or `None` when it names a whole enum variant.
    ty: Option<TypeExpr>,
    predicate: Option<Expr>,
    /// True when the path traverses only records/tuples (no conditional `Option`/`Result`/`Enum` variant).
    direct_retainable: bool,
}

#[derive(Debug, Clone, Default)]
struct ResolvedFieldPolicies {
    /// Stable slot paths of V1 explicitly allowed to lose data during upgrade/round-trip/reup.
    v1_allowed_loss_slot_paths: BTreeSet<Vec<String>>,
    /// Stable slot paths of V2 explicitly allowed to be dropped during downgrade.
    v2_allowed_loss_slot_paths: BTreeSet<Vec<String>>,
    /// Stable slot paths of V2 explicitly retained across rollback/reup.
    v2_retained_slot_paths: BTreeSet<Vec<String>>,
    /// Retained V2 fields (top-level or nested) whose V2 slot path is not also `allow_loss`.
    v2_retained_fields: Vec<ResolvedRetainedField>,
}

fn slot_path_covered(slot_path: &[String], allowed: &BTreeSet<Vec<String>>) -> bool {
    for len in 1..=slot_path.len() {
        if allowed.contains(&slot_path[..len]) {
            return true;
        }
    }
    false
}

/// Validates a dotted/indexed policy path against a record schema, supporting:
/// - Record fields (`.field`),
/// - Tuple elements (`.0`, `.1`, ...),
/// - `Option` payload (`.Some`),
/// - `Result` payloads (`.Ok`, `.Err`),
/// - User `Enum` variants (`.Variant`) and their payload fields (`.Variant.field` or `.Variant.0`).
fn resolve_record_path(
    rec: &RecordDecl,
    defs: TypeDefs<'_>,
    segments: &[String],
) -> Result<ResolvedPathTarget, String> {
    if segments.is_empty() {
        return Err("empty field path in evolution policy".into());
    }
    let mut seen_slots = BTreeSet::new();
    let mut first_field: Option<&FieldDecl> = None;
    for f in &rec.fields {
        let slot = field_identity_key(f);
        if !seen_slots.insert(slot) {
            return Err(format!(
                "record `{}` has duplicate field identity slot",
                rec.name
            ));
        }
        if f.name == segments[0] {
            first_field = Some(f);
        }
    }
    let Some(first) = first_field else {
        return Err(format!(
            "unknown field `{}` on record `{}`",
            segments[0], rec.name
        ));
    };
    let mut slot_path = vec![field_identity_key(first)];
    let mut cur_ty = first.ty.clone();
    let mut cur_pred = first.predicate.clone();
    let mut direct_retainable = true;

    let mut idx = 1usize;
    while idx < segments.len() {
        let seg = &segments[idx];
        let base = resolve_alias_base(&cur_ty, defs.aliases)?;
        match base {
            TypeExpr::Named { name, args, .. } if name == "Option" && args.len() == 1 => {
                if seg == "None" {
                    slot_path.push("None".into());
                    direct_retainable = false;
                    idx += 1;
                    if idx < segments.len() {
                        return Err(format!(
                            "cannot traverse `.{}` inside zero-payload variant `Option.None`",
                            segments[idx]
                        ));
                    }
                    return Ok(ResolvedPathTarget {
                        slot_path,
                        ty: None,
                        predicate: None,
                        direct_retainable,
                    });
                }
                if seg != "Some" {
                    return Err(format!(
                        "cannot traverse `.{seg}` on `Option` type `{}` (expected `.Some` or `.None`)",
                        cur_ty.display_name()
                    ));
                }
                slot_path.push("Some".into());
                cur_ty = args[0].clone();
                cur_pred = None;
                direct_retainable = false;
                idx += 1;
            }
            TypeExpr::Named { name, args, .. } if name == "Result" && args.len() == 2 => {
                if seg == "Ok" {
                    slot_path.push("Ok".into());
                    cur_ty = args[0].clone();
                } else if seg == "Err" {
                    slot_path.push("Err".into());
                    cur_ty = args[1].clone();
                } else {
                    return Err(format!(
                        "cannot traverse `.{seg}` on `Result` type `{}` (expected `.Ok` or `.Err`)",
                        cur_ty.display_name()
                    ));
                }
                cur_pred = None;
                direct_retainable = false;
                idx += 1;
            }
            TypeExpr::Named { name, args, .. } if args.is_empty() => {
                if let Some(sub_rec) = defs.records.get(name) {
                    let mut sub_slots = BTreeSet::new();
                    let mut next_field: Option<&FieldDecl> = None;
                    for sf in &sub_rec.fields {
                        let s = field_identity_key(sf);
                        if !sub_slots.insert(s) {
                            return Err(format!(
                                "nested record `{}` has duplicate field identity slot",
                                sub_rec.name
                            ));
                        }
                        if sf.name == *seg {
                            next_field = Some(sf);
                        }
                    }
                    let Some(nf) = next_field else {
                        return Err(format!(
                            "nested record `{}` has no field `{seg}`",
                            sub_rec.name
                        ));
                    };
                    slot_path.push(field_identity_key(nf));
                    cur_ty = nf.ty.clone();
                    cur_pred = nf.predicate.clone();
                    idx += 1;
                } else if let Some(ed) = defs.enums.get(name) {
                    let Some(vdecl) = ed.variants.iter().find(|v| v.name == *seg) else {
                        return Err(format!("enum `{}` has no variant `{seg}`", ed.name));
                    };
                    slot_path.push(vdecl.name.clone());
                    direct_retainable = false;
                    idx += 1;
                    if idx == segments.len() {
                        // Policy targets this whole enum variant (e.g. `allow_loss(n.mode.Config)`).
                        return Ok(ResolvedPathTarget {
                            slot_path,
                            ty: None,
                            predicate: None,
                            direct_retainable: false,
                        });
                    }
                    let fseg = &segments[idx];
                    let matched_pf = vdecl.fields.iter().find(|pf| pf.name == *fseg).or_else(|| {
                        fseg.parse::<usize>()
                            .ok()
                            .and_then(|pos| vdecl.fields.get(pos))
                    });
                    let Some(pf) = matched_pf else {
                        return Err(format!(
                            "enum variant `{}.{}` has no payload field `{fseg}`",
                            ed.name, vdecl.name
                        ));
                    };
                    slot_path.push(field_identity_key(pf));
                    cur_ty = pf.ty.clone();
                    cur_pred = pf.predicate.clone();
                    idx += 1;
                } else {
                    return Err(format!(
                        "cannot traverse `.{seg}` on non-composite type `{}`",
                        cur_ty.display_name()
                    ));
                }
            }
            TypeExpr::Tuple(elems, _) => {
                let t_idx: usize = seg.parse().map_err(|_| {
                    format!(
                        "invalid tuple index `.{seg}` on tuple type `{}`",
                        cur_ty.display_name()
                    )
                })?;
                let Some(et) = elems.get(t_idx) else {
                    return Err(format!(
                        "tuple index `.{t_idx}` out of bounds for `{}`",
                        cur_ty.display_name()
                    ));
                };
                slot_path.push(format!(".{t_idx}"));
                cur_ty = et.clone();
                cur_pred = None;
                idx += 1;
            }
            _ => {
                return Err(format!(
                    "cannot traverse `.{seg}` on type `{}`",
                    cur_ty.display_name()
                ));
            }
        }
    }

    Ok(ResolvedPathTarget {
        slot_path,
        ty: Some(cur_ty),
        predicate: cur_pred,
        direct_retainable,
    })
}

/// Checks whether a resolved stable slot path exists in `rec` under `defs`
/// (supporting nested records, tuples, `Option.Some`, `Result.Ok/Err`, and `Enum.Variant(.field)`).
fn slot_path_exists_in_record(
    rec: &RecordDecl,
    defs: TypeDefs<'_>,
    slot_path: &[String],
) -> bool {
    let Some(first_slot) = slot_path.first() else {
        return false;
    };
    let f_map = index_fields_by_identity(rec);
    let Some(first) = f_map.get(first_slot) else {
        return false;
    };
    let mut cur_ty = first.ty.clone();
    let mut idx = 1usize;
    while idx < slot_path.len() {
        let seg = &slot_path[idx];
        let Ok(base) = resolve_alias_base(&cur_ty, defs.aliases) else {
            return false;
        };
        match base {
            TypeExpr::Named { name, args, .. } if name == "Option" && args.len() == 1 => {
                if seg == "None" {
                    return idx + 1 == slot_path.len();
                }
                if seg != "Some" {
                    return false;
                }
                cur_ty = args[0].clone();
                idx += 1;
            }
            TypeExpr::Named { name, args, .. } if name == "Result" && args.len() == 2 => {
                if seg == "Ok" {
                    cur_ty = args[0].clone();
                } else if seg == "Err" {
                    cur_ty = args[1].clone();
                } else {
                    return false;
                }
                idx += 1;
            }
            TypeExpr::Named { name, args, .. } if args.is_empty() => {
                if let Some(sub_rec) = defs.records.get(name) {
                    let sub_map = index_fields_by_identity(sub_rec);
                    let Some(sub_f) = sub_map.get(seg) else {
                        return false;
                    };
                    cur_ty = sub_f.ty.clone();
                    idx += 1;
                } else if let Some(ed) = defs.enums.get(name) {
                    let Some(vdecl) = ed.variants.iter().find(|v| v.name == *seg) else {
                        return false;
                    };
                    idx += 1;
                    if idx == slot_path.len() {
                        return true;
                    }
                    let fseg = &slot_path[idx];
                    let Some(pf) = vdecl.fields.iter().find(|pf| field_identity_key(pf) == *fseg)
                    else {
                        return false;
                    };
                    cur_ty = pf.ty.clone();
                    idx += 1;
                } else {
                    return false;
                }
            }
            TypeExpr::Tuple(elems, _) => {
                let Some(idx_str) = seg.strip_prefix('.') else {
                    return false;
                };
                let Ok(t_idx) = idx_str.parse::<usize>() else {
                    return false;
                };
                let Some(et) = elems.get(t_idx) else {
                    return false;
                };
                cur_ty = et.clone();
                idx += 1;
            }
            _ => return false,
        }
    }
    true
}

/// Recursively collects ALL V2-only newly added fields/elements/variants across the entity's
/// schema tree (top-level fields, nested records even when renamed, expanded tuples,
/// `Option`/`Result` payloads, newly added enum variants, and enum variant payload fields)
/// so Law 3a never lets downgrade silently drop nested V2 data.
fn collect_added_v2_paths(
    rec1: &RecordDecl,
    v1_defs: TypeDefs<'_>,
    rec2: &RecordDecl,
    v2_defs: TypeDefs<'_>,
) -> Vec<AddedV2Path> {
    let f1_map = index_fields_by_identity(rec1);
    let f2_map = index_fields_by_identity(rec2);
    let mut out = Vec::new();
    let mut visiting = BTreeSet::new();
    for (slot, f2) in &f2_map {
        if let Some(f1) = f1_map.get(slot) {
            collect_added_type_paths(
                &f1.ty,
                v1_defs,
                &f2.ty,
                v2_defs,
                &f2.name,
                &[slot.clone()],
                true,
                &mut out,
                &mut visiting,
            );
        } else {
            out.push(AddedV2Path {
                display_path: f2.name.clone(),
                slot_path: vec![slot.clone()],
                direct_retainable: true,
            });
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn collect_added_type_paths(
    ty1: &TypeExpr,
    v1_defs: TypeDefs<'_>,
    ty2: &TypeExpr,
    v2_defs: TypeDefs<'_>,
    display_prefix: &str,
    slot_prefix: &[String],
    direct_retainable: bool,
    out: &mut Vec<AddedV2Path>,
    visiting: &mut BTreeSet<(String, String)>,
) {
    let Ok(b1) = resolve_alias_base(ty1, v1_defs.aliases) else {
        return;
    };
    let Ok(b2) = resolve_alias_base(ty2, v2_defs.aliases) else {
        return;
    };
    match (b1, b2) {
        (TypeExpr::Tuple(a, _), TypeExpr::Tuple(b, _)) => {
            let shared = a.len().min(b.len());
            for idx in 0..shared {
                let mut sp = slot_prefix.to_vec();
                sp.push(format!(".{idx}"));
                collect_added_type_paths(
                    &a[idx],
                    v1_defs,
                    &b[idx],
                    v2_defs,
                    &format!("{display_prefix}.{idx}"),
                    &sp,
                    direct_retainable,
                    out,
                    visiting,
                );
            }
            for idx in shared..b.len() {
                let mut sp = slot_prefix.to_vec();
                sp.push(format!(".{idx}"));
                out.push(AddedV2Path {
                    display_path: format!("{display_prefix}.{idx}"),
                    slot_path: sp,
                    direct_retainable,
                });
            }
        }
        (
            TypeExpr::Named {
                name: n1, args: a1, ..
            },
            TypeExpr::Named {
                name: n2, args: a2, ..
            },
        ) => {
            if n1 == "Option" && n2 == "Option" && a1.len() == 1 && a2.len() == 1 {
                let mut sp = slot_prefix.to_vec();
                sp.push("Some".into());
                collect_added_type_paths(
                    &a1[0],
                    v1_defs,
                    &a2[0],
                    v2_defs,
                    &format!("{display_prefix}.Some"),
                    &sp,
                    false,
                    out,
                    visiting,
                );
                return;
            }
            if n1 == "Result" && n2 == "Result" && a1.len() == 2 && a2.len() == 2 {
                let mut sp_ok = slot_prefix.to_vec();
                sp_ok.push("Ok".into());
                collect_added_type_paths(
                    &a1[0],
                    v1_defs,
                    &a2[0],
                    v2_defs,
                    &format!("{display_prefix}.Ok"),
                    &sp_ok,
                    false,
                    out,
                    visiting,
                );
                let mut sp_err = slot_prefix.to_vec();
                sp_err.push("Err".into());
                collect_added_type_paths(
                    &a1[1],
                    v1_defs,
                    &a2[1],
                    v2_defs,
                    &format!("{display_prefix}.Err"),
                    &sp_err,
                    false,
                    out,
                    visiting,
                );
                return;
            }
            if !a1.is_empty() || !a2.is_empty() {
                return;
            }
            let key = (n1.clone(), n2.clone());
            if !visiting.insert(key.clone()) {
                return;
            }
            if let (Some(r1), Some(r2)) = (v1_defs.records.get(n1), v2_defs.records.get(n2)) {
                let f1_sub = index_fields_by_identity(r1);
                let f2_sub = index_fields_by_identity(r2);
                for (sub_slot, sub_f2) in &f2_sub {
                    let mut sp = slot_prefix.to_vec();
                    sp.push(sub_slot.clone());
                    let dp = format!("{display_prefix}.{}", sub_f2.name);
                    if let Some(sub_f1) = f1_sub.get(sub_slot) {
                        collect_added_type_paths(
                            &sub_f1.ty,
                            v1_defs,
                            &sub_f2.ty,
                            v2_defs,
                            &dp,
                            &sp,
                            direct_retainable,
                            out,
                            visiting,
                        );
                    } else {
                        out.push(AddedV2Path {
                            display_path: dp,
                            slot_path: sp,
                            direct_retainable,
                        });
                    }
                }
            } else if let (Some(e1), Some(e2)) = (v1_defs.enums.get(n1), v2_defs.enums.get(n2)) {
                let v1_map: BTreeMap<&str, _> =
                    e1.variants.iter().map(|v| (v.name.as_str(), v)).collect();
                for v2 in &e2.variants {
                    if let Some(v1) = v1_map.get(v2.name.as_str()) {
                        let vf1_map: BTreeMap<String, &FieldDecl> = v1
                            .fields
                            .iter()
                            .map(|f| (field_identity_key(f), f))
                            .collect();
                        for pf2 in &v2.fields {
                            let sub_slot = field_identity_key(pf2);
                            let mut sp = slot_prefix.to_vec();
                            sp.push(v2.name.clone());
                            sp.push(sub_slot.clone());
                            let dp = format!("{display_prefix}.{}.{}", v2.name, pf2.name);
                            if let Some(pf1) = vf1_map.get(&sub_slot) {
                                collect_added_type_paths(
                                    &pf1.ty, v1_defs, &pf2.ty, v2_defs, &dp, &sp, false, out,
                                    visiting,
                                );
                            } else {
                                out.push(AddedV2Path {
                                    display_path: dp,
                                    slot_path: sp,
                                    direct_retainable: false,
                                });
                            }
                        }
                    } else {
                        // V2 added a brand-new enum variant (e.g. `Mode.Config(Int)`):
                        // require explicit `allow_loss(mode.Config)` so downgrade cannot silently drop it!
                        let mut sp = slot_prefix.to_vec();
                        sp.push(v2.name.clone());
                        out.push(AddedV2Path {
                            display_path: format!("{display_prefix}.{}", v2.name),
                            slot_path: sp,
                            direct_retainable: false,
                        });
                    }
                }
            }
            visiting.remove(&key);
        }
        _ => {}
    }
}

/// Binds `retain(...)` and `allow_loss(...)` clauses to their target schema version and stable
/// field identity slot path so a V2 field's loss permission never accidentally exempts a different
/// V1 slot that happens to share the same field name, and nested V2 fields are tracked accurately.
#[allow(clippy::too_many_arguments)]
fn resolve_field_policies(
    rec1: &RecordDecl,
    rec2: &RecordDecl,
    v1_defs: TypeDefs<'_>,
    v2_defs: TypeDefs<'_>,
    up_fn: &FnDecl,
    down_fn: Option<&FnDecl>,
    retain_fields: &[String],
    allow_loss_fields: &[String],
    retain_policies: Option<&[EvolutionFieldPolicy]>,
    allow_loss_policies: Option<&[EvolutionFieldPolicy]>,
) -> Result<ResolvedFieldPolicies, String> {
    // Reject duplicate identity slots up front on both schemas.
    let mut v1_slots: BTreeSet<String> = BTreeSet::new();
    for f in &rec1.fields {
        let slot = field_identity_key(f);
        if !v1_slots.insert(slot.clone()) {
            return Err(format!(
                "V1 record `{}` has duplicate field identity slot `{slot}`",
                rec1.name
            ));
        }
    }
    let mut v2_slots: BTreeSet<String> = BTreeSet::new();
    for f in &rec2.fields {
        let slot = field_identity_key(f);
        if !v2_slots.insert(slot.clone()) {
            return Err(format!(
                "V2 record `{}` has duplicate field identity slot `{slot}`",
                rec2.name
            ));
        }
    }

    let policy_segments = |p: &EvolutionFieldPolicy| -> Vec<String> {
        if !p.path.is_empty() {
            p.path.clone()
        } else {
            p.field.split('.').map(str::to_string).collect()
        }
    };

    let mut out = ResolvedFieldPolicies::default();
    let mut raw_retained: Vec<ResolvedRetainedField> = Vec::new();

    if let Some(r_pols) = retain_policies {
        for p in r_pols {
            if p.method != "down" {
                return Err(format!(
                    "`retain({})` must be declared on `down`, not `{}`",
                    p.field, p.method
                ));
            }
            let Some(down) = down_fn else {
                return Err(format!("`retain({})` requires a `down` function", p.field));
            };
            if let Some(recv) = &p.receiver {
                let expected = down
                    .params
                    .first()
                    .map(|param| param.name.as_str())
                    .unwrap_or("");
                if recv != expected {
                    return Err(format!(
                        "`retain({recv}.{})` receiver `{recv}` does not match `down` V2 parameter `{expected}`",
                        p.field
                    ));
                }
            }
            let segs = policy_segments(p);
            let target = resolve_record_path(rec2, v2_defs, &segs)?;
            if !target.direct_retainable || target.ty.is_none() {
                return Err(format!(
                    "`retain({})` cannot retain a conditional variant path directly; use `allow_loss({})` or retain the enclosing field",
                    p.field, p.field
                ));
            }
            out.v2_retained_slot_paths.insert(target.slot_path.clone());
            raw_retained.push(ResolvedRetainedField {
                display_path: segs.join("."),
                segments: segs,
                slot_path: target.slot_path,
                ty: target.ty.unwrap(),
                predicate: target.predicate,
            });
        }
    } else {
        for rf in retain_fields {
            let segs: Vec<String> = rf.split('.').map(str::to_string).collect();
            let target = resolve_record_path(rec2, v2_defs, &segs)?;
            if !target.direct_retainable || target.ty.is_none() {
                return Err(format!(
                    "`retain({rf})` cannot retain a conditional variant path directly; use `allow_loss({rf})` or retain the enclosing field"
                ));
            }
            out.v2_retained_slot_paths.insert(target.slot_path.clone());
            raw_retained.push(ResolvedRetainedField {
                display_path: segs.join("."),
                segments: segs,
                slot_path: target.slot_path,
                ty: target.ty.unwrap(),
                predicate: target.predicate,
            });
        }
    }

    if let Some(l_pols) = allow_loss_policies {
        for p in l_pols {
            let segs = policy_segments(p);
            match p.method.as_str() {
                "down" => {
                    let Some(down) = down_fn else {
                        return Err(format!(
                            "`allow_loss({})` requires a `down` function",
                            p.field
                        ));
                    };
                    if let Some(recv) = &p.receiver {
                        let expected = down
                            .params
                            .first()
                            .map(|param| param.name.as_str())
                            .unwrap_or("");
                        if recv != expected {
                            return Err(format!(
                                "`allow_loss({recv}.{})` receiver `{recv}` does not match `down` V2 parameter `{expected}`",
                                p.field
                            ));
                        }
                    }
                    let target = resolve_record_path(rec2, v2_defs, &segs)?;
                    out.v2_allowed_loss_slot_paths
                        .insert(target.slot_path.clone());
                    // Only exempt a V1 field/path if the EXACT SAME stable slot path exists in V1!
                    if slot_path_exists_in_record(rec1, v1_defs, &target.slot_path) {
                        out.v1_allowed_loss_slot_paths.insert(target.slot_path);
                    }
                }
                "up" => {
                    if let Some(recv) = &p.receiver {
                        let expected = up_fn
                            .params
                            .first()
                            .map(|param| param.name.as_str())
                            .unwrap_or("");
                        if recv != expected {
                            return Err(format!(
                                "`allow_loss({recv}.{})` receiver `{recv}` does not match `up` V1 parameter `{expected}`",
                                p.field
                            ));
                        }
                    }
                    let target = resolve_record_path(rec1, v1_defs, &segs)?;
                    out.v1_allowed_loss_slot_paths.insert(target.slot_path);
                }
                other => {
                    return Err(format!(
                        "`allow_loss({})` is only valid on `up` or `down`, not `{other}`",
                        p.field
                    ));
                }
            }
        }
    } else {
        for lf in allow_loss_fields {
            let segs: Vec<String> = lf.split('.').map(str::to_string).collect();
            if let Ok(target) = resolve_record_path(rec2, v2_defs, &segs) {
                out.v2_allowed_loss_slot_paths
                    .insert(target.slot_path.clone());
                if slot_path_exists_in_record(rec1, v1_defs, &target.slot_path) {
                    out.v1_allowed_loss_slot_paths.insert(target.slot_path);
                }
            } else if let Ok(target) = resolve_record_path(rec1, v1_defs, &segs) {
                out.v1_allowed_loss_slot_paths.insert(target.slot_path);
            } else {
                return Err(format!(
                    "`allow_loss({})` references unknown field on `{}`/`{}`",
                    lf, rec1.name, rec2.name
                ));
            }
        }
    }

    let mut seen_retained = BTreeSet::new();
    for rf in raw_retained {
        if !slot_path_covered(&rf.slot_path, &out.v2_allowed_loss_slot_paths)
            && seen_retained.insert(rf.slot_path.clone())
        {
            out.v2_retained_fields.push(rf);
        }
    }

    Ok(out)
}

#[derive(Debug, Clone)]
struct ReupParamPlan {
    /// Maps each non-allow_loss retained V2 field display path -> parameter index in `reup.params` (>= 1).
    retained_param_index: BTreeMap<String, usize>,
    /// Optional parameter index in `reup.params` (>= 1) for the previous archive input.
    prev_arch_param_index: Option<usize>,
}

struct ValidatedLensSig<'a> {
    archive_ty: Option<&'a TypeExpr>,
    reup_plan: Option<ReupParamPlan>,
}

/// Canonical two-pass resolver for `reup` parameters, shared identically by signature
/// validation and Law 3b verification so both stages always agree on parameter roles.
fn resolve_reup_params(
    reup: &FnDecl,
    rec2: &RecordDecl,
    archive_ty: Option<&TypeExpr>,
    policies: &ResolvedFieldPolicies,
) -> Result<ReupParamPlan, String> {
    let mut remaining_retained: Vec<&ResolvedRetainedField> =
        policies.v2_retained_fields.iter().collect();
    let mut retained_param_index: BTreeMap<String, usize> = BTreeMap::new();
    let mut assigned_params: BTreeSet<usize> = BTreeSet::new();

    let name_matches = |pname: &str, rf: &ResolvedRetainedField| -> bool {
        let flat = rf.display_path.replace('.', "_");
        if pname == rf.display_path
            || pname == format!("retained_{}", rf.display_path)
            || pname == flat
            || pname == format!("retained_{flat}")
        {
            return true;
        }
        if let Some(leaf) = rf.segments.last() {
            if pname == leaf || pname == format!("retained_{leaf}") {
                return true;
            }
        }
        false
    };

    // Pass 1: Bind explicit name matches (`<field>`, `retained_<field>`, `<parent>_<field>`,
    // or unique leaf name) first so they always take precedence over type-based matching.
    for (idx, p) in reup.params.iter().enumerate().skip(1) {
        let matched: Vec<usize> = remaining_retained
            .iter()
            .enumerate()
            .filter(|(_, rf)| name_matches(&p.name, rf))
            .map(|(pos, _)| pos)
            .collect();
        if matched.len() > 1 {
            return Err(format!(
                "reup (`{}`) retained parameter `{}` matches multiple retained fields; disambiguate its name",
                reup.name, p.name
            ));
        }
        if let Some(&pos) = matched.first() {
            let rf = remaining_retained[pos];
            if !types_equal_exact(&rf.ty, &p.ty) {
                return Err(format!(
                    "reup (`{}`) retained parameter `{}`: type `{}` does not match `{}.{}` (`{}`)",
                    reup.name,
                    p.name,
                    p.ty.display_name(),
                    rec2.name,
                    rf.display_path,
                    rf.ty.display_name()
                ));
            }
            retained_param_index.insert(rf.display_path.clone(), idx);
            assigned_params.insert(idx);
            remaining_retained.remove(pos);
        }
    }

    // Pass 2: Resolve remaining parameters against `prev_arch` and any unnamed retained fields.
    // If an unnamed parameter matches BOTH `prev_arch` and an unassigned retained field, reject
    // as ambiguous rather than guessing.
    let mut prev_arch_param_index: Option<usize> = None;
    for (idx, p) in reup.params.iter().enumerate().skip(1) {
        if assigned_params.contains(&idx) {
            continue;
        }
        let matches_arch = prev_arch_param_index.is_none()
            && archive_ty.is_some_and(|at| types_equal_exact(&p.ty, at));
        let matching_retained: Vec<usize> = remaining_retained
            .iter()
            .enumerate()
            .filter(|(_, rf)| types_equal_exact(&rf.ty, &p.ty))
            .map(|(pos, _)| pos)
            .collect();

        if matches_arch && !matching_retained.is_empty() {
            let rf = remaining_retained[matching_retained[0]];
            return Err(format!(
                "reup (`{}`) parameter `{}` is ambiguous between previous archive and retained field `{}`; name retained inputs `retained_<field>`",
                reup.name, p.name, rf.display_path
            ));
        }
        if matches_arch {
            prev_arch_param_index = Some(idx);
            assigned_params.insert(idx);
        } else if matching_retained.len() > 1 {
            return Err(format!(
                "reup (`{}`) parameter `{}` is ambiguous; name it `retained_<field>`",
                reup.name, p.name
            ));
        } else if matching_retained.len() == 1 {
            let pos = matching_retained[0];
            let rf = remaining_retained.remove(pos);
            retained_param_index.insert(rf.display_path.clone(), idx);
            assigned_params.insert(idx);
        } else {
            return Err(format!(
                "reup (`{}`) unexpected parameter `{}` of type `{}`",
                reup.name,
                p.name,
                p.ty.display_name()
            ));
        }
    }

    if let Some(missing) = remaining_retained.first() {
        return Err(format!(
            "reup (`{}`): missing retained input parameter for `{}`",
            reup.name, missing.display_path
        ));
    }

    Ok(ReupParamPlan {
        retained_param_index,
        prev_arch_param_index,
    })
}

#[allow(clippy::too_many_arguments)]
fn validate_lens_signatures<'a>(
    rec1: &RecordDecl,
    rec2: &RecordDecl,
    v1_ver: Option<&str>,
    v2_ver: Option<&str>,
    up_fn: &'a FnDecl,
    down_fn: &FnDecl,
    reup_fn: Option<&FnDecl>,
    policies: &ResolvedFieldPolicies,
) -> Result<ValidatedLensSig<'a>, String> {
    for (label, f) in [("up", up_fn), ("down", down_fn)] {
        if !f.type_params.is_empty() || f.is_async {
            return Err(format!(
                "{label} (`{}`): generic or async migration functions are unsupported",
                f.name
            ));
        }
        if f.params.iter().any(|p| p.is_inout) {
            return Err(format!(
                "{label} (`{}`): `inout` parameters are unsupported",
                f.name
            ));
        }
    }

    if up_fn.params.len() != 1 {
        return Err(format!(
            "up (`{}`): expected 1 parameter of type `{}`, found {}",
            up_fn.name,
            rec1.name,
            up_fn.params.len()
        ));
    }
    expect_record_type(
        &up_fn.params[0].ty,
        &rec1.name,
        v1_ver,
        &format!("up (`{}`) parameter `{}`", up_fn.name, up_fn.params[0].name),
    )?;
    let up_ret = up_fn
        .ret_ty
        .as_ref()
        .ok_or_else(|| format!("up (`{}`): missing return type", up_fn.name))?;
    let archive_ty = extract_up_return_types(
        up_ret,
        &rec2.name,
        v2_ver,
        &format!("up (`{}`) return type", up_fn.name),
    )?;

    let expected_down_arity = if archive_ty.is_some() { 2 } else { 1 };
    if down_fn.params.len() != expected_down_arity {
        return Err(format!(
            "down (`{}`): expected {} parameter(s), found {}",
            down_fn.name,
            expected_down_arity,
            down_fn.params.len()
        ));
    }
    expect_record_type(
        &down_fn.params[0].ty,
        &rec2.name,
        v2_ver,
        &format!(
            "down (`{}`) parameter `{}`",
            down_fn.name, down_fn.params[0].name
        ),
    )?;
    if let Some(arch_ty) = archive_ty {
        if !types_equal_exact(&down_fn.params[1].ty, arch_ty) {
            return Err(format!(
                "down (`{}`) archive parameter `{}`: expected `{}`, found `{}`",
                down_fn.name,
                down_fn.params[1].name,
                arch_ty.display_name(),
                down_fn.params[1].ty.display_name()
            ));
        }
    }
    let down_ret = down_fn
        .ret_ty
        .as_ref()
        .ok_or_else(|| format!("down (`{}`): missing return type", down_fn.name))?;
    expect_record_type(
        down_ret,
        &rec1.name,
        v1_ver,
        &format!("down (`{}`) return type", down_fn.name),
    )?;

    let mut reup_plan = None;
    if let Some(reup) = reup_fn {
        if !reup.type_params.is_empty() || reup.is_async {
            return Err(format!(
                "reup (`{}`): generic or async migration functions are unsupported",
                reup.name
            ));
        }
        if reup.params.iter().any(|p| p.is_inout) {
            return Err(format!(
                "reup (`{}`): `inout` parameters are unsupported",
                reup.name
            ));
        }
        if reup.params.is_empty() {
            return Err(format!(
                "reup (`{}`): expected first parameter of type `{}`",
                reup.name, rec1.name
            ));
        }
        expect_record_type(
            &reup.params[0].ty,
            &rec1.name,
            v1_ver,
            &format!("reup (`{}`) parameter `{}`", reup.name, reup.params[0].name),
        )?;
        let reup_ret = reup
            .ret_ty
            .as_ref()
            .ok_or_else(|| format!("reup (`{}`): missing return type", reup.name))?;
        let reup_arch_ty = extract_up_return_types(
            reup_ret,
            &rec2.name,
            v2_ver,
            &format!("reup (`{}`) return type", reup.name),
        )?;
        match (archive_ty, reup_arch_ty) {
            (Some(a), Some(b)) if types_equal_exact(a, b) => {}
            (None, None) => {}
            _ => {
                return Err(format!(
                    "reup (`{}`) archive return type does not match up (`{}`)",
                    reup.name, up_fn.name
                ));
            }
        }
        reup_plan = Some(resolve_reup_params(
            reup,
            rec2,
            archive_ty,
            policies,
        )?);
    }

    Ok(ValidatedLensSig {
        archive_ty,
        reup_plan,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScalarSort {
    Int(ScalarKind),
    Text,
    Bool,
}

impl ScalarSort {
    fn to_smt(self) -> SmtSort {
        match self {
            ScalarSort::Int(_) | ScalarSort::Text => SmtSort::Int,
            ScalarSort::Bool => SmtSort::Bool,
        }
    }
}

fn field_scalar_sort(
    ty: &TypeExpr,
    aliases: &BTreeMap<String, TypeAliasDecl>,
) -> Result<ScalarSort, String> {
    let base = resolve_alias_base(ty, aliases)?;
    let TypeExpr::Named { name, args, .. } = base else {
        return Err(format!(
            "unmodeled scalar type `{}` in evolution verifier",
            ty.display_name()
        ));
    };
    if !args.is_empty() {
        return Err(format!(
            "unmodeled generic scalar type `{}` in evolution verifier",
            ty.display_name()
        ));
    }
    if name == "Bool" {
        Ok(ScalarSort::Bool)
    } else if let Some(k) = ScalarKind::from_name(name).filter(|k| k.is_int()) {
        Ok(ScalarSort::Int(k))
    } else if name == "Text" {
        Ok(ScalarSort::Text)
    } else if ScalarKind::from_name(name).is_some_and(|k| k.is_float()) {
        Err(format!(
            "floating-point field type `{}` is not yet supported in evolution lens SMT",
            name
        ))
    } else {
        Err(format!(
            "unmodeled type `{}` in evolution verifier",
            ty.display_name()
        ))
    }
}

fn resolve_alias_base<'a>(
    ty: &'a TypeExpr,
    aliases: &'a BTreeMap<String, TypeAliasDecl>,
) -> Result<&'a TypeExpr, String> {
    let mut cur = ty;
    let mut seen = BTreeSet::new();
    while let TypeExpr::Named { name, args, .. } = cur {
        if let Some(ta) = aliases.get(name) {
            if !args.is_empty() {
                return Err(format!(
                    "generic type alias `{}` is not supported in evolution verifier",
                    cur.display_name()
                ));
            }
            if !seen.insert(name.as_str()) {
                return Err(format!("recursive type alias `{}`", name));
            }
            cur = &ta.base;
        } else {
            break;
        }
    }
    Ok(cur)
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
    matches!(ty, TypeExpr::Named { name, args, .. } if name == "Option" && args.len() == 1)
}

fn option_inner_type(ty: &TypeExpr) -> Option<&TypeExpr> {
    match ty {
        TypeExpr::Named { name, args, .. } if name == "Option" && args.len() == 1 => Some(&args[0]),
        _ => None,
    }
}

fn result_inner_types(ty: &TypeExpr) -> Option<(&TypeExpr, &TypeExpr)> {
    match ty {
        TypeExpr::Named { name, args, .. } if name == "Result" && args.len() == 2 => {
            Some((&args[0], &args[1]))
        }
        _ => None,
    }
}

/// Checks whether two field types from V1 and V2 share a compatible structural carrier
/// so they can be compared directly on a union symbolic domain without a lens.
///
/// Refinements (type aliases, enum variant additions/deletions) are intentionally allowed
/// here so Z3 can distinguish `HotfixCompatible`, `WideningBackwardSafe`, and `NarrowingBreaking`
/// with concrete counterexamples (e.g. deleted enum variant `Legacy`).
/// Machine integer width changes (`Int64` vs `Int8`), distinct scalar sorts, nested record field
/// additions/removals, or mismatched shared enum variant payload shapes are rejected as breaking.
fn types_structurally_compatible(
    ty1: &TypeExpr,
    v1_defs: TypeDefs<'_>,
    ty2: &TypeExpr,
    v2_defs: TypeDefs<'_>,
    allow_int_width_diff: bool,
    visiting: &mut BTreeSet<(String, String)>,
) -> bool {
    let Ok(b1) = resolve_alias_base(ty1, v1_defs.aliases) else {
        return false;
    };
    let Ok(b2) = resolve_alias_base(ty2, v2_defs.aliases) else {
        return false;
    };
    match (b1, b2) {
        (TypeExpr::Tuple(a, _), TypeExpr::Tuple(b, _)) => {
            a.len() == b.len()
                && a.iter().zip(b.iter()).all(|(x, y)| {
                    types_structurally_compatible(
                        x,
                        v1_defs,
                        y,
                        v2_defs,
                        allow_int_width_diff,
                        visiting,
                    )
                })
        }
        (
            TypeExpr::Named {
                name: n1, args: a1, ..
            },
            TypeExpr::Named {
                name: n2, args: a2, ..
            },
        ) => {
            if n1 == "Option" && n2 == "Option" && a1.len() == 1 && a2.len() == 1 {
                return types_structurally_compatible(
                    &a1[0],
                    v1_defs,
                    &a2[0],
                    v2_defs,
                    allow_int_width_diff,
                    visiting,
                );
            }
            if n1 == "Result" && n2 == "Result" && a1.len() == 2 && a2.len() == 2 {
                return types_structurally_compatible(
                    &a1[0],
                    v1_defs,
                    &a2[0],
                    v2_defs,
                    allow_int_width_diff,
                    visiting,
                ) && types_structurally_compatible(
                    &a1[1],
                    v1_defs,
                    &a2[1],
                    v2_defs,
                    allow_int_width_diff,
                    visiting,
                );
            }
            if !a1.is_empty() || !a2.is_empty() {
                return false;
            }
            if n1 == "Bool" && n2 == "Bool" {
                return true;
            }
            if n1 == "Text" && n2 == "Text" {
                return true;
            }
            if let (Some(k1), Some(k2)) = (ScalarKind::from_name(n1), ScalarKind::from_name(n2)) {
                return k1.is_int() && k2.is_int() && (allow_int_width_diff || k1 == k2);
            }
            if n1 != n2 {
                return false;
            }
            let key = (n1.clone(), n2.clone());
            if !visiting.insert(key.clone()) {
                return false;
            }
            let ok = if let (Some(e1), Some(e2)) = (v1_defs.enums.get(n1), v2_defs.enums.get(n2)) {
                let v2_variants: BTreeMap<&str, _> =
                    e2.variants.iter().map(|v| (v.name.as_str(), v)).collect();
                e1.variants.iter().all(|v1| match v2_variants.get(v1.name.as_str()) {
                    None => true,
                    Some(v2) => {
                        v1.fields.len() == v2.fields.len()
                            && v1.fields.iter().zip(v2.fields.iter()).all(|(f1, f2)| {
                                types_structurally_compatible(
                                    &f1.ty,
                                    v1_defs,
                                    &f2.ty,
                                    v2_defs,
                                    allow_int_width_diff,
                                    visiting,
                                )
                            })
                    }
                })
            } else if let (Some(r1), Some(r2)) = (v1_defs.records.get(n1), v2_defs.records.get(n2))
            {
                let f1_map = index_fields_by_identity(r1);
                let f2_map = index_fields_by_identity(r2);
                f1_map.len() == f2_map.len()
                    && f1_map.iter().all(|(slot, f1)| {
                        f2_map.get(slot).is_some_and(|f2| {
                            types_structurally_compatible(
                                &f1.ty,
                                v1_defs,
                                &f2.ty,
                                v2_defs,
                                allow_int_width_diff,
                                visiting,
                            )
                        })
                    })
            } else {
                false
            };
            visiting.remove(&key);
            ok
        }
        _ => false,
    }
}

/// Recursively validates that every record and enum variant reachable from `rec` under `defs`
/// has unique stable field identity slots (`@evolve.field(N)` / `@evolve.from` / field name).
/// Runs up front before any compatibility or lens SMT query so duplicate nested slots can never
/// silently overwrite each other in `index_fields_by_identity`.
fn validate_schema_slot_uniqueness(
    rec: &RecordDecl,
    defs: TypeDefs<'_>,
    label: &str,
) -> Result<(), String> {
    let mut visiting_records = BTreeSet::new();
    let mut visiting_enums = BTreeSet::new();
    validate_record_slots_inner(rec, defs, label, &mut visiting_records, &mut visiting_enums)
}

fn validate_record_slots_inner(
    rec: &RecordDecl,
    defs: TypeDefs<'_>,
    label: &str,
    visiting_records: &mut BTreeSet<String>,
    visiting_enums: &mut BTreeSet<String>,
) -> Result<(), String> {
    let mut seen = BTreeMap::<String, &str>::new();
    for f in &rec.fields {
        let slot = field_identity_key(f);
        if let Some(prev) = seen.insert(slot.clone(), f.name.as_str()) {
            return Err(format!(
                "{label} record `{}` has duplicate stable field identity `{slot}` on `{prev}` and `{}`",
                rec.name, f.name
            ));
        }
    }
    let empty_archives = BTreeMap::new();
    let top_defs = TypeDefs {
        archives: &empty_archives,
        ..defs
    };
    for f in &rec.fields {
        validate_type_slots_inner(&f.ty, top_defs, label, visiting_records, visiting_enums)?;
    }
    Ok(())
}

fn validate_type_slots_inner(
    ty: &TypeExpr,
    defs: TypeDefs<'_>,
    label: &str,
    visiting_records: &mut BTreeSet<String>,
    visiting_enums: &mut BTreeSet<String>,
) -> Result<(), String> {
    let Ok(base) = resolve_alias_base(ty, defs.aliases) else {
        return Ok(());
    };
    match base {
        TypeExpr::Tuple(elems, _) => {
            for e in elems {
                validate_type_slots_inner(e, defs, label, visiting_records, visiting_enums)?;
            }
        }
        TypeExpr::Array { elem, .. } => {
            validate_type_slots_inner(elem, defs, label, visiting_records, visiting_enums)?;
        }
        TypeExpr::Named { args, .. } if !args.is_empty() => {
            for a in args {
                validate_type_slots_inner(a, defs, label, visiting_records, visiting_enums)?;
            }
        }
        TypeExpr::Named { name, args, .. } if args.is_empty() => {
            if let Some(sub_rec) = defs.records.get(name) {
                if visiting_records.insert(name.clone()) {
                    let res = validate_record_slots_inner(
                        sub_rec,
                        defs,
                        label,
                        visiting_records,
                        visiting_enums,
                    );
                    visiting_records.remove(name);
                    res?;
                }
            } else if let Some(ed) = defs.enums.get(name) {
                if visiting_enums.insert(name.clone()) {
                    let res = (|| -> Result<(), String> {
                        for v in &ed.variants {
                            let mut seen = BTreeMap::<String, &str>::new();
                            for pf in &v.fields {
                                let slot = field_identity_key(pf);
                                if let Some(prev) = seen.insert(slot.clone(), pf.name.as_str()) {
                                    return Err(format!(
                                        "{label} enum variant `{}.{}` has duplicate stable field identity `{slot}` on `{prev}` and `{}`",
                                        ed.name, v.name, pf.name
                                    ));
                                }
                            }
                            for pf in &v.fields {
                                validate_type_slots_inner(
                                    &pf.ty,
                                    defs,
                                    label,
                                    visiting_records,
                                    visiting_enums,
                                )?;
                            }
                        }
                        Ok(())
                    })();
                    visiting_enums.remove(name);
                    res?;
                }
            }
        }
        _ => {}
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn compare_record_versions(
    eid: &str,
    rec1: &RecordDecl,
    rec2: &RecordDecl,
    v1_defs: TypeDefs<'_>,
    v2_defs: TypeDefs<'_>,
    evo_lens: Option<&EvolutionDecl>,
) -> EntityCompatReport {
    let mut breaking_schema_changes = Vec::new();
    let mut notes = Vec::new();
    if let Err(msg) = validate_schema_slot_uniqueness(rec1, v1_defs, "V1") {
        breaking_schema_changes.push(msg.clone());
        notes.push(format!("Schema slot check FAILED: {msg}"));
    }
    if let Err(msg) = validate_schema_slot_uniqueness(rec2, v2_defs, "V2") {
        breaking_schema_changes.push(msg.clone());
        notes.push(format!("Schema slot check FAILED: {msg}"));
    }
    let f1_map = index_fields_by_identity(rec1);
    let f2_map = index_fields_by_identity(rec2);

    let mut added_optional = Vec::new();
    let mut added_all = Vec::new();

    for (slot, f2) in &f2_map {
        if !f1_map.contains_key(slot) {
            added_all.push(f2.name.clone());
            let f2_is_option = resolve_alias_base(&f2.ty, v2_defs.aliases)
                .map(is_option_type)
                .unwrap_or(false);
            if f2.default.is_some() || f2_is_option {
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
                if !types_structurally_compatible(
                    &f1.ty,
                    v1_defs,
                    &f2.ty,
                    v2_defs,
                    false,
                    &mut BTreeSet::new(),
                ) {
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

    let (upgrade_safe, downgrade_safe, counterexample, residual_domain, verdict) =
        if !breaking_schema_changes.is_empty() {
            (
                false,
                false,
                BTreeMap::new(),
                Some(breaking_schema_changes.join("; ")),
                CompatVerdict::DivergentBreaking,
            )
        } else {
            let mut cmp_eval = LensEval::new(v1_defs, v2_defs, None, None);
            let build_res = (|| -> Result<_, String> {
                let mut v1_fields = BTreeMap::new();
                let mut v2_fields = BTreeMap::new();
                let mut v2_up_fields = BTreeMap::new();

                for (slot, f1) in &f1_map {
                    let f2 = f2_map
                        .get(slot)
                        .ok_or_else(|| format!("missing field `{}` in v2", f1.name))?;
                    let (sym1, sym2) = cmp_eval.fresh_sym_for_union_type(
                        &f1.ty, v1_defs, &f2.ty, v2_defs,
                    )?;
                    v1_fields.insert(f1.name.clone(), sym1);
                    v2_fields.insert(f2.name.clone(), sym2.clone());
                    v2_up_fields.insert(f2.name.clone(), sym2);
                }

                // Include newly added v2 fields so v2 predicates & nested refinements over added
                // fields are encoded (never silently dropped).
                let mut default_obligations = Vec::new();
                for (slot, f2) in &f2_map {
                    if !f1_map.contains_key(slot) {
                        let any_v2 = cmp_eval.fresh_sym_for_type(&f2.ty, v2_defs)?;
                        v2_fields.insert(f2.name.clone(), any_v2.clone());
                        if let Some(def) = &f2.default {
                            let saved = std::mem::take(&mut cmp_eval.safety_obligations);
                            let raw_def = cmp_eval.eval_expr(def, &BTreeMap::new(), v2_defs)?;
                            LensEval::check_param_type_compat(
                                &f2.ty,
                                Some(def),
                                &raw_def,
                                v2_defs,
                                false,
                            )?;
                            let def_val = LensEval::coerce_sym_to_type(&f2.ty, raw_def, v2_defs)?;
                            default_obligations
                                .extend(std::mem::replace(&mut cmp_eval.safety_obligations, saved));
                            v2_up_fields.insert(f2.name.clone(), def_val);
                        } else if resolve_alias_base(&f2.ty, v2_defs.aliases)
                            .map(is_option_type)
                            .unwrap_or(false)
                        {
                            let none_tag = cmp_eval.tag_of("Option", "None");
                            let mut possible_tags = BTreeSet::new();
                            possible_tags.insert(none_tag);
                            let opt_src_ty = match &f2.ty {
                                TypeExpr::Named { name, args, .. } if args.is_empty() => {
                                    Some(name.clone())
                                }
                                _ => None,
                            };
                            v2_up_fields.insert(
                                f2.name.clone(),
                                SymVal::Enum {
                                    enum_name: "Option".into(),
                                    source_ty: opt_src_ty,
                                    decl_ty: Some(f2.ty.clone()),
                                    tag: none_tag.to_string(),
                                    possible_tags,
                                    payloads: BTreeMap::new(),
                                },
                            );
                        } else {
                            v2_up_fields.insert(f2.name.clone(), any_v2);
                        }
                    }
                }

                let v1_rec = SymVal::Record {
                    name: rec1.name.clone(),
                    version: None,
                    source_ty: Some(rec1.name.clone()),
                    fields: v1_fields,
                };
                let v2_up_rec = SymVal::Record {
                    name: rec2.name.clone(),
                    version: None,
                    source_ty: Some(rec2.name.clone()),
                    fields: v2_up_fields,
                };
                let v2_rec = SymVal::Record {
                    name: rec2.name.clone(),
                    version: None,
                    source_ty: Some(rec2.name.clone()),
                    fields: v2_fields,
                };

                let p1 = cmp_eval
                    .collect_obligations(|e| e.check_record_value(rec1, None, &v1_rec, v1_defs))?;
                let p2_up = cmp_eval.collect_obligations(|e| {
                    e.check_record_value(rec2, None, &v2_up_rec, v2_defs)
                })?;
                let p2 = cmp_eval
                    .collect_obligations(|e| e.check_record_value(rec2, None, &v2_rec, v2_defs))?;
                default_obligations.push(p2_up);
                Ok((v1_rec, v2_rec, p1, conjoin(&default_obligations), p2))
            })();

            match build_res {
                Err(err) => {
                    notes.push(format!("SMT unencodable predicate (Fail-Closed): {}", err));
                    (
                        false,
                        false,
                        BTreeMap::new(),
                        Some(format!("unencodable predicate: {}", err)),
                        CompatVerdict::DivergentBreaking,
                    )
                }
                Ok((v1_rec, v2_rec, p1, p2_up_goal, p2)) => {
                    let mut q_up = SmtQuery::new(BTreeMap::new());
                    q_up.vars = cmp_eval.vars.clone();
                    q_up.premises.extend(cmp_eval.extra_premises.clone());
                    q_up.premises.push(p1.clone());
                    q_up.goal = p2_up_goal;
                    let up_res = q_up.solve();

                    let mut q_down = SmtQuery::new(BTreeMap::new());
                    q_down.vars = cmp_eval.vars.clone();
                    q_down.premises.extend(cmp_eval.extra_premises.clone());
                    q_down.premises.push(p2.clone());
                    q_down.goal = p1.clone();
                    let down_res = q_down.solve();

                    let up_ok = matches!(up_res, SmtOutcome::Proved);
                    let down_ok = matches!(down_res, SmtOutcome::Proved) && added_optional.is_empty();

                    let mut ce_out = BTreeMap::new();
                    let mut res_dom = None;
                    let verdict = match (&up_res, &down_res) {
                        (SmtOutcome::Proved, SmtOutcome::Proved) if added_optional.is_empty() => {
                            notes.push(
                                "SMT proved P_v1 <=> P_v2: zero-downtime HotfixCompatible".into(),
                            );
                            CompatVerdict::HotfixCompatible
                        }
                        (SmtOutcome::Proved, _) => {
                            if let SmtOutcome::Counterexample(ce) = down_res {
                                ce_out = cmp_eval.format_record_counterexample(&ce, &v2_rec);
                                notes.push(
                                    "upgrade is safe (P_v1 => P_v2), but downgrade/rolling old-reads-new has counterexample"
                                        .into(),
                                );
                            }
                            CompatVerdict::WideningBackwardSafe
                        }
                        (SmtOutcome::Counterexample(ce), SmtOutcome::Proved) => {
                            ce_out = cmp_eval.format_record_counterexample(&ce, &v1_rec);
                            res_dom = Some(format!("(and {} (not {}))", p1, p2));
                            notes.push(
                                "BREAKING narrowing: P_v1 ⇏ P_v2; requires verified evolution lens covering residual domain Δ"
                                    .into(),
                            );
                            CompatVerdict::NarrowingBreaking
                        }
                        (SmtOutcome::Counterexample(ce), _) => {
                            ce_out = cmp_eval.format_record_counterexample(&ce, &v1_rec);
                            res_dom = Some(format!("(and {} (not {}))", p1, p2));
                            notes.push("BREAKING divergent predicate change".into());
                            CompatVerdict::DivergentBreaking
                        }
                        (SmtOutcome::Unknown(msg), _) => {
                            notes.push(format!("SMT unknown (Fail-Closed): {}", msg));
                            CompatVerdict::DivergentBreaking
                        }
                    };
                    (up_ok, down_ok, ce_out, res_dom, verdict)
                }
            }
        };

    // If a bidirectional `evolution` lens is declared in v2, statically prove Laws 1, 2, and 3!
    let lens_verified = evo_lens.map(|lens| {
        let retain_pols = (!lens.retain_policies.is_empty() || lens.retain_fields.is_empty())
            .then_some(lens.retain_policies.as_slice());
        let loss_pols = (!lens.allow_loss_policies.is_empty() || lens.allow_loss_fields.is_empty())
            .then_some(lens.allow_loss_policies.as_slice());
        verify_lens_core(
            &lens.entity,
            &lens.from_ver,
            &lens.to_ver,
            Some(&lens.from_ver),
            Some(&lens.to_ver),
            rec1,
            rec2,
            v1_defs,
            v2_defs,
            &lens.archives,
            lens.up.as_ref(),
            lens.down.as_ref(),
            lens.reup.as_ref(),
            &lens.retain_fields,
            &lens.allow_loss_fields,
            retain_pols,
            loss_pols,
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
        /// Source-level type name (e.g. `"Int"` vs `"Int64"`, `"Bool"`, `"Text"`, or alias name)
        /// preserved for exact `.eq()` method lookup matching `lower_interfaces.rs`.
        source_ty: Option<String>,
        /// Frontend integer `ScalarKind` (matching `checker.rs`), used for E0205 argument/operand
        /// compatibility checks even when a compound untyped-literal-on-LHS expression like
        /// `(1 + 1) + (a: Int8)` or `(0 + 0) + (a: UInt64)` lowers in `I64` at runtime.
        frontend_kind: Option<ScalarKind>,
        term: String,
    },
    /// Unified representation for `Option[T]`, `Result[T, E]`, and user-defined `enum`s.
    /// `enum_name` tracks the owning enum (`"Option"`, `"Result"`, or user enum name) so
    /// variants with identical short names across distinct enums never collide.
    Enum {
        enum_name: String,
        source_ty: Option<String>,
        /// Full declared `TypeExpr` (e.g. `Option[RR]`, `Result[RR, Int]`, `Option[Int64]`)
        /// preserved even when the current symbolic value is a dead/empty variant (`None`/`Err`).
        decl_ty: Option<TypeExpr>,
        tag: String,
        possible_tags: BTreeSet<i64>,
        payloads: BTreeMap<String, Vec<SymVal>>,
    },
    Record {
        name: String,
        source_ty: Option<String>,
        version: Option<String>,
        fields: BTreeMap<String, SymVal>,
    },
    Tuple {
        source_ty: Option<String>,
        elems: Vec<SymVal>,
    },
}

struct LensEval<'a> {
    v1_defs: TypeDefs<'a>,
    v2_defs: TypeDefs<'a>,
    v1_ver: Option<&'a str>,
    v2_ver: Option<&'a str>,
    /// True ONLY while executing `down` (which bridges V2 -> V1 and may construct unversioned
    /// V1 nested records). Always `false` in `up`, `reup`, V2 pure helpers, and `impl Eq`.
    allow_v1_unversioned_records: bool,
    vars: BTreeMap<String, SmtSort>,
    extra_premises: Vec<String>,
    /// Safety and refinement proof obligations collected under current branch path condition.
    safety_obligations: Vec<String>,
    path_cond: String,
    /// Deterministic Int tags keyed by `(enum_name, variant_name)`.
    variant_tags: BTreeMap<(String, String), i64>,
    tag_names: BTreeMap<i64, String>,
    next_tag: i64,
    active_helpers: BTreeSet<String>,
    /// All declared enum names and their variant names across V1 and V2 (for constructor lookup).
    known_enum_variants: BTreeMap<String, BTreeSet<String>>,
    /// Reverse index: short variant name -> all enums declaring it (for unqualified resolution).
    variant_owners: BTreeMap<String, BTreeSet<String>>,
}

impl<'a> LensEval<'a> {
    fn new(
        v1_defs: TypeDefs<'a>,
        v2_defs: TypeDefs<'a>,
        v1_ver: Option<&'a str>,
        v2_ver: Option<&'a str>,
    ) -> Self {
        let mut variant_tags = BTreeMap::new();
        let mut tag_names = BTreeMap::new();
        for (ename, vname, tag) in [
            ("Option", "None", 0),
            ("Option", "Some", 1),
            ("Result", "Err", 2),
            ("Result", "Ok", 3),
        ] {
            variant_tags.insert((ename.to_string(), vname.to_string()), tag);
            tag_names.insert(tag, vname.to_string());
        }
        let mut next_tag = 4i64;
        let mut known_enum_variants: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        let mut variant_owners: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        for enums in [v1_defs.enums, v2_defs.enums] {
            for (ename, ed) in enums {
                let entry = known_enum_variants.entry(ename.clone()).or_default();
                for v in &ed.variants {
                    entry.insert(v.name.clone());
                    variant_owners
                        .entry(v.name.clone())
                        .or_default()
                        .insert(ename.clone());
                    let key = (ename.clone(), v.name.clone());
                    if !variant_tags.contains_key(&key) {
                        variant_tags.insert(key, next_tag);
                        tag_names.insert(next_tag, v.name.clone());
                        next_tag += 1;
                    }
                }
            }
        }
        Self {
            v1_defs,
            v2_defs,
            v1_ver,
            v2_ver,
            allow_v1_unversioned_records: false,
            vars: BTreeMap::new(),
            extra_premises: Vec::new(),
            safety_obligations: Vec::new(),
            path_cond: "true".into(),
            variant_tags,
            tag_names,
            next_tag,
            active_helpers: BTreeSet::new(),
            known_enum_variants,
            variant_owners,
        }
    }

    fn tag_of(&mut self, enum_name: &str, variant_name: &str) -> i64 {
        let short = variant_name.rsplit('.').next().unwrap_or(variant_name);
        let key = (enum_name.to_string(), short.to_string());
        if let Some(&t) = self.variant_tags.get(&key) {
            t
        } else {
            let t = self.next_tag;
            self.next_tag += 1;
            self.variant_tags.insert(key, t);
            self.tag_names.insert(t, short.to_string());
            t
        }
    }

    fn resolve_unqualified_variant(&self, short: &str) -> Result<Option<String>, String> {
        match short {
            "None" | "Some" => return Ok(Some("Option".into())),
            "Ok" | "Err" => return Ok(Some("Result".into())),
            _ => {}
        }
        let Some(owners) = self.variant_owners.get(short) else {
            return Ok(None);
        };
        if owners.len() == 1 {
            Ok(Some(owners.iter().next().unwrap().clone()))
        } else {
            let list: Vec<&str> = owners.iter().map(String::as_str).collect();
            Err(format!(
                "ambiguous unqualified enum variant `{short}` (declared in {}); qualify as `Enum.{short}`",
                list.join(", ")
            ))
        }
    }

    // Solver identifiers never contain source names or flattened field paths.
    fn fresh_var(&mut self, sort: SmtSort) -> String {
        let name = format!("lens_input_{}", self.vars.len());
        self.vars.insert(name.clone(), sort);
        name
    }

    fn ensure_type_modeled(
        &self,
        ty: &TypeExpr,
        defs: TypeDefs<'_>,
        visiting: &mut BTreeSet<String>,
    ) -> Result<(), String> {
        let empty_archives = BTreeMap::new();
        let base = resolve_alias_base(ty, defs.aliases)?;
        let eff_defs = if !std::ptr::eq(ty, base) {
            TypeDefs {
                archives: &empty_archives,
                ..defs
            }
        } else {
            defs
        };
        match base {
            TypeExpr::Tuple(elems, _) => {
                for e in elems {
                    self.ensure_type_modeled(e, eff_defs, visiting)?;
                }
                Ok(())
            }
            TypeExpr::Named { name, args, .. } => {
                if name == "Option" && args.len() == 1 {
                    return self.ensure_type_modeled(&args[0], eff_defs, visiting);
                }
                if name == "Result" && args.len() == 2 {
                    self.ensure_type_modeled(&args[0], eff_defs, visiting)?;
                    return self.ensure_type_modeled(&args[1], eff_defs, visiting);
                }
                if !args.is_empty() {
                    return Err(format!(
                        "unmodeled generic type `{}` in evolution verifier",
                        base.display_name()
                    ));
                }
                if name == "Bool"
                    || name == "Text"
                    || ScalarKind::from_name(name).is_some_and(|k| k.is_int())
                {
                    return Ok(());
                }
                if ScalarKind::from_name(name).is_some_and(|k| k.is_float()) {
                    return Err(format!(
                        "floating-point field type `{}` is not yet supported in evolution lens SMT",
                        name
                    ));
                }
                if !visiting.insert(name.clone()) {
                    return Err(format!(
                        "recursive type `{}` is not supported in evolution verifier",
                        name
                    ));
                }
                let top_defs = TypeDefs {
                    archives: &empty_archives,
                    ..eff_defs
                };
                let res = if let Some(arch) = eff_defs.archives.get(name) {
                    arch.fields
                        .iter()
                        .try_for_each(|f| self.ensure_type_modeled(&f.ty, eff_defs, visiting))
                } else if let Some(rec) = eff_defs.records.get(name) {
                    rec.fields
                        .iter()
                        .try_for_each(|f| self.ensure_type_modeled(&f.ty, top_defs, visiting))
                } else if let Some(ed) = eff_defs.enums.get(name) {
                    ed.variants.iter().try_for_each(|v| {
                        v.fields
                            .iter()
                            .try_for_each(|pf| self.ensure_type_modeled(&pf.ty, top_defs, visiting))
                    })
                } else {
                    Err(format!(
                        "unmodeled type `{}` in evolution verifier",
                        base.display_name()
                    ))
                };
                visiting.remove(name);
                res
            }
            _ => Err(format!(
                "unmodeled type `{}` in evolution verifier",
                base.display_name()
            )),
        }
    }

    fn fresh_sym_for_type(
        &mut self,
        ty: &TypeExpr,
        defs: TypeDefs<'_>,
    ) -> Result<SymVal, String> {
        self.fresh_sym_for_type_inner(ty, defs, &mut BTreeSet::new())
    }

    fn fresh_sym_for_type_inner(
        &mut self,
        ty: &TypeExpr,
        defs: TypeDefs<'_>,
        visiting: &mut BTreeSet<String>,
    ) -> Result<SymVal, String> {
        let empty_archives = BTreeMap::new();
        let base = resolve_alias_base(ty, defs.aliases)?;
        let eff_defs = if !std::ptr::eq(ty, base) {
            TypeDefs {
                archives: &empty_archives,
                ..defs
            }
        } else {
            defs
        };
        if let TypeExpr::Tuple(elems, _) = base {
            let mut vals = Vec::with_capacity(elems.len());
            for e in elems {
                vals.push(self.fresh_sym_for_type_inner(e, eff_defs, visiting)?);
            }
            let outer_source_ty = match ty {
                TypeExpr::Named { name, args, .. } if args.is_empty() && name != "Any" => {
                    Some(name.clone())
                }
                _ => None,
            };
            return Ok(SymVal::Tuple {
                source_ty: outer_source_ty,
                elems: vals,
            });
        }
        let outer_source_ty = match ty {
            TypeExpr::Named { name, args, .. } if args.is_empty() => Some(name.clone()),
            _ => None,
        };
        if let Some(inner) = option_inner_type(base) {
            let tag_var = self.fresh_var(SmtSort::Int);
            let none_tag = self.tag_of("Option", "None");
            let some_tag = self.tag_of("Option", "Some");
            let inner_val = self.fresh_sym_for_type_inner(inner, eff_defs, visiting)?;
            let mut possible_tags = BTreeSet::new();
            possible_tags.insert(none_tag);
            possible_tags.insert(some_tag);
            let mut payloads = BTreeMap::new();
            payloads.insert("Some".into(), vec![inner_val]);
            return Ok(SymVal::Enum {
                enum_name: "Option".into(),
                source_ty: outer_source_ty,
                decl_ty: Some(ty.clone()),
                tag: tag_var,
                possible_tags,
                payloads,
            });
        }
        if let Some((ok_ty, err_ty)) = result_inner_types(base) {
            let tag_var = self.fresh_var(SmtSort::Int);
            let ok_tag = self.tag_of("Result", "Ok");
            let err_tag = self.tag_of("Result", "Err");
            let ok_val = self.fresh_sym_for_type_inner(ok_ty, eff_defs, visiting)?;
            let err_val = self.fresh_sym_for_type_inner(err_ty, eff_defs, visiting)?;
            let mut possible_tags = BTreeSet::new();
            possible_tags.insert(ok_tag);
            possible_tags.insert(err_tag);
            let mut payloads = BTreeMap::new();
            payloads.insert("Ok".into(), vec![ok_val]);
            payloads.insert("Err".into(), vec![err_val]);
            return Ok(SymVal::Enum {
                enum_name: "Result".into(),
                source_ty: outer_source_ty,
                decl_ty: Some(ty.clone()),
                tag: tag_var,
                possible_tags,
                payloads,
            });
        }
        if let TypeExpr::Named { name, args, .. } = base {
            if args.is_empty() {
                let top_defs = TypeDefs {
                    archives: &empty_archives,
                    ..eff_defs
                };
                if let Some(arch) = eff_defs.archives.get(name).cloned() {
                    if !visiting.insert(name.clone()) {
                        return Err(format!("recursive archive type `{name}` is unsupported"));
                    }
                    let mut res = self.fresh_sym_for_record_inner(&arch, eff_defs, visiting);
                    visiting.remove(name);
                    if let Ok(SymVal::Record { source_ty, .. }) = &mut res {
                        *source_ty = outer_source_ty;
                    }
                    return res;
                }
                if let Some(rec) = eff_defs.records.get(name).cloned() {
                    if !visiting.insert(name.clone()) {
                        return Err(format!("recursive record type `{name}` is unsupported"));
                    }
                    let mut res = self.fresh_sym_for_record_inner(&rec, top_defs, visiting);
                    visiting.remove(name);
                    if let Ok(SymVal::Record { source_ty, .. }) = &mut res {
                        *source_ty = outer_source_ty;
                    }
                    return res;
                }
                if let Some(ed) = eff_defs.enums.get(name).cloned() {
                    if !visiting.insert(name.clone()) {
                        return Err(format!("recursive enum type `{name}` is unsupported"));
                    }
                    let tag_var = self.fresh_var(SmtSort::Int);
                    let mut possible_tags = BTreeSet::new();
                    let mut payloads = BTreeMap::new();
                    for v in &ed.variants {
                        let t = self.tag_of(&ed.name, &v.name);
                        possible_tags.insert(t);
                        if !v.fields.is_empty() {
                            let mut pvals = Vec::new();
                            for pf in &v.fields {
                                pvals.push(self.fresh_sym_for_type_inner(
                                    &pf.ty, top_defs, visiting,
                                )?);
                            }
                            payloads.insert(v.name.clone(), pvals);
                        }
                    }
                    visiting.remove(name);
                    return Ok(SymVal::Enum {
                        enum_name: ed.name,
                        source_ty: outer_source_ty,
                        decl_ty: Some(ty.clone()),
                        tag: tag_var,
                        possible_tags,
                        payloads,
                    });
                }
            }
        }
        let sort = field_scalar_sort(ty, eff_defs.aliases)?;
        let term = self.fresh_var(sort.to_smt());
        let source_ty = match ty {
            TypeExpr::Named { name, args, .. } if args.is_empty() => Some(name.clone()),
            _ => None,
        };
        Ok(SymVal::Scalar {
            sort,
            source_ty,
            frontend_kind: None,
            term,
        })
    }

    /// Constructs paired `(v1_view, v2_view)` symbolic values over the union domain of two
    /// structurally compatible types from V1 and V2. Both views share the exact same underlying
    /// SMT variables for every matched slot while indexing nested records by each version's own
    /// field names (so renamed/swapped `@evolve.field(N)` slots are compared accurately).
    fn fresh_sym_for_union_type(
        &mut self,
        ty1: &TypeExpr,
        v1_defs: TypeDefs<'_>,
        ty2: &TypeExpr,
        v2_defs: TypeDefs<'_>,
    ) -> Result<(SymVal, SymVal), String> {
        self.fresh_sym_for_union_type_inner(ty1, v1_defs, ty2, v2_defs, &mut BTreeSet::new())
    }

    fn fresh_sym_for_union_type_inner(
        &mut self,
        ty1: &TypeExpr,
        v1_defs: TypeDefs<'_>,
        ty2: &TypeExpr,
        v2_defs: TypeDefs<'_>,
        visiting: &mut BTreeSet<String>,
    ) -> Result<(SymVal, SymVal), String> {
        let b1 = resolve_alias_base(ty1, v1_defs.aliases)?;
        let b2 = resolve_alias_base(ty2, v2_defs.aliases)?;
        if let (TypeExpr::Tuple(a, _), TypeExpr::Tuple(b, _)) = (b1, b2) {
            let mut vals1 = Vec::with_capacity(a.len());
            let mut vals2 = Vec::with_capacity(b.len());
            for (x, y) in a.iter().zip(b.iter()) {
                let (v1, v2) =
                    self.fresh_sym_for_union_type_inner(x, v1_defs, y, v2_defs, visiting)?;
                vals1.push(v1);
                vals2.push(v2);
            }
            let src1 = match ty1 {
                TypeExpr::Named { name, args, .. } if args.is_empty() && name != "Any" => {
                    Some(name.clone())
                }
                _ => None,
            };
            let src2 = match ty2 {
                TypeExpr::Named { name, args, .. } if args.is_empty() && name != "Any" => {
                    Some(name.clone())
                }
                _ => None,
            };
            return Ok((
                SymVal::Tuple {
                    source_ty: src1,
                    elems: vals1,
                },
                SymVal::Tuple {
                    source_ty: src2,
                    elems: vals2,
                },
            ));
        }
        if let (Some(i1), Some(i2)) = (option_inner_type(b1), option_inner_type(b2)) {
            let tag_var = self.fresh_var(SmtSort::Int);
            let none_tag = self.tag_of("Option", "None");
            let some_tag = self.tag_of("Option", "Some");
            let (inner1, inner2) =
                self.fresh_sym_for_union_type_inner(i1, v1_defs, i2, v2_defs, visiting)?;
            let mut possible_tags = BTreeSet::new();
            possible_tags.insert(none_tag);
            possible_tags.insert(some_tag);
            let mut p1 = BTreeMap::new();
            p1.insert("Some".into(), vec![inner1]);
            let mut p2 = BTreeMap::new();
            p2.insert("Some".into(), vec![inner2]);
            let src1 = match ty1 {
                TypeExpr::Named { name, args, .. } if args.is_empty() => Some(name.clone()),
                _ => None,
            };
            let src2 = match ty2 {
                TypeExpr::Named { name, args, .. } if args.is_empty() => Some(name.clone()),
                _ => None,
            };
            return Ok((
                SymVal::Enum {
                    enum_name: "Option".into(),
                    source_ty: src1,
                    decl_ty: Some(ty1.clone()),
                    tag: tag_var.clone(),
                    possible_tags: possible_tags.clone(),
                    payloads: p1,
                },
                SymVal::Enum {
                    enum_name: "Option".into(),
                    source_ty: src2,
                    decl_ty: Some(ty2.clone()),
                    tag: tag_var,
                    possible_tags,
                    payloads: p2,
                },
            ));
        }
        if let (Some((ok1, err1)), Some((ok2, err2))) =
            (result_inner_types(b1), result_inner_types(b2))
        {
            let tag_var = self.fresh_var(SmtSort::Int);
            let ok_tag = self.tag_of("Result", "Ok");
            let err_tag = self.tag_of("Result", "Err");
            let (ok_v1, ok_v2) =
                self.fresh_sym_for_union_type_inner(ok1, v1_defs, ok2, v2_defs, visiting)?;
            let (err_v1, err_v2) =
                self.fresh_sym_for_union_type_inner(err1, v1_defs, err2, v2_defs, visiting)?;
            let mut possible_tags = BTreeSet::new();
            possible_tags.insert(ok_tag);
            possible_tags.insert(err_tag);
            let mut p1 = BTreeMap::new();
            p1.insert("Ok".into(), vec![ok_v1]);
            p1.insert("Err".into(), vec![err_v1]);
            let mut p2 = BTreeMap::new();
            p2.insert("Ok".into(), vec![ok_v2]);
            p2.insert("Err".into(), vec![err_v2]);
            let src1 = match ty1 {
                TypeExpr::Named { name, args, .. } if args.is_empty() => Some(name.clone()),
                _ => None,
            };
            let src2 = match ty2 {
                TypeExpr::Named { name, args, .. } if args.is_empty() => Some(name.clone()),
                _ => None,
            };
            return Ok((
                SymVal::Enum {
                    enum_name: "Result".into(),
                    source_ty: src1,
                    decl_ty: Some(ty1.clone()),
                    tag: tag_var.clone(),
                    possible_tags: possible_tags.clone(),
                    payloads: p1,
                },
                SymVal::Enum {
                    enum_name: "Result".into(),
                    source_ty: src2,
                    decl_ty: Some(ty2.clone()),
                    tag: tag_var,
                    possible_tags,
                    payloads: p2,
                },
            ));
        }
        if let (
            TypeExpr::Named {
                name: n1, args: a1, ..
            },
            TypeExpr::Named {
                name: n2, args: a2, ..
            },
        ) = (b1, b2)
        {
            if a1.is_empty() && a2.is_empty() && n1 == n2 {
                if let (Some(e1), Some(e2)) = (v1_defs.enums.get(n1), v2_defs.enums.get(n2)) {
                    if !visiting.insert(n1.clone()) {
                        return Err(format!("recursive enum type `{n1}` is unsupported"));
                    }
                    let tag_var = self.fresh_var(SmtSort::Int);
                    let mut possible_tags = BTreeSet::new();
                    let mut payloads1 = BTreeMap::new();
                    let mut payloads2 = BTreeMap::new();
                    let v2_map: BTreeMap<&str, _> =
                        e2.variants.iter().map(|v| (v.name.as_str(), v)).collect();
                    let mut seen_vnames = BTreeSet::new();
                    for v1 in &e1.variants {
                        seen_vnames.insert(v1.name.clone());
                        let t = self.tag_of(n1, &v1.name);
                        possible_tags.insert(t);
                        if !v1.fields.is_empty() {
                            if let Some(v2) = v2_map.get(v1.name.as_str()) {
                                let mut pv1 = Vec::new();
                                let mut pv2 = Vec::new();
                                for (pf1, pf2) in v1.fields.iter().zip(v2.fields.iter()) {
                                    let (s1, s2) = self.fresh_sym_for_union_type_inner(
                                        &pf1.ty, v1_defs, &pf2.ty, v2_defs, visiting,
                                    )?;
                                    pv1.push(s1);
                                    pv2.push(s2);
                                }
                                payloads1.insert(v1.name.clone(), pv1);
                                payloads2.insert(v1.name.clone(), pv2);
                            } else {
                                let mut pv1 = Vec::new();
                                for pf1 in &v1.fields {
                                    pv1.push(
                                        self.fresh_sym_for_type_inner(&pf1.ty, v1_defs, visiting)?,
                                    );
                                }
                                payloads1.insert(v1.name.clone(), pv1);
                            }
                        }
                    }
                    for v2 in &e2.variants {
                        if seen_vnames.contains(&v2.name) {
                            continue;
                        }
                        let t = self.tag_of(n2, &v2.name);
                        possible_tags.insert(t);
                        if !v2.fields.is_empty() {
                            let mut pv2 = Vec::new();
                            for pf2 in &v2.fields {
                                pv2.push(
                                    self.fresh_sym_for_type_inner(&pf2.ty, v2_defs, visiting)?,
                                );
                            }
                            payloads2.insert(v2.name.clone(), pv2);
                        }
                    }
                    visiting.remove(n1);
                    let src1 = match ty1 {
                        TypeExpr::Named { name, args, .. } if args.is_empty() => Some(name.clone()),
                        _ => Some(n1.clone()),
                    };
                    let src2 = match ty2 {
                        TypeExpr::Named { name, args, .. } if args.is_empty() => Some(name.clone()),
                        _ => Some(n2.clone()),
                    };
                    return Ok((
                        SymVal::Enum {
                            enum_name: n1.clone(),
                            source_ty: src1,
                            decl_ty: Some(ty1.clone()),
                            tag: tag_var.clone(),
                            possible_tags: possible_tags.clone(),
                            payloads: payloads1,
                        },
                        SymVal::Enum {
                            enum_name: n2.clone(),
                            source_ty: src2,
                            decl_ty: Some(ty2.clone()),
                            tag: tag_var,
                            possible_tags,
                            payloads: payloads2,
                        },
                    ));
                }
                if let (Some(r1), Some(r2)) = (v1_defs.records.get(n1), v2_defs.records.get(n2)) {
                    if !visiting.insert(n1.clone()) {
                        return Err(format!("recursive record type `{n1}` is unsupported"));
                    }
                    let f1_map = index_fields_by_identity(r1);
                    let f2_map = index_fields_by_identity(r2);
                    let mut fields1 = BTreeMap::new();
                    let mut fields2 = BTreeMap::new();
                    for (slot, f1) in &f1_map {
                        let f2 = f2_map
                            .get(slot)
                            .ok_or_else(|| format!("missing nested field `{}`", f1.name))?;
                        let (fv1, fv2) = self.fresh_sym_for_union_type_inner(
                            &f1.ty, v1_defs, &f2.ty, v2_defs, visiting,
                        )?;
                        fields1.insert(f1.name.clone(), fv1);
                        fields2.insert(f2.name.clone(), fv2);
                    }
                    visiting.remove(n1);
                    let src1 = match ty1 {
                        TypeExpr::Named { name, args, .. } if args.is_empty() => Some(name.clone()),
                        _ => Some(r1.name.clone()),
                    };
                    let src2 = match ty2 {
                        TypeExpr::Named { name, args, .. } if args.is_empty() => Some(name.clone()),
                        _ => Some(r2.name.clone()),
                    };
                    return Ok((
                        SymVal::Record {
                            name: r1.name.clone(),
                            version: None,
                            source_ty: src1,
                            fields: fields1,
                        },
                        SymVal::Record {
                            name: r2.name.clone(),
                            version: None,
                            source_ty: src2,
                            fields: fields2,
                        },
                    ));
                }
            }
        }
        // Share the same underlying SMT symbol across V1 & V2 while preserving each version's own
        // declared source type (e.g. V1 `Int` vs V2 `Int64`, or V1 `R` vs V2 alias `RR`) so
        // predicates invoking `.eq()` / `==` dispatch under each version's declared type.
        let s1 = self.fresh_sym_for_type_inner(ty1, v1_defs, visiting)?;
        let s2 = Self::coerce_sym_to_type(ty2, s1.clone(), v2_defs)?;
        Ok((s1, s2))
    }

    /// Coerces a symbolic value's integer widths recursively to match a declared `TypeExpr`
    /// (e.g. `100` literal of `I64` passed to `x Int8` becomes `ScalarSort::Int(I8)` so
    /// arithmetic inside the callee uses `Int8` overflow/bounds semantics matching JIT & AOT).
    fn coerce_sym_to_type(
        ty: &TypeExpr,
        val: SymVal,
        defs: TypeDefs<'_>,
    ) -> Result<SymVal, String> {
        let empty_archives = BTreeMap::new();
        let base = resolve_alias_base(ty, defs.aliases)?;
        let eff_defs = if !std::ptr::eq(ty, base) {
            TypeDefs {
                archives: &empty_archives,
                ..defs
            }
        } else {
            defs
        };
        match (base, val) {
            (TypeExpr::Tuple(elem_tys, _), SymVal::Tuple { elems, .. })
                if elem_tys.len() == elems.len() =>
            {
                let outer_ty = match ty {
                    TypeExpr::Named {
                        name: orig,
                        args: oargs,
                        ..
                    } if oargs.is_empty() && orig != "Any" => Some(orig.clone()),
                    _ => None,
                };
                let mut out = Vec::with_capacity(elems.len());
                for (et, ev) in elem_tys.iter().zip(elems.into_iter()) {
                    out.push(Self::coerce_sym_to_type(et, ev, eff_defs)?);
                }
                Ok(SymVal::Tuple {
                    source_ty: outer_ty,
                    elems: out,
                })
            }
            (
                _,
                SymVal::Enum {
                    enum_name,
                    source_ty: prev_src,
                    decl_ty: _,
                    tag,
                    possible_tags,
                    mut payloads,
                },
            ) => {
                let outer_ty = match ty {
                    TypeExpr::Named {
                        name: orig,
                        args: oargs,
                        ..
                    } if oargs.is_empty() => Some(orig.clone()),
                    _ => prev_src
                        .filter(|s| s != "Any")
                        .or_else(|| Some(enum_name.clone())),
                };
                if let Some(inner) = option_inner_type(base) {
                    if let Some(mut pvals) = payloads.remove("Some") {
                        if pvals.len() == 1 {
                            let v = Self::coerce_sym_to_type(inner, pvals.pop().unwrap(), eff_defs)?;
                            payloads.insert("Some".into(), vec![v]);
                        } else {
                            payloads.insert("Some".into(), pvals);
                        }
                    }
                    return Ok(SymVal::Enum {
                        enum_name,
                        source_ty: outer_ty,
                        decl_ty: Some(ty.clone()),
                        tag,
                        possible_tags,
                        payloads,
                    });
                }
                if let Some((ok_ty, err_ty)) = result_inner_types(base) {
                    if let Some(mut pvals) = payloads.remove("Ok") {
                        if pvals.len() == 1 {
                            let v = Self::coerce_sym_to_type(ok_ty, pvals.pop().unwrap(), eff_defs)?;
                            payloads.insert("Ok".into(), vec![v]);
                        } else {
                            payloads.insert("Ok".into(), pvals);
                        }
                    }
                    if let Some(mut pvals) = payloads.remove("Err") {
                        if pvals.len() == 1 {
                            let v = Self::coerce_sym_to_type(err_ty, pvals.pop().unwrap(), eff_defs)?;
                            payloads.insert("Err".into(), vec![v]);
                        } else {
                            payloads.insert("Err".into(), pvals);
                        }
                    }
                    return Ok(SymVal::Enum {
                        enum_name,
                        source_ty: outer_ty,
                        decl_ty: Some(ty.clone()),
                        tag,
                        possible_tags,
                        payloads,
                    });
                }
                if let TypeExpr::Named { name, args, .. } = base {
                    if args.is_empty() {
                        if let Some(ed) = eff_defs.enums.get(name) {
                            let top_defs = TypeDefs {
                                archives: &empty_archives,
                                ..eff_defs
                            };
                            for v in &ed.variants {
                                if let Some(pvals) = payloads.remove(&v.name) {
                                    if pvals.len() == v.fields.len() {
                                        let mut coerced = Vec::with_capacity(pvals.len());
                                        for (pf, pv) in v.fields.iter().zip(pvals.into_iter()) {
                                            coerced.push(Self::coerce_sym_to_type(
                                                &pf.ty, pv, top_defs,
                                            )?);
                                        }
                                        payloads.insert(v.name.clone(), coerced);
                                    } else {
                                        payloads.insert(v.name.clone(), pvals);
                                    }
                                }
                            }
                        }
                    }
                }
                Ok(SymVal::Enum {
                    enum_name,
                    source_ty: outer_ty,
                    decl_ty: Some(ty.clone()),
                    tag,
                    possible_tags,
                    payloads,
                })
            }
            (
                TypeExpr::Named { name, args, .. },
                SymVal::Record {
                    name: rname,
                    source_ty: prev_src,
                    version,
                    mut fields,
                },
            ) if args.is_empty() => {
                let outer_ty = match ty {
                    TypeExpr::Named {
                        name: orig,
                        args: oargs,
                        ..
                    } if oargs.is_empty() => Some(orig.clone()),
                    _ => prev_src.or_else(|| Some(name.clone())),
                };
                let top_defs = TypeDefs {
                    archives: &empty_archives,
                    ..eff_defs
                };
                let (decl_opt, field_defs) = if let Some(arch) = eff_defs.archives.get(name) {
                    (Some(arch), eff_defs)
                } else if let Some(rec) = eff_defs.records.get(name) {
                    (Some(rec), top_defs)
                } else {
                    (None, top_defs)
                };
                if let Some(decl) = decl_opt {
                    for f in &decl.fields {
                        if let Some(fv) = fields.remove(&f.name) {
                            let coerced = Self::coerce_sym_to_type(&f.ty, fv, field_defs)?;
                            fields.insert(f.name.clone(), coerced);
                        }
                    }
                }
                Ok(SymVal::Record {
                    name: rname,
                    source_ty: outer_ty,
                    version,
                    fields,
                })
            }
            (
                TypeExpr::Named { name, args, .. },
                SymVal::Scalar { sort, term, .. },
            ) if args.is_empty() => {
                let outer_ty = match ty {
                    TypeExpr::Named {
                        name: orig,
                        args: oargs,
                        ..
                    } if oargs.is_empty() => Some(orig.clone()),
                    _ => Some(name.clone()),
                };
                if matches!(sort, ScalarSort::Int(_)) {
                    let kind = ScalarKind::from_name(name)
                        .filter(|k| k.is_int())
                        .unwrap_or(ScalarKind::I64);
                    Ok(SymVal::Scalar {
                        sort: ScalarSort::Int(kind),
                        source_ty: outer_ty,
                        frontend_kind: Some(kind),
                        term,
                    })
                } else {
                    Ok(SymVal::Scalar {
                        sort,
                        source_ty: outer_ty,
                        frontend_kind: None,
                        term,
                    })
                }
            }
            (_, other) => Ok(other),
        }
    }

    /// Recursively splices V1's surviving field writes (`cur_v1`) into `reup_v2` (retaining any
    /// V2-only added nested fields or appended tuple/variant elements from `reup_v2`), returning
    /// `(merged_v2_val, eq_clauses)` where `eq_clauses` require every surviving non-`allow_loss`
    /// slot in `reup_v2` to preserve `cur_v1`.
    #[allow(clippy::too_many_arguments)]
    fn splice_v1_write_into_v2(
        &mut self,
        cur_v1: &SymVal,
        reup_v2: &SymVal,
        ty1: &TypeExpr,
        v1_defs: TypeDefs<'_>,
        ty2: &TypeExpr,
        v2_defs: TypeDefs<'_>,
        slot_prefix: &[String],
        v1_allowed_loss_paths: &BTreeSet<Vec<String>>,
        visiting: &mut BTreeSet<(String, String)>,
    ) -> Result<(SymVal, Vec<String>), String> {
        if !slot_prefix.is_empty() && slot_path_covered(slot_prefix, v1_allowed_loss_paths) {
            return Ok((reup_v2.clone(), Vec::new()));
        }
        let b1 = resolve_alias_base(ty1, v1_defs.aliases)?;
        let b2 = resolve_alias_base(ty2, v2_defs.aliases)?;
        match (b1, b2, cur_v1, reup_v2) {
            (
                TypeExpr::Tuple(a, _),
                TypeExpr::Tuple(b, _),
                SymVal::Tuple { elems: ce, .. },
                SymVal::Tuple {
                    source_ty: rs,
                    elems: re,
                },
            ) if a.len() == ce.len() && b.len() == re.len() => {
                let shared = a.len().min(b.len());
                let mut merged = Vec::with_capacity(b.len());
                let mut eqs = Vec::new();
                for idx in 0..shared {
                    let mut sp = slot_prefix.to_vec();
                    sp.push(format!(".{idx}"));
                    let (m, sub) = self.splice_v1_write_into_v2(
                        &ce[idx],
                        &re[idx],
                        &a[idx],
                        v1_defs,
                        &b[idx],
                        v2_defs,
                        &sp,
                        v1_allowed_loss_paths,
                        visiting,
                    )?;
                    merged.push(m);
                    eqs.extend(sub);
                }
                for rv in &re[shared..] {
                    merged.push(rv.clone());
                }
                Ok((
                    SymVal::Tuple {
                        source_ty: rs.clone(),
                        elems: merged,
                    },
                    eqs,
                ))
            }
            (
                _,
                _,
                SymVal::Enum {
                    enum_name: cen,
                    tag: ctag,
                    possible_tags: cpt,
                    payloads: cpl,
                    ..
                },
                SymVal::Enum {
                    enum_name: ren,
                    tag: rtag,
                    possible_tags: rpt,
                    payloads: rpl,
                    ..
                },
            ) => {
                if let (Some(i1), Some(i2)) = (option_inner_type(b1), option_inner_type(b2)) {
                    if cen != "Option" || ren != "Option" {
                        return Ok((reup_v2.clone(), Vec::new()));
                    }
                    let none_tag = self.tag_of("Option", "None");
                    let some_tag = self.tag_of("Option", "Some");
                    let mut sp_some = slot_prefix.to_vec();
                    sp_some.push("Some".into());
                    let some_exempt = slot_path_covered(&sp_some, v1_allowed_loss_paths);
                    let mut sp_none = slot_prefix.to_vec();
                    sp_none.push("None".into());
                    let none_exempt = slot_path_covered(&sp_none, v1_allowed_loss_paths);
                    let mut eqs = Vec::new();
                    let mut merged_payloads = rpl.clone();
                    let mut merged_tag = rtag.clone();
                    let mut merged_possible = rpt.clone();
                    if !none_exempt && cpt.contains(&none_tag) {
                        if rtag != ctag {
                            eqs.push(format!("(=> (= {ctag} {none_tag}) (= {rtag} {none_tag}))"));
                        }
                        merged_tag = format!("(ite (= {ctag} {none_tag}) {none_tag} {merged_tag})");
                        merged_possible.insert(none_tag);
                    }
                    if !some_exempt && cpt.contains(&some_tag) {
                        if rtag != ctag {
                            eqs.push(format!("(=> (= {ctag} {some_tag}) (= {rtag} {some_tag}))"));
                        }
                        merged_tag = format!("(ite (= {ctag} {some_tag}) {some_tag} {merged_tag})");
                        merged_possible.insert(some_tag);
                        if let Some(cp) = cpl.get("Some") {
                            if cp.len() == 1 {
                                let has_reup_some = rpl.get("Some").is_some_and(|v| v.len() == 1);
                                let reup_inner = if has_reup_some {
                                    rpl["Some"][0].clone()
                                } else {
                                    self.fresh_sym_for_type(i2, v2_defs)?
                                };
                                let (m_inner, sub_eqs) = self.splice_v1_write_into_v2(
                                    &cp[0],
                                    &reup_inner,
                                    i1,
                                    v1_defs,
                                    i2,
                                    v2_defs,
                                    &sp_some,
                                    v1_allowed_loss_paths,
                                    visiting,
                                )?;
                                merged_payloads.insert("Some".into(), vec![m_inner]);
                                if has_reup_some && !sub_eqs.is_empty() {
                                    eqs.push(format!(
                                        "(=> (= {ctag} {some_tag}) {})",
                                        conjoin(&sub_eqs)
                                    ));
                                }
                            }
                        }
                    }
                    let (final_tag, final_possible) = if !none_exempt && !some_exempt {
                        (ctag.clone(), cpt.clone())
                    } else {
                        (merged_tag, merged_possible)
                    };
                    return Ok((
                        SymVal::Enum {
                            enum_name: "Option".into(),
                            source_ty: None,
                            decl_ty: None,
                            tag: final_tag,
                            possible_tags: final_possible,
                            payloads: merged_payloads,
                        },
                        eqs,
                    ));
                }
                if let (Some((ok1, err1)), Some((ok2, err2))) =
                    (result_inner_types(b1), result_inner_types(b2))
                {
                    if cen != "Result" || ren != "Result" {
                        return Ok((reup_v2.clone(), Vec::new()));
                    }
                    let mut sp_ok = slot_prefix.to_vec();
                    sp_ok.push("Ok".into());
                    let mut sp_err = slot_prefix.to_vec();
                    sp_err.push("Err".into());
                    let ok_exempt = slot_path_covered(&sp_ok, v1_allowed_loss_paths);
                    let err_exempt = slot_path_covered(&sp_err, v1_allowed_loss_paths);
                    let mut eqs = Vec::new();
                    let mut merged_payloads = rpl.clone();
                    let mut merged_tag = rtag.clone();
                    let mut merged_possible = rpt.clone();
                    for (vname, t1, t2, sp_v, is_exempt) in [
                        ("Ok", ok1, ok2, sp_ok, ok_exempt),
                        ("Err", err1, err2, sp_err, err_exempt),
                    ] {
                        let vt = self.tag_of("Result", vname);
                        if is_exempt || !cpt.contains(&vt) {
                            continue;
                        }
                        merged_possible.insert(vt);
                        if rtag != ctag {
                            eqs.push(format!("(=> (= {ctag} {vt}) (= {rtag} {vt}))"));
                        }
                        merged_tag = format!("(ite (= {ctag} {vt}) {vt} {merged_tag})");
                        if let Some(cp) = cpl.get(vname) {
                            if cp.len() == 1 {
                                let has_reup = rpl.get(vname).is_some_and(|v| v.len() == 1);
                                let reup_inner = if has_reup {
                                    rpl[vname][0].clone()
                                } else {
                                    self.fresh_sym_for_type(t2, v2_defs)?
                                };
                                let (m_inner, sub_eqs) = self.splice_v1_write_into_v2(
                                    &cp[0],
                                    &reup_inner,
                                    t1,
                                    v1_defs,
                                    t2,
                                    v2_defs,
                                    &sp_v,
                                    v1_allowed_loss_paths,
                                    visiting,
                                )?;
                                merged_payloads.insert(vname.into(), vec![m_inner]);
                                if has_reup && !sub_eqs.is_empty() {
                                    eqs.push(format!(
                                        "(=> (= {ctag} {vt}) {})",
                                        conjoin(&sub_eqs)
                                    ));
                                }
                            }
                        }
                    }
                    let (final_tag, final_possible) = if !ok_exempt && !err_exempt {
                        (ctag.clone(), cpt.clone())
                    } else {
                        (merged_tag, merged_possible)
                    };
                    return Ok((
                        SymVal::Enum {
                            enum_name: "Result".into(),
                            source_ty: None,
                            decl_ty: None,
                            tag: final_tag,
                            possible_tags: final_possible,
                            payloads: merged_payloads,
                        },
                        eqs,
                    ));
                }
                if let (
                    TypeExpr::Named {
                        name: n1, args: a1, ..
                    },
                    TypeExpr::Named {
                        name: n2, args: a2, ..
                    },
                ) = (b1, b2)
                {
                    if a1.is_empty() && a2.is_empty() && cen == n1 && ren == n2 {
                        let key = (n1.clone(), n2.clone());
                        if !visiting.insert(key.clone()) {
                            return Ok((reup_v2.clone(), Vec::new()));
                        }
                        let res = if let (Some(e1), Some(e2)) =
                            (v1_defs.enums.get(n1), v2_defs.enums.get(n2))
                        {
                            let v2_map: BTreeMap<&str, _> =
                                e2.variants.iter().map(|v| (v.name.as_str(), v)).collect();
                            let mut eqs = Vec::new();
                            let mut merged_payloads = rpl.clone();
                            let mut merged_possible_tags = BTreeSet::new();
                            let mut tag_map_expr = rtag.clone();
                            let mut any_exempt = false;
                            for v1 in &e1.variants {
                                let vt1 = self.tag_of(n1, &v1.name);
                                if !cpt.contains(&vt1) {
                                    continue;
                                }
                                let mut sp_v = slot_prefix.to_vec();
                                sp_v.push(v1.name.clone());
                                if slot_path_covered(&sp_v, v1_allowed_loss_paths) {
                                    any_exempt = true;
                                    continue;
                                }
                                let Some(v2) = v2_map.get(v1.name.as_str()) else {
                                    any_exempt = true;
                                    continue;
                                };
                                let vt2 = self.tag_of(n2, &v2.name);
                                merged_possible_tags.insert(vt2);
                                tag_map_expr =
                                    format!("(ite (= {ctag} {vt1}) {vt2} {tag_map_expr})");
                                if n1 != n2 || rtag != ctag {
                                    eqs.push(format!("(=> (= {ctag} {vt1}) (= {rtag} {vt2}))"));
                                }
                                if v2.fields.is_empty() {
                                    continue;
                                }
                                let vf1_by_slot: BTreeMap<String, (usize, &FieldDecl)> = v1
                                    .fields
                                    .iter()
                                    .enumerate()
                                    .map(|(i, f)| (field_identity_key(f), (i, f)))
                                    .collect();
                                let cp_opt = cpl.get(&v1.name).filter(|v| v.len() == v1.fields.len());
                                let has_reup =
                                    rpl.get(&v1.name).is_some_and(|v| v.len() == v2.fields.len());
                                let mut m_vec = Vec::with_capacity(v2.fields.len());
                                let mut v_eqs = Vec::new();
                                for (j, pf2) in v2.fields.iter().enumerate() {
                                    let sub_slot = field_identity_key(pf2);
                                    let reup_item = if has_reup {
                                        rpl[&v1.name][j].clone()
                                    } else {
                                        self.fresh_sym_for_type(&pf2.ty, v2_defs)?
                                    };
                                    if let (Some(cp), Some(&(i, pf1))) =
                                        (cp_opt, vf1_by_slot.get(&sub_slot))
                                    {
                                        let mut sp = sp_v.clone();
                                        sp.push(sub_slot);
                                        let (m_item, sub) = self.splice_v1_write_into_v2(
                                            &cp[i],
                                            &reup_item,
                                            &pf1.ty,
                                            v1_defs,
                                            &pf2.ty,
                                            v2_defs,
                                            &sp,
                                            v1_allowed_loss_paths,
                                            visiting,
                                        )?;
                                        m_vec.push(m_item);
                                        if has_reup {
                                            v_eqs.extend(sub);
                                        }
                                    } else {
                                        m_vec.push(reup_item);
                                    }
                                }
                                merged_payloads.insert(v1.name.clone(), m_vec);
                                if !v_eqs.is_empty() {
                                    eqs.push(format!(
                                        "(=> (= {ctag} {vt1}) {})",
                                        conjoin(&v_eqs)
                                    ));
                                }
                            }
                            for v2 in &e2.variants {
                                merged_possible_tags.insert(self.tag_of(n2, &v2.name));
                            }
                            let (out_tag, out_possible) = if n1 == n2 && !any_exempt {
                                (ctag.clone(), cpt.clone())
                            } else {
                                (tag_map_expr, merged_possible_tags)
                            };
                            Ok((
                                SymVal::Enum {
                                    enum_name: n2.clone(),
                                    source_ty: None,
                                    decl_ty: None,
                                    tag: out_tag,
                                    possible_tags: out_possible,
                                    payloads: merged_payloads,
                                },
                                eqs,
                            ))
                        } else {
                            Ok((reup_v2.clone(), Vec::new()))
                        };
                        visiting.remove(&key);
                        return res;
                    }
                }
                Ok((reup_v2.clone(), Vec::new()))
            }
            (
                TypeExpr::Named {
                    name: n1, args: a1, ..
                },
                TypeExpr::Named {
                    name: n2, args: a2, ..
                },
                SymVal::Record {
                    fields: cfields, ..
                },
                SymVal::Record {
                    version: rver,
                    fields: rfields,
                    ..
                },
            ) if a1.is_empty() && a2.is_empty() => {
                let key = (n1.clone(), n2.clone());
                if !visiting.insert(key.clone()) {
                    return Ok((reup_v2.clone(), Vec::new()));
                }
                let res = if let (Some(r1), Some(r2)) =
                    (v1_defs.records.get(n1), v2_defs.records.get(n2))
                {
                    let f1_map = index_fields_by_identity(r1);
                    let f2_map = index_fields_by_identity(r2);
                    let mut merged_fields = rfields.clone();
                    let mut eqs = Vec::new();
                    for (slot, f1) in &f1_map {
                        if let Some(f2) = f2_map.get(slot) {
                            if let (Some(cf), Some(rf)) =
                                (cfields.get(&f1.name), rfields.get(&f2.name))
                            {
                                let mut sp = slot_prefix.to_vec();
                                sp.push(slot.clone());
                                let (m, sub) = self.splice_v1_write_into_v2(
                                    cf,
                                    rf,
                                    &f1.ty,
                                    v1_defs,
                                    &f2.ty,
                                    v2_defs,
                                    &sp,
                                    v1_allowed_loss_paths,
                                    visiting,
                                )?;
                                merged_fields.insert(f2.name.clone(), m);
                                eqs.extend(sub);
                            }
                        }
                    }
                    Ok((
                        SymVal::Record {
                            name: r2.name.clone(),
                            version: rver.clone(),
                            source_ty: Some(r2.name.clone()),
                            fields: merged_fields,
                        },
                        eqs,
                    ))
                } else {
                    Ok((reup_v2.clone(), Vec::new()))
                };
                visiting.remove(&key);
                res
            }
            (
                TypeExpr::Named {
                    name: n1, args: a1, ..
                },
                TypeExpr::Named {
                    name: n2, args: a2, ..
                },
                SymVal::Scalar {
                    sort: s1,
                    term: ct,
                    ..
                },
                SymVal::Scalar {
                    sort: s2,
                    source_ty: r_src_ty,
                    ..
                },
            ) if a1.is_empty() && a2.is_empty() => {
                if n1 == "Bool" && n2 == "Bool" && *s1 == ScalarSort::Bool && *s2 == ScalarSort::Bool
                {
                    let eq = self.sym_eq(reup_v2, cur_v1)?;
                    return Ok((cur_v1.clone(), vec![eq]));
                }
                if n1 == "Text" && n2 == "Text" && *s1 == ScalarSort::Text && *s2 == ScalarSort::Text
                {
                    let eq = self.sym_eq(reup_v2, cur_v1)?;
                    return Ok((cur_v1.clone(), vec![eq]));
                }
                if let (Some(k1), Some(k2)) =
                    (ScalarKind::from_name(n1), ScalarKind::from_name(n2))
                {
                    if k1.is_int()
                        && k2.is_int()
                        && matches!(s1, ScalarSort::Int(_))
                        && matches!(s2, ScalarSort::Int(_))
                    {
                        let cur_as_v2 = SymVal::Scalar {
                            sort: ScalarSort::Int(k2),
                            source_ty: r_src_ty.clone().or_else(|| Some(n2.clone())),
                            frontend_kind: Some(k2),
                            term: ct.clone(),
                        };
                        let eq = self.sym_eq(reup_v2, &cur_as_v2)?;
                        return Ok((cur_as_v2, vec![eq]));
                    }
                }
                Ok((reup_v2.clone(), Vec::new()))
            }
            _ => Ok((reup_v2.clone(), Vec::new())),
        }
    }

    fn fresh_sym_for_record(
        &mut self,
        rec: &RecordDecl,
        version: Option<&str>,
        defs: TypeDefs<'_>,
    ) -> Result<SymVal, String> {
        let mut sym = self.fresh_sym_for_record_inner(rec, defs, &mut BTreeSet::new())?;
        if let SymVal::Record { version: v, .. } = &mut sym {
            *v = version.map(str::to_string);
        }
        Ok(sym)
    }

    fn fresh_sym_for_record_inner(
        &mut self,
        rec: &RecordDecl,
        defs: TypeDefs<'_>,
        visiting: &mut BTreeSet<String>,
    ) -> Result<SymVal, String> {
        let mut fields = BTreeMap::new();
        for f in &rec.fields {
            let fv = self.fresh_sym_for_type_inner(&f.ty, defs, visiting)?;
            fields.insert(f.name.clone(), fv);
        }
        Ok(SymVal::Record {
            name: rec.name.clone(),
            version: None,
            source_ty: Some(rec.name.clone()),
            fields,
        })
    }

    /// Runs `f` with a fresh obligation buffer and returns the conjunction of all obligations
    /// emitted, restoring the outer `safety_obligations` and `path_cond`.
    fn collect_obligations<F>(&mut self, f: F) -> Result<String, String>
    where
        F: FnOnce(&mut Self) -> Result<(), String>,
    {
        let saved_obligations = std::mem::take(&mut self.safety_obligations);
        let saved_pc = std::mem::replace(&mut self.path_cond, "true".into());
        let res = f(self);
        let collected = std::mem::replace(&mut self.safety_obligations, saved_obligations);
        self.path_cond = saved_pc;
        res?;
        Ok(conjoin(&collected))
    }

    /// Recursively checks that `val` inhabits `ty` under `defs`:
    /// - Enforces all transitive `type` alias refinement predicates
    /// - Enforces integer bit-width domain bounds
    /// - Enforces `Option` / `Result` / user `enum` tag membership (from `defs.enums`!)
    ///   AND recursively validates every active variant's payload types & field predicates
    /// - Enforces nested `record` / `archive` / `tuple` refinements
    /// - Fails closed on any unmodeled type or unmodeled payload type
    fn check_value_against_type(
        &mut self,
        ty: &TypeExpr,
        val: &SymVal,
        defs: TypeDefs<'_>,
        env: &BTreeMap<String, SymVal>,
    ) -> Result<(), String> {
        let empty_archives = BTreeMap::new();
        let top_defs = TypeDefs {
            archives: &empty_archives,
            ..defs
        };

        // 1. Validate transitive type alias predicates (`type Positive = Int64 where self > 0`).
        //    Type aliases are top-level declarations, so their predicates and base types resolve
        //    in top-level scope (`top_defs`), never shadowed by evolution-local `archive`s.
        let mut cur = ty;
        let mut seen = BTreeSet::new();
        let mut eff_defs = defs;
        while let TypeExpr::Named { name, args, .. } = cur {
            if let Some(alias) = eff_defs.aliases.get(name) {
                if !args.is_empty() {
                    return Err(format!(
                        "generic type alias `{}` is not supported in evolution verifier",
                        cur.display_name()
                    ));
                }
                if !seen.insert(alias.name.as_str()) {
                    return Err(format!("recursive type alias `{}`", alias.name));
                }
                if let Some(pred) = &alias.predicate {
                    let mut inner = env.clone();
                    inner.insert("self".into(), val.clone());
                    let test = Self::expect_bool(&self.eval_expr(pred, &inner, top_defs)?)?;
                    self.require(test);
                }
                eff_defs = top_defs;
                cur = &alias.base;
            } else {
                break;
            }
        }

        // 2. Validate underlying structural type and all nested payloads
        match cur {
            TypeExpr::Tuple(elem_tys, _) => {
                let SymVal::Tuple { elems, .. } = val else {
                    return Err(format!(
                        "expected tuple `{}` in evolution verifier",
                        cur.display_name()
                    ));
                };
                if elems.len() != elem_tys.len() {
                    return Err(format!(
                        "tuple arity mismatch for `{}`",
                        cur.display_name()
                    ));
                }
                for (et, ev) in elem_tys.iter().zip(elems.iter()) {
                    self.check_value_against_type(et, ev, eff_defs, env)?;
                }
                Ok(())
            }
            TypeExpr::Named { name, args, .. } if name == "Option" && args.len() == 1 => {
                // Fail closed even on `None` if the inner payload type cannot be modeled.
                self.ensure_type_modeled(&args[0], eff_defs, &mut BTreeSet::new())?;
                let SymVal::Enum {
                    enum_name,
                    tag,
                    possible_tags,
                    payloads,
                    ..
                } = val
                else {
                    return Err(format!("expected `{}` enum value", cur.display_name()));
                };
                if enum_name != "Option" {
                    return Err(format!(
                        "expected `Option` value, found enum `{enum_name}`"
                    ));
                }
                let none_tag = self.tag_of("Option", "None");
                let some_tag = self.tag_of("Option", "Some");
                self.require(format!(
                    "(or (= {} {}) (= {} {}))",
                    tag, none_tag, tag, some_tag
                ));
                if possible_tags.contains(&some_tag) {
                    let Some(pvals) = payloads.get("Some") else {
                        return Err("`Option::Some` value is missing its payload".into());
                    };
                    if pvals.len() != 1 {
                        return Err("`Option::Some` payload arity mismatch".into());
                    }
                    let saved_pc = self.path_cond.clone();
                    self.path_cond =
                        conjoin(&[saved_pc.clone(), format!("(= {} {})", tag, some_tag)]);
                    let res = self.check_value_against_type(&args[0], &pvals[0], eff_defs, env);
                    self.path_cond = saved_pc;
                    res?;
                }
                Ok(())
            }
            TypeExpr::Named { name, args, .. } if name == "Result" && args.len() == 2 => {
                self.ensure_type_modeled(&args[0], eff_defs, &mut BTreeSet::new())?;
                self.ensure_type_modeled(&args[1], eff_defs, &mut BTreeSet::new())?;
                let SymVal::Enum {
                    enum_name,
                    tag,
                    possible_tags,
                    payloads,
                    ..
                } = val
                else {
                    return Err(format!("expected `{}` enum value", cur.display_name()));
                };
                if enum_name != "Result" {
                    return Err(format!(
                        "expected `Result` value, found enum `{enum_name}`"
                    ));
                }
                let ok_tag = self.tag_of("Result", "Ok");
                let err_tag = self.tag_of("Result", "Err");
                self.require(format!(
                    "(or (= {} {}) (= {} {}))",
                    tag, ok_tag, tag, err_tag
                ));
                if possible_tags.contains(&ok_tag) {
                    let Some(pvals) = payloads.get("Ok") else {
                        return Err("`Result::Ok` value is missing its payload".into());
                    };
                    if pvals.len() != 1 {
                        return Err("`Result::Ok` payload arity mismatch".into());
                    }
                    let saved_pc = self.path_cond.clone();
                    self.path_cond =
                        conjoin(&[saved_pc.clone(), format!("(= {} {})", tag, ok_tag)]);
                    let res = self.check_value_against_type(&args[0], &pvals[0], eff_defs, env);
                    self.path_cond = saved_pc;
                    res?;
                }
                if possible_tags.contains(&err_tag) {
                    let Some(pvals) = payloads.get("Err") else {
                        return Err("`Result::Err` value is missing its payload".into());
                    };
                    if pvals.len() != 1 {
                        return Err("`Result::Err` payload arity mismatch".into());
                    }
                    let saved_pc = self.path_cond.clone();
                    self.path_cond =
                        conjoin(&[saved_pc.clone(), format!("(= {} {})", tag, err_tag)]);
                    let res = self.check_value_against_type(&args[1], &pvals[0], eff_defs, env);
                    self.path_cond = saved_pc;
                    res?;
                }
                Ok(())
            }
            TypeExpr::Named { name, args, .. } if args.is_empty() => {
                if name == "Bool" {
                    return match val {
                        SymVal::Scalar {
                            sort: ScalarSort::Bool,
                            ..
                        } => Ok(()),
                        _ => Err("expected `Bool` value".into()),
                    };
                }
                if name == "Text" {
                    return match val {
                        SymVal::Scalar {
                            sort: ScalarSort::Text,
                            ..
                        } => Ok(()),
                        _ => Err("expected `Text` value".into()),
                    };
                }
                if let Some(kind) = ScalarKind::from_name(name).filter(|k| k.is_int()) {
                    return match val {
                        SymVal::Scalar {
                            sort: ScalarSort::Int(_),
                            term,
                            ..
                        } => {
                            self.require(int_domain(kind, term));
                            Ok(())
                        }
                        _ => Err(format!("expected `{}` integer value", name)),
                    };
                }
                if ScalarKind::from_name(name).is_some_and(|k| k.is_float()) {
                    return Err(format!(
                        "floating-point field type `{}` is not yet supported in evolution lens SMT",
                        name
                    ));
                }
                if let Some(arch) = eff_defs.archives.get(name).cloned() {
                    return self.check_record_value(&arch, None, val, eff_defs);
                }
                if let Some(rec) = eff_defs.records.get(name).cloned() {
                    // Top-level records resolve their field types in top-level scope (`top_defs`),
                    // never shadowed by evolution-local `archive` declarations.
                    return self.check_record_value(&rec, None, val, top_defs);
                }
                if let Some(ed) = eff_defs.enums.get(name).cloned() {
                    let SymVal::Enum {
                        enum_name,
                        tag,
                        possible_tags,
                        payloads,
                        ..
                    } = val
                    else {
                        return Err(format!("expected enum `{}` value", name));
                    };
                    if enum_name != name {
                        return Err(format!(
                            "expected enum `{name}` value, found enum `{enum_name}`"
                        ));
                    }
                    let mut tag_disj = Vec::new();
                    for v in &ed.variants {
                        let vt = self.tag_of(name, &v.name);
                        tag_disj.push(format!("(= {} {})", tag, vt));
                        for pf in &v.fields {
                            self.ensure_type_modeled(&pf.ty, top_defs, &mut BTreeSet::new())?;
                        }
                        if possible_tags.contains(&vt) {
                            let pvals: &[SymVal] = if v.fields.is_empty() {
                                if payloads.get(&v.name).is_some_and(|p| !p.is_empty()) {
                                    return Err(format!(
                                        "enum variant `{}.{}` takes no payload",
                                        name, v.name
                                    ));
                                }
                                &[]
                            } else {
                                let Some(pv) = payloads.get(&v.name) else {
                                    return Err(format!(
                                        "enum variant `{}.{}` is missing payload",
                                        name, v.name
                                    ));
                                };
                                if pv.len() != v.fields.len() {
                                    return Err(format!(
                                        "enum variant `{}.{}` payload arity mismatch",
                                        name, v.name
                                    ));
                                }
                                pv.as_slice()
                            };
                            if !v.fields.is_empty() || v.predicate.is_some() {
                                let saved_pc = self.path_cond.clone();
                                self.path_cond =
                                    conjoin(&[saved_pc.clone(), format!("(= {} {})", tag, vt)]);
                                let mut v_env = env.clone();
                                let mut v_record_fields = BTreeMap::new();
                                for (pf, pv) in v.fields.iter().zip(pvals.iter()) {
                                    v_env.insert(pf.name.clone(), pv.clone());
                                    v_record_fields.insert(pf.name.clone(), pv.clone());
                                }
                                let check_res = (|| -> Result<(), String> {
                                    for (pf, pv) in v.fields.iter().zip(pvals.iter()) {
                                        self.check_value_against_type(
                                            &pf.ty, pv, top_defs, &v_env,
                                        )?;
                                        if let Some(pred) = &pf.predicate {
                                            let mut local = v_env.clone();
                                            local.insert("self".into(), pv.clone());
                                            let test = Self::expect_bool(
                                                &self.eval_expr(pred, &local, top_defs)?,
                                            )?;
                                            self.require(test);
                                        }
                                    }
                                    if let Some(vpred) = &v.predicate {
                                        let mut local = v_env.clone();
                                        let self_val = if v.fields.is_empty() {
                                            val.clone()
                                        } else {
                                            SymVal::Record {
                                                name: v.name.clone(),
                                                version: None,
                                                source_ty: Some(v.name.clone()),
                                                fields: v_record_fields,
                                            }
                                        };
                                        local.insert("self".into(), self_val);
                                        let test = Self::expect_bool(
                                            &self.eval_expr(vpred, &local, top_defs)?,
                                        )?;
                                        self.require(test);
                                    }
                                    Ok(())
                                })();
                                self.path_cond = saved_pc;
                                check_res?;
                            }
                        }
                    }
                    if tag_disj.is_empty() {
                        self.require("false".into());
                    } else if tag_disj.len() == 1 {
                        self.require(tag_disj.remove(0));
                    } else {
                        self.require(format!("(or {})", tag_disj.join(" ")));
                    }
                    return Ok(());
                }
                Err(format!(
                    "unmodeled type `{}` in evolution verifier",
                    cur.display_name()
                ))
            }
            _ => Err(format!(
                "unmodeled type `{}` in evolution verifier",
                cur.display_name()
            )),
        }
    }

    fn check_record_value(
        &mut self,
        rec: &RecordDecl,
        expected_ver: Option<&str>,
        val: &SymVal,
        defs: TypeDefs<'_>,
    ) -> Result<(), String> {
        let SymVal::Record {
            name,
            version,
            fields,
            ..
        } = val
        else {
            return Err(format!("expected record value for `{}`", rec.name));
        };
        if name != &rec.name {
            return Err(format!(
                "expected record `{}`, found `{}`",
                rec.name, name
            ));
        }
        if let Some(got_ver) = version {
            match expected_ver {
                Some(want_ver) if got_ver != want_ver => {
                    return Err(format!(
                        "expected record `{}@{}`, found `{}@{}`",
                        rec.name, want_ver, name, got_ver
                    ));
                }
                None => {
                    return Err(format!(
                        "unexpected version tag `@{}` on record `{}`",
                        got_ver, name
                    ));
                }
                Some(_) => {}
            }
        }
        let mut env = BTreeMap::new();
        for f in &rec.fields {
            let fv = fields.get(&f.name).ok_or_else(|| {
                format!(
                    "constructed record `{}` is missing required field `{}`",
                    rec.name, f.name
                )
            })?;
            env.insert(f.name.clone(), fv.clone());
        }
        if fields.len() != rec.fields.len() {
            for k in fields.keys() {
                if !env.contains_key(k) {
                    return Err(format!(
                        "constructed record `{}` has unexpected field `{}`",
                        rec.name, k
                    ));
                }
            }
        }
        for f in &rec.fields {
            let fv = env[&f.name].clone();
            self.check_value_against_type(&f.ty, &fv, defs, &env)?;
            if let Some(pred) = &f.predicate {
                let mut local = env.clone();
                local.insert("self".into(), fv);
                let test = Self::expect_bool(&self.eval_expr(pred, &local, defs)?)?;
                self.require(test);
            }
        }
        env.insert("self".into(), val.clone());
        for pred in &rec.where_clauses {
            let test = Self::expect_bool(&self.eval_expr(pred, &env, defs)?)?;
            self.require(test);
        }
        Ok(())
    }

    fn format_sym_val(&self, ce: &BTreeMap<String, String>, val: &SymVal) -> Option<String> {
        match val {
            SymVal::Scalar { term, .. } => ce.get(term).cloned(),
            SymVal::Enum { tag, payloads, .. } => {
                let raw = ce.get(tag).map(|s| s.as_str()).unwrap_or(tag.as_str());
                let tag_num: i64 = raw.trim().parse().ok()?;
                if let Some(vname) = self.tag_names.get(&tag_num) {
                    if let Some(pvals) = payloads.get(vname) {
                        if !pvals.is_empty() {
                            let formatted: Vec<String> = pvals
                                .iter()
                                .map(|pv| {
                                    self.format_sym_val(ce, pv)
                                        .unwrap_or_else(|| "?".into())
                                })
                                .collect();
                            return Some(format!("{}({})", vname, formatted.join(", ")));
                        }
                    }
                    Some(vname.clone())
                } else {
                    Some(raw.to_string())
                }
            }
            SymVal::Record { fields, .. } => {
                let parts: Vec<String> = fields
                    .iter()
                    .filter_map(|(k, v)| self.format_sym_val(ce, v).map(|fv| format!("{k} = {fv}")))
                    .collect();
                Some(format!("{{ {} }}", parts.join(", ")))
            }
            SymVal::Tuple { elems, .. } => {
                let parts: Vec<String> = elems
                    .iter()
                    .map(|e| {
                        self.format_sym_val(ce, e)
                            .unwrap_or_else(|| "?".into())
                    })
                    .collect();
                Some(format!("({})", parts.join(", ")))
            }
        }
    }

    fn format_record_counterexample(
        &self,
        ce: &BTreeMap<String, String>,
        rec_val: &SymVal,
    ) -> BTreeMap<String, String> {
        let SymVal::Record { fields, .. } = rec_val else {
            return BTreeMap::new();
        };
        fields
            .iter()
            .filter_map(|(fname, fval)| {
                self.format_sym_val(ce, fval)
                    .map(|rendered| (fname.clone(), rendered))
            })
            .collect()
    }

    fn sym_eq(&mut self, a: &SymVal, b: &SymVal) -> Result<String, String> {
        match (a, b) {
            (
                SymVal::Scalar {
                    sort: sa, term: ta, ..
                },
                SymVal::Scalar {
                    sort: sb, term: tb, ..
                },
            ) => {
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
                    enum_name: ea,
                    tag: ta,
                    possible_tags: pa,
                    payloads: pla,
                    ..
                },
                SymVal::Enum {
                    enum_name: eb,
                    tag: tb,
                    possible_tags: pb,
                    payloads: plb,
                    ..
                },
            ) => {
                if ea != eb {
                    return Err(format!(
                        "cannot compare values of different enums `{ea}` and `{eb}`"
                    ));
                }
                let mut clauses = Vec::new();
                if ta != tb {
                    clauses.push(format!("(= {} {})", ta, tb));
                }
                let shared_tags: BTreeSet<i64> = pa.intersection(pb).copied().collect();
                let mut all_vnames: BTreeSet<String> = pla.keys().cloned().collect();
                all_vnames.extend(plb.keys().cloned());
                for vname in all_vnames {
                    let vt = self.tag_of(ea, &vname);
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
            (
                SymVal::Record {
                    name: na,
                    version: va,
                    fields: fa,
                    ..
                },
                SymVal::Record {
                    name: nb,
                    version: vb,
                    fields: fb,
                    ..
                },
            ) => {
                if na != nb {
                    return Err(format!(
                        "cannot compare values of different record types `{na}` and `{nb}`"
                    ));
                }
                if let (Some(a_ver), Some(b_ver)) = (va, vb) {
                    if a_ver != b_ver {
                        return Err(format!(
                            "cannot compare values of different record versions `{na}@{a_ver}` and `{nb}@{b_ver}`"
                        ));
                    }
                }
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
            (SymVal::Tuple { elems: ta, .. }, SymVal::Tuple { elems: tb, .. }) => {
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

    /// Path-aware structural equality for Law 2 (`down(up(x)) == x`) and Law 3b step 4
    /// (`down(reup(cur)) == cur`) that honors fine-grained nested `allow_loss` slot paths
    /// (e.g. `allow_loss(n.line.token)` or `allow_loss(n.line.Some.token)`) while keeping
    /// every sibling field strictly protected.
    #[allow(clippy::too_many_arguments)]
    fn sym_eq_with_allow_loss(
        &mut self,
        down_val: &SymVal,
        orig_val: &SymVal,
        ty: &TypeExpr,
        defs: TypeDefs<'_>,
        slot_prefix: &[String],
        allowed: &BTreeSet<Vec<String>>,
        visiting: &mut BTreeSet<String>,
    ) -> Result<String, String> {
        if !slot_prefix.is_empty() && slot_path_covered(slot_prefix, allowed) {
            return Ok("true".into());
        }
        let has_nested_allow = allowed
            .iter()
            .any(|p| p.len() > slot_prefix.len() && p.starts_with(slot_prefix));
        if !has_nested_allow {
            return self.sym_eq(down_val, orig_val);
        }
        let empty_archives = BTreeMap::new();
        let top_defs = TypeDefs {
            archives: &empty_archives,
            ..defs
        };
        let base = resolve_alias_base(ty, defs.aliases)?;
        match (base, down_val, orig_val) {
            (
                TypeExpr::Tuple(elems, _),
                SymVal::Tuple { elems: da, .. },
                SymVal::Tuple { elems: ob, .. },
            ) if elems.len() == da.len() && elems.len() == ob.len() => {
                let mut clauses = Vec::new();
                for idx in 0..elems.len() {
                    let mut sp = slot_prefix.to_vec();
                    sp.push(format!(".{idx}"));
                    let eq = self.sym_eq_with_allow_loss(
                        &da[idx],
                        &ob[idx],
                        &elems[idx],
                        defs,
                        &sp,
                        allowed,
                        visiting,
                    )?;
                    if eq != "true" {
                        clauses.push(eq);
                    }
                }
                Ok(conjoin(&clauses))
            }
            (
                _,
                SymVal::Enum {
                    enum_name: ea,
                    tag: ta,
                    payloads: pla,
                    ..
                },
                SymVal::Enum {
                    enum_name: eb,
                    tag: tb,
                    possible_tags: pb,
                    payloads: plb,
                    ..
                },
            ) => {
                if ea != eb {
                    return Err(format!(
                        "cannot compare values of different enums `{ea}` and `{eb}`"
                    ));
                }
                if let Some(inner) = option_inner_type(base) {
                    let none_tag = self.tag_of("Option", "None");
                    let some_tag = self.tag_of("Option", "Some");
                    let mut sp_some = slot_prefix.to_vec();
                    sp_some.push("Some".into());
                    let some_exempt = slot_path_covered(&sp_some, allowed);
                    let mut sp_none = slot_prefix.to_vec();
                    sp_none.push("None".into());
                    let none_exempt = slot_path_covered(&sp_none, allowed);
                    let mut clauses = Vec::new();
                    if !none_exempt && pb.contains(&none_tag) && ta != tb {
                        clauses.push(format!("(=> (= {tb} {none_tag}) (= {ta} {none_tag}))"));
                    }
                    if !some_exempt && pb.contains(&some_tag) {
                        let mut v_clauses = Vec::new();
                        if ta != tb {
                            v_clauses.push(format!("(= {ta} {some_tag})"));
                        }
                        if let (Some(va), Some(vb)) = (pla.get("Some"), plb.get("Some")) {
                            if va.len() == 1 && vb.len() == 1 {
                                let eq = self.sym_eq_with_allow_loss(
                                    &va[0], &vb[0], inner, defs, &sp_some, allowed, visiting,
                                )?;
                                if eq != "true" {
                                    v_clauses.push(eq);
                                }
                            }
                        }
                        if !v_clauses.is_empty() {
                            clauses.push(format!(
                                "(=> (= {tb} {some_tag}) {})",
                                conjoin(&v_clauses)
                            ));
                        }
                    }
                    return Ok(conjoin(&clauses));
                }
                if let Some((ok_ty, err_ty)) = result_inner_types(base) {
                    let mut clauses = Vec::new();
                    for (vname, vty) in [("Ok", ok_ty), ("Err", err_ty)] {
                        let vt = self.tag_of("Result", vname);
                        if !pb.contains(&vt) {
                            continue;
                        }
                        let mut sp_v = slot_prefix.to_vec();
                        sp_v.push(vname.into());
                        if slot_path_covered(&sp_v, allowed) {
                            continue;
                        }
                        let mut v_clauses = Vec::new();
                        if ta != tb {
                            v_clauses.push(format!("(= {ta} {vt})"));
                        }
                        if let (Some(va), Some(vb)) = (pla.get(vname), plb.get(vname)) {
                            if va.len() == 1 && vb.len() == 1 {
                                let eq = self.sym_eq_with_allow_loss(
                                    &va[0], &vb[0], vty, defs, &sp_v, allowed, visiting,
                                )?;
                                if eq != "true" {
                                    v_clauses.push(eq);
                                }
                            }
                        }
                        if !v_clauses.is_empty() {
                            clauses.push(format!("(=> (= {tb} {vt}) {})", conjoin(&v_clauses)));
                        }
                    }
                    return Ok(conjoin(&clauses));
                }
                if let TypeExpr::Named { name, args, .. } = base {
                    if args.is_empty() {
                        if let Some(ed) = defs.enums.get(name).cloned() {
                            if !visiting.insert(name.clone()) {
                                return self.sym_eq(down_val, orig_val);
                            }
                            let mut clauses = Vec::new();
                            for v in &ed.variants {
                                let vt = self.tag_of(&ed.name, &v.name);
                                if !pb.contains(&vt) {
                                    continue;
                                }
                                let mut sp_v = slot_prefix.to_vec();
                                sp_v.push(v.name.clone());
                                if slot_path_covered(&sp_v, allowed) {
                                    continue;
                                }
                                let mut v_clauses = Vec::new();
                                if ta != tb {
                                    v_clauses.push(format!("(= {ta} {vt})"));
                                }
                                if let (Some(va), Some(vb)) = (pla.get(&v.name), plb.get(&v.name)) {
                                    if va.len() == v.fields.len() && vb.len() == v.fields.len() {
                                        for (i, pf) in v.fields.iter().enumerate() {
                                            let mut sp_f = sp_v.clone();
                                            sp_f.push(field_identity_key(pf));
                                            let eq = self.sym_eq_with_allow_loss(
                                                &va[i], &vb[i], &pf.ty, top_defs, &sp_f, allowed,
                                                visiting,
                                            )?;
                                            if eq != "true" {
                                                v_clauses.push(eq);
                                            }
                                        }
                                    }
                                }
                                if !v_clauses.is_empty() {
                                    clauses
                                        .push(format!("(=> (= {tb} {vt}) {})", conjoin(&v_clauses)));
                                }
                            }
                            visiting.remove(name);
                            return Ok(conjoin(&clauses));
                        }
                    }
                }
                self.sym_eq(down_val, orig_val)
            }
            (
                TypeExpr::Named { name, args, .. },
                SymVal::Record {
                    name: na,
                    fields: fa,
                    ..
                },
                SymVal::Record {
                    name: nb,
                    fields: fb,
                    ..
                },
            ) if args.is_empty() && na == name && nb == name => {
                if let Some(r) = defs.records.get(name).cloned() {
                    if !visiting.insert(name.clone()) {
                        return self.sym_eq(down_val, orig_val);
                    }
                    let mut clauses = Vec::new();
                    for sf in &r.fields {
                        let mut sp = slot_prefix.to_vec();
                        sp.push(field_identity_key(sf));
                        if slot_path_covered(&sp, allowed) {
                            continue;
                        }
                        let da_f = fa.get(&sf.name).ok_or_else(|| {
                            format!("missing nested field `{}.{}` in round-trip", r.name, sf.name)
                        })?;
                        let ob_f = fb.get(&sf.name).ok_or_else(|| {
                            format!("missing original field `{}.{}` in round-trip", r.name, sf.name)
                        })?;
                        let eq = self.sym_eq_with_allow_loss(
                            da_f, ob_f, &sf.ty, top_defs, &sp, allowed, visiting,
                        )?;
                        if eq != "true" {
                            clauses.push(eq);
                        }
                    }
                    visiting.remove(name);
                    return Ok(conjoin(&clauses));
                }
                self.sym_eq(down_val, orig_val)
            }
            _ => self.sym_eq(down_val, orig_val),
        }
    }

    /// Reinterprets a 64-bit integer SMT term across branch scalar sorts, matching the raw
    /// 64-bit register representation in Cranelift JIT and LLVM AOT (`llvm_aot.rs:4678, 9406`).
    /// Narrow mismatched target sorts fail closed.
    fn reinterpret_branch_int(
        term: &str,
        from_kind: ScalarKind,
        to_kind: ScalarKind,
    ) -> Result<String, String> {
        if from_kind == to_kind {
            return Ok(term.to_string());
        }
        match (from_kind, to_kind) {
            (ScalarKind::U64, ScalarKind::I64) => Ok(format!(
                "(ite (< {term} 9223372036854775808) {term} (- {term} 18446744073709551616))"
            )),
            (
                ScalarKind::I8 | ScalarKind::I16 | ScalarKind::I32 | ScalarKind::I64,
                ScalarKind::U64,
            ) => Ok(format!(
                "(ite (< {term} 0) (+ {term} 18446744073709551616) {term})"
            )),
            (
                ScalarKind::I8 | ScalarKind::I16 | ScalarKind::I32 | ScalarKind::I64,
                ScalarKind::I64,
            )
            | (
                ScalarKind::U8 | ScalarKind::U16 | ScalarKind::U32,
                ScalarKind::I64 | ScalarKind::U64,
            ) => Ok(term.to_string()),
            _ => Err(format!(
                "branch scalar sort mismatch (`{}` vs `{}`)",
                from_kind.canonical_name(),
                to_kind.canonical_name()
            )),
        }
    }

    /// Resolves the declared payload `TypeExpr`s for `variant` on an enum/Option/Result `TypeExpr`.
    fn enum_variant_payload_tys(
        ty: &TypeExpr,
        variant: &str,
        defs: TypeDefs<'_>,
    ) -> Vec<TypeExpr> {
        let Ok(base) = resolve_alias_base(ty, defs.aliases) else {
            return Vec::new();
        };
        if let Some(inner) = option_inner_type(base) {
            return if variant == "Some" {
                vec![inner.clone()]
            } else {
                Vec::new()
            };
        }
        if let Some((ok_ty, err_ty)) = result_inner_types(base) {
            return match variant {
                "Ok" => vec![ok_ty.clone()],
                "Err" => vec![err_ty.clone()],
                _ => Vec::new(),
            };
        }
        if let TypeExpr::Named { name, args, .. } = base {
            if args.is_empty() {
                if let Some(ed) = defs.enums.get(name) {
                    if let Some(vdecl) = ed.variants.iter().find(|v| v.name == variant) {
                        return vdecl.fields.iter().map(|f| f.ty.clone()).collect();
                    }
                }
            }
        }
        Vec::new()
    }

    /// Selects the branch-merged `decl_ty` matching `lower_interfaces.rs:1208-1217`:
    /// `if` keeps the `then` branch's static type whenever it is not top-level `Any` —
    /// it does NOT fill inner `Any` type arguments (e.g. `Result[Int, Any]` or `Option[Any]`)
    /// from the `else` branch.
    fn merge_decl_ty(primary: Option<TypeExpr>, fallback: Option<TypeExpr>) -> Option<TypeExpr> {
        match primary {
            Some(p) if !matches!(&p, TypeExpr::Named { name, .. } if name == "Any") => Some(p),
            _ => fallback,
        }
    }

    /// Returns true if `val`'s top-level static type is `Any`.
    fn is_sym_static_any(val: &SymVal) -> bool {
        matches!(
            val,
            SymVal::Scalar { source_ty: Some(s), .. }
                | SymVal::Record { source_ty: Some(s), .. }
                | SymVal::Enum { source_ty: Some(s), .. }
                | SymVal::Tuple { source_ty: Some(s), .. }
                if s == "Any"
        )
    }

    /// Adopts the static type & scalar sort (recursively) from `template` onto `val` so `if`/`match`
    /// branch merging preserves BOTH the frontend-inferred expression type (matching
    /// `lower_interfaces.rs:1208-1230`) AND the 64-bit register signedness/interpretation used
    /// by Cranelift JIT and LLVM AOT (`llvm_aot.rs:4678, 9147`). Enforces strict record/enum/tuple
    /// shape agreement across branches so dead branches cannot mask mismatched record layouts.
    fn adopt_source_ty(
        &self,
        val: SymVal,
        template: &SymVal,
        defs: TypeDefs<'_>,
    ) -> Result<SymVal, String> {
        let dummy_any = TypeExpr::Named {
            name: "Any".into(),
            version: None,
            args: Vec::new(),
            span: Span {
                file_id: 0,
                start: 0,
                end: 0,
                line: 0,
                col: 0,
            },
        };
        match (val, template) {
            (
                SymVal::Scalar {
                    sort,
                    source_ty,
                    frontend_kind,
                    term,
                },
                SymVal::Scalar {
                    sort: tmpl_sort,
                    source_ty: tmpl_ty,
                    frontend_kind: tmpl_fk,
                    ..
                },
            ) => {
                let (new_sort, new_term) = match (sort, *tmpl_sort) {
                    (ScalarSort::Int(vk), ScalarSort::Int(tk)) if vk != tk => (
                        ScalarSort::Int(tk),
                        Self::reinterpret_branch_int(&term, vk, tk)?,
                    ),
                    (s, ts) if s == ts => (s, term),
                    _ => return Err("branch scalar sort mismatch".into()),
                };
                Ok(SymVal::Scalar {
                    sort: new_sort,
                    source_ty: tmpl_ty.clone().or(source_ty),
                    frontend_kind: tmpl_fk.or(frontend_kind),
                    term: new_term,
                })
            }
            (
                SymVal::Record {
                    name,
                    version,
                    source_ty,
                    fields,
                },
                SymVal::Record {
                    name: tmpl_name,
                    version: tmpl_ver,
                    source_ty: tmpl_ty,
                    fields: tmpl_fields,
                },
            ) => {
                if name != *tmpl_name {
                    return Err(format!(
                        "record type mismatch across branches: `{tmpl_name}` vs `{name}`"
                    ));
                }
                let merged_ver = match (tmpl_ver.as_deref(), version.as_deref()) {
                    (Some(a), Some(b)) if a != b => {
                        return Err(format!(
                            "record version mismatch across branches: `{tmpl_name}@{a}` vs `{name}@{b}`"
                        ));
                    }
                    (Some(a), None) | (None, Some(a))
                        if self.v1_ver == Some(a) && defs.records.contains_key(&name) =>
                    {
                        return Err(format!(
                            "record version mismatch across branches: `{name}@{a}` vs unversioned `{name}`"
                        ));
                    }
                    (a, b) => a.or(b).map(str::to_string),
                };
                if fields.len() != tmpl_fields.len()
                    || fields.keys().any(|k| !tmpl_fields.contains_key(k))
                {
                    return Err(format!(
                        "record `{name}` field layout mismatch across branches"
                    ));
                }
                let mut new_fields = BTreeMap::new();
                for (k, v) in fields {
                    let tv = tmpl_fields.get(&k).unwrap();
                    new_fields.insert(k, self.adopt_source_ty(v, tv, defs)?);
                }
                let out = SymVal::Record {
                    name,
                    version: merged_ver,
                    source_ty: tmpl_ty.clone().or(source_ty),
                    fields: new_fields,
                };
                if tmpl_ty.as_deref() == Some("Any") {
                    self.adopt_static_ty(out, &dummy_any, defs)
                } else {
                    Ok(out)
                }
            }
            (
                SymVal::Enum {
                    enum_name,
                    source_ty,
                    decl_ty,
                    tag,
                    possible_tags,
                    payloads,
                },
                SymVal::Enum {
                    enum_name: tmpl_enum,
                    source_ty: tmpl_ty,
                    decl_ty: tmpl_decl,
                    payloads: tmpl_payloads,
                    ..
                },
            ) => {
                if enum_name != *tmpl_enum {
                    return Err(format!(
                        "enum type mismatch across branches: `{tmpl_enum}` vs `{enum_name}`"
                    ));
                }
                if tmpl_ty.as_deref() == Some("Any") {
                    return self.adopt_static_ty(
                        SymVal::Enum {
                            enum_name,
                            source_ty,
                            decl_ty,
                            tag,
                            possible_tags,
                            payloads,
                        },
                        &dummy_any,
                        defs,
                    );
                }
                let eff_decl = Self::merge_decl_ty(tmpl_decl.clone(), decl_ty);
                let mut new_payloads = BTreeMap::new();
                for (k, pvals) in payloads {
                    let np = match tmpl_payloads.get(&k) {
                        Some(tpvals) if tpvals.len() == pvals.len() => pvals
                            .into_iter()
                            .zip(tpvals.iter())
                            .map(|(v, tv)| self.adopt_source_ty(v, tv, defs))
                            .collect::<Result<Vec<_>, _>>()?,
                        _ => {
                            if let Some(dt) = eff_decl.as_ref() {
                                let ptys = Self::enum_variant_payload_tys(dt, &k, defs);
                                if ptys.len() == pvals.len() {
                                    pvals
                                        .into_iter()
                                        .zip(ptys.iter())
                                        .map(|(v, pt)| self.adopt_static_ty(v, pt, defs))
                                        .collect::<Result<Vec<_>, _>>()?
                                } else {
                                    pvals
                                }
                            } else {
                                pvals
                            }
                        }
                    };
                    new_payloads.insert(k, np);
                }
                Ok(SymVal::Enum {
                    enum_name,
                    source_ty: tmpl_ty.clone().or(source_ty),
                    decl_ty: eff_decl,
                    tag,
                    possible_tags,
                    payloads: new_payloads,
                })
            }
            (
                SymVal::Tuple { elems, .. },
                SymVal::Tuple {
                    source_ty: tmpl_ty,
                    elems: tmpl_elems,
                },
            ) => {
                if elems.len() != tmpl_elems.len() {
                    return Err("tuple arity mismatch across branches".into());
                }
                let new_elems = elems
                    .into_iter()
                    .zip(tmpl_elems.iter())
                    .map(|(v, tv)| self.adopt_source_ty(v, tv, defs))
                    .collect::<Result<Vec<_>, _>>()?;
                let out = SymVal::Tuple {
                    source_ty: tmpl_ty.clone(),
                    elems: new_elems,
                };
                if tmpl_ty.as_deref() == Some("Any") {
                    self.adopt_static_ty(out, &dummy_any, defs)
                } else {
                    Ok(out)
                }
            }
            _ => Err("incompatible value shapes across branches".into()),
        }
    }

    fn adopt_static_ty(
        &self,
        val: SymVal,
        ty: &TypeExpr,
        defs: TypeDefs<'_>,
    ) -> Result<SymVal, String> {
        let top_name = match ty {
            TypeExpr::Named { name, args, .. } if args.is_empty() && name != "Any" => {
                Some(name.clone())
            }
            _ => None,
        };
        let base = resolve_alias_base(ty, defs.aliases).unwrap_or(ty);
        if matches!(base, TypeExpr::Named { name, .. } if name == "Any") {
            // Preserve runtime sort/value representation, while recursively tagging static
            // dispatch type as `"Any"` so nested `match`/`if`, `.0`, `.field`, and pattern
            // bindings skip `Any` arms identically to `lower_interfaces.rs:646, 1211, 1225`.
            return Ok(match val {
                SymVal::Scalar {
                    sort,
                    frontend_kind,
                    term,
                    ..
                } => SymVal::Scalar {
                    sort,
                    source_ty: Some("Any".into()),
                    frontend_kind,
                    term,
                },
                SymVal::Record {
                    name,
                    version,
                    fields,
                    ..
                } => {
                    let mut new_fields = BTreeMap::new();
                    for (k, fv) in fields {
                        new_fields.insert(k, self.adopt_static_ty(fv, ty, defs)?);
                    }
                    SymVal::Record {
                        name,
                        version,
                        source_ty: Some("Any".into()),
                        fields: new_fields,
                    }
                }
                SymVal::Tuple { elems, .. } => {
                    let new_elems = elems
                        .into_iter()
                        .map(|e| self.adopt_static_ty(e, ty, defs))
                        .collect::<Result<Vec<_>, _>>()?;
                    SymVal::Tuple {
                        source_ty: Some("Any".into()),
                        elems: new_elems,
                    }
                }
                SymVal::Enum {
                    enum_name,
                    tag,
                    possible_tags,
                    payloads,
                    ..
                } => {
                    let mut new_payloads = BTreeMap::new();
                    for (k, pvals) in payloads {
                        let np = pvals
                            .into_iter()
                            .map(|p| self.adopt_static_ty(p, ty, defs))
                            .collect::<Result<Vec<_>, _>>()?;
                        new_payloads.insert(k, np);
                    }
                    SymVal::Enum {
                        enum_name,
                        source_ty: Some("Any".into()),
                        decl_ty: Some(ty.clone()),
                        tag,
                        possible_tags,
                        payloads: new_payloads,
                    }
                }
            });
        }
        match val {
            SymVal::Scalar {
                sort,
                source_ty,
                frontend_kind,
                term,
            } => {
                let expected_sort = field_scalar_sort(ty, defs.aliases).map_err(|_| {
                    format!(
                        "type mismatch across match arms: expected `{}`, found scalar",
                        ty.display_name()
                    )
                })?;
                let (new_sort, new_fk, new_term) = match (sort, expected_sort) {
                    (ScalarSort::Int(vk), ScalarSort::Int(tk)) => {
                        let reinterp = Self::reinterpret_branch_int(&term, vk, tk)?;
                        (ScalarSort::Int(tk), Some(tk), reinterp)
                    }
                    (a, b) if a == b => (a, frontend_kind, term),
                    _ => {
                        return Err(format!(
                            "scalar type mismatch across match arms: `{}`",
                            ty.display_name()
                        ));
                    }
                };
                Ok(SymVal::Scalar {
                    sort: new_sort,
                    source_ty: top_name.or_else(|| source_ty.filter(|s| s != "Any")),
                    frontend_kind: new_fk,
                    term: new_term,
                })
            }
            SymVal::Record {
                name,
                version,
                source_ty,
                fields,
            } => {
                let exp_ver = match base {
                    TypeExpr::Named {
                        name: exp_name,
                        version: exp_ver,
                        ..
                    } if *exp_name == name => {
                        match (exp_ver.as_ref(), version.as_ref()) {
                            (Some(a), Some(b)) if a != b => {
                                return Err(format!(
                                    "record version mismatch across match arms: `{exp_name}@{a}` vs `{name}@{b}`"
                                ));
                            }
                            (Some(a), None) | (None, Some(a))
                                if self.v1_ver == Some(a.as_str())
                                    && defs.records.contains_key(&name) =>
                            {
                                return Err(format!(
                                    "record version mismatch across match arms: `{name}@{a}` vs unversioned `{name}`"
                                ));
                            }
                            _ => {}
                        }
                        exp_ver.as_deref()
                    }
                    _ => {
                        return Err(format!(
                            "record type mismatch across match arms: `{}` vs `{}`",
                            ty.display_name(),
                            name
                        ));
                    }
                };
                let new_fields = if source_ty.as_deref() == Some("Any") {
                    let rec_decl = if exp_ver == self.v1_ver && self.v1_ver.is_some() {
                        self.v1_defs.records.get(&name)
                    } else {
                        defs.records
                            .get(&name)
                            .or_else(|| defs.archives.get(&name))
                            .or_else(|| self.v1_defs.records.get(&name))
                    };
                    if let Some(r) = rec_decl {
                        let mut out = BTreeMap::new();
                        for (k, fv) in fields {
                            if let Some(fdecl) = r.fields.iter().find(|f| f.name == k) {
                                out.insert(k, self.adopt_static_ty(fv, &fdecl.ty, defs)?);
                            } else {
                                out.insert(k, fv);
                            }
                        }
                        out
                    } else {
                        fields
                    }
                } else {
                    fields
                };
                Ok(SymVal::Record {
                    name: name.clone(),
                    version,
                    source_ty: top_name
                        .or_else(|| source_ty.filter(|s| s != "Any"))
                        .or(Some(name)),
                    fields: new_fields,
                })
            }
            SymVal::Tuple { elems, .. } => {
                let TypeExpr::Tuple(etys, _) = base else {
                    return Err(format!(
                        "type mismatch across match arms: expected `{}`, found tuple",
                        ty.display_name()
                    ));
                };
                if etys.len() != elems.len() {
                    return Err(format!(
                        "tuple arity mismatch across match arms: expected `{}`, found {}-tuple",
                        ty.display_name(),
                        elems.len()
                    ));
                }
                let new_elems = elems
                    .into_iter()
                    .zip(etys.iter())
                    .map(|(v, et)| self.adopt_static_ty(v, et, defs))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(SymVal::Tuple {
                    source_ty: top_name,
                    elems: new_elems,
                })
            }
            SymVal::Enum {
                enum_name,
                source_ty,
                decl_ty,
                tag,
                possible_tags,
                payloads,
            } => {
                match base {
                    TypeExpr::Named { name: exp_name, .. } if *exp_name == enum_name => {}
                    _ => {
                        return Err(format!(
                            "enum type mismatch across match arms: `{}` vs `{}`",
                            ty.display_name(),
                            enum_name
                        ));
                    }
                }
                let new_decl = Self::merge_decl_ty(Some(ty.clone()), decl_ty);
                let new_payloads = if let Some(dt) = new_decl.as_ref() {
                    let mut out = BTreeMap::new();
                    for (k, pvals) in payloads {
                        let ptys = Self::enum_variant_payload_tys(dt, &k, defs);
                        let np = if ptys.len() == pvals.len() {
                            pvals
                                .into_iter()
                                .zip(ptys.iter())
                                .map(|(v, pt)| self.adopt_static_ty(v, pt, defs))
                                .collect::<Result<Vec<_>, _>>()?
                        } else {
                            pvals
                        };
                        out.insert(k, np);
                    }
                    out
                } else {
                    payloads
                };
                Ok(SymVal::Enum {
                    enum_name: enum_name.clone(),
                    source_ty: top_name
                        .or_else(|| source_ty.filter(|s| s != "Any"))
                        .or(Some(enum_name)),
                    decl_ty: new_decl,
                    tag,
                    possible_tags,
                    payloads: new_payloads,
                })
            }
        }
    }

    fn sym_source_ty(val: &SymVal) -> Option<String> {
        match val {
            SymVal::Scalar { source_ty, .. }
            | SymVal::Record { source_ty, .. }
            | SymVal::Enum { source_ty, .. }
            | SymVal::Tuple { source_ty, .. } => source_ty.clone(),
        }
    }

    fn sym_static_ty(val: &SymVal) -> Option<TypeExpr> {
        let dummy_span = Span {
            file_id: 0,
            start: 0,
            end: 0,
            line: 0,
            col: 0,
        };
        match val {
            SymVal::Enum {
                decl_ty: Some(dt), ..
            } => Some(dt.clone()),
            SymVal::Enum {
                source_ty,
                enum_name,
                ..
            } => Some(TypeExpr::Named {
                name: source_ty.clone().unwrap_or_else(|| enum_name.clone()),
                version: None,
                args: Vec::new(),
                span: dummy_span,
            }),
            SymVal::Record {
                source_ty,
                name,
                version,
                ..
            } => {
                if source_ty.as_deref() == Some("Any") {
                    return Some(TypeExpr::Named {
                        name: "Any".into(),
                        version: None,
                        args: Vec::new(),
                        span: dummy_span,
                    });
                }
                Some(TypeExpr::Named {
                    name: source_ty.clone().unwrap_or_else(|| name.clone()),
                    version: version.clone(),
                    args: Vec::new(),
                    span: dummy_span,
                })
            }
            SymVal::Scalar {
                sort, source_ty, ..
            } => {
                let name = source_ty.clone().unwrap_or_else(|| match sort {
                    ScalarSort::Int(k) => k.canonical_name().to_string(),
                    ScalarSort::Bool => "Bool".into(),
                    ScalarSort::Text => "Text".into(),
                });
                Some(TypeExpr::Named {
                    name,
                    version: None,
                    args: Vec::new(),
                    span: dummy_span,
                })
            }
            SymVal::Tuple { source_ty, elems } => {
                if source_ty.as_deref() == Some("Any") {
                    return Some(TypeExpr::Named {
                        name: "Any".into(),
                        version: None,
                        args: Vec::new(),
                        span: dummy_span,
                    });
                }
                let elem_tys: Vec<TypeExpr> = elems
                    .iter()
                    .map(|e| {
                        Self::sym_static_ty(e).unwrap_or(TypeExpr::Named {
                            name: "Any".into(),
                            version: None,
                            args: Vec::new(),
                            span: dummy_span,
                        })
                    })
                    .collect();
                Some(TypeExpr::Tuple(elem_tys, dummy_span))
            }
        }
    }

    /// Binds pattern variables' full static `TypeExpr`s (matching `lower_interfaces.rs::bind_pattern_vars`)
    /// so dead/untaken `match` arms — including nested `match` on `Option[RR]` / `Result[RR, Int]` —
    /// preserve complete generic/alias payload types.
    fn bind_pattern_static_tys(
        &self,
        scrutinee_sym: Option<&SymVal>,
        scrutinee_ty: Option<&TypeExpr>,
        pat: &Pattern,
        ty_env: &mut BTreeMap<String, TypeExpr>,
        defs: TypeDefs<'_>,
    ) {
        let sym_ty: Option<TypeExpr> = if scrutinee_ty.is_none() {
            scrutinee_sym.and_then(Self::sym_static_ty)
        } else {
            None
        };
        let eff_scrut_ty = scrutinee_ty.or(sym_ty.as_ref());
        let resolve_variant_payload_tys = |vname: &str| -> Vec<TypeExpr> {
            let (pat_enum, short) = match vname.rsplit_once('.') {
                Some((e, v)) => (Some(e), v),
                None => (None, vname),
            };
            if let Some(st) = eff_scrut_ty {
                if let Ok(base) = resolve_alias_base(st, defs.aliases) {
                    if let Some(inner) = option_inner_type(base) {
                        if short == "Some" {
                            return vec![inner.clone()];
                        }
                        return Vec::new();
                    }
                    if let Some((ok_ty, err_ty)) = result_inner_types(base) {
                        return match short {
                            "Ok" => vec![ok_ty.clone()],
                            "Err" => vec![err_ty.clone()],
                            _ => Vec::new(),
                        };
                    }
                }
            }
            let enum_name: Option<String> = pat_enum
                .map(str::to_string)
                .or_else(|| match scrutinee_sym {
                    Some(SymVal::Enum { enum_name, .. }) => Some(enum_name.clone()),
                    _ => None,
                })
                .or_else(|| {
                    eff_scrut_ty.and_then(|st| {
                        resolve_alias_base(st, defs.aliases).ok().and_then(|b| match b {
                            TypeExpr::Named { name, args, .. } if args.is_empty() => {
                                Some(name.clone())
                            }
                            _ => None,
                        })
                    })
                })
                .or_else(|| self.resolve_unqualified_variant(short).ok().flatten());
            let Some(ename) = enum_name else {
                return Vec::new();
            };
            if let Some(ed) = defs.enums.get(&ename).or_else(|| self.v1_defs.enums.get(&ename)) {
                if let Some(vdecl) = ed.variants.iter().find(|v| v.name == short) {
                    return vdecl.fields.iter().map(|f| f.ty.clone()).collect();
                }
            }
            Vec::new()
        };

        match pat {
            Pattern::Ident(name, _) if name != "_" => {
                if let Some(t) = eff_scrut_ty.cloned() {
                    ty_env.insert(name.clone(), t);
                }
            }
            Pattern::Tuple(subpats, _) => {
                let ty_elems = eff_scrut_ty.and_then(|st| {
                    resolve_alias_base(st, defs.aliases).ok().and_then(|b| match b {
                        TypeExpr::Tuple(elems, _) => Some(elems.as_slice()),
                        _ => None,
                    })
                });
                let sym_elems = match scrutinee_sym {
                    Some(SymVal::Tuple { elems, .. }) => Some(elems.as_slice()),
                    _ => None,
                };
                for (i, sp) in subpats.iter().enumerate() {
                    self.bind_pattern_static_tys(
                        sym_elems.and_then(|e| e.get(i)),
                        ty_elems.and_then(|e| e.get(i)),
                        sp,
                        ty_env,
                        defs,
                    );
                }
            }
            Pattern::Variant {
                name,
                binding: Some(bn),
                ..
            } if bn != "_" => {
                let ptys = resolve_variant_payload_tys(name);
                let short = name.rsplit_once('.').map(|(_, v)| v).unwrap_or(name.as_str());
                let sym_p0 = match scrutinee_sym {
                    Some(SymVal::Enum { payloads, .. }) => payloads.get(short).and_then(|v| v.first()),
                    _ => None,
                };
                let t = ptys
                    .first()
                    .cloned()
                    .or_else(|| sym_p0.and_then(Self::sym_static_ty))
                    .unwrap_or(TypeExpr::Named {
                        name: "Any".into(),
                        version: None,
                        args: Vec::new(),
                        span: Span {
                            file_id: 0,
                            start: 0,
                            end: 0,
                            line: 0,
                            col: 0,
                        },
                    });
                ty_env.insert(bn.clone(), t);
            }
            Pattern::VariantMulti { name, patterns, .. } => {
                let ptys = resolve_variant_payload_tys(name);
                let short = name.rsplit_once('.').map(|(_, v)| v).unwrap_or(name.as_str());
                let sym_ps = match scrutinee_sym {
                    Some(SymVal::Enum { payloads, .. }) => payloads.get(short).map(|v| v.as_slice()),
                    _ => None,
                };
                for (i, sp) in patterns.iter().enumerate() {
                    self.bind_pattern_static_tys(
                        sym_ps.and_then(|v| v.get(i)),
                        ptys.get(i),
                        sp,
                        ty_env,
                        defs,
                    );
                }
            }
            _ => {}
        }
    }

    /// Static `TypeExpr` inference matching `lower_interfaces.rs::infer_expr_ty` so dead/untaken
    /// `match` arms (including nested `match` on generic `Option[T]` / `Result[T, E]`, bitwise
    /// operations, and versioned records) preserve exact types. Returns `Ok(Any)` ONLY when
    /// `lower_interfaces.rs` itself infers `Any`; unrecognized/unsupported expressions return `Err`
    /// so `eval_match` fails closed instead of silently falling through to a later arm.
    fn infer_expr_static_ty(
        &self,
        expr: &Expr,
        ty_env: &BTreeMap<String, TypeExpr>,
        defs: TypeDefs<'_>,
    ) -> Result<TypeExpr, String> {
        let mk_named = |name: &str| TypeExpr::Named {
            name: name.to_string(),
            version: None,
            args: Vec::new(),
            span: expr.span,
        };
        let is_any = |ty: &TypeExpr| matches!(ty, TypeExpr::Named { name, .. } if name == "Any");
        let is_scalar = |ty: &TypeExpr| {
            resolve_alias_base(ty, defs.aliases)
                .ok()
                .is_some_and(|b| matches!(b, TypeExpr::Named { name, args, .. } if args.is_empty() && ScalarKind::from_name(name).is_some()))
        };
        match &expr.kind {
            ExprKind::Int(_) => Ok(mk_named("Int")),
            ExprKind::Float(_) => Ok(mk_named("Float")),
            ExprKind::Bool(_) => Ok(mk_named("Bool")),
            ExprKind::Str(_) => Ok(mk_named("Text")),
            ExprKind::Ident(s) => {
                if s == "None" {
                    return Ok(TypeExpr::Named {
                        name: "Option".into(),
                        version: None,
                        args: vec![mk_named("Any")],
                        span: expr.span,
                    });
                }
                if let Some(t) = ty_env.get(s) {
                    return Ok(t.clone());
                }
                if let Some(en) = self.resolve_unqualified_variant(s)? {
                    return Ok(mk_named(&en));
                }
                Err(format!(
                    "cannot statically determine type of identifier `{s}` in match arm"
                ))
            }
            ExprKind::RecordLit {
                name,
                version,
                fields,
            } => {
                let resolved_ver = if let Some(ver) = version {
                    Some(ver.clone())
                } else if defs.archives.contains_key(name) {
                    None
                } else if let Some(rec) = defs.records.get(name) {
                    let is_evolve = rec.attrs.iter().any(|a| a.name == "evolve.schema");
                    if rec.fields.len() == fields.len()
                        && rec
                            .fields
                            .iter()
                            .all(|f| fields.iter().any(|(fnm, _)| fnm == &f.name))
                    {
                        if is_evolve {
                            self.v2_ver.map(str::to_string)
                        } else {
                            None
                        }
                    } else if self.allow_v1_unversioned_records {
                        if let Some(v1_rec) = self.v1_defs.records.get(name) {
                            if v1_rec.attrs.iter().any(|a| a.name == "evolve.schema") {
                                self.v1_ver.map(str::to_string)
                            } else {
                                None
                            }
                        } else if is_evolve {
                            self.v2_ver.map(str::to_string)
                        } else {
                            None
                        }
                    } else if is_evolve {
                        self.v2_ver.map(str::to_string)
                    } else {
                        None
                    }
                } else if self.allow_v1_unversioned_records {
                    self.v1_defs
                        .records
                        .get(name)
                        .filter(|r| r.attrs.iter().any(|a| a.name == "evolve.schema"))
                        .and_then(|_| self.v1_ver.map(str::to_string))
                } else {
                    None
                };
                for (_, fexpr) in fields {
                    self.infer_expr_static_ty(fexpr, ty_env, defs)?;
                }
                Ok(TypeExpr::Named {
                    name: name.clone(),
                    version: resolved_ver,
                    args: Vec::new(),
                    span: expr.span,
                })
            }
            ExprKind::Tuple(es) => {
                let mut elem_tys = Vec::with_capacity(es.len());
                for e in es {
                    elem_tys.push(self.infer_expr_static_ty(e, ty_env, defs)?);
                }
                Ok(TypeExpr::Tuple(elem_tys, expr.span))
            }
            ExprKind::TupleIndex { target, index } => {
                let tt = self.infer_expr_static_ty(target, ty_env, defs)?;
                if is_any(&tt) {
                    return Ok(mk_named("Any"));
                }
                if let Ok(TypeExpr::Tuple(elems, _)) = resolve_alias_base(&tt, defs.aliases) {
                    if let Some(et) = elems.get(*index) {
                        return Ok(et.clone());
                    }
                }
                Err(format!(
                    "cannot statically determine tuple index `.{index}` type on `{}` in match arm",
                    tt.display_name()
                ))
            }
            ExprKind::Cast { expr: inner, ty } => {
                self.infer_expr_static_ty(inner, ty_env, defs)?;
                Ok(ty.clone())
            }
            ExprKind::Unary {
                op: UnOp::Not,
                expr: inner,
            } => {
                self.infer_expr_static_ty(inner, ty_env, defs)?;
                Ok(mk_named("Bool"))
            }
            ExprKind::Unary {
                op: UnOp::Neg | UnOp::BitNot,
                expr: inner,
            } => {
                let it = self.infer_expr_static_ty(inner, ty_env, defs)?;
                if is_scalar(&it) {
                    Ok(it)
                } else {
                    Ok(mk_named("Int"))
                }
            }
            ExprKind::Binary { op, left, right } => match op {
                BinOp::Concat => {
                    self.infer_expr_static_ty(left, ty_env, defs)?;
                    self.infer_expr_static_ty(right, ty_env, defs)?;
                    Ok(mk_named("Text"))
                }
                BinOp::Eq
                | BinOp::Ne
                | BinOp::Lt
                | BinOp::Le
                | BinOp::Gt
                | BinOp::Ge
                | BinOp::And
                | BinOp::Or
                | BinOp::Implies => {
                    self.infer_expr_static_ty(left, ty_env, defs)?;
                    self.infer_expr_static_ty(right, ty_env, defs)?;
                    Ok(mk_named("Bool"))
                }
                BinOp::MatMul => Err("matrix multiplication operator `@` is not supported in evolution lenses".into()),
                BinOp::Add
                | BinOp::Sub
                | BinOp::Mul
                | BinOp::Div
                | BinOp::Mod
                | BinOp::BitAnd
                | BinOp::BitOr
                | BinOp::BitXor
                | BinOp::Shl
                | BinOp::Shr => {
                    // Matches `lower_interfaces.rs:706-723`!
                    let lt = self.infer_expr_static_ty(left, ty_env, defs)?;
                    let rt = self.infer_expr_static_ty(right, ty_env, defs)?;
                    if matches!(left.kind, ExprKind::Int(_) | ExprKind::Float(_)) && is_scalar(&rt)
                    {
                        Ok(rt)
                    } else if is_scalar(&lt) {
                        Ok(lt)
                    } else {
                        Ok(mk_named("Int"))
                    }
                }
            },
            ExprKind::Field { target, field } => {
                if let ExprKind::Ident(ename) = &target.kind {
                    if !ty_env.contains_key(ename) {
                        if let Some(variants) = self.known_enum_variants.get(ename) {
                            if !variants.contains(field) {
                                return Err(format!("enum `{ename}` has no variant `{field}`"));
                            }
                            return Ok(mk_named(ename));
                        }
                    }
                }
                let tty = self.infer_expr_static_ty(target, ty_env, defs)?;
                if is_any(&tty) {
                    return Ok(mk_named("Any"));
                }
                if let Ok(TypeExpr::Named {
                    name: base,
                    version: rec_ver,
                    args,
                    ..
                }) = resolve_alias_base(&tty, defs.aliases)
                {
                    if args.is_empty() {
                        let rec_decl = if rec_ver.as_deref() == self.v1_ver && self.v1_ver.is_some()
                        {
                            self.v1_defs.records.get(base)
                        } else {
                            defs.records
                                .get(base)
                                .or_else(|| defs.archives.get(base))
                                .or_else(|| self.v1_defs.records.get(base))
                        };
                        if let Some(r) = rec_decl {
                            if let Some(f) = r.fields.iter().find(|f| f.name == *field) {
                                return Ok(f.ty.clone());
                            }
                        }
                    }
                }
                Err(format!(
                    "cannot statically determine field `.{field}` type on `{}` in match arm",
                    tty.display_name()
                ))
            }
            ExprKind::Call { callee, args } => match &callee.kind {
                ExprKind::Ident(cname) => {
                    // User-defined pure functions take precedence over unqualified builtin/enum
                    // variants in BOTH static type inference and runtime execution (unified with
                    // `checker.rs`, `lower_interfaces.rs`, Cranelift `lib.rs`, and `llvm_aot.rs`).
                    if let Some(f) = defs.pure_fns.get(cname) {
                        if f.params.len() != args.len() {
                            return Err(format!(
                                "function `{cname}` expects {} argument(s), found {} (matches E0202)",
                                f.params.len(),
                                args.len()
                            ));
                        }
                        for a in args {
                            self.infer_expr_static_ty(&a.value, ty_env, defs)?;
                        }
                        return Ok(f.ret_ty.clone().unwrap_or_else(|| mk_named("Any")));
                    }
                    if args.len() == 1 {
                        if cname == "Some" {
                            let inner = self.infer_expr_static_ty(&args[0].value, ty_env, defs)?;
                            return Ok(TypeExpr::Named {
                                name: "Option".into(),
                                version: None,
                                args: vec![inner],
                                span: expr.span,
                            });
                        }
                        if cname == "Ok" {
                            let inner = self.infer_expr_static_ty(&args[0].value, ty_env, defs)?;
                            return Ok(TypeExpr::Named {
                                name: "Result".into(),
                                version: None,
                                args: vec![inner, mk_named("Any")],
                                span: expr.span,
                            });
                        }
                        if cname == "Err" {
                            let inner = self.infer_expr_static_ty(&args[0].value, ty_env, defs)?;
                            return Ok(TypeExpr::Named {
                                name: "Result".into(),
                                version: None,
                                args: vec![mk_named("Any"), inner],
                                span: expr.span,
                            });
                        }
                    }
                    if cname == "None" {
                        return Err(
                            "`None` is a unit value, not a callable constructor (matches E0201); write `None` instead of `None()`"
                                .into(),
                        );
                    }
                    if cname == "Some" {
                        return Err(format!(
                            "builtin constructor `Option.Some` expects 1 argument(s), found {} (matches E0202)",
                            args.len()
                        ));
                    }
                    if cname == "Ok" || cname == "Err" {
                        return Err(format!(
                            "builtin constructor `Result.{cname}` expects 1 argument(s), found {} (matches E0202)",
                            args.len()
                        ));
                    }
                    if let Some(en) = self.resolve_unqualified_variant(cname)? {
                        for a in args {
                            self.infer_expr_static_ty(&a.value, ty_env, defs)?;
                        }
                        return Ok(mk_named(&en));
                    }
                    Err(format!(
                        "cannot statically determine return type of call `{cname}` in match arm"
                    ))
                }
                ExprKind::Field { target, field } => {
                    if let ExprKind::Ident(ename) = &target.kind {
                        if !ty_env.contains_key(ename) {
                            if ename == "Option" {
                                if field == "None" {
                                    return Err(
                                        "unknown associated method `None` on type `Option` (matches E0207); write `None` instead of `Option.None()`"
                                            .into(),
                                    );
                                }
                                if field == "Some" {
                                    if args.len() != 1 {
                                        return Err(format!(
                                            "builtin constructor `Option.Some` expects 1 argument(s), found {} (matches E0202)",
                                            args.len()
                                        ));
                                    }
                                    let inner =
                                        self.infer_expr_static_ty(&args[0].value, ty_env, defs)?;
                                    return Ok(TypeExpr::Named {
                                        name: "Option".into(),
                                        version: None,
                                        args: vec![inner],
                                        span: expr.span,
                                    });
                                }
                            }
                            if ename == "Result" && (field == "Ok" || field == "Err") {
                                if args.len() != 1 {
                                    return Err(format!(
                                        "builtin constructor `Result.{field}` expects 1 argument(s), found {} (matches E0202)",
                                        args.len()
                                    ));
                                }
                                let inner =
                                    self.infer_expr_static_ty(&args[0].value, ty_env, defs)?;
                                return Ok(TypeExpr::Named {
                                    name: "Result".into(),
                                    version: None,
                                    args: if field == "Ok" {
                                        vec![inner, mk_named("Any")]
                                    } else {
                                        vec![mk_named("Any"), inner]
                                    },
                                    span: expr.span,
                                });
                            }
                            if let Some(variants) = self.known_enum_variants.get(ename) {
                                if !variants.contains(field) {
                                    return Err(format!(
                                        "enum `{ename}` has no variant `{field}`"
                                    ));
                                }
                                for a in args {
                                    self.infer_expr_static_ty(&a.value, ty_env, defs)?;
                                }
                                return Ok(mk_named(ename));
                            }
                        }
                    }
                    if field == "eq" {
                        self.infer_expr_static_ty(target, ty_env, defs)?;
                        for a in args {
                            self.infer_expr_static_ty(&a.value, ty_env, defs)?;
                        }
                        return Ok(mk_named("Bool"));
                    }
                    Err(format!(
                        "cannot statically determine return type of method call `.{field}` in match arm"
                    ))
                }
                _ => Err("cannot statically determine return type of indirect call in match arm".into()),
            },
            ExprKind::Block(b) => {
                let mut local = ty_env.clone();
                for stmt in &b.stmts {
                    match stmt {
                        Stmt::Let {
                            name,
                            value,
                            ty,
                            is_mut: false,
                            ..
                        } => {
                            let val_ty = self.infer_expr_static_ty(value, &local, defs)?;
                            let inferred = ty.clone().unwrap_or(val_ty);
                            local.insert(name.clone(), inferred);
                        }
                        Stmt::LetTuple {
                            names,
                            value,
                            ty,
                            is_mut: false,
                            ..
                        } => {
                            let val_ty = self.infer_expr_static_ty(value, &local, defs)?;
                            let vt = ty.clone().unwrap_or(val_ty);
                            if let Ok(TypeExpr::Tuple(elems, _)) =
                                resolve_alias_base(&vt, defs.aliases)
                            {
                                for (nm, et) in names.iter().zip(elems.iter()) {
                                    if nm != "_" {
                                        local.insert(nm.clone(), et.clone());
                                    }
                                }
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
                match b.tail.as_deref() {
                    Some(t) => self.infer_expr_static_ty(t, &local, defs),
                    None => Ok(mk_named("Any")),
                }
            }
            ExprKind::If {
                cond,
                then_block,
                else_branch,
            } => {
                self.infer_expr_static_ty(cond, ty_env, defs)?;
                let then_expr = Expr {
                    kind: ExprKind::Block(then_block.clone()),
                    span: expr.span,
                };
                let tt = self.infer_expr_static_ty(&then_expr, ty_env, defs)?;
                let et = match else_branch.as_deref() {
                    Some(eb) => Some(self.infer_expr_static_ty(eb, ty_env, defs)?),
                    None => None,
                };
                if let Some(et_ref) = et.as_ref() {
                    self.check_branch_static_types_compat(&tt, et_ref, defs)?;
                }
                if !is_any(&tt) {
                    Ok(tt)
                } else {
                    Ok(et.unwrap_or_else(|| mk_named("Any")))
                }
            }
            ExprKind::Match { scrutinee, arms } => {
                let scrut_ty = self.infer_expr_static_ty(scrutinee, ty_env, defs)?;
                let mut chosen: Option<TypeExpr> = None;
                let mut seen_arm_tys: Vec<TypeExpr> = Vec::with_capacity(arms.len());
                for arm in arms {
                    let mut arm_env = ty_env.clone();
                    for pat in &arm.patterns {
                        self.bind_pattern_static_tys(
                            None,
                            Some(&scrut_ty),
                            pat,
                            &mut arm_env,
                            defs,
                        );
                    }
                    if let Some(g) = &arm.guard {
                        self.infer_expr_static_ty(g, &arm_env, defs)?;
                    }
                    let t = self.infer_expr_static_ty(&arm.body, &arm_env, defs)?;
                    for prev in &seen_arm_tys {
                        self.check_branch_static_types_compat(prev, &t, defs)?;
                    }
                    if chosen.is_none() && !is_any(&t) {
                        chosen = Some(t.clone());
                    }
                    seen_arm_tys.push(t);
                }
                Ok(chosen.unwrap_or_else(|| mk_named("Any")))
            }
            _ => Err(format!(
                "cannot statically determine type of expression at line {} in match arm (fail-closed)",
                expr.span.line
            )),
        }
    }

    /// Validates that two branch/arm static `TypeExpr`s agree on record type, record version,
    /// enum type, tuple arity, and scalar family, regardless of whether either branch is dead
    /// or its position among `match` arms.
    fn check_branch_static_types_compat(
        &self,
        ty_a: &TypeExpr,
        ty_b: &TypeExpr,
        defs: TypeDefs<'_>,
    ) -> Result<(), String> {
        let ba = resolve_alias_base(ty_a, defs.aliases).unwrap_or(ty_a);
        let bb = resolve_alias_base(ty_b, defs.aliases).unwrap_or(ty_b);
        if matches!(ba, TypeExpr::Named { name, .. } if name == "Any")
            || matches!(bb, TypeExpr::Named { name, .. } if name == "Any")
        {
            return Ok(());
        }
        match (
            field_scalar_sort(ba, defs.aliases),
            field_scalar_sort(bb, defs.aliases),
        ) {
            (Ok(ScalarSort::Int(_)), Ok(ScalarSort::Int(_))) => return Ok(()),
            (Ok(sa), Ok(sb)) if sa == sb => return Ok(()),
            (Ok(_), Ok(_)) | (Ok(_), Err(_)) | (Err(_), Ok(_)) => {
                return Err(format!(
                    "type mismatch across branches: `{}` vs `{}`",
                    ty_a.display_name(),
                    ty_b.display_name()
                ));
            }
            (Err(_), Err(_)) => {}
        }
        match (ba, bb) {
            (TypeExpr::Tuple(ea, _), TypeExpr::Tuple(eb, _)) => {
                if ea.len() != eb.len() {
                    return Err(format!(
                        "tuple arity mismatch across branches: `{}` vs `{}`",
                        ty_a.display_name(),
                        ty_b.display_name()
                    ));
                }
                for (a, b) in ea.iter().zip(eb.iter()) {
                    self.check_branch_static_types_compat(a, b, defs)?;
                }
                Ok(())
            }
            (
                TypeExpr::Named {
                    name: na,
                    version: va,
                    args: aa,
                    ..
                },
                TypeExpr::Named {
                    name: nb,
                    version: vb,
                    args: ab,
                    ..
                },
            ) => {
                if na != nb {
                    return Err(format!(
                        "type mismatch across branches: `{}` vs `{}`",
                        ty_a.display_name(),
                        ty_b.display_name()
                    ));
                }
                match (va.as_deref(), vb.as_deref()) {
                    (Some(a), Some(b)) if a != b => {
                        return Err(format!(
                            "record version mismatch across branches: `{na}@{a}` vs `{nb}@{b}`"
                        ));
                    }
                    (Some(a), None) | (None, Some(a))
                        if self.v1_ver == Some(a) && defs.records.contains_key(na) =>
                    {
                        return Err(format!(
                            "record version mismatch across branches: `{na}@{a}` vs unversioned `{nb}`"
                        ));
                    }
                    _ => {}
                }
                if aa.len() == ab.len() {
                    for (a, b) in aa.iter().zip(ab.iter()) {
                        self.check_branch_static_types_compat(a, b, defs)?;
                    }
                }
                Ok(())
            }
            _ => Err(format!(
                "type mismatch across branches: `{}` vs `{}`",
                ty_a.display_name(),
                ty_b.display_name()
            )),
        }
    }

    fn merge_sym(
        &self,
        cond: &str,
        t: SymVal,
        e: SymVal,
        defs: TypeDefs<'_>,
    ) -> Result<SymVal, String> {
        // Match `lower_interfaces.rs:1208-1217` and `llvm_aot.rs:4678`:
        // At top level of `if`/`match`, when the `then`/first branch has static type `Any`
        // and `else` has a concrete static type, the merged expression adopts `else`'s
        // static type and scalar sort (including when `cond == "true"`!).
        if Self::is_sym_static_any(&t) && !Self::is_sym_static_any(&e) {
            let t_adopted = self.adopt_source_ty(t, &e, defs)?;
            if cond == "true" {
                return Ok(t_adopted);
            }
            if cond == "false" {
                return Ok(e);
            }
            return self.merge_sym_inner(cond, t_adopted, e, defs);
        }
        if cond == "true" {
            // Validate branch shape/type compatibility even when `else` is statically untaken
            // (so `if true { A } else { B }` fails closed consistently with symbolic conditions).
            self.adopt_source_ty(e, &t, defs)?;
            return Ok(t);
        }
        if cond == "false" {
            // Preserve `then`-branch static type & 64-bit scalar sort matching
            // `lower_interfaces.rs:1208-1217` and `llvm_aot.rs:4678, 9147`.
            return self.adopt_source_ty(e, &t, defs);
        }
        self.merge_sym_inner(cond, t, e, defs)
    }

    /// Recursive value merge for nested fields, enum payloads, and tuple elements.
    /// Unlike top-level `merge_sym`, inner `Any` slots on `t` are preserved rather than
    /// filled from `e` (matching `lower_interfaces.rs`, where `(Any, Int)` stays `(Any, Int)`).
    fn merge_sym_inner(
        &self,
        cond: &str,
        t: SymVal,
        e: SymVal,
        defs: TypeDefs<'_>,
    ) -> Result<SymVal, String> {
        let dummy_any = TypeExpr::Named {
            name: "Any".into(),
            version: None,
            args: Vec::new(),
            span: Span {
                file_id: 0,
                start: 0,
                end: 0,
                line: 0,
                col: 0,
            },
        };
        match (t, e) {
            (
                SymVal::Scalar {
                    sort: st,
                    source_ty: st_ty,
                    frontend_kind: st_fk,
                    term: tt,
                },
                SymVal::Scalar {
                    sort: se,
                    source_ty: se_ty,
                    frontend_kind: se_fk,
                    term: et,
                },
            ) => {
                let et_eff = match (st, se) {
                    (ScalarSort::Int(tk), ScalarSort::Int(ek)) if tk != ek => {
                        Self::reinterpret_branch_int(&et, ek, tk)?
                    }
                    (a, b) if a == b => et,
                    _ => return Err("branch scalar sort mismatch".into()),
                };
                let term = if tt == et_eff {
                    tt
                } else {
                    format!("(ite {} {} {})", cond, tt, et_eff)
                };
                let source_ty = st_ty.or(se_ty);
                let frontend_kind = st_fk.or(se_fk);
                Ok(SymVal::Scalar {
                    sort: st,
                    source_ty,
                    frontend_kind,
                    term,
                })
            }
            (
                SymVal::Enum {
                    enum_name: te,
                    source_ty: ts,
                    decl_ty: td,
                    tag: tt,
                    possible_tags: pt,
                    payloads: mut plt,
                },
                SymVal::Enum {
                    enum_name: ee,
                    source_ty: es,
                    decl_ty: ed,
                    tag: et,
                    possible_tags: pe,
                    payloads: mut ple,
                },
            ) => {
                if te != ee {
                    return Err(format!(
                        "enum type mismatch across branches: `{te}` vs `{ee}`"
                    ));
                }
                let tag = if tt == et {
                    tt
                } else {
                    format!("(ite {} {} {})", cond, tt, et)
                };
                let mut possible_tags = pt;
                possible_tags.extend(pe);
                let t_is_any = ts.as_deref() == Some("Any");
                let source_ty = ts.or(es);
                let decl_ty = if t_is_any {
                    Some(dummy_any.clone())
                } else {
                    Self::merge_decl_ty(td, ed)
                };
                let mut merged_payloads = BTreeMap::new();
                let mut keys: BTreeSet<String> = plt.keys().cloned().collect();
                keys.extend(ple.keys().cloned());
                for k in keys {
                    let ptys = decl_ty
                        .as_ref()
                        .map(|dt| Self::enum_variant_payload_tys(dt, &k, defs))
                        .unwrap_or_default();
                    let align_with_decl = |pvals: Vec<SymVal>| -> Result<Vec<SymVal>, String> {
                        if t_is_any {
                            pvals
                                .into_iter()
                                .map(|v| self.adopt_static_ty(v, &dummy_any, defs))
                                .collect()
                        } else if ptys.len() == pvals.len() {
                            pvals
                                .into_iter()
                                .zip(ptys.iter())
                                .map(|(v, pt)| self.adopt_static_ty(v, pt, defs))
                                .collect()
                        } else {
                            Ok(pvals)
                        }
                    };
                    match (plt.remove(&k), ple.remove(&k)) {
                        (Some(tv), Some(ev)) => {
                            if tv.len() != ev.len() {
                                return Err(format!("variant `{}` arity mismatch across branches", k));
                            }
                            let mut mv = Vec::with_capacity(tv.len());
                            for (a, b) in tv.into_iter().zip(ev.into_iter()) {
                                mv.push(self.merge_sym_inner(cond, a, b, defs)?);
                            }
                            merged_payloads.insert(k, align_with_decl(mv)?);
                        }
                        (Some(tv), None) => {
                            merged_payloads.insert(k, align_with_decl(tv)?);
                        }
                        (None, Some(ev)) => {
                            merged_payloads.insert(k, align_with_decl(ev)?);
                        }
                        (None, None) => {}
                    }
                }
                Ok(SymVal::Enum {
                    enum_name: te,
                    source_ty,
                    decl_ty,
                    tag,
                    possible_tags,
                    payloads: merged_payloads,
                })
            }
            (
                SymVal::Record {
                    name: tn,
                    version: tv,
                    source_ty: ts,
                    fields: mut tf,
                },
                SymVal::Record {
                    name: en,
                    version: ev,
                    source_ty: es,
                    fields: mut ef,
                },
            ) => {
                if tn != en {
                    return Err(format!(
                        "record type mismatch across branches: `{tn}` vs `{en}`"
                    ));
                }
                let merged_ver = match (tv, ev) {
                    (Some(a), Some(b)) if a != b => {
                        return Err(format!(
                            "record version mismatch across branches: `{tn}@{a}` vs `{en}@{b}`"
                        ));
                    }
                    (Some(a), None) | (None, Some(a))
                        if self.v1_ver == Some(a.as_str()) && defs.records.contains_key(&tn) =>
                    {
                        return Err(format!(
                            "record version mismatch across branches: `{tn}@{a}` vs unversioned `{tn}`"
                        ));
                    }
                    (a, b) => a.or(b),
                };
                if tf.len() != ef.len() {
                    return Err(format!("record `{}` field count mismatch across branches", tn));
                }
                let mut merged = BTreeMap::new();
                for (k, tv) in tf.drain_filter_compat() {
                    let ev = ef
                        .remove(&k)
                        .ok_or_else(|| format!("record `{}` missing field `{}` in else branch", tn, k))?;
                    merged.insert(k, self.merge_sym_inner(cond, tv, ev, defs)?);
                }
                let t_is_any = ts.as_deref() == Some("Any");
                let out = SymVal::Record {
                    name: tn,
                    version: merged_ver,
                    source_ty: ts.or(es),
                    fields: merged,
                };
                if t_is_any {
                    self.adopt_static_ty(out, &dummy_any, defs)
                } else {
                    Ok(out)
                }
            }
            (
                SymVal::Tuple {
                    source_ty: ts,
                    elems: tv,
                },
                SymVal::Tuple { elems: ev, .. },
            ) => {
                if tv.len() != ev.len() {
                    return Err("tuple arity mismatch across branches".into());
                }
                let mut out = Vec::with_capacity(tv.len());
                for (a, b) in tv.into_iter().zip(ev.into_iter()) {
                    out.push(self.merge_sym_inner(cond, a, b, defs)?);
                }
                let t_is_any = ts.as_deref() == Some("Any");
                let merged = SymVal::Tuple {
                    source_ty: ts,
                    elems: out,
                };
                if t_is_any {
                    self.adopt_static_ty(merged, &dummy_any, defs)
                } else {
                    Ok(merged)
                }
            }
            _ => Err("incompatible value shapes across branches".into()),
        }
    }

    fn eval_source_eq(
        &mut self,
        a: &SymVal,
        b: &SymVal,
        defs: TypeDefs<'_>,
    ) -> Result<String, String> {
        let empty_archives = BTreeMap::new();
        let top_defs = TypeDefs {
            archives: &empty_archives,
            ..defs
        };
        match (a, b) {
            // `lower_interfaces.rs` lowers primitive `==`/`!=` directly to machine comparison,
            // never invoking `impl Eq for Int/Bool/Text`.
            (SymVal::Scalar { .. }, SymVal::Scalar { .. }) => self.sym_eq(a, b),
            (
                SymVal::Record {
                    name: na,
                    version: va,
                    source_ty: sa,
                    fields: fa,
                },
                SymVal::Record {
                    name: nb,
                    version: vb,
                    fields: fb,
                    ..
                },
            ) => {
                if na != nb {
                    return Err(format!(
                        "cannot compare values of different record types `{na}` and `{nb}`"
                    ));
                }
                if let (Some(a_ver), Some(b_ver)) = (va, vb) {
                    if a_ver != b_ver {
                        return Err(format!(
                            "cannot compare values of different record versions `{na}@{a_ver}` and `{nb}@{b_ver}`"
                        ));
                    }
                }
                // Match `checker.rs:7527` (E0505): `==`/`!=` on records requires `Eq` implementation
                // (via `impl Eq for T` or `@derive(Eq)`), while actual dispatch matches
                // `lower_interfaces.rs:2956-2965`: inherent `eq` > first interface `impl` providing `eq`.
                let has_derive_eq = defs
                    .records
                    .get(na)
                    .or_else(|| {
                        self.allow_v1_unversioned_records
                            .then(|| self.v1_defs.records.get(na))
                            .flatten()
                    })
                    .is_some_and(record_derives_eq);
                let implements_eq = has_derive_eq
                    || sa.as_deref().is_some_and(|o| defs.eq_trait_types.contains(o))
                    || defs.eq_trait_types.contains(na);
                if !implements_eq {
                    return Err(format!(
                        "cannot compare record `{na}` with `==`/`!=`: type does not implement `Eq` (matches E0505)"
                    ));
                }
                if let Some(orig) = sa.as_deref() {
                    if let Some(entry) = defs.eq_impls.get(orig) {
                        return self.eval_custom_eq_entry(orig, entry, a, b, None, top_defs);
                    }
                }
                if let Some(entry) = defs.eq_impls.get(na) {
                    return self.eval_custom_eq_entry(na, entry, a, b, None, top_defs);
                }
                if !has_derive_eq {
                    return Err(format!(
                        "cannot compare record `{na}` with `==`/`!=`: type does not implement `Eq`"
                    ));
                }
                if fa.len() != fb.len() {
                    return Err("record field count mismatch in equality".into());
                }
                let mut clauses = Vec::new();
                for (k, fv_a) in fa {
                    let fv_b = fb
                        .get(k)
                        .ok_or_else(|| format!("missing field `{k}` in record equality"))?;
                    // `@derive(Eq)` lowers to `self.<f>.eq(other.<f>)`, so dispatch via method `.eq()`.
                    let eq = self.eval_method_eq(fv_a, fv_b, None, top_defs)?;
                    if eq != "true" {
                        clauses.push(eq);
                    }
                }
                Ok(conjoin(&clauses))
            }
            (
                SymVal::Enum {
                    enum_name: ea,
                    source_ty: sa,
                    ..
                },
                SymVal::Enum { enum_name: eb, .. },
            ) => {
                if ea != eb {
                    return Err(format!(
                        "cannot compare values of different enums `{ea}` and `{eb}`"
                    ));
                }
                if let Some(orig) = sa.as_deref() {
                    if let Some(entry) = defs.eq_impls.get(orig) {
                        return self.eval_custom_eq_entry(orig, entry, a, b, None, top_defs);
                    }
                }
                if let Some(entry) = defs.eq_impls.get(ea) {
                    return self.eval_custom_eq_entry(ea, entry, a, b, None, top_defs);
                }
                // Without an explicit `impl Eq`, JIT/LLVM AOT compare heap enum pointers (and even
                // diverge on unit enums), never structural value equality — fail closed!
                Err(format!(
                    "enum `{ea}` equality (`==`/`!=`) without explicit `impl Eq` is unsupported in migration verifier (runtime compares heap pointers / differs across JIT and LLVM AOT); use `match` or `impl Eq`"
                ))
            }
            (SymVal::Tuple { .. }, SymVal::Tuple { .. }) => {
                // Tuples are heap-allocated RC objects; JIT & LLVM AOT emit pointer equality `icmp eq`
                // for `==`/`!=` rather than structural element comparison — fail closed!
                Err(
                    "tuple equality (`==`/`!=`) is unsupported in migration verifier (runtime compares heap pointers, not element values); compare elements explicitly"
                        .into(),
                )
            }
            _ => Err("cannot compare incompatible symbolic values".into()),
        }
    }

    /// Evaluates explicit `.eq(other)` method calls (matching `lower_interfaces.rs`, where
    /// explicit `.eq()` dispatches by the receiver's exact source type name — e.g. `"Int"` vs
    /// `"Int64"` — checks `other` against the resolved method's declared parameter type, and
    /// fails compilation with E0207 when no `eq` method is defined).
    fn eval_method_eq(
        &mut self,
        a: &SymVal,
        b: &SymVal,
        arg_expr: Option<&Expr>,
        defs: TypeDefs<'_>,
    ) -> Result<String, String> {
        let empty_archives = BTreeMap::new();
        let top_defs = TypeDefs {
            archives: &empty_archives,
            ..defs
        };
        match a {
            SymVal::Scalar {
                sort, source_ty, ..
            } => {
                let Some(orig) = source_ty.as_deref() else {
                    return Err(format!(
                        "ambiguous scalar receiver type for `.eq()` ({:?}); annotate receiver type explicitly",
                        sort
                    ));
                };
                if let Some(entry) = defs.eq_impls.get(orig) {
                    return self.eval_custom_eq_entry(orig, entry, a, b, arg_expr, top_defs);
                }
                // If `orig` is a type alias, fall back to its resolved base type name (matching `lower_interfaces.rs`).
                if defs.aliases.contains_key(orig) {
                    let alias_ty = TypeExpr::Named {
                        name: orig.to_string(),
                        version: None,
                        args: Vec::new(),
                        span: Span {
                            file_id: 0,
                            start: 0,
                            end: 0,
                            line: 0,
                            col: 0,
                        },
                    };
                    if let Ok(TypeExpr::Named {
                        name: base_name,
                        args,
                        ..
                    }) = resolve_alias_base(&alias_ty, defs.aliases)
                    {
                        if args.is_empty() {
                            if let Some(entry) = defs.eq_impls.get(base_name) {
                                return self.eval_custom_eq_entry(
                                    base_name, entry, a, b, arg_expr, top_defs,
                                );
                            }
                        }
                    }
                }
                return Err(format!(
                    "unknown method `eq` on scalar type `{orig}` (no `impl Eq for {orig}` found; matches E0207)"
                ));
            }
            SymVal::Record {
                name: na,
                source_ty: sa,
                ..
            } => {
                if let Some(orig) = sa.as_deref() {
                    if let Some(entry) = defs.eq_impls.get(orig) {
                        return self.eval_custom_eq_entry(orig, entry, a, b, arg_expr, top_defs);
                    }
                }
                if let Some(entry) = defs.eq_impls.get(na) {
                    return self.eval_custom_eq_entry(na, entry, a, b, arg_expr, top_defs);
                }
            }
            SymVal::Enum {
                enum_name: ea,
                source_ty: sa,
                ..
            } => {
                if let Some(orig) = sa.as_deref() {
                    if let Some(entry) = defs.eq_impls.get(orig) {
                        return self.eval_custom_eq_entry(orig, entry, a, b, arg_expr, top_defs);
                    }
                }
                if let Some(entry) = defs.eq_impls.get(ea) {
                    return self.eval_custom_eq_entry(ea, entry, a, b, arg_expr, top_defs);
                }
            }
            SymVal::Tuple { .. } => {}
        }
        self.eval_source_eq(a, b, defs)
    }

    fn eval_custom_eq_entry(
        &mut self,
        ty_name: &str,
        entry: &EqImplEntry,
        a: &SymVal,
        b: &SymVal,
        arg_expr: Option<&Expr>,
        top_defs: TypeDefs<'_>,
    ) -> Result<String, String> {
        let eq_fn = match entry {
            EqImplEntry::Method(f) => f,
            EqImplEntry::Unsupported(reason) => {
                return Err(format!(
                    "unsupported `impl Eq for {ty_name}` in migration lens: {reason}"
                ));
            }
        };
        if eq_fn.params.len() != 2
            || !eq_fn.type_params.is_empty()
            || eq_fn.is_async
            || eq_fn.params.iter().any(|p| p.is_inout)
        {
            return Err(format!(
                "unsupported signature for `{ty_name}::eq` in migration lens"
            ));
        }
        // Validate explicit argument type & integer width against the resolved `eq` method's
        // declared `other` parameter type (matching compiler E0205, e.g. `Int64.eq(self, other Int8)`).
        Self::check_param_type_compat(&eq_fn.params[1].ty, arg_expr, b, top_defs, true)?;
        let guard_key = format!("__eq_impl::{ty_name}");
        if !self.active_helpers.insert(guard_key.clone()) {
            return Err(format!("recursive `Eq::eq` implementation for `{ty_name}`"));
        }
        let mut bindings = BTreeMap::new();
        bindings.insert(eq_fn.params[0].name.clone(), a.clone());
        bindings.insert(eq_fn.params[1].name.clone(), b.clone());
        let saved_v1_fallback = self.allow_v1_unversioned_records;
        self.allow_v1_unversioned_records = false;
        let res = self.eval_helper(eq_fn, bindings, top_defs);
        self.allow_v1_unversioned_records = saved_v1_fallback;
        self.active_helpers.remove(&guard_key);
        let val = res?;
        Self::expect_bool(&val)
    }

    /// Evaluates a purely constant untyped integer expression (e.g. `1 + 2`, `5 - 2`, `-1`)
    /// so unsigned integer checks can accept provably non-negative constant expressions like
    /// `a + (1 + 2)` while still rejecting negative literals/constants like `-1` or `1 - 2`.
    fn eval_const_untyped_int(expr: &Expr) -> Option<i128> {
        match &expr.kind {
            ExprKind::Int(n) => Some(*n as i128),
            ExprKind::Unary {
                op: UnOp::Neg,
                expr: inner,
            } => Self::eval_const_untyped_int(inner)?.checked_neg(),
            ExprKind::Binary { op, left, right } => {
                let l = Self::eval_const_untyped_int(left)?;
                let r = Self::eval_const_untyped_int(right)?;
                match op {
                    BinOp::Add => l.checked_add(r),
                    BinOp::Sub => l.checked_sub(r),
                    BinOp::Mul => l.checked_mul(r),
                    BinOp::Div => (r != 0).then(|| l.checked_div(r)).flatten(),
                    BinOp::Mod => (r != 0).then(|| l.checked_rem(r)).flatten(),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn is_nonneg_untyped_int_expr(expr: &Expr) -> bool {
        Self::eval_const_untyped_int(expr).is_some_and(|v| v >= 0)
    }

    /// Matches `checker.rs::is_untyped_int_expr` so untyped integer literals/expressions adopt the
    /// peer operand's integer width while explicitly typed mixed-width operands fail with E0205 parity.
    fn is_untyped_int_expr(expr: &Expr) -> bool {
        match &expr.kind {
            ExprKind::Int(_) => true,
            ExprKind::Unary {
                op: UnOp::Neg | UnOp::BitNot,
                expr: inner,
            } => Self::is_untyped_int_expr(inner),
            ExprKind::Binary { op, left, right }
                if matches!(
                    op,
                    BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod
                ) =>
            {
                Self::is_untyped_int_expr(left) && Self::is_untyped_int_expr(right)
            }
            _ => false,
        }
    }

    fn sym_frontend_int_kind(v: &SymVal) -> Option<ScalarKind> {
        match v {
            SymVal::Scalar {
                sort: ScalarSort::Int(k),
                frontend_kind,
                ..
            } => Some(frontend_kind.unwrap_or(*k)),
            _ => None,
        }
    }

    /// Reinterprets a 64-bit integer SMT term from `from_kind` to `to_kind` matching the
    /// raw 64-bit register representation in Cranelift JIT and LLVM AOT (`llvm_aot.rs:9149`).
    fn reinterpret_int_term(term: &str, from_kind: ScalarKind, to_kind: ScalarKind) -> String {
        if from_kind == to_kind {
            return term.to_string();
        }
        match (from_kind, to_kind) {
            (ScalarKind::U64, ScalarKind::I64) => {
                format!("(ite (< {term} 9223372036854775808) {term} (- {term} 18446744073709551616))")
            }
            (ScalarKind::I64, ScalarKind::U64) => {
                format!("(ite (< {term} 0) (+ {term} 18446744073709551616) {term})")
            }
            _ => term.to_string(),
        }
    }

    /// Checks full recursive static compatibility between two `TypeExpr`s (scalars, records,
    /// enums, tuples, `Option[T]`, `Result[T, E]`, arrays, etc.), matching
    /// `checker.rs::types_compatible` (lines 2331-2419) across all type arguments including
    /// inactive enum variants.
    fn types_static_compat(
        expected: &TypeExpr,
        actual: &TypeExpr,
        defs: TypeDefs<'_>,
    ) -> Result<(), String> {
        let eb = resolve_alias_base(expected, defs.aliases)?;
        let ab = resolve_alias_base(actual, defs.aliases)?;
        if matches!(eb, TypeExpr::Named { name, .. } if name == "Any")
            || matches!(ab, TypeExpr::Named { name, .. } if name == "Any")
        {
            return Ok(());
        }
        if matches!(eb, TypeExpr::Named { name, .. } if name == "AnyInt") {
            return match field_scalar_sort(ab, defs.aliases) {
                Ok(ScalarSort::Int(_)) => Ok(()),
                _ => Err(format!(
                    "cannot pass `{}` where `{}` is expected in migration lens (matches E0205)",
                    actual.display_name(),
                    expected.display_name()
                )),
            };
        }
        if let (Ok(es), Ok(as_)) = (
            field_scalar_sort(eb, defs.aliases),
            field_scalar_sort(ab, defs.aliases),
        ) {
            if es != as_ {
                return Err(format!(
                    "cannot pass `{}` where `{}` is expected in migration lens (matches E0205)",
                    actual.display_name(),
                    expected.display_name()
                ));
            }
            return Ok(());
        }
        match (eb, ab) {
            (
                TypeExpr::Named {
                    name: en, args: ea, ..
                },
                TypeExpr::Named {
                    name: an, args: aa, ..
                },
            ) => {
                if en != an {
                    return Err(format!(
                        "cannot pass `{}` where `{}` is expected in migration lens (matches E0205)",
                        actual.display_name(),
                        expected.display_name()
                    ));
                }
                if ea.is_empty() || aa.is_empty() {
                    return Ok(());
                }
                if ea.len() != aa.len() {
                    return Err(format!(
                        "cannot pass `{}` where `{}` is expected in migration lens (matches E0205)",
                        actual.display_name(),
                        expected.display_name()
                    ));
                }
                for (e, a) in ea.iter().zip(aa.iter()) {
                    Self::types_static_compat(e, a, defs)?;
                }
                Ok(())
            }
            (TypeExpr::Tuple(es, _), TypeExpr::Tuple(as_, _)) => {
                if es.len() != as_.len() {
                    return Err(format!(
                        "cannot pass `{}` where `{}` is expected in migration lens (matches E0205)",
                        actual.display_name(),
                        expected.display_name()
                    ));
                }
                for (e, a) in es.iter().zip(as_.iter()) {
                    Self::types_static_compat(e, a, defs)?;
                }
                Ok(())
            }
            (
                TypeExpr::Array {
                    elem: ee, len: el, ..
                },
                TypeExpr::Array {
                    elem: ae, len: al, ..
                },
            ) => {
                if el != al {
                    return Err(format!(
                        "cannot pass `{}` where `{}` is expected in migration lens (matches E0205)",
                        actual.display_name(),
                        expected.display_name()
                    ));
                }
                Self::types_static_compat(ee, ae, defs)
            }
            _ => Err(format!(
                "cannot pass `{}` where `{}` is expected in migration lens (matches E0205)",
                actual.display_name(),
                expected.display_name()
            )),
        }
    }

    /// Matches `checker.rs::infer_expr_type_expected(expr, Some(pk), var_types)` returning `pk`
    /// when an outer expected integer type flows into untyped integer literal(s) (e.g. `1`,
    /// `1 + 1`, `(1 + 1) + a`, `-(1)`).
    fn expr_adopts_expected_int_kind(expr: &Expr, pk: ScalarKind) -> bool {
        match &expr.kind {
            ExprKind::Int(_) => {
                if pk.is_unsigned() {
                    Self::is_nonneg_untyped_int_expr(expr)
                } else {
                    true
                }
            }
            ExprKind::Unary {
                op: UnOp::Neg | UnOp::BitNot,
                expr: inner,
            } => {
                if pk.is_unsigned() {
                    Self::is_nonneg_untyped_int_expr(expr)
                } else {
                    Self::expr_adopts_expected_int_kind(inner, pk)
                }
            }
            ExprKind::Binary {
                op:
                    BinOp::Add
                    | BinOp::Sub
                    | BinOp::Mul
                    | BinOp::Div
                    | BinOp::Mod
                    | BinOp::BitAnd
                    | BinOp::BitOr
                    | BinOp::BitXor
                    | BinOp::Shl
                    | BinOp::Shr,
                left,
                right,
            } => {
                if Self::is_untyped_int_expr(expr) {
                    if pk.is_unsigned() {
                        Self::is_nonneg_untyped_int_expr(expr)
                    } else {
                        true
                    }
                } else if matches!(left.kind, ExprKind::Int(_)) {
                    // Matches `checker.rs:2665-2670`: `lt = infer_expr_type_expected(left, Some(pk))`,
                    // then `rt = infer_expr_type_expected(right, Some(&lt))`, and returns `rt`.
                    Self::expr_adopts_expected_int_kind(left, pk)
                        && Self::expr_adopts_expected_int_kind(right, pk)
                } else {
                    // Matches `checker.rs:2665-2672`: `lt = infer_expr_type_expected(left, Some(pk))`,
                    // and because `left` is NOT a bare `ExprKind::Int(_)`, the binary result adopts `lt = pk`.
                    Self::expr_adopts_expected_int_kind(left, pk)
                }
            }
            ExprKind::Block(b) => b
                .tail
                .as_deref()
                .is_some_and(|t| Self::expr_adopts_expected_int_kind(t, pk)),
            ExprKind::If {
                then_block,
                else_branch,
                ..
            } => {
                if let Some(t) = then_block.tail.as_deref() {
                    Self::expr_adopts_expected_int_kind(t, pk)
                } else {
                    else_branch
                        .as_deref()
                        .is_some_and(|e| Self::expr_adopts_expected_int_kind(e, pk))
                }
            }
            ExprKind::Match { arms, .. } => arms
                .first()
                .is_some_and(|arm| Self::expr_adopts_expected_int_kind(&arm.body, pk)),
            _ => false,
        }
    }

    /// Recursively checks argument/initializer compatibility against a declared `param_ty`
    /// (covering scalars, tuples, `Option[T]`, `Result[T, E]`, records, and enums), matching
    /// `checker.rs` E0205. Untyped integer literal coercion applies ONLY at top-level scalar
    /// expected sites — NOT inside `Some(1)`, `Ok(1)`, `Err(1)`, or `(1, 2)` (matching
    /// `checker.rs:2578-2581, 2929-2946`).
    fn check_param_type_compat(
        param_ty: &TypeExpr,
        arg_expr: Option<&Expr>,
        arg_val: &SymVal,
        defs: TypeDefs<'_>,
        allow_source_ty_fallback: bool,
    ) -> Result<(), String> {
        let base = resolve_alias_base(param_ty, defs.aliases)?;
        if matches!(base, TypeExpr::Named { name, .. } if name == "Any") {
            return Ok(());
        }
        if let Ok(expected_sort) = field_scalar_sort(base, defs.aliases) {
            match (expected_sort, arg_val) {
                (
                    ScalarSort::Int(pk),
                    SymVal::Scalar {
                        sort: ScalarSort::Int(ak),
                        source_ty,
                        frontend_kind,
                        ..
                    },
                ) => {
                    let fe_ak = frontend_kind.unwrap_or(*ak);
                    if pk == fe_ak {
                        return Ok(());
                    }
                    if allow_source_ty_fallback {
                        let src_ak = source_ty.as_deref().and_then(|s| {
                            let dummy = TypeExpr::Named {
                                name: s.to_string(),
                                version: None,
                                args: Vec::new(),
                                span: Span {
                                    file_id: 0,
                                    start: 0,
                                    end: 0,
                                    line: 0,
                                    col: 0,
                                },
                            };
                            match field_scalar_sort(&dummy, defs.aliases) {
                                Ok(ScalarSort::Int(k)) => Some(k),
                                _ => None,
                            }
                        });
                        if src_ak == Some(pk) {
                            return Ok(());
                        }
                    }
                    if let Some(expr) = arg_expr {
                        if Self::expr_adopts_expected_int_kind(expr, pk) {
                            return Ok(());
                        }
                    }
                    return Err(format!(
                        "cannot pass `{}` argument to `{}` parameter in migration lens (matches E0205); cast explicitly with `as`",
                        fe_ak.canonical_name(),
                        pk.canonical_name()
                    ));
                }
                (
                    ScalarSort::Bool,
                    SymVal::Scalar {
                        sort: ScalarSort::Bool,
                        ..
                    },
                )
                | (
                    ScalarSort::Text,
                    SymVal::Scalar {
                        sort: ScalarSort::Text,
                        ..
                    },
                ) => return Ok(()),
                _ => {
                    return Err(format!(
                        "cannot pass incompatible value where `{}` is expected in migration lens (matches E0205)",
                        param_ty.display_name()
                    ));
                }
            }
        }

        if let TypeExpr::Tuple(p_elems, _) = base {
            let SymVal::Tuple { elems: a_elems, .. } = arg_val else {
                return Err(format!(
                    "cannot pass non-tuple value where `{}` is expected in migration lens (matches E0205)",
                    param_ty.display_name()
                ));
            };
            if p_elems.len() != a_elems.len() {
                return Err(format!(
                    "tuple arity mismatch: expected `{}`, found {}-tuple in migration lens (matches E0205)",
                    param_ty.display_name(),
                    a_elems.len()
                ));
            }
            // Note: pass `None` for `arg_expr` because `checker.rs:2578-2581` infers tuple
            // elements without propagating outer `expected` types (`(1, 2)` is `(Int, Int)`).
            for i in 0..p_elems.len() {
                Self::check_param_type_compat(
                    &p_elems[i],
                    None,
                    &a_elems[i],
                    defs,
                    allow_source_ty_fallback,
                )?;
            }
            return Ok(());
        }

        if let Some(p_inner) = option_inner_type(base) {
            let SymVal::Enum {
                enum_name,
                decl_ty,
                payloads,
                ..
            } = arg_val
            else {
                return Err(format!(
                    "cannot pass non-Option value where `{}` is expected in migration lens (matches E0205)",
                    param_ty.display_name()
                ));
            };
            if enum_name != "Option" {
                return Err(format!(
                    "cannot pass `{}` where `{}` is expected in migration lens (matches E0205)",
                    enum_name,
                    param_ty.display_name()
                ));
            }
            if let Some(adt) = decl_ty {
                Self::types_static_compat(param_ty, adt, defs)?;
            } else if let Some(pvals) = payloads.get("Some") {
                if pvals.len() == 1 {
                    // Note: pass `None` for `arg_expr` because `checker.rs:2941-2946` infers
                    // `Some(1)` as `Option[Int]` without propagating outer `expected` types.
                    Self::check_param_type_compat(
                        p_inner,
                        None,
                        &pvals[0],
                        defs,
                        allow_source_ty_fallback,
                    )?;
                }
            }
            return Ok(());
        }

        if let Some((p_ok, p_err)) = result_inner_types(base) {
            let SymVal::Enum {
                enum_name,
                decl_ty,
                payloads,
                ..
            } = arg_val
            else {
                return Err(format!(
                    "cannot pass non-Result value where `{}` is expected in migration lens (matches E0205)",
                    param_ty.display_name()
                ));
            };
            if enum_name != "Result" {
                return Err(format!(
                    "cannot pass `{}` where `{}` is expected in migration lens (matches E0205)",
                    enum_name,
                    param_ty.display_name()
                ));
            }
            if let Some(adt) = decl_ty {
                Self::types_static_compat(param_ty, adt, defs)?;
            } else {
                // Note: pass `None` for `arg_expr` because `checker.rs:2929-2940` infers
                // `Ok(1)`/`Err(1)` without propagating outer `expected` types.
                if let Some(pvals) = payloads.get("Ok") {
                    if pvals.len() == 1 {
                        Self::check_param_type_compat(
                            p_ok,
                            None,
                            &pvals[0],
                            defs,
                            allow_source_ty_fallback,
                        )?;
                    }
                }
                if let Some(pvals) = payloads.get("Err") {
                    if pvals.len() == 1 {
                        Self::check_param_type_compat(
                            p_err,
                            None,
                            &pvals[0],
                            defs,
                            allow_source_ty_fallback,
                        )?;
                    }
                }
            }
            return Ok(());
        }

        if let TypeExpr::Named { name: bn, .. } = base {
            match arg_val {
                SymVal::Record { name, .. } if name == bn => return Ok(()),
                SymVal::Enum {
                    enum_name, decl_ty, ..
                } if enum_name == bn => {
                    if let Some(adt) = decl_ty {
                        Self::types_static_compat(param_ty, adt, defs)?;
                    }
                    return Ok(());
                }
                _ => {
                    return Err(format!(
                        "cannot pass incompatible value where `{}` is expected in migration lens (matches E0205)",
                        param_ty.display_name()
                    ));
                }
            }
        }

        Ok(())
    }

    fn check_int_operand_compat(
        left: &Expr,
        lv: &SymVal,
        right: &Expr,
        rv: &SymVal,
    ) -> Result<(), String> {
        let (Some(lk), Some(rk)) = (
            Self::sym_frontend_int_kind(lv),
            Self::sym_frontend_int_kind(rv),
        ) else {
            return Ok(());
        };
        if lk == rk {
            return Ok(());
        }
        // An untyped integer literal expression adopts the peer's width (matching `checker.rs:7424-7427`),
        // except negative constants cannot mix with unsigned integers (matching JIT/AOT signedness).
        let right_untyped_ok = if lk.is_unsigned() {
            Self::is_nonneg_untyped_int_expr(right)
        } else {
            Self::is_untyped_int_expr(right)
        };
        if right_untyped_ok {
            return Ok(());
        }
        let left_untyped_ok = if rk.is_unsigned() {
            Self::is_nonneg_untyped_int_expr(left)
        } else {
            Self::is_untyped_int_expr(left)
        };
        if left_untyped_ok {
            return Ok(());
        }
        Err(format!(
            "cannot mix integer operands `{}` and `{}` in migration lens (matches E0205); cast explicitly with `as`",
            lk.canonical_name(),
            rk.canonical_name()
        ))
    }

    fn eval_block(
        &mut self,
        blk: &Block,
        env: &BTreeMap<String, SymVal>,
        defs: TypeDefs<'_>,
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
                    let mut v = self.eval_expr(value, &local_env, defs)?;
                    if let Some(ty) = ty {
                        Self::check_param_type_compat(ty, Some(value), &v, defs, false)?;
                        self.check_value_against_type(ty, &v, defs, &local_env)?;
                        v = Self::coerce_sym_to_type(ty, v, defs)?;
                    }
                    local_env.insert(name.clone(), v);
                }
                Stmt::LetTuple {
                    names,
                    value,
                    ty,
                    is_mut: false,
                    ..
                } => {
                    let mut v = self.eval_expr(value, &local_env, defs)?;
                    if let Some(ty) = ty {
                        Self::check_param_type_compat(ty, Some(value), &v, defs, false)?;
                        self.check_value_against_type(ty, &v, defs, &local_env)?;
                        v = Self::coerce_sym_to_type(ty, v, defs)?;
                    }
                    let SymVal::Tuple { elems, .. } = v else {
                        return Err("let-tuple destructuring requires tuple value".into());
                    };
                    if elems.len() != names.len() {
                        return Err("let-tuple arity mismatch".into());
                    }
                    for (n, e) in names.iter().zip(elems.into_iter()) {
                        if n != "_" {
                            local_env.insert(n.clone(), e);
                        }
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
        self.eval_expr(tail, &local_env, defs)
    }

    fn expect_bool(v: &SymVal) -> Result<String, String> {
        match v {
            SymVal::Scalar {
                sort: ScalarSort::Bool,
                term,
                ..
            } => Ok(term.clone()),
            _ => Err("expected Bool expression in migration lens".into()),
        }
    }

    fn expect_int(v: &SymVal) -> Result<String, String> {
        match v {
            SymVal::Scalar {
                sort: ScalarSort::Int(_),
                term,
                ..
            } => Ok(term.clone()),
            _ => Err("expected Int expression in migration lens".into()),
        }
    }

    fn checked_integer(&mut self, operand: &SymVal, term: String) -> Result<SymVal, String> {
        let SymVal::Scalar {
            sort: ScalarSort::Int(kind),
            source_ty,
            frontend_kind,
            ..
        } = operand
        else {
            return Err("expected integer operand".into());
        };
        self.require(int_domain(*kind, &term));
        Ok(SymVal::Scalar {
            sort: ScalarSort::Int(*kind),
            source_ty: source_ty.clone(),
            frontend_kind: *frontend_kind,
            term,
        })
    }

    fn require(&mut self, condition: String) {
        self.safety_obligations
            .push(format!("(=> {} {condition})", self.path_cond));
    }

    fn eval_entry(
        &mut self,
        f: &FnDecl,
        env: &BTreeMap<String, SymVal>,
        defs: TypeDefs<'_>,
    ) -> Result<SymVal, String> {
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
                let ok = Self::expect_bool(&self.eval_expr(pred, &scope, defs)?)?;
                self.require(ok);
            }
        }
        for pred in &f.requires {
            let ok = Self::expect_bool(&self.eval_expr(pred, env, defs)?)?;
            self.require(ok);
        }
        let value = self.eval_block(&f.body, env, defs)?;
        if !f.ensures.is_empty() {
            let mut scope = env.clone();
            scope.insert("result".into(), value.clone());
            for post in &f.ensures {
                let ok = Self::expect_bool(&self.eval_expr(post, &scope, defs)?)?;
                self.require(ok);
            }
        }
        Ok(value)
    }

    fn eval_helper(
        &mut self,
        f: &FnDecl,
        env: BTreeMap<String, SymVal>,
        defs: TypeDefs<'_>,
    ) -> Result<SymVal, String> {
        let saved_v1_fallback = self.allow_v1_unversioned_records;
        self.allow_v1_unversioned_records = false;
        let res = (|| -> Result<SymVal, String> {
            let mut coerced_env = BTreeMap::new();
            for p in &f.params {
                let value = env.get(&p.name).ok_or("missing helper argument")?;
                self.check_value_against_type(&p.ty, value, defs, &env)?;
                coerced_env.insert(
                    p.name.clone(),
                    Self::coerce_sym_to_type(&p.ty, value.clone(), defs)?,
                );
            }
            let value = self.eval_entry(f, &coerced_env, defs)?;
            let ret_ty = f.ret_ty.as_ref().ok_or("expected helper return type")?;
            Self::check_param_type_compat(ret_ty, f.body.tail.as_deref(), &value, defs, false)?;
            self.check_value_against_type(ret_ty, &value, defs, &coerced_env)?;
            Self::coerce_sym_to_type(ret_ty, value, defs)
        })();
        self.allow_v1_unversioned_records = saved_v1_fallback;
        res
    }

    fn eval_expr(
        &mut self,
        expr: &Expr,
        env: &BTreeMap<String, SymVal>,
        defs: TypeDefs<'_>,
    ) -> Result<SymVal, String> {
        match &expr.kind {
            ExprKind::Int(n) => {
                let term = if *n < 0 {
                    format!("(- {})", -(*n as i128))
                } else {
                    n.to_string()
                };
                Ok(SymVal::Scalar {
                    sort: ScalarSort::Int(ScalarKind::I64),
                    source_ty: Some("Int".into()),
                    frontend_kind: None,
                    term,
                })
            }
            ExprKind::Bool(b) => Ok(SymVal::Scalar {
                sort: ScalarSort::Bool,
                source_ty: Some("Bool".into()),
                frontend_kind: None,
                term: if *b { "true".into() } else { "false".into() },
            }),
            ExprKind::Str(s) => Ok(SymVal::Scalar {
                sort: ScalarSort::Text,
                source_ty: Some("Text".into()),
                frontend_kind: None,
                term: text_term(s),
            }),
            ExprKind::Ident(s) => {
                if let Some(v) = env.get(s) {
                    return Ok(v.clone());
                }
                if let Some(ename) = self.resolve_unqualified_variant(s)? {
                    let t = self.tag_of(&ename, s);
                    let mut possible_tags = BTreeSet::new();
                    possible_tags.insert(t);
                    let decl_ty = if ename == "Option" && s == "None" {
                        Some(TypeExpr::Named {
                            name: "Option".into(),
                            version: None,
                            args: vec![TypeExpr::Named {
                                name: "Any".into(),
                                version: None,
                                args: Vec::new(),
                                span: expr.span,
                            }],
                            span: expr.span,
                        })
                    } else {
                        None
                    };
                    return Ok(SymVal::Enum {
                        enum_name: ename.clone(),
                        source_ty: Some(ename),
                        decl_ty,
                        tag: t.to_string(),
                        possible_tags,
                        payloads: BTreeMap::new(),
                    });
                }
                Err(format!("unresolved identifier `{}` in migration lens", s))
            }
            ExprKind::Field { target, field } => {
                // Qualified zero-arg enum constructor like `Mode.Legacy` or `Archive.WasZero`
                if let ExprKind::Ident(ename) = &target.kind {
                    if !env.contains_key(ename) {
                        if let Some(variants) = self.known_enum_variants.get(ename) {
                            if !variants.contains(field) {
                                return Err(format!(
                                    "enum `{}` has no variant `{}`",
                                    ename, field
                                ));
                            }
                            let t = self.tag_of(ename, field);
                            let mut possible_tags = BTreeSet::new();
                            possible_tags.insert(t);
                            return Ok(SymVal::Enum {
                                enum_name: ename.clone(),
                                source_ty: Some(ename.clone()),
                                decl_ty: None,
                                tag: t.to_string(),
                                possible_tags,
                                payloads: BTreeMap::new(),
                            });
                        }
                    }
                }
                let tv = self.eval_expr(target, env, defs)?;
                match tv {
                    SymVal::Record { name, fields, .. } => fields
                        .get(field)
                        .cloned()
                        .ok_or_else(|| format!("record `{}` has no field `{}`", name, field)),
                    _ => Err(format!("field access `.{}` on non-record value", field)),
                }
            }
            ExprKind::TupleIndex { target, index } => {
                let tv = self.eval_expr(target, env, defs)?;
                match tv {
                    SymVal::Tuple { elems, .. } => elems
                        .get(*index)
                        .cloned()
                        .ok_or_else(|| format!("tuple index `.{}` out of range", index)),
                    _ => Err(format!("tuple index `.{}` on non-tuple value", index)),
                }
            }
            ExprKind::Tuple(elems) => {
                let mut out = Vec::with_capacity(elems.len());
                for e in elems {
                    out.push(self.eval_expr(e, env, defs)?);
                }
                Ok(SymVal::Tuple {
                    source_ty: None,
                    elems: out,
                })
            }
            ExprKind::RecordLit {
                name,
                version,
                fields,
            } => {
                let mut raw_fields = BTreeMap::new();
                for (fname, fexpr) in fields {
                    let val = self.eval_expr(fexpr, env, defs)?;
                    if raw_fields.insert(fname.clone(), val).is_some() {
                        return Err(format!(
                            "duplicate field `{fname}` in record literal `{name}`"
                        ));
                    }
                }
                let empty_archives = BTreeMap::new();
                let top_defs = TypeDefs {
                    archives: &empty_archives,
                    ..defs
                };
                // JIT and LLVM AOT zero-initialize omitted fields rather than evaluating `= default`.
                // Therefore, a record literal is ONLY soundly modelable when EVERY declared field
                // is explicitly provided; omitted defaulted fields fail closed!
                let lit_exact_match = |rec: &RecordDecl| {
                    rec.fields.len() == raw_fields.len()
                        && rec.fields.iter().all(|f| raw_fields.contains_key(&f.name))
                };
                let (decl, field_defs, resolved_ver): (RecordDecl, TypeDefs<'_>, Option<String>) =
                    if let Some(ver) = version {
                        if self.v1_ver == Some(ver.as_str()) {
                            let rec = self.v1_defs.records.get(name).cloned().ok_or_else(|| {
                                format!("unknown V1 record `{name}@{ver}` in migration lens")
                            })?;
                            (rec, self.v1_defs, Some(ver.clone()))
                        } else if self.v2_ver == Some(ver.as_str()) {
                            let rec = self.v2_defs.records.get(name).cloned().ok_or_else(|| {
                                format!("unknown V2 record `{name}@{ver}` in migration lens")
                            })?;
                            (rec, self.v2_defs, Some(ver.clone()))
                        } else {
                            return Err(format!(
                                "unknown record version `{name}@{ver}` in migration lens"
                            ));
                        }
                    } else if let Some(arch) =
                        defs.archives.get(name).filter(|r| lit_exact_match(r))
                    {
                        (arch.clone(), defs, None)
                    } else if let Some(rec) = defs.records.get(name).filter(|r| lit_exact_match(r))
                    {
                        let ver_tag = if rec.attrs.iter().any(|a| a.name == "evolve.schema") {
                            self.v2_ver.map(str::to_string)
                        } else {
                            None
                        };
                        (rec.clone(), top_defs, ver_tag)
                    } else if self.allow_v1_unversioned_records {
                        if let Some(rec) = self
                            .v1_defs
                            .records
                            .get(name)
                            .filter(|r| lit_exact_match(r))
                        {
                            let ver_tag = if rec.attrs.iter().any(|a| a.name == "evolve.schema") {
                                self.v1_ver.map(str::to_string)
                            } else {
                                None
                            };
                            (rec.clone(), self.v1_defs, ver_tag)
                        } else {
                            return Err(format!(
                                "record literal `{name}` does not explicitly initialize all declared fields (omitted defaulted fields are unsupported in migration verifier)"
                            ));
                        }
                    } else {
                        return Err(format!(
                            "record literal `{name}` does not explicitly initialize all declared V2 fields (omitted defaulted fields are unsupported in migration verifier)"
                        ));
                    };

                if !lit_exact_match(&decl) {
                    return Err(format!(
                        "record literal `{}` must explicitly specify all declared fields of `{}` (omitted defaulted fields are unsupported in migration verifier)",
                        if let Some(v) = version {
                            format!("{name}@{v}")
                        } else {
                            name.clone()
                        },
                        decl.name
                    ));
                }

                let mut fvals = BTreeMap::new();
                for f in &decl.fields {
                    let raw = raw_fields.remove(&f.name).ok_or_else(|| {
                        format!(
                            "record literal `{name}` missing field `{}`",
                            f.name
                        )
                    })?;
                    let f_expr = fields.iter().find(|(fnm, _)| fnm == &f.name).map(|(_, e)| e);
                    Self::check_param_type_compat(&f.ty, f_expr, &raw, field_defs, false)?;
                    let coerced = Self::coerce_sym_to_type(&f.ty, raw, field_defs)?;
                    fvals.insert(f.name.clone(), coerced);
                }
                for f in &decl.fields {
                    let fv = fvals[&f.name].clone();
                    self.check_value_against_type(&f.ty, &fv, field_defs, &fvals)?;
                    if let Some(pred) = &f.predicate {
                        let mut local = fvals.clone();
                        local.insert("self".into(), fv);
                        let test = Self::expect_bool(&self.eval_expr(pred, &local, field_defs)?)?;
                        self.require(test);
                    }
                }
                let rec_val = SymVal::Record {
                    name: name.clone(),
                    version: resolved_ver,
                    source_ty: Some(name.clone()),
                    fields: fvals.clone(),
                };
                if !decl.where_clauses.is_empty() {
                    let mut local = fvals;
                    local.insert("self".into(), rec_val.clone());
                    for pred in &decl.where_clauses {
                        let test = Self::expect_bool(&self.eval_expr(pred, &local, field_defs)?)?;
                        self.require(test);
                    }
                }
                Ok(rec_val)
            }
            ExprKind::Call { callee, args } => {
                if args.iter().any(|a| a.name.is_some()) {
                    return Err(
                        "named arguments are not supported in migration lens calls (runtime binds arguments positionally)"
                            .into(),
                    );
                }
                // Support `.eq(other)` method calls (including `@derive(Eq)` expansions and
                // user-defined `impl Eq` / inherent `fn eq` on scalar, record, and enum types).
                if let ExprKind::Field { target, field } = &callee.kind {
                    if field == "eq" && args.len() == 1 {
                        let is_enum_ctor = matches!(&target.kind, ExprKind::Ident(ename) if !env.contains_key(ename) && self.known_enum_variants.contains_key(ename));
                        if !is_enum_ctor {
                            let tv = self.eval_expr(target, env, defs)?;
                            let av = self.eval_expr(&args[0].value, env, defs)?;
                            let eq = self.eval_method_eq(&tv, &av, Some(&args[0].value), defs)?;
                            return Ok(SymVal::Scalar {
                                sort: ScalarSort::Bool,
                                source_ty: Some("Bool".into()),
                                frontend_kind: None,
                                term: eq,
                            });
                        }
                    }
                }
                let (qualified_enum, cname): (Option<String>, &str) = match &callee.kind {
                    ExprKind::Ident(s) => (None, s.as_str()),
                    ExprKind::Field { target, field } => {
                        if let ExprKind::Ident(ename) = &target.kind {
                            if let Some(variants) = self.known_enum_variants.get(ename) {
                                if !variants.contains(field) {
                                    return Err(format!(
                                        "enum `{}` has no variant `{}`",
                                        ename, field
                                    ));
                                }
                                (Some(ename.clone()), field.as_str())
                            } else {
                                return Err("unsupported method call in migration lens".into());
                            }
                        } else {
                            return Err("unsupported callee in migration lens".into());
                        }
                    }
                    _ => return Err("unsupported indirect call in migration lens".into()),
                };

                // Unqualified user-defined pure functions take precedence at runtime over
                // unqualified builtin/enum variants (matching `lib.rs:6265` & `llvm_aot.rs:10571`,
                // e.g. `pub pure fn None() Option[Int] { Some(7) }` or `pub pure fn Some(x Int) ...`).
                if qualified_enum.is_none() {
                    if let Some(helper) = defs.pure_fns.get(cname) {
                        if helper.params.len() != args.len()
                            || !helper.type_params.is_empty()
                            || helper.is_async
                        {
                            return Err(format!(
                                "unsupported signature or arity for migration helper `{cname}`"
                            ));
                        }
                        let empty_archives = BTreeMap::new();
                        let helper_defs = TypeDefs {
                            archives: &empty_archives,
                            ..defs
                        };
                        let mut bindings = BTreeMap::new();
                        for (param, arg) in helper.params.iter().zip(args.iter()) {
                            let value = self.eval_expr(&arg.value, env, defs)?;
                            Self::check_param_type_compat(
                                &param.ty,
                                Some(&arg.value),
                                &value,
                                helper_defs,
                                false,
                            )?;
                            if param.is_inout
                                || bindings.insert(param.name.clone(), value).is_some()
                            {
                                return Err(format!("unsupported argument binding for `{cname}`"));
                            }
                        }
                        if !self.active_helpers.insert(cname.to_owned()) {
                            return Err(format!("recursive migration helper `{cname}`"));
                        }
                        let result = self.eval_helper(helper, bindings, helper_defs);
                        self.active_helpers.remove(cname);
                        return result;
                    }
                }

                // Builtin or user enum variant constructor (`Some(x)`, `Ok(x)`, `Err(x)`, `Enum.Var(...)`)
                let variant_enum = match qualified_enum {
                    Some(en) => Some(en),
                    None => self.resolve_unqualified_variant(cname)?,
                };
                if let Some(enum_name) = variant_enum {
                    let t = self.tag_of(&enum_name, cname);
                    let mut pvals = Vec::with_capacity(args.len());
                    for a in args {
                        pvals.push(self.eval_expr(&a.value, env, defs)?);
                    }
                    if enum_name == "Option" {
                        if cname == "None" {
                            return Err(
                                "`None` is a unit value, not a callable constructor (matches E0201/E0207); write `None` instead of `None()`"
                                    .into(),
                            );
                        }
                        let expected_arity = match cname {
                            "Some" => 1,
                            _ => {
                                return Err(format!(
                                    "unknown Option variant `{cname}` in migration lens"
                                ));
                            }
                        };
                        if pvals.len() != expected_arity {
                            return Err(format!(
                                "builtin constructor `Option.{cname}` expects {} argument(s), found {} (matches E0202)",
                                expected_arity,
                                pvals.len()
                            ));
                        }
                    } else if enum_name == "Result" {
                        let expected_arity = match cname {
                            "Ok" | "Err" => 1,
                            _ => {
                                return Err(format!(
                                    "unknown Result variant `{cname}` in migration lens"
                                ));
                            }
                        };
                        if pvals.len() != expected_arity {
                            return Err(format!(
                                "builtin constructor `Result.{cname}` expects {} argument(s), found {} (matches E0202)",
                                expected_arity,
                                pvals.len()
                            ));
                        }
                    }
                    let empty_archives = BTreeMap::new();
                    let top_defs = TypeDefs {
                        archives: &empty_archives,
                        ..defs
                    };
                    let enum_decl_and_defs = defs
                        .enums
                        .get(&enum_name)
                        .map(|ed| (ed.clone(), top_defs))
                        .or_else(|| {
                            self.v1_defs
                                .enums
                                .get(&enum_name)
                                .map(|ed| (ed.clone(), self.v1_defs))
                        });
                    if let Some((ed, ed_defs)) = enum_decl_and_defs {
                        if let Some(vdecl) = ed.variants.iter().find(|v| v.name == cname) {
                            if vdecl.fields.len() != pvals.len() {
                                return Err(format!(
                                    "enum variant `{enum_name}.{cname}` expects {} payload argument(s), found {}",
                                    vdecl.fields.len(),
                                    pvals.len()
                                ));
                            }
                            let mut coerced = Vec::with_capacity(pvals.len());
                            let mut v_env = BTreeMap::new();
                            for (pf, pv) in vdecl.fields.iter().zip(pvals.into_iter()) {
                                // Matches `checker.rs` E0205: enum variant payload arguments do NOT
                                // coerce untyped literals or mismatched widths/types implicitly.
                                Self::check_param_type_compat(&pf.ty, None, &pv, ed_defs, false)?;
                                let c = Self::coerce_sym_to_type(&pf.ty, pv, ed_defs)?;
                                v_env.insert(pf.name.clone(), c.clone());
                                coerced.push(c);
                            }
                            for (pf, pv) in vdecl.fields.iter().zip(coerced.iter()) {
                                self.check_value_against_type(&pf.ty, pv, ed_defs, &v_env)?;
                            }
                            pvals = coerced;
                        }
                    }
                    let mk_any = || TypeExpr::Named {
                        name: "Any".into(),
                        version: None,
                        args: Vec::new(),
                        span: expr.span,
                    };
                    let ctor_decl_ty = if enum_name == "Option" && cname == "Some" {
                        Some(TypeExpr::Named {
                            name: "Option".into(),
                            version: None,
                            args: vec![Self::sym_static_ty(&pvals[0]).unwrap_or_else(mk_any)],
                            span: expr.span,
                        })
                    } else if enum_name == "Result" && cname == "Ok" {
                        Some(TypeExpr::Named {
                            name: "Result".into(),
                            version: None,
                            args: vec![
                                Self::sym_static_ty(&pvals[0]).unwrap_or_else(mk_any),
                                mk_any(),
                            ],
                            span: expr.span,
                        })
                    } else if enum_name == "Result" && cname == "Err" {
                        Some(TypeExpr::Named {
                            name: "Result".into(),
                            version: None,
                            args: vec![
                                mk_any(),
                                Self::sym_static_ty(&pvals[0]).unwrap_or_else(mk_any),
                            ],
                            span: expr.span,
                        })
                    } else {
                        None
                    };
                    let mut possible_tags = BTreeSet::new();
                    possible_tags.insert(t);
                    let mut payloads = BTreeMap::new();
                    if !pvals.is_empty() {
                        payloads.insert(cname.to_string(), pvals);
                    }
                    return Ok(SymVal::Enum {
                        enum_name: enum_name.clone(),
                        source_ty: Some(enum_name),
                        decl_ty: ctor_decl_ty,
                        tag: t.to_string(),
                        possible_tags,
                        payloads,
                    });
                }

                Err(format!(
                    "unsupported or unanalyzed function call `{}` in migration lens",
                    cname
                ))
            }
            ExprKind::Unary { op, expr: inner } => {
                let iv = self.eval_expr(inner, env, defs)?;
                match op {
                    UnOp::Neg => {
                        let t = Self::expect_int(&iv)?;
                        self.checked_integer(&iv, format!("(- {t})"))
                    }
                    UnOp::Not => {
                        let t = Self::expect_bool(&iv)?;
                        Ok(SymVal::Scalar {
                            sort: ScalarSort::Bool,
                            source_ty: Some("Bool".into()),
                            frontend_kind: None,
                            term: format!("(not {})", t),
                        })
                    }
                    _ => Err("unsupported unary operator in migration lens".into()),
                }
            }
            ExprKind::Binary { op, left, right } => {
                let lv = self.eval_expr(left, env, defs)?;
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
                let rv = self.eval_expr(right, env, defs)?;
                self.path_cond = saved;
                match op {
                    BinOp::Eq => {
                        Self::check_int_operand_compat(left, &lv, right, &rv)?;
                        let eq = self.eval_source_eq(&lv, &rv, defs)?;
                        Ok(SymVal::Scalar {
                            sort: ScalarSort::Bool,
                            source_ty: Some("Bool".into()),
                            frontend_kind: None,
                            term: eq,
                        })
                    }
                    BinOp::Ne => {
                        Self::check_int_operand_compat(left, &lv, right, &rv)?;
                        let eq = self.eval_source_eq(&lv, &rv, defs)?;
                        Ok(SymVal::Scalar {
                            sort: ScalarSort::Bool,
                            source_ty: Some("Bool".into()),
                            frontend_kind: None,
                            term: format!("(not {})", eq),
                        })
                    }
                    BinOp::And => {
                        let l = Self::expect_bool(&lv)?;
                        let r = Self::expect_bool(&rv)?;
                        Ok(SymVal::Scalar {
                            sort: ScalarSort::Bool,
                            source_ty: Some("Bool".into()),
                            frontend_kind: None,
                            term: format!("(and {} {})", l, r),
                        })
                    }
                    BinOp::Or => {
                        let l = Self::expect_bool(&lv)?;
                        let r = Self::expect_bool(&rv)?;
                        Ok(SymVal::Scalar {
                            sort: ScalarSort::Bool,
                            source_ty: Some("Bool".into()),
                            frontend_kind: None,
                            term: format!("(or {} {})", l, r),
                        })
                    }
                    BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                        let l = Self::expect_int(&lv)?;
                        let r = Self::expect_int(&rv)?;
                        Self::check_int_operand_compat(left, &lv, right, &rv)?;
                        let (
                            SymVal::Scalar {
                                sort: ScalarSort::Int(lk_be),
                                ..
                            },
                            SymVal::Scalar {
                                sort: ScalarSort::Int(rk_be),
                                ..
                            },
                        ) = (&lv, &rv)
                        else {
                            unreachable!()
                        };
                        // Match `llvm_aot.rs:9149-9156` & Cranelift JIT signedness selection!
                        let eff_sk = if *lk_be == ScalarKind::I64
                            && *rk_be != ScalarKind::I64
                            && matches!(left.kind, ExprKind::Int(_))
                        {
                            *rk_be
                        } else {
                            *lk_be
                        };
                        let l_eff = Self::reinterpret_int_term(&l, *lk_be, eff_sk);
                        let r_eff = Self::reinterpret_int_term(&r, *rk_be, eff_sk);
                        let sym = match op {
                            BinOp::Lt => "<",
                            BinOp::Le => "<=",
                            BinOp::Gt => ">",
                            BinOp::Ge => ">=",
                            _ => unreachable!(),
                        };
                        Ok(SymVal::Scalar {
                            sort: ScalarSort::Bool,
                            source_ty: Some("Bool".into()),
                            frontend_kind: None,
                            term: format!("({} {} {})", sym, l_eff, r_eff),
                        })
                    }
                    BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod => {
                        let l = Self::expect_int(&lv)?;
                        let r = Self::expect_int(&rv)?;
                        Self::check_int_operand_compat(left, &lv, right, &rv)?;
                        let (
                            SymVal::Scalar {
                                sort: ScalarSort::Int(lk_be),
                                ..
                            },
                            SymVal::Scalar {
                                sort: ScalarSort::Int(rk_be),
                                ..
                            },
                        ) = (&lv, &rv)
                        else {
                            unreachable!()
                        };
                        let lk_fe = Self::sym_frontend_int_kind(&lv).unwrap_or(*lk_be);
                        let rk_fe = Self::sym_frontend_int_kind(&rv).unwrap_or(*rk_be);
                        // Matches `checker.rs:2665-2677` (`infer_expr_type` with `expected = None`),
                        // `llvm_aot.rs:9149`, and `lower_interfaces.rs:709`: ONLY a bare
                        // `ExprKind::Int(_)` left operand adopts the right operand's integer kind.
                        // A compound untyped left like `(0 + 0) + a` infers `Int` (`I64`) unless an
                        // outer expected scalar type pushes down into `left` (handled in
                        // `check_param_type_compat::expr_adopts_expected_int_kind`).
                        let fe_kind = if matches!(left.kind, ExprKind::Int(_)) {
                            rk_fe
                        } else {
                            lk_fe
                        };
                        let eff_sk = if *lk_be == ScalarKind::I64
                            && *rk_be != ScalarKind::I64
                            && matches!(left.kind, ExprKind::Int(_))
                        {
                            *rk_be
                        } else {
                            *lk_be
                        };
                        let static_source_ty = if matches!(left.kind, ExprKind::Int(_)) {
                            Self::sym_source_ty(&rv)
                        } else {
                            Self::sym_source_ty(&lv)
                        };
                        let l_eff = Self::reinterpret_int_term(&l, *lk_be, eff_sk);
                        let r_eff = Self::reinterpret_int_term(&r, *rk_be, eff_sk);
                        let term = match op {
                            BinOp::Add => format!("(+ {l_eff} {r_eff})"),
                            BinOp::Sub => format!("(- {l_eff} {r_eff})"),
                            BinOp::Mul => format!("(* {l_eff} {r_eff})"),
                            BinOp::Div | BinOp::Mod => {
                                self.require(format!("(distinct {r_eff} 0)"));
                                let q = encode_smt_tdiv(&l_eff, &r_eff);
                                if *op == BinOp::Div {
                                    q
                                } else {
                                    self.require(int_domain(eff_sk, &q));
                                    format!("(- {l_eff} (* {r_eff} {q}))")
                                }
                            }
                            _ => unreachable!(),
                        };
                        self.require(int_domain(eff_sk, &term));
                        Ok(SymVal::Scalar {
                            sort: ScalarSort::Int(eff_sk),
                            source_ty: static_source_ty
                                .or_else(|| Some(eff_sk.canonical_name().to_string())),
                            frontend_kind: Some(fe_kind),
                            term,
                        })
                    }
                    _ => Err(format!(
                        "unsupported binary operator `{:?}` in migration lens",
                        op
                    )),
                }
            }
            ExprKind::Cast { expr: inner, ty } => {
                let iv = self.eval_expr(inner, env, defs)?;
                let ScalarSort::Int(kind) = field_scalar_sort(ty, defs.aliases)? else {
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
                let cast_source_ty = match ty {
                    TypeExpr::Named { name, args, .. } if args.is_empty() => Some(name.clone()),
                    _ => Some(kind.canonical_name().to_string()),
                };
                let value = SymVal::Scalar {
                    sort: ScalarSort::Int(kind),
                    source_ty: cast_source_ty,
                    frontend_kind: Some(kind),
                    term,
                };
                self.check_value_against_type(ty, &value, defs, env)?;
                Ok(value)
            }
            ExprKind::Block(b) => self.eval_block(b, env, defs),
            ExprKind::If {
                cond,
                then_block,
                else_branch,
            } => {
                let cv = self.eval_expr(cond, env, defs)?;
                let c_smt = Self::expect_bool(&cv)?;
                let Some(else_expr) = else_branch.as_deref() else {
                    return Err(
                        "`if` expression in migration lens must have an `else` branch".into(),
                    );
                };
                let saved_pc = self.path_cond.clone();
                self.path_cond = conjoin(&[saved_pc.clone(), c_smt.clone()]);
                let tv = self.eval_block(then_block, env, defs)?;
                self.path_cond = conjoin(&[saved_pc.clone(), format!("(not {})", c_smt)]);
                let ev = self.eval_expr(else_expr, env, defs)?;
                self.path_cond = saved_pc;
                self.merge_sym(&c_smt, tv, ev, defs)
            }
            ExprKind::Match { scrutinee, arms } => {
                let sv = self.eval_expr(scrutinee, env, defs)?;
                self.eval_match(&sv, arms, env, defs)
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
        defs: TypeDefs<'_>,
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
                let lit = match sv {
                    // Cranelift JIT and LLVM AOT compare `Pattern::Int(i64)` against the raw
                    // 64-bit register via `icmp eq i64`, so a `UInt64` scrutinee matches the
                    // unsigned 64-bit two's-complement bit-pattern of `n` (e.g. `-1` == `u64::MAX`).
                    SymVal::Scalar {
                        sort: ScalarSort::Int(ScalarKind::U64),
                        ..
                    } => (*n as u64).to_string(),
                    _ => {
                        if *n < 0 {
                            format!("(- {})", -(*n as i128))
                        } else {
                            n.to_string()
                        }
                    }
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
                    ..
                } = sv
                else {
                    return Err("text pattern on non-text scrutinee".into());
                };
                let id = text_term(s);
                Ok(Some((format!("(= {} {})", t, id), BTreeMap::new())))
            }
            Pattern::Variant { name, binding, .. } => {
                let SymVal::Enum {
                    enum_name,
                    decl_ty,
                    tag,
                    possible_tags,
                    payloads,
                    ..
                } = sv
                else {
                    return Err(format!(
                        "variant pattern `{}` matched against non-enum value",
                        name
                    ));
                };
                let short = if let Some((pat_enum, vshort)) = name.rsplit_once('.') {
                    if pat_enum != enum_name {
                        return Err(format!(
                            "variant pattern `{}` does not match enum `{}`",
                            name, enum_name
                        ));
                    }
                    vshort
                } else {
                    name.as_str()
                };
                let expected_tag = self.tag_of(enum_name, short);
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
                        let bound_val = if let Some(dt) = decl_ty.as_ref() {
                            let ptys = Self::enum_variant_payload_tys(dt, short, defs);
                            if let Some(pt) = ptys.first() {
                                self.adopt_static_ty(pvals[0].clone(), pt, defs)?
                            } else {
                                pvals[0].clone()
                            }
                        } else {
                            pvals[0].clone()
                        };
                        binds.insert(bname.clone(), bound_val);
                    }
                }
                Ok(Some((cond, binds)))
            }
            Pattern::VariantMulti { name, patterns, .. } => {
                let SymVal::Enum {
                    enum_name,
                    decl_ty,
                    tag,
                    possible_tags,
                    payloads,
                    ..
                } = sv
                else {
                    return Err(format!(
                        "variant pattern `{}` matched against non-enum value",
                        name
                    ));
                };
                let short = if let Some((pat_enum, vshort)) = name.rsplit_once('.') {
                    if pat_enum != enum_name {
                        return Err(format!(
                            "variant pattern `{}` does not match enum `{}`",
                            name, enum_name
                        ));
                    }
                    vshort
                } else {
                    name.as_str()
                };
                let expected_tag = self.tag_of(enum_name, short);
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
                let ptys = decl_ty
                    .as_ref()
                    .map(|dt| Self::enum_variant_payload_tys(dt, short, defs))
                    .unwrap_or_default();
                let mut binds = BTreeMap::new();
                for (i, (subp, subv)) in patterns.iter().zip(pvals.iter()).enumerate() {
                    let aligned = if let Some(pt) = ptys.get(i) {
                        self.adopt_static_ty(subv.clone(), pt, defs)?
                    } else {
                        subv.clone()
                    };
                    let Some((sc, sb)) = self.match_pattern(subp, &aligned, defs)? else {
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
                let SymVal::Tuple { elems, .. } = sv else {
                    return Err("tuple pattern matched against non-tuple value".into());
                };
                if subpats.len() != elems.len() {
                    return Err("tuple pattern arity mismatch".into());
                }
                let mut conds = Vec::new();
                let mut binds = BTreeMap::new();
                for (subp, subv) in subpats.iter().zip(elems.iter()) {
                    let Some((sc, sb)) = self.match_pattern(subp, subv, defs)? else {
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
        defs: TypeDefs<'_>,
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
                    if let Some((pc, pb)) = self.match_pattern(pat, sv, defs)? {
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
                    let gv = self.eval_expr(g, env, defs)?;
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
                let val = self.eval_expr(&arm.body, env, defs)?;
                if full_cond == "true" {
                    covered_unconditionally = true;
                }
                reachable_arms.push((full_cond, val));
                continue;
            }

            let pat = &arm.patterns[0];
            let Some((pat_cond, binds)) = self.match_pattern(pat, sv, defs)? else {
                // Statically unreachable arm — skip safely!
                continue;
            };
            let mut arm_env = env.clone();
            arm_env.extend(binds);
            self.path_cond = conjoin(&[remaining.clone(), pat_cond.clone()]);
            let full_cond = if let Some(g) = &arm.guard {
                let gv = self.eval_expr(g, &arm_env, defs)?;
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
            let val = self.eval_expr(&arm.body, &arm_env, defs)?;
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
            let exhaust = if cases.len() == 1 {
                cases[0].to_string()
            } else {
                format!("(or {})", cases.join(" "))
            };
            self.require(exhaust);
        }

        // Fold reachable arms from back to front: (ite cond_0 val_0 (ite cond_1 val_1 ... last_val))
        let mut iter = reachable_arms.into_iter().rev();
        let (_, mut acc) = iter.next().unwrap();
        for (cond, val) in iter {
            acc = self.merge_sym(&cond, val, acc, defs)?;
        }
        // Match `lower_interfaces.rs:1219-1230` & `1341-1379`: static type of `match`
        // comes from the first arm in source order WITH its full pattern binding `TypeExpr`s in
        // scope (even if that arm is statically unreachable, and recursively for nested `match`es).
        let sv_static_ty = Self::sym_static_ty(sv);
        let ty_env: BTreeMap<String, TypeExpr> = env
            .iter()
            .filter_map(|(k, v)| Self::sym_static_ty(v).map(|t| (k.clone(), t)))
            .collect();
        let mut chosen_arm_ty: Option<TypeExpr> = None;
        let mut seen_arm_tys: Vec<TypeExpr> = Vec::with_capacity(arms.len());
        for arm in arms {
            let mut arm_ty_env = ty_env.clone();
            for pat in &arm.patterns {
                self.bind_pattern_static_tys(
                    Some(sv),
                    sv_static_ty.as_ref(),
                    pat,
                    &mut arm_ty_env,
                    defs,
                );
            }
            if let Some(g) = &arm.guard {
                self.infer_expr_static_ty(g, &arm_ty_env, defs)?;
            }
            let arm_ty = self.infer_expr_static_ty(&arm.body, &arm_ty_env, defs)?;
            for prev in &seen_arm_tys {
                self.check_branch_static_types_compat(prev, &arm_ty, defs)?;
            }
            if chosen_arm_ty.is_none()
                && !matches!(&arm_ty, TypeExpr::Named { name, .. } if name == "Any")
            {
                chosen_arm_ty = Some(arm_ty.clone());
            }
            seen_arm_tys.push(arm_ty);
        }
        if let Some(arm_ty) = chosen_arm_ty {
            acc = self.adopt_static_ty(acc, &arm_ty, defs)?;
        }
        Ok(acc)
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
        SymVal::Tuple { mut elems, .. } if elems.len() == 2 => {
            let arch = elems.pop().unwrap();
            let rec = elems.pop().unwrap();
            Ok((rec, Some(arch)))
        }
        rec @ SymVal::Record { .. } => Ok((rec, None)),
        _ => Err("migration `up`/`reup` must return `V2Record` or `(V2Record, Archive)`".into()),
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_lens_core(
    entity: &str,
    from_ver: &str,
    to_ver: &str,
    v1_ver: Option<&str>,
    v2_ver: Option<&str>,
    rec1: &RecordDecl,
    rec2: &RecordDecl,
    v1_defs: TypeDefs<'_>,
    v2_defs: TypeDefs<'_>,
    archive_decls: &[RecordDecl],
    up_fn: Option<&FnDecl>,
    down_fn: Option<&FnDecl>,
    reup_fn: Option<&FnDecl>,
    retain_fields: &[String],
    allow_loss_fields: &[String],
    retain_policies: Option<&[EvolutionFieldPolicy]>,
    allow_loss_policies: Option<&[EvolutionFieldPolicy]>,
    added_fields: &[String],
) -> LensVerification {
    let mut details = Vec::new();
    let mut totality_proved = false;
    let mut roundtrip_proved = false;
    let mut reup_proved: Option<bool> = None;
    let mut counterexample = BTreeMap::new();

    let fail_lens = |details: Vec<String>, reup_status: Option<bool>| LensVerification {
        entity: entity.to_string(),
        from_ver: from_ver.to_string(),
        to_ver: to_ver.to_string(),
        totality_proved: false,
        roundtrip_proved: false,
        reup_proved: reup_status,
        counterexample: BTreeMap::new(),
        retained_fields: retain_fields.to_vec(),
        allow_loss_fields: allow_loss_fields.to_vec(),
        details,
    };

    let Some(up_decl) = up_fn else {
        details.push("Law 1 FAILED: evolution lens is missing `up` function".into());
        return fail_lens(details, reup_fn.map(|_| false));
    };

    // Reject duplicate `@evolve.field(n)` / field identities anywhere in V1, V2, or archive schemas
    // BEFORE policy resolution or Z3 solving so duplicate slots can never silently shadow fields.
    if let Err(msg) = validate_schema_slot_uniqueness(rec1, v1_defs, "V1") {
        details.push(format!("Schema check FAILED: {msg}"));
        return fail_lens(details, reup_fn.map(|_| false));
    }
    if let Err(msg) = validate_schema_slot_uniqueness(rec2, v2_defs, "V2") {
        details.push(format!("Schema check FAILED: {msg}"));
        return fail_lens(details, reup_fn.map(|_| false));
    }
    let mut pre_evo_archives = BTreeMap::new();
    for a in archive_decls {
        pre_evo_archives.insert(a.name.clone(), a.clone());
    }
    let pre_lens_v2_defs = TypeDefs {
        archives: &pre_evo_archives,
        ..v2_defs
    };
    for a in archive_decls {
        if let Err(msg) = validate_schema_slot_uniqueness(a, pre_lens_v2_defs, "archive") {
            details.push(format!("Schema check FAILED: {msg}"));
            return fail_lens(details, reup_fn.map(|_| false));
        }
    }

    // Resolve version- and slot-bound `retain` / `allow_loss` policies before signature checks or Z3.
    let policies = match resolve_field_policies(
        rec1,
        rec2,
        v1_defs,
        v2_defs,
        up_decl,
        down_fn,
        retain_fields,
        allow_loss_fields,
        retain_policies,
        allow_loss_policies,
    ) {
        Ok(p) => p,
        Err(msg) => {
            details.push(format!("Policy check FAILED: {msg}"));
            return fail_lens(details, reup_fn.map(|_| false));
        }
    };

    // Validate exact signatures and resolve `reup` parameter roles once before running Z3.
    let (archive_ty, reup_plan): (Option<&TypeExpr>, Option<ReupParamPlan>) =
        if let Some(down_decl) = down_fn {
            match validate_lens_signatures(
                rec1,
                rec2,
                v1_ver,
                v2_ver,
                up_decl,
                down_decl,
                reup_fn,
                &policies,
            ) {
                Ok(sig) => (sig.archive_ty, sig.reup_plan),
                Err(msg) => {
                    details.push(format!("Signature check FAILED: {msg}"));
                    return fail_lens(details, reup_fn.map(|_| false));
                }
            }
        } else {
            if up_decl.params.len() != 1 {
                details.push(format!(
                    "Signature check FAILED: `up` expected 1 parameter of type `{}`, found {}",
                    rec1.name,
                    up_decl.params.len()
                ));
                return fail_lens(details, reup_fn.map(|_| false));
            }
            if let Err(msg) = expect_record_type(
                &up_decl.params[0].ty,
                &rec1.name,
                v1_ver,
                &format!("up (`{}`) parameter `{}`", up_decl.name, up_decl.params[0].name),
            ) {
                details.push(format!("Signature check FAILED: {msg}"));
                return fail_lens(details, reup_fn.map(|_| false));
            }
            let at = match up_decl
                .ret_ty
                .as_ref()
                .ok_or_else(|| format!("up (`{}`): missing return type", up_decl.name))
                .and_then(|rt| {
                    extract_up_return_types(
                        rt,
                        &rec2.name,
                        v2_ver,
                        &format!("up (`{}`) return type", up_decl.name),
                    )
                }) {
                Ok(at) => at,
                Err(msg) => {
                    details.push(format!("Signature check FAILED: {msg}"));
                    return fail_lens(details, reup_fn.map(|_| false));
                }
            };
            let plan = match reup_fn {
                Some(reup) => match resolve_reup_params(reup, rec2, at, &policies) {
                    Ok(p) => Some(p),
                    Err(msg) => {
                        details.push(format!("Signature check FAILED: {msg}"));
                        return fail_lens(details, Some(false));
                    }
                },
                None => None,
            };
            (at, plan)
        };

    // Scope evolution-local `archive` declarations ONLY to `lens_v2_defs` (used for archive
    // types and lens bodies). Neither `v1_defs` nor top-level `v2_defs` sees `evo_archives`,
    // so an `archive Payload` in V2 can never shadow a V1 or V2 `record Payload`.
    let mut evo_archives = BTreeMap::new();
    for a in archive_decls {
        evo_archives.insert(a.name.clone(), a.clone());
    }
    let lens_v2_defs = TypeDefs {
        archives: &evo_archives,
        ..v2_defs
    };

    let mut eval = LensEval::new(v1_defs, v2_defs, v1_ver, v2_ver);

    // 1. Construct symbolic input `old ∈ V1` using V1's OWN type definitions (`v1_defs`)!
    let old_sym = match eval.fresh_sym_for_record(rec1, v1_ver, v1_defs) {
        Ok(v) => v,
        Err(e) => {
            details.push(format!("Law 1 UNKNOWN (Fail-Closed): {}", e));
            return fail_lens(details, reup_fn.map(|_| false));
        }
    };
    let p1_old = match eval.collect_obligations(|e| {
        e.check_record_value(rec1, v1_ver, &old_sym, v1_defs)
    }) {
        Ok(p) => p,
        Err(e) => {
            details.push(format!("Law 1 UNKNOWN (Fail-Closed): {}", e));
            return fail_lens(details, reup_fn.map(|_| false));
        }
    };

    // 2. Symbolically execute `up(old)` reading actual returned `(v2_rec, archive)`
    let mut up_env = BTreeMap::new();
    up_env.insert(up_decl.params[0].name.clone(), old_sym.clone());
    let up_raw = match eval.eval_entry(up_decl, &up_env, lens_v2_defs) {
        Ok(v) => v,
        Err(e) => {
            details.push(format!(
                "Law 1 UNKNOWN (Fail-Closed) evaluating `up`: {}",
                e
            ));
            return fail_lens(details, reup_fn.map(|_| false));
        }
    };
    let (up_v2_rec, up_arch_opt) = match split_up_result(up_raw) {
        Ok(pair) => pair,
        Err(e) => {
            details.push(format!("Law 1 FAILED: {}", e));
            return fail_lens(details, reup_fn.map(|_| false));
        }
    };

    // 3. Law 1 (Totality & Target Validity): ∀x ∈ V1. P_v2(up(x).0) ∧ ArchiveValid(up(x).1)
    let p2_up = match eval.collect_obligations(|e| {
        e.check_record_value(rec2, v2_ver, &up_v2_rec, v2_defs)
    }) {
        Ok(p) => p,
        Err(e) => {
            details.push(format!("Law 1 UNKNOWN (Fail-Closed): {}", e));
            return fail_lens(details, reup_fn.map(|_| false));
        }
    };
    let arch_inv = match (archive_ty, &up_arch_opt) {
        (Some(arch_ty), Some(av)) => match eval.collect_obligations(|e| {
            e.check_value_against_type(arch_ty, av, lens_v2_defs, &BTreeMap::new())
        }) {
            Ok(p) => p,
            Err(e) => {
                details.push(format!(
                    "Law 1 UNKNOWN (Fail-Closed) archive invariant: {}",
                    e
                ));
                return fail_lens(details, reup_fn.map(|_| false));
            }
        },
        (None, None) => "true".into(),
        _ => {
            details.push(
                "Law 1 FAILED: `up` returned value shape does not match declared archive type"
                    .into(),
            );
            return fail_lens(details, reup_fn.map(|_| false));
        }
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
            let clean = eval.format_record_counterexample(&ce, &old_sym);
            details.push(format!("Law 1 FAILED: counterexample {:?}", clean));
            counterexample = clean;
        }
        SmtOutcome::Unknown(u) => details.push(format!("Law 1 UNKNOWN (Fail-Closed): {}", u)),
    }

    // 4. Law 2 (Round-Trip / PutGet): ∀x ∈ V1. down(up(x).0, up(x).1) == x (all non-allow_loss V1 fields!)
    if let Some(down_decl) = down_fn {
        let mut down_env = BTreeMap::new();
        down_env.insert(down_decl.params[0].name.clone(), up_v2_rec.clone());
        if down_decl.params.len() >= 2 {
            let arch_arg = match &up_arch_opt {
                Some(av) => av.clone(),
                None => {
                    let none_tag = eval.tag_of("Option", "None");
                    let mut possible_tags = BTreeSet::new();
                    possible_tags.insert(none_tag);
                    SymVal::Enum {
                        enum_name: "Option".into(),
                        source_ty: None,
                        decl_ty: None,
                        tag: none_tag.to_string(),
                        possible_tags,
                        payloads: BTreeMap::new(),
                    }
                }
            };
            down_env.insert(down_decl.params[1].name.clone(), arch_arg);
        }
        eval.allow_v1_unversioned_records = true;
        let down_eval_res = eval.eval_entry(down_decl, &down_env, lens_v2_defs);
        eval.allow_v1_unversioned_records = false;
        match down_eval_res {
            Ok(down_v1_rec) => {
                // Verify ALL fields of V1 (except those explicitly in `allow_loss`) round-trip identically!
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
                    let mut field_eqs = vec![eval.collect_obligations(|e| {
                        e.check_record_value(rec1, v1_ver, &down_v1_rec, v1_defs)
                    })?];
                    for f in &rec1.fields {
                        let Some(df) = down_fields.get(&f.name) else {
                            return Err(format!(
                                "`down` result is missing V1 field `{}`",
                                f.name
                            ));
                        };
                        let slot = vec![field_identity_key(f)];
                        if slot_path_covered(&slot, &policies.v1_allowed_loss_slot_paths) {
                            continue;
                        }
                        let of = old_fields.get(&f.name).unwrap();
                        let eq = eval.sym_eq_with_allow_loss(
                            df,
                            of,
                            &f.ty,
                            v1_defs,
                            &slot,
                            &policies.v1_allowed_loss_slot_paths,
                            &mut BTreeSet::new(),
                        )?;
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
                                let clean = eval.format_record_counterexample(&ce, &old_sym);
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
    } else {
        details.push("Law 2 FAILED: evolution lens is missing `down` function".into());
    }

    // A real V2 writer can produce values outside up(V1). Check the V1
    // domain independently on every valid V2 row and well-formed archive.
    if roundtrip_proved && let Some(down) = down_fn {
        let mut arbitrary = LensEval::new(v1_defs, v2_defs, v1_ver, v2_ver);
        let result = (|| -> Result<_, String> {
            let row = arbitrary.fresh_sym_for_record(rec2, v2_ver, v2_defs)?;
            let mut args = BTreeMap::from([(down.params[0].name.clone(), row.clone())]);
            let mut q = SmtQuery::new(BTreeMap::new());
            q.premises.push(
                arbitrary
                    .collect_obligations(|e| e.check_record_value(rec2, v2_ver, &row, v2_defs))?,
            );
            if let Some(p) = down.params.get(1) {
                let archive = arbitrary.fresh_sym_for_type(&p.ty, lens_v2_defs)?;
                q.premises.push(arbitrary.collect_obligations(|e| {
                    e.check_value_against_type(&p.ty, &archive, lens_v2_defs, &BTreeMap::new())
                })?);
                args.insert(p.name.clone(), archive);
            }
            arbitrary.allow_v1_unversioned_records = true;
            let output_res = arbitrary.eval_entry(down, &args, lens_v2_defs);
            arbitrary.allow_v1_unversioned_records = false;
            let output = output_res?;
            let domain = arbitrary
                .collect_obligations(|e| e.check_record_value(rec1, v1_ver, &output, v1_defs))?;
            arbitrary.safety_obligations.push(domain);
            q.goal = conjoin(&arbitrary.safety_obligations);
            q.vars = arbitrary.vars.clone();
            q.premises.extend(arbitrary.extra_premises.clone());
            Ok((q.solve(), row))
        })();
        match result {
            Ok((SmtOutcome::Proved, _)) => {
                details.push("Downgrade target validity PROVED for V2 inputs".into())
            }
            Ok((SmtOutcome::Counterexample(ce), row)) => {
                roundtrip_proved = false;
                let clean = arbitrary.format_record_counterexample(&ce, &row);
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

    // 5. Law 3a (Downgrade retention coverage for ALL newly added V2 fields — top-level & nested!)
    let _ = added_fields;
    let added_v2_paths = collect_added_v2_paths(rec1, v1_defs, rec2, v2_defs);
    for added in &added_v2_paths {
        let retained = slot_path_covered(&added.slot_path, &policies.v2_retained_slot_paths)
            || slot_path_covered(&added.slot_path, &policies.v2_allowed_loss_slot_paths);
        if retained {
            details.push(format!(
                "Law 3a (Retained Downgrade): field `{}` explicitly accounted for on downgrade",
                added.display_path
            ));
        } else {
            roundtrip_proved = false;
            if added.direct_retainable {
                details.push(format!(
                    "Law 3a FAILED: new field `{}` missing `retain({})` or `allow_loss({})` in down()",
                    added.display_path, added.display_path, added.display_path
                ));
            } else {
                details.push(format!(
                    "Law 3a FAILED: new variant/field `{}` missing `allow_loss({})` in down()",
                    added.display_path, added.display_path
                ));
            }
        }
    }

    // 5b. Semantic V2 GetPut (when `reup` is absent): rolling back a freshly written V2 row and
    // re-upgrading via `up` must preserve every V2 field not explicitly retained or allow_loss
    // (catches lossy carrier changes like `line: Int` -> `line: Line { value Int, note Text }`).
    if reup_fn.is_none() && roundtrip_proved {
        if let Some(down_decl) = down_fn {
            let (ok, ce_opt, msg) = verify_v2_getput_law(
                up_decl,
                down_decl,
                None,
                archive_ty,
                v1_ver,
                v2_ver,
                rec1,
                rec2,
                v1_defs,
                v2_defs,
                lens_v2_defs,
                &policies,
            );
            details.extend(msg);
            if !ok {
                roundtrip_proved = false;
                if let Some(ce) = ce_opt {
                    if counterexample.is_empty() {
                        counterexample = ce;
                    }
                }
            }
        }
    }

    // 6. Law 3b (Option A — Online Rollback Orthogonal Field Retention + v1 Write + `reup` Merge)
    if let Some(reup_decl) = reup_fn {
        let plan = reup_plan.as_ref().expect("reup_plan validated above");
        let (ok, ce_opt, msg) = verify_reup_law(
            up_decl,
            reup_decl,
            plan,
            down_fn,
            archive_ty,
            v1_ver,
            v2_ver,
            rec1,
            rec2,
            v1_defs,
            v2_defs,
            lens_v2_defs,
            &policies,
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
    up_decl: &FnDecl,
    reup_decl: &FnDecl,
    reup_plan: &ReupParamPlan,
    down_fn: Option<&FnDecl>,
    archive_ty: Option<&TypeExpr>,
    v1_ver: Option<&str>,
    v2_ver: Option<&str>,
    rec1: &RecordDecl,
    rec2: &RecordDecl,
    v1_defs: TypeDefs<'_>,
    v2_defs: TypeDefs<'_>,
    lens_v2_defs: TypeDefs<'_>,
    policies: &ResolvedFieldPolicies,
) -> (bool, Option<BTreeMap<String, String>>, Vec<String>) {
    let mut details = Vec::new();
    if reup_decl.params.is_empty() {
        details.push("Law 3b FAILED: `reup` must take current V1 record parameter".into());
        return (false, None, details);
    }

    let mut eval = LensEval::new(v1_defs, v2_defs, v1_ver, v2_ver);
    let cur_sym = match eval.fresh_sym_for_record(rec1, v1_ver, v1_defs) {
        Ok(v) => v,
        Err(e) => {
            details.push(format!("Law 3b UNKNOWN (Fail-Closed): {}", e));
            return (false, None, details);
        }
    };
    let p1_cur = match eval
        .collect_obligations(|e| e.check_record_value(rec1, v1_ver, &cur_sym, v1_defs))
    {
        Ok(p) => p,
        Err(e) => {
            details.push(format!("Law 3b UNKNOWN (Fail-Closed): {}", e));
            return (false, None, details);
        }
    };

    let mut reup_env = BTreeMap::new();
    reup_env.insert(reup_decl.params[0].name.clone(), cur_sym.clone());

    // Bind retained field params & optional prev_arch param using the EXACT `ReupParamPlan`
    // resolved by `validate_lens_signatures` (single source of truth).
    let param_to_retained: BTreeMap<usize, &String> = reup_plan
        .retained_param_index
        .iter()
        .map(|(rf, &idx)| (idx, rf))
        .collect();
    let mut retained_bindings: BTreeMap<String, SymVal> = BTreeMap::new();
    for (idx, p) in reup_decl.params.iter().enumerate().skip(1) {
        let is_prev_arch = reup_plan.prev_arch_param_index == Some(idx);
        let param_defs = if is_prev_arch { lens_v2_defs } else { v2_defs };
        let pv = match eval.fresh_sym_for_type(&p.ty, param_defs) {
            Ok(v) => v,
            Err(e) => {
                details.push(format!("Law 3b UNKNOWN (Fail-Closed): {}", e));
                return (false, None, details);
            }
        };
        // Enforce V2 domain & nested refinements for retained/archive input premises.
        match eval.collect_obligations(|e| {
            e.check_value_against_type(&p.ty, &pv, param_defs, &BTreeMap::new())
        }) {
            Ok(pinv) => eval.extra_premises.push(pinv),
            Err(e) => {
                return (
                    false,
                    None,
                    vec![format!("Law 3b UNKNOWN checking input `{}`: {e}", p.name)],
                );
            }
        }
        if let Some(&rf_path) = param_to_retained.get(&idx) {
            if let Some(rf) = policies
                .v2_retained_fields
                .iter()
                .find(|r| r.display_path == *rf_path)
            {
                if let Some(pred) = &rf.predicate {
                    let mut local = BTreeMap::new();
                    local.insert("self".into(), pv.clone());
                    if let Ok(ok_prem) = eval.collect_obligations(|e| {
                        let test = LensEval::expect_bool(&e.eval_expr(pred, &local, v2_defs)?)?;
                        e.require(test);
                        Ok(())
                    }) {
                        eval.extra_premises.push(ok_prem);
                    }
                }
            }
            retained_bindings.insert(rf_path.clone(), pv.clone());
        }
        reup_env.insert(p.name.clone(), pv);
    }

    let reup_raw = match eval.eval_entry(reup_decl, &reup_env, lens_v2_defs) {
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
    let p2_reup = match eval
        .collect_obligations(|e| e.check_record_value(rec2, v2_ver, &reup_v2_rec, v2_defs))
    {
        Ok(p) => p,
        Err(e) => {
            details.push(format!("Law 3b UNKNOWN (Fail-Closed): {}", e));
            return (false, None, details);
        }
    };
    let arch_inv = match (archive_ty, &reup_arch_opt) {
        (Some(arch_ty), Some(av)) => match eval.collect_obligations(|e| {
            e.check_value_against_type(arch_ty, av, lens_v2_defs, &BTreeMap::new())
        }) {
            Ok(p) => p,
            Err(e) => {
                details.push(format!(
                    "Law 3b UNKNOWN (Fail-Closed) archive invariant: {}",
                    e
                ));
                return (false, None, details);
            }
        },
        (None, None) => "true".into(),
        _ => {
            details.push(
                "Law 3b FAILED: `reup` returned value shape does not match declared archive type"
                    .into(),
            );
            return (false, None, details);
        }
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
    fn lookup_sym_path<'b>(root: &'b SymVal, segments: &[String]) -> Result<&'b SymVal, String> {
        let mut cur = root;
        for seg in segments {
            match cur {
                SymVal::Record { fields, .. } => {
                    cur = fields
                        .get(seg)
                        .ok_or_else(|| format!("missing field `{seg}`"))?;
                }
                SymVal::Tuple { elems, .. } => {
                    let idx: usize = seg
                        .parse()
                        .map_err(|_| format!("invalid tuple index `{seg}`"))?;
                    cur = elems
                        .get(idx)
                        .ok_or_else(|| format!("tuple index `{idx}` out of bounds"))?;
                }
                _ => return Err(format!("cannot traverse `{seg}` on non-composite value")),
            }
        }
        Ok(cur)
    }
    for rf in &policies.v2_retained_fields {
        let Some(expected_rv) = retained_bindings.get(&rf.display_path) else {
            details.push(format!(
                "Law 3b FAILED: `reup` missing retained input parameter for field `{}`",
                rf.display_path
            ));
            return (false, None, details);
        };
        let actual_rv = match lookup_sym_path(&reup_v2_rec, &rf.segments) {
            Ok(v) => v,
            Err(e) => {
                details.push(format!(
                    "Law 3b FAILED: `reup` output missing retained field `{}` ({e})",
                    rf.display_path
                ));
                return (false, None, details);
            }
        };
        match eval.sym_eq(actual_rv, expected_rv) {
            Ok(eq) => goal_clauses.push(eq),
            Err(e) => {
                details.push(format!(
                    "Law 3b FAILED comparing retained field `{}`: {}",
                    rf.display_path, e
                ));
                return (false, None, details);
            }
        }
    }

    // 3. v1 write preservation: if `current` already satisfies V2 predicates on shared fields
    //    (e.g. v1 mutated `amount` to `5 > 0`, mutated a nested `line.qty` after V2 added
    //    `line.note`, or mutated `pair.0` after V2 expanded `(Int, Int)` to `(Int, Int, Bool)`),
    //    `reup` must preserve the v1 write in V2!
    let f1_map = index_fields_by_identity(rec1);
    let f2_map = index_fields_by_identity(rec2);
    let mut cur_as_v2_fields = reup_fields.clone();
    let mut shared_eqs = Vec::new();
    let SymVal::Record {
        fields: cur_fields, ..
    } = &cur_sym
    else {
        unreachable!();
    };
    for (slot, f1) in &f1_map {
        let top_slot = vec![slot.clone()];
        if slot_path_covered(&top_slot, &policies.v1_allowed_loss_slot_paths) {
            continue;
        }
        if let Some(f2) = f2_map.get(slot) {
            if let (Some(cf), Some(rf)) = (cur_fields.get(&f1.name), reup_fields.get(&f2.name)) {
                match eval.splice_v1_write_into_v2(
                    cf,
                    rf,
                    &f1.ty,
                    v1_defs,
                    &f2.ty,
                    v2_defs,
                    &top_slot,
                    &policies.v1_allowed_loss_slot_paths,
                    &mut BTreeSet::new(),
                ) {
                    Ok((merged_val, sub_eqs)) => {
                        if !sub_eqs.is_empty() {
                            cur_as_v2_fields.insert(f2.name.clone(), merged_val);
                            shared_eqs.extend(sub_eqs);
                        }
                    }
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
    if !shared_eqs.is_empty() {
        let cur_as_v2_rec = SymVal::Record {
            name: rec2.name.clone(),
            version: v2_ver.map(str::to_string),
            source_ty: Some(rec2.name.clone()),
            fields: cur_as_v2_fields,
        };
        match eval
            .collect_obligations(|e| e.check_record_value(rec2, v2_ver, &cur_as_v2_rec, v2_defs))
        {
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
                        let none_tag = eval.tag_of("Option", "None");
                        let mut possible_tags = BTreeSet::new();
                        possible_tags.insert(none_tag);
                        SymVal::Enum {
                            enum_name: "Option".into(),
                            source_ty: None,
                            decl_ty: None,
                            tag: none_tag.to_string(),
                            possible_tags,
                            payloads: BTreeMap::new(),
                        }
                    }
                };
                down_env.insert(down_decl.params[1].name.clone(), arch_arg);
            }
            eval.allow_v1_unversioned_records = true;
            let down_reup_res = eval.eval_entry(down_decl, &down_env, lens_v2_defs);
            eval.allow_v1_unversioned_records = false;
            match down_reup_res {
                Ok(value @ SymVal::Record { .. }) => {
                    match eval
                        .collect_obligations(|e| e.check_record_value(rec1, v1_ver, &value, v1_defs))
                    {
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
                        let slot = vec![field_identity_key(f)];
                        if slot_path_covered(&slot, &policies.v1_allowed_loss_slot_paths) {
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
                        match eval.sym_eq_with_allow_loss(
                            df,
                            cf,
                            &f.ty,
                            v1_defs,
                            &slot,
                            &policies.v1_allowed_loss_slot_paths,
                            &mut BTreeSet::new(),
                        ) {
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

    goal_clauses.extend(eval.safety_obligations.clone());
    let mut q3 = SmtQuery::new(BTreeMap::new());
    q3.vars = eval.vars.clone();
    q3.premises.push(p1_cur);
    q3.premises.extend(eval.extra_premises.clone());
    q3.goal = conjoin(&goal_clauses);
    match q3.solve() {
        SmtOutcome::Proved => {
            // 5. Semantic V2 GetPut: rolling back a freshly written V2 row and re-upgrading via
            //    `reup` must preserve EVERY non-`allow_loss` V2 field (including when a shared
            //    slot changed carrier from scalar `Int` to record `Line { value Int, note Text }`).
            if let Some(down_decl) = down_fn {
                let (v2_ok, v2_ce, v2_msg) = verify_v2_getput_law(
                    up_decl,
                    down_decl,
                    Some((reup_decl, reup_plan)),
                    archive_ty,
                    v1_ver,
                    v2_ver,
                    rec1,
                    rec2,
                    v1_defs,
                    v2_defs,
                    lens_v2_defs,
                    policies,
                );
                details.extend(v2_msg);
                if !v2_ok {
                    return (false, v2_ce, details);
                }
            }
            details.push(
                "Law 3b (Retained Re-Upgrade Merge) PROVED by Z3: v2 invariants, retained new fields, and v1 writes all preserved"
                    .into(),
            );
            (true, None, details)
        }
        SmtOutcome::Counterexample(ce) => {
            let clean = eval.format_record_counterexample(&ce, &cur_sym);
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

fn lookup_sym_path_shared<'b>(root: &'b SymVal, segments: &[String]) -> Result<&'b SymVal, String> {
    let mut cur = root;
    for seg in segments {
        match cur {
            SymVal::Record { fields, .. } => {
                cur = fields
                    .get(seg)
                    .ok_or_else(|| format!("missing field `{seg}`"))?;
            }
            SymVal::Tuple { elems, .. } => {
                let idx: usize = seg
                    .parse()
                    .map_err(|_| format!("invalid tuple index `{seg}`"))?;
                cur = elems
                    .get(idx)
                    .ok_or_else(|| format!("tuple index `{idx}` out of bounds"))?;
            }
            _ => return Err(format!("cannot traverse `{seg}` on non-composite value")),
        }
    }
    Ok(cur)
}

enum V2GetPutArchiveMode<'a> {
    /// Freshly written V2 row with no archive (`archive_ty == None`) or `Option::None`.
    FreshNone,
    /// V1 row `x ∈ V1` upgraded by `up(x)` leaving archive `up(x).1`, then mutated by V2 to `y ∈ V2`.
    FromUp,
    /// Row re-upgraded by `reup(cur, ret..., prev)` leaving archive `reup(...).1`, then mutated by V2 to `y ∈ V2`.
    FromReup,
    /// Fallback when `V1` is uninhabited: arbitrary well-formed archive `a ∈ ArchiveValid(at)`.
    ArbitraryValid(&'a TypeExpr),
}

fn option_none_sym(eval: &mut LensEval<'_>) -> SymVal {
    let none_tag = eval.tag_of("Option", "None");
    let mut possible_tags = BTreeSet::new();
    possible_tags.insert(none_tag);
    SymVal::Enum {
        enum_name: "Option".into(),
        source_ty: None,
        decl_ty: None,
        tag: none_tag.to_string(),
        possible_tags,
        payloads: BTreeMap::new(),
    }
}

fn v1_schema_is_inhabited(
    rec1: &RecordDecl,
    v1_ver: Option<&str>,
    v1_defs: TypeDefs<'_>,
    v2_defs: TypeDefs<'_>,
    v2_ver: Option<&str>,
) -> bool {
    let mut eval = LensEval::new(v1_defs, v2_defs, v1_ver, v2_ver);
    let Ok(x_sym) = eval.fresh_sym_for_record(rec1, v1_ver, v1_defs) else {
        return false;
    };
    let Ok(p1_x) = eval.collect_obligations(|e| e.check_record_value(rec1, v1_ver, &x_sym, v1_defs))
    else {
        return false;
    };
    let mut q = SmtQuery::new(BTreeMap::new());
    q.vars = eval.vars;
    q.premises.push(p1_x);
    q.premises.extend(eval.extra_premises);
    q.goal = "false".into();
    // If `premises => false` is NOT proved, then `premises` is satisfiable (or unknown -> treat as inhabited).
    !matches!(q.solve(), SmtOutcome::Proved)
}

#[allow(clippy::too_many_arguments)]
fn run_v2_getput_check(
    mode: V2GetPutArchiveMode<'_>,
    is_opt_arch: bool,
    up_decl: &FnDecl,
    down_decl: &FnDecl,
    reup_opt: Option<(&FnDecl, &ReupParamPlan)>,
    v1_ver: Option<&str>,
    v2_ver: Option<&str>,
    rec1: &RecordDecl,
    rec2: &RecordDecl,
    v1_defs: TypeDefs<'_>,
    v2_defs: TypeDefs<'_>,
    lens_v2_defs: TypeDefs<'_>,
    policies: &ResolvedFieldPolicies,
) -> (bool, Option<BTreeMap<String, String>>, Vec<String>) {
    let mut details = Vec::new();
    let mode_label = match mode {
        V2GetPutArchiveMode::FreshNone => "fresh V2 row (archive = None)",
        V2GetPutArchiveMode::FromUp => "upgraded V1 row mutated in V2 (archive = up(x).1)",
        V2GetPutArchiveMode::FromReup => "re-upgraded row mutated in V2 (archive = reup(...).1)",
        V2GetPutArchiveMode::ArbitraryValid(_) => "V2 row with valid archive",
    };

    let mut eval = LensEval::new(v1_defs, v2_defs, v1_ver, v2_ver);
    let y_sym = match eval.fresh_sym_for_record(rec2, v2_ver, v2_defs) {
        Ok(v) => v,
        Err(e) => {
            details.push(format!("Law 3 V2 GetPut [{mode_label}] UNKNOWN (Fail-Closed): {e}"));
            return (false, None, details);
        }
    };
    let p2_y = match eval
        .collect_obligations(|e| e.check_record_value(rec2, v2_ver, &y_sym, v2_defs))
    {
        Ok(p) => p,
        Err(e) => {
            details.push(format!("Law 3 V2 GetPut [{mode_label}] UNKNOWN (Fail-Closed): {e}"));
            return (false, None, details);
        }
    };

    let mut premises = vec![p2_y];
    let arch_val: Option<SymVal> = match mode {
        V2GetPutArchiveMode::FreshNone => {
            if is_opt_arch {
                Some(option_none_sym(&mut eval))
            } else {
                None
            }
        }
        V2GetPutArchiveMode::ArbitraryValid(at) => {
            let av = match eval.fresh_sym_for_type(at, lens_v2_defs) {
                Ok(v) => v,
                Err(e) => {
                    details.push(format!("Law 3 V2 GetPut [{mode_label}] UNKNOWN (Fail-Closed): {e}"));
                    return (false, None, details);
                }
            };
            match eval.collect_obligations(|e| {
                e.check_value_against_type(at, &av, lens_v2_defs, &BTreeMap::new())
            }) {
                Ok(ap) => premises.push(ap),
                Err(e) => {
                    details.push(format!("Law 3 V2 GetPut [{mode_label}] UNKNOWN (Fail-Closed): {e}"));
                    return (false, None, details);
                }
            }
            Some(av)
        }
        V2GetPutArchiveMode::FromUp => {
            let x_sym = match eval.fresh_sym_for_record(rec1, v1_ver, v1_defs) {
                Ok(v) => v,
                Err(e) => {
                    details.push(format!("Law 3 V2 GetPut [{mode_label}] UNKNOWN (Fail-Closed): {e}"));
                    return (false, None, details);
                }
            };
            match eval.collect_obligations(|e| e.check_record_value(rec1, v1_ver, &x_sym, v1_defs))
            {
                Ok(p1_x) => premises.push(p1_x),
                Err(e) => {
                    details.push(format!("Law 3 V2 GetPut [{mode_label}] UNKNOWN (Fail-Closed): {e}"));
                    return (false, None, details);
                }
            }
            let mut up_x_env = BTreeMap::new();
            up_x_env.insert(up_decl.params[0].name.clone(), x_sym);
            let up_x_raw = match eval.eval_entry(up_decl, &up_x_env, lens_v2_defs) {
                Ok(v) => v,
                Err(e) => {
                    details.push(format!(
                        "Law 3 V2 GetPut [{mode_label}] UNKNOWN (Fail-Closed) evaluating `up(x)`: {e}"
                    ));
                    return (false, None, details);
                }
            };
            match split_up_result(up_x_raw) {
                Ok((_, Some(av))) => Some(av),
                Ok((_, None)) => {
                    details.push(format!(
                        "Law 3 V2 GetPut [{mode_label}] FAILED: `up` did not produce declared archive"
                    ));
                    return (false, None, details);
                }
                Err(e) => {
                    details.push(format!("Law 3 V2 GetPut [{mode_label}] FAILED: {e}"));
                    return (false, None, details);
                }
            }
        }
        V2GetPutArchiveMode::FromReup => {
            let Some((reup_decl, reup_plan)) = reup_opt else {
                return (true, None, details);
            };
            // Obtain a reachable `prev_arch` (either `up(x).1` or, for `Option`, also `None`)
            let x_sym = match eval.fresh_sym_for_record(rec1, v1_ver, v1_defs) {
                Ok(v) => v,
                Err(e) => {
                    details.push(format!("Law 3 V2 GetPut [{mode_label}] UNKNOWN (Fail-Closed): {e}"));
                    return (false, None, details);
                }
            };
            match eval.collect_obligations(|e| e.check_record_value(rec1, v1_ver, &x_sym, v1_defs))
            {
                Ok(p1_x) => premises.push(p1_x),
                Err(e) => {
                    details.push(format!("Law 3 V2 GetPut [{mode_label}] UNKNOWN (Fail-Closed): {e}"));
                    return (false, None, details);
                }
            }
            let mut up_x_env = BTreeMap::new();
            up_x_env.insert(up_decl.params[0].name.clone(), x_sym);
            let up_arch = match eval
                .eval_entry(up_decl, &up_x_env, lens_v2_defs)
                .and_then(split_up_result)
            {
                Ok((_, Some(av))) => av,
                Ok((_, None)) => {
                    details.push(format!(
                        "Law 3 V2 GetPut [{mode_label}] FAILED: `up` did not produce declared archive"
                    ));
                    return (false, None, details);
                }
                Err(e) => {
                    details.push(format!("Law 3 V2 GetPut [{mode_label}] UNKNOWN (Fail-Closed): {e}"));
                    return (false, None, details);
                }
            };
            let prev_arch = if is_opt_arch {
                let use_up = eval.fresh_var(SmtSort::Bool);
                let none_sym = option_none_sym(&mut eval);
                match eval.merge_sym(&use_up, up_arch, none_sym, lens_v2_defs) {
                    Ok(v) => v,
                    Err(e) => {
                        details.push(format!("Law 3 V2 GetPut [{mode_label}] UNKNOWN (Fail-Closed): {e}"));
                        return (false, None, details);
                    }
                }
            } else {
                up_arch
            };

            let cur_sym = match eval.fresh_sym_for_record(rec1, v1_ver, v1_defs) {
                Ok(v) => v,
                Err(e) => {
                    details.push(format!("Law 3 V2 GetPut [{mode_label}] UNKNOWN (Fail-Closed): {e}"));
                    return (false, None, details);
                }
            };
            match eval
                .collect_obligations(|e| e.check_record_value(rec1, v1_ver, &cur_sym, v1_defs))
            {
                Ok(p1_cur) => premises.push(p1_cur),
                Err(e) => {
                    details.push(format!("Law 3 V2 GetPut [{mode_label}] UNKNOWN (Fail-Closed): {e}"));
                    return (false, None, details);
                }
            }
            let mut seed_env = BTreeMap::new();
            seed_env.insert(reup_decl.params[0].name.clone(), cur_sym);
            for (rf_path, &idx) in &reup_plan.retained_param_index {
                let p = &reup_decl.params[idx];
                let pv = match eval.fresh_sym_for_type(&p.ty, v2_defs) {
                    Ok(v) => v,
                    Err(e) => {
                        details.push(format!("Law 3 V2 GetPut [{mode_label}] UNKNOWN (Fail-Closed): {e}"));
                        return (false, None, details);
                    }
                };
                match eval.collect_obligations(|e| {
                    e.check_value_against_type(&p.ty, &pv, v2_defs, &BTreeMap::new())
                }) {
                    Ok(pinv) => premises.push(pinv),
                    Err(e) => {
                        details.push(format!("Law 3 V2 GetPut [{mode_label}] UNKNOWN (Fail-Closed): {e}"));
                        return (false, None, details);
                    }
                }
                if let Some(rf) = policies
                    .v2_retained_fields
                    .iter()
                    .find(|r| r.display_path == *rf_path)
                {
                    if let Some(pred) = &rf.predicate {
                        let mut local = BTreeMap::new();
                        local.insert("self".into(), pv.clone());
                        if let Ok(ok_prem) = eval.collect_obligations(|e| {
                            let test =
                                LensEval::expect_bool(&e.eval_expr(pred, &local, v2_defs)?)?;
                            e.require(test);
                            Ok(())
                        }) {
                            premises.push(ok_prem);
                        }
                    }
                }
                seed_env.insert(p.name.clone(), pv);
            }
            if let Some(idx) = reup_plan.prev_arch_param_index {
                seed_env.insert(reup_decl.params[idx].name.clone(), prev_arch);
            }
            match eval
                .eval_entry(reup_decl, &seed_env, lens_v2_defs)
                .and_then(split_up_result)
            {
                Ok((_, Some(av))) => Some(av),
                Ok((_, None)) => {
                    details.push(format!(
                        "Law 3 V2 GetPut [{mode_label}] FAILED: `reup` did not produce declared archive"
                    ));
                    return (false, None, details);
                }
                Err(e) => {
                    details.push(format!("Law 3 V2 GetPut [{mode_label}] UNKNOWN (Fail-Closed): {e}"));
                    return (false, None, details);
                }
            }
        }
    };

    let mut down_env = BTreeMap::new();
    down_env.insert(down_decl.params[0].name.clone(), y_sym.clone());
    if down_decl.params.len() >= 2 {
        let a_arg = match &arch_val {
            Some(av) => av.clone(),
            None => option_none_sym(&mut eval),
        };
        down_env.insert(down_decl.params[1].name.clone(), a_arg);
    }
    eval.allow_v1_unversioned_records = true;
    let down_v1_res = eval.eval_entry(down_decl, &down_env, lens_v2_defs);
    eval.allow_v1_unversioned_records = false;
    let down_v1 = match down_v1_res {
        Ok(v) => v,
        Err(e) => {
            details.push(format!(
                "Law 3 V2 GetPut [{mode_label}] UNKNOWN (Fail-Closed) evaluating `down`: {e}"
            ));
            return (false, None, details);
        }
    };

    let y2_rec = if let Some((reup_decl, reup_plan)) = reup_opt {
        let mut reup_env = BTreeMap::new();
        reup_env.insert(reup_decl.params[0].name.clone(), down_v1);
        for (rf_path, &idx) in &reup_plan.retained_param_index {
            let Some(rf) = policies
                .v2_retained_fields
                .iter()
                .find(|r| r.display_path == *rf_path)
            else {
                details.push(format!(
                    "Law 3 V2 GetPut [{mode_label}] FAILED: missing retained field metadata for `{rf_path}`"
                ));
                return (false, None, details);
            };
            let rv = match lookup_sym_path_shared(&y_sym, &rf.segments) {
                Ok(v) => v.clone(),
                Err(e) => {
                    details.push(format!(
                        "Law 3 V2 GetPut [{mode_label}] FAILED resolving retained field `{rf_path}`: {e}"
                    ));
                    return (false, None, details);
                }
            };
            reup_env.insert(reup_decl.params[idx].name.clone(), rv);
        }
        if let Some(idx) = reup_plan.prev_arch_param_index {
            let a_arg = match &arch_val {
                Some(av) => av.clone(),
                None => option_none_sym(&mut eval),
            };
            reup_env.insert(reup_decl.params[idx].name.clone(), a_arg);
        }
        let raw = match eval.eval_entry(reup_decl, &reup_env, lens_v2_defs) {
            Ok(v) => v,
            Err(e) => {
                details.push(format!(
                    "Law 3 V2 GetPut [{mode_label}] UNKNOWN (Fail-Closed) evaluating `reup`: {e}"
                ));
                return (false, None, details);
            }
        };
        match split_up_result(raw) {
            Ok((r, _)) => r,
            Err(e) => {
                details.push(format!("Law 3 V2 GetPut [{mode_label}] FAILED: {e}"));
                return (false, None, details);
            }
        }
    } else {
        let mut up_env = BTreeMap::new();
        up_env.insert(up_decl.params[0].name.clone(), down_v1);
        let raw = match eval.eval_entry(up_decl, &up_env, lens_v2_defs) {
            Ok(v) => v,
            Err(e) => {
                details.push(format!(
                    "Law 3 V2 GetPut [{mode_label}] UNKNOWN (Fail-Closed) evaluating `up`: {e}"
                ));
                return (false, None, details);
            }
        };
        match split_up_result(raw) {
            Ok((r, _)) => r,
            Err(e) => {
                details.push(format!("Law 3 V2 GetPut [{mode_label}] FAILED: {e}"));
                return (false, None, details);
            }
        }
    };

    let (
        SymVal::Record {
            fields: y_fields, ..
        },
        SymVal::Record {
            fields: y2_fields, ..
        },
    ) = (&y_sym, &y2_rec)
    else {
        details.push(format!(
            "Law 3 V2 GetPut [{mode_label}] FAILED: re-upgrade did not return a V2 record"
        ));
        return (false, None, details);
    };

    let mut exempt_paths = policies.v2_allowed_loss_slot_paths.clone();
    if reup_opt.is_none() {
        exempt_paths.extend(policies.v2_retained_slot_paths.iter().cloned());
    }

    let mut goal_clauses = Vec::new();
    for f in &rec2.fields {
        let slot = vec![field_identity_key(f)];
        if slot_path_covered(&slot, &exempt_paths) {
            continue;
        }
        let Some(y2_f) = y2_fields.get(&f.name) else {
            details.push(format!(
                "Law 3 V2 GetPut [{mode_label}] FAILED: re-upgrade result missing V2 field `{}`",
                f.name
            ));
            return (false, None, details);
        };
        let y_f = y_fields.get(&f.name).unwrap();
        match eval.sym_eq_with_allow_loss(
            y2_f,
            y_f,
            &f.ty,
            v2_defs,
            &slot,
            &exempt_paths,
            &mut BTreeSet::new(),
        ) {
            Ok(eq) => {
                if eq != "true" {
                    goal_clauses.push(eq);
                }
            }
            Err(e) => {
                details.push(format!(
                    "Law 3 V2 GetPut [{mode_label}] FAILED on field `{}`: {e}",
                    f.name
                ));
                return (false, None, details);
            }
        }
    }
    goal_clauses.extend(eval.safety_obligations.clone());

    let mut q = SmtQuery::new(BTreeMap::new());
    q.vars = eval.vars.clone();
    q.premises = premises;
    q.premises.extend(eval.extra_premises.clone());
    q.goal = conjoin(&goal_clauses);
    match q.solve() {
        SmtOutcome::Proved => (true, None, details),
        SmtOutcome::Counterexample(ce) => {
            let clean = eval.format_record_counterexample(&ce, &y_sym);
            details.push(format!(
                "Law 3 FAILED (silent V2 data loss on {mode_label}): counterexample {:?}",
                clean
            ));
            (false, Some(clean), details)
        }
        SmtOutcome::Unknown(u) => {
            details.push(format!(
                "Law 3 V2 GetPut [{mode_label}] UNKNOWN (Fail-Closed): {u}"
            ));
            (false, None, details)
        }
    }
}

/// Verifies semantic V2 GetPut (`∀y ∈ V2`) across ALL non-exempt V2 fields and ALL reachable
/// archive states (fresh `None`, archives produced by `up(x).1`, and archives produced by `reup`):
/// rolling back a V2 row and re-upgrading it must preserve every non-`allow_loss` V2 field.
#[allow(clippy::too_many_arguments)]
fn verify_v2_getput_law(
    up_decl: &FnDecl,
    down_decl: &FnDecl,
    reup_opt: Option<(&FnDecl, &ReupParamPlan)>,
    archive_ty: Option<&TypeExpr>,
    v1_ver: Option<&str>,
    v2_ver: Option<&str>,
    rec1: &RecordDecl,
    rec2: &RecordDecl,
    v1_defs: TypeDefs<'_>,
    v2_defs: TypeDefs<'_>,
    lens_v2_defs: TypeDefs<'_>,
    policies: &ResolvedFieldPolicies,
) -> (bool, Option<BTreeMap<String, String>>, Vec<String>) {
    let mut details = Vec::new();
    let is_opt_arch = archive_ty
        .map(|at| {
            resolve_alias_base(at, lens_v2_defs.aliases)
                .map(is_option_type)
                .unwrap_or(false)
        })
        .unwrap_or(false);

    let mut modes: Vec<V2GetPutArchiveMode<'_>> = Vec::new();
    match archive_ty {
        None => {
            modes.push(V2GetPutArchiveMode::FreshNone);
        }
        Some(at) => {
            let reup_threads_prev_arch = reup_opt
                .map(|(_, plan)| plan.prev_arch_param_index.is_some())
                .unwrap_or(false);
            if reup_threads_prev_arch {
                // Inductive proof for arbitrary number `k = 0, 1, 2, ...` of `reup` rounds:
                // - Law 1 proves the base case `∀x∈V1. ArchiveValid(up(x).1)`.
                // - Law 3b Step 1 proves the inductive step
                //   `∀cur∈V1, ret, prev∈ArchiveValid. ArchiveValid(reup(cur, ret..., prev).1)`.
                // - Checking `ArbitraryValid(at)` proves V2 GetPut for ALL reachable archives
                //   (including `None` for `Option[T]`, `up(x).1`, and `reup^k` for every `k >= 0`)!
                modes.push(V2GetPutArchiveMode::ArbitraryValid(at));
            } else {
                if is_opt_arch {
                    modes.push(V2GetPutArchiveMode::FreshNone);
                }
                if v1_schema_is_inhabited(rec1, v1_ver, v1_defs, v2_defs, v2_ver) {
                    modes.push(V2GetPutArchiveMode::FromUp);
                    if reup_opt.is_some() {
                        // Without a `prev_arch` parameter, `reup(...).1` cannot depend on prior
                        // rounds, so `{FreshNone, FromUp, FromReup}` is already the exact fixed point.
                        modes.push(V2GetPutArchiveMode::FromReup);
                    }
                } else {
                    modes.push(V2GetPutArchiveMode::ArbitraryValid(at));
                }
            }
        }
    }

    for mode in modes {
        let (ok, ce, msg) = run_v2_getput_check(
            mode,
            is_opt_arch,
            up_decl,
            down_decl,
            reup_opt,
            v1_ver,
            v2_ver,
            rec1,
            rec2,
            v1_defs,
            v2_defs,
            lens_v2_defs,
            policies,
        );
        details.extend(msg);
        if !ok {
            return (false, ce, details);
        }
    }

    details.push(
        "Law 3 (V2 GetPut / No Silent V2 Loss) PROVED by Z3: ∀y∈V2 across all reachable archives, rollback + re-upgrade preserves all non-allow_loss V2 data"
            .into(),
    );
    (true, None, details)
}

fn check_capabilities(v1: &Program, v2: &Program) -> Vec<CapabilityCheckResult> {
    // Collect `@evolve.requires_cap("op", "cap")` and `@evolve.supports_cap("op", "cap")`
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
                if a.name == "evolve.requires_cap" && a.args.len() >= 2 {
                    if let (ExprKind::Str(op), ExprKind::Str(cap)) =
                        (&a.args[0].value.kind, &a.args[1].value.kind)
                    {
                        reqs.entry(op.clone()).or_default().insert(cap.clone());
                    }
                } else if a.name == "evolve.supports_cap" && a.args.len() >= 2 {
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

fn field_identity_key(f: &FieldDecl) -> String {
    // Priority: explicit binary wire `@evolve.field(N)` -> explicit rename `@evolve.from("old")` / `@evolve.alias("old")` -> field name (default)
    let explicit_slot = f
        .attrs
        .iter()
        .find(|a| a.name == "evolve.field")
        .and_then(|a| a.args.first())
        .and_then(|arg| match &arg.value.kind {
            ExprKind::Int(n) => Some(format!("slot#{}", n)),
            _ => None,
        });
    let rename_from = f
        .attrs
        .iter()
        .find(|a| a.name == "evolve.from" || a.name == "evolve.alias")
        .and_then(|a| a.args.first())
        .and_then(|arg| match &arg.value.kind {
            ExprKind::Str(old) => Some(old.clone()),
            _ => None,
        });
    explicit_slot
        .or(rename_from)
        .unwrap_or_else(|| f.name.clone())
}

fn index_fields_by_identity(rec: &RecordDecl) -> BTreeMap<String, FieldDecl> {
    let mut map = BTreeMap::new();
    for f in &rec.fields {
        map.insert(field_identity_key(f), f.clone());
    }
    map
}

fn record_derives_eq(rec: &RecordDecl) -> bool {
    rec.attrs.iter().any(|a| {
        a.name == "derive"
            && a.args.iter().any(|arg| match &arg.value.kind {
                ExprKind::Ident(s) => s == "Eq",
                ExprKind::Str(s) => s == "Eq",
                _ => false,
            })
    })
}

fn subst_self_type(ty: &TypeExpr, target: &TypeExpr) -> TypeExpr {
    match ty {
        TypeExpr::Named { name, args, .. } if name == "Self" && args.is_empty() => target.clone(),
        TypeExpr::Named {
            name,
            version,
            args,
            span,
        } => TypeExpr::Named {
            name: name.clone(),
            version: version.clone(),
            args: args.iter().map(|a| subst_self_type(a, target)).collect(),
            span: *span,
        },
        TypeExpr::Tuple(elems, span) => TypeExpr::Tuple(
            elems.iter().map(|e| subst_self_type(e, target)).collect(),
            *span,
        ),
        other => other.clone(),
    }
}

fn normalize_eq_method(method: &FnDecl, target_ty: &TypeExpr) -> FnDecl {
    let mut f = method.clone();
    for p in &mut f.params {
        p.ty = subst_self_type(&p.ty, target_ty);
    }
    if let Some(rt) = &mut f.ret_ty {
        *rt = subst_self_type(rt, target_ty);
    }
    f
}

fn collect_eq_impls(prog: &Program) -> (BTreeMap<String, EqImplEntry>, BTreeSet<String>) {
    let mut map = BTreeMap::new();
    let mut eq_trait_types = BTreeSet::new();
    let mut interfaces: BTreeMap<String, &InterfaceDecl> = BTreeMap::new();
    for item in &prog.items {
        if let Item::Interface(idecl) = item {
            interfaces.insert(idecl.name.clone(), idecl);
        }
    }
    // Register each `eq` method strictly under its exact declared target type name (e.g. `"RR"`
    // vs `"R"`, `"Int64"` vs `"Int"`). Receiver alias fallback is handled at call sites in
    // `eval_source_eq` / `eval_method_eq`, matching `lower_interfaces.rs:2956-2965, 4042-4051`.
    // Precedence matches `lower_interfaces.rs::lookup_concrete_method` (lines 1381-1391, 5449-5486):
    // 1. ALL interface `impl <AnyInterface> for T` blocks that define (or inherit via interface
    //    default body) a method named `eq`, in source declaration order (first wins via `or_insert`).
    // 2. Inherent methods (`record R { fn eq }` / `impl T { fn eq }`) ALWAYS beat interface `impl`s,
    //    regardless of declaration order.
    for item in &prog.items {
        if let Item::Impl(imp) = item {
            let Some(TypeExpr::Named { name: iname, .. }) = &imp.interface else {
                continue;
            };
            let is_eq = iname == "Eq";
            if let TypeExpr::Named { name, args, .. } = &imp.target_ty {
                if is_eq {
                    eq_trait_types.insert(name.clone());
                }
                let explicit_eq = imp.methods.iter().find(|m| m.name == "eq");
                let default_eq: Option<FnDecl> = if explicit_eq.is_none() {
                    interfaces.get(iname).and_then(|idecl| {
                        idecl.methods.iter().find(|im| im.name == "eq").and_then(|im| {
                            im.default_body.as_ref().map(|body| FnDecl {
                                attrs: im.attrs.clone(),
                                is_pub: true,
                                is_pure: im.is_pure,
                                is_async: im.is_async,
                                is_unsafe: false,
                                is_comptime: false,
                                is_ghost: false,
                                is_test: false,
                                name: im.name.clone(),
                                type_params: imp.type_params.clone(),
                                type_param_bounds: imp.type_param_bounds.clone(),
                                params: im.params.clone(),
                                ret_ty: im.ret_ty.clone(),
                                requires: im.requires.clone(),
                                ensures: im.ensures.clone(),
                                body: body.clone(),
                                span: im.span,
                            })
                        })
                    })
                } else {
                    None
                };
                if let Some(m) = explicit_eq.or(default_eq.as_ref()) {
                    let entry = if !imp.type_params.is_empty() || !args.is_empty() {
                        EqImplEntry::Unsupported(format!("generic `impl {iname}` `eq` method"))
                    } else {
                        EqImplEntry::Method(normalize_eq_method(m, &imp.target_ty))
                    };
                    map.entry(name.clone()).or_insert(entry);
                } else if is_eq {
                    map.entry(name.clone())
                        .or_insert_with(|| EqImplEntry::Unsupported("`impl Eq` missing `eq` method".into()));
                }
            }
        }
    }
    // 2. Inherent `impl T { fn eq }` blocks (inherent overrides interface `impl`s).
    // 3. Inherent `impl T { fn eq(...) }` blocks (overrides interface `impl`s).
    for item in &prog.items {
        if let Item::Impl(imp) = item {
            if imp.interface.is_some() {
                continue;
            }
            if let Some(m) = imp.methods.iter().find(|m| m.name == "eq") {
                if let TypeExpr::Named { name, args, .. } = &imp.target_ty {
                    if !imp.type_params.is_empty() || !args.is_empty() {
                        map.insert(
                            name.clone(),
                            EqImplEntry::Unsupported("generic `impl` `eq` method".into()),
                        );
                    } else {
                        map.insert(
                            name.clone(),
                            EqImplEntry::Method(normalize_eq_method(m, &imp.target_ty)),
                        );
                    }
                }
            }
        }
    }
    (map, eq_trait_types)
}

fn collect_evolve_records(prog: &Program) -> BTreeMap<String, RecordDecl> {
    let mut map = BTreeMap::new();
    for item in &prog.items {
        if let Item::Record(r) = item {
            if let Some(attr) = r.attrs.iter().find(|a| a.name == "evolve.schema") {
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
            if r.attrs.iter().any(|a| a.name == "evolve.archive") {
                continue;
            }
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

fn expr_dotted_path(expr: &Expr) -> Option<Vec<String>> {
    match &expr.kind {
        ExprKind::Str(s) => Some(s.split('.').map(str::to_string).collect()),
        ExprKind::Ident(s) => Some(vec![s.clone()]),
        ExprKind::Field { target, field } => {
            let mut segs = expr_dotted_path(target)?;
            segs.push(field.clone());
            Some(segs)
        }
        ExprKind::TupleIndex { target, index } => {
            let mut segs = expr_dotted_path(target)?;
            segs.push(index.to_string());
            Some(segs)
        }
        _ => None,
    }
}

fn attr_str_or_ident(expr: &Expr) -> Option<String> {
    match &expr.kind {
        ExprKind::Str(s) | ExprKind::Ident(s) => Some(s.clone()),
        _ => None,
    }
}

fn attr_str_list(expr: &Expr) -> Option<Vec<String>> {
    match &expr.kind {
        ExprKind::Str(s) | ExprKind::Ident(s) => Some(vec![s.clone()]),
        ExprKind::Field { .. } | ExprKind::TupleIndex { .. } => {
            Some(vec![expr_dotted_path(expr)?.join(".")])
        }
        ExprKind::List(es) => {
            let mut out = Vec::with_capacity(es.len());
            for e in es {
                out.push(expr_dotted_path(e)?.join("."));
            }
            Some(out)
        }
        _ => None,
    }
}

fn build_field_policy(method: &str, raw: &str, param_names: &[String]) -> EvolutionFieldPolicy {
    let segs: Vec<String> = raw.split('.').map(str::to_string).collect();
    if segs.len() >= 2 && param_names.iter().any(|p| p == &segs[0]) {
        let rest = segs[1..].to_vec();
        EvolutionFieldPolicy {
            method: method.into(),
            receiver: Some(segs[0].clone()),
            field: rest.join("."),
            path: rest,
        }
    } else {
        EvolutionFieldPolicy {
            method: method.into(),
            receiver: None,
            field: raw.to_string(),
            path: segs,
        }
    }
}

fn collect_fn_policy_attrs(
    f: &FnDecl,
    method: &str,
    attr_name: &str,
    out_fields: &mut Vec<String>,
    out_policies: &mut Vec<EvolutionFieldPolicy>,
) {
    let pnames: Vec<String> = f.params.iter().map(|p| p.name.clone()).collect();
    for attr in &f.attrs {
        if attr.name != attr_name {
            continue;
        }
        for arg in &attr.args {
            if let Some(items) = attr_str_list(&arg.value) {
                for raw in items {
                    let pol = build_field_policy(method, &raw, &pnames);
                    out_fields.push(pol.field.clone());
                    out_policies.push(pol);
                }
            }
        }
    }
}

/// Discovers pure-function migration registrations marked with `@evolve.migration(...)`:
/// ```taut
/// @evolve.migration(entity = "Order", from = "v1", to = "v2", down = downgrade_order, reup = reupgrade_order, retain = ["note"])
/// pub pure fn upgrade_order(old Order@v1) (Order@v2, Archive) { ... }
/// ```
/// Synthesizes canonical `EvolutionDecl` entries checked by the exact same Z3 + frontend engine.
fn collect_attr_migrations(
    prog: &Program,
) -> (BTreeMap<String, EvolutionDecl>, BTreeSet<String>, Vec<Diagnostic>) {
    let mut evs: BTreeMap<String, EvolutionDecl> = BTreeMap::new();
    let mut mig_fns = BTreeSet::new();
    let mut diags = Vec::new();

    let mut all_fns: BTreeMap<String, &FnDecl> = BTreeMap::new();
    let mut archive_records: Vec<RecordDecl> = Vec::new();
    for item in &prog.items {
        match item {
            Item::Fn(f) => {
                all_fns.insert(f.name.clone(), f);
            }
            Item::Record(r) if r.attrs.iter().any(|a| a.name == "evolve.archive") => {
                archive_records.push(r.clone());
            }
            _ => {}
        }
    }

    for item in &prog.items {
        let Item::Fn(up_fn) = item else { continue };
        let Some(attr) = up_fn.attrs.iter().find(|a| a.name == "evolve.migration") else {
            continue;
        };
        let mut entity: Option<String> = None;
        let mut from_ver = "v1".to_string();
        let mut to_ver = "v2".to_string();
        let mut down_name: Option<String> = None;
        let mut reup_name: Option<String> = None;
        let mut retain_fields: Vec<String> = Vec::new();
        let mut allow_loss_fields: Vec<String> = Vec::new();
        let mut retain_policies: Vec<EvolutionFieldPolicy> = Vec::new();
        let mut allow_loss_policies: Vec<EvolutionFieldPolicy> = Vec::new();
        let mut raw_retain_down: Vec<String> = Vec::new();
        let mut raw_retain_up: Vec<String> = Vec::new();
        let mut raw_retain_reup: Vec<String> = Vec::new();
        let mut raw_loss_down: Vec<String> = Vec::new();
        let mut raw_loss_up: Vec<String> = Vec::new();
        let mut raw_loss_reup: Vec<String> = Vec::new();

        for arg in &attr.args {
            match arg.key.as_deref() {
                Some("entity") | None if entity.is_none() => {
                    entity = attr_str_or_ident(&arg.value);
                }
                Some("from") => {
                    if let Some(s) = attr_str_or_ident(&arg.value) {
                        from_ver = s;
                    }
                }
                Some("to") => {
                    if let Some(s) = attr_str_or_ident(&arg.value) {
                        to_ver = s;
                    }
                }
                Some("down") => {
                    down_name = attr_str_or_ident(&arg.value);
                }
                Some("reup") => {
                    reup_name = attr_str_or_ident(&arg.value);
                }
                Some("retain") | Some("retain_down") => {
                    if let Some(fs) = attr_str_list(&arg.value) {
                        raw_retain_down.extend(fs);
                    }
                }
                Some("retain_up") => {
                    if let Some(fs) = attr_str_list(&arg.value) {
                        raw_retain_up.extend(fs);
                    }
                }
                Some("retain_reup") => {
                    if let Some(fs) = attr_str_list(&arg.value) {
                        raw_retain_reup.extend(fs);
                    }
                }
                Some("allow_loss") | Some("allow_loss_down") => {
                    if let Some(fs) = attr_str_list(&arg.value) {
                        raw_loss_down.extend(fs);
                    }
                }
                Some("allow_loss_up") => {
                    if let Some(fs) = attr_str_list(&arg.value) {
                        raw_loss_up.extend(fs);
                    }
                }
                Some("allow_loss_reup") => {
                    if let Some(fs) = attr_str_list(&arg.value) {
                        raw_loss_reup.extend(fs);
                    }
                }
                _ => {}
            }
        }
        // Fallback: infer entity name from first parameter type if omitted
        if entity.is_none() {
            if let Some(p0) = up_fn.params.first() {
                if let TypeExpr::Named { name, .. } = &p0.ty {
                    entity = Some(name.clone());
                }
            }
        }
        let Some(entity) = entity else {
            diags.push(Diagnostic {
                code: "E0901".into(),
                message: format!(
                    "`@evolve.migration` on `{}` requires an `entity = \"RecordName\"` target",
                    up_fn.name
                ),
                span: attr.span,
                notes: vec![],
                counterexample: BTreeMap::new(),
            });
            continue;
        };
        if !up_fn.is_pure {
            diags.push(Diagnostic {
                code: "E0901".into(),
                message: format!("`@evolve.migration` upgrade function `{}` must be declared `pure fn`", up_fn.name),
                span: up_fn.span,
                notes: vec![],
                counterexample: BTreeMap::new(),
            });
            continue;
        }
        mig_fns.insert(up_fn.name.clone());

        let down_fn = match down_name {
            Some(ref dn) => {
                mig_fns.insert(dn.clone());
                match all_fns.get(dn) {
                    Some(df) if df.is_pure => Some((*df).clone()),
                    Some(df) => {
                        diags.push(Diagnostic {
                            code: "E0901".into(),
                            message: format!("`@evolve.migration` downgrade function `{}` must be declared `pure fn`", dn),
                            span: df.span,
                            notes: vec![],
                            counterexample: BTreeMap::new(),
                        });
                        None
                    }
                    None => {
                        diags.push(Diagnostic {
                            code: "E0901".into(),
                            message: format!("`@evolve.migration` references unknown `down` function `{}`", dn),
                            span: attr.span,
                            notes: vec![],
                            counterexample: BTreeMap::new(),
                        });
                        None
                    }
                }
            }
            None => None,
        };

        let reup_fn = match reup_name {
            Some(ref rn) => {
                mig_fns.insert(rn.clone());
                match all_fns.get(rn) {
                    Some(rf) if rf.is_pure => Some((*rf).clone()),
                    Some(rf) => {
                        diags.push(Diagnostic {
                            code: "E0901".into(),
                            message: format!("`@evolve.migration` reup function `{}` must be declared `pure fn`", rn),
                            span: rf.span,
                            notes: vec![],
                            counterexample: BTreeMap::new(),
                        });
                        None
                    }
                    None => {
                        diags.push(Diagnostic {
                            code: "E0901".into(),
                            message: format!("`@evolve.migration` references unknown `reup` function `{}`", rn),
                            span: attr.span,
                            notes: vec![],
                            counterexample: BTreeMap::new(),
                        });
                        None
                    }
                }
            }
            None => None,
        };

        let up_pnames: Vec<String> = up_fn.params.iter().map(|p| p.name.clone()).collect();
        let down_pnames: Vec<String> = down_fn
            .as_ref()
            .map(|f| f.params.iter().map(|p| p.name.clone()).collect())
            .unwrap_or_default();
        let reup_pnames: Vec<String> = reup_fn
            .as_ref()
            .map(|f| f.params.iter().map(|p| p.name.clone()).collect())
            .unwrap_or_default();

        for raw in raw_retain_up {
            let pol = build_field_policy("up", &raw, &up_pnames);
            retain_fields.push(pol.field.clone());
            retain_policies.push(pol);
        }
        for raw in raw_retain_down {
            let pol = build_field_policy("down", &raw, &down_pnames);
            retain_fields.push(pol.field.clone());
            retain_policies.push(pol);
        }
        for raw in raw_retain_reup {
            let pol = build_field_policy("reup", &raw, &reup_pnames);
            retain_fields.push(pol.field.clone());
            retain_policies.push(pol);
        }
        for raw in raw_loss_up {
            let pol = build_field_policy("up", &raw, &up_pnames);
            allow_loss_fields.push(pol.field.clone());
            allow_loss_policies.push(pol);
        }
        for raw in raw_loss_down {
            let pol = build_field_policy("down", &raw, &down_pnames);
            allow_loss_fields.push(pol.field.clone());
            allow_loss_policies.push(pol);
        }
        for raw in raw_loss_reup {
            let pol = build_field_policy("reup", &raw, &reup_pnames);
            allow_loss_fields.push(pol.field.clone());
            allow_loss_policies.push(pol);
        }

        collect_fn_policy_attrs(up_fn, "up", "evolve.retain", &mut retain_fields, &mut retain_policies);
        collect_fn_policy_attrs(up_fn, "up", "evolve.allow_loss", &mut allow_loss_fields, &mut allow_loss_policies);
        if let Some(df) = &down_fn {
            collect_fn_policy_attrs(df, "down", "evolve.retain", &mut retain_fields, &mut retain_policies);
            collect_fn_policy_attrs(df, "down", "evolve.allow_loss", &mut allow_loss_fields, &mut allow_loss_policies);
        }
        if let Some(rf) = &reup_fn {
            collect_fn_policy_attrs(rf, "reup", "evolve.retain", &mut retain_fields, &mut retain_policies);
            collect_fn_policy_attrs(rf, "reup", "evolve.allow_loss", &mut allow_loss_fields, &mut allow_loss_policies);
        }

        if evs.contains_key(&entity) {
            diags.push(Diagnostic {
                code: "E0901".into(),
                message: format!("duplicate `@evolve.migration` registration for entity `{}`", entity),
                span: attr.span,
                notes: vec!["declare only one `@evolve.migration` per entity".into()],
                counterexample: BTreeMap::new(),
            });
            continue;
        }

        evs.insert(
            entity.clone(),
            EvolutionDecl {
                attrs: up_fn.attrs.clone(),
                entity,
                from_ver,
                to_ver,
                policy: Vec::new(),
                archives: archive_records.clone(),
                up: Some(up_fn.clone()),
                down: down_fn,
                retain_fields,
                allow_loss_fields,
                retain_policies,
                allow_loss_policies,
                reup: reup_fn,
                span: up_fn.span,
            },
        );
    }

    (evs, mig_fns, diags)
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
    out.push_str("-- Taut Verified Expand-Contract Migration Script\n");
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
            let mut mig_attr = String::new();
            let mut down_attrs = String::new();
            if !pure {
                let reup_kv = if reup.is_some() { ", reup = reup" } else { "" };
                mig_attr = format!(
                    "@evolve.migration(entity = \"E\", from = \"v1\", to = \"v2\", down = down{reup_kv})\n"
                );
                for f in retain {
                    down_attrs.push_str(&format!("@evolve.retain(n.{f})\n"));
                }
                for f in loss {
                    down_attrs.push_str(&format!("@evolve.allow_loss(n.{f})\n"));
                }
            }
            let mut fns = format!(
                "{mig_attr}pub pure fn up(o {old}) {new} {{ {up} }}\n{down_attrs}pub pure fn down(n {new}) {old} {{ {down} }}"
            );
            if let Some((args, body)) = reup {
                fns.push_str(&format!("\npub pure fn reup(o {old}{args}) {new} {{ {body} }}"));
            }
            fns.replace("OLD", old).replace("NEW", new)
        };
        let old = parse(&format!("import std.evolve\n@evolve.schema(\"E\") pub record E {{ {old_fields} }}")).unwrap();
        let new = parse(&format!(
            "import std.evolve\n@evolve.schema(\"E\") pub record E {{ {new_fields} }}\n{helpers}\n{}",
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
            |ty: &str| parse(&format!("import std.evolve\n@evolve.schema(\"E\") pub record E {{ value {ty} }}")).unwrap();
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
        let v1 = parse("@evolve.schema(\"E\") pub record E { value Int }").unwrap();
        let v2 = parse(&format!(
            "{helper} @evolve.schema(\"E\") pub record E {{ value Int where f(self) }}"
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
import std.evolve
@evolve.schema("billing.Order")
pub record Order {
    @evolve.field(1) amount Int64 where self >= 0
}
"#,
        )
        .unwrap();

        // Exact ADR-0002 counterexample: `up` maps 0 -> 1 but omits the archive (`None` in both branches).
        let v2_lossy = parse(
            r#"
import std.evolve
@evolve.schema("billing.Order")
pub record Order {
    @evolve.field(1) amount Int64 where self > 0
    @evolve.field(2) note   Option[Text] = None
}

@evolve.archive
pub record LegacyZero {
        original_amount Int64 where self == 0
    }
@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down)
pub pure fn up(old Order@v1) (Order@v2, Option[LegacyZero]) {
        if old.amount == 0 {
            (Order@v2 { amount = 1, note = None }, None)
        } else {
            (Order@v2 { amount = old.amount, note = None }, None)
        }
    }
@evolve.retain(new.note)
pub pure fn down(new Order@v2, arch Option[LegacyZero]) Order@v1 {
        match arch {
            Some(a) if new.amount == 1 => Order@v1 { amount = a.original_amount }
            _ => Order@v1 { amount = new.amount }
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
import std.evolve
@evolve.schema("billing.Order")
pub record Order {
    @evolve.field(1) amount Int64 where self >= 0
}
"#,
        )
        .unwrap();

        // Case A: archive has `where self == 0` and `up` writes `original_amount = 99` -> fails BOTH Law 1 and Law 2!
        let v2_bad_arch_inv = parse(
            r#"
import std.evolve
@evolve.schema("billing.Order")
pub record Order {
    @evolve.field(1) amount Int64 where self > 0
}

@evolve.archive
pub record LegacyZero {
        original_amount Int64 where self == 0
    }
@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down)
pub pure fn up(old Order@v1) (Order@v2, Option[LegacyZero]) {
        if old.amount == 0 {
            (Order@v2 { amount = 1 }, Some(LegacyZero { original_amount = 99 }))
        } else {
            (Order@v2 { amount = old.amount }, None)
        }
    }
pub pure fn down(new Order@v2, arch Option[LegacyZero]) Order@v1 {
        match arch {
            Some(a) if new.amount == 1 => Order@v1 { amount = a.original_amount }
            _ => Order@v1 { amount = new.amount }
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
import std.evolve
@evolve.schema("billing.Order")
pub record Order {
    @evolve.field(1) amount Int64 where self > 0
}

@evolve.archive
pub record LegacyZero {
        original_amount Int64
    }
@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down)
pub pure fn up(old Order@v1) (Order@v2, Option[LegacyZero]) {
        if old.amount == 0 {
            (Order@v2 { amount = 1 }, Some(LegacyZero { original_amount = 99 }))
        } else {
            (Order@v2 { amount = old.amount }, None)
        }
    }
pub pure fn down(new Order@v2, arch Option[LegacyZero]) Order@v1 {
        match arch {
            Some(a) if new.amount == 1 => Order@v1 { amount = a.original_amount }
            _ => Order@v1 { amount = new.amount }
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
import std.evolve
@evolve.schema("billing.Invoice")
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
import std.evolve
@evolve.schema("billing.Invoice")
pub record Invoice {
    id Int64
    @evolve.from("total") total_cents Int64 where self > 0
}

@evolve.archive
pub record ZeroTotal {
        orig Int64 where self == 0
    }
@evolve.migration(entity = "Invoice", from = "v1", to = "v2", down = down)
pub pure fn up(src Invoice@v1) (Invoice@v2, Option[ZeroTotal]) {
        if src.total == 0 {
            (Invoice@v2 { id = src.id, total_cents = 1 }, Some(ZeroTotal { orig = src.total }))
        } else {
            (Invoice@v2 { id = src.id, total_cents = src.total }, None)
        }
    }
pub pure fn down(dst Invoice@v2, saved Option[ZeroTotal]) Invoice@v1 {
        match saved {
            Some(z) if dst.total_cents == 1 => Invoice@v1 { id = dst.id, total = z.orig }
            _ => Invoice@v1 { id = dst.id, total = dst.total_cents }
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
import std.evolve
@evolve.schema("billing.Invoice")
pub record Invoice {
    id Int64
    @evolve.from("total") total_cents Int64 where self > 0
}

@evolve.archive
pub record ZeroTotal {
        orig Int64 where self == 0
    }
@evolve.migration(entity = "Invoice", from = "v1", to = "v2", down = down)
pub pure fn up(src Invoice@v1) (Invoice@v2, Option[ZeroTotal]) {
        if src.total == 0 {
            (Invoice@v2 { id = 0, total_cents = 1 }, Some(ZeroTotal { orig = src.total }))
        } else {
            (Invoice@v2 { id = 0, total_cents = src.total }, None)
        }
    }
pub pure fn down(dst Invoice@v2, saved Option[ZeroTotal]) Invoice@v1 {
        match saved {
            Some(z) if dst.total_cents == 1 => Invoice@v1 { id = dst.id, total = z.orig }
            _ => Invoice@v1 { id = dst.id, total = dst.total_cents }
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
import std.evolve
@evolve.schema("billing.Order")
pub record Order {
    @evolve.field(1) amount Int64 where self >= 0
}
"#,
        )
        .unwrap();

        // Swapped match arms: wildcard `_` comes BEFORE `Some(a)` -> `Some(a)` is dead -> loses 0!
        let v2_swapped = parse(
            r#"
import std.evolve
@evolve.schema("billing.Order")
pub record Order {
    @evolve.field(1) amount Int64 where self > 0
}

@evolve.archive
pub record LegacyZero {
        original_amount Int64 where self == 0
    }
@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down)
pub pure fn up(old Order@v1) (Order@v2, Option[LegacyZero]) {
        if old.amount == 0 {
            (Order@v2 { amount = 1 }, Some(LegacyZero { original_amount = old.amount }))
        } else {
            (Order@v2 { amount = old.amount }, None)
        }
    }
pub pure fn down(new Order@v2, arch Option[LegacyZero]) Order@v1 {
        match arch {
            _ => Order@v1 { amount = new.amount }
            Some(a) if new.amount == 1 => Order@v1 { amount = a.original_amount }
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
import std.evolve
@evolve.schema("billing.Order")
pub record Order {
    @evolve.field(1) amount Int64 where self > 0
}
"#,
        )
        .unwrap();
        let v2_wide_broken_lens = parse(
            r#"
import std.evolve
@evolve.schema("billing.Order")
pub record Order {
    @evolve.field(1) amount Int64 where self >= 0
    @evolve.field(2) note   Option[Text] = None
}

@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down)
pub pure fn up(old Order@v1) Order@v2 {
        Order@v2 { amount = old.amount, note = None }
    }
pub pure fn down(new Order@v2) Order@v1 {
        Order@v1 { amount = new.amount }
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
import std.evolve
@evolve.schema("billing.Order")
pub record Order {
    @evolve.field(1) amount Int64 where self >= 0
}
"#,
        )
        .unwrap();

        // Positive control: `reup` preserves BOTH `retained_note` (Option[Text]) AND v1's updated `current.amount`!
        let v2_good_reup = parse(
            r#"
import std.evolve
@evolve.schema("billing.Order")
pub record Order {
    @evolve.field(1) amount Int64 where self > 0
    @evolve.field(2) note   Option[Text] = None
}

@evolve.archive
pub record LegacyZero {
        original_amount Int64 where self == 0
    }
@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(old Order@v1) (Order@v2, Option[LegacyZero]) {
        if old.amount == 0 {
            (Order@v2 { amount = 1, note = None }, Some(LegacyZero { original_amount = old.amount }))
        } else {
            (Order@v2 { amount = old.amount, note = None }, None)
        }
    }
@evolve.retain(new.note)
pub pure fn down(new Order@v2, arch Option[LegacyZero]) Order@v1 {
        match arch {
            Some(a) if new.amount == 1 => Order@v1 { amount = a.original_amount }
            _ => Order@v1 { amount = new.amount }
        }
    }
pub pure fn reup(current Order@v1, retained_note Option[Text], prev_arch Option[LegacyZero]) (Order@v2, Option[LegacyZero]) {
        if current.amount == 0 {
            (Order@v2 { amount = 1, note = retained_note }, Some(LegacyZero { original_amount = current.amount }))
        } else {
            (Order@v2 { amount = current.amount, note = retained_note }, None)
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
import std.evolve
@evolve.schema("billing.Order")
pub record Order {
    @evolve.field(1) amount Int64 where self > 0
    @evolve.field(2) note   Option[Text] = None
}

@evolve.archive
pub record LegacyZero {
        original_amount Int64 where self == 0
    }
@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(old Order@v1) (Order@v2, Option[LegacyZero]) {
        if old.amount == 0 {
            (Order@v2 { amount = 1, note = None }, Some(LegacyZero { original_amount = old.amount }))
        } else {
            (Order@v2 { amount = old.amount, note = None }, None)
        }
    }
@evolve.retain(new.note)
pub pure fn down(new Order@v2, arch Option[LegacyZero]) Order@v1 {
        match arch {
            Some(a) if new.amount == 1 => Order@v1 { amount = a.original_amount }
            _ => Order@v1 { amount = new.amount }
        }
    }
pub pure fn reup(current Order@v1, retained_note Option[Text], prev_arch Option[LegacyZero]) (Order@v2, Option[LegacyZero]) {
        if current.amount == 0 {
            (Order@v2 { amount = 1, note = None }, Some(LegacyZero { original_amount = current.amount }))
        } else {
            (Order@v2 { amount = current.amount, note = None }, None)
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
import std.evolve
@evolve.schema("billing.Order")
pub record Order {
    @evolve.field(1) amount Int64 where self > 0
    @evolve.field(2) note   Option[Text] = None
}

@evolve.archive
pub record LegacyZero {
        original_amount Int64 where self == 0
    }
@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(old Order@v1) (Order@v2, Option[LegacyZero]) {
        if old.amount == 0 {
            (Order@v2 { amount = 1, note = None }, Some(LegacyZero { original_amount = old.amount }))
        } else {
            (Order@v2 { amount = old.amount, note = None }, None)
        }
    }
@evolve.retain(new.note)
pub pure fn down(new Order@v2, arch Option[LegacyZero]) Order@v1 {
        match arch {
            Some(a) if new.amount == 1 => Order@v1 { amount = a.original_amount }
            _ => Order@v1 { amount = new.amount }
        }
    }
pub pure fn reup(current Order@v1, retained_note Option[Text], prev_arch Option[LegacyZero]) (Order@v2, Option[LegacyZero]) {
        (Order@v2 { amount = 1, note = retained_note }, Some(LegacyZero { original_amount = 0 }))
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
import std.evolve
@evolve.schema("billing.Order")
pub record Order {
    @evolve.field(1) amount Int64 where self >= 0
}
"#,
        )
        .unwrap();

        // Division by `old.amount` in `up` when `old.amount == 0` -> MUST fail Law 1!
        let v2_div0 = parse(
            r#"
import std.evolve
@evolve.schema("billing.Order")
pub record Order {
    @evolve.field(1) amount Int64 where self > 0
}

@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down)
pub pure fn up(old Order@v1) Order@v2 {
        Order@v2 { amount = 10 / old.amount }
    }
pub pure fn down(new Order@v2) Order@v1 {
        Order@v1 { amount = new.amount }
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
import std.evolve
@evolve.schema("billing.Order")
pub record Order {
    @evolve.field(1) amount Int64 where unknown_validator(self)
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
import std.evolve
@evolve.schema("billing.Order")
pub record Order {
    @evolve.field(1) amount Int64 where self > 0
}

@evolve.archive
pub record LegacyZero {
        original_amount Int64 where self == 0
    }
@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down)
pub pure fn up(old Order@v1) (Order@v2, Option[LegacyZero]) {
        if old.amount == 0 {
            (Order@v2 { amount = 1 }, Some(LegacyZero { original_amount = old.amount }))
        } else {
            (Order@v2 { amount = old.amount }, None)
        }
    }
pub pure fn down(new Order@v2, arch Option[LegacyZero]) Order@v1 {
        match arch {
            None => Order@v1 { amount = new.amount }
            Some(a) if new.amount == 1 => Order@v1 { amount = a.original_amount }
            _ => Order@v1 { amount = new.amount }
        }
    }
"#,
        )
        .unwrap();
        let rep_nf = check_evolution(&v1, &v2_none_first);
        assert!(rep_nf.safe_to_release, "valid None-first match in down() must pass: {:?}", rep_nf);
    }

    #[test]
    fn p0_1_deleted_enum_variant_rejected_with_and_without_lens() {
        let v1 = parse(
            r#"
import std.evolve
pub enum Mode {
    Legacy,
    Current,
}

@evolve.schema("cfg.Item")
pub record Item {
    @evolve.field(1) mode Mode
}
"#,
        )
        .unwrap();

        // 1. Without a lens, deleting `Legacy` MUST be `NarrowingBreaking` (NOT `HotfixCompatible`)
        //    and report `mode = Legacy` as the counterexample.
        let v2_no_lens = parse(
            r#"
import std.evolve
pub enum Mode {
    Current,
}

@evolve.schema("cfg.Item")
pub record Item {
    @evolve.field(1) mode Mode
}
"#,
        )
        .unwrap();
        let rep_no_lens = check_evolution(&v1, &v2_no_lens);
        assert!(
            !rep_no_lens.safe_to_release,
            "deleting enum variant without lens must block release: {:?}",
            rep_no_lens
        );
        let ent = &rep_no_lens.entities[0];
        assert_eq!(ent.verdict, CompatVerdict::NarrowingBreaking, "{:?}", ent);
        assert!(!ent.upgrade_safe);
        assert_eq!(
            ent.counterexample.get("mode").map(String::as_str),
            Some("Legacy"),
            "counterexample must identify removed V1 variant `Legacy`: {:?}",
            ent.counterexample
        );

        // 2. With a lossy lens where both `up` and `down` always return `Current`:
        //    MUST reject release and report `mode = Legacy` cannot round-trip.
        let v2_lossy_lens = parse(
            r#"
import std.evolve
pub enum Mode {
    Current,
}

@evolve.schema("cfg.Item")
pub record Item {
    @evolve.field(1) mode Mode
}

@evolve.migration(entity = "Item", from = "v1", to = "v2", down = down)
pub pure fn up(old Item@v1) Item@v2 {
        Item@v2 { mode = Mode.Current }
    }
pub pure fn down(new Item@v2) Item@v1 {
        Item@v1 { mode = Mode.Current }
    }
"#,
        )
        .unwrap();
        let rep_lossy = check_evolution(&v1, &v2_lossy_lens);
        assert!(
            !rep_lossy.safe_to_release,
            "lossy enum lens must block release: {:?}",
            rep_lossy
        );
        let lens_lossy = rep_lossy.entities[0].lens_verified.as_ref().unwrap();
        assert!(lens_lossy.totality_proved, "{:?}", lens_lossy);
        assert!(
            !lens_lossy.roundtrip_proved,
            "roundtrip must fail when `Legacy` collapses to `Current`: {:?}",
            lens_lossy
        );
        assert_eq!(
            lens_lossy.counterexample.get("mode").map(String::as_str),
            Some("Legacy"),
            "counterexample must point to unrecoverable `Legacy`: {:?}",
            lens_lossy
        );

        // 3. `up` returning the deleted variant `Legacy` in V2 MUST fail Law 1 (totality).
        let v2_illegal_up = parse(
            r#"
import std.evolve
pub enum Mode {
    Current,
}

@evolve.schema("cfg.Item")
pub record Item {
    @evolve.field(1) mode Mode
}

@evolve.migration(entity = "Item", from = "v1", to = "v2", down = down)
pub pure fn up(old Item@v1) Item@v2 {
        Item@v2 { mode = old.mode }
    }
pub pure fn down(new Item@v2) Item@v1 {
        Item@v1 { mode = new.mode }
    }
"#,
        )
        .unwrap();
        let rep_illegal = check_evolution(&v1, &v2_illegal_up);
        assert!(!rep_illegal.safe_to_release);
        let lens_illegal = rep_illegal.entities[0].lens_verified.as_ref().unwrap();
        assert!(
            !lens_illegal.totality_proved,
            "passing deleted variant `Legacy` into V2 must fail Law 1: {:?}",
            lens_illegal
        );
        assert_eq!(
            lens_illegal.counterexample.get("mode").map(String::as_str),
            Some("Legacy")
        );

        // 4. Positive control: archiving `Legacy` and restoring `Mode.Legacy` on `down` MUST pass!
        let v2_archived = parse(
            r#"
import std.evolve
pub enum Mode {
    Current,
}

@evolve.schema("cfg.Item")
pub record Item {
    @evolve.field(1) mode Mode
}

@evolve.archive
pub record WasLegacy {
        preserved Bool where self == true
    }
@evolve.migration(entity = "Item", from = "v1", to = "v2", down = down)
pub pure fn up(old Item@v1) (Item@v2, Option[WasLegacy]) {
        match old.mode {
            Legacy => (Item@v2 { mode = Mode.Current }, Some(WasLegacy { preserved = true }))
            Current => (Item@v2 { mode = Mode.Current }, None)
        }
    }
pub pure fn down(new Item@v2, arch Option[WasLegacy]) Item@v1 {
        match arch {
            Some(_) => Item@v1 { mode = Mode.Legacy }
            None => Item@v1 { mode = new.mode }
        }
    }
"#,
        )
        .unwrap();
        let rep_ok = check_evolution(&v1, &v2_archived);
        assert!(
            rep_ok.safe_to_release,
            "archive-preserving enum migration must pass: {:?}",
            rep_ok
        );
        let lens_ok = rep_ok.entities[0].lens_verified.as_ref().unwrap();
        assert!(lens_ok.totality_proved && lens_ok.roundtrip_proved, "{:?}", lens_ok);
    }

    #[test]
    fn p0_2_nested_refinements_in_option_and_unmodeled_payloads() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("cfg.Box")
pub record Box {
    @evolve.field(1) id Int64 where self >= 0
}
"#,
        )
        .unwrap();

        let make_v2 = |x_expr: &str| {
            parse(&format!(
                r#"
import std.evolve
pub type Positive = Int64 where self > 0

@evolve.schema("cfg.Box")
pub record Box {{
    @evolve.field(1) id Int64 where self >= 0
    @evolve.field(2) x  Option[Positive] = None
}}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(old Box@v1) Box@v2 {{
        Box@v2 {{ id = old.id, x = {x_expr} }}
    }}
@evolve.retain(new.x)
pub pure fn down(new Box@v2) Box@v1 {{
        Box@v1 {{ id = new.id }}
    }}
"#
            ))
            .unwrap()
        };

        // `Some(0)` violates `Positive = Int64 where self > 0` -> MUST reject!
        let rep_zero = check_evolution(&v1, &make_v2("Some(0)"));
        assert!(
            !rep_zero.safe_to_release,
            "Some(0) for Option[Positive] must be rejected: {:?}",
            rep_zero
        );
        let lens_zero = rep_zero.entities[0].lens_verified.as_ref().unwrap();
        assert!(
            !lens_zero.totality_proved,
            "Some(0) must fail totality: {:?}",
            lens_zero
        );

        // `Some(1)` satisfies `Positive` -> MUST pass!
        let rep_one = check_evolution(&v1, &make_v2("Some(1)"));
        assert!(
            rep_one.safe_to_release,
            "Some(1) for Option[Positive] must pass: {:?}",
            rep_one
        );
        let lens_one = rep_one.entities[0].lens_verified.as_ref().unwrap();
        assert!(lens_one.totality_proved && lens_one.roundtrip_proved);

        // `None` satisfies `Option[Positive]` -> MUST pass!
        let rep_none = check_evolution(&v1, &make_v2("None"));
        assert!(
            rep_none.safe_to_release,
            "None for Option[Positive] must pass: {:?}",
            rep_none
        );
        let lens_none = rep_none.entities[0].lens_verified.as_ref().unwrap();
        assert!(lens_none.totality_proved && lens_none.roundtrip_proved);

        // Unmodeled payload (`Option[Float64]` and `Option[List[Int64]]`) MUST fail closed!
        for unmodeled_ty in ["Option[Float64]", "Option[List[Int64]]"] {
            let v2_unmodeled = parse(&format!(
                r#"
import std.evolve
@evolve.schema("cfg.Box")
pub record Box {{
    @evolve.field(1) id Int64 where self >= 0
    @evolve.field(2) x  {unmodeled_ty} = None
}}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(old Box@v1) Box@v2 {{
        Box@v2 {{ id = old.id, x = None }}
    }}
@evolve.retain(new.x)
pub pure fn down(new Box@v2) Box@v1 {{
        Box@v1 {{ id = new.id }}
    }}
"#
            ))
            .unwrap();
            let rep_unm = check_evolution(&v1, &v2_unmodeled);
            assert!(
                !rep_unm.safe_to_release,
                "unmodeled payload `{unmodeled_ty}` must fail closed: {:?}",
                rep_unm
            );
            let lens_unm = rep_unm.entities[0].lens_verified.as_ref().unwrap();
            assert!(
                !lens_unm.totality_proved,
                "unmodeled payload `{unmodeled_ty}` must return unproved: {:?}",
                lens_unm
            );
        }

        // Without lens: narrowing `Option[Int64]` -> `Option[Positive]` MUST be `NarrowingBreaking`!
        let v1_opt = parse(
            r#"
import std.evolve
@evolve.schema("cfg.Opt")
pub record Opt {
    @evolve.field(1) x Option[Int64]
}
"#,
        )
        .unwrap();
        let v2_opt = parse(
            r#"
import std.evolve
pub type Positive = Int64 where self > 0
@evolve.schema("cfg.Opt")
pub record Opt {
    @evolve.field(1) x Option[Positive]
}
"#,
        )
        .unwrap();
        let rep_opt = check_evolution(&v1_opt, &v2_opt);
        assert!(!rep_opt.safe_to_release, "{:?}", rep_opt);
        assert_eq!(rep_opt.entities[0].verdict, CompatVerdict::NarrowingBreaking);
    }

    #[test]
    fn p1_3_signature_mismatch_rejected_before_solving() {
        // Exact reviewer reproducer: `up(o Other)` where `Other.value >= 5` registered as `V1 -> V2`
        // where `V1.value >= 0` MUST return Err before invoking Z3!
        let prog_wrong_up_param = parse(
            r#"
pub record V1 {
    value Int64 where self >= 0
}
pub record Other {
    value Int64 where self >= 5
}
pub record V2 {
    value Int64 where self >= 5
}

pub pure fn up(o Other) V2 {
    V2 { value = o.value }
}

pub pure fn down(n V2) V1 {
    V1 { value = n.value }
}
"#,
        )
        .unwrap();
        let err = verify_pure_migration_fns(
            &prog_wrong_up_param,
            "V1",
            "V2",
            "up",
            "down",
            None,
            &[],
            &[],
        )
        .expect_err("registering up(o Other) as V1 -> V2 must fail signature validation");
        assert!(
            err.contains("V1") && err.contains("Other"),
            "unexpected error: {err}"
        );

        // Mismatched `down` return type and mismatched archive type MUST also return Err!
        let prog_wrong_archive = parse(
            r#"
pub record V1 { value Int64 where self >= 0 }
pub record V2 { value Int64 where self > 0 }
pub record ArchA { orig Int64 }
pub record ArchB { orig Int64 }

pub pure fn up(o V1) (V2, Option[ArchA]) {
    if o.value == 0 {
        (V2 { value = 1 }, Some(ArchA { orig = 0 }))
    } else {
        (V2 { value = o.value }, None)
    }
}

pub pure fn down(n V2, a Option[ArchB]) V1 {
    V1 { value = n.value }
}
"#,
        )
        .unwrap();
        let err_arch = verify_pure_migration_fns(
            &prog_wrong_archive,
            "V1",
            "V2",
            "up",
            "down",
            None,
            &[],
            &[],
        )
        .expect_err("mismatched archive type between up and down must fail before solving");
        assert!(
            err_arch.contains("ArchA") && err_arch.contains("ArchB"),
            "unexpected error: {err_arch}"
        );

        // Wrong `reup` parameter type MUST also return Err!
        let prog_wrong_reup = parse(
            r#"
pub record V1 { value Int64 }
pub record Other { value Int64 where self >= 5 }
pub record V2 { value Int64 note Option[Text] }

pub pure fn up(o V1) V2 {
    V2 { value = o.value, note = None }
}
pub pure fn down(n V2) V1 {
    V1 { value = n.value }
}
pub pure fn reup(cur Other, retained_note Option[Text]) V2 {
    V2 { value = cur.value, note = retained_note }
}
"#,
        )
        .unwrap();
        let err_reup = verify_pure_migration_fns(
            &prog_wrong_reup,
            "V1",
            "V2",
            "up",
            "down",
            Some("reup"),
            &["note".into()],
            &[],
        )
        .expect_err("wrong reup first parameter type must fail before solving");
        assert!(
            err_reup.contains("V1") && err_reup.contains("Other"),
            "unexpected error: {err_reup}"
        );

        // Evolution block with wrong parameter type (`up(old Other)`) MUST also fail cleanly!
        let v1_evo = parse("@evolve.schema(\"E\") pub record E { value Int64 where self >= 0 }").unwrap();
        let v2_evo_bad_sig = parse(
            r#"
import std.evolve
pub record Other { value Int64 where self >= 5 }
@evolve.schema("E") pub record E { value Int64 where self >= 5 }
@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(old Other) E@v2 { E@v2 { value = old.value } }
pub pure fn down(new E@v2) E@v1 { E@v1 { value = new.value } }
"#,
        )
        .unwrap();
        let rep_bad_sig = check_evolution(&v1_evo, &v2_evo_bad_sig);
        assert!(!rep_bad_sig.safe_to_release);
        let lens_bad = rep_bad_sig.entities[0].lens_verified.as_ref().unwrap();
        assert!(!lens_bad.totality_proved && !lens_bad.roundtrip_proved);
        assert!(
            lens_bad
                .details
                .iter()
                .any(|d| d.contains("Signature check FAILED")),
            "{:?}",
            lens_bad.details
        );
    }

    #[test]
    fn round2_1_enum_variant_where_predicate_enforced() {
        let v1 = parse(
            r#"
import std.evolve
pub enum Sensor {
    Reading { value Int },
}

@evolve.schema("iot.Sample")
pub record Sample {
    @evolve.field(1) s Sensor
}
"#,
        )
        .unwrap();

        // 1. Without lens: adding variant-level `where value > 0` MUST be NarrowingBreaking!
        let v2_no_lens = parse(
            r#"
import std.evolve
pub enum Sensor {
    Reading { value Int } where value > 0,
}

@evolve.schema("iot.Sample")
pub record Sample {
    @evolve.field(1) s Sensor
}
"#,
        )
        .unwrap();
        let rep_no_lens = check_evolution(&v1, &v2_no_lens);
        assert!(
            !rep_no_lens.safe_to_release,
            "tightening enum variant where predicate must block release: {:?}",
            rep_no_lens
        );
        assert_eq!(
            rep_no_lens.entities[0].verdict,
            CompatVerdict::NarrowingBreaking,
            "{:?}",
            rep_no_lens.entities[0]
        );

        // 2. With copy-through up/down lens: MUST fail Law 1 (totality)!
        let v2_copy_lens = parse(
            r#"
import std.evolve
pub enum Sensor {
    Reading { value Int } where value > 0,
}

@evolve.schema("iot.Sample")
pub record Sample {
    @evolve.field(1) s Sensor
}

@evolve.migration(entity = "Sample", from = "v1", to = "v2", down = down)
pub pure fn up(old Sample@v1) Sample@v2 {
        Sample@v2 { s = old.s }
    }
pub pure fn down(new Sample@v2) Sample@v1 {
        Sample@v1 { s = new.s }
    }
"#,
        )
        .unwrap();
        let rep_copy = check_evolution(&v1, &v2_copy_lens);
        assert!(!rep_copy.safe_to_release, "{:?}", rep_copy);
        let lens_copy = rep_copy.entities[0].lens_verified.as_ref().unwrap();
        assert!(
            !lens_copy.totality_proved,
            "copying Reading(0) into variant with `where value > 0` must fail Law 1: {:?}",
            lens_copy
        );

        // 3. Positive control: archiving non-positive values and restoring them in `down` MUST pass!
        let v2_archived = parse(
            r#"
import std.evolve
pub enum Sensor {
    Reading { value Int } where value > 0,
}

@evolve.schema("iot.Sample")
pub record Sample {
    @evolve.field(1) s Sensor
}

@evolve.archive
pub record NonPosReading {
        orig Int where self <= 0
    }
@evolve.migration(entity = "Sample", from = "v1", to = "v2", down = down)
pub pure fn up(old Sample@v1) (Sample@v2, Option[NonPosReading]) {
        match old.s {
            Reading(v) => {
                if v <= 0 {
                    (Sample@v2 { s = Reading(1) }, Some(NonPosReading { orig = v }))
                } else {
                    (Sample@v2 { s = Reading(v) }, None)
                }
            }
        }
    }
pub pure fn down(new Sample@v2, arch Option[NonPosReading]) Sample@v1 {
        match new.s {
            Reading(v) => match arch {
                Some(a) if v == 1 => Sample@v1 { s = Reading(a.orig) }
                _ => Sample@v1 { s = Reading(v) }
            }
        }
    }
"#,
        )
        .unwrap();
        let rep_ok = check_evolution(&v1, &v2_archived);
        assert!(
            rep_ok.safe_to_release,
            "archive-preserving variant where migration must pass: {:?}",
            rep_ok
        );
    }

    #[test]
    fn round2_2_option_empty_enum_does_not_vacuously_prove_other_fields() {
        let v1 = parse(
            r#"
import std.evolve
pub enum Void {}

@evolve.schema("cfg.Rec")
pub record Rec {
    @evolve.field(1) val    Int
    @evolve.field(2) marker Option[Void]
}
"#,
        )
        .unwrap();

        // 1. Without lens: narrowing `val` to `val > 0` MUST be NarrowingBreaking (NOT HotfixCompatible)!
        let v2_no_lens = parse(
            r#"
import std.evolve
pub enum Void {}

@evolve.schema("cfg.Rec")
pub record Rec {
    @evolve.field(1) val    Int where self > 0
    @evolve.field(2) marker Option[Void]
}
"#,
        )
        .unwrap();
        let rep_no_lens = check_evolution(&v1, &v2_no_lens);
        assert!(
            !rep_no_lens.safe_to_release,
            "Option[Void] must not make val > 0 vacuously true: {:?}",
            rep_no_lens
        );
        assert_eq!(
            rep_no_lens.entities[0].verdict,
            CompatVerdict::NarrowingBreaking,
            "{:?}",
            rep_no_lens.entities[0]
        );
        assert_eq!(
            rep_no_lens.entities[0]
                .counterexample
                .get("marker")
                .map(String::as_str),
            Some("None"),
            "{:?}",
            rep_no_lens.entities[0].counterexample
        );

        // 2. With lossy lens hardcoding `val = 1` in both `up` and `down`: MUST fail Law 2!
        let v2_lossy = parse(
            r#"
import std.evolve
pub enum Void {}

@evolve.schema("cfg.Rec")
pub record Rec {
    @evolve.field(1) val    Int where self > 0
    @evolve.field(2) marker Option[Void]
}

@evolve.migration(entity = "Rec", from = "v1", to = "v2", down = down)
pub pure fn up(old Rec@v1) Rec@v2 {
        Rec@v2 { val = 1, marker = None }
    }
pub pure fn down(new Rec@v2) Rec@v1 {
        Rec@v1 { val = 1, marker = None }
    }
"#,
        )
        .unwrap();
        let rep_lossy = check_evolution(&v1, &v2_lossy);
        assert!(!rep_lossy.safe_to_release, "{:?}", rep_lossy);
        let lens = rep_lossy.entities[0].lens_verified.as_ref().unwrap();
        assert!(lens.totality_proved, "{:?}", lens);
        assert!(
            !lens.roundtrip_proved,
            "lossy val=1 lens with Option[Void] must fail Law 2: {:?}",
            lens
        );
        assert_eq!(
            lens.counterexample.get("marker").map(String::as_str),
            Some("None")
        );

        // 3. Result[Void, Int] must also keep `Err(v)` satisfiable and NOT vacate `val > 0`.
        let v1_res = parse(
            r#"
import std.evolve
pub enum Void {}

@evolve.schema("cfg.Res")
pub record Res {
    @evolve.field(1) val Int
    @evolve.field(2) r   Result[Void, Int]
}
"#,
        )
        .unwrap();
        let v2_res = parse(
            r#"
import std.evolve
pub enum Void {}

@evolve.schema("cfg.Res")
pub record Res {
    @evolve.field(1) val Int where self > 0
    @evolve.field(2) r   Result[Void, Int]
}
"#,
        )
        .unwrap();
        let rep_res = check_evolution(&v1_res, &v2_res);
        assert!(!rep_res.safe_to_release, "{:?}", rep_res);
        assert_eq!(
            rep_res.entities[0].verdict,
            CompatVerdict::NarrowingBreaking
        );
    }

    #[test]
    fn round2_3_v2_archive_cannot_shadow_v1_record_of_same_name() {
        let v1 = parse(
            r#"
import std.evolve
pub record Payload {
    v Int
}

@evolve.schema("msg.Envelope")
pub record Envelope {
    @evolve.field(1) p Payload
}
"#,
        )
        .unwrap();

        let make_v2 = |arch_name: &str| {
            parse(&format!(
                r#"
import std.evolve
@evolve.schema("msg.Envelope")
pub record Envelope {{
    @evolve.field(1) v Int where self >= 0
}}

@evolve.migration(entity = "Envelope", from = "v1", to = "v2", down = down)
pub pure fn up(old Envelope@v1) (Envelope@v2, Option[{arch_name}]) {{
        (Envelope@v2 {{ v = old.p.v }}, None)
    }}
pub pure fn down(new Envelope@v2, arch Option[{arch_name}]) Envelope@v1 {{
        Envelope@v1 {{ p = Payload {{ v = new.v }} }}
    }}
"#
            ))
            .unwrap()
        };

        // Both colliding name `Payload` AND non-colliding `Snapshot` MUST reject negative `old.p.v`!
        for arch_name in ["Payload", "Snapshot"] {
            let rep = check_evolution(&v1, &make_v2(arch_name));
            assert!(
                !rep.safe_to_release,
                "archive `{arch_name}` must not shadow V1 record `Payload`: {:?}",
                rep
            );
            let lens = rep.entities[0].lens_verified.as_ref().unwrap();
            assert!(
                !lens.totality_proved,
                "copying unconstrained V1 Payload.v into v >= 0 must fail Law 1 (archive={arch_name}): {:?}",
                lens
            );
        }
    }

    #[test]
    fn round2_4_nested_record_stable_slot_renaming_and_swap() {
        // 1. Swapping field names across stable slots `@evolve.field(1)` and `@evolve.field(2)` MUST reject!
        let v1_swap = parse(
            r#"
import std.evolve
pub record Inner {
    @evolve.field(1) a Int where self > 0
    @evolve.field(2) b Int
}

@evolve.schema("nest.Outer")
pub record Outer {
    @evolve.field(1) inner Inner
}
"#,
        )
        .unwrap();
        let v2_swap = parse(
            r#"
import std.evolve
pub record Inner {
    @evolve.field(1) b Int
    @evolve.field(2) a Int where self > 0
}

@evolve.schema("nest.Outer")
pub record Outer {
    @evolve.field(1) inner Inner
}
"#,
        )
        .unwrap();
        let rep_swap = check_evolution(&v1_swap, &v2_swap);
        assert!(
            !rep_swap.safe_to_release,
            "swapping nested record slots 1 and 2 must block release: {:?}",
            rep_swap
        );
        assert_eq!(
            rep_swap.entities[0].verdict,
            CompatVerdict::DivergentBreaking,
            "{:?}",
            rep_swap.entities[0]
        );

        // 2. Renaming a single nested field while preserving `@evolve.field(1)` and constraint MUST pass!
        let v1_rename = parse(
            r#"
import std.evolve
pub record Inner {
    @evolve.field(1) old_a Int where self > 0
}

@evolve.schema("nest.Outer")
pub record Outer {
    @evolve.field(1) inner Inner
}
"#,
        )
        .unwrap();
        let v2_rename = parse(
            r#"
import std.evolve
pub record Inner {
    @evolve.field(1) new_a Int where self > 0
}

@evolve.schema("nest.Outer")
pub record Outer {
    @evolve.field(1) inner Inner
}
"#,
        )
        .unwrap();
        let rep_rename = check_evolution(&v1_rename, &v2_rename);
        assert!(
            rep_rename.safe_to_release,
            "renaming nested field with stable @evolve.field(1) must succeed: {:?}",
            rep_rename
        );
        assert_eq!(
            rep_rename.entities[0].verdict,
            CompatVerdict::HotfixCompatible,
            "{:?}",
            rep_rename.entities[0]
        );
    }

    #[test]
    fn round2_5_reup_param_plan_shared_between_signature_and_law3b() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("cfg.Item")
pub record Item {
    @evolve.field(1) amount Int where self >= 0
}
"#,
        )
        .unwrap();

        let make_v2 = |flag_expr: &str| {
            parse(&format!(
                r#"
import std.evolve
@evolve.schema("cfg.Item")
pub record Item {{
    @evolve.field(1) amount Int where self > 0
    @evolve.field(2) flag   Int = 0
}}

@evolve.migration(entity = "Item", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(old Item@v1) (Item@v2, Int) {{
        if old.amount == 0 {{
            (Item@v2 {{ amount = 1, flag = 0 }}, 0)
        }} else {{
            (Item@v2 {{ amount = old.amount, flag = 0 }}, 1)
        }}
    }}
@evolve.retain(new.flag)
pub pure fn down(new Item@v2, arch Int) Item@v1 {{
        if arch == 0 && new.amount == 1 {{
            Item@v1 {{ amount = 0 }}
        }} else {{
            Item@v1 {{ amount = new.amount }}
        }}
    }}
pub pure fn reup(current Item@v1, prev_arch Int, retained_flag Int) (Item@v2, Int) {{
        if current.amount == 0 {{
            (Item@v2 {{ amount = 1, flag = {flag_expr} }}, 0)
        }} else {{
            (Item@v2 {{ amount = current.amount, flag = {flag_expr} }}, 1)
        }}
    }}
"#
            ))
            .unwrap()
        };

        // Buggy `flag = prev_arch` MUST FAIL Law 3b (previously falsely proved true)!
        let rep_buggy = check_evolution(&v1, &make_v2("prev_arch"));
        assert!(
            !rep_buggy.safe_to_release,
            "clobbering retained_flag with prev_arch must be rejected: {:?}",
            rep_buggy
        );
        let lens_buggy = rep_buggy.entities[0].lens_verified.as_ref().unwrap();
        assert_eq!(
            lens_buggy.reup_proved,
            Some(false),
            "flag = prev_arch must fail reup: {:?}",
            lens_buggy
        );

        // Correct `flag = retained_flag` MUST PASS Law 3b (previously falsely rejected)!
        let rep_good = check_evolution(&v1, &make_v2("retained_flag"));
        assert!(
            rep_good.safe_to_release,
            "preserving retained_flag must pass: {:?}",
            rep_good
        );
        let lens_good = rep_good.entities[0].lens_verified.as_ref().unwrap();
        assert_eq!(
            lens_good.reup_proved,
            Some(true),
            "flag = retained_flag must pass reup: {:?}",
            lens_good
        );

        // Ambiguous unnamed params `(current, a Int, b Int)` where both archive and retained
        // field have type `Int` MUST fail signature validation before Z3!
        let v2_ambig = parse(
            r#"
import std.evolve
@evolve.schema("cfg.Item")
pub record Item {
    @evolve.field(1) amount Int where self > 0
    @evolve.field(2) flag   Int = 0
}

@evolve.migration(entity = "Item", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(old Item@v1) (Item@v2, Int) {
        if old.amount == 0 {
            (Item@v2 { amount = 1, flag = 0 }, 0)
        } else {
            (Item@v2 { amount = old.amount, flag = 0 }, 1)
        }
    }
@evolve.retain(new.flag)
pub pure fn down(new Item@v2, arch Int) Item@v1 {
        if arch == 0 && new.amount == 1 {
            Item@v1 { amount = 0 }
        } else {
            Item@v1 { amount = new.amount }
        }
    }
pub pure fn reup(current Item@v1, a Int, b Int) (Item@v2, Int) {
        if current.amount == 0 {
            (Item@v2 { amount = 1, flag = b }, 0)
        } else {
            (Item@v2 { amount = current.amount, flag = b }, 1)
        }
    }
"#,
        )
        .unwrap();
        let rep_ambig = check_evolution(&v1, &v2_ambig);
        assert!(!rep_ambig.safe_to_release);
        let lens_ambig = rep_ambig.entities[0].lens_verified.as_ref().unwrap();
        assert!(
            lens_ambig
                .details
                .iter()
                .any(|d| d.contains("Signature check FAILED") && d.contains("ambiguous")),
            "{:?}",
            lens_ambig.details
        );

        // Verify the exact same behavior via `verify_pure_migration_fns`.
        for (flag_expr, expect_ok) in [("prev_arch", false), ("retained_flag", true)] {
            let prog = parse(&format!(
                r#"
pub record V1 {{ amount Int where self >= 0 }}
pub record V2 {{ amount Int where self > 0  flag Int = 0 }}

pub pure fn up(old V1) (V2, Int) {{
    if old.amount == 0 {{
        (V2 {{ amount = 1, flag = 0 }}, 0)
    }} else {{
        (V2 {{ amount = old.amount, flag = 0 }}, 1)
    }}
}}

pub pure fn down(new V2, arch Int) V1 {{
    if arch == 0 && new.amount == 1 {{
        V1 {{ amount = 0 }}
    }} else {{
        V1 {{ amount = new.amount }}
    }}
}}

pub pure fn reup(current V1, prev_arch Int, retained_flag Int) (V2, Int) {{
    if current.amount == 0 {{
        (V2 {{ amount = 1, flag = {flag_expr} }}, 0)
    }} else {{
        (V2 {{ amount = current.amount, flag = {flag_expr} }}, 1)
    }}
}}
"#
            ))
            .unwrap();
            let res = verify_pure_migration_fns(
                &prog,
                "V1",
                "V2",
                "up",
                "down",
                Some("reup"),
                &["flag".into()],
                &[],
            )
            .unwrap();
            assert_eq!(res.reup_proved, Some(expect_ok), "flag_expr={flag_expr}: {res:?}");
        }
    }

    #[test]
    fn round3_1_named_args_rejected_fail_closed_to_match_jit_aot() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
}
"#,
        )
        .unwrap();

        // Named argument reordering (`first(b = 0, a = 7)`) contradicts JIT & LLVM AOT
        // (which bind positionally and return 0), so verifier MUST fail closed!
        let v2_named = parse(
            r#"
import std.evolve
pub pure fn first(a Int, b Int) Int { a }

@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
    @evolve.field(2) y Int where self == 7
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(old E@v1) E@v2 {
        E@v2 { x = old.x, y = first(b = 0, a = 7) }
    }
@evolve.allow_loss(new.y)
pub pure fn down(new E@v2) E@v1 {
        E@v1 { x = new.x }
    }
"#,
        )
        .unwrap();
        let rep_named = check_evolution(&v1, &v2_named);
        assert!(
            !rep_named.safe_to_release,
            "named call arguments must fail closed: {:?}",
            rep_named
        );
        let lens_named = rep_named.entities[0].lens_verified.as_ref().unwrap();
        assert!(!lens_named.totality_proved, "{:?}", lens_named);

        // Positive control: positional `first(7, 0)` returns 7 in verifier, JIT, and AOT!
        let v2_pos = parse(
            r#"
import std.evolve
pub pure fn first(a Int, b Int) Int { a }

@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
    @evolve.field(2) y Int where self == 7
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(old E@v1) E@v2 {
        E@v2 { x = old.x, y = first(7, 0) }
    }
@evolve.allow_loss(new.y)
pub pure fn down(new E@v2) E@v1 {
        E@v1 { x = new.x }
    }
"#,
        )
        .unwrap();
        let rep_pos = check_evolution(&v1, &v2_pos);
        assert!(
            rep_pos.safe_to_release,
            "positional helper call must pass: {:?}",
            rep_pos
        );
    }

    #[test]
    fn round3_2_narrow_int_helper_param_preserves_bit_width() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
}
"#,
        )
        .unwrap();

        // `twice(100)` overflows Int8 (JIT/AOT return -56, not 200) -> MUST be rejected!
        let v2_overflow = parse(
            r#"
import std.evolve
pub pure fn twice(x Int8) Int {
    (x + x) as Int
}

@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
    @evolve.field(2) y Int where self == 200
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(old E@v1) E@v2 {
        E@v2 { x = old.x, y = twice(100) }
    }
@evolve.allow_loss(new.y)
pub pure fn down(new E@v2) E@v1 {
        E@v1 { x = new.x }
    }
"#,
        )
        .unwrap();
        let rep_ovf = check_evolution(&v1, &v2_overflow);
        assert!(
            !rep_ovf.safe_to_release,
            "Int8 overflow in twice(100) must be rejected: {:?}",
            rep_ovf
        );
        let lens_ovf = rep_ovf.entities[0].lens_verified.as_ref().unwrap();
        assert!(!lens_ovf.totality_proved, "{:?}", lens_ovf);

        // Positive control: `twice(50)` fits in Int8 (`50 + 50 == 100`) -> MUST pass!
        let v2_ok = parse(
            r#"
import std.evolve
pub pure fn twice(x Int8) Int {
    (x + x) as Int
}

@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
    @evolve.field(2) y Int where self == 100
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(old E@v1) E@v2 {
        E@v2 { x = old.x, y = twice(50) }
    }
@evolve.allow_loss(new.y)
pub pure fn down(new E@v2) E@v1 {
        E@v1 { x = new.x }
    }
"#,
        )
        .unwrap();
        let rep_ok = check_evolution(&v1, &v2_ok);
        assert!(
            rep_ok.safe_to_release,
            "non-overflowing twice(50) must pass: {:?}",
            rep_ok
        );
    }

    #[test]
    fn round3_3_local_archive_cannot_shadow_top_level_record_internal_field_type() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("cfg.Item")
pub record Item {
    @evolve.field(1) id Int
}
"#,
        )
        .unwrap();

        let make_v2 = |local_arch_name: &str| {
            parse(&format!(
                r#"
import std.evolve
pub record Payload {{
    v Int where self > 0
}}

pub record Envelope {{
    p Payload
}}

@evolve.schema("cfg.Item")
pub record Item {{
    @evolve.field(1) id Int
}}

@evolve.archive
pub record {local_arch_name} {{
    v Int
}}

@evolve.migration(entity = "Item", from = "v1", to = "v2", down = down)
pub pure fn up(old Item@v1) (Item@v2, Envelope) {{
        (Item@v2 {{ id = old.id }}, Envelope {{ p = Payload {{ v = 0 }} }})
    }}
pub pure fn down(new Item@v2, arch Envelope) Item@v1 {{
        Item@v1 {{ id = new.id }}
    }}
"#
            ))
            .unwrap()
        };

        // Both colliding `archive Payload` AND non-colliding `archive LocalSnap` MUST reject v = 0!
        for local_name in ["Payload", "LocalSnap"] {
            let rep = check_evolution(&v1, &make_v2(local_name));
            assert!(
                !rep.safe_to_release,
                "local archive `{local_name}` must not shadow top-level Payload inside Envelope: {:?}",
                rep
            );
            let lens = rep.entities[0].lens_verified.as_ref().unwrap();
            assert!(
                !lens.totality_proved,
                "Envelope {{ p = Payload {{ v = 0 }} }} must fail Law 1 (local archive={local_name}): {:?}",
                lens
            );
        }
    }

    #[test]
    fn round3_4_integer_widening_enforces_reup_v1_write_preservation() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("inv.Line")
pub record Line {
    @evolve.field(1) qty Int32
}
"#,
        )
        .unwrap();

        // Buggy `reup` overwrites V2-visible `qty` with 0 and hides `current.qty` in archive:
        // Law 3b MUST reject even when `qty` widens from `Int32` to `Int64`!
        let v2_buggy = parse(
            r#"
import std.evolve
@evolve.schema("inv.Line")
pub record Line {
    @evolve.field(1) qty  Int64
    @evolve.field(2) note Option[Text] = None
}

@evolve.archive
pub record SavedQty {
        orig Int32
    }
@evolve.migration(entity = "Line", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(old Line@v1) (Line@v2, SavedQty) {
        (Line@v2 { qty = old.qty as Int64, note = None }, SavedQty { orig = old.qty })
    }
@evolve.retain(new.note)
pub pure fn down(new Line@v2, arch SavedQty) Line@v1 {
        Line@v1 { qty = arch.orig }
    }
pub pure fn reup(current Line@v1, retained_note Option[Text], prev_arch SavedQty) (Line@v2, SavedQty) {
        (Line@v2 { qty = 0, note = retained_note }, SavedQty { orig = current.qty })
    }
"#,
        )
        .unwrap();
        let rep_buggy = check_evolution(&v1, &v2_buggy);
        assert!(
            !rep_buggy.safe_to_release,
            "widening Int32 -> Int64 must not skip reup V1 write preservation: {:?}",
            rep_buggy
        );
        let lens_buggy = rep_buggy.entities[0].lens_verified.as_ref().unwrap();
        assert_eq!(
            lens_buggy.reup_proved,
            Some(false),
            "clobbering qty with 0 in reup must fail Law 3b: {:?}",
            lens_buggy
        );

        // Positive control: preserving `qty = current.qty as Int64` with lossless V2->V1 downgrade MUST pass!
        let v2_ok = parse(
            r#"
import std.evolve
@evolve.schema("inv.Line")
pub record Line {
    @evolve.field(1) qty  Int64 where -2147483648 <= self && self <= 2147483647
    @evolve.field(2) note Option[Text] = None
}

@evolve.archive
pub record SavedQty {
        orig Int32
    }
@evolve.migration(entity = "Line", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(old Line@v1) (Line@v2, SavedQty) {
        (Line@v2 { qty = old.qty as Int64, note = None }, SavedQty { orig = old.qty })
    }
@evolve.retain(new.note)
pub pure fn down(new Line@v2, arch SavedQty) Line@v1 {
        Line@v1 { qty = new.qty as Int32 }
    }
pub pure fn reup(current Line@v1, retained_note Option[Text], prev_arch SavedQty) (Line@v2, SavedQty) {
        (Line@v2 { qty = current.qty as Int64, note = retained_note }, SavedQty { orig = current.qty })
    }
"#,
        )
        .unwrap();
        let rep_ok = check_evolution(&v1, &v2_ok);
        assert!(
            rep_ok.safe_to_release,
            "preserving widened qty in reup must pass: {:?}",
            rep_ok
        );
        let lens_ok = rep_ok.entities[0].lens_verified.as_ref().unwrap();
        assert_eq!(lens_ok.reup_proved, Some(true), "{:?}", lens_ok);
    }

    #[test]
    fn round3_5_distinct_enums_sharing_variant_name_rejected() {
        let v1 = parse(
            r#"
import std.evolve
pub enum Mode { Present, Absent }

@evolve.schema("cfg.Item")
pub record Item {
    @evolve.field(1) id Int
}
"#,
        )
        .unwrap();

        // Returning `Other.Present` where `Mode` is expected MUST be rejected!
        let v2_wrong_enum = parse(
            r#"
import std.evolve
pub enum Mode { Present, Absent }
pub enum Other { Present }

@evolve.schema("cfg.Item")
pub record Item {
    @evolve.field(1) id   Int
    @evolve.field(2) mode Mode = Mode.Present
}

@evolve.migration(entity = "Item", from = "v1", to = "v2", down = down)
pub pure fn up(old Item@v1) Item@v2 {
        Item@v2 { id = old.id, mode = Other.Present }
    }
@evolve.allow_loss(new.mode)
pub pure fn down(new Item@v2) Item@v1 {
        Item@v1 { id = new.id }
    }
"#,
        )
        .unwrap();
        let rep_wrong = check_evolution(&v1, &v2_wrong_enum);
        assert!(
            !rep_wrong.safe_to_release,
            "Other.Present must not satisfy Mode field: {:?}",
            rep_wrong
        );
        let lens_wrong = rep_wrong.entities[0].lens_verified.as_ref().unwrap();
        assert!(!lens_wrong.totality_proved, "{:?}", lens_wrong);

        // Positive control: `Mode.Present` MUST pass!
        let v2_right_enum = parse(
            r#"
import std.evolve
pub enum Mode { Present, Absent }
pub enum Other { Present }

@evolve.schema("cfg.Item")
pub record Item {
    @evolve.field(1) id   Int
    @evolve.field(2) mode Mode = Mode.Present
}

@evolve.migration(entity = "Item", from = "v1", to = "v2", down = down)
pub pure fn up(old Item@v1) Item@v2 {
        Item@v2 { id = old.id, mode = Mode.Present }
    }
@evolve.allow_loss(new.mode)
pub pure fn down(new Item@v2) Item@v1 {
        Item@v1 { id = new.id }
    }
"#,
        )
        .unwrap();
        let rep_right = check_evolution(&v1, &v2_right_enum);
        assert!(
            rep_right.safe_to_release,
            "Mode.Present must pass: {:?}",
            rep_right
        );
    }

    #[test]
    fn round3_6_if_branch_merge_rejects_mismatched_record_types_in_either_order() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
}
"#,
        )
        .unwrap();

        for (cond, then_rec, else_rec) in [
            ("old.x >= 0", "E@v2 { x = old.x }", "Wrong { x = old.x }"),
            ("old.x < 0", "Wrong { x = old.x }", "E@v2 { x = old.x }"),
        ] {
            let v2 = parse(&format!(
                r#"
import std.evolve
pub record Wrong {{
    x Int
}}

@evolve.schema("cfg.E")
pub record E {{
    @evolve.field(1) x Int
}}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(old E@v1) E@v2 {{
        if {cond} {{ {then_rec} }} else {{ {else_rec} }}
    }}
pub pure fn down(new E@v2) E@v1 {{
        E@v1 {{ x = new.x }}
    }}
"#
            ))
            .unwrap();
            let rep = check_evolution(&v1, &v2);
            assert!(
                !rep.safe_to_release,
                "mixing E@v2 and Wrong across if branches must fail in both orders (cond={cond}): {:?}",
                rep
            );
            let lens = rep.entities[0].lens_verified.as_ref().unwrap();
            assert!(!lens.totality_proved, "{:?}", lens);
        }
    }

    #[test]
    fn round4_1_allow_loss_bound_to_version_and_stable_slot() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) note Int
}
"#,
        )
        .unwrap();

        // V2 renames slot 1 (`note` -> `memo`) and adds slot 2 named `note`.
        // Declaring ONLY `allow_loss(n.note)` (V2 slot 2) must NEVER exempt V1 slot 1 (`note`)!
        let v2_buggy = parse(
            r#"
import std.evolve
@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) memo Int
    @evolve.field(2) note Int
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(o E@v1) E@v2 {
        E@v2 { memo = o.note, note = 0 }
    }
@evolve.allow_loss(n.note)
pub pure fn down(n E@v2) E@v1 {
        E@v1 { note = 0 }
    }
"#,
        )
        .unwrap();
        let rep_buggy = check_evolution(&v1, &v2_buggy);
        assert!(
            !rep_buggy.safe_to_release,
            "allow_loss(n.note) on V2 slot 2 must NOT exempt V1 slot 1: {:?}",
            rep_buggy
        );
        let lens_buggy = rep_buggy.entities[0].lens_verified.as_ref().unwrap();
        assert!(!lens_buggy.roundtrip_proved, "{:?}", lens_buggy);

        // Positive control 1: restoring V1 slot 1 from `n.memo` while dropping V2 slot 2 (`n.note`) MUST pass!
        let v2_ok = parse(
            r#"
import std.evolve
@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) memo Int
    @evolve.field(2) note Int
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(o E@v1) E@v2 {
        E@v2 { memo = o.note, note = 0 }
    }
@evolve.allow_loss(n.note)
pub pure fn down(n E@v2) E@v1 {
        E@v1 { note = n.memo }
    }
"#,
        )
        .unwrap();
        let rep_ok = check_evolution(&v1, &v2_ok);
        assert!(
            rep_ok.safe_to_release,
            "preserving slot 1 via n.memo while allow_loss(n.note) on slot 2 must pass: {:?}",
            rep_ok
        );

        // Positive control 2: explicitly allowing loss on BOTH slot 2 (`n.note`) and slot 1 (`n.memo`) passes!
        let v2_both_loss = parse(
            r#"
import std.evolve
@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) memo Int
    @evolve.field(2) note Int
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(o E@v1) E@v2 {
        E@v2 { memo = o.note, note = 0 }
    }
@evolve.allow_loss(n.note)
@evolve.allow_loss(n.memo)
pub pure fn down(n E@v2) E@v1 {
        E@v1 { note = 0 }
    }
"#,
        )
        .unwrap();
        let rep_both = check_evolution(&v1, &v2_both_loss);
        assert!(
            rep_both.safe_to_release,
            "explicitly allowing loss on both slots must pass: {:?}",
            rep_both
        );

        // Negative control: `allow_loss(o.note)` on `up` exempts V1 slot 1 ONLY, not V2 added slot 2!
        let v2_up_only = parse(
            r#"
import std.evolve
@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) memo Int
    @evolve.field(2) note Int
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
@evolve.allow_loss(o.note)
pub pure fn up(o E@v1) E@v2 {
        E@v2 { memo = 0, note = 0 }
    }
pub pure fn down(n E@v2) E@v1 {
        E@v1 { note = 0 }
    }
"#,
        )
        .unwrap();
        let rep_up_only = check_evolution(&v1, &v2_up_only);
        assert!(
            !rep_up_only.safe_to_release,
            "allow_loss(o.note) on V1 slot 1 must NOT satisfy Law 3a for V2 slot 2: {:?}",
            rep_up_only
        );
    }

    #[test]
    fn round4_2_reup_preserves_nested_record_writes_after_adding_field() {
        let v1 = parse(
            r#"
import std.evolve
pub record Line {
    @evolve.field(1) qty Int
}

@evolve.schema("shop.Order")
pub record Order {
    @evolve.field(1) line Line
}
"#,
        )
        .unwrap();

        // Buggy `reup`: writes visible `qty = 0` into V2 while stashing real `cur.line.qty` in
        // archive so `down(reup)` passes — V2 added `Line.note`, which previously skipped Law 3b step 3!
        let v2_buggy = parse(
            r#"
import std.evolve
pub record Line {
    @evolve.field(1) qty Int
    @evolve.field(2) note Int
}

@evolve.schema("shop.Order")
pub record Order {
    @evolve.field(1) line Line
}

@evolve.archive
pub record Saved {
        orig_qty Int
    }
@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(o Order@v1) (Order@v2, Saved) {
        (Order@v2 { line = Line { qty = o.line.qty, note = 0 } }, Saved { orig_qty = o.line.qty })
    }
@evolve.allow_loss(n.line.note)
pub pure fn down(n Order@v2, a Saved) Order@v1 {
        Order@v1 { line = Line { qty = a.orig_qty } }
    }
pub pure fn reup(cur Order@v1, prev Saved) (Order@v2, Saved) {
        (Order@v2 { line = Line { qty = 0, note = 0 } }, Saved { orig_qty = cur.line.qty })
    }
"#,
        )
        .unwrap();
        let rep_buggy = check_evolution(&v1, &v2_buggy);
        assert!(
            !rep_buggy.safe_to_release,
            "reup dropping V1 write to nested line.qty must fail Law 3b even after adding Line.note: {:?}",
            rep_buggy
        );
        let lens_buggy = rep_buggy.entities[0].lens_verified.as_ref().unwrap();
        assert_eq!(lens_buggy.reup_proved, Some(false), "{:?}", lens_buggy);

        // Positive control: `reup` preserves `cur.line.qty` in V2's visible `line.qty` while
        // explicitly declaring `allow_loss(n.line.note)` for V2-only `Line.note` -> MUST pass!
        let v2_ok = parse(
            r#"
import std.evolve
pub record Line {
    @evolve.field(1) qty Int
    @evolve.field(2) note Int
}

@evolve.schema("shop.Order")
pub record Order {
    @evolve.field(1) line Line
}

@evolve.archive
pub record Saved {
        orig_qty Int
    }
@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(o Order@v1) (Order@v2, Saved) {
        (Order@v2 { line = Line { qty = o.line.qty, note = 0 } }, Saved { orig_qty = o.line.qty })
    }
@evolve.allow_loss(n.line.note)
pub pure fn down(n Order@v2, a Saved) Order@v1 {
        Order@v1 { line = Line { qty = n.line.qty } }
    }
pub pure fn reup(cur Order@v1, prev Saved) (Order@v2, Saved) {
        (Order@v2 { line = Line { qty = cur.line.qty, note = 0 } }, Saved { orig_qty = cur.line.qty })
    }
"#,
        )
        .unwrap();
        let rep_ok = check_evolution(&v1, &v2_ok);
        assert!(
            rep_ok.safe_to_release,
            "reup preserving nested cur.line.qty must pass: {:?}",
            rep_ok
        );
    }

    #[test]
    fn round4_3_record_lit_narrow_int_preserves_bit_width() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
}
"#,
        )
        .unwrap();

        // `let r = R { x = 100 }; (r.x + r.x) as Int`: Int8 overflows (-56 in JIT/AOT, NOT 200)!
        let v2_overflow = parse(
            r#"
import std.evolve
pub record R {
    x Int8
}

@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
    @evolve.field(2) y Int where self == 200
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(o E@v1) E@v2 {
        let r = R { x = 100 }
        E@v2 { x = o.x, y = (r.x + r.x) as Int }
    }
@evolve.allow_loss(n.y)
pub pure fn down(n E@v2) E@v1 {
        E@v1 { x = n.x }
    }
"#,
        )
        .unwrap();
        let rep_ovf = check_evolution(&v1, &v2_overflow);
        assert!(
            !rep_ovf.safe_to_release,
            "Int8 overflow via RecordLit field read must be rejected: {:?}",
            rep_ovf
        );
        let lens_ovf = rep_ovf.entities[0].lens_verified.as_ref().unwrap();
        assert!(!lens_ovf.totality_proved, "{:?}", lens_ovf);

        // Positive control: `R { x = 50 }` fits and `50 + 50 == 100` does NOT overflow Int8 -> MUST pass!
        let v2_ok = parse(
            r#"
import std.evolve
pub record R {
    x Int8
}

@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
    @evolve.field(2) y Int where self == 100
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(o E@v1) E@v2 {
        let r = R { x = 50 }
        E@v2 { x = o.x, y = (r.x + r.x) as Int }
    }
@evolve.allow_loss(n.y)
pub pure fn down(n E@v2) E@v1 {
        E@v1 { x = n.x }
    }
"#,
        )
        .unwrap();
        let rep_ok = check_evolution(&v1, &v2_ok);
        assert!(
            rep_ok.safe_to_release,
            "non-overflowing RecordLit Int8 arithmetic must pass: {:?}",
            rep_ok
        );
    }

    #[test]
    fn round4_4_signed_unsigned_comparison_fails_closed_matching_runtime() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
}
"#,
        )
        .unwrap();

        // `(1 as UInt64) > -1` returns 0 in JIT & LLVM AOT (unsigned icmp ugt), MUST NOT prove 7!
        let v2_mixed = parse(
            r#"
import std.evolve
@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
    @evolve.field(2) y Int where self == 7
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(o E@v1) E@v2 {
        let v = if (1 as UInt64) > -1 { 7 } else { 0 }
        E@v2 { x = o.x, y = v }
    }
@evolve.allow_loss(n.y)
pub pure fn down(n E@v2) E@v1 {
        E@v1 { x = n.x }
    }
"#,
        )
        .unwrap();
        let rep_mixed = check_evolution(&v1, &v2_mixed);
        assert!(
            !rep_mixed.safe_to_release,
            "mixed signed/unsigned comparison `(1 as UInt64) > -1` must fail closed: {:?}",
            rep_mixed
        );
        let lens_mixed = rep_mixed.entities[0].lens_verified.as_ref().unwrap();
        assert!(!lens_mixed.totality_proved, "{:?}", lens_mixed);

        // Positive control: comparing UInt64 against non-negative literal `0` or another UInt64 MUST pass!
        let v2_ok = parse(
            r#"
import std.evolve
@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
    @evolve.field(2) y Int where self == 7
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(o E@v1) E@v2 {
        let v = if (1 as UInt64) > 0 { 7 } else { 0 }
        E@v2 { x = o.x, y = v }
    }
@evolve.allow_loss(n.y)
pub pure fn down(n E@v2) E@v1 {
        E@v1 { x = n.x }
    }
"#,
        )
        .unwrap();
        let rep_ok = check_evolution(&v1, &v2_ok);
        assert!(
            rep_ok.safe_to_release,
            "unsigned comparison `(1 as UInt64) > 0` must pass: {:?}",
            rep_ok
        );
    }

    #[test]
    fn round4_5_source_eq_dispatches_user_impl_eq_never_bypasses() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
}
"#,
        )
        .unwrap();

        // Custom `impl Eq for R` compares parity: `R { x = 1 } == R { x = 3 }` is TRUE in JIT/AOT!
        // Claiming the `else` branch (7) is taken MUST be rejected!
        let v2_wrong_branch = parse(
            r#"
import std.evolve
pub record R {
    x Int
}

impl Eq for R {
    pub pure fn eq(self, other R) Bool {
        self.x % 2 == other.x % 2
    }
}

@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
    @evolve.field(2) y Int where self == 7
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(o E@v1) E@v2 {
        let a = R { x = 1 }
        let b = R { x = 3 }
        let v = if a == b { 0 } else { 7 }
        E@v2 { x = o.x, y = v }
    }
@evolve.allow_loss(n.y)
pub pure fn down(n E@v2) E@v1 {
        E@v1 { x = n.x }
    }
"#,
        )
        .unwrap();
        let rep_wrong = check_evolution(&v1, &v2_wrong_branch);
        assert!(
            !rep_wrong.safe_to_release,
            "source `==` must dispatch to user `impl Eq for R`, not structural equality: {:?}",
            rep_wrong
        );
        let lens_wrong = rep_wrong.entities[0].lens_verified.as_ref().unwrap();
        assert!(!lens_wrong.totality_proved, "{:?}", lens_wrong);

        // Positive control: matching JIT/AOT (`a == b` is true, `a != b` is false -> 7) MUST pass!
        let v2_right_branch = parse(
            r#"
import std.evolve
pub record R {
    x Int
}

impl Eq for R {
    pub pure fn eq(self, other R) Bool {
        self.x % 2 == other.x % 2
    }
}

@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
    @evolve.field(2) y Int where self == 7
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(o E@v1) E@v2 {
        let a = R { x = 1 }
        let b = R { x = 3 }
        let v = if a == b && !(a != b) { 7 } else { 0 }
        E@v2 { x = o.x, y = v }
    }
@evolve.allow_loss(n.y)
pub pure fn down(n E@v2) E@v1 {
        E@v1 { x = n.x }
    }
"#,
        )
        .unwrap();
        let rep_right = check_evolution(&v1, &v2_right_branch);
        assert!(
            rep_right.safe_to_release,
            "source `==`/`!=` matching custom `impl Eq for R` must pass: {:?}",
            rep_right
        );

        // Positive control 2: `@derive(Eq)` works both before and after `expand_derives`
        // when `impl Eq for Int` is in scope (matching `taut check` E0207)!
        let mut v2_derived = parse(
            r#"
import std.evolve
impl Eq for Int {
    pub pure fn eq(self, other Int) Bool {
        self == other
    }
}

@derive(Eq)
pub record R {
    x Int
}

@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
    @evolve.field(2) y Int where self == 7
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(o E@v1) E@v2 {
        let a = R { x = 1 }
        let b = R { x = 3 }
        let v = if a == b { 0 } else { 7 }
        E@v2 { x = o.x, y = v }
    }
@evolve.allow_loss(n.y)
pub pure fn down(n E@v2) E@v1 {
        E@v1 { x = n.x }
    }
"#,
        )
        .unwrap();
        assert!(
            check_evolution(&v1, &v2_derived).safe_to_release,
            "unexpanded @derive(Eq) must pass"
        );
        expand_derives(&mut v2_derived);
        assert!(
            check_evolution(&v1, &v2_derived).safe_to_release,
            "expanded @derive(Eq) must pass"
        );

        // Negative control: `==` on a record WITHOUT `impl Eq` or `@derive(Eq)` must fail closed!
        let v2_no_eq = parse(
            r#"
import std.evolve
pub record R {
    x Int
}

@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
    @evolve.field(2) y Int where self == 7
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(o E@v1) E@v2 {
        let a = R { x = 1 }
        let b = R { x = 1 }
        let v = if a == b { 7 } else { 0 }
        E@v2 { x = o.x, y = v }
    }
@evolve.allow_loss(n.y)
pub pure fn down(n E@v2) E@v1 {
        E@v1 { x = n.x }
    }
"#,
        )
        .unwrap();
        let rep_no_eq = check_evolution(&v1, &v2_no_eq);
        assert!(
            !rep_no_eq.safe_to_release,
            "comparing record without `Eq` impl must fail closed: {:?}",
            rep_no_eq
        );
    }

    #[test]
    fn round4_6_record_lit_version_tag_enforced() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
}
"#,
        )
        .unwrap();

        // Case 1: V2 adds `note`; `up` returns `E@v1 { ... }` and `down` returns `E@v2 { ... }` -> MUST fail!
        let v2_swapped_added = parse(
            r#"
import std.evolve
@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
    @evolve.field(2) note Int
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(o E@v1) E@v2 {
        E@v1 { x = o.x, note = 0 }
    }
@evolve.allow_loss(n.note)
pub pure fn down(n E@v2) E@v1 {
        E@v2 { x = n.x }
    }
"#,
        )
        .unwrap();
        let rep_swapped = check_evolution(&v1, &v2_swapped_added);
        assert!(
            !rep_swapped.safe_to_release,
            "contradictory @v1/@v2 tags on RecordLit must fail: {:?}",
            rep_swapped
        );
        let lens_swapped = rep_swapped.entities[0].lens_verified.as_ref().unwrap();
        assert!(!lens_swapped.totality_proved, "{:?}", lens_swapped);

        // Case 2: Same fields in V1 & V2, only `down` uses wrong `@v2` tag -> Law 2 MUST fail!
        let v2_wrong_down_tag = parse(
            r#"
import std.evolve
@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(o E@v1) E@v2 {
        E@v2 { x = o.x }
    }
pub pure fn down(n E@v2) E@v1 {
        E@v2 { x = n.x }
    }
"#,
        )
        .unwrap();
        let rep_down_tag = check_evolution(&v1, &v2_wrong_down_tag);
        assert!(
            !rep_down_tag.safe_to_release,
            "down returning E@v2 when E@v1 is expected must fail: {:?}",
            rep_down_tag
        );
        let lens_down_tag = rep_down_tag.entities[0].lens_verified.as_ref().unwrap();
        assert!(!lens_down_tag.roundtrip_proved, "{:?}", lens_down_tag);

        // Positive control: matching `@v2` in `up` and `@v1` in `down` MUST pass!
        let v2_ok = parse(
            r#"
import std.evolve
@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
    @evolve.field(2) note Int
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(o E@v1) E@v2 {
        E@v2 { x = o.x, note = 0 }
    }
@evolve.allow_loss(n.note)
pub pure fn down(n E@v2) E@v1 {
        E@v1 { x = n.x }
    }
"#,
        )
        .unwrap();
        let rep_ok = check_evolution(&v1, &v2_ok);
        assert!(
            rep_ok.safe_to_release,
            "consistent @v2/@v1 RecordLit tags must pass: {:?}",
            rep_ok
        );
    }

    #[test]
    fn round5_1_v2_helper_record_lit_resolves_v2_defaults_never_v1() {
        let v1 = parse(
            r#"
import std.evolve
pub record R {
    x Int
}

@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) a Int
}
"#,
        )
        .unwrap();

        // V2 changes R to `{ x Int8, pad Int = 0 }`. Omitting defaulted `pad` in `R { x = 100 }`
        // MUST resolve to V2's R (Int8), NOT fall back to V1's R (Int64)!
        // JIT & LLVM AOT return -56, so claiming `y == 200` MUST fail!
        let v2_overflow = parse(
            r#"
import std.evolve
pub record R {
    x Int8
    pad Int = 0
}

pub pure fn calc() Int {
    let r = R { x = 100 }
    (r.x + r.x) as Int
}

@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) a Int
    @evolve.field(2) y Int where self == 200
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(o E@v1) E@v2 {
        E@v2 { a = o.a, y = calc() }
    }
@evolve.allow_loss(n.y)
pub pure fn down(n E@v2) E@v1 {
        E@v1 { a = n.a }
    }
"#,
        )
        .unwrap();
        let rep_ovf = check_evolution(&v1, &v2_overflow);
        assert!(
            !rep_ovf.safe_to_release,
            "V2 helper RecordLit with omitted defaulted field must resolve to V2 R (Int8), not V1 R: {:?}",
            rep_ovf
        );
        let lens_ovf = rep_ovf.entities[0].lens_verified.as_ref().unwrap();
        assert!(!lens_ovf.totality_proved, "{:?}", lens_ovf);

        // Positive control: explicitly specifying `pad = 0` in `R { x = 50, pad = 0 }` fits in Int8 (`100`) -> MUST pass!
        let v2_ok = parse(
            r#"
import std.evolve
pub record R {
    x Int8
    pad Int = 0
}

pub pure fn calc() Int {
    let r = R { x = 50, pad = 0 }
    (r.x + r.x) as Int + r.pad
}

@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) a Int
    @evolve.field(2) y Int where self == 100
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(o E@v1) E@v2 {
        E@v2 { a = o.a, y = calc() }
    }
@evolve.allow_loss(n.y)
pub pure fn down(n E@v2) E@v1 {
        E@v1 { a = n.a }
    }
"#,
        )
        .unwrap();
        let rep_ok = check_evolution(&v1, &v2_ok);
        assert!(
            rep_ok.safe_to_release,
            "V2 helper RecordLit with explicit pad = 0 (non-overflowing) must pass: {:?}",
            rep_ok
        );
    }

    #[test]
    fn round5_2_scalar_explicit_eq_method_dispatches_user_impl_eq() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
}
"#,
        )
        .unwrap();

        // User defines parity `impl Eq for Int`: `1.eq(3)` returns `true` (7) in JIT & LLVM AOT!
        // Claiming `y == 0` MUST be rejected!
        let v2_wrong = parse(
            r#"
import std.evolve
impl Eq for Int {
    pub pure fn eq(self, other Int) Bool {
        self % 2 == other % 2
    }
}

@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
    @evolve.field(2) y Int where self == 0
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(o E@v1) E@v2 {
        let a = 1
        let v = if a.eq(3) { 7 } else { 0 }
        E@v2 { x = o.x, y = v }
    }
@evolve.allow_loss(n.y)
pub pure fn down(n E@v2) E@v1 {
        E@v1 { x = n.x }
    }
"#,
        )
        .unwrap();
        let rep_wrong = check_evolution(&v1, &v2_wrong);
        assert!(
            !rep_wrong.safe_to_release,
            "explicit Int::eq call must dispatch to user `impl Eq for Int`: {:?}",
            rep_wrong
        );
        let lens_wrong = rep_wrong.entities[0].lens_verified.as_ref().unwrap();
        assert!(!lens_wrong.totality_proved, "{:?}", lens_wrong);

        // Positive control: `a.eq(3)` is true (7), while primitive `a == 3` is false -> MUST pass!
        let v2_right = parse(
            r#"
import std.evolve
impl Eq for Int {
    pub pure fn eq(self, other Int) Bool {
        self % 2 == other % 2
    }
}

@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
    @evolve.field(2) y Int where self == 7
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(o E@v1) E@v2 {
        let a = 1
        let v = if a.eq(3) && !(a == 3) { 7 } else { 0 }
        E@v2 { x = o.x, y = v }
    }
@evolve.allow_loss(n.y)
pub pure fn down(n E@v2) E@v1 {
        E@v1 { x = n.x }
    }
"#,
        )
        .unwrap();
        let rep_right = check_evolution(&v1, &v2_right);
        assert!(
            rep_right.safe_to_release,
            "explicit Int::eq returning 7 matching JIT/AOT must pass: {:?}",
            rep_right
        );
    }

    #[test]
    fn round5_3_tuple_and_enum_source_eq_without_impl_eq_fail_closed() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
}
"#,
        )
        .unwrap();

        // 1. Tuple `a == b`: JIT & LLVM AOT compare heap pointers (`false`), MUST fail closed!
        let v2_tuple_eq = parse(
            r#"
import std.evolve
@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
    @evolve.field(2) y Int where self == 7
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(o E@v1) E@v2 {
        let a = (1, 2)
        let b = (1, 2)
        let v = if a == b { 7 } else { 0 }
        E@v2 { x = o.x, y = v }
    }
@evolve.allow_loss(n.y)
pub pure fn down(n E@v2) E@v1 {
        E@v1 { x = n.x }
    }
"#,
        )
        .unwrap();
        let rep_tup = check_evolution(&v1, &v2_tuple_eq);
        assert!(
            !rep_tup.safe_to_release,
            "tuple `==` must fail closed (runtime compares heap pointers): {:?}",
            rep_tup
        );

        // 2. Enum `a == b` without `impl Eq`: JIT returns `false`, AOT returns `true`, MUST fail closed!
        let v2_enum_eq = parse(
            r#"
import std.evolve
pub enum Mode {
    A
    B
}

@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
    @evolve.field(2) y Int where self == 7
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(o E@v1) E@v2 {
        let a = Mode.A
        let b = Mode.A
        let v = if a == b { 7 } else { 0 }
        E@v2 { x = o.x, y = v }
    }
@evolve.allow_loss(n.y)
pub pure fn down(n E@v2) E@v1 {
        E@v1 { x = n.x }
    }
"#,
        )
        .unwrap();
        let rep_en = check_evolution(&v1, &v2_enum_eq);
        assert!(
            !rep_en.safe_to_release,
            "enum `==` without explicit `impl Eq` must fail closed: {:?}",
            rep_en
        );

        // 3. Positive control: element-wise tuple comparison & `match` on enum (or explicit `impl Eq`) pass!
        let v2_ok = parse(
            r#"
import std.evolve
pub enum Mode {
    A
    B
}

impl Eq for Mode {
    pub pure fn eq(self, other Mode) Bool {
        match self {
            Mode.A => match other { Mode.A => true _ => false }
            Mode.B => match other { Mode.B => true _ => false }
        }
    }
}

@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
    @evolve.field(2) y Int where self == 7
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(o E@v1) E@v2 {
        let a = (1, 2)
        let b = (1, 2)
        let m1 = Mode.A
        let m2 = Mode.A
        let v = if a.0 == b.0 && a.1 == b.1 && m1 == m2 { 7 } else { 0 }
        E@v2 { x = o.x, y = v }
    }
@evolve.allow_loss(n.y)
pub pure fn down(n E@v2) E@v1 {
        E@v1 { x = n.x }
    }
"#,
        )
        .unwrap();
        let rep_ok = check_evolution(&v1, &v2_ok);
        assert!(
            rep_ok.safe_to_release,
            "explicit elementwise tuple compare + explicit impl Eq for enum must pass: {:?}",
            rep_ok
        );
    }

    #[test]
    fn round5_4_nested_added_v2_field_requires_retain_or_allow_loss() {
        let v1 = parse(
            r#"
import std.evolve
pub record Line {
    @evolve.field(1) qty Int
}

@evolve.schema("shop.Order")
pub record Order {
    @evolve.field(1) line Line
}
"#,
        )
        .unwrap();

        // Negative reproducer: V2 adds `line.note Option[Int]`, `down` copies only `qty`,
        // `reup` hardcodes `note = None` with NO `retain`/`allow_loss` -> MUST fail Law 3a!
        let v2_silent_drop = parse(
            r#"
import std.evolve
pub record Line {
    @evolve.field(1) qty Int
    @evolve.field(2) note Option[Int]
}

@evolve.schema("shop.Order")
pub record Order {
    @evolve.field(1) line Line
}

@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(o Order@v1) Order@v2 {
        Order@v2 { line = Line { qty = o.line.qty, note = None } }
    }
pub pure fn down(n Order@v2) Order@v1 {
        Order@v1 { line = Line { qty = n.line.qty } }
    }
pub pure fn reup(cur Order@v1) Order@v2 {
        Order@v2 { line = Line { qty = cur.line.qty, note = None } }
    }
"#,
        )
        .unwrap();
        let rep_drop = check_evolution(&v1, &v2_silent_drop);
        assert!(
            !rep_drop.safe_to_release,
            "silently dropping V2-added nested field line.note without retain/allow_loss must fail: {:?}",
            rep_drop
        );
        let lens_drop = rep_drop.entities[0].lens_verified.as_ref().unwrap();
        assert!(!lens_drop.roundtrip_proved, "{:?}", lens_drop);

        // Negative control 2: `retain(n.line.note)` declared, but `reup` ignores retained_note and writes `None` -> MUST fail Law 3b!
        let v2_bad_reup = parse(
            r#"
import std.evolve
pub record Line {
    @evolve.field(1) qty Int
    @evolve.field(2) note Option[Int]
}

@evolve.schema("shop.Order")
pub record Order {
    @evolve.field(1) line Line
}

@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(o Order@v1) Order@v2 {
        Order@v2 { line = Line { qty = o.line.qty, note = None } }
    }
@evolve.retain(n.line.note)
pub pure fn down(n Order@v2) Order@v1 {
        Order@v1 { line = Line { qty = n.line.qty } }
    }
pub pure fn reup(cur Order@v1, retained_note Option[Int]) Order@v2 {
        Order@v2 { line = Line { qty = cur.line.qty, note = None } }
    }
"#,
        )
        .unwrap();
        let rep_bad_reup = check_evolution(&v1, &v2_bad_reup);
        assert!(
            !rep_bad_reup.safe_to_release,
            "reup dropping retained nested field line.note must fail Law 3b: {:?}",
            rep_bad_reup
        );
        let lens_bad = rep_bad_reup.entities[0].lens_verified.as_ref().unwrap();
        assert_eq!(lens_bad.reup_proved, Some(false), "{:?}", lens_bad);

        // Positive control: `retain(n.line.note)` + `reup` preserving BOTH `cur.line.qty` AND `retained_note` -> MUST pass!
        let v2_good_retain = parse(
            r#"
import std.evolve
pub record Line {
    @evolve.field(1) qty Int
    @evolve.field(2) note Option[Int]
}

@evolve.schema("shop.Order")
pub record Order {
    @evolve.field(1) line Line
}

@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(o Order@v1) Order@v2 {
        Order@v2 { line = Line { qty = o.line.qty, note = None } }
    }
@evolve.retain(n.line.note)
pub pure fn down(n Order@v2) Order@v1 {
        Order@v1 { line = Line { qty = n.line.qty } }
    }
pub pure fn reup(cur Order@v1, retained_note Option[Int]) Order@v2 {
        Order@v2 { line = Line { qty = cur.line.qty, note = retained_note } }
    }
"#,
        )
        .unwrap();
        let rep_good = check_evolution(&v1, &v2_good_retain);
        assert!(
            rep_good.safe_to_release,
            "retaining nested line.note and preserving cur.line.qty must pass: {:?}",
            rep_good
        );
    }

    #[test]
    fn round5_5_expanded_tuple_enforces_reup_v1_write_preservation() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) pair (Int, Int)
}
"#,
        )
        .unwrap();

        // Negative reproducer: shared field expands `(Int, Int)` -> `(Int, Int, Bool)`.
        // `reup` overwrites slot 0 with `0` while stashing real `cur.pair.0` in archive -> MUST fail Law 3b!
        let v2_buggy = parse(
            r#"
import std.evolve
@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) pair (Int, Int, Bool)
}

@evolve.archive
pub record Saved {
        orig0 Int
    }
@evolve.migration(entity = "E", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(o E@v1) (E@v2, Saved) {
        (E@v2 { pair = (o.pair.0, o.pair.1, false) }, Saved { orig0 = o.pair.0 })
    }
@evolve.allow_loss(n.pair.2)
pub pure fn down(n E@v2, a Saved) E@v1 {
        E@v1 { pair = (a.orig0, n.pair.1) }
    }
pub pure fn reup(cur E@v1, prev Saved) (E@v2, Saved) {
        (E@v2 { pair = (0, cur.pair.1, false) }, Saved { orig0 = cur.pair.0 })
    }
"#,
        )
        .unwrap();
        let rep_buggy = check_evolution(&v1, &v2_buggy);
        assert!(
            !rep_buggy.safe_to_release,
            "reup overwriting original tuple position 0 after appending Bool must fail Law 3b: {:?}",
            rep_buggy
        );
        let lens_buggy = rep_buggy.entities[0].lens_verified.as_ref().unwrap();
        assert_eq!(lens_buggy.reup_proved, Some(false), "{:?}", lens_buggy);

        // Positive control: `reup` preserves `cur.pair.0` and `cur.pair.1` (and retains `pair.2`) -> MUST pass!
        let v2_ok = parse(
            r#"
import std.evolve
@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) pair (Int, Int, Bool)
}

@evolve.archive
pub record Saved {
        orig0 Int
    }
@evolve.migration(entity = "E", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(o E@v1) (E@v2, Saved) {
        (E@v2 { pair = (o.pair.0, o.pair.1, false) }, Saved { orig0 = o.pair.0 })
    }
@evolve.retain(n.pair.2)
pub pure fn down(n E@v2, a Saved) E@v1 {
        E@v1 { pair = (n.pair.0, n.pair.1) }
    }
pub pure fn reup(cur E@v1, retained_pair_2 Bool, prev Saved) (E@v2, Saved) {
        (E@v2 { pair = (cur.pair.0, cur.pair.1, retained_pair_2) }, Saved { orig0 = cur.pair.0 })
    }
"#,
        )
        .unwrap();
        let rep_ok = check_evolution(&v1, &v2_ok);
        assert!(
            rep_ok.safe_to_release,
            "reup preserving expanded tuple positions 0, 1 and retaining position 2 must pass: {:?}",
            rep_ok
        );
    }

    #[test]
    fn round6_1_omitted_nonzero_default_field_fails_closed() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) a Int
}
"#,
        )
        .unwrap();

        // Negative reproducer: `R { x = 3 }.step` omits `step Int = 7`.
        // JIT & LLVM AOT zero-initialize omitted fields (return 0), NOT 7 -> MUST fail closed!
        let v2_omitted = parse(
            r#"
import std.evolve
pub record R {
    x Int
    step Int = 7
}

@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) a Int
    @evolve.field(2) y Int where self == 7
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(o E@v1) E@v2 {
        let r = R { x = 3 }
        E@v2 { a = o.a, y = r.step }
    }
@evolve.allow_loss(n.y)
pub pure fn down(n E@v2) E@v1 {
        E@v1 { a = n.a }
    }
"#,
        )
        .unwrap();
        let rep_omit = check_evolution(&v1, &v2_omitted);
        assert!(
            !rep_omit.safe_to_release,
            "omitted defaulted field `step Int = 7` must fail closed: {:?}",
            rep_omit
        );
        let lens_omit = rep_omit.entities[0].lens_verified.as_ref().unwrap();
        assert!(!lens_omit.totality_proved, "{:?}", lens_omit);

        // Positive control: explicitly writing `step = 7` matches JIT, LLVM AOT, and verifier!
        let v2_explicit = parse(
            r#"
import std.evolve
pub record R {
    x Int
    step Int = 7
}

@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) a Int
    @evolve.field(2) y Int where self == 7
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(o E@v1) E@v2 {
        let r = R { x = 3, step = 7 }
        E@v2 { a = o.a, y = r.step }
    }
@evolve.allow_loss(n.y)
pub pure fn down(n E@v2) E@v1 {
        E@v1 { a = n.a }
    }
"#,
        )
        .unwrap();
        let rep_exp = check_evolution(&v1, &v2_explicit);
        assert!(
            rep_exp.safe_to_release,
            "explicitly initialized `R {{ x = 3, step = 7 }}` must pass: {:?}",
            rep_exp
        );
    }

    #[test]
    fn round6_2_scalar_eq_distinguishes_int_vs_int64_and_rejects_missing_method() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
}
"#,
        )
        .unwrap();

        // 1. Both `Int.eq` (false) and `Int64.eq` (true) defined:
        //    `let a Int64 = 1; a.eq(a)` MUST pick `Int64.eq` (true), NOT `Int.eq` (false)!
        let v2_wrong_branch = parse(
            r#"
import std.evolve
impl Eq for Int {
    pub pure fn eq(self, other Int) Bool { false }
}

impl Eq for Int64 {
    pub pure fn eq(self, other Int64) Bool { true }
}

@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
    @evolve.field(2) y Int where self == 0
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(o E@v1) E@v2 {
        let a Int64 = 1
        let v = if a.eq(a) { 7 } else { 0 }
        E@v2 { x = o.x, y = v }
    }
@evolve.allow_loss(n.y)
pub pure fn down(n E@v2) E@v1 {
        E@v1 { x = n.x }
    }
"#,
        )
        .unwrap();
        let rep_wrong = check_evolution(&v1, &v2_wrong_branch);
        assert!(
            !rep_wrong.safe_to_release,
            "let a Int64 = 1; a.eq(a) must dispatch to Int64.eq (true -> 7), not Int.eq (0): {:?}",
            rep_wrong
        );

        // Positive control: `a.eq(a)` (Int64) -> true, `b.eq(b)` (Int) -> false!
        let v2_right_branch = parse(
            r#"
import std.evolve
impl Eq for Int {
    pub pure fn eq(self, other Int) Bool { false }
}

impl Eq for Int64 {
    pub pure fn eq(self, other Int64) Bool { true }
}

@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
    @evolve.field(2) y Int where self == 7
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(o E@v1) E@v2 {
        let a Int64 = 1
        let b Int = 1
        let v = if a.eq(a) && !b.eq(b) { 7 } else { 0 }
        E@v2 { x = o.x, y = v }
    }
@evolve.allow_loss(n.y)
pub pure fn down(n E@v2) E@v1 {
        E@v1 { x = n.x }
    }
"#,
        )
        .unwrap();
        let rep_right = check_evolution(&v1, &v2_right_branch);
        assert!(
            rep_right.safe_to_release,
            "Int64.eq and Int.eq exact dispatch must pass: {:?}",
            rep_right
        );

        // 2. No `eq` method defined on `Int` at all -> MUST fail closed (matching E0207)!
        let v2_no_eq = parse(
            r#"
import std.evolve
@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) x Int
    @evolve.field(2) y Int where self == 7
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(o E@v1) E@v2 {
        let a = 1
        let v = if a.eq(a) { 7 } else { 0 }
        E@v2 { x = o.x, y = v }
    }
@evolve.allow_loss(n.y)
pub pure fn down(n E@v2) E@v1 {
        E@v1 { x = n.x }
    }
"#,
        )
        .unwrap();
        let rep_no_eq = check_evolution(&v1, &v2_no_eq);
        assert!(
            !rep_no_eq.safe_to_release,
            "calling .eq() on scalar with no impl Eq must fail closed (matching E0207): {:?}",
            rep_no_eq
        );
    }

    #[test]
    fn round6_3_added_v2_enum_variant_requires_explicit_allow_loss() {
        let v1 = parse(
            r#"
import std.evolve
pub enum Mode {
    On
    Off
}

@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) mode Mode
}
"#,
        )
        .unwrap();

        // Negative reproducer: V2 adds `Config(Int)`; `down`/`reup` collapse it to `On` with NO policy!
        let v2_silent = parse(
            r#"
import std.evolve
pub enum Mode {
    On
    Off
    Config { val Int }
}

@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) mode Mode
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(o E@v1) E@v2 {
        let m = match o.mode {
            Mode.On => Mode.On
            Mode.Off => Mode.Off
        }
        E@v2 { mode = m }
    }
pub pure fn down(n E@v2) E@v1 {
        let m = match n.mode {
            Mode.On => Mode.On
            Mode.Off => Mode.Off
            Mode.Config(_) => Mode.On
        }
        E@v1 { mode = m }
    }
pub pure fn reup(cur E@v1) E@v2 {
        let m = match cur.mode {
            Mode.On => Mode.On
            Mode.Off => Mode.Off
        }
        E@v2 { mode = m }
    }
"#,
        )
        .unwrap();
        let rep_silent = check_evolution(&v1, &v2_silent);
        assert!(
            !rep_silent.safe_to_release,
            "silently dropping V2-added enum variant Mode.Config without allow_loss must fail: {:?}",
            rep_silent
        );
        let lens_silent = rep_silent.entities[0].lens_verified.as_ref().unwrap();
        assert!(!lens_silent.roundtrip_proved, "{:?}", lens_silent);

        // Positive control: `allow_loss(n.mode.Config)` allows dropping ONLY `Config` while protecting `On`/`Off`!
        let v2_allowed = parse(
            r#"
import std.evolve
pub enum Mode {
    On
    Off
    Config { val Int }
}

@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) mode Mode
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(o E@v1) E@v2 {
        let m = match o.mode {
            Mode.On => Mode.On
            Mode.Off => Mode.Off
        }
        E@v2 { mode = m }
    }
@evolve.allow_loss(n.mode.Config)
pub pure fn down(n E@v2) E@v1 {
        let m = match n.mode {
            Mode.On => Mode.On
            Mode.Off => Mode.Off
            Mode.Config(_) => Mode.On
        }
        E@v1 { mode = m }
    }
pub pure fn reup(cur E@v1) E@v2 {
        let m = match cur.mode {
            Mode.On => Mode.On
            Mode.Off => Mode.Off
        }
        E@v2 { mode = m }
    }
"#,
        )
        .unwrap();
        let rep_allowed = check_evolution(&v1, &v2_allowed);
        assert!(
            rep_allowed.safe_to_release,
            "allow_loss(n.mode.Config) must allow dropping Config while keeping On/Off protected: {:?}",
            rep_allowed
        );

        // Sibling protection check: with `allow_loss(n.mode.Config)`, corrupting `Off -> On` MUST still fail!
        let v2_corrupt_off = parse(
            r#"
import std.evolve
pub enum Mode {
    On
    Off
    Config { val Int }
}

@evolve.schema("cfg.E")
pub record E {
    @evolve.field(1) mode Mode
}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(o E@v1) E@v2 {
        let m = match o.mode {
            Mode.On => Mode.On
            Mode.Off => Mode.Off
        }
        E@v2 { mode = m }
    }
@evolve.allow_loss(n.mode.Config)
pub pure fn down(n E@v2) E@v1 {
        E@v1 { mode = Mode.On }
    }
"#,
        )
        .unwrap();
        let rep_corrupt = check_evolution(&v1, &v2_corrupt_off);
        assert!(
            !rep_corrupt.safe_to_release,
            "allow_loss(n.mode.Config) must NOT exempt existing variant Mode.Off: {:?}",
            rep_corrupt
        );
    }

    #[test]
    fn round6_4_renamed_nested_record_enforces_reup_write_preservation() {
        let v1 = parse(
            r#"
import std.evolve
pub record LineV1 {
    @evolve.field(1) qty Int
}

@evolve.schema("shop.Order")
pub record Order {
    @evolve.field(1) line LineV1
}
"#,
        )
        .unwrap();

        // Negative reproducer: nested record renamed `LineV1` -> `LineV2`, both have `@evolve.field(1) qty`.
        // `reup` overwrites visible `qty` with 0 while stashing real qty in archive -> MUST fail Law 3b!
        let v2_buggy = parse(
            r#"
import std.evolve
pub record LineV2 {
    @evolve.field(1) qty Int
    @evolve.field(2) note Int
}

@evolve.schema("shop.Order")
pub record Order {
    @evolve.field(1) line LineV2
}

@evolve.archive
pub record Saved {
        orig_qty Int
    }
@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(o Order@v1) (Order@v2, Saved) {
        (Order@v2 { line = LineV2 { qty = o.line.qty, note = 0 } }, Saved { orig_qty = o.line.qty })
    }
@evolve.allow_loss(n.line.note)
pub pure fn down(n Order@v2, a Saved) Order@v1 {
        Order@v1 { line = LineV1 { qty = a.orig_qty } }
    }
pub pure fn reup(cur Order@v1, prev Saved) (Order@v2, Saved) {
        (Order@v2 { line = LineV2 { qty = 0, note = 0 } }, Saved { orig_qty = cur.line.qty })
    }
"#,
        )
        .unwrap();
        let rep_buggy = check_evolution(&v1, &v2_buggy);
        assert!(
            !rep_buggy.safe_to_release,
            "renamed nested record LineV1->LineV2 must still enforce reup write preservation on slot 1 (qty): {:?}",
            rep_buggy
        );
        let lens_buggy = rep_buggy.entities[0].lens_verified.as_ref().unwrap();
        assert_eq!(lens_buggy.reup_proved, Some(false), "{:?}", lens_buggy);

        // Positive control: `reup` preserves `cur.line.qty` -> MUST pass!
        let v2_ok = parse(
            r#"
import std.evolve
pub record LineV2 {
    @evolve.field(1) qty Int
    @evolve.field(2) note Int
}

@evolve.schema("shop.Order")
pub record Order {
    @evolve.field(1) line LineV2
}

@evolve.archive
pub record Saved {
        orig_qty Int
    }
@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(o Order@v1) (Order@v2, Saved) {
        (Order@v2 { line = LineV2 { qty = o.line.qty, note = 0 } }, Saved { orig_qty = o.line.qty })
    }
@evolve.allow_loss(n.line.note)
pub pure fn down(n Order@v2, a Saved) Order@v1 {
        Order@v1 { line = LineV1 { qty = n.line.qty } }
    }
pub pure fn reup(cur Order@v1, prev Saved) (Order@v2, Saved) {
        (Order@v2 { line = LineV2 { qty = cur.line.qty, note = 0 } }, Saved { orig_qty = cur.line.qty })
    }
"#,
        )
        .unwrap();
        let rep_ok = check_evolution(&v1, &v2_ok);
        assert!(
            rep_ok.safe_to_release,
            "renamed nested record LineV1->LineV2 preserving cur.line.qty must pass: {:?}",
            rep_ok
        );
    }

    #[test]
    fn round6_5_option_nested_path_allow_loss_works_and_protects_siblings() {
        let v1 = parse(
            r#"
import std.evolve
pub record Line {
    @evolve.field(1) qty Int
}

@evolve.schema("shop.Order")
pub record Order {
    @evolve.field(1) line Option[Line]
}
"#,
        )
        .unwrap();

        // 1. Without policy -> Law 3a rejects and suggests `allow_loss(line.Some.note)`.
        let v2_no_pol = parse(
            r#"
import std.evolve
pub record Line {
    @evolve.field(1) qty Int
    @evolve.field(2) note Int
}

@evolve.schema("shop.Order")
pub record Order {
    @evolve.field(1) line Option[Line]
}

@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down)
pub pure fn up(o Order@v1) Order@v2 {
        let l = match o.line {
            Some(x) => Some(Line { qty = x.qty, note = 0 })
            None => None
        }
        Order@v2 { line = l }
    }
pub pure fn down(n Order@v2) Order@v1 {
        let l = match n.line {
            Some(x) => Some(Line { qty = x.qty })
            None => None
        }
        Order@v1 { line = l }
    }
"#,
        )
        .unwrap();
        let rep_no_pol = check_evolution(&v1, &v2_no_pol);
        assert!(!rep_no_pol.safe_to_release, "{:?}", rep_no_pol);
        let lens_no_pol = rep_no_pol.entities[0].lens_verified.as_ref().unwrap();
        assert!(
            lens_no_pol
                .details
                .iter()
                .any(|d| d.contains("allow_loss(line.Some.note)")),
            "diagnostic should suggest actionable `allow_loss(line.Some.note)`: {:?}",
            lens_no_pol.details
        );

        // 2. Writing the EXACT suggested `allow_loss(n.line.Some.note)` MUST pass!
        let v2_exact_pol = parse(
            r#"
import std.evolve
pub record Line {
    @evolve.field(1) qty Int
    @evolve.field(2) note Int
}

@evolve.schema("shop.Order")
pub record Order {
    @evolve.field(1) line Option[Line]
}

@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down)
pub pure fn up(o Order@v1) Order@v2 {
        let l = match o.line {
            Some(x) => Some(Line { qty = x.qty, note = 0 })
            None => None
        }
        Order@v2 { line = l }
    }
@evolve.allow_loss(n.line.Some.note)
pub pure fn down(n Order@v2) Order@v1 {
        let l = match n.line {
            Some(x) => Some(Line { qty = x.qty })
            None => None
        }
        Order@v1 { line = l }
    }
"#,
        )
        .unwrap();
        let rep_exact = check_evolution(&v1, &v2_exact_pol);
        assert!(
            rep_exact.safe_to_release,
            "allow_loss(n.line.Some.note) must be accepted: {:?}",
            rep_exact
        );

        // 3. Sibling protection: with `allow_loss(n.line.Some.note)`, zeroing `qty` MUST still fail!
        let v2_drops_qty = parse(
            r#"
import std.evolve
pub record Line {
    @evolve.field(1) qty Int
    @evolve.field(2) note Int
}

@evolve.schema("shop.Order")
pub record Order {
    @evolve.field(1) line Option[Line]
}

@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down)
pub pure fn up(o Order@v1) Order@v2 {
        let l = match o.line {
            Some(x) => Some(Line { qty = x.qty, note = 0 })
            None => None
        }
        Order@v2 { line = l }
    }
@evolve.allow_loss(n.line.Some.note)
pub pure fn down(n Order@v2) Order@v1 {
        let l = match n.line {
            Some(x) => Some(Line { qty = 0 })
            None => None
        }
        Order@v1 { line = l }
    }
"#,
        )
        .unwrap();
        let rep_drops = check_evolution(&v1, &v2_drops_qty);
        assert!(
            !rep_drops.safe_to_release,
            "allow_loss(n.line.Some.note) must keep sibling line.Some.qty protected: {:?}",
            rep_drops
        );
    }

    #[test]
    fn round6_6_nested_existing_field_allow_loss_honored_in_law2_and_protects_siblings() {
        let v1 = parse(
            r#"
import std.evolve
pub record Line {
    @evolve.field(1) qty Int
    @evolve.field(2) token Int
}

@evolve.schema("shop.Order")
pub record Order {
    @evolve.field(1) line Line
}
"#,
        )
        .unwrap();

        // Positive: `allow_loss(n.line.token)` exempts ONLY `token` in Law 2 while preserving `qty` -> MUST pass!
        let v2_ok = parse(
            r#"
import std.evolve
pub record Line {
    @evolve.field(1) qty Int
    @evolve.field(2) token Int
}

@evolve.schema("shop.Order")
pub record Order {
    @evolve.field(1) line Line
}

@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down)
pub pure fn up(o Order@v1) Order@v2 {
        Order@v2 { line = Line { qty = o.line.qty, token = o.line.token } }
    }
@evolve.allow_loss(n.line.token)
pub pure fn down(n Order@v2) Order@v1 {
        Order@v1 { line = Line { qty = n.line.qty, token = 0 } }
    }
"#,
        )
        .unwrap();
        let rep_ok = check_evolution(&v1, &v2_ok);
        assert!(
            rep_ok.safe_to_release,
            "allow_loss(n.line.token) must allow zeroing token in Law 2 while keeping qty: {:?}",
            rep_ok
        );

        // Negative: with `allow_loss(n.line.token)`, zeroing sibling `qty` too MUST fail Law 2!
        let v2_drops_qty = parse(
            r#"
import std.evolve
pub record Line {
    @evolve.field(1) qty Int
    @evolve.field(2) token Int
}

@evolve.schema("shop.Order")
pub record Order {
    @evolve.field(1) line Line
}

@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down)
pub pure fn up(o Order@v1) Order@v2 {
        Order@v2 { line = Line { qty = o.line.qty, token = o.line.token } }
    }
@evolve.allow_loss(n.line.token)
pub pure fn down(n Order@v2) Order@v1 {
        Order@v1 { line = Line { qty = 0, token = 0 } }
    }
"#,
        )
        .unwrap();
        let rep_drops = check_evolution(&v1, &v2_drops_qty);
        assert!(
            !rep_drops.safe_to_release,
            "allow_loss(n.line.token) must NOT exempt sibling field line.qty in Law 2: {:?}",
            rep_drops
        );
        let lens_drops = rep_drops.entities[0].lens_verified.as_ref().unwrap();
        assert!(!lens_drops.roundtrip_proved, "{:?}", lens_drops);
    }

    #[test]
    fn round7_1_lhs_int_literal_arithmetic_preserves_rhs_int64_eq_dispatch() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("calc.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let make_v2 = |expr: &str, expected: i64| {
            parse(&format!(
                r#"
import std.evolve
impl Eq for Int {{
    pure fn eq(self, other Int) Bool {{ false }}
}}

impl Eq for Int64 {{
    pure fn eq(self, other Int64) Bool {{ true }}
}}

pub pure fn compute() Int {{
    let a Int64 = 3
    let b = {expr}
    if b.eq(b) {{ 7 }} else {{ 0 }}
}}

@evolve.schema("calc.Box")
pub record Box {{
    @evolve.field(1) v Int
    @evolve.field(2) flag Int where self == {expected}
}}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{
        Box@v2 {{ v = o.v, flag = compute() }}
    }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{
        Box@v1 {{ v = n.v }}
    }}
"#
            ))
            .unwrap()
        };

        // `1 + a` (with `a: Int64`) has runtime type `Int64`, so `b.eq(b)` calls `Int64.eq` -> `7`!
        let rep_wrong = check_evolution(&v1, &make_v2("1 + a", 0));
        assert!(
            !rep_wrong.safe_to_release,
            "1 + (a: Int64) must NOT prove flag == 0 (runtime calls Int64.eq -> 7): {:?}",
            rep_wrong
        );
        let rep_right = check_evolution(&v1, &make_v2("1 + a", 7));
        assert!(
            rep_right.safe_to_release,
            "1 + (a: Int64) must prove flag == 7 matching JIT & LLVM AOT: {:?}",
            rep_right
        );

        // Control: `a + 1` also has runtime type `Int64` -> `7` (rejects `0`).
        assert!(check_evolution(&v1, &make_v2("a + 1", 7)).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2("a + 1", 0)).safe_to_release);
    }

    #[test]
    fn round7_2_record_and_enum_alias_eq_dispatch_matches_runtime() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("alias.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let make_v2 = |ann: &str, expected: i64| {
            parse(&format!(
                r#"
import std.evolve
pub record R {{
    x Int
}}

pub type RR = R

impl Eq for R {{
    pure fn eq(self, other R) Bool {{ false }}
}}

impl Eq for RR {{
    pure fn eq(self, other RR) Bool {{ true }}
}}

pub pure fn compute() Int {{
    let a {ann} = R {{ x = 3 }}
    if a.eq(a) {{ 7 }} else {{ 0 }}
}}

@evolve.schema("alias.Box")
pub record Box {{
    @evolve.field(1) v Int
    @evolve.field(2) flag Int where self == {expected}
}}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{
        Box@v2 {{ v = o.v, flag = compute() }}
    }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{
        Box@v1 {{ v = n.v }}
    }}
"#
            ))
            .unwrap()
        };

        // `let a RR = R { x = 3 }; a.eq(a)` dispatches to `RR.eq` -> `7` (rejects `0`)!
        let rep_rr_wrong = check_evolution(&v1, &make_v2("RR", 0));
        assert!(
            !rep_rr_wrong.safe_to_release,
            "alias RR receiver must NOT dispatch to R.eq (0): {:?}",
            rep_rr_wrong
        );
        let rep_rr_right = check_evolution(&v1, &make_v2("RR", 7));
        assert!(
            rep_rr_right.safe_to_release,
            "alias RR receiver must dispatch to RR.eq (7): {:?}",
            rep_rr_right
        );

        // Control: `let a R = R { x = 3 }; a.eq(a)` dispatches to `R.eq` -> `0` (rejects `7`)!
        assert!(check_evolution(&v1, &make_v2("R", 0)).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2("R", 7)).safe_to_release);
    }

    #[test]
    fn round7_3_scalar_to_record_slot_upgrade_blocks_silent_v2_loss_and_allows_lossless_or_policy()
    {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("shop.Order")
pub record Order {
    @evolve.field(1) line Int
}
"#,
        )
        .unwrap();

        // Negative 1: scalar `line: Int` -> record `line: Line { value Int, note Text }` with
        // `reup` resetting `note = ""` and NO `retain` or `allow_loss` -> MUST FAIL!
        let v2_lossy_reup = parse(
            r#"
import std.evolve
pub record Line {
    @evolve.field(1) value Int
    @evolve.field(2) note Text
}

@evolve.schema("shop.Order")
pub record Order {
    @evolve.field(1) line Line
}

@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(o Order@v1) Order@v2 {
        Order@v2 { line = Line { value = o.line, note = "" } }
    }
pub pure fn down(n Order@v2) Order@v1 {
        Order@v1 { line = n.line.value }
    }
pub pure fn reup(cur Order@v1) Order@v2 {
        Order@v2 { line = Line { value = cur.line, note = "" } }
    }
"#,
        )
        .unwrap();
        let rep_lossy_reup = check_evolution(&v1, &v2_lossy_reup);
        assert!(
            !rep_lossy_reup.safe_to_release,
            "scalar->record slot upgrade silently dropping Line.note in reup must fail: {:?}",
            rep_lossy_reup
        );
        let lens_lossy_reup = rep_lossy_reup.entities[0].lens_verified.as_ref().unwrap();
        assert_eq!(lens_lossy_reup.reup_proved, Some(false), "{:?}", lens_lossy_reup);

        // Negative 2: SAME without `reup` (`up` + `down` only) -> MUST ALSO FAIL!
        let v2_lossy_no_reup = parse(
            r#"
import std.evolve
pub record Line {
    @evolve.field(1) value Int
    @evolve.field(2) note Text
}

@evolve.schema("shop.Order")
pub record Order {
    @evolve.field(1) line Line
}

@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down)
pub pure fn up(o Order@v1) Order@v2 {
        Order@v2 { line = Line { value = o.line, note = "" } }
    }
pub pure fn down(n Order@v2) Order@v1 {
        Order@v1 { line = n.line.value }
    }
"#,
        )
        .unwrap();
        let rep_lossy_no_reup = check_evolution(&v1, &v2_lossy_no_reup);
        assert!(
            !rep_lossy_no_reup.safe_to_release,
            "scalar->record slot upgrade silently dropping Line.note without reup must fail: {:?}",
            rep_lossy_no_reup
        );

        // Negative 3: SAME with a non-Option `archive Dummy { tag Int }` -> MUST ALSO FAIL!
        let v2_lossy_non_opt_arch = parse(
            r#"
import std.evolve
pub record Line {
    @evolve.field(1) value Int
    @evolve.field(2) note Text
}

@evolve.schema("shop.Order")
pub record Order {
    @evolve.field(1) line Line
}

@evolve.archive
pub record Dummy {
        tag Int
    }
@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(o Order@v1) (Order@v2, Dummy) {
        (Order@v2 { line = Line { value = o.line, note = "" } }, Dummy { tag = 0 })
    }
pub pure fn down(n Order@v2, a Dummy) Order@v1 {
        Order@v1 { line = n.line.value }
    }
pub pure fn reup(cur Order@v1, prev Dummy) (Order@v2, Dummy) {
        (Order@v2 { line = Line { value = cur.line, note = "" } }, prev)
    }
"#,
        )
        .unwrap();
        let rep_lossy_arch = check_evolution(&v1, &v2_lossy_non_opt_arch);
        assert!(
            !rep_lossy_arch.safe_to_release,
            "scalar->record slot upgrade with non-Option archive silently dropping Line.note must fail: {:?}",
            rep_lossy_arch
        );

        // Positive 1: explicit `retain(n.line.note)` + `reup` restoring `note` -> MUST PASS!
        let v2_retained = parse(
            r#"
import std.evolve
pub record Line {
    @evolve.field(1) value Int
    @evolve.field(2) note Text
}

@evolve.schema("shop.Order")
pub record Order {
    @evolve.field(1) line Line
}

@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(o Order@v1) Order@v2 {
        Order@v2 { line = Line { value = o.line, note = "" } }
    }
@evolve.retain(n.line.note)
pub pure fn down(n Order@v2) Order@v1 {
        Order@v1 { line = n.line.value }
    }
pub pure fn reup(cur Order@v1, retained_line_note Text) Order@v2 {
        Order@v2 { line = Line { value = cur.line, note = retained_line_note } }
    }
"#,
        )
        .unwrap();
        let rep_retained = check_evolution(&v1, &v2_retained);
        assert!(
            rep_retained.safe_to_release,
            "scalar->record with retain(n.line.note) restored by reup must pass: {:?}",
            rep_retained
        );

        // Positive 2: explicit `allow_loss(n.line.note)` -> MUST PASS (and still protect `value`)!
        let v2_allow_loss = parse(
            r#"
import std.evolve
pub record Line {
    @evolve.field(1) value Int
    @evolve.field(2) note Text
}

@evolve.schema("shop.Order")
pub record Order {
    @evolve.field(1) line Line
}

@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(o Order@v1) Order@v2 {
        Order@v2 { line = Line { value = o.line, note = "" } }
    }
@evolve.allow_loss(n.line.note)
pub pure fn down(n Order@v2) Order@v1 {
        Order@v1 { line = n.line.value }
    }
pub pure fn reup(cur Order@v1) Order@v2 {
        Order@v2 { line = Line { value = cur.line, note = "" } }
    }
"#,
        )
        .unwrap();
        let rep_allow_loss = check_evolution(&v1, &v2_allow_loss);
        assert!(
            rep_allow_loss.safe_to_release,
            "scalar->record with allow_loss(n.line.note) must pass: {:?}",
            rep_allow_loss
        );

        // Positive 3: genuinely lossless single-field wrapper `Wrap { value Int }` -> MUST PASS
        // without requiring artificial `retain` or `allow_loss`!
        let v2_lossless_wrap = parse(
            r#"
import std.evolve
pub record Wrap {
    @evolve.field(1) value Int
}

@evolve.schema("shop.Order")
pub record Order {
    @evolve.field(1) line Wrap
}

@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(o Order@v1) Order@v2 {
        Order@v2 { line = Wrap { value = o.line } }
    }
pub pure fn down(n Order@v2) Order@v1 {
        Order@v1 { line = n.line.value }
    }
pub pure fn reup(cur Order@v1) Order@v2 {
        Order@v2 { line = Wrap { value = cur.line } }
    }
"#,
        )
        .unwrap();
        let rep_wrap = check_evolution(&v1, &v2_lossless_wrap);
        assert!(
            rep_wrap.safe_to_release,
            "lossless scalar->Wrap{{value}} upgrade must pass: {:?}",
            rep_wrap
        );
    }

    #[test]
    fn round7_4_duplicate_nested_field_slot_rejected_with_and_without_lens() {
        let v1 = parse(
            r#"
import std.evolve
pub record LineV1 {
    @evolve.field(1) qty Int
}

@evolve.schema("shop.Order")
pub record Order {
    @evolve.field(1) line LineV1
}
"#,
        )
        .unwrap();

        // Negative 1 (with lens): duplicate `@evolve.field(1)` on nested `LineV2` MUST fail schema check
        // before Z3 even when no policy mentions `LineV2`!
        let v2_dup_lens = parse(
            r#"
import std.evolve
pub record LineV2 {
    @evolve.field(1) qty Int
    @evolve.field(1) note Int
}

@evolve.schema("shop.Order")
pub record Order {
    @evolve.field(1) line LineV2
}

@evolve.archive
pub record Saved {
        orig_qty Int
    }
@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(o Order@v1) (Order@v2, Saved) {
        (Order@v2 { line = LineV2 { qty = o.line.qty, note = o.line.qty } }, Saved { orig_qty = o.line.qty })
    }
pub pure fn down(n Order@v2, a Saved) Order@v1 {
        Order@v1 { line = LineV1 { qty = a.orig_qty } }
    }
pub pure fn reup(cur Order@v1, prev Saved) (Order@v2, Saved) {
        (Order@v2 { line = LineV2 { qty = 0, note = cur.line.qty } }, Saved { orig_qty = cur.line.qty })
    }
"#,
        )
        .unwrap();
        let rep_dup_lens = check_evolution(&v1, &v2_dup_lens);
        assert!(
            !rep_dup_lens.safe_to_release,
            "duplicate @evolve.field(1) on nested LineV2 must be rejected: {:?}",
            rep_dup_lens
        );

        // Negative 2 (without lens): duplicate `@evolve.field(1)` on nested `Line` MUST fail HotfixCompatible!
        let v1_same = parse(
            r#"
import std.evolve
pub record Line {
    @evolve.field(1) qty Int
}

@evolve.schema("shop.Order")
pub record Order {
    @evolve.field(1) line Line
}
"#,
        )
        .unwrap();
        let v2_dup_nolens = parse(
            r#"
import std.evolve
pub record Line {
    @evolve.field(1) qty Int
    @evolve.field(1) note Int = 0
}

@evolve.schema("shop.Order")
pub record Order {
    @evolve.field(1) line Line
}
"#,
        )
        .unwrap();
        let rep_dup_nolens = check_evolution(&v1_same, &v2_dup_nolens);
        assert!(
            !rep_dup_nolens.safe_to_release,
            "duplicate @evolve.field(1) on nested record without lens must NOT be HotfixCompatible: {:?}",
            rep_dup_nolens
        );

        // Positive control: distinct `@evolve.field(2) note` + preserving `cur.line.qty` + `allow_loss(n.line.note)` passes!
        let v2_ok = parse(
            r#"
import std.evolve
pub record LineV2 {
    @evolve.field(1) qty Int
    @evolve.field(2) note Int
}

@evolve.schema("shop.Order")
pub record Order {
    @evolve.field(1) line LineV2
}

@evolve.archive
pub record Saved {
        orig_qty Int
    }
@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(o Order@v1) (Order@v2, Saved) {
        (Order@v2 { line = LineV2 { qty = o.line.qty, note = 0 } }, Saved { orig_qty = o.line.qty })
    }
@evolve.allow_loss(n.line.note)
pub pure fn down(n Order@v2, a Saved) Order@v1 {
        Order@v1 { line = LineV1 { qty = n.line.qty } }
    }
pub pure fn reup(cur Order@v1, prev Saved) (Order@v2, Saved) {
        (Order@v2 { line = LineV2 { qty = cur.line.qty, note = 0 } }, Saved { orig_qty = cur.line.qty })
    }
"#,
        )
        .unwrap();
        assert!(check_evolution(&v1, &v2_ok).safe_to_release);
    }

    #[test]
    fn round7_5_variant_allow_loss_consistent_between_law2_and_law3b_for_option_and_result() {
        // 1. Option[Int] with `allow_loss(n.x.Some)`: both `down` and `reup` collapsing `Some` -> `None`
        //    must pass BOTH Law 2 AND Law 3b!
        let v1_opt = parse(
            r#"
import std.evolve
@evolve.schema("opt.Box")
pub record Box {
    @evolve.field(1) x Option[Int]
}
"#,
        )
        .unwrap();
        let v2_opt_ok = parse(
            r#"
import std.evolve
@evolve.schema("opt.Box")
pub record Box {
    @evolve.field(1) x Option[Int]
}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(o Box@v1) Box@v2 {
        Box@v2 { x = o.x }
    }
@evolve.allow_loss(n.x.Some)
pub pure fn down(n Box@v2) Box@v1 {
        Box@v1 { x = None }
    }
pub pure fn reup(cur Box@v1) Box@v2 {
        Box@v2 { x = None }
    }
"#,
        )
        .unwrap();
        let rep_opt_ok = check_evolution(&v1_opt, &v2_opt_ok);
        assert!(
            rep_opt_ok.safe_to_release,
            "allow_loss(n.x.Some) must allow reup to collapse Some->None just like Law 2: {:?}",
            rep_opt_ok
        );
        let lens_opt_ok = rep_opt_ok.entities[0].lens_verified.as_ref().unwrap();
        assert!(lens_opt_ok.roundtrip_proved && lens_opt_ok.reup_proved == Some(true));

        // Sibling protection: with `allow_loss(n.x.Some)`, turning `None` into `Some(0)` in `reup` MUST fail!
        let v2_opt_bad_none = parse(
            r#"
import std.evolve
@evolve.schema("opt.Box")
pub record Box {
    @evolve.field(1) x Option[Int]
}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(o Box@v1) Box@v2 {
        Box@v2 { x = o.x }
    }
@evolve.allow_loss(n.x.Some)
pub pure fn down(n Box@v2) Box@v1 {
        Box@v1 { x = None }
    }
pub pure fn reup(cur Box@v1) Box@v2 {
        Box@v2 { x = Some(0) }
    }
"#,
        )
        .unwrap();
        let rep_opt_bad = check_evolution(&v1_opt, &v2_opt_bad_none);
        assert!(
            !rep_opt_bad.safe_to_release,
            "allow_loss(n.x.Some) must still protect None -> Some corruption in reup: {:?}",
            rep_opt_bad
        );

        // 2. Result[Int, Int] with `allow_loss(n.x.Err)`: both `down` and `reup` collapsing `Err` -> `Ok(0)`
        //    while preserving `Ok(v)` must pass BOTH Law 2 AND Law 3b!
        let v1_res = parse(
            r#"
import std.evolve
@evolve.schema("res.Box")
pub record Box {
    @evolve.field(1) x Result[Int, Int]
}
"#,
        )
        .unwrap();
        let v2_res_ok = parse(
            r#"
import std.evolve
@evolve.schema("res.Box")
pub record Box {
    @evolve.field(1) x Result[Int, Int]
}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(o Box@v1) Box@v2 {
        Box@v2 { x = o.x }
    }
@evolve.allow_loss(n.x.Err)
pub pure fn down(n Box@v2) Box@v1 {
        let mapped = match n.x {
            Ok(v) => Ok(v)
            Err(_) => Ok(0)
        }
        Box@v1 { x = mapped }
    }
pub pure fn reup(cur Box@v1) Box@v2 {
        let mapped = match cur.x {
            Ok(v) => Ok(v)
            Err(_) => Ok(0)
        }
        Box@v2 { x = mapped }
    }
"#,
        )
        .unwrap();
        let rep_res_ok = check_evolution(&v1_res, &v2_res_ok);
        assert!(
            rep_res_ok.safe_to_release,
            "allow_loss(n.x.Err) must allow reup to collapse Err->Ok(0) while preserving Ok: {:?}",
            rep_res_ok
        );

        // Sibling protection: corrupting `Ok(v)` to `Ok(0)` in `reup` MUST still fail!
        let v2_res_bad_ok = parse(
            r#"
import std.evolve
@evolve.schema("res.Box")
pub record Box {
    @evolve.field(1) x Result[Int, Int]
}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(o Box@v1) Box@v2 {
        Box@v2 { x = o.x }
    }
@evolve.allow_loss(n.x.Err)
pub pure fn down(n Box@v2) Box@v1 {
        let mapped = match n.x {
            Ok(v) => Ok(v)
            Err(_) => Ok(0)
        }
        Box@v1 { x = mapped }
    }
pub pure fn reup(cur Box@v1) Box@v2 {
        Box@v2 { x = Ok(0) }
    }
"#,
        )
        .unwrap();
        let rep_res_bad = check_evolution(&v1_res, &v2_res_bad_ok);
        assert!(
            !rep_res_bad.safe_to_release,
            "allow_loss(n.x.Err) must still protect Ok(v) in reup: {:?}",
            rep_res_bad
        );
    }

    #[test]
    fn round8_1_optional_archive_checks_reachable_some_and_catches_missing_order_guard() {
        let v1_src = include_str!("../../../examples/evolution/order_v1.taut");
        let v2_src = include_str!("../../../examples/evolution/order_v2.taut");
        let v1 = parse(v1_src).unwrap();
        let v2_guarded = parse(v2_src).unwrap();

        // Original repo example with `Some(a) if new.amount == 1` MUST pass!
        let rep_ok = check_evolution(&v1, &v2_guarded);
        assert!(
            rep_ok.safe_to_release,
            "original examples/evolution/order_v2.taut with `if new.amount == 1` guard must pass: {:?}",
            rep_ok
        );

        // Removing the `if new.amount == 1` guard loses V2 writes (e.g. amount=9) on rows
        // carrying `Some(LegacyZero { original_amount = 0 })` -> MUST fail!
        let v2_unguarded_src = v2_src.replace(
            "Some(a) if new.amount == 1 =>",
            "Some(a) =>",
        );
        assert_ne!(v2_unguarded_src, v2_src, "expected guard pattern in order_v2.taut");
        let v2_unguarded = parse(&v2_unguarded_src).unwrap();
        let rep_bad = check_evolution(&v1, &v2_unguarded);
        assert!(
            !rep_bad.safe_to_release,
            "deleting `if new.amount == 1` guard in order_v2.taut must fail V2 GetPut on reachable Some(a): {:?}",
            rep_bad
        );
        let lens_bad = rep_bad.entities[0].lens_verified.as_ref().unwrap();
        assert_eq!(lens_bad.reup_proved, Some(false), "{:?}", lens_bad);
    }

    #[test]
    fn round8_2_required_archive_verifies_all_v2_fields_even_with_wrapper_sibling() {
        // Case A: required `Stamp` archive alone must NOT skip V2 GetPut on `qty` (`0..=1` -> `0..=2`, down maps `2 -> 0`)!
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("inv.Item")
pub record Item {
    @evolve.field(1) qty Int where 0 <= self && self <= 1
}
"#,
        )
        .unwrap();
        let v2_stamp_only = parse(
            r#"
import std.evolve
@evolve.schema("inv.Item")
pub record Item {
    @evolve.field(1) qty Int where 0 <= self && self <= 2
}

@evolve.archive
pub record Stamp {
        v Int where self == 0
    }
@evolve.migration(entity = "Item", from = "v1", to = "v2", down = down)
pub pure fn up(o Item@v1) (Item@v2, Stamp) {
        (Item@v2 { qty = o.qty }, Stamp { v = 0 })
    }
pub pure fn down(n Item@v2, a Stamp) Item@v1 {
        let q = if n.qty == 2 { 0 } else { n.qty }
        Item@v1 { qty = q }
    }
"#,
        )
        .unwrap();
        let rep_stamp = check_evolution(&v1, &v2_stamp_only);
        assert!(
            !rep_stamp.safe_to_release,
            "required Stamp archive must NOT bypass V2 GetPut on qty=2->0: {:?}",
            rep_stamp
        );
        let lens_stamp = rep_stamp.entities[0].lens_verified.as_ref().unwrap();
        assert!(!lens_stamp.roundtrip_proved, "{:?}", lens_stamp);
        assert_eq!(lens_stamp.counterexample.get("qty").map(String::as_str), Some("2"));

        // Case B: adding a lossless wrapper on a sibling field `tag` alongside required `Stamp`
        // must STILL check `qty` and reject `qty=2`!
        let v1_two = parse(
            r#"
import std.evolve
@evolve.schema("inv.Item")
pub record Item {
    @evolve.field(1) qty Int where 0 <= self && self <= 1
    @evolve.field(2) tag Int
}
"#,
        )
        .unwrap();
        let v2_stamp_wrap = parse(
            r#"
import std.evolve
pub record Wrap {
    @evolve.field(1) value Int
}

@evolve.schema("inv.Item")
pub record Item {
    @evolve.field(1) qty Int where 0 <= self && self <= 2
    @evolve.field(2) tag Wrap
}

@evolve.archive
pub record Stamp {
        v Int where self == 0
    }
@evolve.migration(entity = "Item", from = "v1", to = "v2", down = down)
pub pure fn up(o Item@v1) (Item@v2, Stamp) {
        (Item@v2 { qty = o.qty, tag = Wrap { value = o.tag } }, Stamp { v = 0 })
    }
pub pure fn down(n Item@v2, a Stamp) Item@v1 {
        let q = if n.qty == 2 { 0 } else { n.qty }
        Item@v1 { qty = q, tag = n.tag.value }
    }
"#,
        )
        .unwrap();
        let rep_wrap = check_evolution(&v1_two, &v2_stamp_wrap);
        assert!(
            !rep_wrap.safe_to_release,
            "required Stamp archive + lossless sibling wrapper must STILL reject qty=2->0: {:?}",
            rep_wrap
        );
        let lens_wrap = rep_wrap.entities[0].lens_verified.as_ref().unwrap();
        assert!(!lens_wrap.roundtrip_proved, "{:?}", lens_wrap);
        assert_eq!(lens_wrap.counterexample.get("qty").map(String::as_str), Some("2"));
    }

    #[test]
    fn round8_3_alias_eq_preserved_across_if_and_match_branches() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("branch.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let make_v2 = |body: &str, expected: i64| {
            parse(&format!(
                r#"
import std.evolve
pub record R {{
    x Int
}}

pub type RR = R

impl Eq for R {{
    pure fn eq(self, other R) Bool {{ false }}
}}

impl Eq for RR {{
    pure fn eq(self, other RR) Bool {{ true }}
}}

pub pure fn compute() Int {{
    let a RR = R {{ x = 3 }}
    let b R = R {{ x = 4 }}
    {body}
    if c.eq(c) {{ 7 }} else {{ 0 }}
}}

@evolve.schema("branch.Box")
pub record Box {{
    @evolve.field(1) v Int
    @evolve.field(2) flag Int where self == {expected}
}}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{
        Box@v2 {{ v = o.v, flag = compute() }}
    }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{
        Box@v1 {{ v = n.v }}
    }}
"#
            ))
            .unwrap()
        };

        // 1. `if false { a } else { b }` inherits `then` type `RR` -> `RR.eq` -> `7` (rejects `0`)!
        assert!(check_evolution(&v1, &make_v2("let c = if false { a } else { b }", 7)).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2("let c = if false { a } else { b }", 0)).safe_to_release);

        // 2. `match false { true => a, false => b }` inherits first arm type `RR` -> `RR.eq` -> `7` (rejects `0`)!
        let match_expr = "let c = match false { true => a\n false => b }";
        assert!(check_evolution(&v1, &make_v2(match_expr, 7)).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2(match_expr, 0)).safe_to_release);

        // 3. Reversed control: `if false { b } else { a }` inherits `then` type `R` -> `R.eq` -> `0` (rejects `7`)!
        assert!(check_evolution(&v1, &make_v2("let c = if false { b } else { a }", 0)).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2("let c = if false { b } else { a }", 7)).safe_to_release);
    }

    #[test]
    fn round8_4_lensless_compat_uses_v2_declared_type_for_predicates() {
        // 1. Scalar `Int` -> `Int64 where self.eq(self)` with `Int.eq = true`, `Int64.eq = self > 0`
        let v1_int = parse(
            r#"
import std.evolve
impl Eq for Int {
    pure fn eq(self, other Int) Bool { true }
}

impl Eq for Int64 {
    pure fn eq(self, other Int64) Bool { self > 0 }
}

@evolve.schema("pred.Num")
pub record Num {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();
        let v2_i64 = parse(
            r#"
import std.evolve
impl Eq for Int {
    pure fn eq(self, other Int) Bool { true }
}

impl Eq for Int64 {
    pure fn eq(self, other Int64) Bool { self > 0 }
}

@evolve.schema("pred.Num")
pub record Num {
    @evolve.field(1) v Int64 where self.eq(self)
}
"#,
        )
        .unwrap();
        let rep_i64 = check_evolution(&v1_int, &v2_i64);
        assert!(
            !rep_i64.safe_to_release,
            "Int -> Int64 where self.eq(self) must NOT be HotfixCompatible when Int64.eq checks self > 0: {:?}",
            rep_i64
        );
        assert_eq!(rep_i64.entities[0].verdict, CompatVerdict::NarrowingBreaking);

        // 2. Record alias `R` -> `RR where self.eq(self)` with `R.eq = true`, `RR.eq = self.x > 0`
        let v1_rec = parse(
            r#"
import std.evolve
pub record R {
    x Int
}

pub type RR = R

impl Eq for R {
    pure fn eq(self, other R) Bool { true }
}

impl Eq for RR {
    pure fn eq(self, other RR) Bool { self.x > 0 }
}

@evolve.schema("pred.Holder")
pub record Holder {
    @evolve.field(1) r R
}
"#,
        )
        .unwrap();
        let v2_rec = parse(
            r#"
import std.evolve
pub record R {
    x Int
}

pub type RR = R

impl Eq for R {
    pure fn eq(self, other R) Bool { true }
}

impl Eq for RR {
    pure fn eq(self, other RR) Bool { self.x > 0 }
}

@evolve.schema("pred.Holder")
pub record Holder {
    @evolve.field(1) r RR where self.eq(self)
}
"#,
        )
        .unwrap();
        let rep_rec = check_evolution(&v1_rec, &v2_rec);
        assert!(
            !rep_rec.safe_to_release,
            "R -> RR where self.eq(self) must NOT be HotfixCompatible when RR.eq checks self.x > 0: {:?}",
            rep_rec
        );
        assert_eq!(rep_rec.entities[0].verdict, CompatVerdict::NarrowingBreaking);
    }

    #[test]
    fn round8_5_mixed_int_width_arithmetic_and_cmp_rejected_matching_e0205() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("mix.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let make_v2 = |expr: &str| {
            parse(&format!(
                r#"
import std.evolve
pub pure fn compute() Int {{
    let a Int64 = 4
    let b Int8 = 3
    ({expr}) as Int
}}

@evolve.schema("mix.Box")
pub record Box {{
    @evolve.field(1) v Int
    @evolve.field(2) out Int where self == 7
}}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{
        Box@v2 {{ v = o.v, out = compute() }}
    }}
@evolve.allow_loss(n.out)
pub pure fn down(n Box@v2) Box@v1 {{
        Box@v1 {{ v = n.v }}
    }}
"#
            ))
            .unwrap()
        };

        // Mixed explicit widths `Int64 + Int8` MUST be rejected (matching compiler E0205)!
        let rep_mixed = check_evolution(&v1, &make_v2("a + b"));
        assert!(
            !rep_mixed.safe_to_release,
            "mixed Int64 + Int8 must be rejected matching E0205: {:?}",
            rep_mixed
        );

        // Explicit cast `a + (b as Int64)` MUST pass!
        let rep_cast = check_evolution(&v1, &make_v2("a + (b as Int64)"));
        assert!(
            rep_cast.safe_to_release,
            "explicitly cast `a + (b as Int64)` must pass: {:?}",
            rep_cast
        );
    }

    #[test]
    fn round9_1_inductive_archive_invariant_blocks_multi_round_reup_data_loss() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("stage.Order")
pub record Order {
    @evolve.field(1) qty Int where self >= 1
}
"#,
        )
        .unwrap();

        // Negative 1: `up` sets stage = 0, each `reup` advances stage 0 -> 1 -> 2, and `down`
        // reverts `qty` to archived `orig` at `stage == 2` -> 2nd reup loses V2 write `qty = 9`!
        let v2_stage2_bug = parse(
            r#"
import std.evolve
@evolve.schema("stage.Order")
pub record Order {
    @evolve.field(1) qty Int where self >= 1
}

@evolve.archive
pub record Staged {
        stage Int where self >= 0
        orig Int where self >= 1
    }
@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(o Order@v1) (Order@v2, Staged) {
        (Order@v2 { qty = o.qty }, Staged { stage = 0, orig = o.qty })
    }
pub pure fn down(n Order@v2, a Staged) Order@v1 {
        if a.stage == 2 {
            Order@v1 { qty = a.orig }
        } else {
            Order@v1 { qty = n.qty }
        }
    }
pub pure fn reup(cur Order@v1, prev Staged) (Order@v2, Staged) {
        let next_stage = if prev.stage < 2 { prev.stage + 1 } else { 2 }
        (Order@v2 { qty = cur.qty }, Staged { stage = next_stage, orig = prev.orig })
    }
"#,
        )
        .unwrap();
        let rep_bug = check_evolution(&v1, &v2_stage2_bug);
        assert!(
            !rep_bug.safe_to_release,
            "multi-round reup advancing stage 0->1->2 where stage==2 loses V2 writes must be rejected: {:?}",
            rep_bug
        );
        let lens_bug = rep_bug.entities[0].lens_verified.as_ref().unwrap();
        assert_eq!(lens_bug.reup_proved, Some(false), "{:?}", lens_bug);

        // Negative 2: trying to hide `stage == 2` by tightening archive predicate to `stage < 2`
        // MUST fail Law 3b archive induction (`prev.stage = 1 -> next_stage = 2` violates `stage < 2`)!
        let v2_fake_inv = parse(
            r#"
import std.evolve
@evolve.schema("stage.Order")
pub record Order {
    @evolve.field(1) qty Int where self >= 1
}

@evolve.archive
pub record Staged {
        stage Int where 0 <= self && self < 2
        orig Int where self >= 1
    }
@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(o Order@v1) (Order@v2, Staged) {
        (Order@v2 { qty = o.qty }, Staged { stage = 0, orig = o.qty })
    }
pub pure fn down(n Order@v2, a Staged) Order@v1 {
        if a.stage == 2 {
            Order@v1 { qty = a.orig }
        } else {
            Order@v1 { qty = n.qty }
        }
    }
pub pure fn reup(cur Order@v1, prev Staged) (Order@v2, Staged) {
        let next_stage = if prev.stage < 2 { prev.stage + 1 } else { 2 }
        (Order@v2 { qty = cur.qty }, Staged { stage = next_stage, orig = prev.orig })
    }
"#,
        )
        .unwrap();
        assert!(
            !check_evolution(&v1, &v2_fake_inv).safe_to_release,
            "non-inductive archive invariant `stage < 2` must fail Law 3b archive validity"
        );

        // Positive control: `down` always preserves `n.qty` (inductively valid for all stages) -> passes!
        let v2_ok = parse(
            r#"
import std.evolve
@evolve.schema("stage.Order")
pub record Order {
    @evolve.field(1) qty Int where self >= 1
}

@evolve.archive
pub record Staged {
        stage Int where self >= 0
        orig Int where self >= 1
    }
@evolve.migration(entity = "Order", from = "v1", to = "v2", down = down, reup = reup)
pub pure fn up(o Order@v1) (Order@v2, Staged) {
        (Order@v2 { qty = o.qty }, Staged { stage = 0, orig = o.qty })
    }
pub pure fn down(n Order@v2, a Staged) Order@v1 {
        Order@v1 { qty = n.qty }
    }
pub pure fn reup(cur Order@v1, prev Staged) (Order@v2, Staged) {
        let next_stage = if prev.stage < 2 { prev.stage + 1 } else { 2 }
        (Order@v2 { qty = cur.qty }, Staged { stage = next_stage, orig = prev.orig })
    }
"#,
        )
        .unwrap();
        assert!(check_evolution(&v1, &v2_ok).safe_to_release);
    }

    #[test]
    fn round9_2_match_first_arm_pattern_binding_preserves_alias_eq() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("pat.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let make_v2 = |expected: i64| {
            parse(&format!(
                r#"
import std.evolve
pub record R {{
    x Int
}}

pub type RR = R

pub enum Payload {{
    Empty
    Value(RR)
}}

impl Eq for R {{
    pure fn eq(self, other R) Bool {{ false }}
}}

impl Eq for RR {{
    pure fn eq(self, other RR) Bool {{ true }}
}}

pub pure fn compute() Int {{
    let p = Payload.Empty
    let b R = R {{ x = 4 }}
    let c = match p {{
        Value(z) => z
        _ => b
    }}
    if c.eq(c) {{ 7 }} else {{ 0 }}
}}

@evolve.schema("pat.Box")
pub record Box {{
    @evolve.field(1) v Int
    @evolve.field(2) flag Int where self == {expected}
}}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{
        Box@v2 {{ v = o.v, flag = compute() }}
    }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{
        Box@v1 {{ v = n.v }}
    }}
"#
            ))
            .unwrap()
        };

        // First arm `Value(z) => z` binds `z: RR` -> static type of `c` is `RR` -> `RR.eq` -> `7`!
        assert!(
            check_evolution(&v1, &make_v2(7)).safe_to_release,
            "match first arm returning pattern-bound `z: RR` must prove flag == 7 matching JIT & AOT"
        );
        assert!(
            !check_evolution(&v1, &make_v2(0)).safe_to_release,
            "match first arm returning pattern-bound `z: RR` must reject flag == 0"
        );
    }

    #[test]
    fn round9_3_compound_lhs_int_literal_keeps_int_source_ty_for_eq_dispatch() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("cmp.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let make_v2 = |expr: &str, expected: i64| {
            parse(&format!(
                r#"
import std.evolve
impl Eq for Int {{
    pure fn eq(self, other Int) Bool {{ false }}
}}

impl Eq for Int8 {{
    pure fn eq(self, other Int8) Bool {{ true }}
}}

pub pure fn compute() Int {{
    let a Int8 = 3
    let b = {expr}
    if b.eq(b) {{ 7 }} else {{ 0 }}
}}

@evolve.schema("cmp.Box")
pub record Box {{
    @evolve.field(1) v Int
    @evolve.field(2) flag Int where self == {expected}
}}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{
        Box@v2 {{ v = o.v, flag = compute() }}
    }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{
        Box@v1 {{ v = n.v }}
    }}
"#
            ))
            .unwrap()
        };

        // `(1 + 2) + a` (with `a: Int8`) keeps static type `Int` in `lower_interfaces.rs` -> `Int.eq` -> `0`!
        assert!(
            check_evolution(&v1, &make_v2("(1 + 2) + a", 0)).safe_to_release,
            "`(1 + 2) + (a: Int8)` must prove flag == 0 matching JIT & LLVM AOT"
        );
        assert!(
            !check_evolution(&v1, &make_v2("(1 + 2) + a", 7)).safe_to_release,
            "`(1 + 2) + (a: Int8)` must reject flag == 7"
        );

        // Contrast: single literal `1 + a` adopts `Int8` -> `Int8.eq` -> `7`!
        assert!(check_evolution(&v1, &make_v2("1 + a", 7)).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2("1 + a", 0)).safe_to_release);
    }

    #[test]
    fn round9_4_explicit_eq_checks_arg_against_resolved_method_param_type() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("eqp.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let make_v2 = |arg_decl: &str, arg_expr: &str| {
            parse(&format!(
                r#"
import std.evolve
impl Int64 {{
    pure fn eq(self, other Int8) Bool {{ true }}
}}

pub pure fn compute() Int {{
    let a Int64 = 4
    {arg_decl}
    if a.eq({arg_expr}) {{ 7 }} else {{ 0 }}
}}

@evolve.schema("eqp.Box")
pub record Box {{
    @evolve.field(1) v Int
    @evolve.field(2) flag Int where self == 7
}}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{
        Box@v2 {{ v = o.v, flag = compute() }}
    }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{
        Box@v1 {{ v = n.v }}
    }}
"#
            ))
            .unwrap()
        };

        // Passing `Int8` to `Int64.eq(self, other Int8)` MUST pass (returning 7)!
        assert!(
            check_evolution(&v1, &make_v2("let b Int8 = 3", "b")).safe_to_release,
            "passing Int8 to Int64.eq(self, other Int8) must pass"
        );
        // Passing explicit `Int64` to `Int64.eq(self, other Int8)` MUST fail (matches E0205)!
        assert!(
            !check_evolution(&v1, &make_v2("let c Int64 = 3", "c")).safe_to_release,
            "passing Int64 to Int64.eq(self, other Int8) must fail matching E0205"
        );
    }

    #[test]
    fn round9_5_unsigned_arith_accepts_nonneg_const_expr_and_rejects_negative_const_expr() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("u8.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let make_v2 = |rhs: &str, expected: i64| {
            parse(&format!(
                r#"
import std.evolve
pub pure fn compute() Int {{
    let a UInt8 = 4
    (a + {rhs}) as Int
}}

@evolve.schema("u8.Box")
pub record Box {{
    @evolve.field(1) v Int
    @evolve.field(2) out Int where self == {expected}
}}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{
        Box@v2 {{ v = o.v, out = compute() }}
    }}
@evolve.allow_loss(n.out)
pub pure fn down(n Box@v2) Box@v1 {{
        Box@v1 {{ v = n.v }}
    }}
"#
            ))
            .unwrap()
        };

        // `a + (1 + 2)` where `a: UInt8 = 4` -> non-negative constant `3` -> `7` passes!
        assert!(
            check_evolution(&v1, &make_v2("(1 + 2)", 7)).safe_to_release,
            "UInt8 + (1 + 2) must be accepted and prove 7"
        );
        // Negative constant `(1 - 2)` on `UInt8` MUST still fail!
        assert!(
            !check_evolution(&v1, &make_v2("(1 - 2)", 3)).safe_to_release,
            "UInt8 + (1 - 2) must be rejected"
        );
    }

    #[test]
    fn round9_6_lensless_compat_preserves_option_and_result_aliases() {
        // 1. `type Choice = Option[Int]` with `impl Eq for Choice { true }` -> HotfixCompatible!
        let v1_opt = parse(
            r#"
import std.evolve
pub type Choice = Option[Int]

impl Eq for Choice {
    pure fn eq(self, other Choice) Bool { true }
}

@evolve.schema("opt.Holder")
pub record Holder {
    @evolve.field(1) c Choice
}
"#,
        )
        .unwrap();
        let v2_opt = parse(
            r#"
import std.evolve
pub type Choice = Option[Int]

impl Eq for Choice {
    pure fn eq(self, other Choice) Bool { true }
}

@evolve.schema("opt.Holder")
pub record Holder {
    @evolve.field(1) c Choice where self.eq(self)
}
"#,
        )
        .unwrap();
        let rep_opt = check_evolution(&v1_opt, &v2_opt);
        assert!(
            rep_opt.safe_to_release && rep_opt.entities[0].verdict == CompatVerdict::HotfixCompatible,
            "type Choice = Option[Int] with Choice.eq = true must be HotfixCompatible: {:?}",
            rep_opt
        );

        // 2. `type Outcome = Result[Int, Int]` with `impl Eq for Outcome { true }` -> HotfixCompatible!
        let v1_res = parse(
            r#"
import std.evolve
pub type Outcome = Result[Int, Int]

impl Eq for Outcome {
    pure fn eq(self, other Outcome) Bool { true }
}

@evolve.schema("res.Holder")
pub record Holder {
    @evolve.field(1) r Outcome
}
"#,
        )
        .unwrap();
        let v2_res = parse(
            r#"
import std.evolve
pub type Outcome = Result[Int, Int]

impl Eq for Outcome {
    pure fn eq(self, other Outcome) Bool { true }
}

@evolve.schema("res.Holder")
pub record Holder {
    @evolve.field(1) r Outcome where self.eq(self)
}
"#,
        )
        .unwrap();
        let rep_res = check_evolution(&v1_res, &v2_res);
        assert!(
            rep_res.safe_to_release && rep_res.entities[0].verdict == CompatVerdict::HotfixCompatible,
            "type Outcome = Result[Int, Int] with Outcome.eq = true must be HotfixCompatible: {:?}",
            rep_res
        );
    }

    #[test]
    fn round10_1_compound_lhs_u64_comparison_matches_signed_runtime_semantics() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("u64cmp.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let make_v2 = |expr: &str, expected: i64| {
            parse(&format!(
                r#"
import std.evolve
pub pure fn compute() Int {{
    let a = (-1) as UInt64
    let b = {expr}
    if b > 0 {{ 7 }} else {{ 0 }}
}}

@evolve.schema("u64cmp.Box")
pub record Box {{
    @evolve.field(1) v Int
    @evolve.field(2) flag Int where self == {expected}
}}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{
        Box@v2 {{ v = o.v, flag = compute() }}
    }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{
        Box@v1 {{ v = n.v }}
    }}
"#
            ))
            .unwrap()
        };

        // `(0 + 0) + ((-1) as UInt64)` executes in `I64` at runtime -> `-1 > 0` is `false` -> `0`!
        assert!(
            check_evolution(&v1, &make_v2("(0 + 0) + a", 0)).safe_to_release,
            "(0 + 0) + ((-1) as UInt64) > 0 must prove 0 matching JIT & LLVM AOT"
        );
        assert!(
            !check_evolution(&v1, &make_v2("(0 + 0) + a", 7)).safe_to_release,
            "(0 + 0) + ((-1) as UInt64) > 0 must reject 7"
        );

        // Control: single literal `0 + a` executes in `UInt64` -> `u64::MAX > 0` is `true` -> `7`!
        assert!(check_evolution(&v1, &make_v2("0 + a", 7)).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2("0 + a", 0)).safe_to_release);
    }

    #[test]
    fn round10_2_match_on_option_and_result_param_preserves_full_decl_ty_on_dead_variant() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("optmatch.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        // 1. `fn helper(p Option[RR])` called with `None`: first arm `Some(z) => z` binds `z: RR` -> `7`!
        let make_opt_v2 = |expected: i64| {
            parse(&format!(
                r#"
import std.evolve
pub record R {{ x Int }}
pub type RR = R
impl Eq for R {{ pure fn eq(self, other R) Bool {{ false }} }}
impl Eq for RR {{ pure fn eq(self, other RR) Bool {{ true }} }}

pub pure fn pick(p Option[RR]) Int {{
    let b R = R {{ x = 4 }}
    let c = match p {{
        Some(z) => z
        None => b
    }}
    if c.eq(c) {{ 7 }} else {{ 0 }}
}}

@evolve.schema("optmatch.Box")
pub record Box {{
    @evolve.field(1) v Int
    @evolve.field(2) flag Int where self == {expected}
}}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{
        Box@v2 {{ v = o.v, flag = pick(None) }}
    }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{
        Box@v1 {{ v = n.v }}
    }}
"#
            ))
            .unwrap()
        };
        assert!(check_evolution(&v1, &make_opt_v2(7)).safe_to_release);
        assert!(!check_evolution(&v1, &make_opt_v2(0)).safe_to_release);

        // 2. `fn helper(p Result[RR, Int])` called with `Err(5)`: first arm `Ok(z) => z` binds `z: RR` -> `7`!
        let make_res_v2 = |expected: i64| {
            parse(&format!(
                r#"
import std.evolve
pub record R {{ x Int }}
pub type RR = R
impl Eq for R {{ pure fn eq(self, other R) Bool {{ false }} }}
impl Eq for RR {{ pure fn eq(self, other RR) Bool {{ true }} }}

pub pure fn pick(p Result[RR, Int]) Int {{
    let b R = R {{ x = 4 }}
    let c = match p {{
        Ok(z) => z
        Err(_) => b
    }}
    if c.eq(c) {{ 7 }} else {{ 0 }}
}}

@evolve.schema("optmatch.Box")
pub record Box {{
    @evolve.field(1) v Int
    @evolve.field(2) flag Int where self == {expected}
}}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{
        Box@v2 {{ v = o.v, flag = pick(Err(5)) }}
    }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{
        Box@v1 {{ v = n.v }}
    }}
"#
            ))
            .unwrap()
        };
        assert!(check_evolution(&v1, &make_res_v2(7)).safe_to_release);
        assert!(!check_evolution(&v1, &make_res_v2(0)).safe_to_release);
    }

    #[test]
    fn round10_3_inherent_eq_takes_precedence_over_impl_eq_regardless_of_order() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("prec.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let inherent_block = "impl R {\n    pure fn eq(self, other R) Bool { true }\n}";
        let iface_block = "impl Eq for R {\n    pure fn eq(self, other R) Bool { false }\n}";

        for (order_name, first, second) in [
            ("inherent_first", inherent_block, iface_block),
            ("impl_eq_first", iface_block, inherent_block),
        ] {
            for (op_name, cond) in [("method_eq", "a.eq(a)"), ("op_eq", "a == a")] {
                let make_v2 = |expected: i64| {
                    parse(&format!(
                        r#"
import std.evolve
pub record R {{ x Int }}
{first}
{second}

pub pure fn compute() Int {{
    let a = R {{ x = 1 }}
    if {cond} {{ 7 }} else {{ 0 }}
}}

@evolve.schema("prec.Box")
pub record Box {{
    @evolve.field(1) v Int
    @evolve.field(2) flag Int where self == {expected}
}}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{
        Box@v2 {{ v = o.v, flag = compute() }}
    }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{
        Box@v1 {{ v = n.v }}
    }}
"#
                    ))
                    .unwrap()
                };
                assert!(
                    check_evolution(&v1, &make_v2(7)).safe_to_release,
                    "inherent eq must beat impl Eq ({order_name}, {op_name}) -> 7"
                );
                assert!(
                    !check_evolution(&v1, &make_v2(0)).safe_to_release,
                    "inherent eq must reject impl Eq result 0 ({order_name}, {op_name})"
                );
            }
        }
    }

    #[test]
    fn round10_4_lensless_added_field_default_coerced_to_declared_field_type() {
        let v1 = parse(
            r#"
import std.evolve
impl Eq for Int {
    pure fn eq(self, other Int) Bool { true }
}

impl Eq for Int64 {
    pure fn eq(self, other Int64) Bool { self > 0 }
}

@evolve.schema("def.Item")
pub record Item {
    @evolve.field(1) id Int
}
"#,
        )
        .unwrap();

        // Untyped literal default `= 0` on `flag Int64 where self.eq(self)` MUST evaluate
        // `self.eq(self)` using `Int64.eq` (`0 > 0` == false) and reject release!
        let v2_bad_default = parse(
            r#"
import std.evolve
impl Eq for Int {
    pure fn eq(self, other Int) Bool { true }
}

impl Eq for Int64 {
    pure fn eq(self, other Int64) Bool { self > 0 }
}

@evolve.schema("def.Item")
pub record Item {
    @evolve.field(1) id Int
    @evolve.field(2) flag Int64 where self.eq(self) = 0
}
"#,
        )
        .unwrap();
        let rep_bad = check_evolution(&v1, &v2_bad_default);
        assert!(
            !rep_bad.safe_to_release,
            "default `= 0` on `flag Int64 where self.eq(self)` must be coerced to Int64 and rejected: {:?}",
            rep_bad
        );

        // Positive control: default `= 1` satisfies `Int64.eq` (`1 > 0` == true) -> passes!
        let v2_ok_default = parse(
            r#"
import std.evolve
impl Eq for Int {
    pure fn eq(self, other Int) Bool { true }
}

impl Eq for Int64 {
    pure fn eq(self, other Int64) Bool { self > 0 }
}

@evolve.schema("def.Item")
pub record Item {
    @evolve.field(1) id Int
    @evolve.field(2) flag Int64 where self.eq(self) = 1
}
"#,
        )
        .unwrap();
        assert!(check_evolution(&v1, &v2_ok_default).safe_to_release);
    }

    #[test]
    fn round10_5_container_and_tuple_args_enforce_inner_integer_width_compat() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("cont.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        // 1. Passing `Option[Int64]` to `Option[Int8]` MUST fail (both `Some(1)` and `None`)!
        let make_opt_v2 = |arg_ty: &str, init: &str| {
            parse(&format!(
                r#"
import std.evolve
pub pure fn take_opt(x Option[Int8]) Int {{
    match x {{
        Some(v) => v as Int
        None => 0
    }}
}}

pub pure fn compute() Int {{
    let a {arg_ty} = {init}
    take_opt(a)
}}

@evolve.schema("cont.Box")
pub record Box {{
    @evolve.field(1) v Int
    @evolve.field(2) out Int where self >= 0
}}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{ Box@v2 {{ v = o.v, out = compute() }} }}
@evolve.allow_loss(n.out)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
            ))
            .unwrap()
        };
        assert!(!check_evolution(&v1, &make_opt_v2("Option[Int64]", "Some(1)")).safe_to_release);
        assert!(!check_evolution(&v1, &make_opt_v2("Option[Int64]", "None")).safe_to_release);
        // Untyped literal `Some(1)` infers `Option[Int]`, NOT `Option[Int8]` (matches E0205).
        assert!(!check_evolution(&v1, &make_opt_v2("Option[Int8]", "Some(1)")).safe_to_release);
        assert!(check_evolution(&v1, &make_opt_v2("Option[Int8]", "Some(1 as Int8)")).safe_to_release);

        // 2. Passing `(Int64, Int)` or untyped `(1, 2)` to `(Int8, Int)` MUST fail; `(1 as Int8, 2)` MUST pass!
        let make_tup_v2 = |arg_ty: &str, init: &str| {
            parse(&format!(
                r#"
import std.evolve
pub pure fn take_tup(p (Int8, Int)) Int {{
    (p.0 as Int) + p.1
}}

pub pure fn compute() Int {{
    let t {arg_ty} = {init}
    take_tup(t)
}}

@evolve.schema("cont.Box")
pub record Box {{
    @evolve.field(1) v Int
    @evolve.field(2) out Int where self == 3
}}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{ Box@v2 {{ v = o.v, out = compute() }} }}
@evolve.allow_loss(n.out)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
            ))
            .unwrap()
        };
        assert!(!check_evolution(&v1, &make_tup_v2("(Int64, Int)", "(1, 2)")).safe_to_release);
        assert!(!check_evolution(&v1, &make_tup_v2("(Int8, Int)", "(1, 2)")).safe_to_release);
        assert!(check_evolution(&v1, &make_tup_v2("(Int8, Int)", "(1 as Int8, 2)")).safe_to_release);
    }

    #[test]
    fn round10_6_helper_arg_uses_frontend_kind_for_compound_untyped_lhs_expr() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("arg.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let v2 = parse(
            r#"
import std.evolve
pub pure fn id_i8(x Int8) Int {
    x as Int
}

pub pure fn compute() Int {
    let a Int8 = 3
    id_i8((1 + 1) + a)
}

@evolve.schema("arg.Box")
pub record Box {
    @evolve.field(1) v Int
    @evolve.field(2) out Int where self == 5
}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {
        Box@v2 { v = o.v, out = compute() }
    }
@evolve.allow_loss(n.out)
pub pure fn down(n Box@v2) Box@v1 {
        Box@v1 { v = n.v }
    }
"#,
        )
        .unwrap();
        let rep = check_evolution(&v1, &v2);
        assert!(
            rep.safe_to_release,
            "passing `(1 + 1) + (a: Int8)` to `id_i8(x Int8)` must succeed matching JIT & AOT: {:?}",
            rep
        );
    }

    #[test]
    fn round11_1_if_branch_merge_adopts_then_scalar_signedness_and_reinterprets_bits() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("ifsign.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let make_v2 = |if_expr: &str, expected: i64| {
            parse(&format!(
                r#"
import std.evolve
pub pure fn compute(v Int) Int {{
    let a = (-1) as UInt64
    let b = (0 + 0) + a
    if ({if_expr}) > 0 {{ 7 }} else {{ 0 }}
}}

@evolve.schema("ifsign.Box")
pub record Box {{
    @evolve.field(1) v Int
    @evolve.field(2) flag Int where self == {expected}
}}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{ Box@v2 {{ v = o.v, flag = compute(o.v) }} }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
            ))
            .unwrap()
        };

        // `if false { a: UInt64 } else { b: Int }` adopts `UInt64` signedness -> `u64::MAX > 0` = `true` -> `7`!
        assert!(check_evolution(&v1, &make_v2("if false { a } else { b }", 7)).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2("if false { a } else { b }", 0)).safe_to_release);

        // Swapped: `if false { b: Int } else { a: UInt64 }` adopts `Int` signedness -> `-1 > 0` = `false` -> `0`!
        assert!(check_evolution(&v1, &make_v2("if false { b } else { a }", 0)).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2("if false { b } else { a }", 7)).safe_to_release);

        // Symbolic condition: both branches carry `0xFFFF_FFFF_FFFF_FFFF`, interpreted per `then` branch!
        assert!(check_evolution(&v1, &make_v2("if v > 0 { a } else { b }", 7)).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2("if v > 0 { a } else { b }", 0)).safe_to_release);
        assert!(check_evolution(&v1, &make_v2("if v > 0 { b } else { a }", 0)).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2("if v > 0 { b } else { a }", 7)).safe_to_release);
    }

    #[test]
    fn round11_2_nested_match_preserves_option_and_result_alias_payload_type() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("nestmatch.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let make_opt_v2 = |expected: i64| {
            parse(&format!(
                r#"
import std.evolve
pub record R {{ x Int }}
pub type RR = R
impl Eq for R {{ pure fn eq(self, other R) Bool {{ false }} }}
impl Eq for RR {{ pure fn eq(self, other RR) Bool {{ true }} }}

pub pure fn pick(k Int, p Option[RR]) Int {{
    let b R = R {{ x = 4 }}
    let c = match k {{
        1 => match p {{
            Some(z) => z
            _ => b
        }}
        _ => b
    }}
    if c.eq(c) {{ 7 }} else {{ 0 }}
}}

@evolve.schema("nestmatch.Box")
pub record Box {{
    @evolve.field(1) v Int
    @evolve.field(2) flag Int where self == {expected}
}}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{ Box@v2 {{ v = o.v, flag = pick(2, None) }} }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
            ))
            .unwrap()
        };
        assert!(check_evolution(&v1, &make_opt_v2(7)).safe_to_release);
        assert!(!check_evolution(&v1, &make_opt_v2(0)).safe_to_release);

        let make_res_v2 = |expected: i64| {
            parse(&format!(
                r#"
import std.evolve
pub record R {{ x Int }}
pub type RR = R
impl Eq for R {{ pure fn eq(self, other R) Bool {{ false }} }}
impl Eq for RR {{ pure fn eq(self, other RR) Bool {{ true }} }}

pub pure fn pick(k Int, p Result[RR, Int]) Int {{
    let b R = R {{ x = 4 }}
    let c = match k {{
        1 => match p {{
            Ok(z) => z
            _ => b
        }}
        _ => b
    }}
    if c.eq(c) {{ 7 }} else {{ 0 }}
}}

@evolve.schema("nestmatch.Box")
pub record Box {{
    @evolve.field(1) v Int
    @evolve.field(2) flag Int where self == {expected}
}}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{ Box@v2 {{ v = o.v, flag = pick(2, Err(5)) }} }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
            ))
            .unwrap()
        };
        assert!(check_evolution(&v1, &make_res_v2(7)).safe_to_release);
        assert!(!check_evolution(&v1, &make_res_v2(0)).safe_to_release);
    }

    #[test]
    fn round11_3_multiple_interfaces_providing_eq_follow_declaration_order() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("twoiface.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let other_impl = "impl Other for R { pure fn eq(self, other R) Bool { true } }";
        let eq_impl = "impl Eq for R { pure fn eq(self, other R) Bool { false } }";

        for (order_name, impls, expected, wrong) in [
            ("other_first", format!("{other_impl}\n{eq_impl}"), 7, 0),
            ("eq_first", format!("{eq_impl}\n{other_impl}"), 0, 7),
        ] {
            for (op_name, cmp_expr) in [("method_eq", "a.eq(a)"), ("op_eq", "a == a")] {
                let make_v2 = |target: i64| {
                    parse(&format!(
                        r#"
import std.evolve
interface Other {{ fn eq(self, other Self) Bool }}
interface Eq {{ fn eq(self, other Self) Bool }}
pub record R {{ x Int }}
{impls}

pub pure fn compute() Int {{
    let a = R {{ x = 1 }}
    if {cmp_expr} {{ 7 }} else {{ 0 }}
}}

@evolve.schema("twoiface.Box")
pub record Box {{
    @evolve.field(1) v Int
    @evolve.field(2) flag Int where self == {target}
}}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{ Box@v2 {{ v = o.v, flag = compute() }} }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
                    ))
                    .unwrap()
                };
                assert!(
                    check_evolution(&v1, &make_v2(expected)).safe_to_release,
                    "two interfaces ({order_name}, {op_name}) must prove {expected}"
                );
                assert!(
                    !check_evolution(&v1, &make_v2(wrong)).safe_to_release,
                    "two interfaces ({order_name}, {op_name}) must reject {wrong}"
                );
            }
        }

        // Only `impl Other for R` (without `impl Eq`): `a.eq(a)` succeeds (7), `a == a` fails (E0505).
        let only_other_op = parse(
            r#"
import std.evolve
interface Other { fn eq(self, other Self) Bool }
pub record R { x Int }
impl Other for R { pure fn eq(self, other R) Bool { true } }
pub pure fn compute() Int { let a = R { x = 1 }; if a == a { 7 } else { 0 } }
@evolve.schema("twoiface.Box")
pub record Box { @evolve.field(1) v Int, @evolve.field(2) flag Int where self == 7 }
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 { Box@v2 { v = o.v, flag = compute() } }
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 { Box@v1 { v = n.v } }
"#,
        )
        .unwrap();
        assert!(!check_evolution(&v1, &only_other_op).safe_to_release);
    }

    #[test]
    fn round11_4_container_non_integer_type_arg_mismatch_rejected_even_on_inactive_variant() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("contty.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        // 1. `Option[Bool]` with `None` passed to `Option[Int8]` MUST be rejected (E0205).
        let opt_bool_to_i8 = parse(
            r#"
import std.evolve
pub pure fn take_opt(x Option[Int8]) Int {
    match x {
        Some(v) => v as Int
        None => 0
    }
}
pub pure fn compute() Int {
    let a Option[Bool] = None
    take_opt(a)
}
@evolve.schema("contty.Box")
pub record Box { @evolve.field(1) v Int, @evolve.field(2) out Int }
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 { Box@v2 { v = o.v, out = compute() } }
@evolve.allow_loss(n.out)
pub pure fn down(n Box@v2) Box@v1 { Box@v1 { v = n.v } }
"#,
        )
        .unwrap();
        assert!(!check_evolution(&v1, &opt_bool_to_i8).safe_to_release);

        // 2. `Result[Int8, Text]` with `Ok(1 as Int8)` passed to `Result[Int8, Bool]` MUST be rejected (E0205).
        let res_text_to_bool = parse(
            r#"
import std.evolve
pub pure fn take_res(r Result[Int8, Bool]) Int {
    match r {
        Ok(v) => v as Int
        Err(_) => 0
    }
}
pub pure fn compute() Int {
    let r Result[Int8, Text] = Ok(1 as Int8)
    take_res(r)
}
@evolve.schema("contty.Box")
pub record Box { @evolve.field(1) v Int, @evolve.field(2) out Int }
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 { Box@v2 { v = o.v, out = compute() } }
@evolve.allow_loss(n.out)
pub pure fn down(n Box@v2) Box@v1 { Box@v1 { v = n.v } }
"#,
        )
        .unwrap();
        assert!(!check_evolution(&v1, &res_text_to_bool).safe_to_release);

        // 3. Positive control: matching `Result[Int8, Bool]` with `Ok(1 as Int8)` passes!
        let res_ok = parse(
            r#"
import std.evolve
pub pure fn take_res(r Result[Int8, Bool]) Int {
    match r {
        Ok(v) => v as Int
        Err(_) => 0
    }
}
pub pure fn compute() Int {
    let r Result[Int8, Bool] = Ok(1 as Int8)
    take_res(r)
}
@evolve.schema("contty.Box")
pub record Box { @evolve.field(1) v Int, @evolve.field(2) out Int where self == 1 }
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 { Box@v2 { v = o.v, out = compute() } }
@evolve.allow_loss(n.out)
pub pure fn down(n Box@v2) Box@v1 { Box@v1 { v = n.v } }
"#,
        )
        .unwrap();
        assert!(check_evolution(&v1, &res_ok).safe_to_release);
    }

    #[test]
    fn round11_5_compound_int_expr_equality_and_let_bound_narrow_arg_enforce_e0205() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("eqint.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let make_v2 = |body: &str, expected: i64| {
            parse(&format!(
                r#"
import std.evolve
pub pure fn compute() Int {{
{body}
}}
@evolve.schema("eqint.Box")
pub record Box {{
    @evolve.field(1) v Int
    @evolve.field(2) flag Int where self == {expected}
}}
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{ Box@v2 {{ v = o.v, flag = compute() }} }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
            ))
            .unwrap()
        };

        // `b = (0 + 0) + a` infers `Int`; `b == a` and `((0 + 0) + a) == a` MUST fail (E0205)!
        assert!(
            !check_evolution(
                &v1,
                &make_v2("let a = (-1) as UInt64\nlet b = (0 + 0) + a\nif b == a { 7 } else { 0 }", 7)
            )
            .safe_to_release
        );
        assert!(
            !check_evolution(
                &v1,
                &make_v2("let a = (-1) as UInt64\nif ((0 + 0) + a) == a { 7 } else { 0 }", 7)
            )
            .safe_to_release
        );

        // Positive controls: explicit `(b as UInt64) == a` and single-literal `(0 + a) == a` pass -> 7!
        assert!(
            check_evolution(
                &v1,
                &make_v2(
                    "let a = (-1) as UInt64\nlet b = (0 + 0) + a\nif (b as UInt64) == a { 7 } else { 0 }",
                    7
                )
            )
            .safe_to_release
        );
        assert!(
            check_evolution(
                &v1,
                &make_v2("let a = (-1) as UInt64\nif (0 + a) == a { 7 } else { 0 }", 7)
            )
            .safe_to_release
        );

        // `let b = (1 + 1) + a` infers `Int`, so `id_i8(b)` MUST fail (E0205), while inline `id_i8((1 + 1) + a)` passes!
        let let_b_i8_bad = parse(
            r#"
import std.evolve
pub pure fn id_i8(x Int8) Int { x as Int }
pub pure fn compute() Int {
    let a Int8 = 3
    let b = (1 + 1) + a
    id_i8(b)
}
@evolve.schema("eqint.Box")
pub record Box { @evolve.field(1) v Int, @evolve.field(2) flag Int where self == 5 }
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 { Box@v2 { v = o.v, flag = compute() } }
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 { Box@v1 { v = n.v } }
"#,
        )
        .unwrap();
        assert!(!check_evolution(&v1, &let_b_i8_bad).safe_to_release);
    }

    #[test]
    fn round12_1_match_returning_tuple_adopts_element_alias_eq_type() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("tupmatch.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let make_v2 = |expected: i64| {
            parse(&format!(
                r#"
import std.evolve
interface Eq {{ fn eq(self, other Self) Bool }}
pub record R {{ x Int }}
pub type RR = R
impl Eq for R {{ pure fn eq(self, other R) Bool {{ false }} }}
impl Eq for RR {{ pure fn eq(self, other RR) Bool {{ true }} }}

pub pure fn pick(p Option[RR]) Int {{
    let b R = R {{ x = 4 }}
    let t = match p {{
        Some(z) => (z, 1)
        _ => (b, 1)
    }}
    if t.0.eq(t.0) {{ 7 }} else {{ 0 }}
}}

@evolve.schema("tupmatch.Box")
pub record Box {{
    @evolve.field(1) v Int
    @evolve.field(2) flag Int where self == {expected}
}}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{ Box@v2 {{ v = o.v, flag = pick(None) }} }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
            ))
            .unwrap()
        };
        assert!(check_evolution(&v1, &make_v2(7)).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2(0)).safe_to_release);
    }

    #[test]
    fn round12_2_if_typed_none_else_some_b_preserves_option_alias_payload_on_match() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("ifopt.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let make_v2 = |cond: &str, expected: i64| {
            parse(&format!(
                r#"
import std.evolve
interface Eq {{ fn eq(self, other Self) Bool }}
pub record R {{ x Int }}
pub type RR = R
impl Eq for R {{ pure fn eq(self, other R) Bool {{ false }} }}
impl Eq for RR {{ pure fn eq(self, other RR) Bool {{ true }} }}

pub pure fn pick(v Int) Int {{
    let a Option[RR] = None
    let b R = R {{ x = 4 }}
    let t = if {cond} {{ a }} else {{ Some(b) }}
    match t {{
        Some(x) => if x.eq(x) {{ 7 }} else {{ 0 }}
        None => 7
    }}
}}

@evolve.schema("ifopt.Box")
pub record Box {{
    @evolve.field(1) v Int
    @evolve.field(2) flag Int where self == {expected}
}}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{ Box@v2 {{ v = o.v, flag = pick(o.v) }} }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
            ))
            .unwrap()
        };
        // Static `false`: `adopt_source_ty` aligns `Some(b)` payload to `RR`!
        assert!(check_evolution(&v1, &make_v2("false", 7)).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2("false", 0)).safe_to_release);
        // Symbolic condition: `merge_sym` + `match_pattern` align `Some(b)` payload to `RR`!
        assert!(check_evolution(&v1, &make_v2("v > 0", 7)).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2("v > 0", 0)).safe_to_release);
    }

    #[test]
    fn round12_3_match_first_arm_let_tuple_destructure_preserves_alias_eq() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("lettup.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let make_v2 = |expected: i64| {
            parse(&format!(
                r#"
import std.evolve
interface Eq {{ fn eq(self, other Self) Bool }}
pub record R {{ x Int }}
pub type RR = R
impl Eq for R {{ pure fn eq(self, other R) Bool {{ false }} }}
impl Eq for RR {{ pure fn eq(self, other RR) Bool {{ true }} }}

pub pure fn pick(p Option[RR]) Int {{
    let b R = R {{ x = 4 }}
    let c = match p {{
        Some(z) => {{
            let (inner, _i) = (z, 1)
            inner
        }}
        _ => b
    }}
    if c.eq(c) {{ 7 }} else {{ 0 }}
}}

@evolve.schema("lettup.Box")
pub record Box {{
    @evolve.field(1) v Int
    @evolve.field(2) flag Int where self == {expected}
}}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{ Box@v2 {{ v = o.v, flag = pick(None) }} }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
            ))
            .unwrap()
        };
        assert!(check_evolution(&v1, &make_v2(7)).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2(0)).safe_to_release);
    }

    #[test]
    fn round12_4_pure_helper_return_type_enforces_static_compatibility() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("retchk.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        // 1. Scalar return mismatch: `Int64` returned as `Int8` MUST fail (E0205).
        let scalar_bad = parse(
            r#"
import std.evolve
pub pure fn f(x Int64) Int8 { x }
pub pure fn compute() Int { f(7 as Int64) as Int }
@evolve.schema("retchk.Box")
pub record Box { @evolve.field(1) v Int, @evolve.field(2) out Int where self == 7 }
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 { Box@v2 { v = o.v, out = compute() } }
@evolve.allow_loss(n.out)
pub pure fn down(n Box@v2) Box@v1 { Box@v1 { v = n.v } }
"#,
        )
        .unwrap();
        assert!(!check_evolution(&v1, &scalar_bad).safe_to_release);

        // 2. Tuple return mismatch: `(Int64, Int)` returned as `(Int8, Int)` MUST fail (E0205).
        let tup_bad = parse(
            r#"
import std.evolve
pub pure fn f(x Int64) (Int8, Int) { (x, 1) }
pub pure fn compute() Int { (f(7 as Int64).0 as Int) }
@evolve.schema("retchk.Box")
pub record Box { @evolve.field(1) v Int, @evolve.field(2) out Int where self == 7 }
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 { Box@v2 { v = o.v, out = compute() } }
@evolve.allow_loss(n.out)
pub pure fn down(n Box@v2) Box@v1 { Box@v1 { v = n.v } }
"#,
        )
        .unwrap();
        assert!(!check_evolution(&v1, &tup_bad).safe_to_release);

        // 3. Container return mismatch: `Option[Bool]` (None) returned as `Option[Int8]` MUST fail (E0205).
        let opt_bad = parse(
            r#"
import std.evolve
pub pure fn f(x Option[Bool]) Option[Int8] { x }
pub pure fn compute() Int {
    let a Option[Bool] = None
    match f(a) { Some(v) => v as Int  None => 0 }
}
@evolve.schema("retchk.Box")
pub record Box { @evolve.field(1) v Int, @evolve.field(2) out Int where self == 0 }
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 { Box@v2 { v = o.v, out = compute() } }
@evolve.allow_loss(n.out)
pub pure fn down(n Box@v2) Box@v1 { Box@v1 { v = n.v } }
"#,
        )
        .unwrap();
        assert!(!check_evolution(&v1, &opt_bad).safe_to_release);

        // 4. Positive controls: explicit cast & untyped literal return pass!
        let ok_ret = parse(
            r#"
import std.evolve
pub pure fn f(x Int64) Int8 { x as Int8 }
pub pure fn g() Int8 { 7 }
pub pure fn compute() Int { (f(3 as Int64) as Int) + (g() as Int) }
@evolve.schema("retchk.Box")
pub record Box { @evolve.field(1) v Int, @evolve.field(2) out Int where self == 10 }
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 { Box@v2 { v = o.v, out = compute() } }
@evolve.allow_loss(n.out)
pub pure fn down(n Box@v2) Box@v1 { Box@v1 { v = n.v } }
"#,
        )
        .unwrap();
        assert!(check_evolution(&v1, &ok_ret).safe_to_release);
    }

    #[test]
    fn round12_5_user_enum_constructor_enforces_payload_arg_type_compat() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("enumarg.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let make_v2 = |arg_expr: &str| {
            parse(&format!(
                r#"
import std.evolve
pub enum Payload {{
    Value(Int8)
}}

pub pure fn compute() Int {{
    let p = Payload.Value({arg_expr})
    match p {{
        Value(x) => x as Int
    }}
}}

@evolve.schema("enumarg.Box")
pub record Box {{
    @evolve.field(1) v Int
    @evolve.field(2) out Int where self == 7
}}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{ Box@v2 {{ v = o.v, out = compute() }} }}
@evolve.allow_loss(n.out)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
            ))
            .unwrap()
        };

        assert!(!check_evolution(&v1, &make_v2("7 as Int64")).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2("7")).safe_to_release);
        assert!(check_evolution(&v1, &make_v2("7 as Int8")).safe_to_release);
    }

    #[test]
    fn round12_6_match_argument_propagates_expected_narrow_int_kind() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("matchi8.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let v2_ok = parse(
            r#"
import std.evolve
pub pure fn id_i8(v Int8) Int { v as Int }
pub pure fn compute() Int {
    id_i8(match true {
        true => 3
        _ => 4
    })
}

@evolve.schema("matchi8.Box")
pub record Box {
    @evolve.field(1) v Int
    @evolve.field(2) out Int where self == 3
}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 { Box@v2 { v = o.v, out = compute() } }
@evolve.allow_loss(n.out)
pub pure fn down(n Box@v2) Box@v1 { Box@v1 { v = n.v } }
"#,
        )
        .unwrap();
        assert!(check_evolution(&v1, &v2_ok).safe_to_release);

        // Negative control: first arm explicitly `Int64` MUST still be rejected (E0205).
        let v2_bad = parse(
            r#"
import std.evolve
pub pure fn id_i8(v Int8) Int { v as Int }
pub pure fn compute() Int {
    id_i8(match false {
        true => 3 as Int64
        _ => 4
    })
}

@evolve.schema("matchi8.Box")
pub record Box {
    @evolve.field(1) v Int
    @evolve.field(2) out Int where self == 4
}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 { Box@v2 { v = o.v, out = compute() } }
@evolve.allow_loss(n.out)
pub pure fn down(n Box@v2) Box@v1 { Box@v1 { v = n.v } }
"#,
        )
        .unwrap();
        assert!(!check_evolution(&v1, &v2_bad).safe_to_release);
    }

    #[test]
    fn round13_1_mismatched_record_types_in_const_if_and_single_arm_match_fail_closed() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("recmix.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        // 1. `if false { A } else { B }` -> `.a` MUST fail closed (neither 4 nor 3 may pass!).
        let make_if_v2 = |cond: &str, then_expr: &str, else_expr: &str, target: i64| {
            parse(&format!(
                r#"
import std.evolve
pub record A {{ a Int, b Int }}
pub record B {{ b Int, a Int }}
pub pure fn compute() Int {{
    let q = if {cond} {{ {then_expr} }} else {{ {else_expr} }}
    q.a
}}
@evolve.schema("recmix.Box")
pub record Box {{ @evolve.field(1) v Int, @evolve.field(2) flag Int where self == {target} }}
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{ Box@v2 {{ v = o.v, flag = compute() }} }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
            ))
            .unwrap()
        };
        assert!(!check_evolution(&v1, &make_if_v2("false", "A { a = 1, b = 2 }", "B { b = 3, a = 4 }", 4)).safe_to_release);
        assert!(!check_evolution(&v1, &make_if_v2("false", "A { a = 1, b = 2 }", "B { b = 3, a = 4 }", 3)).safe_to_release);
        assert!(!check_evolution(&v1, &make_if_v2("true", "A { a = 1, b = 2 }", "B { b = 3, a = 4 }", 1)).safe_to_release);
        // Positive control: both branches return `A` -> 4 passes!
        assert!(check_evolution(&v1, &make_if_v2("false", "A { a = 1, b = 2 }", "A { a = 4, b = 3 }", 4)).safe_to_release);

        // 2. Single-reachable-arm `match` returning `A` on dead arm and `B` on live arm MUST fail closed!
        let make_match_v2 = |arm2: &str, target: i64| {
            parse(&format!(
                r#"
import std.evolve
pub record A {{ a Int, b Int }}
pub record B {{ b Int, a Int }}
pub pure fn compute() Int {{
    let q = match 2 {{
        1 => A {{ a = 1, b = 2 }}
        _ => {arm2}
    }}
    q.a
}}
@evolve.schema("recmix.Box")
pub record Box {{ @evolve.field(1) v Int, @evolve.field(2) flag Int where self == {target} }}
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{ Box@v2 {{ v = o.v, flag = compute() }} }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
            ))
            .unwrap()
        };
        assert!(!check_evolution(&v1, &make_match_v2("B { b = 3, a = 4 }", 4)).safe_to_release);
        assert!(!check_evolution(&v1, &make_match_v2("B { b = 3, a = 4 }", 3)).safe_to_release);
        assert!(check_evolution(&v1, &make_match_v2("A { a = 4, b = 3 }", 4)).safe_to_release);
    }

    #[test]
    fn round13_2_some_alias_in_then_branch_is_not_overwritten_by_else_option_base() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("somefirst.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let make_v2 = |target: i64| {
            parse(&format!(
                r#"
import std.evolve
interface Eq {{ fn eq(self, other Self) Bool }}
pub record R {{ x Int }}
pub type RR = R
impl Eq for R {{ pure fn eq(self, other R) Bool {{ false }} }}
impl Eq for RR {{ pure fn eq(self, other RR) Bool {{ true }} }}

pub pure fn pick(k Bool, a RR, t Option[R]) Int {{
    let q = if k {{ Some(a) }} else {{ t }}
    match q {{
        Some(x) => if x.eq(x) {{ 7 }} else {{ 0 }}
        None => 7
    }}
}}

@evolve.schema("somefirst.Box")
pub record Box {{
    @evolve.field(1) v Int
    @evolve.field(2) flag Int where self == {target}
}}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{
        let a RR = R {{ x = 1 }}
        let t Option[R] = Some(R {{ x = 2 }})
        Box@v2 {{ v = o.v, flag = pick(o.v > 0, a, t) }}
    }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
            ))
            .unwrap()
        };
        assert!(check_evolution(&v1, &make_v2(7)).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2(0)).safe_to_release);
    }

    #[test]
    fn round13_3_let_tuple_explicit_type_annotation_preserved_in_dead_and_live_arms() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("lettupann.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let make_v2 = |ann: &str, call_arg: &str, target: i64| {
            parse(&format!(
                r#"
import std.evolve
interface Eq {{ fn eq(self, other Self) Bool }}
pub record R {{ x Int }}
pub type RR = R
impl Eq for R {{ pure fn eq(self, other R) Bool {{ false }} }}
impl Eq for RR {{ pure fn eq(self, other RR) Bool {{ true }} }}

pub pure fn pick(p Option[R]) Int {{
    let b R = R {{ x = 4 }}
    let c = match p {{
        Some(z) => {{
            let (inner, _i) ({ann}, Int) = (z, 1)
            inner
        }}
        _ => b
    }}
    if c.eq(c) {{ 7 }} else {{ 0 }}
}}

@evolve.schema("lettupann.Box")
pub record Box {{
    @evolve.field(1) v Int
    @evolve.field(2) flag Int where self == {target}
}}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{ Box@v2 {{ v = o.v, flag = pick({call_arg}) }} }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
            ))
            .unwrap()
        };
        // Dead first arm with explicit `(RR, Int)` annotation -> RR.eq -> 7!
        assert!(check_evolution(&v1, &make_v2("RR", "None", 7)).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2("RR", "None", 0)).safe_to_release);
        // Live first arm with explicit `(RR, Int)` annotation -> RR.eq -> 7!
        assert!(check_evolution(&v1, &make_v2("RR", "Some(R { x = 1 })", 7)).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2("RR", "Some(R { x = 1 })", 0)).safe_to_release);
        // Control: explicit `(R, Int)` annotation -> R.eq -> 0!
        assert!(check_evolution(&v1, &make_v2("R", "None", 0)).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2("R", "None", 7)).safe_to_release);
    }

    #[test]
    fn round13_4_builtin_option_and_result_constructors_enforce_arity() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("ctarity.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let make_v2 = |ctor_expr: &str, match_expr: &str| {
            parse(&format!(
                r#"
import std.evolve
pub pure fn compute() Int {{
    let q = {ctor_expr}
    {match_expr}
}}
@evolve.schema("ctarity.Box")
pub record Box {{ @evolve.field(1) v Int, @evolve.field(2) flag Int where self == 7 }}
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{ Box@v2 {{ v = o.v, flag = compute() }} }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
            ))
            .unwrap()
        };

        assert!(!check_evolution(&v1, &make_v2("Some(1, 2)", "match q { None => 0  _ => 7 }")).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2("Some()", "match q { None => 0  _ => 7 }")).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2("Ok(1, 2)", "match q { Err(_) => 0  _ => 7 }")).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2("Err()", "match q { Ok(_) => 0  _ => 7 }")).safe_to_release);
        assert!(check_evolution(&v1, &make_v2("Some(1)", "match q { None => 0  _ => 7 }")).safe_to_release);
    }

    #[test]
    fn round13_5_helper_return_propagates_expected_int8_through_bare_literal_lhs_and_compound_rhs() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("reti8.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let v2_ok = parse(
            r#"
import std.evolve
pub pure fn f() Int8 {
    let a Int8 = 3
    1 + ((1 + 1) + a)
}
pub pure fn compute() Int { f() as Int }
@evolve.schema("reti8.Box")
pub record Box { @evolve.field(1) v Int, @evolve.field(2) out Int where self == 6 }
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 { Box@v2 { v = o.v, out = compute() } }
@evolve.allow_loss(n.out)
pub pure fn down(n Box@v2) Box@v1 { Box@v1 { v = n.v } }
"#,
        )
        .unwrap();
        assert!(check_evolution(&v1, &v2_ok).safe_to_release);

        // Negative control: `1 + (a: Int64)` returned as `Int8` MUST still fail (E0205).
        let v2_bad = parse(
            r#"
import std.evolve
pub pure fn f() Int8 {
    let a Int64 = 3
    1 + a
}
pub pure fn compute() Int { f() as Int }
@evolve.schema("reti8.Box")
pub record Box { @evolve.field(1) v Int, @evolve.field(2) out Int where self == 4 }
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 { Box@v2 { v = o.v, out = compute() } }
@evolve.allow_loss(n.out)
pub pure fn down(n Box@v2) Box@v1 { Box@v1 { v = n.v } }
"#,
        )
        .unwrap();
        assert!(!check_evolution(&v1, &v2_bad).safe_to_release);
    }

    #[test]
    fn round14_1_uint64_match_negative_int_literal_matches_64bit_bit_pattern() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("u64pat.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let make_v2 = |ty_name: &str, target: i64| {
            parse(&format!(
                r#"
import std.evolve
pub pure fn compute() Int {{
    let a = (-1) as {ty_name}
    match a {{
        -1 => 7
        _ => 0
    }}
}}
@evolve.schema("u64pat.Box")
pub record Box {{ @evolve.field(1) v Int, @evolve.field(2) flag Int where self == {target} }}
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{ Box@v2 {{ v = o.v, flag = compute() }} }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
            ))
            .unwrap()
        };

        // `(-1) as UInt64` has bit-pattern `0xFFFF_FFFF_FFFF_FFFF`, matching `-1` in JIT & AOT -> 7!
        assert!(check_evolution(&v1, &make_v2("UInt64", 7)).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2("UInt64", 0)).safe_to_release);
        // `(-1) as UInt8` is zero-extended `255` (`0x0000_0000_0000_00FF`), does NOT match `-1` -> 0!
        assert!(check_evolution(&v1, &make_v2("UInt8", 0)).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2("UInt8", 7)).safe_to_release);
    }

    #[test]
    fn round14_2_result_if_branch_keeps_first_branch_any_without_stealing_else_alias() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("resany.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let make_v2 = |then_expr: &str, target: i64| {
            parse(&format!(
                r#"
import std.evolve
interface Eq {{ fn eq(self, other Self) Bool }}
pub record R {{ x Int }}
pub type RR = R
impl Eq for R {{ pure fn eq(self, other R) Bool {{ false }} }}
impl Eq for RR {{ pure fn eq(self, other RR) Bool {{ true }} }}

pub pure fn pick(k Bool, t Result[Int, RR]) Int {{
    let b R = R {{ x = 4 }}
    let q = if k {{ {then_expr} }} else {{ t }}
    let y = match q {{
        Err(v) => v
        _ => b
    }}
    if y.eq(y) {{ 7 }} else {{ 0 }}
}}

@evolve.schema("resany.Box")
pub record Box {{ @evolve.field(1) v Int, @evolve.field(2) flag Int where self == {target} }}
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{
        let rr RR = R {{ x = 1 }}
        let t Result[Int, RR] = Err(rr)
        Box@v2 {{ v = o.v, flag = pick(o.v > 0, t) }}
    }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
            ))
            .unwrap()
        };

        // Bare `Ok(1)` infers `Result[Int, Any]`, so `match q` skips `Err(v: Any)` and uses `b: R` -> 0!
        assert!(check_evolution(&v1, &make_v2("Ok(1)", 0)).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2("Ok(1)", 7)).safe_to_release);

        // Explicit `Result[Int, RR]` annotation preserves `RR` -> 7!
        let annotated = "{ let r Result[Int, RR] = Ok(1); r }";
        assert!(check_evolution(&v1, &make_v2(annotated, 7)).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2(annotated, 0)).safe_to_release);
    }

    #[test]
    fn round14_3_dead_match_arm_bitwise_exprs_preserve_static_int64_eq_and_unknown_fails_closed() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("bitarm.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        for arm_expr in ["z & z", "z | z", "z ^ z", "z << 0", "z >> 0", "~z", "1 & z"] {
            let make_v2 = |target: i64| {
                parse(&format!(
                    r#"
import std.evolve
interface Eq {{ fn eq(self, other Self) Bool }}
impl Eq for Int {{ pure fn eq(self, other Int) Bool {{ false }} }}
impl Eq for Int64 {{ pure fn eq(self, other Int64) Bool {{ true }} }}

pub pure fn pick(p Option[Int64]) Int {{
    let b Int = 1
    let y = match p {{
        Some(z) => {arm_expr}
        _ => b
    }}
    if y.eq(y) {{ 7 }} else {{ 0 }}
}}

@evolve.schema("bitarm.Box")
pub record Box {{ @evolve.field(1) v Int, @evolve.field(2) flag Int where self == {target} }}
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{ Box@v2 {{ v = o.v, flag = pick(None) }} }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
                ))
                .unwrap()
            };
            assert!(
                check_evolution(&v1, &make_v2(7)).safe_to_release,
                "dead arm `{arm_expr}` on Option[Int64] must select Int64.eq -> 7"
            );
            assert!(
                !check_evolution(&v1, &make_v2(0)).safe_to_release,
                "dead arm `{arm_expr}` on Option[Int64] must reject Int.eq -> 0"
            );
        }

        // Fail-closed check: an unrecognized expression in a dead first arm MUST fail closed,
        // never silently skipping to the second arm!
        let v2_unknown_arm = parse(
            r#"
import std.evolve
interface Eq { fn eq(self, other Self) Bool }
impl Eq for Int { pure fn eq(self, other Int) Bool { false } }
pub pure fn pick(p Option[Int64]) Int {
    let b Int = 1
    let y = match p {
        Some(z) => z.unknown_method()
        _ => b
    }
    if y.eq(y) { 7 } else { 0 }
}
@evolve.schema("bitarm.Box")
pub record Box { @evolve.field(1) v Int, @evolve.field(2) flag Int where self == 0 }
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 { Box@v2 { v = o.v, flag = pick(None) } }
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 { Box@v1 { v = n.v } }
"#,
        )
        .unwrap();
        assert!(!check_evolution(&v1, &v2_unknown_arm).safe_to_release);
    }

    #[test]
    fn round14_4_single_reachable_arm_match_rejects_mismatched_record_versions() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("vermix.E")
pub record E {
    @evolve.field(1) a Int
    @evolve.field(2) b Int
}
"#,
        )
        .unwrap();

        let make_v2 = |arm1_ver: &str| {
            parse(&format!(
                r#"
import std.evolve
@evolve.schema("vermix.E")
pub record E {{
    @evolve.field(2) b Int
    @evolve.field(1) a Int
}}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(o E@v1) E@v2 {{
        let p Option[Int] = None
        let q = match p {{
            Some(_) => E@{arm1_ver} {{ a = o.a, b = o.b }}
            _ => E@v2 {{ b = o.b, a = o.a }}
        }}
        E@v2 {{ b = q.b, a = q.a }}
    }}
pub pure fn down(n E@v2) E@v1 {{
        E@v1 {{ a = n.a, b = n.b }}
    }}
"#
            ))
            .unwrap()
        };

        assert!(!check_evolution(&v1, &make_v2("v1")).safe_to_release);
        assert!(check_evolution(&v1, &make_v2("v2")).safe_to_release);
    }

    #[test]
    fn round14_5_none_call_rejected_matching_e0201_e0207() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("nonecall.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let make_v2 = |init_expr: &str| {
            parse(&format!(
                r#"
import std.evolve
pub pure fn compute() Int {{
    let q Option[Int] = {init_expr}
    match q {{
        Some(x) => x
        None => 7
    }}
}}
@evolve.schema("nonecall.Box")
pub record Box {{ @evolve.field(1) v Int, @evolve.field(2) flag Int where self == 7 }}
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{ Box@v2 {{ v = o.v, flag = compute() }} }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
            ))
            .unwrap()
        };

        assert!(!check_evolution(&v1, &make_v2("None()")).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2("Option.None()")).safe_to_release);
        assert!(check_evolution(&v1, &make_v2("None")).safe_to_release);
    }

    #[test]
    fn round15_1_nested_match_preserves_static_any_from_result_err_binding() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("anynest.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let make_v2 = |target: i64| {
            parse(&format!(
                r#"
import std.evolve
interface Eq {{ fn eq(self, other Self) Bool }}
impl Eq for Int {{ pure fn eq(self, other Int) Bool {{ false }} }}
impl Eq for Int64 {{ pure fn eq(self, other Int64) Bool {{ true }} }}

pub pure fn pick(t Result[Int, Int64], p Option[Int]) Int {{
    let b Int = 1
    let q = if false {{ Ok(1) }} else {{ t }}
    let y = match q {{
        Err(v) => match p {{
            Some(_) => v
            _ => b
        }}
        _ => b
    }}
    if y.eq(y) {{ 7 }} else {{ 0 }}
}}

@evolve.schema("anynest.Box")
pub record Box {{ @evolve.field(1) v Int, @evolve.field(2) flag Int where self == {target} }}
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{
        let t Result[Int, Int64] = Err(5 as Int64)
        Box@v2 {{ v = o.v, flag = pick(t, None) }}
    }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
            ))
            .unwrap()
        };

        // `q` has static type `Result[Int, Any]`, so `Err(v)` binds `v: Any`; nested `match p`
        // skips `Some(_) => v` (Any) and selects `_ => b` (`Int`), dispatching `Int.eq` -> `0`!
        assert!(check_evolution(&v1, &make_v2(0)).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2(7)).safe_to_release);
    }

    #[test]
    fn round15_2_unversioned_v2_record_lit_rejected_when_mixed_with_v1_in_dead_match_arm() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("unvermix.E")
pub record E {
    @evolve.field(1) a Int
    @evolve.field(2) b Int
}
"#,
        )
        .unwrap();

        // Dead arm constructs `E@v1`, live arm constructs unversioned `E { ... }` (resolving to V2).
        // Must be rejected identically to `E@v1` vs `E@v2`!
        let make_v2 = |arm1: &str, arm2: &str| {
            parse(&format!(
                r#"
import std.evolve
@evolve.schema("unvermix.E")
pub record E {{
    @evolve.field(2) b Int
    @evolve.field(1) a Int
}}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(o E@v1) E@v2 {{
        let p Option[Int] = None
        let q = match p {{
            Some(_) => {arm1}
            _ => {arm2}
        }}
        E@v2 {{ b = q.b, a = q.a }}
    }}
pub pure fn down(n E@v2) E@v1 {{
        E@v1 {{ a = n.a, b = n.b }}
    }}
"#
            ))
            .unwrap()
        };

        assert!(!check_evolution(&v1, &make_v2("E@v1 { a = o.a, b = o.b }", "E { b = o.b, a = o.a }")).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2("E { b = o.b, a = o.a }", "E@v1 { a = o.a, b = o.b }")).safe_to_release);
        assert!(check_evolution(&v1, &make_v2("E@v2 { b = o.b, a = o.a }", "E { b = o.b, a = o.a }")).safe_to_release);
        assert!(check_evolution(&v1, &make_v2("E { b = o.b, a = o.a }", "E { b = o.b, a = o.a }")).safe_to_release);
    }

    #[test]
    fn round15_3_dead_match_arm_rejects_illegal_none_and_option_none_calls() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("deadnone.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let make_v2 = |dead_arm_expr: &str| {
            parse(&format!(
                r#"
import std.evolve
pub pure fn compute() Int {{
    let p Option[Int] = None
    let q = match p {{
        None => None
        Some(_) => {dead_arm_expr}
    }}
    match q {{ Some(x) => x  None => 7 }}
}}
@evolve.schema("deadnone.Box")
pub record Box {{ @evolve.field(1) v Int, @evolve.field(2) flag Int where self == 7 }}
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{ Box@v2 {{ v = o.v, flag = compute() }} }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
            ))
            .unwrap()
        };

        assert!(!check_evolution(&v1, &make_v2("None()")).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2("Option.None()")).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2("Some(1, 2)")).safe_to_release);
        assert!(check_evolution(&v1, &make_v2("None")).safe_to_release);
    }

    #[test]
    fn round15_4_explicitly_declared_pure_fn_none_is_resolved_and_called() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("fnnone.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let make_v2 = |target: i64| {
            parse(&format!(
                r#"
import std.evolve
pub pure fn None() Option[Int] {{ Some(7) }}
pub pure fn compute() Int {{
    let q = None()
    match q {{
        Some(x) => x
        None => 0
    }}
}}
@evolve.schema("fnnone.Box")
pub record Box {{ @evolve.field(1) v Int, @evolve.field(2) flag Int where self == {target} }}
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{ Box@v2 {{ v = o.v, flag = compute() }} }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
            ))
            .unwrap()
        };

        assert!(check_evolution(&v1, &make_v2(7)).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2(0)).safe_to_release);
    }

    #[test]
    fn round16_1_tuple_payload_preserves_static_any_in_nested_match() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("tupany.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let make_v2 = |target: i64| {
            parse(&format!(
                r#"
import std.evolve
interface Eq {{ fn eq(self, other Self) Bool }}
impl Eq for Int {{ pure fn eq(self, other Int) Bool {{ false }} }}
impl Eq for Int64 {{ pure fn eq(self, other Int64) Bool {{ true }} }}

pub pure fn pick(t Result[Int, (Int64, Int)], p Option[Int]) Int {{
    let b (Int, Int) = (1, 2)
    let q = if false {{ Ok(1) }} else {{ t }}
    let y = match q {{
        Err(v) => match p {{
            Some(_) => v
            _ => b
        }}
        _ => b
    }}
    if y.0.eq(y.0) {{ 7 }} else {{ 0 }}
}}

@evolve.schema("tupany.Box")
pub record Box {{ @evolve.field(1) v Int, @evolve.field(2) flag Int where self == {target} }}
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{
        let t Result[Int, (Int64, Int)] = Err((5 as Int64, 6))
        Box@v2 {{ v = o.v, flag = pick(t, None) }}
    }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
            ))
            .unwrap()
        };

        // `q` has static type `Result[Int, Any]`, so tuple payload `v` carries static `Any`;
        // inner `match p` skips `v` and adopts `b: (Int, Int)`, dispatching `Int.eq` -> `0`.
        assert!(check_evolution(&v1, &make_v2(0)).safe_to_release);
        assert!(!check_evolution(&v1, &make_v2(7)).safe_to_release);
    }

    #[test]
    fn round16_2_if_true_and_false_and_symbolic_fallback_when_then_is_any() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("ifany.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let make_v2 = |cond_expr: &str, target: i64| {
            parse(&format!(
                r#"
import std.evolve
interface Eq {{ fn eq(self, other Self) Bool }}
impl Eq for Int {{ pure fn eq(self, other Int) Bool {{ false }} }}
impl Eq for Int64 {{ pure fn eq(self, other Int64) Bool {{ true }} }}

pub pure fn pick(t Result[Int, Int64], p Option[Int], k Bool) Int {{
    let b Int64 = 3 as Int64
    let c Int = 1
    let q = if false {{ Ok(1) }} else {{ t }}
    let z = match q {{
        Err(v) => {{
            let y = if {cond_expr} {{ v }} else {{ b }}
            match p {{
                Some(_) => y
                _ => c
            }}
        }}
        _ => c
    }}
    if z.eq(z) {{ 7 }} else {{ 0 }}
}}

@evolve.schema("ifany.Box")
pub record Box {{ @evolve.field(1) v Int, @evolve.field(2) flag Int where self == {target} }}
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{
        let t Result[Int, Int64] = Err(5 as Int64)
        Box@v2 {{ v = o.v, flag = pick(t, None, o.v > 0) }}
    }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
            ))
            .unwrap()
        };

        // `if true/false/k { v: Any } else { b: Int64 }` infers `y: Int64`;
        // subsequent `match p { Some(_) => y, _ => c }` adopts `Int64.eq` -> `7`!
        for cond in ["true", "false", "k"] {
            assert!(
                check_evolution(&v1, &make_v2(cond, 7)).safe_to_release,
                "expected safe_to_release for cond={cond} with flag==7"
            );
            assert!(
                !check_evolution(&v1, &make_v2(cond, 0)).safe_to_release,
                "expected rejection for cond={cond} with flag==0"
            );
        }
    }

    #[test]
    fn round16_3_user_fn_shadowing_some_ok_err_keeps_compiler_static_type_inference() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("shadow.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let cases = [
            (
                "Some",
                r#"
pub pure fn Some(x Int) Option[Int64] { None }
pub pure fn compute() Int {
    let b Int64 = 1 as Int64
    let p = Some(7)
    let y = match p {
        Some(v) => v
        _ => b
    }
    if y.eq(y) { 7 } else { 0 }
}
"#,
            ),
            (
                "Ok",
                r#"
pub pure fn Ok(x Int) Result[Int64, Int] { Err(0) }
pub pure fn compute() Int {
    let b Int64 = 1 as Int64
    let p = Ok(7)
    let y = match p {
        Ok(v) => v
        _ => b
    }
    if y.eq(y) { 7 } else { 0 }
}
"#,
            ),
            (
                "Err",
                r#"
pub pure fn Err(x Int) Result[Int, Int64] { Ok(0) }
pub pure fn compute() Int {
    let b Int64 = 1 as Int64
    let p = Err(7)
    let y = match p {
        Err(v) => v
        _ => b
    }
    if y.eq(y) { 7 } else { 0 }
}
"#,
            ),
        ];

        for (label, fn_defs) in cases {
            let make_v2 = |target: i64| {
                parse(&format!(
                    r#"
import std.evolve
interface Eq {{ fn eq(self, other Self) Bool }}
impl Eq for Int {{ pure fn eq(self, other Int) Bool {{ false }} }}
impl Eq for Int64 {{ pure fn eq(self, other Int64) Bool {{ true }} }}
{fn_defs}
@evolve.schema("shadow.Box")
pub record Box {{ @evolve.field(1) v Int, @evolve.field(2) flag Int where self == {target} }}
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{ Box@v2 {{ v = o.v, flag = compute() }} }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
                ))
                .unwrap()
            };

            assert!(
                check_evolution(&v1, &make_v2(7)).safe_to_release,
                "{label}: unified user-fn precedence infers declared return type Option[Int64]/Result[...] so Int64.eq -> 7"
            );
            assert!(
                !check_evolution(&v1, &make_v2(0)).safe_to_release,
                "{label}: must reject Int.eq result 0"
            );
        }
    }

    #[test]
    fn round16_4_dead_arm_cast_and_annotated_let_and_ops_reject_illegal_calls() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("deadcast.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
        )
        .unwrap();

        let make_v2 = |dead_arm_expr: &str| {
            parse(&format!(
                r#"
import std.evolve
pub pure fn compute() Int {{
    let p Option[Int] = None
    match p {{
        None => 7
        Some(_) => {dead_arm_expr}
    }}
}}
@evolve.schema("deadcast.Box")
pub record Box {{ @evolve.field(1) v Int, @evolve.field(2) flag Int where self == 7 }}
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{ Box@v2 {{ v = o.v, flag = compute() }} }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
            ))
            .unwrap()
        };

        assert!(!check_evolution(&v1, &make_v2("None() as Int")).safe_to_release);
        assert!(
            !check_evolution(&v1, &make_v2("{ let q Option[Int] = Option.None(); 7 }"))
                .safe_to_release
        );
        assert!(
            !check_evolution(
                &v1,
                &make_v2("{ let (q, _) (Option[Int], Int) = (Option.None(), 1); 7 }")
            )
            .safe_to_release
        );
        assert!(
            !check_evolution(&v1, &make_v2("if None() == None { 7 } else { 7 }")).safe_to_release
        );
        assert!(
            !check_evolution(&v1, &make_v2("if !None() { 7 } else { 7 }")).safe_to_release
        );
        assert!(
            check_evolution(&v1, &make_v2("{ let q Option[Int] = None; 7 }")).safe_to_release
        );
    }

    #[test]
    fn round16_5_match_record_version_mismatch_rejected_regardless_of_dead_arm_position() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("verpos.E")
pub record E {
    @evolve.field(1) a Int
    @evolve.field(2) b Int
}
"#,
        )
        .unwrap();

        let make_v2 = |arm1: &str, arm2: &str| {
            parse(&format!(
                r#"
import std.evolve
@evolve.schema("verpos.E")
pub record E {{
    @evolve.field(2) b Int
    @evolve.field(1) a Int
}}

@evolve.migration(entity = "E", from = "v1", to = "v2", down = down)
pub pure fn up(o E@v1) E@v2 {{
        let p Option[Int] = None
        let q = match p {{
            None => {arm1}
            Some(_) => {arm2}
        }}
        E@v2 {{ b = q.b, a = q.a }}
    }}
pub pure fn down(n E@v2) E@v1 {{
        E@v1 {{ a = n.a, b = n.b }}
    }}
"#
            ))
            .unwrap()
        };

        // Reachable arm 1 is V2 (`E { ... }` or `E@v2 { ... }`), dead arm 2 is `E@v1 { ... }`!
        assert!(
            !check_evolution(
                &v1,
                &make_v2("E { b = o.b, a = o.a }", "E@v1 { a = o.a, b = o.b }")
            )
            .safe_to_release
        );
        assert!(
            !check_evolution(
                &v1,
                &make_v2("E@v2 { b = o.b, a = o.a }", "E@v1 { a = o.a, b = o.b }")
            )
            .safe_to_release
        );
        // Valid controls where both arms are V2 must pass.
        assert!(
            check_evolution(
                &v1,
                &make_v2("E { b = o.b, a = o.a }", "E@v2 { b = o.b, a = o.a }")
            )
            .safe_to_release
        );
        assert!(
            check_evolution(
                &v1,
                &make_v2("E { b = o.b, a = o.a }", "E { b = o.b, a = o.a }")
            )
            .safe_to_release
        );
    }

    #[test]
    fn pure_fn_migration_attribute_registration_verified_end_to_end() {
        let v1 = parse(
            r#"
import std.evolve
@evolve.schema("billing.Order")
pub record Order {
    @evolve.field(1) amount Int64 where self >= 0
}
"#,
        )
        .unwrap();

        // 1. Positive control: pure `upgrade` + `downgrade` registered via `@evolve.migration(...)`
        //    WITHOUT any `evolution` DSL block!
        let v2_ok = parse(
            r#"
import std.evolve
@evolve.schema("billing.Order")
pub record Order {
    @evolve.field(1) amount Int64 where self > 0
    @evolve.field(2) note   Option[Text] = None
}

pub enum OrderArchive {
    WasZero,
    Unchanged,
}

@evolve.migration(entity = "Order", from = "v1", to = "v2", down = downgrade_order, retain = ["note"])
pub pure fn upgrade_order(old Order@v1) (Order@v2, OrderArchive) {
    if old.amount == 0 {
        (Order@v2 { amount = 1, note = None }, WasZero)
    } else {
        (Order@v2 { amount = old.amount, note = None }, Unchanged)
    }
}

pub pure fn downgrade_order(cur Order@v2, mark OrderArchive) Order@v1 {
    match mark {
        WasZero if cur.amount == 1 => Order@v1 { amount = 0 }
        _ => Order@v1 { amount = cur.amount }
    }
}
"#,
        )
        .unwrap();
        let rep_ok = check_evolution(&v1, &v2_ok);
        assert!(
            rep_ok.safe_to_release,
            "valid @evolve.migration pure fn registration must pass: {:?}",
            rep_ok
        );
        let lens = rep_ok.entities[0].lens_verified.as_ref().unwrap();
        assert!(lens.totality_proved && lens.roundtrip_proved);

        // 2. Negative control: buggy downgrade forgets WasZero case -> Z3 counterexample!
        let v2_buggy = parse(
            r#"
import std.evolve
@evolve.schema("billing.Order")
pub record Order {
    @evolve.field(1) amount Int64 where self > 0
    @evolve.field(2) note   Option[Text] = None
}

pub enum OrderArchive {
    WasZero,
    Unchanged,
}

@evolve.migration(entity = "Order", from = "v1", to = "v2", down = downgrade_order, retain = ["note"])
pub pure fn upgrade_order(old Order@v1) (Order@v2, OrderArchive) {
    if old.amount == 0 {
        (Order@v2 { amount = 1, note = None }, WasZero)
    } else {
        (Order@v2 { amount = old.amount, note = None }, Unchanged)
    }
}

pub pure fn downgrade_order(cur Order@v2, mark OrderArchive) Order@v1 {
    Order@v1 { amount = cur.amount }
}
"#,
        )
        .unwrap();
        let rep_bad = check_evolution(&v1, &v2_buggy);
        assert!(
            !rep_bad.safe_to_release,
            "buggy @evolve.migration downgrade must be rejected: {:?}",
            rep_bad
        );
        assert!(!rep_bad.entities[0].lens_verified.as_ref().unwrap().roundtrip_proved);

        // 3. Negative control: impure `@evolve.migration` function must fail closed!
        let v2_impure = parse(
            r#"
import std.evolve
@evolve.schema("billing.Order")
pub record Order {
    @evolve.field(1) amount Int64 where self > 0
}

@evolve.migration(entity = "Order", from = "v1", to = "v2", down = downgrade_order)
pub fn upgrade_order(old Order@v1) Order@v2 {
    Order@v2 { amount = old.amount + 1 }
}

pub pure fn downgrade_order(cur Order@v2) Order@v1 {
    Order@v1 { amount = cur.amount - 1 }
}
"#,
        )
        .unwrap();
        let rep_impure = check_evolution(&v1, &v2_impure);
        assert!(
            !rep_impure.safe_to_release,
            "impure @evolve.migration fn must fail closed: {:?}",
            rep_impure
        );
    }
}
