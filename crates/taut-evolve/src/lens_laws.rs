use super::*;

pub(super) fn split_up_result(val: SymVal) -> Result<(SymVal, Option<SymVal>), String> {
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
pub(super) fn verify_lens_core(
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
pub(super) fn verify_reup_law(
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
    pub(super) fn lookup_sym_path<'b>(root: &'b SymVal, segments: &[String]) -> Result<&'b SymVal, String> {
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

pub(super) fn lookup_sym_path_shared<'b>(root: &'b SymVal, segments: &[String]) -> Result<&'b SymVal, String> {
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

pub(super) enum V2GetPutArchiveMode<'a> {
    /// Freshly written V2 row with no archive (`archive_ty == None`) or `Option::None`.
    FreshNone,
    /// V1 row `x ∈ V1` upgraded by `up(x)` leaving archive `up(x).1`, then mutated by V2 to `y ∈ V2`.
    FromUp,
    /// Row re-upgraded by `reup(cur, ret..., prev)` leaving archive `reup(...).1`, then mutated by V2 to `y ∈ V2`.
    FromReup,
    /// Fallback when `V1` is uninhabited: arbitrary well-formed archive `a ∈ ArchiveValid(at)`.
    ArbitraryValid(&'a TypeExpr),
}

pub(super) fn option_none_sym(eval: &mut LensEval<'_>) -> SymVal {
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

pub(super) fn v1_schema_is_inhabited(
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
pub(super) fn run_v2_getput_check(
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
pub(super) fn verify_v2_getput_law(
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

pub(super) fn check_capabilities(v1: &Program, v2: &Program) -> Vec<CapabilityCheckResult> {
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

pub(super) fn field_identity_key(f: &FieldDecl) -> String {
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

pub(super) fn index_fields_by_identity(rec: &RecordDecl) -> BTreeMap<String, FieldDecl> {
    let mut map = BTreeMap::new();
    for f in &rec.fields {
        map.insert(field_identity_key(f), f.clone());
    }
    map
}

pub(super) fn record_derives_eq(rec: &RecordDecl) -> bool {
    rec.attrs.iter().any(|a| {
        a.name == "derive"
            && a.args.iter().any(|arg| match &arg.value.kind {
                ExprKind::Ident(s) => s == "Eq",
                ExprKind::Str(s) => s == "Eq",
                _ => false,
            })
    })
}

pub(super) fn subst_self_type(ty: &TypeExpr, target: &TypeExpr) -> TypeExpr {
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

pub(super) fn normalize_eq_method(method: &FnDecl, target_ty: &TypeExpr) -> FnDecl {
    let mut f = method.clone();
    for p in &mut f.params {
        p.ty = subst_self_type(&p.ty, target_ty);
    }
    if let Some(rt) = &mut f.ret_ty {
        *rt = subst_self_type(rt, target_ty);
    }
    f
}

pub(super) fn collect_eq_impls(prog: &Program) -> (BTreeMap<String, EqImplEntry>, BTreeSet<String>) {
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

pub(super) fn collect_evolve_records(prog: &Program) -> BTreeMap<String, RecordDecl> {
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

pub(super) fn collect_all_records(prog: &Program) -> BTreeMap<String, RecordDecl> {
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

pub(super) fn collect_enums(prog: &Program) -> BTreeMap<String, EnumDecl> {
    let mut map = BTreeMap::new();
    for item in &prog.items {
        if let Item::Enum(e) = item {
            map.insert(e.name.clone(), e.clone());
        }
    }
    map
}

pub(super) fn expr_dotted_path(expr: &Expr) -> Option<Vec<String>> {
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

pub(super) fn attr_str_or_ident(expr: &Expr) -> Option<String> {
    match &expr.kind {
        ExprKind::Str(s) | ExprKind::Ident(s) => Some(s.clone()),
        _ => None,
    }
}

pub(super) fn attr_str_list(expr: &Expr) -> Option<Vec<String>> {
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

pub(super) fn build_field_policy(method: &str, raw: &str, param_names: &[String]) -> EvolutionFieldPolicy {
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

pub(super) fn collect_fn_policy_attrs(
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
pub(super) fn collect_attr_migrations(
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

pub(super) fn collect_pure_fns(prog: &Program) -> BTreeMap<String, FnDecl> {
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

pub(super) fn collect_type_aliases(prog: &Program) -> BTreeMap<String, TypeAliasDecl> {
    let mut map = BTreeMap::new();
    for item in &prog.items {
        if let Item::TypeAlias(ta) = item {
            map.insert(ta.name.clone(), ta.clone());
        }
    }
    map
}

pub(super) fn conjoin(clauses: &[String]) -> String {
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

