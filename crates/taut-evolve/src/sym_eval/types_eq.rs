use super::*;

impl<'a> LensEval<'a> {
    /// Runs `f` with a fresh obligation buffer and returns the conjunction of all obligations
    /// emitted, restoring the outer `safety_obligations` and `path_cond`.
    pub(crate) fn collect_obligations<F>(&mut self, f: F) -> Result<String, String>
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
    pub(crate) fn check_value_against_type(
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

    pub(crate) fn check_record_value(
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

    pub(crate) fn format_sym_val(&self, ce: &BTreeMap<String, String>, val: &SymVal) -> Option<String> {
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

    pub(crate) fn format_record_counterexample(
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

    pub(crate) fn sym_eq(&mut self, a: &SymVal, b: &SymVal) -> Result<String, String> {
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
    pub(crate) fn sym_eq_with_allow_loss(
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
    pub(crate) fn reinterpret_branch_int(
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
    pub(crate) fn enum_variant_payload_tys(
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
    pub(crate) fn merge_decl_ty(primary: Option<TypeExpr>, fallback: Option<TypeExpr>) -> Option<TypeExpr> {
        match primary {
            Some(p) if !matches!(&p, TypeExpr::Named { name, .. } if name == "Any") => Some(p),
            _ => fallback,
        }
    }

    /// Returns true if `val`'s top-level static type is `Any`.
    pub(crate) fn is_sym_static_any(val: &SymVal) -> bool {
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
    pub(crate) fn adopt_source_ty(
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

    pub(crate) fn adopt_static_ty(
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

    pub(crate) fn sym_source_ty(val: &SymVal) -> Option<String> {
        match val {
            SymVal::Scalar { source_ty, .. }
            | SymVal::Record { source_ty, .. }
            | SymVal::Enum { source_ty, .. }
            | SymVal::Tuple { source_ty, .. } => source_ty.clone(),
        }
    }

    pub(crate) fn sym_static_ty(val: &SymVal) -> Option<TypeExpr> {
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
    pub(crate) fn bind_pattern_static_tys(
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

}
