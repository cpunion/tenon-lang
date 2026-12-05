use super::*;

#[derive(Debug, Clone)]
pub(super) enum SymVal {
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

pub(super) struct LensEval<'a> {
    pub(super) v1_defs: TypeDefs<'a>,
    pub(super) v2_defs: TypeDefs<'a>,
    pub(super) v1_ver: Option<&'a str>,
    pub(super) v2_ver: Option<&'a str>,
    /// True ONLY while executing `down` (which bridges V2 -> V1 and may construct unversioned
    /// V1 nested records). Always `false` in `up`, `reup`, V2 pure helpers, and `impl Eq`.
    pub(super) allow_v1_unversioned_records: bool,
    pub(super) vars: BTreeMap<String, SmtSort>,
    pub(super) extra_premises: Vec<String>,
    /// Safety and refinement proof obligations collected under current branch path condition.
    pub(super) safety_obligations: Vec<String>,
    pub(super) path_cond: String,
    /// Deterministic Int tags keyed by `(enum_name, variant_name)`.
    pub(super) variant_tags: BTreeMap<(String, String), i64>,
    pub(super) tag_names: BTreeMap<i64, String>,
    pub(super) next_tag: i64,
    pub(super) active_helpers: BTreeSet<String>,
    /// All declared enum names and their variant names across V1 and V2 (for constructor lookup).
    pub(super) known_enum_variants: BTreeMap<String, BTreeSet<String>>,
    /// Reverse index: short variant name -> all enums declaring it (for unqualified resolution).
    pub(super) variant_owners: BTreeMap<String, BTreeSet<String>>,
}

impl<'a> LensEval<'a> {
    pub(super) fn new(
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

    pub(super) fn tag_of(&mut self, enum_name: &str, variant_name: &str) -> i64 {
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

    pub(super) fn resolve_unqualified_variant(&self, short: &str) -> Result<Option<String>, String> {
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
    pub(super) fn fresh_var(&mut self, sort: SmtSort) -> String {
        let name = format!("lens_input_{}", self.vars.len());
        self.vars.insert(name.clone(), sort);
        name
    }

    pub(super) fn ensure_type_modeled(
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

    pub(super) fn fresh_sym_for_type(
        &mut self,
        ty: &TypeExpr,
        defs: TypeDefs<'_>,
    ) -> Result<SymVal, String> {
        self.fresh_sym_for_type_inner(ty, defs, &mut BTreeSet::new())
    }

    pub(super) fn fresh_sym_for_type_inner(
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
    pub(super) fn fresh_sym_for_union_type(
        &mut self,
        ty1: &TypeExpr,
        v1_defs: TypeDefs<'_>,
        ty2: &TypeExpr,
        v2_defs: TypeDefs<'_>,
    ) -> Result<(SymVal, SymVal), String> {
        self.fresh_sym_for_union_type_inner(ty1, v1_defs, ty2, v2_defs, &mut BTreeSet::new())
    }

    pub(super) fn fresh_sym_for_union_type_inner(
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
    pub(super) fn coerce_sym_to_type(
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
    pub(super) fn splice_v1_write_into_v2(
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

    pub(super) fn fresh_sym_for_record(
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

    pub(super) fn fresh_sym_for_record_inner(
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

}

mod compat_merge;
mod eval;
mod types_eq;
pub(super) use eval::DrainCompat;
