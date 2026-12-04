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

    /// Runs `f` with a fresh obligation buffer and returns the conjunction of all obligations
    /// emitted, restoring the outer `safety_obligations` and `path_cond`.
    pub(super) fn collect_obligations<F>(&mut self, f: F) -> Result<String, String>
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
    pub(super) fn check_value_against_type(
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

    pub(super) fn check_record_value(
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

    pub(super) fn format_sym_val(&self, ce: &BTreeMap<String, String>, val: &SymVal) -> Option<String> {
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

    pub(super) fn format_record_counterexample(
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

    pub(super) fn sym_eq(&mut self, a: &SymVal, b: &SymVal) -> Result<String, String> {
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
    pub(super) fn sym_eq_with_allow_loss(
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
    pub(super) fn reinterpret_branch_int(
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
    pub(super) fn enum_variant_payload_tys(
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
    pub(super) fn merge_decl_ty(primary: Option<TypeExpr>, fallback: Option<TypeExpr>) -> Option<TypeExpr> {
        match primary {
            Some(p) if !matches!(&p, TypeExpr::Named { name, .. } if name == "Any") => Some(p),
            _ => fallback,
        }
    }

    /// Returns true if `val`'s top-level static type is `Any`.
    pub(super) fn is_sym_static_any(val: &SymVal) -> bool {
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
    pub(super) fn adopt_source_ty(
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

    pub(super) fn adopt_static_ty(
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

    pub(super) fn sym_source_ty(val: &SymVal) -> Option<String> {
        match val {
            SymVal::Scalar { source_ty, .. }
            | SymVal::Record { source_ty, .. }
            | SymVal::Enum { source_ty, .. }
            | SymVal::Tuple { source_ty, .. } => source_ty.clone(),
        }
    }

    pub(super) fn sym_static_ty(val: &SymVal) -> Option<TypeExpr> {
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
    pub(super) fn bind_pattern_static_tys(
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
    pub(super) fn infer_expr_static_ty(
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
    pub(super) fn check_branch_static_types_compat(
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

    pub(super) fn merge_sym(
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
    pub(super) fn merge_sym_inner(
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

    pub(super) fn eval_source_eq(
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
    pub(super) fn eval_method_eq(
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

    pub(super) fn eval_custom_eq_entry(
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
    pub(super) fn eval_const_untyped_int(expr: &Expr) -> Option<i128> {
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

    pub(super) fn is_nonneg_untyped_int_expr(expr: &Expr) -> bool {
        Self::eval_const_untyped_int(expr).is_some_and(|v| v >= 0)
    }

    /// Matches `checker.rs::is_untyped_int_expr` so untyped integer literals/expressions adopt the
    /// peer operand's integer width while explicitly typed mixed-width operands fail with E0205 parity.
    pub(super) fn is_untyped_int_expr(expr: &Expr) -> bool {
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

    pub(super) fn sym_frontend_int_kind(v: &SymVal) -> Option<ScalarKind> {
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
    pub(super) fn reinterpret_int_term(term: &str, from_kind: ScalarKind, to_kind: ScalarKind) -> String {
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
    pub(super) fn types_static_compat(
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
    pub(super) fn expr_adopts_expected_int_kind(expr: &Expr, pk: ScalarKind) -> bool {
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
    pub(super) fn check_param_type_compat(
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

    pub(super) fn check_int_operand_compat(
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

    pub(super) fn eval_block(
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

    pub(super) fn expect_bool(v: &SymVal) -> Result<String, String> {
        match v {
            SymVal::Scalar {
                sort: ScalarSort::Bool,
                term,
                ..
            } => Ok(term.clone()),
            _ => Err("expected Bool expression in migration lens".into()),
        }
    }

    pub(super) fn expect_int(v: &SymVal) -> Result<String, String> {
        match v {
            SymVal::Scalar {
                sort: ScalarSort::Int(_),
                term,
                ..
            } => Ok(term.clone()),
            _ => Err("expected Int expression in migration lens".into()),
        }
    }

    pub(super) fn checked_integer(&mut self, operand: &SymVal, term: String) -> Result<SymVal, String> {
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

    pub(super) fn require(&mut self, condition: String) {
        self.safety_obligations
            .push(format!("(=> {} {condition})", self.path_cond));
    }

    pub(super) fn eval_entry(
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

    pub(super) fn eval_helper(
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

    pub(super) fn eval_expr(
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
    pub(super) fn match_pattern(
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

    pub(super) fn eval_match(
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

pub(super) trait DrainCompat<K, V> {
    fn drain_filter_compat(&mut self) -> Vec<(K, V)>;
}

impl<K: Ord, V> DrainCompat<K, V> for BTreeMap<K, V> {
    fn drain_filter_compat(&mut self) -> Vec<(K, V)> {
        std::mem::take(self).into_iter().collect()
    }
}

