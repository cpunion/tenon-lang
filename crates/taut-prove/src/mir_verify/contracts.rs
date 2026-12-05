use super::*;

pub(super) fn mir_ty_to_scalar_spec(ty: MirType) -> Result<ScalarSpec, String> {
    match ty {
        MirType::Int => Ok(ScalarSpec::Int { bits: 64, signed: true }),
        MirType::Bool => Ok(ScalarSpec::Bool),
        other => Err(format!(
            "MIR type `{:?}` is outside Milestone-3 scalar subset",
            other
        )),
    }
}

pub(super) fn encode_cast_int_smt(ov: &str, bits: u8, signed: bool) -> Result<String, String> {
    match (bits, signed) {
        (64, true) => Ok(ov.to_string()),
        (8, false) => Ok(format!("(mod {} 256)", ov)),
        (16, false) => Ok(format!("(mod {} 65536)", ov)),
        (32, false) => Ok(format!("(mod {} 4294967296)", ov)),
        (8, true) => Ok(format!(
            "(let ((__cm (mod {} 256))) (ite (>= __cm 128) (- __cm 256) __cm))",
            ov
        )),
        (16, true) => Ok(format!(
            "(let ((__cm (mod {} 65536))) (ite (>= __cm 32768) (- __cm 65536) __cm))",
            ov
        )),
        (32, true) => Ok(format!(
            "(let ((__cm (mod {} 4294967296))) (ite (>= __cm 2147483648) (- __cm 4294967296) __cm))",
            ov
        )),
        _ => Err(format!(
            "unsupported CastInt({}, signed={}) in Milestone-3 MIR verifier",
            bits, signed
        )),
    }
}

/// Declares fresh SMT constant(s) for `shape` with prefix `sym_prefix`, asserting exact integer
/// range bounds and registering every scalar variable in `model_vars`.
pub(super) fn declare_shape_symbols(
    sym_prefix: &str,
    shape: &MirValShape,
    decls: &mut Vec<String>,
    assertions: &mut Vec<String>,
    model_vars: &mut BTreeMap<String, SmtSort>,
    assert_bounds: bool,
) -> SymVal {
    match shape {
        MirValShape::Scalar(spec) => {
            let sym = sym_prefix.to_string();
            decls.push(format!("(declare-const {} {})", sym, spec.smt_ty()));
            if assert_bounds {
                if let Some((lo, hi)) = spec.int_bounds_smt() {
                    assertions.push(format!(
                        "(assert (and (>= {} {}) (<= {} {})))",
                        sym, lo, sym, hi
                    ));
                }
            }
            model_vars.insert(sym.clone(), spec.smt_sort());
            SymVal::Scalar(sym)
        }
        MirValShape::Record { name, fields } => {
            let mut fsyms = BTreeMap::new();
            for (fname, &spec) in fields {
                let fsym = format!("{}__fld__{}", sym_prefix, smt_ident(fname));
                decls.push(format!("(declare-const {} {})", fsym, spec.smt_ty()));
                if assert_bounds {
                    if let Some((lo, hi)) = spec.int_bounds_smt() {
                        assertions.push(format!(
                            "(assert (and (>= {} {}) (<= {} {})))",
                            fsym, lo, fsym, hi
                        ));
                    }
                }
                model_vars.insert(fsym.clone(), spec.smt_sort());
                fsyms.insert(fname.clone(), fsym);
            }
            SymVal::Record {
                name: name.clone(),
                fields: fsyms,
            }
        }
    }
}

/// Merges a slice of `(edge_cond, SymVal)` pairs under `rc_sym` for a given `MirValShape`.
/// Reuses identical SMT terms directly and declares per-field scalar merges for differing records.
#[allow(clippy::too_many_arguments)]
pub(super) fn merge_sym_vals(
    sym_prefix: &str,
    rc_sym: &str,
    shape: &MirValShape,
    edges: &[(&str, &SymVal)],
    decls: &mut Vec<String>,
    assertions: &mut Vec<String>,
) -> Result<SymVal, String> {
    if edges.is_empty() {
        return Err("cannot merge empty edge list".into());
    }
    let first = edges[0].1;
    if edges.iter().all(|(_, v)| *v == first) {
        return Ok(first.clone());
    }
    match shape {
        MirValShape::Scalar(spec) => {
            let mut pairs: Vec<(&str, &str)> = Vec::with_capacity(edges.len());
            for &(ec, sv) in edges {
                let Some(s) = sv.as_scalar() else {
                    return Err("incompatible record/scalar merge".into());
                };
                pairs.push((ec, s));
            }
            let msym = sym_prefix.to_string();
            decls.push(format!("(declare-const {} {})", msym, spec.smt_ty()));
            let merged = build_ite_chain(&pairs);
            assertions.push(assert_under_cond(rc_sym, &format!("(= {} {})", msym, merged)));
            Ok(SymVal::Scalar(msym))
        }
        MirValShape::Record { name, fields } => {
            let mut merged_fields = BTreeMap::new();
            for (fname, &spec) in fields {
                let mut pairs: Vec<(&str, &str)> = Vec::with_capacity(edges.len());
                for &(ec, sv) in edges {
                    let SymVal::Record { name: rname, fields: rfs } = sv else {
                        return Err(format!("expected record `{}` in CFG merge", name));
                    };
                    if rname != name {
                        return Err(format!("mismatched record types `{}` vs `{}` in CFG merge", name, rname));
                    }
                    let Some(fval) = rfs.get(fname) else {
                        return Err(format!("missing field `{}` on record `{}` in CFG merge", fname, name));
                    };
                    pairs.push((ec, fval.as_str()));
                }
                let first_f = pairs[0].1;
                if pairs.iter().all(|&(_, fv)| fv == first_f) {
                    merged_fields.insert(fname.clone(), first_f.to_string());
                } else {
                    let fsym = format!("{}__fld__{}", sym_prefix, smt_ident(fname));
                    decls.push(format!("(declare-const {} {})", fsym, spec.smt_ty()));
                    let merged = build_ite_chain(&pairs);
                    assertions.push(assert_under_cond(rc_sym, &format!("(= {} {})", fsym, merged)));
                    merged_fields.insert(fname.clone(), fsym);
                }
            }
            Ok(SymVal::Record {
                name: name.clone(),
                fields: merged_fields,
            })
        }
    }
}

pub(super) fn unify_mir_val_shapes(shapes: &[&MirValShape]) -> Result<MirValShape, String> {
    let Some(first) = shapes.first() else {
        return Err("empty shape list in CFG merge".into());
    };
    if shapes.iter().all(|s| *s == *first) {
        return Ok((*first).clone());
    }
    // If all are Int scalars (possibly differing widths), widen to signed 64-bit Int.
    if shapes
        .iter()
        .all(|s| matches!(s, MirValShape::Scalar(ScalarSpec::Int { .. })))
    {
        return Ok(MirValShape::Scalar(ScalarSpec::Int { bits: 64, signed: true }));
    }
    Err(format!("incompatible shapes in CFG merge: {:?}", shapes))
}

pub(super) fn is_declared_loop_backedge(
    mf: &MirFunction,
    loop_by_hdr: &BTreeMap<usize, usize>,
    from_bb: usize,
    to_bb: usize,
) -> Option<usize> {
    let &loop_idx = loop_by_hdr.get(&to_bb)?;
    if mf.loops[loop_idx]
        .loop_blocks
        .contains(&BlockId(from_bb as u32))
    {
        Some(loop_idx)
    } else {
        None
    }
}

/// Validates structured `while` loop metadata and computes a topological order of blocks after
/// removing declared loop backedges (`u ∈ loop_blocks -> loop.hdr_bb`). Rejects nested loops,
/// side-effecting loop conditions, missing `decreases`, and any unstructured CFG cycle.
pub(super) fn topological_order_without_backedges(
    mf: &MirFunction,
) -> Result<(Vec<usize>, BTreeMap<usize, usize>), String> {
    let mut loop_by_hdr: BTreeMap<usize, usize> = BTreeMap::new();
    let mut all_loop_blocks: BTreeSet<BlockId> = BTreeSet::new();
    for (li, lp) in mf.loops.iter().enumerate() {
        if lp.has_nested_loop {
            return Err("nested `while` loop not supported in Milestone-2 MIR verifier".into());
        }
        if lp.cond_has_side_effect_or_exit {
            return Err("`while` condition with side effects or early exit not supported in Milestone-2 MIR verifier".into());
        }
        if lp.decreases.is_none() {
            return Err("`while` loop without explicit `decreases` clause not supported in Milestone-2 MIR verifier".into());
        }
        let hdr_idx = lp.hdr_bb.0 as usize;
        if loop_by_hdr.insert(hdr_idx, li).is_some() {
            return Err("duplicate loop header block in MIR".into());
        }
        for &b in &lp.loop_blocks {
            if !all_loop_blocks.insert(b) {
                return Err("overlapping loop blocks not supported in Milestone-2 MIR verifier".into());
            }
        }
    }

    let n = mf.blocks.len();
    let mut indeg = vec![0usize; n];
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (bi, bb) in mf.blocks.iter().enumerate() {
        for (target, _) in terminator_edges(&bb.term) {
            let ti = target.0 as usize;
            if ti < n {
                if is_declared_loop_backedge(mf, &loop_by_hdr, bi, ti).is_some() {
                    continue;
                }
                adj[bi].push(ti);
                indeg[ti] += 1;
            }
        }
    }
    let mut q = VecDeque::new();
    for (bi, &d) in indeg.iter().enumerate() {
        if d == 0 {
            q.push_back(bi);
        }
    }
    let mut order = Vec::with_capacity(n);
    while let Some(u) = q.pop_front() {
        order.push(u);
        for &v in &adj[u] {
            indeg[v] -= 1;
            if indeg[v] == 0 {
                q.push_back(v);
            }
        }
    }
    if order.len() != n {
        return Err("unstructured cyclic CFG not supported in Milestone-2 MIR verifier".into());
    }
    Ok((order, loop_by_hdr))
}

pub(super) fn encode_wrap64_add(lv: &str, rv: &str) -> String {
    format!(
        "(let ((__wraw (+ {lv} {rv}))) (ite (> __wraw {max}) (- __wraw {modv}) (ite (< __wraw {min}) (+ __wraw {modv}) __wraw)))",
        lv = lv,
        rv = rv,
        min = I64_MIN_SMT,
        max = I64_MAX_SMT,
        modv = I64_MOD_SMT
    )
}

pub(super) fn encode_wrap64_sub(lv: &str, rv: &str) -> String {
    format!(
        "(let ((__wraw (- {lv} {rv}))) (ite (> __wraw {max}) (- __wraw {modv}) (ite (< __wraw {min}) (+ __wraw {modv}) __wraw)))",
        lv = lv,
        rv = rv,
        min = I64_MIN_SMT,
        max = I64_MAX_SMT,
        modv = I64_MOD_SMT
    )
}

pub(super) fn encode_wrap64_neg(ov: &str) -> String {
    format!(
        "(ite (= {ov} {min}) {min} (- {ov}))",
        ov = ov,
        min = I64_MIN_SMT
    )
}

pub(super) fn conjoin_cond(a: &str, b: &str) -> String {
    if a == "true" {
        b.to_string()
    } else if b == "true" {
        a.to_string()
    } else {
        format!("(and {} {})", a, b)
    }
}

pub(super) fn assert_under_cond(rc: &str, formula: &str) -> String {
    if rc == "true" {
        format!("(assert {})", formula)
    } else {
        format!("(assert (=> {} {}))", rc, formula)
    }
}

/// Lexical scope for contract/predicate encoding.
/// - `AliasDecl` NEVER sees function parameters, preventing capture of global constants in type aliases.
/// - `FnContract` resolves `requires`/`ensures`, call-site contracts, and inline parameter predicates.
/// - `LoopSpec` resolves `invariant`/`decreases` strictly by lexical `LocalSlot` identity via `entry_var_map`.
#[derive(Clone, Copy)]
pub(super) enum ContractScope<'a> {
    AliasDecl {
        self_val: Option<(&'a SymVal, &'a MirValShape)>,
        global_consts: &'a BTreeMap<String, &'a ConstDecl>,
    },
    FnContract {
        params: &'a BTreeMap<String, (SymVal, MirValShape)>,
        global_consts: &'a BTreeMap<String, &'a ConstDecl>,
        result_val: Option<(&'a SymVal, &'a MirValShape)>,
        self_val: Option<(&'a SymVal, &'a MirValShape)>,
    },
    LoopSpec {
        entry_var_map: &'a BTreeMap<String, String>,
        locals: &'a BTreeMap<String, SymVal>,
        local_shapes: &'a BTreeMap<String, MirValShape>,
        global_consts: &'a BTreeMap<String, &'a ConstDecl>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CallPrecondKind {
    AliasParamPred,
    InlineParamPred,
    Requires,
    NarrowArgRange,
}

/// Identifies the exact obligation and expression/instruction site of a division/modulo check
/// so concrete-trace confirmation ONLY confirms a `Refuted` counterexample when the concrete
/// execution faults at the SAME source division site (never at a different loop/expression!).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum DivOrigin {
    EntryAliasPred(usize),
    EntryInlinePred(usize),
    EntryRequires(usize),
    LoopInvBase { loop_idx: usize, inv_idx: usize },
    LoopInvIter { loop_idx: usize, inv_idx: usize },
    LoopInvStep { loop_idx: usize, inv_idx: usize },
    LoopDecPre { loop_idx: usize },
    LoopDecPost { loop_idx: usize },
    MirInst { bb: usize, inst_idx: usize },
    CallPrecond {
        bb: usize,
        inst_idx: usize,
        kind: CallPrecondKind,
        idx: usize,
    },
    CallPostcond {
        bb: usize,
        inst_idx: usize,
    },
    Ensures,
    ReturnAliasPred,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct DivCheckSite {
    pub(super) origin: DivOrigin,
    pub(super) span_start: usize,
    pub(super) span_end: usize,
}

pub(super) struct TaggedDivCheck {
    pub(super) guard: String,
    pub(super) lhs: String,
    pub(super) denom: String,
    pub(super) site: DivCheckSite,
}

pub(super) fn tag_contract_divs(
    raw: &[(String, String, String, usize, usize)],
    origin: DivOrigin,
) -> Vec<TaggedDivCheck> {
    raw.iter()
        .map(|(guard, lhs, denom, span_start, span_end)| TaggedDivCheck {
            guard: guard.clone(),
            lhs: lhs.clone(),
            denom: denom.clone(),
            site: DivCheckSite {
                origin,
                span_start: *span_start,
                span_end: *span_end,
            },
        })
        .collect()
}

pub(super) fn div_site_matches(expected: DivCheckSite, actual: DivCheckSite) -> bool {
    if expected.span_start != actual.span_start || expected.span_end != actual.span_end {
        return false;
    }
    match (expected.origin, actual.origin) {
        (
            DivOrigin::LoopInvIter {
                loop_idx: el,
                inv_idx: ei,
            },
            DivOrigin::LoopInvBase {
                loop_idx: al,
                inv_idx: ai,
            }
            | DivOrigin::LoopInvStep {
                loop_idx: al,
                inv_idx: ai,
            },
        ) => el == al && ei == ai,
        (a, b) => a == b,
    }
}

/// Auxiliary arithmetic safety obligations collected while encoding contract/predicate expressions.
#[derive(Default)]
pub(super) struct ContractEncodeAcc {
    pub(super) mul_overflow_checks: Vec<(String, String, String)>,
    pub(super) div_checks: Vec<(String, String, String, usize, usize)>,
    pub(super) has_nonlinear: bool,
    pub(super) visiting_consts: BTreeSet<String>,
}

pub(super) struct EncodedContractVal {
    pub(super) val: SymVal,
    pub(super) shape: MirValShape,
    pub(super) is_int_lit: bool,
}

pub(super) fn encode_const_decl(
    c: &ConstDecl,
    global_consts: &BTreeMap<String, &ConstDecl>,
    type_aliases: &BTreeMap<String, &TypeAliasDecl>,
    records: &BTreeMap<String, &RecordDecl>,
    guard_cond: &str,
    acc: &mut ContractEncodeAcc,
) -> Result<EncodedContractVal, String> {
    let resolved = resolve_milestone3_type(&c.ty, type_aliases, records)?;
    if !acc.visiting_consts.insert(c.name.clone()) {
        return Err(format!("cyclic constant `{}` in Milestone-3 MIR verifier", c.name));
    }
    let scope = ContractScope::AliasDecl {
        self_val: None,
        global_consts,
    };
    let res = encode_contract_val(&c.value, scope, type_aliases, records, guard_cond, acc);
    acc.visiting_consts.remove(&c.name);
    let mut ev = res?;
    if let (MirValShape::Scalar(ScalarSpec::Int { bits, signed }), SymVal::Scalar(s)) =
        (&resolved.shape, &ev.val)
    {
        if *bits < 64 {
            let wrapped = encode_cast_int_smt(s, *bits, *signed)?;
            ev.val = SymVal::Scalar(wrapped);
        }
        ev.shape = resolved.shape;
    }
    Ok(ev)
}

pub(super) fn encode_contract_bool(
    e: &Expr,
    scope: ContractScope<'_>,
    type_aliases: &BTreeMap<String, &TypeAliasDecl>,
    records: &BTreeMap<String, &RecordDecl>,
    guard_cond: &str,
    acc: &mut ContractEncodeAcc,
) -> Result<String, String> {
    let ev = encode_contract_val(e, scope, type_aliases, records, guard_cond, acc)?;
    match (ev.shape, ev.val) {
        (MirValShape::Scalar(ScalarSpec::Bool), SymVal::Scalar(s)) => Ok(s),
        (other, _) => Err(format!(
            "boolean contract expression expected Bool, found {:?}",
            other
        )),
    }
}

pub(super) fn encode_contract_int(
    e: &Expr,
    scope: ContractScope<'_>,
    type_aliases: &BTreeMap<String, &TypeAliasDecl>,
    records: &BTreeMap<String, &RecordDecl>,
    guard_cond: &str,
    acc: &mut ContractEncodeAcc,
) -> Result<String, String> {
    let ev = encode_contract_val(e, scope, type_aliases, records, guard_cond, acc)?;
    match (ev.shape, ev.val) {
        (MirValShape::Scalar(ScalarSpec::Int { .. }), SymVal::Scalar(s)) => Ok(s),
        (other, _) => Err(format!(
            "integer contract expression expected Int, found {:?}",
            other
        )),
    }
}

/// Encodes a contract or refinement predicate using the EXACT SAME two's-complement integer and
/// flat-record semantics as the MIR body (`wrap64_*`, narrow `CastInt`, guarded `Mul` no-overflow
/// checks, and guarded `Div`/`Mod` safety checks).
pub(super) fn encode_contract_val(
    e: &Expr,
    scope: ContractScope<'_>,
    type_aliases: &BTreeMap<String, &TypeAliasDecl>,
    records: &BTreeMap<String, &RecordDecl>,
    guard_cond: &str,
    acc: &mut ContractEncodeAcc,
) -> Result<EncodedContractVal, String> {
    match &e.kind {
        ExprKind::Int(n) => {
            let s = if *n < 0 {
                format!("(- {})", -(*n as i128))
            } else {
                n.to_string()
            };
            Ok(EncodedContractVal {
                val: SymVal::Scalar(s),
                shape: MirValShape::Scalar(ScalarSpec::Int { bits: 64, signed: true }),
                is_int_lit: true,
            })
        }
        ExprKind::Bool(b) => Ok(EncodedContractVal {
            val: SymVal::Scalar(if *b { "true".into() } else { "false".into() }),
            shape: MirValShape::Scalar(ScalarSpec::Bool),
            is_int_lit: false,
        }),
        ExprKind::Ident(s) => match scope {
            ContractScope::AliasDecl { self_val, global_consts } => {
                if s == "self" {
                    if let Some((sv, sh)) = self_val {
                        return Ok(EncodedContractVal {
                            val: sv.clone(),
                            shape: sh.clone(),
                            is_int_lit: false,
                        });
                    }
                    return Err("`self` not bound in this declaration context".into());
                }
                if let Some(cdecl) = global_consts.get(s).copied() {
                    return encode_const_decl(cdecl, global_consts, type_aliases, records, guard_cond, acc);
                }
                Err(format!(
                    "type-alias predicate references non-constant identifier `{}` outside declaration scope",
                    s
                ))
            }
            ContractScope::FnContract {
                params,
                global_consts,
                result_val,
                self_val,
            } => {
                if s == "self" {
                    if let Some((sv, sh)) = self_val {
                        return Ok(EncodedContractVal {
                            val: sv.clone(),
                            shape: sh.clone(),
                            is_int_lit: false,
                        });
                    }
                    return Err("`self` not bound in this contract context".into());
                }
                if s == "result" {
                    if let Some((rv, rsh)) = result_val {
                        return Ok(EncodedContractVal {
                            val: rv.clone(),
                            shape: rsh.clone(),
                            is_int_lit: false,
                        });
                    }
                }
                if let Some((pv, psh)) = params.get(s) {
                    return Ok(EncodedContractVal {
                        val: pv.clone(),
                        shape: psh.clone(),
                        is_int_lit: false,
                    });
                }
                if let Some(cdecl) = global_consts.get(s).copied() {
                    return encode_const_decl(cdecl, global_consts, type_aliases, records, guard_cond, acc);
                }
                Err(format!(
                    "contract references unsupported/unknown identifier `{}`",
                    s
                ))
            }
            ContractScope::LoopSpec {
                entry_var_map,
                locals,
                local_shapes,
                global_consts,
            } => {
                if let Some(slot) = entry_var_map.get(s) {
                    if let (Some(sym), Some(sh)) = (locals.get(slot), local_shapes.get(slot)) {
                        return Ok(EncodedContractVal {
                            val: sym.clone(),
                            shape: sh.clone(),
                            is_int_lit: false,
                        });
                    }
                    return Err(format!(
                        "loop specification references local `{}` (slot `{}`) with uninitialized/unsupported value",
                        s, slot
                    ));
                }
                if let Some(cdecl) = global_consts.get(s).copied() {
                    return encode_const_decl(cdecl, global_consts, type_aliases, records, guard_cond, acc);
                }
                Err(format!(
                    "loop specification references unknown/out-of-scope identifier `{}`",
                    s
                ))
            }
        },
        ExprKind::Field { target, field } => {
            let tv = encode_contract_val(target, scope, type_aliases, records, guard_cond, acc)?;
            match (tv.val, tv.shape) {
                (
                    SymVal::Record { name, fields },
                    MirValShape::Record { fields: fshapes, .. },
                ) => {
                    let Some(fval) = fields.get(field) else {
                        return Err(format!("record `{}` has no field `{}` in contract", name, field));
                    };
                    let Some(&fspec) = fshapes.get(field) else {
                        return Err(format!("record `{}` field `{}` shape missing in contract", name, field));
                    };
                    Ok(EncodedContractVal {
                        val: SymVal::Scalar(fval.clone()),
                        shape: MirValShape::Scalar(fspec),
                        is_int_lit: false,
                    })
                }
                _ => Err(format!(
                    "field access `.{}` on non-record value in contract",
                    field
                )),
            }
        }
        ExprKind::RecordLit { name, fields, .. } => {
            let Some(rdecl) = records.get(name).copied() else {
                return Err(format!("unknown record `{}` in contract", name));
            };
            let MirValShape::Record { fields: expected_fields, .. } =
                resolve_flat_scalar_record(rdecl, type_aliases)?
            else {
                return Err(format!("record `{}` is not flat scalar", name));
            };
            if fields.len() != expected_fields.len() {
                return Err(format!(
                    "record literal `{}` in contract must supply all fields",
                    name
                ));
            }
            let mut fvals = BTreeMap::new();
            for (fnm, fex) in fields {
                let Some(&fspec) = expected_fields.get(fnm) else {
                    return Err(format!("unknown field `{}` on record `{}`", fnm, name));
                };
                let fv = encode_contract_val(fex, scope, type_aliases, records, guard_cond, acc)?;
                let Some(fs) = fv.val.as_scalar() else {
                    return Err(format!("non-scalar field `{}` in record literal `{}`", fnm, name));
                };
                let wrapped = match (fspec, fv.shape) {
                    (ScalarSpec::Int { bits, signed }, MirValShape::Scalar(ScalarSpec::Int { .. })) => {
                        if bits < 64 {
                            encode_cast_int_smt(fs, bits, signed)?
                        } else {
                            fs.to_string()
                        }
                    }
                    (ScalarSpec::Bool, MirValShape::Scalar(ScalarSpec::Bool)) => fs.to_string(),
                    _ => return Err(format!("type mismatch for field `{}` of `{}`", fnm, name)),
                };
                fvals.insert(fnm.clone(), wrapped);
            }
            Ok(EncodedContractVal {
                val: SymVal::Record {
                    name: name.clone(),
                    fields: fvals,
                },
                shape: MirValShape::Record {
                    name: name.clone(),
                    fields: expected_fields,
                },
                is_int_lit: false,
            })
        }
        ExprKind::Cast { expr: inner, ty } => {
            let (bits, signed) = resolve_unrefined_int_cast(ty, type_aliases)?;
            let iv = encode_contract_val(inner, scope, type_aliases, records, guard_cond, acc)?;
            match (iv.shape, iv.val) {
                (MirValShape::Scalar(ScalarSpec::Int { .. }), SymVal::Scalar(s)) => {
                    let cast_s = encode_cast_int_smt(&s, bits, signed)?;
                    Ok(EncodedContractVal {
                        val: SymVal::Scalar(cast_s),
                        shape: MirValShape::Scalar(ScalarSpec::Int { bits, signed }),
                        is_int_lit: false,
                    })
                }
                _ => Err("cast in contract requires integer operand".into()),
            }
        }
        ExprKind::Unary { op, expr: inner } => {
            let iv = encode_contract_val(inner, scope, type_aliases, records, guard_cond, acc)?;
            match (op, iv.shape, iv.val) {
                (UnOp::Neg, MirValShape::Scalar(ScalarSpec::Int { bits, signed }), SymVal::Scalar(s)) => {
                    let raw = encode_wrap64_neg(&s);
                    let fin = if bits < 64 {
                        encode_cast_int_smt(&raw, bits, signed)?
                    } else {
                        raw
                    };
                    Ok(EncodedContractVal {
                        val: SymVal::Scalar(fin),
                        shape: MirValShape::Scalar(ScalarSpec::Int { bits, signed }),
                        is_int_lit: false,
                    })
                }
                (UnOp::Not, MirValShape::Scalar(ScalarSpec::Bool), SymVal::Scalar(s)) => {
                    Ok(EncodedContractVal {
                        val: SymVal::Scalar(format!("(not {})", s)),
                        shape: MirValShape::Scalar(ScalarSpec::Bool),
                        is_int_lit: false,
                    })
                }
                (UnOp::BitNot, _, _) => Err("bitwise not not supported in Milestone-3 MIR verifier".into()),
                _ => Err(format!("unary op `{:?}` type mismatch in contract", op)),
            }
        }
        ExprKind::Binary { op, left, right } => match op {
            BinOp::And => {
                let l = encode_contract_bool(left, scope, type_aliases, records, guard_cond, acc)?;
                let rhs_guard = conjoin_cond(guard_cond, &l);
                let r = encode_contract_bool(right, scope, type_aliases, records, &rhs_guard, acc)?;
                Ok(EncodedContractVal {
                    val: SymVal::Scalar(format!("(and {} {})", l, r)),
                    shape: MirValShape::Scalar(ScalarSpec::Bool),
                    is_int_lit: false,
                })
            }
            BinOp::Or => {
                let l = encode_contract_bool(left, scope, type_aliases, records, guard_cond, acc)?;
                let rhs_guard = conjoin_cond(guard_cond, &format!("(not {})", l));
                let r = encode_contract_bool(right, scope, type_aliases, records, &rhs_guard, acc)?;
                Ok(EncodedContractVal {
                    val: SymVal::Scalar(format!("(or {} {})", l, r)),
                    shape: MirValShape::Scalar(ScalarSpec::Bool),
                    is_int_lit: false,
                })
            }
            BinOp::Implies => {
                let l = encode_contract_bool(left, scope, type_aliases, records, guard_cond, acc)?;
                let rhs_guard = conjoin_cond(guard_cond, &l);
                let r = encode_contract_bool(right, scope, type_aliases, records, &rhs_guard, acc)?;
                Ok(EncodedContractVal {
                    val: SymVal::Scalar(format!("(=> {} {})", l, r)),
                    shape: MirValShape::Scalar(ScalarSpec::Bool),
                    is_int_lit: false,
                })
            }
            _ => {
                let lv = encode_contract_val(left, scope, type_aliases, records, guard_cond, acc)?;
                let rv = encode_contract_val(right, scope, type_aliases, records, guard_cond, acc)?;
                let (Some(l), Some(r)) = (lv.val.as_scalar(), rv.val.as_scalar()) else {
                    return Err(format!("binary op `{:?}` requires scalar operands in contract", op));
                };
                match op {
                    BinOp::Eq | BinOp::Ne => {
                        let compat = matches!(
                            (&lv.shape, &rv.shape),
                            (MirValShape::Scalar(ScalarSpec::Int { .. }), MirValShape::Scalar(ScalarSpec::Int { .. }))
                                | (MirValShape::Scalar(ScalarSpec::Bool), MirValShape::Scalar(ScalarSpec::Bool))
                        );
                        if !compat {
                            return Err("equality comparison sort mismatch in contract".into());
                        }
                        let s = if *op == BinOp::Eq {
                            format!("(= {} {})", l, r)
                        } else {
                            format!("(not (= {} {}))", l, r)
                        };
                        Ok(EncodedContractVal {
                            val: SymVal::Scalar(s),
                            shape: MirValShape::Scalar(ScalarSpec::Bool),
                            is_int_lit: false,
                        })
                    }
                    BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                        if !matches!(
                            (&lv.shape, &rv.shape),
                            (MirValShape::Scalar(ScalarSpec::Int { .. }), MirValShape::Scalar(ScalarSpec::Int { .. }))
                        ) {
                            return Err("ordered comparison requires integer operands in contract".into());
                        }
                        let op_s = match op {
                            BinOp::Lt => "<",
                            BinOp::Le => "<=",
                            BinOp::Gt => ">",
                            BinOp::Ge => ">=",
                            _ => unreachable!(),
                        };
                        Ok(EncodedContractVal {
                            val: SymVal::Scalar(format!("({} {} {})", op_s, l, r)),
                            shape: MirValShape::Scalar(ScalarSpec::Bool),
                            is_int_lit: false,
                        })
                    }
                    BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod => {
                        let (
                            MirValShape::Scalar(ScalarSpec::Int { bits: lb, signed: ls }),
                            MirValShape::Scalar(ScalarSpec::Int { bits: rb, signed: rs }),
                        ) = (lv.shape, rv.shape)
                        else {
                            return Err(format!("arithmetic op `{:?}` requires integer operands in contract", op));
                        };
                        let eff = if lv.is_int_lit && rb < 64 {
                            (rb, rs)
                        } else if lb < 64 {
                            (lb, ls)
                        } else if rb < 64 {
                            (rb, rs)
                        } else {
                            (64, true)
                        };
                        let raw = match op {
                            BinOp::Add => encode_wrap64_add(l, r),
                            BinOp::Sub => encode_wrap64_sub(l, r),
                            BinOp::Mul => {
                                acc.has_nonlinear = true;
                                acc.mul_overflow_checks.push((
                                    guard_cond.to_string(),
                                    l.to_string(),
                                    r.to_string(),
                                ));
                                format!("(* {} {})", l, r)
                            }
                            BinOp::Div => {
                                acc.has_nonlinear = true;
                                acc.div_checks.push((
                                    guard_cond.to_string(),
                                    l.to_string(),
                                    r.to_string(),
                                    e.span.start,
                                    e.span.end,
                                ));
                                encode_smt_tdiv(l, r)
                            }
                            BinOp::Mod => {
                                acc.has_nonlinear = true;
                                acc.div_checks.push((
                                    guard_cond.to_string(),
                                    l.to_string(),
                                    r.to_string(),
                                    e.span.start,
                                    e.span.end,
                                ));
                                encode_smt_tmod(l, r)
                            }
                            _ => unreachable!(),
                        };
                        let fin = if eff.0 < 64 {
                            encode_cast_int_smt(&raw, eff.0, eff.1)?
                        } else {
                            raw
                        };
                        Ok(EncodedContractVal {
                            val: SymVal::Scalar(fin),
                            shape: MirValShape::Scalar(ScalarSpec::Int {
                                bits: eff.0,
                                signed: eff.1,
                            }),
                            is_int_lit: false,
                        })
                    }
                    other => Err(format!(
                        "binary op `{:?}` not supported in Milestone-3 MIR verifier",
                        other
                    )),
                }
            }
        },
        ExprKind::If { cond, then_block, else_branch } => {
            if !then_block.stmts.is_empty() {
                return Err("non-pure `if` block in contract not supported in Milestone-3 MIR verifier".into());
            }
            let c = encode_contract_bool(cond, scope, type_aliases, records, guard_cond, acc)?;
            let then_tail = then_block
                .tail
                .as_deref()
                .ok_or_else(|| "`if` without tail expression in contract".to_string())?;
            let eb = else_branch
                .as_deref()
                .ok_or_else(|| "`if` without `else` in contract".to_string())?;
            let then_guard = conjoin_cond(guard_cond, &c);
            let else_guard = conjoin_cond(guard_cond, &format!("(not {})", c));
            let tv = encode_contract_val(then_tail, scope, type_aliases, records, &then_guard, acc)?;
            let ev = encode_contract_val(eb, scope, type_aliases, records, &else_guard, acc)?;
            let unified = unify_mir_val_shapes(&[&tv.shape, &ev.shape])?;
            let val = match (tv.val, ev.val) {
                (SymVal::Scalar(ts), SymVal::Scalar(es)) => {
                    SymVal::Scalar(format!("(ite {} {} {})", c, ts, es))
                }
                (
                    SymVal::Record { name, fields: tfs },
                    SymVal::Record { name: ename, fields: efs },
                ) if name == ename => {
                    let mut mfs = BTreeMap::new();
                    for (k, tf) in tfs {
                        let Some(ef) = efs.get(&k) else {
                            return Err("record field mismatch in contract `if`".into());
                        };
                        mfs.insert(k, format!("(ite {} {} {})", c, tf, ef));
                    }
                    SymVal::Record { name, fields: mfs }
                }
                _ => return Err("mismatched `if` branch shapes in contract".into()),
            };
            Ok(EncodedContractVal {
                val,
                shape: unified,
                is_int_lit: false,
            })
        }
        ExprKind::Block(b) if b.stmts.is_empty() => {
            let tail = b
                .tail
                .as_deref()
                .ok_or_else(|| "empty block in contract".to_string())?;
            encode_contract_val(tail, scope, type_aliases, records, guard_cond, acc)
        }
        other => Err(format!(
            "contract expr `{:?}` not supported in Milestone-3 MIR verifier",
            other
        )),
    }
}

/// Solves a Milestone-1 SMT query. When nonlinear integer ops (`*`, `/`, `%`) are present and
/// Z3's default `(check-sat)` returns `Unknown` (as observed on Z3 4.13.3 for guarded squares),
/// retries once with the exact equivalence-preserving tactic `(then simplify solve-eqs smt)`
/// under the exact same `:rlimit` and `:smt.random_seed`.
pub(super) fn solve_mir_smt(script: &str, vars: &BTreeMap<String, SmtSort>, has_nonlinear: bool) -> SmtOutcome {
    let first = solve_raw_smtlib(script, vars);
    if !has_nonlinear {
        return first;
    }
    if matches!(first, SmtOutcome::Unknown(_)) && let Some(retry) = crate::smt::simplified_z3_check(script) {
        return solve_raw_smtlib(&retry, vars);
    }
    first
}

pub(super) struct IncomingEdge {
    pub(super) edge_cond: String,
    pub(super) args: Vec<SymVal>,
    pub(super) arg_shapes: Vec<MirValShape>,
    pub(super) locals: BTreeMap<String, SymVal>,
}

pub(super) fn build_ite_chain(edges: &[(&str, &str)]) -> String {
    debug_assert!(!edges.is_empty());
    if edges.len() == 1 {
        return edges[0].1.to_string();
    }
    let mut acc = edges.last().unwrap().1.to_string();
    for &(cond, val) in edges[..edges.len() - 1].iter().rev() {
        acc = format!("(ite {} {} {})", cond, val, acc);
    }
    acc
}

pub(super) struct LoopIterState {
    pub(super) dec_pre_smt: String,
    pub(super) dec_pre_acc: ContractEncodeAcc,
}

pub(super) struct LoopBackedge {
    pub(super) loop_idx: usize,
    pub(super) back_rc: String,
    pub(super) post_locals: BTreeMap<String, SymVal>,
}

pub(super) fn build_smt_prefix(
    decls: &[String],
    assertions: &[String],
    ret_shape: Option<&MirValShape>,
) -> String {
    let mut s = String::from(
        "(set-logic ALL)\n(set-option :rlimit 500000)\n(set-option :smt.random_seed 42)\n",
    );
    for d in decls {
        s.push_str(d);
        s.push('\n');
    }
    if let Some(rsh) = ret_shape {
        match rsh {
            MirValShape::Scalar(spec) => {
                s.push_str(&format!("(declare-const __mir_result {})\n", spec.smt_ty()));
            }
            MirValShape::Record { fields, .. } => {
                for (fname, &spec) in fields {
                    s.push_str(&format!(
                        "(declare-const __mir_result__fld__{} {})\n",
                        smt_ident(fname),
                        spec.smt_ty()
                    ));
                }
            }
        }
    }
    for a in assertions {
        s.push_str(a);
        s.push('\n');
    }
    s
}

