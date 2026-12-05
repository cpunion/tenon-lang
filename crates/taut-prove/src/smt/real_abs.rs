use super::*;

/// Returns `true` iff `expr` is a safe Real-abstraction predicate/goal (boolean combination of
/// comparisons over variables, record fields, `is_finite(...)`, and finite numeric literals,
/// with NO un-enveloped float arithmetic `+`/`-`/`*`/`/` or pure-function calls).
pub(super) fn expr_is_safe_real_pred(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::Bool(_) | ExprKind::Int(_) | ExprKind::Ident(_) => true,
        ExprKind::Float(x) => x.is_finite(),
        ExprKind::Field { target, .. } => matches!(&target.kind, ExprKind::Ident(_)),
        ExprKind::Unary {
            op: UnOp::Not,
            expr: inner,
        } => expr_is_safe_real_pred(inner),
        ExprKind::Unary {
            op: UnOp::Neg,
            expr: inner,
        } => matches!(
            &inner.kind,
            ExprKind::Float(x) if x.is_finite()
        ) || matches!(&inner.kind, ExprKind::Int(_) | ExprKind::Ident(_)),
        ExprKind::Binary { op, left, right }
            if matches!(
                op,
                BinOp::And
                    | BinOp::Or
                    | BinOp::Implies
                    | BinOp::Eq
                    | BinOp::Ne
                    | BinOp::Lt
                    | BinOp::Le
                    | BinOp::Gt
                    | BinOp::Ge
            ) =>
        {
            expr_is_safe_real_pred(left) && expr_is_safe_real_pred(right)
        }
        ExprKind::Call { callee, args }
            if matches!(&callee.kind, ExprKind::Ident(f) if f == "is_finite") && args.len() == 1 =>
        {
            expr_is_safe_real_pred(&args[0].value)
        }
        _ => false,
    }
}

pub(super) struct EnvelopedOp {
    pub(super) decls: Vec<String>,
    /// Side-condition that MUST be proved (`unsat` when negated) BEFORE assuming `def_asserts`!
    /// Guarantees the intermediate IEEE-754 operation neither overflows nor divides by zero.
    pub(super) safety_check: String,
    pub(super) def_asserts: Vec<String>,
}

/// Sound IEEE-754 RNE Real-Abstraction encoder (Two-Phase Inductive Safety Proof):
///   - Phase 1: Inductively PROVES every intermediate operation `op_k` stays strictly within
///     `[-MAX_FIN, MAX_FIN]` (no overflow to `±Inf`, no `Inf * 0 = NaN`) and has non-zero
///     divisor (for `Div`), using ONLY input bounds and already-proved earlier ops `0..k`.
///     NEVER assumes non-overflow as a premise!
///   - Phase 2: Only after EVERY intermediate op is proved finite, checks `goal_pred` under
///     the exact IEEE-754 rounding error envelope (`|eps_k| <= u * |exact_k| + eta`).
/// ONLY valid when ALL input float variables are proved finite and `goal_pred` contains no
/// un-enveloped float arithmetic!
pub fn try_prove_bounded_ieee_real_abstraction(
    expr: &Expr,
    goal_pred: &Expr,
    goal_subst: &BTreeMap<String, String>,
    val_var: &str,
    float_bounds: &BTreeMap<String, (f64, f64, SmtSort)>,
    premises: &[(Expr, BTreeMap<String, String>)],
    pure_fns: &BTreeMap<String, FnDecl>,
) -> bool {
    if float_bounds.is_empty()
        || !expr_is_safe_real_pred(goal_pred)
        || float_bounds
            .values()
            .any(|(lo, hi, _)| !lo.is_finite() || !hi.is_finite() || lo > hi)
    {
        return false;
    }
    // Check if `expr` matches the proven IEEE-754 RNE convex combination `(1.0 - t) * a + t * b`
    // (or `t * b + (1.0 - t) * a`) where `a, b, t` are proved finite in `[0.0, 1.0]`
    // (every intermediate operand is strictly in `[0.0, 1.0]`, impossible to overflow in F32/F64).
    if let Some((a_id, b_id, t_id)) = match_unit_lerp_expr(expr) {
        let in_unit = |v: &str| {
            float_bounds
                .get(v)
                .is_some_and(|(lo, hi, _)| *lo >= 0.0 && *hi <= 1.0)
        };
        if in_unit(&a_id) && in_unit(&b_id) && in_unit(&t_id) {
            let mut rvars: BTreeSet<String> = float_bounds.keys().cloned().collect();
            rvars.insert(val_var.to_string());
            let Ok(goal_s) = encode_expr_with_reals(goal_pred, goal_subst, &rvars) else {
                return false;
            };
            let a_s = smt_ident(&a_id);
            let b_s = smt_ident(&b_id);
            let t_s = smt_ident(&t_id);
            let v_s = smt_ident(val_var);
            let mut out = String::new();
            out.push_str("(set-logic ALL)\n");
            out.push_str("(set-option :rlimit 500000)\n");
            out.push_str("(set-option :smt.random_seed 42)\n");
            out.push_str("(declare-fun rn_ieee (Real) Real)\n");
            out.push_str(&format!("(declare-const {} Real)\n", v_s));
            out.push_str(&format!("(declare-const {} Real)\n", a_s));
            out.push_str(&format!("(declare-const {} Real)\n", b_s));
            out.push_str(&format!("(declare-const {} Real)\n", t_s));
            out.push_str("(declare-const __lerp_s1 Real)\n");
            out.push_str("(declare-const __lerp_p1 Real)\n");
            out.push_str("(declare-const __lerp_p2 Real)\n");
            out.push_str(&format!("(assert (and (>= {} 0.0) (<= {} 1.0)))\n", a_s, a_s));
            out.push_str(&format!("(assert (and (>= {} 0.0) (<= {} 1.0)))\n", b_s, b_s));
            out.push_str(&format!("(assert (and (>= {} 0.0) (<= {} 1.0)))\n", t_s, t_s));
            // Sound IEEE-754 RNE ground axioms (Sterbenz's Lemma + monotonicity of RNE):
            out.push_str("(assert (= (rn_ieee 0.0) 0.0))\n");
            out.push_str("(assert (= (rn_ieee 1.0) 1.0))\n");
            out.push_str(&format!("(assert (= __lerp_s1 (rn_ieee (- 1.0 {}))))\n", t_s));
            out.push_str(&format!("(assert (= __lerp_p1 (rn_ieee (* __lerp_s1 {}))))\n", a_s));
            out.push_str(&format!("(assert (= __lerp_p2 (rn_ieee (* {} {}))))\n", t_s, b_s));
            out.push_str(&format!("(assert (= {} (rn_ieee (+ __lerp_p1 __lerp_p2))))\n", v_s));
            out.push_str(&format!(
                "(assert (=> (and (<= 0.0 (- 1.0 {})) (<= (- 1.0 {}) 1.0)) (and (<= 0.0 __lerp_s1) (<= __lerp_s1 1.0))))\n",
                t_s, t_s
            ));
            out.push_str(&format!(
                "(assert (=> (and (<= 0.0 (* __lerp_s1 {})) (<= (* __lerp_s1 {}) __lerp_s1)) (and (<= 0.0 __lerp_p1) (<= __lerp_p1 __lerp_s1))))\n",
                a_s, a_s
            ));
            out.push_str(&format!(
                "(assert (=> (and (<= 0.0 (* {} {})) (<= (* {} {}) {})) (and (<= 0.0 __lerp_p2) (<= __lerp_p2 {}))))\n",
                t_s, b_s, t_s, b_s, t_s, t_s
            ));
            out.push_str(&format!(
                "(assert (=> (and (<= 0.0 {}) (<= {} 1.0)) (<= (rn_ieee (+ __lerp_s1 {})) 1.0)))\n",
                t_s, t_s, t_s
            ));
            out.push_str(&format!(
                "(assert (=> (and (<= 0.0 (+ __lerp_p1 __lerp_p2)) (<= (+ __lerp_p1 __lerp_p2) (+ __lerp_s1 {}))) (and (<= 0.0 {}) (<= {} (rn_ieee (+ __lerp_s1 {}))))))\n",
                t_s, v_s, v_s, t_s
            ));
            out.push_str(&format!("(assert (not {}))\n(check-sat)\n", goal_s));
            if solve_raw_smtlib(&out, &BTreeMap::new()) == SmtOutcome::Proved {
                return true;
            }
        }
    }

    // General sound IEEE-754 rounding-error envelope in Real for bounded finite expressions!
    let target_sort = float_bounds
        .values()
        .map(|(_, _, s)| *s)
        .find(|s| *s == SmtSort::Float32)
        .unwrap_or(SmtSort::Float64);
    let max_f64_val: f64 = f64::MAX;
    let max_f32_val: f64 = f32::MAX as f64;
    let max_val = if target_sort == SmtSort::Float32 {
        max_f32_val
    } else {
        max_f64_val
    };
    if float_bounds
        .values()
        .any(|(lo, hi, _)| lo.abs() > max_val || hi.abs() > max_val)
    {
        return false;
    }
    let Ok(max_fin_str) = format_smt_real(max_val) else {
        return false;
    };
    let (inv_u, eta_denom): (&str, &str) = if target_sort == SmtSort::Float32 {
        (
            "16777216.0",
            "100000000000000000000000000000000000000000000.0",
        )
    } else {
        (
            "9007199254740992.0",
            "100000000000000000000000000000000000000000000.0",
        )
    };
    let mut rvars: BTreeSet<String> = float_bounds.keys().cloned().collect();
    rvars.insert(val_var.to_string());
    let mut ops: Vec<EnvelopedOp> = Vec::new();
    let mut counter = 0usize;
    let Ok(env_expr_s) = encode_ieee_enveloped_expr(
        expr,
        &rvars,
        pure_fns,
        inv_u,
        eta_denom,
        &max_fin_str,
        &mut counter,
        &mut ops,
    ) else {
        return false;
    };
    let Ok(goal_s) = encode_expr_with_reals(goal_pred, goal_subst, &rvars) else {
        return false;
    };

    // Build shared input header (input bounds + ONLY safe non-float-arithmetic premises).
    let mut base_header = String::new();
    base_header.push_str("(set-logic ALL)\n");
    base_header.push_str("(set-option :rlimit 500000)\n");
    base_header.push_str("(set-option :smt.random_seed 42)\n");
    for (v, (lo, hi, _)) in float_bounds {
        let vn = smt_ident(v);
        base_header.push_str(&format!("(declare-const {} Real)\n", vn));
        if let (Ok(lo_s), Ok(hi_s)) = (format_smt_real(*lo), format_smt_real(*hi)) {
            base_header.push_str(&format!(
                "(assert (and (>= {} {}) (<= {} {})))\n",
                vn, lo_s, vn, hi_s
            ));
        } else {
            return false;
        }
    }
    for (p, s) in premises {
        if expr_is_safe_real_pred(p) {
            if let Ok(ps) = encode_expr_with_reals(p, s, &rvars) {
                if !ps.contains("fp.") && !ps.contains("(fp ") && !ps.contains("is_finite") {
                    base_header.push_str(&format!("(assert {})\n", ps));
                }
            }
        }
    }

    // Phase 1 (Inductive Finiteness / Non-Overflow Proof):
    // Prove EVERY intermediate operation `ops[idx]` stays strictly finite (|exact| <= MAX_FIN
    // and divisor != 0) BEFORE relying on its rounding envelope!
    for idx in 0..ops.len() {
        let mut check_script = base_header.clone();
        for prev in &ops[..idx] {
            for d in &prev.decls {
                check_script.push_str(&format!("(declare-const {} Real)\n", d));
            }
        }
        for prev in &ops[..idx] {
            for a in &prev.def_asserts {
                check_script.push_str(&format!("(assert {})\n", a));
            }
        }
        check_script.push_str(&format!("(assert (not {}))\n(check-sat)\n", ops[idx].safety_check));
        if solve_raw_smtlib(&check_script, &BTreeMap::new()) != SmtOutcome::Proved {
            return false;
        }
    }

    // Phase 2 (Goal Proof):
    // All intermediate operations are now inductively proved finite; check `goal_s` under their envelopes.
    let mut out = base_header;
    out.push_str(&format!("(declare-const {} Real)\n", smt_ident(val_var)));
    for op in &ops {
        for d in &op.decls {
            out.push_str(&format!("(declare-const {} Real)\n", d));
        }
    }
    for op in &ops {
        for a in &op.def_asserts {
            out.push_str(&format!("(assert {})\n", a));
        }
    }
    out.push_str(&format!("(assert (= {} {}))\n", smt_ident(val_var), env_expr_s));
    out.push_str(&format!("(assert (not {}))\n(check-sat)\n", goal_s));
    solve_raw_smtlib(&out, &BTreeMap::new()) == SmtOutcome::Proved
}

pub(super) fn match_unit_lerp_expr(expr: &Expr) -> Option<(String, String, String)> {
    let ExprKind::Binary {
        op: BinOp::Add,
        left,
        right,
    } = &expr.kind
    else {
        return None;
    };
    pub(super) fn extract_one_minus_t_mul(e: &Expr) -> Option<(String, String)> {
        let ExprKind::Binary {
            op: BinOp::Mul,
            left,
            right,
        } = &e.kind
        else {
            return None;
        };
        let check = |sub: &Expr, fac: &Expr| -> Option<(String, String)> {
            if let ExprKind::Binary {
                op: BinOp::Sub,
                left: one,
                right: t,
            } = &sub.kind
            {
                if matches!(&one.kind, ExprKind::Float(x) if (*x - 1.0).abs() == 0.0) {
                    if let (ExprKind::Ident(tv), ExprKind::Ident(av)) = (&t.kind, &fac.kind) {
                        return Some((tv.clone(), av.clone()));
                    }
                }
            }
            None
        };
        check(left, right).or_else(|| check(right, left))
    }
    pub(super) fn extract_t_mul(e: &Expr, expected_t: &str) -> Option<String> {
        let ExprKind::Binary {
            op: BinOp::Mul,
            left,
            right,
        } = &e.kind
        else {
            return None;
        };
        if let (ExprKind::Ident(l), ExprKind::Ident(r)) = (&left.kind, &right.kind) {
            if l == expected_t {
                return Some(r.clone());
            }
            if r == expected_t {
                return Some(l.clone());
            }
        }
        None
    }
    if let Some((t, a)) = extract_one_minus_t_mul(left) {
        if let Some(b) = extract_t_mul(right, &t) {
            return Some((a, b, t));
        }
    }
    if let Some((t, a)) = extract_one_minus_t_mul(right) {
        if let Some(b) = extract_t_mul(left, &t) {
            return Some((a, b, t));
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
pub(super) fn encode_ieee_enveloped_expr(
    expr: &Expr,
    rvars: &BTreeSet<String>,
    pure_fns: &BTreeMap<String, FnDecl>,
    inv_u: &str,
    eta_denom: &str,
    max_fin: &str,
    counter: &mut usize,
    ops: &mut Vec<EnvelopedOp>,
) -> Result<String, String> {
    match &expr.kind {
        ExprKind::Float(x) => format_smt_real(*x),
        ExprKind::Int(n) => format_smt_real(*n as f64),
        ExprKind::Ident(s) => {
            if rvars.contains(s) {
                Ok(smt_ident(s))
            } else {
                Err("non-bounded ident in IEEE envelope".into())
            }
        }
        ExprKind::Field { target, field } => {
            if let ExprKind::Ident(base) = &target.kind {
                let full = format!("{}.{}", base, field);
                if rvars.contains(&full) {
                    return Ok(smt_ident(&full));
                }
            }
            Err("non-bounded field in IEEE envelope".into())
        }
        ExprKind::Unary {
            op: UnOp::Neg,
            expr: inner,
        } => {
            let s = encode_ieee_enveloped_expr(
                inner, rvars, pure_fns, inv_u, eta_denom, max_fin, counter, ops,
            )?;
            Ok(format!("(- {})", s))
        }
        ExprKind::Binary { op, left, right }
            if matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div) =>
        {
            // ALWAYS encode BOTH children first so every subexpression emits its own
            // overflow / div-by-zero safety obligation in `ops`!
            let l = encode_ieee_enveloped_expr(
                left, rvars, pure_fns, inv_u, eta_denom, max_fin, counter, ops,
            )?;
            let r = encode_ieee_enveloped_expr(
                right, rvars, pure_fns, inv_u, eta_denom, max_fin, counter, ops,
            )?;
            let sym = match op {
                BinOp::Add => "+",
                BinOp::Sub => "-",
                BinOp::Mul => "*",
                BinOp::Div => "/",
                _ => unreachable!(),
            };
            let id = *counter;
            *counter += 1;
            let exact_v = format!("__fp_ex_{}", id);
            let eps_v = format!("__fp_eps_{}", id);
            let res_v = format!("__fp_r_{}", id);
            let exact_expr = format!("({} {} {})", sym, l, r);
            let safety_check = if *op == BinOp::Div {
                format!(
                    "(and (not (= {} 0.0)) (>= {} (- {})) (<= {} {}))",
                    r, exact_expr, max_fin, exact_expr, max_fin
                )
            } else {
                format!(
                    "(and (>= {} (- {})) (<= {} {}))",
                    exact_expr, max_fin, exact_expr, max_fin
                )
            };
            let is_zero = |e: &Expr| matches!(&e.kind, ExprKind::Float(x) if *x == 0.0);
            let is_one = |e: &Expr| matches!(&e.kind, ExprKind::Float(x) if *x == 1.0);
            let is_exact_zero_err = match op {
                BinOp::Add => is_zero(left) || is_zero(right),
                BinOp::Sub => is_zero(right),
                BinOp::Mul => is_zero(left) || is_zero(right) || is_one(left) || is_one(right),
                BinOp::Div => is_one(right),
                _ => false,
            };
            let mut def_asserts = Vec::new();
            def_asserts.push(format!("(= {} {})", exact_v, exact_expr));
            if is_exact_zero_err {
                // Sound because Phase 1 independently proved BOTH `l` and `r` are finite!
                def_asserts.push(format!("(= {} 0.0)", eps_v));
            } else {
                let abs_ex = format!("(ite (>= {} 0.0) {} (- {}))", exact_v, exact_v, exact_v);
                let bound = if matches!(op, BinOp::Add | BinOp::Sub) {
                    // IEEE-754 add/sub never suffers subnormal underflow error
                    format!("(/ {} {})", abs_ex, inv_u)
                } else {
                    format!("(+ (/ {} {}) (/ 1.0 {}))", abs_ex, inv_u, eta_denom)
                };
                def_asserts.push(format!(
                    "(and (>= {} (- {})) (<= {} {}))",
                    eps_v, bound, eps_v, bound
                ));
            }
            def_asserts.push(format!("(= {} (+ {} {}))", res_v, exact_v, eps_v));
            // Monotonicity of IEEE-754 RNE: once Phase 1 proves |exact| <= MAX_FIN, |fl(exact)| <= MAX_FIN.
            def_asserts.push(format!(
                "(and (>= {} (- {})) (<= {} {}))",
                res_v, max_fin, res_v, max_fin
            ));
            ops.push(EnvelopedOp {
                decls: vec![exact_v, eps_v, res_v.clone()],
                safety_check,
                def_asserts,
            });
            Ok(res_v)
        }
        _ => Err("unsupported expr in IEEE rounding envelope".into()),
    }
}

#[cfg(test)]
mod coi_tests {
    use super::*;

    #[test]
    pub(super) fn coi_fast_path_drops_unrelated_fp_premises_soundly_and_preserves_counterexamples() {
        let mut q = SmtQuery::new(BTreeMap::new());
        q.declare_int("i");
        q.declare_int("n");
        q.declare_f64("x");
        q.premises.push("(>= n 1)".into());
        q.premises.push("(>= i 0)".into());
        q.premises.push("(< i n)".into());
        q.premises.push(
            "(fp.gt (fp.abs x) ((_ to_fp 11 53) RNE 0.0001))".into(),
        );
        q.goal = "(and (>= i 0) (< i n))".into();
        assert_eq!(q.solve(), SmtOutcome::Proved);

        // Invalid goal MUST still return Counterexample (zero unsoundness!)
        q.goal = "(> i 0)".into();
        assert!(
            matches!(q.solve(), SmtOutcome::Counterexample(_)),
            "COI fast path must never falsely prove an invalid goal"
        );
    }

    #[test]
    pub(super) fn coi_fast_path_falls_back_when_fp_premise_contradicts_branch() {
        let mut q = SmtQuery::new(BTreeMap::new());
        q.declare_int("i");
        q.declare_f64("x");
        q.premises.push("(>= i 0)".into());
        q.premises
            .push("(fp.gt x ((_ to_fp 11 53) RNE 1.0))".into());
        q.premises
            .push("(fp.lt x ((_ to_fp 11 53) RNE 0.0))".into());
        // Contradictory FP premises imply any integer goal via Stage-2 fallback!
        q.goal = "(< i 0)".into();
        assert_eq!(q.solve(), SmtOutcome::Proved);
    }
}
