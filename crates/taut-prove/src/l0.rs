use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use taut_syntax::*;

/// Closed integer interval [min, max] in mathematical integers (i128 to avoid overflow during analysis).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Interval {
    pub min: i128,
    pub max: i128,
}

impl Interval {
    pub const FULL_I64: Interval = Interval {
        min: i64::MIN as i128,
        max: i64::MAX as i128,
    };

    pub fn exact(v: i128) -> Self {
        Self { min: v, max: v }
    }

    pub fn is_empty(&self) -> bool {
        self.min > self.max
    }

    pub fn intersect(self, other: Interval) -> Interval {
        Interval {
            min: self.min.max(other.min),
            max: self.max.min(other.max),
        }
    }

    pub fn join(self, other: Interval) -> Interval {
        Interval {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }

    pub fn fits_i64(&self) -> bool {
        self.min >= i64::MIN as i128 && self.max <= i64::MAX as i128
    }

    pub fn add(self, other: Interval) -> Interval {
        Interval {
            min: self.min.saturating_add(other.min),
            max: self.max.saturating_add(other.max),
        }
    }

    pub fn sub(self, other: Interval) -> Interval {
        Interval {
            min: self.min.saturating_sub(other.max),
            max: self.max.saturating_sub(other.min),
        }
    }

    pub fn mul(self, other: Interval) -> Interval {
        let products = [
            self.min.saturating_mul(other.min),
            self.min.saturating_mul(other.max),
            self.max.saturating_mul(other.min),
            self.max.saturating_mul(other.max),
        ];
        Interval {
            min: *products.iter().min().unwrap(),
            max: *products.iter().max().unwrap(),
        }
    }
}

/// Congruence domain: `x ≡ rem (mod modulus)`. `modulus == 1` means TOP (unknown).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Congruence {
    pub modulus: i128,
    pub rem: i128,
}

impl Congruence {
    pub const TOP: Congruence = Congruence { modulus: 1, rem: 0 };

    pub fn new(modulus: i128, rem: i128) -> Self {
        let m = modulus.abs().max(1);
        let r = rem.rem_euclid(m);
        Self { modulus: m, rem: r }
    }

    pub fn exact(v: i128) -> Self {
        Self {
            modulus: 0, // 0 denotes exact constant `rem`
            rem: v,
        }
    }

    pub fn gcd(mut a: i128, mut b: i128) -> i128 {
        a = a.abs();
        b = b.abs();
        while b != 0 {
            let t = a % b;
            a = b;
            b = t;
        }
        a
    }

    pub fn add(self, other: Congruence) -> Congruence {
        if self.modulus == 0 && other.modulus == 0 {
            return Congruence::exact(self.rem.saturating_add(other.rem));
        }
        let m = Self::gcd(self.modulus, other.modulus);
        if m == 0 {
            Congruence::TOP
        } else {
            Congruence::new(m, self.rem + other.rem)
        }
    }

    pub fn sub(self, other: Congruence) -> Congruence {
        if self.modulus == 0 && other.modulus == 0 {
            return Congruence::exact(self.rem.saturating_sub(other.rem));
        }
        let m = Self::gcd(self.modulus, other.modulus);
        if m == 0 {
            Congruence::TOP
        } else {
            Congruence::new(m, self.rem - other.rem)
        }
    }

    pub fn mul(self, other: Congruence) -> Congruence {
        if self.modulus == 0 && other.modulus == 0 {
            return Congruence::exact(self.rem.saturating_mul(other.rem));
        }
        if self.modulus == 0 {
            let c = self.rem;
            return Congruence::new((c.abs() * other.modulus).max(1), c * other.rem);
        }
        if other.modulus == 0 {
            let c = other.rem;
            return Congruence::new((c.abs() * self.modulus).max(1), c * self.rem);
        }
        let g = Self::gcd(
            Self::gcd(self.modulus * other.modulus, self.modulus * other.rem),
            other.modulus * self.rem,
        );
        if g == 0 {
            Congruence::TOP
        } else {
            Congruence::new(g, self.rem * other.rem)
        }
    }

    pub fn implies_mod_eq(self, m: i128, r: i128) -> Option<bool> {
        if m <= 0 {
            return None;
        }
        let target = r.rem_euclid(m);
        if self.modulus == 0 {
            return Some(self.rem.rem_euclid(m) == target);
        }
        if self.modulus % m == 0 {
            Some(self.rem.rem_euclid(m) == target)
        } else {
            None
        }
    }

    pub fn meet(self, other: Congruence) -> Congruence {
        if self.modulus == 0 {
            return self;
        }
        if other.modulus == 0 {
            return other;
        }
        if self.modulus >= other.modulus {
            self
        } else {
            other
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AbsInt {
    pub interval: Interval,
    pub cong: Congruence,
    pub non_zero: bool,
}

impl AbsInt {
    pub fn top() -> Self {
        Self {
            interval: Interval::FULL_I64,
            cong: Congruence::TOP,
            non_zero: false,
        }
    }

    pub fn exact(v: i128) -> Self {
        Self {
            interval: Interval::exact(v),
            cong: Congruence::exact(v),
            non_zero: v != 0,
        }
    }

    pub fn refine_interval(mut self, iv: Interval) -> Self {
        self.interval = self.interval.intersect(iv);
        if self.interval.min > 0 || self.interval.max < 0 {
            self.non_zero = true;
        }
        if self.interval.min == self.interval.max {
            self.cong = Congruence::exact(self.interval.min);
        }
        self
    }

    pub fn refine_cong(mut self, c: Congruence) -> Self {
        self.cong = self.cong.meet(c);
        if c.modulus > 1 && c.rem != 0 {
            self.non_zero = true;
        }
        self
    }

    pub fn join(self, other: Self) -> Self {
        let interval = self.interval.join(other.interval);
        let cong = if self.cong == other.cong {
            self.cong
        } else {
            Congruence::TOP
        };
        let non_zero = (self.non_zero && other.non_zero)
            || interval.min > 0
            || interval.max < 0;
        Self {
            interval,
            cong,
            non_zero,
        }
    }
}

/// Internal floating-point precision tag for strictly sound L0 float interval arithmetic
/// and NaN-aware comparison reasoning across `Float64`, `Float32`, `Float16`, and `BFloat16`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FloatPrec {
    Literal,
    F64,
    F32,
    SubF32,
}

fn f32_next_up(x: f32) -> f32 {
    if x.is_nan() || x == f32::INFINITY {
        return x;
    }
    if x == 0.0 {
        return f32::from_bits(1);
    }
    let bits = x.to_bits();
    if x > 0.0 {
        f32::from_bits(bits + 1)
    } else {
        f32::from_bits(bits - 1)
    }
}

fn f32_next_down(x: f32) -> f32 {
    -f32_next_up(-x)
}

fn f64_to_f32_down(x: f64) -> f32 {
    let r = x as f32;
    if r.is_nan() || r == f32::NEG_INFINITY {
        return r;
    }
    if (r as f64) > x {
        f32_next_down(r)
    } else {
        r
    }
}

fn f64_to_f32_up(x: f64) -> f32 {
    let r = x as f32;
    if r.is_nan() || r == f32::INFINITY {
        return r;
    }
    if (r as f64) < x {
        f32_next_up(r)
    } else {
        r
    }
}

pub fn key_matches_var(key: &str, name: &str) -> bool {
    if key == name {
        return true;
    }
    if let Some(rest) = key.strip_prefix(name) {
        if rest.starts_with('.') {
            return true;
        }
    }
    let name_flat = name.replace('.', "__");
    for pfx in ["__len__", "__arr__", "__set__"] {
        if let Some(after) = key.strip_prefix(pfx) {
            if after == name_flat
                || after
                    .strip_prefix(&name_flat)
                    .is_some_and(|rest| rest.starts_with("__"))
            {
                return true;
            }
        }
    }
    false
}

pub fn rename_key_var(key: &str, old_var: &str, new_var: &str) -> Option<String> {
    if key == old_var {
        return Some(new_var.to_string());
    }
    if let Some(rest) = key.strip_prefix(old_var) {
        if rest.starts_with('.') {
            return Some(format!("{}{}", new_var, rest));
        }
    }
    let old_flat = old_var.replace('.', "__");
    let new_flat = new_var.replace('.', "__");
    for pfx in ["__len__", "__arr__", "__set__"] {
        if let Some(after) = key.strip_prefix(pfx) {
            if after == old_flat {
                return Some(format!("{}{}", pfx, new_flat));
            }
            if let Some(rest) = after.strip_prefix(&old_flat) {
                if rest.starts_with("__") {
                    return Some(format!("{}{}{}", pfx, new_flat, rest));
                }
            }
        }
    }
    None
}

fn rename_proved_call_var(call_key: &str, old_var: &str, new_var: &str) -> Option<String> {
    let open = call_key.find('(')?;
    let close = call_key.rfind(')')?;
    if close <= open {
        return None;
    }
    let mut changed = false;
    let args: Vec<String> = call_key[open + 1..close]
        .split(',')
        .map(|arg| {
            let trimmed = arg.trim();
            if let Some(renamed) = rename_key_var(trimmed, old_var, new_var) {
                changed = true;
                renamed
            } else {
                trimmed.to_string()
            }
        })
        .collect();
    if changed {
        Some(format!("{}({})", &call_key[..open], args.join(",")))
    } else {
        None
    }
}

fn proved_call_mentions_var(call_key: &str, name: &str) -> bool {
    let Some(open) = call_key.find('(') else {
        return false;
    };
    let Some(close) = call_key.rfind(')') else {
        return false;
    };
    if close <= open {
        return false;
    }
    call_key[open + 1..close]
        .split(',')
        .any(|arg| key_matches_var(arg.trim(), name))
}

pub fn collect_pattern_bindings(pat: &Pattern, out: &mut BTreeSet<String>) {
    match pat {
        Pattern::Ident(s, _) => {
            if s != "None" && s != "_" {
                out.insert(s.clone());
            }
        }
        Pattern::Variant { binding: Some(b), .. } => {
            if b != "_" {
                out.insert(b.clone());
            }
        }
        Pattern::VariantMulti { patterns, .. } | Pattern::Tuple(patterns, _) => {
            for p in patterns {
                collect_pattern_bindings(p, out);
            }
        }
        _ => {}
    }
}

/// Abstract environment for L0 fast verification.
#[derive(Debug, Clone, Default)]
pub struct L0Env {
    pub ints: BTreeMap<String, AbsInt>,
    pub bools: BTreeMap<String, bool>,
    /// Closed floating-point interval `[min, max]` for fast L0 float refinement checking.
    pub floats: BTreeMap<String, (f64, f64)>,
    /// Float variables statically proved finite (non-NaN, non-Inf) via `is_finite(x)` or bounded intervals.
    pub finite_floats: BTreeSet<String>,
    /// Float variables statically proved strictly positive (`x > 0.0`) or strictly negative (`x < 0.0`).
    pub nonzero_floats: BTreeSet<String>,
    /// Known scalar float precision (`F64` / `F32` / `F16` / `BF16`) of variables and record fields.
    pub float_precisions: BTreeMap<String, ScalarKind>,
    /// Difference bounds `a - b <= c` stored as `(a, b) -> c`.
    pub diffs: BTreeMap<(String, String), i128>,
    /// Linear difference aliases `var == a - b + c` stored as `var -> (a, b, c)`
    /// (soundly invalidated in `remove_var_and_fields` whenever `var`, `a`, or `b` changes).
    pub diff_aliases: BTreeMap<String, (String, String, i128)>,
    /// Symbolic product lower bounds `var >= a * b` (used to prove 2D row-major `y * w + x < len(grid)` in L0!).
    pub product_lbs: BTreeMap<String, Vec<(String, String)>>,
    /// Element abstract integer intervals for refined `List[RefinedT]` / `[T; N]` bindings (`list_var -> AbsInt`).
    pub elem_ints: BTreeMap<String, AbsInt>,
    /// Flow-sensitively assumed pure predicate calls (e.g. `is_safe_rel_path(p)`).
    pub proved_calls: BTreeSet<String>,
    /// Pure function declarations available for bounded CTFE and ensures summaries (shared O(1) clone).
    pub pure_fns: Arc<BTreeMap<String, FnDecl>>,
    /// Overloaded pure function declarations (`name -> [overloads]`) for L0 CTFE & summaries (shared O(1) clone).
    pub pure_fn_overloads: Arc<BTreeMap<String, Vec<FnDecl>>>,
    /// Refined type alias predicates available for callee return-type summaries (shared O(1) clone).
    pub type_aliases: Arc<BTreeMap<String, TypeAliasDecl>>,
    /// Higher-order function parameter/local return types (`f -> RetTy`) for L0 refinement summaries.
    pub fn_var_ret_tys: BTreeMap<String, TypeExpr>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum L0Result {
    Proved,
    Disproved(String),
    Unknown,
}

impl L0Env {
    fn is_bool_type(&self, ty: &TypeExpr) -> bool {
        let mut cur = ty;
        for _ in 0..8 {
            if let TypeExpr::Named { name, args, .. } = cur {
                if args.is_empty() && name == "Bool" {
                    return true;
                }
                if let Some(a) = self.type_aliases.get(name) {
                    cur = &a.base;
                    continue;
                }
            }
            break;
        }
        false
    }

    fn expr_is_bool_like(&self, expr: &Expr) -> bool {
        match &expr.kind {
            ExprKind::Bool(_) => true,
            ExprKind::Ident(v) => self.bools.contains_key(v),
            ExprKind::Unary { op: UnOp::Not, .. } => true,
            ExprKind::Binary { op, .. } => matches!(
                op,
                BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::And | BinOp::Or | BinOp::Implies
            ),
            _ => false,
        }
    }

    fn expr_is_float_like(&self, expr: &Expr, self_var: Option<&str>) -> bool {
        if self.expr_float_prec(expr, self_var).is_some() {
            return true;
        }
        match &expr.kind {
            ExprKind::Float(_) => true,
            ExprKind::Ident(v) => {
                let key = if v == "self" {
                    self_var.unwrap_or("self")
                } else {
                    v.as_str()
                };
                self.floats.contains_key(key)
                    || self.finite_floats.contains(key)
                    || self.float_precisions.contains_key(key)
            }
            ExprKind::Unary { op: UnOp::Neg, expr: inner } => self.expr_is_float_like(inner, self_var),
            ExprKind::Binary { op, left, right }
                if matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div) =>
            {
                self.expr_is_float_like(left, self_var) || self.expr_is_float_like(right, self_var)
            }
            ExprKind::Cast { ty, .. } => self.resolve_base_scalar(ty).is_some_and(|k| k.is_float()),
            _ => false,
        }
    }

    pub fn resolve_pure_fn<'a>(
        &'a self,
        fname: &str,
        args: &[CallArg],
        self_var: Option<&str>,
    ) -> Option<&'a FnDecl> {
        if let Some(cands) = self.pure_fn_overloads.get(fname) {
            if cands.len() == 1 {
                return Some(&cands[0]);
            }
            let mut matched: Option<&FnDecl> = None;
            for c in cands {
                let Ok(slots) = resolve_call_args(&c.params, args, Span::default()) else {
                    continue;
                };
                let mut ok = true;
                for (p, s) in c.params.iter().zip(slots.iter()) {
                    if s.is_default {
                        continue;
                    }
                    let p_float = self.resolve_base_scalar(&p.ty).is_some_and(|k| k.is_float());
                    let p_int = self.resolve_base_scalar(&p.ty).is_some_and(|k| k.is_int());
                    let p_bool = self.is_bool_type(&p.ty);
                    let a_float = self.expr_is_float_like(&s.arg.value, self_var);
                    let a_bool = self.expr_is_bool_like(&s.arg.value);
                    let a_list = matches!(&s.arg.value.kind, ExprKind::List(_));
                    let a_str = matches!(&s.arg.value.kind, ExprKind::Str(_));
                    if p_float && (!a_float || a_bool || a_list || a_str) {
                        ok = false;
                        break;
                    }
                    if p_int && (a_float || a_bool || a_list || a_str) {
                        ok = false;
                        break;
                    }
                    if p_bool && !a_bool {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    if matched.is_some() {
                        return None;
                    }
                    matched = Some(c);
                }
            }
            return matched;
        }
        self.pure_fns.get(fname)
    }

    fn resolve_pure_fn_ctfe<'a>(&'a self, name: &str, vals: &[CtfeVal]) -> Option<&'a FnDecl> {
        if let Some(cands) = self.pure_fn_overloads.get(name) {
            let mut matched: Option<&FnDecl> = None;
            for f in cands {
                if !f.is_pure || f.params.len() != vals.len() {
                    continue;
                }
                let ok = f.params.iter().zip(vals.iter()).all(|(p, v)| match v {
                    CtfeVal::Int(_) => self.resolve_base_scalar(&p.ty).is_some_and(|k| k.is_int()),
                    CtfeVal::Bool(_) => self.is_bool_type(&p.ty),
                    CtfeVal::Unit => false,
                });
                if ok {
                    if matched.is_some() {
                        return None;
                    }
                    matched = Some(f);
                }
            }
            return matched;
        }
        self.pure_fns.get(name)
    }

    pub fn set_int(&mut self, name: impl Into<String>, val: AbsInt) {
        self.ints.insert(name.into(), val);
    }

    pub fn record_product_lb(&mut self, var: String, a: String, b: String) {
        let entry = self.product_lbs.entry(var).or_default();
        if !entry.iter().any(|(x, y)| (x == &a && y == &b) || (x == &b && y == &a)) {
            entry.push((a, b));
        }
    }

    pub fn record_diff(&mut self, a: String, b: String, bound: i128) {
        if a == b {
            return;
        }
        self.diffs
            .entry((a, b))
            .and_modify(|cur| {
                if bound < *cur {
                    *cur = bound;
                }
            })
            .or_insert(bound);
    }

    /// Shortest-path difference-bound closure up to `max_hops` edges in `self.diffs`.
    /// Returns `(bound, edges)` proving `src - dst <= bound` where each edge `(u, v, d)` satisfies
    /// `u - v <= d` and the chain forms an exact Farkas witness from `src` to `dst`.
    pub fn diff_path_upper_bound(
        &self,
        src: &str,
        dst: &str,
        max_hops: usize,
    ) -> Option<(i128, Vec<(String, String, i128)>)> {
        if src == dst {
            return Some((0, Vec::new()));
        }
        if max_hops == 0 || self.diffs.is_empty() {
            return None;
        }
        if let Some(&d) = self.diffs.get(&(src.to_string(), dst.to_string())) {
            if max_hops == 1 {
                return Some((d, vec![(src.to_string(), dst.to_string(), d)]));
            }
        }
        // Bellman-Ford relaxation bounded by `max_hops` (deterministic over BTreeMap order).
        let mut best: BTreeMap<String, (i128, Vec<(String, String, i128)>)> = BTreeMap::new();
        best.insert(src.to_string(), (0, Vec::new()));
        for _ in 0..max_hops {
            let snapshot: Vec<(String, i128, Vec<(String, String, i128)>)> = best
                .iter()
                .map(|(k, (d, path))| (k.clone(), *d, path.clone()))
                .collect();
            let mut changed = false;
            for (u, dist_u, path_u) in snapshot {
                for ((ea, eb), &w) in &self.diffs {
                    if ea != &u {
                        continue;
                    }
                    // Prevent cyclic vertex reuse in witness chain.
                    if eb == src || path_u.iter().any(|(_, pv, _)| pv == eb) {
                        continue;
                    }
                    let Some(nd) = dist_u.checked_add(w) else {
                        continue;
                    };
                    let improve = best.get(eb).is_none_or(|(cur, _)| nd < *cur);
                    if improve {
                        let mut npath = path_u.clone();
                        npath.push((ea.clone(), eb.clone(), w));
                        best.insert(eb.clone(), (nd, npath));
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        best.remove(dst)
    }

    /// Decomposes an affine expression `v`, `v + c`, `c + v`, `v - c` (including nested constants)
    /// into `(v, offset)`.
    pub fn expr_var_offset(&self, expr: &Expr, self_var: Option<&str>) -> Option<(String, i128)> {
        if let Some(v) = expr_var_name(expr, self_var) {
            return Some((v, 0));
        }
        if let ExprKind::Binary { op, left, right } = &expr.kind {
            match op {
                BinOp::Add => {
                    if let (Some((v, c0)), Some(c)) = (
                        self.expr_var_offset(left, self_var),
                        self.eval_const_int(right, self_var),
                    ) {
                        return c0.checked_add(c).map(|s| (v, s));
                    }
                    if let (Some(c), Some((v, c0))) = (
                        self.eval_const_int(left, self_var),
                        self.expr_var_offset(right, self_var),
                    ) {
                        return c0.checked_add(c).map(|s| (v, s));
                    }
                }
                BinOp::Sub => {
                    if let (Some((v, c0)), Some(c)) = (
                        self.expr_var_offset(left, self_var),
                        self.eval_const_int(right, self_var),
                    ) {
                        return c0.checked_sub(c).map(|s| (v, s));
                    }
                }
                _ => {}
            }
        }
        None
    }

    /// Decomposes `a - b + c` (e.g. `hi - lo + 1`, `hi - lo`, `(hi + 1) - lo`) into `(a, b, c)`.
    fn expr_var_diff_offset(
        &self,
        expr: &Expr,
        self_var: Option<&str>,
    ) -> Option<(String, String, i128)> {
        match &expr.kind {
            ExprKind::Binary {
                op: BinOp::Sub,
                left,
                right,
            } => {
                if let (Some((a, ca)), Some((b, cb))) = (
                    self.expr_var_offset(left, self_var),
                    self.expr_var_offset(right, self_var),
                ) {
                    if a != b {
                        return ca.checked_sub(cb).map(|c| (a, b, c));
                    }
                }
                if let (Some((a, b, c0)), Some(c)) = (
                    self.expr_var_diff_offset(left, self_var),
                    self.eval_const_int(right, self_var),
                ) {
                    return c0.checked_sub(c).map(|s| (a, b, s));
                }
                None
            }
            ExprKind::Binary {
                op: BinOp::Add,
                left,
                right,
            } => {
                if let (Some((a, b, c0)), Some(c)) = (
                    self.expr_var_diff_offset(left, self_var),
                    self.eval_const_int(right, self_var),
                ) {
                    return c0.checked_add(c).map(|s| (a, b, s));
                }
                if let (Some(c), Some((a, b, c0))) = (
                    self.eval_const_int(left, self_var),
                    self.expr_var_diff_offset(right, self_var),
                ) {
                    return c0.checked_add(c).map(|s| (a, b, s));
                }
                None
            }
            _ => None,
        }
    }

    /// Propagates tightened interval bounds on `var` (where `var == a - b + c0`) back into `self.diffs`.
    fn propagate_diff_alias_bounds(&mut self, var: &str) {
        let Some((a, b, c0)) = self.diff_aliases.get(var).cloned() else {
            return;
        };
        let iv = self.get_int(var).interval;
        let lim = (i64::MAX as i128) / 2;
        if iv.min > -lim && iv.min <= lim {
            // a - b + c0 >= iv.min  ==>  b - a <= c0 - iv.min
            if let Some(d_ba) = c0.checked_sub(iv.min) {
                self.record_diff(b.clone(), a.clone(), d_ba);
            }
        }
        if iv.max < lim && iv.max >= -lim {
            // a - b + c0 <= iv.max  ==>  a - b <= iv.max - c0
            if let Some(d_ab) = iv.max.checked_sub(c0) {
                self.record_diff(a, b, d_ab);
            }
        }
    }

    fn unwrap_half_expr<'a>(&self, e: &'a Expr, self_var: Option<&str>) -> Option<&'a Expr> {
        match &e.kind {
            ExprKind::Binary {
                op: BinOp::Div,
                left,
                right,
            } if self.eval_const_int(right, self_var) == Some(2) => Some(left),
            ExprKind::Binary {
                op: BinOp::Shr,
                left,
                right,
            } if self.eval_const_int(right, self_var) == Some(1) => Some(left),
            _ => None,
        }
    }

    /// Recognizes binary-search midpoint expressions:
    /// `lo + (hi - lo) / 2`, `lo + ((hi - lo) >> 1)`, `(lo + hi) / 2`, `(lo + hi) >> 1`.
    fn match_midpoint_expr(&self, expr: &Expr, self_var: Option<&str>) -> Option<(String, String)> {
        // Form 1: `(lo + hi) / 2` or `(lo + hi) >> 1`
        if let Some(inner) = self.unwrap_half_expr(expr, self_var) {
            if let ExprKind::Binary {
                op: BinOp::Add,
                left,
                right,
            } = &inner.kind
            {
                if let (Some(a), Some(b)) = (
                    expr_var_name(left, self_var),
                    expr_var_name(right, self_var),
                ) {
                    if a != b {
                        return Some((a, b));
                    }
                }
            }
        }
        // Form 2: `lo + (hi - lo) / 2` or `(hi - lo) / 2 + lo`
        if let ExprKind::Binary {
            op: BinOp::Add,
            left,
            right,
        } = &expr.kind
        {
            for (base_e, half_e) in [(left, right), (right, left)] {
                if let (Some(lo), Some(inner)) = (
                    expr_var_name(base_e, self_var),
                    self.unwrap_half_expr(half_e, self_var),
                ) {
                    if let ExprKind::Binary {
                        op: BinOp::Sub,
                        left: hi_e,
                        right: lo_e2,
                    } = &inner.kind
                    {
                        if let (Some(hi), Some(lo2)) = (
                            expr_var_name(hi_e, self_var),
                            expr_var_name(lo_e2, self_var),
                        ) {
                            if lo == lo2 && lo != hi {
                                return Some((lo, hi));
                            }
                        }
                    }
                }
            }
        }
        None
    }

    fn var_lt(&self, a: &str, b: &str) -> bool {
        if let Some((d, _)) = self.diff_path_upper_bound(a, b, 4) {
            if d <= -1 {
                return true;
            }
        }
        let ai = self.get_int(a).interval;
        let bi = self.get_int(b).interval;
        ai.max < bi.min
    }

    fn var_non_neg(&self, v: &str) -> bool {
        self.get_int(v).interval.min >= 0
    }

    /// Proves `row * stride + col < bound` when `bound >= stride * height` (or `height * stride`)
    /// and `0 <= row < height && 0 <= col < stride`.
    fn try_prove_2d_index_lt(&self, left: &Expr, right: &Expr, self_var: Option<&str>) -> bool {
        // Decompose `left` as `(p1 * p2) + c` or `c + (p1 * p2)`
        let (mul_a, mul_b, add_c) = match &left.kind {
            ExprKind::Binary {
                op: BinOp::Add,
                left: l,
                right: r,
            } => {
                if let ExprKind::Binary {
                    op: BinOp::Mul,
                    left: ma,
                    right: mb,
                } = &l.kind
                {
                    (ma.as_ref(), mb.as_ref(), r.as_ref())
                } else if let ExprKind::Binary {
                    op: BinOp::Mul,
                    left: ma,
                    right: mb,
                } = &r.kind
                {
                    (ma.as_ref(), mb.as_ref(), l.as_ref())
                } else {
                    return false;
                }
            }
            _ => return false,
        };
        let (Some(a), Some(b), Some(c)) = (
            expr_var_name(mul_a, self_var),
            expr_var_name(mul_b, self_var),
            expr_var_name(add_c, self_var),
        ) else {
            return false;
        };
        if !self.var_non_neg(&a) || !self.var_non_neg(&b) || !self.var_non_neg(&c) {
            return false;
        }
        // Gather candidate `(d1, d2)` products such that `right >= d1 * d2`
        let mut candidates: Vec<(String, String)> = Vec::new();
        if let ExprKind::Binary {
            op: BinOp::Mul,
            left: ra,
            right: rb,
        } = &right.kind
        {
            if let (Some(x), Some(y)) =
                (expr_var_name(ra, self_var), expr_var_name(rb, self_var))
            {
                candidates.push((x, y));
            }
        }
        if let Some(rname) = expr_var_name(right, self_var) {
            if let Some(prods) = self.product_lbs.get(&rname) {
                candidates.extend(prods.iter().cloned());
            }
            // Also check vars `m` with `m <= rname` (diffs[(m, rname)] <= 0)
            for ((m, target), &d) in &self.diffs {
                if target == &rname && d <= 0 {
                    if let Some(prods) = self.product_lbs.get(m) {
                        candidates.extend(prods.iter().cloned());
                    }
                }
            }
        }
        for (d1, d2) in candidates {
            // Orientation 1: `stride` is `b`, `row` is `a`, `col` is `c` -> need `a < h && c < b`
            if b == d1 && self.var_lt(&a, &d2) && self.var_lt(&c, &b) {
                return true;
            }
            if b == d2 && self.var_lt(&a, &d1) && self.var_lt(&c, &b) {
                return true;
            }
            // Orientation 2: `stride` is `a`, `row` is `b`, `col` is `c` -> need `b < h && c < a`
            if a == d1 && self.var_lt(&b, &d2) && self.var_lt(&c, &a) {
                return true;
            }
            if a == d2 && self.var_lt(&b, &d1) && self.var_lt(&c, &a) {
                return true;
            }
        }
        false
    }

    pub fn get_int(&self, name: &str) -> AbsInt {
        if let Some(v) = self.ints.get(name) {
            return *v;
        }
        if name.starts_with("__len__") {
            return AbsInt {
                interval: Interval {
                    min: 0,
                    max: i64::MAX as i128,
                },
                cong: Congruence::TOP,
                non_zero: false,
            };
        }
        AbsInt::top()
    }

    pub fn set_float(&mut self, name: impl Into<String>, lo: f64, hi: f64) {
        if lo.is_finite() && hi.is_finite() && lo <= hi {
            let n = name.into();
            self.finite_floats.insert(n.clone());
            self.floats.insert(n, (lo, hi));
        }
    }

    /// Removes ALL L0 facts keyed by `name` as well as any dotted record field (`name.*`)
    /// or symbolic length (`__len__<name>`, `__len__<name>__*`) derived from `name`.
    /// Must be called whenever a variable is shadowed (`let p = other`) or widened.
    pub fn remove_var_and_fields(&mut self, name: &str) {
        self.ints.retain(|k, _| !key_matches_var(k, name));
        self.bools.retain(|k, _| !key_matches_var(k, name));
        self.floats.retain(|k, _| !key_matches_var(k, name));
        self.finite_floats.retain(|k| !key_matches_var(k, name));
        self.nonzero_floats.retain(|k| !key_matches_var(k, name));
        self.float_precisions.retain(|k, _| !key_matches_var(k, name));
        self.diffs
            .retain(|(a, b), _| !key_matches_var(a, name) && !key_matches_var(b, name));
        self.diff_aliases.retain(|k, (a, b, _)| {
            !key_matches_var(k, name) && !key_matches_var(a, name) && !key_matches_var(b, name)
        });
        self.product_lbs.retain(|k, pairs| {
            if key_matches_var(k, name) {
                return false;
            }
            pairs.retain(|(a, b)| !key_matches_var(a, name) && !key_matches_var(b, name));
            !pairs.is_empty()
        });
        self.elem_ints.retain(|k, _| !key_matches_var(k, name));
        self.fn_var_ret_tys.retain(|k, _| !key_matches_var(k, name));
        self.proved_calls
            .retain(|c| !proved_call_mentions_var(c, name));
    }

    /// Transfers all L0 facts keyed by `old_sym` (including `old_sym.*`, `__len__<old_sym>*`,
    /// `diffs`, `product_lbs`, `proved_calls`) to `new_sym`, merging with any existing facts on `new_sym`.
    pub fn rename_symbol(&mut self, old_sym: &str, new_sym: &str) {
        if old_sym == new_sym {
            return;
        }
        let int_moves: Vec<(String, String, AbsInt)> = self
            .ints
            .iter()
            .filter_map(|(k, &v)| rename_key_var(k, old_sym, new_sym).map(|nk| (k.clone(), nk, v)))
            .collect();
        for (ok, nk, v) in int_moves {
            self.ints.remove(&ok);
            if let Some(existing) = self.ints.get(&nk).copied() {
                let lo = existing.interval.min.max(v.interval.min);
                let hi = existing.interval.max.min(v.interval.max);
                let interval = if lo <= hi {
                    Interval { min: lo, max: hi }
                } else {
                    v.interval
                };
                let cong = if v.cong.modulus > existing.cong.modulus {
                    v.cong
                } else {
                    existing.cong
                };
                self.ints.insert(
                    nk,
                    AbsInt {
                        interval,
                        cong,
                        non_zero: existing.non_zero || v.non_zero || lo > 0 || hi < 0,
                    },
                );
            } else {
                self.ints.insert(nk, v);
            }
        }
        let bool_moves: Vec<(String, String, bool)> = self
            .bools
            .iter()
            .filter_map(|(k, &b)| rename_key_var(k, old_sym, new_sym).map(|nk| (k.clone(), nk, b)))
            .collect();
        for (ok, nk, b) in bool_moves {
            self.bools.remove(&ok);
            self.bools.entry(nk).or_insert(b);
        }
        let float_moves: Vec<(String, String, (f64, f64))> = self
            .floats
            .iter()
            .filter_map(|(k, &iv)| rename_key_var(k, old_sym, new_sym).map(|nk| (k.clone(), nk, iv)))
            .collect();
        for (ok, nk, (lo, hi)) in float_moves {
            self.floats.remove(&ok);
            if let Some(&(elo, ehi)) = self.floats.get(&nk) {
                let nlo = elo.max(lo);
                let nhi = ehi.min(hi);
                if !nlo.is_nan() && !nhi.is_nan() && nlo <= nhi {
                    self.floats.insert(nk, (nlo, nhi));
                }
            } else {
                self.floats.insert(nk, (lo, hi));
            }
        }
        let fin_moves: Vec<(String, String)> = self
            .finite_floats
            .iter()
            .filter_map(|k| rename_key_var(k, old_sym, new_sym).map(|nk| (k.clone(), nk)))
            .collect();
        for (ok, nk) in fin_moves {
            self.finite_floats.remove(&ok);
            self.finite_floats.insert(nk);
        }
        let nz_moves: Vec<(String, String)> = self
            .nonzero_floats
            .iter()
            .filter_map(|k| rename_key_var(k, old_sym, new_sym).map(|nk| (k.clone(), nk)))
            .collect();
        for (ok, nk) in nz_moves {
            self.nonzero_floats.remove(&ok);
            self.nonzero_floats.insert(nk);
        }
        let prec_moves: Vec<(String, String, ScalarKind)> = self
            .float_precisions
            .iter()
            .filter_map(|(k, &sk)| rename_key_var(k, old_sym, new_sym).map(|nk| (k.clone(), nk, sk)))
            .collect();
        for (ok, nk, sk) in prec_moves {
            self.float_precisions.remove(&ok);
            self.float_precisions.entry(nk).or_insert(sk);
        }
        let diff_moves: Vec<((String, String), (String, String), i128)> = self
            .diffs
            .iter()
            .filter_map(|((a, b), &c)| {
                let na = rename_key_var(a, old_sym, new_sym);
                let nb = rename_key_var(b, old_sym, new_sym);
                if na.is_some() || nb.is_some() {
                    Some((
                        (a.clone(), b.clone()),
                        (na.unwrap_or_else(|| a.clone()), nb.unwrap_or_else(|| b.clone())),
                        c,
                    ))
                } else {
                    None
                }
            })
            .collect();
        for (ok, nk, c) in diff_moves {
            self.diffs.remove(&ok);
            if nk.0 != nk.1 {
                self.diffs
                    .entry(nk)
                    .and_modify(|prev| *prev = (*prev).min(c))
                    .or_insert(c);
            }
        }
        let old_aliases = std::mem::take(&mut self.diff_aliases);
        for (k, (a, b, c)) in old_aliases {
            let nk = rename_key_var(&k, old_sym, new_sym).unwrap_or(k);
            let na = rename_key_var(&a, old_sym, new_sym).unwrap_or(a);
            let nb = rename_key_var(&b, old_sym, new_sym).unwrap_or(b);
            if nk != na && nk != nb && na != nb {
                self.diff_aliases.insert(nk, (na, nb, c));
            }
        }
        let old_prods = std::mem::take(&mut self.product_lbs);
        for (k, pairs) in old_prods {
            let nk = rename_key_var(&k, old_sym, new_sym).unwrap_or(k);
            for (a, b) in pairs {
                let na = rename_key_var(&a, old_sym, new_sym).unwrap_or(a);
                let nb = rename_key_var(&b, old_sym, new_sym).unwrap_or(b);
                self.record_product_lb(nk.clone(), na, nb);
            }
        }
        let elem_moves: Vec<(String, String, AbsInt)> = self
            .elem_ints
            .iter()
            .filter_map(|(k, &v)| rename_key_var(k, old_sym, new_sym).map(|nk| (k.clone(), nk, v)))
            .collect();
        for (ok, nk, v) in elem_moves {
            self.elem_ints.remove(&ok);
            self.elem_ints.entry(nk).or_insert(v);
        }
        let fn_moves: Vec<(String, String, TypeExpr)> = self
            .fn_var_ret_tys
            .iter()
            .filter_map(|(k, t)| rename_key_var(k, old_sym, new_sym).map(|nk| (k.clone(), nk, t.clone())))
            .collect();
        for (ok, nk, t) in fn_moves {
            self.fn_var_ret_tys.remove(&ok);
            self.fn_var_ret_tys.entry(nk).or_insert(t);
        }
        let call_moves: Vec<(String, String)> = self
            .proved_calls
            .iter()
            .filter_map(|c| rename_proved_call_var(c, old_sym, new_sym).map(|nc| (c.clone(), nc)))
            .collect();
        for (oc, nc) in call_moves {
            self.proved_calls.remove(&oc);
            self.proved_calls.insert(nc);
        }
    }

    /// Resolves a `TypeExpr` through `self.type_aliases` chains to its underlying `ScalarKind`.
    pub fn resolve_base_scalar(&self, ty: &TypeExpr) -> Option<ScalarKind> {
        let mut cur = ty;
        for _ in 0..16 {
            match cur {
                TypeExpr::Named { name, .. } => {
                    if let Some(sk) = ScalarKind::from_name(name) {
                        return Some(sk);
                    }
                    if let Some(alias) = self.type_aliases.get(name) {
                        cur = &alias.base;
                        continue;
                    }
                    return None;
                }
                _ => return None,
            }
        }
        None
    }

    fn scalar_to_float_prec(sk: ScalarKind) -> Option<FloatPrec> {
        match sk {
            ScalarKind::F64 => Some(FloatPrec::F64),
            ScalarKind::F32 => Some(FloatPrec::F32),
            ScalarKind::F16 | ScalarKind::BF16 => Some(FloatPrec::SubF32),
            _ => None,
        }
    }

    fn combine_float_prec(lp: Option<FloatPrec>, rp: Option<FloatPrec>) -> Option<FloatPrec> {
        match (lp, rp) {
            (Some(FloatPrec::SubF32), _) | (_, Some(FloatPrec::SubF32)) => Some(FloatPrec::SubF32),
            (Some(FloatPrec::F32), Some(FloatPrec::F32 | FloatPrec::Literal) | None)
            | (Some(FloatPrec::Literal) | None, Some(FloatPrec::F32)) => Some(FloatPrec::F32),
            (Some(FloatPrec::F64), _) | (_, Some(FloatPrec::F64)) => Some(FloatPrec::F64),
            (Some(FloatPrec::Literal), _) | (_, Some(FloatPrec::Literal)) => {
                Some(FloatPrec::Literal)
            }
            (None, None) => None,
        }
    }

    fn expr_float_prec(&self, expr: &Expr, self_var: Option<&str>) -> Option<FloatPrec> {
        match &expr.kind {
            ExprKind::Float(_) => Some(FloatPrec::Literal),
            ExprKind::Ident(_) | ExprKind::Field { .. } | ExprKind::Old(_) => {
                let k = expr_var_name(expr, self_var)?;
                if let Some(&sk) = self.float_precisions.get(&k) {
                    return Self::scalar_to_float_prec(sk);
                }
                if let ExprKind::Old(inner) = &expr.kind {
                    if let Some(p) = self.expr_float_prec(inner, self_var) {
                        return Some(p);
                    }
                }
                if self.floats.contains_key(&k)
                    || self.finite_floats.contains(&k)
                    || self.nonzero_floats.contains(&k)
                {
                    return Some(FloatPrec::F64);
                }
                None
            }
            ExprKind::Cast { ty, .. } => self
                .resolve_base_scalar(ty)
                .and_then(Self::scalar_to_float_prec),
            ExprKind::Unary { op: UnOp::Neg, expr: inner } => {
                self.expr_float_prec(inner, self_var)
            }
            ExprKind::Binary { op, left, right }
                if matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div) =>
            {
                let lp = self.expr_float_prec(left, self_var);
                let rp = self.expr_float_prec(right, self_var);
                Self::combine_float_prec(lp, rp)
            }
            ExprKind::Call { callee, args } => {
                if let ExprKind::Ident(fname) = &callee.kind {
                    if fname == "int_to_float" {
                        return Some(FloatPrec::F64);
                    }
                    if let Some(rt) = self.resolve_pure_fn(fname, args, self_var).and_then(|f| f.ret_ty.as_ref()) {
                        return self
                            .resolve_base_scalar(rt)
                            .and_then(Self::scalar_to_float_prec);
                    }
                    if let Some(rt) = self.fn_var_ret_tys.get(fname) {
                        return self
                            .resolve_base_scalar(rt)
                            .and_then(Self::scalar_to_float_prec);
                    }
                }
                None
            }
            ExprKind::Block(b) => {
                let benv = self.eval_block_env(b, self_var)?;
                b.tail
                    .as_deref()
                    .and_then(|e| benv.expr_float_prec(e, self_var))
            }
            ExprKind::If {
                then_block,
                else_branch,
                ..
            } => {
                let tp = self.eval_block_env(then_block, self_var).and_then(|benv| {
                    then_block
                        .tail
                        .as_deref()
                        .and_then(|e| benv.expr_float_prec(e, self_var))
                });
                let ep = else_branch
                    .as_deref()
                    .and_then(|e| self.expr_float_prec(e, self_var));
                Self::combine_float_prec(tp, ep)
            }
            _ => None,
        }
    }

    pub fn expr_is_float(&self, expr: &Expr, self_var: Option<&str>) -> bool {
        self.expr_float_prec(expr, self_var).is_some()
    }

    pub fn expr_float_scalar(&self, expr: &Expr, self_var: Option<&str>) -> Option<ScalarKind> {
        match self.expr_float_prec(expr, self_var) {
            Some(FloatPrec::F32) => Some(ScalarKind::F32),
            Some(FloatPrec::F64 | FloatPrec::Literal) => Some(ScalarKind::F64),
            Some(FloatPrec::SubF32) => Some(ScalarKind::F16),
            None => None,
        }
    }

    fn expr_is_side_effect_free(&self, expr: &Expr) -> bool {
        match &expr.kind {
            ExprKind::Int(_)
            | ExprKind::Float(_)
            | ExprKind::Bool(_)
            | ExprKind::Str(_)
            | ExprKind::Ident(_)
            | ExprKind::UnitValue { .. } => true,
            ExprKind::Unary { expr: inner, .. }
            | ExprKind::Cast { expr: inner, .. }
            | ExprKind::TryCast { expr: inner, .. }
            | ExprKind::Field { target: inner, .. }
            | ExprKind::TupleIndex { target: inner, .. }
            | ExprKind::Old(inner)
            | ExprKind::ArrayRepeat { value: inner, .. } => self.expr_is_side_effect_free(inner),
            ExprKind::Binary { left, right, .. }
            | ExprKind::Index { target: left, index: right }
            | ExprKind::Range { start: left, end: right } => {
                self.expr_is_side_effect_free(left) && self.expr_is_side_effect_free(right)
            }
            ExprKind::Tuple(es) | ExprKind::List(es) => {
                es.iter().all(|e| self.expr_is_side_effect_free(e))
            }
            ExprKind::RecordLit { fields, .. } => {
                fields.iter().all(|(_, e)| self.expr_is_side_effect_free(e))
            }
            ExprKind::Call { callee, args } => {
                let callee_pure = match &callee.kind {
                    ExprKind::Ident(fname) => {
                        self.pure_fns.contains_key(fname)
                            || self.pure_fn_overloads.contains_key(fname)
                            || matches!(fname.as_str(), "len" | "is_finite" | "int_to_float" | "byte_at")
                    }
                    ExprKind::GenericInst { expr: inner, .. } => {
                        matches!(&inner.kind, ExprKind::Ident(n) if n == "refine_cast")
                    }
                    _ => false,
                };
                callee_pure && args.iter().all(|a| self.expr_is_side_effect_free(&a.value))
            }
            ExprKind::If {
                cond,
                then_block,
                else_branch,
            } => {
                self.expr_is_side_effect_free(cond)
                    && self.block_is_side_effect_free(then_block)
                    && else_branch
                        .as_deref()
                        .is_none_or(|e| self.expr_is_side_effect_free(e))
            }
            ExprKind::Block(b) => self.block_is_side_effect_free(b),
            _ => false,
        }
    }

    fn block_is_side_effect_free(&self, blk: &Block) -> bool {
        blk.stmts.iter().all(|s| match s {
            Stmt::Let { value, .. } => self.expr_is_side_effect_free(value),
            _ => false,
        }) && blk
            .tail
            .as_deref()
            .is_none_or(|e| self.expr_is_side_effect_free(e))
    }

    /// Simulates block statements (`let` shadowing) in a cloned `L0Env`, clearing any outer
    /// variable facts AND dotted record-field facts (`p.*`) shadowed by inner `let` bindings
    /// so inner `{ let x = y; x }` or `{ let p = other; p.v }` can NEVER inherit outer facts!
    /// Returns `None` if the block contains assignments, control flow, or other side effects.
    fn eval_block_env(&self, blk: &Block, self_var: Option<&str>) -> Option<L0Env> {
        if blk.stmts.is_empty() {
            return Some(self.clone());
        }
        let mut benv = self.clone();
        for stmt in &blk.stmts {
            match stmt {
                Stmt::Let { name, ty, value, .. } => {
                    if !benv.expr_is_side_effect_free(value) {
                        return None;
                    }
                    let target_sk = ty
                        .as_ref()
                        .and_then(|t| benv.resolve_base_scalar(t))
                        .filter(|sk| sk.is_float());
                    let f_fin = benv.eval_is_finite_with_prec(value, self_var, target_sk);
                    let f_iv = benv.eval_abs_float_with_prec(value, self_var, target_sk);
                    let f_prec = target_sk.or_else(|| match benv.expr_float_prec(value, self_var) {
                        Some(FloatPrec::F32) => Some(ScalarKind::F32),
                        Some(FloatPrec::F64 | FloatPrec::Literal) => Some(ScalarKind::F64),
                        Some(FloatPrec::SubF32) => Some(ScalarKind::F16),
                        None => None,
                    });
                    let i_abs = benv.eval_abs_int(value, self_var);
                    // Snapshot record-field facts if copying `let p = other` BEFORE clearing `p.*`.
                    let copied_fields = if let ExprKind::Ident(src) = &value.kind {
                        let pfx = format!("{}.", src);
                        let ints: Vec<(String, AbsInt)> = benv
                            .ints
                            .iter()
                            .filter_map(|(k, v)| k.strip_prefix(&pfx).map(|f| (f.to_string(), *v)))
                            .collect();
                        let bools: Vec<(String, bool)> = benv
                            .bools
                            .iter()
                            .filter_map(|(k, v)| k.strip_prefix(&pfx).map(|f| (f.to_string(), *v)))
                            .collect();
                        let floats: Vec<(String, (f64, f64))> = benv
                            .floats
                            .iter()
                            .filter_map(|(k, v)| k.strip_prefix(&pfx).map(|f| (f.to_string(), *v)))
                            .collect();
                        let finites: Vec<String> = benv
                            .finite_floats
                            .iter()
                            .filter_map(|k| k.strip_prefix(&pfx).map(ToString::to_string))
                            .collect();
                        let nonzeros: Vec<String> = benv
                            .nonzero_floats
                            .iter()
                            .filter_map(|k| k.strip_prefix(&pfx).map(ToString::to_string))
                            .collect();
                        let precs: Vec<(String, ScalarKind)> = benv
                            .float_precisions
                            .iter()
                            .filter_map(|(k, v)| k.strip_prefix(&pfx).map(|f| (f.to_string(), *v)))
                            .collect();
                        Some((ints, bools, floats, finites, nonzeros, precs))
                    } else {
                        None
                    };
                    benv.remove_var_and_fields(name);
                    if let Some(sk) = f_prec {
                        benv.float_precisions.insert(name.clone(), sk);
                    }
                    if f_fin {
                        benv.finite_floats.insert(name.clone());
                    }
                    if let Some((lo, hi)) = f_iv {
                        benv.floats.insert(name.clone(), (lo, hi));
                    }
                    benv.ints.insert(name.clone(), i_abs);
                    if let Some((ints, bools, floats, finites, nonzeros, precs)) = copied_fields {
                        for (f, v) in ints {
                            benv.ints.insert(format!("{}.{}", name, f), v);
                        }
                        for (f, v) in bools {
                            benv.bools.insert(format!("{}.{}", name, f), v);
                        }
                        for (f, v) in floats {
                            benv.floats.insert(format!("{}.{}", name, f), v);
                        }
                        for f in finites {
                            benv.finite_floats.insert(format!("{}.{}", name, f));
                        }
                        for f in nonzeros {
                            benv.nonzero_floats.insert(format!("{}.{}", name, f));
                        }
                        for (f, v) in precs {
                            benv.float_precisions.insert(format!("{}.{}", name, f), v);
                        }
                    }
                }
                _ => return None,
            }
        }
        Some(benv)
    }

    /// Static NaN/Inf-freedom evaluator for `is_finite(expr)` (Flexbox layout & GPU uniforms).
    /// Strictly sound for IEEE-754 across `Float64` and `Float32`: NEVER assumes finite op finite
    /// is finite without proving overflow-freedom in the expression's ACTUAL precision!
    pub fn eval_is_finite(&self, expr: &Expr, self_var: Option<&str>) -> bool {
        self.eval_is_finite_with_prec(expr, self_var, None)
    }

    pub fn eval_is_finite_with_prec(
        &self,
        expr: &Expr,
        self_var: Option<&str>,
        default_prec: Option<ScalarKind>,
    ) -> bool {
        self.eval_is_finite_with_prec_depth(expr, self_var, default_prec, 0)
    }

    fn eval_is_finite_with_prec_depth(
        &self,
        expr: &Expr,
        self_var: Option<&str>,
        default_prec: Option<ScalarKind>,
        depth: usize,
    ) -> bool {
        match &expr.kind {
            ExprKind::Float(x) => match default_prec {
                Some(ScalarKind::F32) => (*x as f32).is_finite(),
                Some(ScalarKind::F16 | ScalarKind::BF16) => false,
                _ => x.is_finite(),
            },
            ExprKind::Int(_) => true,
            ExprKind::Ident(_) | ExprKind::Field { .. } | ExprKind::Old(_) => {
                if let Some(k) = expr_var_name(expr, self_var) {
                    if self.finite_floats.contains(&k) {
                        return true;
                    }
                    if let Some((lo, hi)) = self.floats.get(&k) {
                        return lo.is_finite() && hi.is_finite();
                    }
                }
                false
            }
            ExprKind::Cast { expr: inner, ty } => match self.resolve_base_scalar(ty) {
                Some(ScalarKind::F64) => self.eval_is_finite(inner, self_var),
                Some(ScalarKind::F32) => {
                    if self.expr_float_prec(inner, self_var) == Some(FloatPrec::F32)
                        && self.eval_is_finite(inner, self_var)
                    {
                        return true;
                    }
                    self.eval_abs_float(expr, self_var)
                        .is_some_and(|(lo, hi)| lo.is_finite() && hi.is_finite())
                }
                _ => false,
            },
            ExprKind::Unary { op: UnOp::Neg, expr: inner } => {
                self.eval_is_finite_with_prec(inner, self_var, default_prec)
            }
            ExprKind::Binary { op, left, right } => {
                let eff_prec = self
                    .expr_float_prec(expr, self_var)
                    .and_then(|p| match p {
                        FloatPrec::Literal => default_prec.and_then(Self::scalar_to_float_prec).or(Some(FloatPrec::F64)),
                        other => Some(other),
                    })
                    .or_else(|| default_prec.and_then(Self::scalar_to_float_prec));
                if eff_prec == Some(FloatPrec::SubF32) {
                    return false;
                }
                let op_sk = match eff_prec {
                    Some(FloatPrec::F32) => Some(ScalarKind::F32),
                    _ => default_prec,
                };
                // 1. Bounded finite interval proof in the expression's ACTUAL precision (`f32` or `f64`).
                if let Some((lo, hi)) = self.eval_abs_float_with_prec(expr, self_var, op_sk) {
                    if lo.is_finite() && hi.is_finite() {
                        return true;
                    }
                }
                // 2. Overflow-impossible IEEE-754 algebraic identities when both operands are finite:
                //    - Same-sign subtraction: `a >= 0, b >= 0` or `a <= 0, b <= 0` => `|a - b| <= max(|a|, |b|) <= MAX`
                //    - Opposite-sign addition: `a >= 0, b <= 0` or `a <= 0, b >= 0` => `|a + b| <= max(|a|, |b|) <= MAX`
                //    - Contracting multiply: `|a| <= 1.0` or `|b| <= 1.0` => `|a * b| <= max(|a|, |b|) <= MAX`
                //    - Contracting divide: `|b| >= 1.0` => `|a / b| <= |a| <= MAX` (and `b != 0`)
                if !self.eval_is_finite_with_prec(left, self_var, op_sk)
                    || !self.eval_is_finite_with_prec(right, self_var, op_sk)
                {
                    return false;
                }
                let lv = self.eval_abs_float_with_prec(left, self_var, op_sk);
                let rv = self.eval_abs_float_with_prec(right, self_var, op_sk);
                match op {
                    BinOp::Sub => match (lv, rv) {
                        (Some((l0, l1)), Some((r0, r1))) => {
                            (l0 >= 0.0 && r0 >= 0.0) || (l1 <= 0.0 && r1 <= 0.0)
                        }
                        _ => false,
                    },
                    BinOp::Add => match (lv, rv) {
                        (Some((l0, l1)), Some((r0, r1))) => {
                            (l0 >= 0.0 && r1 <= 0.0) || (l1 <= 0.0 && r0 >= 0.0)
                        }
                        _ => false,
                    },
                    BinOp::Mul => {
                        lv.is_some_and(|(l0, l1)| l0 >= -1.0 && l1 <= 1.0)
                            || rv.is_some_and(|(r0, r1)| r0 >= -1.0 && r1 <= 1.0)
                    }
                    BinOp::Div => rv.is_some_and(|(r0, r1)| r0 >= 1.0 || r1 <= -1.0),
                    _ => false,
                }
            }
            ExprKind::Call { callee, args } => {
                if let ExprKind::Ident(fname) = &callee.kind {
                    if fname == "int_to_float" && args.len() == 1 {
                        return true;
                    }
                    if let Some(fdecl) = self.resolve_pure_fn(fname, args, self_var) {
                        if let Some((is_fin, _)) =
                            self.eval_pure_fn_float_summary(&fdecl, args, self_var, depth)
                        {
                            if is_fin {
                                return true;
                            }
                        }
                    }
                }
                false
            }
            ExprKind::If { cond, then_block, else_branch } => {
                let mut te = self.clone();
                te.assume_expr(cond, self_var);
                te.assume_float_expr(cond, self_var);
                let Some(tb_env) = te.eval_block_env(then_block, self_var) else {
                    return false;
                };
                let ok_t = then_block
                    .tail
                    .as_deref()
                    .is_some_and(|e| tb_env.eval_is_finite_with_prec(e, self_var, default_prec));
                if !ok_t {
                    return false;
                }
                if let Some(eb) = else_branch {
                    let mut ee = self.clone();
                    let neg = Expr {
                        kind: ExprKind::Unary {
                            op: UnOp::Not,
                            expr: cond.clone(),
                        },
                        span: cond.span,
                    };
                    ee.assume_expr(&neg, self_var);
                    ee.assume_float_expr(&neg, self_var);
                    ee.eval_is_finite_with_prec(eb, self_var, default_prec)
                } else {
                    false
                }
            }
            ExprKind::Block(b) => {
                let Some(benv) = self.eval_block_env(b, self_var) else {
                    return false;
                };
                b.tail
                    .as_deref()
                    .is_some_and(|e| benv.eval_is_finite_with_prec(e, self_var, default_prec))
            }
            _ => false,
        }
    }

    /// Evaluates a `pure fn` call's sound L0 float summary `(is_finite, Option<(lo, hi)>)` from:
    ///   1. Refined return type alias predicate (if any),
    ///   2. Explicit `ensures` contracts (with caller-proven argument intervals & finiteness bound),
    ///   3. Bounded non-recursive L0 body unfolding (depth <= 2) for pure `Float64`/`Float32` bodies.
    /// Strictly Fail-Closed: refuses `Float16`/`BFloat16`, never invents bounds on unproved `NaN` args.
    fn eval_pure_fn_float_summary(
        &self,
        fdecl: &FnDecl,
        args: &[CallArg],
        self_var: Option<&str>,
        depth: usize,
    ) -> Option<(bool, Option<(f64, f64)>)> {
        let ret_sk = fdecl
            .ret_ty
            .as_ref()
            .and_then(|rt| self.resolve_base_scalar(rt))
            .filter(|sk| sk.is_float());
        if matches!(ret_sk, Some(ScalarKind::F16 | ScalarKind::BF16)) {
            return None;
        }

        let mut senv = L0Env {
            pure_fns: self.pure_fns.clone(),
            pure_fn_overloads: self.pure_fn_overloads.clone(),
            type_aliases: self.type_aliases.clone(),
            ..Default::default()
        };
        if let Some(sk) = ret_sk {
            senv.float_precisions.insert("result".into(), sk);
        }

        // Bind caller-proven argument facts into `senv` under parameter names.
        for (i, param) in fdecl.params.iter().enumerate() {
            let Some(arg) = args.get(i) else {
                break;
            };
            let p_sk = self
                .resolve_base_scalar(&param.ty)
                .filter(|sk| sk.is_float());
            if matches!(p_sk, Some(ScalarKind::F16 | ScalarKind::BF16)) {
                return None;
            }
            if let Some(sk) = p_sk {
                senv.float_precisions.insert(param.name.clone(), sk);
                if self.eval_is_finite_with_prec(&arg.value, self_var, Some(sk)) {
                    senv.finite_floats.insert(param.name.clone());
                }
                if let Some((lo_raw, hi_raw)) =
                    self.eval_abs_float_with_prec(&arg.value, self_var, Some(sk))
                {
                    if !lo_raw.is_nan() && !hi_raw.is_nan() {
                        let (lo, hi) = if sk == ScalarKind::F32 {
                            (f64_to_f32_down(lo_raw) as f64, f64_to_f32_up(hi_raw) as f64)
                        } else {
                            (lo_raw, hi_raw)
                        };
                        if lo <= hi {
                            senv.floats.insert(param.name.clone(), (lo, hi));
                            if lo > 0.0 || hi < 0.0 {
                                senv.nonzero_floats.insert(param.name.clone());
                            }
                        }
                    }
                }
            } else {
                let abs_i = self.eval_abs_int(&arg.value, self_var);
                senv.ints.insert(param.name.clone(), abs_i);
            }
        }

        // 1. Return type alias refinement predicate
        if let Some(TypeExpr::Named { name: rty, args: rargs, .. }) = &fdecl.ret_ty {
            if let Some(alias) = self.type_aliases.get(rty) {
                if let Some(pred) = instantiate_alias_predicate(alias, rargs) {
                    senv.assume_expr(&pred, Some("result"));
                    senv.assume_float_expr(&pred, Some("result"));
                }
            }
        }
        // 2. Explicit `ensures` contracts
        for ens in &fdecl.ensures {
            senv.assume_expr(ens, Some("result"));
            senv.assume_float_expr(ens, Some("result"));
        }

        let mut iv = senv.floats.get("result").copied();
        let mut is_fin = senv.finite_floats.contains("result")
            || iv.is_some_and(|(lo, hi)| lo.is_finite() && hi.is_finite());

        // 3. Bounded non-recursive L0 body unfolding for pure Float64/Float32 bodies
        if depth < 2
            && args.len() == fdecl.params.len()
            && ret_sk.is_some()
            && (!is_fin || iv.is_none())
            && !fdecl.body.stmts.iter().any(|s| !matches!(s, Stmt::Let { .. }))
        {
            if let Some(benv) = senv.eval_block_env(&fdecl.body, None) {
                if let Some(tail) = fdecl.body.tail.as_deref() {
                    if let Some((blo, bhi)) =
                        benv.eval_abs_float_with_prec_depth(tail, None, ret_sk, depth + 1)
                    {
                        if !blo.is_nan() && !bhi.is_nan() && blo <= bhi {
                            iv = Some(match iv {
                                Some((lo, hi)) => (lo.max(blo), hi.min(bhi)),
                                None => (blo, bhi),
                            });
                            if blo.is_finite() && bhi.is_finite() {
                                is_fin = true;
                            }
                        }
                    }
                    if !is_fin
                        && benv.eval_is_finite_with_prec_depth(tail, None, ret_sk, depth + 1)
                    {
                        is_fin = true;
                    }
                }
            }
        }

        if is_fin || iv.is_some() {
            Some((is_fin, iv))
        } else {
            None
        }
    }

    pub fn eval_abs_float(&self, expr: &Expr, self_var: Option<&str>) -> Option<(f64, f64)> {
        self.eval_abs_float_with_prec(expr, self_var, None)
    }

    pub fn eval_abs_float_with_prec(
        &self,
        expr: &Expr,
        self_var: Option<&str>,
        default_prec: Option<ScalarKind>,
    ) -> Option<(f64, f64)> {
        self.eval_abs_float_with_prec_depth(expr, self_var, default_prec, 0)
    }

    fn eval_abs_float_with_prec_depth(
        &self,
        expr: &Expr,
        self_var: Option<&str>,
        default_prec: Option<ScalarKind>,
        depth: usize,
    ) -> Option<(f64, f64)> {
        match &expr.kind {
            ExprKind::Float(x) if x.is_finite() => match default_prec {
                Some(ScalarKind::F32) => {
                    let v = (*x as f32) as f64;
                    Some((v, v))
                }
                Some(ScalarKind::F16 | ScalarKind::BF16) => None,
                _ => Some((*x, *x)),
            },
            ExprKind::Int(n) => match default_prec {
                Some(ScalarKind::F32) => {
                    let f = (*n as f32) as f64;
                    Some((f, f))
                }
                Some(ScalarKind::F16 | ScalarKind::BF16) => None,
                _ => {
                    let f = *n as f64;
                    Some((f, f))
                }
            },
            ExprKind::Ident(s) => {
                let k = resolve_self(s, self_var);
                self.floats.get(&k).copied()
            }
            ExprKind::Field { .. } => {
                let k = expr_var_name(expr, self_var)?;
                self.floats.get(&k).copied()
            }
            ExprKind::Old(inner) => {
                let k = expr_var_name(expr, self_var)?;
                self.floats
                    .get(&k)
                    .copied()
                    .or_else(|| self.eval_abs_float_with_prec_depth(inner, self_var, default_prec, depth))
            }
            ExprKind::Cast { expr: inner, ty } => match self.resolve_base_scalar(ty) {
                Some(ScalarKind::F64) => self.eval_abs_float_with_prec_depth(inner, self_var, None, depth),
                Some(ScalarKind::F32) => {
                    // Narrowing `f64 -> f32` rounds via monotonic IEEE-754 RNE (and may overflow to `±Inf`)!
                    let (lo, hi) = self.eval_abs_float_with_prec_depth(inner, self_var, None, depth)?;
                    if lo.is_nan() || hi.is_nan() {
                        return None;
                    }
                    let lo32 = (lo as f32) as f64;
                    let hi32 = (hi as f32) as f64;
                    if lo32.is_nan() || hi32.is_nan() {
                        None
                    } else {
                        Some((lo32, hi32))
                    }
                }
                // `Float16`, `BFloat16`, integer casts: do NOT fabricate a `Float64` interval!
                _ => None,
            },
            ExprKind::Unary { op: UnOp::Neg, expr: inner } => {
                let (lo, hi) = self.eval_abs_float_with_prec_depth(inner, self_var, default_prec, depth)?;
                Some((-hi, -lo))
            }
            ExprKind::Binary { op, left, right } => {
                let eff_prec = match self.expr_float_prec(expr, self_var) {
                    Some(FloatPrec::SubF32) => FloatPrec::SubF32,
                    Some(FloatPrec::F32) => FloatPrec::F32,
                    Some(FloatPrec::F64) => FloatPrec::F64,
                    Some(FloatPrec::Literal) | None => default_prec
                        .and_then(Self::scalar_to_float_prec)
                        .unwrap_or(FloatPrec::F64),
                };
                if eff_prec == FloatPrec::SubF32 {
                    return None;
                }
                if eff_prec == FloatPrec::F32 {
                    let (l0_raw, l1_raw) =
                        self.eval_abs_float_with_prec_depth(left, self_var, Some(ScalarKind::F32), depth)?;
                    let (r0_raw, r1_raw) =
                        self.eval_abs_float_with_prec_depth(right, self_var, Some(ScalarKind::F32), depth)?;
                    if l0_raw.is_nan() || l1_raw.is_nan() || r0_raw.is_nan() || r1_raw.is_nan() {
                        return None;
                    }
                    let (l0, l1) = if let ExprKind::Float(x) = left.kind {
                        let v = x as f32;
                        (v, v)
                    } else {
                        (f64_to_f32_down(l0_raw), f64_to_f32_up(l1_raw))
                    };
                    let (r0, r1) = if let ExprKind::Float(x) = right.kind {
                        let v = x as f32;
                        (v, v)
                    } else {
                        (f64_to_f32_down(r0_raw), f64_to_f32_up(r1_raw))
                    };
                    let res32 = match op {
                        BinOp::Add => {
                            let lo = l0 + r0;
                            let hi = l1 + r1;
                            if lo.is_nan() || hi.is_nan() { None } else { Some((lo, hi)) }
                        }
                        BinOp::Sub => {
                            let lo = l0 - r1;
                            let hi = l1 - r0;
                            if lo.is_nan() || hi.is_nan() { None } else { Some((lo, hi)) }
                        }
                        BinOp::Mul => {
                            if l0.is_finite() && l1.is_finite() && r0.is_finite() && r1.is_finite() {
                                let ps = [l0 * r0, l0 * r1, l1 * r0, l1 * r1];
                                if ps.iter().any(|v| v.is_nan()) {
                                    None
                                } else {
                                    let mn = ps.iter().copied().fold(f32::INFINITY, f32::min);
                                    let mx = ps.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                                    Some((mn, mx))
                                }
                            } else if l0 > 0.0 && r0 > 0.0 {
                                let lo = l0 * r0;
                                let hi = l1 * r1;
                                if lo.is_nan() || hi.is_nan() { None } else { Some((lo, hi)) }
                            } else {
                                None
                            }
                        }
                        BinOp::Div if r0 > 0.0 || r1 < 0.0 => {
                            if l0.is_finite() && l1.is_finite() && r0.is_finite() && r1.is_finite() {
                                let qs = [l0 / r0, l0 / r1, l1 / r0, l1 / r1];
                                if qs.iter().any(|v| v.is_nan()) {
                                    None
                                } else {
                                    let mn = qs.iter().copied().fold(f32::INFINITY, f32::min);
                                    let mx = qs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                                    Some((mn, mx))
                                }
                            } else if l0 >= 0.0 && r0 > 0.0 && r1.is_finite() {
                                let hi = if l1.is_finite() { l1 / r0 } else { f32::INFINITY };
                                if hi.is_nan() { None } else { Some((0.0_f32, hi)) }
                            } else {
                                None
                            }
                        }
                        _ => None,
                    }?;
                    return Some((res32.0 as f64, res32.1 as f64));
                }
                let (l0, l1) = self.eval_abs_float_with_prec_depth(left, self_var, default_prec, depth)?;
                let (r0, r1) = self.eval_abs_float_with_prec_depth(right, self_var, default_prec, depth)?;
                if l0.is_nan() || l1.is_nan() || r0.is_nan() || r1.is_nan() {
                    return None;
                }
                match op {
                    BinOp::Add => {
                        let lo = l0 + r0;
                        let hi = l1 + r1;
                        if lo.is_nan() || hi.is_nan() {
                            None
                        } else {
                            Some((lo, hi))
                        }
                    }
                    BinOp::Sub => {
                        let lo = l0 - r1;
                        let hi = l1 - r0;
                        if lo.is_nan() || hi.is_nan() {
                            None
                        } else {
                            Some((lo, hi))
                        }
                    }
                    BinOp::Mul => {
                        if l0.is_finite() && l1.is_finite() && r0.is_finite() && r1.is_finite() {
                            let ps = [l0 * r0, l0 * r1, l1 * r0, l1 * r1];
                            if ps.iter().any(|v| v.is_nan()) {
                                return None;
                            }
                            let mn = ps.iter().copied().fold(f64::INFINITY, f64::min);
                            let mx = ps.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                            Some((mn, mx))
                        } else if l0 > 0.0 && r0 > 0.0 {
                            let lo = l0 * r0;
                            let hi = l1 * r1;
                            if lo.is_nan() || hi.is_nan() {
                                None
                            } else {
                                Some((lo, hi))
                            }
                        } else {
                            // `0.0 * Inf` produces `NaN`; refuse to fabricate a finite interval!
                            None
                        }
                    }
                    BinOp::Div if r0 > 0.0 || r1 < 0.0 => {
                        if l0.is_finite() && l1.is_finite() && r0.is_finite() && r1.is_finite() {
                            let qs = [l0 / r0, l0 / r1, l1 / r0, l1 / r1];
                            if qs.iter().any(|v| v.is_nan()) {
                                return None;
                            }
                            let mn = qs.iter().copied().fold(f64::INFINITY, f64::min);
                            let mx = qs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                            Some((mn, mx))
                        } else if l0 >= 0.0 && r0 > 0.0 && r1.is_finite() {
                            let hi = if l1.is_finite() { l1 / r0 } else { f64::INFINITY };
                            if hi.is_nan() { None } else { Some((0.0, hi)) }
                        } else {
                            None
                        }
                    }
                    _ => None,
                }
            }
            ExprKind::Call { callee, args } => {
                if let ExprKind::Ident(fname) = &callee.kind {
                    if fname == "int_to_float" && args.len() == 1 {
                        let a = self.eval_abs_int(&args[0].value, self_var);
                        let lo = if a.interval.min <= i64::MIN as i128 { f64::NEG_INFINITY } else { a.interval.min as f64 };
                        let hi = if a.interval.max >= i64::MAX as i128 { f64::INFINITY } else { a.interval.max as f64 };
                        return Some((lo, hi));
                    }
                    if let Some(fdecl) = self.resolve_pure_fn(fname, args, self_var) {
                        if let Some((_, iv)) =
                            self.eval_pure_fn_float_summary(&fdecl, args, self_var, depth)
                        {
                            return iv;
                        }
                    }
                }
                None
            }
            ExprKind::If { cond, then_block, else_branch } => {
                let mut te = self.clone();
                te.assume_expr(cond, self_var);
                te.assume_float_expr(cond, self_var);
                let tb_env = te.eval_block_env(then_block, self_var)?;
                let (t0, t1) = then_block
                    .tail
                    .as_deref()
                    .and_then(|e| tb_env.eval_abs_float_with_prec_depth(e, self_var, default_prec, depth))?;
                let eb = else_branch.as_deref()?;
                let mut ee = self.clone();
                let neg = Expr {
                    kind: ExprKind::Unary { op: UnOp::Not, expr: cond.clone() },
                    span: cond.span,
                };
                ee.assume_expr(&neg, self_var);
                ee.assume_float_expr(&neg, self_var);
                let (e0, e1) = ee.eval_abs_float_with_prec_depth(eb, self_var, default_prec, depth)?;
                if t0.is_nan() || t1.is_nan() || e0.is_nan() || e1.is_nan() {
                    return None;
                }
                Some((t0.min(e0), t1.max(e1)))
            }
            ExprKind::Block(b) => {
                let benv = self.eval_block_env(b, self_var)?;
                b.tail
                    .as_deref()
                    .and_then(|e| benv.eval_abs_float_with_prec_depth(e, self_var, default_prec, depth))
            }
            _ => None,
        }
    }

    pub fn assume_float_expr(&mut self, expr: &Expr, self_var: Option<&str>) {
        match &expr.kind {
            ExprKind::Unary { op: UnOp::Not, expr: inner } => {
                if let ExprKind::Binary { op, left, right } = &inner.kind {
                    // IEEE-754 soundness: `!(a < b)` implies `a >= b` ONLY when NEITHER `a` nor
                    // `b` can be `NaN`! When either operand may be `NaN`, `NaN < 0.0` is false
                    // (entering the else branch) yet `NaN >= 0.0` is ALSO false.
                    if self.eval_is_finite(left, self_var) && self.eval_is_finite(right, self_var) {
                        let flipped = match op {
                            BinOp::Lt => Some(BinOp::Ge),
                            BinOp::Le => Some(BinOp::Gt),
                            BinOp::Gt => Some(BinOp::Le),
                            BinOp::Ge => Some(BinOp::Lt),
                            _ => None,
                        };
                        if let Some(fop) = flipped {
                            let rewritten = Expr {
                                kind: ExprKind::Binary {
                                    op: fop,
                                    left: left.clone(),
                                    right: right.clone(),
                                },
                                span: inner.span,
                            };
                            self.assume_float_expr(&rewritten, self_var);
                        }
                    }
                }
            }
            ExprKind::Binary { op: BinOp::And, left, right } => {
                self.assume_float_expr(left, self_var);
                self.assume_float_expr(right, self_var);
            }
            ExprKind::Binary { op, left, right } => {
                if let Some(v) = expr_var_name(left, self_var) {
                    let v_sk = self.float_precisions.get(&v).copied();
                    if matches!(v_sk, Some(ScalarKind::F16 | ScalarKind::BF16)) {
                        return;
                    }
                    if let Some((r0_raw, r1_raw)) = self.eval_abs_float_with_prec(right, self_var, v_sk) {
                        // In `Float32` comparisons (`x <= 16777219.0`), runtime rounds the RHS
                        // literal to `f32` (`16777220.0_f32`) BEFORE comparing; ensure outward
                        // rounding in `f32` so `x <= 16777219.0` records upper bound `16777220.0`!
                        let (r0, r1) = if v_sk == Some(ScalarKind::F32) {
                            (f64_to_f32_down(r0_raw) as f64, f64_to_f32_up(r1_raw) as f64)
                        } else {
                            (r0_raw, r1_raw)
                        };
                        let (cur_lo, cur_hi) = self.floats.get(&v).copied().unwrap_or((f64::NEG_INFINITY, f64::INFINITY));
                        let (nlo, nhi) = match op {
                            BinOp::Ge | BinOp::Gt => {
                                if (*op == BinOp::Gt && r0 >= 0.0) || (*op == BinOp::Ge && r0 > 0.0) {
                                    self.nonzero_floats.insert(v.clone());
                                }
                                (cur_lo.max(r0), cur_hi)
                            }
                            BinOp::Le | BinOp::Lt => {
                                if (*op == BinOp::Lt && r1 <= 0.0) || (*op == BinOp::Le && r1 < 0.0) {
                                    self.nonzero_floats.insert(v.clone());
                                }
                                (cur_lo, cur_hi.min(r1))
                            }
                            BinOp::Eq => (cur_lo.max(r0), cur_hi.min(r1)),
                            _ => (cur_lo, cur_hi),
                        };
                        if nlo <= nhi {
                            self.floats.insert(v, (nlo, nhi));
                        }
                        return;
                    }
                }
                if let Some(v) = expr_var_name(right, self_var) {
                    let v_sk = self.float_precisions.get(&v).copied();
                    if matches!(v_sk, Some(ScalarKind::F16 | ScalarKind::BF16)) {
                        return;
                    }
                    if let Some((l0_raw, l1_raw)) = self.eval_abs_float_with_prec(left, self_var, v_sk) {
                        let (l0, l1) = if v_sk == Some(ScalarKind::F32) {
                            (f64_to_f32_down(l0_raw) as f64, f64_to_f32_up(l1_raw) as f64)
                        } else {
                            (l0_raw, l1_raw)
                        };
                        let (cur_lo, cur_hi) = self.floats.get(&v).copied().unwrap_or((f64::NEG_INFINITY, f64::INFINITY));
                        let (nlo, nhi) = match op {
                            BinOp::Le | BinOp::Lt => {
                                if (*op == BinOp::Lt && l0 >= 0.0) || (*op == BinOp::Le && l0 > 0.0) {
                                    self.nonzero_floats.insert(v.clone());
                                }
                                (cur_lo.max(l0), cur_hi)
                            }
                            BinOp::Ge | BinOp::Gt => {
                                if (*op == BinOp::Gt && l1 <= 0.0) || (*op == BinOp::Ge && l1 < 0.0) {
                                    self.nonzero_floats.insert(v.clone());
                                }
                                (cur_lo, cur_hi.min(l1))
                            }
                            BinOp::Eq => (cur_lo.max(l0), cur_hi.min(l1)),
                            _ => (cur_lo, cur_hi),
                        };
                        if nlo <= nhi {
                            self.floats.insert(v, (nlo, nhi));
                        }
                    }
                }
            }
            _ => {}
        }
    }

    /// Assume a predicate holds (for parameter refinements, `requires`, `if` guards, `assert`).
    pub fn assume_expr(&mut self, expr: &Expr, self_var: Option<&str>) {
        match &expr.kind {
            ExprKind::Binary { op, left, right } => match op {
                BinOp::And => {
                    self.assume_expr(left, self_var);
                    self.assume_expr(right, self_var);
                }
                BinOp::Gt | BinOp::Ge | BinOp::Lt | BinOp::Le | BinOp::Eq | BinOp::Ne => {
                    self.assume_cmp(*op, left, right, self_var);
                }
                _ => {}
            },
            ExprKind::Ident(name) => {
                let key = resolve_self(name, self_var);
                self.bools.insert(key, true);
            }
            ExprKind::Call { callee, args } => {
                if matches!(&callee.kind, ExprKind::Ident(f) if f == "is_finite") && args.len() == 1 {
                    if let Some(v) = expr_var_name(&args[0].value, self_var) {
                        self.finite_floats.insert(v);
                    }
                }
                if let Some(ck) = canonical_pred_call(callee, args, self_var) {
                    self.proved_calls.insert(ck);
                }
            }
            ExprKind::Unary {
                op: UnOp::Not,
                expr: inner,
            } => match &inner.kind {
                ExprKind::Ident(name) => {
                    let key = resolve_self(name, self_var);
                    self.bools.insert(key, false);
                }
                ExprKind::Unary {
                    op: UnOp::Not,
                    expr: double,
                } => self.assume_expr(double, self_var),
                ExprKind::Binary { op, left, right } => match op {
                    BinOp::Or => {
                        let nl = Expr {
                            kind: ExprKind::Unary {
                                op: UnOp::Not,
                                expr: left.clone(),
                            },
                            span: left.span,
                        };
                        let nr = Expr {
                            kind: ExprKind::Unary {
                                op: UnOp::Not,
                                expr: right.clone(),
                            },
                            span: right.span,
                        };
                        self.assume_expr(&nl, self_var);
                        self.assume_expr(&nr, self_var);
                    }
                    BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                        // IEEE-754 soundness: `!(x < y)` implies `x >= y` ONLY for integers OR when
                        // BOTH floating-point operands are statically proved non-NaN (`is_finite`).
                        // Otherwise `NaN < y` is false (entering `else`) yet `NaN >= y` is ALSO false!
                        let is_float_ord = self.expr_is_float(left, self_var)
                            || self.expr_is_float(right, self_var);
                        if !is_float_ord
                            || (self.eval_is_finite(left, self_var)
                                && self.eval_is_finite(right, self_var))
                        {
                            let flipped = match op {
                                BinOp::Lt => BinOp::Ge,
                                BinOp::Le => BinOp::Gt,
                                BinOp::Gt => BinOp::Le,
                                BinOp::Ge => BinOp::Lt,
                                _ => unreachable!(),
                            };
                            self.assume_cmp(flipped, left, right, self_var);
                        }
                    }
                    BinOp::Eq => self.assume_cmp(BinOp::Ne, left, right, self_var),
                    BinOp::Ne => self.assume_cmp(BinOp::Eq, left, right, self_var),
                    _ => {}
                },
                _ => {}
            },
            _ => {}
        }
    }

    fn assume_cmp(&mut self, op: BinOp, left: &Expr, right: &Expr, self_var: Option<&str>) {
        let is_float_cmp =
            self.expr_is_float(left, self_var) || self.expr_is_float(right, self_var);
        if is_float_cmp {
            // For positive float comparisons (`a < b`, `a <= b`, `a > b`, `a >= b`, `a == b`),
            // neither operand can be `NaN` when the comparison holds, so relational ordering in
            // `self.diffs` is sound; skip integer-only `mod`/interval/product refinements.
            if let (Some(a), Some(b)) = (
                expr_var_name(left, self_var),
                expr_var_name(right, self_var),
            ) {
                match op {
                    BinOp::Le => {
                        self.diffs.insert((a, b), 0);
                    }
                    BinOp::Lt => {
                        self.diffs.insert((a, b), -1);
                    }
                    BinOp::Ge => {
                        self.diffs.insert((b, a), 0);
                    }
                    BinOp::Gt => {
                        self.diffs.insert((b, a), -1);
                    }
                    BinOp::Eq => {
                        self.diffs.insert((a.clone(), b.clone()), 0);
                        self.diffs.insert((b, a), 0);
                    }
                    _ => {}
                }
            }
            return;
        }
        // Pattern: `x % m == r` or `x % 2 != 0`
        if let ExprKind::Binary {
            op: BinOp::Mod,
            left: mod_lhs,
            right: mod_rhs,
        } = &left.kind
        {
            if let (Some(var), Some(m), Some(r)) = (
                expr_var_name(mod_lhs, self_var),
                self.eval_const_int(mod_rhs, self_var),
                self.eval_const_int(right, self_var),
            ) {
                if op == BinOp::Eq && m > 0 {
                    let cur = self.get_int(&var);
                    self.set_int(var, cur.refine_cong(Congruence::new(m, r)));
                    return;
                }
                if op == BinOp::Ne && m == 2 && r == 0 {
                    let cur = self.get_int(&var);
                    self.set_int(var, cur.refine_cong(Congruence::new(2, 1)));
                    return;
                }
                if op == BinOp::Ne && m == 2 && r == 1 {
                    let cur = self.get_int(&var);
                    self.set_int(var, cur.refine_cong(Congruence::new(2, 0)));
                    return;
                }
            }
        }

        // Pattern: `var <op> const` or `const <op> var`
        if let (Some(var), Some(c)) = (
            expr_var_name(left, self_var),
            self.eval_const_int(right, self_var),
        ) {
            let mut cur = self.get_int(&var);
            match op {
                BinOp::Gt => cur = cur.refine_interval(Interval { min: c + 1, max: i64::MAX as i128 }),
                BinOp::Ge => cur = cur.refine_interval(Interval { min: c, max: i64::MAX as i128 }),
                BinOp::Lt => cur = cur.refine_interval(Interval { min: i64::MIN as i128, max: c - 1 }),
                BinOp::Le => cur = cur.refine_interval(Interval { min: i64::MIN as i128, max: c }),
                BinOp::Eq => cur = cur.refine_interval(Interval::exact(c)),
                BinOp::Ne => {
                    if c == 0 {
                        cur.non_zero = true;
                    }
                    if cur.interval.min == c && c < i64::MAX as i128 {
                        cur = cur.refine_interval(Interval {
                            min: c + 1,
                            max: cur.interval.max,
                        });
                    } else if cur.interval.max == c && c > i64::MIN as i128 {
                        cur = cur.refine_interval(Interval {
                            min: cur.interval.min,
                            max: c - 1,
                        });
                    }
                }
                _ => {}
            }
            self.set_int(var.clone(), cur);
            self.propagate_diff_alias_bounds(&var);
            return;
        }
        if let (Some(c), Some(var)) = (
            self.eval_const_int(left, self_var),
            expr_var_name(right, self_var),
        ) {
            let flipped = match op {
                BinOp::Gt => BinOp::Lt,
                BinOp::Ge => BinOp::Le,
                BinOp::Lt => BinOp::Gt,
                BinOp::Le => BinOp::Ge,
                other => other,
            };
            self.assume_cmp(flipped, right, left, self_var);
            let _ = (c, var);
            return;
        }

        // Difference bound: `a + ca <op> b + cb` (subsumes `a <= b`, `a < b`, `i == len(xs) - 1`, `j == len(xs)`)
        if let (Some((a, ca)), Some((b, cb))) = (
            self.expr_var_offset(left, self_var),
            self.expr_var_offset(right, self_var),
        ) {
            if a != b {
                match op {
                    BinOp::Le => {
                        if let Some(d) = cb.checked_sub(ca) {
                            self.record_diff(a, b, d);
                        }
                    }
                    BinOp::Lt => {
                        if let Some(d) = cb.checked_sub(ca).and_then(|v| v.checked_sub(1)) {
                            self.record_diff(a, b, d);
                        }
                    }
                    BinOp::Ge => {
                        if let Some(d) = ca.checked_sub(cb) {
                            self.record_diff(b, a, d);
                        }
                    }
                    BinOp::Gt => {
                        if let Some(d) = ca.checked_sub(cb).and_then(|v| v.checked_sub(1)) {
                            self.record_diff(b, a, d);
                        }
                    }
                    BinOp::Eq => {
                        if let Some(d1) = cb.checked_sub(ca) {
                            self.record_diff(a.clone(), b.clone(), d1);
                        }
                        if let Some(d2) = ca.checked_sub(cb) {
                            self.record_diff(b, a, d2);
                        }
                    }
                    _ => {}
                }
            }
        }

        // Linear difference alias (`let m = hi - lo + 1`) and binary-search midpoint (`let mid = lo + (hi - lo) / 2`)
        if op == BinOp::Eq {
            if let Some(var) = expr_var_name(left, self_var) {
                if let Some((a, b, c0)) = self.expr_var_diff_offset(right, self_var) {
                    if var != a && var != b && a != b {
                        self.diff_aliases.insert(var.clone(), (a.clone(), b.clone(), c0));
                        let mut cur = self.get_int(&var);
                        if let Some((d_ba, _)) = self.diff_path_upper_bound(&b, &a, 3) {
                            // b - a <= d_ba  ==>  a - b >= -d_ba  ==>  var >= c0 - d_ba
                            if let Some(lo_b) = c0.checked_sub(d_ba) {
                                cur = cur.refine_interval(Interval {
                                    min: lo_b,
                                    max: i64::MAX as i128,
                                });
                            }
                        }
                        if let Some((d_ab, _)) = self.diff_path_upper_bound(&a, &b, 3) {
                            // a - b <= d_ab  ==>  var <= d_ab + c0
                            if let Some(hi_b) = d_ab.checked_add(c0) {
                                cur = cur.refine_interval(Interval {
                                    min: i64::MIN as i128,
                                    max: hi_b,
                                });
                            }
                        }
                        self.set_int(var.clone(), cur);
                        self.propagate_diff_alias_bounds(&var);
                    }
                } else if let Some((a, b)) = self.match_midpoint_expr(right, self_var) {
                    // Determine ordered `(lo, hi)` pair with `lo >= 0` and `lo <= hi` (or `lo < hi`).
                    let pair = if self.get_int(&a).interval.min >= 0 {
                        if let Some((d, _)) = self.diff_path_upper_bound(&a, &b, 3) {
                            if d <= 0 { Some((a.clone(), b.clone(), d)) } else { None }
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                    .or_else(|| {
                        if self.get_int(&b).interval.min >= 0 {
                            if let Some((d, _)) = self.diff_path_upper_bound(&b, &a, 3) {
                                if d <= 0 { Some((b.clone(), a.clone(), d)) } else { None }
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    });
                    if let Some((lo, hi, d_lo_hi)) = pair {
                        if var != lo && var != hi {
                            self.record_diff(lo.clone(), var.clone(), 0); // lo <= mid
                            if d_lo_hi <= -1 {
                                self.record_diff(var.clone(), hi.clone(), -1); // mid < hi
                            } else {
                                self.record_diff(var.clone(), hi.clone(), 0); // mid <= hi
                            }
                            let lo_min = self.get_int(&lo).interval.min;
                            let hi_max = self.get_int(&hi).interval.max;
                            let cur = self.get_int(&var).refine_interval(Interval {
                                min: lo_min,
                                max: if d_lo_hi <= -1 {
                                    hi_max.saturating_sub(1)
                                } else {
                                    hi_max
                                },
                            });
                            self.set_int(var, cur);
                        }
                    }
                }
            }
        }

        // Symbolic product lower bounds: `var == a * b` / `var >= a * b` (and flipped `a * b == var` / `a * b <= var`)
        if matches!(op, BinOp::Eq | BinOp::Ge) {
            if let Some(lhs_v) = expr_var_name(left, self_var) {
                if let ExprKind::Binary {
                    op: BinOp::Mul,
                    left: m1,
                    right: m2,
                } = &right.kind
                {
                    if let (Some(a), Some(b)) =
                        (expr_var_name(m1, self_var), expr_var_name(m2, self_var))
                    {
                        self.record_product_lb(lhs_v, a, b);
                    }
                }
            }
        }
        if matches!(op, BinOp::Eq | BinOp::Le) {
            if let Some(rhs_v) = expr_var_name(right, self_var) {
                if let ExprKind::Binary {
                    op: BinOp::Mul,
                    left: m1,
                    right: m2,
                } = &left.kind
                {
                    if let (Some(a), Some(b)) =
                        (expr_var_name(m1, self_var), expr_var_name(m2, self_var))
                    {
                        self.record_product_lb(rhs_v, a, b);
                    }
                }
            }
        }

        // General interval refinement: `var <op> expr` refines `var` using `eval_abs_int(expr).interval`
        if let Some(var) = expr_var_name(left, self_var) {
            let ri = self.eval_abs_int(right, self_var).interval;
            let mut cur = self.get_int(&var);
            match op {
                BinOp::Le => cur = cur.refine_interval(Interval { min: i64::MIN as i128, max: ri.max }),
                BinOp::Lt => cur = cur.refine_interval(Interval { min: i64::MIN as i128, max: ri.max.saturating_sub(1) }),
                BinOp::Ge => cur = cur.refine_interval(Interval { min: ri.min, max: i64::MAX as i128 }),
                BinOp::Gt => cur = cur.refine_interval(Interval { min: ri.min.saturating_add(1), max: i64::MAX as i128 }),
                BinOp::Eq => cur = cur.refine_interval(ri),
                _ => {}
            }
            self.set_int(var.clone(), cur);
            self.propagate_diff_alias_bounds(&var);
        } else if let Some(var) = expr_var_name(right, self_var) {
            let li = self.eval_abs_int(left, self_var).interval;
            let mut cur = self.get_int(&var);
            match op {
                BinOp::Ge => cur = cur.refine_interval(Interval { min: i64::MIN as i128, max: li.max }),
                BinOp::Gt => cur = cur.refine_interval(Interval { min: i64::MIN as i128, max: li.max.saturating_sub(1) }),
                BinOp::Le => cur = cur.refine_interval(Interval { min: li.min, max: i64::MAX as i128 }),
                BinOp::Lt => cur = cur.refine_interval(Interval { min: li.min.saturating_add(1), max: i64::MAX as i128 }),
                BinOp::Eq => cur = cur.refine_interval(li),
                _ => {}
            }
            self.set_int(var.clone(), cur);
            self.propagate_diff_alias_bounds(&var);
        }
    }

    /// Evaluate abstract integer semantics of an expression.
    pub fn eval_abs_int(&self, expr: &Expr, self_var: Option<&str>) -> AbsInt {
        match &expr.kind {
            ExprKind::Int(n) => AbsInt::exact(*n as i128),
            ExprKind::Cast { expr: inner, ty } => {
                let a = self.eval_abs_int(inner, self_var);
                if let TypeExpr::Named { name, .. } = ty {
                    if let Some(sk) = taut_syntax::ScalarKind::from_name(name) {
                        if sk.is_int() {
                            if let (Some(lo), Some(hi)) = (sk.min_i128(), sk.max_i128()) {
                                if a.interval.min >= lo && a.interval.max <= hi {
                                    return a;
                                }
                                if sk == taut_syntax::ScalarKind::U64 {
                                    if let ExprKind::Int(n) = &inner.kind {
                                        return AbsInt::exact((*n as u64) as i128);
                                    }
                                }
                                return AbsInt {
                                    interval: Interval { min: lo, max: hi },
                                    cong: Congruence::TOP,
                                    non_zero: false,
                                };
                            }
                        }
                    }
                }
                a
            }
            ExprKind::Ident(s) => {
                let key = resolve_self(s, self_var);
                self.get_int(&key)
            }
            ExprKind::Old(_) => {
                if let Some(k) = expr_var_name(expr, self_var) {
                    self.get_int(&k)
                } else {
                    AbsInt::top()
                }
            }
            ExprKind::Call { callee, args }
                if matches!(&callee.kind, ExprKind::Ident(s) if s == "len") && args.len() == 1 =>
            {
                if let ExprKind::List(elems) = &args[0].value.kind {
                    return AbsInt::exact(elems.len() as i128);
                }
                if let Some(k) = expr_var_name(expr, self_var) {
                    self.get_int(&k)
                } else {
                    AbsInt {
                        interval: Interval {
                            min: 0,
                            max: i64::MAX as i128,
                        },
                        cong: Congruence::TOP,
                        non_zero: false,
                    }
                }
            }
            ExprKind::Index { target, .. } => {
                if let Some(base) = expr_var_name(target, self_var) {
                    if let Some(elem_abs) = self.elem_ints.get(&base) {
                        return *elem_abs;
                    }
                }
                AbsInt::top()
            }
            ExprKind::Field { target, field } => {
                if let Some(base) = expr_var_name(target, self_var) {
                    let key = format!("{}.{}", base, field);
                    self.get_int(&key)
                } else {
                    AbsInt::top()
                }
            }
            ExprKind::Unary {
                op: UnOp::Neg,
                expr: inner,
            } => {
                let a = self.eval_abs_int(inner, self_var);
                AbsInt {
                    interval: Interval {
                        min: a.interval.max.saturating_neg(),
                        max: a.interval.min.saturating_neg(),
                    },
                    cong: Congruence::exact(-1).mul(a.cong),
                    non_zero: a.non_zero,
                }
            }
            ExprKind::Binary { op, left, right } => {
                let l = self.eval_abs_int(left, self_var);
                let r = self.eval_abs_int(right, self_var);
                match op {
                    BinOp::Add => {
                        let iv = l.interval.add(r.interval);
                        let cg = l.cong.add(r.cong);
                        let nz = iv.min > 0 || iv.max < 0 || (cg.modulus > 1 && cg.rem != 0);
                        AbsInt {
                            interval: iv,
                            cong: cg,
                            non_zero: nz,
                        }
                    }
                    BinOp::Sub => {
                        let iv = l.interval.sub(r.interval);
                        let cg = l.cong.sub(r.cong);
                        let nz = iv.min > 0 || iv.max < 0 || (cg.modulus > 1 && cg.rem != 0);
                        AbsInt {
                            interval: iv,
                            cong: cg,
                            non_zero: nz,
                        }
                    }
                    BinOp::Mul => {
                        let iv = l.interval.mul(r.interval);
                        let cg = l.cong.mul(r.cong);
                        let nz = (l.non_zero && r.non_zero)
                            || iv.min > 0
                            || iv.max < 0
                            || (cg.modulus > 1 && cg.rem != 0);
                        AbsInt {
                            interval: iv,
                            cong: cg,
                            non_zero: nz,
                        }
                    }
                    BinOp::Div => {
                        if r.interval.min == r.interval.max && r.interval.min > 0 {
                            let d = r.interval.min;
                            return AbsInt {
                                interval: Interval {
                                    min: l.interval.min / d,
                                    max: l.interval.max / d,
                                },
                                cong: if l.interval.min == l.interval.max {
                                    Congruence::exact(l.interval.min / d)
                                } else {
                                    Congruence::TOP
                                },
                                non_zero: (l.interval.min / d) > 0 || (l.interval.max / d) < 0,
                            };
                        }
                        AbsInt::top()
                    }
                    BinOp::Mod => {
                        if r.interval.min == r.interval.max && r.interval.min > 0 {
                            let m = r.interval.min;
                            if l.cong.modulus == 0 {
                                return AbsInt::exact(l.cong.rem % m);
                            }
                            if l.cong.modulus % m == 0 {
                                let rem = l.cong.rem.rem_euclid(m);
                                if l.interval.min >= 0 {
                                    return AbsInt::exact(rem);
                                }
                                return AbsInt {
                                    interval: Interval {
                                        min: -(m - 1),
                                        max: m - 1,
                                    },
                                    cong: Congruence::new(m, rem),
                                    non_zero: rem != 0,
                                };
                            }
                            return AbsInt {
                                interval: Interval {
                                    min: if l.interval.min >= 0 { 0 } else { -(m - 1) },
                                    max: m - 1,
                                },
                                cong: Congruence::TOP,
                                non_zero: false,
                            };
                        }
                        AbsInt::top()
                    }
                    BinOp::BitAnd => {
                        if r.interval.min >= 0 && r.interval.max <= i64::MAX as i128 {
                            return AbsInt {
                                interval: Interval {
                                    min: 0,
                                    max: r.interval.max,
                                },
                                cong: Congruence::TOP,
                                non_zero: false,
                            };
                        }
                        if l.interval.min >= 0 && l.interval.max <= i64::MAX as i128 {
                            return AbsInt {
                                interval: Interval {
                                    min: 0,
                                    max: l.interval.max,
                                },
                                cong: Congruence::TOP,
                                non_zero: false,
                            };
                        }
                        AbsInt::top()
                    }
                    BinOp::Shr => {
                        if r.interval.min == r.interval.max {
                            let k = r.interval.min;
                            if (0..=62).contains(&k)
                                && l.interval.min >= i64::MIN as i128
                                && l.interval.max <= i64::MAX as i128
                            {
                                let shift = k as u32;
                                let lo = (l.interval.min as i64) >> shift;
                                let hi = (l.interval.max as i64) >> shift;
                                return AbsInt {
                                    interval: Interval {
                                        min: lo as i128,
                                        max: hi as i128,
                                    },
                                    cong: Congruence::TOP,
                                    non_zero: lo > 0 || hi < 0,
                                };
                            }
                        }
                        AbsInt::top()
                    }
                    BinOp::Shl => {
                        if r.interval.min == r.interval.max {
                            let k = r.interval.min;
                            if (0..=60).contains(&k) && l.interval.min >= 0 {
                                let factor = 1i128 << (k as u32);
                                if let (Some(lo), Some(hi)) = (
                                    l.interval.min.checked_mul(factor),
                                    l.interval.max.checked_mul(factor),
                                ) {
                                    if hi <= i64::MAX as i128 {
                                        return AbsInt {
                                            interval: Interval { min: lo, max: hi },
                                            cong: Congruence::TOP,
                                            non_zero: lo > 0,
                                        };
                                    }
                                }
                            }
                        }
                        AbsInt::top()
                    }
                    _ => AbsInt::top(),
                }
            }
            ExprKind::Call { callee, args } => {
                if let ExprKind::GenericInst { expr: inner, .. } = &callee.kind {
                    if matches!(&inner.kind, ExprKind::Ident(n) if n == "refine_cast") && args.len() == 1 {
                        return self.eval_abs_int(&args[0].value, self_var);
                    }
                }
                if let ExprKind::Field { field, .. } = &callee.kind {
                    if matches!(field.as_str(), "len" | "byte_len" | "size") && args.is_empty() {
                        return AbsInt::top().refine_interval(Interval {
                            min: 0,
                            max: i64::MAX as i128,
                        });
                    }
                    if field == "byte_at" && args.len() == 1 {
                        return AbsInt::top().refine_interval(Interval { min: -1, max: 255 });
                    }
                }
                if let ExprKind::Ident(fname) = &callee.kind {
                    // Built-in core domain facts: `len(x) >= 0`, `byte_at(s, i) in [-1, 255]`
                    if fname == "len" && args.len() == 1 {
                        return AbsInt::top().refine_interval(Interval {
                            min: 0,
                            max: i64::MAX as i128,
                        });
                    }
                    if fname == "byte_at" && args.len() == 2 {
                        return AbsInt::top().refine_interval(Interval { min: -1, max: 255 });
                    }
                    // 1. Try exact bounded CTFE if all args evaluate to exact constants!
                    let mut const_args = Vec::new();
                    let mut all_const = true;
                    for a in args {
                        if let Some(v) = self.eval_const_int(&a.value, self_var) {
                            const_args.push(CtfeVal::Int(v));
                        } else if let Some(b) = self.eval_const_bool(&a.value, self_var) {
                            const_args.push(CtfeVal::Bool(b));
                        } else {
                            all_const = false;
                            break;
                        }
                    }
                    if all_const {
                        if let Some(CtfeVal::Int(v)) = self.ctfe_call(fname, &const_args, 256) {
                            return AbsInt::exact(v);
                        }
                    }
                    // 2. Otherwise use callee return-type refinement & `ensures` summary bounds on `result`!
                    if let Some(fdecl) = self.resolve_pure_fn(fname, args, self_var) {
                        let mut summary_env = L0Env {
                            pure_fns: self.pure_fns.clone(),
                            pure_fn_overloads: self.pure_fn_overloads.clone(),
                            type_aliases: self.type_aliases.clone(),
                            ..Default::default()
                        };
                        if let Some(TypeExpr::Named { name: rty, args: rargs, .. }) = &fdecl.ret_ty {
                            if let Some(alias) = self.type_aliases.get(rty) {
                                if let Some(pred) = instantiate_alias_predicate(alias, rargs) {
                                    summary_env.assume_expr(&pred, Some("result"));
                                }
                            }
                        }
                        for ens in &fdecl.ensures {
                            summary_env.assume_expr(ens, Some("result"));
                        }
                        return summary_env.get_int("result");
                    }
                    // 3. Higher-order function value call `f(args)` -> apply declared return refinement!
                    if let Some(TypeExpr::Named { name: rty, args: rargs, .. }) =
                        self.fn_var_ret_tys.get(fname)
                    {
                        if let Some(alias) = self.type_aliases.get(rty) {
                            if let Some(pred) = instantiate_alias_predicate(alias, rargs) {
                                let mut summary_env = L0Env {
                                    pure_fns: self.pure_fns.clone(),
                                    pure_fn_overloads: self.pure_fn_overloads.clone(),
                                    type_aliases: self.type_aliases.clone(),
                                    ..Default::default()
                                };
                                summary_env.assume_expr(&pred, Some("result"));
                                return summary_env.get_int("result");
                            }
                        }
                    }
                }
                AbsInt::top()
            }
            ExprKind::Block(blk) => {
                let Some(benv) = self.eval_block_env(blk, self_var) else {
                    return AbsInt::top();
                };
                if let Some(tail) = &blk.tail {
                    benv.eval_abs_int(tail, self_var)
                } else {
                    AbsInt::top()
                }
            }
            ExprKind::If {
                cond,
                then_block,
                else_branch,
            } => {
                let mut then_env = self.clone();
                then_env.assume_expr(cond, self_var);
                let then_val = then_env
                    .eval_block_env(then_block, self_var)
                    .and_then(|tb_env| then_block.tail.as_deref().map(|e| tb_env.eval_abs_int(e, self_var)))
                    .unwrap_or_else(AbsInt::top);
                if let Some(eb) = else_branch {
                    let mut else_env = self.clone();
                    let neg_cond = Expr {
                        kind: ExprKind::Unary {
                            op: UnOp::Not,
                            expr: cond.clone(),
                        },
                        span: cond.span,
                    };
                    else_env.assume_expr(&neg_cond, self_var);
                    let else_val = else_env.eval_abs_int(eb, self_var);
                    then_val.join(else_val)
                } else {
                    AbsInt::top()
                }
            }
            ExprKind::Match { arms, .. } => {
                let mut joined: Option<AbsInt> = None;
                for arm in arms {
                    // Skip diverging arm blocks (`{ return ... }`, `{ continue }`, `{ break }`)
                    if let ExprKind::Block(b) = &arm.body.kind {
                        if b.tail.is_none()
                            && matches!(
                                b.stmts.last(),
                                Some(Stmt::Return { .. } | Stmt::Break { .. } | Stmt::Continue { .. })
                            )
                        {
                            continue;
                        }
                    }
                    let mut bound = BTreeSet::new();
                    for pat in &arm.patterns {
                        collect_pattern_bindings(pat, &mut bound);
                    }
                    let av = if bound.is_empty() {
                        self.eval_abs_int(&arm.body, self_var)
                    } else {
                        let mut arm_env = self.clone();
                        for b in &bound {
                            arm_env.remove_var_and_fields(b);
                        }
                        arm_env.eval_abs_int(&arm.body, self_var)
                    };
                    joined = Some(match joined {
                        Some(acc) => acc.join(av),
                        None => av,
                    });
                }
                joined.unwrap_or_else(AbsInt::top)
            }
            _ => AbsInt::top(),
        }
    }

    pub fn eval_const_int(&self, expr: &Expr, self_var: Option<&str>) -> Option<i128> {
        let abs = self.eval_abs_int(expr, self_var);
        if abs.interval.min == abs.interval.max {
            Some(abs.interval.min)
        } else {
            None
        }
    }

    pub fn eval_const_bool(&self, expr: &Expr, self_var: Option<&str>) -> Option<bool> {
        match &expr.kind {
            ExprKind::Bool(b) => Some(*b),
            ExprKind::Ident(s) => self.bools.get(&resolve_self(s, self_var)).copied(),
            _ => match self.check_predicate(expr, self_var) {
                L0Result::Proved => Some(true),
                L0Result::Disproved(_) => Some(false),
                L0Result::Unknown => None,
            },
        }
    }

    /// Check whether `pred` is statically proved or disproved by L0 (<1ms, zero Z3!).
    pub fn check_predicate(&self, pred: &Expr, self_var: Option<&str>) -> L0Result {
        match &pred.kind {
            ExprKind::Bool(true) => L0Result::Proved,
            ExprKind::Bool(false) => L0Result::Disproved("constant `false`".into()),
            ExprKind::Ident(name) => {
                let key = resolve_self(name, self_var);
                match self.bools.get(&key) {
                    Some(true) => L0Result::Proved,
                    Some(false) => L0Result::Disproved(format!("`{}` is known false", key)),
                    None => L0Result::Unknown,
                }
            }
            ExprKind::Unary {
                op: UnOp::Not,
                expr: inner,
            } => match self.check_predicate(inner, self_var) {
                L0Result::Proved => L0Result::Disproved("negated predicate is true".into()),
                L0Result::Disproved(_) => L0Result::Proved,
                L0Result::Unknown => L0Result::Unknown,
            },
            ExprKind::Binary { op, left, right } => match op {
                BinOp::And => match self.check_predicate(left, self_var) {
                    L0Result::Disproved(r) => L0Result::Disproved(r),
                    L0Result::Proved => self.check_predicate(right, self_var),
                    L0Result::Unknown => match self.check_predicate(right, self_var) {
                        L0Result::Disproved(r) => L0Result::Disproved(r),
                        _ => L0Result::Unknown,
                    },
                },
                BinOp::Or => match self.check_predicate(left, self_var) {
                    L0Result::Proved => L0Result::Proved,
                    L0Result::Disproved(r1) => match self.check_predicate(right, self_var) {
                        L0Result::Proved => L0Result::Proved,
                        L0Result::Disproved(r2) => {
                            L0Result::Disproved(format!("both branches false: {}; {}", r1, r2))
                        }
                        L0Result::Unknown => L0Result::Unknown,
                    },
                    L0Result::Unknown => match self.check_predicate(right, self_var) {
                        L0Result::Proved => L0Result::Proved,
                        _ => L0Result::Unknown,
                    },
                },
                BinOp::Implies => {
                    let mut branch = self.clone();
                    branch.assume_expr(left, self_var);
                    branch.check_predicate(right, self_var)
                }
                BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                    self.check_cmp(*op, left, right, self_var)
                }
                _ => L0Result::Unknown,
            },
            ExprKind::Call { callee, args } => {
                if matches!(&callee.kind, ExprKind::Ident(f) if f == "is_finite") && args.len() == 1 {
                    if self.eval_is_finite(&args[0].value, self_var) {
                        return L0Result::Proved;
                    }
                    if let ExprKind::Float(x) = args[0].value.kind {
                        if !x.is_finite() {
                            return L0Result::Disproved("floating-point literal is NaN or Inf".into());
                        }
                    }
                }
                if let Some(ck) = canonical_pred_call(callee, args, self_var) {
                    if self.proved_calls.contains(&ck) {
                        return L0Result::Proved;
                    }
                }
                if let ExprKind::Ident(fname) = &callee.kind {
                    let mut const_args = Vec::new();
                    for a in args {
                        if let Some(v) = self.eval_const_int(&a.value, self_var) {
                            const_args.push(CtfeVal::Int(v));
                        } else if let Some(b) = self.eval_const_bool(&a.value, self_var) {
                            const_args.push(CtfeVal::Bool(b));
                        } else {
                            return L0Result::Unknown;
                        }
                    }
                    if let Some(CtfeVal::Bool(b)) = self.ctfe_call(fname, &const_args, 256) {
                        return if b {
                            L0Result::Proved
                        } else {
                            L0Result::Disproved(format!("evaluated `{}(...) == false`", fname))
                        };
                    }
                }
                L0Result::Unknown
            }
            _ => L0Result::Unknown,
        }
    }

    fn check_cmp(&self, op: BinOp, left: &Expr, right: &Expr, self_var: Option<&str>) -> L0Result {
        // 1. Congruence check for `expr % m == r` or `expr % m != r`
        if let ExprKind::Binary {
            op: BinOp::Mod,
            left: mod_lhs,
            right: mod_rhs,
        } = &left.kind
        {
            if let (Some(m), Some(r)) = (
                self.eval_const_int(mod_rhs, self_var),
                self.eval_const_int(right, self_var),
            ) {
                let lhs_abs = self.eval_abs_int(mod_lhs, self_var);
                if let Some(is_eq) = lhs_abs.cong.implies_mod_eq(m, r) {
                    return match op {
                        BinOp::Eq => {
                            if is_eq {
                                L0Result::Proved
                            } else {
                                L0Result::Disproved(format!(
                                    "congruence mismatch: expected ≡ {} (mod {}), got ≡ {} (mod {})",
                                    r, m, lhs_abs.cong.rem, lhs_abs.cong.modulus
                                ))
                            }
                        }
                        BinOp::Ne => {
                            if !is_eq {
                                L0Result::Proved
                            } else {
                                L0Result::Disproved(format!(
                                    "congruence violation: value is ≡ {} (mod {})",
                                    r, m
                                ))
                            }
                        }
                        _ => L0Result::Unknown,
                    };
                }
            }
        }

        // 2. Multi-hop offset-aware difference bound check (`a + ca <op> b + cb`)
        let is_float_cmp =
            self.expr_is_float(left, self_var) || self.expr_is_float(right, self_var);
        if !is_float_cmp {
            if let (Some((a, ca)), Some((b, cb))) = (
                self.expr_var_offset(left, self_var),
                self.expr_var_offset(right, self_var),
            ) {
                if a == b {
                    let ok = match op {
                        BinOp::Eq => ca == cb,
                        BinOp::Ne => ca != cb,
                        BinOp::Le => ca <= cb,
                        BinOp::Lt => ca < cb,
                        BinOp::Ge => ca >= cb,
                        BinOp::Gt => ca > cb,
                        _ => false,
                    };
                    return if ok {
                        L0Result::Proved
                    } else {
                        L0Result::Disproved(format!("`{} + {} {} {} + {}` is always false", a, ca, op.symbol(), b, cb))
                    };
                }
                if matches!(op, BinOp::Le | BinOp::Lt) {
                    if let Some((bound, _)) = self.diff_path_upper_bound(&a, &b, 4) {
                        // a + ca <= b + cb  <=>  a - b <= cb - ca
                        if let Some(req) = cb.checked_sub(ca) {
                            if (op == BinOp::Le && bound <= req)
                                || (op == BinOp::Lt && req.checked_sub(1).is_some_and(|r1| bound <= r1))
                            {
                                return L0Result::Proved;
                            }
                        }
                    }
                }
                if matches!(op, BinOp::Ge | BinOp::Gt) {
                    if let Some((bound, _)) = self.diff_path_upper_bound(&b, &a, 4) {
                        // a + ca >= b + cb  <=>  b - a <= ca - cb
                        if let Some(req) = ca.checked_sub(cb) {
                            if (op == BinOp::Ge && bound <= req)
                                || (op == BinOp::Gt && req.checked_sub(1).is_some_and(|r1| bound <= r1))
                            {
                                return L0Result::Proved;
                            }
                        }
                    }
                }
            } else if let (Some((a, ca)), Some(c)) = (
                self.expr_var_offset(left, self_var),
                self.eval_const_int(right, self_var),
            ) {
                // Relational lower bound: `b >= lo` and `b - a <= d` ==> `a + ca >= lo - d + ca`
                if matches!(op, BinOp::Ge | BinOp::Gt) {
                    let target = if op == BinOp::Gt { c.saturating_add(1) } else { c };
                    for (b, b_abs) in &self.ints {
                        if b == &a || b_abs.interval.min <= (i64::MIN as i128) / 2 {
                            continue;
                        }
                        if let Some((d, _)) = self.diff_path_upper_bound(b, &a, 3) {
                            if let Some(lb) = b_abs.interval.min.checked_sub(d).and_then(|v| v.checked_add(ca)) {
                                if lb >= target {
                                    return L0Result::Proved;
                                }
                            }
                        }
                    }
                }
            }
        } else if let (Some(a), Some(b)) = (
            expr_var_name(left, self_var),
            expr_var_name(right, self_var),
        ) {
            if a == b {
                let may_be_nan = !self.eval_is_finite(left, self_var);
                if may_be_nan {
                    return match op {
                        BinOp::Lt | BinOp::Gt => {
                            L0Result::Disproved(format!("`{} {} {}` is always false", a, op.symbol(), b))
                        }
                        _ => L0Result::Unknown,
                    };
                }
                return match op {
                    BinOp::Eq | BinOp::Le | BinOp::Ge => L0Result::Proved,
                    BinOp::Ne | BinOp::Lt | BinOp::Gt => {
                        L0Result::Disproved(format!("`{} {} {}` is always false", a, op.symbol(), b))
                    }
                    _ => L0Result::Unknown,
                };
            }
            if let Some(&bound) = self.diffs.get(&(a.clone(), b.clone())) {
                match op {
                    BinOp::Le if bound <= 0 => return L0Result::Proved,
                    BinOp::Lt if bound <= -1 => return L0Result::Proved,
                    _ => {}
                }
            }
            if let Some(&bound) = self.diffs.get(&(b.clone(), a.clone())) {
                match op {
                    BinOp::Ge if bound <= 0 => return L0Result::Proved,
                    BinOp::Gt if bound <= -1 => return L0Result::Proved,
                    _ => {}
                }
            }
        }

        // 2b. 2D Row-Major Index In-Bounds Theorem:
        // If `0 <= row < h` and `0 <= col < w`, then `row * w + col < w * h` (and `< bound` whenever `bound >= w * h`)!
        if !is_float_cmp {
            if op == BinOp::Lt && self.try_prove_2d_index_lt(left, right, self_var) {
                return L0Result::Proved;
            }
            if op == BinOp::Gt && self.try_prove_2d_index_lt(right, left, self_var) {
                return L0Result::Proved;
            }
        }

        // 2c. Float interval comparison check (`NonNegFloat` / `FiniteFloat` bounds in <0.01ms!)
        if is_float_cmp {
            let cmp_prec = Self::combine_float_prec(
                self.expr_float_prec(left, self_var),
                self.expr_float_prec(right, self_var),
            );
            if cmp_prec == Some(FloatPrec::SubF32) {
                return L0Result::Unknown;
            }
            let cmp_sk = match cmp_prec {
                Some(FloatPrec::F32) => Some(ScalarKind::F32),
                _ => Some(ScalarKind::F64),
            };
            if let (Some((l0, l1)), Some((r0, r1))) = (
                self.eval_abs_float_with_prec(left, self_var, cmp_sk),
                self.eval_abs_float_with_prec(right, self_var, cmp_sk),
            ) {
                match op {
                    BinOp::Ge if l0 >= r1 => return L0Result::Proved,
                    BinOp::Gt if l0 > r1 => return L0Result::Proved,
                    BinOp::Le if l1 <= r0 => return L0Result::Proved,
                    BinOp::Lt if l1 < r0 => return L0Result::Proved,
                    _ => {}
                }
            }
            // Never fall through to integer `eval_abs_int` for floating-point comparisons!
            return L0Result::Unknown;
        }

        // 3. Interval check
        let l = self.eval_abs_int(left, self_var);
        let r = self.eval_abs_int(right, self_var);
        let li = l.interval;
        let ri = r.interval;

        match op {
            BinOp::Lt => {
                if li.max < ri.min {
                    L0Result::Proved
                } else if li.min >= ri.max {
                    L0Result::Disproved(format!("`{} < {}` is false", li.min, ri.max))
                } else {
                    L0Result::Unknown
                }
            }
            BinOp::Le => {
                if li.max <= ri.min {
                    L0Result::Proved
                } else if li.min > ri.max {
                    L0Result::Disproved(format!("`{} <= {}` is false", li.min, ri.max))
                } else {
                    L0Result::Unknown
                }
            }
            BinOp::Gt => {
                if li.min > ri.max {
                    L0Result::Proved
                } else if li.max <= ri.min {
                    L0Result::Disproved(format!("`{} > {}` is false", li.max, ri.min))
                } else {
                    L0Result::Unknown
                }
            }
            BinOp::Ge => {
                if li.min >= ri.max {
                    L0Result::Proved
                } else if li.max < ri.min {
                    L0Result::Disproved(format!("`{} >= {}` is false", li.max, ri.min))
                } else {
                    L0Result::Unknown
                }
            }
            BinOp::Eq => {
                if li.min == li.max && ri.min == ri.max && li.min == ri.min {
                    L0Result::Proved
                } else if li.max < ri.min || ri.max < li.min {
                    L0Result::Disproved(format!(
                        "disjoint intervals `[{}..={}] == [{}..={}]`",
                        li.min, li.max, ri.min, ri.max
                    ))
                } else {
                    L0Result::Unknown
                }
            }
            BinOp::Ne => {
                if (ri.min == 0 && ri.max == 0 && l.non_zero)
                    || (li.min == 0 && li.max == 0 && r.non_zero)
                    || li.max < ri.min
                    || ri.max < li.min
                {
                    L0Result::Proved
                } else if li.min == li.max && ri.min == ri.max && li.min == ri.min {
                    L0Result::Disproved(format!("`{} != {}` is false", li.min, ri.min))
                } else {
                    L0Result::Unknown
                }
            }
            _ => L0Result::Unknown,
        }
    }

    /// Bounded CTFE evaluator for pure Taut functions (handles `is_leap_year`, `days_in_month`, etc.).
    pub fn ctfe_call(&self, name: &str, args: &[CtfeVal], budget: usize) -> Option<CtfeVal> {
        if budget == 0 {
            return None;
        }
        let f = self.resolve_pure_fn_ctfe(name, args)?;
        if !f.is_pure || f.params.len() != args.len() {
            return None;
        }
        let mut locals = BTreeMap::new();
        for (p, v) in f.params.iter().zip(args.iter()) {
            locals.insert(p.name.clone(), v.clone());
        }
        match self.ctfe_block(&f.body, &mut locals, budget - 1)? {
            CtfeFlow::Value(v) | CtfeFlow::Return(v) => Some(v),
        }
    }

    fn ctfe_block(
        &self,
        block: &Block,
        locals: &mut BTreeMap<String, CtfeVal>,
        budget: usize,
    ) -> Option<CtfeFlow> {
        if budget == 0 {
            return None;
        }
        let mut block_locals = locals.clone();
        for stmt in &block.stmts {
            match stmt {
                Stmt::Let { name, value, .. } => {
                    match self.ctfe_expr(value, &mut block_locals, budget - 1)? {
                        CtfeFlow::Return(rv) => return Some(CtfeFlow::Return(rv)),
                        CtfeFlow::Value(v) => {
                            if name != "_" {
                                block_locals.insert(name.clone(), v);
                            }
                        }
                    }
                }
                Stmt::Return { value, .. } => {
                    return match value {
                        Some(e) => match self.ctfe_expr(e, &mut block_locals, budget - 1)? {
                            CtfeFlow::Value(rv) | CtfeFlow::Return(rv) => {
                                Some(CtfeFlow::Return(rv))
                            }
                        },
                        None => Some(CtfeFlow::Return(CtfeVal::Unit)),
                    };
                }
                _ => return None,
            }
        }
        match &block.tail {
            Some(e) => self.ctfe_expr(e, &mut block_locals, budget - 1),
            None => Some(CtfeFlow::Value(CtfeVal::Unit)),
        }
    }

    fn ctfe_expr(
        &self,
        expr: &Expr,
        locals: &mut BTreeMap<String, CtfeVal>,
        budget: usize,
    ) -> Option<CtfeFlow> {
        if budget == 0 {
            return None;
        }
        match &expr.kind {
            ExprKind::Int(n) => Some(CtfeFlow::Value(CtfeVal::Int(*n as i128))),
            ExprKind::Bool(b) => Some(CtfeFlow::Value(CtfeVal::Bool(*b))),
            ExprKind::Ident(s) => locals.get(s).cloned().map(CtfeFlow::Value),
            ExprKind::Unary { op, expr } => {
                let inner = match self.ctfe_expr(expr, locals, budget - 1)? {
                    CtfeFlow::Return(rv) => return Some(CtfeFlow::Return(rv)),
                    CtfeFlow::Value(v) => v,
                };
                let res = match (op, inner) {
                    (UnOp::Neg, CtfeVal::Int(n)) => CtfeVal::Int(n.checked_neg()?),
                    (UnOp::Not, CtfeVal::Bool(b)) => CtfeVal::Bool(!b),
                    (UnOp::BitNot, CtfeVal::Int(n)) => CtfeVal::Int(!n),
                    _ => return None,
                };
                Some(CtfeFlow::Value(res))
            }
            ExprKind::Binary { op, left, right } => {
                let l = match self.ctfe_expr(left, locals, budget - 1)? {
                    CtfeFlow::Return(rv) => return Some(CtfeFlow::Return(rv)),
                    CtfeFlow::Value(v) => v,
                };
                // Short-circuit logical operators before evaluating RHS (RHS may `return` early!)
                match (op, &l) {
                    (BinOp::And, CtfeVal::Bool(false)) => {
                        return Some(CtfeFlow::Value(CtfeVal::Bool(false)));
                    }
                    (BinOp::Or, CtfeVal::Bool(true)) => {
                        return Some(CtfeFlow::Value(CtfeVal::Bool(true)));
                    }
                    (BinOp::Implies, CtfeVal::Bool(false)) => {
                        return Some(CtfeFlow::Value(CtfeVal::Bool(true)));
                    }
                    _ => {}
                }
                let r = match self.ctfe_expr(right, locals, budget - 1)? {
                    CtfeFlow::Return(rv) => return Some(CtfeFlow::Return(rv)),
                    CtfeFlow::Value(v) => v,
                };
                let res = match (op, l, r) {
                    (BinOp::Add, CtfeVal::Int(a), CtfeVal::Int(b)) => {
                        CtfeVal::Int(a.checked_add(b)?)
                    }
                    (BinOp::Sub, CtfeVal::Int(a), CtfeVal::Int(b)) => {
                        CtfeVal::Int(a.checked_sub(b)?)
                    }
                    (BinOp::Mul, CtfeVal::Int(a), CtfeVal::Int(b)) => {
                        CtfeVal::Int(a.checked_mul(b)?)
                    }
                    (BinOp::Div, CtfeVal::Int(a), CtfeVal::Int(b)) if b != 0 => {
                        CtfeVal::Int(a.checked_div(b)?)
                    }
                    (BinOp::Mod, CtfeVal::Int(a), CtfeVal::Int(b)) if b != 0 => {
                        CtfeVal::Int(a.checked_rem(b)?)
                    }
                    (BinOp::Eq, CtfeVal::Int(a), CtfeVal::Int(b)) => CtfeVal::Bool(a == b),
                    (BinOp::Ne, CtfeVal::Int(a), CtfeVal::Int(b)) => CtfeVal::Bool(a != b),
                    (BinOp::Lt, CtfeVal::Int(a), CtfeVal::Int(b)) => CtfeVal::Bool(a < b),
                    (BinOp::Le, CtfeVal::Int(a), CtfeVal::Int(b)) => CtfeVal::Bool(a <= b),
                    (BinOp::Gt, CtfeVal::Int(a), CtfeVal::Int(b)) => CtfeVal::Bool(a > b),
                    (BinOp::Ge, CtfeVal::Int(a), CtfeVal::Int(b)) => CtfeVal::Bool(a >= b),
                    (BinOp::And, CtfeVal::Bool(a), CtfeVal::Bool(b)) => CtfeVal::Bool(a && b),
                    (BinOp::Or, CtfeVal::Bool(a), CtfeVal::Bool(b)) => CtfeVal::Bool(a || b),
                    (BinOp::Implies, CtfeVal::Bool(a), CtfeVal::Bool(b)) => {
                        CtfeVal::Bool(!a || b)
                    }
                    _ => return None,
                };
                Some(CtfeFlow::Value(res))
            }
            ExprKind::If {
                cond,
                then_block,
                else_branch,
            } => {
                let cv = match self.ctfe_expr(cond, locals, budget - 1)? {
                    CtfeFlow::Return(rv) => return Some(CtfeFlow::Return(rv)),
                    CtfeFlow::Value(v) => v,
                };
                match cv {
                    CtfeVal::Bool(true) => self.ctfe_block(then_block, locals, budget - 1),
                    CtfeVal::Bool(false) => match else_branch {
                        Some(e) => self.ctfe_expr(e, locals, budget - 1),
                        None => Some(CtfeFlow::Value(CtfeVal::Unit)),
                    },
                    _ => None,
                }
            }
            ExprKind::Match { scrutinee, arms } => {
                let sv = match self.ctfe_expr(scrutinee, locals, budget - 1)? {
                    CtfeFlow::Return(rv) => return Some(CtfeFlow::Return(rv)),
                    CtfeFlow::Value(v) => v,
                };
                for arm in arms {
                    enum PatOutcome {
                        Yes(Option<(String, CtfeVal)>),
                        No,
                        Unknown,
                    }
                    let mut arm_outcome = PatOutcome::No;
                    for p in &arm.patterns {
                        let res = match (p, &sv) {
                            (Pattern::Wildcard(_), _) => PatOutcome::Yes(None),
                            (Pattern::Int(n, _), CtfeVal::Int(v)) => {
                                if (*n as i128) == *v {
                                    PatOutcome::Yes(None)
                                } else {
                                    PatOutcome::No
                                }
                            }
                            (Pattern::Bool(b, _), CtfeVal::Bool(v)) => {
                                if b == v {
                                    PatOutcome::Yes(None)
                                } else {
                                    PatOutcome::No
                                }
                            }
                            (Pattern::Ident(s, _), v) if s == "_" => {
                                let _ = v;
                                PatOutcome::Yes(None)
                            }
                            (Pattern::Ident(s, _), v)
                                if s != "None" && matches!(v, CtfeVal::Int(_) | CtfeVal::Bool(_)) =>
                            {
                                PatOutcome::Yes(Some((s.clone(), v.clone())))
                            }
                            _ => PatOutcome::Unknown,
                        };
                        match res {
                            PatOutcome::Yes(bind) => {
                                arm_outcome = PatOutcome::Yes(bind);
                                break;
                            }
                            PatOutcome::Unknown => {
                                arm_outcome = PatOutcome::Unknown;
                            }
                            PatOutcome::No => {}
                        }
                    }
                    match arm_outcome {
                        PatOutcome::Yes(bind) => {
                            let mut arm_locals = locals.clone();
                            if let Some((bname, bval)) = bind {
                                arm_locals.insert(bname, bval);
                            }
                            if let Some(guard) = &arm.guard {
                                match self.ctfe_expr(guard, &mut arm_locals, budget - 1) {
                                    Some(CtfeFlow::Return(rv)) => {
                                        return Some(CtfeFlow::Return(rv));
                                    }
                                    Some(CtfeFlow::Value(CtfeVal::Bool(true))) => {}
                                    Some(CtfeFlow::Value(CtfeVal::Bool(false))) => continue,
                                    _ => return None,
                                }
                            }
                            return self.ctfe_expr(&arm.body, &mut arm_locals, budget - 1);
                        }
                        // Fail-Closed: NEVER fall through past an arm whose pattern match is unknown!
                        PatOutcome::Unknown => return None,
                        PatOutcome::No => {}
                    }
                }
                None
            }
            ExprKind::Block(blk) => self.ctfe_block(blk, locals, budget - 1),
            ExprKind::Call { callee, args } => {
                if let ExprKind::GenericInst { expr: inner, .. } = &callee.kind {
                    if matches!(&inner.kind, ExprKind::Ident(n) if n == "refine_cast")
                        && args.len() == 1
                    {
                        return self.ctfe_expr(&args[0].value, locals, budget - 1);
                    }
                }
                if let ExprKind::Ident(fname) = &callee.kind {
                    let resolved_args: Vec<CallArg> =
                        if let Some(fdecl) = self.resolve_pure_fn(fname, args, None) {
                            match resolve_call_args(&fdecl.params, args, expr.span) {
                                Ok(res) => res.into_iter().map(|r| r.arg).collect(),
                                Err(_) => return None,
                            }
                        } else {
                            args.clone()
                        };
                    let mut vals = Vec::new();
                    for a in &resolved_args {
                        match self.ctfe_expr(&a.value, locals, budget - 1)? {
                            CtfeFlow::Return(rv) => return Some(CtfeFlow::Return(rv)),
                            CtfeFlow::Value(v) => vals.push(v),
                        }
                    }
                    return self
                        .ctfe_call(fname, &vals, budget - 1)
                        .map(CtfeFlow::Value);
                }
                None
            }
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum CtfeFlow {
    Value(CtfeVal),
    Return(CtfeVal),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CtfeVal {
    Int(i128),
    Bool(bool),
    Unit,
}

fn canonical_pred_call(callee: &Expr, args: &[CallArg], self_var: Option<&str>) -> Option<String> {
    let ExprKind::Ident(fname) = &callee.kind else {
        return None;
    };
    if args.iter().any(|a| a.name.is_some()) {
        return None;
    }
    let mut parts = Vec::with_capacity(args.len());
    for a in args {
        if let Some(v) = expr_var_name(&a.value, self_var) {
            parts.push(v);
        } else if let ExprKind::Int(n) = &a.value.kind {
            parts.push(n.to_string());
        } else {
            return None;
        }
    }
    Some(format!("{}({})", fname, parts.join(",")))
}

fn resolve_self(name: &str, self_var: Option<&str>) -> String {
    if name == "self" {
        self_var.unwrap_or("self").to_string()
    } else {
        name.to_string()
    }
}

fn expr_var_name(expr: &Expr, self_var: Option<&str>) -> Option<String> {
    match &expr.kind {
        ExprKind::Ident(s) => Some(resolve_self(s, self_var)),
        ExprKind::Field { target, field } => {
            let base = expr_var_name(target, self_var)?;
            Some(format!("{}.{}", base, field))
        }
        ExprKind::Old(inner) => {
            let base = expr_var_name(inner, self_var)?;
            Some(format!("old__{}", base.replace('.', "__")))
        }
        ExprKind::Call { callee, args }
            if matches!(&callee.kind, ExprKind::Ident(s) if s == "len") && args.len() == 1 =>
        {
            let target = expr_var_name(&args[0].value, self_var)?;
            Some(format!("__len__{}", target.replace('.', "__")))
        }
        _ => None,
    }
}
