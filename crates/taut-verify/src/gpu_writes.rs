//! Pairwise write-disjointness for an explicitly bounded GPU grid. The proof
//! concerns distinct invocations writing the same declared output buffer.
use crate::smt::{SmtOutcome, SmtSort, solve_raw_smtlib};
use crate::{Diagnostic, ProofRecord, ProofTier};
use std::collections::BTreeMap;
use taut_syntax::*;

type Result<T> = std::result::Result<T, String>;

#[derive(Clone, Copy, PartialEq)]
enum Ty {
    I32,
    U32,
    Bool,
    Buffer(bool),
    Data,
}
#[derive(Clone)]
struct Value {
    term: String,
    ty: Ty,
}
impl Value {
    fn new(term: impl Into<String>, ty: Ty) -> Self {
        Self {
            term: term.into(),
            ty,
        }
    }
    fn num(&self) -> Result<&str> {
        if matches!(self.ty, Ty::I32 | Ty::U32) {
            Ok(&self.term)
        } else {
            Err("unsupported index or arithmetic type".into())
        }
    }
    fn boolean(&self) -> Result<&str> {
        if self.ty == Ty::Bool {
            Ok(&self.term)
        } else {
            Err("unsupported path condition".into())
        }
    }
}

struct Site {
    buffer: String,
    guard: String,
    index: String,
    line: usize,
}
struct Thread {
    env: BTreeMap<String, Value>,
    lane: usize,
    group: Option<[i64; 3]>,
    guard: String,
    defs: String,
    next: usize,
    sites: Vec<Site>,
    reads: Vec<Site>,
    overflow: Vec<String>,
}
impl Thread {
    fn bind(&mut self, term: String, ty: Ty) -> Value {
        let id = format!("v{}_{}", self.lane, self.next);
        self.next += 1;
        let sort = if ty == Ty::Bool { "Bool" } else { "Int" };
        self.defs
            .push_str(&format!("(define-fun {id} () {sort} {term})\n"));
        Value::new(id, ty)
    }
    fn binary(&mut self, op: BinOp, a: Value, b: Value) -> Result<Value> {
        use BinOp::*;
        if a.ty == Ty::Data || b.ty == Ty::Data {
            return Ok(Value::new("", Ty::Data));
        }
        if a.ty != b.ty {
            return Err("mixed arithmetic requires an explicit 32-bit cast".into());
        }
        let (l, r) = (&a.term, &b.term);
        let cmp = match op {
            Lt => "<",
            Le => "<=",
            Gt => ">",
            Ge => ">=",
            Eq => "=",
            Ne => "distinct",
            And => "and",
            Or => "or",
            _ => "",
        };
        if !cmp.is_empty() {
            if matches!(op, And | Or) {
                a.boolean()?;
            } else if !(a.ty == Ty::Bool && matches!(op, Eq | Ne)) {
                a.num()?;
            }
            return Ok(self.bind(format!("({cmp} {l} {r})"), Ty::Bool));
        }
        a.num()?;
        let term = match op {
            Add | Sub | Mul => {
                let symbol = match op {
                    Add => "+",
                    Sub => "-",
                    _ => "*",
                };
                format!("({symbol} {l} {r})")
            }
            Div | Mod => {
                self.overflow.push(format!(
                    "(and {} (or (= {r} 0) (and (= {l} -2147483648) (= {r} -1))))",
                    self.guard
                ));
                let quotient = crate::smt::encode_smt_tdiv(l, r);
                if op == Div {
                    quotient
                } else {
                    format!("(- {l} (* {r} {quotient}))")
                }
            }
            _ => return Err("unsupported integer operator".into()),
        };
        if a.ty == Ty::U32 {
            return Ok(self.bind(format!("(mod {term} 4294967296)"), Ty::U32));
        }
        let val = self.bind(term, Ty::I32);
        self.overflow.push(format!(
            "(and {} (not (<= -2147483648 {} 2147483647)))",
            self.guard, val.term
        ));
        Ok(val)
    }
    fn expr(&mut self, e: &Expr) -> Result<Value> {
        Ok(match &e.kind {
            ExprKind::Int(n) if i32::try_from(*n).is_ok() => Value::new(n.to_string(), Ty::I32),
            ExprKind::Bool(b) => Value::new(b.to_string(), Ty::Bool),
            ExprKind::Float(_) => Value::new("", Ty::Data),
            ExprKind::Ident(s) => self
                .env
                .get(s)
                .cloned()
                .ok_or_else(|| format!("unresolved symbol {s}"))?,
            ExprKind::Call { callee, args } if args.is_empty() => {
                let ExprKind::Ident(name) = &callee.kind else {
                    return Err("indirect call".into());
                };
                if name == "gpu_barrier" {
                    return Ok(Value::new("0", Ty::I32));
                }
                let (kind, axis) = name.rsplit_once('_').ok_or("unknown call")?;
                let dim = match axis {
                    "x" => 0,
                    "y" => 1,
                    "z" => 2,
                    _ => return Err("unknown coordinate".into()),
                };
                let global = format!("{axis}{}", self.lane);
                let term = match kind {
                    "gpu_global_id" => global,
                    "gpu_local_id" | "gpu_group_id" => {
                        let group = self.group.ok_or("workgroup dimensions are missing")?;
                        let op = if kind == "gpu_local_id" { "mod" } else { "div" };
                        format!("({op} {global} {})", group[dim])
                    }
                    _ => return Err(format!("unanalyzed call to {name}")),
                };
                Value::new(term, Ty::I32)
            }
            ExprKind::Cast { expr, ty } => {
                let v = self.expr(expr)?;
                match ty.display_name().as_str() {
                    "Int" | "Int32" if v.ty == Ty::I32 => v,
                    "UInt32" if matches!(v.ty, Ty::U32 | Ty::I32) => {
                        self.bind(format!("(mod {} 4294967296)", v.term), Ty::U32)
                    }
                    "Int" | "Int32" if v.ty == Ty::U32 => self.bind(
                        format!("(- (mod (+ {} 2147483648) 4294967296) 2147483648)", v.term),
                        Ty::I32,
                    ),
                    _ => Value::new("", Ty::Data),
                }
            }
            ExprKind::Unary { op, expr } => {
                let v = self.expr(expr)?;
                match op {
                    UnOp::Not => self.bind(format!("(not {})", v.boolean()?), Ty::Bool),
                    UnOp::Neg => self.binary(BinOp::Sub, Value::new("0", v.ty), v)?,
                    _ => return Err("unsupported unary operator".into()),
                }
            }
            ExprKind::Binary { op, left, right } => {
                let a = self.expr(left)?;
                let saved = self.guard.clone();
                if matches!(op, BinOp::And | BinOp::Or) {
                    let cond = a.boolean()?;
                    self.guard = if *op == BinOp::And {
                        format!("(and {saved} {cond})")
                    } else {
                        format!("(and {saved} (not {cond}))")
                    };
                }
                // Expressions admitted here cannot write outer bindings. Blocks/if
                // used for their value are deliberately outside this exact subset.
                let b = self.expr(right)?;
                self.guard = saved;
                self.binary(*op, a, b)?
            }
            ExprKind::Index { target, index } => {
                let buf = self.expr(target)?;
                if !matches!(buf.ty, Ty::Buffer(_)) {
                    return Err("unsupported buffer access".into());
                }
                let idx = self.expr(index)?;
                self.reads.push(Site {
                    buffer: buf.term,
                    guard: self.guard.clone(),
                    index: idx.num()?.into(),
                    line: e.span.line,
                });
                Value::new("", Ty::Data)
            }
            _ => return Err(format!("unsupported expression at line {}", e.span.line)),
        })
    }
    fn statement_expr(&mut self, e: &Expr) -> Result<()> {
        match &e.kind {
            ExprKind::If {
                cond,
                then_block,
                else_branch,
            } => {
                let predicate = self.expr(cond)?;
                let pred = predicate.boolean()?;
                let saved = self.guard.clone();
                let before = self.env.clone();
                self.guard = format!("(and {saved} {pred})");
                self.block(then_block)?;
                let then_env = std::mem::replace(&mut self.env, before);
                self.guard = format!("(and {saved} (not {pred}))");
                if let Some(other) = else_branch {
                    self.statement_expr(other)?;
                }
                self.guard = saved;
                for (k, l) in then_env {
                    let r = self.env[&k].clone();
                    if l.ty != r.ty {
                        return Err("incompatible branch bindings".into());
                    }
                    if l.term != r.term {
                        if !matches!(l.ty, Ty::I32 | Ty::U32 | Ty::Bool) {
                            return Err("unsupported branch value".into());
                        }
                        let v = self.bind(format!("(ite {pred} {} {})", l.term, r.term), l.ty);
                        self.env.insert(k, v);
                    }
                }
            }
            ExprKind::Block(b) => self.block(b)?,
            _ => {
                self.expr(e)?;
            }
        }
        Ok(())
    }
    fn block(&mut self, b: &Block) -> Result<()> {
        let mut shadowed = BTreeMap::new();
        for s in &b.stmts {
            match s {
                Stmt::Let {
                    name, value, ty, ..
                } => {
                    let v = self.expr(value)?;
                    if matches!(v.ty, Ty::Buffer(_)) {
                        return Err("buffer alias".into());
                    }
                    if let Some(t) = ty {
                        if scalar_type(&t.display_name()) != v.ty {
                            return Err("implicit conversion".into());
                        }
                    }
                    shadowed
                        .entry(name.clone())
                        .or_insert_with(|| self.env.get(name).cloned());
                    self.env.insert(name.clone(), v);
                }
                Stmt::Assign {
                    target,
                    op,
                    value,
                    span,
                } => match &target.kind {
                    ExprKind::Index { target, index } => {
                        let buf = self.expr(target)?;
                        if buf.ty != Ty::Buffer(true) {
                            return Err("write through unmodeled storage".into());
                        }
                        let idx = self.expr(index)?;
                        self.expr(value)?;
                        self.sites.push(Site {
                            buffer: buf.term,
                            guard: self.guard.clone(),
                            index: idx.num()?.into(),
                            line: span.line,
                        });
                        if self.sites.len() > 64 {
                            return Err("write-site budget exceeded".into());
                        }
                    }
                    ExprKind::Ident(name) if *op == AssignOp::Set => {
                        let v = self.expr(value)?;
                        if self.env.get(name).map(|old| old.ty) != Some(v.ty)
                            || matches!(v.ty, Ty::Buffer(_))
                        {
                            return Err("unsupported reassignment".into());
                        }
                        self.env.insert(name.clone(), v);
                    }
                    _ => return Err("unsupported mutation".into()),
                },
                Stmt::Expr { expr, .. } => self.statement_expr(expr)?,
                _ => return Err("loop, early exit or unsupported statement".into()),
            }
        }
        if let Some(e) = &b.tail {
            self.statement_expr(e)?;
        }
        for (k, v) in shadowed {
            if let Some(old) = v {
                self.env.insert(k, old);
            } else {
                self.env.remove(&k);
            }
        }
        Ok(())
    }
}

fn scalar_type(name: &str) -> Ty {
    match name {
        "Int" | "Int32" => Ty::I32,
        "UInt32" => Ty::U32,
        "Bool" => Ty::Bool,
        _ => Ty::Data,
    }
}
fn dims(attr: &Attr, prefix: &str) -> Result<Option<[i64; 3]>> {
    let mut sizes = [None; 3];
    for a in &attr.args {
        let Some(key) = &a.key else { continue };
        let Some(axis) = key.strip_prefix(prefix) else {
            continue;
        };
        let i = match axis {
            "x" => 0,
            "y" => 1,
            "z" => 2,
            _ => return Err(format!("unknown {key}")),
        };
        let ExprKind::Int(n) = a.value.kind else {
            return Err(format!("{key} must be an integer literal"));
        };
        if !(1..=i32::MAX as i64).contains(&n) || sizes[i].replace(n).is_some() {
            return Err(format!("invalid or repeated {key}"));
        }
    }
    match sizes {
        [None, None, None] => Ok(None),
        [Some(x), Some(y), Some(z)] => Ok(Some([x, y, z])),
        _ => Err(format!("supply all three {prefix} dimensions")),
    }
}

enum WriteCheck {
    Disjoint(String),
    Overlap(String, BTreeMap<String, String>),
}

struct Model {
    grid: [i64; 3],
    group: Option<[i64; 3]>,
    base: String,
    vars: BTreeMap<String, SmtSort>,
    threads: Vec<Thread>,
}
fn build_model(f: &FnDecl, attr: &Attr) -> Result<Model> {
    let grid = dims(attr, "grid_")?.ok_or("missing grid dimensions")?;
    let group = dims(attr, "group_")?;
    let mut base = String::from("(set-logic ALL)\n(set-option :timeout 2000)\n");
    let mut env = BTreeMap::new();
    let mut vars = BTreeMap::new();
    for (i, p) in f.params.iter().enumerate() {
        let ty = match &p.ty {
            TypeExpr::Named { name, .. } if name == "List" || name == "Bytes" => {
                Ty::Buffer(p.is_inout)
            }
            _ => scalar_type(&p.ty.display_name()),
        };
        let id = format!("p{i}");
        if matches!(ty, Ty::I32 | Ty::U32 | Ty::Bool) {
            if p.is_inout {
                return Err("mutable scalar parameter".into());
            }
            let sort = if ty == Ty::Bool { "Bool" } else { "Int" };
            base.push_str(&format!("(declare-const {id} {sort})\n"));
            if ty != Ty::Bool {
                let (lo, hi) = if ty == Ty::I32 {
                    ("-2147483648", "2147483647")
                } else {
                    ("0", "4294967295")
                };
                base.push_str(&format!("(assert (<= {lo} {id} {hi}))\n"));
            }
            vars.insert(
                id.clone(),
                if ty == Ty::Bool {
                    SmtSort::Bool
                } else {
                    SmtSort::Int
                },
            );
        }
        let term = if matches!(ty, Ty::Buffer(_)) {
            p.name.clone()
        } else {
            id
        };
        env.insert(p.name.clone(), Value::new(term, ty));
    }
    let mut threads = Vec::new();
    for lane in 1..=2 {
        for (axis, limit) in ["x", "y", "z"].iter().zip(grid) {
            let id = format!("{axis}{lane}");
            base.push_str(&format!(
                "(declare-const {id} Int)\n(assert (and (<= 0 {id}) (< {id} {limit})))\n"
            ));
            vars.insert(id, SmtSort::Int);
        }
        let mut t = Thread {
            env: env.clone(),
            lane,
            group,
            guard: "true".into(),
            defs: String::new(),
            next: 0,
            sites: Vec::new(),
            reads: Vec::new(),
            overflow: Vec::new(),
        };
        for cond in f
            .requires
            .iter()
            .chain(f.params.iter().filter_map(|p| p.predicate.as_ref()))
        {
            let v = t.expr(cond)?;
            base.push_str(&t.defs);
            t.defs.clear();
            if !t.overflow.is_empty() {
                let query = format!("{base}(assert (or {}))\n(check-sat)", t.overflow.join(" "));
                if !matches!(solve_raw_smtlib(&query, &vars), SmtOutcome::Proved) {
                    return Err("dispatch precondition may use undefined arithmetic".into());
                }
                t.overflow.clear();
            }
            base.push_str(&format!("(assert {})\n", v.boolean()?));
        }
        t.block(&f.body)?;
        base.push_str(&t.defs);
        threads.push(t);
    }
    if threads[0].sites.is_empty() {
        return Err("no modeled output writes".into());
    }
    let overflows = &threads[0].overflow;
    if !overflows.is_empty() {
        let q = format!("{base}(assert (or {}))\n(check-sat)", overflows.join(" "));
        match solve_raw_smtlib(&q, &vars) {
            SmtOutcome::Proved => (),
            _ => {
                return Err(
                    "32-bit arithmetic may overflow, divide by zero, or exceed solver budget"
                        .into(),
                );
            }
        }
    }
    Ok(Model {
        grid,
        group,
        base,
        vars,
        threads,
    })
}

fn analyze(f: &FnDecl, attr: &Attr) -> Result<WriteCheck> {
    let Model {
        grid,
        group,
        mut base,
        mut vars,
        threads,
    } = build_model(f, attr)?;
    base.push_str("(assert (or (distinct x1 x2) (distinct y1 y2) (distinct z1 z2)))\n");
    base.push_str("(declare-const write_index Int)\n");
    vars.insert("write_index".into(), SmtSort::Int);
    #[cfg(not(target_arch = "wasm32"))]
    let started = std::time::Instant::now();
    for (i, a) in threads[0].sites.iter().enumerate() {
        for b in &threads[1].sites[i..] {
            if a.buffer != b.buffer {
                continue;
            }
            #[cfg(not(target_arch = "wasm32"))]
            if started.elapsed() >= std::time::Duration::from_secs(5) {
                return Err("write-pair solver budget exhausted".into());
            }
            let q = format!(
                "{base}(assert (and {} {} (= write_index {} {})))\n(check-sat)",
                a.guard, b.guard, a.index, b.index
            );
            match solve_raw_smtlib(&q, &vars) {
                SmtOutcome::Proved => (),
                SmtOutcome::Unknown(reason) => return Err(reason),
                SmtOutcome::Counterexample(m) => {
                    if !["x1", "y1", "z1", "x2", "y2", "z2"]
                        .iter()
                        .all(|k| m.contains_key(*k))
                    {
                        return Err("incomplete solver model".into());
                    }
                    return Ok(WriteCheck::Overlap(
                        format!(
                            "overlapping writes to {} at lines {} and {} in grid {grid:?}",
                            a.buffer, a.line, b.line
                        ),
                        m,
                    ));
                }
            }
        }
    }
    let shape = group
        .map(|g| format!(", workgroup {g:?}"))
        .unwrap_or_default();
    Ok(WriteCheck::Disjoint(format!(
        "E0843 disjoint-write for {} within grid {grid:?}{shape} (per output buffer, assuming entry contracts)",
        f.name
    )))
}

pub fn bounded_attribute(f: &FnDecl) -> Option<&Attr> {
    f.attrs.iter().find(|a| {
        a.name == "gpu.kernel"
            && a.args.iter().any(|v| {
                v.key
                    .as_deref()
                    .is_some_and(|k| k.starts_with("grid_") || k.starts_with("group_"))
            })
    })
}

pub fn wgsl_geometry(attr: &Attr) -> Result<([i64; 3], [i64; 3])> {
    let grid = dims(attr, "grid_")?.ok_or("missing grid")?;
    let group = dims(attr, "group_")?.unwrap_or_else(|| {
        let x = (1..=64).rev().find(|n| grid[0] % n == 0).unwrap();
        [x, 1, 1]
    });
    Ok((grid, group))
}

#[derive(serde::Serialize)]
pub struct DispatchBinding {
    bytes: u64,
    storage: bool,
    writable: bool,
}
#[derive(serde::Serialize)]
pub struct DispatchContract {
    grid: [i64; 3],
    group: [i64; 3],
    bindings: Vec<DispatchBinding>,
}

/// Called after normal kernel verification. Bound *all* memory accesses over
/// the legal invocations, independently of the size of the caller's buffers.
pub fn dispatch_contract(f: &FnDecl, attr: &Attr) -> Result<DispatchContract> {
    if !f.requires.is_empty() || f.params.iter().any(|p| p.predicate.is_some()) {
        return Err("host cannot validate this kernel's scalar entry predicates".into());
    }
    let model = build_model(f, attr)?;
    let (grid, group) = wgsl_geometry(attr)?;
    let lane = &model.threads[0];
    let mut bindings = Vec::new();
    for p in &f.params {
        let mut bytes = 4;
        let t = p.ty.display_name();
        let storage = ["List[Float32]", "List[Int]", "List[Int32]", "List[UInt32]"].contains(&t.as_str());
        if storage {
            let sites: Vec<_> = lane
                .reads
                .iter()
                .chain(&lane.sites)
                .filter(|s| s.buffer == p.name)
                .collect();
            if !sites.is_empty() {
                let outside = |op: &str, bound: u64| -> Result<bool> {
                    let tests: Vec<_> = sites
                        .iter()
                        .map(|s| format!("(and {} ({op} {} {bound}))", s.guard, s.index))
                        .collect();
                    let q = format!(
                        "{}(assert (or {}))\n(check-sat)",
                        model.base,
                        tests.join(" ")
                    );
                    match solve_raw_smtlib(&q, &model.vars) {
                        SmtOutcome::Proved => Ok(false),
                        SmtOutcome::Counterexample(_) => Ok(true),
                        SmtOutcome::Unknown(s) => Err(s),
                    }
                };
                if outside("<", 0)? {
                    return Err(format!("{} can access a negative index", p.name));
                }
                // Indices in the supported shader model are at most UInt32::MAX.
                let (mut lo, mut hi) = (0u64, 1u64 << 32);
                while hi > lo + 1 {
                    let mid = (lo + hi) / 2;
                    if outside(">=", mid)? {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                bytes = hi * 4;
            }
        } else if !["Int", "Int32", "UInt32", "Float32"].contains(&t.as_str()) {
            return Err(format!("unsupported WebGPU binding layout: {t}"));
        }
        bindings.push(DispatchBinding {
            bytes,
            storage,
            writable: p.is_inout,
        });
    }
    Ok(DispatchContract {
        grid,
        group,
        bindings,
    })
}
pub(super) fn verify(f: &FnDecl) -> Option<std::result::Result<ProofRecord, Diagnostic>> {
    let a = bounded_attribute(f)?;
    let (message, counterexample) = match analyze(f, a) {
        Ok(WriteCheck::Disjoint(obligation)) => {
            return Some(Ok(ProofRecord {
                tier: ProofTier::L1Smt,
                obligation,
                span: f.span,
            }));
        }
        Ok(WriteCheck::Overlap(message, pair)) => (message, pair),
        Err(s) => (format!("write-disjoint unproved: {s}"), BTreeMap::new()),
    };
    let notes = if counterexample.is_empty() {
        Vec::new()
    } else {
        vec!["x1/y1/z1 and x2/y2/z2 identify distinct invocations writing write_index".into()]
    };
    Some(Err(Diagnostic {
        code: "E0843".into(),
        message,
        span: f.span,
        counterexample,
        notes,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn check(dims: &str, body: &str) -> std::result::Result<ProofRecord, Diagnostic> {
        let src = format!(
            "@gpu.kernel({dims})\npub fn k(inout out List[Float32]) {{ let i = gpu_global_id_x(); {body} }}"
        );
        let p = taut_syntax::parse(&src).unwrap();
        let Item::Fn(f) = &p.items[0] else {
            panic!("expected kernel")
        };
        verify(f).unwrap()
    }
    #[test]
    fn bounded_grid_write_pairs() {
        let line = "grid_x=8, grid_y=1, grid_z=1";
        let plane = "grid_x=8, grid_y=2, grid_z=1";
        let assign = "out[i] = 1.0";
        assert!(check(line, assign).is_ok());
        assert!(check(plane, "out[gpu_global_id_y() * 8 + i] = 1.0").is_ok());
        assert!(check(line, "if i < 4 { out[i] = 1.0 } else { out[i] = 2.0 }").is_ok());
        assert!(
            check(
                line,
                "var j = i; if i < 4 { let i = 0; j = j + 4 } else { j = j - 4 }; out[j] = 1.0"
            )
            .is_ok()
        );
        let coll = check(plane, assign).unwrap_err().counterexample;
        assert_eq!(coll["x1"], coll["x2"]);
        assert_ne!(coll["y1"], coll["y2"]);
        for expr in [
            "out[i % 2] = 1.0",
            "out[i] = 1.0; out[i + 1] = 2.0",
            "out[((i as UInt32) * (1073741824 as UInt32)) as Int] = 0.0",
        ] {
            let pair = check(line, expr).unwrap_err().counterexample;
            assert_ne!(pair["x1"], pair["x2"]);
        }
        let groups = "grid_x=8,grid_y=1,grid_z=1,group_x=4,group_y=1,group_z=1";
        assert!(check(groups, "out[gpu_group_id_x() * 4 + gpu_local_id_x()] = 1.0").is_ok());
        assert!(
            !check(groups, "out[gpu_local_id_x()] = 1.0")
                .unwrap_err()
                .counterexample
                .is_empty()
        );
        for (dims, expr) in [
            (line, "out[gpu_local_id_x()] = 0.0"),
            ("grid_x=1", assign),
            (line, "out[i + 2147483647] = 1.0"),
            (line, "out[(i as Float32) as Int] = 2.0"),
        ] {
            let d = check(dims, expr).unwrap_err();
            assert!(
                d.message.contains("unproved") && d.counterexample.is_empty(),
                "{d:?}"
            );
        }
    }
}
