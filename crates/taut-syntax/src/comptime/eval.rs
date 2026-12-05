use super::*;

// =========================================================================
// Pure Taut Compile-Time Evaluator
// =========================================================================

pub(super) struct Evaluator<'a> {
    pub(super) ctx: &'a ComptimeContext,
    pub(super) steps: usize,
    pub(super) depth: usize,
    pub(super) diagnostics: Vec<ComptimeDiagnostic>,
    pub(super) artifacts: BTreeMap<String, String>,
}

impl<'a> Evaluator<'a> {
    pub(super) fn new(ctx: &'a ComptimeContext) -> Self {
        Self {
            ctx,
            steps: 0,
            depth: 0,
            diagnostics: Vec::new(),
            artifacts: BTreeMap::new(),
        }
    }

    pub(super) fn tick(&mut self) -> Result<(), Flow> {
        self.steps += 1;
        if self.steps > MAX_STEPS {
            return Err(Flow::Err(format!(
                "comptime evaluation exceeded step limit ({})",
                MAX_STEPS
            )));
        }
        Ok(())
    }

    pub(super) fn eval_block(&mut self, blk: &Block) -> Result<CtVal, String> {
        let mut env = BTreeMap::new();
        match self.eval_block_env(blk, &mut env) {
            Ok(v) | Err(Flow::Return(v)) => Ok(v),
            Err(Flow::Err(e)) => Err(e),
            Err(Flow::Break) => Err("`break` outside loop in comptime".into()),
            Err(Flow::Continue) => Err("`continue` outside loop in comptime".into()),
        }
    }

    pub(super) fn eval_expr(&mut self, expr: &Expr) -> Result<CtVal, String> {
        let mut env = BTreeMap::new();
        match self.eval_expr_env(expr, &mut env) {
            Ok(v) | Err(Flow::Return(v)) => Ok(v),
            Err(Flow::Err(e)) => Err(e),
            Err(Flow::Break | Flow::Continue) => Err("unexpected loop control in comptime expr".into()),
        }
    }

    pub(super) fn call_fn(&mut self, f: &FnDecl, args: Vec<CtVal>) -> Result<CtVal, String> {
        if self.depth >= MAX_CALL_DEPTH {
            return Err(format!("comptime recursion depth limit ({}) exceeded", MAX_CALL_DEPTH));
        }
        if f.params.len() != args.len() {
            return Err(format!(
                "comptime call to `{}` expects {} arg(s), got {}",
                f.name,
                f.params.len(),
                args.len()
            ));
        }
        self.depth += 1;
        let mut env = BTreeMap::new();
        for (p, v) in f.params.iter().zip(args.into_iter()) {
            env.insert(p.name.clone(), v);
        }
        let res = match self.eval_block_env(&f.body, &mut env) {
            Ok(v) | Err(Flow::Return(v)) => Ok(v),
            Err(Flow::Err(e)) => Err(e),
            Err(Flow::Break | Flow::Continue) => Err("unexpected loop control in comptime fn".into()),
        };
        self.depth -= 1;
        res
    }

    pub(super) fn eval_block_env(
        &mut self,
        blk: &Block,
        env: &mut BTreeMap<String, CtVal>,
    ) -> Result<CtVal, Flow> {
        let saved_keys: BTreeSet<String> = env.keys().cloned().collect();
        let mut last = CtVal::Unit;
        for stmt in &blk.stmts {
            self.tick()?;
            match stmt {
                Stmt::Let { name, value, .. } => {
                    let v = self.eval_expr_env(value, env)?;
                    env.insert(name.clone(), v);
                }
                Stmt::LetTuple { names, value, .. } => {
                    let v = self.eval_expr_env(value, env)?;
                    let CtVal::Tuple(elems) = v else {
                        return Err(Flow::Err("expected tuple in comptime destructuring".into()));
                    };
                    for (n, e) in names.iter().zip(elems.into_iter()) {
                        if n != "_" {
                            env.insert(n.clone(), e);
                        }
                    }
                }
                Stmt::Assign { target, op, value, .. } => {
                    let rhs = self.eval_expr_env(value, env)?;
                    match &target.kind {
                        ExprKind::Ident(name) => {
                            let new_v = if *op == AssignOp::Set {
                                rhs
                            } else {
                                let cur = env
                                    .get(name)
                                    .cloned()
                                    .ok_or_else(|| Flow::Err(format!("undefined var `{}` in comptime", name)))?;
                                apply_assign_op(cur, *op, rhs)?
                            };
                            env.insert(name.clone(), new_v);
                        }
                        ExprKind::Index { target: arr, index } => {
                            if let ExprKind::Ident(aname) = &arr.kind {
                                let idx = expect_int(&self.eval_expr_env(index, env)?)? as usize;
                                if let Some(CtVal::List(xs)) = env.get_mut(aname) {
                                    if idx < xs.len() {
                                        xs[idx] = rhs;
                                    }
                                }
                            }
                        }
                        ExprKind::Field { target: obj, field } => {
                            if let ExprKind::Ident(oname) = &obj.kind {
                                if let Some(CtVal::Record { fields, .. }) = env.get_mut(oname) {
                                    fields.insert(field.clone(), rhs);
                                }
                            }
                        }
                        _ => {}
                    }
                }
                Stmt::Return { value, .. } => {
                    let v = match value {
                        Some(e) => self.eval_expr_env(e, env)?,
                        None => CtVal::Unit,
                    };
                    return Err(Flow::Return(v));
                }
                Stmt::Break { .. } => return Err(Flow::Break),
                Stmt::Continue { .. } => return Err(Flow::Continue),
                Stmt::Assert { cond, span } => {
                    let v = self.eval_expr_env(cond, env)?;
                    if !matches!(v, CtVal::Bool(true)) {
                        return Err(Flow::Err(format!("comptime assertion failed at {}", span)));
                    }
                }
                Stmt::While { cond, body, .. } => loop {
                    self.tick()?;
                    let c = self.eval_expr_env(cond, env)?;
                    if !matches!(c, CtVal::Bool(true)) {
                        break;
                    }
                    match self.eval_block_env(body, env) {
                        Ok(_) | Err(Flow::Continue) => {}
                        Err(Flow::Break) => break,
                        Err(other) => return Err(other),
                    }
                },
                Stmt::For { binding, iter, body, .. } => {
                    let items: Vec<CtVal> = match &iter.kind {
                        ExprKind::Range { start, end } => {
                            let s = expect_int(&self.eval_expr_env(start, env)?)?;
                            let e = expect_int(&self.eval_expr_env(end, env)?)?;
                            (s..e).map(CtVal::Int).collect()
                        }
                        _ => match self.eval_expr_env(iter, env)? {
                            CtVal::List(xs) => xs,
                            other => {
                                return Err(Flow::Err(format!(
                                    "cannot iterate over {:?} in comptime `for`",
                                    other
                                )));
                            }
                        },
                    };
                    for item in items {
                        self.tick()?;
                        match binding {
                            ForBinding::Ident(n) if n != "_" => {
                                env.insert(n.clone(), item);
                            }
                            ForBinding::Tuple(ns) => {
                                if let CtVal::Tuple(es) = item {
                                    for (n, e) in ns.iter().zip(es.into_iter()) {
                                        if n != "_" {
                                            env.insert(n.clone(), e);
                                        }
                                    }
                                }
                            }
                            _ => {}
                        }
                        match self.eval_block_env(body, env) {
                            Ok(_) | Err(Flow::Continue) => {}
                            Err(Flow::Break) => break,
                            Err(other) => return Err(other),
                        }
                    }
                }
                Stmt::Expr { expr, .. } => {
                    last = self.eval_expr_env(expr, env)?;
                }
                Stmt::Mutate { body, .. } | Stmt::Phase { body, .. } => {
                    last = self.eval_block_env(body, env)?;
                }
                Stmt::Defer { .. } | Stmt::Ghost { .. } => {}
            }
        }
        if let Some(tail) = &blk.tail {
            last = self.eval_expr_env(tail, env)?;
        }
        // Remove block-local newly introduced bindings while keeping updates to outer vars!
        let to_remove: Vec<String> = env
            .keys()
            .filter(|k| !saved_keys.contains(*k))
            .cloned()
            .collect();
        for k in to_remove {
            env.remove(&k);
        }
        Ok(last)
    }

    pub(super) fn eval_expr_env(
        &mut self,
        expr: &Expr,
        env: &mut BTreeMap<String, CtVal>,
    ) -> Result<CtVal, Flow> {
        self.tick()?;
        match &expr.kind {
            ExprKind::Int(n) => Ok(CtVal::Int(*n)),
            ExprKind::Float(x) => Ok(CtVal::Float(*x)),
            ExprKind::Bool(b) => Ok(CtVal::Bool(*b)),
            ExprKind::Str(s) => Ok(CtVal::Text(s.clone())),
            ExprKind::Ident(name) => {
                if let Some(v) = env.get(name) {
                    return Ok(v.clone());
                }
                if let Some(c) = self.ctx.consts.get(name) {
                    return self.eval_expr_env(c, env);
                }
                if name == "None" {
                    return Ok(CtVal::Enum {
                        name: "Option".into(),
                        variant: "None".into(),
                        payload: Vec::new(),
                    });
                }
                // Check if `name` is a type name (used in `T == Int`)
                if name.chars().next().is_some_and(|c| c.is_ascii_uppercase()) {
                    return Ok(CtVal::Type(TypeExpr::Named {
                        name: name.clone(),
                        version: None,
                        args: Vec::new(),
                        span: expr.span,
                    }));
                }
                Err(Flow::Err(format!(
                    "undefined identifier `{}` in comptime at {}",
                    name, expr.span
                )))
            }
            ExprKind::Unary { op, expr: inner } => {
                let v = self.eval_expr_env(inner, env)?;
                match (op, v) {
                    (UnOp::Neg, CtVal::Int(n)) => Ok(CtVal::Int(-n)),
                    (UnOp::Neg, CtVal::Float(x)) => Ok(CtVal::Float(-x)),
                    (UnOp::Not, CtVal::Bool(b)) => Ok(CtVal::Bool(!b)),
                    (UnOp::BitNot, CtVal::Int(n)) => Ok(CtVal::Int(!n)),
                    other => Err(Flow::Err(format!("invalid comptime unary op: {:?}", other))),
                }
            }
            ExprKind::Binary { op: BinOp::And, left, right } => {
                let l = self.eval_expr_env(left, env)?;
                if !matches!(l, CtVal::Bool(true)) {
                    return Ok(CtVal::Bool(false));
                }
                let r = self.eval_expr_env(right, env)?;
                Ok(CtVal::Bool(matches!(r, CtVal::Bool(true))))
            }
            ExprKind::Binary { op: BinOp::Or, left, right } => {
                let l = self.eval_expr_env(left, env)?;
                if matches!(l, CtVal::Bool(true)) {
                    return Ok(CtVal::Bool(true));
                }
                let r = self.eval_expr_env(right, env)?;
                Ok(CtVal::Bool(matches!(r, CtVal::Bool(true))))
            }
            ExprKind::Binary { op, left, right } => {
                let l = self.eval_expr_env(left, env)?;
                let r = self.eval_expr_env(right, env)?;
                eval_binop(*op, l, r)
            }
            ExprKind::List(es) => {
                let mut xs = Vec::with_capacity(es.len());
                for e in es {
                    xs.push(self.eval_expr_env(e, env)?);
                }
                Ok(CtVal::List(xs))
            }
            ExprKind::Tuple(es) => {
                let mut xs = Vec::with_capacity(es.len());
                for e in es {
                    xs.push(self.eval_expr_env(e, env)?);
                }
                Ok(CtVal::Tuple(xs))
            }
            ExprKind::RecordLit { name, fields, .. } => {
                let mut m = BTreeMap::new();
                for (k, v) in fields {
                    m.insert(k.clone(), self.eval_expr_env(v, env)?);
                }
                Ok(CtVal::Record {
                    name: name.clone(),
                    fields: m,
                })
            }
            ExprKind::Field { target, field } => {
                if let ExprKind::Ident(ename) = &target.kind {
                    if let Some(ed) = self.ctx.enums.get(ename) {
                        if ed.variants.iter().any(|v| v.name == *field) {
                            return Ok(CtVal::Enum {
                                name: ename.clone(),
                                variant: field.clone(),
                                payload: Vec::new(),
                            });
                        }
                    }
                }
                let v = self.eval_expr_env(target, env)?;
                match v {
                    CtVal::Record { fields, .. } => fields
                        .get(field)
                        .cloned()
                        .ok_or_else(|| Flow::Err(format!("missing field `{}` in comptime record", field))),
                    other => Err(Flow::Err(format!(
                        "cannot access field `{}` on {:?} in comptime",
                        field, other
                    ))),
                }
            }
            ExprKind::TupleIndex { target, index } => {
                let v = self.eval_expr_env(target, env)?;
                match v {
                    CtVal::Tuple(es) => es
                        .get(*index)
                        .cloned()
                        .ok_or_else(|| Flow::Err(format!("tuple index {} out of bounds", index))),
                    other => Err(Flow::Err(format!("expected tuple, got {:?}", other))),
                }
            }
            ExprKind::Index { target, index } => {
                let tv = self.eval_expr_env(target, env)?;
                let iv = expect_int(&self.eval_expr_env(index, env)?)? as usize;
                match tv {
                    CtVal::List(xs) => xs
                        .get(iv)
                        .cloned()
                        .ok_or_else(|| Flow::Err(format!("comptime index {} out of bounds (len={})", iv, xs.len()))),
                    other => Err(Flow::Err(format!("cannot index {:?} in comptime", other))),
                }
            }
            ExprKind::Cast { expr: inner, ty } => {
                let v = self.eval_expr_env(inner, env)?;
                match (&v, ty.display_name().as_str()) {
                    (CtVal::Int(n), "Float" | "Float64" | "Float32") => Ok(CtVal::Float(*n as f64)),
                    (CtVal::Float(x), "Int" | "Int64" | "Int32" | "UInt8" | "UInt32" | "UInt64" | "USize") => {
                        Ok(CtVal::Int(*x as i64))
                    }
                    _ => Ok(v),
                }
            }
            ExprKind::If {
                cond,
                then_block,
                else_branch,
            }
            | ExprKind::ComptimeIf {
                cond,
                then_block,
                else_branch,
            } => {
                let c = self.eval_expr_env(cond, env)?;
                if matches!(c, CtVal::Bool(true)) {
                    self.eval_block_env(then_block, env)
                } else if let Some(eb) = else_branch {
                    self.eval_expr_env(eb, env)
                } else {
                    Ok(CtVal::Unit)
                }
            }
            ExprKind::Block(b) | ExprKind::Unsafe(b) | ExprKind::Comptime(b) => {
                self.eval_block_env(b, env)
            }
            ExprKind::Match { scrutinee, arms } => {
                let sv = self.eval_expr_env(scrutinee, env)?;
                for arm in arms {
                    let mut bindings = BTreeMap::new();
                    let matched = arm
                        .patterns
                        .iter()
                        .any(|p| match_ct_pattern(p, &sv, &mut bindings));
                    if matched {
                        let mut arm_env = env.clone();
                        for (k, v) in bindings {
                            arm_env.insert(k, v);
                        }
                        if let Some(g) = &arm.guard {
                            if !matches!(self.eval_expr_env(g, &mut arm_env)?, CtVal::Bool(true)) {
                                continue;
                            }
                        }
                        return self.eval_expr_env(&arm.body, &mut arm_env);
                    }
                }
                Err(Flow::Err("non-exhaustive match in comptime".into()))
            }
            ExprKind::Call { callee, args } => self.eval_call(callee, args, env),
            ExprKind::QuoteExpr(blk) => {
                let spliced = self.splice_quoted_block(blk, env)?;
                Ok(CtVal::QuoteExpr(spliced))
            }
            ExprKind::QuoteItems(items) => {
                let spliced = self.splice_quoted_items(items, env)?;
                Ok(CtVal::QuoteItems(spliced))
            }
            other => Err(Flow::Err(format!(
                "unsupported expression in comptime at {}: {:?}",
                expr.span, other
            ))),
        }
    }

    pub(super) fn splice_quoted_items(
        &mut self,
        items: &[Item],
        env: &mut BTreeMap<String, CtVal>,
    ) -> Result<Vec<Item>, Flow> {
        let mut out = Vec::with_capacity(items.len());
        for it in items {
            match it {
                Item::ComptimeBlock(blk) => {
                    let val = self.eval_block_env(blk, env)?;
                    let spliced = splice_items_from_ctval(&val, blk.span.file_id).map_err(Flow::Err)?;
                    out.extend(spliced);
                }
                _ => {
                    let mut cloned = it.clone();
                    self.splice_quoted_item(&mut cloned, env)?;
                    out.push(cloned);
                }
            }
        }
        Ok(out)
    }

    pub(super) fn splice_quoted_item(
        &mut self,
        item: &mut Item,
        env: &mut BTreeMap<String, CtVal>,
    ) -> Result<(), Flow> {
        match item {
            Item::Fn(f) => self.splice_quoted_fn(f, env),
            Item::Impl(imp) => {
                self.splice_quoted_type(&mut imp.target_ty, env)?;
                if let Some(iface) = &mut imp.interface {
                    self.splice_quoted_type(iface, env)?;
                }
                for m in &mut imp.methods {
                    self.splice_quoted_fn(m, env)?;
                }
                Ok(())
            }
            Item::Record(r) => {
                for f in &mut r.fields {
                    self.splice_quoted_type(&mut f.ty, env)?;
                    if let Some(p) = &mut f.predicate {
                        self.splice_quoted_expr(p, env)?;
                    }
                    if let Some(d) = &mut f.default {
                        self.splice_quoted_expr(d, env)?;
                    }
                }
                for w in &mut r.where_clauses {
                    self.splice_quoted_expr(w, env)?;
                }
                Ok(())
            }
            Item::Const(c) => {
                self.splice_quoted_type(&mut c.ty, env)?;
                self.splice_quoted_expr(&mut c.value, env)
            }
            Item::TypeAlias(ta) => {
                self.splice_quoted_type(&mut ta.base, env)?;
                if let Some(p) = &mut ta.predicate {
                    self.splice_quoted_expr(p, env)?;
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    pub(super) fn splice_quoted_fn(
        &mut self,
        f: &mut FnDecl,
        env: &mut BTreeMap<String, CtVal>,
    ) -> Result<(), Flow> {
        if let Some(CtVal::Text(n)) = env.get(&f.name) {
            if f.name.starts_with("__unquote_") {
                f.name = n.clone();
            }
        }
        for p in &mut f.params {
            self.splice_quoted_type(&mut p.ty, env)?;
            if let Some(pred) = &mut p.predicate {
                self.splice_quoted_expr(pred, env)?;
            }
        }
        if let Some(ret) = &mut f.ret_ty {
            self.splice_quoted_type(ret, env)?;
        }
        for req in &mut f.requires {
            self.splice_quoted_expr(req, env)?;
        }
        for ens in &mut f.ensures {
            self.splice_quoted_expr(ens, env)?;
        }
        f.body = self.splice_quoted_block(&f.body, env)?;
        Ok(())
    }

    pub(super) fn splice_quoted_type(
        &mut self,
        ty: &mut TypeExpr,
        env: &BTreeMap<String, CtVal>,
    ) -> Result<(), Flow> {
        match ty {
            TypeExpr::Named { name, args, .. } => {
                if args.is_empty() {
                    if let Some(CtVal::Type(rep)) = env.get(name) {
                        *ty = rep.clone();
                        return Ok(());
                    }
                }
                for a in args {
                    self.splice_quoted_type(a, env)?;
                }
                Ok(())
            }
            TypeExpr::Dyn { args, .. } => {
                for a in args {
                    self.splice_quoted_type(a, env)?;
                }
                Ok(())
            }
            TypeExpr::Tuple(es, _) => {
                for e in es {
                    self.splice_quoted_type(e, env)?;
                }
                Ok(())
            }
            TypeExpr::Fn { params, ret, .. } => {
                for p in params {
                    self.splice_quoted_type(p, env)?;
                }
                if let Some(r) = ret {
                    self.splice_quoted_type(r, env)?;
                }
                Ok(())
            }
            TypeExpr::Array { elem, .. } => self.splice_quoted_type(elem, env),
        }
    }

    pub(super) fn splice_quoted_block(
        &mut self,
        blk: &Block,
        env: &mut BTreeMap<String, CtVal>,
    ) -> Result<Block, Flow> {
        let mut stmts = Vec::with_capacity(blk.stmts.len());
        for s in &blk.stmts {
            match s {
                Stmt::Expr {
                    expr:
                        Expr {
                            kind:
                                ExprKind::ComptimeFor {
                                    binding,
                                    iter,
                                    body,
                                },
                            ..
                        },
                    ..
                } => {
                    let iv = self.eval_expr_env(iter, env)?;
                    let CtVal::List(xs) = iv else {
                        return Err(Flow::Err(
                            "comptime for inside quote expects List".into(),
                        ));
                    };
                    let prev = env.get(binding).cloned();
                    for x in xs {
                        env.insert(binding.clone(), x);
                        let sub = self.splice_quoted_block(body, env)?;
                        stmts.extend(sub.stmts);
                        if let Some(t) = sub.tail {
                            let sp = t.span;
                            stmts.push(Stmt::Expr { expr: *t, is_discard: false, span: sp });
                        }
                    }
                    if let Some(p) = prev {
                        env.insert(binding.clone(), p);
                    } else {
                        env.remove(binding);
                    }
                }
                Stmt::Expr {
                    expr:
                        Expr {
                            kind:
                                ExprKind::ComptimeIf {
                                    cond,
                                    then_block,
                                    else_branch,
                                },
                            ..
                        },
                    ..
                } => {
                    let cv = self.eval_expr_env(cond, env)?;
                    if matches!(cv, CtVal::Bool(true)) {
                        let sub = self.splice_quoted_block(then_block, env)?;
                        stmts.extend(sub.stmts);
                        if let Some(t) = sub.tail {
                            let sp = t.span;
                            stmts.push(Stmt::Expr { expr: *t, is_discard: false, span: sp });
                        }
                    } else if let Some(eb) = else_branch {
                        let mut eb_cloned = (**eb).clone();
                        self.splice_quoted_expr(&mut eb_cloned, env)?;
                        if let ExprKind::Block(b) = eb_cloned.kind {
                            stmts.extend(b.stmts);
                            if let Some(t) = b.tail {
                                let sp = t.span;
                                stmts.push(Stmt::Expr { expr: *t, is_discard: false, span: sp });
                            }
                        } else {
                            let sp = eb_cloned.span;
                            stmts.push(Stmt::Expr {
                                expr: eb_cloned,
                                is_discard: false,
                                span: sp,
                            });
                        }
                    }
                }
                other => {
                    let mut sc = other.clone();
                    self.splice_quoted_stmt(&mut sc, env)?;
                    stmts.push(sc);
                }
            }
        }
        let tail = match &blk.tail {
            Some(t) => {
                let mut tc = (**t).clone();
                self.splice_quoted_expr(&mut tc, env)?;
                Some(Box::new(tc))
            }
            None => None,
        };
        Ok(Block {
            stmts,
            tail,
            span: blk.span,
        })
    }

    pub(super) fn splice_quoted_stmt(
        &mut self,
        stmt: &mut Stmt,
        env: &mut BTreeMap<String, CtVal>,
    ) -> Result<(), Flow> {
        match stmt {
            Stmt::Let {
                ty,
                value,
                ..
            } => {
                if let Some(t) = ty {
                    self.splice_quoted_type(t, env)?;
                }
                self.splice_quoted_expr(value, env)
            }
            Stmt::LetTuple { value, .. } => self.splice_quoted_expr(value, env),
            Stmt::Assign { target, value, .. } => {
                self.splice_quoted_expr(target, env)?;
                self.splice_quoted_expr(value, env)
            }
            Stmt::Expr { expr, .. } => self.splice_quoted_expr(expr, env),
            Stmt::Assert { cond, .. } => self.splice_quoted_expr(cond, env),
            Stmt::Defer { body, .. } | Stmt::Ghost { body, .. } => {
                *body = self.splice_quoted_block(body, env)?;
                Ok(())
            }
            Stmt::Return { value, .. } => {
                if let Some(v) = value {
                    self.splice_quoted_expr(v, env)?;
                }
                Ok(())
            }
            Stmt::While {
                cond,
                invariants,
                decreases,
                body,
                ..
            } => {
                self.splice_quoted_expr(cond, env)?;
                for inv in invariants {
                    self.splice_quoted_expr(inv, env)?;
                }
                if let Some(d) = decreases {
                    self.splice_quoted_expr(d, env)?;
                }
                *body = self.splice_quoted_block(body, env)?;
                Ok(())
            }
            Stmt::For { iter, body, .. } => {
                self.splice_quoted_expr(iter, env)?;
                *body = self.splice_quoted_block(body, env)?;
                Ok(())
            }
            Stmt::Mutate { body, .. } | Stmt::Phase { body, .. } => {
                *body = self.splice_quoted_block(body, env)?;
                Ok(())
            }
            Stmt::Break { .. } | Stmt::Continue { .. } => Ok(()),
        }
    }

    pub(super) fn splice_quoted_expr(
        &mut self,
        expr: &mut Expr,
        env: &mut BTreeMap<String, CtVal>,
    ) -> Result<(), Flow> {
        let sp = expr.span;
        if let ExprKind::Call { callee, args } = &expr.kind {
            if let ExprKind::Ident(fname) = &callee.kind {
                if fname == "unquote" && args.len() == 1 {
                    let val = self.eval_expr_env(&args[0].value, env)?;
                    *expr = ctval_to_ast_expr(&val, sp).map_err(Flow::Err)?;
                    return Ok(());
                }
                if fname == "unquote_ident" && args.len() == 1 {
                    let name = expect_text(&self.eval_expr_env(&args[0].value, env)?)?;
                    *expr = Expr {
                        kind: ExprKind::Ident(name),
                        span: sp,
                    };
                    return Ok(());
                }
                if fname == "unquote_field" && args.len() == 2 {
                    let mut tgt = args[0].value.clone();
                    self.splice_quoted_expr(&mut tgt, env)?;
                    let field = expect_text(&self.eval_expr_env(&args[1].value, env)?)?;
                    *expr = Expr {
                        kind: ExprKind::Field {
                            target: Box::new(tgt),
                            field,
                        },
                        span: sp,
                    };
                    return Ok(());
                }
            }
        }
        match &mut expr.kind {
            ExprKind::ComptimeIf {
                cond,
                then_block,
                else_branch,
            } => {
                let cv = self.eval_expr_env(cond, env)?;
                if matches!(cv, CtVal::Bool(true)) {
                    let b = self.splice_quoted_block(then_block, env)?;
                    *expr = block_to_clean_expr(b, sp);
                } else if let Some(eb) = else_branch {
                    let mut ebc = (**eb).clone();
                    self.splice_quoted_expr(&mut ebc, env)?;
                    *expr = ebc;
                } else {
                    *expr = Expr {
                        kind: ExprKind::Int(0),
                        span: sp,
                    };
                }
                Ok(())
            }
            ExprKind::Binary { left, right, .. } => {
                self.splice_quoted_expr(left, env)?;
                self.splice_quoted_expr(right, env)
            }
            ExprKind::Unary { expr: inner, .. }
            | ExprKind::Await(inner)
            | ExprKind::Old(inner)
            | ExprKind::Try(inner)
            | ExprKind::ArrayRepeat { value: inner, .. }
            | ExprKind::Field { target: inner, .. }
            | ExprKind::TupleIndex { target: inner, .. } => self.splice_quoted_expr(inner, env),
            ExprKind::Cast { expr: inner, ty } | ExprKind::TryCast { expr: inner, ty } => {
                self.splice_quoted_expr(inner, env)?;
                self.splice_quoted_type(ty, env)
            }
            ExprKind::GenericInst {
                expr: inner,
                type_args,
            } => {
                self.splice_quoted_expr(inner, env)?;
                for t in type_args {
                    self.splice_quoted_type(t, env)?;
                }
                Ok(())
            }
            ExprKind::Call { callee, args } => {
                self.splice_quoted_expr(callee, env)?;
                for a in args {
                    self.splice_quoted_expr(&mut a.value, env)?;
                }
                Ok(())
            }
            ExprKind::MacroCall { args, .. } => {
                for a in args {
                    self.splice_quoted_expr(a, env)?;
                }
                Ok(())
            }
            ExprKind::Range { start, end } => {
                self.splice_quoted_expr(start, env)?;
                self.splice_quoted_expr(end, env)
            }
            ExprKind::Index { target, index } => {
                self.splice_quoted_expr(target, env)?;
                self.splice_quoted_expr(index, env)
            }
            ExprKind::Tuple(es) | ExprKind::List(es) => {
                for e in es {
                    self.splice_quoted_expr(e, env)?;
                }
                Ok(())
            }
            ExprKind::RecordLit { name, fields, .. } => {
                if let Some(CtVal::Type(TypeExpr::Named { name: rn, .. })) = env.get(name) {
                    *name = rn.clone();
                }
                for (_, v) in fields {
                    self.splice_quoted_expr(v, env)?;
                }
                Ok(())
            }
            ExprKind::Lambda { params, ret_ty, body } => {
                for p in params {
                    if let Some(t) = &mut p.ty {
                        self.splice_quoted_type(t, env)?;
                    }
                }
                if let Some(r) = ret_ty {
                    self.splice_quoted_type(r, env)?;
                }
                self.splice_quoted_expr(body, env)
            }
            ExprKind::If {
                cond,
                then_block,
                else_branch,
            } => {
                self.splice_quoted_expr(cond, env)?;
                *then_block = self.splice_quoted_block(then_block, env)?;
                if let Some(eb) = else_branch {
                    self.splice_quoted_expr(eb, env)?;
                }
                Ok(())
            }
            ExprKind::Match { scrutinee, arms } => {
                self.splice_quoted_expr(scrutinee, env)?;
                for a in arms {
                    if let Some(g) = &mut a.guard {
                        self.splice_quoted_expr(g, env)?;
                    }
                    self.splice_quoted_expr(&mut a.body, env)?;
                }
                Ok(())
            }
            ExprKind::Block(b) | ExprKind::Unsafe(b) | ExprKind::Comptime(b) => {
                *b = self.splice_quoted_block(b, env)?;
                Ok(())
            }
            _ => Ok(()),
        }
    }

    pub(super) fn eval_call(
        &mut self,
        callee: &Expr,
        args: &[CallArg],
        env: &mut BTreeMap<String, CtVal>,
    ) -> Result<CtVal, Flow> {
        // 1. Generic reflection calls: `type_name[T]()`, `fields_of[T]()`, etc.
        if let ExprKind::GenericInst {
            expr: inner,
            type_args,
        } = &callee.kind
        {
            if let ExprKind::Ident(fname) = &inner.kind {
                if let Some(ty) = type_args.first() {
                    match fname.as_str() {
                        "type_name" => return Ok(CtVal::Text(ty.display_name())),
                        "type_kind" => return Ok(CtVal::Text(self.ctx.type_kind_str(ty))),
                        "fields_of" => return Ok(CtVal::List(self.ctx.fields_of_type(ty))),
                        "field_count" => {
                            return Ok(CtVal::Int(self.ctx.fields_of_type(ty).len() as i64));
                        }
                        "field_names" => {
                            let names = self
                                .ctx
                                .fields_of_type(ty)
                                .into_iter()
                                .filter_map(|v| match v {
                                    CtVal::Record { fields, .. } => fields.get("name").cloned(),
                                    _ => None,
                                })
                                .collect();
                            return Ok(CtVal::List(names));
                        }
                        "has_field" if args.len() == 1 => {
                            let target = expect_text(&self.eval_expr_env(&args[0].value, env)?)?;
                            let found = self.ctx.fields_of_type(ty).into_iter().any(|v| {
                                matches!(v, CtVal::Record { fields, .. } if matches!(fields.get("name"), Some(CtVal::Text(n)) if n == &target))
                            });
                            return Ok(CtVal::Bool(found));
                        }
                        "implements" if type_args.len() == 2 => {
                            let iface = type_args[1].display_name();
                            return Ok(CtVal::Bool(self.ctx.type_implements(ty, &iface)));
                        }
                        "is_subtype" if type_args.len() == 2 => {
                            let sub = self.ctx.is_refinement_subtype(ty, &type_args[1]);
                            return Ok(CtVal::Bool(sub));
                        }
                        "type_info" => {
                            return Ok(self.ctx.type_info_val(ty));
                        }
                        "size_of" | "size_of_c" => {
                            let (sz, _) = self.ctx.layout.size_and_align(ty);
                            return Ok(CtVal::Int(sz as i64));
                        }
                        "align_of" | "align_of_c" => {
                            let (_, al) = self.ctx.layout.size_and_align(ty);
                            return Ok(CtVal::Int(al as i64));
                        }
                        "offset_of" | "offset_of_c" if args.len() == 1 => {
                            let field_name = expect_text(&self.eval_expr_env(&args[0].value, env)?)?;
                            let tname = ty.display_name();
                            return match self.ctx.layout.offset_of(&tname, &field_name) {
                                Some(off) => Ok(CtVal::Int(off as i64)),
                                None => Err(Flow::Err(format!(
                                    "unknown field `{}` on type `{}` in comptime offset_of",
                                    field_name, tname
                                ))),
                            };
                        }
                        _ => {}
                    }
                }
            }
        }

        // 2. Method calls on `Text` / `List` (e.g. `s.len()`, `s.contains(...)`, `xs.len()`)
        if let ExprKind::Field { target, field } = &callee.kind {
            if let ExprKind::Ident(ename) = &target.kind {
                if let Some(ed) = self.ctx.enums.get(ename) {
                    if ed.variants.iter().any(|v| v.name == *field) {
                        let mut vals = Vec::new();
                        for a in args {
                            vals.push(self.eval_expr_env(&a.value, env)?);
                        }
                        return Ok(CtVal::Enum {
                            name: ename.clone(),
                            variant: field.clone(),
                            payload: vals,
                        });
                    }
                }
            }
            let recv = self.eval_expr_env(target, env)?;
            let mut vals = Vec::new();
            for a in args {
                vals.push(self.eval_expr_env(&a.value, env)?);
            }
            match (&recv, field.as_str()) {
                (CtVal::Text(s), "len" | "byte_len") => return Ok(CtVal::Int(s.len() as i64)),
                (CtVal::List(xs), "len") => return Ok(CtVal::Int(xs.len() as i64)),
                (CtVal::Text(s), "is_empty") => return Ok(CtVal::Bool(s.is_empty())),
                (CtVal::List(xs), "is_empty") => return Ok(CtVal::Bool(xs.is_empty())),
                (CtVal::Text(s), "to_lower") => return Ok(CtVal::Text(s.to_ascii_lowercase())),
                (CtVal::Text(s), "to_upper") => return Ok(CtVal::Text(s.to_ascii_uppercase())),
                (CtVal::Text(s), "contains") if vals.len() == 1 => {
                    return Ok(CtVal::Bool(s.contains(&expect_text(&vals[0])?)));
                }
                (CtVal::Text(s), "starts_with") if vals.len() == 1 => {
                    return Ok(CtVal::Bool(s.starts_with(&expect_text(&vals[0])?)));
                }
                (CtVal::Text(s), "ends_with") if vals.len() == 1 => {
                    return Ok(CtVal::Bool(s.ends_with(&expect_text(&vals[0])?)));
                }
                (CtVal::Text(s), "replace") if vals.len() == 2 => {
                    return Ok(CtVal::Text(
                        s.replace(&expect_text(&vals[0])?, &expect_text(&vals[1])?),
                    ));
                }
                (CtVal::Text(s), "split") if vals.len() == 1 => {
                    let sep = expect_text(&vals[0])?;
                    let parts = if sep.is_empty() {
                        s.chars().map(|c| CtVal::Text(c.to_string())).collect()
                    } else {
                        s.split(&sep).map(|p| CtVal::Text(p.to_string())).collect()
                    };
                    return Ok(CtVal::List(parts));
                }
                (CtVal::Text(s), "trim") => return Ok(CtVal::Text(s.trim().to_string())),
                _ => {}
            }
        }

        // 3. Direct function & built-in calls
        let ExprKind::Ident(fname) = &callee.kind else {
            return Err(Flow::Err("unsupported callee in comptime call".into()));
        };
        // Special-case `attr_id(sym)` before evaluating arguments so bare/qualified attribute symbols
        // resolve cleanly in both multi-file (`project.rs`) and standalone single-file comptime!
        if fname == "attr_id" && args.len() == 1 {
            if let ExprKind::Str(s) = &args[0].value.kind {
                return Ok(CtVal::Text(s.clone()));
            }
            if let Some(raw) = flatten_attr_id_expr(&args[0].value) {
                if let Some(decl) = self.ctx.attr_decls.get(&raw) {
                    return Ok(CtVal::Text(decl.canonical().to_string()));
                }
                return Ok(CtVal::Text(raw));
            }
        }
        let mut vals = Vec::with_capacity(args.len());
        for a in args {
            vals.push(self.eval_expr_env(&a.value, env)?);
        }

        match fname.as_str() {
            "fns_with_attr" | "annotated_fns" if vals.len() == 1 => {
                let aname = expect_text(&vals[0])?;
                return Ok(CtVal::List(self.ctx.fns_with_attr_of_program(&aname)));
            }
            "all_fns" if vals.is_empty() => {
                return Ok(CtVal::List(self.ctx.all_fns_of_program()));
            }
            "records_with_attr" if vals.len() == 1 => {
                let aname = expect_text(&vals[0])?;
                return Ok(CtVal::List(self.ctx.records_with_attr_of_program(&aname)));
            }
            "enums_with_attr" if vals.len() == 1 => {
                let aname = expect_text(&vals[0])?;
                return Ok(CtVal::List(self.ctx.enums_with_attr_of_program(&aname)));
            }
            "types_with_attr" if vals.len() == 1 => {
                let aname = expect_text(&vals[0])?;
                return Ok(CtVal::List(self.ctx.types_with_attr_of_program(&aname)));
            }
            "impls_with_attr" if vals.len() == 1 => {
                let aname = expect_text(&vals[0])?;
                return Ok(CtVal::List(self.ctx.impls_with_attr_of_program(&aname)));
            }
            "all_impls" if vals.is_empty() => {
                return Ok(CtVal::List(self.ctx.all_impls_of_program()));
            }
            "callees_of" if vals.len() == 1 => {
                return Ok(CtVal::List(self.ctx.callees_of_val(&vals[0])));
            }
            "all_records" if vals.is_empty() => {
                return Ok(CtVal::List(self.ctx.all_records_of_program()));
            }
            "all_enums" if vals.is_empty() => {
                return Ok(CtVal::List(self.ctx.all_enums_of_program()));
            }
            "type_info_of" if vals.len() == 1 => {
                let tname = expect_text(&vals[0])?;
                return Ok(self.ctx.type_info_val(&TypeExpr::Named {
                    name: tname,
                    version: None,
                    args: Vec::new(),
                    span: callee.span,
                }));
            }
            "type_of" if vals.len() == 1 => {
                let src = expect_text(&vals[0])?;
                let ty = parse_type_str(&src, callee.span.file_id)
                    .map_err(|e| Flow::Err(format!("type_of(`{}`) parse error: {}", src, e)))?;
                return Ok(CtVal::Type(ty));
            }
            "parse_expr" if vals.len() == 1 => {
                let src = expect_text(&vals[0])?;
                let e = parse_expr_str(&src, callee.span.file_id)
                    .map_err(|e| Flow::Err(format!("parse_expr(`{}`) parse error: {}", src, e)))?;
                return Ok(CtVal::QuoteExpr(Block {
                    stmts: Vec::new(),
                    tail: Some(Box::new(e)),
                    span: callee.span,
                }));
            }
            "parse_items" if vals.len() == 1 => {
                let src = expect_text(&vals[0])?;
                if src.trim().is_empty() {
                    return Ok(CtVal::QuoteItems(Vec::new()));
                }
                let p = parse_with_file_id(&src, callee.span.file_id)
                    .map_err(|e| Flow::Err(format!("parse_items parse error: {}", e)))?;
                return Ok(CtVal::QuoteItems(p.items));
            }
            "type_alias_info" if vals.len() == 1 => {
                let tname = expect_text(&vals[0])?;
                return Ok(self.ctx.type_alias_info_val(&tname));
            }
            "type_generic_parts" if vals.len() == 1 => {
                let src = expect_text(&vals[0])?;
                let (head, gargs) = match parse_type_str(&src, callee.span.file_id) {
                    Ok(TypeExpr::Named { name, args, .. }) => (
                        name,
                        args.iter()
                            .map(|a| CtVal::Text(a.display_name()))
                            .collect::<Vec<_>>(),
                    ),
                    _ => (src, Vec::new()),
                };
                let mut m = BTreeMap::new();
                m.insert("head".into(), CtVal::Text(head));
                m.insert("args".into(), CtVal::List(gargs));
                return Ok(CtVal::Record {
                    name: "TypeParts".into(),
                    fields: m,
                });
            }
            "extract_const_bounds" if vals.len() == 1 => {
                let src = expect_text(&vals[0])?;
                let (mn, mx) = if src.trim().is_empty() {
                    (None, None)
                } else {
                    parse_expr_str(&src, callee.span.file_id)
                        .map(|e| extract_const_int_bounds(&e))
                        .unwrap_or((None, None))
                };
                let mut m = BTreeMap::new();
                m.insert("has_min".into(), CtVal::Bool(mn.is_some()));
                m.insert("min_val".into(), CtVal::Int(mn.unwrap_or(0)));
                m.insert("has_max".into(), CtVal::Bool(mx.is_some()));
                m.insert("max_val".into(), CtVal::Int(mx.unwrap_or(0)));
                return Ok(CtVal::Record {
                    name: "IntBounds".into(),
                    fields: m,
                });
            }
            "subst_ident_src" if vals.len() == 3 => {
                let src = expect_text(&vals[0])?;
                let from = expect_text(&vals[1])?;
                let to = expect_text(&vals[2])?;
                let mut repl = BTreeMap::new();
                repl.insert(from, to);
                let out = match parse_expr_str(&src, callee.span.file_id) {
                    Ok(e) => format_expr_src(&subst_ident_in_expr(&e, &repl)),
                    Err(_) => src,
                };
                return Ok(CtVal::Text(out));
            }
            "subst_ident_map_src" if vals.len() == 3 => {
                let src = expect_text(&vals[0])?;
                let CtVal::List(froms) = &vals[1] else {
                    return Err(Flow::Err("subst_ident_map_src expects List[Text] as 2nd arg".into()));
                };
                let CtVal::List(tos) = &vals[2] else {
                    return Err(Flow::Err("subst_ident_map_src expects List[Text] as 3rd arg".into()));
                };
                let mut repl = BTreeMap::new();
                for (f, t) in froms.iter().zip(tos.iter()) {
                    repl.insert(expect_text(f)?, expect_text(t)?);
                }
                let out = match parse_expr_str(&src, callee.span.file_id) {
                    Ok(e) => format_expr_src(&subst_ident_in_expr(&e, &repl)),
                    Err(_) => src,
                };
                return Ok(CtVal::Text(out));
            }
            "offset_of" | "offset_of_c" if vals.len() == 2 => {
                let tname = match &vals[0] {
                    CtVal::Type(t) => t.display_name(),
                    CtVal::Text(s) => s.clone(),
                    other => {
                        return Err(Flow::Err(format!(
                            "offset_of expects a Type or Text type name as first arg, got {:?}",
                            other
                        )));
                    }
                };
                let field_name = expect_text(&vals[1])?;
                return match self.ctx.layout.offset_of(&tname, &field_name) {
                    Some(off) => Ok(CtVal::Int(off as i64)),
                    None => Err(Flow::Err(format!(
                        "unknown field `{}` on type `{}` in comptime offset_of",
                        field_name, tname
                    ))),
                };
            }
            "has_attr" if vals.len() == 2 => {
                let target = expect_text(&vals[1])?;
                let found = match &vals[0] {
                    CtVal::Record { fields, .. } => match fields.get("attrs") {
                        Some(CtVal::List(xs)) => xs
                            .iter()
                            .any(|x| matches!(x, CtVal::Text(s) if s == &target)),
                        _ => false,
                    },
                    _ => false,
                };
                return Ok(CtVal::Bool(found));
            }
            "attr_arg" if vals.len() == 2 => {
                let target = expect_text(&vals[1])?;
                let found = extract_attr_entry_field(&vals[0], &target, "arg")
                    .and_then(|v| match v {
                        CtVal::Text(s) => Some(s),
                        _ => None,
                    })
                    .unwrap_or_default();
                return Ok(CtVal::Text(found));
            }
            "attr_args" if vals.len() == 2 => {
                let target = expect_text(&vals[1])?;
                let found = extract_attr_entry_field(&vals[0], &target, "args")
                    .and_then(|v| match v {
                        CtVal::List(xs) => Some(xs),
                        _ => None,
                    })
                    .unwrap_or_default();
                return Ok(CtVal::List(found));
            }
            "attr_named_arg" if vals.len() == 3 => {
                let target = expect_text(&vals[1])?;
                let key = expect_text(&vals[2])?;
                let found = extract_attr_named_arg(&vals[0], &target, &key).unwrap_or_default();
                return Ok(CtVal::Text(found));
            }
            "compile_error" if vals.len() == 1 => {
                let msg = expect_text(&vals[0])?;
                return Err(Flow::Err(format!("compile_error: {}", msg)));
            }
            "compile_error_at" if vals.len() == 3 || vals.len() == 4 => {
                let span = ctval_to_span(&vals[0]);
                let code = expect_text(&vals[1])?;
                let message = expect_text(&vals[2])?;
                let mut notes = Vec::new();
                if vals.len() == 4 {
                    if let CtVal::List(ns) = &vals[3] {
                        for n in ns {
                            notes.push(expect_text(n)?);
                        }
                    }
                }
                self.diagnostics.push(ComptimeDiagnostic {
                    code,
                    message,
                    span,
                    notes,
                });
                return Ok(CtVal::Unit);
            }
            "comptime_emit_artifact" if vals.len() == 2 => {
                let key = expect_text(&vals[0])?;
                let payload = expect_text(&vals[1])?;
                merge_comptime_artifact(&mut self.artifacts, key, payload);
                return Ok(CtVal::Unit);
            }
            "parse_int_or" if vals.len() == 2 => {
                let s = expect_text(&vals[0])?;
                let fallback = expect_int(&vals[1])?;
                let parsed = s.trim().parse::<i64>().unwrap_or(fallback);
                return Ok(CtVal::Int(parsed));
            }
            "json_escape" if vals.len() == 1 => {
                let s = expect_text(&vals[0])?;
                return Ok(CtVal::Text(json_escape_str(&s)));
            }
            "comptime_assert" if vals.len() == 2 => {
                let ok = matches!(vals[0], CtVal::Bool(true));
                let msg = expect_text(&vals[1])?;
                if !ok {
                    return Err(Flow::Err(format!("comptime assertion failed: {}", msg)));
                }
                return Ok(CtVal::Unit);
            }
            "join" if vals.len() == 2 => {
                let sep = expect_text(&vals[1])?;
                let CtVal::List(xs) = &vals[0] else {
                    return Err(Flow::Err("join() expects List[Text] in comptime".into()));
                };
                let mut parts = Vec::with_capacity(xs.len());
                for x in xs {
                    parts.push(expect_text(x)?);
                }
                return Ok(CtVal::Text(parts.join(&sep)));
            }
            "index_of" if vals.len() == 2 => {
                let hay = expect_text(&vals[0])?;
                let needle = expect_text(&vals[1])?;
                let pos = hay.find(&needle).map(|i| i as i64).unwrap_or(-1);
                return Ok(CtVal::Int(pos));
            }
            "str_repeat" if vals.len() == 2 => {
                let s = expect_text(&vals[0])?;
                let n = expect_int(&vals[1])?.max(0) as usize;
                return Ok(CtVal::Text(s.repeat(n.min(4096))));
            }
            "config" if vals.len() == 1 => {
                let k = expect_text(&vals[0])?;
                return Ok(CtVal::Text(
                    self.ctx.build_config.get(&k).cloned().unwrap_or_default(),
                ));
            }
            "target_os" => return Ok(CtVal::Text(std::env::consts::OS.to_string())),
            "target_arch" => return Ok(CtVal::Text(std::env::consts::ARCH.to_string())),
            "target_pointer_width" => {
                return Ok(CtVal::Int((std::mem::size_of::<usize>() * 8) as i64));
            }
            "len" if vals.len() == 1 => match &vals[0] {
                CtVal::Text(s) => return Ok(CtVal::Int(s.len() as i64)),
                CtVal::List(xs) => return Ok(CtVal::Int(xs.len() as i64)),
                _ => return Err(Flow::Err("len() expects Text or List in comptime".into())),
            },
            "push" if vals.len() == 2 => {
                let mut xs = match vals.remove(0) {
                    CtVal::List(l) => l,
                    _ => return Err(Flow::Err("push() expects List in comptime".into())),
                };
                xs.push(vals.remove(0));
                return Ok(CtVal::List(xs));
            }
            "int_to_text" if vals.len() == 1 => {
                return Ok(CtVal::Text(expect_int(&vals[0])?.to_string()));
            }
            "float_to_text" if vals.len() == 1 => {
                return Ok(CtVal::Text(expect_float(&vals[0])?.to_string()));
            }
            "bool_to_text" if vals.len() == 1 => {
                return Ok(CtVal::Text(if matches!(vals[0], CtVal::Bool(true)) {
                    "true".into()
                } else {
                    "false".into()
                }));
            }
            "str_slice" if vals.len() == 3 => {
                let s = expect_text(&vals[0])?;
                let a = (expect_int(&vals[1])?.max(0) as usize).min(s.len());
                let b = (expect_int(&vals[2])?.max(0) as usize).min(s.len()).max(a);
                return Ok(CtVal::Text(s[a..b].to_string()));
            }
            "byte_at" if vals.len() == 2 => {
                let s = expect_text(&vals[0])?;
                let idx = expect_int(&vals[1])?;
                if idx < 0 || (idx as usize) >= s.len() {
                    return Ok(CtVal::Int(-1));
                }
                return Ok(CtVal::Int(s.as_bytes()[idx as usize] as i64));
            }
            "contains" if vals.len() == 2 => {
                let a = expect_text(&vals[0])?;
                let b = expect_text(&vals[1])?;
                return Ok(CtVal::Bool(a.contains(&b)));
            }
            "replace" if vals.len() == 3 => {
                let s = expect_text(&vals[0])?;
                let from = expect_text(&vals[1])?;
                let to = expect_text(&vals[2])?;
                return Ok(CtVal::Text(s.replace(&from, &to)));
            }
            "Some" if vals.len() == 1 => {
                return Ok(CtVal::Enum {
                    name: "Option".into(),
                    variant: "Some".into(),
                    payload: vals,
                });
            }
            "Ok" if vals.len() == 1 => {
                return Ok(CtVal::Enum {
                    name: "Result".into(),
                    variant: "Ok".into(),
                    payload: vals,
                });
            }
            "Err" if vals.len() == 1 => {
                return Ok(CtVal::Enum {
                    name: "Result".into(),
                    variant: "Err".into(),
                    payload: vals,
                });
            }
            _ => {}
        }

        if let Some(fdecl) = self.ctx.fns.get(fname) {
            return self.call_fn(fdecl, vals).map_err(Flow::Err);
        }
        // Check enum variant constructor
        for ed in self.ctx.enums.values() {
            if ed.variants.iter().any(|v| v.name == *fname) {
                return Ok(CtVal::Enum {
                    name: ed.name.clone(),
                    variant: fname.clone(),
                    payload: vals,
                });
            }
        }
        Err(Flow::Err(format!(
            "unknown function `{}` in comptime evaluation",
            fname
        )))
    }
}

pub(super) fn expect_int(v: &CtVal) -> Result<i64, Flow> {
    match v {
        CtVal::Int(n) => Ok(*n),
        other => Err(Flow::Err(format!("expected Int in comptime, got {:?}", other))),
    }
}

pub(super) fn expect_float(v: &CtVal) -> Result<f64, Flow> {
    match v {
        CtVal::Float(x) => Ok(*x),
        CtVal::Int(n) => Ok(*n as f64),
        other => Err(Flow::Err(format!("expected Float in comptime, got {:?}", other))),
    }
}

pub(super) fn expect_text(v: &CtVal) -> Result<String, Flow> {
    match v {
        CtVal::Text(s) => Ok(s.clone()),
        other => Err(Flow::Err(format!("expected Text in comptime, got {:?}", other))),
    }
}

pub(super) fn extract_attr_entry_field(val: &CtVal, attr_name: &str, field: &str) -> Option<CtVal> {
    let CtVal::Record { fields, .. } = val else {
        return None;
    };
    let Some(CtVal::List(entries)) = fields.get("attr_entries") else {
        return None;
    };
    for entry in entries {
        if let CtVal::Record { fields: ef, .. } = entry {
            if matches!(ef.get("name"), Some(CtVal::Text(n)) if n == attr_name) {
                return ef.get(field).cloned();
            }
        }
    }
    None
}

pub(super) fn extract_attr_named_arg(val: &CtVal, attr_name: &str, key: &str) -> Option<String> {
    let CtVal::Record { fields, .. } = val else {
        return None;
    };
    let Some(CtVal::List(entries)) = fields.get("attr_entries") else {
        return None;
    };
    for entry in entries {
        if let CtVal::Record { fields: ef, .. } = entry {
            if matches!(ef.get("name"), Some(CtVal::Text(n)) if n == attr_name) {
                if let (Some(CtVal::List(ks)), Some(CtVal::List(vs))) =
                    (ef.get("named_keys"), ef.get("named_vals"))
                {
                    for (k, v) in ks.iter().zip(vs.iter()) {
                        if matches!(k, CtVal::Text(kn) if kn == key) {
                            if let CtVal::Text(vv) = v {
                                return Some(vv.clone());
                            }
                        }
                    }
                }
            }
        }
    }
    None
}

pub(super) fn apply_assign_op(cur: CtVal, op: AssignOp, rhs: CtVal) -> Result<CtVal, Flow> {
    match op {
        AssignOp::Set => Ok(rhs),
        AssignOp::AddSet => eval_binop(BinOp::Add, cur, rhs),
        AssignOp::SubSet => eval_binop(BinOp::Sub, cur, rhs),
        AssignOp::MulSet => eval_binop(BinOp::Mul, cur, rhs),
        AssignOp::DivSet => eval_binop(BinOp::Div, cur, rhs),
        AssignOp::BitAndSet => eval_binop(BinOp::BitAnd, cur, rhs),
        AssignOp::BitOrSet => eval_binop(BinOp::BitOr, cur, rhs),
        AssignOp::BitXorSet => eval_binop(BinOp::BitXor, cur, rhs),
        AssignOp::ShlSet => eval_binop(BinOp::Shl, cur, rhs),
        AssignOp::ShrSet => eval_binop(BinOp::Shr, cur, rhs),
    }
}

pub(super) fn eval_binop(op: BinOp, l: CtVal, r: CtVal) -> Result<CtVal, Flow> {
    match (op, l, r) {
        (BinOp::Concat, CtVal::Text(a), CtVal::Text(b)) => Ok(CtVal::Text(format!("{}{}", a, b))),
        (BinOp::Concat, CtVal::QuoteItems(mut a), CtVal::QuoteItems(b)) => {
            a.extend(b);
            Ok(CtVal::QuoteItems(a))
        }
        (BinOp::Concat, CtVal::List(mut a), CtVal::List(b)) => {
            a.extend(b);
            Ok(CtVal::List(a))
        }
        (BinOp::Add, CtVal::Int(a), CtVal::Int(b)) => Ok(CtVal::Int(a.wrapping_add(b))),
        (BinOp::Sub, CtVal::Int(a), CtVal::Int(b)) => Ok(CtVal::Int(a.wrapping_sub(b))),
        (BinOp::Mul, CtVal::Int(a), CtVal::Int(b)) => Ok(CtVal::Int(a.wrapping_mul(b))),
        (BinOp::Div, CtVal::Int(a), CtVal::Int(b)) if b != 0 => Ok(CtVal::Int(a / b)),
        (BinOp::Mod, CtVal::Int(a), CtVal::Int(b)) if b != 0 => Ok(CtVal::Int(a % b)),
        (BinOp::BitAnd, CtVal::Int(a), CtVal::Int(b)) => Ok(CtVal::Int(a & b)),
        (BinOp::BitOr, CtVal::Int(a), CtVal::Int(b)) => Ok(CtVal::Int(a | b)),
        (BinOp::BitXor, CtVal::Int(a), CtVal::Int(b)) => Ok(CtVal::Int(a ^ b)),
        (BinOp::Shl, CtVal::Int(a), CtVal::Int(b)) => Ok(CtVal::Int(a.wrapping_shl(b as u32))),
        (BinOp::Shr, CtVal::Int(a), CtVal::Int(b)) => Ok(CtVal::Int(a.wrapping_shr(b as u32))),
        (BinOp::Add, CtVal::Float(a), CtVal::Float(b)) => Ok(CtVal::Float(a + b)),
        (BinOp::Sub, CtVal::Float(a), CtVal::Float(b)) => Ok(CtVal::Float(a - b)),
        (BinOp::Mul, CtVal::Float(a), CtVal::Float(b)) => Ok(CtVal::Float(a * b)),
        (BinOp::Div, CtVal::Float(a), CtVal::Float(b)) => Ok(CtVal::Float(a / b)),
        (BinOp::Lt, CtVal::Int(a), CtVal::Int(b)) => Ok(CtVal::Bool(a < b)),
        (BinOp::Le, CtVal::Int(a), CtVal::Int(b)) => Ok(CtVal::Bool(a <= b)),
        (BinOp::Gt, CtVal::Int(a), CtVal::Int(b)) => Ok(CtVal::Bool(a > b)),
        (BinOp::Ge, CtVal::Int(a), CtVal::Int(b)) => Ok(CtVal::Bool(a >= b)),
        (BinOp::Lt, CtVal::Float(a), CtVal::Float(b)) => Ok(CtVal::Bool(a < b)),
        (BinOp::Le, CtVal::Float(a), CtVal::Float(b)) => Ok(CtVal::Bool(a <= b)),
        (BinOp::Gt, CtVal::Float(a), CtVal::Float(b)) => Ok(CtVal::Bool(a > b)),
        (BinOp::Ge, CtVal::Float(a), CtVal::Float(b)) => Ok(CtVal::Bool(a >= b)),
        (BinOp::Eq, a, b) => Ok(CtVal::Bool(ctval_eq(&a, &b))),
        (BinOp::Ne, a, b) => Ok(CtVal::Bool(!ctval_eq(&a, &b))),
        (op, a, b) => Err(Flow::Err(format!(
            "unsupported comptime binary op {:?} on ({:?}, {:?})",
            op, a, b
        ))),
    }
}

pub(super) fn ctval_eq(a: &CtVal, b: &CtVal) -> bool {
    match (a, b) {
        (CtVal::Int(x), CtVal::Int(y)) => x == y,
        (CtVal::Float(x), CtVal::Float(y)) => x == y,
        (CtVal::Bool(x), CtVal::Bool(y)) => x == y,
        (CtVal::Text(x), CtVal::Text(y)) => x == y,
        (CtVal::Unit, CtVal::Unit) => true,
        (CtVal::Type(x), CtVal::Type(y)) => x.display_name() == y.display_name(),
        (CtVal::List(x), CtVal::List(y)) | (CtVal::Tuple(x), CtVal::Tuple(y)) => {
            x.len() == y.len() && x.iter().zip(y.iter()).all(|(u, v)| ctval_eq(u, v))
        }
        (
            CtVal::Enum {
                variant: v1,
                payload: p1,
                ..
            },
            CtVal::Enum {
                variant: v2,
                payload: p2,
                ..
            },
        ) => v1 == v2 && p1.len() == p2.len() && p1.iter().zip(p2.iter()).all(|(u, v)| ctval_eq(u, v)),
        _ => false,
    }
}

pub(super) fn match_ct_pattern(pat: &Pattern, val: &CtVal, bindings: &mut BTreeMap<String, CtVal>) -> bool {
    match (pat, val) {
        (Pattern::Wildcard(_), _) => true,
        (Pattern::Int(n, _), CtVal::Int(v)) => n == v,
        (Pattern::Bool(b, _), CtVal::Bool(v)) => b == v,
        (Pattern::Str(s, _), CtVal::Text(v)) => s == v,
        (Pattern::Ident(name, _), v) => {
            bindings.insert(name.clone(), v.clone());
            true
        }
        (Pattern::Tuple(ps, _), CtVal::Tuple(vs)) if ps.len() == vs.len() => ps
            .iter()
            .zip(vs.iter())
            .all(|(p, v)| match_ct_pattern(p, v, bindings)),
        (
            Pattern::Variant { name, binding, .. },
            CtVal::Enum {
                variant, payload, ..
            },
        ) => {
            let leaf = name.rsplit('.').next().unwrap_or(name);
            if leaf != variant {
                return false;
            }
            if let Some(b) = binding {
                if b != "_" {
                    if let Some(v0) = payload.first() {
                        bindings.insert(b.clone(), v0.clone());
                    }
                }
            }
            true
        }
        (
            Pattern::VariantMulti { name, patterns, .. },
            CtVal::Enum {
                variant, payload, ..
            },
        ) => {
            let leaf = name.rsplit('.').next().unwrap_or(name);
            leaf == variant
                && patterns.len() == payload.len()
                && patterns
                    .iter()
                    .zip(payload.iter())
                    .all(|(p, v)| match_ct_pattern(p, v, bindings))
        }
        _ => false,
    }
}

pub(super) fn ctval_to_ast_expr(val: &CtVal, span: Span) -> Result<Expr, String> {
    let kind = match val {
        CtVal::Int(n) => ExprKind::Int(*n),
        CtVal::Float(x) => ExprKind::Float(*x),
        CtVal::Bool(b) => ExprKind::Bool(*b),
        CtVal::Text(s) => ExprKind::Str(s.clone()),
        CtVal::Unit => ExprKind::Int(0),
        CtVal::List(xs) => {
            let mut es = Vec::with_capacity(xs.len());
            for x in xs {
                es.push(ctval_to_ast_expr(x, span)?);
            }
            ExprKind::List(es)
        }
        CtVal::Tuple(xs) => {
            let mut es = Vec::with_capacity(xs.len());
            for x in xs {
                es.push(ctval_to_ast_expr(x, span)?);
            }
            ExprKind::Tuple(es)
        }
        CtVal::Record { name, fields } => {
            let mut fs = Vec::with_capacity(fields.len());
            for (k, v) in fields {
                fs.push((k.clone(), ctval_to_ast_expr(v, span)?));
            }
            ExprKind::RecordLit {
                name: name.clone(),
                version: None,
                fields: fs,
            }
        }
        CtVal::Enum {
            variant, payload, ..
        } => {
            if payload.is_empty() {
                ExprKind::Ident(variant.clone())
            } else {
                let mut args = Vec::with_capacity(payload.len());
                for p in payload {
                    args.push(CallArg {
                        name: None,
                        value: ctval_to_ast_expr(p, span)?,
                    });
                }
                ExprKind::Call {
                    callee: Box::new(Expr {
                        kind: ExprKind::Ident(variant.clone()),
                        span,
                    }),
                    args,
                }
            }
        }
        CtVal::Type(t) => ExprKind::Str(t.display_name()),
        CtVal::QuoteExpr(blk) => {
            return Ok(block_to_clean_expr(blk.clone(), span));
        }
        CtVal::QuoteItems(_) => {
            return Err("cannot splice `quote items` directly into expression position".into());
        }
    };
    Ok(Expr { kind, span })
}

pub(super) fn block_to_clean_expr(blk: Block, span: Span) -> Expr {
    if blk.stmts.is_empty() {
        if let Some(t) = blk.tail {
            return *t;
        }
    }
    Expr {
        kind: ExprKind::Block(blk),
        span,
    }
}

pub(super) fn extract_const_int_bounds(pred: &Expr) -> (Option<i64>, Option<i64>) {
    match &pred.kind {
        ExprKind::Binary {
            op: BinOp::And,
            left,
            right,
        } => {
            let (lmin, lmax) = extract_const_int_bounds(left);
            let (rmin, rmax) = extract_const_int_bounds(right);
            (
                match (lmin, rmin) {
                    (Some(a), Some(b)) => Some(a.max(b)),
                    (a, b) => a.or(b),
                },
                match (lmax, rmax) {
                    (Some(a), Some(b)) => Some(a.min(b)),
                    (a, b) => a.or(b),
                },
            )
        }
        ExprKind::Binary { op, left, right } => {
            if matches!(&left.kind, ExprKind::Ident(s) if s == "self") {
                if let ExprKind::Int(n) = &right.kind {
                    return match op {
                        BinOp::Ge => (Some(*n), None),
                        BinOp::Gt => (Some(*n + 1), None),
                        BinOp::Le => (None, Some(*n)),
                        BinOp::Lt => (None, Some(*n - 1)),
                        _ => (None, None),
                    };
                }
            }
            if matches!(&right.kind, ExprKind::Ident(s) if s == "self") {
                if let ExprKind::Int(n) = &left.kind {
                    return match op {
                        BinOp::Le => (Some(*n), None),
                        BinOp::Lt => (Some(*n + 1), None),
                        BinOp::Ge => (None, Some(*n)),
                        BinOp::Gt => (None, Some(*n - 1)),
                        _ => (None, None),
                    };
                }
            }
            (None, None)
        }
        _ => (None, None),
    }
}

pub(super) fn subst_ident_in_expr(expr: &Expr, repl: &BTreeMap<String, String>) -> Expr {
    let kind = match &expr.kind {
        ExprKind::Ident(s) => ExprKind::Ident(repl.get(s).cloned().unwrap_or_else(|| s.clone())),
        ExprKind::Binary { op, left, right } => ExprKind::Binary {
            op: *op,
            left: Box::new(subst_ident_in_expr(left, repl)),
            right: Box::new(subst_ident_in_expr(right, repl)),
        },
        ExprKind::Unary { op, expr: inner } => ExprKind::Unary {
            op: *op,
            expr: Box::new(subst_ident_in_expr(inner, repl)),
        },
        ExprKind::Call { callee, args } => ExprKind::Call {
            callee: Box::new(subst_ident_in_expr(callee, repl)),
            args: args
                .iter()
                .map(|a| CallArg {
                    name: a.name.clone(),
                    value: subst_ident_in_expr(&a.value, repl),
                })
                .collect(),
        },
        ExprKind::Field { target, field } => {
            if matches!(&target.kind, ExprKind::Ident(s) if s == "self") {
                if let Some(mapped) = repl.get(field) {
                    return Expr {
                        kind: ExprKind::Ident(mapped.clone()),
                        span: expr.span,
                    };
                }
            }
            ExprKind::Field {
                target: Box::new(subst_ident_in_expr(target, repl)),
                field: field.clone(),
            }
        }
        ExprKind::Index { target, index } => ExprKind::Index {
            target: Box::new(subst_ident_in_expr(target, repl)),
            index: Box::new(subst_ident_in_expr(index, repl)),
        },
        ExprKind::Cast { expr: inner, ty } => ExprKind::Cast {
            expr: Box::new(subst_ident_in_expr(inner, repl)),
            ty: ty.clone(),
        },
        other => other.clone(),
    };
    Expr {
        kind,
        span: expr.span,
    }
}

