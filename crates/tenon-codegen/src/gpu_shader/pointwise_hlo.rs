//! Structural lowering for raw pointwise kernels. The tensor ABI returns exactly
//! one full output, so partial writes and workgroup-dependent code cannot use it.
use std::collections::{BTreeMap, BTreeSet};
use tenon_syntax::{AssignOp, BinOp, Expr, ExprKind, FnDecl, Stmt, UnOp};

#[derive(Default)]
struct Pointwise<'a> {
    inputs: BTreeMap<&'a str, String>,
    locals: BTreeMap<&'a str, String>,
    lanes: BTreeSet<&'a str>,
    next_value: usize,
    ty: String,
    code: String,
}

impl Pointwise<'_> {
    fn is_lane(&self, e: &Expr) -> bool {
        match &e.kind {
            ExprKind::Ident(s) => self.lanes.contains(s.as_str()),
            ExprKind::Call { callee, args } => {
                args.is_empty()
                    && matches!(&callee.kind, ExprKind::Ident(s) if s == "gpu_global_id_x")
            }
            _ => false,
        }
    }

    fn value(&mut self, e: &Expr) -> Option<String> {
        let (op, args) = match &e.kind {
            ExprKind::Ident(s) => return self.locals.get(s.as_str()).cloned(),
            ExprKind::Index { target, index } if self.is_lane(index) => {
                let ExprKind::Ident(s) = &target.kind else {
                    return None;
                };
                return self.inputs.get(s.as_str()).cloned();
            }
            ExprKind::Binary { op, left, right } => {
                let name = match op {
                    BinOp::Add => "add",
                    BinOp::Sub => "subtract",
                    BinOp::Mul => "multiply",
                    BinOp::Div => "divide",
                    _ => return None,
                };
                (
                    name,
                    format!("{}, {}", self.value(left)?, self.value(right)?),
                )
            }
            ExprKind::Unary {
                op: UnOp::Neg,
                expr,
            } => ("negate", self.value(expr)?),
            ExprKind::Call { callee, args } if args.len() == 1 => {
                let ExprKind::Ident(s) = &callee.kind else {
                    return None;
                };
                let name = match s.as_str() {
                    "gpu_exp" => "exponential",
                    "gpu_sqrt" => "sqrt",
                    "gpu_rsqrt" => "rsqrt",
                    "gpu_sin" => "sine",
                    "gpu_cos" => "cosine",
                    "gpu_tanh" => "tanh",
                    _ => return None,
                };
                (name, self.value(&args[0].value)?)
            }
            _ => return None,
        };
        let id = format!("%v{}", self.next_value);
        self.next_value += 1;
        self.code
            .push_str(&format!("    {id} = stablehlo.{op} {args} : {}\n", self.ty));
        Some(id)
    }
}

pub(super) fn emit(f: &FnDecl) -> Option<String> {
    let mut outputs = f.params.iter().filter(|p| p.is_inout);
    let output = outputs.next()?;
    if outputs.next().is_some() || f.body.tail.is_some() {
        return None;
    }
    let extent = if let Some(attr) = tenon_verify::gpu_writes::bounded_attribute(f) {
        let ([n, 1, 1], _) = tenon_verify::gpu_writes::wgsl_geometry(attr).ok()? else {
            return None;
        };
        n.to_string()
    } else {
        "?".into()
    };
    let mut hlo = Pointwise {
        ty: format!("tensor<{extent}xf32>"),
        ..Default::default()
    };
    let mut args = Vec::new();
    for p in &f.params {
        if p.ty.display_name() != "List[Float32]" {
            return None;
        }
        if !p.is_inout {
            let arg = format!("%arg{}", args.len());
            args.push(format!("{arg}: {}", hlo.ty));
            hlo.inputs.insert(&p.name, arg);
        }
    }
    hlo.code = format!(
        "  func.func public @{}({}) -> {} {{\n",
        f.name,
        args.join(", "),
        hlo.ty
    );
    let (last, prefix) = f.body.stmts.split_last()?;
    for stmt in prefix {
        let Stmt::Let {
            name,
            value,
            ty,
            is_mut: false,
            ..
        } = stmt
        else {
            return None;
        };
        if f.params.iter().any(|p| p.name == *name)
            || hlo.locals.contains_key(name.as_str())
            || hlo.lanes.contains(name.as_str())
        {
            return None;
        }
        if hlo.is_lane(value) {
            if ty.as_ref().is_some_and(|t| t.display_name() != "Int") {
                return None;
            }
            hlo.lanes.insert(name);
        } else {
            if ty.as_ref().is_some_and(|t| t.display_name() != "Float32") {
                return None;
            }
            let value = hlo.value(value)?;
            hlo.locals.insert(name, value);
        }
    }
    let Stmt::Assign {
        target,
        op: AssignOp::Set,
        value,
        ..
    } = last
    else {
        return None;
    };
    let ExprKind::Index { target, index } = &target.kind else {
        return None;
    };
    if !matches!(&target.kind, ExprKind::Ident(name) if name == &output.name) || !hlo.is_lane(index)
    {
        return None;
    }
    let result = hlo.value(value)?;
    hlo.code
        .push_str(&format!("    return {result} : {}\n  }}\n", hlo.ty));
    Some(hlo.code)
}
