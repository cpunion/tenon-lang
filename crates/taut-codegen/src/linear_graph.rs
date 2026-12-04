//! Lower single-use Float32 graph layers with whole tensor inputs and no intervening effects.
use std::path::Path;
use taut_syntax::*;

fn strip_type_module_prefix(ty: &mut TypeExpr) {
    match ty {
        TypeExpr::Named { name, args, .. } => {
            if let Some((_, short)) = name.rsplit_once('.') {
                *name = short.to_string();
            }
            for a in args {
                strip_type_module_prefix(a);
            }
        }
        TypeExpr::Dyn {
            interface, args, ..
        } => {
            if let Some((_, short)) = interface.rsplit_once('.') {
                *interface = short.to_string();
            }
            for a in args {
                strip_type_module_prefix(a);
            }
        }
        TypeExpr::Tuple(es, _) => {
            for e in es {
                strip_type_module_prefix(e);
            }
        }
        TypeExpr::Fn { params, ret, .. } => {
            for p in params {
                strip_type_module_prefix(p);
            }
            if let Some(r) = ret {
                strip_type_module_prefix(r);
            }
        }
        TypeExpr::Array { elem, .. } => strip_type_module_prefix(elem),
    }
}

fn strip_fn_type_module_prefixes(decl: &mut FnDecl) {
    for p in &mut decl.params {
        strip_type_module_prefix(&mut p.ty);
    }
    if let Some(ret) = &mut decl.ret_ty {
        strip_type_module_prefix(ret);
    }
}

fn std_function(p: &Program, name: &str, file: &str, source: &str) -> bool {
    let mut decls = p.items.iter().filter_map(|i| match i {
        Item::Fn(f) if f.name == name => Some(f),
        _ => None,
    });
    let Some(f) = decls.next() else { return false };
    decls.next().is_none()
        && p.source_files
            .get(f.span.file_id as usize)
            .is_some_and(|path| Path::new(path).ends_with(file))
        && parse_with_file_id(source, f.span.file_id).is_ok_and(|reference| {
            reference.items.into_iter().any(|item| match item {
                Item::Fn(mut decl) => {
                    strip_fn_type_module_prefixes(&mut decl);
                    &decl == f
                }
                _ => false,
            })
        })
}

fn ident(e: &Expr) -> Option<&str> {
    match &e.kind {
        ExprKind::Ident(s) => Some(s),
        _ => None,
    }
}

fn args<'a>(e: &'a Expr, op: &str) -> Option<(&'a Expr, &'a [CallArg])> {
    let ExprKind::Call { callee, args } = &e.kind else {
        return None;
    };
    (ident(callee) == Some(op) && args.iter().all(|a| a.name.is_none())).then_some((callee, args))
}

fn fused_call(f: &FnDecl) -> Option<Expr> {
    if !f.attrs.iter().any(|a| a.name == "gpu.graph") {
        return None;
    }
    // Consume the single-use intermediates backwards from the return value. Any
    // unused operation, mutable binding, shadow or non-graph argument prevents fusion.
    let mut definitions = std::collections::BTreeMap::new();
    let mut params = std::collections::BTreeSet::new();
    const OPS: &[&str] = &[
        "tensor2d_matmul",
        "tensor2d_add_relu",
        "tg_relu",
        "tg_add",
        "gpu_auto_mlp",
        "gpu_auto_linear_relu",
    ];
    for p in &f.params {
        if p.is_inout || p.ty.display_name() != "Tensor2D" || OPS.contains(&p.name.as_str()) {
            return None;
        }
        params.insert(p.name.as_str());
    }
    for stmt in &f.body.stmts {
        let Stmt::Let {
            name,
            value,
            is_mut: false,
            ty,
            ..
        } = stmt
        else {
            return None;
        };
        if ty.as_ref().is_some_and(|t| t.display_name() != "Tensor2D")
            || params.contains(name.as_str())
            || OPS.contains(&name.as_str())
            || definitions.insert(name.as_str(), value).is_some()
        {
            return None;
        }
    }
    let tail = f.body.tail.as_deref()?;
    let mut current = tail;
    let mut layers = Vec::new();
    loop {
        if let Some(name) = ident(current) {
            if params.contains(name) {
                break;
            }
            current = definitions.remove(name)?;
        }
        let (product, bias) = if let Some((_, [product, bias])) = args(current, "tensor2d_add_relu")
        {
            (product, bias)
        } else {
            let (_, [add]) = args(current, "tg_relu")? else {
                return None;
            };
            let sum = definitions.remove(ident(&add.value)?)?;
            let (_, [product, bias]) = args(sum, "tg_add")? else {
                return None;
            };
            (product, bias)
        };
        let product = definitions.remove(ident(&product.value)?)?;
        let (_, [a, w]) = args(product, "tensor2d_matmul")? else {
            return None;
        };
        if !params.contains(ident(&w.value)?) || !params.contains(ident(&bias.value)?) {
            return None;
        }
        layers.push((w, bias));
        current = &a.value;
        if layers.len() > 2 {
            return None;
        }
    }
    if !definitions.is_empty() || layers.is_empty() {
        return None;
    }
    let target = if layers.len() == 2 {
        "gpu_auto_mlp"
    } else {
        "gpu_auto_linear_relu"
    };
    let mut inputs = vec![CallArg {
        name: None,
        value: current.clone(),
    }];
    for (w, bias) in layers.into_iter().rev() {
        inputs.extend([w.clone(), bias.clone()]);
    }
    Some(Expr {
        span: tail.span,
        kind: ExprKind::Call {
            callee: Box::new(Expr {
                span: tail.span,
                kind: ExprKind::Ident(target.into()),
            }),
            args: inputs,
        },
    })
}

pub(super) fn lower(p: &mut Program) {
    if !p
        .items
        .iter()
        .any(|item| matches!(item, Item::Fn(f) if f.attrs.iter().any(|a| a.name == "gpu.graph")))
    {
        return;
    }
    let pure: std::collections::BTreeSet<_> = p
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Fn(f) if f.is_pure && f.params.iter().all(|p| !p.is_inout) => {
                Some(f.name.clone())
            }
            _ => None,
        })
        .collect();
    for item in &mut p.items {
        if let Item::Fn(f) = item {
            if let Some(named) = graph_calls::named_graph_calls(f, |op| pure.contains(op)) {
                *f = named;
            }
        }
    }
    if !std_function(
        p,
        "gpu_auto_linear_relu",
        "std/gpu/runtime.taut",
        include_str!("../../../std/gpu/runtime.taut"),
    ) || !std_function(
        p,
        "gpu_auto_mlp",
        "std/gpu/runtime.taut",
        include_str!("../../../std/gpu/runtime.taut"),
    ) || !["tensor2d_matmul", "tensor2d_add_relu", "tg_add", "tg_relu"]
        .iter()
        .all(|op| {
            std_function(
                p,
                op,
                "std/gpu/tensor.taut",
                include_str!("../../../std/gpu/tensor.taut"),
            )
        })
    {
        return;
    }
    for item in &mut p.items {
        if let Item::Fn(f) = item {
            if let Some(call) = fused_call(f) {
                f.body.stmts.clear();
                f.body.tail = Some(Box::new(call));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matching_function_names_do_not_replace_custom_implementations() {
        let reference = "pub fn tensor2d_matmul(x Int) Int { x + 1 }";
        let mut program = parse_with_file_id(reference, 0).unwrap();
        program.source_files = vec!["/project/std/gpu/tensor.taut".into()];
        assert!(std_function(
            &program,
            "tensor2d_matmul",
            "std/gpu/tensor.taut",
            reference
        ));
        program.items = parse_with_file_id(&reference.replace("+ 1", "+ 2"), 0)
            .unwrap()
            .items;
        assert!(!std_function(
            &program,
            "tensor2d_matmul",
            "std/gpu/tensor.taut",
            reference
        ));

        let src = "@gpu.graph pub fn layer(a Tensor2D,b Tensor2D,bias Tensor2D) Tensor2D { let tmp = tensor2d_matmul(a,b); tensor2d_add_relu(tmp,bias) }";
        for (code, should_fuse) in [
            (src.to_string(), true),
            (src.replace("tmp", "bias"), false),
            (
                src.replace(
                    "tensor2d_add_relu(tmp",
                    "print(1); tensor2d_add_relu(tmp",
                ),
                false,
            ),
        ] {
            let parsed = parse(&code).unwrap();
            let Item::Fn(f) = &parsed.items[0] else {
                panic!("expected graph")
            };
            assert_eq!(fused_call(f).is_some(), should_fuse);
        }
    }
}
