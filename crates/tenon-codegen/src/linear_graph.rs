//! Lower a closed Float32 graph to the hosted runtime. Match only the two standard
//! operations, in SSA order, with whole tensor inputs and no intervening effects.
use std::path::Path;
use tenon_syntax::*;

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
            reference
                .items
                .iter()
                .any(|item| matches!(item, Item::Fn(decl) if decl == f))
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
    if !f.attrs.iter().any(|a| a.name == "gpu_graph") {
        return None;
    }
    let [
        Stmt::Let {
            name,
            value,
            ty: None,
            is_mut: false,
            ..
        },
    ] = &f.body.stmts[..]
    else {
        return None;
    };
    let (_, product) = args(value, "tensor2d_matmul")?;
    let [a, b] = product else { return None };
    let tail = f.body.tail.as_deref()?;
    let (op, sum) = args(tail, "tensor2d_add_relu")?;
    let [ab, bias] = sum else { return None };
    if ident(&ab.value)? != name || ident(&bias.value)? == name {
        return None;
    }
    for arg in [a, b, bias] {
        let param = ident(&arg.value)?;
        if !f
            .params
            .iter()
            .any(|p| p.name == param && !p.is_inout && p.ty.display_name() == "Tensor2D")
        {
            return None;
        }
    }
    // A function-typed parameter can shadow a library function in a call.
    if f.params.iter().any(|p| {
        matches!(
            p.name.as_str(),
            "tensor2d_matmul" | "tensor2d_add_relu" | "gpu_auto_linear_relu"
        )
    }) || matches!(name.as_str(), "tensor2d_add_relu" | "gpu_auto_linear_relu")
    {
        return None;
    }
    let callee = Box::new(Expr {
        kind: ExprKind::Ident("gpu_auto_linear_relu".into()),
        span: op.span,
    });
    Some(Expr {
        span: tail.span,
        kind: ExprKind::Call {
            callee,
            args: vec![a.clone(), b.clone(), bias.clone()],
        },
    })
}

pub(super) fn lower(p: &mut Program) {
    if !p
        .items
        .iter()
        .any(|item| matches!(item, Item::Fn(f) if f.attrs.iter().any(|a| a.name == "gpu_graph")))
    {
        return;
    }
    if !std_function(
        p,
        "gpu_auto_linear_relu",
        "std/gpu/runtime.tn",
        include_str!("../../../std/gpu/runtime.tn"),
    ) || !["tensor2d_matmul", "tensor2d_add_relu"].iter().all(|op| {
        std_function(
            p,
            op,
            "std/gpu/tensor.tn",
            include_str!("../../../std/gpu/tensor.tn"),
        )
    }) {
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
        program.source_files = vec!["/project/std/gpu/tensor.tn".into()];
        assert!(std_function(
            &program,
            "tensor2d_matmul",
            "std/gpu/tensor.tn",
            reference
        ));
        program.items = parse_with_file_id(&reference.replace("+ 1", "+ 2"), 0)
            .unwrap()
            .items;
        assert!(!std_function(
            &program,
            "tensor2d_matmul",
            "std/gpu/tensor.tn",
            reference
        ));

        let src = "@gpu_graph pub fn layer(a Tensor2D,b Tensor2D,bias Tensor2D) Tensor2D { let tmp = tensor2d_matmul(a,b); tensor2d_add_relu(tmp,bias) }";
        for (code, should_fuse) in [
            (src.to_string(), true),
            (src.replace("tmp", "bias"), false),
            (
                src.replace(
                    "tensor2d_add_relu(tmp",
                    "print_int(1); tensor2d_add_relu(tmp",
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
