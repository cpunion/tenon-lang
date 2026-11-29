//! Name the intermediates of straight-line tensor graphs. Verification can then
//! use each call's postconditions on precisely the value passed to the next call.
use crate::*;
use std::collections::BTreeSet;

pub fn named_graph_calls(f: &FnDecl, pure: impl Fn(&str) -> bool) -> Option<FnDecl> {
    if !f.attrs.iter().any(|a| a.name == "gpu_graph") {
        return None;
    }
    let mut names: BTreeSet<_> = f.params.iter().map(|p| p.name.clone()).collect();
    for stmt in &f.body.stmts {
        let Stmt::Let {
            name,
            is_mut: false,
            ..
        } = stmt
        else {
            return None;
        };
        if !names.insert(name.clone()) {
            return None;
        }
    }
    fn visit(
        e: &mut Expr,
        stmts: &mut Vec<Stmt>,
        names: &mut BTreeSet<String>,
        pure: &impl Fn(&str) -> bool,
        fresh: &mut usize,
    ) -> Option<()> {
        if matches!(e.kind, ExprKind::Ident(_)) {
            return Some(());
        }
        let ExprKind::Call { callee, args } = &mut e.kind else {
            return None;
        };
        let ExprKind::Ident(op) = &callee.kind else {
            return None;
        };
        if names.contains(op)
            || !pure(op)
            || !matches!(
                op.as_str(),
                "tensor2d_matmul" | "tensor2d_add_relu" | "tg_add" | "tg_relu" | "tg_matmul"
            )
        {
            return None;
        }
        for arg in args {
            if arg.name.is_some() {
                return None;
            }
            visit(&mut arg.value, stmts, names, pure, fresh)?;
            if matches!(arg.value.kind, ExprKind::Call { .. }) {
                let name = loop {
                    let candidate = format!("__tenon_graph_tmp_{}", *fresh);
                    *fresh += 1;
                    if names.insert(candidate.clone()) {
                        break candidate;
                    }
                };
                let span = arg.value.span;
                let value = std::mem::replace(
                    &mut arg.value,
                    Expr {
                        kind: ExprKind::Ident(name.clone()),
                        span,
                    },
                );
                stmts.push(Stmt::Let {
                    name,
                    ty: None,
                    value,
                    is_mut: false,
                    span,
                });
            }
        }
        Some(())
    }
    let mut result = f.clone();
    let mut stmts = Vec::new();
    let mut fresh = 0;
    for mut stmt in std::mem::take(&mut result.body.stmts) {
        if let Stmt::Let { value, .. } = &mut stmt {
            visit(value, &mut stmts, &mut names, &pure, &mut fresh)?;
        }
        stmts.push(stmt);
    }
    visit(
        result.body.tail.as_deref_mut()?,
        &mut stmts,
        &mut names,
        &pure,
        &mut fresh,
    )?;
    if stmts.len() == f.body.stmts.len() {
        return None;
    }
    result.body.stmts = stmts;
    Some(result)
}
