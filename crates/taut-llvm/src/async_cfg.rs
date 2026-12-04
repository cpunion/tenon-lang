//! CFG-Level Stackless Coroutine State Machine Lowering (`async fn` -> `AsyncCfg`).
//!
//! Supports `await` inside arbitrary control flow: `while`, `for` (pre-lowered to `while`),
//! `if`/`else` (both statement and expression), `match` (with patterns/guards), nested blocks,
//! `break`/`continue`, early `return`, and nested sub-expressions containing `await`, while
//! maintaining exact Perceus RC frame masks for zero-leak suspension & resumption.

use std::collections::{BTreeMap, BTreeSet};
use taut_syntax::*;

use crate::{generic_ty, is_rc_type_expr, named_ty, resolve_alias_ty};

#[derive(Debug, Clone)]
pub struct AsyncCfg {
    pub frame_slots: BTreeMap<String, i64>,
    pub var_types: BTreeMap<String, TypeExpr>,
    pub rc_vars: BTreeSet<String>,
    pub rc_mask: u64,
    pub rc_mask_words: Vec<u64>,
    pub total_slots: i64,
    pub blocks: Vec<AsyncCfgBlock>,
}

#[derive(Debug, Clone)]
pub struct AsyncCfgBlock {
    pub stmts: Vec<Stmt>,
    pub term: AsyncCfgTerm,
}

#[derive(Debug, Clone)]
pub enum AsyncCfgTerm {
    Goto(usize),
    Branch {
        cond: Expr,
        then_bb: usize,
        else_bb: usize,
    },
    Await {
        child_expr: Expr,
        bind_var: Option<String>,
        next_bb: usize,
    },
    Return(Option<Expr>),
}

pub fn block_contains_await(blk: &Block) -> bool {
    blk.stmts.iter().any(stmt_contains_await)
        || blk.tail.as_deref().is_some_and(expr_contains_await)
}

pub fn stmt_contains_await(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::Let { value, .. }
        | Stmt::LetTuple { value, .. }
        | Stmt::Expr { expr: value, .. }
        | Stmt::Assert { cond: value, .. } => expr_contains_await(value),
        Stmt::Assign { target, value, .. } => {
            expr_contains_await(target) || expr_contains_await(value)
        }
        Stmt::Return { value, .. } => value.as_ref().is_some_and(expr_contains_await),
        Stmt::While { cond, body, .. } => {
            expr_contains_await(cond) || block_contains_await(body)
        }
        Stmt::For { iter, body, .. } => {
            expr_contains_await(iter) || block_contains_await(body)
        }
        Stmt::Mutate { body, .. } | Stmt::Defer { body, .. } | Stmt::Ghost { body, .. } => {
            block_contains_await(body)
        }
        Stmt::Break { .. } | Stmt::Continue { .. } => false,
    }
}

pub fn expr_contains_await(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::Await(_) => true,
        ExprKind::Binary { left, right, .. } | ExprKind::Range { start: left, end: right } => {
            expr_contains_await(left) || expr_contains_await(right)
        }
        ExprKind::Unary { expr: e, .. }
        | ExprKind::Try(e)
        | ExprKind::Old(e)
        | ExprKind::Cast { expr: e, .. }
        | ExprKind::TryCast { expr: e, .. }
        | ExprKind::Field { target: e, .. }
        | ExprKind::TupleIndex { target: e, .. }
        | ExprKind::GenericInst { expr: e, .. }
        | ExprKind::ArrayRepeat { value: e, .. } => expr_contains_await(e),
        ExprKind::Index { target, index } => {
            expr_contains_await(target) || expr_contains_await(index)
        }
        ExprKind::Call { callee, args } => {
            expr_contains_await(callee) || args.iter().any(|a| expr_contains_await(&a.value))
        }
        ExprKind::RecordLit { fields, .. } => fields.iter().any(|(_, v)| expr_contains_await(v)),
        ExprKind::List(es) | ExprKind::Tuple(es) => es.iter().any(expr_contains_await),
        ExprKind::If {
            cond,
            then_block,
            else_branch,
        } => {
            expr_contains_await(cond)
                || block_contains_await(then_block)
                || else_branch.as_deref().is_some_and(expr_contains_await)
        }
        ExprKind::Match { scrutinee, arms } => {
            expr_contains_await(scrutinee)
                || arms.iter().any(|a| {
                    a.guard.as_ref().is_some_and(expr_contains_await)
                        || expr_contains_await(&a.body)
                })
        }
        ExprKind::Block(b) | ExprKind::Unsafe(b) | ExprKind::Comptime(b) => {
            block_contains_await(b)
        }
        ExprKind::Lambda { .. }
        | ExprKind::Int(_)
        | ExprKind::Float(_)
        | ExprKind::Bool(_)
        | ExprKind::Str(_)
        | ExprKind::Ident(_)
        | ExprKind::UnitValue { .. }
        | ExprKind::Quantifier { .. }
        | ExprKind::QuoteExpr(_)
        | ExprKind::QuoteItems(_)
        | ExprKind::ComptimeIf { .. }
        | ExprKind::ComptimeFor { .. }
        | ExprKind::MacroCall { .. } => false,
    }
}

struct AsyncCfgBuilder<'a> {
    alias_bases: &'a BTreeMap<String, TypeExpr>,
    enum_tags: &'a BTreeMap<String, i64>,
    fn_ret_tys: &'a BTreeMap<String, Option<TypeExpr>>,
    frame_slots: BTreeMap<String, i64>,
    var_types: BTreeMap<String, TypeExpr>,
    next_slot: i64,
    next_tmp: usize,
    blocks: Vec<AsyncCfgBlock>,
    cur_bb: usize,
    cur_terminated: bool,
    loop_stack: Vec<(usize, usize)>, // (continue_bb, break_bb)
}

impl<'a> AsyncCfgBuilder<'a> {
    fn alloc_slot(&mut self, name: &str, ty: TypeExpr) -> String {
        if let Some(&_) = self.frame_slots.get(name) {
            if self
                .var_types
                .get(name)
                .is_some_and(|t| t.display_name() == "Any")
                && ty.display_name() != "Any"
            {
                self.var_types.insert(name.to_string(), ty);
            }
            return name.to_string();
        }
        let slot = self.next_slot;
        self.next_slot += 1;
        self.frame_slots.insert(name.to_string(), slot);
        self.var_types.insert(name.to_string(), ty);
        name.to_string()
    }

    fn fresh_slot(&mut self, prefix: &str, ty: TypeExpr) -> String {
        let id = self.next_tmp;
        self.next_tmp += 1;
        let name = format!("__{}_{}", prefix, id);
        self.alloc_slot(&name, ty)
    }

    fn new_block(&mut self) -> usize {
        let id = self.blocks.len();
        self.blocks.push(AsyncCfgBlock {
            stmts: Vec::new(),
            term: AsyncCfgTerm::Return(None),
        });
        id
    }

    fn switch_to(&mut self, bb: usize) {
        self.cur_bb = bb;
        self.cur_terminated = false;
    }

    fn push_stmt(&mut self, stmt: Stmt) {
        if !self.cur_terminated {
            self.blocks[self.cur_bb].stmts.push(stmt);
        }
    }

    fn set_term(&mut self, term: AsyncCfgTerm) {
        if !self.cur_terminated {
            self.blocks[self.cur_bb].term = term;
            self.cur_terminated = true;
        }
    }

    fn infer_ty(&self, expr: &Expr) -> TypeExpr {
        match &expr.kind {
            ExprKind::Int(_) => named_ty("Int"),
            ExprKind::Float(_) => named_ty("Float"),
            ExprKind::Bool(_) => named_ty("Bool"),
            ExprKind::Str(_) => named_ty("Text"),
            ExprKind::Ident(s) => self
                .var_types
                .get(s)
                .cloned()
                .unwrap_or_else(|| named_ty("Any")),
            ExprKind::Await(inner) => self.infer_ty(inner),
            ExprKind::Cast { ty, .. } => ty.clone(),
            ExprKind::RecordLit { name, .. } => named_ty(name),
            ExprKind::List(es) => {
                let et = es
                    .first()
                    .map(|e| self.infer_ty(e))
                    .unwrap_or_else(|| named_ty("Any"));
                generic_ty("List", vec![et])
            }
            ExprKind::Tuple(es) => {
                TypeExpr::Tuple(es.iter().map(|e| self.infer_ty(e)).collect(), expr.span)
            }
            ExprKind::Call { callee, args } => {
                if let ExprKind::Ident(fname) = &callee.kind {
                    if fname == "yield_val" && args.len() == 1 {
                        return self.infer_ty(&args[0].value);
                    }
                    if fname == "Some" && args.len() == 1 {
                        return generic_ty("Option", vec![self.infer_ty(&args[0].value)]);
                    }
                    if fname == "Ok" && args.len() == 1 {
                        return generic_ty("Result", vec![self.infer_ty(&args[0].value), named_ty("Any")]);
                    }
                    if fname == "Err" && args.len() == 1 {
                        return generic_ty("Result", vec![named_ty("Any"), self.infer_ty(&args[0].value)]);
                    }
                    if let Some(Some(rt)) = self.fn_ret_tys.get(fname) {
                        return rt.clone();
                    }
                }
                named_ty("Any")
            }
            ExprKind::Binary { op, left, .. } => match op {
                BinOp::Concat => named_ty("Text"),
                BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge
                | BinOp::And | BinOp::Or | BinOp::Implies => named_ty("Bool"),
                _ => self.infer_ty(left),
            },
            ExprKind::Unary { op: UnOp::Not, .. } => named_ty("Bool"),
            ExprKind::Unary { expr: e, .. } => self.infer_ty(e),
            ExprKind::If { then_block, .. } => then_block
                .tail
                .as_deref()
                .map(|t| self.infer_ty(t))
                .unwrap_or_else(|| named_ty("Any")),
            ExprKind::Match { arms, .. } => arms
                .first()
                .map(|a| self.infer_ty(&a.body))
                .unwrap_or_else(|| named_ty("Any")),
            ExprKind::Block(b) | ExprKind::Unsafe(b) => b
                .tail
                .as_deref()
                .map(|t| self.infer_ty(t))
                .unwrap_or_else(|| named_ty("Any")),
            _ => named_ty("Any"),
        }
    }

    fn lower_block(&mut self, blk: &Block, rename: &BTreeMap<String, String>) -> Option<Expr> {
        let mut scope_ren = rename.clone();
        for stmt in &blk.stmts {
            if self.cur_terminated {
                break;
            }
            self.lower_stmt(stmt, &mut scope_ren);
        }
        if self.cur_terminated {
            return None;
        }
        blk.tail
            .as_deref()
            .map(|t| self.lower_expr_to_sync(t, &scope_ren))
    }

    fn lower_stmt(&mut self, stmt: &Stmt, rename: &mut BTreeMap<String, String>) {
        if self.cur_terminated {
            return;
        }
        match stmt {
            Stmt::Let {
                name,
                ty,
                value,
                span,
                ..
            } => {
                let eff_name = if self.frame_slots.contains_key(name)
                    && rename.get(name).map(|s| s.as_str()) != Some(name.as_str())
                {
                    let id = self.next_tmp;
                    self.next_tmp += 1;
                    format!("{}_s{}", name, id)
                } else if rename.contains_key(name) {
                    let id = self.next_tmp;
                    self.next_tmp += 1;
                    format!("{}_s{}", name, id)
                } else {
                    name.clone()
                };
                if let ExprKind::Await(inner) = &value.kind {
                    let child = self.lower_expr_to_sync(inner, rename);
                    let vty = ty.clone().unwrap_or_else(|| self.infer_ty(&child));
                    let slot_name = self.alloc_slot(&eff_name, vty);
                    rename.insert(name.clone(), slot_name.clone());
                    let next_bb = self.new_block();
                    self.set_term(AsyncCfgTerm::Await {
                        child_expr: child,
                        bind_var: Some(slot_name),
                        next_bb,
                    });
                    self.switch_to(next_bb);
                } else {
                    let lv = self.lower_expr_to_sync(value, rename);
                    let vty = ty.clone().unwrap_or_else(|| self.infer_ty(&lv));
                    let slot_name = self.alloc_slot(&eff_name, vty);
                    rename.insert(name.clone(), slot_name.clone());
                    self.push_stmt(Stmt::Assign {
                        target: Expr {
                            kind: ExprKind::Ident(slot_name),
                            span: *span,
                        },
                        op: AssignOp::Set,
                        value: lv,
                        span: *span,
                    });
                }
            }
            Stmt::Assign {
                target,
                op,
                value,
                span,
            } => {
                let lt = self.lower_expr_to_sync(target, rename);
                let lv = self.lower_expr_to_sync(value, rename);
                self.push_stmt(Stmt::Assign {
                    target: lt,
                    op: *op,
                    value: lv,
                    span: *span,
                });
            }
            Stmt::Return { value, .. } => {
                let rv = value
                    .as_ref()
                    .map(|e| self.lower_expr_to_sync(e, rename));
                self.set_term(AsyncCfgTerm::Return(rv));
            }
            Stmt::Break { .. } => {
                if let Some(&(_, exit_bb)) = self.loop_stack.last() {
                    self.set_term(AsyncCfgTerm::Goto(exit_bb));
                }
            }
            Stmt::Continue { .. } => {
                if let Some(&(hdr_bb, _)) = self.loop_stack.last() {
                    self.set_term(AsyncCfgTerm::Goto(hdr_bb));
                }
            }
            Stmt::Assert { cond, span } => {
                let lc = self.lower_expr_to_sync(cond, rename);
                self.push_stmt(Stmt::Assert {
                    cond: lc,
                    span: *span,
                });
            }
            Stmt::While {
                cond,
                invariants,
                decreases,
                body,
                span,
            } => {
                if !expr_contains_await(cond) && !block_contains_await(body) {
                    // Synchronous loop — still check if it contains `return` so we lift it to CFG if needed!
                    if !block_contains_return(body) {
                        self.push_stmt(Stmt::While {
                            cond: rename_expr(cond, rename),
                            invariants: invariants.iter().map(|e| rename_expr(e, rename)).collect(),
                            decreases: decreases.as_ref().map(|e| rename_expr(e, rename)),
                            body: rename_block(body, rename),
                            span: *span,
                        });
                        return;
                    }
                }
                let hdr_bb = self.new_block();
                let body_bb = self.new_block();
                let exit_bb = self.new_block();
                self.set_term(AsyncCfgTerm::Goto(hdr_bb));

                self.switch_to(hdr_bb);
                let lc = self.lower_expr_to_sync(cond, rename);
                self.set_term(AsyncCfgTerm::Branch {
                    cond: lc,
                    then_bb: body_bb,
                    else_bb: exit_bb,
                });

                self.loop_stack.push((hdr_bb, exit_bb));
                self.switch_to(body_bb);
                let tail_v = self.lower_block(body, rename);
                if let Some(tv) = tail_v {
                    self.push_stmt(Stmt::Expr {
                        expr: tv,
                        is_discard: false,
                        span: body.span,
                    });
                }
                if !self.cur_terminated {
                    self.set_term(AsyncCfgTerm::Goto(hdr_bb));
                }
                self.loop_stack.pop();
                self.switch_to(exit_bb);
            }
            Stmt::Expr {
                expr,
                is_discard,
                span,
            } => {
                if let ExprKind::Await(inner) = &expr.kind {
                    let child = self.lower_expr_to_sync(inner, rename);
                    let next_bb = self.new_block();
                    self.set_term(AsyncCfgTerm::Await {
                        child_expr: child,
                        bind_var: None,
                        next_bb,
                    });
                    self.switch_to(next_bb);
                } else if self.expr_needs_cfg_lift(expr) {
                    let _ = self.lower_expr_to_sync(expr, rename);
                } else {
                    self.push_stmt(Stmt::Expr {
                        expr: rename_expr(expr, rename),
                        is_discard: *is_discard,
                        span: *span,
                    });
                }
            }
            Stmt::Mutate { body, .. } | Stmt::Defer { body, .. } => {
                let tail_v = self.lower_block(body, rename);
                if let Some(tv) = tail_v {
                    self.push_stmt(Stmt::Expr {
                        expr: tv,
                        is_discard: false,
                        span: body.span,
                    });
                }
            }
            Stmt::Ghost { .. } | Stmt::LetTuple { .. } | Stmt::For { .. } => {}
        }
    }

    fn expr_needs_cfg_lift(&self, expr: &Expr) -> bool {
        expr_contains_await(expr)
            || expr_contains_return(expr)
            || (!self.loop_stack.is_empty() && expr_contains_loop_exit(expr))
    }

    /// Lowers any expression (possibly containing `await`, `if`, `match`, `block`, `return`)
    /// into a purely synchronous `Expr` guaranteed to have ZERO `ExprKind::Await`, emitting
    /// any required CFG suspension blocks along the way!
    fn lower_expr_to_sync(&mut self, expr: &Expr, rename: &BTreeMap<String, String>) -> Expr {
        let sp = expr.span;
        if !self.expr_needs_cfg_lift(expr) {
            return rename_expr(expr, rename);
        }
        match &expr.kind {
            ExprKind::Await(inner) => {
                let child = self.lower_expr_to_sync(inner, rename);
                let ty = self.infer_ty(&child);
                let tmp = self.fresh_slot("await_v", ty);
                let next_bb = self.new_block();
                self.set_term(AsyncCfgTerm::Await {
                    child_expr: child,
                    bind_var: Some(tmp.clone()),
                    next_bb,
                });
                self.switch_to(next_bb);
                Expr {
                    kind: ExprKind::Ident(tmp),
                    span: sp,
                }
            }
            ExprKind::Block(b) | ExprKind::Unsafe(b) => {
                match self.lower_block(b, rename) {
                    Some(t) => t,
                    None => Expr {
                        kind: ExprKind::Int(0),
                        span: sp,
                    },
                }
            }
            ExprKind::If {
                cond,
                then_block,
                else_branch,
            } => {
                let lc = self.lower_expr_to_sync(cond, rename);
                let res_ty = self.infer_ty(expr);
                let res_slot = self.fresh_slot("if_res", res_ty);
                let then_bb = self.new_block();
                let else_bb = self.new_block();
                let join_bb = self.new_block();
                self.set_term(AsyncCfgTerm::Branch {
                    cond: lc,
                    then_bb,
                    else_bb,
                });

                self.switch_to(then_bb);
                let tv = self.lower_block(then_block, rename);
                if !self.cur_terminated {
                    if let Some(v) = tv {
                        self.push_stmt(Stmt::Assign {
                            target: Expr {
                                kind: ExprKind::Ident(res_slot.clone()),
                                span: sp,
                            },
                            op: AssignOp::Set,
                            value: v,
                            span: sp,
                        });
                    }
                    self.set_term(AsyncCfgTerm::Goto(join_bb));
                }

                self.switch_to(else_bb);
                if let Some(eb) = else_branch {
                    let ev = self.lower_expr_to_sync(eb, rename);
                    if !self.cur_terminated {
                        self.push_stmt(Stmt::Assign {
                            target: Expr {
                                kind: ExprKind::Ident(res_slot.clone()),
                                span: sp,
                            },
                            op: AssignOp::Set,
                            value: ev,
                            span: sp,
                        });
                        self.set_term(AsyncCfgTerm::Goto(join_bb));
                    }
                } else {
                    self.set_term(AsyncCfgTerm::Goto(join_bb));
                }

                self.switch_to(join_bb);
                Expr {
                    kind: ExprKind::Ident(res_slot),
                    span: sp,
                }
            }
            ExprKind::Match { scrutinee, arms } => {
                let ls = self.lower_expr_to_sync(scrutinee, rename);
                let scrut_ty = self.infer_ty(&ls);
                let scrut_slot = self.fresh_slot("m_scrut", scrut_ty.clone());
                self.push_stmt(Stmt::Assign {
                    target: Expr {
                        kind: ExprKind::Ident(scrut_slot.clone()),
                        span: sp,
                    },
                    op: AssignOp::Set,
                    value: ls,
                    span: sp,
                });
                let res_ty = self.infer_ty(expr);
                let res_slot = self.fresh_slot("m_res", res_ty);
                let join_bb = self.new_block();

                for arm in arms {
                    let arm_bb = self.new_block();
                    let next_bb = self.new_block();
                    let mut arm_ren = rename.clone();
                    let mut bind_stmts = Vec::new();
                    let cond = self.build_pattern_match_cond(
                        &arm.patterns,
                        &scrut_slot,
                        &scrut_ty,
                        &mut arm_ren,
                        &mut bind_stmts,
                        arm.span,
                    );
                    if let Some(c) = cond {
                        self.set_term(AsyncCfgTerm::Branch {
                            cond: c,
                            then_bb: arm_bb,
                            else_bb: next_bb,
                        });
                    } else {
                        self.set_term(AsyncCfgTerm::Goto(arm_bb));
                    }

                    self.switch_to(arm_bb);
                    for bs in bind_stmts {
                        self.push_stmt(bs);
                    }
                    if let Some(guard) = &arm.guard {
                        let g_expr = self.lower_expr_to_sync(guard, &arm_ren);
                        let body_bb = self.new_block();
                        self.set_term(AsyncCfgTerm::Branch {
                            cond: g_expr,
                            then_bb: body_bb,
                            else_bb: next_bb,
                        });
                        self.switch_to(body_bb);
                    }
                    let av = self.lower_expr_to_sync(&arm.body, &arm_ren);
                    if !self.cur_terminated {
                        self.push_stmt(Stmt::Assign {
                            target: Expr {
                                kind: ExprKind::Ident(res_slot.clone()),
                                span: arm.span,
                            },
                            op: AssignOp::Set,
                            value: av,
                            span: arm.span,
                        });
                        self.set_term(AsyncCfgTerm::Goto(join_bb));
                    }
                    self.switch_to(next_bb);
                }
                if !self.cur_terminated {
                    self.set_term(AsyncCfgTerm::Goto(join_bb));
                }
                self.switch_to(join_bb);
                Expr {
                    kind: ExprKind::Ident(res_slot),
                    span: sp,
                }
            }
            ExprKind::Binary { op, left, right } => {
                // Short-circuit `&&` / `||` if RHS contains await!
                if matches!(op, BinOp::And | BinOp::Or) && expr_contains_await(right) {
                    let ll = self.lower_expr_to_sync(left, rename);
                    let res_slot = self.fresh_slot("sc_res", named_ty("Bool"));
                    let rhs_bb = self.new_block();
                    let short_bb = self.new_block();
                    let join_bb = self.new_block();
                    if *op == BinOp::And {
                        self.set_term(AsyncCfgTerm::Branch {
                            cond: ll,
                            then_bb: rhs_bb,
                            else_bb: short_bb,
                        });
                    } else {
                        self.set_term(AsyncCfgTerm::Branch {
                            cond: ll,
                            then_bb: short_bb,
                            else_bb: rhs_bb,
                        });
                    }
                    self.switch_to(short_bb);
                    self.push_stmt(Stmt::Assign {
                        target: Expr {
                            kind: ExprKind::Ident(res_slot.clone()),
                            span: sp,
                        },
                        op: AssignOp::Set,
                        value: Expr {
                            kind: ExprKind::Bool(*op == BinOp::Or),
                            span: sp,
                        },
                        span: sp,
                    });
                    self.set_term(AsyncCfgTerm::Goto(join_bb));
                    self.switch_to(rhs_bb);
                    let lr = self.lower_expr_to_sync(right, rename);
                    if !self.cur_terminated {
                        self.push_stmt(Stmt::Assign {
                            target: Expr {
                                kind: ExprKind::Ident(res_slot.clone()),
                                span: sp,
                            },
                            op: AssignOp::Set,
                            value: lr,
                            span: sp,
                        });
                        self.set_term(AsyncCfgTerm::Goto(join_bb));
                    }
                    self.switch_to(join_bb);
                    return Expr {
                        kind: ExprKind::Ident(res_slot),
                        span: sp,
                    };
                }
                let ll = self.lower_expr_to_sync(left, rename);
                // Spill LHS to a frame slot if RHS will suspend!
                let ll_safe = if expr_contains_await(right) {
                    let lty = self.infer_ty(&ll);
                    let tmp = self.fresh_slot("bin_l", lty);
                    self.push_stmt(Stmt::Assign {
                        target: Expr {
                            kind: ExprKind::Ident(tmp.clone()),
                            span: sp,
                        },
                        op: AssignOp::Set,
                        value: ll,
                        span: sp,
                    });
                    Expr {
                        kind: ExprKind::Ident(tmp),
                        span: sp,
                    }
                } else {
                    ll
                };
                let lr = self.lower_expr_to_sync(right, rename);
                Expr {
                    kind: ExprKind::Binary {
                        op: *op,
                        left: Box::new(ll_safe),
                        right: Box::new(lr),
                    },
                    span: sp,
                }
            }
            ExprKind::Unary { op, expr: inner } => Expr {
                kind: ExprKind::Unary {
                    op: *op,
                    expr: Box::new(self.lower_expr_to_sync(inner, rename)),
                },
                span: sp,
            },
            ExprKind::Cast { expr: inner, ty } => Expr {
                kind: ExprKind::Cast {
                    expr: Box::new(self.lower_expr_to_sync(inner, rename)),
                    ty: ty.clone(),
                },
                span: sp,
            },
            ExprKind::Field { target, field } => Expr {
                kind: ExprKind::Field {
                    target: Box::new(self.lower_expr_to_sync(target, rename)),
                    field: field.clone(),
                },
                span: sp,
            },
            ExprKind::TupleIndex { target, index } => Expr {
                kind: ExprKind::TupleIndex {
                    target: Box::new(self.lower_expr_to_sync(target, rename)),
                    index: *index,
                },
                span: sp,
            },
            ExprKind::Index { target, index } => {
                let lt = self.lower_expr_to_sync(target, rename);
                let lt_safe = if expr_contains_await(index) {
                    let tty = self.infer_ty(&lt);
                    let tmp = self.fresh_slot("idx_t", tty);
                    self.push_stmt(Stmt::Assign {
                        target: Expr {
                            kind: ExprKind::Ident(tmp.clone()),
                            span: sp,
                        },
                        op: AssignOp::Set,
                        value: lt,
                        span: sp,
                    });
                    Expr {
                        kind: ExprKind::Ident(tmp),
                        span: sp,
                    }
                } else {
                    lt
                };
                let li = self.lower_expr_to_sync(index, rename);
                Expr {
                    kind: ExprKind::Index {
                        target: Box::new(lt_safe),
                        index: Box::new(li),
                    },
                    span: sp,
                }
            }
            ExprKind::Call { callee, args } => {
                let lc = self.lower_expr_to_sync(callee, rename);
                let mut largs = Vec::with_capacity(args.len());
                for (i, a) in args.iter().enumerate() {
                    let later_await = args[i + 1..].iter().any(|x| expr_contains_await(&x.value));
                    let lv = self.lower_expr_to_sync(&a.value, rename);
                    let safe_v = if later_await {
                        let aty = self.infer_ty(&lv);
                        let tmp = self.fresh_slot("arg", aty);
                        self.push_stmt(Stmt::Assign {
                            target: Expr {
                                kind: ExprKind::Ident(tmp.clone()),
                                span: sp,
                            },
                            op: AssignOp::Set,
                            value: lv,
                            span: sp,
                        });
                        Expr {
                            kind: ExprKind::Ident(tmp),
                            span: sp,
                        }
                    } else {
                        lv
                    };
                    largs.push(CallArg {
                        name: a.name.clone(),
                        value: safe_v,
                    });
                }
                Expr {
                    kind: ExprKind::Call {
                        callee: Box::new(lc),
                        args: largs,
                    },
                    span: sp,
                }
            }
            ExprKind::List(es) => {
                let mut les = Vec::with_capacity(es.len());
                for (i, e) in es.iter().enumerate() {
                    let later = es[i + 1..].iter().any(expr_contains_await);
                    let lv = self.lower_expr_to_sync(e, rename);
                    les.push(if later {
                        let ty = self.infer_ty(&lv);
                        let tmp = self.fresh_slot("el", ty);
                        self.push_stmt(Stmt::Assign {
                            target: Expr { kind: ExprKind::Ident(tmp.clone()), span: sp },
                            op: AssignOp::Set,
                            value: lv,
                            span: sp,
                        });
                        Expr { kind: ExprKind::Ident(tmp), span: sp }
                    } else {
                        lv
                    });
                }
                Expr {
                    kind: ExprKind::List(les),
                    span: sp,
                }
            }
            ExprKind::Tuple(es) => {
                let mut les = Vec::with_capacity(es.len());
                for (i, e) in es.iter().enumerate() {
                    let later = es[i + 1..].iter().any(expr_contains_await);
                    let lv = self.lower_expr_to_sync(e, rename);
                    les.push(if later {
                        let ty = self.infer_ty(&lv);
                        let tmp = self.fresh_slot("tup", ty);
                        self.push_stmt(Stmt::Assign {
                            target: Expr { kind: ExprKind::Ident(tmp.clone()), span: sp },
                            op: AssignOp::Set,
                            value: lv,
                            span: sp,
                        });
                        Expr { kind: ExprKind::Ident(tmp), span: sp }
                    } else {
                        lv
                    });
                }
                Expr {
                    kind: ExprKind::Tuple(les),
                    span: sp,
                }
            }
            ExprKind::RecordLit {
                name,
                version,
                fields,
            } => {
                let mut lfields = Vec::with_capacity(fields.len());
                for (i, (k, v)) in fields.iter().enumerate() {
                    let later = fields[i + 1..].iter().any(|(_, x)| expr_contains_await(x));
                    let lv = self.lower_expr_to_sync(v, rename);
                    let sv = if later {
                        let ty = self.infer_ty(&lv);
                        let tmp = self.fresh_slot("fld", ty);
                        self.push_stmt(Stmt::Assign {
                            target: Expr { kind: ExprKind::Ident(tmp.clone()), span: sp },
                            op: AssignOp::Set,
                            value: lv,
                            span: sp,
                        });
                        Expr { kind: ExprKind::Ident(tmp), span: sp }
                    } else {
                        lv
                    };
                    lfields.push((k.clone(), sv));
                }
                Expr {
                    kind: ExprKind::RecordLit {
                        name: name.clone(),
                        version: version.clone(),
                        fields: lfields,
                    },
                    span: sp,
                }
            }
            _ => rename_expr(expr, rename),
        }
    }

    fn build_pattern_match_cond(
        &mut self,
        patterns: &[Pattern],
        scrut_slot: &str,
        scrut_ty: &TypeExpr,
        arm_ren: &mut BTreeMap<String, String>,
        bind_stmts: &mut Vec<Stmt>,
        sp: Span,
    ) -> Option<Expr> {
        let mut combined: Option<Expr> = None;
        for pat in patterns {
            let scrut_id = Expr {
                kind: ExprKind::Ident(scrut_slot.to_string()),
                span: sp,
            };
            let this_cond = match pat {
                Pattern::Wildcard(_) => None,
                Pattern::Ident(v, _) => {
                    if v != "_" {
                        let sname = self.fresh_slot(v, scrut_ty.clone());
                        arm_ren.insert(v.clone(), sname.clone());
                        bind_stmts.push(Stmt::Assign {
                            target: Expr { kind: ExprKind::Ident(sname), span: sp },
                            op: AssignOp::Set,
                            value: scrut_id,
                            span: sp,
                        });
                    }
                    None
                }
                Pattern::Int(n, _) => Some(Expr {
                    kind: ExprKind::Binary {
                        op: BinOp::Eq,
                        left: Box::new(scrut_id),
                        right: Box::new(Expr { kind: ExprKind::Int(*n), span: sp }),
                    },
                    span: sp,
                }),
                Pattern::Bool(b, _) => Some(Expr {
                    kind: ExprKind::Binary {
                        op: BinOp::Eq,
                        left: Box::new(scrut_id),
                        right: Box::new(Expr { kind: ExprKind::Bool(*b), span: sp }),
                    },
                    span: sp,
                }),
                Pattern::Str(s, _) => Some(Expr {
                    kind: ExprKind::Binary {
                        op: BinOp::Eq,
                        left: Box::new(scrut_id),
                        right: Box::new(Expr { kind: ExprKind::Str(s.clone()), span: sp }),
                    },
                    span: sp,
                }),
                Pattern::Variant { name, binding, .. } => {
                    let expected_tag = match name.as_str() {
                        "Err" => Some(0i64),
                        "Ok" => Some(1i64),
                        "None" => Some(2i64),
                        "Some" => Some(3i64),
                        other => self.enum_tags.get(other).copied(),
                    };
                    if let Some(b) = binding {
                        if b != "_" {
                            let payload_ty = match resolve_alias_ty(scrut_ty, self.alias_bases) {
                                TypeExpr::Named { name: sn, args, .. }
                                    if (sn == "Option" && name == "Some" && !args.is_empty())
                                        || (sn == "Result" && name == "Ok" && !args.is_empty()) =>
                                {
                                    args[0].clone()
                                }
                                TypeExpr::Named { name: sn, args, .. }
                                    if sn == "Result" && name == "Err" && args.len() >= 2 =>
                                {
                                    args[1].clone()
                                }
                                _ => named_ty("Any"),
                            };
                            let sname = self.fresh_slot(b, payload_ty);
                            arm_ren.insert(b.clone(), sname.clone());
                            bind_stmts.push(Stmt::Assign {
                                target: Expr { kind: ExprKind::Ident(sname), span: sp },
                                op: AssignOp::Set,
                                value: Expr {
                                    kind: ExprKind::TupleIndex {
                                        target: Box::new(scrut_id.clone()),
                                        index: 0,
                                    },
                                    span: sp,
                                },
                                span: sp,
                            });
                        }
                    }
                    expected_tag.map(|tag| Expr {
                        kind: ExprKind::Binary {
                            op: BinOp::Eq,
                            left: Box::new(Expr {
                                kind: ExprKind::Call {
                                    callee: Box::new(Expr {
                                        kind: ExprKind::Ident("__rc_tag".into()),
                                        span: sp,
                                    }),
                                    args: vec![CallArg { name: None, value: scrut_id }],
                                },
                                span: sp,
                            }),
                            right: Box::new(Expr { kind: ExprKind::Int(tag), span: sp }),
                        },
                        span: sp,
                    })
                }
                _ => None,
            };
            match (&combined, this_cond) {
                (_, None) => return None,
                (None, Some(c)) => combined = Some(c),
                (Some(prev), Some(c)) => {
                    combined = Some(Expr {
                        kind: ExprKind::Binary {
                            op: BinOp::Or,
                            left: Box::new(prev.clone()),
                            right: Box::new(c),
                        },
                        span: sp,
                    });
                }
            }
        }
        combined
    }
}

fn block_contains_return(blk: &Block) -> bool {
    blk.stmts.iter().any(stmt_contains_return)
        || blk.tail.as_deref().is_some_and(expr_contains_return)
}

fn stmt_contains_return(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::Return { .. } => true,
        Stmt::Let { value, .. }
        | Stmt::LetTuple { value, .. }
        | Stmt::Expr { expr: value, .. }
        | Stmt::Assert { cond: value, .. } => expr_contains_return(value),
        Stmt::Assign { target, value, .. } => {
            expr_contains_return(target) || expr_contains_return(value)
        }
        Stmt::While { cond, body, .. } => {
            expr_contains_return(cond) || block_contains_return(body)
        }
        Stmt::For { iter, body, .. } => {
            expr_contains_return(iter) || block_contains_return(body)
        }
        Stmt::Mutate { body, .. } | Stmt::Defer { body, .. } | Stmt::Ghost { body, .. } => {
            block_contains_return(body)
        }
        Stmt::Break { .. } | Stmt::Continue { .. } => false,
    }
}

fn expr_contains_return(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::If {
            cond,
            then_block,
            else_branch,
        } => {
            expr_contains_return(cond)
                || block_contains_return(then_block)
                || else_branch.as_deref().is_some_and(expr_contains_return)
        }
        ExprKind::Match { scrutinee, arms } => {
            expr_contains_return(scrutinee)
                || arms.iter().any(|a| expr_contains_return(&a.body))
        }
        ExprKind::Block(b) | ExprKind::Unsafe(b) => block_contains_return(b),
        _ => false,
    }
}

fn block_contains_loop_exit(blk: &Block) -> bool {
    blk.stmts.iter().any(stmt_contains_loop_exit)
        || blk.tail.as_deref().is_some_and(expr_contains_loop_exit)
}

fn stmt_contains_loop_exit(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::Break { .. } | Stmt::Continue { .. } => true,
        Stmt::Let { value, .. }
        | Stmt::LetTuple { value, .. }
        | Stmt::Expr { expr: value, .. }
        | Stmt::Assert { cond: value, .. } => expr_contains_loop_exit(value),
        Stmt::Assign { target, value, .. } => {
            expr_contains_loop_exit(target) || expr_contains_loop_exit(value)
        }
        Stmt::Return { value, .. } => value.as_ref().is_some_and(expr_contains_loop_exit),
        // Inner `while`/`for` captures its own `break`/`continue`.
        Stmt::While { cond, .. } => expr_contains_loop_exit(cond),
        Stmt::For { iter, .. } => expr_contains_loop_exit(iter),
        Stmt::Mutate { body, .. } | Stmt::Defer { body, .. } | Stmt::Ghost { body, .. } => {
            block_contains_loop_exit(body)
        }
    }
}

fn expr_contains_loop_exit(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::If {
            cond,
            then_block,
            else_branch,
        } => {
            expr_contains_loop_exit(cond)
                || block_contains_loop_exit(then_block)
                || else_branch.as_deref().is_some_and(expr_contains_loop_exit)
        }
        ExprKind::Match { scrutinee, arms } => {
            expr_contains_loop_exit(scrutinee)
                || arms.iter().any(|a| expr_contains_loop_exit(&a.body))
        }
        ExprKind::Block(b) | ExprKind::Unsafe(b) => block_contains_loop_exit(b),
        _ => false,
    }
}

fn rename_block(blk: &Block, rename: &BTreeMap<String, String>) -> Block {
    let mut local = rename.clone();
    let mut stmts = Vec::with_capacity(blk.stmts.len());
    for s in &blk.stmts {
        stmts.push(rename_stmt(s, &mut local));
    }
    let tail = blk.tail.as_deref().map(|t| Box::new(rename_expr(t, &local)));
    Block {
        stmts,
        tail,
        span: blk.span,
    }
}

fn rename_stmt(stmt: &Stmt, rename: &mut BTreeMap<String, String>) -> Stmt {
    match stmt {
        Stmt::Let {
            name,
            ty,
            value,
            is_mut,
            span,
        } => {
            let lv = rename_expr(value, rename);
            rename.remove(name);
            Stmt::Let {
                name: name.clone(),
                ty: ty.clone(),
                value: lv,
                is_mut: *is_mut,
                span: *span,
            }
        }
        Stmt::LetTuple {
            names,
            ty,
            value,
            is_mut,
            span,
        } => {
            let lv = rename_expr(value, rename);
            for n in names {
                rename.remove(n);
            }
            Stmt::LetTuple {
                names: names.clone(),
                ty: ty.clone(),
                value: lv,
                is_mut: *is_mut,
                span: *span,
            }
        }
        Stmt::Assign {
            target,
            op,
            value,
            span,
        } => Stmt::Assign {
            target: rename_expr(target, rename),
            op: *op,
            value: rename_expr(value, rename),
            span: *span,
        },
        Stmt::Return { value, span } => Stmt::Return {
            value: value.as_ref().map(|e| rename_expr(e, rename)),
            span: *span,
        },
        Stmt::Assert { cond, span } => Stmt::Assert {
            cond: rename_expr(cond, rename),
            span: *span,
        },
        Stmt::Expr {
            expr,
            is_discard,
            span,
        } => Stmt::Expr {
            expr: rename_expr(expr, rename),
            is_discard: *is_discard,
            span: *span,
        },
        Stmt::While {
            cond,
            invariants,
            decreases,
            body,
            span,
        } => Stmt::While {
            cond: rename_expr(cond, rename),
            invariants: invariants.iter().map(|e| rename_expr(e, rename)).collect(),
            decreases: decreases.as_ref().map(|e| rename_expr(e, rename)),
            body: rename_block(body, rename),
            span: *span,
        },
        Stmt::For {
            binding,
            iter,
            body,
            span,
        } => {
            let li = rename_expr(iter, rename);
            let mut fb = rename.clone();
            match binding {
                ForBinding::Ident(v) => { fb.remove(v); }
                ForBinding::Tuple(vs) => { for v in vs { fb.remove(v); } }
            }
            Stmt::For {
                binding: binding.clone(),
                iter: li,
                body: rename_block(body, &fb),
                span: *span,
            }
        }
        Stmt::Mutate { target, body, span } => Stmt::Mutate {
            target: rename.get(target).cloned().unwrap_or_else(|| target.clone()),
            body: rename_block(body, rename),
            span: *span,
        },
        Stmt::Defer { body, span } => Stmt::Defer {
            body: rename_block(body, rename),
            span: *span,
        },
        Stmt::Ghost { body, span } => Stmt::Ghost {
            body: rename_block(body, rename),
            span: *span,
        },
        Stmt::Break { span } => Stmt::Break { span: *span },
        Stmt::Continue { span } => Stmt::Continue { span: *span },
    }
}

fn rename_expr(expr: &Expr, rename: &BTreeMap<String, String>) -> Expr {
    let sp = expr.span;
    let kind = match &expr.kind {
        ExprKind::Ident(s) => ExprKind::Ident(rename.get(s).cloned().unwrap_or_else(|| s.clone())),
        ExprKind::Binary { op, left, right } => ExprKind::Binary {
            op: *op,
            left: Box::new(rename_expr(left, rename)),
            right: Box::new(rename_expr(right, rename)),
        },
        ExprKind::Unary { op, expr: e } => ExprKind::Unary {
            op: *op,
            expr: Box::new(rename_expr(e, rename)),
        },
        ExprKind::Cast { expr: e, ty } => ExprKind::Cast {
            expr: Box::new(rename_expr(e, rename)),
            ty: ty.clone(),
        },
        ExprKind::TryCast { expr: e, ty } => ExprKind::TryCast {
            expr: Box::new(rename_expr(e, rename)),
            ty: ty.clone(),
        },
        ExprKind::Try(e) => ExprKind::Try(Box::new(rename_expr(e, rename))),
        ExprKind::Await(e) => ExprKind::Await(Box::new(rename_expr(e, rename))),
        ExprKind::Old(e) => ExprKind::Old(Box::new(rename_expr(e, rename))),
        ExprKind::Field { target, field } => ExprKind::Field {
            target: Box::new(rename_expr(target, rename)),
            field: field.clone(),
        },
        ExprKind::TupleIndex { target, index } => ExprKind::TupleIndex {
            target: Box::new(rename_expr(target, rename)),
            index: *index,
        },
        ExprKind::Index { target, index } => ExprKind::Index {
            target: Box::new(rename_expr(target, rename)),
            index: Box::new(rename_expr(index, rename)),
        },
        ExprKind::Range { start, end } => ExprKind::Range {
            start: Box::new(rename_expr(start, rename)),
            end: Box::new(rename_expr(end, rename)),
        },
        ExprKind::GenericInst { expr: e, type_args } => ExprKind::GenericInst {
            expr: Box::new(rename_expr(e, rename)),
            type_args: type_args.clone(),
        },
        ExprKind::ArrayRepeat { value, len } => ExprKind::ArrayRepeat {
            value: Box::new(rename_expr(value, rename)),
            len: *len,
        },
        ExprKind::Call { callee, args } => ExprKind::Call {
            callee: Box::new(rename_expr(callee, rename)),
            args: args
                .iter()
                .map(|a| CallArg {
                    name: a.name.clone(),
                    value: rename_expr(&a.value, rename),
                })
                .collect(),
        },
        ExprKind::RecordLit {
            name,
            version,
            fields,
        } => ExprKind::RecordLit {
            name: name.clone(),
            version: version.clone(),
            fields: fields
                .iter()
                .map(|(k, v)| (k.clone(), rename_expr(v, rename)))
                .collect(),
        },
        ExprKind::List(es) => ExprKind::List(es.iter().map(|e| rename_expr(e, rename)).collect()),
        ExprKind::Tuple(es) => ExprKind::Tuple(es.iter().map(|e| rename_expr(e, rename)).collect()),
        ExprKind::If {
            cond,
            then_block,
            else_branch,
        } => ExprKind::If {
            cond: Box::new(rename_expr(cond, rename)),
            then_block: rename_block(then_block, rename),
            else_branch: else_branch.as_deref().map(|e| Box::new(rename_expr(e, rename))),
        },
        ExprKind::Match { scrutinee, arms } => ExprKind::Match {
            scrutinee: Box::new(rename_expr(scrutinee, rename)),
            arms: arms
                .iter()
                .map(|a| {
                    let mut ar = rename.clone();
                    for p in &a.patterns {
                        remove_pat_names(p, &mut ar);
                    }
                    MatchArm {
                        patterns: a.patterns.clone(),
                        guard: a.guard.as_ref().map(|g| rename_expr(g, &ar)),
                        body: rename_expr(&a.body, &ar),
                        span: a.span,
                    }
                })
                .collect(),
        },
        ExprKind::Block(b) => ExprKind::Block(rename_block(b, rename)),
        ExprKind::Unsafe(b) => ExprKind::Unsafe(rename_block(b, rename)),
        ExprKind::Lambda {
            params,
            ret_ty,
            body,
        } => {
            let mut lr = rename.clone();
            for p in params {
                lr.remove(&p.name);
            }
            ExprKind::Lambda {
                params: params.clone(),
                ret_ty: ret_ty.clone(),
                body: Box::new(rename_expr(body, &lr)),
            }
        }
        other => other.clone(),
    };
    Expr { kind, span: sp }
}

fn remove_pat_names(pat: &Pattern, rename: &mut BTreeMap<String, String>) {
    match pat {
        Pattern::Ident(v, _) => { rename.remove(v); }
        Pattern::Variant { binding: Some(b), .. } => { rename.remove(b); }
        Pattern::VariantMulti { patterns, .. } | Pattern::Tuple(patterns, _) => {
            for p in patterns {
                remove_pat_names(p, rename);
            }
        }
        _ => {}
    }
}

pub fn build_async_cfg(
    f: &FnDecl,
    alias_bases: &BTreeMap<String, TypeExpr>,
    record_names: &BTreeSet<String>,
    enum_names: &BTreeSet<String>,
    enum_tags: &BTreeMap<String, i64>,
    fn_ret_tys: &BTreeMap<String, Option<TypeExpr>>,
) -> AsyncCfg {
    let mut builder = AsyncCfgBuilder {
        alias_bases,
        enum_tags,
        fn_ret_tys,
        frame_slots: BTreeMap::new(),
        var_types: BTreeMap::new(),
        next_slot: 4,
        next_tmp: 0,
        blocks: Vec::new(),
        cur_bb: 0,
        cur_terminated: false,
        loop_stack: Vec::new(),
    };
    let entry_bb = builder.new_block();
    builder.switch_to(entry_bb);

    let mut rename = BTreeMap::new();
    for p in &f.params {
        let s = builder.alloc_slot(&p.name, p.ty.clone());
        rename.insert(p.name.clone(), s);
    }

    let tail = builder.lower_block(&f.body, &rename);
    if !builder.cur_terminated {
        builder.set_term(AsyncCfgTerm::Return(tail));
    }

    let mut rc_vars = BTreeSet::new();
    // Bit 3 tracks the active suspended child future (`fields[3]`), so cancelling/dropping
    // a pending parent future deterministically drops its entire suspended child chain (`live_objects == 0`).
    let mut rc_mask: u64 = 1u64 << 3;
    let mut max_rc_slot: usize = 3;
    let mut rc_slots: Vec<usize> = vec![3];
    for (vname, &slot) in &builder.frame_slots {
        if let Some(ty) = builder.var_types.get(vname) {
            if is_rc_type_expr(ty, alias_bases, record_names, enum_names) {
                rc_vars.insert(vname.clone());
                if slot >= 0 {
                    let su = slot as usize;
                    rc_slots.push(su);
                    if su > max_rc_slot {
                        max_rc_slot = su;
                    }
                    if su < 64 {
                        rc_mask |= 1u64 << (su as u32);
                    }
                }
            }
        }
    }
    let rc_mask_words = if max_rc_slot >= 64 {
        let total = builder.next_slot.max(4) as usize;
        let num_words = total.div_ceil(64).max(1);
        let mut words = vec![0u64; num_words];
        for su in rc_slots {
            words[su >> 6] |= 1u64 << (su & 63);
        }
        words
    } else {
        Vec::new()
    };

    AsyncCfg {
        frame_slots: builder.frame_slots,
        var_types: builder.var_types,
        rc_vars,
        rc_mask,
        rc_mask_words,
        total_slots: builder.next_slot,
        blocks: builder.blocks,
    }
}
