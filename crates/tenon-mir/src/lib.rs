//! Unified Typed SSA/CFG Middle-End IR (`tenon-mir`) shared across `tenon-verify`,
//! Cranelift JIT, LLVM AOT, and Wasm32 backends.
//!
//! Architecture & Dependency Direction:
//!   `tenon-syntax` -> `tenon-mir` -> `tenon-verify` -> `tenon-codegen` -> `tenon-cli`
//!
//! Responsibilities:
//! 1. Lowers Tenon AST into MLIR-style Typed SSA CFG basic blocks with explicit block arguments
//!    (`BasicBlock.params` + edge args on `Jump`/`Branch`) and explicit local variable slots.
//! 2. Accurately represents `if/else` value merges, short-circuit `&&`/`||`/`=>` (including RHS
//!    side effects and early `return`), and early `return` inside `let` / blocks / branches.
//! 3. Provides a strict static IR Verifier (`verify_mir_program`) enforcing SSA dominance,
//!    edge argument arity & `MirType` matching, and valid terminators.
//! 4. Provides an independent MIR Reference Evaluator (`eval_mir_fn`) for differential testing
//!    against Cranelift JIT and LLVM AOT.
//! 5. Applies optional side-table proof annotations (`MirProofHints`) and runs liveness
//!    (`run_last_use_move_pass`), constant folding, DCE, and FBIP drop-reuse pairing.

pub mod eval;
pub mod verify;

pub use eval::{MirValue, eval_mir_fn};
pub use verify::{MirVerifyError, verify_mir_fn, verify_mir_program};

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use tenon_syntax::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct MirVal(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct BlockId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum MirType {
    Int,
    Bool,
    Float,
    Text,
    Unit,
    Any,
}

impl MirType {
    pub fn compatible_with(self, other: MirType) -> bool {
        self == other || self == MirType::Any || other == MirType::Any
    }

    pub fn unify(self, other: MirType) -> MirType {
        if self == other {
            self
        } else if self == MirType::Any {
            other
        } else if other == MirType::Any {
            self
        } else {
            MirType::Any
        }
    }

    pub fn display_str(self) -> &'static str {
        match self {
            MirType::Int => "Int",
            MirType::Bool => "Bool",
            MirType::Float => "Float",
            MirType::Text => "Text",
            MirType::Unit => "Unit",
            MirType::Any => "Any",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlockParam {
    pub val: MirVal,
    pub ty: MirType,
}

/// Side-table proof annotations optionally supplied by `tenon-verify` after base MIR lowering.
/// Keeps `tenon-mir` completely independent of `tenon-verify`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MirProofHints {
    pub proved_safe_indices: BTreeSet<usize>,
    pub proved_no_overflow: BTreeSet<usize>,
    pub stack_promotable_vars: BTreeMap<String, BTreeSet<String>>,
    pub arena_verified_fns: BTreeSet<String>,
    pub fip_verified_fns: BTreeSet<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum MirInst {
    ConstInt { dst: MirVal, val: i64 },
    ConstFloat { dst: MirVal, val: f64 },
    ConstBool { dst: MirVal, val: bool },
    ConstText { dst: MirVal, val: String },
    ConstUnit { dst: MirVal },
    LoadLocal {
        dst: MirVal,
        name: String,
        ty: MirType,
        is_last_use_move: bool,
        span_start: usize,
    },
    StoreLocal { name: String, val: MirVal },
    UnaryOp { dst: MirVal, op: String, operand: MirVal, ty: MirType },
    BinOp {
        dst: MirVal,
        op: String,
        lhs: MirVal,
        rhs: MirVal,
        ty: MirType,
        proved_no_overflow: bool,
    },
    LoadIndex { dst: MirVal, target: MirVal, index: MirVal, proved_in_bounds: bool },
    StoreIndex { target: String, index: MirVal, val: MirVal, proved_in_bounds: bool },
    AllocRecord {
        dst: MirVal,
        record: String,
        fields: Vec<(String, MirVal)>,
        stack_promoted: bool,
        reuse_from: Option<String>,
    },
    FieldLoad { dst: MirVal, target: MirVal, field: String },
    Call { dst: MirVal, callee: String, args: Vec<MirVal>, ty: MirType },
    RcMove { var: String, span_start: usize },
    /// Explicit Fail-Closed placeholder emitted whenever an AST construct's exact semantics
    /// are outside the current MIR lowering subset (e.g., `match`, narrowing casts, `try`).
    /// Never folded away by DCE; causes `eval_mir_fn` to return `Err` and `verify_program_via_mir`
    /// to return `MirVerifyOutcome::Unsupported`.
    Unsupported { dst: MirVal, reason: String },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum MirTerminator {
    Jump {
        target: BlockId,
        args: Vec<MirVal>,
    },
    Branch {
        cond: MirVal,
        then_bb: BlockId,
        then_args: Vec<MirVal>,
        else_bb: BlockId,
        else_args: Vec<MirVal>,
    },
    Return(Option<MirVal>),
    Unreachable,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BasicBlock {
    pub id: BlockId,
    pub label: String,
    pub params: Vec<BlockParam>,
    pub insts: Vec<MirInst>,
    pub term: MirTerminator,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MirFunction {
    pub name: String,
    pub params: Vec<(String, String)>,
    pub param_types: Vec<MirType>,
    pub ret_ty: String,
    pub ret_mir_ty: MirType,
    pub is_arena: bool,
    pub is_fip: bool,
    pub is_no_heap_alloc: bool,
    pub is_checkfree: bool,
    pub blocks: Vec<BasicBlock>,
    pub val_types: BTreeMap<MirVal, MirType>,
    pub local_types: BTreeMap<String, MirType>,
    /// Span start offsets of identifier reads proved to be Last-Use Moves (zero `rc_inc`/`rc_dec`).
    pub last_use_move_spans: BTreeSet<usize>,
    pub stack_promoted_locals: BTreeSet<String>,
    /// FBIP drop-reuse pairs: `(block_idx, inst_idx) -> dropped_local_name` whose heap slot can be reused in-place.
    pub fbip_reuse_pairs: BTreeMap<(usize, usize), String>,
    pub folded_constants: usize,
    pub dce_removed: usize,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MirProgram {
    pub functions: Vec<MirFunction>,
}

fn resolve_mir_type(ty: &TypeExpr, aliases: &BTreeMap<String, TypeExpr>) -> MirType {
    let mut cur = ty;
    for _ in 0..16 {
        match cur {
            TypeExpr::Named { name, .. } => match name.as_str() {
                "Int" | "Int8" | "Int16" | "Int32" | "Int64" | "ISize" | "UInt8" | "UInt16"
                | "UInt32" | "UInt64" | "USize" | "Byte" | "CInt" | "CUInt" | "CSize" => {
                    return MirType::Int;
                }
                "Bool" => return MirType::Bool,
                "Float" | "Float16" | "BFloat16" | "Float32" | "Float64" => return MirType::Float,
                "Text" | "String" => return MirType::Text,
                "Unit" => return MirType::Unit,
                other => {
                    if let Some(base) = aliases.get(other) {
                        cur = base;
                    } else {
                        return MirType::Any;
                    }
                }
            },
            _ => return MirType::Any,
        }
    }
    MirType::Any
}

struct FnLowerer<'a> {
    hints: &'a MirProofHints,
    aliases: &'a BTreeMap<String, TypeExpr>,
    fn_ret_types: &'a BTreeMap<String, MirType>,
    next_val: u32,
    next_slot_id: u32,
    blocks: Vec<BasicBlock>,
    cur_bb: usize,
    cur_terminated: bool,
    val_types: BTreeMap<MirVal, MirType>,
    local_types: BTreeMap<String, MirType>,
    var_map: BTreeMap<String, String>,
    used_slots: BTreeSet<String>,
    stack_promoted: BTreeSet<String>,
    /// Variables conservatively excluded from Last-Use Move.
    non_movable: BTreeSet<String>,
    has_try_or_closure_or_loop_break: bool,
    seen_spans: BTreeMap<usize, usize>,
}

impl<'a> FnLowerer<'a> {
    fn new(
        fn_name: &str,
        hints: &'a MirProofHints,
        aliases: &'a BTreeMap<String, TypeExpr>,
        fn_ret_types: &'a BTreeMap<String, MirType>,
    ) -> Self {
        let stack_promoted = hints
            .stack_promotable_vars
            .get(fn_name)
            .cloned()
            .unwrap_or_default();
        let entry = BasicBlock {
            id: BlockId(0),
            label: "entry".into(),
            params: Vec::new(),
            insts: Vec::new(),
            term: MirTerminator::Unreachable,
        };
        Self {
            hints,
            aliases,
            fn_ret_types,
            next_val: 0,
            next_slot_id: 0,
            blocks: vec![entry],
            cur_bb: 0,
            cur_terminated: false,
            val_types: BTreeMap::new(),
            local_types: BTreeMap::new(),
            var_map: BTreeMap::new(),
            used_slots: BTreeSet::new(),
            stack_promoted,
            non_movable: BTreeSet::new(),
            has_try_or_closure_or_loop_break: false,
            seen_spans: BTreeMap::new(),
        }
    }

    fn fresh_val(&mut self, ty: MirType) -> MirVal {
        let v = MirVal(self.next_val);
        self.next_val += 1;
        self.val_types.insert(v, ty);
        v
    }

    fn val_ty(&self, v: MirVal) -> MirType {
        self.val_types.get(&v).copied().unwrap_or(MirType::Any)
    }

    fn new_block(&mut self, label: impl Into<String>) -> BlockId {
        let id = BlockId(self.blocks.len() as u32);
        self.blocks.push(BasicBlock {
            id,
            label: label.into(),
            params: Vec::new(),
            insts: Vec::new(),
            term: MirTerminator::Unreachable,
        });
        id
    }

    fn add_block_param(&mut self, bb: BlockId, ty: MirType) -> MirVal {
        let v = self.fresh_val(ty);
        self.blocks[bb.0 as usize].params.push(BlockParam { val: v, ty });
        v
    }

    fn switch_to(&mut self, bb: BlockId) {
        self.cur_bb = bb.0 as usize;
        self.cur_terminated = !matches!(self.blocks[self.cur_bb].term, MirTerminator::Unreachable);
    }

    fn emit(&mut self, inst: MirInst) {
        if !self.cur_terminated {
            self.blocks[self.cur_bb].insts.push(inst);
        }
    }

    fn set_term(&mut self, term: MirTerminator) {
        if !self.cur_terminated {
            self.blocks[self.cur_bb].term = term;
            self.cur_terminated = true;
        }
    }

    fn alloc_local_slot(&mut self, orig: &str, ty: MirType) -> String {
        let slot = if self.used_slots.insert(orig.to_string()) {
            orig.to_string()
        } else {
            loop {
                let cand = format!("{}${}", orig, self.next_slot_id);
                self.next_slot_id += 1;
                if self.used_slots.insert(cand.clone()) {
                    break cand;
                }
            }
        };
        self.var_map.insert(orig.to_string(), slot.clone());
        self.local_types.insert(slot.clone(), ty);
        slot
    }

    fn resolve_slot(&self, name: &str) -> String {
        self.var_map
            .get(name)
            .cloned()
            .unwrap_or_else(|| name.to_string())
    }

    fn record_load(&mut self, name: &str, span_start: usize) -> MirVal {
        let slot = self.resolve_slot(name);
        let ty = self.local_types.get(&slot).copied().unwrap_or(MirType::Any);
        let d = self.fresh_val(ty);
        if span_start > 0 {
            *self.seen_spans.entry(span_start).or_insert(0) += 1;
        }
        self.emit(MirInst::LoadLocal {
            dst: d,
            name: slot,
            ty,
            is_last_use_move: false,
            span_start,
        });
        d
    }

    fn emit_unit(&mut self) -> MirVal {
        let d = self.fresh_val(MirType::Unit);
        self.emit(MirInst::ConstUnit { dst: d });
        d
    }

    fn lower_block(&mut self, blk: &Block) -> Option<MirVal> {
        let saved_vars = self.var_map.clone();
        for stmt in &blk.stmts {
            if self.cur_terminated {
                break;
            }
            match stmt {
                Stmt::Let { name, ty, value, .. } => {
                    let Some(v) = self.lower_expr(value, Some(name.as_str())) else {
                        // Early `return` inside `let` RHS terminated control flow!
                        break;
                    };
                    if name != "_" {
                        let mty = ty
                            .as_ref()
                            .map(|t| resolve_mir_type(t, self.aliases))
                            .filter(|&t| t != MirType::Any)
                            .unwrap_or_else(|| self.val_ty(v));
                        let slot = self.alloc_local_slot(name, mty);
                        self.emit(MirInst::StoreLocal { name: slot, val: v });
                    }
                }
                Stmt::LetTuple { names, value, .. } => {
                    let Some(v) = self.lower_expr(value, None) else {
                        break;
                    };
                    let u = self.fresh_val(MirType::Any);
                    self.emit(MirInst::Unsupported {
                        dst: u,
                        reason: "tuple destructuring `let (..)` not lowered in MIR Milestone 1".into(),
                    });
                    let _ = v;
                    for n in names {
                        if n != "_" {
                            let slot = self.alloc_local_slot(n, MirType::Any);
                            self.emit(MirInst::StoreLocal { name: slot, val: u });
                        }
                    }
                }
                Stmt::Assign { target, op, value, span } => {
                    match &target.kind {
                        ExprKind::Ident(n) => {
                            // Evaluate RHS BEFORE loading LHS for compound assignment (`x += rhs`),
                            // matching Cranelift JIT and LLVM AOT evaluation order!
                            let Some(rhs) = self.lower_expr(value, None) else {
                                break;
                            };
                            let slot = self.resolve_slot(n);
                            let store_val = if *op != AssignOp::Set {
                                let lhs = self.record_load(n, target.span.start);
                                let bop = assign_op_name(*op);
                                let ty = self.val_ty(lhs).unify(self.val_ty(rhs));
                                let d = self.fresh_val(ty);
                                let nsw = self.hints.proved_no_overflow.contains(&span.start);
                                self.emit(MirInst::BinOp {
                                    dst: d,
                                    op: bop.to_string(),
                                    lhs,
                                    rhs,
                                    ty,
                                    proved_no_overflow: nsw,
                                });
                                d
                            } else {
                                rhs
                            };
                            self.emit(MirInst::StoreLocal { name: slot, val: store_val });
                        }
                        ExprKind::Field { target: obj, .. } => {
                            if self.lower_expr(value, None).is_none() {
                                break;
                            }
                            if self.lower_expr(obj, None).is_none() {
                                break;
                            }
                            if let ExprKind::Ident(n) = &obj.kind {
                                self.non_movable.insert(self.resolve_slot(n));
                            }
                            let u = self.fresh_val(MirType::Any);
                            self.emit(MirInst::Unsupported {
                                dst: u,
                                reason: "record field assignment not lowered in MIR Milestone 1".into(),
                            });
                        }
                        ExprKind::Index { target: arr, index } => {
                            let Some(v) = self.lower_expr(value, None) else {
                                break;
                            };
                            let Some(idx) = self.lower_expr(index, None) else {
                                break;
                            };
                            let aname = match &arr.kind {
                                ExprKind::Ident(s) => self.resolve_slot(s),
                                _ => {
                                    if self.lower_expr(arr, None).is_none() {
                                        break;
                                    }
                                    "<expr>".into()
                                }
                            };
                            if *op != AssignOp::Set {
                                let u = self.fresh_val(MirType::Any);
                                self.emit(MirInst::Unsupported {
                                    dst: u,
                                    reason: "compound index assignment not lowered in MIR Milestone 1".into(),
                                });
                            }
                            let safe = self.hints.proved_safe_indices.contains(&target.span.start);
                            self.emit(MirInst::StoreIndex {
                                target: aname,
                                index: idx,
                                val: v,
                                proved_in_bounds: safe,
                            });
                        }
                        _ => {
                            let _ = self.lower_expr(value, None);
                            if !self.cur_terminated {
                                let _ = self.lower_expr(target, None);
                                let u = self.fresh_val(MirType::Any);
                                self.emit(MirInst::Unsupported {
                                    dst: u,
                                    reason: "non-local assignment target not lowered in MIR Milestone 1".into(),
                                });
                            }
                        }
                    }
                }
                Stmt::Return { value, .. } => {
                    let rv = match value {
                        Some(e) => match self.lower_expr(e, None) {
                            Some(v) => Some(v),
                            None => {
                                // `e` itself already executed an inner `return`!
                                break;
                            }
                        },
                        None => None,
                    };
                    self.set_term(MirTerminator::Return(rv));
                    break;
                }
                Stmt::Expr { expr, .. } => {
                    if self.lower_expr(expr, None).is_none() {
                        break;
                    }
                }
                Stmt::Assert { cond, .. } => {
                    if self.lower_expr(cond, None).is_none() {
                        break;
                    }
                    let u = self.fresh_val(MirType::Any);
                    self.emit(MirInst::Unsupported {
                        dst: u,
                        reason: "runtime `assert` statement not lowered in MIR Milestone 1".into(),
                    });
                }
                Stmt::While { cond, body, .. } => {
                    let hdr = self.new_block("while_hdr");
                    let bdy = self.new_block("while_body");
                    let exit = self.new_block("while_exit");
                    self.set_term(MirTerminator::Jump { target: hdr, args: Vec::new() });
                    self.switch_to(hdr);
                    if let Some(cv) = self.lower_expr(cond, None) {
                        self.set_term(MirTerminator::Branch {
                            cond: cv,
                            then_bb: bdy,
                            then_args: Vec::new(),
                            else_bb: exit,
                            else_args: Vec::new(),
                        });
                    }
                    self.switch_to(bdy);
                    let _ = self.lower_block(body);
                    if !self.cur_terminated {
                        self.set_term(MirTerminator::Jump { target: hdr, args: Vec::new() });
                    }
                    self.switch_to(exit);
                }
                Stmt::For { binding, iter, body, .. } => {
                    if self.lower_expr(iter, None).is_none() {
                        break;
                    }
                    let hdr = self.new_block("for_hdr");
                    let bdy = self.new_block("for_body");
                    let exit = self.new_block("for_exit");
                    self.set_term(MirTerminator::Jump { target: hdr, args: Vec::new() });
                    self.switch_to(hdr);
                    let cond = self.fresh_val(MirType::Bool);
                    self.emit(MirInst::ConstBool { dst: cond, val: true });
                    self.set_term(MirTerminator::Branch {
                        cond,
                        then_bb: bdy,
                        then_args: Vec::new(),
                        else_bb: exit,
                        else_args: Vec::new(),
                    });
                    self.switch_to(bdy);
                    let for_saved = self.var_map.clone();
                    let item_v = self.fresh_val(MirType::Int);
                    self.emit(MirInst::ConstInt { dst: item_v, val: 0 });
                    match binding {
                        ForBinding::Ident(var) => {
                            if var != "_" {
                                let slot = self.alloc_local_slot(var, MirType::Int);
                                self.emit(MirInst::StoreLocal { name: slot, val: item_v });
                            }
                        }
                        ForBinding::Tuple(vars) => {
                            for v in vars {
                                if v != "_" {
                                    let slot = self.alloc_local_slot(v, MirType::Any);
                                    self.emit(MirInst::StoreLocal { name: slot, val: item_v });
                                }
                            }
                        }
                    }
                    let _ = self.lower_block(body);
                    self.var_map = for_saved;
                    if !self.cur_terminated {
                        self.set_term(MirTerminator::Jump { target: hdr, args: Vec::new() });
                    }
                    self.switch_to(exit);
                }
                Stmt::Break { .. } | Stmt::Continue { .. } => {
                    self.has_try_or_closure_or_loop_break = true;
                }
                Stmt::Mutate { target, body, .. } => {
                    self.non_movable.insert(self.resolve_slot(target));
                    let _ = self.record_load(target, 0);
                    let _ = self.lower_block(body);
                    if !self.cur_terminated {
                        let u = self.fresh_val(MirType::Any);
                        self.emit(MirInst::Unsupported {
                            dst: u,
                            reason: "`mutate` block not lowered in MIR Milestone 1".into(),
                        });
                    }
                }
                Stmt::Defer { body, .. } => {
                    collect_bound_slots_in_block(&self.var_map, body, &mut self.non_movable);
                    let _ = self.lower_block(body);
                    if !self.cur_terminated {
                        let u = self.fresh_val(MirType::Any);
                        self.emit(MirInst::Unsupported {
                            dst: u,
                            reason: "`defer` statement not lowered in MIR Milestone 1".into(),
                        });
                    }
                }
                Stmt::Ghost { .. } => {}
            }
        }
        let res = if self.cur_terminated {
            None
        } else {
            match &blk.tail {
                Some(t) => self.lower_expr(t, None),
                None => Some(self.emit_unit()),
            }
        };
        self.var_map = saved_vars;
        res
    }

    /// Lowers an expression to `Some(MirVal)` if normal control flow continues,
    /// or `None` if evaluating the expression unconditionally terminated (e.g. `return`).
    fn lower_expr(&mut self, expr: &Expr, bind_name: Option<&str>) -> Option<MirVal> {
        if self.cur_terminated {
            return None;
        }
        match &expr.kind {
            ExprKind::Int(n) => {
                let d = self.fresh_val(MirType::Int);
                self.emit(MirInst::ConstInt { dst: d, val: *n });
                Some(d)
            }
            ExprKind::Float(x) => {
                let d = self.fresh_val(MirType::Float);
                self.emit(MirInst::ConstFloat { dst: d, val: *x });
                Some(d)
            }
            ExprKind::Bool(b) => {
                let d = self.fresh_val(MirType::Bool);
                self.emit(MirInst::ConstBool { dst: d, val: *b });
                Some(d)
            }
            ExprKind::Str(s) => {
                let d = self.fresh_val(MirType::Text);
                self.emit(MirInst::ConstText { dst: d, val: s.clone() });
                Some(d)
            }
            ExprKind::Ident(name) => Some(self.record_load(name, expr.span.start)),
            ExprKind::Binary { op, left, right }
                if matches!(op, BinOp::And | BinOp::Or | BinOp::Implies) =>
            {
                // True short-circuit lowering via CFG branching + MLIR block arguments:
                // RHS is evaluated ONLY when LHS does not short-circuit!
                let lv = self.lower_expr(left, None)?;
                let rhs_bb = self.new_block(match op {
                    BinOp::And => "and_rhs",
                    BinOp::Or => "or_rhs",
                    BinOp::Implies => "imp_rhs",
                    _ => "sc_rhs",
                });
                let merge_bb = self.new_block(match op {
                    BinOp::And => "and_merge",
                    BinOp::Or => "or_merge",
                    BinOp::Implies => "imp_merge",
                    _ => "sc_merge",
                });
                let res_param = self.add_block_param(merge_bb, MirType::Bool);
                match op {
                    BinOp::And => {
                        let sc_false = self.fresh_val(MirType::Bool);
                        self.emit(MirInst::ConstBool { dst: sc_false, val: false });
                        self.set_term(MirTerminator::Branch {
                            cond: lv,
                            then_bb: rhs_bb,
                            then_args: Vec::new(),
                            else_bb: merge_bb,
                            else_args: vec![sc_false],
                        });
                    }
                    BinOp::Or => {
                        let sc_true = self.fresh_val(MirType::Bool);
                        self.emit(MirInst::ConstBool { dst: sc_true, val: true });
                        self.set_term(MirTerminator::Branch {
                            cond: lv,
                            then_bb: merge_bb,
                            then_args: vec![sc_true],
                            else_bb: rhs_bb,
                            else_args: Vec::new(),
                        });
                    }
                    BinOp::Implies => {
                        let sc_true = self.fresh_val(MirType::Bool);
                        self.emit(MirInst::ConstBool { dst: sc_true, val: true });
                        self.set_term(MirTerminator::Branch {
                            cond: lv,
                            then_bb: rhs_bb,
                            then_args: Vec::new(),
                            else_bb: merge_bb,
                            else_args: vec![sc_true],
                        });
                    }
                    _ => unreachable!(),
                }
                self.switch_to(rhs_bb);
                if let Some(rv) = self.lower_expr(right, None) {
                    self.set_term(MirTerminator::Jump {
                        target: merge_bb,
                        args: vec![rv],
                    });
                }
                // `merge_bb` is always reachable via the short-circuit edge from the LHS block!
                self.switch_to(merge_bb);
                Some(res_param)
            }
            ExprKind::Binary { op, left, right } => {
                let l = self.lower_expr(left, None)?;
                let r = self.lower_expr(right, None)?;
                let ty = match op {
                    BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                        MirType::Bool
                    }
                    BinOp::Concat => MirType::Text,
                    _ => self.val_ty(l).unify(self.val_ty(r)),
                };
                let d = self.fresh_val(ty);
                let nsw = self.hints.proved_no_overflow.contains(&expr.span.start);
                self.emit(MirInst::BinOp {
                    dst: d,
                    op: format!("{:?}", op),
                    lhs: l,
                    rhs: r,
                    ty,
                    proved_no_overflow: nsw,
                });
                Some(d)
            }
            ExprKind::Unary { op, expr: inner } => {
                let ov = self.lower_expr(inner, None)?;
                let ty = match op {
                    UnOp::Not => MirType::Bool,
                    UnOp::Neg | UnOp::BitNot => self.val_ty(ov),
                };
                let d = self.fresh_val(ty);
                self.emit(MirInst::UnaryOp {
                    dst: d,
                    op: format!("{:?}", op),
                    operand: ov,
                    ty,
                });
                Some(d)
            }
            ExprKind::Index { target, index } => {
                let t = self.lower_expr(target, None)?;
                let i = self.lower_expr(index, None)?;
                let d = self.fresh_val(MirType::Any);
                let safe = self.hints.proved_safe_indices.contains(&expr.span.start);
                self.emit(MirInst::LoadIndex {
                    dst: d,
                    target: t,
                    index: i,
                    proved_in_bounds: safe,
                });
                Some(d)
            }
            ExprKind::Field { target, field } => {
                let t = self.lower_expr(target, None)?;
                let d = self.fresh_val(MirType::Any);
                self.emit(MirInst::FieldLoad { dst: d, target: t, field: field.clone() });
                Some(d)
            }
            ExprKind::TupleIndex { target, index } => {
                let t = self.lower_expr(target, None)?;
                let d = self.fresh_val(MirType::Any);
                self.emit(MirInst::FieldLoad { dst: d, target: t, field: index.to_string() });
                Some(d)
            }
            ExprKind::RecordLit { name, fields, .. } => {
                let mut fvs = Vec::with_capacity(fields.len());
                for (fnm, fex) in fields {
                    let fv = self.lower_expr(fex, None)?;
                    fvs.push((fnm.clone(), fv));
                }
                let d = self.fresh_val(MirType::Any);
                let stk = bind_name.is_some_and(|bn| self.stack_promoted.contains(bn));
                self.emit(MirInst::AllocRecord {
                    dst: d,
                    record: name.clone(),
                    fields: fvs,
                    stack_promoted: stk,
                    reuse_from: None,
                });
                Some(d)
            }
            ExprKind::List(elems) | ExprKind::Tuple(elems) => {
                let mut avs = Vec::with_capacity(elems.len());
                for e in elems {
                    avs.push(self.lower_expr(e, None)?);
                }
                let d = self.fresh_val(MirType::Any);
                self.emit(MirInst::Call {
                    dst: d,
                    callee: "__lit".into(),
                    args: avs,
                    ty: MirType::Any,
                });
                Some(d)
            }
            ExprKind::ArrayRepeat { value, .. } => {
                let v = self.lower_expr(value, None)?;
                let d = self.fresh_val(MirType::Any);
                self.emit(MirInst::Call {
                    dst: d,
                    callee: "__arr_repeat".into(),
                    args: vec![v],
                    ty: MirType::Any,
                });
                Some(d)
            }
            ExprKind::Call { callee, args } => {
                let mut avs = Vec::with_capacity(args.len() + 1);
                let (cname, ret_ty) = match &callee.kind {
                    ExprKind::Ident(s) => (
                        s.clone(),
                        self.fn_ret_types.get(s).copied().unwrap_or(MirType::Any),
                    ),
                    ExprKind::Field { target, field } => {
                        avs.push(self.lower_expr(target, None)?);
                        (format!(".{}", field), MirType::Any)
                    }
                    _ => {
                        avs.push(self.lower_expr(callee, None)?);
                        ("<indirect>".into(), MirType::Any)
                    }
                };
                for a in args {
                    avs.push(self.lower_expr(&a.value, None)?);
                }
                let d = self.fresh_val(ret_ty);
                self.emit(MirInst::Call {
                    dst: d,
                    callee: cname,
                    args: avs,
                    ty: ret_ty,
                });
                Some(d)
            }
            ExprKind::If { cond, then_block, else_branch } => {
                let cv = self.lower_expr(cond, None)?;
                let then_bb = self.new_block("if_then");
                let else_bb = self.new_block("if_else");
                let merge_bb = self.new_block("if_merge");
                self.set_term(MirTerminator::Branch {
                    cond: cv,
                    then_bb,
                    then_args: Vec::new(),
                    else_bb,
                    else_args: Vec::new(),
                });

                // Lower `then` branch
                self.switch_to(then_bb);
                let tv = self.lower_block(then_block);
                let then_end = self.cur_bb;
                let then_reaches = !self.cur_terminated;

                // Lower `else` branch
                self.switch_to(else_bb);
                let saved_else = self.var_map.clone();
                let ev = match else_branch {
                    Some(eb) => self.lower_expr(eb, None),
                    None => Some(self.emit_unit()),
                };
                self.var_map = saved_else;
                let else_end = self.cur_bb;
                let else_reaches = !self.cur_terminated;

                // Both branches terminated (e.g. `if flag { return 10 } else { return 20 }`):
                // neither edge connects to `merge_bb`, and control flow terminates here!
                if !then_reaches && !else_reaches {
                    self.cur_terminated = true;
                    return None;
                }

                // Determine unified merge type & attach MLIR block parameter when value-producing
                let res_ty = match (then_reaches, else_reaches, tv, ev) {
                    (true, true, Some(t), Some(e)) => self.val_ty(t).unify(self.val_ty(e)),
                    (true, false, Some(t), _) => self.val_ty(t),
                    (false, true, _, Some(e)) => self.val_ty(e),
                    _ => MirType::Unit,
                };
                if res_ty == MirType::Unit {
                    if then_reaches {
                        self.blocks[then_end].term = MirTerminator::Jump {
                            target: merge_bb,
                            args: Vec::new(),
                        };
                    }
                    if else_reaches {
                        self.blocks[else_end].term = MirTerminator::Jump {
                            target: merge_bb,
                            args: Vec::new(),
                        };
                    }
                    self.switch_to(merge_bb);
                    Some(self.emit_unit())
                } else {
                    let merge_param = self.add_block_param(merge_bb, res_ty);
                    if then_reaches {
                        let t_arg = tv.unwrap_or_else(|| {
                            self.switch_to(BlockId(then_end as u32));
                            self.emit_unit()
                        });
                        self.blocks[then_end].term = MirTerminator::Jump {
                            target: merge_bb,
                            args: vec![t_arg],
                        };
                    }
                    if else_reaches {
                        let e_arg = ev.unwrap_or_else(|| {
                            self.switch_to(BlockId(else_end as u32));
                            self.emit_unit()
                        });
                        self.blocks[else_end].term = MirTerminator::Jump {
                            target: merge_bb,
                            args: vec![e_arg],
                        };
                    }
                    self.switch_to(merge_bb);
                    Some(merge_param)
                }
            }
            ExprKind::Match { scrutinee, arms } => {
                // Record active lexical slots (not raw source spellings) conservatively, and emit
                // `MirInst::Unsupported` so ALL downstream consumers (eval, verifier, last-use move,
                // FBIP reuse) fail closed instead of relying on incomplete MIR!
                let _ = self.lower_expr(scrutinee, None)?;
                for arm in arms {
                    if let Some(g) = &arm.guard {
                        collect_bound_slots_in_expr(&self.var_map, g, &mut self.non_movable);
                    }
                    collect_bound_slots_in_expr(&self.var_map, &arm.body, &mut self.non_movable);
                }
                let d = self.fresh_val(MirType::Any);
                self.emit(MirInst::Unsupported {
                    dst: d,
                    reason: "`match` pattern matching not lowered in MIR Milestone 1".into(),
                });
                Some(d)
            }
            ExprKind::Lambda { body, .. } => {
                self.has_try_or_closure_or_loop_break = true;
                collect_bound_slots_in_expr(&self.var_map, body, &mut self.non_movable);
                let d = self.fresh_val(MirType::Any);
                self.emit(MirInst::Unsupported {
                    dst: d,
                    reason: "closure/lambda not lowered in MIR Milestone 1".into(),
                });
                Some(d)
            }
            ExprKind::Range { start, end } => {
                let _ = self.lower_expr(start, None)?;
                let _ = self.lower_expr(end, None)?;
                let d = self.fresh_val(MirType::Any);
                self.emit(MirInst::Unsupported {
                    dst: d,
                    reason: "range expression not lowered in MIR Milestone 1".into(),
                });
                Some(d)
            }
            ExprKind::Try(inner) => {
                self.has_try_or_closure_or_loop_break = true;
                let _ = self.lower_expr(inner, None)?;
                let d = self.fresh_val(MirType::Any);
                self.emit(MirInst::Unsupported {
                    dst: d,
                    reason: "`?` try propagation not lowered in MIR Milestone 1".into(),
                });
                Some(d)
            }
            ExprKind::Block(b) => self.lower_block(b),
            ExprKind::Unsafe(b) | ExprKind::Comptime(b) => {
                let _ = self.lower_block(b)?;
                let d = self.fresh_val(MirType::Any);
                self.emit(MirInst::Unsupported {
                    dst: d,
                    reason: "`unsafe`/`comptime` block not lowered in MIR Milestone 1".into(),
                });
                Some(d)
            }
            ExprKind::Cast { expr: inner, ty } | ExprKind::TryCast { expr: inner, ty } => {
                let _ = self.lower_expr(inner, None)?;
                let d = self.fresh_val(MirType::Any);
                self.emit(MirInst::Unsupported {
                    dst: d,
                    reason: format!("cast to `{}` not modeled in MIR Milestone 1", ty.display_name()),
                });
                Some(d)
            }
            ExprKind::Await(inner)
            | ExprKind::GenericInst { expr: inner, .. }
            | ExprKind::Old(inner) => {
                let _ = self.lower_expr(inner, None)?;
                let d = self.fresh_val(MirType::Any);
                self.emit(MirInst::Unsupported {
                    dst: d,
                    reason: "`await`/generic-inst/`old` not modeled in MIR Milestone 1".into(),
                });
                Some(d)
            }
            ExprKind::Forall { body, .. } | ExprKind::Quantifier { body, .. } => {
                collect_bound_slots_in_expr(&self.var_map, body, &mut self.non_movable);
                let d = self.fresh_val(MirType::Any);
                self.emit(MirInst::Unsupported {
                    dst: d,
                    reason: "quantifier expression not modeled in MIR Milestone 1".into(),
                });
                Some(d)
            }
            ExprKind::ComptimeIf { cond, then_block, else_branch } => {
                let _ = self.lower_expr(cond, None);
                let _ = self.lower_block(then_block);
                if let Some(eb) = else_branch {
                    let _ = self.lower_expr(eb, None);
                }
                let d = self.fresh_val(MirType::Any);
                self.emit(MirInst::Unsupported {
                    dst: d,
                    reason: "`comptime if` not modeled in MIR Milestone 1".into(),
                });
                Some(d)
            }
            ExprKind::ComptimeFor { iter, body, .. } => {
                let _ = self.lower_expr(iter, None);
                let _ = self.lower_block(body);
                let d = self.fresh_val(MirType::Any);
                self.emit(MirInst::Unsupported {
                    dst: d,
                    reason: "`comptime for` not modeled in MIR Milestone 1".into(),
                });
                Some(d)
            }
            ExprKind::MacroCall { args, .. } => {
                for a in args {
                    let _ = self.lower_expr(a, None);
                }
                let d = self.fresh_val(MirType::Any);
                self.emit(MirInst::Unsupported {
                    dst: d,
                    reason: "macro call not modeled in MIR Milestone 1".into(),
                });
                Some(d)
            }
            ExprKind::TypeImplements { .. } | ExprKind::UnitValue { .. } => {
                let d = self.fresh_val(MirType::Any);
                self.emit(MirInst::Unsupported {
                    dst: d,
                    reason: "type-implements/unit literal not modeled in MIR Milestone 1".into(),
                });
                Some(d)
            }
        }
    }
}

fn assign_op_name(op: AssignOp) -> &'static str {
    match op {
        AssignOp::Set => "Set",
        AssignOp::AddSet => "Add",
        AssignOp::SubSet => "Sub",
        AssignOp::MulSet => "Mul",
        AssignOp::DivSet => "Div",
        AssignOp::BitAndSet => "BitAnd",
        AssignOp::BitOrSet => "BitOr",
        AssignOp::BitXorSet => "BitXor",
        AssignOp::ShlSet => "Shl",
        AssignOp::ShrSet => "Shr",
    }
}

/// Removes basic blocks unreachable from `bb0` and compacts remaining `BlockId`s.
fn prune_unreachable_blocks(blocks: Vec<BasicBlock>) -> Vec<BasicBlock> {
    let n = blocks.len();
    if n == 0 {
        return blocks;
    }
    let mut reachable = vec![false; n];
    let mut q = VecDeque::new();
    reachable[0] = true;
    q.push_back(0usize);
    while let Some(bi) = q.pop_front() {
        for (target, _) in verify::terminator_edges(&blocks[bi].term) {
            let ti = target.0 as usize;
            if ti < n && !reachable[ti] {
                reachable[ti] = true;
                q.push_back(ti);
            }
        }
    }
    let mut remap: Vec<Option<BlockId>> = vec![None; n];
    let mut next_id = 0u32;
    for (bi, &is_r) in reachable.iter().enumerate() {
        if is_r {
            remap[bi] = Some(BlockId(next_id));
            next_id += 1;
        }
    }
    let mut out = Vec::with_capacity(next_id as usize);
    for (bi, mut bb) in blocks.into_iter().enumerate() {
        let Some(new_id) = remap[bi] else {
            continue;
        };
        bb.id = new_id;
        match &mut bb.term {
            MirTerminator::Jump { target, .. } => {
                if let Some(nt) = remap.get(target.0 as usize).copied().flatten() {
                    *target = nt;
                }
            }
            MirTerminator::Branch { then_bb, else_bb, .. } => {
                if let Some(nt) = remap.get(then_bb.0 as usize).copied().flatten() {
                    *then_bb = nt;
                }
                if let Some(ne) = remap.get(else_bb.0 as usize).copied().flatten() {
                    *else_bb = ne;
                }
            }
            MirTerminator::Return(_) | MirTerminator::Unreachable => {}
        }
        out.push(bb);
    }
    out
}

/// Collects the **resolved lexical slot IDs** (via `var_map`, never raw source spellings) of all
/// outer variables referenced inside `blk`, respecting inner `let` shadowing.
fn collect_bound_slots_in_block(
    var_map: &BTreeMap<String, String>,
    blk: &Block,
    out: &mut BTreeSet<String>,
) {
    let mut scope = var_map.clone();
    for st in &blk.stmts {
        match st {
            Stmt::Let { name, value, .. } => {
                collect_bound_slots_in_expr(&scope, value, out);
                scope.remove(name);
            }
            Stmt::LetTuple { names, value, .. } => {
                collect_bound_slots_in_expr(&scope, value, out);
                for n in names {
                    scope.remove(n);
                }
            }
            Stmt::Assign { target, value, .. } => {
                collect_bound_slots_in_expr(&scope, target, out);
                collect_bound_slots_in_expr(&scope, value, out);
            }
            Stmt::Return { value: Some(v), .. } => collect_bound_slots_in_expr(&scope, v, out),
            Stmt::Expr { expr, .. } | Stmt::Assert { cond: expr, .. } => {
                collect_bound_slots_in_expr(&scope, expr, out)
            }
            Stmt::While { cond, body, .. } => {
                collect_bound_slots_in_expr(&scope, cond, out);
                collect_bound_slots_in_block(&scope, body, out);
            }
            Stmt::For { binding, iter, body, .. } => {
                collect_bound_slots_in_expr(&scope, iter, out);
                let mut inner_scope = scope.clone();
                match binding {
                    ForBinding::Ident(v) => {
                        inner_scope.remove(v);
                    }
                    ForBinding::Tuple(vs) => {
                        for v in vs {
                            inner_scope.remove(v);
                        }
                    }
                }
                collect_bound_slots_in_block(&inner_scope, body, out);
            }
            Stmt::Mutate { target, body, .. } => {
                if let Some(slot) = scope.get(target) {
                    out.insert(slot.clone());
                }
                collect_bound_slots_in_block(&scope, body, out);
            }
            Stmt::Defer { body, .. } | Stmt::Ghost { body, .. } => {
                collect_bound_slots_in_block(&scope, body, out);
            }
            Stmt::Return { value: None, .. } | Stmt::Break { .. } | Stmt::Continue { .. } => {}
        }
    }
    if let Some(t) = &blk.tail {
        collect_bound_slots_in_expr(&scope, t, out);
    }
}

fn collect_bound_slots_in_expr(
    var_map: &BTreeMap<String, String>,
    expr: &Expr,
    out: &mut BTreeSet<String>,
) {
    match &expr.kind {
        ExprKind::Ident(s) => {
            if let Some(slot) = var_map.get(s) {
                out.insert(slot.clone());
            }
        }
        ExprKind::Binary { left, right, .. } | ExprKind::Range { start: left, end: right } => {
            collect_bound_slots_in_expr(var_map, left, out);
            collect_bound_slots_in_expr(var_map, right, out);
        }
        ExprKind::Unary { expr: e, .. }
        | ExprKind::Try(e)
        | ExprKind::Await(e)
        | ExprKind::Cast { expr: e, .. }
        | ExprKind::TryCast { expr: e, .. }
        | ExprKind::GenericInst { expr: e, .. }
        | ExprKind::Old(e)
        | ExprKind::ArrayRepeat { value: e, .. }
        | ExprKind::Field { target: e, .. }
        | ExprKind::TupleIndex { target: e, .. } => collect_bound_slots_in_expr(var_map, e, out),
        ExprKind::Index { target, index } => {
            collect_bound_slots_in_expr(var_map, target, out);
            collect_bound_slots_in_expr(var_map, index, out);
        }
        ExprKind::Call { callee, args } => {
            collect_bound_slots_in_expr(var_map, callee, out);
            for a in args {
                collect_bound_slots_in_expr(var_map, &a.value, out);
            }
        }
        ExprKind::RecordLit { fields, .. } => {
            for (_, v) in fields {
                collect_bound_slots_in_expr(var_map, v, out);
            }
        }
        ExprKind::List(es) | ExprKind::Tuple(es) | ExprKind::MacroCall { args: es, .. } => {
            for e in es {
                collect_bound_slots_in_expr(var_map, e, out);
            }
        }
        ExprKind::If { cond, then_block, else_branch }
        | ExprKind::ComptimeIf { cond, then_block, else_branch } => {
            collect_bound_slots_in_expr(var_map, cond, out);
            collect_bound_slots_in_block(var_map, then_block, out);
            if let Some(eb) = else_branch {
                collect_bound_slots_in_expr(var_map, eb, out);
            }
        }
        ExprKind::ComptimeFor { binding, iter, body } => {
            collect_bound_slots_in_expr(var_map, iter, out);
            let mut inner = var_map.clone();
            inner.remove(binding);
            collect_bound_slots_in_block(&inner, body, out);
        }
        ExprKind::Match { scrutinee, arms } => {
            collect_bound_slots_in_expr(var_map, scrutinee, out);
            for a in arms {
                if let Some(g) = &a.guard {
                    collect_bound_slots_in_expr(var_map, g, out);
                }
                collect_bound_slots_in_expr(var_map, &a.body, out);
            }
        }
        ExprKind::Block(b) | ExprKind::Unsafe(b) | ExprKind::Comptime(b) => {
            collect_bound_slots_in_block(var_map, b, out)
        }
        ExprKind::Lambda { params, body, .. } => {
            let mut inner = var_map.clone();
            for p in params {
                inner.remove(&p.name);
            }
            collect_bound_slots_in_expr(&inner, body, out);
        }
        ExprKind::Forall { binders, guard, body } => {
            let mut inner = var_map.clone();
            for (b, _) in binders {
                inner.remove(b);
            }
            if let Some(g) = guard {
                collect_bound_slots_in_expr(&inner, g, out);
            }
            collect_bound_slots_in_expr(&inner, body, out);
        }
        ExprKind::Quantifier { var, lo, hi, body, .. } => {
            collect_bound_slots_in_expr(var_map, lo, out);
            collect_bound_slots_in_expr(var_map, hi, out);
            let mut inner = var_map.clone();
            inner.remove(var);
            collect_bound_slots_in_expr(&inner, body, out);
        }
        ExprKind::Int(_)
        | ExprKind::Float(_)
        | ExprKind::Bool(_)
        | ExprKind::Str(_)
        | ExprKind::TypeImplements { .. }
        | ExprKind::UnitValue { .. } => {}
    }
}

/// Returns `true` if `mf` contains any `MirInst::Unsupported` placeholder (incomplete lowering).
/// All downstream optimization passes that eliminate RC ops or reuse heap cells MUST bail out
/// conservatively when this returns `true`!
pub fn has_unsupported_inst(mf: &MirFunction) -> bool {
    mf.blocks
        .iter()
        .any(|bb| bb.insts.iter().any(|inst| matches!(inst, MirInst::Unsupported { .. })))
}

/// Lowers an AST `Program` directly into unoptimized base Typed SSA/CFG MIR (zero verifier dependency).
/// Suitable as input to `verify_mir_program`, `eval_mir_fn`, and MIR-based static verification!
pub fn lower_program_to_mir(program: &Program) -> MirProgram {
    lower_program_core(program, &MirProofHints::default(), false)
}

/// Lowers a `Program` into Typed SSA/CFG MIR with optional proof hints and runs optimization passes
/// (Last-Use Move liveness, constant folding, DCE, FBIP drop-reuse pairing).
pub fn lower_program_to_ssa_mir(program: &Program, hints: &MirProofHints) -> MirProgram {
    lower_program_core(program, hints, true)
}

fn lower_program_core(program: &Program, hints: &MirProofHints, run_opts: bool) -> MirProgram {
    let mut aliases: BTreeMap<String, TypeExpr> = BTreeMap::new();
    for item in &program.items {
        if let Item::TypeAlias(ta) = item {
            aliases.insert(ta.name.clone(), ta.base.clone());
        }
    }
    let mut fn_ret_types: BTreeMap<String, MirType> = BTreeMap::new();
    for item in &program.items {
        if let Item::Fn(f) = item {
            let rt = f
                .ret_ty
                .as_ref()
                .map(|t| resolve_mir_type(t, &aliases))
                .unwrap_or(MirType::Unit);
            fn_ret_types.insert(f.name.clone(), rt);
        }
    }

    let mut functions = Vec::new();
    for item in &program.items {
        if let Item::Fn(f) = item {
            if f.is_ghost || !f.type_params.is_empty() {
                continue;
            }
            let mut lowerer = FnLowerer::new(&f.name, hints, &aliases, &fn_ret_types);
            let mut param_types = Vec::with_capacity(f.params.len());
            for p in &f.params {
                let pty = resolve_mir_type(&p.ty, &aliases);
                param_types.push(pty);
                lowerer.alloc_local_slot(&p.name, pty);
                if p.is_inout {
                    lowerer.non_movable.insert(p.name.clone());
                }
            }
            let ret_mir_ty = f
                .ret_ty
                .as_ref()
                .map(|t| resolve_mir_type(t, &aliases))
                .unwrap_or(MirType::Unit);
            let tail = lowerer.lower_block(&f.body);
            if !lowerer.cur_terminated {
                let ret_v = if ret_mir_ty == MirType::Unit {
                    None
                } else {
                    tail
                };
                lowerer.set_term(MirTerminator::Return(ret_v));
            }
            let pruned_blocks = prune_unreachable_blocks(lowerer.blocks);
            let mut mf = MirFunction {
                name: f.name.clone(),
                params: f.params.iter().map(|p| (p.name.clone(), p.ty.display_name())).collect(),
                param_types,
                ret_ty: f.ret_ty.as_ref().map(|t| t.display_name()).unwrap_or_else(|| "Unit".into()),
                ret_mir_ty,
                is_arena: hints.arena_verified_fns.contains(&f.name),
                is_fip: hints.fip_verified_fns.contains(&f.name),
                is_no_heap_alloc: f.attrs.iter().any(|a| a.name == "no_heap_alloc"),
                is_checkfree: f.attrs.iter().any(|a| a.name == "checkfree"),
                blocks: pruned_blocks,
                val_types: lowerer.val_types,
                local_types: lowerer.local_types,
                last_use_move_spans: BTreeSet::new(),
                stack_promoted_locals: lowerer.stack_promoted,
                fbip_reuse_pairs: BTreeMap::new(),
                folded_constants: 0,
                dce_removed: 0,
            };
            if run_opts {
                if !lowerer.has_try_or_closure_or_loop_break {
                    let dup_spans: BTreeSet<usize> = lowerer
                        .seen_spans
                        .into_iter()
                        .filter(|&(_, cnt)| cnt > 1)
                        .map(|(sp, _)| sp)
                        .collect();
                    run_last_use_move_pass(&mut mf, &lowerer.non_movable, &dup_spans);
                }
                run_const_fold_pass(&mut mf);
                run_dce_pass(&mut mf);
                run_fbip_reuse_pass(&mut mf);
            }
            functions.push(mf);
        }
    }
    MirProgram { functions }
}

/// Backward liveness & Last-Use Move pass over SSA basic blocks.
/// Conservatively bails out if `mf` contains any `MirInst::Unsupported` (incomplete MIR).
pub fn run_last_use_move_pass(
    mf: &mut MirFunction,
    non_movable: &BTreeSet<String>,
    dup_spans: &BTreeSet<usize>,
) {
    let n = mf.blocks.len();
    if n == 0 || has_unsupported_inst(mf) {
        mf.last_use_move_spans.clear();
        return;
    }
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut gen_sets: Vec<BTreeSet<String>> = vec![BTreeSet::new(); n];
    let mut kill_sets: Vec<BTreeSet<String>> = vec![BTreeSet::new(); n];
    for (bi, bb) in mf.blocks.iter().enumerate() {
        for (target, _) in verify::terminator_edges(&bb.term) {
            succs[bi].push(target.0 as usize);
        }
        let mut killed = BTreeSet::new();
        for inst in &bb.insts {
            match inst {
                MirInst::LoadLocal { name, .. } => {
                    if !killed.contains(name) {
                        gen_sets[bi].insert(name.clone());
                    }
                }
                MirInst::StoreIndex { target, .. } => {
                    if !killed.contains(target) {
                        gen_sets[bi].insert(target.clone());
                    }
                }
                MirInst::StoreLocal { name, .. } => {
                    killed.insert(name.clone());
                }
                _ => {}
            }
        }
        kill_sets[bi] = killed;
    }

    let mut live_in: Vec<BTreeSet<String>> = vec![BTreeSet::new(); n];
    let mut live_out: Vec<BTreeSet<String>> = vec![BTreeSet::new(); n];
    let mut changed = true;
    while changed {
        changed = false;
        for bi in (0..n).rev() {
            let mut out = BTreeSet::new();
            for &s in &succs[bi] {
                if s < n {
                    out.extend(live_in[s].iter().cloned());
                }
            }
            let mut inn = gen_sets[bi].clone();
            for v in &out {
                if !kill_sets[bi].contains(v) {
                    inn.insert(v.clone());
                }
            }
            if out != live_out[bi] || inn != live_in[bi] {
                live_out[bi] = out;
                live_in[bi] = inn;
                changed = true;
            }
        }
    }

    let mut last_use_spans = BTreeSet::new();
    for (bi, bb) in mf.blocks.iter_mut().enumerate() {
        let mut live = live_out[bi].clone();
        for inst in bb.insts.iter_mut().rev() {
            match inst {
                MirInst::StoreLocal { name, .. } => {
                    live.remove(name);
                }
                MirInst::StoreIndex { target, .. } => {
                    live.insert(target.clone());
                }
                MirInst::LoadLocal { name, is_last_use_move, span_start, .. } => {
                    if !live.contains(name)
                        && *span_start > 0
                        && !non_movable.contains(name)
                        && !dup_spans.contains(span_start)
                    {
                        *is_last_use_move = true;
                        last_use_spans.insert(*span_start);
                    }
                    live.insert(name.clone());
                }
                _ => {}
            }
        }
    }
    mf.last_use_move_spans = last_use_spans;
}

/// SSA Constant Folding pass: folds pure integer arithmetic/comparison `BinOp`s on constant operands.
pub fn run_const_fold_pass(mf: &mut MirFunction) {
    let mut const_ints: BTreeMap<MirVal, i64> = BTreeMap::new();
    let mut folded = 0usize;
    for bb in &mut mf.blocks {
        for inst in &mut bb.insts {
            match inst {
                MirInst::ConstInt { dst, val } => {
                    const_ints.insert(*dst, *val);
                }
                MirInst::BinOp { dst, op, lhs, rhs, .. } => {
                    if let (Some(&a), Some(&b)) = (const_ints.get(lhs), const_ints.get(rhs)) {
                        let dst_v = *dst;
                        let folded_inst = match op.as_str() {
                            "Add" | "+" => a.checked_add(b).map(|v| MirInst::ConstInt { dst: dst_v, val: v }),
                            "Sub" | "-" => a.checked_sub(b).map(|v| MirInst::ConstInt { dst: dst_v, val: v }),
                            "Mul" | "*" => a.checked_mul(b).map(|v| MirInst::ConstInt { dst: dst_v, val: v }),
                            "Div" | "/" if b != 0 => a.checked_div(b).map(|v| MirInst::ConstInt { dst: dst_v, val: v }),
                            "Mod" | "%" if b != 0 => a.checked_rem(b).map(|v| MirInst::ConstInt { dst: dst_v, val: v }),
                            "Eq" | "==" => Some(MirInst::ConstBool { dst: dst_v, val: a == b }),
                            "Ne" | "!=" => Some(MirInst::ConstBool { dst: dst_v, val: a != b }),
                            "Lt" | "<" => Some(MirInst::ConstBool { dst: dst_v, val: a < b }),
                            "Le" | "<=" => Some(MirInst::ConstBool { dst: dst_v, val: a <= b }),
                            "Gt" | ">" => Some(MirInst::ConstBool { dst: dst_v, val: a > b }),
                            "Ge" | ">=" => Some(MirInst::ConstBool { dst: dst_v, val: a >= b }),
                            _ => None,
                        };
                        if let Some(new_inst) = folded_inst {
                            if let MirInst::ConstInt { val, .. } = new_inst {
                                const_ints.insert(dst_v, val);
                            }
                            *inst = new_inst;
                            folded += 1;
                        }
                    }
                }
                _ => {}
            }
        }
    }
    mf.folded_constants = folded;
}

/// SSA Dead Code Elimination pass: removes unused pure `Const*` / `UnaryOp` / `BinOp` / `FieldLoad` instructions.
pub fn run_dce_pass(mf: &mut MirFunction) {
    let mut removed = 0usize;
    loop {
        let mut used: BTreeSet<MirVal> = BTreeSet::new();
        for bb in &mf.blocks {
            for inst in &bb.insts {
                for u in verify::inst_uses(inst) {
                    used.insert(u);
                }
            }
            match &bb.term {
                MirTerminator::Jump { args, .. } => {
                    for a in args {
                        used.insert(*a);
                    }
                }
                MirTerminator::Branch { cond, then_args, else_args, .. } => {
                    used.insert(*cond);
                    for a in then_args.iter().chain(else_args.iter()) {
                        used.insert(*a);
                    }
                }
                MirTerminator::Return(Some(v)) => {
                    used.insert(*v);
                }
                _ => {}
            }
        }
        let mut pass_removed = 0usize;
        for bb in &mut mf.blocks {
            let before = bb.insts.len();
            bb.insts.retain(|inst| match inst {
                MirInst::ConstInt { dst, .. }
                | MirInst::ConstFloat { dst, .. }
                | MirInst::ConstBool { dst, .. }
                | MirInst::ConstText { dst, .. }
                | MirInst::ConstUnit { dst }
                | MirInst::UnaryOp { dst, .. }
                | MirInst::BinOp { dst, .. }
                | MirInst::FieldLoad { dst, .. } => used.contains(dst),
                _ => true,
            });
            pass_removed += before - bb.insts.len();
        }
        removed += pass_removed;
        if pass_removed == 0 {
            break;
        }
    }
    mf.dce_removed = removed;
}

/// FBIP (Functional But In-Place) Drop-Reuse Pairing pass.
/// Conservatively bails out if `mf` contains any `MirInst::Unsupported` (incomplete MIR).
pub fn run_fbip_reuse_pass(mf: &mut MirFunction) {
    if has_unsupported_inst(mf) {
        mf.fbip_reuse_pairs.clear();
        return;
    }
    let mut local_record_ty: BTreeMap<String, String> = BTreeMap::new();
    for (pname, pty) in &mf.params {
        local_record_ty.insert(pname.clone(), pty.clone());
    }
    let mut val_record_ty: BTreeMap<MirVal, String> = BTreeMap::new();
    for bb in &mf.blocks {
        for inst in &bb.insts {
            match inst {
                MirInst::AllocRecord { dst, record, .. } => {
                    val_record_ty.insert(*dst, record.clone());
                }
                MirInst::StoreLocal { name, val } => {
                    if let Some(rt) = val_record_ty.get(val) {
                        local_record_ty.insert(name.clone(), rt.clone());
                    }
                }
                _ => {}
            }
        }
    }
    let mut pairs = BTreeMap::new();
    for (bi, bb) in mf.blocks.iter_mut().enumerate() {
        let mut free_by_record: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for (ii, inst) in bb.insts.iter_mut().enumerate() {
            match inst {
                MirInst::LoadLocal { name, is_last_use_move: true, .. } => {
                    if let Some(rty) = local_record_ty.get(name) {
                        let q = free_by_record.entry(rty.clone()).or_default();
                        if !q.contains(name) {
                            q.push(name.clone());
                        }
                    }
                }
                MirInst::AllocRecord { record, stack_promoted: false, reuse_from, .. } => {
                    if let Some(q) = free_by_record.get_mut(record) {
                        if let Some(donor) = q.pop() {
                            *reuse_from = Some(donor.clone());
                            pairs.insert((bi, ii), donor);
                        }
                    }
                }
                _ => {}
            }
        }
    }
    mf.fbip_reuse_pairs = pairs;
}

fn fmt_edge_args(args: &[MirVal]) -> String {
    if args.is_empty() {
        String::new()
    } else {
        let s: Vec<String> = args.iter().map(|a| format!("%{}", a.0)).collect();
        format!("({})", s.join(", "))
    }
}

/// Formats a `MirProgram` into human-readable MLIR-style block-argument SSA CFG text.
pub fn format_mir(mir: &MirProgram) -> String {
    let mut out = String::from("; Tenon Unified Typed SSA/CFG MIR (tenon-mir)\n\n");
    for f in &mir.functions {
        let mut tags = Vec::new();
        if f.is_arena { tags.push("@arena"); }
        if f.is_fip { tags.push("@fip"); }
        if f.is_no_heap_alloc { tags.push("@no_heap_alloc"); }
        if f.is_checkfree { tags.push("@checkfree"); }
        let tag_str = if tags.is_empty() { String::new() } else { format!(" [{}]", tags.join(", ")) };
        let ps: Vec<String> = f.params.iter().map(|(n, t)| format!("{}: {}", n, t)).collect();
        out.push_str(&format!(
            "fn {}({}) -> {}{} ; last_use_moves={} stack_promoted={}\n",
            f.name,
            ps.join(", "),
            f.ret_ty,
            tag_str,
            f.last_use_move_spans.len(),
            f.stack_promoted_locals.len()
        ));
        for bb in &f.blocks {
            let bp_str = if bb.params.is_empty() {
                String::new()
            } else {
                let ps: Vec<String> = bb
                    .params
                    .iter()
                    .map(|p| format!("%{}: {}", p.val.0, p.ty.display_str()))
                    .collect();
                format!("({})", ps.join(", "))
            };
            out.push_str(&format!("  bb{}{} ({}):\n", bb.id.0, bp_str, bb.label));
            for inst in &bb.insts {
                match inst {
                    MirInst::ConstInt { dst, val } => out.push_str(&format!("    %{} = const.i64 {}\n", dst.0, val)),
                    MirInst::ConstFloat { dst, val } => out.push_str(&format!("    %{} = const.f64 {}\n", dst.0, val)),
                    MirInst::ConstBool { dst, val } => out.push_str(&format!("    %{} = const.bool {}\n", dst.0, val)),
                    MirInst::ConstText { dst, val } => out.push_str(&format!("    %{} = const.text {:?}\n", dst.0, val)),
                    MirInst::ConstUnit { dst } => out.push_str(&format!("    %{} = const.unit\n", dst.0)),
                    MirInst::LoadLocal { dst, name, is_last_use_move, .. } => {
                        let op = if *is_last_use_move { "move.local" } else { "load.local" };
                        out.push_str(&format!("    %{} = {} ${}\n", dst.0, op, name));
                    }
                    MirInst::StoreLocal { name, val } => out.push_str(&format!("    store.local ${} = %{}\n", name, val.0)),
                    MirInst::UnaryOp { dst, op, operand, .. } => {
                        out.push_str(&format!("    %{} = unary.{} %{}\n", dst.0, op, operand.0));
                    }
                    MirInst::BinOp { dst, op, lhs, rhs, proved_no_overflow, .. } => {
                        let fl = if *proved_no_overflow { " nsw" } else { "" };
                        out.push_str(&format!("    %{} = binop.{}{} %{}, %{}\n", dst.0, op, fl, lhs.0, rhs.0));
                    }
                    MirInst::LoadIndex { dst, target, index, proved_in_bounds } => {
                        let fl = if *proved_in_bounds { " unchecked" } else { " checked" };
                        out.push_str(&format!("    %{} = idx.load{} %{}[%{}]\n", dst.0, fl, target.0, index.0));
                    }
                    MirInst::StoreIndex { target, index, val, proved_in_bounds } => {
                        let fl = if *proved_in_bounds { " unchecked" } else { " checked" };
                        out.push_str(&format!("    idx.store{} ${}[%{}] = %{}\n", fl, target, index.0, val.0));
                    }
                    MirInst::AllocRecord { dst, record, fields, stack_promoted, reuse_from } => {
                        let loc = if *stack_promoted {
                            "stack.alloca".to_string()
                        } else if let Some(donor) = reuse_from {
                            format!("reuse.rc(${})", donor)
                        } else {
                            "heap.rc".to_string()
                        };
                        let fs: Vec<String> = fields.iter().map(|(k, v)| format!("{}=%{}", k, v.0)).collect();
                        out.push_str(&format!("    %{} = alloc.{} {} {{ {} }}\n", dst.0, loc, record, fs.join(", ")));
                    }
                    MirInst::FieldLoad { dst, target, field } => out.push_str(&format!("    %{} = field %{}.{}\n", dst.0, target.0, field)),
                    MirInst::Call { dst, callee, args, .. } => {
                        let av: Vec<String> = args.iter().map(|a| format!("%{}", a.0)).collect();
                        out.push_str(&format!("    %{} = call {}({})\n", dst.0, callee, av.join(", ")));
                    }
                    MirInst::RcMove { var, .. } => out.push_str(&format!("    rc.move ${}\n", var)),
                    MirInst::Unsupported { dst, reason } => out.push_str(&format!("    %{} = unsupported {:?}\n", dst.0, reason)),
                }
            }
            match &bb.term {
                MirTerminator::Jump { target, args } => {
                    out.push_str(&format!("    br bb{}{}\n", target.0, fmt_edge_args(args)));
                }
                MirTerminator::Branch { cond, then_bb, then_args, else_bb, else_args } => {
                    out.push_str(&format!(
                        "    br_if %{}, bb{}{}, bb{}{}\n",
                        cond.0,
                        then_bb.0,
                        fmt_edge_args(then_args),
                        else_bb.0,
                        fmt_edge_args(else_args)
                    ));
                }
                MirTerminator::Return(Some(v)) => out.push_str(&format!("    ret %{}\n", v.0)),
                MirTerminator::Return(None) => out.push_str("    ret void\n"),
                MirTerminator::Unreachable => out.push_str("    unreachable\n"),
            }
        }
        out.push('\n');
    }
    out
}

/// Extracts per-function Last-Use Move span map for downstream backends.
pub fn collect_last_use_move_spans(mir: &MirProgram) -> BTreeMap<String, BTreeSet<usize>> {
    mir.functions
        .iter()
        .map(|f| (f.name.clone(), f.last_use_move_spans.clone()))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mir_if_block_args_short_circuit_and_early_return_verify_and_eval() {
        let src = r#"
pub fn choose(flag Bool) Int {
    if flag { 10 } else { 20 }
}

pub fn single_ret(flag Bool) Int {
    let v = if flag { return 100 } else { 25 }
    v + 1
}

pub fn both_ret(flag Bool) Int {
    if flag { return 10 } else { return 20 }
}

pub fn short_circuit_and(flag Bool) Int {
    var x = 1
    let ok = flag && { x = 7; true }
    if ok { x * 10 + 1 } else { x * 10 }
}

pub fn short_circuit_or_ret(flag Bool) Int {
    var x = 2
    let ok = flag || { x = 9; return 55; false }
    if ok { x } else { -1 }
}

pub fn let_early_ret() Int {
    let a = { return 5; 1 }
    a + 1
}
"#;
        let prog = tenon_syntax::parse(src).unwrap();
        let mir = lower_program_to_mir(&prog);
        verify_mir_program(&mir).expect("lowered MIR must pass static verifier");
        let txt = format_mir(&mir);
        assert!(txt.contains("if_merge"), "expected block-param merge in:\n{}", txt);

        assert_eq!(eval_mir_fn(&mir, "choose", &[MirValue::Bool(true)]).unwrap(), MirValue::Int(10));
        assert_eq!(eval_mir_fn(&mir, "choose", &[MirValue::Bool(false)]).unwrap(), MirValue::Int(20));
        assert_eq!(eval_mir_fn(&mir, "single_ret", &[MirValue::Bool(true)]).unwrap(), MirValue::Int(100));
        assert_eq!(eval_mir_fn(&mir, "single_ret", &[MirValue::Bool(false)]).unwrap(), MirValue::Int(26));
        assert_eq!(eval_mir_fn(&mir, "both_ret", &[MirValue::Bool(true)]).unwrap(), MirValue::Int(10));
        assert_eq!(eval_mir_fn(&mir, "both_ret", &[MirValue::Bool(false)]).unwrap(), MirValue::Int(20));
        assert_eq!(eval_mir_fn(&mir, "short_circuit_and", &[MirValue::Bool(false)]).unwrap(), MirValue::Int(10));
        assert_eq!(eval_mir_fn(&mir, "short_circuit_and", &[MirValue::Bool(true)]).unwrap(), MirValue::Int(71));
        assert_eq!(eval_mir_fn(&mir, "short_circuit_or_ret", &[MirValue::Bool(true)]).unwrap(), MirValue::Int(2));
        assert_eq!(eval_mir_fn(&mir, "short_circuit_or_ret", &[MirValue::Bool(false)]).unwrap(), MirValue::Int(55));
        assert_eq!(eval_mir_fn(&mir, "let_early_ret", &[]).unwrap(), MirValue::Int(5));
    }

    #[test]
    fn mir_verifier_rejects_block_param_type_mismatch_and_non_dominated_branch_use() {
        // 1. Edge passes Bool to Int block parameter -> must be rejected!
        let bad_type_fn = MirFunction {
            name: "bad_edge_ty".into(),
            params: vec![("flag".into(), "Bool".into())],
            param_types: vec![MirType::Bool],
            ret_ty: "Int".into(),
            ret_mir_ty: MirType::Int,
            is_arena: false,
            is_fip: false,
            is_no_heap_alloc: false,
            is_checkfree: false,
            blocks: vec![
                BasicBlock {
                    id: BlockId(0),
                    label: "entry".into(),
                    params: vec![],
                    insts: vec![MirInst::LoadLocal {
                        dst: MirVal(0),
                        name: "flag".into(),
                        ty: MirType::Bool,
                        is_last_use_move: false,
                        span_start: 0,
                    }],
                    term: MirTerminator::Branch {
                        cond: MirVal(0),
                        then_bb: BlockId(1),
                        then_args: vec![],
                        else_bb: BlockId(2),
                        else_args: vec![],
                    },
                },
                BasicBlock {
                    id: BlockId(1),
                    label: "then".into(),
                    params: vec![],
                    insts: vec![MirInst::ConstInt { dst: MirVal(1), val: 10 }],
                    term: MirTerminator::Jump { target: BlockId(3), args: vec![MirVal(1)] },
                },
                BasicBlock {
                    id: BlockId(2),
                    label: "else".into(),
                    params: vec![],
                    insts: vec![MirInst::ConstBool { dst: MirVal(2), val: false }],
                    term: MirTerminator::Jump { target: BlockId(3), args: vec![MirVal(2)] },
                },
                BasicBlock {
                    id: BlockId(3),
                    label: "merge".into(),
                    params: vec![BlockParam { val: MirVal(3), ty: MirType::Int }],
                    insts: vec![],
                    term: MirTerminator::Return(Some(MirVal(3))),
                },
            ],
            val_types: BTreeMap::new(),
            local_types: BTreeMap::new(),
            last_use_move_spans: BTreeSet::new(),
            stack_promoted_locals: BTreeSet::new(),
            fbip_reuse_pairs: BTreeMap::new(),
            folded_constants: 0,
            dce_removed: 0,
        };
        let err1 = verify_mir_fn(&bad_type_fn).expect_err("expected type mismatch rejection");
        assert!(
            err1.iter().any(|e| e.message.contains("mismatches block param")),
            "unexpected error: {:?}",
            err1
        );

        // 2. Value %1 defined ONLY in `then` (bb1) is used directly in `merge` (bb3) -> must be rejected!
        let bad_dom_fn = MirFunction {
            name: "bad_dominance".into(),
            params: vec![("flag".into(), "Bool".into())],
            param_types: vec![MirType::Bool],
            ret_ty: "Int".into(),
            ret_mir_ty: MirType::Int,
            is_arena: false,
            is_fip: false,
            is_no_heap_alloc: false,
            is_checkfree: false,
            blocks: vec![
                BasicBlock {
                    id: BlockId(0),
                    label: "entry".into(),
                    params: vec![],
                    insts: vec![MirInst::LoadLocal {
                        dst: MirVal(0),
                        name: "flag".into(),
                        ty: MirType::Bool,
                        is_last_use_move: false,
                        span_start: 0,
                    }],
                    term: MirTerminator::Branch {
                        cond: MirVal(0),
                        then_bb: BlockId(1),
                        then_args: vec![],
                        else_bb: BlockId(2),
                        else_args: vec![],
                    },
                },
                BasicBlock {
                    id: BlockId(1),
                    label: "then".into(),
                    params: vec![],
                    insts: vec![MirInst::ConstInt { dst: MirVal(1), val: 10 }],
                    term: MirTerminator::Jump { target: BlockId(3), args: vec![] },
                },
                BasicBlock {
                    id: BlockId(2),
                    label: "else".into(),
                    params: vec![],
                    insts: vec![MirInst::ConstInt { dst: MirVal(2), val: 20 }],
                    term: MirTerminator::Jump { target: BlockId(3), args: vec![] },
                },
                BasicBlock {
                    id: BlockId(3),
                    label: "merge".into(),
                    params: vec![],
                    insts: vec![],
                    // Buggy: directly returns %1 from bb1 without passing through a block param!
                    term: MirTerminator::Return(Some(MirVal(1))),
                },
            ],
            val_types: BTreeMap::new(),
            local_types: BTreeMap::new(),
            last_use_move_spans: BTreeSet::new(),
            stack_promoted_locals: BTreeSet::new(),
            fbip_reuse_pairs: BTreeMap::new(),
            folded_constants: 0,
            dce_removed: 0,
        };
        let err2 = verify_mir_fn(&bad_dom_fn).expect_err("expected dominance rejection");
        assert!(
            err2.iter().any(|e| e.message.contains("does not dominate")),
            "unexpected error: {:?}",
            err2
        );
    }

    #[test]
    fn mir_constant_folding_dce_and_fbip_drop_reuse() {
        let src = r#"
pub record Node {
    v Int
}

pub fn transform_node(n Node) Node {
    let k = 10 + 20 * 3
    let dead = 999 + 1
    let nv = n.v + k
    Node { v = nv }
}
"#;
        let prog = tenon_syntax::parse(src).unwrap();
        let mir = lower_program_to_ssa_mir(&prog, &MirProofHints::default());
        verify_mir_program(&mir).expect("optimized MIR must pass static verifier");
        let f = &mir.functions[0];
        assert!(f.folded_constants >= 2, "expected const folding of 20*3 and 10+60, got {}", f.folded_constants);
        assert!(f.dce_removed >= 1, "expected DCE to drop dead constants, got {}", f.dce_removed);
        assert!(!f.fbip_reuse_pairs.is_empty(), "expected FBIP drop-reuse pairing for Node");
        let txt = format_mir(&mir);
        assert!(txt.contains("reuse.rc($n)"), "expected reuse.rc($n) in MIR:\n{}", txt);
    }

    #[test]
    fn mir_unsupported_and_shadowed_match_arm_disable_last_use_move_and_fbip_reuse() {
        // Paired test: adding a `match` arm that reads shadowed inner `x` (slot `x$0`) after
        // `let y = x` MUST cancel ALL move/reuse hints (fail-closed on incomplete MIR + slot IDs),
        // whereas the exact same shadowed block without `match` still gets `move.local $x$0`.
        let src = r#"
pub record Box {
    v Int
}

pub fn shadowed_int_with_match(a Int) Int {
    let x = a
    {
        let x = a + 1
        let y = x
        match a {
            0 => x
            _ => y
        }
    }
}

pub fn shadowed_rc_with_match(flag Int) Int {
    let b = Box { v = 10 }
    {
        let b = Box { v = 20 }
        let y = b
        match flag {
            0 => b.v + y.v
            _ => y.v
        }
    }
}

pub fn shadowed_without_match(a Int) Int {
    let x = a
    {
        let x = a + 1
        let y = x
        y
    }
}
"#;
        let prog = tenon_syntax::parse(src).unwrap();
        let mir = lower_program_to_ssa_mir(&prog, &MirProofHints::default());
        verify_mir_program(&mir).expect("MIR with match Unsupported must still pass static IR verifier");
        let txt = format_mir(&mir);

        let f_int = mir.functions.iter().find(|f| f.name == "shadowed_int_with_match").unwrap();
        assert!(has_unsupported_inst(f_int));
        assert!(
            f_int.last_use_move_spans.is_empty() && f_int.fbip_reuse_pairs.is_empty(),
            "shadowed_int_with_match must NOT mark move/reuse when MIR contains Unsupported:\n{}",
            txt
        );

        let f_rc = mir.functions.iter().find(|f| f.name == "shadowed_rc_with_match").unwrap();
        assert!(has_unsupported_inst(f_rc));
        assert!(
            f_rc.last_use_move_spans.is_empty() && f_rc.fbip_reuse_pairs.is_empty(),
            "shadowed_rc_with_match must NOT mark move/reuse on RC object with match arm reading b$0:\n{}",
            txt
        );

        // Positive control: identical shadowed binding WITHOUT Unsupported still marks `move.local $x$0`
        let f_ok = mir.functions.iter().find(|f| f.name == "shadowed_without_match").unwrap();
        assert!(!has_unsupported_inst(f_ok));
        assert!(
            !f_ok.last_use_move_spans.is_empty(),
            "shadowed_without_match should still get last-use move:\n{}",
            txt
        );
    }
}
