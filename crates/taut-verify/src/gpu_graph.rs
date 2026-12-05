//! Declarative `@gpu.graph` Static Compiler Reconciler (`taut-verify`).
//!
//! Uses ZERO new keywords — analyzes ordinary `@gpu.graph` functions using Taut's
//! orthogonal core (`let` SSA def-use edges + `inout` writes + escape analysis) to:
//! 1. Build a verified compute/render pass DAG and reject cycles (`E0840`) or RAW/WAW
//!    aliasing hazards (`E0841`).
//! 2. Synthesize minimal pipeline synchronization barriers between producer/consumer nodes.
//! 3. Compute transient VRAM aliasing slots so non-escaping intermediates with disjoint
//!    lifetimes share the same VRAM allocation offset (zero wasted GPU memory).
//! 4. Detect consecutive pure elementwise `@gpu.kernel` dispatches (`a -> b`) where the
//!    intermediate is single-use and non-escaping, emitting an automatic Kernel Fusion plan!

use crate::{Diagnostic, ProofRecord, ProofTier};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use taut_syntax::*;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuGraphNode {
    pub id: usize,
    pub kernel_name: String,
    pub output_var: Option<String>,
    pub input_vars: Vec<String>,
    pub depends_on: Vec<usize>,
    pub is_elementwise: bool,
    pub barrier_before: bool,
    pub vram_slot: Option<usize>,
    pub fused_into: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuFusionPlan {
    pub fused_name: String,
    pub first_kernel: String,
    pub second_kernel: String,
    pub eliminated_buffer: String,
    #[serde(default)]
    pub chain_kernels: Vec<String>,
    #[serde(default)]
    pub eliminated_buffers: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuGraphPlan {
    pub fn_name: String,
    pub nodes: Vec<GpuGraphNode>,
    pub barriers: usize,
    pub vram_slots_used: usize,
    pub transient_buffers_aliased: usize,
    pub fusions: Vec<GpuFusionPlan>,
}

pub fn has_kernel_attr(attrs: &[Attr]) -> bool {
    attrs.iter().any(|a| a.name == "gpu.kernel")
}

pub fn has_gpu_graph_attr(attrs: &[Attr]) -> bool {
    attrs.iter().any(|a| a.name == "gpu.graph")
}

fn is_elementwise_kernel(f: &FnDecl) -> bool {
    if !has_kernel_attr(&f.attrs) {
        return false;
    }
    // Check explicit `@gpu.kernel("elementwise")` or heuristic: pure/no nested loop over K
    for a in &f.attrs {
        if a.name == "gpu.kernel" {
            for arg in &a.args {
                if matches!(&arg.value.kind, ExprKind::Str(s) | ExprKind::Ident(s) if s == "elementwise" || s == "fuse") {
                    return true;
                }
            }
        }
    }
    // Single-pass elementwise heuristic: no `while` loop inside the kernel body
    !block_has_while(&f.body)
}

fn block_has_while(blk: &Block) -> bool {
    for s in &blk.stmts {
        match s {
            Stmt::While { .. } | Stmt::For { .. } => return true,
            Stmt::Expr { expr, .. } | Stmt::Let { value: expr, .. } => {
                if expr_has_while(expr) {
                    return true;
                }
            }
            _ => {}
        }
    }
    blk.tail.as_deref().is_some_and(expr_has_while)
}

fn expr_has_while(e: &Expr) -> bool {
    match &e.kind {
        ExprKind::If { then_block, else_branch, .. } => {
            block_has_while(then_block) || else_branch.as_deref().is_some_and(expr_has_while)
        }
        ExprKind::Block(b) | ExprKind::Unsafe(b) => block_has_while(b),
        _ => false,
    }
}

fn collect_ident_refs(expr: &Expr, out: &mut Vec<String>) {
    match &expr.kind {
        ExprKind::Ident(s) => {
            if !out.contains(s) {
                out.push(s.clone());
            }
        }
        ExprKind::Field { target, .. }
        | ExprKind::TupleIndex { target, .. }
        | ExprKind::Unary { expr: target, .. }
        | ExprKind::Cast { expr: target, .. }
        | ExprKind::Try(target) => collect_ident_refs(target, out),
        ExprKind::Binary { left, right, .. } => {
            collect_ident_refs(left, out);
            collect_ident_refs(right, out);
        }
        ExprKind::Call { args, .. } => {
            for a in args {
                collect_ident_refs(&a.value, out);
            }
        }
        ExprKind::List(es) | ExprKind::Tuple(es) => {
            for e in es {
                collect_ident_refs(e, out);
            }
        }
        ExprKind::RecordLit { fields, .. } => {
            for (_, v) in fields {
                collect_ident_refs(v, out);
            }
        }
        _ => {}
    }
}

/// Analyzes a `@gpu.graph` function, verifying DAG acyclicity, RAW/WAW hazard safety,
/// synthesizing minimal barriers, aliasing transient VRAM buffers, and fusing pure elementwise chains.
pub fn analyze_gpu_graph_fn(
    f: &FnDecl,
    all_fns: &BTreeMap<String, FnDecl>,
) -> (GpuGraphPlan, Vec<Diagnostic>, Vec<ProofRecord>) {
    let mut diags = Vec::new();
    let mut proofs = Vec::new();
    let mut nodes: Vec<GpuGraphNode> = Vec::new();
    let mut producer_of: BTreeMap<String, usize> = BTreeMap::new();
    let mut last_use_of: BTreeMap<String, usize> = BTreeMap::new();
    let mut use_count_of: BTreeMap<String, usize> = BTreeMap::new();
    let mut escaping_vars: BTreeSet<String> = BTreeSet::new();

    if let Some(tail) = &f.body.tail {
        let mut refs = Vec::new();
        collect_ident_refs(tail, &mut refs);
        escaping_vars.extend(refs);
    }

    for stmt in &f.body.stmts {
        match stmt {
            Stmt::Return { value: Some(v), .. } => {
                let mut refs = Vec::new();
                collect_ident_refs(v, &mut refs);
                escaping_vars.extend(refs);
            }
            Stmt::Let { name, value, span, .. } => {
                if let ExprKind::Call { callee, args } = &value.kind {
                    if let ExprKind::Ident(kname) = &callee.kind {
                        if !all_fns.get(kname).is_some_and(|fd| has_kernel_attr(&fd.attrs)) {
                            continue;
                        }
                        let mut inputs = Vec::new();
                        for a in args {
                            collect_ident_refs(&a.value, &mut inputs);
                        }
                        // Check self-cycle (`let x = kernel(x)`) -> E0840
                        if inputs.contains(name) {
                            diags.push(Diagnostic {
                                code: "E0840".into(),
                                message: format!(
                                    "`@gpu.graph` cycle detected in `{}`: `{}` depends on itself via `{}`",
                                    f.name, name, kname
                                ),
                                span: *span,
                                notes: vec!["bind GPU passes to distinct SSA `let` variables to form a verified DAG".into()],
                                counterexample: BTreeMap::new(),
                            });
                        }
                        // Check WAW / duplicate alias hazard in arguments to an inout kernel -> E0841
                        if let Some(kdecl) = all_fns.get(kname) {
                            let mut written: BTreeSet<String> = BTreeSet::new();
                            let mut read: BTreeSet<String> = BTreeSet::new();
                            for (idx, a) in args.iter().enumerate() {
                                if let ExprKind::Ident(v) = &a.value.kind {
                                    if kdecl.params.get(idx).is_some_and(|p| p.is_inout) {
                                        if !written.insert(v.clone()) || read.contains(v) {
                                            diags.push(Diagnostic {
                                                code: "E0841".into(),
                                                message: format!(
                                                    "`@gpu.graph` data hazard in `{}`: buffer `{}` aliases multiple arguments of `{}`",
                                                    f.name, v, kname
                                                ),
                                                span: a.value.span,
                                                notes: vec!["separate read and `inout` write buffers to eliminate GPU RAW/WAW race".into()],
                                                counterexample: BTreeMap::new(),
                                            });
                                        }
                                    } else {
                                        if written.contains(v) {
                                            diags.push(Diagnostic {
                                                code: "E0841".into(),
                                                message: format!(
                                                    "`@gpu.graph` RAW hazard in `{}`: buffer `{}` is both written (`inout`) and read in `{}`",
                                                    f.name, v, kname
                                                ),
                                                span: a.value.span,
                                                notes: vec!["GPU kernels cannot alias an `inout` output buffer with a read-only input buffer".into()],
                                                counterexample: BTreeMap::new(),
                                            });
                                        }
                                        read.insert(v.clone());
                                    }
                                }
                            }
                        }

                        let node_id = nodes.len();
                        let mut deps = Vec::new();
                        for iv in &inputs {
                            if let Some(&pid) = producer_of.get(iv) {
                                if !deps.contains(&pid) {
                                    deps.push(pid);
                                }
                            }
                            last_use_of.insert(iv.clone(), node_id);
                            *use_count_of.entry(iv.clone()).or_insert(0) += 1;
                        }
                        let is_ew = all_fns
                            .get(kname)
                            .is_some_and(is_elementwise_kernel);
                        producer_of.insert(name.clone(), node_id);
                        nodes.push(GpuGraphNode {
                            id: node_id,
                            kernel_name: kname.clone(),
                            output_var: Some(name.clone()),
                            input_vars: inputs,
                            depends_on: deps,
                            is_elementwise: is_ew,
                            barrier_before: false,
                            vram_slot: None,
                            fused_into: None,
                        });
                    }
                }
            }
            Stmt::Expr { expr, .. } => {
                if let ExprKind::Call { callee, args } = &expr.kind {
                    if let ExprKind::Ident(kname) = &callee.kind {
                        if let Some(kdecl) = all_fns.get(kname) {
                            if !has_kernel_attr(&kdecl.attrs) {
                                continue;
                            }
                            let mut inputs = Vec::new();
                            let mut written: BTreeSet<String> = BTreeSet::new();
                            let mut read: BTreeSet<String> = BTreeSet::new();
                            let mut out_var: Option<String> = None;
                            for (idx, a) in args.iter().enumerate() {
                                if let ExprKind::Ident(v) = &a.value.kind {
                                    if kdecl.params.get(idx).is_some_and(|p| p.is_inout) {
                                        if !written.insert(v.clone()) || read.contains(v) {
                                            diags.push(Diagnostic {
                                                code: "E0841".into(),
                                                message: format!(
                                                    "`@gpu.graph` data hazard in `{}`: buffer `{}` aliases multiple arguments of `{}`",
                                                    f.name, v, kname
                                                ),
                                                span: a.value.span,
                                                notes: vec!["separate read and `inout` write buffers".into()],
                                                counterexample: BTreeMap::new(),
                                            });
                                        }
                                        out_var = Some(v.clone());
                                    } else {
                                        if written.contains(v) {
                                            diags.push(Diagnostic {
                                                code: "E0841".into(),
                                                message: format!(
                                                    "`@gpu.graph` RAW hazard in `{}`: buffer `{}` is both written and read in `{}`",
                                                    f.name, v, kname
                                                ),
                                                span: a.value.span,
                                                notes: vec!["cannot read and write the same GPU buffer in one dispatch".into()],
                                                counterexample: BTreeMap::new(),
                                            });
                                        }
                                        read.insert(v.clone());
                                        inputs.push(v.clone());
                                    }
                                }
                            }
                            let node_id = nodes.len();
                            let mut deps = Vec::new();
                            for iv in &inputs {
                                if let Some(&pid) = producer_of.get(iv) {
                                    if !deps.contains(&pid) {
                                        deps.push(pid);
                                    }
                                }
                                last_use_of.insert(iv.clone(), node_id);
                                *use_count_of.entry(iv.clone()).or_insert(0) += 1;
                            }
                            if let Some(ref ov) = out_var {
                                producer_of.insert(ov.clone(), node_id);
                            }
                            nodes.push(GpuGraphNode {
                                id: node_id,
                                kernel_name: kname.clone(),
                                output_var: out_var,
                                input_vars: inputs,
                                depends_on: deps,
                                is_elementwise: is_elementwise_kernel(kdecl),
                                barrier_before: false,
                                vram_slot: None,
                                fused_into: None,
                            });
                        }
                    }
                }
            }
            _ => {}
        }
    }

    // 1. Automatic Multi-Stage Elementwise Kernel Fusion:
    // Fuses arbitrary-length chains of elementwise kernels (`k0 -> k1 -> ... -> km`) where every
    // intermediate buffer is single-use and non-escaping into ONE GPU kernel with zero intermediate VRAM!
    let mut fusions = Vec::new();
    let mut visited_in_chain = vec![false; nodes.len()];
    for i in 0..nodes.len() {
        if !nodes[i].is_elementwise || visited_in_chain[i] || nodes[i].fused_into.is_some() {
            continue;
        }
        let mut chain_ids = vec![i];
        let mut elim_bufs = Vec::new();
        let mut cur = i;
        loop {
            let Some(ref out_v) = nodes[cur].output_var.clone() else {
                break;
            };
            if escaping_vars.contains(out_v) || use_count_of.get(out_v).copied().unwrap_or(0) != 1 {
                break;
            }
            let Some(&next_id) = last_use_of.get(out_v) else {
                break;
            };
            if next_id > cur
                && next_id < nodes.len()
                && nodes[next_id].is_elementwise
                && !visited_in_chain[next_id]
                && nodes[next_id].fused_into.is_none()
            {
                elim_bufs.push(out_v.clone());
                chain_ids.push(next_id);
                cur = next_id;
            } else {
                break;
            }
        }
        if chain_ids.len() >= 2 {
            let tail_id = *chain_ids.last().unwrap();
            for &cid in &chain_ids {
                visited_in_chain[cid] = true;
            }
            for &cid in &chain_ids[..chain_ids.len() - 1] {
                nodes[cid].fused_into = Some(tail_id);
            }
            let chain_kernels: Vec<String> = chain_ids
                .iter()
                .map(|&cid| nodes[cid].kernel_name.clone())
                .collect();
            let fused_name = chain_kernels.join("__fused__");
            fusions.push(GpuFusionPlan {
                fused_name,
                first_kernel: chain_kernels[0].clone(),
                second_kernel: chain_kernels[1].clone(),
                eliminated_buffer: elim_bufs[0].clone(),
                chain_kernels,
                eliminated_buffers: elim_bufs,
            });
        }
    }

    // 2. Minimal Barrier Synthesis: insert a barrier before a node iff it depends on an unfused prior node.
    let mut barriers = 0usize;
    for i in 0..nodes.len() {
        let needs_barrier = nodes[i]
            .depends_on
            .iter()
            .any(|&d| nodes[d].fused_into != Some(i));
        if needs_barrier {
            nodes[i].barrier_before = true;
            barriers += 1;
        }
    }

    // 3. Transient VRAM Aliasing (linear-scan interval coloring over non-escaping GPU buffers):
    // Disjoint lifetimes reuse the SAME VRAM buffer slot!
    let mut slot_free_at: Vec<usize> = Vec::new();
    let mut transient_count = 0usize;
    for i in 0..nodes.len() {
        if nodes[i].fused_into.is_some() {
            continue;
        }
        let Some(ref ov) = nodes[i].output_var else {
            continue;
        };
        if escaping_vars.contains(ov) {
            continue;
        }
        let end_use = last_use_of.get(ov).copied().unwrap_or(i);
        transient_count += 1;
        if let Some(pos) = slot_free_at.iter().position(|&free_idx| free_idx <= i) {
            slot_free_at[pos] = end_use;
            nodes[i].vram_slot = Some(pos);
        } else {
            let slot = slot_free_at.len();
            slot_free_at.push(end_use);
            nodes[i].vram_slot = Some(slot);
        }
    }
    let vram_slots_used = slot_free_at.len();
    let transient_buffers_aliased = transient_count.saturating_sub(vram_slots_used);

    let plan = GpuGraphPlan {
        fn_name: f.name.clone(),
        nodes,
        barriers,
        vram_slots_used,
        transient_buffers_aliased,
        fusions,
    };

    if diags.is_empty() {
        proofs.push(ProofRecord {
            obligation: format!(
                "@gpu.graph DAG proof for `{}` ({} pass(es), {} barrier(s), {} fused, {} VRAM slot(s))",
                f.name,
                plan.nodes.len(),
                plan.barriers,
                plan.fusions.len(),
                plan.vram_slots_used
            ),
            tier: ProofTier::L0Fast,
            span: f.span,
        });
    }

    (plan, diags, proofs)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GpuCoord {
    GlobalX,
    GlobalY,
    GlobalZ,
    LocalX,
    LocalY,
    LocalZ,
    GroupX,
    GroupY,
    GroupZ,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum SymIdx {
    Const(i64),
    Coord(GpuCoord),
    Var(usize, String),
    Add(Box<SymIdx>, Box<SymIdx>),
    Sub(Box<SymIdx>, Box<SymIdx>),
    Mul(Box<SymIdx>, Box<SymIdx>),
    Div(Box<SymIdx>, Box<SymIdx>),
    Mod(Box<SymIdx>, Box<SymIdx>),
    Bit(BinOp, Box<SymIdx>, Box<SymIdx>),
    Neg(Box<SymIdx>),
    Cast(String, Box<SymIdx>),
    /// Non-algebraic expression (e.g. function call / load) retaining coordinate provenance.
    Opaque { has_global: bool, has_local: bool },
}

fn gpu_coord_of_builtin(fname: &str) -> Option<GpuCoord> {
    match fname {
        "gpu_global_id_x" => Some(GpuCoord::GlobalX),
        "gpu_global_id_y" => Some(GpuCoord::GlobalY),
        "gpu_global_id_z" => Some(GpuCoord::GlobalZ),
        "gpu_local_id_x" => Some(GpuCoord::LocalX),
        "gpu_local_id_y" => Some(GpuCoord::LocalY),
        "gpu_local_id_z" => Some(GpuCoord::LocalZ),
        "gpu_group_id_x" => Some(GpuCoord::GroupX),
        "gpu_group_id_y" => Some(GpuCoord::GroupY),
        "gpu_group_id_z" => Some(GpuCoord::GroupZ),
        "gpu_lane_id" | "gpu_simdgroup_id" => Some(GpuCoord::LocalX),
        _ => None,
    }
}

fn sym_coord_presence(idx: &SymIdx) -> (bool, bool) {
    match idx {
        SymIdx::Const(_) | SymIdx::Var(_, _) => (false, false),
        SymIdx::Coord(c) => match c {
            GpuCoord::GlobalX
            | GpuCoord::GlobalY
            | GpuCoord::GlobalZ
            | GpuCoord::GroupX
            | GpuCoord::GroupY
            | GpuCoord::GroupZ => (true, false),
            GpuCoord::LocalX | GpuCoord::LocalY | GpuCoord::LocalZ => (false, true),
        },
        SymIdx::Add(a, b)
        | SymIdx::Sub(a, b)
        | SymIdx::Mul(a, b)
        | SymIdx::Div(a, b)
        | SymIdx::Mod(a, b)
        | SymIdx::Bit(_, a, b) => {
            let (ga, la) = sym_coord_presence(a);
            let (gb, lb) = sym_coord_presence(b);
            (ga || gb, la || lb)
        }
        SymIdx::Neg(a) | SymIdx::Cast(_, a) => sym_coord_presence(a),
        SymIdx::Opaque { has_global, has_local } => (*has_global, *has_local),
    }
}

fn sym_contains_opaque_or_var(idx: &SymIdx) -> bool {
    match idx {
        SymIdx::Const(_) | SymIdx::Coord(_) => false,
        SymIdx::Var(_, _) | SymIdx::Opaque { .. } | SymIdx::Cast(_, _) => true,
        SymIdx::Add(a, b)
        | SymIdx::Sub(a, b)
        | SymIdx::Mul(a, b)
        | SymIdx::Div(a, b)
        | SymIdx::Mod(a, b)
        | SymIdx::Bit(_, a, b) => {
            sym_contains_opaque_or_var(a) || sym_contains_opaque_or_var(b)
        }
        SymIdx::Neg(a) => sym_contains_opaque_or_var(a),
    }
}

fn simplify_sym_binop(op: BinOp, l: SymIdx, r: SymIdx) -> SymIdx {
    match op {
        BinOp::Add => match (l, r) {
            (SymIdx::Const(a), SymIdx::Const(b)) => SymIdx::Const(a.wrapping_add(b)),
            (SymIdx::Const(0), x) | (x, SymIdx::Const(0)) => x,
            (a, b) => SymIdx::Add(Box::new(a), Box::new(b)),
        },
        BinOp::Sub => match (l, r) {
            (SymIdx::Const(a), SymIdx::Const(b)) => SymIdx::Const(a.wrapping_sub(b)),
            (x, SymIdx::Const(0)) => x,
            (a, b) if a == b && !sym_contains_opaque_or_var(&a) => SymIdx::Const(0),
            (a, b) => SymIdx::Sub(Box::new(a), Box::new(b)),
        },
        BinOp::Mul => match (l, r) {
            (SymIdx::Const(a), SymIdx::Const(b)) => SymIdx::Const(a.wrapping_mul(b)),
            (SymIdx::Const(0), _) | (_, SymIdx::Const(0)) => SymIdx::Const(0),
            (SymIdx::Const(1), x) | (x, SymIdx::Const(1)) => x,
            (a, b) => SymIdx::Mul(Box::new(a), Box::new(b)),
        },
        BinOp::Div => match (l, r) {
            (SymIdx::Const(a), SymIdx::Const(b)) if b != 0 => SymIdx::Const(a.wrapping_div(b)),
            (SymIdx::Const(0), _) => SymIdx::Const(0),
            (x, SymIdx::Const(1)) => x,
            (a, b) => SymIdx::Div(Box::new(a), Box::new(b)),
        },
        BinOp::Mod => match (l, r) {
            (SymIdx::Const(a), SymIdx::Const(b)) if b != 0 => SymIdx::Const(a.wrapping_rem(b)),
            (SymIdx::Const(0), _) | (_, SymIdx::Const(1)) => SymIdx::Const(0),
            (a, b) => SymIdx::Mod(Box::new(a), Box::new(b)),
        },
        BinOp::BitAnd => match (l, r) {
            (SymIdx::Const(a), SymIdx::Const(b)) => SymIdx::Const(a & b),
            (SymIdx::Const(0), _) | (_, SymIdx::Const(0)) => SymIdx::Const(0),
            (a, b) => SymIdx::Bit(BinOp::BitAnd, Box::new(a), Box::new(b)),
        },
        BinOp::BitOr => match (l, r) {
            (SymIdx::Const(a), SymIdx::Const(b)) => SymIdx::Const(a | b),
            (SymIdx::Const(0), x) | (x, SymIdx::Const(0)) => x,
            (a, b) => SymIdx::Bit(BinOp::BitOr, Box::new(a), Box::new(b)),
        },
        BinOp::BitXor => match (l, r) {
            (SymIdx::Const(a), SymIdx::Const(b)) => SymIdx::Const(a ^ b),
            (a, b) if a == b && !sym_contains_opaque_or_var(&a) => SymIdx::Const(0),
            (SymIdx::Const(0), x) | (x, SymIdx::Const(0)) => x,
            (a, b) => SymIdx::Bit(BinOp::BitXor, Box::new(a), Box::new(b)),
        },
        BinOp::Shl => match (l, r) {
            (SymIdx::Const(a), SymIdx::Const(b)) if (0..64).contains(&b) => {
                SymIdx::Const(a.wrapping_shl(b as u32))
            }
            (x, SymIdx::Const(0)) => x,
            (SymIdx::Const(0), _) => SymIdx::Const(0),
            (a, b) => SymIdx::Bit(BinOp::Shl, Box::new(a), Box::new(b)),
        },
        BinOp::Shr => match (l, r) {
            (SymIdx::Const(a), SymIdx::Const(b)) if (0..64).contains(&b) => {
                SymIdx::Const(a.wrapping_shr(b as u32))
            }
            (x, SymIdx::Const(0)) => x,
            (SymIdx::Const(0), _) => SymIdx::Const(0),
            (a, b) => SymIdx::Bit(BinOp::Shr, Box::new(a), Box::new(b)),
        },
        _ => {
            let (gl, ll) = sym_coord_presence(&l);
            let (gr, lr) = sym_coord_presence(&r);
            SymIdx::Opaque {
                has_global: gl || gr,
                has_local: ll || lr,
            }
        }
    }
}

fn assign_op_to_binop(op: AssignOp) -> BinOp {
    match op {
        AssignOp::AddSet => BinOp::Add,
        AssignOp::SubSet => BinOp::Sub,
        AssignOp::MulSet => BinOp::Mul,
        AssignOp::DivSet => BinOp::Div,
        AssignOp::BitAndSet => BinOp::BitAnd,
        AssignOp::BitOrSet => BinOp::BitOr,
        AssignOp::BitXorSet => BinOp::BitXor,
        AssignOp::ShlSet => BinOp::Shl,
        AssignOp::ShrSet => BinOp::Shr,
        AssignOp::Set => unreachable!(),
    }
}

/// Returns `true` when an index expression's core (after peeling additive/multiplicative constants)
/// is a collapsing projection (`i % k`, `i / k`, `i & mask`, `i >> k`, `i | mask`) over thread coords.
fn is_collapsing_projection(idx: &SymIdx) -> bool {
    let mut cur = idx;
    loop {
        match cur {
            SymIdx::Add(a, b) | SymIdx::Sub(a, b) | SymIdx::Mul(a, b) => {
                let (ga, la) = sym_coord_presence(a);
                let (gb, lb) = sym_coord_presence(b);
                if !ga && !la {
                    cur = b;
                } else if !gb && !lb {
                    cur = a;
                } else {
                    return false;
                }
            }
            SymIdx::Neg(inner) | SymIdx::Cast(_, inner) => cur = inner,
            SymIdx::Mod(lhs, _)
            | SymIdx::Div(lhs, _)
            | SymIdx::Bit(BinOp::BitAnd | BinOp::Shr | BinOp::BitOr, lhs, _) => {
                let (g, l) = sym_coord_presence(lhs);
                return g || l;
            }
            _ => return false,
        }
    }
}

/// Splits a symbolic index into `(base, constant_offset)` by peeling outer `+ Const` / `- Const`.
fn split_base_const_offset(idx: &SymIdx) -> (SymIdx, i64) {
    match idx {
        SymIdx::Add(a, b) => match (a.as_ref(), b.as_ref()) {
            (SymIdx::Const(c), other) | (other, SymIdx::Const(c)) => {
                let (base, off) = split_base_const_offset(other);
                (base, off.wrapping_add(*c))
            }
            _ => (idx.clone(), 0),
        },
        SymIdx::Sub(a, b) => {
            if let SymIdx::Const(c) = b.as_ref() {
                let (base, off) = split_base_const_offset(a);
                (base, off.wrapping_sub(*c))
            } else {
                (idx.clone(), 0)
            }
        }
        _ => (idx.clone(), 0),
    }
}

/// Checks whether a base index expression varies with unit stride (stride 1) in a global thread
/// coordinate, so shifting it by a nonzero constant offset `c` (e.g. `out[i]` vs `out[i + 1]`)
/// collides between adjacent threads (`t` and `t + c`).
fn is_unit_stride_global_base(idx: &SymIdx) -> bool {
    match idx {
        SymIdx::Coord(GpuCoord::GlobalX | GpuCoord::GlobalY | GpuCoord::GlobalZ) => true,
        SymIdx::Add(a, b) | SymIdx::Sub(a, b) => {
            // E.g. `row * cols + col` or `base + gid_x` — only when one additive term itself has
            // unit stride in a global coord (not `2 * pair` or `i * 2`).
            is_unit_stride_global_base(a) || is_unit_stride_global_base(b)
        }
        _ => false,
    }
}

fn is_known_safe_kernel_builtin(fname: &str) -> bool {
    matches!(
        fname,
        "gpu_global_id_x"
            | "gpu_global_id_y"
            | "gpu_global_id_z"
            | "gpu_local_id_x"
            | "gpu_local_id_y"
            | "gpu_local_id_z"
            | "gpu_group_id_x"
            | "gpu_group_id_y"
            | "gpu_group_id_z"
            | "gpu_lane_id"
            | "gpu_simdgroup_id"
            | "gpu_simd_sum"
            | "gpu_simd_max"
            | "gpu_u16_bits_to_f32"
            | "gpu_u16_bits_to_f16"
            | "gpu_u8_to_i8_f32"
            | "gpu_fma"
            | "gpu_mma_zero"
            | "gpu_mma_load_a"
            | "gpu_mma_load_b"
            | "gpu_mma_load_c"
            | "gpu_mma_mad"
            | "gpu_mma_store_sh"
            | "gpu_barrier"
            | "gpu_simd_barrier"
            | "gpu_shared_f32"
            | "gpu_shared_f16"
            | "gpu_exp"
            | "gpu_sqrt"
            | "gpu_rsqrt"
            | "gpu_cos"
            | "gpu_sin"
            | "gpu_pow"
            | "gpu_tanh"
            | "len"
            | "int_to_float"
            | "float_to_int"
            | "clz"
            | "ctz"
            | "popcnt"
            | "bswap16"
            | "bswap32"
            | "bswap64"
            | "rotl64"
            | "rotr64"
            | "wrapping_add"
            | "wrapping_sub"
            | "wrapping_mul"
            | "saturating_add"
            | "saturating_sub"
            | "float_is_nan"
            | "is_finite"
            | "float_bits"
    )
}

fn root_ident_of_lvalue(expr: &Expr) -> Option<String> {
    match &expr.kind {
        ExprKind::Ident(s) => Some(s.clone()),
        ExprKind::Field { target, .. }
        | ExprKind::Index { target, .. }
        | ExprKind::TupleIndex { target, .. } => root_ident_of_lvalue(target),
        _ => None,
    }
}

/// Collects the lexical `VarId`s of outer bindings (present in `outer_env`) that are mutated via
/// assignment inside `blk`, respecting inner `let` / `let (...)` / `for` / `match` shadowing.
fn collect_mutated_outer_var_ids_in_block(
    blk: &Block,
    outer_env: &BTreeMap<String, usize>,
    out: &mut BTreeSet<usize>,
) {
    let mut env = outer_env.clone();
    for stmt in &blk.stmts {
        match stmt {
            Stmt::Assign { target, value, .. } => {
                if let Some(root) = root_ident_of_lvalue(target) {
                    if let Some(&id) = env.get(&root) {
                        out.insert(id);
                    }
                }
                collect_mutated_outer_var_ids_in_expr(value, &env, out);
            }
            Stmt::Let { name, value, .. } => {
                collect_mutated_outer_var_ids_in_expr(value, &env, out);
                // Shadowing `let` introduces a new inner binding; subsequent assigns to `name`
                // inside this block cannot mutate the outer binding.
                env.remove(name);
            }
            Stmt::LetTuple { names, value, .. } => {
                collect_mutated_outer_var_ids_in_expr(value, &env, out);
                for n in names {
                    env.remove(n);
                }
            }
            Stmt::While { cond, body, .. } => {
                collect_mutated_outer_var_ids_in_expr(cond, &env, out);
                collect_mutated_outer_var_ids_in_block(body, &env, out);
            }
            Stmt::For { binding, iter, body, .. } => {
                collect_mutated_outer_var_ids_in_expr(iter, &env, out);
                let mut inner_env = env.clone();
                match binding {
                    ForBinding::Ident(s) => {
                        inner_env.remove(s);
                    }
                    ForBinding::Tuple(vs) => {
                        for s in vs {
                            inner_env.remove(s);
                        }
                    }
                }
                collect_mutated_outer_var_ids_in_block(body, &inner_env, out);
            }
            Stmt::Mutate { body, .. }
            | Stmt::Phase { body, .. }
            | Stmt::Defer { body, .. }
            | Stmt::Ghost { body, .. } => {
                collect_mutated_outer_var_ids_in_block(body, &env, out);
            }
            Stmt::Expr { expr, .. } => collect_mutated_outer_var_ids_in_expr(expr, &env, out),
            Stmt::Return { value: Some(e), .. } => {
                collect_mutated_outer_var_ids_in_expr(e, &env, out);
            }
            _ => {}
        }
    }
    if let Some(tail) = &blk.tail {
        collect_mutated_outer_var_ids_in_expr(tail, &env, out);
    }
}

fn collect_mutated_outer_var_ids_in_expr(
    expr: &Expr,
    outer_env: &BTreeMap<String, usize>,
    out: &mut BTreeSet<usize>,
) {
    match &expr.kind {
        ExprKind::If { cond, then_block, else_branch } => {
            collect_mutated_outer_var_ids_in_expr(cond, outer_env, out);
            collect_mutated_outer_var_ids_in_block(then_block, outer_env, out);
            if let Some(eb) = else_branch {
                collect_mutated_outer_var_ids_in_expr(eb, outer_env, out);
            }
        }
        ExprKind::Match { scrutinee, arms } => {
            collect_mutated_outer_var_ids_in_expr(scrutinee, outer_env, out);
            for a in arms {
                let mut arm_env = outer_env.clone();
                let mut pat_names = Vec::new();
                for p in &a.patterns {
                    collect_pattern_bindings(p, &mut pat_names);
                }
                for n in &pat_names {
                    arm_env.remove(n);
                }
                if let Some(g) = &a.guard {
                    collect_mutated_outer_var_ids_in_expr(g, &arm_env, out);
                }
                collect_mutated_outer_var_ids_in_expr(&a.body, &arm_env, out);
            }
        }
        ExprKind::Block(b) | ExprKind::Unsafe(b) | ExprKind::Comptime(b) => {
            collect_mutated_outer_var_ids_in_block(b, outer_env, out);
        }
        ExprKind::Call { callee, args } => {
            collect_mutated_outer_var_ids_in_expr(callee, outer_env, out);
            for a in args {
                collect_mutated_outer_var_ids_in_expr(&a.value, outer_env, out);
            }
        }
        ExprKind::Binary { left, right, .. } => {
            collect_mutated_outer_var_ids_in_expr(left, outer_env, out);
            collect_mutated_outer_var_ids_in_expr(right, outer_env, out);
        }
        ExprKind::Unary { expr: inner, .. }
        | ExprKind::Cast { expr: inner, .. }
        | ExprKind::TryCast { expr: inner, .. }
        | ExprKind::Field { target: inner, .. } => {
            collect_mutated_outer_var_ids_in_expr(inner, outer_env, out);
        }
        ExprKind::Index { target, index } => {
            collect_mutated_outer_var_ids_in_expr(target, outer_env, out);
            collect_mutated_outer_var_ids_in_expr(index, outer_env, out);
        }
        _ => {}
    }
}

fn collect_pattern_bindings(pat: &Pattern, out: &mut Vec<String>) {
    match pat {
        Pattern::Ident(s, _) => out.push(s.clone()),
        Pattern::Variant { binding: Some(b), .. } => out.push(b.clone()),
        Pattern::VariantMulti { patterns, .. } | Pattern::Tuple(patterns, _) => {
            for p in patterns {
                collect_pattern_bindings(p, out);
            }
        }
        _ => {}
    }
}

// Tuple literals can be lowered component by component without a shader tuple ABI.
fn shader_pattern_supported(pattern: &Pattern, value: &Expr, alternatives: bool) -> bool {
    match (pattern, &value.kind) {
        (Pattern::Wildcard(_), _) => true,
        (Pattern::Tuple(ps, _), ExprKind::Tuple(xs)) => ps.len() == xs.len()
            && ps.iter().zip(xs).all(|(p, x)| shader_pattern_supported(p, x, alternatives)),
        (_, ExprKind::Tuple(_)) => false,
        (Pattern::Ident(_, _), _) => !alternatives,
        (Pattern::Int(_, _) | Pattern::Bool(_, _), _) => true,
        _ => false,
    }
}

#[derive(Debug, Clone)]
struct KernelWriteSite {
    buf_name: String,
    index: SymIdx,
    span: Span,
}

struct KernelCheckState<'a> {
    fn_name: &'a str,
    inout_buffer_ids: BTreeSet<usize>,
    /// Lexical name -> unique binding ID (`VarId`) in the current scope.
    env: BTreeMap<String, usize>,
    next_var_id: usize,
    /// Set of lexical `VarId`s whose values may vary across threads in a workgroup.
    wg_varying: BTreeSet<usize>,
    /// Symbolic index store keyed by lexical `VarId`.
    sym_store: BTreeMap<usize, SymIdx>,
    loop_depth: usize,
    divergent_return: bool,
    divergent_loop_exit: bool,
    emit_diags: bool,
    continue_wgs: Vec<BTreeSet<usize>>,
    break_wgs: Vec<BTreeSet<usize>>,
    barrier_unproved_reasons: Vec<String>,
    barrier_diags: Vec<Diagnostic>,
    kernel_diags: Vec<Diagnostic>,
    write_sites: Vec<KernelWriteSite>,
    seen_diags: BTreeSet<(String, usize, usize)>,
}

impl<'a> KernelCheckState<'a> {
    fn alloc_var_id(&mut self) -> usize {
        let id = self.next_var_id;
        self.next_var_id += 1;
        id
    }

    fn prune_locals_from(&mut self, min_local_id: usize) {
        self.wg_varying.retain(|&id| id < min_local_id);
        self.sym_store.retain(|&id, _| id < min_local_id);
    }

    fn push_barrier_diag(&mut self, span: Span, reason: &str) {
        if !self.emit_diags {
            return;
        }
        let key = ("E0842".to_string(), span.start, span.end);
        if !self.seen_diags.insert(key) {
            return;
        }
        self.barrier_diags.push(Diagnostic {
            code: "E0842".into(),
            message: format!(
                "divergent `gpu_barrier()` {} in `@gpu.kernel` `{}`",
                reason, self.fn_name
            ),
            span,
            notes: vec![
                "all threads in a workgroup/threadgroup must uniformly reach the same `gpu_barrier()` to prevent GPU deadlock".into(),
            ],
            counterexample: BTreeMap::new(),
        });
    }

    fn push_write_diag(&mut self, span: Span, message: String, notes: Vec<String>) {
        if !self.emit_diags {
            return;
        }
        let key = ("E0843".to_string(), span.start, span.end);
        if !self.seen_diags.insert(key) {
            return;
        }
        self.kernel_diags.push(Diagnostic {
            code: "E0843".into(),
            message,
            span,
            notes,
            counterexample: BTreeMap::new(),
        });
    }

    fn mark_barrier_unproved(&mut self, reason: String) {
        if !self.barrier_unproved_reasons.contains(&reason) {
            self.barrier_unproved_reasons.push(reason);
        }
    }

    fn unsupported_shader_value(&mut self, span: Span, message: &str) {
        if self.emit_diags && self.seen_diags.insert(("E0844".into(), span.start, span.end)) {
            self.kernel_diags.push(Diagnostic {
                code: "E0844".into(),
                message: message.into(),
                span,
                notes: vec!["shader tuple matching supports scalar components of tuple literals".into()],
                counterexample: BTreeMap::new(),
            });
        }
    }

    fn check_match_value(&mut self, expr: &Expr, in_divergent: bool) -> (bool, SymIdx) {
        if let ExprKind::Tuple(elements) = &expr.kind {
            let (mut varies, mut has_global, mut has_local) = (false, false, false);
            for element in elements {
                let (v, sym) = self.check_match_value(element, in_divergent);
                let (g, l) = sym_coord_presence(&sym);
                varies |= v;
                has_global |= g;
                has_local |= l;
            }
            return (varies, SymIdx::Opaque { has_global, has_local });
        }
        self.check_expr(expr, in_divergent)
    }

    fn check_expr(&mut self, expr: &Expr, in_divergent: bool) -> (bool, SymIdx) {
        let eff_div = in_divergent || self.divergent_return || self.divergent_loop_exit;
        let opaque_none = || SymIdx::Opaque {
            has_global: false,
            has_local: false,
        };
        match &expr.kind {
            ExprKind::Int(n) => (false, SymIdx::Const(*n)),
            ExprKind::Float(_) | ExprKind::Bool(_) | ExprKind::Str(_) => (false, opaque_none()),
            ExprKind::Ident(s) => {
                if let Some(&id) = self.env.get(s) {
                    let varies = self.wg_varying.contains(&id);
                    let sym = self
                        .sym_store
                        .get(&id)
                        .cloned()
                        .unwrap_or_else(|| SymIdx::Var(id, s.clone()));
                    (varies, sym)
                } else {
                    (false, SymIdx::Var(usize::MAX, s.clone()))
                }
            }
            ExprKind::Call { callee, args } => {
                let mut any_arg_varies = false;
                let mut hg = false;
                let mut hl = false;
                match &callee.kind {
                    ExprKind::Ident(fname) => {
                        if fname == "gpu_barrier" && eff_div {
                            let reason = if self.divergent_return {
                                "after thread-divergent early return"
                            } else if self.divergent_loop_exit {
                                "inside loop with thread-divergent `break`/`continue`"
                            } else {
                                "inside thread-dependent control flow"
                            };
                            self.push_barrier_diag(expr.span, reason);
                        } else if !is_known_safe_kernel_builtin(fname) {
                            self.mark_barrier_unproved(format!(
                                "unanalyzed call to `{}` at line {}",
                                fname, expr.span.line
                            ));
                        }
                        for a in args {
                            let (av, asy) = self.check_expr(&a.value, in_divergent);
                            any_arg_varies |= av;
                            let (g, l) = sym_coord_presence(&asy);
                            hg |= g;
                            hl |= l;
                        }
                        if let Some(coord) = gpu_coord_of_builtin(fname) {
                            let varies = matches!(
                                coord,
                                GpuCoord::GlobalX
                                    | GpuCoord::GlobalY
                                    | GpuCoord::GlobalZ
                                    | GpuCoord::LocalX
                                    | GpuCoord::LocalY
                                    | GpuCoord::LocalZ
                            );
                            return (varies, SymIdx::Coord(coord));
                        }
                        if is_known_safe_kernel_builtin(fname) {
                            return (
                                any_arg_varies,
                                SymIdx::Opaque {
                                    has_global: hg,
                                    has_local: hl,
                                },
                            );
                        }
                        (
                            true,
                            SymIdx::Opaque {
                                has_global: hg,
                                has_local: hl,
                            },
                        )
                    }
                    _ => {
                        self.mark_barrier_unproved(format!(
                            "unanalyzed indirect/method call at line {}",
                            expr.span.line
                        ));
                        let _ = self.check_expr(callee, in_divergent);
                        for a in args {
                            let (_, asy) = self.check_expr(&a.value, in_divergent);
                            let (g, l) = sym_coord_presence(&asy);
                            hg |= g;
                            hl |= l;
                        }
                        (
                            true,
                            SymIdx::Opaque {
                                has_global: hg,
                                has_local: hl,
                            },
                        )
                    }
                }
            }
            ExprKind::If { cond, then_block, else_branch } => {
                let (cond_varies, cond_sym) = self.check_expr(cond, in_divergent);
                let eff_div_after_cond =
                    in_divergent || self.divergent_return || self.divergent_loop_exit;
                let branch_div = eff_div_after_cond || cond_varies;
                let saved_env = self.env.clone();
                let saved_wg = self.wg_varying.clone();
                let saved_sym = self.sym_store.clone();
                let saved_ret = self.divergent_return;
                let saved_lexit = self.divergent_loop_exit;
                let entry_var_id = self.next_var_id;

                let (then_v, then_s) = self.check_block(then_block, branch_div);
                let then_wg = self.wg_varying.clone();
                let then_sym = self.sym_store.clone();
                let then_ret = self.divergent_return;
                let then_lexit = self.divergent_loop_exit;

                self.env = saved_env.clone();
                self.wg_varying = saved_wg.clone();
                self.sym_store = saved_sym.clone();
                self.divergent_return = saved_ret;
                self.divergent_loop_exit = saved_lexit;

                let (else_v, else_s) = if let Some(eb) = else_branch {
                    let res = self.check_expr(eb, branch_div);
                    self.prune_locals_from(entry_var_id);
                    res
                } else {
                    (false, opaque_none())
                };
                let else_wg = self.wg_varying.clone();
                let else_sym = self.sym_store.clone();
                let else_ret = self.divergent_return;
                let else_lexit = self.divergent_loop_exit;

                // Merge post-branch state strictly over outer lexical `VarId`s (< entry_var_id).
                let mut merged_wg: BTreeSet<usize> = then_wg
                    .union(&else_wg)
                    .copied()
                    .filter(|&id| id < entry_var_id)
                    .collect();
                let mut mutated = BTreeSet::new();
                collect_mutated_outer_var_ids_in_block(then_block, &saved_env, &mut mutated);
                if let Some(eb) = else_branch {
                    collect_mutated_outer_var_ids_in_expr(eb, &saved_env, &mut mutated);
                }
                if branch_div {
                    for &id in &mutated {
                        merged_wg.insert(id);
                    }
                }
                let mut merged_sym = BTreeMap::new();
                for (&id, v) in &then_sym {
                    if id < entry_var_id
                        && else_sym.get(&id) == Some(v)
                        && !mutated.contains(&id)
                    {
                        merged_sym.insert(id, v.clone());
                    }
                }
                self.env = saved_env;
                self.wg_varying = merged_wg;
                self.sym_store = merged_sym;
                self.divergent_return = saved_ret || then_ret || else_ret;
                self.divergent_loop_exit = saved_lexit || then_lexit || else_lexit;

                let res_varies = branch_div || then_v || else_v;
                let res_sym = if !branch_div && else_branch.is_some() && then_s == else_s {
                    then_s
                } else {
                    let (gc, lc) = sym_coord_presence(&cond_sym);
                    let (gt, lt) = sym_coord_presence(&then_s);
                    let (ge, le) = sym_coord_presence(&else_s);
                    SymIdx::Opaque {
                        has_global: gc || gt || ge,
                        has_local: lc || lt || le,
                    }
                };
                (res_varies, res_sym)
            }
            ExprKind::Match { scrutinee, arms } => {
                let (scrut_varies, scrut_sym) = self.check_match_value(scrutinee, in_divergent);
                let eff_div_after_scrut =
                    in_divergent || self.divergent_return || self.divergent_loop_exit;
                let mut arm_div = eff_div_after_scrut || scrut_varies;
                let saved_env = self.env.clone();
                let mut fall_wg = self.wg_varying.clone();
                let mut fall_sym = self.sym_store.clone();
                let mut fall_ret = self.divergent_return;
                let mut fall_lexit = self.divergent_loop_exit;
                let entry_var_id = self.next_var_id;

                let mut union_wg: BTreeSet<usize> = if arms.is_empty() {
                    fall_wg.clone()
                } else {
                    BTreeSet::new()
                };
                let mut any_ret = fall_ret;
                let mut any_lexit = fall_lexit;
                let mut all_mutated = BTreeSet::new();
                let mut any_arm_varies = false;
                let (mut hg, mut hl) = sym_coord_presence(&scrut_sym);

                for arm in arms {
                    if arm.patterns.iter().any(|p|
                        !shader_pattern_supported(p, scrutinee, arm.patterns.len() > 1))
                    {
                        self.unsupported_shader_value(arm.span, "unsupported shader match pattern or scrutinee in @gpu.kernel");
                    }
                    self.env = saved_env.clone();
                    self.wg_varying = fall_wg.clone();
                    self.sym_store = fall_sym.clone();
                    self.divergent_return = fall_ret;
                    self.divergent_loop_exit = fall_lexit;

                    let mut pat_names = Vec::new();
                    for p in &arm.patterns {
                        collect_pattern_bindings(p, &mut pat_names);
                    }
                    let mut arm_outer_env = saved_env.clone();
                    for name in &pat_names {
                        let id = self.alloc_var_id();
                        self.env.insert(name.clone(), id);
                        arm_outer_env.remove(name);
                        if scrut_varies {
                            self.wg_varying.insert(id);
                        }
                    }
                    if let Some(g) = &arm.guard {
                        let (gv, guard_sym) = self.check_expr(g, arm_div);
                        let (gg, gl) = sym_coord_presence(&guard_sym);
                        hg |= gg;
                        hl |= gl;
                        // The next arm is reached by pattern mismatch or by a false guard.
                        // Only the latter path executes the guard's writes and early exits.
                        let irrefutable = arm.patterns.iter().any(|p|
                            matches!(p, Pattern::Wildcard(_) | Pattern::Ident(_, _)));
                        if irrefutable {
                            fall_wg.clone_from(&self.wg_varying);
                            fall_sym.clone_from(&self.sym_store);
                        } else {
                            fall_wg.extend(self.wg_varying.iter().copied());
                            fall_sym.retain(|id, sym| self.sym_store.get(id) == Some(sym));
                        }
                        fall_wg.retain(|id| *id < entry_var_id);
                        fall_sym.retain(|id, _| *id < entry_var_id);
                        fall_ret |= self.divergent_return;
                        fall_lexit |= self.divergent_loop_exit;
                        if gv {
                            arm_div = true;
                        }
                        collect_mutated_outer_var_ids_in_expr(g, &arm_outer_env, &mut all_mutated);
                    }
                    let (bv, bs) = self.check_expr(&arm.body, arm_div);
                    any_arm_varies |= bv;
                    let (gb, lb) = sym_coord_presence(&bs);
                    hg |= gb;
                    hl |= lb;
                    collect_mutated_outer_var_ids_in_expr(&arm.body, &arm_outer_env, &mut all_mutated);
                    for &id in &self.wg_varying {
                        if id < entry_var_id {
                            union_wg.insert(id);
                        }
                    }
                    any_ret |= self.divergent_return;
                    any_lexit |= self.divergent_loop_exit;
                }

                if arm_div {
                    for &id in &all_mutated {
                        union_wg.insert(id);
                    }
                }
                let mut merged_sym = fall_sym;
                for &id in &all_mutated {
                    merged_sym.remove(&id);
                }
                self.env = saved_env;
                self.wg_varying = union_wg;
                self.sym_store = merged_sym;
                self.divergent_return = any_ret;
                self.divergent_loop_exit = any_lexit;

                (
                    arm_div || any_arm_varies,
                    SymIdx::Opaque {
                        has_global: hg,
                        has_local: hl,
                    },
                )
            }
            ExprKind::Block(b) | ExprKind::Unsafe(b) | ExprKind::Comptime(b) => {
                self.check_block(b, in_divergent)
            }
            ExprKind::Binary { op, left, right } => {
                let (lv, ls) = self.check_expr(left, in_divergent);
                if matches!(op, BinOp::And | BinOp::Or) {
                    let eff_div_after_left =
                        in_divergent || self.divergent_return || self.divergent_loop_exit;
                    let rhs_div = eff_div_after_left || lv;
                    let saved_env = self.env.clone();
                    let saved_wg = self.wg_varying.clone();
                    let saved_sym = self.sym_store.clone();
                    let saved_ret = self.divergent_return;
                    let saved_lexit = self.divergent_loop_exit;
                    let entry_var_id = self.next_var_id;

                    let (rv, rs) = self.check_expr(right, rhs_div);

                    let mut merged_wg: BTreeSet<usize> = saved_wg
                        .union(&self.wg_varying)
                        .copied()
                        .filter(|&id| id < entry_var_id)
                        .collect();
                    let mut mutated = BTreeSet::new();
                    collect_mutated_outer_var_ids_in_expr(right, &saved_env, &mut mutated);
                    if rhs_div {
                        for &id in &mutated {
                            merged_wg.insert(id);
                        }
                    }
                    let mut merged_sym = saved_sym;
                    for &id in &mutated {
                        merged_sym.remove(&id);
                    }
                    self.env = saved_env;
                    self.wg_varying = merged_wg;
                    self.sym_store = merged_sym;
                    self.divergent_return = saved_ret || self.divergent_return;
                    self.divergent_loop_exit = saved_lexit || self.divergent_loop_exit;

                    let sym = simplify_sym_binop(*op, ls, rs);
                    return (lv || rv, sym);
                }
                let (rv, rs) = self.check_expr(right, in_divergent);
                let sym = simplify_sym_binop(*op, ls, rs);
                let varies = if matches!(sym, SymIdx::Const(_)) {
                    false
                } else {
                    lv || rv
                };
                (varies, sym)
            }
            ExprKind::Unary { op, expr: inner } => {
                let (iv, isy) = self.check_expr(inner, in_divergent);
                if *op == UnOp::Neg {
                    let sym = match isy {
                        SymIdx::Const(n) => SymIdx::Const(n.wrapping_neg()),
                        other => SymIdx::Neg(Box::new(other)),
                    };
                    let varies = if matches!(sym, SymIdx::Const(_)) { false } else { iv };
                    (varies, sym)
                } else {
                    let (hg, hl) = sym_coord_presence(&isy);
                    (
                        iv,
                        SymIdx::Opaque {
                            has_global: hg,
                            has_local: hl,
                        },
                    )
                }
            }
            ExprKind::Cast { expr: inner, ty } | ExprKind::TryCast { expr: inner, ty } => {
                let (varies, sym) = self.check_expr(inner, in_divergent);
                // Constants and arithmetic made solely from integer coordinates are
                // already integers. Preserve their offsets for cross-site write checks.
                let index_identity = ty.display_name() == "Int" && !sym_contains_opaque_or_var(&sym);
                let sym = if index_identity { sym } else { SymIdx::Cast(ty.display_name(), Box::new(sym)) };
                (varies, sym)
            }
            ExprKind::Old(inner) => self.check_expr(inner, in_divergent),
            ExprKind::Field { target, field } => {
                let (tv, ts) = self.check_expr(target, in_divergent);
                let (hg, hl) = sym_coord_presence(&ts);
                let sym = if !hg && !hl {
                    if let SymIdx::Var(id, v) = ts {
                        SymIdx::Var(id, format!("{}.{}", v, field))
                    } else {
                        opaque_none()
                    }
                } else {
                    SymIdx::Opaque {
                        has_global: hg,
                        has_local: hl,
                    }
                };
                (tv, sym)
            }
            ExprKind::TupleIndex { target, .. } => {
                self.unsupported_shader_value(expr.span, "tuple projection in @gpu.kernel requires a materialized tuple");
                let (tv, ts) = self.check_expr(target, in_divergent);
                let (hg, hl) = sym_coord_presence(&ts);
                (
                    tv,
                    SymIdx::Opaque {
                        has_global: hg,
                        has_local: hl,
                    },
                )
            }
            ExprKind::Try(inner) | ExprKind::Await(inner) => {
                self.mark_barrier_unproved(format!(
                    "unsupported control-flow expression at line {}",
                    expr.span.line
                ));
                let (_, isy) = self.check_expr(inner, in_divergent);
                let (hg, hl) = sym_coord_presence(&isy);
                (
                    true,
                    SymIdx::Opaque {
                        has_global: hg,
                        has_local: hl,
                    },
                )
            }
            ExprKind::Index { target, index } => {
                let (tv, ts) = self.check_expr(target, in_divergent);
                let (iv, isy) = self.check_expr(index, in_divergent);
                let (gt, lt) = sym_coord_presence(&ts);
                let (gi, li) = sym_coord_presence(&isy);
                (
                    tv || iv,
                    SymIdx::Opaque {
                        has_global: gt || gi,
                        has_local: lt || li,
                    },
                )
            }
            ExprKind::Range { start, end } => {
                let (sv, ss) = self.check_expr(start, in_divergent);
                let (ev, es) = self.check_expr(end, in_divergent);
                let (gs, ls) = sym_coord_presence(&ss);
                let (ge, le) = sym_coord_presence(&es);
                (
                    sv || ev,
                    SymIdx::Opaque {
                        has_global: gs || ge,
                        has_local: ls || le,
                    },
                )
            }
            ExprKind::Tuple(_) => {
                self.unsupported_shader_value(expr.span, "materializing a tuple in @gpu.kernel is unsupported");
                self.check_match_value(expr, in_divergent)
            }
            ExprKind::List(es) => {
                let mut any_v = false;
                let mut hg = false;
                let mut hl = false;
                for e in es {
                    let (v, s) = self.check_expr(e, in_divergent);
                    any_v |= v;
                    let (g, l) = sym_coord_presence(&s);
                    hg |= g;
                    hl |= l;
                }
                (
                    any_v,
                    SymIdx::Opaque {
                        has_global: hg,
                        has_local: hl,
                    },
                )
            }
            ExprKind::RecordLit { fields, .. } => {
                let mut any_v = false;
                let mut hg = false;
                let mut hl = false;
                for (_, val) in fields {
                    let (v, s) = self.check_expr(val, in_divergent);
                    any_v |= v;
                    let (g, l) = sym_coord_presence(&s);
                    hg |= g;
                    hl |= l;
                }
                (
                    any_v,
                    SymIdx::Opaque {
                        has_global: hg,
                        has_local: hl,
                    },
                )
            }
            ExprKind::Lambda { .. }
            | ExprKind::MacroCall { .. }
            | ExprKind::ComptimeIf { .. }
            | ExprKind::ComptimeFor { .. } => {
                self.mark_barrier_unproved(format!(
                    "unsupported expression in `@gpu.kernel` barrier analysis at line {}",
                    expr.span.line
                ));
                (true, opaque_none())
            }
            _ => (false, opaque_none()),
        }
    }

    fn check_inout_write(&mut self, buf_name: &str, sidx: SymIdx, span: Span) {
        if !self.emit_diags {
            return;
        }
        let (has_global, has_local) = sym_coord_presence(&sidx);
        if !has_global && !has_local {
            self.push_write_diag(
                span,
                format!(
                    "potential GPU data race in `@gpu.kernel` `{}`: output buffer `{}` written at thread-invariant index",
                    self.fn_name, buf_name
                ),
                vec![
                    "writes to `inout` GPU output buffers must depend on a global thread coordinate (`gpu_global_id_*` or `gpu_group_id_*` + `gpu_local_id_*`)".into(),
                ],
            );
            return;
        }
        if !has_global && has_local {
            self.push_write_diag(
                span,
                format!(
                    "potential GPU data race in `@gpu.kernel` `{}`: output buffer `{}` indexed only by workgroup-local thread id (`gpu_local_id_*`), which collides across workgroups",
                    self.fn_name, buf_name
                ),
                vec![
                    "combine `gpu_group_id_*` with `gpu_local_id_*` or index by `gpu_global_id_*` when writing to global `inout` buffers".into(),
                ],
            );
            return;
        }
        if is_collapsing_projection(&sidx) {
            self.push_write_diag(
                span,
                format!(
                    "potential GPU data race in `@gpu.kernel` `{}`: output buffer `{}` written via non-injective index projection",
                    self.fn_name, buf_name
                ),
                vec![
                    "projections such as `i % k`, `i / k`, `i & mask`, or `i >> k` map distinct threads to the same output element".into(),
                ],
            );
            return;
        }
        self.write_sites.push(KernelWriteSite {
            buf_name: buf_name.to_string(),
            index: sidx,
            span,
        });
    }

    fn check_block(&mut self, blk: &Block, in_divergent: bool) -> (bool, SymIdx) {
        let saved_env = self.env.clone();
        let entry_var_id = self.next_var_id;

        for stmt in &blk.stmts {
            let eff_div = in_divergent || self.divergent_return || self.divergent_loop_exit;
            match stmt {
                Stmt::Let { name, value, .. } => {
                    let (rhs_varies, sym_v) = self.check_expr(value, in_divergent);
                    let eff_div_after =
                        eff_div || self.divergent_return || self.divergent_loop_exit;
                    let is_provably_const = matches!(sym_v, SymIdx::Const(_));
                    let varies = if eff_div_after {
                        true
                    } else if is_provably_const {
                        false
                    } else {
                        rhs_varies
                    };
                    let id = self.alloc_var_id();
                    self.env.insert(name.clone(), id);
                    if varies {
                        self.wg_varying.insert(id);
                    }
                    self.sym_store.insert(id, sym_v);
                }
                Stmt::LetTuple { names, value, span, .. } => {
                    self.unsupported_shader_value(*span, "tuple destructuring outside match is unsupported in @gpu.kernel");
                    let (rhs_varies, _) = self.check_expr(value, in_divergent);
                    let eff_div_after =
                        eff_div || self.divergent_return || self.divergent_loop_exit;
                    let varies = eff_div_after || rhs_varies;
                    for name in names {
                        let id = self.alloc_var_id();
                        self.env.insert(name.clone(), id);
                        if varies {
                            self.wg_varying.insert(id);
                        }
                    }
                }
                Stmt::Assign { target, op, value, span } => {
                    if let ExprKind::Ident(lhs) = &target.kind {
                        let prev_id = self.env.get(lhs).copied();
                        let (rhs_varies, rhs_sym) = self.check_expr(value, in_divergent);
                        let eff_div_after =
                            eff_div || self.divergent_return || self.divergent_loop_exit;
                        if let Some(lhs_id) = prev_id {
                            let new_sym = match op {
                                AssignOp::Set => rhs_sym,
                                other => {
                                    let prev = self.sym_store.get(&lhs_id).cloned()
                                        .unwrap_or_else(|| SymIdx::Var(lhs_id, lhs.clone()));
                                    let bop = assign_op_to_binop(*other);
                                    simplify_sym_binop(bop, prev, rhs_sym)
                                }
                            };
                            let is_provably_const = matches!(new_sym, SymIdx::Const(_));
                            let varies = if eff_div_after {
                                true
                            } else if is_provably_const {
                                false
                            } else if *op == AssignOp::Set {
                                rhs_varies
                            } else {
                                self.wg_varying.contains(&lhs_id) || rhs_varies
                            };
                            if varies {
                                self.wg_varying.insert(lhs_id);
                            } else {
                                self.wg_varying.remove(&lhs_id);
                            }
                            self.sym_store.insert(lhs_id, new_sym);
                        }
                    } else if let ExprKind::Index { target: arr, index } = &target.kind {
                        let _ = self.check_expr(arr, in_divergent);
                        let (idx_varies, idx_sym) = self.check_expr(index, in_divergent);
                        let (rhs_varies, _) = self.check_expr(value, in_divergent);
                        let eff_div_after =
                            eff_div || self.divergent_return || self.divergent_loop_exit;
                        if let ExprKind::Ident(buf_name) = &arr.kind {
                            if let Some(&buf_id) = self.env.get(buf_name) {
                                if self.inout_buffer_ids.contains(&buf_id) {
                                    self.check_inout_write(buf_name, idx_sym, *span);
                                }
                            }
                        }
                        if eff_div_after || idx_varies || rhs_varies {
                            if let Some(root) = root_ident_of_lvalue(arr) {
                                if let Some(&root_id) = self.env.get(&root) {
                                    self.wg_varying.insert(root_id);
                                    self.sym_store.remove(&root_id);
                                }
                            }
                        }
                    } else {
                        let _ = self.check_expr(target, in_divergent);
                        let (rhs_varies, _) = self.check_expr(value, in_divergent);
                        let eff_div_after =
                            eff_div || self.divergent_return || self.divergent_loop_exit;
                        if eff_div_after || rhs_varies {
                            if let Some(root) = root_ident_of_lvalue(target) {
                                if let Some(&root_id) = self.env.get(&root) {
                                    self.wg_varying.insert(root_id);
                                    self.sym_store.remove(&root_id);
                                }
                            }
                        }
                    }
                }
                Stmt::Return { value, .. } => {
                    if let Some(v) = value {
                        let _ = self.check_expr(v, in_divergent);
                    }
                    if eff_div || self.divergent_return || self.divergent_loop_exit {
                        self.divergent_return = true;
                    }
                }
                Stmt::Break { .. } => {
                    if eff_div && self.loop_depth > 0 {
                        self.divergent_loop_exit = true;
                    }
                    if self.loop_depth > 0 {
                        self.break_wgs.push(self.wg_varying.clone());
                    }
                }
                Stmt::Continue { .. } => {
                    if eff_div && self.loop_depth > 0 {
                        self.divergent_loop_exit = true;
                    }
                    if self.loop_depth > 0 {
                        self.continue_wgs.push(self.wg_varying.clone());
                    }
                }
                Stmt::While { cond, body, span, .. } => {
                    let loop_env = self.env.clone();
                    let loop_entry_var_id = self.next_var_id;
                    let mut mutated = BTreeSet::new();
                    collect_mutated_outer_var_ids_in_expr(cond, &loop_env, &mut mutated);
                    collect_mutated_outer_var_ids_in_block(body, &loop_env, &mut mutated);
                    for &id in &mutated {
                        self.sym_store.remove(&id);
                    }
                    let base_sym = self.sym_store.clone();
                    let saved_lexit = self.divergent_loop_exit;
                    let saved_emit = self.emit_diags;
                    let saved_conts = std::mem::take(&mut self.continue_wgs);
                    let saved_breaks = std::mem::take(&mut self.break_wgs);

                    let max_iters = mutated.len().saturating_add(16);
                    let mut header_wg = self.wg_varying.clone();
                    let mut header_ret = self.divergent_return;
                    let mut header_lexit = false;
                    let mut header_loop_div = eff_div;
                    let mut all_breaks: Vec<BTreeSet<usize>> = Vec::new();
                    let mut converged = false;
                    let mut condition_exit_wg = BTreeSet::new();

                    self.loop_depth += 1;
                    self.emit_diags = false;
                    for _ in 0..max_iters {
                        self.env = loop_env.clone();
                        self.next_var_id = loop_entry_var_id;
                        self.wg_varying = header_wg.clone();
                        self.sym_store = base_sym.clone();
                        self.divergent_return = header_ret;
                        self.divergent_loop_exit = header_lexit;
                        self.continue_wgs.clear();
                        self.break_wgs.clear();

                        let (cond_varies, _) = self.check_expr(cond, header_loop_div);
                        condition_exit_wg.clone_from(&self.wg_varying);
                        let iter_div = header_loop_div
                            || cond_varies
                            || self.divergent_return
                            || self.divergent_loop_exit;
                        let _ = self.check_block(body, iter_div);

                        let mut next_wg = header_wg.clone();
                        next_wg.extend(
                            self.wg_varying
                                .iter()
                                .copied()
                                .filter(|&id| id < loop_entry_var_id),
                        );
                        for cwg in &self.continue_wgs {
                            next_wg.extend(cwg.iter().copied().filter(|&id| id < loop_entry_var_id));
                        }
                        let next_ret = header_ret || self.divergent_return;
                        let next_lexit = header_lexit || self.divergent_loop_exit;
                        let next_loop_div = iter_div || next_ret || next_lexit;

                        if next_wg == header_wg
                            && next_ret == header_ret
                            && next_lexit == header_lexit
                            && next_loop_div == header_loop_div
                        {
                            all_breaks = self.break_wgs.clone();
                            converged = true;
                            break;
                        }
                        header_wg = next_wg;
                        header_ret = next_ret;
                        header_lexit = next_lexit;
                        header_loop_div = next_loop_div;
                    }

                    if !converged {
                        self.mark_barrier_unproved(format!(
                            "loop uniformity fixed point at line {} did not converge",
                            span.line
                        ));
                        // Fail-closed: any barrier inside a non-converged loop cannot be confirmed uniform.
                        header_loop_div = true;
                        for &id in &mutated {
                            header_wg.insert(id);
                        }
                    }

                    // Final pass at fixed point to emit diagnostics & collect write sites.
                    self.emit_diags = saved_emit;
                    self.env = loop_env.clone();
                    self.next_var_id = loop_entry_var_id;
                    self.wg_varying = header_wg.clone();
                    self.sym_store = base_sym.clone();
                    self.divergent_return = header_ret;
                    self.divergent_loop_exit = header_lexit;
                    self.continue_wgs.clear();
                    self.break_wgs.clear();
                    if saved_emit {
                        let _ = self.check_expr(cond, header_loop_div);
                        let _ = self.check_block(body, header_loop_div);
                        all_breaks = self.break_wgs.clone();
                    }

                    self.loop_depth -= 1;
                    let mut post_wg = header_wg;
                    post_wg.extend(condition_exit_wg.into_iter().filter(|id| *id < loop_entry_var_id));
                    post_wg.extend(
                        self.wg_varying
                            .iter()
                            .copied()
                            .filter(|&id| id < loop_entry_var_id),
                    );
                    for bwg in &all_breaks {
                        post_wg.extend(bwg.iter().copied().filter(|&id| id < loop_entry_var_id));
                    }
                    self.env = loop_env;
                    self.wg_varying = post_wg;
                    self.divergent_return = header_ret || self.divergent_return;
                    self.divergent_loop_exit = saved_lexit;
                    self.continue_wgs = saved_conts;
                    self.break_wgs = saved_breaks;
                    self.sym_store = base_sym;
                }
                Stmt::For { binding, iter, body, span } => {
                    let (iter_varies, _) = self.check_expr(iter, in_divergent);
                    let outer_env = self.env.clone();
                    let for_outer_var_id = self.next_var_id;

                    let bind_names: Vec<String> = match binding {
                        ForBinding::Ident(s) => vec![s.clone()],
                        ForBinding::Tuple(vs) => vs.clone(),
                    };
                    let mut loop_env = outer_env.clone();
                    let mut bind_ids = Vec::with_capacity(bind_names.len());
                    for b in &bind_names {
                        let id = self.alloc_var_id();
                        loop_env.insert(b.clone(), id);
                        bind_ids.push(id);
                    }
                    let loop_body_start_id = self.next_var_id;

                    let mut mutated = BTreeSet::new();
                    collect_mutated_outer_var_ids_in_block(body, &loop_env, &mut mutated);
                    for &id in &mutated {
                        self.sym_store.remove(&id);
                    }
                    let base_sym = self.sym_store.clone();
                    let saved_lexit = self.divergent_loop_exit;
                    let saved_emit = self.emit_diags;
                    let saved_conts = std::mem::take(&mut self.continue_wgs);
                    let saved_breaks = std::mem::take(&mut self.break_wgs);

                    let max_iters = mutated.len().saturating_add(16);
                    let iter_div =
                        eff_div || self.divergent_return || self.divergent_loop_exit || iter_varies;
                    let mut header_wg = self.wg_varying.clone();
                    if iter_div {
                        for &bid in &bind_ids {
                            header_wg.insert(bid);
                        }
                    }
                    let mut header_ret = self.divergent_return;
                    let mut header_lexit = false;
                    let mut header_loop_div = iter_div;
                    let mut all_breaks: Vec<BTreeSet<usize>> = Vec::new();
                    let mut converged = false;

                    self.loop_depth += 1;
                    self.emit_diags = false;
                    for _ in 0..max_iters {
                        self.env = loop_env.clone();
                        self.next_var_id = loop_body_start_id;
                        self.wg_varying = header_wg.clone();
                        self.sym_store = base_sym.clone();
                        self.divergent_return = header_ret;
                        self.divergent_loop_exit = header_lexit;
                        self.continue_wgs.clear();
                        self.break_wgs.clear();

                        let _ = self.check_block(body, header_loop_div);

                        let mut next_wg = header_wg.clone();
                        next_wg.extend(
                            self.wg_varying
                                .iter()
                                .copied()
                                .filter(|&id| id < loop_body_start_id),
                        );
                        for cwg in &self.continue_wgs {
                            next_wg.extend(cwg.iter().copied().filter(|&id| id < loop_body_start_id));
                        }
                        let next_ret = header_ret || self.divergent_return;
                        let next_lexit = header_lexit || self.divergent_loop_exit;
                        let next_loop_div = header_loop_div || next_ret || next_lexit;
                        if next_loop_div {
                            for &bid in &bind_ids {
                                next_wg.insert(bid);
                            }
                        }

                        if next_wg == header_wg
                            && next_ret == header_ret
                            && next_lexit == header_lexit
                            && next_loop_div == header_loop_div
                        {
                            all_breaks = self.break_wgs.clone();
                            converged = true;
                            break;
                        }
                        header_wg = next_wg;
                        header_ret = next_ret;
                        header_lexit = next_lexit;
                        header_loop_div = next_loop_div;
                    }

                    if !converged {
                        self.mark_barrier_unproved(format!(
                            "`for` loop uniformity fixed point at line {} did not converge",
                            span.line
                        ));
                        header_loop_div = true;
                        for &id in &mutated {
                            header_wg.insert(id);
                        }
                    }

                    self.emit_diags = saved_emit;
                    self.env = loop_env.clone();
                    self.next_var_id = loop_body_start_id;
                    self.wg_varying = header_wg.clone();
                    self.sym_store = base_sym.clone();
                    self.divergent_return = header_ret;
                    self.divergent_loop_exit = header_lexit;
                    self.continue_wgs.clear();
                    self.break_wgs.clear();
                    if saved_emit {
                        let _ = self.check_block(body, header_loop_div);
                        all_breaks = self.break_wgs.clone();
                    }

                    self.loop_depth -= 1;
                    let mut post_wg: BTreeSet<usize> = header_wg
                        .into_iter()
                        .filter(|&id| id < for_outer_var_id)
                        .collect();
                    post_wg.extend(
                        self.wg_varying
                            .iter()
                            .copied()
                            .filter(|&id| id < for_outer_var_id),
                    );
                    for bwg in &all_breaks {
                        post_wg.extend(bwg.iter().copied().filter(|&id| id < for_outer_var_id));
                    }
                    self.env = outer_env;
                    self.wg_varying = post_wg;
                    self.divergent_return = header_ret || self.divergent_return;
                    self.divergent_loop_exit = saved_lexit;
                    self.continue_wgs = saved_conts;
                    self.break_wgs = saved_breaks;
                    self.sym_store = base_sym;
                    self.prune_locals_from(for_outer_var_id);
                }
                Stmt::Assert { cond, .. } => {
                    let _ = self.check_expr(cond, in_divergent);
                }
                Stmt::Mutate { body, .. } | Stmt::Phase { body, .. } => {
                    let _ = self.check_block(body, in_divergent);
                }
                Stmt::Defer { body, span } => {
                    self.mark_barrier_unproved(format!(
                        "`defer` in `@gpu.kernel` at line {} is not analyzed for barrier uniformity",
                        span.line
                    ));
                    let _ = self.check_block(body, in_divergent);
                }
                Stmt::Ghost { .. } => {}
                Stmt::Expr { expr, .. } => {
                    let _ = self.check_expr(expr, in_divergent);
                }
            }
        }
        let tail_res = if let Some(tail) = &blk.tail {
            self.check_expr(tail, in_divergent)
        } else {
            (
                false,
                SymIdx::Opaque {
                    has_global: false,
                    has_local: false,
                },
            )
        };

        // Restore enclosing lexical bindings and prune block-local `VarId`s so inner `let`
        // shadowing can never overwrite or erase outer variables' thread dependence.
        self.env = saved_env;
        self.prune_locals_from(entry_var_id);
        tail_res
    }

    fn check_cross_site_conflicts(&mut self) {
        let sites = self.write_sites.clone();
        for i in 0..sites.len() {
            for j in (i + 1)..sites.len() {
                if sites[i].buf_name != sites[j].buf_name {
                    continue;
                }
                if sites[i].span == sites[j].span {
                    continue;
                }
                let (base_a, off_a) = split_base_const_offset(&sites[i].index);
                let (base_b, off_b) = split_base_const_offset(&sites[j].index);
                if base_a == base_b && off_a != off_b && is_unit_stride_global_base(&base_a) {
                    let diff = off_b.wrapping_sub(off_a);
                    self.push_write_diag(
                        sites[j].span,
                        format!(
                            "potential cross-site GPU data race in `@gpu.kernel` `{}`: output buffer `{}` written at overlapping unit-stride indices (offset delta {})",
                            self.fn_name, sites[j].buf_name, diff
                        ),
                        vec![
                            format!(
                                "conflicts with earlier write to `{}` at line {}: thread `t` writing at offset {} collides with thread `t + ({})` writing at offset {}",
                                sites[i].buf_name, sites[i].span.line, off_b, diff, off_a
                            ),
                        ],
                    );
                } else if sites[i].index != sites[j].index
                    && (matches!(
                        base_a,
                        SymIdx::Coord(GpuCoord::GlobalX | GpuCoord::GlobalY | GpuCoord::GlobalZ)
                    ) || matches!(
                        base_b,
                        SymIdx::Coord(GpuCoord::GlobalX | GpuCoord::GlobalY | GpuCoord::GlobalZ)
                    ))
                {
                    self.push_write_diag(
                        sites[j].span,
                        format!(
                            "potential cross-site GPU data race in `@gpu.kernel` `{}`: output buffer `{}` written at distinct index expressions where one covers unit-stride global thread coordinates",
                            self.fn_name, sites[j].buf_name
                        ),
                        vec![
                            format!(
                                "conflicts with earlier write to `{}` at line {}: distinct write sites can alias the same element across threads",
                                sites[i].buf_name, sites[i].span.line
                            ),
                        ],
                    );
                }
            }
        }
    }
}

/// Statically checks `@gpu.kernel` safety properties with separate barrier and write reporting:
/// 1. `E0842`: Workgroup barrier uniformity (`gpu_barrier()` must be reached uniformly by all
///    threads in a workgroup, covering `if`/`else if`, `match`, nested expressions, loops, and
///    divergent early exits).
/// 2. `E0843`: Fail-closed pre-check rejecting known non-injective / colliding `inout` buffer
///    writes (thread-invariant indices, constant reassignment, workgroup-local-only indices,
///    collapsing `%`/`/`/`&`/`>>` projections, and overlapping unit-stride multi-site writes).
///    NOTE: Passing `E0843` pre-checks does NOT emit a formal disjoint-write race-freedom proof;
///    kernels with explicit grid dimensions additionally use pairwise SMT checks.
pub fn verify_gpu_kernel_safety(f: &FnDecl) -> (Vec<Diagnostic>, Vec<ProofRecord>) {
    let mut env = BTreeMap::new();
    let mut sym_store = BTreeMap::new();
    let mut inout_buffer_ids = BTreeSet::new();
    let mut next_var_id = 0usize;
    for p in &f.params {
        let id = next_var_id;
        next_var_id += 1;
        env.insert(p.name.clone(), id);
        sym_store.insert(id, SymIdx::Var(id, p.name.clone()));
        if p.is_inout
            && matches!(&p.ty, TypeExpr::Named { name, .. } if name == "List" || name == "Bytes")
        {
            inout_buffer_ids.insert(id);
        }
    }

    let mut st = KernelCheckState {
        fn_name: &f.name,
        inout_buffer_ids,
        env,
        next_var_id,
        wg_varying: BTreeSet::new(),
        sym_store,
        loop_depth: 0,
        divergent_return: false,
        divergent_loop_exit: false,
        emit_diags: true,
        continue_wgs: Vec::new(),
        break_wgs: Vec::new(),
        barrier_unproved_reasons: Vec::new(),
        barrier_diags: Vec::new(),
        kernel_diags: Vec::new(),
        write_sites: Vec::new(),
        seen_diags: BTreeSet::new(),
    };
    st.check_block(&f.body, false);
    st.check_cross_site_conflicts();

    let mut proofs = Vec::new();
    if st.barrier_diags.is_empty() && st.barrier_unproved_reasons.is_empty() {
        proofs.push(ProofRecord {
            obligation: format!(
                "@gpu.kernel barrier-uniformity check for `{}` (E0842: workgroup-uniform barriers)",
                f.name
            ),
            tier: ProofTier::L0Fast,
            span: f.span,
        });
    }

    let mut diags = st.barrier_diags;
    diags.extend(st.kernel_diags);
    if let Some(result) = crate::gpu_writes::verify(f) {
        diags.retain(|d| d.code != "E0843");
        match result {
            Ok(record) if diags.is_empty() => proofs.push(record),
            Ok(_) => {}
            Err(diag) => diags.push(diag),
        }
    }
    (diags, proofs)
}
