//! Declarative Dependent-Type Tensor Dataflow Graph Compiler (`@gpu.graph`).
//!
//! Takes pure, declarative, dependent-typed Taut functions operating on `Matrix[R, C, DType]`
//! (with ZERO manual thread indices, ZERO manual shared memory, ZERO backend-specific code!)
//! and automatically performs:
//!   1. Dependent-shape DAG extraction & static dimension verification (`[M, K] @ [K, N] -> [M, N]`)
//!   2. Horizontal dataflow fusion (sibling MatMuls sharing an input, e.g. `w_gate` || `w_up` or `Q/K/V`)
//!   3. Vertical on-chip SRAM/SMEM/VMEM fusion (`rmsnorm -> matmul/dual_matmul`, `matmul + residual`)
//!   4. Roofline-guided automatic parallelism & schedule selection (Memory-Bound Warp/SIMD-Group GEMV
//!      + Graph Capture vs Compute-Bound Tensor Core / MXU Systolic Array MMA)
//!   5. Static Hardware Silicon Roofline Ceiling estimation (FLOPs, Bytes, Arithmetic Intensity,
//!      % traffic saved by fusion, theoretical $T_{\min}$ on Apple M4 Max, NVIDIA RTX 4090, TPU v5e-1)
//!   6. Unified code generation to **Google TPU StableHLO MLIR**, **NVIDIA CUDA C++**, and **Apple Metal MSL**!

pub(crate) mod dense;
pub mod mem_plan;
use dense::{Attention, Target};
pub use mem_plan::{BufferLifetime, BufferPoolSlot, GraphMemoryPlan, plan_graph_memory};
use std::collections::{BTreeMap, BTreeSet};
use taut_syntax::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorDType {
    Float32,
    Float16,
    BFloat16,
    FP8,
    Int8,
    Int4,
    Q8_0,
    Q4_0,
}

impl TensorDType {
    /// Exact average storage bytes per element (supports sub-byte `Int4` = 0.5B and block-quantized `Q4_0` = 18/32 B!).
    pub fn bytes_f64(self) -> f64 {
        match self {
            TensorDType::Float32 => 4.0,
            TensorDType::Float16 | TensorDType::BFloat16 => 2.0,
            TensorDType::FP8 | TensorDType::Int8 => 1.0,
            TensorDType::Int4 => 0.5,
            TensorDType::Q8_0 => 34.0 / 32.0,
            TensorDType::Q4_0 => 18.0 / 32.0,
        }
    }
    pub fn bytes(self) -> usize {
        self.bytes_f64().ceil() as usize
    }
    pub fn is_quantized_weight(self) -> bool {
        matches!(self, TensorDType::Int8 | TensorDType::Int4 | TensorDType::Q8_0 | TensorDType::Q4_0 | TensorDType::FP8)
    }
    pub fn is_4bit(self) -> bool {
        matches!(self, TensorDType::Int4 | TensorDType::Q4_0)
    }
    pub fn mlir_ty(self) -> &'static str {
        match self {
            TensorDType::Float32 => "f32",
            TensorDType::Float16 => "f16",
            TensorDType::BFloat16 => "bf16",
            TensorDType::FP8 => "f8E4M3FN",
            TensorDType::Int8 | TensorDType::Q8_0 => "i8",
            TensorDType::Int4 | TensorDType::Q4_0 => "i4",
        }
    }
    pub fn cuda_ty(self) -> &'static str {
        match self {
            TensorDType::Float32 => "float",
            TensorDType::Float16 => "half",
            TensorDType::BFloat16 => "__nv_bfloat16",
            TensorDType::FP8 => "uint8_t",
            TensorDType::Int8 => "int8_t",
            TensorDType::Int4 | TensorDType::Q8_0 | TensorDType::Q4_0 => "uint8_t",
        }
    }
    pub fn msl_ty(self) -> &'static str {
        match self {
            TensorDType::Float32 => "float",
            TensorDType::Float16 => "half",
            TensorDType::BFloat16 => "bfloat",
            TensorDType::FP8 => "uchar",
            TensorDType::Int8 => "char",
            TensorDType::Int4 | TensorDType::Q8_0 | TensorDType::Q4_0 => "uchar",
        }
    }
    pub fn target_layout_desc(self) -> &'static str {
        match self {
            TensorDType::Q4_0 | TensorDType::Int4 => "CUDA/Metal: Q4_0_SB8 (128-bit uint4 + lop3/half2 + W4A16 MMA+SplitK) | TPU: W4A8_PACK (i8-DMA 0.5B/wt + VPU shift unpack + 394T INT8 MXU)",
            TensorDType::Q8_0 | TensorDType::Int8 => "CUDA/Metal: Q8_0_SB8 (128-bit uint4, 272B/8blk) | TPU: Native `i8` (394 TOPS INT8 MXU + Algebraic Fused RMSNorm+INT8)",
            TensorDType::FP8 => "CUDA sm_89: Native PTX mma.m16n8k32.f16.e4m3 (660.6 TFLOPS) + cp.async | TPU: f8E4M3FN",
            TensorDType::Float16 => "Dense 128-bit float4/half4 + TensorCore / simdgroup_half8x8",
            TensorDType::BFloat16 => "Dense BF16 + TPU MXU (197 TFLOPS)",
            TensorDType::Float32 => "Dense FP32",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MatrixShape {
    pub rows: usize,
    pub cols: usize,
    pub dtype: TensorDType,
}

impl MatrixShape {
    pub fn bytes_f64(self) -> f64 {
        (self.rows as f64) * (self.cols as f64) * self.dtype.bytes_f64()
    }
    pub fn bytes(self) -> usize {
        self.bytes_f64().ceil() as usize
    }
}

#[derive(Debug, Clone)]
pub enum DataflowOp {
    RmsNorm { x: String, w: String },
    MatMul { a: String, b: String, weight_dtype: TensorDType },
    Rope { x: String },
    GqaAttention { q: String, k: String, v: String, q_dim: usize, kv_dim: usize },
    SwiGlu { gate: String, up: String },
    Add { a: String, b: String },
    Mul { a: String, b: String },
    Silu { x: String },
    Relu { x: String },
}

#[derive(Debug, Clone)]
pub struct DataflowNode {
    pub id: usize,
    pub out_var: String,
    pub op: DataflowOp,
    pub out_shape: MatrixShape,
}

#[derive(Debug, Clone)]
pub enum FusedStage {
    /// On-chip Horizontal 3-Way QKV Super-Fusion: `RMSNorm(x, nw) -> (Q = h @ w_q || K = h @ w_k || V = h @ w_v)`
    /// Fuses 4 ops into ONE horizontally concatenated `W_qkv [D, q_dim + 2*kv_dim]` stage (1x input read)!
    FusedRmsNormQkv {
        x: String,
        nw: String,
        w_q: String,
        w_k: String,
        w_v: String,
        out_q: String,
        out_k: String,
        out_v: String,
        seq: usize,
        in_dim: usize,
        q_dim: usize,
        kv_dim: usize,
        dtype: TensorDType,
        weight_dtype: TensorDType,
    },
    /// Fused RoPE + Grouped-Query FlashDecoding Attention (`Q[S, q_dim], K[S, kv_dim], V[S, kv_dim] -> [S, q_dim]`)
    FusedGqaAttention {
        q: String,
        k: String,
        v: String,
        out_var: String,
        seq: usize,
        q_dim: usize,
        kv_dim: usize,
        fused_rope: bool,
        dtype: TensorDType,
    },
    /// On-chip SRAM/SMEM Fused `RMSNorm(x, nw) -> DualMatMul(w_gate, w_up) -> SwiGLU`
    /// Eliminates BOTH the normalized activation buffer AND the separate gate/up buffers!
    FusedRmsNormGateUpSwiGlu {
        x: String,
        nw: String,
        w_gate: String,
        w_up: String,
        out_var: String,
        seq: usize,
        in_dim: usize,
        d_ff: usize,
        dtype: TensorDType,
        weight_dtype: TensorDType,
    },
    /// On-chip SRAM/SMEM Fused `RMSNorm(x, nw) -> MatMul(w)`
    FusedRmsNormMatMul {
        x: String,
        nw: String,
        w: String,
        out_var: String,
        seq: usize,
        in_dim: usize,
        out_dim: usize,
        dtype: TensorDType,
        weight_dtype: TensorDType,
    },
    /// Horizontally Fused Parallel Sibling MatMuls (`a @ w1 || a @ w2`) -> 1x input read!
    FusedDualMatMul {
        a: String,
        w1: String,
        w2: String,
        out1: String,
        out2: String,
        seq: usize,
        in_dim: usize,
        out_dim: usize,
        dtype: TensorDType,
        weight_dtype: TensorDType,
    },
    /// MatMul with optional in-register Residual Epilogue (`add(res, a @ b)`)
    MatMulEpilogue {
        a: String,
        b: String,
        residual: Option<String>,
        out_var: String,
        seq: usize,
        k: usize,
        n: usize,
        dtype: TensorDType,
        weight_dtype: TensorDType,
    },
    /// Unfused single op fallback
    Single(DataflowNode),
}

#[derive(Debug, Clone)]
pub struct RooflineEstimate {
    pub total_flops: f64,
    pub naive_bytes: f64,
    pub fused_bytes: f64,
    pub bytes_saved_pct: f64,
    pub arithmetic_intensity: f64,
    pub schedule_class: &'static str,
    pub m4_max_t_min_ms: f64,
    pub rtx4090_t_min_ms: f64,
    pub tpu_v5e_t_min_ms: f64,
}

#[derive(Debug, Clone)]
pub struct CompiledTensorGraph {
    pub fn_name: String,
    pub params: Vec<(String, MatrixShape)>,
    pub return_var: String,
    pub return_shape: MatrixShape,
    pub raw_nodes: Vec<DataflowNode>,
    pub stages: Vec<FusedStage>,
    pub roofline: RooflineEstimate,
    pub memory_plan: GraphMemoryPlan,
}

impl CompiledTensorGraph {
    fn is_row_bias(&self, name: &str, rows: usize) -> bool {
        let shape = self.params.iter().find(|(p, _)| p == name).map(|(_, s)| s)
            .or_else(|| self.raw_nodes.iter().find(|n| n.out_var == name).map(|n| &n.out_shape));
        rows > 1 && shape.is_some_and(|s| s.rows == 1)
    }
}

fn hlo_add_operand(
    g: &CompiledTensorGraph, out: &mut String, name: &str, rows: usize, cols: usize,
    dtype: TensorDType, fresh: &mut impl FnMut(&str) -> String,
) -> String {
    if !g.is_row_bias(name, rows) {
        return format!("%{name}");
    }
    let expanded = fresh("rowbias");
    let et = dtype.mlir_ty();
    out.push_str(&format!("    {expanded} = stablehlo.broadcast_in_dim %{name}, dims = [0, 1] : (tensor<1x{cols}x{et}>) -> tensor<{rows}x{cols}x{et}>\n"));
    expanded
}

fn parse_const_dim_ty(ty: &TypeExpr) -> Option<usize> {
    if let TypeExpr::Named { name, args, .. } = ty {
        if args.is_empty() {
            if let Ok(v) = name.parse::<usize>() {
                if v > 0 {
                    return Some(v);
                }
            }
        }
    }
    None
}

fn parse_dtype_type(ty: &TypeExpr) -> Option<TensorDType> {
    if let TypeExpr::Named { name, .. } = ty {
        match name.as_str() {
            "Float32" | "F32" => Some(TensorDType::Float32),
            "Float16" | "F16" => Some(TensorDType::Float16),
            "BFloat16" | "BF16" => Some(TensorDType::BFloat16),
            "FP8" | "Float8" | "F8E4M3" | "Float8E4M3" => Some(TensorDType::FP8),
            "Int8" | "I8" => Some(TensorDType::Int8),
            "Int4" | "I4" => Some(TensorDType::Int4),
            "Q8_0" => Some(TensorDType::Q8_0),
            "Q4_0" => Some(TensorDType::Q4_0),
            _ => None,
        }
    } else {
        None
    }
}

/// Extracts static dependent shape `(R, C, DType)` from `Matrix[R, C]` / `Matrix[R, C, Float16]` /
/// `Matrix[R, C, DType = BFloat16]`.
fn extract_matrix_shape(ty: &TypeExpr) -> Option<MatrixShape> {
    let TypeExpr::Named { name, args, .. } = ty else {
        return None;
    };
    if name != "Matrix" || args.len() < 2 {
        return None;
    }
    let rows = parse_const_dim_ty(&args[0])?;
    let cols = parse_const_dim_ty(&args[1])?;
    let mut dtype = TensorDType::Float32;
    for arg in &args[2..] {
        if let Some((kn, val_ty)) = arg.as_named_arg() {
            if kn == "DType" {
                dtype = parse_dtype_type(val_ty)?;
            }
        } else {
            dtype = parse_dtype_type(arg)?;
        }
    }
    Some(MatrixShape { rows, cols, dtype })
}

fn arg_ident(args: &[CallArg], idx: usize) -> Option<String> {
    match &args.get(idx)?.value.kind {
        ExprKind::Ident(s) => Some(s.clone()),
        _ => None,
    }
}

/// Extracts all declarative dependent-typed `@gpu.graph` tensor dataflow functions from `program`,
/// runs automatic horizontal + vertical SRAM + epilogue fusion, and computes physical silicon rooflines!
pub fn compile_tensor_graphs(program: &Program) -> Vec<CompiledTensorGraph> {
    let mut graphs = Vec::new();
    'functions: for item in &program.items {
        let Item::Fn(f) = item else { continue };
        if !f.attrs.iter().any(|a| a.name == "gpu.graph") {
            continue;
        }
        let mut params = Vec::new();
        let mut shapes: BTreeMap<String, MatrixShape> = BTreeMap::new();
        let mut all_matrix_params = !f.params.is_empty();
        for p in &f.params {
            if let Some(ms) = extract_matrix_shape(&p.ty) {
                params.push((p.name.clone(), ms));
                shapes.insert(p.name.clone(), ms);
            } else {
                all_matrix_params = false;
                break;
            }
        }
        if !all_matrix_params {
            continue;
        }

        let named = taut_syntax::graph_calls::named_graph_calls(f, |_| true);
        let f = named.as_ref().unwrap_or(f);
        let mut raw_nodes = Vec::new();
        let parse_op = |id: usize, expr: &Expr, out_var: String, shapes: &mut BTreeMap<String, MatrixShape>| -> Option<DataflowNode> {
            let ExprKind::Call { callee, args } = &expr.kind else { return None };
            let ExprKind::Ident(cname) = &callee.kind else { return None };
            match cname.as_str() {
                "tg_rmsnorm" | "rmsnorm" if args.len() >= 2 => {
                    let x = arg_ident(args, 0)?;
                    let w = arg_ident(args, 1)?;
                    let sx = *shapes.get(&x)?;
                    shapes.insert(out_var.clone(), sx);
                    Some(DataflowNode { id, out_var, op: DataflowOp::RmsNorm { x, w }, out_shape: sx })
                }
                "tg_matmul" | "matmul" | "tg_qmatmul" | "qmatmul" if args.len() >= 2 => {
                    let a = arg_ident(args, 0)?;
                    let b = arg_ident(args, 1)?;
                    let sa = *shapes.get(&a)?;
                    let sb = *shapes.get(&b)?;
                    if sa.cols != sb.rows { return None; }
                    let sout = MatrixShape { rows: sa.rows, cols: sb.cols, dtype: sa.dtype };
                    shapes.insert(out_var.clone(), sout);
                    Some(DataflowNode { id, out_var, op: DataflowOp::MatMul { a, b, weight_dtype: sb.dtype }, out_shape: sout })
                }
                "tg_rope" | "rope" if !args.is_empty() => {
                    let x = arg_ident(args, 0)?;
                    let sx = *shapes.get(&x)?;
                    shapes.insert(out_var.clone(), sx);
                    Some(DataflowNode { id, out_var, op: DataflowOp::Rope { x }, out_shape: sx })
                }
                "tg_gqa_attention" | "gqa_attention" if args.len() >= 3 => {
                    let q = arg_ident(args, 0)?;
                    let k = arg_ident(args, 1)?;
                    let v = arg_ident(args, 2)?;
                    let sq = *shapes.get(&q)?;
                    let sk = *shapes.get(&k)?;
                    let sv = *shapes.get(&v)?;
                    if sq.cols == 0 || sq.dtype != sk.dtype || sk.dtype != sv.dtype || sq.rows != sk.rows || sk.rows != sv.rows || sk.cols != sv.cols || sk.cols == 0 || sq.cols % sk.cols != 0 {
                        return None;
                    }
                    shapes.insert(out_var.clone(), sq);
                    Some(DataflowNode {
                        id,
                        out_var,
                        op: DataflowOp::GqaAttention { q, k, v, q_dim: sq.cols, kv_dim: sk.cols },
                        out_shape: sq,
                    })
                }
                "tg_swiglu" | "swiglu" if args.len() >= 2 => {
                    let gate = arg_ident(args, 0)?;
                    let up = arg_ident(args, 1)?;
                    let sg = *shapes.get(&gate)?;
                    if sg != *shapes.get(&up)? { return None; }
                    shapes.insert(out_var.clone(), sg);
                    Some(DataflowNode { id, out_var, op: DataflowOp::SwiGlu { gate, up }, out_shape: sg })
                }
                "tg_add" | "add" if args.len() >= 2 => {
                    let a = arg_ident(args, 0)?;
                    let b = arg_ident(args, 1)?;
                    let sa = *shapes.get(&a)?;
                    let sb = *shapes.get(&b)?;
                    if sa.cols != sb.cols || (sb.rows != sa.rows && sb.rows != 1) || sa.dtype != sb.dtype {
                        return None;
                    }
                    shapes.insert(out_var.clone(), sa);
                    Some(DataflowNode { id, out_var, op: DataflowOp::Add { a, b }, out_shape: sa })
                }
                "tg_mul" | "mul" if args.len() >= 2 => {
                    let a = arg_ident(args, 0)?;
                    let b = arg_ident(args, 1)?;
                    let sa = *shapes.get(&a)?;
                    shapes.insert(out_var.clone(), sa);
                    Some(DataflowNode { id, out_var, op: DataflowOp::Mul { a, b }, out_shape: sa })
                }
                "tg_silu" | "silu" if !args.is_empty() => {
                    let x = arg_ident(args, 0)?;
                    let sx = *shapes.get(&x)?;
                    shapes.insert(out_var.clone(), sx);
                    Some(DataflowNode { id, out_var, op: DataflowOp::Silu { x }, out_shape: sx })
                }
                "tg_relu" | "relu" if !args.is_empty() => {
                    let x = arg_ident(args, 0)?;
                    let sx = *shapes.get(&x)?;
                    shapes.insert(out_var.clone(), sx);
                    Some(DataflowNode { id, out_var, op: DataflowOp::Relu { x }, out_shape: sx })
                }
                _ => None,
            }
        };

        for stmt in &f.body.stmts {
            if let Stmt::Let { name, value, .. } = stmt {
                let id = raw_nodes.len();
                if let Some(node) = parse_op(id, value, name.clone(), &mut shapes) {
                    raw_nodes.push(node);
                }
            }
        }
        let mut return_var = raw_nodes.last().map(|n| n.out_var.clone()).unwrap_or_default();
        if let Some(tail) = &f.body.tail {
            match &tail.kind {
                ExprKind::Ident(s) => return_var = s.clone(),
                ExprKind::Call { .. } => {
                    let out_name = "__tg_out".to_string();
                    let id = raw_nodes.len();
                    if let Some(node) = parse_op(id, tail, out_name.clone(), &mut shapes) {
                        raw_nodes.push(node);
                        return_var = out_name;
                    } else {
                        continue 'functions;
                    }
                }
                _ => {}
            }
        }
        if raw_nodes.is_empty() {
            continue;
        }
        let return_shape = match shapes.get(&return_var) {
            Some(s) => *s,
            None => continue,
        };

        let stages = fuse_tensor_dataflow(&raw_nodes, &shapes, &return_var);
        let roofline = compute_roofline(&params, &raw_nodes, &stages, &shapes);
        let param_set: BTreeSet<String> = params.iter().map(|(n, _)| n.clone()).collect();
        let memory_plan = plan_graph_memory(&stages, &param_set, &return_var);
        graphs.push(CompiledTensorGraph {
            fn_name: f.name.clone(),
            params,
            return_var,
            return_shape,
            raw_nodes,
            stages,
            roofline,
            memory_plan,
        });
    }
    graphs
}

/// Compiler Pass 2: Automatic Horizontal (QKV 3-way & Gate||Up 2-way) + Vertical On-Chip SRAM + RoPE/GQA + Epilogue Fusion!
fn fuse_tensor_dataflow(nodes: &[DataflowNode], shapes: &BTreeMap<String, MatrixShape>, returned: &str) -> Vec<FusedStage> {
    let mut use_count: BTreeMap<String, usize> = BTreeMap::new();
    *use_count.entry(returned.to_owned()).or_default() += 1;
    for n in nodes {
        match &n.op {
            DataflowOp::RmsNorm { x, w } => { *use_count.entry(x.clone()).or_default() += 1; *use_count.entry(w.clone()).or_default() += 1; }
            DataflowOp::MatMul { a, b, .. } | DataflowOp::Add { a, b } | DataflowOp::Mul { a, b } => {
                *use_count.entry(a.clone()).or_default() += 1;
                *use_count.entry(b.clone()).or_default() += 1;
            }
            DataflowOp::GqaAttention { q, k, v, .. } => {
                *use_count.entry(q.clone()).or_default() += 1;
                *use_count.entry(k.clone()).or_default() += 1;
                *use_count.entry(v.clone()).or_default() += 1;
            }
            DataflowOp::SwiGlu { gate, up } => {
                *use_count.entry(gate.clone()).or_default() += 1;
                *use_count.entry(up.clone()).or_default() += 1;
            }
            DataflowOp::Rope { x } | DataflowOp::Silu { x } | DataflowOp::Relu { x } => {
                *use_count.entry(x.clone()).or_default() += 1;
            }
        }
    }

    let mut consumed = vec![false; nodes.len()];
    let mut stages = Vec::new();

    for i in 0..nodes.len() {
        if consumed[i] {
            continue;
        }
        // Pattern 0: Horizontal 3-Way QKV Super-Fusion!
        // `h = rmsnorm(x, nw)` -> `q = matmul(h, wq) || k = matmul(h, wk) || v = matmul(h, wv)`
        if let DataflowOp::RmsNorm { x, w: nw } = &nodes[i].op {
            let h_var = &nodes[i].out_var;
            let mut mm_indices = Vec::new();
            for j in (i + 1)..nodes.len() {
                if !consumed[j] {
                    if let DataflowOp::MatMul { a, .. } = &nodes[j].op {
                        if a == h_var {
                            mm_indices.push(j);
                        }
                    }
                }
            }
            if mm_indices.len() == 3 && use_count.get(h_var).copied().unwrap_or(0) == 3 {
                let (qi, ki, vi) = (mm_indices[0], mm_indices[1], mm_indices[2]);
                let (
                    DataflowOp::MatMul { b: wq, weight_dtype: wd_q, .. },
                    DataflowOp::MatMul { b: wk, weight_dtype: wd_k, .. },
                    DataflowOp::MatMul { b: wv, weight_dtype: wd_v, .. },
                ) = (&nodes[qi].op, &nodes[ki].op, &nodes[vi].op) else {
                    unreachable!()
                };
                if wd_q == wd_k && wd_k == wd_v && nodes[ki].out_shape.cols == nodes[vi].out_shape.cols {
                    let sx = shapes[x];
                    consumed[i] = true;
                    consumed[qi] = true;
                    consumed[ki] = true;
                    consumed[vi] = true;
                    stages.push(FusedStage::FusedRmsNormQkv {
                        x: x.clone(),
                        nw: nw.clone(),
                        w_q: wq.clone(),
                        w_k: wk.clone(),
                        w_v: wv.clone(),
                        out_q: nodes[qi].out_var.clone(),
                        out_k: nodes[ki].out_var.clone(),
                        out_v: nodes[vi].out_var.clone(),
                        seq: sx.rows,
                        in_dim: sx.cols,
                        q_dim: nodes[qi].out_shape.cols,
                        kv_dim: nodes[ki].out_shape.cols,
                        dtype: sx.dtype,
                        weight_dtype: *wd_q,
                    });
                    continue;
                }
            }
            // Pattern 1: Vertical + Horizontal Super-Fusion!
            // `h = rmsnorm(x, nw)` -> `g = matmul(h, w_gate)` || `u = matmul(h, w_up)` -> `a = swiglu(g, u)`
            if mm_indices.len() == 2 && use_count.get(h_var).copied().unwrap_or(0) == 2 {
                let g_idx = mm_indices[0];
                let u_idx = mm_indices[1];
                let g_var = nodes[g_idx].out_var.clone();
                let u_var = nodes[u_idx].out_var.clone();
                let mut swi_idx = None;
                for k in (u_idx + 1)..nodes.len() {
                    if !consumed[k] {
                        if let DataflowOp::SwiGlu { gate, up } = &nodes[k].op {
                            if ((gate == &g_var && up == &u_var) || (gate == &u_var && up == &g_var))
                                && matches!((&nodes[g_idx].op, &nodes[u_idx].op), (DataflowOp::MatMul { weight_dtype: a, .. }, DataflowOp::MatMul { weight_dtype: b, .. }) if a == b)
                                && use_count.get(gate) == Some(&1) && use_count.get(up) == Some(&1) {
                                swi_idx = Some(k);
                                break;
                            }
                        }
                    }
                }
                if let Some(sk) = swi_idx {
                    let DataflowOp::SwiGlu { gate, .. } = &nodes[sk].op else { unreachable!() };
                    let (g_idx, u_idx) = if gate == &g_var { (g_idx, u_idx) } else { (u_idx, g_idx) };
                    let (
                        DataflowOp::MatMul { b: wg, weight_dtype: wdt, .. },
                        DataflowOp::MatMul { b: wu, .. },
                    ) = (&nodes[g_idx].op, &nodes[u_idx].op) else {
                        unreachable!()
                    };
                    let sx = shapes[x];
                    let sg = nodes[g_idx].out_shape;
                    consumed[i] = true;
                    consumed[g_idx] = true;
                    consumed[u_idx] = true;
                    consumed[sk] = true;
                    stages.push(FusedStage::FusedRmsNormGateUpSwiGlu {
                        x: x.clone(),
                        nw: nw.clone(),
                        w_gate: wg.clone(),
                        w_up: wu.clone(),
                        out_var: nodes[sk].out_var.clone(),
                        seq: sx.rows,
                        in_dim: sx.cols,
                        d_ff: sg.cols,
                        dtype: sx.dtype,
                        weight_dtype: *wdt,
                    });
                    continue;
                }
            }
            // Pattern 2: Vertical On-Chip SRAM Fusion `rmsnorm(x, nw) -> matmul(h, w)`
            if mm_indices.len() == 1 && use_count.get(h_var).copied().unwrap_or(0) == 1 {
                let m_idx = mm_indices[0];
                if let DataflowOp::MatMul { b: wmat, weight_dtype: wdt, .. } = &nodes[m_idx].op {
                    let sx = shapes[x];
                    let sm = nodes[m_idx].out_shape;
                    consumed[i] = true;
                    consumed[m_idx] = true;
                    stages.push(FusedStage::FusedRmsNormMatMul {
                        x: x.clone(),
                        nw: nw.clone(),
                        w: wmat.clone(),
                        out_var: nodes[m_idx].out_var.clone(),
                        seq: sx.rows,
                        in_dim: sx.cols,
                        out_dim: sm.cols,
                        dtype: sx.dtype,
                        weight_dtype: *wdt,
                    });
                    continue;
                }
            }
        }

        // Pattern 2B: Fused RoPE(Q), RoPE(K) + GQA FlashDecoding Attention!
        if let DataflowOp::Rope { x: q_in } = &nodes[i].op {
            let rq_var = &nodes[i].out_var;
            if use_count.get(rq_var).copied().unwrap_or(0) == 1 {
                let mut paired_k: Option<(usize, String, String)> = None;
                let mut attn_idx: Option<(usize, String, usize, usize)> = None;
                for j in (i + 1)..nodes.len() {
                    if !consumed[j] {
                        if let DataflowOp::Rope { x: k_in } = &nodes[j].op {
                            if paired_k.is_none() && use_count.get(&nodes[j].out_var).copied().unwrap_or(0) == 1 {
                                paired_k = Some((j, k_in.clone(), nodes[j].out_var.clone()));
                            }
                        } else if let DataflowOp::GqaAttention { q, k, v, q_dim, kv_dim } = &nodes[j].op {
                            if q == rq_var {
                                if let Some((_, _, ref rk_var)) = paired_k {
                                    if k == rk_var && dense::head_width(*q_dim) == dense::head_width(*kv_dim) {
                                        attn_idx = Some((j, v.clone(), *q_dim, *kv_dim));
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
                if let (Some((kj, k_in, _)), Some((aj, v_in, q_dim, kv_dim))) = (paired_k, attn_idx) {
                    let sq = nodes[i].out_shape;
                    consumed[i] = true;
                    consumed[kj] = true;
                    consumed[aj] = true;
                    stages.push(FusedStage::FusedGqaAttention {
                        q: q_in.clone(),
                        k: k_in,
                        v: v_in,
                        out_var: nodes[aj].out_var.clone(),
                        seq: sq.rows,
                        q_dim,
                        kv_dim,
                        fused_rope: true,
                        dtype: sq.dtype,
                    });
                    continue;
                }
            }
        }
        if let DataflowOp::GqaAttention { q, k, v, q_dim, kv_dim } = &nodes[i].op {
            let sq = nodes[i].out_shape;
            consumed[i] = true;
            stages.push(FusedStage::FusedGqaAttention {
                q: q.clone(),
                k: k.clone(),
                v: v.clone(),
                out_var: nodes[i].out_var.clone(),
                seq: sq.rows,
                q_dim: *q_dim,
                kv_dim: *kv_dim,
                fused_rope: false,
                dtype: sq.dtype,
            });
            continue;
        }

        // Pattern 3: Horizontal Sibling MatMul Fusion (`a @ w1 || a @ w2`) + Epilogue Residual (`add(x, matmul)`)
        if let DataflowOp::MatMul { a, b, weight_dtype } = &nodes[i].op {
            let mm_out = &nodes[i].out_var;
            let mut sibling = None;
            for j in (i + 1)..nodes.len() {
                if !consumed[j] {
                    if let DataflowOp::MatMul { a: a2, b: b2, weight_dtype: wd2 } = &nodes[j].op {
                        if a2 == a && wd2 == weight_dtype && nodes[j].out_shape == nodes[i].out_shape {
                            sibling = Some((j, b2.clone()));
                            break;
                        }
                    }
                }
            }
            if let Some((j, w2)) = sibling {
                let sa = shapes[a];
                consumed[i] = true;
                consumed[j] = true;
                stages.push(FusedStage::FusedDualMatMul {
                    a: a.clone(),
                    w1: b.clone(),
                    w2,
                    out1: mm_out.clone(),
                    out2: nodes[j].out_var.clone(),
                    seq: sa.rows,
                    in_dim: sa.cols,
                    out_dim: nodes[i].out_shape.cols,
                    dtype: sa.dtype,
                    weight_dtype: *weight_dtype,
                });
                continue;
            }
            // Check Epilogue Residual Fusion: `out = add(res, mm_out)`
            let mut res_add = None;
            if use_count.get(mm_out).copied().unwrap_or(0) == 1 {
                for j in (i + 1)..nodes.len() {
                    if !consumed[j] {
                        if let DataflowOp::Add { a: x1, b: x2 } = &nodes[j].op {
                            if x1 == mm_out {
                                res_add = Some((j, x2.clone()));
                                break;
                            } else if x2 == mm_out && shapes[x1].rows == nodes[i].out_shape.rows {
                                res_add = Some((j, x1.clone()));
                                break;
                            }
                        }
                    }
                }
            }
            let sa = shapes[a];
            consumed[i] = true;
            if let Some((j, res_v)) = res_add {
                consumed[j] = true;
                stages.push(FusedStage::MatMulEpilogue {
                    a: a.clone(),
                    b: b.clone(),
                    residual: Some(res_v),
                    out_var: nodes[j].out_var.clone(),
                    seq: sa.rows,
                    k: sa.cols,
                    n: nodes[i].out_shape.cols,
                    dtype: sa.dtype,
                    weight_dtype: *weight_dtype,
                });
            } else {
                stages.push(FusedStage::MatMulEpilogue {
                    a: a.clone(),
                    b: b.clone(),
                    residual: None,
                    out_var: mm_out.clone(),
                    seq: sa.rows,
                    k: sa.cols,
                    n: nodes[i].out_shape.cols,
                    dtype: sa.dtype,
                    weight_dtype: *weight_dtype,
                });
            }
            continue;
        }

        consumed[i] = true;
        stages.push(FusedStage::Single(nodes[i].clone()));
    }
    stages
}

/// Compiler Pass 3: Physical Silicon Roofline & Schedule Estimator (Hardware Upper Bound!).
fn compute_roofline(
    _params: &[(String, MatrixShape)],
    raw_nodes: &[DataflowNode],
    stages: &[FusedStage],
    shapes: &BTreeMap<String, MatrixShape>,
) -> RooflineEstimate {
    let mut flops = 0.0_f64;
    let mut naive_bytes = 0.0_f64;
    let mut max_seq = 1usize;
    let mut uses_quant_int = false;
    let mut uses_fp8 = false;

    for n in raw_nodes {
        match &n.op {
            DataflowOp::RmsNorm { x, w } => {
                let sx = shapes[x];
                max_seq = max_seq.max(sx.rows);
                flops += 4.0 * (sx.rows * sx.cols) as f64;
                naive_bytes += sx.bytes_f64() + shapes[w].bytes_f64() + n.out_shape.bytes_f64();
            }
            DataflowOp::MatMul { a, b, weight_dtype } => {
                let sa = shapes[a];
                let sb = shapes[b];
                max_seq = max_seq.max(sa.rows);
                if matches!(weight_dtype, TensorDType::Int4 | TensorDType::Int8 | TensorDType::Q4_0 | TensorDType::Q8_0) {
                    uses_quant_int = true;
                }
                if *weight_dtype == TensorDType::FP8 {
                    uses_fp8 = true;
                }
                flops += 2.0 * (sa.rows * sa.cols * sb.cols) as f64;
                naive_bytes += sa.bytes_f64() + sb.bytes_f64() + n.out_shape.bytes_f64();
            }
            DataflowOp::Rope { x } => {
                let sx = shapes[x];
                flops += 4.0 * (sx.rows * sx.cols) as f64;
                naive_bytes += 2.0 * sx.bytes_f64();
            }
            DataflowOp::GqaAttention { q, k, v, q_dim, .. } => {
                let sq = shapes[q];
                max_seq = max_seq.max(sq.rows);
                flops += 4.0 * (sq.rows * sq.rows * q_dim) as f64;
                naive_bytes += sq.bytes_f64() + shapes[k].bytes_f64() + shapes[v].bytes_f64() + n.out_shape.bytes_f64();
            }
            DataflowOp::SwiGlu { gate, up } => {
                let sg = shapes[gate];
                flops += 5.0 * (sg.rows * sg.cols) as f64;
                naive_bytes += sg.bytes_f64() + shapes[up].bytes_f64() + n.out_shape.bytes_f64();
            }
            DataflowOp::Add { a, b } | DataflowOp::Mul { a, b } => {
                let sa = shapes[a];
                flops += (sa.rows * sa.cols) as f64;
                naive_bytes += sa.bytes_f64() + shapes[b].bytes_f64() + n.out_shape.bytes_f64();
            }
            DataflowOp::Silu { x } | DataflowOp::Relu { x } => {
                let sx = shapes[x];
                flops += 4.0 * (sx.rows * sx.cols) as f64;
                naive_bytes += sx.bytes_f64() + n.out_shape.bytes_f64();
            }
        }
    }

    let mut fused_bytes = 0.0_f64;
    for st in stages {
        match st {
            FusedStage::FusedRmsNormQkv { seq, in_dim, q_dim, kv_dim, dtype, weight_dtype, .. } => {
                let ab = dtype.bytes_f64();
                let wb = weight_dtype.bytes_f64();
                let qkv_cols = q_dim + 2 * kv_dim;
                fused_bytes += ((seq * in_dim + in_dim + seq * qkv_cols) as f64) * ab
                    + ((in_dim * qkv_cols) as f64) * wb;
            }
            FusedStage::FusedGqaAttention { seq, q_dim, kv_dim, dtype, .. } => {
                let ab = dtype.bytes_f64();
                fused_bytes += ((seq * (q_dim * 2 + kv_dim * 2)) as f64) * ab;
            }
            FusedStage::FusedRmsNormGateUpSwiGlu { seq, in_dim, d_ff, dtype, weight_dtype, .. } => {
                let ab = dtype.bytes_f64();
                let wb = weight_dtype.bytes_f64();
                fused_bytes += ((seq * in_dim + in_dim + seq * d_ff) as f64) * ab
                    + ((2 * in_dim * d_ff) as f64) * wb;
            }
            FusedStage::FusedRmsNormMatMul { seq, in_dim, out_dim, dtype, weight_dtype, .. } => {
                let ab = dtype.bytes_f64();
                let wb = weight_dtype.bytes_f64();
                fused_bytes += ((seq * in_dim + in_dim + seq * out_dim) as f64) * ab
                    + ((in_dim * out_dim) as f64) * wb;
            }
            FusedStage::FusedDualMatMul { seq, in_dim, out_dim, dtype, weight_dtype, .. } => {
                let ab = dtype.bytes_f64();
                let wb = weight_dtype.bytes_f64();
                fused_bytes += ((seq * in_dim + 2 * seq * out_dim) as f64) * ab
                    + ((2 * in_dim * out_dim) as f64) * wb;
            }
            FusedStage::MatMulEpilogue { seq, k, n, residual, dtype, weight_dtype, .. } => {
                let ab = dtype.bytes_f64();
                let wb = weight_dtype.bytes_f64();
                let res_b = residual.as_ref().map_or(0, |name| shapes[name].rows * n);
                fused_bytes += ((seq * k + res_b + seq * n) as f64) * ab + ((k * n) as f64) * wb;
            }
            FusedStage::Single(node) => {
                fused_bytes += node.out_shape.bytes_f64() * 2.0;
            }
        }
    }

    let saved = if naive_bytes > 0.0 {
        ((naive_bytes - fused_bytes).max(0.0) / naive_bytes) * 100.0
    } else {
        0.0
    };
    let ai = if fused_bytes > 0.0 { flops / fused_bytes } else { 0.0 };
    let schedule_class = if max_seq == 1 {
        "MEMORY-BOUND B=1 DECODE (Auto: SB8 uint4 lop3/half2 + Epilogue-RMSNorm + 1-Kernel Atomic LM_Argmax + Graph Capture)"
    } else if max_seq <= 4 {
        "SPECULATIVE VERIFY B=2..4 (Auto: Register-Direct Unpack-Once Q4 + Fused Batch RoPE+Causal GQA FlashAttn)"
    } else if max_seq <= 32 {
        "BATCH/SPECULATIVE VERIFY B=5..32 (Auto: Metal AMX / CUDA mma.m16n8k16 W4A16 + Adaptive Split-K + Fused Batch FlashGQA)"
    } else if uses_fp8 {
        "COMPUTE-BOUND FP8 (Auto: Ada sm_89 Native PTX mma.m16n8k32.f16.e4m3 660.6T + 3-Stage cp.async Swizzle)"
    } else if uses_quant_int {
        "COMPUTE-BOUND W4A8/W8A8 (Auto: TPU 394T INT8 MXU + Algebraic Fused RMSNorm+INT8 / W4A8_PACK i8-DMA)"
    } else {
        "COMPUTE-BOUND BF16/FP16 (Auto: Tensor Core / MXU Systolic Array MMA + Horizontal/Vertical Fusion)"
    };

    let tpu_peak_t = if uses_quant_int { 394.0 } else { 197.0 };
    let rtx_peak_t = if uses_fp8 { 660.0 } else { 330.0 };
    let t_ms = |bw_gbs: f64, peak_tflops: f64| -> f64 {
        let t_mem = (fused_bytes / (bw_gbs * 1e9)) * 1e3;
        let t_cmp = (flops / (peak_tflops * 1e12)) * 1e3;
        t_mem.max(t_cmp)
    };

    RooflineEstimate {
        total_flops: flops,
        naive_bytes,
        fused_bytes,
        bytes_saved_pct: saved,
        arithmetic_intensity: ai,
        schedule_class,
        m4_max_t_min_ms: t_ms(468.4, 54.0),
        rtx4090_t_min_ms: t_ms(1008.1, rtx_peak_t),
        tpu_v5e_t_min_ms: t_ms(819.0, tpu_peak_t),
    }
}

fn emit_rmsnorm_mlir(out: &mut String, x: &str, nw: &str, seq: usize, d: usize, dt: TensorDType, fresh: &mut dyn FnMut(&str) -> String) -> String {
    let et = dt.mlir_ty();
    let inv_d = 1.0 / (d as f64);
    let c_inv = fresh("invd");
    let c_eps = fresh("eps");
    out.push_str(&format!("    {} = stablehlo.constant dense<{:.10}> : tensor<{}xf32>\n", c_inv, inv_d, seq));
    out.push_str(&format!("    {} = stablehlo.constant dense<1.0e-5> : tensor<{}xf32>\n", c_eps, seq));
    let xf = if dt == TensorDType::Float32 {
        format!("%{}", x)
    } else {
        let t = fresh("xf");
        out.push_str(&format!("    {} = stablehlo.convert %{} : (tensor<{}x{}x{}>) -> tensor<{}x{}xf32>\n", t, x, seq, d, et, seq, d));
        t
    };
    let xsq = fresh("xsq");
    let ss = fresh("ss");
    let mean = fresh("mean");
    let v = fresh("var");
    let inv = fresh("inv");
    let invb = fresh("invb");
    let nw1d = fresh("nw1d");
    let nwf = fresh("nwf");
    let nwb = fresh("nwb");
    let xn = fresh("xn");
    let xnw = fresh("xnw");
    out.push_str(&format!("    {} = stablehlo.multiply {}, {} : tensor<{}x{}xf32>\n", xsq, xf, xf, seq, d));
    out.push_str(&format!("    {} = stablehlo.reduce({} init: %c0_f32) applies stablehlo.add across dimensions = [1] : (tensor<{}x{}xf32>, tensor<f32>) -> tensor<{}xf32>\n", ss, xsq, seq, d, seq));
    out.push_str(&format!("    {} = stablehlo.multiply {}, {} : tensor<{}xf32>\n", mean, ss, c_inv, seq));
    out.push_str(&format!("    {} = stablehlo.add {}, {} : tensor<{}xf32>\n", v, mean, c_eps, seq));
    out.push_str(&format!("    {} = stablehlo.rsqrt {} : tensor<{}xf32>\n", inv, v, seq));
    out.push_str(&format!("    {} = stablehlo.broadcast_in_dim {}, dims = [0] : (tensor<{}xf32>) -> tensor<{}x{}xf32>\n", invb, inv, seq, seq, d));
    out.push_str(&format!("    {} = stablehlo.reshape %{} : (tensor<1x{}x{}>) -> tensor<{}x{}>\n", nw1d, nw, d, et, d, et));
    if dt == TensorDType::Float32 {
        out.push_str(&format!("    {} = stablehlo.broadcast_in_dim {}, dims = [1] : (tensor<{}xf32>) -> tensor<{}x{}xf32>\n", nwb, nw1d, d, seq, d));
    } else {
        out.push_str(&format!("    {} = stablehlo.convert {} : (tensor<{}x{}>) -> tensor<{}xf32>\n", nwf, nw1d, d, et, d));
        out.push_str(&format!("    {} = stablehlo.broadcast_in_dim {}, dims = [1] : (tensor<{}xf32>) -> tensor<{}x{}xf32>\n", nwb, nwf, d, seq, d));
    }
    out.push_str(&format!("    {} = stablehlo.multiply {}, {} : tensor<{}x{}xf32>\n", xn, xf, invb, seq, d));
    out.push_str(&format!("    {} = stablehlo.multiply {}, {} : tensor<{}x{}xf32>\n", xnw, xn, nwb, seq, d));
    if dt == TensorDType::Float32 {
        xnw
    } else {
        let xb = fresh("xnb");
        out.push_str(&format!("    {} = stablehlo.convert {} : (tensor<{}x{}xf32>) -> tensor<{}x{}x{}>\n", xb, xnw, seq, d, seq, d, et));
        xb
    }
}

fn emit_w_dot_f32(out: &mut String, a_var: &str, w_var: &str, seq: usize, k: usize, n: usize, act_dt: TensorDType, w_dt: TensorDType, fresh: &mut dyn FnMut(&str) -> String) -> String {
    let aet = act_dt.mlir_ty();
    let wet = w_dt.mlir_ty();
    let res = fresh("dot");
    if w_dt.is_4bit() {
        // Auto W4A8 INT8 MXU lowering on TPU v5e-1 (394 TOPS vs 197T BF16, zero VPU float unpack!):
        //   1. Dynamic per-row INT8 quant on activation `a` -> `a_i8` + `a_scale`
        //   2. Pure integer sign-extension `i4 -> i8` on weights `w`
        //   3. Hardware 394 TOPS INT8 MXU `dot_general(a_i8, w_i8) -> i32` -> `f32 * a_scale`!
        let af = if act_dt == TensorDType::Float32 { a_var.to_string() } else {
            let t = fresh("af");
            out.push_str(&format!("    {} = stablehlo.convert {} : (tensor<{}x{}x{}>) -> tensor<{}x{}xf32>\n", t, a_var, seq, k, aet, seq, k));
            t
        };
        let c_neg = fresh("cneg");
        let c_127 = fresh("c127");
        let c_eps = fresh("ceps");
        let aabs = fresh("aabs");
        let amax = fresh("amax");
        let amax_s = fresh("amaxs");
        let inv_s = fresh("invs");
        let inv_sb = fresh("invsb");
        let a_sc = fresh("asc");
        let a_i8 = fresh("ai8");
        let w_i8 = fresh("wi8");
        let acc_i32 = fresh("acci32");
        let acc_f32 = fresh("accf32");
        let sc_f = fresh("scf");
        let sc_b = fresh("scb");
        out.push_str(&format!("    {} = stablehlo.constant dense<0.0> : tensor<f32>\n", c_neg));
        out.push_str(&format!("    {} = stablehlo.constant dense<127.0> : tensor<{}xf32>\n", c_127, seq));
        out.push_str(&format!("    {} = stablehlo.constant dense<1.0e-6> : tensor<{}xf32>\n", c_eps, seq));
        out.push_str(&format!("    {} = stablehlo.abs {} : tensor<{}x{}xf32>\n", aabs, af, seq, k));
        out.push_str(&format!("    {} = stablehlo.reduce({} init: {}) applies stablehlo.maximum across dimensions = [1] : (tensor<{}x{}xf32>, tensor<f32>) -> tensor<{}xf32>\n", amax, aabs, c_neg, seq, k, seq));
        out.push_str(&format!("    {} = stablehlo.add {}, {} : tensor<{}xf32>\n", amax_s, amax, c_eps, seq));
        out.push_str(&format!("    {} = stablehlo.divide {}, {} : tensor<{}xf32>\n", inv_s, c_127, amax_s, seq));
        out.push_str(&format!("    {} = stablehlo.broadcast_in_dim {}, dims = [0] : (tensor<{}xf32>) -> tensor<{}x{}xf32>\n", inv_sb, inv_s, seq, seq, k));
        out.push_str(&format!("    {} = stablehlo.multiply {}, {} : tensor<{}x{}xf32>\n", a_sc, af, inv_sb, seq, k));
        out.push_str(&format!("    {} = stablehlo.convert {} : (tensor<{}x{}xf32>) -> tensor<{}x{}xi8>\n", a_i8, a_sc, seq, k, seq, k));
        out.push_str(&format!("    {} = stablehlo.convert {} : (tensor<{}x{}x{}>) -> tensor<{}x{}xi8>\n", w_i8, w_var, k, n, wet, k, n));
        out.push_str(&format!("    {} = stablehlo.dot_general {}, {}, contracting_dims = [1] x [0] : (tensor<{}x{}xi8>, tensor<{}x{}xi8>) -> tensor<{}x{}xi32>\n", acc_i32, a_i8, w_i8, seq, k, k, n, seq, n));
        out.push_str(&format!("    {} = stablehlo.convert {} : (tensor<{}x{}xi32>) -> tensor<{}x{}xf32>\n", acc_f32, acc_i32, seq, n, seq, n));
        out.push_str(&format!("    {} = stablehlo.divide {}, {} : tensor<{}xf32>\n", sc_f, amax_s, c_127, seq));
        out.push_str(&format!("    {} = stablehlo.broadcast_in_dim {}, dims = [0] : (tensor<{}xf32>) -> tensor<{}x{}xf32>\n", sc_b, sc_f, seq, seq, n));
        out.push_str(&format!("    {} = stablehlo.multiply {}, {} : tensor<{}x{}xf32>\n", res, acc_f32, sc_b, seq, n));
    } else if w_dt != act_dt {
        let w_cast = fresh("wcast");
        out.push_str(&format!("    {} = stablehlo.convert {} : (tensor<{}x{}x{}>) -> tensor<{}x{}x{}>\n", w_cast, w_var, k, n, wet, k, n, aet));
        out.push_str(&format!("    {} = stablehlo.dot_general {}, {}, contracting_dims = [1] x [0] : (tensor<{}x{}x{}>, tensor<{}x{}x{}>) -> tensor<{}x{}xf32>\n", res, a_var, w_cast, seq, k, aet, k, n, aet, seq, n));
    } else {
        out.push_str(&format!("    {} = stablehlo.dot_general {}, {}, contracting_dims = [1] x [0] : (tensor<{}x{}x{}>, tensor<{}x{}x{}>) -> tensor<{}x{}xf32>\n", res, a_var, w_var, seq, k, aet, k, n, aet, seq, n));
    }
    res
}

pub(crate) fn gated_hlo(
    out: &mut String, fresh: &mut dyn FnMut(&str) -> String, x: &str, nw: &str,
    w_gate: &str, w_up: &str, out_var: &str, seq: usize, in_dim: usize, d_ff: usize,
    dtype: TensorDType, weight_dtype: TensorDType,
) {
    let et = dtype.mlir_ty();
    let wet = weight_dtype.mlir_ty();
    let h = emit_rmsnorm_mlir(out, x, nw, seq, in_dim, dtype, fresh);
    let w_gu = fresh("wgu");
    let gf = fresh("gate");
    let uf = fresh("up");
    let ng = fresh("ng");
    let eg = fresh("eg");
    let c1 = fresh("c1");
    let den = fresh("den");
    let silu = fresh("silu");
    let act = fresh("act");
    let dff2 = d_ff * 2;
    // True Horizontal MXU Weight Fusion: concat(w_gate, w_up) -> ONE wide systolic dot_general -> VMEM slice!
    out.push_str(&format!(
        "    {} = stablehlo.concatenate %{}, %{}, dim = 1 : (tensor<{}x{}x{}>, tensor<{}x{}x{}>) -> tensor<{}x{}x{}>\n",
        w_gu, w_gate, w_up, in_dim, d_ff, wet, in_dim, d_ff, wet, in_dim, dff2, wet
    ));
    let mut gu = emit_w_dot_f32(out, &h, &w_gu, seq, in_dim, dff2, dtype, weight_dtype, fresh);
    if et != "f32" {
        let rounded = fresh("gu_round");
        let wide = fresh("gu_wide");
        out.push_str(&format!("    {rounded} = stablehlo.convert {gu} : (tensor<{seq}x{dff2}xf32>) -> tensor<{seq}x{dff2}x{et}>\n    {wide} = stablehlo.convert {rounded} : (tensor<{seq}x{dff2}x{et}>) -> tensor<{seq}x{dff2}xf32>\n"));
        gu = wide;
    }
    out.push_str(&format!(
        "    {} = stablehlo.slice {} [0:{}, 0:{}] : (tensor<{}x{}xf32>) -> tensor<{}x{}xf32>\n",
        gf, gu, seq, d_ff, seq, dff2, seq, d_ff
    ));
    out.push_str(&format!(
        "    {} = stablehlo.slice {} [0:{}, {}:{}] : (tensor<{}x{}xf32>) -> tensor<{}x{}xf32>\n",
        uf, gu, seq, d_ff, dff2, seq, dff2, seq, d_ff
    ));
    out.push_str(&format!("    {} = stablehlo.constant dense<1.0> : tensor<{}x{}xf32>\n", c1, seq, d_ff));
    out.push_str(&format!("    {} = stablehlo.negate {} : tensor<{}x{}xf32>\n", ng, gf, seq, d_ff));
    out.push_str(&format!("    {} = stablehlo.exponential {} : tensor<{}x{}xf32>\n", eg, ng, seq, d_ff));
    out.push_str(&format!("    {} = stablehlo.add {}, {} : tensor<{}x{}xf32>\n", den, c1, eg, seq, d_ff));
    out.push_str(&format!("    {} = stablehlo.divide {}, {} : tensor<{}x{}xf32>\n", silu, gf, den, seq, d_ff));
    out.push_str(&format!("    {} = stablehlo.multiply {}, {} : tensor<{}x{}xf32>\n", act, silu, uf, seq, d_ff));
    if dtype == TensorDType::Float32 {
        out.push_str(&format!("    %{} = stablehlo.reshape {} : (tensor<{}x{}xf32>) -> tensor<{}x{}xf32>\n", out_var, act, seq, d_ff, seq, d_ff));
    } else {
        out.push_str(&format!("    %{} = stablehlo.convert {} : (tensor<{}x{}xf32>) -> tensor<{}x{}x{}>\n", out_var, act, seq, d_ff, seq, d_ff, et));
    }
}

/// Compiler Pass 4A: Emits directly executable **Google Cloud TPU / XLA StableHLO MLIR** from a
/// declarative dependent-typed `@gpu.graph` function (zero hand-written MLIR by the user!).
pub fn emit_tensor_graph_stablehlo(g: &CompiledTensorGraph) -> String {
    let mut out = String::new();
    let r = &g.roofline;
    out.push_str(&format!(
        "// Auto-Synthesized by Taut Declarative Tensor Dataflow Compiler (`@gpu.graph {}`)\n\
         // Roofline: FLOPs={:.3}G | Naive={:.2}MB -> Fused={:.2}MB (saved {:.1}%) | AI={:.1} FLOPs/B\n\
         // Schedule: {}\n\
         // Silicon Ceiling T_min: M4_Max={:.4}ms | RTX4090={:.4}ms | TPU_v5e={:.4}ms\n",
        g.fn_name,
        r.total_flops / 1e9,
        r.naive_bytes / 1e6,
        r.fused_bytes / 1e6,
        r.bytes_saved_pct,
        r.arithmetic_intensity,
        r.schedule_class,
        r.m4_max_t_min_ms,
        r.rtx4090_t_min_ms,
        r.tpu_v5e_t_min_ms,
    ));
    out.push_str(&g.memory_plan.format_plan_comment());

    let ps: Vec<String> = g
        .params
        .iter()
        .map(|(nm, sh)| format!("%{}: tensor<{}x{}x{}>", nm, sh.rows, sh.cols, sh.dtype.mlir_ty()))
        .collect();
    let ret_ty = format!(
        "tensor<{}x{}x{}>",
        g.return_shape.rows,
        g.return_shape.cols,
        g.return_shape.dtype.mlir_ty()
    );
    out.push_str(&format!("module @taut_tg_{} {{\n", g.fn_name));
    out.push_str(&format!("  func.func public @main({}) -> {} {{\n", ps.join(", "), ret_ty));
    out.push_str("    %c0_f32 = stablehlo.constant dense<0.0> : tensor<f32>\n");

    let mut tmp_seq = 0usize;
    let mut fresh = |pfx: &str| -> String {
        tmp_seq += 1;
        format!("%{}_{}", pfx, tmp_seq)
    };

    for st in &g.stages {
        match st {
            FusedStage::FusedRmsNormQkv { x, nw, w_q, w_k, w_v, out_q, out_k, out_v, seq, in_dim, q_dim, kv_dim, dtype, weight_dtype } => {
                let et = dtype.mlir_ty();
                let wet = weight_dtype.mlir_ty();
                let qkv_cols = q_dim + 2 * kv_dim;
                let h = emit_rmsnorm_mlir(&mut out, x, nw, *seq, *in_dim, *dtype, &mut fresh);
                let w_qkv = fresh("wqkv");
                // True 3-Way Horizontal MXU Weight Fusion: concat(w_q, w_k, w_v) -> ONE wide dot_general -> VMEM slice!
                out.push_str(&format!(
                    "    {} = stablehlo.concatenate %{}, %{}, %{}, dim = 1 : (tensor<{}x{}x{}>, tensor<{}x{}x{}>, tensor<{}x{}x{}>) -> tensor<{}x{}x{}>\n",
                    w_qkv, w_q, w_k, w_v, in_dim, q_dim, wet, in_dim, kv_dim, wet, in_dim, kv_dim, wet, in_dim, qkv_cols, wet
                ));
                let qkvf = emit_w_dot_f32(&mut out, &h, &w_qkv, *seq, *in_dim, qkv_cols, *dtype, *weight_dtype, &mut fresh);
                let qf = fresh("qf");
                let kf = fresh("kf");
                let vf = fresh("vf");
                out.push_str(&format!("    {} = stablehlo.slice {} [0:{}, 0:{}] : (tensor<{}x{}xf32>) -> tensor<{}x{}xf32>\n", qf, qkvf, seq, q_dim, seq, qkv_cols, seq, q_dim));
                out.push_str(&format!("    {} = stablehlo.slice {} [0:{}, {}:{}] : (tensor<{}x{}xf32>) -> tensor<{}x{}xf32>\n", kf, qkvf, seq, q_dim, q_dim + kv_dim, seq, qkv_cols, seq, kv_dim));
                out.push_str(&format!("    {} = stablehlo.slice {} [0:{}, {}:{}] : (tensor<{}x{}xf32>) -> tensor<{}x{}xf32>\n", vf, qkvf, seq, q_dim + kv_dim, qkv_cols, seq, qkv_cols, seq, kv_dim));
                for (src_f, dst_v, cols) in [(qf, out_q, *q_dim), (kf, out_k, *kv_dim), (vf, out_v, *kv_dim)] {
                    if *dtype == TensorDType::Float32 {
                        out.push_str(&format!("    %{} = stablehlo.reshape {} : (tensor<{}x{}xf32>) -> tensor<{}x{}xf32>\n", dst_v, src_f, seq, cols, seq, cols));
                    } else {
                        out.push_str(&format!("    %{} = stablehlo.convert {} : (tensor<{}x{}xf32>) -> tensor<{}x{}x{}>\n", dst_v, src_f, seq, cols, seq, cols, et));
                    }
                }
            }
            FusedStage::FusedGqaAttention { q, k, v, out_var, seq, q_dim, kv_dim, dtype, fused_rope } => {
                let prefix = fresh("attention");
                out.push_str(&Attention { name: "", seq: *seq, query: *q_dim, kv: *kv_dim,
                    ty: dtype.mlir_ty(), rope: *fused_rope, causal: true }
                    .stablehlo(q, k, v, out_var, prefix.trim_start_matches('%')));
            }
            FusedStage::FusedRmsNormGateUpSwiGlu { x, nw, w_gate, w_up, out_var, seq, in_dim, d_ff, dtype, weight_dtype } => {
                gated_hlo(&mut out, &mut fresh, x, nw, w_gate, w_up, out_var, *seq, *in_dim, *d_ff, *dtype, *weight_dtype);
            }
            FusedStage::FusedRmsNormMatMul { x, nw, w, out_var, seq, in_dim, out_dim, dtype, weight_dtype } => {
                let et = dtype.mlir_ty();
                let h = emit_rmsnorm_mlir(&mut out, x, nw, *seq, *in_dim, *dtype, &mut fresh);
                let w_ref = format!("%{}", w);
                let mf = emit_w_dot_f32(&mut out, &h, &w_ref, *seq, *in_dim, *out_dim, *dtype, *weight_dtype, &mut fresh);
                if *dtype == TensorDType::Float32 {
                    out.push_str(&format!("    %{} = stablehlo.reshape {} : (tensor<{}x{}xf32>) -> tensor<{}x{}xf32>\n", out_var, mf, seq, out_dim, seq, out_dim));
                } else {
                    out.push_str(&format!("    %{} = stablehlo.convert {} : (tensor<{}x{}xf32>) -> tensor<{}x{}x{}>\n", out_var, mf, seq, out_dim, seq, out_dim, et));
                }
            }
            FusedStage::FusedDualMatMul { a, w1, w2, out1, out2, seq, in_dim, out_dim, dtype, weight_dtype } => {
                let et = dtype.mlir_ty();
                let wet = weight_dtype.mlir_ty();
                let w12 = fresh("w12");
                let s1 = fresh("s1");
                let s2 = fresh("s2");
                let od2 = out_dim * 2;
                out.push_str(&format!(
                    "    {} = stablehlo.concatenate %{}, %{}, dim = 1 : (tensor<{}x{}x{}>, tensor<{}x{}x{}>) -> tensor<{}x{}x{}>\n",
                    w12, w1, w2, in_dim, out_dim, wet, in_dim, out_dim, wet, in_dim, od2, wet
                ));
                let a_ref = format!("%{}", a);
                let mm12 = emit_w_dot_f32(&mut out, &a_ref, &w12, *seq, *in_dim, od2, *dtype, *weight_dtype, &mut fresh);
                out.push_str(&format!("    {} = stablehlo.slice {} [0:{}, 0:{}] : (tensor<{}x{}xf32>) -> tensor<{}x{}xf32>\n", s1, mm12, seq, out_dim, seq, od2, seq, out_dim));
                out.push_str(&format!("    {} = stablehlo.slice {} [0:{}, {}:{}] : (tensor<{}x{}xf32>) -> tensor<{}x{}xf32>\n", s2, mm12, seq, out_dim, od2, seq, od2, seq, out_dim));
                for (sv, ov) in [(s1, out1), (s2, out2)] {
                    if *dtype == TensorDType::Float32 {
                        out.push_str(&format!("    %{} = stablehlo.reshape {} : (tensor<{}x{}xf32>) -> tensor<{}x{}xf32>\n", ov, sv, seq, out_dim, seq, out_dim));
                    } else {
                        out.push_str(&format!("    %{} = stablehlo.convert {} : (tensor<{}x{}xf32>) -> tensor<{}x{}x{}>\n", ov, sv, seq, out_dim, seq, out_dim, et));
                    }
                }
            }
            FusedStage::MatMulEpilogue { a, b, residual, out_var, seq, k, n, dtype, weight_dtype } => {
                let et = dtype.mlir_ty();
                let a_ref = format!("%{}", a);
                let b_ref = format!("%{}", b);
                let mf = emit_w_dot_f32(&mut out, &a_ref, &b_ref, *seq, *k, *n, *dtype, *weight_dtype, &mut fresh);
                let final_f32 = if let Some(rv) = residual {
                    let expanded = hlo_add_operand(g, &mut out, rv, *seq, *n, *dtype, &mut fresh);
                    let rf = if *dtype == TensorDType::Float32 {
                        expanded
                    } else {
                        let t = fresh("resf");
                        out.push_str(&format!("    {} = stablehlo.convert {} : (tensor<{}x{}x{}>) -> tensor<{}x{}xf32>\n", t, expanded, seq, n, et, seq, n));
                        t
                    };
                    let addf = fresh("add");
                    out.push_str(&format!("    {} = stablehlo.add {}, {} : tensor<{}x{}xf32>\n", addf, rf, mf, seq, n));
                    addf
                } else {
                    mf
                };
                if *dtype == TensorDType::Float32 {
                    out.push_str(&format!("    %{} = stablehlo.reshape {} : (tensor<{}x{}xf32>) -> tensor<{}x{}xf32>\n", out_var, final_f32, seq, n, seq, n));
                } else {
                    out.push_str(&format!("    %{} = stablehlo.convert {} : (tensor<{}x{}xf32>) -> tensor<{}x{}x{}>\n", out_var, final_f32, seq, n, seq, n, et));
                }
            }
            FusedStage::Single(node) => {
                let sh = node.out_shape;
                let ty = format!("tensor<{}x{}x{}>", sh.rows, sh.cols, sh.dtype.mlir_ty());
                match &node.op {
                    DataflowOp::Rope { x } => {
                        let prefix = fresh("rotary");
                        out.push_str(&dense::rope_hlo(x, &node.out_var, sh.rows, sh.cols, sh.dtype.mlir_ty(), prefix.trim_start_matches('%')));
                    }
                    DataflowOp::Add { a, b } => {
                        let rhs = hlo_add_operand(g, &mut out, b, sh.rows, sh.cols, sh.dtype, &mut fresh);
                        out.push_str(&format!("    %{} = stablehlo.add %{}, {} : {}\n",node.out_var,a,rhs,ty));
                    }
                    DataflowOp::Relu { x } if !sh.dtype.is_quantized_weight() => {
                        let zero = fresh("relu_zero");
                        let mask = fresh("relu_mask");
                        let mask_ty = format!("tensor<{}x{}xi1>", sh.rows, sh.cols);
                        out.push_str(&format!("    {zero} = stablehlo.constant dense<0.0> : {ty}\n"));
                        out.push_str(&format!("    {mask} = stablehlo.compare GT, %{x}, {zero}, FLOAT : ({ty}, {ty}) -> {mask_ty}\n"));
                        out.push_str(&format!("    %{} = stablehlo.select {mask}, %{x}, {zero} : {mask_ty}, {ty}\n", node.out_var));
                    }
                    DataflowOp::Mul { a, b } => out.push_str(&format!("    %{} = stablehlo.multiply %{}, %{} : {}\n", node.out_var, a, b, ty)),
                    _ => {}
                }
            }
        }
    }
    out.push_str(&format!("    return %{} : {}\n", g.return_var, ret_ty));
    out.push_str("  }\n}\n");
    out
}

// Standalone addition and ReLU remain stages when a matmul cannot absorb them.
fn emit_elementwise_stage(g: &CompiledTensorGraph, node: &DataflowNode, idx: usize, metal: bool) -> String {
    let shape = node.out_shape;
    if shape.dtype.is_quantized_weight() {
        return String::new();
    }
    if matches!(&node.op, DataflowOp::Rope { .. }) {
        let name = format!("{}_stage{idx}_rope", g.fn_name);
        let (target, ty) = if metal { (Target::Metal, shape.dtype.msl_ty()) } else { (Target::Cuda, shape.dtype.cuda_ty()) };
        return dense::rope_shader(target, &name, shape.rows, shape.cols, ty);
    }
    let (op, rhs, expression) = match &node.op {
        DataflowOp::Relu { .. } => ("relu", false, "((float)x[i] > 0.0f ? (float)x[i] : 0.0f)".to_string()),
        DataflowOp::Add { b, .. } => {
            let j = if g.is_row_bias(b, shape.rows) { format!("i % {}u", shape.cols) } else { "i".into() };
            ("add", true, format!("((float)x[i] + (float)y[{j}])"))
        }
        _ => return String::new(),
    };
    let entry = format!("{}_stage{idx}_{op}", g.fn_name);
    let count = shape.rows * shape.cols;
    if metal {
        let ty = shape.dtype.msl_ty();
        let second = if rhs { format!(", device const {ty}* y [[buffer(1)]]") } else { String::new() };
        let output = if rhs { 2 } else { 1 };
        format!("kernel void {entry}(device const {ty}* x [[buffer(0)]]{second}, device {ty}* out [[buffer({output})]], uint i [[thread_position_in_grid]]) {{\n    if (i < {count}u) out[i] = ({ty}){expression};\n}}\n")
    } else {
        let ty = shape.dtype.cuda_ty();
        let second = if rhs { format!(", const {ty}* y") } else { String::new() };
        format!("extern \"C\" __global__ void {entry}(const {ty}* x{second}, {ty}* out) {{\n    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;\n    if (i < {count}u) out[i] = ({ty}){expression};\n}}\n")
    }
}

/// Compiler Pass 4B: Emits Roofline-scheduled fused **NVIDIA CUDA C++** kernels from the same
/// declarative `@gpu.graph` function!
pub fn emit_tensor_graph_cuda(g: &CompiledTensorGraph) -> String {
    let r = &g.roofline;
    let mut out = format!(
        "// Auto-Synthesized by Taut Declarative Tensor Dataflow Compiler (`@gpu.graph {}`)\n\
         // Roofline: FLOPs={:.3}G | Naive={:.2}MB -> Fused={:.2}MB (saved {:.1}%) | AI={:.1} FLOPs/B\n\
         // Schedule: {}\n\
         // RTX 4090 Silicon Ceiling T_min: {:.4} ms\n",
        g.fn_name,
        r.total_flops / 1e9,
        r.naive_bytes / 1e6,
        r.fused_bytes / 1e6,
        r.bytes_saved_pct,
        r.arithmetic_intensity,
        r.schedule_class,
        r.rtx4090_t_min_ms,
    );
    out.push_str(&g.memory_plan.format_plan_comment());
    for (idx, st) in g.stages.iter().enumerate() {
        match st {
            FusedStage::FusedRmsNormQkv { seq, in_dim, q_dim, kv_dim, dtype, weight_dtype, .. } => {
                let ct = dtype.cuda_ty();
                let wt = weight_dtype.cuda_ty();
                let qkv_cols = q_dim + 2 * kv_dim;
                out.push_str(&format!(
                    "// Stage {idx}: Auto-Fused Horizontal 3-Way QKV + RMSNorm [{seq}x{in_dim} -> Q:{q_dim}, K:{kv_dim}, V:{kv_dim}]\n\
                     // Target Layout: {layout}\n\
                     // grid.y selects the token row, one warp projects one packed Q/K/V column.\n\
                     extern \"C\" __global__ void {fn_name}_stage{idx}_fused_norm_qkv(\n\
                         const {ct}* __restrict__ x, const {ct}* __restrict__ nw,\n\
                         const {wt}* __restrict__ w_qkv, {ct}* __restrict__ qkv_out, float /* reserved legacy argument */\n\
                     ) {{\n\
                         const uint32_t row = blockIdx.y, d = {in_dim}u;\n\
                         if (row >= {seq}u || blockIdx.z != 0u) return;\n\
                         const uint32_t tid = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);\n\
                         const uint32_t threads = blockDim.x * blockDim.y * blockDim.z;\n\
                         const uint32_t warp = tid / 32u, lane = tid % 32u, warps = (threads + 31u) / 32u;\n\
                         const uint32_t active = min(32u, threads - warp * 32u);\n\
                         const uint32_t mask = __activemask();\n\
                         const uint32_t col = blockIdx.x * warps + warp;\n\
                         __shared__ float sums[32];\n\
                         __shared__ float inverse;\n\
                         const size_t base = (size_t)row * d;\n\
                         float ss = 0.0f;\n\
                         for (uint32_t k = tid; k < d; k += threads) {{\n\
                             float v = (float)x[base + k];\n\
                             ss = fmaf(v, v, ss);\n\
                         }}\n\
                         for (uint32_t off = 16; off > 0; off >>= 1) {{\n\
                             float other = __shfl_down_sync(mask, ss, off);\n\
                             if (lane + off < active) ss += other;\n\
                         }}\n\
                         if (lane == 0) sums[warp] = ss;\n\
                         __syncthreads();\n\
                         if (tid == 0) {{\n\
                             float total = 0.0f;\n\
                             for (uint32_t w = 0; w < warps; ++w) total += sums[w];\n\
                             inverse = rsqrtf(total / (float)d + 1e-5f);\n\
                         }}\n\
                         __syncthreads();\n\
                         if (col >= {qkv_cols}u) return;\n\
                         float acc = 0.0f;\n\
                         for (uint32_t k = lane; k < d; k += active) {{\n\
                             {ct} h = ({ct})((float)x[base + k] * inverse * (float)nw[k]);\n\
                             acc = fmaf((float)h, (float)w_qkv[(size_t)col * d + k], acc);\n\
                         }}\n\
                         for (uint32_t off = 16; off > 0; off >>= 1) {{\n\
                             float other = __shfl_down_sync(mask, acc, off);\n\
                             if (lane + off < active) acc += other;\n\
                         }}\n\
                         if (lane == 0) qkv_out[(size_t)row * {qkv_cols}u + col] = ({ct})acc;\n\
                     }}\n\n",
                    layout = weight_dtype.target_layout_desc(),
                    fn_name = g.fn_name,
                ));
            }
            FusedStage::FusedGqaAttention { seq, q_dim, kv_dim, fused_rope, dtype, .. } => {
                let name = format!("{}_stage{idx}_gqa_flash_decode", g.fn_name);
                out.push_str(&Attention { name: &name, seq: *seq, query: *q_dim, kv: *kv_dim,
                    ty: dtype.cuda_ty(), rope: *fused_rope, causal: true }.shader(Target::Cuda, true));
            }
            FusedStage::FusedRmsNormGateUpSwiGlu { seq, in_dim, d_ff, dtype, weight_dtype, .. } => {
                let name = format!("{}_stage{idx}_fused_norm_swiglu", g.fn_name);
                out.push_str(&dense::swiglu(Target::Cuda, &name, *seq, *in_dim, *d_ff,
                    dtype.cuda_ty(), weight_dtype.cuda_ty(), false, false));
            }
            FusedStage::MatMulEpilogue { seq, k, n, residual, dtype, weight_dtype, .. } => {
                let ct = dtype.cuda_ty();
                let wt = weight_dtype.cuda_ty();
                let to_f = |e: &str| match dtype {
                    TensorDType::Float16 => format!("__half2float({})", e),
                    TensorDType::BFloat16 => format!("__bfloat162float({})", e),
                    _ => format!("(float)({})", e),
                };
                let w_to_f = |e: &str| match weight_dtype {
                    TensorDType::Float16 => format!("__half2float({})", e),
                    TensorDType::BFloat16 => format!("__bfloat162float({})", e),
                    _ => format!("(float)({})", e),
                };
                let from_f = |e: &str| match dtype {
                    TensorDType::Float16 => format!("__float2half({})", e),
                    TensorDType::BFloat16 => format!("__float2bfloat16({})", e),
                    _ => format!("({})({})", ct, e),
                };
                let res_param = if residual.is_some() { format!(", const {ct}* __restrict__ res") } else { String::new() };
                let res_add = if let Some(bias) = residual { format!("acc += {}; ", to_f(if g.is_row_bias(bias,*seq) { "res[col]" } else { "res[row * N + col]" })) } else { String::new() };
                out.push_str(&format!(
                    "// Stage {idx}: Auto-Fused MatMul{ep} [{seq}x{k} @ {k}x{n}] ({layout})\n\
                     extern \"C\" __global__ void {fn_name}_stage{idx}_matmul_epilogue(\n\
                         const {ct}* __restrict__ a, const {wt}* __restrict__ b{res_param}, {ct}* __restrict__ out\n\
                     ) {{\n\
                         uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;\n\
                         uint32_t row = blockIdx.y * blockDim.y + threadIdx.y;\n\
                         const uint32_t M = {seq}u, K = {k}u, N = {n}u;\n\
                         if (row < M && col < N) {{\n\
                             float acc = 0.0f;\n\
                             for (uint32_t kk = 0; kk < K; kk++) acc = fmaf({la}, {lb}, acc);\n\
                             {res_add}out[row * N + col] = {sout};\n\
                         }}\n\
                     }}\n\n",
                    ep = if residual.is_some() { " + Residual Epilogue" } else { "" },
                    layout = weight_dtype.target_layout_desc(),
                    fn_name = g.fn_name,
                    la = to_f("a[row * K + kk]"),
                    lb = w_to_f("b[kk * N + col]"),
                    sout = from_f("acc"),
                ));
            }
            FusedStage::Single(node) => out.push_str(&emit_elementwise_stage(g, node, idx, false)),
            _ => {}
        }
    }
    out
}

/// Compiler Pass 4C: Emits Roofline-scheduled fused **Apple Metal MSL** kernels from the same
/// declarative `@gpu.graph` function!
pub fn emit_tensor_graph_msl(g: &CompiledTensorGraph) -> String {
    let r = &g.roofline;
    let mut out = format!(
        "// Auto-Synthesized by Taut Declarative Tensor Dataflow Compiler (`@gpu.graph {}`)\n\
         // Roofline: FLOPs={:.3}G | Naive={:.2}MB -> Fused={:.2}MB (saved {:.1}%) | AI={:.1} FLOPs/B\n\
         // Schedule: {}\n\
         // Apple M4 Max Silicon Ceiling T_min: {:.4} ms\n",
        g.fn_name,
        r.total_flops / 1e9,
        r.naive_bytes / 1e6,
        r.fused_bytes / 1e6,
        r.bytes_saved_pct,
        r.arithmetic_intensity,
        r.schedule_class,
        r.m4_max_t_min_ms,
    );
    out.push_str(&g.memory_plan.format_plan_comment());
    for (idx, st) in g.stages.iter().enumerate() {
        match st {
            FusedStage::FusedRmsNormQkv { seq, in_dim, q_dim, kv_dim, dtype, weight_dtype, .. } => {
                let mt = dtype.msl_ty();
                let wt = weight_dtype.msl_ty();
                let qkv_cols = q_dim + 2 * kv_dim;
                out.push_str(&format!(
                    "// Stage {idx}: Auto-Fused Horizontal 3-Way QKV + RMSNorm [{seq}x{in_dim} -> {qkv_cols}] ({layout})\n\
                     // Dispatch sequence rows along group.y. Each SIMD group projects one column.\n\
                     // w_qkv stores contiguous input features per output column (Q, K, then V).\n\
                     kernel void {fn_name}_stage{idx}_fused_norm_qkv(\n\
                         device const {mt}* x [[buffer(0)]], device const {mt}* nw [[buffer(1)]],\n\
                         device const {wt}* w_qkv [[buffer(2)]], device {mt}* qkv_out [[buffer(3)]],\n\
                         uint3 group [[threadgroup_position_in_grid]], uint3 tg_size [[threads_per_threadgroup]],\n\
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],\n\
                         uint width [[threads_per_simdgroup]]\n\
                     ) {{\n\
                         uint threads = tg_size.x * tg_size.y * tg_size.z;\n\
                         uint groups = (threads + width - 1u) / width;\n\
                         uint row = group.y, col = group.x * groups + sg;\n\
                         if (row >= {seq}u || col >= {qkv_cols}u || group.z != 0u) return;\n\
                         uint stride = min(width, threads - sg * width);\n\
                         ulong x_base = (ulong)row * {in_dim}u, w_base = (ulong)col * {in_dim}u;\n\
                         float ss = 0.0f;\n\
                         for (uint k = lane; k < {in_dim}u; k += stride) {{\n\
                             float v = (float)x[x_base + k];\n\
                             ss = fma(v, v, ss);\n\
                         }}\n\
                         float inv = rsqrt(simd_sum(ss) / (float){in_dim}u + 1e-5f);\n\
                         float acc = 0.0f;\n\
                         for (uint k = lane; k < {in_dim}u; k += stride) {{\n\
                             {mt} h = ({mt})((float)x[x_base + k] * inv * (float)nw[k]);\n\
                             acc = fma((float)h, (float)w_qkv[w_base + k], acc);\n\
                         }}\n\
                         acc = simd_sum(acc);\n\
                         if (lane == 0) qkv_out[(ulong)row * {qkv_cols}u + col] = ({mt})acc;\n\
                     }}\n\n",
                    layout = weight_dtype.target_layout_desc(),
                    fn_name = g.fn_name,
                ));
            }
            FusedStage::FusedGqaAttention { seq, q_dim, kv_dim, fused_rope, dtype, .. } => {
                let name = format!("{}_stage{idx}_gqa_flash_decode", g.fn_name);
                out.push_str(&Attention { name: &name, seq: *seq, query: *q_dim, kv: *kv_dim,
                    ty: dtype.msl_ty(), rope: *fused_rope, causal: true }.shader(Target::Metal, true));
            }
            FusedStage::FusedRmsNormGateUpSwiGlu { seq, in_dim, d_ff, dtype, weight_dtype, .. } => {
                let name = format!("{}_stage{idx}_fused_norm_swiglu", g.fn_name);
                out.push_str(&dense::swiglu(Target::Metal, &name, *seq, *in_dim, *d_ff,
                    dtype.msl_ty(), weight_dtype.msl_ty(), false, false));
            }
            FusedStage::MatMulEpilogue { seq, k, n, residual, dtype, weight_dtype, .. } => {
                let mt = dtype.msl_ty();
                let wt = weight_dtype.msl_ty();
                let res_param = if residual.is_some() { format!(", device const {mt}* res [[buffer(3)]]") } else { String::new() };
                let out_idx = if residual.is_some() { 4 } else { 3 };
                let res_add = match residual { Some(bias) if g.is_row_bias(bias,*seq) => "acc += (float)res[col]; ", Some(_) => "acc += (float)res[row * N + col]; ", None => "" };
                out.push_str(&format!(
                    "// Stage {idx}: Auto-Fused SIMD-Group Cooperative MatMul{ep} [{seq}x{k} @ {k}x{n}] ({layout})\n\
                     kernel void {fn_name}_stage{idx}_matmul_epilogue(\n\
                         device const {mt}* a [[buffer(0)]], device const {wt}* b [[buffer(1)]]{res_param},\n\
                         device {mt}* out [[buffer({out_idx})]],\n\
                         uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]\n\
                     ) {{\n\
                         const uint M = {seq}u, K = {k}u, N = {n}u;\n\
                         uint row = tgid.y, col = tgid.x * 4u + sg;\n\
                         if (row < M && col < N) {{\n\
                             float acc = 0.0f;\n\
                             for (uint kk = lane; kk < K; kk += 32u) acc = fma((float)a[row * K + kk], (float)b[kk * N + col], acc);\n\
                             acc = simd_sum(acc);\n\
                             if (lane == 0) {{ {res_add}out[row * N + col] = ({mt})acc; }}\n\
                         }}\n\
                     }}\n\n",
                    ep = if residual.is_some() { " + Residual Epilogue" } else { "" },
                    layout = weight_dtype.target_layout_desc(),
                    fn_name = g.fn_name,
                ));
            }
            FusedStage::Single(node) => out.push_str(&emit_elementwise_stage(g, node, idx, true)),
            _ => {}
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_bias_uses_the_column_for_both_rows_in_every_exporter() {
        let src = "@gpu.graph pub fn linear(a Matrix[2,3], w Matrix[3,4], bias Matrix[1,4]) Matrix[2,4] { tg_add(tg_matmul(a,w),bias) }";
        let graphs = compile_tensor_graphs(&taut_syntax::parse(src).unwrap());
        let [g] = graphs.as_slice() else { panic!("expected one graph") };
        assert_eq!((g.return_shape.rows, g.return_shape.cols), (2, 4));
        assert!(emit_tensor_graph_stablehlo(g).contains("stablehlo.broadcast_in_dim %bias"));
        assert!(emit_tensor_graph_cuda(g).contains("res[col]"));
        assert!(emit_tensor_graph_msl(g).contains("res[col]"));
        let activated = src.replace("tg_add(tg_matmul(a,w),bias)", "tg_relu(tg_add(tg_matmul(a,w),bias))");
        let activated_graphs = compile_tensor_graphs(&taut_syntax::parse(&activated).unwrap());
        let activated = &activated_graphs[0];
        assert!(emit_tensor_graph_stablehlo(activated).contains("stablehlo.select"));
        assert!(emit_tensor_graph_cuda(activated).contains("linear_stage1_relu"));
        assert!(emit_tensor_graph_msl(activated).contains("linear_stage1_relu"));
        let wrong_width = src.replace("Matrix[1,4]", "Matrix[1,5]");
        assert!(compile_tensor_graphs(&taut_syntax::parse(&wrong_width).unwrap()).is_empty());
    }

    #[test]
    fn fuses_declarative_dependent_typed_llama3_ffn_to_stablehlo_cuda_and_msl() {
        let src = r#"
import std.nn.gpu
@gpu.graph("tensor_dataflow")
pub fn llama3_ffn(
    x      Matrix[32, 2048, BFloat16],
    nw     Matrix[1, 2048, BFloat16],
    w_gate Matrix[2048, 8192, BFloat16],
    w_up   Matrix[2048, 8192, BFloat16],
    w_down Matrix[8192, 2048, BFloat16],
) Matrix[32, 2048, BFloat16] {
    let h = tg_rmsnorm(x, nw)
    let g = tg_matmul(h, w_gate)
    let u = tg_matmul(h, w_up)
    let a = tg_swiglu(g, u)
    let d = tg_matmul(a, w_down)
    tg_add(x, d)
}
"#;
        let prog = taut_syntax::parse(src).expect("parse");
        let graphs = compile_tensor_graphs(&prog);
        assert_eq!(graphs.len(), 1);
        let g = &graphs[0];
        // 6 naive tensor ops automatically fused into ONLY 2 super-stages!
        assert_eq!(g.raw_nodes.len(), 6);
        assert_eq!(g.stages.len(), 2, "expected 6 ops -> 2 fused stages: {:?}", g.stages);
        assert!(matches!(g.stages[0], FusedStage::FusedRmsNormGateUpSwiGlu { seq: 32, in_dim: 2048, d_ff: 8192, .. }));
        assert!(matches!(g.stages[1], FusedStage::MatMulEpilogue { seq: 32, k: 8192, n: 2048, residual: Some(_), .. }));
        assert!(g.roofline.bytes_saved_pct > 2.0, "expected fusion memory savings");

        let shlo = emit_tensor_graph_stablehlo(g);
        assert!(shlo.contains("module @taut_tg_llama3_ffn"));
        assert!(shlo.contains("stablehlo.concatenate"));
        assert!(shlo.contains("stablehlo.dot_general"));
        assert!(shlo.contains("stablehlo.slice"));
        assert!(shlo.contains("stablehlo.rsqrt"));
        assert!(shlo.contains("TPU_v5e="));

        let cuda = emit_tensor_graph_cuda(g);
        assert!(cuda.contains("llama3_ffn_stage0_fused_norm_swiglu"));
        assert!(cuda.contains("llama3_ffn_stage1_matmul_epilogue"));

        let msl = emit_tensor_graph_msl(g);
        assert!(msl.contains("llama3_ffn_stage0_fused_norm_swiglu"));
        assert!(msl.contains("threadgroup float* sx [[threadgroup(0)]]"));
    }

    #[test]
    fn fuses_full_declarative_llama3_gqa_block_int4_to_w4a8_sb8_and_metal() {
        let src = r#"
import std.nn.gpu
@gpu.graph("tensor_dataflow")
pub fn llama3_block_w4(
    x      Matrix[1, 2048, DType = BFloat16],
    n1     Matrix[1, 2048, DType = BFloat16],
    w_q    Matrix[2048, 2048, DType = Int4],
    w_k    Matrix[2048, 512,  DType = Int4],
    w_v    Matrix[2048, 512,  DType = Int4],
    w_o    Matrix[2048, 2048, DType = Int4],
    n2     Matrix[1, 2048, DType = BFloat16],
    w_gate Matrix[2048, 8192, DType = Int4],
    w_up   Matrix[2048, 8192, DType = Int4],
    w_down Matrix[8192, 2048, DType = Int4],
) Matrix[1, 2048, DType = BFloat16] {
    let h1   = tg_rmsnorm(x, n1)
    let q    = tg_qmatmul(h1, w_q)
    let k    = tg_qmatmul(h1, w_k)
    let v    = tg_qmatmul(h1, w_v)
    let rq   = tg_rope(q)
    let rk   = tg_rope(k)
    let ctx  = tg_gqa_attention(rq, rk, v)
    let o    = tg_qmatmul(ctx, w_o)
    let res1 = tg_add(x, o)
    let h2   = tg_rmsnorm(res1, n2)
    let g    = tg_qmatmul(h2, w_gate)
    let u    = tg_qmatmul(h2, w_up)
    let a    = tg_swiglu(g, u)
    let d    = tg_qmatmul(a, w_down)
    tg_add(res1, d)
}
"#;
        let prog = taut_syntax::parse(src).expect("parse");
        let graphs = compile_tensor_graphs(&prog);
        assert_eq!(graphs.len(), 1);
        let g = &graphs[0];
        // 15 naive Transformer block ops automatically collapse into ONLY 5 hardware super-stages!
        assert_eq!(g.raw_nodes.len(), 15);
        assert_eq!(g.stages.len(), 5, "expected 15 ops -> 5 super-stages: {:?}", g.stages);
        assert!(matches!(g.stages[0], FusedStage::FusedRmsNormQkv { q_dim: 2048, kv_dim: 512, weight_dtype: TensorDType::Int4, .. }));
        assert!(matches!(g.stages[1], FusedStage::FusedGqaAttention { q_dim: 2048, kv_dim: 512, fused_rope: true, .. }));
        assert!(matches!(g.stages[2], FusedStage::MatMulEpilogue { k: 2048, n: 2048, residual: Some(_), weight_dtype: TensorDType::Int4, .. }));
        assert!(matches!(g.stages[3], FusedStage::FusedRmsNormGateUpSwiGlu { in_dim: 2048, d_ff: 8192, weight_dtype: TensorDType::Int4, .. }));
        assert!(matches!(g.stages[4], FusedStage::MatMulEpilogue { k: 8192, n: 2048, residual: Some(_), weight_dtype: TensorDType::Int4, .. }));

        // TPU StableHLO automatically lowers Int4 -> W4A8 INT8 MXU (i4 -> i8 -> i32, 394 TOPS!) + GQA concat!
        let shlo = emit_tensor_graph_stablehlo(g);
        assert!(shlo.contains("xi4) -> tensor<2048x3072xi8>") || shlo.contains("xi4>) -> tensor<2048x3072xi8>"));
        assert!(shlo.contains("-> tensor<1x3072xi32>"));
        assert!(shlo.contains("stablehlo.concatenate %w_q, %w_k, %w_v, dim = 1"));

        // CUDA & Metal automatically emit QKV + RoPE/GQA FlashDecode + SB8 layout guidance!
        let cuda = emit_tensor_graph_cuda(g);
        assert!(cuda.contains("llama3_block_w4_stage0_fused_norm_qkv"));
        assert!(cuda.contains("llama3_block_w4_stage1_gqa_flash_decode"));
        assert!(cuda.contains("Q4_0_SB8"));

        let msl = emit_tensor_graph_msl(g);
        assert!(msl.contains("llama3_block_w4_stage0_fused_norm_qkv"));
        assert!(msl.contains("llama3_block_w4_stage1_gqa_flash_decode"));
    }
}
