//! Integration & Numerical Parity Tests for:
//! 1. `@gpu.graph` Cross-Operator Buffer Liveness & Reuse Planner (`GraphMemoryPlan`)
//! 2. Tile-IR Architecture-Aware Shared-Memory Auto-Tiling (`AutoTilePlan`) across
//!    Apple Metal, NVIDIA CUDA, AMD ROCm, and Vulkan SPIR-V!

use taut_gpu::tensor_graph::{
    compile_tensor_graphs, emit_tensor_graph_cuda, emit_tensor_graph_msl,
    emit_tensor_graph_stablehlo,
};
use taut_gpu::tile_ir::auto_tile::{
    GpuArchProfile, emit_tiled_gemm_kernel, plan_auto_tile, simulate_tiled_flash_attention,
    simulate_tiled_gemm,
};
use taut_syntax::parse;

#[test]
fn gpu_graph_memory_plan_reuses_disjoint_intermediate_buffers_zero_conflicts() {
    // Full Llama-style Transformer block with multiple sequential fused stages:
    // Stage 0: RMSNorm + QKV (produces q, k, v)
    // Stage 1: RoPE + GQA Attention (consumes q, k, v -> produces attn_out)
    // Stage 2: OutProj + Residual (consumes attn_out -> produces h1; q/k/v/attn_out dead!)
    // Stage 3: RMSNorm + Gate||Up + SwiGLU (consumes h1 -> produces ffn_mid; REUSES dead slots!)
    // Stage 4: DownProj + Residual (consumes ffn_mid, h1 -> final return!)
    let src = r#"
@gpu.graph
pub fn llama_block_reuse(
    x Matrix[32, 256, Float16],
    nw1 Matrix[1, 256, Float16],
    wq Matrix[256, 256, Float16],
    wk Matrix[256, 128, Float16],
    wv Matrix[256, 128, Float16],
    wo Matrix[256, 256, Float16],
    nw2 Matrix[1, 256, Float16],
    w_gate Matrix[256, 512, Float16],
    w_up Matrix[256, 512, Float16],
    w_down Matrix[512, 256, Float16]
) Matrix[32, 256, Float16] {
    let n1 = tg_rmsnorm(x, nw1)
    let q0 = tg_matmul(n1, wq)
    let k0 = tg_matmul(n1, wk)
    let v = tg_matmul(n1, wv)
    let q = tg_rope(q0)
    let k = tg_rope(k0)
    let attn = tg_gqa_attention(q, k, v)
    let o = tg_matmul(attn, wo)
    let h1 = tg_add(x, o)
    let n2 = tg_rmsnorm(h1, nw2)
    let g = tg_matmul(n2, w_gate)
    let u = tg_matmul(n2, w_up)
    let mid = tg_swiglu(g, u)
    let d = tg_matmul(mid, w_down)
    tg_add(h1, d)
}
"#;
    let prog = parse(src).expect("parse @gpu.graph");
    let graphs = compile_tensor_graphs(&prog);
    assert_eq!(graphs.len(), 1);
    let g = &graphs[0];
    let plan = &g.memory_plan;

    // 1. Formal zero-aliasing-conflict proof MUST succeed!
    plan.verify_no_conflicts()
        .expect("GraphMemoryPlan must have zero overlapping live intervals in shared slots");

    // 2. Multiple intermediate buffers must exist and be actively pooled/reused!
    assert!(
        plan.lifetimes.len() >= 4,
        "expected >= 4 intermediate buffers across stages, got {:?}",
        plan.lifetimes
    );
    assert!(
        plan.reused_buffer_count >= 1,
        "expected >= 1 reused buffer slot across sequential transformer stages, got plan: {:?}",
        plan
    );
    assert!(
        plan.pooled_arena_bytes < plan.naive_intermediate_bytes,
        "pooled arena ({}B) must be strictly smaller than naive ({}B)",
        plan.pooled_arena_bytes,
        plan.naive_intermediate_bytes
    );
    assert!(
        plan.pooled_arena_bytes >= plan.peak_live_bytes,
        "pooled arena ({}B) must be >= peak_live ({}B)",
        plan.pooled_arena_bytes,
        plan.peak_live_bytes
    );
    assert!(plan.bytes_saved_pct() > 15.0);

    // 3. All 3 backend emitters surface the GraphMemoryPlan!
    let msl = emit_tensor_graph_msl(g);
    let cuda = emit_tensor_graph_cuda(g);
    let hlo = emit_tensor_graph_stablehlo(g);
    assert!(msl.contains("GraphMemoryPlan:") && msl.contains("arena_slot[0]"));
    assert!(cuda.contains("GraphMemoryPlan:") && cuda.contains("arena_slot[0]"));
    assert!(hlo.contains("GraphMemoryPlan:") && hlo.contains("arena_slot[0]"));
}

#[test]
fn auto_tile_cross_backend_smem_budgets_shaders_and_gemm_numerical_parity() {
    // Test both aligned (64x64x64) and awkward non-divisible edge shape (37x53x41)!
    for &(m, k, n) in &[(64usize, 64usize, 64usize), (37, 53, 41)] {
        let a: Vec<f32> = (0..m * k)
            .map(|i| (((i * 17 + 3) % 29) as f32 - 14.0) * 0.05)
            .collect();
        let b: Vec<f32> = (0..k * n)
            .map(|i| (((i * 13 + 7) % 23) as f32 - 11.0) * 0.05)
            .collect();

        // Exact FP64 reference GEMM
        let mut ref_c = vec![0.0f64; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut acc = 0.0f64;
                for t in 0..k {
                    acc += (a[r * k + t] as f64) * (b[t * n + c] as f64);
                }
                ref_c[r * n + c] = acc;
            }
        }

        for arch in GpuArchProfile::all() {
            let plan = plan_auto_tile(arch, m, k, n, 4, false, false);
            assert!(
                plan.smem_bytes <= arch.max_smem_bytes(),
                "{:?} exceeded SMEM budget: {} > {}",
                arch,
                plan.smem_bytes,
                arch.max_smem_bytes()
            );
            assert!(plan.threads_per_group <= arch.max_threads_per_group());
            assert!(plan.occupancy_groups_per_cu >= 1);
            assert!(plan.flops_per_byte > 0.0);

            // Verify bank-conflict-free padding eliminated power-of-two 32-bank collisions
            let stride_a_bytes = (plan.schedule.bk + plan.smem_pad) * plan.elem_bytes;
            assert_ne!(
                stride_a_bytes % (arch.smem_banks() * 4),
                0,
                "{:?} shared-memory stride {}B still collides on 32-bank cycle",
                arch,
                stride_a_bytes
            );

            // Verify target-specific shader emission
            let src = emit_tiled_gemm_kernel(&plan, "taut_gemm_tiled");
            match arch {
                GpuArchProfile::AppleMetal => {
                    assert!(src.contains("threadgroup float sA[") && src.contains("threadgroup_barrier"));
                }
                GpuArchProfile::NvidiaCudaAmperePlus => {
                    assert!(src.contains("__shared__ float sA[") && src.contains("__syncthreads()"));
                }
                GpuArchProfile::AmdRocmCdnaRdna => {
                    assert!(src.contains("<hip/hip_runtime.h>") && src.contains("__shared__ float ldsA["));
                }
                GpuArchProfile::VulkanSpirvPortable => {
                    assert!(src.contains("#version 450") && src.contains("shared float sA[") && src.contains("barrier();"));
                }
            }

            // Verify cross-backend numerical parity against exact FP64 reference!
            let tiled_c = simulate_tiled_gemm(&plan, &a, &b, m, k, n);
            let mut max_err = 0.0f64;
            for i in 0..m * n {
                let err = ((tiled_c[i] as f64) - ref_c[i]).abs();
                if err > max_err {
                    max_err = err;
                }
            }
            assert!(
                max_err < 1e-4,
                "{:?} tiled GEMM ({m}x{k}x{n}, tile={}x{}x{}) numerical drift too large: {max_err}",
                arch,
                plan.schedule.bm,
                plan.schedule.bn,
                plan.schedule.bk
            );
        }
    }
}

#[test]
fn auto_tile_flash_attention_cross_backend_numerical_parity() {
    let seq = 45usize; // Non-power-of-two sequence length!
    let head_dim = 32usize;
    let q: Vec<f32> = (0..seq * head_dim)
        .map(|i| (((i * 19 + 5) % 31) as f32 - 15.0) * 0.06)
        .collect();
    let k: Vec<f32> = (0..seq * head_dim)
        .map(|i| (((i * 11 + 2) % 27) as f32 - 13.0) * 0.06)
        .collect();
    let v: Vec<f32> = (0..seq * head_dim)
        .map(|i| (((i * 7 + 9) % 25) as f32 - 12.0) * 0.06)
        .collect();

    // Exact FP64 attention reference: softmax(Q K^T / sqrt(d)) V
    let scale = 1.0f64 / (head_dim as f64).sqrt();
    let mut ref_out = vec![0.0f64; seq * head_dim];
    for r in 0..seq {
        let mut scores = vec![0.0f64; seq];
        let mut max_s = f64::NEG_INFINITY;
        for c in 0..seq {
            let mut dot = 0.0f64;
            for d in 0..head_dim {
                dot += (q[r * head_dim + d] as f64) * (k[c * head_dim + d] as f64);
            }
            scores[c] = dot * scale;
            if scores[c] > max_s {
                max_s = scores[c];
            }
        }
        let mut denom = 0.0f64;
        let mut probs = vec![0.0f64; seq];
        for c in 0..seq {
            probs[c] = (scores[c] - max_s).exp();
            denom += probs[c];
        }
        for d in 0..head_dim {
            let mut acc = 0.0f64;
            for c in 0..seq {
                acc += (probs[c] / denom) * (v[c * head_dim + d] as f64);
            }
            ref_out[r * head_dim + d] = acc;
        }
    }

    for arch in GpuArchProfile::all() {
        let plan = plan_auto_tile(arch, seq, head_dim, seq, 2, true, false);
        assert!(plan.is_flash_attention);
        assert!(plan.smem_bytes <= arch.max_smem_bytes());
        assert!(plan.occupancy_groups_per_cu >= 1);

        let tiled = simulate_tiled_flash_attention(&plan, &q, &k, &v, seq, head_dim);
        let mut max_err = 0.0f64;
        for i in 0..seq * head_dim {
            let err = ((tiled[i] as f64) - ref_out[i]).abs();
            if err > max_err {
                max_err = err;
            }
        }
        assert!(
            max_err < 1e-4,
            "{:?} tiled FlashAttention numerical drift too large: {max_err}",
            arch
        );
    }
}
