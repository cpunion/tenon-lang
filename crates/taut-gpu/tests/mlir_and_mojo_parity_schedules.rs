use taut_gpu::tile_ir::emit_mlir::{
    emit_hopper_blackwell_wgmma_tma_ptx, emit_program_mlir, select_mojo_parity_tile_schedule,
    GpuArchTarget,
};
use taut_gpu::tile_ir::GpuOptConfig;

#[test]
fn mojo_parity_tile_scheduler_respects_hardware_smem_and_reg_budgets_across_all_5_arches() {
    let arches = [
        GpuArchTarget::AppleM4Metal,
        GpuArchTarget::NvidiaAdaSm89,
        GpuArchTarget::NvidiaHopperSm90,
        GpuArchTarget::NvidiaBlackwellSm100,
        GpuArchTarget::AmdCdna3Gfx942,
    ];
    for arch in arches {
        for &(m, n, k) in &[(16, 16, 64), (128, 128, 128), (2048, 2048, 2048)] {
            let sched = select_mojo_parity_tile_schedule(m, n, k, arch);
            assert!(
                sched.smem_bytes <= arch.max_smem_bytes(),
                "{:?} exceeded smem budget: {} > {}",
                arch,
                sched.smem_bytes,
                arch.max_smem_bytes()
            );
            assert!(sched.consumer_regs <= 255);
            assert!(sched.num_stages >= 2);
        }
    }
    let sm90 = select_mojo_parity_tile_schedule(2048, 2048, 2048, GpuArchTarget::NvidiaHopperSm90);
    assert!(sm90.warp_specialized);
    assert!(sm90.mma_inst.contains("wgmma.mma_async"));
    assert!(sm90.async_copy_inst.contains("cp.async.bulk.tensor.2d"));

    let sm100 =
        select_mojo_parity_tile_schedule(2048, 2048, 2048, GpuArchTarget::NvidiaBlackwellSm100);
    assert!(sm100.warp_specialized);
    assert!(sm100.mma_inst.contains("tcgen05.mma"));
}

#[test]
fn emits_hopper_wgmma_and_blackwell_tcgen05_tma_warp_specialized_ptx() {
    let ptx90 = emit_hopper_blackwell_wgmma_tma_ptx(
        "gemm_2048",
        2048,
        2048,
        2048,
        GpuArchTarget::NvidiaHopperSm90,
    );
    assert!(ptx90.contains(".target sm_90a"));
    assert!(ptx90.contains("setmaxnreg.inc.sync.aligned.u32"));
    assert!(ptx90.contains("setmaxnreg.dec.sync.aligned.u32"));
    assert!(ptx90.contains("wgmma.mma_async.sync.aligned"));
    assert!(ptx90.contains("cp.async.bulk.tensor.2d"));

    let ptx100 = emit_hopper_blackwell_wgmma_tma_ptx(
        "gemm_2048",
        2048,
        2048,
        2048,
        GpuArchTarget::NvidiaBlackwellSm100,
    );
    assert!(ptx100.contains(".target sm_100a"));
    assert!(ptx100.contains("tcgen05.mma.cta_group::1.kind::f16"));
}

#[test]
fn emits_valid_pluggable_mlir_linalg_and_gpu_dialects_from_taut_gpu_graph() {
    let src = r#"
import std.nn.gpu

@gpu.graph("tensor_dataflow")
pub fn mlp_block(
    x Matrix[128, 256, Float32],
    w Matrix[256, 256, Float32],
    b Matrix[128, 256, Float32],
) Matrix[128, 256, Float32] {
    let m1 = tg_matmul(x, w)
    let a1 = tg_add(m1, b)
    tg_relu(a1)
}
"#;
    let prog = taut_syntax::parse(src).expect("parse @gpu.graph");
    let mlir = emit_program_mlir(&prog, GpuOptConfig::stage1(), GpuArchTarget::NvidiaHopperSm90);
    assert!(mlir.contains("module @taut_mlp_block"), "missing module:\n{mlir}");
    assert!(mlir.contains("func.func @mlp_block("), "missing func:\n{mlir}");
    assert!(mlir.contains("linalg.matmul"), "missing linalg.matmul:\n{mlir}");
    assert!(mlir.contains("linalg.generic"), "missing linalg.generic:\n{mlir}");
    assert!(mlir.contains("arith.maximumf"), "missing relu maximumf:\n{mlir}");
    assert!(mlir.contains("gpu.module @taut_gpu_schedule"), "missing gpu.module:\n{mlir}");
    assert!(mlir.contains("wgmma.mma_async"), "missing hopper mma attr:\n{mlir}");
}
