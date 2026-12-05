//! Architecture-Aware Shared-Memory Auto-Tiling & Cross-Backend Emitter (`auto_tile`).
//!
//! Selects optimal `(BM, BN, BK)` tile dimensions, bank-conflict-free shared memory padding,
//! double-buffering, and threadgroup/workgroup occupancy across 4 GPU hardware targets:
//!   - Apple Silicon Metal (`AppleMetal`: 32 KB threadgroup memory, SIMD32, 32 banks)
//!   - NVIDIA CUDA Ampere/Ada/Hopper (`NvidiaCudaAmperePlus`: 96 KB dynamic SMEM, warp32, 32 banks)
//!   - AMD ROCm CDNA/RDNA (`AmdRocmCdnaRdna`: 64 KB LDS, wave64, 32 banks)
//!   - Portable Vulkan SPIR-V / GLSL Compute (`VulkanSpirvPortable`: 32 KB workgroup shared memory)
//!
//! Also provides exact tiled shared-memory CPU reference simulators (`simulate_tiled_gemm` and
//! `simulate_tiled_flash_attention`) to verify cross-backend numerical parity on aligned and
//! non-divisible shapes!

use super::fusion::TileSchedule;

/// Hardware architectural profile governing shared memory budget, wave width & bank-conflict padding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuArchProfile {
    AppleMetal,
    NvidiaCudaAmperePlus,
    AmdRocmCdnaRdna,
    VulkanSpirvPortable,
}

impl GpuArchProfile {
    pub fn all() -> [GpuArchProfile; 4] {
        [
            GpuArchProfile::AppleMetal,
            GpuArchProfile::NvidiaCudaAmperePlus,
            GpuArchProfile::AmdRocmCdnaRdna,
            GpuArchProfile::VulkanSpirvPortable,
        ]
    }

    pub fn name(self) -> &'static str {
        match self {
            GpuArchProfile::AppleMetal => "Apple Silicon Metal (AMX / SIMD32)",
            GpuArchProfile::NvidiaCudaAmperePlus => "NVIDIA CUDA Ampere+ (TensorCore / Warp32)",
            GpuArchProfile::AmdRocmCdnaRdna => "AMD ROCm CDNA/RDNA (MFMA-WMMA / Wave64)",
            GpuArchProfile::VulkanSpirvPortable => "Vulkan SPIR-V Compute (Portable Subgroup32)",
        }
    }

    /// Maximum per-workgroup shared memory / LDS / threadgroup memory in bytes.
    pub fn max_smem_bytes(self) -> usize {
        match self {
            GpuArchProfile::AppleMetal => 32 * 1024,
            GpuArchProfile::NvidiaCudaAmperePlus => 96 * 1024,
            GpuArchProfile::AmdRocmCdnaRdna => 64 * 1024,
            GpuArchProfile::VulkanSpirvPortable => 32 * 1024,
        }
    }

    /// Total shared memory per CU/SM available across resident workgroups.
    pub fn cu_total_smem_bytes(self) -> usize {
        match self {
            GpuArchProfile::AppleMetal => 32 * 1024,
            GpuArchProfile::NvidiaCudaAmperePlus => 128 * 1024,
            GpuArchProfile::AmdRocmCdnaRdna => 64 * 1024,
            GpuArchProfile::VulkanSpirvPortable => 32 * 1024,
        }
    }

    pub fn wave_width(self) -> usize {
        match self {
            GpuArchProfile::AmdRocmCdnaRdna => 64,
            _ => 32,
        }
    }

    pub fn smem_banks(self) -> usize {
        32
    }

    pub fn max_threads_per_group(self) -> usize {
        match self {
            GpuArchProfile::VulkanSpirvPortable => 256,
            _ => 1024,
        }
    }

    pub fn supports_double_buf(self) -> bool {
        matches!(
            self,
            GpuArchProfile::AppleMetal
                | GpuArchProfile::NvidiaCudaAmperePlus
                | GpuArchProfile::AmdRocmCdnaRdna
        )
    }

    pub fn supports_mma(self) -> bool {
        !matches!(self, GpuArchProfile::VulkanSpirvPortable)
    }
}

/// Complete architecture-aware shared-memory auto-tiling plan.
#[derive(Debug, Clone, PartialEq)]
pub struct AutoTilePlan {
    pub arch: GpuArchProfile,
    pub schedule: TileSchedule,
    pub elem_bytes: usize,
    pub smem_pad: usize,
    pub smem_bytes: usize,
    pub threads_per_group: usize,
    pub occupancy_groups_per_cu: usize,
    pub flops_per_byte: f64,
    pub is_flash_attention: bool,
}

/// Computes bank-conflict-free shared-memory row padding (in elements) so consecutive rows
/// do not collide modulo `smem_banks` (32 × 4B = 128B bank cycle).
pub fn compute_bank_conflict_pad(row_elems: usize, elem_bytes: usize, banks: usize) -> usize {
    let bank_bytes = banks * 4;
    let stride_bytes = row_elems * elem_bytes;
    if stride_bytes % bank_bytes == 0 || stride_bytes % 64 == 0 {
        // Add 4B-aligned bank-skew padding (e.g. +1 f32 / +2 f16 or +4 for vector alignment).
        let pad_elems = (16 / elem_bytes.max(1)).max(1);
        if ((row_elems + pad_elems) * elem_bytes) % bank_bytes == 0 {
            pad_elems + 1
        } else {
            pad_elems
        }
    } else {
        0
    }
}

/// Selects the optimal shared-memory auto-tiling schedule for `(arch, m, k, n, elem_bytes)`
/// maximizing `occupancy * arithmetic_intensity` strictly within `arch.max_smem_bytes()`.
pub fn plan_auto_tile(
    arch: GpuArchProfile,
    m: usize,
    k: usize,
    n: usize,
    elem_bytes: usize,
    is_flash_attention: bool,
    has_dual: bool,
) -> AutoTilePlan {
    let eb = elem_bytes.max(2);
    let max_smem = arch.max_smem_bytes();
    let cu_smem = arch.cu_total_smem_bytes();
    let wave = arch.wave_width();
    let max_tpg = arch.max_threads_per_group();

    let candidates: &[(usize, usize, usize, usize)] = if is_flash_attention {
        // (Br = tile_q, Bc = tile_kv, D_tile = head_dim slice, num_waves)
        &[
            (64, 64, 64, 4),
            (64, 32, 64, 4),
            (32, 64, 64, 4),
            (32, 32, 64, 4),
            (32, 32, 32, 4),
            (16, 16, 32, 2),
        ]
    } else if has_dual {
        &[
            (64, 64, 32, 4),
            (32, 32, 32, 4),
            (32, 32, 16, 4),
            (16, 16, 16, 2),
        ]
    } else {
        &[
            (128, 128, 32, 8),
            (128, 64, 32, 8),
            (64, 128, 32, 8),
            (64, 64, 32, 4),
            (64, 64, 16, 4),
            (32, 64, 32, 4),
            (32, 32, 32, 4),
            (32, 32, 16, 4),
            (16, 16, 16, 2),
        ]
    };

    let mut best: Option<(f64, AutoTilePlan)> = None;
    for &(bm, bn, bk, nwaves) in candidates {
        let threads = nwaves * wave;
        if threads > max_tpg {
            continue;
        }
        // Skip grossly oversized tiles on small matrices (except smallest fallback).
        if bm > m.next_power_of_two().max(16) && bm > 16 {
            continue;
        }
        if bn > n.next_power_of_two().max(16) && bn > 16 {
            continue;
        }
        let pad_a = compute_bank_conflict_pad(bk, eb, arch.smem_banks());
        let pad_b = compute_bank_conflict_pad(bn, eb, arch.smem_banks());
        let smem_pad = pad_a.max(pad_b);

        for double_buf in [arch.supports_double_buf(), false] {
            let stages = if double_buf && !is_flash_attention { 2 } else { 1 };
            let smem_bytes = if is_flash_attention {
                // Q[bm, bk+pad] + K[bn, bk+pad] + V[bn, bk+pad] + S[bm, bn+pad] (FP32 scores)
                let qkv = (bm + 2 * bn) * (bk + pad_a) * eb;
                let scores = bm * (bn + pad_b) * 4;
                qkv + scores
            } else {
                let a_tile = bm * (bk + pad_a) * eb;
                let b_tile = bk * (bn + pad_b) * eb;
                stages * (a_tile + b_tile)
            };
            if smem_bytes > max_smem {
                continue;
            }
            let occupancy = (cu_smem / smem_bytes.max(1)).clamp(1, 8);
            let eff_bm = bm.min(m).max(1) as f64;
            let eff_bn = bn.min(n).max(1) as f64;
            let eff_bk = bk.min(k).max(1) as f64;
            let flops_per_byte = if is_flash_attention {
                (4.0 * eff_bm * eff_bn * eff_bk) / (((eff_bm + 2.0 * eff_bn) * eff_bk * eb as f64).max(1.0))
            } else {
                (2.0 * eff_bm * eff_bn * eff_bk) / (((eff_bm * eff_bk + eff_bk * eff_bn) * eb as f64).max(1.0))
            };
            // Penalize tile waste on boundary edges; reward double buffering & occupancy >= 2.
            let util = (eff_bm / bm as f64) * (eff_bn / bn as f64);
            let db_bonus = if double_buf { 1.15 } else { 1.0 };
            let occ_factor = (occupancy.min(4) as f64).sqrt();
            let score = flops_per_byte * util * occ_factor * db_bonus;

            let sched = TileSchedule {
                bm,
                bn,
                bk,
                num_sgs: nwaves,
                rows_per_sg: 1,
                split_k: 1,
                double_buf,
                swizzle_pad: smem_pad,
                use_mma: arch.supports_mma(),
                stream_k: false,
                warp_specialized: double_buf && matches!(arch, GpuArchProfile::NvidiaCudaAmperePlus),
                tile_swizzle: bm >= 32 && bn >= 32,
            };
            let plan = AutoTilePlan {
                arch,
                schedule: sched,
                elem_bytes: eb,
                smem_pad,
                smem_bytes,
                threads_per_group: threads,
                occupancy_groups_per_cu: occupancy,
                flops_per_byte,
                is_flash_attention,
            };
            if best.as_ref().is_none_or(|(bs, _)| score > *bs) {
                best = Some((score, plan));
            }
        }
    }

    best.map(|(_, p)| p).unwrap_or_else(|| {
        let pad = compute_bank_conflict_pad(16, eb, arch.smem_banks());
        let smem = (16 * (16 + pad) + 16 * (16 + pad)) * eb;
        AutoTilePlan {
            arch,
            schedule: TileSchedule {
                bm: 16,
                bn: 16,
                bk: 16,
                num_sgs: 2,
                rows_per_sg: 1,
                split_k: 1,
                double_buf: false,
                swizzle_pad: pad,
                use_mma: arch.supports_mma(),
                stream_k: false,
                warp_specialized: false,
                tile_swizzle: false,
            },
            elem_bytes: eb,
            smem_pad: pad,
            smem_bytes: smem,
            threads_per_group: 2 * wave,
            occupancy_groups_per_cu: (cu_smem / smem.max(1)).clamp(1, 8),
            flops_per_byte: 16.0 / eb as f64,
            is_flash_attention,
        }
    })
}

/// Emits a target-specific shared-memory auto-tiled GEMM kernel with bank-conflict padding
/// for Metal MSL, NVIDIA CUDA, AMD ROCm HIP, or Vulkan GLSL Compute.
pub fn emit_tiled_gemm_kernel(plan: &AutoTilePlan, fn_name: &str) -> String {
    let bm = plan.schedule.bm;
    let bn = plan.schedule.bn;
    let bk = plan.schedule.bk;
    let pad = plan.smem_pad;
    let tpg = plan.threads_per_group;
    let stride_a = bk + pad;
    let stride_b = bn + pad;

    match plan.arch {
        GpuArchProfile::AppleMetal => format!(
            "// Auto-Tiled Metal MSL GEMM ({arch}) | Tile={bm}x{bn}x{bk} pad={pad} smem={smem}B occ={occ} TG/CU\n\
             #include <metal_stdlib>\nusing namespace metal;\n\
             kernel void {fn_name}(\n\
               device const float* A [[buffer(0)]],\n\
               device const float* B [[buffer(1)]],\n\
               device float* C [[buffer(2)]],\n\
               constant uint3& dims [[buffer(3)]],\n\
               uint2 tg_id [[threadgroup_position_in_grid]],\n\
               uint tid [[thread_index_in_threadgroup]]) {{\n\
               threadgroup float sA[{bm}][{stride_a}];\n\
               threadgroup float sB[{bk}][{stride_b}];\n\
               uint M = dims.x, N = dims.y, K = dims.z;\n\
               uint row0 = tg_id.y * {bm}, col0 = tg_id.x * {bn};\n\
               for (uint kk = 0; kk < K; kk += {bk}) {{\n\
                 for (uint idx = tid; idx < {bm} * {bk}; idx += {tpg}) {{\n\
                   uint r = idx / {bk}, c = idx % {bk};\n\
                   sA[r][c] = (row0 + r < M && kk + c < K) ? A[(row0 + r) * K + kk + c] : 0.0f;\n\
                 }}\n\
                 for (uint idx = tid; idx < {bk} * {bn}; idx += {tpg}) {{\n\
                   uint r = idx / {bn}, c = idx % {bn};\n\
                   sB[r][c] = (kk + r < K && col0 + c < N) ? B[(kk + r) * N + col0 + c] : 0.0f;\n\
                 }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 for (uint idx = tid; idx < {bm} * {bn}; idx += {tpg}) {{\n\
                   uint r = idx / {bn}, c = idx % {bn};\n\
                   if (row0 + r < M && col0 + c < N) {{\n\
                     float acc = (kk == 0) ? 0.0f : C[(row0 + r) * N + col0 + c];\n\
                     for (uint t = 0; t < {bk}; ++t) acc += sA[r][t] * sB[t][c];\n\
                     C[(row0 + r) * N + col0 + c] = acc;\n\
                   }}\n\
                 }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
               }}\n\
             }}\n",
            arch = plan.arch.name(),
            smem = plan.smem_bytes,
            occ = plan.occupancy_groups_per_cu
        ),
        GpuArchProfile::NvidiaCudaAmperePlus => format!(
            "// Auto-Tiled CUDA C++ GEMM ({arch}) | Tile={bm}x{bn}x{bk} pad={pad} smem={smem}B occ={occ} blk/SM\n\
             extern \"C\" __global__ void __launch_bounds__({tpg}) {fn_name}(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int M, int N, int K) {{\n\
               __shared__ float sA[{bm}][{stride_a}];\n\
               __shared__ float sB[{bk}][{stride_b}];\n\
               int tid = threadIdx.x;\n\
               int row0 = blockIdx.y * {bm}, col0 = blockIdx.x * {bn};\n\
               for (int kk = 0; kk < K; kk += {bk}) {{\n\
                 for (int idx = tid; idx < {bm} * {bk}; idx += {tpg}) {{\n\
                   int r = idx / {bk}, c = idx % {bk};\n\
                   sA[r][c] = (row0 + r < M && kk + c < K) ? A[(row0 + r) * K + kk + c] : 0.0f;\n\
                 }}\n\
                 for (int idx = tid; idx < {bk} * {bn}; idx += {tpg}) {{\n\
                   int r = idx / {bn}, c = idx % {bn};\n\
                   sB[r][c] = (kk + r < K && col0 + c < N) ? B[(kk + r) * N + col0 + c] : 0.0f;\n\
                 }}\n\
                 __syncthreads();\n\
                 for (int idx = tid; idx < {bm} * {bn}; idx += {tpg}) {{\n\
                   int r = idx / {bn}, c = idx % {bn};\n\
                   if (row0 + r < M && col0 + c < N) {{\n\
                     float acc = (kk == 0) ? 0.0f : C[(row0 + r) * N + col0 + c];\n\
                     for (int t = 0; t < {bk}; ++t) acc += sA[r][t] * sB[t][c];\n\
                     C[(row0 + r) * N + col0 + c] = acc;\n\
                   }}\n\
                 }}\n\
                 __syncthreads();\n\
               }}\n\
             }}\n",
            arch = plan.arch.name(),
            smem = plan.smem_bytes,
            occ = plan.occupancy_groups_per_cu
        ),
        GpuArchProfile::AmdRocmCdnaRdna => format!(
            "// Auto-Tiled AMD ROCm HIP GEMM ({arch}) | Tile={bm}x{bn}x{bk} LDS_pad={pad} lds={smem}B occ={occ} wg/CU\n\
             #include <hip/hip_runtime.h>\n\
             extern \"C\" __global__ void __launch_bounds__({tpg}) {fn_name}(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int M, int N, int K) {{\n\
               __shared__ float ldsA[{bm}][{stride_a}];\n\
               __shared__ float ldsB[{bk}][{stride_b}];\n\
               int tid = hipThreadIdx_x;\n\
               int row0 = hipBlockIdx_y * {bm}, col0 = hipBlockIdx_x * {bn};\n\
               for (int kk = 0; kk < K; kk += {bk}) {{\n\
                 for (int idx = tid; idx < {bm} * {bk}; idx += {tpg}) {{\n\
                   int r = idx / {bk}, c = idx % {bk};\n\
                   ldsA[r][c] = (row0 + r < M && kk + c < K) ? A[(row0 + r) * K + kk + c] : 0.0f;\n\
                 }}\n\
                 for (int idx = tid; idx < {bk} * {bn}; idx += {tpg}) {{\n\
                   int r = idx / {bn}, c = idx % {bn};\n\
                   ldsB[r][c] = (kk + r < K && col0 + c < N) ? B[(kk + r) * N + col0 + c] : 0.0f;\n\
                 }}\n\
                 __syncthreads();\n\
                 for (int idx = tid; idx < {bm} * {bn}; idx += {tpg}) {{\n\
                   int r = idx / {bn}, c = idx % {bn};\n\
                   if (row0 + r < M && col0 + c < N) {{\n\
                     float acc = (kk == 0) ? 0.0f : C[(row0 + r) * N + col0 + c];\n\
                     for (int t = 0; t < {bk}; ++t) acc += ldsA[r][t] * ldsB[t][c];\n\
                     C[(row0 + r) * N + col0 + c] = acc;\n\
                   }}\n\
                 }}\n\
                 __syncthreads();\n\
               }}\n\
             }}\n",
            arch = plan.arch.name(),
            smem = plan.smem_bytes,
            occ = plan.occupancy_groups_per_cu
        ),
        GpuArchProfile::VulkanSpirvPortable => format!(
            "// Auto-Tiled Vulkan GLSL Compute GEMM ({arch}) | Tile={bm}x{bn}x{bk} pad={pad} smem={smem}B\n\
             #version 450\n\
             layout(local_size_x = {tpg}, local_size_y = 1, local_size_z = 1) in;\n\
             layout(std430, binding = 0) readonly buffer BufA {{ float A[]; }};\n\
             layout(std430, binding = 1) readonly buffer BufB {{ float B[]; }};\n\
             layout(std430, binding = 2) buffer BufC {{ float C[]; }};\n\
             layout(push_constant) uniform Dims {{ uint M; uint N; uint K; }} dims;\n\
             shared float sA[{bm}][{stride_a}];\n\
             shared float sB[{bk}][{stride_b}];\n\
             void main() {{\n\
               uint tid = gl_LocalInvocationID.x;\n\
               uint row0 = gl_WorkGroupID.y * {bm}u, col0 = gl_WorkGroupID.x * {bn}u;\n\
               for (uint kk = 0u; kk < dims.K; kk += {bk}u) {{\n\
                 for (uint idx = tid; idx < {bm}u * {bk}u; idx += {tpg}u) {{\n\
                   uint r = idx / {bk}u, c = idx % {bk}u;\n\
                   sA[r][c] = (row0 + r < dims.M && kk + c < dims.K) ? A[(row0 + r) * dims.K + kk + c] : 0.0;\n\
                 }}\n\
                 for (uint idx = tid; idx < {bk}u * {bn}u; idx += {tpg}u) {{\n\
                   uint r = idx / {bn}u, c = idx % {bn}u;\n\
                   sB[r][c] = (kk + r < dims.K && col0 + c < dims.N) ? B[(kk + r) * dims.N + col0 + c] : 0.0;\n\
                 }}\n\
                 barrier();\n\
                 for (uint idx = tid; idx < {bm}u * {bn}u; idx += {tpg}u) {{\n\
                   uint r = idx / {bn}u, c = idx % {bn}u;\n\
                   if (row0 + r < dims.M && col0 + c < dims.N) {{\n\
                     float acc = (kk == 0u) ? 0.0 : C[(row0 + r) * dims.N + col0 + c];\n\
                     for (uint t = 0u; t < {bk}u; ++t) acc += sA[r][t] * sB[t][c];\n\
                     C[(row0 + r) * dims.N + col0 + c] = acc;\n\
                   }}\n\
                 }}\n\
                 barrier();\n\
               }}\n\
             }}\n",
            arch = plan.arch.name(),
            smem = plan.smem_bytes
        ),
    }
}

/// Exact CPU simulator of the shared-memory tiled GEMM loop structure using `plan.schedule`
/// (`bm`, `bn`, `bk`, `smem_pad`), validating numerical equivalence across backends & edge shapes.
pub fn simulate_tiled_gemm(
    plan: &AutoTilePlan,
    a: &[f32],
    b: &[f32],
    m: usize,
    k: usize,
    n: usize,
) -> Vec<f32> {
    assert_eq!(a.len(), m * k);
    assert_eq!(b.len(), k * n);
    let bm = plan.schedule.bm;
    let bn = plan.schedule.bn;
    let bk = plan.schedule.bk;
    let stride_a = bk + plan.smem_pad;
    let stride_b = bn + plan.smem_pad;
    let mut c = vec![0.0f32; m * n];
    let mut sa = vec![0.0f32; bm * stride_a];
    let mut sb = vec![0.0f32; bk * stride_b];

    let mut row0 = 0;
    while row0 < m {
        let mut col0 = 0;
        while col0 < n {
            let mut kk = 0;
            while kk < k {
                for r in 0..bm {
                    for cc in 0..bk {
                        sa[r * stride_a + cc] = if row0 + r < m && kk + cc < k {
                            a[(row0 + r) * k + kk + cc]
                        } else {
                            0.0
                        };
                    }
                }
                for r in 0..bk {
                    for cc in 0..bn {
                        sb[r * stride_b + cc] = if kk + r < k && col0 + cc < n {
                            b[(kk + r) * n + col0 + cc]
                        } else {
                            0.0
                        };
                    }
                }
                for r in 0..bm {
                    if row0 + r >= m {
                        continue;
                    }
                    for cc in 0..bn {
                        if col0 + cc >= n {
                            continue;
                        }
                        let mut acc = c[(row0 + r) * n + col0 + cc];
                        for t in 0..bk {
                            acc += sa[r * stride_a + t] * sb[t * stride_b + cc];
                        }
                        c[(row0 + r) * n + col0 + cc] = acc;
                    }
                }
                kk += bk;
            }
            col0 += bn;
        }
        row0 += bm;
    }
    c
}

/// Exact CPU simulator of online-softmax tiled FlashAttention (`Br = bm`, `Bc = bn`)
/// using the selected `AutoTilePlan`, verifying numerical parity against exact attention.
pub fn simulate_tiled_flash_attention(
    plan: &AutoTilePlan,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq: usize,
    head_dim: usize,
) -> Vec<f32> {
    assert_eq!(q.len(), seq * head_dim);
    assert_eq!(k.len(), seq * head_dim);
    assert_eq!(v.len(), seq * head_dim);
    let br = plan.schedule.bm;
    let bc = plan.schedule.bn;
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let mut out = vec![0.0f32; seq * head_dim];

    let mut r0 = 0;
    while r0 < seq {
        let r_end = (r0 + br).min(seq);
        let rows = r_end - r0;
        let mut m_i = vec![f32::NEG_INFINITY; rows];
        let mut l_i = vec![0.0f32; rows];
        let mut acc = vec![0.0f32; rows * head_dim];

        let mut c0 = 0;
        while c0 < seq {
            let c_end = (c0 + bc).min(seq);
            let cols = c_end - c0;
            for r in 0..rows {
                let mut scores = vec![0.0f32; cols];
                let mut m_tile = f32::NEG_INFINITY;
                for c in 0..cols {
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += q[(r0 + r) * head_dim + d] * k[(c0 + c) * head_dim + d];
                    }
                    let sc = dot * scale;
                    scores[c] = sc;
                    if sc > m_tile {
                        m_tile = sc;
                    }
                }
                let m_new = m_i[r].max(m_tile);
                let alpha = (m_i[r] - m_new).exp();
                let mut l_tile = 0.0f32;
                let mut probs = vec![0.0f32; cols];
                for c in 0..cols {
                    let p = (scores[c] - m_new).exp();
                    probs[c] = p;
                    l_tile += p;
                }
                let l_new = alpha * l_i[r] + l_tile;
                for d in 0..head_dim {
                    let mut pv = 0.0f32;
                    for c in 0..cols {
                        pv += probs[c] * v[(c0 + c) * head_dim + d];
                    }
                    acc[r * head_dim + d] = acc[r * head_dim + d] * alpha + pv;
                }
                m_i[r] = m_new;
                l_i[r] = l_new;
            }
            c0 += bc;
        }
        for r in 0..rows {
            let inv_l = 1.0f32 / l_i[r];
            for d in 0..head_dim {
                out[(r0 + r) * head_dim + d] = acc[r * head_dim + d] * inv_l;
            }
        }
        r0 += br;
    }
    out
}
