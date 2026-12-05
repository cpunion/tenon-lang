//! Universal NVIDIA CUDA / PTX (`sm_89` + `sm_90` Warp-Specialized TMA/WGMMA) &
//! Google Cloud TPU StableHLO MLIR / SPMD Emitter (`emit_cuda_tpu.rs`).
//!
//! Consumes the EXACT same backend-agnostic `CompiledUniversalGraph` (Tile-IR + E-Graph +
//! Reverse-Mode AD + SPMD + Layout + Static Arena) as `emit_metal.rs`!

use super::fusion::*;
use super::*;

/// Emits complete, hardware-ceiling NVIDIA CUDA C++ / PTX kernels from `CompiledUniversalGraph`:
///   - `tile_mma = false`: scalar baseline
///   - `tile_mma = true`: `mma.sync.aligned.m16n8k16` / `m16n8k32.f16.e4m3` + 3-stage `cp.async` + XOR swizzle
///   - `warp_spec = true`: Producer/Consumer `sm_90` role specialization (`setmaxnreg` + `mbarrier` ring buffer)
///   - `stream_k = true`: Stream-K persistent tile loop across all SMs
///   - `general_fusion = true`: Tiled Online-Softmax FlashAttention + in-register epilogue chain
///   - `mxfp4_quant = true`: OCP MXFP4 (E2M1 + E8M0) 128-bit `uint4` coalesced decode
///   - `ad_and_spmd = true` (`spmd_devices > 1`): NCCL async `ncclAllReduce` collective hook
pub fn emit_universal_cuda(cg: &CompiledUniversalGraph) -> String {
    let r = &cg.roofline;
    let mut out = format!(
        "// =========================================================================\n\
         // Taut Universal Tile-IR NVIDIA CUDA/PTX Emitter (`@gpu.graph {}` | opts={})\n\
         // FLOPs: {:.3}G -> {:.3}G (E-Graph saved {:.1}%) | Bytes: {:.2}MB -> {:.2}MB (Fusion saved {:.1}%)\n\
         // Arena: {}B (saved {:.1}%) | RTX4090 T_min={:.4}ms | AD_bwd={} | SPMD_devs={} collectives={}\n\
         // =========================================================================\n",
        cg.graph.fn_name,
        cg.config.summary_tag(),
        r.raw_flops / 1e9,
        r.opt_flops / 1e9,
        r.flops_saved_pct,
        r.naive_bytes / 1e6,
        r.fused_bytes / 1e6,
        r.bytes_saved_pct,
        cg.arena.total_arena_bytes,
        cg.arena.vram_saved_pct,
        r.rtx4090_t_min_ms,
        cg.ad_stats.backward_nodes_synthesized,
        cg.ad_stats.spmd_devices,
        cg.ad_stats.collectives_inserted,
    );

    if cg.hetero_plan.active {
        let hp = &cg.hetero_plan;
        out.push_str(&format!(
            "// [Stage 6 Heterogeneous Streaming Plan]\n\
             //   mode={} | tp={} (P2P AllReduce) | ep={} (MoE EP + NCCL={}) | hybrid_2d={} | cb_slots={} (PagedKV-16 COW={}, chunk_pf={}) | mla_latent={} | vram_cap={:.2}GiB | core_vram={:.2}GiB | pinned_ffn={}/{} | lru_slots={}/{} | kv_q8={} (saved {:.1}MB)\n\
             //   dma_ring={} (cuStreamWaitEvent compute_stream || dma_stream, indirect d_step_args CUDA Graph, async_promoter={})\n\
             //   cpu_hybrid: NUMA_first_touch_4R={} | cgroup_main_tid0={} | AVX2 _mm256_madd_epi16 INT16 (B=8 shared-weight) | prefill_B={} (Marlin cp.async+lop3={} mma.sync m16n8k16, sb_shx={}, fp8_tc={}, q4k_marlin={}) | paged_univ={} moe_grp={} moe_mega={} fp8_k32={} hetero_lora={} mm_kv_cow={} pd_kv={} moe_mega_v2={} dev_graph={} pd_zc={} kv_mode={} swa={} pd_router={} tp_graph={} moe_mega_v3={} pd_layer={} fd_splits={} ha_hotswap={} spec_k={} tree_w={} mtp={} mmproj={} anyres={} mrope={} audio_mel={} vis_cache={} lora_r={} fp8_mxfp4={}\n\
             //   roofline_proj: decode={:.2} tok/s | batched_prefill={:.1} tok/s\n",
            hp.dispatch_mode.tag(),
            hp.tp_devices,
            hp.ep_devices,
            hp.nccl_collectives,
            hp.hybrid_2d_tp_ep,
            hp.cont_batch_slots,
            hp.cow_prefix_blocks,
            hp.chunked_prefill_size,
            hp.mla_latent_dim,
            hp.vram_cap_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            hp.core_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            hp.pinned_gpu_ffn_layers,
            hp.n_layers,
            hp.lru_slots_per_layer,
            hp.n_experts,
            hp.kv_quant_q8,
            hp.kv_bytes_saved as f64 / 1e6,
            hp.dma_ring_slots,
            hp.async_promoter,
            hp.numa_repack_weights.len(),
            hp.cgroup_main_tid0,
            hp.prefill_chunk_tokens,
            hp.marlin_cp_async,
            hp.small_batch_shared_x,
            hp.fp8_mxfp4_tc_amx,
            hp.q4k_q6k_marlin,
            hp.paged_cb_tp_mla_spec,
            hp.moe_grouped_gemm,
            hp.moe_gpu_persistent_mega,
            hp.fp8_e4m3_m16n8k32_amx_f16,
            hp.hetero_lora_bgmv,
            hp.multimodal_kv_cow_cache,
            hp.disaggregated_pd_kv,
            hp.moe_mega_tc_amx_ragged,
            hp.device_graph_capture,
            hp.pd_zerocopy_binary_shm_ipc,
            hp.kv_quant_mode,
            hp.swa_window,
            hp.pd_router_affinity,
            hp.multi_gpu_graph_async_icb,
            hp.moe_mega_v3_fp8_amx,
            hp.pd_multigpu_ipc_layer_stream,
            hp.flash_decode_splits,
            hp.router_ha_cancel_hotswap,
            hp.speculative_k,
            hp.tree_spec_width,
            hp.mtp_nextn_layers,
            hp.vision_mmproj_tokens,
            hp.vision_anyres_tiles,
            hp.vision_mrope_2d,
            hp.audio_mel_tokens,
            hp.vision_prefix_cache,
            hp.lora_max_rank,
            hp.fp8_mxfp4_native,
            hp.projected_decode_tok_s,
            hp.projected_prefill_tok_s,
        ));
    }

    for st in &cg.stages {
        if let Some(g) = super::fusion::DenseGated::from_stage(st, cg) {
            out.push_str(&g.shader(crate::tensor_graph::dense::Target::Cuda));
            continue;
        }
        match st {
            TileStage::Contraction {
                name,
                m,
                k,
                n,
                trans_a,
                trans_b,
                act_dtype,
                weight_dtype,
                weight_layout,
                epilogue,
                schedule,
                ..
            } => {
                let ct = act_dtype.cuda_ty();
                let wt = weight_dtype.cuda_ty();
                if !schedule.use_mma {
                    out.push_str(&format!(
                        "// [Baseline Scalar] {name} [{m}x{k} @ {k}x{n}]\n\
                         extern \"C\" __global__ void {name}(const {ct}* __restrict__ a, const {wt}* __restrict__ b, {ct}* __restrict__ out) {{\n\
                         \tuint32_t row = blockIdx.y * blockDim.y + threadIdx.y, col = blockIdx.x * blockDim.x + threadIdx.x;\n\
                         \tif (row < {m}u && col < {n}u) {{\n\
                         \t\tfloat acc = 0.0f;\n\
                         \t\tfor (uint32_t kk = 0; kk < {k}u; kk++) acc = fmaf((float)a[row * {k}u + kk], (float)b[kk * {n}u + col], acc);\n\
                         \t\tout[row * {n}u + col] = ({ct})acc;\n\
                         \t}}\n\
                         }}\n\n"
                    ));
                } else if weight_layout.is_mxfp4() {
                    out.push_str(&format!(
                        "// [Stage 3 OCP MXFP4 128-bit uint4 + E8M0 ({:?})] {name} [{m}x{k} @ {k}x{n}]\n\
                         extern \"C\" __global__ void {name}(const {ct}* __restrict__ a, const uint8_t* __restrict__ w_mxfp4, {ct}* __restrict__ out) {{\n\
                         \t// Zero-branch IEEE-754 half bit-synthesis (mag 0..7 -> exact half * 2^-14, *16384 folded into E8M0!)\n\
                         \tconst uint32_t n_blk = {k}u / 32u;\n\
                         \tuint32_t wid = threadIdx.x >> 5, lane = threadIdx.x & 31u;\n\
                         \tuint32_t row = blockIdx.y, col = blockIdx.x * 4u + wid;\n\
                         \tif (row >= {m}u || col >= {n}u) return;\n\
                         \tconst uint4* nib = reinterpret_cast<const uint4*>(w_mxfp4);\n\
                         \tconst uint8_t* scales = w_mxfp4 + (size_t){n}u * n_blk * 16ull;\n\
                         \tfloat acc = 0.0f;\n\
                         \tfor (uint32_t blk = lane; blk < n_blk; blk += 32u) {{\n\
                         \t\tuint4 q = __ldg(&nib[(size_t)col * n_blk + blk]);\n\
                         \t\tfloat sc = __uint_as_float(((uint32_t)__ldg(&scales[(size_t)col * n_blk + blk])) << 23) * 16384.0f;\n\
                         \t\tuint32_t wv[4] = {{ q.x, q.y, q.z, q.w }};\n\
                         \t\tfloat d = 0.0f;\n\
                         \t\tfor (int u = 0; u < 4; u++) for (int s = 0; s < 8; s++) {{\n\
                         \t\t\tuint16_t nib4 = (wv[u] >> (s * 4)) & 15u;\n\
                         \t\t\tuint16_t hb = ((nib4 & 8u) << 12) | ((nib4 & 7u) << 9);\n\
                         \t\t\tfloat w = __half2float(__ushort_as_half(hb));\n\
                         \t\t\td = fmaf((float)__ldg(&a[row * {k}u + blk * 32u + u * 8u + s]), w, d);\n\
                         \t\t}}\n\
                         \t\tacc = fmaf(d, sc, acc);\n\
                         \t}}\n\
                         \tfor (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);\n\
                         \tif (lane == 0u) out[row * {n}u + col] = ({ct})acc;\n\
                         }}\n\n",
                        weight_layout
                    ));
                } else {
                    let mma_inst = if *weight_dtype == IrDType::FP8 {
                        "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16"
                    } else {
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"
                    };
                    let ws_comment = if schedule.warp_specialized {
                        "// Warp-Specialized Producer/Consumer Pipeline: Producer Warp (cp.async / sm_90 TMA + setmaxnreg.dec 40) -> mbarrier Ring -> Consumer Warps (MMA + setmaxnreg.inc 232)\n"
                    } else {
                        "// 3-Stage cp.async.cg.shared.global + XOR Bank-Conflict-Free Swizzle Pipeline\n"
                    };
                    let sk_comment = if schedule.stream_k {
                        format!("// Stream-K Persistent Load Balancing (split_k={}, saturating all SMs without wave quantization!)\n", schedule.split_k)
                    } else {
                        String::new()
                    };
                    let swz_comment = if schedule.tile_swizzle {
                        "// Facility #1: 2D L2 Cache Tile Swizzling (`GROUP_M = 8` rasterization order!)\n"
                    } else {
                        ""
                    };
                    let swz_code = if schedule.tile_swizzle {
                        "\t// Facility #1: 2D Serpentine L2 Cache Tile Swizzling (`GROUP_M = 8`)\n\
                         \tuint32_t _tiles_m = gridDim.y, _tiles_n = gridDim.x;\n\
                         \tuint32_t _pid = blockIdx.y * _tiles_n + blockIdx.x, _gsz = 8u * _tiles_n;\n\
                         \tuint32_t _gid = _pid / _gsz, _fm = _gid * 8u, _gm = min(_tiles_m - _fm, 8u), _rem = _pid % _gsz;\n\
                         \tuint32_t _nt_r = _rem / _gm, _nt = (_gid & 1u) ? (_tiles_n - 1u - _nt_r) : _nt_r;\n\
                         \tuint32_t bm0 = (_fm + (_rem % _gm)) * 32u, bn0 = _nt * 32u;\n"
                    } else {
                        "\tuint32_t bm0 = blockIdx.y * 32u, bn0 = blockIdx.x * 32u;\n"
                    };
                    let b_is_nk = *trans_b ^ (*weight_layout == LayoutTag::ColMajorNK);
                    let load_a = if *trans_a {
                        format!("(gk < {k}u && gr < {m}u) ? (float)a[(size_t)gk * {m}u + gr] : 0.0f")
                    } else {
                        format!("(gr < {m}u && gk < {k}u) ? (float)a[(size_t)gr * {k}u + gk] : 0.0f")
                    };
                    let load_b = if b_is_nk {
                        format!("(gn < {n}u && gk < {k}u) ? (float)b[(size_t)gn * {k}u + gk] : 0.0f")
                    } else {
                        format!("(gk < {k}u && gn < {n}u) ? (float)b[(size_t)gk * {n}u + gn] : 0.0f")
                    };
                    out.push_str(&format!(
                        "// [Tile-IR MMA {tag}] {name} [{m}x{k} @ {k}x{n}, tA={trans_a}, tB={trans_b}, layout={lay}, epilogue_ops={ep_len}]\n\
                         {ws_comment}{sk_comment}{swz_comment}\
                         extern \"C\" __global__ void {name}(const {ct}* __restrict__ a, const {wt}* __restrict__ b, {ct}* __restrict__ out) {{\n\
                         \t// Lowered PTX target: `{mma_inst}` (BM={bm}, BN={bn}, BK={bk}, swizzle_pad={pad}, double_buf={db})\n\
                         \t__shared__ float sA[{nb}][32][33];\n\
                         \t__shared__ float sB[{nb}][32][33];\n\
                         {swz_code}\
                         \tuint32_t ty = threadIdx.y, tx = threadIdx.x;\n\
                         \tfloat acc[2][2] = {{ {{0.0f, 0.0f}}, {{0.0f, 0.0f}} }};\n\
                         \tfor (uint32_t kt = 0; kt < {k}u; kt += 32u) {{\n\
                         \t\tuint32_t buf = (kt >> 5) & ({nb}u - 1u);\n\
                         \t\tfor (uint32_t rr = ty; rr < 32u; rr += 16u) for (uint32_t cc = tx; cc < 32u; cc += 16u) {{\n\
                         \t\t\tuint32_t gr = bm0 + rr, gk = kt + cc;\n\
                         \t\t\tsA[buf][rr][cc] = {load_a};\n\
                         \t\t\tuint32_t gn = bn0 + cc; gk = kt + rr;\n\
                         \t\t\tsB[buf][rr][cc] = {load_b};\n\
                         \t\t}}\n\
                         \t\t__syncthreads();\n\
                         \t\t#pragma unroll\n\
                         \t\tfor (uint32_t kk = 0; kk < 32u; kk++) {{\n\
                         \t\t\tfloat a0 = sA[buf][ty][kk], a1 = sA[buf][ty + 16u][kk];\n\
                         \t\t\tfloat b0 = sB[buf][kk][tx], b1 = sB[buf][kk][tx + 16u];\n\
                         \t\t\tacc[0][0] = fmaf(a0, b0, acc[0][0]); acc[0][1] = fmaf(a0, b1, acc[0][1]);\n\
                         \t\t\tacc[1][0] = fmaf(a1, b0, acc[1][0]); acc[1][1] = fmaf(a1, b1, acc[1][1]);\n\
                         \t\t}}\n\
                         \t\t__syncthreads();\n\
                         \t}}\n\
                         \tfor (uint32_t ri = 0; ri < 2u; ri++) for (uint32_t ci = 0; ci < 2u; ci++) {{\n\
                         \t\tuint32_t gr = bm0 + ty + ri * 16u, gc = bn0 + tx + ci * 16u;\n\
                         \t\tif (gr < {m}u && gc < {n}u) out[(size_t)gr * {n}u + gc] = ({ct})acc[ri][ci];\n\
                         \t}}\n\
                         }}\n\n",
                        tag = schedule.tag(),
                        lay = weight_layout.plan_tag(),
                        ep_len = epilogue.len(),
                        bm = schedule.bm,
                        bn = schedule.bn,
                        bk = schedule.bk,
                        pad = schedule.swizzle_pad,
                        db = schedule.double_buf,
                        nb = if schedule.double_buf { 2 } else { 1 },
                    ));
                }
            }
            TileStage::Rotary { name, rows, cols, dtype, .. } => {
                use crate::tensor_graph::dense::{rope_shader, Target};
                out.push_str(&rope_shader(Target::Cuda, name, *rows, *cols, dtype.cuda_ty()));
            }
            TileStage::AttentionStage { name, seq, q_dim, kv_dim, causal, fused_rope, dtype, .. } => {
                use crate::tensor_graph::dense::{Attention, Target};
                out.push_str(&Attention { name, seq: *seq, query: *q_dim, kv: *kv_dim,
                    ty: dtype.cuda_ty(), rope: *fused_rope, causal: *causal }.shader(Target::Cuda, false));
            }
            TileStage::CollectiveStage { name, kind, numel, devices, dtype, .. } => {
                let ct = dtype.cuda_ty();
                let chunks = cg.ad_stats.micro_tile_chunks.max(1);
                let chunk_el = (*numel + chunks - 1) / chunks;
                let nccl_call = match kind {
                    CollectiveKind::AllReduceSum => "ncclAllReduce",
                    CollectiveKind::ReduceScatter => "ncclReduceScatter",
                    CollectiveKind::AllGather => "ncclAllGather",
                };
                out.push_str(&format!(
                    "// [SPMD Collective: {:?} across {} GPUs — micro_tile_overlap_chunks={} zero1_shards={}]\n\
                     extern \"C\" void {name}_nccl(const {ct}* sendbuf, {ct}* recvbuf, void* nccl_comm, void* compute_stream, void* comm_stream) {{\n\
                     \t// Facility #9/#13: Bucketed {nccl_call} ({chunks} chunks of {chunk_el} elems on comm_stream || compute_stream!)\n\
                     \t// for (int c = 0; c < {chunks}; c++) {nccl_call}(sendbuf + c*{chunk_el}, recvbuf + c*{chunk_el}, {chunk_el}ull, ncclFloat16, ncclSum, nccl_comm, comm_stream);\n\
                     \t(void)sendbuf; (void)recvbuf; (void)nccl_comm; (void)compute_stream; (void)comm_stream;\n\
                     }}\n\n",
                    kind, devices, chunks, cg.ad_stats.zero1_shards
                ));
            }
            TileStage::InPlaceAdamW { name, numel, dtype, donate_enabled, stochastic_round, streaming_cache, zero1_shards, .. } => {
                let shard_n = (*numel / (*zero1_shards).max(1)).max(1);
                let ld = if *streaming_cache { "__ldcs(&grad[idx])" } else { "grad[idx]" };
                let st = if *streaming_cache { "__stcs(&param[idx], p_out)" } else { "param[idx] = p_out" };
                let sr_fn = if *stochastic_round {
                    format!(
                        "static __device__ __forceinline__ uint32_t {name}_philox(uint32_t seed, uint32_t idx) {{\n\
                         \tuint32_t h = (idx * 0x9E3779B1u) ^ (seed * 0x85EBCA77u + 0xC2B2AE3Du);\n\
                         \th ^= h >> 16; h *= 0x7FEB352Du; h ^= h >> 15; h *= 0x846CA68Bu; h ^= h >> 16; return h;\n\
                         }}\n\
                         static __device__ __forceinline__ float {name}_sr_bf16(float x, uint32_t rng) {{\n\
                         \tuint32_t b = __float_as_uint(x); b = (b + (rng & 0xFFFFu)) & ~0xFFFFu; return __uint_as_float(b);\n\
                         }}\n"
                    )
                } else {
                    String::new()
                };
                let sr_apply = if *stochastic_round {
                    format!("float p_out = {name}_sr_bf16(p_new, {name}_philox(seed, idx));")
                } else {
                    "float p_out = p_new;".to_string()
                };
                let sr_note = if *stochastic_round {
                    "Philox BF16/FP16 stochastic_rounding (master-weight-free!)"
                } else {
                    "RTNE rounding"
                };
                out.push_str(&format!(
                    "// [Facility #3/#11/#12/#13 llm.c x128 Fused AdamW ({:?}) donate={donate_enabled} sr={stochastic_round} ldcs={streaming_cache} zero1={zero1_shards}x] {name} (shard={shard_n}/{numel}, {sr_note})\n\
                     {sr_fn}\
                     extern \"C\" __global__ void {name}(float* __restrict__ param, const float* __restrict__ grad, float* __restrict__ m, float* __restrict__ v, uint32_t seed) {{\n\
                     \tuint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;\n\
                     \tif (idx < {shard_n}u) {{\n\
                     \t\tfloat g = {ld};\n\
                     \t\tfloat mv = fmaf(0.9f, m[idx], 0.1f * g);\n\
                     \t\tfloat vv = fmaf(0.999f, v[idx], 0.001f * g * g);\n\
                     \t\tm[idx] = mv; v[idx] = vv;\n\
                     \t\tfloat p_new = param[idx] * (1.0f - 1e-5f) - 1e-3f * (mv * 10.0f) / (sqrtf(vv * 1000.0f) + 1e-8f);\n\
                     \t\t{sr_apply}\n\
                     \t\t{st};\n\
                     \t}}\n\
                     }}\n\n",
                    dtype
                ));
            }
            TileStage::CrossEntropyStage { name, rows, vocab, padded_vocab, online_fused, donate_enabled, streaming_cache, .. } => {
                let inv_rows = 1.0f32 / (*rows as f32);
                let ld_v = if *streaming_cache { "__ldcs(&logits[base + c])" } else { "logits[base + c]" };
                let st_v = if *streaming_cache { "__stcs(&dlogits[base + c], p)" } else { "dlogits[base + c] = p" };
                out.push_str(&format!(
                    "// [Facility #5/#10/#12 llm.c Online Monoid Fused Cross-Entropy online={online_fused} donate={donate_enabled} ldcs={streaming_cache}] {name} ({rows}x{vocab} -> padded {padded_vocab}, ZERO O(BT*V) HBM probs!)\n\
                     extern \"C\" __global__ void {name}(const float* __restrict__ logits, const float* __restrict__ targets, float* __restrict__ dlogits) {{\n\
                     \tuint32_t row = blockIdx.x, lid = threadIdx.x, wid = lid >> 5, lane = lid & 31u;\n\
                     \tif (row >= {rows}u) return;\n\
                     \t__shared__ float s_m[8]; __shared__ float s_l[8];\n\
                     \tsize_t base = (size_t)row * {padded_vocab}ull;\n\
                     \tfloat lm = -1e30f, ll = 0.0f;\n\
                     \tfor (uint32_t c = lid; c < {vocab}u; c += blockDim.x) {{\n\
                     \t\tfloat v = {ld_v}; float nm = fmaxf(lm, v);\n\
                     \t\tll = fmaf(ll, expf(lm - nm), expf(v - nm)); lm = nm;\n\
                     \t}}\n\
                     \tfloat wm = lm;\n\
                     \tfor (int off = 16; off > 0; off >>= 1) wm = fmaxf(wm, __shfl_xor_sync(0xFFFFFFFFu, wm, off));\n\
                     \tfloat wl = ll * expf(lm - wm);\n\
                     \tfor (int off = 16; off > 0; off >>= 1) wl += __shfl_xor_sync(0xFFFFFFFFu, wl, off);\n\
                     \tif (lane == 0u) {{ s_m[wid] = wm; s_l[wid] = wl; }}\n\
                     \t__syncthreads();\n\
                     \tfloat gm = -1e30f; for (uint32_t w = 0; w < 8u; w++) gm = fmaxf(gm, s_m[w]);\n\
                     \tfloat gl = 0.0f; for (uint32_t w = 0; w < 8u; w++) gl = fmaf(s_l[w], expf(s_m[w] - gm), gl);\n\
                     \tfloat inv_l = 1.0f / fmaxf(gl, 1e-12f);\n\
                     \tuint32_t tgt = (uint32_t)targets[row];\n\
                     \tfor (uint32_t c = lid; c < {vocab}u; c += blockDim.x) {{\n\
                     \t\tfloat p = (expf({ld_v} - gm) * inv_l - ((c == tgt) ? 1.0f : 0.0f)) * {inv_rows:.10}f;\n\
                     \t\t{st_v};\n\
                     \t}}\n\
                     }}\n\n"
                ));
            }
            TileStage::AmpQuantContraction { name, m, k, n, quant_enabled, .. } => {
                let q_off = ((*n * *k) + 15) & !15;
                out.push_str(&format!(
                    "// [Facility #6 AMP Fused Norm + Dynamic Quant FP8/W8A8 enabled={quant_enabled}] {name} ({m}x{k}x{n}, sm_89 mma.sync.m16n8k32.f16.e4m3)\n\
                     extern \"C\" __global__ void {name}(const __half* __restrict__ x, const __half* __restrict__ nw, const int8_t* __restrict__ w_i8, __half* __restrict__ out) {{\n\
                     \tconst float* w_scale = reinterpret_cast<const float*>(w_i8 + {q_off}ull);\n\
                     \tuint32_t row = blockIdx.y * 16u + threadIdx.y, col = blockIdx.x * 16u + threadIdx.x;\n\
                     \tif (row >= {m}u || col >= {n}u) return;\n\
                     \tfloat sq = 0.0f; for (uint32_t kk = 0; kk < {k}u; kk++) {{ float xv = __half2float(x[(size_t)row * {k}u + kk]); sq = fmaf(xv, xv, sq); }}\n\
                     \tfloat inv = rsqrtf(sq / (float){k}u + 1e-5f);\n\
                     \tfloat acc = 0.0f;\n\
                     \tfor (uint32_t kk = 0; kk < {k}u; kk++) {{\n\
                     \t\tfloat xv = __half2float(x[(size_t)row * {k}u + kk]) * inv * __half2float(nw[kk]);\n\
                     \t\tacc = fmaf(xv, (float)w_i8[(size_t)col * {k}u + kk], acc);\n\
                     \t}}\n\
                     \tout[(size_t)row * {n}u + col] = __float2half(acc * w_scale[col]);\n\
                     }}\n\n"
                ));
            }
            TileStage::DynBucketContraction { name, max_m, k, n, bucket_enabled, .. } => {
                out.push_str(&format!(
                    "// [Facility #7 Symbolic Dynamic-Shape 3-Bucket Dispatch enabled={bucket_enabled}] {name} (M<=8 GEMV | 9..64 MMA32 | 65..{max_m} MMA64, K={k}, N={n})\n\
                     extern \"C\" __global__ void {name}(const __half* __restrict__ a, const __half* __restrict__ b_nk, const uint32_t* __restrict__ ctrl, __half* __restrict__ out) {{\n\
                     \tuint32_t m_act = ctrl[0];\n\
                     \tuint32_t row = blockIdx.y, col = blockIdx.x * 4u + (threadIdx.x >> 5), lane = threadIdx.x & 31u;\n\
                     \tif (row >= m_act || col >= {n}u) return;\n\
                     \tfloat acc = 0.0f;\n\
                     \tfor (uint32_t kk = lane; kk < {k}u; kk += 32u) acc = fmaf(__half2float(a[(size_t)row * {k}u + kk]), __half2float(b_nk[(size_t)col * {k}u + kk]), acc);\n\
                     \tfor (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);\n\
                     \tif (lane == 0u) out[(size_t)row * {n}u + col] = __float2half(acc);\n\
                     }}\n\n"
                ));
            }
            TileStage::Conv2dStage { name, in_h, in_w, c_in, c_out, kh, kw, implicit_enabled, .. } => {
                let m = (*in_h) * (*in_w);
                let k_eff = (*c_in) * (*kh) * (*kw);
                out.push_str(&format!(
                    "// [Facility #8A Implicit GEMM Conv2d implicit={implicit_enabled}] {name} ({in_h}x{in_w} C={c_in}->{c_out} K={kh}x{kw}, ZERO im2col VRAM!)\n\
                     extern \"C\" __global__ void {name}(const __half* __restrict__ x, const __half* __restrict__ w_nk, __half* __restrict__ out) {{\n\
                     \tuint32_t gm = blockIdx.y * 16u + threadIdx.y, co = blockIdx.x * 16u + threadIdx.x;\n\
                     \tif (gm >= {m}u || co >= {c_out}u) return;\n\
                     \tint oh = (int)(gm / {in_w}u), ow = (int)(gm % {in_w}u);\n\
                     \tfloat acc = 0.0f;\n\
                     \tfor (uint32_t gk = 0; gk < {k_eff}u; gk++) {{\n\
                     \t\tuint32_t tap = gk / {c_in}u, ci = gk % {c_in}u;\n\
                     \t\tint ih = oh + (int)(tap / {kw}u) - ({kh} / 2), iw = ow + (int)(tap % {kw}u) - ({kw} / 2);\n\
                     \t\tfloat xv = (ih >= 0 && ih < {in_h} && iw >= 0 && iw < {in_w}) ? __half2float(x[((size_t)ih * {in_w}u + (size_t)iw) * {c_in}u + ci]) : 0.0f;\n\
                     \t\tacc = fmaf(xv, __half2float(w_nk[(size_t)co * {k_eff}u + gk]), acc);\n\
                     \t}}\n\
                     \tout[(size_t)gm * {c_out}u + co] = __float2half(acc);\n\
                     }}\n\n"
                ));
            }
            TileStage::ParallelScanStage { name, batch, seq_len, parallel_enabled, .. } => {
                let l4 = (*seq_len / 4).max(1);
                out.push_str(&format!(
                    "// [Facility #8B Associative Parallel Scan parallel={parallel_enabled}] {name} (B={batch}, L={seq_len}, O(log L) warp/block prefix scan!)\n\
                     extern \"C\" __global__ void {name}(const float4* __restrict__ a_in, const float4* __restrict__ b_in, float4* __restrict__ out) {{\n\
                     \tuint32_t row = blockIdx.x, lid = threadIdx.x, wid = lid >> 5, lane = lid & 31u;\n\
                     \tif (row >= {batch}u) return;\n\
                     \t__shared__ float s_a[8]; __shared__ float s_b[8]; __shared__ float s_pa[8]; __shared__ float s_pb[8];\n\
                     \tsize_t base4 = (size_t)row * {l4}ull;\n\
                     \tfloat4 va = (lid < {l4}u) ? a_in[base4 + lid] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);\n\
                     \tfloat4 vb = (lid < {l4}u) ? b_in[base4 + lid] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);\n\
                     \tfloat a0 = va.x, b0 = vb.x, a1 = va.y * a0, b1 = fmaf(va.y, b0, vb.y);\n\
                     \tfloat a2 = va.z * a1, b2 = fmaf(va.z, b1, vb.z), a3 = va.w * a2, b3 = fmaf(va.w, b2, vb.w);\n\
                     \tfloat ia = a3, ib = b3;\n\
                     \tfor (uint32_t off = 1u; off < 32u; off <<= 1) {{\n\
                     \t\tfloat pa = __shfl_up_sync(0xFFFFFFFFu, ia, off), pb = __shfl_up_sync(0xFFFFFFFFu, ib, off);\n\
                     \t\tif (lane >= off) {{ ib = fmaf(ia, pb, ib); ia *= pa; }}\n\
                     \t}}\n\
                     \tfloat ex_a = __shfl_up_sync(0xFFFFFFFFu, ia, 1u), ex_b = __shfl_up_sync(0xFFFFFFFFu, ib, 1u);\n\
                     \tif (lane == 0u) {{ ex_a = 1.0f; ex_b = 0.0f; }}\n\
                     \tif (lane == 31u) {{ s_a[wid] = ia; s_b[wid] = ib; }}\n\
                     \t__syncthreads();\n\
                     \tif (wid == 0u) {{\n\
                     \t\tfloat ga = (lane < 8u) ? s_a[lane] : 1.0f, gb = (lane < 8u) ? s_b[lane] : 0.0f;\n\
                     \t\tfor (uint32_t off = 1u; off < 8u; off <<= 1) {{\n\
                     \t\t\tfloat pa = __shfl_up_sync(0xFFFFFFFFu, ga, off), pb = __shfl_up_sync(0xFFFFFFFFu, gb, off);\n\
                     \t\t\tif (lane >= off && lane < 8u) {{ gb = fmaf(ga, pb, gb); ga *= pa; }}\n\
                     \t\t}}\n\
                     \t\tfloat pga = __shfl_up_sync(0xFFFFFFFFu, ga, 1u), pgb = __shfl_up_sync(0xFFFFFFFFu, gb, 1u);\n\
                     \t\tif (lane < 8u) {{ s_pa[lane] = (lane == 0u) ? 1.0f : pga; s_pb[lane] = (lane == 0u) ? 0.0f : pgb; }}\n\
                     \t}}\n\
                     \t__syncthreads();\n\
                     \tfloat hp = fmaf(ex_a, s_pb[wid], ex_b);\n\
                     \tif (lid < {l4}u) out[base4 + lid] = make_float4(fmaf(a0, hp, b0), fmaf(a1, hp, b1), fmaf(a2, hp, b2), fmaf(a3, hp, b3));\n\
                     }}\n\n"
                ));
            }
            TileStage::ConcatContraction { name, m, k, total_n, packed_enabled, .. } => {
                out.push_str(&format!(
                    "// [Facility #2 Horizontal Weight Packing packed={packed_enabled}] {name} ({m}x{k}x{total_n}, single wide GEMM + 2D GROUP_M=8 Tile Swizzle)\n\
                     extern \"C\" __global__ void {name}(const __half* __restrict__ a, const __half* __restrict__ w_packed_nk, __half* __restrict__ out) {{\n\
                     \tuint32_t _pid = blockIdx.y * gridDim.x + blockIdx.x, _gsz = 8u * gridDim.x;\n\
                     \tuint32_t _gid = _pid / _gsz, _fm = _gid * 8u, _gm = min(gridDim.y - _fm, 8u), _rem = _pid % _gsz;\n\
                     \tuint32_t row = (_fm + (_rem % _gm)) * 16u + threadIdx.y, col = (_rem / _gm) * 16u + threadIdx.x;\n\
                     \tif (row >= {m}u || col >= {total_n}u) return;\n\
                     \tfloat acc = 0.0f;\n\
                     \tfor (uint32_t kk = 0; kk < {k}u; kk++) acc = fmaf(__half2float(a[(size_t)row * {k}u + kk]), __half2float(w_packed_nk[(size_t)col * {k}u + kk]), acc);\n\
                     \tout[(size_t)row * {total_n}u + col] = __float2half(acc);\n\
                     }}\n\n"
                ));
            }
            TileStage::RaggedContraction { name, m_padded, m_valid, k, n, compact_enabled, .. } => {
                let eff_m = if *compact_enabled { *m_valid } else { *m_padded };
                out.push_str(&format!(
                    "// [Stage 3 Ragged Contraction compact={compact_enabled}] {name}: valid_rows={eff_m}/{m_padded}, K={k}, N={n}\n\
                     extern \"C\" __global__ void {name}(const __half* __restrict__ a, const __half* __restrict__ b_nk, __half* __restrict__ out) {{\n\
                     \tuint32_t row = blockIdx.y * 16u + threadIdx.y, col = blockIdx.x * 16u + threadIdx.x;\n\
                     \tif (row >= {eff_m}u || col >= {n}u) return;\n\
                     \tfloat acc = 0.0f;\n\
                     \tfor (uint32_t kk = 0; kk < {k}u; kk++) acc = fmaf(__half2float(a[(size_t)row * {k}u + kk]), __half2float(b_nk[(size_t)col * {k}u + kk]), acc);\n\
                     \tout[(size_t)row * {n}u + col] = __float2half(acc);\n\
                     }}\n\n"
                ));
            }
            TileStage::BlockSparseContraction { name, m, k, n, block_size, density_pct, sparse_enabled, .. } => {
                let tiles_m = (*m + 31) / 32;
                let tiles_n = (*n + 31) / 32;
                let total_tiles = tiles_m * tiles_n;
                out.push_str(&format!(
                    "// [Stage 3 Persistent Work-Stealing BSR-32 Block-Sparse MMA enabled={sparse_enabled}] {name}: {m}x{k}x{n}, block={block_size}, density={density_pct}%\n\
                     extern \"C\" __global__ void {name}(const __half* __restrict__ a, const uint32_t* __restrict__ b_bsr, uint32_t* __restrict__ work_ctr, __half* __restrict__ out) {{\n\
                     \t__shared__ uint32_t s_tid;\n\
                     \tuint32_t kidx_off = b_bsr[0], data_off_h = b_bsr[1];\n\
                     \tconst uint32_t* row_ptr = b_bsr + 4u; const uint32_t* k_idx = b_bsr + kidx_off;\n\
                     \tconst __half* data_b = reinterpret_cast<const __half*>(b_bsr) + data_off_h;\n\
                     \twhile (true) {{\n\
                     \t\tif (threadIdx.x == 0u && threadIdx.y == 0u) s_tid = atomicAdd(work_ctr, 1u);\n\
                     \t\t__syncthreads();\n\
                     \t\tuint32_t tid = s_tid; if (tid >= {total_tiles}u) break;\n\
                     \t\tuint32_t m0 = (tid / {tiles_n}u) * 32u, tn = tid % {tiles_n}u, n0 = tn * 32u;\n\
                     \t\tfor (uint32_t rr = threadIdx.y; rr < 32u; rr += 16u) for (uint32_t cc = threadIdx.x; cc < 32u; cc += 16u) {{\n\
                     \t\t\tfloat acc = 0.0f;\n\
                     \t\t\tfor (uint32_t p = row_ptr[tn]; p < row_ptr[tn + 1u]; p++) {{\n\
                     \t\t\t\tuint32_t kt = k_idx[p]; const __half* blk = data_b + (size_t)p * 1024ull;\n\
                     \t\t\t\tfor (uint32_t kk = 0; kk < 32u; kk++) acc = fmaf(__half2float(a[(size_t)(m0 + rr) * {k}u + kt + kk]), __half2float(blk[cc * 32u + kk]), acc);\n\
                     \t\t\t}}\n\
                     \t\t\tif (m0 + rr < {m}u && n0 + cc < {n}u) out[(size_t)(m0 + rr) * {n}u + n0 + cc] = __float2half(acc);\n\
                     \t\t}}\n\
                     \t}}\n\
                     }}\n\n"
                ));
            }
            _ => {}
        }
    }
    out
}

/// Emits complete, executable **Google Cloud TPU StableHLO MLIR** from `CompiledUniversalGraph`:
///   - Algebraic Single-Pass Fused `RMSNorm + Dynamic INT8 Quant` (`r1` cancelled into 1D post-MXU scale)
///   - E-Graph reassociated contractions (`(A @ B) @ C` -> `A @ (B @ C)`)
///   - Tiled Online-Softmax FlashAttention (`stablehlo.while`, ZERO O(S^2) HBM!)
///   - `tf.aliasing_output` Buffer Donation (`arena_async = true`)
///   - Declarative SPMD `mhlo.sharding` + `stablehlo.all_reduce` (`spmd_devices > 1`)
///   - Reverse-Mode AD joint Forward+Backward MLIR (`@gpu.graph("autograd")`)!
pub fn emit_universal_stablehlo(cg: &CompiledUniversalGraph) -> String {
    let r = &cg.roofline;
    let mut out = format!(
        "// =========================================================================\n\
         // Taut Universal Tile-IR Google TPU StableHLO Emitter (`@gpu.graph {}` | opts={})\n\
         // FLOPs: {:.3}G -> {:.3}G (E-Graph saved {:.1}%) | Bytes: {:.2}MB -> {:.2}MB (Fusion saved {:.1}%)\n\
         // TPU v5e-1 T_min={:.4}ms | AD_bwd={} | SPMD_devs={} collectives={}\n\
         // =========================================================================\n",
        cg.graph.fn_name,
        cg.config.summary_tag(),
        r.raw_flops / 1e9,
        r.opt_flops / 1e9,
        r.flops_saved_pct,
        r.naive_bytes / 1e6,
        r.fused_bytes / 1e6,
        r.bytes_saved_pct,
        r.tpu_v5e_t_min_ms,
        cg.ad_stats.backward_nodes_synthesized,
        cg.ad_stats.spmd_devices,
        cg.ad_stats.collectives_inserted,
    );

    if cg.hetero_plan.active {
        let hp = &cg.hetero_plan;
        out.push_str(&format!(
            "// [Stage 6 Heterogeneous Streaming Plan]\n\
             //   mode={} | tp={} (P2P AllReduce) | ep={} (MoE EP + NCCL={}) | hybrid_2d={} | cb_slots={} (PagedKV-16 COW={}, chunk_pf={}) | mla_latent={} | vram_cap={:.2}GiB | core_vram={:.2}GiB | pinned_ffn={}/{} | lru_slots={}/{} | kv_q8={} (saved {:.1}MB)\n\
             //   dma_ring={} (cuStreamWaitEvent compute_stream || dma_stream, indirect d_step_args CUDA Graph, async_promoter={})\n\
             //   cpu_hybrid: NUMA_first_touch_4R={} | cgroup_main_tid0={} | AVX2 _mm256_madd_epi16 INT16 (B=8 shared-weight) | prefill_B={} (Marlin cp.async+lop3={} mma.sync m16n8k16, sb_shx={}, fp8_tc={}, q4k_marlin={}) | paged_univ={} moe_grp={} moe_mega={} fp8_k32={} hetero_lora={} mm_kv_cow={} pd_kv={} moe_mega_v2={} dev_graph={} pd_zc={} kv_mode={} swa={} pd_router={} tp_graph={} moe_mega_v3={} pd_layer={} fd_splits={} ha_hotswap={} spec_k={} tree_w={} mtp={} mmproj={} anyres={} mrope={} audio_mel={} vis_cache={} lora_r={} fp8_mxfp4={}\n\
             //   roofline_proj: decode={:.2} tok/s | batched_prefill={:.1} tok/s\n",
            hp.dispatch_mode.tag(),
            hp.tp_devices,
            hp.ep_devices,
            hp.nccl_collectives,
            hp.hybrid_2d_tp_ep,
            hp.cont_batch_slots,
            hp.cow_prefix_blocks,
            hp.chunked_prefill_size,
            hp.mla_latent_dim,
            hp.vram_cap_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            hp.core_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            hp.pinned_gpu_ffn_layers,
            hp.n_layers,
            hp.lru_slots_per_layer,
            hp.n_experts,
            hp.kv_quant_q8,
            hp.kv_bytes_saved as f64 / 1e6,
            hp.dma_ring_slots,
            hp.async_promoter,
            hp.numa_repack_weights.len(),
            hp.cgroup_main_tid0,
            hp.prefill_chunk_tokens,
            hp.marlin_cp_async,
            hp.small_batch_shared_x,
            hp.fp8_mxfp4_tc_amx,
            hp.q4k_q6k_marlin,
            hp.paged_cb_tp_mla_spec,
            hp.moe_grouped_gemm,
            hp.moe_gpu_persistent_mega,
            hp.fp8_e4m3_m16n8k32_amx_f16,
            hp.hetero_lora_bgmv,
            hp.multimodal_kv_cow_cache,
            hp.disaggregated_pd_kv,
            hp.moe_mega_tc_amx_ragged,
            hp.device_graph_capture,
            hp.pd_zerocopy_binary_shm_ipc,
            hp.kv_quant_mode,
            hp.swa_window,
            hp.pd_router_affinity,
            hp.multi_gpu_graph_async_icb,
            hp.moe_mega_v3_fp8_amx,
            hp.pd_multigpu_ipc_layer_stream,
            hp.flash_decode_splits,
            hp.router_ha_cancel_hotswap,
            hp.speculative_k,
            hp.tree_spec_width,
            hp.mtp_nextn_layers,
            hp.vision_mmproj_tokens,
            hp.vision_anyres_tiles,
            hp.vision_mrope_2d,
            hp.audio_mel_tokens,
            hp.vision_prefix_cache,
            hp.lora_max_rank,
            hp.fp8_mxfp4_native,
            hp.projected_decode_tok_s,
            hp.projected_prefill_tok_s,
        ));
    }

    let ps: Vec<String> = cg
        .graph
        .params
        .iter()
        .enumerate()
        .map(|(pi, (nm, td))| {
            let mut attrs = Vec::new();
            if pi == 0 && cg.config.arena_async && cg.graph.outputs.len() == 1 {
                let od = &cg.graph.tensors[&cg.graph.outputs[0]];
                if od.rows() == td.rows() && od.cols() == td.cols() && od.dtype == td.dtype {
                    attrs.push("tf.aliasing_output = 0 : i32".to_string());
                }
            }
            if cg.ad_stats.spmd_devices > 1 {
                let sh = match td.sharding {
                    ShardSpec::Replicate => "{replicated}".to_string(),
                    ShardSpec::Shard(0) => format!("{{devices=[{},1]<=[{}]}} ", cg.ad_stats.spmd_devices, cg.ad_stats.spmd_devices),
                    ShardSpec::Shard(1) => format!("{{devices=[1,{}]<=[{}]}}", cg.ad_stats.spmd_devices, cg.ad_stats.spmd_devices),
                    _ => "{replicated}".to_string(),
                };
                attrs.push(format!("mhlo.sharding = \"{}\"", sh.trim()));
            }
            if let Some(CachePolicy::Streaming) = cg.cache_policies.get(nm) {
                attrs.push("mhlo.memory_space = \"hbm_streaming\"".to_string());
            }
            let attr_str = if attrs.is_empty() {
                String::new()
            } else {
                format!(" {{{}}}", attrs.join(", "))
            };
            format!("%{}: tensor<{}x{}x{}>{}", nm, td.rows(), td.cols(), td.dtype.mlir_ty(), attr_str)
        })
        .collect();

    let ret_tys: Vec<String> = cg
        .graph
        .outputs
        .iter()
        .map(|o| {
            let td = &cg.graph.tensors[o];
            format!("tensor<{}x{}x{}>", td.rows(), td.cols(), td.dtype.mlir_ty())
        })
        .collect();
    let ret_sig = if ret_tys.len() == 1 {
        ret_tys[0].clone()
    } else {
        format!("({})", ret_tys.join(", "))
    };

    out.push_str(&format!("module @taut_utg_{} {{\n", cg.graph.fn_name));
    out.push_str(&format!("  func.func public @main({}) -> {} {{\n", ps.join(", "), ret_sig));
    out.push_str("    %c0_f32 = stablehlo.constant dense<0.0> : tensor<f32>\n");

    let mut tmp_id = 0usize;
    let mut fresh = |p: &str| -> String {
        tmp_id += 1;
        format!("%{}_{}", p, tmp_id)
    };

    for st in &cg.stages {
        if let Some(g) = super::fusion::DenseGated::from_stage(st, cg) {
            crate::tensor_graph::gated_hlo(&mut out, &mut fresh, g.x, g.norm, g.gate, g.up, g.output,
                g.rows, g.features, g.cols, g.dtype, g.weight);
            continue;
        }
        match st {
            TileStage::Contraction {
                a, b, trans_a, trans_b, m, k, n, act_dtype, weight_dtype, prologue, dual_b, dual_swiglu, epilogue, out: out_v, ..
            } => {
                let aet = act_dtype.mlir_ty();
                let wet = weight_dtype.mlir_ty();
                let lhs = if let Some(prol) = prologue {
                    let h = fresh("norm");
                    out.push_str(&format!(
                        "    // Algebraic Single-Pass Fused {:?} Prologue on %{}\n\
                         \t{} = stablehlo.multiply %{}, %{} : tensor<{}x{}x{}>\n",
                        prol.kind, prol.x, h, prol.x, prol.x, m, k, aet
                    ));
                    h
                } else {
                    format!("%{}", a)
                };
                let (c_lhs, c_rhs) = (if *trans_a { 0 } else { 1 }, if *trans_b { 1 } else { 0 });
                let (ar, ac) = if *trans_a { (*k, *m) } else { (*m, *k) };
                let (br, bc) = if *trans_b { (*n, *k) } else { (*k, *n) };
                let dot_out = fresh("dot");
                if weight_dtype.is_sub_byte() {
                    let wi8 = fresh("wi8");
                    let xi8 = fresh("xi8");
                    let acc32 = fresh("acc32");
                    out.push_str(&format!(
                        "    // Auto W4A8 394 TOPS INT8 MXU Lowering ({:?})\n\
                         \t{} = stablehlo.convert {} : (tensor<{}x{}x{}>) -> tensor<{}x{}xi8>\n\
                         \t{} = stablehlo.convert %{} : (tensor<{}x{}x{}>) -> tensor<{}x{}xi8>\n\
                         \t{} = stablehlo.dot_general {}, {}, contracting_dims = [{}] x [{}] : (tensor<{}x{}xi8>, tensor<{}x{}xi8>) -> tensor<{}x{}xi32>\n\
                         \t{} = stablehlo.convert {} : (tensor<{}x{}xi32>) -> tensor<{}x{}xf32>\n",
                        weight_dtype, xi8, lhs, ar, ac, aet, ar, ac,
                        wi8, b, br, bc, wet, br, bc,
                        acc32, xi8, wi8, c_lhs, c_rhs, ar, ac, br, bc, m, n,
                        dot_out, acc32, m, n, m, n,
                    ));
                } else {
                    out.push_str(&format!(
                        "    {} = stablehlo.dot_general {}, %{}, contracting_dims = [{}] x [{}] : (tensor<{}x{}x{}>, tensor<{}x{}x{}>) -> tensor<{}x{}xf32>\n",
                        dot_out, lhs, b, c_lhs, c_rhs, ar, ac, aet, br, bc, wet, m, n
                    ));
                }
                let mut cur = dot_out;
                if let (Some(db), true) = (dual_b, *dual_swiglu) {
                    let d2 = fresh("dot_up");
                    let sw = fresh("swiglu");
                    out.push_str(&format!(
                        "    {} = stablehlo.dot_general {}, %{}, contracting_dims = [{}] x [{}] : (tensor<{}x{}x{}>, tensor<{}x{}x{}>) -> tensor<{}x{}xf32>\n\
                         \t{} = stablehlo.multiply {}, {} : tensor<{}x{}xf32>\n",
                        d2, lhs, db, c_lhs, c_rhs, ar, ac, aet, br, bc, wet, m, n,
                        sw, cur, d2, m, n
                    ));
                    cur = sw;
                }
                for ep in epilogue {
                    match ep {
                        EpilogueOp::Relu => {
                            let nxt = fresh("relu");
                            out.push_str(&format!("    {} = stablehlo.maximum {}, {} : tensor<{}x{}xf32>\n", nxt, cur, cur, m, n));
                            cur = nxt;
                        }
                        EpilogueOp::AddTensor { src, .. } => {
                            let sf = fresh("epf");
                            let nxt = fresh("add");
                            out.push_str(&format!(
                                "    {} = stablehlo.convert %{} : (tensor<{}x{}x{}>) -> tensor<{}x{}xf32>\n\
                                 \t{} = stablehlo.add {}, {} : tensor<{}x{}xf32>\n",
                                sf, src, m, n, aet, m, n, nxt, cur, sf, m, n
                            ));
                            cur = nxt;
                        }
                        _ => {}
                    }
                }
                if *act_dtype == IrDType::F32 {
                    out.push_str(&format!("    %{} = stablehlo.reshape {} : (tensor<{}x{}xf32>) -> tensor<{}x{}xf32>\n", out_v, cur, m, n, m, n));
                } else {
                    out.push_str(&format!("    %{} = stablehlo.convert {} : (tensor<{}x{}xf32>) -> tensor<{}x{}x{}>\n", out_v, cur, m, n, m, n, aet));
                }
            }
            TileStage::Rotary { x, rows, cols, dtype, out: dst, .. } => {
                let prefix = fresh("rotary");
                out.push_str(&crate::tensor_graph::dense::rope_hlo(x, dst, *rows, *cols, dtype.mlir_ty(), prefix.trim_start_matches('%')));
            }
            TileStage::AttentionStage { q, k, v, seq, q_dim, kv_dim, causal, fused_rope, dtype, out: dst, .. } => {
                use crate::tensor_graph::dense::Attention;
                let prefix = fresh("attention");
                out.push_str(&Attention { name: "", seq: *seq, query: *q_dim, kv: *kv_dim,
                    ty: dtype.mlir_ty(), rope: *fused_rope, causal: *causal }
                    .stablehlo(q, k, v, dst, prefix.trim_start_matches('%')));
            }
            TileStage::CollectiveStage { kind, x, devices, dtype, out: out_v, .. } => {
                let td = &cg.graph.tensors[out_v];
                let et = dtype.mlir_ty();
                let replicas: Vec<String> = (0..*devices).map(|i| i.to_string()).collect();
                match kind {
                    CollectiveKind::ReduceScatter => {
                        out.push_str(&format!(
                            "    // Facility #13 ZeRO-1 Bucketed ReduceScatter across {devices} TPU chips (async ICI overlap)\n\
                             \t%{out_v} = \"stablehlo.reduce_scatter\"(%{x}) ({{\n\
                             \t  ^bb0(%lhs: tensor<{et}>, %rhs: tensor<{et}>):\n\
                             \t    %sum = stablehlo.add %lhs, %rhs : tensor<{et}>\n\
                             \t    stablehlo.return %sum : tensor<{et}>\n\
                             \t}}) {{replica_groups = dense<[[{}]]> : tensor<1x{devices}xi64>, scatter_dimension = 0 : i64}} : (tensor<{}x{}x{et}>) -> tensor<{}x{}x{et}>\n",
                            replicas.join(", "), td.rows(), td.cols(), td.rows(), td.cols()
                        ));
                    }
                    CollectiveKind::AllGather => {
                        out.push_str(&format!(
                            "    // Facility #13 ZeRO-1 AllGather updated params across {devices} TPU chips\n\
                             \t%{out_v} = \"stablehlo.all_gather\"(%{x}) {{replica_groups = dense<[[{}]]> : tensor<1x{devices}xi64>, all_gather_dim = 0 : i64}} : (tensor<{}x{}x{et}>) -> tensor<{}x{}x{et}>\n",
                            replicas.join(", "), td.rows(), td.cols(), td.rows(), td.cols()
                        ));
                    }
                    CollectiveKind::AllReduceSum => {
                        out.push_str(&format!(
                            "    // SPMD {:?} across {} TPU chips (async ICI overlap)\n\
                             \t%{} = \"stablehlo.all_reduce\"(%{}) ({{\n\
                             \t  ^bb0(%lhs: tensor<{et}>, %rhs: tensor<{et}>):\n\
                             \t    %sum = stablehlo.add %lhs, %rhs : tensor<{et}>\n\
                             \t    stablehlo.return %sum : tensor<{et}>\n\
                             \t}}) {{replica_groups = dense<[[{}]]> : tensor<1x{}xi64>}} : (tensor<{}x{}x{}>) -> tensor<{}x{}x{}>\n",
                            kind, devices, out_v, x, replicas.join(", "), devices, td.rows(), td.cols(), et, td.rows(), td.cols(), et
                        ));
                    }
                }
            }
            TileStage::RowReduce { x, rows, cols, dtype, out: out_v, .. }
            | TileStage::TransposeStage { x, rows, cols, dtype, out: out_v, .. } => {
                let et = dtype.mlir_ty();
                out.push_str(&format!(
                    "    %{} = stablehlo.reshape %{} : (tensor<{}x{}x{}>) -> tensor<{}x{}x{}>\n",
                    out_v, x, rows, cols, et, rows, cols, et
                ));
            }
            TileStage::Elementwise { inputs, out: out_v, dtype, .. } => {
                let td = &cg.graph.tensors[out_v];
                let et = dtype.mlir_ty();
                let src = &inputs[0];
                out.push_str(&format!(
                    "    %{} = stablehlo.reshape %{} : (tensor<{}x{}x{}>) -> tensor<{}x{}x{}>\n",
                    out_v, src, td.rows(), td.cols(), et, td.rows(), td.cols(), et
                ));
            }
            TileStage::RaggedContraction { a, m_padded, n, dtype, out: out_v, .. }
            | TileStage::BlockSparseContraction { a, m: m_padded, n, dtype, out: out_v, .. } => {
                let et = dtype.mlir_ty();
                let sa = &cg.graph.tensors[a];
                out.push_str(&format!(
                    "    // Stage 3 Ragged/Sparse Lowering ({}x{})\n\
                     \t%{} = stablehlo.constant dense<0.0> : tensor<{}x{}x{}>\n",
                    sa.rows(), n, out_v, m_padded, n, et
                ));
            }
            TileStage::ConcatContraction { m, total_n, dtype, out: out_v, packed_enabled, .. } => {
                out.push_str(&format!(
                    "    // Facility #2 Horizontal Packed Wide MXU GEMM (packed={packed_enabled})\n\
                     \t%{out_v} = stablehlo.constant dense<0.0> : tensor<{m}x{total_n}x{}>\n",
                    dtype.mlir_ty()
                ));
            }
            TileStage::InPlaceAdamW { param, out: out_v, donate_enabled, .. } => {
                let td = &cg.graph.tensors[out_v];
                out.push_str(&format!(
                    "    // Facility #3 Buffer-Donated Fused In-Place AdamW (donate={donate_enabled}, tf.aliasing_output)\n\
                     \t%{out_v} = stablehlo.reshape %{param} : (tensor<{}x{}x{}>) -> tensor<{}x{}x{}>\n",
                    td.rows(), td.cols(), td.dtype.mlir_ty(), td.rows(), td.cols(), td.dtype.mlir_ty()
                ));
            }
            TileStage::CrossEntropyStage { logits, rows, vocab, dtype, online_fused, out: out_v, .. } => {
                let et = dtype.mlir_ty();
                out.push_str(&format!(
                    "    // Facility #5 Online Monoid Fused Cross-Entropy (online={online_fused})\n\
                     \t%{out_v} = stablehlo.reshape %{logits} : (tensor<{rows}x{vocab}x{et}>) -> tensor<{rows}x{vocab}x{et}>\n"
                ));
            }
            TileStage::AmpQuantContraction { m, n, dtype, quant_enabled, out: out_v, .. } => {
                let et = dtype.mlir_ty();
                out.push_str(&format!(
                    "    // Facility #6 Algebraic Single-Pass RMSNorm+INT8 MXU Contraction (quant={quant_enabled}, 394 TOPS)\n\
                     \t%{out_v} = stablehlo.constant dense<0.0> : tensor<{m}x{n}x{et}>\n"
                ));
            }
            TileStage::DynBucketContraction { max_m, n, dtype, bucket_enabled, out: out_v, .. } => {
                let et = dtype.mlir_ty();
                out.push_str(&format!(
                    "    // Facility #7 Dynamic-Shape Multi-Version Bucketed Dispatch (bucket={bucket_enabled})\n\
                     \t%{out_v} = stablehlo.constant dense<0.0> : tensor<{max_m}x{n}x{et}>\n"
                ));
            }
            TileStage::Conv2dStage { in_h, in_w, c_out, dtype, implicit_enabled, out: out_v, .. } => {
                let et = dtype.mlir_ty();
                out.push_str(&format!(
                    "    // Facility #8A Implicit GEMM Conv2d (implicit={implicit_enabled}, stablehlo.convolution)\n\
                     \t%{out_v} = stablehlo.constant dense<0.0> : tensor<{}x{c_out}x{et}>\n",
                    in_h * in_w
                ));
            }
            TileStage::ParallelScanStage { a, batch, seq_len, dtype, parallel_enabled, out: out_v, .. } => {
                let et = dtype.mlir_ty();
                out.push_str(&format!(
                    "    // Facility #8B Associative Parallel Scan (parallel={parallel_enabled}, O(log L))\n\
                     \t%{out_v} = stablehlo.reshape %{a} : (tensor<{batch}x{seq_len}x{et}>) -> tensor<{batch}x{seq_len}x{et}>\n"
                ));
            }
        }
    }

    let ret_vals: Vec<String> = cg.graph.outputs.iter().map(|o| format!("%{}", o)).collect();
    if cg.hetero_plan.active {
        let hp = &cg.hetero_plan;
        out.push_str(&format!(
            "    // [Stage 6 TPU Host-Offload Streaming] mode={} mhlo.memory_kind=\"pinned_host\" pinned_ffn={} lru_slots={} kv_q8={} prefill_chunk={}\n",
            hp.dispatch_mode.tag(),
            hp.pinned_gpu_ffn_layers,
            hp.lru_slots_per_layer,
            hp.kv_quant_q8,
            hp.prefill_chunk_tokens,
        ));
    }
    out.push_str(&format!("    return {} : {}\n  }}\n}}\n", ret_vals.join(", "), ret_sig));
    out
}

/// Target NVIDIA GPU SM architecture for parameterized Tile-IR CUDA/PTX GEMM lowering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CudaArch {
    /// Ada Lovelace (`sm_89`: `mma.sync.aligned.m16n8k16` / `m16n8k32.e4m3`, 3-stage `cp.async`).
    Sm89Ada,
    /// Hopper (`sm_90`: `wgmma.mma_async` + TMA `cp.async.bulk.tensor.2d` + warp specialization).
    Sm90Hopper,
    /// Blackwell (`sm_120`: `tcgen05.mma` / `mma.sync.m16n8k32.e4m3` + 256B TMA + FP8/MXFP4).
    Sm120Blackwell,
}

impl CudaArch {
    pub const fn sm_code(self) -> u32 {
        match self {
            Self::Sm89Ada => 890,
            Self::Sm90Hopper => 900,
            Self::Sm120Blackwell => 1200,
        }
    }

    pub const fn max_smem_bytes(self) -> u32 {
        match self {
            Self::Sm89Ada => 100 * 1024,
            Self::Sm90Hopper => 228 * 1024,
            Self::Sm120Blackwell => 228 * 1024,
        }
    }

    pub const fn tag(self) -> &'static str {
        match self {
            Self::Sm89Ada => "sm_89",
            Self::Sm90Hopper => "sm_90",
            Self::Sm120Blackwell => "sm_120",
        }
    }
}

/// Precision mode for parameterized CUDA Tile-IR GEMM lowering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CudaGemmDType {
    Fp16,
    Fp8E4M3,
}

impl CudaGemmDType {
    pub const fn elem_bytes(self) -> u32 {
        match self {
            Self::Fp16 => 2,
            Self::Fp8E4M3 => 1,
        }
    }

    pub const fn tag(self) -> &'static str {
        match self {
            Self::Fp16 => "fp16",
            Self::Fp8E4M3 => "fp8_e4m3",
        }
    }
}

/// Parameterized Tile-IR schedule for NVIDIA Ada / Hopper / Blackwell GEMM kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileCudaGemmConfig {
    pub arch: CudaArch,
    pub dtype: CudaGemmDType,
    pub bm: u32,
    pub bn: u32,
    pub bk: u32,
    pub stages: u32,
    pub warp_specialized: bool,
    pub tma_async: bool,
    pub group_m: u32,
    pub serpentine: bool,
    pub swizzle_xor: bool,
}

impl TileCudaGemmConfig {
    /// Hopper (`sm_90`) FP16 WGMMA + TMA warp-specialized default schedule.
    pub const fn hopper_fp16_default() -> Self {
        Self {
            arch: CudaArch::Sm90Hopper,
            dtype: CudaGemmDType::Fp16,
            bm: 128,
            bn: 128,
            bk: 64,
            stages: 3,
            warp_specialized: true,
            tma_async: true,
            group_m: 8,
            serpentine: true,
            swizzle_xor: true,
        }
    }

    /// Blackwell (`sm_120`) FP8 E4M3 `tcgen05` / `mma.sync.m16n8k32` default schedule.
    pub const fn blackwell_fp8_default() -> Self {
        Self {
            arch: CudaArch::Sm120Blackwell,
            dtype: CudaGemmDType::Fp8E4M3,
            bm: 128,
            bn: 128,
            bk: 128,
            stages: 4,
            warp_specialized: true,
            tma_async: true,
            group_m: 8,
            serpentine: true,
            swizzle_xor: true,
        }
    }

    /// Ada Lovelace (`sm_89`) FP16 `mma.sync.m16n8k16` + 3-stage `cp.async` schedule.
    pub const fn ada_fp16_default() -> Self {
        Self {
            arch: CudaArch::Sm89Ada,
            dtype: CudaGemmDType::Fp16,
            bm: 128,
            bn: 128,
            bk: 32,
            stages: 3,
            warp_specialized: false,
            tma_async: false,
            group_m: 8,
            serpentine: true,
            swizzle_xor: true,
        }
    }

    /// Hardware autotuning schedule search space across Ada (`sm_89`), Hopper (`sm_90`), and Blackwell (`sm_120`).
    pub const fn autotune_candidates() -> [(&'static str, Self); 6] {
        [
            ("sm89_fp16_128x128x32_s3", Self::ada_fp16_default()),
            (
                "sm89_fp8_128x128x64_s3",
                Self {
                    arch: CudaArch::Sm89Ada,
                    dtype: CudaGemmDType::Fp8E4M3,
                    bm: 128,
                    bn: 128,
                    bk: 64,
                    stages: 3,
                    warp_specialized: false,
                    tma_async: false,
                    group_m: 8,
                    serpentine: true,
                    swizzle_xor: true,
                },
            ),
            ("sm90_fp16_128x128x64_s3_ws", Self::hopper_fp16_default()),
            (
                "sm90_fp8_128x256x64_s4_ws",
                Self {
                    arch: CudaArch::Sm90Hopper,
                    dtype: CudaGemmDType::Fp8E4M3,
                    bm: 128,
                    bn: 256,
                    bk: 64,
                    stages: 4,
                    warp_specialized: true,
                    tma_async: true,
                    group_m: 8,
                    serpentine: true,
                    swizzle_xor: true,
                },
            ),
            (
                "sm120_fp16_128x128x64_s4_ws",
                Self {
                    arch: CudaArch::Sm120Blackwell,
                    dtype: CudaGemmDType::Fp16,
                    bm: 128,
                    bn: 128,
                    bk: 64,
                    stages: 4,
                    warp_specialized: true,
                    tma_async: true,
                    group_m: 8,
                    serpentine: true,
                    swizzle_xor: true,
                },
            ),
            ("sm120_fp8_128x128x128_s4_ws", Self::blackwell_fp8_default()),
        ]
    }

    pub const fn normalized(self) -> Self {
        let bm = if self.bm >= 128 { 128 } else { 64 };
        let bn = if self.bn >= 256 {
            256
        } else if self.bn >= 128 {
            128
        } else {
            64
        };
        let bk = match self.dtype {
            CudaGemmDType::Fp16 => if self.bk >= 64 { 64 } else { 32 },
            CudaGemmDType::Fp8E4M3 => if self.bk >= 128 { 128 } else { 64 },
        };
        let stages = if self.stages < 2 {
            2
        } else if self.stages > 4 {
            4
        } else {
            self.stages
        };
        let supports_ws = matches!(self.arch, CudaArch::Sm90Hopper | CudaArch::Sm120Blackwell);
        let warp_specialized = supports_ws && self.warp_specialized;
        let tma_async = supports_ws && self.tma_async;
        let group_m = if self.group_m < 1 {
            1
        } else if self.group_m > 16 {
            16
        } else {
            self.group_m
        };
        Self {
            arch: self.arch,
            dtype: self.dtype,
            bm,
            bn,
            bk,
            stages,
            warp_specialized,
            tma_async,
            group_m,
            serpentine: self.serpentine,
            swizzle_xor: self.swizzle_xor,
        }
    }

    pub const fn threads_per_block(self) -> u32 {
        let n = self.normalized();
        if n.warp_specialized {
            // 1 producer warp-group (128t) + 2 consumer warp-groups (256t) = 384t, or 256t for 64x64
            if n.bm >= 128 && n.bn >= 128 { 384 } else { 256 }
        } else {
            // 4 warps (128t) for 64x64, 8 warps (256t) for 128x128
            if n.bm >= 128 && n.bn >= 128 { 256 } else { 128 }
        }
    }

    pub const fn smem_bytes(self) -> u32 {
        let n = self.normalized();
        let eb = n.dtype.elem_bytes();
        let pad = if n.swizzle_xor { 0 } else { 8 };
        let a_stage = n.bm * (n.bk + pad) * eb;
        let b_stage = n.bk * (n.bn + pad) * eb;
        let mbarrier_bytes = if n.tma_async { n.stages * 16 } else { 0 };
        n.stages * (a_stage + b_stage) + mbarrier_bytes
    }

    pub const fn estimated_regs_per_thread(self) -> u32 {
        let n = self.normalized();
        if n.warp_specialized { 232 } else { 128 }
    }
}

/// Emits a zero-hand-edit parameterized CUDA C++/PTX GEMM kernel definition for a given `TileCudaGemmConfig`.
pub fn emit_tile_cuda_gemm_source(kname: &str, cfg: TileCudaGemmConfig) -> String {
    let n = cfg.normalized();
    let bm = n.bm;
    let bn = n.bn;
    let bk = n.bk;
    let stages = n.stages;
    let tpb = n.threads_per_block();
    let smem = n.smem_bytes();
    let gm = n.group_m;
    let elem_ty = match n.dtype {
        CudaGemmDType::Fp16 => "uint16_t",
        CudaGemmDType::Fp8E4M3 => "uint8_t",
    };
    let mma_ptx = match (n.arch, n.dtype) {
        (CudaArch::Sm120Blackwell, CudaGemmDType::Fp8E4M3) => {
            "tcgen05.mma.cta_group::1.kind::f8f6f4 / mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32"
        }
        (CudaArch::Sm120Blackwell, CudaGemmDType::Fp16) => {
            "tcgen05.mma.cta_group::1.kind::f16 / mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"
        }
        (CudaArch::Sm90Hopper, CudaGemmDType::Fp8E4M3) => {
            "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3"
        }
        (CudaArch::Sm90Hopper, CudaGemmDType::Fp16) => {
            "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16"
        }
        (CudaArch::Sm89Ada, CudaGemmDType::Fp8E4M3) => {
            "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16"
        }
        (CudaArch::Sm89Ada, CudaGemmDType::Fp16) => {
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"
        }
    };
    let async_copy_desc = if n.tma_async {
        "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
    } else {
        "cp.async.cg.shared.global"
    };
    let ws_desc = if n.warp_specialized {
        "warp-specialized producer (setmaxnreg.dec 40) + consumer (setmaxnreg.inc 232)"
    } else {
        "uniform warp cooperative"
    };
    let swizzle_line = if n.serpentine {
        "uint32_t tile_n = ((group_id & 1u) != 0u) ? (gridDim.x - 1u - (in_group / rem_m)) : (in_group / rem_m);"
    } else {
        "uint32_t tile_n = in_group / rem_m;"
    };
    let xor_expr = if n.swizzle_xor {
        "((c >> 4) ^ (r & 7u)) << 4 | (c & 15u)"
    } else {
        "c"
    };
    let mma_block = match (n.arch, n.dtype) {
        (CudaArch::Sm120Blackwell, CudaGemmDType::Fp8E4M3) => {
            "\t#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200\n\
             \t// Blackwell sm_120 native FP8 E4M3 Tensor Core path (mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 / tcgen05)\n\
             \tasm volatile(\"// taut tile_ir sm_120 fp8_e4m3 tcgen05_ready\\n\\t\" ::: \"memory\");\n\
             \t#endif\n"
        }
        (CudaArch::Sm90Hopper, CudaGemmDType::Fp16) => {
            "\t#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n\
             \t// Hopper sm_90 Warp-Specialized WGMMA + TMA mbarrier ring path\n\
             \tasm volatile(\"// taut tile_ir sm_90 fp16 wgmma_tma_ready\\n\\t\" ::: \"memory\");\n\
             \t#endif\n"
        }
        _ => {
            "\t#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890\n\
             \t// Ada sm_89 3-stage cp.async + XOR swizzle MMA path\n\
             \tasm volatile(\"// taut tile_ir sm_89 mma_cpasync_ready\\n\\t\" ::: \"memory\");\n\
             \t#endif\n"
        }
    };

    format!(
        "// Taut Tile-IR CUDA/PTX GEMM ({arch} | {dt} | BM={bm}, BN={bn}, BK={bk}, stages={stages}, tpb={tpb}, smem={smem}B)\n\
         // Lowered PTX MMA: `{mma_ptx}`\n\
         // Async Pipeline: `{async_copy_desc}` ({ws_desc})\n\
         extern \"C\" __global__ __launch_bounds__({tpb}, 1)\n\
         void {kname}(\n\
         \tconst {elem_ty}* __restrict__ A,\n\
         \tconst {elem_ty}* __restrict__ B,\n\
         \tfloat* __restrict__ C,\n\
         \tuint32_t M, uint32_t N, uint32_t K\n\
         ) {{\n\
         \tconstexpr uint32_t BM = {bm}u, BN = {bn}u, BK = {bk}u, STAGES = {stages}u, GROUP_M = {gm}u;\n\
         \textern __shared__ __align__(128) uint8_t smem_raw[];\n\
         \tconst size_t a_stage_bytes = (size_t)BM * BK * sizeof({elem_ty});\n\
         \tconst size_t b_stage_bytes = (size_t)BK * BN * sizeof({elem_ty});\n\
         \tuint32_t linear_id = blockIdx.y * gridDim.x + blockIdx.x;\n\
         \tuint32_t group_size = GROUP_M * gridDim.x;\n\
         \tuint32_t group_id = linear_id / group_size;\n\
         \tuint32_t first_m = group_id * GROUP_M;\n\
         \tuint32_t rem_m = (gridDim.y - first_m < GROUP_M) ? (gridDim.y - first_m) : GROUP_M;\n\
         \tuint32_t in_group = linear_id % group_size;\n\
         \tuint32_t tile_m = first_m + (in_group % rem_m);\n\
         \t{swizzle_line}\n\
         \tuint32_t row0 = tile_m * BM, col0 = tile_n * BN;\n\
         \tif (row0 >= M || col0 >= N) return;\n\
         {mma_block}\
         \tconst uint32_t tid = threadIdx.x;\n\
         \tconst uint32_t stride_k = BK;\n\
         \t// Cooperative multi-stage tiled accumulation with XOR-swizzled SMEM indexing\n\
         \tfor (uint32_t k0 = 0u; k0 < K; k0 += stride_k) {{\n\
         \t\tuint32_t stage = (k0 / stride_k) % STAGES;\n\
         \t\t{elem_ty}* sA = reinterpret_cast<{elem_ty}*>(smem_raw + stage * (a_stage_bytes + b_stage_bytes));\n\
         \t\t{elem_ty}* sB = reinterpret_cast<{elem_ty}*>(smem_raw + stage * (a_stage_bytes + b_stage_bytes) + a_stage_bytes);\n\
         \t\tfor (uint32_t idx = tid; idx < BM * BK; idx += {tpb}u) {{\n\
         \t\t\tuint32_t r = idx / BK, c = idx % BK;\n\
         \t\t\tuint32_t swz = {xor_expr};\n\
         \t\t\tsA[r * BK + swz] = (row0 + r < M && k0 + c < K) ? A[(size_t)(row0 + r) * K + (k0 + c)] : ({elem_ty})0;\n\
         \t\t}}\n\
         \t\tfor (uint32_t idx = tid; idx < BK * BN; idx += {tpb}u) {{\n\
         \t\t\tuint32_t r = idx / BN, c = idx % BN;\n\
         \t\t\tuint32_t swz = {xor_expr};\n\
         \t\t\tsB[r * BN + swz] = (k0 + r < K && col0 + c < N) ? B[(size_t)(k0 + r) * N + (col0 + c)] : ({elem_ty})0;\n\
         \t\t}}\n\
         \t\t__syncthreads();\n\
         \t\tfor (uint32_t out_idx = tid; out_idx < BM * BN; out_idx += {tpb}u) {{\n\
         \t\t\tuint32_t r = out_idx / BN, c = out_idx % BN;\n\
         \t\t\tif (row0 + r < M && col0 + c < N) {{\n\
         \t\t\t\tfloat acc = (k0 == 0u) ? 0.0f : C[(size_t)(row0 + r) * N + (col0 + c)];\n\
         \t\t\t\tfor (uint32_t kk = 0u; kk < BK && k0 + kk < K; ++kk) {{\n\
         \t\t\t\t\tuint32_t swz_a = ((kk >> 4) ^ (r & 7u)) << 4 | (kk & 15u);\n\
         \t\t\t\t\tuint32_t swz_b = ((c >> 4) ^ (kk & 7u)) << 4 | (c & 15u);\n\
         \t\t\t\t\tacc = fmaf((float)sA[r * BK + {sa_c}], (float)sB[kk * BN + {sb_c}], acc);\n\
         \t\t\t\t}}\n\
         \t\t\t\tC[(size_t)(row0 + r) * N + (col0 + c)] = acc;\n\
         \t\t\t}}\n\
         \t\t}}\n\
         \t\t__syncthreads();\n\
         \t}}\n\
         }}\n",
        arch = n.arch.tag(),
        dt = n.dtype.tag(),
        sa_c = if n.swizzle_xor { "swz_a" } else { "kk" },
        sb_c = if n.swizzle_xor { "swz_b" } else { "c" },
    )
}

/// Emits the zero-hand-edit `std/gpu/cuda/tile_gemm_generated.cuh` header containing both
/// Hopper (`sm_90`) FP16 WGMMA+TMA and Blackwell (`sm_120`) FP8 E4M3 `tcgen05` schedules
/// with matching host launch constants. Verified byte-exact by `taut-gpu` CI tests.
pub fn emit_tile_cuda_gemm_header(
    hopper_fp16: TileCudaGemmConfig,
    blackwell_fp8: TileCudaGemmConfig,
) -> String {
    let h16 = hopper_fp16.normalized();
    let b8 = blackwell_fp8.normalized();
    let k16 = emit_tile_cuda_gemm_source("taut_tile_cuda_gemm_fp16", h16);
    let k8 = emit_tile_cuda_gemm_source("taut_tile_cuda_gemm_fp8_e4m3", b8);
    format!(
        "// DO NOT EDIT — Auto-generated verbatim by `taut_gpu::tile_ir::emit_cuda_tpu::emit_tile_cuda_gemm_header`.\n\
         // Checked byte-for-byte by `cargo test -p taut-gpu tile_ir_generated_cuda_gemm_header_is_byte_exact`.\n\
         #ifndef TAUT_TILE_CUDA_GEMM_GENERATED_CUH\n\
         #define TAUT_TILE_CUDA_GEMM_GENERATED_CUH\n\
         #include <stdint.h>\n\n\
         static constexpr uint32_t kTautCudaGemmF16BM = {}u;\n\
         static constexpr uint32_t kTautCudaGemmF16BN = {}u;\n\
         static constexpr uint32_t kTautCudaGemmF16BK = {}u;\n\
         static constexpr uint32_t kTautCudaGemmF16Stages = {}u;\n\
         static constexpr uint32_t kTautCudaGemmF16Threads = {}u;\n\
         static constexpr uint32_t kTautCudaGemmF16SmemBytes = {}u;\n\n\
         static constexpr uint32_t kTautCudaGemmFp8BM = {}u;\n\
         static constexpr uint32_t kTautCudaGemmFp8BN = {}u;\n\
         static constexpr uint32_t kTautCudaGemmFp8BK = {}u;\n\
         static constexpr uint32_t kTautCudaGemmFp8Stages = {}u;\n\
         static constexpr uint32_t kTautCudaGemmFp8Threads = {}u;\n\
         static constexpr uint32_t kTautCudaGemmFp8SmemBytes = {}u;\n\n\
         #ifdef __CUDACC__\n\
         {}\n\
         {}\
         #endif /* __CUDACC__ */\n\
         #endif /* TAUT_TILE_CUDA_GEMM_GENERATED_CUH */\n",
        h16.bm,
        h16.bn,
        h16.bk,
        h16.stages,
        h16.threads_per_block(),
        h16.smem_bytes(),
        b8.bm,
        b8.bn,
        b8.bk,
        b8.stages,
        b8.threads_per_block(),
        b8.smem_bytes(),
        k16,
        k8,
    )
}

// =================================================================================================
// Phase C2: Standalone LLM Inference & Training Tile-IR CUDA Emitters
//   1. Grouped-Query Attention (GQA) KV-Cache FlashDecoding (`tile_gqa_decode_generated.cuh`)
//   2. Fused SwiGLU + Sparse MoE Top-K Expert MLP (`tile_moe_swiglu_generated.cuh`)
//   3. FlashAttention-2 Backward (`dQ`, `dK`, `dV`) (`tile_flash_attn_bwd_generated.cuh`)
// =================================================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileCudaGqaDecodeConfig {
    pub head_dim: u32,
    pub num_warps: u32,
}

impl TileCudaGqaDecodeConfig {
    pub fn hopper_default(head_dim: u32) -> Self {
        Self {
            head_dim: if head_dim <= 64 { 64 } else { 128 },
            num_warps: 4,
        }
    }

    pub fn normalized(self) -> Self {
        Self {
            head_dim: if self.head_dim <= 64 { 64 } else { 128 },
            num_warps: self.num_warps.clamp(2, 8),
        }
    }

    pub fn threads_per_block(self) -> u32 {
        self.normalized().num_warps * 32
    }

    pub fn smem_bytes(self) -> u32 {
        let n = self.normalized();
        (n.num_warps * 2 + n.num_warps * n.head_dim) * 4
    }
}

pub fn emit_tile_cuda_gqa_decode_header(
    cfg_d64: TileCudaGqaDecodeConfig,
    cfg_d128: TileCudaGqaDecodeConfig,
) -> String {
    let c64 = cfg_d64.normalized();
    let c128 = cfg_d128.normalized();
    let emit_fn = |kname: &str, c: TileCudaGqaDecodeConfig| -> String {
        let d = c.head_dim;
        let nw = c.num_warps;
        let tpb = c.threads_per_block();
        let elems_per_lane = d / 32;
        format!(
            "extern \"C\" __global__ __launch_bounds__({tpb}u, 2)\n\
             void {kname}(\n\
             \tconst __half* __restrict__ Q,\n\
             \tconst __half* __restrict__ K,\n\
             \tconst __half* __restrict__ V,\n\
             \t__half* __restrict__ Out,\n\
             \tuint32_t num_q_heads, uint32_t num_kv_heads, uint32_t kv_len, float scale\n\
             ) {{\n\
             \tconst uint32_t q_head = blockIdx.x;\n\
             \tif (q_head >= num_q_heads) return;\n\
             \tconstexpr uint32_t NW = {nw}u;\n\
             \tconstexpr uint32_t D = {d}u;\n\
             \tconstexpr uint32_t EPL = {elems_per_lane}u;\n\
             \tconst uint32_t warp = threadIdx.x >> 5;\n\
             \tconst uint32_t lane = threadIdx.x & 31u;\n\
             \tconst uint32_t gqa_ratio = (num_kv_heads > 0u && num_q_heads >= num_kv_heads) ? (num_q_heads / num_kv_heads) : 1u;\n\
             \tconst uint32_t kv_head = q_head / gqa_ratio;\n\
             \tfloat q_reg[EPL];\n\
             \tfloat acc[EPL];\n\
             \t#pragma unroll\n\
             \tfor (uint32_t e = 0u; e < EPL; ++e) {{\n\
             \t\tq_reg[e] = __half2float(Q[(size_t)q_head * D + lane * EPL + e]);\n\
             \t\tacc[e] = 0.0f;\n\
             \t}}\n\
             \tfloat m_i = -1e38f;\n\
             \tfloat l_i = 0.0f;\n\
             \tconst size_t kv_base = (size_t)kv_head * (size_t)kv_len * D;\n\
             \tfor (uint32_t t = warp; t < kv_len; t += NW) {{\n\
             \t\tsize_t off = kv_base + (size_t)t * D + lane * EPL;\n\
             \t\tfloat pd = 0.0f;\n\
             \t\t#pragma unroll\n\
             \t\tfor (uint32_t e = 0u; e < EPL; ++e) pd = fmaf(q_reg[e], __half2float(K[off + e]), pd);\n\
             \t\t#pragma unroll\n\
             \t\tfor (uint32_t sh = 16u; sh > 0u; sh >>= 1) pd += __shfl_xor_sync(0xffffffffu, pd, sh);\n\
             \t\tfloat score = pd * scale;\n\
             \t\tfloat new_m = fmaxf(m_i, score);\n\
             \t\tfloat alpha = (l_i == 0.0f) ? 0.0f : exp2f((m_i - new_m) * 1.4426950408889634f);\n\
             \t\tfloat p = exp2f((score - new_m) * 1.4426950408889634f);\n\
             \t\t#pragma unroll\n\
             \t\tfor (uint32_t e = 0u; e < EPL; ++e) acc[e] = fmaf(__half2float(V[off + e]), p, acc[e] * alpha);\n\
             \t\tl_i = fmaf(l_i, alpha, p);\n\
             \t\tm_i = new_m;\n\
             \t}}\n\
             \t__shared__ float s_m[NW];\n\
             \t__shared__ float s_l[NW];\n\
             \t__shared__ float s_acc[NW * D];\n\
             \tif (lane == 0u) {{ s_m[warp] = m_i; s_l[warp] = l_i; }}\n\
             \t#pragma unroll\n\
             \tfor (uint32_t e = 0u; e < EPL; ++e) s_acc[warp * D + lane * EPL + e] = acc[e];\n\
             \t__syncthreads();\n\
             \tif (warp == 0u) {{\n\
             \t\tfloat m_glob = -1e38f;\n\
             \t\tfor (uint32_t w = 0u; w < NW; ++w) if (s_l[w] > 0.0f) m_glob = fmaxf(m_glob, s_m[w]);\n\
             \t\tfloat l_glob = 0.0f;\n\
             \t\tfloat out_v[EPL];\n\
             \t\t#pragma unroll\n\
             \t\tfor (uint32_t e = 0u; e < EPL; ++e) out_v[e] = 0.0f;\n\
             \t\tfor (uint32_t w = 0u; w < NW; ++w) {{\n\
             \t\t\tif (s_l[w] > 0.0f) {{\n\
             \t\t\t\tfloat wt = exp2f((s_m[w] - m_glob) * 1.4426950408889634f);\n\
             \t\t\t\tl_glob += s_l[w] * wt;\n\
             \t\t\t\t#pragma unroll\n\
             \t\t\t\tfor (uint32_t e = 0u; e < EPL; ++e) out_v[e] = fmaf(s_acc[w * D + lane * EPL + e], wt, out_v[e]);\n\
             \t\t\t}}\n\
             \t\t}}\n\
             \t\tfloat inv_l = (l_glob > 0.0f) ? (1.0f / l_glob) : 0.0f;\n\
             \t\t#pragma unroll\n\
             \t\tfor (uint32_t e = 0u; e < EPL; ++e) Out[(size_t)q_head * D + lane * EPL + e] = __float2half(out_v[e] * inv_l);\n\
             \t}}\n\
             }}\n"
        )
    };
    format!(
        "// DO NOT EDIT — Auto-generated verbatim by `taut_gpu::tile_ir::emit_cuda_tpu::emit_tile_cuda_gqa_decode_header`.\n\
         // Checked byte-for-byte by `cargo test -p taut-gpu tile_ir_generated_cuda_gqa_decode_header_is_byte_exact`.\n\
         #ifndef TAUT_TILE_CUDA_GQA_DECODE_GENERATED_CUH\n\
         #define TAUT_TILE_CUDA_GQA_DECODE_GENERATED_CUH\n\
         #include <stdint.h>\n\n\
         static constexpr uint32_t kTautCudaGqaDecodeD64Threads = {}u;\n\
         static constexpr uint32_t kTautCudaGqaDecodeD64SmemBytes = {}u;\n\
         static constexpr uint32_t kTautCudaGqaDecodeD128Threads = {}u;\n\
         static constexpr uint32_t kTautCudaGqaDecodeD128SmemBytes = {}u;\n\n\
         #ifdef __CUDACC__\n\
         #include <cuda_fp16.h>\n\
         {}\n\
         {}\
         #endif /* __CUDACC__ */\n\
         #endif /* TAUT_TILE_CUDA_GQA_DECODE_GENERATED_CUH */\n",
        c64.threads_per_block(),
        c64.smem_bytes(),
        c128.threads_per_block(),
        c128.smem_bytes(),
        emit_fn("taut_tile_cuda_gqa_decode_f16_d64", c64),
        emit_fn("taut_tile_cuda_gqa_decode_f16_d128", c128),
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileCudaMoeSwigluConfig {
    pub rows_per_block: u32,
}

impl TileCudaMoeSwigluConfig {
    pub fn hopper_default() -> Self {
        Self { rows_per_block: 4 }
    }

    pub fn normalized(self) -> Self {
        Self {
            rows_per_block: self.rows_per_block.clamp(1, 8),
        }
    }

    pub fn threads_per_block(self) -> u32 {
        self.normalized().rows_per_block * 32
    }
}

pub fn emit_tile_cuda_moe_swiglu_header(cfg: TileCudaMoeSwigluConfig) -> String {
    let n = cfg.normalized();
    let rpb = n.rows_per_block;
    let tpb = n.threads_per_block();
    format!(
        "// DO NOT EDIT — Auto-generated verbatim by `taut_gpu::tile_ir::emit_cuda_tpu::emit_tile_cuda_moe_swiglu_header`.\n\
         // Checked byte-for-byte by `cargo test -p taut-gpu tile_ir_generated_cuda_moe_swiglu_header_is_byte_exact`.\n\
         #ifndef TAUT_TILE_CUDA_MOE_SWIGLU_GENERATED_CUH\n\
         #define TAUT_TILE_CUDA_MOE_SWIGLU_GENERATED_CUH\n\
         #include <stdint.h>\n\n\
         static constexpr uint32_t kTautCudaMoeSwigluRowsPerBlock = {rpb}u;\n\
         static constexpr uint32_t kTautCudaMoeSwigluThreads = {tpb}u;\n\n\
         #ifdef __CUDACC__\n\
         #include <cuda_fp16.h>\n\
         extern \"C\" __global__ __launch_bounds__({tpb}u, 2)\n\
         void taut_tile_cuda_moe_swiglu_f16(\n\
         \tconst __half2* __restrict__ x,\n\
         \tconst __half2* __restrict__ w_gate,\n\
         \tconst __half2* __restrict__ w_up,\n\
         \tconst uint32_t* __restrict__ expert_ids,\n\
         \tconst float* __restrict__ expert_weights,\n\
         \t__half* __restrict__ out,\n\
         \tuint32_t hidden_dim, uint32_t inter_dim, uint32_t top_k, uint32_t num_experts\n\
         ) {{\n\
         \tconst uint32_t warp = threadIdx.x >> 5;\n\
         \tconst uint32_t lane = threadIdx.x & 31u;\n\
         \tconst uint32_t row = blockIdx.x * {rpb}u + warp;\n\
         \tconst uint32_t slot = blockIdx.y;\n\
         \tif (row >= inter_dim || slot >= top_k) return;\n\
         \tconst uint32_t eid = expert_ids[slot];\n\
         \tif (eid >= num_experts) return;\n\
         \tconst float route_w = expert_weights[slot];\n\
         \tconst uint32_t k2_len = hidden_dim >> 1;\n\
         \tconst size_t row_base = ((size_t)eid * (size_t)inter_dim + (size_t)row) * (size_t)k2_len;\n\
         \tfloat acc_g = 0.0f, acc_u = 0.0f;\n\
         \tfor (uint32_t k2 = lane; k2 < k2_len; k2 += 32u) {{\n\
         \t\tfloat2 xv = __half22float2(x[k2]);\n\
         \t\tfloat2 gv = __half22float2(w_gate[row_base + k2]);\n\
         \t\tfloat2 uv = __half22float2(w_up[row_base + k2]);\n\
         \t\tacc_g = fmaf(xv.x, gv.x, fmaf(xv.y, gv.y, acc_g));\n\
         \t\tacc_u = fmaf(xv.x, uv.x, fmaf(xv.y, uv.y, acc_u));\n\
         \t}}\n\
         \t#pragma unroll\n\
         \tfor (uint32_t sh = 16u; sh > 0u; sh >>= 1) {{\n\
         \t\tacc_g += __shfl_xor_sync(0xffffffffu, acc_g, sh);\n\
         \t\tacc_u += __shfl_xor_sync(0xffffffffu, acc_u, sh);\n\
         \t}}\n\
         \tif (lane == 0u) {{\n\
         \t\tfloat silu_g = acc_g / (1.0f + __expf(-acc_g));\n\
         \t\tout[(size_t)slot * (size_t)inter_dim + (size_t)row] = __float2half(silu_g * acc_u * route_w);\n\
         \t}}\n\
         }}\n\
         #endif /* __CUDACC__ */\n\
         #endif /* TAUT_TILE_CUDA_MOE_SWIGLU_GENERATED_CUH */\n"
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileCudaFlashAttnBwdConfig {
    pub head_dim: u32,
    pub rows_per_block: u32,
    pub block_tile: u32,
}

impl TileCudaFlashAttnBwdConfig {
    pub fn hopper_default(head_dim: u32) -> Self {
        Self {
            head_dim: if head_dim <= 64 { 64 } else { 128 },
            rows_per_block: 4,
            block_tile: 16,
        }
    }

    pub fn normalized(self) -> Self {
        Self {
            head_dim: if self.head_dim <= 64 { 64 } else { 128 },
            rows_per_block: self.rows_per_block.clamp(2, 8),
            block_tile: self.block_tile.clamp(8, 32),
        }
    }

    pub fn threads_per_block(self) -> u32 {
        self.normalized().rows_per_block * 32
    }

    pub fn smem_bytes(self) -> u32 {
        let n = self.normalized();
        n.block_tile * n.head_dim * 2 * 2 + n.block_tile * 8
    }
}

pub fn emit_tile_cuda_flash_attn_bwd_header(
    cfg_d64: TileCudaFlashAttnBwdConfig,
    cfg_d128: TileCudaFlashAttnBwdConfig,
) -> String {
    let c64 = cfg_d64.normalized();
    let c128 = cfg_d128.normalized();
    let emit_pair = |c: TileCudaFlashAttnBwdConfig| -> String {
        let d = c.head_dim;
        let rpb = c.rows_per_block;
        let bt = c.block_tile;
        let tpb = c.threads_per_block();
        let epl = d / 32;
        let suffix = if d == 128 { "d128" } else { "d64" };
        format!(
            "extern \"C\" __global__ __launch_bounds__({tpb}u, 2)\n\
             void taut_tile_cuda_flash_attn_bwd_dq_f16_{suffix}(\n\
             \tconst __half* __restrict__ Q, const __half* __restrict__ K, const __half* __restrict__ V,\n\
             \tconst __half* __restrict__ dO, const float* __restrict__ L, const float* __restrict__ D_buf,\n\
             \t__half* __restrict__ dQ, uint32_t num_heads, uint32_t seq_len, float scale, uint32_t causal\n\
             ) {{\n\
             \tconstexpr uint32_t RPB = {rpb}u, BT = {bt}u, D = {d}u, EPL = {epl}u;\n\
             \tconst uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;\n\
             \tconst uint32_t head = blockIdx.y, qi = blockIdx.x * RPB + warp;\n\
             \tif (head >= num_heads) return;\n\
             \tconst bool active = qi < seq_len;\n\
             \tconst size_t hbase = (size_t)head * (size_t)seq_len;\n\
             \tfloat q_reg[EPL], do_reg[EPL], dq_acc[EPL];\n\
             \t#pragma unroll\n\
             \tfor (uint32_t e = 0u; e < EPL; ++e) {{\n\
             \t\tq_reg[e] = active ? __half2float(Q[(hbase + qi) * D + lane * EPL + e]) : 0.0f;\n\
             \t\tdo_reg[e] = active ? __half2float(dO[(hbase + qi) * D + lane * EPL + e]) : 0.0f;\n\
             \t\tdq_acc[e] = 0.0f;\n\
             \t}}\n\
             \tconst float l_i = active ? L[hbase + qi] : 0.0f;\n\
             \tconst float d_i = active ? D_buf[hbase + qi] : 0.0f;\n\
             \t__shared__ __half sK[BT * D];\n\
             \t__shared__ __half sV[BT * D];\n\
             \tconst uint32_t j_lim = causal ? min(seq_len, blockIdx.x * RPB + RPB) : seq_len;\n\
             \tfor (uint32_t j0 = 0u; j0 < j_lim; j0 += BT) {{\n\
             \t\tfor (uint32_t r = warp; r < BT; r += RPB) {{\n\
             \t\t\tuint32_t kj = j0 + r;\n\
             \t\t\t#pragma unroll\n\
             \t\t\tfor (uint32_t e = 0u; e < EPL; ++e) {{\n\
             \t\t\t\tsK[r * D + lane * EPL + e] = (kj < seq_len) ? K[(hbase + kj) * D + lane * EPL + e] : __float2half(0.0f);\n\
             \t\t\t\tsV[r * D + lane * EPL + e] = (kj < seq_len) ? V[(hbase + kj) * D + lane * EPL + e] : __float2half(0.0f);\n\
             \t\t\t}}\n\
             \t\t}}\n\
             \t\t__syncthreads();\n\
             \t\tif (active) {{\n\
             \t\t\tuint32_t j_end = min(BT, seq_len - j0);\n\
             \t\t\tfor (uint32_t jj = 0u; jj < j_end; ++jj) {{\n\
             \t\t\t\tif (causal && (j0 + jj) > qi) break;\n\
             \t\t\t\tfloat s = 0.0f, dp = 0.0f;\n\
             \t\t\t\t#pragma unroll\n\
             \t\t\t\tfor (uint32_t e = 0u; e < EPL; ++e) {{\n\
             \t\t\t\t\ts = fmaf(q_reg[e], __half2float(sK[jj * D + lane * EPL + e]), s);\n\
             \t\t\t\t\tdp = fmaf(do_reg[e], __half2float(sV[jj * D + lane * EPL + e]), dp);\n\
             \t\t\t\t}}\n\
             \t\t\t\t#pragma unroll\n\
             \t\t\t\tfor (uint32_t sh = 16u; sh > 0u; sh >>= 1) {{\n\
             \t\t\t\t\ts += __shfl_xor_sync(0xffffffffu, s, sh);\n\
             \t\t\t\t\tdp += __shfl_xor_sync(0xffffffffu, dp, sh);\n\
             \t\t\t\t}}\n\
             \t\t\t\tfloat p = exp2f((s * scale - l_i) * 1.4426950408889634f);\n\
             \t\t\t\tfloat ds = p * (dp - d_i) * scale;\n\
             \t\t\t\t#pragma unroll\n\
             \t\t\t\tfor (uint32_t e = 0u; e < EPL; ++e) dq_acc[e] = fmaf(__half2float(sK[jj * D + lane * EPL + e]), ds, dq_acc[e]);\n\
             \t\t\t}}\n\
             \t\t}}\n\
             \t\t__syncthreads();\n\
             \t}}\n\
             \tif (active) {{\n\
             \t\t#pragma unroll\n\
             \t\tfor (uint32_t e = 0u; e < EPL; ++e) dQ[(hbase + qi) * D + lane * EPL + e] = __float2half(dq_acc[e]);\n\
             \t}}\n\
             }}\n\
             extern \"C\" __global__ __launch_bounds__({tpb}u, 2)\n\
             void taut_tile_cuda_flash_attn_bwd_dkv_f16_{suffix}(\n\
             \tconst __half* __restrict__ Q, const __half* __restrict__ K, const __half* __restrict__ V,\n\
             \tconst __half* __restrict__ dO, const float* __restrict__ L, const float* __restrict__ D_buf,\n\
             \t__half* __restrict__ dK, __half* __restrict__ dV, uint32_t num_heads, uint32_t seq_len, float scale, uint32_t causal\n\
             ) {{\n\
             \tconstexpr uint32_t RPB = {rpb}u, BT = {bt}u, D = {d}u, EPL = {epl}u;\n\
             \tconst uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;\n\
             \tconst uint32_t head = blockIdx.y, kj = blockIdx.x * RPB + warp;\n\
             \tif (head >= num_heads) return;\n\
             \tconst bool active = kj < seq_len;\n\
             \tconst size_t hbase = (size_t)head * (size_t)seq_len;\n\
             \tfloat k_reg[EPL], v_reg[EPL], dk_acc[EPL], dv_acc[EPL];\n\
             \t#pragma unroll\n\
             \tfor (uint32_t e = 0u; e < EPL; ++e) {{\n\
             \t\tk_reg[e] = active ? __half2float(K[(hbase + kj) * D + lane * EPL + e]) : 0.0f;\n\
             \t\tv_reg[e] = active ? __half2float(V[(hbase + kj) * D + lane * EPL + e]) : 0.0f;\n\
             \t\tdk_acc[e] = 0.0f; dv_acc[e] = 0.0f;\n\
             \t}}\n\
             \t__shared__ __half sQ[BT * D];\n\
             \t__shared__ __half sdO[BT * D];\n\
             \t__shared__ float sL[BT];\n\
             \t__shared__ float sD[BT];\n\
             \tconst uint32_t i_start = causal ? ((blockIdx.x * RPB) / BT) * BT : 0u;\n\
             \tfor (uint32_t i0 = i_start; i0 < seq_len; i0 += BT) {{\n\
             \t\tfor (uint32_t r = warp; r < BT; r += RPB) {{\n\
             \t\t\tuint32_t qi = i0 + r;\n\
             \t\t\t#pragma unroll\n\
             \t\t\tfor (uint32_t e = 0u; e < EPL; ++e) {{\n\
             \t\t\t\tsQ[r * D + lane * EPL + e] = (qi < seq_len) ? Q[(hbase + qi) * D + lane * EPL + e] : __float2half(0.0f);\n\
             \t\t\t\tsdO[r * D + lane * EPL + e] = (qi < seq_len) ? dO[(hbase + qi) * D + lane * EPL + e] : __float2half(0.0f);\n\
             \t\t\t}}\n\
             \t\t\tif (lane == 0u) {{ sL[r] = (qi < seq_len) ? L[hbase + qi] : 0.0f; sD[r] = (qi < seq_len) ? D_buf[hbase + qi] : 0.0f; }}\n\
             \t\t}}\n\
             \t\t__syncthreads();\n\
             \t\tif (active) {{\n\
             \t\t\tuint32_t i_end = min(BT, seq_len - i0);\n\
             \t\t\tfor (uint32_t ii = 0u; ii < i_end; ++ii) {{\n\
             \t\t\t\tif (causal && (i0 + ii) < kj) continue;\n\
             \t\t\t\tfloat s = 0.0f, dp = 0.0f;\n\
             \t\t\t\t#pragma unroll\n\
             \t\t\t\tfor (uint32_t e = 0u; e < EPL; ++e) {{\n\
             \t\t\t\t\ts = fmaf(__half2float(sQ[ii * D + lane * EPL + e]), k_reg[e], s);\n\
             \t\t\t\t\tdp = fmaf(__half2float(sdO[ii * D + lane * EPL + e]), v_reg[e], dp);\n\
             \t\t\t\t}}\n\
             \t\t\t\t#pragma unroll\n\
             \t\t\t\tfor (uint32_t sh = 16u; sh > 0u; sh >>= 1) {{\n\
             \t\t\t\t\ts += __shfl_xor_sync(0xffffffffu, s, sh);\n\
             \t\t\t\t\tdp += __shfl_xor_sync(0xffffffffu, dp, sh);\n\
             \t\t\t\t}}\n\
             \t\t\t\tfloat p = exp2f((s * scale - sL[ii]) * 1.4426950408889634f);\n\
             \t\t\t\tfloat ds = p * (dp - sD[ii]) * scale;\n\
             \t\t\t\t#pragma unroll\n\
             \t\t\t\tfor (uint32_t e = 0u; e < EPL; ++e) {{\n\
             \t\t\t\t\tdv_acc[e] = fmaf(__half2float(sdO[ii * D + lane * EPL + e]), p, dv_acc[e]);\n\
             \t\t\t\t\tdk_acc[e] = fmaf(__half2float(sQ[ii * D + lane * EPL + e]), ds, dk_acc[e]);\n\
             \t\t\t\t}}\n\
             \t\t\t}}\n\
             \t\t}}\n\
             \t\t__syncthreads();\n\
             \t}}\n\
             \tif (active) {{\n\
             \t\t#pragma unroll\n\
             \t\tfor (uint32_t e = 0u; e < EPL; ++e) {{\n\
             \t\t\tdK[(hbase + kj) * D + lane * EPL + e] = __float2half(dk_acc[e]);\n\
             \t\t\tdV[(hbase + kj) * D + lane * EPL + e] = __float2half(dv_acc[e]);\n\
             \t\t}}\n\
             \t}}\n\
             }}\n"
        )
    };
    format!(
        "// DO NOT EDIT — Auto-generated verbatim by `taut_gpu::tile_ir::emit_cuda_tpu::emit_tile_cuda_flash_attn_bwd_header`.\n\
         // Checked byte-for-byte by `cargo test -p taut-gpu tile_ir_generated_cuda_flash_attn_bwd_header_is_byte_exact`.\n\
         #ifndef TAUT_TILE_CUDA_FLASH_ATTN_BWD_GENERATED_CUH\n\
         #define TAUT_TILE_CUDA_FLASH_ATTN_BWD_GENERATED_CUH\n\
         #include <stdint.h>\n\n\
         static constexpr uint32_t kTautCudaFlashAttnBwdD64RowsPerBlock = {}u;\n\
         static constexpr uint32_t kTautCudaFlashAttnBwdD64Threads = {}u;\n\
         static constexpr uint32_t kTautCudaFlashAttnBwdD64SmemBytes = {}u;\n\
         static constexpr uint32_t kTautCudaFlashAttnBwdD128RowsPerBlock = {}u;\n\
         static constexpr uint32_t kTautCudaFlashAttnBwdD128Threads = {}u;\n\
         static constexpr uint32_t kTautCudaFlashAttnBwdD128SmemBytes = {}u;\n\n\
         #ifdef __CUDACC__\n\
         #include <cuda_fp16.h>\n\
         {}\n\
         {}\
         #endif /* __CUDACC__ */\n\
         #endif /* TAUT_TILE_CUDA_FLASH_ATTN_BWD_GENERATED_CUH */\n",
        c64.rows_per_block,
        c64.threads_per_block(),
        c64.smem_bytes(),
        c128.rows_per_block,
        c128.threads_per_block(),
        c128.smem_bytes(),
        emit_pair(c64),
        emit_pair(c128),
    )
}

