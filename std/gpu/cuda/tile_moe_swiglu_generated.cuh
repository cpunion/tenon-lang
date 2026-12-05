// DO NOT EDIT — Auto-generated verbatim by `taut_gpu::tile_ir::emit_cuda_tpu::emit_tile_cuda_moe_swiglu_header`.
// Checked byte-for-byte by `cargo test -p taut-gpu tile_ir_generated_cuda_moe_swiglu_header_is_byte_exact`.
#ifndef TAUT_TILE_CUDA_MOE_SWIGLU_GENERATED_CUH
#define TAUT_TILE_CUDA_MOE_SWIGLU_GENERATED_CUH
#include <stdint.h>

static constexpr uint32_t kTautCudaMoeSwigluRowsPerBlock = 4u;
static constexpr uint32_t kTautCudaMoeSwigluThreads = 128u;

#ifdef __CUDACC__
#include <cuda_fp16.h>
extern "C" __global__ __launch_bounds__(128u, 2)
void taut_tile_cuda_moe_swiglu_f16(
	const __half2* __restrict__ x,
	const __half2* __restrict__ w_gate,
	const __half2* __restrict__ w_up,
	const uint32_t* __restrict__ expert_ids,
	const float* __restrict__ expert_weights,
	__half* __restrict__ out,
	uint32_t hidden_dim, uint32_t inter_dim, uint32_t top_k, uint32_t num_experts
) {
	const uint32_t warp = threadIdx.x >> 5;
	const uint32_t lane = threadIdx.x & 31u;
	const uint32_t row = blockIdx.x * 4u + warp;
	const uint32_t slot = blockIdx.y;
	if (row >= inter_dim || slot >= top_k) return;
	const uint32_t eid = expert_ids[slot];
	if (eid >= num_experts) return;
	const float route_w = expert_weights[slot];
	const uint32_t k2_len = hidden_dim >> 1;
	const size_t row_base = ((size_t)eid * (size_t)inter_dim + (size_t)row) * (size_t)k2_len;
	float acc_g = 0.0f, acc_u = 0.0f;
	for (uint32_t k2 = lane; k2 < k2_len; k2 += 32u) {
		float2 xv = __half22float2(x[k2]);
		float2 gv = __half22float2(w_gate[row_base + k2]);
		float2 uv = __half22float2(w_up[row_base + k2]);
		acc_g = fmaf(xv.x, gv.x, fmaf(xv.y, gv.y, acc_g));
		acc_u = fmaf(xv.x, uv.x, fmaf(xv.y, uv.y, acc_u));
	}
	#pragma unroll
	for (uint32_t sh = 16u; sh > 0u; sh >>= 1) {
		acc_g += __shfl_xor_sync(0xffffffffu, acc_g, sh);
		acc_u += __shfl_xor_sync(0xffffffffu, acc_u, sh);
	}
	if (lane == 0u) {
		float silu_g = acc_g / (1.0f + __expf(-acc_g));
		out[(size_t)slot * (size_t)inter_dim + (size_t)row] = __float2half(silu_g * acc_u * route_w);
	}
}
#endif /* __CUDACC__ */
#endif /* TAUT_TILE_CUDA_MOE_SWIGLU_GENERATED_CUH */
