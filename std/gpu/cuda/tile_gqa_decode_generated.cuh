// DO NOT EDIT — Auto-generated verbatim by `taut_gpu::tile_ir::emit_cuda_tpu::emit_tile_cuda_gqa_decode_header`.
// Checked byte-for-byte by `cargo test -p taut-gpu tile_ir_generated_cuda_gqa_decode_header_is_byte_exact`.
#ifndef TAUT_TILE_CUDA_GQA_DECODE_GENERATED_CUH
#define TAUT_TILE_CUDA_GQA_DECODE_GENERATED_CUH
#include <stdint.h>

static constexpr uint32_t kTautCudaGqaDecodeD64Threads = 128u;
static constexpr uint32_t kTautCudaGqaDecodeD64SmemBytes = 1056u;
static constexpr uint32_t kTautCudaGqaDecodeD128Threads = 128u;
static constexpr uint32_t kTautCudaGqaDecodeD128SmemBytes = 2080u;

#ifdef __CUDACC__
#include <cuda_fp16.h>
extern "C" __global__ __launch_bounds__(128u, 2)
void taut_tile_cuda_gqa_decode_f16_d64(
	const __half* __restrict__ Q,
	const __half* __restrict__ K,
	const __half* __restrict__ V,
	__half* __restrict__ Out,
	uint32_t num_q_heads, uint32_t num_kv_heads, uint32_t kv_len, float scale
) {
	const uint32_t q_head = blockIdx.x;
	if (q_head >= num_q_heads) return;
	constexpr uint32_t NW = 4u;
	constexpr uint32_t D = 64u;
	constexpr uint32_t EPL = 2u;
	const uint32_t warp = threadIdx.x >> 5;
	const uint32_t lane = threadIdx.x & 31u;
	const uint32_t gqa_ratio = (num_kv_heads > 0u && num_q_heads >= num_kv_heads) ? (num_q_heads / num_kv_heads) : 1u;
	const uint32_t kv_head = q_head / gqa_ratio;
	float q_reg[EPL];
	float acc[EPL];
	#pragma unroll
	for (uint32_t e = 0u; e < EPL; ++e) {
		q_reg[e] = __half2float(Q[(size_t)q_head * D + lane * EPL + e]);
		acc[e] = 0.0f;
	}
	float m_i = -1e38f;
	float l_i = 0.0f;
	const size_t kv_base = (size_t)kv_head * (size_t)kv_len * D;
	for (uint32_t t = warp; t < kv_len; t += NW) {
		size_t off = kv_base + (size_t)t * D + lane * EPL;
		float pd = 0.0f;
		#pragma unroll
		for (uint32_t e = 0u; e < EPL; ++e) pd = fmaf(q_reg[e], __half2float(K[off + e]), pd);
		#pragma unroll
		for (uint32_t sh = 16u; sh > 0u; sh >>= 1) pd += __shfl_xor_sync(0xffffffffu, pd, sh);
		float score = pd * scale;
		float new_m = fmaxf(m_i, score);
		float alpha = (l_i == 0.0f) ? 0.0f : exp2f((m_i - new_m) * 1.4426950408889634f);
		float p = exp2f((score - new_m) * 1.4426950408889634f);
		#pragma unroll
		for (uint32_t e = 0u; e < EPL; ++e) acc[e] = fmaf(__half2float(V[off + e]), p, acc[e] * alpha);
		l_i = fmaf(l_i, alpha, p);
		m_i = new_m;
	}
	__shared__ float s_m[NW];
	__shared__ float s_l[NW];
	__shared__ float s_acc[NW * D];
	if (lane == 0u) { s_m[warp] = m_i; s_l[warp] = l_i; }
	#pragma unroll
	for (uint32_t e = 0u; e < EPL; ++e) s_acc[warp * D + lane * EPL + e] = acc[e];
	__syncthreads();
	if (warp == 0u) {
		float m_glob = -1e38f;
		for (uint32_t w = 0u; w < NW; ++w) if (s_l[w] > 0.0f) m_glob = fmaxf(m_glob, s_m[w]);
		float l_glob = 0.0f;
		float out_v[EPL];
		#pragma unroll
		for (uint32_t e = 0u; e < EPL; ++e) out_v[e] = 0.0f;
		for (uint32_t w = 0u; w < NW; ++w) {
			if (s_l[w] > 0.0f) {
				float wt = exp2f((s_m[w] - m_glob) * 1.4426950408889634f);
				l_glob += s_l[w] * wt;
				#pragma unroll
				for (uint32_t e = 0u; e < EPL; ++e) out_v[e] = fmaf(s_acc[w * D + lane * EPL + e], wt, out_v[e]);
			}
		}
		float inv_l = (l_glob > 0.0f) ? (1.0f / l_glob) : 0.0f;
		#pragma unroll
		for (uint32_t e = 0u; e < EPL; ++e) Out[(size_t)q_head * D + lane * EPL + e] = __float2half(out_v[e] * inv_l);
	}
}

extern "C" __global__ __launch_bounds__(128u, 2)
void taut_tile_cuda_gqa_decode_f16_d128(
	const __half* __restrict__ Q,
	const __half* __restrict__ K,
	const __half* __restrict__ V,
	__half* __restrict__ Out,
	uint32_t num_q_heads, uint32_t num_kv_heads, uint32_t kv_len, float scale
) {
	const uint32_t q_head = blockIdx.x;
	if (q_head >= num_q_heads) return;
	constexpr uint32_t NW = 4u;
	constexpr uint32_t D = 128u;
	constexpr uint32_t EPL = 4u;
	const uint32_t warp = threadIdx.x >> 5;
	const uint32_t lane = threadIdx.x & 31u;
	const uint32_t gqa_ratio = (num_kv_heads > 0u && num_q_heads >= num_kv_heads) ? (num_q_heads / num_kv_heads) : 1u;
	const uint32_t kv_head = q_head / gqa_ratio;
	float q_reg[EPL];
	float acc[EPL];
	#pragma unroll
	for (uint32_t e = 0u; e < EPL; ++e) {
		q_reg[e] = __half2float(Q[(size_t)q_head * D + lane * EPL + e]);
		acc[e] = 0.0f;
	}
	float m_i = -1e38f;
	float l_i = 0.0f;
	const size_t kv_base = (size_t)kv_head * (size_t)kv_len * D;
	for (uint32_t t = warp; t < kv_len; t += NW) {
		size_t off = kv_base + (size_t)t * D + lane * EPL;
		float pd = 0.0f;
		#pragma unroll
		for (uint32_t e = 0u; e < EPL; ++e) pd = fmaf(q_reg[e], __half2float(K[off + e]), pd);
		#pragma unroll
		for (uint32_t sh = 16u; sh > 0u; sh >>= 1) pd += __shfl_xor_sync(0xffffffffu, pd, sh);
		float score = pd * scale;
		float new_m = fmaxf(m_i, score);
		float alpha = (l_i == 0.0f) ? 0.0f : exp2f((m_i - new_m) * 1.4426950408889634f);
		float p = exp2f((score - new_m) * 1.4426950408889634f);
		#pragma unroll
		for (uint32_t e = 0u; e < EPL; ++e) acc[e] = fmaf(__half2float(V[off + e]), p, acc[e] * alpha);
		l_i = fmaf(l_i, alpha, p);
		m_i = new_m;
	}
	__shared__ float s_m[NW];
	__shared__ float s_l[NW];
	__shared__ float s_acc[NW * D];
	if (lane == 0u) { s_m[warp] = m_i; s_l[warp] = l_i; }
	#pragma unroll
	for (uint32_t e = 0u; e < EPL; ++e) s_acc[warp * D + lane * EPL + e] = acc[e];
	__syncthreads();
	if (warp == 0u) {
		float m_glob = -1e38f;
		for (uint32_t w = 0u; w < NW; ++w) if (s_l[w] > 0.0f) m_glob = fmaxf(m_glob, s_m[w]);
		float l_glob = 0.0f;
		float out_v[EPL];
		#pragma unroll
		for (uint32_t e = 0u; e < EPL; ++e) out_v[e] = 0.0f;
		for (uint32_t w = 0u; w < NW; ++w) {
			if (s_l[w] > 0.0f) {
				float wt = exp2f((s_m[w] - m_glob) * 1.4426950408889634f);
				l_glob += s_l[w] * wt;
				#pragma unroll
				for (uint32_t e = 0u; e < EPL; ++e) out_v[e] = fmaf(s_acc[w * D + lane * EPL + e], wt, out_v[e]);
			}
		}
		float inv_l = (l_glob > 0.0f) ? (1.0f / l_glob) : 0.0f;
		#pragma unroll
		for (uint32_t e = 0u; e < EPL; ++e) Out[(size_t)q_head * D + lane * EPL + e] = __float2half(out_v[e] * inv_l);
	}
}
#endif /* __CUDACC__ */
#endif /* TAUT_TILE_CUDA_GQA_DECODE_GENERATED_CUH */
