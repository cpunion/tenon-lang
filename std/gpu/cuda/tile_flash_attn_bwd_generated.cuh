// DO NOT EDIT — Auto-generated verbatim by `taut_gpu::tile_ir::emit_cuda_tpu::emit_tile_cuda_flash_attn_bwd_header`.
// Checked byte-for-byte by `cargo test -p taut-gpu tile_ir_generated_cuda_flash_attn_bwd_header_is_byte_exact`.
#ifndef TAUT_TILE_CUDA_FLASH_ATTN_BWD_GENERATED_CUH
#define TAUT_TILE_CUDA_FLASH_ATTN_BWD_GENERATED_CUH
#include <stdint.h>

static constexpr uint32_t kTautCudaFlashAttnBwdD64RowsPerBlock = 4u;
static constexpr uint32_t kTautCudaFlashAttnBwdD64Threads = 128u;
static constexpr uint32_t kTautCudaFlashAttnBwdD64SmemBytes = 4224u;
static constexpr uint32_t kTautCudaFlashAttnBwdD128RowsPerBlock = 4u;
static constexpr uint32_t kTautCudaFlashAttnBwdD128Threads = 128u;
static constexpr uint32_t kTautCudaFlashAttnBwdD128SmemBytes = 8320u;

#ifdef __CUDACC__
#include <cuda_fp16.h>
extern "C" __global__ __launch_bounds__(128u, 2)
void taut_tile_cuda_flash_attn_bwd_dq_f16_d64(
	const __half* __restrict__ Q, const __half* __restrict__ K, const __half* __restrict__ V,
	const __half* __restrict__ dO, const float* __restrict__ L, const float* __restrict__ D_buf,
	__half* __restrict__ dQ, uint32_t num_heads, uint32_t seq_len, float scale, uint32_t causal
) {
	constexpr uint32_t RPB = 4u, BT = 16u, D = 64u, EPL = 2u;
	const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
	const uint32_t head = blockIdx.y, qi = blockIdx.x * RPB + warp;
	if (head >= num_heads) return;
	const bool active = qi < seq_len;
	const size_t hbase = (size_t)head * (size_t)seq_len;
	float q_reg[EPL], do_reg[EPL], dq_acc[EPL];
	#pragma unroll
	for (uint32_t e = 0u; e < EPL; ++e) {
		q_reg[e] = active ? __half2float(Q[(hbase + qi) * D + lane * EPL + e]) : 0.0f;
		do_reg[e] = active ? __half2float(dO[(hbase + qi) * D + lane * EPL + e]) : 0.0f;
		dq_acc[e] = 0.0f;
	}
	const float l_i = active ? L[hbase + qi] : 0.0f;
	const float d_i = active ? D_buf[hbase + qi] : 0.0f;
	__shared__ __half sK[BT * D];
	__shared__ __half sV[BT * D];
	const uint32_t j_lim = causal ? min(seq_len, blockIdx.x * RPB + RPB) : seq_len;
	for (uint32_t j0 = 0u; j0 < j_lim; j0 += BT) {
		for (uint32_t r = warp; r < BT; r += RPB) {
			uint32_t kj = j0 + r;
			#pragma unroll
			for (uint32_t e = 0u; e < EPL; ++e) {
				sK[r * D + lane * EPL + e] = (kj < seq_len) ? K[(hbase + kj) * D + lane * EPL + e] : __float2half(0.0f);
				sV[r * D + lane * EPL + e] = (kj < seq_len) ? V[(hbase + kj) * D + lane * EPL + e] : __float2half(0.0f);
			}
		}
		__syncthreads();
		if (active) {
			uint32_t j_end = min(BT, seq_len - j0);
			for (uint32_t jj = 0u; jj < j_end; ++jj) {
				if (causal && (j0 + jj) > qi) break;
				float s = 0.0f, dp = 0.0f;
				#pragma unroll
				for (uint32_t e = 0u; e < EPL; ++e) {
					s = fmaf(q_reg[e], __half2float(sK[jj * D + lane * EPL + e]), s);
					dp = fmaf(do_reg[e], __half2float(sV[jj * D + lane * EPL + e]), dp);
				}
				#pragma unroll
				for (uint32_t sh = 16u; sh > 0u; sh >>= 1) {
					s += __shfl_xor_sync(0xffffffffu, s, sh);
					dp += __shfl_xor_sync(0xffffffffu, dp, sh);
				}
				float p = exp2f((s * scale - l_i) * 1.4426950408889634f);
				float ds = p * (dp - d_i) * scale;
				#pragma unroll
				for (uint32_t e = 0u; e < EPL; ++e) dq_acc[e] = fmaf(__half2float(sK[jj * D + lane * EPL + e]), ds, dq_acc[e]);
			}
		}
		__syncthreads();
	}
	if (active) {
		#pragma unroll
		for (uint32_t e = 0u; e < EPL; ++e) dQ[(hbase + qi) * D + lane * EPL + e] = __float2half(dq_acc[e]);
	}
}
extern "C" __global__ __launch_bounds__(128u, 2)
void taut_tile_cuda_flash_attn_bwd_dkv_f16_d64(
	const __half* __restrict__ Q, const __half* __restrict__ K, const __half* __restrict__ V,
	const __half* __restrict__ dO, const float* __restrict__ L, const float* __restrict__ D_buf,
	__half* __restrict__ dK, __half* __restrict__ dV, uint32_t num_heads, uint32_t seq_len, float scale, uint32_t causal
) {
	constexpr uint32_t RPB = 4u, BT = 16u, D = 64u, EPL = 2u;
	const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
	const uint32_t head = blockIdx.y, kj = blockIdx.x * RPB + warp;
	if (head >= num_heads) return;
	const bool active = kj < seq_len;
	const size_t hbase = (size_t)head * (size_t)seq_len;
	float k_reg[EPL], v_reg[EPL], dk_acc[EPL], dv_acc[EPL];
	#pragma unroll
	for (uint32_t e = 0u; e < EPL; ++e) {
		k_reg[e] = active ? __half2float(K[(hbase + kj) * D + lane * EPL + e]) : 0.0f;
		v_reg[e] = active ? __half2float(V[(hbase + kj) * D + lane * EPL + e]) : 0.0f;
		dk_acc[e] = 0.0f; dv_acc[e] = 0.0f;
	}
	__shared__ __half sQ[BT * D];
	__shared__ __half sdO[BT * D];
	__shared__ float sL[BT];
	__shared__ float sD[BT];
	const uint32_t i_start = causal ? ((blockIdx.x * RPB) / BT) * BT : 0u;
	for (uint32_t i0 = i_start; i0 < seq_len; i0 += BT) {
		for (uint32_t r = warp; r < BT; r += RPB) {
			uint32_t qi = i0 + r;
			#pragma unroll
			for (uint32_t e = 0u; e < EPL; ++e) {
				sQ[r * D + lane * EPL + e] = (qi < seq_len) ? Q[(hbase + qi) * D + lane * EPL + e] : __float2half(0.0f);
				sdO[r * D + lane * EPL + e] = (qi < seq_len) ? dO[(hbase + qi) * D + lane * EPL + e] : __float2half(0.0f);
			}
			if (lane == 0u) { sL[r] = (qi < seq_len) ? L[hbase + qi] : 0.0f; sD[r] = (qi < seq_len) ? D_buf[hbase + qi] : 0.0f; }
		}
		__syncthreads();
		if (active) {
			uint32_t i_end = min(BT, seq_len - i0);
			for (uint32_t ii = 0u; ii < i_end; ++ii) {
				if (causal && (i0 + ii) < kj) continue;
				float s = 0.0f, dp = 0.0f;
				#pragma unroll
				for (uint32_t e = 0u; e < EPL; ++e) {
					s = fmaf(__half2float(sQ[ii * D + lane * EPL + e]), k_reg[e], s);
					dp = fmaf(__half2float(sdO[ii * D + lane * EPL + e]), v_reg[e], dp);
				}
				#pragma unroll
				for (uint32_t sh = 16u; sh > 0u; sh >>= 1) {
					s += __shfl_xor_sync(0xffffffffu, s, sh);
					dp += __shfl_xor_sync(0xffffffffu, dp, sh);
				}
				float p = exp2f((s * scale - sL[ii]) * 1.4426950408889634f);
				float ds = p * (dp - sD[ii]) * scale;
				#pragma unroll
				for (uint32_t e = 0u; e < EPL; ++e) {
					dv_acc[e] = fmaf(__half2float(sdO[ii * D + lane * EPL + e]), p, dv_acc[e]);
					dk_acc[e] = fmaf(__half2float(sQ[ii * D + lane * EPL + e]), ds, dk_acc[e]);
				}
			}
		}
		__syncthreads();
	}
	if (active) {
		#pragma unroll
		for (uint32_t e = 0u; e < EPL; ++e) {
			dK[(hbase + kj) * D + lane * EPL + e] = __float2half(dk_acc[e]);
			dV[(hbase + kj) * D + lane * EPL + e] = __float2half(dv_acc[e]);
		}
	}
}

extern "C" __global__ __launch_bounds__(128u, 2)
void taut_tile_cuda_flash_attn_bwd_dq_f16_d128(
	const __half* __restrict__ Q, const __half* __restrict__ K, const __half* __restrict__ V,
	const __half* __restrict__ dO, const float* __restrict__ L, const float* __restrict__ D_buf,
	__half* __restrict__ dQ, uint32_t num_heads, uint32_t seq_len, float scale, uint32_t causal
) {
	constexpr uint32_t RPB = 4u, BT = 16u, D = 128u, EPL = 4u;
	const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
	const uint32_t head = blockIdx.y, qi = blockIdx.x * RPB + warp;
	if (head >= num_heads) return;
	const bool active = qi < seq_len;
	const size_t hbase = (size_t)head * (size_t)seq_len;
	float q_reg[EPL], do_reg[EPL], dq_acc[EPL];
	#pragma unroll
	for (uint32_t e = 0u; e < EPL; ++e) {
		q_reg[e] = active ? __half2float(Q[(hbase + qi) * D + lane * EPL + e]) : 0.0f;
		do_reg[e] = active ? __half2float(dO[(hbase + qi) * D + lane * EPL + e]) : 0.0f;
		dq_acc[e] = 0.0f;
	}
	const float l_i = active ? L[hbase + qi] : 0.0f;
	const float d_i = active ? D_buf[hbase + qi] : 0.0f;
	__shared__ __half sK[BT * D];
	__shared__ __half sV[BT * D];
	const uint32_t j_lim = causal ? min(seq_len, blockIdx.x * RPB + RPB) : seq_len;
	for (uint32_t j0 = 0u; j0 < j_lim; j0 += BT) {
		for (uint32_t r = warp; r < BT; r += RPB) {
			uint32_t kj = j0 + r;
			#pragma unroll
			for (uint32_t e = 0u; e < EPL; ++e) {
				sK[r * D + lane * EPL + e] = (kj < seq_len) ? K[(hbase + kj) * D + lane * EPL + e] : __float2half(0.0f);
				sV[r * D + lane * EPL + e] = (kj < seq_len) ? V[(hbase + kj) * D + lane * EPL + e] : __float2half(0.0f);
			}
		}
		__syncthreads();
		if (active) {
			uint32_t j_end = min(BT, seq_len - j0);
			for (uint32_t jj = 0u; jj < j_end; ++jj) {
				if (causal && (j0 + jj) > qi) break;
				float s = 0.0f, dp = 0.0f;
				#pragma unroll
				for (uint32_t e = 0u; e < EPL; ++e) {
					s = fmaf(q_reg[e], __half2float(sK[jj * D + lane * EPL + e]), s);
					dp = fmaf(do_reg[e], __half2float(sV[jj * D + lane * EPL + e]), dp);
				}
				#pragma unroll
				for (uint32_t sh = 16u; sh > 0u; sh >>= 1) {
					s += __shfl_xor_sync(0xffffffffu, s, sh);
					dp += __shfl_xor_sync(0xffffffffu, dp, sh);
				}
				float p = exp2f((s * scale - l_i) * 1.4426950408889634f);
				float ds = p * (dp - d_i) * scale;
				#pragma unroll
				for (uint32_t e = 0u; e < EPL; ++e) dq_acc[e] = fmaf(__half2float(sK[jj * D + lane * EPL + e]), ds, dq_acc[e]);
			}
		}
		__syncthreads();
	}
	if (active) {
		#pragma unroll
		for (uint32_t e = 0u; e < EPL; ++e) dQ[(hbase + qi) * D + lane * EPL + e] = __float2half(dq_acc[e]);
	}
}
extern "C" __global__ __launch_bounds__(128u, 2)
void taut_tile_cuda_flash_attn_bwd_dkv_f16_d128(
	const __half* __restrict__ Q, const __half* __restrict__ K, const __half* __restrict__ V,
	const __half* __restrict__ dO, const float* __restrict__ L, const float* __restrict__ D_buf,
	__half* __restrict__ dK, __half* __restrict__ dV, uint32_t num_heads, uint32_t seq_len, float scale, uint32_t causal
) {
	constexpr uint32_t RPB = 4u, BT = 16u, D = 128u, EPL = 4u;
	const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
	const uint32_t head = blockIdx.y, kj = blockIdx.x * RPB + warp;
	if (head >= num_heads) return;
	const bool active = kj < seq_len;
	const size_t hbase = (size_t)head * (size_t)seq_len;
	float k_reg[EPL], v_reg[EPL], dk_acc[EPL], dv_acc[EPL];
	#pragma unroll
	for (uint32_t e = 0u; e < EPL; ++e) {
		k_reg[e] = active ? __half2float(K[(hbase + kj) * D + lane * EPL + e]) : 0.0f;
		v_reg[e] = active ? __half2float(V[(hbase + kj) * D + lane * EPL + e]) : 0.0f;
		dk_acc[e] = 0.0f; dv_acc[e] = 0.0f;
	}
	__shared__ __half sQ[BT * D];
	__shared__ __half sdO[BT * D];
	__shared__ float sL[BT];
	__shared__ float sD[BT];
	const uint32_t i_start = causal ? ((blockIdx.x * RPB) / BT) * BT : 0u;
	for (uint32_t i0 = i_start; i0 < seq_len; i0 += BT) {
		for (uint32_t r = warp; r < BT; r += RPB) {
			uint32_t qi = i0 + r;
			#pragma unroll
			for (uint32_t e = 0u; e < EPL; ++e) {
				sQ[r * D + lane * EPL + e] = (qi < seq_len) ? Q[(hbase + qi) * D + lane * EPL + e] : __float2half(0.0f);
				sdO[r * D + lane * EPL + e] = (qi < seq_len) ? dO[(hbase + qi) * D + lane * EPL + e] : __float2half(0.0f);
			}
			if (lane == 0u) { sL[r] = (qi < seq_len) ? L[hbase + qi] : 0.0f; sD[r] = (qi < seq_len) ? D_buf[hbase + qi] : 0.0f; }
		}
		__syncthreads();
		if (active) {
			uint32_t i_end = min(BT, seq_len - i0);
			for (uint32_t ii = 0u; ii < i_end; ++ii) {
				if (causal && (i0 + ii) < kj) continue;
				float s = 0.0f, dp = 0.0f;
				#pragma unroll
				for (uint32_t e = 0u; e < EPL; ++e) {
					s = fmaf(__half2float(sQ[ii * D + lane * EPL + e]), k_reg[e], s);
					dp = fmaf(__half2float(sdO[ii * D + lane * EPL + e]), v_reg[e], dp);
				}
				#pragma unroll
				for (uint32_t sh = 16u; sh > 0u; sh >>= 1) {
					s += __shfl_xor_sync(0xffffffffu, s, sh);
					dp += __shfl_xor_sync(0xffffffffu, dp, sh);
				}
				float p = exp2f((s * scale - sL[ii]) * 1.4426950408889634f);
				float ds = p * (dp - sD[ii]) * scale;
				#pragma unroll
				for (uint32_t e = 0u; e < EPL; ++e) {
					dv_acc[e] = fmaf(__half2float(sdO[ii * D + lane * EPL + e]), p, dv_acc[e]);
					dk_acc[e] = fmaf(__half2float(sQ[ii * D + lane * EPL + e]), ds, dk_acc[e]);
				}
			}
		}
		__syncthreads();
	}
	if (active) {
		#pragma unroll
		for (uint32_t e = 0u; e < EPL; ++e) {
			dK[(hbase + kj) * D + lane * EPL + e] = __float2half(dk_acc[e]);
			dV[(hbase + kj) * D + lane * EPL + e] = __float2half(dv_acc[e]);
		}
	}
}
#endif /* __CUDACC__ */
#endif /* TAUT_TILE_CUDA_FLASH_ATTN_BWD_GENERATED_CUH */
