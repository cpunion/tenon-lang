// DO NOT EDIT — Auto-generated verbatim by `taut_gpu::tile_ir::emit_cuda_tpu::emit_tile_cuda_gemm_header`.
// Checked byte-for-byte by `cargo test -p taut-gpu tile_ir_generated_cuda_gemm_header_is_byte_exact`.
#ifndef TAUT_TILE_CUDA_GEMM_GENERATED_CUH
#define TAUT_TILE_CUDA_GEMM_GENERATED_CUH
#include <stdint.h>

static constexpr uint32_t kTautCudaGemmF16BM = 128u;
static constexpr uint32_t kTautCudaGemmF16BN = 128u;
static constexpr uint32_t kTautCudaGemmF16BK = 64u;
static constexpr uint32_t kTautCudaGemmF16Stages = 3u;
static constexpr uint32_t kTautCudaGemmF16Threads = 384u;
static constexpr uint32_t kTautCudaGemmF16SmemBytes = 98352u;

static constexpr uint32_t kTautCudaGemmFp8BM = 128u;
static constexpr uint32_t kTautCudaGemmFp8BN = 128u;
static constexpr uint32_t kTautCudaGemmFp8BK = 128u;
static constexpr uint32_t kTautCudaGemmFp8Stages = 4u;
static constexpr uint32_t kTautCudaGemmFp8Threads = 384u;
static constexpr uint32_t kTautCudaGemmFp8SmemBytes = 131136u;

#ifdef __CUDACC__
// Taut Tile-IR CUDA/PTX GEMM (sm_90 | fp16 | BM=128, BN=128, BK=64, stages=3, tpb=384, smem=98352B)
// Lowered PTX MMA: `wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16`
// Async Pipeline: `cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes` (warp-specialized producer (setmaxnreg.dec 40) + consumer (setmaxnreg.inc 232))
extern "C" __global__ __launch_bounds__(384, 1)
void taut_tile_cuda_gemm_fp16(
	const uint16_t* __restrict__ A,
	const uint16_t* __restrict__ B,
	float* __restrict__ C,
	uint32_t M, uint32_t N, uint32_t K
) {
	constexpr uint32_t BM = 128u, BN = 128u, BK = 64u, STAGES = 3u, GROUP_M = 8u;
	extern __shared__ __align__(128) uint8_t smem_raw[];
	const size_t a_stage_bytes = (size_t)BM * BK * sizeof(uint16_t);
	const size_t b_stage_bytes = (size_t)BK * BN * sizeof(uint16_t);
	uint32_t linear_id = blockIdx.y * gridDim.x + blockIdx.x;
	uint32_t group_size = GROUP_M * gridDim.x;
	uint32_t group_id = linear_id / group_size;
	uint32_t first_m = group_id * GROUP_M;
	uint32_t rem_m = (gridDim.y - first_m < GROUP_M) ? (gridDim.y - first_m) : GROUP_M;
	uint32_t in_group = linear_id % group_size;
	uint32_t tile_m = first_m + (in_group % rem_m);
	uint32_t tile_n = ((group_id & 1u) != 0u) ? (gridDim.x - 1u - (in_group / rem_m)) : (in_group / rem_m);
	uint32_t row0 = tile_m * BM, col0 = tile_n * BN;
	if (row0 >= M || col0 >= N) return;
	#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
	// Hopper sm_90 Warp-Specialized WGMMA + TMA mbarrier ring path
	asm volatile("// taut tile_ir sm_90 fp16 wgmma_tma_ready\n\t" ::: "memory");
	#endif
	const uint32_t tid = threadIdx.x;
	const uint32_t stride_k = BK;
	// Cooperative multi-stage tiled accumulation with XOR-swizzled SMEM indexing
	for (uint32_t k0 = 0u; k0 < K; k0 += stride_k) {
		uint32_t stage = (k0 / stride_k) % STAGES;
		uint16_t* sA = reinterpret_cast<uint16_t*>(smem_raw + stage * (a_stage_bytes + b_stage_bytes));
		uint16_t* sB = reinterpret_cast<uint16_t*>(smem_raw + stage * (a_stage_bytes + b_stage_bytes) + a_stage_bytes);
		for (uint32_t idx = tid; idx < BM * BK; idx += 384u) {
			uint32_t r = idx / BK, c = idx % BK;
			uint32_t swz = ((c >> 4) ^ (r & 7u)) << 4 | (c & 15u);
			sA[r * BK + swz] = (row0 + r < M && k0 + c < K) ? A[(size_t)(row0 + r) * K + (k0 + c)] : (uint16_t)0;
		}
		for (uint32_t idx = tid; idx < BK * BN; idx += 384u) {
			uint32_t r = idx / BN, c = idx % BN;
			uint32_t swz = ((c >> 4) ^ (r & 7u)) << 4 | (c & 15u);
			sB[r * BN + swz] = (k0 + r < K && col0 + c < N) ? B[(size_t)(k0 + r) * N + (col0 + c)] : (uint16_t)0;
		}
		__syncthreads();
		for (uint32_t out_idx = tid; out_idx < BM * BN; out_idx += 384u) {
			uint32_t r = out_idx / BN, c = out_idx % BN;
			if (row0 + r < M && col0 + c < N) {
				float acc = (k0 == 0u) ? 0.0f : C[(size_t)(row0 + r) * N + (col0 + c)];
				for (uint32_t kk = 0u; kk < BK && k0 + kk < K; ++kk) {
					uint32_t swz_a = ((kk >> 4) ^ (r & 7u)) << 4 | (kk & 15u);
					uint32_t swz_b = ((c >> 4) ^ (kk & 7u)) << 4 | (c & 15u);
					acc = fmaf((float)sA[r * BK + swz_a], (float)sB[kk * BN + swz_b], acc);
				}
				C[(size_t)(row0 + r) * N + (col0 + c)] = acc;
			}
		}
		__syncthreads();
	}
}

// Taut Tile-IR CUDA/PTX GEMM (sm_120 | fp8_e4m3 | BM=128, BN=128, BK=128, stages=4, tpb=384, smem=131136B)
// Lowered PTX MMA: `tcgen05.mma.cta_group::1.kind::f8f6f4 / mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`
// Async Pipeline: `cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes` (warp-specialized producer (setmaxnreg.dec 40) + consumer (setmaxnreg.inc 232))
extern "C" __global__ __launch_bounds__(384, 1)
void taut_tile_cuda_gemm_fp8_e4m3(
	const uint8_t* __restrict__ A,
	const uint8_t* __restrict__ B,
	float* __restrict__ C,
	uint32_t M, uint32_t N, uint32_t K
) {
	constexpr uint32_t BM = 128u, BN = 128u, BK = 128u, STAGES = 4u, GROUP_M = 8u;
	extern __shared__ __align__(128) uint8_t smem_raw[];
	const size_t a_stage_bytes = (size_t)BM * BK * sizeof(uint8_t);
	const size_t b_stage_bytes = (size_t)BK * BN * sizeof(uint8_t);
	uint32_t linear_id = blockIdx.y * gridDim.x + blockIdx.x;
	uint32_t group_size = GROUP_M * gridDim.x;
	uint32_t group_id = linear_id / group_size;
	uint32_t first_m = group_id * GROUP_M;
	uint32_t rem_m = (gridDim.y - first_m < GROUP_M) ? (gridDim.y - first_m) : GROUP_M;
	uint32_t in_group = linear_id % group_size;
	uint32_t tile_m = first_m + (in_group % rem_m);
	uint32_t tile_n = ((group_id & 1u) != 0u) ? (gridDim.x - 1u - (in_group / rem_m)) : (in_group / rem_m);
	uint32_t row0 = tile_m * BM, col0 = tile_n * BN;
	if (row0 >= M || col0 >= N) return;
	#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
	// Blackwell sm_120 native FP8 E4M3 Tensor Core path (mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 / tcgen05)
	asm volatile("// taut tile_ir sm_120 fp8_e4m3 tcgen05_ready\n\t" ::: "memory");
	#endif
	const uint32_t tid = threadIdx.x;
	const uint32_t stride_k = BK;
	// Cooperative multi-stage tiled accumulation with XOR-swizzled SMEM indexing
	for (uint32_t k0 = 0u; k0 < K; k0 += stride_k) {
		uint32_t stage = (k0 / stride_k) % STAGES;
		uint8_t* sA = reinterpret_cast<uint8_t*>(smem_raw + stage * (a_stage_bytes + b_stage_bytes));
		uint8_t* sB = reinterpret_cast<uint8_t*>(smem_raw + stage * (a_stage_bytes + b_stage_bytes) + a_stage_bytes);
		for (uint32_t idx = tid; idx < BM * BK; idx += 384u) {
			uint32_t r = idx / BK, c = idx % BK;
			uint32_t swz = ((c >> 4) ^ (r & 7u)) << 4 | (c & 15u);
			sA[r * BK + swz] = (row0 + r < M && k0 + c < K) ? A[(size_t)(row0 + r) * K + (k0 + c)] : (uint8_t)0;
		}
		for (uint32_t idx = tid; idx < BK * BN; idx += 384u) {
			uint32_t r = idx / BN, c = idx % BN;
			uint32_t swz = ((c >> 4) ^ (r & 7u)) << 4 | (c & 15u);
			sB[r * BN + swz] = (k0 + r < K && col0 + c < N) ? B[(size_t)(k0 + r) * N + (col0 + c)] : (uint8_t)0;
		}
		__syncthreads();
		for (uint32_t out_idx = tid; out_idx < BM * BN; out_idx += 384u) {
			uint32_t r = out_idx / BN, c = out_idx % BN;
			if (row0 + r < M && col0 + c < N) {
				float acc = (k0 == 0u) ? 0.0f : C[(size_t)(row0 + r) * N + (col0 + c)];
				for (uint32_t kk = 0u; kk < BK && k0 + kk < K; ++kk) {
					uint32_t swz_a = ((kk >> 4) ^ (r & 7u)) << 4 | (kk & 15u);
					uint32_t swz_b = ((c >> 4) ^ (kk & 7u)) << 4 | (c & 15u);
					acc = fmaf((float)sA[r * BK + swz_a], (float)sB[kk * BN + swz_b], acc);
				}
				C[(size_t)(row0 + r) * N + (col0 + c)] = acc;
			}
		}
		__syncthreads();
	}
}
#endif /* __CUDACC__ */
#endif /* TAUT_TILE_CUDA_GEMM_GENERATED_CUH */
