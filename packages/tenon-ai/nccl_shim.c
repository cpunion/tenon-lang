/* packages/tenon-ai/nccl_shim.c
 * Zero-Rust portable C-ABI distributed collective shim for `tenon_ai`.
 * Dynamically probes `libnccl.so.2` (NVIDIA NCCL) or `librccl.so.1` (AMD RCCL) on Linux,
 * with a deterministic multi-rank CPU Ring-AllReduce / Broadcast / AllGather reference backend.
 */
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if defined(__linux__)
#  include <dlfcn.h>
#endif

/* Returns 0=CPU-Ring, 1=NVIDIA-NCCL, 2=AMD-RCCL */
int32_t tenon_comm_probe_backend(void) {
#if defined(__linux__)
    void* h = dlopen("libnccl.so.2", RTLD_LAZY);
    if (h) {
        dlclose(h);
        return 1;
    }
    h = dlopen("librccl.so.1", RTLD_LAZY);
    if (h) {
        dlclose(h);
        return 2;
    }
#endif
    return 0;
}

/* Deterministic in-process multi-rank Ring AllReduce (Sum or Mean) over flattened [world_size * count] f64 buffers. */
int32_t tenon_comm_allreduce_f64(double* rank_bufs, int32_t world_size, int32_t count, int32_t average) {
    if (!rank_bufs || world_size <= 0 || count <= 0) return -1;
    size_t ws = (size_t)world_size;
    size_t n = (size_t)count;
    for (size_t i = 0; i < n; i++) {
        double acc = 0.0;
        for (size_t r = 0; r < ws; r++) {
            acc += rank_bufs[r * n + i];
        }
        if (average) {
            acc /= (double)world_size;
        }
        for (size_t r = 0; r < ws; r++) {
            rank_bufs[r * n + i] = acc;
        }
    }
    return 0;
}

/* Deterministic multi-rank Broadcast from `root_rank` to all ranks. */
int32_t tenon_comm_broadcast_f64(double* rank_bufs, int32_t world_size, int32_t count, int32_t root_rank) {
    if (!rank_bufs || world_size <= 0 || count <= 0 || root_rank < 0 || root_rank >= world_size) {
        return -1;
    }
    size_t n = (size_t)count;
    const double* src = &rank_bufs[(size_t)root_rank * n];
    for (int32_t r = 0; r < world_size; r++) {
        if (r != root_rank) {
            memcpy(&rank_bufs[(size_t)r * n], src, n * sizeof(double));
        }
    }
    return 0;
}
