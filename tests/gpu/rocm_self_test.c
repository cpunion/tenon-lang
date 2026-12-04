// Exercise the generic ROCm HAL self-test error handling and leak-free cleanup using host buffers.
#include "../../std/gpu/rocm/rocm_stream_shim.c"

enum failure { NONE, ALLOC, UPLOAD, LAUNCH, READBACK, SYNC, UNWRITTEN, NOT_FINITE };
static enum failure failure;
static int allocations;

static int fail(enum failure op) { return failure == op; }
static int allocate(void **ptr, size_t size) {
    if (fail(ALLOC)) return 1;
    *ptr = calloc(1, size);
    if (*ptr) ++allocations;
    return !*ptr;
}
static int release(void *ptr) {
    free(ptr);
    --allocations;
    return 0;
}
static int create_stream(hipStream_t *stream) { *stream = &allocations; return 0; }
static int destroy_stream(hipStream_t stream) { (void)stream; return 0; }
static int synchronize(hipStream_t stream) { (void)stream; return fail(SYNC); }
static int upload(void *dst, const void *src, size_t size, hipStream_t stream) {
    (void)stream;
    if (fail(UPLOAD)) return 1;
    memcpy(dst, src, size);
    return 0;
}
static int readback(void *dst, const void *src, size_t size, hipStream_t stream) {
    (void)stream;
    if (fail(READBACK)) return 1;
    memcpy(dst, src, size);
    return 0;
}

static int launch(hipFunction_t fn, uint32_t gx, uint32_t gy, uint32_t gz,
                  uint32_t bx, uint32_t by, uint32_t bz, uint32_t shared,
                  hipStream_t stream, void **args, void **extra) {
    (void)fn; (void)gx; (void)gy; (void)gz; (void)bx; (void)by; (void)bz;
    (void)shared; (void)stream; (void)extra;
    if (fail(LAUNCH)) return 1;
    const float *x = *(void **)args[0];
    const float *y = *(void **)args[1];
    float *out = *(void **)args[2];
    float alpha = *(float *)args[3];
    uint32_t n = *(uint32_t *)args[4];
    for (uint32_t i = 0; i < n; ++i) {
        if (!(i == 0 && fail(UNWRITTEN))) {
            out[i] = fail(NOT_FINITE) ? NAN : alpha * x[i] + y[i];
        }
    }
    return 0;
}

static int expect(enum failure injected, int expected) {
    failure = injected;
    int result = (int)tn_rocm_self_test();
    if (result == expected && allocations == 0) return 1;
    fprintf(stderr, "operation %d: got %d, expected %d, %d live allocations\n",
            injected, result, expected, allocations);
    return 0;
}

int main(void) {
    g_rocm.ready = 1;
    g_rocm.k_probe = (hipFunction_t)(intptr_t)1;
    g_rocm.hipMalloc = allocate;
    g_rocm.hipFree = release;
    g_rocm.hipMemcpyHtoDAsync = upload;
    g_rocm.hipMemcpyDtoHAsync = readback;
    g_rocm.hipModuleLaunchKernel = launch;
    g_rocm.hipStreamCreate = create_stream;
    g_rocm.hipStreamDestroy = destroy_stream;
    g_rocm.hipStreamSynchronize = synchronize;
    if (!expect(NONE, 1)) return 1;
    for (int op = ALLOC; op <= NOT_FINITE; ++op) {
        if (!expect((enum failure)op, 0)) return 1;
    }
    g_rocm.k_probe = NULL;
    return !expect(NONE, 0);
}
