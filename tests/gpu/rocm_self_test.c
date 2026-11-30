// Exercise the on-device test's error handling using synchronous host buffers.
#include "../../std/gpu/rocm/rocm_stream_shim.c"

enum failure { NONE, ALLOC, UPLOAD, LAUNCH, READBACK, SYNC, UNWRITTEN, NOT_FINITE };
enum stage { DOT = 1, NORM, SWIGLU };
static enum failure failure;
static enum stage target;
static int stage, allocations;

static int fail(enum failure op) { return stage == (int)target && failure == op; }
static int allocate(void **ptr, size_t size) {
    if (fail(ALLOC)) return 1;
    *ptr = calloc(1, size);
    if (*ptr) ++allocations;
    return !*ptr;
}
static int release(void *ptr) {
    free(ptr);
    if (--allocations == 0 && stage == DOT) stage = NORM;
    return 0;
}
static int create_stream(hipStream_t *stream) { *stream = &stage; return 0; }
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
    (void)gx; (void)gy; (void)gz; (void)bx; (void)by; (void)bz;
    (void)shared; (void)stream; (void)extra;
    stage = (int)(intptr_t)fn;
    if (fail(LAUNCH)) return 1;
    if (stage == DOT) {
        const uint8_t *w = *(void **)args[0];
        const int8_t *x = *(void **)args[1];
        const float *wd = *(void **)args[2], *xd = *(void **)args[3];
        float *out = *(void **)args[4];
        uint32_t rows = *(uint32_t *)args[5], blocks = *(uint32_t *)args[6];
        for (uint32_t r = 0; r < rows; ++r) {
            float sum = 0;
            for (uint32_t b = 0; b < blocks; ++b) {
                int dot = 0;
                for (int k = 0; k < 32; ++k) {
                    uint8_t pair = w[(r * blocks + b) * 16 + k % 16];
                    int v = (k < 16 ? pair & 15 : pair >> 4) - 8;
                    dot += v * x[b * 32 + k];
                }
                sum += dot * wd[r * blocks + b] * xd[b];
            }
            if (!(r == 0 && fail(UNWRITTEN))) out[r] = fail(NOT_FINITE) ? NAN : sum;
        }
    } else {
        const float *x = *(void **)args[0], *w = *(void **)args[1];
        float *out = *(void **)args[2];
        uint32_t n = *(uint32_t *)args[stage == NORM ? 4 : 3];
        float ss = 0;
        for (uint32_t i = 0; i < n; ++i) ss += x[i] * x[i];
        float norm = sqrtf(ss / n + 1e-5f);
        for (uint32_t i = 0; i < n; ++i) {
            float value = stage == NORM ? x[i] / norm : x[i] / (1.0f + expf(-x[i]));
            if (!(i == 0 && fail(UNWRITTEN))) out[i] = fail(NOT_FINITE) ? NAN : w[i] * value;
        }
    }
    return 0;
}

static int expect(enum failure injected, enum stage at, int expected) {
    failure = injected;
    target = at;
    stage = DOT;
    int result = (int)tn_rocm_self_test();
    if (result == expected && allocations == 0) return 1;
    fprintf(stderr, "operation %d, stage %d: got %d, expected %d, %d live allocations\n",
            injected, at, result, expected, allocations);
    return 0;
}

int main(void) {
    g_rocm.ready = 1;
    g_rocm.k_q4_test = (hipFunction_t)(intptr_t)DOT;
    g_rocm.k_rmsnorm = (hipFunction_t)(intptr_t)NORM;
    g_rocm.k_swiglu = (hipFunction_t)(intptr_t)SWIGLU;
    g_rocm.hipMalloc = allocate;
    g_rocm.hipFree = release;
    g_rocm.hipMemcpyHtoDAsync = upload;
    g_rocm.hipMemcpyDtoHAsync = readback;
    g_rocm.hipModuleLaunchKernel = launch;
    g_rocm.hipStreamCreate = create_stream;
    g_rocm.hipStreamDestroy = destroy_stream;
    g_rocm.hipStreamSynchronize = synchronize;
    if (!expect(NONE, DOT, 1) || !expect(ALLOC, DOT, 0) || !expect(UPLOAD, DOT, 0)) return 1;
    if (!expect(ALLOC, NORM, 0) || !expect(UPLOAD, NORM, 0)) return 1;
    for (int phase = DOT; phase <= SWIGLU; ++phase)
        for (int op = LAUNCH; op <= NOT_FINITE; ++op)
            if (!expect((enum failure)op, (enum stage)phase, 0)) return 1;
    g_rocm.k_rmsnorm = NULL;
    return !expect(NONE, DOT, 0);
}
