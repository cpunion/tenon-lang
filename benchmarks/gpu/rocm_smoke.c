#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

int64_t tn_rocm_init(void);
int64_t tn_rocm_device_name(void);
int64_t tn_rocm_arch_name(void);
int64_t tn_rocm_info(int64_t field_id);
int64_t tn_rocm_self_test(void);
int64_t tn_rocm_alloc(int64_t nbytes);
int64_t tn_rocm_free(int64_t device);
int64_t tn_rocm_htod(int64_t device, int64_t host, int64_t nbytes);
int64_t tn_rocm_dtoh(int64_t host, int64_t device, int64_t nbytes);
int64_t tn_rocm_gemm_f16(int64_t weights, int64_t inputs, int64_t output,
                        int64_t m, int64_t n, int64_t k);

static int weight_value(int row, int k) {
    return (row * 19 + k * 13 + row * k) % 3 - 1;
}

static int input_value(int row, int k) {
    return (row * 7 + k * 11 + (row ^ k)) % 3 - 1;
}

static int check_fp16_gemm(void) {
    enum { M = 19, N = 21, K = 37 };
    const uint16_t fp16[] = {0xbc00, 0, 0x3c00};
    uint16_t weights[M][K], inputs[N][K];
    float output[N][M];
    for (int m = 0; m < M; ++m)
        for (int k = 0; k < K; ++k)
            weights[m][k] = fp16[weight_value(m, k) + 1];
    for (int n = 0; n < N; ++n) {
        for (int k = 0; k < K; ++k)
            inputs[n][k] = fp16[input_value(n, k) + 1];
        for (int m = 0; m < M; ++m)
            output[n][m] = NAN;
    }

    int64_t w = tn_rocm_alloc(sizeof weights);
    int64_t x = tn_rocm_alloc(sizeof inputs);
    int64_t y = tn_rocm_alloc(sizeof output);
    int ok = w && x && y
        && tn_rocm_htod(w, (intptr_t)weights, sizeof weights)
        && tn_rocm_htod(x, (intptr_t)inputs, sizeof inputs)
        && tn_rocm_htod(y, (intptr_t)output, sizeof output)
        && tn_rocm_gemm_f16(w, x, y, M, N, K)
        && tn_rocm_dtoh((intptr_t)output, y, sizeof output);
    if (w) tn_rocm_free(w);
    if (x) tn_rocm_free(x);
    if (y) tn_rocm_free(y);
    if (!ok) {
        fprintf(stderr, "ROCm FP16 GEMM dispatch or transfer failed\n");
        return 0;
    }

    for (int n = 0; n < N; ++n)
        for (int m = 0; m < M; ++m) {
            int expected = 0;
            for (int k = 0; k < K; ++k)
                expected += input_value(n, k) * weight_value(m, k);
            if (output[n][m] != (float)expected) {
                fprintf(stderr, "FP16 GEMM [%d,%d]: got %g, expected %d\n",
                        n, m, output[n][m], expected);
                return 0;
            }
        }
    printf("PASS FP16 GEMM %dx%dx%d against exact CPU reference\n", N, M, K);
    return 1;
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s <expected-gfx-architecture>\n", argv[0]);
        return 2;
    }
    if (!tn_rocm_init()) {
        fprintf(stderr, "ROCm initialization failed or no GPU was visible\n");
        return 1;
    }
    const char *arch = (const char *)(intptr_t)tn_rocm_arch_name();
    const char *device = (const char *)(intptr_t)tn_rocm_device_name();
    size_t len = strlen(argv[1]);
    printf("ROCm device=%s arch=%s kernels_loaded=%lld fp16_mfma=%lld\n",
           device, arch, (long long)tn_rocm_info(10), (long long)tn_rocm_info(8));
    if (len == 0 || strncmp(arch, argv[1], len) != 0 ||
        (arch[len] != '\0' && arch[len] != ':')) {
        fprintf(stderr, "Expected ROCm architecture %s\n", argv[1]);
        return 1;
    }
    if (!tn_rocm_self_test()) {
        fprintf(stderr, "ROCm backend self-test failed\n");
        return 1;
    }
    puts("PASS ROCm backend self-test");
    return check_fp16_gemm() ? 0 : 1;
}
