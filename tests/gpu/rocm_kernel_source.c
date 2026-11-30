// Use the exact HIP source embedded in the SDK-free runtime.
#include "../../std/gpu/rocm/rocm_stream_shim.c"

const char *tenon_test_rocm_kernel_source(void) {
    return kTenonRocmHipSrc;
}
