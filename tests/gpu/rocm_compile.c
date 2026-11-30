// Compile Tenon's embedded kernel suite for one AMD architecture without a GPU.
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <amd_comgr/amd_comgr.h>
#define __HIP_PLATFORM_AMD__ 1
#include <hip/hiprtc.h>

const char *tenon_test_rocm_kernel_source(void);

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s gfx-architecture\n", argv[0]);
        return 2;
    }
    char isa[192];
    int isa_length = snprintf(isa, sizeof isa, "amdgcn-amd-amdhsa--%s", argv[1]);
    // HIPRTC ships with Comgr. Load its target metadata API without adding a
    // link requirement to callers that already build this test with -lhiprtc.
    void *comgr = dlopen("libamd_comgr.so", RTLD_NOW | RTLD_LOCAL);
    if (!comgr) {
        fprintf(stderr, "Cannot load AMD Comgr: %s\n", dlerror());
        return 1;
    }
    amd_comgr_status_t (*get_metadata)(const char *, amd_comgr_metadata_node_t *) =
        dlsym(comgr, "amd_comgr_get_isa_metadata");
    amd_comgr_status_t (*destroy_metadata)(amd_comgr_metadata_node_t) =
        dlsym(comgr, "amd_comgr_destroy_metadata");
    if (!get_metadata || !destroy_metadata) {
        fputs("AMD Comgr target metadata API is unavailable\n", stderr);
        dlclose(comgr);
        return 1;
    }
    amd_comgr_metadata_node_t metadata;
    if (isa_length < 0 || (size_t)isa_length >= sizeof isa ||
        get_metadata(isa, &metadata) != AMD_COMGR_STATUS_SUCCESS) {
        fprintf(stderr, "Unsupported AMD GPU target: %s\n", argv[1]);
        dlclose(comgr);
        return 2;
    }
    destroy_metadata(metadata);
    dlclose(comgr);

    char target[128];
    int length = snprintf(target, sizeof target, "--offload-arch=%s", argv[1]);
    if (length < 0 || (size_t)length >= sizeof target) return 2;
    const char *options[] = {"-O3", "-ffast-math", target};
    hiprtcProgram program;
    hiprtcResult status = hiprtcCreateProgram(&program, tenon_test_rocm_kernel_source(),
                                              "tenon_rocm_v19.hip", 0, NULL, NULL);
    if (status != HIPRTC_SUCCESS) {
        fprintf(stderr, "hiprtcCreateProgram: %s\n", hiprtcGetErrorString(status));
        return 1;
    }
    status = hiprtcCompileProgram(program, 3, options);
    size_t bytes = 0;
    if (status == HIPRTC_SUCCESS) {
        status = hiprtcGetCodeSize(program, &bytes);
    } else {
        size_t log_size = 0;
        if (hiprtcGetProgramLogSize(program, &log_size) == HIPRTC_SUCCESS && log_size > 0) {
            char *log = malloc(log_size);
            if (log && hiprtcGetProgramLog(program, log) == HIPRTC_SUCCESS) fputs(log, stderr);
            free(log);
        }
    }
    char *code = NULL;
    if (status == HIPRTC_SUCCESS && bytes > 0) {
        code = malloc(bytes);
        if (code) status = hiprtcGetCode(program, code);
    }
    hiprtcDestroyProgram(&program);
    if (status != HIPRTC_SUCCESS || !code) {
        fprintf(stderr, "%s: %s (%zu code object bytes)\n", argv[1],
                hiprtcGetErrorString(status), bytes);
        free(code);
        return 1;
    }
    int written = fwrite(code, 1, bytes, stdout) == bytes && fflush(stdout) == 0;
    free(code);
    if (!written) {
        perror("writing code object");
        return 1;
    }
    fprintf(stderr, "%s: %zu code object bytes\n", argv[1], bytes);
    return 0;
}
