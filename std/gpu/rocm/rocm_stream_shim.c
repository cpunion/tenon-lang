// std/gpu/rocm/rocm_stream_shim.c — Zero-SDK AMD ROCm/HIP Generic Compute & IO-Overlapped HAL
//
// Zero compile-time ROCm SDK dependency (Linux + Windows):
//   - Dynamically opens `libamdhip64.so` / `amdhip64.dll` + `libhiprtc.so` / `hiprtc.dll`
//   - Compiles arbitrary HIP/CUDA kernels emitted from pure-Taut `@gpu.kernel` via HIPRTC
//     with `--offload-arch=<gcnArchName>` (CDNA2/CDNA3/RDNA3/RDNA4)
//   - Zero hardcoded AI/model operators: all compute logic lives in pure Taut (`std/ai/`, `@gpu.kernel`)
//   - Unified multi-OS async storage-to-VRAM IO overlap via `taut_io_hal.h`
//     (Linux raw `io_uring` + `IORING_REGISTER_BUFFERS` / Windows 11 `IOCP` + `hipMemcpyHtoDAsync`)

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
#include "../common/taut_io_hal.h"

#if defined(_WIN32)
#  include <io.h>
#  define TN_ROCM_DLOPEN(name)       ((void*)LoadLibraryA(name))
#  define TN_ROCM_DLSYM(lib, sym)    ((void*)GetProcAddress((HMODULE)(lib), (sym)))
#else
#  include <dlfcn.h>
#  define TN_ROCM_DLOPEN(name)       dlopen((name), RTLD_LAZY)
#  define TN_ROCM_DLSYM(lib, sym)    dlsym((lib), (sym))
#endif

typedef int hipError_t;
typedef void* hipStream_t;
typedef void* hipEvent_t;
typedef void* hipModule_t;
typedef void* hipFunction_t;
typedef void* hiprtcProgram;
typedef int hiprtcResult;

typedef struct {
    char name[256];
    size_t totalGlobalMem;
    size_t sharedMemPerBlock;
    int regsPerBlock;
    int warpSize;
    int maxThreadsPerBlock;
    int maxThreadsDim[3];
    int maxGridSize[3];
    int clockRate;
    int memoryClockRate;
    int memoryBusWidth;
    size_t totalConstMem;
    int major;
    int minor;
    int multiProcessorCount;
    int l2CacheSize;
    int maxThreadsPerMultiProcessor;
    int computeMode;
    int clockInstructionRate;
    uint32_t arch_flags;
    int concurrentKernels;
    int pciDomainID;
    int pciBusID;
    int pciDeviceID;
    size_t maxSharedMemoryPerMultiProcessor;
    int isMultiGpuBoard;
    int canMapHostMemory;
    int gcnArch;
    char gcnArchName[256];
    char _pad[512];
} TnHipDeviceProp;

typedef hipError_t (*pfn_hipInit)(unsigned int);
typedef hipError_t (*pfn_hipGetDeviceCount)(int*);
typedef hipError_t (*pfn_hipSetDevice)(int);
typedef hipError_t (*pfn_hipGetDeviceProperties)(TnHipDeviceProp*, int);
typedef hipError_t (*pfn_hipMalloc)(void**, size_t);
typedef hipError_t (*pfn_hipFree)(void*);
typedef hipError_t (*pfn_hipHostMalloc)(void**, size_t, unsigned int);
typedef hipError_t (*pfn_hipHostFree)(void*);
typedef hipError_t (*pfn_hipMemsetAsync)(void*, int, size_t, hipStream_t);
typedef hipError_t (*pfn_hipMemcpyHtoDAsync)(void*, const void*, size_t, hipStream_t);
typedef hipError_t (*pfn_hipMemcpyDtoHAsync)(void*, const void*, size_t, hipStream_t);
typedef hipError_t (*pfn_hipMemcpyDtoDAsync)(void*, const void*, size_t, hipStream_t);
typedef hipError_t (*pfn_hipStreamCreate)(hipStream_t*);
typedef hipError_t (*pfn_hipStreamSynchronize)(hipStream_t);
typedef hipError_t (*pfn_hipStreamDestroy)(hipStream_t);
typedef hipError_t (*pfn_hipEventCreate)(hipEvent_t*);
typedef hipError_t (*pfn_hipEventRecord)(hipEvent_t, hipStream_t);
typedef hipError_t (*pfn_hipEventSynchronize)(hipEvent_t);
typedef hipError_t (*pfn_hipEventDestroy)(hipEvent_t);
typedef hipError_t (*pfn_hipStreamWaitEvent)(hipStream_t, hipEvent_t, unsigned int);
typedef hipError_t (*pfn_hipModuleLoadData)(hipModule_t*, const void*);
typedef hipError_t (*pfn_hipModuleUnload)(hipModule_t);
typedef hipError_t (*pfn_hipModuleGetFunction)(hipFunction_t*, hipModule_t, const char*);
typedef hipError_t (*pfn_hipModuleLaunchKernel)(hipFunction_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, hipStream_t, void**, void**);
typedef hiprtcResult (*pfn_hiprtcCreateProgram)(hiprtcProgram*, const char*, const char*, int, const char**, const char**);
typedef hiprtcResult (*pfn_hiprtcCompileProgram)(hiprtcProgram, int, const char**);
typedef hiprtcResult (*pfn_hiprtcGetProgramLogSize)(hiprtcProgram, size_t*);
typedef hiprtcResult (*pfn_hiprtcGetProgramLog)(hiprtcProgram, char*);
typedef hiprtcResult (*pfn_hiprtcGetCodeSize)(hiprtcProgram, size_t*);
typedef hiprtcResult (*pfn_hiprtcGetCode)(hiprtcProgram, char*);
typedef hiprtcResult (*pfn_hiprtcDestroyProgram)(hiprtcProgram*);

// Minimal self-contained HIPRTC probe kernel used only for device/HIPRTC self-tests.
static const char* kTautRocmHipSrc =
"extern \"C\" __global__ void tn_rocm_saxpy_probe(\n"
"    const float* __restrict__ x,\n"
"    const float* __restrict__ y,\n"
"    float* __restrict__ out,\n"
"    float alpha,\n"
"    unsigned int n)\n"
"{\n"
"    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    if (i < n) {\n"
"        out[i] = alpha * x[i] + y[i];\n"
"    }\n"
"}\n";

#define TN_ROCM_MAX_KERNELS 128

typedef struct {
    hipModule_t   mod;
    hipFunction_t fn;
} TnRocmKernelSlot;

typedef struct {
    int   ready;
    int   n_gpus;
    int   warp_size;
    int   cu_count;
    int   is_cdna2;
    int   is_cdna3;
    int   is_rdna34;
    int   has_mfma_i8;
    int   has_mfma_f16;
    int   full_residency_200b;
    int   kernels_loaded;
    size_t vram_bytes;
    char  dev_name[256];
    char  arch_name[256];
    char  offload_arch[128];
    void* lib_hip;
    void* lib_rtc;
    hipStream_t compute_stream;
    hipStream_t io_stream;
    void* io_stage_pinned;
    size_t io_stage_bytes;
    TnIoEngine io;

    pfn_hipInit                  hipInit;
    pfn_hipGetDeviceCount        hipGetDeviceCount;
    pfn_hipSetDevice             hipSetDevice;
    pfn_hipGetDeviceProperties   hipGetDeviceProperties;
    pfn_hipMalloc                hipMalloc;
    pfn_hipFree                  hipFree;
    pfn_hipHostMalloc            hipHostMalloc;
    pfn_hipHostFree              hipHostFree;
    pfn_hipMemsetAsync           hipMemsetAsync;
    pfn_hipMemcpyHtoDAsync       hipMemcpyHtoDAsync;
    pfn_hipMemcpyDtoHAsync       hipMemcpyDtoHAsync;
    pfn_hipMemcpyDtoDAsync       hipMemcpyDtoDAsync;
    pfn_hipStreamCreate          hipStreamCreate;
    pfn_hipStreamSynchronize     hipStreamSynchronize;
    pfn_hipStreamDestroy         hipStreamDestroy;
    pfn_hipEventCreate           hipEventCreate;
    pfn_hipEventRecord           hipEventRecord;
    pfn_hipEventSynchronize      hipEventSynchronize;
    pfn_hipEventDestroy          hipEventDestroy;
    pfn_hipStreamWaitEvent       hipStreamWaitEvent;
    pfn_hipModuleLoadData        hipModuleLoadData;
    pfn_hipModuleUnload          hipModuleUnload;
    pfn_hipModuleGetFunction     hipModuleGetFunction;
    pfn_hipModuleLaunchKernel    hipModuleLaunchKernel;

    pfn_hiprtcCreateProgram      hiprtcCreateProgram;
    pfn_hiprtcCompileProgram     hiprtcCompileProgram;
    pfn_hiprtcGetProgramLogSize  hiprtcGetProgramLogSize;
    pfn_hiprtcGetProgramLog      hiprtcGetProgramLog;
    pfn_hiprtcGetCodeSize        hiprtcGetCodeSize;
    pfn_hiprtcGetCode            hiprtcGetCode;
    pfn_hiprtcDestroyProgram     hiprtcDestroyProgram;

    hipModule_t   probe_mod;
    hipFunction_t k_probe;
} TnRocmState;

static TnRocmState g_rocm = {0};
static TnRocmKernelSlot g_rocm_kernels[TN_ROCM_MAX_KERNELS];

static void tn_rocm_extract_clean_arch(const char* raw, char* out, size_t cap) {
    if (!raw || !raw[0] || cap == 0) { if (cap) out[0] = '\0'; return; }
    size_t i = 0;
    while (raw[i] && raw[i] != ':' && i + 1 < cap) {
        out[i] = raw[i];
        i++;
    }
    out[i] = '\0';
}

static hipModule_t tn_rocm_compile_hip_module(const char* hip_src, const char* src_name) {
    if (!hip_src || !g_rocm.hiprtcCreateProgram || !g_rocm.hiprtcCompileProgram ||
        !g_rocm.hiprtcGetCodeSize || !g_rocm.hiprtcGetCode ||
        !g_rocm.hipModuleLoadData) {
        return NULL;
    }
    hiprtcProgram prog = NULL;
    if (g_rocm.hiprtcCreateProgram(&prog, hip_src, src_name, 0, NULL, NULL) != 0 || !prog) {
        return NULL;
    }
    char arch_opt[160];
    const char* opts[3];
    int n_opts = 0;
    opts[n_opts++] = "-O3";
    opts[n_opts++] = "-ffast-math";
    if (g_rocm.offload_arch[0] && strncmp(g_rocm.offload_arch, "gfx", 3) == 0) {
        snprintf(arch_opt, sizeof(arch_opt), "--offload-arch=%s", g_rocm.offload_arch);
        opts[n_opts++] = arch_opt;
    }
    hiprtcResult rc = g_rocm.hiprtcCompileProgram(prog, n_opts, opts);
    if (rc != 0 && n_opts > 2) {
        g_rocm.hiprtcDestroyProgram(&prog);
        prog = NULL;
        if (g_rocm.hiprtcCreateProgram(&prog, hip_src, src_name, 0, NULL, NULL) == 0 && prog) {
            rc = g_rocm.hiprtcCompileProgram(prog, 2, opts);
        }
    }
    if (rc != 0) {
        const char* verb = getenv("TAUT_ROCM_VERBOSE");
        if (verb && atoi(verb) > 0 && g_rocm.hiprtcGetProgramLogSize && g_rocm.hiprtcGetProgramLog) {
            size_t lsz = 0;
            if (g_rocm.hiprtcGetProgramLogSize(prog, &lsz) == 0 && lsz > 1) {
                char* log = (char*)calloc(1, lsz + 1);
                if (log) {
                    if (g_rocm.hiprtcGetProgramLog(prog, log) == 0) {
                        fprintf(stderr, "[taut-rocm] HIPRTC compile error:\n%s\n", log);
                    }
                    free(log);
                }
            }
        }
        if (prog) g_rocm.hiprtcDestroyProgram(&prog);
        return NULL;
    }
    hipModule_t mod = NULL;
    size_t csz = 0;
    if (g_rocm.hiprtcGetCodeSize(prog, &csz) == 0 && csz > 0) {
        char* code = (char*)malloc(csz);
        if (code && g_rocm.hiprtcGetCode(prog, code) == 0) {
            if (g_rocm.hipModuleLoadData(&mod, code) != 0) mod = NULL;
        }
        free(code);
    }
    g_rocm.hiprtcDestroyProgram(&prog);
    return mod;
}

int64_t tn_rocm_init(void) {
    if (g_rocm.ready) return 1;
    tn_io_init(&g_rocm.io, 1);
    strncpy(g_rocm.dev_name, "ROCm/HIP Unavailable", sizeof(g_rocm.dev_name) - 1);
    strncpy(g_rocm.arch_name, "none", sizeof(g_rocm.arch_name) - 1);
#if defined(_WIN32)
    g_rocm.lib_hip = TN_ROCM_DLOPEN("amdhip64.dll");
    if (!g_rocm.lib_hip) g_rocm.lib_hip = TN_ROCM_DLOPEN("amdhip64_6.dll");
    g_rocm.lib_rtc = TN_ROCM_DLOPEN("hiprtc0604.dll");
    if (!g_rocm.lib_rtc) g_rocm.lib_rtc = TN_ROCM_DLOPEN("hiprtc0602.dll");
    if (!g_rocm.lib_rtc) g_rocm.lib_rtc = TN_ROCM_DLOPEN("hiprtc.dll");
#else
    g_rocm.lib_hip = TN_ROCM_DLOPEN("libamdhip64.so");
    if (!g_rocm.lib_hip) g_rocm.lib_hip = TN_ROCM_DLOPEN("libamdhip64.so.6");
    if (!g_rocm.lib_hip) g_rocm.lib_hip = TN_ROCM_DLOPEN("/opt/rocm/lib/libamdhip64.so");
    g_rocm.lib_rtc = TN_ROCM_DLOPEN("libhiprtc.so");
    if (!g_rocm.lib_rtc) g_rocm.lib_rtc = TN_ROCM_DLOPEN("libhiprtc.so.6");
    if (!g_rocm.lib_rtc) g_rocm.lib_rtc = TN_ROCM_DLOPEN("/opt/rocm/lib/libhiprtc.so");
#endif
    if (!g_rocm.lib_hip) return 0;
    #define RSYM(f) g_rocm.f = (pfn_##f)TN_ROCM_DLSYM(g_rocm.lib_hip, #f)
    RSYM(hipInit); RSYM(hipGetDeviceCount); RSYM(hipSetDevice); RSYM(hipGetDeviceProperties);
    RSYM(hipMalloc); RSYM(hipFree); RSYM(hipHostMalloc); RSYM(hipHostFree);
    RSYM(hipMemsetAsync); RSYM(hipMemcpyHtoDAsync); RSYM(hipMemcpyDtoHAsync); RSYM(hipMemcpyDtoDAsync);
    RSYM(hipStreamCreate); RSYM(hipStreamSynchronize); RSYM(hipStreamDestroy);
    RSYM(hipEventCreate); RSYM(hipEventRecord); RSYM(hipEventSynchronize); RSYM(hipEventDestroy);
    RSYM(hipStreamWaitEvent);
    RSYM(hipModuleLoadData); RSYM(hipModuleUnload); RSYM(hipModuleGetFunction); RSYM(hipModuleLaunchKernel);
    #undef RSYM
    if (g_rocm.lib_rtc) {
        #define RTCSYM(f) g_rocm.f = (pfn_##f)TN_ROCM_DLSYM(g_rocm.lib_rtc, #f)
        RTCSYM(hiprtcCreateProgram); RTCSYM(hiprtcCompileProgram);
        RTCSYM(hiprtcGetProgramLogSize); RTCSYM(hiprtcGetProgramLog);
        RTCSYM(hiprtcGetCodeSize); RTCSYM(hiprtcGetCode); RTCSYM(hiprtcDestroyProgram);
        #undef RTCSYM
    }
    if (!g_rocm.hipGetDeviceCount || g_rocm.hipGetDeviceCount(&g_rocm.n_gpus) != 0 || g_rocm.n_gpus <= 0) return 0;
    if (g_rocm.hipSetDevice) g_rocm.hipSetDevice(0);
    if (g_rocm.hipGetDeviceProperties) {
        TnHipDeviceProp prop;
        memset(&prop, 0, sizeof(prop));
        if (g_rocm.hipGetDeviceProperties(&prop, 0) == 0) {
            strncpy(g_rocm.dev_name, prop.name, sizeof(g_rocm.dev_name) - 1);
            strncpy(g_rocm.arch_name, prop.gcnArchName[0] ? prop.gcnArchName : "gfx_unknown", sizeof(g_rocm.arch_name) - 1);
            tn_rocm_extract_clean_arch(g_rocm.arch_name, g_rocm.offload_arch, sizeof(g_rocm.offload_arch));
            g_rocm.vram_bytes = prop.totalGlobalMem;
            g_rocm.warp_size = prop.warpSize > 0 ? prop.warpSize : 64;
            g_rocm.cu_count = prop.multiProcessorCount;
            if (strstr(g_rocm.arch_name, "gfx94") || strstr(g_rocm.arch_name, "gfx95")) {
                g_rocm.is_cdna3 = 1;
                g_rocm.has_mfma_i8 = 1;
                g_rocm.has_mfma_f16 = 1;
            } else if (strstr(g_rocm.arch_name, "gfx90a") || strstr(g_rocm.arch_name, "gfx908")) {
                g_rocm.is_cdna2 = 1;
                g_rocm.has_mfma_f16 = 1;
            }
            if (strstr(g_rocm.arch_name, "gfx11") || strstr(g_rocm.arch_name, "gfx12")) {
                g_rocm.is_rdna34 = 1;
            }
            if (g_rocm.vram_bytes >= (size_t)160ull * 1024ull * 1024ull * 1024ull) {
                g_rocm.full_residency_200b = 1;
            }
        }
    }
    if (g_rocm.hipStreamCreate) {
        g_rocm.hipStreamCreate(&g_rocm.compute_stream);
        g_rocm.hipStreamCreate(&g_rocm.io_stream);
    }
    if (g_rocm.hipHostMalloc) {
        size_t ssz = 16u * 1024u * 1024u;
        if (g_rocm.hipHostMalloc(&g_rocm.io_stage_pinned, ssz, 0u) == 0 && g_rocm.io_stage_pinned) {
            g_rocm.io_stage_bytes = ssz;
            void* ptrs[1] = { g_rocm.io_stage_pinned };
            size_t lens[1] = { ssz };
            tn_io_register_buffers(&g_rocm.io, ptrs, lens, 1);
        }
    }
    g_rocm.probe_mod = tn_rocm_compile_hip_module(kTautRocmHipSrc, "taut_rocm_probe.hip");
    if (g_rocm.probe_mod && g_rocm.hipModuleGetFunction &&
        g_rocm.hipModuleGetFunction(&g_rocm.k_probe, g_rocm.probe_mod, "tn_rocm_saxpy_probe") == 0) {
        g_rocm.kernels_loaded = 1;
    }
    g_rocm.ready = 1;
    return 1;
}

int64_t tn_rocm_device_name(void) { return (int64_t)(uintptr_t)g_rocm.dev_name; }
int64_t tn_rocm_arch_name(void)   { return (int64_t)(uintptr_t)g_rocm.arch_name; }

int64_t tn_rocm_info(int64_t field_id) {
    switch (field_id) {
        case 0:  return g_rocm.ready;
        case 1:  return g_rocm.n_gpus;
        case 2:  return (int64_t)g_rocm.vram_bytes;
        case 3:  return g_rocm.warp_size;
        case 4:  return g_rocm.cu_count;
        case 5:  return g_rocm.is_cdna3;
        case 6:  return g_rocm.is_rdna34;
        case 7:  return g_rocm.has_mfma_i8;
        case 8:  return g_rocm.has_mfma_f16;
        case 9:  return g_rocm.full_residency_200b;
        case 10: return g_rocm.kernels_loaded;
        case 11: return g_rocm.is_cdna2;
        case 64: return g_rocm.io.backend_id;
        case 65: return g_rocm.io.total_bytes;
        case 66: return g_rocm.io.uring_sqes;
        case 67: return g_rocm.io.reg_buf_count;
        case 68: return g_rocm.io.fixed_buf_reads;
        case 69: return g_rocm.io.sqpoll_active;
        case 70: return g_rocm.io.iocp_batches;
        default: return 0;
    }
}

// ============================================================================
// Public Device Memory, Async IO-to-VRAM, and Generic HIPRTC Compute C ABI
// ============================================================================
int64_t tn_rocm_alloc(int64_t nbytes) {
    if (!tn_rocm_init() || !g_rocm.hipMalloc || nbytes <= 0) return 0;
    void* p = NULL;
    if (g_rocm.hipMalloc(&p, (size_t)nbytes) != 0) return 0;
    return (int64_t)(uintptr_t)p;
}

int64_t tn_rocm_free(int64_t dptr) {
    if (!g_rocm.ready || !g_rocm.hipFree || dptr == 0) return 0;
    return g_rocm.hipFree((void*)(uintptr_t)dptr) == 0 ? 1 : 0;
}

int64_t tn_rocm_htod(int64_t dst_dptr, int64_t src_host, int64_t nbytes) {
    if (!g_rocm.ready || !g_rocm.hipMemcpyHtoDAsync || dst_dptr == 0 || src_host == 0 || nbytes <= 0) return 0;
    return g_rocm.hipMemcpyHtoDAsync((void*)(uintptr_t)dst_dptr, (const void*)(uintptr_t)src_host,
                                     (size_t)nbytes, g_rocm.compute_stream) == 0 ? 1 : 0;
}

int64_t tn_rocm_dtoh(int64_t dst_host, int64_t src_dptr, int64_t nbytes) {
    if (!g_rocm.ready || !g_rocm.hipMemcpyDtoHAsync || dst_host == 0 || src_dptr == 0 || nbytes <= 0) return 0;
    if (g_rocm.hipMemcpyDtoHAsync((void*)(uintptr_t)dst_host, (const void*)(uintptr_t)src_dptr,
                                  (size_t)nbytes, g_rocm.compute_stream) != 0) return 0;
    return g_rocm.hipStreamSynchronize ? (g_rocm.hipStreamSynchronize(g_rocm.compute_stream) == 0 ? 1 : 0) : 1;
}

int64_t tn_rocm_sync(void) {
    if (!g_rocm.ready || !g_rocm.hipStreamSynchronize) return 0;
    if (g_rocm.io_stream) (void)g_rocm.hipStreamSynchronize(g_rocm.io_stream);
    return g_rocm.hipStreamSynchronize(g_rocm.compute_stream) == 0 ? 1 : 0;
}

int64_t tn_rocm_io_read_to_vram(int64_t fd, int64_t file_off, int64_t dst_dptr, int64_t nbytes) {
    if (!g_rocm.ready || !g_rocm.hipMemcpyHtoDAsync || dst_dptr == 0 || nbytes <= 0 || fd < 0) return 0;
    size_t rem = (size_t)nbytes;
    uint64_t off = (uint64_t)file_off;
    uint8_t* dst = (uint8_t*)(uintptr_t)dst_dptr;
    void* stage = g_rocm.io_stage_pinned;
    size_t cap = g_rocm.io_stage_bytes;
    int temp_alloc = 0;
    if (!stage || cap == 0) {
        cap = rem < (4u * 1024u * 1024u) ? rem : (4u * 1024u * 1024u);
        stage = malloc(cap);
        if (!stage) return 0;
        temp_alloc = 1;
    }
    size_t total = 0;
    while (rem > 0) {
        size_t chunk = rem < cap ? rem : cap;
        TnIoReq req;
        memset(&req, 0, sizeof(req));
        req.fd  = (int)fd;
#if defined(_WIN32)
        {
            intptr_t osfh = _get_osfhandle((int)fd);
            if (osfh == -1) break;
            req.hfile = (HANDLE)osfh;
        }
#endif
        req.dst = stage;
        req.len = chunk;
        req.off = off;
        size_t got = tn_io_read_batch(&g_rocm.io, &req, 1);
        if (got == 0) break;
        g_rocm.hipMemcpyHtoDAsync(dst, stage, got, g_rocm.io_stream ? g_rocm.io_stream : g_rocm.compute_stream);
        if (g_rocm.hipStreamSynchronize) {
            g_rocm.hipStreamSynchronize(g_rocm.io_stream ? g_rocm.io_stream : g_rocm.compute_stream);
        }
        dst += got;
        off += got;
        rem -= got;
        total += got;
    }
    if (temp_alloc) free(stage);
    return (int64_t)total;
}

int64_t tn_rocm_compile_kernel(int64_t hip_cstr, int64_t fn_cstr) {
    if (!hip_cstr || !fn_cstr || !tn_rocm_init() || !g_rocm.hipModuleGetFunction) return 0;
    int slot = -1;
    for (int i = 1; i < TN_ROCM_MAX_KERNELS; i++) {
        if (!g_rocm_kernels[i].fn) { slot = i; break; }
    }
    if (slot < 0) return 0;
    hipModule_t mod = tn_rocm_compile_hip_module((const char*)(uintptr_t)hip_cstr, "taut_kernel.hip");
    if (!mod) return 0;
    hipFunction_t fn = NULL;
    if (g_rocm.hipModuleGetFunction(&fn, mod, (const char*)(uintptr_t)fn_cstr) != 0 || !fn) {
        if (g_rocm.hipModuleUnload) g_rocm.hipModuleUnload(mod);
        return 0;
    }
    g_rocm_kernels[slot].mod = mod;
    g_rocm_kernels[slot].fn = fn;
    g_rocm.kernels_loaded++;
    return (int64_t)slot;
}

int64_t tn_rocm_kernel_free(int64_t k_h) {
    if (k_h <= 0 || k_h >= TN_ROCM_MAX_KERNELS || !g_rocm_kernels[k_h].fn) return 0;
    if (g_rocm_kernels[k_h].mod && g_rocm.hipModuleUnload) {
        g_rocm.hipModuleUnload(g_rocm_kernels[k_h].mod);
    }
    g_rocm_kernels[k_h].mod = NULL;
    g_rocm_kernels[k_h].fn = NULL;
    if (g_rocm.kernels_loaded > 0) g_rocm.kernels_loaded--;
    return 1;
}

int64_t tn_rocm_launch_3buf_u32(
    int64_t k_h, int64_t b0, int64_t b1, int64_t b2, int64_t n_arg,
    int64_t gx, int64_t gy, int64_t gz, int64_t bx, int64_t by, int64_t bz) {
    if (!g_rocm.ready || !g_rocm.hipModuleLaunchKernel ||
        k_h <= 0 || k_h >= TN_ROCM_MAX_KERNELS || !g_rocm_kernels[k_h].fn) return 0;
    void* p0 = (void*)(uintptr_t)b0;
    void* p1 = (void*)(uintptr_t)b1;
    void* p2 = (void*)(uintptr_t)b2;
    uint32_t nu = (uint32_t)n_arg;
    void* args[4] = { &p0, &p1, &p2, &nu };
    return g_rocm.hipModuleLaunchKernel(
        g_rocm_kernels[k_h].fn,
        (uint32_t)(gx < 1 ? 1 : gx), (uint32_t)(gy < 1 ? 1 : gy), (uint32_t)(gz < 1 ? 1 : gz),
        (uint32_t)(bx < 1 ? 1 : bx), (uint32_t)(by < 1 ? 1 : by), (uint32_t)(bz < 1 ? 1 : bz),
        0u, g_rocm.compute_stream, args, NULL) == 0 ? 1 : 0;
}

// Verify device allocation, HtoD, generic probe kernel execution, DtoH, sync, and leak-free cleanup.
int64_t tn_rocm_self_test(void) {
    if (!tn_rocm_init() || !g_rocm.k_probe ||
        !g_rocm.hipMalloc || !g_rocm.hipFree || !g_rocm.hipModuleLaunchKernel ||
        !g_rocm.hipMemcpyHtoDAsync || !g_rocm.hipMemcpyDtoHAsync ||
        !g_rocm.hipStreamCreate || !g_rocm.hipStreamDestroy || !g_rocm.hipStreamSynchronize) return 0;
    enum { N = 128 };
    float hx[N], hy[N], hout[N], href[N];
    float alpha = 2.5f;
    for (uint32_t i = 0; i < N; i++) {
        hx[i] = 0.25f * sinf((float)i * 0.31f);
        hy[i] = 0.8f + 0.1f * cosf((float)i * 0.17f);
        href[i] = alpha * hx[i] + hy[i];
        hout[i] = NAN;
    }
    void *dx = NULL, *dy = NULL, *dout = NULL;
    hipStream_t st = NULL;
    int ok = 0;
    if (g_rocm.hipMalloc(&dx, sizeof(hx)) == 0 &&
        g_rocm.hipMalloc(&dy, sizeof(hy)) == 0 &&
        g_rocm.hipMalloc(&dout, sizeof(hout)) == 0 &&
        g_rocm.hipStreamCreate(&st) == 0) {
        uint32_t n = N;
        void* args[] = { &dx, &dy, &dout, &alpha, &n };
        uint32_t blk = 64u;
        ok = g_rocm.hipMemcpyHtoDAsync(dx, hx, sizeof(hx), st) == 0 &&
             g_rocm.hipMemcpyHtoDAsync(dy, hy, sizeof(hy), st) == 0 &&
             g_rocm.hipMemcpyHtoDAsync(dout, hout, sizeof(hout), st) == 0 &&
             g_rocm.hipModuleLaunchKernel(g_rocm.k_probe, (N + blk - 1u) / blk, 1u, 1u, blk, 1u, 1u, 0u, st, args, NULL) == 0 &&
             g_rocm.hipMemcpyDtoHAsync(hout, dout, sizeof(hout), st) == 0;
        if (g_rocm.hipStreamSynchronize(st) != 0) ok = 0;
        for (uint32_t i = 0; ok && i < N; i++) {
            ok = fabsf(hout[i] - href[i]) <= 1e-4f;
        }
    }
    if (st) g_rocm.hipStreamDestroy(st);
    if (dx) g_rocm.hipFree(dx);
    if (dy) g_rocm.hipFree(dy);
    if (dout) g_rocm.hipFree(dout);
    return ok;
}
