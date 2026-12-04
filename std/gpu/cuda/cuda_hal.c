// std/gpu/cuda/cuda_hal.c — Minimal Zero-AI Portable NVIDIA CUDA Driver + NVRTC Compute HAL (~430 lines)
//
// Exact 1:1 C-ABI mirror of `std/gpu/metal/metal_hal.m` (`tn_gpu_*`).
// Contains ZERO AI/model/math/shader/tokenizer code — all LLM/MoE kernels, GGUF parsing,
// tokenization, PagedKV, and LRU SSD streaming live 100% in Pure Taut (`std/ai/`).
//
// Zero static link flags required: dynamically loads `libcuda.so`/`nvcuda.dll` & `libnvrtc.so`/`nvrtc64_*.dll`
// at runtime, and uses `std/gpu/common/taut_io_hal.h` for Linux io_uring/GDS/pread + Windows IOCP.

#include "../common/taut_io_hal.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#  include <fcntl.h>
#  include <io.h>
#  include <sys/stat.h>
#  include <sys/types.h>
#  define TN_CUDA_DLOPEN(name)       ((void*)LoadLibraryA(name))
#  define TN_CUDA_DLSYM(lib, sym)    ((void*)GetProcAddress((HMODULE)(lib), (sym)))
#else
#  include <dlfcn.h>
#  include <fcntl.h>
#  include <sys/mman.h>
#  include <sys/stat.h>
#  include <time.h>
#  include <unistd.h>
#  define TN_CUDA_DLOPEN(name)       dlopen((name), RTLD_LAZY | RTLD_LOCAL)
#  define TN_CUDA_DLSYM(lib, sym)    dlsym((lib), (sym))
#endif

// Minimal CUDA Driver + NVRTC ABI types (zero CUDA SDK headers needed at compile time)
typedef int CUresult;
typedef int CUdevice;
typedef uint64_t CUdeviceptr;
typedef void* CUcontext;
typedef void* CUmodule;
typedef void* CUfunction;
typedef void* CUstream;
typedef void* nvrtcProgram;
typedef int nvrtcResult;

typedef CUresult (*pfn_cuInit)(unsigned int);
typedef CUresult (*pfn_cuDeviceGet)(CUdevice*, int);
typedef CUresult (*pfn_cuDeviceGetName)(char*, int, CUdevice);
typedef CUresult (*pfn_cuDeviceTotalMem)(size_t*, CUdevice);
typedef CUresult (*pfn_cuDeviceGetAttribute)(int*, int, CUdevice);
typedef CUresult (*pfn_cuCtxCreate)(CUcontext*, unsigned int, CUdevice);
typedef CUresult (*pfn_cuStreamCreate)(CUstream*, unsigned int);
typedef CUresult (*pfn_cuStreamSynchronize)(CUstream);
typedef CUresult (*pfn_cuMemAlloc)(CUdeviceptr*, size_t);
typedef CUresult (*pfn_cuMemFree)(CUdeviceptr);
typedef CUresult (*pfn_cuMemsetD8)(CUdeviceptr, unsigned char, size_t);
typedef CUresult (*pfn_cuMemcpyHtoD)(CUdeviceptr, const void*, size_t);
typedef CUresult (*pfn_cuMemcpyDtoH)(void*, CUdeviceptr, size_t);
typedef CUresult (*pfn_cuMemcpyHtoDAsync)(CUdeviceptr, const void*, size_t, CUstream);
typedef CUresult (*pfn_cuModuleLoadData)(CUmodule*, const void*);
typedef CUresult (*pfn_cuModuleUnload)(CUmodule);
typedef CUresult (*pfn_cuModuleGetFunction)(CUfunction*, CUmodule, const char*);
typedef CUresult (*pfn_cuCtxSynchronize)(void);
typedef CUresult (*pfn_cuLaunchKernel)(
    CUfunction, unsigned int, unsigned int, unsigned int,
    unsigned int, unsigned int, unsigned int,
    unsigned int, CUstream, void**, void**);

typedef nvrtcResult (*pfn_nvrtcCreateProgram)(nvrtcProgram*, const char*, const char*, int, const char* const*, const char* const*);
typedef nvrtcResult (*pfn_nvrtcCompileProgram)(nvrtcProgram, int, const char* const*);
typedef nvrtcResult (*pfn_nvrtcDestroyProgram)(nvrtcProgram*);
typedef nvrtcResult (*pfn_nvrtcGetPTXSize)(nvrtcProgram, size_t*);
typedef nvrtcResult (*pfn_nvrtcGetPTX)(nvrtcProgram, char*);
typedef nvrtcResult (*pfn_nvrtcGetProgramLogSize)(nvrtcProgram, size_t*);
typedef nvrtcResult (*pfn_nvrtcGetProgramLog)(nvrtcProgram, char*);

#define MAX_BUFS  1024
#define MAX_LIBS  16
#define MAX_PIPES 128
#define MAX_FDS   64

typedef struct {
    CUdeviceptr dptr;
    void*       host_ptr;
    size_t      byte_len;
    size_t      file_size;
    int         is_mmap;
#if defined(_WIN32)
    HANDLE      hfile;
    HANDLE      hmap;
#else
    int         fd;
#endif
    int         used;
} CudaBufSlot;

typedef struct {
    int     used;
    int     fd;
#if defined(_WIN32)
    HANDLE  hfile;
#endif
} CudaFdSlot;

typedef struct {
    int32_t p[8];
    float   f[4];
} GpuParamsABI;

static int g_inited = 0;
static int g_ready = 0;
static int g_cc_major = 8;
static int g_cc_minor = 0;
static int g_sm_count = 0;
static int g_mem_clock_khz = 0;
static int g_mem_bus_bits = 0;
static size_t g_total_vram = 0;
static char g_dev_name[256] = "NVIDIA CUDA GPU (unavailable)";
static CUcontext g_ctx = NULL;
static CUstream  g_stream = NULL;
static CudaBufSlot g_bufs[MAX_BUFS];
static CUmodule    g_libs[MAX_LIBS];
static CUfunction  g_pipes[MAX_PIPES];
static CUmodule    g_pipe_mods[MAX_PIPES];
static CudaFdSlot  g_fds[MAX_FDS];
static uint8_t*    g_stage_buf = NULL;
static size_t      g_stage_cap = 0;
static TnIoEngine  g_io_engine;

static pfn_cuInit               f_cuInit = NULL;
static pfn_cuDeviceGet          f_cuDeviceGet = NULL;
static pfn_cuDeviceGetName      f_cuDeviceGetName = NULL;
static pfn_cuDeviceTotalMem     f_cuDeviceTotalMem = NULL;
static pfn_cuDeviceGetAttribute f_cuDeviceGetAttribute = NULL;
static pfn_cuCtxCreate          f_cuCtxCreate = NULL;
static pfn_cuStreamCreate       f_cuStreamCreate = NULL;
static pfn_cuStreamSynchronize  f_cuStreamSynchronize = NULL;
static pfn_cuMemAlloc           f_cuMemAlloc = NULL;
static pfn_cuMemFree            f_cuMemFree = NULL;
static pfn_cuMemsetD8           f_cuMemsetD8 = NULL;
static pfn_cuMemcpyHtoD         f_cuMemcpyHtoD = NULL;
static pfn_cuMemcpyDtoH         f_cuMemcpyDtoH = NULL;
static pfn_cuMemcpyHtoDAsync    f_cuMemcpyHtoDAsync = NULL;
static pfn_cuModuleLoadData     f_cuModuleLoadData = NULL;
static pfn_cuModuleUnload       f_cuModuleUnload = NULL;
static pfn_cuModuleGetFunction  f_cuModuleGetFunction = NULL;
static pfn_cuCtxSynchronize     f_cuCtxSynchronize = NULL;
static pfn_cuLaunchKernel       f_cuLaunchKernel = NULL;

static pfn_nvrtcCreateProgram     f_nvrtcCreateProgram = NULL;
static pfn_nvrtcCompileProgram    f_nvrtcCompileProgram = NULL;
static pfn_nvrtcDestroyProgram    f_nvrtcDestroyProgram = NULL;
static pfn_nvrtcGetPTXSize        f_nvrtcGetPTXSize = NULL;
static pfn_nvrtcGetPTX            f_nvrtcGetPTX = NULL;
static pfn_nvrtcGetProgramLogSize f_nvrtcGetProgramLogSize = NULL;
static pfn_nvrtcGetProgramLog     f_nvrtcGetProgramLog = NULL;

// Backend kind: 1 = Apple Metal, 2 = NVIDIA CUDA
int64_t tn_gpu_backend_kind(void) {
    return 2;
}

static void* load_first_lib(const char* const* names) {
    for (int i = 0; names[i] != NULL; i++) {
        void* lib = TN_CUDA_DLOPEN(names[i]);
        if (lib) return lib;
    }
    return NULL;
}

int64_t tn_gpu_init(void) {
    if (g_inited) return g_ready ? 1 : 0;
    g_inited = 1;
    memset(&g_io_engine, 0, sizeof(g_io_engine));
    (void)tn_io_backend_name(0);

#if defined(_WIN32)
    const char* const cuda_libs[]  = { "nvcuda.dll", NULL };
    const char* const nvrtc_libs[] = { "nvrtc64_120_0.dll", "nvrtc64_130_0.dll", "nvrtc64_112_0.dll", "nvrtc.dll", NULL };
#else
    const char* const cuda_libs[]  = { "libcuda.so.1", "libcuda.so", NULL };
    const char* const nvrtc_libs[] = { "libnvrtc.so.12", "libnvrtc.so.13", "libnvrtc.so.11.2", "libnvrtc.so", NULL };
#endif

    void* cu = load_first_lib(cuda_libs);
    void* rtc = load_first_lib(nvrtc_libs);
    if (!cu || !rtc) return 0;

    f_cuInit               = (pfn_cuInit)TN_CUDA_DLSYM(cu, "cuInit");
    f_cuDeviceGet          = (pfn_cuDeviceGet)TN_CUDA_DLSYM(cu, "cuDeviceGet");
    f_cuDeviceGetName      = (pfn_cuDeviceGetName)TN_CUDA_DLSYM(cu, "cuDeviceGetName");
    f_cuDeviceTotalMem     = (pfn_cuDeviceTotalMem)TN_CUDA_DLSYM(cu, "cuDeviceTotalMem_v2");
    if (!f_cuDeviceTotalMem) f_cuDeviceTotalMem = (pfn_cuDeviceTotalMem)TN_CUDA_DLSYM(cu, "cuDeviceTotalMem");
    f_cuDeviceGetAttribute = (pfn_cuDeviceGetAttribute)TN_CUDA_DLSYM(cu, "cuDeviceGetAttribute");
    f_cuCtxCreate          = (pfn_cuCtxCreate)TN_CUDA_DLSYM(cu, "cuCtxCreate_v2");
    if (!f_cuCtxCreate)    f_cuCtxCreate = (pfn_cuCtxCreate)TN_CUDA_DLSYM(cu, "cuCtxCreate");
    f_cuStreamCreate       = (pfn_cuStreamCreate)TN_CUDA_DLSYM(cu, "cuStreamCreate");
    f_cuStreamSynchronize  = (pfn_cuStreamSynchronize)TN_CUDA_DLSYM(cu, "cuStreamSynchronize");
    f_cuMemAlloc           = (pfn_cuMemAlloc)TN_CUDA_DLSYM(cu, "cuMemAlloc_v2");
    if (!f_cuMemAlloc)     f_cuMemAlloc = (pfn_cuMemAlloc)TN_CUDA_DLSYM(cu, "cuMemAlloc");
    f_cuMemFree            = (pfn_cuMemFree)TN_CUDA_DLSYM(cu, "cuMemFree_v2");
    if (!f_cuMemFree)      f_cuMemFree = (pfn_cuMemFree)TN_CUDA_DLSYM(cu, "cuMemFree");
    f_cuMemsetD8           = (pfn_cuMemsetD8)TN_CUDA_DLSYM(cu, "cuMemsetD8_v2");
    if (!f_cuMemsetD8)     f_cuMemsetD8 = (pfn_cuMemsetD8)TN_CUDA_DLSYM(cu, "cuMemsetD8");
    f_cuMemcpyHtoD         = (pfn_cuMemcpyHtoD)TN_CUDA_DLSYM(cu, "cuMemcpyHtoD_v2");
    if (!f_cuMemcpyHtoD)   f_cuMemcpyHtoD = (pfn_cuMemcpyHtoD)TN_CUDA_DLSYM(cu, "cuMemcpyHtoD");
    f_cuMemcpyDtoH         = (pfn_cuMemcpyDtoH)TN_CUDA_DLSYM(cu, "cuMemcpyDtoH_v2");
    if (!f_cuMemcpyDtoH)   f_cuMemcpyDtoH = (pfn_cuMemcpyDtoH)TN_CUDA_DLSYM(cu, "cuMemcpyDtoH");
    f_cuMemcpyHtoDAsync    = (pfn_cuMemcpyHtoDAsync)TN_CUDA_DLSYM(cu, "cuMemcpyHtoDAsync_v2");
    if (!f_cuMemcpyHtoDAsync) f_cuMemcpyHtoDAsync = (pfn_cuMemcpyHtoDAsync)TN_CUDA_DLSYM(cu, "cuMemcpyHtoDAsync");
    f_cuModuleLoadData     = (pfn_cuModuleLoadData)TN_CUDA_DLSYM(cu, "cuModuleLoadData");
    f_cuModuleUnload       = (pfn_cuModuleUnload)TN_CUDA_DLSYM(cu, "cuModuleUnload");
    f_cuModuleGetFunction  = (pfn_cuModuleGetFunction)TN_CUDA_DLSYM(cu, "cuModuleGetFunction");
    f_cuCtxSynchronize     = (pfn_cuCtxSynchronize)TN_CUDA_DLSYM(cu, "cuCtxSynchronize");
    f_cuLaunchKernel       = (pfn_cuLaunchKernel)TN_CUDA_DLSYM(cu, "cuLaunchKernel");

    f_nvrtcCreateProgram     = (pfn_nvrtcCreateProgram)TN_CUDA_DLSYM(rtc, "nvrtcCreateProgram");
    f_nvrtcCompileProgram    = (pfn_nvrtcCompileProgram)TN_CUDA_DLSYM(rtc, "nvrtcCompileProgram");
    f_nvrtcDestroyProgram    = (pfn_nvrtcDestroyProgram)TN_CUDA_DLSYM(rtc, "nvrtcDestroyProgram");
    f_nvrtcGetPTXSize        = (pfn_nvrtcGetPTXSize)TN_CUDA_DLSYM(rtc, "nvrtcGetPTXSize");
    f_nvrtcGetPTX            = (pfn_nvrtcGetPTX)TN_CUDA_DLSYM(rtc, "nvrtcGetPTX");
    f_nvrtcGetProgramLogSize = (pfn_nvrtcGetProgramLogSize)TN_CUDA_DLSYM(rtc, "nvrtcGetProgramLogSize");
    f_nvrtcGetProgramLog     = (pfn_nvrtcGetProgramLog)TN_CUDA_DLSYM(rtc, "nvrtcGetProgramLog");

    if (!f_cuInit || !f_cuDeviceGet || !f_cuCtxCreate || !f_cuMemAlloc || !f_cuLaunchKernel || !f_nvrtcCreateProgram) {
        return 0;
    }
    if (f_cuInit(0) != 0) return 0;
    CUdevice dev = 0;
    if (f_cuDeviceGet(&dev, 0) != 0) return 0;
    if (f_cuDeviceGetName) f_cuDeviceGetName(g_dev_name, (int)sizeof(g_dev_name), dev);
    if (f_cuDeviceTotalMem) f_cuDeviceTotalMem(&g_total_vram, dev);
    if (f_cuDeviceGetAttribute) {
        int maj = 8, min = 0, sm = 0, mclk = 0, bus = 0;
        if (f_cuDeviceGetAttribute(&maj, 75, dev) == 0) g_cc_major = maj;
        if (f_cuDeviceGetAttribute(&min, 76, dev) == 0) g_cc_minor = min;
        if (f_cuDeviceGetAttribute(&sm, 16, dev) == 0) g_sm_count = sm;
        if (f_cuDeviceGetAttribute(&mclk, 36, dev) == 0) g_mem_clock_khz = mclk;
        if (f_cuDeviceGetAttribute(&bus, 37, dev) == 0) g_mem_bus_bits = bus;
    }
    if (f_cuCtxCreate(&g_ctx, 0, dev) != 0) return 0;
    if (f_cuStreamCreate && f_cuStreamCreate(&g_stream, 0) != 0) g_stream = NULL;
    g_ready = 1;
    return 1;
}

int64_t tn_gpu_device_name(void) {
    return (int64_t)(uintptr_t)g_dev_name;
}

int64_t tn_gpu_total_vram_mb(void) {
    return (int64_t)(g_total_vram / (1024ULL * 1024ULL));
}

static int alloc_buf_slot(void) {
    for (int i = 1; i < MAX_BUFS; i++) {
        if (!g_bufs[i].used) return i;
    }
    return 0;
}

int64_t tn_gpu_mmap_file(int64_t path_cstr) {
    if (!g_ready || !path_cstr) return 0;
    const char* path = (const char*)(uintptr_t)path_cstr;
    void* ptr = NULL;
    size_t fsz = 0;
#if defined(_WIN32)
    HANDLE hf = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (hf == INVALID_HANDLE_VALUE) return 0;
    LARGE_INTEGER li;
    if (!GetFileSizeEx(hf, &li) || li.QuadPart <= 0) { CloseHandle(hf); return 0; }
    fsz = (size_t)li.QuadPart;
    HANDLE hm = CreateFileMappingA(hf, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!hm) { CloseHandle(hf); return 0; }
    ptr = MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0);
    if (!ptr) { CloseHandle(hm); CloseHandle(hf); return 0; }
#else
    int fd = open(path, O_RDONLY);
    if (fd < 0) return 0;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) { close(fd); return 0; }
    fsz = (size_t)st.st_size;
    ptr = mmap(NULL, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (ptr == MAP_FAILED) { close(fd); return 0; }
#endif
    CUdeviceptr dptr = 0;
    if (f_cuMemAlloc(&dptr, fsz) != 0 || f_cuMemcpyHtoD(dptr, ptr, fsz) != 0) {
        if (dptr) f_cuMemFree(dptr);
#if defined(_WIN32)
        UnmapViewOfFile(ptr); CloseHandle(hm); CloseHandle(hf);
#else
        munmap(ptr, fsz); close(fd);
#endif
        return 0;
    }
    int idx = alloc_buf_slot();
    if (!idx) {
        f_cuMemFree(dptr);
#if defined(_WIN32)
        UnmapViewOfFile(ptr); CloseHandle(hm); CloseHandle(hf);
#else
        munmap(ptr, fsz); close(fd);
#endif
        return 0;
    }
    g_bufs[idx].dptr = dptr;
    g_bufs[idx].host_ptr = ptr;
    g_bufs[idx].byte_len = fsz;
    g_bufs[idx].file_size = fsz;
    g_bufs[idx].is_mmap = 1;
#if defined(_WIN32)
    g_bufs[idx].hfile = hf;
    g_bufs[idx].hmap = hm;
#else
    g_bufs[idx].fd = fd;
#endif
    g_bufs[idx].used = 1;
    return (int64_t)idx;
}

int64_t tn_gpu_mmap_size(int64_t h) {
    if (h <= 0 || h >= MAX_BUFS || !g_bufs[h].used) return 0;
    return (int64_t)g_bufs[h].file_size;
}

int64_t tn_gpu_mmap_read(int64_t h, int64_t byte_off, int64_t dst_ptr, int64_t byte_len) {
    if (h <= 0 || h >= MAX_BUFS || !g_bufs[h].used || !dst_ptr || byte_off < 0 || byte_len <= 0) return 0;
    if ((size_t)byte_off + (size_t)byte_len > g_bufs[h].byte_len) return 0;
    if (g_bufs[h].host_ptr) {
        memcpy((void*)(uintptr_t)dst_ptr, (const uint8_t*)g_bufs[h].host_ptr + byte_off, (size_t)byte_len);
        return byte_len;
    }
    if (!g_ready || !f_cuMemcpyDtoH) return 0;
    if (f_cuMemcpyDtoH((void*)(uintptr_t)dst_ptr, g_bufs[h].dptr + (CUdeviceptr)byte_off, (size_t)byte_len) != 0) return 0;
    return byte_len;
}

int64_t tn_gpu_buf_alloc(int64_t byte_len) {
    if (!g_ready || byte_len <= 0) return 0;
    size_t sz = (size_t)byte_len;
    if (sz < 16) sz = 16;
    CUdeviceptr dptr = 0;
    if (f_cuMemAlloc(&dptr, sz) != 0) return 0;
    if (f_cuMemsetD8) f_cuMemsetD8(dptr, 0, sz);
    int idx = alloc_buf_slot();
    if (!idx) { f_cuMemFree(dptr); return 0; }
    g_bufs[idx].dptr = dptr;
    g_bufs[idx].host_ptr = NULL;
    g_bufs[idx].byte_len = sz;
    g_bufs[idx].file_size = sz;
    g_bufs[idx].is_mmap = 0;
#if defined(_WIN32)
    g_bufs[idx].hfile = INVALID_HANDLE_VALUE;
    g_bufs[idx].hmap = NULL;
#else
    g_bufs[idx].fd = -1;
#endif
    g_bufs[idx].used = 1;
    return (int64_t)idx;
}

int64_t tn_gpu_buf_write(int64_t h, int64_t byte_off, int64_t src_ptr, int64_t byte_len) {
    if (!g_ready || h <= 0 || h >= MAX_BUFS || !g_bufs[h].used || !src_ptr || byte_off < 0 || byte_len <= 0) return 0;
    if ((size_t)byte_off + (size_t)byte_len > g_bufs[h].byte_len) return 0;
    if (f_cuMemcpyHtoD(g_bufs[h].dptr + (CUdeviceptr)byte_off, (const void*)(uintptr_t)src_ptr, (size_t)byte_len) != 0) return 0;
    return byte_len;
}

int64_t tn_gpu_buf_read(int64_t h, int64_t byte_off, int64_t dst_ptr, int64_t byte_len) {
    if (!g_ready || h <= 0 || h >= MAX_BUFS || !g_bufs[h].used || !dst_ptr || byte_off < 0 || byte_len <= 0) return 0;
    if ((size_t)byte_off + (size_t)byte_len > g_bufs[h].byte_len) return 0;
    if (f_cuMemcpyDtoH((void*)(uintptr_t)dst_ptr, g_bufs[h].dptr + (CUdeviceptr)byte_off, (size_t)byte_len) != 0) return 0;
    return byte_len;
}

int64_t tn_gpu_buf_free(int64_t h) {
    if (h <= 0 || h >= MAX_BUFS || !g_bufs[h].used) return 0;
    if (g_bufs[h].dptr && f_cuMemFree) f_cuMemFree(g_bufs[h].dptr);
    if (g_bufs[h].is_mmap && g_bufs[h].host_ptr) {
#if defined(_WIN32)
        UnmapViewOfFile(g_bufs[h].host_ptr);
        if (g_bufs[h].hmap) CloseHandle(g_bufs[h].hmap);
        if (g_bufs[h].hfile != INVALID_HANDLE_VALUE) CloseHandle(g_bufs[h].hfile);
#else
        munmap(g_bufs[h].host_ptr, g_bufs[h].file_size);
        if (g_bufs[h].fd >= 0) close(g_bufs[h].fd);
#endif
    }
    memset(&g_bufs[h], 0, sizeof(g_bufs[h]));
    return 1;
}

int64_t tn_gpu_lib_compile(int64_t cu_cstr) {
    if (!g_ready || !cu_cstr) return 0;
    const char* src = (const char*)(uintptr_t)cu_cstr;
    nvrtcProgram prog = NULL;
    if (f_nvrtcCreateProgram(&prog, src, "taut_kernels.cu", 0, NULL, NULL) != 0) return 0;
    char arch_opt[64];
    snprintf(arch_opt, sizeof(arch_opt), "--gpu-architecture=compute_%d%d", g_cc_major, g_cc_minor);
    const char* opts[2] = { arch_opt, "--use_fast_math" };
    nvrtcResult rc = f_nvrtcCompileProgram(prog, 2, opts);
    if (rc != 0) {
        size_t log_sz = 0;
        if (f_nvrtcGetProgramLogSize && f_nvrtcGetProgramLog && f_nvrtcGetProgramLogSize(prog, &log_sz) == 0 && log_sz > 1) {
            char* log = (char*)malloc(log_sz);
            if (log) {
                f_nvrtcGetProgramLog(prog, log);
                fprintf(stderr, "[cuda_hal] NVRTC compile error:\n%s\n", log);
                free(log);
            }
        }
        f_nvrtcDestroyProgram(&prog);
        return 0;
    }
    size_t ptx_sz = 0;
    if (f_nvrtcGetPTXSize(prog, &ptx_sz) != 0 || ptx_sz == 0) {
        f_nvrtcDestroyProgram(&prog);
        return 0;
    }
    char* ptx = (char*)malloc(ptx_sz);
    if (!ptx) { f_nvrtcDestroyProgram(&prog); return 0; }
    if (f_nvrtcGetPTX(prog, ptx) != 0) { free(ptx); f_nvrtcDestroyProgram(&prog); return 0; }
    f_nvrtcDestroyProgram(&prog);

    CUmodule mod = NULL;
    CUresult lr = f_cuModuleLoadData(&mod, ptx);
    free(ptx);
    if (lr != 0 || !mod) {
        fprintf(stderr, "[cuda_hal] cuModuleLoadData failed (err=%d)\n", lr);
        return 0;
    }
    for (int i = 1; i < MAX_LIBS; i++) {
        if (!g_libs[i]) { g_libs[i] = mod; return (int64_t)i; }
    }
    return 0;
}

int64_t tn_gpu_pipe_get(int64_t lib_h, int64_t fn_cstr) {
    if (!g_ready || lib_h <= 0 || lib_h >= MAX_LIBS || !g_libs[lib_h] || !fn_cstr) return 0;
    const char* name = (const char*)(uintptr_t)fn_cstr;
    CUfunction fn = NULL;
    if (f_cuModuleGetFunction(&fn, g_libs[lib_h], name) != 0 || !fn) {
        fprintf(stderr, "[cuda_hal] Missing CUDA kernel function: %s\n", name);
        return 0;
    }
    for (int i = 1; i < MAX_PIPES; i++) {
        if (!g_pipes[i]) { g_pipes[i] = fn; return (int64_t)i; }
    }
    return 0;
}

int64_t tn_gpu_cmd_begin(void) {
    return g_ready ? 1 : 0;
}

int64_t tn_gpu_dispatch(
    int64_t pipe_h,
    int64_t b0, int64_t o0, int64_t b1, int64_t o1, int64_t b2, int64_t o2,
    int64_t b3, int64_t o3, int64_t b4, int64_t o4, int64_t b5, int64_t o5,
    int64_t n_bufs,
    int64_t p0, int64_t p1, int64_t p2, int64_t p3,
    int64_t p4, int64_t p5, int64_t p6, int64_t p7,
    double f0, double f1, double f2, double f3,
    int64_t gx, int64_t gy, int64_t gz,
    int64_t tx, int64_t ty, int64_t tz
) {
    if (!g_ready || pipe_h <= 0 || pipe_h >= MAX_PIPES || !g_pipes[pipe_h]) return 0;
    int64_t bs[6] = { b0, b1, b2, b3, b4, b5 };
    int64_t os[6] = { o0, o1, o2, o3, o4, o5 };
    CUdeviceptr ptrs[6] = { 0, 0, 0, 0, 0, 0 };
    void* args[7];
    int nb = (int)(n_bufs < 0 ? 0 : (n_bufs > 6 ? 6 : n_bufs));
    for (int i = 0; i < nb; i++) {
        if (os[i] < 0) return 0;
        int64_t bh = bs[i];
        if (bh > 0 && bh < MAX_BUFS && g_bufs[bh].used) {
            ptrs[i] = g_bufs[bh].dptr + (CUdeviceptr)os[i];
        }
        args[i] = (void*)&ptrs[i];
    }
    GpuParamsABI par;
    par.p[0] = (int32_t)p0; par.p[1] = (int32_t)p1; par.p[2] = (int32_t)p2; par.p[3] = (int32_t)p3;
    par.p[4] = (int32_t)p4; par.p[5] = (int32_t)p5; par.p[6] = (int32_t)p6; par.p[7] = (int32_t)p7;
    par.f[0] = (float)f0;   par.f[1] = (float)f1;   par.f[2] = (float)f2;   par.f[3] = (float)f3;
    args[nb] = (void*)&par;
    CUresult r = f_cuLaunchKernel(
        g_pipes[pipe_h],
        (unsigned int)gx, (unsigned int)gy, (unsigned int)gz,
        (unsigned int)tx, (unsigned int)ty, (unsigned int)tz,
        0u, g_stream, args, NULL);
    return r == 0 ? 1 : 0;
}

int64_t tn_gpu_cmd_commit_wait(void) {
    if (!g_ready || !f_cuStreamSynchronize) return 0;
    return f_cuStreamSynchronize(g_stream) == 0 ? 1 : 0;
}

double tn_gpu_now_ms(void) {
#if defined(_WIN32)
    LARGE_INTEGER freq, cnt;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&cnt);
    return (double)cnt.QuadPart * 1000.0 / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
#endif
}

int64_t tn_gpu_rss_mb(void) {
#if defined(__linux__)
    FILE* f = fopen("/proc/self/status", "r");
    if (!f) return 0;
    char line[256];
    int64_t kb = 0;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "VmRSS:", 6) == 0) {
            kb = strtoll(line + 6, NULL, 10);
            break;
        }
    }
    fclose(f);
    return kb / 1024;
#else
    return 0;
#endif
}

int64_t tn_gpu_file_write(int64_t path_cstr, int64_t ptr, int64_t len) {
    if (!path_cstr || !ptr || len < 0) return 0;
    FILE* f = fopen((const char*)(uintptr_t)path_cstr, "wb");
    if (!f) return 0;
    size_t w = fwrite((const void*)(uintptr_t)ptr, 1, (size_t)len, f);
    fclose(f);
    return (w == (size_t)len) ? 1 : 0;
}

int64_t tn_gpu_fd_open(int64_t path_cstr, int64_t nocache) {
    if (!path_cstr) return -1;
    const char* path = (const char*)(uintptr_t)path_cstr;
    int slot = -1;
    for (int i = 1; i < MAX_FDS; i++) {
        if (!g_fds[i].used) { slot = i; break; }
    }
    if (slot < 0) return -1;
#if defined(_WIN32)
    DWORD flags = FILE_ATTRIBUTE_NORMAL;
    (void)nocache;
    HANDLE hf = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, flags, NULL);
    if (hf == INVALID_HANDLE_VALUE) return -1;
    g_fds[slot].used = 1;
    g_fds[slot].fd = slot;
    g_fds[slot].hfile = hf;
    return (int64_t)slot;
#else
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
#  if defined(POSIX_FADV_DONTNEED)
    if (nocache) (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#  else
    (void)nocache;
#  endif
    g_fds[slot].used = 1;
    g_fds[slot].fd = fd;
    return (int64_t)slot;
#endif
}

int64_t tn_gpu_fd_pread_buf(int64_t fd_h, int64_t file_off, int64_t buf_h, int64_t buf_off, int64_t byte_len) {
    if (!g_ready || fd_h <= 0 || fd_h >= MAX_FDS || !g_fds[fd_h].used) return -1;
    if (buf_h <= 0 || buf_h >= MAX_BUFS || !g_bufs[buf_h].used || byte_len <= 0 || file_off < 0 || buf_off < 0) return -1;
    if ((size_t)buf_off + (size_t)byte_len > g_bufs[buf_h].byte_len) return -1;
    size_t need = (size_t)byte_len;
    if (need > g_stage_cap) {
        uint8_t* nb = (uint8_t*)realloc(g_stage_buf, need);
        if (!nb) return -1;
        g_stage_buf = nb;
        g_stage_cap = need;
    }
    size_t done = 0;
#if defined(_WIN32)
    while (done < need) {
        OVERLAPPED ov;
        memset(&ov, 0, sizeof(ov));
        uint64_t pos = (uint64_t)file_off + (uint64_t)done;
        ov.Offset = (DWORD)(pos & 0xFFFFFFFFULL);
        ov.OffsetHigh = (DWORD)(pos >> 32);
        DWORD got = 0;
        DWORD chunk = (DWORD)((need - done) > 0x40000000ULL ? 0x40000000ULL : (need - done));
        if (!ReadFile(g_fds[fd_h].hfile, g_stage_buf + done, chunk, &got, &ov) || got == 0) return -1;
        done += (size_t)got;
    }
#else
    while (done < need) {
        ssize_t r = pread(g_fds[fd_h].fd, g_stage_buf + done, need - done, (off_t)(file_off + (int64_t)done));
        if (r <= 0) return -1;
        done += (size_t)r;
    }
#endif
    CUresult cr = f_cuMemcpyHtoDAsync
        ? f_cuMemcpyHtoDAsync(g_bufs[buf_h].dptr + (CUdeviceptr)buf_off, g_stage_buf, need, g_stream)
        : f_cuMemcpyHtoD(g_bufs[buf_h].dptr + (CUdeviceptr)buf_off, g_stage_buf, need);
    return cr == 0 ? (int64_t)done : -1;
}

int64_t tn_gpu_fd_close(int64_t fd_h) {
    if (fd_h <= 0 || fd_h >= MAX_FDS || !g_fds[fd_h].used) return 0;
#if defined(_WIN32)
    CloseHandle(g_fds[fd_h].hfile);
#else
    close(g_fds[fd_h].fd);
#endif
    g_fds[fd_h].used = 0;
    return 1;
}

// ============================================================================
// Unified `tn_cuda_*` C-ABI Entry Points (used by `std/gpu/cuda/cuda.taut`)
// ============================================================================
int64_t tn_cuda_init(void) { return tn_gpu_init(); }
int64_t tn_cuda_device_name_cstr(void) { return tn_gpu_device_name(); }
int64_t tn_cuda_compute_cap(void) { return (int64_t)(g_cc_major * 10 + g_cc_minor); }
int64_t tn_cuda_sm_count(void) { return (int64_t)g_sm_count; }
int64_t tn_cuda_vram_mb(void) { return tn_gpu_total_vram_mb(); }
double  tn_cuda_peak_gbs(void) {
    if (g_mem_clock_khz <= 0 || g_mem_bus_bits <= 0) return 0.0;
    return 2.0 * (double)g_mem_clock_khz * 1e3 * ((double)g_mem_bus_bits / 8.0) / 1e9;
}

int64_t tn_cuda_buf_uninit(int64_t byte_len) {
    if (!g_ready && !tn_gpu_init()) return 0;
    return tn_gpu_buf_alloc(byte_len < 16 ? 16 : byte_len);
}

int64_t tn_cuda_buf_create(int64_t data_ptr, int64_t byte_len) {
    int64_t h = tn_cuda_buf_uninit(byte_len);
    if (h <= 0) return 0;
    if (data_ptr != 0 && byte_len > 0 && tn_gpu_buf_write(h, 0, data_ptr, byte_len) <= 0) {
        tn_gpu_buf_free(h);
        return 0;
    }
    return h;
}

int64_t tn_cuda_buf_upload(int64_t handle, int64_t src_ptr, int64_t byte_len) {
    return tn_gpu_buf_write(handle, 0, src_ptr, byte_len);
}

int64_t tn_cuda_buf_read(int64_t handle, int64_t dst_ptr, int64_t byte_len) {
    return tn_gpu_buf_read(handle, 0, dst_ptr, byte_len);
}

int64_t tn_cuda_buf_free(int64_t handle) {
    return tn_gpu_buf_free(handle);
}

int64_t tn_cuda_compile_kernel(int64_t cu_cstr, int64_t fn_cstr) {
    if (!cu_cstr || !fn_cstr) return 0;
    if (!g_ready && !tn_gpu_init()) return 0;
    int64_t lib_h = tn_gpu_lib_compile(cu_cstr);
    if (lib_h <= 0) return 0;
    int64_t pipe_h = tn_gpu_pipe_get(lib_h, fn_cstr);
    if (pipe_h <= 0) {
        if (f_cuModuleUnload && g_libs[lib_h]) f_cuModuleUnload(g_libs[lib_h]);
        g_libs[lib_h] = NULL;
        return 0;
    }
    g_pipe_mods[pipe_h] = g_libs[lib_h];
    g_libs[lib_h] = NULL;
    return pipe_h;
}

int64_t tn_cuda_kernel_free(int64_t k_h) {
    if (k_h <= 0 || k_h >= MAX_PIPES || !g_pipes[k_h]) return 0;
    if (g_pipe_mods[k_h] && f_cuModuleUnload) f_cuModuleUnload(g_pipe_mods[k_h]);
    g_pipe_mods[k_h] = NULL;
    g_pipes[k_h] = NULL;
    return 1;
}

int64_t tn_cuda_launch_3buf_u32(
    int64_t k_h, int64_t b0, int64_t b1, int64_t b2, int64_t n_arg,
    int64_t gx, int64_t gy, int64_t gz, int64_t bx, int64_t by, int64_t bz
) {
    if (!g_ready || k_h <= 0 || k_h >= MAX_PIPES || !g_pipes[k_h]) return 0;
    CUdeviceptr p0 = (b0 > 0 && b0 < MAX_BUFS && g_bufs[b0].used) ? g_bufs[b0].dptr : 0;
    CUdeviceptr p1 = (b1 > 0 && b1 < MAX_BUFS && g_bufs[b1].used) ? g_bufs[b1].dptr : 0;
    CUdeviceptr p2 = (b2 > 0 && b2 < MAX_BUFS && g_bufs[b2].used) ? g_bufs[b2].dptr : 0;
    uint32_t nu = (uint32_t)n_arg;
    void* params[4] = { &p0, &p1, &p2, &nu };
    CUresult r = f_cuLaunchKernel(
        g_pipes[k_h],
        (unsigned int)(gx < 1 ? 1 : gx), (unsigned int)(gy < 1 ? 1 : gy), (unsigned int)(gz < 1 ? 1 : gz),
        (unsigned int)(bx < 1 ? 1 : bx), (unsigned int)(by < 1 ? 1 : by), (unsigned int)(bz < 1 ? 1 : bz),
        0u, g_stream, params, NULL
    );
    return r == 0 ? 1 : 0;
}

int64_t tn_cuda_sync(void) {
    if (!g_ready) return 0;
    if (g_stream && f_cuStreamSynchronize) return f_cuStreamSynchronize(g_stream) == 0 ? 1 : 0;
    if (f_cuCtxSynchronize) return f_cuCtxSynchronize() == 0 ? 1 : 0;
    return 0;
}
