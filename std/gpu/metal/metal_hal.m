// std/gpu/metal/metal_hal.m — Minimal Generic Apple Silicon Metal Compute HAL (~325 lines)
// Contains ZERO AI/model/math/shader/tokenizer code:
//   - Page-aligned zero-copy mmap -> MTLBuffer
//   - Generic MTLBuffer alloc / read / write / free
//   - Compiles MSL source emitted by Taut's own `@kernel` compiler (`gpu_embedded_msl()`)
//   - Single-Command-Buffer batched dispatch with (buffer, byte_offset) bindings & uniform bytes
//   - Generic POSIX `F_NOCACHE` uncached SSD `pread` directly into unified `MTLBuffer`
//   - Mach `phys_footprint` RSS telemetry & monotonic wall-clock timer

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <fcntl.h>
#include <mach/mach.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define MAX_BUFS  1024
#define MAX_LIBS  16
#define MAX_PIPES 128

typedef struct {
    id<MTLBuffer> buf;
    void* mmap_ptr;
    size_t mmap_len;
    size_t file_size;
    int fd;
    int used;
} GpuBufSlot;

typedef struct {
    int32_t p[8];
    float f[4];
} GpuParamsABI;

static id<MTLDevice> g_dev = nil;
static id<MTLCommandQueue> g_queue = nil;
static id<MTLCommandBuffer> g_cb = nil;
static id<MTLComputeCommandEncoder> g_enc = nil;
static GpuBufSlot g_bufs[MAX_BUFS];
static id<MTLLibrary> g_libs[MAX_LIBS];
static id<MTLComputePipelineState> g_pipes[MAX_PIPES];
static char g_dev_name[256] = "Apple Metal GPU";

// Backend kind: 1 = Apple Metal, 2 = NVIDIA CUDA
int64_t tn_gpu_backend_kind(void) {
    return 1;
}

int64_t tn_gpu_init(void) {
    @autoreleasepool {
        if (g_dev != nil) return 1;
        g_dev = MTLCreateSystemDefaultDevice();
        if (!g_dev) return 0;
        g_queue = [g_dev newCommandQueue];
        if (!g_queue) return 0;
        const char* nm = [[g_dev name] UTF8String];
        if (nm) {
            strncpy(g_dev_name, nm, sizeof(g_dev_name) - 1);
            g_dev_name[sizeof(g_dev_name) - 1] = 0;
        }
        return 1;
    }
}

int64_t tn_gpu_device_name(void) {
    return (int64_t)(uintptr_t)g_dev_name;
}

int64_t tn_gpu_total_vram_mb(void) {
    if (!g_dev) return 0;
    return (int64_t)([g_dev recommendedMaxWorkingSetSize] / (1024ULL * 1024ULL));
}

static int alloc_buf_slot(void) {
    for (int i = 1; i < MAX_BUFS; i++) {
        if (!g_bufs[i].used) return i;
    }
    return 0;
}

int64_t tn_gpu_mmap_file(int64_t path_cstr) {
    @autoreleasepool {
        if (!g_dev || !path_cstr) return 0;
        const char* path = (const char*)(uintptr_t)path_cstr;
        int fd = open(path, O_RDONLY);
        if (fd < 0) return 0;
        struct stat st;
        if (fstat(fd, &st) != 0 || st.st_size <= 0) { close(fd); return 0; }
        size_t fsz = (size_t)st.st_size;
        size_t pg = (size_t)getpagesize();
        size_t map_len = (fsz + pg - 1) & ~(pg - 1);
        void* ptr = mmap(NULL, map_len, PROT_READ, MAP_PRIVATE, fd, 0);
        if (ptr == MAP_FAILED) { close(fd); return 0; }
        id<MTLBuffer> buf = [g_dev newBufferWithBytesNoCopy:ptr
                                                     length:map_len
                                                    options:MTLResourceStorageModeShared
                                                deallocator:nil];
        if (!buf) { munmap(ptr, map_len); close(fd); return 0; }
        int idx = alloc_buf_slot();
        if (!idx) { munmap(ptr, map_len); close(fd); return 0; }
        g_bufs[idx].buf = buf;
        g_bufs[idx].mmap_ptr = ptr;
        g_bufs[idx].mmap_len = map_len;
        g_bufs[idx].file_size = fsz;
        g_bufs[idx].fd = fd;
        g_bufs[idx].used = 1;
        return (int64_t)idx;
    }
}

int64_t tn_gpu_mmap_size(int64_t h) {
    if (h <= 0 || h >= MAX_BUFS || !g_bufs[h].used) return 0;
    return (int64_t)g_bufs[h].file_size;
}

int64_t tn_gpu_mmap_read(int64_t h, int64_t byte_off, int64_t dst_ptr, int64_t byte_len) {
    if (h <= 0 || h >= MAX_BUFS || !g_bufs[h].used || !dst_ptr || byte_off < 0 || byte_len <= 0) return 0;
    uint8_t* base = (uint8_t*)[g_bufs[h].buf contents];
    if (!base) return 0;
    size_t max_len = g_bufs[h].file_size > 0 ? g_bufs[h].file_size : (size_t)g_bufs[h].buf.length;
    if ((size_t)byte_off + (size_t)byte_len > max_len) return 0;
    memcpy((void*)(uintptr_t)dst_ptr, base + byte_off, (size_t)byte_len);
    return byte_len;
}

int64_t tn_gpu_buf_alloc(int64_t byte_len) {
    @autoreleasepool {
        if (!g_dev || byte_len <= 0) return 0;
        size_t sz = (size_t)byte_len;
        if (sz < 16) sz = 16;
        id<MTLBuffer> buf = [g_dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
        if (!buf) return 0;
        memset([buf contents], 0, sz);
        int idx = alloc_buf_slot();
        if (!idx) return 0;
        g_bufs[idx].buf = buf;
        g_bufs[idx].mmap_ptr = NULL;
        g_bufs[idx].mmap_len = 0;
        g_bufs[idx].file_size = sz;
        g_bufs[idx].fd = -1;
        g_bufs[idx].used = 1;
        return (int64_t)idx;
    }
}

int64_t tn_gpu_buf_write(int64_t h, int64_t byte_off, int64_t src_ptr, int64_t byte_len) {
    if (h <= 0 || h >= MAX_BUFS || !g_bufs[h].used || !src_ptr || byte_off < 0 || byte_len <= 0) return 0;
    uint8_t* base = (uint8_t*)[g_bufs[h].buf contents];
    if (!base || (size_t)(byte_off + byte_len) > (size_t)g_bufs[h].buf.length) return 0;
    memcpy(base + byte_off, (const void*)(uintptr_t)src_ptr, (size_t)byte_len);
    return byte_len;
}

int64_t tn_gpu_buf_read(int64_t h, int64_t byte_off, int64_t dst_ptr, int64_t byte_len) {
    return tn_gpu_mmap_read(h, byte_off, dst_ptr, byte_len);
}

int64_t tn_gpu_buf_free(int64_t h) {
    @autoreleasepool {
        if (h <= 0 || h >= MAX_BUFS || !g_bufs[h].used) return 0;
        g_bufs[h].buf = nil;
        if (g_bufs[h].mmap_ptr) { munmap(g_bufs[h].mmap_ptr, g_bufs[h].mmap_len); g_bufs[h].mmap_ptr = NULL; }
        if (g_bufs[h].fd >= 0) { close(g_bufs[h].fd); g_bufs[h].fd = -1; }
        g_bufs[h].used = 0;
        return 1;
    }
}

int64_t tn_gpu_lib_compile(int64_t msl_cstr) {
    @autoreleasepool {
        if (!g_dev || !msl_cstr) return 0;
        NSString* src = [NSString stringWithUTF8String:(const char*)(uintptr_t)msl_cstr];
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
#if defined(__MAC_15_0) && __MAC_OS_X_VERSION_MAX_ALLOWED >= __MAC_15_0
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeFast;
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled = YES;
#pragma clang diagnostic pop
        }
#else
        opts.fastMathEnabled = YES;
#endif
        NSError* err = nil;
        id<MTLLibrary> lib = [g_dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            fprintf(stderr, "[metal_hal] MSL compile error: %s\n", [[err localizedDescription] UTF8String]);
            return 0;
        }
        for (int i = 1; i < MAX_LIBS; i++) {
            if (g_libs[i] == nil) { g_libs[i] = lib; return (int64_t)i; }
        }
        return 0;
    }
}

int64_t tn_gpu_pipe_get(int64_t lib_h, int64_t fn_cstr) {
    @autoreleasepool {
        if (lib_h <= 0 || lib_h >= MAX_LIBS || g_libs[lib_h] == nil || !fn_cstr) return 0;
        NSString* name = [NSString stringWithUTF8String:(const char*)(uintptr_t)fn_cstr];
        id<MTLFunction> fn = [g_libs[lib_h] newFunctionWithName:name];
        if (!fn) {
            fprintf(stderr, "[metal_hal] Missing kernel function: %s\n", [name UTF8String]);
            return 0;
        }
        NSError* err = nil;
        id<MTLComputePipelineState> pso = [g_dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            fprintf(stderr, "[metal_hal] Pipeline error (%s): %s\n", [name UTF8String], [[err localizedDescription] UTF8String]);
            return 0;
        }
        for (int i = 1; i < MAX_PIPES; i++) {
            if (g_pipes[i] == nil) { g_pipes[i] = pso; return (int64_t)i; }
        }
        return 0;
    }
}

int64_t tn_gpu_cmd_begin(void) {
    @autoreleasepool {
        if (!g_queue) return 0;
        g_cb = [g_queue commandBufferWithUnretainedReferences];
        if (!g_cb) return 0;
        g_enc = [g_cb computeCommandEncoder];
        return g_enc != nil ? 1 : 0;
    }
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
    if (!g_enc || pipe_h <= 0 || pipe_h >= MAX_PIPES || g_pipes[pipe_h] == nil) return 0;
    [g_enc setComputePipelineState:g_pipes[pipe_h]];
    int64_t bs[6] = { b0, b1, b2, b3, b4, b5 };
    int64_t os[6] = { o0, o1, o2, o3, o4, o5 };
    for (int i = 0; i < n_bufs && i < 6; i++) {
        int64_t bh = bs[i];
        if (os[i] < 0) {
            fprintf(stderr, "[metal_hal] ERROR: negative offset %lld on pipe %lld slot %d\n", (long long)os[i], (long long)pipe_h, i);
            return 0;
        }
        if (bh > 0 && bh < MAX_BUFS && g_bufs[bh].used) {
            [g_enc setBuffer:g_bufs[bh].buf offset:(NSUInteger)os[i] atIndex:(NSUInteger)i];
        }
    }
    GpuParamsABI par;
    par.p[0] = (int32_t)p0; par.p[1] = (int32_t)p1; par.p[2] = (int32_t)p2; par.p[3] = (int32_t)p3;
    par.p[4] = (int32_t)p4; par.p[5] = (int32_t)p5; par.p[6] = (int32_t)p6; par.p[7] = (int32_t)p7;
    par.f[0] = (float)f0;   par.f[1] = (float)f1;   par.f[2] = (float)f2;   par.f[3] = (float)f3;
    [g_enc setBytes:&par length:sizeof(par) atIndex:(NSUInteger)n_bufs];
    [g_enc dispatchThreadgroups:MTLSizeMake((NSUInteger)gx, (NSUInteger)gy, (NSUInteger)gz)
          threadsPerThreadgroup:MTLSizeMake((NSUInteger)tx, (NSUInteger)ty, (NSUInteger)tz)];
    return 1;
}

int64_t tn_gpu_cmd_commit_wait(void) {
    @autoreleasepool {
        if (!g_cb || !g_enc) return 0;
        [g_enc endEncoding];
        g_enc = nil;
        [g_cb commit];
        [g_cb waitUntilCompleted];
        int ok = (g_cb.status == MTLCommandBufferStatusCompleted) ? 1 : 0;
        if (!ok) {
            fprintf(stderr, "[metal_hal] CommandBuffer failed: %s\n", [[g_cb.error localizedDescription] UTF8String]);
        }
        g_cb = nil;
        return ok;
    }
}

double tn_gpu_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

int64_t tn_gpu_rss_mb(void) {
    task_vm_info_data_t info;
    mach_msg_type_number_t cnt = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &cnt) == KERN_SUCCESS) {
        return (int64_t)(info.phys_footprint / (1024ULL * 1024ULL));
    }
    return 0;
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
    int fd = open((const char*)(uintptr_t)path_cstr, O_RDONLY);
    if (fd < 0) return -1;
#ifdef F_NOCACHE
    if (nocache) (void)fcntl(fd, F_NOCACHE, 1);
#else
    (void)nocache;
#endif
    return (int64_t)fd;
}

int64_t tn_gpu_fd_pread_buf(int64_t fd, int64_t file_off, int64_t buf_h, int64_t buf_off, int64_t byte_len) {
    if (fd < 0 || buf_h <= 0 || buf_h >= MAX_BUFS || !g_bufs[buf_h].used || byte_len <= 0 || file_off < 0 || buf_off < 0) return -1;
    uint8_t* dst = (uint8_t*)[g_bufs[buf_h].buf contents];
    if (!dst || (size_t)(buf_off + byte_len) > (size_t)g_bufs[buf_h].buf.length) return -1;
    size_t done = 0;
    while (done < (size_t)byte_len) {
        ssize_t r = pread((int)fd, dst + buf_off + done, (size_t)byte_len - done, (off_t)(file_off + (int64_t)done));
        if (r <= 0) return -1;
        done += (size_t)r;
    }
    return (int64_t)done;
}

int64_t tn_gpu_fd_close(int64_t fd) {
    if (fd < 0) return 0;
    return close((int)fd) == 0 ? 1 : 0;
}
