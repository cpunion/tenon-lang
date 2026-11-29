// The ABI uses doubles for host transport so JIT and AOT share a scalar list layout.
// Computation and GPU buffers use Float32. Status 1 means completed GPU execution.
#include <stdint.h>
#if defined(__APPLE__)
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <dispatch/dispatch.h>

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> pipeline;
static int64_t status;

int64_t tn_linear_relu_metal_status(void) {
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        device = MTLCreateSystemDefaultDevice();
        if (!device) return;
        NSString *source = @"#include <metal_stdlib>\nusing namespace metal;\n"
            "#pragma clang fp contract(off)\n"
            "kernel void linear_relu(device const float *a [[buffer(0)]],"
            "device const float *b [[buffer(1)]], device const float *bias [[buffer(2)]],"
            "device float *out [[buffer(3)]], constant uint2 &kn [[buffer(4)]],"
            "uint tid [[thread_position_in_grid]]) {"
            "uint row=tid/kn.y, col=tid%kn.y; float sum=0.0f;"
            "for(uint p=0;p<kn.x;++p) sum=sum+a[row*kn.x+p]*b[p*kn.y+col];"
            "float v=sum+bias[tid]; out[tid]=v>0.0f?v:0.0f; }";
        MTLCompileOptions *options = [[MTLCompileOptions alloc] init];
        if (@available(macOS 15.0, iOS 18.0, *)) options.mathMode = MTLMathModeSafe;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        else options.fastMathEnabled = NO;
#pragma clang diagnostic pop
        id<MTLLibrary> library = [device newLibraryWithSource:source options:options error:NULL];
        id<MTLFunction> function = [library newFunctionWithName:@"linear_relu"];
        if (function) pipeline = [device newComputePipelineStateWithFunction:function error:NULL];
        queue = [device newCommandQueue];
        status = pipeline && queue ? 1 : -1;
    });
    return status;
}

static id<MTLBuffer> upload(const double *src, NSUInteger count) {
    id<MTLBuffer> buffer = [device newBufferWithLength:count*sizeof(float) options:MTLResourceStorageModeShared];
    if (buffer) {
        float *dst = buffer.contents;
        for (NSUInteger i = 0; i < count; i++) dst[i] = (float)src[i];
    }
    return buffer;
}
#endif

int64_t tn_linear_relu_metal_run(const double *a, const double *b, const double *bias, double *out,
                                 int64_t m, int64_t k, int64_t n) {
#if defined(__APPLE__)
    @autoreleasepool {
        int64_t ready = tn_linear_relu_metal_status();
        if (ready != 1) return ready;
        if (!a || !b || !bias || !out || m < 1 || m > 4096 || k < 1 || k > 4096 || n < 1 || n > 4096) return -2;
        id<MTLBuffer> aa=upload(a,m*k), bb=upload(b,k*n), cc=upload(bias,m*n);
        id<MTLBuffer> result=[device newBufferWithLength:m*n*sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cmd=[queue commandBuffer];
        id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
        if (!aa || !bb || !cc || !result || !enc) return -2;
        uint32_t kn[2]={(uint32_t)k,(uint32_t)n};
        [enc setComputePipelineState:pipeline];
        [enc setBuffer:aa offset:0 atIndex:0]; [enc setBuffer:bb offset:0 atIndex:1];
        [enc setBuffer:cc offset:0 atIndex:2]; [enc setBuffer:result offset:0 atIndex:3];
        [enc setBytes:kn length:sizeof(kn) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(m*n,1,1) threadsPerThreadgroup:MTLSizeMake(MIN(pipeline.threadExecutionWidth,(NSUInteger)(m*n)),1,1)];
        [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -2;
        const float *values=result.contents;
        for (int64_t i=0; i<m*n; i++) out[i]=values[i];
        return 1;
    }
#else
    (void)a; (void)b; (void)bias; (void)out; (void)m; (void)k; (void)n;
    return 0;
#endif
}

#if !defined(__APPLE__)
int64_t tn_linear_relu_metal_status(void) { return 0; }
#endif

// Last completed graph on this host thread. A failed RequireGpu call clears the receipt.
#if defined(_MSC_VER)
static __declspec(thread) int64_t last_status = -4;
#else
static _Thread_local int64_t last_status = -4;
#endif
int64_t tn_linear_relu_last(void) { return last_status; }
int64_t tn_linear_relu_record(int64_t value) { last_status = value; return value; }
