// The ABI uses doubles for host transport so JIT and AOT share a scalar list layout.
// Computation and GPU buffers use Float32. Status 1 means completed GPU execution.
#include <stdint.h>
#if defined(__APPLE__)
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <dispatch/dispatch.h>
#include <string.h>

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
            "device float *out [[buffer(3)]], constant uint4 &shape [[buffer(4)]],"
            "uint tid [[thread_position_in_grid]]) {"
            "if(tid>=shape.z) return; uint row=tid/shape.y, col=tid%shape.y; float sum=0.0f;"
            "for(uint p=0;p<shape.x;++p) sum=sum+a[row*shape.x+p]*b[p*shape.y+col];"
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

// Metal may flush subnormals. Track the smallest power of two dividing every
// nonzero operand. If product and bias quanta are >= 2^-126, every nonzero
// exact product/addition is normal. Rounding to Float32 preserves that lattice.
static int binary_quantum(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    uint32_t exponent = (bits >> 23) & 255, fraction = bits & 0x7fffff;
    if (exponent == 255 || (exponent == 0 && fraction)) return -1000;
    if (exponent == 0) return 128;
    return (int)exponent - 150 + __builtin_ctz(fraction | 0x800000);
}

static id<MTLBuffer> upload(const double *src, NSUInteger count, int *quantum) {
    id<MTLBuffer> buffer = [device newBufferWithLength:count*sizeof(float) options:MTLResourceStorageModeShared];
    if (buffer) {
        float *dst = buffer.contents;
        for (NSUInteger i = 0; i < count; i++) {
            dst[i] = (float)src[i];
            int q = binary_quantum(dst[i]);
            if (q < *quantum) *quantum = q;
        }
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
        int qa = 128, qb = 128, qc = 128;
        NSUInteger count = (NSUInteger)(m*n);
        id<MTLBuffer> aa = upload(a, m*k, &qa);
        id<MTLBuffer> bb = upload(b, k*n, &qb);
        id<MTLBuffer> cc = upload(bias, count, &qc);
        if (!aa || !bb || !cc) return -2;
        if (qa + qb < -126 || qc < -126) return -5;

        id<MTLBuffer> result = [device newBufferWithLength:count*sizeof(float) options:MTLResourceStorageModeShared];
        if (!result) return -2;
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) return -2;
        uint32_t shape[4] = {(uint32_t)k, (uint32_t)n, (uint32_t)count, 0};
        [enc setComputePipelineState:pipeline];
        [enc setBuffer:aa offset:0 atIndex:0];
        [enc setBuffer:bb offset:0 atIndex:1];
        [enc setBuffer:cc offset:0 atIndex:2];
        [enc setBuffer:result offset:0 atIndex:3];
        [enc setBytes:shape length:sizeof(shape) atIndex:4];
        NSUInteger width = pipeline.threadExecutionWidth;
        [enc dispatchThreadgroups:MTLSizeMake((count + width - 1)/width, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -2;
        const float *values = result.contents;
        for (NSUInteger i = 0; i < count; i++) out[i] = values[i];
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
