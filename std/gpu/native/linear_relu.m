// The ABI uses doubles for host transport so JIT and AOT share a scalar list
// layout. Computation and GPU buffers use Float32. Status 1 means completed GPU
// execution.
#include <stdint.h>
#if defined(__APPLE__)
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <dispatch/dispatch.h>
#include <float.h>
#include <math.h>
#include <string.h>

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> pipeline;
static int64_t status;

int64_t tn_linear_relu_metal_status(void) {
  static dispatch_once_t once;
  dispatch_once(&once, ^{
    device = MTLCreateSystemDefaultDevice();
    if (!device)
      return;
    NSString *source =
        @"#include <metal_stdlib>\nusing namespace metal;\n"
         "#pragma clang fp contract(off)\n"
         "kernel void linear_relu(device const float *a [[buffer(0)]],"
         "device const float *b [[buffer(1)]], device const float *bias "
         "[[buffer(2)]],"
         "device float *out [[buffer(3)]], constant uint4 &shape [[buffer(4)]],"
         "uint tid [[thread_position_in_grid]]) {"
         "if(tid>=shape.z) return; uint row=tid/shape.y, col=tid%shape.y; "
         "float sum=0.0f;"
         "for(uint p=0;p<shape.x;++p) "
         "sum=sum+a[row*shape.x+p]*b[p*shape.y+col];"
         "float v=sum+bias[tid%shape.w]; out[tid]=v>0.0f?v:0.0f; }";
    MTLCompileOptions *options = [[MTLCompileOptions alloc] init];
    if (@available(macOS 15.0, iOS 18.0, *))
      options.mathMode = MTLMathModeSafe;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    else
      options.fastMathEnabled = NO;
#pragma clang diagnostic pop
    id<MTLLibrary> library = [device newLibraryWithSource:source
                                                  options:options
                                                    error:NULL];
    id<MTLFunction> function = [library newFunctionWithName:@"linear_relu"];
    if (function)
      pipeline = [device newComputePipelineStateWithFunction:function
                                                       error:NULL];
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
  if (exponent == 255 || (exponent == 0 && fraction))
    return -1000;
  if (exponent == 0)
    return 128;
  return (int)exponent - 150 + __builtin_ctz(fraction | 0x800000);
}

typedef struct {
  int quantum;
  double magnitude;
} Precision;
static id<MTLBuffer> upload(const double *src, NSUInteger count,
                            Precision *range) {
  id<MTLBuffer> buffer =
      [device newBufferWithLength:count * sizeof(float)
                          options:MTLResourceStorageModeShared];
  if (buffer) {
    float *dst = buffer.contents;
    for (NSUInteger i = 0; i < count; i++) {
      dst[i] = (float)src[i];
      int q = binary_quantum(dst[i]);
      if (q < range->quantum)
        range->quantum = q;
      range->magnitude = fmax(range->magnitude, fabs(src[i]));
    }
  }
  return buffer;
}
static void encode(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> a,
                   id<MTLBuffer> b, id<MTLBuffer> bias, id<MTLBuffer> out,
                   NSUInteger m, NSUInteger k, NSUInteger n,
                   NSUInteger bias_rows) {
  uint32_t shape[4] = {(uint32_t)k, (uint32_t)n, (uint32_t)(m * n),
                       (uint32_t)(bias_rows * n)};
  [enc setComputePipelineState:pipeline];
  [enc setBuffer:a offset:0 atIndex:0];
  [enc setBuffer:b offset:0 atIndex:1];
  [enc setBuffer:bias offset:0 atIndex:2];
  [enc setBuffer:out offset:0 atIndex:3];
  [enc setBytes:shape length:sizeof(shape) atIndex:4];
  NSUInteger width = pipeline.threadExecutionWidth;
  [enc dispatchThreadgroups:MTLSizeMake((m * n + width - 1) / width, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
  [enc endEncoding];
}
#else
int64_t tn_linear_relu_metal_status(void) { return 0; }
#endif

int64_t tn_linear_cuda_status(void);
int64_t tn_linear_cuda_graph(const double *, const double *, const double *,
                             const double *, const double *, double *,
                             const int64_t *);
int64_t tn_linear_backend_status(void) {
#if defined(__APPLE__)
  return tn_linear_relu_metal_status();
#else
  return tn_linear_cuda_status();
#endif
}

int64_t tn_linear_graph_run(const double *a, const double *w,
                            const double *bias, const double *w2,
                            const double *bias2, double *out,
                            const int64_t *s) {
  if (!s || !a || !w || !bias || !out)
    return -2;
  const int64_t m = s[0], k = s[1], n = s[2], br = s[3], o = s[4], br2 = s[5];
  if (m < 1 || m > 4096 || k < 1 || k > 4096 || n < 1 || n > 4096 ||
      (br != 1 && br != m) || o < 0 || o > 4096 ||
      (o && (!w2 || !bias2 || (br2 != 1 && br2 != m))))
    return -2;
#if defined(__APPLE__)
  @autoreleasepool {
    int64_t ready = tn_linear_relu_metal_status();
    if (ready != 1)
      return ready;
    Precision ra = {128, 0}, rw = {128, 0}, rb = {128, 0}, rw2 = {128, 0},
              rb2 = {128, 0};
    id<MTLBuffer> aa = upload(a, m * k, &ra), ww = upload(w, k * n, &rw),
                  bb = upload(bias, br * n, &rb);
    if (!aa || !ww || !bb)
      return -2;
    int first_quantum = MIN(ra.quantum + rw.quantum, rb.quantum);
    if (first_quantum < -126)
      return -5;
    id<MTLBuffer> hidden =
        [device newBufferWithLength:m * n * sizeof(float)
                            options:o ? MTLResourceStorageModePrivate
                                      : MTLResourceStorageModeShared];
    if (!hidden)
      return -2;
    id<MTLBuffer> ww2 = nil, bb2 = nil, result = hidden;
    if (o) {
      ww2 = upload(w2, n * o, &rw2);
      bb2 = upload(bias2, br2 * o, &rb2);
      if (!ww2 || !bb2)
        return -2;
      // Bound the hidden FP32 lattice and magnitude before it stays on device.
      if (rw2.quantum == -1000 || first_quantum + rw2.quantum < -126 ||
          rb2.quantum < -126 ||
          2 * (ra.magnitude * rw.magnitude * k + rb.magnitude) > FLT_MAX)
        return -5;
      result = [device newBufferWithLength:m * o * sizeof(float)
                                   options:MTLResourceStorageModeShared];
      if (!result)
        return -2;
    }
    id<MTLCommandBuffer> cmd = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    if (!enc)
      return -2;
    encode(enc, aa, ww, bb, hidden, m, k, n, br);
    if (o) {
      id<MTLComputeCommandEncoder> second = [cmd computeCommandEncoder];
      if (!second)
        return -2;
      encode(second, hidden, ww2, bb2, result, m, n, o, br2);
    }
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted)
      return -2;
    const float *values = result.contents;
    for (int64_t i = 0; i < m * (o ? o : n); i++)
      out[i] = values[i];
    return 1;
  }
#else
  return tn_linear_cuda_graph(a, w, bias, w2, bias2, out, s);
#endif
}

int64_t tn_linear_relu_metal_run(const double *a, const double *w,
                                 const double *bias, double *out, int64_t m,
                                 int64_t k, int64_t n) {
#if defined(__APPLE__)
  const int64_t geometry[6] = {m, k, n, m, 0, 0};
  return tn_linear_graph_run(a, w, bias, NULL, NULL, out, geometry);
#else
  (void)a;
  (void)w;
  (void)bias;
  (void)out;
  (void)m;
  (void)k;
  (void)n;
  return 0;
#endif
}

// Last completed graph on this host thread. A failed RequireGpu call clears the
// receipt.
#if defined(_MSC_VER)
static __declspec(thread) int64_t last_status = -4;
#else
static _Thread_local int64_t last_status = -4;
#endif
int64_t tn_linear_relu_last(void) { return last_status; }
int64_t tn_linear_relu_record(int64_t value) {
  last_status = value;
  return value;
}
