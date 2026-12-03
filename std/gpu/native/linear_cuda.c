// Hosted Linux CUDA backend. Loading PTX through the driver keeps the CPU path
// usable without the CUDA toolkit or a link-time dependency on libcuda.
#include <stdint.h>
#include <stdlib.h>
#if defined(__linux__) && defined(__LP64__)
#include <dlfcn.h>
#include <pthread.h>
#include <string.h>

typedef uint64_t DevicePtr;
typedef void *Handle;
#define CUDA_FN(name, args) static int(*name) args
CUDA_FN(cuInit, (unsigned));
CUDA_FN(cuDeviceGet, (int *, int));
CUDA_FN(cuDevicePrimaryCtxRetain, (Handle *, int));
CUDA_FN(cuCtxPushCurrent_v2, (Handle));
CUDA_FN(cuCtxPopCurrent_v2, (Handle *));
CUDA_FN(cuModuleLoadData, (Handle *, const void *));
CUDA_FN(cuModuleGetFunction, (Handle *, Handle, const char *));
CUDA_FN(cuMemAlloc_v2, (DevicePtr *, size_t));
CUDA_FN(cuMemFree_v2, (DevicePtr));
CUDA_FN(cuMemcpyHtoD_v2, (DevicePtr, const void *, size_t));
CUDA_FN(cuMemcpyDtoH_v2, (void *, DevicePtr, size_t));
CUDA_FN(cuLaunchKernel,
        (Handle, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
         unsigned, Handle, void **, void **));

static Handle context, kernel;
static int status;
static pthread_once_t once = PTHREAD_ONCE_INIT;
static const char ptx[] =
    ".version 6.0\n.target sm_50\n.address_size 64\n"
    ".visible .entry linear(.param .u64 a,.param .u64 b,.param .u64 "
    "bias,.param .u64 o,"
    ".param .u32 k,.param .u32 n,.param .u32 total,.param .u32 biascount){\n"
    ".reg .u32 %r<20>; .reg .u64 %d<10>; .reg .f32 %f<8>; .reg .pred %p<4>;\n"
    "ld.param.u64 %d0,[a]; ld.param.u64 %d1,[b]; ld.param.u64 %d2,[bias]; "
    "ld.param.u64 %d3,[o];\n"
    "ld.param.u32 %r0,[k]; ld.param.u32 %r1,[n]; ld.param.u32 %r2,[total]; "
    "ld.param.u32 %r3,[biascount];\n"
    "mov.u32 %r4,%ctaid.x; mov.u32 %r5,%ntid.x; mov.u32 %r6,%tid.x; mad.lo.u32 "
    "%r7,%r4,%r5,%r6;\n"
    "setp.ge.u32 %p0,%r7,%r2; @%p0 bra done; div.u32 %r8,%r7,%r1; rem.u32 "
    "%r9,%r7,%r1;\n"
    "mul.lo.u32 %r10,%r8,%r0; mov.u32 %r11,0; mov.f32 %f0,0f00000000;\n"
    "loop_k: add.u32 %r12,%r10,%r11; mad.lo.u32 %r13,%r11,%r1,%r9;\n"
    "mad.wide.u32 %d4,%r12,4,%d0; mad.wide.u32 %d5,%r13,4,%d1;\n"
    "ld.global.f32 %f1,[%d4]; ld.global.f32 %f2,[%d5]; mul.rn.f32 %f3,%f1,%f2; "
    "add.rn.f32 %f0,%f0,%f3;\n"
    "add.u32 %r11,%r11,1; setp.lt.u32 %p1,%r11,%r0; @%p1 bra loop_k;\n"
    "rem.u32 %r14,%r7,%r3; mad.wide.u32 %d6,%r14,4,%d2; ld.global.f32 "
    "%f4,[%d6];\n"
    "add.rn.f32 %f5,%f0,%f4; setp.gt.f32 %p2,%f5,0f00000000; selp.f32 "
    "%f6,%f5,0f00000000,%p2;\n"
    "mad.wide.u32 %d7,%r7,4,%d3; st.global.f32 [%d7],%f6; done: ret; }\n";

static void init_cuda(void) {
  void *driver = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
  if (!driver)
    return;
#define LOAD(fn)                                                               \
  do {                                                                         \
    *(void **)(&fn) = dlsym(driver, #fn);                                      \
    if (!fn)                                                                   \
      return;                                                                  \
  } while (0)
  LOAD(cuInit);
  LOAD(cuDeviceGet);
  LOAD(cuDevicePrimaryCtxRetain);
  LOAD(cuCtxPushCurrent_v2);
  LOAD(cuCtxPopCurrent_v2);
  LOAD(cuModuleLoadData);
  LOAD(cuModuleGetFunction);
  LOAD(cuMemAlloc_v2);
  LOAD(cuMemFree_v2);
  LOAD(cuMemcpyHtoD_v2);
  LOAD(cuMemcpyDtoH_v2);
  LOAD(cuLaunchKernel);
  int dev;
  if (cuInit(0) || cuDeviceGet(&dev, 0))
    return;
  status = -6;
  if (cuDevicePrimaryCtxRetain(&context, dev) || cuCtxPushCurrent_v2(context))
    return;
  Handle module, popped;
  if (!cuModuleLoadData(&module, ptx) &&
      !cuModuleGetFunction(&kernel, module, "linear"))
    status = 2;
  cuCtxPopCurrent_v2(&popped);
}

static int alloc_input(DevicePtr *dev, const double *data, size_t count) {
  if (cuMemAlloc_v2(dev, count * sizeof(float)))
    return 0;
  float *packed = malloc(count * sizeof(float));
  if (!packed)
    return 0;
  for (size_t i = 0; i < count; i++)
    packed[i] = (float)data[i];
  int ok = !cuMemcpyHtoD_v2(*dev, packed, count * sizeof(float));
  free(packed);
  return ok;
}
static int launch(DevicePtr a, DevicePtr w, DevicePtr bias, DevicePtr output,
                  unsigned k, unsigned n, unsigned total, unsigned biascount) {
  void *params[] = {&a, &w, &bias, &output, &k, &n, &total, &biascount};
  return cuLaunchKernel(kernel, (total + 127) / 128, 1, 1, 128, 1, 1, 0, NULL,
                        params, NULL);
}
#endif

int64_t tn_linear_cuda_status(void) {
#if defined(__linux__) && defined(__LP64__)
  pthread_once(&once, init_cuda);
  return status;
#else
  return 0;
#endif
}

// Geometry is checked by the common hosted entry before this backend is called.
int64_t tn_linear_cuda_graph(const double *a, const double *w, const double *b,
                             const double *w2, const double *b2, double *output,
                             const int64_t *s) {
#if defined(__linux__) && defined(__LP64__)
  if (tn_linear_cuda_status() != 2 || cuCtxPushCurrent_v2(context))
    return -6;
  const unsigned m = s[0], k = s[1], n = s[2], br = s[3], o = s[4], br2 = s[5];
  DevicePtr d[7] = {0};
  int ok = 0;
  unsigned count = m * (o ? o : n);
  float *result = malloc(count * sizeof(float));
  if (!result || !alloc_input(&d[0], a, m * k) ||
      !alloc_input(&d[1], w, k * n) || !alloc_input(&d[2], b, br * n) ||
      cuMemAlloc_v2(&d[3], m * n * sizeof(float)))
    goto cleanup;
  if (o &&
      (!alloc_input(&d[4], w2, n * o) || !alloc_input(&d[5], b2, br2 * o) ||
       cuMemAlloc_v2(&d[6], count * sizeof(float))))
    goto cleanup;
  if (launch(d[0], d[1], d[2], d[3], k, n, m * n, br * n))
    goto cleanup;
  if (o && launch(d[3], d[4], d[5], d[6], n, o, count, br2 * o))
    goto cleanup;
  if (cuMemcpyDtoH_v2(result, o ? d[6] : d[3], count * sizeof(float)))
    goto cleanup;
  for (unsigned i = 0; i < count; i++)
    output[i] = result[i];
  ok = 1;
cleanup:
  free(result);
  for (int i = 0; i < 7; i++)
    if (d[i])
      cuMemFree_v2(d[i]);
  Handle popped;
  cuCtxPopCurrent_v2(&popped);
  return ok ? 2 : -6;
#else
  (void)a;
  (void)w;
  (void)b;
  (void)w2;
  (void)b2;
  (void)output;
  (void)s;
  return 0;
#endif
}
