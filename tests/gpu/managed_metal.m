// Execute the generated bounded shader through the standard Metal host bridge.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>
int64_t tn_metal_compile_compute(int64_t, int64_t);
int64_t tn_metal_buf_create(int64_t, int64_t);
int64_t tn_metal_buf_read(int64_t, int64_t, int64_t);
int64_t tn_metal_dispatch_compute4(int64_t, int64_t, int64_t, int64_t, int64_t,
                                   int64_t, int64_t, int64_t);
int64_t tn_metal_dispatch_threadgroups4(int64_t, int64_t, int64_t, int64_t,
                                        int64_t, int64_t, int64_t, int64_t,
                                        int64_t, int64_t, int64_t);

int main(int argc, char **argv) {
  @autoreleasepool {
    if (!MTLCreateSystemDefaultDevice()) {
      puts("Metal device unavailable");
      return 77;
    }
    if (argc != 2)
      return 1;
    NSString *source = [NSString stringWithContentsOfFile:@(argv[1])
                                                 encoding:NSUTF8StringEncoding
                                                    error:NULL];
    int64_t p = tn_metal_compile_compute((intptr_t)source.UTF8String,
                                         (intptr_t)"bounded");
    float input[16], output[8] = {0};
    for (int i = 0; i < 16; i++)
      input[i] = i;
    int64_t a = tn_metal_buf_create((intptr_t)input, sizeof(input)),
            b = tn_metal_buf_create((intptr_t)output, sizeof(output));
    if (!p || !a || !b)
      return 1;
    if (tn_metal_dispatch_compute4(p, a, b, 0, 0, 7, 1, 1) ||
        tn_metal_dispatch_compute4(p, b, a, 0, 0, 8, 1, 1) ||
        tn_metal_dispatch_compute4(p, a, a, 0, 0, 8, 1, 1) ||
        tn_metal_dispatch_threadgroups4(p, a, b, 0, 0, 1, 1, 1, 8, 1, 1))
      return 2;
    if (!tn_metal_dispatch_compute4(p, a, b, 0, 0, 8, 1, 1) ||
        !tn_metal_dispatch_threadgroups4(p, a, b, 0, 0, 2, 1, 1, 4, 1, 1))
      return 3;
    if (tn_metal_buf_read(b, (intptr_t)output, sizeof(output)) !=
        sizeof(output))
      return 4;
    for (int i = 0; i < 8; i++)
      if (output[i] != 2 * i + 1)
        return 5;
    puts("Metal bounded grid, group, capacities, exclusive binding and "
         "readback passed");
  }
  return 0;
}
