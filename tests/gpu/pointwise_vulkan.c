#include "../../std/gpu/vulkan/vulkan_shim.c"

// Compile the fixture with glslc -mfmt=c and run it through the ordinary shim.
static const uint32_t shader[] =
#include "pointwise.spv.inc"
;

int main(void) {
    if (!tn_vk_init() || !g_vk.compute_ready) {
        fprintf(stderr, "Vulkan compute is unavailable\n");
        return 1;
    }
    fprintf(stderr, "%s initialized with %d pipelines\n", g_vk.device_name, g_vk.pipelines_ready);
    TnVkPipe pipe = {0};
    if (!tn_vk_build_pipe(&pipe, shader, sizeof(shader), 3, 0)) return 1;
    enum { count = 8, capacity = 256 };
    float a[capacity], b[capacity], out[capacity];
    for (int i = 0; i < capacity; ++i) {
        a[i] = (float)(i + 3);
        b[i] = (float)(2 * i - 2);
        out[i] = -12345.0f;
    }
    int64_t buffers[] = {
        tn_vk_buf_create((intptr_t)a, sizeof(a)),
        tn_vk_buf_create((intptr_t)b, sizeof(b)),
        tn_vk_buf_create((intptr_t)out, sizeof(out)),
    };
    if (!buffers[0] || !buffers[1] || !buffers[2]) return 1;
    if (!tn_vk_dispatch(&pipe, buffers, 3, NULL, 0, 4, 1, 1)) return 1;
    if (tn_vk_buf_read(buffers[2], (intptr_t)out, sizeof(out)) != sizeof(out)) return 1;
    for (int i = 0; i < capacity; ++i) {
        float expected = i < count ? (b[i] - a[i]) * b[i] : -12345.0f;
        if (out[i] != expected) {
            fprintf(stderr, "%s at %d: got %g expected %g\n", g_vk.device_name, i, out[i], expected);
            return 2;
        }
    }
    for (int i = 0; i < 3; ++i) tn_vk_buf_free(buffers[i]);
    printf("%s: all 8 outputs and %d guard values matched\n", g_vk.device_name, capacity - count);
    return 0;
}
