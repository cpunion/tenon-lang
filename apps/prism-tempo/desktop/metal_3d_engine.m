// apps/prism-tempo/desktop/metal_3d_engine.m
// Native Apple Silicon Metal 3D Depth-Buffered Gallery Renderer + Fresnel Glass + CoreText R8 GPU HUD
// Zero-Rust C/ObjC bridge compiled directly by `tenon build` via `@c_src("metal_3d_engine.m")`.

#import <Cocoa/Cocoa.h>
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>
#import <CoreGraphics/CoreGraphics.h>
#import <CoreText/CoreText.h>
#import <ImageIO/ImageIO.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>
#include <unistd.h>

typedef struct {
    float cx, cy, cz;
    float sx, sy, sz;
    float yaw;
    float r, g, b, a;
    float mat;
} PrismBox12;

typedef struct {
    float cam_x, cam_y, cam_z, pad0;
    float right_x, right_y, right_z, pad1;
    float up_x, up_y, up_z, pad2;
    float fwd_x, fwd_y, fwd_z, pad3;
    float tan_half_fov, aspect, near_z, far_z;
    float time_scale, flash, recoil, pad4;
} SceneUniforms;

typedef struct {
    float x, y, w, h;
    float r, g, b, a;
    float radius, border_w, br, bg;
} HudQuad;

typedef struct {
    float x, y, w, h;
    float u0, v0, u1, v1;
    float r, g, b, a;
} HudGlyph;

typedef struct {
    float width, height, _p0, _p1;
} HudViewport;

#define ATLAS_SIZE 1024
#define MAX_GLYPH_CACHE 2048
#define MAX_HUD_QUADS 256
#define MAX_HUD_GLYPHS 4096
#define MAX_BOXES 4096

typedef struct {
    uint64_t key;
    float u0, v0, u1, v1;
    float w_pt, h_pt, adv_pt;
    uint8_t used;
} GlyphEntry;

static id<MTLDevice> g_dev = nil;
static id<MTLCommandQueue> g_queue = nil;
static id<MTLRenderPipelineState> g_opaque_pso = nil;
static id<MTLRenderPipelineState> g_glass_pso = nil;
static id<MTLRenderPipelineState> g_quad_pso = nil;
static id<MTLRenderPipelineState> g_glyph_pso = nil;
static id<MTLDepthStencilState> g_depth_opaque = nil;
static id<MTLDepthStencilState> g_depth_glass = nil;
static id<MTLDepthStencilState> g_depth_off = nil;
static id<MTLTexture> g_depth_tex = nil;
static id<MTLTexture> g_atlas_tex = nil;

static NSWindow* g_win = nil;
static CAMetalLayer* g_layer = nil;
static int g_w = 1280;
static int g_h = 720;
static float g_scale = 2.0f;
static int g_should_close = 0;
static char g_gpu_name[256] = "Apple Metal GPU";

static GlyphEntry g_cache[MAX_GLYPH_CACHE];
static int g_ax = 1, g_ay = 1, g_arow = 0;
static HudQuad g_hud_quads[MAX_HUD_QUADS];
static int g_hud_quad_count = 0;
static HudGlyph g_hud_glyphs[MAX_HUD_GLYPHS];
static int g_hud_glyph_count = 0;

// Live input state
static uint8_t g_keys[256];
static int64_t g_pending_btns = 0;
static int64_t g_toggle_bot = 0;
static int64_t g_restart_req = 0;
static int64_t g_relic_pick = 0;
static float g_acc_dx = 0.0f;
static float g_acc_dy = 0.0f;
static int g_has_mouse = 0;
static float g_last_mx = 0.0f;
static float g_last_my = 0.0f;

static const char* kPrism3DMSL =
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"\n"
"struct BoxInstance {\n"
"    float cx; float cy; float cz;\n"
"    float sx; float sy; float sz;\n"
"    float yaw;\n"
"    float r; float g; float b; float a;\n"
"    float mat;\n"
"};\n"
"struct SceneUniforms {\n"
"    float4 cam;\n"
"    float4 right_v;\n"
"    float4 up_v;\n"
"    float4 fwd_v;\n"
"    float4 proj; // x=1/tan(fov/2), y=aspect, z=near, w=far\n"
"    float4 fx;   // x=time_scale, y=flash, z=recoil\n"
"};\n"
"struct VS3DOut {\n"
"    float4 pos [[position]];\n"
"    float3 world_pos;\n"
"    float3 normal;\n"
"    float3 local_uv;\n"
"    float4 color;\n"
"    float mat;\n"
"};\n"
"\n"
"vertex VS3DOut box3d_vs(uint vid [[vertex_id]], uint iid [[instance_id]],\n"
"                        device const BoxInstance* boxes [[buffer(0)]],\n"
"                        constant SceneUniforms& u [[buffer(1)]]) {\n"
"    // 6 faces * 6 vertices = 36 vertices of a [-0.5, 0.5]^3 unit cube\n"
"    const float3 positions[36] = {\n"
"        // +Z front\n"
"        float3(-0.5,-0.5, 0.5), float3( 0.5,-0.5, 0.5), float3( 0.5, 0.5, 0.5),\n"
"        float3(-0.5,-0.5, 0.5), float3( 0.5, 0.5, 0.5), float3(-0.5, 0.5, 0.5),\n"
"        // -Z back\n"
"        float3( 0.5,-0.5,-0.5), float3(-0.5,-0.5,-0.5), float3(-0.5, 0.5,-0.5),\n"
"        float3( 0.5,-0.5,-0.5), float3(-0.5, 0.5,-0.5), float3( 0.5, 0.5,-0.5),\n"
"        // +X right\n"
"        float3( 0.5,-0.5, 0.5), float3( 0.5,-0.5,-0.5), float3( 0.5, 0.5,-0.5),\n"
"        float3( 0.5,-0.5, 0.5), float3( 0.5, 0.5,-0.5), float3( 0.5, 0.5, 0.5),\n"
"        // -X left\n"
"        float3(-0.5,-0.5,-0.5), float3(-0.5,-0.5, 0.5), float3(-0.5, 0.5, 0.5),\n"
"        float3(-0.5,-0.5,-0.5), float3(-0.5, 0.5, 0.5), float3(-0.5, 0.5,-0.5),\n"
"        // +Y top\n"
"        float3(-0.5, 0.5, 0.5), float3( 0.5, 0.5, 0.5), float3( 0.5, 0.5,-0.5),\n"
"        float3(-0.5, 0.5, 0.5), float3( 0.5, 0.5,-0.5), float3(-0.5, 0.5,-0.5),\n"
"        // -Y bottom\n"
"        float3(-0.5,-0.5,-0.5), float3( 0.5,-0.5,-0.5), float3( 0.5,-0.5, 0.5),\n"
"        float3(-0.5,-0.5,-0.5), float3( 0.5,-0.5, 0.5), float3(-0.5,-0.5, 0.5)\n"
"    };\n"
"    const float3 normals[6] = {\n"
"        float3( 0, 0, 1), float3( 0, 0,-1),\n"
"        float3( 1, 0, 0), float3(-1, 0, 0),\n"
"        float3( 0, 1, 0), float3( 0,-1, 0)\n"
"    };\n"
"    BoxInstance b = boxes[iid];\n"
"    float3 lp = positions[vid];\n"
"    float3 ln = normals[vid / 6];\n"
"    float3 sp = lp * float3(b.sx, b.sy, b.sz);\n"
"    float cy = cos(b.yaw);\n"
"    float sy = sin(b.yaw);\n"
"    float3 wp = float3(b.cx + sp.x * cy - sp.z * sy, b.cy + sp.y, b.cz + sp.x * sy + sp.z * cy);\n"
"    float3 wn = normalize(float3(ln.x * cy - ln.z * sy, ln.y, ln.x * sy + ln.z * cy));\n"
"    float3 d = wp - u.cam.xyz;\n"
"    float vx = dot(d, u.right_v.xyz);\n"
"    float vy = dot(d, u.up_v.xyz);\n"
"    float depth = dot(d, u.fwd_v.xyz);\n"
"    float f_inv = u.proj.x;\n"
"    float aspect = u.proj.y;\n"
"    float near_z = u.proj.z;\n"
"    float far_z = u.proj.w;\n"
"    VS3DOut o;\n"
"    o.pos = float4(vx * (f_inv / aspect), vy * f_inv, (depth - near_z) * (far_z / (far_z - near_z)), depth);\n"
"    o.world_pos = wp;\n"
"    o.normal = wn;\n"
"    o.local_uv = lp + 0.5f;\n"
"    o.color = float4(b.r, b.g, b.b, b.a);\n"
"    o.mat = b.mat;\n"
"    return o;\n"
"}\n"
"\n"
"fragment float4 box3d_fs(VS3DOut in [[stage_in]], constant SceneUniforms& u [[buffer(1)]]) {\n"
"    float3 N = normalize(in.normal);\n"
"    float3 V = normalize(u.cam.xyz - in.world_pos);\n"
"    float3 L1 = normalize(float3(0.42f, 0.86f, 0.32f));\n"
"    float3 L2 = normalize(float3(-0.55f, 0.45f, -0.68f));\n"
"    float ndl1 = max(dot(N, L1), 0.0f);\n"
"    float ndl2 = max(dot(N, L2), 0.0f);\n"
"    float3 H1 = normalize(L1 + V);\n"
"    float ndv = clamp(abs(dot(N, V)), 0.0f, 1.0f);\n"
"    float fresnel = pow(1.0f - ndv, 3.0f);\n"
"    int m = int(in.mat + 0.5f);\n"
"    float3 col = in.color.rgb;\n"
"    float alpha = in.color.a;\n"
"\n"
"    if (m == 4 || m == 5 || m == 6) {\n"
"        // Emissive glowing slow-mo bullet / laser ribbon\n"
"        col = col * (1.28f + 0.45f * fresnel);\n"
"    } else if (m == 2 || m == 8) {\n"
"        // Translucent Fresnel Glass Partition / Shatter Crystal Shard\n"
"        float spec = pow(max(dot(N, H1), 0.0f), 48.0f);\n"
"        float2 edge = abs(in.local_uv.xy - 0.5f);\n"
"        float frame = (max(edge.x, edge.y) > 0.46f) ? 1.0f : 0.0f;\n"
"        col = mix(col * (0.72f + 0.4f * ndl1), float3(0.88f, 0.97f, 1.0f), clamp(fresnel * 0.85f + frame * 0.45f, 0.0f, 1.0f));\n"
"        col += float3(1.0f, 1.0f, 1.0f) * spec * 0.85f;\n"
"        alpha = clamp(alpha + fresnel * 0.42f + frame * 0.25f, 0.24f, 0.92f);\n"
"    } else if (m == 3 || m == 9 || m == 7) {\n"
"        // Faceted Crystalline Crimson Enemy / Gold Boss / Red Shard\n"
"        float spec = pow(max(dot(N, H1), 0.0f), 32.0f);\n"
"        float hemi = 0.34f + 0.20f * N.y;\n"
"        col = col * (hemi + 0.78f * ndl1 + 0.28f * ndl2) + float3(1.0f, 0.85f, 0.82f) * spec * 0.55f + col * fresnel * 0.45f;\n"
"    } else if (m == 1 || m == 10) {\n"
"        // Brushed Dark Obsidian / Weapon Steel\n"
"        float spec = pow(max(dot(N, H1), 0.0f), 40.0f);\n"
"        float hemi = 0.28f + 0.16f * N.y;\n"
"        col = col * (hemi + 0.72f * ndl1 + 0.25f * ndl2) + float3(0.75f, 0.84f, 0.96f) * spec * 0.45f + float3(0.20f, 0.28f, 0.40f) * fresnel * 0.35f;\n"
"    } else {\n"
"        // Architectural Museum Marble + subtle 2m floor grid & wall elevation shading\n"
"        float hemi = 0.52f + 0.16f * N.y;\n"
"        float shade = hemi + 0.46f * ndl1 + 0.16f * ndl2;\n"
"        if (N.y > 0.75f && in.world_pos.y < 0.08f) {\n"
"            float gx = abs(fract(in.world_pos.x * 0.5f) - 0.5f);\n"
"            float gz = abs(fract(in.world_pos.z * 0.5f) - 0.5f);\n"
"            float grid = (gx > 0.482f || gz > 0.482f) ? 1.0f : 0.0f;\n"
"            float checker = ((int(floor(in.world_pos.x * 0.5f)) + int(floor(in.world_pos.z * 0.5f))) & 1) ? 0.975f : 1.0f;\n"
"            col *= checker;\n"
"            col = mix(col, float3(0.72f, 0.77f, 0.84f), grid * 0.55f);\n"
"        } else {\n"
"            float band = smoothstep(0.0f, 0.35f, in.world_pos.y) * 0.10f + 0.90f;\n"
"            col *= band;\n"
"        }\n"
"        col *= shade;\n"
"    }\n"
"\n"
"    // Atmospheric gallery fog + subtle cyan time-freeze tint when slow-motion active\n"
"    float dist = length(in.world_pos - u.cam.xyz);\n"
"    float fog_t = clamp((dist - 10.0f) / 34.0f, 0.0f, 0.52f);\n"
"    float slow_t = clamp((0.35f - u.fx.x) * 2.5f, 0.0f, 1.0f);\n"
"    float3 fog_col = mix(float3(0.89f, 0.92f, 0.96f), float3(0.80f, 0.90f, 0.98f), slow_t);\n"
"    col = mix(col, fog_col, fog_t);\n"
"    // Hit flash tint\n"
"    if (u.fx.y > 0.01f) {\n"
"        col = mix(col, float3(0.98f, 0.16f, 0.20f), u.fx.y * 0.35f);\n"
"    }\n"
"    return float4(clamp(col, 0.0f, 1.0f), alpha);\n"
"}\n"
"\n"
"// 2D SDF HUD Quads\n"
"struct HudQuad {\n"
"    float x; float y; float w; float h;\n"
"    float r; float g; float b; float a;\n"
"    float radius; float border_w; float br; float bg;\n"
"};\n"
"struct HudGlyph {\n"
"    float x; float y; float w; float h;\n"
"    float u0; float v0; float u1; float v1;\n"
"    float r; float g; float b; float a;\n"
"};\n"
"struct HudVP { float width; float height; float _p0; float _p1; };\n"
"struct HQOut {\n"
"    float4 pos [[position]];\n"
"    float2 local_px; float2 size_px; float4 color; float radius; float border_w; float2 brg;\n"
"};\n"
"vertex HQOut hud_quad_vs(uint vid [[vertex_id]], uint iid [[instance_id]],\n"
"                         device const HudQuad* quads [[buffer(0)]], constant HudVP& vp [[buffer(1)]]) {\n"
"    const float2 c[6] = { float2(0,0), float2(1,0), float2(0,1), float2(1,0), float2(1,1), float2(0,1) };\n"
"    HudQuad q = quads[iid];\n"
"    float2 uv = c[vid];\n"
"    float2 px = float2(q.x + uv.x * q.w, q.y + uv.y * q.h);\n"
"    HQOut o;\n"
"    o.pos = float4((px.x / vp.width) * 2.0f - 1.0f, 1.0f - (px.y / vp.height) * 2.0f, 0.0f, 1.0f);\n"
"    o.local_px = uv * float2(q.w, q.h);\n"
"    o.size_px = float2(q.w, q.h);\n"
"    o.color = float4(q.r, q.g, q.b, q.a);\n"
"    o.radius = q.radius; o.border_w = q.border_w; o.brg = float2(q.br, q.bg);\n"
"    return o;\n"
"}\n"
"fragment float4 hud_quad_fs(HQOut in [[stage_in]]) {\n"
"    float2 half_s = in.size_px * 0.5f;\n"
"    float r = min(in.radius, min(half_s.x, half_s.y));\n"
"    float2 p = abs(in.local_px - half_s) - (half_s - float2(r));\n"
"    float d = length(max(p, 0.0f)) + min(max(p.x, p.y), 0.0f) - r;\n"
"    float aa = 1.0f - smoothstep(-0.75f, 0.75f, d);\n"
"    if (aa <= 0.001f) discard_fragment();\n"
"    float4 col = in.color;\n"
"    if (in.border_w > 0.01f && d > -in.border_w) {\n"
"        col = float4(in.brg.x, in.brg.y, min(1.0f, in.brg.y + 0.12f), max(col.a, 0.85f));\n"
"    }\n"
"    return float4(col.rgb, col.a * aa);\n"
"}\n"
"struct HGOut { float4 pos [[position]]; float2 uv; float4 color; };\n"
"vertex HGOut hud_glyph_vs(uint vid [[vertex_id]], uint iid [[instance_id]],\n"
"                          device const HudGlyph* gs [[buffer(0)]], constant HudVP& vp [[buffer(1)]]) {\n"
"    const float2 c[6] = { float2(0,0), float2(1,0), float2(0,1), float2(1,0), float2(1,1), float2(0,1) };\n"
"    HudGlyph g = gs[iid];\n"
"    float2 u = c[vid];\n"
"    float2 px = float2(g.x + u.x * g.w, g.y + u.y * g.h);\n"
"    HGOut o;\n"
"    o.pos = float4((px.x / vp.width) * 2.0f - 1.0f, 1.0f - (px.y / vp.height) * 2.0f, 0.0f, 1.0f);\n"
"    o.uv = float2(mix(g.u0, g.u1, u.x), mix(g.v0, g.v1, u.y));\n"
"    o.color = float4(g.r, g.g, g.b, g.a);\n"
"    return o;\n"
"}\n"
"fragment float4 hud_glyph_fs(HGOut in [[stage_in]], texture2d<float> atlas [[texture(0)]]) {\n"
"    constexpr sampler s(mag_filter::linear, min_filter::linear);\n"
"    float a = atlas.sample(s, in.uv).r;\n"
"    if (a <= 0.01f) discard_fragment();\n"
"    return float4(in.color.rgb, in.color.a * a);\n"
"}\n";

@interface Prism3DView : NSView
@end
@implementation Prism3DView
- (BOOL)acceptsFirstResponder { return YES; }
- (BOOL)isFlipped { return YES; }
- (void)keyDown:(NSEvent *)e {
    unsigned short kc = [e keyCode];
    if (kc < 256) g_keys[kc] = 1;
    if (kc == 53) g_should_close = 1; // Esc
    if (kc == 48) g_toggle_bot = 1;   // Tab
    if (kc == 15) g_restart_req = 1;  // R
    if (kc == 14 || kc == 12) g_pending_btns |= 2; // E or Q: throw/catch
    if (kc == 49 || kc == 3) g_pending_btns |= 1;  // Space or F: fire
    if (kc == 56 || kc == 60) g_pending_btns |= 4; // Shift: dash
    if (kc == 18) g_relic_pick = 1;
    if (kc == 19) g_relic_pick = 2;
    if (kc == 20) g_relic_pick = 3;
}
- (void)keyUp:(NSEvent *)e {
    unsigned short kc = [e keyCode];
    if (kc < 256) g_keys[kc] = 0;
}
- (void)mouseDown:(NSEvent *)e { (void)e; g_pending_btns |= 1; }
- (void)rightMouseDown:(NSEvent *)e { (void)e; g_pending_btns |= 2; }
- (void)mouseMoved:(NSEvent *)e {
    NSPoint p = [self convertPoint:[e locationInWindow] fromView:nil];
    if (g_has_mouse) {
        g_acc_dx += (float)(p.x - g_last_mx);
        g_acc_dy += (float)(p.y - g_last_my);
    }
    g_last_mx = (float)p.x;
    g_last_my = (float)p.y;
    g_has_mouse = 1;
}
- (void)mouseDragged:(NSEvent *)e { [self mouseMoved:e]; }
@end

@interface Prism3DDelegate : NSObject <NSWindowDelegate>
@end
@implementation Prism3DDelegate
- (void)windowWillClose:(NSNotification *)n { (void)n; g_should_close = 1; }
@end
static Prism3DDelegate* g_del = nil;

static void ensure_depth_tex(int pw, int ph) {
    if (g_depth_tex != nil && (int)g_depth_tex.width == pw && (int)g_depth_tex.height == ph) return;
    MTLTextureDescriptor* dd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                                                  width:(NSUInteger)pw
                                                                                 height:(NSUInteger)ph
                                                                              mipmapped:NO];
    dd.storageMode = MTLStorageModePrivate;
    dd.usage = MTLTextureUsageRenderTarget;
    g_depth_tex = [g_dev newTextureWithDescriptor:dd];
}

static void init_atlas(void) {
    memset(g_cache, 0, sizeof(g_cache));
    g_ax = 1; g_ay = 1; g_arow = 0;
    MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR8Unorm
                                                                                  width:ATLAS_SIZE
                                                                                 height:ATLAS_SIZE
                                                                              mipmapped:NO];
    td.usage = MTLTextureUsageShaderRead;
    g_atlas_tex = [g_dev newTextureWithDescriptor:td];
    uint8_t* z = (uint8_t*)calloc(ATLAS_SIZE * ATLAS_SIZE, 1);
    if (z) {
        [g_atlas_tex replaceRegion:MTLRegionMake2D(0, 0, ATLAS_SIZE, ATLAS_SIZE)
                       mipmapLevel:0 withBytes:z bytesPerRow:ATLAS_SIZE];
        free(z);
    }
}

static GlyphEntry* get_glyph(uint32_t cp, int font_px, int bold) {
    if (font_px < 10) font_px = 10;
    if (font_px > 64) font_px = 64;
    uint64_t key = ((uint64_t)cp << 16) | ((uint64_t)font_px << 1) | (bold ? 1ULL : 0ULL);
    uint32_t h = (uint32_t)((key * 2654435761ULL) & (MAX_GLYPH_CACHE - 1));
    for (int i = 0; i < MAX_GLYPH_CACHE; i++) {
        uint32_t idx = (h + (uint32_t)i) & (MAX_GLYPH_CACHE - 1);
        if (g_cache[idx].used && g_cache[idx].key == key) return &g_cache[idx];
        if (!g_cache[idx].used) {
            @autoreleasepool {
                unichar u16[2]; int ulen = 0;
                if (cp <= 0xFFFF) { u16[0] = (unichar)cp; ulen = 1; }
                else { uint32_t v = cp - 0x10000; u16[0] = (unichar)(0xD800 + (v >> 10)); u16[1] = (unichar)(0xDC00 + (v & 0x3FF)); ulen = 2; }
                NSString* s = [NSString stringWithCharacters:u16 length:(NSUInteger)ulen];
                NSFont* f = bold ? [NSFont boldSystemFontOfSize:(CGFloat)font_px] : [NSFont systemFontOfSize:(CGFloat)font_px];
                if (!f) f = [NSFont systemFontOfSize:(CGFloat)font_px];
                NSDictionary* attrs = @{ (NSString*)kCTFontAttributeName: f,
                                         (NSString*)kCTForegroundColorFromContextAttributeName: @YES };
                NSAttributedString* as = [[NSAttributedString alloc] initWithString:s attributes:attrs];
                CTLineRef line = CTLineCreateWithAttributedString((__bridge CFAttributedStringRef)as);
                CGFloat asc = 0, desc = 0, lead = 0;
                double adv = CTLineGetTypographicBounds(line, &asc, &desc, &lead);
                float gs = 2.0f;
                int gw = (int)ceil((adv + 4.0) * gs);
                int gh = (int)ceil((asc + desc + 4.0) * gs);
                if (gw < 2) gw = 2;
                if (gh < 2) gh = 2;
                if (gw > 200) gw = 200;
                if (gh > 200) gh = 200;
                if (g_ax + gw + 1 >= ATLAS_SIZE) { g_ax = 1; g_ay += g_arow + 1; g_arow = 0; }
                if (g_ay + gh + 1 >= ATLAS_SIZE) { CFRelease(line); return NULL; }
                uint8_t* r8 = (uint8_t*)calloc((size_t)(gw * gh), 1);
                if (r8) {
                    CGColorSpaceRef cs = CGColorSpaceCreateDeviceGray();
                    CGContextRef ctx = CGBitmapContextCreate(r8, (size_t)gw, (size_t)gh, 8, (size_t)gw, cs, (CGBitmapInfo)kCGImageAlphaNone);
                    CGColorSpaceRelease(cs);
                    if (ctx) {
                        CGContextSetAllowsAntialiasing(ctx, true);
                        CGContextSetShouldAntialias(ctx, true);
                        CGContextSetAllowsFontSmoothing(ctx, false);
                        CGContextScaleCTM(ctx, gs, gs);
                        CGContextSetGrayFillColor(ctx, 1.0, 1.0);
                        CGContextSetTextPosition(ctx, 1.5, desc + 2.0);
                        CTLineDraw(line, ctx);
                        CGContextRelease(ctx);
                    }
                    [g_atlas_tex replaceRegion:MTLRegionMake2D((NSUInteger)g_ax, (NSUInteger)g_ay, (NSUInteger)gw, (NSUInteger)gh)
                                   mipmapLevel:0 withBytes:r8 bytesPerRow:(NSUInteger)gw];
                    free(r8);
                }
                CFRelease(line);
                GlyphEntry* e = &g_cache[idx];
                e->key = key;
                e->u0 = (float)g_ax / (float)ATLAS_SIZE;
                e->v0 = (float)g_ay / (float)ATLAS_SIZE;
                e->u1 = (float)(g_ax + gw) / (float)ATLAS_SIZE;
                e->v1 = (float)(g_ay + gh) / (float)ATLAS_SIZE;
                e->w_pt = (float)gw / gs;
                e->h_pt = (float)gh / gs;
                e->adv_pt = (float)adv;
                e->used = 1;
                g_ax += gw + 1;
                if (gh > g_arow) g_arow = gh;
                return e;
            }
        }
    }
    return NULL;
}

static int init_pipelines(MTLPixelFormat color_fmt) {
    NSError* err = nil;
    id<MTLLibrary> lib = [g_dev newLibraryWithSource:[NSString stringWithUTF8String:kPrism3DMSL] options:nil error:&err];
    if (!lib) { NSLog(@"Prism3D MSL error: %@", err); return 0; }

    MTLRenderPipelineDescriptor* opd = [[MTLRenderPipelineDescriptor alloc] init];
    opd.vertexFunction = [lib newFunctionWithName:@"box3d_vs"];
    opd.fragmentFunction = [lib newFunctionWithName:@"box3d_fs"];
    opd.colorAttachments[0].pixelFormat = color_fmt;
    opd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    g_opaque_pso = [g_dev newRenderPipelineStateWithDescriptor:opd error:&err];
    if (!g_opaque_pso) return 0;

    MTLRenderPipelineDescriptor* gpd = [[MTLRenderPipelineDescriptor alloc] init];
    gpd.vertexFunction = [lib newFunctionWithName:@"box3d_vs"];
    gpd.fragmentFunction = [lib newFunctionWithName:@"box3d_fs"];
    gpd.colorAttachments[0].pixelFormat = color_fmt;
    gpd.colorAttachments[0].blendingEnabled = YES;
    gpd.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
    gpd.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    gpd.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
    gpd.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    gpd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    g_glass_pso = [g_dev newRenderPipelineStateWithDescriptor:gpd error:&err];
    if (!g_glass_pso) return 0;

    MTLRenderPipelineDescriptor* qpd = [[MTLRenderPipelineDescriptor alloc] init];
    qpd.vertexFunction = [lib newFunctionWithName:@"hud_quad_vs"];
    qpd.fragmentFunction = [lib newFunctionWithName:@"hud_quad_fs"];
    qpd.colorAttachments[0].pixelFormat = color_fmt;
    qpd.colorAttachments[0].blendingEnabled = YES;
    qpd.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
    qpd.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    qpd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    g_quad_pso = [g_dev newRenderPipelineStateWithDescriptor:qpd error:&err];
    if (!g_quad_pso) return 0;

    MTLRenderPipelineDescriptor* tpd = [[MTLRenderPipelineDescriptor alloc] init];
    tpd.vertexFunction = [lib newFunctionWithName:@"hud_glyph_vs"];
    tpd.fragmentFunction = [lib newFunctionWithName:@"hud_glyph_fs"];
    tpd.colorAttachments[0].pixelFormat = color_fmt;
    tpd.colorAttachments[0].blendingEnabled = YES;
    tpd.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
    tpd.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    tpd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    g_glyph_pso = [g_dev newRenderPipelineStateWithDescriptor:tpd error:&err];
    if (!g_glyph_pso) return 0;

    MTLDepthStencilDescriptor* d1 = [[MTLDepthStencilDescriptor alloc] init];
    d1.depthCompareFunction = MTLCompareFunctionLess;
    d1.depthWriteEnabled = YES;
    g_depth_opaque = [g_dev newDepthStencilStateWithDescriptor:d1];

    MTLDepthStencilDescriptor* d2 = [[MTLDepthStencilDescriptor alloc] init];
    d2.depthCompareFunction = MTLCompareFunctionLess;
    d2.depthWriteEnabled = NO;
    g_depth_glass = [g_dev newDepthStencilStateWithDescriptor:d2];

    MTLDepthStencilDescriptor* d3 = [[MTLDepthStencilDescriptor alloc] init];
    d3.depthCompareFunction = MTLCompareFunctionAlways;
    d3.depthWriteEnabled = NO;
    g_depth_off = [g_dev newDepthStencilStateWithDescriptor:d3];

    return 1;
}

static void encode_frame(
    id<MTLCommandBuffer> cb,
    id<MTLTexture> color_tex,
    const PrismBox12* all_boxes,
    int box_count,
    double cam_x, double cam_y, double cam_z,
    double yaw, double pitch,
    double time_scale, double flash, double recoil,
    int64_t weapon_id
) {
    int pw = (int)color_tex.width;
    int ph = (int)color_tex.height;
    ensure_depth_tex(pw, ph);

    // Separate opaque vs translucent boxes & append first-person 3D weapon viewmodel!
    static PrismBox12 opaque_buf[MAX_BOXES];
    static PrismBox12 glass_buf[MAX_BOXES];
    int n_op = 0, n_gl = 0;
    for (int i = 0; i < box_count && i < MAX_BOXES - 4; i++) {
        if (all_boxes[i].a < 0.99f) {
            if (n_gl < MAX_BOXES) glass_buf[n_gl++] = all_boxes[i];
        } else {
            if (n_op < MAX_BOXES) opaque_buf[n_op++] = all_boxes[i];
        }
    }

    float cy = cosf((float)yaw), sy = sinf((float)yaw);
    float cp = cosf((float)pitch), sp = sinf((float)pitch);
    float fx = sy * cp, fy = sp, fz = -cy * cp;
    float rx = cy, ry = 0.0f, rz = sy;
    float ux = -sy * sp, uy = cp, uz = cy * sp;

    // 3D First-Person Weapon Viewmodel anchored cleanly to camera right-hand
    if (weapon_id > 0 && n_op + 3 < MAX_BOXES) {
        float kick = (float)recoil * 0.10f;
        float wx = (float)cam_x + rx * 0.30f + ux * (-0.24f + kick * 0.25f) + fx * (0.56f - kick);
        float wy = (float)cam_y + ry * 0.30f + uy * (-0.24f + kick * 0.25f) + fy * (0.56f - kick);
        float wz = (float)cam_z + rz * 0.30f + uz * (-0.24f + kick * 0.25f) + fz * (0.56f - kick);
        PrismBox12 vm;
        vm.cx = wx; vm.cy = wy; vm.cz = wz;
        vm.yaw = (float)yaw;
        if (weapon_id == 3) { // Katana blade
            vm.sx = 0.032f; vm.sy = 0.04f; vm.sz = 0.68f;
            vm.r = 0.86f; vm.g = 0.93f; vm.b = 1.0f; vm.a = 1.0f; vm.mat = 10.0f;
        } else if (weapon_id == 2) { // Shotgun
            vm.sx = 0.075f; vm.sy = 0.085f; vm.sz = 0.56f;
            vm.r = 0.16f; vm.g = 0.20f; vm.b = 0.27f; vm.a = 1.0f; vm.mat = 10.0f;
        } else if (weapon_id == 4) { // Glass Bottle
            vm.sx = 0.09f; vm.sy = 0.22f; vm.sz = 0.09f;
            vm.r = 0.24f; vm.g = 0.88f; vm.b = 0.96f; vm.a = 0.78f; vm.mat = 2.0f;
        } else { // Sleek Tactical Pistol (slide + glowing cyan sight)
            vm.sx = 0.055f; vm.sy = 0.075f; vm.sz = 0.30f;
            vm.r = 0.14f; vm.g = 0.17f; vm.b = 0.23f; vm.a = 1.0f; vm.mat = 10.0f;
            PrismBox12 sight = vm;
            sight.cx += ux * 0.044f - fx * 0.08f;
            sight.cy += uy * 0.044f - fy * 0.08f;
            sight.cz += uz * 0.044f - fz * 0.08f;
            sight.sx = 0.018f; sight.sy = 0.014f; sight.sz = 0.035f;
            sight.r = 0.18f; sight.g = 0.92f; sight.b = 1.0f; sight.a = 1.0f; sight.mat = 5.0f;
            opaque_buf[n_op++] = sight;
        }
        if (vm.a < 0.99f) glass_buf[n_gl++] = vm;
        else opaque_buf[n_op++] = vm;
    }

    SceneUniforms u;
    memset(&u, 0, sizeof(u));
    u.cam_x = (float)cam_x; u.cam_y = (float)cam_y; u.cam_z = (float)cam_z;
    u.right_x = rx; u.right_y = ry; u.right_z = rz;
    u.up_x = ux; u.up_y = uy; u.up_z = uz;
    u.fwd_x = fx; u.fwd_y = fy; u.fwd_z = fz;
    u.tan_half_fov = 1.0f / tanf(70.0f * 0.5f * 3.14159265f / 180.0f);
    u.aspect = (float)pw / (float)(ph > 0 ? ph : 1);
    u.near_z = 0.08f;
    u.far_z = 85.0f;
    u.time_scale = (float)time_scale;
    u.flash = (float)flash;
    u.recoil = (float)recoil;

    MTLRenderPassDescriptor* rpd = [MTLRenderPassDescriptor renderPassDescriptor];
    rpd.colorAttachments[0].texture = color_tex;
    rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
    rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
    double slow_t = fmax(0.0, fmin(1.0, (0.35 - time_scale) * 2.5));
    rpd.colorAttachments[0].clearColor = MTLClearColorMake(0.89 - 0.08 * slow_t, 0.92 - 0.02 * slow_t, 0.96 + 0.02 * slow_t, 1.0);
    rpd.depthAttachment.texture = g_depth_tex;
    rpd.depthAttachment.loadAction = MTLLoadActionClear;
    rpd.depthAttachment.storeAction = MTLStoreActionDontCare;
    rpd.depthAttachment.clearDepth = 1.0;

    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rpd];
    [enc setViewport:(MTLViewport){0, 0, (double)pw, (double)ph, 0.0, 1.0}];

    // Pass 1: Opaque 3D Architecture, Faceted Crimson Enemies, Bullets, Weapon Viewmodel
    if (n_op > 0) {
        [enc setRenderPipelineState:g_opaque_pso];
        [enc setDepthStencilState:g_depth_opaque];
        id<MTLBuffer> obuf = [g_dev newBufferWithBytes:opaque_buf length:(NSUInteger)(n_op * sizeof(PrismBox12)) options:MTLResourceStorageModeShared];
        [enc setVertexBuffer:obuf offset:0 atIndex:0];
        [enc setVertexBytes:&u length:sizeof(u) atIndex:1];
        [enc setFragmentBytes:&u length:sizeof(u) atIndex:1];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:36 instanceCount:(NSUInteger)n_op];
    }

    // Pass 2: Translucent Fresnel Glass Partitions, Crystal Shards & Lasers
    if (n_gl > 0) {
        [enc setRenderPipelineState:g_glass_pso];
        [enc setDepthStencilState:g_depth_glass];
        id<MTLBuffer> gbuf = [g_dev newBufferWithBytes:glass_buf length:(NSUInteger)(n_gl * sizeof(PrismBox12)) options:MTLResourceStorageModeShared];
        [enc setVertexBuffer:gbuf offset:0 atIndex:0];
        [enc setVertexBytes:&u length:sizeof(u) atIndex:1];
        [enc setFragmentBytes:&u length:sizeof(u) atIndex:1];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:36 instanceCount:(NSUInteger)n_gl];
    }

    // Pass 3: 2D GPU HUD Quads & CoreText R8 Glyph Overlay
    HudViewport vp = { (float)g_w, (float)g_h, 0.0f, 0.0f };
    [enc setDepthStencilState:g_depth_off];
    if (g_hud_quad_count > 0) {
        [enc setRenderPipelineState:g_quad_pso];
        id<MTLBuffer> qbuf = [g_dev newBufferWithBytes:g_hud_quads length:(NSUInteger)(g_hud_quad_count * sizeof(HudQuad)) options:MTLResourceStorageModeShared];
        [enc setVertexBuffer:qbuf offset:0 atIndex:0];
        [enc setVertexBytes:&vp length:sizeof(vp) atIndex:1];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6 instanceCount:(NSUInteger)g_hud_quad_count];
    }
    if (g_hud_glyph_count > 0 && g_atlas_tex != nil) {
        [enc setRenderPipelineState:g_glyph_pso];
        id<MTLBuffer> tbuf = [g_dev newBufferWithBytes:g_hud_glyphs length:(NSUInteger)(g_hud_glyph_count * sizeof(HudGlyph)) options:MTLResourceStorageModeShared];
        [enc setVertexBuffer:tbuf offset:0 atIndex:0];
        [enc setVertexBytes:&vp length:sizeof(vp) atIndex:1];
        [enc setFragmentTexture:g_atlas_tex atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6 instanceCount:(NSUInteger)g_hud_glyph_count];
    }
    [enc endEncoding];
}

// =========================================================================
// Public C ABI for Tenon `desktop_main.tn`
// =========================================================================

int64_t p3d_open(int64_t title_cstr, int64_t width, int64_t height, int64_t headless) {
    @autoreleasepool {
        g_dev = MTLCreateSystemDefaultDevice();
        if (!g_dev) return 0;
        g_queue = [g_dev newCommandQueue];
        if (!g_queue) return 0;
        const char* nm = [[g_dev name] UTF8String];
        if (nm) { strncpy(g_gpu_name, nm, sizeof(g_gpu_name) - 1); g_gpu_name[sizeof(g_gpu_name) - 1] = 0; }
        g_w = (int)width; g_h = (int)height;
        g_scale = headless ? 1.0f : 2.0f;
        g_should_close = 0;
        memset(g_keys, 0, sizeof(g_keys));

        if (!headless) {
            [NSApplication sharedApplication];
            [NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];
            [NSApp finishLaunching];
            NSRect rect = NSMakeRect(0, 0, (CGFloat)width, (CGFloat)height);
            NSWindowStyleMask mask = NSWindowStyleMaskTitled | NSWindowStyleMaskClosable | NSWindowStyleMaskMiniaturizable | NSWindowStyleMaskResizable;
            g_win = [[NSWindow alloc] initWithContentRect:rect styleMask:mask backing:NSBackingStoreBuffered defer:NO];
            NSString* t = title_cstr ? [NSString stringWithUTF8String:(const char*)(uintptr_t)title_cstr] : @"Prism Tempo 3D";
            [g_win setTitle:t];
            [g_win setAcceptsMouseMovedEvents:YES];
            [g_win center];
            g_del = [[Prism3DDelegate alloc] init];
            [g_win setDelegate:g_del];
            Prism3DView* v = [[Prism3DView alloc] initWithFrame:rect];
            [v setWantsLayer:YES];
            g_layer = [CAMetalLayer layer];
            g_layer.device = g_dev;
            g_layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
            g_layer.displaySyncEnabled = YES;
            CGFloat b = [g_win backingScaleFactor];
            g_scale = b > 0.5 ? (float)b : 2.0f;
            g_layer.contentsScale = g_scale;
            g_layer.drawableSize = CGSizeMake(width * g_scale, height * g_scale);
            [v setLayer:g_layer];
            [g_win setContentView:v];
            [g_win makeFirstResponder:v];
            [g_win makeKeyAndOrderFront:nil];
            [NSApp activateIgnoringOtherApps:YES];
            if (!init_pipelines(MTLPixelFormatBGRA8Unorm)) return 0;
        } else {
            if (!init_pipelines(MTLPixelFormatRGBA8Unorm)) return 0;
        }
        init_atlas();
        return 1;
    }
}

int64_t p3d_gpu_name(void) { return (int64_t)(uintptr_t)g_gpu_name; }
int64_t p3d_should_close(void) { return (int64_t)g_should_close; }
int64_t p3d_sleep_ms(int64_t ms) { if (ms > 0) usleep((useconds_t)(ms * 1000)); return 1; }

int64_t p3d_poll_events(void) {
    @autoreleasepool {
        if (!g_win) return 0;
        NSEvent* ev = nil;
        while ((ev = [NSApp nextEventMatchingMask:NSEventMaskAny untilDate:nil inMode:NSDefaultRunLoopMode dequeue:YES]) != nil) {
            [NSApp sendEvent:ev];
        }
        return g_should_close ? 0 : 1;
    }
}

int64_t p3d_input_move_x_pct(void) {
    // A=0, D=2, Left=123, Right=124
    int r = (g_keys[2] || g_keys[124]) ? 100 : 0;
    int l = (g_keys[0] || g_keys[123]) ? 100 : 0;
    return (int64_t)(r - l);
}
int64_t p3d_input_move_z_pct(void) {
    // W=13, S=1, Up=126, Down=125
    int f = (g_keys[13] || g_keys[126]) ? 100 : 0;
    int b = (g_keys[1] || g_keys[125]) ? 100 : 0;
    return (int64_t)(f - b);
}
int64_t p3d_consume_dyaw_mrad(void) {
    int64_t v = (int64_t)(g_acc_dx * 4.5f);
    g_acc_dx = 0.0f;
    return v;
}
int64_t p3d_consume_dpitch_mrad(void) {
    int64_t v = (int64_t)(-g_acc_dy * 3.5f);
    g_acc_dy = 0.0f;
    return v;
}
int64_t p3d_consume_buttons(void) {
    int64_t b = g_pending_btns;
    g_pending_btns = 0;
    return b;
}
int64_t p3d_consume_toggle_bot(void) { int64_t v = g_toggle_bot; g_toggle_bot = 0; return v; }
int64_t p3d_consume_restart(void) { int64_t v = g_restart_req; g_restart_req = 0; return v; }
int64_t p3d_consume_relic(void) { int64_t v = g_relic_pick; g_relic_pick = 0; return v; }

int64_t p3d_hud_begin(void) {
    g_hud_quad_count = 0;
    g_hud_glyph_count = 0;
    return 1;
}

int64_t p3d_hud_rect(
    int64_t x, int64_t y, int64_t w, int64_t h,
    int64_t r, int64_t g, int64_t b, int64_t a,
    int64_t rad, int64_t bw
) {
    if (g_hud_quad_count >= MAX_HUD_QUADS) return 0;
    HudQuad* q = &g_hud_quads[g_hud_quad_count++];
    q->x = (float)x; q->y = (float)y; q->w = (float)w; q->h = (float)h;
    q->r = (float)r / 255.0f; q->g = (float)g / 255.0f; q->b = (float)b / 255.0f; q->a = (float)a / 255.0f;
    q->radius = (float)rad; q->border_w = (float)bw;
    q->br = 0.65f; q->bg = 0.85f;
    return 1;
}

int64_t p3d_hud_text(int64_t cstr, int64_t x, int64_t y, int64_t px, int64_t bold, int64_t r, int64_t g, int64_t b) {
    if (!cstr || !g_atlas_tex) return 0;
    const uint8_t* p = (const uint8_t*)(uintptr_t)cstr;
    float cx = (float)x;
    while (*p && g_hud_glyph_count < MAX_HUD_GLYPHS) {
        uint32_t cp = 0;
        if ((*p & 0x80) == 0) { cp = *p++; }
        else if ((*p & 0xE0) == 0xC0 && p[1]) { cp = ((uint32_t)(p[0] & 0x1F) << 6) | (p[1] & 0x3F); p += 2; }
        else if ((*p & 0xF0) == 0xE0 && p[1] && p[2]) { cp = ((uint32_t)(p[0] & 0x0F) << 12) | ((uint32_t)(p[1] & 0x3F) << 6) | (p[2] & 0x3F); p += 3; }
        else if ((*p & 0xF8) == 0xF0 && p[1] && p[2] && p[3]) { cp = ((uint32_t)(p[0] & 0x07) << 18) | ((uint32_t)(p[1] & 0x3F) << 12) | ((uint32_t)(p[2] & 0x3F) << 6) | (p[3] & 0x3F); p += 4; }
        else { p++; continue; }
        GlyphEntry* ge = get_glyph(cp, (int)px, (int)bold);
        if (ge) {
            if (cp != ' ') {
                HudGlyph* hg = &g_hud_glyphs[g_hud_glyph_count++];
                hg->x = cx; hg->y = (float)y; hg->w = ge->w_pt; hg->h = ge->h_pt;
                hg->u0 = ge->u0; hg->v0 = ge->v0; hg->u1 = ge->u1; hg->v1 = ge->v1;
                hg->r = (float)r / 255.0f; hg->g = (float)g / 255.0f; hg->b = (float)b / 255.0f; hg->a = 1.0f;
            }
            cx += ge->adv_pt;
        }
    }
    return 1;
}

int64_t p3d_present(
    int64_t boxes_ptr, int64_t box_count,
    double cam_x, double cam_y, double cam_z,
    double yaw, double pitch,
    double time_scale, double flash, double recoil,
    int64_t weapon_id
) {
    @autoreleasepool {
        if (!g_layer || !g_queue) return 0;
        id<CAMetalDrawable> dr = [g_layer nextDrawable];
        if (!dr) return 0;
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        encode_frame(cb, dr.texture, (const PrismBox12*)(uintptr_t)boxes_ptr, (int)box_count,
                     cam_x, cam_y, cam_z, yaw, pitch, time_scale, flash, recoil, weapon_id);
        [cb presentDrawable:dr];
        [cb commit];
        return 1;
    }
}

int64_t p3d_save_png(
    int64_t boxes_ptr, int64_t box_count,
    double cam_x, double cam_y, double cam_z,
    double yaw, double pitch,
    double time_scale, double flash, double recoil,
    int64_t weapon_id,
    int64_t path_cstr
) {
    @autoreleasepool {
        if (!g_dev || !g_queue || !path_cstr) return 0;
        int pw = g_w, ph = g_h;
        MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                      width:(NSUInteger)pw
                                                                                     height:(NSUInteger)ph
                                                                                  mipmapped:NO];
        td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        td.storageMode = MTLStorageModeShared;
        id<MTLTexture> tex = [g_dev newTextureWithDescriptor:td];
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        encode_frame(cb, tex, (const PrismBox12*)(uintptr_t)boxes_ptr, (int)box_count,
                     cam_x, cam_y, cam_z, yaw, pitch, time_scale, flash, recoil, weapon_id);
        [cb commit];
        [cb waitUntilCompleted];

        size_t bpr = (size_t)pw * 4;
        uint8_t* rgba = (uint8_t*)malloc(bpr * (size_t)ph);
        if (!rgba) return 0;
        [tex getBytes:rgba bytesPerRow:bpr fromRegion:MTLRegionMake2D(0, 0, (NSUInteger)pw, (NSUInteger)ph) mipmapLevel:0];

        CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
        CGDataProviderRef prov = CGDataProviderCreateWithData(NULL, rgba, bpr * (size_t)ph, NULL);
        CGImageRef img = CGImageCreate((size_t)pw, (size_t)ph, 8, 32, bpr, cs,
                                       (CGBitmapInfo)(kCGBitmapByteOrderDefault | kCGImageAlphaPremultipliedLast),
                                       prov, NULL, false, kCGRenderingIntentDefault);
        NSString* path = [NSString stringWithUTF8String:(const char*)(uintptr_t)path_cstr];
        NSURL* url = [NSURL fileURLWithPath:path];
        CGImageDestinationRef dst = CGImageDestinationCreateWithURL((__bridge CFURLRef)url, CFSTR("public.png"), 1, NULL);
        int ok = 0;
        if (dst && img) {
            CGImageDestinationAddImage(dst, img, NULL);
            ok = CGImageDestinationFinalize(dst) ? 1 : 0;
        }
        if (dst) CFRelease(dst);
        if (img) CGImageRelease(img);
        CGDataProviderRelease(prov);
        CGColorSpaceRelease(cs);
        free(rgba);
        return ok;
    }
}
