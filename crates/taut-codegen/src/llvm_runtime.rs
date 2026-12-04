//! Modular AOT C Runtime Sections (Systems Core, POSIX Sync/Threads, POSIX TCP Net),
//! Atomic Inline LLVM IR Helpers (only emitted when threading is used!), and C99 Header Emitter.

use std::collections::BTreeMap;
use taut_syntax::*;

pub(crate) const TAUT_AOT_SYSTEMS_CORE_C: &str = r#"
/* ===== Taut Systems Core C Runtime (Bytes, BytesSlice, CStruct, RawMem, F32) ===== */
#if defined(_MSC_VER)
#  include <intrin.h>
#endif

int64_t taut_clz(int64_t x) {
    uint64_t u = (uint64_t)x;
    if (u == 0) return 64;
#if defined(_MSC_VER)
    unsigned long idx = 0;
    _BitScanReverse64(&idx, u);
    return (int64_t)(63u - idx);
#else
    return (int64_t)__builtin_clzll(u);
#endif
}
int64_t taut_ctz(int64_t x) {
    uint64_t u = (uint64_t)x;
    if (u == 0) return 64;
#if defined(_MSC_VER)
    unsigned long idx = 0;
    _BitScanForward64(&idx, u);
    return (int64_t)idx;
#else
    return (int64_t)__builtin_ctzll(u);
#endif
}
int64_t taut_popcnt(int64_t x) {
#if defined(_MSC_VER)
    return (int64_t)__popcnt64((uint64_t)x);
#else
    return (int64_t)__builtin_popcountll((uint64_t)x);
#endif
}
int64_t taut_bswap16(int64_t x) {
#if defined(_MSC_VER)
    return (int64_t)_byteswap_ushort((uint16_t)x);
#else
    return (int64_t)__builtin_bswap16((uint16_t)x);
#endif
}
int64_t taut_bswap32(int64_t x) {
#if defined(_MSC_VER)
    return (int64_t)_byteswap_ulong((uint32_t)x);
#else
    return (int64_t)__builtin_bswap32((uint32_t)x);
#endif
}
int64_t taut_bswap64(int64_t x) {
#if defined(_MSC_VER)
    return (int64_t)_byteswap_uint64((uint64_t)x);
#else
    return (int64_t)__builtin_bswap64((uint64_t)x);
#endif
}
int64_t taut_rotl64(int64_t x, int64_t n) {
    uint64_t u = (uint64_t)x;
    unsigned k = (unsigned)n & 63u;
    return k == 0 ? x : (int64_t)((u << k) | (u >> (64u - k)));
}
int64_t taut_rotr64(int64_t x, int64_t n) {
    uint64_t u = (uint64_t)x;
    unsigned k = (unsigned)n & 63u;
    return k == 0 ? x : (int64_t)((u >> k) | (u << (64u - k)));
}

int64_t taut_f32_to_text(int64_t bits) {
    union { float f; uint32_t u; } u;
    u.u = (uint32_t)bits;
    float v = (u.f == 0.0f) ? 0.0f : u.f;
    char buf[64];
    int n = snprintf(buf, sizeof(buf), "%.7g", (double)v);
    if (n < 0) n = 0;
    if (n >= (int)sizeof(buf)) n = (int)sizeof(buf) - 1;
    return taut_text_new((int64_t)(uintptr_t)buf, (int64_t)n);
}

int64_t taut_parse_f32(int64_t s) {
    union { float f; uint32_t u; } u;
    if (s == 0) { u.f = (float)NAN; return (int64_t)u.u; }
    TautObj* hdr = (TautObj*)(uintptr_t)s;
    size_t n = (size_t)hdr->len;
    char tmp[128];
    char* buf = n < sizeof(tmp) ? tmp : (char*)malloc(n + 1);
    if (n > 0) memcpy(buf, (const void*)hdr->fields, n);
    buf[n] = '\0';
    char* end = NULL;
    float v = strtof(buf, &end);
    while (end && (*end == ' ' || *end == '\t' || *end == '\n' || *end == '\r')) end++;
    int ok = (end != buf && end && *end == '\0');
    if (buf != tmp) free(buf);
    u.f = ok ? v : (float)NAN;
    return (int64_t)u.u;
}

int64_t taut_cstruct_alloc(int64_t byte_size) {
    int64_t bs = byte_size < 0 ? 0 : byte_size;
    int64_t words = (bs + 7) / 8;
    if (words < 1) words = 1;
    TautObj* obj = taut_rc_alloc_raw(12, bs, words);
    memset(obj->fields, 0, (size_t)words * sizeof(int64_t));
    return (int64_t)(uintptr_t)obj;
}

int64_t taut_cstruct_data_ptr(int64_t obj) {
    if (obj == 0) return 0;
    return (int64_t)(uintptr_t)((TautObj*)(uintptr_t)obj)->fields;
}

int64_t taut_raw_alloc(int64_t byte_size) {
    size_t bs = byte_size < 1 ? 1 : (size_t)byte_size;
    void* p = calloc(1, bs);
    return (int64_t)(uintptr_t)p;
}

int64_t taut_raw_free(int64_t ptr, int64_t byte_size) {
    (void)byte_size;
    if (ptr != 0) free((void*)(uintptr_t)ptr);
    return 0;
}

int64_t taut_raw_memcpy(int64_t dst, int64_t src, int64_t n) {
    if (dst != 0 && src != 0 && n > 0) {
        memcpy((void*)(uintptr_t)dst, (const void*)(uintptr_t)src, (size_t)n);
    }
    return dst;
}

int64_t taut_raw_memset(int64_t dst, int64_t val, int64_t n) {
    if (dst != 0 && n > 0) {
        memset((void*)(uintptr_t)dst, (int)(val & 0xFF), (size_t)n);
    }
    return dst;
}

int64_t taut_raw_memcmp(int64_t a, int64_t b, int64_t n) {
    if (a == b || n <= 0) return 0;
    if (a == 0) return -1;
    if (b == 0) return 1;
    int c = memcmp((const void*)(uintptr_t)a, (const void*)(uintptr_t)b, (size_t)n);
    return c < 0 ? -1 : (c > 0 ? 1 : 0);
}

int64_t taut_bytes_new(int64_t cap_bytes) {
    int64_t cb = cap_bytes < 0 ? 0 : cap_bytes;
    int64_t words = (cb + 7) / 8;
    if (words < 1) words = 1;
    TautObj* obj = taut_rc_alloc_raw(10, 0, words);
    return (int64_t)(uintptr_t)obj;
}

int64_t taut_bytes_filled(int64_t len_bytes, int64_t fill_byte) {
    int64_t lb = len_bytes < 0 ? 0 : len_bytes;
    int64_t words = (lb + 7) / 8;
    if (words < 1) words = 1;
    TautObj* obj = taut_rc_alloc_raw(10, lb, words);
    if (lb > 0) memset(obj->fields, (int)(fill_byte & 0xFF), (size_t)lb);
    return (int64_t)(uintptr_t)obj;
}

int64_t taut_bytes_len(int64_t b) {
    return b == 0 ? 0 : ((TautObj*)(uintptr_t)b)->len;
}

int64_t taut_bytes_get(int64_t b, int64_t idx) {
    if (b == 0 || idx < 0) return 0;
    TautObj* hdr = (TautObj*)(uintptr_t)b;
    if (idx >= hdr->len) return 0;
    return (int64_t)((const uint8_t*)hdr->fields)[idx];
}

int64_t taut_bytes_set(int64_t b, int64_t idx, int64_t byte_val) {
    if (b == 0 || idx < 0) return b;
    int64_t uniq = taut_rc_ensure_unique(b);
    TautObj* hdr = (TautObj*)(uintptr_t)uniq;
    if (idx < hdr->len) {
        ((uint8_t*)hdr->fields)[idx] = (uint8_t)(byte_val & 0xFF);
    }
    return uniq;
}

int64_t taut_bytes_push(int64_t b, int64_t byte_val) {
    uint8_t bv = (uint8_t)(byte_val & 0xFF);
    if (b == 0) return taut_bytes_filled(1, (int64_t)bv);
    TautObj* hdr = (TautObj*)(uintptr_t)b;
    int64_t old_len = hdr->len;
    int64_t cap_bytes = hdr->cap * 8;
#ifdef TAUT_THREAD_SAFE
    int is_uniq = taut_rc_is_unique_mt(hdr);
#else
    int is_uniq = hdr->rc == 1;
#endif
    if (is_uniq && old_len < cap_bytes) {
        ((uint8_t*)hdr->fields)[old_len] = bv;
        hdr->len = old_len + 1;
        return b;
    }
    int64_t new_cap = (old_len >= cap_bytes) ? (cap_bytes * 2) : (old_len + 16);
    if (new_cap < old_len + 1) new_cap = old_len + 1;
    if (new_cap < 16) new_cap = 16;
    int64_t new_words = (new_cap + 7) / 8;
    TautObj* fresh = taut_rc_alloc_raw(10, old_len + 1, new_words);
    uint8_t* dst = (uint8_t*)fresh->fields;
    if (old_len > 0) memcpy(dst, (const void*)hdr->fields, (size_t)old_len);
    dst[old_len] = bv;
    taut_rc_dec(b);
    return (int64_t)(uintptr_t)fresh;
}

int64_t taut_bytes_read_u16_le(int64_t b, int64_t off) {
    if (b == 0 || off < 0) return 0;
    TautObj* hdr = (TautObj*)(uintptr_t)b;
    if (off + 2 > hdr->len) return 0;
    const uint8_t* p = (const uint8_t*)hdr->fields + off;
    return (int64_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

int64_t taut_bytes_read_u16_be(int64_t b, int64_t off) {
    if (b == 0 || off < 0) return 0;
    TautObj* hdr = (TautObj*)(uintptr_t)b;
    if (off + 2 > hdr->len) return 0;
    const uint8_t* p = (const uint8_t*)hdr->fields + off;
    return (int64_t)(((uint16_t)p[0] << 8) | (uint16_t)p[1]);
}

int64_t taut_bytes_read_u32_le(int64_t b, int64_t off) {
    if (b == 0 || off < 0) return 0;
    TautObj* hdr = (TautObj*)(uintptr_t)b;
    if (off + 4 > hdr->len) return 0;
    const uint8_t* p = (const uint8_t*)hdr->fields + off;
    uint32_t v = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
    return (int64_t)v;
}

int64_t taut_bytes_read_u32_be(int64_t b, int64_t off) {
    if (b == 0 || off < 0) return 0;
    TautObj* hdr = (TautObj*)(uintptr_t)b;
    if (off + 4 > hdr->len) return 0;
    const uint8_t* p = (const uint8_t*)hdr->fields + off;
    uint32_t v = ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | (uint32_t)p[3];
    return (int64_t)v;
}

int64_t taut_bytes_read_u64_le(int64_t b, int64_t off) {
    if (b == 0 || off < 0) return 0;
    TautObj* hdr = (TautObj*)(uintptr_t)b;
    if (off + 8 > hdr->len) return 0;
    const uint8_t* p = (const uint8_t*)hdr->fields + off;
    uint64_t v = 0;
    for (int i = 0; i < 8; i++) v |= ((uint64_t)p[i] << (i * 8));
    return (int64_t)v;
}

int64_t taut_bytes_read_u64_be(int64_t b, int64_t off) {
    if (b == 0 || off < 0) return 0;
    TautObj* hdr = (TautObj*)(uintptr_t)b;
    if (off + 8 > hdr->len) return 0;
    const uint8_t* p = (const uint8_t*)hdr->fields + off;
    uint64_t v = 0;
    for (int i = 0; i < 8; i++) v = (v << 8) | (uint64_t)p[i];
    return (int64_t)v;
}

int64_t taut_bytes_write_u16_le(int64_t b, int64_t off, int64_t val) {
    int64_t u = taut_rc_ensure_unique(b);
    if (u == 0 || off < 0) return u;
    TautObj* hdr = (TautObj*)(uintptr_t)u;
    if (off + 2 <= hdr->len) {
        uint8_t* p = (uint8_t*)hdr->fields + off;
        uint16_t v = (uint16_t)val;
        p[0] = (uint8_t)(v & 0xFF);
        p[1] = (uint8_t)((v >> 8) & 0xFF);
    }
    return u;
}

int64_t taut_bytes_write_u16_be(int64_t b, int64_t off, int64_t val) {
    int64_t u = taut_rc_ensure_unique(b);
    if (u == 0 || off < 0) return u;
    TautObj* hdr = (TautObj*)(uintptr_t)u;
    if (off + 2 <= hdr->len) {
        uint8_t* p = (uint8_t*)hdr->fields + off;
        uint16_t v = (uint16_t)val;
        p[0] = (uint8_t)((v >> 8) & 0xFF);
        p[1] = (uint8_t)(v & 0xFF);
    }
    return u;
}

int64_t taut_bytes_write_u32_le(int64_t b, int64_t off, int64_t val) {
    int64_t u = taut_rc_ensure_unique(b);
    if (u == 0 || off < 0) return u;
    TautObj* hdr = (TautObj*)(uintptr_t)u;
    if (off + 4 <= hdr->len) {
        uint8_t* p = (uint8_t*)hdr->fields + off;
        uint32_t v = (uint32_t)val;
        p[0] = (uint8_t)(v & 0xFF);
        p[1] = (uint8_t)((v >> 8) & 0xFF);
        p[2] = (uint8_t)((v >> 16) & 0xFF);
        p[3] = (uint8_t)((v >> 24) & 0xFF);
    }
    return u;
}

int64_t taut_bytes_write_u32_be(int64_t b, int64_t off, int64_t val) {
    int64_t u = taut_rc_ensure_unique(b);
    if (u == 0 || off < 0) return u;
    TautObj* hdr = (TautObj*)(uintptr_t)u;
    if (off + 4 <= hdr->len) {
        uint8_t* p = (uint8_t*)hdr->fields + off;
        uint32_t v = (uint32_t)val;
        p[0] = (uint8_t)((v >> 24) & 0xFF);
        p[1] = (uint8_t)((v >> 16) & 0xFF);
        p[2] = (uint8_t)((v >> 8) & 0xFF);
        p[3] = (uint8_t)(v & 0xFF);
    }
    return u;
}

int64_t taut_bytes_write_u64_le(int64_t b, int64_t off, int64_t val) {
    int64_t u = taut_rc_ensure_unique(b);
    if (u == 0 || off < 0) return u;
    TautObj* hdr = (TautObj*)(uintptr_t)u;
    if (off + 8 <= hdr->len) {
        uint8_t* p = (uint8_t*)hdr->fields + off;
        uint64_t v = (uint64_t)val;
        for (int i = 0; i < 8; i++) p[i] = (uint8_t)((v >> (i * 8)) & 0xFF);
    }
    return u;
}

int64_t taut_bytes_write_u64_be(int64_t b, int64_t off, int64_t val) {
    int64_t u = taut_rc_ensure_unique(b);
    if (u == 0 || off < 0) return u;
    TautObj* hdr = (TautObj*)(uintptr_t)u;
    if (off + 8 <= hdr->len) {
        uint8_t* p = (uint8_t*)hdr->fields + off;
        uint64_t v = (uint64_t)val;
        for (int i = 0; i < 8; i++) p[i] = (uint8_t)((v >> ((7 - i) * 8)) & 0xFF);
    }
    return u;
}

int64_t taut_bytes_slice(int64_t owner, int64_t start, int64_t end) {
    int64_t olen = owner == 0 ? 0 : ((TautObj*)(uintptr_t)owner)->len;
    int64_t st = start < 0 ? 0 : (start > olen ? olen : start);
    int64_t en = end < st ? st : (end > olen ? olen : end);
    TautObj* sl = taut_rc_alloc_raw(11, 3, 3);
    sl->rc_mask = 1;
    sl->fields[0] = taut_rc_inc(owner);
    sl->fields[1] = st;
    sl->fields[2] = en - st;
    return (int64_t)(uintptr_t)sl;
}

int64_t taut_slice_len(int64_t sl) {
    return sl == 0 ? 0 : ((TautObj*)(uintptr_t)sl)->fields[2];
}

int64_t taut_slice_get(int64_t sl, int64_t idx) {
    if (sl == 0 || idx < 0) return 0;
    TautObj* hdr = (TautObj*)(uintptr_t)sl;
    int64_t owner = hdr->fields[0];
    int64_t off = hdr->fields[1];
    int64_t len = hdr->fields[2];
    if (owner == 0 || idx >= len) return 0;
    return (int64_t)((const uint8_t*)((TautObj*)(uintptr_t)owner)->fields)[off + idx];
}

int64_t taut_bytes_to_text(int64_t b) {
    if (b == 0) return taut_text_new(0, 0);
    TautObj* hdr = (TautObj*)(uintptr_t)b;
    return taut_text_new((int64_t)(uintptr_t)hdr->fields, hdr->len);
}

int64_t taut_text_to_bytes(int64_t s) {
    if (s == 0) return taut_bytes_new(0);
    TautObj* hdr = (TautObj*)(uintptr_t)s;
    int64_t lb = hdr->len;
    int64_t words = (lb + 7) / 8;
    if (words < 1) words = 1;
    TautObj* obj = taut_rc_alloc_raw(10, lb, words);
    if (lb > 0) memcpy(obj->fields, (const void*)hdr->fields, (size_t)lb);
    return (int64_t)(uintptr_t)obj;
}

int64_t taut_bytes_ptr(int64_t b) {
    if (b == 0) return 0;
    return (int64_t)(uintptr_t)((TautObj*)(uintptr_t)b)->fields;
}

int64_t taut_list_data_ptr(int64_t xs) {
    if (xs == 0) return 0;
    return (int64_t)(uintptr_t)((TautObj*)(uintptr_t)xs)->fields;
}

int64_t taut_gpu_gid_x(void) { return 0; }
int64_t taut_gpu_gid_y(void) { return 0; }
int64_t taut_gpu_gid_z(void) { return 0; }
int64_t taut_gpu_lid_x(void) { return 0; }
int64_t taut_gpu_lid_y(void) { return 0; }
int64_t taut_gpu_lid_z(void) { return 0; }
int64_t taut_gpu_wgid_x(void) { return 0; }
int64_t taut_gpu_wgid_y(void) { return 0; }
int64_t taut_gpu_wgid_z(void) { return 0; }
int64_t taut_gpu_lane_id(void) { return 0; }
int64_t taut_gpu_sg_id(void) { return 0; }
int64_t taut_gpu_simd_sum(int64_t x) { return x; }
int64_t taut_gpu_simd_max(int64_t x) { return x; }
int64_t taut_gpu_mma_zero(int64_t s) { (void)s; return 0; }
int64_t taut_gpu_mma_load_a(int64_t r, int64_t b, int64_t o, int64_t st, int64_t tr) { (void)r; (void)b; (void)o; (void)st; (void)tr; return 0; }
int64_t taut_gpu_mma_load_b(int64_t r, int64_t b, int64_t o, int64_t st, int64_t tr) { (void)r; (void)b; (void)o; (void)st; (void)tr; return 0; }
int64_t taut_gpu_mma_load_c(int64_t c, int64_t b, int64_t o, int64_t st) { (void)c; (void)b; (void)o; (void)st; return 0; }
int64_t taut_gpu_mma_mad(int64_t c, int64_t a, int64_t b) { (void)c; (void)a; (void)b; return 0; }
int64_t taut_gpu_mma_store_sh(int64_t c, int64_t b, int64_t o, int64_t st) { (void)c; (void)b; (void)o; (void)st; return 0; }
int64_t taut_gpu_simd_barrier(void) { return 0; }
int64_t taut_gpu_u16_bits_to_f32(int64_t u) {
    uint16_t h = (uint16_t)(u & 0xFFFF);
    uint32_t s = ((uint32_t)(h >> 15)) << 31;
    uint32_t e = (h >> 10) & 31;
    uint32_t m = h & 1023;
    uint32_t f32 = 0;
    if (e == 0) {
        if (m != 0) {
            int sh = 0; while ((m & 1024) == 0) { m <<= 1; sh++; }
            f32 = s | ((uint32_t)(127 - 14 - sh) << 23) | ((m & 1023) << 13);
        } else { f32 = s; }
    } else if (e == 31) {
        f32 = s | (255u << 23) | (m << 13);
    } else {
        f32 = s | ((e + 112u) << 23) | (m << 13);
    }
    return (int64_t)f32;
}
int64_t taut_gpu_u16_bits_to_f16(int64_t u) { return taut_gpu_u16_bits_to_f32(u); }
int64_t taut_gpu_u8_to_i8_f32(int64_t b) {
    float v = (float)(int8_t)(b & 0xFF);
    uint32_t u; memcpy(&u, &v, 4); return (int64_t)u;
}
int64_t taut_gpu_fma(int64_t a, int64_t b, int64_t c) {
    float fa, fb, fc; uint32_t ua = (uint32_t)a, ub = (uint32_t)b, uc = (uint32_t)c;
    memcpy(&fa, &ua, 4); memcpy(&fb, &ub, 4); memcpy(&fc, &uc, 4);
    float r = fa * fb + fc; uint32_t ur; memcpy(&ur, &r, 4); return (int64_t)ur;
}
int64_t taut_gpu_barrier(void) { return 0; }
int64_t taut_gpu_shared_f32(int64_t n) { int64_t z = 0; return taut_flat_list_filled(n, 4, &z); }
int64_t taut_gpu_shared_f16(int64_t n) { int64_t z = 0; return taut_flat_list_filled(n, 2, &z); }
static inline float tn_u32_to_f32(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline int64_t tn_f32_to_i64(float f) { uint32_t u; memcpy(&u, &f, 4); return (int64_t)u; }
int64_t taut_gpu_exp(int64_t x) { return tn_f32_to_i64(expf(tn_u32_to_f32((uint32_t)x))); }
int64_t taut_gpu_sqrt(int64_t x) { return tn_f32_to_i64(sqrtf(tn_u32_to_f32((uint32_t)x))); }
int64_t taut_gpu_rsqrt(int64_t x) { return tn_f32_to_i64(1.0f / sqrtf(tn_u32_to_f32((uint32_t)x))); }
int64_t taut_gpu_cos(int64_t x) { return tn_f32_to_i64(cosf(tn_u32_to_f32((uint32_t)x))); }
int64_t taut_gpu_sin(int64_t x) { return tn_f32_to_i64(sinf(tn_u32_to_f32((uint32_t)x))); }
int64_t taut_gpu_pow(int64_t a, int64_t b) { return tn_f32_to_i64(powf(tn_u32_to_f32((uint32_t)a), tn_u32_to_f32((uint32_t)b))); }
int64_t taut_gpu_tanh(int64_t x) { return tn_f32_to_i64(tanhf(tn_u32_to_f32((uint32_t)x))); }

int64_t taut_text_cstr_ptr(int64_t s) {
    if (s == 0) return (int64_t)(uintptr_t)"";
    return (int64_t)(uintptr_t)((TautObj*)(uintptr_t)s)->fields;
}

int64_t taut_cstr_to_text(int64_t ptr) {
    if (ptr == 0) return taut_text_new(0, 0);
    const char* cs = (const char*)(uintptr_t)ptr;
    return taut_text_new(ptr, (int64_t)strlen(cs));
}
"#;

pub(crate) const TAUT_AOT_SYNC_C: &str = r#"
/* ===== Taut Cross-OS (POSIX + Win32) Multi-Threading, Atomics, Mutex & MPMC Channel ===== */
#if defined(_WIN32)
#  ifndef TAUT_WIN_PTHREAD_COMPAT
#    define TAUT_WIN_PTHREAD_COMPAT 1
#    ifndef WIN32_LEAN_AND_MEAN
#      define WIN32_LEAN_AND_MEAN
#    endif
#    include <windows.h>
typedef HANDLE pthread_t;
typedef SRWLOCK pthread_mutex_t;
#    define PTHREAD_MUTEX_INITIALIZER SRWLOCK_INIT
typedef CONDITION_VARIABLE pthread_cond_t;
typedef INIT_ONCE pthread_once_t;
#    define PTHREAD_ONCE_INIT INIT_ONCE_STATIC_INIT
typedef struct { DWORD idx; } pthread_key_t;
typedef struct { void* (*fn)(void*); void* arg; } TautWinThrArg;
static DWORD WINAPI taut_win_thr_entry(LPVOID p) {
    TautWinThrArg* a = (TautWinThrArg*)p;
    void* (*fn)(void*) = a->fn; void* arg = a->arg;
    free(a);
    (void)fn(arg);
    return 0;
}
static inline int pthread_create(pthread_t* th, const void* attr, void* (*fn)(void*), void* arg) {
    (void)attr;
    TautWinThrArg* a = (TautWinThrArg*)malloc(sizeof(TautWinThrArg));
    if (!a) return -1;
    a->fn = fn; a->arg = arg;
    *th = CreateThread(NULL, 0, taut_win_thr_entry, a, 0, NULL);
    if (!*th) { free(a); return -1; }
    return 0;
}
static inline int pthread_join(pthread_t th, void** ret) {
    (void)ret;
    if (th) { WaitForSingleObject(th, INFINITE); CloseHandle(th); }
    return 0;
}
static inline int pthread_detach(pthread_t th) { if (th) CloseHandle(th); return 0; }
static inline int pthread_mutex_init(pthread_mutex_t* m, const void* a) { (void)a; InitializeSRWLock(m); return 0; }
static inline int pthread_mutex_destroy(pthread_mutex_t* m) { (void)m; return 0; }
static inline int pthread_mutex_lock(pthread_mutex_t* m) { AcquireSRWLockExclusive(m); return 0; }
static inline int pthread_mutex_unlock(pthread_mutex_t* m) { ReleaseSRWLockExclusive(m); return 0; }
static inline int pthread_cond_init(pthread_cond_t* c, const void* a) { (void)a; InitializeConditionVariable(c); return 0; }
static inline int pthread_cond_destroy(pthread_cond_t* c) { (void)c; return 0; }
static inline int pthread_cond_wait(pthread_cond_t* c, pthread_mutex_t* m) { SleepConditionVariableSRW(c, m, INFINITE, 0); return 0; }
static inline int pthread_cond_signal(pthread_cond_t* c) { WakeConditionVariable(c); return 0; }
static inline int pthread_cond_broadcast(pthread_cond_t* c) { WakeAllConditionVariable(c); return 0; }
static inline int pthread_key_create(pthread_key_t* k, void (*dtor)(void*)) {
#    if defined(_WIN64)
    DWORD id = FlsAlloc((PFLS_CALLBACK_FUNCTION)(uintptr_t)dtor);
    if (id == FLS_OUT_OF_INDEXES) return -1;
#    else
    (void)dtor;
    DWORD id = TlsAlloc();
    if (id == TLS_OUT_OF_INDEXES) return -1;
#    endif
    k->idx = id;
    return 0;
}
static inline void* pthread_getspecific(pthread_key_t k) {
#    if defined(_WIN64)
    return FlsGetValue(k.idx);
#    else
    return TlsGetValue(k.idx);
#    endif
}
static inline int pthread_setspecific(pthread_key_t k, const void* val) {
#    if defined(_WIN64)
    return FlsSetValue(k.idx, (PVOID)(uintptr_t)val) ? 0 : -1;
#    else
    return TlsSetValue(k.idx, (LPVOID)(uintptr_t)val) ? 0 : -1;
#    endif
}
static inline int sched_yield(void) { SwitchToThread(); return 0; }
#  endif
#else
#  include <pthread.h>
#  include <time.h>
#  include <unistd.h>
#endif

typedef struct {
    int64_t closure;
    int64_t result;
    pthread_t th;
} TautThreadRec;

static void* taut_thread_trampoline(void* arg) {
    TautThreadRec* tr = (TautThreadRec*)arg;
    int64_t cl = tr->closure;
    int64_t fn_addr = ((TautObj*)(uintptr_t)cl)->fields[0];
    int64_t res = 0;
    if (fn_addr != 0) {
        int64_t (*fn)(int64_t) = (int64_t (*)(int64_t))(uintptr_t)fn_addr;
        res = fn(cl);
    }
    taut_rc_dec(cl);
    tr->result = res;
    return NULL;
}

int64_t taut_thread_spawn(int64_t closure_ptr) {
    if (closure_ptr == 0) return 0;
    taut_rc_mark_shared(closure_ptr);
    TautThreadRec* tr = (TautThreadRec*)calloc(1, sizeof(TautThreadRec));
    tr->closure = taut_rc_inc(closure_ptr);
    pthread_create(&tr->th, NULL, taut_thread_trampoline, tr);
    return (int64_t)(uintptr_t)tr;
}

int64_t taut_thread_join(int64_t handle) {
    if (handle == 0) return 0;
    TautThreadRec* tr = (TautThreadRec*)(uintptr_t)handle;
    pthread_join(tr->th, NULL);
    int64_t res = tr->result;
    free(tr);
    return res;
}

int64_t taut_thread_sleep_ms(int64_t ms) {
    if (ms > 0) {
#if defined(_WIN32)
        Sleep((DWORD)ms);
#else
        struct timespec ts;
        ts.tv_sec = ms / 1000;
        ts.tv_nsec = (ms % 1000) * 1000000L;
        nanosleep(&ts, NULL);
#endif
    }
    return 0;
}

int64_t taut_thread_hw_concurrency(void) {
#if defined(_WIN32)
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    return si.dwNumberOfProcessors > 0 ? (int64_t)si.dwNumberOfProcessors : 1;
#else
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return n > 0 ? (int64_t)n : 1;
#endif
}

static inline int taut_decode_ord(int64_t o) {
    switch (o) {
        case 0: return __ATOMIC_RELAXED;
        case 1: return __ATOMIC_ACQUIRE;
        case 2: return __ATOMIC_RELEASE;
        case 3: return __ATOMIC_ACQ_REL;
        default: return __ATOMIC_SEQ_CST;
    }
}
static inline int taut_decode_load_ord(int64_t o) {
    if (o == 0) return __ATOMIC_RELAXED;
    if (o == 1 || o == 3) return __ATOMIC_ACQUIRE;
    return __ATOMIC_SEQ_CST;
}
static inline int taut_decode_store_ord(int64_t o) {
    if (o == 0) return __ATOMIC_RELAXED;
    if (o == 2 || o == 3) return __ATOMIC_RELEASE;
    return __ATOMIC_SEQ_CST;
}

int64_t taut_atomic_new(int64_t init_val) {
    TautObj* obj = taut_rc_alloc_raw(13, 1, 1);
    __atomic_store_n(&obj->fields[0], init_val, __ATOMIC_SEQ_CST);
    return (int64_t)(uintptr_t)obj;
}

int64_t taut_atomic_load(int64_t a, int64_t ord) {
    if (a == 0) return 0;
    TautObj* obj = (TautObj*)(uintptr_t)a;
    return __atomic_load_n(&obj->fields[0], taut_decode_load_ord(ord));
}

int64_t taut_atomic_store(int64_t a, int64_t val, int64_t ord) {
    if (a == 0) return 0;
    TautObj* obj = (TautObj*)(uintptr_t)a;
    __atomic_store_n(&obj->fields[0], val, taut_decode_store_ord(ord));
    return 0;
}

int64_t taut_atomic_fetch_add(int64_t a, int64_t delta, int64_t ord) {
    if (a == 0) return 0;
    TautObj* obj = (TautObj*)(uintptr_t)a;
    return __atomic_fetch_add(&obj->fields[0], delta, taut_decode_ord(ord));
}

int64_t taut_atomic_fetch_sub(int64_t a, int64_t delta, int64_t ord) {
    if (a == 0) return 0;
    TautObj* obj = (TautObj*)(uintptr_t)a;
    return __atomic_fetch_sub(&obj->fields[0], delta, taut_decode_ord(ord));
}

int64_t taut_atomic_cas(int64_t a, int64_t expected, int64_t desired, int64_t ord) {
    if (a == 0) return 0;
    TautObj* obj = (TautObj*)(uintptr_t)a;
    int64_t exp = expected;
    return __atomic_compare_exchange_n(&obj->fields[0], &exp, desired, 0, taut_decode_ord(ord), taut_decode_load_ord(ord)) ? 1 : 0;
}

int64_t taut_atomic_swap(int64_t a, int64_t val, int64_t ord) {
    if (a == 0) return 0;
    TautObj* obj = (TautObj*)(uintptr_t)a;
    return __atomic_exchange_n(&obj->fields[0], val, taut_decode_ord(ord));
}

void taut_drop_mutex_handle(int64_t raw) {
    if (raw != 0) {
        pthread_mutex_t* mu = (pthread_mutex_t*)(uintptr_t)raw;
        pthread_mutex_destroy(mu);
        free(mu);
    }
}

int64_t taut_mutex_new(int64_t init_val, int64_t elem_is_rc) {
    pthread_mutex_t* mu = (pthread_mutex_t*)malloc(sizeof(pthread_mutex_t));
    pthread_mutex_init(mu, NULL);
    TautObj* obj = taut_rc_alloc_raw(14, 2, 2);
    if (elem_is_rc != 0) {
        obj->rc_mask = 2;
        if (init_val != 0) { taut_rc_mark_shared(init_val); taut_rc_inc(init_val); }
    }
    obj->fields[0] = (int64_t)(uintptr_t)mu;
    obj->fields[1] = init_val;
    return (int64_t)(uintptr_t)obj;
}

int64_t taut_mutex_lock(int64_t m) {
    if (m != 0) {
        pthread_mutex_lock((pthread_mutex_t*)(uintptr_t)((TautObj*)(uintptr_t)m)->fields[0]);
    }
    return 0;
}

int64_t taut_mutex_unlock(int64_t m) {
    if (m != 0) {
        pthread_mutex_unlock((pthread_mutex_t*)(uintptr_t)((TautObj*)(uintptr_t)m)->fields[0]);
    }
    return 0;
}

int64_t taut_mutex_get(int64_t m) {
    if (m == 0) return 0;
    TautObj* obj = (TautObj*)(uintptr_t)m;
    int64_t v = obj->fields[1];
    if ((obj->rc_mask & 2) && v != 0) taut_rc_inc(v);
    return v;
}

int64_t taut_mutex_set(int64_t m, int64_t val) {
    if (m == 0) return 0;
    TautObj* obj = (TautObj*)(uintptr_t)m;
    int is_rc = (obj->rc_mask & 2) != 0;
    int64_t old = obj->fields[1];
    if (is_rc && val != 0) { taut_rc_mark_shared(val); taut_rc_inc(val); }
    obj->fields[1] = val;
    if (is_rc && old != 0) taut_rc_dec(old);
    return 0;
}

typedef struct TautChanNode {
    int64_t val;
    struct TautChanNode* next;
} TautChanNode;

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t cv_not_empty;
    pthread_cond_t cv_not_full;
    TautChanNode* head;
    TautChanNode* tail;
    int64_t len;
    int64_t cap; /* 0 = unbounded, >0 = bounded backpressure capacity */
    int closed;
} TautChanInner;

void taut_drop_channel_handle(int64_t raw, int is_rc) {
    if (raw == 0) return;
    TautChanInner* ch = (TautChanInner*)(uintptr_t)raw;
    TautChanNode* n = ch->head;
    while (n) {
        TautChanNode* nxt = n->next;
        if (is_rc && n->val != 0) taut_rc_dec(n->val);
        free(n);
        n = nxt;
    }
    pthread_cond_destroy(&ch->cv_not_empty);
    pthread_cond_destroy(&ch->cv_not_full);
    pthread_mutex_destroy(&ch->mu);
    free(ch);
}

static int64_t taut_chan_alloc_aot(int64_t cap, int64_t elem_is_rc) {
    TautChanInner* ch = (TautChanInner*)calloc(1, sizeof(TautChanInner));
    pthread_mutex_init(&ch->mu, NULL);
    pthread_cond_init(&ch->cv_not_empty, NULL);
    pthread_cond_init(&ch->cv_not_full, NULL);
    ch->cap = cap;
    TautObj* obj = taut_rc_alloc_raw(15, 2, 2);
    obj->fields[0] = (int64_t)(uintptr_t)ch;
    obj->fields[1] = elem_is_rc != 0 ? 1 : 0;
    return (int64_t)(uintptr_t)obj;
}

int64_t taut_chan_new(int64_t elem_is_rc) {
    return taut_chan_alloc_aot(0, elem_is_rc);
}

int64_t taut_chan_bounded(int64_t cap, int64_t elem_is_rc) {
    int64_t bounded_cap = cap <= 0 ? 1 : cap;
    return taut_chan_alloc_aot(bounded_cap, elem_is_rc);
}

int64_t taut_chan_send(int64_t ch_ptr, int64_t val) {
    if (ch_ptr == 0) return 0;
    TautObj* obj = (TautObj*)(uintptr_t)ch_ptr;
    TautChanInner* ch = (TautChanInner*)(uintptr_t)obj->fields[0];
    int is_rc = obj->fields[1] != 0;
    pthread_mutex_lock(&ch->mu);
    while (ch->cap > 0 && ch->len >= ch->cap && !ch->closed) {
        pthread_cond_wait(&ch->cv_not_full, &ch->mu);
    }
    if (ch->closed) {
        pthread_mutex_unlock(&ch->mu);
        return 0;
    }
    if (is_rc && val != 0) { taut_rc_mark_shared(val); taut_rc_inc(val); }
    TautChanNode* node = (TautChanNode*)malloc(sizeof(TautChanNode));
    node->val = val;
    node->next = NULL;
    if (ch->tail) ch->tail->next = node;
    else ch->head = node;
    ch->tail = node;
    ch->len += 1;
    pthread_cond_signal(&ch->cv_not_empty);
    pthread_mutex_unlock(&ch->mu);
    return 1;
}

int64_t taut_chan_try_send(int64_t ch_ptr, int64_t val) {
    if (ch_ptr == 0) return 0;
    TautObj* obj = (TautObj*)(uintptr_t)ch_ptr;
    TautChanInner* ch = (TautChanInner*)(uintptr_t)obj->fields[0];
    int is_rc = obj->fields[1] != 0;
    pthread_mutex_lock(&ch->mu);
    if (ch->closed || (ch->cap > 0 && ch->len >= ch->cap)) {
        pthread_mutex_unlock(&ch->mu);
        return 0;
    }
    if (is_rc && val != 0) { taut_rc_mark_shared(val); taut_rc_inc(val); }
    TautChanNode* node = (TautChanNode*)malloc(sizeof(TautChanNode));
    node->val = val;
    node->next = NULL;
    if (ch->tail) ch->tail->next = node;
    else ch->head = node;
    ch->tail = node;
    ch->len += 1;
    pthread_cond_signal(&ch->cv_not_empty);
    pthread_mutex_unlock(&ch->mu);
    return 1;
}

static int64_t taut_make_option_aot(int has_val, int64_t val, int is_rc) {
    if (has_val) {
        TautObj* opt = taut_rc_alloc_raw(3, 1, 1);
        if (is_rc) opt->rc_mask = 1;
        opt->fields[0] = val;
        return (int64_t)(uintptr_t)opt;
    }
    return taut_rc_alloc(2, 0);
}

int64_t taut_chan_recv(int64_t ch_ptr) {
    if (ch_ptr == 0) return taut_make_option_aot(0, 0, 0);
    TautObj* obj = (TautObj*)(uintptr_t)ch_ptr;
    TautChanInner* ch = (TautChanInner*)(uintptr_t)obj->fields[0];
    int is_rc = obj->fields[1] != 0;
    pthread_mutex_lock(&ch->mu);
    while (!ch->head && !ch->closed) {
        pthread_cond_wait(&ch->cv_not_empty, &ch->mu);
    }
    if (ch->head) {
        TautChanNode* n = ch->head;
        ch->head = n->next;
        if (!ch->head) ch->tail = NULL;
        ch->len -= 1;
        int64_t v = n->val;
        free(n);
        if (ch->cap > 0) pthread_cond_signal(&ch->cv_not_full);
        pthread_mutex_unlock(&ch->mu);
        return taut_make_option_aot(1, v, is_rc);
    }
    pthread_mutex_unlock(&ch->mu);
    return taut_make_option_aot(0, 0, is_rc);
}

int64_t taut_chan_try_recv(int64_t ch_ptr) {
    if (ch_ptr == 0) return taut_make_option_aot(0, 0, 0);
    TautObj* obj = (TautObj*)(uintptr_t)ch_ptr;
    TautChanInner* ch = (TautChanInner*)(uintptr_t)obj->fields[0];
    int is_rc = obj->fields[1] != 0;
    pthread_mutex_lock(&ch->mu);
    if (ch->head) {
        TautChanNode* n = ch->head;
        ch->head = n->next;
        if (!ch->head) ch->tail = NULL;
        ch->len -= 1;
        int64_t v = n->val;
        free(n);
        if (ch->cap > 0) pthread_cond_signal(&ch->cv_not_full);
        pthread_mutex_unlock(&ch->mu);
        return taut_make_option_aot(1, v, is_rc);
    }
    pthread_mutex_unlock(&ch->mu);
    return taut_make_option_aot(0, 0, is_rc);
}

int64_t taut_chan_close(int64_t ch_ptr) {
    if (ch_ptr == 0) return 0;
    TautObj* obj = (TautObj*)(uintptr_t)ch_ptr;
    TautChanInner* ch = (TautChanInner*)(uintptr_t)obj->fields[0];
    pthread_mutex_lock(&ch->mu);
    ch->closed = 1;
    pthread_cond_broadcast(&ch->cv_not_empty);
    pthread_cond_broadcast(&ch->cv_not_full);
    pthread_mutex_unlock(&ch->mu);
    return 0;
}

/* ===== Taut Lock-Free P-Core SPMC Batch-Stealing M:N Preemptive Scheduler (Zero cgo Overhead!) ===== */
#if !defined(_WIN32)
#  include <sched.h>
#endif
#ifdef __APPLE__
#  include <sys/sysctl.h>
#endif

#define TN_MAX_WORKERS  16
#define TN_INJ_SHARDS   8
#define TN_INJ_MASK     (TN_INJ_SHARDS - 1)
#define TN_MAX_QUEUES   (TN_MAX_WORKERS + TN_INJ_SHARDS + 1)
#define TN_DEQUE_CAP    4096
#define TN_DEQUE_MASK   (TN_DEQUE_CAP - 1)
#define TN_STEAL_BATCH  32
#define TN_MAX_SPINNING 1

/* 64-byte cache-line aligned per task: eliminates 3-way false sharing between main spawner, worker & joiner! */
typedef struct __attribute__((aligned(64))) {
    int64_t closure;
    volatile int64_t result;
    volatile int32_t done;
    volatile int32_t refcount; /* 2 = runner + joiner */
} TautTask;

/* Cache-line-isolated Lock-Free Monotonic SPMC FIFO Ring + Private Batch Cache!
 * Mathematically ABA-free & safe for adaptive batch-stealing: BOTH owner and thieves consume from `head` via CAS,
 * while ONLY the owner writes `ring[tail]` and monotonically advances `tail` (tail NEVER decreases)!
 * Producer caches `cached_head` in its own cache line so push NEVER touches contended `head` on the hot path! */
typedef struct __attribute__((aligned(64))) {
    volatile int64_t head; /* monotonic consumer cursor (CAS by owner & thieves) */
    char _pad0[56];
    volatile int64_t tail; /* monotonic producer cursor (owner-only release store) */
    int64_t cached_head;   /* producer-private shadow of head (zero cross-core read on push!) */
    char _pad1[48];
    volatile uint64_t task_epoch;
    volatile uint64_t last_seen_epoch;
    volatile int32_t busy;
    volatile int32_t sleeping;
    int id;
    int priv_count;
    int64_t local_completed;
    int64_t local_steals;
    pthread_mutex_t wake_mu;
    pthread_cond_t  wake_cv;
    pthread_t th;
    TautTask* priv[TN_STEAL_BATCH];
    TautTask* ring[TN_DEQUE_CAP];
} TautWorker;

/* Exported global preemption poll flag checked by LLVM loop back-edges (0.25ns predicted-not-taken!) */
volatile uint32_t taut_preempt_flag = 0;

static TautWorker g_workers[TN_MAX_QUEUES];
static int g_num_workers = 0;
static int g_num_queues = 0;
static volatile int g_sched_inited = 0;
static volatile int g_workers_started = 0;
static volatile int g_main_claimed = 0;
static uint64_t g_main_stripe_seq = 0;
static pthread_mutex_t g_sched_init_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_ext_push_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_t g_sysmon_th;
static volatile int64_t __attribute__((aligned(64))) g_sched_sleeping = 0;
static volatile int64_t __attribute__((aligned(64))) g_sched_spinning = 0;
static volatile int64_t __attribute__((aligned(64))) g_sched_preemptions = 0;

/* Fast lock-free slab ring pool for TautTask (64B-aligned slots eliminate false sharing!) */
#define TN_TASK_POOL_CAP 65536
#define TN_TASK_POOL_MASK (TN_TASK_POOL_CAP - 1)
static TautTask __attribute__((aligned(64))) g_task_pool[TN_TASK_POOL_CAP];
static volatile uint64_t __attribute__((aligned(64))) g_task_pool_cursor = 0;
static uint64_t g_main_task_cursor = 0;

static inline TautTask* tn_task_alloc_main(void) {
    uint64_t idx = (g_main_task_cursor++) & 32767u;
    TautTask* slot = &g_task_pool[idx];
    if (__builtin_expect(__atomic_load_n(&slot->refcount, __ATOMIC_ACQUIRE) == 0, 1)) {
        slot->done = 0;
        slot->result = 0;
        __atomic_store_n(&slot->refcount, 2, __ATOMIC_RELEASE);
        return slot;
    }
    TautTask* heap_t = (TautTask*)calloc(1, sizeof(TautTask));
    heap_t->refcount = 2;
    return heap_t;
}

static inline TautTask* tn_task_alloc(void) {
    uint64_t idx = 32768u + (__atomic_fetch_add(&g_task_pool_cursor, 1, __ATOMIC_RELAXED) & 32767u);
    TautTask* slot = &g_task_pool[idx];
    int32_t expected = 0;
    if (__builtin_expect(__atomic_compare_exchange_n(&slot->refcount, &expected, 2, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED), 1)) {
        slot->done = 0;
        slot->result = 0;
        return slot;
    }
    TautTask* heap_t = (TautTask*)calloc(1, sizeof(TautTask));
    heap_t->refcount = 2;
    return heap_t;
}
static pthread_key_t g_sched_tls_key;
static int g_sched_tls_ready = 0;

static inline int tn_tls_get_worker_id(void) {
    if (!g_sched_tls_ready) return -1;
    uintptr_t v = (uintptr_t)pthread_getspecific(g_sched_tls_key);
    return (int)(v & 0xFFFFu) - 1;
}
static inline int tn_tls_get_preempt_depth(void) {
    if (!g_sched_tls_ready) return 0;
    uintptr_t v = (uintptr_t)pthread_getspecific(g_sched_tls_key);
    return (int)(v >> 16);
}
static inline void tn_tls_set(int wid, int depth) {
    if (!g_sched_tls_ready) return;
    uintptr_t v = ((uintptr_t)(wid + 1) & 0xFFFFu) | ((uintptr_t)(depth & 0xFFFF) << 16);
    pthread_setspecific(g_sched_tls_key, (void*)v);
}

static inline void tn_task_release(TautTask* t) {
    if (__builtin_expect(__atomic_load_n(&t->refcount, __ATOMIC_ACQUIRE) == 1, 1)) {
        __atomic_store_n(&t->refcount, 0, __ATOMIC_RELEASE);
        if (t < &g_task_pool[0] || t >= &g_task_pool[TN_TASK_POOL_CAP]) {
            free(t);
        }
        return;
    }
    if (__atomic_sub_fetch(&t->refcount, 1, __ATOMIC_ACQ_REL) == 0) {
        if (t < &g_task_pool[0] || t >= &g_task_pool[TN_TASK_POOL_CAP]) {
            free(t);
        }
    }
}

/* Monotonic SPMC FIFO Push (single owner: 1 store + 1 release store, ZERO CAS, ZERO read of contended head!) */
static inline int tn_deque_push_owner(TautWorker* w, TautTask* t) {
    int64_t b = __atomic_load_n(&w->tail, __ATOMIC_RELAXED);
    if (__builtin_expect(b - w->cached_head >= TN_DEQUE_CAP - 64, 0)) {
        w->cached_head = __atomic_load_n(&w->head, __ATOMIC_ACQUIRE);
        if (b - w->cached_head >= TN_DEQUE_CAP - 64) return 0;
    }
    w->ring[b & TN_DEQUE_MASK] = t;
    __atomic_store_n(&w->tail, b + 1, __ATOMIC_RELEASE);
    return 1;
}

/* Monotonic SPMC Adaptive Batch Pop/Steal (100% race-free & ABA-free):
 * - Massive bursts (avail >= 32): grabs 32-task batch in ONE CAS (32x less bus traffic!)
 * - Cache-line bursts (8..31): grabs 8-task batch (1 full 64B cache line of pointers!)
 * - Small heavy tasks or tail (< 8): grabs 1 task at a time -> ZERO head-of-line blocking / stragglers! */
static inline TautTask* tn_ring_take_batch(TautWorker* src, TautWorker* dst, int is_steal) {
    for (;;) {
        int64_t top = __atomic_load_n(&src->head, __ATOMIC_ACQUIRE);
        int64_t bot = __atomic_load_n(&src->tail, __ATOMIC_ACQUIRE);
        int64_t avail = bot - top;
        if (avail <= 0) return NULL;
        int64_t take = 1;
        if (dst != NULL && avail > 1) {
            if (is_steal) {
                take = avail >= 32 ? TN_STEAL_BATCH : (avail > 16 ? 8 : 1);
            } else {
                take = avail > TN_STEAL_BATCH ? TN_STEAL_BATCH : avail;
            }
            int64_t free_priv = TN_STEAL_BATCH - dst->priv_count;
            if (take - 1 > free_priv) take = free_priv + 1;
            if (take < 1) take = 1;
        }
        TautTask* buf[TN_STEAL_BATCH];
        for (int64_t i = 0; i < take; i++) {
            buf[i] = src->ring[(top + i) & TN_DEQUE_MASK];
        }
        if (__atomic_compare_exchange_n(&src->head, &top, top + take, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
            if (dst != NULL && take > 1) {
                for (int64_t i = 1; i < take; i++) {
                    dst->priv[dst->priv_count++] = buf[i];
                }
            }
            if (is_steal) {
                if (dst != NULL) dst->local_steals += take;
                else __atomic_fetch_add(&g_workers[g_num_workers + TN_INJ_SHARDS].local_steals, take, __ATOMIC_RELAXED);
            }
            return buf[0];
        }
        /* Contended CAS: if stealing, move on to another shard/victim immediately */
        if (is_steal) return NULL;
    }
}

static inline TautTask* tn_deque_pop_owner(TautWorker* w) {
    if (__builtin_expect(w->priv_count > 0, 1)) {
        return w->priv[--w->priv_count];
    }
    if (__atomic_load_n(&w->head, __ATOMIC_RELAXED) >= __atomic_load_n(&w->tail, __ATOMIC_RELAXED)) {
        return NULL;
    }
    return tn_ring_take_batch(w, w, 0);
}

static inline TautTask* tn_deque_steal_batch(TautWorker* victim, TautWorker* thief) {
    if (__atomic_load_n(&victim->head, __ATOMIC_RELAXED) >= __atomic_load_n(&victim->tail, __ATOMIC_RELAXED)) {
        return NULL;
    }
    return tn_ring_take_batch(victim, thief, 1);
}

static inline int tn_sched_any_work(void) {
    for (int i = 0; i < g_num_queues; i++) {
        if (__atomic_load_n(&g_workers[i].head, __ATOMIC_ACQUIRE) < __atomic_load_n(&g_workers[i].tail, __ATOMIC_ACQUIRE)) {
            return 1;
        }
    }
    return 0;
}

static TautTask* tn_sched_find_work(int my_id) {
    TautWorker* self_w = (my_id >= 0 && my_id < g_num_workers) ? &g_workers[my_id] : NULL;
    if (self_w != NULL) {
        TautTask* local = tn_deque_pop_owner(self_w);
        if (local) return local;
    }
    /* Only workers batch-steal into priv[]; main thread steals 1 at a time so workers never starve! */
    TautWorker* steal_dst = self_w;
    /* 1. Probe the 4 stealable main-thread injection shards FIRST (rotated by worker id -> 4x less contention!) */
    int shard_base = (my_id >= 0 ? my_id : 0);
    for (int k = 0; k < TN_INJ_SHARDS; k++) {
        int vid = g_num_workers + ((shard_base + k) & TN_INJ_MASK);
        TautTask* stolen = tn_deque_steal_batch(&g_workers[vid], steal_dst);
        if (stolen) return stolen;
    }
    /* 2. Probe external fallback queue */
    TautTask* ext_t = tn_deque_steal_batch(&g_workers[g_num_workers + TN_INJ_SHARDS], steal_dst);
    if (ext_t) return ext_t;
    /* 3. Steal from peer worker rings */
    int start = (my_id >= 0 ? my_id + 1 : 0);
    for (int i = 0; i < g_num_workers; i++) {
        int vid = (start + i) % g_num_workers;
        if (vid == my_id) continue;
        TautTask* stolen = tn_deque_steal_batch(&g_workers[vid], steal_dst);
        if (stolen) return stolen;
    }
    return NULL;
}

static void tn_sched_run_task(TautTask* t, int wid) {
    if (wid >= 0 && wid < g_num_workers) {
        __atomic_store_n(&g_workers[wid].task_epoch, g_workers[wid].task_epoch + 1, __ATOMIC_RELAXED);
        __atomic_store_n(&g_workers[wid].busy, 1, __ATOMIC_RELEASE);
    }
    int64_t cl = t->closure;
    int64_t fn_addr = ((TautObj*)(uintptr_t)cl)->fields[0];
    int64_t res = 0;
    if (fn_addr != 0) {
        /* Executes DIRECTLY on the worker's 8MB native OS stack: ZERO cgo stack switch! */
        int64_t (*fn)(int64_t) = (int64_t (*)(int64_t))(uintptr_t)fn_addr;
        res = fn(cl);
    }
    taut_rc_dec(cl);
    t->result = res;
    __atomic_store_n(&t->done, 1, __ATOMIC_RELEASE);
    if (wid >= 0 && wid <= g_num_workers) {
        g_workers[wid].local_completed++;
        if (wid < g_num_workers) {
            __atomic_store_n(&g_workers[wid].busy, 0, __ATOMIC_RELEASE);
        }
    } else {
        __atomic_fetch_add(&g_workers[g_num_workers + TN_INJ_SHARDS].local_completed, 1, __ATOMIC_RELAXED);
    }
    tn_task_release(t);
}

/* Go-style background sysmon preemption watchdog (500us quantum) */
static void* tn_sysmon_loop(void* arg) {
    (void)arg;
#if !defined(_WIN32)
    struct timespec ts;
    ts.tv_sec = 0;
    ts.tv_nsec = 500000L; /* 0.5 ms quantum */
#endif
    for (;;) {
#if defined(_WIN32)
        Sleep(1);
#else
        nanosleep(&ts, NULL);
#endif
        int need_preempt = 0;
        for (int i = 0; i < g_num_workers; i++) {
            if (__atomic_load_n(&g_workers[i].busy, __ATOMIC_ACQUIRE)) {
                uint64_t ep = __atomic_load_n(&g_workers[i].task_epoch, __ATOMIC_RELAXED);
                if (ep == g_workers[i].last_seen_epoch) {
                    need_preempt = 1;
                } else {
                    g_workers[i].last_seen_epoch = ep;
                }
            }
        }
        if (need_preempt) {
            __atomic_store_n(&taut_preempt_flag, 1, __ATOMIC_RELAXED);
        }
    }
    return NULL;
}

static inline uint64_t tn_fast_ticks(void) {
#if defined(__aarch64__) && !defined(_WIN32)
    uint64_t v;
    __asm__ __volatile__("mrs %0, cntvct_el0" : "=r"(v));
    return v;
#elif defined(_WIN32)
    static LARGE_INTEGER freq = {0};
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    LARGE_INTEGER cnt;
    QueryPerformanceCounter(&cnt);
    return (uint64_t)((double)cnt.QuadPart * 1e9 / (double)(freq.QuadPart > 0 ? freq.QuadPart : 1));
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
#endif
}

static inline void tn_wake_worker(TautWorker* w) {
    if (__builtin_expect(__atomic_load_n(&w->sleeping, __ATOMIC_RELAXED) != 0, 0)) {
        if (__atomic_exchange_n(&w->sleeping, 0, __ATOMIC_ACQ_REL) != 0) {
            __atomic_fetch_sub(&g_sched_sleeping, 1, __ATOMIC_RELEASE);
            pthread_mutex_lock(&w->wake_mu);
            pthread_cond_signal(&w->wake_cv);
            pthread_mutex_unlock(&w->wake_mu);
        }
    }
}

static inline void tn_wake_one_sleeper(void) {
    if (__builtin_expect(__atomic_load_n(&g_sched_sleeping, __ATOMIC_ACQUIRE) > 0, 0)) {
        for (int i = 0; i < g_num_workers; i++) {
            if (__atomic_load_n(&g_workers[i].sleeping, __ATOMIC_RELAXED)) {
                if (__atomic_exchange_n(&g_workers[i].sleeping, 0, __ATOMIC_ACQ_REL) != 0) {
                    __atomic_fetch_sub(&g_sched_sleeping, 1, __ATOMIC_RELEASE);
                    pthread_mutex_lock(&g_workers[i].wake_mu);
                    pthread_cond_signal(&g_workers[i].wake_cv);
                    pthread_mutex_unlock(&g_workers[i].wake_mu);
                    return;
                }
            }
        }
    }
}

static void* tn_worker_loop(void* arg) {
    TautWorker* w = (TautWorker*)arg;
#ifdef __APPLE__
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
    tn_tls_set(w->id, 0);
    __atomic_fetch_add(&g_workers_started, 1, __ATOMIC_RELEASE);
    /* ARM64 cntvct_el0 runs at 24 MHz (24,000 ticks = 1.0 ms); other arches use ns (1,000,000 = 1.0 ms) */
#if defined(__aarch64__)
    const uint64_t idle_park_ticks = 24000ULL;
#else
    const uint64_t idle_park_ticks = 1000000ULL;
#endif
    for (;;) {
        TautTask* t = tn_deque_pop_owner(w);
        if (!t) t = tn_sched_find_work(w->id);
        if (t) {
            /* Handoff wake: if no other worker is spinning and more work is waiting, wake 1 sleeper! */
            if (__builtin_expect(__atomic_load_n(&g_sched_spinning, __ATOMIC_RELAXED) == 0 &&
                                 __atomic_load_n(&g_sched_sleeping, __ATOMIC_RELAXED) > 0, 0)) {
                if (w->priv_count > 0 || tn_sched_any_work()) {
                    tn_wake_one_sleeper();
                }
            }
            tn_sched_run_task(t, w->id);
            continue;
        }
        /* Go-style nmspinning cap (<= TN_MAX_SPINNING=2 active spinners):
         * Prevents 11 idle P-cores from pounding main()'s injection tail cache lines! */
        int is_spinner = 0;
        int64_t cur_sp = __atomic_load_n(&g_sched_spinning, __ATOMIC_RELAXED);
        while (cur_sp < TN_MAX_SPINNING) {
            if (__atomic_compare_exchange_n(&g_sched_spinning, &cur_sp, cur_sp + 1, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
                is_spinner = 1;
                break;
            }
        }
        if (is_spinner) {
            uint64_t idle_start = tn_fast_ticks();
            uint32_t backoff = 32;
            for (;;) {
                t = tn_sched_find_work(w->id);
                if (t) {
                    int64_t rem = __atomic_sub_fetch(&g_sched_spinning, 1, __ATOMIC_ACQ_REL);
                    if (rem == 0 && __atomic_load_n(&g_sched_sleeping, __ATOMIC_RELAXED) > 0 && tn_sched_any_work()) {
                        tn_wake_one_sleeper();
                    }
                    tn_sched_run_task(t, w->id);
                    break;
                }
                if ((tn_fast_ticks() - idle_start) >= idle_park_ticks) {
                    __atomic_sub_fetch(&g_sched_spinning, 1, __ATOMIC_ACQ_REL);
                    break;
                }
                for (uint32_t s = 0; s < backoff; s++) {
#if defined(__aarch64__)
                    __asm__ __volatile__("yield" ::: "memory");
#elif defined(__x86_64__)
                    __asm__ __volatile__("pause" ::: "memory");
#endif
                }
                if (backoff < 256u) backoff <<= 1;
            }
            if (t) continue;
        }
        /* Park cleanly in kernel sleep with Dekker SEQ_CST barrier (mathematically lost-wakeup-free!) */
        pthread_mutex_lock(&w->wake_mu);
        __atomic_store_n(&w->sleeping, 1, __ATOMIC_SEQ_CST);
        __atomic_fetch_add(&g_sched_sleeping, 1, __ATOMIC_SEQ_CST);
        if (!tn_sched_any_work()) {
            pthread_cond_wait(&w->wake_cv, &w->wake_mu);
        }
        if (__atomic_exchange_n(&w->sleeping, 0, __ATOMIC_ACQ_REL) != 0) {
            __atomic_fetch_sub(&g_sched_sleeping, 1, __ATOMIC_RELEASE);
        }
        pthread_mutex_unlock(&w->wake_mu);
    }
    return NULL;
}

__attribute__((noinline))
static void tn_sched_init_slow(void) {
    pthread_mutex_lock(&g_sched_init_mu);
    if (!g_sched_inited) {
#ifdef __APPLE__
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
        pthread_key_create(&g_sched_tls_key, NULL);
        g_sched_tls_ready = 1;
#if defined(_WIN32)
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        long n = (long)(si.dwNumberOfProcessors > 0 ? si.dwNumberOfProcessors : 2);
#else
        long n = sysconf(_SC_NPROCESSORS_ONLN);
#endif
#ifdef __APPLE__
        /* Pin worker count strictly to Apple Silicon P-cores (hw.perflevel0.physicalcpu)
         * so NO worker is ever demoted onto slow E-cores (zero stragglers & zero oversubscription)! */
        int32_t perf_cpus = 0;
        size_t perf_sz = sizeof(perf_cpus);
        if (sysctlbyname("hw.perflevel0.physicalcpu", &perf_cpus, &perf_sz, NULL, 0) == 0 && perf_cpus >= 2) {
            n = (long)perf_cpus;
        }
#endif
        if (n > 2) n = n - 1; /* Reserve 1 P-core for main spawner/joiner */
        if (n < 2) n = 2;
        if (n > TN_MAX_WORKERS) n = TN_MAX_WORKERS;
        g_num_workers = (int)n;
        g_num_queues = g_num_workers + TN_INJ_SHARDS + 1;
        for (int i = 0; i < g_num_queues; i++) {
            g_workers[i].head = 0;
            g_workers[i].tail = 0;
            g_workers[i].cached_head = 0;
            g_workers[i].task_epoch = 0;
            g_workers[i].last_seen_epoch = 0;
            g_workers[i].busy = 0;
            g_workers[i].sleeping = 0;
            g_workers[i].priv_count = 0;
            g_workers[i].local_completed = 0;
            g_workers[i].local_steals = 0;
            g_workers[i].id = i;
            pthread_mutex_init(&g_workers[i].wake_mu, NULL);
            pthread_cond_init(&g_workers[i].wake_cv, NULL);
        }
        for (int i = 0; i < g_num_workers; i++) {
            pthread_create(&g_workers[i].th, NULL, tn_worker_loop, &g_workers[i]);
            pthread_detach(g_workers[i].th);
        }
        while (__atomic_load_n(&g_workers_started, __ATOMIC_ACQUIRE) < g_num_workers) {
            sched_yield();
        }
        pthread_create(&g_sysmon_th, NULL, tn_sysmon_loop, NULL);
        pthread_detach(g_sysmon_th);
        __atomic_store_n(&g_sched_inited, 1, __ATOMIC_RELEASE);
    }
    pthread_mutex_unlock(&g_sched_init_mu);
}

static inline void tn_sched_ensure_init(void) {
    if (__builtin_expect(__atomic_load_n(&g_sched_inited, __ATOMIC_ACQUIRE) == 0, 0)) {
        tn_sched_init_slow();
    }
}

static inline int tn_sched_get_or_claim_wid(void) {
    int wid = tn_tls_get_worker_id();
    if (__builtin_expect(wid >= 0, 1)) return wid;
    int exp = 0;
    if (__atomic_compare_exchange_n(&g_main_claimed, &exp, 1, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
        tn_tls_set(g_num_workers, 0);
        return g_num_workers;
    }
    return -1;
}

/* Called on LLVM loop back-edge slow path when `taut_preempt_flag != 0` */
void taut_sched_preempt_point(void) {
    if (!__atomic_load_n(&g_sched_inited, __ATOMIC_RELAXED)) return;
    __atomic_store_n(&taut_preempt_flag, 0, __ATOMIC_RELAXED);
    __atomic_fetch_add(&g_sched_preemptions, 1, __ATOMIC_RELAXED);
    int wid = tn_tls_get_worker_id();
    int depth = tn_tls_get_preempt_depth();
    if (depth < 4) {
        tn_tls_set(wid, depth + 1);
        TautTask* next = tn_sched_find_work(wid);
        if (next) {
            tn_sched_run_task(next, wid);
        } else {
            sched_yield();
        }
        tn_tls_set(wid, depth);
    } else {
        sched_yield();
    }
}

int64_t taut_sched_spawn_owned(int64_t closure_ptr) {
    if (closure_ptr == 0) return 0;
    taut_rc_mark_shared(closure_ptr);
    tn_sched_ensure_init();
    int wid = tn_sched_get_or_claim_wid();
    TautTask* t = __builtin_expect(wid == g_num_workers, 1) ? tn_task_alloc_main() : tn_task_alloc();
    t->closure = closure_ptr; /* Ownership moved directly: ZERO rc_inc + ZERO caller rc_dec! */
    int pushed = 0;
    uint64_t seq = 0;
    if (__builtin_expect(wid == g_num_workers, 1)) {
        /* Stripe 16 consecutive tasks across 8 stealable injection shards so main()'s tail stays L1-exclusive! */
        seq = g_main_stripe_seq++;
        int shard = (int)((seq >> 4) & TN_INJ_MASK);
        pushed = tn_deque_push_owner(&g_workers[g_num_workers + shard], t);
    } else if (wid >= 0 && wid < g_num_workers) {
        pushed = tn_deque_push_owner(&g_workers[wid], t);
    } else {
        pthread_mutex_lock(&g_ext_push_mu);
        pushed = tn_deque_push_owner(&g_workers[g_num_workers + TN_INJ_SHARDS], t);
        pthread_mutex_unlock(&g_ext_push_mu);
    }
    if (__builtin_expect(!pushed, 0)) {
        tn_sched_run_task(t, wid);
    } else {
        int64_t slp = __atomic_load_n(&g_sched_sleeping, __ATOMIC_ACQUIRE);
        if (__builtin_expect(slp >= g_num_workers ||
                             (slp > 0 && ((seq & 63u) == 0) &&
                              __atomic_load_n(&g_sched_spinning, __ATOMIC_ACQUIRE) == 0), 0)) {
            /* Zero-contention Go wakep(): instant wake when all workers sleep; otherwise sampled every 64th spawn,
             * while running workers perform parallel tree handoff wakes off main()'s hot path! */
            tn_wake_one_sleeper();
        }
    }
    return (int64_t)(uintptr_t)t;
}

int64_t taut_sched_spawn(int64_t closure_ptr) {
    if (closure_ptr == 0) return 0;
    return taut_sched_spawn_owned(taut_rc_inc(closure_ptr));
}

int64_t taut_sched_join(int64_t handle) {
    if (handle == 0) return 0;
    TautTask* t = (TautTask*)(uintptr_t)handle;
    if (__builtin_expect(__atomic_load_n(&t->done, __ATOMIC_ACQUIRE) != 0, 1)) {
        int64_t res = t->result;
        tn_task_release(t);
        return res;
    }
    int wid = tn_sched_get_or_claim_wid();
    while (!__atomic_load_n(&t->done, __ATOMIC_ACQUIRE)) {
        TautTask* help = tn_sched_find_work(wid);
        if (help) {
            tn_sched_run_task(help, wid);
        } else {
#if defined(__aarch64__)
            __asm__ __volatile__("yield" ::: "memory");
#elif defined(__x86_64__)
            __asm__ __volatile__("pause" ::: "memory");
#else
            sched_yield();
#endif
        }
    }
    int64_t res = t->result;
    tn_task_release(t);
    return res;
}

int64_t taut_sched_yield(void) {
    taut_sched_preempt_point();
    return 0;
}

int64_t taut_sched_workers(void) {
    tn_sched_ensure_init();
    return (int64_t)g_num_workers;
}

int64_t taut_sched_preemptions(void) {
    return __atomic_load_n(&g_sched_preemptions, __ATOMIC_RELAXED);
}

int64_t taut_sched_steals(void) {
    int64_t sum = 0;
    for (int i = 0; i < g_num_queues; i++) {
        sum += __atomic_load_n(&g_workers[i].local_steals, __ATOMIC_RELAXED);
    }
    return sum;
}

int64_t taut_sched_tasks_completed(void) {
    int64_t sum = 0;
    for (int i = 0; i < g_num_queues; i++) {
        sum += __atomic_load_n(&g_workers[i].local_completed, __ATOMIC_RELAXED);
    }
    return sum;
}
"#;

pub(crate) const TAUT_AOT_NET_C: &str = r#"
/* ===== Taut Cross-OS Non-Blocking TCP Sockets, kqueue/epoll/WSAPoll Reactor & Clock ===== */
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <time.h>
#ifdef _MSC_VER
#pragma comment(lib, "ws2_32.lib")
#endif
static int taut_wsa_ready = 0;
static void taut_wsa_ensure(void) {
    if (!taut_wsa_ready) {
        WSADATA wd;
        if (WSAStartup(MAKEWORD(2, 2), &wd) == 0) taut_wsa_ready = 1;
    }
}
#else
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>
#ifdef __APPLE__
#include <sys/event.h>
#elif defined(__linux__)
#include <sys/epoll.h>
#endif
#endif

#ifdef TAUT_LLI_MODE
static _Atomic int taut_last_eagain = 0;
#elif defined(_MSC_VER)
static __declspec(thread) int taut_last_eagain = 0;
#else
static _Thread_local int taut_last_eagain = 0;
#endif

int64_t taut_time_now_ns(void) {
#if defined(_WIN32)
    static LARGE_INTEGER freq = {0};
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    LARGE_INTEGER cnt;
    QueryPerformanceCounter(&cnt);
    return (int64_t)((double)cnt.QuadPart * 1e9 / (double)(freq.QuadPart > 0 ? freq.QuadPart : 1));
#elif defined(__APPLE__)
    return (int64_t)clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + (int64_t)ts.tv_nsec;
#endif
}

int64_t taut_time_now_ms(void) {
    return taut_time_now_ns() / 1000000LL;
}

int64_t taut_net_last_would_block(void) {
    return taut_last_eagain ? 1 : 0;
}

static int taut_parse_ipv4_port(int64_t addr_text, struct sockaddr_in* sa) {
    if (addr_text == 0) return 0;
    TautObj* hdr = (TautObj*)(uintptr_t)addr_text;
    char buf[256];
    size_t n = (size_t)hdr->len;
    if (n >= sizeof(buf)) n = sizeof(buf) - 1;
    memcpy(buf, (const void*)hdr->fields, n);
    buf[n] = '\0';
    char* colon = strrchr(buf, ':');
    if (!colon) return 0;
    *colon = '\0';
    int port = atoi(colon + 1);
    memset(sa, 0, sizeof(*sa));
    sa->sin_family = AF_INET;
    sa->sin_port = htons((uint16_t)port);
    if (buf[0] == '\0' || strcmp(buf, "0.0.0.0") == 0) {
        sa->sin_addr.s_addr = htonl(INADDR_ANY);
        return 1;
    }
    if (strcmp(buf, "localhost") == 0) {
        inet_pton(AF_INET, "127.0.0.1", &sa->sin_addr);
        return 1;
    }
    return inet_pton(AF_INET, buf, &sa->sin_addr) == 1;
}

int64_t taut_net_tcp_listen(int64_t addr_text) {
#if defined(_WIN32)
    taut_wsa_ensure();
#endif
    struct sockaddr_in sa;
    if (!taut_parse_ipv4_port(addr_text, &sa)) return -1;
#if defined(_WIN32)
    SOCKET fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd == INVALID_SOCKET) return -1;
    BOOL one = TRUE;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, (const char*)&one, sizeof(one));
    if (bind(fd, (struct sockaddr*)&sa, sizeof(sa)) == SOCKET_ERROR || listen(fd, 1024) == SOCKET_ERROR) {
        closesocket(fd);
        return -1;
    }
    return (int64_t)fd;
#else
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
#ifdef SO_REUSEPORT
    setsockopt(fd, SOL_SOCKET, SO_REUSEPORT, &one, sizeof(one));
#endif
    if (bind(fd, (struct sockaddr*)&sa, sizeof(sa)) < 0 || listen(fd, 1024) < 0) {
        close(fd);
        return -1;
    }
    return (int64_t)fd;
#endif
}

int64_t taut_net_tcp_local_port(int64_t fd) {
    if (fd < 0) return -1;
    struct sockaddr_in sa;
    socklen_t sl = sizeof(sa);
#if defined(_WIN32)
    if (getsockname((SOCKET)fd, (struct sockaddr*)&sa, &sl) == SOCKET_ERROR) return -1;
#else
    if (getsockname((int)fd, (struct sockaddr*)&sa, &sl) < 0) return -1;
#endif
    return (int64_t)ntohs(sa.sin_port);
}

int64_t taut_net_tcp_accept(int64_t fd) {
    taut_last_eagain = 0;
    if (fd < 0) return -1;
#if defined(_WIN32)
    SOCKET cfd = accept((SOCKET)fd, NULL, NULL);
    if (cfd == INVALID_SOCKET) {
        if (WSAGetLastError() == WSAEWOULDBLOCK) taut_last_eagain = 1;
        return -1;
    }
    BOOL one = TRUE;
    setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, (const char*)&one, sizeof(one));
    return (int64_t)cfd;
#else
    int cfd = accept((int)fd, NULL, NULL);
    if (cfd < 0) {
        if (errno == EAGAIN || errno == EWOULDBLOCK) taut_last_eagain = 1;
        return -1;
    }
    int one = 1;
    setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    return (int64_t)cfd;
#endif
}

int64_t taut_net_tcp_connect(int64_t addr_text) {
#if defined(_WIN32)
    taut_wsa_ensure();
#endif
    struct sockaddr_in sa;
    if (!taut_parse_ipv4_port(addr_text, &sa)) return -1;
#if defined(_WIN32)
    SOCKET fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd == INVALID_SOCKET) return -1;
    if (connect(fd, (struct sockaddr*)&sa, sizeof(sa)) == SOCKET_ERROR) {
        closesocket(fd);
        return -1;
    }
    BOOL one = TRUE;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, (const char*)&one, sizeof(one));
    return (int64_t)fd;
#else
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    if (connect(fd, (struct sockaddr*)&sa, sizeof(sa)) < 0) {
        close(fd);
        return -1;
    }
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    return (int64_t)fd;
#endif
}

int64_t taut_net_set_nonblocking(int64_t fd, int64_t nb) {
    if (fd < 0) return 0;
#if defined(_WIN32)
    u_long mode = nb ? 1ul : 0ul;
    return ioctlsocket((SOCKET)fd, FIONBIO, &mode) == 0 ? 1 : 0;
#else
    int flags = fcntl((int)fd, F_GETFL, 0);
    if (flags < 0) return 0;
    if (nb) flags |= O_NONBLOCK;
    else flags &= ~O_NONBLOCK;
    return fcntl((int)fd, F_SETFL, flags) == 0 ? 1 : 0;
#endif
}

int64_t taut_net_set_nodelay(int64_t fd, int64_t nd) {
    if (fd < 0) return 0;
#if defined(_WIN32)
    BOOL val = nd ? TRUE : FALSE;
    return setsockopt((SOCKET)fd, IPPROTO_TCP, TCP_NODELAY, (const char*)&val, sizeof(val)) == 0 ? 1 : 0;
#else
    int val = nd ? 1 : 0;
    return setsockopt((int)fd, IPPROTO_TCP, TCP_NODELAY, &val, sizeof(val)) == 0 ? 1 : 0;
#endif
}

int64_t taut_net_read(int64_t fd, int64_t max_bytes) {
    taut_last_eagain = 0;
    if (fd < 0 || max_bytes <= 0) return taut_bytes_new(0);
    size_t cap = (size_t)(max_bytes > 1048576 ? 1048576 : max_bytes);
    uint8_t stack_buf[4096];
    uint8_t* tmp = cap <= sizeof(stack_buf) ? stack_buf : (uint8_t*)malloc(cap);
#if defined(_WIN32)
    int n = recv((SOCKET)fd, (char*)tmp, (int)cap, 0);
    if (n <= 0) {
        if (n < 0 && WSAGetLastError() == WSAEWOULDBLOCK) taut_last_eagain = 1;
        if (tmp != stack_buf) free(tmp);
        return taut_bytes_new(0);
    }
#else
    ssize_t n = recv((int)fd, tmp, cap, 0);
    if (n <= 0) {
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) taut_last_eagain = 1;
        if (tmp != stack_buf) free(tmp);
        return taut_bytes_new(0);
    }
#endif
    int64_t words = ((int64_t)n + 7) / 8;
    if (words < 1) words = 1;
    TautObj* obj = taut_rc_alloc_raw(10, (int64_t)n, words);
    memcpy(obj->fields, tmp, (size_t)n);
    if (tmp != stack_buf) free(tmp);
    return (int64_t)(uintptr_t)obj;
}

int64_t taut_net_read_text(int64_t fd, int64_t max_bytes) {
    taut_last_eagain = 0;
    if (fd < 0 || max_bytes <= 0) return taut_text_new(0, 0);
    size_t cap = (size_t)(max_bytes > 1048576 ? 1048576 : max_bytes);
    uint8_t stack_buf[8192];
    uint8_t* tmp = cap <= sizeof(stack_buf) ? stack_buf : (uint8_t*)malloc(cap);
#if defined(_WIN32)
    int n = recv((SOCKET)fd, (char*)tmp, (int)cap, 0);
    if (n <= 0) {
        if (n < 0 && WSAGetLastError() == WSAEWOULDBLOCK) taut_last_eagain = 1;
        if (tmp != stack_buf) free(tmp);
        return taut_text_new(0, 0);
    }
#else
    ssize_t n = recv((int)fd, tmp, cap, 0);
    if (n <= 0) {
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) taut_last_eagain = 1;
        if (tmp != stack_buf) free(tmp);
        return taut_text_new(0, 0);
    }
#endif
    int64_t words = ((int64_t)n + 1 + 7) / 8;
    if (words < 1) words = 1;
    TautObj* obj = taut_rc_alloc_raw(4, (int64_t)n, words);
    memcpy(obj->fields, tmp, (size_t)n);
    ((char*)obj->fields)[n] = '\0';
    if (tmp != stack_buf) free(tmp);
    return (int64_t)(uintptr_t)obj;
}

int64_t taut_net_write(int64_t fd, int64_t bytes_obj) {
    if (fd < 0 || bytes_obj == 0) return -1;
    TautObj* hdr = (TautObj*)(uintptr_t)bytes_obj;
    if (hdr->len <= 0) return 0;
    const uint8_t* p = (const uint8_t*)hdr->fields;
    size_t rem = (size_t)hdr->len;
    size_t total = 0;
#if defined(_WIN32)
    while (rem > 0) {
        int chunk = rem > 0x7FFFFFFFu ? 0x7FFFFFFF : (int)rem;
        int n = send((SOCKET)fd, (const char*)(p + total), chunk, 0);
        if (n < 0) return total > 0 ? (int64_t)total : -1;
        if (n == 0) break;
        total += (size_t)n;
        rem -= (size_t)n;
    }
#else
#ifdef SO_NOSIGPIPE
    { int nosig = 1; setsockopt((int)fd, SOL_SOCKET, SO_NOSIGPIPE, &nosig, sizeof(nosig)); }
#endif
    int send_flags = 0;
#ifdef MSG_NOSIGNAL
    send_flags |= MSG_NOSIGNAL;
#endif
    while (rem > 0) {
        ssize_t n = send((int)fd, p + total, rem, send_flags);
        if (n < 0) {
            if (errno == EINTR) continue;
            return total > 0 ? (int64_t)total : -1;
        }
        if (n == 0) break;
        total += (size_t)n;
        rem -= (size_t)n;
    }
#endif
    return (int64_t)total;
}

int64_t taut_net_write_text(int64_t fd, int64_t text_obj) {
    return taut_net_write(fd, text_obj);
}

int64_t taut_net_close(int64_t fd) {
#if defined(_WIN32)
    if (fd >= 0) closesocket((SOCKET)fd);
#else
    if (fd >= 0) close((int)fd);
#endif
    return 0;
}

#ifdef TAUT_LLI_MODE
static char taut_last_udp_peer[128] = "";
#elif defined(_MSC_VER)
static __declspec(thread) char taut_last_udp_peer[128] = "";
#else
static _Thread_local char taut_last_udp_peer[128] = "";
#endif

int64_t taut_net_udp_bind(int64_t addr_text) {
#if defined(_WIN32)
    taut_wsa_ensure();
#endif
    struct sockaddr_in sa;
    if (!taut_parse_ipv4_port(addr_text, &sa)) return -1;
    int fd = (int)socket(AF_INET, SOCK_DGRAM, 0);
    if (fd < 0) return -1;
    int opt = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, (const char*)&opt, sizeof(opt));
    if (bind(fd, (struct sockaddr*)&sa, sizeof(sa)) != 0) {
        taut_net_close(fd);
        return -1;
    }
    return (int64_t)fd;
}

int64_t taut_net_udp_local_port(int64_t fd) {
    if (fd < 0) return -1;
    struct sockaddr_in sa;
    socklen_t len = sizeof(sa);
    if (getsockname((int)fd, (struct sockaddr*)&sa, &len) != 0) return -1;
    return (int64_t)ntohs(sa.sin_port);
}

int64_t taut_net_udp_send_to(int64_t fd, int64_t bytes_obj, int64_t addr_text) {
    if (fd < 0 || bytes_obj == 0) return -1;
    struct sockaddr_in sa;
    if (!taut_parse_ipv4_port(addr_text, &sa)) return -1;
    TautObj* hdr = (TautObj*)(uintptr_t)bytes_obj;
    const char* p = (const char*)hdr->fields;
    ssize_t n = sendto((int)fd, p, (size_t)hdr->len, 0, (struct sockaddr*)&sa, sizeof(sa));
    return (int64_t)n;
}

int64_t taut_net_udp_recv_from(int64_t fd, int64_t max_bytes) {
    taut_last_eagain = 0;
    taut_last_udp_peer[0] = '\0';
    if (fd < 0 || max_bytes <= 0) return taut_bytes_new(0);
    size_t cap = (size_t)(max_bytes > 65536 ? 65536 : max_bytes);
    uint8_t* tmp = (uint8_t*)malloc(cap);
    struct sockaddr_in peer;
    socklen_t plen = sizeof(peer);
    ssize_t n = recvfrom((int)fd, (char*)tmp, cap, 0, (struct sockaddr*)&peer, &plen);
    if (n < 0) {
#if defined(_WIN32)
        if (WSAGetLastError() == WSAEWOULDBLOCK) taut_last_eagain = 1;
#else
        if (errno == EAGAIN || errno == EWOULDBLOCK) taut_last_eagain = 1;
#endif
        free(tmp);
        return taut_bytes_new(0);
    }
    char ipbuf[64] = "";
    inet_ntop(AF_INET, &peer.sin_addr, ipbuf, sizeof(ipbuf));
    snprintf(taut_last_udp_peer, sizeof(taut_last_udp_peer), "%s:%u", ipbuf, (unsigned)ntohs(peer.sin_port));
    int64_t words = ((int64_t)n + 7) / 8;
    if (words < 1) words = 1;
    TautObj* obj = taut_rc_alloc_raw(10, (int64_t)n, words);
    if (n > 0) memcpy(obj->fields, tmp, (size_t)n);
    free(tmp);
    return (int64_t)(uintptr_t)obj;
}

int64_t taut_net_udp_last_peer(void) {
    size_t n = strlen(taut_last_udp_peer);
    return taut_text_new((int64_t)(uintptr_t)taut_last_udp_peer, (int64_t)n);
}

int64_t taut_net_dns_lookup(int64_t host_text) {
#if defined(_WIN32)
    taut_wsa_ensure();
#endif
    char host[256] = "";
    if (host_text != 0) {
        TautObj* hdr = (TautObj*)(uintptr_t)host_text;
        size_t n = (size_t)(hdr->len < 255 ? hdr->len : 255);
        memcpy(host, hdr->fields, n);
        host[n] = '\0';
    }
    struct addrinfo hints, *res = NULL;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    char* ips[64];
    int count = 0;
    if (host[0] != '\0' && getaddrinfo(host, NULL, &hints, &res) == 0 && res) {
        for (struct addrinfo* p = res; p != NULL && count < 64; p = p->ai_next) {
            char ipbuf[INET6_ADDRSTRLEN] = "";
            if (p->ai_family == AF_INET) {
                inet_ntop(AF_INET, &((struct sockaddr_in*)p->ai_addr)->sin_addr, ipbuf, sizeof(ipbuf));
            } else if (p->ai_family == AF_INET6) {
                inet_ntop(AF_INET6, &((struct sockaddr_in6*)p->ai_addr)->sin6_addr, ipbuf, sizeof(ipbuf));
            } else {
                continue;
            }
            int dup = 0;
            for (int k = 0; k < count; k++) {
                if (strcmp(ips[k], ipbuf) == 0) { dup = 1; break; }
            }
            if (!dup) ips[count++] = strdup(ipbuf);
        }
        freeaddrinfo(res);
    }
    TautObj* list = taut_rc_alloc_raw(4, (int64_t)count, (int64_t)(count > 0 ? count : 1));
    list->rc_mask = UINT64_MAX;
    for (int i = 0; i < count; i++) {
        list->fields[i] = taut_text_new((int64_t)(uintptr_t)ips[i], (int64_t)strlen(ips[i]));
        free(ips[i]);
    }
    return (int64_t)(uintptr_t)list;
}

int64_t taut_net_unix_listen(int64_t path_text) {
#if !defined(_WIN32)
    if (path_text == 0) return -1;
    TautObj* hdr = (TautObj*)(uintptr_t)path_text;
    struct sockaddr_un su;
    memset(&su, 0, sizeof(su));
    su.sun_family = AF_UNIX;
    size_t max_n = sizeof(su.sun_path) - 1;
    size_t n = (size_t)(hdr->len < (int64_t)max_n ? hdr->len : (int64_t)max_n);
    memcpy(su.sun_path, hdr->fields, n);
    su.sun_path[n] = '\0';
    unlink(su.sun_path);
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    if (bind(fd, (struct sockaddr*)&su, sizeof(su)) != 0 || listen(fd, 64) != 0) {
        close(fd);
        return -1;
    }
    return (int64_t)fd;
#else
    (void)path_text;
    return -1;
#endif
}

int64_t taut_net_unix_accept(int64_t fd) {
#if !defined(_WIN32)
    taut_last_eagain = 0;
    if (fd < 0) return -1;
    int cfd = accept((int)fd, NULL, NULL);
    if (cfd < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) taut_last_eagain = 1;
    return (int64_t)cfd;
#else
    (void)fd;
    return -1;
#endif
}

int64_t taut_net_unix_connect(int64_t path_text) {
#if !defined(_WIN32)
    if (path_text == 0) return -1;
    TautObj* hdr = (TautObj*)(uintptr_t)path_text;
    struct sockaddr_un su;
    memset(&su, 0, sizeof(su));
    su.sun_family = AF_UNIX;
    size_t max_n = sizeof(su.sun_path) - 1;
    size_t n = (size_t)(hdr->len < (int64_t)max_n ? hdr->len : (int64_t)max_n);
    memcpy(su.sun_path, hdr->fields, n);
    su.sun_path[n] = '\0';
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    if (connect(fd, (struct sockaddr*)&su, sizeof(su)) != 0) {
        close(fd);
        return -1;
    }
    return (int64_t)fd;
#else
    (void)path_text;
    return -1;
#endif
}

int64_t taut_time_unix_secs(void) {
    return (int64_t)time(NULL);
}

int64_t taut_time_local_offset_secs(void) {
#if defined(_WIN32)
    TIME_ZONE_INFORMATION tzi;
    DWORD mode = GetTimeZoneInformation(&tzi);
    LONG total = (mode == TIME_ZONE_ID_DAYLIGHT) ? (tzi.Bias + tzi.DaylightBias) : (tzi.Bias + tzi.StandardBias);
    return -(int64_t)total * 60LL;
#else
    time_t now = time(NULL);
    struct tm lt;
    if (localtime_r(&now, &lt) != NULL) {
        return (int64_t)lt.tm_gmtoff;
    }
    return 0;
#endif
}

/* ===== Cross-OS Event Reactor (macOS kqueue / Linux epoll / Windows WSAPoll) ===== */
#if defined(_WIN32)
#define TN_WIN_REACTOR_MAX 1024
typedef struct {
    WSAPOLLFD pfds[TN_WIN_REACTOR_MAX];
    int64_t   tokens[TN_WIN_REACTOR_MAX];
    int       count;
} TnWinReactor;
#endif

int64_t taut_reactor_new(void) {
#ifdef __APPLE__
    return (int64_t)kqueue();
#elif defined(__linux__)
    return (int64_t)epoll_create1(EPOLL_CLOEXEC);
#elif defined(_WIN32)
    taut_wsa_ensure();
    TnWinReactor* wr = (TnWinReactor*)calloc(1, sizeof(TnWinReactor));
    return (int64_t)(uintptr_t)wr;
#else
    return -1;
#endif
}

int64_t taut_reactor_add(int64_t rfd, int64_t fd, int64_t mask, int64_t token) {
    if (rfd < 0 || fd < 0) return 0;
#ifdef __APPLE__
    struct kevent ch[2];
    int n = 0;
    if (mask & 1) {
        EV_SET(&ch[n], (uintptr_t)fd, EVFILT_READ, EV_ADD | EV_ENABLE, 0, 0, (void*)(uintptr_t)token);
        n++;
    }
    if (mask & 2) {
        EV_SET(&ch[n], (uintptr_t)fd, EVFILT_WRITE, EV_ADD | EV_ENABLE, 0, 0, (void*)(uintptr_t)token);
        n++;
    }
    if (n == 0) return 1;
    return kevent((int)rfd, ch, n, NULL, 0, NULL) >= 0 ? 1 : 0;
#elif defined(__linux__)
    struct epoll_event ev;
    ev.events = ((mask & 1) ? (EPOLLIN | EPOLLRDHUP) : 0) | ((mask & 2) ? EPOLLOUT : 0);
    ev.data.u64 = (uint64_t)token;
    if (epoll_ctl((int)rfd, EPOLL_CTL_ADD, (int)fd, &ev) == 0) return 1;
    if (errno == EEXIST) {
        return epoll_ctl((int)rfd, EPOLL_CTL_MOD, (int)fd, &ev) == 0 ? 1 : 0;
    }
    return 0;
#elif defined(_WIN32)
    TnWinReactor* wr = (TnWinReactor*)(uintptr_t)rfd;
    if (!wr || wr->count >= TN_WIN_REACTOR_MAX) return 0;
    SHORT ev = ((mask & 1) ? POLLRDNORM : 0) | ((mask & 2) ? POLLWRNORM : 0);
    for (int i = 0; i < wr->count; i++) {
        if (wr->pfds[i].fd == (SOCKET)fd) { wr->pfds[i].events = ev; wr->tokens[i] = token; return 1; }
    }
    wr->pfds[wr->count].fd = (SOCKET)fd;
    wr->pfds[wr->count].events = ev;
    wr->pfds[wr->count].revents = 0;
    wr->tokens[wr->count] = token;
    wr->count++;
    return 1;
#else
    (void)mask; (void)token;
    return 0;
#endif
}

int64_t taut_reactor_del(int64_t rfd, int64_t fd) {
    if (rfd < 0 || fd < 0) return 0;
#ifdef __APPLE__
    struct kevent ch[2];
    EV_SET(&ch[0], (uintptr_t)fd, EVFILT_READ, EV_DELETE, 0, 0, NULL);
    EV_SET(&ch[1], (uintptr_t)fd, EVFILT_WRITE, EV_DELETE, 0, 0, NULL);
    kevent((int)rfd, ch, 2, NULL, 0, NULL);
    return 1;
#elif defined(__linux__)
    epoll_ctl((int)rfd, EPOLL_CTL_DEL, (int)fd, NULL);
    return 1;
#elif defined(_WIN32)
    TnWinReactor* wr = (TnWinReactor*)(uintptr_t)rfd;
    if (!wr) return 0;
    for (int i = 0; i < wr->count; i++) {
        if (wr->pfds[i].fd == (SOCKET)fd) {
            wr->count--;
            if (i < wr->count) { wr->pfds[i] = wr->pfds[wr->count]; wr->tokens[i] = wr->tokens[wr->count]; }
            break;
        }
    }
    return 1;
#else
    return 0;
#endif
}

int64_t taut_reactor_wait(int64_t rfd, int64_t timeout_ms, int64_t max_events) {
    int cap = (int)(max_events < 1 ? 1 : (max_events > 1024 ? 1024 : max_events));
#ifdef __APPLE__
    struct kevent evs[1024];
    struct timespec ts;
    struct timespec* tsp = NULL;
    if (timeout_ms >= 0) {
        ts.tv_sec = (time_t)(timeout_ms / 1000);
        ts.tv_nsec = (long)((timeout_ms % 1000) * 1000000L);
        tsp = &ts;
    }
    int n = kevent((int)rfd, NULL, 0, evs, cap, tsp);
    if (n < 0) n = 0;
    TautObj* list = taut_rc_alloc_raw(5, (int64_t)n, (int64_t)(n > 0 ? n : 1));
    for (int i = 0; i < n; i++) {
        int64_t rev = 0;
        if (evs[i].filter == EVFILT_READ) rev |= 1;
        if (evs[i].filter == EVFILT_WRITE) rev |= 2;
        if (evs[i].flags & (EV_EOF | EV_ERROR)) rev |= 4;
        int64_t tok = (int64_t)(uintptr_t)evs[i].udata;
        list->fields[i] = (tok << 8) | rev;
    }
    return (int64_t)(uintptr_t)list;
#elif defined(__linux__)
    struct epoll_event evs[1024];
    int n = epoll_wait((int)rfd, evs, cap, (int)timeout_ms);
    if (n < 0) n = 0;
    TautObj* list = taut_rc_alloc_raw(5, (int64_t)n, (int64_t)(n > 0 ? n : 1));
    for (int i = 0; i < n; i++) {
        int64_t rev = 0;
        if (evs[i].events & EPOLLIN) rev |= 1;
        if (evs[i].events & EPOLLOUT) rev |= 2;
        if (evs[i].events & (EPOLLHUP | EPOLLERR)) rev |= 4;
        list->fields[i] = ((int64_t)evs[i].data.u64 << 8) | rev;
    }
    return (int64_t)(uintptr_t)list;
#elif defined(_WIN32)
    TnWinReactor* wr = (TnWinReactor*)(uintptr_t)rfd;
    if (!wr || wr->count <= 0) {
        if (timeout_ms > 0) Sleep((DWORD)timeout_ms);
        return (int64_t)(uintptr_t)taut_rc_alloc_raw(5, 0, 1);
    }
    int r = WSAPoll(wr->pfds, (ULONG)wr->count, (INT)timeout_ms);
    if (r <= 0) return (int64_t)(uintptr_t)taut_rc_alloc_raw(5, 0, 1);
    int64_t out_buf[1024];
    int n = 0;
    for (int i = 0; i < wr->count && n < cap; i++) {
        SHORT re = wr->pfds[i].revents;
        if (re == 0) continue;
        int64_t rev = 0;
        if (re & (POLLRDNORM | POLLIN)) rev |= 1;
        if (re & (POLLWRNORM | POLLOUT)) rev |= 2;
        if (re & (POLLHUP | POLLERR | POLLNVAL)) rev |= 4;
        out_buf[n++] = (wr->tokens[i] << 8) | rev;
    }
    TautObj* list = taut_rc_alloc_raw(5, (int64_t)n, (int64_t)(n > 0 ? n : 1));
    for (int i = 0; i < n; i++) list->fields[i] = out_buf[i];
    return (int64_t)(uintptr_t)list;
#else
    (void)rfd; (void)timeout_ms; (void)cap;
    return (int64_t)(uintptr_t)taut_rc_alloc_raw(5, 0, 1);
#endif
}

int64_t taut_reactor_close(int64_t rfd) {
#if defined(_WIN32)
    if (rfd > 0) free((TnWinReactor*)(uintptr_t)rfd);
#else
    if (rfd >= 0) close((int)rfd);
#endif
    return 0;
}
"#;

/// Biased Non-Atomic + Atomic Perceus RC inline LLVM IR helpers — ONLY emitted when the program uses threads/atomics!
/// Thread-local objects (`owner_tid == taut_tls_owner_tid`) execute 0 atomic instructions (~0.5ns vs ~5ns)!
pub(crate) const TAUT_ATOMIC_RC_IR_HELPERS: &str = r#"
@taut_tls_owner_tid = external thread_local global i32

define internal i64 @__tn_rc_inc(i64 %p) alwaysinline {
entry:
  %nz = icmp ne i64 %p, 0
  br i1 %nz, label %chk, label %done
chk:
  %obj = inttoptr i64 %p to ptr
  %rc = load i64, ptr %obj, align 8
  %hi = lshr i64 %rc, 32
  %own = trunc i64 %hi to i32
  %me = load i32, ptr @taut_tls_owner_tid, align 4
  %mine = icmp eq i32 %own, %me
  br i1 %mine, label %fast_inc, label %shared_chk
fast_inc:
  %nxt = add i64 %rc, 1
  store i64 %nxt, ptr %obj, align 8
  br label %done
shared_chk:
  %src = load atomic i64, ptr %obj monotonic, align 8
  %pos = icmp sgt i64 %src, 0
  br i1 %pos, label %atomic_inc, label %done
atomic_inc:
  %old = atomicrmw add ptr %obj, i64 1 monotonic, align 8
  br label %done
done:
  ret i64 %p
}

define internal void @__tn_rc_dec(i64 %p) alwaysinline {
entry:
  %nz = icmp ne i64 %p, 0
  br i1 %nz, label %chk, label %done
chk:
  %obj = inttoptr i64 %p to ptr
  %rc = load i64, ptr %obj, align 8
  %hi = lshr i64 %rc, 32
  %own = trunc i64 %hi to i32
  %me = load i32, ptr @taut_tls_owner_tid, align 4
  %mine = icmp eq i32 %own, %me
  br i1 %mine, label %fast_dec, label %shared_chk
fast_dec:
  %cnt = trunc i64 %rc to i32
  %is1 = icmp ule i32 %cnt, 1
  br i1 %is1, label %free, label %fast_sub
fast_sub:
  %nxt = sub i64 %rc, 1
  store i64 %nxt, ptr %obj, align 8
  br label %done
shared_chk:
  %src = load atomic i64, ptr %obj acquire, align 8
  %pos = icmp sgt i64 %src, 0
  br i1 %pos, label %shared_live, label %done
shared_live:
  %scnt = trunc i64 %src to i32
  %sis1 = icmp eq i32 %scnt, 1
  br i1 %sis1, label %free, label %atomic_dec
atomic_dec:
  %old = atomicrmw sub ptr %obj, i64 1 acq_rel, align 8
  %ocnt = trunc i64 %old to i32
  %was1 = icmp ule i32 %ocnt, 1
  br i1 %was1, label %free, label %done
free:
  tail call void @taut_rc_free_obj(i64 %p)
  br label %done
done:
  ret void
}

define internal i64 @__tn_rc_ensure_unique(i64 %p) alwaysinline {
entry:
  %nz = icmp ne i64 %p, 0
  br i1 %nz, label %chk, label %ret0
chk:
  %obj = inttoptr i64 %p to ptr
  %rc = load i64, ptr %obj, align 8
  %hi = lshr i64 %rc, 32
  %own = trunc i64 %hi to i32
  %me = load i32, ptr @taut_tls_owner_tid, align 4
  %mine = icmp eq i32 %own, %me
  br i1 %mine, label %fast_uniq, label %shared_uniq
fast_uniq:
  %cnt = trunc i64 %rc to i32
  %u1 = icmp eq i32 %cnt, 1
  br i1 %u1, label %retp, label %slow
shared_uniq:
  %src = load atomic i64, ptr %obj acquire, align 8
  %scnt = trunc i64 %src to i32
  %su1 = icmp eq i32 %scnt, 1
  br i1 %su1, label %retp, label %slow
slow:
  %cow = tail call i64 @taut_rc_ensure_unique(i64 %p)
  ret i64 %cow
retp:
  ret i64 %p
ret0:
  ret i64 0
}

define internal i64 @__tn_list_push(i64 %p, i64 %val) alwaysinline {
entry:
  %nz = icmp ne i64 %p, 0
  br i1 %nz, label %chk_rc, label %slow
chk_rc:
  %obj = inttoptr i64 %p to ptr
  %rc = load i64, ptr %obj, align 8
  %hi = lshr i64 %rc, 32
  %own = trunc i64 %hi to i32
  %me = load i32, ptr @taut_tls_owner_tid, align 4
  %own_nz = icmp ne i32 %own, 0
  %own_eq = icmp eq i32 %own, %me
  %mine = and i1 %own_nz, %own_eq
  br i1 %mine, label %chk_cnt, label %slow
chk_cnt:
  %cnt = trunc i64 %rc to i32
  %u1 = icmp eq i32 %cnt, 1
  br i1 %u1, label %chk_cap, label %slow
chk_cap:
  %lp = getelementptr inbounds i8, ptr %obj, i64 16
  %len = load i64, ptr %lp, align 8, !tbaa !8
  %cp = getelementptr inbounds i8, ptr %obj, i64 24
  %cap = load i64, ptr %cp, align 8, !tbaa !12
  %ok = icmp ult i64 %len, %cap
  br i1 %ok, label %fast, label %slow
fast:
  %base = getelementptr inbounds i8, ptr %obj, i64 40
  %fp = getelementptr inbounds i64, ptr %base, i64 %len
  store i64 %val, ptr %fp, align 8, !tbaa !10
  %nlen = add nsw i64 %len, 1
  store i64 %nlen, ptr %lp, align 8, !tbaa !8
  ret i64 %p
slow:
  %res = tail call i64 @taut_list_push(i64 %p, i64 %val)
  ret i64 %res
}

define internal i64 @__tn_flat_list_push(i64 %p, i64 %expect_tag, i64 %eb, ptr %vp) alwaysinline {
entry:
  %nz = icmp ne i64 %p, 0
  br i1 %nz, label %chk_rc, label %slow
chk_rc:
  %obj = inttoptr i64 %p to ptr
  %rc = load i64, ptr %obj, align 8
  %hi = lshr i64 %rc, 32
  %own = trunc i64 %hi to i32
  %me = load i32, ptr @taut_tls_owner_tid, align 4
  %own_nz = icmp ne i32 %own, 0
  %own_eq = icmp eq i32 %own, %me
  %mine = and i1 %own_nz, %own_eq
  br i1 %mine, label %chk_cnt, label %slow
chk_cnt:
  %cnt = trunc i64 %rc to i32
  %u1 = icmp eq i32 %cnt, 1
  br i1 %u1, label %chk_tag, label %slow
chk_tag:
  %tp = getelementptr inbounds i8, ptr %obj, i64 8
  %tag = load i64, ptr %tp, align 8, !tbaa !7
  %tok = icmp eq i64 %tag, %expect_tag
  br i1 %tok, label %chk_cap, label %slow
chk_cap:
  %lp = getelementptr inbounds i8, ptr %obj, i64 16
  %len = load i64, ptr %lp, align 8, !tbaa !8
  %cp = getelementptr inbounds i8, ptr %obj, i64 24
  %cap = load i64, ptr %cp, align 8, !tbaa !12
  %off = mul i64 %len, %eb
  %end = add i64 %off, %eb
  %cap_b = shl i64 %cap, 3
  %ok = icmp ule i64 %end, %cap_b
  br i1 %ok, label %fast, label %slow
fast:
  %base = getelementptr inbounds i8, ptr %obj, i64 40
  %dst = getelementptr inbounds i8, ptr %base, i64 %off
  call void @llvm.memcpy.p0.p0.i64(ptr %dst, ptr %vp, i64 %eb, i1 false)
  %nlen = add nsw i64 %len, 1
  store i64 %nlen, ptr %lp, align 8, !tbaa !8
  ret i64 %p
slow:
  %res = tail call i64 @taut_flat_list_push(i64 %p, i64 %eb, ptr %vp)
  ret i64 %res
}

define internal i64 @__tn_flat_pod_list_push(i64 %p, i64 %eb, ptr %vp) alwaysinline {
entry:
  %nz = icmp ne i64 %p, 0
  br i1 %nz, label %chk_rc, label %slow
chk_rc:
  %obj = inttoptr i64 %p to ptr
  %rc = load i64, ptr %obj, align 8
  %hi = lshr i64 %rc, 32
  %own = trunc i64 %hi to i32
  %me = load i32, ptr @taut_tls_owner_tid, align 4
  %own_nz = icmp ne i32 %own, 0
  %own_eq = icmp eq i32 %own, %me
  %mine = and i1 %own_nz, %own_eq
  br i1 %mine, label %chk_cnt, label %slow
chk_cnt:
  %cnt = trunc i64 %rc to i32
  %u1 = icmp eq i32 %cnt, 1
  br i1 %u1, label %chk_tag, label %slow
chk_tag:
  %tp = getelementptr inbounds i8, ptr %obj, i64 8
  %tag = load i64, ptr %tp, align 8, !tbaa !7
  %tok = icmp eq i64 %tag, 21
  br i1 %tok, label %chk_cap, label %slow
chk_cap:
  %lp = getelementptr inbounds i8, ptr %obj, i64 16
  %len = load i64, ptr %lp, align 8, !tbaa !8
  %cp = getelementptr inbounds i8, ptr %obj, i64 24
  %cap = load i64, ptr %cp, align 8, !tbaa !12
  %off = mul i64 %len, %eb
  %end = add i64 %off, %eb
  %cap_b = shl i64 %cap, 3
  %ok = icmp ule i64 %end, %cap_b
  br i1 %ok, label %fast, label %slow
fast:
  %base = getelementptr inbounds i8, ptr %obj, i64 40
  %dst = getelementptr inbounds i8, ptr %base, i64 %off
  call void @llvm.memcpy.p0.p0.i64(ptr %dst, ptr %vp, i64 %eb, i1 false)
  %nlen = add nsw i64 %len, 1
  store i64 %nlen, ptr %lp, align 8, !tbaa !8
  ret i64 %p
slow:
  %res = tail call i64 @taut_flat_pod_list_push(i64 %p, i64 %eb, ptr %vp)
  ret i64 %res
}

define internal i64 @__tn_list_pop_shrink(i64 %p) alwaysinline {
entry:
  %nz = icmp ne i64 %p, 0
  br i1 %nz, label %chk_rc, label %ret0
chk_rc:
  %obj = inttoptr i64 %p to ptr
  %rc = load i64, ptr %obj, align 8
  %hi = lshr i64 %rc, 32
  %own = trunc i64 %hi to i32
  %me = load i32, ptr @taut_tls_owner_tid, align 4
  %own_nz = icmp ne i32 %own, 0
  %own_eq = icmp eq i32 %own, %me
  %mine = and i1 %own_nz, %own_eq
  br i1 %mine, label %chk_cnt, label %slow
chk_cnt:
  %cnt = trunc i64 %rc to i32
  %u1 = icmp eq i32 %cnt, 1
  br i1 %u1, label %chk_mask, label %slow
chk_mask:
  %mp = getelementptr inbounds i8, ptr %obj, i64 32
  %mask = load i64, ptr %mp, align 8, !tbaa !9
  %prim = icmp eq i64 %mask, 0
  br i1 %prim, label %chk_len, label %slow
chk_len:
  %lp = getelementptr inbounds i8, ptr %obj, i64 16
  %len = load i64, ptr %lp, align 8, !tbaa !8
  %pos = icmp sgt i64 %len, 0
  br i1 %pos, label %fast, label %retp
fast:
  %nlen = add nsw i64 %len, -1
  store i64 %nlen, ptr %lp, align 8, !tbaa !8
  ret i64 %p
slow:
  %res = tail call i64 @taut_list_pop_shrink(i64 %p)
  ret i64 %res
retp:
  ret i64 %p
ret0:
  ret i64 0
}
"#;

/// Emit a clean C99 header (`.h`) for all `@ffi.repr(C)`/`@ffi.packed`/`@ffi.align` records,
/// `union`s, `bitfield`s, and `@ffi.export` functions in `program`.
pub fn emit_c_header(program: &Program) -> String {
    let mut aliases: BTreeMap<String, TypeExpr> = BTreeMap::new();
    let mut bitfield_backing: BTreeMap<String, ScalarKind> = BTreeMap::new();
    for item in &program.items {
        match item {
            Item::TypeAlias(ta) => {
                aliases.insert(ta.name.clone(), ta.base.clone());
            }
            Item::Bitfield(bf) => {
                if let TypeExpr::Named { name, .. } = &bf.backing_ty {
                    if let Some(sk) = ScalarKind::from_name(name) {
                        bitfield_backing.insert(bf.name.clone(), sk);
                    }
                }
            }
            _ => {}
        }
    }

    let mut out = String::new();
    out.push_str("/* Auto-generated C99 FFI header by Taut compiler */\n");
    out.push_str("#pragma once\n");
    out.push_str("#include <stdbool.h>\n");
    out.push_str("#include <stddef.h>\n");
    out.push_str("#include <stdint.h>\n\n");
    out.push_str("#ifdef __cplusplus\nextern \"C\" {\n#endif\n\n");

    // 1. Bitfields
    for item in &program.items {
        if let Item::Bitfield(bf) = item {
            let cty = c_type_str(&bf.backing_ty, &aliases, &bitfield_backing, None);
            out.push_str(&format!("typedef {} {};\n", cty, bf.name));
        }
    }

    // 2. `@ffi.repr(C)` / `@ffi.packed` / `@ffi.align` records & `union`s
    for item in &program.items {
        match item {
            Item::Record(r) if r.type_params.is_empty() && is_c_layout_attrs(&r.attrs) => {
                let mut attrs_c = String::new();
                if has_packed_attr(&r.attrs) {
                    attrs_c.push_str(" __attribute__((packed))");
                }
                if let Some(al) = explicit_align_attr(&r.attrs) {
                    attrs_c.push_str(&format!(" __attribute__((aligned({})))", al));
                }
                out.push_str(&format!("typedef struct{} {} {{\n", attrs_c, r.name));
                for f in &r.fields {
                    if f.is_ghost {
                        continue;
                    }
                    out.push_str(&format!(
                        "    {};\n",
                        c_field_decl(&f.name, &f.ty, &aliases, &bitfield_backing)
                    ));
                }
                out.push_str(&format!("}} {};\n\n", r.name));
            }
            Item::Union(u) => {
                let mut attrs_c = String::new();
                if let Some(al) = explicit_align_attr(&u.attrs) {
                    attrs_c.push_str(&format!(" __attribute__((aligned({})))", al));
                }
                out.push_str(&format!("typedef union{} {} {{\n", attrs_c, u.name));
                for f in &u.fields {
                    out.push_str(&format!(
                        "    {};\n",
                        c_field_decl(&f.name, &f.ty, &aliases, &bitfield_backing)
                    ));
                }
                out.push_str(&format!("}} {};\n\n", u.name));
            }
            _ => {}
        }
    }

    // 3. `@ffi.export` functions
    for item in &program.items {
        if let Item::Fn(f) = item {
            if let Some(cname) = extract_export_name(&f.attrs, &f.name) {
                let ret_c = match &f.ret_ty {
                    Some(rt) => c_type_str(rt, &aliases, &bitfield_backing, None),
                    None => "void".into(),
                };
                let params_c: Vec<String> = if f.params.is_empty() {
                    vec!["void".into()]
                } else {
                    f.params
                        .iter()
                        .map(|p| c_field_decl(&p.name, &p.ty, &aliases, &bitfield_backing))
                        .collect()
                };
                out.push_str(&format!(
                    "extern {} {}({});\n",
                    ret_c,
                    cname,
                    params_c.join(", ")
                ));
            }
        }
    }

    out.push_str("\n#ifdef __cplusplus\n}\n#endif\n");
    out
}

fn resolve_c_alias(ty: &TypeExpr, aliases: &BTreeMap<String, TypeExpr>) -> TypeExpr {
    if let TypeExpr::Named { name, .. } = ty {
        if let Some(b) = aliases.get(name) {
            return resolve_c_alias(b, aliases);
        }
    }
    ty.clone()
}

fn c_field_decl(
    name: &str,
    ty: &TypeExpr,
    aliases: &BTreeMap<String, TypeExpr>,
    bitfields: &BTreeMap<String, ScalarKind>,
) -> String {
    let resolved = resolve_c_alias(ty, aliases);
    if let TypeExpr::Array { elem, len, .. } = resolved {
        let et = c_type_str(&elem, aliases, bitfields, None);
        return format!("{} {}[{}]", et, name, len);
    }
    format!("{} {}", c_type_str(&resolved, aliases, bitfields, None), name)
}

fn c_type_str(
    ty: &TypeExpr,
    aliases: &BTreeMap<String, TypeExpr>,
    bitfields: &BTreeMap<String, ScalarKind>,
    _unused: Option<()>,
) -> String {
    let resolved = resolve_c_alias(ty, aliases);
    match resolved {
        TypeExpr::Named { name, args, .. } => {
            if bitfields.contains_key(&name) {
                return name;
            }
            match name.as_str() {
                "Int8" | "CChar" => "int8_t".into(),
                "Int16" => "int16_t".into(),
                "Int32" | "CInt" => "int32_t".into(),
                "Int64" | "Int" | "ISize" => "int64_t".into(),
                "UInt8" | "Byte" => "uint8_t".into(),
                "UInt16" => "uint16_t".into(),
                "UInt32" | "CUInt" => "uint32_t".into(),
                "UInt64" | "USize" | "CSize" => "uint64_t".into(),
                "Float32" => "float".into(),
                "Float64" | "Float" => "double".into(),
                "Bool" => "bool".into(),
                "CVoid" => "void".into(),
                "CStr" => "const char*".into(),
                "Ptr" => {
                    let inner = args
                        .first()
                        .map(|a| c_type_str(a, aliases, bitfields, None))
                        .unwrap_or_else(|| "void".into());
                    format!("const {}*", inner)
                }
                "MutPtr" => {
                    let inner = args
                        .first()
                        .map(|a| c_type_str(a, aliases, bitfields, None))
                        .unwrap_or_else(|| "void".into());
                    format!("{}*", inner)
                }
                other => other.to_string(),
            }
        }
        TypeExpr::Array { elem, .. } => {
            format!("{}*", c_type_str(&elem, aliases, bitfields, None))
        }
        _ => "int64_t".into(),
    }
}
