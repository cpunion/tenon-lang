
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
