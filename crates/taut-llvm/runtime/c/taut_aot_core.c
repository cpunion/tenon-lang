/* ===== Taut LLVM AOT Runtime Extensions (appended after crates/taut-rt/c/taut_perceus_core.c) ===== */

typedef struct {
    const char* fn_name;
    const char* file;
    int64_t line;
} TautTraceFrame;


#ifdef TAUT_RT_MINIMAL_SIZE
void taut_trace_push(int64_t fn_name_ptr, int64_t file_ptr, int64_t line) {
    (void)fn_name_ptr; (void)file_ptr; (void)line;
}
void taut_trace_pop(void) {}
static void taut_print_backtrace(void) {}
#else
static TAUT_TLS TautTraceFrame g_tn_trace_stack[256];
static TAUT_TLS int g_tn_trace_depth = 0;

void taut_trace_push(int64_t fn_name_ptr, int64_t file_ptr, int64_t line) {
    if (g_tn_trace_depth >= 0 && g_tn_trace_depth < 256) {
        g_tn_trace_stack[g_tn_trace_depth].fn_name = (const char*)(uintptr_t)fn_name_ptr;
        g_tn_trace_stack[g_tn_trace_depth].file = (const char*)(uintptr_t)file_ptr;
        g_tn_trace_stack[g_tn_trace_depth].line = line;
    }
    g_tn_trace_depth++;
}

void taut_trace_pop(void) {
    if (g_tn_trace_depth > 0) g_tn_trace_depth--;
}

static void taut_print_backtrace(void) {
    int n = g_tn_trace_depth < 256 ? g_tn_trace_depth : 256;
    if (n > 0) {
        fprintf(stderr, "stack backtrace:\n");
        for (int idx = 0, i = n - 1; i >= 0; i--, idx++) {
            const char* fn = g_tn_trace_stack[i].fn_name ? g_tn_trace_stack[i].fn_name : "<unknown>";
            const char* fi = g_tn_trace_stack[i].file ? g_tn_trace_stack[i].file : "<unknown>";
            fprintf(stderr, "  %2d: %s (%s:%lld)\n", idx, fn, fi, (long long)g_tn_trace_stack[i].line);
        }
        return;
    }
#ifdef TAUT_HAVE_EXECINFO
    void* addrs[64];
    int frames = backtrace(addrs, 64);
    if (frames > 0) {
        char** syms = backtrace_symbols(addrs, frames);
        if (syms) {
            fprintf(stderr, "stack backtrace:\n");
            for (int i = 0; i < frames; i++) {
                fprintf(stderr, "  %2d: %s\n", i, syms[i]);
            }
            free(syms);
        }
    }
#endif
}
#endif

int64_t taut_rt_panic(int64_t msg_obj, int64_t file_ptr, int64_t line) {
    const char* file = file_ptr ? (const char*)(uintptr_t)file_ptr : "<unknown>";
    if (msg_obj != 0) {
        TautObj* s = (TautObj*)(uintptr_t)msg_obj;
        fprintf(stderr, "TAUT PANIC: %.*s at %s:%lld\n", (int)s->len, (const char*)s->fields, file, (long long)line);
    } else {
        fprintf(stderr, "TAUT PANIC at %s:%lld\n", file, (long long)line);
    }
    taut_print_backtrace();
    fflush(stderr);
    exit(101);
    return 0;
}

void taut_rt_assert_fail(int64_t line) {
#ifdef TAUT_RT_MINIMAL_SIZE
    const char* file = "<unknown>";
#else
    const char* file = (g_tn_trace_depth > 0 && g_tn_trace_depth <= 256 && g_tn_trace_stack[g_tn_trace_depth - 1].file)
        ? g_tn_trace_stack[g_tn_trace_depth - 1].file
        : "<unknown>";
#endif
    fprintf(stderr, "TAUT ASSERTION FAILED at %s:%lld\n", file, (long long)line);
    taut_print_backtrace();
    fflush(stderr);
    exit(1);
}

void taut_rt_overflow_trap(int64_t line) {
#ifdef TAUT_RT_MINIMAL_SIZE
    const char* file = "<unknown>";
#else
    const char* file = (g_tn_trace_depth > 0 && g_tn_trace_depth <= 256 && g_tn_trace_stack[g_tn_trace_depth - 1].file)
        ? g_tn_trace_stack[g_tn_trace_depth - 1].file
        : "<unknown>";
#endif
    fprintf(stderr, "TAUT INTEGER OVERFLOW TRAP at %s:%lld\n", file, (long long)line);
    taut_print_backtrace();
    fflush(stderr);
    exit(1);
}

int64_t taut_tg_host_unsupported(int64_t op_name_obj) {
    TautObj* s = (TautObj*)(uintptr_t)op_name_obj;
    if (s && s->len > 0) {
        fprintf(stderr, "TAUT RUNTIME ERROR: GPU tensor primitive `%.*s` has no equivalent CPU host implementation (execute on GPU via shader export/dispatch, not host fallback)\n", (int)s->len, (const char*)s->fields);
    } else {
        fprintf(stderr, "TAUT RUNTIME ERROR: GPU tensor primitive has no equivalent CPU host implementation (execute on GPU via shader export/dispatch, not host fallback)\n");
    }
    fflush(stderr);
    exit(1);
    return 0;
}

int64_t taut_rt_print_int(int64_t v) {
    printf("%lld\n", (long long)v);
    fflush(stdout);
    return v;
}

int64_t taut_rt_print_float(int64_t bits) {
    union { double d; int64_t i; } u;
    u.i = bits;
    double d = (u.d == 0.0) ? 0.0 : u.d;
    printf("%.15g\n", d);
    fflush(stdout);
    return 0;
}

int64_t taut_rt_print_bool(int64_t v) {
    fputs(v ? "true\n" : "false\n", stdout);
    fflush(stdout);
    return 0;
}

int64_t taut_rt_print_text(int64_t s) {
    if (s != 0) {
        TautObj* hdr = (TautObj*)(uintptr_t)s;
        if (hdr->len > 0) {
            fwrite((const void*)hdr->fields, 1, (size_t)hdr->len, stdout);
        }
    }
    fputc('\n', stdout);
    fflush(stdout);
    return 0;
}

int64_t taut_rt_print_int_part(int64_t v) {
    printf("%lld ", (long long)v);
    return v;
}

int64_t taut_rt_print_float_part(int64_t bits) {
    union { double d; int64_t i; } u;
    u.i = bits;
    double d = (u.d == 0.0) ? 0.0 : u.d;
    printf("%.15g ", d);
    return 0;
}

int64_t taut_rt_print_bool_part(int64_t v) {
    fputs(v ? "true " : "false ", stdout);
    return 0;
}

int64_t taut_rt_print_text_part(int64_t s) {
    if (s != 0) {
        TautObj* hdr = (TautObj*)(uintptr_t)s;
        if (hdr->len > 0) {
            fwrite((const void*)hdr->fields, 1, (size_t)hdr->len, stdout);
        }
    }
    fputc(' ', stdout);
    return 0;
}

int64_t taut_byte_at(int64_t s, int64_t idx) {
    if (s == 0 || idx < 0) return -1;
    TautObj* hdr = (TautObj*)(uintptr_t)s;
    if (idx >= hdr->len) return -1;
    return (int64_t)((const uint8_t*)hdr->fields)[idx];
}

int64_t taut_str_slice(int64_t s, int64_t start, int64_t end) {
    if (s == 0) return taut_text_new(0, 0);
    TautObj* hdr = (TautObj*)(uintptr_t)s;
    int64_t len = hdr->len;
    int64_t st = start < 0 ? 0 : (start > len ? len : start);
    int64_t en = end < 0 ? 0 : (end > len ? len : end);
    if (st >= en) return taut_text_new(0, 0);
    const uint8_t* base = (const uint8_t*)hdr->fields;
    return taut_text_new((int64_t)(uintptr_t)(base + st), en - st);
}

int64_t taut_byte_to_text(int64_t b) {
    uint8_t ch = (uint8_t)(b & 0xFF);
    return taut_text_new((int64_t)(uintptr_t)&ch, 1);
}

int64_t taut_str_concat(int64_t a, int64_t b) {
    int64_t la = a ? ((TautObj*)(uintptr_t)a)->len : 0;
    int64_t lb = b ? ((TautObj*)(uintptr_t)b)->len : 0;
    int64_t total = la + lb;
    int64_t words = (total + 8) / 8;
    if (words < 1) words = 1;
    TautObj* obj = taut_rc_alloc_raw(5, total, words);
    uint8_t* dst = (uint8_t*)obj->fields;
    if (la > 0) memcpy(dst, (const void*)((TautObj*)(uintptr_t)a)->fields, (size_t)la);
    if (lb > 0) memcpy(dst + la, (const void*)((TautObj*)(uintptr_t)b)->fields, (size_t)lb);
    dst[total] = 0;
    return (int64_t)(uintptr_t)obj;
}

int64_t taut_int_to_float(int64_t v) {
    union { double d; int64_t i; } u;
    u.d = (double)v;
    return u.i;
}

int64_t taut_float_to_int(int64_t bits) {
    union { double d; int64_t i; } u;
    u.i = bits;
    return (int64_t)u.d;
}

int64_t taut_float_to_text(int64_t bits) {
    union { double d; int64_t i; } u;
    u.i = bits;
    double d = (u.d == 0.0) ? 0.0 : u.d;
    char buf[64];
    int n = snprintf(buf, sizeof(buf), "%.15g", d);
    if (n < 0) n = 0;
    if (n >= (int)sizeof(buf)) n = (int)sizeof(buf) - 1;
    return taut_text_new((int64_t)(uintptr_t)buf, (int64_t)n);
}

int64_t taut_parse_float(int64_t s) {
    union { double d; int64_t i; } u;
    if (s == 0) { u.d = NAN; return u.i; }
    TautObj* hdr = (TautObj*)(uintptr_t)s;
    size_t n = (size_t)hdr->len;
    char tmp[128];
    char* buf = n < sizeof(tmp) ? tmp : (char*)malloc(n + 1);
    if (n > 0) memcpy(buf, (const void*)hdr->fields, n);
    buf[n] = '\0';
    char* end = NULL;
    double v = strtod(buf, &end);
    while (end && (*end == ' ' || *end == '\t' || *end == '\n' || *end == '\r')) end++;
    int ok = (end != buf && end && *end == '\0');
    if (buf != tmp) free(buf);
    u.d = ok ? v : NAN;
    return u.i;
}

int64_t taut_float_is_nan(int64_t bits) {
    union { double d; int64_t i; } u;
    u.i = bits;
    return isnan(u.d) ? 1 : 0;
}

int64_t taut_float_is_finite(int64_t bits) {
    union { double d; int64_t i; } u;
    u.i = bits;
    return isfinite(u.d) ? 1 : 0;
}

int64_t taut_float_bits(int64_t bits) {
    union { double d; int64_t i; } u;
    u.i = bits;
    if (u.d == 0.0) { u.d = 0.0; return u.i; }
    return bits;
}

typedef struct {
    uint8_t* data;
    size_t len;
    size_t cap;
    uint8_t inline_buf[128];
} TautBuf;

#if defined(TAUT_THREAD_SAFE) && !defined(TAUT_LLI_MODE)
static TAUT_TLS TautBuf* g_buf_cache = NULL;
#else
static TautBuf* g_buf_cache = NULL;
#endif

int64_t taut_buf_new(void) {
    TautBuf* b;
#if defined(TAUT_THREAD_SAFE) && defined(TAUT_LLI_MODE)
    b = __atomic_exchange_n(&g_buf_cache, NULL, __ATOMIC_ACQ_REL);
    if (!b) b = (TautBuf*)malloc(sizeof(TautBuf));
#else
    if (g_buf_cache) {
        b = g_buf_cache;
        g_buf_cache = NULL;
    } else {
        b = (TautBuf*)malloc(sizeof(TautBuf));
    }
#endif
    b->data = b->inline_buf;
    b->cap = sizeof(b->inline_buf);
    b->len = 0;
    return (int64_t)(uintptr_t)b;
}

__attribute__((noinline))
static void taut_buf_grow(TautBuf* b, size_t need) {
    size_t nc = b->cap * 2;
    while (nc < need) nc *= 2;
    if (b->data == b->inline_buf) {
        uint8_t* heap = (uint8_t*)malloc(nc);
        if (b->len > 0) memcpy(heap, b->inline_buf, b->len);
        b->data = heap;
    } else {
        b->data = (uint8_t*)realloc(b->data, nc);
    }
    b->cap = nc;
}

int64_t taut_buf_push_str(int64_t h, int64_t s) {
    if (__builtin_expect(h == 0 || s == 0, 0)) return 0;
    TautBuf* b = (TautBuf*)(uintptr_t)h;
    TautObj* hdr = (TautObj*)(uintptr_t)s;
    size_t n = (size_t)hdr->len;
    if (n > 0) {
        if (__builtin_expect(b->len + n > b->cap, 0)) taut_buf_grow(b, b->len + n);
        memcpy(b->data + b->len, (const void*)hdr->fields, n);
        b->len += n;
    }
    return (int64_t)b->len;
}

int64_t taut_buf_push_slice(int64_t h, int64_t s, int64_t start, int64_t end) {
    if (__builtin_expect(h == 0 || s == 0, 0)) return 0;
    TautBuf* b = (TautBuf*)(uintptr_t)h;
    TautObj* hdr = (TautObj*)(uintptr_t)s;
    int64_t slen = hdr->len;
    int64_t st = start < 0 ? 0 : (start > slen ? slen : start);
    int64_t en = end < 0 ? 0 : (end > slen ? slen : end);
    if (en > st) {
        size_t n = (size_t)(en - st);
        if (__builtin_expect(b->len + n > b->cap, 0)) taut_buf_grow(b, b->len + n);
        memcpy(b->data + b->len, (const uint8_t*)hdr->fields + st, n);
        b->len += n;
    }
    return (int64_t)b->len;
}

int64_t taut_buf_push_byte(int64_t h, int64_t byte_val) {
    if (__builtin_expect(h == 0, 0)) return 0;
    TautBuf* b = (TautBuf*)(uintptr_t)h;
    if (__builtin_expect(b->len + 1 > b->cap, 0)) taut_buf_grow(b, b->len + 1);
    b->data[b->len++] = (uint8_t)(byte_val & 0xFF);
    return (int64_t)b->len;
}

int64_t taut_buf_finish(int64_t h) {
    if (__builtin_expect(h == 0, 0)) return taut_text_new(0, 0);
    TautBuf* b = (TautBuf*)(uintptr_t)h;
    int64_t res = taut_text_new((int64_t)(uintptr_t)b->data, (int64_t)b->len);
    if (b->data != b->inline_buf) free(b->data);
#if defined(TAUT_THREAD_SAFE) && defined(TAUT_LLI_MODE)
    TautBuf* prev = __atomic_exchange_n(&g_buf_cache, b, __ATOMIC_ACQ_REL);
    if (prev) free(prev);
#else
    if (!g_buf_cache) {
        g_buf_cache = b;
    } else {
        free(b);
    }
#endif
    return res;
}

int64_t taut_flat_list_filled(int64_t len, int64_t elem_bytes, const void* init_ptr) {
    int64_t n = len < 0 ? 0 : len;
    int64_t tag = (elem_bytes == 2) ? 20 : ((elem_bytes == 4) ? 19 : ((elem_bytes == 16) ? 17 : 18));
    int64_t pad = (tag == 17 || tag == 18) ? 3 : 0;
    int64_t total_bytes = n * elem_bytes;
    int64_t words = (total_bytes + 7) / 8;
    if (words < 4) words = 4;
    TautObj* fresh = taut_rc_alloc_raw(tag, n, words);
    uint8_t* dst = (uint8_t*)(fresh->fields + pad);
    if (init_ptr == NULL) {
        if (total_bytes > 0) memset(dst, 0, (size_t)total_bytes);
    } else {
        for (int64_t i = 0; i < n; i++) {
            memcpy(dst + (size_t)(i * elem_bytes), init_ptr, (size_t)elem_bytes);
        }
    }
    return (int64_t)(uintptr_t)fresh;
}

int64_t taut_flat_list_push(int64_t ptr, int64_t elem_bytes, const void* val_ptr) {
    int64_t tag = (elem_bytes == 2) ? 20 : ((elem_bytes == 4) ? 19 : ((elem_bytes == 16) ? 17 : 18));
    int64_t pad = (tag == 17 || tag == 18) ? 3 : 0;
    if (ptr == 0) {
        return taut_flat_list_filled(1, elem_bytes, val_ptr);
    }
    TautObj* obj = (TautObj*)(uintptr_t)ptr;
    if (obj->tag != tag && obj->len == 0) {
        taut_rc_dec(ptr);
        return taut_flat_list_filled(1, elem_bytes, val_ptr);
    }
    int64_t old_len = obj->len;
    int64_t cap_elems = (obj->cap * 8) / elem_bytes;
#ifdef TAUT_THREAD_SAFE
    int is_uniq = taut_rc_is_unique_mt(obj);
    int shared = !is_uniq;
    int can_realloc = (obj->rc > 0 && is_uniq);
#else
    int shared = obj->rc > 1;
    int can_realloc = (obj->rc == 1);
#endif
    if (!shared && old_len < cap_elems) {
        g_reuse++;
        memcpy((uint8_t*)(obj->fields + pad) + (size_t)(old_len * elem_bytes), val_ptr, (size_t)elem_bytes);
        obj->len = old_len + 1;
        return ptr;
    }
    int64_t new_elems = (old_len >= cap_elems) ? (cap_elems * 2) : (old_len + 4);
    if (new_elems < old_len + 1) new_elems = old_len + 1;
    if (new_elems < 4) new_elems = 4;
    int64_t new_words = (new_elems * elem_bytes + 7) / 8;
    if (can_realloc && pad == 0) {
        TautObj* grown = (TautObj*)realloc(obj, sizeof(TautObj) + (size_t)new_words * sizeof(int64_t));
        if (!grown) abort();
        grown->cap = new_words;
        memcpy((uint8_t*)grown->fields + (size_t)(old_len * elem_bytes), val_ptr, (size_t)elem_bytes);
        grown->len = old_len + 1;
        g_reuse++;
        return (int64_t)(uintptr_t)grown;
    }
    TautObj* fresh = taut_rc_alloc_raw(tag, old_len + 1, new_words);
    if (old_len > 0) {
        memcpy(fresh->fields + pad, obj->fields + pad, (size_t)(old_len * elem_bytes));
    }
    memcpy((uint8_t*)(fresh->fields + pad) + (size_t)(old_len * elem_bytes), val_ptr, (size_t)elem_bytes);
    if (shared) g_cow++; else g_reuse++;
    taut_rc_dec(ptr);
    return (int64_t)(uintptr_t)fresh;
}

int64_t taut_flat_pod_list_filled(int64_t len, int64_t elem_bytes, const void* init_ptr) {
    int64_t n = len < 0 ? 0 : len;
    int64_t total_bytes = n * elem_bytes;
    int64_t words = (total_bytes + 7) / 8;
    int64_t min_words = (4 * elem_bytes + 7) / 8;
    if (min_words < 4) min_words = 4;
    if (words < min_words) words = min_words;
    TautObj* fresh = taut_rc_alloc_raw(21, n, words);
    uint8_t* dst = (uint8_t*)(fresh->fields + 3);
    if (init_ptr == NULL) {
        if (total_bytes > 0) memset(dst, 0, (size_t)total_bytes);
    } else {
        for (int64_t i = 0; i < n; i++) {
            memcpy(dst + (size_t)(i * elem_bytes), init_ptr, (size_t)elem_bytes);
        }
    }
    return (int64_t)(uintptr_t)fresh;
}

int64_t taut_flat_pod_list_push(int64_t ptr, int64_t elem_bytes, const void* val_ptr) {
    if (ptr == 0) {
        return taut_flat_pod_list_filled(1, elem_bytes, val_ptr);
    }
    TautObj* obj = (TautObj*)(uintptr_t)ptr;
    if (obj->tag != 21 && obj->len == 0) {
        taut_rc_dec(ptr);
        return taut_flat_pod_list_filled(1, elem_bytes, val_ptr);
    }
    int64_t old_len = obj->len;
    int64_t cap_elems = (obj->cap * 8) / elem_bytes;
#ifdef TAUT_THREAD_SAFE
    int is_uniq = taut_rc_is_unique_mt(obj);
    int shared = !is_uniq;
    int can_realloc = (obj->rc > 0 && is_uniq);
#else
    int shared = obj->rc > 1;
    int can_realloc = (obj->rc == 1);
#endif
    if (!shared && old_len < cap_elems) {
        g_reuse++;
        memcpy((uint8_t*)(obj->fields + 3) + (size_t)(old_len * elem_bytes), val_ptr, (size_t)elem_bytes);
        obj->len = old_len + 1;
        return ptr;
    }
    int64_t new_elems = (old_len >= cap_elems) ? (cap_elems * 2) : (old_len + 4);
    if (new_elems < old_len + 1) new_elems = old_len + 1;
    if (new_elems < 4) new_elems = 4;
    int64_t new_words = (new_elems * elem_bytes + 7) / 8;
    if (can_realloc) {
        TautObj* grown = (TautObj*)realloc(obj, sizeof(TautObj) + (size_t)(new_words + 3) * sizeof(int64_t));
        if (!grown) abort();
        grown->cap = new_words;
        memcpy((uint8_t*)(grown->fields + 3) + (size_t)(old_len * elem_bytes), val_ptr, (size_t)elem_bytes);
        grown->len = old_len + 1;
        g_reuse++;
        return (int64_t)(uintptr_t)grown;
    }
    TautObj* fresh = taut_rc_alloc_raw(21, old_len + 1, new_words);
    if (old_len > 0) {
        memcpy(fresh->fields + 3, obj->fields + 3, (size_t)(old_len * elem_bytes));
    }
    memcpy((uint8_t*)(fresh->fields + 3) + (size_t)(old_len * elem_bytes), val_ptr, (size_t)elem_bytes);
    if (shared) g_cow++; else g_reuse++;
    taut_rc_dec(ptr);
    return (int64_t)(uintptr_t)fresh;
}

extern int64_t taut_fn_main(void);
