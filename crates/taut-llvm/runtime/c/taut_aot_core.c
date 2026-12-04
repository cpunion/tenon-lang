
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if (defined(__APPLE__) || defined(__linux__)) && !defined(TAUT_LLI_MODE) && !defined(TAUT_RT_MINIMAL_SIZE)
#  include <execinfo.h>
#  define TAUT_HAVE_EXECINFO 1
#endif
#ifdef TAUT_THREAD_SAFE
#  if defined(_WIN32)
#    ifndef TAUT_WIN_PTHREAD_COMPAT
#      define TAUT_WIN_PTHREAD_COMPAT 1
#      ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#      endif
#      include <windows.h>
typedef HANDLE pthread_t;
typedef SRWLOCK pthread_mutex_t;
#      define PTHREAD_MUTEX_INITIALIZER SRWLOCK_INIT
typedef CONDITION_VARIABLE pthread_cond_t;
typedef INIT_ONCE pthread_once_t;
#      define PTHREAD_ONCE_INIT INIT_ONCE_STATIC_INIT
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
static inline int pthread_detach(pthread_t th) {
    if (th) CloseHandle(th);
    return 0;
}
static inline int pthread_mutex_init(pthread_mutex_t* m, const void* a) { (void)a; InitializeSRWLock(m); return 0; }
static inline int pthread_mutex_destroy(pthread_mutex_t* m) { (void)m; return 0; }
static inline int pthread_mutex_lock(pthread_mutex_t* m) { AcquireSRWLockExclusive(m); return 0; }
static inline int pthread_mutex_unlock(pthread_mutex_t* m) { ReleaseSRWLockExclusive(m); return 0; }
static inline int pthread_cond_init(pthread_cond_t* c, const void* a) { (void)a; InitializeConditionVariable(c); return 0; }
static inline int pthread_cond_destroy(pthread_cond_t* c) { (void)c; return 0; }
static inline int pthread_cond_wait(pthread_cond_t* c, pthread_mutex_t* m) { SleepConditionVariableSRW(c, m, INFINITE, 0); return 0; }
static inline int pthread_cond_signal(pthread_cond_t* c) { WakeConditionVariable(c); return 0; }
static inline int pthread_cond_broadcast(pthread_cond_t* c) { WakeAllConditionVariable(c); return 0; }
static BOOL CALLBACK taut_win_once_trampoline(PINIT_ONCE o, PVOID param, PVOID* ctx) {
    (void)o; (void)ctx;
    void (*fn)(void) = (void (*)(void))param;
    if (fn) fn();
    return TRUE;
}
static inline int pthread_once(pthread_once_t* once, void (*fn)(void)) {
    return InitOnceExecuteOnce(once, taut_win_once_trampoline, (PVOID)(uintptr_t)fn, NULL) ? 0 : -1;
}
static inline int pthread_key_create(pthread_key_t* k, void (*dtor)(void*)) {
#      if defined(_WIN64)
    DWORD id = FlsAlloc((PFLS_CALLBACK_FUNCTION)(uintptr_t)dtor);
    if (id == FLS_OUT_OF_INDEXES) return -1;
#      else
    (void)dtor;
    DWORD id = TlsAlloc();
    if (id == TLS_OUT_OF_INDEXES) return -1;
#      endif
    k->idx = id;
    return 0;
}
static inline void* pthread_getspecific(pthread_key_t k) {
#      if defined(_WIN64)
    return FlsGetValue(k.idx);
#      else
    return TlsGetValue(k.idx);
#      endif
}
static inline int pthread_setspecific(pthread_key_t k, const void* val) {
#      if defined(_WIN64)
    return FlsSetValue(k.idx, (PVOID)(uintptr_t)val) ? 0 : -1;
#      else
    return TlsSetValue(k.idx, (LPVOID)(uintptr_t)val) ? 0 : -1;
#      endif
}
static inline int sched_yield(void) { SwitchToThread(); return 0; }
#    endif
#  else
#    include <pthread.h>
#  endif
#endif
#if defined(_WIN32) && !defined(_MSC_VER)
/* MSVC-targeted .obj references _fltused from msvcrt; provide it for MinGW/zig cc toolchains. */
int _fltused = 1;
#endif

typedef struct {
    int64_t rc;
    int64_t tag;
    int64_t len;
    int64_t cap;
    uint64_t rc_mask;
    int64_t fields[];
} TautObj;

#define TAUT_RC_MASK_OVERFLOW (UINT64_MAX - 1ULL)

static inline int taut_rc_slot_is_rc(const TautObj* obj, int64_t idx) {
    uint64_t mask = obj->rc_mask;
    if (__builtin_expect(mask == 0, 1)) return 0;
    if (mask == UINT64_MAX) return 1;
    if (__builtin_expect(mask == TAUT_RC_MASK_OVERFLOW, 0)) {
        const uint64_t* bm = (const uint64_t*)(uintptr_t)obj->fields[obj->len];
        if (!bm) return 0;
        return ((bm[(size_t)idx >> 6] >> ((size_t)idx & 63u)) & 1ULL) != 0;
    }
    return idx < 64 && ((mask & (1ULL << idx)) != 0);
}

static int64_t g_live = 0;
static int64_t g_allocs = 0;
static int64_t g_reuse = 0;
static int64_t g_cow = 0;
static int64_t g_polls = 0;
static int64_t g_suspends = 0;

typedef struct {
    const char* fn_name;
    const char* file;
    int64_t line;
} TautTraceFrame;

#if defined(TAUT_LLI_MODE) || !defined(TAUT_THREAD_SAFE)
#  define TAUT_TLS
#elif defined(_MSC_VER)
#  define TAUT_TLS __declspec(thread)
#else
#  define TAUT_TLS _Thread_local
#endif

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

#define TAUT_FREELIST_MAX_CAP 8
#define TAUT_FREELIST_LIMIT 512

static TautObj* g_freelist[TAUT_FREELIST_MAX_CAP + 1] = {0};
static int g_freelist_len[TAUT_FREELIST_MAX_CAP + 1] = {0};

/* Tier-2 Chunked 64 KiB Slab Arena (ADR-0001 D09: `@mem.arena` zero-malloc bulk scope) */
#define TAUT_ARENA_SLAB_SIZE 65536
typedef struct TautSlab {
    struct TautSlab* prev;
    size_t used;
    size_t cap;
    uint8_t data[];
} TautSlab;

typedef struct {
    TautSlab* slab;
    size_t used;
} TautArenaMark;

static TautSlab* g_arena_slab = NULL;
static int g_arena_depth = 0;
static TautArenaMark g_arena_marks[64];

static TautSlab* taut_slab_new(size_t min_bytes, TautSlab* prev) {
    size_t cap = min_bytes > TAUT_ARENA_SLAB_SIZE ? min_bytes : TAUT_ARENA_SLAB_SIZE;
    TautSlab* s = (TautSlab*)malloc(sizeof(TautSlab) + cap);
    if (!s) abort();
    s->prev = prev;
    s->used = 0;
    s->cap = cap;
    return s;
}

#ifdef TAUT_THREAD_SAFE
/* ===== Lock-Free Per-Thread Perceus Heap Cache + Central Batch Pool (tcmalloc/mcache pattern) ===== */
#define TAUT_MT_MAX_CACHES  256
#define TAUT_MT_BATCH_SZ    32
#define TAUT_MT_CACHE_HI    64
#define TAUT_MT_CENTRAL_MAX 128

typedef struct TautBatchNode {
    struct TautBatchNode* next_batch;
    TautObj* list_head;
    int count;
} TautBatchNode;

typedef struct __attribute__((aligned(64))) {
    TautObj* freelist[TAUT_FREELIST_MAX_CAP + 1];
    int freelist_len[TAUT_FREELIST_MAX_CAP + 1];
    int64_t live_delta;
    int64_t allocs_delta;
    uint32_t owner_tid;
    TautSlab* arena_slab;
    int arena_depth;
    TautArenaMark arena_marks[64];
} TautMtCache;

/* Exported 1-cycle TLS owner ID for Biased Non-Atomic Perceus RC (0x7FFFFFFF = uninit, 0 = shared/atomic!) */
__thread uint32_t taut_tls_owner_tid = 0x7FFFFFFFu;
static __thread TautMtCache* g_tn_tls_cache = NULL;

static TautMtCache* g_mt_caches[TAUT_MT_MAX_CACHES];
static volatile int g_mt_cache_count = 0;
static pthread_key_t g_mt_cache_key;
static pthread_once_t g_mt_cache_once = PTHREAD_ONCE_INIT;

typedef struct __attribute__((aligned(64))) {
    pthread_mutex_t mu;
    TautObj* batches[TAUT_MT_CENTRAL_MAX];
    int counts[TAUT_MT_CENTRAL_MAX];
    int n_batches;
} TautCentralBin;

static TautCentralBin g_mt_central[TAUT_FREELIST_MAX_CAP + 1];

static void taut_mt_cache_dtor(void* p) {
    TautMtCache* c = (TautMtCache*)p;
    if (!c) return;
    __atomic_add_fetch(&g_live, c->live_delta, __ATOMIC_RELAXED);
    __atomic_add_fetch(&g_allocs, c->allocs_delta, __ATOMIC_RELAXED);
    c->live_delta = 0;
    c->allocs_delta = 0;
    for (int k = 1; k <= TAUT_FREELIST_MAX_CAP; k++) {
        TautObj* cur = c->freelist[k];
        while (cur) {
            TautObj* nxt = *(TautObj**)cur;
            free(cur);
            cur = nxt;
        }
        c->freelist[k] = NULL;
        c->freelist_len[k] = 0;
    }
    while (c->arena_slab) {
        TautSlab* prev = c->arena_slab->prev;
        free(c->arena_slab);
        c->arena_slab = prev;
    }
}

static void taut_mt_init_key(void) {
    pthread_key_create(&g_mt_cache_key, taut_mt_cache_dtor);
    for (int k = 1; k <= TAUT_FREELIST_MAX_CAP; k++) {
        pthread_mutex_init(&g_mt_central[k].mu, NULL);
        g_mt_central[k].n_batches = 0;
    }
}

static TautMtCache* taut_mt_get_cache_slow(void) {
    pthread_once(&g_mt_cache_once, taut_mt_init_key);
    TautMtCache* c = (TautMtCache*)pthread_getspecific(g_mt_cache_key);
    if (c) {
        g_tn_tls_cache = c;
        taut_tls_owner_tid = c->owner_tid;
        return c;
    }
    c = (TautMtCache*)calloc(1, sizeof(TautMtCache));
    if (!c) abort();
    pthread_setspecific(g_mt_cache_key, c);
    int slot = __atomic_fetch_add(&g_mt_cache_count, 1, __ATOMIC_ACQ_REL);
    c->owner_tid = (uint32_t)(slot + 1);
    if (slot < TAUT_MT_MAX_CACHES) {
        __atomic_store_n(&g_mt_caches[slot], c, __ATOMIC_RELEASE);
    }
    g_tn_tls_cache = c;
    taut_tls_owner_tid = c->owner_tid;
    return c;
}

static inline TautMtCache* taut_mt_get_cache(void) {
    TautMtCache* c = g_tn_tls_cache;
    if (__builtin_expect(c != NULL, 1)) return c;
    return taut_mt_get_cache_slow();
}

static inline int taut_rc_is_unique_mt(TautObj* obj) {
    int64_t r = obj->rc;
    if (__builtin_expect((uint32_t)((uint64_t)r >> 32) == taut_tls_owner_tid, 1)) {
        return ((uint32_t)r) == 1u;
    }
    return ((uint32_t)__atomic_load_n(&obj->rc, __ATOMIC_ACQUIRE)) == 1u;
}

void taut_rc_mark_shared(int64_t ptr) {
    if (__builtin_expect(ptr == 0, 0)) return;
    TautObj* obj = (TautObj*)(uintptr_t)ptr;
    int64_t r = __atomic_load_n(&obj->rc, __ATOMIC_RELAXED);
    if (r <= 0 || ((uint64_t)r >> 32) == 0) return;
    __atomic_store_n(&obj->rc, (int64_t)((uint32_t)r), __ATOMIC_RELEASE);
    uint64_t mask = obj->rc_mask;
    if (mask == UINT64_MAX) {
        for (int64_t i = 0; i < obj->len; i++) {
            if (obj->fields[i] != 0) taut_rc_mark_shared(obj->fields[i]);
        }
    } else if (mask == TAUT_RC_MASK_OVERFLOW) {
        const uint64_t* bm = (const uint64_t*)(uintptr_t)obj->fields[obj->len];
        if (bm) {
            for (int64_t i = 0; i < obj->len; i++) {
                if (((bm[(size_t)i >> 6] >> ((size_t)i & 63u)) & 1ULL) && obj->fields[i] != 0) {
                    taut_rc_mark_shared(obj->fields[i]);
                }
            }
        }
    } else if (mask != 0) {
        int64_t n = obj->len < 64 ? obj->len : 64;
        for (int64_t i = 0; i < n; i++) {
            if ((mask & (1ULL << i)) && obj->fields[i] != 0) {
                taut_rc_mark_shared(obj->fields[i]);
            }
        }
    }
}

static void taut_mt_central_push(int cap, TautObj* head, int count) {
    TautCentralBin* bin = &g_mt_central[cap];
    pthread_mutex_lock(&bin->mu);
    if (bin->n_batches < TAUT_MT_CENTRAL_MAX) {
        int idx = bin->n_batches++;
        bin->batches[idx] = head;
        bin->counts[idx] = count;
        pthread_mutex_unlock(&bin->mu);
        return;
    }
    pthread_mutex_unlock(&bin->mu);
    /* Central pool full: return directly to OS allocator so memory stays strictly bounded */
    while (head) {
        TautObj* nxt = *(TautObj**)head;
        free(head);
        head = nxt;
    }
}

static int taut_mt_central_pop(int cap, TautObj** out_head) {
    TautCentralBin* bin = &g_mt_central[cap];
    if (__atomic_load_n(&bin->n_batches, __ATOMIC_RELAXED) <= 0) return 0;
    pthread_mutex_lock(&bin->mu);
    if (bin->n_batches <= 0) {
        pthread_mutex_unlock(&bin->mu);
        return 0;
    }
    int idx = --bin->n_batches;
    *out_head = bin->batches[idx];
    int cnt = bin->counts[idx];
    pthread_mutex_unlock(&bin->mu);
    return cnt;
}

static inline int64_t taut_total_live(void) {
    int64_t sum = __atomic_load_n(&g_live, __ATOMIC_ACQUIRE);
    int n = __atomic_load_n(&g_mt_cache_count, __ATOMIC_ACQUIRE);
    if (n > TAUT_MT_MAX_CACHES) n = TAUT_MT_MAX_CACHES;
    for (int i = 0; i < n; i++) {
        TautMtCache* c = __atomic_load_n(&g_mt_caches[i], __ATOMIC_ACQUIRE);
        if (c) sum += __atomic_load_n(&c->live_delta, __ATOMIC_RELAXED);
    }
    return sum;
}

static inline int64_t taut_total_allocs(void) {
    int64_t sum = __atomic_load_n(&g_allocs, __ATOMIC_ACQUIRE);
    int n = __atomic_load_n(&g_mt_cache_count, __ATOMIC_ACQUIRE);
    if (n > TAUT_MT_MAX_CACHES) n = TAUT_MT_MAX_CACHES;
    for (int i = 0; i < n; i++) {
        TautMtCache* c = __atomic_load_n(&g_mt_caches[i], __ATOMIC_ACQUIRE);
        if (c) sum += __atomic_load_n(&c->allocs_delta, __ATOMIC_RELAXED);
    }
    return sum;
}

int64_t taut_arena_enter(void) {
    TautMtCache* c = taut_mt_get_cache();
    int idx = c->arena_depth;
    if (idx < 64) {
        c->arena_marks[idx].slab = c->arena_slab;
        c->arena_marks[idx].used = c->arena_slab ? c->arena_slab->used : 0;
    }
    c->arena_depth++;
    return (int64_t)idx;
}

void taut_arena_exit(int64_t mark) {
    TautMtCache* c = taut_mt_get_cache();
    if (c->arena_depth <= 0) return;
    c->arena_depth--;
    int idx = (int)mark;
    if (idx >= 0 && idx < 64) {
        TautSlab* target = c->arena_marks[idx].slab;
        size_t saved_used = c->arena_marks[idx].used;
        while (c->arena_slab && c->arena_slab != target) {
            TautSlab* prev = c->arena_slab->prev;
            free(c->arena_slab);
            c->arena_slab = prev;
        }
        if (c->arena_slab) c->arena_slab->used = saved_used;
    }
    if (c->arena_depth == 0 && c->arena_slab) {
        while (c->arena_slab->prev) {
            TautSlab* prev = c->arena_slab->prev;
            free(c->arena_slab);
            c->arena_slab = prev;
        }
        c->arena_slab->used = 0;
    }
}

static inline TautObj* taut_mt_arena_alloc_obj(TautMtCache* c, int64_t tag, int64_t lu, int64_t cap) {
    size_t bytes = (sizeof(TautObj) + (size_t)cap * sizeof(int64_t) + 7u) & ~7u;
    if (!c->arena_slab || c->arena_slab->used + bytes > c->arena_slab->cap) {
        c->arena_slab = taut_slab_new(bytes, c->arena_slab);
    }
    TautObj* obj = (TautObj*)(c->arena_slab->data + c->arena_slab->used);
    c->arena_slab->used += bytes;
    obj->rc = -2;
    obj->tag = tag;
    obj->len = lu;
    obj->cap = cap;
    obj->rc_mask = 0;
    return obj;
}
#else
static inline int64_t taut_total_live(void) { return g_live; }
static inline int64_t taut_total_allocs(void) { return g_allocs; }

int64_t taut_arena_enter(void) {
    int idx = g_arena_depth;
    if (idx < 64) {
        g_arena_marks[idx].slab = g_arena_slab;
        g_arena_marks[idx].used = g_arena_slab ? g_arena_slab->used : 0;
    }
    g_arena_depth++;
    return (int64_t)idx;
}

void taut_arena_exit(int64_t mark) {
    if (g_arena_depth <= 0) return;
    g_arena_depth--;
    int idx = (int)mark;
    if (idx >= 0 && idx < 64) {
        TautSlab* target = g_arena_marks[idx].slab;
        size_t saved_used = g_arena_marks[idx].used;
        while (g_arena_slab && g_arena_slab != target) {
            TautSlab* prev = g_arena_slab->prev;
            free(g_arena_slab);
            g_arena_slab = prev;
        }
        if (g_arena_slab) {
            g_arena_slab->used = saved_used;
        }
    }
    if (g_arena_depth == 0 && g_arena_slab) {
        while (g_arena_slab->prev) {
            TautSlab* prev = g_arena_slab->prev;
            free(g_arena_slab);
            g_arena_slab = prev;
        }
        g_arena_slab->used = 0;
    }
}

static inline TautObj* taut_arena_alloc_obj(int64_t tag, int64_t lu, int64_t cap) {
    size_t bytes = (sizeof(TautObj) + (size_t)cap * sizeof(int64_t) + 7u) & ~7u;
    if (!g_arena_slab || g_arena_slab->used + bytes > g_arena_slab->cap) {
        g_arena_slab = taut_slab_new(bytes, g_arena_slab);
    }
    TautObj* obj = (TautObj*)(g_arena_slab->data + g_arena_slab->used);
    g_arena_slab->used += bytes;
    obj->rc = -2; /* Immortal-in-arena sentinel: rc_inc/rc_dec skip in 1 branch, bulk-freed on arena_exit */
    obj->tag = tag;
    obj->len = lu;
    obj->cap = cap;
    obj->rc_mask = 0;
    return obj;
}
#endif

#ifdef TAUT_USE_SYNC
void taut_drop_mutex_handle(int64_t raw);
void taut_drop_channel_handle(int64_t raw, int is_rc);
#endif

static inline TautObj* taut_rc_alloc_raw(int64_t tag, int64_t lu, int64_t cap) {
    TautObj* obj;
#ifdef TAUT_THREAD_SAFE
    TautMtCache* c = taut_mt_get_cache();
    if (__builtin_expect(c->arena_depth > 0, 0)) {
        return taut_mt_arena_alloc_obj(c, tag, lu, cap);
    }
    if (__builtin_expect(cap >= 1 && cap <= TAUT_FREELIST_MAX_CAP, 1)) {
        obj = c->freelist[cap];
        if (__builtin_expect(obj != NULL, 1)) {
            c->freelist[cap] = *(TautObj**)obj;
            c->freelist_len[cap]--;
        } else {
            TautObj* batch = NULL;
            int got = taut_mt_central_pop((int)cap, &batch);
            if (got > 0) {
                obj = batch;
                c->freelist[cap] = *(TautObj**)obj;
                c->freelist_len[cap] = got - 1;
            } else {
                obj = (TautObj*)malloc(sizeof(TautObj) + (size_t)cap * sizeof(int64_t));
                if (!obj) abort();
            }
        }
    } else {
        obj = (TautObj*)malloc(sizeof(TautObj) + (size_t)cap * sizeof(int64_t));
        if (!obj) abort();
    }
    obj->rc = ((int64_t)c->owner_tid << 32) | 1LL;
    obj->tag = tag;
    obj->len = lu;
    obj->cap = cap;
    obj->rc_mask = 0;
    c->live_delta++;
    c->allocs_delta++;
    return obj;
#else
    if (__builtin_expect(g_arena_depth > 0, 0)) {
        return taut_arena_alloc_obj(tag, lu, cap);
    }
    if (__builtin_expect(cap >= 1 && cap <= TAUT_FREELIST_MAX_CAP && g_freelist[cap] != NULL, 1)) {
        obj = g_freelist[cap];
        g_freelist[cap] = *(TautObj**)obj;
        g_freelist_len[cap]--;
    } else {
        obj = (TautObj*)malloc(sizeof(TautObj) + (size_t)cap * sizeof(int64_t));
        if (!obj) abort();
    }
    obj->rc = 1;
    obj->tag = tag;
    obj->len = lu;
    obj->cap = cap;
    obj->rc_mask = 0;
    g_live++;
    g_allocs++;
    return obj;
#endif
}

int64_t taut_rc_alloc(int64_t tag, int64_t len) {
    int64_t lu = len < 0 ? 0 : len;
    int64_t cap = lu < 1 ? 1 : lu;
    TautObj* obj = taut_rc_alloc_raw(tag, lu, cap);
    if (cap == 1) {
        obj->fields[0] = 0;
    } else if (cap == 2) {
        obj->fields[0] = 0;
        obj->fields[1] = 0;
    } else {
        memset(obj->fields, 0, (size_t)cap * sizeof(int64_t));
    }
    return (int64_t)(uintptr_t)obj;
}

int64_t taut_rc_alloc_overflow(int64_t tag, int64_t len, int64_t bitmap_ptr) {
    int64_t lu = len < 0 ? 0 : len;
    int64_t cap = lu + 1;
    TautObj* obj = taut_rc_alloc_raw(tag, lu, cap);
    if (lu > 0) {
        memset(obj->fields, 0, (size_t)lu * sizeof(int64_t));
    }
    obj->fields[lu] = bitmap_ptr;
    obj->rc_mask = TAUT_RC_MASK_OVERFLOW;
    return (int64_t)(uintptr_t)obj;
}

void taut_rc_set_rc_mask(int64_t ptr, int64_t mask) {
    if (ptr == 0) return;
    ((TautObj*)(uintptr_t)ptr)->rc_mask = (uint64_t)mask;
}

int64_t taut_rc_inc(int64_t ptr) {
    if (__builtin_expect(ptr == 0, 0)) return 0;
    TautObj* obj = (TautObj*)(uintptr_t)ptr;
#ifdef TAUT_THREAD_SAFE
    int64_t r = obj->rc;
    if (__builtin_expect((uint32_t)((uint64_t)r >> 32) == taut_tls_owner_tid, 1)) {
        obj->rc = r + 1;
        return ptr;
    }
    if (__builtin_expect(__atomic_load_n(&obj->rc, __ATOMIC_RELAXED) > 0, 1)) {
        __atomic_add_fetch(&obj->rc, 1, __ATOMIC_RELAXED);
    }
#else
    if (__builtin_expect(obj->rc > 0, 1)) {
        obj->rc++;
    }
#endif
    return ptr;
}

void taut_rc_dec(int64_t ptr);

typedef struct {
    int64_t tag;
    int64_t fn_ptr;
    int is_inout;
} TautDropEntry;

static TautDropEntry* g_drops = NULL;
static int g_drop_count = 0;
static int g_drop_cap = 0;
static TAUT_TLS int64_t g_dropping_stack[64];
static TAUT_TLS int g_dropping_depth = 0;

void taut_rc_register_drop(int64_t tag, int64_t fn_ptr, int64_t is_inout) {
    if (fn_ptr == 0) return;
    for (int i = 0; i < g_drop_count; i++) {
        if (g_drops[i].tag == tag) {
            g_drops[i].fn_ptr = fn_ptr;
            g_drops[i].is_inout = (is_inout != 0) ? 1 : 0;
            return;
        }
    }
    if (g_drop_count >= g_drop_cap) {
        int nc = g_drop_cap == 0 ? 16 : g_drop_cap * 2;
        g_drops = (TautDropEntry*)realloc(g_drops, (size_t)nc * sizeof(TautDropEntry));
        g_drop_cap = nc;
    }
    g_drops[g_drop_count].tag = tag;
    g_drops[g_drop_count].fn_ptr = fn_ptr;
    g_drops[g_drop_count].is_inout = (is_inout != 0) ? 1 : 0;
    g_drop_count++;
}

static int taut_is_currently_dropping(int64_t ptr) {
    int n = g_dropping_depth < 64 ? g_dropping_depth : 64;
    for (int i = 0; i < n; i++) {
        if (g_dropping_stack[i] == ptr) return 1;
    }
    return 0;
}

typedef struct TautWeakCB {
    int64_t target;
    int alive;
    int64_t weak_count;
    struct TautWeakCB* next;
} TautWeakCB;

#define TAUT_WEAK_BUCKETS 1024
static TautWeakCB* g_weak_buckets[TAUT_WEAK_BUCKETS];
static int64_t g_weak_active = 0;
#ifdef TAUT_THREAD_SAFE
static pthread_mutex_t g_weak_mu = PTHREAD_MUTEX_INITIALIZER;
#  define TAUT_WEAK_LOCK()       pthread_mutex_lock(&g_weak_mu)
#  define TAUT_WEAK_UNLOCK()     pthread_mutex_unlock(&g_weak_mu)
#  define TAUT_WEAK_HAS_ANY()    (__atomic_load_n(&g_weak_active, __ATOMIC_ACQUIRE) > 0)
#  define TAUT_WEAK_INC_ACTIVE() __atomic_add_fetch(&g_weak_active, 1, __ATOMIC_RELEASE)
#  define TAUT_WEAK_DEC_ACTIVE() __atomic_sub_fetch(&g_weak_active, 1, __ATOMIC_RELEASE)
#else
#  define TAUT_WEAK_LOCK()       ((void)0)
#  define TAUT_WEAK_UNLOCK()     ((void)0)
#  define TAUT_WEAK_HAS_ANY()    (g_weak_active > 0)
#  define TAUT_WEAK_INC_ACTIVE() (g_weak_active++)
#  define TAUT_WEAK_DEC_ACTIVE() (g_weak_active--)
#endif

static inline uint32_t taut_weak_bucket(int64_t target) {
    return (uint32_t)(((uint64_t)target * 11400714819323198485ULL) >> 54);
}

static void taut_weak_invalidate_target(int64_t target) {
    if (__builtin_expect(!TAUT_WEAK_HAS_ANY(), 1)) return;
    TAUT_WEAK_LOCK();
    uint32_t b = taut_weak_bucket(target);
    TautWeakCB** pp = &g_weak_buckets[b];
    while (*pp) {
        TautWeakCB* cur = *pp;
        if (cur->target == target) {
            *pp = cur->next;
            cur->next = NULL;
            cur->alive = 0;
            cur->target = 0;
            TAUT_WEAK_DEC_ACTIVE();
            if (cur->weak_count <= 0) {
                free(cur);
            }
            break;
        }
        pp = &cur->next;
    }
    TAUT_WEAK_UNLOCK();
}

static void taut_weak_release_cb(int64_t cb_addr) {
    if (cb_addr == 0) return;
    TAUT_WEAK_LOCK();
    TautWeakCB* cb = (TautWeakCB*)(uintptr_t)cb_addr;
    if (cb->weak_count > 0) cb->weak_count--;
    if (cb->weak_count <= 0) {
        if (cb->alive && cb->target != 0) {
            uint32_t b = taut_weak_bucket(cb->target);
            TautWeakCB** pp = &g_weak_buckets[b];
            while (*pp) {
                if (*pp == cb) {
                    *pp = cb->next;
                    TAUT_WEAK_DEC_ACTIVE();
                    break;
                }
                pp = &(*pp)->next;
            }
        }
        free(cb);
    }
    TAUT_WEAK_UNLOCK();
}

static void taut_weak_retain_cb(int64_t cb_addr) {
    if (cb_addr == 0) return;
    TAUT_WEAK_LOCK();
    TautWeakCB* cb = (TautWeakCB*)(uintptr_t)cb_addr;
    cb->weak_count++;
    TAUT_WEAK_UNLOCK();
}

int64_t taut_weak_new(int64_t target) {
    int64_t w = taut_rc_alloc(25, 1);
    if (target == 0) return w;
    TAUT_WEAK_LOCK();
    uint32_t b = taut_weak_bucket(target);
    TautWeakCB* cur = g_weak_buckets[b];
    while (cur) {
        if (cur->target == target) {
            cur->weak_count++;
            break;
        }
        cur = cur->next;
    }
    if (!cur) {
        cur = (TautWeakCB*)malloc(sizeof(TautWeakCB));
        cur->target = target;
        cur->alive = 1;
        cur->weak_count = 1;
        cur->next = g_weak_buckets[b];
        g_weak_buckets[b] = cur;
        TAUT_WEAK_INC_ACTIVE();
    }
    TAUT_WEAK_UNLOCK();
    ((TautObj*)(uintptr_t)w)->fields[0] = (int64_t)(uintptr_t)cur;
    return w;
}

int64_t taut_weak_upgrade(int64_t weak_obj) {
    if (weak_obj == 0) return taut_rc_alloc(2, 0);
    int64_t cb_addr = ((TautObj*)(uintptr_t)weak_obj)->fields[0];
    if (cb_addr == 0) return taut_rc_alloc(2, 0);
    int64_t target = 0;
    TAUT_WEAK_LOCK();
    TautWeakCB* cb = (TautWeakCB*)(uintptr_t)cb_addr;
    if (cb->alive && cb->target != 0) {
        target = cb->target;
        taut_rc_inc(target);
    }
    TAUT_WEAK_UNLOCK();
    if (target != 0) {
        int64_t opt = taut_rc_alloc(3, 1);
        TautObj* hdr = (TautObj*)(uintptr_t)opt;
        hdr->rc_mask = 1ULL;
        hdr->fields[0] = target;
        return opt;
    }
    return taut_rc_alloc(2, 0);
}

int64_t taut_weak_is_alive(int64_t weak_obj) {
    if (weak_obj == 0) return 0;
    int64_t cb_addr = ((TautObj*)(uintptr_t)weak_obj)->fields[0];
    if (cb_addr == 0) return 0;
    int64_t alive = 0;
    TAUT_WEAK_LOCK();
    TautWeakCB* cb = (TautWeakCB*)(uintptr_t)cb_addr;
    if (cb->alive && cb->target != 0) alive = 1;
    TAUT_WEAK_UNLOCK();
    return alive;
}

__attribute__((noinline))
static void taut_rc_free_slow(TautObj* obj) {
    int64_t self_ptr = (int64_t)(uintptr_t)obj;
    if (__builtin_expect(g_dropping_depth > 0 && taut_is_currently_dropping(self_ptr), 0)) {
        return;
    }
    taut_weak_invalidate_target(self_ptr);
    if (__builtin_expect(g_drop_count > 0, 0)) {
        int64_t tag = obj->tag;
        for (int i = 0; i < g_drop_count; i++) {
            if (g_drops[i].tag == tag) {
                int64_t fn_ptr = g_drops[i].fn_ptr;
                int is_inout = g_drops[i].is_inout;
                if (g_dropping_depth < 64) {
                    g_dropping_stack[g_dropping_depth] = self_ptr;
                }
                g_dropping_depth++;
#ifdef TAUT_THREAD_SAFE
                __atomic_store_n(&obj->rc, ((int64_t)taut_tls_owner_tid << 32) | 1LL, __ATOMIC_RELEASE);
#else
                obj->rc = 1;
#endif
                int64_t (*drop_fn)(int64_t) = (int64_t (*)(int64_t))(uintptr_t)fn_ptr;
                if (is_inout) {
                    int64_t slot = self_ptr;
                    (void)drop_fn((int64_t)(uintptr_t)&slot);
                    if (slot != self_ptr && slot != 0) {
                        taut_rc_dec(slot);
                    }
                } else {
                    (void)drop_fn(self_ptr);
                }
                if (g_dropping_depth > 0) g_dropping_depth--;
#ifdef TAUT_THREAD_SAFE
                int64_t post = __atomic_load_n(&obj->rc, __ATOMIC_ACQUIRE);
                if (((uint32_t)post) > 1u) {
                    __atomic_fetch_sub(&obj->rc, 1, __ATOMIC_ACQ_REL);
                    return;
                }
                __atomic_store_n(&obj->rc, 0, __ATOMIC_RELEASE);
#else
                if (obj->rc > 1) {
                    obj->rc--;
                    return;
                }
                obj->rc = 0;
#endif
                break;
            }
        }
    }
    uint64_t mask = obj->rc_mask;
    if (mask == UINT64_MAX) {
        for (int64_t i = 0; i < obj->len; i++) {
            if (obj->fields[i] != 0) taut_rc_dec(obj->fields[i]);
        }
    } else if (mask == TAUT_RC_MASK_OVERFLOW) {
        const uint64_t* bm = (const uint64_t*)(uintptr_t)obj->fields[obj->len];
        if (bm) {
            for (int64_t i = 0; i < obj->len; i++) {
                if (((bm[(size_t)i >> 6] >> ((size_t)i & 63u)) & 1ULL) && obj->fields[i] != 0) {
                    taut_rc_dec(obj->fields[i]);
                }
            }
        }
    } else if (mask != 0) {
        int64_t n = obj->len < 64 ? obj->len : 64;
        for (int64_t i = 0; i < n; i++) {
            if ((mask & (1ULL << i)) && obj->fields[i] != 0) {
                taut_rc_dec(obj->fields[i]);
            }
        }
    }
    if (__builtin_expect(obj->tag == 25, 0)) {
        taut_weak_release_cb(obj->fields[0]);
    }
#ifdef TAUT_USE_SYNC
    if (obj->tag == 14) {
        taut_drop_mutex_handle(obj->fields[0]);
    } else if (obj->tag == 15) {
        taut_drop_channel_handle(obj->fields[0], obj->fields[1] != 0);
    }
#endif
#ifdef TAUT_THREAD_SAFE
    TautMtCache* c = taut_mt_get_cache();
    c->live_delta--;
    int64_t cap = obj->cap;
    if (__builtin_expect(cap >= 1 && cap <= TAUT_FREELIST_MAX_CAP, 1)) {
        *(TautObj**)obj = c->freelist[cap];
        c->freelist[cap] = obj;
        int n = ++c->freelist_len[cap];
        if (__builtin_expect(n >= TAUT_MT_CACHE_HI, 0)) {
            /* Detach batch of TAUT_MT_BATCH_SZ to central bin (1 lock per 128 frees!) */
            TautObj* bhead = c->freelist[cap];
            TautObj* cur = bhead;
            for (int i = 1; i < TAUT_MT_BATCH_SZ && cur; i++) {
                cur = *(TautObj**)cur;
            }
            if (cur) {
                c->freelist[cap] = *(TautObj**)cur;
                *(TautObj**)cur = NULL;
                c->freelist_len[cap] -= TAUT_MT_BATCH_SZ;
                taut_mt_central_push((int)cap, bhead, TAUT_MT_BATCH_SZ);
            }
        }
        return;
    }
    free(obj);
#else
    g_live--;
    int64_t cap = obj->cap;
    if (__builtin_expect(cap >= 1 && cap <= TAUT_FREELIST_MAX_CAP && g_freelist_len[cap] < TAUT_FREELIST_LIMIT, 1)) {
        *(TautObj**)obj = g_freelist[cap];
        g_freelist[cap] = obj;
        g_freelist_len[cap]++;
        return;
    }
    free(obj);
#endif
}

void taut_rc_free_obj(int64_t ptr) {
    if (__builtin_expect(ptr == 0, 0)) return;
    taut_rc_free_slow((TautObj*)(uintptr_t)ptr);
}

void taut_rc_dec(int64_t ptr) {
    if (__builtin_expect(ptr == 0, 0)) return;
    TautObj* obj = (TautObj*)(uintptr_t)ptr;
#ifdef TAUT_THREAD_SAFE
    int64_t r = obj->rc;
    if (__builtin_expect((uint32_t)((uint64_t)r >> 32) == taut_tls_owner_tid, 1)) {
        if (__builtin_expect(((uint32_t)r) <= 1u, 1)) {
            taut_rc_free_slow(obj);
        } else {
            obj->rc = r - 1;
        }
        return;
    }
    r = __atomic_load_n(&obj->rc, __ATOMIC_ACQUIRE);
    if (__builtin_expect(r > 0, 1)) {
        if (__builtin_expect(((uint32_t)r) == 1u, 1)) {
            taut_rc_free_slow(obj);
            return;
        }
        int64_t old = __atomic_fetch_sub(&obj->rc, 1, __ATOMIC_ACQ_REL);
        if (__builtin_expect(((uint32_t)old) <= 1u, 0)) {
            taut_rc_free_slow(obj);
        }
    }
#else
    if (__builtin_expect(obj->rc > 0, 1)) {
        if (__builtin_expect(--obj->rc <= 0, 0)) {
            taut_rc_free_slow(obj);
        }
    }
#endif
}

__attribute__((noinline))
static int64_t taut_rc_cow_clone_slow(TautObj* obj) {
#ifdef TAUT_THREAD_SAFE
    __atomic_add_fetch(&g_cow, 1, __ATOMIC_RELAXED);
#else
    g_cow++;
#endif
    int is_byte_payload = (obj->tag == 5 || obj->tag == 10 || obj->tag == 12 || obj->tag == 16);
    if (is_byte_payload) {
        int64_t extra = obj->tag == 5 ? 1 : 0;
        int64_t words = (obj->len + extra + 7) / 8;
        if (words < 1) words = 1;
        TautObj* fresh = taut_rc_alloc_raw(obj->tag, obj->len, words);
        if (obj->len > 0) memcpy(fresh->fields, obj->fields, (size_t)obj->len);
        if (extra) ((uint8_t*)fresh->fields)[obj->len] = 0;
        taut_rc_dec((int64_t)(uintptr_t)obj);
        return (int64_t)(uintptr_t)fresh;
    }
    if (obj->tag == 17 || obj->tag == 18 || obj->tag == 19 || obj->tag == 20) {
        int64_t eb = (obj->tag == 20) ? 2 : ((obj->tag == 19) ? 4 : ((obj->tag == 17) ? 16 : 32));
        int64_t total_bytes = obj->len * eb;
        int64_t words = (total_bytes + 7) / 8;
        if (words < 2) words = 2;
        TautObj* fresh = taut_rc_alloc_raw(obj->tag, obj->len, words);
        if (total_bytes > 0) memcpy(fresh->fields, obj->fields, (size_t)total_bytes);
        taut_rc_dec((int64_t)(uintptr_t)obj);
        return (int64_t)(uintptr_t)fresh;
    }
    if (obj->tag == 21) {
        int64_t words = obj->cap < 4 ? 4 : obj->cap;
        TautObj* fresh = taut_rc_alloc_raw(21, obj->len, words);
        memcpy(fresh->fields, obj->fields, (size_t)words * sizeof(int64_t));
        taut_rc_dec((int64_t)(uintptr_t)obj);
        return (int64_t)(uintptr_t)fresh;
    }
    uint64_t mask = obj->rc_mask;
    int64_t cap = (mask == TAUT_RC_MASK_OVERFLOW) ? (obj->len + 1) : (obj->len < 1 ? 1 : obj->len);
    TautObj* fresh = taut_rc_alloc_raw(obj->tag, obj->len, cap);
    fresh->rc_mask = mask;
    memcpy(fresh->fields, obj->fields, (size_t)obj->len * sizeof(int64_t));
    if (mask == TAUT_RC_MASK_OVERFLOW) {
        fresh->fields[obj->len] = obj->fields[obj->len];
        const uint64_t* bm = (const uint64_t*)(uintptr_t)obj->fields[obj->len];
        if (bm) {
            for (int64_t i = 0; i < obj->len; i++) {
                if (((bm[(size_t)i >> 6] >> ((size_t)i & 63u)) & 1ULL) && obj->fields[i] != 0) {
                    taut_rc_inc(obj->fields[i]);
                }
            }
        }
    } else if (mask == UINT64_MAX) {
        for (int64_t i = 0; i < obj->len; i++) {
            if (obj->fields[i] != 0) taut_rc_inc(obj->fields[i]);
        }
    } else if (mask != 0) {
        int64_t n = obj->len < 64 ? obj->len : 64;
        for (int64_t i = 0; i < n; i++) {
            if ((mask & (1ULL << i)) && obj->fields[i] != 0) {
                taut_rc_inc(obj->fields[i]);
            }
        }
    }
    if (obj->tag == 25) {
        taut_weak_retain_cb(fresh->fields[0]);
    }
    taut_rc_dec((int64_t)(uintptr_t)obj);
    return (int64_t)(uintptr_t)fresh;
}

int64_t taut_rc_ensure_unique(int64_t ptr) {
    if (__builtin_expect(ptr == 0, 0)) return 0;
    TautObj* obj = (TautObj*)(uintptr_t)ptr;
#ifdef TAUT_THREAD_SAFE
    if (__builtin_expect(taut_rc_is_unique_mt(obj), 1)) {
        return ptr;
    }
#else
    if (__builtin_expect(obj->rc == 1, 1)) {
        return ptr;
    }
#endif
    return taut_rc_cow_clone_slow(obj);
}

int64_t taut_rc_get_field(int64_t ptr, int64_t idx) {
    if (__builtin_expect(ptr == 0 || idx < 0, 0)) return 0;
    TautObj* obj = (TautObj*)(uintptr_t)ptr;
    if (__builtin_expect(idx >= obj->len, 0)) return 0;
    return obj->fields[idx];
}

void taut_rc_set_field(int64_t ptr, int64_t idx, int64_t val) {
    if (__builtin_expect(ptr == 0 || idx < 0, 0)) return;
    TautObj* obj = (TautObj*)(uintptr_t)ptr;
    if (__builtin_expect(idx < obj->len, 1)) {
        uint64_t mask = obj->rc_mask;
        if (__builtin_expect(mask == 0, 1)) {
            obj->fields[idx] = val;
            return;
        }
        int64_t old = obj->fields[idx];
        obj->fields[idx] = val;
        if (taut_rc_slot_is_rc(obj, idx) && old != 0) {
            taut_rc_dec(old);
        }
    }
}

void taut_rc_set_field_raw(int64_t ptr, int64_t idx, int64_t val) {
    if (ptr == 0 || idx < 0) return;
    TautObj* obj = (TautObj*)(uintptr_t)ptr;
    if (idx < obj->len) {
        obj->fields[idx] = val;
    }
}

int64_t taut_rc_get_tag(int64_t ptr) {
    if (ptr == 0) return -1;
    return ((TautObj*)(uintptr_t)ptr)->tag;
}

int64_t taut_rc_get_len(int64_t ptr) {
    if (ptr == 0) return 0;
    return ((TautObj*)(uintptr_t)ptr)->len;
}

int64_t taut_text_new(int64_t data_ptr, int64_t byte_len) {
    int64_t blen = byte_len < 0 ? 0 : byte_len;
    int64_t words = (blen + 8) / 8;
    if (words < 1) words = 1;
    TautObj* obj = taut_rc_alloc_raw(5, blen, words);
    if (blen > 0 && data_ptr != 0) {
        memcpy((void*)obj->fields, (const void*)(uintptr_t)data_ptr, (size_t)blen);
    }
    ((uint8_t*)obj->fields)[blen] = 0;
    return (int64_t)(uintptr_t)obj;
}

const char* taut_text_data_ptr(int64_t ptr) {
    if (ptr == 0) return "";
    return (const char*)((TautObj*)(uintptr_t)ptr)->fields;
}

int64_t taut_text_byte_len(int64_t ptr) {
    if (ptr == 0) return 0;
    return ((TautObj*)(uintptr_t)ptr)->len;
}

void* taut_obj_fields_ptr(int64_t ptr) {
    if (ptr == 0) return NULL;
    return (void*)((TautObj*)(uintptr_t)ptr)->fields;
}

int64_t taut_rt_live_objects(void) {
    return taut_total_live();
}

int64_t taut_text_eq(int64_t a, int64_t b) {
    if (a == b) return 1;
    if (a == 0 || b == 0) return 0;
    TautObj* ha = (TautObj*)(uintptr_t)a;
    TautObj* hb = (TautObj*)(uintptr_t)b;
    if (ha->len != hb->len) return 0;
    return memcmp((const void*)ha->fields, (const void*)hb->fields, (size_t)ha->len) == 0 ? 1 : 0;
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

int64_t taut_list_push(int64_t ptr, int64_t val) {
    if (ptr == 0) {
        int64_t f = taut_rc_alloc(4, 1);
        taut_rc_set_field(f, 0, val);
        return f;
    }
    TautObj* obj = (TautObj*)(uintptr_t)ptr;
    int64_t old_len = obj->len;
    uint64_t mask = obj->rc_mask;
#ifdef TAUT_THREAD_SAFE
    int is_uniq = taut_rc_is_unique_mt(obj);
    int shared = !is_uniq;
    int can_realloc = (obj->rc > 0 && is_uniq);
#else
    int shared = obj->rc > 1;
    int can_realloc = (obj->rc == 1);
#endif
    if (!shared && old_len < obj->cap) {
        g_reuse++;
        obj->fields[old_len] = val;
        obj->len = old_len + 1;
        return ptr;
    }
    int64_t new_cap = (old_len >= obj->cap) ? (obj->cap * 2) : (old_len + 4);
    if (new_cap < old_len + 1) new_cap = old_len + 1;
    if (new_cap < 4) new_cap = 4;
    if (can_realloc) {
        TautObj* grown = (TautObj*)realloc(obj, sizeof(TautObj) + (size_t)new_cap * sizeof(int64_t));
        if (!grown) abort();
        grown->cap = new_cap;
        grown->fields[old_len] = val;
        grown->len = old_len + 1;
        g_reuse++;
        return (int64_t)(uintptr_t)grown;
    }
    int64_t fp = taut_rc_alloc(4, new_cap);
    TautObj* fresh = (TautObj*)(uintptr_t)fp;
    fresh->len = old_len + 1;
    fresh->rc_mask = mask;
    for (int64_t i = 0; i < old_len; i++) {
        fresh->fields[i] = obj->fields[i];
        if (shared && mask == UINT64_MAX && obj->fields[i] != 0) {
            taut_rc_inc(obj->fields[i]);
        }
    }
    fresh->fields[old_len] = val;
    if (shared) {
        g_cow++;
    } else {
        g_reuse++;
        obj->rc_mask = 0;
    }
    taut_rc_dec(ptr);
    return fp;
}

int64_t taut_list_filled(int64_t len, int64_t init_val, int64_t elem_is_rc) {
    int64_t n = len < 0 ? 0 : len;
    int64_t cap = n < 1 ? 1 : n;
    TautObj* fresh = taut_rc_alloc_raw(4, n, cap);
    if (elem_is_rc != 0) {
        fresh->rc_mask = UINT64_MAX;
        if (init_val != 0 && n > 0) {
            TautObj* iv = (TautObj*)(uintptr_t)init_val;
#ifdef TAUT_THREAD_SAFE
            int64_t ir = iv->rc;
            if ((uint32_t)((uint64_t)ir >> 32) == taut_tls_owner_tid) {
                iv->rc = ir + n;
            } else if (__atomic_load_n(&iv->rc, __ATOMIC_RELAXED) > 0) {
                __atomic_add_fetch(&iv->rc, n, __ATOMIC_RELAXED);
            }
#else
            if (iv->rc > 0) iv->rc += n;
#endif
        }
    }
    if (init_val == 0) {
        memset(fresh->fields, 0, (size_t)n * sizeof(int64_t));
    } else {
        for (int64_t i = 0; i < n; i++) {
            fresh->fields[i] = init_val;
        }
    }
    return (int64_t)(uintptr_t)fresh;
}

int64_t taut_flat_list_filled(int64_t len, int64_t elem_bytes, const void* init_ptr) {
    int64_t n = len < 0 ? 0 : len;
    int64_t tag = (elem_bytes == 2) ? 20 : ((elem_bytes == 4) ? 19 : ((elem_bytes == 16) ? 17 : 18));
    int64_t total_bytes = n * elem_bytes;
    int64_t words = (total_bytes + 7) / 8;
    if (words < 4) words = 4;
    TautObj* fresh = taut_rc_alloc_raw(tag, n, words);
    uint8_t* dst = (uint8_t*)fresh->fields;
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
        memcpy((uint8_t*)obj->fields + (size_t)(old_len * elem_bytes), val_ptr, (size_t)elem_bytes);
        obj->len = old_len + 1;
        return ptr;
    }
    int64_t new_elems = (old_len >= cap_elems) ? (cap_elems * 2) : (old_len + 4);
    if (new_elems < old_len + 1) new_elems = old_len + 1;
    if (new_elems < 4) new_elems = 4;
    int64_t new_words = (new_elems * elem_bytes + 7) / 8;
    if (can_realloc) {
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
        memcpy(fresh->fields, obj->fields, (size_t)(old_len * elem_bytes));
    }
    memcpy((uint8_t*)fresh->fields + (size_t)(old_len * elem_bytes), val_ptr, (size_t)elem_bytes);
    if (shared) g_cow++; else g_reuse++;
    taut_rc_dec(ptr);
    return (int64_t)(uintptr_t)fresh;
}

int64_t taut_flat_pod_list_filled(int64_t len, int64_t elem_bytes, const void* init_ptr) {
    int64_t n = len < 0 ? 0 : len;
    int64_t total_bytes = n * elem_bytes;
    int64_t words = (total_bytes + 7) / 8;
    if (words < 4) words = 4;
    TautObj* fresh = taut_rc_alloc_raw(21, n, words);
    uint8_t* dst = (uint8_t*)fresh->fields;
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
        memcpy((uint8_t*)obj->fields + (size_t)(old_len * elem_bytes), val_ptr, (size_t)elem_bytes);
        obj->len = old_len + 1;
        return ptr;
    }
    int64_t new_elems = (old_len >= cap_elems) ? (cap_elems * 2) : (old_len + 4);
    if (new_elems < old_len + 1) new_elems = old_len + 1;
    if (new_elems < 4) new_elems = 4;
    int64_t new_words = (new_elems * elem_bytes + 7) / 8;
    if (can_realloc) {
        TautObj* grown = (TautObj*)realloc(obj, sizeof(TautObj) + (size_t)new_words * sizeof(int64_t));
        if (!grown) abort();
        grown->cap = new_words;
        memcpy((uint8_t*)grown->fields + (size_t)(old_len * elem_bytes), val_ptr, (size_t)elem_bytes);
        grown->len = old_len + 1;
        g_reuse++;
        return (int64_t)(uintptr_t)grown;
    }
    TautObj* fresh = taut_rc_alloc_raw(21, old_len + 1, new_words);
    if (old_len > 0) {
        memcpy(fresh->fields, obj->fields, (size_t)(old_len * elem_bytes));
    }
    memcpy((uint8_t*)fresh->fields + (size_t)(old_len * elem_bytes), val_ptr, (size_t)elem_bytes);
    if (shared) g_cow++; else g_reuse++;
    taut_rc_dec(ptr);
    return (int64_t)(uintptr_t)fresh;
}

int64_t taut_list_pop_shrink(int64_t ptr) {
    if (ptr == 0) return 0;
    int64_t uniq = taut_rc_ensure_unique(ptr);
    TautObj* hdr = (TautObj*)(uintptr_t)uniq;
    if (hdr->len > 0) {
        if (hdr->tag == 17 || hdr->tag == 18 || hdr->tag == 19 || hdr->tag == 20 || hdr->tag == 21) { hdr->len -= 1; return uniq; }
        int64_t last_idx = hdr->len - 1;
        int64_t old = hdr->fields[last_idx];
        hdr->fields[last_idx] = 0;
        hdr->len = last_idx;
        if (hdr->rc_mask == UINT64_MAX && old != 0) {
            taut_rc_dec(old);
        }
    }
    return uniq;
}

int64_t taut_async_frame_alloc(int64_t total_slots, int64_t poll_fn_ptr) {
    int64_t slots = total_slots < 4 ? 4 : total_slots;
    int64_t f = taut_rc_alloc(6, slots);
    taut_rc_set_field(f, 0, 0);
    taut_rc_set_field(f, 1, poll_fn_ptr);
    taut_rc_set_field(f, 2, 0);
    taut_rc_set_field(f, 3, 0);
    return f;
}

int64_t taut_async_frame_alloc_overflow(int64_t total_slots, int64_t poll_fn_ptr, int64_t bitmap_ptr) {
    int64_t slots = total_slots < 4 ? 4 : total_slots;
    int64_t f = taut_rc_alloc_overflow(6, slots, bitmap_ptr);
    taut_rc_set_field_raw(f, 0, 0);
    taut_rc_set_field_raw(f, 1, poll_fn_ptr);
    taut_rc_set_field_raw(f, 2, 0);
    taut_rc_set_field_raw(f, 3, 0);
    return f;
}

static int64_t taut_async_yield_poll(int64_t frame) {
    int64_t st = taut_rc_get_field(frame, 0);
    if (st == 0) {
        taut_rc_set_field(frame, 0, 1);
        g_suspends++;
        return 0;
    } else {
        int64_t val = taut_rc_get_field(frame, 4);
        taut_rc_set_field(frame, 2, val);
        taut_rc_set_field(frame, 0, -1);
        return 1;
    }
}

int64_t taut_async_yield_create(int64_t val) {
    int64_t f = taut_async_frame_alloc(5, (int64_t)(uintptr_t)&taut_async_yield_poll);
    taut_rc_set_field(f, 4, val);
    return f;
}

int64_t taut_async_poll_frame(int64_t frame) {
    if (frame == 0) return 1;
    g_polls++;
    int64_t pp = taut_rc_get_field(frame, 1);
    if (pp == 0) return 1;
    int64_t (*poll_fn)(int64_t) = (int64_t (*)(int64_t))(uintptr_t)pp;
    return poll_fn(frame);
}

int64_t taut_cell_new(int64_t init_val, int64_t elem_is_rc) {
    int64_t obj = taut_rc_alloc(24, 1);
    TautObj* hdr = (TautObj*)(uintptr_t)obj;
    if (elem_is_rc != 0) {
        hdr->rc_mask = 1ULL;
        if (init_val != 0) taut_rc_inc(init_val);
    }
    hdr->fields[0] = init_val;
    return obj;
}

int64_t taut_cell_get(int64_t cell) {
    if (cell == 0) return 0;
    TautObj* hdr = (TautObj*)(uintptr_t)cell;
    int64_t v = hdr->fields[0];
    if ((hdr->rc_mask & 1ULL) && v != 0) taut_rc_inc(v);
    return v;
}

int64_t taut_cell_set(int64_t cell, int64_t val) {
    if (cell == 0) return 0;
    TautObj* hdr = (TautObj*)(uintptr_t)cell;
    int is_rc = (hdr->rc_mask & 1ULL) != 0;
    int64_t old = hdr->fields[0];
    if (is_rc && val != 0) taut_rc_inc(val);
    hdr->fields[0] = val;
    if (is_rc && old != 0) taut_rc_dec(old);
    return 0;
}

int64_t taut_async_block_on(int64_t frame) {
    for (;;) {
        if (taut_async_poll_frame(frame) != 0) {
            int64_t res = taut_rc_get_field(frame, 2);
            taut_rc_dec(frame);
            return res;
        }
    }
}

int64_t taut_async_take_result(int64_t frame) {
    if (frame == 0) return 0;
    int64_t res = taut_rc_get_field(frame, 2);
    taut_rc_set_field(frame, 2, 0);
    return res;
}

int64_t taut_async_wait_hint(int64_t frame) {
    int64_t yield_ptr = (int64_t)(uintptr_t)&taut_async_yield_poll;
    int64_t cur = frame;
    for (int depth = 0; depth < 64 && cur != 0; depth++) {
        TautObj* obj = (TautObj*)(uintptr_t)cur;
        if (obj->tag != 6) return 0;
        if (obj->fields[1] == yield_ptr) {
            return obj->fields[4];
        }
        int64_t child = obj->fields[3];
        if (child == 0 || child == cur) return 0;
        cur = child;
    }
    return 0;
}

extern int64_t taut_fn_main(void);
