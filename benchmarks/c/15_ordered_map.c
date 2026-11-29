// Benchmark 15 (C): 100,000-op Flat-Arena Balanced AVL Tree OrderedMap
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static uint64_t rng_state = 314159265ULL;
static inline int64_t rng_next(void) {
    rng_state += 0x9e3779b97f4a7c15ULL;
    uint64_t z = rng_state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return (int64_t)(z ^ (z >> 31));
}

typedef struct {
    int64_t* keys;
    int64_t* vals;
    int32_t* left;
    int32_t* right;
    int32_t* height;
    int32_t* free_list;
    size_t len, cap, flen, fcap;
    int32_t root;
    int64_t count;
} AvlMap;

static inline int32_t nh(const AvlMap* m, int32_t u) { return u < 0 ? 0 : m->height[u]; }
static inline void upd_h(AvlMap* m, int32_t u) {
    int32_t hl = nh(m, m->left[u]), hr = nh(m, m->right[u]);
    m->height[u] = (hl > hr ? hl : hr) + 1;
}
static inline int32_t bf(const AvlMap* m, int32_t u) { return u < 0 ? 0 : nh(m, m->left[u]) - nh(m, m->right[u]); }

static int32_t rot_r(AvlMap* m, int32_t y) {
    int32_t x = m->left[y], t2 = m->right[x];
    m->right[x] = y; m->left[y] = t2;
    upd_h(m, y); upd_h(m, x);
    return x;
}
static int32_t rot_l(AvlMap* m, int32_t x) {
    int32_t y = m->right[x], t2 = m->left[y];
    m->left[y] = x; m->right[x] = t2;
    upd_h(m, x); upd_h(m, y);
    return y;
}
static int32_t rebal(AvlMap* m, int32_t u) {
    upd_h(m, u);
    int32_t b = bf(m, u);
    if (b > 1) {
        int32_t l = m->left[u];
        if (bf(m, l) < 0) m->left[u] = rot_l(m, l);
        return rot_r(m, u);
    }
    if (b < -1) {
        int32_t r = m->right[u];
        if (bf(m, r) > 0) m->right[u] = rot_r(m, r);
        return rot_l(m, u);
    }
    return u;
}

static int32_t alloc_node(AvlMap* m, int64_t k, int64_t v) {
    int32_t u;
    if (m->flen > 0) {
        u = m->free_list[--m->flen];
    } else {
        if (m->len == m->cap) {
            m->cap = m->cap ? m->cap * 2 : 16;
            m->keys = (int64_t*)realloc(m->keys, m->cap * sizeof(int64_t));
            m->vals = (int64_t*)realloc(m->vals, m->cap * sizeof(int64_t));
            m->left = (int32_t*)realloc(m->left, m->cap * sizeof(int32_t));
            m->right = (int32_t*)realloc(m->right, m->cap * sizeof(int32_t));
            m->height = (int32_t*)realloc(m->height, m->cap * sizeof(int32_t));
        }
        u = (int32_t)(m->len++);
    }
    m->keys[u] = k; m->vals[u] = v; m->left[u] = -1; m->right[u] = -1; m->height[u] = 1;
    return u;
}

static void free_node(AvlMap* m, int32_t u) {
    m->left[u] = -1; m->right[u] = -1; m->height[u] = 0;
    if (m->flen == m->fcap) {
        m->fcap = m->fcap ? m->fcap * 2 : 16;
        m->free_list = (int32_t*)realloc(m->free_list, m->fcap * sizeof(int32_t));
    }
    m->free_list[m->flen++] = u;
}

static void avl_set(AvlMap* m, int64_t k, int64_t v) {
    if (m->root < 0) { m->root = alloc_node(m, k, v); m->count = 1; return; }
    int32_t pn[64], pd[64];
    int depth = 0;
    int32_t cur = m->root;
    while (cur >= 0) {
        if (k == m->keys[cur]) { m->vals[cur] = v; return; }
        pn[depth] = cur;
        if (k < m->keys[cur]) { pd[depth] = -1; cur = m->left[cur]; }
        else { pd[depth] = 1; cur = m->right[cur]; }
        depth++;
    }
    int32_t child = alloc_node(m, k, v);
    for (int i = depth - 1; i >= 0; i--) {
        int32_t p = pn[i];
        if (pd[i] < 0) m->left[p] = child; else m->right[p] = child;
        child = rebal(m, p);
    }
    m->root = child;
    m->count++;
}

static int64_t avl_get_or(const AvlMap* m, int64_t k, int64_t def) {
    int32_t cur = m->root;
    while (cur >= 0) {
        if (k == m->keys[cur]) return m->vals[cur];
        cur = k < m->keys[cur] ? m->left[cur] : m->right[cur];
    }
    return def;
}

static int64_t avl_remove(AvlMap* m, int64_t k) {
    if (m->root < 0) return 0;
    int32_t pn[64], pd[64];
    int depth = 0;
    int32_t cur = m->root;
    while (cur >= 0) {
        if (k == m->keys[cur]) break;
        pn[depth] = cur;
        if (k < m->keys[cur]) { pd[depth] = -1; cur = m->left[cur]; }
        else { pd[depth] = 1; cur = m->right[cur]; }
        depth++;
    }
    if (cur < 0) return 0;
    int64_t old_v = m->vals[cur];
    int32_t target = cur;
    if (m->left[cur] >= 0 && m->right[cur] >= 0) {
        pn[depth] = cur; pd[depth] = 1; depth++;
        int32_t succ = m->right[cur];
        while (m->left[succ] >= 0) {
            pn[depth] = succ; pd[depth] = -1; depth++;
            succ = m->left[succ];
        }
        m->keys[cur] = m->keys[succ];
        m->vals[cur] = m->vals[succ];
        target = succ;
    }
    int32_t child = m->left[target] >= 0 ? m->left[target] : m->right[target];
    free_node(m, target);
    for (int i = depth - 1; i >= 0; i--) {
        int32_t p = pn[i];
        if (pd[i] < 0) m->left[p] = child; else m->right[p] = child;
        child = rebal(m, p);
    }
    m->root = child;
    m->count--;
    return old_v;
}

static int64_t avl_floor(const AvlMap* m, int64_t target) {
    int32_t cur = m->root, best = -1;
    while (cur >= 0) {
        if (target == m->keys[cur]) return m->keys[cur];
        if (target > m->keys[cur]) { best = cur; cur = m->right[cur]; }
        else cur = m->left[cur];
    }
    return best < 0 ? 0 : m->keys[best];
}

int main(void) {
    const int64_t n = 50000;
    int64_t* keys = (int64_t*)malloc((size_t)n * sizeof(int64_t));
    for (int64_t i = 0; i < n; i++) keys[i] = rng_next() & 0xFFFFFLL;
    AvlMap m = {0}; m.root = -1;
    for (int64_t i = 0; i < n; i++) avl_set(&m, keys[i], i * 3 + 1);
    int64_t checksum = 0;
    for (int64_t i = 0; i < n; i++) checksum += avl_get_or(&m, keys[i], 0);
    for (int64_t i = 0; i < n; i += 2) checksum += avl_remove(&m, keys[i]);
    for (int64_t i = 0; i < n; i++) checksum += avl_get_or(&m, keys[i], 0);
    for (int64_t q = 0; q < 2000; q++) checksum += avl_floor(&m, (rng_next() & 0xFFFFFLL));
    checksum += m.count;
    printf("%lld\n", (long long)checksum);
    free(m.keys); free(m.vals); free(m.left); free(m.right); free(m.height); free(m.free_list); free(keys);
    return 0;
}
