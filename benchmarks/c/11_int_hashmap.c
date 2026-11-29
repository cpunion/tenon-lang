// Benchmark 11 (C): 200,000-key Integer HashMap (compact open-addressing, same FNV/SplitMix hash as Tenon)
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t rng_state = 123456789ULL;
static inline int64_t rng_next(void) {
    rng_state += 0x9e3779b97f4a7c15ULL;
    uint64_t z = rng_state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return (int64_t)(z ^ (z >> 31));
}

static inline int64_t hash_i64(int64_t k) {
    int64_t h = k;
    h = (int64_t)((uint64_t)(h ^ (h >> 30)) * 490278349ULL);
    h = (int64_t)((uint64_t)(h ^ (h >> 27)) * 16777619ULL);
    h = h ^ (h >> 31);
    return h & 9223372036854775807LL;
}

typedef struct {
    int64_t* buckets;
    size_t cap;
    int64_t* keys;
    int64_t* vals;
    int64_t* hashes;
    size_t elen;
    size_t ecap;
    size_t count;
    size_t used;
} IntMap;

static void imap_rehash(IntMap* m, size_t target_cap) {
    size_t cap = 8;
    while (cap < target_cap) cap <<= 1;
    size_t mask = cap - 1;
    int64_t* nb = (int64_t*)malloc(cap * sizeof(int64_t));
    for (size_t i = 0; i < cap; i++) nb[i] = -1;
    for (size_t i = 0; i < m->elen; i++) {
        size_t slot = (size_t)m->hashes[i] & mask;
        while (nb[slot] != -1) slot = (slot + 1) & mask;
        nb[slot] = (int64_t)i;
    }
    free(m->buckets);
    m->buckets = nb;
    m->cap = cap;
    m->used = m->elen;
}

static void imap_set(IntMap* m, int64_t key, int64_t val) {
    if (m->cap == 0) {
        imap_rehash(m, 8);
    } else if ((m->used + 1) * 10 >= m->cap * 7) {
        imap_rehash(m, (m->count + 1) * 2 >= m->cap ? m->cap * 2 : m->cap);
    }
    size_t mask = m->cap - 1;
    int64_t h = hash_i64(key);
    size_t slot = (size_t)h & mask;
    int64_t first_tomb = -1;
    for (;;) {
        int64_t idx = m->buckets[slot];
        if (idx == -1) {
            size_t target = first_tomb >= 0 ? (size_t)first_tomb : slot;
            if (m->elen == m->ecap) {
                m->ecap = m->ecap ? m->ecap * 2 : 16;
                m->keys = (int64_t*)realloc(m->keys, m->ecap * sizeof(int64_t));
                m->vals = (int64_t*)realloc(m->vals, m->ecap * sizeof(int64_t));
                m->hashes = (int64_t*)realloc(m->hashes, m->ecap * sizeof(int64_t));
            }
            size_t ni = m->elen++;
            m->keys[ni] = key;
            m->vals[ni] = val;
            m->hashes[ni] = h;
            m->buckets[target] = (int64_t)ni;
            m->count++;
            if (first_tomb < 0) m->used++;
            return;
        }
        if (idx == -2) {
            if (first_tomb < 0) first_tomb = (int64_t)slot;
        } else if (m->hashes[idx] == h && m->keys[idx] == key) {
            m->vals[idx] = val;
            return;
        }
        slot = (slot + 1) & mask;
    }
}

static int64_t imap_get_or(const IntMap* m, int64_t key, int64_t def) {
    if (m->count == 0 || m->cap == 0) return def;
    size_t mask = m->cap - 1;
    int64_t h = hash_i64(key);
    size_t slot = (size_t)h & mask;
    for (;;) {
        int64_t idx = m->buckets[slot];
        if (idx == -1) return def;
        if (idx >= 0 && m->hashes[idx] == h && m->keys[idx] == key) {
            return m->vals[idx];
        }
        slot = (slot + 1) & mask;
    }
}

static void imap_remove(IntMap* m, int64_t key) {
    if (m->count == 0 || m->cap == 0) return;
    size_t mask = m->cap - 1;
    int64_t h = hash_i64(key);
    size_t slot = (size_t)h & mask;
    for (;;) {
        int64_t idx = m->buckets[slot];
        if (idx == -1) return;
        if (idx >= 0 && m->hashes[idx] == h && m->keys[idx] == key) {
            size_t last = m->elen - 1;
            m->buckets[slot] = -2;
            if ((size_t)idx != last) {
                int64_t lh = m->hashes[last];
                m->keys[idx] = m->keys[last];
                m->vals[idx] = m->vals[last];
                m->hashes[idx] = lh;
                size_t bs = (size_t)lh & mask;
                for (;;) {
                    if (m->buckets[bs] == (int64_t)last) {
                        m->buckets[bs] = idx;
                        break;
                    }
                    bs = (bs + 1) & mask;
                }
            }
            m->elen--;
            m->count--;
            return;
        }
        slot = (slot + 1) & mask;
    }
}

int main(void) {
    const int64_t n = 200000;
    int64_t* keys = (int64_t*)malloc((size_t)n * sizeof(int64_t));
    for (int64_t i = 0; i < n; i++) {
        keys[i] = rng_next() & 0x7FFFFFFFLL;
    }
    IntMap m;
    memset(&m, 0, sizeof(m));
    for (int64_t i = 0; i < n; i++) {
        imap_set(&m, keys[i], i * 7 + 3);
    }
    for (int64_t i = 0; i < 50000; i++) {
        imap_set(&m, keys[i], i * 13 + 1);
    }
    int64_t checksum = 0;
    for (int64_t i = 0; i < n; i++) {
        checksum += imap_get_or(&m, keys[i], 0);
        checksum += imap_get_or(&m, keys[i] ^ 0x40000000LL, 0);
    }
    for (int64_t i = 0; i < n; i += 2) {
        imap_remove(&m, keys[i]);
    }
    for (int64_t i = 0; i < n; i++) {
        checksum += imap_get_or(&m, keys[i], 0);
    }
    checksum += (int64_t)m.count;
    printf("%lld\n", (long long)checksum);
    free(m.buckets);
    free(m.keys);
    free(m.vals);
    free(m.hashes);
    free(keys);
    return 0;
}
