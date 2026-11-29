// Benchmark 16 (C): 500,000-element Contiguous 4-field POD Struct Vector (push + 5x scan/mutate)
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static uint64_t rng_state = 7777777ULL;
static inline int64_t rng_next(void) {
    rng_state += 0x9e3779b97f4a7c15ULL;
    uint64_t z = rng_state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return (int64_t)(z ^ (z >> 31));
}

typedef struct {
    int64_t id;
    int64_t price;
    int64_t qty;
    int64_t side;
} Order;

int main(void) {
    const int64_t n = 500000;
    size_t cap = 4;
    size_t len = 0;
    Order* xs = (Order*)malloc(cap * sizeof(Order));
    for (int64_t i = 0; i < n; i++) {
        if (len == cap) {
            cap *= 2;
            xs = (Order*)realloc(xs, cap * sizeof(Order));
        }
        int64_t r = rng_next();
        xs[len++] = (Order){ i, (r & 65535) + 100, ((r >> 16) & 1023) + 1, (r >> 26) & 1 };
    }
    int64_t checksum = 0;
    for (int pass = 0; pass < 5; pass++) {
        for (int64_t i = 0; i < n; i++) {
            Order o = xs[i];
            int64_t np = o.price ^ (o.side + pass + 1);
            int64_t nq = o.qty + 1;
            xs[i] = (Order){ o.id, np, nq, o.side };
            checksum += np * nq;
        }
    }
    for (int64_t i = 0; i < n; i++) {
        checksum += xs[i].id + xs[i].price + xs[i].qty + xs[i].side;
    }
    printf("%lld\n", (long long)checksum);
    free(xs);
    return 0;
}
