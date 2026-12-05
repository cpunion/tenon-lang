// Benchmark 17 (C): Highly Dynamic, Frequently Cyclic Graph Churn (Generational SlotMap + Flat Edge Pool)
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct { int32_t index; int32_t gen; } Handle;

typedef struct {
    int32_t* slot_gen;
    int64_t* node_val;
    int32_t* head_edge;
    int32_t* free_nodes;
    int32_t  n_slots, cap_slots, n_free_nodes, cap_free_nodes;

    int32_t* edge_to_slot;
    int32_t* edge_to_gen;
    int32_t* edge_next;
    int32_t* free_edges;
    int32_t  n_edges, cap_edges, n_free_edges, cap_free_edges;

    int64_t  live_nodes;
} CyclicGraph;

static inline int64_t next_lcg(int64_t s) {
    return (int64_t)(((uint64_t)s * 6364136223846793005ULL + 1442695040888963407ULL) & 0x7FFFFFFFFFFFFFFFULL);
}

static void cg_init(CyclicGraph* g) {
    g->cap_slots = 65536;
    g->slot_gen = (int32_t*)malloc(sizeof(int32_t) * g->cap_slots);
    g->node_val = (int64_t*)malloc(sizeof(int64_t) * g->cap_slots);
    g->head_edge = (int32_t*)malloc(sizeof(int32_t) * g->cap_slots);
    g->cap_free_nodes = 65536;
    g->free_nodes = (int32_t*)malloc(sizeof(int32_t) * g->cap_free_nodes);
    g->n_slots = 0; g->n_free_nodes = 0;

    g->cap_edges = 262144;
    g->edge_to_slot = (int32_t*)malloc(sizeof(int32_t) * g->cap_edges);
    g->edge_to_gen = (int32_t*)malloc(sizeof(int32_t) * g->cap_edges);
    g->edge_next = (int32_t*)malloc(sizeof(int32_t) * g->cap_edges);
    g->cap_free_edges = 262144;
    g->free_edges = (int32_t*)malloc(sizeof(int32_t) * g->cap_free_edges);
    g->n_edges = 0; g->n_free_edges = 0;
    g->live_nodes = 0;
}

static inline int cg_valid(const CyclicGraph* g, Handle h) {
    if (h.index < 0 || h.index >= g->n_slots) return 0;
    int32_t sg = g->slot_gen[h.index];
    return (sg & 1) == 1 && sg == h.gen;
}

static Handle cg_add_node(CyclicGraph* g, int64_t val) {
    if (g->n_free_nodes > 0) {
        int32_t slot = g->free_nodes[--g->n_free_nodes];
        int32_t ng = g->slot_gen[slot] + 1;
        g->slot_gen[slot] = ng;
        g->node_val[slot] = val;
        g->head_edge[slot] = -1;
        g->live_nodes++;
        Handle h = { slot, ng };
        return h;
    }
    if (g->n_slots >= g->cap_slots) {
        g->cap_slots *= 2;
        g->slot_gen = (int32_t*)realloc(g->slot_gen, sizeof(int32_t) * g->cap_slots);
        g->node_val = (int64_t*)realloc(g->node_val, sizeof(int64_t) * g->cap_slots);
        g->head_edge = (int32_t*)realloc(g->head_edge, sizeof(int32_t) * g->cap_slots);
    }
    int32_t slot = g->n_slots++;
    g->slot_gen[slot] = 1;
    g->node_val[slot] = val;
    g->head_edge[slot] = -1;
    g->live_nodes++;
    Handle h = { slot, 1 };
    return h;
}

static void cg_push_free_edge(CyclicGraph* g, int32_t e) {
    if (g->n_free_edges >= g->cap_free_edges) {
        g->cap_free_edges *= 2;
        g->free_edges = (int32_t*)realloc(g->free_edges, sizeof(int32_t) * g->cap_free_edges);
    }
    g->free_edges[g->n_free_edges++] = e;
}

static void cg_add_edge(CyclicGraph* g, Handle from, Handle to) {
    if (!cg_valid(g, from) || !cg_valid(g, to)) return;
    int32_t prev = g->head_edge[from.index];
    int32_t eidx;
    if (g->n_free_edges > 0) {
        eidx = g->free_edges[--g->n_free_edges];
    } else {
        if (g->n_edges >= g->cap_edges) {
            g->cap_edges *= 2;
            g->edge_to_slot = (int32_t*)realloc(g->edge_to_slot, sizeof(int32_t) * g->cap_edges);
            g->edge_to_gen = (int32_t*)realloc(g->edge_to_gen, sizeof(int32_t) * g->cap_edges);
            g->edge_next = (int32_t*)realloc(g->edge_next, sizeof(int32_t) * g->cap_edges);
        }
        eidx = g->n_edges++;
    }
    g->edge_to_slot[eidx] = to.index;
    g->edge_to_gen[eidx] = to.gen;
    g->edge_next[eidx] = prev;
    g->head_edge[from.index] = eidx;
}

static void cg_remove_node(CyclicGraph* g, Handle h) {
    if (!cg_valid(g, h)) return;
    int32_t slot = h.index;
    int32_t cur = g->head_edge[slot];
    while (cur >= 0) {
        int32_t nxt = g->edge_next[cur];
        g->edge_to_slot[cur] = -1;
        g->edge_next[cur] = -1;
        cg_push_free_edge(g, cur);
        cur = nxt;
    }
    g->head_edge[slot] = -1;
    g->slot_gen[slot] += 1;
    g->node_val[slot] = 0;
    if (g->n_free_nodes >= g->cap_free_nodes) {
        g->cap_free_nodes *= 2;
        g->free_nodes = (int32_t*)realloc(g->free_nodes, sizeof(int32_t) * g->cap_free_nodes);
    }
    g->free_nodes[g->n_free_nodes++] = slot;
    g->live_nodes--;
}

static void cg_compact_node_edges(CyclicGraph* g, Handle h) {
    if (!cg_valid(g, h)) return;
    int32_t slot = h.index;
    int32_t prev = -1;
    int32_t cur = g->head_edge[slot];
    while (cur >= 0) {
        int32_t nxt = g->edge_next[cur];
        int32_t ts = g->edge_to_slot[cur];
        int32_t tg = g->edge_to_gen[cur];
        if (ts >= 0 && ts < g->n_slots && g->slot_gen[ts] == tg) {
            prev = cur;
        } else {
            if (prev < 0) g->head_edge[slot] = nxt;
            else g->edge_next[prev] = nxt;
            g->edge_to_slot[cur] = -1;
            g->edge_next[cur] = -1;
            cg_push_free_edge(g, cur);
        }
        cur = nxt;
    }
}

static int64_t cg_sum_2hop(const CyclicGraph* g, Handle start, int max_edges) {
    if (!cg_valid(g, start)) return 0;
    uint64_t acc = (uint64_t)g->node_val[start.index];
    int32_t e1 = g->head_edge[start.index];
    int seen1 = 0;
    while (e1 >= 0 && seen1 < max_edges) {
        int32_t s1 = g->edge_to_slot[e1];
        int32_t g1 = g->edge_to_gen[e1];
        if (s1 >= 0 && s1 < g->n_slots && g->slot_gen[s1] == g1) {
            acc += (uint64_t)g->node_val[s1];
            int32_t e2 = g->head_edge[s1];
            int seen2 = 0;
            while (e2 >= 0 && seen2 < max_edges) {
                int32_t s2 = g->edge_to_slot[e2];
                int32_t g2 = g->edge_to_gen[e2];
                if (s2 >= 0 && s2 < g->n_slots && g->slot_gen[s2] == g2) {
                    acc += (uint64_t)g->node_val[s2] * 3ULL;
                }
                e2 = g->edge_next[e2];
                seen2++;
            }
        }
        e1 = g->edge_next[e1];
        seen1++;
    }
    return (int64_t)acc;
}

int main(void) {
    const int n = 40000;
    const int churn = 120000;
    CyclicGraph g;
    cg_init(&g);
    Handle* handles = (Handle*)malloc(sizeof(Handle) * n);
    int64_t rng = 123456789012345LL;

    for (int i = 0; i < n; i++) {
        handles[i] = cg_add_node(&g, (int64_t)((i * 131 + 17) & 65535));
    }
    for (int e = 0; e < n; e++) {
        int nxt = (e + 1 == n) ? 0 : (e + 1);
        int prv = (e == 0) ? (n - 1) : (e - 1);
        rng = next_lcg(rng);
        int rnd = (int)((rng >> 16) % n);
        cg_add_edge(&g, handles[e], handles[nxt]);
        cg_add_edge(&g, handles[e], handles[prv]);
        cg_add_edge(&g, handles[e], handles[rnd]);
    }

    uint64_t checksum = 0;
    for (int step = 0; step < churn; step++) {
        rng = next_lcg(rng);
        int idx = (int)((rng >> 16) % n);
        cg_remove_node(&g, handles[idx]);
        Handle nh = cg_add_node(&g, (int64_t)(((step * 37) ^ idx) & 65535));
        handles[idx] = nh;

        rng = next_lcg(rng);
        int t1 = (int)((rng >> 16) % n);
        rng = next_lcg(rng);
        int t2 = (int)((rng >> 16) % n);
        cg_add_edge(&g, nh, handles[t1]);
        cg_add_edge(&g, handles[t1], nh);
        cg_add_edge(&g, nh, handles[t2]);

        if ((step & 31) == 0) {
            cg_compact_node_edges(&g, handles[t1]);
            checksum += (uint64_t)cg_sum_2hop(&g, nh, 8);
        }
    }
    for (int k = 0; k < n; k += 8) {
        checksum += (uint64_t)cg_sum_2hop(&g, handles[k], 8);
    }
    checksum += (uint64_t)g.live_nodes;

    printf("%lld\n", (long long)(int64_t)checksum);
    free(handles);
    free(g.slot_gen); free(g.node_val); free(g.head_edge); free(g.free_nodes);
    free(g.edge_to_slot); free(g.edge_to_gen); free(g.edge_next); free(g.free_edges);
    return 0;
}
