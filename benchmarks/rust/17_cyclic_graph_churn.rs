// Benchmark 17 (Rust): Highly Dynamic, Frequently Cyclic Graph Churn (Generational SlotMap + Flat Edge Pool)

#[derive(Clone, Copy)]
struct Handle {
    index: i32,
    gen: i32,
}

struct CyclicGraph {
    slot_gen: Vec<i32>,
    node_val: Vec<i64>,
    head_edge: Vec<i32>,
    free_nodes: Vec<i32>,
    edge_to_slot: Vec<i32>,
    edge_to_gen: Vec<i32>,
    edge_next: Vec<i32>,
    free_edges: Vec<i32>,
    live_nodes: i64,
}

#[inline]
fn next_lcg(s: i64) -> i64 {
    (s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407)) & 9223372036854775807
}

impl CyclicGraph {
    fn new() -> Self {
        Self {
            slot_gen: Vec::new(),
            node_val: Vec::new(),
            head_edge: Vec::new(),
            free_nodes: Vec::new(),
            edge_to_slot: Vec::new(),
            edge_to_gen: Vec::new(),
            edge_next: Vec::new(),
            free_edges: Vec::new(),
            live_nodes: 0,
        }
    }

    #[inline]
    fn is_valid(&self, h: Handle) -> bool {
        if h.index < 0 || (h.index as usize) >= self.slot_gen.len() {
            return false;
        }
        let g = self.slot_gen[h.index as usize];
        (g & 1) == 1 && g == h.gen
    }

    fn add_node(&mut self, val: i64) -> Handle {
        if let Some(slot) = self.free_nodes.pop() {
            let s = slot as usize;
            let ng = self.slot_gen[s] + 1;
            self.slot_gen[s] = ng;
            self.node_val[s] = val;
            self.head_edge[s] = -1;
            self.live_nodes += 1;
            return Handle { index: slot, gen: ng };
        }
        let slot = self.slot_gen.len() as i32;
        self.slot_gen.push(1);
        self.node_val.push(val);
        self.head_edge.push(-1);
        self.live_nodes += 1;
        Handle { index: slot, gen: 1 }
    }

    fn add_edge(&mut self, from: Handle, to: Handle) {
        if !self.is_valid(from) || !self.is_valid(to) {
            return;
        }
        let prev = self.head_edge[from.index as usize];
        let eidx = if let Some(e) = self.free_edges.pop() {
            let eu = e as usize;
            self.edge_to_slot[eu] = to.index;
            self.edge_to_gen[eu] = to.gen;
            self.edge_next[eu] = prev;
            e
        } else {
            let e = self.edge_to_slot.len() as i32;
            self.edge_to_slot.push(to.index);
            self.edge_to_gen.push(to.gen);
            self.edge_next.push(prev);
            e
        };
        self.head_edge[from.index as usize] = eidx;
    }

    fn remove_node(&mut self, h: Handle) {
        if !self.is_valid(h) {
            return;
        }
        let s = h.index as usize;
        let mut cur = self.head_edge[s];
        while cur >= 0 {
            let cu = cur as usize;
            let nxt = self.edge_next[cu];
            self.edge_to_slot[cu] = -1;
            self.edge_next[cu] = -1;
            self.free_edges.push(cur);
            cur = nxt;
        }
        self.head_edge[s] = -1;
        self.slot_gen[s] += 1;
        self.node_val[s] = 0;
        self.free_nodes.push(h.index);
        self.live_nodes -= 1;
    }

    fn compact_node_edges(&mut self, h: Handle) {
        if !self.is_valid(h) {
            return;
        }
        let s = h.index as usize;
        let mut prev: i32 = -1;
        let mut cur = self.head_edge[s];
        while cur >= 0 {
            let cu = cur as usize;
            let nxt = self.edge_next[cu];
            let ts = self.edge_to_slot[cu];
            let tg = self.edge_to_gen[cu];
            if ts >= 0 && (ts as usize) < self.slot_gen.len() && self.slot_gen[ts as usize] == tg {
                prev = cur;
            } else {
                if prev < 0 {
                    self.head_edge[s] = nxt;
                } else {
                    self.edge_next[prev as usize] = nxt;
                }
                self.edge_to_slot[cu] = -1;
                self.edge_next[cu] = -1;
                self.free_edges.push(cur);
            }
            cur = nxt;
        }
    }

    fn sum_2hop(&self, start: Handle, max_edges: i32) -> i64 {
        if !self.is_valid(start) {
            return 0;
        }
        let mut acc = self.node_val[start.index as usize];
        let mut e1 = self.head_edge[start.index as usize];
        let mut seen1 = 0;
        while e1 >= 0 && seen1 < max_edges {
            let eu1 = e1 as usize;
            let s1 = self.edge_to_slot[eu1];
            let g1 = self.edge_to_gen[eu1];
            if s1 >= 0 && (s1 as usize) < self.slot_gen.len() && self.slot_gen[s1 as usize] == g1 {
                acc = acc.wrapping_add(self.node_val[s1 as usize]);
                let mut e2 = self.head_edge[s1 as usize];
                let mut seen2 = 0;
                while e2 >= 0 && seen2 < max_edges {
                    let eu2 = e2 as usize;
                    let s2 = self.edge_to_slot[eu2];
                    let g2 = self.edge_to_gen[eu2];
                    if s2 >= 0 && (s2 as usize) < self.slot_gen.len() && self.slot_gen[s2 as usize] == g2 {
                        acc = acc.wrapping_add(self.node_val[s2 as usize].wrapping_mul(3));
                    }
                    e2 = self.edge_next[eu2];
                    seen2 += 1;
                }
            }
            e1 = self.edge_next[eu1];
            seen1 += 1;
        }
        acc
    }
}

fn main() {
    let n: usize = 40000;
    let churn: usize = 120000;
    let mut g = CyclicGraph::new();
    let mut handles: Vec<Handle> = Vec::with_capacity(n);
    let mut rng: i64 = 123456789012345;

    for i in 0..n {
        handles.push(g.add_node(((i * 131 + 17) & 65535) as i64));
    }
    for e in 0..n {
        let nxt = if e + 1 == n { 0 } else { e + 1 };
        let prv = if e == 0 { n - 1 } else { e - 1 };
        rng = next_lcg(rng);
        let rnd = ((rng >> 16) as usize) % n;
        g.add_edge(handles[e], handles[nxt]);
        g.add_edge(handles[e], handles[prv]);
        g.add_edge(handles[e], handles[rnd]);
    }

    let mut checksum: i64 = 0;
    for step in 0..churn {
        rng = next_lcg(rng);
        let idx = ((rng >> 16) as usize) % n;
        g.remove_node(handles[idx]);
        let nh = g.add_node((((step * 37) ^ idx) & 65535) as i64);
        handles[idx] = nh;

        rng = next_lcg(rng);
        let t1 = ((rng >> 16) as usize) % n;
        rng = next_lcg(rng);
        let t2 = ((rng >> 16) as usize) % n;
        g.add_edge(nh, handles[t1]);
        g.add_edge(handles[t1], nh);
        g.add_edge(nh, handles[t2]);

        if (step & 31) == 0 {
            g.compact_node_edges(handles[t1]);
            checksum = checksum.wrapping_add(g.sum_2hop(nh, 8));
        }
    }
    let mut k = 0;
    while k < n {
        checksum = checksum.wrapping_add(g.sum_2hop(handles[k], 8));
        k += 8;
    }
    checksum = checksum.wrapping_add(g.live_nodes);
    println!("{}", checksum);
}
