// Benchmark 17 (Go): Highly Dynamic, Frequently Cyclic Graph Churn (Idiomatic GC Cyclic `*Node` Pointers)
package main

import "fmt"

type Node struct {
	val   int64
	alive bool
	edges []*Node
}

func nextLCG(s int64) int64 {
	return (s*6364136223846793005 + 1442695040888963407) & 9223372036854775807
}

func compactEdges(nd *Node) {
	if !nd.alive {
		return
	}
	w := 0
	for _, dst := range nd.edges {
		if dst.alive {
			nd.edges[w] = dst
			w++
		}
	}
	for i := w; i < len(nd.edges); i++ {
		nd.edges[i] = nil
	}
	nd.edges = nd.edges[:w]
}

func sum2Hop(start *Node, maxEdges int) int64 {
	if !start.alive {
		return 0
	}
	acc := start.val
	seen1 := 0
	for i := len(start.edges) - 1; i >= 0 && seen1 < maxEdges; i-- {
		n1 := start.edges[i]
		if n1.alive {
			acc += n1.val
			seen2 := 0
			for j := len(n1.edges) - 1; j >= 0 && seen2 < maxEdges; j-- {
				n2 := n1.edges[j]
				if n2.alive {
					acc += n2.val * 3
				}
				seen2++
			}
		}
		seen1++
	}
	return acc
}

func main() {
	const n = 40000
	const churn = 120000
	nodes := make([]*Node, n)
	var rng int64 = 123456789012345
	liveNodes := int64(n)

	for i := 0; i < n; i++ {
		nodes[i] = &Node{val: int64((i*131 + 17) & 65535), alive: true}
	}
	for e := 0; e < n; e++ {
		nxt := e + 1
		if nxt == n {
			nxt = 0
		}
		prv := e - 1
		if prv < 0 {
			prv = n - 1
		}
		rng = nextLCG(rng)
		rnd := int((rng >> 16) % n)
		nodes[e].edges = append(nodes[e].edges, nodes[nxt], nodes[prv], nodes[rnd])
	}

	var checksum int64 = 0
	for step := 0; step < churn; step++ {
		rng = nextLCG(rng)
		idx := int((rng >> 16) % n)
		old := nodes[idx]
		old.alive = false
		old.edges = nil
		liveNodes--

		nh := &Node{val: int64(((step * 37) ^ idx) & 65535), alive: true}
		nodes[idx] = nh
		liveNodes++

		rng = nextLCG(rng)
		t1 := int((rng >> 16) % n)
		rng = nextLCG(rng)
		t2 := int((rng >> 16) % n)
		nh.edges = append(nh.edges, nodes[t1])
		nodes[t1].edges = append(nodes[t1].edges, nh)
		nh.edges = append(nh.edges, nodes[t2])

		if (step & 31) == 0 {
			compactEdges(nodes[t1])
			checksum += sum2Hop(nh, 8)
		}
	}
	for k := 0; k < n; k += 8 {
		checksum += sum2Hop(nodes[k], 8)
	}
	checksum += liveNodes
	fmt.Println(checksum)
}
