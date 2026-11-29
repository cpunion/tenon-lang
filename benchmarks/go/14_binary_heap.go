package main

import (
	"container/heap"
	"fmt"
)

var rngState uint64 = 246813579

func rngNext() int64 {
	rngState += 0x9e3779b97f4a7c15
	z := rngState
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
	z = (z ^ (z >> 27)) * 0x94d049bb133111eb
	return int64(z ^ (z >> 31))
}

type IntHeap []int64

func (h IntHeap) Len() int           { return len(h) }
func (h IntHeap) Less(i, j int) bool { return h[i] < h[j] }
func (h IntHeap) Swap(i, j int)      { h[i], h[j] = h[j], h[i] }
func (h *IntHeap) Push(x any)        { *h = append(*h, x.(int64)) }
func (h *IntHeap) Pop() any {
	old := *h
	n := len(old)
	x := old[n-1]
	*h = old[:n-1]
	return x
}

func main() {
	h := &IntHeap{}
	heap.Init(h)
	for i := 0; i < 100000; i++ {
		heap.Push(h, rngNext()&0x3FFFFFFF)
	}
	var checksum int64 = 0
	for step := int64(0); step < 200000; step++ {
		v := heap.Pop(h).(int64)
		checksum += v * ((step & 7) + 1)
		heap.Push(h, rngNext()&0x3FFFFFFF)
	}
	var prev int64 = -1
	var k int64 = 0
	for h.Len() > 0 {
		v := heap.Pop(h).(int64)
		if v < prev {
			panic("unsorted heap pop")
		}
		prev = v
		checksum += v * ((k & 3) + 1)
		k++
	}
	fmt.Println(checksum)
}
