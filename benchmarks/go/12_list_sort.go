package main

import (
	"fmt"
	"slices"
)

var rngState uint64 = 987654321

func rngNext() int64 {
	rngState += 0x9e3779b97f4a7c15
	z := rngState
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
	z = (z ^ (z >> 27)) * 0x94d049bb133111eb
	return int64(z ^ (z >> 31))
}

func main() {
	const n = 200000
	xs := make([]int64, n)
	for i := 0; i < n; i++ {
		xs[i] = rngNext() & 0x3FFFFFFF
	}
	slices.Sort(xs)
	checksum := xs[0] + xs[n/2] + xs[n-1]
	for q := 0; q < 100000; q++ {
		var target int64
		if (q & 1) == 0 {
			target = xs[(q*7)%n]
		} else {
			target = rngNext() & 0x3FFFFFFF
		}
		idx, _ := slices.BinarySearch(xs, target)
		checksum += int64(idx)
	}
	fmt.Println(checksum)
}
