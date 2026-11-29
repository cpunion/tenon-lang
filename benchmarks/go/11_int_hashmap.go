package main

import "fmt"

var rngState uint64 = 123456789

func rngNext() int64 {
	rngState += 0x9e3779b97f4a7c15
	z := rngState
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
	z = (z ^ (z >> 27)) * 0x94d049bb133111eb
	return int64(z ^ (z >> 31))
}

func main() {
	const n = 200000
	keys := make([]int64, n)
	for i := 0; i < n; i++ {
		keys[i] = rngNext() & 0x7FFFFFFF
	}
	m := make(map[int64]int64)
	for i := 0; i < n; i++ {
		m[keys[i]] = int64(i)*7 + 3
	}
	for i := 0; i < 50000; i++ {
		m[keys[i]] = int64(i)*13 + 1
	}
	var checksum int64 = 0
	for i := 0; i < n; i++ {
		checksum += m[keys[i]]
		checksum += m[keys[i]^0x40000000]
	}
	for i := 0; i < n; i += 2 {
		delete(m, keys[i])
	}
	for i := 0; i < n; i++ {
		checksum += m[keys[i]]
	}
	checksum += int64(len(m))
	fmt.Println(checksum)
}
