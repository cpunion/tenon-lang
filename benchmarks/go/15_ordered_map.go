package main

import "fmt"

var rngState uint64 = 314159265

func rngNext() int64 {
	rngState += 0x9e3779b97f4a7c15
	z := rngState
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
	z = (z ^ (z >> 27)) * 0x94d049bb133111eb
	return int64(z ^ (z >> 31))
}

type AvlMap struct {
	keys     []int64
	vals     []int64
	left     []int32
	right    []int32
	height   []int32
	freeList []int32
	root     int32
	count    int64
}

func newAvl() *AvlMap { return &AvlMap{root: -1} }
func (m *AvlMap) nh(u int32) int32 {
	if u < 0 {
		return 0
	}
	return m.height[u]
}
func (m *AvlMap) updH(u int32) {
	hl, hr := m.nh(m.left[u]), m.nh(m.right[u])
	if hl > hr {
		m.height[u] = hl + 1
	} else {
		m.height[u] = hr + 1
	}
}
func (m *AvlMap) bf(u int32) int32 {
	if u < 0 {
		return 0
	}
	return m.nh(m.left[u]) - m.nh(m.right[u])
}
func (m *AvlMap) rotR(y int32) int32 {
	x := m.left[y]
	t2 := m.right[x]
	m.right[x] = y
	m.left[y] = t2
	m.updH(y)
	m.updH(x)
	return x
}
func (m *AvlMap) rotL(x int32) int32 {
	y := m.right[x]
	t2 := m.left[y]
	m.left[y] = x
	m.right[x] = t2
	m.updH(x)
	m.updH(y)
	return y
}
func (m *AvlMap) rebal(u int32) int32 {
	m.updH(u)
	b := m.bf(u)
	if b > 1 {
		l := m.left[u]
		if m.bf(l) < 0 {
			m.left[u] = m.rotL(l)
		}
		return m.rotR(u)
	}
	if b < -1 {
		r := m.right[u]
		if m.bf(r) > 0 {
			m.right[u] = m.rotR(r)
		}
		return m.rotL(u)
	}
	return u
}
func (m *AvlMap) allocNode(k, v int64) int32 {
	if n := len(m.freeList); n > 0 {
		u := m.freeList[n-1]
		m.freeList = m.freeList[:n-1]
		m.keys[u], m.vals[u], m.left[u], m.right[u], m.height[u] = k, v, -1, -1, 1
		return u
	}
	u := int32(len(m.keys))
	m.keys = append(m.keys, k)
	m.vals = append(m.vals, v)
	m.left = append(m.left, -1)
	m.right = append(m.right, -1)
	m.height = append(m.height, 1)
	return u
}
func (m *AvlMap) freeNode(u int32) {
	m.left[u], m.right[u], m.height[u] = -1, -1, 0
	m.freeList = append(m.freeList, u)
}
func (m *AvlMap) Set(k, v int64) {
	if m.root < 0 {
		m.root = m.allocNode(k, v)
		m.count = 1
		return
	}
	var pn [64]int32
	var pd [64]int8
	depth := 0
	cur := m.root
	for cur >= 0 {
		if k == m.keys[cur] {
			m.vals[cur] = v
			return
		}
		pn[depth] = cur
		if k < m.keys[cur] {
			pd[depth] = -1
			cur = m.left[cur]
		} else {
			pd[depth] = 1
			cur = m.right[cur]
		}
		depth++
	}
	child := m.allocNode(k, v)
	for i := depth - 1; i >= 0; i-- {
		p := pn[i]
		if pd[i] < 0 {
			m.left[p] = child
		} else {
			m.right[p] = child
		}
		child = m.rebal(p)
	}
	m.root = child
	m.count++
}
func (m *AvlMap) GetOr(k, def int64) int64 {
	cur := m.root
	for cur >= 0 {
		if k == m.keys[cur] {
			return m.vals[cur]
		}
		if k < m.keys[cur] {
			cur = m.left[cur]
		} else {
			cur = m.right[cur]
		}
	}
	return def
}
func (m *AvlMap) Remove(k int64) int64 {
	if m.root < 0 {
		return 0
	}
	var pn [64]int32
	var pd [64]int8
	depth := 0
	cur := m.root
	for cur >= 0 {
		if k == m.keys[cur] {
			break
		}
		pn[depth] = cur
		if k < m.keys[cur] {
			pd[depth] = -1
			cur = m.left[cur]
		} else {
			pd[depth] = 1
			cur = m.right[cur]
		}
		depth++
	}
	if cur < 0 {
		return 0
	}
	oldV := m.vals[cur]
	target := cur
	if m.left[cur] >= 0 && m.right[cur] >= 0 {
		pn[depth], pd[depth] = cur, 1
		depth++
		succ := m.right[cur]
		for m.left[succ] >= 0 {
			pn[depth], pd[depth] = succ, -1
			depth++
			succ = m.left[succ]
		}
		m.keys[cur], m.vals[cur] = m.keys[succ], m.vals[succ]
		target = succ
	}
	child := m.right[target]
	if m.left[target] >= 0 {
		child = m.left[target]
	}
	m.freeNode(target)
	for i := depth - 1; i >= 0; i-- {
		p := pn[i]
		if pd[i] < 0 {
			m.left[p] = child
		} else {
			m.right[p] = child
		}
		child = m.rebal(p)
	}
	m.root = child
	m.count--
	return oldV
}
func (m *AvlMap) Floor(target int64) int64 {
	cur := m.root
	best := int32(-1)
	for cur >= 0 {
		if target == m.keys[cur] {
			return m.keys[cur]
		}
		if target > m.keys[cur] {
			best = cur
			cur = m.right[cur]
		} else {
			cur = m.left[cur]
		}
	}
	if best < 0 {
		return 0
	}
	return m.keys[best]
}

func main() {
	const n = 50000
	keys := make([]int64, n)
	for i := 0; i < n; i++ {
		keys[i] = rngNext() & 0xFFFFF
	}
	m := newAvl()
	for i := 0; i < n; i++ {
		m.Set(keys[i], int64(i)*3+1)
	}
	var checksum int64 = 0
	for i := 0; i < n; i++ {
		checksum += m.GetOr(keys[i], 0)
	}
	for i := 0; i < n; i += 2 {
		checksum += m.Remove(keys[i])
	}
	for i := 0; i < n; i++ {
		checksum += m.GetOr(keys[i], 0)
	}
	for q := 0; q < 2000; q++ {
		checksum += m.Floor(rngNext() & 0xFFFFF)
	}
	checksum += m.count
	fmt.Println(checksum)
}
