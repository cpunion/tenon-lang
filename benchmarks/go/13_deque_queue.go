package main

import "fmt"

type Deque struct {
	buf   []int64
	head  int
	count int
}

func (d *Deque) grow() {
	ncap := 8
	if len(d.buf) > 0 {
		ncap = len(d.buf) * 2
	}
	nb := make([]int64, ncap)
	if d.count > 0 {
		mask := len(d.buf) - 1
		for i := 0; i < d.count; i++ {
			nb[i] = d.buf[(d.head+i)&mask]
		}
	}
	d.buf = nb
	d.head = 0
}

func (d *Deque) PushBack(v int64) {
	if d.count >= len(d.buf) {
		d.grow()
	}
	mask := len(d.buf) - 1
	d.buf[(d.head+d.count)&mask] = v
	d.count++
}

func (d *Deque) PushFront(v int64) {
	if d.count >= len(d.buf) {
		d.grow()
	}
	mask := len(d.buf) - 1
	d.head = (d.head - 1) & mask
	d.buf[d.head] = v
	d.count++
}

func (d *Deque) PopFront() int64 {
	if d.count == 0 {
		return 0
	}
	mask := len(d.buf) - 1
	v := d.buf[d.head]
	d.count--
	if d.count == 0 {
		d.head = 0
	} else {
		d.head = (d.head + 1) & mask
	}
	return v
}

func (d *Deque) PopBack() int64 {
	if d.count == 0 {
		return 0
	}
	mask := len(d.buf) - 1
	v := d.buf[(d.head+d.count-1)&mask]
	d.count--
	if d.count == 0 {
		d.head = 0
	}
	return v
}

func main() {
	var dq Deque
	for i := int64(0); i < 4096; i++ {
		if (i & 1) == 0 {
			dq.PushBack(i*3 + 1)
		} else {
			dq.PushFront(i*5 + 2)
		}
	}
	var checksum int64 = 0
	for step := int64(0); step < 1000000; step++ {
		if (step & 1) == 0 {
			dq.PushBack(step*7 + 11)
			checksum += dq.PopFront()
		} else {
			dq.PushFront(step*13 + 17)
			checksum += dq.PopBack()
		}
		if (step & 15) == 0 {
			mask := len(dq.buf) - 1
			checksum += dq.buf[dq.head] + dq.buf[(dq.head+dq.count-1)&mask]
		}
	}
	for k := 0; dq.count > 0; k++ {
		if (k & 1) == 0 {
			checksum += dq.PopFront()
		} else {
			checksum += dq.PopBack()
		}
	}
	fmt.Println(checksum)
}
