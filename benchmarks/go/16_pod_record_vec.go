package main

import "fmt"

var rngState uint64 = 7777777

func rngNext() int64 {
	rngState += 0x9e3779b97f4a7c15
	z := rngState
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
	z = (z ^ (z >> 27)) * 0x94d049bb133111eb
	return int64(z ^ (z >> 31))
}

type Order struct {
	id, price, qty, side int64
}

func main() {
	const n = 500000
	var xs []Order
	for i := int64(0); i < n; i++ {
		r := rngNext()
		xs = append(xs, Order{
			id:    i,
			price: (r & 65535) + 100,
			qty:   ((r >> 16) & 1023) + 1,
			side:  (r >> 26) & 1,
		})
	}
	var checksum int64 = 0
	for pass := int64(0); pass < 5; pass++ {
		for i := 0; i < n; i++ {
			o := xs[i]
			np := o.price ^ (o.side + pass + 1)
			nq := o.qty + 1
			xs[i] = Order{o.id, np, nq, o.side}
			checksum += np * nq
		}
	}
	for i := 0; i < n; i++ {
		o := xs[i]
		checksum += o.id + o.price + o.qty + o.side
	}
	fmt.Println(checksum)
}
