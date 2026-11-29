struct Rng(u64);
impl Rng {
    fn next(&mut self) -> i64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        (z ^ (z >> 31)) as i64
    }
}

#[derive(Clone, Copy)]
struct Order {
    id: i64,
    price: i64,
    qty: i64,
    side: i64,
}

fn main() {
    let n = 500_000usize;
    let mut rng = Rng(7777777);
    let mut xs: Vec<Order> = Vec::new();
    for i in 0..n {
        let r = rng.next();
        xs.push(Order {
            id: i as i64,
            price: (r & 65535) + 100,
            qty: ((r >> 16) & 1023) + 1,
            side: (r >> 26) & 1,
        });
    }
    let mut checksum: i64 = 0;
    for pass in 0..5i64 {
        for i in 0..n {
            let o = xs[i];
            let np = o.price ^ (o.side + pass + 1);
            let nq = o.qty + 1;
            xs[i] = Order {
                id: o.id,
                price: np,
                qty: nq,
                side: o.side,
            };
            checksum = checksum.wrapping_add(np.wrapping_mul(nq));
        }
    }
    for o in &xs {
        checksum = checksum.wrapping_add(o.id + o.price + o.qty + o.side);
    }
    println!("{}", checksum);
}
