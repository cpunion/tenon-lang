use std::cmp::Reverse;
use std::collections::BinaryHeap;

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

fn main() {
    let mut rng = Rng(246813579);
    let mut h: BinaryHeap<Reverse<i64>> = BinaryHeap::new();
    for _ in 0..100_000 {
        h.push(Reverse(rng.next() & 0x3FFF_FFFF));
    }
    let mut checksum: i64 = 0;
    for step in 0..200_000i64 {
        let v = h.pop().map(|r| r.0).unwrap_or(0);
        checksum += v * ((step & 7) + 1);
        h.push(Reverse(rng.next() & 0x3FFF_FFFF));
    }
    let mut prev: i64 = -1;
    let mut k: i64 = 0;
    while let Some(Reverse(v)) = h.pop() {
        assert!(v >= prev);
        prev = v;
        checksum += v * ((k & 3) + 1);
        k += 1;
    }
    println!("{}", checksum);
}
