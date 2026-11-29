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
    let n = 200_000usize;
    let mut rng = Rng(987654321);
    let mut xs = Vec::with_capacity(n);
    for _ in 0..n {
        xs.push(rng.next() & 0x3FFF_FFFF);
    }
    xs.sort_unstable();
    let mut checksum: i64 = xs[0] + xs[n / 2] + xs[n - 1];
    for q in 0..100_000usize {
        let target = if (q & 1) == 0 {
            xs[(q * 7) % n]
        } else {
            rng.next() & 0x3FFF_FFFF
        };
        checksum += xs.partition_point(|&v| v < target) as i64;
    }
    println!("{}", checksum);
}
