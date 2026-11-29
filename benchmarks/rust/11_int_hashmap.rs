use std::collections::HashMap;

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
    let mut rng = Rng(123456789);
    let mut keys = Vec::with_capacity(n);
    for _ in 0..n {
        keys.push(rng.next() & 0x7FFF_FFFF);
    }
    let mut m: HashMap<i64, i64> = HashMap::new();
    for i in 0..n {
        m.insert(keys[i], (i as i64) * 7 + 3);
    }
    for i in 0..50_000usize {
        m.insert(keys[i], (i as i64) * 13 + 1);
    }
    let mut checksum: i64 = 0;
    for i in 0..n {
        checksum += m.get(&keys[i]).copied().unwrap_or(0);
        checksum += m.get(&(keys[i] ^ 0x4000_0000)).copied().unwrap_or(0);
    }
    let mut i = 0usize;
    while i < n {
        m.remove(&keys[i]);
        i += 2;
    }
    for i in 0..n {
        checksum += m.get(&keys[i]).copied().unwrap_or(0);
    }
    checksum += m.len() as i64;
    println!("{}", checksum);
}
