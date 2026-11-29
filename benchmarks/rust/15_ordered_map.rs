use std::collections::BTreeMap;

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
    let n = 50_000usize;
    let mut rng = Rng(314159265);
    let mut keys = Vec::with_capacity(n);
    for _ in 0..n {
        keys.push(rng.next() & 0xF_FFFF);
    }
    let mut m: BTreeMap<i64, i64> = BTreeMap::new();
    for i in 0..n {
        m.insert(keys[i], (i as i64) * 3 + 1);
    }
    let mut checksum: i64 = 0;
    for i in 0..n {
        checksum += m.get(&keys[i]).copied().unwrap_or(0);
    }
    let mut i = 0usize;
    while i < n {
        checksum += m.remove(&keys[i]).unwrap_or(0);
        i += 2;
    }
    for i in 0..n {
        checksum += m.get(&keys[i]).copied().unwrap_or(0);
    }
    for _ in 0..2000 {
        let target = rng.next() & 0xF_FFFF;
        if let Some((&k, _)) = m.range(..=target).next_back() {
            checksum += k;
        }
    }
    checksum += m.len() as i64;
    println!("{}", checksum);
}
