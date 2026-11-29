use std::collections::VecDeque;

fn main() {
    let mut dq: VecDeque<i64> = VecDeque::new();
    for i in 0..4096i64 {
        if (i & 1) == 0 {
            dq.push_back(i * 3 + 1);
        } else {
            dq.push_front(i * 5 + 2);
        }
    }
    let mut checksum: i64 = 0;
    for step in 0..1_000_000i64 {
        if (step & 1) == 0 {
            dq.push_back(step * 7 + 11);
            checksum += dq.pop_front().unwrap_or(0);
        } else {
            dq.push_front(step * 13 + 17);
            checksum += dq.pop_back().unwrap_or(0);
        }
        if (step & 15) == 0 {
            checksum += dq.front().copied().unwrap_or(0) + dq.back().copied().unwrap_or(0);
        }
    }
    let mut k = 0i64;
    while !dq.is_empty() {
        if (k & 1) == 0 {
            checksum += dq.pop_front().unwrap_or(0);
        } else {
            checksum += dq.pop_back().unwrap_or(0);
        }
        k += 1;
    }
    println!("{}", checksum);
}
