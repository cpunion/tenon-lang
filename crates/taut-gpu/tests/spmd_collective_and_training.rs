//! Multi-Device SPMD Collectives (Ring-AllReduceSum / AllGather), Tensor-Parallel Megatron MLP,
//! and BF16 Mixed-Precision Checkpoint/Resume Bit-Exact Parity Suite.

use taut_gpu::tile_ir::ad_spmd::{
    MixedPrecisionCheckpoint, all_gather_concat, ring_all_reduce_sum,
    run_bf16_mixed_precision_steps, simulate_spmd_dp_mlp_step, simulate_spmd_tp_mlp_forward,
};

fn deterministic_vec(len: usize, seed: u64) -> Vec<f64> {
    let mut s = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((s >> 33) as f64) / ((1u64 << 31) as f64) - 0.5;
        out.push(u * 0.4);
    }
    out
}

#[test]
fn ring_all_reduce_and_all_gather_match_exact_reference_for_2_4_8_devices() {
    for &devices in &[2usize, 4, 8] {
        let len = 37; // intentionally non-multiple of `devices` to test tail chunking!
        let mut shards: Vec<Vec<f64>> = (0..devices)
            .map(|r| deterministic_vec(len, 100 + r as u64))
            .collect();
        let mut expected = vec![0.0f64; len];
        for sh in &shards {
            for i in 0..len {
                expected[i] += sh[i];
            }
        }
        let gathered = all_gather_concat(&shards);
        assert_eq!(gathered.len(), devices * len);

        ring_all_reduce_sum(&mut shards).expect("ring_all_reduce_sum");
        for (rank, sh) in shards.iter().enumerate() {
            for i in 0..len {
                let err = (sh[i] - expected[i]).abs();
                assert!(
                    err < 1e-12,
                    "devices={} rank={} idx={} err={}",
                    devices,
                    rank,
                    i,
                    err
                );
            }
        }
    }
}

#[test]
fn spmd_data_parallel_and_tensor_parallel_match_single_device_fp64_reference() {
    let batch = 8;
    let in_dim = 12;
    let hidden = 16;
    let out_dim = 6;
    let lr = 0.05;
    let x = deterministic_vec(batch * in_dim, 11);
    let target = deterministic_vec(batch * out_dim, 22);
    let w1 = deterministic_vec(in_dim * hidden, 33);
    let w2 = deterministic_vec(hidden * out_dim, 44);

    // 1. Data-Parallel SPMD (DP=2, 4, 8) vs single-device FP64 reference
    let ref_dp = simulate_spmd_dp_mlp_step(&x, &target, &w1, &w2, batch, in_dim, hidden, out_dim, lr, 1)
        .expect("DP=1 ref");
    for &dp in &[2usize, 4, 8] {
        let got = simulate_spmd_dp_mlp_step(&x, &target, &w1, &w2, batch, in_dim, hidden, out_dim, lr, dp)
            .expect("DP=N step");
        assert!(
            (got.loss - ref_dp.loss).abs() < 1e-12,
            "DP={} loss mismatch: {} vs {}",
            dp,
            got.loss,
            ref_dp.loss
        );
        let max_w1 = got
            .w1
            .iter()
            .zip(ref_dp.w1.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        let max_w2 = got
            .w2
            .iter()
            .zip(ref_dp.w2.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(max_w1 < 1e-12 && max_w2 < 1e-12, "DP={} weight drift w1={} w2={}", dp, max_w1, max_w2);
    }

    // 2. Tensor-Parallel Megatron Column/Row Sharded MLP (TP=2, 4, 8) vs unsharded TP=1
    let ref_tp = simulate_spmd_tp_mlp_forward(&x, &w1, &w2, batch, in_dim, hidden, out_dim, 1)
        .expect("TP=1 ref");
    for &tp in &[2usize, 4, 8] {
        let got_tp = simulate_spmd_tp_mlp_forward(&x, &w1, &w2, batch, in_dim, hidden, out_dim, tp)
            .expect("TP=N fwd");
        let max_err = got_tp
            .iter()
            .zip(ref_tp.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(max_err < 1e-12, "TP={} forward drift {}", tp, max_err);
    }
}

#[test]
fn bf16_mixed_precision_dynamic_loss_scaling_converges_and_checkpoint_resumes_bit_exact() {
    let batch = 8;
    let dim = 6;
    let x: Vec<f32> = deterministic_vec(batch * dim, 77)
        .into_iter()
        .map(|v| v as f32)
        .collect();
    let true_w: Vec<f32> = vec![0.5, -0.3, 0.8, -0.2, 0.4, 0.1];
    let mut target = vec![0.0f32; batch];
    for b in 0..batch {
        let mut s = 0.0f32;
        for i in 0..dim {
            s += x[b * dim + i] * true_w[i];
        }
        target[b] = s;
    }

    let init = MixedPrecisionCheckpoint {
        step: 0,
        master_w: vec![0.0f32; dim],
        loss_scale: 256.0,
    };

    // Uninterrupted 10-step run
    let (ckpt_full, loss_full) = run_bf16_mixed_precision_steps(init.clone(), &x, &target, batch, dim, 0.5, 10);

    // Split run: 4 steps -> checkpoint -> resume 6 steps -> MUST be BIT-EXACT identical!
    let (ckpt_mid, loss_mid) = run_bf16_mixed_precision_steps(init, &x, &target, batch, dim, 0.5, 4);
    let (ckpt_resumed, loss_resumed) =
        run_bf16_mixed_precision_steps(ckpt_mid, &x, &target, batch, dim, 0.5, 6);

    assert_eq!(ckpt_full, ckpt_resumed, "checkpoint/resume state must match bit-for-bit");
    assert_eq!(loss_full.to_bits(), loss_resumed.to_bits(), "resumed loss must match bit-for-bit");
    assert!(
        loss_full < loss_mid,
        "mixed-precision BF16 training loss should decrease: mid={} full={}",
        loss_mid,
        loss_full
    );
}
