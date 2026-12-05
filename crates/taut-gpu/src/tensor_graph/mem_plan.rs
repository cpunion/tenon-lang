//! Cross-Operator Liveness Analysis & Buffer Aliasing/Reuse Planner (`GraphMemoryPlan`)
//! for `@gpu.graph` Tensor Dataflow Graphs.
//!
//! Computes exact `[birth_stage, last_use_stage]` lifetimes for every intermediate tensor across
//! fused stages, assigns non-overlapping buffers into 256-byte-aligned shared GPU arena slots
//! via Best-Fit Interval Coloring, and formally verifies zero aliasing conflicts.

use super::{DataflowOp, FusedStage, MatrixShape};
use std::collections::{BTreeMap, BTreeSet};

pub const GPU_BUFFER_ALIGN_BYTES: usize = 256;

#[inline]
fn align_up(bytes: usize, align: usize) -> usize {
    if bytes == 0 {
        0
    } else {
        (bytes + align - 1) & !(align - 1)
    }
}

/// Live interval of a single intermediate buffer produced and consumed within a `@gpu.graph`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BufferLifetime {
    pub name: String,
    pub birth_stage: usize,
    pub last_use_stage: usize,
    pub bytes: usize,
    pub aligned_bytes: usize,
    pub shape: MatrixShape,
}

/// A shared GPU scratch slot within the contiguous graph arena.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BufferPoolSlot {
    pub slot_id: usize,
    pub arena_offset: usize,
    pub capacity_bytes: usize,
    pub assigned_buffers: Vec<String>,
}

/// Complete cross-operator buffer reuse plan for a compiled `@gpu.graph`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphMemoryPlan {
    pub lifetimes: Vec<BufferLifetime>,
    pub slots: Vec<BufferPoolSlot>,
    pub buffer_to_slot: BTreeMap<String, usize>,
    pub naive_intermediate_bytes: usize,
    pub pooled_arena_bytes: usize,
    pub peak_live_bytes: usize,
    pub reused_buffer_count: usize,
}

impl GraphMemoryPlan {
    pub fn bytes_saved_pct(&self) -> f64 {
        if self.naive_intermediate_bytes == 0 {
            0.0
        } else {
            let saved = self
                .naive_intermediate_bytes
                .saturating_sub(self.pooled_arena_bytes);
            (saved as f64 / self.naive_intermediate_bytes as f64) * 100.0
        }
    }

    /// Formally verifies that NO two buffers sharing a `BufferPoolSlot` have overlapping
    /// `[birth_stage, last_use_stage]` intervals and that every slot is large enough & aligned.
    pub fn verify_no_conflicts(&self) -> Result<(), String> {
        let lt_map: BTreeMap<&str, &BufferLifetime> = self
            .lifetimes
            .iter()
            .map(|lt| (lt.name.as_str(), lt))
            .collect();

        let mut expected_offset = 0usize;
        for slot in &self.slots {
            if slot.arena_offset != expected_offset {
                return Err(format!(
                    "slot {} arena offset mismatch: got {}, expected {}",
                    slot.slot_id, slot.arena_offset, expected_offset
                ));
            }
            if slot.capacity_bytes % GPU_BUFFER_ALIGN_BYTES != 0 {
                return Err(format!(
                    "slot {} capacity {} is not {}-byte aligned",
                    slot.slot_id, slot.capacity_bytes, GPU_BUFFER_ALIGN_BYTES
                ));
            }
            for (i, a_name) in slot.assigned_buffers.iter().enumerate() {
                let Some(la) = lt_map.get(a_name.as_str()) else {
                    return Err(format!("unknown buffer `{a_name}` in slot {}", slot.slot_id));
                };
                if la.aligned_bytes > slot.capacity_bytes {
                    return Err(format!(
                        "buffer `{a_name}` ({}B) exceeds slot {} capacity ({}B)",
                        la.aligned_bytes, slot.slot_id, slot.capacity_bytes
                    ));
                }
                for b_name in &slot.assigned_buffers[i + 1..] {
                    let Some(lb) = lt_map.get(b_name.as_str()) else {
                        return Err(format!("unknown buffer `{b_name}` in slot {}", slot.slot_id));
                    };
                    let disjoint =
                        la.last_use_stage < lb.birth_stage || lb.last_use_stage < la.birth_stage;
                    if !disjoint {
                        return Err(format!(
                            "aliasing conflict in slot {}: `{}` [{}..={}] overlaps `{}` [{}..={}]",
                            slot.slot_id,
                            la.name,
                            la.birth_stage,
                            la.last_use_stage,
                            lb.name,
                            lb.birth_stage,
                            lb.last_use_stage
                        ));
                    }
                }
            }
            expected_offset += slot.capacity_bytes;
        }
        if expected_offset != self.pooled_arena_bytes {
            return Err(format!(
                "pooled_arena_bytes mismatch: sum={} vs field={}",
                expected_offset, self.pooled_arena_bytes
            ));
        }
        Ok(())
    }

    /// Formats a deterministic comment header describing the arena pool & buffer aliasing savings.
    pub fn format_plan_comment(&self) -> String {
        if self.lifetimes.is_empty() {
            return "// GraphMemoryPlan: 0 intermediate scratch buffers (fully fused / direct output)\n".into();
        }
        let mut s = format!(
            "// GraphMemoryPlan: {} intermediate buffers -> {} pooled arena slots | Naive={}B -> Arena={}B (saved {:.1}%, peak_live={}B, reused={})\n",
            self.lifetimes.len(),
            self.slots.len(),
            self.naive_intermediate_bytes,
            self.pooled_arena_bytes,
            self.bytes_saved_pct(),
            self.peak_live_bytes,
            self.reused_buffer_count,
        );
        for slot in &self.slots {
            s.push_str(&format!(
                "//   arena_slot[{}] @ +{}B ({}B): [{}]\n",
                slot.slot_id,
                slot.arena_offset,
                slot.capacity_bytes,
                slot.assigned_buffers.join(", ")
            ));
        }
        s
    }
}

fn collect_stage_inputs_outputs(stage: &FusedStage) -> (Vec<String>, Vec<(String, MatrixShape)>) {
    let mut ins = Vec::new();
    let mut outs = Vec::new();
    match stage {
        FusedStage::FusedRmsNormQkv {
            x,
            nw,
            w_q,
            w_k,
            w_v,
            out_q,
            out_k,
            out_v,
            seq,
            q_dim,
            kv_dim,
            dtype,
            ..
        } => {
            ins.extend([x.clone(), nw.clone(), w_q.clone(), w_k.clone(), w_v.clone()]);
            outs.push((out_q.clone(), MatrixShape { rows: *seq, cols: *q_dim, dtype: *dtype }));
            outs.push((out_k.clone(), MatrixShape { rows: *seq, cols: *kv_dim, dtype: *dtype }));
            outs.push((out_v.clone(), MatrixShape { rows: *seq, cols: *kv_dim, dtype: *dtype }));
        }
        FusedStage::FusedGqaAttention {
            q,
            k,
            v,
            out_var,
            seq,
            q_dim,
            dtype,
            ..
        } => {
            ins.extend([q.clone(), k.clone(), v.clone()]);
            outs.push((out_var.clone(), MatrixShape { rows: *seq, cols: *q_dim, dtype: *dtype }));
        }
        FusedStage::FusedRmsNormGateUpSwiGlu {
            x,
            nw,
            w_gate,
            w_up,
            out_var,
            seq,
            d_ff,
            dtype,
            ..
        } => {
            ins.extend([x.clone(), nw.clone(), w_gate.clone(), w_up.clone()]);
            outs.push((out_var.clone(), MatrixShape { rows: *seq, cols: *d_ff, dtype: *dtype }));
        }
        FusedStage::FusedRmsNormMatMul {
            x,
            nw,
            w,
            out_var,
            seq,
            out_dim,
            dtype,
            ..
        } => {
            ins.extend([x.clone(), nw.clone(), w.clone()]);
            outs.push((out_var.clone(), MatrixShape { rows: *seq, cols: *out_dim, dtype: *dtype }));
        }
        FusedStage::FusedDualMatMul {
            a,
            w1,
            w2,
            out1,
            out2,
            seq,
            out_dim,
            dtype,
            ..
        } => {
            ins.extend([a.clone(), w1.clone(), w2.clone()]);
            outs.push((out1.clone(), MatrixShape { rows: *seq, cols: *out_dim, dtype: *dtype }));
            outs.push((out2.clone(), MatrixShape { rows: *seq, cols: *out_dim, dtype: *dtype }));
        }
        FusedStage::MatMulEpilogue {
            a,
            b,
            residual,
            out_var,
            seq,
            n,
            dtype,
            ..
        } => {
            ins.push(a.clone());
            ins.push(b.clone());
            if let Some(r) = residual {
                ins.push(r.clone());
            }
            outs.push((out_var.clone(), MatrixShape { rows: *seq, cols: *n, dtype: *dtype }));
        }
        FusedStage::Single(node) => {
            match &node.op {
                DataflowOp::RmsNorm { x, w } => ins.extend([x.clone(), w.clone()]),
                DataflowOp::MatMul { a, b, .. }
                | DataflowOp::Add { a, b }
                | DataflowOp::Mul { a, b } => ins.extend([a.clone(), b.clone()]),
                DataflowOp::Rope { x } | DataflowOp::Silu { x } | DataflowOp::Relu { x } => {
                    ins.push(x.clone())
                }
                DataflowOp::GqaAttention { q, k, v, .. } => {
                    ins.extend([q.clone(), k.clone(), v.clone()])
                }
                DataflowOp::SwiGlu { gate, up } => ins.extend([gate.clone(), up.clone()]),
            }
            outs.push((node.out_var.clone(), node.out_shape));
        }
    }
    (ins, outs)
}

/// Computes exact cross-operator lifetimes and a zero-conflict Best-Fit reused GPU arena plan.
pub fn plan_graph_memory(
    stages: &[FusedStage],
    param_names: &BTreeSet<String>,
    return_var: &str,
) -> GraphMemoryPlan {
    let mut births: BTreeMap<String, (usize, MatrixShape)> = BTreeMap::new();
    let mut last_use: BTreeMap<String, usize> = BTreeMap::new();

    for (sidx, st) in stages.iter().enumerate() {
        let (ins, outs) = collect_stage_inputs_outputs(st);
        for inp in ins {
            if births.contains_key(&inp) {
                last_use.insert(inp, sidx);
            }
        }
        for (out_name, shape) in outs {
            if param_names.contains(&out_name) || out_name == return_var {
                continue;
            }
            births.entry(out_name.clone()).or_insert((sidx, shape));
            last_use.entry(out_name).or_insert(sidx);
        }
    }

    let mut lifetimes: Vec<BufferLifetime> = births
        .into_iter()
        .map(|(name, (birth_stage, shape))| {
            let last_use_stage = *last_use.get(&name).unwrap_or(&birth_stage);
            let bytes = shape.bytes();
            let aligned_bytes = align_up(bytes.max(GPU_BUFFER_ALIGN_BYTES), GPU_BUFFER_ALIGN_BYTES);
            BufferLifetime {
                name,
                birth_stage,
                last_use_stage,
                bytes,
                aligned_bytes,
                shape,
            }
        })
        .collect();

    // Deterministic order: largest buffers first, tie-broken by earliest birth then name.
    lifetimes.sort_by(|a, b| {
        b.aligned_bytes
            .cmp(&a.aligned_bytes)
            .then_with(|| a.birth_stage.cmp(&b.birth_stage))
            .then_with(|| a.name.cmp(&b.name))
    });

    let naive_intermediate_bytes: usize = lifetimes.iter().map(|lt| lt.aligned_bytes).sum();

    // Peak simultaneous live bytes across all stages.
    let mut peak_live_bytes = 0usize;
    for sidx in 0..stages.len() {
        let live: usize = lifetimes
            .iter()
            .filter(|lt| lt.birth_stage <= sidx && sidx <= lt.last_use_stage)
            .map(|lt| lt.aligned_bytes)
            .sum();
        if live > peak_live_bytes {
            peak_live_bytes = live;
        }
    }

    // Best-Fit Non-Overlapping Interval Coloring: reuse the tightest existing slot whose
    // live intervals are all strictly disjoint from `lt`.
    struct SlotState {
        capacity_bytes: usize,
        intervals: Vec<(usize, usize)>,
        buffers: Vec<String>,
    }
    let mut raw_slots: Vec<SlotState> = Vec::new();
    let mut buffer_to_slot: BTreeMap<String, usize> = BTreeMap::new();
    let mut reused_buffer_count = 0usize;

    for lt in &lifetimes {
        let mut best_idx: Option<(usize, usize)> = None; // (slot_idx, waste_bytes)
        for (si, sl) in raw_slots.iter().enumerate() {
            let disjoint = sl
                .intervals
                .iter()
                .all(|&(b, e)| lt.last_use_stage < b || e < lt.birth_stage);
            if !disjoint {
                continue;
            }
            let waste = sl.capacity_bytes.abs_diff(lt.aligned_bytes);
            if best_idx.is_none_or(|(_, bw)| waste < bw) {
                best_idx = Some((si, waste));
            }
        }
        if let Some((si, _)) = best_idx {
            let sl = &mut raw_slots[si];
            if lt.aligned_bytes > sl.capacity_bytes {
                sl.capacity_bytes = lt.aligned_bytes;
            }
            sl.intervals.push((lt.birth_stage, lt.last_use_stage));
            sl.buffers.push(lt.name.clone());
            buffer_to_slot.insert(lt.name.clone(), si);
            reused_buffer_count += 1;
        } else {
            let si = raw_slots.len();
            raw_slots.push(SlotState {
                capacity_bytes: lt.aligned_bytes,
                intervals: vec![(lt.birth_stage, lt.last_use_stage)],
                buffers: vec![lt.name.clone()],
            });
            buffer_to_slot.insert(lt.name.clone(), si);
        }
    }

    let mut arena_offset = 0usize;
    let mut slots = Vec::with_capacity(raw_slots.len());
    for (slot_id, sl) in raw_slots.into_iter().enumerate() {
        slots.push(BufferPoolSlot {
            slot_id,
            arena_offset,
            capacity_bytes: sl.capacity_bytes,
            assigned_buffers: sl.buffers,
        });
        arena_offset += sl.capacity_bytes;
    }

    // Re-sort lifetimes by birth_stage for readable diagnostics.
    lifetimes.sort_by(|a, b| {
        a.birth_stage
            .cmp(&b.birth_stage)
            .then_with(|| a.name.cmp(&b.name))
    });

    GraphMemoryPlan {
        lifetimes,
        slots,
        buffer_to_slot,
        naive_intermediate_bytes,
        pooled_arena_bytes: arena_offset,
        peak_live_bytes,
        reused_buffer_count,
    }
}
