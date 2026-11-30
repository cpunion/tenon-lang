//! Dense grouped attention and gated projection source shared by the C-like targets.
use std::fmt::Write;

/// Existing graphs use 64-wide heads. A short or indivisible KV row is a single head.
pub(crate) fn head_width(kv: usize) -> usize {
    if kv % 64 == 0 {
        64
    } else {
        kv
    }
}

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Target {
    Metal,
    Cuda,
}

pub(crate) struct Attention<'a> {
    pub name: &'a str,
    pub seq: usize,
    pub query: usize,
    pub kv: usize,
    pub ty: &'a str,
    pub rope: bool,
    pub causal: bool,
}

impl Attention<'_> {
    /// The graph exporter takes a starting row. Tile dispatches use one group per (row, head).
    pub fn shader(&self, target: Target, start_row_arg: bool) -> String {
        let Self {
            name,
            seq,
            query,
            kv,
            ty,
            rope,
            causal,
        } = *self;
        let d = head_width(kv);
        let metal = target == Target::Metal;
        let mut out = String::new();
        let (ptr, func, index, fma, exp, pow, cos, sin) = if metal {
            (
                "device const",
                "inline",
                "ulong",
                "fma",
                "exp",
                "pow",
                "cos",
                "sin",
            )
        } else {
            (
                "const",
                "__device__ inline",
                "size_t",
                "fmaf",
                "expf",
                "powf",
                "cosf",
                "sinf",
            )
        };
        writeln!(
            out,
            "{func} float {name}_read({ptr} {ty}* p, unsigned row, unsigned k) {{"
        )
        .unwrap();
        if rope {
            writeln!(
                out,
                "    unsigned other = k ^ 1u;
    if (other >= {d}u) return (float)p[k];
    float angle = (float)row * {pow}(10000.0f, -(float)(k & ~1u) / {d}.0f);
    float s = {sin}(angle);
    return (float)({ty})({fma}((float)p[k], {cos}(angle), (k & 1u ? s : -s) * (float)p[other]));"
            )
            .unwrap();
        } else {
            out.push_str("    return (float)p[k];\n");
        }
        out.push_str("}\n");
        if metal {
            let pos = if start_row_arg {
                "constant unsigned& pos [[buffer(4)]], "
            } else {
                ""
            };
            writeln!(out, "kernel void {name}(device const {ty}* q [[buffer(0)]], device const {ty}* k [[buffer(1)]],
    device const {ty}* v [[buffer(2)]], device {ty}* out [[buffer(3)]], {pos}
    uint3 group [[threadgroup_position_in_grid]], unsigned lane [[thread_index_in_simdgroup]],
    unsigned sg [[simdgroup_index_in_threadgroup]], unsigned width [[threads_per_simdgroup]],
    uint3 size [[threads_per_threadgroup]]) {{
    unsigned threads = size.x * size.y * size.z;
    unsigned active = min(width, threads - sg * width);").unwrap();
        } else {
            let pos = if start_row_arg { ", unsigned pos" } else { "" };
            writeln!(out, "extern \"C\" __global__ void {name}(const {ty}* q, const {ty}* k, const {ty}* v, {ty}* out{pos}) {{
    unsigned tid = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
    unsigned threads = blockDim.x * blockDim.y * blockDim.z;
    unsigned lane = tid % 32u, sg = tid / 32u, width = 32u;
    unsigned active = min(32u, threads - sg * 32u);
    unsigned mask = __activemask();
    dim3 group = blockIdx;").unwrap();
        }
        if start_row_arg {
            writeln!(
                out,
                "    if (pos >= {seq}u || group.y >= {seq}u - pos) return;
    unsigned row = pos + group.y, head = group.x * ((threads + width - 1u) / width) + sg;"
            )
            .unwrap();
        } else {
            out.push_str(
                "    if (sg != 0u) return;\n    unsigned row = group.x, head = group.y;\n",
            );
        }
        let limit = if causal {
            "row + 1u".to_string()
        } else {
            format!("{seq}u")
        };
        let reduce = if metal {
            "dot = simd_sum(dot);"
        } else {
            "for (unsigned off = 16u; off; off >>= 1u) {
                    float other = __shfl_down_sync(mask, dot, off);
                    if (lane + off < active) dot += other;
                }
                dot = __shfl_sync(mask, dot, 0);"
        };
        let pair_kernel = if metal && rope && d == 64 && ty == "float" {
            include_str!("rope64.metal").replace("KEY_LIMIT", &limit).replace("KV_STRIDE", &format!("{kv}u"))
        } else {
            String::new()
        };
        let max = if metal { "max" } else { "fmaxf" };
        writeln!(
            out,
            "    if (row >= {seq}u || head >= {heads}u || group.z != 0u) return;
    const unsigned D = {d}u;
    {index} qb = ({index})row * {query}u + head * D;
    unsigned kv_offset = (head / {ratio}u) * D;
{pair_kernel}    for (unsigned tile = 0; tile < D; tile += 2u * active) {{
        unsigned a = tile + lane, b = a + active;
        float acc_a = 0.0f, acc_b = 0.0f, mass = 0.0f, maximum = 0.0f;
        for (unsigned t = 0; t < {limit}; ++t) {{
            {index} kb = ({index})t * {kv}u + kv_offset;
            float dot = 0.0f;
            for (unsigned j = lane; j < D; j += active)
                dot = {fma}({name}_read(q + qb, row, j), {name}_read(k + kb, t, j), dot);
            {reduce}
            float score = dot * {scale:.12}f;
            float next = t == 0u ? score : {max}(score, maximum);
            float old = t == 0u ? 0.0f : {exp}(maximum - next);
            float weight = {exp}(score - next);
            mass = {fma}(mass, old, weight);
            if (a < D) acc_a = {fma}(acc_a, old, weight * (float)v[kb + a]);
            if (b < D) acc_b = {fma}(acc_b, old, weight * (float)v[kb + b]);
            maximum = next;
        }}
        if (a < D) out[qb + a] = ({ty})(acc_a / mass);
        if (b < D) out[qb + b] = ({ty})(acc_b / mass);
    }}
}}",
            heads = query / d,
            ratio = query / kv,
            scale = 1.0 / (d as f64).sqrt()
        )
        .unwrap();
        out
    }
}

pub(crate) fn swiglu(
    target: Target,
    name: &str,
    rows: usize,
    features: usize,
    cols: usize,
    ty: &str,
    wt: &str,
    gate_nk: bool,
    up_nk: bool,
) -> String {
    let offset = |nk| if nk { "col * (size_t)D + k" } else { "k * (size_t)F + col" };
    let gate_idx = offset(gate_nk);
    let up_idx = offset(up_nk);
    let metal = target == Target::Metal;
    let mut out = if metal {
        format!("kernel void {name}(device const {ty}* x [[buffer(0)]], device const {ty}* nw [[buffer(1)]],
    device const {wt}* gate [[buffer(2)]], device const {wt}* up [[buffer(3)]], device {ty}* out [[buffer(4)]],
    threadgroup float* sx [[threadgroup(0)]], uint3 group [[threadgroup_position_in_grid]],
    unsigned tid [[thread_index_in_threadgroup]], uint3 size [[threads_per_threadgroup]],
    unsigned sg [[simdgroup_index_in_threadgroup]], unsigned lane [[thread_index_in_simdgroup]], unsigned width [[threads_per_simdgroup]]) {{
    unsigned threads = size.x * size.y * size.z;
    threadgroup float partial[1024];
")
    } else {
        format!("extern \"C\" __global__ void {name}(const {ty}* x, const {ty}* nw,
    const {wt}* gate, const {wt}* up, {ty}* out) {{
    extern __shared__ float sx[];
    __shared__ float partial[32];
    unsigned tid = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
    unsigned threads = blockDim.x * blockDim.y * blockDim.z, width = 32u, sg = tid / 32u, lane = tid % 32u;
    dim3 group = blockIdx;
")
    };
    let (reduce, barrier, fma, rsqrt, exp, index) = if metal {
        (
            "ss = simd_sum(ss);",
            "threadgroup_barrier(mem_flags::mem_threadgroup);",
            "fma",
            "rsqrt",
            "exp",
            "ulong",
        )
    } else {
        (
            "unsigned mask = __activemask(), active = __popc(mask);
    for (unsigned off = 16u; off; off >>= 1u) {
        float other = __shfl_down_sync(mask, ss, off);
        if (lane + off < active) ss += other;
    }",
            "__syncthreads();",
            "fmaf",
            "rsqrtf",
            "expf",
            "size_t",
        )
    };
    writeln!(out, "    const unsigned D = {features}u, F = {cols}u;
    unsigned row = group.y, col = group.x * threads + tid;
    if (row >= {rows}u || group.z != 0u || group.x * threads >= F) return;
    float ss = 0.0f;
    for (unsigned k = tid; k < D; k += threads) {{
        float value = (float)x[({index})row * D + k];
        sx[k] = value;
        ss = {fma}(value, value, ss);
    }}
    {reduce}
    if (lane == 0u) partial[sg] = ss;
    {barrier}
    if (tid == 0u) {{
        float total = 0.0f;
        for (unsigned i = 0; i < (threads + width - 1u) / width; ++i) total += partial[i];
        partial[0] = {rsqrt}(total / (float)D + 1e-5f);
    }}
    {barrier}
    for (unsigned k = tid; k < D; k += threads) sx[k] = (float)({ty})(sx[k] * partial[0] * (float)nw[k]);
    {barrier}
    if (col >= F) return;
    float g = 0.0f, u = 0.0f;
    for (unsigned k = 0; k < D; ++k) {{
        g = {fma}(sx[k], (float)gate[{gate_idx}], g);
        u = {fma}(sx[k], (float)up[{up_idx}], u);
    }}
    g = (float)({ty})g; u = (float)({ty})u;
    out[({index})row * F + col] = ({ty})((g / (1.0f + {exp}(-g))) * u);
}}").unwrap();
    out
}

/// Emit RoPE on a [sequence, heads, width] f32 tensor, returning f32 with the
/// rotation rounded to the declared element type. Adjacent channels form pairs.
fn rotate_hlo(
    out: &mut String,
    id: &str,
    input: &str,
    s: usize,
    heads: usize,
    d: usize,
    ty: &str,
) -> String {
    if d == 1 {
        return input.to_owned();
    }
    let pairs = d / 2;
    let full = format!("tensor<{s}x{heads}x{d}xf32>");
    let paired = format!("tensor<{s}x{heads}x{pairs}x2xf32>");
    let even = format!("tensor<{s}x{heads}x{}xf32>", pairs * 2);
    let angles = format!("tensor<{s}x{pairs}xf32>");
    let frequencies = (0..pairs)
        .map(|p| format!("{:.12e}", 10000f64.powf(-2.0 * p as f64 / d as f64)))
        .collect::<Vec<_>>()
        .join(", ");
    let mut line = |tag: &str, expr: String| {
        writeln!(out, "    %{id}_{tag} = stablehlo.{expr}").unwrap();
        format!("%{id}_{tag}")
    };
    let pos = line("pos", format!("iota dim = 0 : {angles}"));
    let freq = line(
        "freq",
        format!("constant dense<[{frequencies}]> : tensor<{pairs}xf32>"),
    );
    let freq = line(
        "freqb",
        format!("broadcast_in_dim {freq}, dims = [1] : (tensor<{pairs}xf32>) -> {angles}"),
    );
    let angle = line("angle", format!("multiply {pos}, {freq} : {angles}"));
    let cos = line("cos", format!("cosine {angle} : {angles}"));
    let sin = line("sin", format!("sine {angle} : {angles}"));
    let cos = line(
        "cb",
        format!("broadcast_in_dim {cos}, dims = [0, 2] : ({angles}) -> {paired}"),
    );
    let sin = line(
        "sb",
        format!("broadcast_in_dim {sin}, dims = [0, 2] : ({angles}) -> {paired}"),
    );
    let signs = line("sign", "constant dense<[-1.0, 1.0]> : tensor<2xf32>".into());
    let signs = line(
        "signb",
        format!("broadcast_in_dim {signs}, dims = [3] : (tensor<2xf32>) -> {paired}"),
    );
    let vals = line(
        "pairs",
        format!(
            "slice {input} [0:{s}, 0:{heads}, 0:{}] : ({full}) -> {even}",
            2 * pairs
        ),
    );
    let vals = line("p", format!("reshape {vals} : ({even}) -> {paired}"));
    let swapped = line("swap", format!("reverse {vals}, dims = [3] : {paired}"));
    let cos_part = line("xcos", format!("multiply {vals}, {cos} : {paired}"));
    let sin_part = line("xsin", format!("multiply {swapped}, {sin} : {paired}"));
    let signed = line("signed", format!("multiply {sin_part}, {signs} : {paired}"));
    let rot = line("sum", format!("add {cos_part}, {signed} : {paired}"));
    let mut rot = line("flat", format!("reshape {rot} : ({paired}) -> {even}"));
    if d % 2 == 1 {
        let odd = format!("tensor<{s}x{heads}x1xf32>");
        let tail = line(
            "tail",
            format!(
                "slice {input} [0:{s}, 0:{heads}, {}:{d}] : ({full}) -> {odd}",
                d - 1
            ),
        );
        rot = line(
            "joined",
            format!("concatenate {rot}, {tail}, dim = 2 : ({even}, {odd}) -> {full}"),
        );
    }
    if ty != "f32" {
        let narrow = full.replace("f32", ty);
        let rounded = line("round", format!("convert {rot} : ({full}) -> {narrow}"));
        rot = line("wide", format!("convert {rounded} : ({narrow}) -> {full}"));
    }
    rot
}

impl Attention<'_> {
    pub fn stablehlo(&self, q: &str, k: &str, v: &str, output: &str, prefix: &str) -> String {
        let Self {
            seq: s,
            query,
            kv,
            ty,
            rope,
            causal,
            ..
        } = *self;
        let d = head_width(kv);
        let h = query / d;
        let kh = kv / d;
        let group = h / kh;
        let qh = format!("tensor<{h}x{s}x{d}xf32>");
        let scores = format!("tensor<{h}x{s}x{s}xf32>");
        let reduced = format!("tensor<{h}x{s}xf32>");
        let mut out = String::new();
        let mut operand = |src: &str, label: &str, cols: usize, heads: usize, rotate: bool| {
            let id = format!("{prefix}_{label}");
            let flat = format!("tensor<{s}x{cols}xf32>");
            let shaped = format!("tensor<{s}x{heads}x{d}xf32>");
            let mut val = format!("%{src}");
            if ty != "f32" {
                writeln!(
                    out,
                    "    %{id}_f = stablehlo.convert {val} : (tensor<{s}x{cols}x{ty}>) -> {flat}"
                )
                .unwrap();
                val = format!("%{id}_f");
            }
            writeln!(
                out,
                "    %{id}_r = stablehlo.reshape {val} : ({flat}) -> {shaped}"
            )
            .unwrap();
            val = format!("%{id}_r");
            if rotate {
                val = rotate_hlo(&mut out, &id, &val, s, heads, d, ty);
            }
            if heads != h {
                let repeated = format!("tensor<{s}x{heads}x{group}x{d}xf32>");
                writeln!(out, "    %{id}_b = stablehlo.broadcast_in_dim {val}, dims = [0, 1, 3] : ({shaped}) -> {repeated}
    %{id}_group = stablehlo.reshape %{id}_b : ({repeated}) -> tensor<{s}x{h}x{d}xf32>").unwrap();
                val = format!("%{id}_group");
            }
            writeln!(out, "    %{id} = stablehlo.transpose {val}, dims = [1, 0, 2] : (tensor<{s}x{h}x{d}xf32>) -> {qh}").unwrap();
            format!("%{id}")
        };
        let q = operand(q, "q", query, h, rope);
        let k = operand(k, "k", kv, kh, rope);
        let v = operand(v, "v", kv, kh, false);
        let mut line = |tag: &str, expr: String| {
            writeln!(out, "    %{prefix}_{tag} = stablehlo.{expr}").unwrap();
            format!("%{prefix}_{tag}")
        };
        let dots = line("dots", format!("dot_general {q}, {k}, batching_dims = [0] x [0], contracting_dims = [2] x [2] : ({qh}, {qh}) -> {scores}"));
        let scale = line(
            "scale",
            format!(
                "constant dense<{:.12e}> : {scores}",
                1.0 / (d as f64).sqrt()
            ),
        );
        let mut logits = line("logits", format!("multiply {dots}, {scale} : {scores}"));
        let neg = line("neg", "constant dense<0xFF800000> : tensor<f32>".into());
        if causal {
            let ints = scores.replace("f32", "i32");
            let rows = line("rows", format!("iota dim = 1 : {ints}"));
            let keys = line("keys", format!("iota dim = 2 : {ints}"));
            let mask = line(
                "mask",
                format!(
                    "compare GE, {rows}, {keys}, SIGNED : ({ints}, {ints}) -> {}",
                    scores.replace("f32", "i1")
                ),
            );
            let invalid = line(
                "invalid",
                format!("broadcast_in_dim {neg}, dims = [] : (tensor<f32>) -> {scores}"),
            );
            logits = line(
                "masked",
                format!(
                    "select {mask}, {logits}, {invalid} : {}, {scores}",
                    scores.replace("f32", "i1")
                ),
            );
        }
        let max = line("max", format!("reduce({logits} init: {neg}) applies stablehlo.maximum across dimensions = [2] : ({scores}, tensor<f32>) -> {reduced}"));
        let max = line(
            "maxb",
            format!("broadcast_in_dim {max}, dims = [0, 1] : ({reduced}) -> {scores}"),
        );
        let shifted = line("shifted", format!("subtract {logits}, {max} : {scores}"));
        let weights = line("weights", format!("exponential {shifted} : {scores}"));
        let zero = line("zero", "constant dense<0.0> : tensor<f32>".into());
        let mass = line("mass", format!("reduce({weights} init: {zero}) applies stablehlo.add across dimensions = [2] : ({scores}, tensor<f32>) -> {reduced}"));
        let mass = line(
            "massb",
            format!("broadcast_in_dim {mass}, dims = [0, 1] : ({reduced}) -> {scores}"),
        );
        let probs = line("probs", format!("divide {weights}, {mass} : {scores}"));
        let ctx = line("ctx", format!("dot_general {probs}, {v}, batching_dims = [0] x [0], contracting_dims = [2] x [1] : ({scores}, {qh}) -> {qh}"));
        let trans = line(
            "t",
            format!("transpose {ctx}, dims = [1, 0, 2] : ({qh}) -> tensor<{s}x{h}x{d}xf32>"),
        );
        let flat = line(
            "out",
            format!("reshape {trans} : (tensor<{s}x{h}x{d}xf32>) -> tensor<{s}x{query}xf32>"),
        );
        let op = if ty == "f32" { "reshape" } else { "convert" };
        writeln!(out, "    %{output} = stablehlo.{op} {flat} : (tensor<{s}x{query}xf32>) -> tensor<{s}x{query}x{ty}>").unwrap();
        out
    }
}

pub(crate) fn rope_shader(
    target: Target,
    name: &str,
    rows: usize,
    cols: usize,
    ty: &str,
) -> String {
    let d = head_width(cols);
    let (signature, pow, sin, cos, fma) = if target == Target::Metal {
        (format!("kernel void {name}(device const {ty}* x [[buffer(0)]], device {ty}* out [[buffer(1)]], unsigned i [[thread_position_in_grid]]) {{"), "pow", "sin", "cos", "fma")
    } else {
        (format!("extern \"C\" __global__ void {name}(const {ty}* x, {ty}* out) {{\n    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;"), "powf", "sinf", "cosf", "fmaf")
    };
    format!(
        "{signature}
    if (i >= {count}u) return;
    unsigned j = i % {d}u, partner = j ^ 1u;
    if (partner >= {d}u) {{ out[i] = x[i]; return; }}
    float angle = (float)(i / {cols}u) * {pow}(10000.0f, -(float)(j & ~1u) / {d}.0f);
    float s = {sin}(angle);
    out[i] = ({ty}){fma}((float)x[i], {cos}(angle), (j & 1u ? s : -s) * (float)x[i - j + partner]);
}}
",
        count = rows * cols
    )
}

pub(crate) fn rope_hlo(
    input: &str,
    output: &str,
    rows: usize,
    cols: usize,
    ty: &str,
    id: &str,
) -> String {
    let d = head_width(cols);
    let heads = cols / d;
    let flat = format!("tensor<{rows}x{cols}x{ty}>");
    let shaped = format!("tensor<{rows}x{heads}x{d}xf32>");
    let mut out = String::new();
    let mut val = format!("%{input}");
    if ty != "f32" {
        writeln!(
            out,
            "    %{id}_f = stablehlo.convert {val} : ({flat}) -> tensor<{rows}x{cols}xf32>"
        )
        .unwrap();
        val = format!("%{id}_f");
    }
    writeln!(
        out,
        "    %{id}_r = stablehlo.reshape {val} : (tensor<{rows}x{cols}xf32>) -> {shaped}"
    )
    .unwrap();
    val = rotate_hlo(&mut out, id, &format!("%{id}_r"), rows, heads, d, "f32");
    writeln!(
        out,
        "    %{id}_o = stablehlo.reshape {val} : ({shaped}) -> tensor<{rows}x{cols}xf32>"
    )
    .unwrap();
    let op = if ty == "f32" { "reshape" } else { "convert" };
    writeln!(
        out,
        "    %{output} = stablehlo.{op} %{id}_o : (tensor<{rows}x{cols}xf32>) -> {flat}"
    )
    .unwrap();
    out
}
