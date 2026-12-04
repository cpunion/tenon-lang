    // One SIMD group covers one 64-channel head with an adjacent rotary pair per lane.
    if (active == 32u) {
        unsigned j = 2u * lane;
        float frequency = pow(10000.0f, -(float)j / 64.0f);
        float cq;
        float sq = sincos((float)row * frequency, cq);
        float q_even = q[qb + j], q_odd = q[qb + j + 1u];
        float q0 = fma(q_even, cq, -sq * q_odd);
        float q1 = fma(q_odd, cq, sq * q_even);
        float out0 = 0.0f, out1 = 0.0f, maximum = 0.0f, mass = 0.0f;
        for (unsigned t = 0u; t < KEY_LIMIT; ++t) {
            ulong kb = (ulong)t * KV_STRIDE + kv_offset + j;
            float ck;
            float sk = sincos((float)t * frequency, ck);
            float k_even = k[kb], k_odd = k[kb + 1u];
            float k0 = fma(k_even, ck, -sk * k_odd);
            float k1 = fma(k_odd, ck, sk * k_even);
            float score = simd_sum(fma(q0, k0, q1 * k1)) * 0.125f;
            float next = t == 0u ? score : max(maximum, score);
            float old = t == 0u ? 0.0f : exp(maximum - next);
            float weight = exp(score - next);
            mass = fma(mass, old, weight);
            out0 = fma(out0, old, weight * v[kb]);
            out1 = fma(out1, old, weight * v[kb + 1u]);
            maximum = next;
        }
        out[qb + j] = out0 / mass;
        out[qb + j + 1u] = out1 / mass;
        return;
    }
