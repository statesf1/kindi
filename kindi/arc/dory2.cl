/* dory2.cl - Kindi on Intel Arc: the gated DeltaProduct (GDP) mixer of Dory 2.0 (docs/dev/DORY2-SPEC.md, section 4).
   Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.

   A layer's projections arrive in one row block per token: P [T][PS] = v_0..v_{M-1} (M*NV*DV) | k_0..k_{M-1} (M*NK*DK) | q (NK*DK) |
   z (NV*DV) | a (NV) | b_0..b_{M-1} (M*NV): the first C = M*NV*DV + (M+1)*NK*DK columns are the conv input in conv-channel order.
   Dory 2.0: NK = 8 key heads of DK = 64, NV = 96 value heads of DV = 32, M = 3 Householder steps, conv kernel 4; value head h reads
   key head h / (NV / NK) (grouped, not Qwen's h % NK).

   k_dgp_conv: causal depthwise conv (kernel 4) over the C channels + SiLU; cs [3][C] is the kept window (updated), cw [C][4]
   k_dgp_prep: k_i and q L2-normalized (q also * DK^-0.5); b_i -> sigmoid; eg = exp(ssm_a * softplus(a + dt_bias)) (ssm_a = -exp(A_log))
   k_dgp_scan: per value head, per token: S *= eg; for i < M: S += k_i (beta_i (v_i - S^T k_i))^T; o = S^T q (after the LAST step).
               S [NV][DK][DV]; a work-group of DVL lanes owns DVL columns of one head's state (columns are independent)
   k_dgp_norm: out = rmsnorm_group(o * silu(z)) * nw per group of NV/NK*DV channels (one key head's value heads), eps = rms_norm_eps */

#define SGS 16
#define REQ __attribute__((intel_reqd_sub_group_size(SGS)))
#ifndef DK
#define DK 64
#endif
#ifndef DV
#define DV 32
#endif
#define DVL 16

inline float silu(float x) { return x / (1.f + exp(-x)); }

REQ kernel void k_dgp_conv(global const float* P, int PS, int C, int T, global float* cs, global const float* cw,
                           global float* out) {
    const int c = get_global_id(0);
    if (c >= C) return;
    const float w0 = cw[4 * c], w1 = cw[4 * c + 1], w2 = cw[4 * c + 2], w3 = cw[4 * c + 3];
    float a = cs[c], b = cs[C + c], d = cs[2 * C + c];
    for (int t = 0; t < T; t++) {
        const float x = P[(long)t * PS + c];
        out[(long)t * C + c] = silu(w0 * a + w1 * b + w2 * d + w3 * x);
        a = b; b = d; d = x;
    }
    cs[c] = a; cs[C + c] = b; cs[2 * C + c] = d;
}

/* one sub-group per (token, key head, w) with w < M: k_w, w == M: q; 4 values per lane. Kn [T][M][NK][DK], Qn [T][NK][DK];
   then one sub-group per token for the per-value-head scalars: Bt [T][M][NV], Eg [T][NV] */
REQ kernel void k_dgp_prep(global const float* X, int C, global const float* P, int PS, int aoff, int boff,
                           global const float* ssm_a, global const float* dtb, int M, int NK, int NV, int T,
                           global float* Qn, global float* Kn, global float* Bt, global float* Eg) {
    const int u = get_group_id(0) * (get_local_size(0) / SGS) + get_sub_group_id();
    const int l = get_sub_group_local_id();
    const int per = (M + 1) * NK;
    if (u < T * per) {
        const int t = u / per, w = (u % per) / NK, hk = u % NK;
        const int voff = M * NV * DV;
        global const float* x = X + (long)t * C + voff + (w < M ? w * NK * DK : M * NK * DK) + hk * DK + 4 * l;
        float v[4], ss = 0.f;
        for (int k = 0; k < 4; k++) { v[k] = x[k]; ss += v[k] * v[k]; }
        ss = sub_group_reduce_add(ss);
        const float r = rsqrt(ss + 1e-6f) * (w < M ? 1.f : 1.f / sqrt((float)DK));
        global float* o = (w < M ? Kn + (((long)t * M + w) * NK + hk) * DK : Qn + ((long)t * NK + hk) * DK) + 4 * l;
        for (int k = 0; k < 4; k++) o[k] = v[k] * r;
    } else if (u < T * per + T) {
        const int t = u - T * per;
        global const float* pt = P + (long)t * PS;
        for (int h = l; h < NV; h += SGS) {
            const float ax = pt[aoff + h] + dtb[h];
            Eg[t * NV + h] = exp(ssm_a[h] * (ax > 20.f ? ax : log1p(exp(ax))));
            for (int i = 0; i < M; i++) Bt[((long)t * M + i) * NV + h] = 1.f / (1.f + exp(-pt[boff + i * NV + h]));
        }
    }
}

REQ __attribute__((reqd_work_group_size(DVL, 1, 1)))
kernel void k_dgp_scan(global const float* X, int C, global const float* Qn, global const float* Kn,
                       global const float* Bt, global const float* Eg, int M, int NK, int NV, int T, global float* S,
                       global float* O) {
    const int hv = get_group_id(0), j = get_group_id(1) * DVL + get_local_id(0), hk = hv / (NV / NK);
    global float* Sp = S + (long)hv * DK * DV + j;
    float s[DK];
    for (int k = 0; k < DK; k++) s[k] = Sp[k * DV];
    for (int t = 0; t < T; t++) {
        const float eg = Eg[t * NV + hv];
        for (int k = 0; k < DK; k++) s[k] *= eg;
        for (int i = 0; i < M; i++) {
            const float vj = X[(long)t * C + (long)i * NV * DV + hv * DV + j];
            const float beta = Bt[((long)t * M + i) * NV + hv];
            global const float4* kv = (global const float4*)(Kn + (((long)t * M + i) * NK + hk) * DK);
            float m = 0.f;
            for (int k4 = 0; k4 < DK / 4; k4++) {
                const float4 kk = kv[k4];
                m += s[4 * k4] * kk.x + s[4 * k4 + 1] * kk.y + s[4 * k4 + 2] * kk.z + s[4 * k4 + 3] * kk.w;
            }
            const float delta = (vj - m) * beta;
            for (int k4 = 0; k4 < DK / 4; k4++) {
                const float4 kk = kv[k4];
                s[4 * k4] += kk.x * delta; s[4 * k4 + 1] += kk.y * delta;
                s[4 * k4 + 2] += kk.z * delta; s[4 * k4 + 3] += kk.w * delta;
            }
        }
        global const float4* qv = (global const float4*)(Qn + ((long)t * NK + hk) * DK);
        float o = 0.f;
        for (int k4 = 0; k4 < DK / 4; k4++) {
            const float4 qq = qv[k4];
            o += s[4 * k4] * qq.x + s[4 * k4 + 1] * qq.y + s[4 * k4 + 2] * qq.z + s[4 * k4 + 3] * qq.w;
        }
        O[((long)t * NV + hv) * DV + j] = o;
    }
    for (int k = 0; k < DK; k++) Sp[k * DV] = s[k];
}

/* one sub-group per (token, key head): G = NV / NK * DV channels, G / SGS per lane */
REQ kernel void k_dgp_norm(global const float* O, global const float* P, int PS, int zoff, global const float* nw,
                           float eps, int NK, int NV, int T, global float* Out) {
    const int u = get_group_id(0) * (get_local_size(0) / SGS) + get_sub_group_id();
    if (u >= T * NK) return;
    const int G = NV / NK * DV, t = u / NK, g = u % NK, l = get_sub_group_local_id();
    global const float* o = O + (long)t * NV * DV + g * G;
    global const float* z = P + (long)t * PS + zoff + g * G;
    float ss = 0.f;
    for (int e = l; e < G; e += SGS) { const float x = o[e] * silu(z[e]); ss += x * x; }
    ss = sub_group_reduce_add(ss);
    const float r = rsqrt(ss / (float)G + eps);
    global float* out = Out + (long)t * NV * DV + g * G;
    for (int e = l; e < G; e += SGS) out[e] = o[e] * silu(z[e]) * r * nw[g * G + e];
}
