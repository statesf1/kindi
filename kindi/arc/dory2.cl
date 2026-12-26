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

/* ---------------------------------------------------------------- the rest of the Dory 2.0 forward pass (correctness-first kernels) */

/* y = rmsnorm(h) * w [* scale + shift]; one work-group of 128 lanes per token, H values strided over the lanes. scale / shift: [H] vectors or NULL */
__attribute__((reqd_work_group_size(128, 1, 1)))
kernel void k_rmsfilm(global const float* h, global const float* w, float eps, int H, global const float* scale,
                      global const float* shift, global float* y) {
    const int t = get_group_id(0), l = get_local_id(0);
    global const float* r = h + (long)t * H;
    float ss = 0.f;
    for (int i = l; i < H; i += 128) ss += r[i] * r[i];
    ss = work_group_reduce_add(ss);
    const float s = rsqrt(ss / (float)H + eps);
    for (int i = l; i < H; i += 128) {
        float v = r[i] * s * w[i];
        if (scale) v = v * scale[i] + shift[i];
        y[(long)t * H + i] = v;
    }
}

/* loop entry: lin = state + hin (-> loopin); cur = lin (first loop) or rmsnorm(lin) * w * scale + shift + hin * mix */
__attribute__((reqd_work_group_size(128, 1, 1)))
kernel void k_entry(global const float* state, global const float* hin, global const float* w, float eps, int H, int first,
                    global const float* scale, global const float* shift, global const float* mix, global float* loopin,
                    global float* cur) {
    const int t = get_group_id(0), l = get_local_id(0);
    const long b = (long)t * H;
    float ss = 0.f;
    for (int i = l; i < H; i += 128) { const float v = state[b + i] + hin[b + i]; loopin[b + i] = v; ss += v * v; }
    ss = work_group_reduce_add(ss);
    const float s = rsqrt(ss / (float)H + eps);
    for (int i = l; i < H; i += 128) {
        const float v = loopin[b + i];
        cur[b + i] = first ? v : v * s * w[i] * scale[i] + shift[i] + (mix ? hin[b + i] * mix[i] : 0.f);
    }
}

/* loop exit: bproj = state_update(loopin) (+ bias); beta = sigmoid(bproj) * alpha; new = state + beta (cur - state);
   state = state + (new - state) * gate */
kernel void k_blend(global float* state, global const float* cur, global const float* bproj, global const float* alpha,
                    global const float* gate, int H, int n) {
    const int i = get_global_id(0);
    if (i >= n) return;
    const int c = i % H;
    const float s = state[i], beta = 1.f / (1.f + exp(-bproj[i])) * alpha[c];
    const float nw = s + beta * (cur[i] - s);
    state[i] = s + (nw - s) * gate[c];
}

/* h += y * gate (gate [H] or NULL) */
kernel void k_resid(global float* h, global const float* y, global const float* gate, int H, int n) {
    const int i = get_global_id(0);
    if (i < n) h[i] += y[i] * (gate ? gate[i % H] : 1.f);
}

kernel void k_addbias(global float* x, global const float* b, int H, int n) {
    const int i = get_global_id(0);
    if (i < n) x[i] += b[i % H];
}

kernel void k_relu2(global float* x, int n) {
    const int i = get_global_id(0);
    if (i < n) { const float v = fmax(x[i], 0.f); x[i] = v * v; }
}

/* x [.][R] *= vec [R] */
kernel void k_mulvec(global float* x, global const float* vec, int R, int n) {
    const int i = get_global_id(0);
    if (i < n) x[i] *= vec[i % R];
}

/* y [T][ystride] (columns 0 .. R-1 from the pointer) = X [T][XS] . W [R][K]^T (+ bias [R]) (acc: += ), T <= 8 tokens sharing one read of W;
   one sub-group per row, float4 loads (K % 64 == 0 is the fast case; K % 4 == 0 required) */
REQ kernel void k_f32mm(global const float* W, int R, int K, global const float* X, int XS, int T, global float* y,
                        int ystride, global const float* bias, int acc) {
    const int row = get_group_id(0) * (get_local_size(0) / SGS) + get_sub_group_id();
    if (row >= R) return;
    const int l = get_sub_group_local_id();
    global const float4* w = (global const float4*)(W + (long)row * K);
    float s[8];
    for (int t = 0; t < 8; t++) s[t] = 0.f;
    for (int k = l; k < K / 4; k += SGS) {
        const float4 wv = w[k];
        for (int t = 0; t < 8; t++) {
            if (t < T) {
                const float4 xv = vload4(k, X + (long)t * XS);
                s[t] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
            }
        }
    }
    for (int t = 0; t < 8; t++) {
        if (t < T) {
            const float v = sub_group_reduce_add(s[t]);
            if (l == 0) {
                global float* o = y + (long)t * ystride + row;
                const float r = v + (bias ? bias[row] : 0.f);
                *o = acc ? *o + r : r;
            }
        }
    }
}

/* the K and V rows of tokens 0 .. T-1 of P [T][PS] (columns koff, voff; n = NKV * HD each) into the caches at position prm[0] + t */
kernel void k_kvstore(global const float* P, int PS, int koff, int voff, global float* Kc, global float* Vc, global const int* prm, int T, int n) {
    const int i = get_global_id(0);
    if (i >= T * n) return;
    const int t = i / n, c = i % n, pos0 = prm[0];
    Kc[(long)(pos0 + t) * n + c] = P[(long)t * PS + koff + c];
    Vc[(long)(pos0 + t) * n + c] = P[(long)t * PS + voff + c];
}

/* causal GQA attention without positions: one sub-group per (head, token); 8 of the 128 dims per lane, online softmax; token t sits at position prm[0] + t */
REQ kernel void k_attn_nope(global const float* P, int PS, global const float* Kc, global const float* Vc, global const int* prm, int NH,
                            int NKV, float scale, global float* out) {
    const int h = get_group_id(0), t = get_group_id(1), l = get_sub_group_local_id(), pos0 = prm[0];
    const int kvh = h / (NH / NKV), HD = 128;
    float q[8], acc[8];
    for (int i = 0; i < 8; i++) { q[i] = P[(long)t * PS + h * HD + 8 * l + i]; acc[i] = 0.f; }
    float m = -INFINITY, den = 0.f;
    for (int p = 0; p <= pos0 + t; p++) {
        global const float* k = Kc + ((long)p * NKV + kvh) * HD + 8 * l;
        float s = 0.f;
        for (int i = 0; i < 8; i++) s += q[i] * k[i];
        s = sub_group_reduce_add(s) * scale;
        const float mn = fmax(m, s), a = exp(m - mn), w = exp(s - mn);
        global const float* v = Vc + ((long)p * NKV + kvh) * HD + 8 * l;
        for (int i = 0; i < 8; i++) acc[i] = acc[i] * a + w * v[i];
        den = den * a + w;
        m = mn;
    }
    for (int i = 0; i < 8; i++) out[((long)t * NH + h) * HD + 8 * l + i] = acc[i] / den;
}

/* long-context attention: the positions of each (head, token) are split over NS work-groups (partial online softmax), then merged */
#define ATT_NS 32
REQ kernel void k_attn_part(global const float* P, int PS, global const float* Kc, global const float* Vc, global const int* prm, int NH,
                            int NKV, float scale, global float* part) {
    const int h = get_group_id(0), t = get_group_id(1) / ATT_NS, sp = get_group_id(1) % ATT_NS, l = get_sub_group_local_id();
    const int n = prm[0] + t + 1, chunk = (n + ATT_NS - 1) / ATT_NS, p0 = sp * chunk, p1 = min(n, p0 + chunk);
    const int kvh = h / (NH / NKV), HD = 128;
    float q[8], acc[8];
    for (int i = 0; i < 8; i++) { q[i] = P[(long)t * PS + h * HD + 8 * l + i]; acc[i] = 0.f; }
    float m = -INFINITY, den = 0.f;
    for (int p = p0; p < p1; p++) {
        global const float* k = Kc + ((long)p * NKV + kvh) * HD + 8 * l;
        float sc = 0.f;
        for (int i = 0; i < 8; i++) sc += q[i] * k[i];
        sc = sub_group_reduce_add(sc) * scale;
        const float mn = fmax(m, sc), a = exp(m - mn), w = exp(sc - mn);
        global const float* v = Vc + ((long)p * NKV + kvh) * HD + 8 * l;
        for (int i = 0; i < 8; i++) acc[i] = acc[i] * a + w * v[i];
        den = den * a + w;
        m = mn;
    }
    global float* o = part + (((long)t * NH + h) * ATT_NS + sp) * 132;
    for (int i = 0; i < 8; i++) o[8 * l + i] = acc[i];
    if (l == 0) { o[128] = m; o[129] = den; }
}

REQ kernel void k_attn_merge(global const float* part, int NH, global float* out) {
    const int h = get_group_id(0), t = get_group_id(1), l = get_sub_group_local_id(), HD = 128;
    global const float* b = part + ((long)t * NH + h) * ATT_NS * 132;
    float m = -INFINITY;
    for (int s = 0; s < ATT_NS; s++) m = fmax(m, b[s * 132 + 128]);
    float acc[8], den = 0.f;
    for (int i = 0; i < 8; i++) acc[i] = 0.f;
    for (int s = 0; s < ATT_NS; s++) {
        const float d = b[s * 132 + 129];
        if (d == 0.f) continue;
        const float w = exp(b[s * 132 + 128] - m);
        den += d * w;
        for (int i = 0; i < 8; i++) acc[i] += w * b[s * 132 + 8 * l + i];
    }
    for (int i = 0; i < 8; i++) out[((long)t * NH + h) * HD + 8 * l + i] = acc[i] / den;
}
