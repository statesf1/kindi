"""Dory 2.0 (looped gated-DeltaProduct hybrid, GGUF arch "dory2") on an Intel Arc card.

A correctness-first engine: every product of a sublayer runs on the card (K-quant GEMV / GEMM of kindi/arc/kq.cl, the GDP kernels of
dory2.cl) as direct launches. The math is docs/dev/DORY2-SPEC.md section 3-4, checked against tools/dory2_ref.py.

  input block (sublayers 0 .. n_in-1), then K loops of the shared recurrent block (each loop: entry norm / input mixing, the 24
  sublayers with per-loop FiLM + gate + adapter, the state blend), then the output block (conditioned with the last loop's vector)
  and the LM head. The loop conditioning (c_k and every sublayer's scale / shift / gate / adapter gate, the seam vectors) depends only
  on (K, loop): it is computed once per K on the host and kept on the card. GDP state and attention K/V are per virtual layer
  (per loop), the "per_loop" cache mode.

Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.
"""
import math
import os
import time

import numpy as np

from kindi.arc import ze
from kindi.arc import kquant as KQ
from kindi.arc.dory2_load import Dory2Gguf
from kindi.arc.qwen35 import Mat

CL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dory2.cl")
F32 = 0
GRAPH = os.environ.get("KINDI_DORY_GRAPH", "1") != "0"      # decode steps replay a recorded command list
ATT_NS = 32                                                    # position splits of the attention kernels (dory2.cl)
RPW = int(os.environ.get("KINDI_DORY_RPW", "2"))             # weight rows per work-group of the matrix-vector kernels
TMAX_GEMV = 5               # products of up to this many tokens use the matrix-vector kernels


def _off(buf, nbytes):
    """the address nbytes into a card buffer or an address"""
    if not nbytes:
        return buf
    return ze.Ptr(int(buf) + nbytes)


def _softplus(x):
    return np.where(x > 20, x, np.log1p(np.exp(np.minimum(x, 20)))).astype(np.float32)


def _silu(x):
    return x / (1 + np.exp(-x))


class Dory2(object):
    def __init__(self, path, ctx=2048, tmax=64, loops=None, dev=None, log=print):
        t0 = time.time()
        self.dev = dev = dev or ze.Device()
        self.g = g = Dory2Gguf(path)
        self.H, self.F, self.V, self.eps = g.H, g.F, g.V, g.eps
        self.NH, self.NKV, self.HD = g.NH, g.NKV, g.HD
        self.n_in, self.n_rec, self.n_out, self.pattern = g.n_in, g.n_rec, g.n_out, g.pattern
        self.NK, self.NV, self.DK, self.DV, self.M = g.HK, g.HV, g.DK, g.DV, g.M
        self.cond, self.max_loops, self.rank = g.cond, g.max_loops, g.adapter_rank
        self.ctx, self.tmax = ctx, (tmax + 15) // 16 * 16
        self.C = self.M * self.NV * self.DV + (self.M + 1) * self.NK * self.DK
        self.PS = self.C + self.NV * self.DV + self.NV + self.M * self.NV
        self.zoff, self.aoff = self.C, self.C + self.NV * self.DV
        self.boff = self.aoff + self.NV
        self.k = dev.build(CL, "-ze-opt-large-register-file")
        self.kq = dev.build(KQ.KQ_CL)
        self.out_dir = None
        n_phys = g.n_layer
        self.L = [self._layer(p) for p in range(n_phys)]
        self.out_norm = self._f32dev("output_norm.weight")
        self.head = self._mat(["output.weight"])
        self.su_w, self.su_b = self._wt("state_update.weight"), self._f32dev("state_update.bias")
        self.alpha = dev.to_dev(_softplus(g.f32("state_alpha.weight")))
        self.entry_w = self._f32dev("loop_entry_norm.weight")
        self._host = {n: g.f32(n) for n in ("loop_cond_up.weight", "loop_cond_up.bias", "loop_cond_down.weight",
                                            "loop_cond_down.bias", "loop_entry_gamma.weight", "loop_entry_gamma.bias",
                                            "loop_entry_beta.weight", "loop_entry_beta.bias", "loop_exit_gate.weight",
                                            "loop_exit_gate.bias", "loop_input_mix.weight", "loop_input_mix.bias")}
        self.tables = {}
        self._buffers()
        self.loops = None
        self.reset(loops or g.loops)
        log("dory2: %s loaded: %.2f GB on the card in %.0f s" % (os.path.basename(path), dev.allocated / 1e9, time.time() - t0))

    # ---------------------------------------------------------------- loading
    def _f32dev(self, name):
        return self.dev.to_dev(self.g.f32(name).reshape(-1))

    def _wt(self, name):
        """F32 device vector, or a quantized Mat when the GGUF stores the tensor as Q6_K"""
        if self.g.type(name) == KQ.Q6_K:
            return self._mat([name])
        return self._f32dev(name)

    def _mat(self, names):
        g = self.g
        parts = [(g.raw(n), g.shape(n)[0]) for n in names]
        tys = {g.type(n) for n in names}
        assert len(tys) == 1 and tys <= {KQ.Q4_K, KQ.Q6_K}, (names, tys)
        return Mat(self.dev, tys.pop(), parts, g.shape(names[0])[1])

    def _layer(self, p):
        b, kind = "blk.%d." % p, self.pattern[p]
        Lr = {"kind": kind, "norm": self._f32dev(b + "attn_norm.weight")}
        if kind == "-":
            Lr["up"], Lr["down"] = self._mat([b + "ffn_up.weight"]), self._mat([b + "ffn_down.weight"])
        elif kind == "*":
            Lr["qkv"] = self._mat([b + "attn_q.weight", b + "attn_k.weight", b + "attn_v.weight"])
            Lr["o"] = self._mat([b + "attn_output.weight"])
        else:
            Lr["in"] = self._mat([b + "attn_v.weight", b + "attn_k.weight", b + "attn_q.weight", b + "attn_gate.weight"])
            Lr["ab"] = self.dev.to_dev(np.concatenate([self.g.f32(b + "ssm_alpha.weight"), self.g.f32(b + "ssm_beta.weight")]))   # a rows, then b rows
            Lr["cw"], Lr["A"], Lr["dtb"] = self._f32dev(b + "ssm_conv1d.weight"), self._f32dev(b + "ssm_a"), self._f32dev(b + "ssm_dt.bias")
            Lr["nw"] = self._f32dev(b + "ssm_norm.weight")
            Lr["out"] = self._mat([b + "ssm_out.weight"])
        if p >= self.n_in:
            Lr["cond"] = {n: self.g.f32(b + n) for n in ("loop_gamma.weight", "loop_gamma.bias", "loop_beta.weight", "loop_beta.bias",
                                                         "loop_gate.weight", "loop_gate.bias", "loop_adapter_gate.weight",
                                                         "loop_adapter_gate.bias")}
            Lr["adown"], Lr["aup"] = self._wt(b + "loop_adapter_down.weight"), self._wt(b + "loop_adapter_up.weight")
        return Lr

    def _buffers(self):
        d, H = self.dev, self.H
        T = max(self.tmax, 256)              # the prompt products read whole 256-token tiles of their inputs
        f = lambda n: d.alloc(4 * n)                                       # noqa: E731
        self.h, self.xn, self.mix = f(T * H), f(T * H), f(T * H)
        self.hin, self.state, self.loopin, self.bproj = f(T * H), f(T * H), f(T * H), f(T * H)
        wide = max(self.F, self.PS, 5 * H)
        self.proj = f(T * wide)
        self.xq, self.xs = d.alloc(T * wide), f(T * wide // 256)
        self.sx = f(T * wide // 32)
        self.dbuf = f(T * self.rank)
        self.apart = f(self.tmax * self.NH * ATT_NS * 132)
        self.conv = f(T * self.C)
        self.qn, self.kn = f(T * self.NK * self.DK), f(T * self.M * self.NK * self.DK)
        self.bt, self.eg = f(T * self.M * self.NV), f(T * self.NV)
        self.oraw, self.o = f(T * self.NV * self.DV), f(T * max(self.NV * self.DV, self.NH * self.HD))
        self.logits = f(self.tmax * self.V)
        self.prm = d.alloc(64)                                             # prm[0]: the position of the first token of a call
        self.graphs = {}
        self.cl = d.imm
        self.S, self.cs, self.Kc, self.Vc = {}, {}, {}, {}

    # ---------------------------------------------------------------- per-K tables (host)
    def _cvec(self, K, k):
        hf, H = self._host, self.cond
        half = H // 2
        fr = np.exp(-math.log(100.0) * np.arange(half, dtype=np.float32) / half)
        e = lambda v: np.concatenate([np.cos(v * fr * 100.0), np.sin(v * fr * 100.0)]).astype(np.float32)   # noqa: E731
        x = np.concatenate([e((k + 1) / K), e(min(K, self.max_loops) / self.max_loops)])
        x = _silu(hf["loop_cond_up.weight"] @ x + hf["loop_cond_up.bias"])
        return (hf["loop_cond_down.weight"] @ x + hf["loop_cond_down.bias"]).astype(np.float32)

    def _tables(self, K):
        """per loop: seam vectors and, per conditioned sublayer p, [scale | shift | gate | adapter gate] on the card"""
        if K in self.tables:
            return self.tables[K]
        hf, d = self._host, self.dev
        cs = [self._cvec(K, k) for k in range(K)]
        seam = []
        for k, c in enumerate(cs):
            v = lambda n: (hf[n + ".weight"] @ c + hf[n + ".bias"]).astype(np.float32)           # noqa: E731
            seam.append((d.to_dev(1 + v("loop_entry_gamma")), d.to_dev(v("loop_entry_beta")), d.to_dev(v("loop_input_mix")),
                         d.to_dev(v("loop_exit_gate") + (1.0 if k == 0 else 0.0))))
        sub = {}
        for p in range(self.n_in, self.g.n_layer):
            cd = self.L[p]["cond"]
            ks = range(K) if p < self.n_in + self.n_rec else [K - 1]
            for k in ks:
                c = cs[k]
                v = lambda n: (cd[n + ".weight"] @ c + cd[n + ".bias"]).astype(np.float32)       # noqa: E731
                sub[(p, k)] = d.to_dev(np.concatenate([1 + v("loop_gamma"), v("loop_beta"), 1 + v("loop_gate"), v("loop_adapter_gate")]))
        self.tables[K] = (seam, sub)
        return self.tables[K]

    # ---------------------------------------------------------------- state
    def vlayer(self, p, k):
        """index of the virtual layer: physical p run in loop k (input / output blocks: k ignored)"""
        if p < self.n_in:
            return p
        if p < self.n_in + self.n_rec:
            return self.n_in + k * self.n_rec + (p - self.n_in)
        return self.n_in + self.loops * self.n_rec + (p - self.n_in - self.n_rec)

    def reset(self, loops=None):
        d = self.dev
        if loops is not None and loops != self.loops:
            self.graphs = {}
            for b in list(self.S.values()) + list(self.cs.values()) + list(self.Kc.values()) + list(self.Vc.values()):
                d.free(b)
            self.S, self.cs, self.Kc, self.Vc = {}, {}, {}, {}
            self.loops = loops
            n = self.n_in + loops * self.n_rec + self.n_out
            for p in range(self.g.n_layer):
                ks = range(loops) if self.n_in <= p < self.n_in + self.n_rec else [0]
                for k in ks:
                    v = self.vlayer(p, k)
                    if self.pattern[p] == "M":
                        self.S[v] = d.alloc(4 * self.NV * self.DK * self.DV)
                        self.cs[v] = d.alloc(4 * 3 * self.C)
                    elif self.pattern[p] == "*":
                        self.Kc[v] = d.alloc(4 * self.ctx * self.NKV * self.HD)
                        self.Vc[v] = d.alloc(4 * self.ctx * self.NKV * self.HD)
            assert n == self.vlayer(self.g.n_layer - 1, 0) + 1
        for b in list(self.S.values()) + list(self.cs.values()):
            d.fill(b, 0)
        d.sync()
        self.pos = 0
        self._tables(self.loops)

    # ---------------------------------------------------------------- launches (direct on the immediate list, or recorded into a graph)
    def _l(self, kern, groups, local, *args):
        kern.append(self.cl, groups, local, list(args))

    def _quant(self, x, T, K):
        nb = T * K // 256
        self._l(self.kq.k_quant256, ((nb + 3) // 4,), (64,), x, nb, self.xq, self.xs)
        if T > TMAX_GEMV:
            n32 = T * K // 32
            self._l(self.kq.k_sx32, ((n32 + 255) // 256,), (256,), self.xq, n32, self.sx)

    def _mm(self, m, T, y, ystride, acc=0):
        """y [T][ystride] (+)= x . m^T for the quantized activations of _quant"""
        if T <= TMAX_GEMV:
            m.append(self.cl, T, self.xq, self.xs, y, ystride, acc, RPW)
        else:
            m.gemm(self.cl, T, self.xq, self.xs, self.sx, y, ystride, acc)

    def _f32mm(self, W, R, K, X, XS, T, y, ystride, bias=None, acc=0):
        for t0 in range(0, T, 8):                       # 8 tokens share one read of the weights
            n = min(8, T - t0)
            self._l(self.k.k_f32mm, ((R + 3) // 4,), (64,), W, R, K, _off(X, 4 * t0 * XS), XS, n, _off(y, 4 * t0 * ystride), ystride,
                    bias, acc)

    def _wmm(self, W, R, K, X, XS, T, y, ystride, bias=None, acc=0):
        """_f32mm for F32 weights; quantized activations + GEMV/GEMM for Mat weights"""
        if not isinstance(W, Mat):
            return self._f32mm(W, R, K, X, XS, T, y, ystride, bias, acc)
        self._quant(X, T, K)
        self._mm(W, T, y, ystride, acc)
        if bias is not None:
            self._l(self.k.k_addbias, ((T * R + 255) // 256,), (256,), y, bias, R, T * R)

    def _sublayer(self, p, k, T, cond):
        L, H, k_, l = self.L[p], self.H, self.k, self._l
        kind = L["kind"]
        scale = shift = gate = ag = None
        if cond is not None:
            tb = cond
            scale, shift, gate, ag = tb, tb.at(4 * H), tb.at(8 * H), tb.at(12 * H)
        l(k_.k_rmsfilm, (T,), (128,), self.h, L["norm"], self.eps, H, scale, shift, self.xn)
        if cond is not None:
            self._wmm(L["adown"], self.rank, H, self.xn, H, T, self.dbuf, self.rank)
            l(k_.k_mulvec, ((T * self.rank + 255) // 256,), (256,), self.dbuf, ag, self.rank, T * self.rank)
            self._wmm(L["aup"], H, self.rank, self.dbuf, self.rank, T, self.xn, H, None, 1)
        v = self.vlayer(p, k)
        if kind == "-":
            self._quant(self.xn, T, H)
            self._mm(L["up"], T, self.proj, self.F)
            l(k_.k_relu2, ((T * self.F + 255) // 256,), (256,), self.proj, T * self.F)
            self._quant(self.proj, T, self.F)
            self._mm(L["down"], T, self.mix, H)
        elif kind == "*":
            self._quant(self.xn, T, H)
            n5 = (self.NH + 2 * self.NKV) * self.HD
            self._mm(L["qkv"], T, self.proj, n5)
            nkv = self.NKV * self.HD
            l(k_.k_kvstore, ((T * nkv + 255) // 256,), (256,), self.proj, n5, self.NH * self.HD, self.NH * self.HD + nkv, self.Kc[v],
              self.Vc[v], self.prm, T, nkv)
            l(k_.k_attn_part, (self.NH, T * ATT_NS), (16,), self.proj, n5, self.Kc[v], self.Vc[v], self.prm, self.NH, self.NKV,
              1.0 / math.sqrt(self.HD), self.apart)
            l(k_.k_attn_merge, (self.NH, T), (16,), self.apart, self.NH, self.o)
            self._quant(self.o, T, self.NH * self.HD)
            self._mm(L["o"], T, self.mix, H)
        else:
            self._quant(self.xn, T, H)
            self._mm(L["in"], T, self.proj, self.PS)
            self._f32mm(L["ab"], self.NV + self.M * self.NV, H, self.xn, H, T, self.proj.at(4 * self.aoff), self.PS)
            C, M, NK, NV = self.C, self.M, self.NK, self.NV
            l(k_.k_dgp_conv, ((C + 255) // 256,), (256,), self.proj, self.PS, C, T, self.cs[v], L["cw"], self.conv)
            nu = T * (M + 1) * NK + T
            l(k_.k_dgp_prep, ((nu + 3) // 4,), (64,), self.conv, C, self.proj, self.PS, self.aoff, self.boff, L["A"], L["dtb"], M, NK, NV,
              T, self.qn, self.kn, self.bt, self.eg)
            l(k_.k_dgp_scan, (NV, self.DV // 16), (16,), self.conv, C, self.qn, self.kn, self.bt, self.eg, M, NK, NV, T, self.S[v],
              self.oraw)
            l(k_.k_dgp_norm, ((T * NK + 3) // 4,), (64,), self.oraw, self.proj, self.PS, self.zoff, L["nw"], self.eps, NK, NV, T, self.o)
            self._quant(self.o, T, NV * self.DV)
            self._mm(L["out"], T, self.mix, H)
        l(k_.k_resid, ((T * H + 255) // 256,), (256,), self.h, self.mix, gate, H, T * H)

    def _body(self, T, mode):
        """every launch of a call of T tokens, from the embedded rows in self.h to the logits (mode: True all rows, "last", False none)"""
        H, K, d, l, k_ = self.H, self.loops, self.dev, self._l, self.k
        seam, sub = self._tables(K)
        for p in range(self.n_in):
            self._sublayer(p, 0, T, None)
        d.copy(self.hin, self.h, 4 * T * H, cl=self.cl)
        d.copy(self.state, self.h, 4 * T * H, cl=self.cl)
        for k in range(K):
            es, eb, em, eg = seam[k]
            l(k_.k_entry, (T,), (128,), self.state, self.hin, self.entry_w, self.eps, H, 1 if k == 0 else 0, es, eb, em, self.loopin, self.h)
            for p in range(self.n_in, self.n_in + self.n_rec):
                self._sublayer(p, k, T, sub[(p, k)])
            self._wmm(self.su_w, H, H, self.loopin, H, T, self.bproj, H, self.su_b)
            l(k_.k_blend, ((T * H + 255) // 256,), (256,), self.state, self.h, self.bproj, self.alpha, eg, H, T * H)
        d.copy(self.h, self.state, 4 * T * H, cl=self.cl)
        for p in range(self.n_in + self.n_rec, self.g.n_layer):
            self._sublayer(p, 0, T, sub[(p, K - 1)])
        if not mode:
            return
        l(k_.k_rmsfilm, (T,), (128,), self.h, self.out_norm, self.eps, H, None, None, self.xn)
        if mode == "last":                          # the head on the last row only (generation)
            self._quant(self.xn.at(4 * (T - 1) * H), 1, H)
            T = 1
        else:
            self._quant(self.xn, T, H)
        self._mm(self.head, T, self.logits, self.V)

    def _embed(self, ids):
        ne, ty, off = self.g.t["token_embd.weight"]
        rb = self.H // 256 * KQ.BLOCK[ty]
        mm = self.g.mm
        rows = np.empty((len(ids), self.H), np.float32)
        for i, t in enumerate(ids):                     # (only the row's bytes: raw() would copy the whole 226 MB table)
            rows[i] = KQ.dequant(ty, mm[off + t * rb:off + (t + 1) * rb], 1, self.H)[0]
        return rows

    def _chunk(self, ids, mode):
        """T <= tmax tokens at positions self.pos ..; returns the logits ([T][V], or [1][V] for "last") or None"""
        T, d = len(ids), self.dev
        d.upload(self.h, self._embed(ids))
        d.upload(self.prm, np.array([self.pos], np.int32))
        if T == 1 and GRAPH:                       # a decode step: recorded once per loop count, replayed
            key = (self.loops, mode)
            g = self.graphs.get(key)
            if g is None:
                g = d.graph()
                self.cl = g.cl
                try:
                    self._body(1, mode)
                finally:
                    self.cl = d.imm
                g.end()
                self.graphs[key] = g
            g.run()
        else:
            self._body(T, mode)
        self.pos += T
        if not mode:
            return None
        n = T if mode is True else 1
        d.sync()
        return d.download(self.logits, np.float32, n * self.V).reshape(n, self.V)

    def forward(self, ids, logits=True, progress=None):
        """the logits [len(ids), V] of ids at the next positions (state advances); logits="last": [1, V] of the last token only
        (the head is the costliest product of a prompt chunk); False: none. progress(n): tokens read so far, after each chunk"""
        assert self.pos + len(ids) <= self.ctx, "context"
        out, n = [], len(ids)
        for i in range(0, n, self.tmax):
            c = ids[i:i + self.tmax]
            last = i + self.tmax >= n
            mode = logits if (logits is True or last) else False
            out.append(self._chunk(c, mode))
            if progress:
                progress(min(i + self.tmax, n))
        self.dev.sync()
        if not logits:
            return None
        return np.concatenate([o for o in out if o is not None])
