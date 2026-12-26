"""Card tests of the Dory 2.0 GDP kernels (kindi/arc/dory2.cl) against float32 torch references made from the real weights.

  python -I tools/dory2_gdp_make.py HF_DIR DIR                     (any host: inputs + references -> DIR)
  python3 -m kindi.arc.dory2test --data DIR                        (the card; exit 1 on a FAIL)

Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.
"""
import json
import os
import sys
import time

import numpy as np

from kindi.arc import ze

CL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dory2.cl")
fails = []


def check(name, got, want, tol, **kw):
    e = float(np.abs(got - want).max() / (np.abs(want).max() + 1e-30))
    ok = bool(np.isfinite(got).all()) and e < tol
    print(json.dumps(dict(test=name, rel_err=float("%.3g" % e), tol=tol, ok=ok, **kw)), flush=True)
    if not ok:
        fails.append(name)


class Gdp(object):
    """the four kernels of one layer on the card: state S [NV][DK][DV] and conv window cs [3][C] stay on the card between calls"""
    def __init__(self, dev, k, md, w, tmax):
        self.dev, self.k = dev, k
        self.M, self.NK, self.NV, self.DK, self.DV, self.eps = md["M"], md["NK"], md["NV"], md["DK"], md["DV"], md["eps"]
        self.C = self.M * self.NV * self.DV + (self.M + 1) * self.NK * self.DK
        self.PS = self.C + self.NV * self.DV + self.NV + self.M * self.NV
        self.aoff, self.zoff = self.C + self.NV * self.DV, self.C
        self.boff = self.aoff + self.NV
        d = dev
        self.cw, self.A, self.dtb, self.nw = (d.to_dev(w[n]) for n in ("cw", "ssm_a", "dtb", "nw"))
        self.S = d.alloc(4 * self.NV * self.DK * self.DV)
        self.cs = d.alloc(4 * 3 * self.C)
        self.reset()
        M, NK, NV, DK, DV = self.M, self.NK, self.NV, self.DK, self.DV
        self.conv = d.alloc(4 * tmax * self.C)
        self.qn, self.kn = d.alloc(4 * tmax * NK * DK), d.alloc(4 * tmax * M * NK * DK)
        self.bt, self.eg = d.alloc(4 * tmax * M * NV), d.alloc(4 * tmax * NV)
        self.oraw, self.out = d.alloc(4 * tmax * NV * DV), d.alloc(4 * tmax * NV * DV)

    def record_one(self, cl, P, T, which):
        k, C, M, NK, NV = self.k, self.C, self.M, self.NK, self.NV
        if which == 0:
            k.k_dgp_conv.append(cl, ((C + 255) // 256,), (256,), [P, self.PS, C, T, self.cs, self.cw, self.conv])
        elif which == 1:
            nu = T * (M + 1) * NK + T
            k.k_dgp_prep.append(cl, ((nu + 3) // 4,), (64,), [self.conv, C, P, self.PS, self.aoff, self.boff, self.A, self.dtb,
                                                             M, NK, NV, T, self.qn, self.kn, self.bt, self.eg])
        elif which == 2:
            k.k_dgp_scan.append(cl, (NV, self.DV // 16), (16,), [self.conv, C, self.qn, self.kn, self.bt, self.eg, M, NK, NV, T,
                                                                self.S, self.oraw])
        else:
            k.k_dgp_norm.append(cl, ((T * NK + 3) // 4,), (64,), [self.oraw, P, self.PS, self.zoff, self.nw, self.eps, NK, NV, T,
                                                                 self.out])

    def reset(self):
        self.dev.fill(self.S, 0)
        self.dev.fill(self.cs, 0)

    def record(self, cl, P, T):
        k, C, M, NK, NV = self.k, self.C, self.M, self.NK, self.NV
        k.k_dgp_conv.append(cl, ((C + 255) // 256,), (256,), [P, self.PS, C, T, self.cs, self.cw, self.conv])
        nu = T * (M + 1) * NK + T
        k.k_dgp_prep.append(cl, ((nu + 3) // 4,), (64,), [self.conv, C, P, self.PS, self.aoff, self.boff, self.A, self.dtb,
                                                         M, NK, NV, T, self.qn, self.kn, self.bt, self.eg])
        k.k_dgp_scan.append(cl, (NV, self.DV // 16), (16,), [self.conv, C, self.qn, self.kn, self.bt, self.eg, M, NK, NV, T,
                                                            self.S, self.oraw])
        k.k_dgp_norm.append(cl, ((T * NK + 3) // 4,), (64,), [self.oraw, P, self.PS, self.zoff, self.nw, self.eps, NK, NV, T,
                                                             self.out])

    def run(self, Pnp):
        T = Pnp.shape[0]
        P = self.dev.to_dev(np.ascontiguousarray(Pnp, np.float32))
        k, C, M, NK, NV = self.k, self.C, self.M, self.NK, self.NV
        k.k_dgp_conv(((C + 255) // 256,), (256,), P, self.PS, C, T, self.cs, self.cw, self.conv)
        nu = T * (M + 1) * NK + T
        k.k_dgp_prep(((nu + 3) // 4,), (64,), self.conv, C, P, self.PS, self.aoff, self.boff, self.A, self.dtb, M, NK, NV, T,
                     self.qn, self.kn, self.bt, self.eg)
        k.k_dgp_scan((NV, self.DV // 16), (16,), self.conv, C, self.qn, self.kn, self.bt, self.eg, M, NK, NV, T, self.S, self.oraw)
        k.k_dgp_norm(((T * NK + 3) // 4,), (64,), self.oraw, P, self.PS, self.zoff, self.nw, self.eps, NK, NV, T, self.out)
        self.dev.sync()
        o = self.dev.download(self.out, np.float32, T * NV * self.DV).reshape(T, NV * self.DV)
        self.dev.free(P)
        return o


def main(argv):
    d = argv[argv.index("--data") + 1]
    md = json.load(open(os.path.join(d, "meta.json")))
    dev = ze.Device()
    k = dev.build(CL, "-ze-opt-large-register-file")
    for li in md["layers"]:
        w = np.load(os.path.join(d, "l%d.npz" % li))
        T, sp = md["T"], md["split"]
        want = w["want"]
        g = Gdp(dev, k, md, w, T)
        o = g.run(w["P"])
        check("layer%d_full" % li, o, want, 2e-4, T=T)
        S = dev.download(g.S, np.float32).reshape(w["S"].shape)
        check("layer%d_state" % li, S, w["S"], 2e-4)
        check("layer%d_conv_state" % li, dev.download(g.cs, np.float32).reshape(3, g.C), w["cs"], 1e-5)
        g.reset()                                                   # prompt in two parts, then one token at a time
        parts = [g.run(w["P"][:sp])]
        for t in range(sp, T):
            parts.append(g.run(w["P"][t:t + 1]))
        check("layer%d_split_decode" % li, np.concatenate(parts), want, 2e-4, split=sp)
        check("layer%d_split_state" % li, dev.download(g.S, np.float32).reshape(w["S"].shape), w["S"], 2e-4)
        if li == md["layers"][0]:
            from kindi.arc.ktest import timed
            for T2 in (1, 5, 28, 256):
                g2 = Gdp(dev, k, md, w, T2)
                P = dev.to_dev(np.ascontiguousarray(np.resize(w["P"], (T2, w["P"].shape[1])), np.float32))
                dt = timed(dev, lambda cl: g2.record(cl, P, T2))
                print(json.dumps({"time": "gdp_layer_kernels", "T": T2, "us": round(dt * 1e6, 1)}), flush=True)
                if os.environ.get("DORY2_PROF"):
                    for i, nm in enumerate(("conv", "prep", "scan", "norm")):
                        def one(cl, i=i):
                            class Only(object):
                                def __init__(s, cl): s.cl, s.n = cl, 0
                            return g2.record_one(cl, P, T2, i)
                        print(json.dumps({"time": nm, "T": T2, "us": round(timed(dev, one) * 1e6, 1)}), flush=True)
    print("FAIL: %s" % fails if fails else "PASS")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
