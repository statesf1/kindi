"""Card test of kq.cl gemm_q4k / gemm_q6k (int8 activations x Q4_K / Q6_K weights) against numpy, as kindi.arc.probe does
it, for several shapes including ones that are not multiples of the tile sizes, plus timing on the 27B shapes. Needs no
other kernel. Run in WSL2: PYTHONPATH=<source root> python3 tools/arc140t/test_gemm_int8.py [q4k|q6k ...]  (default: both)"""
import json
import sys

import numpy as np

from kindi.arc import ze
from kindi.arc import kquant as KQ
from kindi.arc.probe import rand_raw, timed

TYPES = {"q4k": (KQ.Q4_K, ["QS", "HD"]), "q6k": (KQ.Q6_K, ["QL", "QH", "SC", "D"])}
CHECKS = ((200, 5120, 70), (205, 2048, 300), (16, 256, 1), (131, 1024, 33))
SPEED = {"q4k": ((17408, 5120, "gate/up"), (5120, 17408, "down"), (10240, 5120, "gdn qkv")),
         "q6k": ((5120, 17408, "down"),)}


def main(names):
    dev = ze.Device()
    mod = dev.build(KQ.KQ_CL, "")
    rng = np.random.default_rng(3)
    fails = 0
    for tn in names:
        ty, wn = TYPES[tn]
        kern = getattr(mod, "gemm_" + tn)
        for rows, K, T in CHECKS:
            raw = rand_raw(ty, rows, K, rng)
            W = KQ.dequant(ty, raw, rows, K)
            m = KQ.KMat(dev, ty, raw, rows, K)
            Tp = (T + 255) // 256 * 256                      # the launch's token blocks read whole 32-token tiles
            x = rng.standard_normal((T, K)).astype(np.float32)
            xb = dev.to_dev(x)
            xq, xs, sx = dev.alloc(Tp * K), dev.alloc(Tp * K // 256 * 4), dev.alloc(Tp * K // 32 * 4)
            dev.fill(xq, 0), dev.fill(xs, 0), dev.fill(sx, 0)
            y = dev.alloc(T * rows * 4)
            mod.k_quant256(((T * K // 256 + 3) // 4,), (64,), xb, T * K // 256, xq, xs)
            mod.k_sx32(((T * K // 32 + 255) // 256,), (256,), xq, T * K // 32, sx)
            kern(((rows + 15) // 16, (T + 255) // 256), (128,), *([m.p[k] for k in wn] + [rows, K, xq, xs, sx, T, y, rows, 0]))
            dev.sync()
            got = dev.download(y).reshape(T, rows)
            q, s_ = KQ.quant256(x)
            xd = (q.astype(np.float32).reshape(T, -1, 256) * s_[:, :, None]).reshape(T, K)
            ref = xd.astype(np.float64) @ W.T.astype(np.float64)
            e = float(np.abs(got - ref).max() / np.abs(ref).max())
            ok = e < 1e-3 and bool(np.isfinite(got).all())
            fails += not ok
            print(json.dumps({"test": "gemm_" + tn, "rows": rows, "K": K, "T": T, "rel_err": float("%.3g" % e), "ok": ok}),
                  flush=True)
            for b in list(m.p.values()) + [xb, xq, xs, sx, y]:
                dev.free(b)
        for rows, K, name in SPEED[tn]:
            m = KQ.KMat(dev, ty, rand_raw(ty, rows, K, rng), rows, K)
            for T in (256, 512):
                xq, xs, sx, y = dev.alloc(T * K), dev.alloc(T * K // 64), dev.alloc(T * K // 8), dev.alloc(4 * T * rows)
                dev.fill(xq, 1), dev.fill(xs, 0), dev.fill(sx, 0)
                dt = timed(dev, lambda cl: kern.append(cl, ((rows + 15) // 16, (T + 255) // 256), (128,),
                                                       [m.p[k] for k in wn] + [rows, K, xq, xs, sx, T, y, rows, 0]), 5)
                print(json.dumps({"time": "gemm_" + tn, "shape": name, "T": T, "us": round(dt * 1e6, 1),
                                  "TOPS": round(2.0 * rows * K * T / dt / 1e12, 2)}), flush=True)
                for b in (xq, xs, sx, y):
                    dev.free(b)
            for b in m.p.values():
                dev.free(b)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or ["q4k", "q6k"]))
