"""Q8M.gemmb (inkling.py, moe.cl gemmb_q80) on the dense shapes of Inkling-2-Mini against numpy, for prompt-chunk sizes T > 8."""
import numpy as np
from kindi.arc import ze, inkling as I, qwen35moe as QM

dev = ze.Device()
km = dev.build(I.MOE_CL if hasattr(I, "MOE_CL") else I.CL)
rng = np.random.default_rng(1)


def bf16r(x):
    u = x.astype(np.float32).view(np.uint32)
    u = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
    return (u.astype(np.uint32) << 16).view(np.float32), u.astype(np.uint16)


for (R, K) in ((300, 2048), (300, 2304)):
    nb = R * K // 32
    d = rng.uniform(0.001, 0.02, nb).astype(np.float16)
    q = rng.integers(-100, 100, (nb, 32)).astype(np.int8)
    raw = np.zeros((nb, 34), np.uint8)
    raw[:, :2] = d.view(np.uint8).reshape(nb, 2)
    raw[:, 2:] = q.view(np.uint8)
    W = (q.astype(np.float32) * d.astype(np.float32)[:, None]).reshape(R, K)
    M = I.Q8M(dev, raw.tobytes(), R, K, km)
    M8 = QM.Mat8(dev, QM.Q8_0, [(raw.tobytes(), R)], K)
    for T in (9, 64):
        x = rng.standard_normal((T, K)).astype(np.float32)
        xf, xb16 = bf16r(x)
        xbd = dev.to_dev(np.ascontiguousarray(xb16))
        y = dev.alloc(4 * T * R)
        g = dev.graph(); M.gemmb(g.cl, T, xbd, y, R); g.end(); g.run()
        got = dev.download(y, np.float32, T * R).reshape(T, R)
        y8 = dev.alloc(4 * T * R)
        g = dev.graph(); M8.gemmb(g.cl, T, xbd, y8, R); g.end(); g.run()
        got8 = dev.download(y8, np.float32, T * R).reshape(T, R)
        print("  Mat8 vs numpy %.3g ; Q8M vs numpy %.3g" % (np.abs(got8 - xf @ W.T).max() / np.abs(xf @ W.T).max(), np.abs(got - xf @ W.T).max() / np.abs(xf @ W.T).max()))
        want = xf @ W.T
        e = np.abs(got - want).max() / np.abs(want).max()
        bad = np.where(np.abs(got - want).max(axis=1) / np.abs(want).max() > 1e-3)[0]
        print("R=%d K=%d T=%d rel_err %.3g%s" % (R, K, T, e, "  bad rows %s" % bad[:8].tolist() if len(bad) else ""), flush=True)
