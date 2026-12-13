"""One-hot map of the SIMD8 bf16 matrix_mad_k16 operand layout on this GPU (kernel dp8 of dpas8_probe.cl)."""
import os
import numpy as np
from kindi.arc import ze

ONE = 0x3F80
dev = ze.Device()
m = dev.build(os.path.join(os.path.dirname(os.path.abspath(__file__)), "dpas8_probe.cl"))


def run(A, B):
    a, b, c = dev.to_dev(A.astype(np.uint32)), dev.to_dev(B.astype(np.uint32)), dev.alloc(4 * 128)
    m.dp8((1,), (8,), a, b, c)
    dev.sync()
    return dev.download(c, np.float32, 64).reshape(8, 8)          # [lane][m]


ones = np.full(64, ONE | (ONE << 16), np.uint32)
print("all ones:", np.unique(run(ones, ones)))
for name in ("A", "B"):
    print("--- one-hot", name, "(lane, v, half) -> nonzero C[lane][m] cells (other operand all ones)")
    groups = {}
    for l in range(8):
        for v in range(8):
            for h in range(2):
                X = np.zeros(64, np.uint32); X[l * 8 + v] = ONE << (16 * h)
                C = run(X, ones) if name == "A" else run(ones, X)
                lanes = sorted({int(i) for i, _ in np.argwhere(C != 0)}); ms = sorted({int(j) for _, j in np.argwhere(C != 0)})
                groups.setdefault((tuple(lanes), tuple(ms), float(C.max())), []).append((l, v, h))
    for k, vv in sorted(groups.items(), key=lambda kv: kv[1][0]):
        print("  elems", vv[0], "..", vv[-1], "n=%d" % len(vv), "-> C lanes", k[0], "m", k[1], "val", k[2])
