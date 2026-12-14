"""What does the bf16 matrix_mad_k16 builtin compute on this GPU at sub-group size 16? One-hot probes of A (short8 per
lane) and B (int8 per lane). Run in WSL2 from the source root: python3 tools/arc140t/dpas_probe.py"""
import os
import numpy as np
from kindi.arc import ze

ONE = 0x3F80
dev = ze.Device()
m = dev.build(os.path.join(os.path.dirname(os.path.abspath(__file__)), "dpas_probe.cl"))


def run(A, B):
    a, b, c = dev.to_dev(A.astype(np.uint16)), dev.to_dev(B.astype(np.uint32)), dev.alloc(4 * 128)
    m.dp((1,), (16,), a, b, c)
    dev.sync()
    return dev.download(c, np.float32, 128).reshape(16, 8)      # [lane][m]


allB = np.full(128, ONE | (ONE << 16), np.uint32)
allA = np.full(128, ONE, np.uint16)
print("device", dev.name, hex(dev.device_id))
print("all ones -> C (expect 16 everywhere if K=16 sums):", np.unique(run(allA, allB)))
print("--- one-hot A (lane, m): which C[lane][m] become nonzero (A all-ones B)")
seen = {}
for l in range(16):
    for mm in range(8):
        A = np.zeros(128, np.uint16)
        A[l * 8 + mm] = ONE
        C = run(A, allB)
        nz = tuple(sorted(set(map(tuple, np.argwhere(C != 0).tolist()))))
        rows = sorted({r for _, r in nz}); cols = sorted({c for c, _ in nz})
        seen.setdefault((tuple(rows), tuple(cols), round(float(C.max()), 3)), []).append((l, mm))
for k, v in seen.items():
    print("A elems", v[:4], "..." if len(v) > 4 else "", "(%d)" % len(v), "-> m rows", k[0], "lanes", k[1], "value", k[2])
print("--- one-hot B (lane, v, half) with A all-ones")
seen = {}
for l in range(16):
    for v in range(8):
        for h in range(2):
            B = np.zeros(128, np.uint32)
            B[l * 8 + v] = ONE << (16 * h)
            C = run(allA, B)
            nz = np.argwhere(C != 0).tolist()
            rows = sorted({r for _, r in nz}); cols = sorted({c for c, _ in nz})
            seen.setdefault((tuple(rows), tuple(cols), round(float(C.max()), 3)), []).append((l, v, h))
for k, v in seen.items():
    print("B elems", v[:4], "..." if len(v) > 4 else "", "(%d)" % len(v), "-> m rows", k[0], "lanes", k[1], "value", k[2])
