"""Random check of the bf16 matrix_mad_k16 builtin on this GPU against numpy, at sub-group size 8 (DG2 layout) and 16
(Xe2 layout). Run in WSL2: PYTHONPATH=<source root> python3 tools/arc140t/dpas8_probe.py"""
import os
import numpy as np
from kindi.arc import ze

dev = ze.Device()
m = dev.build(os.path.join(os.path.dirname(os.path.abspath(__file__)), "dpas8_probe.cl"))
rng = np.random.default_rng(1)


def bf16(x):                                   # float32 -> bf16 bits (round to nearest even), and back
    u = x.astype(np.float32).view(np.uint32)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    return r, (r.astype(np.uint32) << 16).view(np.float32)


def run(kern, A, B, n_lanes, groups=1):
    a, b, c = dev.to_dev(A), dev.to_dev(B), dev.alloc(4 * 128)
    getattr(m, kern)((1,), (n_lanes,), a, b, c)
    dev.sync()
    return dev.download(c, np.float32, 128)


Abits, Af = bf16(rng.integers(-4, 5, (8, 16)).astype(np.float32))    # A[m][k]
Bbits, Bf = bf16(rng.integers(-4, 5, (16, 8)).astype(np.float32))    # B[k][n], n < 8
want = Af @ Bf                                                         # [m][n]
print("device", dev.name, hex(dev.device_id))
# SIMD8 (measured with dpas8_map.py): a[v] of lane l = A[row v][k = 2l, 2l+1] packed; b[v] of lane n = B[k = 2v, 2v+1][col n]
A8 = np.zeros((8, 8), np.uint32); B8 = np.zeros((8, 8), np.uint32)
for l in range(8):
    for v in range(8):
        A8[l, v] = int(Abits[v, 2 * l]) | (int(Abits[v, 2 * l + 1]) << 16)
        B8[l, v] = int(Bbits[2 * v, l]) | (int(Bbits[2 * v + 1, l]) << 16)
got = run("dp8", A8.reshape(-1), B8.reshape(-1), 8)[:64].reshape(8, 8)      # got[lane n][m]
print("SIMD8  C[lane n][m] == A@B?  max|err| =", float(np.abs(got.T - want).max()), "(ref max %g)" % np.abs(want).max())
# SIMD16 / Xe2 layout: lane = k for A (short8 over m), lane = n for B (int8: k pairs), B has 16 columns
B16c = rng.integers(-4, 5, (16, 16)).astype(np.float32); B16bits, B16f = bf16(B16c)
A16 = np.zeros((16, 8), np.uint16); B16 = np.zeros((16, 8), np.uint32)
for l in range(16):
    for mm in range(8): A16[l, mm] = Abits[mm, l]
    for v in range(8): B16[l, v] = int(B16bits[2 * v, l]) | (int(B16bits[2 * v + 1, l]) << 16)
got = run("dp16", A16.reshape(-1), B16.reshape(-1), 16).reshape(16, 8)
w16 = Af @ B16f
print("SIMD16 C[lane n][m] == A@B?  max|err| =", float(np.abs(got.T - w16).max()), "(ref max %g)" % np.abs(w16).max())
