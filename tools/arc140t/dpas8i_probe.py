"""Random check of the SIMD8 int8 matrix_mad_k32 builtins (i8_u8 and i8_i8) on this GPU against numpy.
Run in WSL2: PYTHONPATH=<source root> python3 tools/arc140t/dpas8i_probe.py"""
import os
import numpy as np
from kindi.arc import ze

dev = ze.Device()
m = dev.build(os.path.join(os.path.dirname(os.path.abspath(__file__)), "dpas8i_probe.cl"))
rng = np.random.default_rng(2)
print("device", dev.name, hex(dev.device_id))
for name, unsigned in (("dp8_us", True), ("dp8_ss", False)):
    A = rng.integers(-128, 128, (8, 32)).astype(np.int8)                          # A[m][k]
    B = (rng.integers(0, 256, (32, 8)).astype(np.uint8) if unsigned else rng.integers(-128, 128, (32, 8)).astype(np.int8))
    Ab = A.view(np.uint8).reshape(8, 8, 4)                                         # [row][lane][byte]
    Bb = B.view(np.uint8).reshape(8, 4, 8)                                         # [v][byte][col]
    Aw = np.zeros((8, 8), np.uint32); Bw = np.zeros((8, 8), np.uint32)             # [lane][v]
    for l in range(8):
        for v in range(8):
            Aw[l, v] = sum(int(Ab[v, l, i]) << (8 * i) for i in range(4))          # row v, K bytes 4l..4l+3
            Bw[l, v] = sum(int(Bb[v, i, l]) << (8 * i) for i in range(4))          # column l, K bytes 4v..4v+3
    a, b, c = dev.to_dev(Aw.reshape(-1)), dev.to_dev(Bw.reshape(-1)), dev.alloc(4 * 64)
    getattr(m, name)((1,), (8,), a, b, c)
    dev.sync()
    got = dev.download(c, np.int32, 64).reshape(8, 8)                              # [lane n][m]
    want = A.astype(np.int64) @ B.astype(np.int64)                                 # [m][n]
    print(name, "max|err| =", int(np.abs(got.T - want).max()), "(ref max %d)" % np.abs(want).max())
