"""Inkling on the Arc 140T: where does the prompt-chunk path (T > TMAX: gemmb / gathered expert GEMMs / ik_attn_pf) first differ
from the decode path (matrix-vector kernels)? Runs both over the same ids on the loaded model and prints, per visit (layer
pass), the largest relative difference of the rows entering it.

  PYTHONPATH=SRC KINDI_ARC_MEM_MB=19000 python ik_pfdiff.py MODEL.gguf [T1,T2,...]
"""
import json
import sys

import numpy as np

from kindi.arc import inkling as I
from kindi.arc.inkling_ref import REF

path = sys.argv[1]
m = I.Model(path, ctx=4096)
base = json.load(open(REF))["cases"][1]["ids"]
Ts = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [33]
for n in Ts:
    ids = (base * (n // len(base) + 1))[:n]
    dec = m.taps(ids)                               # decode kernels, chunks of TMAX
    NV = dec.shape[0]
    T = len(ids)
    m.reset()
    buf = m.dev.alloc(4 * NV * T * I.D)
    g = m.record(T, taps=buf)                       # T > TMAX: the prompt-chunk path
    m.dev.upload(m.prm, np.asarray([m.pos] + list(ids), np.int32))
    g.run()
    pf = m.dev.download(buf, np.float32, NV * T * I.D).reshape(NV, T, I.D)
    m.dev.free(buf)
    print("=== T=%d visits %d" % (T, NV), flush=True)
    for v in range(1, 4):
        a, b = dec[v], pf[v]
        row = np.abs(a - b).max(axis=1) / (np.abs(a).max(axis=1) + 1e-30)
        print("visit %d per-row rel_err: %s" % (v, " ".join("%.2g" % x for x in row)), flush=True)
