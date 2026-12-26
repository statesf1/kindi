"""Speed of the Dory 2.0 Arc engine: prompt tokens/s at several lengths and decode ms/token at each loop count.
  python3 -m kindi.arc.dory2bench MODEL.gguf golden.npz [--loops 1 2 4] [--prompt 64 256 1024] [--ctx 1280]
Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE."""
import argparse
import time

import numpy as np

from kindi.arc.dory2 import Dory2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf"); ap.add_argument("golden")
    ap.add_argument("--loops", type=int, nargs="+", default=[1, 2, 4]); ap.add_argument("--prompt", type=int, nargs="+", default=[64, 256, 1024])
    ap.add_argument("--ctx", type=int, default=1280); ap.add_argument("--steps", type=int, default=16)
    a = ap.parse_args()
    base = [int(x) for x in np.load(a.golden)["ids"]]
    e = Dory2(a.gguf, ctx=a.ctx, loops=a.loops[0], log=lambda *_: None)
    for K in a.loops:
        e.reset(K)
        e.forward(base, logits="last")                       # warm up (kernel build, graph recording)
        e.forward(base[:1], logits="last")
        for n in a.prompt:
            ids = (base * (n // len(base) + 1))[:n]
            e.reset()
            t = time.time()
            e.forward(ids, logits="last")
            dt = time.time() - t
            print("K=%d prompt %5d tokens: %6.2f s = %7.1f tokens/s" % (K, n, dt, n / dt), flush=True)
        e.reset()
        e.forward(base, logits="last")
        t = time.time()
        for i in range(a.steps):
            lg = e.forward([int(base[i % len(base)])], logits="last")
        dt = (time.time() - t) / a.steps
        print("K=%d decode: %.1f ms/token = %.1f tokens/s" % (K, dt * 1e3, 1 / dt), flush=True)


if __name__ == "__main__":
    main()
