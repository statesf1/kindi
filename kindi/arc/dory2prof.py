"""Where a Dory 2.0 decode token (or a prompt chunk) goes: every kernel launch is synchronized and timed (so launch + sync overhead is in every
number; read the counts next to the times).

  python3 -m kindi.arc.dory2prof MODEL.gguf golden.npz [--loops 2] [--steps 6] [--prefill]

Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.
"""
import argparse
import time

import numpy as np

from kindi.arc import ze
from kindi.arc.dory2 import Dory2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf"); ap.add_argument("golden")
    ap.add_argument("--loops", type=int, default=2); ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--prefill", action="store_true")
    a = ap.parse_args()
    ids = [int(x) for x in np.load(a.golden)["ids"]]
    e = Dory2(a.gguf, ctx=256, loops=a.loops)
    e.forward(ids[:20], logits=False)
    t0 = time.time()
    for t in ids[20:]:
        e.forward([t], logits="last")
    print("unprofiled decode: %.1f ms/token" % ((time.time() - t0) / (len(ids) - 20) * 1e3), flush=True)
    e.reset()
    acc = {}
    orig = ze.Kernel.append

    def timed(self, cl, groups, local, args):
        self.dev.sync()
        t = time.perf_counter()
        orig(self, cl, groups, local, args)
        self.dev.sync()
        c = acc.setdefault(self.name, [0, 0.0])
        c[0] += 1
        c[1] += time.perf_counter() - t
    if a.prefill:
        ze.Kernel.append = timed
        e.forward(ids, logits="last")
        n = 1
    else:
        e.forward(ids[:20], logits=False)
        ze.Kernel.append = timed
        n = 0
        for t in ids[20:20 + a.steps]:
            e.forward([t], logits="last")
            n += 1
    ze.Kernel.append = orig
    tot = sum(v[1] for v in acc.values())
    print("%s: %d launches, %.1f ms per %s (synchronized)" % ("prefill" if a.prefill else "decode", sum(v[0] for v in acc.values()) // n,
                                                             tot / n * 1e3, "call" if a.prefill else "token"))
    for k, (c, s) in sorted(acc.items(), key=lambda kv: -kv[1][1]):
        print("  %-18s %5d launches/call  %8.2f ms/call  %7.1f us each" % (k, c // n, s / n * 1e3, s / c * 1e6))


if __name__ == "__main__":
    main()
