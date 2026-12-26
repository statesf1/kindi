"""Run the Dory 2.0 Arc engine on the golden prompt and compare its logits with the CPU reference on the same GGUF (and the bf16 model).

  python3 -m kindi.arc.dory2run MODEL.gguf golden.npz [--loops 2] [--ctx 256]     (golden.npz: tools-side export of ref_gguf_logits.pt + ref_k2_france.pt)

Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.
"""
import argparse
import sys
import time

import numpy as np

from kindi.arc.dory2 import Dory2


def lsm(x):
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def compare(name, got, want):
    kl = (np.exp(lsm(want)) * (lsm(want) - lsm(got))).sum(-1)
    rel = float(np.abs(got - want).max() / np.abs(want).max())
    print("%s: top1 agree %.3f, mean KL %.5f (max %.5f), max rel logit err %.4f" % (
        name, float((got.argmax(-1) == want.argmax(-1)).mean()), kl.mean(), kl.max(), rel), flush=True)
    return kl.mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf"); ap.add_argument("golden")
    ap.add_argument("--loops", type=int, default=2); ap.add_argument("--ctx", type=int, default=256)
    ap.add_argument("--no-decode", action="store_true"); ap.add_argument("--generate", type=int, default=0)
    a = ap.parse_args()
    G = np.load(a.golden)
    ids = [int(x) for x in G["ids"]]
    e = Dory2(a.gguf, ctx=a.ctx, loops=a.loops)
    ref = G["gguf_k%d" % a.loops]
    t0 = time.time()
    lg = e.forward(ids)
    print("prefill %d tokens: %.2f s" % (len(ids), time.time() - t0), flush=True)
    bad = compare("engine vs CPU-ref(GGUF), K=%d" % a.loops, lg, ref)
    if a.loops == 2:
        compare("engine vs bf16 golden, K=2", lg, G["bf16_k2"])
    if not a.no_decode:
        e.reset()
        sp = 20
        parts = [e.forward(ids[:sp])]
        t0 = time.time()
        for t in range(sp, len(ids)):
            parts.append(e.forward(ids[t:t + 1]))
        print("decode: %.1f ms/token" % ((time.time() - t0) / (len(ids) - sp) * 1e3), flush=True)
        compare("split prefill + 1-token decode vs full prefill", np.concatenate(parts), lg)
    if a.generate:
        e.reset()
        lgt = e.forward(ids)[-1]
        new = []
        t0 = time.time()
        for _ in range(a.generate):
            nx = int(lgt.argmax())
            new.append(nx)
            if nx == 11:
                break
            lgt = e.forward([nx])[-1]
        print("generated ids (greedy, K=%d, %.0f ms/token): %s" % (a.loops, (time.time() - t0) / len(new) * 1e3, new), flush=True)
    return 0 if bad < 0.05 else 1


if __name__ == "__main__":
    sys.exit(main())
