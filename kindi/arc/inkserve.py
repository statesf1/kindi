"""Kindi's server on the Intel Arc engine for Inkling 2 Mini (backend "kindi_arc_inkling"): the Inkling backend of
the CUDA / CPU engine (kindi/inkling2_gen.py: the chat template, thinking, tool calls, sampling, prompt reuse) over an
adapter that gives the Arc engine (kindi/arc/inkling.py) the interface of kindi/inkling2.Engine:

  gguf, ctx, pos, maxb, reset(), prefill(ids, pos), step(tok), forward_logits(ids, pos), snapshot(), restore(snap),
  can_park() (False: one conversation on the card).

snapshot() keeps what positions alone do not give back: the short-convolution states of every layer visit and the
sliding-window K / V rings, copied on the card into one spare set (a new snapshot replaces it). The full-attention
K / V caches are positional. No draft head on the Arc yet: requests decode token by token.

Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.
"""
import time

import numpy as np

CAP = 30.0                                     # the head's logit softcap (the engine's argmax applies it too)


class ArcInklingEngine(object):
    def __init__(self, path, ctx, log=print, model=None):
        from ..gguf import GGUF
        from . import inkling as I
        self.I = I
        self.m = model or I.Model(path, ctx=ctx, log=log)
        self.gguf = GGUF(path)
        self.ctx = self.m.ctx
        self.maxb = self.m.TB                  # the spare slots of a sliding-window ring (SWA + TB slots)
        self._snap = None

    @property
    def pos(self):
        return self.m.pos

    @pos.setter
    def pos(self, p):
        self.m.pos = int(p)

    def can_park(self):
        return False

    def reset(self):
        self.m.reset()

    def prefill(self, ids, pos=None, return_gap=False, progress=None):
        """read ids (at pos); progress(n): tokens read so far, after each prompt chunk (the server's /health)"""
        if pos is not None:
            self.m.pos = int(pos)
        if self.m.pos + len(ids) > self.ctx:
            raise AssertionError("prompt exceeds ctx %d" % self.ctx)
        ids, top, gap = list(ids), None, None
        step = self.m.TB if progress else max(1, len(ids))      # whole chunks: the same reads as one call
        for i in range(0, len(ids), step):
            top, gap = self.m.prefill(ids[i:i + step])
            if progress:
                progress(min(i + step, len(ids)))
        return (int(top[-1]), float(gap[-1])) if return_gap else int(top[-1])

    def step(self, tok, return_gap=False):
        if self.m.pos >= self.ctx:
            raise AssertionError("context full (%d)" % self.ctx)
        top, gap = self.m.forward([int(tok)])
        return (int(top[0]), float(gap[0])) if return_gap else int(top[0])

    def forward_logits(self, ids, pos=None):
        """[T, vocab] float32 softcapped logits of ids (read at pos, or the current position)"""
        if pos is not None:
            self.m.pos = int(pos)
        rows = []
        for i in range(0, len(ids), self.I.TMAX):
            _, _, lg = self.m.forward(list(ids[i:i + self.I.TMAX]), logits=True)
            rows.append(lg)
        lg = np.concatenate(rows)
        return (CAP * np.tanh(lg / CAP)).astype(np.float32)

    # ---------------------------------------------------------------- n-gram (prompt lookup) speculation
    # No draft model: a draft is the continuation of the most recent earlier occurrence of the last tokens (the
    # reply often copies the prompt: code edits, quoted files, tool results). One verify pass of 1 + k tokens
    # (the matrix-vector kernels, 2 .. 8 columns) keeps the tokens up to the first one the model would not have
    # chosen: the same tokens as step() one at a time (greedy). The conv states of the rejected tokens are put
    # back (ik_conv_roll); K / V rows past the accepted position are overwritten by the next pass.
    def attach_ngram(self, k=4, nmin=3, nmax=5):
        self.ng = {"k": max(1, min(int(k), self.I.TMAX - 1)), "nmin": int(nmin), "nmax": int(nmax)}
        self._hist, self._idx = [], {}

    def set_history(self, ids):
        """the tokens of the conversation so far (the prompt, last token included): the lookup text"""
        self._hist = list(ids)
        self._idx = {}
        for i in range(len(self._hist) - 1):          # (not the last position: it is the lookup key itself)
            self._index(i)

    def _index(self, i):
        """index the n-grams that END at position i (most recent occurrence wins)"""
        h, n0, n1 = self._hist, self.ng["nmin"], self.ng["nmax"]
        for n in range(n0, n1 + 1):
            if i + 1 >= n:
                self._idx[tuple(h[i + 1 - n:i + 1])] = i

    def _draft(self, kmax):
        h = self._hist
        for n in range(self.ng["nmax"], self.ng["nmin"] - 1, -1):
            if len(h) < n:
                continue
            j = self._idx.get(tuple(h[-n:]))
            if j is not None and j < len(h) - 1:
                return h[j + 1:j + 1 + kmax]
        return []

    def ds_prefill(self, ids, pos=None, progress=None):
        return self.prefill(ids, pos, progress=progress)

    def ds_tokens(self, anchor, max_new, k=3, stats=None, fed=None):
        """greedy generator: yields anchor (the chosen token for self.pos), then each verified token"""
        st = stats if stats is not None else {}
        for key in ("passes", "drafted", "accepted", "draft_s", "verify_s"):
            st.setdefault(key, 0)
        fed = fed if fed is not None else []
        kk = self.ng["k"]
        h = self._hist
        n_out = 1
        anchor = int(anchor)
        yield anchor
        h.append(anchor)
        self._index(len(h) - 2)
        m = self.m
        while n_out < max_new and m.pos < self.ctx:
            room, remain = self.ctx - m.pos, max_new - n_out
            nd = min(kk, room - 1, remain - 1, self.I.TMAX - 1)
            t0 = time.perf_counter()
            dr = self._draft(nd) if nd >= 1 else []
            ins = [anchor] + [int(x) for x in dr]
            t1 = time.perf_counter()
            pos0 = m.pos
            top, _ = m.forward(ins)
            top = [int(x) for x in top]
            acc = 1
            while acc < len(ins) and top[acc - 1] == ins[acc]:
                acc += 1
            if acc < len(ins):                    # a rejected draft: state back to after `acc` tokens
                m.rollback_conv(acc)
                m.pos = pos0 + acc
            st["draft_s"] += t1 - t0
            st["verify_s"] += time.perf_counter() - t1
            if len(ins) > 1:
                st["passes"] += 1
                st["drafted"] += len(ins) - 1
                st["accepted"] += acc - 1
            fed.extend(ins[:acc])
            anchor = top[acc - 1]
            for tk in top[:acc]:
                if n_out >= max_new:
                    return
                n_out += 1
                h.append(tk)
                self._index(len(h) - 2)
                yield tk

    # ---------------------------------------------------------------- the state at the end of a prompt
    def _parts(self):
        m = self.m
        out = []
        for il, (cap, kb, vb) in enumerate(m.kv):
            if cap != m.ctx:                       # a sliding-window ring (the full-attention caches are positional)
                out += [kb, vb]
        for h in m.hist:
            out += list(h)
        return out

    def snapshot(self):
        d = self.m.dev
        parts = self._parts()
        if self._snap is None:
            self._snap = [d.alloc(b.nbytes) for b in parts]
        for dst, src in zip(self._snap, parts):
            d.copy(dst, src, src.nbytes)
        d.sync()
        return ("arc", self.m.pos)

    def restore(self, snap):
        _, pos = snap
        if self._snap is None:
            raise RuntimeError("Inkling (Arc): no state copy to restore")
        d = self.m.dev
        for dst, src in zip(self._parts(), self._snap):
            d.copy(dst, src, src.nbytes)
        d.sync()
        self.m.pos = int(pos)


def backend(man, cfg, log=print):
    """the server backend for an Arc Inkling pack"""
    from ..inkling2_gen import InklingBackend
    eng = ArcInklingEngine(man["model_path"], int(cfg["ctx"]), log)
    log("Inkling 2 Mini on the Intel Arc engine: ctx %d" % eng.ctx)
    return InklingBackend(man, cfg, log=log, engine=eng)
