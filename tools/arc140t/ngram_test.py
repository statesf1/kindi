"""n-gram speculation on the Arc Inkling engine: same tokens as plain greedy decoding, and the speed.

python -m tools.arc140t.ngram_test MODEL.gguf [--ctx 4096] [--n 96] [--k 4]   (stop the service first)
"""
import argparse
import json
import time

from kindi.arc.inkling_ref import REF
from kindi.arc.inkserve import ArcInklingEngine


def plain(eng, ids, n):
    eng.reset()
    eng.prefill(ids[:-1])
    tok = eng.step(ids[-1])
    out = [tok]
    t = time.perf_counter()
    while len(out) < n:
        tok = eng.step(tok)
        out.append(tok)
    return out, time.perf_counter() - t


def spec(eng, ids, n, k):
    eng.reset()
    eng.attach_ngram(k=k)
    eng.prefill(ids[:-1])
    first = eng.ds_prefill([ids[-1]])
    eng.set_history(ids)
    st = {}
    t = time.perf_counter()
    out = list(eng.ds_tokens(first, n, k=k, stats=st))
    return out, time.perf_counter() - t, st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--k", default="4", help="draft lengths, comma-separated")
    a = ap.parse_args()
    eng = ArcInklingEngine(a.model, a.ctx)
    cases = {c["name"]: c["ids"] for c in json.load(open(REF))["cases"]}
    long_ids = cases["long_swa_1060"]
    tests = {"copy (long case twice)": long_ids + long_ids, "chat_code": cases["chat_code"], "multi_turn_sys": cases["multi_turn_sys"]}
    ok = True
    for name, ids, k in [(n, i, int(k)) for n, i in tests.items() for k in a.k.split(",")]:
        want, tp = plain(eng, ids, a.n)
        got, ts, st = spec(eng, ids, a.n, k)
        same = got == want
        ok = ok and same
        print(json.dumps({"test": name, "k": k, "prompt": len(ids), "same_tokens": same, "plain_tok_s": round(len(want) / tp, 1),
                          "spec_tok_s": round(len(got) / ts, 1), "speedup": round(tp / ts, 2) if ts else None,
                          "passes": st["passes"], "drafted": st["drafted"], "accepted": st["accepted"]}), flush=True)
        if not same:
            i = next((i for i, (x, y) in enumerate(zip(got, want)) if x != y), min(len(got), len(want)))
            print("  first difference at", i, got[max(0, i - 2):i + 3], want[max(0, i - 2):i + 3], flush=True)
    print("NGRAM TEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
