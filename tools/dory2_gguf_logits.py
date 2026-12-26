"""Logits of the CPU reference on a dequantized Dory 2.0 GGUF, for the golden prompt, at several loop counts -> OUT.pt
(the target the Arc engine must reproduce up to its int8 activations; the bf16 golden is the quality reference).

  python -I tools/dory2_gguf_logits.py MODEL.gguf HF_DIR OUT.pt [--loops 1 2 4]
"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from kindi.arc.dory2_load import Dory2Gguf
import dory2_ref

ap = argparse.ArgumentParser()
ap.add_argument("gguf"); ap.add_argument("hf"); ap.add_argument("out"); ap.add_argument("--loops", type=int, nargs="+", default=[1, 2, 4])
a = ap.parse_args()
g = Dory2Gguf(a.gguf)
M = dory2_ref.Dory2(W=g.hf_weights(torch.bfloat16), cfg=g.hf_config())
ids = torch.load(os.path.join(a.hf, "ref_k2_france.pt"))["ids"]
out = {"ids": ids}
with torch.no_grad():
    for K in a.loops:
        out["logits_k%d" % K] = M.forward(ids, K)
        print("K", K, "done", flush=True)
torch.save(out, a.out)
