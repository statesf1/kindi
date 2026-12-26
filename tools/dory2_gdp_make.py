"""Inputs and float32 references for kindi/arc/dory2test.py (the Arc GDP kernels), from the real Dory 2.0 weights.

  python -I tools/dory2_gdp_make.py HF_DIR OUT_DIR       (no card; torch)   then, in WSL:  python3 -m kindi.arc.dory2test --data OUT_DIR
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, torch.nn.functional as F
import dory2_ref

hf, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
M = dory2_ref.Dory2(hf)
c = M.cfg
gold = torch.load(os.path.join(hf, "ref_k2_france.pt"))
ids = gold["ids"]
T = len(ids)
emb = F.embedding(torch.tensor(ids), M.w("model.embed_tokens.weight")).float()
gdp_layers = [i for i, t in enumerate(c["layer_types"]) if t == "linear_attention"]
use = [gdp_layers[0], [i for i in gdp_layers if i >= 14][0], gdp_layers[-1]]
meta = {"layers": use, "T": T, "split": 20, "M": M.m, "NK": M.hk, "NV": M.hv, "DK": M.dk, "DV": M.dv, "eps": c["rms_norm_eps"]}
with torch.no_grad():
    for li in use:
        p = "model.layers.%d." % li
        y = dory2_ref.rms(emb, M.w(p + "norm.weight"), M.eps)
        mp = p + "mixer."
        proj = lambda n: dory2_ref.lin(y, M.w(mp + n))
        m = M.m
        v, k, q, z, a, b = (proj(n) for n in ("v_proj.weight", "k_proj.weight", "q_proj.weight", "z_proj.weight", "a_proj.weight", "b_proj.weight"))
        P = torch.cat([v, k, q, z, a, b], 1)                   # v_0..| k_0..| q | z | a | b_0..
        want, S, cs = M.gdp_pre(mp, y, ret_state=True)
        np.savez(os.path.join(out, "l%d.npz" % li), P=P.numpy(), cw=M.w(mp + "conv1d.weight").float().reshape(P.shape[1] - 3072 - 96 - m * 96, 4).numpy(),
                 ssm_a=(-torch.exp(M.w(mp + "A_log").float())).numpy(), dtb=M.w(mp + "dt_bias").float().numpy(),
                 nw=M.w(mp + "norm.weight").float().numpy(), want=want.numpy(), S=S.numpy(), cs=cs.numpy())
        print("layer", li, "P", tuple(P.shape), "want", tuple(want.shape), flush=True)
json.dump(meta, open(os.path.join(out, "meta.json"), "w"))
