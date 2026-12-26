"""Check a Dory 2.0 GGUF (tools/dory2_quant.py) against the bf16 model: header/tensor sanity, then logits drift and greedy text.

  python -I tools/dory2_gguf_check.py MODEL.gguf HF_DIR [--golden HF_DIR/ref_k2_france.pt]
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import torch.nn.functional as F
from kindi.arc.dory2_load import Dory2Gguf
import dory2_ref


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf"); ap.add_argument("hf"); ap.add_argument("--golden")
    ap.add_argument("--loops", type=int, nargs="+", default=[2, 4])
    a = ap.parse_args()
    g = Dory2Gguf(a.gguf)
    print("header: %d sublayers, pattern %s..., loops %d, M=%d, Hv/Hk=%d/%d, Dk/Dv=%d/%d, %d tensors" % (
        g.n_layer, g.pattern[:12], g.loops, g.M, g.HV, g.HK, g.DK, g.DV, len(g.t)))
    types = {}
    for n, (ne, ty, _) in g.t.items():
        types[ty] = types.get(ty, 0) + 1
    print("tensor types:", types)
    t0 = time.time()
    M = dory2_ref.Dory2(W=g.hf_weights(torch.bfloat16), cfg=g.hf_config())
    print("dequantized in %.0fs" % (time.time() - t0), flush=True)
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(os.path.join(a.hf, "tokenizer_compat.json"))
    with torch.no_grad():
        if a.golden:
            gold = torch.load(a.golden)
            lg = M.forward(gold["ids"], gold["loops"])
            ref = gold["logits"]
            kl = F.kl_div(F.log_softmax(lg, -1), F.log_softmax(ref, -1), log_target=True, reduction="none").sum(-1)
            top1 = (lg.argmax(-1) == ref.argmax(-1)).float().mean()
            cos = F.cosine_similarity(lg, ref, dim=-1).mean()
            print("vs bf16 golden (K=%d, %d tokens): top1 agree %.3f, mean KL(ref||q) %.4f (max %.4f), logit cosine %.5f" % (
                gold["loops"], len(gold["ids"]), top1, kl.mean(), kl.max(), cos))
        for K in a.loops:
            for prompt in ("What is 17*23? Answer briefly.", "What is the capital of France? Answer in one sentence."):
                text = dory2_ref.render(a.hf, prompt, False)
                ids = tk.encode(text, add_special_tokens=False).ids
                new = []
                for _ in range(14):
                    nx = int(M.forward(ids + new, K)[-1].argmax()); new.append(nx)
                    if nx == M.cfg["eos_token_id"]:
                        break
                print("K=%d %r -> %r" % (K, prompt, tk.decode(new, skip_special_tokens=False)), flush=True)


if __name__ == "__main__":
    main()
