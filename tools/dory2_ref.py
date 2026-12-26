"""Dory 2.0 (4B) CPU reference forward pass in torch, fp32 activations, bf16 weights upcast per matmul.

Written from docs/dev/DORY2-SPEC.md (HF config + llama.cpp nemotron-academia + vLLM dory2). Slow and obviously-correct: no KV cache, the GDP
recurrence is a plain per-token loop. Purpose: ground truth to validate the Arc engine against (per-sublayer dumps with --dump).

  python -I tools/dory2_ref.py MODEL_DIR --prompt "..." [--loops 2] [--max-new 40] [--no-think] [--raw] [--dump out.pt]
"""
import argparse, json, math, os, re, sys, time
import torch
import torch.nn.functional as F
from safetensors import safe_open


def rms(x, w, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w.float()


def lin(x, w, b=None):
    return F.linear(x, w.float(), None if b is None else b.float())


def l2n(x, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).sum(-1, keepdim=True) + eps)


class Dory2:
    def __init__(self, d=None, W=None, cfg=None):
        """d: HF directory (bf16 safetensors), or W {HF name: tensor} + cfg (e.g. kindi.arc.dory2_load.Dory2Gguf.hf_weights/hf_config)"""
        self.d = d
        c = self.cfg = cfg if cfg is not None else json.load(open(os.path.join(d, "config.json")))
        self.eps = c["rms_norm_eps"]
        self.W = W if W is not None else {}
        for f in sorted(os.listdir(d)) if W is None else []:
            if f.endswith(".safetensors"):
                with safe_open(os.path.join(d, f), "pt") as s:
                    for k in s.keys():
                        self.W[k] = s.get_tensor(k)
        self.types = c["layer_types"]
        self.ni, self.nr, self.no = c["n_input_layers"], c["n_recurrent_layers"], c["n_output_layers"]
        self.cond = c["loop_conditioning_hidden_size"]
        self.maxl = c["loop_conditioning_max_loops"]
        self.m = c["linear_num_householder"]
        self.hv, self.dv = c["linear_num_value_heads"], c["linear_value_head_dim"]
        self.hk, self.dk = c["linear_num_key_heads"], c["linear_key_head_dim"]
        self.dump = None

    def w(self, name):
        return self.W[name]

    def cond_vec(self, prog, bud):
        half = self.cond // 2
        fr = torch.exp(-math.log(100.0) * torch.arange(half, dtype=torch.float32) / half)
        def e(v):
            a = v * fr * 100.0
            return torch.cat([torch.cos(a), torch.sin(a)])
        ks = sorted(k for k in self.W if k.startswith("model.loop_conditioner.mlp.") and k.endswith(".weight"))
        x = torch.cat([e(prog), e(bud)])
        x = lin(x, self.W[ks[0]], self.W[ks[0][:-6] + "bias"])
        x = F.silu(x)
        return lin(x, self.W[ks[1]], self.W[ks[1][:-6] + "bias"])

    # ---- mixers ----
    def mlp(self, p, y):
        return lin(F.relu(lin(y, self.w(p + "up_proj.weight"))).pow(2), self.w(p + "down_proj.weight"))

    def attn(self, p, y):
        c = self.cfg
        T = y.shape[0]; H, KV, D = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        q = lin(y, self.w(p + "q_proj.weight")).view(T, H, D).transpose(0, 1)
        k = lin(y, self.w(p + "k_proj.weight")).view(T, KV, D).transpose(0, 1)
        v = lin(y, self.w(p + "v_proj.weight")).view(T, KV, D).transpose(0, 1)
        k = k.repeat_interleave(H // KV, 0); v = v.repeat_interleave(H // KV, 0)   # NoPE
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return lin(o.transpose(0, 1).reshape(T, H * D), self.w(p + "o_proj.weight"))

    def gdp(self, p, y):
        return lin(self.gdp_pre(p, y), self.w(p + "out_proj.weight"))

    def gdp_pre(self, p, y, S0=None, cs0=None, ret_state=False):
        T = y.shape[0]; m, hv, dv, hk, dk = self.m, self.hv, self.dv, self.hk, self.dk
        kd, vd = hk * dk, hv * dv
        q = lin(y, self.w(p + "q_proj.weight"))
        k = lin(y, self.w(p + "k_proj.weight"))
        v = lin(y, self.w(p + "v_proj.weight"))
        z = lin(y, self.w(p + "z_proj.weight"))
        a = lin(y, self.w(p + "a_proj.weight"))
        b = lin(y, self.w(p + "b_proj.weight"))
        x = torch.cat([v, k, q], -1)                                  # [T, m*vd + (m+1)*kd], order v_0..,k_0..,q
        cw = self.w(p + "conv1d.weight").float().reshape(x.shape[1], -1)   # [C, 4]
        K = cw.shape[1]
        xp = F.pad(x.t(), (K - 1, 0)) if cs0 is None else torch.cat([cs0.t(), x.t()], 1)   # [C, T+K-1]; cs0 [K-1, C] = kept inputs, oldest first
        conv = F.silu(F.conv1d(xp.unsqueeze(0), cw.unsqueeze(1), groups=x.shape[1])[0].t())
        vv = conv[:, : m * vd].view(T, m, hv, dv)
        kk = l2n(conv[:, m * vd : m * vd + m * kd].view(T, m, hk, dk))
        qq = l2n(conv[:, m * vd + m * kd :].view(T, hk, dk)) * dk ** -0.5
        g = -torch.exp(self.w(p + "A_log").float()) * F.softplus(a + self.w(p + "dt_bias").float())   # [T, hv]
        beta = torch.sigmoid(b).view(T, m, hv)
        grp = hv // hk
        S = torch.zeros(hv, dk, dv) if S0 is None else S0.clone()
        out = torch.empty(T, hv, dv)
        for t in range(T):
            S = S * torch.exp(g[t]).view(hv, 1, 1)                     # decay once, on the first sub-step
            for i in range(m):
                ki = kk[t, i].repeat_interleave(grp, 0)                # [hv, dk]  grouped: head h -> key group h // grp
                mem = torch.einsum("hkv,hk->hv", S, ki)
                S = S + torch.einsum("hk,hv->hkv", ki, (vv[t, i] - mem) * beta[t, i].unsqueeze(-1))
            out[t] = torch.einsum("hkv,hk->hv", S, qq[t].repeat_interleave(grp, 0))   # query reads after the LAST step
        o = out.reshape(T, vd) * F.silu(z)
        o = o.view(T, hk, vd // hk)
        o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + self.eps)
        o = o.reshape(T, vd) * self.w(p + "norm.weight").float()
        if ret_state:
            return o, S, x[-(K - 1):] if x.shape[0] >= K - 1 else torch.cat([cs0, x], 0)[-(K - 1):]
        return o

    def sublayer(self, i, x, c):
        p = f"model.layers.{i}."
        y = rms(x, self.w(p + "norm.weight"), self.eps)
        gate = None
        if c is not None:
            cp = p + "loop_conditioning."
            y = y * (1 + lin(c, self.w(cp + "gamma_head.weight"), self.w(cp + "gamma_head.bias"))) \
                + lin(c, self.w(cp + "beta_head.weight"), self.w(cp + "beta_head.bias"))
            gate = 1 + lin(c, self.w(cp + "gate_head.weight"), self.w(cp + "gate_head.bias"))
            ag = lin(c, self.w(cp + "adapter_gate.weight"), self.w(cp + "adapter_gate.bias"))
            y = y + lin(lin(y, self.w(cp + "down_proj.weight")) * ag, self.w(cp + "up_proj.weight"))
        t = self.types[i]
        mp = p + "mixer."
        y = self.mlp(mp, y) if t == "mlp" else self.attn(mp, y) if t == "full_attention" else self.gdp(mp, y)
        if gate is not None:
            y = y * gate
        x = x + y
        if self.dump is not None:
            self.dump.append((i, x.clone()))
        return x

    def forward(self, ids, loops=2):
        K = loops
        x = F.embedding(torch.tensor(ids), self.w("model.embed_tokens.weight")).float()
        for i in range(self.ni):
            x = self.sublayer(i, x, None)
        h_in = state = x
        alpha = F.softplus(self.w("model.state_update.base_alpha_raw").float())
        bud = min(K, self.maxl) / self.maxl
        L = "model.loop_seam."
        cs = [self.cond_vec((k + 1) / K, bud) for k in range(K)]
        for k in range(K):
            c = cs[k]
            loop_in = state + h_in
            cur = loop_in
            if k > 0:
                cur = rms(cur, self.w(L + "entry_norm.weight"), self.eps) \
                    * (1 + lin(c, self.w(L + "entry_gamma.weight"), self.w(L + "entry_gamma.bias"))) \
                    + lin(c, self.w(L + "entry_beta.weight"), self.w(L + "entry_beta.bias"))
                if self.cfg.get("loop_input_mixing"):
                    cur = cur + h_in * lin(c, self.w(L + "input_mix.weight"), self.w(L + "input_mix.bias"))
            for i in range(self.ni, self.ni + self.nr):
                cur = self.sublayer(i, cur, c)
            beta = torch.sigmoid(lin(loop_in, self.w("model.state_update.proj.weight"), self.w("model.state_update.proj.bias"))) * alpha
            new_state = state + beta * (cur - state)
            gate = lin(c, self.w(L + "exit_gate.weight"), self.w(L + "exit_gate.bias")) + (1.0 if k == 0 else 0.0)
            state = state + (new_state - state) * gate
        x = state
        for i in range(self.ni + self.nr, self.ni + self.nr + self.no):
            x = self.sublayer(i, x, cs[-1])
        x = rms(x, self.w("model.norm_f.weight"), self.eps)
        return lin(x, self.w("lm_head.weight"))


def render(d, prompt, think):
    import jinja2
    tpl = open(os.path.join(d, "chat_template.jinja"), encoding="utf-8").read()
    env = jinja2.Environment(loader=jinja2.BaseLoader())
    env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(ValueError(m))
    cfg = json.load(open(os.path.join(d, "tokenizer_config.json")))
    tok = lambda v: v["content"] if isinstance(v, dict) else v
    return env.from_string(tpl).render(messages=[{"role": "user", "content": prompt}], add_generation_prompt=True,
                                       enable_thinking=think, bos_token=tok(cfg.get("bos_token", "")), eos_token=tok(cfg.get("eos_token", "")),
                                       tools=[])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir"); ap.add_argument("--prompt", default="What is 17*23? Answer briefly.")
    ap.add_argument("--loops", type=int, default=2); ap.add_argument("--max-new", type=int, default=24)
    ap.add_argument("--no-think", action="store_true"); ap.add_argument("--raw", action="store_true")
    ap.add_argument("--dump"); a = ap.parse_args()
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(os.path.join(a.model_dir, "tokenizer_compat.json" if os.path.exists(os.path.join(a.model_dir, "tokenizer_compat.json")) else "tokenizer.json"))
    text = a.prompt if a.raw else render(a.model_dir, a.prompt, not a.no_think)
    print(repr(text))
    ids = tk.encode(text, add_special_tokens=False).ids
    t0 = time.time(); M = Dory2(a.model_dir); print(f"loaded {time.time()-t0:.0f}s, {len(ids)} prompt tokens", flush=True)
    eos = M.cfg["eos_token_id"]
    if a.dump:
        M.dump = []
    with torch.no_grad():
        for n in range(a.max_new):
            t0 = time.time(); lg = M.forward(ids, a.loops)
            if a.dump and n == 0:
                torch.save({"ids": ids, "loops": a.loops, "logits": lg, "sub": M.dump}, a.dump); M.dump = None
            nx = int(lg[-1].argmax()); ids.append(nx)
            print(f"[{time.time()-t0:.1f}s] {nx} {tk.decode([nx], skip_special_tokens=False)!r}", flush=True)
            if nx == eos:
                break
    print("\n" + tk.decode(ids, skip_special_tokens=False))


if __name__ == "__main__":
    main()
