"""Dory 2.0: HF safetensors -> GGUF (arch "dory2", llama.cpp nemotron-academia tensor names) with Q4_K / Q6_K weights.

Q4_K/Q6_K use the exact block layouts of kindi/arc/kquant.py (the Arc kernels' format); tensors that are not big matrices stay F32.
Self-contained GGUF writer (no gguf-py needed).

  python -I tools/dory2_quant.py HF_DIR OUT.gguf [--profile q4km|q6k] [--cond f32|hot|q6k] [--limit-tensors N]
  python -I tools/dory2_quant.py --selftest
"""
import argparse, json, os, re, struct, sys, time
import numpy as np
import torch
from safetensors import safe_open

F32, Q4_K, Q6_K = 0, 12, 14
BLOCK = {Q4_K: 144, Q6_K: 210}


# ---------------------------------------------------------------- quantizers (torch, vectorized)
def _q4k_subblocks(x):
    """x [N,32] -> (scale [N], min_ [N] (>=0, value = scale*q - min_), codes [N,32] int) by the ggml make_qkx2_quants search"""
    nmax = 15
    mn = x.min(1).values.clamp(max=0.0)
    mx = x.max(1).values
    av = x.pow(2).mean(1).sqrt()
    w = av[:, None] + x.abs()
    rng = (mx - mn)
    flat = rng <= 0
    rng_s = torch.where(flat, torch.ones_like(rng), rng)
    best_err = torch.full_like(mn, float("inf"))
    best_s = torch.zeros_like(mn); best_m = torch.zeros_like(mn)
    sw = w.sum(1); sx = (w * x).sum(1)
    for step in range(21):
        iscale = (-1.0 + 0.1 * step + nmax) / rng_s
        L = ((x - mn[:, None]) * iscale[:, None]).round().clamp(0, nmax)
        sl = (w * L).sum(1); sl2 = (w * L * L).sum(1); sxl = (w * L * x).sum(1)
        D = sw * sl2 - sl * sl
        ok = D > 0
        Ds = torch.where(ok, D, torch.ones_like(D))
        s = (sw * sxl - sx * sl) / Ds
        m = (sl2 * sx - sl * sxl) / Ds
        neg = m > 0                     # min must be <= 0: refit scale with min = 0
        m = torch.where(neg, torch.zeros_like(m), m)
        s = torch.where(neg, sxl / sl2.clamp(min=1e-30), s)
        err = (w * (s[:, None] * L + m[:, None] - x).pow(2)).sum(1)
        better = ok & (err < best_err) & (s > 0)
        best_err = torch.where(better, err, best_err)
        best_s = torch.where(better, s, best_s); best_m = torch.where(better, m, best_m)
    # flat sub-blocks (all equal): scale 0, min = -value if value < 0 (value>=0 ones: min 0 and code 0 -> value lost; handled by min clamp)
    best_s = torch.where(flat, torch.zeros_like(best_s), best_s)
    best_m = torch.where(flat, mn, best_m)
    return best_s, -best_m


def quant_q4k(w):
    """w float32 [rows, K] (K % 256 == 0) -> uint8 [rows * K/256 * 144]"""
    rows, K = w.shape
    nb = K // 256
    x = w.reshape(rows * nb, 8, 32)
    n = x.shape[0]
    s, m = _q4k_subblocks(x.reshape(n * 8, 32))
    s, m = s.reshape(n, 8), m.reshape(n, 8)
    d = s.max(1).values / 63.0
    dm = m.max(1).values / 63.0
    sc = (s / torch.where(d > 0, d, torch.ones_like(d))[:, None]).round().clamp(0, 63)
    mn = (m / torch.where(dm > 0, dm, torch.ones_like(dm))[:, None]).round().clamp(0, 63)
    d16, dm16 = d.half().float(), dm.half().float()          # the stored precision
    scale = d16[:, None] * sc
    off = dm16[:, None] * mn
    ssafe = torch.where(scale > 0, scale, torch.ones_like(scale))
    codes = ((x + off[:, :, None]) / ssafe[:, :, None]).round().clamp(0, 15)
    codes = torch.where(scale[:, :, None] > 0, codes, torch.zeros_like(codes)).to(torch.uint8)
    out = torch.zeros(n, 144, dtype=torch.uint8)
    out[:, 0:2] = d.half().contiguous().view(torch.uint8).reshape(n, 2)
    out[:, 2:4] = dm.half().contiguous().view(torch.uint8).reshape(n, 2)
    sc, mn = sc.to(torch.uint8), mn.to(torch.uint8)
    q = torch.zeros(n, 12, dtype=torch.uint8)
    q[:, 0:4] = sc[:, 0:4] | ((sc[:, 4:8] >> 4) << 6)
    q[:, 4:8] = mn[:, 0:4] | ((mn[:, 4:8] >> 4) << 6)
    q[:, 8:12] = (sc[:, 4:8] & 15) | ((mn[:, 4:8] & 15) << 4)
    out[:, 4:16] = q
    c = codes.reshape(n, 4, 2, 32)
    out[:, 16:] = (c[:, :, 0] | (c[:, :, 1] << 4)).reshape(n, 128)
    return out.reshape(-1).numpy()


def quant_q6k(w):
    """w float32 [rows, K] -> uint8 [rows * K/256 * 210]"""
    rows, K = w.shape
    nb = K // 256
    x = w.reshape(rows * nb, 16, 16)
    n = x.shape[0]
    idx = x.abs().argmax(2, keepdim=True)
    smax = x.gather(2, idx)[:, :, 0]                       # signed value of the largest magnitude
    s = smax / -32.0                                       # sub-block scale (signed)
    amax = s.abs().max(1).values
    d = amax / 127.0
    dsafe = torch.where(d > 0, d, torch.ones_like(d))
    sc = (s / dsafe[:, None]).round().clamp(-128, 127)
    d16 = d.half().float()
    scale = d16[:, None] * sc
    ssafe = torch.where(scale != 0, scale, torch.ones_like(scale))
    codes = (x / ssafe[:, :, None]).round().clamp(-32, 31) + 32
    codes = torch.where(scale[:, :, None] != 0, codes, torch.full_like(codes, 32)).to(torch.uint8).reshape(n, 256)
    out = torch.zeros(n, 210, dtype=torch.uint8)
    c = codes.reshape(n, 2, 4, 32)                          # [n, half, p, l]
    ql = torch.zeros(n, 2, 2, 32, dtype=torch.uint8)        # [n, half, p&1, l] -> bytes 64n + 32(p&1) + l
    qh = torch.zeros(n, 2, 32, dtype=torch.uint8)
    for p in range(4):
        ql[:, :, p & 1] |= (c[:, :, p] & 15) << (4 * (p >> 1))
        qh |= (c[:, :, p] >> 4) << (2 * p)
    out[:, :128] = ql.reshape(n, 128)
    out[:, 128:192] = qh.reshape(n, 64)
    out[:, 192:208] = sc.to(torch.int8).view(torch.uint8)
    out[:, 208:210] = d.half().contiguous().view(torch.uint8).reshape(n, 2)
    return out.reshape(-1).numpy()


def quantize(ty, w, chunk_rows=2048):
    parts = []
    f = quant_q4k if ty == Q4_K else quant_q6k
    for r in range(0, w.shape[0], chunk_rows):
        parts.append(f(w[r:r + chunk_rows].float().contiguous()))
    return np.concatenate(parts)


# ---------------------------------------------------------------- GGUF writer
U32, I32, F32T, BOOL, STR, ARR, U64 = 4, 5, 6, 7, 8, 9, 10


def _s(b):
    b = b.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _kv(key, val):
    out = _s(key)
    if isinstance(val, bool):
        return out + struct.pack("<IB", BOOL, val)
    if isinstance(val, int):
        return out + (struct.pack("<II", U32, val) if 0 <= val < 2 ** 32 else struct.pack("<Iq", 11, val))
    if isinstance(val, float):
        return out + struct.pack("<If", F32T, val)
    if isinstance(val, str):
        return out + struct.pack("<I", STR) + _s(val)
    if isinstance(val, list):
        if val and isinstance(val[0], str):
            return out + struct.pack("<IIQ", ARR, STR, len(val)) + b"".join(_s(v) for v in val)
        if val and isinstance(val[0], float):
            return out + struct.pack("<IIQ", ARR, F32T, len(val)) + struct.pack("<%df" % len(val), *val)
        return out + struct.pack("<IIQ", ARR, I32, len(val)) + struct.pack("<%di" % len(val), *val)
    raise TypeError(key)


def write_gguf(path, kv, tensors, align=32):
    """tensors: [(name, ne (fastest first), type, bytes-like or callable returning it)]"""
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv)) + b"".join(_kv(k, v) for k, v in kv.items())
    infos, off = b"", 0
    for name, ne, ty, data in tensors:
        n = int(np.prod(ne))
        size = n * 4 if ty == F32 else n // 256 * BLOCK[ty]
        infos += _s(name) + struct.pack("<I", len(ne)) + b"".join(struct.pack("<Q", e) for e in ne) + struct.pack("<IQ", ty, off)
        off += (size + align - 1) // align * align
    with open(path, "wb") as f:
        f.write(head + infos)
        f.write(b"\0" * (-f.tell() % align))
        for name, ne, ty, data in tensors:
            b = data() if callable(data) else data
            f.write(memoryview(b))
            f.write(b"\0" * (-f.tell() % align))


# ---------------------------------------------------------------- HF -> GGUF naming
GLOBAL = {
    "model.embed_tokens.weight": "token_embd.weight", "lm_head.weight": "output.weight", "model.norm_f.weight": "output_norm.weight",
    "model.loop_conditioner.mlp.0": "loop_cond_up", "model.loop_conditioner.mlp.2": "loop_cond_down",
    "model.loop_seam.entry_norm": "loop_entry_norm", "model.loop_seam.entry_gamma": "loop_entry_gamma",
    "model.loop_seam.entry_beta": "loop_entry_beta", "model.loop_seam.exit_gate": "loop_exit_gate",
    "model.loop_seam.input_mix": "loop_input_mix", "model.state_update.proj": "state_update",
    "model.state_update.base_alpha_raw": "state_alpha.weight",
}
LAYER = {  # per-layer suffix -> gguf suffix; q/k/v/o/z map by the layer type below
    "norm.weight": "attn_norm.weight",
    "loop_conditioning.gamma_head": "loop_gamma", "loop_conditioning.beta_head": "loop_beta", "loop_conditioning.gate_head": "loop_gate",
    "loop_conditioning.adapter_gate": "loop_adapter_gate", "loop_conditioning.up_proj": "loop_adapter_up",
    "loop_conditioning.down_proj": "loop_adapter_down",
    "mixer.up_proj": "ffn_up", "mixer.down_proj": "ffn_down", "mixer.q_proj": "attn_q", "mixer.k_proj": "attn_k", "mixer.v_proj": "attn_v",
    "mixer.o_proj": "attn_output", "mixer.z_proj": "attn_gate", "mixer.a_proj": "ssm_alpha", "mixer.b_proj": "ssm_beta",
    "mixer.out_proj": "ssm_out", "mixer.conv1d": "ssm_conv1d", "mixer.norm.weight": "ssm_norm.weight",
}
BIG_Q6 = ("ffn_down", "ssm_out", "attn_output", "output")   # Q6_K in the q4km profile; the rest of the big matrices are Q4_K


def gguf_name(k):
    """HF tensor name (with .weight/.bias or bare for A_log/dt_bias) -> gguf name"""
    if k in GLOBAL:
        return GLOBAL[k]
    base = k.rsplit(".", 1)
    if len(base) == 2 and base[1] in ("weight", "bias") and base[0] in GLOBAL:
        return GLOBAL[base[0]] + "." + base[1]
    m = re.match(r"model\.layers\.(\d+)\.(.*)$", k)
    if not m:
        raise KeyError(k)
    i, rest = m.group(1), m.group(2)
    if rest == "mixer.A_log":
        return "blk.%s.ssm_a" % i
    if rest == "mixer.dt_bias":
        return "blk.%s.ssm_dt.bias" % i
    if rest in LAYER:
        return "blk.%s.%s" % (i, LAYER[rest])
    stem, kind = rest.rsplit(".", 1)
    return "blk.%s.%s.%s" % (i, LAYER[stem], kind)


def plan(name, shape, profile, cond):
    """tensor type for gguf tensor `name` of numpy shape `shape`"""
    if len(shape) != 2:
        return F32
    stem = re.sub(r"^blk\.\d+\.", "", name).rsplit(".", 1)[0]
    if shape[1] % 256:
        return F32
    if stem.startswith("loop_") or stem.startswith("state_"):
        if cond == "hot" and stem in ("loop_adapter_up", "loop_adapter_down", "state_update"):
            return Q6_K        # the products every token reads (adapters 6.3 MB per sublayer, state_update 38 MB): the rest is host-side tables
        return Q6_K if cond == "q6k" and stem not in ("loop_cond_up", "loop_cond_down") else F32
    if stem in ("ssm_alpha", "ssm_beta", "ssm_conv1d"):
        return F32
    if profile == "q6k":
        return Q6_K
    return Q6_K if stem in BIG_Q6 else Q4_K


def tokenizer_kv(d):
    tj = json.load(open(os.path.join(d, "tokenizer.json"), encoding="utf-8"))
    cfg = json.load(open(os.path.join(d, "tokenizer_config.json"), encoding="utf-8"))
    vocab = tj["model"]["vocab"]
    n = max(vocab.values()) + 1
    toks = [""] * n
    for t, i in vocab.items():
        toks[i] = t
    ttype = [1] * n
    for a in tj["added_tokens"]:
        toks[a["id"]] = a["content"]
        ttype[a["id"]] = 3 if a.get("special") else 4
    merges = [" ".join(m) if isinstance(m, list) else m for m in tj["model"]["merges"]]
    kv = {"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "dory2", "tokenizer.ggml.tokens": toks,
          "tokenizer.ggml.token_type": ttype, "tokenizer.ggml.merges": merges}
    kv["tokenizer.ggml.bos_token_id"] = int(json.load(open(os.path.join(d, "config.json")))["bos_token_id"])
    kv["tokenizer.ggml.eos_token_id"] = int(json.load(open(os.path.join(d, "config.json")))["eos_token_id"])
    kv["tokenizer.ggml.padding_token_id"] = int(json.load(open(os.path.join(d, "config.json")))["pad_token_id"])
    p = os.path.join(d, "chat_template.jinja")
    if os.path.exists(p):
        kv["tokenizer.chat_template"] = open(p, encoding="utf-8").read()
    return kv


def metadata(c, name):
    pat = "".join({"linear_attention": "M", "full_attention": "*", "mlp": "-"}[t] for t in c["layer_types"])
    a = "dory2."
    return {
        "general.architecture": "dory2", "general.name": name, "general.file_type": 15,
        a + "block_count": c["num_hidden_layers"], a + "context_length": c["max_position_embeddings"],
        a + "embedding_length": c["hidden_size"], a + "feed_forward_length": c["intermediate_size"],
        a + "attention.head_count": c["num_attention_heads"], a + "attention.head_count_kv": c["num_key_value_heads"],
        a + "attention.key_length": c["head_dim"], a + "attention.value_length": c["head_dim"],
        a + "attention.layer_norm_rms_epsilon": float(c["rms_norm_eps"]), a + "vocab_size": c["vocab_size"],
        a + "input_layer_count": c["n_input_layers"], a + "recurrent_layer_count": c["n_recurrent_layers"],
        a + "output_layer_count": c["n_output_layers"], a + "num_loops": c["n_recurrent_loops"], a + "layer_pattern": pat,
        a + "recurrent_kv_cache_mode": "per_loop",
        a + "loop_conditioning.hidden_size": c["loop_conditioning_hidden_size"],
        a + "loop_conditioning.max_loops": c["loop_conditioning_max_loops"],
        a + "loop_adapter_rank": c["loop_adapter_rank"], a + "loop_input_mixing": bool(c["loop_input_mixing"]),
        a + "ssm.conv_kernel": c["linear_conv_kernel_dim"],
        a + "ssm.inner_size": c["linear_num_value_heads"] * c["linear_value_head_dim"],
        a + "ssm.state_size": c["linear_key_head_dim"], a + "ssm.time_step_rank": c["linear_num_value_heads"],
        a + "ssm.group_count": c["linear_num_key_heads"], a + "ssm.householder_count": c["linear_num_householder"],
    }


def convert(hf, out, profile="q4km", cond="f32", limit=None, log=print):
    c = json.load(open(os.path.join(hf, "config.json")))
    handles = {}
    for f in sorted(os.listdir(hf)):
        if f.endswith(".safetensors"):
            s = safe_open(os.path.join(hf, f), "pt")
            for k in s.keys():
                handles[k] = s
    items = []
    for k in sorted(handles, key=lambda k: (not k.startswith("model.layers."), k)):
        name = gguf_name(k if not k.endswith((".A_log", ".dt_bias")) else k)
        items.append((k, name))
    items.sort(key=lambda kn: ((0 if not kn[1].startswith("blk.") else 1), kn[1] if not kn[1].startswith("blk.") else
                               (int(kn[1].split(".")[1]), kn[1])))
    if limit:
        items = items[:limit]
    tens, t0 = [], time.time()
    for n, (k, name) in enumerate(items):
        shape = tuple(handles[k].get_slice(k).get_shape())
        if k.endswith(".conv1d.weight"):
            shape = (shape[0], shape[-1])
        ty = plan(name, shape, profile, cond)
        ne = list(reversed(shape))

        def make(k=k, name=name, ty=ty):
            w = handles[k].get_tensor(k).float()
            if k.endswith(".A_log"):
                w = -torch.exp(w)
            if k.endswith(".conv1d.weight"):
                w = w.reshape(w.shape[0], w.shape[-1])
            if ty == F32:
                return np.ascontiguousarray(w.numpy().astype(np.float32))
            return quantize(ty, w)
        tens.append((name, ne, ty, make))
    kv = metadata(c, "Dory2.0-4B")
    kv.update(tokenizer_kv(hf))
    write_gguf(out, kv, tens)
    log("wrote %s (%d tensors, %.2f GB) in %.0f s" % (out, len(tens), os.path.getsize(out) / 1e9, time.time() - t0))


def selftest():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    from kindi.arc import kquant as KQ
    torch.manual_seed(0)
    w = torch.randn(64, 1024) * 0.05
    for ty, qf in ((Q4_K, quant_q4k), (Q6_K, quant_q6k)):
        raw = qf(w)
        assert raw.size == 64 * 1024 // 256 * BLOCK[ty], raw.size
        back = KQ.dequant(ty, raw.tobytes(), 64, 1024)
        rel = np.linalg.norm(back - w.numpy()) / np.linalg.norm(w.numpy())
        print("type", ty, "rel L2 err %.4f" % rel)
        assert rel < (0.12 if ty == Q4_K else 0.03), rel
    print("selftest ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("hf", nargs="?"); ap.add_argument("out", nargs="?")
    ap.add_argument("--profile", default="q4km", choices=["q4km", "q6k"]); ap.add_argument("--cond", default="f32", choices=["f32", "q6k", "hot"])
    ap.add_argument("--limit-tensors", type=int); ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    else:
        convert(a.hf, a.out, a.profile, a.cond, a.limit_tensors)
