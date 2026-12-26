"""Dory 2.0 GGUF (arch "dory2": llama.cpp nemotron-academia names, Q4_K / Q6_K / F32 tensors) for the Arc engine.

Reads the header (hyper-parameters, layer pattern, tensor table), serves tensors as fp32 (numpy dequantization, the test
reference) or as the K-quant planes the Arc kernels take (kindi/arc/kquant.py), and rebuilds the HF-named weight dict the
CPU reference (tools/dory2_ref.py) runs on, so a quantized file can be checked against the bf16 model.

Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.
"""
import mmap
import re

import numpy as np

from kindi.gguf import GGUF
from kindi.arc import kquant as KQ

F32 = 0
_GLOBAL = {
    "token_embd.weight": "model.embed_tokens.weight", "output.weight": "lm_head.weight", "output_norm.weight": "model.norm_f.weight",
    "loop_cond_up": "model.loop_conditioner.mlp.0", "loop_cond_down": "model.loop_conditioner.mlp.2",
    "loop_entry_norm": "model.loop_seam.entry_norm", "loop_entry_gamma": "model.loop_seam.entry_gamma",
    "loop_entry_beta": "model.loop_seam.entry_beta", "loop_exit_gate": "model.loop_seam.exit_gate",
    "loop_input_mix": "model.loop_seam.input_mix", "state_update": "model.state_update.proj",
    "state_alpha.weight": "model.state_update.base_alpha_raw",
}
_LAYER = {
    "attn_norm": "norm", "loop_gamma": "loop_conditioning.gamma_head", "loop_beta": "loop_conditioning.beta_head",
    "loop_gate": "loop_conditioning.gate_head", "loop_adapter_gate": "loop_conditioning.adapter_gate",
    "loop_adapter_up": "loop_conditioning.up_proj", "loop_adapter_down": "loop_conditioning.down_proj",
    "ffn_up": "mixer.up_proj", "ffn_down": "mixer.down_proj", "attn_q": "mixer.q_proj", "attn_k": "mixer.k_proj",
    "attn_v": "mixer.v_proj", "attn_output": "mixer.o_proj", "attn_gate": "mixer.z_proj", "ssm_alpha": "mixer.a_proj",
    "ssm_beta": "mixer.b_proj", "ssm_out": "mixer.out_proj", "ssm_conv1d": "mixer.conv1d", "ssm_norm": "mixer.norm",
}


def hf_name(name):
    """gguf tensor name -> (HF name, transform) with transform in (None, "A", "conv")"""
    if name in _GLOBAL:
        return _GLOBAL[name], None
    stem, _, kind = name.rpartition(".")
    if stem in _GLOBAL:
        return _GLOBAL[stem] + "." + kind, None
    m = re.match(r"blk\.(\d+)\.(.*)$", name)
    if not m:
        raise KeyError(name)
    i, rest = m.group(1), m.group(2)
    if rest == "ssm_a":
        return "model.layers.%s.mixer.A_log" % i, "A"
    if rest == "ssm_dt.bias":
        return "model.layers.%s.mixer.dt_bias" % i, None
    stem, _, kind = rest.rpartition(".")
    return "model.layers.%s.%s.%s" % (i, _LAYER[stem], kind), "conv" if stem == "ssm_conv1d" else None


class Dory2Gguf(object):
    def __init__(self, path):
        self.path = path
        self.g = g = GGUF(path)
        kv = self.kv = g.kv
        if kv.get("general.architecture") != "dory2":
            raise ValueError("not a dory2 file")
        a = lambda k: kv["dory2." + k]                           # noqa: E731
        self.n_layer = a("block_count")
        self.H, self.F, self.V = a("embedding_length"), a("feed_forward_length"), a("vocab_size")
        self.NH, self.NKV, self.HD = a("attention.head_count"), a("attention.head_count_kv"), a("attention.key_length")
        self.eps = float(a("attention.layer_norm_rms_epsilon"))
        self.n_in, self.n_rec, self.n_out = a("input_layer_count"), a("recurrent_layer_count"), a("output_layer_count")
        self.loops = a("num_loops")
        self.pattern = a("layer_pattern")                        # one char per sublayer: M (GDP), * (attention), - (MLP)
        self.cond, self.max_loops = a("loop_conditioning.hidden_size"), a("loop_conditioning.max_loops")
        self.adapter_rank, self.input_mixing = a("loop_adapter_rank"), bool(a("loop_input_mixing"))
        self.conv = a("ssm.conv_kernel")
        self.HV, self.HK, self.DK = a("ssm.time_step_rank"), a("ssm.group_count"), a("ssm.state_size")
        self.DV = a("ssm.inner_size") // self.HV
        self.M = a("ssm.householder_count")
        self.kv_mode = a("recurrent_kv_cache_mode")
        if len(self.pattern) != self.n_layer or self.n_in + self.n_rec + self.n_out != self.n_layer:
            raise ValueError("inconsistent dory2 layer metadata")
        self.fh = open(path, "rb")
        self.mm = mmap.mmap(self.fh.fileno(), 0, access=mmap.ACCESS_READ)
        self.t = {n: (ne, ty, g.data_start + off) for n, ne, ty, off in g.tensors}

    def close(self):
        self.mm.close()
        self.fh.close()

    def raw(self, name):
        ne, ty, off = self.t[name]
        n = int(np.prod(ne))
        nbytes = n * 4 if ty == F32 else n // 256 * KQ.BLOCK[ty]
        return self.mm[off:off + nbytes]

    def type(self, name):
        return self.t[name][1]

    def shape(self, name):
        """numpy shape [rows, K] (reverse of the gguf ne)"""
        return tuple(reversed(self.t[name][0]))

    def planes(self, name):
        """K-quant planes for the Arc kernels (Q4_K / Q6_K tensors)"""
        ne, ty, _ = self.t[name]
        return KQ.planes(ty, self.raw(name), ne[1], ne[0])

    def f32(self, name):
        """fp32 numpy array of the tensor in its numpy shape"""
        ne, ty, _ = self.t[name]
        if ty == F32:
            return np.frombuffer(self.raw(name), np.float32).reshape(tuple(reversed(ne))).copy()
        return KQ.dequant(ty, self.raw(name), ne[1], ne[0])

    def hf_config(self):
        """the HF-style config dict the CPU reference reads"""
        kind = {"M": "linear_attention", "*": "full_attention", "-": "mlp"}
        return {
            "hidden_size": self.H, "intermediate_size": self.F, "vocab_size": self.V, "rms_norm_eps": self.eps,
            "num_attention_heads": self.NH, "num_key_value_heads": self.NKV, "head_dim": self.HD,
            "n_input_layers": self.n_in, "n_recurrent_layers": self.n_rec, "n_output_layers": self.n_out,
            "n_recurrent_loops": self.loops, "layer_types": [kind[c] for c in self.pattern],
            "loop_conditioning_hidden_size": self.cond, "loop_conditioning_max_loops": self.max_loops,
            "loop_adapter_rank": self.adapter_rank, "loop_input_mixing": self.input_mixing,
            "linear_conv_kernel_dim": self.conv, "linear_num_value_heads": self.HV, "linear_value_head_dim": self.DV,
            "linear_num_key_heads": self.HK, "linear_key_head_dim": self.DK, "linear_num_householder": self.M,
            "eos_token_id": int(self.kv.get("tokenizer.ggml.eos_token_id", 11)),
        }

    def hf_weights(self, dtype=None):
        """{HF tensor name: fp32 (or dtype) torch tensor}: every tensor dequantized, the conv weight back to [C, 1, K], A_log restored"""
        import torch
        out = {}
        for name in self.t:
            hn, tr = hf_name(name)
            w = self.f32(name)
            if tr == "A":
                w = np.log(-w)
            elif tr == "conv":
                w = w.reshape(w.shape[0], 1, w.shape[1])
            t = torch.from_numpy(np.ascontiguousarray(w))
            out[hn] = t.to(dtype) if dtype is not None else t
        return out
