# Dory 2.0 (NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16) - spec for the Kindi Arc port

Sources (all read 2026-12-25):
- HF `config.json`, `model.safetensors.index.json`, README (nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16)
- llama.cpp fork `shan18/llama.cpp`, branch `nemotron-academia`, pinned rev `c7a2009584dce855eb7dece379010e89f1ceb521`
  (upstream draft PR ggml-org/llama.cpp#32766, blocked on rectangular GDN #32765): `src/models/dory2.cpp`, `conversion/dory2.py`
- vLLM fork `fladhak/vllm` branch `dory2-rebase-20261103` (PR vllm-project/vllm#69214) - NOT yet read
- Paper arXiv 2610.12582 - NOT yet read. The loop seam / state_update semantics below come from the llama.cpp graph only.

Everything here is the llama.cpp reading. Nothing is verified against the HF modeling code (none shipped in the repo) or a running model.

## 1. Hyperparameters (config.json)
| key | value |
|---|---|
| hidden / vocab / ctx | 3072 / 131072 / 262144, untied lm_head, RMSNorm eps 1e-5 |
| sublayers (`num_hidden_layers`) | 52 = 14 input + 24 recurrent + 14 output. Each entry of `layer_types` is ONE sublayer: `linear_attention` (M), `full_attention` (*), or `mlp` (-). A "layer" is a mixer or an MLP, not a block |
| pattern | M,-,M,-,M,*,-,M,-,M,-,M,*,-, ... (6 attention sublayers, 23 GDP, 23 MLP) |
| attention | 24 heads, 8 KV heads, head_dim 128, no bias, scale 1/sqrt(128); NoPE (no positional embedding; confirmed in vLLM) |
| MLP | up 3072->12288, ReLU^2, down 12288->3072 (no gate) |
| GDP | Hv=96 value heads x Dv=32, Hk=8 key heads x Dk=64, conv kernel 4, m=3 Householder steps |
| loops | `n_recurrent_loops`=4 (config default; README recommends 2), per-request 1..4 |
| loop conditioning | cond size 256, max loops 4, adapter rank 256, input mixing on |

## 2. Tensors (HF names)
- `model.embed_tokens`, `lm_head`, `model.norm_f`; `model.layers.{0..51}.norm.weight` (pre-norm per sublayer, all 52)
- MLP: `mixer.up_proj`, `mixer.down_proj`
- Attention (6): `mixer.{q,k,v,o}_proj`
- GDP (23), shapes from the llama.cpp loader (key_dim=Hk*Dk=512, value_dim=Hv*Dv=3072, m=3):
  `q_proj` 3072->512, `k_proj` 3072->m*512, `v_proj` 3072->m*3072, `z_proj` 3072->3072 (output gate), `a_proj` 3072->96,
  `b_proj` 3072->m*96, `A_log` [96], `dt_bias` [96], `conv1d.weight` [conv_dim, 4] with conv_dim = m*3072 + (m+1)*512 = 11264,
  `mixer.norm.weight` [3072], `out_proj` 3072->3072.
  NOTE: the index also lists `mixer.up_proj/down_proj` x23 - these are the 23 MLPs, not GDP tensors.
- Per recurrent+output sublayer (layers 14..51, 38 of them) `loop_conditioning.*`: gamma_head, beta_head, gate_head (256->3072, with bias),
  adapter_gate (256->256, bias), up_proj (256->3072), down_proj (3072->256)
- Global loop machinery: `model.loop_conditioner.mlp.{0,1}` (512->256, 256->256), `model.loop_seam.{entry_gamma,entry_beta,exit_gate,input_mix}`
  (256->3072, bias), `loop_seam.entry_norm.weight`, `model.state_update.proj` (3072->3072, bias), `model.state_update.base_alpha_raw` [3072]
- Conversion: `A_log` -> `-exp(A_log)` (fp32), `conv1d.weight` squeeze(1), everything else straight copy.

## 3. Forward pass (from dory2.cpp `graph::graph` / `build_layer` / `build_gdp`)
```
x = embed(tokens)
for p in 0..13:  x = sublayer(p, x, cond=None)                 # input block
h_in = x ; state = x ; alpha = softplus(base_alpha_raw)
for k in 0..K-1:                                              # K = num_loops, 1..4
    c_k = condition(progress=(k+1)/K, budget=min(K,4)/4)
    loop_in = state + h_in
    cur = loop_in
    if k > 0:
        cur = rmsnorm(cur, entry_norm) * (1 + entry_gamma(c_k)) + entry_beta(c_k)
        if input_mixing: cur += h_in * input_mix(c_k)
    for p in 14..37: cur = sublayer(p, cur, c_k)               # SAME 24 weight sublayers every loop
    beta = sigmoid(state_update(loop_in)) * alpha
    new_state = state + beta * (cur - state)
    gate = exit_gate(c_k) + (1 if k == 0 else 0)
    state = state + (new_state - state) * gate
x = state
for p in 38..51: x = sublayer(p, x, c_K)                       # output block uses LAST loop's condition
logits = lm_head(rmsnorm(x, norm_f))

condition(prog, bud): half=128, freq=exp(-ln(100)*i/half); e(v)=concat(cos(100*v*freq), sin(100*v*freq));
    c = down(silu(up(concat(e(prog), e(bud)))))                # up: 512->256, down: 256->256, both with bias

sublayer(p, x, c):  r = x; y = rmsnorm(x, norm[p])
    if c: y = y*(1+gamma_p(c)) + beta_p(c); gate = 1+gate_p(c);
          if adapter: y += up_p( down_p(y) * adapter_gate_p(c) )       # rank-256 bottleneck, gated
    y = mixer_p(y)  [MLP: down(relu(up(y))^2) | attention | GDP]
    if c: y *= gate
    return r + y
```
Note the conditioning (gamma/beta/gate/adapter) exists for layers 14..51 only, input block (0..13) has none. Per-loop conditions are
tiny (256-d vectors) and can be precomputed per request.

## 4. GDP (gated DeltaProduct) layer
Per token, with y = rmsnorm'd input:
1. q=q_proj(y) [512], k=k_proj(y) [3*512], v=v_proj(y) [3*3072], z=z_proj(y) [3072]
2. mixed = concat(v, k, q) (conv_dim 11264) -> causal depthwise conv1d (kernel 4, state = last 3 inputs) -> SiLU
3. split back: v_i (i<3) [96 x 32], k_i [8 x 64], q [8 x 64]. L2-normalize k_i and q (eps 1e-6). Heads: each key head is shared by Hv/Hk = 12 value heads.
4. g = -exp(A_log) * softplus(a_proj(y) + dt_bias) [96]; b_i = sigmoid(b_proj(y))[i] [96 each]
5. Recurrence, S per value head [Dk=64][Dv=32]: S *= exp(g) once, then for i in 0..2 (sequentially):
   `S += k_i (v_i - S^T k_i) * b_i`  (beta-scaled delta rule), and the output is o = S^T q taken ONLY after the last (i=2) step
   (llama.cpp feeds the delta-net op m*T "tokens" with g=[g,0,0] per token and keeps the last output per token)
6. out = rmsnorm_per_group(o * silu(z)) (groups of Dv*Hv/Hk = 384, eps 1e-5) * norm.weight, then out_proj.

## 5. State and cache
- Block composition: input 6 GDP / 2 attn / 6 MLP; recurrent 11 GDP / 3 attn / 10 MLP; output 6 GDP / 1 attn / 7 MLP.
- GDP recurrent state per virtual layer: S 96x64x32 fp32 = 768 KiB (an earlier draft said 192 KiB: that is the element count in K), conv state 3 x 11264 x 4 B = 132 KiB. **State is per loop** (virtual layer),
  not shared. Virtual GDP layers = 6 + 11K + 6 (K=4: 56) -> ~49 MiB per sequence at K=4. Still small.
- Attention KV: `per_loop` (default; each recurrent attention sublayer keeps a separate KV per loop: 3 x K caches) vs `last_loop`
  (3 caches, holding the final loop's K/V only - llama.cpp maps cache_layer to the physical layer). KV is 8 heads x 128 x 2 x 2 B = 4 KiB/token/attn layer (fp16).
  Total attention caches: 3 (in/out) + 3K -> K=4: 15 caches = 60 KiB/token (~15 GiB at 256K), last_loop: 6 caches = 24 KiB/token. Use a short ctx on the 140T.

## 6. Gap analysis vs the Kindi Arc engine (`kindi/arc/gdn.cl`, `qwen35.py`)
| need | Kindi today | work |
|---|---|---|
| GDN scan, DK/DV | hardcoded `DK 128, DV 128`, one work-group of DV lanes per head, state in registers | Dory is Dk=64, Dv=32: make DK/DV compile-time macros; 32 lanes per head x 96 heads (also fits a SIMD16 pair) |
| m=3 Householder steps | single delta update per token | extend scan: decay once, loop 3 (k_i, v_i, b_i), emit o after the last. State stays in registers |
| V-head -> K-head map | `hk = hv % NK` (Qwen tile order) | grouped: `hk = hv // 12` (confirmed in vLLM + llama.cpp) |
| q scaling | q * 1/sqrt(DK) | same rule, with DK=64 (confirmed) |
| conv | `k_gdn_conv` for Qwen layout (q\|k\|v) | new layout v(m)\|k(m)\|q, C=11264, kernel 4 |
| out gating/norm | `k_gdn_norm`: rms(o)*w*silu(z) | norm is per group of 384 over silu(z)*o (gate BEFORE norm, opposite of Qwen's order); new variant |
| MLP | SwiGLU assumed | ReLU^2, 2 matrices |
| attention | GQA with RoPE (Qwen) | NoPE, 24/8x128 (confirmed) |
| conditioning math | none | small GEMVs (256->3072 x several per sublayer per loop) + cos/sin embedding; precompute c_k per request |
| layer reuse / loops | none | one weight set executed K times with per-virtual-layer GDP state and KV |
| `num_loops` request param | none | per-request, 1..4; cache keys must include it (KV differs by loop count) |
Memory: 4B params -> ~8 GB BF16, ~2.3 GB Q4_K_M-class, fine for the 10 GB WSL limit. Decode at K loops runs (14+24K+14) sublayers, i.e. K=2 -> 76/52 of the
unlooped depth, K=4 -> 124/52 = 2.4x per-token weight traffic.

## 7. Open questions
RESOLVED from the vLLM fork (`fladhak/vllm@dory2-rebase-20261103`, `dory2.py` + `mamba/gdn/gated_delta_product.py`), which agrees with llama.cpp everywhere:
1. Attention is **NoPE** (no positional embedding at all), scale 1/sqrt(128), causal GQA.
2. q is scaled by `Dk^-0.5` = 1/8 (the FLA chunk kernels' `scale=k.shape[-1]**-0.5`); k and q are L2-normalized (eps 1e-6) first. Decay applies on the
   token's FIRST sub-step (g=[g,0,0]); the query reads the state after the LAST sub-step. beta_i = sigmoid(b_i), g = -exp(A_log)*softplus(a+dt_bias).
3. Value head h uses key group `h // (Hv/Hk)` (grouped, contiguous - NOT Qwen's `h % Hk` tile order). Kindi's `hk = hv % NK` must change.
4. Conv channel order is v_0..v_{m-1}, k_0..k_{m-1}, q. Output norm is a grouped RMSNorm with `norm_before_gate=False`, i.e. rmsnorm(o * silu(z)) per
   group of value_dim/Hk = 384 channels, eps = rms_norm_eps, times `mixer.norm.weight`.
5. Loop conditioning/seam/state_update match the llama.cpp graph exactly. The vLLM `Dory2Attention` additionally shows how `last_loop` KV works
   when tokens in a batch have different loop counts (a per-token stash) - irrelevant for single-request Kindi.
STILL OPEN:
6. Chat template / reasoning handling (`chat_template.jinja`, `enable_thinking`); tokenizer.json is GPT2-style BPE.
7. Quantization: keep conditioning/adapter/seam tensors fp16/fp32, quantize mixer/MLP/embedding only; measure the loop-error amplification (errors recur K times).
8. Self-speculation (`loop_draft`, draft_loops < K) is vLLM-only; defer.

## 8. Plan deltas from the earlier feasibility
- Effort is higher than first thought: conditioning, the loop seam, state_update and adapters are extra machinery beyond "looped layers + DeltaProduct". Still feasible; the llama.cpp graph is only 328 lines and is a precise spec.
- Next: step 2 (CPU/NumPy reference of the above, checked on the 4B weights against the GGUF in llama.cpp if buildable, or against the vLLM fork).

## 9. Step 2 status: CPU reference (2026-12-25)
`tools/dory2_ref.py` (torch, fp32 activations, bf16 weights from `C:\Users\fossj1\Downloads\dory2-bf16`) implements section 3-4 verbatim and runs on the real weights.
- Greedy decode is coherent: "What is the capital of France?" -> "The capital of France is Paris." (K=2, no-think). ~8-10 s/token (no cache, 28-token prompt).
- Loop count matters as the model card says: "17*23" gives 491 at K=1 (wrong) and 391 at K=4 (right).
- No HF modeling code exists to diff against, so this is validated by behavior only (and by agreeing with two independent upstream implementations on every point read). Bit-level
  checks against llama.cpp/vLLM outputs have not been done.
- Per-sublayer dump (`--dump`): `ref_k2_france.pt` next to the weights holds ids, logits and every sublayer output for K=2 - the golden file for Arc kernel checks.
- Environment gotcha: `tokenizers` 0.19.1 cannot parse this tokenizer.json (merges are `[a,b]` lists); the tool loads `tokenizer_compat.json` (merges joined as `"a b"`) if present
  in the model dir. Chat template renders with jinja2 (needs `tools=[]`); no-think appends `<think></think>` to the prompt.

## 10. Step 3 status: quantizer, loader, family entry (2026-12-25)
- `tools/dory2_quant.py HF_DIR OUT.gguf [--profile q4km|q6k] [--cond f32|q6k]`: HF safetensors -> GGUF arch `dory2` (llama.cpp nemotron-academia tensor/KV names), own GGUF writer,
  torch Q4_K (ggml `make_qkx2_quants`-style search) and Q6_K quantizers in the exact block layouts of `kindi/arc/kquant.py` (`--selftest` round-trips them through `KQ.dequant`).
  q4km profile: Q6_K for ffn_down / ssm_out / attn_output / lm_head, Q4_K for the other big matrices (embedding included); F32 for norms, conv, alpha/beta, `A_log` (stored as `-exp`),
  and all conditioning/seam/adapter tensors (they recur K times; ~0.6 GB). Output 3.39 GB (587 F32 / 134 Q4_K / 53 Q6_K tensors), 332 s on this host.
  `tokenizer.ggml.pre` is `dory2` (made-up: llama.cpp would not know it; NVIDIA's own GGUF is the llama.cpp-compatible file). The chat template is embedded.
- `kindi/arc/dory2_load.py`: `Dory2Gguf` reads hparams/pattern/tensor table, serves fp32 (`f32`), Arc K-quant planes (`planes`), an HF-style config and the HF-named dequantized weight dict.
- `tools/dory2_gguf_check.py MODEL.gguf HF_DIR --golden ref_k2_france.pt`: runs the CPU reference on the dequantized GGUF. Result for Dory2.0-4B-Q4_K_M.gguf:
  top-1 agreement with the bf16 logits 96.4 % over the 28-token golden prompt, mean KL 0.062 (max 0.53), logit cosine 0.988; greedy answers correct at K=2 and K=4
  ("391", "The capital of France is Paris."). KL is on the high side for Q4_K_M (loops amplify error); try `--profile q6k` or Q6_K for the recurrent attn/GDP projections if text quality suffers.
- `kindi/fingerprint.py`: `dory2` FAMILIES entry + ENGINES kernel table (card: F32/Q4_K/Q6_K); `kindi/families.json`: `dory2` variant made from that file (kindi plan classifies it, no kernel gaps).
  The `reference` is null and the `gate` text says it is a Kindi-made file, not a release file.
- Not done: the Arc engine itself (GDP m-step kernel, loop forward, state/KV, service). Engine is step 4-5.

## 11. Step 4 status: Arc GDP kernels (2026-12-25)
`kindi/arc/dory2.cl`: `k_dgp_conv` (causal conv kernel 4 + SiLU, 3-input window kept on the card), `k_dgp_prep` (L2 norms, q*DK^-0.5, sigmoid(b_i), exp(g)),
`k_dgp_scan` (state S [NV=96][DK=64][DV=32] per value head; a work-group of 16 lanes owns 16 columns, state in registers; decay once, M=3 delta steps, query after the last;
value head h -> key head h/12) and `k_dgp_norm` (grouped rmsnorm of o*silu(z), 384-channel groups). Projection layout the engine must produce per token:
`v_0..v_2 | k_0..k_2 | q | z | a | b_0..b_2` (the first C=11264 columns are the conv input, so one stacked GEMM output feeds the conv directly).
Test: `python -I tools/dory2_gdp_make.py HF_DIR DIR` (torch, real weights, layers 0 / 14 / 50 on the 28-token golden prompt), then in the Kindi distro
`PYTHONPATH=<repo> KINDI_ARC_CACHE=/opt/kindi-cache python3 -m kindi.arc.dory2test --data DIR` (exit 1 on a FAIL; `DORY2_PROF=1` times each kernel).
Result on the Arc 140T (WSL2): PASS, rel err about 2e-7 against the fp32 reference for the output, the final state and the conv window; also the prompt-in-two-parts +
one-token-at-a-time path (state carried across launches) matches the full-sequence result.
Timing per GDP layer: T=1 59 us (conv 15, prep 19, scan 23, norm 28 - launch-bound), T=28 233 us, T=256 2.9 ms (scan 2.8 ms: the token loop is sequential; a chunked
form is the later speed work). At K=2 a token runs 6+11*2+6 = 34 GDP layers = about 2 ms of GDP kernels.
Not done: history snapshots for speculative rollback (Sh), the engine around the kernels (step 5).

## 12. Step 5 status: the engine, checked against the golden logits (2026-12-25)
`kindi/arc/dory2.py` (class `Dory2`) + the rest of `dory2.cl` (rmsnorm+FiLM, loop entry, state blend, residual+gate, ReLU^2, F32 GEMM, K/V store, NoPE attention):
the whole forward pass on the card, as direct launches (correctness first, no command lists). Weights: Q4_K/Q6_K via the existing `Mat` GEMV/GEMM, F32 for adapters,
state_update, alpha/beta (kept F32). Loop conditioning (c_k, every sublayer's scale/shift/gate/adapter gate, seam vectors) is computed on the host once per K and kept on the card.
GDP state and attention K/V are per virtual layer (per_loop mode); `reset(loops)` picks K. `kindi/arc/dory2run.py MODEL.gguf golden.npz --loops K [--generate N]` runs the check
(golden.npz = `tools/dory2_gguf_logits.py` output + `ref_k2_france.pt`, exported to numpy; the Kindi WSL distro has no torch).
Results on the Arc 140T (28-token golden prompt), engine logits vs the CPU reference on the same GGUF (differences = int8 activations in the card's products):
| K | top-1 agree | mean KL | max KL |
|---|---|---|---|
| 1 | 0.929 | 0.0109 | 0.095 |
| 2 | 0.929 | 0.0060 | 0.023 |
| 4 | 0.929 | 0.0064 | 0.022 |
vs the bf16 golden at K=2: top-1 0.893, mean KL 0.067 (the quantized file alone is 0.062 on the CPU). Prompt split 20 + 8 single-token decode steps vs one prefill: top-1 1.000, mean KL 0.0035.
Greedy generation (K=2) reproduces the CPU reference text exactly: ids 1784 8961 1307 5498 1395 6993 1046 11 = "The capital of France is Paris.<|im_end|>".
Speed (not optimized): prefill 28 tokens 2.7 s, decode about 180-210 ms/token at K=2; load 62 s, 2.9 GB on the card. Known costs: F32 adapters (~390 MB read per token at K=2),
the 37 MB F32 state_update, direct launches, the sequential GDP scan, the naive attention kernel.
Not done: speed work, service/API (`kindi serve` wiring, chat template, `num_loops` request field, prompt cache keyed by loop count), `last_loop` KV mode, self-speculation.

## 13. Server and the Kindi monitor (2026-12-25)
The monitor lists a model when a `kindi*.service` unit with `--port N` exists in `~/.config/systemd/user` of a running WSL distro (offline until started) or when a
known port answers `/health` with a `kindi` version (8116 is in its Arc range 8113-8117). Dory had neither, hence its absence. Now:
- `kindi/dory2_tokenizer.py`: pure-Python tokenizer for the GGUF (Nemotron-style pre-tokenizer, byte-level BPE); identical ids to the HF `tokenizers` library on 417 mixed texts (`tools/dory2_tok_test.py`).
- `kindi/arc/doryserve.py`: stdlib OpenAI-compatible server on the engine: `/health` (kindi, model, device, ctx, loops, stats, busy, last), `/v1/models` (owned_by kindi), `/v1/chat/completions`
  (stream and plain; temperature/top_p/top_k/seed/stop; `num_loops` 1..4; `chat_template_kwargs.enable_thinking`, default on: reasoning arrives as `reasoning_content`; GGUF chat template via jinja2).
  One conversation on the card; a request that exactly extends the tokens already read reuses them (the recurrent state cannot rewind). `tools` are rendered by the template but tool-call replies are not parsed yet.
- `kindi/arc/doryserve_test.py`: smoke test, all PASS on the 140T (chat, 2nd turn with 31 cached tokens, stream, thinking, num_loops=4, health stats). Speed as in section 12 (about 3.5-6 tokens/s).
- Deployment in the Kindi distro: `~/.kindi/src-dory2` (git archive of this branch), model at `~/.kindi/arc-dory2/model/`, unit `kindi-arc-dory2.service` (port 8116, ctx 4096, 2 loops,
  python of the arc-inkling venv; NOT enabled at boot; start it from the monitor or `systemctl --user start kindi-arc-dory2` after stopping Inkling / Bonsai: memory).
Redeploy after code changes: `git archive HEAD kindi` -> extract into `~/.kindi/src-dory2`, restart the unit.

## 14. Speed work (decode, Arc 140T, K=2)

| step | decode ms/token |
|---|---|
| first engine | 180-210 |
| decode command graph + vector `k_f32mm` + embedding-row fix | 60-72 |
| `KINDI_DORY_RPW=2` (rows per work-group in GEMV; default now 2) | ~65 GPU |
| `--cond hot` GGUF (adapters + state_update in Q6_K) | ~62 GPU |

- Per-token GPU time (K=2, ~870 launches): Q6_K GEMV 26 ms, Q4_K GEMV 26 ms, F32 matmuls 12 ms (2.5 ms with `hot`), the rest <8 ms. Graph launch gap is ~1-1.8 us, so fusing small kernels buys little; GEMV runs at ~77 GB/s.
- Prefill ~62 tok/s, compute-bound on the int8 GEMM.
- `hot` quantization (`tools/dory2_quant.py --cond hot`) saves ~4 ms (6%) but worsens quality: KL vs bf16 0.064 -> 0.080, top-1 0.964 -> 0.893 on the golden set. Not the default; the engine accepts either file (`_wt`).
- Remaining ideas: Q4_K for ffn_down/ssm_out/attn_output (~8 ms, quality cost), self-speculative decoding (K=1 draft; large effort).

### 14.1 Long context (32k)

Server defaults: ctx 32768, max output 16384 (same window as the Inkling unit). The attention kernel was serial over positions (24 work-groups per token: 4.4 tok/s at 3.8k context); it is now split over 32 position chunks plus a merge (`k_attn_part`/`k_attn_merge`). Measured K=2: decode 71 ms/token with an 8k context, prefill 61 tok/s at 1k and 50 tok/s at 8k. KV cache at 32k is about 2.4 GB (K=2, F32). A full 32k prompt takes roughly 11-12 minutes to prefill.

## 15. Checkpoint: Cline testing (2026-12-25)

State: branch `dory2-integration` pushed to the fork; engine K=2 about 14 tok/s decode, 32k ctx / 16k output, split-position attention; unit `kindi-arc-dory2` on :8116.

Cline results:
- Chat and plan-file review (Plan mode): sensible output.
- Act mode: no agent tool calls happen. The model emits its own tool format as plain content, e.g. `<tool_call><function=run_commands><parameter=commands>["ls -la", ...]</parameter></function></tool_call>` (Qwen/Nemotron-style; the tool name `run_commands` is not one of Cline's tools). The server renders `tools` into the template but does not parse replies, so Cline sees text, not a tool call.
- It does not pick up the OS: it uses unix commands (`ls`, `find`) under PowerShell although Cline's system prompt states the OS/shell.

Open items, in order:
1. Parse `<tool_call>` blocks in `doryserve.py` into OpenAI `tool_calls` (streaming and non-streaming, `finish_reason: tool_calls`), and render `tool` role messages and prior `tool_calls` through the chat template. Check whether Cline is sending native tools or its XML-in-prompt format; for the XML format the model must reproduce Cline's tags, which needs prompt/sampling testing.
2. The wrong tool names and OS ignorance suggest the 4B model follows Cline's long system prompt poorly (or the quantization/K=2 hurts instruction following): compare with bf16 on the CPU reference with the same prompt; try K=4 and lower temperature (0.3-0.6).
3. Map `reasoning_effort` to `enable_thinking`/`num_loops` on the server (suggested: low = no thinking, medium = thinking K=2, high = K=4).
