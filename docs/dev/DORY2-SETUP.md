# Dory 2.0 on the Kindi Arc engine: manual setup from scratch

Target: NVIDIA Nemotron-Labs Dory 2.0 4B on an Intel Arc iGPU (tested: Arc 140T) under WSL2. Design notes: [DORY2-SPEC.md](DORY2-SPEC.md). Branch: `dory2-integration`.

## Expected speed (Arc 140T, Q4_K_M, K=2 loops)

| | tok/s |
|---|---|
| Write (decode), short context | 13-15 (65-70 ms/token) |
| Read (prefill) | about 45-62 |

Context 32k, output up to 16k. Decode stays ~14 tok/s out to 8k context (split-position attention); prefill falls from 61 to 50 tok/s at 8k.

## 1. Prerequisites

- WSL2 distro with the Intel GPU exposed (`/dev/dxg`) and the Kindi Arc runtime (Level Zero, `ocloc`) at `~/.local/share/kindi/arc-bin/1.0.0`.
- A Python venv with `numpy`, `jinja2`, `fastapi` (existing: `~/.kindi/arc-inkling/venv`).
- For the conversion step (any machine): Python with `torch`, `safetensors`, `numpy`, `tokenizers`.
- Memory: the model needs about 2.9 GB on the card. Run only one large model service at a time (Inkling needs about 17 GB shared).

## 2. Get the code

```
git clone -b dory2-integration https://github.com/statesf1/kindi.git ~/.kindi/src-dory2
```

## 3. Get and convert the model

1. Download `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16` (safetensors, config, tokenizer, chat template) from Hugging Face. License: OpenMDW-1.1.
2. Quantize to GGUF (about 4 minutes, 3.4 GB):
   ```
   python tools/dory2_quant.py <HF_DIR> Dory2.0-4B-Q4_K_M.gguf
   ```
   - Default profile: Q4_K and Q6_K weights, F32 for norms, conv, conditioning, adapters and `state_update`.
   - `--cond hot` puts adapters and `state_update` in Q6_K: about 6% faster, lower quality (KL vs bf16 0.064 -> 0.080). `--cond q6k` quantizes more of the conditioning tensors.
   - `python tools/dory2_quant.py --selftest` checks the quantizers.
3. Copy the GGUF to `~/.kindi/arc-dory2/model/`.

## 4. Run the server by hand

```
cd ~/.kindi/src-dory2
export PYTHONPATH=$PWD
export KINDI_ARC_CACHE=~/.kindi/arc-dory2/kernels
export KINDI_ARC_BIN=~/.local/share/kindi/arc-bin/1.0.0
export KINDI_DORY_MODEL=~/.kindi/arc-dory2/model/Dory2.0-4B-Q4_K_M.gguf
export KINDI_CTX=32768 KINDI_DORY_LOOPS=2
~/.kindi/arc-inkling/venv/bin/python -m kindi.arc.doryserve --host 127.0.0.1 --port 8116
```

The first start compiles the kernels and loads the model (about 25 s). Test:

```
curl -s http://127.0.0.1:8116/health
curl -s http://127.0.0.1:8116/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"dory2-4b","messages":[{"role":"user","content":"What is 17*23?"}],"max_tokens":300}'
```

## 5. Run as a service (listed in the Kindi monitor)

Create `~/.config/systemd/user/kindi-arc-dory2.service`:

```
[Unit]
Description=Kindi Dory 2.0 4B (looped GDP hybrid) on the Intel Arc engine (OpenAI API on 127.0.0.1:8116)
After=network-online.target
[Service]
WorkingDirectory=%h/.kindi/src-dory2
Environment=KINDI_DORY_MODEL=%h/.kindi/arc-dory2/model/Dory2.0-4B-Q4_K_M.gguf KINDI_ARC_CACHE=%h/.kindi/arc-dory2/kernels PYTHONUNBUFFERED=1 KINDI_ARC_BIN=%h/.local/share/kindi/arc-bin/1.0.0 KINDI_CTX=32768 KINDI_DORY_LOOPS=2 PYTHONPATH=%h/.kindi/src-dory2
ExecStart=%h/.kindi/arc-inkling/venv/bin/python -m kindi.arc.doryserve --host 127.0.0.1 --port 8116
Restart=on-failure
LimitNOFILE=65536
TimeoutStartSec=600
[Install]
WantedBy=default.target
```

```
systemctl --user daemon-reload
systemctl --user restart kindi-arc-dory2     # restart (not start) after updating the source
systemctl --user enable kindi-arc-dory2      # optional: start at boot
```

The Windows monitor lists any `kindi*.service` with `--port N` and checks `/health`.

## 6. Settings

| Setting | Meaning |
|---|---|
| `KINDI_DORY_LOOPS` | recurrent loops 1-4 (default 2; 1 is inaccurate, 4 is slower) |
| request `num_loops` | per-request override |
| request `enable_thinking` | `false` skips reasoning; reasoning is returned in `reasoning_content` |
| `KINDI_CTX` | context length (default 32768; default max output 16384 tokens) |
| `KINDI_DORY_RPW` | matrix-vector rows per work-group (default 2) |
| `KINDI_DORY_GRAPH=0` | disable the decode command graph (debugging) |

Not supported yet: parsing tool-call replies, the `last_loop` KV mode, `kindi serve` integration, speculative decoding.

## 7. Verification tools

Run from `/tmp` with `PYTHONPATH` set as above, as `python3 -u -m kindi.arc.<name>`:

- `dory2test`: GDP kernel test (expect rel err about 2e-7).
- `dory2run <gguf> <golden.npz> --loops 2 --generate 8`: logits vs golden; expect "The capital of France is Paris."
- `dory2bench <gguf> <golden.npz>`: tok/s at K=1, 2, 4.
- `dory2prof <gguf> <golden.npz> --gpu`: per-kernel GPU time.
- `doryserve_test`: smoke test against a running server.

Golden data is built with `tools/dory2_ref.py` (CPU reference), `tools/dory2_gguf_logits.py` and `tools/dory2_gguf_check.py`.

## 8. Troubleshooting

- **Old behavior after a source change:** the unit runs from `~/.kindi/src-dory2`; pull or copy there, then `restart`.
- **Out of memory or crash at start:** stop Inkling and Bonsai units first.
- **Not in the monitor:** the unit file must be named `kindi*.service` and its command line must include `--port N`.
- **Garbled or wrong tokens:** run `python tools/dory2_tok_test.py` to check the tokenizer, and `dory2run` to check the logits.
