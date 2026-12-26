# TODO: Dory 2.0 on the Kindi Arc engine

Branch `dory2-integration`. Status as of 2026-12-25: engine, server and unit work (K=2, ~14 tok/s decode, 32k ctx, 16k output). See [DORY2-SPEC.md](DORY2-SPEC.md) (sections 12-15) and [DORY2-SETUP.md](DORY2-SETUP.md).

## 1. Agent use (Cline Act mode) - blocking

- [ ] Find out what Cline sends: native OpenAI `tools` or its XML tool tags in the system prompt (log a request in `doryserve.py`).
- [ ] Parse the model's `<tool_call><function=NAME><parameter=KEY>VALUE</parameter></function></tool_call>` replies into OpenAI `tool_calls` (non-streaming and streaming, `finish_reason: "tool_calls"`, JSON-decode parameter values where they are JSON).
- [ ] Render `tool` role messages and earlier assistant `tool_calls` through the chat template (check against `tools/dory2_ref.py render`).
- [ ] If Cline uses XML tags in the prompt: test whether the model reproduces them; if not, consider a server-side translation or a prompt hint.
- [ ] Wrong tool names (`run_commands`) and unix commands under PowerShell: test with the OS/shell stated in the prompt; compare bf16 CPU reference vs Q4_K_M, K=2 vs K=4, temperature 0.3-0.6, to see whether quantization, loops or the model itself is the cause.
- [ ] Add a regression test (`doryserve_test`) with a tool-call prompt.

## 2. Server and API

- [ ] Map `reasoning_effort` (low/medium/high) to `enable_thinking` / `num_loops` (low = no thinking, K=2; medium = thinking, K=2; high = thinking, K=4).
- [ ] Recommended sampling defaults for Cline (temperature about 0.6, top_p 0.95); confirm against the model card, which is not in the local download.
- [ ] Prefix reuse beyond exact extension of processed tokens (needs state snapshots for the recurrent GDP state, or rollback).
- [ ] `usage` fields: reasoning tokens count; per-request timing in `/health`.
- [ ] Request queueing / cancel on client disconnect.

## 3. Speed

- [ ] Long prompts: prefill is 61 tok/s at 1k and 50 tok/s at 8k; a 32k prompt takes about 11-12 min. Chunked GDP scan and a faster attention prefill path.
- [ ] Decode is bandwidth-bound (Q6_K and Q4_K GEMV about 26 ms each of ~65 ms). Options: Q4_K for ffn_down / ssm_out / attn_output (-8 ms, quality cost); better GEMV (77 GB/s now).
- [ ] Self-speculative decoding (K=1 draft, K=2 verify): needs a separate draft state and rollback. Large.
- [ ] `--cond hot` (Q6_K adapters): -4 ms but KL vs bf16 0.064 -> 0.080; decide whether to keep it as an option only.
- [ ] Fusions (mulvec into adown, resid + rmsfilm, relu2 + quant, kvstore into attention): small (<7 ms total).
- [ ] Measure K=1 and K=4 with `dory2bench` and record them in the spec.

## 4. Quality

- [ ] Quantization quality: Q4_K_M top-1 0.964, KL 0.062 vs bf16 (CPU). Try a calibration-aware quantizer (imatrix-style) or Q5_K for the largest-error tensors.
- [ ] Evaluate on real tasks (code edits, reasoning) rather than 28 golden tokens; compare K=1/2/4.
- [ ] `last_loop` attention KV mode (spec section 6) is not implemented; only `per_loop`.

## 5. Integration and release

- [ ] Wire Dory into `kindi serve` / model registry (families.json already has the variant) instead of the standalone `doryserve`.
- [ ] Monitor: confirm the unit appears and shows Dory's `/health` fields; add Dory to the Windows monitor docs.
- [ ] Re-enable policy for the other units: Inkling and Bonsai 4B/9B are disabled at boot (user choice); document one-large-model-at-a-time in the monitor or add a conflict check.
- [ ] Upstream PRs: open a PR from the fork (https://github.com/statesf1/kindi/pull/new/dory2-integration) once agent use works; keep OpenMDW-1.1 and upstream license notices.
- [ ] CI: run `tools/dory2_quant.py --selftest`, `tools/dory2_tok_test.py` and the CPU golden check where hardware is not needed.
- [ ] Track upstream: llama.cpp PR #32766 and vLLM PR #69214 (re-check the pinned rev c7a2009 for changes to the architecture).

## 6. Housekeeping

- [ ] Keep `~/.kindi/src-dory2` in sync (redeploy with `git archive` and `systemctl --user restart kindi-arc-dory2`).
- [ ] Convert line endings (the repo warns about LF/CRLF in the new files).
- [ ] Read paper arXiv 2610.12582 and compare the spec against it.
