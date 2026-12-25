# Arc 140T speculation notes: DFlash 2 draft head (not ported) and n-gram speculation (branch `arc-ngram-speculation`)

Goal: try the RedHatAI Inkling-2-Mini DFlash 2 speculator on the Arc 140T. Speculative decoding code already exists in
`kindi/inkling2_gen.py` (`attach_dspark_gpu`, `_draft_path`); it was tuned on a 3090 and is untested on the Arc.

## Running commands in the right WSL distro

The Kindi install is its own WSL distro named `Kindi`. A bare `wsl` goes to the DEFAULT distro, which is not Kindi
(no pip, no /opt/models). Always pick the distro with `-d`:

    wsl -d Kindi -- <command>                  # runs as the distro's default user (fossj1)
    wsl -d Kindi -u root -- <command>          # as root (apt-get)
    wsl -d Kindi -- bash -lc "cmd1 && cmd2"    # login shell, for pipelines and PATH (pipx adds ~/.local/bin)
    wsl -l -v                                  # list distros and the default

From Git Bash, put non-trivial commands in a script file; passing quotes through wsl.exe is unreliable.

## One-time setup: apt update, pipx, Hugging Face CLI

The Kindi distro ships without pip or pipx (`pip: command not found`, `pipx: command not found`). Install them:

    wsl -d Kindi -u root -- bash -lc "apt-get update && apt-get install -y pipx"
    wsl -d Kindi -- bash -lc "pipx ensurepath && pipx install 'huggingface_hub[cli]'"

`apt-get update` must come first or the package index is stale and the install fails. `pipx ensurepath` puts
`~/.local/bin` on PATH for new login shells (the `bash -lc` form picks it up; an already open shell needs a restart).
pipx keeps the tool in its own venv, so Debian/Ubuntu's "externally managed environment" error does not apply.
Needs network access from WSL (a proxy may block apt or huggingface.co).

## Download the drafter

The folder must sit next to the Inkling GGUF in `/opt/models`, named `dflash2` or `Inkling-2-Mini-DFlash2`; it wins over
a `dspark-*.gguf` there. Alternative: set `KINDI_INKLING_DRAFT=<folder>`.

    wsl -d Kindi -- bash -lc "hf download RedHatAI/Inkling-2-Mini-speculator.dflash2 --local-dir /opt/models/dflash2"
    wsl -d Kindi -- ls -lh /opt/models/dflash2        # expect config.json and model.safetensors

(Verify the repo id spelling on Hugging Face. Gated repo: `hf auth login` first. Older CLI: `huggingface-cli download`.)

## Making the drafter actually run

- Speculation is greedy-only: temperature 0 and no repeat penalty. With no temperature in the request the server uses the
  GGUF's sampling default (1.0), so speculation is off. Set temperature 0 in the client (Cline: model configuration).
- `KINDI_INKLING_SPEC=0` disables it; `KINDI_INKLING_SPEC_K` is tokens drafted per pass (default 3; try 2, 3, 4).
- Restart the unit after the download: `systemctl --user restart kindi-arc-inkling` (distro Kindi); the log says
  "no speculative decoding (...)" if the attach failed.
- Memory: Inkling already needs ~17 GB of the shared memory; the drafter adds weights and KV. Run only one large model.

## Results

### Batched verify cost on the Arc 140T (2026-12-24, `python -m kindi.arc.inkrun MODEL --ctx 4096 --speed 32`, KINDI_ARC_MEM_MB=19000)

| T (tokens per pass) | ms | cost vs T=1 |
|---|---|---|
| 1 | 84.7 (11.8 tok/s) | 1.00 |
| 2 | 112.8 | 1.33 |
| 4 | 176.1 | 2.08 |
| 8 | 294.5 | 3.48 |

Speculation pays only if mean tokens per pass (accepted + 1) exceeds the cost column (drafter time not included).
T=4 (3 drafted) needs > 1.08 accepted; T=8 (7 drafted) needs > 2.5 accepted; T=2 needs > 0.33 accepted.
The Arc engine has no drafter yet (`kindi/arc/inkserve.py`: no attach_dspark_gpu; the DFlash 2 path is CUDA-only).

(fill in: accept rate of the DFlash 2 head, tok/s with and without)

### Expected gain from the published acceptance rates (no local measurement)

RedHatAI's README gives per-position acceptance (H100, vLLM, temperature 1.0, max reasoning effort, 8 proposals).
Tokens per pass = 1 + sum of the position rates up to K. Speedup = tokens per pass / verify cost (table above), drafter time excluded.

| Workload | K=1 (T=2) | K=3 (T=4) | K=7 (T=8) |
|---|---|---|---|
| HumanEval | 1.37x | 1.43x | 1.20x |
| SPEED-Bench Coding | 1.36x | 1.39x | 1.14x |
| MT-Bench | 1.32x | 1.27x | 0.95x |
| SPEED-Bench Roleplay (worst) | 1.29x | 1.18x | 0.81x |

The drafter pass (about 0.8 GB BF16, one block of 8) probably adds 0.1-0.15 of a step: K=3 on code about 1.3x (11.8 -> ~15 tok/s).
Best K is 3 (K=7 loses on chat). Caveats: published numbers are at temperature 1.0, not greedy; not measured on Arc.
The Kindi loader (`kindi/inkling2_df2.py`: 5 layers, FF 6912, taps 5/23/41/48, inco.ai checkpoint) does not match this
checkpoint (README: 3 layers, FF 9216, taps 0/41/42/47/48), so even the CUDA path needs adapting.

## N-gram (prompt-lookup) speculation prototype (2026-12-24)
No draft model: the draft is the continuation of the most recent earlier occurrence of the last 3-5 tokens of prompt + reply.
Works on the Arc engine's existing 2..8 column verify pass. Greedy requests only (temperature 0, no repeat penalty), same tokens as plain decoding.

- `kindi/arc/inkling.cl`: `ik_conv_tr` (ik_conv that also keeps the call's inputs) and `ik_conv_roll` (puts the 3-row conv history back after
  `acc` accepted tokens). Used for passes of 2..TMAX tokens only; T=1 and prompt chunks use the old kernel.
  Full-attention K/V is positional and the sliding-window ring has TB spare slots, so only the conv states need rolling back.
- `kindi/arc/inkling.py`: `_cv`, `rollback_conv`. `kindi/arc/inkserve.py`: `attach_ngram`, `set_history`, `ds_prefill`, `ds_tokens`
  (the interface the CUDA draft head uses). `kindi/inkling2_gen.py`: attaches it when `KINDI_INKLING_NGRAM=1` (default OFF), `KINDI_INKLING_NGRAM_K` (default 3), `KINDI_INKLING_NGRAM_MIN` (default 3).
- Test: `python -m tools.arc140t.ngram_test MODEL.gguf --ctx 4096 --n 96 --k 2,3,5,7` (stop the service first; run from an LF copy with tools/__init__.py).

Result, 96 greedy tokens, all 12 runs token-identical to plain decoding:

| prompt | k=2 | k=3 | k=5 | k=7 |
|---|---|---|---|---|
| copy (1,456-token case twice, 2,912 ids) | 1.66x | 1.81x | 1.74x | 2.11x |
| chat_code (40 ids) | 1.10x | 1.11x | 1.11x | 1.12x |
| multi_turn_sys (84 ids) | 1.16x | 1.18x | 1.20x | 1.09x |

Plain decode is 9.7-11.3 tok/s on these. The code default is now k=3 (see real Cline traffic below; k=7 loses on the multi-turn case).
Caveats: short runs (96 tokens), three prompts, engine level (not through the server / Cline); gate with the new kernel: pf 527/528, decode path 523/528 (the T=2..8 passes now run ik_conv_tr), 0 hard misses, same as before; decode T=1 84.5 ms.

### Through the server (2026-12-24, service on the branch code, KINDI_INKLING_NGRAM=1, `tools/arc140t/ngram_server_test.py`)
Code-edit prompt (12-function file, "rename every function", 700 tokens out): greedy + speculation 16.8 and 16.2 tok/s (drafted 621, accepted 497 in 125 passes),
greedy with speculation off (repeat_penalty 1.001) 9.3, sampled (temperature 0.7) 9.5. Speculation on and off gave the same text. About 1.75x.
Unit change: `~/.config/systemd/user/kindi-arc-inkling.service` got `KINDI_INKLING_NGRAM=1` and `WorkingDirectory=~/.kindi/src-prefill` (backup `~/kindi-arc-inkling.service.bak-ngram`).
`python -m kindi` imports from the working directory first, so a PYTHONPATH change alone does not select the code; the old unit therefore ran
`~/.kindi/src-arc140t` whatever PYTHONPATH said. `~/.kindi/src-prefill` is an LF copy of this branch (refresh it with the tar/sed step after changing the branch).

### Real Cline traffic (Inkling-2-Mini Q4_K_M, Cline 4.1.30, OpenAI-compatible, temperature 0)
| k | requests | drafted | accepted | tokens/pass | median tok/s |
|---|---|---|---|---|---|
| 5 | 31 (night + morning) | 19,340+ | 36-39% | 2.80-2.94 | 9.0-9.5 (no-spec baseline about 8.8) |
| 3 | 5 (plan turn), then Act runs | 2,085 | 63% | 2.89 | 8.6-13.3; edit-heavy replies 13-15 (accept about 80%) |

A 6-token pass costs about 2.8 plain steps and a 4-token pass about 2.1 (verify table above), so k=5 only broke even at 36% accept; k=3 gives about 1.4x on
speculative passes. Hence the default of 3. The sample is small; adaptive draft length by match length is untried.
The unit sets `KINDI_INKLING_NGRAM=1 KINDI_INKLING_NGRAM_K=3` explicitly (backups: `~/kindi-arc-inkling.service.bak-ngram`, `.bak-k5`).

### Operating notes for agentic clients (Cline)
- **Output limit.** Cline sends max_tokens from its "Max Output Tokens" setting (a 4096 value truncated replies; `finish_reason=length`; an unfinished tool call
  is forwarded as raw text, `server.py` ~1339). Set 16384.
- **Cline's editor tool rejects new_text/old_text over 6,000 characters** (cline/cline issue 13263, open; affects 4.1.x; PRs 13693 and 14441 pending). The model
  knows this and burns 4k+ tokens per turn deciding how to split. Rules file: keep each call under 4,500 characters, create then `insert_line` to append,
  do not discuss it; use PROGRESS.md for recovery.
- **Compaction costs a full reprefill** (prefix changes, 0 reused): about 100-145 s for 12-16k tokens at ~115 tok/s. Compact late, use the basic strategy
  (agentic summaries cost 1-2k generated tokens plus a weak summarizer).
- **Reasoning.** No token budget exists for Inkling (`thinking_budget_tokens` is honored only by the lightning/nanbeige/server paths). The only lever is
  `reasoning_effort` (per request, or server-wide `KINDI_INKLING_EFFORT`, unset now = template default). Untested; effort 0 turns thinking off.
- **KINDI_CTX** is 32768 on the unit; Cline's Context Window must not exceed it. Speculation needs temperature 0 (the server default otherwise is 1.0, no speculation).
