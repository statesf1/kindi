# Cline + Inkling-2-Mini on the Arc 140T: findings and possible gains (2026-12-25)

Branch `reasoning-effort-cline` (from `arc-ngram-speculation`). Setup: Kindi service `kindi-arc-inkling` (Q4_K_M, ctx 32768, n-gram speculation k=3),
Cline 4.1.30 (VS Code), OpenAI-compatible provider, temperature 0. Numbers come from the service journal and from
request dumps (`KINDI_DEBUG_DUMP`, below).

## What Cline actually sends (captured request, `tools/arc140t/fixtures/cline_4_1_30_first_request.json`)
- `max_tokens` 16384, `temperature` 0, `reasoning_effort` "low" (so the effort lever is already pulled: low = 0.2 in the template), `stream` true.
- Six tools: `read_files`, `search_codebase`, `fetch_web_content`, `editor`, `ask_question`, `run_commands`. No `parallel_tool_calls`, so the server
  stops after one call per reply.
- `editor(path, new_text, old_text?, insert_line?)`: creates a missing file with new_text, replaces old_text, or inserts before `insert_line`
  (line_count + 1 appends). Its description says to keep text at or below 6,000 characters. Cline rejects larger calls
  (cline/cline issue 13263, open; PRs 13693 and 14441 pending).
- Cline's own system prompt says "present your plan at the start of your response... it's OK for this section to be quite long".
  That is the source of the long self-talk, not the model's reasoning (thinking was 50-800 characters per reply).
- Custom rules arrive as an appended `# Rules / ## <file>` section of the system prompt (4,276 -> 6,169 characters here). Only files directly
  under `.clinerules/` (or the global `Documents\Cline\Rules`) are sent. `.clinerules/rules/x.md` is listed and toggled in the Rules panel but never
  reaches the model (checked: identical system prompt in 25 requests). Start a new task after changing rules.

## Failure analysis
1. First symptom, replies cut at 4,096 tokens (`finish_reason=length`): Cline's Max Output Tokens was 4096. Now 16384 (seen in the request).
2. Next, "too large, split into chunks" loops: real limit is the editor tool's 6,000 characters. The model knows it (tool description) and, with
   no procedure, deliberated for thousands of tokens and retried whole-file writes (9,137-token reply, 15 minutes, rejected).
3. A reply that overshoots costs 3,000+ tokens (about 5 minutes) when Cline rejects it: one 6,768-character call in the last run.
4. Compaction (basic or agentic) changes the prompt prefix: full reprefill, 100-145 s for 12-16k tokens (about 115 tok/s).
   Also loses the model's notes -> PROGRESS.md rule.
5. Effort sweep (own harness, approximate tool schema, 12k-character task): reasoning was 154-1,024 characters at every effort (0.1, 0.2, 0.4, default).
   The 3.4-5k tokens per reply were the file body. Lowering effort below Cline's "low" saves almost nothing.
   (That harness also produced malformed calls, `"args"` nested inside `args` with a missing brace, because of its invented schema; Cline's real calls parse.)

## Result with the rules file (`docs/dev/cline-rules-inkling.md`)
Run of 16 requests, 10,789 generated tokens, no compaction, no parse failures, 15 `tool_calls` + 1 `stop`, largest reply 3,017 tokens:
- No visible plan text before any tool call; reasoning 50-800 characters.
- Editor writes of 5,075, 914, 6,768 (rejected, retried at 3,219), 3,303 characters. One overshoot of the 4,500 guideline in five writes.
- Decode dominates: about 16 minutes at ~11 tok/s versus about 1.5 minutes of prefill. Prefill work does not help this workload.

## Speculation values (n-gram, k = drafted tokens per pass)
| traffic | k | accept | tokens/pass | gain on speculative passes |
|---|---|---|---|---|
| night+morning agentic run | 5 | 36-39% | 2.80-2.94 | about 1.0x (break-even) |
| plan turn | 3 | 63% | 2.89 | about 1.4x |
| act run 1 | 3 | 50% | 2.50 | about 1.2x |
| act run 2 (rules) | 3 | 59% | 2.77 | about 1.33x |

Verify cost vs T=1 (T tokens per pass): 2 -> 1.33, 4 -> 2.08, 8 -> 3.48 (T=3, 5, 6, 7 interpolated 1.70, 2.43, 2.78, 3.13).
Fitting a per-token accept rate q = 0.76 to the last run predicts gain k=1 1.32x, k=2 1.38x, k=3 1.33x, k=4 1.28x, k=5 1.20x: flat within about 5%
for k = 2..4, and k=5 loses. Decision: keep k=3 (code default and unit). Do not reopen unless the traffic mix changes.

## Possible gains, in order of value
1. **Adaptive draft length** (untried; I would guess 10-25% on agentic edit traffic). Draft 1-2 tokens after a short (3-gram) match and up to 7-8 after a long match.
   Copy-heavy regions (re-emitting file content in edits) accept near 100%, where a fixed k=3 caps the gain; weak matches waste verify columns.
   Plan: log accept rate by match length first (`ds_tokens` already has the match length), then choose k per pass from that table.
2. **Prevent overshooting writes**: marker-line chunk rule at about 100 lines (current rules file). Each avoided rejected 6,000+ character call saves about 5 minutes.
   Residual risk is the model ignoring the guideline; the real fix is upstream (issue 13263) or an MCP filesystem server for writes (no 6,000-character cap).
3. **Prefix reuse after large replies** (about 4% on write turns): the cache holds the generated tokens (thinking markup and all) but the next request re-renders the
   reply through the chat template, so the match ends at the start of the previous reply and 1-1.5k tokens are reprefilled (4-13 s). Fix: make the cached
   tokens equal the template's rendering, or reuse by token-level comparison after re-tokenizing. Fiddly, low value.
4. **Compact late**: set Cline's compaction threshold high (it cost 100-145 s of reprefill each time); basic strategy preferred (agentic = 1-2k generated tokens).
5. **Not worth it**: lowering `reasoning_effort` further (Cline already sends low; thinking is small), DFlash 2 draft head (CUDA-only, about 1.3x at best, see ARC-SPECULATION-NOTES.md),
   more prefill kernel work (prefill is under 10% of an agentic run).

## Tooling added on this branch
- `KINDI_DEBUG_DUMP=<dir>` (opt-in, default off): `kindi/inkling2_gen.py` writes each request as `HHMMSS-req.json` and each unparsable tool call as
  `HHMMSS-badcall.json` into that directory. It stores prompts verbatim; keep the directory private and unset it when done.
  The service unit currently has it set (`~/.kindi/dump`, backup of the unit: `~/kindi-arc-inkling.service.bak-debug`).
- `tools/arc140t/effort_test.py`: sends a file-creation turn at several `reasoning_effort` values and reports tokens, thinking size, tool call size.
- `tools/arc140t/fixtures/cline_4_1_30_first_request.json`: the captured request (user name and paths replaced with `user`), for replay tests.
- `docs/dev/cline-rules-inkling.md`: the rules file to copy to `.clinerules/cline-kindi.md`.

## Cline settings that matter
Max Output Tokens 16384; Context Window 32768 (equals `KINDI_CTX`); temperature 0 (speculation only runs on greedy requests); Compact Prompt on;
Browser tool off; compaction late (basic).
