# TODO: make Inkling-2-Mini run on the Arc 140T (WSL2, 31 GB RAM shared with the GPU)

Checkpoint file: if the PC freezes or restarts, read this and `docs/dev/ARC140T-PORT-NOTES.md`, then continue at the first unchecked item.
Branch `arc-140t-wsl2` (local `C:\Users\fossj1\Downloads\kindi-src`, fork `statesf1/kindi`). Commit and push after every item.

## State at the start (2026-12-13)
- Bonsai 2B/4B/9B work (gate PASS, services on ports 8121/8122/8123). Kernels ported to the 8-wide DPAS form (`-DNO_2D_BLOCK`).
- Inkling-2-Mini is NOT ported: `moe.cl`, `inkling.cl`, `ikattn.cl` are still the 16-wide Battlemage kernels.
- Memory: PC 31 GB; WSL gets 15 GB (default half); Level Zero reports 16.4 GiB device memory (probably Windows' shared-GPU cap).
- Files (unsloth/Inkling-2-Mini-GGUF): `UD-Q4_K_M` 16.61 GB (the one the engine reads: experts NVFP4 + Q5_K gate/up, NVFP4 + Q8_0 down,
  attn_q/embed/output Q8_0). `UD-Q2_K_XL` 9.14 GB does NOT load: experts IQ1_S/IQ2_XXS/IQ2_XS/IQ2_S, down type 42/NVFP4/MXFP4,
  attn Q6_K/Q5_K/Q4_K/IQ3_XXS, embd IQ4_XS, output Q4_K. `kindi/arc/inkling.py` raises ValueError for any expert type except
  gate_up NVFP4|Q5_K and down NVFP4|Q8_0. No IQ2_M in the unsloth repo (AtomicChat/...AD-IQ2_M 8.67 GB is third-party, same problem).
- Tool to read GGUF tensor types from the first 12 MB of a remote file: see "Header scan" at the end.

## Plan
### 1. Measure the real memory ceiling (no porting)
- [x] (first results below, 2026-12-13) `tools/arc140t/memprobe.py`: ctypes Level Zero, allocate until failure with `zeMemAllocDevice`, `zeMemAllocHost`, `zeMemAllocShared`
      (chunks of 512 MiB, free at the end; also report `maxMemAllocSize` and the single-allocation limit). Run it with WSL memory at 15 GB and at 24 GB.
- [ ] Set `memory=24GB` in `%UserProfile%\.wslconfig` (`install.ps1 -WslMemoryGB 24` does it; needs `wsl --shutdown`); close memory-heavy Windows apps.
- [ ] Record the numbers in ARC140T-PORT-NOTES.md. Decision: can weights live in host/shared memory beyond the device cap?

### 2. Port the Inkling kernels to the 8-wide path, tested per kernel (does not need the model to fit)
- [x] Read `inkling.py`, `inkling.cl`, `ikattn.cl`, `moe.cl`: list below ("Kernel inventory").
- [x] `moe.cl` MG_* family (`MG_HEAD`/`MG_STEP` 8-wide under `#ifdef NO_2D_BLOCK`, `moe_gemmg_*` and `ik_gemmg_*` use `REQB`): `iktest` PASS (all 4 gemmg + attention + decode kernels), `moetest` gemmg PASS (rel_err 4e-7..1e-6).
- [x] (done, see Port log) `moe.cl` ME_* family: `moe_gemmb_q4k/q6k/q80` and `gemmb_q80` (moetest FAILs them: rel_err ~1.0, as expected before the port). Test: `moetest.py`.
- [ ] `ikattn.cl` + `inkling.cl`: attention, loop/DSpark-free path first. Test: `iktest.py`.
- [ ] Guard out kernels that are not ported (as done for gemmi/gemmc/gemmd/gemmbk) and make `inkling.py` select ported variants for 0x7d51.
- [ ] After each kernel: commit + push + one line in the notes.

### 3. Fit the model (cheapest first)
- [ ] Q4_K_M as it is (15.5 GiB): only if step 1 allows host/shared memory for weights, or part stays in the file (the token embedding is already read per row).
- [ ] Keep context at 4096-8192 (KV cache small).
- [ ] If still too big: requantize/accept another file; each new type needs a decode kernel on the 8-wide path (Q4_K/Q6_K reuse `gemm_q4k`/`gemm_q6k`).
- [ ] Scan other candidates' headers (unsloth IQ4_XS, Q3_K_XL, IQ3_XXS; AtomicChat `AD-*`) for files that use only types the engine/ported kernels read.

### 4. Gate and serve
- [ ] Gate against the llama.cpp reference (`kindi/reference-inkling2-mini.json`): `inkrun.py` / `kindi verify`. Third-party GGUFs are untrusted until they pass.
- [ ] `tools/install_arc.sh --model inkling` accepts 0x7d51 (it currently refuses it: only bonsai-* on the 140T; remove that rule once it works).
- [ ] Service on its own port (8115, the installer default), `install.json` entry, notes, commit, push.

### Expectations / risks
- Decode: a few tok/s at best (MoE, ~16 GB read per full expert set, bandwidth ~50-90 GB/s). Prefill slow (0.2-0.7 TFLOPS so far).
- Windows + WSL + GPU share the 31 GB: model ~16 GB leaves ~15 GB for everything else. Loading repacks through host RAM (transient extra).
- A freeze/restart: `/opt` in the Kindi distro survives (models, `/opt/kindi-cache`); `/tmp` does not. Services: `~/.kindi/src-arc140t` is the LF copy used by the units.

## Header scan (remote GGUF tensor types)
Range-GET the first 12 MB and parse (GGUF v3: magic, version, n_tensors, n_kv, kv pairs, tensor infos). Script used in the session:
`tools/arc140t/ggufscan.py URL` printing, per tensor kind (blk.N. stripped), a count by ggml type. Recreate it if needed (type ids: 0 F32, 1 F16, 2 Q4_0, 8 Q8_0,
10 Q2_K, 12 Q4_K, 13 Q5_K, 14 Q6_K, 16 IQ2_XXS, 17 IQ2_XS, 18 IQ3_XXS, 19 IQ1_S, 20 IQ4_NL, 21 IQ3_S, 22 IQ2_S, 23 IQ4_XS, 29 IQ1_M, 30 BF16, 39 MXFP4, 40 NVFP4).

## Memory probe results (WSL 15 GB VM, PC 31.5 GB, Windows free 13-18 GB; Bonsai services stopped; `tools/arc140t/memprobe.py`, `winfree.ps1`)
- `maxMemAllocSize` = 1.00 GiB: ONE device allocation above 1 GiB fails (0x78000009 UNSUPPORTED_SIZE, tried 2 and 4 GiB). Big tensors
  (Inkling experts) must be split into buffers of at most 1 GiB each.
- Device memory in 512 MiB chunks, each touched by a GPU fill: 6, 12, 15 and **17 GiB all succeed** (cap reached, no failure); Windows free memory and
  its pagefile did not rise noticeably (3.4 -> 4.3 GiB pagefile), the Windows GPU counters do not show the WSL allocations. So the 16.4 GiB from clinfo is not a hard cap.
- Host-pinned (`zeMemAllocHost`): fails at 7.5 GiB (0x70000002, out of host memory): limited by the WSL VM.
- Shared (`zeMemAllocShared`): 8 GiB ok (cap of that run).

## Kernel inventory for the 8-wide port (read 2026-12-13)
Only the matrix (DPAS) kernels need work. Everything else is plain OpenCL with sub-group reductions at SGS = 16 (the 140T supports sub-group
size 16; the Bonsai gemv kernels already run that way), so it needs no change, only a test.

| File | Needs the port | No change needed (test only) |
|---|---|---|
| `ikattn.cl` | none: `ik_prep`, `ik_attn`, `ik_attn_pf`, `ik_attn_merge` use only `sub_group_reduce_*`/`broadcast` | all four (run `iktest`) |
| `inkling.cl` | `ik_gemmg_nv`, `ik_gemmg_q5k`, `ik_gemmg_q80` (prompt/prefill expert GEMMs: use `MG_HEAD`/`MG_STEP`/`MG_STORE` from moe.cl) | `ik_quant32`, `ik_q80_*`, `ik_nv_pairs`, `ik_q80_pairs`, `ik_q5k_pairs`, `ik_embed`, `ik_rms`, `ik_mix`, `ik_ctrl_*`, `ik_gemv_*`, `ik_tobf16`, `ik_conv`, `ik_route`, `ik_situ`, `ik_comb`, `ik_add`, `ik_head_argmax` |
| `moe.cl` | macro family `MG_*` (`MG_STEP` = `intel_sub_group_2d_block_read_16b_32r16x1c` + 16-wide `bf16_bf16_matrix_mad_k16`); family `ME_*` = `moe_gemmb_q4k/q6k/q80` (block-read + 16-wide mad: compiles, wrong results); `moe_gemmg_q4k/q6k/q80` | `gemv_q80_*`, `gemmb_q80`?, `k_gemv_f32`, `k_topk`, `moe_q4k/q6k/q80` (decode gemv), `k_moe_comb`, `k_moe_tiles`, `k_moe_gather`, `k_gemv_f32t/r` |

- The decode path (`TMAX = 8`, the `ik_q80_N` / `moe_q*` matrix-vector kernels) is NOT matrix-engine code: decode should work with no kernel change.
- Prefill (long prompts) uses the `*_gemmg_*` / `*_gemmb_*` expert GEMMs: port those with the same recipe as Bonsai (8-wide DPAS, A tile from
  `intel_sub_group_block_read`, B built per lane from the dequantized weights; `B[v]` of lane n = K pair (2v,2v+1) of column n).
- A cheap first milestone: run prefill through the decode (matrix-vector) kernels one token chunk at a time (slow but correct), then port the GEMMs for speed.
- Measured baseline: `iktest --data` on the unported tree fails to BUILD `inkling.cl` with `-DNO_2D_BLOCK`: only `MG_STEP`'s
  `intel_sub_group_2d_block_read_16b_32r16x1c` is undeclared (7 uses: moe_gemmg_* and ik_gemmg_*). Tests: `python -m kindi.arc.iktest --make DIR` then `--data DIR`; `moetest.py` likewise.

## Port log
- 2026-12-13 MG_STEP / moe_gemmg_* / ik_gemmg_*: 8-wide branch. `python -m kindi.arc.iktest --data DIR`: IKTEST PASS, 0 fails (incl. nvgu/nvdn/q5gu/q8dn_gemmg_T64 4e-7..1e-6,
  attn_swa/pf/full 4e-7). `moetest --data`: moe_gemmg_gu_q4k/q80 and down_d4/d6 PASS; still failing, not yet ported: gemmb_q80, moe_gemmb_gu_q4k, moe_gemmb_down_d4/d6, moe_gemmb_gu_q80 (rel_err ~1).
  Timings (untuned): ik gemmg T64 nv gu 15.7 ms, nv down 6.2 ms, q5k gu 11.4 ms, q8 down 5.1 ms.
- 2026-12-13 ME_* family (`ME_HEAD`/`ME_STEP` 8-wide, `moe_gemmb_q4k/q6k/q80`) and `gemmb_q80` (its BF_* macros were already 8-wide; the kernel only needed `REQB`):
  `moetest --data`: MOETEST PASS, 0 fails (gemmb_q80 5e-7, moe_gemmb gu_q4k 1e-6, down_d4/d6 4e-7, gu_q80 1e-6); `iktest`: PASS. All matrix kernels of moe.cl/inkling.cl/ikattn.cl now run on the 140T.
  Next: step 3 (loader: slice tensors into buffers of at most 1 GiB; fit the 15.5 GiB Q4_K_M), then the Inkling engine run (`inkrun.py`) against the reference.
- 2026-12-13 1 GiB single-allocation limit: NOT a problem for the Q4_K_M. The largest tensors are token_embd/output (0.46 GiB each) and the expert gate_up planes (<= 0.44 GiB per layer);
  nothing needs slicing. Also: `zeMemAllocDevice` with `ze_relaxed_allocation_limits_exp_desc_t` (pNext stype 0x00020001, flags 1) allows single allocations of 2/3/5 GiB on this GPU
  (`memprobe.py --relaxed`), so a bigger tensor could use it. Next: download Inkling-2-Mini-UD-Q4_K_M.gguf to /opt/models (sha256 78fcedcf...), `inkrun MODEL --gate --speed 16 --ctx 4096`.

## Inkling-2-Mini runs on the Arc 140T (2026-12-13)
- `Inkling-2-Mini-UD-Q4_K_M.gguf` (sha256 verified; downloaded in the Kindi distro to /opt/models, resumed after a network failure) loads: 24 layers, 16.60 GB weights + buffers = 17.13 GB
  on the card at ctx 4096, load 54-140 s. `fitctx` refused it first (card reports 17.6 GB, reserve 640 MB + 2 %): run with `KINDI_ARC_MEM_MB=19000`
  (memprobe showed 17 GiB device allocations work). Windows pagefile rose by ~10 GiB while it ran (free RAM stayed 17-20 GiB): memory is tight.
- GATE (kindi/reference-inkling2-mini.json, 8 cases incl. the 1,456-token long_swa_1060): prompt-chunk path (ported gemmb/gemmg/attn_pf kernels) PASS 523/528, 5 near-tie, 0 hard;
  decode path PASS 523/528, 5 near-tie, 0 hard.
- Speed (untuned): decode 113 ms/token = 8.8 tok/s (T=2: 179 ms, T=4: 328 ms, T=8: 590 ms); prefill 38 tok/s on the 1,456-token prompt.
- BUG FOUND on the way: the kernel cache key (ze.compile_cl) hashed only the main .cl file, not its #includes. After editing moe.cl/kq.cl a stale inkling.cl binary (old 16-wide
  gemmb_q80) was reused: prompt path wrong from layer 0 (rel_err ~1), while iktest passed (it does not run gemmb_q80). Fixed: the key now covers the included files (`ze._included`).
  Tools: `tools/arc140t/ik_pfdiff.py` (decode vs prompt path, per layer visit), `ik_gemmb_shapes.py` (Q8M.gemmb vs Mat8 vs numpy on Inkling shapes).
- Next: install/serve (tools/install_arc.sh `--model inkling` on 0x7d51 with KINDI_ARC_MEM_MB, service), speed work (prefill and decode), then smaller files (needs new quant decoders).

## Inkling installed as a service (2026-12-13)
- `tools/install_arc.sh --model inkling --yes` on the 140T: kindi verify PASS (523/528, 0 hard misses, 277 s), systemd user service `kindi-arc-inkling` on **port 8115**, ctx 4096,
  `KINDI_ARC_MEM_MB=19000` in the service environment. Chat through `http://localhost:8115/v1` works (21-token prompt 1.6 s, 8.2 tok/s). `~/.kindi/install.json` lists it with the 4B/9B.
- FIRST FAILURES and their cause: `zeMemAllocDevice 0x70000003` (out of device memory) in `_buffers` during `kindi verify` as the login user, while the same load as root worked. Not memory:
  the soft limit of OPEN FILES was 1,024 for the login shell (root had 10,240). Under WSL2/dxg each device allocation holds a file descriptor and Inkling makes ~750 allocations.
  Fix: `ulimit -n "$(ulimit -Hn)"` (hard limit 1,048,576) before the verify step, and `LimitNOFILE=65536` in the unit. (Bonsai has far fewer allocations and never hit it.)
  Also useful: Windows commit headroom was tight (WSL VM reserved 15 GB); `%UserProfile%\.wslconfig` memory=10GB was set during this (optional; delete the file for the default).
- Run from an LF copy of the branch: `~/.kindi/src-arc140t` (unit PYTHONPATH); refresh it after changing the branch. Model: hard link from /opt/models in `~/.kindi/arc-inkling/model`.

## MEMORY MANAGEMENT todo (updated 2026-12-13 night) and tonight's checkpoint
### What was measured (PC 31.5 GiB RAM, pagefile 26 GB system-managed, Windows commit limit 56.9 GiB)
- Device memory is shared system memory. Probe: 17.0 GiB allocates, 17.5 GiB fails (`GPU fill 0x70000003`) when Windows had ~18.6 GiB free; the ceiling follows Windows' free memory (it was >17 GiB at ~20 GiB free).
- Inkling Q4_K_M = 16.60 GB weights + 0.53 GB buffers (ctx 4096) = 17.13 GB. With it loaded Windows shows only ~3.3-3.7 GiB free and the pagefile at 12-14 GiB: no headroom for other programs.
- The WSL VM reserves its whole memory as Windows commit (15 GB by default). `.wslconfig` `memory=10GB` is set now (frees ~5 GB of commit; the loader needs little VM RAM).
- Page cache of the model file (mmap) lives in the VM; `echo 3 > /proc/sys/vm/drop_caches` (root) after a load returns it. Each device allocation holds a file descriptor under WSL2: open-files limit must be raised (done in install_arc.sh + unit).
- One device allocation above 1 GiB fails unless the relaxed-limits descriptor is used (works; not needed so far). `KINDI_ARC_MEM_MB=19000` overrides fitctx's card size (17.6 GB reported).
### Rules for now
- Run ONE big model at a time. Tonight: only `kindi-arc-inkling` is running (the 4B and 9B services were found running together with Inkling at 3.3 GiB free and were stopped, not disabled).
- All three units are enabled, so they ALL start with WSL: after a Windows restart or `wsl --shutdown` the first thing to do is stop the ones not wanted (`systemctl --user stop kindi-arc-bonsai-4b kindi-arc-bonsai-9b`).
- Keep Windows free memory above ~3 GiB while Inkling runs; close VS Code windows, browsers.
### TODO (in order)
- [ ] Make the units exclusive: `Conflicts=` between kindi-arc-bonsai-4b / -9b / -inkling (and `install_arc.sh` writing it), or disable auto-start for all but one. Currently three can be up at once.
- [ ] Replace the constant `KINDI_ARC_MEM_MB=19000` with a measured value: at start read Windows/WSL free memory (or run a memprobe pass) and set fitctx's card size from it; refuse to start with a clear message when Windows free memory is under ~2 GiB.
- [ ] Keep the token embedding (0.46 GiB Q8_0) in host memory/file (rows read per token, as qwen4 does) instead of the card; check `output.weight` (0.46 GiB, needed on the card for the head).
- [ ] Lower prompt-chunk buffers: `KINDI_ARC_IK_TP` 256 -> 128 (xg/exb/gu scale with it); measure the speed cost.
- [ ] `install.ps1`: expose `-WslMemoryGB` in the Arc path and set `.wslconfig` sensibly (8-10 GB) when an Arc model needs > 8 GB of the PC; warn when Windows free memory is low before loading.
- [ ] A watchdog in the service: stop loading when `MemAvailable`/Windows free memory is too low instead of paging the PC into a freeze (the pagefile reached 18 GiB during runs).
- [ ] Smaller Inkling file (needs new quant decoders) would remove the problem: IQ/Q2-Q3_K decode kernels on the 8-wide path (see the Q2_K_XL table above).
- [ ] Test `ze_relaxed_allocation_limits` for fewer, larger allocations (fewer fds) if the fd limit ever bites again.
### Tonight's checkpoint
- Branch `arc-140t-wsl2` committed and pushed; notes/todo/bug report copied to the Kindi folder. Only the Inkling service is running (port 8115). `.wslconfig` memory=10GB.
- After a restart: read this file and `ARC140T-PORT-NOTES.md` (section CHECKPOINT); stop extra services; then speed work (prefill GEMMs, attention scalar V loads, decode batching T=2..8) or the memory items above.

## Inkling tuning baseline (branch arc140t-perf, 2026-12-13)
`python -m kindi.arc.moeprof --inkling MODEL --T 1,64 --pos 1024 --reps 10 --ctx 4096` (KINDI_ARC_MEM_MB=19000; stop the service first).
- Decode T=1: whole 135 ms. `ik_nv_pairs` 64.6 ms (52%, 88 calls x 734 us: NVFP4 expert gate/up+down GEMV), `ik_q80_1` 16.4 ms (13%, 289 x 57 us),
  `ik_attn` 9.6 ms (8%), `ik_gemv_f32` 7.4 ms (6%), everything else < 4 ms each.
- Prefill T=64: whole 1865 ms. `ik_gemmg_nv` 852 ms (43%, 88 x 9.7 ms), `gemmb_q80` 753 ms (38%, 288 x 2.6 ms), `ik_attn_pf` 198 ms (10%),
  `ik_gemmg_q5k` 47 ms (2%).
- Targets, in order: ik_nv_pairs (bandwidth bound: bytes read per call vs ~60-90 GB/s), gemmb_q80 + ik_gemmg_nv (DPAS tiling / SLM reuse), ik_attn_pf.

### Tuning results (branch arc140t-perf)
- ik_nv_pairs: SWAR FP4 decode + packed dot products: 734 -> 393 us/call; decode 113 -> ~90 ms/token (11 tok/s).
- ik_gemmg_nv, gemmb_q80 (8-wide): the A (activation) tile staged once per work-group in local memory instead of every sub-group re-reading it
  (found by ablation: removing the A reads took the kernel from 12 to 1.7 ms; the B dequantization was not the cost).
  T=256 chunk: ik_gemmg_nv 35.7 -> 6.7 ms/call, gemmb_q80 4.8 -> 0.74 ms/call, whole call 5.8 s -> 2.1 s.
  Gate: pf path 527/528 (long case 1,456 tokens 16.5 s = 88 tok/s prefill, was 38), dec path 523/528, 0 hard misses.
- Next: the same staging in ik_gemmg_q5k / ik_gemmg_q80 / the shared MG_STEP and BF_STEP macros (moe_gemmg_*, gemmb_q4k/q6k, gemm_bf16), ik_attn_pf, ik_q80_1.
- ik_attn_pf: 8 queries per sub-group needed 2 x 128 registers per lane (acc[8][8] + d8[8] on SIMD16): it spilled. QB = 4: 10.2 -> 5.0 ms/call at T=256
  (QB = 2: 8.2 ms; a precomputed relative-bias table and an unrolled V loop made no difference). `QB_PF` in inkling.py must equal `QB` in ikattn.cl.
  Gate pf path: 1,456-token case 13 s (115 tok/s prefill). Remaining T=256 profile (1.47 s): ik_gemmg_nv 6.1 ms x 88, ik_attn_pf 4.9 x 48, gemmb_q80 0.69 x 288, ik_gemv_f32 0.55 x 240.
  A DPAS version of ik_attn_pf (as attn.cl k_fa_pf, fp16/bf16 Q) would be the next step there.

## Context 16,384 on the Arc 140T (2026-12-14)
- The model is trained for 1,048,576; the engine's cost is the KV of the 8 full-attention visits (~32 KB/token; the 40 sliding-window visits are a fixed ring). ctx 16384 = 17.57 GB on the card (4096 = 17.13), fits `KINDI_ARC_MEM_MB=19000` without fitctx reducing it (room for ~28K).
- Test (`longctx.py`: the 1,456-token reference prompt repeated to 16,000 tokens, prefill, then the last 16 teacher-forced): prefill 117 tok/s (136 s for 15,984 tokens), 16/16 next tokens copy the repeated text at position 16,000 (needs the full layers beyond the 1,024 window), decode 117 ms at pos 16,000 (95 ms near 0).
- `tools/install_arc.sh` now sets KINDI_CTX=16384 for the 140T + Inkling; the live service unit was changed to match.

## Context 32,768 (2026-12-14)
- Cline's system prompt + tools alone are 18.7K tokens (its error: "18684 tokens" vs 16384), so 16K cannot serve it. 32768 loads at 18.16 GB (`KINDI_ARC_MEM_MB=19500`), prefill of 30,984 tokens 279 s (111 tok/s), copy check at position 31,000 16/16, decode 128 ms there. Windows free memory with it loaded: 2.8 GiB.
- Installer default for the 140T + Inkling: KINDI_CTX=32768, KINDI_ARC_MEM_MB=19500. The live service unit matches.

## More Inkling testing at ctx 32,768 (2026-12-24)
- Gate at 32768: pf 527/528 (1 near-tie), decode kernels 523/528 (5 near-ties), 0 hard misses, same as at 4096; decode 93 ms.
- Service API (`/v1/chat/completions`): math, code, streaming OK; 10.5K-token prompt cold 73 s (144 tok/s), second turn reuses the prefix (cached_tokens 10530, prompt 0.7 s); generation 8.8-9.8 tok/s.
- Found: the user service stops whenever the last WSL session closes (Linger=no), so it is not reachable from Windows after a tool call ends. `loginctl enable-linger fossj1` fixes it (the installer only prints the hint at tools/install_arc.sh:383).
- Windows free memory dropped to 0.11 GiB while the model was loading (2.8 GiB once loaded earlier): other programs must be closed.

## Port rebased on upstream 1.2.1: Bonsai, Inkling, upstream kernels (2026-12-24; branch arc140t-pr2-kernels-r121)
- Gate on the rebased tree: Inkling 523/528 both paths, 0 hard misses; Bonsai 2B 192/192; iktest and moetest pass. The service runs it (unit PYTHONPATH -> ~/.kindi/src-121; backup of the old unit in ~/kindi-arc-inkling.service.bak). It lacks the perf-branch tuning (decode ~110-120 ms vs 95).
- Which upstream kernels run on the 140T (traced by wrapping `Device.build`): Bonsai builds only qwen35/kq/attn/gdn/ternary.cl, none of the new files. Inkling by default builds only inkling.cl and ikattn.cl: upstream gates its new paths on device 0xe223 (B70) in inkling.py (`b70_tuned`).
- Build on 0x7d51 (-DNO_2D_BLOCK): ikattn_xmx.cl, qwen4q8.cl, qwen4q8_tiles.cl, moei.cl and ikattn.cl -DIK_BLOCK_KEYS FAIL (2-D block reads). ink_nvdecode/nvprompt/nvquant, ikhead, ikconv, qsa_score_rows, qwen4_*.cl, gdn.cl build.
- Forced on with env flags (short gate, 2 cases, pf path; decode T=1): NV_DOT=1 PASS 87 ms (default 110); +PACKED_FP4 PASS 85 ms; +FUSED_QUANT PASS 88; NV_FUSED_GU PASS 96; HEAD_TILES 109, CONV_TILES 117, BTE64 114, F32_TILE 111 (all PASS, no gain). **NV_PROMPT_VECTOR=1 builds but gives HARD misses (wrong on 140T): keep off.** ATTN_XMX=1 fails to build.
- Next: try KINDI_ARC_IK_NV_DOT=1 (+PACKED_FP4) on the perf branch; run the full gate with it before making it a default.
- Timings, decode ms / prefill tok/s (base = port on 1.0.0, r121 = port on 1.2.1, perf = tuned): Bonsai 2B 25.0/120, 24.4/121, 24.5/121; 4B 47.9/47, 48.0/47, 48.1/47; 9B 70.5/24, 70.9/24, 70.4/24; Inkling decode 117.8, 120.2, 95.1. Bonsai is unchanged by the rebase and the tuning. iktest: base to r121 is NOISE. Five alternating runs each: q5gu median 2772 (2102-3680) vs 3007 (2630-3754) us, q8dn 1008 (999-1422) vs 1132 (1044-1584) us, nvgu 2832 vs 2832, nvdn 1944 vs 1882; the earlier 'q5gu slower, q8dn faster' compared single runs (the q8dn base reading 1843 was an outlier) and is withdrawn. Single iktest timings vary by 40% or more here; only differences above ~30% mean anything. perf is 2-4x faster than both on the gathered GEMMs (nvgu_gemmg_T64 9351 to 2066 us).

## Tuned branch merged with upstream 1.2.1 (branch arc140t-perf-r121, 2026-12-24)
- Merge conflicts: inkling.py (upstream's XMX prompt-attention branch kept for B-series; plain ik_attn_pf keeps QB_PF), install_arc.sh (both settings kept), install.sh (upstream block). moe.cl needed the same missing `#endif /* NO_2D_BLOCK */` as the rebased pr2 branch after upstream's BTE == 64 MG_STEP.
- Tests: iktest PASS, moetest PASS, Bonsai 2B gate 192/192 (25.2 ms, 121 tok/s prefill). Inkling gate (4096): default pf 527/528 + dec 523/528, 0 hard; NV_DOT=1 525/528 both paths, 0 hard; NV_DOT=1+PACKED_FP4=1 525/528 both, 0 hard.
- Decode T=1 (single runs, +-15% noise): default 84 ms, NV_DOT 92, NV_DOT+PACKED_FP4 81. On the tuned branch upstream's ink_nvdecode gives no clear gain over the tuned ik_nv_pairs, so it stays off.

### Decode noise check (2026-12-24): the 84 / 81 ms numbers above were noise
- 4 rounds, configurations alternated, each a fresh process: warm-up, then 5 blocks of 30 T=1 steps. Median of the block medians per round (ms):
  - old tuned tree (pre-merge): 92.8 91.5 92.2 91.0 (mean 91.9)
  - merged, default: 93.5 90.7 92.5 93.0 (mean 92.4)
  - merged, NV_DOT=1: 94.3 94.7 97.6 97.1 (mean 95.9)
  - merged, NV_DOT=1 + PACKED_FP4=1: 93.4 91.3 89.9 91.2 (mean 91.5)
- Block-to-block spread within a run is about 2-3 ms (2-3%); round-to-round about 1-2 ms. So: merged default = old tuned tree (the 93 vs 84 ms difference was a measurement artefact of the short `--speed` run); NV_DOT=1 alone is about 4% SLOWER (higher in all 4 rounds); NV_DOT + PACKED_FP4 is within noise of default (-0.9 ms). No gain from any upstream decode flag. Decode is ~92 ms (10.9 tok/s) at short context.
- Method note: `inkrun --speed` is a short run; use tools like the 5x30 block loop above for differences under ~10%.
