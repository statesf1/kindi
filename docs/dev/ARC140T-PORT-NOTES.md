# Kindi on Intel Arc 140T (Arrow Lake-H iGPU) under WSL2: port notes

Purpose: a record of everything needed to recreate this work from scratch if the port succeeds. Update as you go.
Started 2026-12-13.

## Machine
- Dell Pro Max, Windows 11 Enterprise build 26200, 16 threads, 31 GB RAM (WSL VM gets 15 GB by default).
- GPU: Intel Arc 140T (16GB shared), PCI `VEN_8086&DEV_7D51` (Arrow Lake-H, Xe-LPG+). User-supplied specs: 8 Xe-cores, 128 XMX engines.
- Corporate network: `developer.download.nvidia.com` was unreachable from the Kindi distro (wget exit 4) -> the stock CPU image build failed at the CUDA 10.2 download. Not yet diagnosed (TLS inspection or block).

## Upstream
- Repo: https://github.com/ahtx/kindi (tag v1.0.0, commit 6167884...). AGPL-3.0; see LICENSE / COMMERCIAL-LICENSE.md.
- Local clone used for analysis: scratchpad `.../scratchpad/kindi-src` (re-clone: `git clone --depth 1 https://github.com/ahtx/kindi.git`).
- The installers: `install.ps1` (Windows -> WSL2 distro "Kindi"), `install.sh` (Linux), `tools/install_arc.sh` (native Arc engine, no Docker).
- Windows PowerShell options use ONE dash. `--gpu arc` is wrong; pass Linux options as `-LinuxArgs '--gpu arc'`.

## Why stock Kindi does not run on this GPU
- `install.sh:575`, `kindi/cards.py:276-304`, `tools/install_arc.sh:112-128`, `kindi/arc/ze.py:129 (IP map)` accept only Xe2 Battlemage
  discrete cards (device id 0xe2xx). 0x7d51 -> "integrated or unknown".
- Arc engine = `kindi/arc/`: Level Zero via ctypes + OpenCL C kernels (`*.cl`) compiled with `ocloc`. Uses `SGS 16` everywhere.
- The CPU profile still builds a CUDA 10.2 image (docker/Dockerfile), regardless of GPU.
- install_arc.sh and cards.py find GPUs via /sys/class/drm/renderD*; under WSL2 the GPU is /dev/dxg (but /dev/dri/renderD128 also exists).

## Feasibility spike (WSL distro "Kindi", Ubuntu 24.04)
Packages installed in the Kindi distro: `intel-ocloc intel-opencl-icd libze-intel-gpu1 libze1 clinfo` (Ubuntu 24.04 versions, 23.43.27642).
- `/dev/dxg` present; `clinfo -l` -> `Intel(R) OpenCL Graphics / Intel(R) Graphics [0x7d51]`. GPU IS reachable from WSL2.
- Device exposes cl_intel_subgroups, _short/_char/_long, cl_intel_required_subgroup_size, cl_intel_subgroup_local_block_io,
  cl_intel_dot_accumulate, cl_khr_integer_dot_product, USM. It does NOT list cl_intel_subgroup_matrix_multiply_accumulate or
  cl_intel_subgroup_2d_block_io (with the 23.43 driver).
- ocloc 23.43 does not know `-device 0x7d51` ("Cannot get HW Info"). Use a NEWER ocloc.
- Compile tests (ocloc, no -q to see errors; options `-cl-std=CL3.0 -I DIR -DMAXQ=8 -DKT -DBT=96 -DGI=32`):
  - `-device mtl-p`: gdn.cl and ikattn.cl compile (no matrix instructions). ternary, attn, kq, moe, qwen4, qwen4p, qwen35 FAIL:
    undeclared `intel_sub_group_*_matrix_mad_*`, `intel_sub_group_2d_block_read_*`, `intel_convert_bfloat16_as_ushort`.
  - `-device acm-g10` (control, XMX target): matrix_mad builtins RESOLVE; only `2d_block_read*` fail.
- Gotchas: calling wsl.exe from Git Bash mangles quotes/paths. Write a .sh file and run
  `MSYS_NO_PATHCONV=1 wsl.exe -d Kindi -u root -- bash /mnt/c/...path.../script.sh`.

## Spike part 2: current Intel runtime (the decisive result)
Installed in the Kindi distro from Intel GitHub releases (sha256 verified against ww44.sum), debs kept in /opt/intel-debs:
- intel/compute-runtime 26.44.40734.8: intel-ocloc, intel-opencl-icd, libze-intel-gpu1, libigdgmm12 22.10.2
- intel/intel-graphics-compiler v2.43.9: intel-igc-core-2, intel-igc-opencl-2 (file names `..._2.43.9+23453_amd64.deb`)
  `apt-get install -y ./libigdgmm12*.deb ./intel-igc-core-2*.deb ./intel-igc-opencl-2*.deb ./intel-ocloc*.deb ./intel-opencl-icd*.deb ./libze-intel-gpu1*.deb`
- Results: clinfo still lists `Intel(R) Graphics [0x7d51]` (driver 26.44.40734.8, 128 compute units, 16.4 GiB, sub-group sizes 8/16/32).
  Driver NOW advertises cl_intel_subgroup_matrix_multiply_accumulate and cl_intel_bfloat16_conversions (XMX confirmed usable).
  No cl_intel_subgroup_2d_block_io. ocloc auto-detects `0x7d51` as `arl-h-a0`; `-device arl-h` also valid.
- Kernels vs ocloc 26.44 for 0x7d51 (work dir /opt/cl, copies of kindi/arc/*.cl):
  - compile as-is: qwen35.cl, gdn.cl, ikattn.cl
  - fail ONLY on `intel_sub_group_2d_block_read*` (undeclared): ternary, attn, kq, moe, qwen4, qwen4p.
  - With the 2-D reads stubbed to no-ops (scratchpad stub2d.h prepended to each .cl), ALL six compile to a binary at SGS 16 with the
    matrix_mad builtins. => the DPAS/sub-group-16 worry did not materialize at compile time. Runtime CORRECTNESS is still untested.
- `ocloc compile` has no `-include`; prepend the stub text to a copy of the file instead.

## Port step 1: ternary.cl (DONE, verified on the card 2026-12-13)
RUNNING ON THE GPU: kindi.arc.ze works under WSL2 (Level Zero via libze_loader + libze_intel_gpu on /dev/dxg). Run tests in the distro as root:
`PYTHONPATH=/opt/kindi-src KINDI_ARC_CACHE=/opt/kindi-cache python3 -m kindi.arc.ttest --make /opt/tt` then `--data /opt/tt`
(needs `apt install python3-numpy`; copy the repo to /opt/kindi-src and strip CRs: `find ... -name '*.cl' -o -name '*.py' | xargs sed -i 's/\r$//'`).
KEY FINDING: this GPU's DPAS is 8 wide. The SIMD16 form of `intel_sub_group_bf16_bf16_matrix_mad_k16(short8 a, int8 b, float8)` that the
kernels use (Xe2 layout) COMPILES but computes garbage (all-ones gives 0, not 16). The SIMD8 form works and matches numpy exactly:
  `float8 C = intel_sub_group_bf16_bf16_matrix_mad_k16(int8 a, int8 b, float8 c)` at `intel_reqd_sub_group_size(8)`:
  C 8x8 += A 8x16 * B 16x8. b[v] of lane n = K pair (2v, 2v+1) of column n. a[v] of lane l = K pair (2l, 2l+1) of ROW v (A transposed
  relative to b). c[m] of lane n = C[row m][col n]. Probes: tools/arc140t/dpas_probe.py (SIMD16, garbage), dpas8_probe.py (random check
  vs numpy), dpas8_map.py (one-hot layout map).
Changes: `ze.py` (0x7d51 -> IP "arl-h", `NO_2D_BLOCK_IDS`, `build_options()` adds -DNO_2D_BLOCK; env KINDI_ARC_NO_2D_BLOCK=1/0 overrides),
`ternary.cl` (`#ifdef NO_2D_BLOCK` a SIMD8 `gemm_ptq`: a sub-group = 8 weight rows, A tile by `intel_sub_group_block_read` of 8 uints per
token row, rows >= Tp read 0; the original kernel is untouched in the `#else`). Same grid as before.
Result: ttest PASS (gemv_ptq, gemv_ptq2, gemm_ptq rel_err 7e-6, k_had, k_embed_ptq, k_mm_f32). Decode gemv_ptq2 reaches ~47 GB/s.
Speed of the first SIMD8 gemm_ptq is only 0.2-0.3 TFLOPS (naive; optimize later: reuse the A tile across more sub-groups, local memory).
IMPLICATION for the rest: every kernel using the SIMD16 DPAS form (attn.cl, kq.cl, moe.cl, qwen4*.cl) needs a SIMD8 rewrite like this one,
not only the 2-D block reads. Same method: probe layout, write `#ifdef NO_2D_BLOCK` variant, run its card test.

## Port step 2: kq.cl (gemmb DONE, rest guarded; verified on the card 2026-12-13)
- kq.cl now COMPILES for 0x7d51 with -DNO_2D_BLOCK. The decode kernels (k_quant256, gemv_q4k/q6k, k_sx32, ...) use dot-product
  instructions, not DPAS, and are untouched. NOT YET TESTED on the card: no existing test isolates them (q4test --card does, with qwen4.cl).
- PORTED: `gemmb_q4k`, `gemmb_q6k` (bf16 prompt products). Under NO_2D_BLOCK: `REQB` = sub-group size 8, `BF_HEAD`/`BF_STEP` rebuilt as in
  ternary.cl gemm_ptq (sub-group = 8 weight rows, A tile = 8 token rows x one sub-group block read of 8 uints, `rows >= Tp` read 0). B
  construction is per-lane and unchanged. Grid unchanged ((T+BT-1)/BT, (R+127)/128), local 128.
  Test: `python -m kindi.arc.gemmsweep --make /opt/gs` then `--data /opt/gs`: gemmb_Q4_K rel_err 1.85e-3, gemmb_Q6_K 1.69e-3 (test tol 1e-2),
  ok at BT 64 / 96 / 128. Speed 0.5-0.7 TFLOPS at BT 64 (BT 96/128 are slower here: keep BT 64).
- PORTED (iteration 1, passed first time): `gemm_bf16` (bf16 x bf16, dequantize-once path). SIMD8, tile 32 tokens x 32 rows per sub-group (4x4 DPAS
  tiles of 8x8, same 16 accumulators), 16 sub-groups per work-group = 64 tokens x 256 rows, grid/local unchanged. B operand: b[v] of lane l =
  Wp[k0/2 + v][r0 + 8j + l] (plain coalesced uint loads, no 2-D read); A as in gemmb (block read of 8 uints per token row). Test:
  `python -m kindi.arc.gemmsweep --data /opt/gs --bf16` (needs `--make` first): rel_err 1.32e-6 (tol 1e-3), 0.6-0.7 TFLOPS on the 27B shapes.
  Perf headroom is large (peak XMX is far higher): each K step does 32 block reads + 32 loads per 16 DPAS; try wider/shared-local-memory loads.
  Note: gemmsweep.py --data unconditionally asks for gemmi_q4k, so it ends with zeKernelCreate 0x78000011 (invalid kernel name) on this GPU: expected
  until gemmi is ported; the host must never request a guarded-out kernel on 0x7d51.
- PORTED (iteration 1, passed first time): `gemm_q4k` (int8 activations x Q4_K). SIMD8 int8 DPAS layout, verified exact vs numpy with
  tools/arc140t/dpas8i_probe.py: `intel_sub_group_i8_u8_matrix_mad_k32(int8 a, uint8 b, int8 c)` (and `i8_i8` with `int8 b`) at sub-group 8:
  C 8x8 += A 8x32 B 32x8; a[v] of lane l = signed K bytes 4l..4l+3 of token row v; b[v] of lane n = K bytes 4v..4v+3 of weight row n;
  c[m] of lane n = C[row m][col n]. gemm_q4k: sub-group = 8 weight rows x GT=32 tokens; 16 sub-groups per work-group = 16 rows x 256 tokens
  (sub-group s: rows 16 gx + 8 (s&1), token block s>>1), so the launch ((R+15)/16, (T+255)/256), local 128 is unchanged. A tile = one block
  read of 8 uints per token row (32 bytes); B = the existing lo/hi nibble uint8s. Like the 16-wide kernel it reads whole 32-token tiles (xq/sx/xs
  need padding rows to a multiple of 256 tokens: the test allocates that). Test: `python3 tools/arc140t/test_gemm_int8.py q4k` -> rel_err 1e-7,
  ok on (200,5120,70) (205,2048,300) (16,256,1) (131,1024,33); 1.1 TOPS (int8) on gate/up, 0.85 on down.
- PORTED (iteration 1, passed first time): `gemm_q6k`, same recipe as gemm_q4k (the signed i8_i8 form; B = c0 / c1, the two 16-value halves of
  the 6-bit codes). `python3 tools/arc140t/test_gemm_int8.py q6k` (or no argument for both): rel_err ~1e-7 on all four shapes, 0.8 TOPS on `down`.
- HOST NOTE: qwen35.py uses gemmi_* (GI=32) by default; set KINDI_ARC_GI=0 to use gemm_q4k/gemm_q6k until gemmi is ported to 8-wide.
- GUARDED OUT (`#ifndef NO_2D_BLOCK`, absent on this GPU until ported): gemmi_*, gemmc_*, gemmd_*, gemmbk_* (all are optimizations of the
  kernels already ported; with KINDI_ARC_GI=0 and the default BT the engine should not need them). The host must not select them for 0x7d51 (host-side selection is NOT yet patched). Port order suggestion:
  the int8 gemm_q4k/q6k via the SIMD8 `intel_sub_group_i8_u8_matrix_mad_k32` (probe its layout first
  with a dpas8_map-style script), then gemmc/gemmd/gemmbk/gemmi (optimizations of the above: only if needed).
- Remaining files with the SIMD16 DPAS / 2-D reads: moe.cl, qwen4.cl, qwen4p.cl.

## Port step 3: attn.cl (default path DONE, verified on the card 2026-12-13)
Ported (under `#ifdef NO_2D_BLOCK`, original untouched in `#else`): k_fa_split, k_fa_pf, k_fa_pfs (the shared FA_VARS / FA_LOAD / FA_BLOCK macros);
k_fa_merge, k_fa_pmerge, k_kt needed no change. Design (comment block in attn.cl):
- 8-wide f16 DPAS `intel_sub_group_f16_f16_matrix_mad_k16(int8 a, int8 b, float8 c)`, same layout as the bf16 one (a[v] of lane l = K pair (2l,2l+1) of
  row v; b[v] of lane n = K pair (2v,2v+1) of column n; c[m] of lane n = row m, column n).
- S = q K^T: A = queries (a[m] = dims (2l,2l+1) of row m, built in FA_LOAD from a float2 per lane); B = keys, lane n = key, b[v] = its dims (2v,2v+1) = one
  32-byte read per lane (`K_LOAD8`; with -DKT two 16-bit reads from the dims-major copy); 8 keys per tile; key row clamped to ctx-1, masked after.
- O += P V: the reduction index kappa of 16 keys can be ANY labelling if P and V agree: kappa=2l is key k0+16jj+l (S tile 2jj), kappa=2l+1 is key
  k0+16jj+8+l (S tile 2jj+1). So P (A operand) = as_int(half2(S[2jj][m], S[2jj+1][m])) in each lane, NO shuffles; V (B operand, lane = output dim) b[v] =
  the 16-bit values of keys k0+16jj+v and +8 at that dim: plain loads, 0 for keys >= ctx (what the zero-filling 2-D read gave).
- Register budget: two 8-wide sub-groups per 8 query rows, sub-group (id & 1) owns output dims 128 hf .. +127 (16 float8 tiles = as many accumulators as
  before) and both recompute S + softmax redundantly. k_fa_split local (16,) = 2 sub-groups; k_fa_pf local 128 = 16 sub-groups = 8 row tiles x 2:
  host launches UNCHANGED. Macros FA_REQ / FA_RG / FA_DIM(i) / FA_NO make the epilogues common to both widths.
- Not supported on this path (compile #error): FA_QSLM, FA_ILP, FA_PROBE. FA_PIPE is accepted and ignored (pure pipelining hint). KT, KB, FA_NATIVE work.
- Guarded out: k_fa_pf2, k_fa_pf3 (`#ifndef NO_2D_BLOCK`).
- Tests (WSL2, root): `python3 -m kindi.arc.ktest --make /opt/kt --ctx 4096` (3.7 s; also --ctx 16384, 10 s), then
  `python3 -m kindi.arc.ktest --data /opt/kt --attn-only --default-path [--attn-variants "0:64,1:128,0:128:32:FA_NATIVE+FA_PIPE=1"]`.
  Result: KTEST PASS; fa_split (24-32 cases) and fa_pf max rel_err 4.7e-4 (tol 1e-2) for default, KB=64, KT=1, FA_NATIVE+FA_PIPE, ctx 4096 and 16384.
  NOT covered by --default-path: k_fa_pfs (+pmerge) is ported but UNTESTED (the full test also calls the guarded-out pf2/pf3).
- Speed (first, unoptimized): decode split+merge 1.1-1.7 ms/layer at 2K-8K, T=1; prompt k_fa_pf (256 tokens) 55 ms at pos 2048, 208 ms at pos 8192.
  Headroom: S is computed twice, V uses scalar 16-bit loads (256 per lane per 16 keys), 1.5 KB of live state per lane spills.

## Port step 4: host side + FIRST END-TO-END RESULT (2026-12-13)
- Host patch: `ze.no_2d_block(device_id)` (the single predicate; `build_options` uses it) and `qwen35.Model._pcfg` returns plain settings
  ("0", 1, False, 1) on such a device, because the gated engines' default gemmd / gemmbk kernels are guarded out. Everything else the Bonsai engine
  selects by default already exists: gemmb (PB=""), k_fa_pf (PA="", PFS=0), gemm_ptq, gemv_ptq2, gdn.cl, k_had.
- Model: Ternary-Bonsai-2-2B-PTQ1_0.gguf (429,183,456 bytes, sha256 36061ad406df8a4903a6db005be350c50fabfaf717f9ef0acf4b76adcd9929fa, from
  https://huggingface.co/prism-ml/Ternary-Bonsai-2-2B-gguf/resolve/main/Ternary-Bonsai-2-2B-PTQ1_0.gguf; reachable from the corporate network),
  kept in the Kindi distro at /opt/models.
- RUN: `PYTHONPATH=/opt/kindi-src KINDI_ARC_CACHE=/opt/kindi-cache python3 -u -m kindi.arc.bonsairun /opt/models/Ternary-Bonsai-2-2B-PTQ1_0.gguf
  --ref kindi/reference.json --ctx 4096 --speed 32 --prefill 256,1024`  (kindi/reference.json = the llama.cpp reference for the 2B, 5 prompts incl. 3,014 ids).
- RESULT: `GATE PASS: 192 / 192 agree, 0 near-tie misses, 0 hard misses (32 s)`. Loaded 0.67 GB on the card in 8 s. Decode 25.4 ms/token = 39.3 tok/s;
  prompt reading 120 tok/s (256) and 111 tok/s (1024). NO kernel was tuned for this GPU yet.
- SERVING (done, same day): the Arc server backend only knew 27B / MoE / Qwen4 / Inkling. Added (kindi/arc/backend.py, arcverify.py): `ArcEngine` builds
  `bonsai.Model` when the qwen35 GGUF has `prism.hadamard.block_size`; `ArcBackend._read` drafts only if the model has an MTP head (Bonsai has none: plain decode);
  `kindi arc pack` gives Bonsai files their catalog id (bonsai-2b ...); `arcverify` has Bonsai rows (reference.json for 2b, reference-4b/9b/27b/bonsai25-27b.json
  for the others; uses bonsairun.gate, ctx 8192). Tested in the Kindi distro with a venv (/opt/kvenv: numpy<3 fastapi==0.115.6 uvicorn==0.32.1 Jinja2==3.1.4
  MarkupSafe==3.0.2): `python -m kindi arc pack GGUF /opt/pack`; `python -m kindi verify` -> `PASS: bonsai-2b on the Intel Arc engine (33 s)`;
  `python -m kindi serve --host 127.0.0.1 --port 8201` (env KINDI_PACK=/opt/pack KINDI_STATE_DIR=/opt/state KINDI_ARC_CACHE=/opt/kindi-cache KINDI_CTX=8192)
  -> /health ok, /v1/models, /v1/chat/completions answers coherently at ~38 tok/s (prompt 26 tokens in 0.52 s).
- Still to do: card detection (cards.py intel_cards, install.sh, install_arc.sh, install.ps1) for 0x7d51 under WSL2 (/dev/dxg), `kindi serve` on the Arc
  engine, the larger Bonsai models, MoE / Qwen4 engines (moe.cl, qwen4*.cl not ported), speed work.

## Kernel facts (for the port)
- 2-D block reads: 16 uses in attn.cl (7), kq.cl (6), moe.cl (1), ternary.cl (1). Replace with plain/`intel_sub_group_block_read*`.
- DPAS builtins: f16 k16 (29), bf16 k16 (13), i8 k32 (8). On Alchemist-generation XMX the DPAS sub-group width is 8, the kernels use 16
  (Xe2 width) -> layouts may need rework. UNVERIFIED for Arrow Lake: test with a newer ocloc.
- Reference/verification tests exist: kindi/arc/ktest.py, q4test.py, reftaps.py, ref.py, probe.py.

## Decision log / next steps
1. [done] Current compute-runtime + ocloc installed; kernels compile for 0x7d51 except for the 2-D block reads (see part 2).
2. [ternary.cl done; attn/kq/moe/qwen4/qwen4p next] Replace the 16 `intel_sub_group_2d_block_read*` calls (attn.cl 7, kq.cl 6, moe.cl 1, ternary.cl 1) with plain / sub-group block loads that
   reproduce the same register layouts (16b_32r16x1c = 32 rows x 16 cols of 16-bit, 'transform' = VNNI-packed, 'transpose' = transposed 32b).
   Validate each kernel against its reference (ktest.py, q4test.py, reftaps.py). Then add 0x7d51 to ze.IP (ip `arl-h`), cards.py INTEL_NAMES, install scripts.
3. Patch WSL2 detection (/dev/dxg) in install_arc.sh and cards.py.
4. Separate: fix or bypass the CUDA download for the CPU image (fallback path).
5. Expectation: iGPU shares ~100 GB/s system memory; token generation may not beat 16 CPU threads by much. Benchmark both.

## Step 5: host and install side (detection, model choice, installers)

- `kindi/cards.py`: `INTEL_NAMES[0x7d51]`, `INTEL_8WIDE`; under WSL2 (sysfs shows only vgem) a stdlib-only ctypes Level Zero
  probe (`_ze_intel_gpus`) lists the GPU, verdict `arc`. Tested in the Kindi distro: `python3 kindi/cards.py` shows
  "Intel Arc 140T (Arrow Lake-H) 0x7d51 ... wsl2 (Level Zero) supported".
- `tools/install_arc.sh`: accepts 0x7d51 (sysfs or WSL2 `/dev/dxg`; id from `KINDI_ARC_DID` or cards.py), skips the render-group and
  kernel 6.11 checks there, adds `--model bonsai-2b|4b|9b` (ctx 8192, ports 8121-8123), refuses the 16-wide models (a3b, ornith,
  inkling, qwen38-27b, qwen4) on 0x7d51. Tested in WSL: venv from scratch, pack, `kindi verify` -> PASS bonsai-2b (43 s)
  with `--no-service --yes`. The runtime install step (PPA) was NOT exercised on WSL2: the distro already had Intel's 26.x debs
  (`tools/arc140t/install-intel-runtime-wsl.sh`).
- `install.sh`: 0x7d51 recognised; WSL2 id via `KINDI_ARC_DID`; `--gpu arc` default model bonsai-2b on this GPU/WSL2.
- `install.ps1`: detects `VEN_8086&DEV_7D51`; with no NVIDIA/AMD it adds `--gpu arc` and skips the Docker setup (the Arc engine has no
  container; the stock CPU image build, with its CUDA download, is never reached). Only parse-checked, not run end to end.

## Step 6: Windows console listing

`tools/install_arc.sh` now merges its server (container = service name, port, model, ctx) into `~/.kindi/install.json`, the file
install.ps1's Console, status check and printed `OPENAI_BASE_URL` hint read (before, they found no server and fell back to port
8093). The Arc server is bonsai-2b on port 8121. install.sh's `--uninstall` still only knows Docker containers.

## Step 7: Intel GPU check before the WSL2 message (install.sh)

The Intel block (sysfs loop, WSL2 id from `KINDI_ARC_DID`, else the Level Zero probe in `kindi/cards.py` via `src_dir`) now runs
before the "WSL2: no GPU that Kindi can use" message, which is printed only when no Intel Arc GPU was found or `--gpu cpu` is set.
Tested in the Kindi distro with `--dry-run` (no env var): auto picks the Arc engine with a consistent message; `--gpu cpu` keeps the CPU wording.

## Step 8: Bonsai 4B and 9B (Arc 140T, WSL2, untuned kernels)

Files from `prism-ml/Ternary-Bonsai-2-{4B,9B}-gguf` (sha256 = catalog.py), gate with `kindi/reference-{4b,9b}.json`
(`bonsairun ... --ctx 4096 --speed 32 --prefill 256,1024`):

| model | gate | on card | decode | prefill (256 / 1024) |
|---|---|---|---|---|
| 2B | 192/192, 0 misses | 0.67 GB | 25.4 ms = 39.3 tok/s | 120 / 111 tok/s |
| 4B | 190/192, 2 near-tie, 0 hard | 1.37 GB | 50.7 ms = 19.7 tok/s | 45 / 44 tok/s |
| 9B | 165/165, 0 misses | 2.30 GB | 75.2 ms = 13.3 tok/s | 21 / 21 tok/s |

`tools/install_arc.sh --model bonsai-4b|bonsai-9b --no-service --yes`: `kindi verify` PASS for both (104 s, 186 s) with ctx 8192.
No code change was needed. Prefill is the slow part (compute-bound, load-bound kernels): the next step is speed work.

## Step 9: services (Arc 140T, WSL2)

Bonsai 9B (port 8123) and 4B (port 8122) installed as systemd user services (`kindi-arc-bonsai-9b`, `kindi-arc-bonsai-4b`) with
`tools/install_arc.sh --model bonsai-9b|bonsai-4b --yes` from an LF copy of the branch at `~/.kindi/src-arc140t` (the unit's PYTHONPATH).
Default ports: 2B 8121, 4B 8122, 9B 8123. Both can run at once; chat tested on each (9B 11.5 tok/s, 4B 16.6 tok/s through the API, kernels untuned).
Stopped from the Kindi Monitor, 4B tested alone: OK. Next target: Inkling-2-Mini (moe.cl and the attention/gemm kernels it uses are still 16-wide).

## CHECKPOINT (2026-12-13, before performance work)
State: everything below is committed and pushed (`fork/arc-140t-wsl2`). Resume from here after a freeze or restart.
- Works on the Arc 140T (0x7d51, WSL2): Bonsai 2B/4B/9B (ports 8121/8122/8123) and Inkling-2-Mini Q4_K_M (port 8115, ctx 4096, `KINDI_ARC_MEM_MB=19000`).
  All passed the reference gate (Bonsai 192/192, 190/192, 165/165; Inkling 523/528, 0 hard misses). Installers: `install.ps1` -> `install.sh --gpu arc` -> `tools/install_arc.sh --model ...`.
- Services (systemd user, distro Kindi, user fossj1): `kindi-arc-bonsai-4b`, `kindi-arc-bonsai-9b`, `kindi-arc-inkling` (the 2B unit is disabled). Run ONE large model at a time (Inkling uses ~17 GB of the shared memory).
  `systemctl --user stop/start kindi-arc-inkling` ; LF source copy used by the units: `~/.kindi/src-arc140t` (refresh after changing the branch).
- Needed for Inkling: open-files limit raised (install_arc.sh does it, unit has LimitNOFILE); `.wslconfig` memory=10GB (optional); close big Windows programs.
- Speed today (untuned): Bonsai 2B 39 tok/s decode, 4B 19.7, 9B 13.3; Inkling 8.8 tok/s decode, 38 tok/s prefill (1,456 tokens); prefill of Bonsai 21-120 tok/s.
- Open items: speed work (prefill GEMMs, attention scalar V loads, decode batching T=2..8 scales badly), smaller Inkling files (need IQ/Q2-3_K decode), 2D-block kernels still guarded out
  (gemmi/gemmc/gemmd/gemmbk/pf2/pf3), moe.cl-based Qwen3.6-A3B / Qwen4 / qwen4*.cl not tested here, `install.sh --uninstall` only knows Docker containers, upstream bug report (docs/dev/BUG-REPORT-kernel-cache-includes.md).
- Files: `docs/dev/ARC140T-PORT-NOTES.md`, `docs/dev/todo_make_inkling2_support.md`, `tools/arc140t/` (probes, memprobe, ik_pfdiff, ggufscan). Copies of the notes/todo/bug report are in the Kindi folder.
