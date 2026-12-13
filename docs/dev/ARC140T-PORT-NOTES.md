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
- Remaining files with the SIMD16 DPAS / 2-D reads: attn.cl, moe.cl, qwen4.cl, qwen4p.cl.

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
