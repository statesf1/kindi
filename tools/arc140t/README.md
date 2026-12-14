# Arc 140T (Arrow Lake-H iGPU, PCI 0x7d51) feasibility tooling

Branch `arc-140t-wsl2`. See docs/dev/ARC140T-PORT-NOTES.md for the findings.

- install-intel-runtime-wsl.sh: installs Intel compute-runtime 26.44.40734.8 + IGC 2.43.9 in a WSL2 Ubuntu 24.04 distro (run as root).
- compile-check-with-stub.sh: compiles the kindi/arc kernels for 0x7d51 with stub2d.h (no-op 2-D block reads) prepended.
  Expects the kernels copied to /opt/cl. Feasibility only: stub2d.h must never ship.
