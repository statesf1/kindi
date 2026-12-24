# Notes for the upstream pull requests (ahtx/kindi)

## install_arc.sh: enable linger for the user service (branch arc140t-pr3-host-install)
- Problem: `tools/install_arc.sh` installs a systemd *user* service. With `Linger=no` the user manager, and the service with it, stops when the last session of that user closes. On WSL2 that is when the last terminal or `wsl.exe` call ends, so the server on 127.0.0.1 vanishes after the installer's terminal is closed (seen as "connection refused" a minute after a successful install). The script only printed a hint.
- Change: after enabling the service the script runs `loginctl enable-linger $USER` (falls back to `sudo -n`, then to printing the hint); it does nothing when linger is already on.
- Apply to the PR: cherry-pick the commit that edits `tools/install_arc.sh` (it lives on `arc140t-perf`) onto `arc140t-pr3-host-install`.

## Before opening any upstream PR
- Scrub the Linux username `fossj1` from `ARC140T-PORT-NOTES.md` and `docs/dev/todo_make_inkling2_support.md`.
- The kernel-cache include bug (`docs/dev/BUG-REPORT-kernel-cache-includes.md`) is a separate issue/PR (`arc140t-pr1-cache-key`).
