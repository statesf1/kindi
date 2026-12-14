# Likely upstream bug report: the Arc kernel cache key ignores `#include`d files

Status: found and fixed on branch `arc-140t-wsl2` (commit `2dd9b1b`, `kindi/arc/ze.py`). Intended for the general project (ahtx/kindi): file this
upstream with the patch below. Not specific to the Arc 140T port.

## Summary
`kindi/arc/ze.py` `compile_cl()` names its cached binary by `sha256(main .cl file text + options + device id + ocloc version)`. Kernel files include
others (`inkling.cl` -> `moe.cl` -> `kq.cl`; `qwen35.cl`, `qwen4*.cl` and others include `kq.cl`). Editing an included file does not change the key of
the file that includes it, so the cache keeps serving a binary built from the OLD included source. No error, no warning: the kernels simply run stale code.

## Impact
- Anyone editing `kq.cl` or `moe.cl` in a source checkout (developers, anyone with a patched tree, a changed `-D` default that lives in an included file) can get binaries that do not match
  the source, for every module whose main file is unchanged.
- It cost a long debugging detour here: after porting `gemmb_q80` (in `moe.cl`) the unit test `moetest` (which compiles `moe.cl` itself, so a fresh key) passed, while the full
  model through `inkling.cl` (stale key) produced wrong results from the first layer (relative error ~1.0). `iktest` (also `inkling.cl`) did not run that kernel and passed.
- Released prebuilt binaries are keyed separately (`ship_key`) and are not affected; a user who builds from source with `ocloc` is.

## Reproduce
1. Build any module that includes another file, e.g. `dev.build("kindi/arc/inkling.cl")`.
2. Change a kernel in `kindi/arc/moe.cl` or `kq.cl` (e.g. make `gemmb_q80` return zeros).
3. Build `inkling.cl` again with the same options: the cache hit returns the old binary; the edit has no effect. (Building `moe.cl` directly does pick it up.)

## Fix (in `compile_cl`)
Hash the main file followed by every file it `#include "..."`s, recursively (each once), instead of the main file alone:

```python
def _included(path, seen=None):
    seen = set() if seen is None else seen
    full = os.path.abspath(path)
    if full in seen:
        return b""
    seen.add(full)
    src = open(full, "rb").read()
    out = src
    for ln in src.splitlines():
        t = ln.strip()
        if t.startswith(b"#include") and t.count(b'"') >= 2:
            inc = os.path.join(os.path.dirname(full), t.split(b'"')[1].decode())
            if os.path.exists(inc):
                out += b"\0" + _included(inc, seen)
    return out

# in compile_cl:   h = hashlib.sha256(_included(path) + options.encode() + b"%x" % device_id + _ocloc_version().encode()).hexdigest()
```
The shipped-binary key (`ship_key(src, options, ip)`) is deliberately unchanged so released binaries still resolve. One-time effect: existing local caches miss once and rebuild.

## Also worth checking upstream
- `kindi/arc/prebuild.py --ship` should key shipped binaries on the included files too (otherwise a release could ship a binary whose key matches a different `kq.cl`).
- A test: build, edit an included file, build again, expect a different binary.
