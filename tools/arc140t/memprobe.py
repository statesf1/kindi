#!/usr/bin/env python3
"""How much memory can the Arc 140T (shared with the system) really use? Level Zero through ctypes, no numpy.

    python3 memprobe.py MODE [--cap-gib N] [--chunk-mib M] [--min-avail-gib G] [--no-touch] [--hold-s S] [--relaxed]

MODE: device | host | shared. Allocates CHUNK MiB at a time and TOUCHES each chunk (a GPU fill; the CPU for host/shared memory too),
because Windows may commit the pages only when they are used. Stops at the first failure, at the CAP, or when the WSL VM's
MemAvailable falls below --min-avail-gib (default 1.5): a freeze of the PC is worse than a short probe. Each step is printed
and flushed (a line per chunk), so after a freeze the last line says how far it got. Run each MODE in its own process.
"""
import ctypes, os, sys, time

P, U32, U64 = ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64
GiB = 1 << 30


class DevProps(ctypes.Structure):          # ze_device_properties_t (kindi/arc/ze.py)
    _fields_ = [("stype", ctypes.c_int), ("pNext", P), ("type", ctypes.c_int), ("vendorId", U32), ("deviceId", U32),
                ("flags", U32), ("subdeviceId", U32), ("coreClockRate", U32), ("maxMemAllocSize", U64),
                ("maxHardwareContexts", U32), ("maxCommandQueuePriority", U32), ("numThreadsPerEU", U32),
                ("physicalEUSimdWidth", U32), ("numEUsPerSubslice", U32), ("numSubslicesPerSlice", U32),
                ("numSlices", U32), ("timerResolution", U64), ("timestampValidBits", U32),
                ("kernelTimestampValidBits", U32), ("uuid", ctypes.c_uint8 * 16), ("name", ctypes.c_char * 256)]


class Desc(ctypes.Structure):
    _fields_ = [("stype", ctypes.c_int), ("pNext", P), ("flags", U32)]


class MemDesc(ctypes.Structure):
    _fields_ = [("stype", ctypes.c_int), ("pNext", P), ("flags", U32), ("ordinal", U32)]


class QueueDesc(ctypes.Structure):
    _fields_ = [("stype", ctypes.c_int), ("pNext", P), ("ordinal", U32), ("index", U32), ("flags", U32),
                ("mode", ctypes.c_int), ("priority", ctypes.c_int)]


def meminfo():
    d = {}
    for ln in open("/proc/meminfo"):
        k, v = ln.split(":")
        d[k] = int(v.split()[0]) * 1024
    return d


def main():
    a = sys.argv[1:]
    if not a or a[0] not in ("device", "host", "shared"):
        print(__doc__); return 2
    mode = a[0]
    def opt(name, default):
        return type(default)(a[a.index(name) + 1]) if name in a else default
    cap = int(opt("--cap-gib", 12.0) * GiB); chunk = int(opt("--chunk-mib", 512) * (1 << 20))
    min_avail = int(opt("--min-avail-gib", 1.5) * GiB); touch = "--no-touch" not in a; relaxed = "--relaxed" in a
    L = ctypes.CDLL(os.environ.get("KINDI_ZE_LIB", "libze_loader.so.1"))
    def ck(r, what):
        if r != 0:
            raise RuntimeError("%s: 0x%x" % (what, r & 0xffffffff))
    ck(L.zeInit(U32(1)), "zeInit")
    n = U32(0); ck(L.zeDriverGet(ctypes.byref(n), None), "zeDriverGet")
    drivers = (P * n.value)(); ck(L.zeDriverGet(ctypes.byref(n), drivers), "zeDriverGet")
    dev = drv = None
    for d in drivers:
        m = U32(0); L.zeDeviceGet(P(d), ctypes.byref(m), None)
        devs = (P * m.value)(); L.zeDeviceGet(P(d), ctypes.byref(m), devs)
        for v in devs:
            pr = DevProps(); pr.stype = 3; L.zeDeviceGetProperties(P(v), ctypes.byref(pr))
            if pr.type == 1 and pr.vendorId == 0x8086 and dev is None:
                drv, dev, props = P(d), P(v), pr
    if dev is None:
        print("no Intel GPU"); return 1
    print("device %s 0x%04x, maxMemAllocSize %.2f GiB; mode=%s cap=%.1f GiB chunk=%d MiB touch=%s; WSL MemTotal %.1f GiB, MemAvailable %.1f GiB"
          % (props.name.decode(), props.deviceId, props.maxMemAllocSize / GiB, mode, cap / GiB, chunk >> 20, touch,
             meminfo()["MemTotal"] / GiB, meminfo()["MemAvailable"] / GiB), flush=True)
    ctx = P(); cd = Desc(0xD, None, 0); ck(L.zeContextCreate(drv, ctypes.byref(cd), ctypes.byref(ctx)), "zeContextCreate")
    qd = QueueDesc(0xE, None, 0, 0, 2, 2, 0); lst = P()
    ck(L.zeCommandListCreateImmediate(ctx, dev, ctypes.byref(qd), ctypes.byref(lst)), "zeCommandListCreateImmediate")
    zero = ctypes.c_uint8(0x5A)
    ptrs = []; total = 0; t0 = time.time(); stop = "cap reached"
    while total + chunk <= cap:
        av = meminfo()["MemAvailable"]
        if av < min_avail:
            stop = "WSL MemAvailable %.2f GiB < %.2f" % (av / GiB, min_avail / GiB); break
        p = P(); dd = MemDesc(0x15, None, 0, 0); hd = Desc(0x16, None, 0)
        if relaxed:   # ze_relaxed_allocation_limits_exp_desc_t (ZE_STRUCTURE_TYPE 0x00020001, flag MAX_SIZE = 1): one allocation above maxMemAllocSize
            rx = Desc(0x00020001, None, 1); dd.pNext = ctypes.cast(ctypes.pointer(rx), P)
        if mode == "device":
            r = L.zeMemAllocDevice(ctx, ctypes.byref(dd), ctypes.c_size_t(chunk), ctypes.c_size_t(4096), dev, ctypes.byref(p))
        elif mode == "host":
            r = L.zeMemAllocHost(ctx, ctypes.byref(hd), ctypes.c_size_t(chunk), ctypes.c_size_t(4096), ctypes.byref(p))
        else:
            r = L.zeMemAllocShared(ctx, ctypes.byref(dd), ctypes.byref(hd), ctypes.c_size_t(chunk), ctypes.c_size_t(4096), dev, ctypes.byref(p))
        if r != 0:
            stop = "alloc failed 0x%x" % (r & 0xffffffff); break
        ptrs.append(p)
        if touch:
            r = L.zeCommandListAppendMemoryFill(lst, p, ctypes.byref(zero), ctypes.c_size_t(1), ctypes.c_size_t(chunk), None, U32(0), None)
            if r == 0:
                r = L.zeCommandListHostSynchronize(lst, U64(60 * 10**9))
            if r != 0:
                stop = "GPU fill failed 0x%x" % (r & 0xffffffff); total += chunk; break
            if mode != "device":
                ctypes.memset(p.value, 0x33, chunk)
        total += chunk
        mi = meminfo()
        print("%6.2f GiB ok  (%.1fs)  WSL avail %.2f GiB" % (total / GiB, time.time() - t0, mi["MemAvailable"] / GiB), flush=True)
    print("RESULT mode=%s allocated %.2f GiB (%d x %d MiB): %s" % (mode, total / GiB, len(ptrs), chunk >> 20, stop), flush=True)
    hold = opt("--hold-s", 0)
    if hold:
        print("HOLDING %d s (read the Windows free memory now)" % hold, flush=True); time.sleep(hold)
    for p in ptrs:
        L.zeMemFree(ctx, p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
