"""Back-to-back launch cost of tiny kernels in a recorded in-order command list on the card (Arc 140T): the floor under any
kernel-per-op engine. python3 tools/arc140t/launch_gap.py   (PYTHONPATH = the repo)"""
import time
import numpy as np
from kindi.arc import ze
import os
dev = ze.Device()
CL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "kindi", "arc", "dory2.cl")
k = dev.build(CL, "-ze-opt-large-register-file")
x = dev.alloc(4 * 4096)
for n in (100, 400, 800):
    for name, groups, local, args in (("k_relu2 (1 group)", (1,), (256,), [x, 1]),
                                      ("k_relu2 (16 groups)", (16,), (256,), [x, 4096])):
        g = dev.graph()
        for _ in range(n):
            k.k_relu2.append(g.cl, groups, local, args)
        g.end()
        g.run(); dev.sync()
        t = time.perf_counter()
        for _ in range(5):
            g.run()
        dt = (time.perf_counter() - t) / 5
        print("%-22s %4d launches: %.2f ms per replay, %.1f us per launch" % (name, n, dt * 1e3, dt / n * 1e6))
