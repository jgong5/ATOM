# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Garbage collection timing for jgong5/ATOM#5151-#5153 (spike-only, instrumented copy; stdlib only).

Imported from compass/core/__init__.py. Off unless COMPASS_GC_DIR is set; then every process that imports compass
times each of its collections through ``gc.callbacks`` and appends, every 5 s, its cumulative counts and seconds by
generation to ``<dir>/<pid>.gc``:

  P <t> <pid> <argv>                         the process's first line
  G <t> <n0> <s0> <n1> <s1> <n2> <s2> <collected> <thread names of the last collections>

Times are the real ``time.time()``; ``<s?>`` are perf_counter seconds inside the collections (a collection stops
every thread of the process). gc5153.py differences two lines to a window.
"""

import gc
import os
import sys
import threading
import time

_DIR = os.environ.get("COMPASS_GC_DIR")
_pc = time.perf_counter
_N = [0, 0, 0]
_S = [0.0, 0.0, 0.0]
_GOT = [0]
_T0 = [0.0]
_WHO = {}


def _cb(phase, info):
    if phase == "start":
        _T0[0] = _pc()
        return
    g = info.get("generation", 0)
    _N[g] += 1
    _S[g] += _pc() - _T0[0]
    _GOT[0] += info.get("collected", 0)
    name = threading.current_thread().name
    _WHO[name] = _WHO.get(name, 0) + 1


def _writer(pid: int) -> None:
    os.makedirs(_DIR, exist_ok=True)
    with open(os.path.join(_DIR, f"{pid}.gc"), "a", buffering=1) as f:
        f.write(f"P {time.time():.3f} {pid} {' '.join(sys.argv)[:300]}\n")
        while os.getpid() == pid:
            time.sleep(5)
            who = ",".join(f"{k}:{v}" for k, v in sorted(_WHO.items(), key=lambda x: -x[1])[:3])
            f.write(f"G {time.time():.3f} {_N[0]} {_S[0]:.6f} {_N[1]} {_S[1]:.6f} {_N[2]} {_S[2]:.6f} {_GOT[0]} {who}\n")


def _start() -> None:
    gc.callbacks.append(_cb)
    threading.Thread(target=_writer, args=(os.getpid(),), name="gc5153", daemon=True).start()


if _DIR:
    _start()
