# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Stack sampler for jgong5/ATOM#5855, #5151's (spike/sim_speed_m5/_sample5153.py on task-5151) unchanged but its names (spike-only, instrumented copy; stdlib only).

Imported from compass/core/__init__.py, so it runs in every process that imports compass,
LPs and the processes they hand work to (model runners) alike. Off unless both
COMPASS_TRACE_DIR and COMPASS_TRACE_HZ are set; then a daemon thread samples every other
thread's Python stack at COMPASS_TRACE_HZ and appends to ``<dir>/<pid>.stk``:

  P <t> <pid> <ppid> <argv>      the process's first line
  D <sid> <stack>                stack id: root;...;leaf, each frame dir/file.py:function
  K <t> <ident> <sid>            one sample of thread <ident>
  C <t> <cpu_s>                  the process's CPU seconds so far (time.process_time), once a second

Times are the real ``time.time()``. A forked child starts its own sampler and file.
"""

import os
import sys
import threading
import time

_DIR = os.environ.get("COMPASS_TRACE_DIR")
_HZ = float(os.environ.get("COMPASS_TRACE_HZ", "0") or 0)
_now = time.time


def _sample() -> None:
    pid, me = os.getpid(), threading.get_ident()
    os.makedirs(_DIR, exist_ok=True)
    f = open(os.path.join(_DIR, f"{pid}.stk"), "a", buffering=1 << 20)  # noqa: SIM115
    f.write(f"P {_now():.6f} {pid} {os.getppid()} {' '.join(sys.argv)[:300]}\n")
    stacks, period, flushed, cpu_at = {}, 1.0 / _HZ, _now(), 0.0
    while os.getpid() == pid:
        time.sleep(period)
        t = _now()
        out = []
        if t - cpu_at >= 1.0:  # the process's own CPU seconds, all threads
            out.append(f"C {t:.6f} {time.process_time():.6f}\n")
            cpu_at = t
        for ident, frame in sys._current_frames().items():
            if ident == me:
                continue
            parts = []
            while frame is not None and len(parts) < 48:
                co = frame.f_code
                parts.append(
                    f"{'/'.join(co.co_filename.rsplit('/', 2)[-2:])}:{co.co_name}"
                )
                frame = frame.f_back
            key = ";".join(reversed(parts)).replace(" ", "_")
            sid = stacks.get(key)
            if sid is None:
                sid = stacks[key] = len(stacks)
                out.append(f"D {sid} {key}\n")
            out.append(f"K {t:.6f} {ident} {sid}\n")
        f.write("".join(out))
        if t - flushed > 0.2:
            f.flush()
            flushed = t


def _start() -> None:
    threading.Thread(target=_sample, name="sample5855", daemon=True).start()


if _DIR and _HZ > 0:
    _start()
    if hasattr(os, "register_at_fork"):
        os.register_at_fork(after_in_child=_start)
