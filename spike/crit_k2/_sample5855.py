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

With COMPASS_TRACE_WRAP set (comma-separated ``module:Qual.name``), each named sync callable is
wrapped, once its module is imported, to count its calls and their wall time by thread, written
once a second, cumulative (the sampler's GIL-bound samples over-weight a call that releases the
GIL often, such as a socket write; these are exact):

  W <t> <ident> <name> <calls> <seconds>
"""

import functools
import os
import sys
import threading
import time

_DIR = os.environ.get("COMPASS_TRACE_DIR")
_HZ = float(os.environ.get("COMPASS_TRACE_HZ", "0") or 0)
_WRAP = [w for w in os.environ.get("COMPASS_TRACE_WRAP", "").split(",") if ":" in w]
_now = time.time
_pc = time.perf_counter
# (name, ident) -> [calls, seconds]
_ACC = {}
_wrapped = set()


def _wrap_one(spec: str) -> bool:
    mod_name, qual = spec.split(":", 1)
    mod = sys.modules.get(mod_name)
    if mod is None:
        return False
    *path, attr = qual.split(".")
    owner = mod
    for p in path:
        owner = getattr(owner, p, None)
        if owner is None:
            return False
    fn = getattr(owner, attr, None)
    if fn is None:
        return False
    name = qual

    @functools.wraps(fn)
    def timed(*a, **k):
        t0 = _pc()
        try:
            return fn(*a, **k)
        finally:
            key = (name, threading.get_ident())
            acc = _ACC.get(key)
            if acc is None:
                acc = _ACC[key] = [0, 0.0]
            acc[0] += 1
            acc[1] += _pc() - t0

    setattr(owner, attr, timed)
    return True


def _install_wraps() -> None:
    for spec in _WRAP:
        if spec not in _wrapped:
            try:
                if _wrap_one(spec):
                    _wrapped.add(spec)
            except Exception:  # noqa: BLE001 - a wrap never ends a run
                _wrapped.add(spec)  # unwrappable: never retried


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
            if len(_wrapped) < len(_WRAP):
                _install_wraps()
            for (name, ident), (calls, secs) in list(_ACC.items()):
                out.append(f"W {t:.6f} {ident} {name} {calls} {secs:.6f}\n")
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
