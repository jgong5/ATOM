# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Deterministic profile of one process's main thread for jgong5/ATOM#5151-#5153 (spike-only,
instrumented copy; stdlib only).

Imported from compass/core/__init__.py. Off unless COMPASS_PROF_DIR is set and the process's
command line contains COMPASS_PROF_MATCH (e.g. ``api_server``); then cProfile runs on the thread
that imports compass (the server's main thread, which runs its event loop), and a daemon thread
writes the profiler's cumulative entries every COMPASS_PROF_EVERY seconds (default 30) to
``<dir>/<pid>.<unix time>.pkl``: {"t": time.time(), "pid": pid, "stats": {key: (calls, total_s,
self_s)}}, key ``file:line:function`` (``~:0:<builtin>`` for a C function). ``prof5153.py``
differences two snapshots to a window. The sampler thread reads the entries while it holds the
GIL (``Profiler.getstats``), so each snapshot is consistent.
"""

import os
import sys
import threading
import time

_DIR = os.environ.get("COMPASS_PROF_DIR")
_MATCH = os.environ.get("COMPASS_PROF_MATCH", "")
_EVERY = float(os.environ.get("COMPASS_PROF_EVERY", "30") or 30)


def _key(code) -> str:
    if isinstance(code, str):
        return f"~:0:{code}"
    f = "/".join(code.co_filename.rsplit("/", 3)[-3:])
    return f"{f}:{code.co_firstlineno}:{code.co_qualname}"


def _snap(prof, pid: int) -> None:
    import pickle

    stats = {}
    for e in prof.getstats():
        k = _key(e.code)
        c, tt, it = stats.get(k, (0, 0.0, 0.0))
        stats[k] = (c + e.callcount, tt + e.totaltime, it + e.inlinetime)
    t = time.time()
    tmp = os.path.join(_DIR, f".{pid}.{t:.3f}.pkl")
    with open(tmp, "wb") as f:
        pickle.dump({"t": t, "pid": pid, "stats": stats}, f, protocol=4)
    os.rename(tmp, os.path.join(_DIR, f"{pid}.{t:.3f}.pkl"))


def _writer(prof, pid: int) -> None:
    while os.getpid() == pid:
        time.sleep(_EVERY)
        try:
            _snap(prof, pid)
        except Exception as e:  # never take the process down
            sys.stderr.write(f"_prof5153: {e!r}\n")


def _start() -> None:
    import cProfile

    os.makedirs(_DIR, exist_ok=True)
    prof = cProfile.Profile()
    prof.enable()
    pid = os.getpid()
    threading.Thread(target=_writer, args=(prof, pid), name="prof5153", daemon=True).start()


if _DIR and _MATCH and _MATCH in " ".join(sys.argv) and threading.current_thread() is threading.main_thread():
    _start()
