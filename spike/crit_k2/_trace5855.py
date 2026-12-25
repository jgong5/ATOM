# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Critical-path trace for jgong5/ATOM#5855 (spike-only, instrumented copy).

#5151's spike/sim_speed_m5/_trace5153.py (task-5151), adapted to cbc774a235: the
in-process connection (`_HereConnection`) is traced too, `WrappedSocket.settle` is
cbc774a235's loop with its poll timed, and each call says what it carried, so a call
that moved nothing can be told apart.

Off unless COMPASS_TRACE_DIR is set. Then each process appends lines to
``<dir>/<pid>.trace``. Every time is the real ``time.time()``.

  P <t> <pid> <argv>                     the process's first line
  B <t> <addr>                           a connection bound (LP side)
  S <t> <addr> <kind> <target> <daemon> <nlog> <nsteps> <first> <silent>
                                         a request about to be sent (LP side): its send log's
                                         length, the steps it reports (answered below a
                                         ceiling), the sends logged before its first step (all
                                         of them with no step: what the LP sent after the grant
                                         it took last), and how many steps no send followed
  R <t_call> <t_got> <addr> <G> <nrel> <ceiling>
                                         a reply taken (LP side): the grant, the messages it
                                         released, its ceiling (``-`` for none)
  M <t0> <t1> <addr>                     a blocking poll in WrappedSocket.settle for released
                                         frames not yet arrived (message transport)
  Q <t_arr> <t_lock> <t_done> <addr> <kind> <target> [<addr>=<G>:<nrel> ...]
                                         a request served (CA side): reached submit, took the
                                         serve lock, replies put; each grant it made
  O <t> <ident> <addr>                   thread <ident> sends <addr>'s requests (its clock owner)
  X <t> settle-patched                   WrappedSocket.settle is timed in this process

<addr> is the LP, or ``LP/member``, blanks replaced by ``_``. Neither patched module is
in ATOM's digest (``atom_digest``): both are under compass/core, outside ``atom/``.
"""

import os
import sys
import threading
import time

_DIR = os.environ.get("COMPASS_TRACE_DIR")
_now = time.time
_tl = threading.local()
_state = {"out": None, "runtime": False, "owners": {}}


class _Out:
    def __init__(self, d: str) -> None:
        os.makedirs(d, exist_ok=True)
        self.pid = os.getpid()
        path = os.path.join(d, f"{self.pid}.trace")
        self._f = open(path, "a", buffering=1 << 20)  # noqa: SIM115
        self._lock = threading.Lock()
        self._flushed = _now()
        self.write(f"P {_now():.6f} {self.pid} {' '.join(sys.argv)[:300]}\n")

    def write(self, line: str) -> None:
        with self._lock:
            self._f.write(line)
            t = _now()
            if t - self._flushed > 0.2:
                self._f.flush()
                self._flushed = t

    def flush(self) -> None:
        with self._lock:
            try:
                self._f.flush()
            except Exception:  # noqa: BLE001, S110 - a trace never ends a run
                pass


def _out() -> _Out:
    o = _state["out"]
    if o is None or o.pid != os.getpid():
        o = _state["out"] = _Out(_DIR)
        _state["owners"] = {}  # a forked child has no owners of its own
        _state["runtime"] = _state["runtime"] and "patched-in-parent"
    return o


def _owner(addr: str) -> None:
    ident = threading.get_ident()
    if _state["owners"].get(ident) == addr:
        return
    _state["owners"][ident] = addr
    _out().write(f"O {_now():.6f} {ident} {addr}\n")


def _flush() -> None:
    o = _state["out"]
    if o is not None and o.pid == os.getpid():
        o.flush()


def _addr(address, member=None) -> str:
    if isinstance(address, tuple):
        address, member = address[0], (address[1] if len(address) > 1 else None)
    name = f"{address}/{member}" if member else f"{address}"
    return name.replace(" ", "_")


def _f(x) -> str:
    return repr(float(x)) if x is not None else "-"


def _carried(request) -> str:
    """kind target daemon nlog nsteps first silent, from (kind, t, log, t_daemon, *extra); a
    request not of that shape is left for the connection to refuse, as without the trace.
    """
    try:
        return _carried_of(request)
    except Exception:  # noqa: BLE001 - never raise where the connection would not
        return "? - - 0 0 0 0"


def _carried_of(request) -> str:
    kind, t, log, t_daemon, *extra = request
    nlog = len(log) if log is not None else 0
    steps = extra[0] if extra and isinstance(extra[0], (list, tuple)) else ()
    marks = [s[3] for s in steps if len(s) > 3]
    first = marks[0] if marks else nlog
    after = marks[1:] + [nlog]
    silent = sum(1 for a, b in zip(marks, after) if b == a)
    return f"{kind} {_f(t)} {_f(t_daemon)} {nlog} {len(steps)} {first} {silent}"


def _released(reply) -> str:
    """G nrel ceiling of a reply (G, released, ...)."""
    try:
        return _released_of(reply)
    except Exception:  # noqa: BLE001 - a trace never ends a run
        return "nan -1 -"


def _released_of(reply) -> str:
    g, released = reply[0], (reply[1] if len(reply) > 1 else None)
    try:
        n = sum(len(v) for v in released.values()) if released else 0
    except Exception:  # noqa: BLE001
        n = -1
    c = getattr(released, "ceiling", None)
    return f"{_f(g)} {n} {_f(c)}"


def _patch_runtime() -> None:
    """Time WrappedSocket.settle's blocking polls, once compass.core.runtime is loaded.
    The loop is cbc774a235's settle, with the poll timed."""
    if _state["runtime"]:
        if _state["runtime"] == "patched-in-parent":
            _state["runtime"] = True
            _out().write(f"X {_now():.6f} settle-patched (inherited)\n")
        return
    m = sys.modules.get("compass.core.runtime")
    if m is None:
        return
    _state["runtime"] = True
    _out().write(f"X {_now():.6f} settle-patched\n")

    def settle(self) -> None:
        while True:
            self.pull()
            with self.rt.lock:
                if not any(self.rt.unread.get(c) for c in self.into):
                    return
            t0 = _now()
            self.raw.poll()
            _out().write(f"M {t0:.6f} {_now():.6f} {_addr(self.rt.me)}\n")

    m.WrappedSocket.settle = settle


def install(server_cls, connection_cls, here_cls) -> None:
    if not _DIR:
        return
    import atexit

    atexit.register(_flush)
    if hasattr(os, "register_at_fork"):
        os.register_at_fork(before=_flush)

    # ---- LP side ----
    def wrap_init(orig):
        def __init__(self, server, lp, member=None):
            orig(self, server, lp, member)
            self._t5855 = _addr(lp, member)
            _out().write(f"B {_now():.6f} {self._t5855}\n")

        return __init__

    def wrap_send(orig):
        def send(self, request):
            _patch_runtime()
            addr = getattr(self, "_t5855", "?")
            _owner(addr)
            _out().write(f"S {_now():.6f} {addr} {_carried(request)}\n")
            return orig(self, request)

        return send

    def wrap_recv(orig):
        def recv(self):
            t0 = _now()
            reply = orig(self)
            _out().write(
                f"R {t0:.6f} {_now():.6f} {getattr(self, '_t5855', '?')} {_released(reply)}\n"
            )
            return reply

        return recv

    for cls in (connection_cls, here_cls):
        cls.__init__ = wrap_init(cls.__init__)
        if "send" in cls.__dict__:
            cls.send = wrap_send(cls.__dict__["send"])
        if "recv" in cls.__dict__:
            cls.recv = wrap_recv(cls.__dict__["recv"])

    # ---- CA side ----
    o_sinit, o_serve = server_cls.__init__, server_cls._serve
    o_submit, o_here = server_cls.submit, server_cls._submit_here

    def sinit(self, authority, endpoint, *a, **kw):
        o_sinit(self, authority, endpoint, *a, **kw)
        o_req = authority.on_request

        def on_request(*args, **kwargs):
            grants = o_req(*args, **kwargs)
            _tl.grants = grants
            return grants

        try:
            authority.on_request = on_request
        except Exception:  # noqa: BLE001, S110 - then Q lines carry no grants
            pass

    def submit(self, address, frame):
        _tl.t_arr = _now()
        return o_submit(self, address, frame)

    def submit_here(self, address, message):
        _tl.t_arr = _now()
        return o_here(self, address, message)

    def _serve(self, address, request, slot):
        if request is None:
            return o_serve(self, address, request, slot)
        t_arr = getattr(_tl, "t_arr", None) or _now()
        _tl.t_arr = None
        with self._lock:
            t_lock = _now()
            _tl.grants = None
            try:
                o_serve(self, address, request, slot)
            finally:
                t_done = _now()
        made = []
        for g in getattr(_tl, "grants", None) or ():
            try:
                n = sum(len(v) for v in g[2].values()) if g[2] else 0
            except Exception:  # noqa: BLE001
                n = -1
            made.append(f"{_addr(g[0])}={_f(g[1])}:{n}")
        _out().write(
            f"Q {t_arr:.6f} {t_lock:.6f} {t_done:.6f} {_addr(address)} "
            f"{request[0]} {_f(request[1])} {' '.join(made)}\n"
        )

    server_cls.__init__, server_cls._serve = sinit, _serve
    server_cls.submit, server_cls._submit_here = submit, submit_here
