# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Critical-path trace for jgong5/ATOM#5151-#5153 (spike-only, instrumented copy).

Off unless COMPASS_TRACE_DIR is set. Then each process appends lines to
``<dir>/<pid>.trace``. Every time comes from the real ``time.time()``; LP code reads
the simulated clock only through ``compass.core.time_shim``, never ``time`` itself.

  P <t> <pid> <argv>                          the process's first line
  B <t> <addr>                                a connection bound (LP side)
  S <t> <addr> <kind> <t_req>                 a request about to be sent (LP side)
  R <t_call> <t_got> <addr> <G>               a reply taken (LP side)
  M <t0> <t1> <lp>                            a blocking wait in WrappedSocket.settle for
                                              released frames to arrive (message transport)
  Q <t_arr> <t_lock> <t_done> <addr> <kind> <t_req> [<addr>=<G> ...]
                                              a request served (CA side): arrived at submit,
                                              took the serve lock, replies put; the grants it made
  X <t> settle-patched                        WrappedSocket.settle is timed in this process
  O <t> <ident> <addr>                        thread <ident> sends <addr>'s requests (its clock owner);
                                              compass/core/_sample5153.py samples the stacks (<pid>.stk)

<addr> is the LP, or ``LP/member``, with blanks replaced by ``_``. Neither patched
module is in ATOM's digest (``atom_digest``): clock_transport is outside ``atom/``
and ``WrappedSocket`` is a ``COMPASS_ONLY`` name of compass/core/runtime.py.
The sampler is a daemon thread that reads ``sys._current_frames()`` for the clock-owner
threads only, so it takes the GIL briefly at each sample.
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
        self._f = open(os.path.join(d, f"{self.pid}.trace"), "a", buffering=1 << 20)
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
            except Exception:  # noqa: BLE001 - a trace never ends a run
                pass


def _out() -> _Out:
    o = _state["out"]
    if o is None or o.pid != os.getpid():
        o = _state["out"] = _Out(_DIR)
        # a forked child has no owners of its own
        _state["owners"] = {}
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


def _patch_runtime() -> None:
    """Time WrappedSocket.settle's blocking polls, once compass.core.runtime is loaded.
    The loop is HEAD's (ffdc08802) settle, with the poll timed."""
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
                if not any(self.rt.unread[c] for c in self.into):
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
            self._t5153 = _addr(lp, member)
            _out().write(f"B {_now():.6f} {self._t5153}\n")

        return __init__

    connection_cls.__init__ = wrap_init(connection_cls.__init__)
    here_cls.__init__ = wrap_init(here_cls.__init__)
    o_send, o_recv = connection_cls.send, connection_cls.recv

    def send(self, request):
        _patch_runtime()
        addr = getattr(self, "_t5153", "?")
        _owner(addr)
        _out().write(f"S {_now():.6f} {addr} {request[0]} {request[1]!r}\n")
        return o_send(self, request)

    def recv(self):
        t0 = _now()
        reply = o_recv(self)
        _out().write(
            f"R {t0:.6f} {_now():.6f} {getattr(self, '_t5153', '?')} {reply[0]!r}\n"
        )
        return reply

    connection_cls.send, connection_cls.recv = send, recv

    # ---- CA side ----
    o_sinit, o_submit, o_serve = server_cls.__init__, server_cls.submit, server_cls._serve

    def sinit(self, authority, endpoint, *a, **kw):
        o_sinit(self, authority, endpoint, *a, **kw)
        o_req = authority.on_request

        def on_request(*args, **kwargs):
            grants = o_req(*args, **kwargs)
            _tl.grants = grants
            return grants

        try:
            authority.on_request = on_request
        except Exception:  # noqa: BLE001 - then Q lines carry no grants
            pass

    def submit(self, address, frame):
        _tl.t_arr = _now()
        return o_submit(self, address, frame)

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
        grants = getattr(_tl, "grants", None) or ()
        made = " ".join(f"{_addr(g[0])}={g[1]!r}" for g in grants)
        _out().write(
            f"Q {t_arr:.6f} {t_lock:.6f} {t_done:.6f} {_addr(address)} "
            f"{request[0]} {request[1]!r} {made}\n"
        )

    server_cls.__init__, server_cls.submit, server_cls._serve = sinit, submit, _serve
