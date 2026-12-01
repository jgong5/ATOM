# SPDX-License-Identifier: MIT
"""``COMPASS_PP_IPC_STAMPS=1`` (opt-in; a real run recording its steps, #3720 item 59): each worker stamps its HIP
IPC pipeline stage boundary (`atom.distributed.pp_ipc`) on the host, monotonic ns on the clock of the step records,
and each recorded forward's step line carries what the boundary did inside that forward:

- ``t_ipc_send_ns``: `PPIpcSender.send`, entry and return. At its entry every model kernel of the forward is queued.
- ``t_ipc_recv_ns``: `PPIpcReceiver.recv`, entry and return. Its return is the post-recv launch start: the upstream's
  metadata received over gloo and its ready event waited on the stream.
- ``t_ipc_aux_ns``: `PPIpcReceiver.finish_aux` (the relayed aux block), entry and return.
- ``pp_ipc``: the forward's boundary events in call order, each a dict with ``ev``:

  - ``record``: `_Rotating.record`, an interprocess event recorded (``new``: it replaced the slot's event first);
  - ``wait``: `_Opened.wait`, a peer's event waited on a stream (``new``: a new handle opened first);
  - ``gloo``: `_recv_obj`, the blocking gloo receive of a recv's metadata or of a send's ack (the ring-full wait);
  - ``reap``: `_Retired.reap` at a send's or recv's entry, ``n`` = [items before, after]: each item dropped is a
    retired interprocess event destroyed;

  and ``end`` (``tx`` in a send, ``rx`` in a recv, ``aux`` in a finish_aux, None outside them), ``role`` (``ready``
  / ``aux_ready`` / ``consumed``: the end's attribute that owns the event), ``k`` (the slot), ``frame`` (the end's
  ordinal: a sender's ``sent`` at the send's entry, a receiver's count of recvs before this one), ``t`` [entry,
  return]. On a record or wait stamped by its replica (below), each sub-call too: a record's ``t_retire`` (the old
  event's `_Retired.add`: a fence record and a reap), ``t_create`` (``torch.cuda.Event(interprocess=True)`` and its
  ``ipc_handle()``: hipEventCreateWithFlags and hipIpcGetEventHandle) and ``t_rec`` (its ``record``:
  hipEventRecord); a wait's ``t_retire``, ``t_open`` (``torch.cuda.Event.from_ipc_handle``:
  hipIpcOpenEventHandle) and ``t_wait`` (``stream.wait_event``: hipStreamWaitEvent).
- ``pp_ipc_mode`` (on the first line that crossed the boundary): how each of `_Rotating.record` / `_Opened.wait`
  is stamped (``replica`` / ``wrap``).
- ``pp_ipc_dropped`` / ``pp_ipc_extra``: events past `MAX_EVENTS` in one forward / repeated send/recv/aux fields
  (the first is kept); ``pp_ipc_stale`` (set by the recorder): events found at a recorded forward's `run_model`
  entry, from before it, dropped.

Sub-call stamps need the call inside the method, so `_Rotating.record` and `_Opened.wait` are replaced by replicas:
the same statements in the same order on the same objects (``EVENT_USES`` and ``torch`` read from the module), with
a stamp between each two. A replica is used only while the method's source is the one it copies (`PINNED`, sha256
of ``inspect.getsource``); otherwise that method gets an entry/return wrapper calling the original, with no
sub-calls. Every other patch wraps the original with the same arguments and returns its result.

Off (the default) nothing of this is imported by the recorder and nothing is patched. On, `install` patches the
module's classes once (torch itself is never patched); the recorder takes each forward's stamps with `drain`. All
of a stage's boundary calls run on its runner's thread."""

from __future__ import annotations

import functools
import hashlib
import inspect
import os
import threading
import time

ENV = "COMPASS_PP_IPC_STAMPS"
#: Events kept a forward; more are counted (``pp_ipc_dropped``).
MAX_EVENTS = 256
#: sha256 of ``inspect.getsource`` of each method its replica copies (atom ea9d05e9f, digest 66015dd7).
PINNED = {
    "_Rotating.record": "267a92db85a0b314c99dc90ec5244e12f3ae6b673b90a7cd6e95ccef30472e9b",
    "_Opened.wait": "f1670aaa7a56475a7575d028c29fd2b4a329c2ca87a2d275bd5131951c78eda1",
}
ROLES = ("ready", "aux_ready", "consumed")

_tls = threading.local()
#: The current forward's stamps, until `drain`.
_BUF: dict = {"events": [], "fields": {}, "dropped": 0, "extra": 0}
#: (owner, name, original) for every attribute patched, in order.
_PATCHED: list = []
#: How each replicable method is stamped ("replica" / "wrap"), once patched; reported once (`drain`).
_MODE: dict = {}
_REPORTED: list = [False]
#: Recvs per receiver (by id): its frame ordinal.
_FRAMES: dict = {}


def on() -> bool:
    return os.environ.get(ENV) == "1"


def _now() -> int:
    return time.monotonic_ns()


def _depth() -> int:
    return getattr(_tls, "depth", 0)


def _event(ev: str, obj, k) -> dict:
    """A new event of `obj` (an event set of the current end, or None) on slot `k`, opened now."""
    end = getattr(_tls, "end", None)
    role = None
    if end is not None and obj is not None:
        for name in ROLES:
            if getattr(end[1], name, None) is obj:
                role = name
                break
    return {"ev": ev, "end": None if end is None else end[0], "role": role, "k": k,
            "frame": None if end is None else end[2], "new": False, "t": [_now(), None]}


def _push(event: dict) -> None:
    if len(_BUF["events"]) < MAX_EVENTS:
        _BUF["events"].append(event)
    else:
        _BUF["dropped"] += 1


def _field(key: str, pair: list) -> None:
    if key in _BUF["fields"]:
        _BUF["extra"] += 1
    else:
        _BUF["fields"][key] = pair


def drain() -> dict:
    """The stamps since the last drain, as step-line fields (empty when there were none), and a fresh buffer."""
    global _BUF
    buf, _BUF = _BUF, {"events": [], "fields": {}, "dropped": 0, "extra": 0}
    out = dict(buf["fields"])
    if buf["events"]:
        out["pp_ipc"] = buf["events"]
    if out.keys() & {"t_ipc_send_ns", "t_ipc_recv_ns", "t_ipc_aux_ns"} and not _REPORTED[0] and _MODE:
        # On the first forward that crossed the boundary (not on stale stamps a recorder drops).
        out["pp_ipc_mode"] = dict(_MODE)
        _REPORTED[0] = True
    if buf["dropped"]:
        out["pp_ipc_dropped"] = buf["dropped"]
    if buf["extra"]:
        out["pp_ipc_extra"] = buf["extra"]
    return out


# ---- replicas (the method's statements, stamped between) -----------------------------------------------------


def _record_replica(mod):
    """`_Rotating.record` of `mod`, stamped at each sub-call."""

    def record(self, k: int, stream):
        ev = _event("record", self, k)
        _tls.depth = _depth() + 1
        try:
            handle = None
            if self.events[k] is None or self.uses[k] >= mod.EVENT_USES:
                ev["new"] = True
                if self.events[k] is not None:
                    t0 = _now()
                    self.retired.add(self.events[k], stream)
                    ev["t_retire"] = [t0, _now()]
                t0 = _now()
                self.events[k] = mod.torch.cuda.Event(interprocess=True, enable_timing=False)
                self.uses[k] = 0
                self.created += 1
                handle = bytes(self.events[k].ipc_handle())
                ev["t_create"] = [t0, _now()]
            t0 = _now()
            self.events[k].record(stream)
            ev["t_rec"] = [t0, _now()]
            self.uses[k] += 1
            return handle
        finally:
            _tls.depth -= 1
            ev["t"][1] = _now()
            _push(ev)

    record._compass_ipc = "replica"
    return record


def _wait_replica(mod):
    """`_Opened.wait` of `mod`, stamped at each sub-call."""

    def wait(self, k: int, handle, stream) -> None:
        ev = _event("wait", self, k)
        _tls.depth = _depth() + 1
        try:
            if handle is not None:
                ev["new"] = True
                if self.events[k] is not None:
                    # This stream's waits on it are all queued already.
                    t0 = _now()
                    self.retired.add(self.events[k], stream)
                    ev["t_retire"] = [t0, _now()]
                t0 = _now()
                self.events[k] = mod.torch.cuda.Event.from_ipc_handle(self.device, handle)
                ev["t_open"] = [t0, _now()]
            t0 = _now()
            stream.wait_event(self.events[k])
            ev["t_wait"] = [t0, _now()]
        finally:
            _tls.depth -= 1
            ev["t"][1] = _now()
            _push(ev)

    wait._compass_ipc = "replica"
    return wait


# ---- wrappers (the original called with the same arguments) ----------------------------------------------------


def _record_wrap(fn):
    """`_Rotating.record`, stamped at entry and return only."""

    @functools.wraps(fn)
    def record(self, k, stream):
        ev = _event("record", self, k)
        _tls.depth = _depth() + 1
        try:
            handle = fn(self, k, stream)
            ev["new"] = handle is not None
            return handle
        finally:
            _tls.depth -= 1
            ev["t"][1] = _now()
            _push(ev)

    record._compass_ipc = "wrap"
    return record


def _wait_wrap(fn):
    """`_Opened.wait`, stamped at entry and return only."""

    @functools.wraps(fn)
    def wait(self, k, handle, stream):
        ev = _event("wait", self, k)
        ev["new"] = handle is not None
        _tls.depth = _depth() + 1
        try:
            return fn(self, k, handle, stream)
        finally:
            _tls.depth -= 1
            ev["t"][1] = _now()
            _push(ev)

    wait._compass_ipc = "wrap"
    return wait


def _reap(fn):
    """`_Retired.reap`: stamped when called on its own (a send's or recv's entry), not inside a record or wait."""

    @functools.wraps(fn)
    def reap(self):
        if _depth() > 0:
            return fn(self)
        ev = _event("reap", None, None)
        before = len(self.items)
        try:
            return fn(self)
        finally:
            ev["n"] = [before, len(self.items)]
            ev["t"][1] = _now()
            _push(ev)

    return reap


def _gloo(fn):
    """`_recv_obj`: the blocking gloo receive, stamped."""

    @functools.wraps(fn)
    def _recv_obj(src, group):
        ev = _event("gloo", None, None)
        try:
            return fn(src, group)
        finally:
            ev["t"][1] = _now()
            _push(ev)

    return _recv_obj


def _end(fn, name: str, key: str, frame_of):
    """A boundary end's call (`send` / `recv` / `finish_aux`): the end known to the thread while it runs, its
    entry and return kept as `key`."""

    @functools.wraps(fn)
    def call(self, *args, **kwargs):
        t0 = _now()
        prev = getattr(_tls, "end", None)
        _tls.end = (name, self, frame_of(self))
        try:
            return fn(self, *args, **kwargs)
        finally:
            _tls.end = prev
            _field(key, [t0, _now()])

    return call


def _sent(self):
    return getattr(self, "sent", None)


def _next_frame(self):
    n = _FRAMES.get(id(self), 0)
    _FRAMES[id(self)] = n + 1
    return n


def _last_frame(self):
    return _FRAMES.get(id(self), 0) - 1


# ---- install -------------------------------------------------------------------------------------------------


def _source_sha(fn):
    try:
        return hashlib.sha256(inspect.getsource(fn).encode()).hexdigest()
    except (OSError, TypeError):
        return None


def _set(owner, name, wrapper) -> None:
    _PATCHED.append((owner, name, owner.__dict__[name]))
    setattr(owner, name, wrapper)


def patch(mod, pinned=None) -> dict:
    """Patch pp_ipc module `mod` once; how each replicable method is stamped. `pinned` replaces `PINNED`
    (tests)."""
    if _PATCHED:
        return dict(_MODE)
    pinned = PINNED if pinned is None else pinned
    for owner, name, replica, wrap in ((mod._Rotating, "record", _record_replica, _record_wrap),
                                       (mod._Opened, "wait", _wait_replica, _wait_wrap)):
        key = f"{owner.__name__}.{name}"
        original = owner.__dict__[name]
        if _source_sha(original) == pinned.get(key):
            _set(owner, name, replica(mod))
            _MODE[key] = "replica"
        else:
            _set(owner, name, wrap(original))
            _MODE[key] = "wrap"
    _set(mod._Retired, "reap", _reap(mod._Retired.__dict__["reap"]))
    _set(mod.PPIpcSender, "send", _end(mod.PPIpcSender.__dict__["send"], "tx", "t_ipc_send_ns", _sent))
    _set(mod.PPIpcReceiver, "recv", _end(mod.PPIpcReceiver.__dict__["recv"], "rx", "t_ipc_recv_ns", _next_frame))
    _set(mod.PPIpcReceiver, "finish_aux",
         _end(mod.PPIpcReceiver.__dict__["finish_aux"], "aux", "t_ipc_aux_ns", _last_frame))
    # `send` and `recv` call it by its module global.
    _PATCHED.append((mod, "_recv_obj", mod._recv_obj))
    mod._recv_obj = _gloo(mod._recv_obj)
    return dict(_MODE)


def install(record=None, mod=None) -> bool:
    """Under `ENV`, patch ATOM's `atom.distributed.pp_ipc` (or `mod`) so each worker's boundary calls are stamped
    for its step lines; False when off, and then nothing is imported or patched. `record` (the parity record's
    root) is accepted for symmetry with the other recorders: the stamps go on the step lines."""
    if not on():
        return False
    if mod is None:
        from atom.distributed import pp_ipc as mod
    patch(mod)
    return True


def _reset() -> None:
    """Undo every patch and empty the buffer (tests)."""
    global _BUF
    for owner, name, original in reversed(_PATCHED):
        setattr(owner, name, original)
    _PATCHED.clear()
    _MODE.clear()
    _FRAMES.clear()
    _REPORTED[0] = False
    _BUF = {"events": [], "fields": {}, "dropped": 0, "extra": 0}
    _tls.__dict__.clear()
