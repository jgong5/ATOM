# SPDX-License-Identifier: MIT
"""``COMPASS_PP_IPC_REAP=1`` (opt-in, needs ``COMPASS_PP_IPC_STAMPS=1``; a real run recording its steps, #3720 item
60): every retired interprocess event of the HIP IPC stage boundary (`atom.distributed.pp_ipc`) is stamped on the
host where it is destroyed, as one more `pp_ipc_stamps` event on the step lines.

Where the last reference goes (pp_ipc at atom ea9d05e9f, digest 66015dd7). `_Retired.add` keeps each replaced event
with a fence recorded behind it; `_Retired.reap`, called at `PPIpcSender.send` / `PPIpcReceiver.recv` entry and inside
`add`, is::

    self.items = [(e, f) for e, f in self.items if not f.query()]
    while len(self.items) > _RETIRED_MAX:
        self.items.pop(0)[1].synchronize()

The first statement queries every fence once, in list order; its assignment then frees the old list, and CPython
frees a list's items last to first and a tuple's last to first: each dropped pair loses its fence, then its event,
the last pair first (``THCPEvent_dealloc``: ``hipEventDestroy``, the GIL released around it). In the overflow loop
the subscript frees the popped pair: its event is destroyed BEFORE the fence's ``synchronize``, the fence after it.

The replica of `reap` (used only while its source is the pinned one) makes the same calls on the same objects in
the same order: every fence queried once, in list order; the kept pairs assigned; the dropped pairs freed last to
first, fence then event; on overflow the event freed, the fence synchronized, the fence freed. It holds each dropped
pair alone and frees each object with ``del``, a host stamp on either side; nothing else runs between them but the
stamps and the device probe below (no sync; nothing is recorded on any stream).

Each destroyed pair is one ``pp_ipc`` event ``destroy``:

- ``end`` / ``frame``: where it is destroyed, as on every pp_ipc event; ``at``: ``reap`` (a send's or recv's own
  reap), ``add`` (the reap inside `_Retired.add`: inside a record or wait that replaced an event) or ``max`` (the
  overflow loop); ``i`` [position, count] among the pairs the same reap freed, in free order;
- ``role`` / ``k``: the destroyed event's own role and slot; ``of``: its retirement, {``end``, ``frame``, ``t`` (host
  ns at `_Retired.add` entry), ``kind``: ``created`` (this process's `_Rotating` event) or ``opened`` (a peer's
  handle, `_Opened`)}, or None when it was retired outside a stamped end;
- ``t`` [entry, return]; ``t_fence`` / ``t_event``: the ``del`` of the fence / of the interprocess event; on overflow
  ``t_sync``: the fence's ``synchronize``;
- ``dev`` [at entry, at return] (only inside a recorded forward's model call): the device probe, a non-blocking
  ``query()`` of that forward's launch event (handed over by the recorder with `note_forward`, held by weak
  reference only, so no event lives longer): true once the device ran everything queued before the forward's
  ``run_model``; ``dev_t``: that forward's ``t_launch_event_ns``. Its host cost is ``t_fence[0] - t[0]`` (entry) and
  ``t[1] - t_event[1]`` (return).

A standalone reap's own ``reap`` event (as `pp_ipc_stamps` writes it) also gets ``t_query``: its fence queries.
``pp_ipc_mode`` names ``_Retired.reap``: ``replica``, or ``wrap`` when the source differs (then nothing of this is
patched and item 59's reap stamps stay as they are).

Off (``COMPASS_PP_IPC_REAP`` unset or 0) the recorder does not import this module and nothing of it is patched:
item 59's stamps are unchanged. Any other value, and 1 without ``COMPASS_PP_IPC_STAMPS=1``, is refused (`install`
raises). All of a stage's boundary calls run on its runner's thread."""

from __future__ import annotations

import functools
import os
import weakref

from atom.compass.parity import pp_ipc_stamps as S

ENV = "COMPASS_PP_IPC_REAP"
#: sha256 of ``inspect.getsource`` of the method the replica copies (atom ea9d05e9f, digest 66015dd7).
PINNED = {"_Retired.reap": "fa1f95cf704cd5f71db152273194e5c9a738bca1f1e70409e6601e52017ff22a"}

#: (owner, name, original) for every attribute patched, in order.
_PATCHED: list = []
_DONE: list = [False]
#: Each retired event's retirement, by id until it is destroyed: (role, k, end, frame, t, kind).
_ORIGIN: dict = {}
#: The device probe: [weak reference to the recorded forward's launch event, its t_launch_event_ns] while that
#: forward's model call runs, else [None, None].
_PROBE: list = [None, None]


def switch() -> bool:
    """`ENV` read: True for 1, False unset or 0; refused (ValueError) for any other value, and for 1 without
    ``COMPASS_PP_IPC_STAMPS=1``."""
    value = os.environ.get(ENV, "")
    if value in ("", "0"):
        return False
    if value != "1":
        raise ValueError(f"{ENV}={value!r} is refused: 1 (on), or unset / 0 (off)")
    if os.environ.get(S.ENV) != "1":
        raise ValueError(f"{ENV}=1 is refused without {S.ENV}=1: the destroys go on its step lines")
    return True


def note_forward(event, t_ns=None) -> None:
    """The recorder: at a recorded forward's ``run_model`` entry, its launch event (kept by weak reference only) and
    that event's ``t_launch_event_ns``; at its return, None."""
    if event is None:
        _PROBE[0] = _PROBE[1] = None
        return
    try:
        _PROBE[0] = weakref.ref(event)
    except TypeError:
        _PROBE[0] = None
    _PROBE[1] = t_ns


def _probe():
    """The probe event's non-blocking ``query()``, or None without one."""
    ref = _PROBE[0]
    event = None if ref is None else ref()
    if event is None:
        return None
    try:
        return bool(event.query())
    except Exception:  # noqa: BLE001  the stamps never fail the boundary
        return None


def _origin(event, mod) -> tuple:
    """Where `event` is being retired: the current end's attribute that holds it in a slot (role, k, end, frame,
    kind), or Nones outside a stamped end."""
    end = getattr(S._tls, "end", None)
    if end is None:
        return (None, None, None, None, None)
    for role in S.ROLES:
        owner = getattr(end[1], role, None)
        for k, held in enumerate(getattr(owner, "events", ())):
            if held is event:
                kind = "created" if isinstance(owner, mod._Rotating) else "opened"
                return (role, k, end[0], end[2], kind)
    return (None, None, end[0], end[2], None)


def _start(event, at: str, i: int, n: int):
    """A destroy event for `event`'s pair, opened now (before the entry probe); None if it cannot be stamped."""
    try:
        d = S._event("destroy", None, None)
        o = _ORIGIN.pop(id(event), None)
        if o is None:
            d["of"] = None
        else:
            d["role"], d["k"] = o[0], o[1]
            d["of"] = {"end": o[2], "frame": o[3], "t": o[4], "kind": o[5]}
        d["at"], d["i"] = at, [i, n]
        if _PROBE[0] is not None:
            d["dev"], d["dev_t"] = [_probe(), None], _PROBE[1]
        return d
    except Exception:  # noqa: BLE001  the stamps never fail the boundary
        return None


def _finish(d, **spans) -> None:
    """Close destroy event `d` (None: not stamped) with its sub-call `spans`, after the return probe."""
    if d is None:
        return
    try:
        d.update(spans)
        if "dev" in d:
            d["dev"][1] = _probe()
        d["t"][1] = S._now()
        S._push(d)
    except Exception:  # noqa: BLE001
        pass


# ---- the replica and the retirement wrapper ------------------------------------------------------------------


def _reap_replica(mod):
    """`_Retired.reap` of `mod`: the same calls in the same order, each dropped pair freed by ``del``, stamped."""

    def reap(self):
        ev = S._event("reap", None, None) if S._depth() == 0 else None
        at = "reap" if ev is not None else "add"
        before = len(self.items)
        try:
            tq = S._now()
            keep, drop = [], []
            for e, f in self.items:
                if not f.query():
                    keep.append((e, f))
                else:
                    drop.append((e, f))
            e = f = None  # the loop's last pair: held by the lists only, as the comprehension leaves it
            if ev is not None:
                ev["t_query"] = [tq, S._now()]
            self.items = keep  # frees the old list: each pair it held is in `keep` or `drop`
            n = len(drop)
            for i in range(n):
                e, f = drop.pop()  # last first; the pair is held by `e` and `f` alone now
                d = _start(e, at, i, n)
                t0 = S._now()
                del f  # the fence: hipEventDestroy
                t1 = S._now()
                del e  # the interprocess event: THCPEvent_dealloc, hipEventDestroy
                _finish(d, t_fence=[t0, t1], t_event=[t1, S._now()])
            while len(self.items) > mod._RETIRED_MAX:
                e, f = self.items.pop(0)
                d = _start(e, "max", 0, 1)
                t0 = S._now()
                del e  # freed before the fence's synchronize, as ATOM's subscript frees it
                t1 = S._now()
                f.synchronize()
                t2 = S._now()
                del f
                _finish(d, t_event=[t0, t1], t_sync=[t1, t2], t_fence=[t2, S._now()])
        finally:
            if ev is not None:
                ev["n"] = [before, len(self.items)]
                ev["t"][1] = S._now()
                S._push(ev)

    reap._compass_ipc = "replica"
    return reap


def _add(fn, mod):
    """`_Retired.add`: the event's retirement noted (no reference kept), then the original."""

    @functools.wraps(fn)
    def add(self, event, stream):
        try:
            role, k, end, frame, kind = _origin(event, mod)
            _ORIGIN[id(event)] = (role, k, end, frame, S._now(), kind)
        except Exception:  # noqa: BLE001  the stamps never fail the boundary
            pass
        return fn(self, event, stream)

    return add


# ---- install -------------------------------------------------------------------------------------------------


def _set(owner, name, wrapper) -> None:
    _PATCHED.append((owner, name, owner.__dict__[name]))
    setattr(owner, name, wrapper)


def patch(mod, pinned=None) -> str:
    """Patch pp_ipc module `mod` once (after `pp_ipc_stamps.patch`, done here when it was not); how `reap` is
    stamped. `pinned` replaces `PINNED` (tests)."""
    if _DONE[0]:
        return S._MODE["_Retired.reap"]
    if not S._PATCHED:
        S.patch(mod)
    pinned = PINNED if pinned is None else pinned
    current = mod._Retired.__dict__["reap"]
    original = getattr(current, "__wrapped__", current)
    _DONE[0] = True
    if S._source_sha(original) != pinned.get("_Retired.reap"):
        S._MODE["_Retired.reap"] = "wrap"
        return "wrap"
    _set(mod._Retired, "reap", _reap_replica(mod))
    _set(mod._Retired, "add", _add(mod._Retired.__dict__["add"], mod))
    S._MODE["_Retired.reap"] = "replica"
    return "replica"


def install(record=None, mod=None) -> bool:
    """Under `ENV` (see `switch`), patch ATOM's `atom.distributed.pp_ipc` (or `mod`) so each retired event's destroy
    is stamped for the step lines; False when off, and then nothing is patched. `record` is accepted for symmetry
    with the other recorders."""
    if not switch():
        return False
    if mod is None:
        from atom.distributed import pp_ipc as mod
    patch(mod)
    return True


def _reset() -> None:
    """Undo every patch of this module and empty its state (tests; before `pp_ipc_stamps._reset`)."""
    for owner, name, original in reversed(_PATCHED):
        setattr(owner, name, original)
    _PATCHED.clear()
    _ORIGIN.clear()
    _PROBE[0] = _PROBE[1] = None
    _DONE[0] = False
    S._MODE.pop("_Retired.reap", None)
