# SPDX-License-Identifier: MIT
"""``COMPASS_SAVE_SEGS=1`` (opt-in; a real run recording its steps, #3720 item 54): each worker stamps every Store
copy SEGMENT its KV-store offload connector runs, as lines of ``<record>/save_segs/<pid>.jsonl``, monotonic ns on
the clock of the step records and ``save_stamps``:

- ``"ev": "copy"``, one a fence (`atom_lmcache_staging.fence_submitted_work`, the host wait every in-place pack or
  unpack and every staged pipeline ends in): ``op`` (``save`` / ``load`` / ``draft_save`` / ``draft_load`` for the
  in-place copies, ``staged_save`` / ``staged_load`` for the staged pipeline), ``req``, the connector's ranks, the
  copy thread, ``chunks`` (the window's chunk range; ``tokens`` for a staged copy), ``t_slots_ns`` (its
  `TransferSlotPool.acquire`, entry and return), ``t_enter_ns`` (the copy call's entry: the host starts enqueueing),
  ``t_fence_ns`` (the fence's entry: everything is enqueued), ``t_ret_ns`` (the fence's return), ``stream`` (the
  stream the fence waited on, the copy's: ``[cuda_stream, stream_id]``), ``kv_stream`` (the connector's
  ``_forward_stream`` then, which ATOM pins a transfer's copies to), and ``dev_ns``: an in-place copy's device time,
  from a timing event recorded on its stream at the copy call's entry to one recorded at the fence's entry -- one
  pair a segment (the copy's own time; on a stream the forwards share, what was queued ahead of it is not in it);
  under ``COMPASS_PP_IPC_REAP=1`` too (item 60) ``t_rec_ns`` and ``t_sync_ns``: the host time the fence's event
  ``record`` returned (torch creates the HIP event at its first record: hipEventCreate takes HIP's process-wide
  event lock, which a PP IPC event's hipEventDestroy holds until the device drains) and its ``synchronize`` returned
  (the device wait); from there to ``t_ret_ns`` the fence event's own destroy. Stamped by a replica of the fence
  (the same statements in the same order) used only while its source is the pinned one (`FENCE_PINNED`);
- ``"ev": "put"`` / ``"get"``: a segment's Store call (`_put_chunks` / `_get_chunks`): ``t_ns`` entry and return,
  ``n`` slots, ``draft``, a put's ``chunks``;
- ``"ev": "reg"``: once a connector, at `register_kv_caches`: the stream ATOM pinned for its copies, the
  registering thread's current stream, its ranks and whether it copies in place.

`stream_ids` gives a forward's stream for its step line (`StepRecording.run_model`, under this switch only).

Off (the default) nothing of this is imported by the recorder and nothing is patched. On, `install` wraps
`OffloadWorkerMixin._init_worker_common`; the first KV-store connector built patches its classes (each wrapper
calls the original with the same arguments and returns its result; a failure to stamp is swallowed)."""

from __future__ import annotations

import functools
import json
import os
import threading
import time
from pathlib import Path

ENV = "COMPASS_SAVE_SEGS"
RANKS = ("rank", "tp_rank", "pp_rank", "dp_rank")
#: Item 60: the fence's record / synchronize split, only under this switch (with ``COMPASS_PP_IPC_STAMPS=1``).
SPLIT_ENV = "COMPASS_PP_IPC_REAP"
#: sha256 of ``inspect.getsource`` of `atom_lmcache_staging.fence_submitted_work` (atom ea9d05e9f, digest 66015dd7).
FENCE_PINNED = "232339de6731a2dc0e51ea61509e664da37b5dd5ed8e3b5148c41cad0339e1b0"

_tls = threading.local()
#: (record path, the mixin and its original `_init_worker_common`) once installed.
_STATE: dict = {}
#: (owner, name, original) for every attribute patched, in order.
_PATCHED: list = []
#: Registered connectors (`stream_ids`' kv streams).
_CONNECTORS: list = []
#: torch.cuda.Event, resolved at the first patch (tests set a stand-in).
_EVENT: list = [None]


def on() -> bool:
    return os.environ.get(ENV) == "1"


def _now() -> int:
    return time.monotonic_ns()


def _sid(stream):
    """``[cuda_stream, stream_id]`` of `stream`, None when it has neither."""
    if stream is None:
        return None
    try:
        return [int(stream.cuda_stream), int(stream.stream_id)]
    except Exception:  # noqa: BLE001
        return None


class _Log:
    """One JSON line an event, appended and flushed (a killed worker keeps every line)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.lock = threading.Lock()
        self.file = None

    def emit(self, line: dict) -> None:
        try:
            text = json.dumps(line) + "\n"
            with self.lock:
                if self.file is None:
                    self.path.parent.mkdir(parents=True, exist_ok=True)
                    self.file = open(self.path, "a")  # noqa: SIM115  kept open for the process
                self.file.write(text)
                self.file.flush()
        except Exception:  # noqa: BLE001  the copy never pays for the log
            pass


def _ranks(conn) -> dict:
    if conn is None:
        return {}
    out = {k: getattr(conn, k) for k in RANKS if isinstance(getattr(conn, k, None), int)}
    for k, name in (("_rank", "store_rank"), ("_world", "store_world")):
        if isinstance(getattr(conn, k, None), int):
            out[name] = getattr(conn, k)
    return out


def _base(conn=None) -> dict:
    conn = conn if conn is not None else getattr(_tls, "conn", None)
    return {"req": getattr(_tls, "req", None), "pid": os.getpid(), **_ranks(conn),
            "thread": threading.current_thread().name}


def _start_event(stream):
    """The thread's timing-event pair, its first recorded on `stream` now; None without events."""
    event = _EVENT[0]
    if stream is None or event is None:
        return None
    try:
        pair = getattr(_tls, "events", None)
        if pair is None:
            pair = _tls.events = (event(enable_timing=True), event(enable_timing=True))
        pair[0].record(stream)
        return pair
    except Exception:  # noqa: BLE001
        return None


def _segment(fn, op_of, chunks_of, stream_of, log):
    """`fn`, a copy call: its segment open in the thread while it runs (the fence stamps it)."""

    @functools.wraps(fn)
    def wrapped(self, *args, **kwargs):
        if getattr(_tls, "seg", None) is not None:  # nested (a strided draft restore): the outer one stamps
            return fn(self, *args, **kwargs)
        try:
            seg = {"op": op_of(args, kwargs), **chunks_of(args, kwargs), "t_slots_ns": getattr(_tls, "slots", None),
                   "t_enter_ns": _now(), "_log": log}
            _tls.slots = None
            seg["_ev"] = _start_event(stream_of(self)) if stream_of is not None else None
        except Exception:  # noqa: BLE001
            return fn(self, *args, **kwargs)
        _tls.seg = seg
        try:
            return fn(self, *args, **kwargs)
        finally:
            _tls.seg = None

    return wrapped


def _split(fn):
    """Under `SPLIT_ENV` (item 60, with ``COMPASS_PP_IPC_STAMPS=1``): a replica of the fence `fn` that returns the
    host times its event's ``record`` and its ``synchronize`` returned; its event is freed at the replica's return,
    as at the original's. None otherwise, or when `fn`'s source is not `FENCE_PINNED`."""
    if os.environ.get(SPLIT_ENV) != "1" or os.environ.get("COMPASS_PP_IPC_STAMPS") != "1":
        return None
    import hashlib
    import inspect

    try:
        if hashlib.sha256(inspect.getsource(fn).encode()).hexdigest() != FENCE_PINNED:
            return None
    except (OSError, TypeError):
        return None
    module = fn.__globals__

    def fence_submitted_work(stream):
        completion = module["torch"].cuda.Event(blocking=False)
        completion.record(stream)
        t_rec = _now()
        completion.synchronize()
        return t_rec, _now()

    return fence_submitted_work


def _fence(fn):
    """`atom_lmcache_staging.fence_submitted_work`, stamped inside a segment."""
    split = _split(fn)

    @functools.wraps(fn)
    def fence_submitted_work(stream):
        seg = getattr(_tls, "seg", None)
        if seg is None:
            return fn(stream)
        try:
            k = seg["n_fence"] = seg.get("n_fence", -1) + 1
            pair = seg.pop("_ev", None) if k == 0 else None
            if pair is not None:
                pair[1].record(stream)
            t_fence = _now()
        except Exception:  # noqa: BLE001
            return fn(stream)
        error = times = None
        try:
            if split is None:
                return fn(stream)
            times = split(stream)
            return None
        except BaseException as exc:
            error = repr(exc)
            raise
        finally:
            t_ret = _now()
            dev = None
            if pair is not None and error is None:
                try:
                    dev = round(pair[0].elapsed_time(pair[1]) * 1e6)
                except Exception:  # noqa: BLE001
                    pass
            try:
                conn = getattr(_tls, "conn", None)
                line = {"ev": "copy", "op": seg["op"], **_base(conn),
                        **{k: seg[k] for k in ("chunks", "tokens", "n") if k in seg},
                        "fence": k, "t_slots_ns": seg["t_slots_ns"], "t_enter_ns": seg["t_enter_ns"],
                        "t_fence_ns": t_fence, "t_ret_ns": t_ret, "stream": _sid(stream),
                        "kv_stream": _sid(getattr(conn, "_forward_stream", None)), "dev_ns": dev}
                if times is not None:
                    line["t_rec_ns"], line["t_sync_ns"] = times
                if error is not None:
                    line["error"] = error
                seg["_log"].emit(line)
            except Exception:  # noqa: BLE001
                pass

    fence_submitted_work._compass_segs = True
    return fence_submitted_work


def _request(fn):
    """`_do_save_req` / `_do_load_req`: the request and connector known to the thread while it runs."""

    @functools.wraps(fn)
    def wrapped(self, req, *args, **kwargs):
        prev = getattr(_tls, "req", None), getattr(_tls, "conn", None)
        _tls.req, _tls.conn = str(getattr(req, "req_id", req)), self
        try:
            return fn(self, req, *args, **kwargs)
        finally:
            _tls.req, _tls.conn = prev

    return wrapped


def _store_call(fn, ev, log):
    """`_put_chunks` / `_get_chunks`, stamped at entry and return."""

    @functools.wraps(fn)
    def wrapped(self, *args, **kwargs):
        t0 = _now()
        try:
            return fn(self, *args, **kwargs)
        finally:
            try:
                line = {"ev": ev, **_base(self), "draft": bool(kwargs.get("draft", False)),
                        "n": len(args[-1]), "t_ns": [t0, _now()]}
                if ev == "put" and len(args) > 2 and isinstance(args[2], range):
                    line["chunks"] = [args[2].start, args[2].stop]
                log.emit(line)
            except Exception:  # noqa: BLE001
                pass

    return wrapped


def _acquire(fn):
    """`TransferSlotPool.acquire`: entry and return kept for the thread's next segment."""

    @functools.wraps(fn)
    def acquire(self, region, n):
        t0 = _now()
        out = fn(self, region, n)
        _tls.slots = [t0, _now()]
        return out

    return acquire


def _register(fn, log):
    """`register_kv_caches`: the stream its copies are pinned to, logged once."""

    @functools.wraps(fn)
    def register_kv_caches(self, *args, **kwargs):
        out = fn(self, *args, **kwargs)
        try:
            _CONNECTORS.append(self)
            cur = None
            try:
                import torch

                cur = torch.cuda.current_stream() if torch.cuda.is_available() else None
            except Exception:  # noqa: BLE001
                pass
            log.emit({"ev": "reg", **_base(self), "kv_stream": _sid(getattr(self, "_forward_stream", None)),
                      "cur_stream": _sid(cur), "in_place": bool(getattr(self, "_in_place", False)),
                      "stages_on_forward_stream": bool(getattr(self, "STAGES_ON_FORWARD_STREAM", False)),
                      "t_ns": _now()})
        except Exception:  # noqa: BLE001
            pass
        return out

    return register_kv_caches


def _set(owner, name, wrapper) -> None:
    _PATCHED.append((owner, name, owner.__dict__[name] if name in vars(owner) else getattr(owner, name)))
    setattr(owner, name, wrapper)


def _defining(cls, name):
    """The class of `cls`'s MRO that defines `name`."""
    return next(c for c in cls.__mro__ if name in vars(c))


def _window(args, kwargs):
    w = args[1] if len(args) > 1 else kwargs.get("window")
    return {"chunks": [w.start, w.stop]} if isinstance(w, range) else {}


def _tokens(args, kwargs):
    starts = args[1] if len(args) > 1 else kwargs.get("starts")
    ends = args[2] if len(args) > 2 else kwargs.get("ends")
    try:
        return {"tokens": [min(starts), max(ends)], "n": len(starts)}
    except Exception:  # noqa: BLE001
        return {}


def patch(connector_cls, *, staging, block_cls, pool_cls, log, event=None) -> None:
    """Patch a KV-store connector class (and its subclass's Store calls), the staging module's fence, the block
    GPU connector's staged copies and the slot pool's acquire, once each."""
    if event is not None:
        _EVENT[0] = event
    done = {(id(o), n) for o, n, _ in _PATCHED}

    def once(owner, name, make):
        if (id(owner), name) not in done:
            _set(owner, name, make(getattr(owner, name)))
            done.add((id(owner), name))

    in_place = lambda self: self._in_place_stream()  # noqa: E731
    once(_defining(connector_cls, "_copy_in_place"), "_copy_in_place", lambda f: _segment(
        f, lambda a, k: "save" if k.get("pack") else "load", _window, in_place, log))
    once(_defining(connector_cls, "_copy_draft_chunks"), "_copy_draft_chunks", lambda f: _segment(
        f, lambda a, k: "draft_save" if k.get("pack") else "draft_load", _window, in_place, log))
    once(_defining(connector_cls, "_do_save_req"), "_do_save_req", _request)
    once(_defining(connector_cls, "_do_load_req"), "_do_load_req", _request)
    once(_defining(connector_cls, "_put_chunks"), "_put_chunks", lambda f: _store_call(f, "put", log))
    once(_defining(connector_cls, "_get_chunks"), "_get_chunks", lambda f: _store_call(f, "get", log))
    once(_defining(connector_cls, "register_kv_caches"), "register_kv_caches", lambda f: _register(f, log))
    once(block_cls, "batched_from_gpu", lambda f: _segment(f, lambda a, k: "staged_save", _tokens, None, log))
    once(block_cls, "batched_to_gpu", lambda f: _segment(f, lambda a, k: "staged_load", _tokens, None, log))
    once(_defining(pool_cls, "acquire"), "acquire", _acquire)
    once(staging, "fence_submitted_work", _fence)


def _targets(conn):
    """The real classes and module for connector `conn`, or None when it is no KV-store connector."""
    from atom.kv_transfer.offload import _block_gpu_connector, atom_lmcache_staging
    from atom.kv_transfer.offload.kv_store import pool, worker

    if not isinstance(conn, worker.KVStoreOffloadConnector):
        return None
    import torch

    pool_cls = getattr(type(conn), "POOL_CLASS", pool.TransferSlotPool)
    return {"connector_cls": type(conn), "staging": atom_lmcache_staging,
            "block_cls": _block_gpu_connector.BlockGPUConnector, "pool_cls": pool_cls, "event": torch.cuda.Event}


def install(record, mixin=None) -> bool:
    """Under `ENV`, make the KV-store offload connector built from now on stamp its copy segments into `record`
    (the parity record's root); False when off, and then nothing is imported or patched. `mixin` is ATOM's
    `OffloadWorkerMixin` unless given."""
    if not on():
        return False
    if _STATE:
        return True
    if mixin is None:
        from atom.kv_transfer.offload._offload_common import OffloadWorkerMixin as mixin
    log = _Log(Path(record) / "save_segs" / f"{os.getpid()}.jsonl")
    init = mixin._init_worker_common

    def segs_init(self, *args, **kwargs):
        out = init(self, *args, **kwargs)
        try:
            targets = _targets(self)
            if targets is not None:
                patch(log=log, **targets)
        except Exception:  # noqa: BLE001  a connector never pays for the stamps
            pass
        return out

    _STATE.update(record=record, mixin=mixin, init=init, log=log)
    mixin._init_worker_common = segs_init
    return True


def stream_ids():
    """A forward's streams for its step line: ``{"cur": [cuda_stream, stream_id], "kv": [...]}``, the current
    stream and each registered connector's pinned one; None if unreadable."""
    try:
        import torch

        return {"cur": _sid(torch.cuda.current_stream()),
                "kv": [_sid(getattr(c, "_forward_stream", None)) for c in _CONNECTORS]}
    except Exception:  # noqa: BLE001
        return None


def _reset() -> None:
    """Undo `install` and every patch (tests)."""
    for owner, name, original in reversed(_PATCHED):
        setattr(owner, name, original)
    _PATCHED.clear()
    if _STATE:
        _STATE["mixin"]._init_worker_common = _STATE["init"]
        _STATE.clear()
    _CONNECTORS.clear()
    _EVENT[0] = None
    _tls.__dict__.clear()
