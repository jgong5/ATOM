# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Spike #4699: stamps a simulated P/D run's decode-side admission path, read-only.

On `PYTHONPATH` ahead of the tree, with SPIKE4699_LOG naming a directory, every
process that imports the modules below writes `<LP>.<pid>.jsonl` there, each
line `[event, t, ...]` at the LP clock (`read_clock`, which changes nothing):

- ``add``      Scheduler.add / extend (`_register_connector_admission`):
               request id, prompt tokens
- ``alloc``    the compass consumer's update_state_after_alloc: request id
- ``due``      the consumer's `_due` set: request id, its ready time
- ``report``   process_completions: request ids it hands the engine
- ``resolve``  Scheduler._schedule_first_decode_after_remote_kv: request id
- ``dl``       PrefillDelayer.should_allow_prefill: dp rank, allow, outcome,
               prefillable, running_decode_batch, waiting_requests, reduced
               [n_prefillable, g_pending, g_running_dec, ..., n_blocked,
               n_unreachable], hold_ticks, stall_count
"""

import atexit
import importlib.abc
import json
import os
import sys

_DIR = os.environ.get("SPIKE4699_LOG")
_lines, _file = [], None


def _now():
    from atom.utils import clock

    rt = clock.installed()
    return rt.read_clock() if rt is not None else None


def _log(*fields):
    global _file
    if _file is None:
        from atom.utils import clock

        rt = clock.installed()
        me = rt.me.name if rt is not None else "real"
        # held open for the process's life, flushed in batches and at exit
        path = os.path.join(_DIR, f"{me}.{os.getpid()}.jsonl")
        _file = open(path, "w")  # noqa: SIM115
        atexit.register(_flush)
    _lines.append(json.dumps(fields))
    if len(_lines) >= 2000:
        _flush()


def _flush():
    if _file is not None and _lines:
        _file.write("\n".join(_lines) + "\n")
        _file.flush()
        _lines.clear()


def _delayer(m):
    cls = m.PrefillDelayer
    orig = cls.should_allow_prefill

    names = [k for k in cls.__slots__ if k.startswith("_stat_")]

    def stats(self):
        return [getattr(self, k) for k in names]

    def should_allow_prefill(self, prefillable, pending_tokens, *a, **kw):
        before = stats(self)
        out = orig(self, prefillable, pending_tokens, *a, **kw)
        moved = [k[6:] for k, a, b in zip(names, before, stats(self)) if a != b]
        _log(
            "dl",
            _now(),
            self._rank,
            bool(out.allow),
            moved,
            bool(prefillable),
            kw.get("running_decode_batch"),
            kw.get("waiting_requests"),
            self._reduce_buf.tolist()[:11],
            self._hold_ticks,
            self._stall_count,
        )
        return out

    cls.should_allow_prefill = should_allow_prefill


def _scheduler(m):
    cls = m.Scheduler
    add, first = (
        cls._register_connector_admission,
        cls._schedule_first_decode_after_remote_kv,
    )

    def wrapped_add(self, seq):
        _log("add", _now(), seq.id, len(seq.prompt_token_ids))
        return add(self, seq)

    def wrapped_first(self, seq):
        _log("resolve", _now(), seq.id)
        return first(self, seq)

    cls._register_connector_admission = wrapped_add
    cls._schedule_first_decode_after_remote_kv = wrapped_first


class _Due(dict):
    def __setitem__(self, k, v):
        _log("due", _now(), k, v)
        super().__setitem__(k, v)


def _connector(m):
    cls = m.SimulatedKVConnectorScheduler
    init, alloc, poll = (
        cls.__init__,
        cls.update_state_after_alloc,
        cls.process_completions,
    )

    def wrapped_init(self, config):
        init(self, config)
        if not self.is_producer:
            self._due = _Due(self._due)

    def wrapped_alloc(self, seq):
        if not self.is_producer and (seq.kv_transfer_params or {}).get(
            "do_remote_prefill"
        ):
            _log("alloc", _now(), seq.id)
        return alloc(self, seq)

    def wrapped_poll(self, output):
        told = list(self._snapshot)
        out = poll(self, output)
        if told and not self.is_producer:
            _log("report", _now(), told)
        return out

    cls.__init__, cls.update_state_after_alloc = wrapped_init, wrapped_alloc
    cls.process_completions = wrapped_poll


_PATCH = {
    "atom.model_engine.prefill_delayer": _delayer,
    "atom.model_engine.scheduler": _scheduler,
    "atom.compass.kv.connector": _connector,
}


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name not in _PATCH:
            return None
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(name, path, target)
            if spec is not None:
                break
        else:
            return None
        run = spec.loader.exec_module

        def exec_module(module):
            run(module)
            _PATCH[name](module)

        spec.loader.exec_module = exec_module
        return spec


if _DIR:
    sys.meta_path.insert(0, _Finder())
