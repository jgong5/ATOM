# SPDX-License-Identifier: MIT
"""Two opt-in logs of a real run recording its steps (item 23: why some short forwards stall in their launch), each
off unless its variable is ``1`` and the parity record is on; with both off nothing is installed.

``COMPASS_GC_LOG=1``: every garbage collection of the worker (``gc.callbacks``), its generation, its start and end on
the monotonic clock and what it collected, as a line of ``<record>/gc_log/<pid>.jsonl``. The file is made at install,
so a sidecar finds the worker's pid before its first collection. Unlike ATOM's ``ATOM_GC_DEBUG`` it counts nothing
(that one walks the tracked set at each start), so a logged pause is the collection's own.

``COMPASS_ALLOC_LOG=1``: after each forward call (``forward``, ``prefill_forward``), the moves of the PyTorch caching
allocator's counters on the current device since the call before (``num_alloc_retries``, ``num_ooms``,
``num_device_alloc``, ``num_device_free``, ``num_sync_all_streams``), as a line of ``<record>/alloc_log/<pid>.jsonl``
with the call's end on the monotonic clock, only when one moved; its first line holds the counters at the first call.

Lines are kept in memory and written every ``FLUSH_LINES`` lines or ``FLUSH_S`` seconds, and at exit; a failure to log
is swallowed. The forward, its arguments and its reply are unchanged."""

from __future__ import annotations

import atexit
import gc
import json
import os
import time
from pathlib import Path

GC_ENV = "COMPASS_GC_LOG"
ALLOC_ENV = "COMPASS_ALLOC_LOG"
COUNTERS = ("num_alloc_retries", "num_ooms", "num_device_alloc", "num_device_free", "num_sync_all_streams")
FORWARDS = ("forward", "prefill_forward")
FLUSH_LINES, FLUSH_S = 256, 5.0


class _Log:
    """`path`'s lines, kept and written in batches."""

    def __init__(self, path: Path) -> None:
        self.path, self.lines, self.at = path, [], time.monotonic()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        atexit.register(self.flush)

    def add(self, line: dict) -> None:
        self.lines.append(line)
        if len(self.lines) >= FLUSH_LINES or time.monotonic() - self.at >= FLUSH_S:
            self.flush()

    def flush(self) -> None:
        lines, self.lines, self.at = self.lines, [], time.monotonic()
        if not lines:
            return
        try:
            with self.path.open("a") as out:
                out.write("".join(json.dumps(x) + "\n" for x in lines))
        except Exception:  # noqa: BLE001  the run never pays for the log
            pass


def _on(env: str) -> bool:
    return os.environ.get(env) == "1"


def install_gc(record) -> _Log | None:
    """Under `GC_ENV`, log this process's collections into `record` (the parity record's root); None when off."""
    if not record or not _on(GC_ENV):
        return None
    log = _Log(Path(record) / "gc_log" / f"{os.getpid()}.jsonl")
    started = {}

    def callback(phase: str, info: dict) -> None:
        try:
            gen = info.get("generation")
            if phase == "start":
                started[gen] = time.monotonic_ns()
                return
            log.add({"gen": gen, "t_start_ns": started.pop(gen, None), "t_end_ns": time.monotonic_ns(),
                     "collected": info.get("collected"), "uncollectable": info.get("uncollectable")})
        except Exception:  # noqa: BLE001
            pass

    gc.callbacks.append(callback)
    log.callback = callback
    return log


def _stats() -> dict:
    import torch

    return torch.cuda.memory_stats()


def install_alloc(runner, record) -> _Log | None:
    """Under `ALLOC_ENV`, wrap `runner`'s forward calls (an instance attribute over each bound method `FORWARDS`
    names) to log the allocator counters' moves into `record`; None when off."""
    if not record or not _on(ALLOC_ENV):
        return None
    log = _Log(Path(record) / "alloc_log" / f"{os.getpid()}.jsonl")
    last = {}

    def sample() -> None:
        try:
            stats = _stats()
            now = {k: int(stats.get(k, 0)) for k in COUNTERS}
            moved = {k: v - last[k] for k, v in now.items() if k in last and v != last[k]}
            if not last:
                log.add({"t_ns": time.monotonic_ns(), "first": now})
            elif moved:
                log.add({"t_ns": time.monotonic_ns(), **moved})
            last.update(now)
        except Exception:  # noqa: BLE001
            pass

    def wrap(call):
        def logged(*args, **kwargs):
            try:
                return call(*args, **kwargs)
            finally:
                sample()

        logged.__wrapped__ = call
        return logged

    for name in FORWARDS:
        if callable(getattr(type(runner), name, None)):
            setattr(runner, name, wrap(getattr(runner, name)))
    return log


def install(runner, record) -> None:
    """Both logs, each under its variable."""
    install_gc(record)
    install_alloc(runner, record)
