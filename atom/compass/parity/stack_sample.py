# SPDX-License-Identifier: MIT
"""``COMPASS_STACK_SAMPLE=1`` (opt-in; a real run recording its steps; item 23): an in-process sampler of the thread that
runs each forward call, so a forward whose host launch runs long names the Python code it ran. Off, nothing is installed.

The worker's ``forward`` and ``prefill_forward`` are wrapped as instance attributes. While a call runs, a daemon thread
reads that calling thread's stack (``sys._current_frames``) every ``PERIOD_S`` and counts it folded
(``file.py:function`` frames, root first, ``;``-joined); between calls it sleeps on an event and reads nothing. After
each call, never during it, the call's line goes to ``<record>/stack_sample/<pid>.jsonl``: the call's index in this
process, its start and end on the monotonic clock (to match a recorded step's ``t_enter_ns`` / ``t_exit_ns``), the
worker's ranks, the samples taken and the folded stacks with their counts. Lines are kept in memory and written every
``FLUSH_LINES`` lines or ``FLUSH_S`` seconds, and at exit; a failure to sample or log is swallowed. The forward, its
arguments and its reply are unchanged."""

from __future__ import annotations

import atexit
import collections
import json
import os
import sys
import threading
import time
from pathlib import Path

ENV = "COMPASS_STACK_SAMPLE"
PERIOD_S = 0.004
MAX_DEPTH = 80
FORWARDS = ("forward", "prefill_forward")
RANKS = ("rank", "tp_rank", "pp_rank", "dp_rank")
FLUSH_LINES, FLUSH_S = 64, 5.0


def fold(frame, depth: int = MAX_DEPTH) -> str:
    """`frame`'s stack, root first, as ``file.py:function`` frames joined by ``;``."""
    names = []
    while frame is not None and len(names) < depth:
        code = frame.f_code
        names.append(f"{os.path.basename(code.co_filename)}:{code.co_name}")
        frame = frame.f_back
    return ";".join(reversed(names))


class _Sampler:
    """The daemon thread and the current call's counts."""

    def __init__(self, path: Path, ranks: dict) -> None:
        self.path, self.ranks = path, ranks
        self.lines, self.at, self.n = [], time.monotonic(), 0
        self.active = threading.Event()
        self.lock = threading.Lock()
        self.tid, self.counts, self.samples = None, collections.Counter(), 0
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        atexit.register(self.flush)
        threading.Thread(target=self.run, name="compass-stack-sample", daemon=True).start()

    def run(self) -> None:
        while True:
            self.active.wait()
            try:
                frame = sys._current_frames().get(self.tid)
                if frame is not None:
                    stack = fold(frame)
                    with self.lock:
                        if self.active.is_set():
                            self.counts[stack] += 1
                            self.samples += 1
            except Exception:  # noqa: BLE001  the run never pays for the sampler
                pass
            time.sleep(PERIOD_S)

    def begin(self) -> int:
        with self.lock:
            self.counts, self.samples = collections.Counter(), 0
            self.tid = threading.get_ident()
        self.active.set()
        return time.monotonic_ns()

    def end(self, t0: int) -> None:
        t1 = time.monotonic_ns()
        self.active.clear()
        with self.lock:
            counts, samples = self.counts, self.samples
            self.counts, self.samples = collections.Counter(), 0
        try:
            self.lines.append({"n": self.n, "pid": os.getpid(), **self.ranks, "t_start_ns": t0, "t_end_ns": t1,
                               "samples": samples, "stacks": dict(counts.most_common())})
            self.n += 1
            if len(self.lines) >= FLUSH_LINES or time.monotonic() - self.at >= FLUSH_S:
                self.flush()
        except Exception:  # noqa: BLE001
            pass

    def flush(self) -> None:
        lines, self.lines, self.at = self.lines, [], time.monotonic()
        if not lines:
            return
        try:
            with self.path.open("a") as out:
                out.write("".join(json.dumps(x) + "\n" for x in lines))
        except Exception:  # noqa: BLE001
            pass


def install(runner, record) -> _Sampler | None:
    """Under `ENV`, sample `runner`'s forward calls into `record` (the parity record's root); None when off."""
    if not record or os.environ.get(ENV) != "1":
        return None
    ranks = {k: getattr(runner, k) for k in RANKS if isinstance(getattr(runner, k, None), int)}
    sampler = _Sampler(Path(record) / "stack_sample" / f"{os.getpid()}.jsonl", ranks)

    def wrap(call):
        def sampled(*args, **kwargs):
            t0 = sampler.begin()
            try:
                return call(*args, **kwargs)
            finally:
                sampler.end(t0)

        sampled.__wrapped__ = call
        return sampled

    for name in FORWARDS:
        if callable(getattr(type(runner), name, None)):
            setattr(runner, name, wrap(getattr(runner, name)))
    return sampler
