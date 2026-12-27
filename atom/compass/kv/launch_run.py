# SPDX-License-Identifier: MIT
"""``COMPASS_HOST_LAUNCH_RUN=<law file>`` (opt-in, with ``COMPASS_HOST_LAUNCH_POOL=1`` and ``COMPASS_KV_NOTICE_AT_DONE=1``;
unset, nothing changes): a serving P stage's launch is priced while it runs.

``COMPASS_HOST_LAUNCH_POOL`` prices a launch once, at its start, by the stage's write tasks in service then. A launch of
about 20 ms of lone work lasts 50 to 800 ms under KV writes, and most of the writes it meets start or end while it runs.
On MiniMax-M3.1's CAL records the start-only price left +4 to +5 ms a launch at c160, where 25 writes start a second on a
stage, and -1 to -3 ms at c120, where 4 do; the law below, fitted on both, leaves -0.6 to +1.4 and -0.6 to -1.9 ms.

The law (the ``launch_run`` object of the law file): a launch is ``W_launch[kind]`` seconds of the main thread's lone work.
With ``w`` of the stage's write tasks in service, at most its send pool's, the main thread does it at speed ``1 / (1 + a
w^2)``, and for ``tau_s`` after each write task's start it does none: a send worker plans, pins and gathers its first slot
under the process's GIL before its first RDMA call. A transfer's tasks, one for each decode rank, start ``spread_s`` apart
(absent, together): each rank sends its own write request once its device has caught up, and the stage's listener takes the
requests one by one. It is the records' mean of the smaller of a gap between a transfer's ordered starts and ``tau_s``, so a
transfer stops the main thread as long as theirs do. Only the stops are spaced; the writes themselves are served as before.
With ``pre``, the main thread's work before the first kernel (`W_pre`) goes at that speed too, without the stops, by the
writes known at the call: a law of the launches alone, it tells the seven records' 1.8 to 2.0 ms at c160 as 1.8 to 2.2.

The run: the worker prices the forward at its call as before, its launch as long as the writes known then make it, and
says when the launch starts and how much work it is (the reply's ``launch_run``). The engine's clock then goes from the
launch's start to the earliest of its end were nothing new to come, the stage's next write end, and the longest a stage
goes without taking its write requests (`atom.compass.kv.connector.NOTICE_AT_DONE`); it takes and decides its writes
there, and goes on until the work is done (`connector.run_launch`). The worker then prices the forward again, from the
state it priced it in and with the launch as it ran (``compass_relaunch``), and its reply is that one's.

A forward's note to the Store's head (`stage_stream.NOTE_ENV`) leaves at its call, so it states the launch as priced there.

With a ``contention`` object in the law (`atom.compass.kv.contention`), its lone work, a stage's own, and its speed take the
place of ``W_launch`` and ``a`` above; the call's price holds the speed it finds at the call.

Importing this module loads no third-party package."""

from __future__ import annotations

import dataclasses
import json
import math
import os

LAUNCH_RUN = "COMPASS_HOST_LAUNCH_RUN"
#: The law file's object.
FIELD = "launch_run"
#: Work left under this many seconds is done: the clock's own rounding.
DONE_S = 1e-9


def launch_run_on() -> bool:
    """`LAUNCH_RUN` names a law file."""
    return bool(os.environ.get(LAUNCH_RUN, ""))


@dataclasses.dataclass(frozen=True)
class LaunchRunLaw:
    """`LAUNCH_RUN`'s law (the module's docstring)."""

    base: dict
    a: float
    tau_s: float
    spread_s: float = 0.0
    pre: bool = False
    hc: object = None

    @classmethod
    def load(cls, path: str, stage: int = 0, stages: int = 1) -> LaunchRunLaw:
        with open(path) as f:
            doc = json.load(f)
        law = doc.get(FIELD) if isinstance(doc, dict) else None
        if not isinstance(law, dict):
            raise ValueError(f"{path} holds no {FIELD!r} object: {LAUNCH_RUN} reads its law there")
        base, a, tau, spread = law.get("W_launch"), law.get("a"), law.get("tau_s"), law.get("spread_s", 0.0)
        if not isinstance(base, dict) or not base or not set(base) <= {"middle", "prefill"}:
            raise ValueError(f"{path}: {FIELD}.W_launch is {base!r}, not seconds by kind (middle, prefill)")
        for v in (a, tau, spread, *base.values()):
            if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) or v < 0:
                raise ValueError(f"{path}: {FIELD} states {v!r}; every number of it is finite and not negative")
        pre = law.get("pre", False)
        if not isinstance(pre, bool):
            raise ValueError(f"{path}: {FIELD}.pre is {pre!r}, not true or false")
        hc = None
        if law.get("contention") is not None:
            from atom.compass.kv.contention import Contention

            hc = Contention.of(law["contention"], stage, stages, path)
            base = hc.base
        return cls({k: float(v) for k, v in base.items()}, float(a), float(tau), float(spread), pre, hc)

    def prepare(self, end: float, work: float, spans, cap: int, state=(0, 0)) -> float:
        """The end of the work before the first kernel, `work` seconds of it priced to end at `end` where no write is in
        service."""
        if self.pre and self.hc is not None:
            return end + work * self.hc.pre_c * state[0]
        return self.run(end - work, work, spans, (), cap)[0] if self.pre else end

    def called(self, start: float, work: float, spans, starts, cap: int, state=(0, 0), z: float = 1.0) -> float:
        """The launch's seconds as far as the call knows: its writes in service, or with `hc` the ``(m, r)`` of the call and the
        launch's factor `z` (`contention`'s ``scatter``)."""
        if self.hc is not None:
            return self.hc.run(start, work, lambda t: state, (), starts, self.tau_s, z=z)[0] - start
        return self.run(start, work, spans, starts, cap)[0] - start

    def starts(self, t: float, tasks: int) -> list[float]:
        """The starts of the `tasks` write tasks of a transfer that starts at `t`."""
        return [t + j * self.spread_s for j in range(tasks)]

    def run(self, t: float, left: float, spans, starts, cap: int, until: float = math.inf) -> tuple[float, float]:
        """``(time, work left)``: the launch run from `t`, with `left` seconds of lone work to do, until they are done or
        `until`. `spans` are the stage's write tasks, each ``(start, end, tasks)``, `starts` its write tasks' starts."""
        if left <= DONE_S:
            return t, 0.0
        cuts = {x for s, e, _ in spans for x in (s, e)}
        if self.tau_s > 0:
            cuts |= {x for s in starts for x in (s, s + self.tau_s)}
        for c in [*sorted(x for x in cuts if t < x < until), until]:
            if c <= t:
                break
            if not any(s <= t < s + self.tau_s for s in starts):
                w = min(sum(n for s, e, n in spans if s <= t < e), cap)
                slow = 1.0 + self.a * w * w
                if left * slow <= c - t:
                    return t + left * slow, 0.0
                left -= (c - t) / slow
            t = c
        return t, (0.0 if left <= DONE_S else left)
