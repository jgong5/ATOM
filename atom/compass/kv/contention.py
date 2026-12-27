# SPDX-License-Identifier: MIT
"""The ``contention`` object of `launch_run.LAUNCH_RUN`'s law file (opt-in with it; a file without one, nothing changes): a
serving P stage's main thread and its KV send workers take turns on one lock, and both are priced by who asks for it.

A stage's process runs Python under one lock (the GIL). Its main thread needs it to launch a forward's kernels, its send
workers need it to plan, gather and post their writes. A worker lets go of it in an RDMA call and while it waits for the
device. So what slows the others is not the number of writes in service but

    m = the stage's write tasks in service - its calls on the wire - its writes waiting for the device,

and a send worker meets ``k = max(1, m) + 1 while the main thread launches``, itself included. On MiniMax-M3.1's CAL records
(seven folds at c160 and c120, four stages) the gap between two calls of a write rises from 0.2 ms at k = 1 to 6.3 ms at k = 17
on one curve a stage, whatever the load and whether the k-th one is a write or the main thread; the laws it replaces count
every write in service in the launch, and no launch in the writes' gaps.

Priced, all from the law file:

- a write's head, from its start to its first call, ``head_s[size][bin(k)]``, k read at the write's start; the call is asked
  then, and waits for the device as any other. It takes the place of the serve model's gather and `helper_host`'s excess;
- the gap from a call's end to the write's next ask, ``gap_s[stage][k - 1]``, k read at the call's end;
- the tail from the last call's end to the end of the write, ``tail_s[size][bin(k)]``, of which ``tail_b_s`` follows the
  write-done;
- a launch: ``W_launch[kind][stage]`` seconds of lone work at speed ``1 / (1 + c m^g + b r)``, ``r`` the calls on the wire, and
  none for ``tau_s`` after a write's start (`launch_run.LaunchRunLaw`), followed from decision to decision while it runs;
- the main thread's work before a launch, a few short turns at the lock, at speed ``1 / (1 + pre_c m)``.

A wait for the device counts once it is ``idle_s`` long.

With a ``scatter`` object (absent, nothing changes) the law above is a launch's mean, and each launch has its own factor ``z`` on
what contention adds: speed ``1 / (1 + z (c m^g + b r))``, ``ln z = mu + sigma (e_n + theta e_(n-1)) / sqrt(1 + theta^2)``, ``e_n``
standard normal, one draw a launch of a stage, from `SEED_ENV`. On the seven CAL folds sigma is 0.47 to 0.55 at every load and
stage, and ``mu`` keeps the mean. The factor is drawn at the call and holds for the whole launch; the writes and the main
thread's other work have none. Importing this module loads no third-party package."""

from __future__ import annotations

import bisect
import dataclasses
import math
import os
import random

#: The law file's object, in ``launch_run``.
FIELD = "contention"
SIZES = ("1", "2-8", "9+")
#: `scatter`: the integer its draws start from; unset, 0.
SEED_ENV = "COMPASS_HOST_LAUNCH_SEED"
#: A launch's lone work left under this many seconds is done (`launch_run.DONE_S`).
DONE_S = 1e-9


def size_of(calls: int) -> str:
    """A write's size class by its calls."""
    return "1" if calls <= 1 else ("2-8" if calls <= 8 else "9+")


def _numbers(v, n: int, what: str) -> tuple:
    if not isinstance(v, list) or len(v) != n or not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x >= 0 for x in v):
        raise ValueError(f"contention: {what} must hold {n} finite numbers, none negative")
    return tuple(float(x) for x in v)


@dataclasses.dataclass(frozen=True)
class Contention:
    """The law of one stage (the module's docstring)."""

    stage: int
    base: dict
    c: float
    g: float
    b: float
    pre_c: float
    idle_s: float
    gaps: tuple
    bins: tuple
    heads: dict
    tails: dict
    tail_bs: dict
    scatter: tuple = ()
    seed: int = 0

    @classmethod
    def of(cls, doc, stage: int, stages: int, path: str = "") -> Contention:
        """The law of `stage` of `stages` from the file's object `doc`; refused with a field missing or for another count of stages."""
        if not isinstance(doc, dict):
            raise ValueError(f"{path}: {FIELD} is {doc!r}, not an object")
        gaps, base = doc.get("gap_s"), doc.get("W_launch")
        if not isinstance(gaps, list) or len(gaps) != stages:
            raise ValueError(f"{path}: {FIELD}.gap_s states {len(gaps) if isinstance(gaps, list) else 'no'} stages, the run has {stages}")
        if not isinstance(base, dict) or set(base) != {"middle", "prefill"}:
            raise ValueError(f"{path}: {FIELD}.W_launch must state middle and prefill")
        bins = doc.get("k_bins")
        if not isinstance(bins, list) or not bins or bins[0][0] != 1 or any(bins[i + 1][0] != bins[i][1] + 1 for i in range(len(bins) - 1)):
            raise ValueError(f"{path}: {FIELD}.k_bins must tile 1, 2, ... without a hole")
        c, g, b, pre_c, idle = _numbers([doc.get(k) for k in ("c", "g", "b", "pre_c", "idle_s")], 5, "c, g, b, pre_c, idle_s")
        tab = lambda name: {s: _numbers((doc.get(name) or {}).get(s), len(bins), f"{name}[{s}]") for s in SIZES}
        row = _numbers(gaps[stage], len(gaps[stage]), f"gap_s[{stage}]")
        if list(row) != sorted(row) or len(row) < 2:
            raise ValueError(f"{path}: {FIELD}.gap_s[{stage}] falls with k")
        return cls(stage, {k: _numbers(v, stages, f"W_launch[{k}]")[stage] for k, v in base.items()}, c, g, b, pre_c, idle, row,
                   tuple(int(y) for _, y in bins), tab("head_s"), tab("tail_s"), tab("tail_b_s"), *cls._scatter(doc.get("scatter"), path))

    @staticmethod
    def _scatter(doc, path: str) -> tuple:
        """``((mu, sigma, theta), seed)`` of the file's `scatter` object, ``((), 0)`` without one."""
        if doc is None:
            return (), 0
        if not isinstance(doc, dict) or set(doc) != {"mu", "sigma", "theta"} or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in doc.values()) or doc["sigma"] < 0:
            raise ValueError(f"{path}: {FIELD}.scatter is {doc!r}, not finite mu, sigma (not negative) and theta")
        return (float(doc["mu"]), float(doc["sigma"]), float(doc["theta"])), int(os.environ.get(SEED_ENV, "0"))

    def factor(self, n: int) -> float:
        """The factor ``z`` of the stage's `n`-th launch; 1 without a `scatter`."""
        if not self.scatter:
            return 1.0
        mu, sigma, theta = self.scatter
        e = lambda i: random.Random(f"{self.seed}|{self.stage}|{i}").gauss(0.0, 1.0)
        return math.exp(mu + sigma * (e(n) + theta * e(n - 1)) / math.sqrt(1.0 + theta * theta))

    def _bin(self, k: int) -> int:
        return min(bisect.bisect_left(self.bins, k), len(self.bins) - 1)

    def gap(self, k: int) -> float:
        """The seconds from a call's end to the write's next ask with `k` contenders."""
        return self.gaps[min(max(k, 1), len(self.gaps)) - 1]

    def head(self, calls: int, k: int) -> float:
        """The seconds from a write's start to its first ask."""
        return self.heads[size_of(calls)][self._bin(max(k, 1))]

    def tail(self, calls: int, k: int) -> tuple:
        """``(A, B)``: the write-done leaves A after the last call's end, the worker is free B after that."""
        s, i = size_of(calls), self._bin(max(k, 1))
        b = min(self.tail_bs[s][i], self.tails[s][i])
        return self.tails[s][i] - b, b

    def slow(self, m: int, r: int, z: float = 1.0) -> float:
        """How many times as long the main thread's work takes with `m` contending writes and `r` calls on the wire, `z` the
        launch's own factor."""
        if z == 1.0:
            return 1.0 + (self.c * m**self.g if m > 0 else 0.0) + self.b * r
        return 1.0 + z * ((self.c * m**self.g if m > 0 else 0.0) + self.b * r)

    def run(self, t: float, left: float, state, cuts, starts, tau_s: float, until: float = math.inf, z: float = 1.0) -> tuple:
        """``(time, work left)``: the launch run from `t`, with `left` seconds of lone work to do, until they are done or
        `until`. ``state(t) -> (m, r)`` holds from each of `cuts` to the next; `starts`: the stage's write starts; `z`: `factor`."""
        if left <= DONE_S:
            return t, 0.0
        cuts = {x for x in cuts if t < x < until}
        if tau_s > 0:
            cuts |= {x for s in starts for x in (s, s + tau_s) if t < x < until}
        for x in [*sorted(cuts), until]:
            if x <= t:
                break
            if not any(s <= t < s + tau_s for s in starts):
                slow = self.slow(*state(t), z)
                if left * slow <= x - t:
                    return t + left * slow, 0.0
                left -= (x - t) / slow
            t = x
        return t, (0.0 if left <= DONE_S else left)
