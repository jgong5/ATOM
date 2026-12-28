# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""``COMPASS_HOST_LAUNCH_RUN=<law file>`` (opt-in; unset, nothing changes): a
serving prefill stage's launches and its KV send threads are priced on the
interpreter lock they share.

A stage's process runs Python under one lock. Its main thread needs it to
launch a forward's kernels, its send threads to plan, gather and post their
writes; a send thread lets go of it in an RDMA call and while it waits for the
device. So what slows the others is

    m = the stage's write tasks in service - its calls on the wire
        - its writes that wait ``idle_s`` or longer for the device,

and a send thread meets ``k = max(1, m)`` contenders, itself included, and one
more while the main thread launches. On MiniMax-M3.1's CAL records the gap
between two calls of a write rises from 0.2 ms at k = 1 to 6.3 ms at k = 17, on
one curve a stage whatever the load, whether the last contender is a write or
the main thread.

The file's ``launch_run`` object states ``tau_s``, ``spread_s`` (else 0),
``pre`` (else false) and ``contention``, which holds the rest; its other fields
are not read. They price:

- a launch: ``W_launch[kind][stage]`` seconds of lone work, done at speed
  ``1 / (1 + z (c m^g + b r))``, ``r`` the calls on the wire, and not at all for
  ``tau_s`` after each write's start, where its thread plans, pins and gathers.
  For these pauses alone a transfer's writes start ``spread_s`` apart, as each
  decode rank asks once its own device has caught up. The clock runs through
  the launch while the writes beside it are decided (`connector.run_launch`);
- with ``pre``, the main thread's work before the launch, `W_pre`, at speed
  ``1 / (1 + pre_c m)``, m read at the forward's call;
- a write's head, from its start to its first ask, ``head_s[size][bin(k)]``, in
  place of the serve model's gather and `helper_host`'s head;
- the gap from a call's end to its write's next ask, ``gap_s[stage][k - 1]``,
  the row's last entry past its end;
- a write's tail, from its last call's end to its own, ``tail_s[size][bin(k)]``,
  the last ``tail_b_s`` of it after its write-done.

``size`` is the write's class by its calls (`helper_host.size_of`), ``bin(k)``
the one of ``k_bins`` that holds k, the last one past them.

A law with a ``scatter`` object is a launch's mean, and each launch draws its
own ``z``, 1 without one: ``ln z = mu + sigma (e_n + theta e_(n-1)) /
sqrt(1 + theta^2)``, ``e_n`` standard normal, n counting the stage's launches,
drawn from the whole number `SEED_ENV`, 0 unset. Without one a seed is refused."""

from __future__ import annotations

import bisect
import dataclasses
import math
import os
import random

from compass.cost.json_file import finite, read_json
from compass.engines.atom.kv.helper_host import SIZES, size_of

LAUNCH_RUN = "COMPASS_HOST_LAUNCH_RUN"
SEED_ENV = "COMPASS_HOST_LAUNCH_SEED"
#: The launch kinds a law prices, `overrides.forward_shape`'s of a prefill stage.
KINDS = ("middle", "prefill")
#: A launch with less lone work left than this many seconds is done.
DONE_S = 1e-9


def launch_run_on() -> bool:
    """Whether `LAUNCH_RUN` names a law file."""
    return bool(os.environ.get(LAUNCH_RUN))


def _number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and finite(v)


def _numbers(v, n: int, what: str) -> tuple[float, ...]:
    """The list `v` of `n` finite numbers, none negative, as floats; any other
    `v` is refused, naming `what`."""
    if not (isinstance(v, list) and len(v) == n and all(_number(x) for x in v)):
        raise ValueError(f"{what} is {v!r}, not {n} finite numbers")
    if min(v, default=0.0) < 0:
        raise ValueError(f"{what} is {v!r}, and a number of it is negative")
    return tuple(float(x) for x in v)


def _table(v, keys, n: int, what: str) -> dict[str, tuple[float, ...]]:
    """`v`'s `_numbers` by key, one list of `n` for each of `keys`."""
    if not isinstance(v, dict) or set(v) != set(keys):
        raise ValueError(f"{what} is {v!r}, not one list for each of {', '.join(keys)}")
    return {k: _numbers(v[k], n, f"{what}.{k}") for k in keys}


@dataclasses.dataclass(frozen=True)
class Contention:
    """One stage's law, each number as the module's docstring names it; `bins`
    holds the last k of each of ``k_bins``."""

    stage: int
    tau_s: float
    spread_s: float
    pre: bool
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
    scatter: tuple | None = None
    seed: int = 0

    @classmethod
    def load(cls, path: str, stage: int = 0, stages: int = 1) -> Contention:
        """The law of stage `stage` of `stages` in the file at `path`; refused
        where a field is missing or malformed, or stated for another count of
        stages."""
        doc = read_json(path)
        run = doc.get("launch_run") if isinstance(doc, dict) else None
        law = run.get("contention") if isinstance(run, dict) else None
        if not isinstance(law, dict):
            raise ValueError(  # noqa: TRY004 - a refusal, not a wrong argument type
                f"{path} holds no launch_run.contention object, the law "
                f"{LAUNCH_RUN} reads there"
            )
        at = f"{path}: launch_run"
        tau, spread = _numbers(
            [run.get("tau_s"), run.get("spread_s", 0.0)], 2, f"{at}'s tau_s, spread_s"
        )
        pre = run.get("pre", False)
        if not isinstance(pre, bool):
            raise ValueError(  # noqa: TRY004 - as above
                f"{at}.pre is {pre!r}, not true or false"
            )
        at += ".contention"
        names = ("c", "g", "b", "pre_c", "idle_s")
        numbers = _numbers(
            [law.get(n) for n in names], len(names), f"{at}'s {', '.join(names)}"
        )
        base = _table(law.get("W_launch"), KINDS, stages, f"{at}.W_launch")
        gaps, bins = law.get("gap_s"), law.get("k_bins")
        if not isinstance(gaps, list) or len(gaps) != stages:
            raise ValueError(f"{at}.gap_s is {gaps!r}, not one row a stage of {stages}")
        row = gaps[stage]
        row = _numbers(
            row, len(row) if isinstance(row, list) else 2, f"{at}.gap_s[{stage}]"
        )
        if len(row) < 2 or list(row) != sorted(row):
            raise ValueError(
                f"{at}.gap_s[{stage}] is {gaps[stage]!r}; a gap is stated for one "
                "contender and more, and none falls as they grow"
            )
        pairs = isinstance(bins, list) and all(
            isinstance(b, list) and [type(x) for x in b] == [int, int] for b in bins
        )
        if (
            not (bins and pairs)
            or [lo for lo, _ in bins] != [1, *(hi + 1 for _, hi in bins[:-1])]
            or any(lo > hi for lo, hi in bins)
        ):
            raise ValueError(f"{at}.k_bins is {bins!r}, which does not tile 1, 2, ...")
        tables = [
            _table(law.get(name), SIZES, len(bins), f"{at}.{name}")
            for name in ("head_s", "tail_s", "tail_b_s")
        ]
        scatter = law.get("scatter")
        if scatter is not None:
            names = ("mu", "sigma", "theta")
            stated = isinstance(scatter, dict) and [scatter.get(n) for n in names]
            if not (stated and all(map(_number, stated)) and scatter["sigma"] >= 0):
                raise ValueError(
                    f"{at}.scatter is {scatter!r}, not finite mu, sigma and theta, "
                    "sigma not negative"
                )
            scatter = tuple(float(x) for x in stated)
        seed = os.environ.get(SEED_ENV)
        if seed and scatter is None:
            raise ValueError(
                f"{SEED_ENV}={seed!r} is refused: {at} states no scatter, and no "
                "launch draws from it"
            )
        if not (seed or "0").isdecimal():
            raise ValueError(f"{SEED_ENV}={seed!r} is refused: not a whole number")
        return cls(
            stage,
            tau,
            spread,
            pre,
            {kind: row[stage] for kind, row in base.items()},
            *numbers,
            row,
            tuple(hi for _, hi in bins),
            *tables,
            scatter,
            int(seed or 0),
        )

    def factor(self, n: int) -> float:
        """The stage's `n`-th launch's ``z``."""
        if self.scatter is None:
            return 1.0
        mu, sigma, theta = self.scatter

        def e(i: int) -> float:
            return random.Random(f"{self.seed}|{self.stage}|{i}").gauss(0.0, 1.0)

        return math.exp(
            mu + sigma * (e(n) + theta * e(n - 1)) / math.sqrt(1.0 + theta * theta)
        )

    def _bin(self, k: int) -> int:
        return min(bisect.bisect_left(self.bins, k), len(self.bins) - 1)

    def head(self, calls: int, k: int) -> float:
        """The seconds from the start of a write of `calls` calls to its first ask."""
        return self.heads[size_of(calls)][self._bin(k)]

    def gap(self, k: int) -> float:
        """The seconds from a call's end to its write's next ask."""
        return self.gaps[min(k, len(self.gaps)) - 1]

    def tail(self, calls: int, k: int) -> tuple[float, float]:
        """``(A, B)`` of a write of `calls` calls: its write-done leaves A after
        its last call's end, and it ends B later."""
        size, i = size_of(calls), self._bin(k)
        tail = self.tails[size][i]
        b = min(self.tail_bs[size][i], tail)
        return tail - b, b

    def slow(self, m: int, r: int, z: float = 1.0) -> float:
        """How many times its lone seconds a launch's work takes beside `m`
        contending writes and `r` calls on the wire."""
        return 1.0 + z * ((self.c * m**self.g if m > 0 else 0.0) + self.b * r)

    def prepared(self, end: float, work: float, m: int) -> float:
        """The end of the main thread's `work` before its launch, which ends at
        `end` with no write contending."""
        return end + work * self.pre_c * m if self.pre else end

    def write_starts(self, t: float, writes: int) -> list[float]:
        """Where the `writes` of a transfer started at `t` pause a launch."""
        return [t + j * self.spread_s for j in range(writes)]

    def called(self, start: float, work: float, state, starts, z: float) -> float:
        """The seconds of a launch of `work` from `start` as its forward's call
        knows them: ``state``, the call's ``(m, r)``, for all of it."""
        return self.run(start, work, lambda t: state, (), starts, z=z)[0] - start

    def run(self, t: float, left: float, state, cuts, starts, until=math.inf, z=1.0):
        """``(time, lone work left)`` of a launch with `left` seconds of it to do
        at `t`, run until it is done or to `until`: ``state(t)``, its ``(m, r)``,
        holds from each of `cuts` to the next, and each of `starts` pauses it."""
        if left <= DONE_S:
            return t, 0.0
        paused = [x for s in starts for x in (s, s + self.tau_s)]
        for x in [*sorted({x for x in (*cuts, *paused) if t < x < until}), until]:
            if x <= t:
                break
            if not any(s <= t < s + self.tau_s for s in starts):
                slow = self.slow(*state(t), z)
                if left * slow <= x - t:
                    return t + left * slow, 0.0
                left -= (x - t) / slow
            t = x
        return t, (0.0 if left <= DONE_S else left)
