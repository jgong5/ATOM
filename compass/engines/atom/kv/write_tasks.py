# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""``COMPASS_KV_WRITE_TASKS=<law file>`` (opt-in, on both sides of a run whose prefill
stages serve their own writes, the stages on `contention.LAUNCH_RUN`'s law; unset,
nothing changes): a KV transfer is one write request and one write task a decode rank.

ATOM's decode runs a write-request thread a tensor-parallel rank. It waits for the
device to end the forward its rank launched last, then asks every prefill stage for
the rank's part of the transfer. A stage's listener thread takes the requests one by
one and hands each to the send pool, where it starts once one thread is free. Unset, a
transfer is one request, whose writes start together once as many threads as ranks are
free.

The file's ``write_tasks`` object states:

- for decode, ``late``, each rank's chance to find its next forward launched already
  when it asks: it then waits for that one too and asks a step late. A slow rank does
  so with chance ``slow_late`` where that is more; each rank is one, for the whole run,
  with chance ``slow_share``. Each decode engine draws its own, from the whole number
  `RANK_SEED`, 0 unset;
- for prefill, ``receipt_s``, the least time between two requests a stage's listener
  takes. Each costs it a hand-over of the interpreter lock besides, `contention`'s
  ``gap(k) - gap(1)``, ``k`` the threads that want the lock.

On MiniMax-M3.1's CAL records at 160 sessions the requests of a transfer, sent within
1.5 ms, came 0.55 ms apart on a stage where one thread wanted the lock, 1.8 ms where
three or four did and 3.5 ms where seven to nine did; at 120 sessions 9 to 26 % less. A
rank asked a step late for 2 to 6 % of its transfers at 160 sessions and for 0.3 to 2 %
at 120, five ranks of 32 for 73 to 78 % of theirs, for as long as their server lived.

A stage's notice leaves with the last write of its transfer. Each write pauses a launch
at its own start: `contention`'s ``spread_s`` and the serve model's ``stagger_s``, which
part the writes that start together, are not read."""

from __future__ import annotations

import dataclasses
import itertools
import math
import os
import random

from compass.cost.json_file import read_json
from compass.engines.atom.kv.contention import Contention, _numbers
from compass.engines.atom.kv.host_rest import _object

WRITE_TASKS = "COMPASS_KV_WRITE_TASKS"
RANK_SEED = "COMPASS_KV_RANK_SEED"


def write_tasks_on() -> bool:
    """Whether `WRITE_TASKS` names a law file."""
    return bool(os.environ.get(WRITE_TASKS))


@dataclasses.dataclass(frozen=True)
class WriteTasks:
    """The law, each field the file's, as the module's docstring names it."""

    receipt_s: float
    late: tuple[float, ...]
    slow_late: float
    slow_share: float

    @classmethod
    def load(cls, path: str, ranks: int) -> WriteTasks:
        """The law in the file at `path` for a decode of `ranks` ranks; refused where
        a field is missing, malformed, not one of the law's or stated for another
        count of ranks."""
        doc, at = read_json(path), f"{path}: write_tasks"
        stated = doc.get("write_tasks") if isinstance(doc, dict) else None
        law = _object(stated, [f.name for f in dataclasses.fields(cls)], at)
        late = _numbers(law["late"], ranks, f"{at}.late")
        names = ("receipt_s", "slow_late", "slow_share")
        receipt_s, *slow = _numbers(
            [law[n] for n in names], len(names), f"{at}'s {', '.join(names)}"
        )
        if max(*late, *slow) > 1:
            raise ValueError(f"{at} states a chance above 1: {law}")
        return cls(receipt_s, late, *slow)

    def receipts(
        self, a: float, last: float, ranks: int, lock: Contention, k: int
    ) -> list[float]:
        """When a stage's listener, which took its last request at `last`, takes each
        of those of `ranks` ranks that arrive at `a`: `k` threads want the `lock` at
        the first, and each write it hands over wants it at the next."""
        out = []
        for j in range(ranks):
            last = max(a, last + self.receipt_s) + (lock.gap(k + j) - lock.gap(1))
            out.append(last)
        return out


class LateRanks:
    """Which ranks of the decode engine `who` ask a step late, drawn by `law`: `slow`
    its slow ranks, `chances` each rank's chance."""

    def __init__(self, law: WriteTasks, who: str) -> None:
        seed = os.environ.get(RANK_SEED) or "0"
        if not seed.isdecimal():
            raise ValueError(f"{RANK_SEED}={seed!r} is refused: not a whole number")
        self._seed, self._transfers = f"{int(seed)}|{who}", itertools.count()
        draw = random.Random(f"{self._seed}|slow")
        ranks = range(len(law.late))
        self.slow = tuple(r for r in ranks if draw.random() < law.slow_share)
        self.chances = tuple(
            max(p, law.slow_late) if r in self.slow else p
            for r, p in enumerate(law.late)
        )

    def draw(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """The ranks that ask in time for the engine's next transfer, and those that
        ask a step late."""
        draw = random.Random(f"{self._seed}|{next(self._transfers)}")
        late = tuple(r for r, p in enumerate(self.chances) if draw.random() < p)
        return tuple(r for r in range(len(self.chances)) if r not in late), late


@dataclasses.dataclass
class RankWrites:
    """The writes of one transfer on a stage, one a decode rank: how many have not ended
    yet, the first start and last end of those that have, and when the last write-done
    leaves."""

    left: int
    start: float = math.inf
    end: float = -math.inf
    notice: float = -math.inf

    def ended(self, start: float, end: float, notice: float) -> bool:
        """One of them ended; whether it was the last."""
        self.left, self.start = self.left - 1, min(self.start, start)
        self.end, self.notice = max(self.end, end), max(self.notice, notice)
        return not self.left
