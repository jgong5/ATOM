# SPDX-License-Identifier: MIT
"""``COMPASS_KV_WRITE_TASKS=<law file>`` (opt-in, on both sides of a P/D run whose prefill stages serve their own writes under
`contention`'s law; unset, nothing changes): every decode rank asks for its own write, and every write is a task of its own.

ATOM's decode runs one write-request thread a tensor-parallel rank (Mooncake's connector): it waits for the forward its rank
launched last, then posts the rank's request to every prefill stage. A stage's listener thread takes the requests one by one and
hands each to the send pool, where it starts once one thread is free. The simulator had one request a transfer, which started all
its writes together, once as many threads as ranks were free.

From the law file's ``write_tasks`` object:

- the prefill side: a request is taken ``receipt_s`` after the one before it at the earliest, and each costs the listener one
  hand-over of the interpreter's lock, ``gap(k) - gap(1)`` of `contention`. On MiniMax-M3.1's CAL records the four requests of a
  transfer, sent within 1.5 ms, came 0.55 ms apart on a stage with no other thread at work, 1.8 ms with three or four, 3.5 ms
  with seven to nine, at c160 and at c120 alike;
- the decode side: ``late``, each rank's chance to ask a whole step late. Its thread then found the rank's next forward launched
  already, and waits for that one. On the CAL records 2 to 6 % of a rank's requests; and one rank in six (``slow_share``) is a
  step late with ``slow_late`` of its requests for as long as its server lives. `SLOW_ENV` names the slow ranks (``1,3``) or
  ``none``; unset, they are drawn. The draws start from `SEED_ENV`.

A transfer is done, and its stage's notice leaves, with the last of its writes. Importing this module loads no third-party
package."""

from __future__ import annotations

import dataclasses
import json
import math
import os
import random

WRITE_TASKS = "COMPASS_KV_WRITE_TASKS"
#: The law file's object.
FIELD = "write_tasks"
#: The integer the draws start from; unset, 0.
SEED_ENV = "COMPASS_KV_RANK_SEED"
#: The decode ranks a whole step late with most requests: their numbers, ``none``, or unset to draw them.
SLOW_ENV = "COMPASS_KV_SLOW_RANKS"
FIELDS = ("receipt_s", "late", "slow_late", "slow_share")


def write_tasks_on() -> bool:
    """`WRITE_TASKS` names a law file."""
    return os.environ.get(WRITE_TASKS, "") not in ("", "0")


def _number(v, what: str, most: float = math.inf) -> float:
    if not isinstance(v, (int, float)) or isinstance(v, bool) or not 0 <= v <= most:
        raise ValueError(f"{FIELD}.{what} is {v!r}, not a number from 0 to {most}")
    return float(v)


@dataclasses.dataclass(frozen=True)
class WriteTasks:
    """The law (the module's docstring) of a run whose decode has ``len(late)`` ranks."""

    receipt_s: float
    late: tuple
    slow: tuple
    seed: str

    @classmethod
    def load(cls, path: str, ranks: int, who: str = "") -> WriteTasks:
        """The law in the JSON file at `path`, for a decode of `ranks` ranks; every field stated or refused. `who` names the
        decode deployment, whose draws are its own."""
        with open(path) as f:
            doc = json.load(f)
        law = doc.get(FIELD) if isinstance(doc, dict) else None
        if not isinstance(law, dict) or set(law) != set(FIELDS):
            raise ValueError(f"{path}: {FIELD} must state {', '.join(FIELDS)}")
        late = law["late"]
        if not isinstance(late, list) or len(late) != ranks:
            raise ValueError(f"{path}: {FIELD}.late is {late!r}, not one chance for each of the decode's {ranks} ranks")
        late, seed = [_number(p, "late", 1.0) for p in late], f"{int(os.environ.get(SEED_ENV, '0'))}|{who}"
        share, chance = _number(law["slow_share"], "slow_share", 1.0), _number(law["slow_late"], "slow_late", 1.0)
        named = os.environ.get(SLOW_ENV, "")
        if named == "none":
            slow = ()
        elif named:
            slow = tuple(sorted({int(r) for r in named.split(",")}))
            if slow[0] < 0 or slow[-1] >= ranks:
                raise ValueError(f"{SLOW_ENV}={named} names a rank the decode's {ranks} do not have")
        else:
            draw = random.Random(f"{seed}|slow")
            slow = tuple(r for r in range(ranks) if draw.random() < share)
        return cls(_number(law["receipt_s"], "receipt_s"), tuple(max(p, chance) if r in slow else p for r, p in enumerate(late)), slow, seed)

    def part(self, n: int) -> tuple:
        """``(ranks that ask after the step, ranks that ask one step later)`` of the decode's `n`-th request."""
        draw = random.Random(f"{self.seed}|{n}")
        behind = tuple(r for r, p in enumerate(self.late) if draw.random() < p)
        return tuple(r for r in range(len(self.late)) if r not in behind), behind

    def receipts(self, a: float, last: float, ranks: int, hc, k: int) -> list[float]:
        """When a stage's listener has taken the requests of `ranks` ranks that arrive at `a`, its last one before them at
        `last`: `k` threads ask for the lock at the first, and each write it hands over asks for it at the next."""
        out = []
        for j in range(ranks):
            last = max(a, last + self.receipt_s) + (hc.gap(k + j) - hc.gap(1))
            out.append(last)
        return out


@dataclasses.dataclass
class Group:
    """A transfer's writes on one stage: how many are still to end, its first start, its last end, and when its notice leaves."""

    left: int
    start: float = math.inf
    end: float = -math.inf
    notice: float = -math.inf

    def ended(self, start: float, end: float, notice: float) -> bool:
        """One of its writes ended; whether that was the last."""
        self.left, self.start = self.left - 1, min(self.start, start)
        self.end, self.notice = max(self.end, end), max(self.notice, notice)
        return self.left == 0
