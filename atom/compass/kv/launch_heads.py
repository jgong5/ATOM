# SPDX-License-Identifier: MIT
"""``COMPASS_HOST_LAUNCH_HEADS=1`` (opt-in; unset or 0, nothing changes; #3720 item 81 H1): on
``COMPASS_HOST_LAUNCH_POOL=1``'s path a P stage's launch is the send-pool term plus a price per transfer head,
``W_launch = W[kind] + c1_s x w + c2_s x w^2 + head_s x n``, ``n`` the heads in ``[start - HEAD_LOOKBACK_S,
start + W_launch]``: the smallest fixed point (a head landing in the stretched window counts, the cascade).

A HEAD is a transfer's start on the stage's send pool: the time the stage's write tasks of one write request group
(one transfer, one task a decode rank) begin service -- in the sim the `connector` job's start (`_pool_start`, the
``KV send pool ... started at`` line), on a record the earliest ``t_serve_ns`` start of the transfer's lines in the
stage's ``<stage>.tp0.writes.jsonl`` (`atom.compass.fit.launch_pool` under ``COMPASS_FIT_HOST_LAUNCH_POOL_HEADS``).
On the stamped CAL records (item 81: calseg7ra / calseg7rb / calseg3, post-burst) a launch's own part at 4-10 tasks in
service was 45 / 79 / 148 ms (calseg7rb, w 4-7) with no / one / two or more heads in ``[w0 - 50 ms, w0 + B)``, the
same frames classified 90 s later 63 / 64 / 67 ms: the head premium is time-locked, and the send-pool term (a price
by ``w`` only) prices all three alike.

The serving stage hands each forward the heads it knows at the forward's call (`HeadTrace.handed`): the transfers
started, and the waiting write requests' FIFO starts on the send workers free then (no projection of the busy
workers' ends; a request arriving after the call is not seen). Every activity period the stage logs, for the
forwards whose windows are settled, the heads realized in their windows that they were not handed (``late``) and
handed but not realized (``early``). ``COMPASS_HOST_LAUNCH_HEADS_SHIFT_S`` (a placebo; 0 or negative, default 0)
hands the heads of ``shift`` seconds before instead, moved by ``-shift``: the same counts, decorrelated in time.

The term is the ``launch_pool`` object of the file ``COMPASS_HOST_LAUNCH_HEADS_LAW`` names (`load_term`; the fit
`atom.compass.fit.launch_pool` under ``COMPASS_FIT_HOST_LAUNCH_POOL_HEADS=1`` makes it): under the switch it replaces the
host entry's ``launch_pool`` (K, c1, c2 refit jointly with ``head_s``), so the law store is the one the unset run reads."""

from __future__ import annotations

import bisect
import collections
import json
import math
import os

#: The switch, read on the engine (the serving stage's heads) and the runner (the launch's price).
HEADS = "COMPASS_HOST_LAUNCH_HEADS"
#: The placebo's time shift (seconds, 0 or negative: only heads already started can be handed).
SHIFT = "COMPASS_HOST_LAUNCH_HEADS_SHIFT_S"
#: The file whose ``launch_pool`` object (``W_launch`` by kind, ``c1_s``, ``c2_s``, ``head_s``) the switch prices by.
LAW = "COMPASS_HOST_LAUNCH_HEADS_LAW"
#: How long before a launch's start a head still counts (item 81's class window: a head's GIL-heavy phases last
#: ~2-20 ms past its start; heads 10-60 ms before w0 cost nothing more on the records, item 76's lag profile).
HEAD_LOOKBACK_S = 0.05
#: How far past a forward's call the stage hands heads (a launch window longer than 1 s is a stall on both sides).
AHEAD_S = 2.0
#: How long a started head is kept (the placebo's shift, the lookback and the window, with room).
KEEP_S = 200.0
#: How long after a window's end it is settled, and the period of the activity lines.
SETTLED_S = 1.0
ACTIVITY_S = 10.0


def heads_on() -> bool:
    """`HEADS` set to anything but 0."""
    return os.environ.get(HEADS, "0") not in ("", "0")


def shift_s() -> float:
    """`SHIFT`: 0 unset; refused unless a finite number at or below 0."""
    v = os.environ.get(SHIFT, "")
    if v in ("", "0"):
        return 0.0
    try:
        x = float(v)
    except ValueError:
        raise ValueError(f"{SHIFT}={v!r} is not a number of seconds") from None
    if not math.isfinite(x) or x > 0:
        raise ValueError(f"{SHIFT}={v!r}: only heads already started can be handed, so the shift is 0 or negative")
    return x


def load_term(path: str) -> dict:
    """The ``launch_pool`` object of the JSON file at `path` (`LAW`); refused without one stating ``head_s``."""
    if not path:
        raise ValueError(f"{HEADS}=1 prices the launch by the launch_pool of {LAW}'s file: set it")
    with open(path) as f:
        doc = json.load(f)
    term = doc.get("launch_pool") if isinstance(doc, dict) else None
    if not isinstance(term, dict) or "head_s" not in term:
        raise ValueError(f"{path} holds no 'launch_pool' object stating head_s, which {HEADS}=1 prices by")
    return term


def count_in(heads, a: float, b: float) -> int:
    """The heads (sorted) in ``[a, b]``."""
    return bisect.bisect_right(heads, b) - bisect.bisect_left(heads, a)


def fixed_point(base: float, head_s: float, heads, start: float) -> tuple[int, float]:
    """``(n, W)``: the smallest ``W >= base`` with ``W = base + head_s x n``, ``n`` the `heads` (sorted) in
    ``[start - HEAD_LOOKBACK_S, start + W]``. ``n`` only grows with ``W``, so iterating from ``base`` reaches it in at
    most as many steps as there are heads."""
    hs = sorted(float(h) for h in heads)
    lo = start - HEAD_LOOKBACK_S
    n = count_in(hs, lo, start + base)
    for _ in range(len(hs) + 1):
        w = base + head_s * n
        m = count_in(hs, lo, start + w)
        if m == n:
            return n, w
        n = m
    return n, base + head_s * n


class HeadTrace:
    """One serving stage's heads (`HEADS`): the transfers' starts on the send pool, what each forward was handed, and
    the activity lines (``late`` / ``early`` heads per settled window), logged with `log`."""

    def __init__(self, stage: int = 0, log=None, shift: float = 0.0) -> None:
        self.stage, self._log, self.shift = stage, log, float(shift)
        self.starts: list = []  # every head's start, in order
        self.handed: collections.deque = collections.deque()  # (call, heads) not yet priced
        self.checks: list = []  # (l0, l1, heads handed) to compare once settled
        self.periods: dict = {}  # period -> [windows, heads realized, handed, late, early]
        self.next_p = None

    def start(self, t: float) -> None:
        """A transfer starts on the send pool at `t`."""
        bisect.insort(self.starts, float(t))

    def hand(self, now: float, projected=()) -> tuple:
        """The heads a forward called at `now` is handed, sorted: started ones (``shift`` before, moved by ``-shift``)
        in ``[now - 1 s, now + AHEAD_S]`` and, unshifted, the `projected` starts of the waiting write requests."""
        lo, hi = now + self.shift - 1.0, now + self.shift + AHEAD_S
        i, j = bisect.bisect_left(self.starts, lo), bisect.bisect_right(self.starts, hi)
        out = [s - self.shift for s in self.starts[i:j]]
        if self.shift == 0.0:
            out += [float(t) for t in projected if now - 1.0 <= t <= now + AHEAD_S]
        heads = tuple(sorted(out))
        self.handed.append((now, heads))
        return heads

    def priced(self, window, now: float) -> None:
        """A forward of the stage is priced: its launch ``window[:2]``, checked once settled against its heads."""
        l0, l1 = float(window[0]), float(window[1])
        got = None
        while self.handed and self.handed[0][0] <= l0:
            got = self.handed.popleft()
        if got is not None:
            self.checks.append((l0, l1, got[1]))
        self.tick(now)

    def tick(self, now: float) -> None:
        keep = []
        for l0, l1, heads in self.checks:
            if l1 + SETTLED_S > now:
                keep.append((l0, l1, heads))
                continue
            a = l0 - HEAD_LOOKBACK_S
            real = [s - self.shift for s in self.starts[bisect.bisect_left(self.starts, a + self.shift):
                                                          bisect.bisect_right(self.starts, l1 + self.shift)]]
            hand = [h for h in heads if a <= h <= l1]
            c = collections.Counter(real)
            c.subtract(collections.Counter(hand))
            late, early = sum(v for v in c.values() if v > 0), -sum(v for v in c.values() if v < 0)
            p = math.floor(l0 / ACTIVITY_S)
            if self.next_p is None:
                self.next_p = p
            row = self.periods.setdefault(p, [0, 0, 0, 0, 0])
            row[0] += 1
            row[1] += len(real)
            row[2] += len(hand)
            row[3] += late
            row[4] += early
        self.checks = keep
        if self.next_p is not None:
            while (self.next_p + 1) * ACTIVITY_S + SETTLED_S <= now and not any(
                    math.floor(l0 / ACTIVITY_S) <= self.next_p for l0, *_ in self.checks):
                p = self.next_p
                w = self.periods.pop(p, [0, 0, 0, 0, 0])
                if self._log is not None and w[0]:
                    self._log(
                        "compass: launch heads, stage %d: [%r, %r) windows %d heads realized %d handed %d late %d early %d",
                        self.stage, p * ACTIVITY_S, (p + 1) * ACTIVITY_S, w[0], w[1], w[2], w[3], w[4],
                    )
                self.next_p = p + 1
        floor = now + self.shift - KEEP_S
        if self.starts and self.starts[0] < floor:
            del self.starts[:bisect.bisect_left(self.starts, floor)]
