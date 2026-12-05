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
host entry's ``launch_pool`` (K, c1, c2 refit jointly with ``head_s``), so the law store is the one the unset run reads.

With the term's ``head_rate_window_s`` (commit 3; absent: as before) the heads a forward cannot know at its call are priced in
expectation inside the same fixed point: ``W = W[kind] + c1 w + c2 w^2 + head_s (n + lam x max(0, start + W - max(call,
start - HEAD_LOOKBACK_S)))``, ``lam`` the stage's own transfer starts per second over the ``head_rate_window_s`` before the
call (started heads only: causal), ``n`` the heads handed (`fixed_point_exp`). The c8 smokes of commits 1-2 handed 48 of 98
heads realized in the settled windows: half start after the call, which precedes the launch by 10-47 ms (p50). The activity
lines then add, per settled window, the bias (handed + expected - realized heads): its mean, sd and bins."""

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
#: The term's field for the expected unseen heads' rate window (seconds, positive, at most RATE_MAX_S).
RATE_FIELD = "head_rate_window_s"
RATE_MAX_S = 60.0
#: The activity lines' bins of a window's bias (handed + expected - realized heads).
BIAS_BINS = (-1.0, -0.25, 0.25, 1.0)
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
    rate_window(term, path)
    return term


def rate_window(term: dict, where: str = "the term"):
    """The term's `RATE_FIELD`, None where it states none; refused unless positive seconds up to `RATE_MAX_S`."""
    if RATE_FIELD not in term:
        return None
    v = term[RATE_FIELD]
    if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) or not 0 < v <= RATE_MAX_S:
        raise ValueError(f"{where}: {RATE_FIELD} {v!r} is not positive seconds up to {RATE_MAX_S}")
    return float(v)


#: ``COMPASS_HOST_LAUNCH_HEADS_POP=1`` (opt-in, with `HEADS`; unset or 0, nothing changes; #3720 S88 FHI 12-05): the heads'
#: POPULATION price. On a record (CAL folds calseg7rb / 2 / 3 / 4, stages pooled, w 0-16, post-burst) a launch with ``n`` heads in
#: the FIXED window ``[start - POP_BEFORE_S, start + POP_AFTER_S]`` exceeds its stage's no-head launch at the same tasks in service
#: by ``n (a + b (n - 1) + c L)``, ``L`` its own rank's Store loads in service at the start (a worker took them, they have not
#: ended), capped at ``l_cap``: per head, per other head (the convoy) and per load. Every one of those threads runs Python in the
#: stage's process beside the forward's launch loop and takes the GIL back after each runtime call: a transfer's head is its first
#: slot's gather launch loop (ATOM ``mooncake_connector._write_staging_slot``, item 82's ``genq``); a load is its windows' keys,
#: get, ``prepare_block_id_groups``, unpack launch and fence (``kv_store/worker.py`` ``_do_load_req`` / ``_copy_in_place``, on
#: ``OFFLOAD_LOAD_WORKERS`` threads; ``atom_lmcache_staging.run_staged_pipeline``: "each of those releases the GIL and has to take
#: it back ... about an interpreter switch interval apiece"). The sim's helper-host term (item 82) prices the helpers' own wall
#: time and the send-pool term prices ``w``; neither prices main's launch for the heads (the sim's head - steady launch is ~0 on
#: COMBO4D), so this term adds main-side time only. It replaces ``head_s``'s fixed point (``head_s`` must be 0) and needs
#: `RATE_FIELD`: the heads a forward cannot know at its call are priced in expectation, Poisson at the stage's own rate.
POP = "COMPASS_HOST_LAUNCH_HEADS_POP"
#: The term's field: ``{"a_s", "b_s", "c_s", "l_cap"}`` and, for the placebo arm only, ``l_fixed`` (L read as that constant).
POP_FIELD = "head_pop"
#: The fixed window the population term counts heads in, around the launch's start (the fit's window: exogenous to the launch's
#: own length, which a window to the launch's end would select on).
POP_BEFORE_S = 0.05
POP_AFTER_S = 0.10


def pop_on() -> bool:
    """`POP` set to anything but 0."""
    return os.environ.get(POP, "0") not in ("", "0")


def pop_term(term: dict, where: str = "the term") -> dict:
    """The term's `POP_FIELD` as `pop_price` reads it; refused unless ``a_s``, ``b_s``, ``c_s`` are finite seconds, not negative,
    and ``l_cap`` a positive whole number, and refused beside a ``head_s`` other than 0 or without `RATE_FIELD`."""
    p = term.get(POP_FIELD) if isinstance(term, dict) else None
    if not isinstance(p, dict):
        raise ValueError(f"{where} states no {POP_FIELD!r} object, which {POP}=1 prices the heads by")
    out = {}
    for f in ("a_s", "b_s", "c_s"):
        v = p.get(f)
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) or v < 0:
            raise ValueError(f"{where}: {POP_FIELD}.{f} {v!r} is not seconds, not negative")
        out[f] = float(v)
    cap = p.get("l_cap")
    if not isinstance(cap, int) or isinstance(cap, bool) or cap < 1:
        raise ValueError(f"{where}: {POP_FIELD}.l_cap {cap!r} is not a positive whole number")
    out["l_cap"] = cap
    if "l_fixed" in p:  # the placebo arm: every launch reads L as this constant (its CAL mean at heads)
        lf = p["l_fixed"]
        if not isinstance(lf, (int, float)) or isinstance(lf, bool) or not math.isfinite(lf) or lf < 0:
            raise ValueError(f"{where}: {POP_FIELD}.l_fixed {lf!r} is not a load count, not negative")
        out["l_fixed"] = float(lf)
    h = term.get("head_s", 0.0)
    if h != 0:
        raise ValueError(f"{where}: {POP}=1 replaces head_s's price: head_s must be 0, not {h!r}")
    if rate_window(term, where) is None:
        raise ValueError(f"{where}: {POP}=1 prices the heads a forward cannot know at its call in expectation: state {RATE_FIELD}")
    return out


def pop_price(pop: dict, heads, start: float, lam: float, call: float, loads: int) -> tuple[int, float, float]:
    """``(n, T, e)``: ``n`` the handed `heads` in ``[start - POP_BEFORE_S, start + POP_AFTER_S]``; ``e = lam x max(0, start +
    POP_AFTER_S - max(call, start - POP_BEFORE_S))`` the expected heads started after the call (Poisson at the stage's rate);
    ``T = a (n + e) + b (n (n - 1) + 2 n e + e^2) + c min(L, l_cap) (n + e)`` -- the population price's expectation."""
    if not (math.isfinite(start) and math.isfinite(lam) and math.isfinite(call)) or lam < 0:
        raise ValueError(f"{POP}: a forward at {start!r} handed rate {lam!r} at {call!r}")
    if not isinstance(loads, int) or isinstance(loads, bool) or loads < 0:
        raise ValueError(f"{POP}: a forward handed {loads!r} Store loads in service")
    lo, hi = start - POP_BEFORE_S, start + POP_AFTER_S
    n = count_in(sorted(float(h) for h in heads), lo, hi)
    e = lam * max(0.0, hi - max(float(call), lo))
    L = pop["l_fixed"] if "l_fixed" in pop else min(loads, pop["l_cap"])
    t = pop["a_s"] * (n + e) + pop["b_s"] * (n * (n - 1) + 2 * n * e + e * e) + pop["c_s"] * L * (n + e)
    return n, t, e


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


def fixed_point_exp(base: float, head_s: float, heads, start: float, lam: float, call: float) -> tuple[int, float, float]:
    """``(n, W, e)``: `fixed_point` with the expected unseen heads (`RATE_FIELD`): the smallest ``W >= base`` with ``W = base +
    head_s (n + e)``, ``n`` the `heads` in ``[start - HEAD_LOOKBACK_S, start + W]``, ``e = lam x max(0, start + min(W, AHEAD_S)
    - max(call, start - HEAD_LOOKBACK_S))``; for each ``n`` solved in closed form (``head_s x lam < 1``; else the expectation is
    taken at ``W = AHEAD_S``), ``n`` grown until it holds (it only grows with ``W``)."""
    hs = sorted(float(h) for h in heads)
    lo = start - HEAD_LOOKBACK_S
    c = max(float(call), lo)
    k = head_s * lam

    def solve(n):
        c0 = base + head_s * n
        if k <= 0:
            return c0, 0.0
        if k < 1:
            w = (c0 + k * (start - c)) / (1 - k)  # W = c0 + k (start + W - c)
            if start + w <= c:
                return c0, 0.0
            if w <= AHEAD_S:
                return w, lam * (start + w - c)
        e = lam * max(0.0, start + AHEAD_S - c)
        return c0 + head_s * e, e

    n = count_in(hs, lo, start + base)
    w, e = solve(n)
    for _ in range(len(hs) + 1):
        m = count_in(hs, lo, start + w)
        if m == n:
            return n, w, e
        n = m
        w, e = solve(n)
    return n, w, e


class HeadTrace:
    """One serving stage's heads (`HEADS`): the transfers' starts on the send pool, what each forward was handed, and
    the activity lines (``late`` / ``early`` heads per settled window; with `rate_window` the expected unseen heads'
    calibration), logged with `log`."""

    def __init__(self, stage: int = 0, log=None, shift: float = 0.0, rate_window: float | None = None) -> None:
        self.stage, self._log, self.shift = stage, log, float(shift)
        self.rate_window = rate_window
        self.rate = None  # (call, lam) of the last hand, under `rate_window`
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
        lam = None
        if self.rate_window is not None:  # causal: the heads started in the window before the call (shifted alike)
            a, b = now + self.shift - self.rate_window, now + self.shift
            lam = (bisect.bisect_right(self.starts, b) - bisect.bisect_left(self.starts, a)) / self.rate_window
            self.rate = (now, lam)
        self.handed.append((now, heads, lam))
        return heads

    def priced(self, window, now: float) -> None:
        """A forward of the stage is priced: its launch ``window[:2]``, checked once settled against its heads."""
        l0, l1 = float(window[0]), float(window[1])
        got = None
        while self.handed and self.handed[0][0] <= l0:
            got = self.handed.popleft()
        if got is not None:
            self.checks.append((l0, l1, got[1], got[0], got[2]))
        self.tick(now)

    def tick(self, now: float) -> None:
        keep = []
        for l0, l1, heads, call, lam in self.checks:
            if l1 + SETTLED_S > now:
                keep.append((l0, l1, heads, call, lam))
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
            row = self.periods.setdefault(p, [0, 0, 0, 0, 0, 0.0, 0.0, 0.0, [0] * (len(BIAS_BINS) + 1)])
            row[0] += 1
            row[1] += len(real)
            row[2] += len(hand)
            row[3] += late
            row[4] += early
            if lam is not None:  # the expected unseen heads of the window as priced: lam x (l1 - max(call, l0 - lookback))
                exp = lam * max(0.0, l1 - max(call, a))
                bias = len(hand) + exp - len(real)
                row[5] += exp
                row[6] += bias
                row[7] += bias * bias
                row[8][bisect.bisect_left(BIAS_BINS, bias)] += 1
        self.checks = keep
        if self.next_p is not None:
            while (self.next_p + 1) * ACTIVITY_S + SETTLED_S <= now and not any(
                    math.floor(l0 / ACTIVITY_S) <= self.next_p for l0, *_ in self.checks):
                p = self.next_p
                w = self.periods.pop(p, [0, 0, 0, 0, 0, 0.0, 0.0, 0.0, [0] * (len(BIAS_BINS) + 1)])
                if self._log is not None and w[0] and self.rate_window is None:
                    self._log(
                        "compass: launch heads, stage %d: [%r, %r) windows %d heads realized %d handed %d late %d early %d",
                        self.stage, p * ACTIVITY_S, (p + 1) * ACTIVITY_S, w[0], w[1], w[2], w[3], w[4],
                    )
                elif self._log is not None and w[0]:
                    mb = w[6] / w[0]
                    sd = math.sqrt(max(0.0, w[7] / w[0] - mb * mb))
                    self._log(
                        "compass: launch heads, stage %d: [%r, %r) windows %d heads realized %d handed %d late %d early %d "
                        "expected %.3f; bias (handed + expected - realized) mean %.4f sd %.4f, bins <-1/-1..-0.25/-0.25..0.25/"
                        "0.25..1/>1 %s",
                        self.stage, p * ACTIVITY_S, (p + 1) * ACTIVITY_S, w[0], w[1], w[2], w[3], w[4], w[5], mb, sd,
                        "/".join(str(x) for x in w[8]),
                    )
                self.next_p = p + 1
        floor = now + self.shift - KEEP_S
        if self.starts and self.starts[0] < floor:
            del self.starts[:bisect.bisect_left(self.starts, floor)]
