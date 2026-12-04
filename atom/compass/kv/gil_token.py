# SPDX-License-Identifier: MIT
"""``COMPASS_HOST_GIL_TOKEN=1`` (opt-in; unset or 0, nothing changes; #3720 item 78): a P stage's kernel launch priced
as CPython 3.12's GIL convoy with the stage's KV helper threads, on ``COMPASS_HOST_LAUNCH_POOL=1``'s path.

In ATOM each P stage process runs its kernel launch on the main thread and its P->D KV writes on Mooncake's helpers
in the same process (``mooncake-write-listener``, ``mooncake-send-worker`` x 16: msgpack, the transfer plan, the
staging gather loops, descriptors, READY notices), under one GIL. CPython 3.12 hands the GIL to a waiter only on a
drop: a holder drops on a request once the switch interval (5 ms; ATOM sets none) has passed, and a thread that
releases around a short C call (torch dispatch, the HIP launch, zmq) takes it back at once if no waiter is on-CPU
yet. Main releases ~1,000 times a launch, so it is held off for as long as a helper is runnable in Python and gets
back in only at a helper-free gap longer than its wake latency ``h`` (the convoy). Item 77's replay of the stamped
CAL records (calseg7ra/rb, calhi1, calseg2-4) over the helpers' busy segments reproduced the one-group frames, the
pre-burst and c120 w4-7 cells and the frame-level time-lock this way (``CONV(h)``).

Under the switch (`HostDeviceRecurrence._launch_pool`) a forward's ``W_launch`` is the time main needs, from its
launch's start, to get ``B`` seconds of GIL-free time (`launch_s`): blocked through the union of the stage's helper
busy segments each extended by ``h`` (gaps shorter than ``h`` merge), a continuous block of ``switch_s`` or more
giving main ``tau_s`` for each whole interval (the forced switch); segments that start inside the stretched window
count (the cascade), so the end is the fixed point of the window and its segments. With ``waiters: share`` main
instead runs at ``tau / (tau + n (q_d + h) + h)`` while ``n`` helpers are runnable (a drop signals one waiter: item
77's waiter-count hand-off). ``B`` is the launch-pool term's constant for the kind (lpoolhm4's ``K``, its w = 0
price) or a table by stage and kind; the term's ``c1_s x w + c2_s x w^2`` is NOT added: the convoy replaces the
send-pool shape, it does not add to it. Nothing else changes (``COMPASS_KV_CALL_GAP``, the helpers' own gap law,
stays as it is).

The busy segments come from the stage's own events (`GilTrace`, kept by the serving connector): ``L`` at each write
request's arrival, one a write, in turn on the one listener thread; the head phases of each write from its
transfer's start on the send pool, ``[busy, GIL-free]`` pairs in order; at each call's end ``ready0`` (a write's
first call) plus ``steady`` (bytes left: the next slot's Python), and a listener credit segment per landed slot; all
by the write's size class (its calls). The forward is handed the realized segments and those of a projection of the
stage's undecided calls (on copies, as ``transfer.project_ps`` makes them) and of the waiting write requests' starts
to ``ahead_s`` past its call (`connector.gil_busy`). Every number is a field of the ``gil_token`` object in the call
law's ``law`` (the file ``COMPASS_KV_CALL_LAW`` names; `GilTokenLaw`), so a new form needs no code."""

from __future__ import annotations

import bisect
import collections
import json
import math
import os
from dataclasses import dataclass

#: The switch; the same name on the engine (the connector's segments) and the runner (the launch's price).
GIL_TOKEN = "COMPASS_HOST_GIL_TOKEN"
#: The ``law`` object's field the token reads.
FIELD = "gil_token"
#: How long after its end a realized segment is still handed to a forward (it can still touch a launch starting then).
LOOKBACK_S = 0.01
#: How long after a period's end (a checked window's end) its segments are all known: well past any decision lag.
SETTLED_S = 1.0
WAITERS = ("off", "share")
CREDIT_AT = ("end", "next_mid")
#: The activity lines' bins of ``k`` (helper walls open at a busy stretch's end): 0, 1, 2, 3, 4-7, 8 or more.
K_BINS = (1, 2, 3, 4, 8)
#: ``COMPASS_HOST_GIL_BY_TASKS=1`` (opt-in, only with `GIL_TOKEN`; #3720 item 81 V4): each helper segment's length is
#: the law's ``by_tasks`` row for the stage's OTHER write tasks in service at the segment's start, ``c``, in place of
#: the size-class row of the field itself. On the stamped CAL records (calseg7ra / calseg7rb post, main idle) a send
#: worker's per-call Python grows with the tasks beside it (steady gap p50 0.17 ms alone, 0.35-0.65 ms with 6-8 others,
#: 0.7-1.8 ms with 9-12): the convoy main meets depends on the concurrency, which one cap per size class cannot carry.
#: A law that states ``by_tasks`` is refused with the switch unset, and the switch without one; unset, nothing changes.
BY_TASKS = "COMPASS_HOST_GIL_BY_TASKS"
#: The fields ``by_tasks`` restates, one row a bin of ``c``.
BY_TASKS_FIELDS = ("listener_s", "head", "ready0_s", "steady_s", "pre_call_s")


def by_tasks_on() -> bool:
    """`BY_TASKS` set to anything but 0."""
    return os.environ.get(BY_TASKS, "0") not in ("", "0")


def gil_token_on() -> bool:
    """`GIL_TOKEN` set to anything but 0."""
    return os.environ.get(GIL_TOKEN, "0") not in ("", "0")


def _seconds(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v >= 0


@dataclass(frozen=True)
class GilTokenLaw:
    """The token's fields (`load`): the size classes of a write by its calls (``size_upper``: a write of ``n`` calls is
    in the first class whose bound is at least ``n``, else the last), per class the listener segment, the head phases
    ``((busy, free), ...)``, the first call's ``ready0`` and the ``steady`` segment after a call that leaves bytes;
    the listener's credit work per request (``credit_request_s``, less the class's listener segment, spread over a
    landed write's calls, writes of ``credit_min_calls`` or more); ``h_s``, ``switch_s``, ``tau_s`` (None: B /
    ``n_release``), ``waiters`` (off / share) and ``q_d_s``; ``base`` (``lpoolhm4`` or ``{stage: {kind: s}}``);
    ``ahead_s`` (the projection) and ``activity_s`` (the activity lines' period). Optional, each defaulting to the
    first form: ``h_per_wall`` (0: every stretch ends with ``h``; else ``h x (1 + h_per_wall x k)``, ``k`` the helper
    walls open at the stretch's end, `union_k`), ``pre_call_s`` per class (a head segment ending at a write's first
    call's post; 0: none) and ``credit.at`` (``end``: at each call's end; ``next_mid``: a slot's credit at the
    mid-point of the write's next call, the last call's at its end plus half its length)."""

    size_upper: tuple
    listener_s: tuple
    head: tuple
    ready0_s: tuple
    steady_s: tuple
    credit_request_s: float
    credit_min_calls: int
    h_s: float
    switch_s: float
    tau_s: float | None
    n_release: int
    waiters: str
    q_d_s: float
    base: object
    ahead_s: float
    activity_s: float
    h_per_wall: float = 0.0
    pre_call_s: tuple = ()
    credit_at: str = "end"
    by_tasks: object = None

    def size(self, calls: int) -> int:
        """The size class of a write of `calls` calls."""
        return bisect.bisect_left(self.size_upper, calls)

    def row(self, field: str, c: int | None):
        """`field`'s row by size class: the field's own, or under ``by_tasks`` (`BY_TASKS`) with `c` the stage's other
        write tasks in service at the segment's start, the row of ``c``'s bin (bin ``i`` holds ``c <= upper[i]`` above
        the bin before; past the last bound, the last row)."""
        if self.by_tasks is None or c is None:
            return getattr(self, field)
        upper, rows = self.by_tasks
        return rows[field][bisect.bisect_left(upper, c)]

    def base_s(self, stage: int, kind: str, pool_w):
        """``B`` for `kind` on `stage`: the launch-pool term's constant (`pool_w`, its ``W_launch`` by kind) under
        ``lpoolhm4``, else the table's; None for a kind it states none for."""
        if self.base == "lpoolhm4":
            return pool_w.get(kind)
        return self.base.get(str(stage), {}).get(kind)

    def tau(self, base: float) -> float:
        """Main's own quantum: ``tau_s``, or ``B / n_release`` where it is None."""
        return self.tau_s if self.tau_s is not None else base / self.n_release

    @classmethod
    def of(cls, obj, where: str = FIELD) -> GilTokenLaw:
        """The law of a ``gil_token`` mapping, every field checked."""
        if not isinstance(obj, dict):
            raise ValueError(f"{where} is {obj!r}, not a mapping")
        need = ("size_upper", "listener_s", "head", "ready0_s", "steady_s", "credit", "h_s", "switch_s", "tau_s",
                "n_release", "waiters", "q_d_s", "base", "ahead_s", "activity_s")
        if missing := [n for n in need if n not in obj]:
            raise ValueError(f"{where} states no {', '.join(missing)}")
        up = obj["size_upper"]
        if not (isinstance(up, list) and all(isinstance(x, int) and not isinstance(x, bool) and x >= 1 for x in up)
                and up == sorted(set(up))):
            raise ValueError(f"{where}: size_upper {up!r} is not increasing whole numbers of calls")
        k = len(up) + 1
        for n in ("listener_s", "ready0_s", "steady_s"):
            v = obj[n]
            if not (isinstance(v, list) and len(v) == k and all(_seconds(x) for x in v)):
                raise ValueError(f"{where}: {n} {v!r} is not {k} non-negative seconds, one a size class")
        head = obj["head"]
        if not (isinstance(head, list) and len(head) == k and all(
                isinstance(c, list) and all(isinstance(p, list) and len(p) == 2 and all(_seconds(x) for x in p) for p in c)
                for c in head)):
            raise ValueError(f"{where}: head {head!r} is not {k} lists of [busy, free] seconds, one a size class")
        credit = obj["credit"]
        if not (isinstance(credit, dict) and _seconds(credit.get("per_request_s"))
                and isinstance(credit.get("min_calls"), int) and not isinstance(credit.get("min_calls"), bool)
                and credit["min_calls"] >= 1 and credit.get("at", "end") in CREDIT_AT):
            raise ValueError(f"{where}: credit {credit!r} is not {{per_request_s: seconds, min_calls: >= 1, at: {CREDIT_AT}}}")
        pre = obj.get("pre_call_s", [0.0] * k)
        if not (isinstance(pre, list) and len(pre) == k and all(_seconds(x) for x in pre)):
            raise ValueError(f"{where}: pre_call_s {pre!r} is not {k} non-negative seconds, one a size class")
        if not _seconds(obj.get("h_per_wall", 0.0)):
            raise ValueError(f"{where}: h_per_wall {obj.get('h_per_wall')!r} is not a non-negative number")
        for n in ("h_s", "q_d_s"):
            if not _seconds(obj[n]):
                raise ValueError(f"{where}: {n} {obj[n]!r} is not non-negative seconds")
        for n in ("switch_s", "ahead_s", "activity_s"):
            if not (_seconds(obj[n]) and obj[n] > 0):
                raise ValueError(f"{where}: {n} {obj[n]!r} is not positive seconds")
        if obj["tau_s"] is not None and not _seconds(obj["tau_s"]):
            raise ValueError(f"{where}: tau_s {obj['tau_s']!r} is not non-negative seconds or null (B / n_release)")
        nr = obj["n_release"]
        if not (isinstance(nr, int) and not isinstance(nr, bool) and nr >= 1):
            raise ValueError(f"{where}: n_release {nr!r} is not a positive whole number")
        if obj["waiters"] not in WAITERS:
            raise ValueError(f"{where}: waiters {obj['waiters']!r} is not one of {WAITERS}")
        base = obj["base"]
        if base != "lpoolhm4" and not (isinstance(base, dict) and base and all(
                isinstance(s, str) and s.isdigit() and isinstance(v, dict) and v
                and all(isinstance(kd, str) and _seconds(x) for kd, x in v.items()) for s, v in base.items())):
            raise ValueError(f"{where}: base {base!r} is not 'lpoolhm4' or {{stage: {{kind: seconds}}}}")
        by_tasks = cls._by_tasks(obj.get("by_tasks"), k, where)
        return cls(
            size_upper=tuple(up),
            listener_s=tuple(float(x) for x in obj["listener_s"]),
            head=tuple(tuple((float(b), float(f)) for b, f in c) for c in head),
            ready0_s=tuple(float(x) for x in obj["ready0_s"]),
            steady_s=tuple(float(x) for x in obj["steady_s"]),
            credit_request_s=float(credit["per_request_s"]),
            credit_min_calls=int(credit["min_calls"]),
            h_s=float(obj["h_s"]),
            switch_s=float(obj["switch_s"]),
            tau_s=None if obj["tau_s"] is None else float(obj["tau_s"]),
            n_release=int(nr),
            waiters=obj["waiters"],
            q_d_s=float(obj["q_d_s"]),
            base=base if base == "lpoolhm4" else {s: {kd: float(x) for kd, x in v.items()} for s, v in base.items()},
            ahead_s=float(obj["ahead_s"]),
            activity_s=float(obj["activity_s"]),
            h_per_wall=float(obj.get("h_per_wall", 0.0)),
            pre_call_s=tuple(float(x) for x in pre),
            credit_at=credit.get("at", "end"),
            by_tasks=by_tasks,
        )

    @staticmethod
    def _by_tasks(bt, k: int, where: str):
        """``by_tasks`` (`BY_TASKS`): ``{upper: [c bounds], listener_s / head / ready0_s / steady_s / pre_call_s: one row
        a bin}``, each row the form of the field itself (`k` size classes), as ``(upper, {field: rows})``; None where
        the law states none. Refused stated with the switch unset, or absent with it set."""
        if bt is None:
            if by_tasks_on():
                raise ValueError(f"{BY_TASKS}=1 sizes the segments by the tasks in service, and {where} states no by_tasks")
            return None
        if not by_tasks_on():
            raise ValueError(f"{where} states by_tasks, which only {BY_TASKS}=1 reads: set it or drop the field")
        if not isinstance(bt, dict):
            raise ValueError(f"{where}: by_tasks {bt!r} is not a mapping")
        up = bt.get("upper")
        if not (isinstance(up, list) and up and all(isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in up)
                and up == sorted(set(up))):
            raise ValueError(f"{where}: by_tasks.upper {up!r} is not increasing whole numbers of tasks")
        nb = len(up) + 1
        rows = {}
        for n in BY_TASKS_FIELDS:
            v = bt.get(n)
            if not (isinstance(v, list) and len(v) == nb):
                raise ValueError(f"{where}: by_tasks.{n} is not {nb} rows, one a bin of {up!r}")
            if n == "head":
                if not all(isinstance(r, list) and len(r) == k and all(
                        isinstance(c, list) and all(isinstance(p, list) and len(p) == 2 and all(_seconds(x) for x in p)
                                                    for p in c) for c in r) for r in v):
                    raise ValueError(f"{where}: by_tasks.head rows are not {k} lists of [busy, free] seconds")
                rows[n] = tuple(tuple(tuple((float(b), float(f)) for b, f in c) for c in r) for r in v)
            else:
                if not all(isinstance(r, list) and len(r) == k and all(_seconds(x) for x in r) for r in v):
                    raise ValueError(f"{where}: by_tasks.{n} rows are not {k} non-negative seconds, one a size class")
                rows[n] = tuple(tuple(float(x) for x in r) for r in v)
        return tuple(up), rows

    @classmethod
    def load(cls, path: str) -> GilTokenLaw:
        """The law of the ``gil_token`` object in the ``law`` of the JSON file at `path`."""
        if not path:
            raise ValueError(f"{GIL_TOKEN}=1 reads its law from the call law's file: set COMPASS_KV_CALL_LAW")
        with open(path) as f:
            doc = json.load(f)
        law = doc.get("law") if isinstance(doc, dict) else None
        if not isinstance(law, dict) or FIELD not in law:
            raise ValueError(f"{path} holds no 'law' object with a '{FIELD}' field, which {GIL_TOKEN}=1 prices by")
        return cls.of(law[FIELD], f"{path}: {FIELD}")


# -- the price ---------------------------------------------------------------------------------------------------------


def union(segs, h: float = 0.0) -> tuple[list, list]:
    """The union of the segments ``(start, end)`` (empty ones left out), each extended by `h`: its intervals' starts
    and ends, in order; touching intervals merge."""
    S, E = [], []
    for a, b in sorted((float(s[0]), float(s[1]) + h) for s in segs if s[1] > s[0]):
        if S and a <= E[-1]:
            E[-1] = max(E[-1], b)
        else:
            S.append(a)
            E.append(b)
    return S, E


def open_at(ws, we, t: float) -> int:
    """The walls open at `t` (start at or before it, end after it); `ws` / `we` their sorted starts and ends."""
    return bisect.bisect_right(ws, t) - bisect.bisect_right(we, t)


def union_k(segs, walls, h: float, per: float) -> tuple[list, list]:
    """``h_per_wall``: the union of the segments, each of its stretches extended by ``h x (1 + per x k)``, ``k`` the
    `walls` ``(start, end)`` open at the stretch's end (the helper threads runnable there, whose turns main's wake
    competes with; item 77's r77f with the sim's own walls), then merged."""
    S0, E0 = union(segs)
    ws, we = sorted(float(a) for a, b in walls), sorted(float(b) for a, b in walls)
    return union([(s, e + h * (1.0 + per * max(0, open_at(ws, we, e)))) for s, e in zip(S0, E0)])


def covered(S, E, a: float, b: float) -> float:
    """The length of the union ``(S, E)`` inside ``[a, b]``."""
    if b <= a:
        return 0.0
    out = 0.0
    for i in range(max(0, bisect.bisect_right(S, a) - 1), len(S)):
        if S[i] >= b:
            break
        lo, hi = max(S[i], a), min(E[i], b)
        if hi > lo:
            out += hi - lo
    return out


def convoy_end(S, E, start: float, base: float, switch_s: float, tau_s: float) -> float:
    """When main, needing `base` seconds of GIL-free time from `start`, has them: blocked through the union ``(S, E)``
    (merged, already extended by ``h``), a continuous block giving it `tau_s` for each whole `switch_s`; an interval
    that starts inside the stretched window counts (the cascade). A block that pays it off is left at its end (item
    77's ``CONV``)."""
    t, rem = start, base
    j = bisect.bisect_right(S, t) - 1
    if j >= 0 and E[j] > t:
        rem -= int((E[j] - t) / switch_s) * tau_s
        t = E[j]
    j = bisect.bisect_right(S, t)
    while rem > 0:
        nxt = S[j] if j < len(S) else math.inf
        if t + rem <= nxt:
            return t + rem
        rem -= nxt - t
        rem -= int((E[j] - nxt) / switch_s) * tau_s
        t = E[j]
        j += 1
    return t


def runnable(segs) -> tuple[list, list]:
    """The step function of the segments in service: its change times and the count from each."""
    T, N, n = [], [], 0
    for t, s in sorted([(float(a), 1) for a, b in segs if b > a] + [(float(b), -1) for a, b in segs if b > a]):
        n += s
        if T and T[-1] == t:
            N[-1] = n
        else:
            T.append(t)
            N.append(n)
    return T, N


def share_end(T, N, start: float, base: float, tau: float, q_d: float, h: float) -> float:
    """``waiters: share``: when main has `base` seconds of its own work done from `start`, running at ``tau / (tau +
    n (q_d + h) + h)`` while ``n`` helpers are runnable (the step function ``(T, N)``; 1 with none): each drop signals
    one waiter, so main waits ``n`` helper turns and its own wake per turn of `tau` (item 77's ``K``)."""
    j = bisect.bisect_right(T, start) - 1
    n = N[j] if j >= 0 else 0
    t, rem = start, base
    j += 1
    while rem > 0:
        r = 1.0 if n <= 0 else (tau / (tau + n * (q_d + h) + h) if tau > 0 else 0.0)
        nxt = T[j] if j < len(T) else math.inf
        if r > 0 and (nxt - t) * r >= rem:
            return t + rem / r
        if nxt == math.inf:
            return math.inf
        rem -= (nxt - t) * r
        t = nxt
        n = N[j]
        j += 1
    return t


def launch_s(law: GilTokenLaw, segs, start: float, base: float, walls=()) -> float:
    """``W_launch``: from `start` until main has had `base` of the GIL, among the busy segments `segs` (with
    ``h_per_wall``, each stretch's ``h`` grown by the `walls` open at its end)."""
    if base <= 0:
        return 0.0
    if law.waiters == "share":
        T, N = runnable(segs)
        return share_end(T, N, start, base, law.tau(base), law.q_d_s, law.h_s) - start
    S, E = union_k(segs, walls, law.h_s, law.h_per_wall) if law.h_per_wall > 0 else union(segs, law.h_s)
    return convoy_end(S, E, start, base, law.switch_s, law.tau(base)) - start


# -- the segments ------------------------------------------------------------------------------------------------------


class Segments:
    """Busy segments as a serving stage's events make them (`arrival`, `start`, `call_end`), each ``(start, end,
    kind)``: ``L`` listener, ``H`` head phase, ``S`` a call's end with bytes left (``ready0`` and / or ``steady``), ``R``
    a write's only call's ``ready0``, ``C`` listener credit. Beside them the helpers' uncapped WALLS ``(start, end,
    kind)``, while a thread is runnable (in Python or waiting for the GIL): ``WL`` a write request from its arrival to
    its listener segment's end, ``WH`` a write from its transfer's start to its first call's post, ``WS`` a write from a
    call's end to its next call's post (``h_per_wall``'s ``k``). `ends` keeps each write's last call's end by its worker
    (`project_starts`); `listener`, when the listener is next free; `last`, each write's last call end not yet followed
    by a post, keyed by ``(id(job), write)`` -- a projection's copies map to their job by `alias`."""

    def __init__(self, law: GilTokenLaw, listener: float = -math.inf, last=None, inservice=None) -> None:
        self.law = law
        self.segs: list = []
        self.walls: list = []
        self.listener = listener
        self.ends: dict = {}
        self.last: dict = {} if last is None else dict(last)
        self.alias: dict = {}
        # `BY_TASKS`: the stage's write tasks in service at a time (started by it, not ended by it); None: the rows of
        # the fields themselves.
        self.inservice = inservice if law.by_tasks is not None else None

    def _c(self, t: float, extra: int) -> int | None:
        """`BY_TASKS`: the stage's write tasks in service at `t` plus `extra` (the segment's own write and its
        transfer's other writes where the stage does not count them yet, less its own where it does), None off."""
        if self.inservice is None:
            return None
        return max(0, int(self.inservice(t)) + extra)

    def _add(self, s: float, e: float, kind: str) -> None:
        if e > s:
            self.segs.append((s, e, kind))

    def _wall(self, s: float, e: float, kind: str) -> None:
        if e > s:
            self.walls.append((s, e, kind))

    def arrival(self, a: float, calls: int, writes: int) -> None:
        """A transfer's write requests, one a write of `calls` calls, arrive at `a`: the listener takes each in turn
        (`BY_TASKS`: its segment's row by the tasks in service when it takes it; the request is not one yet)."""
        k = self.law.size(calls)
        for _ in range(writes):
            s = max(a, self.listener)
            d = self.law.row("listener_s", self._c(s, 0))[k]
            self.listener = s + d
            self._add(s, s + d, "L")
            self._wall(a, s + d, "WL")

    def start(self, t: float, calls: int, writes: int) -> None:
        """A transfer of `writes` writes of `calls` calls starts on the send pool at `t`: each write's head phases
        (`BY_TASKS`: the row by the stage's tasks in service at `t`, which do not count this transfer yet, and its
        other writes)."""
        phases = self.law.row("head", self._c(t, writes - 1))[self.law.size(calls)]
        for _ in range(writes):
            x = t
            for busy, free in phases:
                self._add(x, x + busy, "H")
                x += busy + free

    def call_end(self, t: float, job, j: int, first: bool, left: bool, post: float | None = None) -> None:
        """Write `j` of `job` (`transfer.StageServe`: ``a`` its start, ``n`` calls a write, ``workers``) ends a call
        posted at `post` (None: `t`) at `t`."""
        law, n = self.law, job.n
        k = law.size(n)
        post = t if post is None else post
        key = (self.alias.get(id(job), id(job)), j)
        if first:
            pcs = law.row("pre_call_s", self._c(post, -1))  # `BY_TASKS`: the write itself in service, not beside it
            pre = pcs[k] if pcs else 0.0
            self._add(post - pre, post, "H")
            self._wall(job.a, post, "WH")
        else:
            prev = self.last.get(key)
            if prev is not None:
                self._wall(prev, post, "WS")
        if left:
            self.last[key] = t
        else:
            self.last.pop(key, None)
        c = self._c(t, -1)
        d = (law.row("ready0_s", c)[k] if first else 0.0) + (law.row("steady_s", c)[k] if left else 0.0)
        self._add(t, t + d, "S" if left else "R")
        if law.credit_request_s > 0 and n >= law.credit_min_calls:
            q = max(0.0, law.credit_request_s - law.listener_s[k]) / n
            if law.credit_at == "end":
                self._add(t, t + q, "C")
            else:  # next_mid: the previous slot's credit at this call's mid-point; the last slot's at its end + half
                if not first:
                    m = (post + t) / 2
                    self._add(m, m + q, "C")
                if not left:
                    m = t + (t - post) / 2
                    self._add(m, m + q, "C")
        if not left:
            workers = getattr(job, "workers", None)
            if workers is not None:
                self.ends[workers[j]] = t


class GilTrace(Segments):
    """`GIL_TOKEN`: one serving stage's realized busy segments, the forwards they are handed to, and its activity
    lines: every `activity_s` of simulated time, the segments starting in it by kind, the transfers started (groups),
    the union's busy seconds, and for the forwards priced in it the realized busy seconds of their launch window not
    handed (``late``: a write request or start not known at the forward's call, a projection moved) and handed but
    not realized (``early``), and those whose launch ran past the projection (``past``). Logged with `log`."""

    def __init__(self, law: GilTokenLaw, stage: int = 0, log=None, inservice=None) -> None:
        super().__init__(law, inservice=inservice)
        self.stage, self._log = stage, log
        self.counts: collections.Counter = collections.Counter()  # (period, kind) -> segments
        self.groups: collections.Counter = collections.Counter()  # period -> transfers started
        self.handed: collections.deque = collections.deque()  # (call, horizon, segments) not yet priced
        self.checks: list = []  # (l0, l1, horizon, segments) to compare once realized
        self.checked: dict = {}  # period -> [windows, late, early, past, handed busy]
        self.next_p = None  # the first period not yet logged

    def _period(self, t: float) -> int:
        return math.floor(t / self.law.activity_s)

    def _add(self, s: float, e: float, kind: str) -> None:
        if e > s:
            self.segs.append((s, e, kind))
            p = self._period(s)
            if self.next_p is None:
                self.next_p = p
            # a segment of a period already logged (none is expected: one starts by its decision) is kept, not counted
            if p >= self.next_p:
                self.counts[(p, kind)] += 1

    def start(self, t: float, calls: int, writes: int) -> None:
        p = self._period(t)
        if self.next_p is None or p >= self.next_p:
            self.groups[p] += 1
        super().start(t, calls, writes)

    def realized(self, now: float) -> list:
        """The realized segments a launch from `now` on can meet, ``(start, end)``."""
        return [(s, e) for s, e, _ in self.segs if e > now - LOOKBACK_S]

    def realized_walls(self, now: float) -> list:
        """The realized walls open at `now` or later, ``(start, end)``."""
        return [(s, e) for s, e, _ in self.walls if e > now - LOOKBACK_S]

    def handed_to(self, now: float, horizon: float, segs) -> None:
        """A forward called at `now` is handed `segs`, projected to `horizon`."""
        self.handed.append((now, horizon, segs))

    def priced(self, window, now: float) -> None:
        """A forward of the stage is priced: its launch ``window[:2]``, checked against what it was handed once its
        segments are all realized."""
        l0, l1 = float(window[0]), float(window[1])
        got = None
        while self.handed and self.handed[0][0] <= l0:
            got = self.handed.popleft()
        if got is not None:
            self.checks.append((l0, l1, got[1], got[2]))
        self.tick(now)

    def tick(self, now: float) -> None:
        """Compare the windows and log the periods whose segments are all realized by `now`; forget the rest."""
        law = self.law
        keep = []
        for l0, l1, horizon, segs in self.checks:
            if l1 + SETTLED_S > now:
                keep.append((l0, l1, horizon, segs))
                continue
            RS, RE = union([(s, e) for s, e, _ in self.segs if e > l0 and s < l1])
            HS, HE = union([x for x in segs if x[1] > l0 and x[0] < l1])
            r, hd = covered(RS, RE, l0, l1), covered(HS, HE, l0, l1)
            both = _both(RS, RE, HS, HE, l0, l1)
            c = self.checked.setdefault(self._period(l0), [0, 0.0, 0.0, 0, 0.0])
            c[0] += 1
            c[1] += r - both
            c[2] += hd - both
            c[3] += l1 > horizon
            c[4] += hd
        self.checks = keep
        if self.next_p is None and self.checked:
            self.next_p = min(self.checked)
        if self.next_p is None:
            return
        while (self.next_p + 1) * law.activity_s + SETTLED_S <= now and not any(
                self._period(l0) <= self.next_p for l0, *_ in self.checks):
            p = self.next_p
            a, b = p * law.activity_s, (p + 1) * law.activity_s
            S, E = union([(s, e) for s, e, _ in self.segs if e > a and s < b])
            busy = covered(S, E, a, b)
            n = {k: self.counts.pop((p, k), 0) for k in "LHSRC"}
            w = self.checked.pop(p, [0, 0.0, 0.0, 0, 0.0])
            # k at each busy stretch's end in the period: the helper walls open there (h_per_wall's count)
            ws = sorted(s for s, e, _ in self.walls)
            we = sorted(e for s, e, _ in self.walls)
            kb = [0] * (len(K_BINS) + 1)
            for e in E:
                if a <= e < b:
                    kb[bisect.bisect_right(K_BINS, open_at(ws, we, e))] += 1
            if self._log is not None and (any(n.values()) or w[0] or any(kb)):
                self._log(
                    "compass: GIL token activity, stage %d: [%r, %r) L %d H %d groups %d S %d R %d C %d busy %.6f s; "
                    "windows %d late %.6f s early %.6f s past %d handed %.6f s; k at stretch ends 0/1/2/3/4-7/8+ %s",
                    self.stage, a, b, n["L"], n["H"], self.groups.pop(p, 0), n["S"], n["R"], n["C"], busy,
                    w[0], w[1], w[2], w[3], w[4], "/".join(str(x) for x in kb),
                )
            self.next_p = p + 1
        floor = min([self.next_p * law.activity_s, now] + [l0 for l0, *_ in self.checks]) - LOOKBACK_S
        if any(x[1] <= floor for x in self.segs):
            self.segs = [x for x in self.segs if x[1] > floor]
        if any(x[1] <= floor for x in self.walls):
            self.walls = [x for x in self.walls if x[1] > floor]


def _both(RS, RE, HS, HE, a: float, b: float) -> float:
    """The length inside ``[a, b]`` covered by both unions."""
    out, i, j = 0.0, 0, 0
    while i < len(RS) and j < len(HS):
        lo, hi = max(RS[i], HS[j], a), min(RE[i], HE[j], b)
        if hi > lo:
            out += hi - lo
        if RE[i] < HE[j]:
            i += 1
        else:
            j += 1
    return out


def project_starts(segs: Segments, waiting, free_at, floor: float, now: float, horizon: float, calls_of, writes: int) -> None:
    """The waiting write requests' starts on the send pool, FIFO, each once `writes` workers are free (`free_at`, each
    worker's projected free time) and no earlier than its arrival, the previous start (`floor`) and `now`, up to
    `horizon`: their head phases onto `segs`."""
    free = sorted(free_at)
    for pair, transfer_id, a, blocks in waiting:
        if len(free) < writes:
            break
        t = max(a, floor, now, free[writes - 1])
        if not t < horizon:
            break
        segs.start(t, calls_of(blocks), writes)
        free = sorted(free[writes:] + [math.inf] * writes)
        floor = t
