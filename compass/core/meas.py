# SPDX-License-Identifier: MIT
"""Clock overlap counters, for measurement only (jgong5/ATOM#6216; this module
lives on a measurement branch that never lands).

Off unless ``COMPASS_MEAS_DIR`` is set in the run's environment, which every
process of the run inherits: an absolute directory, or ``out`` for
``<out_dir>/meas`` of the run file. Each process then writes one JSON file
there at its run's end (and again at exit): the authority's host
``authority.<pid>.json``, each LP runtime ``lp.<lp>[.<member>].<pid>.json``.
`scripts/compass/meas_read.py` turns them into tables.

Every counter is a pure observer. It wraps the authority's and the runtime's
methods on the instance, calls each original exactly once with the same
arguments, returns its result and raises its error, and reads state only
after (or, for `_check_send`, peeks without popping) the call; a standing
promise's function is wrapped to keep the value its one call returned. No
grant, stamp, send, promise, floor or order changes, and nothing here is in
`atom_digest` (`runtime.install`, the only hook there, is `COMPASS_ONLY`).
Wall times are `time.monotonic()`; they vary with the wall order, as the
summary's cost half does.

The authority side (`attach_authority`), from the first request on:

- each LP is running from a grant to its next wait (`_wait`), waiting from
  that wait to its next grant; ``mask_wall`` sums the wall each set of
  running LPs held (a bitmask over ``lps``), so any pair's overlap, such as
  engine-D's with each prefill stage, is the sum over masks holding both;
- per LP: calls by kind, own steps reported by kind (`_catch_up`), grants by
  kind (``+refined`` for the refined LBTS, ``recovered``), the authority's
  wall inside its calls, and distributions (count, sum, log2 histogram) of
  run and wait intervals, of each grant's wall to its next call, and of each
  grant's headroom, ceiling less the grant (``wide`` likewise);
- ``holds``: each time `_due` finds an LP held, the term `_held_by` names,
  by (LP, binder, kind, group): ``plain`` (``+floor`` under a send floor in
  force), ``declared``, or a lead group's ``standing@clock`` (its promise at or
  below the binder's clock: stale), ``standing@promise``, ``floor-group``,
  ``send-floor``, ``promise``, ``lead:idle`` / ``lead:N`` / ``lead:pending``
  (a declared reaction, least sends included, from an idle NER, from N, or
  from a pending arrival or timer);
- ``waits``: each wait by (LP, its last binder, kind, group, the binder's
  state at the grant): count, wall sum, a log2 histogram, the binder's
  remaining running wall after the grant (0 when it waits; the wall to its
  next wait when it runs) and the sum of ``min(wait, remaining)``. A grant
  with no hold is ``unheld``, a recovery's ``recovery``, one made on the
  refined LBTS ``refined<-`` its last plain binder;
- ``snaps``: every ``COMPASS_MEAS_SNAP_S`` wall seconds (default 30) the
  cumulative mask walls, calls, grants and waits, to read a window.

The runtime side (`attach_runtime`): per request kind, the wall inside
``conn.send`` (on the authority's host it serves the request), inside
``conn.recv`` (blocked) and from the send to the grant's return; per
standing channel (serve lead), each call's ``P_open`` (the least end over its
open writes), whether it lies below ``now + least`` (open writes cap the
promise), the promise's raise and its lead over the clock; per floor group,
the floor each TAR or NER states (none, ``inf``, at the clock, ahead); per
checked send, its margin over each bound `_check_send` holds it to.
"""

import atexit
import json
import math
import os
import threading
import time

ENV = "COMPASS_MEAS_DIR"
SNAP_ENV = "COMPASS_MEAS_SNAP_S"
_RUN_ENV = "ATOM_COMPASS_RUN"  # `compass.core.runfile.ENV`
_RUNNING, _TAR, _NER = "running", "TAR", "NER"
_INF = math.inf
_mono = time.monotonic
_attached: dict = {}  # id(instance) -> its counters, kept alive here
_paths: dict = {}  # a file's name -> how many in this process took it


def _path(out: str, stem: str) -> str:
    """``<out>/<stem>.<pid>.json``, ``.<k>`` before ``.json`` for the k-th
    later one in this process."""
    k = _paths.get(stem, 0)
    _paths[stem] = k + 1
    return os.path.join(out, f"{stem}.{os.getpid()}" + (f".{k}" if k else "") + ".json")


def where() -> str | None:
    """The directory the counters go to, or None when they are off."""
    value = os.environ.get(ENV)
    if not value:
        return None
    if value in ("1", "out"):
        try:
            with open(os.environ[_RUN_ENV]) as f:
                return os.path.join(json.load(f)["out_dir"], "meas")
        except (KeyError, OSError, ValueError):
            return None
    return value


def _bucket(x: float) -> str:
    """``e`` for ``x`` in ``[2**(e-1), 2**e)`` seconds; ``0``, ``neg``, ``inf``."""
    if x > 0.0:
        return "inf" if x == _INF else str(math.frexp(x)[1])
    return "0" if x == 0.0 else ("neg" if x < 0.0 else "nan")


def _num(x):
    return x if x is None or math.isfinite(x) else str(x)


class _Dist:
    """Count, finite count and sum, min, max and log2 histogram of a span."""

    __slots__ = ("h", "hi", "lo", "n", "nf", "s")

    def __init__(self) -> None:
        self.n, self.nf, self.s, self.lo, self.hi, self.h = 0, 0, 0.0, _INF, -_INF, {}

    def add(self, x: float) -> None:
        self.n += 1
        if -_INF < x < _INF:
            self.nf += 1
            self.s += x
        self.lo = min(self.lo, x)
        self.hi = max(self.hi, x)
        b = _bucket(x)
        self.h[b] = self.h.get(b, 0) + 1

    def record(self) -> dict:
        return {
            "n": self.n,
            "n_finite": self.nf,
            "sum": self.s,
            "min": _num(self.lo) if self.n else None,
            "max": _num(self.hi) if self.n else None,
            "log2_hist": dict(sorted(self.h.items())),
        }


def _write(path: str, record: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    part = f"{path}.part"
    with open(part, "w") as f:
        json.dump(record, f, sort_keys=True)
    os.replace(part, path)


class _Wait:
    """One (LP, binder, kind, group, binder's state) key's waits."""

    __slots__ = ("h", "mins", "n", "open", "rem", "wall")

    def __init__(self) -> None:
        self.n, self.wall, self.mins, self.rem, self.open, self.h = (
            0,
            0.0,
            0.0,
            0.0,
            0,
            {},
        )


class AuthorityMeas:
    """The authority side (the module text)."""

    def __init__(self, a, out: str) -> None:
        self.a, self.out = a, out
        self.path = _path(out, "authority")
        ids = list(a._ids)
        self.names = [i.name for i in ids]
        self.bit = {i: 1 << k for k, i in enumerate(ids)}
        self.mask = 0
        self.t0 = self.t_last = self.t_end = None
        self.epoch0 = None
        self.mask_wall: dict = {}
        self.snap_s = float(os.environ.get(SNAP_ENV) or 30.0)
        self.snap_at = _INF
        self.snaps: list = []
        self.calls = {i: {} for i in ids}
        self.steps = {i: {} for i in ids}
        self.grants = {i: {} for i in ids}
        self.busy = dict.fromkeys(ids, 0.0)
        self.run = {i: _Dist() for i in ids}
        self.waitd = {i: _Dist() for i in ids}
        self.to_call = {i: _Dist() for i in ids}
        self.headroom = {i: _Dist() for i in ids}
        self.wide = {i: _Dist() for i in ids}
        self.no_ceiling = dict.fromkeys(ids, 0)
        self.wait_t0: dict = {}
        self.grant_t: dict = {}
        self.asked: dict = {}
        self.binder: dict = {}
        self.holds: dict = {}
        self.waits: dict = {}
        self.pending: dict = {}
        self.labels: dict = {}
        self.standing = getattr(a, "_standing", {})
        self.gfloor = getattr(a, "_gfloor", {})
        self.written = 0
        o = {
            name: getattr(a, name)
            for name in ("on_request", "_wait", "_grant", "_due", "_catch_up")
            + ("_finish", "_end_client_run")
        }
        self.orig = o

        def on_request(lp, kind, *args, **kwargs):
            t = _mono()
            if self.t0 is None:
                self._start(t)
            i = a._lp.get(lp, lp)
            calls = self.calls.get(i)
            if calls is not None:
                calls[kind] = calls.get(kind, 0) + 1
                if self.asked.get(i) is False:
                    self.asked[i] = True
                    self.to_call[i].add(t - self.grant_t[i])
            try:
                return o["on_request"](lp, kind, *args, **kwargs)
            finally:
                if calls is not None:
                    self.busy[i] += _mono() - t

        def _wait(lp, kind, t, daemon):
            o["_wait"](lp, kind, t, daemon)
            now = _mono()
            self._flip(lp, False, now)
            g = self.grant_t.get(lp)
            if g is not None:
                self.run[lp].add(now - g)
            self.wait_t0[lp] = now
            self.binder[lp] = None
            self._flush(lp, now, False)

        def _grant(i, g, recovered=False):
            # Counted before the call: a grant to an LP with members may join
            # its next round inside it (`_wake`), a wait that follows this one.
            was, target = a._state[i], a._target[i]
            hint = a._hint
            refined = hint is not None and hint[0] is i
            now = _mono()
            short = was == _TAR and target is not None and g < target
            kind = "recovered" if recovered else ("ARRIVAL" if short else was)
            if refined:
                kind += "+refined"
            grants = self.grants[i]
            grants[kind] = grants.get(kind, 0) + 1
            self._flip(i, True, now)
            t0 = self.wait_t0.pop(i, None)
            if t0 is not None:
                self._waited(i, now - t0, now, recovered, refined)
            self.grant_t[i], self.asked[i] = now, False
            out = o["_grant"](i, g, recovered)
            released = out[2]
            ceiling = getattr(released, "ceiling", None)
            if ceiling is None:
                self.no_ceiling[i] += 1
            else:
                self.headroom[i].add(ceiling - g)
            wide = getattr(released, "wide", None)
            if wide is not None:
                self.wide[i].add(wide - g)
            return out

        def _due(i, n):
            least = o["_due"](i, n)
            if least is None:
                held = a._held_by.get(i)
                if held is not None:
                    key = self._classify(i, held, n)
                    self.binder[i] = key
                    hk = (i, key[0], key[1], key[2])
                    self.holds[hk] = self.holds.get(hk, 0) + 1
            return least

        def _catch_up(lp, steps, log, member):
            if steps:
                i = a._lp.get(lp, lp)
                mine = self.steps.get(i)
                if mine is not None:
                    for step in steps:
                        mine[step[0]] = mine.get(step[0], 0) + 1
            return o["_catch_up"](lp, steps, log, member)

        def _finish():
            out = o["_finish"]()
            now = _mono()
            self._advance(now)  # the run's last span, then nothing more
            self.t_end, self.t_last = now, None
            for j in list(self.pending):
                self._flush(j, now, True)
            self.write()
            return out

        def _end_client_run():
            out = o["_end_client_run"]()
            self._resync(_mono())
            return out

        a.on_request, a._wait, a._grant, a._due = on_request, _wait, _grant, _due
        a._catch_up, a._finish, a._end_client_run = _catch_up, _finish, _end_client_run
        at_end = getattr(a, "write_at_end", None)
        if at_end is not None:

            def write_at_end(*args, **kwargs):
                try:
                    return at_end(*args, **kwargs)
                finally:
                    self.write()

            a.write_at_end = write_at_end
        atexit.register(self.write)

    # -- state ------------------------------------------------------------

    def _start(self, t: float) -> None:
        self.t0 = self.t_last = t
        self.epoch0 = time.time()
        self.snap_at = t + self.snap_s

    def _advance(self, t: float) -> None:
        """The running set held from the last change to `t`."""
        last = self.t_last
        if last is not None and t > last:
            m = self.mask
            self.mask_wall[m] = self.mask_wall.get(m, 0.0) + (t - last)
            self.t_last = t

    def _flip(self, i, running: bool, t: float) -> None:
        if self.t_last is None:
            return
        self._advance(t)
        b = self.bit[i]
        self.mask = self.mask | b if running else self.mask & ~b
        if t >= self.snap_at:
            self.snap_at = t + self.snap_s
            self.snaps.append(self._snap(t))

    def _resync(self, t: float) -> None:
        """After a call that sets states itself (`_finish`, `_end_client_run`)."""
        if self.t_last is None:
            return
        state = self.a._state
        for i, b in self.bit.items():
            running = state[i] == _RUNNING and i in self.grant_t
            if running != bool(self.mask & b):
                self._flip(i, running, t)

    def _label(self, j, g: int) -> str:
        labels = self.labels.get(j)
        if labels is None:
            groups = self.a._grouped(j, channels=True)
            labels = self.labels[j] = []
            for chs in groups:
                names = sorted({c.name.partition("->")[2] for c in chs})
                more = f",+{len(names) - 2}" if len(names) > 2 else ""
                labels.append(",".join(names[:2]) + more)
        return labels[g] if g < len(labels) else f"g{g}"

    def _classify(self, i, held, n: float) -> tuple:
        """(binder, kind, group) of the term `_held_by` names for `i` at `n`."""
        a = self.a
        lead, j, x = held
        if lead is None:
            floored = a._floor.get(j) is not None and j in a._floored[i]
            return (j, "plain+floor" if floored else "plain", "-")
        if lead is False:
            return (j, "declared", "-")
        starts = a._starts.get(j)
        if starts is None:
            return (j, "lead?", "-")
        g = 0
        for s, h in zip(starts, x):
            if s + h <= n:
                break
            g += 1
        else:
            return (j, "lead?", "-")
        group = a._groups[j][g]
        name, s = group[0], starts[g]
        floor_group = group[2] if len(group) > 2 else None
        floors = self.gfloor.get(j)
        if name is not None and name in self.standing:
            kind = "standing@clock" if s <= a._now[j] else "standing@promise"
        elif floors and type(floor_group) is str and floor_group in floors:
            kind = "floor-group"
        elif floor_group is True and a._floor.get(j) is not None:
            kind = "send-floor"
        elif name is not None and a._promise.get(name, -_INF) == s:
            kind = "promise"
        elif a._state[j] == _NER and not a._busy.get(j):
            kind = "lead:idle"
        elif s == a._nv[j]:
            kind = "lead:N"
        else:
            kind = "lead:pending"
        return (j, kind, self._label(j, g))

    def _waited(self, i, wall: float, now: float, recovered, refined) -> None:
        b = self.binder.pop(i, None)
        if recovered:
            j, kind, label = None, "recovery", "-"
        elif b is None:
            j, kind, label = None, "unheld", "-"
        else:
            j, kind, label = b
            if refined:
                kind = "refined<-" + kind
        state = "-" if j is None else self.a._state[j]
        key = (i, j, kind, label, state)
        w = self.waits.get(key)
        if w is None:
            w = self.waits[key] = _Wait()
        w.n += 1
        w.wall += wall
        bk = _bucket(wall)
        w.h[bk] = w.h.get(bk, 0) + 1
        self.waitd[i].add(wall)
        if state == _RUNNING:
            self.pending.setdefault(j, []).append((w, wall, now))

    def _flush(self, j, now: float, still: bool) -> None:
        """`j` waits at `now` (or the run ends, `still` running): each wait it
        released while running gets the wall it ran on."""
        for w, wall, at in self.pending.pop(j, ()):
            rem = now - at
            w.rem += rem
            w.mins += min(wall, rem)
            w.open += still

    # -- output -----------------------------------------------------------

    def _rel(self, t):
        return None if t is None or self.t0 is None else t - self.t0

    def _wait_rows(self, t: float | None = None) -> list:
        # A binder still running at `t` (a write before the run's end): its
        # waits so far, each with the wall it has run since, as open.
        extra = {}
        for pending in self.pending.values() if t is not None else ():
            for w, wall, at in pending:
                e = extra.setdefault(id(w), [0.0, 0.0, 0])
                e[0] += min(wall, t - at)
                e[1] += t - at
                e[2] += 1
        rows = []
        for (i, j, kind, label, state), w in self.waits.items():
            mins, rem, still = extra.get(id(w), (0.0, 0.0, 0))
            rows.append(
                [i.name, "-" if j is None else j.name, kind, label, state]
                + [w.n, w.wall, w.mins + mins, w.rem + rem, w.open + still]
                + [dict(sorted(w.h.items()))]
            )
        return rows

    def _snap(self, t: float) -> dict:
        return {
            "t": t - self.t0,
            "mask_wall": [[m, s] for m, s in self.mask_wall.items()],
            "calls": {i.name: sum(c.values()) for i, c in self.calls.items()},
            "grants": {i.name: sum(c.values()) for i, c in self.grants.items()},
            "waits": [
                [
                    i.name,
                    "-" if j is None else j.name,
                    kind,
                    label,
                    state,
                    w.n,
                    w.wall,
                    w.mins,
                ]
                for (i, j, kind, label, state), w in self.waits.items()
            ],
        }

    def record(self) -> dict:
        a = self.a
        t = self.t_end if self.t_end is not None else _mono()
        mask_wall = dict(self.mask_wall)
        if self.t_end is None and self.t_last is not None and t > self.t_last:
            mask_wall[self.mask] = mask_wall.get(self.mask, 0.0) + (t - self.t_last)

        def per_lp(d, f=lambda v: v):
            return {i.name: f(v) for i, v in d.items()}

        starts = getattr(a, "starts", None) or []
        ends = getattr(a, "ends", None) or []
        return {
            "side": "authority",
            "pid": os.getpid(),
            "lps": self.names,
            "t0_epoch": self.epoch0,
            "wall": self._rel(t),
            "ended": self.t_end is not None,
            "client_runs": [
                [self._rel(s), self._rel(e)] for s, e in zip(starts, [*ends, None])
            ],
            "mask_wall": [[m, s] for m, s in sorted(mask_wall.items())],
            "calls": per_lp(self.calls),
            "steps": per_lp(self.steps),
            "grants": per_lp(self.grants),
            "authority_grants": dict(a.grants),
            "requests_served": dict(a.requests_served),
            "busy": per_lp(self.busy),
            "run": per_lp(self.run, _Dist.record),
            "wait": per_lp(self.waitd, _Dist.record),
            "grant_to_call": per_lp(self.to_call, _Dist.record),
            "headroom": per_lp(self.headroom, _Dist.record),
            "wide_headroom": per_lp(self.wide, _Dist.record),
            "no_ceiling": per_lp(self.no_ceiling),
            "holds": [
                [i.name, j.name, kind, label, n]
                for (i, j, kind, label), n in self.holds.items()
            ],
            "wait_columns": ["lp", "binder", "kind", "group", "binder_state"]
            + ["n", "wall", "sum_min_wait_remaining", "remaining", "open", "log2_hist"],
            "waits": self._wait_rows(None if self.t_end is not None else t),
            "snap_s": self.snap_s,
            "snaps": self.snaps,
        }

    def write(self) -> None:
        lock = getattr(self.a, "serving", None)
        got = lock is not None and lock.acquire(timeout=5.0)
        try:
            record = self.record()
            self.written += 1
            record["writes"] = self.written
            _write(self.path, record)
        except Exception as e:  # noqa: BLE001 - a counter never fails the run
            _warn(f"authority counters not written to {self.path}: {e!r}")
        finally:
            if got:
                lock.release()


class RuntimeMeas:
    """The runtime side (the module text)."""

    def __init__(self, rt, out: str) -> None:
        self.rt = rt
        member = getattr(rt, "member", None)
        name = rt.me.name + (f".{member}" if member is not None else "")
        self.path = _path(out, f"lp.{name}")
        self.name, self.lock = name, threading.Lock()
        self.send: dict = {}
        self.recv: dict = {}
        self.call: dict = {}
        self.ca_send: dict = {}
        self.out_at = None
        self.out_kind = None
        self.standing: dict = {}
        self.p_open: dict = {}
        self.floors: dict = {}
        self.margins: dict = {}
        conn = rt.conn
        send, recv = getattr(conn, "send", None), getattr(conn, "recv", None)

        def timed_send(request):
            t = _mono()
            try:
                return send(request)
            finally:
                now = _mono()
                kind = request[0] if isinstance(request, tuple) and request else "?"
                self._dist(self.send, kind).add(now - t)
                if kind in ("TAR", "NER", "PARK"):
                    self.out_at, self.out_kind = t, kind

        def timed_recv():
            t = _mono()
            try:
                return recv()
            finally:
                now = _mono()
                kind = self.out_kind or "?"
                self._dist(self.recv, kind).add(now - t)
                if self.out_at is not None:
                    self._dist(self.call, kind).add(now - self.out_at)
                self.out_at = self.out_kind = None

        if send is not None:
            conn.send = timed_send
        if recv is not None:
            conn.recv = timed_recv
        ca_send = rt._ca_send

        def _ca_send(kind, *args, **kwargs):
            fns = getattr(rt, "standing_fns", None)
            before = {}
            if fns:
                for ch, fn in fns.items():
                    if getattr(fn, "_meas_of", None) is not rt:
                        fns[ch] = self._keep(ch, fn)
                    before[ch] = rt.promised.get(ch)
            ca_send(kind, *args, **kwargs)
            self.ca_send[kind] = self.ca_send.get(kind, 0) + 1
            for ch, was in before.items():
                self._standing(ch, kind, was)
            groups = getattr(rt, "group_floor_fns", None)
            if groups and kind in ("TAR", "NER"):
                stated = rt.group_floors
                for group in groups:
                    v = stated.get(group)
                    state = (
                        "none"
                        if v is None
                        else (
                            "inf"
                            if v == _INF
                            else "at_clock" if v <= rt.now else "ahead"
                        )
                    )
                    c = self.floors.setdefault(group, {})
                    c[state] = c.get(state, 0) + 1

        rt._ca_send = _ca_send
        check = getattr(rt, "_check_send", None)
        if check is not None:

            def _check_send(ch, departure):
                self._margins(ch, departure)
                return check(ch, departure)

            rt._check_send = _check_send
        end_run = rt.end_run

        def _end_run():
            try:
                return end_run()
            finally:
                self.write()

        rt.end_run = _end_run
        atexit.register(self.write)

    @staticmethod
    def _dist(d: dict, key) -> _Dist:
        x = d.get(key)
        if x is None:
            x = d[key] = _Dist()
        return x

    def _keep(self, ch: str, fn):
        """`fn`, keeping the value each call returns as `ch`'s ``P_open``."""

        def kept():
            value = fn()
            self.p_open[ch] = value
            return value

        kept._meas_of = self.rt
        return kept

    def _standing(self, ch: str, kind: str, was) -> None:
        rt = self.rt
        c = self.standing.get(ch)
        if c is None:
            c = self.standing[ch] = {
                "calls": 0,
                "capped": 0,
                "p_open_inf": 0,
                "raised": 0,
                "raise": _Dist(),
                "lead": _Dist(),
                "cap_by": _Dist(),
                "by_kind": {},
            }
        p_open = self.p_open.pop(ch, None)
        if p_open is None:
            return
        least = rt.table.opened_by(ch)[1]
        now = rt.now
        told = rt.promised.get(ch)
        c["calls"] += 1
        c["by_kind"][kind] = c["by_kind"].get(kind, 0) + 1
        if p_open == _INF:
            c["p_open_inf"] += 1
        if p_open < now + least:
            c["capped"] += 1
            c["cap_by"].add(now + least - p_open)
        if told is not None:
            c["lead"].add(told - now)
            if was is not None and told != was:
                c["raised"] += 1
                c["raise"].add(told - was)

    def _margins(self, ch: str, departure: float) -> None:
        rt = self.rt
        promise = rt.promised.get(ch)
        if promise is not None and promise > -_INF:
            self._dist(self.margins, ("promise", ch)).add(departure - promise)
        group = getattr(rt, "_covered_group", {}).get(ch)
        if group is not None:
            floor = rt.group_floors.get(group)
            if floor is not None:
                self._dist(self.margins, (f"floor:{group}", ch)).add(departure - floor)
        table = rt.table
        least = table.least_send(ch) if hasattr(table, "least_send") else 0.0
        starts = getattr(rt, "forward_starts", ())
        if least > 0.0 and starts:
            self._dist(self.margins, ("least_send", ch)).add(
                departure - (starts[0] + least)
            )
        arrivals = getattr(rt, "_input_arrivals", {})
        for name, after in getattr(rt, "_inputs", {}).get(ch, ()):
            got = arrivals.get(name)
            if got:
                self._dist(self.margins, (f"least_after:{name}", ch)).add(
                    departure - (got[0] + after)
                )

    def record(self) -> dict:
        def dists(d):
            return {str(k): v.record() for k, v in d.items()}

        return {
            "side": "lp",
            "lp": self.name,
            "pid": os.getpid(),
            "calls": self.rt.calls,  # its clock calls, own steps included
            "paid": dict(getattr(self.rt, "paid", {})),
            "ca_send": dict(self.ca_send),
            "send": dists(self.send),
            "recv": dists(self.recv),
            "call": dists(self.call),
            "standing": {
                ch: {
                    k: (v.record() if isinstance(v, _Dist) else v) for k, v in c.items()
                }
                for ch, c in self.standing.items()
            },
            "floors": self.floors,
            "margins": [
                [kind, ch, d.record()] for (kind, ch), d in self.margins.items()
            ],
        }

    def write(self) -> None:
        with self.lock:
            try:
                _write(self.path, self.record())
            except Exception as e:  # noqa: BLE001 - a counter never fails the run
                _warn(f"LP counters not written to {self.path}: {e!r}")


def _warn(text: str) -> None:
    import sys

    print(f"compass meas: {text}", file=sys.stderr)


def attach_authority(a) -> AuthorityMeas | None:
    """Count `a`'s grants and waits (the module text), when the counters are on."""
    out = where()
    if out is None or id(a) in _attached:
        return None
    try:
        m = _attached[id(a)] = AuthorityMeas(a, out)
    except Exception as e:  # noqa: BLE001 - a counter never fails the run
        _warn(f"authority counters off: {e!r}")
        return None
    return m


def attach_runtime(rt) -> RuntimeMeas | None:
    """Count `rt`'s clock calls (the module text), when the counters are on."""
    out = where()
    if out is None or id(rt) in _attached or getattr(rt, "conn", None) is None:
        return None
    try:
        m = _attached[id(rt)] = RuntimeMeas(rt, out)
    except Exception as e:  # noqa: BLE001 - a counter never fails the run
        _warn(f"LP counters off: {e!r}")
        return None
    return m
