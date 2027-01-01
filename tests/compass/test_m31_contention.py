# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""COMPASS_HOST_LAUNCH_RUN: a serving prefill stage's launches and its KV send
threads priced on the interpreter lock they share (`kv.contention`).

The law is a file the tests write. The writes are the serving scheduler's own,
decided by `settle_ps` on the NIC's fluid, the stage `test_m31_kv_serve`'s; its
clock is an `LPRuntime` whose authority grants each time it is asked; the
forwards are priced, and priced again, by `test_parity_record`'s runner.
"""

import bisect
import collections
import copy
import functools
import heapq
import itertools
import json
import logging
import math
import random
import statistics
import weakref
from types import SimpleNamespace

import pytest
import test_pp_stage_laws
from test_host_device_recurrence import streak  # noqa: F401
from test_kv_note_projection import reprojected
from test_m31_kv_serve import (
    BASE,
    ENVS,
    doc,
    done_at,
    law_file,
    served,  # noqa: F401
    stage,
)
from test_m31_pp import LAWS, TERM
from test_parity_record import _config, _Runner

from compass.core import runtime as clock
from compass.core.clock import LpId
from compass.core.runtime import LPRuntime
from compass.cost.json_file import read_jsonl
from compass.cost.kv_transfer import ServeModel
from compass.engines.atom import parity
from compass.engines.atom import run as compass_run
from compass.engines.atom.drive import bundle
from compass.engines.atom.kv import connector, stage_stream
from compass.engines.atom.kv.contention import KINDS, LAUNCH_RUN, SEED_ENV, Contention
from compass.engines.atom.kv.helper_host import HELPER_HOST, SIZES, HelperHost
from compass.engines.atom.kv.transfer import (
    CALL_GAP,
    CALL_LAW,
    CALL_NIC_PS,
    CallLaw,
    PSLaw,
    Wire,
    first_done,
)
from compass.engines.atom.runner.overrides import LAUNCH_POOL, HostDeviceRecurrence
from compass.engines.atom.topology import single_engine_table
from tests.compass.held_ports import local_ports  # noqa: F401  a fixture

INF = math.inf
CHUNK = 2**23
SERVE = ServeModel(CHUNK, 2e10, 2e-4, 0.011, 0.0, 0.0, 1.0, writes=4)
CALLS = CallLaw(4e-4, 3e-4, 0.02, 1e-3, 1e-3, 2e-4)
#: A call alone moves 2e10 B/s; two share 3e10, posted 0.15 ms apart.
SHARED = PSLaw(2e-4, 2e10, 3e10, 1.5, 0.5, 1.5e-4)
#: No call slows another or waits for its post.
ALONE = PSLaw(2e-4, 2e10, 1e15, 0.0, 0.0, 0.0)
SCATTER = {"mu": -0.08, "sigma": 0.48, "theta": 0.34}
#: `LAWS`, a later stage running 5 ms of its launch before it takes its input.
RECV = {kind: law | {"W_recv": [0.005, 0.0, 0.0]} for kind, law in LAWS.items()}
#: What a forward's reply states a time in, beside its price.
REPLY_TIMES = ("device_end", "device_window", "pp_send", "out_s", "group_out")


def document(**law):
    """A law file of two stages, `law` over its contention object's fields; one
    given None is left out."""

    def table(s):
        return {size: [i * s, 2 * i * s, 4 * i * s] for i, size in enumerate(SIZES, 1)}

    law = {
        "W_launch": {"middle": [0.02, 0.025], "prefill": [0.022, 0.027]},
        "c": 0.65,
        "g": 1.25,
        "b": 0.2,
        "pre_c": 0.7,
        "idle_s": 0.01,
        # Uneven, so that no two writes' calls or ends fall together.
        "gap_s": [[2e-4 * s * k * (1 + k / 37) for k in range(1, 18)] for s in (1, 2)],
        "k_bins": [[1, 2], [3, 6], [7, 17]],
        "head_s": table(0.0023),
        "tail_s": table(0.0011),
        "tail_b_s": {size: [0.0004, 0.002, 0.5] for size in SIZES},
        **law,
    }
    law = {k: v for k, v in law.items() if v is not None}
    run = {"tau_s": 0.009, "spread_s": 0.003, "pre": True, "contention": law}
    return {"launch_run": run}


@pytest.fixture
def clean(monkeypatch):
    for env in (*ENVS, LAUNCH_RUN, SEED_ENV):
        monkeypatch.delenv(env, raising=False)
    return monkeypatch


@pytest.fixture
def law_at(tmp_path):
    """``law_at(**law)``: the file of `document`'s."""

    def write(**law):
        (tmp_path / "law.json").write_text(json.dumps(document(**law)))
        return str(tmp_path / "law.json")

    return write


# -- the law and its file --------------------------------------------------------------


@pytest.mark.parametrize("name", list(document()["launch_run"]["contention"]))
def test_a_law_file_without_one_of_its_fields_is_refused_by_name(clean, law_at, name):
    with pytest.raises(ValueError, match=rf"launch_run\.contention.*\b{name}\b"):
        Contention.load(law_at(**{name: None}), 1, 2)


MALFORMED = {
    "a row a stage": ({"gap_s": [[0.1, 0.2]]}, "gap_s .* one row a stage of 2"),
    "stages": ({"W_launch": {"middle": [0.1], "prefill": [0.1]}}, "W_launch.middle"),
    "no launch beside": ({"gap_s": [[1, 2], [0.1]]}, r"gap_s\[1\] .* and more"),
    "a gap that falls": ({"gap_s": [[1, 2], [0.2, 0.1]]}, r"gap_s\[1\] .* none falls"),
    "a hole": ({"k_bins": [[1, 2], [4, 6], [7, 17]]}, "k_bins .* does not tile"),
    "negative": ({"b": -0.1}, "idle_s is .* negative"),
    "not a number": ({"c": True}, "idle_s is .* not 5 finite numbers"),
    "a size": ({"tail_s": {"1": [0, 0, 0]}}, "tail_s is .* one list for each of"),
    "scatter": ({"scatter": SCATTER | {"sigma": -1}}, "scatter .* sigma not negative"),
}


@pytest.mark.parametrize("law, said", MALFORMED.values(), ids=list(MALFORMED))
def test_a_malformed_law_is_refused_by_the_field(clean, law_at, law, said):
    with pytest.raises(ValueError, match=said):
        Contention.load(law_at(**law), 1, 2)


def test_a_file_without_the_law_and_a_seed_that_is_no_number_are_refused(
    clean, tmp_path, law_at
):
    (tmp_path / "old.json").write_text('{"launch_run": {"W_launch": {}, "a": 1}}')
    with pytest.raises(ValueError, match="no launch_run.contention object"):
        Contention.load(str(tmp_path / "old.json"))
    clean.setenv(SEED_ENV, "-1")
    with pytest.raises(ValueError, match=f"{SEED_ENV}='-1' is refused"):
        Contention.load(law_at(scatter=SCATTER), 1, 2)
    clean.setenv(SEED_ENV, "3")
    with pytest.raises(ValueError, match=f"{SEED_ENV}='3' is refused: .* no scatter"):
        Contention.load(law_at(), 1, 2)


def test_the_law_reads_its_tables_by_size_and_contenders(clean, law_at):
    law = Contention.load(law_at(gap_s=[[1, 2], [0.5, 1, 2, 4]]), 1, 2)
    assert law.base == {"middle": 0.025, "prefill": 0.027}  # its own stage's
    assert [law.gap(k) for k in (1, 3, 4, 17)] == [0.5, 2, 4, 4]
    heads = [law.head(*at) for at in ((1, 2), (8, 3), (9, 6), (1, 99))]
    assert heads == pytest.approx([0.0023, 0.0092, 0.0138, 0.0092])
    assert law.tail(1, 1) == pytest.approx((0.0007, 0.0004))  # A, then B
    assert law.tail(1, 9) == pytest.approx((0.0, 0.0044))  # B is no more than the tail
    assert law.slow(2, 3) == pytest.approx(1 + 0.65 * 2**1.25 + 0.6)
    assert law.slow(0, 0, z=9.0) == 1.0 and law.slow(0, 1, z=2.0) == pytest.approx(1.4)


def test_a_launch_runs_at_the_speed_the_writes_leave_it(clean, law_at):
    """Against a walk in steps of 2 us, and cut anywhere to the same end."""
    law, rng = Contention.load(law_at(), 1, 2), random.Random(5)
    for _ in range(40):
        cuts = sorted(rng.uniform(0, 0.3) for _ in range(30))
        states = [(rng.randrange(14), rng.randrange(3)) for _ in range(31)]
        starts = [rng.uniform(-0.01, 0.3) for _ in range(6)]
        z, work = rng.choice((0.5, 1.0, 2.0)), rng.uniform(0.001, 0.03)

        def state(t, cuts=cuts, states=states):
            return states[bisect.bisect_right(cuts, t)]

        run = functools.partial(law.run, state=state, cuts=cuts, starts=starts, z=z)
        end, left = run(0.0, work)
        t, todo, step = 0.0, work, 2e-6
        while todo > 0:
            if not any(s <= t < s + law.tau_s for s in starts):
                todo -= step / law.slow(*state(t), z)
            t += step
        assert left == 0 and end == pytest.approx(t, abs=2e-4)
        at, left = run(0.0, work, until=end * rng.random())
        assert left > 0 and run(at, left)[0] == pytest.approx(end, abs=1e-12)
    assert law.run(1.0, 0.0, state, cuts, starts) == (1.0, 0.0)


def test_a_launch_s_factor_scatters_about_the_law_and_repeats_by_its_seed(
    clean, law_at
):
    assert Contention.load(law_at(), 1, 2).factor(7) == 1.0  # no scatter: the mean
    path = law_at(scatter=SCATTER)
    law, again, other = (Contention.load(path, n, 2) for n in (1, 1, 0))
    clean.setenv(SEED_ENV, "3")
    seeded = Contention.load(path, 1, 2)
    assert law.factor(5) == again.factor(5)
    assert len({x.factor(5) for x in (law, other, seeded)}) == 3
    draws = [math.log(law.factor(n)) for n in range(1, 8001)]
    assert statistics.mean(draws) == pytest.approx(SCATTER["mu"], abs=0.03)
    assert statistics.stdev(draws) == pytest.approx(SCATTER["sigma"], abs=0.02)
    lag = statistics.correlation(draws[1:], draws[:-1])
    assert lag == pytest.approx(0.34 / (1 + 0.34**2), abs=0.04)


# -- the writes under it ---------------------------------------------------------------


def serving(law, ps=SHARED, rt=None, **kw):
    """`test_m31_kv_serve`'s stage as the scheduler it stands for, `law` handed to
    its fluid."""
    kw = {"law": CALLS, "hh": HelperHost(doc(), BASE), "serve": SERVE, **kw}
    cls, double = stage(ps=ps, now=0.0, pp=2, **kw)
    st = object.__new__(cls)
    vars(st).update(
        (k, v) for k, v in vars(double).items() if not isinstance(v, functools.partial)
    )
    st.is_producer = True
    st._notice, st._stop_proj, st._stop_new = True, None, INF
    st._rt = rt or st._rt
    if law is not None:
        st._nic.contend(law)
    return st


def ends(law, transfers, launches, launched, serial):
    """Each write's ``(start, end, write-done)`` by an event loop of its own:
    `transfers` by start, each its calls and its last one's bytes, of four
    writes, beside `launches`; a call of a write of `serial`, by start and place,
    waits until ``launched(ask)``, and none shares the NIC."""
    events, order, tasks, wire, idle, out = [], itertools.count(), 0, 0, 0, []

    def push(t, kind, write, left):
        heapq.heappush(events, (t, kind, next(order), write, left))

    for a, (calls, _) in transfers.items():
        push(a, "start", (a, None), calls)
    while events:
        t, kind, _, write, left = heapq.heappop(events)
        beside = any(s <= t < e for s, e in launches)
        calls, last = transfers[write[0]]
        if kind == "start":  # its writes, one after the other
            for j in range(4):
                k = max(1, tasks + j + 1 - wire - idle) + beside
                push(t + law.head(calls, k), "ask", (t, j), left)
            tasks += 4
        elif kind == "ask":
            ready = launched(t) if write in serial else t
            if ready - t >= law.idle_s:
                idle += 1
                push(ready, "awake", write, 0)
            push(ready, "post", write, left)
        elif kind == "awake":
            idle -= 1
        elif kind == "post":
            wire += 1
            nbytes = CHUNK if left > 1 else last
            push(t + 2e-4 + nbytes / 2e10, "ended", write, left - 1)
        elif kind == "ended":  # a call, off the wire
            wire -= 1
            k = max(1, tasks - wire - idle) + beside
            if left:
                push(t + law.gap(k), "ask", write, left)
            else:
                done, more = law.tail(calls, k)
                push(t + done + more, "end", write, t + done)
        else:  # a write
            tasks -= 1
            out.append((write[0], t, left))
    return sorted(out)


@pytest.mark.parametrize("late", [False, True], ids=["its own stops", "late"])
def test_each_write_ends_where_an_event_loop_ends_it(clean, law_at, caplog, late):
    """On a stage that stops where it projects a transfer's end, each write-done
    leaves on time too. One that stops elsewhere takes its requests late, and
    their writes end where they would have."""
    clean.setenv(connector.HOST_LAUNCH_POOL, "1")  # the stage keeps its writes' spans
    clean.setattr(connector, "SERIAL_WORKERS", {0})  # no two waits end together
    caplog.set_level(logging.DEBUG, connector.logger.name)
    law, waits = Contention.load(law_at(), 1, 2), 0
    # At 15 and 24 a write's tail is all B, and its end less B rounds to before its
    # last call's end.
    for seed in (*range(6), 15, 24):
        caplog.clear()
        rng = random.Random(seed)
        starts = sorted(rng.uniform(0, 0.5) for _ in range(10))
        transfers = {
            a: (rng.choice((1, 2, 5, 12)), rng.randrange(1, CHUNK)) for a in starts
        }
        t, launches, st = 0.0, [], serving(law, ALONE, cap=64)
        while t < 1.0:
            t += rng.uniform(0.005, 0.05)
            st._serial_tl.add(t, t, t, t + rng.uniform(0.0, 0.05))
            launches.append([t, t := t + rng.uniform(0.02, 0.2)])
        st._nic.launches = launches
        # Late: 40 stops, and one between each request and the next.
        stops = [rng.uniform(0, 1.0) for _ in range(40)]
        stops += [rng.uniform(a, b) for a, b in zip(starts, [*starts[1:], 1.0])]
        stops, due = iter([*sorted(stops), 1e3, INF]), collections.deque(starts)
        while True:
            now = next(stops) if late else min([*due, st._next_stop()])
            if now == INF:
                break
            st._rt.now = now
            if due and due[0] <= now:
                calls, last = transfers[a := due.popleft()]
                nbytes = 4 * ((calls - 1) * CHUNK + last)
                st._pending.append(("A", (a, nbytes, a, 0)))
            st._at_stop(now)
        slots = [
            r.args
            for r in caplog.records
            if r.msg.startswith("compass: KV serial slot")
        ]
        serial = {(a, j) for _, a, j, _, waited, *_ in slots if waited}
        waits += sum(waited >= law.idle_s for *_, waited in slots)
        want = ends(law, transfers, launches, st._serial_tl.launched, serial)
        decided = sorted((a, end) for a, end, _ in st._tasks_ended)
        assert decided == [(a, pytest.approx(end, abs=1e-9)) for a, end, _ in want]
        if not late:  # a transfer's leaves with the last of its writes'
            done = {a: max(x[2] for x in want if x[0] == a) for a in starts}
            assert done_at(st) == {
                a: pytest.approx(x + st._latency_s, abs=1e-9) for a, x in done.items()
            }
        st._serve_settle(1e3)  # it keeps nothing that no later pass reads
        assert not any(map(len, (st._wspans, st._nic.ended, st._nic.idle)))
    assert waits > 8


# -- the clock run through a launch ----------------------------------------------------


class Authority:
    """A clock authority that grants each time asked; the write requests of
    `arrivals`, bytes by time, are in the stage's socket once the clock passes them,
    `late` after they arrived."""

    def __init__(self, arrivals):
        self.arrivals, self.stage = collections.deque(sorted(arrivals.items())), None
        self.late = 0.0

    def send(self, request):
        self.t = request[1]

    def recv(self):
        while self.arrivals and self.arrivals[0][0] <= self.t:
            a, nbytes = self.arrivals.popleft()
            self.stage._pending.append(("A", (a, nbytes, a - self.late, 0)))
        return self.t, {}


def launching(monkeypatch, law, arrivals):
    """A serving stage on an LP clock that stops where it says, `arrivals` coming
    in, and ``forward(batch)``, a forward called now, priced and charged as an
    engine's is."""
    monkeypatch.setenv(connector.HOST_LAUNCH_POOL, "1")
    table = single_engine_table(admission_s=1e-3, ipc_s=1e-3, stream_s=1e-3)
    rt = LPRuntime(LpId("engine"), table, Authority(arrivals))
    st = rt.conn.stage = serving(law, rt=rt)
    rt.start_run()
    connector._hook_stops(st)
    monkeypatch.setattr(clock, "_installed", rt)
    monkeypatch.setattr(connector, "_SERVING", [st])
    hooks = [st.serial_priced, connector._launch_priced]
    monkeypatch.setattr(stage_stream, "PRICE_HOOKS", hooks)
    r = priced_by(law, lambda: rt.now, laws=RECV)

    def call_func(name, *args, wait_out):
        fields = getattr(r, name)(*args)
        st.again = rt.now, fields["predicted_s"]
        return fields

    def forward(batch):
        at, tasks = rt.now, connector.pd_tasks(rt.now)
        known = connector.launch_called(at, SimpleNamespace(call_func=call_func))
        reply = r.forward(
            called(batch, compass_pd_tasks=tasks, compass_launch_run=known)
        )
        st.launch = reply.launch_run
        stage_stream.on_reply(reply)
        rt.advance_to(rt.now + reply.predicted_s)
        # It leaves its last price after its call, if the clock is not past that.
        ran_to, again = st.again
        assert rt.now == pytest.approx(max(ran_to, at + again), abs=1e-9)
        return reply

    return st, rt, forward


def called(batch, **stamped):
    """A copy of `batch` as the engine hands it to a forward."""
    batch = copy.copy(batch)
    vars(batch).update(stamped)
    return batch


def priced_by(law, now, skip=(), laws=LAWS, rank=0):
    """A stage's runner, whose launches `law` prices, or None the send-pool term."""
    r = _Runner(_config(), rank)
    r.compass_host = HostDeviceRecurrence(
        laws, skip, now, (1, 4), launch_pool={**TERM, "cap": 16}, launch_run=law
    )
    return r


@pytest.mark.parametrize("scatter", [None, SCATTER], ids=["mean", "scatter"])
def test_every_stop_and_launch_reads_the_writes_and_launches_as_decided(
    clean, law_at, streak, caplog, scatter  # noqa: F811
):
    """Every stop is the one a projection made there gives, so none kept outlives a
    launch that began, moved or ended. The writes there read the launch's end as
    they leave it so far; and each launch, most of which begin before their
    forward's call, run again from its log line on the writes the stage decided in
    the end, takes the seconds the clock ran."""
    law = Contention.load(law_at(scatter=scatter), 1, 2)
    caplog.set_level(logging.DEBUG, connector.logger.name)
    pre = [b for b in streak if b.total_seqs_num_prefill]
    cls, asked, met, early = connector.SimulatedKVConnectorScheduler, 0, 0, 0
    next_stop = cls._next_stop

    def checked_stop(self):
        nonlocal asked
        at, jobs = next_stop(self), [j for j, *_ in self._jobs if j.done is None]
        made = {"writes": bool(self._pool_waiting), "ps": self._nic}
        args = self._rt.now, CALLS, True, self._wspans, 16
        again = first_done(jobs, *args, **made) if jobs else INF
        assert at == pytest.approx(again, abs=1e-9)
        asked += 1
        begun, end = (self._nic.launches or [(INF, INF)])[-1]
        if begun <= self._rt.now < end:
            (start, work, z), state = self.launch, self.contention_at
            cuts, pauses = self.contention_cuts(start), self.launch_pauses(start)
            so_far = law.run(start, work, state, cuts, pauses, z=z)[0]
            assert end == pytest.approx(so_far, abs=1e-6)
            # What a write waiting for the device reads.
            assert self._serial_tl._lk[-1] == pytest.approx(end, abs=1e-9)
        return at

    clean.setattr(cls, "_next_stop", checked_stop)
    for seed in range(40):
        caplog.clear()
        rng = random.Random(seed)
        arrivals = {
            rng.uniform(0, 0.8): 4 * rng.choice((1, 3, 9)) * CHUNK
            - rng.randrange(CHUNK)
            for _ in range(24)
        }
        st, rt, forward = launching(clean, law, arrivals)
        for _ in range(12):
            if rng.random() < 0.3:
                at = rt.now + rng.uniform(0, 0.02)
                connector.add_store_windows([("get", at, at + 0.01)])
            host = rt.now  # it waits for its input's frame, and then calls the forward
            rt.advance_to(host + rng.uniform(0, 0.04))
            batch = called(rng.choice(pre), compass_pp_host=(host, at := rt.now))
            window = forward(batch).device_window
            early += window[0] < at
            tl = st._serial_tl
            joined = tl._l0[-1], tl._l1[-1], tl._d0[-1], tl._d1[-1]
            assert joined == pytest.approx(window, abs=1e-9)
        rt.advance_to(rt.now + 2.0)
        assert not (st._jobs or st._pool_waiting or rt.conn.arrivals)

        def lines(said):
            return [r.args for r in caplog.records if r.msg.startswith(said)]

        writes = [(a[5], a[6]) for a in lines("compass: KV serial slot")]
        begun = {t for *_, t, _, _ in lines("compass: KV send pool")}
        pauses = [t + 0.003 * j for t in begun for j in range(4)]
        nic = st._nic

        def state(t, writes=writes, nic=nic):
            tasks = min(16, sum(s <= t < e for s, e in writes))
            wire = min(tasks, nic.ended.count(t))
            return max(0, tasks - wire - nic.idle.count(t)), wire

        cuts = {x for w in (nic.ended, nic.idle) for x in w.after(-1)}
        cuts |= {x for w in writes for x in w}
        for _, start, work, ran, again, steps, m, _, z in lines("compass: launch run"):
            end = law.run(start, work, state, cuts, pauses, z=z)[0]
            assert end - start == pytest.approx(ran, abs=1e-4) and steps
            assert again == pytest.approx(ran, abs=1e-4) and (z != 1.0) == bool(scatter)
            met += m > 0
        assert len(writes) == 96 and len(lines("compass: launch run")) == 12
    assert asked > 10000 and met > 200 and early > 200


def test_every_note_beside_a_launch_tells_the_reprojected_calls(
    clean, law_at, streak  # noqa: F811
):
    """A note at each stop of the clock, once more there after the launch began, moved
    or ended, and at each forward's price before and after its launch ran: none kept
    is one projected with the launch as it was."""
    law = Contention.load(law_at(), 1, 2)
    pre = [b for b in streak if b.total_seqs_num_prefill]
    cls, made, told = connector.SimulatedKVConnectorScheduler, 0, 0
    next_stop, at_stop, project = cls._next_stop, cls._at_stop, connector.project_ps
    pauses, relaunch = cls.launch_pauses, _Runner.compass_relaunch

    def counted(*args, **kw):
        nonlocal made
        made += 1
        return project(*args, **kw)

    def note(st):
        nonlocal told
        want = reprojected(st, st._rt.now)
        assert connector.pd_note(st._rt.now)[1] == want
        told += any(job.done is None for job, *_ in st._jobs)

    def next_noted(self):
        at = next_stop(self)
        note(self)
        return at

    def stop_noted(self, now):
        at_stop(self, now)
        note(self)

    def pauses_noted(self, t):  # the first a launch that began asks of its stage
        note(self)
        return pauses(self, t)

    def relaunch_noted(self, *args):  # the first of the engine's after it ended
        note(st)
        return relaunch(self, *args)

    clean.setattr(connector, "project_ps", counted)
    clean.setattr(cls, "_next_stop", next_noted)
    clean.setattr(cls, "_at_stop", stop_noted)
    clean.setattr(cls, "launch_pauses", pauses_noted)
    clean.setattr(_Runner, "compass_relaunch", relaunch_noted)
    for seed in range(12):
        rng = random.Random(seed)
        arrivals = {rng.uniform(0, 0.8): 12 * CHUNK for _ in range(24)}
        st, rt, forward = launching(clean, law, arrivals)
        st._nic.done, st._nic.done_new = Wire(), []
        told_now = functools.partial(lambda st, reply: note(st), st)
        stage_stream.PRICE_HOOKS[1:1] = [told_now]
        stage_stream.PRICE_HOOKS.append(told_now)
        for _ in range(8):
            host = rt.now
            rt.advance_to(host + rng.uniform(0, 0.02))
            forward(called(rng.choice(pre), compass_pp_host=(host, rt.now)))
        rt.advance_to(rt.now + 1.0)
    assert 500 < made < told


def test_a_launch_s_line_tells_of_a_pause_that_it_ran_on_through(
    clean, law_at, streak, caplog  # noqa: F811
):
    """The stage learns of a transfer 58 ms after its writes started, when they have
    ended and the launch has run on. Its line's second duration, on the writes as
    decided, holds their pauses."""
    law = Contention.load(law_at(W_launch={kind: [0.1, 0.1] for kind in KINDS}), 1, 2)
    caplog.set_level(logging.INFO, connector.logger.name)
    _, rt, forward = launching(clean, law, {0.06: 4 * CHUNK})
    rt.conn.late = 0.058
    forward(next(b for b in streak if b.total_seqs_num_prefill))
    said = [r.args for r in caplog.records if r.msg.startswith("compass: launch run")]
    ((_, start, work, ran, again, *_),) = said
    assert start < 0.002 and ran == pytest.approx(work)
    assert again == pytest.approx(ran + law.tau_s + 3 * law.spread_s)


# -- the forward priced again ----------------------------------------------------------


def test_a_forward_is_priced_again_as_one_whose_launch_took_what_it_ran(
    clean, law_at, streak, tmp_path  # noqa: F811
):
    """Its reply, its cost line and the state it leaves the next forward are those
    of a stage whose launches take these seconds, with `W_pre` slowed by the writes
    that contend at the call; the line adds the launch as it ran."""
    clean.setenv("COMPASS_COST_WINDOW", "1")
    law, now = Contention.load(law_at(scatter=SCATTER), 1, 2), [0.0]
    pre = {k: v | {"W_pre": [0.001 * (1 + 0.7 * 3), 0, 0]} for k, v in LAWS.items()}
    a = priced_by(law, lambda: now[0])
    b = priced_by(None, lambda: now[0], laws=pre)
    rng, asked = random.Random(0), []
    prefills = [batch for batch in streak if batch.total_seqs_num_prefill]
    for n, batch in enumerate(4 * prefills, 1):
        launch, known = rng.uniform(0.02, 0.14), ((now[0] - 0.001,), (3, 1))
        clean.setenv(parity.ENV, str(tmp_path / "a"))
        out = a.forward(called(batch, compass_launch_run=known))
        start, work, z = out.launch_run
        first = law.run(start, work, lambda t: (3, 1), (), known[0], z=z)[0] - start
        assert start == out.device_window[0] and z == law.factor(n) != 1.0
        assert out.device_window[1] - start == pytest.approx(first)
        fields = a.compass_relaunch(launch, 5)
        assert fields["device_window"][0] == start  # to the bit: a stage knows it by it
        asked.append([work, pytest.approx(first), 5, z])

        clean.setenv(parity.ENV, str(tmp_path / "b"))
        b.compass_host.launch_pool.update(
            W_launch=dict.fromkeys(LAWS, launch), c1_s=0.0, c2_s=0.0
        )
        whole = b.forward(called(batch))
        vars(out).update(fields)
        for name in ("predicted_s", *REPLY_TIMES):
            assert getattr(out, name) == pytest.approx(getattr(whole, name)), name
        now[0] += out.predicted_s
    assert a._prefill_duty.at(now[0]) == pytest.approx(b._prefill_duty.at(now[0]))
    said, whole = (read_jsonl(tmp_path / side / "dp0.cost.jsonl")[1:] for side in "ab")
    assert [line.pop("launch_run") for line in said] == asked
    for line, other in zip(said, whole):
        assert line.pop("window") == pytest.approx(other.pop("window"))
        assert line.keys() == other.keys()
        assert {k for k in line if line[k] != other[k]} <= {
            "W_pre",
            "charge_s",
            "group_s",
        }
        assert line["charge_s"] == pytest.approx(other["charge_s"])


def test_the_law_unset_or_a_launch_it_does_not_price_leaves_the_forward_as_it_was(
    clean, law_at, streak  # noqa: F811
):
    law, known = Contention.load(law_at(), 1, 2), {"compass_launch_run": ((), (2, 0))}
    for by, how, stamped in (
        (None, {}, known),
        (law, {"skip": ("W_launch",)}, known),  # it takes no time: none to run
        (law, {"rank": 1}, known),  # TP rank 0 prices
        (law, {}, {}),  # called outside the run: no clock to run it on
    ):
        r = priced_by(by, lambda: 0.0, **how)
        assert not hasattr(r.forward(called(streak[0], **stamped)), "launch_run")
        assert r.compass_relaunch(0.03, 1) == {}


# -- the switch ------------------------------------------------------------------------


def test_the_switch_is_refused_by_the_name_of_what_it_needs(clean, law_at):
    needs = (connector.HOST_LAUNCH_POOL, connector.NOTICE_AT_DONE, HELPER_HOST)
    clean.setattr(stage_stream, "PRICE_HOOKS", [])

    def check(off=(), **over):
        for name in needs:
            clean.setenv(name, "0" if name in off else "1")
        st = serving(None, hh=None if HELPER_HOST in off else HelperHost(doc(), BASE))
        st._rt.member, st._rt.me = None, "engine-P-pp1"
        vars(st).update(over)
        connector.launch_run_check(st)
        return st._nic.contention

    assert check() is None  # unset
    clean.setenv(LAUNCH_RUN, law_at())
    for off in ((needs[0],), (needs[1],), (needs[2],), needs):
        said = " and ".join(f"{name}=1" for name in off)
        with pytest.raises(ValueError, match=f"{LAUNCH_RUN} .* stops: set {said}$"):
            check(off)
    member = SimpleNamespace(member="dp1", me="engine-P-dp1", now=0.0)
    with pytest.raises(ValueError, match=f"{LAUNCH_RUN} is refused on a DP group"):
        check(_rt=member)
    with pytest.raises(ValueError, match=f"{LAUNCH_RUN} is refused: .* no serving"):
        connector.refuse_unserved_switches()
    assert check(is_producer=False) is None and check(_serve=None) is None
    assert stage_stream.PRICE_HOOKS == []
    stage_stream.PRICE_HOOKS.append(print)
    assert check() == check() == Contention.load(law_at(), 1, 2)
    assert stage_stream.PRICE_HOOKS == [print, connector._launch_priced]  # once, last
    with pytest.raises(ValueError, match="head_s"):
        clean.setenv(LAUNCH_RUN, law_at(head_s=None))
        check()


@pytest.mark.parametrize("name", [LAUNCH_RUN, SEED_ENV])
def test_a_bundle_refuses_the_switch_it_would_not_carry(clean, name):
    clean.setenv(name, "1")
    with pytest.raises(ValueError, match=f"refuses the run switch {name} set"):
        bundle._refuse_switches("export")


def test_a_run_hands_the_law_to_a_prefill_stage_and_the_call_to_its_forward(
    clean, law_at
):
    from aiter_stub import stubbed_aiter

    def side(role):
        return SimpleNamespace(
            kv_transfer_config={"kv_connector": "compass", "kv_role": role}
        )

    p, d = side("kv_producer"), side("kv_consumer")
    assert compass_run.host_launch_run(TERM, p, (1, 2)) is None  # unset
    clean.setenv(LAUNCH_RUN, law_at())
    law = compass_run.host_launch_run(TERM, p, (1, 2))
    assert law == Contention.load(law_at(), 1, 2)
    assert compass_run.host_launch_run(None, p, (1, 2)) is None
    assert compass_run.host_launch_run(TERM, d, (1, 2)) is None
    with pytest.raises(ValueError, match="none was handed with it"):
        HostDeviceRecurrence(LAWS, (), lambda: 0.0, (1, 2), launch_run=law)

    clean.setenv(connector.HOST_LAUNCH_POOL, "1")
    st = serving(law)
    st._rt.in_run, st._rt.now = True, 1.0
    st._wspans.add(0.5, 0.6)
    st._wspans.add(0.986, 0.999)  # its writes pause a launch from 0.986, 0.989, ... on
    clean.setattr(clock, "_installed", st._rt)
    clean.setattr(connector, "_SERVING", [st])
    with stubbed_aiter():
        from atom.model_engine.async_proc import AsyncIOProcManager

        clean.setattr(AsyncIOProcManager, "call_func", lambda self, name, *a, **k: None)
        compass_run._watch_forwards()
        manager, batch = object.__new__(AsyncIOProcManager), SimpleNamespace()
        manager.call_func("forward", batch)
    assert batch.compass_launch_run == (pytest.approx((0.992, 0.995)), (0, 0))
    assert st._workers is manager


def test_a_serving_stage_s_scheduler_is_built_with_the_law(clean, tmp_path, request):
    """Stage 1 of `test_m31_kv_serve`'s three, as ATOM's factory builds it from the
    variables, each law in one file."""
    three = {"W_launch": {kind: [0.02] * 3 for kind in KINDS}, "gap_s": 3 * [[0.1, 1]]}
    path = law_file(tmp_path, helper_host=doc(), **document(**three))
    on = (connector.SEND_POOL, connector.SERIAL_SLOTS, stage_stream.LAUNCHED_ENV)
    on += (CALL_GAP, CALL_NIC_PS, HELPER_HOST, connector.NOTICE_AT_DONE)
    for name in (*on, connector.HOST_LAUNCH_POOL):
        clean.setenv(name, "1")
    for name in (CALL_LAW, LAUNCH_RUN):
        clean.setenv(name, path)
    clean.setattr(connector, "_SERVING", weakref.WeakSet())
    clean.setattr(connector, "_PRICE_HOOKED", [])
    clean.setattr(stage_stream, "PRICE_HOOKS", [])
    st = request.getfixturevalue("served").mid
    assert st._nic.contention == Contention.load(path, 1, 3)
    assert stage_stream.PRICE_HOOKS[1:] == [connector._launch_priced]


def test_a_run_s_runner_prices_a_stage_s_launches_by_the_law(clean, law_at, tmp_path):
    kv = {"kv_connector": "compass", "kv_role": "kv_producer"}
    built = functools.partial(test_pp_stage_laws.deployment, kv_transfer_config=kv)
    clean.setattr(test_pp_stage_laws, "deployment", built)
    clean.setenv(connector.HOST_LAUNCH_POOL, "1")
    clean.setenv(LAUNCH_RUN, law_at())
    host = {"stages": [p | {LAUNCH_POOL: TERM} for p in test_pp_stage_laws.HOST_PARTS]}
    r = test_pp_stage_laws._installed(clean, tmp_path, 1, host=host)
    assert r.compass_host.launch_run == Contention.load(law_at(), 1, 2)
