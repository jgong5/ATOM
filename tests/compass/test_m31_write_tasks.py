# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""COMPASS_KV_WRITE_TASKS: a KV transfer as one write request and one write task a
decode rank (`kv.write_tasks`).

The law is a file the tests write. A decode engine's scheduler, its prefill's and the
connector's half of the prefill's other stage, each built as its engine builds it, run
on clocks that `Joined` joins. A stage alone, `test_m31_contention`'s, runs on random
requests: its writes are held to an event loop of the tests' own, its launches to the
law read again on those writes.
"""

import collections
import dataclasses
import heapq
import itertools
import json
import logging
import math
import random
import weakref
from types import SimpleNamespace

import pytest
import test_m31_contention
from conftest import atom_config_double
from test_host_device_recurrence import streak  # noqa: F401
from test_kv_remote_prefill import (
    L,
    Script,
    at,
    engine_step,
    prefilled,
    queued,
    returned,
    scheduler_with,
)
from test_m31_contention import (  # noqa: F401
    ALONE,
    CALLS,
    CHUNK,
    SERVE,
    Authority,
    called,
    launching,
    law_at,
    serving,
)
from test_m31_kv_serve import ENVS, HOPS, doc, law_file

from atom.kv_transfer.disaggregation.types import KVConnectorOutput
from atom.model_engine.sequence import SequenceStatus
from compass.core import runtime as clock
from compass.core.clock import LpId
from compass.core.runtime import LPRuntime
from compass.cost.kv_transfer import TransferModel
from compass.engines.atom.drive import bundle
from compass.engines.atom.kv import connector, stage_stream, transfer
from compass.engines.atom.kv.contention import LAUNCH_RUN, SEED_ENV, Contention
from compass.engines.atom.kv.helper_host import HELPER_HOST, SIZES
from compass.engines.atom.kv.write_tasks import (
    RANK_SEED,
    WRITE_TASKS,
    LateRanks,
    WriteTasks,
)
from compass.engines.atom.topology import prefill_decode_table, single_engine_table
from tests.compass.held_ports import local_ports  # noqa: F401  a fixture

INF = math.inf
RECEIPT_S = 4e-4
LAW = {
    "receipt_s": RECEIPT_S,
    "late": [0.02, 0.05, 0.1, 0.8],
    "slow_late": 0.75,
    "slow_share": 0.16,
}
#: A contention law no number of which depends on the threads that contend.
HEAD_S, TAIL_S, TAIL_B_S = 0.002, 0.001, 0.0004
FLAT = {
    "gap_s": [[1e-3, 1e-3]] * 2,
    "head_s": {size: [HEAD_S] * 3 for size in SIZES},
    "tail_s": {size: [TAIL_S] * 3 for size in SIZES},
    "tail_b_s": {size: [TAIL_B_S] * 3 for size in SIZES},
}
#: What a serving stage under a contention law runs with, each set to 1.
NEEDS = (
    connector.SEND_POOL,
    connector.SERIAL_SLOTS,
    connector.HOST_LAUNCH_POOL,
    connector.NOTICE_AT_DONE,
    stage_stream.LAUNCHED_ENV,
    transfer.CALL_GAP,
    transfer.CALL_NIC_PS,
    HELPER_HOST,
)


@pytest.fixture
def clean(monkeypatch):
    for env in (*ENVS, LAUNCH_RUN, SEED_ENV, WRITE_TASKS, RANK_SEED):
        monkeypatch.delenv(env, raising=False)
    return monkeypatch


@pytest.fixture
def tasks_at(tmp_path):
    """``tasks_at(**law)``: a file of `LAW`, `law` over its fields; one given None is
    left out."""

    def write(**law):
        law = {k: v for k, v in (LAW | law).items() if v is not None}
        (tmp_path / "tasks.json").write_text(json.dumps({"write_tasks": law}))
        return str(tmp_path / "tasks.json")

    return write


# -- the law and its draws -------------------------------------------------------------


MALFORMED = {
    "a field missing": ({"slow_late": None}, "write_tasks is .*, not an object of "),
    "a field unknown": ({"slow_ranks": [2]}, "write_tasks is .*, not an object of "),
    "ranks": ({"late": [0.1] * 3}, r"write_tasks\.late is .* not 4 finite"),
    "negative": ({"receipt_s": -1}, "receipt_s, slow_late, slow_share is .* negative"),
    "a chance above 1": ({"late": [0, 0, 0, 1.5]}, "states a chance above 1"),
    "a share above 1": ({"slow_share": 2}, "states a chance above 1"),
}


@pytest.mark.parametrize("law, said", MALFORMED.values(), ids=list(MALFORMED))
def test_a_malformed_law_is_refused_by_the_field(tasks_at, law, said):
    with pytest.raises(ValueError, match=said):
        WriteTasks.load(tasks_at(**law), 4)


def test_an_engine_draws_its_slow_ranks_once_and_who_asks_late_each_transfer(
    clean, tasks_at
):
    law, engines = WriteTasks.load(tasks_at(), 4), []
    for seed in range(4000):
        clean.setenv(RANK_SEED, str(seed))
        engines.append(LateRanks(law, "engine-D"))
    for r, late in enumerate(LAW["late"]):
        slow = [r in engine.slow for engine in engines]
        assert sum(slow) / 4000 == pytest.approx(0.16, abs=0.02)
        chances = {(e.chances[r], s) for e, s in zip(engines, slow)}
        assert chances == {(late, False), (max(late, 0.75), True)}
    engine = next(e for e in engines if e.slow == (1,))
    drawn = [engine.draw() for _ in range(20000)]
    assert all(sorted(now + late) == [0, 1, 2, 3] for now, late in drawn)
    shares = [sum(r in late for _, late in drawn) / 20000 for r in range(4)]
    assert shares == pytest.approx([0.02, 0.75, 0.1, 0.8], abs=0.01)
    both = sum({2, 3} <= {*late} for _, late in drawn) / 20000
    assert both == pytest.approx(0.08, abs=0.005)  # each rank on its own


def test_a_draw_repeats_by_its_seed_and_its_engine(clean, tasks_at):
    clean.setenv(WRITE_TASKS, tasks_at(late=[0.5] * 4))

    def drawn(name="engine-D", rank=0, seed=None):
        """What the decode of DP rank `rank` of `name` draws."""
        if seed is not None:
            clean.setenv(RANK_SEED, seed)
        stage = SimpleNamespace(is_producer=False, _chunked=False, _serve=SERVE)
        stage._rt, stage._dp_rank = SimpleNamespace(me=LpId(name)), rank
        connector.write_tasks_check(stage)
        return [stage._late_ranks.draw() for _ in range(40)]

    assert drawn() == drawn(seed="") == drawn(seed="0") == drawn(seed="00")
    others = drawn("engine-D1"), drawn(rank=1), drawn(rank=2), drawn(seed="7")
    assert all(a != b for a, b in itertools.combinations((drawn(seed="0"), *others), 2))
    with pytest.raises(ValueError, match=f"{RANK_SEED}='-1' is refused"):
        drawn(seed="-1")


# -- a decode engine and its prefill ---------------------------------------------------


class Joined(Script):
    """The clock authority of an LP that one thread runs in turn with the others: it
    grants the time asked, or to one that idles the next arrival before it, with what
    they `sent` it that has arrived by then."""

    def __init__(self, into, sent):
        super().__init__()
        self.into, self.sent, self.given = into, sent, set()

    def send(self, request):
        self.kind, self.t, log, *_ = request
        self.sent += log

    def recv(self):
        flying = [m for m in self.sent if m[0] in self.into and m not in self.given]
        if self.kind == "NER":
            self.t = min([self.t, *(arrival for *_, arrival in flying)])
        due = collections.defaultdict(list)
        for channel, seq, arrival in flying:
            if arrival <= self.t:
                due[channel].append((seq, arrival))
                self.given.add((channel, seq, arrival))
        return self.t, due


@pytest.fixture
def half(clean, tmp_path, law_at, local_ports):  # noqa: F811
    """``half(lp, tasks)``: the scheduler's half of the connector of LP `lp`, of a
    decode engine at TP 4 or of one of its prefill's two stages, on a `Joined` clock,
    `tasks` the file its `WRITE_TASKS` names, if any. The first stage moves 3.2e6
    bytes a block, the last one half."""
    (tmp_path / "calls").mkdir()
    calls = dataclasses.asdict(CALLS) | dataclasses.asdict(ALONE)
    calls = law_file(tmp_path / "calls", put=calls, helper_host=doc())
    for name in NEEDS:
        clean.setenv(name, "1")
    clean.setenv(transfer.CALL_LAW, calls)
    clean.setenv(LAUNCH_RUN, law_at(**FLAT))
    for name in ("_SERVING", "_CONSUMERS"):
        clean.setattr(connector, name, weakref.WeakSet())
    clean.setattr(connector, "_PRICE_HOOKED", [])
    clean.setattr(stage_stream, "PRICE_HOOKS", [])
    table = prefill_decode_table(**HOPS, prefill_pp=2, serve=True)
    req, done, sent = local_ports(2), local_ports(2), []

    def build(lp, tasks=None, serve=SERVE, **kv):
        me, stage = LpId(lp), int(lp[-1]) if lp != "engine-D" else None
        into = {
            c.name
            for other in table.registry.ids()
            for c in table.channels_from(other)
            if c.target == me
        }
        rt = LPRuntime(me, table, Joined(into, sent))
        rt.start_run()
        kv = {
            "kv_connector": "compass",
            "kv_role": "kv_consumer" if stage is None else "kv_producer",
            connector.TRANSFER_KEY: tuple(
                TransferModel(L, 1.0, n, serve=serve) for n in (3200000, 1600000)
            ),
            connector.WRITE_REQ_KEY: f"tcp://127.0.0.1:{req}",
            connector.WRITE_DONE_KEY: f"tcp://127.0.0.1:{done}",
            **kv,
        }
        parallel = SimpleNamespace(data_parallel_rank=0, data_parallel_size=1)
        parallel.pipeline_parallel_rank = stage or 0
        config = atom_config_double(
            kv_transfer_config=kv,
            kv_cache_block_size=4,
            pipeline_parallel_size=1 if stage is None else 2,
            parallel_config=parallel,
        )
        with clean.context() as m:
            m.setattr(clock, "_installed", rt)
            if tasks is not None:
                m.setenv(WRITE_TASKS, tasks)
            from atom.kv_transfer.disaggregation.factory import KVConnectorFactory

            return KVConnectorFactory.create_connector(config, role="scheduler")

    build.sent = sent
    return build


def asked(half, seq_factory, decode, prefill):
    """The engines of `decode` and `prefill`'s laws, prefill done with four requests
    and decode with a forward that ends on its device at 0.03 s, at whose end it asks
    for the first two's transfers."""
    d, p = half("engine-D", decode), half("engine-P-pp0", prefill)
    pd = SimpleNamespace(p=scheduler_with(p), rt_p=p._rt, d=scheduler_with(d))
    pd.rt_d, pd.stages = d._rt, (p, half("engine-P-pp1", prefill))
    pd.xs = prefilled(pd, 4, 0.01)
    pd.ys = queued(pd, pd.xs[:2], seq_factory, 0.02)
    returned(pd, 0.025, 0.03)
    polled(pd)
    return pd


def polled(pd):
    """Decode's KV poll; what it has sent is out."""
    pd.d._update_from_kv_xfer_finished(KVConnectorOutput())
    at(pd.rt_d, pd.rt_d.now)


def idled(pd, t):
    """Prefill's stages, idle until `t`, before which decode sends no more: they take,
    serve and tell what comes."""
    for stage in pd.stages:
        while stage._rt.now < t:
            stage._rt.next_event(t)


CASES = {
    "unset": None,
    "every rank in time": [0, 0, 0, 0],
    "two ranks late": [0, 1, 0, 1],
    "every rank late": [1, 1, 1, 1],
}


@pytest.mark.parametrize("late", CASES.values(), ids=list(CASES))
def test_each_rank_asks_for_its_write_and_a_stage_tells_decode_after_the_last(
    half, tasks_at, seq_factory, caplog, late
):
    """Decode asks for two transfers at the end of a forward, for a third at the next
    one's and for a fourth in a step without one. A rank that asks late does so at the
    next forward's end, or where none follows at the second poll, for each transfer in
    turn and before those in time ask for the next one. A stage takes the requests one
    by one. Unset, a transfer is one request and its writes start together. Each stage
    leaves one notice a transfer, with its last write; decode runs a request once both
    are in, and prefill then frees its blocks. The fourth request prefill has aborted,
    which decode does not learn: it is served and told as the others."""
    caplog.set_level(logging.DEBUG, connector.logger.name)
    law = None if late is None else tasks_at(late=late, slow_share=0)
    pd = asked(half, seq_factory, law, law)
    d = pd.d.kv_connector
    waits = bool(late and sum(late))
    assert d.has_pending_work() and d.owes_own_event() == waits
    assert (d.quiet_until(0.03) == 0.03) == waits  # an idle loop passes no poll then
    idled(pd, 0.032)
    pd.ys += queued(pd, pd.xs[2:3], seq_factory, 0.032)
    idled(pd, 0.035)
    returned(pd, 0.035, 0.045)  # the second forward
    polled(pd)
    idled(pd, 0.05)
    assert pd.p.abort_request(pd.xs[3].id)
    pd.ys += queued(pd, pd.xs[3:], seq_factory, 0.05)  # a step without one
    polled(pd)
    idled(pd, 0.055)
    at(pd.rt_d, 0.055)  # another, that schedules nothing
    polled(pd)
    assert not any((d._queued, d._late_asks))
    idled(pd, 0.07)

    ids = [x.kv_transfer_params_output["transfer_id"] for x in pd.xs]
    soon, later = None, ()
    if late is not None:
        soon, later = (tuple(r for r in range(4) if late[r] == x) for x in (0, 1))
    asks = []  # (transfer, ranks, when their request is in)
    groups = ids[:2], ids[2:3], ids[3:]
    for t, old, new in zip((0.03, 0.045, 0.05, 0.055), ([], *groups), (*groups, [])):
        parts = [(n, later) for n in old] + [(n, soon) for n in new]
        asks += [(n, ranks, t + L) for n, ranks in parts if ranks != ()]
    taken, last, listener = [], {}, 0
    for n, ranks, a in asks:
        hows = ["arrived"] if ranks is None else [f"write {r} taken" for r in ranks]
        for how in hows:
            last[n] = listener = a if ranks is None else max(a, listener + RECEIPT_S)
            taken.append((n, how, pytest.approx(listener), pytest.approx(listener)))

    to_last = "engine-D->engine-P-pp1:kv_write_req"  # the head's has releases too
    assert [m for m in half.sent if m[0] == to_last] == [
        (to_last, n, pytest.approx(a)) for n, (*_, a) in enumerate(asks)
    ]
    told = []
    for k, stage in enumerate(pd.stages):
        said = "compass: KV send pool, stage %d: transfer"
        starts = [r.args for r in caplog.records if r.msg.startswith(said)]
        assert [args[1:5] for args in starts if args[0] == k] == taken
        moved = 2e-4 + 8e6 / (k + 1) / 2e10  # one call a write
        channel = f"engine-P-pp{k}->engine-D:kv_write_done"
        after = HEAD_S + moved + TAIL_S - TAIL_B_S
        told += [(channel, n, t + after + L) for n, t in enumerate(last.values())]
        assert not (stage._jobs or stage._pool_waiting or stage._rank_writes)
    sent = sorted(m for m in half.sent if m[0].endswith("kv_write_done"))
    assert sent == [(channel, n, pytest.approx(a)) for channel, n, a in told]

    ready = max(a for *_, a in told)
    for t, status in (
        (ready - 1e-6, SequenceStatus.WAITING_FOR_REMOTE_KVS),
        (ready + 1e-6, SequenceStatus.RUNNING),
    ):
        engine_step(pd.d, pd.rt_d, t)
        engine_step(pd.d, pd.rt_d, t)  # a poll reports what the one before it saw
        pd.d.schedule()
        assert pd.ys[3].status is status
    assert len(pd.p.deferred_free_blocks) == 4
    at(pd.rt_d, pd.rt_d.now)
    for t in (0.1, 0.11):
        engine_step(pd.p, pd.rt_p, t)
    assert pd.p.deferred_free_blocks == {}


def test_a_stage_polls_on_for_a_request_its_listener_has_not_come_to(half, tasks_at):
    """Two transfers of no blocks, whose writes end as they start: between the first
    one's last request and the second one's first nothing else is pending, and an
    idle loop passes no poll."""
    law = tasks_at()
    d, _, p = (half(lp, law) for lp in ("engine-D", "engine-P-pp0", "engine-P-pp1"))
    for n, a in enumerate((0.03, 0.0301)):
        d._ask({"transfer_id": n, "dp_rank": 0}, 0, a, (0, 1, 2, 3))
    at(d._rt, 0.02)
    for t, pending in ((0.03 + 3.5 * RECEIPT_S, True), (0.03 + 7.5 * RECEIPT_S, False)):
        while p._rt.now < t:
            p._rt.next_event(t)
        assert (p.has_pending_work(), p.quiet_until(t) == t) == (pending, pending)


# -- a stage on random requests --------------------------------------------------------


class Asks(Authority):
    """The authority of a stage alone, as `Joined` one of a pair's; the `arrivals` are
    decode's requests, each ``(pair, transfer, bytes, ranks)`` by its time."""

    def send(self, request):
        kind, self.t, *_ = request
        if kind == "NER" and self.arrivals:
            self.t = min(self.t, self.arrivals[0][0])

    def recv(self):
        while self.arrivals and self.arrivals[0][0] <= self.t:
            a, (pair, *said, ranks) = self.arrivals.popleft()
            self.stage._pending.append((pair, (*said, a, 0, ranks)))
        return self.t, {}


def tasked(st):
    """`st`, a stage of `test_m31_contention`'s, with the law `WRITE_TASKS` names."""
    st._chunked = False
    connector.write_tasks_check(st)
    return st


def transfers(rng, times):
    """``(requests, sizes)``: transfers of 1 to 40 calls a write asked for at `times`,
    one time each, or two where a part of its ranks asks late; and each one's calls and
    last call's bytes."""
    asks, sizes, times = {}, {}, collections.deque(times)
    while len(times) > 1:
        n, pair = len(sizes), rng.choice("AB")
        sizes[n] = calls, last = rng.choice((1, 4, 12, 40)), rng.randrange(1, CHUNK)
        late = [r for r in range(4) if rng.random() < 0.2]
        for part in ([r for r in range(4) if r not in late], late):
            if part:
                nbytes = 4 * ((calls - 1) * CHUNK + last)
                asks[times.popleft()] = (pair, n, nbytes, tuple(part))
    return asks, sizes


def by_events(law, lock, asks, sizes, launches, launched, serial, cap):
    """Each write's ``[taken, started, its end, its write-done]`` by transfer and rank,
    by an event loop of its own: a listener that takes `asks` one by one, `cap` threads
    and no call that slows another; a call of a write of `serial` waits until
    ``launched(its ask)``."""
    events, order, out, left = [], itertools.count(), {}, {}
    untaken, waiting = collections.deque(), collections.deque()
    running = wire = idle = 0
    listener = -INF

    def push(t, what, *write):
        heapq.heappush(events, (t, next(order), what, write))

    def contending():
        beside = any(s <= t < e for s, e in launches)
        return max(1, running - wire - idle) + beside

    for a, ask in asks.items():
        push(a, "asked", *ask)
    while events:
        t, _, what, write = heapq.heappop(events)
        if what == "asked":
            untaken.append(write)
        elif what == "taken":
            out[write] = [t]
            waiting.append(write)
        elif what == "ask":
            ready = launched(t) if write in serial else t
            if ready - t >= lock.idle_s:
                idle += 1
                push(ready, "awake")
            push(ready, "post", *write)
        elif what == "awake":
            idle -= 1
        elif what == "post":
            wire, left[write] = wire + 1, left[write] - 1
            nbytes = CHUNK if left[write] else sizes[write[0]][1]
            push(t + 2e-4 + nbytes / 2e10, "moved", *write)
        elif what == "moved":
            wire -= 1
            if left[write]:
                push(t + lock.gap(contending()), "ask", *write)
            else:
                told, more = lock.tail(sizes[write[0]][0], contending())
                out[write] += [t + told + more, t + told]
                push(t + told + more, "end")
        elif what == "end":
            running -= 1
        if untaken and t >= listener + law.receipt_s:
            (_, n, _, ranks), k = untaken.popleft(), contending()
            for j, rank in enumerate(ranks):
                listener = max(t, listener + law.receipt_s)
                listener += lock.gap(k + j) - lock.gap(1)
                push(listener, "taken", n, rank)
            push(listener + law.receipt_s, "free")
        while waiting and running < cap:
            running += 1
            out[waiting[0]].append(t)
            left[waiting[0]] = calls = sizes[waiting[0][0]][0]
            push(t + lock.head(calls, contending()), "ask", *waiting.popleft())
    return out


#: The pool's threads and whether the stage idles.
STAGES = {
    "a thread for each write": (64, True),
    "a full pool": (6, True),
    "requests taken late": (64, False),
}


@pytest.mark.parametrize("cap, idles", STAGES.values(), ids=list(STAGES))
def test_each_write_is_taken_starts_and_ends_where_an_event_loop_has_it(
    clean, law_at, tasks_at, caplog, cap, idles  # noqa: F811
):
    """So does the one notice of each transfer. A stage that idles takes a request as it
    comes; one that charges a forward takes it, with others, up to a stop late: the
    writes end where they would have, and a notice leaves no later than that stop."""
    clean.setattr(connector, "SERIAL_WORKERS", {0})  # no two waits end together
    clean.setenv(WRITE_TASKS, tasks_at())
    caplog.set_level(logging.DEBUG, connector.logger.name)
    lock = Contention.load(law_at(), 1, 2)
    table = single_engine_table(admission_s=1e-3, ipc_s=1e-3, stream_s=1e-3)
    waited, late = 0, 0
    for seed in range(8):
        caplog.clear()
        rng = random.Random(seed)
        asks, sizes = transfers(rng, sorted(rng.uniform(0, 1.0) for _ in range(40)))
        rt = LPRuntime(LpId("engine"), table, Asks(asks))
        st = rt.conn.stage = tasked(serving(lock, ALONE, rt=rt, cap=cap))
        rt.start_run()
        connector._hook_stops(st)
        t, launches = 0.0, []
        while t < 5.0:
            t += rng.uniform(0.005, 0.05)
            st._serial_tl.add(t, t, t, t + rng.uniform(0.0, 0.05))
            launches.append([t, t := t + rng.uniform(0.02, 0.2)])
        for launch in launches:  # the stage learns of it as it begins
            while rt.now < launch[0]:
                if idles:
                    rt.next_event(launch[0])
                else:
                    rt.advance_to(min(launch[0], rt.now + rng.uniform(0.001, 0.1)))
                st._serve_poll()
            st._nic.launches.append(launch)
            st._stop_at = None
        assert not (st._jobs or st._pool_waiting or st._rank_writes)

        def lines(said):
            return [r.args for r in caplog.records if r.msg.startswith(said)]

        slots, got = lines("compass: KV serial slot"), {}
        for _, n, how, taken, started, *_ in lines("compass: KV send pool"):
            got[n, int(how.split()[1])] = [taken, started]
        for _, n, rank, _, _, started, ended, *_ in slots:
            assert got[n, rank][1] == started
            got[n, rank].append(ended)
        serial = {(n, rank) for _, n, rank, _, waits, *_ in slots if waits}
        want = by_events(
            WriteTasks.load(tasks_at(), 4),
            lock,
            asks,
            sizes,
            launches,
            st._serial_tl.launched,
            serial,
            cap,
        )
        assert got.keys() == want.keys() == {(n, r) for n in sizes for r in range(4)}
        for write, times in want.items():
            assert got[write] == pytest.approx(times[:3], abs=1e-9), write
            waited += times[1] > times[0] + 1e-9
        served = lines("compass: KV transfer")
        assert {n: ran for n, _, _, *ran in served} == {
            n: [
                min(got[n, r][1] for r in range(4)),
                max(got[n, r][2] for r in range(4)),
            ]
            for n in sizes
        }
        for pair in "AB":
            mine = {n for p, n, *_ in asks.values() if p == pair}
            sent = st._done_socks[pair].msgs
            assert len(sent) == len(mine) and dict(sent).keys() == mine
            for n, at_ in sent:
                after = at_ - st._latency_s - max(want[n, r][3] for r in range(4))
                late += after > 1e-9
                assert -1e-9 < after < (1e-9 if idles else rt.stop_every)
    assert (waited > 100, late > 0) == (cap == 6, not idles)


def test_each_write_pauses_a_launch_at_its_own_start(
    clean, law_at, tasks_at, streak, caplog  # noqa: F811
):
    """Each launch, most of which begin before their forward's call, run again from its
    log line on the writes as the stage decided them in the end, takes the seconds the
    clock ran."""
    clean.setenv(WRITE_TASKS, tasks_at())
    clean.setattr(test_m31_contention, "Authority", Asks)
    caplog.set_level(logging.DEBUG, connector.logger.name)
    lock, met, early = Contention.load(law_at(), 1, 2), 0, 0
    pre = [batch for batch in streak if batch.total_seqs_num_prefill]
    for seed in range(12):
        caplog.clear()
        rng = random.Random(seed)
        asks, _ = transfers(rng, sorted(rng.uniform(0, 0.8) for _ in range(24)))
        st, rt, forward = launching(clean, lock, asks)
        tasked(st)
        for _ in range(12):
            host = rt.now  # it waits for its input's frame, and then calls the forward
            rt.advance_to(host + rng.uniform(0, 0.04))
            batch = called(rng.choice(pre), compass_pp_host=(host, at := rt.now))
            early += forward(batch).device_window[0] < at
        rt.advance_to(rt.now + 3.0)
        assert not (st._jobs or st._pool_waiting)

        def lines(said):
            return [r.args for r in caplog.records if r.msg.startswith(said)]

        writes = [args[5:7] for args in lines("compass: KV serial slot")]
        starts, nic = [started for started, _ in writes], st._nic

        def state(t, writes=writes, nic=nic):
            tasks = min(16, sum(s <= t < e for s, e in writes))
            wire = min(tasks, nic.ended.count(t))
            return max(0, tasks - wire - nic.idle.count(t)), wire

        cuts = {x for spans in (nic.ended, nic.idle) for x in spans.after(-1)}
        cuts |= {x for span in writes for x in span}
        runs = lines("compass: launch run")
        for _, start, work, ran, *_, z in runs:
            end = lock.run(start, work, state, cuts, starts, z=z)[0]
            assert end - start == pytest.approx(ran, abs=1e-4)
            met += any(start - lock.tau_s < s < end for s in starts)
        assert len(runs) == 12
    assert met > 50 and early > 50, (met, early)


# -- the switch ------------------------------------------------------------------------


@pytest.mark.parametrize("on, off", [("decode", "prefill"), ("prefill", "decode")])
def test_the_law_on_one_side_alone_is_refused_at_the_first_request(
    half, tasks_at, seq_factory, on, off
):
    pd = asked(half, seq_factory, **{on: tasks_at(late=[0] * 4), off: None})
    for stage in pd.stages:
        with pytest.raises(ValueError, match=f"{WRITE_TASKS} is set on {on} and unset"):
            stage._rt.next_event(0.1)


def test_the_law_is_refused_by_the_name_of_what_it_lacks(clean, half, tasks_at):
    law, prefill = tasks_at(), ("engine-P-pp0", "engine-P-pp1")
    for lp in ("engine-D", *prefill):
        with pytest.raises(ValueError, match=f"{WRITE_TASKS} is refused: .* no serv"):
            half(lp, law, serve=None)
        with pytest.raises(
            ValueError, match=f"{WRITE_TASKS} .*enable_chunked_transfer"
        ):
            half(lp, law, enable_chunked_transfer=True)
        with clean.context() as m:
            m.setenv(RANK_SEED, "1")
            with pytest.raises(ValueError, match=f"{RANK_SEED} is refused: .* unset"):
                half(lp)
    clean.delenv(LAUNCH_RUN)
    for lp in prefill:
        with pytest.raises(ValueError, match=f"{WRITE_TASKS} .*: set {LAUNCH_RUN}="):
            half(lp, law)


@pytest.mark.parametrize("name", [WRITE_TASKS, RANK_SEED])
def test_a_bundle_refuses_the_switch_it_would_not_carry(clean, name):
    clean.setenv(name, "1")
    with pytest.raises(ValueError, match=f"refuses the run switch {name} set"):
        bundle._refuse_switches("export")
