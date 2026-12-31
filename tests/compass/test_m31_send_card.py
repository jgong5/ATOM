# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""COMPASS_KV_SEND_CARD: a serving prefill stage's KV calls priced on its network
card by what else is on it, the Store's copies played back beside them
(`kv.send_card`).

The law is a file the tests write. The writes are the serving scheduler's own,
on the stage of `test_m31_contention`; the copies run on the Store's streams and
reach that stage through the Store's shell, as in the Store's own tests.
"""

import collections
import heapq
import itertools
import json
import math
import random
import weakref
from types import SimpleNamespace

import pytest
from conftest import atom_config_double
from test_kv_note_projection import reprojected
from test_kv_remote_prefill import L, Script
from test_m31_contention import (  # noqa: F401  (clean and law_at are fixtures)
    CALLS,
    CHUNK,
    SERVE,
    clean,
    law_at,
    serving,
)
from test_m31_kv_serve import HOPS, doc, law_file
from test_m31_store import _terms

from compass.core import runtime as clock
from compass.core.clock import LpId
from compass.core.runtime import LPRuntime
from compass.cost.kv_transfer import TransferModel
from compass.engines.atom.drive import bundle
from compass.engines.atom.kv import connector, stage_stream, transfer
from compass.engines.atom.kv.contention import LAUNCH_RUN, Contention
from compass.engines.atom.kv.helper_host import HELPER_HOST
from compass.engines.atom.kv.mooncake_store import StoreShell
from compass.engines.atom.kv.send_card import SEND_CARD, CardLaw, Played
from compass.engines.atom.kv.stage_stream import Copy
from compass.engines.atom.kv.transfer import PSLaw, Wire, first_done
from compass.engines.atom.topology import prefill_decode_table

INF = math.inf
#: A call alone moves 2e10 B/s, two share 3e10, each less beside a copy.
LAW = {
    "c0_s": 7e-5,
    "solo_bytes_per_s": 2e10,
    "nic_bytes_per_s": 3e10,
    "left_get": 0.7,
    "left_put": 0.9,
    "left_both": 0.75,
    "return_s": 3e-5,
    "return_k": 8,
}


@pytest.fixture
def card_at(tmp_path):
    """``card_at(**law)``: the law's file, `law` over its fields; one given None is
    left out."""

    def write(**law):
        law = {k: v for k, v in (LAW | law).items() if v is not None}
        (tmp_path / "card.json").write_text(json.dumps({"send_card": law}))
        return str(tmp_path / "card.json")

    return write


# -- the law and its file --------------------------------------------------------------


MALFORMED = {
    "a field missing": ({"left_put": None}, "send_card is .*, not an object of c0_s, "),
    "a field too many": ({"per_get": 1.5}, "'per_get': 1.5.* not an object of"),
    "not a number": ({"return_k": True}, "return_k is .* not 8 finite numbers"),
    "negative": ({"return_s": -1e-5}, "return_s, return_k is .* negative"),
    "no rate": ({"nic_bytes_per_s": 0}, "rates must be positive"),
    "no rate alone": ({"solo_bytes_per_s": 0}, "rates must be positive"),
    "nothing left beside both": ({"left_both": 0}, r"must lie in \(0, 1\]"),
    "more than all beside a load": ({"left_get": 1.1}, r"must lie in \(0, 1\]"),
    "more than all beside a save": ({"left_put": 1.1}, r"must lie in \(0, 1\]"),
}


@pytest.mark.parametrize("law, said", MALFORMED.values(), ids=list(MALFORMED))
def test_a_malformed_law_is_refused_by_the_field(card_at, law, said):
    with pytest.raises(ValueError, match=said):
        CardLaw.load(card_at(**law))


def test_the_file_of_another_law_is_refused(law_at):  # noqa: F811
    with pytest.raises(ValueError, match="send_card is None, not an object of c0_s, "):
        CardLaw.load(law_at())


def test_calls_share_what_the_copies_leave_however_many_they_are(card_at):
    law = CardLaw.load(card_at())
    assert [law.rate(n) for n in (1, 2, 4)] == [2e10, 1.5e10, 7.5e9]
    beside = [law.rate(4, *copies) for copies in ((1, 0), (3, 0), (0, 2), (2, 1))]
    assert beside == pytest.approx([5.25e9, 5.25e9, 6.75e9, 5.625e9])
    assert law.rate(1, 1) == 2e10  # 0.7 of the card is more than a call alone takes
    assert [law.back_s(k) for k in (0, 2, 99)] == pytest.approx([0, 6e-5, 2.4e-4])


def test_a_piece_told_late_plays_in_full_from_where_the_card_stands():
    p = Played()
    assert p.place("get", 1.0, 2.0, 0.5) == (1.0, 2.0)  # not reached: at its own time
    assert p.place("get", 1.2, 1.8, 0.5) is None  # beside a load: the card counts one
    assert p.place("get", 1.5, 2.5, 0.5) == (2.0, 2.5)
    assert p.place("put", 1.0, 2.0, 5.0) == (5.0, 6.0)  # a save waits for no load
    assert p.place("put", 0.0, 1.5, 5.5) == (6.0, 7.0)  # after the save before it
    assert p.place("get", 0.0, 4.0, 3.0) == (3.0, 5.5)  # the two holes it fills


# -- the stage's calls under it --------------------------------------------------------


def store(monkeypatch):
    """The Store's shell on the head of two stages, two ranks each, its streams set
    up under the switches."""
    names = stage_stream.ENV, stage_stream.LAUNCHED_ENV, stage_stream.NOTE_ENV
    for name in (*names, connector.CALL_NIC_STORE):
        monkeypatch.setenv(name, "1")
    monkeypatch.setattr(connector, "DEVICE_WATCHERS", weakref.WeakSet())
    monkeypatch.setattr(stage_stream, "_WINDOWS_OUT", {})
    shell = object.__new__(StoreShell)
    ranks = [SimpleNamespace(load_workers=2, save_workers=1)] * 4
    vars(shell).update(_world=4, _ranks=ranks)
    terms = {"world": 4, "stage_stream": _terms(4)}
    shell._init_stage_stream(SimpleNamespace(pipeline_parallel_size=2), terms)
    return shell


def carded(monkeypatch, law, card, stage=1):
    """`test_m31_contention`'s stage under `law`, its card's in the file at `card`."""
    for name in (connector.HOST_LAUNCH_POOL, connector.CALL_NIC_STORE):
        monkeypatch.setenv(name, "1")
    monkeypatch.setenv(SEND_CARD, card)
    st = serving(law, cap=64, stage_no=stage)
    monkeypatch.setattr(connector, "_SERVING", [st])
    connector.send_card_check(st)
    st._nic.done, st._nic.done_new = Wire(), []  # it tells the head of its calls
    return st


def noted(st, now):
    """The calls ahead that a note told now tells: those a projection made now gives."""
    afresh = reprojected(st, now)
    assert connector.pd_note(now)[1] == afresh
    return afresh


def spans(wire):
    """What a `Wire` of spans apart holds, in order."""
    both = wire.after(-1)
    return list(zip(both[: len(wire)], both[len(wire) :]))


def event_loop(law, transfers, launches, gets, puts, launched, serial):
    """Every write's end, ``(its transfer's start, end)``, and every call's post and
    return, by an event loop of its own: `transfers` by start, each its calls and its
    last one's bytes, of four writes, beside `launches` and the copies on the card,
    loads in `gets` and saves in `puts`; a call of a write of `serial`, by start and
    place, waits for the device until ``launched(ask)``."""
    events, order, ends, posts, backs = [], itertools.count(), [], [], []
    t, tasks, wire, idle = 0.0, 0, 0, 0
    moving = {}  # a write -> [bytes, calls] left

    def push(t, kind, write=None, left=0):
        heapq.heappush(events, (t, next(order), kind, write, left))

    def beside(spans):
        return any(s <= t < e for s, e in spans)

    for a, (calls, _) in transfers.items():
        push(a, "start", (a, None), calls)
    for edge in itertools.chain(*gets, *puts):
        push(edge, "edge")
    while events or moving:
        share = {(True, False): 0.7, (False, True): 0.9, (True, True): 0.75}
        share = share.get((beside(gets), beside(puts)), 1.0)
        speed = min(2e10, share * 3e10 / max(1, wire))
        write = min(moving, key=lambda w: (moving[w][0], w), default=None)
        through = t + max(0.0, moving[write][0]) / speed if moving else INF
        first = events[0][0] if events else INF
        for call in moving.values():
            call[0] -= speed * (min(through, first) - t)
        t = min(through, first)
        if through < first:  # its last byte is; its thread now wants the lock
            left = moving.pop(write)[1]
            k = tasks - wire - idle + beside(launches)
            push(t + 3e-5 * min(8, k), "back", write, left)
            continue
        _, _, kind, write, left = heapq.heappop(events)
        if kind == "start":
            for j in range(4):
                k = max(1, tasks + j + 1 - wire - idle) + beside(launches)
                push(t + law.head(left, k), "ask", (t, j), left)
            tasks += 4
        elif kind == "ask":
            ready = launched(t) if write in serial else t
            if ready - t >= law.idle_s:  # until then its thread wants no lock
                idle += 1
                push(ready, "awake")
            push(ready, "post", write, left)
        elif kind == "awake":
            idle -= 1
        elif kind == "post":
            wire += 1
            posts.append(t)
            push(t + 7e-5, "move", write, left - 1)
        elif kind == "move":
            moving[write] = [CHUNK if left else transfers[write[0]][1], left]
        elif kind == "back":
            wire -= 1
            backs.append(t)
            k = max(1, tasks - wire - idle) + beside(launches)
            if left:
                push(t + law.gap(k), "ask", write, left)
            else:
                push(t + sum(law.tail(transfers[write[0]][0], k)), "end", write)
        elif kind == "end":
            tasks -= 1
            ends.append((write[0], t))
    return sorted(ends), sorted(posts) + sorted(backs)


@pytest.mark.parametrize("stage", [0, 1], ids=["the head", "a later stage"])
def test_each_call_and_copy_is_on_the_card_as_an_event_loop_has_it(
    clean, law_at, card_at, stage  # noqa: F811
):
    """Every call's post and return and every write's end, beside a thread that waits
    for the device and the copies as the card played them: a kind's for as long as
    copies of it are on their workers, and never two at once. The stage hears of a
    piece up to 40 ms late, and each stop is the one a projection made there gives,
    as each note is, told before the stage decides and after."""
    clean.setattr(connector, "SERIAL_WORKERS", {0})  # no two waits end together
    law, rank = Contention.load(law_at(), stage, 2), 2 * stage
    beside = waited = 0
    for seed in range(20):
        rng, st = random.Random(seed), carded(clean, law, card_at(), stage)
        shell = store(clean)
        due = sorted(rng.uniform(0, 0.5) for _ in range(12))
        st._aborted.update(due)  # the head times these alone, as a later stage does all
        transfers = {
            a: (rng.choice((1, 2, 5, 12)), rng.randrange(1, CHUNK)) for a in due
        }
        t, serial = 0.0, set()
        while t < 1.0:
            t += rng.uniform(0.005, 0.05)
            st._serial_tl.add(t, t, t, t + rng.uniform(0, 0.05))
            st._nic.launches.append([t, t := t + rng.uniform(0.02, 0.2)])

        def steps(rng=rng):
            for _ in range(rng.randrange(4)):
                yield rng.uniform(0, 0.02), rng.choice((None, 0.001)), rng.random() / 99

        copies = [
            Copy(rank + rng.choice((0, 0, 1)), kind, n, at, list(steps()), 4)
            for n, at in enumerate(sorted(rng.uniform(0, 0.6) for _ in range(50)))
            for kind in (rng.choice(("load", "save")),)
        ]
        heard = [*sorted(rng.uniform(0, 1.0) for _ in range(60)), 5.0]
        due, heard = collections.deque(due), collections.deque(heard)
        waiting = collections.deque(copies)
        while (now := min([*due, *heard, st._next_stop()])) < INF:
            st._rt.now = now
            if heard and heard[0] <= now:  # the Store's next metadata
                known = heard.popleft() - (rng.uniform(0, 0.04) if heard else 0.0)
                while waiting and waiting[0].handoff <= known:
                    shell._stage.queue(waiting.popleft())
                shell._stage.advance(known)
                connector.add_store_windows(stage_stream._WINDOWS_OUT.pop(stage, []))
            if due and due[0] <= now:
                calls, last = transfers[a := due.popleft()]
                nbytes = 4 * ((calls - 1) * CHUNK + last)
                st._pending.append(("A", (a, nbytes, a, 0)))
            noted(st, now)
            st._at_stop(now)
            noted(st, now)
            jobs = [job for job, *_ in st._jobs if job.done is None]
            again = first_done(jobs, now, CALLS, True, st._wspans, 64, ps=st._nic)
            assert st._next_stop() == (pytest.approx(again, abs=1e-9) if jobs else INF)
            serial.update((job.a, j) for job in jobs for j in range(4) if job.serial[j])
        gets, puts = spans(st._nic.gets), spans(st._nic.puts)
        for kind, played in (("load", gets), ("save", puts)):
            assert all(e <= s for (_, e), (s, _) in itertools.pairwise(played))
            on = [c for c in copies if (c.rank, c.kind) == (rank, kind)]
            busy, end = 0.0, 0.0
            for c in sorted(on, key=lambda c: c.start):
                busy += max(0.0, c.end - max(c.start, end))
                end = max(end, c.end)
            assert sum(e - s for s, e in played) == pytest.approx(busy)
        launches, launched = st._nic.launches, st._serial_tl.launched
        ends, calls = event_loop(law, transfers, launches, gets, puts, launched, serial)
        assert st._nic.ended.after(-1) == pytest.approx(calls, abs=1e-9)
        decided = sorted((a, end) for a, end, _ in st._tasks_ended)
        assert decided == [(a, pytest.approx(end, abs=1e-9)) for a, end in ends]
        assert not st._nic.back  # what no later pass reads
        posts, backs = calls[: len(calls) // 2], calls[len(calls) // 2 :]
        beside += sum(any(s <= t < e for s, e in gets + puts) for t in posts)
        waited += sum(map(st._nic.idle.count, backs))
    assert beside > 1500 and waited > 200


def test_a_copy_that_joins_moves_the_stop_projected_without_it(
    clean, law_at, card_at  # noqa: F811
):
    """A save beside a load leaves the calls more of the card, 0.75 for 0.7: the
    transfer ends sooner than projected, also where the stage forgets another save
    at that very stop and its state reads as before. A second note there tells the
    calls beside it."""
    st = carded(clean, Contention.load(law_at(), 1, 2), card_at())
    start = connector.SERVE_HORIZON_S
    st._pending.append(("A", (1, 16 * CHUNK, start, 0)))
    stops, notes = [], []
    for t, copies in (
        (start + 0.0105, [("get", 0.0, 9.0), ("put", 0.0, 0.010505)]),
        (start + 0.01051, [("put", start, 9.0)]),
    ):
        st._rt.now, card = t, st._nic.tl
        told = noted(st, t)
        connector.add_store_windows(copies)
        notes.append((told, noted(st, t)))
        st._at_stop(t)
        stops.append((st._next_stop(), st._state()))
    (before, state), (after, same) = stops
    jobs, args = [job for job, *_ in st._jobs], (t, CALLS, True, st._wspans, 64)
    assert state == same and start < card < t
    assert notes[0] == ((), ()) and notes[1][0] != notes[1][1]
    assert after == first_done(jobs, *args, ps=st._nic) < before - 1e-5
    # Told once the card had passed its start: from where that stands, in full.
    assert spans(st._nic.puts) == [(card, pytest.approx(card + 9.0 - start))]


def test_the_store_prices_its_own_calls_on_its_windows_either_way(
    clean, card_at, tmp_path  # noqa: F811
):
    """Its law and what it reads of the card are as unset: each get and put. The
    stage hears of whole copies instead, each piece as it is decided."""
    for name in (transfer.CALL_NIC_PS, transfer.GET_NIC):
        clean.setenv(name, "1")
    (tmp_path / "calls").mkdir()
    law = {"call_ps_nic_bytes_per_s": 6000.0, "store_get_chunk_bytes": [1, 1]}
    law["store_get_solo_bytes_per_s"] = [5000, 5000]
    law["store_get_floor_s_per_chunk"] = [2e-4] * 4
    clean.setenv(transfer.CALL_LAW, law_file(tmp_path / "calls", put=law))

    def run():
        """What the head reads, its copies' ends and what stage 1 hears by each time;
        the save's second window is decided at its start."""
        shell, heard = store(clean), []
        streams = shell._stage
        streams.save_step = lambda c, i, t: c.steps.__setitem__(i, (0.1, None, 0.0))
        loads = [(0.2, 0.01, 0.1), (0.4, 0.01, 0.05)]  # a window's get, unpack, rest
        streams.queue(Copy(2, "load", "l", 1.0, loads, 8))
        streams.queue(Copy(2, "save", "s", 1.0, [(0.7, 0.02, 0.5), None], 4))
        for t in (1.0, 1.7, INF):
            streams.advance(t)
            heard.append(stage_stream._WINDOWS_OUT.pop(1, []))
        read = shell._get_nic, [spans(wire) for wire in shell._win[2]]
        return read, {c.kind: c.end for c in streams.done()}, heard

    read, ends, windows = run()
    law, (gets, puts) = read
    assert type(law[1]) is PSLaw and len(gets) == 2 and len(puts) == 1
    told = sorted(itertools.chain(*windows))
    assert told == [*(("get", *w) for w in gets), ("put", *puts[0])]
    clean.setenv(SEND_CARD, card_at())
    same, ends_too, pieces = run()
    assert (same, ends_too) == (read, ends)
    assert pieces[0] == [("get", 1.0, gets[0][1]), ("put", 1.0, 1.7)]
    assert pieces[1][-1] == ("put", 1.7, puts[0][1])  # not first when the next begins
    for kind, copy in (("get", "load"), ("put", "save")):
        told = [piece[1:] for piece in itertools.chain(*pieces) if piece[0] == kind]
        assert (told[0][0], told[-1][1]) == (1.0, ends[copy])
        assert all(e == s for (_, e), (s, _) in itertools.pairwise(told))


# -- the switch ------------------------------------------------------------------------


def test_a_stage_takes_the_law_with_the_switches_it_needs_and_is_refused_without(
    clean, law_at, card_at, tmp_path  # noqa: F811
):
    """On the scheduler's own half, as an engine builds it."""
    from atom.kv_transfer.disaggregation.factory import KVConnectorFactory

    for name in (
        connector.SEND_POOL,
        connector.SERIAL_SLOTS,
        connector.HOST_LAUNCH_POOL,
        connector.NOTICE_AT_DONE,
        stage_stream.LAUNCHED_ENV,
        transfer.CALL_GAP,
        transfer.CALL_NIC_PS,
        HELPER_HOST,
    ):
        clean.setenv(name, "1")
    (tmp_path / "calls").mkdir()
    calls = law_file(tmp_path / "calls", helper_host=doc())
    clean.setenv(transfer.CALL_LAW, calls)
    clean.setattr(connector, "_SERVING", weakref.WeakSet())
    clean.setattr(connector, "_PRICE_HOOKED", [])
    clean.setattr(stage_stream, "PRICE_HOOKS", [])
    table = prefill_decode_table(**HOPS, prefill_pp=2, serve=True)
    store_on, pair = connector.CALL_NIC_STORE, itertools.count()
    needs = {LAUNCH_RUN: law_at(), store_on: "1"}

    def nic(switches):
        address = f"inproc://card-{next(pair)}"
        kv = {
            "kv_connector": "compass",
            "kv_role": "kv_producer",
            connector.TRANSFER_KEY: (TransferModel(L, 1.0, 4, serve=SERVE),) * 2,
            connector.WRITE_REQ_KEY: address,
            connector.WRITE_DONE_KEY: f"{address}-done",
        }
        config = atom_config_double(kv_transfer_config=kv, pipeline_parallel_size=2)
        with clean.context() as m:
            m.setattr(
                clock, "_installed", LPRuntime(LpId("engine-P-pp0"), table, Script())
            )
            for name in switches:
                m.setenv(name, needs[name])
            return KVConnectorFactory.create_connector(config, role="scheduler")._nic

    unset = nic(needs)
    assert unset.law == PSLaw.load(calls) and unset.played is None
    clean.setenv(SEND_CARD, card_at())
    on = nic(needs)
    assert on.law == CardLaw.load(card_at()) and type(on.played) is Played
    for given, said in (
        ([store_on], f"{LAUNCH_RUN}=<law file>"),
        ([LAUNCH_RUN], f"{store_on}=1"),
        ([], f"{LAUNCH_RUN}=<law file> and {store_on}=1"),
    ):
        with pytest.raises(ValueError, match=f"^{SEND_CARD} .*: set {said}$"):
            nic(given)
    with pytest.raises(ValueError, match=f"{SEND_CARD} is refused: .* no serving"):
        connector.refuse_unserved_switches()
    for idle in ({"is_producer": False}, {"is_producer": True, "_serve": None}):
        assert connector.send_card_check(SimpleNamespace(**idle)) is None


def test_a_bundle_refuses_the_switch_it_would_not_carry(clean, card_at):  # noqa: F811
    clean.setenv(SEND_CARD, card_at())
    with pytest.raises(ValueError, match=f"refuses the run switch {SEND_CARD} set"):
        bundle._refuse_switches("export")
