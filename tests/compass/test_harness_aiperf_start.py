# SPDX-License-Identifier: MIT
"""The traffic LP's aiperf start-order model (``COMPASS_HARNESS_AIPERF_START``):
aiperf's issue order from the scheduler's timers, its sticky router's
choice of worker, each worker's serial service before its sends start, the
connections it opens for them, the stamps that follow, and nothing of it with
the variable unset. Skips by name as
``test_harness_traffic_lp.py`` does."""

import asyncio
import dataclasses
import json
import math
import random
import sys
import uuid
from importlib import metadata
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest


def _missing() -> str | None:
    try:
        metadata.version("compass-harness")
        import compass_harness  # noqa: F401  checks aiperf against its pinned source
    except metadata.PackageNotFoundError as e:
        return f"{e.name} is not installed"
    except RuntimeError as e:
        return str(e)
    return None


if _why := _missing():
    pytest.skip(
        f"needs agentx-harness 7e1332c4 and compass-harness: {_why}",
        allow_module_level=True,
    )

from aiperf.plugin import plugins  # noqa: F401  plugin discovery, as in aiperf

# isort: split
import zmq
import zmq.asyncio
from aiohttp import web
from aiperf.common.enums import ConversationBranchMode, CreditPhase
from aiperf.common.mixins import CommunicationMixin, HooksMixin
from aiperf.credit.sticky_router import StickyCreditRouter
from aiperf.credit.structs import Credit
from aiperf.transports.aiohttp_client import AioHttpClient
from compass_harness.aiperf_start import (
    ENV,
    ORIGIN,
    ConversationSizes,
    Params,
    Sent,
    StartModel,
    StickyMirror,
    kind_of,
    sent_of,
)
from compass_harness.scheduler import ClockPacedLoopScheduler
from compass_harness.traffic_lp import TrafficLP
from compass_harness.transport import addresses, credit_key

LOOK = 2.0**-11  # the HTTP channel's lookahead in these tests
COST = {
    "root/hit": {"a_s": 0.001, "b_s_per_mb": 0.002},
    "root/miss": {"a_s": 0.003, "b_s_per_mb": 0.004, "convmb_s": 0.01},
    "fa/hit": {"a_s": 0.0005, "b_s_per_mb": 0.0005},
    "fa/miss": {"a_s": 0.002, "b_s_per_mb": 0.003, "convmb_s": 0.02},
    "other/hit": {"a_s": 0.0004, "b_s_per_mb": 0.0006},
    "other/miss": {"a_s": -0.5, "b_s_per_mb": 0.001, "convmb_s": 0.001},
}


def _params(tmp_path, **over) -> Params:
    d = {"gap_s": 0.0001, "post_s_per_mb": 0.004, "cost": COST, **over}
    p = tmp_path / f"p{uuid.uuid4().hex[:6]}.json"
    p.write_text(json.dumps(d))
    return Params.load(p)


class Sizes:
    def __init__(self, sizes) -> None:
        self.sizes = sizes

    def size(self, cid):
        return self.sizes.get(cid, 0)


def _sent(corr, conv=None, depth=0, final=False, parent=None, forks=False, workers=2):
    return Sent(corr, parent, conv or corr, depth, final, forks, workers)


# ---- the parameters and the kinds ----


def test_a_credit_s_kind_follows_its_depth_and_its_conversation_s_suffix():
    assert kind_of("t", 0) == "root"
    assert kind_of("t::fa:001", 0) == "root"
    assert kind_of("t::fa:001", 1) == "fa"
    assert kind_of("t::aux:003", 1) == "other"
    assert kind_of("t::sa:subagent_001_x", 1) == "other"
    assert kind_of("t::sa:subagent_004_x:fa:003", 2) == "other"
    assert kind_of("t", 1) == "other"


def test_the_parameters_refuse_a_missing_class_a_negative_time_or_a_hit_s_conversation(
    tmp_path,
):
    with pytest.raises(ValueError, match="no cost for fa/miss"):
        _params(tmp_path, cost={k: v for k, v in COST.items() if k != "fa/miss"})
    with pytest.raises(ValueError, match="times >= 0"):
        _params(tmp_path, gap_s=-1e-6)
    with pytest.raises(ValueError, match="root/hit prices a conversation"):
        _params(
            tmp_path, cost={**COST, "root/hit": {**COST["root/hit"], "convmb_s": 1.0}}
        )
    with pytest.raises(ValueError, match="finite"):
        _params(tmp_path, post_s_per_mb=math.inf)


def test_a_service_time_is_its_class_s_line_and_never_below_zero(tmp_path):
    p = _params(tmp_path)
    assert p.service("root", False, 2.0, 9.0) == pytest.approx(0.001 + 0.004)
    assert p.service("root", True, 2.0, 3.0) == pytest.approx(0.003 + 0.008 + 0.03)
    assert p.service("other", True, 1.0, 1.0) == 0.0


# ---- the sticky router's choice ----


def test_the_mirror_takes_the_least_loaded_worker_first_registered_among_equals():
    m = StickyMirror()
    assert [m.route(_sent(f"s{k}", final=True, workers=3)) for k in range(4)] == [
        0,
        1,
        2,
        0,
    ]
    m.returned(1)
    assert m.route(_sent("s4", final=True, workers=3)) == 1


def test_a_session_keeps_its_worker_until_its_final_turn_and_a_child_its_parent_s():
    m = StickyMirror()
    assert m.route(_sent("a", workers=2)) == 0
    assert m.route(_sent("b", workers=2)) == 1
    m.returned(0)
    m.returned(1)
    assert m.route(_sent("x", workers=2, final=True)) == 0
    assert m.route(_sent("a", workers=2)) == 0  # sticky, though 0 is busier
    assert m.route(_sent("a::fa:000", depth=1, parent="a", workers=2)) == 0
    assert m.route(_sent("a", workers=2, final=True)) == 0
    assert "a" not in m.sticky and m.sessions[0] == 0
    # with the parent's entry gone a child goes to the least loaded
    assert m.route(_sent("a::fa:000", depth=1, parent="a", workers=2)) == 1


def test_a_registered_child_keeps_its_parent_s_entry_past_its_final_turn():
    m = StickyMirror()
    m.route(_sent("p", workers=2))
    m.register_child("p")
    m.route(_sent("p", workers=2, final=True))
    assert m.sticky["p"][1:] == [1, True]
    m.release_child("p")
    assert "p" not in m.sticky and m.sessions == [0, 0]


def test_a_worker_joining_late_starts_at_the_average_sent_and_the_latest_send():
    m = StickyMirror()
    for k in range(4):
        m.route(_sent(f"s{k}", final=True, workers=2))
    for w in (0, 0, 1, 1):
        m.returned(w)
    assert m.route(_sent("late", final=True, workers=3)) == 0
    assert m.sent == [3, 2, 2]


def test_the_mirror_picks_the_worker_aiperf_s_router_picks(monkeypatch):
    """Session trees under both, in a seeded order: turns of roots, of forked
    children (registered on their parent's entry, as are their own children)
    and of spawned ones (each on an entry of its own), and their returns."""
    monkeypatch.setattr(
        CommunicationMixin, "__init__", lambda self, **kw: HooksMixin.__init__(self)
    )
    monkeypatch.setattr(StickyCreditRouter, "_init_credit_channels", lambda *a: None)
    router, mirror = StickyCreditRouter(MagicMock(), "r"), StickyMirror()
    picked, rng = [], random.Random(5759)

    async def send_to(worker, credit):
        picked.append(int(worker))

    router._router_client = SimpleNamespace(send_to=send_to)
    for w in range(3):
        router._register_worker(str(w))
    sessions, open_credits, own_entries = [], [], 0

    async def main():
        nonlocal own_entries
        for n in range(3000):
            parent = rng.choice(sessions) if sessions and rng.random() < 0.7 else None
            mode = rng.choice(list(ConversationBranchMode))
            if rng.random() < 0.3:
                new = SimpleNamespace(id=f"s{n}", parent=parent, mode=mode, turn=0)
                new.turns = rng.randint(1, 4)
                sessions.append(new)
                if parent and mode is ConversationBranchMode.FORK:
                    for r in (router.register_child_routing, mirror.register_child):
                        r(parent.id, new.id)
            elif open_credits and rng.random() < 0.5:
                worker, credit = open_credits.pop(rng.randrange(len(open_credits)))
                router._track_credit_returned(str(worker), credit, False, False)
                mirror.returned(worker)
            elif sessions:
                s = rng.choice(sessions)
                credit = Credit(
                    id=n,
                    phase=CreditPhase.PROFILING,
                    conversation_id=s.id,
                    x_correlation_id=s.id,
                    turn_index=s.turn,
                    num_turns=s.turns,
                    issued_at_ns=0,
                    parent_correlation_id=s.parent and s.parent.id,
                    branch_mode=s.mode,
                    has_forks=rng.random() < 0.2,
                )
                await router.send_credit(credit)
                assert mirror.route(sent_of(credit, 3)) == picked[-1], n
                open_credits.append((picked[-1], credit))
                own_entries += s.parent is not None and s.id in mirror.sticky
                s.turn += 1
                if s.turn < s.turns:
                    continue
                sessions.remove(s)
                for r in (router.evict_unclaimed_sticky, mirror.evict_unclaimed):
                    r(s.id)
                if s.parent and s.mode is ConversationBranchMode.FORK:
                    for r in (router.release_child_routing, mirror.release_child):
                        r(s.parent.id)
            assert mirror.sticky.keys() == router._sticky_sessions.keys(), n
            loads = [router._workers[str(w)].active_sessions for w in range(3)]
            assert mirror.sessions in ([], loads), n

    asyncio.run(main())
    assert len(picked) > 500 and own_entries > 50


# ---- each worker's serial service ----


def test_one_instant_s_credits_leave_a_gap_apart_and_queue_on_their_worker(tmp_path):
    """Three credits at 10 s, session a twice on one worker (the first misses,
    building a 2 MB conversation; the second hits, after the first's body is
    written) and b's on the other."""
    p = _params(tmp_path)
    m = StartModel(p, Sizes({"a": 2_000_000}))
    placed = m.place(
        10.0,
        [
            ((1,), _sent("a", workers=2), 1_000_000, False),
            ((2,), _sent("b", workers=2, final=True), 500_000, False),
            ((3,), _sent("a", workers=2), 1_000_000, False),
        ],
    )
    first = 10.0 + 0.003 + 0.004 + 0.02  # miss: a + b * 1 MB + c * 2 MB
    second = 10.0 + 0.0001 + p.service("root", True, 0.5, 0.0)
    third = (
        first + 0.004 * 1.0 + p.service("root", False, 1.0, 0.0)
    )  # waits out the post
    assert placed == [
        ((1,), pytest.approx(first)),
        ((2,), pytest.approx(second)),
        ((3,), pytest.approx(third)),
    ]
    assert m.issue_free == pytest.approx(10.0003)
    # a later instant's credits queue behind the issue still out
    assert (
        m.place(10.0001, [((4,), _sent("c", workers=2, final=True), 0, False)])[0][1]
        >= 10.0003
    )


def test_credits_a_cap_released_leave_the_release_gap_apart(tmp_path):
    """Three cap-released credits then one other on three idle workers, hits
    of empty bodies: issued 0, r, 2r, then 2r + r, the last one's own gap
    counted from the third's issue."""
    p = _params(tmp_path, gap_s=0.0001, release_gap_s=0.001)
    m = StartModel(p, Sizes({}))
    for w in range(4):
        m.sessions[w] = {f"s{w}"}
    sends = [((k,), _sent(f"s{k}", workers=4), 0, k < 3) for k in range(4)]
    starts = [t - 0.001 for _, t in m.place(5.0, sends)]  # less root/hit's a
    assert starts == pytest.approx([5.0, 5.001, 5.002, 5.003])
    assert m.issue_free == pytest.approx(5.0031)
    assert _params(tmp_path).release_gap_s == _params(tmp_path).gap_s


def test_a_final_turn_s_session_is_evicted_so_its_worker_misses_it_again(tmp_path):
    m = StartModel(_params(tmp_path), Sizes({"a": 1_000_000}))
    a = m.place(0.0, [((1,), _sent("a", final=True, workers=1), 0, False)])
    b = m.place(1.0, [((2,), _sent("a", workers=1), 0, False)])
    assert a[0][1] == pytest.approx(0.003 + 0.01)
    assert b[0][1] == pytest.approx(1.0 + 0.003 + 0.01)


def test_a_returned_credit_frees_its_worker_s_slot_once():
    m = StartModel(None)
    m.worker_of[(1,)] = 0
    m.router._grow(1)
    m.router.in_flight[0] = 1
    m.returned((1,))
    m.returned((1,))
    assert m.router.in_flight == [0]


# ---- the conversation sizes ----


def test_the_sizes_come_from_aiperf_s_memory_map_index_for_the_benchmark(
    tmp_path, monkeypatch
):
    from aiperf.common.environment import Environment

    monkeypatch.setattr(Environment.DATASET, "MMAP_BASE_PATH", tmp_path)
    sizes = ConversationSizes.for_benchmark("000000000007")
    assert sizes.path == tmp_path / "aiperf_mmap_000000000007" / "index.dat"
    with pytest.raises(RuntimeError, match="no aiperf memory-map index"):
        sizes.size("t")
    sizes.path.parent.mkdir()
    sizes.path.write_text(json.dumps({"format": "payload_bytes", "offsets": {}}))
    with pytest.raises(RuntimeError, match="'payload_bytes' index"):
        ConversationSizes(sizes.path).size("t")
    offsets = {"t": {"offset": 0, "size": 1709}}
    sizes.path.write_text(json.dumps({"format": "conversation", "offsets": offsets}))
    s = ConversationSizes(sizes.path)
    assert (s.size("t"), s.size("missing")) == (1709, 0)


def test_a_credit_is_read_as_aiperf_s_router_sees_it():
    credit = SimpleNamespace(
        x_correlation_id="c",
        parent_correlation_id="p",
        conversation_id="t::fa:001",
        agent_depth=1,
        is_final_turn=True,
        has_forks=False,
        branch_mode=ConversationBranchMode.SPAWN,
    )
    sent = Sent("c", "p", "t::fa:001", 1, True, False, 32, spawn=True)
    assert sent_of(credit, 32) == sent
    credit.branch_mode = ConversationBranchMode.FORK
    assert sent_of(credit, 32) == dataclasses.replace(sent, spawn=False)


# ---- the scheduler's issue order ----


class GrantingClock:
    def __init__(self) -> None:
        self.t = 1000.0
        self.waits = []

    def now(self) -> float:
        return self.t

    def wait(self, t, phase_deadline=False):
        fut = asyncio.get_running_loop().create_future()
        self.waits.append((t, fut))
        return fut

    def withdraw(self, fut) -> None:
        self.waits = [w for w in self.waits if w[1] is not fut]
        if not fut.done():
            fut.set_result(None)

    def grant(self) -> None:
        self.t = min(t for t, _ in self.waits)
        due = [fut for t, fut in self.waits if t <= self.t]
        self.waits = [w for w in self.waits if w[0] > self.t]
        for fut in due:
            fut.set_result(None)


def _fire(monkeypatch, on: bool, cap) -> list:
    """Timers g0, g1, g2 (two each) armed at 1000 s; `cap(scheduler)` runs at
    1001 s. Each fired task's (name, clock time, origin)."""
    if on:
        monkeypatch.setenv(ENV, "x.json")
    else:
        monkeypatch.delenv(ENV, raising=False)

    async def main():
        clock = GrantingClock()
        monkeypatch.setattr(ClockPacedLoopScheduler, "clock", clock)
        s = ClockPacedLoopScheduler()
        fired = []

        async def turn(name):
            fired.append((name, clock.now(), ORIGIN.get()))

        for g, base in (("g0", 5000.0), ("g1", 3000.0), ("g2", 4000.0)):
            s.schedule_later(base + 1234.567, turn(f"{g}a"), group_id=g)
            s.schedule_later(base + 1300.0, turn(f"{g}b"), group_id=g)
        s.schedule_later(1.0, _capping(s, cap), group_id=None)
        for _ in range(10_000):
            if len(fired) == 6:
                break
            await asyncio.sleep(0)
            if clock.waits:
                clock.grant()
        return fired

    async def _capping(s, cap):
        cap(s)

    return asyncio.run(main())


def test_timers_the_caps_release_to_now_issue_in_release_order_then_their_own(
    monkeypatch,
):
    """At 1001 s the per-trace caps release g2, then g0, then g1 to now:
    aiperf issues their first timers in that order, as its call_soon runs them;
    each group's second stays its 65.433 s later and carries (1, at, armed)."""

    def cap(s):
        for g in ("g2", "g0", "g1"):
            s.cap_pending_delay_for_group(g, 0.0)

    fired = _fire(monkeypatch, True, cap)
    assert sorted((o, n) for n, _, o in fired[:3]) == [
        ((0, 0), "g2a"),
        ((0, 1), "g0a"),
        ((0, 2), "g1a"),
    ]
    assert all(t == 1001.0 for _, t, _ in fired[:3])
    assert sorted(n for n, *_ in fired[3:]) == ["g0b", "g1b", "g2b"]
    assert all(o[0] == 1 and o[1] == t and t > 1066 for _, t, o in fired[3:])


def test_with_the_variable_unset_no_fired_task_carries_an_origin(monkeypatch):
    def cap(s):
        for g in ("g2", "g0", "g1"):
            s.cap_pending_delay_for_group(g, 0.0)

    fired = _fire(monkeypatch, False, cap)
    assert {o for *_, o in fired} == {None}
    assert sorted(n for n, *_ in fired) == ["g0a", "g0b", "g1a", "g1b", "g2a", "g2b"]


# ---- the traffic LP ----


class Runtime:
    """The traffic LP's runtime at 10 s; its first grant, at 100 s, releases a
    stream event no worker reports, which holds the traffic LP there."""

    def __init__(self, now=10.0) -> None:
        self.now, self.seq, self.sent, self.held = now, 0, [], False
        self.stream = "frontend->traffic:stream"
        self.released = {self.stream: set()}
        self.table = SimpleNamespace(lookahead=lambda ch: LOOK)

    def stamp_send(self, ch, at=None):
        self.seq += 1
        arrival = self.now + LOOK if at is None else at
        self.sent.append(arrival)
        return arrival, self.seq - 1

    def check_arrival(self, ch, arrival, seq) -> None:
        pass

    def next_event(self, t, t_daemon=math.inf):
        t = min(t, t_daemon)
        if not self.held and t >= 100.0:
            self.now, self.held = 100.0, True
            self.released[self.stream].add(0)
        else:
            self.now = t
        return self.now

    def close(self) -> None:
        pass


def _key(num):
    return credit_key(CreditPhase.PROFILING, 0, num)


async def _stamps(tmp_path, model, sends, sizes, seed=None):
    """`sends`: (num, origin or None, Sent) sent at 10 s in that order; each
    worker reports `sizes[num]` bytes. The published stamps, by seq."""
    prefix = str(tmp_path / f"lp-{uuid.uuid4().hex[:8]}")
    traffic = TrafficLP(Runtime(), prefix, seed=seed, start_model=model)
    stamps, reports = addresses(prefix)
    sub = zmq.asyncio.Context.instance().socket(zmq.SUB)
    sub.connect(stamps)
    sub.subscribe(b"")
    await traffic.subscribed(1)
    push = zmq.Context.instance().socket(zmq.PUSH)
    push.connect(reports)
    try:
        for num, origin, s in sends:
            token = ORIGIN.set(origin)
            try:
                traffic.send(_key(num), (0, "profiling", f"c{num}", 0, ""), sent=s)
            finally:
                ORIGIN.reset(token)
        with pytest.raises(TimeoutError):  # no stamp before every size is in
            await asyncio.wait_for(sub.recv_pyobj(), 0.1)
        for num, *_ in sends:
            push.send_pyobj((_key(num), sizes[num]))
        return (
            sorted([await sub.recv_pyobj() for _ in sends], key=lambda s: s[2]),
            traffic,
        )
    finally:
        traffic.done.cancel()
        push.close(linger=0)
        sub.close(linger=0)


def test_one_instant_s_sends_issue_in_timer_order_then_seeded_and_arrive_at_their_starts(
    tmp_path,
):
    """Credits 0-3 at 10 s on one worker: 2 came from a timer a cap released,
    0 from one due at its own time, 1 and 3 from no timer, so they leave 2, 0,
    then 1 and 3 in their ranks' order; the worker serves them in turn, each arriving at its
    start plus the lookahead, the seqs in arrival order."""
    p = _params(tmp_path, gap_s=0.0)
    model = StartModel(p, Sizes({}))
    sends = [
        (0, (1, 10.0, 7), _sent("s0", workers=1)),
        (1, None, _sent("s1", workers=1)),
        (2, (0, 0), _sent("s2", workers=1)),
        (3, None, _sent("s3", workers=1)),
    ]
    sizes = {0: 1_000_000, 1: 0, 2: 2_000_000, 3: 500_000}
    published, _ = asyncio.run(_stamps(tmp_path, model, sends, sizes))
    t, starts = 10.0, {}
    for num in (2, 0, 1, 3):
        t += p.service("root", True, sizes[num] / 1e6, 0.0)
        starts[num] = t
        t += 0.004 * sizes[num] / 1e6
    assert [(k, seq) for k, _, seq, *_ in published] == [
        (_key(n), i) for i, n in enumerate((2, 0, 1, 3))
    ]
    assert [a for _, a, *_ in published] == pytest.approx(
        [starts[n] + LOOK for n in (2, 0, 1, 3)]
    )


def test_the_seqs_follow_arrivals_across_workers_not_the_issue_order(tmp_path):
    """Credit 0 misses a 5 MB conversation on worker 0; credit 1, issued after
    it, hits on worker 1 and arrives first, taking seq 0."""
    model = StartModel(_params(tmp_path), Sizes({"big": 5_000_000}))
    model.sessions[1] = {"s1"}
    sends = [(0, (0, 0), _sent("big")), (1, (0, 1), _sent("s1"))]
    published, _ = asyncio.run(_stamps(tmp_path, model, sends, {0: 0, 1: 0}))
    assert [k for k, *_ in published] == [_key(1), _key(0)]
    assert published[1][1] == pytest.approx(10.0 + 0.003 + 0.05 + LOOK)


def test_a_cancel_under_the_model_arrives_no_earlier_than_its_request(tmp_path):
    async def main():
        model = StartModel(_params(tmp_path), Sizes({"big": 50_000_000}))
        published, traffic = await _stamps(
            tmp_path, model, [(0, None, _sent("big"))], {0: 0}
        )
        return published, traffic

    published, traffic = asyncio.run(main())
    arrival = published[0][1]
    assert arrival == pytest.approx(10.0 + 0.003 + 0.5 + LOOK)
    assert traffic._arrivals[_key(0)] == arrival  # what the cancel waits for


def test_the_model_refuses_an_ingress_a_credit_time_and_a_send_it_cannot_read(
    tmp_path,
):
    model = StartModel(_params(tmp_path), Sizes({}))
    ingress = SimpleNamespace()  # any ingress

    async def main():
        prefix = str(tmp_path / "lp")
        with pytest.raises(ValueError, match="refused with an ingress"):
            TrafficLP(Runtime(), prefix + "1", ingress=ingress, start_model=model)
        with pytest.raises(ValueError, match="refused with an ingress"):
            TrafficLP(Runtime(), prefix + "2", credit_s=0.001, start_model=model)
        t = TrafficLP(Runtime(), prefix + "3", start_model=model)
        try:
            with pytest.raises(ValueError, match="reads its credit"):
                t.send(_key(0), None)
        finally:
            t.done.cancel()

    asyncio.run(main())


def test_the_model_comes_from_its_variable_and_is_off_without_it(tmp_path, monkeypatch):
    p = tmp_path / "params.json"
    p.write_text(json.dumps({"gap_s": 0.0, "post_s_per_mb": 0.0, "cost": COST}))
    monkeypatch.setenv(ENV, str(p))
    assert StartModel.from_env().params.cost["fa", True] == (0.002, 0.003, 0.02)
    monkeypatch.setenv(ENV, "")
    assert StartModel.from_env() is None
    monkeypatch.delenv(ENV)
    assert StartModel.from_env() is None


@pytest.mark.parametrize(
    "name, switches", [("dsv41_cal1", (False, False)), ("m31_cal10_conn", (True, True))]
)
def test_a_bare_name_loads_a_parameter_set_shipped_with_the_package(
    monkeypatch, name, switches
):
    """Fitted on CAL records alone, dsv41_cal1 on DSv4.1's (hi c307, c256,
    caladdps c307, b48, pb64), m31_cal10_conn on ten of MiniMax-M3.1's, with
    miss_yield and connect_waits on; a session miss costs ~1.5 ms a MB of its
    conversation, whatever its kind."""
    from compass_harness.aiperf_start import PARAMS_DIR, params_path

    assert params_path(name) == PARAMS_DIR / f"{name}.json"
    assert str(params_path("/x/y.json")) == "/x/y.json"
    monkeypatch.setenv(ENV, name)
    p = StartModel.from_env().params
    assert (p.miss_yield, p.connect_waits) == switches
    shipped = json.loads((PARAMS_DIR / f"{name}.json").read_text())
    assert shipped["cal_only"] and all("cellc" not in f for f in shipped["fitted_on"])
    assert all(0.001 < p.cost[k, True][2] < 0.002 for k in ("root", "fa", "other"))
    assert 0 < p.gap_s < 1e-4 and 0 < p.post_s_per_mb < 0.01


# ---- one trigger's sends in rank order (i3xCA-IR), or by credit number ----


def _rank(conv):
    return (0, "profiling", conv, 0, "")


@pytest.mark.parametrize(
    "aiperf_order, order", [(False, (5, 4, 2, 3, 1, 0)), (True, (4, 5, 2, 3, 0, 1))]
)
def test_one_trigger_s_sends_leave_in_rank_or_credit_order_and_triggers_in_their_place(
    tmp_path, aiperf_order, order
):
    """At 10 s, credits 0 and 1 from one return (trigger rank "z"), 2 from
    another ("a"), 3 with no trigger (its own, rank "c3"), 4 and 5 from one
    timer. The timer's go first, then unseeded the triggers in their ranks'
    order (a, c3, z), whatever order aiperf sent them in. One timer's and one
    trigger's own go in their ranks' order, 5 ("c0") before 4 and 1 ("c1")
    before 0, or with the aiperf send order in their credits'."""
    model = StartModel(_params(tmp_path, gap_s=0.0), Sizes({}))
    sends = [
        (0, ("T", _rank("z")), _sent("s0", workers=1)),
        (1, ("T", _rank("z")), _sent("s1", workers=1)),
        (2, ("T", _rank("a")), _sent("s2", workers=1)),
        (3, None, _sent("s3", workers=1)),
        (4, (1, 10.0, 7), _sent("s4", workers=1)),
        (5, (1, 10.0, 7), _sent("s5", workers=1)),
    ]

    async def main():
        prefix = str(tmp_path / f"lp-{uuid.uuid4().hex[:8]}")
        traffic = TrafficLP(
            Runtime(), prefix, aiperf_order=aiperf_order, start_model=model
        )
        stamps, reports = addresses(prefix)
        sub = zmq.asyncio.Context.instance().socket(zmq.SUB)
        sub.connect(stamps)
        sub.subscribe(b"")
        await traffic.subscribed(1)
        push = zmq.Context.instance().socket(zmq.PUSH)
        push.connect(reports)
        convs = ("c2", "c1", "c0", "c3", "c4", "c0")  # by credit number
        ranks = {num: _rank(conv) for num, conv in enumerate(convs)}
        try:
            for num, origin, s in sends:
                token = ORIGIN.set(origin)
                try:
                    traffic.send(_key(num), ranks[num], sent=s)
                finally:
                    ORIGIN.reset(token)
            for num, *_ in sends:
                push.send_pyobj((_key(num), 0))
            assert not traffic._fired  # the aiperf send order's without the model
            return sorted([await sub.recv_pyobj() for _ in sends], key=lambda x: x[2])
        finally:
            traffic.done.cancel()
            push.close(linger=0)
            sub.close(linger=0)

    published = asyncio.run(main())
    assert [k for k, *_ in published] == [_key(n) for n in order]


def _order(aiperf_order, sends, seed=None) -> list:
    """The credit numbers of one instant's `sends`, each (number, conversation,
    origin), given in the order aiperf sent them, in the order they leave in."""
    traffic = TrafficLP.__new__(TrafficLP)
    traffic.seed, traffic.aiperf_order = seed, aiperf_order
    traffic._origins = {_key(num): (origin, None) for num, _, origin in sends}
    sent = [(_rank(conv), _key(num)) for num, conv, _ in sends]
    return [key[2] for _, key in sorted(sent, key=traffic._issue_order)]


@pytest.mark.parametrize("seed", [None, "s4"])
def test_lanes_replaying_a_conversation_keep_their_order_only_by_credit(seed):
    """One dispatch over four lanes, the last two replaying the first two's
    conversations: the ranks put each replay beside its first lane, the credits'
    numbers keep aiperf's walk. So do one lane's subagent and flat chain."""
    start = ("T", (-2, "warmup", "", -1, ""))
    lanes = [(num, conv, start) for num, conv in enumerate(("a", "b", "a", "b"))]
    assert _order(False, lanes, seed) == [0, 2, 1, 3]
    assert _order(True, lanes, seed) == [0, 1, 2, 3]
    lane = [(0, "a", start), (1, "a::sa:subagent_007", start), (2, "a::fa:010", start)]
    assert _order(False, lane, seed) == [0, 2, 1]
    assert _order(True, lane, seed) == [0, 1, 2]


@pytest.mark.parametrize("seed", [None, "s4"])
def test_two_returns_of_one_rank_stay_two_triggers_by_credit(seed):
    """Credits 7 and 8, one turn two lanes replay unmarked, return at one
    instant and send two requests each; the wall clock says whose callback runs
    first and how their numbers mix. Return 7's leave first in either run."""

    def run(numbers):
        sends = [
            (num, f"c{num}", ("T", _rank("r"), (0, back)))
            for back, nums in numbers.items()
            for num in nums
        ]
        order = _order(True, sorted(sends), seed)
        return [next(b for b, nums in numbers.items() if n in nums) for n in order]

    assert run({7: (10, 12), 8: (11, 13)}) == [7, 7, 8, 8]
    assert run({7: (11, 13), 8: (10, 12)}) == [7, 7, 8, 8]


@pytest.mark.parametrize("seed", [None, "s4"])
@pytest.mark.parametrize("aiperf_order", [False, True])
def test_a_send_with_no_trigger_may_share_its_rank_with_one(aiperf_order, seed):
    """Credit 5, of no trigger, is the turn whose return in another lane, credit
    3, sent credit 6 at the same instant: one place, and an order all the same."""
    number = ((0, 3),) if aiperf_order else ()
    sends = [(5, "r", None), (6, "r::sa:x", ("T", _rank("r"), *number))]
    order = _order(aiperf_order, sends, seed)
    assert order == _order(aiperf_order, sends[::-1], seed)
    assert order == ([6, 5] if aiperf_order else [5, 6])


@pytest.mark.parametrize("aiperf_order", [False, True])
def test_a_return_s_callback_runs_as_its_credit_s_trigger_under_the_model(
    tmp_path, aiperf_order
):
    """The hold wraps aiperf's return callback: under the start model, with
    the router's rank, the callback (and the tasks it makes) see the returned
    credit's rank as their trigger, with the aiperf send order its number too;
    without the model, none."""
    seen = []

    async def callback(worker_id, message):
        seen.append(ORIGIN.get())

        async def child():
            seen.append(ORIGIN.get())

        await asyncio.ensure_future(child())

    def rank(credit):
        return _rank(credit.conversation_id)

    async def one(model):
        traffic = TrafficLP(
            Runtime(),
            str(tmp_path / f"lp-{uuid.uuid4().hex[:8]}"),
            aiperf_order=aiperf_order,
            start_model=model,
        )
        try:
            held = traffic.hold(callback, rank)
            credit = SimpleNamespace(
                phase=CreditPhase.PROFILING, phase_index=0, id=7, conversation_id="r"
            )
            await held("w", SimpleNamespace(credit=credit, error="x"))
            for _ in range(200):  # the hold's own task passes the return
                await asyncio.sleep(0)
        finally:
            traffic.done.cancel()

    asyncio.run(one(StartModel(_params(tmp_path), Sizes({}))))
    asyncio.run(one(None))
    trigger = ("T", _rank("r"), (0, 7)) if aiperf_order else ("T", _rank("r"))
    assert seen == [trigger, trigger, None, None]


def test_a_phase_start_s_dispatch_is_one_trigger_only_under_the_variable(
    monkeypatch,
):
    from aiperf.timing.strategies.agentic_replay import AgenticReplayStrategy
    from compass_harness.aiperf_start import phase_start
    from compass_harness.strategy import CompassAgenticReplay

    seen = []

    async def upstream(self):
        seen.append(ORIGIN.get())

    monkeypatch.setattr(AgenticReplayStrategy, "execute_phase", upstream)
    s = CompassAgenticReplay.__new__(CompassAgenticReplay)
    s.config = SimpleNamespace(phase=CreditPhase.PROFILING)
    monkeypatch.setenv(ENV, "dsv41_cal1")
    asyncio.run(s.execute_phase())
    monkeypatch.delenv(ENV)
    asyncio.run(s.execute_phase())
    assert seen == [("T", phase_start(CreditPhase.PROFILING)), None]
    assert phase_start(CreditPhase.PROFILING) < _rank("a")  # rank-shaped, comparable


# ---- a session miss's decode holds the loop, its rest yields (miss_yield) ----

YIELD_COST = {
    **COST,
    "root/miss": {"a_s": 0.002, "b_s_per_mb": 0.0, "convmb_s": 0.01},
}


def _yield_params(tmp_path, **over):
    return _params(tmp_path, cost=YIELD_COST, miss_yield=True, **over)


def test_miss_yield_is_off_unless_the_parameters_name_it(tmp_path):
    assert _params(tmp_path).miss_yield is False
    assert _yield_params(tmp_path).miss_yield is True
    with pytest.raises(ValueError, match="miss_yield"):
        _params(tmp_path, miss_yield="yes")
    from compass_harness.aiperf_start import PARAMS_DIR

    assert "miss_yield" not in json.loads((PARAMS_DIR / "dsv41_cal1.json").read_text())


def test_a_miss_decodes_holding_its_worker_and_starts_after_what_came_meanwhile(
    tmp_path,
):
    """One worker at 10 s: miss a decodes a 5 MB conversation (50 ms), hits b and
    c, issued 0.1 and 0.2 ms later, wait for it and start first, a hit's cost
    each (post 0); a starts after them, its rest (2 ms) on top."""
    p = _yield_params(tmp_path, gap_s=0.0001, post_s_per_mb=0.0)
    m = StartModel(p, Sizes({"a": 5_000_000}))
    m.sessions[0] = {"b", "c"}
    placed = m.place(
        10.0,
        [
            ((1,), _sent("a", workers=1), 0, False),
            ((2,), _sent("b", workers=1), 0, False),
            ((3,), _sent("c", workers=1), 0, False),
        ],
    )
    end = 10.0 + 0.05
    assert placed == [
        ((2,), pytest.approx(end + 0.001)),
        ((3,), pytest.approx(end + 0.002)),
    ]
    assert m.last_deferred == [((1,), pytest.approx(end))]
    assert m.due(end - 1e-6) == []
    assert m.due(end) == [((1,), pytest.approx(end + 0.002 + 0.002))]


def test_a_later_credit_runs_before_a_miss_only_if_it_comes_before_the_decode_ends(
    tmp_path,
):
    p = _yield_params(tmp_path, gap_s=0.0, post_s_per_mb=0.0)
    m = StartModel(p, Sizes({"a": 5_000_000, "d": 5_000_000}))
    m.sessions[0] = {"b", "c"}
    m.place(10.0, [((1,), _sent("a", workers=1), 0, False)])  # decode ends 10.05
    early = m.place(10.02, [((2,), _sent("b", workers=1), 0, False)])
    assert early == [
        ((2,), pytest.approx(10.051))
    ]  # waits out the decode, then before a
    late = m.place(10.06, [((3,), _sent("c", workers=1), 0, False)])
    a_start = 10.051 + 0.002
    assert late == [
        ((1,), pytest.approx(a_start)),
        ((3,), pytest.approx(10.06 + 0.001)),
    ]


def test_the_traffic_lp_stamps_a_decoding_miss_once_the_clock_reaches_its_end(tmp_path):
    """Credits 0 (miss, 5 MB conversation) and 1 (hit) at 10 s on one worker:
    1 is stamped at the instant; 0 only once the clock has reached its decode's
    end, the traffic LP's own wait, after 1."""
    p = _yield_params(tmp_path, gap_s=0.0, post_s_per_mb=0.0)
    model = StartModel(p, Sizes({"s0": 5_000_000}))
    model.sessions[0] = {"s1"}
    sends = [(0, None, _sent("s0", workers=1)), (1, None, _sent("s1", workers=1))]
    published, _ = asyncio.run(_stamps(tmp_path, model, sends, {0: 0, 1: 0}))
    assert [k for k, *_ in published] == [_key(1), _key(0)]
    assert published[0][1] == pytest.approx(10.05 + 0.001 + LOOK)
    assert published[1][1] == pytest.approx(10.05 + 0.001 + 0.002 + LOOK)


def test_a_cancel_stamps_a_miss_still_decoding_first(tmp_path):
    p = _yield_params(tmp_path, gap_s=0.0, post_s_per_mb=0.0)
    model = StartModel(p, Sizes({"s0": 50_000_000}))

    async def main():
        traffic = TrafficLP(
            Runtime(), str(tmp_path / f"lp-{uuid.uuid4().hex[:8]}"), start_model=model
        )
        try:
            traffic._origins[_key(0)] = (None, _sent("s0", workers=1))
            traffic._unstamped.append(((0, "profiling", "s0", 0, ""), _key(0)))
            traffic._bodies[_key(0)] = 0
            traffic._stamp_placed(force=False)
            assert _key(0) not in traffic.open  # decoding until 10.5
            traffic._stamp_placed(force=True)
            return dict(traffic.open), dict(traffic._arrivals)
        finally:
            traffic.done.cancel()

    opened, arrivals = asyncio.run(main())
    assert _key(0) in opened and arrivals[_key(0)] == pytest.approx(10.5 + 0.002 + LOOK)


# ---- a request that opens a connection leaves at its worker's run's end (connect_waits) ----


def test_connect_waits_is_off_unless_the_parameters_name_it(tmp_path):
    assert _params(tmp_path).connect_waits is False
    assert _params(tmp_path, connect_waits=True).connect_waits is True
    for other in (1, "true", None):
        with pytest.raises(ValueError, match="connect_waits .* is no bool"):
            _params(tmp_path, connect_waits=other)


def _waiting(tmp_path, **sizes) -> StartModel:
    """A model under the rule, whose workers hold sessions a to e, so that each
    of their credits takes 1 ms; a miss decodes a conversation of `sizes`."""
    p = _yield_params(tmp_path, gap_s=0.0, post_s_per_mb=0.0, connect_waits=True)
    model = StartModel(p, Sizes(sizes))
    model.sessions = {w: set("abcde") for w in range(2)}
    return model


def _starts(tmp_path, model, *instants) -> list[dict]:
    """On one traffic LP, each of `instants`, ``(t, sends, back)``: its hold at
    `t`, or a cancel's where `t` is None, stamps the requests `sends`,
    ``(number, Sent)``, of empty bodies, then those numbered `back` return.
    Each instant's starts by request."""

    async def main():
        prefix = str(tmp_path / f"lp-{uuid.uuid4().hex[:8]}")
        traffic, out = TrafficLP(Runtime(), prefix, start_model=model), []
        returned = traffic.hold(AsyncMock())
        try:
            for t, sends, back in instants:
                traffic.rt.now = t or traffic.rt.now
                for num, sent in sends:
                    traffic.send(_key(num), (num,), sent=sent)
                    traffic._take((_key(num), 0))  # its worker's report
                before = set(traffic._arrivals)
                traffic._stamp_placed(force=t is None)
                stamped = traffic._arrivals.keys() - before
                out.append({k[2]: traffic._arrivals[k] - LOOK for k in stamped})
                for num in back:
                    credit = SimpleNamespace(
                        phase=CreditPhase.PROFILING, phase_index=0, id=num
                    )
                    await returned("w", SimpleNamespace(credit=credit, error="refused"))
        finally:
            traffic.done.cancel()
        return out

    return asyncio.run(main())


def _client_runs(*lengths) -> list[list[int]]:
    """aiperf's own client on one event loop, as a worker has it: each run's
    requests all wait on the loop before the first starts, and are answered
    before the next run. How many of its run had started as each one's body left."""

    async def answer(request):
        await request.read()
        return web.json_response({})

    async def main():
        app, client = web.Application(), AioHttpClient(timeout=30.0)
        app.router.add_post("/", answer)
        runner = web.AppRunner(app)
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        url, runs = f"http://127.0.0.1:{runner.addresses[0][1]}/", []
        try:
            for n in lengths:
                sends = (client.post_request(url, b"{}", {}) for _ in range(n))
                records = await asyncio.gather(*sends)
                starts = [r.start_perf_ns for r in records]
                left = [r.trace_data.request_send_end_perf_ns for r in records]
                runs.append([sum(s <= at for s in starts) for at in left])
        finally:
            await client.close()
            await runner.cleanup()
        return runs

    return asyncio.run(main())


def test_a_request_leaves_when_aiperf_s_own_client_sends_it(tmp_path):
    """Runs of 2, 4 and 4 requests at one worker, each answered before the next:
    how many of its run had started as each one left. The first two open a
    connection each and leave once both have; the second run's first two find
    those idle and leave at their own starts, its others at its end; the third
    run finds four idle."""
    runs = [("ab", 10.0), ("abcd", 20.0), ("abcd", 30.0)]
    instants, num = [], 0
    for sessions, t in runs:
        sends = [(num + k, _sent(s, workers=1)) for k, s in enumerate(sessions)]
        num += len(sends)
        instants.append((t, sends, [n for n, _ in sends]))
    placed = _starts(tmp_path, _waiting(tmp_path), *instants)
    started = [
        [round((starts[n] - t) / 0.001) for n in sorted(starts)]
        for starts, (_, t) in zip(placed, runs)
    ]
    assert started == [[2, 2], [1, 2, 4, 4], [1, 2, 3, 4]]
    if sys.version_info < (3, 12):
        pytest.skip("aiohttp writes a body at once only from Python 3.12 on")
    assert started == _client_runs(2, 4, 4)


def test_a_connection_is_idle_once_its_request_returned_and_on_its_own_worker(tmp_path):
    """Requests 0 and 2 open worker 0's two connections and 1 opens worker 1's,
    each leaving as its own worker's run ends; 0 and 1 return. Then on worker 0
    request 3 takes the connection 0 gave back, while 2 keeps the other: 4 and 6
    open one each and leave at the run's end. On worker 1, 5 takes 1's, its only
    one so far: 7 and 8 open one each."""
    first = [(n, _sent(s)) for n, s in enumerate("abc")]
    then = [(n, _sent(s)) for n, s in enumerate("acbcbb", 3)]
    instants = (10.0, first, (0, 1)), (20.0, then, ())
    starts = _starts(tmp_path, _waiting(tmp_path), *instants)
    assert starts[0] == pytest.approx({0: 10.002, 1: 10.001, 2: 10.002})
    assert starts[1] == pytest.approx(
        {3: 20.001, 4: 20.003, 5: 20.001, 6: 20.003, 7: 20.003, 8: 20.003}
    )


def test_what_opens_a_connection_waits_for_its_worker_s_decode(tmp_path):
    """One worker at 10 s: two misses decode conversations of 5 MB until 10.05
    and 10.1 s, then a hit takes 1 ms and each miss's rest 2 ms. All open a
    connection, so none is stamped before the clock has reached the second end,
    and they leave together at the last start."""
    sends = [(n, None, _sent(s, workers=1)) for n, s in enumerate(("s0", "s1", "a"))]
    model, empty = _waiting(tmp_path, s0=5_000_000, s1=5_000_000), {0: 0, 1: 0, 2: 0}
    published, _ = asyncio.run(_stamps(tmp_path, model, sends, empty))
    assert [k for k, *_ in published] == [_key(2), _key(0), _key(1)]
    assert [a for _, a, *_ in published] == pytest.approx([10.105 + LOOK] * 3)


def test_a_decode_holds_only_its_own_worker_s_requests(tmp_path):
    """At 10 s a miss on worker 0 decodes until 10.5 s, and a hit on worker 1
    opens a connection: it is stamped at once."""
    model = _waiting(tmp_path, s0=50_000_000)
    sends = [(0, _sent("s0")), (1, _sent("a"))]
    now, later = _starts(tmp_path, model, (10.0, sends, ()), (10.5, (), ()))
    assert now == pytest.approx({1: 10.001})
    assert later == pytest.approx({0: 10.502})


def test_a_cancel_stamps_what_waits_for_a_connection_first(tmp_path):
    """At 10 s a miss decodes until 10.5 s and a hit waits behind it. A cancel, at
    10 s too, finds another miss and hit just sent, whose run follows theirs."""
    before = [(0, _sent("s0", workers=1)), (1, _sent("a", workers=1))]
    since = [(2, _sent("s1", workers=1)), (3, _sent("b", workers=1))]
    model = _waiting(tmp_path, s0=50_000_000, s1=50_000_000)
    held, cancelled = _starts(tmp_path, model, (10.0, before, ()), (None, since, ()))
    assert not held
    assert cancelled == pytest.approx({0: 10.503, 1: 10.503, 2: 11.006, 3: 11.006})
