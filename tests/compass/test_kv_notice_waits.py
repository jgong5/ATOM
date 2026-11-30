# SPDX-License-Identifier: MIT
"""``COMPASS_KV_NOTICE_AT_DONE=1`` outside a forward's charge (item 53, #3720;
`connector.NoticeWalk`, `atom.compass.run._NoticeClock`): Mooncake's
producer serves from its own threads whatever the stage loop waits on. Its
write listener hands each write request to the send executor on arrival
(``mooncake_connector.py`` ``_write_listener``) and the send worker notifies
decode right after the RDMA (``_execute_transfer``:
``_notify_transfer_result``). So the engine's clock steps each wait outside a
forward's charge (a later stage's ``recv_metadata``, the PP-IPC frames and
acks, the head's completions, Store replies, the idle point, ``W_post``): the
stage takes its write requests and decides its writes at each step, and the
wait stops at the next write's decided end. The engine's clock is the plain
`_PublishedClock` unless the switch is set on a prefill engine no DP group
shares whose run serves its writes on its stages.
"""

import math
from types import SimpleNamespace

import pytest
from test_kv_notice_at_done import PAIR, WINDOW, _alone, _only
from test_kv_remote_prefill import L
from test_kv_stage_serve import SERVE, served  # noqa: F401  (the fixture)

from atom.compass import run
from atom.compass.kv import connector
from atom.compass.kv.transfer import DeviceQueue
from atom.utils import clock
from atom.utils.clock import LPRuntime

END = 1.0 + 19.0 + (1.0 + 2.0) + 0.1 + 2.0  # test_kv_stage_serve's middle stage, a write of 2 blocks at 0.5
REQ = "engine-D->engine-P-pp1:kv_write_req"


class Tape:
    """The clock authority as a script: each request gets the next grant; the
    sends each request reports are kept, and the times asked."""

    def __init__(self, grants=()):
        self.grants, self.sent, self.asked = list(grants), [], []

    def send(self, request):
        self.asked.append((request[0], request[1]))
        self.sent += request[2]

    def recv(self):
        return self.grants.pop(0)


class Echo(Tape):
    """Each request granted at its own time, releasing nothing."""

    def recv(self):
        return (self.asked[-1][1], {})


class Obs:
    """A wait observer that names its steps from a list and records its calls."""

    def __init__(self, stops=()):
        self.stops, self.seen, self.back = list(stops), [], []

    def wait_stop(self, rt, until, event):
        self.seen.append((rt.now, until, event))
        return self.stops.pop(0) if self.stops else None

    def wait_returned(self, rt):
        self.back.append(rt.now)


def _notices(rt):
    return [e for e in rt.conn.sent + rt.send_log if ":kv_write_done" in e[0]]


class Observed(run._ObservedWaits, LPRuntime):
    """An LP runtime whose waits an observer may step (`run._ObservedWaits`)."""


@pytest.fixture
def oserved(monkeypatch, request):
    """`served`, its runtimes `Observed` ones."""
    import test_kv_stage_serve

    monkeypatch.setattr(test_kv_stage_serve, "LPRuntime", Observed)
    return request.getfixturevalue("served")


# ---- the stepped waits (atom.compass.run._ObservedWaits) ----


def test_a_runtime_has_no_observer_unless_handed_one(oserved):
    rt = oserved.rts["engine-P-pp1"]
    assert rt.wait_observer is None and rt.waits_held == 0


def test_an_observed_wait_goes_in_the_observer_s_steps(oserved):
    rt = oserved.rts["engine-P-pp1"]
    rt.conn, rt.wait_observer = Tape([(2.0, {}), (4.0, {}), (10.0, {})]), Obs([2.0, 4.0])
    assert rt.next_event(10.0) == 10.0
    assert rt.conn.asked == [("NER", 2.0), ("NER", 4.0), ("NER", 10.0)]
    assert rt.wait_observer.seen == [(0.0, 10.0, True), (2.0, 10.0, True), (4.0, 10.0, True)]
    assert rt.wait_observer.back == [10.0] and rt.waits_held == 0


def test_an_arrival_at_or_before_a_step_returns_the_wait_there(oserved):
    rt = oserved.rts["engine-P-pp1"]
    rt.conn, rt.wait_observer = Tape([(2.0, {REQ: [(0, 2.0)]})]), Obs([2.0, 4.0])
    assert rt.next_event(10.0) == 2.0  # released at the step: the caller's wait is over
    rt.conn.grants.append((3.0, {REQ: [(1, 3.0)]}))
    assert rt.next_event(10.0) == 3.0  # granted short of the step at 4
    assert rt.wait_observer.back == [2.0, 3.0]


def test_an_observed_advance_goes_in_its_steps_and_takes_no_arrival_early(oserved):
    rt = oserved.rts["engine-P-pp1"]
    rt.conn, rt.wait_observer = Echo(), Obs([2.0, 4.0])
    rt.advance_to(10.0)
    assert rt.now == 10.0 and rt.conn.asked == [("TAR", 2.0), ("TAR", 4.0), ("TAR", 10.0)]
    assert [e for _, _, e in rt.wait_observer.seen] == [False] * 3 and rt.wait_observer.back == [10.0]


def test_a_held_wait_a_group_round_or_a_dp_member_calls_no_observer(oserved):
    rt = oserved.rts["engine-P-pp1"]
    rt.conn, rt.wait_observer = Echo(), Obs([2.0])
    rt.waits_held = 1
    assert rt.next_event(10.0) == 10.0
    rt.advance_to(12.0)
    rt.waits_held = 0
    rt.advance_to(13.0, 14.0)  # group rounds: never observed
    assert rt.wait_observer.seen == [] and rt.now == 14.0
    conn = Echo()
    conn.member = "dp0"
    member = Observed(rt.me, rt.table, conn)
    member.start_run()
    member.wait_observer = Obs([2.0])
    member.advance_to(10.0)
    assert member.wait_observer.seen == [] and member.now == 10.0


@pytest.mark.parametrize(
    "side, member, serve, switch, cls",
    [
        ("P", None, True, "1", "_NoticeClock"),
        ("P", None, True, "0", "_PublishedClock"),
        ("P", "dp0", True, "1", "_PublishedClock"),  # a DP group's member: never stepped
        ("P", None, False, "1", "_PublishedClock"),  # no stage serves its writes
        ("D", None, True, "1", "_PublishedClock"),
    ],
)
def test_the_engine_s_clock_is_stepped_only_under_the_switch(monkeypatch, side, member, serve, switch, cls):
    monkeypatch.setenv(connector.NOTICE_AT_DONE, switch)
    got = run._engine_clock(side, member, {run.KV_SERVE: serve} if serve else {})
    assert got is getattr(run, cls)
    assert issubclass(run._NoticeClock, run._PublishedClock)


# ---- connector.NoticeWalk ----


def test_without_the_observer_a_write_done_in_a_wait_notifies_at_the_next_poll(oserved):
    stage, rt = oserved.mid, oserved.rts["engine-P-pp1"]
    rt.conn = Tape([(30.0, {})])
    stage.served_forward(WINDOW)
    stage._serve_take(PAIR, "t", 0.5, 2)
    assert rt.next_event(30.0) == 30.0
    assert not _notices(rt)
    stage.served_forward(None)
    (notice,) = _notices(rt)
    assert notice[2] == pytest.approx(30.0 + L)


def test_a_write_done_inside_a_wait_sends_its_notice_at_its_end(oserved, monkeypatch):
    _only(monkeypatch, oserved.mid)
    stage, rt = oserved.mid, oserved.rts["engine-P-pp1"]
    stage.served_forward(WINDOW)
    stage._serve_take(PAIR, "t", 0.5, 2)
    rt.conn, rt.wait_observer = Tape([(END, {}), (30.0, {})]), connector.NoticeWalk()
    assert rt.next_event(30.0) == 30.0
    assert rt.conn.asked == [("NER", pytest.approx(END)), ("NER", 30.0)]
    (notice,) = _notices(rt)
    assert notice[2] == pytest.approx(END + L) and not stage._jobs


def test_an_advance_outside_a_charge_steps_a_gather_apart_and_notifies_at_the_end(oserved, monkeypatch):
    _only(monkeypatch, oserved.mid)
    stage, rt = oserved.mid, oserved.rts["engine-P-pp1"]
    stage.served_forward(WINDOW)
    stage._serve_take(PAIR, "t", 0.5, 2)
    rt.conn, rt.wait_observer = Echo(), connector.NoticeWalk()
    rt.advance_to(30.0)
    times = [t for _, t in rt.conn.asked]
    assert times[-1] == 30.0 and rt.now == 30.0
    assert all(b - a <= SERVE.gather_s + 1e-12 for a, b in zip([0.0, *times], times))
    # decided at the first step past its last call's ask, its end still ahead: sent then, at its end
    (notice,) = _notices(rt)
    assert notice[2] == pytest.approx(END + L) and not stage._jobs


def _post_from_decode(served, t):
    """Decode posts the write request of transfer ``t`` (2 blocks) at `t`; its
    frame into the middle stage, ``(channel, seq, arrival)``."""
    d, rd = served.d, served.rts["engine-D"]
    seq = SimpleNamespace(id="y", prompt_token_ids=[1, 2, 3])
    params = {"transfer_id": "t", "remote_pp_size": 3, "dp_rank": 0}
    seq.kv_transfer_params = params
    d._listening["t"] = [seq, 3, -math.inf]
    d._queued.append(("y", params, 1))
    rd.conn.grants.append((t, {}))
    rd.advance_to(t)
    d._post(t)
    (frame,) = [e for e in rd.send_log if e[0] == REQ]
    return frame


def test_a_write_request_arriving_in_a_wait_is_taken_there_and_served_to_its_end(oserved, monkeypatch):
    _only(monkeypatch, oserved.mid)
    stage, rt = oserved.mid, oserved.rts["engine-P-pp1"]
    stage.served_forward(WINDOW)
    ch, seq_no, arrival = _post_from_decode(oserved, 2.0)
    rt.conn, rt.wait_observer = Tape([(arrival, {ch: [(seq_no, arrival)]})]), connector.NoticeWalk()
    assert rt.next_event(30.0) == arrival  # e.g. a receive's wait: the arrival returns it
    assert len(stage._jobs) == 1  # taken where it arrived, as Mooncake's listener does
    q = DeviceQueue()
    q.add(*WINDOW)
    end = _alone(arrival, stage._transfer[stage._stage].bytes_moved(1), q)
    rt.conn.grants += [(end, {}), (30.0, {})]
    assert rt.next_event(30.0) == 30.0  # the receive waits on
    (notice,) = _notices(rt)
    assert notice[2] == pytest.approx(end + L)


@pytest.mark.parametrize("shared", ["0", "1"])
@pytest.mark.parametrize("after", [0.25, 3.0])
def test_the_launch_terms_count_a_write_once_taken_in_a_wait_or_still_released(oserved, monkeypatch, shared, after):
    """`pd_calls_peek`, what COMPASS_LAUNCH_PD_PEEK / HOST_LAUNCH_PA hand a
    forward: a write the walk took inside a wait shows its calls decided (all
    of them `after` 3 s, its last call asked; one of its two writes' at 0.25),
    one still released shows them as a peek decides them; the same calls, once."""
    monkeypatch.setenv("COMPASS_HOST_LAUNCH_PD", "1")  # the decided calls are logged
    monkeypatch.setenv("COMPASS_KV_SERVE_SHARE_NIC", shared)
    _only(monkeypatch, oserved.mid)
    stage, rt = oserved.mid, oserved.rts["engine-P-pp1"]
    stage.served_forward(WINDOW)
    ch, seq_no, arrival = _post_from_decode(oserved, 2.0)
    t_w = arrival + after
    rt.conn.grants.append((t_w, {ch: [(seq_no, arrival)]}))
    rt.advance_to(t_w)  # released, not taken
    pending = sorted(stage.pd_calls_peek(t_w))
    assert pending and not stage._jobs and any(stage._peeked.values())
    connector.NoticeWalk().wait_returned(rt)  # a wait's step takes it
    assert not any(stage._peeked.values()) and stage._calls
    assert len(stage._jobs) == (1 if after < 0.5 else 0)  # its second write asks at 0.5
    taken = sorted(stage.pd_calls_peek(t_w))
    assert len(taken) == len(pending)
    assert [x for c in taken for x in c] == pytest.approx([x for c in pending for x in c])
    for l0 in (t_w, t_w + 1.0, t_w + 2.5):  # the count a launch at l0 reads
        assert sum(1 for s, e in taken if s <= l0 < e) == sum(1 for s, e in pending if s <= l0 < e)


def _fresh(stage, until):
    """`_next_done` without its memo: decide copies to `until`."""
    from atom.compass.kv.transfer import settle_shared, share_nic

    twins = [connector._clone(job) for job, *_ in stage._jobs]
    if share_nic():
        settle_shared(twins, until, stage._queue, list(stage._ended), stage._gets_extra())
    ends = [t.advance(until, stage._queue) for t in twins]
    return min((e for e in ends if e is not None and e <= until), default=None)


@pytest.mark.parametrize("shared", ["0", "1"])
def test_the_ends_decided_ahead_are_a_fresh_decision_s(oserved, monkeypatch, shared):
    monkeypatch.setenv("COMPASS_KV_SERVE_SHARE_NIC", shared)
    _only(monkeypatch, oserved.mid)
    stage = oserved.mid
    untils = (1.0, 10.0, 22.0, 25.1, 26.0, 30.0, 45.0, 80.0, 200.0)

    def same():
        for u in untils:
            got, want = stage._next_done(u), _fresh(stage, u)
            assert (got is None and want is None) or got == pytest.approx(want), u

    stage.served_forward(WINDOW)
    stage._serve_take(PAIR, "t", 0.5, 2)
    same()
    stage._serve_settle(21.0)  # some calls decided on the stage meanwhile
    same()
    stage.served_forward((30.0, 31.0, 30.0, 60.0))  # a later forward queued
    same()
    stage._serve_take(PAIR, "u", 24.0, 3)  # a second write shares the NIC
    same()
    stage._serve_settle(26.0)
    same()


def test_the_charge_walk_holds_the_observer(oserved, monkeypatch):
    """`run._walk_charges`: the charge of a forward is the walk's own; the
    clock's `advance_group` under it calls no observer, the next wait does."""
    rt = oserved.rts["engine-P-pp1"]
    rt.conn, rt.wait_observer = Echo(), Obs([1.5])
    monkeypatch.setattr(clock, "charge", clock.charge)  # put back after the test
    monkeypatch.setattr(clock, "_installed", rt)
    monkeypatch.setattr(connector, "serving_here", lambda: False)
    run._walk_charges()
    reply = SimpleNamespace(predicted_s=1.0)
    assert clock.charge(reply) is reply
    assert rt.now == 1.0 and rt.wait_observer.seen == [] and rt.waits_held == 0
    rt.advance_to(2.0)
    assert rt.wait_observer.seen == [(1.0, 2.0, False), (1.5, 2.0, False)] and rt.now == 2.0


def test_a_process_with_no_serving_stage_is_not_stepped(monkeypatch):
    import weakref

    monkeypatch.setattr(connector, "_SERVING", weakref.WeakSet())
    rt = SimpleNamespace(now=0.0, member=None)
    walk = connector.NoticeWalk()
    assert walk.wait_stop(rt, 30.0, True) is None and walk.wait_stop(rt, 30.0, False) is None
    walk.wait_returned(rt)
