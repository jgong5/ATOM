# SPDX-License-Identifier: MIT
"""``COMPASS_KV_NOTICE_AT_DONE=1`` (item 46, #3720; `connector.notice_stops`):
a serving prefill stage's write-done notice leaves at the write's end, as
Mooncake's producer sends it from its transfer worker right after the RDMA
(``mooncake_connector.py``: ``_notify_transfer_result`` once
``_execute_block_transfer`` returns), not at the stage's next poll after the
end. The charge of a forward is walked to each write's decided end and at most
``serve_gather_s`` apart. Unset, nothing changes.
"""

import math
from types import SimpleNamespace

import pytest
from test_kv_remote_prefill import L
from test_kv_stage_serve import SERVE, served  # noqa: F401  (the fixture)

from atom.compass.kv import connector
from atom.compass.kv.transfer import DeviceQueue, StageServe
from atom.utils import clock

PAIR = ("engine-D", 0)
WINDOW = (0.0, 1.0, 0.0, 20.0)


class Walk:
    """`rt` for `notice_stops`: each advance gets its grant, releasing the
    frames scheduled by then (``(channel, seq, arrival)``)."""

    def __init__(self, rt, frames=()):
        self.rt, self.frames, self.stops, self.sent = rt, list(frames), [], []

    @property
    def now(self):
        return self.rt.now

    def advance_to(self, t):
        due = [f for f in self.frames if f[2] <= t]
        self.frames = [f for f in self.frames if f[2] > t]
        released = {}
        for ch, seq, a in due:
            released.setdefault(ch, []).append((seq, a))
        self.stops.append(t)
        self.sent += self.rt.send_log  # a clock call reports, then forgets, the sends before it
        self.rt.conn.grants.append((t, released))
        self.rt.advance_to(t)

    def notices(self):
        return [e for e in self.sent + self.rt.send_log if ":kv_write_done" in e[0]]


def _only(monkeypatch, *stages):
    """This process's serving stages: the fixture's own (earlier tests' halves
    may linger in the weak set until collected)."""
    import weakref

    monkeypatch.setattr(connector, "_SERVING", weakref.WeakSet(stages))


def _notices(rt):
    return [e for e in rt.send_log if ":kv_write_done" in e[0]]


def _alone(a, nbytes, queue):
    job = StageServe(SERVE, a, nbytes)
    return job.advance(math.inf, queue)


def test_the_switch_reads_the_environment(monkeypatch):
    monkeypatch.delenv(connector.NOTICE_AT_DONE, raising=False)
    assert not connector.notice_at_done()
    monkeypatch.setenv(connector.NOTICE_AT_DONE, "1")
    assert connector.notice_at_done()
    monkeypatch.setenv(connector.NOTICE_AT_DONE, "0")
    assert not connector.notice_at_done()


def test_without_a_walk_the_notice_waits_for_the_poll_after_the_charge(served):  # noqa: F811
    """The base behaviour the switch changes: decided at the forward's return
    (30), the write's end (25.1) is past; the notice is stamped at the poll."""
    stage, rt = served.mid, served.rts["engine-P-pp1"]
    stage.served_forward(WINDOW)
    stage._serve_take(PAIR, "t", 0.5, 2)
    rt.conn.grants.append((30.0, {}))
    rt.advance_to(30.0)
    stage.served_forward(None)
    (notice,) = _notices(rt)
    assert notice[2] == pytest.approx(30.0 + L)


def test_a_write_done_inside_a_charge_sends_its_notice_at_its_end(served, monkeypatch):  # noqa: F811
    _only(monkeypatch, served.mid)
    stage, rt = served.mid, served.rts["engine-P-pp1"]
    stage.served_forward(WINDOW)
    stage._serve_take(PAIR, "t", 0.5, 2)
    walk = Walk(rt)
    stops = connector.notice_stops(walk, 30.0)
    end = 1.0 + 19.0 + (1.0 + 2.0) + 0.1 + 2.0  # as test_kv_stage_serve's middle stage
    (notice,) = walk.notices()
    assert notice[2] == pytest.approx(end + L)
    # decided at the first stop past its last call's ask, its end still ahead: sent ahead, at its end
    assert stops == len(walk.stops) and min(walk.stops) < end
    assert all(b - a <= SERVE.gather_s + 1e-12 for a, b in zip([0.0, *walk.stops], walk.stops))
    assert walk.stops[-1] < 30.0 and not stage._jobs


def test_the_forward_charged_is_queued_at_its_start_and_once(served, monkeypatch):  # noqa: F811
    _only(monkeypatch, served.mid)
    stage, rt = served.mid, served.rts["engine-P-pp1"]
    stage._serve_take(PAIR, "t", 0.5, 2)
    walk = Walk(rt)
    connector.notice_stops(walk, 30.0, WINDOW)
    (notice,) = walk.notices()
    assert notice[2] == pytest.approx(1.0 + 19.0 + (1.0 + 2.0) + 0.1 + 2.0 + L)
    stage.served_forward(WINDOW)  # its return
    assert len(stage._queue._windows) == 1
    stage.served_forward((40.0, 41.0, 40.0, 45.0))  # the next forward queues
    assert len(stage._queue._windows) == 2


def test_the_last_stage_queues_no_forward(served, monkeypatch):  # noqa: F811
    _only(monkeypatch, served.last)
    stage, rt = served.last, served.rts["engine-P-pp2"]
    stage._serve_take(PAIR, "t", 0.5, 2)
    walk = Walk(rt)
    connector.notice_stops(walk, 30.0, WINDOW)
    assert not stage._queue._windows
    (notice,) = walk.notices()
    assert notice[2] == pytest.approx(1.0 + (1.0 + 2.0) + 0.1 + 2.0 + L)  # write 1 asked at 1.0 (stagger)


def test_a_write_request_arriving_inside_the_charge_is_served_to_its_end(served, monkeypatch):  # noqa: F811
    _only(monkeypatch, served.mid)
    """Decode posts at 2 (arriving 2 + L) while the stage is inside a forward's
    charge to 30: the stage takes it at a stop within a gather of its arrival
    and notifies at the write's end, timed from its arrival."""
    d, rd = served.d, served.rts["engine-D"]
    stage, rt = served.mid, served.rts["engine-P-pp1"]
    seq = SimpleNamespace(id="y", prompt_token_ids=[1, 2, 3])
    params = {"transfer_id": "t", "remote_pp_size": 3, "dp_rank": 0}
    seq.kv_transfer_params = params
    d._listening["t"] = [seq, 3, -math.inf]
    d._queued.append(("y", params, 1))
    rd.conn.grants.append((2.0, {}))
    rd.advance_to(2.0)
    d._post(2.0)
    frames = [e for e in rd.send_log if e[0] == "engine-D->engine-P-pp1:kv_write_req"]
    (ch, seq_no, arrival), = frames
    walk = Walk(rt, [(ch, seq_no, arrival)])
    connector.notice_stops(walk, 30.0, WINDOW)
    q = DeviceQueue()
    q.add(*WINDOW)
    nbytes = stage._transfer[stage._stage].bytes_moved(1)
    end = _alone(arrival, nbytes, q)
    assert arrival < end < 30.0
    (notice,) = walk.notices()
    assert notice[2] == pytest.approx(end + L)


def test_no_serving_stage_no_stop(monkeypatch):
    import weakref

    class Rt:
        now = 0.0

        def advance_to(self, t):
            raise AssertionError("no stop expected")

    monkeypatch.setattr(connector, "_SERVING", weakref.WeakSet())
    assert not connector.serving_here()
    assert connector.notice_stops(Rt(), 30.0, WINDOW) == 0


def test_the_run_s_walk_charges_as_before_without_a_stop(monkeypatch):
    """`atom.compass.run._walk_charges`: a reply with no stop to make, or in a
    process with no serving stage, is charged by the clock's own `charge`."""
    from atom.compass import run

    seen = []
    monkeypatch.setattr(clock, "charge", lambda reply: seen.append(reply) or reply)
    run._walk_charges()
    assert getattr(clock.charge, "compass_walked", False)
    reply = SimpleNamespace(predicted_s=1.0)
    monkeypatch.setattr(clock, "_installed", None)
    assert clock.charge(reply) is reply and seen == [reply]  # no clock: as before
    monkeypatch.setattr(connector, "serving_here", lambda: False)
    rt = SimpleNamespace(in_run=True, now=0.0, member=None)
    monkeypatch.setattr(clock, "installed", lambda: rt)
    assert clock.charge(reply) is reply and seen == [reply, reply]  # no serving stage


def test_a_write_s_end_is_decided_ahead_on_copies(served, monkeypatch):  # noqa: F811
    """`_next_done`: the earliest end by `until`, as a settle there decides it,
    with nothing decided on the stage itself."""
    _only(monkeypatch, served.mid)
    stage = served.mid
    stage.served_forward(WINDOW)
    stage._serve_take(PAIR, "t", 0.5, 2)
    end = 1.0 + 19.0 + (1.0 + 2.0) + 0.1 + 2.0
    assert stage._next_done(30.0) == pytest.approx(end)
    assert stage._next_done(10.0) is None
    job = stage._jobs[0][0]
    assert job.done is None and job.next_ask() <= 1.0  # untouched
