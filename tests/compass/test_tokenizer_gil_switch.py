# SPDX-License-Identifier: MIT
"""COMPASS_TOKENIZER_GIL_SWITCH=1: the station lock's forced switch (`Station.hold`), item 49 (#3720)."""

import math
import sys
from types import SimpleNamespace

import pytest

from atom.utils.compass_loop import (
    GIL_SWITCH_ENV,
    INTAKE_ORDER_ENV,
    CompassEventLoop,
    SimExecutor,
    Station,
)


@pytest.fixture(autouse=True)
def _interval(monkeypatch):
    monkeypatch.setattr(sys, "getswitchinterval", lambda: 0.005)


def _station(switch=True, preempt=True, locked=0.1):
    """A width-1 station whose one job holds the lock for `locked` s from 0."""
    st = Station(1, gil=True, switch=switch)
    moved = []
    st.moved = lambda k, end: moved.append((k, end))
    k = st.enqueue(0.0)
    st.charge(k, locked, gil=True, preempt=preempt)
    st.finish(k)
    return st, moved


def test_a_loop_waiting_past_the_interval_behind_a_preemptible_job_takes_the_lock():
    st, moved = _station()
    assert st.completion(0) == pytest.approx(0.1)
    end = st.hold(0.010, 0.002)
    # Forced at 0.010 + 5 ms; the job's section is split and ends 2 ms later.
    assert end == pytest.approx(0.017)
    assert st.forced
    assert moved == [(0, pytest.approx(0.102))]
    assert st.completion(0) == pytest.approx(0.102)
    assert st.held_at(0.016) and st.held_at(0.05)


def test_a_loop_waits_behind_a_job_it_cannot_preempt():
    st, moved = _station(preempt=False)
    assert st.hold(0.010, 0.002) == pytest.approx(0.102)
    assert not st.forced
    assert moved == []
    assert st.completion(0) == pytest.approx(0.1)


def test_without_the_switch_a_loop_waits_for_a_gap_as_before():
    st, moved = _station(switch=False)
    assert not st.switch
    assert st.hold(0.010, 0.002) == pytest.approx(0.102)
    assert moved == []


def test_a_gap_within_the_interval_is_taken_without_a_switch():
    st, moved = _station(locked=0.012)
    assert st.hold(0.010, 0.001) == pytest.approx(0.013)
    assert not st.forced
    assert moved == []


def test_later_job_sections_move_back_as_the_one_lock_needs():
    st = Station(1, gil=True, switch=True)
    moved = []
    st.moved = lambda k, end: moved.append((k, end))
    for locked in (0.05, 0.03):
        k = st.enqueue(0.0)
        st.charge(k, locked, gil=True, preempt=True)
        st.finish(k)
    assert [st.completion(k) for k in (0, 1)] == pytest.approx([0.05, 0.08])
    assert st.hold(0.0, 0.004) == pytest.approx(0.009)
    assert moved == [(0, pytest.approx(0.054)), (1, pytest.approx(0.084))]


def test_the_switch_is_off_unless_set(monkeypatch):
    from atom.utils.compass_loop import GIL_ENV

    monkeypatch.setenv(GIL_ENV, "1")
    monkeypatch.delenv(GIL_SWITCH_ENV, raising=False)
    ex = SimExecutor(SimpleNamespace(time=lambda: 0.0))
    ex.start_run()
    assert ex.station.gil and not ex.station.switch
    monkeypatch.setenv(GIL_SWITCH_ENV, "1")
    ex2 = SimExecutor(SimpleNamespace(time=lambda: 0.0))
    ex2.start_run()
    assert ex2.station.switch and ex2.station.moved == ex2._moved
    ex.shutdown(wait=False)
    ex2.shutdown(wait=False)


def test_a_moved_job_completion_is_rescheduled():
    calls = []

    class Loop:
        def call_at(self, when, cb):
            h = SimpleNamespace(when=when, cb=cb, cancelled=lambda: False)
            h.cancel = lambda: calls.append(("cancel", when))
            calls.append(("at", when))
            return h

    ex = SimExecutor.__new__(SimExecutor)
    ex.loop = Loop()
    ex.timers = {}
    done = object()
    ex.timers[3] = (ex.loop.call_at(0.1, done), done)
    ex._moved(3, 0.102)
    assert calls == [("at", 0.1), ("cancel", 0.1), ("at", 0.102)]
    assert ex.timers[3][1] is done


def test_readdone_takes_the_first_sent_after_a_forced_switch(monkeypatch):
    import heapq

    monkeypatch.setenv(INTAKE_ORDER_ENV, "lock_readdone")
    station = Station(1, gil=True)
    turns = [((1.0, 0.3, 0, "c"), "a"), ((2.0, 0.1, 1, "c"), "b"), ((math.inf, 0.0, 3, "c"), "cancel")]
    heapq.heapify(turns)
    fake = SimpleNamespace(
        executor=SimpleNamespace(station=station), turns=turns, time=lambda: 5.0,
        starved=True, starved_s=0.005, forced=True,
    )
    assert CompassEventLoop.next_turn(fake)[1] == "b"
    fake.forced = False
    assert CompassEventLoop.next_turn(fake)[1] == "a"


def test_a_moved_step_jobs_turn_is_rescheduled():
    # COMPASS_HTTP_INTAKE_UVLOOP_STEPS (c6's F10) completes a step job by a turn (`_step_then`), not by its bare result:
    # under the switch that is the callable kept, so `_moved` reschedules the step turn (#3720 item 56).
    import queue
    from functools import partial

    calls = []

    class Loop:
        uv_step_s, uv_bytes_d = (0.0, 1e-3), None

        def call_at(self, when, cb, *args):
            h = SimpleNamespace(when=when, cb=cb, args=args, cancelled=lambda: False)
            h.cancel = lambda: calls.append(("cancel", when))
            calls.append(("at", when, cb, args))
            return h

    ex = SimExecutor.__new__(SimExecutor)
    ex.loop, ex.timers, ex.settle, ex.done = Loop(), {}, {}, queue.SimpleQueue()
    ex.kinds, ex.body_bytes = {5: "do_preprocess"}, {}
    ex.station = SimpleNamespace(finish=lambda k: [k], completion=lambda j: 0.2, switch=True, unresolved=lambda: False, diag_s=1.0)
    settle = object()
    ex.done.put((5, settle))
    ex.place()
    handle, cb = ex.timers[5]
    assert calls[0] == ("at", 0.2, ex._step_then, (5, 1e-3, settle))
    assert isinstance(cb, partial) and cb.func == ex._step_then and cb.args == (5, 1e-3, settle)
    ex._moved(5, 0.25)
    assert calls[1] == ("cancel", 0.2) and calls[2][:2] == ("at", 0.25) and calls[2][2] is cb

