# SPDX-License-Identifier: MIT
"""A serving stage's next stop under KV_NOTICE_AT_DONE on the KV_CALL_NIC_PS
fluid (#5813, ported from #5841 onto the second landing): the projected end is
kept across the stage's own passes while nothing the projection read changed
(`transfer.Projection`), and every stop is the one projecting again at each
change of the stage's state gave."""

import dataclasses
import functools
import math
import random
from types import SimpleNamespace

import pytest
from test_kv_call_nic_ps import ENVS, FLAT, ONE, PS, job, stage

from atom.compass.kv import connector, transfer
from atom.compass.kv.transfer import NicPS, Projection, Wire, first_done, settle_ps

INF = math.inf


@pytest.fixture
def clean(monkeypatch):
    for env in ENVS + (connector.STOP_CHECK,):
        monkeypatch.delenv(env, raising=False)
    return monkeypatch


def stopping(cap=16, ps=PS, check=False):
    """A stage under NOTICE_AT_DONE, as the connector's `__init__` leaves one."""
    cls, st = stage(cap, ps=ps)
    st._rt.now = 0.0
    st._notice, st._stop_at, st._stop_of, st._stops = True, None, None, [0, 0]
    st._stop_proj, st._stop_new, st._stop_check = None, INF, check
    st._tasks = None  # the class's default (COMPASS_KV_WRITE_TASKS unset), which the fake Stage lacks
    for name in ("_next_stop", "_at_stop"):
        setattr(st, name, functools.partial(getattr(cls, name), st))
    return cls, st


class Reprojected:
    """The stop as the stage gave it when every change of its state projected it again."""

    def __init__(self, cls):
        self.cls, self.at, self.of, self.made = cls, None, None, 0

    def __call__(self, st):
        now, state = st._rt.now, self.cls._state(st)
        if self.at is None or self.at <= now or state != self.of:
            jobs = [job for job, *_ in st._jobs if job.done is None]
            self.made += bool(jobs)
            self.at = (
                transfer.first_done(
                    jobs,
                    now,
                    st._call_law,
                    st._call_gap,
                    st._call_nic,
                    st._wire,
                    st._wspans,
                    st._pool_cap,
                    writes=bool(st._pool_waiting),
                    ps=st._nic,
                )
                if jobs
                else INF
            )
            self.of = state
        return self.at


def drive(
    monkeypatch,
    seed,
    steps=160,
    requests=0.3,
    forwards=0.3,
    device=1.5,
    windows=0.1,
    cap=16,
    ps=PS,
):
    """A stage run as its LP runs it: stopped where `_next_stop` says, write requests taken at their arrival,
    forwards priced (that share of the steps, each running up to `device` s), Store windows joining its fluid,
    TAR rounds' stops between; each stop checked against `Reprojected`. Returns the projections the stage made
    and those `Reprojected` made."""
    rng = random.Random(seed)
    cls, st = stopping(cap, ps)
    monkeypatch.setattr(connector, "_SERVING", [st])
    made, real = [], transfer.first_done
    monkeypatch.setattr(
        connector, "first_done", lambda *a, **k: made.append(1) or real(*a, **k)
    )
    old = Reprojected(cls)
    t, d1, tid = 0.0, 0.0, 0
    for _ in range(steps):
        stop = st._next_stop()
        assert stop == old(st)
        nxt = t + rng.choice((0.02, 0.1, 0.25, 0.6))
        if stop < nxt:  # the LP stops there
            t = st._rt.now = stop
            st._at_stop(t)
            continue
        t = st._rt.now = nxt
        r = rng.random()
        if r < requests:  # a write request arrives and is taken
            tid += 1
            cls._serve_take(st, "A", tid, t, rng.choice((8, 16, 32, 48)))
        elif (
            r < requests + forwards
        ):  # a forward's price: it joins the timeline, the stage decides to now
            d0 = max(t, d1)
            d1 = d0 + rng.uniform(0.05, device)
            cls.serial_priced(
                st,
                SimpleNamespace(
                    device_window=(t, t + 0.01, d0, d1), predicted_s=0.0, out_s=0.0
                ),
            )
        elif r < requests + forwards + windows:  # a Store window joins the fluid
            s = t + rng.uniform(-0.2, 0.5)
            connector.add_store_windows(
                [(rng.choice(("get", "put")), s, s + rng.uniform(0.05, 0.8))]
            )
        else:  # a TAR round's stop
            st._at_stop(t)
    return len(made), old.made


SETUPS = {
    "fluid": {},
    "token": {"ps": dataclasses.replace(PS, call_ps_issue_hold_s=0.05)},
    # serial slots asked inside a long device run are ready together at its end, then take the token in turn
    "tied": {
        "ps": dataclasses.replace(PS, call_ps_issue_hold_s=0.05),
        "requests": 0.1,
        "forwards": 0.03,
        "device": 8.0,
        "windows": 0.0,
        "steps": 300,
    },
    "full pool": {"cap": 8},
}


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("setup", SETUPS, ids=list(SETUPS))
def test_every_stop_is_the_reprojected_one_with_no_more_projections(clean, setup, seed):
    made, reprojected = drive(clean, seed, **SETUPS[setup])
    assert made <= reprojected


def test_some_stops_are_kept_across_a_change_of_state(clean):
    made = reprojected = 0
    for seed in range(4):
        m, r = drive(clean, seed)
        made, reprojected = made + m, reprojected + r
    assert made < reprojected


def test_a_projection_holds_while_the_clock_is_before_its_end_and_nothing_it_read_changed():
    p = Projection(at=5.0, until=3.0, read=1.0, writes=False)
    assert p.holds(2.0, INF, False) and p.holds(
        2.0, 1.5, False
    )  # no forward, or one launched after its last read
    assert not p.holds(
        3.0, INF, False
    )  # the end that set it, or a tied call a pass orders otherwise
    assert not p.holds(
        2.0, 1.0, False
    )  # a forward launched by an ask whose wait it read
    assert not p.holds(
        2.0, -INF, False
    )  # a write request started, a Store window joined, a launch run moved on
    assert not p.holds(
        2.0, INF, True
    )  # write requests now wait for the pool: it projected a transfer's end
    assert not Projection(at=2.0, until=3.0, read=-INF, writes=False).holds(
        2.0, INF, False
    )  # passed


def test_first_done_on_the_fluid_says_what_it_read():
    def launched(
        e,
    ):  # the device busy from 2 s to 5 s: a serial slot asked then waits until 5
        return 5.0 if 2.0 <= e < 5.0 else e

    b, a = job(ONE, 0.2, 6, [0], launched=launched), job(
        ONE, 0.0, 8, [6], launched=launched
    )
    nic, spans, seen = (
        NicPS(dataclasses.replace(PS, call_ps_issue_hold_s=0.05)),
        Wire(),
        [],
    )
    at = first_done(
        [b, a], 0.0, FLAT, True, False, Wire(), spans, 16, ps=nic, seen=seen
    )
    assert (
        len(seen) == 1
        and seen[0].at == at
        and seen[0].until <= at
        and seen[0].writes is False
    )
    assert seen[0].read >= 0.2  # b's serial ask at its arrival at the least
    # a pass returns no projection
    assert settle_ps([b, a], 1.0, False, FLAT, True, nic, spans, 16) is None
    # off the fluid: as before, no projection, so every change of state projects again
    off: list = []
    first_done([b, a], 0.0, FLAT, True, False, Wire(), spans, 16, seen=off)
    assert off == []


def test_a_launch_run_s_change_has_the_next_change_of_state_project_again(clean):
    for reread in (False, True):
        cls, st = stopping()
        clean.setattr(connector, "_SERVING", [st])
        made, real = [], transfer.first_done
        clean.setattr(
            connector, "first_done", lambda *a, **k: made.append(1) or real(*a, **k)
        )
        # four writes; their serial asks at 0 read the device then
        cls._serve_take(st, "A", 1, 0.0, 64)
        stop = st._next_stop()
        assert st._stop_proj is not None and st._stop_new == INF and made == [1]
        if reread:
            # `contention`'s launches, the timeline's kernel-launch end or amended window
            connector._stop_reread(st)
            assert st._stop_new == -INF
        # a forward launched after every ask the projection read: a change of state
        st._rt.now = 0.01
        reply = SimpleNamespace(
            device_window=(0.01, 0.02, 0.01, 0.02), predicted_s=0.0, out_s=0.0
        )
        cls.serial_priced(st, reply)
        assert st._next_stop() == stop
        # projected again only after the reread
        assert made == ([1, 1] if reread else [1])
        assert st._stop_new == (INF if reread else 0.01)


def test_stop_check_projects_a_kept_stop_again_and_refuses_another(clean):
    for check in (False, True):
        cls, st = stopping(check=check)
        clean.setattr(connector, "_SERVING", [st])
        cls._serve_take(st, "A", 1, 0.0, 64)
        stop = st._next_stop()
        # a projection that claims to hold, and another stop kept
        st._stop_proj = SimpleNamespace(holds=lambda *a: True)
        st._stop_at, st._stop_of = stop + 1.0, ("another state",)
        if check:
            with pytest.raises(RuntimeError, match=connector.STOP_CHECK):
                st._next_stop()
        else:
            assert st._next_stop() == stop + 1.0  # kept, unchecked
