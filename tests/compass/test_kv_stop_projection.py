# SPDX-License-Identifier: MIT
"""A serving stage's next stop under KV_NOTICE_AT_DONE on the KV_CALL_NIC_PS
fluid (#5813): the projected end is kept across the stage's own passes while
nothing the projection read changed (`transfer.Projection`), and every stop is
the one projecting again at each change of the stage's state gave."""

import dataclasses
import math
import random
from types import SimpleNamespace

import pytest
from test_m31_kv_serve import BASE, ENVS, FLAT, LAW, ONE, PS, SERVE, doc, job, stage

from compass.engines.atom.kv import connector, transfer
from compass.engines.atom.kv.helper_host import HelperHost
from compass.engines.atom.kv.transfer import (
    NicPS,
    Projection,
    Wire,
    first_done,
    settle_ps,
)

INF = math.inf


@pytest.fixture
def clean(monkeypatch):
    for env in ENVS:
        monkeypatch.delenv(env, raising=False)
    return monkeypatch


class Reprojected:
    """The stop as the stage gave it when every change of its state projected it again."""

    def __init__(self, cls):
        self.cls, self.at, self.of, self.made = cls, None, None, 0

    def __call__(self, st):
        now, state = st._rt.now, self.cls._state(st)
        if self.at is None or self.at <= now or state != self.of:
            jobs = [job for job, *_ in st._jobs if job.done is None]
            self.made += bool(jobs)
            self.at = transfer.first_done(jobs, now, st._call_law, st._call_gap, st._wspans, st._pool_cap,
                                          writes=bool(st._pool_waiting), ps=st._nic) if jobs else INF
            self.of = state
        return self.at


def drive(monkeypatch, seed, steps=160, requests=0.3, forwards=0.3, device=1.5, windows=0.1, **kw):
    """A stage run as its LP runs it: stopped where `_next_stop` says, write requests taken at their arrival,
    forwards priced (that share of the steps, each running up to `device` s), Store windows joining its fluid,
    TAR rounds' stops between; each stop checked against `Reprojected`. Returns the projections the stage made
    and those `Reprojected` made."""
    rng = random.Random(seed)
    cls, st = stage(law=LAW, now=0.0, **kw)
    st._notice, st._stop_proj, st._stop_new = True, None, INF  # as the connector's `__init__` leaves a stopping stage
    monkeypatch.setattr(connector, "_SERVING", [st])
    made, first_done = [], transfer.first_done
    monkeypatch.setattr(connector, "first_done", lambda *a, **k: made.append(1) or first_done(*a, **k))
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
            st._pending.append((rng.choice("AB"), (tid, rng.choice((8, 16, 32, 48)), t, 0)))
            st._at_stop(t)
        elif r < requests + forwards:  # a forward's price: it joins the timeline, the stage decides to now
            d0 = max(t, d1)
            d1 = d0 + rng.uniform(0.05, device)
            cls.serial_priced(st, SimpleNamespace(device_window=(t, t + 0.01, d0, d1), predicted_s=0.0, out_s=0.0))
        elif r < requests + forwards + windows:  # a Store window joins the fluid
            s = t + rng.uniform(-0.2, 0.5)
            connector.add_store_windows([(rng.choice(("get", "put")), s, s + rng.uniform(0.05, 0.8))])
        else:  # a TAR round's stop
            st._at_stop(t)
    return len(made), old.made


SETUPS = {
    "fluid": {"ps": PS},
    "token": {"ps": dataclasses.replace(PS, call_ps_issue_hold_s=0.05)},
    "staggered": {"ps": PS, "serve": dataclasses.replace(SERVE, stagger_s=0.3)},
    "helper host": {"ps": PS, "hh": HelperHost(doc(head=0.3, a=0.2, b=0.05, g1=0.02), BASE)},
    # a first slot asked later than its request's start, its head by the writes in service then
    "staggered helper host": {"ps": PS, "serve": dataclasses.replace(SERVE, stagger_s=0.3), "hh": HelperHost(
        doc(a=0.2, b=0.05, g1=0.02, head_excess_s={s: [0.0, 0.1, 0.3, 0.6, 1.0, 1.5] for s in ("1", "2-8", "9+")}),
        BASE)},
    # serial slots asked inside a long device run are ready together at its end, then take the token in turn
    "tied": {"ps": dataclasses.replace(PS, call_ps_issue_hold_s=0.05), "requests": 0.1, "forwards": 0.03, "device": 8.0,
             "windows": 0.0, "steps": 300},
    "full pool": {"ps": PS, "cap": 8},
}


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("setup", SETUPS, ids=list(SETUPS))
def test_every_stop_is_the_reprojected_one_with_fewer_projections(clean, setup, seed):
    made, reprojected = drive(clean, seed, **SETUPS[setup])
    assert made < reprojected


def test_a_projection_holds_while_the_clock_is_before_its_end_and_nothing_it_read_changed():
    p = Projection(at=5.0, until=3.0, read=1.0, writes=False)
    assert p.holds(2.0, INF, False) and p.holds(2.0, 1.5, False)  # no forward, or one launched after its last read
    assert not p.holds(3.0, INF, False)  # the end that set it, or a tied call a pass orders otherwise
    assert not p.holds(2.0, 1.0, False)  # a forward launched by an ask whose wait it read
    assert not p.holds(2.0, -INF, False)  # a write request started or ended, or a Store window joined
    assert not p.holds(2.0, INF, True)  # write requests now wait for the pool: it projected a transfer's end
    assert not Projection(at=2.0, until=3.0, read=-INF, writes=False).holds(2.0, INF, False)  # passed


def test_a_projection_ends_where_a_pass_would_order_its_tied_calls_otherwise():
    def launched(e):  # the device busy from 2 s to 5 s: a serial slot asked then waits until 5
        return 5.0 if 2.0 <= e < 5.0 else e

    # b (worker 0, first) and a (worker 6) each end a first call of 4 B and ask the next inside the run, a first
    b, a = job(ONE, 0.2, 6, [0], launched=launched), job(ONE, 0.0, 8, [6], launched=launched)
    nic, spans, seen = NicPS(dataclasses.replace(PS, call_ps_issue_hold_s=0.05)), Wire(), []
    at = first_done([b, a], 0.0, FLAT, True, spans, 16, ps=nic, seen=seen)
    end_b = 0.8 + 3.3 / 3 + 0.7 / 4  # its first call's bytes from 0.8: a beside it until a ends at 1.9, then alone
    assert seen[0].until == pytest.approx(end_b) and seen[0].until < at  # its ready, pushed after a's
    settle_ps([b, a], 3.0, False, FLAT, True, nic, spans, 16)  # both wait at 5: a later pass takes b first
    assert not seen[0].holds(3.0, INF, False)
    assert first_done([b, a], 3.0, FLAT, True, spans, 16, ps=nic) != at  # b's 2 B post first: another end


def test_a_forward_launched_after_the_waits_it_read_keeps_the_stop_and_a_store_window_projects_again(clean):
    cls, st = stage(law=LAW, ps=PS, now=0.0, msgs=[("A", (1, 64, 0.0, 0))])
    st._notice, st._stop_proj, st._stop_new = True, None, INF
    clean.setattr(connector, "_SERVING", [st])
    st._at_stop(0.0)  # four writes on workers 0-3, worker 0's slots waiting the queue: four calls each
    stop = st._next_stop()
    read = st._stop_proj.read
    assert 0.0 < read < stop < INF
    late = read + 0.01
    st._rt.now = late
    cls.serial_priced(st, SimpleNamespace(device_window=(late, late + 0.01, late, late + 9.0), predicted_s=0.0,
                                          out_s=0.0))
    assert st._next_stop() == stop and st._stop_new == late  # kept: no ask it read waits behind it
    st._rt.now = late + 0.01
    connector.add_store_windows([("get", late, late + 0.5)])
    assert st._next_stop() > stop and st._stop_new == INF  # projected again: the window slows the fluid
