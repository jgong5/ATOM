# SPDX-License-Identifier: MIT
"""A later stage's note under STORE_GET_NIC and KV_NOTICE_AT_DONE (#6211): a note
at the last projected one's time tells that one's calls less those the stage
ended since while what its projection read holds (`transfer.Projection.holds`),
and every note tells what projecting the stage's calls again would."""

import math
import random
from types import SimpleNamespace

import pytest
from test_kv_stop_projection import SETUPS
from test_m31_kv_serve import ENVS, FLAT, LAW, ONE, PS, stage

from compass.engines.atom.kv import connector, transfer
from compass.engines.atom.kv.transfer import Wire

INF = math.inf
AHEAD = connector.PD_CALLS_AHEAD_S


@pytest.fixture
def clean(monkeypatch):
    for env in ENVS:
        monkeypatch.delenv(env, raising=False)
    return monkeypatch


def noting(monkeypatch, **kw):
    """A serving stage as the connector's `__init__` leaves one under both
    switches, its notes' projections counted."""
    cls, st = stage(**kw)
    st._notice, st._stop_proj, st._stop_new = True, None, INF
    st._nic.done, st._nic.done_new = Wire(), []
    monkeypatch.setattr(connector, "_SERVING", [st])
    made, project = [], transfer.project_ps

    def counted(*a, **k):
        made.append(1)
        return project(*a, **k)

    monkeypatch.setattr(connector, "project_ps", counted)
    return cls, st, made


def reprojected(st, t):
    """What `pd_note` at `t` told before notes were kept: the stage's calls
    projected again."""
    jobs = [job for job, *_ in st._jobs if job.done is None]
    if not jobs:
        return tuple(st._nic.live())
    law, gap, spans, cap = st._call_law, st._call_gap, st._wspans, st._pool_cap
    return tuple(transfer.project_ps(jobs, t + AHEAD, law, gap, spans, cap, st._nic))


def forward(cls, st, l0, d0, d1):
    """A forward launched at `l0` whose device runs over ``[d0, d1]``, at its
    price: it joins the timeline, and the stage decides to now."""
    window = (l0, l0 + 0.01, d0, d1)
    cls.serial_priced(
        st, SimpleNamespace(device_window=window, predicted_s=0.0, out_s=0.0)
    )


def drive(
    monkeypatch,
    seed,
    steps=160,
    requests=0.3,
    forwards=0.3,
    device=1.5,
    windows=0.1,
    **kw,
):
    """A later stage run as its LP runs it (`test_kv_stop_projection.drive`):
    a note at each instant it reaches, before it decides to there, as at a
    forward's price; at that instant its own pass, a forward or a Store window;
    then up to two notes more there, as at Store metadata's hand-offs. Each note
    is checked against `reprojected`. Returns the notes' projections and the
    notes that had calls to project."""
    rng = random.Random(seed)
    cls, st, made = noting(monkeypatch, law=LAW, now=0.0, **kw)
    notes, t, d1, tid = 0, 0.0, 0.0, 0

    def note():
        nonlocal notes
        want = reprojected(st, t)
        notes += any(job.done is None for job, *_ in st._jobs)
        assert connector.pd_note(t)[1] == want

    for _ in range(steps):
        stop = st._next_stop()
        nxt = t + rng.choice((0.02, 0.1, 0.25, 0.6))
        t = st._rt.now = min(stop, nxt)
        note()
        r = rng.random()
        if stop < nxt:  # the LP stops there
            st._at_stop(t)
        elif r < requests:  # a write request arrives and is taken
            tid += 1
            size = rng.choice((8, 16, 32, 48))
            st._pending.append((rng.choice("AB"), (tid, size, t, 0)))
            st._at_stop(t)
        elif r < requests + forwards:
            # launched now, or as late as the asks a note read
            l0 = t + rng.choice((0.0, rng.uniform(0.0, 2.5)))
            d0 = max(l0, d1)
            d1 = d0 + rng.uniform(0.05, device)
            forward(cls, st, l0, d0, d1)
        elif r < requests + forwards + windows:  # a Store window joins the fluid
            s = t + rng.uniform(-0.2, 0.5)
            kind = rng.choice(("get", "put"))
            connector.add_store_windows([(kind, s, s + rng.uniform(0.05, 0.8))])
        else:  # a TAR round's stop
            st._at_stop(t)
        for _ in range(rng.choice((0, 1, 2))):
            note()
    return len(made), notes


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("setup", SETUPS, ids=list(SETUPS))
def test_every_note_tells_the_reprojected_calls_with_fewer_projections(
    clean, setup, seed
):
    made, notes = drive(clean, seed, **SETUPS[setup])
    assert made < notes


def test_a_note_at_the_last_one_s_time_tells_its_calls_less_those_ended_since(clean):
    # one write of 16 B on a worker that waits no queue: four calls of 4 B,
    # 0.5-1.6, 1.7-2.8, 2.9-4.0 and 4.1-5.2
    msgs = [("A", (1, 16, 0.0, 0))]
    _, st, made = noting(clean, law=FLAT, ps=PS, serve=ONE, now=0.0, msgs=msgs)
    st._at_stop(0.0)
    st._rt.now = 2.0
    # the stage decided to 0: the note projects the calls ended by 2.0 too
    new, ahead = connector.pd_note(2.0)
    calls = [(round(s, 9), round(e, 9)) for s, e in ahead]
    assert new == () and calls == [(0.5, 1.6), (1.7, 2.8), (2.9, 4.0)]
    st._at_stop(2.0)  # its own pass ends the first call
    assert connector.pd_note(2.0) == (ahead[:1], ahead[1:]) and len(made) == 1
    assert ahead[1:] == reprojected(st, 2.0)
    st._rt.now = 2.5  # a later note projects again
    assert connector.pd_note(2.5) == ((), reprojected(st, 2.5)) and len(made) == 2


def test_a_forward_launched_by_the_note_s_last_read_projects_again_one_after_not(
    clean,
):
    msgs = [("A", (1, 64, 0.0, 0))]
    cls, st, made = noting(clean, law=LAW, ps=PS, now=0.0, msgs=msgs)
    st._at_stop(0.0)  # four writes on workers 0-3, worker 0's slots waiting the queue
    st._rt.now = 2.0  # the note's horizon reaches worker 0's second ask
    first = connector.pd_note(2.0)[1]
    read = st._note.proj.read
    assert 2.0 < read <= 2.0 + AHEAD and len(made) == 1
    # launched before an ask it read, its device busy past it: that ask waits
    forward(cls, st, read - 0.5, read - 0.5, read + 9.0)
    ahead = connector.pd_note(2.0)[1]
    assert ahead == reprojected(st, 2.0) != first and len(made) == 2
    late = st._note.proj.read + 0.01
    forward(cls, st, late, late, late + 9.0)  # after every ask it read
    assert connector.pd_note(2.0) == ((), ahead) and len(made) == 2
    connector.add_store_windows([("get", 2.0, 2.5)])  # the window slows the fluid
    again = connector.pd_note(2.0)[1]
    assert again == reprojected(st, 2.0) != ahead and len(made) == 3
