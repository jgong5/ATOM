# SPDX-License-Identifier: MIT
"""``COMPASS_HOST_GIL_BY_TASKS=1`` (#3720 item 81 V4, with ``COMPASS_HOST_GIL_TOKEN=1``): each helper busy segment's
length is the law's ``by_tasks`` row for the stage's other write tasks in service at the segment's start (`gil_token.
GilTokenLaw.row`); a law without ``by_tasks`` prices exactly as item 78's commit 2 did. A law stating ``by_tasks`` is
refused with the switch unset, and the switch without one or without the token."""

import collections
import functools
import json
import math
import random
from types import SimpleNamespace

import pytest

from atom.compass import run as compass_run
from atom.compass.kv import connector, stage_stream, transfer
from atom.compass.kv.gil_token import BY_TASKS, GIL_TOKEN, GilTokenLaw, GilTrace, Segments, project_starts
from atom.compass.kv.stage_stream import StageTimeline
from atom.compass.kv.transfer import CallLaw, DeviceQueue, NicPS, PSLaw, SendWorkers, ServeModel, Wire
from atom.compass.runner import overrides

TOKEN = {
    "size_upper": [1, 8],
    "listener_s": [0.0001, 0.0002, 0.0003],
    "head": [[[0.001, 0.0005], [0.002, 0.0]], [[0.0005, 0.0001], [0.0004, 0.0]], [[0.0005, 0.0005], [0.0005, 0.0]]],
    "ready0_s": [0.0002, 0.0003, 0.0004],
    "steady_s": [0.0, 0.002, 0.0006],
    "pre_call_s": [0.0009, 0.0, 0.0],
    "credit": {"per_request_s": 0.001, "min_calls": 2, "at": "next_mid"},
    "h_s": 3e-5,
    "switch_s": 0.005,
    "tau_s": 2e-5,
    "n_release": 1000,
    "waiters": "off",
    "q_d_s": 3e-5,
    "base": "lpoolhm4",
    "ahead_s": 1.0,
    "activity_s": 10.0,
}
UP = [0, 1, 3]  # bins: 0 | 1 | 2-3 | 4+


def scaled(f):
    """by_tasks rows: the base fields times f[bin]."""
    def row(field, x):
        if field == "head":
            return [[[b * x, fr] for b, fr in c] for c in TOKEN["head"]]
        return [v * x for v in TOKEN[field]]
    return {"upper": UP, **{n: [row(n, x) for x in f] for n in ("listener_s", "head", "ready0_s", "steady_s", "pre_call_s")}}


ENVS = (BY_TASKS, GIL_TOKEN, connector.SEND_POOL, connector.SERIAL_SLOTS, overrides.LAUNCH_POOL_ENV, transfer.CALL_LAW)
ONE = ServeModel(chunk_bytes=4, call_bandwidth_bytes_per_s=2.0, call_s=0.1, gather_s=0.5, gather_one_s=0.0,
                 stagger_s=0.0, device_wait=0.2, writes=4)
FLAT = CallLaw(gap_g0_s=0.1, gap_g1_s=0.0, gap_k_s=1.0, gap_c1_s=0.0, gap_c2_s=0.0, call_c0_s=0.1,
               call_solo_bytes_per_s=4.0, call_nic_bytes_per_s=6.0)
PS = PSLaw(call_ps_c0_s=0.1, call_ps_solo_bytes_per_s=4.0, call_ps_nic_bytes_per_s=6.0, call_ps_get_weight=1.5,
           call_ps_put_weight=0.5, call_ps_issue_hold_s=0.0)


@pytest.fixture
def clean(monkeypatch):
    for env in ENVS:
        monkeypatch.delenv(env, raising=False)
    return monkeypatch


def test_by_tasks_is_read_only_with_its_switch_and_the_switch_needs_it(clean):
    with pytest.raises(ValueError, match="only COMPASS_HOST_GIL_BY_TASKS=1 reads"):
        GilTokenLaw.of({**TOKEN, "by_tasks": scaled([1, 2, 3, 4])})
    assert GilTokenLaw.of(TOKEN).by_tasks is None
    clean.setenv(BY_TASKS, "1")
    with pytest.raises(ValueError, match="states no by_tasks"):
        GilTokenLaw.of(TOKEN)
    law = GilTokenLaw.of({**TOKEN, "by_tasks": scaled([1, 2, 3, 4])})
    assert law.by_tasks[0] == (0, 1, 3)


def test_a_malformed_table_is_refused(clean):
    clean.setenv(BY_TASKS, "1")
    good = scaled([1, 2, 3, 4])
    for bad in ({**good, "upper": [1, 1, 3]}, {**good, "upper": [-1, 1, 3]}, {**good, "upper": []},
                {**good, "steady_s": good["steady_s"][:3]}, {**good, "ready0_s": [[0.1, 0.2]] * 4},
                {**good, "listener_s": [[-0.1, 0.0, 0.0]] * 4}, {**good, "head": [[[[0.1]]] * 3] * 4},
                {k: v for k, v in good.items() if k != "pre_call_s"}, [1, 2]):
        with pytest.raises(ValueError):
            GilTokenLaw.of({**TOKEN, "by_tasks": bad})


def test_the_row_is_the_bin_of_the_tasks_in_service(clean):
    clean.setenv(BY_TASKS, "1")
    law = GilTokenLaw.of({**TOKEN, "by_tasks": scaled([1, 2, 3, 4])})
    for c, x in ((0, 1), (1, 2), (2, 3), (3, 3), (4, 4), (40, 4)):
        assert law.row("steady_s", c) == pytest.approx(tuple(v * x for v in TOKEN["steady_s"]))
    assert law.row("steady_s", None) == law.steady_s  # no count: the field itself


def events(rng, s, n=60):
    """A random run of arrivals, starts and call ends on `s` (the same draws for every Segments)."""
    jobs = [SimpleNamespace(a=rng.uniform(0, 1), n=rng.choice([1, 3, 9]), workers=[rng.randrange(16) for _ in range(4)])
            for _ in range(8)]
    for _ in range(n):
        x = rng.random()
        t = rng.uniform(0, 2)
        if x < 0.2:
            s.arrival(t, rng.choice([1, 3, 9]), rng.choice([1, 4]))
        elif x < 0.4:
            s.start(t, rng.choice([1, 3, 9]), rng.choice([1, 4]))
        else:
            job = rng.choice(jobs)
            s.call_end(t, job, rng.randrange(4), rng.random() < 0.3, rng.random() < 0.7, t - rng.uniform(0, 0.002))
    return s


def state(s):
    return (s.segs, s.walls, s.ends, sorted(s.last.values()), s.listener)  # `last` keys carry the jobs' ids


def test_field_absent_the_segments_are_commit_2_s_exactly(clean):
    law = GilTokenLaw.of(TOKEN)
    for seed in range(20):
        ref = events(random.Random(seed), Segments(law))
        got = events(random.Random(seed), Segments(law, inservice=lambda t: 7))  # a count, and no table: ignored
        assert state(got) == state(ref)
        tr = events(random.Random(seed), GilTrace(law, 1, inservice=lambda t: 3))
        assert tr.segs == ref.segs and tr.walls == ref.walls and tr.inservice is None


def test_a_table_of_the_fields_themselves_prices_as_the_fields(clean):
    base = GilTokenLaw.of(TOKEN)
    clean.setenv(BY_TASKS, "1")
    same = GilTokenLaw.of({**TOKEN, "by_tasks": scaled([1, 1, 1, 1])})
    for seed in range(10):
        ref = events(random.Random(seed), Segments(base))
        rng = random.Random(1000 + seed)
        got = events(random.Random(seed), Segments(same, inservice=lambda t: rng.randrange(20)))
        assert state(got) == state(ref)


def test_each_segment_takes_the_row_of_the_other_tasks_in_service_at_its_start(clean):
    clean.setenv(BY_TASKS, "1")
    law = GilTokenLaw.of({**TOKEN, "by_tasks": scaled([1, 2, 3, 4])})
    s = Segments(law, inservice=lambda t: 0 if t < 1.5 else 3)
    s.arrival(1.0, 1, 1)  # 0 in service, the request not one yet: bin 0
    s.arrival(2.0, 1, 1)  # 3 in service: bin 2-3
    assert [round(e - a, 9) for a, e, _ in s.segs] == [0.0001, 0.0003]
    s = Segments(law, inservice=lambda t: 0)
    s.start(1.0, 1, 4)  # none in service yet, its three other writes beside each: bin 2-3 (x3)
    assert round(s.segs[0][1] - s.segs[0][0], 9) == 0.003
    s = Segments(law, inservice=lambda t: 2)  # the write itself and one more
    job = SimpleNamespace(a=0.5, n=4, workers=[0, 1])
    s.call_end(1.0, job, 0, True, True, 0.999)  # pre-call, ready0 + steady of class 2-8 at bin 1 (x2)
    got = sorted((round(a, 9), round(e - a, 9), k) for a, e, k in s.segs)
    assert got == [(1.0, round(2 * (0.0003 + 0.002), 9), "S")]  # class 2-8 states no pre-call; no credit before a next call
    s = Segments(law, inservice=lambda t: 5)
    s.call_end(1.0, SimpleNamespace(a=0.5, n=1, workers=[0]), 0, True, False, 0.999)  # one call: pre-call + ready0, bin 4+
    got = sorted((round(a, 9), round(e - a, 9), k) for a, e, k in s.segs)
    assert got == [(round(0.999 - 0.0036, 9), 0.0036, "H"), (1.0, 0.0008, "R")]


class Stage(SimpleNamespace):
    __hash__ = object.__hash__


def stage(cap, law):
    cls = connector.SimulatedKVConnectorScheduler
    st = Stage(_jobs=[], _queue=DeviceQueue(), _ended=[], _tasks_ended=[], _done_socks={"A": SimpleNamespace(send=lambda *a, **k: None)},
               _latency_s=0.01, _stage=1, _pp_size=4, _serve=ONE, _transfer=[SimpleNamespace(bytes_moved=lambda b: b)] * 4,
               _calls=[], _rt=SimpleNamespace(now=-1.0), _pool_waiting=collections.deque(), _pool_ends=[],
               _pool_floor=-math.inf, _pool_cap=cap, _serial=SendWorkers(cap), _serial_tl=StageTimeline(),
               _serial_l0=-math.inf, _serial_late=0, _call_law=FLAT, _call_gap=True, _call_nic=False, _wire=Wire(),
               _wspans=Wire(), _call_said=False, _nic=NicPS(PS), _v4=[], _v4_of={})
    for name in ("_serve_settle", "_serial_add", "_take_write_requests", "_serve_poll", "gil_busy", "_writes_in_service"):
        setattr(st, name, functools.partial(getattr(cls, name), st))
    st._gil = GilTrace(law, 1, inservice=st._writes_in_service)
    st._write_requests = lambda: iter(())
    return cls, st


def test_the_stage_counts_its_writes_in_service_from_start_to_end(clean):
    clean.setenv(BY_TASKS, "1")
    law = GilTokenLaw.of({**TOKEN, "ahead_s": 100.0, "by_tasks": scaled([1, 2, 3, 4])})
    cls, st = stage(16, law)
    cls._serve_take(st, "A", 1, 0.0, 64)  # four writes from 0.0
    assert st._writes_in_service(0.0) == 4 and st._writes_in_service(-0.1) == 0
    st._rt.now = 0.06
    cls._serve_take(st, "A", 2, 0.05, 64)  # the second transfer's heads see the first's four and their own three others
    heads = sorted({round(e - a, 9) for a, e, k in st._gil.segs if k == "H" and a >= 0.05})
    assert heads == [0.0016, 0.002]  # class 2-8 (16 B a write, 4 B a call: 4 calls), 4 + 3 beside: bin 4+ (x4)
    cls._serve_settle(st, 100.0)
    ends = sorted(e for s, e in st._v4)
    assert len(ends) == 8 and all(math.isfinite(e) for e in ends)
    assert st._writes_in_service(ends[-1]) == 0
    horizon, handed = st.gil_busy(100.0)
    assert horizon == 200.0


def test_the_switch_needs_the_token(clean, tmp_path):
    clean.setenv(BY_TASKS, "1")
    with pytest.raises(ValueError, match="COMPASS_HOST_GIL_TOKEN"):
        compass_run.host_gil_token({"W_launch": {"middle": 0.02}})
    base = dict(is_producer=True, _serve=ONE, _pool_cap=16, _serial=SendWorkers(16), _nic=NicPS(PS), _stage=1)
    with pytest.raises(ValueError, match="COMPASS_HOST_GIL_TOKEN"):
        connector.gil_token_check(SimpleNamespace(**base))
