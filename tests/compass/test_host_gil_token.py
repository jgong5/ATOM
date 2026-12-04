# SPDX-License-Identifier: MIT
"""``COMPASS_HOST_GIL_TOKEN=1`` (#3720 item 78): a P stage's launch priced as CPython 3.12's GIL convoy with its KV
helpers (`atom.compass.kv.gil_token`) on ``COMPASS_HOST_LAUNCH_POOL=1``'s path: ``W_launch`` = the time main needs from
its launch's start to have its base ``B`` of the GIL among the stage's helper busy segments, each extended by ``h``,
the forced switch giving ``tau`` a whole switch interval; ``B`` the send-pool term's constant (lpoolhm4's K) or a table,
its ``c1 w + c2 w^2`` NOT added. The segments come from the serving stage's own events (listener, heads, call ends)
and a projection on copies. Unset, nothing changes."""

import bisect
import collections
import dataclasses
import functools
import json
import math
import random
from types import SimpleNamespace

import pytest

from atom.compass import run as compass_run
from atom.compass.kv import connector, gil_token, stage_stream, transfer
from atom.compass.kv.gil_token import (
    GIL_TOKEN,
    GilTokenLaw,
    GilTrace,
    Segments,
    convoy_end,
    covered,
    launch_s,
    project_starts,
    runnable,
    share_end,
    union,
)
from atom.compass.kv.stage_stream import StageTimeline
from atom.compass.kv.transfer import (
    CallLaw,
    DeviceQueue,
    NicPS,
    PSLaw,
    SendWorkers,
    SerialServe,
    ServeModel,
    Wire,
    first_done,
)
from atom.compass.runner import overrides
from atom.compass.runner.overrides import LAUNCH_POOL, HostDeviceRecurrence

TOKEN = {
    "size_upper": [1, 8],
    "listener_s": [0.0001, 0.0002, 0.0003],
    "head": [[[0.001, 0.0005], [0.002, 0.0]], [[0.0005, 0.0001], [0.0004, 0.0]], [[0.0005, 0.0005], [0.0005, 0.0]]],
    "ready0_s": [0.0002, 0.0003, 0.0004],
    "steady_s": [0.0, 0.002, 0.0006],
    "credit": {"per_request_s": 0.0, "min_calls": 2},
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
LAW = GilTokenLaw.of(TOKEN)
LAWS = {
    "middle": {"E": [0.0, 0.0, 0.0], "W_pre": [0.001, 0.0, 0.0], "W_launch": [0.0247, 0.0, 0.0], "W_recv": [0.0, 0.0, 0.0]},
    "prefill": {"E": [0.0, 0.0, 0.0], "W_pre": [0.0013, 0.0, 0.0], "W_launch": [0.0226, 0.0, 0.0],
                "W_post": [0.0001, 0.0, 0.0], "W_recv": [0.0, 0.0, 0.0]},
}
TERM = {"W_launch": {"middle": 0.0239, "prefill": 0.0270}, "c1_s": 0.0023, "c2_s": 0.00083, "record_cap": 16,
        "centring": "mean"}
ONE = ServeModel(chunk_bytes=4, call_bandwidth_bytes_per_s=2.0, call_s=0.1, gather_s=0.5, gather_one_s=0.0,
                 stagger_s=0.0, device_wait=0.2, writes=4)
FLAT = CallLaw(gap_g0_s=0.1, gap_g1_s=0.0, gap_k_s=1.0, gap_c1_s=0.0, gap_c2_s=0.0, call_c0_s=0.1,
               call_solo_bytes_per_s=4.0, call_nic_bytes_per_s=6.0)
PS = PSLaw(call_ps_c0_s=0.1, call_ps_solo_bytes_per_s=4.0, call_ps_nic_bytes_per_s=6.0, call_ps_get_weight=1.5,
           call_ps_put_weight=0.5, call_ps_issue_hold_s=0.0)
ENVS = (GIL_TOKEN, connector.SEND_POOL, connector.SERIAL_SLOTS, overrides.LAUNCH_POOL_ENV, overrides.LAUNCH_PA_ENV,
        overrides.LAUNCH_PD_ENV, connector.DEVICE_CONTEND_PD, stage_stream.LAUNCHED_ENV, transfer.CALL_GAP,
        transfer.CALL_NIC_SHARE, transfer.CALL_LAW, transfer.CALL_NIC_PS, connector.NOTICE_AT_DONE)


@pytest.fixture
def clean(monkeypatch):
    for env in ENVS:
        monkeypatch.delenv(env, raising=False)
    return monkeypatch


def law_file(tmp_path, token=TOKEN):
    law = {f.name: getattr(FLAT, f.name) for f in dataclasses.fields(CallLaw)}
    law.update({f.name: getattr(PS, f.name) for f in dataclasses.fields(PSLaw)})
    if token is not None:
        law["gil_token"] = token
    p = tmp_path / "law.json"
    p.write_text(json.dumps({"law": law, "provenance": "test"}))
    return str(p)


# -- item 77's replay, verbatim (i77/r77b.py conv over u76.Iv; i77/r77c.py steps / kwait), the reference --------------


def ref_iv(iv):
    iv = sorted((float(a), float(b)) for a, b in iv if b > a)
    S, E = [], []
    for a, b in iv:
        if S and a <= E[-1]:
            E[-1] = max(E[-1], b)
        else:
            S.append(a)
            E.append(b)
    return S, E


def ref_conv(segs, w0, Bm, h, SW=0.005, TAU=2e-5):
    S_, E_ = ref_iv([(a, b + h) for a, b in segs])
    t, rem = w0, Bm
    j = bisect.bisect_right(S_, t) - 1
    if j >= 0 and E_[j] > t:
        blk = E_[j] - t
        ns = int(blk / SW)
        rem -= ns * TAU
        t = E_[j]
    j = bisect.bisect_right(S_, t)
    while rem > 0:
        nxt = S_[j] if j < len(S_) else math.inf
        if t + rem <= nxt:
            return t + rem - w0
        rem -= nxt - t
        blk = E_[j] - nxt
        rem -= int(blk / SW) * TAU
        t = E_[j]
        j += 1
    return t - w0


def ref_steps(segs):
    ev = sorted([(a, 1) for a, b in segs] + [(b, -1) for a, b in segs])
    T, N, n = [], [], 0
    for t, s in ev:
        n += s
        if T and T[-1] == t:
            N[-1] = n
        else:
            T.append(t)
            N.append(n)
    return T, N


def ref_kwait(segs, w0, Bm, h, NREL=1000, QD=3e-5):
    T, N = ref_steps(segs)
    tau = Bm / NREL
    j = bisect.bisect_right(T, w0) - 1
    n = N[j] if j >= 0 else 0
    t, rem = w0, Bm
    j += 1
    for _ in range(200000):
        r = 1.0 if n <= 0 else tau / (tau + n * (QD + h) + h)
        nxt = T[j] if j < len(T) else math.inf
        if (nxt - t) * r >= rem:
            return t + rem / r - w0
        rem -= (nxt - t) * r
        t = nxt
        n = N[j]
        j += 1
    return t - w0


def timeline(rng, n, span=0.2):
    out = []
    for _ in range(n):
        a = rng.uniform(-0.02, span)
        out.append((a, a + rng.choice([rng.uniform(5e-6, 6e-5), rng.uniform(1e-4, 2e-3), rng.uniform(2e-3, 0.012)])))
    return out


# -- the switch and the law --------------------------------------------------------------------------------------------


def test_the_switch_reads_the_environment(clean):
    assert not gil_token.gil_token_on() and not connector.gil_token_on()
    clean.setenv(GIL_TOKEN, "0")
    assert not gil_token.gil_token_on()
    clean.setenv(GIL_TOKEN, "1")
    assert gil_token.gil_token_on() and connector.gil_token_on()


def test_a_run_takes_the_law_only_with_the_switch_and_the_pool_term(clean, tmp_path):
    assert compass_run.host_gil_token({**TERM, "cap": 16}) is None  # off: nothing read
    clean.setenv(GIL_TOKEN, "1")
    with pytest.raises(ValueError, match="COMPASS_HOST_LAUNCH_POOL"):
        compass_run.host_gil_token(None)
    with pytest.raises(ValueError, match="COMPASS_KV_CALL_LAW"):
        compass_run.host_gil_token({**TERM, "cap": 16})
    clean.setenv(transfer.CALL_LAW, law_file(tmp_path))
    assert compass_run.host_gil_token({**TERM, "cap": 16}) == LAW


def test_the_law_is_the_call_law_file_s_field_and_is_checked(tmp_path):
    path = law_file(tmp_path)
    assert GilTokenLaw.load(path) == LAW
    assert CallLaw.load(path) == FLAT and PSLaw.load(path) == PS  # the other laws read the same file as before
    with pytest.raises(ValueError, match="gil_token"):
        GilTokenLaw.load(law_file(tmp_path, token=None))
    for bad, match in (
        ({"waiters": "all"}, "waiters"),
        ({"h_s": -1.0}, "h_s"),
        ({"switch_s": 0.0}, "switch_s"),
        ({"size_upper": [8, 1]}, "size_upper"),
        ({"listener_s": [0.1, 0.1]}, "listener_s"),
        ({"head": [[[0.1]], [], []]}, "head"),
        ({"credit": {"per_request_s": 0.001, "min_calls": 0}}, "credit"),
        ({"base": {"s1": {"middle": 0.02}}}, "base"),
        ({"n_release": 0}, "n_release"),
        ({"tau_s": "x"}, "tau_s"),
    ):
        with pytest.raises(ValueError, match=match):
            GilTokenLaw.of({**TOKEN, **bad})
    missing = dict(TOKEN)
    del missing["ahead_s"]
    with pytest.raises(ValueError, match="ahead_s"):
        GilTokenLaw.of(missing)
    table = GilTokenLaw.of({**TOKEN, "base": {"1": {"middle": 0.02}}, "tau_s": None})
    assert table.base_s(1, "middle", TERM["W_launch"]) == 0.02 and table.base_s(1, "prefill", TERM["W_launch"]) is None
    assert table.base_s(2, "middle", TERM["W_launch"]) is None and table.tau(0.02) == pytest.approx(2e-5)
    assert LAW.base_s(3, "prefill", TERM["W_launch"]) == 0.0270
    assert [LAW.size(n) for n in (1, 2, 8, 9, 50)] == [0, 1, 1, 2, 2]


# -- the price -----------------------------------------------------------------------------------------------------------


def test_the_union_merges_overlaps_touches_and_gaps_under_h():
    assert union([(0.0, 1.0), (1.0, 2.0), (3.0, 4.0), (2.5, 2.5)]) == ([0.0, 3.0], [2.0, 4.0])
    assert union([(0.0, 1.0), (1.05, 2.0)], h=0.1) == ([0.0], [pytest.approx(2.1)])
    S, E = union([(0.0, 1.0), (2.0, 3.0)])
    assert covered(S, E, 0.5, 2.5) == pytest.approx(1.0) and covered(S, E, 3.0, 9.0) == 0.0


def test_without_helpers_main_takes_its_base():
    assert launch_s(LAW, (), 1.0, 0.02) == pytest.approx(0.02)
    assert launch_s(LAW, [(0.0, 0.5)], 1.0, 0.02) == pytest.approx(0.02)  # ended before the launch
    assert launch_s(LAW, [(1.5, 1.6)], 1.0, 0.02) == pytest.approx(0.02)  # starts after main is done
    assert launch_s(LAW, [(0.0, 9.0)], 1.0, 0.0) == 0.0


def test_main_waits_out_a_block_and_its_wake_latency():
    # a helper busy from 0.995 to 1.003: main, launching at 1.0, gets in at 1.003 + h
    assert launch_s(LAW, [(0.995, 1.003)], 1.0, 0.02) == pytest.approx(0.003 + 3e-5 + 0.02)
    # a segment inside the window: main loses its length plus h
    assert launch_s(LAW, [(1.005, 1.006)], 1.0, 0.02) == pytest.approx(0.02 + 0.001 + 3e-5)
    # a gap shorter than h does not let main in: two segments 20 us apart cost as one
    assert launch_s(LAW, [(1.005, 1.006), (1.00602, 1.007)], 1.0, 0.02) == pytest.approx(0.02 + 0.002 + 3e-5)
    # a gap longer than h does: each costs its own h
    assert launch_s(LAW, [(1.005, 1.006), (1.0062, 1.007)], 1.0, 0.02) == pytest.approx(0.02 + 0.0018 + 2 * 3e-5)


def test_the_forced_switch_gives_main_tau_each_whole_interval():
    # one block of 12 ms: two whole switch intervals, 2 x 20 us of main's work done inside it
    w = launch_s(LAW, [(1.002, 1.014)], 1.0, 0.02)
    assert w == pytest.approx(0.02 + 0.012 + 3e-5 - 2 * 2e-5)
    no_tau = GilTokenLaw.of({**TOKEN, "tau_s": 0.0})
    assert launch_s(no_tau, [(1.002, 1.014)], 1.0, 0.02) == pytest.approx(0.02 + 0.012 + 3e-5)


def test_the_cascade_counts_what_lands_in_the_stretched_window_only():
    # main alone ends at 1.02; a block at 1.005-1.009 pushes it to 1.024 + h; a segment at 1.021 then counts, one at
    # 1.03 does not (the fixed point of the window and its segments)
    first = launch_s(LAW, [(1.005, 1.009)], 1.0, 0.02)
    assert first == pytest.approx(0.024 + 3e-5)
    assert launch_s(LAW, [(1.005, 1.009), (1.021, 1.022)], 1.0, 0.02) == pytest.approx(first + 0.001 + 3e-5)
    assert launch_s(LAW, [(1.005, 1.009), (1.03, 1.04)], 1.0, 0.02) == pytest.approx(first)
    # without the first block the segment at 1.021 lies past main's end: not counted
    assert launch_s(LAW, [(1.021, 1.022)], 1.0, 0.02) == pytest.approx(0.02)


def test_the_convoy_is_item_77_s_replay_bit_for_bit():
    rng = random.Random(77)
    for _ in range(400):
        segs = timeline(rng, rng.randint(0, 60))
        w0, Bm, h = rng.uniform(-0.01, 0.15), rng.uniform(0.0, 0.04), rng.choice([0.0, 3e-5, 1e-4, 4e-4])
        law = GilTokenLaw.of({**TOKEN, "h_s": h})
        S, E = union(segs, h)
        assert convoy_end(S, E, w0, Bm, 0.005, 2e-5) - w0 == ref_conv(segs, w0, Bm, h)
        if Bm > 0:
            assert launch_s(law, segs, w0, Bm) == ref_conv(segs, w0, Bm, h)


def test_share_waiters_is_item_77_s_k_bit_for_bit_and_slows_with_the_waiters():
    share = GilTokenLaw.of({**TOKEN, "waiters": "share", "tau_s": None})
    rng = random.Random(78)
    for _ in range(300):
        segs = timeline(rng, rng.randint(0, 40))
        w0, Bm = rng.uniform(-0.01, 0.15), rng.uniform(1e-4, 0.04)
        assert launch_s(share, segs, w0, Bm) == pytest.approx(ref_kwait(segs, w0, Bm, 3e-5), rel=1e-12, abs=1e-15)
    # n helpers runnable throughout: main at tau / (tau + n (q_d + h) + h)
    tau = 0.02 / 1000
    for n in (1, 2, 4):
        w = launch_s(share, [(0.0, 10.0)] * n, 1.0, 0.02)
        assert w == pytest.approx(0.02 * (tau + n * 6e-5 + 3e-5) / tau)
    T, N = runnable([(0.0, 1.0), (0.5, 2.0)])
    assert (T, N) == ([0.0, 0.5, 1.0, 2.0], [1, 2, 1, 0])
    assert share_end(T, N, 3.0, 0.1, tau, 3e-5, 3e-5) == pytest.approx(3.1)


# -- the recurrence: the token on the send-pool term's path ------------------------------------------------------------


def batch(output: bool, tasks=None, busy=None):
    b = SimpleNamespace(total_seqs_num_prefill=1, total_tokens_num=8192, total_seqs_num=1)
    b.produces_output = lambda: output
    if tasks is not None:
        b.compass_pd_tasks = tasks
    if busy is not None:
        b.compass_gil_busy = busy
    return b


def run_forwards(batches, gil=LAW, stage=(1, 4), skip=(), pool=TERM):
    clock = [0.0]
    rec = HostDeviceRecurrence(LAWS, skip, lambda: clock[0], stage, launch_pool={**pool, "cap": 16},
                               **({"gil_token": gil} if gil is not None else {}))
    out = []
    for b in batches:
        charge = rec.charge(b, 0.05, 0.0)
        out.append((dict(rec.segments), rec.window, rec.pool_tasks, rec.gil_priced))
        clock[0] += charge
    return out


def test_the_recurrence_refuses_the_token_without_the_pool_term():
    with pytest.raises(ValueError, match="GIL token"):
        HostDeviceRecurrence(LAWS, (), lambda: 0.0, (1, 4), gil_token=LAW)
    rec = HostDeviceRecurrence(LAWS, (), lambda: 0.0, (1, 4), launch_pool={**TERM, "cap": 16})
    assert rec.gil_token is None and rec.gil_priced is None


def test_the_token_replaces_the_pool_shape_and_does_not_add_to_it():
    tasks = [(-1.0, 9.0, 4), (-1.0, 9.0, 4)]  # w = 8 at the launch start
    (seg, window, w, priced), = run_forwards([batch(False, tasks, (9.0, ()))])
    assert w == 8 and seg["W_launch"] == pytest.approx(TERM["W_launch"]["middle"])  # K alone: no c1 w + c2 w^2
    assert window[1] - window[0] == pytest.approx(seg["W_launch"])
    assert priced == (TERM["W_launch"]["middle"], seg["W_launch"], 0.0, 0, False)
    (seg_off, _, w_off, priced_off), = run_forwards([batch(False, tasks, (9.0, ()))], gil=None)
    assert w_off == 8 and priced_off is None
    assert seg_off["W_launch"] == pytest.approx(0.0239 + 0.0023 * 8 + 0.00083 * 64)  # off: the term as before
    # the launch starts at W_pre = 0.001: a helper busy to 0.004 holds it 3 ms + h, then main runs its base
    (seg, window, w, priced), = run_forwards([batch(False, tasks, (9.0, ((0.0, 0.004),)))])
    assert seg["W_launch"] == pytest.approx(0.003 + 3e-5 + 0.0239)
    assert priced[2] == pytest.approx(0.003) and priced[3] == 1 and priced[4] is False
    (seg, _, _, priced), = run_forwards([batch(True, [], (0.01, ((0.0, 0.004),)))])  # starts at W_pre = 0.0013
    assert seg["W_launch"] == pytest.approx(0.004 + 3e-5 - 0.0013 + 0.0270)
    assert priced[0] == TERM["W_launch"]["prefill"] and priced[4] is True  # past the projection's horizon


def test_a_table_base_by_stage_and_kind_and_a_kind_without_one_keeps_its_law():
    table = GilTokenLaw.of({**TOKEN, "base": {"1": {"middle": 0.015}}})
    (seg, _, w, priced), = run_forwards([batch(False, [(-1.0, 9.0, 4)], (9.0, ()))], gil=table)
    assert seg["W_launch"] == pytest.approx(0.015) and priced[0] == 0.015 and w == 4
    (seg, _, w, priced), = run_forwards([batch(True, [(-1.0, 9.0, 4)], (9.0, ()))], gil=table)
    assert w is None and priced is None and seg["W_launch"] == pytest.approx(0.0226)  # the law's own
    (seg, _, w, priced), = run_forwards([batch(False, [(-1.0, 9.0, 4)], (9.0, ()))], gil=table, stage=(2, 4))
    assert w is None and seg["W_launch"] == pytest.approx(0.0247)
    (seg, _, w, priced), = run_forwards([batch(False, [(-1.0, 9.0, 4)], (9.0, ((0.0, 0.004),)))], skip=("W_launch",))
    assert seg["W_launch"] == 0.0 and w == 4


def test_a_forward_handed_nothing_runs_its_base():
    (seg, _, w, priced), = run_forwards([batch(False, [])])
    assert seg["W_launch"] == pytest.approx(0.0239) and priced == (0.0239, seg["W_launch"], 0.0, 0, False)


# -- the segments ------------------------------------------------------------------------------------------------------


def rounded(segs):
    return [(round(s, 9), round(e, 9), k) for s, e, k in segs]


def test_the_listener_takes_a_transfer_s_requests_in_turn_and_the_heads_run_per_write():
    s = Segments(LAW)
    s.arrival(1.0, 1, 2)  # two writes of one call: 100 us each, one after the other
    s.arrival(1.00005, 4, 1)  # arrives while the listener is busy: after the two
    assert rounded(s.segs) == [(1.0, 1.0001, "L"), (1.0001, 1.0002, "L"), (1.0002, 1.0004, "L")]
    s = Segments(LAW)
    s.start(2.0, 1, 2)
    assert rounded(s.segs) == [(2.0, 2.001, "H"), (2.0015, 2.0035, "H")] * 2


def test_a_call_end_adds_ready0_steady_and_credit_and_a_write_s_end():
    law = GilTokenLaw.of({**TOKEN, "credit": {"per_request_s": 0.001, "min_calls": 2}})
    s = Segments(law)
    job = SimpleNamespace(a=0.5, n=4, workers=[7, 9])
    s.call_end(1.0, job, 0, True, True)  # first, bytes left: ready0 + steady of class 2-8
    s.call_end(2.0, job, 1, False, True)  # steady only
    s.call_end(3.0, job, 1, False, False)  # the write's last call: credit only, its worker free at 3.0
    q = (0.001 - 0.0002) / 4
    assert rounded(s.segs) == rounded([(1.0, 1.0023, "S"), (1.0, 1.0 + q, "C"), (2.0, 2.002, "S"), (2.0, 2.0 + q, "C"),
                                       (3.0, 3.0 + q, "C")])
    assert s.ends == {9: 3.0}
    one = Segments(law)
    one.call_end(1.0, SimpleNamespace(a=0.5, n=1, workers=[0]), 0, True, False)  # a one-call write: ready0, no credit
    assert rounded(one.segs) == [(1.0, 1.0002, "R")] and one.ends == {0: 1.0}


def test_projected_starts_wait_for_enough_free_workers_in_arrival_order():
    s = Segments(LAW)
    waiting = [("A", 1, 0.5, 4), ("A", 2, 0.6, 4), ("A", 3, 0.7, 4)]
    free = [1.0, 2.0, 1.5, -math.inf, 3.0, math.inf]
    project_starts(s, waiting, free, -math.inf, 0.8, 2.5, lambda blocks: 1, 2)
    starts = sorted({x[0] for x in s.segs if math.isclose(x[1] - x[0], 0.001)})
    assert starts == [1.0, 2.0]  # two writes a request: the first once two workers are free (1.0), the second at 2.0;
    # the third would need a worker of 3.0 and one never freed


# -- a serving stage under the token -------------------------------------------------------------------------------------


class Stage(SimpleNamespace):
    __hash__ = object.__hash__


def stage(cap, law=LAW, log=None):
    cls = connector.SimulatedKVConnectorScheduler
    st = Stage(_jobs=[], _queue=DeviceQueue(), _ended=[], _tasks_ended=[], _done_socks={"A": SimpleNamespace(send=lambda *a, **k: None)},
               _latency_s=0.01, _stage=1, _pp_size=4, _serve=ONE, _transfer=[SimpleNamespace(bytes_moved=lambda b: b)] * 4,
               _calls=[], _rt=SimpleNamespace(now=-1.0), _pool_waiting=collections.deque(), _pool_ends=[],
               _pool_floor=-math.inf, _pool_cap=cap, _serial=SendWorkers(cap), _serial_tl=StageTimeline(),
               _serial_l0=-math.inf, _serial_late=0, _call_law=FLAT, _call_gap=True, _call_nic=False, _wire=Wire(),
               _wspans=Wire(), _call_said=False, _nic=NicPS(PS), _gil=None if law is None else GilTrace(law, 1, log))
    for name in ("_serve_settle", "_serial_add", "_take_write_requests", "_serve_poll", "gil_busy"):
        setattr(st, name, functools.partial(getattr(cls, name), st))
    st._write_requests = lambda: iter(())
    return cls, st


def live(st):
    nic = st._nic
    return (nic.tl, nic.token, nic.seq, {s: list(f[:3]) for s, f in nic.flows.items()}, dict(nic.pend),
            [list(w) for job, *_ in st._jobs for w in job.writes], [list(job.calls) for job, *_ in st._jobs],
            list(st._serial.ends))


FAR = GilTokenLaw.of({**TOKEN, "ahead_s": 100.0})  # a projection to the transfers' end


def flat(pairs):
    return [v for p in pairs for v in p]


def test_the_stage_s_events_make_its_segments_and_the_projection_is_what_comes(clean):
    cls, st = stage(16, law=FAR)
    cls._serve_take(st, "A", 1, 0.0, 64)  # four writes of 16 B: four calls each, all posted together at 0.5
    kinds = collections.Counter(k for *_, k in st._gil.segs)
    assert kinds == {"L": 4, "H": 8}  # one listener segment and two head phases a write
    st._rt.now = 0.5
    before = live(st)
    horizon, handed = st.gil_busy(0.5)
    assert live(st) == before  # the projection decides nothing
    assert horizon == 100.5 and handed == tuple(sorted(handed))
    proj = [x for x in handed if x[0] >= 0.5]
    cls._serve_settle(st, 100.0)
    realized = sorted((s, e) for s, e, k in st._gil.segs if k in "SRC")
    assert len(realized) == 12 and flat(proj) == pytest.approx(flat(realized))  # what came is what was projected
    kinds = collections.Counter(k for *_, k in st._gil.segs)
    assert kinds["S"] == 4 * 3 and kinds["R"] == 0  # the 3 calls a write that leave bytes; the last adds nothing


def test_a_waiting_transfer_s_start_is_projected_where_the_pool_frees(clean):
    cls, st = stage(4, law=FAR)
    cls._serve_take(st, "A", 1, 0.0, 16)  # fills the pool of four
    cls._serve_take(st, "A", 2, 0.1, 16)  # waits for it
    assert len(st._pool_waiting) == 1
    st._rt.now = 0.5
    horizon, handed = st.gil_busy(0.5)
    heads = sorted({s for s, e in handed if s > 0.5 and math.isclose(e - s, 0.001)})  # the head's first phase
    cls._serve_settle(st, 100.0)
    real = sorted({s for s, e, k in st._gil.segs if k == "H" and s > 0.5 and math.isclose(e - s, 0.001)})
    assert real and heads == pytest.approx(real)


def test_first_done_and_project_ps_copies_tell_the_trace_nothing(clean):
    cls, st = stage(16)
    cls._serve_take(st, "A", 1, 0.0, 64)
    n = len(st._gil.segs)
    jobs = [job for job, *_ in st._jobs]
    first_done(jobs, 0.0, FLAT, True, False, Wire(), Wire(), 16, ps=st._nic)
    transfer.project_ps(jobs, 50.0, FLAT, True, Wire(), 16, st._nic)
    assert len(st._gil.segs) == n and all(job.gil is st._gil for job in jobs)


def test_unset_the_stage_keeps_nothing(clean, tmp_path):
    cls, st = stage(16, law=None)
    cls._serve_take(st, "A", 1, 0.0, 64)
    cls._serve_settle(st, 100.0)
    assert all(job.gil is None for job, *_ in st._jobs) and st._gil is None
    assert connector.gil_busy(0.0) is None  # no traced stage in this process
    real = SimpleNamespace(is_producer=True, _serve=ONE, _pool_cap=16, _serial=SendWorkers(16), _nic=NicPS(PS), _stage=1)
    assert connector.gil_token_check(real) is None


def test_the_stage_refuses_the_token_without_what_it_reads(clean, tmp_path):
    clean.setenv(GIL_TOKEN, "1")
    base = dict(is_producer=True, _serve=ONE, _pool_cap=16, _serial=SendWorkers(16), _nic=NicPS(PS), _stage=1)
    assert connector.gil_token_check(SimpleNamespace(**{**base, "is_producer": False})) is None  # decode: inert
    assert connector.gil_token_check(SimpleNamespace(**{**base, "_serve": None})) is None
    with pytest.raises(ValueError, match="COMPASS_KV_SEND_POOL"):
        connector.gil_token_check(SimpleNamespace(**{**base, "_pool_cap": None, "_serial": None}))
    with pytest.raises(ValueError, match="COMPASS_KV_CALL_NIC_PS"):
        connector.gil_token_check(SimpleNamespace(**{**base, "_nic": None}))
    with pytest.raises(ValueError, match="COMPASS_HOST_LAUNCH_POOL"):
        connector.gil_token_check(SimpleNamespace(**base))
    clean.setenv(overrides.LAUNCH_POOL_ENV, "1")
    clean.setenv(transfer.CALL_LAW, law_file(tmp_path))
    trace = connector.gil_token_check(SimpleNamespace(**base))
    assert isinstance(trace, GilTrace) and trace.law == LAW and trace.stage == 1


# -- the activity lines --------------------------------------------------------------------------------------------------


def test_activity_lines_count_by_period_and_check_each_window_against_what_was_handed():
    lines = []
    tr = GilTrace(LAW, 2, lambda msg, *a: lines.append(msg % a))
    tr.arrival(1.0, 1, 1)
    tr.start(1.0, 1, 1)
    tr.call_end(1.2, SimpleNamespace(a=1.0, n=4, workers=[0]), 0, True, True)
    tr.handed_to(1.0, 2.0, ((1.0, 1.0001), (1.1, 1.2)))
    tr.priced((1.01, 1.25, 1.3, 1.4), 1.01)
    tr.tick(5.0)
    assert lines == []  # the period (0-10 s) is not settled yet
    tr.tick(11.5)
    assert len(lines) == 1
    line = lines[0]
    assert "stage 2: [0.0, 10.0) L 1 H 2 groups 1 S 1 R 0 C 0" in line
    # window 1.01-1.25: realized there only the S segment 1.2-1.2023 (the listener and heads end by 1.0035); handed
    # 1.1-1.2 (1.0-1.0001 lies before it): late 2.3 ms, early 100 ms, none in common
    assert "windows 1 late 0.002300 s early 0.100000 s past 0 handed 0.100000 s" in line
    # stretch ends 1.001 and 1.0035 inside the head's wall (1.0 to its first post 1.2): k 1; 1.2023 after it: k 0
    assert line.endswith("k at stretch ends 0/1/2/3/4-7/8+ 1/2/0/0/0/0")
    assert tr.segs == [] or all(e > 10.0 - 0.01 for _, e, _ in tr.segs)


# -- commit 2: h(k), credit at the next call's mid-point, the head's pre-call segment (all default to the first form) ----


def ref_hk(capped, reals, H30=3e-5):  # i77/r77f.py hk_union over u76.Iv, verbatim in substance
    S0, E0 = ref_iv(capped)
    rs = sorted(a for a, b in reals)
    re_ = sorted(b for a, b in reals)
    ext = []
    for s_, e_ in zip(S0, E0):
        kk = bisect.bisect_right(rs, e_) - bisect.bisect_right(re_, e_)
        ext.append((s_, e_ + H30 * (1 + max(0, kk))))
    return ref_iv(ext)


V2 = GilTokenLaw.of({**TOKEN, "h_per_wall": 1.0})


def test_the_new_fields_default_to_the_first_form():
    assert LAW.h_per_wall == 0.0 and LAW.pre_call_s == (0.0, 0.0, 0.0) and LAW.credit_at == "end"
    segs, walls = [(1.005, 1.006)], [(1.0, 1.1)] * 3
    assert launch_s(LAW, segs, 1.0, 0.02, walls) == launch_s(LAW, segs, 1.0, 0.02)  # walls read only under h_per_wall
    with pytest.raises(ValueError, match="credit"):
        GilTokenLaw.of({**TOKEN, "credit": {"per_request_s": 0.0, "min_calls": 2, "at": "mid"}})
    with pytest.raises(ValueError, match="pre_call_s"):
        GilTokenLaw.of({**TOKEN, "pre_call_s": [0.1]})
    with pytest.raises(ValueError, match="h_per_wall"):
        GilTokenLaw.of({**TOKEN, "h_per_wall": -1})


def test_h_k_grows_each_stretch_s_h_with_the_walls_open_at_its_end():
    # one segment 1.005-1.006; two walls open at 1.006 (one ends there: not open): h x (1 + 2)
    walls = [(1.0, 1.1), (1.006, 1.2), (1.0, 1.006)]
    assert launch_s(V2, [(1.005, 1.006)], 1.0, 0.02, walls) == pytest.approx(0.02 + 0.001 + 3 * 3e-5)
    assert launch_s(V2, [(1.005, 1.006)], 1.0, 0.02, ()) == pytest.approx(0.02 + 0.001 + 3e-5)  # k = 0: h
    rng = random.Random(79)
    for _ in range(300):
        segs, walls = timeline(rng, rng.randint(0, 50)), timeline(rng, rng.randint(0, 50))
        S, E = gil_token.union_k(segs, walls, 3e-5, 1.0)
        assert (S, E) == ref_hk(segs, walls)
        w0, Bm = rng.uniform(-0.01, 0.15), rng.uniform(1e-4, 0.04)
        assert launch_s(V2, segs, w0, Bm, walls) == convoy_end(*ref_hk(segs, walls), w0, Bm, 0.005, 2e-5) - w0


def test_walls_credit_at_the_next_call_s_mid_point_and_the_pre_call_head_segment():
    law = GilTokenLaw.of({**TOKEN, "credit": {"per_request_s": 0.001, "min_calls": 2, "at": "next_mid"},
                          "pre_call_s": [0.0001, 0.0002, 0.0003]})
    s = Segments(law)
    job = SimpleNamespace(a=0.5, n=4, workers=[7])
    s.arrival(0.4, 4, 1)
    s.call_end(1.0, job, 0, True, True, 0.9)  # first call posted at 0.9: the head's pre-call segment ends there
    s.call_end(2.0, job, 0, False, True, 1.8)  # the previous slot's credit at this call's mid-point 1.9
    s.call_end(3.0, job, 0, False, False, 2.6)  # mid-point 2.8; the last slot's at 3.0 + 0.2
    q = (0.001 - 0.0002) / 4
    assert sorted(rounded(s.segs)) == rounded([(0.4, 0.4002, "L"), (0.8998, 0.9, "H"), (1.0, 1.0023, "S"),
                                               (1.9, 1.9 + q, "C"), (2.0, 2.002, "S"), (2.8, 2.8 + q, "C"), (3.2, 3.2 + q, "C")])
    assert rounded(s.walls) == [(0.4, 0.4002, "WL"), (0.5, 0.9, "WH"), (1.0, 1.8, "WS"), (2.0, 2.6, "WS")]
    assert s.ends == {7: 3.0} and s.last == {}


def test_the_projection_s_walls_are_what_comes_and_a_forward_is_handed_them_under_h_k(clean):
    cls, st = stage(16, law=GilTokenLaw.of({**TOKEN, "ahead_s": 100.0, "h_per_wall": 1.0}))
    cls._serve_take(st, "A", 1, 0.0, 64)
    st._rt.now = 0.5
    before = live(st)
    horizon, handed, walls = st.gil_busy(0.5)
    assert live(st) == before and walls == tuple(sorted(walls))
    cls._serve_settle(st, 100.0)
    real = sorted((s, e) for s, e, k in st._gil.walls if k in ("WH", "WS"))
    assert len(real) == 4 + 12 and flat(sorted(w for w in walls if w[1] > 0.49)) == pytest.approx(flat(real))
    cls, st = stage(16, law=FAR)
    cls._serve_take(st, "A", 1, 0.0, 64)
    assert len(st.gil_busy(0.5)) == 2  # h_per_wall 0: the forward is handed no walls (as the first form)


def test_the_recurrence_prices_h_k_with_the_handed_walls():
    (seg, _, w, priced), = run_forwards([batch(False, [(-1.0, 9.0, 4)], (9.0, ((0.0, 0.004),), ((0.0, 0.01),)))], gil=V2)
    assert seg["W_launch"] == pytest.approx(0.003 + 2 * 3e-5 + 0.0239) and w == 4
    assert priced[:5] == (0.0239, seg["W_launch"], pytest.approx(0.003), 1, False) and priced[5:] == (1.0, 1)
    (seg, _, _, priced), = run_forwards([batch(False, [], (9.0, ((0.0, 0.004),)))], gil=V2)  # handed no walls: k 0
    assert seg["W_launch"] == pytest.approx(0.003 + 3e-5 + 0.0239) and priced[5:] == (0.0, 1)
