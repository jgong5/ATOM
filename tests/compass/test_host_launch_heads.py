# SPDX-License-Identifier: MIT
"""``COMPASS_HOST_LAUNCH_HEADS=1`` (#3720 item 81 H1): on ``COMPASS_HOST_LAUNCH_POOL=1``'s path a P stage's launch is
the send-pool term plus ``head_s`` a transfer head in ``[start - HEAD_LOOKBACK_S, start + W_launch]``, the smallest
fixed point (`atom.compass.kv.launch_heads`); a head is a transfer's start on the stage's send pool (sim) / its earliest
``t_serve_ns`` start (records); the serving stage hands the heads it knows at the call; fitted only under
``COMPASS_FIT_HOST_LAUNCH_POOL_HEADS=1``. Unset, nothing changes."""

import collections
import functools
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from atom.compass import run as compass_run
from atom.compass.fit import launch_pool as fit_pool
from atom.compass.kv import connector, launch_heads, stage_stream, transfer
from atom.compass.kv.gil_token import BY_TASKS, GIL_TOKEN, GilTokenLaw
from atom.compass.kv.launch_heads import HEAD_LOOKBACK_S, HEADS, SHIFT, HeadTrace, fixed_point, shift_s
from atom.compass.kv.stage_stream import StageTimeline
from atom.compass.kv.transfer import CallLaw, DeviceQueue, NicPS, PSLaw, SendWorkers, ServeModel, Wire
from atom.compass.runner import overrides
from atom.compass.runner.overrides import HostDeviceRecurrence, launch_pool_entry

LAWS = {
    "middle": {"E": [0.0, 0.0, 0.0], "W_pre": [0.001, 0.0, 0.0], "W_launch": [0.0247, 0.0, 0.0], "W_recv": [0.0, 0.0, 0.0]},
    "prefill": {"E": [0.0, 0.0, 0.0], "W_pre": [0.0013, 0.0, 0.0], "W_launch": [0.0226, 0.0, 0.0],
                "W_post": [0.0001, 0.0, 0.0], "W_recv": [0.0, 0.0, 0.0]},
}
TERM = {"W_launch": {"middle": 0.0239, "prefill": 0.0270}, "c1_s": 0.0023, "c2_s": 0.00083, "record_cap": 16,
        "centring": "mean"}
HTERM = {**TERM, "head_s": 0.012}
ONE = ServeModel(chunk_bytes=4, call_bandwidth_bytes_per_s=2.0, call_s=0.1, gather_s=0.5, gather_one_s=0.0,
                 stagger_s=0.0, device_wait=0.2, writes=4)
FLAT = CallLaw(gap_g0_s=0.1, gap_g1_s=0.0, gap_k_s=1.0, gap_c1_s=0.0, gap_c2_s=0.0, call_c0_s=0.1,
               call_solo_bytes_per_s=4.0, call_nic_bytes_per_s=6.0)
PS = PSLaw(call_ps_c0_s=0.1, call_ps_solo_bytes_per_s=4.0, call_ps_nic_bytes_per_s=6.0, call_ps_get_weight=1.5,
           call_ps_put_weight=0.5, call_ps_issue_hold_s=0.0)
ENVS = (HEADS, SHIFT, launch_heads.LAW, GIL_TOKEN, BY_TASKS, connector.SEND_POOL, connector.SERIAL_SLOTS, overrides.LAUNCH_POOL_ENV,
        overrides.LAUNCH_PA_ENV, overrides.LAUNCH_PD_ENV, connector.DEVICE_CONTEND_PD, stage_stream.LAUNCHED_ENV,
        transfer.CALL_GAP, transfer.CALL_NIC_SHARE, transfer.CALL_LAW, transfer.CALL_NIC_PS, connector.NOTICE_AT_DONE,
        fit_pool.FIT_ENV, fit_pool.CLEAN_ENV, fit_pool.HEADS_FIT_ENV)


@pytest.fixture
def clean(monkeypatch):
    for env in ENVS:
        monkeypatch.delenv(env, raising=False)
    return monkeypatch


# -- the fixed point -----------------------------------------------------------------------------------------------------


def test_without_heads_the_launch_is_the_term_s():
    assert fixed_point(0.03, 0.01, (), 1.0) == (0, 0.03)
    assert fixed_point(0.03, 0.01, (0.5, 2.0), 1.0) == (0, 0.03)  # far before / after


def test_a_head_counts_from_the_lookback_to_the_window_s_end_inclusive():
    for h, n in ((1.0 - HEAD_LOOKBACK_S, 1), (1.0 - HEAD_LOOKBACK_S - 1e-6, 0), (1.0, 1), (1.03, 1), (1.0300001, 0)):
        got = fixed_point(0.03, 0.0, (h,), 1.0)
        assert got[0] == n, h
    assert fixed_point(0.03, 0.01, (1.0 - HEAD_LOOKBACK_S,), 1.0) == (1, pytest.approx(0.04))


def test_the_cascade_counts_the_heads_the_stretched_window_reaches_and_no_more():
    # base 20 ms: the head at 15 ms is inside; +10 ms reaches 25 ms; +10 more reaches 35 ms; then W = 50 ms, and the
    # head at 65 ms stays out
    n, w = fixed_point(0.02, 0.01, (1.015, 1.025, 1.035, 1.065), 1.0)
    assert n == 3 and w == pytest.approx(0.05)
    n, w = fixed_point(0.02, 0.01, (1.015, 1.035), 1.0)  # the second is past 30 ms: not reached
    assert n == 1 and w == pytest.approx(0.03)
    assert fixed_point(0.02, 0.01, (1.035, 1.015), 1.0) == fixed_point(0.02, 0.01, (1.015, 1.035), 1.0)  # order free


def test_the_placebo_shift_is_zero_or_negative_seconds(clean):
    assert shift_s() == 0.0
    clean.setenv(SHIFT, "-90")
    assert shift_s() == -90.0
    for bad in ("90", "x", "nan", "inf"):
        clean.setenv(SHIFT, bad)
        with pytest.raises(ValueError):
            shift_s()


# -- the stage's heads ---------------------------------------------------------------------------------------------------


def test_a_forward_is_handed_the_started_heads_near_its_call_and_the_projected_ones():
    tr = HeadTrace(1)
    for t in (0.5, 9.2, 9.9, 10.1, 12.5):
        tr.start(t)
    assert tr.hand(10.0) == (9.2, 9.9, 10.1)  # [now - 1, now + 2]
    assert tr.hand(10.0, projected=(10.3, 13.0, 8.0)) == (9.2, 9.9, 10.1, 10.3)
    pl = HeadTrace(1, shift=-5.0)
    for t in (4.6, 5.2, 9.9):
        pl.start(t)
    assert pl.hand(10.0, projected=(10.3,)) == pytest.approx((9.6, 10.2))  # 5 s before, moved by 5 s; no projection


def test_activity_lines_count_late_and_early_heads_per_settled_window():
    lines = []
    tr = HeadTrace(2, log=lambda fmt, *a: lines.append(fmt % a))
    tr.start(0.95)
    tr.hand(1.0)  # handed (0.95,)
    tr.start(1.01)  # arrives after the call: late for the window [1.0, 1.04]
    tr.priced((1.0, 1.04), 1.05)
    assert not lines  # not settled yet
    tr.tick(12.0)
    assert lines == ["compass: launch heads, stage 2: [0.0, 10.0) windows 1 heads realized 2 handed 1 late 1 early 0"]


def test_launch_pool_entry_reads_head_s_only_with_heads():
    assert "head_s" not in launch_pool_entry(HTERM)
    assert launch_pool_entry(HTERM, heads=True)["head_s"] == 0.012
    for bad in (None, -0.001, float("nan"), True, "1"):
        with pytest.raises(ValueError, match="head_s"):
            launch_pool_entry({**TERM, **({} if bad is None else {"head_s": bad})}, heads=True)


def batch(output, tasks=None, heads=None):
    b = SimpleNamespace(total_seqs_num_prefill=1, total_tokens_num=8192, total_seqs_num=1)
    b.produces_output = lambda: output
    if tasks is not None:
        b.compass_pd_tasks = tasks
    if heads is not None:
        b.compass_pd_heads = heads
    return b


def run_forwards(batches, pool, stage=(1, 4), gil=None):
    clock = [0.0]
    rec = HostDeviceRecurrence(LAWS, (), lambda: clock[0], stage, launch_pool={**pool, "cap": 16},
                               **({"gil_token": gil} if gil is not None else {}))
    out = []
    for b in batches:
        charge = rec.charge(b, 0.05, 0.0)
        out.append((dict(rec.segments), rec.window, rec.pool_tasks, rec.pool_heads))
        clock[0] += charge
    return out


def test_unset_an_entry_with_head_s_prices_as_the_term_alone(clean):
    spans = [(-1.0, 9.0, 4)]
    heads = (0.0, 0.002, 0.01)
    plain = run_forwards([batch(False, spans, heads), batch(True, spans, heads)], TERM)
    withh = run_forwards([batch(False, spans, heads), batch(True, spans, heads)], HTERM)
    assert [(s["W_launch"], w, t, h) for s, w, t, h in plain] == [(s["W_launch"], w, t, h) for s, w, t, h in withh]
    assert all(h is None for *_, h in withh)


def test_on_the_launch_adds_head_s_a_head_of_the_fixed_point(clean):
    clean.setenv(HEADS, "1")
    spans = [(-1.0, 9.0, 4)]
    (seg, window, tasks, n), = run_forwards([batch(False, spans, ())], HTERM)
    base = TERM["W_launch"]["middle"] + TERM["c1_s"] * 4 + TERM["c2_s"] * 16
    assert tasks == 4 and n == 0 and seg["W_launch"] == pytest.approx(base)
    start = 0.001  # prepared = W_pre
    heads = (start - 0.04, start + base - 0.001, start + base + 0.005, start + base + 0.05)
    (seg, window, tasks, n), = run_forwards([batch(False, spans, heads)], HTERM)
    want = fixed_point(base, 0.012, heads, start)
    assert (n, seg["W_launch"]) == (want[0], pytest.approx(want[1])) and n == 3  # the cascade reaches the third
    assert window[1] - window[0] == pytest.approx(seg["W_launch"])
    with pytest.raises(ValueError, match="head_s"):
        run_forwards([batch(False, spans, ())], TERM)


def test_heads_and_the_gil_token_are_refused_together(clean, tmp_path):
    clean.setenv(HEADS, "1")
    law = GilTokenLaw.of({"size_upper": [1, 8], "listener_s": [0.0] * 3, "head": [[[0.0, 0.0]]] * 3, "ready0_s": [0.0] * 3,
                          "steady_s": [0.0] * 3, "credit": {"per_request_s": 0.0, "min_calls": 2}, "h_s": 3e-5,
                          "switch_s": 0.005, "tau_s": None, "n_release": 1000, "waiters": "off", "q_d_s": 3e-5,
                          "base": "lpoolhm4", "ahead_s": 1.0, "activity_s": 10.0})
    with pytest.raises(ValueError, match="GIL token"):
        run_forwards([batch(False, [], ())], HTERM, gil=law)
    host = {"launch_pool": TERM}  # the store's term (lpoolhm4's form): replaced under the switch by the law file's
    cfg = SimpleNamespace(kv_transfer_config={})
    with pytest.raises(ValueError, match="COMPASS_HOST_LAUNCH_POOL"):
        compass_run.host_launch_pool(host, cfg)  # heads without the pool term
    clean.setenv(overrides.LAUNCH_POOL_ENV, "1")
    with pytest.raises(ValueError, match=launch_heads.LAW):
        compass_run.host_launch_pool(host, cfg)  # no law file named
    p = tmp_path / "h1.json"
    p.write_text(json.dumps({"launch_pool": TERM}))
    clean.setenv(launch_heads.LAW, str(p))
    with pytest.raises(ValueError, match="head_s"):
        compass_run.host_launch_pool(host, cfg)  # a file without head_s
    p.write_text(json.dumps({"launch_pool": HTERM, "provenance": "test"}))
    got = compass_run.host_launch_pool(host, cfg)
    assert got["head_s"] == 0.012 and got["cap"] == 16 and got["c1_s"] == TERM["c1_s"]
    clean.delenv(HEADS)
    assert "head_s" not in compass_run.host_launch_pool(host, cfg)  # unset: the store's term, the file unread
    clean.setenv(HEADS, "1")
    clean.setenv(GIL_TOKEN, "1")
    with pytest.raises(ValueError, match="set one"):
        compass_run.host_launch_pool(host, cfg)


class Stage(SimpleNamespace):
    __hash__ = object.__hash__


def stage(cap, heads=True, shift=0.0):
    cls = connector.SimulatedKVConnectorScheduler
    st = Stage(_jobs=[], _queue=DeviceQueue(), _ended=[], _tasks_ended=[], _done_socks={"A": SimpleNamespace(send=lambda *a, **k: None)},
               _latency_s=0.01, _stage=1, _pp_size=4, _serve=ONE, _transfer=[SimpleNamespace(bytes_moved=lambda b: b)] * 4,
               _calls=[], _rt=SimpleNamespace(now=-1.0), _pool_waiting=collections.deque(), _pool_ends=[],
               _pool_floor=-math.inf, _pool_cap=cap, _serial=SendWorkers(cap), _serial_tl=StageTimeline(),
               _serial_l0=-math.inf, _serial_late=0, _call_law=FLAT, _call_gap=True, _call_nic=False, _wire=Wire(),
               _wspans=Wire(), _call_said=False, _nic=NicPS(PS), _gil=None, _heads=HeadTrace(1, shift=shift) if heads else None)
    for name in ("_serve_settle", "_serial_add", "_take_write_requests", "_serve_poll", "pd_heads"):
        setattr(st, name, functools.partial(getattr(cls, name), st))
    st._write_requests = lambda: iter(())
    return cls, st


def test_the_stage_s_heads_are_its_transfers_starts_and_the_waiting_ones_projected(clean):
    cls, st = stage(4)
    cls._serve_take(st, "A", 1, 0.0, 16)  # fills the pool of four: starts at 0.0
    cls._serve_take(st, "A", 2, 0.1, 16)  # waits for it
    assert st._heads.starts == [0.0] and len(st._pool_waiting) == 1
    st._rt.now = 0.2
    handed = st.pd_heads(0.2)
    assert handed[0] == 0.0 and len(handed) in (1, 2)  # the waiting one only where its workers' ends are known
    cls._serve_settle(st, 100.0)
    assert len(st._heads.starts) == 2 and st._heads.starts[1] > 0.1
    free = connector.pd_heads(0.0)  # no traced stage registered in this process
    assert free == ()


class Sock:
    def __init__(self, msgs):
        self.msgs = list(msgs)

    def poll(self, timeout):
        return bool(self.msgs)

    def recv(self):
        return self.msgs.pop(0)


def test_released_requests_not_yet_taken_are_heads_at_their_arrival_and_stay_for_the_take(clean):
    import pickle

    cls, st = stage(16)
    st.is_producer, st._dp_rank, st._peeked = True, 0, {}
    msgs = {"A": [pickle.dumps((7, 64, 0.40, 0)), pickle.dumps((8, 64, 0.10, 0))],  # one transfer: one request a decode rank
            "B": [pickle.dumps((7, 64, 0.40, 0)), pickle.dumps((9, None, 0.3, 0)), pickle.dumps((5, 64, 0.5, 1))]}
    st._socks = {k: Sock(v) for k, v in msgs.items()}
    handed = st.pd_heads(0.2)
    assert handed == (0.2, 0.4)  # 8 arrived before the call: at the call; 7 once; a drop and another DP rank's: none
    assert all(not s.msgs for s in st._socks.values())  # read off the sockets
    assert [m[0] for m in st._peeked["A"]] == [7, 8] and [m[0] for m in st._peeked["B"]] == [7, 9, 5]  # kept for the take
    pl = HeadTrace(1, shift=-90.0)
    st._heads = pl
    st._peeked = {}
    st._socks = {"A": Sock([pickle.dumps((7, 64, 0.40, 0))])}
    assert st.pd_heads(0.2) == () and st._socks["A"].msgs  # the placebo reads nothing ahead


def test_unset_the_stage_keeps_no_heads_and_the_check_refuses_what_it_lacks(clean):
    cls, st = stage(16, heads=False)
    cls._serve_take(st, "A", 1, 0.0, 64)
    assert st._heads is None
    base = dict(is_producer=True, _serve=ONE, _pool_cap=16, _serial=SendWorkers(16), _nic=NicPS(PS), _stage=1)
    assert connector.heads_check(SimpleNamespace(**base)) is None  # unset
    clean.setenv(HEADS, "1")
    assert connector.heads_check(SimpleNamespace(**{**base, "is_producer": False})) is None
    with pytest.raises(ValueError, match=overrides.LAUNCH_POOL_ENV):
        connector.heads_check(SimpleNamespace(**base))
    clean.setenv(overrides.LAUNCH_POOL_ENV, "1")
    with pytest.raises(ValueError, match="SEND_POOL"):
        connector.heads_check(SimpleNamespace(**{**base, "_serial": None}))
    assert isinstance(connector.heads_check(SimpleNamespace(**base)), HeadTrace)
    clean.setenv(GIL_TOKEN, "1")
    with pytest.raises(ValueError, match="set one"):
        connector.heads_check(SimpleNamespace(**base))
    with pytest.raises(ValueError, match="set one"):
        connector.gil_token_check(SimpleNamespace(**base))


# -- the fit -------------------------------------------------------------------------------------------------------------

BASE, C1, C2, A = (0.020, 0.024), 0.001, 0.0008, 0.011


def _record(tmp_path, n_steps=240):
    """Four stages; forward n's stage k launches 2 ms after its entry; w = (n + k) % 6 tasks in service (transfers
    started 100 ms before: no head in the window); on every third forward one transfer starts 2 ms into the launch (a
    head) and on every fifth one 30 ms before it (a head inside the lookback); the launch lasts BASE[kind] + C1 w + C2
    w^2 + A x heads."""
    steps = tmp_path / "steps"
    steps.mkdir()
    rows = {k: [] for k in range(4)}
    writes = {k: [] for k in range(4)}
    t, tid = 100.0, 0
    for n in range(n_steps):
        out = n % 4 == 3
        up = None
        for k in range(4):
            e0 = t + 0.001 * k if up is None else up + 0.0005
            l0 = e0 + 0.002
            w = (n + k) % 6 if n >= 10 else 0
            for _ in range(w):
                writes[k].append((tid, l0 - 0.100, l0 + 0.300))
                tid += 1
            h = 0
            if n >= 10 and n % 3 == 0:
                writes[k] += [(tid, l0 + 0.002, l0 + 0.4)] * 4
                tid += 1
                h += 1
            if n >= 10 and n % 5 == 0:
                writes[k] += [(tid, l0 - 0.030, l0 - 0.010)] * 4  # ended before the launch: a head, no task
                tid += 1
                h += 1
            lab = BASE[int(out)] + C1 * w + C2 * w * w + A * h
            l1 = l0 + lab
            rows[k].append({"step": n, "is_dummy_run": False, "produces_output": out, "t_enter_ns": int(e0 * 1e9),
                            "t_exit_ns": int((l1 + 0.0001) * 1e9), "t_gate_ns": [int(e0 * 1e9), int(e0 * 1e9)],
                            "t_launch_ns": [int(l0 * 1e9), int(l1 * 1e9)], "d_busy_ns": 50_000_000})
            up = l1
        t = up + 0.5
    for k, name in enumerate(["dp0", "pp1.dp0", "pp2.dp0", "pp3.dp0"]):
        (steps / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows[k]))
        (steps / f"{name}.tp0.writes.jsonl").write_text("".join(
            json.dumps({"transfer_id": i, "rdma": [], "t_serve_ns": [int(s * 1e9), int(e * 1e9)]}) + "\n"
            for i, s, e in writes[k]))
    return steps


def test_unset_the_labels_carry_no_heads_and_the_term_no_head_s(tmp_path, clean):
    lab = fit_pool.labels(_record(tmp_path), (0.0, 1e9))
    assert "heads" not in lab
    term, _ = fit_pool.fit({"a": lab}, "mean")
    assert "head_s" not in term


def test_the_heads_fit_counts_each_transfer_once_and_recovers_head_s(tmp_path, clean):
    steps = _record(tmp_path)
    plain = fit_pool.labels(steps, (0.0, 1e9))
    lab = fit_pool.labels(steps, (0.0, 1e9), heads=True)
    for key in plain:
        assert np.array_equal(plain[key], lab[key])
    assert set(lab["heads"].astype(int)) == {0, 1, 2}
    term, report = fit_pool.fit({"a": lab, "b": lab}, "mean")
    assert term["head_s"] == pytest.approx(A, abs=1e-6) and term["c2_s"] == pytest.approx(C2, abs=1e-7)
    assert term["W_launch"]["middle"] == pytest.approx(BASE[0], abs=1e-6) and term["c1_s"] == pytest.approx(C1, abs=1e-6)
    assert report["segments"]["a"]["heads_mean"] == pytest.approx(float(np.mean(lab["heads"])))
    assert launch_pool_entry(term, heads=True)["head_s"] == pytest.approx(A, abs=1e-6)
    with pytest.raises(ValueError, match="alike"):
        fit_pool.fit({"a": lab, "b": plain}, "mean")
    clean.setenv(fit_pool.HEADS_FIT_ENV, "1")
    spec = {"segments": [{"name": "a", "steps": str(steps), "window": [0.0, 1e9]}]}
    assert np.array_equal(fit_pool.of_spec(spec)["a"]["heads"], lab["heads"])


# -- commit 3: the expected unseen heads (head_rate_window_s) --------------------------------------------------------------
from atom.compass.kv.launch_heads import RATE_FIELD, fixed_point_exp, rate_window  # noqa: E402


def test_without_a_rate_the_expectation_is_the_fixed_point_s():
    import random

    rng = random.Random(3)
    for _ in range(200):
        hs = sorted(rng.uniform(0.9, 1.2) for _ in range(rng.randrange(6)))
        base, a = rng.uniform(0.01, 0.1), rng.uniform(0.0, 0.03)
        n, w = fixed_point(base, a, hs, 1.0)
        assert fixed_point_exp(base, a, hs, 1.0, 0.0, 0.97) == (n, w, 0.0)


def test_the_expected_heads_grow_with_the_window_inside_the_fixed_point():
    # no head known: W = 0.02 + 0.01 x 10 x (1.0 + W - 0.97) -> W = 0.023 / 0.9
    n, w, e = fixed_point_exp(0.02, 0.01, (), 1.0, 10.0, 0.97)
    assert n == 0 and w == pytest.approx(0.023 / 0.9) and e == pytest.approx(10.0 * (0.03 + 0.023 / 0.9))
    assert w == pytest.approx(0.02 + 0.01 * e)
    # a call before the lookback: the unseen span starts at start - lookback, not at the call
    n, w, e = fixed_point_exp(0.02, 0.01, (), 1.0, 10.0, 0.5)
    assert e == pytest.approx(10.0 * (HEAD_LOOKBACK_S + w)) and w == pytest.approx(0.02 + 0.01 * e)
    # a known head the expected stretch reaches counts too (the same fixed point)
    base = 0.02
    w0 = fixed_point_exp(base, 0.01, (), 1.0, 10.0, 0.97)[1]
    n, w, e = fixed_point_exp(base, 0.01, (1.0 + w0 - 0.0005,), 1.0, 10.0, 0.97)
    assert n == 1 and w == pytest.approx(0.02 + 0.01 * (1 + e)) and w > w0
    # head_s x lam >= 1: the expectation is taken at W = AHEAD_S, the price stays finite
    n, w, e = fixed_point_exp(0.02, 0.5, (), 1.0, 10.0, 0.97)
    assert math.isfinite(w) and e == pytest.approx(10.0 * (1.0 + launch_heads.AHEAD_S - 0.97))


def test_the_rate_window_field_is_checked():
    assert rate_window(TERM) is None
    assert rate_window({**HTERM, RATE_FIELD: 10.0}) == 10.0
    for bad in (0, -1.0, 61.0, float("inf"), True, "10"):
        with pytest.raises(ValueError, match=RATE_FIELD):
            rate_window({**HTERM, RATE_FIELD: bad})
    assert launch_pool_entry({**HTERM, RATE_FIELD: 10.0}, heads=True)[RATE_FIELD] == 10.0
    assert RATE_FIELD not in launch_pool_entry(HTERM, heads=True)


def test_the_rate_is_the_stage_s_own_past_starts_only():
    tr = HeadTrace(1, rate_window=10.0)
    for t in (0.5, 3.0, 9.0, 9.9, 10.0, 10.5, 30.0):
        tr.start(t)
    tr.hand(10.0)
    assert tr.rate == (10.0, pytest.approx(5 / 10.0))  # [0, 10] holds five; 10.5 and 30 start after the call: not counted
    pl = HeadTrace(1, shift=-5.0, rate_window=2.0)
    for t in (3.5, 4.0, 4.6, 5.2):
        pl.start(t)
    pl.hand(10.0)
    assert pl.rate == (10.0, pytest.approx(3 / 2.0))  # [3, 5] of the shifted past: 3.5, 4.0, 4.6
    assert HeadTrace(1).hand(10.0) == () and HeadTrace(1).rate is None


def test_the_calibration_line_logs_handed_plus_expected_against_realized():
    lines = []
    tr = HeadTrace(2, log=lambda fmt, *a: lines.append(fmt % a), rate_window=10.0)
    for t in (1.0, 3.0, 9.95):
        tr.start(t)
    tr.hand(10.0)  # lam = 0.3 / s; handed (9.95,)
    tr.start(10.02)  # unseen at the call: realized in the window
    tr.priced((10.0, 10.05), 10.06)
    tr.tick(22.0)
    exp = 0.3 * (10.05 - 10.0)
    assert len(lines) == 1 and "realized 2 handed 1 late 1 early 0" in lines[0]
    assert f"expected {exp:.3f}" in lines[0] and f"mean {1 + exp - 2:.4f}" in lines[0] and lines[0].endswith(">1 0/1/0/0/0")


def test_without_the_field_a_handed_rate_changes_nothing_and_with_it_the_rate_is_needed(clean):
    clean.setenv(HEADS, "1")
    spans = [(-1.0, 9.0, 4)]
    heads = (0.0, 0.002, 0.03)
    b = batch(False, spans, heads)
    b.compass_pd_head_rate = (0.0, 25.0)
    plain = run_forwards([batch(False, spans, heads)], HTERM)
    rated = run_forwards([b], HTERM)
    assert [(s["W_launch"], w, t, h) for s, w, t, h in plain] == [(s["W_launch"], w, t, h) for s, w, t, h in rated]
    (seg, window, tasks, n), = run_forwards([b], {**HTERM, RATE_FIELD: 10.0})
    base = TERM["W_launch"]["middle"] + TERM["c1_s"] * 4 + TERM["c2_s"] * 16
    want = fixed_point_exp(base, 0.012, heads, 0.001, 25.0, 0.0)
    assert (n, seg["W_launch"]) == (want[0], pytest.approx(want[1])) and seg["W_launch"] > plain[0][0]["W_launch"]
    with pytest.raises(ValueError, match="head rate"):
        run_forwards([batch(False, spans, heads)], {**HTERM, RATE_FIELD: 10.0})
