# SPDX-License-Identifier: MIT
"""``COMPASS_HOST_LAUNCH_PA=1`` (#3720 item 45): a P stage's launch priced by the host entry's ``launch_pa``
(`overrides.LAUNCH_PA`), its kind's constant plus a price times the share of the launch's base window
``[l0, l0 + window_s]`` during which a P->D RDMA call runs on the stage's NIC, ``l0`` the launch's start; the calls
are the serving connector's logged and asked-ahead ones and those of the write requests released to it and not yet
taken (`connector.pd_calls_peek`), handed to the runner as ``compass_pd_calls_all``; fitted only under
``COMPASS_FIT_HOST_LAUNCH_PA`` (`atom.compass.fit.launch_pd.fit_pa`). Unset, nothing changes."""

import json
import math
import pickle
from types import SimpleNamespace

import numpy as np
import pytest

from atom.compass import run as compass_run
from atom.compass.fit import launch_pd as fit_pd
from atom.compass.kv import connector
from atom.compass.kv.transfer import DeviceQueue, ServeModel, StageServe
from atom.compass.runner import overrides
from atom.compass.runner.overrides import (
    LAUNCH_PA,
    LAUNCH_PD,
    HostDeviceRecurrence,
    covered_share,
    launch_pa_entry,
)

LAWS = {
    "middle": {"E": [0.0, 0.0, 0.0], "W_pre": [0.001, 0.0, 0.0], "W_launch": [0.0247, 0.0, 0.0], "W_recv": [0.0, 0.0, 0.0]},
    "prefill": {"E": [0.0, 0.0, 0.0], "W_pre": [0.0013, 0.0, 0.0], "W_launch": [0.0226, 0.0, 0.0],
                "W_post": [0.0001, 0.0, 0.0], "W_recv": [0.0, 0.0, 0.0]},
}
TERM = {"W_launch": {"middle": 0.031, "prefill": 0.025}, "coef_s": 0.076, "window_s": 0.05, "centring": "mean"}
PD_TERM = {"W_launch": {"middle": 0.021, "prefill": 0.0225}, "coef_s": 0.0066, "cap": 8, "centring": "median"}


def batch(output: bool, calls=None, meta=None, tokens=8192):
    b = SimpleNamespace(total_seqs_num_prefill=1, total_tokens_num=tokens, total_seqs_num=1)
    b.produces_output = lambda: output
    if calls is not None:
        b.compass_pd_calls_all = calls
    if meta is not None:
        b.compass_pp_host = (0.0, meta)
    return b


def run_forwards(batches, launch_pa=None, stage=(1, 4), skip=(), launch_pd=None):
    clock = [0.0]
    rec = HostDeviceRecurrence(LAWS, skip, lambda: clock[0], stage, launch_pd=launch_pd, launch_pa=launch_pa)
    out = []
    for b in batches:
        charge = rec.charge(b, 0.05, 0.0)
        out.append((dict(rec.segments), rec.window, rec.pd_share, charge))
        clock[0] += charge
    return out


# -- the switch ---------------------------------------------------------------------


def test_the_switch_reads_the_environment_and_both_sides_name_it_alike(monkeypatch):
    assert connector.HOST_LAUNCH_PA == overrides.LAUNCH_PA_ENV
    for env in (overrides.LAUNCH_PA_ENV, overrides.LAUNCH_PD_ENV, connector.DEVICE_CONTEND_PD):
        monkeypatch.delenv(env, raising=False)
    assert not overrides.launch_pa_on() and not connector.launch_pa_on() and not connector.pd_calls_on()
    monkeypatch.setenv(overrides.LAUNCH_PA_ENV, "1")
    assert overrides.launch_pa_on() and connector.launch_pa_on() and connector.pd_calls_on()
    monkeypatch.setenv(overrides.LAUNCH_PA_ENV, "0")
    assert not overrides.launch_pa_on() and not connector.pd_calls_on()


def test_a_run_takes_the_term_only_with_the_switch_on_and_never_beside_the_count(monkeypatch):
    host = {"laws": LAWS, LAUNCH_PA: TERM, LAUNCH_PD: PD_TERM}
    monkeypatch.delenv(overrides.LAUNCH_PA_ENV, raising=False)
    monkeypatch.delenv(overrides.LAUNCH_PD_ENV, raising=False)
    assert compass_run.host_launch_pa(host) is None  # off: the field is not read
    monkeypatch.setenv(overrides.LAUNCH_PA_ENV, "1")
    assert compass_run.host_launch_pa(host) == TERM
    with pytest.raises(ValueError, match="do not state"):
        compass_run.host_launch_pa({"laws": LAWS})
    monkeypatch.setenv(overrides.LAUNCH_PD_ENV, "1")
    with pytest.raises(ValueError, match="both price"):
        compass_run.host_launch_pa(host)
    with pytest.raises(ValueError, match="not both"):
        HostDeviceRecurrence(LAWS, (), lambda: 0.0, (1, 4), launch_pd=PD_TERM, launch_pa=TERM)


def test_a_run_file_s_host_entry_may_state_the_term_as_a_run_reads_it():
    compass_run._check_host("run_file.json", {"laws": LAWS, LAUNCH_PA: TERM})
    compass_run._check_host("run_file.json", {"laws": LAWS, LAUNCH_PA: TERM, LAUNCH_PD: PD_TERM})
    with pytest.raises(ValueError, match="window_s"):
        compass_run._check_host("run_file.json", {"laws": LAWS, LAUNCH_PA: {**TERM, "window_s": 0}})


def test_the_term_is_refused_unless_well_formed():
    assert launch_pa_entry(TERM) == {"W_launch": TERM["W_launch"], "coef_s": TERM["coef_s"], "window_s": 0.05}
    for bad in ({**TERM, "window_s": 0}, {**TERM, "window_s": -0.05}, {**TERM, "window_s": True}, {**TERM, "coef_s": -1e-3},
                {**TERM, "coef_s": True}, {**TERM, "W_launch": {"mystery": 0.02}}, {**TERM, "W_launch": {}},
                {**TERM, "W_launch": {"middle": -1.0}}, [1, 2]):
        with pytest.raises(ValueError):
            launch_pa_entry(bad)


def test_the_covered_share_is_the_union_s_share_of_the_window():
    assert covered_share([], 0.0, 1.0) == 0.0
    assert covered_share([(0.2, 0.4)], 0.0, 1.0) == pytest.approx(0.2)
    assert covered_share([(0.2, 0.4), (0.3, 0.5), (0.3, 0.35)], 0.0, 1.0) == pytest.approx(0.3)  # overlaps count once
    assert covered_share([(-1.0, 0.1), (0.9, 5.0)], 0.0, 1.0) == pytest.approx(0.2)  # clipped to the window
    assert covered_share([(-1.0, 5.0)] * 7, 0.0, 1.0) == pytest.approx(1.0)  # however many: covered is covered
    assert covered_share([(1.0, 2.0), (-1.0, 0.0)], 0.0, 1.0) == 0.0
    assert covered_share([(0.0, 1.0)], 1.0, 1.0) == 0.0


# -- the recurrence -------------------------------------------------------------------


def test_without_the_term_a_launch_is_the_law_s_and_no_share_is_kept():
    for seg, window, share, _ in run_forwards([batch(False, [(0.0, 9.0)]), batch(True, [(0.0, 9.0)])]):
        assert share is None
        assert math.isclose(window[1] - window[0], seg["W_launch"])
    assert run_forwards([batch(False, [(0.0, 9.0)])])[0][0]["W_launch"] == pytest.approx(0.0247)


def test_the_term_prices_the_covered_share_of_the_base_window():
    # prepared = W_pre = 0.001; window [0.001, 0.051]; a call covers [0.001, 0.026] -> half of it
    (seg, window, share, _), = run_forwards([batch(False, [(-1.0, 0.026), (0.010, 0.020)])], launch_pa=TERM)
    assert share == pytest.approx(0.5)
    assert seg["W_launch"] == pytest.approx(0.031 + 0.076 * 0.5)
    assert window[1] - window[0] == pytest.approx(seg["W_launch"])
    (seg, _, share, _), = run_forwards([batch(True, [])], launch_pa=TERM)
    assert share == 0.0 and seg["W_launch"] == pytest.approx(0.025)
    (seg, _, share, _), = run_forwards([batch(True, [(-1.0, 9.0)] * 5)], launch_pa=TERM)
    assert share == pytest.approx(1.0) and seg["W_launch"] == pytest.approx(0.025 + 0.076)


def test_a_later_stage_s_window_starts_once_the_stage_before_s_metadata_is_in():
    calls = [(0.200, 0.225)]  # runs only after the metadata, 0.2 s in
    (seg, window, share, _), = run_forwards([batch(False, calls, meta=0.200)], launch_pa=TERM)
    assert share == pytest.approx(0.5)  # [0.2, 0.25] half covered, though prepared was at 0.001
    assert window[0] == pytest.approx(0.200)
    (seg, _, share, _), = run_forwards([batch(False, calls)], launch_pa=TERM)  # no metadata wait
    assert share == 0.0


def test_a_kind_the_term_states_no_constant_for_keeps_its_law_and_a_skip_stays_unpriced():
    (seg, _, share, _), = run_forwards([batch(False, [(-1.0, 10.0)])], launch_pa={**TERM, "W_launch": {"prefill": 0.025}})
    assert share is None and seg["W_launch"] == pytest.approx(0.0247)
    (seg, _, share, _), = run_forwards([batch(False, [(-1.0, 10.0)])], launch_pa=TERM, skip=("W_launch",))
    assert share == pytest.approx(1.0) and seg["W_launch"] == 0.0


def test_the_term_reads_only_the_peeked_calls_not_the_device_term_s():
    b = batch(False, [])
    b.compass_pd_calls = [(-1.0, 10.0)]  # the count's and the device term's list
    (seg, _, share, _), = run_forwards([b], launch_pa=TERM)
    assert share == 0.0 and seg["W_launch"] == pytest.approx(0.031)


# -- the peek -------------------------------------------------------------------------

SERVE = ServeModel(chunk_bytes=4, call_bandwidth_bytes_per_s=2.0, call_s=0.1, gather_s=0.5, gather_one_s=0.0,
                   stagger_s=0.0, device_wait=0.0, writes=2)


class FakeSock:
    """A socket whose messages are all released."""

    def __init__(self, msgs):
        self.q = [pickle.dumps(m) for m in msgs]

    def poll(self, timeout):
        return bool(self.q)

    def recv(self):
        return self.q.pop(0)


def stage_with(socks, jobs=(), calls=()):
    cls = connector.SimulatedKVConnectorScheduler
    st = SimpleNamespace(_calls=list(calls), _jobs=list(jobs), _queue=DeviceQueue(), _serve=SERVE, is_producer=True,
                         _socks=socks, _peeked={}, _dp_rank=0, _stage=1,
                         _transfer={1: SimpleNamespace(bytes_moved=lambda blocks: 4 * blocks)})
    st.pd_calls = lambda now: cls.pd_calls(st, now)
    return st


def test_the_peek_hands_a_released_untaken_request_s_calls_and_takes_nothing():
    cls = connector.SimulatedKVConnectorScheduler
    # pair A: a 16-byte write (4 blocks x 4 bytes) that arrived at 2.0; pair B: a drop (blocks None) and a chunked read
    socks = {"A": FakeSock([(7, 4, 2.0, 0)]), "B": FakeSock([(8, None, 2.0, 0), (9, 3, 2.0, 0, True)])}
    st = stage_with(socks)
    assert cls.pd_calls(st, 2.5) == []  # untaken: the count never saw it
    got = cls.pd_calls_peek(st, 2.5)
    lone = StageServe(SERVE, 2.0, 16).spans_ahead(2.5 + connector.PD_CALLS_AHEAD_S, DeviceQueue())
    assert sorted(got) == sorted(c for c in lone if c[1] > 2.5) and got
    assert st._jobs == [] and not any(s.q for s in socks.values())  # read off the sockets, nothing taken
    assert sorted(cls.pd_calls_peek(st, 2.5)) == sorted(got)  # a second peek hands the same, holds nothing twice
    assert sum(len(v) for v in st._peeked.values()) == 3


def test_a_take_after_a_peek_reads_each_pair_s_requests_in_the_order_sent():
    cls = connector.SimulatedKVConnectorScheduler
    socks = {"A": FakeSock([(1, 4, 1.0, 0), (2, 4, 1.5, 0)]), "B": FakeSock([(3, 4, 1.2, 0)])}
    st = stage_with(socks)
    cls.pd_calls_peek(st, 1.6)
    socks["A"].q.append(pickle.dumps((4, 4, 1.7, 0)))  # arrives after the peek
    got = list(cls._write_requests(st))
    assert [(p, m[0]) for p, m in got] == [("A", 1), ("A", 2), ("A", 4), ("B", 3)]  # as without the peek
    assert st._peeked == {} and list(cls._write_requests(st)) == []


def test_without_a_peek_the_requests_read_as_before():
    cls = connector.SimulatedKVConnectorScheduler
    st = stage_with({"A": FakeSock([(1, 4, 1.0, 0)]), "B": FakeSock([(3, 4, 1.2, 0)])})
    assert [(p, m[0]) for p, m in cls._write_requests(st)] == [("A", 1), ("B", 3)]


def test_the_peek_of_a_stage_serving_nothing_is_its_count():
    cls = connector.SimulatedKVConnectorScheduler
    st = stage_with({"A": FakeSock([(1, 4, 1.0, 0)])}, calls=[(0.0, 9.0)])
    st._serve = None
    assert cls.pd_calls_peek(st, 1.0) == [(0.0, 9.0)]
    assert st._socks["A"].q  # untouched
    class Fake:  # the module function asks each serving stage
        def pd_calls_peek(self, now):
            return [(now, now + 1.0)]

    fake = Fake()
    connector._SERVING.add(fake)
    try:
        assert (7.0, 8.0) in connector.pd_calls_peek(7.0)
    finally:
        connector._SERVING.discard(fake)


# -- the fit --------------------------------------------------------------------------

BASE, COEF = {0: 0.020, 1: 0.023}, 0.040


def _record(tmp_path, n_steps=60):
    """Four stages; stage k's forward n launches after stage k-1's ends; one call on its NIC covers the first
    d of its launch's base window, d = 5 ms x ((n + k) % 6); its launch lasts BASE[kind] + COEF x d / WINDOW_S."""
    steps = tmp_path / "steps"
    steps.mkdir()
    rows = {k: [] for k in range(4)}
    calls = {k: [] for k in range(4)}
    t = 100.0
    for n in range(n_steps):
        out = n % 4 == 3
        up = None
        for k in range(4):
            e0 = t + 0.001 * k if up is None else up + 0.0005
            l0 = e0 + 0.002
            d = 0.005 * ((n + k) % 6) if n >= 10 else 0.0
            if d:
                calls[k] += [(l0 - 0.001, l0 + d), (l0, l0 + d / 2)]  # overlapping calls count once
            lab = BASE[int(out)] + COEF * d / fit_pd.WINDOW_S
            l1 = l0 + lab
            rows[k].append({"step": n, "is_dummy_run": False, "produces_output": out, "t_enter_ns": int(e0 * 1e9),
                            "t_exit_ns": int((l1 + 0.0001) * 1e9), "t_gate_ns": [int(e0 * 1e9), int(e0 * 1e9)],
                            "t_launch_ns": [int(l0 * 1e9), int(l1 * 1e9)], "d_busy_ns": 50_000_000})
            up = l1
        t = up + 0.2
    for k, name in enumerate(["dp0", "pp1.dp0", "pp2.dp0", "pp3.dp0"]):
        (steps / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows[k]))
        (steps / f"{name}.tp0.writes.jsonl").write_text("".join(
            json.dumps({"rdma": [[int(s * 1e9), int(e * 1e9), 8386560]]}) + "\n" for s, e in calls[k]))
    return steps


def test_the_fit_switch_names_a_centring(monkeypatch):
    monkeypatch.delenv(fit_pd.FIT_PA_ENV, raising=False)
    assert fit_pd.centring(fit_pd.FIT_PA_ENV) is None
    monkeypatch.setenv(fit_pd.FIT_PA_ENV, "mean")
    assert fit_pd.centring(fit_pd.FIT_PA_ENV) == "mean"
    monkeypatch.setenv(fit_pd.FIT_PA_ENV, "trimmed")
    with pytest.raises(ValueError):
        fit_pd.centring(fit_pd.FIT_PA_ENV)


def test_labels_carry_the_covered_share(tmp_path):
    lab = fit_pd.labels(_record(tmp_path), (0.0, 1e9))
    want = np.array([BASE[int(k)] for k in lab["kind"]]) + COEF * lab["share"]
    assert np.allclose(lab["label"], want, atol=2e-9)
    assert lab["share"].max() == pytest.approx(0.5) and lab["share"].min() == 0.0
    assert set(np.round(lab["share"], 6)) == {0.0, 0.1, 0.2, 0.3, 0.4, 0.5}


def test_the_fit_recovers_the_term_under_both_centrings_and_the_count_s_fit_is_as_before(tmp_path):
    lab = fit_pd.labels(_record(tmp_path), (0.0, 1e9))
    for how in fit_pd.CENTRINGS:
        term, report = fit_pd.fit_pa({"a": lab, "b": lab}, how)
        assert term["W_launch"]["middle"] == pytest.approx(BASE[0], abs=1e-6)
        assert term["W_launch"]["prefill"] == pytest.approx(BASE[1], abs=1e-6)
        assert term["coef_s"] == pytest.approx(COEF, abs=1e-6)
        assert term["window_s"] == fit_pd.WINDOW_S and term["centring"] == how
        assert report["segments"]["a"]["mae_s"] == pytest.approx(0.0, abs=1e-6)
        launch_pa_entry(term)
    with pytest.raises(ValueError):
        fit_pd.fit_pa({"a": lab}, "trimmed")
    with pytest.raises(ValueError):
        fit_pd.fit_pa({"a": lab}, "mean", window_s=0.025)
    pd_term, _ = fit_pd.fit({"a": lab}, "mean")  # the count's fit reads its own column
    assert set(pd_term) == {"W_launch", "coef_s", "cap", "centring"}
