# SPDX-License-Identifier: MIT
"""``COMPASS_HOST_LAUNCH_PD=1`` (#3720 item 41): a P stage's launch priced by the host entry's ``launch_pd``
(`overrides.LAUNCH_PD`), its kind's constant plus a price for each P->D RDMA call in flight on the stage's NIC at the
launch's start (the serving connector's `StageServe.log`, handed to the runner as ``compass_pd_calls``), fitted only
under ``COMPASS_FIT_HOST_LAUNCH_PD`` (`atom.compass.fit.launch_pd`). Unset, nothing changes."""

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from atom.compass import run as compass_run
from atom.compass.fit import launch_pd as fit_pd
from atom.compass.kv import connector, transfer
from atom.compass.kv.transfer import DeviceQueue, ServeModel, StageServe, settle_shared
from atom.compass.runner import overrides
from atom.compass.runner.overrides import LAUNCH_PD, HostDeviceRecurrence, launch_pd_entry

LAWS = {
    "middle": {"E": [0.0, 0.0, 0.0], "W_pre": [0.001, 0.0, 0.0], "W_launch": [0.0247, 0.0, 0.0], "W_recv": [0.0, 0.0, 0.0]},
    "prefill": {"E": [0.0, 0.0, 0.0], "W_pre": [0.0013, 0.0, 0.0], "W_launch": [0.0226, 0.0, 0.0],
                "W_post": [0.0001, 0.0, 0.0], "W_recv": [0.0, 0.0, 0.0]},
}
TERM = {"W_launch": {"middle": 0.021, "prefill": 0.0225}, "coef_s": 0.0066, "cap": 8, "centring": "median"}


def batch(output: bool, calls=None, tokens=8192):
    b = SimpleNamespace(total_seqs_num_prefill=1, total_tokens_num=tokens, total_seqs_num=1)
    b.produces_output = lambda: output
    if calls is not None:
        b.compass_pd_calls = calls
    return b


def run_forwards(batches, launch_pd=None, stage=(1, 4), skip=()):
    clock = [0.0]
    rec = HostDeviceRecurrence(LAWS, skip, lambda: clock[0], stage, launch_pd=launch_pd)
    out = []
    for b in batches:
        charge = rec.charge(b, 0.05, 0.0)
        out.append((dict(rec.segments), rec.window, rec.pd_calls, charge))
        clock[0] += charge
    return out


# -- the switch ---------------------------------------------------------------------


def test_the_switch_reads_the_environment_and_both_sides_name_it_alike(monkeypatch):
    assert connector.HOST_LAUNCH_PD == overrides.LAUNCH_PD_ENV
    monkeypatch.delenv(overrides.LAUNCH_PD_ENV, raising=False)
    assert not overrides.launch_pd_on() and not connector.launch_pd_on()
    monkeypatch.setenv(overrides.LAUNCH_PD_ENV, "1")
    assert overrides.launch_pd_on() and connector.launch_pd_on()
    monkeypatch.setenv(overrides.LAUNCH_PD_ENV, "0")
    assert not overrides.launch_pd_on() and not connector.launch_pd_on()


def test_a_run_takes_the_term_only_with_the_switch_on(monkeypatch):
    host = {"laws": LAWS, LAUNCH_PD: TERM}
    monkeypatch.delenv(overrides.LAUNCH_PD_ENV, raising=False)
    assert compass_run.host_launch_pd(host) is None  # off: the field is not read
    monkeypatch.setenv(overrides.LAUNCH_PD_ENV, "1")
    assert compass_run.host_launch_pd(host) == TERM
    with pytest.raises(ValueError, match="do not state"):
        compass_run.host_launch_pd({"laws": LAWS})


def test_a_run_file_s_host_entry_may_state_the_term_as_a_run_reads_it():
    compass_run._check_host("run_file.json", {"laws": LAWS})
    compass_run._check_host("run_file.json", {"laws": LAWS, LAUNCH_PD: TERM})
    with pytest.raises(ValueError, match="cap"):
        compass_run._check_host("run_file.json", {"laws": LAWS, LAUNCH_PD: {**TERM, "cap": 0}})
    with pytest.raises(ValueError, match="host is"):
        compass_run._check_host("run_file.json", {"laws": LAWS, "launch_mystery": TERM})


def test_the_term_is_refused_unless_well_formed():
    assert launch_pd_entry(TERM) == {"W_launch": TERM["W_launch"], "coef_s": TERM["coef_s"], "cap": 8}
    for bad in ({**TERM, "cap": 0}, {**TERM, "cap": 2.5}, {**TERM, "cap": True}, {**TERM, "coef_s": -1e-3},
                {**TERM, "W_launch": {"mystery": 0.02}}, {**TERM, "W_launch": {}}, {**TERM, "W_launch": {"middle": -1.0}},
                [1, 2]):
        with pytest.raises(ValueError):
            launch_pd_entry(bad)


# -- the recurrence -------------------------------------------------------------------


def test_without_the_term_a_launch_is_the_law_s_and_no_count_is_kept():
    for seg, window, n, _ in run_forwards([batch(False, [(0.0, 9.0)]), batch(True, [(0.0, 9.0)])]):
        assert n is None
        assert math.isclose(window[1] - window[0], seg["W_launch"])
    assert run_forwards([batch(False)])[0][0]["W_launch"] == pytest.approx(0.0247)


def test_the_term_prices_each_call_in_flight_at_the_launch_start():
    calls = [(-1.0, 10.0), (-1.0, 10.0), (5.0, 6.0)]  # two span the first launch, one starts later
    (seg, window, n, _), = run_forwards([batch(False, calls)], launch_pd=TERM)
    assert n == 2
    assert seg["W_launch"] == pytest.approx(0.021 + 2 * 0.0066)
    assert window[1] - window[0] == pytest.approx(seg["W_launch"])
    (seg, _, n, _), = run_forwards([batch(True, [])], launch_pd=TERM)
    assert n == 0 and seg["W_launch"] == pytest.approx(0.0225)


def test_a_call_ending_at_the_launch_start_is_not_in_flight_and_the_count_is_capped():
    (seg, window, n, _), = run_forwards([batch(False, [(-1.0, 0.001)])], launch_pd=TERM)  # prepared = W_pre = 0.001
    assert n == 0
    many = [(-1.0, 10.0)] * 20
    (seg, _, n, _), = run_forwards([batch(False, many)], launch_pd=TERM)
    assert n == 8 and seg["W_launch"] == pytest.approx(0.021 + 8 * 0.0066)


def test_a_kind_the_term_states_no_constant_for_keeps_its_law():
    term = {**TERM, "W_launch": {"prefill": 0.0225}}
    (seg, _, n, _), = run_forwards([batch(False, [(-1.0, 10.0)])], launch_pd=term)
    assert n is None and seg["W_launch"] == pytest.approx(0.0247)


def test_a_skipped_launch_stays_unpriced():
    (seg, _, n, _), = run_forwards([batch(False, [(-1.0, 10.0)])], launch_pd=TERM, skip=("W_launch",))
    assert n == 1 and seg["W_launch"] == 0.0


def test_the_term_holds_on_the_head_and_on_one_stage():
    for stage in ((0, 4), None):
        (seg, _, n, _), = run_forwards([batch(False, [(-1.0, 10.0)])], launch_pd=TERM, stage=stage)
        assert n == 1 and seg["W_launch"] == pytest.approx(0.021 + 0.0066)


# -- the serving stage's calls --------------------------------------------------------

SERVE = ServeModel(chunk_bytes=4, call_bandwidth_bytes_per_s=2.0, call_s=0.1, gather_s=0.5, gather_one_s=0.0,
                   stagger_s=0.0, device_wait=0.0, writes=2)


def test_a_stage_serve_logs_each_call_s_rdma_span_and_prices_alike():
    plain, logged = StageServe(SERVE, 1.0, 16), StageServe(SERVE, 1.0, 16)
    assert plain.log is None
    logged.log = []
    for job in (plain, logged):
        while job.advance(1e9, DeviceQueue()) is None:
            pass
    assert plain.done == logged.done
    # 16 bytes = 2 writes x 2 calls of 4 bytes; the first call of each waits the gather (0.5 s)
    assert np.allclose(sorted(logged.log), [(1.5, 3.6), (1.5, 3.6), (3.6, 5.7), (3.6, 5.7)])


def test_shared_calls_log_their_spans_too():
    a, b = StageServe(SERVE, 0.0, 8), StageServe(SERVE, 0.0, 8)
    a.log, b.log = [], []
    settle_shared([a, b], 1e9, DeviceQueue())
    assert len(a.log) == len(b.log) == 2
    assert all(e > s for s, e in a.log + b.log)


def test_spans_ahead_are_the_spans_the_calls_get_once_decided():
    serve = ServeModel(chunk_bytes=4, call_bandwidth_bytes_per_s=2.0, call_s=0.1, gather_s=0.5, gather_one_s=0.2,
                       stagger_s=0.3, device_wait=0.5, writes=2)
    queue = DeviceQueue()
    queue.add(0.0, 0.5, 0.5, 3.0)  # a forward whose device runs past the first asks
    seen, later = StageServe(serve, 1.0, 40), StageServe(serve, 1.0, 40)
    later.log = []
    ahead = seen.spans_ahead(1e9, queue)
    assert seen.log is None and seen.done is None and seen.writes[0][1] == 20.0  # nothing decided
    while later.advance(1e9, queue) is None:
        pass
    assert np.allclose(sorted(ahead), sorted(later.log))
    part = StageServe(serve, 1.0, 40).spans_ahead(4.0, queue)  # only the calls asked by 4.0
    assert 0 < len(part) < len(ahead)
    assert all(any(np.allclose(c, a) for a in ahead) for c in part)
    assert later.spans_ahead(1e9, queue) == []  # done: nothing ahead


def test_the_connector_hands_the_calls_in_flight_and_forgets_the_ended(monkeypatch):
    stage = SimpleNamespace(_calls=[(0.0, 1.0), (0.5, 3.0), (2.0, 4.0)], _jobs=[], _queue=DeviceQueue())
    assert connector.SimulatedKVConnectorScheduler.pd_calls(stage, 2.5) == [(0.5, 3.0), (2.0, 4.0)]
    assert stage._calls == [(0.5, 3.0), (2.0, 4.0)]
    # a write asked a call since the stage last decided: it is handed as it will be decided
    job = StageServe(SERVE, 2.0, 16)
    stage._jobs = [(job, None, 7, 1)]
    got = connector.SimulatedKVConnectorScheduler.pd_calls(stage, 2.5)
    assert (2.0 + 0.5, 2.0 + 0.5 + 0.1 + 2.0) in [tuple(np.round(c, 9)) for c in got]
    assert job.done is None and job.writes[0][1] == 8.0
    class Fake:  # a serving stage (the set holds weak references)
        def pd_calls(self, now):
            return [(now, now + 1.0)]

    fake = Fake()
    connector._SERVING.add(fake)
    try:
        assert (7.0, 8.0) in connector.pd_calls(7.0)
    finally:
        connector._SERVING.discard(fake)


# -- the fit --------------------------------------------------------------------------

BASE, COEF = {0: 0.020, 1: 0.023}, 0.006


def _record(tmp_path, n_steps=60, stall=None, gated=None):
    """Four stages; stage k's forward n launches after stage k-1's ends (no metadata wait); its launch lasts
    BASE[kind] + COEF x the rdma calls in flight on its NIC at its start; every 4th forward is an output one."""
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
            live = (n % 3) + k if n >= 10 else 0
            for _ in range(live):
                calls[k].append((l0 - 0.001, l0 + 0.004))
            lab = BASE[int(out)] + COEF * live
            if stall is not None and (n, k) == stall:
                lab = 1.5
            l1 = l0 + lab
            rows[k].append({"step": n, "is_dummy_run": False, "produces_output": out, "t_enter_ns": int(e0 * 1e9),
                            "t_exit_ns": int((l1 + 0.0001) * 1e9), "t_gate_ns": [int(e0 * 1e9), int(e0 * 1e9)],
                            "t_launch_ns": [int(l0 * 1e9), int(l1 * 1e9)], "d_busy_ns": 50_000_000})
            up = l1
        t = up + 0.05
    if gated is not None:  # stage 1's forward gated-3 ends 5 ms before stage 0's forward `gated` (same label)
        r, own = rows[1][gated - 3], rows[0][gated]["t_launch_ns"][1] - 5_000_000
        lab = r["t_launch_ns"][1] - r["t_launch_ns"][0]
        r["t_launch_ns"] = [own - lab, own]
    names = ["dp0", "pp1.dp0", "pp2.dp0", "pp3.dp0"]
    for k, name in enumerate(names):
        (steps / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows[k]))
        (steps / f"{name}.tp0.writes.jsonl").write_text("".join(
            json.dumps({"rdma": [[int(s * 1e9), int(e * 1e9), 8386560]]}) + "\n" for s, e in calls[k]))
    return steps


def test_the_fit_switch_names_a_centring(monkeypatch):
    monkeypatch.delenv(fit_pd.FIT_ENV, raising=False)
    assert fit_pd.centring() is None
    for how in fit_pd.CENTRINGS:
        monkeypatch.setenv(fit_pd.FIT_ENV, how)
        assert fit_pd.centring() == how
    monkeypatch.setenv(fit_pd.FIT_ENV, "trimmed")
    with pytest.raises(ValueError):
        fit_pd.centring()


def test_labels_are_the_launch_s_own_part_with_its_calls(tmp_path):
    steps = _record(tmp_path)
    lab = fit_pd.labels(steps, (0.0, 1e9))
    # each stage drops its first SKIP_LINES lines
    assert len(lab["label"]) == 4 * (60 - fit_pd.SKIP_LINES)
    want = np.array([BASE[int(k)] for k in lab["kind"]]) + COEF * lab["calls"]
    assert np.allclose(lab["label"], want, atol=2e-9)
    assert lab["calls"].max() == 5


def test_labels_cut_stalls_the_forward_after_the_ring_held_and_the_window(tmp_path):
    steps = _record(tmp_path, stall=(30, 2), gated=40)
    lab = fit_pd.labels(steps, (0.0, 1e9))
    per = {k: int(np.sum(lab["stage"] == k)) for k in range(4)}
    assert per[0] == 60 - fit_pd.SKIP_LINES - 1  # the ring-held forward 40
    assert per[2] == 60 - fit_pd.SKIP_LINES - 2  # the stall and the forward after it
    assert per[3] == 60 - fit_pd.SKIP_LINES
    assert lab["label"][lab["stage"] != 2].max() < 1.0 and lab["label"].max() < 1.0
    rows = [json.loads(l) for l in open(steps / "dp0.jsonl")]
    t20 = rows[20]["t_enter_ns"] / 1e9
    assert len(fit_pd.labels(steps, (0.0, t20))["label"]) < len(lab["label"]) / 2


def test_the_fit_recovers_the_term_under_both_centrings(tmp_path):
    lab = fit_pd.labels(_record(tmp_path), (0.0, 1e9))
    for how in fit_pd.CENTRINGS:
        term, report = fit_pd.fit({"a": lab, "b": lab}, how)
        assert term["W_launch"]["middle"] == pytest.approx(BASE[0], abs=1e-6)
        assert term["W_launch"]["prefill"] == pytest.approx(BASE[1], abs=1e-6)
        assert term["coef_s"] == pytest.approx(COEF, abs=1e-6)
        assert term["cap"] == fit_pd.CAP and term["centring"] == how
        assert report["segments"]["a"]["mae_s"] == pytest.approx(0.0, abs=1e-6)
        launch_pd_entry(term)


def test_the_centrings_differ_on_a_tail(tmp_path):
    lab = fit_pd.labels(_record(tmp_path), (0.0, 1e9))
    tail = {f: v.copy() for f, v in lab.items()}
    tail["label"][::10] += 0.2  # a rare long launch on every 10th label
    med, _ = fit_pd.fit({"a": tail}, "median")
    mean, _ = fit_pd.fit({"a": tail}, "mean")
    assert med["W_launch"]["middle"] == pytest.approx(BASE[0], abs=2e-3)
    assert mean["W_launch"]["middle"] > med["W_launch"]["middle"] + 0.01
    with pytest.raises(ValueError):
        fit_pd.fit({"a": tail}, "trimmed")
