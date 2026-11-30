# SPDX-License-Identifier: MIT
"""``COMPASS_DEVICE_CONTEND_PD=1`` (#3720 item 42): a P stage's device time priced by the step law's ``contend_pd``
(`overrides.CONTEND_PD`), the law's price plus ``coef_s`` for each P->D RDMA call in flight on the stage's NIC at the
forward's device start (the serving connector's calls, handed to the runner as ``compass_pd_calls``), fitted only
under ``COMPASS_FIT_DEVICE_CONTEND`` (`atom.compass.fit.device_contend`). Unset, nothing changes."""

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from atom.compass import run as compass_run
from atom.compass.fit import device_contend as fit_dc
from atom.compass.kv import connector
from atom.compass.runner import overrides
from atom.compass.runner.overrides import CONTEND_PD, HostDeviceRecurrence, contend_pd_entry

LAWS = {
    "middle": {"E": [0.0, 0.0, 0.0], "W_pre": [0.001, 0.0, 0.0], "W_launch": [0.0247, 0.0, 0.0], "W_recv": [0.0, 0.0, 0.0]},
    "prefill": {"E": [0.0, 0.0, 0.0], "W_pre": [0.0013, 0.0, 0.0], "W_launch": [0.0226, 0.0, 0.0],
                "W_post": [0.0001, 0.0, 0.0], "W_recv": [0.0, 0.0, 0.0]},
}
TERM = {"coef_s": 0.00093, "cap": 8, "centring": "median"}
LAUNCH = {"W_launch": {"middle": 0.021, "prefill": 0.0225}, "coef_s": 0.0066, "cap": 8, "centring": "median"}


def batch(output: bool, calls=None, tokens=8192):
    b = SimpleNamespace(total_seqs_num_prefill=1, total_tokens_num=tokens, total_seqs_num=1)
    b.produces_output = lambda: output
    if calls is not None:
        b.compass_pd_calls = calls
    return b


def run_forwards(batches, contend_pd=None, launch_pd=None, stage=(1, 4), device_s=0.05, draft_s=0.0):
    clock = [0.0]
    rec = HostDeviceRecurrence(LAWS, (), lambda: clock[0], stage, launch_pd=launch_pd, contend_pd=contend_pd)
    out = []
    for b in batches:
        charge = rec.charge(b, device_s, draft_s)
        out.append((rec.window, rec.contend, rec.target_end, charge, dict(rec.segments)))
        clock[0] += charge
    return out


# -- the switch ---------------------------------------------------------------------


def test_the_switch_reads_the_environment_and_both_sides_name_it_alike(monkeypatch):
    assert connector.DEVICE_CONTEND_PD == overrides.DEVICE_CONTEND_ENV
    monkeypatch.delenv(overrides.DEVICE_CONTEND_ENV, raising=False)
    monkeypatch.delenv(overrides.LAUNCH_PD_ENV, raising=False)
    assert not overrides.device_contend_on() and not connector.pd_calls_on()
    monkeypatch.setenv(overrides.DEVICE_CONTEND_ENV, "1")
    assert overrides.device_contend_on() and connector.pd_calls_on()
    assert not connector.launch_pd_on()  # the launch term stays off
    monkeypatch.setenv(overrides.DEVICE_CONTEND_ENV, "0")
    assert not overrides.device_contend_on() and not connector.pd_calls_on()
    monkeypatch.setenv(overrides.LAUNCH_PD_ENV, "1")  # the launch term alone still logs the calls
    assert connector.pd_calls_on() and not overrides.device_contend_on()


def test_a_run_takes_the_term_only_with_the_switch_on(monkeypatch):
    law = {"provenance": "x", CONTEND_PD: TERM}
    monkeypatch.delenv(overrides.DEVICE_CONTEND_ENV, raising=False)
    assert compass_run.device_contend_pd(law) is None  # off: the field is not read
    assert compass_run.device_contend_pd(None) is None
    monkeypatch.setenv(overrides.DEVICE_CONTEND_ENV, "1")
    assert compass_run.device_contend_pd(law) == TERM
    with pytest.raises(ValueError, match="does not state"):
        compass_run.device_contend_pd({"provenance": "x"})
    with pytest.raises(ValueError, match="does not state"):
        compass_run.device_contend_pd(None)  # a run priced by no step linear law
    with pytest.raises(ValueError):
        compass_run.device_contend_pd({CONTEND_PD: {**TERM, "cap": 0}})


def test_the_term_is_refused_unless_well_formed():
    assert contend_pd_entry(TERM) == {"coef_s": TERM["coef_s"], "cap": 8}
    for bad in ({**TERM, "cap": 0}, {**TERM, "cap": 2.5}, {**TERM, "cap": True}, {**TERM, "coef_s": -1e-3},
                {**TERM, "coef_s": True}, {"cap": 8}, [1, 2], None):
        with pytest.raises(ValueError):
            contend_pd_entry(bad)


# -- the recurrence -------------------------------------------------------------------


def test_without_the_term_the_device_time_is_the_law_s_and_no_count_is_kept():
    for window, contend, *_ in run_forwards([batch(False, [(-1.0, 9.0)]), batch(True, [(-1.0, 9.0)])]):
        assert contend is None
        assert math.isclose(window[3] - window[2], 0.05)


def test_the_term_off_and_a_batch_without_calls_price_alike():
    plain = run_forwards([batch(False), batch(True), batch(False)])
    priced = run_forwards([batch(False), batch(True), batch(False)], contend_pd=TERM)
    for (w0, c0, t0, ch0, _), (w1, c1, t1, ch1, _) in zip(plain, priced):
        assert c0 is None and c1 == (0, 0.0)
        assert w0 == w1 and t0 == t1 and ch0 == ch1


def test_the_term_prices_each_call_in_flight_at_the_device_start():
    # stage 1 of 4: the device run starts at the launch's start (host = prepared, W_pre 1 ms)
    calls = [(-1.0, 10.0), (-1.0, 10.0), (0.0005, 0.0008), (5.0, 6.0)]  # two span the start, one ended, one later
    (window, contend, target_end, _, _), = run_forwards([batch(False, calls)], contend_pd=TERM)
    assert contend[0] == 2
    assert contend[1] == pytest.approx(2 * TERM["coef_s"])
    assert window[3] - window[2] == pytest.approx(0.05 + 2 * TERM["coef_s"])
    assert target_end == pytest.approx(window[2] + 0.05 + 2 * TERM["coef_s"])


def test_the_calls_are_read_at_the_device_start_not_at_the_launch():
    # the second forward's device run waits for the first's end (0.051 s): a call over [0.03, 0.06) is in flight
    # at its device start, not at its launch start (~0.002 s)
    calls = [(0.03, 0.06)]
    out = run_forwards([batch(False, []), batch(False, calls)], contend_pd=TERM, device_s=0.05)
    (w1, c1, *_), (w2, c2, *_) = out
    assert w2[2] >= w1[3] - 1e-12 and w2[0] < 0.03 <= w2[2] < 0.06
    assert c2 == (1, pytest.approx(TERM["coef_s"]))


def test_a_call_ending_at_the_device_start_is_not_in_flight_and_the_count_is_capped():
    (_, contend, *_), = run_forwards([batch(False, [(-1.0, 0.001)])], contend_pd=TERM)  # device start = 0.001
    assert contend[0] == 0
    (window, contend, *_), = run_forwards([batch(False, [(-1.0, 10.0)] * 20)], contend_pd=TERM)
    assert contend[0] == 8 and window[3] - window[2] == pytest.approx(0.05 + 8 * TERM["coef_s"])


def test_the_draft_follows_the_lengthened_target():
    (window, contend, target_end, _, _), = run_forwards([batch(True, [(-1.0, 10.0)])], contend_pd=TERM, stage=(3, 4),
                                                        draft_s=0.003)
    assert contend[0] == 1
    assert window[3] >= target_end + 0.003 - 1e-12
    assert target_end - window[2] == pytest.approx(0.05 + TERM["coef_s"])


def test_the_term_holds_on_the_head_on_one_stage_and_beside_the_launch_term():
    for stage in ((0, 4), None):
        (window, contend, *_), = run_forwards([batch(False, [(-1.0, 10.0)])], contend_pd=TERM, stage=stage)
        assert contend[0] == 1 and window[3] - window[2] == pytest.approx(0.05 + TERM["coef_s"])
    (window, contend, _, _, seg), = run_forwards([batch(False, [(-1.0, 10.0)])], contend_pd=TERM, launch_pd=LAUNCH)
    assert seg["W_launch"] == pytest.approx(0.021 + 0.0066)  # the launch term prices its own count
    assert contend[0] == 1


# -- the cost line ---------------------------------------------------------------------


def test_the_cost_line_states_the_term_only_when_it_priced():
    src = open(overrides.__file__).read()
    assert '"contend_calls": host.contend[0], "contend_s": host.contend[1]' in src
    assert 'if getattr(host, "contend", None) is not None' in src


# -- the fit ---------------------------------------------------------------------------

LAW = {
    "provenance": "test",
    "prefill": {"coefficients": {"step": 0.010, "tokens": 5e-6}, "short_knee": 2048},
    "stage_prefill": {str(k): {"coefficients": {"step": 0.010, "tokens": 5e-6}, "short_knee": 2048} for k in (1, 2, 3)},
    "warm_steps": [[20]],
}
COEF = 0.002


def _law_price(tok):
    return 0.010 + 5e-6 * tok + 0.0 * max(0, 2048 - tok)


def _record(tmp_path, n_steps=60, paced=None, stall=None):
    """Four stages, one 8192-token request a step; stage k's forward n launches after stage k-1's device end (fed),
    its device busy = the law's price + COEF x the rdma calls in flight on its NIC at its device start."""
    steps = tmp_path / "steps"
    steps.mkdir()
    rows = {k: [] for k in range(4)}
    calls = {k: [] for k in range(4)}
    t = 100.0
    tok = 8192
    last = {k: None for k in range(4)}  # each stage's last device end (its d_gap chain)
    for n in range(n_steps):
        dend = None
        for k in range(4):
            e0 = t if dend is None else dend + 0.002  # input ready past the hop: fed
            l0 = e0 + 0.002
            le = l0 + 0.001
            live = (n % 3) + (k % 2) if n >= 10 else 0
            for _ in range(live):
                calls[k].append((le - 0.001, le + 0.004))
            busy = _law_price(tok) + COEF * live
            l1 = le + 0.010  # launch ends well before the device: not paced
            if paced is not None and (n, k) == paced:
                l1 = le + busy
            if stall is not None and (n, k) == stall:
                l1 = l0 + 1.5
            rows[k].append({"step": n, "is_dummy_run": False, "produces_output": True, "batch": [[n, tok, tok]],
                            "rows": [[tok, tok, False]], "t_enter_ns": int(e0 * 1e9), "t_exit_ns": int(l1 * 1e9),
                            "t_gate_ns": [int(e0 * 1e9), int(e0 * 1e9)], "t_launch_event_ns": int(le * 1e9),
                            "t_launch_ns": [int(l0 * 1e9), int(l1 * 1e9)], "d_busy_ns": int(busy * 1e9),
                            "d_gap_ns": 0 if last[k] is None else int(round((le - last[k]) * 1e9))})
            dend = le + busy
            last[k] = dend
        t = dend + 0.05
    names = ["dp0", "pp1.dp0", "pp2.dp0", "pp3.dp0"]
    for k, name in enumerate(names):
        (steps / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows[k]))
        (steps / f"{name}.tp0.writes.jsonl").write_text("".join(
            json.dumps({"rdma": [[int(s * 1e9), int(e * 1e9), 8386560]]}) + "\n" for s, e in calls[k]))
    return steps


def test_the_fit_switch_names_a_centring(monkeypatch):
    monkeypatch.delenv(fit_dc.FIT_ENV, raising=False)
    assert fit_dc.centring() is None
    for how in fit_dc.CENTRINGS:
        monkeypatch.setenv(fit_dc.FIT_ENV, how)
        assert fit_dc.centring() == how
    monkeypatch.setenv(fit_dc.FIT_ENV, "trimmed")
    with pytest.raises(ValueError):
        fit_dc.centring()


def test_the_price_is_the_stage_vector_and_other_columns_are_refused():
    vec = fit_dc.vectors(LAW)
    assert set(vec) == {0, 1, 2, 3}
    assert fit_dc.price(vec[2], [[1, 8192, 8192]]) == pytest.approx(_law_price(8192))
    with pytest.raises(ValueError, match="columns"):
        fit_dc.vectors({**LAW, "prefill": {"coefficients": {"step": 0.01, "mystery": 1.0}}})


def test_labels_are_the_own_device_time_with_the_calls_at_its_start(tmp_path):
    steps = _record(tmp_path)
    lab = fit_dc.labels(steps, (0.0, 1e9), LAW)
    assert len(lab["label"]) == 4 * (60 - fit_dc.SKIP_LINES)
    assert np.allclose(lab["price"], _law_price(8192))
    assert np.allclose(lab["label"] - lab["price"], COEF * lab["calls"], atol=2e-9)
    assert lab["calls"].max() == 3


def test_labels_cut_paced_stalled_warm_and_out_of_window_forwards(tmp_path):
    steps = _record(tmp_path, paced=(30, 1), stall=(40, 2))
    lab = fit_dc.labels(steps, (0.0, 1e9), LAW, warm={20})
    per = {k: int(np.sum(lab["stage"] == k)) for k in range(4)}
    base = 60 - fit_dc.SKIP_LINES - 1  # the warm step 20, on every stage
    assert per[0] == base and per[3] == base
    assert per[1] == base - 1  # the paced forward
    assert per[2] == base - 2  # the stall and the forward after it
    rows = [json.loads(l) for l in open(steps / "dp0.jsonl")]
    t25 = rows[25]["t_enter_ns"] / 1e9
    assert len(fit_dc.labels(steps, (0.0, t25), LAW)["label"]) < len(lab["label"]) / 2


def test_the_fit_recovers_the_term_under_both_centrings(tmp_path):
    lab = fit_dc.labels(_record(tmp_path), (0.0, 1e9), LAW)
    for how in fit_dc.CENTRINGS:
        term, report = fit_dc.fit({"a": lab, "b": lab}, how)
        assert term["coef_s"] == pytest.approx(COEF, abs=1e-6)
        assert term["cap"] == fit_dc.CAP and term["centring"] == how
        assert report["segments"]["a"]["mae_s"] == pytest.approx(0.0, abs=1e-6)
        assert report["segments"]["a"]["law_mae_s"] > 1e-4
        contend_pd_entry(term)


def test_the_centrings_differ_on_a_tail(tmp_path):
    lab = fit_dc.labels(_record(tmp_path), (0.0, 1e9), LAW)
    tail = {f: v.copy() for f, v in lab.items()}
    hot = np.flatnonzero(tail["calls"] > 0)
    tail["label"][hot[::5]] += 0.2  # a rare long forward among those with calls in flight
    med, _ = fit_dc.fit({"a": tail}, "median")
    mean, _ = fit_dc.fit({"a": tail}, "mean")
    assert med["coef_s"] == pytest.approx(COEF, abs=1e-3)
    assert mean["coef_s"] > med["coef_s"] + 0.005
    with pytest.raises(ValueError):
        fit_dc.fit({"a": tail}, "trimmed")
