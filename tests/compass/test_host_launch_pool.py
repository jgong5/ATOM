# SPDX-License-Identifier: MIT
"""``COMPASS_HOST_LAUNCH_POOL=1`` (#3720 item 55): a P stage's launch priced by the host entry's ``launch_pool``
(`overrides.LAUNCH_POOL`), its kind's constant plus ``c1_s x w + c2_s x w^2``, ``w`` the P->D write tasks in service
in the stage's process at the launch's start, at most the deployment's send pool (ATOM's ``num_worker_threads``,
default 16); the tasks are the serving connector's transfers decided and not yet ended or not yet decided, one task a
decode rank (`connector.pd_tasks`), handed to the runner as ``compass_pd_tasks``; fitted only under
``COMPASS_FIT_HOST_LAUNCH_POOL`` (`atom.compass.fit.launch_pool`). Unset, nothing changes."""

import json
import math
import pickle
from types import SimpleNamespace

import numpy as np
import pytest

from atom.compass import run as compass_run
from atom.compass.fit import launch_pd as fit_pd
from atom.compass.fit import launch_pool as fit_pool
from atom.compass.kv import connector
from atom.compass.kv.transfer import DeviceQueue, ServeModel, StageServe
from atom.compass.runner import overrides
from atom.compass.runner.overrides import (
    LAUNCH_PA,
    LAUNCH_PD,
    LAUNCH_POOL,
    HostDeviceRecurrence,
    launch_pool_entry,
    tasks_at,
)

LAWS = {
    "middle": {"E": [0.0, 0.0, 0.0], "W_pre": [0.001, 0.0, 0.0], "W_launch": [0.0247, 0.0, 0.0], "W_recv": [0.0, 0.0, 0.0]},
    "prefill": {"E": [0.0, 0.0, 0.0], "W_pre": [0.0013, 0.0, 0.0], "W_launch": [0.0226, 0.0, 0.0],
                "W_post": [0.0001, 0.0, 0.0], "W_recv": [0.0, 0.0, 0.0]},
}
TERM = {"W_launch": {"middle": 0.0239, "prefill": 0.0270}, "c1_s": 0.0023, "c2_s": 0.00083, "record_cap": 16,
        "centring": "mean"}
PA_TERM = {"W_launch": {"middle": 0.031, "prefill": 0.025}, "coef_s": 0.076, "window_s": 0.05, "centring": "mean"}
PD_TERM = {"W_launch": {"middle": 0.021, "prefill": 0.0225}, "coef_s": 0.0066, "cap": 8, "centring": "median"}
ENVS = (overrides.LAUNCH_POOL_ENV, overrides.LAUNCH_PA_ENV, overrides.LAUNCH_PD_ENV, connector.DEVICE_CONTEND_PD)


def price(kind_out: bool, w: int, term=TERM) -> float:
    return term["W_launch"]["prefill" if kind_out else "middle"] + term["c1_s"] * w + term["c2_s"] * w * w


def batch(output: bool, tasks=None, meta=None, tokens=8192):
    b = SimpleNamespace(total_seqs_num_prefill=1, total_tokens_num=tokens, total_seqs_num=1)
    b.produces_output = lambda: output
    if tasks is not None:
        b.compass_pd_tasks = tasks
    if meta is not None:
        b.compass_pp_host = (0.0, meta)
    return b


def run_forwards(batches, launch_pool=None, stage=(1, 4), skip=(), cap=16):
    clock = [0.0]
    pool = None if launch_pool is None else {**launch_pool, "cap": cap}
    rec = HostDeviceRecurrence(LAWS, skip, lambda: clock[0], stage, launch_pool=pool)
    out = []
    for b in batches:
        charge = rec.charge(b, 0.05, 0.0)
        out.append((dict(rec.segments), rec.window, rec.pool_tasks, charge))
        clock[0] += charge
    return out


def config(kv):
    return SimpleNamespace(kv_transfer_config=kv)


# -- the switch -----------------------------------------------------------------------


def test_the_switch_reads_the_environment_and_both_sides_name_it_alike(monkeypatch):
    assert connector.HOST_LAUNCH_POOL == overrides.LAUNCH_POOL_ENV
    for env in ENVS:
        monkeypatch.delenv(env, raising=False)
    assert not overrides.launch_pool_on() and not connector.launch_pool_on()
    assert not connector.pd_calls_on()  # the pool term logs no call
    monkeypatch.setenv(overrides.LAUNCH_POOL_ENV, "1")
    assert overrides.launch_pool_on() and connector.launch_pool_on() and not connector.pd_calls_on()
    monkeypatch.setenv(overrides.LAUNCH_POOL_ENV, "0")
    assert not overrides.launch_pool_on() and not connector.launch_pool_on()


def test_a_run_takes_the_term_with_its_own_send_pool_only_with_the_switch_on(monkeypatch):
    host = {"laws": LAWS, LAUNCH_POOL: TERM, LAUNCH_PA: PA_TERM, LAUNCH_PD: PD_TERM}
    for env in ENVS:
        monkeypatch.delenv(env, raising=False)
    cfg = config({"kv_role": "kv_producer", "kv_connector": "mooncake"})
    assert compass_run.host_launch_pool(host, cfg) is None  # off: the field is not read
    monkeypatch.setenv(overrides.LAUNCH_POOL_ENV, "1")
    assert compass_run.host_launch_pool(host, cfg) == {**TERM, "cap": 16}  # ATOM's default pool
    four = config({"kv_role": "kv_producer", "num_worker_threads": 4})
    assert compass_run.host_launch_pool(host, four)["cap"] == 4
    multi = config({"kv_connector": "multi", "connectors": [
        {"kv_connector": "mooncake_store", "kv_role": "offload", "num_worker_threads": 99},
        {"kv_connector": "mooncake", "kv_role": "kv_producer", "num_worker_threads": 8}]})
    assert compass_run.host_launch_pool(host, multi)["cap"] == 8  # the producer entry's, not the offload's
    with pytest.raises(ValueError, match="positive integer"):
        compass_run.host_launch_pool(host, config({"kv_role": "kv_producer", "num_worker_threads": 0}))
    with pytest.raises(ValueError, match="do not state"):
        compass_run.host_launch_pool({"laws": LAWS}, cfg)
    for other in (overrides.LAUNCH_PA_ENV, overrides.LAUNCH_PD_ENV):
        monkeypatch.setenv(other, "1")
        with pytest.raises(ValueError, match="one term prices"):
            compass_run.host_launch_pool(host, cfg)
        monkeypatch.delenv(other)


def test_the_recurrence_takes_one_launch_term_and_needs_the_pool():
    pool = {**TERM, "cap": 16}
    with pytest.raises(ValueError, match="one of"):
        HostDeviceRecurrence(LAWS, (), lambda: 0.0, (1, 4), launch_pa=PA_TERM, launch_pool=pool)
    with pytest.raises(ValueError, match="one of"):
        HostDeviceRecurrence(LAWS, (), lambda: 0.0, (1, 4), launch_pd=PD_TERM, launch_pool=pool)
    with pytest.raises(ValueError, match="send pool"):
        HostDeviceRecurrence(LAWS, (), lambda: 0.0, (1, 4), launch_pool=TERM)
    with pytest.raises(ValueError, match="positive whole number"):
        HostDeviceRecurrence(LAWS, (), lambda: 0.0, (1, 4), launch_pool={**TERM, "cap": 0})


def test_a_run_file_s_host_entry_may_state_the_term_as_a_run_reads_it():
    compass_run._check_host("run_file.json", {"laws": LAWS, LAUNCH_POOL: TERM})
    compass_run._check_host("run_file.json", {"laws": LAWS, LAUNCH_POOL: TERM, LAUNCH_PA: PA_TERM})
    with pytest.raises(ValueError, match="c2_s"):
        compass_run._check_host("run_file.json", {"laws": LAWS, LAUNCH_POOL: {**TERM, "c2_s": -1.0}})


def test_the_term_is_refused_unless_well_formed():
    assert launch_pool_entry(TERM) == {"W_launch": TERM["W_launch"], "c1_s": 0.0023, "c2_s": 0.00083}
    assert launch_pool_entry(TERM, 12)["cap"] == 12
    for bad in ({**TERM, "c1_s": -1e-3}, {**TERM, "c2_s": True}, {**TERM, "c2_s": None}, {**TERM, "W_launch": {"x": 0.02}},
                {**TERM, "W_launch": {}}, {**TERM, "W_launch": {"middle": -1.0}}, [1, 2]):
        with pytest.raises(ValueError):
            launch_pool_entry(bad)
    for cap in (0, -3, 2.5, True):
        with pytest.raises(ValueError):
            launch_pool_entry(TERM, cap)


def test_tasks_in_service_count_each_span_s_tasks_up_to_the_pool():
    spans = [(0.0, 1.0, 4), (0.5, math.inf, 4), (2.0, 3.0, 4), (0.2, 0.6, 4)]
    assert tasks_at(spans, 0.7, 16) == 8  # [0.2, 0.6) ended, [2, 3) not begun
    assert tasks_at(spans, 0.55, 16) == 12
    assert tasks_at(spans, 0.55, 10) == 10  # the pool caps them
    assert tasks_at(spans, 0.3, 16) == 8  # [0.5, inf) not begun
    assert tasks_at(spans, 2.5, 16) == 8
    assert tasks_at([], 1.0, 16) == 0 and tasks_at(spans, -1.0, 16) == 0


# -- the recurrence -------------------------------------------------------------------


def test_without_the_term_a_launch_is_the_law_s_and_no_tasks_are_kept():
    for seg, window, tasks, _ in run_forwards([batch(False, [(0.0, 9.0, 4)]), batch(True, [(0.0, 9.0, 4)])]):
        assert tasks is None
        assert math.isclose(window[1] - window[0], seg["W_launch"])
    assert run_forwards([batch(False, [(0.0, 9.0, 4)])])[0][0]["W_launch"] == pytest.approx(0.0247)


def test_the_term_prices_the_tasks_in_service_at_the_launch_start():
    # prepared = W_pre = 0.001: two transfers of four writes in service, one ended before, one not begun
    spans = [(-1.0, 0.5, 4), (0.0, math.inf, 4), (-2.0, 0.0005, 4), (0.002, 0.9, 4)]
    (seg, window, tasks, _), = run_forwards([batch(False, spans)], launch_pool=TERM)
    assert tasks == 8
    assert seg["W_launch"] == pytest.approx(price(False, 8))
    assert window[1] - window[0] == pytest.approx(seg["W_launch"])
    (seg, _, tasks, _), = run_forwards([batch(True, [])], launch_pool=TERM)
    assert tasks == 0 and seg["W_launch"] == pytest.approx(0.0270)
    (seg, _, tasks, _), = run_forwards([batch(True, [(-1.0, 9.0, 4)] * 7)], launch_pool=TERM)
    assert tasks == 16 and seg["W_launch"] == pytest.approx(price(True, 16))  # 28 tasks, a pool of 16
    (seg, _, tasks, _), = run_forwards([batch(True, [(-1.0, 9.0, 4)] * 7)], launch_pool=TERM, cap=4)
    assert tasks == 4 and seg["W_launch"] == pytest.approx(price(True, 4))


def test_a_later_stage_counts_at_its_launch_start_once_the_metadata_is_in():
    spans = [(0.150, 0.300, 4)]  # in service only after 0.15 s
    (seg, window, tasks, _), = run_forwards([batch(False, spans, meta=0.200)], launch_pool=TERM)
    assert window[0] == pytest.approx(0.200) and tasks == 4
    (seg, _, tasks, _), = run_forwards([batch(False, spans)], launch_pool=TERM)  # no metadata wait
    assert tasks == 0


def test_a_single_stage_and_a_two_stage_pipeline_price_it_alike():
    spans = [(-1.0, 9.0, 2), (-1.0, 9.0, 2)]
    for stage in (None, (0, 2), (1, 2)):
        (seg, window, tasks, _), = run_forwards([batch(False, spans)], launch_pool=TERM, stage=stage)
        assert tasks == 4 and seg["W_launch"] == pytest.approx(price(False, 4))
        assert window[1] - window[0] == pytest.approx(seg["W_launch"])


def test_a_kind_the_term_states_no_constant_for_keeps_its_law_and_a_skip_stays_unpriced():
    (seg, _, tasks, _), = run_forwards([batch(False, [(-1.0, 10.0, 4)])], launch_pool={**TERM, "W_launch": {"prefill": 0.025}})
    assert tasks is None and seg["W_launch"] == pytest.approx(0.0247)
    (seg, _, tasks, _), = run_forwards([batch(False, [(-1.0, 10.0, 4)])], launch_pool=TERM, skip=("W_launch",))
    assert tasks == 4 and seg["W_launch"] == 0.0


def test_the_term_reads_only_the_tasks_not_the_calls():
    b = batch(False, [])
    b.compass_pd_calls = [(-1.0, 10.0)]
    b.compass_pd_calls_all = [(-1.0, 10.0)]
    (seg, _, tasks, _), = run_forwards([b], launch_pool=TERM)
    assert tasks == 0 and seg["W_launch"] == pytest.approx(0.0239)


# -- the connector's tasks ------------------------------------------------------------

SERVE = ServeModel(chunk_bytes=4, call_bandwidth_bytes_per_s=2.0, call_s=0.1, gather_s=0.5, gather_one_s=0.0,
                   stagger_s=0.0, device_wait=0.0, writes=4)


def test_a_stage_s_tasks_are_its_open_and_its_decided_unended_transfers():
    cls = connector.SimulatedKVConnectorScheduler
    open_job = StageServe(SERVE, 2.0, 16)
    st = SimpleNamespace(_jobs=[(open_job, "A", 7, 4)], _tasks_ended=[(1.0, 2.5, 4), (0.5, 1.5, 4)])
    got = cls.pd_tasks(st, 2.0)
    assert sorted(got) == sorted([(1.0, 2.5, 4), (2.0, math.inf, 4)])  # the one ended by 2.0 forgotten
    assert st._tasks_ended == [(1.0, 2.5, 4)]
    assert st._jobs == [(open_job, "A", 7, 4)] and open_job.done is None  # nothing decided by reading

    class Fake:
        def pd_tasks(self, now):
            return [(now, now + 1.0, 4)]

    fake = Fake()
    connector._SERVING.add(fake)
    try:
        assert (7.0, 8.0, 4) in connector.pd_tasks(7.0)
    finally:
        connector._SERVING.discard(fake)


class Sent:
    def __init__(self):
        self.msgs = []

    def send(self, body, at=None):
        self.msgs.append((pickle.loads(body), at))


def settle_stage(job):
    cls = connector.SimulatedKVConnectorScheduler
    st = SimpleNamespace(_jobs=[(job, "A", 7, 4)], _queue=DeviceQueue(), _ended=[], _tasks_ended=[],
                         _done_socks={"A": Sent()}, _latency_s=0.001, _stage=1)
    return cls, st


def test_a_decided_transfer_is_kept_until_its_end_only_with_the_switch(monkeypatch):
    for env in ENVS + ("COMPASS_KV_SERVE_SHARE_NIC",):
        monkeypatch.delenv(env, raising=False)
    job = StageServe(SERVE, 0.0, 16)
    cls, st = settle_stage(job)
    cls._serve_settle(st, 100.0)  # decided at once: every call asked by 100 s
    assert st._jobs == [] and st._tasks_ended == []  # off: nothing kept
    monkeypatch.setenv(overrides.LAUNCH_POOL_ENV, "1")
    job = StageServe(SERVE, 0.0, 16)
    cls, st = settle_stage(job)
    cls._serve_settle(st, 100.0)
    assert st._tasks_ended == [(0.0, job.done, 4)] and job.done is not None


def test_the_send_pool_is_atom_s():
    assert connector.send_workers({}) == 16
    assert connector.send_workers({"kv_role": "kv_producer", "num_worker_threads": 3}) == 3
    with pytest.raises(ValueError):
        connector.send_workers({"num_worker_threads": "many"})


# -- the fit --------------------------------------------------------------------------

BASE, C1, C2 = {0: 0.020, 1: 0.023}, 0.002, 0.0008
SLOTS, USES = fit_pool._event_constants()


def _record(tmp_path, n_steps=260, ev=(5, 6, 7)):
    """Four stages; stage k's forward n launches 2 ms after its entry, after stage k-1's launch ends; at its launch
    start w = (n + k) % 9 write tasks are in service (spans of the stage's writes.jsonl lines; one more line ended just
    before); its launch lasts BASE[kind] + C1 w + C2 w^2, plus 0.3 s on the frames whose ordinal mod SLOTS x USES is
    in `ev` (the interprocess-event frames, cut by the fit)."""
    steps = tmp_path / "steps"
    steps.mkdir()
    rows = {k: [] for k in range(4)}
    writes = {k: [] for k in range(4)}
    t = 100.0
    for n in range(n_steps):
        out = n % 4 == 3
        up = None
        for k in range(4):
            e0 = t + 0.001 * k if up is None else up + 0.0005
            l0 = e0 + 0.002
            w = (n + k) % 9 if n >= 10 else 0
            writes[k] += [(l0 - 0.010, l0 + 0.050)] * w + [(l0 - 0.010, l0 - 0.001)]
            lab = BASE[int(out)] + C1 * w + C2 * w * w + (0.3 if n % (SLOTS * USES) in ev else 0.0)
            l1 = l0 + lab
            rows[k].append({"step": n, "is_dummy_run": False, "produces_output": out, "t_enter_ns": int(e0 * 1e9),
                            "t_exit_ns": int((l1 + 0.0001) * 1e9), "t_gate_ns": [int(e0 * 1e9), int(e0 * 1e9)],
                            "t_launch_ns": [int(l0 * 1e9), int(l1 * 1e9)], "d_busy_ns": 50_000_000})
            up = l1
        t = up + 0.2
    for k, name in enumerate(["dp0", "pp1.dp0", "pp2.dp0", "pp3.dp0"]):
        (steps / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows[k]))
        (steps / f"{name}.tp0.writes.jsonl").write_text("".join(
            json.dumps({"rdma": [], "t_serve_ns": [int(s * 1e9), int(e * 1e9)]}) + "\n" for s, e in writes[k]))
    return steps


def test_the_fit_switch_names_a_centring(monkeypatch):
    monkeypatch.delenv(fit_pool.FIT_ENV, raising=False)
    assert fit_pd.centring(fit_pool.FIT_ENV) is None
    monkeypatch.setenv(fit_pool.FIT_ENV, "mean")
    assert fit_pd.centring(fit_pool.FIT_ENV) == "mean"


def test_labels_carry_the_tasks_and_leave_out_the_event_frames(tmp_path):
    lab = fit_pool.labels(_record(tmp_path), (0.0, 1e9))
    want = np.array([BASE[int(k)] for k in lab["kind"]]) + C1 * lab["tasks"] + C2 * lab["tasks"] ** 2
    assert np.allclose(lab["label"], want, atol=2e-9)  # no event frame's 0.3 s left in
    assert set(lab["tasks"].astype(int)) == set(range(9))
    other = tmp_path / "capped"
    other.mkdir()
    capped = fit_pool.labels(_record(other), (0.0, 1e9), cap=5)
    assert capped["tasks"].max() == 5


def test_the_fit_recovers_the_term_under_both_centrings(tmp_path):
    lab = fit_pool.labels(_record(tmp_path), (0.0, 1e9))
    for how in fit_pd.CENTRINGS:
        term, report = fit_pool.fit({"a": lab, "b": lab}, how)
        assert term["W_launch"]["middle"] == pytest.approx(BASE[0], abs=1e-6)
        assert term["W_launch"]["prefill"] == pytest.approx(BASE[1], abs=1e-6)
        assert term["c1_s"] == pytest.approx(C1, abs=1e-6) and term["c2_s"] == pytest.approx(C2, abs=1e-7)
        assert term["record_cap"] == 16 and term["centring"] == how
        assert report["segments"]["a"]["mae_s"] == pytest.approx(0.0, abs=1e-6)
        launch_pool_entry(term)
    with pytest.raises(ValueError):
        fit_pool.fit({"a": lab}, "trimmed")
    with pytest.raises(ValueError, match="no label"):
        fit_pool.fit({"a": {k: v[:0] for k, v in lab.items()}}, "mean")


# ---- COMPASS_FIT_HOST_LAUNCH_POOL_CLEAN=1 (#3720 HM4) -------------------------------------------------------------


def _clean_file(tmp_path, steps, stages, name="seg.clean.json"):
    path = tmp_path / name
    path.write_text(json.dumps({"steps": str(steps), "stages": stages}))
    return path


def _spec(steps, clean=None):
    seg = {"name": "a", "steps": str(steps), "window": [0.0, 1e9]}
    if clean is not None:
        seg["clean"] = str(clean)
    return {"segments": [seg]}


def test_clean_unset_leaves_the_labels_and_refuses_a_clean_file(tmp_path, monkeypatch):
    monkeypatch.delenv(fit_pool.CLEAN_ENV, raising=False)
    steps = _record(tmp_path)
    plain = fit_pool.labels(steps, (0.0, 1e9))
    got = fit_pool.of_spec(_spec(steps))["a"]
    assert set(got) == set(plain) and "cleaned" not in got
    for key in plain:
        assert np.array_equal(got[key], plain[key])
    clean = _clean_file(tmp_path, steps, {"0": {"holds": [[0.0, 1e9]]}})
    with pytest.raises(ValueError, match="unset"):
        fit_pool.of_spec(_spec(steps, clean))


def test_clean_takes_off_the_union_of_holds_and_acks_inside_the_own_part(tmp_path, monkeypatch):
    monkeypatch.setenv(fit_pool.CLEAN_ENV, "1")
    steps = _record(tmp_path)
    plain = fit_pool.labels(steps, (0.0, 1e9))
    rows = [json.loads(line) for line in (steps / "pp1.dp0.jsonl").read_text().splitlines()]
    holds, acks = [], []
    for r in rows:
        l0, l1 = (t / 1e9 for t in r["t_launch_ns"])
        holds.append([l1 - 0.004, l1 - 0.001])  # 3 ms, inside the launch
        acks.append([l1 - 0.002, l1 + 0.010])  # overlaps the hold by 1 ms; 1 ms more inside the launch
        holds.append([l0 - 0.050, l0 - 0.040])  # before the launch: nothing
    clean = _clean_file(tmp_path, steps, {"1": {"holds": holds, "acks": acks}, "2": {"holds": [], "acks": []}})
    got = fit_pool.of_spec(_spec(steps, clean))["a"]
    s1 = got["stage"] == 1
    assert np.allclose(got["cleaned"][s1], 0.004, atol=2e-9)
    assert np.allclose(got["label"][s1], plain["label"][plain["stage"] == 1] - 0.004, atol=2e-9)
    assert np.array_equal(got["label"][~s1], plain["label"][plain["stage"] != 1])
    assert np.all(got["cleaned"][~s1] == 0.0)
    term, report = fit_pool.fit({"a": got}, "mean")
    assert report["segments"]["a"]["cleaned_mean_s"] == pytest.approx(float(np.mean(got["cleaned"])))


def test_clean_on_needs_a_clean_file_for_this_record(tmp_path, monkeypatch):
    monkeypatch.setenv(fit_pool.CLEAN_ENV, "1")
    steps = _record(tmp_path)
    with pytest.raises(ValueError, match="no clean file"):
        fit_pool.of_spec(_spec(steps))
    other = _clean_file(tmp_path, tmp_path / "elsewhere", {})
    with pytest.raises(ValueError, match="cleans"):
        fit_pool.of_spec(_spec(steps, other))


def test_clean_with_nothing_to_take_off_fits_the_plain_term(tmp_path, monkeypatch):
    monkeypatch.setenv(fit_pool.CLEAN_ENV, "1")
    steps = _record(tmp_path)
    got = fit_pool.of_spec(_spec(steps, _clean_file(tmp_path, steps, {})))["a"]
    term, _ = fit_pool.fit({"a": got, "b": got}, "mean")
    assert term["W_launch"]["middle"] == pytest.approx(BASE[0], abs=1e-6)
    assert term["c1_s"] == pytest.approx(C1, abs=1e-6) and term["c2_s"] == pytest.approx(C2, abs=1e-7)
