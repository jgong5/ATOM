# SPDX-License-Identifier: MIT
"""wuhuikx/LLM-Booster#752 F2' (DeepSeek-V4.1 P, Mooncake Store + P->D writes): a prefill forward pays for the copy bytes its GPU moves while
it runs (`copy_contention`).

The column is one definition on both sides (`copy_contention.overlap_bytes`): each copy's bytes spread over its own
interval, the part inside the forward's window ``[entry, entry + its step law price]``, of the copies the engine held when
it dispatched the forward. A record states the Store loads (kv ``load`` entries joined to ``[OFFLOAD-LOAD-PROF]``) and the
P->D RDMA chunks (``writes.jsonl``, held from the request's receipt); a run, its Store shell's load lanes and its producer's
rank pair links (`copy_contention.Board`), handed to each forward on its batch. ``COMPASS_FIT_COPY_CONTENTION=<kinds>``
fits the prefill vector's ``copy_contention`` with the law held fixed; ``COMPASS_COPY_CONTENTION=<kinds>`` tracks and
prices it. Unset, nothing changes.
"""

import dataclasses
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
import test_step_linear_dp as dp
from conftest import atom_config_double
from test_backend_step_linear_fit import _fit
from test_kv_simulated_connector import geometry, model_for  # noqa: F401

from atom.kv_transfer.disaggregation.factory import KVConnectorFactory
from atom.model_engine.async_proc import AsyncIOProcManager
from compass.core import runtime as clock
from compass.core.clock import LpId
from compass.core.runtime import LPRuntime
from compass.cost.fallback import StepFallbackBackend
from compass.cost.kv_transfer import Link, TransferModel
from compass.engines.atom import run as compass_run
from compass.engines.atom.kv.connector import (
    TRANSFER_KEY,
    WRITE_REQ_KEY,
    SimulatedKVConnectorScheduler,
)
from compass.engines.atom.runner import overrides
from compass.engines.atom.runner.overrides import RunnerRefusal
from compass.engines.atom.topology import prefill_decode_table
from compass.pricing import StepLinearLaw
from compass.pricing.step import copy_contention as cc
from compass.pricing.step.step_linear_fit import fit_copy_contention, label_records

#: Seconds per byte a forward pays for a Store load beside it (7.9 ms per GB).
LOAD = 7.9e-12


@pytest.fixture(autouse=True)
def fresh_board(monkeypatch):
    monkeypatch.setattr(cc, "_BOARD", None)
    monkeypatch.delenv(cc.RUN_ENV, raising=False)
    monkeypatch.delenv(cc.FIT_ENV, raising=False)


def test_the_switches_name_copy_kinds_and_unset_is_off(monkeypatch):
    for env, read in ((cc.RUN_ENV, cc.run_kinds), (cc.FIT_ENV, cc.fit_kinds)):
        assert read() == ()
        for value, kinds in (
            ("", ()),
            ("0", ()),
            ("load", ("load",)),
            ("write,load", ("load", "write")),
        ):
            monkeypatch.setenv(env, value)
            assert read() == kinds
        for bad in ("1", "save", "load,save"):
            monkeypatch.setenv(env, bad)
            with pytest.raises(ValueError, match=env):
                read()
        monkeypatch.delenv(env)


def test_a_copy_spreads_its_bytes_over_its_own_interval():
    copies = [
        ("load", 0.0, 4.0, 400.0),
        ("write", 3.0, 5.0, 100.0),
        ("load", 10.0, 11.0, 7.0),
    ]
    # [2, 4]: half the load, half the write.
    assert cc.overlap_bytes(copies, 2.0, 4.0) == pytest.approx(
        {"load": 200.0, "write": 50.0}
    )
    # Wholly inside: every byte; outside: none, and no kind at all.
    assert cc.overlap_bytes(copies, -1.0, 6.0) == pytest.approx(
        {"load": 400.0, "write": 100.0}
    )
    assert cc.overlap_bytes(copies, 6.0, 9.0) == {}
    # A copy with no length moves its bytes in one tick from its start.
    assert cc.overlap_bytes([("load", 1.0, 1.0, 9.0)], 0.0, 2.0) == pytest.approx(
        {"load": 9.0}
    )
    assert cc.overlap_bytes([("load", 1.0, 1.0, 9.0)], 1.0 + 2 * cc.TICK_S, 2.0) == {}


def test_a_tp_group_pays_its_busiest_rank_and_shares_a_write_evenly():
    rates = {"load": 2.0, "write": 1.0}
    copies = [
        ("load", 0, 0.0, 1.0, 10.0),
        ("load", 1, 0.0, 1.0, 30.0),
        ("write", None, 0.0, 1.0, 8.0),
    ]
    seconds, got = cc.rank_seconds(rates, copies, 0.0, 1.0, tp=2)
    assert got == pytest.approx({"load": 30.0, "write": 4.0})
    assert seconds == pytest.approx(64.0)
    # At TP 1 a write is the rank's own; no copy, nothing.
    assert cc.rank_seconds(rates, copies[:1] + copies[2:], 0.0, 1.0)[
        0
    ] == pytest.approx(28.0)
    assert cc.rank_seconds(rates, (), 0.0, 1.0) == (0.0, {})


def test_the_board_keeps_its_tracked_kinds_until_they_end(monkeypatch):
    assert cc.board() is None
    monkeypatch.setenv(cc.RUN_ENV, "load")
    board = cc.board()
    assert board is cc.board("load") and cc.board("write") is None
    board.add("load", 0.0, 1.0, 5.0)
    board.add("load", 0.5, 3.0, 6.0, rank=1)
    board.add("write", 0.0, 9.0, 7.0)  # not tracked
    board.add("load", 2.0, 2.0, 0.0)  # moves nothing
    assert board.snapshot(0.5) == (
        ("load", 0, 0.0, 1.0, 5.0),
        ("load", 1, 0.5, 3.0, 6.0),
    )
    assert board.snapshot(1.0) == (("load", 1, 0.5, 3.0, 6.0),)
    assert board.snapshot(3.0) == ()


def test_a_law_states_seconds_per_byte_for_known_kinds():
    base = {
        "provenance": "test",
        "prefill": {
            "coefficients": {
                "step": 0.01,
                "tokens": 1e-6,
                "query_square": 0.0,
                "query_cached": 0.0,
            },
            "hull": {
                "equal": {"tokens": 1, "query_square": 1, "query_cached": 0},
                "facets": [],
            },
        },
        "decode": {},
    }
    assert StepLinearLaw(base).copy_contention is None
    base["prefill"][cc.LAW_KEY] = {"seconds_per_byte": {"load": LOAD}, "fit": {}}
    assert StepLinearLaw(base).copy_contention == {"load": LOAD}
    for bad in (
        {"seconds_per_byte": {"save": 1e-12}},
        {"seconds_per_byte": {"load": -1.0}},
        {"seconds_per_byte": {"load": 10**400}},
        {"load": LOAD},
    ):
        base["prefill"][cc.LAW_KEY] = bad
        with pytest.raises(ValueError, match=cc.LAW_KEY):
            StepLinearLaw(base)


def test_a_link_states_the_interval_its_last_write_s_bytes_cross():
    m = TransferModel(
        latency_s=1e-3,
        bandwidth_bytes_per_s=1e9,
        bytes_per_block=1_000_000,
        staging_bytes=500_000,
    )
    link = Link(m)
    assert link.moving is None
    done = link.start(1.0, 4)
    # Its blocks, then the staging row a latency later; the bytes moved by then.
    assert link.moving == pytest.approx((1.0, 1.0 + 1e-3 + 4.5e-3, 4_500_000))
    assert done == pytest.approx(1.0 + 2e-3 + 4.5e-3)
    link.start(1.001, 1)  # waits for the first's bytes
    assert link.moving[0] == pytest.approx(1.0 + 1e-3 + 4.5e-3)


def _producer(board):
    """A producer's scheduler half with one rank pair's link, built by hand."""
    m = TransferModel(
        latency_s=1e-3, bandwidth_bytes_per_s=1e9, bytes_per_block=1_000_000
    )
    p = object.__new__(SimulatedKVConnectorScheduler)
    p.is_producer, p._shared, p._transfer, p._board = True, False, (m,), board
    p._links = {("engine-D", 0): [Link(m)]}
    p._due = {}
    return p


def test_a_producer_hands_its_forwards_each_write_its_link_moves(monkeypatch):
    monkeypatch.setenv(cc.RUN_ENV, "write")
    board = cc.board()
    p = _producer(board)
    p._write(("engine-D", 0), "r1", 2.0, 3, 0.0)
    p._write(
        ("engine-D", 0), None, 2.5, 5, 0.0
    )  # an aborted request's: Mooncake refuses it
    assert board.snapshot(0.0) == (
        ("write", None, 2.0, pytest.approx(2.003), 3_000_000.0),
    )
    assert p._due["r1"] == pytest.approx(2.004)
    # Untracked, the link times the same and nothing is handed.
    q = _producer(None)
    q._write(("engine-D", 0), "r1", 2.0, 3, 0.0)
    assert q._due == p._due


def test_writes_on_a_shared_nic_cannot_be_tracked(geometry, monkeypatch):  # noqa: F811
    monkeypatch.setenv(cc.RUN_ENV, "write")
    shared = dataclasses.replace(
        model_for(geometry, 64e9), nic_bandwidth_bytes_per_s=12e9
    )
    kv = {
        "kv_connector": "compass",
        "kv_role": "kv_producer",
        TRANSFER_KEY: shared,
        WRITE_REQ_KEY: "inproc://unused",
    }
    table = prefill_decode_table(
        admission_s=0.54e-3, ipc_s=0.0, stream_s=0.0, router_s=0.0, kv_write_req_s=0.0
    )
    monkeypatch.setattr(clock, "_installed", LPRuntime(LpId("engine-P"), table, None))
    with pytest.raises(ValueError, match="shared NIC"):
        KVConnectorFactory.create_connector(
            atom_config_double(kv_transfer_config=kv), role="scheduler"
        )


def test_the_engine_hands_each_forward_the_copies_in_flight_at_its_dispatch(
    monkeypatch,
):
    seen = []
    monkeypatch.setattr(
        AsyncIOProcManager, "call_func", lambda self, name, *a, **k: seen.append(name)
    )
    compass_run._hand_copies()  # unset: nothing installed
    assert not getattr(AsyncIOProcManager.call_func, "compass_copies", False)
    monkeypatch.setenv(cc.RUN_ENV, "load")
    monkeypatch.setattr(clock, "_installed", SimpleNamespace(now=5.0, in_run=True))
    compass_run._hand_copies()
    compass_run._hand_copies()  # once in a process
    board = cc.board()
    board.add("load", 1.0, 4.0, 10.0)  # ended by the dispatch
    board.add("load", 4.0, 9.0, 20.0)
    batch, dummy = SimpleNamespace(), SimpleNamespace()
    AsyncIOProcManager.call_func(None, "forward", batch)
    AsyncIOProcManager.call_func(None, "dummy_execution", dummy)
    assert batch.compass_copies == (("load", 0, 4.0, 9.0, 20.0),)
    assert not hasattr(dummy, "compass_copies")
    assert seen == ["forward", "dummy_execution"]


def _term(name, seconds):
    return SimpleNamespace(name=name, seconds=seconds)


def _priced(rates, batch, view, terms, entered=10.0, tp=1):
    backend = SimpleNamespace(law=SimpleNamespace(copy_contention=rates))
    runner = SimpleNamespace(config=SimpleNamespace(tensor_parallel_size=tp))
    return overrides._copy_contention(
        runner, backend, batch, view, SimpleNamespace(terms=terms), entered
    )


def test_a_prefill_forward_pays_for_the_copies_in_its_window_and_nothing_else(
    monkeypatch,
):
    forward = SimpleNamespace(is_dummy_run=False, total_seqs_num=2)
    view = SimpleNamespace(prefill=(1,), dp_dummy=False)
    # The window is the law's prefill price, 0.2 s from the entry; the draft's KV pass is not in it.
    terms = [
        _term("prefill.step", 0.05),
        _term("prefill.tokens", 0.15),
        _term("draft.prefill.step", 0.3),
    ]
    # A law with no copy contention: nothing, and no line field.
    assert _priced(None, forward, view, terms) == (0.0, None)
    rates = {"load": LOAD}
    with pytest.raises(RunnerRefusal, match=cc.RUN_ENV):
        _priced(rates, forward, view, terms)
    monkeypatch.setenv(cc.RUN_ENV, "load,write")
    forward.compass_copies = (
        ("load", 0, 9.9, 10.1, 2e9),
        ("load", 0, 10.25, 10.5, 1e9),
        ("write", None, 10.0, 10.2, 5e8),
    )
    seconds, got = _priced(rates, forward, view, terms)
    assert got == pytest.approx({"load": 1e9, "write": 5e8})
    assert seconds == pytest.approx(LOAD * 1e9)
    # No copy handed, a dummy and a decode: none.
    assert _priced(
        rates, SimpleNamespace(is_dummy_run=False, total_seqs_num=1), view, terms
    ) == (0.0, {})
    dummy = SimpleNamespace(
        is_dummy_run=True, total_seqs_num=0, compass_copies=forward.compass_copies
    )
    assert _priced(rates, dummy, view, terms) == (0.0, {})
    decode = SimpleNamespace(prefill=(), dp_dummy=False)
    assert _priced(rates, forward, decode, terms) == (0.0, {})
    with pytest.raises(RunnerRefusal, match="no clock"):
        _priced(rates, forward, view, terms, entered=None)


def test_a_law_under_the_roofline_fallback_prices_its_copies(monkeypatch):
    """``step_roofline: true`` wraps the step law, whose copy contention the
    forward still pays."""
    monkeypatch.setenv(cc.RUN_ENV, "load")
    law = SimpleNamespace(copy_contention={"load": LOAD})
    wrapped = StepFallbackBackend(
        SimpleNamespace(granularity=None, law=law), SimpleNamespace(granularity=None)
    )
    copies = (("load", 0, 10.0, 10.1, 1e9),)
    forward = SimpleNamespace(
        is_dummy_run=False, total_seqs_num=1, compass_copies=copies
    )
    seconds, got = overrides._copy_contention(
        SimpleNamespace(config=SimpleNamespace(tensor_parallel_size=1)),
        wrapped,
        forward,
        SimpleNamespace(prefill=(1,), dp_dummy=False),
        SimpleNamespace(terms=[_term("prefill.step", 0.2)]),
        10.0,
    )
    assert got == pytest.approx({"load": 1e9})
    assert seconds == pytest.approx(LOAD * 1e9)


def _profile(seq, nbytes, ms):
    return (
        f"[atom 03:33:54] [OFFLOAD-LOAD-PROF] rank=0 req={seq} hbm=0 lmc=65536 retrieved=65536 status=ok "
        f"chunks=256 windows=1 in_place_windows=1 total_bytes={nbytes} get_ms=1.0 unpack_ms=1.0 "
        f"retrieve_ms=2.0 total_ms={ms} effective_gbps=1.0\n"
    )


def test_a_record_states_each_rank_s_loads_and_the_writes_it_held(tmp_path):
    steps = tmp_path / "steps"
    steps.mkdir()
    ns = 1_000_000_000
    lines = [
        {
            "step": 0,
            "t_enter_ns": 100 * ns,
            "t_exit_ns": 101 * ns,
            "batch": [[1, 10, 10]],
            "is_dummy_run": False,
            "kv": [[7, "load", 0, 512], [8, "save", 0, 0]],
        },
        {
            "step": 1,
            "t_enter_ns": 102 * ns,
            "t_exit_ns": 103 * ns,
            "batch": [],
            "is_dummy_run": True,
        },
        {
            "step": 2,
            "t_enter_ns": 104 * ns,
            "t_exit_ns": 106 * ns,
            "batch": [[2, 10, 10]],
            "is_dummy_run": False,
            "kv": [[7, "load", 0, 512]],
        },
    ]
    (steps / "dp0.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    (steps / "dp0.tp0.writes.jsonl").write_text(
        json.dumps(
            {"t_receipt_ns": 104 * ns + 1, "rdma": [[104 * ns + 2, 105 * ns, 300]]}
        )
        + "\n"
        + json.dumps({"t_receipt_ns": 99 * ns, "rdma": [[100 * ns, 101 * ns, 200]]})
        + "\n"
    )
    (tmp_path / "server.log").write_text(
        _profile(7, 1000, 500.0) + _profile(7, 50, 2000.0)
    )
    got = cc.record_copies(tmp_path, ("load", "write"))
    assert got[0]["entry"] == {0: 0.0, 2: 4.0}
    assert [r[:3] for r in got[0]["load"].rows] == [(0.0, 0.5, 1000), (4.0, 6.0, 50)]
    # Step 0's window [0, 0.8]: its own load whole, the write held before it, from 0 on.
    assert cc.record_columns(got, 0, 0, 0.8) == pytest.approx(
        {"load": 1000.0, "write": 160.0}
    )
    # Step 2's: its load, half of it; the write received after its entry is not held.
    assert cc.record_columns(got, 0, 2, 1.0) == pytest.approx({"load": 25.0})
    assert cc.record_columns(got, 0, 1, 1.0) is None  # a dummy
    (tmp_path / "server.log").write_text(_profile(7, 1000, 500.0))
    with pytest.raises(ValueError, match="1 kv load entries"):
        cc.record_copies(tmp_path, ("load",))
    (steps / "dp0.tp1.writes.jsonl").write_text("")
    with pytest.raises(ValueError, match="TP 1"):
        cc.record_copies(tmp_path, ("write",))


def test_the_fit_recovers_the_rate_on_the_max_of_the_ranks():
    rng = np.random.default_rng(0)
    steps = []
    for _ in range(200):
        prices = rng.uniform(0.05, 0.5, size=2)
        got = [{"load": float(rng.choice([0.0, rng.uniform(0, 3e9)]))} for _ in prices]
        label = max(p + LOAD * g["load"] for p, g in zip(prices, got))
        steps.append((label, list(zip(prices, got))))
    (rate,), how = cc.fit(steps, ("load",))
    assert rate == pytest.approx(LOAD, rel=1e-6)
    assert how["loss_s2"] < 1e-12 < how["loss_law_s2"]


def test_the_step_law_fit_s_copy_contention_holds_the_law_and_prices_the_record_s_loads(
    tmp_path,
):
    groups = dp._groups(0, n=120)
    law = _fit(dp._records(tmp_path, groups), dp=dp.DP)
    # The same steps, each fourth prefill's slowest rank loading from the Store as it runs.
    rec = tmp_path / "rec"
    (rec / "steps").mkdir(parents=True)
    loads = {i: 1e9 * (1 + i % 7) for i in range(0, 120, 4)}
    paths = dp._records(
        rec / "steps",
        [(v, s + LOAD * loads.get(i, 0.0)) for i, (v, s) in enumerate(groups)],
    )
    log = []
    for r, path in enumerate(paths):
        lines = [json.loads(x) for x in path.read_text().splitlines()]
        for i, line in enumerate(lines):
            if i in loads and r == i % dp.DP:
                line["kv"] = [[1000 + i, "load", 0, 4096]]
                log.append(_profile(1000 + i, int(loads[i]), 1.0))
        path.write_text("".join(json.dumps(x) + "\n" for x in lines))
    (rec / "server.log").write_text("".join(log))
    samples = label_records(paths, dp.DP)[0]
    run = samples[0].provenance["run"]
    entry, report = fit_copy_contention(
        samples, [], {"form": "base", "dp": dp.DP}, law, ("load",), {run: rec}
    )
    assert entry["seconds_per_byte"] == {"load": pytest.approx(LOAD, rel=1e-4)}
    assert entry["fit"]["steps"] == 60 and entry["fit"]["records"] == {str(rec): 60}
    assert report["ms_per_gb"]["load"] == pytest.approx(7.9, rel=1e-4)
    # The law with it reads back, its coefficients untouched.
    law["prefill"][cc.LAW_KEY] = entry
    assert StepLinearLaw(law).copy_contention == {"load": pytest.approx(LOAD, rel=1e-4)}
    assert math.isfinite(entry["fit"]["loss_s2"])
