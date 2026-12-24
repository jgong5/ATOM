# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""validate's memory rows of a real run at several ranks, each rank's hand-in
held against the lines its server logged, as `cost.memory.check` prints them."""

import json
import shutil

import pytest
from test_memory_check import (
    GIB,
    RUNNERS,
    _log,
    _memory,
    _process_log,
    _ranks,
    _total,
)

from compass.cost.memory import check
from compass.cost.memory.check import main
from compass.engines.atom import run as compass_run
from compass.tools.validate import __main__ as validate


def _process_rows(monkeypatch, tmp_path, runners) -> dict:
    """validate's memory rows for DP2 at TP 2 against `_process_log`'s log."""
    _process_log(monkeypatch, tmp_path, runners)
    rows = validate._memory("real", tmp_path, "engine", tmp_path / "real")
    return {(where, name): (value, verdict) for where, name, value, verdict in rows}


def _dp_rows(monkeypatch, tmp_path, records, lines, tp=1) -> dict:
    """validate's memory rows for DP ranks whose real records hold `records`
    KV blocks each at TP width `tp`, against a server log of `lines`, one
    (blocks, factor on the predicted non_torch) per rank in the order logged."""
    saved = _memory(monkeypatch, tmp_path, eager=True)
    engine = tmp_path / compass_run.LP_FILE.format("engine")
    real = tmp_path / "real"
    (real / "steps").mkdir(parents=True)
    for r, blocks in enumerate(records):
        shutil.copy(engine, engine.with_suffix(f".dp{r}.json"))
        record = {"num_kvcache_blocks": blocks, "tensor_parallel_size": tp}
        (real / "steps" / f"dp{r}.engine.json").write_text(json.dumps(record))
    peak, non_torch = _total(saved, "peak_torch"), _total(saved, "non_torch")
    one = tmp_path / "one.log"
    logged = [
        _log(one, peak=peak, non_torch=non_torch * f)
        .read_text()
        .replace("num_kvcache_blocks=77049", f"num_kvcache_blocks={b}")
        for b, f in lines
    ]
    (real / "server.log").write_text("".join(logged))
    rows = validate._memory("real", tmp_path, "engine", real)
    return {(where, name): (value, verdict) for where, name, value, verdict in rows}


def test_a_dp_log_whose_ranks_disagree_pairs_each_rank_by_its_kv_blocks(
    monkeypatch, tmp_path
):
    # dp1 and dp2 share a block count and log alike; dp0's line is not first.
    lines = [(200, 2.0), (100, 1.0), (200, 2.0)]
    rows = _dp_rows(monkeypatch, tmp_path, [100, 200, 200], lines)
    assert rows["memory real dp0", "non_torch"][1] == "pass"
    assert rows["memory real dp1", "non_torch"][1] == "fail"
    assert rows["memory real dp2", "non_torch"][1] == "fail"
    assert rows["memory real dp0", "peak_torch"][1] == "pass"


@pytest.mark.parametrize(
    "records,lines,refused",
    [
        (
            [100, 200, 200],
            [(100, 1.0), (200, 1.0), (200, 2.0)],
            "that log num_kvcache_blocks=200, the rank's, carry [(",
        ),
        (
            [100, 200, 300],
            [(100, 1.0), (200, 2.0), (200, 2.0)],
            "logs num_kvcache_blocks=300, the rank's",
        ),
    ],
    ids=["one-count-two-readings", "count-on-no-line"],
)
def test_a_dp_rank_whose_kv_blocks_name_no_one_reading_is_refused(
    monkeypatch, tmp_path, records, lines, refused
):
    rows = _dp_rows(monkeypatch, tmp_path, records, lines)
    assert rows["memory real dp0", "non_torch"][1] == "pass"
    value, verdict = rows["memory real dp2", "memory"]
    assert verdict == "refused" and refused in value


def test_a_log_at_dp_and_tp_both_above_1_is_refused_by_name(monkeypatch, tmp_path):
    # Each DP rank's second TP line at twice the prediction, each line at its
    # own KV block count, as TP ranks log them.
    lines = [(100, 1.0), (101, 2.0), (102, 1.0), (103, 2.0)]
    rows = _dp_rows(monkeypatch, tmp_path, [100, 102], lines, tp=2)
    for rank in ("dp0", "dp1"):
        value, verdict = rows[f"memory real {rank}", "memory"]
        assert verdict == "refused" and "at 2 DP ranks of TP 2" in value


def test_a_dp_tp_log_naming_its_processes_is_graded_per_dp_rank_and_tp_line(
    monkeypatch, tmp_path, capsys
):
    rows = _process_rows(monkeypatch, tmp_path, RUNNERS)
    verdicts = [rows[f"memory real dp{d} tp{t}", "non_torch"][1] for d, t, _ in RUNNERS]
    assert verdicts == ["pass", "pass", "pass", "fail"]
    spreads = [rows[f"memory real dp{d}", "non_torch across TP ranks"] for d in (0, 1)]
    assert [v.endswith(" 0.00% apart") for v, _ in spreads] == [False, True]
    log = tmp_path / "real" / "server.log"
    main([*_ranks(tmp_path), str(log), "--tp", "2"])
    out = capsys.readouterr().out
    runs = [t.split("\n", 1)[0] for t in out.split(" against run ")[1:]]
    assert runs == [f"{log} tp{t}" for _ in (0, 1) for t in (0, 1)]
    for value, _ in spreads:
        assert f"\nnon_torch across TP ranks: {value}\n" in out


@pytest.mark.parametrize(
    "runners",
    [RUNNERS[:3] + [(None, 1, 1.0)], RUNNERS[:3] + [(1, 1, 1.0)]],
    ids=["a-runner-names-no-rank", "two-runners-at-one-rank"],
)
def test_a_dp_tp_log_whose_processes_miss_a_rank_is_refused(
    monkeypatch, tmp_path, runners
):
    rows = _process_rows(monkeypatch, tmp_path, runners)
    value, verdict = rows["memory real dp0", "memory"]
    assert verdict == "refused" and "not one each of [(0, 0), (0, 1)," in value


def _tp_rows(monkeypatch, tmp_path, factors, tp=4, tokens=()) -> dict:
    """validate's memory rows for one DP rank whose real record states TP width
    `tp`, against a server log of a TP rank's lines per factor on the predicted
    non_torch, each warmed up at its `tokens`, the hand-in's when absent."""
    saved = _memory(monkeypatch, tmp_path, eager=True)
    real = tmp_path / "real"
    (real / "steps").mkdir(parents=True)
    record = {"tensor_parallel_size": tp, "num_kvcache_blocks": 77049}
    (real / "steps" / "dp0.engine.json").write_text(json.dumps(record))
    peak, non_torch = _total(saved, "peak_torch"), _total(saved, "non_torch")
    one, logged = tmp_path / "one.log", ""
    for f, n in zip(factors, tokens or [saved["tokens"]] * len(factors)):
        logged += _log(one, peak=peak, non_torch=non_torch * f, tokens=n).read_text()
    (real / "server.log").write_text(logged)
    rows = validate._memory("real", tmp_path, "engine", real)
    return {(where, name): (value, verdict) for where, name, value, verdict in rows}


def test_a_tp_log_is_checked_line_by_line_and_its_spread_reported(
    monkeypatch, tmp_path
):
    rows = _tp_rows(monkeypatch, tmp_path, [1.0, 1.0, 2.0, 1.0])
    verdicts = [rows[f"memory real line {i}", "non_torch"][1] for i in (1, 2, 3, 4)]
    assert verdicts == ["pass", "pass", "fail", "pass"]
    assert rows["memory real line 3", "peak_torch"][1] == "pass"
    hand_in = tmp_path / compass_run.LP_FILE.format("engine")
    saved = json.loads(hand_in.read_text())["memory"]
    low, high = (
        check._gib(f"{_total(saved, 'non_torch') * f / GIB:.2f}") for f in (1, 2)
    )
    assert rows["memory real", "non_torch across TP ranks"] == (
        f"{low:,} to {high:,} B, {high / low - 1:.2%} apart",
        "-",
    )
    assert rows["memory real", "peak_torch across TP ranks"][0].endswith(" 0.00% apart")


def test_the_command_at_tp_4_prints_a_table_per_line_and_validates_spread(
    monkeypatch, tmp_path, capsys
):
    rows = _tp_rows(monkeypatch, tmp_path, [1.0, 1.0, 2.0, 1.0])
    log = tmp_path / "real" / "server.log"
    main([str(tmp_path / compass_run.LP_FILE.format("engine")), str(log), "--tp", "4"])
    out = capsys.readouterr().out
    tables = out.split(" against run ")[1:]
    runs = [t.split("\n", 1)[0] for t in tables]
    assert runs == [f"{log} line {i}" for i in (1, 2, 3, 4)]
    non_torch = [
        next(row for row in t.splitlines() if row.startswith("  non_torch "))
        for t in tables
    ]
    assert [row.split()[-1] for row in non_torch] == ["pass", "pass", "fail", "pass"]
    for term in ("peak_torch", "non_torch"):
        value, _ = rows["memory real", f"{term} across TP ranks"]
        assert f"\n{term} across TP ranks: {value}\n" in out


@pytest.mark.parametrize("zero", [1, 2])
def test_a_tp_line_logging_non_torch_as_zero_leaves_the_spread_over_the_rest(
    monkeypatch, tmp_path, zero
):
    # ATOM clamps non_torch at 0, and a term recorded as zero bytes is refused.
    factors = [1.0, 1.0, 2.0, 1.0]
    factors[zero - 1] = 0.0
    rows = _tp_rows(monkeypatch, tmp_path, factors)
    assert rows[f"memory real line {zero}", "non_torch"][1] == "refused"
    value, _ = rows["memory real", "non_torch across TP ranks"]
    assert value.endswith(" apart; 3 of 4 lines compare it")
    assert rows["memory real", "peak_torch across TP ranks"][0].endswith(" 0.00% apart")


@pytest.mark.parametrize(
    "factors,tp,tokens,refused",
    [
        ([1.0] * 3, 4, (), "each of the 4 ranks of one real server logs one"),
        ([1.0] * 4, 1, (), "each of the 1 ranks of one real server logs one"),
        ([1.0] * 2, 2, (8192, 4096), "ranks log ['4096', '8192']"),
    ],
    ids=["a-line-short", "record-at-tp1", "warmups-disagree"],
)
def test_a_tp_log_not_at_its_records_width_or_shape_is_refused(
    monkeypatch, tmp_path, factors, tp, tokens, refused
):
    rows = _tp_rows(monkeypatch, tmp_path, factors, tp, tokens)
    value, verdict = rows["memory real", "memory"]
    assert verdict == "refused" and refused in value
