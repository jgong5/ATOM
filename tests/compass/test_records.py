# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The record format's readers, read from L1 with no engine adapter loaded."""

import json

import pytest

from compass.cost import records
from compass.cost.features import FeatureProvider


def _lines(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _step(i, enter, named=(), batch=()):
    return {
        "step": i,
        "t_enter_ns": enter,
        "t_exit_ns": enter + 5,
        "named": [list(n) for n in named],
        "batch": [list(b) for b in batch],
    }


def test_read_drops_steps_before_the_send_and_joins_stamps(tmp_path):
    _lines(
        tmp_path / "dp0.jsonl",
        [
            _step(0, 0),
            _step(1, 100, named=[(7, "a", "resp-a")], batch=[(7, 4)]),
            _step(2, 200, batch=[(7, 1)]),
        ],
    )
    _lines(tmp_path / "dp0.pulls.jsonl", [{"t_pull_ns": t} for t in (106, 107, 300)])
    (tmp_path / records.ARRIVALS).write_text(json.dumps({"sent_ns": [90, 95]}))
    steps = records.read(tmp_path)[0]
    assert [s["step"] for s in steps] == [0, 1]
    assert steps[0]["batch"] == [["a", 4]] and steps[1]["batch"] == [["a", 1]]
    assert steps[0]["response_ids"] == {"a": "resp-a"}
    assert steps[0]["request_ids"] == {"a": 7}
    assert [s["t_pull_ns"] for s in steps] == [106, 300]


def test_transfers_keep_only_the_named_instance(tmp_path):
    assert records.transfers(tmp_path) == {} == records.prefill_transfer_ids(tmp_path)
    _lines(
        tmp_path / records.TRANSFERS,
        [
            {"remote_dp_rank": 0, "transfer_id": 3, "response_id": "x", "port": 1},
            {"remote_dp_rank": 0, "transfer_id": 3, "response_id": "y", "port": 2},
        ],
    )
    assert records.transfers(tmp_path, {"port": 2}) == {(0, 3): "y"}
    assert records.prefill_transfer_ids(tmp_path) == {"x": 3, "y": 3}


def test_group_dummies_and_peaks_per_step():
    ranks = [
        [{"step": 0, "is_dummy_run": True, "rows": [(1, 0, 0)]}],
        [
            {"step": 0, "is_dummy_run": False, "rows": [(8, 0, 0), (2, 0, 0)]},
            {"step": 1, "is_dummy_run": True, "rows": [(1, 0, 0)]},
        ],
    ]
    assert records.group_dummies(ranks) == {0: 1, 1: 1}
    assert records.group_peaks(ranks) == {0: 10, 1: 1}


def test_sides_and_prefill_join_of_two_prefill_instances(tmp_path):
    for name in ("prefill1", "prefill0", "decode"):
        (tmp_path / name).mkdir()
    instances = [{"name": f"prefill{k}", "handshake_port": 70 + k} for k in (0, 1)]
    (tmp_path / "run.json").write_text(json.dumps({"instances": instances}))
    found = records.sides(tmp_path)
    assert [p.name for p in found] == ["prefill0", "prefill1", "decode"]
    assert records.deployment_side(found[2])
    assert records.prefill_join(found[1]) == ([found[2]], {"remote_handshake_port": 71})
    assert records.prefill_join(found[2]) is None
    assert records.sides(tmp_path / "decode") == [tmp_path / "decode"]


def test_source_root_and_engine_ids():
    assert records.source_root("abc") == f"{records.ATOM_PY}-abc"
    assert records.engine_id("engine-0") == records.SIMULATED_ENGINE_ID
    assert records.engine_id("engine-P1-pp0") == f"{records.SIMULATED_ENGINE_ID}-p1"


def test_an_engine_without_drafter_busy_time_refuses_the_floor():
    with pytest.raises(ValueError, match="drafter busy time"):
        FeatureProvider().floored("r.jsonl", 0.0)
