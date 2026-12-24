# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`compass run` for one side of a prefill-decode deployment: a side alone
refuses before its server starts, and one that joins its deployment serves on
its authority and grades from its directory.
"""

import json
from pathlib import Path

import pytest
from test_drive_run import (
    deployed,
    flags,
    refused_summary,
    stub,
    unstarted,
)
from test_drive_runfile import build

from compass.cost.records import READY_FILE, RUN_FILE, RUN_JSON
from compass.engines.atom.drive import run as drive_run
from compass.engines.atom.drive import serve


@pytest.mark.parametrize(
    "role, side", [("kv_producer", "prefill"), ("kv_consumer", "decode")]
)
def test_a_prefill_or_a_decode_instance_refuses_before_its_server_starts(
    tmp_path, role, side
):
    kv = json.dumps({"kv_connector": "compass", "kv_role": role})
    argv = flags(tmp_path, "--step-stub", stub(tmp_path))

    with pytest.raises(ValueError, match=f"makes this a {side} instance"):
        drive_run.main([*argv, "--kv-transfer-config", kv])
    assert not (tmp_path / "out").exists()


def test_a_joined_instance_joins_its_deployment_s_authority_and_grades_from_there(
    tmp_path, monkeypatch
):
    summary = refused_summary(tmp_path / "authority", monkeypatch)
    joined = deployed(tmp_path, monkeypatch, summary)
    out = tmp_path / "prefill"
    kv = json.dumps({"kv_connector": "compass", "kv_role": "kv_producer"})

    drive_run.main(
        ["--join", str(joined), "--out", str(out), "--", "--model", str(tmp_path)]
        + ["--kv-transfer-config", kv]
    )

    run = json.loads(joined.read_text())
    seen = json.loads((tmp_path / "argv.json").read_text())
    handed = seen[seen.index("--compass-run") + 1]
    assert handed == str(out / RUN_FILE)
    assert json.loads(Path(handed).read_text()) == run
    assert seen[seen.index("--compass-clock-endpoint") + 1] == run["clock_endpoint"]
    ready = json.loads((out / READY_FILE).read_text())
    assert ready["clock_endpoint"] == run["clock_endpoint"]
    written = json.loads((out / RUN_JSON).read_text())
    refusals = json.loads(summary.read_text())["schedule"]["refusals"]
    assert written["refusals"] == refusals
    assert written["run_file"] == run
    provenance = run["backend"] | {"memory_readings_assumed": ["assumed on P"]}
    assert written["provenance"] == provenance


def test_a_joined_instance_refuses_a_run_file_flag_and_a_run_file_naming_no_authority(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(serve, "serve", unstarted)
    run = build(tmp_path, "--step-stub", stub(tmp_path))
    (tmp_path / "run_file.json").write_text(json.dumps(run))
    join = ["--join", str(tmp_path / "run_file.json"), "--out", str(tmp_path / "out")]
    atom = ["--", "--model", str(tmp_path)]

    with pytest.raises(SystemExit):
        drive_run.main([*join, "--step-roofline", *atom])
    with pytest.raises(ValueError, match="names no clock_endpoint and out_dir"):
        drive_run.main([*join, *atom])
    assert not (tmp_path / "out").exists()
