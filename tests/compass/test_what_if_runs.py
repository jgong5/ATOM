# SPDX-License-Identifier: MIT
"""A what-if run, one whose run file sets a key `run.WHAT_IF` lists: no real
run can match it. `compass run` and `deploy.sh run` state each key it sets,
with its value, as run.json's `what_if`, and so does the run summary;
`validate.runs`, which `python -m compass.tools.validate` grades through,
`validate --curves`, `one_real.py` and `compare_dashboard.py` refuse it
naming each key; its
`report.html` and `prometheus.html` title it a what-if; and `compass trace
steps` refuses it.

Each run is made under `--host-additive` and host laws whose entry skips `E`,
as a law file edited by hand states it: `compass run` serves
`test_drive_run`'s planted server, `deploy.sh run` runs as `test_deploy_sh`
plants it, and the Prometheus report is `test_report_prometheus`'s, its tools
stubbed.
"""

import json
import math
import re
import shutil
import signal
import subprocess
import time
from types import SimpleNamespace

import pytest
from test_compare_dashboard import WINDOW, _cell, _main, _page, dash
from test_deploy_sh import _until, argv, planted  # noqa: F401  the planted fixture
from test_drive_run import flags, plant, stub, unstarted
from test_drive_run_step_grid import recorded
from test_one_real import _one_real
from test_report_prometheus import _out, _series, served  # noqa: F401  its fixture
from test_report_split import _deployment
from test_run_summary_identity import _run
from test_step_grid_plan import MIXED
from test_validate_curves import _point
from test_validate_runs import GRADED, _four, _recorded

from compass.core import runtime as clock
from compass.core.clock import RefusalTally
from compass.core.runtime import LPRuntime
from compass.cost.records import RUN_JSON, STEPS
from compass.engines.atom import run as compass_run
from compass.engines.atom.drive import run as drive_run
from compass.engines.atom.drive import serve
from compass.tools.drive import trace_steps
from compass.tools.report import html, prometheus
from compass.tools.validate.__main__ import main as validate
from compass.tools.validate.runs import grade

#: The host entry of a law file a hand edit made skip segment E.
SKIPS_E = {"key": {}, "laws": {}, "skip": ["E"]}
#: What a run under `--host-additive` and that entry sets.
SET = {"host_additive": True, "host.skip": ["E"]}
REFUSAL = (
    "it is a what-if run, which no real run can match: "
    'host_additive true, host.skip ["E"]'
)
TITLE = "what-if: host_additive, host.skip"


def what_if_flags(tmp_path) -> list[str]:
    """The run flags of a what-if run: `--host-additive`, and `--host-laws`
    naming a law file whose host entry is `SKIPS_E`."""
    law = tmp_path / "skips_e.json"
    law.write_text(json.dumps({"host": SKIPS_E}))
    return ["--host-additive", "--host-laws", str(law)]


@pytest.mark.parametrize(
    "run, keys",
    [
        ({}, {}),
        ({"host_additive": False, "host": {"laws": {}, "skip": []}}, {}),
        ({"host_additive": True}, {"host_additive": True}),
        # Every entry's, and every pipeline stage's part's, each segment once.
        (
            {"host": [{"skip": ["W_pre", "E"]}, {"stages": [{"skip": ["E"]}, {}]}]},
            {"host.skip": ["E", "W_pre"]},
        ),
    ],
    ids=["none", "unset", "additive", "skip"],
)
def test_the_registry_states_each_key_a_run_file_sets_with_its_value(run, keys):
    assert compass_run.what_if(run) == keys
    assert (compass_run.what_if_refusal(run) is None) == (not keys)


@pytest.mark.parametrize("what_if", [False, True], ids=["prediction", "what-if"])
def test_the_run_summary_states_each_key_its_run_file_sets(
    monkeypatch, tmp_path, what_if
):
    run = _run(tmp_path, monkeypatch)
    if what_if:
        run |= {compass_run.HOST_ADDITIVE: True, "host": SKIPS_E}
        (tmp_path / "run.json").write_text(json.dumps(run))
    # As `test_run_summary_identity` ends a run: its frontend's finish.
    authority = compass_run._RecordingAuthority(run)
    authority.finished = time.monotonic()
    monkeypatch.setattr(compass_run, "_authority", authority)
    compass_run._hand_in(run, compass_run.ENGINE.name, [])
    frontend = LPRuntime(compass_run.FRONTEND, compass_run.channel_table(run), None)
    frontend.now = math.inf
    frontend.loop = SimpleNamespace(executor=SimpleNamespace(refusals=[]))
    monkeypatch.setattr(clock, "_installed", frontend)
    assert compass_run.frontend_done(SimpleNamespace(close=lambda: None))

    summary = json.loads((tmp_path / compass_run.SUMMARY_FILE).read_text())
    assert summary["what_if"] == (SET if what_if else {})


def test_compass_run_states_each_key_and_every_reader_refuses_or_titles_it(
    tmp_path, monkeypatch
):
    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps({"schedule": {"refusals": RefusalTally().record()}}))
    plant(
        tmp_path, monkeypatch, recorded(tmp_path, monkeypatch, MIXED) / STEPS, summary
    )
    run_flags = flags(tmp_path, "--step-stub", stub(tmp_path), *what_if_flags(tmp_path))

    drive_run.main(run_flags)

    out = tmp_path / "out"
    written = json.loads((out / RUN_JSON).read_text())
    assert written["what_if"] == SET
    # Grading reads the run file the run.json holds, as `compass run` wrote it.
    *real, simulated = (_recorded(c) for c in _four(tmp_path / "cell"))
    _recorded(simulated, **(GRADED | {"run_file": written["run_file"]}))
    with pytest.raises(ValueError, match=f"sim is not graded: {re.escape(REFUSAL)}$"):
        grade(real, simulated)
    done = _one_real(real[0], out)
    assert done.returncode == 1, done.stdout + done.stderr
    assert done.stderr.strip() == f"{out} is not graded: {REFUSAL}"
    assert f"<h1>out: a simulated run, {TITLE}</h1>" in html.page(out)
    # Its steps would publish a population keyed as an ordinary run's.
    monkeypatch.setattr(serve, "serve", unstarted)
    refused = f"compass trace steps refuses a what-if run, {', '.join(SET)}: "
    with pytest.raises(ValueError, match=f"^{re.escape(refused)}"):
        trace_steps.main(run_flags)


def test_deploy_sh_states_each_key_and_its_report_and_one_real_name_them(
    tmp_path, planted  # noqa: F811
):
    env, run_flags = planted
    d = tmp_path / "d"
    script = subprocess.Popen(
        argv(tmp_path, [*run_flags, *what_if_flags(tmp_path)]),
        env=env,
        cwd=tmp_path,
        stdout=subprocess.PIPE,
        text=True,
    )
    _until(d / "server.json", script)
    # A client's export and each side's steps, so the stop writes report.html.
    real = tmp_path / "real"
    _deployment(real, d=0.0, simulated=True)
    for side in ("prefill", "decode"):
        (real / side / "steps").rename(d / side / "steps")
    (real / "artifacts").rename(d / "artifacts")

    script.send_signal(signal.SIGTERM)
    out, _ = script.communicate(timeout=60)

    assert script.returncode == 0, out
    assert json.loads((d / "run.json").read_text())["what_if"] == SET
    assert f"<h1>d: a simulated run, {TITLE}</h1>" in (d / html.FILE).read_text()
    done = _one_real(real, d)
    assert done.returncode == 1, done.stdout + done.stderr
    assert done.stderr.strip() == f"{d} is not graded: {REFUSAL}"


def test_prometheus_titles_a_what_if_run_and_compare_dashboard_leaves_it_out(
    tmp_path, monkeypatch, served  # noqa: F811
):
    out = _out(tmp_path, {compass_run.HOST_ADDITIVE: True, "host": SKIPS_E})
    for lp in ("engine", "frontend"):
        _series(monkeypatch, out, lp, "standalone", [1.0 + k for k in range(10)])

    assert prometheus.write(out) == out / prometheus.HTML

    meta = json.loads((out / prometheus.DATA).read_text())["meta"]
    title = f"{prometheus.TITLES['standalone']}, {TITLE}"
    assert meta["title"] == title and meta["what_if"] == SET
    assert title in (out / prometheus.HTML).read_text()
    # A cell whose sims are a prediction and this what-if run.
    root = tmp_path / "root"
    cell = root / "M1/aggregated/TP8/c8"
    _cell(cell, "aggregated")
    shutil.copytree(out, cell / dash.SCAN_SIMS / "what_if")
    page = tmp_path / "dash.html"

    assert _main("--scan", root, "--out", page) == 0

    data = _page(page)
    assert [r["label"] for c in data["cells"] for r in c["runs"]] == ["real", "sim_a"]
    what_if = "a what-if run, which no real run can match: host_additive, host.skip"
    assert data["meta"]["skipped"] == [f"M1 Aggregated TP8 c=8: what_if: {what_if}"]


def test_validate_curves_refuses_a_point_whose_simulated_run_is_a_what_if(tmp_path):
    arm = tmp_path / "arm"
    _point(arm / "c1", 1, step_linear=1.0)
    run_file = {compass_run.HOST_ADDITIVE: True, "host": SKIPS_E}
    (arm / "c1/step_linear/run.json").write_text(json.dumps({"run_file": run_file}))

    refused = f"{arm / 'c1/step_linear'} is not judged: {REFUSAL}"
    with pytest.raises(ValueError, match=f"^{re.escape(refused)}$"):
        validate(["--curves", str(tmp_path / "out"), str(arm)])


def test_compare_dashboard_still_shows_a_manifest_cell_with_no_simulated_run(tmp_path):
    """Only a cell whose every simulated run is a what-if one is left out."""
    cell = tmp_path / "c8"
    _cell(cell, "aggregated", sims=())
    real = {"label": "real", "run": "real", "report": "prom/report-data.json"}
    manifest = tmp_path / "manifest.json"
    entry = {"c": 8, "dir": str(cell), "real": real, "sims": []}
    manifest.write_text(json.dumps({"model": "M1", "cells": [entry]}))
    page = tmp_path / "dash.html"

    assert _main(manifest, "--out", page, "--window", WINDOW) == 0

    data = _page(page)
    assert [r["label"] for c in data["cells"] for r in c["runs"]] == ["real"]
    assert data["meta"]["skipped"] == []
