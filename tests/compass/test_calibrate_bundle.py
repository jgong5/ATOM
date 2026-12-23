# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`calibrate.sh`'s end: the calibration's bundle, which `compass run --export`
writes, or on 1P1D fitting both sides `deploy.sh export`, under the datasheet
and PTL the records state; else the export command printed with what is left
to name, an export refused failing no calibration. And
`bundle.recorded_platform`, which names that datasheet and PTL.

The calibrations run `test_calibrate.py`'s stub tree with three stubs more: its
`recorded_platform` logs the run.json files it is given and names RECORDED's
datasheet and PTL, none while RECORDED is unset; `compass run --export B` and
`deploy.sh B export` log their arguments, `deploy.sh` each side's variables
too, and write B/manifest.json, or refuse, printing REFUSAL; `deploy.sh record`
is `test_calibrate.py`'s stub.
"""

import json
import shlex
import shutil
from pathlib import Path

import pytest
from test_calibrate import CLI, DEPLOY, ONE_P_ONE_D, ROUTER, _calibrate, _tree

from compass.engines.atom.drive import lacking
from compass.tools.drive import bundle
from compass.tools.drive.bundle import recorded_platform

#: The records' datasheet and PTL the stub `recorded_platform` names.
RECORDED = {"RECORDED": "mi355x disabled"}
#: A real record's GPU.
MI355X = {"name": "MI355X", "arch": "gfx950"}
#: MiniMax-M3.1's 1P1D space on pit2, whose common variables set each side's
#: KV setting.
M31 = (
    Path(__file__).resolve().parents[2]
    / "scripts/compass/spaces/minimax-m31-pd-pit2.json"
)
RUN = """import os, sys
from compass.tools.stub_cli import main as stub
def main():
    argv = sys.argv[1:]
    if argv[0] != "run":
        return stub()
    open(os.environ["LOG"], "a").write(" ".join(argv[: argv.index("--")]) + "\\n")
    if os.environ.get("REFUSAL"):
        sys.exit(os.environ["REFUSAL"])
    b = argv[argv.index("--export") + 1]
    os.mkdir(b)
    open(os.path.join(b, "manifest.json"), "w").write("{}")
"""
EXPORT = """#!/bin/bash
[[ $2 == export ]] || exec "$(dirname "$0")/deploy_record" "$@"
echo "deploy $* [$PREFILL_ENV|$DECODE_ENV]" >>"$LOG"
[[ -z $REFUSAL ]] || { echo "$REFUSAL" >&2; exit 1; }
mkdir "$1" && echo {} >"$1/manifest.json"
"""
PLATFORM = """import os
def recorded_platform(runs):
    open(os.environ["LOG"], "a").write(" ".join(["recorded_platform", *runs]) + "\\n")
    return os.environ.get("RECORDED", "").split() or None
"""


def _stubbed(tmp_path):
    """`test_calibrate.py`'s stub tree, with the export's stubs."""
    _tree(tmp_path)
    tree = tmp_path / "ATOM"
    for path, text in {
        "compass/tools/stub_cli.py": CLI,
        "compass/tools/cli.py": RUN,
        "compass/tools/drive/bundle.py": PLATFORM,
        "scripts/compass/deploy_record": DEPLOY,
        "scripts/compass/deploy.sh": EXPORT,
    }.items():
        (tree / path).parent.mkdir(parents=True, exist_ok=True)
        (tree / path).write_text(text)
        (tree / path).chmod(0o755)
    return tree / "scripts" / "compass"


def _end(r) -> str:
    """The bundle's line, the last but one `calibrate.sh` prints, less its
    trailing space."""
    return r.stdout.splitlines()[-2].rstrip()


def test_a_single_server_calibration_exports_the_run_the_law_prices(tmp_path):
    scripts = _stubbed(tmp_path)
    r, log = _calibrate(tmp_path, "1", "trace 4", **RECORDED)
    assert r.returncode == 0, r.stderr
    o, store, m = tmp_path / "o", f"--store {tmp_path}/o/store", tmp_path / "m"
    flags = "--step-linear tok-steps --host-laws tok-host --device mi355x --ptl "
    flags += f"disabled {store}"
    assert log[-2:] == [
        f"recorded_platform {o}/cal1-c1/run.json {o}/trace2-c4/run.json",
        f"run {flags} --export {o}/bundle",
    ]
    atom = f"-- --model {m} --max-model-len 262144"
    assert (
        f"a run priced by the law: {scripts}/compass run {flags} --out DIR {atom}"
        in r.stdout
    )
    assert _end(r) == (
        f"calibrate: bundle {o}/bundle/manifest.json, exported by: "
        f"{scripts}/compass run {flags} --export {o}/bundle {atom}"
    )
    assert (o / "bundle" / "manifest.json").is_file()


def test_a_1p1d_calibration_fitting_both_sides_exports_its_deployment(tmp_path):
    scripts = _stubbed(tmp_path)
    r, log = _calibrate(tmp_path, "1", "trace 4", **ONE_P_ONE_D, **RECORDED)
    assert r.returncode == 0, r.stderr
    o, m = tmp_path / "o", tmp_path / "m"
    ran = [
        f"{o}/{d}/{s}/run.json"
        for d in ("cal1-c1", "trace2-c4")
        for s in ("prefill", "decode")
    ]
    export = (
        f"{o}/bundle export --step-linear tok-steps --step-linear tok-steps "
        "--host-laws tok-host --host-laws tok-host --device mi355x --ptl disabled "
        f"--store {o}/store --prefill -- --model {m} --enforce-eager --decode -- "
        f"--model {m} --max-num-seqs 4 --router -- {ROUTER}"
    )
    assert log[-2:] == [
        " ".join(["recorded_platform", *ran]),
        f"deploy {export} [ATOM_KV_OFFLOAD=mooncake_store|GPU_MAX_HW_QUEUES=2]",
    ]
    assert _end(r) == (
        f"calibrate: bundle {o}/bundle/manifest.json, exported by: PREFILL_ENV="
        "ATOM_KV_OFFLOAD=mooncake_store DECODE_ENV=GPU_MAX_HW_QUEUES=2 "
        f"{scripts}/deploy.sh {export}"
    )
    assert (o / "bundle" / "manifest.json").is_file()


@pytest.mark.parametrize(
    "env, left, flags",
    [
        (
            {},
            "DATASHEET PTL",
            "--step-linear tok-steps --host-laws tok-host --device DATASHEET --ptl PTL",
        ),
        (
            ONE_P_ONE_D | RECORDED | {"FIT": "decode"},
            "PREFILL_STEP_LINEAR PREFILL_HOST_LAWS",
            (
                "--step-linear PREFILL_STEP_LINEAR --step-linear tok-steps --host-laws "
                "PREFILL_HOST_LAWS --host-laws tok-host --device mi355x --ptl disabled"
            ),
        ),
    ],
)
def test_an_export_left_to_name_is_printed_and_not_run(tmp_path, env, left, flags):
    _stubbed(tmp_path)
    r, log = _calibrate(tmp_path, "1", **env)
    assert r.returncode == 0, r.stderr
    assert log[-1].startswith("recorded_platform ")
    assert f"calibrate: no bundle until {left} are named; then export it: " in _end(r)
    assert f" {flags} --store {tmp_path}/o/store " in _end(r)
    assert not (tmp_path / "o" / "bundle").exists()


def test_a_printed_1p1d_export_carries_each_side_s_kv_setting(tmp_path):
    """The M3.1 template's B fits its decode side alone, so the calibration
    prints its export command: in a fresh shell, that runs the deployment it
    recorded, chunked, under each side's KV setting (#4527)."""
    _stubbed(tmp_path)
    common = json.loads(M31.read_text())["common"]["env"]
    kv = {k: common[k] for k in ("PREFILL_KV_EXTRA", "DECODE_KV_EXTRA")}
    r, _ = _calibrate(tmp_path, "1", **ONE_P_ONE_D, **RECORDED, FIT="decode", **kv)
    assert r.returncode == 0, r.stderr
    printed = shlex.split(_end(r).split("then export it: ", 1)[1])
    script = next(k for k, word in enumerate(printed) if word.endswith("/deploy.sh"))
    set_before = dict(word.split("=", 1) for word in printed[:script])
    assert {k: set_before.get(k) for k in kv} == kv


def test_a_refused_export_fails_no_calibration_and_a_resume_takes_it_again(tmp_path):
    scripts = _stubbed(tmp_path)
    lacks = ("platform", "missing", "no readings", lacking.MADE_BY["platform"])
    refusal = lacking.printed([lacks], [])
    r, log = _calibrate(tmp_path, "1", REFUSAL=refusal, **RECORDED)
    assert r.returncode == 0, r.stderr
    o = tmp_path / "o"
    export = "run --step-linear tok-steps --host-laws tok-host --device mi355x --ptl "
    export += f"disabled --store {o}/store --export {o}/bundle"
    assert log[-1] == export
    assert (
        f"calibrate: export refused (exit 1; see {o}/bundle.log); once what it lacks "
        f"is made, export again: {scripts}/compass {export} -- --model"
    ) in r.stdout
    assert f"{refusal}\ncalibrate: calibrated in " in r.stdout
    status = (o / "status").read_text().splitlines()
    assert [line.split()[1:3] for line in status[-2:]] == [
        ["fail", "bundle"],
        ["end", "calibration"],
    ]
    # Resumed, it takes the export again, then skips it once it holds its manifest.
    for again in (export, None):
        r, log = _calibrate(tmp_path, "1", **RECORDED)
        assert r.returncode == 0, r.stderr
        assert log == [
            f"recorded_platform {o}/cal1-c1/run.json",
            *([again] if again else []),
        ]
        assert _end(r).startswith(
            f"calibrate: bundle {o}/bundle/manifest.json, exported by: "
        )
    assert "calibrate: bundle is done; skipped" in r.stdout


def _runs(tmp_path, *records) -> list:
    """A run.json file per record: its GPUs, as `identity.identity` states
    them, and its PTL state."""
    paths = []
    for k, (gpus, ptl) in enumerate(records):
        device = [
            gpu | {"index": i, "bus": f"0000:{i:02x}:00.0"}
            for i, gpu in enumerate(gpus)
        ]
        paths.append(tmp_path / f"run{k}.json")
        paths[-1].write_text(json.dumps({"device": device, "ptl": ptl}))
    return paths


@pytest.mark.parametrize(
    "records, named",
    [
        (
            [([MI355X, MI355X], "disabled"), ([MI355X], "disabled")],
            ("mi355x", "disabled"),
        ),
        ([([MI355X], "enabled")], ("mi355x", "enabled")),
        ([([MI355X], "disabled"), ([MI355X], "enabled")], None),
        ([([MI355X, {"name": "MI308X", "arch": "gfx942"}], "disabled")], None),
        ([([{"name": "MI300X", "arch": "gfx942"}], "disabled")], None),
    ],
)
def test_the_records_name_one_datasheet_and_ptl_or_none(tmp_path, records, named):
    assert recorded_platform(_runs(tmp_path, *records)) == named


def test_two_datasheets_stating_the_records_gpu_name_none(tmp_path, monkeypatch):
    devices = tmp_path / "compass" / "devices"
    devices.mkdir(parents=True)
    for name in ("mi355x", "mi355x-copy"):
        shutil.copy(bundle.ROOT / "devices" / "mi355x.json", devices / f"{name}.json")
    monkeypatch.setattr(bundle, "ROOT", devices.parent)
    assert recorded_platform(_runs(tmp_path, ([MI355X], "disabled"))) is None
