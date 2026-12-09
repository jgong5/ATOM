# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`compass advice`'s check on laws that ran another aiter build than the
machine's, their stack apart from its by that build alone, as DeepSeek-V4.1-Flash's
c512 PD recipe mounts one aiter overlay on each side: a side's step linear law,
host laws and memory readings are found at the law's own aiter build, as
`compass run --stack` reads them, and the point's start reads each side's laws
there. A law apart in more is found nowhere, and laws of one engine config at
two aiter builds are refused, each named.

The 1P1D pair is `test_runfile_stack_aiter`'s, the crs005 DPA8 pair with its
decode side re-keyed to another aiter build, each law given what the reuse
check holds it to past its key, a decode vector at every rung its side
schedules and figures within the gate, so a law found is reused. The store
case is `test_advice_reuse`'s deployment, its law and host laws published at
another aiter build, with or without its readings there.
"""

import json
from pathlib import Path

import platforms
import pytest
from test_advice_reuse import (  # noqa: F401  the fixtures
    WITHIN,
    advise,
    at_head,
    digested_once,
    law,
    publish,
    resolved_once,
    searched,
    v4_pro,
    verdicts,
)
from test_drive_runfile import LAWS as HOST_LAWS
from test_memory_readings import publish_readings
from test_run_check_side import (  # noqa: F401  the environment fixture
    DECODE_SIZES,
    MACHINE,
    PAIR,
    SHARED_ENV,
    SIDES,
    UNCOVERED,
    environment,
)
from test_run_step_grid import DOCUMENT, host_laws_key
from test_runfile_stack_aiter import AITERS, STACK, at_aiter

from atom.compass import run as compass_run
from atom.compass.advice import check
from atom.compass.artifacts import ArtifactStore, Kind, keyed_platform, machine_platform
from atom.compass.backends import step_linear_fit
from atom.compass.backends.json_file import read_json
from atom.compass.drive import reuse, runfile
from atom.compass.run import step_grid
from atom.compass.run.step_grid import keyed
from atom.compass.spec import MachineSpec

#: The pair's aiter part, and the decode side's own build.
OWN, OTHER = (f"aiter {AITERS[side]}" for side in ("prefill", "decode"))


def pair(tmp_path, monkeypatch, decode: dict) -> dict:
    """The pair as the check's law files, the decode side's text with each part
    `decode` maps replaced by its value; each side's path. The decode law
    gains its rung 28's vector at each rung its ladder schedules past it."""
    monkeypatch.setattr(reuse, "LAWS", tmp_path / "laws")
    (tmp_path / "laws").mkdir()
    files = {}
    for side, path in PAIR.items():
        held = read_json(path)
        for source in held["sources"].values():
            source["figures"] = {run: {side: dict(WITHIN)} for run in held["runs"]}
        parts = {}
        if side == "decode":
            held["decode"] |= {r: held["decode"]["28"] for r in UNCOVERED.split(", ")}
            parts = decode
        text = json.dumps(held)
        for part, replaced in parts.items():
            text = text.replace(part, replaced)
        files[side] = tmp_path / "laws" / f"{side}.json"
        files[side].write_text(text)
    return files


@pytest.fixture
def model(at_head, v4_pro, resolved_once) -> str:  # noqa: F811
    """DeepSeek-V4-Pro's model directory, each config resolved once, at the
    head whose digest is the tree's."""
    return str(v4_pro)


def advised(tmp_path, monkeypatch, model: str) -> tuple[dict, list]:
    """The check's verdicts on the pair's 1P1D deployment serving `model`, on
    the pair's machine at the prefill side's stack, which the space names; and
    each start's arguments (`check._start`), which none makes."""
    cpu = read_json(PAIR["prefill"])["host"]["key"]["host_cpu"]
    monkeypatch.setattr(compass_run, "host_cpu", lambda: cpu)
    started = []
    monkeypatch.setattr(check, "_start", lambda *given: started.append(given))
    common = {"basis": "a recipe", "deployment": "1p1d", "env": SHARED_ENV}
    common["args"] = {"--tensor-parallel-size": 8, "--kv-cache-dtype": "fp8"}
    common["args"]["--enable-dp-attention"] = True
    common["prefill"] = {"args": {"--enable-tbo": True}, "env": SIDES["prefill"][1]}
    common["decode"] = {"args": {"--cudagraph-capture-sizes": DECODE_SIZES}}
    flags = platforms.flags(tmp_path / "store", MACHINE, tmp_path)
    machine = {"device": flags[1], "ptl": flags[3], "stack": STACK}
    judged = advise(tmp_path, MACHINE, model=model, common=common, machine=machine)
    return judged, started


def test_sides_apart_by_aiter_alone_reuse_their_laws_and_readings_and_start_so(
    tmp_path, monkeypatch, model
):
    files = pair(tmp_path, monkeypatch, {OWN: OTHER})

    judged, started = advised(tmp_path, monkeypatch, model)

    for side, path in files.items():
        found = verdicts(judged, "law", side)
        reused = [("reuse", str(path))] * 2
        assert [(v["verdict"], v["reason"]) for v in found] == reused
        assert {v["verdict"] for v in verdicts(judged, "readings", side)} == {"reuse"}
        stack = f"rocm 7.2.4 / {OTHER} / rccl 2.27.7" if side == "decode" else None
        assert {v.get(reuse.STACK) for v in found} == {stack}
    # The start's run file reads each side's laws at its own aiter build.
    machine, candidate, point, held, store, at = started[0]
    command, _ = check.serving(machine, candidate, point, held, store, at)
    flags = command[3 : command.index("--prefill")]
    args = runfile.deployment_parser().parse_args(flags)
    assert runfile.aiter_by_side(args, ArtifactStore(Path(store)))


def test_a_side_apart_in_more_than_aiter_finds_no_law(tmp_path, monkeypatch, model):
    pair(tmp_path, monkeypatch, {OWN: OTHER, "rccl 2.27.7": "rccl 2.28.0"})

    judged, _ = advised(tmp_path, monkeypatch, model)

    found = verdicts(judged, "law", "decode")
    assert [(v["verdict"], v["requirement"]) for v in found] == [("calibrate", 1)] * 2
    assert found[0]["reason"].startswith("no step linear law at its key")


def test_laws_of_one_engine_config_at_two_aiter_builds_are_refused_each_named(
    tmp_path, monkeypatch, model
):
    files = pair(tmp_path, monkeypatch, {OWN: OTHER})
    own = files["decode"].with_name("decode-own.json")
    own.write_text(files["decode"].read_text().replace(OTHER, OWN))

    judged, _ = advised(tmp_path, monkeypatch, model)

    found = verdicts(judged, "law", "decode")
    assert [(v["verdict"], v["requirement"]) for v in found] == [("refused", 1)] * 2
    reason = found[0]["reason"]
    assert "laws of this engine config at 2 aiter builds" in reason
    assert f"{files['decode']} at rocm 7.2.4 / {OTHER}" in reason
    assert f"{own} at rocm 7.2.4 / {OWN}" in reason


@pytest.mark.parametrize("readings", [True, False], ids=["readings there", "none"])
def test_a_store_law_at_another_aiter_build_is_reused_its_readings_read_there(
    tmp_path, searched, readings  # noqa: F811
):
    r, document = searched, at_aiter(DOCUMENT, AITERS["decode"])
    spec = MachineSpec.from_mapping(document)
    platform = machine_platform(spec)
    held = law(r, platform=keyed_platform(Kind.STEP_LINEAR_LAW, platform))
    held["host"]["key"] |= keyed_platform(Kind.HOST_LAWS, platform)
    step = {k: v for k, v in held.items() if k not in ("host", "host_fit")}
    key = {
        "model": compass_run._file_digest(r.config.model, "config.json"),
        "engine_config": json.dumps(keyed(r.config), sort_keys=True),
        "source_root": compass_run.source_root(None),
        "form": held["form"],
        "fit_src": step_linear_fit.fit_src(step),
        **held["platform"],
    }
    conditions = step_grid.conditions(r.config, spec)
    entry = publish(tmp_path, r, Kind.STEP_LINEAR_LAW, key, step, conditions)
    host = host_laws_key(r) | keyed_platform(Kind.HOST_LAWS, platform)
    host["host_cpu"] = held["host"]["key"]["host_cpu"]
    params = {"key": held["host"]["key"], "laws": HOST_LAWS}
    publish(tmp_path, r, Kind.HOST_LAWS, host, params)
    if readings:
        publish_readings(tmp_path / "store", r.config, document)

    judged = advise(tmp_path)

    where = f"{entry.key.kind} {entry.key.token()} in {tmp_path / 'store'}"
    found = verdicts(judged, "law")
    assert [(v["verdict"], v["reason"]) for v in found] == [("reuse", where)] * 2
    assert {v[reuse.STACK] for v in found} == {platform["software_stack"]}
    read = verdicts(judged, "readings")
    if readings:
        assert {v["verdict"] for v in read} == {"reuse"}
    else:
        assert {(v["verdict"], v["requirement"]) for v in read} == {("measure", 1)}
        assert f"{OTHER} / rccl" in read[0]["reason"]
