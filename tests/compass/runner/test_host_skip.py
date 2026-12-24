# SPDX-License-Identifier: MIT
"""`compass run --host-skip SEG[,SEG...]`: every host entry of the run file,
one per engine config, skips the named segments beside those it skips
already, and so does each pipeline stage, whether its part holds a skip of its
own or inherits its entry's: each costs 0 s on every forward, and every other
segment what it costs without the flag. A prefill-decode
deployment's entries skip them alike: the flag names no side. It is refused,
naming the flag, beside no ``--host-laws`` and for a segment outside
`SEGMENTS`. A run under it is a what-if, its run.json stating ``host.skip``,
and a bundle's run flags give every segment back to its replay.

The installed runner is `test_host_additive`'s, priced by a step stub, with
host laws published as `test_drive_runfile_measured` publishes them; the deployment is
`test_drive_runfile_measured.planted_pair`'s, its run file built from `deploy.sh run`'s
parser by `runfile.deployment`, as the script builds it.
"""

import argparse
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import platforms
from test_backend_step_grid import B37, decode, scheduler_of
from test_drive_runfile import build
from test_drive_runfile_measured import planted_pair, published
from test_host_additive import _install, _stub
from test_memory_readings import DOCUMENT
from test_run_step_grid import PLATFORM, deployment, host_laws_key

from compass.cost.artifacts import Kind, keyed_platform
from compass.cost.records import RUN_FILE, RUN_JSON
from compass.engines.atom import run as compass_run
from compass.engines.atom.drive import bundle, runfile
from compass.engines.atom.drive import run as drive_run
from compass.engines.atom.runner.overrides import HOST_SEGMENTS, SEGMENTS
from compass.pricing.step.stage_parts import stage_part

#: The segments skipped, as `run.what_if` states them.
SKIP = ["E", "W_post"]
#: A prefill's and a decode's host segments, seconds a forward.
SECONDS = {"E": 2.0**-12, "W_pre": 2.0**-11, "W_launch": 2.0**-10, "W_post": 2.0**-9}
#: Run flags that parse, naming no file.
PARSED = ["--device", "d", "--ptl", "disabled", "--store", "s"]
#: A forward of each kind, as ATOM's scheduler builds it.
BATCHES = {
    "prefill": lambda: scheduler_of([20, 10]).schedule()[0],
    "decode": lambda: decode(B37),
}


def _priced(tmp_path, r) -> tuple:
    """The flags naming a step stub and host laws pricing each host segment of
    a prefill and a decode at `SECONDS`, published in the store."""
    key = compass_run.host_key(r.config) | keyed_platform(Kind.HOST_LAWS, PLATFORM)
    laws = {k: {s: [v, 0.0, 0.0] for s, v in SECONDS.items()} for k in BATCHES}
    params = {"key": key, "laws": laws}
    host = published(tmp_path, r, Kind.HOST_LAWS, host_laws_key(r), params)
    return *_stub(tmp_path), "--host-laws", host.key.token()


def _platform(tmp_path) -> list[str]:
    """The suite's platform flags and the store."""
    store = tmp_path / "store"
    return [*platforms.flags(store, DOCUMENT, tmp_path), "--store", str(store)]


@pytest.mark.parametrize("kind", BATCHES)
def test_a_forward_charges_each_skipped_segment_0_s_and_the_rest_as_without_it(
    tmp_path, monkeypatch, kind
):
    flags = _priced(tmp_path, deployment(tmp_path))
    charged = []
    for skip in ((), ("--host-skip", ",".join(SKIP))):
        r = deployment(tmp_path)
        _install(tmp_path, monkeypatch, r, *flags, *skip)
        r.forward(BATCHES[kind]())
        charged.append(dict(r.compass_host.segments))
    without, under = charged

    assert all(without[s] > 0 for s in HOST_SEGMENTS)
    assert {s: under[s] for s in SKIP} == dict.fromkeys(SKIP, 0.0)
    rest = [s for s in SEGMENTS if s not in SKIP]
    assert {s: under[s] for s in rest} == {s: without[s] for s in rest}


def test_every_entry_and_each_pipeline_stage_skips_them_and_run_json_states_them(
    tmp_path,
):
    """Two entries through `compass run`'s own parser: one bare, and a
    pipeline's that skips W_launch, whose first stage's part skips W_pre of its
    own and whose second holds none; each stage as the runner reads it."""
    stages = [{"skip": ["W_pre"]}, {}]
    piped = {"key": {}, "laws": {}, "skip": ["W_launch"], "stages": stages}
    laws = []
    for name, host in (("bare", {"key": {}, "laws": {}}), ("piped", piped)):
        (law := tmp_path / f"{name}.json").write_text(json.dumps({"host": host}))
        laws += ["--host-laws", str(law)]
    argv = [*_platform(tmp_path), "--step-roofline", *laws, "--host-skip", "W_post,E"]

    run = runfile.build(
        drive_run._parser().parse_args(argv), ["--model", str(tmp_path)]
    )

    bare, pipeline = run["host"]
    assert bare["skip"] == SKIP
    read = [stage_part(pipeline, 2, s, "host laws")["skip"] for s in (0, 1)]
    assert read == [["E", "W_post", "W_pre"], ["E", "W_launch", "W_post"]]
    # What compass run adds to its run.json once its server stops.
    (tmp_path / RUN_JSON).write_text("{}")
    (tmp_path / RUN_FILE).write_text(json.dumps(run))
    drive_run.write_grading(tmp_path, None)
    written = json.loads((tmp_path / RUN_JSON).read_text())
    every = ["E", "W_launch", "W_post", "W_pre"]
    assert written["what_if"] == {compass_run.HOST_SKIP: every}


def test_a_deployment_s_two_sides_entries_skip_them_alike(tmp_path, monkeypatch):
    """`deploy.sh run`'s run file: the entry fitted under each side's engine
    config, which `planted_pair`'s prefill coefficient names, skips them, and
    the what-if key the script states in its run.json from that run file
    names them."""
    pair = planted_pair(tmp_path, monkeypatch)
    hosts = ["--host-laws", pair["P"][2], "--host-laws", pair["D"][2]]
    argv = [*_platform(tmp_path), "--step-roofline", *hosts, "--host-skip", "E,W_post"]
    args = runfile.deployment_parser().parse_args(argv)
    model = ["--model", str(tmp_path)]
    instances = {"prefill": [("prefill0", None)], "decode": [("decode0", None)]}

    run = runfile.deployment(args, model, model, "intra_node", instances, [])

    by_side = [(h["laws"]["prefill"], h["skip"]) for h in run["host"]]
    assert by_side == [({"E": [0, 0, 0]}, SKIP), ({"E": [1, 0, 0]}, SKIP)]
    assert compass_run.what_if(run) == {compass_run.HOST_SKIP: SKIP}


def test_the_flag_beside_no_host_laws_refuses_naming_it(tmp_path):
    refused = "--host-skip E,W_post: a run without --host-laws charges no host time"
    with pytest.raises(ValueError, match=f"^{refused}"):
        build(tmp_path, *_stub(tmp_path), "--host-skip", "E,W_post")


def test_a_segment_outside_segments_refuses_naming_the_flag(capsys):
    parser = argparse.ArgumentParser()
    runfile.add_arguments(parser)

    with pytest.raises(SystemExit):
        parser.parse_args([*PARSED, "--host-skip", "E,W_mid"])
    assert "argument --host-skip: 'W_mid': no host segment" in capsys.readouterr().err


def test_a_bundle_s_run_flags_give_every_segment_back():
    """`compass run --export` writes a list's run flags a value each, and its
    replay parses them with `compass run`'s parser, the store given apart."""
    parser = drive_run._parser()
    args = parser.parse_args([*PARSED, "--step-roofline", "--host-skip", "W_post,E"])

    words = bundle._run_flags(parser, args, lambda dest, value: value)

    assert parser.parse_args([*words, *PARSED[-2:]]).host_skip == ["W_post", "E"]
