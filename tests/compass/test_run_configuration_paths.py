# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A run's configuration holds no path it read an input at: one command, run
from one store copied whole to two roots with its law file and acceptance
record at two paths, reads as one configuration naming neither root, and its
step table's header as one line, while each run file still holds each path the
run reads at. An acceptance file with other bytes reads as another
configuration. A lone server's run file is `compass run`'s, a deployment's
`runfile.prefill_decode`'s."""

import argparse
import json
import shutil

import platforms
import pytest
from test_drive_runfile_law_file import law_file
from test_law_file_readings import law_member
from test_memory_readings import DOCUMENT
from test_run_measured_acceptance import mtp
from test_run_step_grid import deployment, publish

from compass.cost.records import STEPS
from compass.engines.atom import run as compass_run
from compass.engines.atom.drive import run as drive_run
from compass.engines.atom.drive import runfile, serve
from compass.engines.atom.run import memory

#: A decode record's accepted-draft histogram, one draft a step.
HISTOGRAM = {"draft_tokens": 1, "distribution": {"0": 3, "1": 5}}


def inputs(root) -> str:
    """A store under `root` holding a step grid bundle, memory readings and
    platform readings, a law file there carrying host laws and memory
    readings, and a record whose one DP rank drew `HISTOGRAM`; the bundle's
    token."""
    r = deployment(root)
    platforms.flags(root / "store", DOCUMENT, root)
    law_file(root, r, **{memory.LAW_MEMBER: law_member(r)})
    steps = root / "record" / STEPS
    steps.mkdir(parents=True)
    (steps / compass_run.ACCEPTANCE_FILE.format(0)).write_text(json.dumps(HISTOGRAM))
    return publish(root, r).key.token()


def lone(monkeypatch, root, token) -> dict:
    """The run file `compass run` serves the model at `root` with, from the
    inputs under `root`."""
    seen = {}
    monkeypatch.setattr(serve, "serve", lambda *a, run, **_: seen.update(run=run))
    monkeypatch.setattr(drive_run, "write_grading", lambda *a: None)
    drive_run.main(
        [
            *flags(root, token),
            "--out",
            str(root / "out"),
            "--acceptance-record",
            str(root / "record"),
            "--",
            "--model",
            str(root),
            *mtp(1),
        ]
    )
    return seen["run"]


def deployed(monkeypatch, root, token) -> dict:
    """The run file `deploy.sh run` builds for one prefill and one decode
    instance, both drafting, from the inputs under `root`."""
    parser = argparse.ArgumentParser()
    runfile.add_arguments(parser)
    parser.add_argument("--acceptance-record")
    args = parser.parse_args(
        [*flags(root, token), "--acceptance-record", str(root / "record")]
    )
    side = ["--model", str(root), *mtp(1)]
    return runfile.prefill_decode(args, side, side, "intra_node")


def flags(root, token) -> list[str]:
    """The run-file flags pricing by the inputs under `root`."""
    store = root / "store"
    platform = platforms.flags(store, DOCUMENT, root)
    law = str(root / "law.json")
    return ["--step-grid", token, "--host-laws", law, *platform, "--store", str(store)]


def header(run, root) -> str:
    """The configuration line of the step table `run`'s authority writes."""
    (root / "out").mkdir(exist_ok=True)
    authority = compass_run._RecordingAuthority(run | {"out_dir": str(root / "out")})
    return authority.steps.text().split("\n")[0]


@pytest.fixture(params=[lone, deployed], ids=["lone", "deployment"])
def built(request, monkeypatch, tmp_path):
    """The run file of one command from the inputs at ``a``, and from their
    copy at ``b``."""
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    token = inputs(a)
    shutil.copytree(a, b)
    return {root: request.param(monkeypatch, root, token) for root in (a, b)}


def test_one_command_from_two_copies_reads_as_one_configuration_at_neither_path(
    built, tmp_path
):
    (a, run_a), (b, run_b) = built.items()

    held = compass_run.configuration(run_a)

    assert held == compass_run.configuration(run_b)
    assert str(tmp_path) not in json.dumps(held)
    assert header(run_a, a) == header(run_b, b)


def test_each_run_file_holds_each_path_its_run_reads_at(built):
    for root, run in built.items():
        store = str((root / "store").resolve())

        assert run["store"] == run[compass_run.STEP_GRID]["store"] == store
        assert [c["law"] for c in run[memory.CARRIED]] == [str(root / "law.json")]
        record = str((root / "record").resolve())
        assert run[compass_run.ACCEPTANCE_RECORD] == record


def test_an_acceptance_file_with_other_bytes_reads_as_another_configuration(built):
    (_, run_a), (b, run_b) = built.items()
    drawn = b / "record" / STEPS / compass_run.ACCEPTANCE_FILE.format(0)
    drawn.write_text(json.dumps(HISTOGRAM | {"distribution": {"0": 4, "1": 4}}))

    held, moved = map(compass_run.configuration, (run_a, run_b))

    assert [k for k in held if held[k] != moved[k]] == [compass_run.ACCEPTANCE_RECORD]
