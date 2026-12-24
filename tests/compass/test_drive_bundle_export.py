# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`compass run --export B`: a calibration's bundle.

The run is `test_run_lacking`'s: a step linear law and host laws by token, the
memory readings and the platform readings, in a store that also holds another
configuration's law, host laws and readings, and a speculative record's
acceptance. Export copies the four entries the run reads, each whole, and each
file the command names outside the tree, and its manifest's command, run on
the bundle alone, lacks nothing and reads as the export's configuration."""

import hashlib
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import platforms
import pytest
from test_drive_runfile_measured import host_laws, step_linear
from test_memory_readings import DOCUMENT, publish_readings
from test_run_lacking import COVERED, checked, served
from test_run_measured_acceptance import mtp
from test_run_step_grid import deployment

from compass.cost import node
from compass.cost.artifacts import ArtifactStore, Kind
from compass.cost.records import STEPS
from compass.engines.atom import run as compass_run
from compass.engines.atom.drive import bundle, lacking, runfile
from compass.engines.atom.drive import run as drive_run
from compass.engines.atom.run.step_grid import TABLES as TABLES_PREFIX

#: The stack the export records, as `identity._stack` reads one.
STACK = {"rocm": "7.2.4", "aiter": "183a6ce66", "rccl": "2.27.7", "torch": "2.10.0"}
#: A decode record's accepted-draft histogram, one draft a step.
HISTOGRAM = {"draft_tokens": 1, "distribution": {"0": 3, "1": 5}}
#: Two aiter tables outside the tree under one file name, by variable.
TABLES = {
    "AITER_CONFIG_EXPORT_A": "a/table.csv",
    "AITER_CONFIG_EXPORT_B": "b/table.csv",
}


@pytest.fixture(autouse=True)
def stack_and_no_switch(monkeypatch):
    """`STACK` as this process's, and no aiter table or run switch set,
    whatever the environment sets."""
    monkeypatch.setattr(node, "_stack", lambda: STACK)
    for name in [*os.environ]:
        if name.startswith(TABLES_PREFIX) or name in compass_run.RUN_SWITCHES:
            monkeypatch.delenv(name)


@pytest.fixture
def source(tmp_path, monkeypatch):
    """The run's flags and ATOM arguments, the store's entries it does not
    read, and its datasheet: its inputs under `tmp_path`, under two aiter
    tables outside the tree and one inside it."""
    for name, path in TABLES.items():
        (tmp_path / path).parent.mkdir()
        (tmp_path / path).write_text(name)
        monkeypatch.setenv(name, str(tmp_path / path))
    monkeypatch.setenv("AITER_CONFIG_EXPORT_C", bundle.__file__)
    r = deployment(tmp_path, capture_sizes=COVERED)
    served(monkeypatch, r.config)
    store = tmp_path / "store"
    other = SimpleNamespace(config=SimpleNamespace(**vars(r.config)))
    other.config.kv_cache_block_size = 32
    others = {
        ArtifactStore(store).directory_for(publish_readings(store, other.config)),
        step_linear(tmp_path, other).directory,
        host_laws(tmp_path, other).directory,
    }
    law, host = step_linear(tmp_path, r), host_laws(tmp_path, r)
    steps = tmp_path / "record" / STEPS
    steps.mkdir(parents=True)
    (steps / compass_run.ACCEPTANCE_FILE.format(0)).write_text(json.dumps(HISTOGRAM))
    platform = platforms.flags(store, DOCUMENT, tmp_path)
    flags = ["--step-linear", law.key.token(), "--host-laws", host.key.token()]
    flags += [*platform, "--store", str(store)]
    flags += ["--acceptance-record", str(tmp_path / "record")]
    return SimpleNamespace(
        flags=flags,
        atom=["--model", str(tmp_path), *mtp(1)],
        others=others,
        sheet=platform[1],
    )


@pytest.fixture
def exported(source, tmp_path, monkeypatch, capsys):
    """The bundle `compass run --export` writes of `source`'s run, beside a
    host address, the image's base, an offload variable and a per-run flag."""
    for name, value in (("ATOM_HOST_IP", "10.0.0.1"), ("ATOM_BASE_IMAGE", "img")):
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("OFFLOAD_LOAD_WORKERS", "4")
    b = tmp_path / "bundle"
    argv = [*source.flags, "--ids-by-ref", "--export", str(b), "--", *source.atom]
    drive_run.main(argv)
    capsys.readouterr()
    return b, json.loads((b / bundle.MANIFEST).read_text())


def replayed(manifest, b, model) -> tuple[list, list, dict]:
    """The manifest's command as a replay takes it, each path into `b` or the
    tree: its run flags, its store `b`'s; ATOM's arguments, `model` for
    ``{model}``; and its variables."""

    def at(word: str) -> str:
        if word.startswith(bundle.IN_TREE):
            return str(bundle.TREE / word.removeprefix(bundle.IN_TREE))
        return str(b / word) if word.startswith(f"{bundle.INPUTS}/") else word

    run = [at(word) for word in manifest["run"]] + ["--store", str(b / "store")]
    atom = [str(model) if word == bundle.MODEL else word for word in manifest["args"]]
    return run, atom, {k: at(v) for k, v in manifest["env"]["process"].items()}


def test_export_copies_the_four_entries_the_run_reads_and_lacks_nothing_on_them(
    exported, source, tmp_path, monkeypatch
):
    b, manifest = exported
    store, copied = tmp_path / "store", b / "store"
    read = {p.relative_to(store) for p in store.glob("*/[!.]*")} - {
        p.relative_to(store) for p in source.others
    }

    assert len(read) == 4
    assert {p.relative_to(copied) for p in copied.glob("*/*")} == read
    for entry in manifest["entries"]:
        key = ArtifactStore(copied).key_from_token(Kind(entry["kind"]), entry["token"])
        assert ArtifactStore(copied).read(key).digest == entry["digest"]
        assert ArtifactStore(store).read(key).digest == entry["digest"]
    for name, digest in manifest["inputs"].items():
        body = (b / bundle.INPUTS / name).read_bytes()
        assert "sha256:" + hashlib.sha256(body).hexdigest() == digest

    for gone in (store, tmp_path / "record", tmp_path / "a", tmp_path / "b"):
        shutil.rmtree(gone)
    Path(source.sheet).unlink()
    run, atom, env = replayed(manifest, b, tmp_path)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    args = drive_run._parser().parse_args([*run, "--check"])

    lacks, _ = lacking.lacking(args, atom)

    assert lacks == []
    again = runfile.build(args, atom)
    again[compass_run.ACCEPTANCE_RECORD] = args.acceptance_record
    assert bundle.configuration_digests(again) == manifest["configuration"]


def test_the_manifest_writes_each_path_into_b_or_the_tree_and_no_per_run_flag(
    exported, source
):
    _, manifest = exported
    run, process = manifest["run"], manifest["env"]["process"]
    sheet = source.sheet.rsplit("/", 1)[-1]

    assert manifest["command"] == "compass run"
    assert manifest["args"] == ["--model", bundle.MODEL, *mtp(1)]
    assert run[run.index("--device") + 1] == f"inputs/{sheet}"
    assert run[run.index("--acceptance-record") + 1] == "inputs/record"
    assert not {"--store", "--ids-by-ref", "--export"} & set(run)
    assert sorted(manifest["inputs"]) == sorted(
        [sheet, "record/steps/dp0.acceptance.json", "table.csv", "table-1.csv"]
    )
    assert process["AITER_CONFIG_EXPORT_A"] == "inputs/table.csv"
    assert process["AITER_CONFIG_EXPORT_B"] == "inputs/table-1.csv"
    tree = f"{bundle.IN_TREE}compass/engines/atom/drive/bundle.py"
    assert process["AITER_CONFIG_EXPORT_C"] == tree
    assert process["OFFLOAD_LOAD_WORKERS"] == "4"
    assert not {"ATOM_HOST_IP", "ATOM_BASE_IMAGE"} & process.keys()
    assert manifest["made"]["tree"]["atom"] == compass_run.atom_digest()
    assert manifest["made"]["stack"] == STACK
    # "mark" and 1e7, digested as JSON with sorted keys and no whitespace.
    assert manifest["configuration"]["on_refusal"] == "sha256:839ad40585f204dd"
    assert manifest["configuration"]["bound_s"] == "sha256:5737eea195ae4de0"


def _lacking_memory(tmp_path, monkeypatch, argv):
    shutil.rmtree(tmp_path / "store" / Kind.MEMORY_READINGS.value)
    return argv


def _backend_op_graph(tmp_path, monkeypatch, argv):
    at = argv.index("--step-linear")
    return argv[:at] + ["--op-graph"] + argv[at + 2 :]


#: Each refusal: how the command or its tree changes, and the words it names.
REFUSALS = {
    "a lacking input": (
        _lacking_memory,
        "lacking memory readings: missing\n  refused: ",
        "made by: compass measure memory --gpu G",
    ),
    "op graph": (_backend_op_graph, "refuses --op-graph"),
    "coverage": (lambda t, m, a: [*a, "--coverage", str(t)], "refuses --coverage"),
    "check": (lambda t, m, a: [*a, "--check"], "refuses --check"),
    "run switch": (
        lambda t, m, a: m.setenv("COMPASS_HOST_QUEUE", "1") or a,
        "refuses the run switch COMPASS_HOST_QUEUE set",
    ),
    "join": (lambda t, m, a: ["--join", str(t / "run.json"), *a], "refuses --join"),
    "a b holding a file": (
        lambda t, m, a: (t / "bundle" / "held").write_text("") or a,
        "it holds something",
    ),
}


@pytest.mark.parametrize("case", REFUSALS)
def test_export_refuses_by_name_and_leaves_b_as_it_was(
    case, source, tmp_path, monkeypatch
):
    b = tmp_path / "bundle"
    b.mkdir()
    changed, *named = REFUSALS[case]
    argv = changed(tmp_path, monkeypatch, [*source.flags, "--export", str(b)])
    before = sorted(b.iterdir())

    with pytest.raises(ValueError) as refused:
        drive_run.main([*argv, "--", *source.atom])

    assert all(words in str(refused.value) for words in named)
    assert sorted(b.iterdir()) == before
    assert not list(tmp_path.glob(".bundle.*"))


def test_a_coverage_gap_is_carried_and_printed_as_check_prints_it(
    tmp_path, monkeypatch, capsys
):
    r = deployment(tmp_path)  # its ladder's rungs but 2 have no decode vector
    served(monkeypatch, r.config)
    law, host = step_linear(tmp_path, r), host_laws(tmp_path, r)
    flags = ["--step-linear", law.key.token(), "--host-laws", host.key.token()]
    assert checked(tmp_path, *flags) == 1
    printed = capsys.readouterr().out
    common = platforms.flags(tmp_path / "store", DOCUMENT, tmp_path)
    b = tmp_path / "bundle"

    drive_run.main(
        [*flags, *common, "--store", str(tmp_path / "store"), "--export", str(b)]
        + ["--", "--model", str(tmp_path)]
    )

    assert capsys.readouterr().out == printed
    assert f"lacking step linear law: {lacking.COVERAGE}" in printed
    entries = json.loads((b / bundle.MANIFEST).read_text())["entries"]
    assert law.key.token() in {e["token"] for e in entries}
