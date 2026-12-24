# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`compass run --bundle B`: a bundle's check, and its replay.

The bundle is `test_drive_bundle_export`'s, of a run reading a step linear law,
host laws, memory and platform readings, a datasheet, aiter tables and an
acceptance record outside the tree. It replays from a copy elsewhere, with its
source's store and files gone, through `test_drive_trace_steps`'s planted
server, which first writes the environment it was started with."""

import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import platforms
import pytest
import test_drive_trace_steps
from test_drive_bundle_export import (  # noqa: F401  the fixtures
    exported,
    source,
    stack_and_no_switch,
)
from test_drive_runfile import host_laws, step_linear
from test_drive_trace_steps import IDENTITY, plant_module
from test_memory_readings import DOCUMENT
from test_run_lacking import checked, served
from test_run_step_grid import deployment

from compass.cost.artifacts.store import ENTRY_FILE, recording
from compass.cost.records import RUN_FILE, RUN_JSON
from compass.cost.spec import layers
from compass.engines.atom import run as compass_run
from compass.engines.atom.drive import bundle, runfile, serve
from compass.engines.atom.drive import run as drive_run

#: A server start, which `served` replaces.
SERVE = serve.serve
#: The planted server, which first writes its environment to `PLANTED_ENV`.
SEEING = (
    "import json, os\n"
    'json.dump(dict(os.environ), open(os.environ["PLANTED_ENV"], "w"))\n'
) + test_drive_trace_steps.PLANTED
#: The datasheet field a tree's copy changes.
FLOPS = "device.compute.bf16_flops"


@pytest.fixture(autouse=True)
def environment():
    """This process's variables as they were, whatever a replay set."""
    with mock.patch.dict(os.environ):
        yield


def replaying(b, *flags, atom=None) -> list[str]:
    """`compass run --bundle b` with `flags`, ATOM's arguments `atom`, else the
    model of `b`'s parent."""
    model = ["--model", str(Path(b).parent)] if atom is None else atom
    return ["--bundle", str(b), *flags, "--", *model]


def planted(tmp_path, monkeypatch) -> Path:
    """Serve from `SEEING`, whose record is one empty engine file; the file it
    writes its environment to."""
    monkeypatch.setattr(serve, "serve", SERVE)
    plant_module(tmp_path, monkeypatch, SEEING)
    monkeypatch.setattr(serve, "identity", lambda *args: IDENTITY)
    record = tmp_path / "planted"
    record.mkdir()
    (record / "dp0.engine.json").write_text("{}")
    monkeypatch.setenv("PLANTED_RECORD", str(record))
    monkeypatch.setenv("PLANTED_ENV", str(tmp_path / "env.json"))
    return tmp_path / "env.json"


def test_a_copied_bundle_hands_its_server_its_source_run_s_configuration_and_variables(
    exported, source, tmp_path, monkeypatch  # noqa: F811
):
    b, _ = exported
    ran = runfile.build(drive_run._parser().parse_args(source.flags), source.atom)
    ran[compass_run.ACCEPTANCE_RECORD] = str(tmp_path / "record")
    configuration = compass_run.configuration(ran)
    elsewhere = tmp_path / "elsewhere" / "copy"
    shutil.copytree(b, elsewhere)
    for gone in (b, tmp_path / "store", tmp_path / "record", tmp_path / "a"):
        shutil.rmtree(gone)
    Path(source.sheet).unlink()
    seen = planted(tmp_path, monkeypatch)
    for name, value in (("ATOM_OWN", "1"), ("OFFLOAD_LOAD_WORKERS", "8")):
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("ATOM_BASE_IMAGE", "mine")
    monkeypatch.setenv("AITER_CONFIG_EXPORT_A", str(tmp_path / "mine.csv"))
    out = tmp_path / "out"

    drive_run.main(
        replaying(elsewhere, "--out", str(out), "--ids-by-ref", atom=source.atom[:2])
    )

    handed = json.loads((out / RUN_FILE).read_text())
    replayed = compass_run.configuration(handed)
    assert replayed.keys() == configuration.keys()
    for key, value in configuration.items():
        assert replayed[key] == value, key
    assert handed["store"] == str((elsewhere / bundle.STORE).resolve())
    assert handed[compass_run.IDS_BY_REF] is True
    env = json.loads(seen.read_text())
    assert "ATOM_OWN" not in env
    assert env["OFFLOAD_LOAD_WORKERS"] == "4" and env["ATOM_BASE_IMAGE"] == "mine"
    copied = elsewhere.resolve() / bundle.INPUTS
    assert env["AITER_CONFIG_EXPORT_A"] == str(copied / "table.csv")
    assert env["AITER_CONFIG_EXPORT_B"] == str(copied / "table-1.csv")
    assert env["AITER_CONFIG_EXPORT_C"] == bundle.__file__


def test_another_atom_digest_refuses_naming_both_and_the_commit_before_any_read(
    exported, monkeypatch  # noqa: F811
):
    b, manifest = exported
    monkeypatch.setattr(compass_run, "atom_digest", lambda: "0" * 64)

    with recording() as read, pytest.raises(ValueError) as refused:
        drive_run.main(replaying(b, "--check"))

    made = manifest["made"]["tree"]
    assert all(word in str(refused.value) for word in (*made.values(), "0" * 64))
    assert read == []


def _entry(b) -> tuple[str, Path]:
    """The token of the bundle `b`'s first listed entry, and its directory."""
    listed = json.loads((b / bundle.MANIFEST).read_text())["entries"][0]
    (directory,) = (b / bundle.STORE / listed["kind"]).glob(f"*{listed['token']}")
    return listed["token"], directory


def _document_changed(b, origin, monkeypatch):
    token, directory = _entry(b)
    (directory / ENTRY_FILE).write_bytes((directory / ENTRY_FILE).read_bytes() + b" ")
    return [f"entry {token} changed: its document digests"]


def _member_changed(b, origin, monkeypatch):
    token, directory = _entry(b)
    member = next(p for p in sorted(directory.iterdir()) if p.name != ENTRY_FILE)
    member.write_bytes(member.read_bytes() + b" ")
    return [f"entry {token} changed", f"its {member.name} changed"]


def _entry_missing(b, origin, monkeypatch):
    token, directory = _entry(b)
    shutil.rmtree(directory)
    return [f"entry {token}: ", f"end in '{token}'"]


def _entry_unlisted(b, origin, monkeypatch):
    other = min(origin.others)
    shutil.copytree(other, b / bundle.STORE / other.parent.name / other.name)
    return [f"store/{other.parent.name}/{other.name}/{ENTRY_FILE}: unlisted"]


def _file_changed(b, origin, monkeypatch):
    (b / bundle.INPUTS / "table.csv").write_text("another table")
    return ["inputs/table.csv changed: listed sha256:"]


def _file_missing(b, origin, monkeypatch):
    (b / bundle.INPUTS / "table.csv").unlink()
    return ["inputs/table.csv: missing"]


def _file_unlisted(b, origin, monkeypatch):
    (b / bundle.INPUTS / "record" / "dp1.acceptance.json").write_text("{}")
    return ["inputs/record/dp1.acceptance.json: unlisted"]


def _run_switch(b, origin, monkeypatch):
    monkeypatch.setenv("COMPASS_HOST_QUEUE", "1")
    return ["refuses the run switch COMPASS_HOST_QUEUE set"]


def _another_engine(b, origin, monkeypatch):
    config = SimpleNamespace(**vars(drive_run._config([])))
    config.kv_cache_block_size = 32
    monkeypatch.setattr(drive_run, "_config", lambda atom_args, arch=None: config)
    return ["refuses what the run lacks:", "lacking step linear law"]


@pytest.mark.parametrize(
    "case",
    [
        _document_changed,
        _member_changed,
        _entry_missing,
        _entry_unlisted,
        _file_changed,
        _file_missing,
        _file_unlisted,
        _run_switch,
        _another_engine,
    ],
)
def test_the_check_refuses_by_name_before_any_server(
    case, exported, source, monkeypatch  # noqa: F811
):
    b, _ = exported
    named = case(b, source, monkeypatch)

    with pytest.raises(ValueError) as refused:
        drive_run.main(replaying(b, "--out", str(b.parent / "out")))

    assert all(words in str(refused.value) for words in named), refused.value
    assert not (b.parent / "out").exists()


#: Each refusal of what stands beside --bundle: the flags given, ATOM's
#: arguments, else the model's, and the words it names, ``{b}`` the bundle and
#: ``{ptl}`` its --ptl.
BESIDE = {
    "a replayed flag": (
        ["--ptl", "{other}"],
        None,
        ["--ptl {other} here, --ptl {ptl}"],
    ),
    "a flag the bundle holds none of": (
        ["--step-roofline", "--coverage", "x"],
        None,
        ["--coverage x here, none", "--step-roofline here, none in the bundle"],
    ),
    "the store": (["--store", "s"], None, ["--store s here, --store {b}/store"]),
    "no model": ([], [], ["names no model: give -- --model DIR"]),
    "join": (["--join", "run.json"], None, ["refuses --join"]),
    "export": (["--export", "e"], None, ["refuses --export"]),
}


@pytest.mark.parametrize("case", BESIDE)
def test_what_stands_beside_the_bundle_refuses_naming_both_values(
    case, exported, monkeypatch  # noqa: F811
):
    b, manifest = exported
    flags, atom, named = BESIDE[case]
    ptl = manifest["run"][manifest["run"].index("--ptl") + 1]
    other = {"enabled": "disabled", "disabled": "enabled"}[ptl]
    flags = [flag.format(other=other) for flag in flags]

    with pytest.raises(ValueError) as refused:
        drive_run.main(replaying(b, "--out", "d", *flags, atom=atom))

    fields = {"b": b.resolve(), "ptl": ptl, "other": other}
    assert all(w.format(**fields) in str(refused.value) for w in named), refused.value


def test_out_beside_a_deploy_sh_bundle_names_the_command_that_replays_it(
    exported,  # noqa: F811
):
    b, manifest = exported
    (b / bundle.MANIFEST).write_text(json.dumps(manifest | {"command": "deploy.sh"}))

    with pytest.raises(ValueError) as refused:
        drive_run.main(replaying(b, "--out", "d"))

    assert f"deploy.sh d run --bundle {b.resolve()}" in str(refused.value)


def test_a_decode_rung_with_no_vector_prints_as_check_prints_it_and_passes(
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
    capsys.readouterr()

    drive_run.main(replaying(b, "--check"))

    assert capsys.readouterr().out == printed


def test_a_datasheet_this_tree_holds_apart_from_the_export_s_moves_machine(
    source, tmp_path, monkeypatch, capsys  # noqa: F811
):
    sheet = json.loads(Path(source.sheet).read_text())
    for tree, scale in (("export", 1), ("replay", 2)):
        (tmp_path / tree / "devices").mkdir(parents=True)
        held = sheet | {FLOPS: sheet[FLOPS] * scale}
        (tmp_path / tree / "devices" / "sheet.json").write_text(json.dumps(held))
    flags = ["sheet" if flag == source.sheet else flag for flag in source.flags]
    monkeypatch.setattr(layers, "ROOT", tmp_path / "export")
    b = tmp_path / "bundle"
    drive_run.main([*flags, "--export", str(b), "--", *source.atom])
    monkeypatch.setattr(layers, "ROOT", tmp_path / "replay")

    with pytest.raises(ValueError) as refused:
        drive_run.main(replaying(b, "--check", atom=source.atom[:2]))

    assert f"from its export's at machine{bundle.MOVED}" in str(refused.value)


#: The planted server, which first writes its arguments where `SEEING` writes
#: its environment.
ARGUING = (
    "import json, os, sys\n"
    'json.dump(sys.argv, open(os.environ["PLANTED_ENV"], "w"))\n'
) + test_drive_trace_steps.PLANTED
#: A free-tier change: ATOM's scheduler reads it, and no key of the bundle's.
FREE = ["--long-prefill-token-threshold", "4096"]
#: Each change a replay takes, by what-if key: its run flags, the ATOM
#: arguments after the model, and the what-if keys its run.json states.
CHANGES = {
    "free tier": ([], FREE, {}),
    "host_additive": (["--host-additive"], [], {"host_additive": True}),
    "host.skip": (["--host-skip", "E,W_pre"], [], {"host.skip": ["E", "W_pre"]}),
    "device_time_factor": (
        ["--device-time-factor", "decode=0.5"],
        [],
        {"device_time_factor": {"decode": 0.5}},
    ),
    "kv_blocks_factor": (["--kv-blocks-factor", "2"], [], {"kv_blocks_factor": 2}),
}


@pytest.mark.parametrize("case", ["free tier", *compass_run.WHAT_IF])
def test_a_free_tier_change_and_each_what_if_flag_replay_beside_the_bundle(
    case, exported, source, tmp_path, monkeypatch  # noqa: F811
):
    b, _ = exported
    flags, atom, what_if = CHANGES[case]
    seen = planted(tmp_path, monkeypatch)
    plant_module(tmp_path, monkeypatch, ARGUING)
    out = tmp_path / "out"

    drive_run.main(
        replaying(b, "--out", str(out), *flags, atom=[*source.atom[:2], *atom])
    )

    assert json.loads((out / RUN_JSON).read_text())["what_if"] == what_if
    argv = json.loads(seen.read_text())
    if atom:
        assert argv[argv.index(atom[0]) :][:2] == atom


def test_a_change_that_moves_a_key_refuses_naming_it_before_any_server(
    exported, source, tmp_path, monkeypatch  # noqa: F811
):
    b, _ = exported
    config = drive_run._config([])

    def configured(atom_args, arch=None):
        """The bundle's config, at the max_num_seqs ATOM's arguments give."""
        held = SimpleNamespace(**vars(config))
        held.max_num_seqs = runfile._engine_args(atom_args).max_num_seqs
        return held

    monkeypatch.setattr(drive_run, "_config", configured)
    moved = [*source.atom[:2], "--max-num-seqs", str(config.max_num_seqs + 16)]

    with pytest.raises(ValueError) as refused:
        drive_run.main(replaying(b, "--out", str(tmp_path / "out"), atom=moved))

    said = str(refused.value)
    assert "lacking memory readings: missing" in said, said
    assert f'"max_num_seqs": {config.max_num_seqs + 16}' in said, said
    assert not (tmp_path / "out").exists()


def test_a_what_if_flag_leaves_the_seal_as_it_was(
    exported, source, monkeypatch  # noqa: F811
):
    b, _ = exported
    named = _document_changed(b, source, monkeypatch)

    with pytest.raises(ValueError) as refused:
        drive_run.main(replaying(b, "--out", str(b.parent / "out"), "--host-additive"))

    assert all(words in str(refused.value) for words in named), refused.value


def test_a_change_replaces_each_argument_it_gives_with_its_values():
    bundled = ["--model", "m", "--policy", "random", "--dp-aware", "-tp", "8"]
    bundled += ["--offset", "-1", "--sizes", "1", "2"]
    change = ["--policy", "round_robin", "-tp=4", "--offset", "2", "--sizes", "4"]

    assert bundle._changed(bundled, change) == ["--model", "m", "--dp-aware", *change]
