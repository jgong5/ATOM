# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A deployment's bundle carries each side's KV setting, PREFILL_KV_EXTRA and
DECODE_KV_EXTRA, which `deploy.sh run` reads from its own environment alone
(#4527): export records each as set, and the replay runs under the bundle's,
none of the replaying process's own. The configuration it compares states
the chunked transfer the prefill side's setting turns on, as `deploy.sh`'s run
file does, so a replay whose variables lost it is refused. The deployment's
resolution is stubbed here; `test_deploy_sh_bundle` exports and replays a
resolved one."""

import json
import os
from pathlib import Path
from unittest import mock

import platforms
import pytest
from test_memory_readings import DOCUMENT

from compass.engines.atom import run as compass_run
from compass.engines.atom.drive import bundle
from compass.engines.atom.drive import run as drive_run

SPACE = Path(__file__).resolve().parents[2] / "scripts" / "compass" / "spaces"
#: MiniMax-M3.1's 1P1D space's common variables.
COMMON = json.loads((SPACE / "minimax-m31-pd-pit2.json").read_text())["common"]
#: Each side's KV setting, as that space sets them.
KV = {name: COMMON["env"][name] for name in ("PREFILL_KV_EXTRA", "DECODE_KV_EXTRA")}


def _unswitched() -> dict:
    """This process's variables less the run switches, which a bundle refuses."""
    return {k: v for k, v in os.environ.items() if k not in compass_run.RUN_SWITCHES}


#: A side's variables as set, one naming a file that is not there.
WORDS = {"PREFILL_ENV": " ATOM_A=1  AITER_CONFIG_B=/gone/t.csv ", "DECODE_ENV": "C="}


def _exported(tmp_path, monkeypatch, b, held, prefills) -> dict:
    """The manifest `b`'s export writes under the variables `held`, its prefill
    instances' own words `prefills`, each side's resolution stubbed."""
    ranks = {compass_run.DP_WIDTHS["D"]: 1}
    monkeypatch.setattr(bundle, "_deployed", lambda *_: ranks)
    manifest = {}

    def written(b, read, run, body) -> None:
        manifest.update(body(bundle._Inputs(b / "inputs")))

    monkeypatch.setattr(bundle, "_written", written)
    sides = {"prefill": ([], prefills), "decode": ([], [[]])}
    store, stub = tmp_path / "store", tmp_path / "stub.json"
    stub.write_text("{}")
    flags = [*platforms.flags(store, DOCUMENT, tmp_path), "--store", str(store)]
    flags += ["--step-stub", str(stub)]

    with mock.patch.dict(os.environ, _unswitched() | held, clear=True):
        bundle.export_deployment(b, flags, sides, [])
    return manifest


@pytest.mark.parametrize("held", [KV, WORDS], ids=["kv", "words"])
def test_a_deployment_s_export_records_each_side_s_setting_as_set(
    tmp_path, monkeypatch, held
):
    manifest = _exported(tmp_path, monkeypatch, tmp_path / "b", held, [[]])

    with mock.patch.dict(os.environ, _unswitched(), clear=True):
        bundle._environment(tmp_path / "b", manifest)
        replayed = {name: os.environ.get(name) for name in held}

    assert {k: manifest["env"].get(k) for k in held} == replayed == held


@pytest.mark.parametrize(("at", "name"), [("a b", "t.csv"), ("b", "t u.csv")])
def test_a_side_s_file_replays_where_the_path_of_its_copy_holds_whitespace(
    tmp_path, monkeypatch, at, name
):
    """The bundle's own path, or the name of the file a side's link leads to. Of
    one variable's words the last wins, an instance's own over its side's, and
    a word naming no file stays as it is."""
    (tmp_path / name).write_text("side")
    (own := tmp_path / "own.csv").write_text("own")
    (link := tmp_path / "link.csv").symlink_to(tmp_path / name)
    table, gone = "AITER_CONFIG_A", "AITER_CONFIG_B"
    held = {"PREFILL_ENV": f"{table}={own} {table}={link} {gone}={own} {gone}=/gone"}
    held["DECODE_ENV"] = f"{table}={link}"
    b, prefills = tmp_path / at, [["--env", f"{table}={own}"], []]
    manifest = _exported(tmp_path, monkeypatch, b, held, prefills)
    replayed = {}
    monkeypatch.setattr(bundle, "_deployed", lambda *given: replayed.update(given[1]))
    for check in ("_held", "_compared"):
        monkeypatch.setattr(bundle, check, lambda *_: None)

    with mock.patch.dict(os.environ, _unswitched(), clear=True):
        bundle._deployment(b, manifest, ["--bundle", str(b)], ["--model", "m"])
        seen = {
            (side, k): drive_run.side_vars(side, os.environ) | bundle._own_env(own)
            for side, (_, owns) in replayed.items()
            for k, own in enumerate(owns)
        }

    read = {which: Path(env[table]).read_text() for which, env in seen.items()}
    assert read == {
        ("prefill", 0): "own",
        ("prefill", 1): "side",
        ("decode", 0): "side",
    }
    assert all(Path(env[table]).is_relative_to(b) for env in seen.values())
    assert seen["prefill", 1][gone] == "/gone"


def test_a_deployment_s_replay_runs_under_the_bundle_s_kv_settings_alone(tmp_path):
    env = {"process": {}, "PREFILL_KV_EXTRA": KV["PREFILL_KV_EXTRA"]}
    manifest = {"command": bundle.DEPLOY, "env": env}
    own = {name: "{}" for name in KV}  # the replaying machine's

    with mock.patch.dict(os.environ, _unswitched() | own, clear=True):
        bundle._environment(tmp_path, manifest)
        replayed = {name: os.environ.get(name) for name in KV}

    assert replayed == {
        "PREFILL_KV_EXTRA": KV["PREFILL_KV_EXTRA"],
        "DECODE_KV_EXTRA": None,
    }


def _deployment(tmp_path, monkeypatch) -> tuple:
    """`bundle._deployed`'s run flags and sides for a 1P1D deployment of one
    instance a side, each side's resolution and the run file's build stubbed."""
    monkeypatch.setattr(bundle, "_lacking", lambda *_: "nothing lacking")
    monkeypatch.setattr(bundle.runfile, "deployment", lambda *_: {"kv_link": "-"})
    store, stub = tmp_path / "store", tmp_path / "stub.json"
    flags = [*platforms.flags(store, DOCUMENT, tmp_path), "--store", str(store)]
    flags += ["--step-stub", str(stub)]
    sides = {side: (["--model", str(tmp_path)], [[]]) for side in ("prefill", "decode")}
    return bundle._deploy_parser().parse_args(flags), sides


def _deployed(args, sides, env) -> dict:
    """`bundle._deployed`'s run file under the variables `env`, this process's
    KV settings left out."""
    held = {k: v for k, v in _unswitched().items() if k not in KV} | env
    with mock.patch.dict(os.environ, held, clear=True):
        return bundle._deployed(args, sides, [], "deploy.sh B export")


def test_a_deployment_s_configuration_states_the_chunked_transfer(
    tmp_path, monkeypatch
):
    args, sides = _deployment(tmp_path, monkeypatch)

    chunked, decode_only = _deployed(args, sides, KV), _deployed(args, sides, {})

    assert chunked[compass_run.KV_CHUNKED] is True
    assert chunked[compass_run.IDS_BY_REF] is False
    assert compass_run.KV_CHUNKED in bundle.configuration_digests(chunked)
    assert compass_run.KV_CHUNKED not in decode_only


@pytest.mark.parametrize("exported", [KV, {}], ids=["chunked", "unchunked"])
def test_a_replay_whose_variables_lost_the_chunked_transfer_is_refused(
    tmp_path, monkeypatch, exported
):
    """A bundle exported under the settings refuses a replay without them,
    naming ``kv_chunked``, and ``kv_early_handoff``, which an unchunked
    prefill answers by ATOM's default; one exported without them, as every
    bundle before the key, compares as before."""
    args, sides = _deployment(tmp_path, monkeypatch)
    manifest = {
        "configuration": bundle.configuration_digests(_deployed(args, sides, exported))
    }

    replayed = _deployed(args, sides, {})

    if exported:
        with pytest.raises(
            ValueError, match="from its export's at kv_chunked, kv_early_handoff$"
        ):
            bundle._compared(tmp_path, replayed, manifest)
    else:
        bundle._compared(tmp_path, replayed, manifest)


@pytest.mark.parametrize(("switch", "early"), [(None, True), ("0", False)])
def test_a_deployment_s_configuration_states_its_prefill_s_early_answer(
    tmp_path, monkeypatch, switch, early
):
    """`deploy.sh`'s run file marks ``kv_early_handoff`` where its prefill
    answers early, ATOM_PD_EARLY_HANDOFF on unless 0, and so does the
    configuration a bundle compares: a replay whose variables turn it off is
    refused, naming the key."""
    args, sides = _deployment(tmp_path, monkeypatch)
    env = {} if switch is None else {"ATOM_PD_EARLY_HANDOFF": switch}
    monkeypatch.delenv("ATOM_PD_EARLY_HANDOFF", raising=False)

    run = _deployed(args, sides, env)

    assert run.get(compass_run.KV_EARLY_HANDOFF, False) is early
    if early:
        manifest = {"configuration": bundle.configuration_digests(run)}
        off = _deployed(args, sides, {"ATOM_PD_EARLY_HANDOFF": "0"})
        with pytest.raises(ValueError, match="from its export's at kv_early_handoff$"):
            bundle._compared(tmp_path, off, manifest)
