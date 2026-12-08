# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A deployment's bundle carries each side's KV setting, PREFILL_KV_EXTRA and
DECODE_KV_EXTRA, which `deploy.sh run` reads from its own environment alone
(#4527): export records each as set, and the replay runs under the bundle's,
none of the replaying process's own. The deployment's resolution is stubbed
here; `test_deploy_sh_bundle` exports and replays a resolved one."""

import json
import os
from pathlib import Path
from unittest import mock

import platforms
from test_memory_readings import DOCUMENT

from atom.compass import run as compass_run
from atom.compass.drive import bundle

SPACE = Path(__file__).resolve().parents[2] / "scripts" / "compass" / "spaces"
#: MiniMax-M3.1's 1P1D space's common variables.
COMMON = json.loads((SPACE / "minimax-m31-pd-pit2.json").read_text())["common"]
#: Each side's KV setting, as that space sets them.
KV = {name: COMMON["env"][name] for name in ("PREFILL_KV_EXTRA", "DECODE_KV_EXTRA")}


def _unswitched() -> dict:
    """This process's variables less the run switches, which a bundle refuses."""
    return {k: v for k, v in os.environ.items() if k not in compass_run.RUN_SWITCHES}


def test_a_deployment_s_export_records_each_side_s_kv_setting(tmp_path, monkeypatch):
    ranks = {compass_run.DP_WIDTHS["D"]: 1}
    monkeypatch.setattr(bundle, "_deployed", lambda *_: ranks)
    held = {}

    def written(b, read, run, body) -> None:
        held.update(body(bundle._Inputs(tmp_path / "inputs")))

    monkeypatch.setattr(bundle, "_written", written)
    sides = {"prefill": ([], [[]]), "decode": ([], [[]])}
    store, stub = tmp_path / "store", tmp_path / "stub.json"
    stub.write_text("{}")
    flags = [*platforms.flags(store, DOCUMENT, tmp_path), "--store", str(store)]
    flags += ["--step-stub", str(stub)]

    with mock.patch.dict(os.environ, _unswitched() | KV, clear=True):
        bundle.export_deployment(tmp_path / "b", flags, sides, [])

    assert {k: held["env"].get(k) for k in KV} == KV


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
