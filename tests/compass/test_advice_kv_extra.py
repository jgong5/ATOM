# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`compass advice` starts a 1P1D point's `deploy.sh` under each side's KV
settings, PREFILL_KV_EXTRA and DECODE_KV_EXTRA, which the script reads from its
own environment alone (#4527). MiniMax-M3.1's space sets its recipe's chunked
P/D transfer there; before, each instance alone took them, as ``--env`` words,
and the run was not chunked. The instances and router are `test_deploy_sh`'s
planted ones."""

import json
import signal
import subprocess
from pathlib import Path

import platforms
from test_advice_check import CELL_X
from test_deploy_sh import _tree_commit, _until, planted, router_hop  # noqa: F401
from test_memory_readings import DOCUMENT

from compass.engines.atom import run as compass_run
from compass.engines.atom.advice import check
from compass.tools.advice import space

SPACES = Path(__file__).resolve().parents[2] / "scripts" / "compass" / "spaces"
#: MiniMax-M3.1's 1P1D space on pit2.
M31 = SPACES / "minimax-m31-pd-pit2.json"
#: Each side's KV settings, which deploy.sh reads from its own environment.
EXTRAS = ("PREFILL_KV_EXTRA", "DECODE_KV_EXTRA")


def _kv(d: Path, name: str) -> dict:
    return json.loads(json.loads((d / f"{name}.argv.json").read_text())[-1])


def test_a_point_of_the_m3_1_space_runs_its_prefill_s_chunked_transfer(
    tmp_path, planted  # noqa: F811
):
    """Each side's setting from the space's common variables reaches its kv
    config, and the run file is chunked, ids inline (#4522); each instance
    still holds both among its variables."""
    env, _ = planted
    env["PLANTED_BUILD"] = f"{_tree_commit()} clean"
    common = json.loads(M31.read_text())["common"]["env"]
    kv = {n: common[n] for n in EXTRAS}
    flags = platforms.flags(tmp_path / "store", DOCUMENT, tmp_path)
    given = {
        "model": str(tmp_path),
        "machine": {"device": flags[1], "ptl": flags[3]},
        "store": str(tmp_path / "store"),
        "workload": {"traces": "/t.jsonl", "select": "agentx", "concurrency": [8]},
        "slo": {},
        "common": {"basis": "M3.1", "env": kv, **CELL_X},
        "dimensions": {"shape": {"1p1d": {"deployment": "1p1d"}}},
    }
    (tmp_path / "space.json").write_text(json.dumps(given))
    expansion = space.expand(tmp_path / "space.json")
    (candidate,), (point,) = expansion["candidates"], expansion["points"]
    d = tmp_path / "d"
    command, served = check.serving(
        expansion["machine"], candidate, point, {"law": {}}, given["store"], d
    )
    stub = ["--step-stub", str(tmp_path / "stub.json"), *router_hop(tmp_path)]
    words = ["bash", *map(str, command[:3]), *stub, *map(str, command[3:])]

    script = subprocess.Popen(
        words, env=env | served, cwd=tmp_path, stdout=subprocess.PIPE, text=True
    )
    try:
        _until(d / "server.json", script)
    finally:
        script.send_signal(signal.SIGTERM)
        script.communicate(timeout=60)

    run = json.loads((d / "run_file.json").read_text())
    assert run.get(compass_run.KV_CHUNKED) is True
    assert run[compass_run.IDS_BY_REF] is False
    prefill, decode = _kv(d, "prefill"), _kv(d, "decode")
    assert prefill.get("enable_chunked_transfer") is True
    assert decode["pd_admission"] == json.loads(kv["DECODE_KV_EXTRA"])["pd_admission"]
    assert served == kv
    for name in ("prefill", "decode"):
        ran = json.loads((d / f"{name}.env.json").read_text())
        assert {n: ran.get(n) for n in kv} == kv
