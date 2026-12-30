# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The c32 and c64 recipes' D engines, planned and keyed as ATOM plans them.

`run.mono_plan.plan_of` makes the plan summary of an engine config alone, by
ATOM's own refusals and build plans (`runner.target_plan`,
`draft_runner.draft_plan`), and `run.step_grid.keyed` keys it where mono
serves: the c32 recipe's D (TP8, standard MoE) and the c64 recipe's (DEP8 over
MegaMoE) on DeepSeek-V4.1-Flash's config, P/D's poll spacing (`COPY_SAFE`);
the c64 P's DEP4 is refused and keys nothing. A simulated run's engine names
its own runner, which answers `update_weights` with a refusal; it plans as the
ATOM runner it stands for, which takes no weight update. A config is keyed on
the arch it was resolved for, in the process it is handed to as well; one
resolved for none, in a process that declares none, is refused.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from test_mono_route import DEP8, TP8

from compass.engines.atom.run import mono_plan

#: DeepSeek-V4.1-Flash's config.json (`reference_manifest.json` beside it).
CONFIG = (
    Path(__file__).resolve().parents[1] / "models/deepseek_v41/fixtures/config.json"
)

PLANS = """
import json, sys, tempfile
from compass.engines.atom.capture import driverless
driverless.install(tempfile.mkdtemp(), "gfx950")
from compass.engines.atom.bench.measure import atom_config
from compass.engines.atom.run import COMPASS_RUNNER_QUALNAME, mono_plan
from compass.engines.atom.run.step_grid import keyed
out = {}
for name, args in json.loads(sys.argv[1]).items():
    c = atom_config(args, server=True)
    for runner in (c.runner_qualname, COMPASS_RUNNER_QUALNAME):
        c.runner_qualname = runner
        got = [
            mono_plan.refusal(c, "gfx950"),
            mono_plan.plan_of(c, "gfx950"),
            keyed(c, ladder=False).get("mono"),
        ]
        out.setdefault(name, []).append(got)
print("PLANS " + json.dumps(out))
"""

#: In a process that declares no device: a config resolved for each arch in a
#: child that declares it (`drive.run._config`), as `compass advice` and
#: `compass run --coverage` key theirs, then one resolved here.
RESOLVED = """
import json, sys
from compass.engines.atom.bench.measure import atom_config
from compass.engines.atom.drive.run import _config
from compass.engines.atom.run.step_grid import keyed
args = json.loads(sys.argv[1])
out = {}
for arch in ("gfx950", "gfx1250"):
    out[arch] = keyed(_config(args, arch), ladder=False).get("mono")
try:
    keyed(atom_config(args, server=True), ladder=False)
except ValueError as refused:
    out["here"] = str(refused)
print("RESOLVED " + json.dumps(out))
"""


def _model(tmp_path) -> str:
    model = tmp_path / "dsv41"
    model.mkdir()
    shutil.copy(CONFIG, model / "config.json")
    return str(model)


def _run(head: str, script: str, args, env: dict) -> dict:
    """The results `script` prints after `head`, run on `args` in a process of
    its own, under this one's environment and `env` (None: unset)."""
    env = {**os.environ, "AITER_LOG_LEVEL": "WARNING", **env}
    done = subprocess.run(
        [sys.executable, "-c", script, json.dumps(args)],
        check=False,
        capture_output=True,
        text=True,
        env={k: v for k, v in env.items() if v is not None},
        timeout=900,
    )
    line = [x for x in done.stdout.splitlines() if x.startswith(head + " ")]
    assert line, done.stderr[-3000:]
    return json.loads(line[0].removeprefix(head + " "))


def _args(model, role, *more):
    return [
        "--model", model, "--trust-remote-code", "--kv_cache_dtype", "fp8",
        "--block-size", "16", "--method", "dspark", "--num-speculative-tokens", "5",
        "--spec-decode-acceptance-length", "3.51", "--max-num-batched-tokens", "1024",
        "--cudagraph-mode", "FULL", "--level", "3", "--index-cache-dtype", "fp4",
        "--dspark-config", '{"confidence_schedule":false}',
        "--kv-transfer-config", json.dumps({"kv_connector": "mooncake", "kv_role": role}),
        *more,
    ]  # fmt: skip


def test_the_recipes_d_engines_plan_as_atom_does(tmp_path):
    """The c32 recipe's D (TP8, standard MoE) and the c64 recipe's (DEP8 over
    MegaMoE): ATOM's plans, P/D's poll spacing (`COPY_SAFE`), and keyed, under
    ATOM's runner and a simulated run's alike; the c64 P's DEP4 is refused,
    unkeyed."""
    model = _model(tmp_path)
    d, p = (model, "kv_consumer"), (model, "kv_producer")
    shapes = {
        "TP8": _args(*d, "-tp", "8", "--moe-backend", "standard",
                     "--all2all-backend", "none"),
        "DEP8": _args(*d, "-tp", "8", "--enable-dp-attention",
                      "--enable-expert-parallel", "--moe-backend", "mega"),
        "DEP4": _args(*p, "-tp", "4", "--enable-dp-attention",
                      "--enable-expert-parallel", "--moe-backend", "mega"),
    }  # fmt: skip
    env = {"ATOM_USE_CUSTOM_ALL_GATHER": "0", "ATOM_MONO_POLL_SLEEP_UNITS": None}
    got = _run("PLANS", PLANS, shapes, env)
    tp8 = [None, TP8, {"poll_sleep_units": 16, "custom_all_gather": False}]
    dep8 = [None, DEP8, {"poll_sleep_units": 16}]
    assert got["TP8"] == [tp8, tp8]
    assert got["DEP8"] == [dep8, dep8]
    assert got["DEP4"] == [["DP attention 4 not in (2, 8)", None, None]] * 2


def test_a_config_is_keyed_on_the_arch_it_was_resolved_for(tmp_path):
    """The checked-in MI455X law's deployment (TP4, DSpark 5, a bf16 cache and
    an FP8 index cache, level 0), resolved in a child for each arch and keyed
    in a process that declares none: mono serves it on gfx950 only. Resolved
    in that process, for no arch, its key is refused."""
    args = [
        "--model", _model(tmp_path), "--trust-remote-code", "-tp", "4",
        "--kv_cache_dtype", "bf16", "--index-cache-dtype", "fp8",
        "--method", "dspark", "--num-speculative-tokens", "5", "--level", "0",
    ]  # fmt: skip
    env = {"ATOM_USE_CUSTOM_ALL_GATHER": "0", "ATOM_MONO_POLL_SLEEP_UNITS": None}
    # aiter's arch probe reads GPU_ARCHS, else the cards rocminfo lists: the
    # child must declare no arch, so unset the one and hide every GPU.
    env.update(GPU_ARCHS=None, ROCR_VISIBLE_DEVICES="")
    got = _run("RESOLVED", RESOLVED, args, env)
    assert got["gfx950"] == {"poll_sleep_units": 4, "custom_all_gather": False}
    assert got["gfx1250"] is None
    assert "neither declares one nor was handed a config" in got["here"]


def test_a_whole_v41_config_is_needed_to_key_mono():
    """A stand-in naming V4.1's architecture, with or without the HF config's
    layers, is no engine config: it keys no mono."""
    v41 = ["DeepseekV41ForCausalLM"]
    for hf in (
        SimpleNamespace(architectures=v41),
        SimpleNamespace(architectures=v41, num_hidden_layers=43),
    ):
        assert mono_plan.keyed_entry(SimpleNamespace(hf_config=hf)) is None


def test_a_deployment_the_hi_monokernels_serve_is_keyed_apart(tmp_path):
    """From the one mono serves alone, and from one ATOM's own modules do, which keys
    nothing."""
    args = _args(_model(tmp_path), "kv_consumer")[:-2] + ["-tp", "8"]  # no connector
    shapes = {"TP8": ["bf16" if a == "fp8" else a for a in args]}
    mono = {"poll_sleep_units": 4, "custom_all_gather": False}
    for off, entry in (
        ({}, mono | {"hi": True}),
        ({"ATOM_DSV41_MONO_HI": "0"}, mono),
        ({"ATOM_DSV41_SIDE_STREAMS": "1"}, None),
    ):
        env = {"ATOM_USE_CUSTOM_ALL_GATHER": "0", "ATOM_MONO_POLL_SLEEP_UNITS": None}
        got = _run("PLANS", PLANS, shapes, env | off)
        assert [keyed for _, _, keyed in got["TP8"]] == [entry] * 2
