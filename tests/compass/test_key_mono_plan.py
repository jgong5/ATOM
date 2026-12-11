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
ATOM runner it stands for, which takes no weight update.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from test_mono_route import DEP8, TP8

from atom.compass.run import mono_plan

#: DeepSeek-V4.1-Flash's config.json (`reference_manifest.json` beside it).
CONFIG = (
    Path(__file__).resolve().parents[1] / "models/deepseek_v41/fixtures/config.json"
)

PLANS = """
import json, sys, tempfile
from atom.compass.capture import driverless
driverless.install(tempfile.mkdtemp(), "gfx950")
from atom.compass.bench.measure import atom_config
from atom.compass.run import COMPASS_RUNNER_QUALNAME, mono_plan
from atom.compass.run.step_grid import keyed
out = {}
for name, args in json.loads(sys.argv[1]).items():
    c = atom_config(args, server=True)
    for runner in (c.runner_qualname, COMPASS_RUNNER_QUALNAME):
        c.runner_qualname = runner
        got = [mono_plan.refusal(c), mono_plan.plan_of(c), keyed(c, ladder=False).get("mono")]
        out.setdefault(name, []).append(got)
print("PLANS " + json.dumps(out))
"""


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
    model = tmp_path / "dsv41"
    model.mkdir()
    shutil.copy(CONFIG, model / "config.json")
    d, p = (str(model), "kv_consumer"), (str(model), "kv_producer")
    shapes = {
        "TP8": _args(*d, "-tp", "8", "--moe-backend", "standard",
                     "--all2all-backend", "none"),
        "DEP8": _args(*d, "-tp", "8", "--enable-dp-attention",
                      "--enable-expert-parallel", "--moe-backend", "mega"),
        "DEP4": _args(*p, "-tp", "4", "--enable-dp-attention",
                      "--enable-expert-parallel", "--moe-backend", "mega"),
    }  # fmt: skip
    env = {
        **os.environ,
        "AITER_LOG_LEVEL": "WARNING",
        "ATOM_USE_CUSTOM_ALL_GATHER": "0",
    }
    env.pop("ATOM_MONO_POLL_SLEEP_UNITS", None)
    done = subprocess.run(
        [sys.executable, "-c", PLANS, json.dumps(shapes)],
        check=False,
        capture_output=True,
        text=True,
        env=env,
        timeout=900,
    )
    line = [x for x in done.stdout.splitlines() if x.startswith("PLANS ")]
    assert line, done.stderr[-3000:]
    got = json.loads(line[0].removeprefix("PLANS "))
    tp8 = [None, TP8, {"poll_sleep_units": 16, "custom_all_gather": False}]
    dep8 = [None, DEP8, {"poll_sleep_units": 16}]
    assert got["TP8"] == [tp8, tp8]
    assert got["DEP8"] == [dep8, dep8]
    assert got["DEP4"] == [["DP attention 4 not in (2, 8)", None, None]] * 2


def test_a_whole_v41_config_is_needed_to_key_mono():
    hf = SimpleNamespace(architectures=["DeepseekV41ForCausalLM"])
    assert mono_plan.keyed_entry(SimpleNamespace(hf_config=hf)) is None
