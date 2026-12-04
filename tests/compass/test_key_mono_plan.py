# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The c32 and c64 recipes' D engines, planned and keyed as ATOM plans them.

`backends.mono.plan_of` makes the plan summary of an engine config alone, by
ATOM's own refusals and build plans (`runner.target_plan`,
`draft_runner.draft_plan`), and `run.step_grid.keyed` keys it where mono
serves: the c32 recipe's D (TP8, standard MoE) and the c64 recipe's (DEP8 over
MegaMoE) on the V4.1-Flash checkpoint's config, P/D's poll spacing
(`COPY_SAFE`); P's DEP4 is refused and keys nothing.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from test_mono_route import DEP8, MODEL, TP8

PLANS = """
import json, sys, tempfile
from atom.compass.capture import driverless
driverless.install(tempfile.mkdtemp(), "gfx950")
from atom.compass.bench.measure import atom_config
from atom.compass.backends import mono
from atom.compass.run.step_grid import keyed
out = {}
for name, args in json.loads(sys.argv[1]).items():
    c = atom_config(args, server=True)
    out[name] = [mono.refusal(c), mono.plan_of(c), keyed(c, ladder=False).get("mono")]
print("PLANS " + json.dumps(out))
"""


def _d_args(model, *more):
    return [
        "--model", model, "--trust-remote-code", "--kv_cache_dtype", "fp8",
        "--block-size", "16", "--method", "dspark", "--num-speculative-tokens", "5",
        "--spec-decode-acceptance-length", "3.51", "--max-num-batched-tokens", "1024",
        "--cudagraph-mode", "FULL", "--level", "3", "--index-cache-dtype", "fp4",
        "--dspark-config", '{"confidence_schedule":false}',
        "--kv-transfer-config", '{"kv_connector":"mooncake","kv_role":"kv_consumer"}',
        *more,
    ]  # fmt: skip


def test_the_recipes_d_engines_plan_as_atom_does():
    """The c32 recipe's D (TP8, standard MoE) and the c64 recipe's (DEP8 over
    MegaMoE) on the V4.1-Flash checkpoint's config: ATOM's plans, P/D's poll
    spacing (`COPY_SAFE`), and keyed; P's DEP4 is refused, unkeyed."""
    if not Path(MODEL, "config.json").exists():
        pytest.skip(f"{MODEL}/config.json not readable (COMPASS_DSV41_MODEL)")
    shapes = {
        "TP8": _d_args(MODEL, "-tp", "8", "--moe-backend", "standard",
                       "--all2all-backend", "none"),
        "DEP8": _d_args(MODEL, "-tp", "8", "--enable-dp-attention",
                        "--enable-expert-parallel", "--moe-backend", "mega"),
        "DEP4": _d_args(MODEL, "-tp", "4", "--enable-dp-attention",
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
        capture_output=True,
        text=True,
        env=env,
        timeout=900,
    )
    line = [x for x in done.stdout.splitlines() if x.startswith("PLANS ")]
    assert line, done.stderr[-3000:]
    got = json.loads(line[0].removeprefix("PLANS "))
    assert got["TP8"][:2] == [None, TP8]
    assert got["DEP8"][:2] == [None, DEP8]
    assert got["DEP4"] == ["DP attention 4 not in (2, 8)", None, None]
    assert got["TP8"][2] == {"poll_sleep_units": 16, "custom_all_gather": False}
    assert got["DEP8"][2] == {"poll_sleep_units": 16}
