# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`run.modules.walked`, the walk `compass run --check` and `compass
validate` read a server's modules from, over Kimi-K3 at TP8 on a host with no
driver: under decode context parallelism, and under a DSpark draft of 7.

Each asks aiter's MLA planner for the device arch as its MLA layer builds,
and with no driver that probe aborts the process unless the build answers it
as the declared arch. Each walk runs in a process of its own, as `--check`
runs it, with nothing in the process answering the probe beforehand.
"""

import json
import os
import subprocess
import sys

import pytest
from test_run_modules_dspark_k3 import DRAFT, TREE
from test_run_modules_kimi_k3 import CONFIG

#: `modules.walked` over the ATOM arguments argv gives, `gfx950` declared, with
#: the vision tower's config set on ATOM's config as
#: `test_run_modules_kimi_k3` sets it: ATOM reads it through the checkpoint's
#: own configuration code, which a directory holding config.json alone lacks.
WALK = """
import dataclasses, json, pathlib, sys
from types import SimpleNamespace
from compass.engines.atom.capture import forward
from compass.engines.atom.run import modules

read = forward._config

def with_vision(model, tp, atom_args):
    config = read(model, tp, atom_args)
    raw = json.loads((pathlib.Path(model) / "config.json").read_text())
    config.multimodal_config = SimpleNamespace(
        vision_config=SimpleNamespace(**raw["vision_config"])
    )
    return config

forward._config = with_vision
walked = modules.walked(sys.argv[1:], "gfx950")
print(json.dumps([dataclasses.asdict(m) for m in walked]))
"""


@pytest.mark.parametrize(
    "parallel, attention",
    [
        # 12 of the 96 heads a rank, padded to the decode kernel's 16, which
        # runs the group's 96.
        (
            ["--decode-context-parallel-size", "8"],
            (12, 16, 512, 64, 128, 128, 96),
        ),
        # An 8-row verify at 12 heads a rank, which aiter decodes unpadded.
        (
            ["--method", "dspark", "--num-speculative-tokens", "7"],
            (12, 12, 512, 64, 128, 128),
        ),
    ],
    ids=["dcp8", "dspark7"],
)
def test_kimi_k3_at_tp8_walks_on_no_driver_its_mla_classified(
    tmp_path, parallel, attention
):
    text = CONFIG["text_config"]
    kda = {**text["linear_attn_config"], "kda_layers": [1], "full_attn_layers": [2]}
    text = {**text, "num_hidden_layers": 2, "linear_attn_config": kda}
    for name, config in ("model", {**CONFIG, "text_config": text}), ("draft", DRAFT):
        (tmp_path / name).mkdir()
        (tmp_path / name / "config.json").write_text(json.dumps(config))
    if "dspark" in parallel:
        parallel = [*parallel, "--draft-model", str(tmp_path / "draft")]
    args = ["--model", str(tmp_path / "model"), "-tp", "8", "--kv_cache_dtype", "fp8"]

    done = subprocess.run(
        [sys.executable, "-c", WALK, *args, *parallel],
        capture_output=True,
        text=True,
        check=False,
        timeout=900,
        cwd=TREE,
        env={**os.environ, "PYTHONPATH": str(TREE)},
    )

    assert done.returncode == 0, done.stderr[-4000:]
    walked = json.loads(done.stdout.splitlines()[-1])
    target = [m for m in walked if m["kind"] == "mla_attention" and not m["draft"]]
    assert [(m["layer"], tuple(m["dims"])) for m in target] == [(1, attention)]
