# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`compass run --check`'s walk of the modules the step roofline leaves
unclassified (`validate.bound.walked`, `drive.lacking._unclassified`), over a
pipeline-parallel side: GLM-5.3 at four stages under a
`VLLM_PP_LAYER_PARTITION` builds each stage at its own stage rank, every layer
walked once, on the stage the partition gives it; a side at width 1 walks one
stage; and a module left unclassified is named with its stage above one.

The GLM-5.3 build runs a process a stage, as the driverless declarations are
process-global; the naming cases stand a walk in for each stage's build, read
in this process.
"""

import json

import pytest
from test_backend_step_roofline_dsa import GLM53, MTP3, PRODUCER

from atom.compass.backends.step_roofline import UNCLASSIFIED, Module
from atom.compass.bench import ops
from atom.compass.drive import lacking
from atom.compass.validate import bound

#: The GLM-5.3 PP4 prefill recipe's partition of its 78 layers.
PARTITION = (20, 20, 20, 18)
LEFT = (
    "the step roofline refuses each step it is asked for, leaving these modules "
    "unclassified: "
)


def test_a_pp4_side_under_its_partition_walks_every_layer_once_on_its_stage(
    tmp_path, monkeypatch
):
    (tmp_path / "config.json").write_text(json.dumps(GLM53))
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", ",".join(map(str, PARTITION)))
    args = ["--model", str(tmp_path), "-pp", "4", *MTP3, *PRODUCER]

    stages = bound.walked(args, "gfx950")

    layers = [
        sorted({m.layer for m in s if m.kind == "mla_attention" and not m.passes})
        for s in stages
    ]
    ends = [sum(PARTITION[: k + 1]) for k in range(len(PARTITION))]
    assert layers == [list(range(e - n, e)) for e, n in zip(ends, PARTITION)]
    assert [m.name for s in stages for m in s if m.kind == UNCLASSIFIED] == []


@pytest.fixture
def stand_in(monkeypatch):
    """Each stage's walk a stand-in, read in this process, the stages it is
    asked for recorded: each leaves a module of its own layer unclassified."""
    built = []

    def stage_walked(atom_args, arch, stage):
        built.append(stage)
        return [
            Module(f"gemm at model.layers.{stage}.mlp", "gemm"),
            Module(f"Mystery at model.layers.{stage}.mixer", UNCLASSIFIED),
        ]

    monkeypatch.setattr(ops, "_child", lambda fn, *args: fn(*args))
    monkeypatch.setattr(bound, "_stage_walked", stage_walked)
    return built


@pytest.mark.parametrize(
    "width, named",
    [
        ("1", "Mystery at model.layers.0.mixer"),
        (
            "2",
            (
                "Mystery at model.layers.0.mixer on pipeline stage 0, "
                "Mystery at model.layers.1.mixer on pipeline stage 1"
            ),
        ),
    ],
)
def test_a_module_left_unclassified_is_named_with_its_stage_above_width_1(
    tmp_path, stand_in, width, named
):
    args = ["--model", str(tmp_path), "-pp", width]

    assert lacking._unclassified(args, "gfx950") == [LEFT + named]
    assert stand_in == list(range(int(width)))
