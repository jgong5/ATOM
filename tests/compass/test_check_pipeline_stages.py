# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`compass run --check`'s walk of the modules the step roofline leaves
unclassified (`drive.lacking._unclassified`, over `run.modules.walked`), on
a pipeline-parallel side: GLM-5.3 at four stages of TP 1, and at two stages of
TP 2, under a `VLLM_PP_LAYER_PARTITION` builds each stage at its own stage
rank, every layer walked once, on the stage the partition gives it; a side at
width 1 walks one stage; and a module left unclassified is named with its stage
above one.

The GLM-5.3 build runs a process a stage, as the driverless declarations are
process-global; the naming cases stand a walk in for each stage's build, read
in this process.
"""

import json
import pathlib

import pytest
from test_backend_step_roofline_dsa import GLM53, MTP3, PRODUCER
from test_run_lacking import WHOLE

from compass.cost import node
from compass.cost.spec import MachineSpec
from compass.engines.atom.drive import lacking
from compass.pricing.roofline.step_roofline import UNCLASSIFIED, Module

MI355X = pathlib.Path(__file__).with_name("machines") / "mi355x-node1.json"
MACHINE = MachineSpec.from_mapping(json.loads(MI355X.read_text()))
LEFT = (
    "the step roofline refuses each step it is asked for, leaving these modules "
    "unclassified: "
)


@pytest.mark.parametrize(
    "widths, partition",
    [
        # The GLM-5.3 PP4 prefill recipe's partition of its 78 layers.
        (("-pp", "4"), (20, 20, 20, 18)),
        # Two ranks a stage: stage 1's first rank is the world's rank 2.
        (("-tp", "2", "-pp", "2"), (40, 38)),
    ],
    ids=["tp1-pp4", "tp2-pp2"],
)
def test_a_pp_side_under_its_partition_walks_every_layer_once_on_its_stage(
    tmp_path, monkeypatch, widths, partition
):
    (tmp_path / "config.json").write_text(json.dumps(GLM53))
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", ",".join(map(str, partition)))
    args = ["--model", str(tmp_path), *widths, *MTP3, *PRODUCER]
    child, stages = node._child, []
    monkeypatch.setattr(
        node, "_child", lambda fn, *a: stages.append(child(fn, *a)) or stages[-1]
    )

    assert lacking._unclassified(args, MACHINE, WHOLE) == []
    layers = [
        sorted({m.layer for m in s if m.kind == "mla_attention" and not m.passes})
        for s in stages
    ]
    ends = [sum(partition[: k + 1]) for k in range(len(partition))]
    assert layers == [list(range(e - n, e)) for e, n in zip(ends, partition)]


@pytest.fixture
def stand_in(monkeypatch):
    """Each stage's walk a stand-in, read in this process, the stages it is
    asked for recorded: each leaves a module of its own layer unclassified."""
    built = []

    def walked(atom_args, arch, stage=0):
        built.append(stage)
        return [
            Module(f"gemm at model.layers.{stage}.mlp", "gemm"),
            Module(f"Mystery at model.layers.{stage}.mixer", UNCLASSIFIED),
        ]

    monkeypatch.setattr(node, "_child", lambda fn, *args: fn(*args))
    monkeypatch.setattr("compass.engines.atom.run.modules.walked", walked)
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

    assert lacking._unclassified(args, MACHINE, WHOLE) == [LEFT + named]
    assert stand_in == list(range(int(width)))
