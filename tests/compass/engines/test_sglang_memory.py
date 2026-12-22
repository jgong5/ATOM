# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The free device memory SGLang's KV pool is sized from, off the memory
readings member a simulated Qwen3-8B serve runs with: after the load the
device holds the load residue beside the weights and buffers."""

import json
from dataclasses import replace
from pathlib import Path

import torch
from torch import nn

from compass.cost.memory import graph_pool
from compass.cost.memory.readings import MemoryReadings, ModelTerms, device_readings
from compass.cost.memory.terms import Reading
from compass.cost.spec.machine import MachineSpec
from compass.engines.sglang.memory import free_bytes

ROOT = Path(__file__).resolve().parents[3]
READINGS = ROOT / "scripts/compass/acceptance/roofline_nogpu/readings.json"
MEMBER = "readings.dp0of1.pp0of1.pcp0of1.tp0of1.json"
MACHINE = ROOT / "tests/compass/machines/mi355x-gpu40.json"


def _readings():
    member = json.loads(READINGS.read_text())["members"][MEMBER]
    memory = MemoryReadings.from_member(member, MEMBER)
    tree = nn.Linear(4096, 4096, device="meta")
    tree.register_buffer("table", torch.empty(1024, device="meta"))
    model = ModelTerms.from_tree(tree, activations=memory.activations())
    readings = device_readings(
        MachineSpec.from_mapping(json.loads(MACHINE.read_text())),
        memory=memory,
        tp_width=1,
        model=model,
        cudagraph_overhead=graph_pool.reserves(enforce_eager=True),
    )
    return member, model, readings


def test_the_after_load_free_memory_leaves_out_the_load_residue():
    member, model, readings = _readings()
    residue = member["allocator_retained_after_load_bytes"]
    assert residue > 0 and model.weights.nbytes > 0 and model.buffers.nbytes > 0

    before, after = free_bytes(readings)

    assert before == (
        readings.total.total - member["driver_and_collective_reserve_bytes"]
    )
    assert after == before - model.weights.nbytes - model.buffers.nbytes - residue


def test_a_peak_torch_without_a_loaded_term_leaves_out_those_it_carries():
    _, model, readings = _readings()
    kept = tuple(t for t in readings.peak_torch.terms if t.name != "load residue")
    readings = replace(readings, peak_torch=Reading("peak_torch", kept))

    before, after = free_bytes(readings)

    assert after == before - model.weights.nbytes - model.buffers.nbytes
