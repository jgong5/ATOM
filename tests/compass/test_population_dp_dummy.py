# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A DP rank's dummy forward at a step its group prefills, in the shapes
`trace ops --population` traces: the op-level backend prices that rank at its
dummy's view, so a population without its shape leaves the step refused.
"""

import json

import pytest
from test_op_graph import g
from test_work import SPEC

from compass.cost.shape import BatchView, RequestShape
from compass.engines.atom.capture.forward import Shape
from compass.pricing.op.capture import population_shapes
from compass.pricing.op.op_graph import OpGraphBackend
from compass.pricing.step.step_linear import dummy_view

#: Rank 0 prefills 100 tokens beside rank 1's dummy: the group's MoE gathers
#: 101 rows, an MTP2 drafter's first pass 120.
PREFILL = {"rows": [[100, 100, False]], "moe_rows": 101, "draft_moe_rows": 120}
#: Rank 1's dummy line, which states the widths a run's view pads to.
DUMMY = {"rows": [[1, 1, False]], "moe_rows": 101, "draft_moe_rows": 120}
DUMMY |= {"is_dummy_run": True, "draft_bs": 4, "target_bs": 4}


def _record(tmp_path, *ranks):
    """A record directory of one step on each of `ranks`, a line each."""
    (tmp_path / "steps").mkdir()
    (tmp_path / "run.json").write_text("{}")
    for rank, line in enumerate(ranks):
        line = {"step": 0, "is_dummy_run": False, "rung": None} | line
        line |= {"produces_output": True}
        (tmp_path / "steps" / f"dp{rank}.jsonl").write_text(json.dumps(line) + "\n")
    return str(tmp_path)


@pytest.mark.parametrize(
    "stated, split",
    [
        ({"moe_tokens": 9000, "moe_rows": 9000}, True),
        ({"moe_tokens": 9001, "moe_rows": 9001}, False),
        ({"moe_rows": 9001}, False),
    ],
    ids=["empty-dummy", "scheduled-dummy", "unstated"],
)
def test_a_dummy_beside_a_split_prefill_lists_its_micro_batches(
    tmp_path, stated, split
):
    # 9000 tokens pass the default minimum. ATOM runs a rank that schedules
    # nothing at 1 + 1; one that scheduled its token, as ATOM's dummies did
    # before, could not split, so the step ran whole.
    peer = {"rows": [[9000, 9000, False]]} | stated
    dummy = {"rows": [[1, 1, False]], "is_dummy_run": True} | stated
    listed = set(map(str, population_shapes([_record(tmp_path, peer, dummy)], True)))
    want = {"prefill T=9000 B=1 G=9001", "prefill T=1 B=1 G=9001"}
    if split:
        want = {"prefill T=4500 B=1 G=4501", "prefill T=1 B=1 G=4501"}
    assert listed == want


@pytest.mark.parametrize("drafts", [0, 2], ids=["target", "mtp2"])
def test_a_prefill_dummy_s_shape_is_listed_as_the_op_backend_reads_it(tmp_path, drafts):
    listed = set(population_shapes([_record(tmp_path, PREFILL, DUMMY)], False, drafts))
    asked = []

    def graph(phase, tokens, seqs, output, gathered=None, width=None, **_):
        asked.append(shape := Shape(phase, tokens, seqs, gathered, width).at(2))
        return g(tokens, 64, 64) if shape in listed else None

    peer = BatchView(
        (RequestShape(100, 100, False),),
        produces_output=True,
        moe_routed_rows=101,
        draft_moe_routed_rows=120,
        dp_rank=0,
        group_dummies=1,
    )
    backend = OpGraphBackend(SPEC, graph, kv="bf16", dp=2, drafts=drafts)

    backend.price(dummy_view(peer))  # refuses a shape the population lacks

    # one token over one row, unpadded: the target's at the group's G, the
    # drafter's at its first pass's
    want = ["prefill T=1 B=1 G=101", "prefill T=1 B=1 G=120"][: 1 + bool(drafts)]
    assert list(map(str, asked)) == want


@pytest.mark.parametrize(
    "dummy, steps", [({"rows": [[1, 1, True]]}, 2), ({}, 1)], ids=["decode-row", "none"]
)
def test_a_dummy_that_decodes_a_row_lists_a_step_as_its_peer_s(tmp_path, dummy, steps):
    decode = {"rows": [[1, 90, True]], "moe_rows": 2}
    record = _record(tmp_path, decode, {"is_dummy_run": True} | dummy)
    assert list(map(str, population_shapes([record]))) == ["decode B=1"] * steps
