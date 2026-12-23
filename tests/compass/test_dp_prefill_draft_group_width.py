# SPDX-License-Identifier: MIT
"""A data-parallel prefill's DSpark drafter, priced at the batch its group runs.

`DSparkProposer._propose` pads its block to the group's `running_bs`, which
ATOM's `ForwardMode.decide` settles on every step: the smallest rung of the
capture ladder holding the most rows a rank scheduled. A recorded step's view
states that batch as a simulated run's does, from every rank's line and the
record's engine file; `trace ops --population` lists the drafter's graph at it,
and the op-level backend reads that graph, asking its block's leaves at it.
"""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_backend_step_linear_fit import traced
from test_op_graph import g
from test_op_graph_block_drafter_width import GATING, GEMM, gating
from test_op_graph_target_width import ARGMAX, Asked, argmax
from test_op_work import I32, leaf, t
from test_work import SPEC

from atom.utils.forward_context import ForwardMode
from compass.cost.shape import BatchView, RequestShape
from compass.engines.atom.capture.forward import Shape
from compass.engines.atom.drive import run as drive_run
from compass.engines.atom.runner import projection
from compass.engines.atom.validate import bound
from compass.pricing.op.capture import population_shapes
from compass.pricing.op.op_graph import OpGraphBackend
from compass.pricing.step.step_labels import label_run

DP, DRAFTS, LADDER, TOKENS = 4, 5, [1, 2, 4], 100
ENGINE = {"speculative": ["dspark", DRAFTS], "ladder": LADDER}
ANCHORS = "atom.spec_decode.dspark_proposer:DSparkProposer._stage_anchors"


def _record(path, own, engine=ENGINE):
    """A record directory of one step, each rank prefilling `own` rows of
    `TOKENS` tokens, a rank with none running a DP dummy of one row."""
    (path / "steps").mkdir(parents=True)
    (path / "run.json").write_text("{}")
    every = sum(own) * TOKENS
    for rank, n in enumerate(own):
        line = {"step": 0, "dp_rank": rank, "is_dummy_run": not n, "rung": None}
        line |= {"produces_output": True, "named": []}
        line |= {"batch": [[10 * rank + j, TOKENS, TOKENS] for j in range(n)]}
        line |= {"rows": [[TOKENS, TOKENS, False]] * n or [[1, 1, False]]}
        line |= {"moe_rows": every, "moe_tokens": every}
        line |= {"t_enter_ns": 0, "t_launch_ns": [0, 0], "t_recv_ns": [0, 0]}
        line |= {"d_busy_ns": 1_000_000, "t_exit_ns": 1_000_000}
        record = path / "steps" / f"dp{rank}.jsonl"
        record.write_text(json.dumps(traced(line)) + "\n")
        record.with_suffix(".engine.json").write_text(json.dumps(engine))
    return path


def _decided(monkeypatch, own, rank) -> BatchView:
    """Rank `rank`'s view of the step, as `projection.batch_view` builds it
    from the `ForwardMode` ATOM's `decide` settles over `LADDER` under a
    block drafter, the DP sync answered with each peer's row."""

    def all_gather(gathered, local, group=None):
        for r, slot in enumerate(gathered):
            row = [own[r] * TOKENS, own[r], int(own[r] > 0), 0, own[r], 1]
            slot.copy_(local if r == rank else torch.tensor(row, dtype=torch.int32))

    monkeypatch.setattr(torch.distributed, "all_gather", all_gather)
    n = own[rank]
    batch = SimpleNamespace(
        has_prefill=bool(n),
        total_tokens_num=n * TOKENS,
        total_seqs_num=n,
        total_seqs_num_prefill=n,
        num_scheduled_tokens=np.array([TOKENS] * n, dtype=np.int32),
        context_lens=np.array([TOKENS] * n, dtype=np.int32),
        is_dummy_run=False,
        produces_output=lambda: bool(n),
        final_prefill_requests=lambda: n,
        num_spec_step=0,
    )
    settled = np.zeros(DP, dtype=np.int32)
    mode = ForwardMode.decide(
        batch=batch,
        dp_size=DP,
        dp_group=None,
        enforce_eager=True,
        step_needs_eager=False,
        capture_sizes=np.array(LADDER, dtype=np.int32),
        is_block_drafter=True,
        tbo_on=False,
        local_tbo=(False, False, 0, 0),
        max_seqlen_q=1,
        running_tokens_per_dp_rank=settled,
    )
    parallel = SimpleNamespace(data_parallel_size=DP, data_parallel_rank=rank)
    runner = SimpleNamespace(
        config=SimpleNamespace(parallel_config=parallel),
        running_tokens_per_dp_rank=settled,
        drafter=SimpleNamespace(is_block_drafter=True),
    )
    return projection.batch_view(batch, mode, runner)


@pytest.mark.parametrize(
    "own",
    [(1, 2, 0, 0), (3, 1, 1, 1), (5, 0, 0, 0), (1, 0, 0, 0)],
    ids=["beside-two-rows", "on-a-rung", "past-the-ladder", "one-row"],
)
def test_a_recorded_dp_step_states_the_batch_atom_runs_its_drafter_at(
    tmp_path, monkeypatch, own
):
    path = _record(tmp_path, own)
    records = sorted((path / "steps").glob("dp*.jsonl"))
    ran = {r: _decided(monkeypatch, own, r).draft_group_bs for r in range(DP) if own[r]}

    labelled = label_run(records)
    bounded = [v for _, v, _ in bound.steps(path)]
    shaping = dict.fromkeys(drive_run.SHAPING) | {"ladder": LADDER}
    covered = drive_run._steps(str(path), None, shaping, False)

    assert len(set(ran.values())) == 1
    want = [ran[r] for r in ran]
    assert [s.view.draft_group_bs for got, _ in labelled for s in got] == want
    assert [v.draft_group_bs for v in bounded] == want
    assert [line["draft_group_bs"] for _, line in covered] == want


@pytest.mark.parametrize(
    "engine", [{"speculative": ["mtp", 1], "ladder": LADDER}, None], ids=["mtp", "none"]
)
def test_a_record_without_a_dspark_drafter_states_no_drafter_batch(tmp_path, engine):
    path = _record(tmp_path, (1, 2, 0, 0), engine or {})
    if engine is None:
        for f in (path / "steps").glob("*.engine.json"):
            f.unlink()

    labelled = label_run(sorted((path / "steps").glob("dp*.jsonl")))

    assert {s.view.draft_group_bs for got, _ in labelled for s in got} == {None}


def test_the_population_lists_the_drafter_graph_the_backend_reads(tmp_path):
    # rank 0 prefills one row beside rank 1's two: its drafter pads to 2
    path = _record(tmp_path, (1, 2, 0, 0))
    listed = set(map(str, population_shapes([str(path)], False, DRAFTS)))
    [(samples, _), *_] = label_run(sorted((path / "steps").glob("dp*.jsonl")))
    asked = []

    def graph(phase, tokens, seqs, output, gathered=None, draft=False, width=None):
        shape = str(Shape(phase, tokens, seqs, gathered, width).at(DP))
        asked.append((draft, shape))
        return g(tokens, 64, 64) if shape in listed else None

    backend = OpGraphBackend(SPEC, graph, kv="bf16", dp=DP, drafts=DRAFTS, block=True)
    backend.price(samples[0].view)

    assert (True, "prefill T=100 B=1 W=2 G=300") in asked
    assert all(shape in listed for _, shape in asked)


def test_a_narrow_rank_s_block_drafter_is_asked_at_its_group_s_batch():
    # a rank of one 100-token row beside a peer of two: the block runs two
    # rows of 5 drafts, its MoE gathering every rank's 10
    block = 2 * DRAFTS
    stage = leaf(
        ANCHORS,
        next_token_ids=t([1], I32),
        positions=t([TOKENS], I32, role="metadata"),
        rows=t([1], I32),
    )
    drafter = {"seq": [stage, g(block, 64, 64), g(DP * block, 32, 64)]}
    drafter["seq"] += [gating(block), argmax(2)]
    listing = Asked()
    backend = OpGraphBackend(
        SPEC,
        lambda *_, draft=False, **__: drafter if draft is True else {"seq": []},
        kv="bf16",
        dp=DP,
        drafts=DRAFTS,
        block=True,
        price_list=listing,
    )
    view = BatchView(
        (RequestShape(TOKENS, TOKENS, False),),
        moe_routed_rows=3 * TOKENS,
        produces_output=True,
        draft_group_bs=2,
    )

    backend.price(view)

    # its anchors at its own row, its block at the group's two
    assert listing.asked == [
        (ANCHORS, 1, TOKENS, 1),
        (GEMM, block, TOKENS, 2),
        (GEMM, DP * block, TOKENS, 2),
        (GATING, block, TOKENS, 2),
        (ARGMAX, 2, TOKENS, 2),
    ]
