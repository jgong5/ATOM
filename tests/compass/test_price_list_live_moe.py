# SPDX-License-Identifier: MIT
"""A prefill MoE its DP group runs on pad rows: a replayed token graph at every
rank's bucket, a finishing prefill's decoder tail at `TAIL` rows a request of the
group's widest batch. `measure ops --real` times it at real rows of those, its
real rows' ids drawn at live reach and the rest routed to no expert; `fit ops`
keys those points apart and the price list reads such a step there, at its
gathered rows, and every other step as before."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_bench_ops_moe import _expert_leaf, _pointed, _reaching
from test_op_work import leaf, t

from atom.utils.tbo.ubatching import sync_dp_metadata
from compass.cost.provenance import Refusal
from compass.engines.atom.bench import ops as bench
from compass.engines.atom.capture.forward import prefill
from compass.engines.atom.runner.projection import group_finals
from compass.pricing.op.fit import ops as fit_ops
from compass.pricing.op.op_graph import MOE, TAIL
from compass.pricing.step.step_labels import group_tails


def _moe(rows):
    """A fused MoE over the `rows` its DP group gathers, six experts a row."""
    ids = t([rows, 6], "torch.int32")
    return leaf(MOE, [[rows, 7]], hidden_states=t([rows, 7]), topk_ids=ids)


def _at(rows, shape, ns, context=None):
    """`measure ops`' point of `_moe(rows)` at `shape`."""
    point = {"shape": shape, "context": context, "op": MOE, "cold_ns": ns}
    return point | {"leaf": bench.signature(_moe(rows)), "kernels": ["k"]}


#: Every-row points, a microsecond a gathered row, flat over cached tokens; and
#: `--real` points at G 512 and 1024, 100 us and 0.2 us a real row.
ROWS = [_at(g, f"prefill T={g // 4} B=1 G={g}", 1e3 * g) for g in (256, 512, 2048)]
ROWS += [_at(1024, "prefill T=256 B=1 G=1024", 1024e3, c) for c in (None, 4096)]
ROWS += [_at(1024, "prefill T=256 B=2 G=1024", 2048e3)]  # it moves with its rows
#: Every-row points at the buckets 256 and 512, G at its default.
ROWS += [_at(4 * t, f"prefill T={t} B=1", 4e3 * t) for t in (256, 512)]
LIVE = [
    _at(g, f"prefill T={g // 4} B=1 G={g} R={r}", 100e3 + 200 * r)
    for g in (512, 1024)
    for r in (128, 256, g)
]


def _us(points, rows, t, g, group, finals=None, real=None, b=1):
    """The price, in us, of `_moe(rows)` at a prefill of `t` tokens over `b`
    rows whose group of four gathers `g` rows, each rank sending `group` rows;
    `real` the group's real gathered rows a replayed graph's bound states."""
    params = fit_ops.fit(points)
    fit_ops.held_out(params)
    bound = ("prefill", t, b, g, 0, 0, real, None, (), group, finals)
    got = fit_ops.PriceList(params).price((_moe(rows), bound, None))
    return got if isinstance(got, Refusal) else got.seconds * 1e6


def test_a_replayed_graph_s_moe_reads_its_live_points_at_its_bucket():
    # its recorded part at the bucket of 256: the 1024 rows four ranks' buckets
    # gather, 300 of them the group's real ones, on one row or two
    for b in (1, 2):
        assert _us(ROWS + LIVE, 1024, 256, None, (256,) * 4, real=300, b=b) == (
            pytest.approx(160)
        )
    # a list holding no --real point, one whose points stop below 4 x 512, and
    # a step's own rows: at every row
    assert _us(ROWS, 1024, 256, None, (256,) * 4, real=300) == pytest.approx(1024)
    assert _us(ROWS + LIVE, 2048, 512, None, (512,) * 4, real=300) == (
        pytest.approx(2048)
    )
    assert _us(ROWS + LIVE, 512, 128, 512, (128,) * 4) == pytest.approx(512)


def test_a_finishing_tail_reads_128_real_rows_a_prompt_it_finishes():
    # two requests' tails on four ranks, one and then both finishing
    tail = 4 * TAIL * 2
    assert _us(ROWS + LIVE, tail, 300, 1100, (300,) * 4, 1) == pytest.approx(125.6)
    assert _us(ROWS + LIVE, tail, 300, 1100, (300,) * 4, 2) == pytest.approx(151.2)
    # the step's own rows at it are no tail
    assert _us(ROWS + LIVE, 1024, 256, 1024, (256,) * 4, 1) == pytest.approx(1024)


def test_live_points_are_a_family_apart_over_gathered_and_pad_rows():
    params = fit_ops.fit(ROWS + LIVE)
    dims = {(json.loads(n)[0], *f["dims"]) for n, f in params["families"].items()}
    # the every-row points move with their rows, the default-G ones apart;
    # the --real ones, at one B and context, read neither
    assert dims == {
        ("prefill", "B"),
        ("prefill G", "B", "G"),
        ("prefill G R", "G", "pad"),
    }


def test_group_tails_counts_the_prompts_the_group_finishes_at_each_step():
    line = {"is_dummy_run": False, "named": []}
    ranks = [
        [line | {"step": 3, "named": [["a"], ["b"]]}, line | {"step": 4}],
        [line | {"step": 3, "named": [["c"]]}, line | {"step": 5, "named": [["d"]]}],
    ]
    assert group_tails(ranks) == {3: 3, 5: 1}


def test_group_finals_sums_the_prompts_atom_s_dp_sync_gathers(monkeypatch):
    def gather(out, local, group=None):  # rank i finishes i + 1 prompts
        for i, row in enumerate(out):
            row.copy_(local)
            row[4] = i + 1

    monkeypatch.setattr(torch.distributed, "all_gather", gather)
    sync = sync_dp_metadata(
        dp_group=None,
        dp_size=3,
        scheduled_tokens=300,
        scheduled_bs=2,
        is_prefill=True,
        tbo_on=False,
        running_tokens_per_dp_rank=np.zeros(3),
        final_requests=1,
    )

    assert sync.max_final_requests_across_dp == 3 and group_finals(sync) == 6
    sync.max_final_requests_across_dp = 0
    assert group_finals(sync) is None


def test_a_real_prefill_point_draws_its_real_rows_at_live_reach(monkeypatch, tmp_path):
    stub, reach = _reaching(monkeypatch, tmp_path)
    stub.runner.config.parallel_config = SimpleNamespace(data_parallel_size=1)
    shape = prefill(8, 2)._replace(real=4)

    record, copies = _pointed(stub, shape, _expert_leaf(8))

    # EP on, as at P; off, a leaf takes no expert mask and draws there too
    assert record["reach"] == reach.digest == bench.at_reach(reach, shape, _moe(8))
    assert record["routing"]["reach"]["bin"] == [4, 8]
    for copy in copies:
        ids = copy["topk_ids"]
        assert (ids[4:] == -1).all() and (ids[:4] >= 0).all()
    # EP off, the table must state 1
    stub.runner.model[-1].use_ep = False
    with pytest.raises(ValueError, match="the reach table states ep 4, the run 1"):
        bench._reach(stub.runner, stub.moe)
