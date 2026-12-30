# SPDX-License-Identifier: MIT
"""A prefill's DP exchange on RCCL in a pass on fewer rows than its group's MoE
gathers, the decoder layers a finishing prefill runs on its last window's rows,
is priced at its own rows on every rank, a finishing one and an idle one beside
it, not at every rank's rows of the step (`BatchView.group_rows`); the step's
own exchange keeps the group's rows. No device."""

import pytest

from compass.engines.atom.bench import ops as bench
from compass.pricing.op.fit import ops

GATHER, SCATTER = bench.DP_GROUP
WIDTH = 1024
#: A traced window's c8 step: three ranks prefill 2633 tokens, one is idle.
SPLIT = (1, 878, 877, 877)
#: The rows each rank sends in a finishing prefill's last decoder layers.
TAIL = (128, 128, 128, 128)
BUCKET = 1024
#: Each split, its gather's and its reduce-scatter's cold ns.
MEASURED = {SPLIT: (4e5, 5e5), TAIL: (4e4, 5e4), (BUCKET,) * 4: (6e5, 7e5)}


def _bound(t, gathered, group):
    """A target prefill's bound of `t` tokens, its group gathering
    `gathered` rows sent as `group`, laid out as `ops.BOUND`'s."""
    g = None if gathered == len(group) * t else gathered
    return ("prefill", t, 1, g, 0, 0, None, None, None, group)


def _exchange(op, sizes):
    own, every = sizes[0], sum(sizes)
    rows, out = (own, every) if op == GATHER else (every, own)
    x = {"shape": [rows, WIDTH], "stride": [WIDTH, 1], "dtype": "torch.bfloat16"}
    x |= {"role": "activation"}
    args = {"x": [x] if op == GATHER else x, "sizes": list(sizes)}
    return {"op": op, "kind": "opaque_leaf", "args": args, "out": [[out, WIDTH]]}


def _listed(op):
    column = 0 if op == GATHER else 1
    points = [
        {"shape": f"prefill T={s[0]} B=1 G={sum(s)}", "context": 0, "op": op}
        | {"leaf": bench.signature(_exchange(op, s)), "cold_ns": ns[column]}
        | {"exchange": bench.exchange(_exchange(op, s)), "kernels": ["nccl"]}
        for s, ns in MEASURED.items()
    ]
    params = ops.fit(points)
    ops.held_out(params)
    return ops.PriceList(params), {s: ns[column] for s, ns in MEASURED.items()}


@pytest.mark.parametrize("op", [GATHER, SCATTER], ids=["gather", "scatter"])
def test_a_tail_pass_prices_at_its_own_rows_on_a_finishing_and_an_idle_rank(op):
    listed, ns = _listed(op)
    for t in (878, 1):  # a rank that finishes its prompt, one idle beside it
        got = listed.price((_exchange(op, TAIL), _bound(t, sum(SPLIT), SPLIT), None))
        assert got.seconds == pytest.approx(ns[TAIL] * 1e-9), t
        got = listed.price((_exchange(op, SPLIT), _bound(t, sum(SPLIT), SPLIT), None))
        assert got.seconds == pytest.approx(ns[SPLIT] * 1e-9), t


@pytest.mark.parametrize("op", [GATHER, SCATTER], ids=["gather", "scatter"])
def test_a_replayed_token_graph_s_exchange_prices_at_every_rank_s_bucket(op):
    listed, ns = _listed(op)
    group = (BUCKET,) * 4
    for t in (878, 1):
        got = listed.price((_exchange(op, SPLIT), _bound(t, sum(SPLIT), group), None))
        assert got.seconds == pytest.approx(ns[group] * 1e-9), t
