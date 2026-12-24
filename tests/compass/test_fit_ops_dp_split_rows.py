# SPDX-License-Identifier: MIT
"""#5641: a DP exchange on RCCL whose split states no rest (`bench.rest`) is
keyed by its rows from its largest rank (`bench.split_rows`), so a measured
split prices from its own point at any rank it starts at; one no point holds
declines naming its rows, and a list fitted before the key declines it as
before. A split with a rest keeps its rest's family.
"""

import json

import pytest

from compass.cost.provenance import Refusal
from compass.engines.atom.bench import ops as bench
from compass.pricing.op.fit import ops

GATHER, SCATTER = bench.DP_GROUP
#: A row's bf16 columns: RCCL gathers past 4096 rows on the largest rank.
WIDTH = 1024
#: Each split, its gather's and its reduce-scatter's cold ns: one with a rest,
#: one rank holding all, and one setting no rank apart.
MEASURED = [
    ((7997, 1, 1, 1), 3e5, 4e5),
    ((6000, 4000, 1, 1), 7e5, 5e5),
]
#: A bound no collective's price reads.
AT = ("prefill", 1, 1, None, 0, 0)
UNSTATED = "sets no rank apart from others within a row of each other"


def _exchange(op, sizes):
    """ATOM's DP gather or reduce-scatter of `sizes`, each rank's rows, this
    rank's first."""
    own, every = sizes[0], sum(sizes)
    rows, out = (own, every) if op == GATHER else (every, own)
    x = {"shape": [rows, WIDTH], "stride": [WIDTH, 1], "dtype": "torch.bfloat16"}
    x |= {"role": "activation"}
    args = {"x": [x] if op == GATHER else x, "sizes": list(sizes)}
    return {"op": op, "kind": "opaque_leaf", "args": args, "out": [[out, WIDTH]]}


def _points(op):
    column = 1 if op == GATHER else 2
    return [
        {"shape": f"prefill T={m[0][0]} B=1 G={sum(m[0])}", "context": 0, "op": op}
        | {"leaf": bench.signature(_exchange(op, m[0])), "cold_ns": m[column]}
        | {"exchange": bench.exchange(_exchange(op, m[0])), "kernels": ["nccl"]}
        for m in MEASURED
    ]


def _params(op):
    params = ops.fit(_points(op))
    ops.held_out(params)
    return params


def _family(op, sizes):
    return json.loads(bench.exchange(_exchange(op, sizes))[0])[1]


def test_split_rows_start_at_the_largest_rank():
    assert bench.split_rows((1, 6000, 4000, 1)) == [6000, 4000, 1, 1]
    assert bench.split_rows([4000, 1, 1, 6000]) == [6000, 4000, 1, 1]
    # ties: the first largest in rank order
    assert bench.split_rows((5, 9, 2, 9)) == [9, 2, 9, 5]


@pytest.mark.parametrize("op", [GATHER, SCATTER], ids=["gather", "scatter"])
def test_a_split_with_no_rest_is_keyed_by_its_rows_and_one_with_a_rest_is_not(op):
    started = [(6000, 4000, 1, 1), (1, 6000, 4000, 1), (4000, 1, 1, 6000)]
    families = [_family(op, s) for s in started]
    assert all(f == families[0] for f in families)
    assert families[0]["rest"] is None and families[0]["split"] == [6000, 4000, 1, 1]
    assert "split" not in _family(op, (7997, 1, 1, 1))


@pytest.mark.parametrize("op", [GATHER, SCATTER], ids=["gather", "scatter"])
def test_a_measured_split_with_no_rest_prices_from_its_point_at_any_start(op):
    listed = ops.PriceList(_params(op))
    ns = {m[0]: m[1 if op == GATHER else 2] for m in MEASURED}

    for sizes in [(6000, 4000, 1, 1), (1, 1, 6000, 4000)]:
        got = listed.price((_exchange(op, sizes), AT, None))
        assert got.seconds == pytest.approx(ns[6000, 4000, 1, 1] * 1e-9)
        assert got.provenance.method.value == "measured"
    one = listed.price((_exchange(op, (7997, 1, 1, 1)), AT, None))
    assert one.seconds == pytest.approx(ns[7997, 1, 1, 1] * 1e-9)


@pytest.mark.parametrize("op", [GATHER, SCATTER], ids=["gather", "scatter"])
def test_an_unmeasured_split_declines_naming_its_rows_and_an_older_list_as_before(
    op,
):
    params = _params(op)
    got = ops.PriceList(params).price((_exchange(op, (1, 5000, 3000, 1)), AT, None))
    assert isinstance(got, Refusal)
    assert got.reason == f"{op}: no point of its split [5000, 3000, 1, 1] was measured"

    del params["split_rows"]
    old = ops.PriceList(params).price((_exchange(op, (6000, 4000, 1, 1)), AT, None))
    assert old.reason == f"{op}: its split [6000, 4000, 1, 1] {UNSTATED}"
