# SPDX-License-Identifier: MIT
"""`compass measure ops --plan` over steps whose shapes state the rows their DP
group's MoE gathers, G, which `fit ops` keys a leaf by only where the leaf
holds them: a filled point lands in the family its steps are priced from, a
family keyed by G on its own points' graph, the plan reads a graph of a shape
stating G only at a step's, measures a leaf that holds G only there, and a
decode step stating G at its G for the leaves its width lacks; `fit ops` reads
a leaf that does not hold G at any G.
The bench and graphs are `test_bench_ops_plan`'s stand-ins.
"""

import json

import pytest
from test_artifact_store import clean_checkout  # noqa: F401  autouse
from test_bench_ops import KEY, _graph, _leaf, _t
from test_bench_ops_plan import CONFIG, _moving_bench, _plan, bench  # noqa: F401

from compass.cost.provenance import Refusal
from compass.engines.atom.bench import ops
from compass.engines.atom.capture.forward import prefill
from compass.pricing.op import ir
from compass.pricing.op.fit import ops as fit_ops

#: The rows a prefill step's DP peers add to its own in its MoE's gather.
PEERS = 7


def _attention(tokens, gathered=None):
    """A prefill attention leaf over `tokens` query rows, and with `gathered`
    over the rows its DP group gathers too, so that it holds G."""
    q = {"shape": [tokens, 8], "stride": [8, 1], "dtype": "torch.bfloat16"}
    args = {"q": q | {"role": "activation"}}
    if gathered:
        args["g"] = args["q"] | {"shape": [gathered, 8]}
    return {"op": "aiter.attn", "args": args, "out": [[tokens, 8]]}


def _point(shape, context, holds=False):
    """The attention's point at `shape` and `context` cached tokens, its time
    a microsecond per token of its row; with `holds`, over its G too."""
    leaf = ops.signature(_attention(shape.tokens, holds and shape.gathered))
    point = {"shape": str(shape), "context": context, "op": "aiter.attn"}
    ns = 1e3 * (shape.tokens + (context or 0))
    return point | {"leaf": leaf, "kernels": ["p"], "cold_ns": ns}


def test_a_fill_beside_points_that_state_g_prices_a_step_that_states_g_between_them():
    at = {t: prefill(t, 1, t + PEERS) for t in (40, 60, 100)}
    # 60 holds its fresh rows alone; 40 and 100 hold 2000 cached tokens too
    records = [_point(at[t], c) for t in (40, 100) for c in (None, 2000)]
    records.append(_point(at[60], None))
    families = ops._families(records, ops._dependent(records))

    want = ops._filled(families, set(), 1 << 20)
    records += [_point(shape, context) for shape, context in want]
    params = fit_ops.fit(records)
    fit_ops.held_out(params)
    # between 40 and 60, at 1000 cached tokens and a G no point states
    step = ("prefill", 50, 1, 50 + PEERS, 1000, 1000)

    got = fit_ops.PriceList(params).price((_attention(50), step, None))

    assert not isinstance(got, Refusal), got.reason
    assert got.seconds == pytest.approx(1050e-6)


@pytest.mark.parametrize(
    "holds, filled",
    [
        # keyed by G: on its own point's graph, the micro-batch's
        (True, prefill(60, 1, 200)._replace(micro_batch=True)),
        # any other: at the shape less its G
        (False, prefill(60, 1)),
    ],
)
def test_a_fill_stating_g_reads_its_own_points_graph_not_a_drafter_s_beside_it(
    holds, filled
):
    # three steps of one G, whose attention holds it or not
    at = {t: prefill(t, 1, 200) for t in (40, 60, 100)}
    # a DP drafter's later pass at T = 60, gathering its batch of 4 on two
    # ranks: its graph there holds the drafter's leaf alone
    x = {"shape": [4, 8], "stride": [8, 1], "dtype": "torch.bfloat16"}
    step = {"op": "aiter.step", "args": {"x": x}, "out": [[4, 8]]}
    later = {"shape": "prefill T=60 B=1 G=8", "context": None, "op": "aiter.step"}
    records = [later | {"leaf": ops.signature(step), "kernels": ["s"], "cold_ns": 4e3}]
    records += [_point(at[t], c, holds) for t in (40, 100) for c in (None, 2000)]
    records.append(_point(at[60], None, holds) | {"micro_batch": True})
    families = ops._families(records, ops._dependent(records))

    want = ops._filled(families, set(), 1 << 20)

    assert set(want) == {(filled, 2000)}


def _gathering(path, *steps):
    """A record directory of `steps`, each `(rows, rung)`, a prefill's group
    gathering `PEERS` rows past its own, or `(rows, rung, gathered)`."""
    (path / "steps").mkdir(parents=True)
    (path / "run.json").write_text("{}")
    lines = []
    for i, (rows, rung, *gathered) in enumerate(steps):
        line = {"step": i, "is_dummy_run": False, "rows": rows, "rung": rung}
        if gathered:
            line["moe_rows"] = gathered[0]
        elif rung is None:
            line["moe_rows"] = sum(row[0] for row in rows) + PEERS
        lines.append(json.dumps(line) + "\n")
    (path / "steps" / "dp0.jsonl").write_text("".join(lines))
    return str(path)


def _gathering_graph(store, config, shape, arch=None):
    """`test_bench_ops_plan`'s attention and GEMM over the step's own rows, and
    a MoE over the rows its DP group gathers: its shape's G, else its own."""
    rows = shape.tokens if shape.phase == "prefill" else shape.seqs
    attn = _leaf(
        "aiter.attn",
        ("q", _t([rows, 8], "activation")),
        ("layer", ir.ContextRef(KEY)),
        key=KEY,
    )
    gemm = _leaf("aiter.gemm", ("x", _t([rows, 8], "activation")))
    moe = _leaf("aiter.moe", ("x", _t([shape.gathered or rows, 8], "activation")))
    return _graph(attn, gemm, moe, layers=2)


def _reading(monkeypatch):
    """The shapes `ops.graph` is read at, on `_gathering_graph`."""
    read = set()

    def graph(store, config, shape, arch=None):
        read.add(str(shape))
        return _gathering_graph(store, config, shape, arch)

    monkeypatch.setattr(ops, "graph", graph)
    return read


def test_a_plan_over_steps_that_state_g_asks_a_leaf_holding_g_only_at_their_shapes(
    bench, tmp_path, monkeypatch  # noqa: F811
):
    monkeypatch.setattr(ops, "_child", _moving_bench)
    read = _reading(monkeypatch)
    steps = {
        "prefill T=40 B=1 G=47",
        "prefill T=100 B=1 G=107",
        "prefill T=150 B=1 G=157",
        "prefill T=60 B=2 G=67",
        "prefill T=150 B=2 G=157",
    }
    plan = _gathering(
        tmp_path / "plan",
        ([[1, 1000, True], [1, 3000, True]], 2),
        ([[40, 40, False]], None),
        ([[100, 2100, False]], None),
        ([[150, 3150, False]], None),
        ([[30, 1030, False], [30, 3030, False]], None),  # B = 2 at T = 60
        ([[75, 75, False], [75, 75, False]], None),  # and at T = 150
    )

    records = _plan(bench, tmp_path, plan)

    # no shape stating G but a step's has a graph
    assert {s for s in read if s.startswith("prefill") and " G=" in s} == steps
    by = {}
    for r in records:
        if r["shape"].startswith("prefill"):
            by.setdefault(r["op"], set()).add(r["shape"])
    # the MoE, which holds G, is measured at the steps' shapes alone
    assert by["aiter.moe"] == steps
    # the GEMM, which does not, is halved to its switch at T = 100 at shapes
    # stating none; B = 1's attention is filled at T = 60, which B = 2 holds
    assert {s for s in by["aiter.gemm"] if " G=" in s} <= steps
    assert any(s.startswith("prefill T=99 ") for s in by["aiter.gemm"] - steps)
    assert "prefill T=60 B=1" in by["aiter.attn"]


def test_a_plan_measures_a_decode_step_stating_g_at_its_g_where_its_width_lacks_a_leaf(
    bench, tmp_path, monkeypatch  # noqa: F811
):
    read = _reading(monkeypatch)
    # rung 2 at its group's default rows, and at 500, a peer prefilling
    plan = _gathering(
        tmp_path / "plan",
        ([[1, 1000, True], [1, 3000, True]], 2),
        ([[1, 2000, True], [1, 2000, True]], 2, 500),
    )
    store, root, _, _ = bench

    records = _plan(bench, tmp_path, plan)

    # the MoE alone, its attention and GEMM being its width's
    assert "decode B=2 G=500" in read
    gathered = {(r["op"], r["shape"]) for r in records if "G=" in r["shape"]}
    assert gathered == {("aiter.moe", "decode B=2 G=500")}
    report = ops.coverage(store, root, CONFIG, [plan], records, "gfx942")
    assert report["by phase"] == {"decode": {"steps": 2, "covered": 2}}
