# SPDX-License-Identifier: MIT
"""A padded decode's MoE priced at its real rows: `measure ops` routes a
point's MoE rows past its real ones (``R=``) to no expert, as ATOM routes a
pad row, `--plan` measures each rung's routed leaves at the real rows its
steps' MoE ran, and a DP prefill's block drafter's at every row of its group's
pass, `fit ops` interpolates along them, and `OpGraphBackend` asks a step's
own."""

import hashlib
import json
import pathlib
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from test_artifact_store import clean_checkout  # noqa: F401  autouse
from test_bench_ops import KEY, _graph, _leaf, _t
from test_bench_ops_drafter import _Padding
from test_bench_ops_moe import (
    MOE,
    ROUTINGS,
    _drafted_point,
    _expert,
    _Experts,
    _off,
    _pointed,
    _spec,
    _stub,
    _timed,
)
from test_bench_ops_plan import CONFIG, bench  # noqa: F401  a fixture
from test_op_graph import g
from test_work import SPEC

from atom.utils import forward_context as fctx
from compass.cost.artifacts import ArtifactRefusal, Rule
from compass.cost.resolver import CostSource
from compass.engines.atom.bench import ops
from compass.engines.atom.capture.forward import decode, prefill
from compass.pricing import BatchView, RequestShape
from compass.pricing.op import ir
from compass.pricing.op.exchange import routed_rows, routed_top_k
from compass.pricing.op.fit import ops as fit_ops
from compass.pricing.op.op_graph import (
    KV,
    LISTED,
    OpGraphBackend,
    _ran_at,
    drafted_rows,
)

FUSED = "aiter.fused_moe_.default"
#: The real rows of 13 spread over 8 ranks of 4 gathered rows each.
SPREAD = [2, 2, 2, 2, 2, 1, 1, 1]


def test_a_point_routes_each_rank_s_rows_past_its_real_ones_to_no_expert():
    stub = _stub((16, 2))
    # ATOM's ids buffer, its third column a fused shared expert
    stub.shared = torch.arange(96, dtype=torch.int32).view(32, 3)
    every = stub._route(_spec([32, 3]), 0)
    stub.real = (13, 8, 32)  # 13 real rows of the 32 a DP group of 8 gathers

    ids = stub._route(_spec([32, 3]), 0)

    real = [4 * r + i for r, n in enumerate(SPREAD) for i in range(n)]
    pad = sorted(set(range(32)) - set(real))
    assert (ids[pad, :2] == -1).all()
    assert torch.equal(ids[real, :2], every[real, :2])  # one seeded draw
    assert torch.equal(ids[:, 2], stub.shared[:, 2])  # its shared expert on every row
    assert sum(stub.loads[-1]) == 13 * 2
    # a rank's own rows before the gather route as they are
    assert (stub._route(_spec([4, 2]), 0) >= 0).all()


def test_each_copy_routes_its_real_rows_alone_and_records_their_loads():
    stub = _stub((16, 2))
    stub.real = (2, 1, 4)  # one rank's two real rows of its rung of 4

    record, copies = _timed(stub, MOE, 3)

    for c in copies:
        assert (c["topk_ids"][2:] == -1).all() and (c["topk_ids"][:2] >= 0).all()
    assert record["routing"]["activated"] == [
        len(c["topk_ids"][:2].unique()) for c in copies
    ]


def test_a_shape_states_its_real_rows_and_its_graph_is_its_rung_s(monkeypatch):
    shape = decode(4, 64)._replace(real=13)
    asked = []
    monkeypatch.setattr(
        "compass.engines.atom.capture.forward.structure", lambda *a, **k: ""
    )
    monkeypatch.setattr(
        "compass.pricing.op.capture.graph_key",
        lambda at, text, source: asked.append(text),
    )
    store = SimpleNamespace(
        directory_for=lambda key: pathlib.Path("/"),
        read=lambda key: SimpleNamespace(read_member=lambda *a: '{"region": {}}'),
    )
    monkeypatch.setattr("compass.engines.atom.run.graph_readings", lambda model: {})
    monkeypatch.setattr(
        "compass.engines.atom.run.load_graph",
        lambda store, key, readings: store.read(key),
    )

    ops.graph(store, SimpleNamespace(model=None), shape)

    assert str(shape) == "decode B=4 G=64 R=13"
    assert ops._shape(str(shape)) == shape
    assert asked == ["decode B=4 G=64"]


def _routed_graph(dp):
    """`test_bench_ops_plan`'s graph with an MoE leaf whose ids hold the rows
    its group of `dp` gathers."""

    def at(store, config, shape, arch=None):
        rows = shape.tokens if shape.phase == "prefill" else shape.seqs
        attn = _leaf(
            "aiter.attn",
            ("q", _t([rows, 8], "activation")),
            ("layer", ir.ContextRef(KEY)),
            key=KEY,
        )
        ids = _t([dp * rows, 2], "activation", dtype="torch.int32")
        return _graph(attn, _leaf(FUSED, ("topk_ids", ids)), layers=2)

    return at


def _routed_bench(fn, config, todo, llc):
    """A device timing the MoE leaf a microsecond per real row, as routed, and
    every other leaf at a microsecond."""
    got = []
    for shape, context, found in todo:
        for sig, (op, _) in found.items():
            point = {"shape": str(shape), "context": context, "op": op["op"]}
            point |= {"leaf": sig, "kernels": ["k"], "cold_ns": 1e3}
            if op["op"] == FUSED:
                rows = op["args"]["topk_ids"]["shape"][0]
                point |= {"routing": {"seed": 0}, "cold_ns": 1e3 * (shape.real or rows)}
            got.append(point)
    return got


def _steps(path, dp, *steps, query=1):
    """A record directory of decode `steps` at rung 4 on `dp` ranks, each its
    rows' contexts and, under DP, its group's tokens, a dummy forward's row
    each, and how many of its last ranks ran it as a dummy forward; each row
    of `query` tokens."""
    (path / "steps").mkdir(parents=True)
    (path / "run.json").write_text("{}")
    for rank in range(dp):
        lines = []
        for i, (contexts, tokens, dummies) in enumerate(steps):
            dummy = rank >= dp - dummies
            line = {"step": i, "is_dummy_run": dummy, "rung": 4}
            rows = [[query, c, True] for c in contexts]
            line["rows"] = [[1, 1, True]] if dummy else rows
            line |= {"moe_rows": 4 * dp * query, "moe_tokens": tokens} if dp > 1 else {}
            lines.append(json.dumps(line) + "\n")
        (path / "steps" / f"dp{rank}.jsonl").write_text("".join(lines))
    return str(path)


@pytest.mark.parametrize(
    "dp, steps, real",
    [
        # one rank: each step's own rows, from one row up
        (1, [([1000, 3000], None, 0), ([2000] * 3, None, 0)], [1, 2, 3]),
        # DP 4: each step's group's tokens of the 16 rows its MoE gathers, its
        # two dummy forwards' rows as one, as a run asks them
        (4, [([1000, 3000], 5, 0), ([2000] * 3, 9, 2)], [1, 5, 8]),
    ],
)
def test_a_plan_measures_a_rung_s_routed_leaf_at_its_steps_real_rows(
    bench, tmp_path, monkeypatch, dp, steps, real  # noqa: F811
):
    monkeypatch.setattr(ops, "graph", _routed_graph(dp))
    monkeypatch.setattr(ops, "_child", _routed_bench)
    parallel = SimpleNamespace(data_parallel_size=dp)
    config = SimpleNamespace(**vars(CONFIG), parallel_config=parallel)
    store, root, key, run = bench
    population = _steps(tmp_path / "plan", dp, *steps)
    args = SimpleNamespace(plan=[population], store=root, llc_mib=256)
    out = tmp_path / "out"
    out.mkdir()

    ops.plan(store, key, config, run, args, "compass measure ops --plan", out)

    records = [json.loads(x) for x in (out / "plan.jsonl").read_text().splitlines()]

    stated = {(r["op"], r["shape"]) for r in records if " R=" in r["shape"]}
    assert stated == {(FUSED, f"decode B=4 R={n}") for n in real}
    params = fit_ops.fit(records)
    fit_ops.held_out(params)
    [(op, _)] = [
        leaf
        for leaf in ops.leaves(
            _routed_graph(dp)(None, None, decode(4))["region"]
        ).values()
        if leaf[0]["op"] == FUSED
    ]
    listed = fit_ops.PriceList(params)

    def price(*r):
        return listed.price((op, ("decode", 4, 4, None, 3000, 2000.0, *r), None))

    assert price(real[-1]).seconds == pytest.approx(real[-1] * 1e-6)
    assert price(None).seconds == pytest.approx(4 * dp * 1e-6)  # every row
    assert price().seconds == pytest.approx(4 * dp * 1e-6)


def _table_bench(fn, config, todo, llc):
    """`_routed_bench` under the reach table `ops.REACH` names, as the stub
    draws there: the MoE leaf of a point drawn at it (`at_reach`) records the
    table's digest, and refuses where no bin holds its real rows."""
    reach, got = ops._reach_table(), []
    [(least, most, _)] = reach.routings[16, 2][0]
    for shape, context, found in todo:
        for point in _routed_bench(fn, config, [(shape, context, found)], llc):
            op = found[point["leaf"]][0]
            if drawn := ops.at_reach(reach, shape, op):
                point |= {"reach": drawn}
                rows = shape.real or op["args"]["topk_ids"]["shape"][0]
                if not least <= rows <= most:
                    point.pop("routing")
                    point["refused"] = f"no bin of the reach table holds {rows} rows"
            got.append(point)
    return got


def test_a_plan_places_a_rung_s_real_row_points_past_its_every_row_point_refused_at_the_table(
    bench, tmp_path, monkeypatch  # noqa: F811
):
    # DP 4 with expert parallelism off: rung 4's every-row point routes the 16
    # rows its MoE gathers, past the table's one bin of 1 to 8 rows, and
    # refuses; the real rows its steps ran, 1, 5 and 8, each draw at the table
    table = {"model": "sha256:0", "ep": 1, "drafts": 0, "measured": {}}
    table["routings"] = [
        {
            "experts": 16,
            "top_k": 2,
            "decode": [{"rows": [1, 8], "live": 1.0, "uniform": 2.0, "steps": 9}],
        }
    ]
    (tmp_path / "reach.json").write_text(text := json.dumps(table))
    monkeypatch.setenv(ops.REACH, str(tmp_path / "reach.json"))
    monkeypatch.setattr(ops, "graph", _routed_graph(4))
    monkeypatch.setattr(ops, "_child", _table_bench)
    parallel = SimpleNamespace(data_parallel_size=4)
    config = SimpleNamespace(**vars(CONFIG), parallel_config=parallel)
    store, root, key, run = bench
    population = _steps(tmp_path / "plan", 4, ([1000, 3000], 5, 0), ([2000] * 3, 9, 2))
    args = SimpleNamespace(plan=[population], store=root, llc_mib=256)
    out = tmp_path / "out"
    out.mkdir()

    ops.plan(store, key, config, run, args, "compass measure ops --plan", out)

    records = [json.loads(x) for x in (out / "plan.jsonl").read_text().splitlines()]
    digest = "sha256:" + hashlib.sha256(text.encode()).hexdigest()
    every = [r for r in records if r["op"] == FUSED and r["shape"] == "decode B=4"]
    assert every and all(
        "no bin" in r["refused"] and r["reach"] == digest for r in every
    )
    stated = {
        (r["shape"], r["reach"], "token" in r)
        for r in records
        if r["op"] == FUSED and " R=" in r["shape"]
    }
    assert stated == {(f"decode B=4 R={n}", digest, True) for n in (1, 5, 8)}


class _Asked(CostSource):
    """A price list that notes each bound it is asked at, and declines."""

    name = LISTED

    def __init__(self):
        self.bounds = []

    def price(self, request):
        self.bounds.append(request[1])
        return self.refuse("asked")


@pytest.mark.parametrize(
    "view, dp, real",
    [
        # one rank: its own tokens, two rows at rung 4
        (BatchView((RequestShape(1, 900, True),) * 2, graph_rows=4), 1, 2),
        # DP 8: the group's 14 tokens, its two dummy forwards' rows as one
        (
            BatchView(
                (RequestShape(1, 900, True),) * 2,
                graph_rows=4,
                moe_routed_rows=32,
                moe_tokens=14,
                group_dummies=2,
            ),
            8,
            13,
        ),
        # a DP step stating no real tokens: every row
        (
            BatchView((RequestShape(1, 900, True),), graph_rows=4, moe_routed_rows=32),
            8,
            None,
        ),
        # a prefill: no pad rows
        (BatchView((RequestShape(9, 9, False),), produces_output=True), 1, None),
    ],
)
def test_a_step_is_asked_at_the_real_rows_its_moe_runs(view, dp, real):
    asked = _Asked()
    backend = OpGraphBackend(
        SPEC, lambda *s, **_: g(4, 64, 64), kv="bf16", dp=dp, price_list=asked
    )

    backend.price(view)

    assert [b[6] for b in asked.bounds] == [real]


def _moe(dp, shape):
    """The MoE leaf of `_routed_graph(dp)` at `shape`, by its signature."""
    region = _routed_graph(dp)(None, None, shape)["region"]
    return {s: leaf for s, leaf in ops.leaves(region).items() if leaf[0]["op"] == FUSED}


def test_an_unpadded_step_between_two_rungs_prices_along_b_at_every_row():
    # one rank: every-row points at rungs 1, 2 and 4, and rung 4's at 1 to 3
    # real rows, a microsecond a real row
    shapes = [decode(b) for b in (1, 2, 4)]
    shapes += [decode(4)._replace(real=n) for n in (1, 2, 3)]
    records = [
        {"shape": str(s), "context": c, "op": FUSED, "leaf": sig, "kernels": ["k"]}
        | {"cold_ns": 1e3 * (s.real or s.tokens), "routing": {"seed": 0}}
        for s in shapes
        for sig in _moe(1, s)
        for c in (50, 3000)
    ]
    params = fit_ops.fit(records)
    fit_ops.held_out(params)
    listed = fit_ops.PriceList(params)

    def price(b, real):
        [(op, _)] = _moe(1, decode(b)).values()
        return listed.price((op, ("decode", b, b, None, 50, 50.0, real), None))

    assert price(3, 3).seconds == pytest.approx(3e-6)  # no pad row, between rungs
    assert price(4, 2).seconds == pytest.approx(2e-6)  # two pad rows at rung 4


@pytest.mark.parametrize(
    "dp, real, batch, ladders, routed",
    [
        # one rank: two real rows of rung 4, its batch holding them alone,
        # padded to the rung
        (1, 2, 2, {(4,)}, [0, 1]),
        # DP 2: five real rows of the 8 gathered, 3 first in rank 0's block of
        # 4 and 2 in rank 1's; its batch the rung's rows
        (2, 5, 4, {(0,)}, [0, 1, 2, 4, 5]),
    ],
)
def test_a_point_stating_its_real_rows_routes_only_them_on_its_batch(
    monkeypatch, dp, real, batch, ladders, routed
):
    monkeypatch.setattr(fctx._forward_kv_cache_context, "kv_cache_data", {})
    runner = _Padding()
    runner.model.append(_Experts(16, 2))
    runner.config.parallel_config = SimpleNamespace(data_parallel_size=dp)
    runner.ladders, batches, graphs = set(), [], []
    rule = SimpleNamespace(
        block_size=16,
        batch=lambda view, block, slot: batches.append(view["rows"]) or (block, slot),
    )
    shape = decode(4)._replace(real=real)

    def replay(fn, calls, flush=None):
        graphs.append(calls)
        return [1.0] * ops.REPEATS

    with (
        patch.object(ops, "_function", return_value=lambda **kwargs: None),
        patch.object(ops, "_kernels", return_value=(["k"], [None], 1.0)),
        patch.object(ops, "_replay", side_effect=replay),
    ):
        [record] = ops.Stub(runner, 10_000).point(rule, shape, 20, _moe(dp, shape))

    assert record["shape"] == f"decode B=4 R={real}" and "refused" not in record
    assert len(batches[0]) == batch and runner.ladders == ladders
    pad = sorted(set(range(4 * dp)) - set(routed))
    for kwargs, _ in graphs[0]:
        assert (kwargs["topk_ids"][pad] == -1).all()
        assert (kwargs["topk_ids"][routed] >= 0).all()


@pytest.mark.parametrize("rung, real, ladders", [(1, 1, {(0,)}), (2, 2, {(2,)})])
def test_a_point_of_fewer_real_rows_than_a_row_verifies_holds_one_row(
    monkeypatch, rung, real, ladders
):
    # One rank under three drafts, whose steps decode a token a row, as a TP
    # MTP3 prefill side's do: its rung's routed leaf, four rows a sequence,
    # is asked at fewer real rows than one row verifies. Its batch holds one
    # row verifying its drafts, padded to the rung, and routes the real ones.
    monkeypatch.setattr(fctx._forward_kv_cache_context, "kv_cache_data", {})
    runner = _Padding()
    runner.model.append(_Experts(16, 2))
    runner.config.parallel_config = SimpleNamespace(data_parallel_size=1)
    runner.ladders, batches, graphs = set(), [], []
    rule = SimpleNamespace(
        block_size=16,
        drafts=3,
        batch=lambda view, block, slot: batches.append(view["rows"]) or (block, slot),
    )
    ids = _t([4 * rung, 2], "activation", dtype="torch.int32")
    found = ops.leaves(_graph(_leaf(FUSED, ("topk_ids", ids)), layers=1)["region"])
    shape = decode(rung)._replace(real=real)

    def replay(fn, calls, flush=None):
        graphs.append(calls)
        return [1.0] * ops.REPEATS

    with (
        patch.object(ops, "_function", return_value=lambda **kwargs: None),
        patch.object(ops, "_kernels", return_value=(["k"], [None], 1.0)),
        patch.object(ops, "_replay", side_effect=replay),
    ):
        [record] = ops.Stub(runner, 10_000).point(rule, shape, 20, found)

    assert record["shape"] == f"decode B={rung} R={real}" and "refused" not in record
    assert batches[0] == [[4, 23, True]] and runner.ladders == ladders
    for kwargs, _ in graphs[0]:
        assert (kwargs["topk_ids"][real:] == -1).all()
        assert (kwargs["topk_ids"][:real] >= 0).all()


@pytest.mark.parametrize(
    "shape, target, routed",
    [
        # c128's rung 8 at DP 4: the target routes the 126 real rows of the 192
        # its MoE gathers, the drafter its pass's 5 rows for each of their 21
        # requests, of 6 rows each
        (decode(8)._replace(real=126), 192, [126, 105]),
        # every request's rows: no pad row, each records its every row
        (decode(8)._replace(real=192), 192, [192, 160]),
        # a P/D producer's decode, its rows verifying none: the target's MoE
        # gathers a row a request, 16 of 32 real, and the drafter routes 5
        # rows for each of those 16 requests
        (decode(8)._replace(verifies=0, real=16), 32, [16, 80]),
    ],
)
def test_a_point_stating_its_real_rows_records_those_its_leaves_routed(
    monkeypatch, tmp_path, shape, target, routed
):
    stub, _ = _off(monkeypatch, tmp_path)
    leaves = _expert(target, 6), _expert(160, 3, drafted=True)

    stated, _ = _drafted_point(stub, shape, *leaves)
    every, _ = _drafted_point(stub, shape._replace(real=None), *leaves)

    assert [r["real_rows"] for r in stated] == routed
    verifies = 5 if shape.verifies is None else shape.verifies
    assert routed[1] == drafted_rows(shape.real, verifies, 5)
    assert not [r for r in every if "real_rows" in r or "refused" in r]


def _drafter_moe(rows):
    """A drafter's MoE leaf whose top-1 ids hold `rows` rows: its signature
    and the leaf."""
    ids = _t([rows, 1], "activation", dtype="torch.int32")
    graph = _graph(_leaf(FUSED, ("topk_ids", ids)), layers=1)
    [(sig, (op, _))] = ops.leaves(graph["region"]).items()
    return sig, op


def test_fit_reads_a_drafter_point_s_pad_rows_off_the_rows_it_routed():
    # c128's rung 8 at DP 4 under five drafts: the drafter's pass of 160 rows
    # routes 5 a request, at one request's real rows, 21 requests' and all
    # 32's, a microsecond a routed row
    sig, op = _drafter_moe(160)
    records = [
        {"shape": f"decode B=8 R={r}", "context": 900, "op": FUSED, "leaf": sig}
        | {"kernels": ["k"], "cold_ns": 1e3 * n, "real_rows": n}
        for r, n in ((6, 5), (126, 105), (192, 160))
    ]
    listed = fit_ops.PriceList(fit_ops.fit(records))

    def price(real):
        bound = ("decode", 8, 8, None, 900, 900.0, drafted_rows(real, 5, 5))
        return listed.price((op, bound, None)).seconds

    assert price(126) == pytest.approx(105e-6)  # at its point
    assert price(72) == pytest.approx(60e-6)  # 12 requests, between 1 and 21
    assert price(192) == pytest.approx(160e-6)


#: A block drafter of two drafts at DP 2: a decode row verifies 3 tokens,
#: and the drafter's pass routes 2 rows a request.
DSPARK = SimpleNamespace(
    **vars(CONFIG)
    | {
        "parallel_config": SimpleNamespace(data_parallel_size=2),
        "speculative_config": SimpleNamespace(
            num_speculative_tokens=2, use_dspark=lambda: True
        ),
    }
)


def _dspark_graph(store, config, shape, arch=None, output=True, draft=False):
    """`_routed_graph(2)`'s graph, its MoE gathering 3 tokens a row; its
    drafter's, an MoE gathering top-1 ids for the 2 rows its pass runs a
    row; and its draft-KV pass's, a leaf of its own. A decode has no middle
    chunk's."""
    if not output:
        raise ArtifactRefusal(Rule.RESOLUTION, f"no op_graph holds {shape}", "")
    rows = 2 * shape.seqs
    if draft == KV:
        kv = _leaf("aiter.write_kv", ("x", _t([shape.seqs, 8], "activation")))
        return _graph(kv, layers=1)
    if draft:
        ids = _t([rows * 2, 1], "activation", dtype="torch.int32")
        return _graph(_leaf(FUSED, ("topk_ids", ids)), layers=1)
    attn = _leaf(
        "aiter.attn",
        ("q", _t([shape.seqs, 8], "activation")),
        ("layer", ir.ContextRef(KEY)),
        key=KEY,
    )
    ids = _t([rows * 3, 2], "activation", dtype="torch.int32")
    return _graph(attn, _leaf(FUSED, ("topk_ids", ids)), layers=2)


def _dspark_bench(fn, config, todo, llc):
    """A device timing an MoE leaf a microsecond per row its ids route to an
    expert, and every other leaf a microsecond; at a point stating real rows
    `R` the MoE leaves record those they route, as the stub does: the
    target's `R`, the drafter's its pass's 2 rows for each request of 3 rows.
    Under the reach table `ops.REACH` names, a point drawn at it (`at_reach`)
    records the table's digest, and refuses where no bin holds the rows its
    ids route."""
    reach, got = ops._reach_table(), []
    for shape, context, found in todo:
        for sig, (op, _) in found.items():
            point = {"shape": str(shape), "context": context, "op": op["op"]}
            point |= {"leaf": sig, "kernels": ["k"], "cold_ns": 1e3}
            if op["op"] == FUSED:
                rows = op["args"]["topk_ids"]["shape"][0]
                if shape.real is not None:
                    drafted = op.get("drafted")
                    rows = drafted_rows(shape.real, 2, 2) if drafted else shape.real
                    point["real_rows"] = rows
                point |= {"routing": {"seed": 0}, "cold_ns": 1e3 * rows}
                if drawn := ops.at_reach(reach, shape, op):
                    point["reach"] = drawn
                    [(least, most, _)] = reach.routings[8, 1][0]
                    if not least <= rows <= most:
                        point.pop("routing")
                        point["refused"] = f"no bin holds {rows} rows"
            got.append(point)
    return got


@pytest.mark.parametrize("table", [False, True])
def test_a_plan_measures_a_block_drafter_s_routed_leaf_at_its_steps_real_requests_alone(
    bench, tmp_path, monkeypatch, table  # noqa: F811
):
    # DP 2 under two drafts: rung 4's steps ran 9 and 10 real rows of the 24
    # its MoE gathers, 3 and 4 requests' rows. The drafter's pass of 16 rows
    # is measured at one request's, those 3 and 4 requests', and every
    # request's, each stating the target's rows for them, and at no point
    # stating none, which would draw beside them; rungs 1 and 2, which no
    # step ran, keep their every-row points. Under a reach table whose bin
    # holds 2 to 8 of the drafter's rows, every request's 16 refuse.
    if table:
        decode_bin = {"rows": [2, 8], "live": 1.0, "uniform": 2.0, "steps": 9}
        routing = {"experts": 8, "top_k": 1, "decode": [decode_bin]}
        reach = {"model": "sha256:0", "ep": 1, "drafts": 2, "measured": {}}
        reach["routings"] = [routing]
        (tmp_path / "reach.json").write_text(json.dumps(reach))
        monkeypatch.setenv(ops.REACH, str(tmp_path / "reach.json"))
    monkeypatch.setattr(ops, "graph", _dspark_graph)
    monkeypatch.setattr(ops, "_child", _dspark_bench)
    store, root, key, run = bench
    steps = ([1000, 3000], 9, 0), ([2000] * 3, 10, 0)
    population = _steps(tmp_path / "plan", 2, *steps, query=3)
    args = SimpleNamespace(plan=[population], store=root, llc_mib=256)
    (out := tmp_path / "out").mkdir()

    ops.plan(store, key, DSPARK, run, args, "compass measure ops --plan", out)

    # what `fit ops` reads of the directory: each round's points and the plan's
    lists = [*sorted(out.glob("round*/ops.jsonl")), out / "plan.jsonl"]
    listed = [json.loads(x) for f in lists for x in f.read_text().splitlines()]

    def drafter(r):
        return r["op"] == FUSED and routed_top_k(json.loads(r["leaf"])) == 1

    stated = {f"decode B=4 R={n}" for n in (3, 9, 12, 24)}
    assert {r["shape"] for r in listed if drafter(r)} == {
        "decode B=1",
        "decode B=2",
        *stated,
    }
    refused = {r["shape"] for r in listed if drafter(r) and "refused" in r}
    assert refused == ({"decode B=4 R=24"} if table else set())
    records = [json.loads(x) for x in (out / "plan.jsonl").read_text().splitlines()]
    params = fit_ops.fit([r for r in records if "refused" not in r])
    fit_ops.held_out(params)
    listed = fit_ops.PriceList(params)
    region = _dspark_graph(None, None, decode(4), draft=True)["region"]
    [(op, _)] = ops.leaves(region).values()

    def price(real):
        bound = ("decode", 4, 4, None, 3000, 2000.0, drafted_rows(real, 2, 2))
        return listed.price((op, bound, None)).seconds

    assert price(10) == pytest.approx(8e-6)  # 4 requests, a point
    assert price(5) == pytest.approx(4e-6)  # 2, between 1 and 3
    # coverage reads the drafter's leaf there as a run does, each rank's step
    report = ops.coverage(store, root, DSPARK, [population], records, "gfx942")
    assert report["by part"] == {
        part: {"steps": 4, "covered": 4} for part in ("target", "draft", "draft_kv")
    }


@pytest.mark.parametrize(
    "shape",
    [
        # c128 at DP 4: a rank prefilling 3 rows beside a peer of 4, its
        # drafter's pass at the group's batch of 4, 5 drafts a request
        prefill(512, 3, None, 4)._replace(real=96),
        # a rank of the group's batch itself, whose shape states no W
        prefill(512, 4)._replace(real=96),
    ],
)
def test_a_dp_prefill_s_block_drafter_routes_every_row_of_its_group_s_pass_at_the_table(
    monkeypatch, tmp_path, shape
):
    # every request's rows, 4 a rank: the pass's 80 rows, each routed, drawn
    # at the drafter's bin holding them
    stub, reach = _off(monkeypatch, tmp_path)
    stub.runner.capture_sizes_np = np.array([0], dtype=np.int32)
    drafter = _expert(80, 3, drafted=True)

    [record], [copies] = _drafted_point(stub, shape, drafter)

    assert record["reach"] == reach.digest and record["real_rows"] == 80
    assert record["routing"]["reach"]["bin"] == [5, 640]
    for kwargs in copies:
        assert (kwargs["topk_ids"] >= 0).all()
    # the target's prefill leaf, and the drafter's at a point stating no real
    # rows, draw uniformly
    assert ops.at_reach(reach, shape, _expert(96, 6)) is None
    assert ops.at_reach(reach, shape._replace(real=None), drafter) is None


def _group_graph(store, config, shape, arch=None, output=True, draft=False):
    """`_dspark_graph`, a prefill's drafter's MoE gathering its pass's 2 rows
    for each of the W requests its group's batch holds, from each of 2 ranks."""
    if shape.phase == "prefill" and draft is True:
        rows = 2 * (shape.width or shape.seqs) * 2
        ids = _t([rows, 1], "activation", dtype="torch.int32")
        return _graph(_leaf(FUSED, ("topk_ids", ids)), layers=1)
    return _dspark_graph(store, config, shape, arch, output, draft)


def _live_bench(fn, config, todo, llc):
    """`_dspark_bench`, a point drawn at the reach table timed at half: live
    routing reaches fewer experts than uniform's."""
    got = _dspark_bench(fn, config, todo, llc)
    for point in got:
        if "reach" in point and "refused" not in point:
            point["cold_ns"] /= 2
    return got


def _prefills(path, own):
    """A record directory of DP 2 under DSpark's two drafts, ladder 1, 2 and
    4: a decode step at rung 1, a row a rank at contexts 1000 and 3000, then a
    prefill step, rank r prefilling `own[r]` rows of 100 tokens."""
    (path / "steps").mkdir(parents=True)
    (path / "run.json").write_text("{}")
    every, engine = 100 * sum(own), {"speculative": ["dspark", 2], "ladder": [1, 2, 4]}
    for rank, n in enumerate(own):
        first = {"step": 0, "is_dummy_run": False, "rung": 1}
        first |= {"rows": [[3, 1000 + 2000 * rank, True]]}
        first |= {"moe_rows": 6, "moe_tokens": 6}
        second = {"step": 1, "is_dummy_run": False, "rung": None}
        second |= {"rows": [[100, 100, False]] * n, "produces_output": True}
        second |= {"moe_rows": every, "moe_tokens": every}
        record = path / "steps" / f"dp{rank}.jsonl"
        record.write_text("".join(json.dumps(s) + "\n" for s in (first, second)))
        record.with_suffix(".engine.json").write_text(json.dumps(engine))
    return str(path)


@pytest.mark.parametrize("most", [None, 8, 6])
def test_a_plan_measures_a_dp_prefill_s_block_drafter_at_its_group_s_rows(
    bench, tmp_path, monkeypatch, most  # noqa: F811
):
    # DP 2 under two drafts: a rank prefilling one row beside a peer of two,
    # both drafting at the group's batch of 2, their passes' MoE routing 8
    # rows, each real. Measured at every request's rows, 12 as the target's,
    # and, as every drafter's prefill leaf, at no point stating none; drawn at
    # a reach table whose bin holds 2 to `most` rows of the drafter's, and
    # refused where it holds fewer
    if most:
        decode_bin = {"rows": [2, most], "live": 1.0, "uniform": 2.0, "steps": 9}
        routing = {"experts": 8, "top_k": 1, "decode": [decode_bin]}
        reach = {"model": "sha256:0", "ep": 1, "drafts": 2, "measured": {}}
        reach["routings"] = [routing]
        (tmp_path / "reach.json").write_text(text := json.dumps(reach))
        monkeypatch.setenv(ops.REACH, str(tmp_path / "reach.json"))
    monkeypatch.setattr(ops, "graph", _group_graph)
    monkeypatch.setattr(ops, "_child", _live_bench)
    store, root, key, run = bench
    population = _prefills(tmp_path / "plan", (1, 2))
    args = SimpleNamespace(plan=[population], store=root, llc_mib=256)
    (out := tmp_path / "out").mkdir()

    ops.plan(store, key, DSPARK, run, args, "compass measure ops --plan", out)

    lists = [*sorted(out.glob("round*/ops.jsonl")), out / "plan.jsonl"]
    listed = [json.loads(x) for f in lists for x in f.read_text().splitlines()]
    drafted = [
        r
        for r in listed
        if r["op"] == FUSED
        and r["shape"].startswith("prefill")
        and routed_top_k(json.loads(r["leaf"])) == 1
    ]
    grouped = [r for r in drafted if routed_rows(json.loads(r["leaf"])) == 8]
    shapes = {"prefill T=100 B=1 W=2 G=300 R=12", "prefill T=200 B=2 G=300 R=12"}
    assert {r["shape"] for r in grouped} == shapes
    assert {str(ops._shape(s)) for s in shapes} == shapes
    assert all(" R=" in r["shape"] for r in drafted)
    digest = most and "sha256:" + hashlib.sha256(text.encode()).hexdigest()
    assert {r.get("reach") for r in drafted} == {digest}
    assert all(("refused" in r) == (most == 6) for r in grouped)
    records = [json.loads(x) for x in (out / "plan.jsonl").read_text().splitlines()]
    params = fit_ops.fit([r for r in records if "refused" not in r])
    fit_ops.held_out(params)
    listed = fit_ops.PriceList(params)
    region = _group_graph(None, None, prefill(100, 1, 300, 2), draft=True)["region"]
    [(op, _)] = ops.leaves(region).values()
    # the run asks the first rank's drafter at its group's batch
    backend = OpGraphBackend(
        SPEC, None, kv="bf16", dp=2, drafts=2, block=True, price_list=listed
    )
    view = BatchView(
        (RequestShape(100, 100, False),),
        moe_routed_rows=300,
        moe_tokens=300,
        dp_rank=0,
        produces_output=True,
        draft_group_bs=2,
    )
    got = listed.price((op, _ran_at(op, backend._bound(view, draft=True)), None))
    if most == 6:
        assert "no point of its signature was measured" in got.reason
    else:
        assert got.seconds == pytest.approx(8e-6 / (2 if most else 1))
    # coverage reads the drafter's leaf there as a run does, each rank's step
    report = ops.coverage(store, root, DSPARK, [population], records, "gfx942")
    assert report["by part"]["draft"] == {"steps": 4, "covered": 2 + 2 * (most != 6)}


def test_a_dp_prefill_s_block_drafter_past_its_routing_s_bins_refuses_naming_them(
    monkeypatch, tmp_path
):
    # the drafter's routing binned to 60 rows: its group's pass of 80 refuses
    drafter = ROUTINGS["routings"][1]
    binned = drafter | {"decode": [drafter["decode"][0] | {"rows": [5, 60]}]}
    table = ROUTINGS | {"routings": [ROUTINGS["routings"][0], binned]}
    stub, _ = _off(monkeypatch, tmp_path, table)
    shape = prefill(512, 4)._replace(real=96)

    record, _ = _pointed(stub, shape, _expert(80, 3, drafted=True))

    assert "no bin of the reach table holds 80 rows" in record["refused"]
