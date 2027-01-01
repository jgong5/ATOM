# SPDX-License-Identifier: MIT
"""`compass measure ops --plan` and `--coverage` over a record whose DP group
split a prefill step under two-batch overlap: each reads the step as its two
micro-batches at their own rows, as `trace ops --population` traces it and
`OpGraphBackend` prices it, and the plan refuses a graph only that call traces
before it traces or measures anything. A micro-batch's point keeps its mark in
its record, and the plan densifies such points, measured or held in its store,
at the micro-batch's own graph; a plan without TBO that reads them back
densifies at its own steps' graphs. A decode's micro-batch that holds pad rows
is measured at each count of real rows `OpGraphBackend` asks it at.
The bench and graphs are `test_bench_ops_plan`'s stand-ins.
"""

import json
from types import SimpleNamespace

import pytest
from test_artifact_store import clean_checkout  # noqa: F401  autouse
from test_bench_ops import KEY, _graph, _leaf, _measuring, _t
from test_bench_ops_plan import CONFIG, _bench, _plan, bench  # noqa: F401  a fixture
from test_bench_ops_real_rows import FUSED, _Asked
from test_work import SPEC

from compass.cost.artifacts import ArtifactRefusal, Rule
from compass.engines.atom.bench import ops
from compass.engines.atom.capture import forward
from compass.engines.atom.drive.run import op_coverage
from compass.pricing.op import ir
from compass.pricing.op.capture import population_shapes
from compass.pricing.op.fit.ops import PriceList, fit, held_out
from compass.pricing.op.op_graph import OpGraphBackend

#: Rank 0 prefills 9000 tokens, past the 8192-token bar, and rank 1 100: each
#: cuts its own at the midpoint, each micro-batch gathering both ranks' rows of
#: it (`test_op_graph_gathered`); then each decodes a row at its context.
RANKS = ([[9000, 9000, False]], 1000), ([[100, 100, False]], 3000)
HALVES = {"prefill T=4500 B=1 G=4550", "prefill T=50 B=1 G=4550"}
WHOLE = {"prefill T=9000 B=1 G=9100", "prefill T=100 B=1 G=9100"}


@pytest.fixture
def split(tmp_path, monkeypatch):
    """The record's directory, read under `--enable-tbo`."""
    monkeypatch.setattr(CONFIG, "enable_tbo", True)
    steps = tmp_path / "plan" / "steps"
    steps.mkdir(parents=True)
    (steps.parent / "run.json").write_text("{}")
    for rank, (rows, context) in enumerate(RANKS):
        prefill = {"step": 0, "rows": rows, "moe_rows": 9100, "rung": None}
        decode = {"step": 1, "rows": [[1, context, True]], "moe_rows": 2, "rung": 1}
        # 4500 tokens on each rank, under the bar: one step, its gather the default
        even = prefill | {"step": 2, "rows": [[4500, 4500, False]], "moe_rows": 9000}
        lines = (
            json.dumps(s | {"is_dummy_run": False}) for s in (prefill, decode, even)
        )
        (steps / f"dp{rank}.jsonl").write_text("\n".join(lines) + "\n")
    return str(steps.parent)


def test_a_plan_loads_a_split_step_s_micro_batches_graphs_not_the_whole_step_s(
    bench, tmp_path, split, monkeypatch  # noqa: F811
):
    loaded, stand_in = set(), ops.graph

    def graph(store, config, shape, arch=None):
        loaded.add(str(shape))
        return stand_in(store, config, shape, arch)

    monkeypatch.setattr(ops, "graph", graph)
    _plan(bench, tmp_path, split)

    assert HALVES <= loaded and not loaded & WHOLE


def test_a_plan_reads_a_micro_batch_s_cached_tokens_off_its_own_rows(
    bench, tmp_path, split  # noqa: F811
):
    records = _plan(bench, tmp_path, split)

    # Rank 0's second micro-batch attends the 4500 tokens of its first.
    prefill = [r for r in records if r["shape"].startswith("prefill")]
    assert 4500 in {r["context"] for r in prefill if r["op"] == "aiter.attn"}


def test_coverage_counts_a_split_step_as_its_micro_batches(
    bench, tmp_path, split  # noqa: F811
):
    records = _plan(bench, tmp_path, split)
    store, root, _, _ = bench

    report = ops.coverage(store, root, CONFIG, [split], records, "gfx942")

    # Each rank's two micro-batches and its even step, each at points of its own
    # shape: `fit ops` prices a shape that states G apart from one that does not.
    assert report["by phase"]["prefill"] == {"steps": 6, "covered": 6}


def test_a_plan_refuses_a_micro_batch_no_graph_holds_before_tracing_or_measuring(
    bench, tmp_path, split, monkeypatch  # noqa: F811
):
    """`_bench` stands in for every child the plan starts, and takes no capture."""
    store, root, key, run = bench

    def empty(store, config, shape, arch=None):
        raise ArtifactRefusal(Rule.RESOLUTION, f"no op_graph holds {shape}", "")

    monkeypatch.setattr(ops, "graph", empty)
    monkeypatch.setattr(forward, "device_arch", lambda: "gfx942")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "3")
    config = SimpleNamespace(**vars(CONFIG), model="m")
    args = SimpleNamespace(plan=[split], store=root, llc_mib=256)

    with pytest.raises(ArtifactRefusal) as refused:
        ops.plan(store, key, config, run, args, "plan", tmp_path, ["--enable-tbo"])

    # `prefill T=4500 B=1`, the even step's, is one `--prefill 4500 1` names.
    assert refused.value.what.startswith("no op_graph holds prefill T=4500 B=1 G=4550")
    call = "compass trace ops --model m --tp 1 --arch gfx942 --gpu 3 --population"
    call += f" {split} --store {root} -- --enable-tbo"
    assert refused.value.remedy == f"trace it with {call}"
    assert _bench.calls == 0


def test_a_micro_batch_s_measured_point_keeps_its_mark_in_its_record(monkeypatch):
    _, todo = _measuring(monkeypatch)
    half = forward.prefill(4, 1)._replace(micro_batch=True)

    got = ops.measure(None, [(half, None, todo[1][2])], 10_000)

    assert [(r["shape"], r.get("micro_batch")) for r in got] == [
        ("prefill T=4 B=1", True)
    ] * 2


def _switching(fn, config, todo, llc):
    """`_bench` with prefill attention's kernel switching at 1000 cached tokens,
    between the 50 and the 4500 the micro-batches' rows cache, and each
    micro-batch's record marked as `Stub.point` marks it."""
    got = []
    for point in todo:
        for r in _bench(fn, config, [point], llc):
            if r["op"] == "aiter.attn" and r["shape"].startswith("prefill"):
                r["kernels"] = [f"p{int((r['context'] or 0) >= 1000)}"]
            got.append(r | ({"micro_batch": True} if point[0].micro_batch else {}))
    return got


def _unmarked(fn, config, todo, llc):
    """`_switching` as measured before a record kept a micro-batch's mark."""
    got = _switching(fn, config, todo, llc)
    return [{k: v for k, v in r.items() if k != "micro_batch"} for r in got]


@pytest.mark.parametrize("held", [False, True])
def test_a_plan_densifies_a_micro_batch_s_points_at_its_own_graph(
    bench, tmp_path, split, monkeypatch, held  # noqa: F811
):
    """The store holds the graphs of the record's shapes and of any shape that
    states no gather, which `trace ops --prefill` traces: at a micro-batch's
    gather only the micro-batch's own, so a whole step's there refuses. With
    `held` it also holds rounds 0 to 2's points, unmarked, which the plan reads
    back."""
    graphs, stand_in = set(population_shapes([split], True)), ops.graph

    def graph(store, config, shape, arch=None):
        if shape.gathered and shape not in graphs:
            raise ArtifactRefusal(Rule.RESOLUTION, f"no op_graph holds {shape}", "")
        return stand_in(store, config, shape, arch)

    monkeypatch.setattr(ops, "graph", graph)
    # what the `trace ops` call of a refusal names
    monkeypatch.setattr(CONFIG, "model", "m", raising=False)
    monkeypatch.setattr(forward, "device_arch", lambda: "gfx942")
    if held:  # a plan that stopped once it published round 2
        publish = ops.publish

        def stopped(*args):
            publish(*args)
            if args[-1].name == "round2":
                raise KeyboardInterrupt

        monkeypatch.setattr(ops, "publish", stopped)
        monkeypatch.setattr(ops, "_child", _unmarked)
        with pytest.raises(KeyboardInterrupt):
            _plan(bench, tmp_path, split)
        monkeypatch.setattr(ops, "publish", publish)
    monkeypatch.setattr(ops, "_child", _switching)

    records = _plan(bench, tmp_path, split)

    # Rank 1's micro-batch's attention, halved over cached tokens to the switch.
    attn = {
        r["context"]
        for r in records
        if r["op"] == "aiter.attn" and r["shape"] == "prefill T=50 B=1 G=4550"
    }
    assert {999, 1000} <= attn


def _whole(path):
    """A record whose ranks prefill 4500 fresh tokens and 50 past 5000 cached,
    each under the bar: with no TBO its steps are `prefill T=4500 B=1 G=4550`
    and `prefill T=50 B=1 G=4550`, the texts of `split`'s micro-batches."""
    steps = path / "whole" / "steps"
    steps.mkdir(parents=True)
    (steps.parent / "run.json").write_text("{}")
    ranks = ([[4500, 4500, False]], 1000), ([[50, 5050, False]], 3000)
    for rank, (rows, context) in enumerate(ranks):
        prefill = {"step": 0, "rows": rows, "moe_rows": 4550, "rung": None}
        decode = {"step": 1, "rows": [[1, context, True]], "moe_rows": 2, "rung": 1}
        lines = (json.dumps(s | {"is_dummy_run": False}) for s in (prefill, decode))
        (steps / f"dp{rank}.jsonl").write_text("\n".join(lines) + "\n")
    return str(steps.parent)


def test_a_plan_without_tbo_densifies_a_point_a_tbo_plan_stored_at_its_own_graph(
    bench, tmp_path, split, monkeypatch  # noqa: F811
):
    """A point's key holds no TBO switch, so a plan without `--enable-tbo` reads
    back the points a plan under it stored at its micro-batches' texts; a
    graph's structure does, so it holds no micro-batch's graph."""
    monkeypatch.setattr(CONFIG, "model", "m", raising=False)
    monkeypatch.setattr(forward, "device_arch", lambda: "gfx942")
    monkeypatch.setattr(ops, "_child", _switching)
    (tmp_path / "tbo").mkdir()
    stored = _plan(bench, tmp_path / "tbo", split)
    assert any(r.get("micro_batch") for r in stored)
    monkeypatch.setattr(CONFIG, "enable_tbo", False)
    whole = _whole(tmp_path)
    graphs, stand_in = set(population_shapes([whole], False)), ops.graph

    def graph(store, config, shape, arch=None):
        if shape.micro_batch or shape.gathered and shape not in graphs:
            raise ArtifactRefusal(Rule.RESOLUTION, f"no op_graph holds {shape}", "")
        return stand_in(store, config, shape, arch)

    monkeypatch.setattr(ops, "graph", graph)

    records = _plan(bench, tmp_path, whole)

    attn = {
        r["context"]
        for r in records
        if r["op"] == "aiter.attn" and r["shape"] == "prefill T=50 B=1 G=4550"
    }
    assert {999, 1000} <= attn


class _Noted(_Asked):
    """`_Asked` that notes each MoE leaf with the bound it is asked at."""

    def price(self, request):
        if request[0]["op"] == FUSED:
            self.bounds.append(request)
        return self.refuse("asked")


def _padded(bench, tmp_path, monkeypatch, held, query, sizes, at):  # noqa: F811
    """The plan's records over one decode step of `query` tokens a row, rank r
    holding `held[r]` rows padded as `at` states and cut at half of it, and what
    `OpGraphBackend` asks its price list of the step's MoE, whose microseconds are
    the square of its real rows, and one more: no two points' line reads a third."""
    dp, drafts, (bs,) = len(held), query - 1, at.values()
    line = {"step": 0, "is_dummy_run": False, "rung": None, **at}
    line |= {"moe_rows": bs * query * dp, "moe_tokens": query * sum(held)}
    line |= {"tbo_tokens": [[bs // 2 * query] * dp] * 2, "produces_output": True}
    lines = [line | {"dp_rank": r} for r in range(dp)]
    (tmp_path / "pad" / "steps").mkdir(parents=True)
    (tmp_path / "pad" / "run.json").write_text("{}")
    for r, n in enumerate(held):
        lines[r]["rows"] = [[query, 900, True]] * n
        (tmp_path / "pad" / "steps" / f"dp{r}.jsonl").write_text(json.dumps(lines[r]))

    def graph(store, config, shape, arch=None, output=True, draft=False):
        each = 1 + (drafts if shape.verifies is None else shape.verifies)
        rows = shape.gathered or dp * shape.tokens * each
        attn = _leaf("aiter.attn", ("layer", ir.ContextRef(KEY)), key=KEY)
        moe = _leaf(
            FUSED,
            ("hidden_states", _t([rows, 8], "activation")),
            ("topk_ids", _t([rows, 2], "activation", dtype="torch.int32")),
            ("w1", _t([8, 8, 8], "weight")),
        )
        return _graph(attn, moe, layers=2)

    def measured(fn, config, todo, llc):
        got = []
        for shape, context, found in todo:
            for sig, (op, _) in found.items():
                point = {"shape": str(shape), "context": context, "op": op["op"]}
                point |= {"leaf": sig, "kernels": ["k"], "cold_ns": 1e3}
                if op["op"] == FUSED:
                    rows = op["args"]["topk_ids"]["shape"][0]
                    rows = rows if shape.real is None else shape.real
                    point |= {"routing": {"seed": 0}, "cold_ns": 1e3 * (1 + rows**2)}
                mark = {"micro_batch": True} if shape.micro_batch else {}
                got.append(point | mark)
        return got

    spec = SimpleNamespace(num_speculative_tokens=drafts, use_dspark=lambda: False)
    parallel = SimpleNamespace(data_parallel_size=dp)
    for name, value in {
        "capture_sizes": sizes,
        "max_num_seqs": sizes[-1],
        "speculative_config": spec if drafts else None,
        "parallel_config": parallel,
    }.items():
        monkeypatch.setattr(CONFIG, name, value, raising=False)
    monkeypatch.setattr(ops, "graph", graph)
    monkeypatch.setattr(ops, "_child", measured)
    records = _plan(bench, tmp_path, str(tmp_path / "pad"))

    def region(phase, tokens, seqs, output, gathered=None, draft=False, **marks):
        shape = forward.Shape(phase, tokens, seqs, gathered, **marks)
        return graph(None, None, shape)["region"]

    noted = _Noted()
    backend = OpGraphBackend(
        SPEC, region, kv="bf16", dp=dp, drafts=drafts, price_list=noted
    )
    op_coverage(backend, [("", own) for own in lines])
    return records, noted.bounds


@pytest.mark.parametrize(
    "held, query, sizes, at",
    [
        ((3, 3), 1, [1, 2, 4], {"rung": 4}),
        ((3, 3), 1, [1, 2, 4], {"target_bs": 4}),
        ((3, 3), 2, [1, 2, 4], {"rung": 4}),
        ((3,), 1, [1, 2, 4], {"rung": 4}),
        # a rank's second micro-batch is pad rows alone
        ((3, 1), 1, [1, 2, 4], {"rung": 4}),
        ((2,), 1, [1, 4], {"rung": 4}),
        ((7, 7), 1, [1, 2, 4, 6, 8], {"rung": 8}),
        ((5, 5), 1, [1, 2, 4, 6, 8], {"rung": 6}),  # micro-batches between rungs
    ],
    ids=["3", "3-eager", "3-verify", "3-alone", "3-beside-1", "2-alone", "7", "5"],
)
def test_a_padded_split_decode_s_moe_is_measured_at_the_real_rows_a_run_asks(
    bench, tmp_path, monkeypatch, held, query, sizes, at  # noqa: F811
):
    monkeypatch.setattr(CONFIG, "enable_tbo", True)
    monkeypatch.setattr(CONFIG, "enable_tbo_decode", True)

    records, asked = _padded(bench, tmp_path, monkeypatch, held, query, sizes, at)

    for r in records:
        if r.get("micro_batch") or " G=" in r["shape"]:
            assert r.get("micro_batch") and r["op"] == FUSED
    held_out(params := fit(records))
    listed = PriceList(params)
    assert {bound[6] for _, bound, _ in asked} - {None}
    for leaf, bound, work in asked:
        rows = leaf["args"]["topk_ids"]["shape"][0]
        real = rows if bound[6] is None else bound[6]
        got = listed.price((leaf, bound, work))
        assert getattr(got, "seconds", got) == pytest.approx((1 + real**2) * 1e-6)


@pytest.mark.parametrize(
    "pads, real", [("rung", {"decode B=4 R=1", "decode B=4 R=6"}), ("target_bs", set())]
)
def test_a_padded_decode_no_split_cuts_plans_its_rung_s_real_rows_alone(
    bench, tmp_path, monkeypatch, pads, real  # noqa: F811
):
    monkeypatch.setattr(CONFIG, "enable_tbo", True)

    records, _ = _padded(bench, tmp_path, monkeypatch, (3, 3), 1, [1, 2, 4], {pads: 4})

    assert {r["shape"] for r in records if " R=" in r["shape"]} == real
