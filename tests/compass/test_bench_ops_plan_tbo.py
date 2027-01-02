# SPDX-License-Identifier: MIT
"""`compass measure ops --plan` and `--coverage` over a record whose DP group
split a prefill step under two-batch overlap: each reads the step as its two
micro-batches at their own rows, as `trace ops --population` traces it and
`OpGraphBackend` prices it, and the plan refuses a graph only that call traces
before it traces or measures anything. A micro-batch's point keeps its mark in
its record, and the plan densifies such points, measured or held in its store,
at the micro-batch's own graph; a plan without TBO that reads them back
densifies at its own steps' graphs. A decode's micro-batch is measured at each
leaf and count of real rows `OpGraphBackend` asks it at.
The bench and graphs are `test_bench_ops_plan`'s stand-ins.
"""

import json
from collections import defaultdict
from types import SimpleNamespace

import pytest
from test_artifact_store import clean_checkout  # noqa: F401  autouse
from test_bench_ops import KEY, _graph, _leaf, _measuring, _t
from test_bench_ops_plan import CONFIG, _bench, _plan, bench  # noqa: F401  a fixture
from test_bench_ops_real_rows import FUSED, _Asked
from test_fit_ops_mori_gathered import DISPATCH
from test_op_graph import HEAD
from test_op_work import t
from test_work import SPEC

from compass.cost.artifacts import ArtifactRefusal, Rule
from compass.cost.artifacts.publishing import op_points
from compass.engines.atom.bench import ops
from compass.engines.atom.capture import forward
from compass.engines.atom.drive.run import op_coverage
from compass.pricing.op import ir
from compass.pricing.op.capture import population_shapes
from compass.pricing.op.exchange import exchange
from compass.pricing.op.fit.ops import PriceList, fit, held_out
from compass.pricing.op.op_graph import OpGraphBackend

#: Rank 0 prefills 9000 tokens, past the 8192-token bar, and rank 1 100: each
#: cuts its own at the midpoint, each micro-batch gathering both ranks' rows of
#: it (`test_op_graph_gathered`); then each decodes a row at its context.
RANKS = ([[9000, 9000, False]], 1000), ([[100, 100, False]], 3000)
HALVES = {"prefill T=4500 B=1 G=4550", "prefill T=50 B=1 G=4550"}
WHOLE = {"prefill T=9000 B=1 G=9100", "prefill T=100 B=1 G=9100"}
REDUCE = "aiter.all_reduce_.default"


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
    """`_Asked` that notes each leaf with the bound it is asked at."""

    def price(self, request):
        self.bounds.append(request)
        return self.refuse("asked")


def _us(leaf, real, context):
    """A MoE's microseconds, on a curve no two points' line reads a third of:
    the square of its `real` rows, all where None, and one; a dispatch's by the rows
    a rank receives; an attention's its longest row's `context`; any other's one."""
    if leaf["op"] == "aiter.attn":
        return 1 + (context or 0)
    if leaf["op"] == DISPATCH:
        return leaf["out"][0][0]
    if leaf["op"] != FUSED:
        return 1
    return 1 + (leaf["args"]["topk_ids"]["shape"][0] if real is None else real) ** 2


def _padded(
    bench,  # noqa: F811
    tmp_path,
    monkeypatch,
    steps,
    query,
    sizes,
    pads="rung",
    drafts=None,
    contexts=None,
):
    """The plan's records over decode `steps` of `query` tokens a row, the rows
    each rank holds to the `pads` all pad to and cut at half of, and what
    `OpGraphBackend` asks its price list of them: a MoE, its dispatch, a GEMM that
    holds a table of 8 rows and one of a row past its own, an all-reduce,
    an attention, an argument of which changes at each second row, and a GEMM
    that only a micro-batch of one row runs. A rank that holds 0 is idle: its
    line holds its dummy forward's row, which the group's tokens leave out. A step
    to None pads and cuts none, and its ranks past the first prefill the tokens
    they hold. A drafter drafts what a row's tokens verify, or `drafts`. A row holds
    900 tokens of context, or its own of `contexts`, by step and rank."""
    (tmp_path / "pad" / "steps").mkdir(parents=True)
    (tmp_path / "pad" / "run.json").write_text("{}")
    drafts, lines = query - 1 if drafts is None else drafts, []
    for step, (held, bs) in enumerate(steps.items()):
        dp = len(held)
        line = {"step": step, "is_dummy_run": False, "rung": None, pads: bs}
        each, full = query if bs else 1, bs and bs * query * dp
        real = query * held[0] + each * sum(held[1:])
        line |= {"moe_rows": full or real, "moe_tokens": real, "produces_output": True}
        line |= {"tbo_tokens": [[bs // 2 * query] * dp] * 2} if bs else {}
        for r, n in enumerate(held):
            at = (contexts or {}).get((step, r), [900] * n)
            rows = [[query, c, True] for c in at]
            rows = rows if bs or not r else [[n, n, False]]
            own = {"dp_rank": r, "rows": rows or [[query, query, True]]}
            lines.append(line | own | {"is_dummy_run": not n})
            with (tmp_path / "pad" / "steps" / f"dp{r}.jsonl").open("a") as file:
                file.write(json.dumps(lines[-1]) + "\n")

    def graph(store, config, shape, arch=None, output=True, draft=False):
        each = 1 + (drafts if shape.verifies is None else shape.verifies)
        rows = shape.gathered or dp * shape.tokens * each
        splits = ("splits", 48 // (1 + shape.tokens // 2))
        attn = _leaf("aiter.attn", ("layer", ir.ContextRef(KEY)), splits, key=KEY)
        moe = _leaf(
            FUSED,
            ("hidden_states", _t([rows, 8], "activation")),
            ("topk_ids", _t([rows, 2], "activation", dtype="torch.int32")),
            ("w1", _t([8, 8, 8], "weight")),
        )
        x = _t([shape.tokens, 8], "activation")
        table = _t([8, 4], "metadata")
        ends = _t([shape.tokens + 1], "activation")
        gemm = _leaf("aiter.gemm", ("x", x), ("table", table), ("ends", ends))
        sent = _t([shape.tokens * each, 8], "activation")
        send = [(k, sent) for k in ("input", "weights", "indices")]
        send = *send, ("scales", None), ("num_ep_ranks", dp)
        reduce = _leaf(REDUCE, ("tensor", _t([3 * shape.tokens, 8], "activation")))
        own = [_leaf("aiter.gemm", ("own", _t([1, 8], "activation")))]
        own = own if shape.micro_batch and shape.tokens == 1 else []
        own += [ir.Op(DISPATCH, "opaque_leaf", send, ((rows, 8),))] if dp > 1 else []
        graph = _graph(attn, gemm, reduce, moe, *own, layers=2)
        head = HEAD | {"op": "aiter.gemm", "args": {"x": t([shape.tokens, 8])}}
        return graph | {"region": {"seq": [graph["region"], HEAD, head]}}

    def measured(fn, config, todo, llc):
        got = _switching(fn, config, todo, llc)
        for r in got:
            r |= {"routing": {"seed": 0}} if r["op"] == FUSED else {}
            real, context = ops._shape(r["shape"]).real, ops._split(r["context"])[0]
            leaf = json.loads(r["leaf"])
            r["cold_ns"] = 1e3 * _us(leaf, real, context)
            if moved := exchange(leaf):
                r |= {"exchange": moved, "kernels": ["moves"]}
            if r["shape"].startswith("decode"):  # a row's first, as `point_rows`'
                r["rows"] = [[query, query + context - 1, True]]
                # an idle rank's attention runs a kernel of its own
                if context == 1 and r["op"] == "aiter.attn":
                    r["kernels"] = ["rests"]
        return got

    spec = SimpleNamespace(num_speculative_tokens=drafts, use_dspark=lambda: False)
    parallel = SimpleNamespace(data_parallel_size=dp)
    monkeypatch.setattr(CONFIG, "capture_sizes", sizes)
    monkeypatch.setattr(CONFIG, "max_num_seqs", sizes[-1])
    monkeypatch.setattr(CONFIG, "speculative_config", spec if drafts else None)
    monkeypatch.setattr(CONFIG, "parallel_config", parallel, raising=False)
    monkeypatch.setattr(ops, "graph", graph)
    monkeypatch.setattr(ops, "_child", measured)
    records = _plan(bench, tmp_path, str(tmp_path / "pad"))

    def region(phase, tokens, seqs, output, gathered=None, draft=False, **marks):
        shape = forward.Shape(phase, tokens, seqs, gathered, **marks)
        return graph(None, None, shape)["region"]

    noted = _Noted()
    backend = OpGraphBackend(
        SPEC, region, kv="bf16", dp=dp, ep=dp, drafts=drafts, price_list=noted
    )
    # a run without `enable_tbo_decode` cuts no decode
    cut = {} if CONFIG.enable_tbo_decode else {"tbo_tokens": None}
    op_coverage(backend, [("", own | cut) for own in lines])
    return records, noted.bounds


def _priced(records, asked, rel=1e-6):
    """Each asked leaf is priced at what its stand-in takes, within `rel`."""
    held_out(params := fit(records))
    listed = PriceList(params)
    for leaf, bound, work in asked:
        got = listed.price((leaf, bound, work))
        us = _us(leaf, bound[6], bound[4])
        assert getattr(got, "seconds", got) == pytest.approx(us * 1e-6, rel=rel)


@pytest.mark.parametrize(
    "steps, query, sizes",
    [
        ({(3, 3): 4}, 1, [1, 2, 4]),
        # a rank's second micro-batch is pad rows alone
        ({(3, 1): 4}, 1, [1, 2, 4]),
        ({(2,): 4}, 1, [1, 4]),
        # a micro-batch between two rungs, then both
        ({(5, 5): 6}, 1, [1, 2, 4, 6, 8]),
        ({(6, 6): 6}, 1, [1, 2, 4, 6, 8]),
        # a step of no pad row whose drafter runs at the other's micro-batch's rung
        ({(2, 2): 2, (3, 3): 4}, 2, [1, 2, 4]),
        ({(3, 0): 4}, 1, [1, 2, 4]),
        ({(3, 0): 4}, 2, [1, 2, 4]),
        # a second micro-batch of 3 rows, between two rungs
        ({(7, 7): 8}, 1, [1, 2, 4, 8]),
        ({(7, 7): 8}, 2, [1, 2, 4, 8]),
        # a micro-batch of one row at three G, its own GEMM one leaf at one context
        ({(3, 0): 4, (5, 0): 8, (9, 0): 16}, 1, [1, 2, 4, 8, 16]),
        # a drafter's leaves at 3 rows, beside a micro-batch of as many
        ({(3, 37): None, (7, 7): 8}, 2, [1, 2, 4, 8]),
    ],
    ids=["3", "3-beside-1", "2-alone", "5", "6", "2-and-3-verify"]
    + ["3-beside-idle", "3-beside-idle-verify", "7", "7-verify", "one-row-at-3-G"]
    + ["3-beside-a-prefill-then-7-verify"],
)
def test_a_split_decode_is_measured_at_each_leaf_and_real_rows_a_run_asks(
    bench, tmp_path, monkeypatch, steps, query, sizes  # noqa: F811
):
    monkeypatch.setattr(CONFIG, "enable_tbo", True)
    monkeypatch.setattr(CONFIG, "enable_tbo_decode", True)

    records, asked = _padded(bench, tmp_path, monkeypatch, steps, query, sizes)

    gathered = [
        r for r in records if r["shape"].startswith("decode") if " G=" in r["shape"]
    ]
    assert all(r.get("micro_batch") for r in gathered) or None in steps.values()
    # each rank sends half a rung's rows, as at the rungs
    assert DISPATCH not in {r["op"] for r in gathered if r.get("micro_batch")}
    assert {leaf["op"] for leaf, *_ in asked} - {DISPATCH} == {
        "aiter.attn",
        "aiter.gemm",
        REDUCE,
        FUSED,
    }
    _priced(records, asked)


@pytest.mark.parametrize(
    "pads, step, real",
    [
        ("rung", {(1, 0): 1}, {"decode B=1 R=1"}),
        ("rung", {(3, 3): 4}, {"decode B=4 R=1", "decode B=4 R=6"}),
        ("target_bs", {(3, 3): 4}, {"decode B=4 R=1", "decode B=4 R=6"}),
        ("target_bs", {(3,): 4}, {"decode B=4 R=1", "decode B=4 R=3"}),
        ("rung", {(3, 0): 4}, {"decode B=4 R=1", "decode B=4 R=3"}),
        # beside a rank that prefills 37 tokens: G=40, every row real
        ("rung", {(3, 37): None}, set()),
        # past the ladder's top, which pads none
        ("target_bs", {(5, 5): 5, (5, 37): None}, set()),
    ],
    ids=["1-beside-idle", "rung", "target_bs", "target_bs-alone"]
    + ["beside-idle", "beside-a-prefill", "past-the-ladder"],
)
def test_a_decode_no_split_cuts_plans_its_rung_s_real_rows_alone(
    bench, tmp_path, monkeypatch, pads, step, real  # noqa: F811
):
    monkeypatch.setattr(CONFIG, "enable_tbo", True)

    records, asked = _padded(bench, tmp_path, monkeypatch, step, 1, [1, 2, 4], pads)

    assert {r["shape"] for r in records if " R=" in r["shape"]} == real
    ran = {bound[6] for leaf, bound, _ in asked if leaf["op"] == FUSED}
    held, rung = next(iter(step.items()))
    assert not real or {f"decode B={rung} R={n}" for n in ran} <= real
    _priced(records, asked)
    # an idle rank's row, of one token of context, is measured where that rank asks
    # it, and moves no point or line of a busy rank
    contexts, rests, busy = set(), set(), []
    for r in records:
        shape = ops._shape(r["shape"])
        context = ops._split(r["context"])[0]
        if context == 1:
            rests.add(shape.seqs)
            continue
        busy.append(r)
        if shape.phase == "decode":
            contexts.add(context)
    assert rests == {bound[2] for _, bound, _ in asked if bound[4] == 1}
    assert contexts <= {900, 900 * held[0] // (rung or held[0])}
    assert fit(busy)["families"].items() <= fit(records)["families"].items()


@pytest.mark.parametrize(
    "steps, drafts, shape, unread",
    [
        ({(7, 7): 8}, 0, "decode B=3", {"aiter.attn"}),
        # decodes of one token a row under a drafter, then a micro-batch as wide:
        # its experts run on every rank's rows, a count no rung's B follows
        ({(3, 37): None, (7, 7): 8}, 1, "decode B=3 V=0", {"aiter.attn", FUSED}),
    ],
    ids=["7", "3-beside-a-prefill-then-7-drafted"],
)
def test_rows_between_two_rungs_are_measured_at_the_leaves_no_rung_states_alone(
    bench, tmp_path, monkeypatch, steps, drafts, shape, unread  # noqa: F811
):
    """`fit ops` reads the GEMM of 3 rows, its 4 ends too, between its rungs' 2 and 4, an
    all-reduce over its bytes, and the attention at no other rows: its argument
    is the one at 2 rows, not the one at 4."""
    monkeypatch.setattr(CONFIG, "enable_tbo", True)
    monkeypatch.setattr(CONFIG, "enable_tbo_decode", True)

    sizes = [1, 2, 4, 8]
    records, asked = _padded(
        bench, tmp_path, monkeypatch, steps, 1, sizes, drafts=drafts
    )

    assert {r["op"] for r in records if r["shape"] == shape} == unread
    at_g = {r["op"] for r in records if r["shape"].startswith("decode B=3 G=")}
    assert at_g == {FUSED} | ({DISPATCH} if None in steps.values() else set())
    _priced(records, asked)


@pytest.mark.parametrize(
    "steps, contexts, split, marks",
    [
        ({(1, 16): 16}, {(0, 0): [100], (0, 1): [101] * 16}, False, {None}),
        ({(1, 16): 16, (16, 0): 16}, {(0, 0): [100]}, False, {None, True}),
        # a busy rank's least context, 128 over 16 rows, is the idle rank's 8
        ({(1, 16): 16, (16, 0): 16}, {(0, 0): [128]}, False, {None, True, False}),
        # the busy ranks' contexts alone show no kind to depend on context
        ({(1, 16): 16}, {(0, 0): [100], (0, 1): [101] * 16}, True, {None, True}),
    ],
    ids=["no-idle-rank", "beside-idle", "at-the-idle-rank-s-context", "split"],
)
def test_a_busy_rank_s_short_row_in_a_wide_rung_is_no_idle_rank_s(
    bench, tmp_path, monkeypatch, steps, contexts, split, marks  # noqa: F811
):
    """Padded to 16 rows, a row of 100 tokens holds a mean of 6, under the 8 it
    decodes, as an idle rank's row does."""
    monkeypatch.setattr(CONFIG, "enable_tbo", True)
    monkeypatch.setattr(CONFIG, "enable_tbo_decode", split)

    records, asked = _padded(
        bench, tmp_path, monkeypatch, steps, 8, [1, 2, 4, 8, 16], contexts=contexts
    )

    # attention at 100 and at 101 tokens is one price, their mean
    _priced(records, asked, rel=0.01)
    # a kind no busy rank's context moves takes no ladder of them
    ragged = {r["op"] for r in records if isinstance(r["context"], list)}
    assert ragged <= {"aiter.attn"}
    assert {r.get("idle") for r in records} == marks


def test_a_busy_rank_at_an_idle_rank_s_context_is_refused_below_its_own_points(
    bench, tmp_path, monkeypatch  # noqa: F811
):
    monkeypatch.setattr(CONFIG, "enable_tbo", True)
    records, asked = _padded(bench, tmp_path, monkeypatch, {(2, 0): 2}, 8, [1, 2])
    held_out(params := fit(records))
    leaf, bound, work = next(
        a for a in asked if a[0]["op"] == "aiter.attn" and a[1][4] == 8
    )

    one = (((1, 8), 1),)  # a row that decodes one token past 7 it holds
    got = PriceList(params).price((leaf, (*bound[:8], one, *bound[9:]), work))

    assert "context = 8 is outside the measured 900 to 900" in str(got)


def test_rows_between_two_rungs_are_measured_at_the_means_their_steps_hold_alone(
    bench, tmp_path, monkeypatch  # noqa: F811
):
    monkeypatch.setattr(CONFIG, "enable_tbo", True)
    monkeypatch.setattr(CONFIG, "enable_tbo_decode", True)
    held = [800] * 5 + [425] * 2  # the second micro-batch's mean: 687.5 permille

    records, asked = _padded(
        bench,
        tmp_path,
        monkeypatch,
        {(7, 7): 8},
        1,
        [1, 2, 4, 8],
        contexts={(0, 0): held, (0, 1): held},
    )

    means = defaultdict(set)
    for r in records:
        if r["op"] == "aiter.attn" and isinstance(r["context"], list):
            means[r["shape"]].add(r["context"][1])
    assert means["decode B=3"] == {656, 688} < means["decode B=4"]
    _priced(records, asked)


def test_fit_ops_reads_which_ranks_ask_a_point_in_every_plan_that_lists_it(
    bench, tmp_path, monkeypatch  # noqa: F811
):
    """Each of two plans' ranks idle or not at a point the store holds once."""
    store, _, _, run = bench
    records, _ = _padded(bench, tmp_path, monkeypatch, {(1, 0): 1}, 1, [1])
    plan = [r for r in records if "refused" not in r]
    alone = {(r["op"], str(r["context"])) for r in plan if r.get("idle")}
    assert alone and {r.get("idle") for r in plan} == {None, True}
    both = []
    for name, drop in ("idle", ()), ("old", ("idle",)):
        (d := tmp_path / name).mkdir()
        (d / "run.json").write_text(json.dumps(run))
        (d / "engine.json").write_text(json.dumps({"level": 0}))
        lines = [{k: v for k, v in r.items() if k not in drop} for r in plan]
        for to in "ops.jsonl", "plan.jsonl":
            (d / to).write_text("".join(json.dumps(x) + "\n" for x in lines))
        both.append(d)

    def marked(*dirs):
        points = op_points(store, dirs)[0]
        return {(p["op"], str(p["context"])) for p in points if p.get("idle")}

    assert marked(both[0]) == alone
    assert not marked(*both) and not marked(*both[::-1]) and not marked(both[1])


def test_coverage_reads_a_leaf_with_a_fixed_size_of_g_at_its_own_rows(
    bench, tmp_path, monkeypatch  # noqa: F811
):
    """A micro-batch of one row at a G of 8, as many as the GEMM's table has."""
    monkeypatch.setattr(CONFIG, "enable_tbo", True)
    monkeypatch.setattr(CONFIG, "enable_tbo_decode", True)
    steps, sizes = {(5, 0): 8}, [1, 2, 4, 8]
    records, _ = _padded(bench, tmp_path, monkeypatch, steps, 1, sizes)
    store, root, _, _ = bench

    report = ops.coverage(
        store, root, CONFIG, [str(tmp_path / "pad")], records, "gfx942"
    )

    assert report["share"] == 1
