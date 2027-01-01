# SPDX-License-Identifier: MIT
"""A target that replays no graph yet pads past its rows, read at that width.

`ForwardMode.decide` settles `running_bs` on every step. An eager decode every
rank of whose DP group decodes runs its model at it
(`ModelRunner._padded_decode_inputs`); a prefill that samples runs its LM head
at its scheduled requests' last tokens, as ATOM does since upstream b7b5ec3f2
(`ModelRunner.postprocess`). Each step's mode here is `decide`'s own. A step
record's line states that width, and a drafter's, and each reader of a record
reads the step there: `compass run --coverage`, the bound and cost accuracy.
"""

import json
import re
from types import SimpleNamespace

import pytest
from test_capture_ir import _ops, _record
from test_op_graph import by_name, g, listed, pt
from test_op_graph_drafter_width import DECODE, settled
from test_op_work import leaf, t
from test_work import SPEC

from atom.utils.region_graph import TokenGraph
from compass.cost.artifacts import ArtifactStore, Kind, Topology
from compass.cost.cost import CostTerm
from compass.cost.provenance import Method, Provenance, Refusal
from compass.cost.resolver import CostSource
from compass.cost.work import gemm, price
from compass.engines.atom.capture.forward import Shape
from compass.engines.atom.drive import run as drive_run
from compass.engines.atom.parity import StepRecord
from compass.engines.atom.runner import projection
from compass.engines.atom.validate import bound
from compass.pricing import BatchView, RequestShape
from compass.pricing.op.capture import population_shapes
from compass.pricing.op.op_graph import LISTED, OpGraphBackend
from compass.pricing.roofline.step_roofline import _drafter_group
from compass.tools.validate.cost import cost_accuracy

#: A rank's lookup in the whole table it holds, a draft's -1 sentinel masked.
EMBED = "aiter.replicated_embedding.default"
MOE = "aiter.fused_moe_.default"
GEMM = "aiter.gemm_a16w16.default"
ARGMAX = "aiter.ops.flydsl.topk.topk_per_row_argmax:topk_per_row_argmax"
#: The sampler at temperature 1, no row greedy, so no greedy argmax (#3839).
SAMPLE = "aiter.mixed_sample_outer_exponential.default"
MUL = "aten.mul.Tensor"
#: DeepSeek-V4-Pro's vocabulary, its LM head's rows at TP1.
VOCAB = 129280


@pytest.mark.parametrize(
    "rows,peers,eager,target",
    [
        (DECODE, [(4, 12, False)], True, ("decode", 3, 3, True, 24, 4)),
        ([(3, 3, False)] * 3, (), False, ("prefill", 9, 3, True, 4)),
        (DECODE, [(4, 12, False)], False, ("decode", 4, 4, True, 24, None)),
        (DECODE, [(1, 16, True)], False, ("decode", 3, 3, True, 25, None)),
    ],
    ids=["eager-dp-decode", "sampling-prefill", "replayed", "beside-a-prefill"],
)
def test_a_target_padded_without_a_replay_reads_its_graph_at_running_bs(
    monkeypatch, rows, peers, eager, target
):
    asked = []

    def graph(*at, draft=False, width=None):
        if not draft:
            asked.append((*at, width))
        # A target's graph at a wider batch runs wider.
        return g(4, 8, 8) if draft else g(1000 * (width or at[2]), 64, 64)

    view = settled(monkeypatch, rows, peers, eager)
    backend = OpGraphBackend(SPEC, graph, kv="bf16", dp=1 + len(peers), drafts=2)
    cost = backend.price(view)

    assert asked == [target]
    assert view.target_bs == target[-1]
    width = target[-1] or target[2]
    assert cost.target_seconds == price(gemm(1000 * width, 64, 64), SPEC)


def test_a_population_names_a_padded_target_at_its_width(tmp_path):
    prefill = {"rows": [[3, 3, False]] * 3, "produces_output": True}
    decode = {"rows": [[3, 90, True]] * 3, "moe_rows": 24}
    lines = [decode | {"target_bs": 4}, decode, prefill | {"target_bs": 4}]
    record = _record(tmp_path, lines)
    steps = tmp_path / "steps"
    (steps / "dp1.jsonl").write_bytes((steps / "dp0.jsonl").read_bytes())

    # Two ranks each padded to 4 rows of 3 gather 24, the default at W=4.
    shapes = [
        "decode B=3 W=4",
        "decode B=3",
        "decode B=3 G=24",
        "decode B=3",
        "prefill T=9 B=3 W=4",
    ]
    assert list(map(str, population_shapes([record]))) == shapes * 2


def test_a_capture_runs_a_padded_target_at_its_width_and_samples_its_rows(tmp_path):
    from test_capture_v4_pro import DPA_TP8, trace

    # DeepSeek-V4-Pro, DPA DP8: rank 0 decodes 3 rows eagerly beside peers at
    # 4, and prefills three prompts of 64 tokens on a ladder that holds 4.
    (tmp_path / "record").mkdir()
    decode = {"rows": [[1, 90, True]] * 3, "moe_rows": 32, "target_bs": 4}
    prefill = {"rows": [[64, 64, False]] * 3, "produces_output": True}
    record = _record(tmp_path / "record", [decode, prefill | {"target_bs": 4}])
    for r in range(1, 8):
        idle = {"step": 0, "is_dummy_run": True}
        (tmp_path / "record" / "steps" / f"dp{r}.jsonl").write_text(json.dumps(idle))
    (tmp_path / "trace").mkdir()
    done = trace(tmp_path / "trace", f"--population {record}{DPA_TP8}")

    tokens = re.findall(r"^published .* as (\w+)$", done.stdout, re.MULTILINE)
    store = ArtifactStore(str(tmp_path / "trace" / "store"))
    rank = Topology().ranks()[0]
    graphs = {}
    for token in tokens:
        graph = store.read(store.key_from_token(Kind.OP_GRAPH, token))
        graph = json.loads(graph.read_member("graph", rank, "json"))
        graphs[graph["shape"]] = _ops(graph["region"])
    # Each target alone, and a wide prefill only as the step that samples.
    assert set(graphs) == {"decode B=3 W=4", "prefill T=192 B=3 W=4"}, done.stderr

    def rows(shape, op, arg):
        return [o["args"][arg]["shape"][0] for o in graphs[shape] if o["op"] == op]

    # The decode's model takes 4 rows, its MoE 4 from each of 8 ranks.
    assert rows("decode B=3 W=4", EMBED, "x") == [4]
    assert set(rows("decode B=3 W=4", MOE, "hidden_states")) == {32}
    # The prefill's model takes its 192 tokens, its LM head its 3 requests'
    # last tokens.
    assert rows("prefill T=192 B=3 W=4", EMBED, "x") == [192]
    head = [
        o["args"]["A"]["shape"][0]
        for o in graphs["prefill T=192 B=3 W=4"]
        if o["op"] == GEMM and o["args"]["B"]["shape"][0] == VOCAB
    ]
    assert head == [3]
    # Each samples its 3 rows.
    for shape in graphs:
        assert rows(shape, SAMPLE, "input") == [3]


def test_a_capture_keeps_an_eager_decode_s_drafter_only_from_its_own_shape(tmp_path):
    from test_capture_v4_pro import trace

    # DeepSeek-V4-Pro under MTP2 at DPA DP2: rank 0 decodes 3 rows eagerly,
    # padded to 4, and its drafter's later passes run at 4.
    (tmp_path / "record").mkdir()
    line = {"rows": [[3, 90, True]] * 3, "moe_rows": 24, "draft_moe_rows": 8}
    record = _record(tmp_path / "record", [line | {"target_bs": 4, "draft_bs": 4}])
    idle = json.dumps({"step": 0, "is_dummy_run": True})
    (tmp_path / "record" / "steps" / "dp1.jsonl").write_text(idle + "\n")
    (tmp_path / "trace").mkdir()
    argv = "--population {} --tp 2 -- --kv_cache_dtype fp8 --enable-dp-attention "
    argv += "--method mtp --num-speculative-tokens 2"
    done = trace(tmp_path / "trace", argv.format(record))

    tokens = re.findall(r"^published .* as (\w+)$", done.stdout, re.MULTILINE)
    assert tokens, done.stderr[-4000:]
    store = ArtifactStore(str(tmp_path / "trace" / "store"))
    rank, graphs = Topology().ranks()[0], set()
    for token in tokens:
        entry = store.read(store.key_from_token(Kind.OP_GRAPH, token))
        graph = json.loads(entry.read_member("graph", rank, "json"))
        graphs.add((graph["structure"].endswith(" draft"), graph["shape"]))
    # The target at its width; its drafter only at its rows on the batch of 4,
    # where the run reads it.
    assert graphs == {(False, "decode B=3 W=4"), (True, "decode T=3 B=4 G=8")}


def argmax(rows):
    """A sampler leaf over `rows` rows of a vocabulary of 64."""
    return leaf(ARGMAX, (), scores=t([rows, 64]), indices=t([rows, 1]))


class Asked(CostSource):
    """A price list that notes each leaf's op, leading rows and T and B, and
    declines."""

    name = LISTED

    def __init__(self):
        self.asked = []

    def price(self, request):
        op, bound, _ = request
        tokens, seqs = bound[1], bound[2]
        rows = [*next(iter(op["args"].values()))["shape"], None][0]
        self.asked.append((op["op"], rows, tokens, seqs))
        return self.refuse("asked")


def mixed(rows, width=4):
    """A mul of `rows` rows broadcast across `width`."""
    return leaf(MUL, [[width, rows, 64]], self=t([rows, 64]), other=t([width, 1, 64]))


@pytest.mark.parametrize(
    "rows,options,graph,asked",
    [
        (
            [(1, 90, True)] * 3,
            {},
            [g(4, 3, 64), argmax(3)],
            [(GEMM, 4, 4, 4), (ARGMAX, 3, 3, 3)],
        ),
        # Its drafter's at its rows, whatever its leaves lead with.
        (
            DECODE,
            {"drafts": 2},
            [g(12, 64, 64), argmax(6), argmax(9)],
            [(GEMM, 12, 4, 4), (ARGMAX, 6, 3, 3), (ARGMAX, 9, 3, 3)]
            + [(GEMM, 12, 3, 3), (ARGMAX, 6, 3, 3), (ARGMAX, 9, 3, 3)],
        ),
        # At DP2: its model at the width's tokens, an MoE over the width's gathered.
        (
            DECODE,
            {"drafts": 2, "dp": 2},
            [g(12, 64, 64), g(24, 32, 64), mixed(9, 12), argmax(9)],
            [(GEMM, 12, 4, 4), (GEMM, 24, 4, 4), (MUL, 9, 3, 3), (ARGMAX, 9, 3, 3)]
            + [(GEMM, 12, 3, 3), (GEMM, 24, 3, 3), (MUL, 9, 3, 3), (ARGMAX, 9, 3, 3)],
        ),
        # Its model at its rows, an MoE GEMM over 24 gathered rows among it.
        (
            [(3, 3, False)] * 3,
            {},
            [g(9, 64, 64), g(24, 32, 64), g(4, 128, 64), mixed(3), mixed(9), argmax(3)],
            [(GEMM, 9, 9, 3), (GEMM, 24, 9, 3), (GEMM, 4, 9, 4)]
            + [(MUL, 3, 9, 3), (MUL, 9, 9, 3), (ARGMAX, 3, 9, 3)],
        ),
        # Leaves that lead with no count of its rows or its width, at its rows.
        (
            [(1, 90, True)] * 3,
            {},
            [leaf(MUL, [s], self=t(s), other=t(s)) for s in ([1, 3, 64], [64, 4], [])],
            [(MUL, 1, 3, 3), (MUL, 64, 3, 3), (MUL, None, 3, 3)],
        ),
        # Leaves over its rows and its width, at its rows.
        (
            [(1, 90, True)] * 3,
            {},
            [
                mixed(3),
                leaf(
                    MUL,
                    [[3, 4, 64]],
                    self=t([3, 1, 64], role="weight"),
                    other=t([4, 64]),
                ),
                leaf(MUL, [[4, 3]], self=t([4, 3]), other=t([3], role="metadata")),
            ],
            [(MUL, 3, 3, 3), (MUL, 3, 3, 3), (MUL, 4, 3, 3)],
        ),
        # Unpadded, at its rows.
        ([(1, 90, True)] * 3, {"padded": False}, [g(4, 64, 64)], [(GEMM, 4, 3, 3)]),
    ],
    ids=[
        "eager-decode",
        "eager-mtp-decode",
        "mtp-dp2",
        "sampling-prefill",
        "unrecognised",
        "mixed",
        "real-rows",
    ],
)
def test_a_padded_target_asks_its_price_list_at_the_rows_each_leaf_ran(
    rows, options, graph, asked
):
    step = BatchView(
        tuple(RequestShape(*row) for row in rows), produces_output=True, target_bs=4
    )
    listing = Asked()
    backend = OpGraphBackend(
        SPEC,
        lambda *_, **__: {"seq": graph},
        kv="bf16",
        price_list=listing,
        **options,
    )
    backend.price(step)

    assert listing.asked == asked


# Each leaf measured on the graphs at rungs 3 and 4, where it runs the rung's
# rows; flat in context.
RUNGS = listed(
    *[
        pt(op, f"decode B={b}", ns, c)
        for b, ns, sampled in ((3, 5e3, 1e3), (4, 7e3, 2e3))
        for op, ns in ((g(b, 64, 64), ns), (argmax(b), sampled))
        for c in (100, 1000)
    ]
)


@pytest.mark.parametrize("dp,moe_rows", [(1, None), (2, 8)], ids=["one-rank", "dp2"])
def test_a_padded_decode_prices_its_model_at_its_width_and_its_sampler_at_its_rows(
    dp, moe_rows
):
    # Rank 0 decodes 3 rows eagerly, padded to 4; at DP2 its MoE gathers 4 from
    # each rank, the default at its width.
    step = BatchView(
        (RequestShape(1, 90, True),) * 3, moe_routed_rows=moe_rows, target_bs=4
    )
    graph = {"seq": [g(4, 64, 64), argmax(3)]}
    backend = OpGraphBackend(
        SPEC, lambda *_, **__: graph, kv="bf16", dp=dp, price_list=RUNGS
    )
    cost = backend.price(step)

    assert not cost.refusals
    assert by_name(cost) == {
        f"op.{GEMM}.price_list": pytest.approx(7e-6),
        f"op.{ARGMAX}.price_list": pytest.approx(1e-6),
    }


@pytest.mark.parametrize(
    "rows,priced,method",
    [
        ([(1, 4000, True)] * 2, 40e-6, Method.MEASURED),
        ([(1, 4000, True), (1, 1000, True)], 25e-6, Method.MEASURED),
        ([(1, 4000, True), (1, 2500, True)], 32.5e-6, Method.ESTIMATED),
        ([(1, 4000, True)], 20e-6, Method.MEASURED),  # a pad row holds none
    ],
    ids=["alike", "its-mean-measured", "between-two-means", "padded"],
)
def test_a_decode_step_prices_at_its_rows_mean_as_well_as_their_max(
    rows, priced, method
):
    # A decode leaf at B = 2 over context, on rows alike and on rows whose mean
    # is 625 or 500 permille of their max: ragged rows cost less, linearly in
    # the mean.
    ragged = listed(
        *[
            pt(g(2, 64, 64), "decode B=2", ns, c if m == 1000 else [c, m])
            for c, at in ((1000, (5e3, 6.25e3, 10e3)), (4000, (20e3, 25e3, 40e3)))
            for m, ns in zip((500, 625, 1000), at)
        ]
    )
    step = BatchView(tuple(RequestShape(*row) for row in rows), graph_rows=2)
    graph = g(2, 64, 64)
    backend = OpGraphBackend(SPEC, lambda *_: graph, kv="bf16", price_list=ragged)
    cost = backend.price(step)

    assert by_name(cost) == {f"op.{GEMM}.price_list": pytest.approx(priced)}
    assert cost.terms[0].provenance.method is method


def test_a_padded_decode_reads_its_rows_mean_over_the_width_it_ran_at():
    # Two rows of 4000 and 1000 tokens, padded to four: the GEMM leads with
    # the width, so it reads the rows' 5000 tokens over four rows, 312.5
    # permille of the max, not 625 over two.
    lines = listed(
        *[
            pt(g(4, 64, 64), "decode B=4", ns * c / 4000, c if m == 1000 else [c, m])
            for c in (1000, 4000)
            for m, ns in ((250, 10e3), (625, 25e3), (1000, 40e3))
        ]
    )
    step = BatchView(
        (RequestShape(1, 4000, True), RequestShape(1, 1000, True)), target_bs=4
    )
    graph = g(4, 64, 64)
    backend = OpGraphBackend(SPEC, lambda *_, **__: graph, kv="bf16", price_list=lines)

    assert by_name(backend.price(step)) == {
        f"op.{GEMM}.price_list": pytest.approx(12.5e-6)
    }


def test_a_mean_line_the_fit_declined_refuses_the_steps_bracketed_by_it():
    # Means 500, 625 and 1000 at contexts 1000 and 4000, and 1000 at 2000 too;
    # at 4000 its neighbours' line prices the 625 point 16.7% low, so the fit
    # declines that mean line. A step at 2000 interpolates between the lines'
    # 1000 and 4000 points, so it is bracketed by the declined line.
    lines = listed(
        *[
            pt(g(2, 64, 64), "decode B=2", ns, c if m == 1000 else [c, m])
            for c, at in (
                (1000, ((500, 500), (625, 625), (1000, 1000))),
                (2000, ((1000, 2000),)),
                (4000, ((500, 2000), (625, 3000), (1000, 4000))),
            )
            for m, ns in at
        ]
    )
    step = BatchView(
        (RequestShape(1, 2000, True), RequestShape(1, 240, True)), graph_rows=2
    )
    graph = g(2, 64, 64)
    backend = OpGraphBackend(SPEC, lambda *_, **__: graph, kv="bf16", price_list=lines)

    assert backend.price(step).refusals == (
        Refusal(
            LISTED,
            f"{GEMM}: the fit declined mean at B = 2 at context = 4000: mean = 625 "
            "reads -16.7% off its neighbours",
        ),
    )


FOUR = (RequestShape(3, 90, True),) * 4


def _view(requests=None, draft_bs=4, **fields):
    """A drafted step over `requests`, `DECODE`'s rows by default, its later
    passes at `draft_bs` rows."""
    requests = requests or tuple(RequestShape(*row) for row in DECODE)
    return BatchView(requests, draft_bs=draft_bs, **fields)


class AskedG(Asked):
    """`Asked`, with each leaf's G too."""

    def price(self, request):
        got = super().price(request)
        self.asked[-1] += (request[1][3],)
        return got


@pytest.mark.parametrize(
    "options,step,graph,asked",
    [
        # V4-Pro MTP2 at DP2 beside a peer's 4 rows: its first pass's MoE gathers
        # 9 + 12, every rank's later passes 4 rows each.
        (
            {"dp": 2},
            _view(moe_routed_rows=24, target_bs=4, draft_moe_routed_rows=21),
            [g(9, 64, 64), g(21, 32, 64), argmax(3), g(4, 64, 64), g(8, 32, 64)],
            [(GEMM, 9, 3, 3, 21), (GEMM, 21, 3, 3, 21), (ARGMAX, 3, 3, 3, 21)]
            + [(GEMM, 4, 4, 4, 8), (GEMM, 8, 4, 4, 8)],
        ),
        # At DP2 over 4 rows beside a peer's 6: its later passes' MoE gathers 12,
        # a first-pass count too, asked at the rows and the smaller G.
        (
            {"dp": 2},
            _view(FOUR, draft_moe_routed_rows=30, draft_bs=6),
            [g(12, 64, 64), g(30, 32, 64), g(6, 64, 64), g(12, 32, 64)],
            [(GEMM, 12, 4, 4, 12), (GEMM, 30, 4, 4, 30), (GEMM, 6, 6, 6, 12)]
            + [(GEMM, 12, 4, 4, 12)],
        ),
        # At DP2 over 4 rows, its `draft_bs`: a later pass's 4 at its G.
        (
            {"dp": 2},
            _view(FOUR, draft_moe_routed_rows=24),
            [g(12, 64, 64), g(24, 32, 64), g(4, 64, 64), g(8, 32, 64)],
            [(GEMM, 12, 4, 4, None), (GEMM, 24, 4, 4, None), (GEMM, 4, 4, 4, 8)]
            + [(GEMM, 8, 4, 4, 8)],
        ),
        # At DP8 beside peers' 5 and 1 rows: a count of both sides at
        # `draft_moe_routed_rows`, below every rank's `draft_bs`.
        (
            {"dp": 8},
            _view(draft_moe_routed_rows=42, draft_bs=6),
            [g(6, 64, 64), g(48, 32, 64)],
            [(GEMM, 6, 3, 3, 42), (GEMM, 48, 6, 6, 48)],
        ),
        # At DP2 over 2 rows beside a peer's 6: a count of both sides at the
        # rows' default G.
        (
            {"dp": 2},
            _view(FOUR[:2], draft_moe_routed_rows=24, draft_bs=6),
            [g(6, 64, 64)],
            [(GEMM, 6, 2, 2, None)],
        ),
        # At DP4: its first pass gathers its default, its later passes 16; a
        # leaf over twice the width is no later pass's.
        (
            {"dp": 4},
            _view(moe_routed_rows=48, draft_moe_routed_rows=36),
            [g(9, 64, 64), g(36, 32, 64), g(4, 64, 64), g(16, 32, 64), g(8, 64, 64)],
            [(GEMM, 9, 3, 3, None), (GEMM, 36, 3, 3, None), (GEMM, 4, 4, 4, 16)]
            + [(GEMM, 16, 4, 4, 16), (GEMM, 8, 3, 3, None)],
        ),
        # Replayed at rung 4: its first pass at its rows.
        (
            {},
            _view(graph_rows=4),
            [g(9, 64, 64), g(4, 64, 64)],
            [(GEMM, 9, 3, 3, None), (GEMM, 4, 4, 4, None)],
        ),
    ],
    ids=[
        "mtp-dp2",
        "both",
        "draft-bs-rows",
        "both-low-g",
        "both-default-g",
        "dp4",
        "replayed",
    ],
)
def test_a_drafter_asks_its_price_list_at_the_rows_and_g_each_pass_ran(
    options, step, graph, asked
):
    listing = AskedG()
    graphs = {False: {"seq": []}, True: {"seq": graph}}
    backend = OpGraphBackend(
        SPEC,
        lambda *_, draft=False, **__: graphs[draft],
        kv="bf16",
        drafts=2,
        price_list=listing,
        **options,
    )
    backend.price(step)

    assert listing.asked == asked


# The drafter's later-pass GEMM measured at B=3 and 4, its MoE gathering 8.
GATHERED = listed(
    *[
        pt(g(b, 64, 64), f"decode B={b} G=8", ns, c)
        for b, ns in ((3, 5e3), (4, 7e3))
        for c in (100, 1000)
    ]
)


@pytest.mark.parametrize(
    "dp,step,params",
    [
        (1, _view(), RUNGS),
        (2, _view(moe_routed_rows=24, draft_moe_routed_rows=21), GATHERED),
    ],
    ids=["one-rank", "dp2"],
)
def test_a_drafter_prices_its_later_passes_at_draft_bs(dp, step, params):
    # MTP2 over 3 rows; its later passes run 4.
    graphs = {False: {"seq": []}, True: {"seq": [g(4, 64, 64)]}}
    backend = OpGraphBackend(
        SPEC,
        lambda *_, draft=False, **__: graphs[draft],
        kv="bf16",
        dp=dp,
        drafts=2,
        price_list=params,
    )
    cost = backend.price(step)

    assert not cost.refusals
    assert by_name(cost) == {f"draft op.{GEMM}.price_list": pytest.approx(7e-6)}


@pytest.mark.parametrize(
    "peers,step,width",
    [
        # Every rank decoding: the wider of 3 and 4 rows.
        ([(4, 12, False)], False, 4),
        # Beside a prefilling peer: the widest of 3, 2 and 1.
        ([(2, 40, True), (1, 3, False)], False, 3),
        # Beside a wider prefilling peer: its 5.
        ([(5, 40, True)], False, 5),
        ([(4, 12, False)], True, 4),
        ((), False, 3),
    ],
    ids=[
        "dp2",
        "beside-a-prefill",
        "beside-a-wider-prefill",
        "draft-graph",
        "one-rank",
    ],
)
def test_an_eager_drafter_s_later_passes_run_at_the_group_s_running_bs(
    monkeypatch, peers, step, width
):
    # `EagleProposer._propose` pads every later pass to `running_bs`, a draft
    # graph or none, and states that height for every rank.
    view = settled(monkeypatch, DECODE, peers, eager=True, step=step)

    assert (view.draft_bs, view.draft_rows) == (width, None)


@pytest.mark.parametrize(
    "rows,peer,drafts,width",
    [
        # Three rows verifying one draft beside a peer's three: no later pass.
        ([(2, 90, True)] * 3, (3, 6, False), 1, None),
        # MTP2 beside a peer's four: its later passes run 4 rows on each rank.
        (DECODE, (4, 12, False), 2, 4),
    ],
    ids=["mtp1", "mtp2"],
)
def test_an_eager_dp_drafter_pads_later_passes_only_when_it_has_later_passes(
    monkeypatch, rows, peer, drafts, width
):
    view = settled(monkeypatch, rows, [peer], eager=True, step=False, drafts=drafts)

    assert (view.draft_bs, view.draft_rows) == (width, None)


def test_an_eager_dp_drafter_asks_its_later_passes_at_the_group_s_running_bs(
    monkeypatch,
):
    # V4-Pro MTP2 at DP2 with no draft graph, 3 rows beside a peer's 4: its
    # first pass's MoE gathers 9 + 12; its later passes run 4 rows on each
    # rank, gathering 8, as a drafter's that replays a draft graph do.
    view = settled(monkeypatch, DECODE, [(4, 12, False)], eager=True, step=False)
    drafted = [g(9, 64, 64), g(21, 32, 64), argmax(3), g(4, 64, 64), g(8, 32, 64)]
    graphs = {False: {"seq": [g(4, 64, 64)]}, True: {"seq": drafted}}
    listing = AskedG()
    backend = OpGraphBackend(
        SPEC,
        lambda *_, draft=False, **__: graphs[draft],
        kv="bf16",
        dp=2,
        drafts=2,
        price_list=listing,
    )
    backend.price(view)

    assert listing.asked == [
        (GEMM, 4, 4, 4, None),
        (GEMM, 9, 3, 3, 21),
        (GEMM, 21, 3, 3, 21),
        (ARGMAX, 3, 3, 3, 21),
        (GEMM, 4, 4, 4, 8),
        (GEMM, 8, 4, 4, 8),
    ]


def test_an_eager_dp_mtp1_drafter_asks_its_one_pass_at_its_own_g(monkeypatch):
    # MTP1 at DP2 with no draft graph, 3 rows beside a peer's 3: its one pass's
    # MoE gathers 6 + 6, its default; it has no later pass at `draft_rows`.
    rows = [(2, 90, True)] * 3
    view = settled(monkeypatch, rows, [(3, 6, False)], eager=True, step=False, drafts=1)
    drafted = [g(6, 64, 64), g(12, 32, 64), argmax(3), g(3, 64, 64)]
    graphs = {False: {"seq": []}, True: {"seq": drafted}}
    listing = AskedG()
    backend = OpGraphBackend(
        SPEC,
        lambda *_, draft=False, **__: graphs[draft],
        kv="bf16",
        dp=2,
        drafts=1,
        price_list=listing,
    )
    backend.price(view)

    assert listing.asked == [
        (GEMM, 6, 3, 3, None),
        (GEMM, 12, 3, 3, None),
        (ARGMAX, 3, 3, 3, None),
        (GEMM, 3, 3, 3, None),
    ]


#: A DP rank's step-record lines whose target ran past its rows without a graph
#: replay (`target_bs`): an eager decode of 3 rows padded to a peer's 4, and a
#: prefill whose LM head samples at a peer's 2 rows; and under MTP2 two eager
#: decodes so padded, each drafter's first pass gathering 9 + 12 tokens
#: (`draft_moe_rows`) and its later passes run at 4 (`draft_bs`), then two whose
#: rows run at a longer verify, 12 rows (`decode_tokens`): one of their own, a peer's.
#: A record's second line ties its host and device clocks, which cost accuracy reads.
PADDED = [
    {"rows": [[1, 90, True]] * 3, "moe_rows": 8, "target_bs": 4},
    {"rows": [[64, 64, False]], "moe_rows": 100, "target_bs": 2},
]
DRAFTED = [
    {"rows": [[3, context, True]] * 3, "moe_rows": 24, "target_bs": 4}
    | {"draft_moe_rows": 21, "draft_bs": 4}
    for context in (90, 93)
]
DRAFTED += [
    DRAFTED[0] | {"rows": [[q, 90, True] for q in rows], "decode_tokens": 12}
    for rows in ([3, 3, 2], [2, 2, 2])
]
LINES = pytest.mark.parametrize(
    "drafts,lines", [(0, PADDED), (2, DRAFTED)], ids=["target", "mtp2"]
)
#: Each line's device busy time: twice its target's price, one leaf at 1 us.
BUSY_NS = 2000


class Priced(CostSource):
    """A price list that prices every leaf at a microsecond."""

    name = LISTED

    def price(self, request):
        return CostTerm(f"op.{request[0]['op']}", 1e-6, Provenance(Method.MEASURED))


def padded_record(path, lines):
    """A record of two DP ranks that ran `lines` alike, stamped as a real run's."""
    (path / "steps").mkdir()
    (path / "run.json").write_text("{}")
    for rank in (0, 1):
        stamped = [
            {"step": n, "dp_rank": rank, "is_dummy_run": False, "rung": None}
            | {"produces_output": True, "named": [], "d_busy_ns": BUSY_NS}
            | {"batch": [[i, q, c] for i, (q, c, _) in enumerate(line["rows"])]}
            | {"t_enter_ns": at, "t_launch_ns": [at, at], "t_recv_ns": [at, at]}
            | {"t_exit_ns": at, **line}
            for n, line in enumerate(lines)
            for at in [n * BUSY_NS]
        ]
        text = "".join(json.dumps(s) + "\n" for s in stamped)
        (path / "steps" / f"dp{rank}.jsonl").write_text(text)
    return path


def traced(record, drafts):
    """An op graph at DP2 under a drafter of `drafts`, over the graphs `trace ops
    --population` traces from `record`, one GEMM each, every leaf priced."""
    shapes = set(population_shapes([str(record)], run_drafts=drafts))

    def graph(phase, tokens, seqs, output=True, gathered=None, draft=False, width=None):
        if Shape(phase, tokens, seqs, gathered, width).at(2, drafts) in shapes:
            return {"seq": [g(tokens, 64, 64)]}

    return OpGraphBackend(
        SPEC, graph, kv="bf16", dp=2, drafts=drafts, price_list=Priced()
    )


@LINES
def test_the_coverage_check_reads_a_line_where_its_target_and_drafter_ran(
    tmp_path, drafts, lines
):
    record = padded_record(tmp_path, lines)
    steps = (record / "steps" / "dp0.jsonl").read_text().splitlines()

    report = drive_run.op_coverage(
        traced(record, drafts), [(str(n), json.loads(s)) for n, s in enumerate(steps)]
    )

    assert report["left out, by leaf kind"] == {}
    assert report["covered"] == len(lines)


@LINES
def test_the_bound_prices_a_line_where_its_target_and_drafter_ran(
    tmp_path, drafts, lines
):
    record = padded_record(tmp_path, lines)

    r = bound.gate([record], {"op": traced(record, drafts)})["op"]

    # Each rank's line is a step of its own.
    assert (r["refused"], r["steps"]) == ({}, 2 * len(lines))


@LINES
def test_cost_accuracy_prices_a_line_where_its_target_and_drafter_ran(
    tmp_path, drafts, lines
):
    record = padded_record(tmp_path, lines)

    report = cost_accuracy(record / "steps", traced(record, drafts))

    # A step is its ranks' lines joined. A prefill's label is a trace run's busy
    # time, which this record holds none of, so each rank's prefill line is cut.
    prefills = sum(not any(r[2] for r in line["rows"]) for line in lines)
    assert report["refused"] == {}
    assert report["cut"]["untraced"] == 2 * prefills
    assert sum(k["steps"] for k in report["graded"].values()) == len(lines) - prefills


#: Under MTP1, a one-row prefill that samples, its LM head padded to a peer's 2
#: rows (`target_bs`); its drafter's one pass runs at its row, no `draft_bs`.
SAMPLING = {"rows": [[64, 64, False]], "produces_output": True, "target_bs": 2}


@pytest.mark.parametrize(
    "dp,gathered,shapes",
    [
        (1, {}, ["prefill T=64 B=1 W=2", "prefill T=64 B=1"]),
        # At DP2 its drafter's first pass gathers its target's 100 rows.
        (
            2,
            {"moe_rows": 100, "draft_moe_rows": 100},
            ["prefill T=64 B=1 W=2 G=100", "prefill T=64 B=1 G=100"],
        ),
        # A block drafter's line states neither `draft_moe_rows` nor `draft_bs`:
        # its drafter is listed at its target's G, where `OpGraphBackend` reads it.
        (
            2,
            {"moe_rows": 100},
            ["prefill T=64 B=1 W=2 G=100", "prefill T=64 B=1 G=100"],
        ),
    ],
    ids=["one-rank", "dp2", "dp2-block-drafter"],
)
def test_a_population_names_a_padded_sampling_prefill_s_drafter_at_its_rows(
    tmp_path, dp, gathered, shapes
):
    record = _record(tmp_path, [SAMPLING | gathered])
    steps = tmp_path / "steps"
    for rank in range(1, dp):
        (steps / f"dp{rank}.jsonl").write_bytes((steps / "dp0.jsonl").read_bytes())

    listed = population_shapes([record], run_drafts=1)

    assert list(map(str, listed)) == shapes * dp


def test_the_coverage_check_reads_a_padded_sampling_prefill_s_drafter_as_listed(
    tmp_path,
):
    line = SAMPLING | {"moe_rows": 100, "draft_moe_rows": 100}
    record = padded_record(tmp_path, [line])
    shapes = set(population_shapes([str(record)], run_drafts=1))

    # `trace ops` publishes a target's graph and its drafter's at each shape.
    def graph(phase, tokens, seqs, output=True, gathered=None, draft=False, width=None):
        if Shape(phase, tokens, seqs, gathered, width).at(2) in shapes:
            return {"seq": [g(tokens, 64, 64)]}

    backend = OpGraphBackend(
        SPEC, graph, kv="bf16", dp=2, drafts=1, price_list=Priced()
    )
    stamped = json.loads((record / "steps" / "dp0.jsonl").read_text())
    report = drive_run.op_coverage(backend, [("0", stamped)])

    assert report["left out, by leaf kind"] == {}
    assert report["covered"] == 1


def coverage(record, backend):
    """`compass run --coverage`'s check of `record`'s first rank's lines."""
    lines = (record / "steps" / "dp0.jsonl").read_text().splitlines()
    named = [(str(n), json.loads(s)) for n, s in enumerate(lines)]
    drive_run.op_coverage(backend, named)


#: Each reader of a record directory, pricing its steps with a backend.
READERS = {
    "coverage": coverage,
    "bound": lambda record, backend: bound.gate([record], {"op": backend}),
    "cost": lambda record, backend: cost_accuracy(record / "steps", backend),
}


def recorded(monkeypatch, path, view, rows):
    """The line the step recorder writes of a batch of `rows` priced from `view`."""
    monkeypatch.setattr(projection, "forward_mode", lambda *_: None)
    monkeypatch.setattr(projection, "batch_view", lambda *_: view)
    queries, contexts, _ = zip(*rows)
    batch = SimpleNamespace(
        is_dummy_run=False,
        total_seqs_num=len(rows),
        req_ids=list(range(len(rows))),
        num_scheduled_tokens=queries,
        context_lens=contexts,
        is_final_chunk=None,  # a decode instance's batch: no prompt to digest
        external_request_ids=[None] * len(rows),
        produces_output=lambda: True,
        final_prefill_requests=lambda: 0,
    )
    StepRecord(path, 0).add(batch, None)
    line = json.loads((path / "dp0.jsonl").read_text())
    del line["step"], line["dp_rank"]
    return line


@pytest.mark.parametrize("reader", READERS)
def test_a_reader_asks_a_recorded_eager_dp_drafter_what_a_simulated_run_asks(
    monkeypatch, tmp_path, reader
):
    # MTP2 at DP2 with no draft graph, 3 rows beside a peer's 4: its later
    # passes run 4 rows on each rank, gathering 8. Its line is the one the step
    # recorder writes of its batch, run alike on two ranks.
    view = settled(monkeypatch, DECODE, [(4, 12, False)], eager=True, step=False)
    line = recorded(monkeypatch, tmp_path / "recorded", view, DECODE)
    record = padded_record(tmp_path, [line] * 2)
    drafted = [g(9, 64, 64), g(21, 32, 64), argmax(3), g(4, 64, 64), g(8, 32, 64)]
    graphs = {False: {"seq": [g(4, 64, 64)]}, True: {"seq": drafted}}

    def asked(read):
        listing = AskedG()
        read(
            OpGraphBackend(
                SPEC,
                lambda *_, draft=False, **__: graphs[draft],
                kv="bf16",
                dp=2,
                drafts=2,
                price_list=listing,
            )
        )
        return set(listing.asked)

    simulated = asked(lambda backend: backend.price(view))
    assert asked(lambda backend: READERS[reader](record, backend)) == simulated


#: The token graphs DSpark's capture records of `LADDER` at a query of 6.
GRAPHS = (6, 12, 24, 48)
SIX, FIVE, TWO = ((q, 90, True) for q in (6, 5, 2))


@pytest.mark.parametrize(
    "rows,peers,graphs,eager,ran",
    [
        # One flat run of 10 rows, on the token graph that holds it or at its size.
        ([SIX, TWO, TWO], (), GRAPHS, False, 12),
        ([SIX, TWO, TWO], (), GRAPHS, True, 12),
        ([SIX, FIVE], (), GRAPHS, False, 12),
        ([SIX, FIVE], (), (), True, 12),  # two requests of 6
        ([FIVE], [(1, 6, False)], (), True, 6),  # a peer's
        ([FIVE], [(3, 18, False)], GRAPHS, False, 24),
        ([], [(3, 10, False)], GRAPHS, False, 12),  # an idle rank's, all pads
        # Six a request of a batch of 4, as the view's other fields say.
        ([SIX] * 3, (), GRAPHS, False, None),
        ([SIX] * 3, (), (), True, None),
        ([SIX, FIVE], [(1, 60, True)], (), True, None),  # its own 11
    ],
)
def test_a_decode_atom_pads_past_its_requests_queries_states_its_rows(
    monkeypatch, tmp_path, rows, peers, graphs, eager, ran
):
    sizes = {"decode": graphs}
    monkeypatch.setattr(TokenGraph, "captured_sizes", lambda p=None: sizes.get(p, ()))
    view = settled(monkeypatch, rows, peers, eager, drafts=5, q=6)
    assert view.decode_tokens == ran
    if rows:
        line = recorded(monkeypatch, tmp_path / "recorded", view, rows)
        assert line.get("decode_tokens") == ran
        record = padded_record(tmp_path, [line] * 2)
        assert {v.decode_tokens for _, v, _ in bound.steps(record)} == {ran}


@pytest.mark.parametrize(
    "rows,peers,q,blocks",
    [
        ([SIX], [(1, 5, False)] * 7, 6, 8),
        ([FIVE], [(1, 6, False)] + [(1, 5, False)] * 6, 6, 8),
        ([TWO] * 3, [(3, 6, False)] * 7, 2, 24),  # one length, so all of them
        ([SIX] * 2, [(0, 0, False)] * 7, 6, 2),  # idle peers draft nothing
        # A verify of 2 on each of 8 requests beside seven ranks of 22 tokens, which
        # may be four verifies, though a 6 and eight of 2 are nine.
        ([TWO] * 8, [(9, 22, False)] * 7, 6, 8 + 7 * 4),
        ([SIX] + [TWO] * 8, [(8, 16, False)] + [(9, 22, False)] * 6, 6, 9 + 3 + 6 * 4),
        ([SIX], [(1, 60, True)] * 7, 6, None),
    ],
)
def test_a_group_drafts_at_least_each_ranks_tokens_over_its_longest_query(
    monkeypatch, tmp_path, rows, peers, q, blocks
):
    view = settled(monkeypatch, rows, peers, True, drafts=5, q=q)
    line = recorded(monkeypatch, tmp_path / "recorded", view, rows)
    record = padded_record(tmp_path, [line] * 2)
    assert {v.draft_blocks for _, v, _ in bound.steps(record)} == {blocks}
    routed = _drafter_group(view, view.requests, 8, 5).moe_tokens
    assert routed == (blocks and 5 * blocks)
