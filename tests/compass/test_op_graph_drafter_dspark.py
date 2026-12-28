# SPDX-License-Identifier: MIT
"""DeepSeek-V4.1-Flash's DSpark5 drafter under `compass trace ops` with no
device, one rank of TP4 EP4 (of DP4 for a middle chunk and a decode under
DP), priced by the op-level backend a run builds.

A block drafter runs its draft-KV pass between its target's forward and its
sampling, before `forward_done_event`: a step that samples is three graphs,
the target's, the pass's and the drafter's propose, and the pass prices among
the target's terms, the propose as draft terms. A middle chunk is cut where
the pass starts, so the pass is its drafter's. A DP rank's drafter samples
its block off its shard of the vocabulary wherever ATOM shards the draft's
head, and over the whole vocabulary where it does not.
"""

import json
import re

import pytest
from test_capture_ir import _ops
from test_capture_v41_flash import ARGS, EP4, TP, trace
from test_op_graph import _engine, g
from test_op_work_v41 import MI455
from test_work import SPEC

from compass.cost.artifacts import ArtifactStore, Kind, Topology
from compass.cost.cost import fold_seconds
from compass.cost.resolver import CostSource
from compass.cost.work import gemm, price
from compass.engines.atom import run as compass_run
from compass.engines.atom.capture import forward
from compass.engines.atom.run.mono_plan import RESOLVED_ARCH
from compass.pricing import BatchView, CostRefused, RequestShape
from compass.pricing.op.op_graph import (
    DRAFT,
    DRAFT_KV,
    KV,
    LISTED,
    NO_KERNEL,
    OpGraphBackend,
)
from compass.pricing.op.op_work import work

DSPARK = ARGS + EP4 + " --method dspark --num-speculative-tokens 5"
SHAPES = "--width 16 --prefill 512 1"
DECODE, PREFILL = "decode B=16", "prefill T=512 B=1"
#: The draft-KV pass's epilogue, the block's attention and its Markov sampler.
#: On gfx1250 the block attends its window and itself as two sources, through
#: the target's sparse attention kernel (`dspark.two_source_draft`, since
#: upstream b7b5ec3f2): of the attention, only the build of those sources is
#: the drafter's alone.
TAIL = "atom.model_ops.deepseek_v41.dspark:_launch_draft_kv_tail"
BLOCK = "atom.model_ops.deepseek_v41.dspark:draft_src_indices"
ATTENTION = forward.V41_ATTENTION
MARKOV = "atom.model_ops.dspark_markov_argmax:_launch"
DRAFTER = {TAIL, BLOCK, MARKOV}
#: The target's sampler, which runs after the pass, by shape: a decode's rows
#: verify, each on its own noise, their picks in one aiter call
#: (`Sampler.verify_picks`, #3863); a prefill's rows share one noise row.
SAMPLER = {
    DECODE: "aiter_routed.spec_verify_pick.default",
    PREFILL: "aiter.mixed_sample_outer_exponential.default",
}
#: A decode row verifies its 5 drafts and one over 1024 tokens of context.
VERIFY = BatchView((RequestShape(6, 1024, True),) * 16, produces_output=True)
#: Under DP attention a rank's LM head is whole. A greedy draft of at most
#: `ATOM_DP_DRAFT_ARGMAX_MAX_ROWS` rows, 256 by default, shards its read over
#: the group (upstream PR 3939): the ranks gather their rows, each multiplies
#: them all by its slice of the head, and each drafted position is picked over
#: the group, the ranks exchanging their bests. A width of 4 drafts 20 rows,
#: sharded; a width of 64 drafts 320, past the bound, and keeps the whole head.
DP = DSPARK + " --enable-dp-attention"
#: The propose's bf16 GEMMs, the block's MoE routers' and then its head's; the
#: DP group's all-gather; the pick of each position off the gathered bests.
GEMM = "aiter.gemm_a16w16.default"
GATHER = "_c10d_functional.all_gather_into_tensor.default"
PICK = "atom.model_ops.dspark_markov_argmax:argmax_gather"
#: A DP4 decode of 4 rows a rank, every rank alike: the MoE gathers 96 rows.
DP_VERIFY = BatchView(
    (RequestShape(6, 1024, True),) * 4,
    moe_routed_rows=96,
    moe_tokens=96,
    dp_rank=0,
    produces_output=True,
)
FINAL = BatchView((RequestShape(512, 512, False),), produces_output=True)
MIDDLE = BatchView((RequestShape(512, 512, False),), produces_output=False)


def _capture(root, argv) -> dict:
    """`trace` over `argv` into `root`: each graph by what its structure adds
    to the step's mode (``draft kv``, ``no output draft``, ...) and its shape."""
    done = trace(root, argv, "gfx1250")
    tokens = re.findall(r"^published .* as (\w+)$", done.stdout, re.MULTILINE)
    assert done.returncode == 0 and tokens, done.stderr[-4000:]
    store, rank = ArtifactStore(str(root / "store")), Topology().ranks()[0]
    graphs = {}
    for token in tokens:
        entry = store.read(store.key_from_token(Kind.OP_GRAPH, token))
        graph = json.loads(entry.read_member("graph", rank, "json"))
        part = graph["structure"].split(" eager", 1)[1].strip()
        graphs[part, graph["shape"]] = graph
    return graphs


@pytest.fixture(scope="module")
def captured(tmp_path_factory):
    """The capture's directory and its graphs (`_capture`)."""
    root = tmp_path_factory.mktemp("dspark")
    return root, _capture(root, SHAPES + DSPARK)


def _kinds(graph) -> set:
    return {op["op"] for op in _ops(graph["region"])}


@pytest.mark.parametrize("shape", [DECODE, PREFILL])
def test_a_sampling_step_is_its_target_its_draft_kv_pass_and_its_propose(
    captured, shape
):
    _, graphs = captured
    target, kv, propose = (graphs[p, shape] for p in ("", "draft kv", "draft"))

    # The pass writes the target's rows into the draft's window, and only it.
    assert _kinds(kv) & DRAFTER == {TAIL}
    # The target runs none of the drafter's kernels, and keeps the sampling
    # that follows the pass.
    assert not _kinds(target) & DRAFTER
    assert SAMPLER[shape] in _kinds(target) - _kinds(kv)
    # The propose drafts the block and samples it, and writes no context.
    assert _kinds(propose) & DRAFTER == {BLOCK, MARKOV}
    assert ATTENTION in _kinds(propose)


def test_a_middle_chunk_s_drafter_starts_where_its_draft_kv_pass_starts(captured):
    _, graphs = captured

    parts = {part for part, shape in graphs if shape == PREFILL}
    assert parts == {"", "draft kv", "draft", "no output", "no output draft"}
    # A chunk that finishes no prompt writes no draft context, and proposes
    # nothing: its drafter's graph is the pass's gather of its taps.
    assert not _kinds(graphs["no output draft", PREFILL]) & DRAFTER


def test_a_dp_middle_chunk_s_drafter_is_its_draft_kv_pass_and_its_propose(tmp_path):
    graphs = _capture(tmp_path, "--prefill 512 1" + DSPARK + " --enable-dp-attention")

    # Under DP the chunk proposes after its pass, for the group's collectives:
    # one graph past the first cut.
    assert BLOCK in _kinds(graphs["no output draft", PREFILL])
    assert BLOCK not in _kinds(graphs["no output", PREFILL])


def _resolved(config, graphs, shape):
    """`config` at the quantization hash its built model keyed `graphs` by,
    resolved for MI455X's arch, as a simulated engine on it declares it."""
    config.quant_config = _engine(graphs["", shape])["quant_config"]
    setattr(config, RESOLVED_ARCH, MI455.value("device.arch"))
    return config


def _run(root, graphs):
    """The op-level backend a run builds for the capture's engine arguments,
    resolved for the run's machine (`_resolved`)."""
    config = forward._config(str(root / "model"), TP, DSPARK.split()[1:])
    config = _resolved(config, graphs, DECODE)
    store = {"store": str(root / "store")}
    return compass_run.op_graph(store, config, MI455, ep=TP)


def _terms(graph, prefix, step, tp=TP) -> dict:
    """Each op kind of `graph` as `prefix` names its term, its leaves priced
    at `step` on a TP group of `tp` and folded in run order."""
    flat: dict = {}
    for op in _ops(graph["region"]):
        if (w := work(op, step, tp, "bf16", TP)) is not None:
            flat.setdefault(f"{prefix}op.{op['op']}", []).append(price(w, MI455))
    return {name: fold_seconds(s) for name, s in flat.items()}


@pytest.mark.parametrize("step, shape", [(VERIFY, DECODE), (FINAL, PREFILL)])
def test_a_run_prices_the_draft_kv_pass_among_the_target_s_terms(captured, step, shape):
    root, graphs = captured
    cost = _run(root, graphs).price(step)

    passed = {t.name: t.seconds for t in cost.terms if t.name.startswith(DRAFT_KV)}
    # The step's output waits for the pass: it prices among the target's terms.
    assert passed == _terms(graphs["draft kv", shape], DRAFT_KV, step)
    drafted = {t.name for t in cost.draft_terms}
    assert all(name.startswith(DRAFT) for name in drafted)
    assert {f"{DRAFT}op.{k}" for k in (BLOCK, ATTENTION, MARKOV)} <= drafted
    assert 0 < cost.draft_seconds < cost.target_seconds


def test_a_run_prices_a_middle_chunk_s_draft_kv_pass_as_its_draft(captured):
    root, graphs = captured
    cost = _run(root, graphs).price(MIDDLE)

    assert not [t for t in cost.terms if t.name.startswith(DRAFT_KV)]
    # A pass that launches no kernel is the one draft term of 0 s.
    drafted = _terms(graphs["no output draft", PREFILL], DRAFT, MIDDLE)
    assert {t.name: t.seconds for t in cost.draft_terms} == (
        drafted or {NO_KERNEL: 0.0}
    )


@pytest.fixture(scope="module")
def dp_captured(tmp_path_factory):
    """A DP4 capture's directory and graphs (`_capture`), at a width whose
    draft ATOM shards over the group and at one whose draft it does not."""
    root = tmp_path_factory.mktemp("dspark_dp")
    return root, _capture(root, "--width 4 --width 64" + DP)


def _draft_head(ops) -> tuple:
    """A propose's head GEMM, the last of its bf16 GEMMs, its Markov launches,
    and the vocabulary and hidden width they read."""
    head = [op for op in ops if op["op"] == GEMM][-1]
    sampled = [op for op in ops if op["op"] == MARKOV]
    vocab = sampled[0]["args"]["markov_w1"]["shape"][0]
    return head, sampled, vocab, head["args"]["A"]["shape"][1]


def test_a_dp_rank_s_drafter_samples_its_block_off_its_vocabulary_shard(dp_captured):
    root, graphs = dp_captured
    config = forward._config(str(root / "model"), TP, DP.split()[1:])
    config = _resolved(config, graphs, "decode B=4")
    store = {"store": str(root / "store")}
    cost = compass_run.op_graph(store, config, MI455, ep=TP).price(DP_VERIFY)

    propose = graphs["draft", "decode B=4"]
    ops = _ops(propose["region"])
    head, sampled, vocab, dim = _draft_head(ops)
    # The 4 ranks gather their 20 rows and a row of anchors, and each
    # multiplies the 80 rows by its quarter of the head.
    gathered = [op["args"]["input"]["shape"] for op in ops if op["op"] == GATHER]
    assert gathered == [[21, dim]] + [[16, 2]] * 5
    assert head["args"]["A"]["shape"] == [80, dim]
    assert head["args"]["B"]["shape"] == [vocab // 4, dim]
    # One pick of the block per drafted token, off the slice: each launch
    # packs each of the 16 rows' best in the slice, the group gathers them,
    # and the best of the bests is the pick.
    assert len(sampled) == 5
    for op in sampled:
        assert op["args"]["base_logits"]["shape"] == [16, vocab // 4]
        assert op["args"]["packed"]["shape"] == [16, 2]
    assert sum(op["op"] == PICK for op in ops) == 5
    # The run prices each of them, the head reading a quarter of its table.
    # The routers' GEMMs price inside their MoE's resource-bound regions, so
    # the bf16 GEMM term is the head's alone.
    sliced = gemm(80, vocab // 4, dim)
    assert work(head, DP_VERIFY, 1, "bf16", TP) == sliced
    drafted = {t.name: t.seconds for t in cost.draft_terms}
    assert drafted[f"{DRAFT}op.{GEMM}"] == price(sliced, MI455)
    priced = _terms(propose, DRAFT, DP_VERIFY, tp=1)
    for kind in (GATHER, MARKOV, PICK):
        assert drafted[f"{DRAFT}op.{kind}"] == priced[f"{DRAFT}op.{kind}"] > 0
    assert 0 < cost.draft_seconds < cost.target_seconds


def test_a_dp_rank_s_drafter_keeps_its_whole_head_where_atom_does_not_shard_it(
    dp_captured, tmp_path, monkeypatch
):
    _, graphs = dp_captured
    monkeypatch.setenv("ATOM_DP_DRAFT_ARGMAX", "0")
    off = _capture(tmp_path, "--width 4" + DP)

    # Past `ATOM_DP_DRAFT_ARGMAX_MAX_ROWS` draft rows, and with the sharded
    # draft argmax off, each rank multiplies its own rows by the whole head and
    # picks each position alone.
    for graph, rows in (
        (graphs["draft", "decode B=64"], 64),
        (off["draft", "decode B=4"], 4),
    ):
        ops = _ops(graph["region"])
        head, sampled, vocab, dim = _draft_head(ops)
        assert head["args"]["A"]["shape"] == [rows * 5, dim]
        assert head["args"]["B"]["shape"] == [vocab, dim]
        assert not {GATHER, PICK} & {op["op"] for op in ops}
        assert len(sampled) == 5
        for op in sampled:
            assert op["args"]["base_logits"]["shape"] == [rows, vocab]
            assert op["args"]["packed"] is None


def test_a_block_drafter_s_sampling_step_with_no_draft_kv_graph_is_refused():
    def graph(*at, draft=False):
        return None if draft == KV else g(1, 8, 8)

    step = BatchView((RequestShape(2, 9, True),), produces_output=True)
    backend = OpGraphBackend(SPEC, graph, kv="bf16", drafts=1, block=True)
    with pytest.raises(CostRefused, match="for its drafter's draft-KV pass"):
        backend.price(step)


class _Asked(CostSource):
    """A price list that notes each leaf and bound it is asked at, and
    declines."""

    name = LISTED

    def __init__(self):
        self.asked = []

    def price(self, request):
        self.asked.append(request[:2])
        return self.refuse("asked")


@pytest.mark.parametrize("block, real", [(True, 105), (False, None)])
def test_a_block_drafter_s_decode_is_asked_at_its_pass_s_rows_for_the_real_requests(
    block, real
):
    # c128's rung 8 at DP4 under five drafts: the group's MoE runs 126 real
    # rows of its 192, 21 requests' 6 each. A block drafter's pass routes 5
    # rows for each of them, 105 of its 160, its others to no expert; an MTP
    # drafter's states none.
    target, drafter = g(8, 64, 64), g(8, 32, 32)
    asked = _Asked()

    def graph(*shape, draft=False, **_):
        return drafter if draft is True else target

    backend = OpGraphBackend(
        SPEC, graph, kv="bf16", dp=4, drafts=5, block=block, price_list=asked
    )
    step = BatchView(
        (RequestShape(6, 1024, True),) * 8,
        graph_rows=8,
        moe_routed_rows=192,
        moe_tokens=126,
        dp_rank=0,
        produces_output=True,
    )

    backend.price(step)

    assert {b[6] for leaf, b in asked.asked if leaf is target} == {126}
    assert {b[6] for leaf, b in asked.asked if leaf is drafter} == {real}
