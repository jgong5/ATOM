# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The step roofline over Qwen3.8-Flash-Next above TP 1 (#4557): each decoder
layer's exchange of its sub-layers' partial sums over the TP group, and
ATOM's token sharding of a large forward (`_SequenceParallel`), where each
rank runs the hyper-connections, the drafter's inputs and the indexer's
scoring on its own share of the rows, the sub-layers gather their input and
scatter their output, and the forward ends gathering its rows.

Each piece is checked against a count by hand on a machine with no kernel
floor, once memory-bound and once compute-bound. Qwen3.8-Flash-Next's FP8
config, cut to its first four layers (three GDN, one QSA; the PLE on the
second, so the last two shard), is built under expert parallelism, which its
block-FP8 experts need above TP 1, at TP 2, 4 and 8 with MTP 1, each in a
process of its own as `validate.bound._build` builds it, and walked: every
module classifies at each width. At TP 2 on MI355X a decode below the least
rows, a prefill past them, and a graph-replayed decode past them, whose
drafter alone shards, price as counted by hand from the config.
"""

import dataclasses
import json
import os
import pickle
import subprocess
import sys

import pytest
from test_backend_step_roofline_qwen38 import (
    CONFIG,
    LAYERS,
    MACHINE,
    _cost,
    _streams_by_hand,
    text,
)
from test_backend_step_roofline_v4 import BOUND, _module, view
from test_run_modules_mtp import MI355X, TREE, serial, verify

from atom.compass.backends.shape import BatchView, RequestShape, sum_tokens
from atom.compass.backends.step_roofline import (
    UNCLASSIFIED,
    Module,
    StepRooflineBackend,
)
from atom.compass.backends.work import (
    Work,
    allgather,
    allreduce,
    reduce_scatter,
)
from atom.compass.run import NOW_ENV

#: The build's ATOM arguments but the model and TP: MTP 1, expert parallelism.
ARGS = [
    "--enable-expert-parallel", "--kv_cache_dtype", "fp8",
    "--index-cache-dtype", "bf16", "--block-size", "64",
    "--method", "mtp", "--num-speculative-tokens", "1",
]  # fmt: skip
#: Builds the model under argv's root on the meta device at argv's TP width
#: and arch as `validate.bound._build` builds it, its drafter as the walk
#: does, and pickles the walk's modules.
WALK = """
import pathlib, pickle, sys
root, arch, tp, *atom_args = sys.argv[1:]
root = pathlib.Path(root)
from atom.compass.validate.bound import _build
config, tree = _build(str(root / "model"), int(tp), atom_args, arch, str(root))
from atom.compass.run.modules import drafter, walk
(root / "walked.pkl").write_bytes(pickle.dumps(walk(tree, drafter(config))))
"""
#: The bytes of a bf16 element.
BF16 = 2


@pytest.fixture(scope="module")
def walked(tmp_path_factory):
    """By TP width and `ATOM_QWEN4_EXP_SP_MIN_TOKENS`, the walk of
    Qwen3.8-Flash-Next's first four layers and its MTP 1 drafter built under
    expert parallelism, each in a process of its own."""
    found = {}

    def build(tp: int, least: str = "1024") -> list[Module]:
        if (tp, least) in found:
            return found[tp, least]
        root = tmp_path_factory.mktemp(f"qwen38-tp{tp}-least{least}")
        hf = json.loads(CONFIG.read_text())
        hf["text_config"]["num_hidden_layers"] = LAYERS
        hf["text_config"]["layer_types"] = hf["text_config"]["layer_types"][:LAYERS]
        (root / "model").mkdir()
        (root / "model" / "config.json").write_text(json.dumps(hf))
        arch = json.loads(MI355X.read_text())["device"]["arch"]
        env = {k: v for k, v in os.environ.items() if k != NOW_ENV}
        env |= {"PYTHONPATH": str(TREE), "ATOM_QWEN4_EXP_SP_MIN_TOKENS": least}
        done = subprocess.run(
            [sys.executable, "-c", WALK, str(root), arch, str(tp), *ARGS],
            capture_output=True,
            text=True,
            check=False,
            timeout=900,
            cwd=TREE,
            env=env,
        )
        assert done.returncode == 0, done.stderr[-4000:]
        found[tp, least] = pickle.loads((root / "walked.pkl").read_bytes())
        return found[tp, least]

    return build


def _owner(name: str) -> str:
    """The module a walked module is one of: the hyper-connection a kernel
    or GEMM of it runs in, else the module itself."""
    for hc in ("attn_hyper_connection", "mlp_hyper_connection"):
        if f".{hc}." in name:
            return name.split(f".{hc}.")[0] + f".{hc}"
    return name


@pytest.mark.parametrize("tp", [2, 4, 8])
def test_every_module_classifies_under_expert_parallelism_at_each_width(walked, tp):
    modules, hf = walked(tp), text()
    h, c = hf["hidden_size"], hf["hc_count"]
    by = {m.name: m for m in modules}
    layers = [f"model.layers.{i}" for i in range(LAYERS)] + ["drafter.model.layers.0"]

    assert [m.name for m in modules if m.kind == UNCLASSIFIED] == []
    # Each layer's two exchanges over the TP group, the drafter's layer's too.
    assert [m.name for m in modules if m.kind == "sublayer_reduce"] == [
        f"{layer}.{s}_reduce" for layer in layers for s in ("attn", "mlp")
    ]
    assert {m.ranks for m in modules if m.kind == "sublayer_reduce"} == {tp}
    # Each rank's share of the routed experts, which join no collective: the
    # layer's exchange reduces them with the shared expert.
    assert {(m.dims[1], m.dims[5], m.ranks) for m in modules if m.kind == "moe"} == {
        (hf["num_experts"] // tp, tp, 1)
    }
    # The target shards past 1024 rows, on the layers after the PLE layer and
    # its last mixer's combine, then gathers the streams; its drafter from
    # 1024 rows, its inputs and its layer, then gathers its streams.
    target, drafted = (tp, 1025), (tp, 1024)
    sharded = {}
    for m in modules:
        if m.shards:
            sharded.setdefault(_owner(m.name), set()).add(m.shards)
    expected = {"model.hyper_connection_mixer.combine": {target}}
    for layer in ("model.layers.2", "model.layers.3", "drafter.model.layers.0"):
        at = drafted if layer.startswith("drafter") else target
        for n in ("attn_hyper_connection", "mlp_hyper_connection"):
            expected[f"{layer}.{n}"] = {at}
        for n in ("attn_reduce", "mlp_reduce"):
            expected[f"{layer}.{n}"] = {at}
    expected["model.layers.3.self_attn"] = {target}
    expected["drafter.model.layers.0.self_attn"] = {drafted}
    for n in ("pre_fc_norm_embedding", "fc_embedding", "pre_fc_norm_hidden"):
        expected[f"drafter.model.{n}"] = {drafted}
    for n in ("fc_hidden", "add"):
        expected[f"drafter.model.{n}"] = {drafted}
    expected["model.gather"], expected["drafter.model.gather"] = {target}, {drafted}
    assert sharded == expected
    # Every kernel and GEMM of a sharded hyper-connection runs on the share.
    assert all(m.shards for m in modules if _owner(m.name) in expected)
    assert by["model.layers.3.self_attn"].kind == "qsa_attention"
    assert (by["model.gather"].dims, by["model.gather"].ranks) == ((c * h,), tp)
    assert by["drafter.model.gather"].passes == 1


@pytest.mark.parametrize("least", ["0", "512"])
def test_the_least_rows_follow_atom_qwen4_exp_sp_min_tokens(walked, least):
    """With the sharding off nothing shards and the exchanges all-reduce; from
    512 rows the drafter shards from 512, the target still only past 1024,
    where its hyper-connections stop quantizing their output."""
    modules = walked(2, least)
    shards = {m.shards for m in modules if m.shards}
    drafted = {m.shards for m in modules if m.shards and m.passes}

    assert [m.name for m in modules if m.kind == UNCLASSIFIED] == []
    assert len([m for m in modules if m.kind == "sublayer_reduce"]) == 2 * LAYERS + 2
    if least == "0":
        assert shards == set()
        assert [m for m in modules if m.kind == "shard_gather"] == []
        return
    assert (shards, drafted) == ({(2, 1025), (2, 512)}, {(2, 512)})


def _terms(modules, step):
    """Each term's seconds, the target's and the drafter's, on MI355X."""
    return _cost(modules, step, MACHINE)


def _one(reads, writes, rows):
    """One `hc_mix` kernel over `rows` rows, priced alone."""
    return serial(Work({}, rows * (reads + writes) * BF16), MACHINE)


def _exchanges(tokens, share):
    """One sub-layer's exchange on `tokens` rows at TP 2: an all-reduce, or,
    where the forward shards over `share` ranks, the gather and the scatter."""
    h = text()["hidden_size"]
    if share == 1:
        return serial(allreduce(2, tokens * h * BF16), MACHINE)
    moved = -(-tokens // share) * share * h * BF16
    return serial(allgather(2, moved) + reduce_scatter(2, moved), MACHINE)


def _gather(tokens):
    """The streams of `tokens` rows gathered over TP 2."""
    hf = text()
    row = hf["hc_count"] * hf["hidden_size"] * BF16
    return serial(allgather(2, tokens * row), MACHINE)


def test_a_decode_below_the_least_rows_all_reduces_each_sub_layer(walked):
    modules, step = walked(2), verify(1)
    priced = StepRooflineBackend(MACHINE, modules).price(step)
    terms = {t.name: t for t in (*priced.terms, *priced.draft_terms)}
    tokens = sum_tokens(step.requests)

    assert terms["roofline.sublayer_reduce"].seconds == pytest.approx(
        2 * LAYERS * _exchanges(tokens, 1), rel=1e-12
    )
    assert terms["draft roofline.sublayer_reduce"].seconds == pytest.approx(
        2 * _exchanges(tokens, 1), rel=1e-12
    )
    # Every rank runs every row of the streams, as at TP 1.
    assert terms["roofline.hc_mix"].seconds == pytest.approx(
        _streams_by_hand(tokens, True), rel=1e-12
    )
    # Nothing gathers; the routed experts join no collective of their own.
    assert "roofline.shard_gather" not in terms
    assert terms["draft roofline.shard_gather"].seconds == 0
    assert not {"comm.latency", "comm.transfer"} & set(terms["roofline.moe"].by_bound)


def _sharded_streams(tokens, share):
    """Every `hc_mix` kernel of the four-layer target over a forward of
    `tokens` rows sharded over `share` ranks (`_streams_by_hand`): the first
    two layers', the stream copy's and the PLE layer's on every row, the last
    two layers' and the last mixer's combine on the share, its mix in
    compute_logits on every row."""
    hf = text()
    h, c, r = hf["hidden_size"], hf["hc_count"], hf["hc_lowrank"]
    wide, part = c * h, -(-tokens // share)

    def rest(rows):  # the scaled SiLU and the gated mean
        return _one(r, r, rows) + _one(2 * wide, h, rows)

    def pending(rows):  # a mix with the previous sub-layer's combine pending
        return _one(wide + h + c, 2 * wide, rows) + rest(rows)

    total = 2 * (_one(wide, wide, tokens) + rest(tokens)) + 2 * pending(tokens)
    total += 4 * pending(part)
    total += _one(h, wide, tokens)  # the embedding into the streams
    total += _one(wide + h + c, wide, tokens) + _one(2 * wide + h, wide, tokens)
    total += 2 * _one(2 * wide, wide, tokens)  # the PLE layer's sum and add
    total += _one(wide + h + c, wide, part)  # the last mixer's combine
    return total + rest(tokens)  # its mix in compute_logits


def _drafter_streams(part, heads):
    """The drafter's `hc_mix` kernels on its first pass sharded to `part` rows
    a rank: its input sum, its layer's two mixes and combines; its head's mix
    on the `heads` rows its LM head samples."""
    hf = text()
    h, c, r = hf["hidden_size"], hf["hc_count"], hf["hc_lowrank"]
    wide = c * h
    mix = _one(r, r, part) + _one(2 * wide, h, part) + _one(wide + h + c, wide, part)
    head = _one(r, r, heads) + _one(2 * wide, h, heads)
    return _one(wide + h, wide, part) + 2 * mix + head


def _qsa_sharded(rows, share):
    """The QSA layer's bound at TP 2 over `rows` sharded over `share` ranks:
    its attention at the rank's heads over its fp8 K/V, the mean rank's share
    of the indexer's scoring and key reads, and the gather of 512 selected
    groups a query: its budget's 2048 tokens, 4 a group, fewer than the
    power of two over the context's."""
    hf = text()
    heads, kv = hf["num_attention_heads"] // 2, hf["num_key_value_heads"] // 2
    d, ratio = hf["head_dim"], hf["indexer_compress_ratio"]
    width = hf["indexer_budget"] + ratio - 1
    ih, idim = hf["indexer_n_heads"], hf["indexer_head_dim"]
    keys = scored = read = entries = 0
    for r in rows:
        for p in range(r.context_tokens - r.query_tokens + 1, r.context_tokens + 1):
            keys += min(p, width)
            scored += p // ratio
        read += min(r.context_tokens, r.query_tokens + width - 1)
        entries += r.context_tokens // ratio
    tokens = sum_tokens(rows)
    moved = tokens * 2 * heads * d * BF16 + read * 2 * kv * (d + 4)
    work = Work({"bf16": 4 * heads * d * keys}, moved)
    work += Work({"bf16": 2 * ih * idim * scored / share}, entries * idim * 2 / share)
    ids = -(-tokens // share) * share * hf["indexer_budget"] // ratio * 4
    return serial(work + allgather(2, ids), MACHINE)


def test_a_prefill_past_the_least_rows_runs_each_ranks_share_by_hand(walked):
    """A 3000-token prefill at TP 2: the target's last two layers and its
    drafter's first pass run their streams on 1500 rows a rank, exchange each
    sub-layer by a gather and a scatter, score half the QSA queries and
    gather their selection, and gather the streams at the end."""
    modules = walked(2)
    rows = (RequestShape(3000, 9000, False),)
    terms = _terms(modules, BatchView(rows, produces_output=True))
    by = {m.name: m for m in modules}
    hf = text()

    assert by["model.layers.3.self_attn"].dims[:2] == (
        hf["num_attention_heads"] // 2,
        hf["num_key_value_heads"] // 2,
    )
    assert terms["roofline.sublayer_reduce"] == pytest.approx(
        4 * _exchanges(3000, 1) + 4 * _exchanges(3000, 2), rel=1e-12
    )
    assert terms["draft roofline.sublayer_reduce"] == pytest.approx(
        2 * _exchanges(3000, 2), rel=1e-12
    )
    assert terms["roofline.hc_mix"] == pytest.approx(
        _sharded_streams(3000, 2), rel=1e-12
    )
    assert terms["draft roofline.hc_mix"] == pytest.approx(
        _drafter_streams(1500, 1), rel=1e-12
    )
    assert terms["roofline.qsa_attention"] == pytest.approx(
        _qsa_sharded(rows, 2), rel=1e-12
    )
    assert terms["roofline.shard_gather"] == pytest.approx(_gather(3000), rel=1e-12)
    assert terms["draft roofline.shard_gather"] == pytest.approx(
        _gather(3000), rel=1e-12
    )


def test_a_graph_replayed_decode_past_the_least_rows_shards_its_drafter_alone(walked):
    """1200 decode rows replaying a graph: the target, captured, shards
    nothing; the drafter's first pass, eager whatever the step replays
    (`EagleProposer._propose`), shards them."""
    rows = tuple(RequestShape(2, 600 + i, True) for i in range(600))
    step = BatchView(rows, capture_rung=600, produces_output=True)
    terms = _terms(walked(2), step)

    assert terms["roofline.hc_mix"] == pytest.approx(
        _streams_by_hand(1200, True), rel=1e-12
    )
    assert terms["roofline.sublayer_reduce"] == pytest.approx(
        2 * LAYERS * _exchanges(1200, 1), rel=1e-12
    )
    assert "roofline.shard_gather" not in terms
    assert terms["draft roofline.sublayer_reduce"] == pytest.approx(
        2 * _exchanges(1200, 2), rel=1e-12
    )
    assert terms["draft roofline.shard_gather"] == pytest.approx(
        _gather(1200), rel=1e-12
    )


@BOUND
def test_a_sharded_module_runs_its_share_from_its_least_rows_where_no_graph_replays(
    spec,
):
    mix = Module("hc.mix", "hc_mix", (20, 5), shards=(4, 6))

    def moved(rows):
        return _module(Work({}, rows * 25 * BF16), spec)

    five, seven = view((5, 5, False)), view((7, 9, False))
    graphed = BatchView((RequestShape(1, 9, True),) * 7, capture_rung=8)
    assert _cost([mix], five, spec)["roofline.hc_mix"] == pytest.approx(moved(5))
    # Seven rows padded to eight, two a rank.
    assert _cost([mix], seven, spec)["roofline.hc_mix"] == pytest.approx(moved(2))
    # A replayed graph runs every row it pads to on every rank.
    assert _cost([mix], graphed, spec)["roofline.hc_mix"] == pytest.approx(moved(8))


@BOUND
def test_a_sub_layer_all_reduces_below_its_least_rows_and_gathers_and_scatters_past(
    spec,
):
    exchange = Module("l.attn_reduce", "sublayer_reduce", (8,), ranks=2, shards=(2, 6))
    gather = Module("gather", "shard_gather", (8,), ranks=2, shards=(2, 6))
    # Below its least rows an all-reduce, and no gather.
    assert _cost([exchange, gather], view((5, 5, False)), spec) == {
        "roofline.sublayer_reduce": pytest.approx(
            _module(allreduce(2, 5 * 8 * BF16), spec)
        )
    }
    # Seven rows padded to eight, four a rank, gathered and scattered.
    padded = 8 * 8 * BF16
    terms = _cost([exchange, gather], view((7, 9, False)), spec)
    assert terms["roofline.sublayer_reduce"] == pytest.approx(
        _module(allgather(2, padded) + reduce_scatter(2, padded), spec)
    )
    assert terms["roofline.shard_gather"] == pytest.approx(
        _module(allgather(2, padded), spec)
    )


@BOUND
def test_qsa_scores_its_share_of_the_queries_and_gathers_their_selection(spec):
    # As `test_qsa_scores_every_complete_group_and_attends_at_most_its_selection`:
    # 2 heads of 8 over 1 KV head, a budget of 4 tokens in groups of 2, an
    # indexer of 3 heads of 4 over bf16 keys, an fp8 K/V; 7 queries at the
    # end of a 10-token context, sharded over 2 ranks from 6 rows.
    qsa = Module("attn", "qsa_attention", (2, 1, 8, 4, 2, 3, 4), "fp8", index="bf16")
    sharded = dataclasses.replace(qsa, shards=(2, 6))
    positions = range(4, 11)
    keys, scored = sum(min(p, 5) for p in positions), sum(p // 2 for p in positions)
    attention = Work({"bf16": 4 * 2 * 8 * keys}, 7 * 2 * 2 * 8 * BF16 + 10 * 2 * 12)
    index = Work({"bf16": 2 * 3 * 4 * scored / 2}, 10 // 2 * 4 * BF16 / 2)
    # Each of the 8 padded queries selects 2 groups (its budget's), int32 ids.
    ids = allgather(2, 8 * 2 * 4)

    assert (keys, scored) == (34, 23)
    assert _cost([sharded], view((7, 10, False)), spec)["roofline.qsa_attention"] == (
        pytest.approx(_module(attention + index + ids, spec))
    )
    # Below its least rows, as an unsharded QSA.
    below = view((5, 10, False))
    assert _cost([sharded], below, spec) == _cost([qsa], below, spec)
