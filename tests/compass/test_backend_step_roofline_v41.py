# SPDX-License-Identifier: MIT
"""The step roofline over DeepSeek-V4.1's modules and its DSpark drafter's:
sparse attention by layer mode, the index keys a compressing layer writes,
the fused Q and KV norm, a prefill that replays its decoder on each finishing
request's last rows, and the drafter's block and sampler priced as the step's
draft terms, its KV pass as the target's on a step that samples.

Each is checked against a count by hand, on a machine with no kernel floor,
once memory-bound and once compute-bound. The published V4.1-Flash config at
TP4 under DSpark5, expert parallelism off and at EP4, builds on the meta
device with its drafter, every module classified, and prices on MI455 B0's
spec; the build owns its process because the driverless declarations are
process-global. Built as its recipe serves it at DP4 (each rank at TP 1) on
MI355X's arch, its LM head is sharded over the group on a decode.
"""

import collections
import dataclasses
import json
import os
import pathlib
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from test_backend_step_linear import backend
from test_backend_step_linear import view as linear_view
from test_backend_step_roofline_v4 import (
    BOUND,
    EP2,
    EP_OFF,
    LINK,
    _module,
    machine,
    view,
)
from test_dp_step_max import runner
from test_moe_gather_rows import decode

from compass.cost.spec import MachineSpec
from compass.cost.work import (
    Collective,
    Work,
    allgather,
    elementwise,
    gemm,
    max_rank_load,
)
from compass.engines.atom.runner import projection
from compass.pricing import BatchView, CostRefused, RequestShape
from compass.pricing.roofline.step_roofline import (
    CONTEXT,
    Module,
    StepFallbackBackend,
    StepRooflineBackend,
)

TREE = pathlib.Path(__file__).resolve().parents[2]
CONFIG = TREE / "tests" / "models" / "deepseek_v41" / "fixtures" / "config.json"
MI355X = TREE / "tests" / "compass" / "machines" / "mi355x-node1.json"
MI455 = TREE / "tests" / "compass" / "machines" / "mi455-b0.json"


def _cost(modules, step, spec):
    cost = StepRooflineBackend(spec, modules).price(step)
    return {t.name: t.seconds for t in (*cost.terms, *cost.draft_terms)}


def prefill(*rows, output=True):
    shapes = tuple(RequestShape(q, c, False) for q, c in rows)
    return BatchView(shapes, produces_output=output)


@BOUND
def test_a_layer_reads_the_top_k_it_is_given_and_scores_at_most_its_candidates(
    spec,
):
    # Window 4, every 3 tokens compressed, the top 2 read: a layer reusing
    # another's choice scores nothing, one choosing again scores 3 heads of
    # 4 over at most 1 candidate entry, in fp8.
    reuse = Module("attn", "sparse_attention", (2, 8, 4, 3, 2, 0, 0), "bf16")
    reindex = Module("attn", "sparse_attention", (2, 8, 4, 3, 2, 3, 4, 1), "bf16")
    rows = [(3, 10, False), (1, 7, True)]
    keys = scored = 0
    for q, kv, _ in rows:
        for p in range(kv - q + 1, kv + 1):
            keys += min(p, 4) + min(p // 3, 2)
            scored += min(p // 3, 1)
    # Q read and O written in bf16; each row's windows and its top 2 once.
    read = (6 + 2) + (4 + 2)
    attention = Work({"bf16": 4 * 2 * 8 * keys}, 4 * 2 * 8 * 4 + read * 8 * 2)
    # Each row's one candidate index key, at a byte.
    index = Work({"fp8": 2 * 3 * 4 * scored}, 2 * 4)

    assert _cost([reuse], view(*rows), spec)["roofline.sparse_attention"] == (
        pytest.approx(_module(attention, spec))
    )
    assert _cost([reindex], view(*rows), spec)["roofline.sparse_attention"] == (
        pytest.approx(_module(attention + index, spec))
    )


@BOUND
def test_an_fp8_pool_is_read_at_a_byte_and_multiplied_at_qs_format(spec):
    # The choosing layer above over an fp8 pool (`--kv_cache_dtype fp8`),
    # where ATOM runs Q in MXFP8: its window and top 2 read at a byte each,
    # its products at fp8, Q read at a byte; the indexer and O as at bf16.
    dims = (2, 8, 4, 3, 2, 3, 4, 1)
    layer = Module("attn", "sparse_attention", dims, "fp8", act="fp8")
    rows = [(3, 10, False), (1, 7, True)]
    keys = scored = 0
    for q, kv, _ in rows:
        for p in range(kv - q + 1, kv + 1):
            keys += min(p, 4) + min(p // 3, 2)
            scored += min(p // 3, 1)
    read = (6 + 2) + (4 + 2)
    attention = Work({"fp8": 4 * 2 * 8 * keys}, 4 * 2 * 8 * (1 + 2) + read * 8)
    index = Work({"fp8": 2 * 3 * 4 * scored}, 2 * 4)

    assert _cost([layer], view(*rows), spec)["roofline.sparse_attention"] == (
        pytest.approx(_module(attention + index, spec))
    )


@BOUND
def test_index_keys_and_the_fused_norm_by_hand(spec):
    keys = Module("attn.indexer", "index_keys", (4, 8, 3), "fp8")
    norm = Module("attn.qk_norm", "norm", (12, 8))
    rows = [(3, 10, False), (1, 7, True)]
    # 10 // 3 - 7 // 3 entries completed by the first row, none by the second:
    # each projected from 8 wide to 4 in bf16, written at a byte.
    made = gemm(1, 4, 8) + elementwise(4, reads=0, fmt="fp8")
    # 12 elements a token read in bf16, 4 written in bf16 and 8 in fp8.
    fused = Work({}, 4 * (12 * 2 + 4 * 2 + 8))
    by_name = _cost([keys, norm], view(*rows), spec)

    assert by_name["roofline.index_keys"] == pytest.approx(_module(made, spec))
    assert by_name["roofline.norm"] == pytest.approx(_module(fused, spec))


#: A drafter of block width 3: its attention of 2 heads of 8 over a window of
#: 4, its LM head's vocabulary shard of 16, its sampler at rank 4 over two
#: ranks, and its KV pass's projection of the target's rows.
DRAFTER = [
    Module("draft.attn", "block_attention", (2, 8, 4), "bf16", draft=3),
    Module("draft.head", "gemm", (16, 8), draft=3),
    Module("draft.markov", "markov", (16, 4, 3), ranks=2, draft=3),
    Module("draft.kv", "gemm", (32, 8), "fp8", act="fp8", draft=CONTEXT),
]
TARGET = Module("proj", "gemm", (8, 8))


def _block(spec, contexts):
    """The drafter's block terms by hand, one block of 3 for each context."""
    keys = sum(3 * (min(c, 4) + 3) for c in contexts)
    q, held = 3 * len(contexts), sum(min(c, 4) for c in contexts)
    # Q, O and the block's keys in bf16, and the window before the block.
    attention = Work({"bf16": 4 * 2 * 8 * keys}, q * 5 * 8 * 2 + held * 8 * 2)
    # Each position: the shard's table and logits and the rows' Markov rows,
    # then each rank's (max, id) pairs gathered.
    rows = len(contexts)
    position = Work({"bf16": 2 * rows * 16 * 4}, (16 * 4 + rows * 16 + rows * 4) * 2)
    position += allgather(2, rows * 8 * 2)
    return {
        "draft roofline.block_attention": _module(attention, spec),
        "draft roofline.markov": _module(position + position + position, spec),
        "draft roofline.gemm": _module(gemm(q, 16, 8), spec),
    }


def _kv(tokens, spec):
    return _module(gemm(tokens, 32, 8, "fp8", "fp8"), spec)


def _sides(modules, step, spec):
    """The target's terms and the draft's, each by name."""
    cost = StepRooflineBackend(spec, modules).price(step)
    return [
        {t.name: t.seconds for t in terms} for terms in (cost.terms, cost.draft_terms)
    ]


@BOUND
def test_a_decode_drafts_its_block_and_writes_the_drafters_kv_in_the_targets_time(
    spec,
):
    # Two decode rows of 2, at contexts 3 and 9: the target and the KV pass
    # on their 4 tokens, a block of 3 for each row. The step samples, so the
    # KV pass runs before forward_done_event: the target's, named apart.
    target, draft = _sides([TARGET, *DRAFTER], view((2, 3, True), (2, 9, True)), spec)

    assert target == pytest.approx(
        {
            "roofline.gemm": _module(gemm(4, 8, 8), spec),
            "draft_kv roofline.gemm": _kv(4, spec),
        }
    )
    assert draft == pytest.approx(_block(spec, [3, 9]))


@BOUND
def test_a_padded_decodes_kv_pass_runs_on_the_pads_unless_its_drafter_cuts_them(spec):
    step = dataclasses.replace(view(*[(1, 9, True)] * 5), graph_rows=8)
    cuts = dataclasses.replace(DRAFTER[3], runs=(True, False, False))
    for kv, rows in (DRAFTER[3], 8), (cuts, 5):
        target, _ = _sides([kv], step, spec)
        assert target == pytest.approx({"draft_kv roofline.gemm": _kv(rows, spec)})


@BOUND
def test_a_prefill_drafts_one_block_and_a_middle_chunk_drafts_none(spec):
    # Which rows finish their prompts a view does not say: one block, at the
    # shortest context. The KV pass runs on every row of either: the target's
    # on a prefill that samples, the draft's on a middle chunk.
    target, draft = _sides(DRAFTER, prefill((5, 20), (3, 9)), spec)
    idle, idle_draft = _sides(DRAFTER, prefill((5, 20), (3, 9), output=False), spec)

    assert target == pytest.approx({"draft_kv roofline.gemm": _kv(8, spec)})
    assert draft == pytest.approx(_block(spec, [9]))
    assert idle == {}
    assert idle_draft == pytest.approx(
        {
            "draft roofline.block_attention": 0.0,
            "draft roofline.markov": 0.0,
            "draft roofline.gemm": _kv(8, spec),
        }
    )


#: Layer 0 before the decoder, layer 1 replayed on its last 4 rows, layer 2
#: on the last row; attention of 2 heads of 8 over a window of 4.
REPLAYED = [
    Module("layers.0.proj", "gemm", (8, 8), layer=0),
    Module("layers.1.proj", "gemm", (8, 16), layer=1, replay=4),
    Module("layers.2.proj", "gemm", (8, 32), layer=2, replay=1),
    Module(
        "layers.1.attn", "sparse_attention", (2, 8, 4, 0, 0, 0, 0), layer=1, replay=4
    ),
]


@BOUND
def test_a_prefill_replays_its_decoder_on_the_last_rows_of_a_finishing_row(spec):
    def gemms(rows, tail, last):
        return (
            _module(gemm(rows, 8, 8), spec)
            + _module(gemm(tail, 8, 16), spec)
            + _module(gemm(last, 8, 32), spec)
        )

    # The tail's 4 rows attend only each other: 1 + 2 + 3 + 4 keys, Q and O
    # in bf16, its 4 window rows read once.
    tail = Work({"bf16": 4 * 2 * 8 * 10}, 4 * 2 * 8 * 4 + 4 * 8 * 2)

    assert _cost(REPLAYED, prefill((10, 10)), spec) == pytest.approx(
        {
            "roofline.gemm": gemms(10, 4, 1),
            "roofline.sparse_attention": _module(tail, spec),
        }
    )
    # Of two rows, the fewer tokens: 3 rows, whichever of them finishes.
    two = _cost(REPLAYED, prefill((10, 10), (3, 30)), spec)
    assert two["roofline.gemm"] == pytest.approx(gemms(13, 3, 1))
    # A chunk that finishes no prompt runs no decoder; a decode step all of it.
    assert _cost(REPLAYED, prefill((10, 10), output=False), spec) == {
        "roofline.gemm": _module(gemm(10, 8, 8), spec)
    }
    decode = _cost(REPLAYED, view((2, 30, True)), spec)
    assert decode["roofline.gemm"] == pytest.approx(gemms(2, 2, 2))


@BOUND
def test_a_replayed_tail_reads_the_compressed_entries_of_its_whole_context(spec):
    # Every 3 tokens compressed, the top 2 read, 3 indexer heads of 4: the last 4 of 30
    # tokens attend 1 + 2 + 3 + 4 keys of their own and 2 entries each, of the 9 before
    # the first three and the 10 before the last. 4 window rows and 2 entries read once.
    dims = (2, 8, 4, 3, 2, 3, 4)
    attn = Module("attn", "sparse_attention", dims, "bf16", replay=4)
    whole = Work({"bf16": 4 * 2 * 8 * (10 + 8)}, 4 * 2 * 8 * 4 + (4 + 2) * 8 * 2)
    whole += Work({"fp8": 2 * 3 * 4 * (9 * 3 + 10)}, 10 * 4)
    priced = _cost([attn], prefill((10, 30)), spec)
    assert priced == pytest.approx({"roofline.sparse_attention": _module(whole, spec)})
    # A split step replays nothing: its window is its context's.
    split = dataclasses.replace(prefill((10, 30)), micro_batch_tokens=((5,), (5,)))
    layered = dataclasses.replace(attn, layer=1)
    every = _cost([dataclasses.replace(layered, replay=0)], split, spec)
    assert _cost([layered], split, spec) == every


@BOUND
@pytest.mark.parametrize(
    "replay, step, queries, keys, read, lists",
    [
        # The last 10 of 30 tokens attend 4 of 13 window rows and 2 entries each: 60, of
        # which the 1 + 2 + 3 + 7 * 4 window rows the step brings are of 4 bytes.
        (0, prefill((10, 30)), 10, 60, 13 + 2, 8 * 26 + 4 * 34),
        # The last layer's one row, over the 4 window rows the layer before it ran on.
        (1, prefill((10, 30)), 1, 4 + 2, 4 + 2, 8 * 2 + 4 * 4),
        # A chunk of 3 tokens replays no more than those.
        (1, prefill((3, 30)), 1, 3 + 2, 3 + 2, 8 * 2 + 4 * 3),
        # A decode's lists are all of 8.
        (1, view((1, 30, True)), 1, 4 + 2, 4 + 2, 8 * 6),
    ],
)
def test_an_attention_reads_its_index_lists_and_the_last_layer_its_whole_window(
    spec, replay, step, queries, keys, read, lists
):
    # Window 4, every 3 tokens compressed, the top 2 read, 2 heads of 8 in bf16.
    dims = (2, 8, 4, 3, 2, 0, 0, 0)
    attn = Module("attn", "sparse_attention", dims, "bf16", replay=replay)
    held = dataclasses.replace(attn, dims=(*dims, 8))
    q = queries * 2 * 8
    whole = Work({"bf16": 4 * 2 * 8 * keys}, q * 4 + read * 8 * 2)
    for m, more in (attn, 0), (held, lists):
        priced = _cost([m], step, spec)["roofline.sparse_attention"]
        assert priced == pytest.approx(_module(whole + Work({}, more), spec))


@BOUND
def test_a_dummy_replays_a_tail_of_padding_beside_a_peer_that_finishes_a_prompt(spec):
    # 4 rows of padding, then 1, but for what sees no request; the experts take the
    # peer's one row at least, and the exchange none of the padding.
    moe = Module("experts", "moe", EP2, "fp4", ranks=2, act="fp8", replay=4)
    skips = Module("window", "gemm", (8, 64), replay=4, runs=(True, False, False))
    modules = [*REPLAYED[:3], skips, moe]
    alone = BatchView(
        (RequestShape(1, 1, False),),
        moe_routed_rows=64,
        moe_tokens=40,
        dp_dummy=True,
        group_dummies=3,
    )
    first = _module(gemm(1, 8, 8), spec)
    assert _cost(modules, alone, spec) == {"roofline.gemm": first}
    priced = _cost(modules, dataclasses.replace(alone, group_tail=True), spec)
    assert (
        _cost(modules, dataclasses.replace(alone, group_decodes=True), spec) == priced
    )
    tail = _module(gemm(4, 8, 16), spec) + _module(gemm(1, 8, 32), spec)
    assert priced["roofline.gemm"] == pytest.approx(first + tail)
    # That row's 2 of 8 experts, one a rank, and the busier rank's share of its two
    # routes: 32 wide in and out in bf16, with two 4-byte ids and weights a row.
    load = max_rank_load(1, 2, 8, 2)
    moved = 1632 + load / 2 * (32 * (2 + 2) + 2 * 2 * 4)
    experts = _module(Work({"fp8": 2 * load * (64 + 32) * 32}, moved), spec)
    hop = _module(Work(comm=(Collective(2, 0),)), spec)
    assert priced["roofline.moe"] == pytest.approx(hop + experts + hop)


@BOUND
@pytest.mark.parametrize("peer", ["group_tail", "group_decodes"])
def test_a_rank_that_finishes_no_prompt_replays_padding_beside_such_a_peer(spec, peer):
    # Its own 10 rows, then the padding tail a dummy runs; on neither beside no such
    # peer. A zero fill for the attention runs on that tail alone.
    fill = Module("fill", "replay_launch", (0, 8), replay=4, runs=(False, False, True))
    modules = [
        *REPLAYED[:3],
        dataclasses.replace(REPLAYED[3], runs=(True, False, False)),
    ]
    chunk = prefill((10, 10), output=False)
    first = _module(gemm(10, 8, 8), spec)
    assert _cost([*modules, fill], chunk, spec) == {"roofline.gemm": first}
    priced = _cost([*modules, fill], dataclasses.replace(chunk, **{peer: True}), spec)
    tail = _module(gemm(4, 8, 16), spec) + _module(gemm(1, 8, 32), spec)
    filled = _module(Work({}, 4 * 8 * 2), spec)
    assert priced == pytest.approx(
        {"roofline.gemm": first + tail, "roofline.replay_launch": filled}
    )
    # One that finishes a prompt replays its own tail, whatever its peers run.
    own = prefill((10, 10))
    peers = dataclasses.replace(own, **{peer: True})
    assert _cost([*modules, fill], peers, spec) == _cost(modules, own, spec)


@BOUND
def test_a_dummy_runs_what_its_own_row_runs_with_and_without_a_token_graph(spec):
    # On one row of a dummy: the attention's kernel on neither, its projection where a
    # token graph replays it, the zero fill where none does. All of a decode.
    modules = [
        Module("kernel", "gemm", (8, 8), runs=(True, False, False)),
        Module("proj", "mhc", (4, 8), runs=(True, True, False)),
        Module("fill", "replay_launch", (0, 8), runs=(False, False, True)),
    ]
    dummy = BatchView((RequestShape(1, 1, False),), dp_dummy=True, group_rows=(1, 4096))
    graph = dataclasses.replace(dummy, graph_tokens=4096)
    assert set(_cost(modules, dummy, spec)) == {"roofline.replay_launch"}
    bucket = _cost(modules[1:2], prefill((4096, 4096)), spec)
    assert _cost(modules, graph, spec) == bucket and set(bucket) == {"roofline.mhc"}
    for step in prefill((10, 10)), view((1, 30, True)):
        assert set(_cost(modules, step, spec)) == {"roofline.gemm", "roofline.mhc"}


@BOUND
def test_a_rank_with_no_request_skips_the_same_modules_where_the_step_splits(spec):
    # Each half of the idle rank runs one row, without a token graph, so neither the
    # attention's kernel nor its projection. The rank with requests runs all three.
    modules = [
        Module("kernel", "gemm", (64, 8), layer=0, runs=(True, False, False)),
        Module("proj", "gemm", (32, 8), layer=0, runs=(True, True, False)),
        Module("rest", "gemm", (8, 8), layer=0),
    ]
    split = ((4, 1), (6, 1))
    busy = dataclasses.replace(prefill((10, 10)), dp_rank=0, micro_batch_tokens=split)
    own = prefill((1, 1)).requests
    idle = dataclasses.replace(busy, requests=own, dp_dummy=True, dp_rank=1)
    rest = 2 * _module(gemm(1, 8, 8), spec)
    assert _cost(modules, idle, spec) == {"roofline.tbo": pytest.approx(rest)}
    every = sum(_module(gemm(n, w, 8), spec) for n in (4, 6) for w in (64, 32, 8))
    assert _cost(modules, busy, spec) == {"roofline.tbo": pytest.approx(every)}


@BOUND
def test_a_prefills_token_graph_runs_its_launches_at_the_bucket(spec):
    # 5 tokens in an 8-token graph, a peer's 6 beside: the projection runs on 8 rows
    # and the MoE moves both ranks' 8. The attention, the experts, the LM head and the
    # drafter's KV pass keep the rows of the request.
    head = Module("head", "lm_head", (64, 8))
    moe = Module("experts", "moe", EP_OFF, "fp4", ranks=2)
    attention = dataclasses.replace(REPLAYED[3], replay=0)
    modules = [TARGET, attention, head, moe, DRAFTER[3]]
    eager = dataclasses.replace(prefill((5, 9)), moe_routed_rows=11, moe_tokens=11)
    was = _cost(modules, eager, spec)
    sent = (16 - 11) * (2 * 32 * 2 + 2 * 2 * 4) / 2 / LINK
    assert was["roofline.gemm"] == _module(gemm(5, 8, 8), spec)
    assert _cost(modules, dataclasses.replace(eager, graph_tokens=8), spec) == (
        pytest.approx(
            was
            | {"roofline.gemm": _module(gemm(8, 8, 8), spec)}
            | {"roofline.moe": was["roofline.moe"] + sent}
        )
    )
    # A graph the group fills costs what the same step costs without one.
    full = dataclasses.replace(prefill((8, 9)), moe_routed_rows=16, moe_tokens=16)
    graph = dataclasses.replace(full, graph_tokens=8)
    assert _cost(modules, graph, spec) == pytest.approx(_cost(modules, full, spec))
    # A decoding rank replays it too, and samples every row the graph hands on.
    beside = dataclasses.replace(
        view((1, 30, True)), group_prefills=True, graph_tokens=8
    )
    assert _cost([TARGET, head], beside, spec) == {
        "roofline.gemm": _module(gemm(8, 8, 8), spec),
        "roofline.lm_head": _module(gemm(8, 64, 8), spec),
    }


@BOUND
def test_a_decode_beside_a_prefill_gathers_the_fewest_rows_its_peers_send(spec):
    # One of three peers prefills: it sends a tail of `replay` rows, the others no more
    # than their own. This rank's row is known to route, and one more where a prompt ends.
    moe = Module("experts", "moe", (*EP_OFF[:6], 4, *EP_OFF[7:]), "fp4", ranks=4)
    decode = dataclasses.replace(view((1, 30, True)), moe_routed_rows=41, moe_tokens=41)
    beside = dataclasses.replace(decode, group_prefills=True, group_dummies=3)
    rows = dataclasses.replace(beside, group_rows=(9, 30, 1, 1), dp_rank=2)
    ends = dataclasses.replace(rows, group_tail=True)
    # A layer before the replayed ones gathers every rank's graph.
    before = dataclasses.replace(decode, group_prefills=True, moe_tokens=1)

    def cost(step, replay=0, m=moe):
        return _cost([dataclasses.replace(m, replay=replay)], step, spec)

    for step, bucket, replay, sent, real in (
        (rows, None, 2, 1 + 2 + 2 + 1, 1),
        (ends, None, 2, 1 + 2 + 2 + 1, 2),
        (ends, None, 1, 1 + 1 + 1 + 1, 2),
        (beside, None, 2, 1 + 2 + 1 + 1, 1),
        (beside, 8, 2, 8 + 2 + 2 + 2, 1),
        (beside, 1, 2, 1 + 2 + 1 + 1, 1),
        (before, 8, 0, 4 * 8, 1),
        (before, None, 0, 41, 1),
    ):
        plain = dataclasses.replace(decode, moe_routed_rows=sent, moe_tokens=real)
        step = dataclasses.replace(step, graph_tokens=bucket)
        assert cost(step, replay) == pytest.approx(cost(plain))
    # With no prefilling peer, or under expert parallelism, a replayed layer costs
    # what any other does.
    assert cost(decode, 2) == cost(decode)
    ep = Module("experts", "moe", EP2, "fp4", ranks=2)
    assert cost(ends, 2, ep) == cost(ends, 0, ep)


def test_a_step_the_law_refuses_takes_the_drafters_terms_from_the_roofline():
    batch = linear_view((1, 10, True), rung=4)
    with pytest.raises(CostRefused) as refused:
        backend().price(batch)
    roofline = StepRooflineBackend(machine(1e18), [TARGET, *DRAFTER])
    cost = StepFallbackBackend(backend(), roofline).price(batch)
    alone = roofline.price(batch)

    assert [t.name for t in cost.draft_terms] == [t.name for t in alone.draft_terms]
    assert cost.draft_seconds == alone.draft_seconds > 0
    for term in cost.draft_terms:
        assert term.provenance.refusals == refused.value.declined


@pytest.mark.parametrize("drafted", [False, True], ids=["target", "drafter"])
def test_alone_on_a_producer_a_whole_group_idle_dummy_takes_the_idle_treatment(
    drafted,
):
    # A P/D producer's group of 2, both ranks on a dummy decode row: the
    # roofline prices its target alone and marks it an idle group's step, the
    # drafter, which never proposes there, and its KV pass, which a dummy
    # skips, unpriced; one rank's dummy beside a busy peer, a prefill dummy, and
    # any step off a producer, not marked, a drafter's passes priced, its KV at 0 s.
    from compass.cost.cost import IDLE_DP_GROUP

    modules = [TARGET, *DRAFTER] if drafted else [TARGET]
    one = (RequestShape(1, 1, True),)
    idle = BatchView(
        one, moe_routed_rows=2, moe_tokens=0, dp_dummy=True, group_dummies=2
    )
    target = StepRooflineBackend(machine(1e18), [TARGET]).price(idle)
    alone = StepRooflineBackend(machine(1e18), modules, idle_group=2)
    cost = alone.price(idle)
    assert cost.treatments == (IDLE_DP_GROUP,) and cost.target_seconds > 0
    assert cost.terms == target.terms and cost.draft_terms == ()
    beside = dataclasses.replace(idle, group_dummies=1)
    prefill = BatchView((RequestShape(1, 1, False),), dp_dummy=True, group_dummies=2)
    off = StepRooflineBackend(machine(1e18), modules).price(idle)
    for step in (alone.price(beside), alone.price(prefill), off):
        assert step.treatments == ()
    assert alone.price(beside) == off
    assert bool(off.draft_terms) is drafted
    assert len(off.terms) == len(target.terms) + drafted  # the draft KV pass
    assert off.target_seconds == target.target_seconds


#: A drafter's MoE over a data-parallel group of 2, its block 3 wide: with
#: expert parallelism off, and at EP2, whose dispatch sends the block's rows.
DRAFT_MOE = Module("draft.experts", "moe", EP_OFF, "fp4", ranks=2, draft=3)
DRAFT_MOE_EP2 = Module(
    "draft.experts", "moe", EP2, "fp4", ranks=2, act="fp8", wire=("fp4", "fp8"), draft=3
)


@BOUND
@pytest.mark.parametrize("moe", [DRAFT_MOE, DRAFT_MOE_EP2], ids=["ep-off", "ep2"])
def test_a_block_drafters_moe_over_a_dp_group_gathers_the_groups_batch(spec, moe):
    # This rank decodes two rows of 4 tokens in a group of 2 whose running
    # batch is 4, the group's real tokens 12 (three rows): the drafter's MoE
    # gathers 2 ranks x 4 blocks x 3 = 24 rows, the 3 rows' blocks real, as
    # the same MoE on this rank's two blocks with that gather.
    rows = (RequestShape(4, 9, True),) * 2
    step = BatchView(rows, moe_routed_rows=8, moe_tokens=12, draft_group_bs=4)
    block = (RequestShape(3, 12, True),) * 2
    alone = dataclasses.replace(moe, draft=0)

    def drafted(step):
        cost = StepRooflineBackend(spec, [moe]).price(step)
        return {t.name: t.seconds for t in cost.draft_terms}["draft roofline.moe"]

    gathered = BatchView(block, moe_routed_rows=24, moe_tokens=9)
    priced = _cost([alone], gathered, spec)["roofline.moe"]
    assert drafted(step) == pytest.approx(priced)
    # A prefilling peer: the gather's height alike, every row taken to route,
    # whatever real tokens the step states.
    mixed = BatchView(
        rows, moe_routed_rows=8, moe_tokens=20, group_prefills=True, draft_group_bs=4
    )
    every = _cost([alone], BatchView(block, moe_routed_rows=24), spec)["roofline.moe"]
    assert drafted(mixed) == pytest.approx(every)
    assert every >= priced
    # With no group batch stated the drafter's MoE is refused, by name.
    with pytest.raises(CostRefused, match="2 data-parallel ranks, and no moe_rows"):
        drafted(BatchView(rows, moe_routed_rows=8, moe_tokens=12))


def test_a_block_drafters_batch_view_states_the_groups_running_batch():
    # Two ranks decode 3 and 2 tokens at a running batch of 4, 8 tokens a rank
    # in the graph: a block drafter pads its pass to the batch, not the
    # tokens; an MTP one states its own gather instead.
    r = runner(None, dp_size=2)
    sync = SimpleNamespace(
        scheduled_tokens_per_dp_rank=torch.tensor([3, 2]),
        ub_tokens_across_dp=None,
        any_rank_needs_eager=False,
        max_final_requests_across_dp=0,
    )
    mode = SimpleNamespace(
        sync=sync,
        is_prefill=False,
        tbo_collective_active=False,
        running_tokens_are_unified=True,
        prefill_token_graph=False,
        running_tokens=8,
        use_cudagraph=True,
        running_bs=4,
        max_seqlen_q=2,
    )
    r.drafter = SimpleNamespace(is_block_drafter=True, mtp_k=5)
    view = projection.batch_view(decode(3), mode, r)
    assert (view.draft_group_bs, view.draft_moe_routed_rows) == (4, None)
    r.drafter = SimpleNamespace(is_block_drafter=False, mtp_k=1)
    view = projection.batch_view(decode(3), mode, r)
    assert view.draft_group_bs is None and view.draft_moe_routed_rows is not None
    r.drafter = None
    assert projection.batch_view(decode(3), mode, r).draft_group_bs is None


BUILD = """
import json, sys
root, ep = sys.argv[1], sys.argv[2] == "1"
from compass.engines.atom.run.modules import _build
args = ["--kv_cache_dtype", "bf16", "--index-cache-dtype", "fp8", "--method",
        "dspark", "--num-speculative-tokens", "5"]
args += ["--enable-expert-parallel"] * ep
config, tree = _build(root + "/model", 4, args, "gfx1250", root)
from compass.pricing import BatchView, RequestShape
from compass.pricing.roofline.step_roofline import StepRooflineBackend
from compass.engines.atom.run.modules import drafter, walk
from compass.engines.atom.runner.overrides import FactoriesOnMeta
from compass.cost.spec import MachineSpec
held = set(config.compilation_config.static_forward_context)
draft = drafter(config)
kept = set(config.compilation_config.static_forward_context) == held
with FactoriesOnMeta():  # ATOM builds its own drafter next, of the same names
    type(draft)(config)
modules = walk(tree, draft)
spec = MachineSpec.from_mapping(json.loads(open(sys.argv[3]).read()))
roofline = StepRooflineBackend(spec, modules)
verify = RequestShape(6, 4096, True)
steps = {
    "verify-1": BatchView((verify,), produces_output=True),
    "verify-16": BatchView((verify,) * 16, produces_output=True),
    "prefill": BatchView((RequestShape(4096, 4096, False),), produces_output=True),
    "middle": BatchView((RequestShape(4096, 4096, False),), produces_output=False),
    "cached": BatchView((RequestShape(4096, 8192, False),), produces_output=True),
}
priced = {}
for name, step in steps.items():
    cost = roofline.price(step)
    priced[name] = [{t.name: t.seconds for t in terms}
                    for terms in (cost.terms, cost.draft_terms)]
found = [[m.draft, m.replay, m.kind, m.dims, m.fmt, m.act] for m in modules]
logits = [m.name for m in modules if m.logits]
last = [[m.name, m.replay] for m in modules if m.layer == 39 and not m.draft]
ends = [[m.dims, m.layer] for m in modules if m.name == "layers.39.streams"]
config.kv_cache_dtype = "fp8"  # the recipes' pool: fp8 rows, its window fp8
fp8 = [[m.kind, m.fmt, m.act] for m in walk(tree, draft)]
pools = {"bf16": modules, "fp8": walk(tree, draft)}
writes = {pool: sorted([m.draft, *m.dims, *m.write, m.kernels, m.replay] for m in walked
                       if m.kind == "window_write") for pool, walked in pools.items()}
normed = {pool: [m.write[0] for m in walked if m.kind == "norm" and any(m.write)]
          for pool, walked in pools.items()}
fp8_steps = StepRooflineBackend(spec, walk(tree, draft))
fp8_priced = {name: fp8_steps.price(step).seconds for name, step in steps.items()}
rotary, rotations, backs, lists, padded, zeros = {}, {}, {}, {}, {}, {}
for case, pool, fused, draft_kv in [
    ("bf16", "bf16", 0, "bf16"), ("bf16-fused", "bf16", 1, "bf16"),
    ("fp4", "fp4", 0, "bf16"), ("fp4-draft", "fp4", 0, "fp8"),
    ("fp8", "fp8", 0, "bf16"), ("fp8-fused", "fp8", 1, "bf16"),
    ("fp8-draft", "fp8", 0, "fp8"), ("bf16-out", "bf16", 0, "bf16")]:
    # gfx950 sets `fused_attn` at every pool.
    config.kv_cache_dtype, config.dspark.draft_kv_dtype = pool, draft_kv
    for m in tree.modules():
        if hasattr(m, "fused_attn"):
            m.fused_attn = bool(fused)
    for m in (*tree.modules(), *draft.modules()):
        if hasattr(m, "wo_a"):  # as where aiter has no group-32 GEMM for it
            m.wo_a.runs_bf16 = case == "bf16-out"
    mods = walk(tree, draft)
    prices = StepRooflineBackend(spec, mods)
    rotations[case] = [[m.draft, m.replay, m.dims, m.write, m.launches]
                       for m in mods if m.kind == "rotary"]
    backs[case] = [[m.draft, m.replay, m.dims] for m in mods if m.kind == "hc_mix"]
    zeros[case] = [[m.name, m.kind, m.dims, m.layer, m.runs, m.replay, m.kernels]
                   for m in mods if m.kind == "replay_launch"]
    padded[case] = [m.name for m in mods
                    if m.replay and m.runs[2] and not m.draft]
    lists[case] = [[m.layer, m.replay, m.kernels, *m.dims] for m in mods
                   if m.kind == "launch" and m.dims]
    rotary[case] = {}
    for name, step in steps.items():
        cost = prices.price(step)
        rotary[case][name] = {t.name: t.seconds for t in (*cost.terms, *cost.draft_terms)
                              if t.name.endswith((".rotary", ".window_write", ".hc_mix"))}
config.kv_cache_dtype = "fp16"  # a pool format the walk does not price
other = [m.name for m in walk(tree, draft) if m.kind == "unclassified"]
tails = {}
for on in True, False:
    for m in tree.modules():
        if hasattr(m, "hc_fuse_quant"):
            m.hc_fuse_quant = on
    tails[str(on)] = [m.dims for m in walk(tree) if m.name == "replay.tail"]
print(json.dumps({"kept": kept, "modules": found, "priced": priced, "fp8": fp8,
                  "fp8_priced": fp8_priced, "other": other, "logits": logits, "last": last,
                  "writes": writes, "normed": normed, "rotary": rotary,
                  "rotations": rotations, "backs": backs, "lists": lists, "tails": tails,
                  "padded": padded, "zeros": zeros, "ends": ends}))
"""


def _printed(script, root, *argv):
    """What `script` prints as JSON, run in its own process on the V4.1 config."""
    (root / "model").mkdir(exist_ok=True)
    (root / "model" / "config.json").write_bytes(CONFIG.read_bytes())
    env = {k: v for k, v in os.environ.items() if k != "ATOM_DP_LM_HEAD_MODE"}
    done = subprocess.run(
        [sys.executable, "-c", script, str(root), *map(str, argv)],
        capture_output=True,
        text=True,
        check=False,
        timeout=900,
        cwd=TREE,
        env={**env, "PYTHONPATH": str(TREE)},
    )
    assert done.returncode == 0, done.stderr[-4000:]
    return json.loads(done.stdout.splitlines()[-1])


@pytest.fixture(scope="module", params=[False, True], ids=["ep-off", "ep4"])
def built(request, tmp_path_factory):
    root = tmp_path_factory.mktemp("v41")
    return request.param, _printed(BUILD, root, int(request.param), MI455)


def test_the_v41_flash_tp4_dspark_build_classifies_every_module(built):
    ep, done = built
    found = collections.Counter(
        (draft, replay, kind, tuple(dims), fmt, act)
        for draft, replay, kind, dims, fmt, act in done["modules"]
    )
    # Each module kind's count, the experts' by their first four dims.
    counted = collections.Counter()
    for (draft, replay, kind, dims, *_), n in found.items():
        counted[draft, replay, kind, dims[:4] if kind == "moe" else dims] += n
    attention = {k[1:]: n for k, n in counted.items() if k[2] == "sparse_attention"}
    owner = (512, 32, 128)
    moe = (384, 96, 6, 2304) if ep else (384, 384, 6, 640)
    draft_moe = (128, 32, 3, 2304) if ep else (128, 128, 3, 640)
    latents = ("gemm", (1792, 5120), "fp8", "fp8")

    assert done["kept"]
    assert not [m for m in found if m[2] == "unclassified"]
    # Under an fp8 pool every module classifies, the attention reading it
    # with an fp8 Q and the draft its fp8 window; under a format it does not
    # price the attention is refused, by name.
    fp8 = collections.Counter(tuple(m[:2]) for m in done["fp8"])
    assert not [m for m in fp8 if m[0] == "unclassified"]
    acts = {m[2] for m in done["fp8"] if m[0] == "sparse_attention"}
    assert fp8["sparse_attention", "fp8"] == sum(attention.values())
    assert acts == {"fp8"}
    assert fp8["block_attention", "fp8"] == 3
    assert not fp8["sparse_attention", "bf16"]
    assert done["other"] == [
        "Attention at layers.0.attn",
        "DraftAttention at drafter.mtp.0.attn",
    ]
    # Two mixes a block: the first decoder layer's first on every row, the rest of
    # the decoder's on the window, the last layer's second on its last row.
    assert counted[0, 0, "mhc", (4, 5120)] == 2 * 20 + 1
    assert counted[0, 128, "mhc", (4, 5120)] == 2 * 19
    assert counted[0, 1, "mhc", (4, 5120)] == 1
    # The last layer stores the KV of the window: its first mix, its Q and KV
    # projection, norms and rotation run there before it drops to its last row, as
    # does the mean the draft taps before it.
    last = {name.partition("layers.39.")[2]: rows for name, rows in done["last"]}
    whole = {n for n, rows in last.items() if rows == 128}
    assert whole == {"attn_hc", "tap"} | {
        f"attn.{n}" for n in ("wqkv_a", "qk_norm", "rotary_emb", "window_write")
    }
    assert {last[n] for n in last.keys() - whole} == {1} and "attn.wq_b" in last
    # Window-only layers 0 and 1; the ratio-2 encoder, layers 2, 8 and 14
    # choosing the top 512 for the rest; layer 20 choosing for the decoder,
    # which chooses again at 24, 28, 32 and 36 among 2048 blocks of 8.
    assert attention == {
        (0, "sparse_attention", (16, 512, 128, 0, 0, 0, 0, 0, 4)): 2,
        (0, "sparse_attention", (16, 512, 128, 2, 512, 0, 0, 0, 4)): 15,
        (0, "sparse_attention", (16, 512, 128, 2, *owner, 0, 4)): 3,
        (128, "sparse_attention", (16, 512, 128, 1, *owner, 0, 4)): 1,
        (128, "sparse_attention", (16, 512, 128, 1, *owner, 16384, 4)): 4,
        (128, "sparse_attention", (16, 512, 128, 1, 512, 0, 0, 0, 4)): 14,
        (1, "sparse_attention", (16, 512, 128, 1, 512, 0, 0, 0, 4)): 1,
    }
    # Each layer writes its ring of 128 + 5 rows, of 512 bf16 values, or fp8
    # bytes and a scale a 32, in its rotation's launch on a decode; the drafter its
    # three stages', a launch each at bf16, in its rotation's at fp8. A prefill
    # replays the decoder, its last layer too, on the 128 rows its window keeps.
    kv_pass = [CONTEXT, 3 * 1024, 133, 0, 0, 3, 128]
    for pool, row, apart in ("bf16", 1024, [kv_pass]), ("fp8", 512 + 16, []):
        each = [[0, row, 133, row, 0, 1, n] for n in [0] * 20 + [128] * 20]
        assert done["writes"][pool] == sorted([*apart, *each])
    # No norm writes it: the rotation runs after it, or in the norms' own launch.
    assert done["normed"] == {"bf16": [], "fp8": []}
    # The compressing layers write index keys from every row, at fp8.
    assert found[0, 0, "index_keys", (128, 512, 2), "fp8", "bf16"] == 3
    assert found[0, 0, "index_keys", (128, 512, 1), "fp8", "bf16"] == 1
    # The target's, whatever rows they run on.
    target = collections.Counter()
    for (draft, _, kind, dims), n in counted.items():
        if not draft:
            target[kind, dims] += n
    # The native group-32 linears read fp8: the Q and KV latents' GEMM.
    assert sum(n for k, n in found.items() if k[0] == 0 and k[2:] == latents) == 40
    assert target["moe", moe] == 40
    # A launch routes each layer, fused with its placement or not, and each draft stage.
    assert target["launch", ()] == 40 and counted[5, 0, "launch", ()] == 3
    # Each layer's Q and KV norms in one launch, and the final norm: the
    # block's run in its mixes, the compressor's and the indexer's in theirs.
    assert {k[1]: n for k, n in target.items() if k[0] == "norm"} == {
        (1792, 1280): 40,
        (5120,): 1,
    }
    assert not target["gemm", (128, 512)]
    # Its stack ends by collapsing its streams at the last seam's mix
    # (`SinglePassHCState.collapse`): it holds no `hc_head` before its norm.
    assert not [k for k in target if k[0] == "hc_head"]
    # The final norm runs in `compute_logits` alone, as V4's.
    assert done["logits"] == ["norm"]
    # The drafter: three stages over blocks of 5 attending the window, the
    # LM head and the sampler on a quarter of the vocabulary, and its KV pass
    # on the target's rows, on a replayed prefill's window as the decoder.
    assert counted[5, 0, "mhc", (4, 5120)] == 6
    assert counted[5, 0, "moe", draft_moe] == 3
    assert found[5, 0, "block_attention", (16, 512, 128), "bf16", "bf16"] == 3
    assert found[5, 0, "markov", (32320, 256, 5), "bf16", "bf16"] == 1
    assert found[5, 0, "gemm", (32320, 5120), "bf16", "bf16"] == 1
    assert found[CONTEXT, 128, "gemm", (1536, 5120), "fp8", "fp8"] == 1
    assert found[CONTEXT, 128, "gemm", (5120, 15360), "fp8", "fp8"] == 1
    assert found[CONTEXT, 128, "norm", (5120,), "bf16", "bf16"] == 1


def test_the_v41_flash_tp4_dspark_steps_price_target_and_draft_apart(built):
    _, done = built
    priced = done["priced"]
    target = {name: sum(terms[0].values()) for name, terms in priced.items()}
    draft = {name: sum(terms[1].values()) for name, terms in priced.items()}

    for terms, drafts in priced.values():
        assert all(n.startswith(("roofline.", "draft_kv roofline.")) for n in terms)
        assert drafts and all(n.startswith("draft roofline.") for n in drafts)
    # A step that samples writes the drafter's KV in the target's time: its
    # projections, its norms and its rotation.
    for name in ("verify-1", "verify-16", "prefill"):
        kv = {n: s for n, s in priced[name][0].items() if n.startswith("draft_kv ")}
        kinds = {"gemm", "norm", "rotary", "window_write"}
        assert set(kv) == {f"draft_kv roofline.{kind}" for kind in kinds}
        assert min(kv.values()) > 0
    assert not [n for n in priced["middle"][0] if n.startswith("draft_kv ")]
    # A prefill launches a window write a layer, a decode's rotation writes it.
    spec = MachineSpec.from_mapping(json.loads(MI455.read_text()))
    assert priced["prefill"][0]["roofline.window_write"] == pytest.approx(
        40 * _module(Work(), spec)
    )
    assert not any("window_write" in n for n in priced["verify-1"][0] if n[0] == "r")
    assert 0 < target["verify-1"] < target["verify-16"]
    assert 0 < draft["verify-1"] < draft["verify-16"]
    # A middle chunk stops at the first decoder layer's compression: no
    # decoder, no LM head and no draft.
    assert target["middle"] < target["prefill"]
    assert "roofline.lm_head" not in priced["middle"][0]
    assert draft["middle"] == 0 < draft["prefill"]
    # An fp8 pool reads each KV entry at half bf16's bytes: no step costs more.
    for name, seconds in done["fp8_priced"].items():
        assert 0 < seconds <= target[name] + draft[name]


#: The layers that start an index group of V4.1-Flash, each with its group's layers,
#: compression ratio and top k.
GROUPS = {0: (2, 0, 0), **dict.fromkeys((2, 8, 14), (6, 2, 512))}
GROUPS |= dict.fromkeys((20, 24, 28, 32, 36), (4, 1, 512))


@pytest.mark.parametrize("case, size", [("bf16", 0), ("fp8", 4), ("fp4", 8)])
def test_a_v41_group_of_layers_builds_its_index_lists_once(built, case, size):
    """A list a layer in a bf16 pool, one in all beside an fp8 window, its entries
    int32, or int64 where a bf16 Q attends an fp4 pool. The first launches twice, the
    step's pointers before its lists."""
    groups = [
        (0 if layer < 20 else 128, 1 + (not layer), ratio, top, size or 4 * layers)
        for layer, (layers, ratio, top) in GROUPS.items()
    ]
    step = max(size, 4)
    found = [[*g[:4], 128, g[4], step] for g in groups]
    assert built[1]["lists"][case] == [[n, *g] for n, g in zip(GROUPS, found)]

    spec = machine(1e18)
    modules = [
        Module("lists", "launch", tuple(dims), replay=replay, kernels=kernels)
        for _, replay, kernels, *dims in built[1]["lists"][case]
    ]

    def build(rows, tail, launches, ratio, top, size):
        """The ids of the compressed entries selected, read, and those entries and the
        window rows cached before the step in each list, and the rows it brings, all of
        a replayed tail's, in int32."""
        moved = 0
        for query, context in rows:
            at = range(context - query + 1, context + 1)
            own = [min(i + 1, 128) for i in range(query)]
            picked = sum(min(p // ratio, top) for p in at) if ratio else 0
            cached = 0 if tail else sum(min(p, 128) for p in at) - sum(own)
            moved += 4 * picked + size * (picked + cached) + 4 * sum(own)
        return _module(Work({}, moved, launches=launches - 1), spec)

    for rows, output in (
        ([(4096, 4096)], True),
        ([(4096, 8192)], True),
        ([(4096, 8192)], False),
        ([(100, 4096), (4096, 8192)], True),
    ):
        every = sum(build(rows, *g) for g in groups if not g[0])
        # The decoder's groups, on the last rows a finished prompt replays.
        last = [(min(128, *(q for q, _ in rows)), min(c for _, c in rows))]
        tail = sum(build(last, *g) for g in groups if g[0])
        priced = _cost(modules, prefill(*rows, output=output), spec)
        assert priced == pytest.approx({"roofline.launch": every + output * tail})
    # A decode's 6 rows list 128 window rows and 512 selected entries each, 768 and
    # 3072: the window's once a step, in the first launches, or in int64 beside the
    # entries of each group, whose ids are read in int32.
    first, later = 768 * 4, 3072 * (4 + 4)
    if size == 8:
        first, later = 768 * 8, 3072 * 4 + (3072 + 768) * 8
    first = _module(Work({}, first, launches=1), spec)
    decode = _cost(modules, view((6, 4096, True)), spec)["roofline.launch"]
    assert decode == pytest.approx(first + 8 * _module(Work({}, later), spec))


@pytest.mark.parametrize("case", ["bf16", "fp4", "fp8-fused"])
def test_a_dummys_tail_runs_all_of_its_layers_but_the_attention(built, case):
    """ATOM's `v41_attention` returns before the attention's first launch on a step of
    no request, its output zeroed. The mixes around it and the FFN run on the padding,
    the gathers of its rows, residual and position, and the reduction of its streams.
    Layer 20's first mix runs on the full rows.
    """
    ffn = ("gate", "experts", "experts.topk", "shared_experts")
    ffn += ("shared_experts.gate_up_proj", "shared_experts.w2")
    parts = ("", ".attn_hc", ".attn.zeros", *(f".ffn.{n}" for n in ffn))
    runs = {f"layers.{i}{part}" for i in range(20, 40) for part in parts}
    runs |= {"replay.tail", "replay.residual", "replay.positions", "layers.39.streams"}
    assert set(built[1]["padded"][case]) == runs - {"layers.20.attn_hc"}


#: The launches a prefill that replays its decoder runs alone.
KIND = "replay_launch"

#: Bytes a token of a rotation's launch, 16 heads of 512, 64 of them rope lanes. Q:
#: those lanes read and written in bf16, or all of an MXFP8 Q read in bf16 and
#: written in fp8; and the KV row, read in bf16 and written at the window's format.
Q_BF16, Q_FP8 = 16 * 64 * 4, 16 * 512 * 3
KV_BF16, KV_FP8 = 512 * 4, 512 * 3


@pytest.mark.parametrize(
    "case, pool, query, block",
    [
        ("bf16", "bf16", Q_BF16, Q_BF16),
        ("bf16-fused", "bf16", Q_BF16, Q_BF16),
        ("fp4", "fp4", Q_BF16, Q_BF16),
        ("fp4-draft", "fp4", Q_BF16, Q_FP8),  # `draft_kv_dtype` of fp8
        ("fp8", "fp8", Q_FP8, Q_BF16),
        ("fp8-fused", "fp8", 0, Q_BF16),  # in the norms' launch
        ("fp8-draft", "fp8", Q_FP8, Q_FP8),
        ("bf16-out", "bf16", Q_BF16, Q_BF16),
    ],
)
def test_a_v41_layer_rotates_in_its_own_launch_but_where_its_norms_do(
    built, case, pool, query, block
):
    spec = MachineSpec.from_mapping(json.loads(MI455.read_text()))
    priced = built[1]["rotary"][case]
    # The KV row's elements read, then those written in fp8. Beside an fp4 pool a
    # bf16 Q's prefill attends a bf16 copy of the row its window stores in fp8.
    row = 1 if pool == "bf16" else 2
    copy = 512 * 2 if pool == "fp4" else 0
    writes = [query, query + copy]
    target = [[0, n, [512] * row, writes, []] for n in [0] * 20 + [128] * 19]
    last = [0, 128, [512] * row, [query, copy], [0, 1, 1]]
    drafter = [[5, 0, [512] * (2 if block == Q_FP8 else 1), [block, block], []]] * 3
    tail = [CONTEXT, 128, [3 * 512] * row, [0, 0], []]
    found = [*drafter, tail] + [*target, last] * bool(query)
    assert sorted(built[1]["rotations"][case]) == sorted(found)

    def launch(tokens, width, more=0):
        return _module(Work({}, tokens * width, launches=more), spec)

    # A decode of 16 requests of 6 tokens: a launch in each of the target's 40
    # layers, which writes its window: none is apart.
    kv = KV_BF16 if pool == "bf16" else KV_FP8
    decode = query and 40 * launch(16 * 6, query + kv)
    assert priced["verify-16"].get("roofline.rotary", 0) == pytest.approx(decode)
    assert "roofline.window_write" not in priced["verify-16"]
    # A prefill of 4096, over a cached prefix or none, replays its decoder on 128
    # rows, where the last layer rotates its one query apart from the KV it stores.
    encoder = query and 20 * launch(4096, query + copy + kv)
    decoder = query and 19 * launch(128, query + copy + kv) + launch(128, copy + kv, 1)
    for step, seconds in {
        "prefill": encoder + decoder,
        "cached": encoder + decoder,
        "middle": encoder,
    }.items():
        assert priced[step].get("roofline.rotary", 0) == pytest.approx(seconds)


@pytest.mark.parametrize(
    "case", ["bf16", "bf16-fused", "fp4", "fp8", "fp8-fused", "bf16-out"]
)
def test_a_v41_layer_rotates_its_output_back_in_a_launch_but_where_fused(built, case):
    """On the rows `wo_a` runs on: all 16 heads of 512, bf16 to the fp8 it reads, or
    their rope lanes in place where it runs in bf16; none for a target's layer whose
    attention's kernel does it. The streams' reductions are of the same kind, 4 copies
    and the row owed to one: on the rows the last layer hands on, on the window's
    before each of the 3 layers the draft taps, and on the draft's own; and so is the
    launch that writes a request's 5 rows' 4 streams and fp32 pre-mix, the lists the
    block reads of its windows and itself, on this arch, and the decode of its 3 windows
    of 133 rows in fp8, 528 bytes each, to bf16's 1,024."""
    spec = MachineSpec.from_mapping(json.loads(MI455.read_text()))
    dims = [16 * 64] * 2 if case == "bf16-out" else [16 * 512, 16 * 256]
    layers = [[0, 0, dims]] * 20 + [[0, 1, dims]] + [[0, 128, dims]] * 19
    fused = case == "fp8-fused"
    mean = [5 * 5120, 5120]
    found = layers * (not fused) + [[0, 1, mean]] + [[0, 128, mean]] * 3
    found += [[5, 0, dims]] * 3 + [[5, 0, mean], [5, 0, [5120, 5 * 4 * 5122, 1]]]
    before = [[4, 20, 1], [4, 2 * 35, 1]]  # two bytes each
    before += [[399 * 264, 399 * 512, 1]] * (case[:4] != "bf16")
    found += [[5, 0, d] for d in before]
    assert sorted(built[1]["backs"][case]) == sorted(found)

    def back(rows):
        width = Q_BF16 if case == "bf16-out" else Q_FP8
        return _module(Work({}, rows * width), spec)

    def reduced(rows):
        return rows and _module(Work({}, rows * 2 * 6 * 5120), spec)

    def state(requests):
        own = (5120, 5 * 4 * 5122), *(d[:2] for d in before)
        return sum(_module(Work({}, requests * 2 * sum(d)), spec) for d in own)

    priced = built[1]["rotary"][case]
    for step, target, blocks, rows, tapped in (
        ("verify-16", 40 * back(16 * 6), 16, 16 * 6, 16 * 6),
        ("prefill", 20 * back(4096) + 19 * back(128) + back(1), 1, 1, 128),
        ("middle", 20 * back(4096), 0, 0, 0),
    ):
        got = [priced[step].get(f"{n}roofline.hc_mix", 0) for n in ("", "draft ")]
        drafts = blocks and 3 * back(blocks * 5) + reduced(blocks * 5) + state(blocks)
        means = reduced(rows) + 3 * reduced(tapped)
        assert got == pytest.approx([target * (not fused) + means, drafts])


def test_a_v41_prefill_that_finishes_a_prompt_gathers_the_rows_it_replays(built):
    spec = MachineSpec.from_mapping(json.loads(MI455.read_text()))
    # A window row: its normed values in bf16 and in fp8, a scale each 32, and its
    # 4 residual copies. Of the last row Q's 1280 values in fp8, the 4 copies, its
    # position and its pointers; the scans of the window's and that row's own pointers,
    # and its lists. The output: zeros on every row, then that row.
    tail = 5120 + 5120 // 2 + 5120 // 64 + 4 * 5120
    moves = [(128, tail, tail), (1, 640, 640), (1, 4 * 5120, 4 * 5120)]
    moves += [(1, 0, 0)] * 4 + [(128, 0, 0), (1, 5120, 5120)]
    found = [(n, *dims) for _, n, kind, dims, *_ in built[1]["modules"] if kind == KIND]
    # On padding alone, each attention's zeros and the forward's output zeroed again,
    # its bytes counted above.
    idle = [(0, 0, 5120)] * 20 + [(128, 0, 5120)] * 19 + [(1, 0, 5120), (0, 0, 0)]
    assert sorted(found) == sorted([*moves, (0, 0, 5120), *idle])
    # A chunk that finishes no prompt zeroes its output alone.
    zeros = _module(Work({}, 4096 * 2 * 5120), spec)
    gathers = sum(_module(Work({}, n * 2 * (r + w)), spec) for n, r, w in moves)
    replays = {"middle": zeros, **dict.fromkeys(("prefill", "cached"), zeros + gathers)}
    for step, (terms, _) in built[1]["priced"].items():
        assert terms.get(f"roofline.{KIND}", 0) == pytest.approx(replays.get(step, 0))


@pytest.mark.parametrize("case", ["bf16", "fp8-fused"])
def test_an_idle_rank_zeroes_its_outputs_in_each_half_of_a_split_prefill(built, case):
    # In each half: one row of 5120 bf16 values for each of 40 attentions, and the
    # forward's output again, past the last layer. No gather, and no launch of a graph.
    spec = MachineSpec.from_mapping(json.loads(MI355X.read_text()))
    modules = [
        Module(name, kind, tuple(dims), layer=n, runs=tuple(runs), replay=r, kernels=k)
        for name, kind, dims, n, runs, r, k in built[1]["zeros"][case]
    ]
    assert sorted(m.layer for m in modules if m.layer >= 0) == list(range(41))
    split = ((4096, 1), (4096, 1))
    busy = dataclasses.replace(
        prefill((8192, 8192)), dp_rank=0, micro_batch_tokens=split
    )
    own = prefill((1, 1)).requests
    idle = dataclasses.replace(busy, requests=own, dp_dummy=True, dp_rank=1)
    half = 40 * _module(Work({}, 5120 * 2), spec) + _module(Work({}, 0), spec)
    assert _cost(modules, idle, spec) == {"roofline.tbo": pytest.approx(2 * half)}
    assert _cost(modules, busy, spec) == {"roofline.tbo": 0}


def test_a_split_prefill_reduces_its_streams_after_its_last_exchange(built):
    # Each half's 4096 rows of 4 streams and the row owed to one, to one, once its own
    # exchange is done: the first half's beside the second's exchange, which takes longer.
    spec = MachineSpec.from_mapping(json.loads(MI355X.read_text()))
    [(dims, layer)] = built[1]["ends"]
    last = [
        Module("mix", "hc_mix", (1 << 20, 0), layer=39),
        Module("experts", "moe", (8, 8, 2, 16, 5120, *EP_OFF[5:]), ranks=2, layer=39),
    ]
    streams = Module("streams", "hc_mix", tuple(dims), layer=layer)
    split = dataclasses.replace(
        prefill((8192, 8192)),
        moe_routed_rows=16384,
        micro_batch_tokens=((4096,) * 2,) * 2,
    )
    without, whole = (_cost(m, split, spec) for m in (last, [*last, streams]))
    one = _module(Work({}, 4096 * 2 * 6 * 5120), spec)
    assert whole["roofline.tbo"] - without["roofline.tbo"] == pytest.approx(one)


def test_a_v41_build_whose_first_mix_quantizes_nothing_gathers_no_fp8_rows(built):
    # Its bf16 values and its 4 residual copies; else the fp8 rows and scales too.
    fp8 = 5120 // 2 + 5120 // 64
    assert built[1]["tails"] == {"True": [[25600 + fp8] * 2], "False": [[25600] * 2]}


def test_a_step_that_replays_no_decoder_launches_none_of_its_gathers():
    spec = machine(1e18)
    lists = Module("lists", "launch", (1, 2, 4, 8, 4))
    zeros = Module("zeros", KIND, (0, 1 << 20))
    modules = [TARGET, lists, Module("rows", KIND, (8, 8), replay=4), zeros]
    step, rows = prefill((6, 6)), _module(Work({}, 4 * 2 * 16), spec)
    zeroed = _module(Work({}, 6 * 2 << 20), spec)
    for other, builds, seconds in (
        (step, True, zeroed + rows),
        (prefill((6, 6), output=False), True, zeroed),
        # Of a dummy, the output alone: its attention sees no request.
        (dataclasses.replace(step, dp_dummy=True), False, zeroed),
        (view((6, 30, True)), True, 0),
        (dataclasses.replace(step, micro_batch_tokens=((3,), (3,))), True, 0),
    ):
        priced = _cost(modules, other, spec)
        assert ("roofline.launch" in priced) == builds
        assert priced.get(f"roofline.{KIND}", 0) == pytest.approx(seconds)


#: V4.1-Flash as its recipe serves it at DP4 on MI355X (`--enable-dp-attention
#: -tp 4 --enable-expert-parallel`: four ranks, each at TP 1, EP4), built on
#: gfx950's meta device, its walk's LM heads as JSON, under ATOM's default
#: `ATOM_DP_LM_HEAD_MODE`, and every layer's attention over an fp4 pool.
DEP4 = """
import json, os, sys
root = sys.argv[1]
from compass.engines.atom.run.modules import _build
args = ["--kv_cache_dtype", "bf16", "--index-cache-dtype", "fp8",
        "--enable-dp-attention", "--enable-expert-parallel"]
config, tree = _build(root + "/model", 4, args, "gfx950", root)
from compass.engines.atom.run.modules import walk
heads = [[m.name, m.dims, m.fmt, m.ranks] for m in walk(tree) if m.kind == "lm_head"]
config.kv_cache_dtype, a8w4 = "fp4", {}
for mode in "auto", "off":
    os.environ["ATOM_DSV41_A8W4_ATTN"] = mode
    a8w4[mode] = [[[m.dims, m.write] for m in walk(tree) if m.kind == "rotary"],
                  [m.act for m in walk(tree) if m.kind == "sparse_attention"],
                  [m.dims[-1] for m in walk(tree) if m.kind == "launch" and m.dims],
                  [[m.dims, m.runs] for m in walk(tree) if m.kind == "replay_launch"
                   and m.dims[0] and m.name.startswith("layers.")]]
from atom.config import CUDAGraphMode
config.compilation_config.cudagraph_mode = CUDAGraphMode.TR_HYBRID
tree.layers[20].engram, tree.layers[14].engram = tree.layers[14].engram, None
engrams = [[m.name, m.kind, m.dims, m.runs, m.replay] for m in walk(tree)
           if ".engram" in m.name]
print(json.dumps({"dp": config.parallel_config.data_parallel_size, "heads": heads,
                  "a8w4": a8w4, "engrams": engrams}))
"""


@pytest.fixture(scope="module")
def dep4(tmp_path_factory):
    return _printed(DEP4, tmp_path_factory.mktemp("dep4"))


def test_a_v41_layer_over_an_fp4_pool_takes_atoms_choice_of_q(dep4):
    # MI355X runs A8W4, an MXFP8 Q, unless it is switched off; then a bf16 Q, whose
    # prefill attends a bf16 copy of the KV row, on each of its 40 layers; the last
    # rotates its one query apart. At TP 1 a rank holds all 64 heads.
    # A8W4 lists its entries in int32, the bf16 Q's attention in int64.
    # No layer copies the residual, an Engram's result or an attention's output.
    for mode, act, query, copy, entry in (
        ("auto", "fp8", 4 * Q_FP8, 0, 4),
        ("off", "bf16", 4 * Q_BF16, 512 * 2, 8),
    ):
        rotary, acts, lists, copies = dep4["a8w4"][mode]
        assert acts == [act] * 40 and lists == [entry] * 9 and copies == []
        assert rotary[:-1] == [[[512] * 2, [query, query + copy]]] * 39
        assert rotary[-1] == [[512] * 2, [query, copy]]


def test_an_engram_before_the_decoder_runs_on_every_row_outside_its_graph(dep4):
    # Layer 20's, moved from layer 14: its lookup alone, on every row.
    found = {name: replay for name, *_, replay in dep4["engrams"]}
    assert found == {f"layers.{n}.engram.wkv": 0 for n in (1, 20)}


@BOUND
def test_no_step_copies_what_an_engram_returns(dep4, spec):
    # A rank with a request runs the lookups. An idle one runs nothing for an Engram:
    # its price is the projection's alone, on its row or on its token graph's.
    engrams = [
        Module(name, kind, tuple(dims), runs=tuple(runs), replay=replay)
        for name, kind, dims, runs, replay in dep4["engrams"]
    ]
    chunk, decode = prefill((5, 9)), view((1, 30, True))
    dummy = BatchView((RequestShape(1, 1, False),), dp_dummy=True, group_rows=(1, 8))
    beside = dataclasses.replace(decode, group_prefills=True)
    graph = dataclasses.replace(decode, graph_rows=8)
    for tokens, rows in (None, 1), (8, 8):
        idle, *steps = (
            _cost([TARGET, *engrams], dataclasses.replace(s, graph_tokens=tokens), spec)
            for s in (dummy, chunk, beside)
        )
        assert idle == {"roofline.gemm": _module(gemm(rows, 8, 8), spec)}
        assert all(set(priced) == {"roofline.gemm"} for priced in steps)
    for step in decode, graph:
        assert set(_cost([TARGET, *engrams], step, spec)) == {"roofline.gemm"}


#: V4.1-Flash at TP4 under DSpark5 on MI355X with no GPU, its walks' modules over
#: an fp8 and an fp4 pool as JSON: a simulated server's, which declares the arch
#: and builds and walks as its runner does, or `_build`'s, driverless.
SERVED = """
import json, os, pathlib, sys
from types import SimpleNamespace
root, machine, served = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3] == "1"
os.environ["ROCR_VISIBLE_DEVICES"] = ""
import torch
from atom.utils import resolve_obj_by_qualname
from compass.cost.spec import MachineSpec
from compass.engines.atom import run
from compass.engines.atom.capture import driverless
from compass.engines.atom.drive.on_arch import declare
from compass.engines.atom.run.modules import _build, drafter, walk
from compass.engines.atom.runner.overrides import NonAllocatingRunner, simulated_arch
if served:
    declare("gfx950")
    driverless.install = lambda *args: None  # `_build` for its config alone
    torch.cuda.get_device_properties = host = lambda device=None: None  # another card
args = ["--kv_cache_dtype", "fp8", "--method", "dspark", "--num-speculative-tokens", "5",
        "--spec-decode-acceptance-length", "1"]
config, tree = _build(str(root / "model"), 4, args, "gfx950", str(root))
stated, walks = json.loads(pathlib.Path(machine).read_text()), {}
(root / "run.json").write_text(json.dumps({"machine": stated, "step_roofline": True,
                                           "bound_s": 60.0}))
os.environ[run.ENV] = str(root / "run.json")
for pool in "fp8", "fp4":
    config.kv_cache_dtype = pool
    if served:
        from atom.models.registry import support_model_arch_dict
        run.runner = lambda runner, tree: walks.update({pool: run.deployment(
            run.spec(), config, MachineSpec.from_mapping(stated), tree).modules})
        config.compilation_config.static_forward_context.clear()
        model = support_model_arch_dict[config.hf_config.architectures[0]]
        NonAllocatingRunner._build_and_load_model(
            SimpleNamespace(config=config), config, resolve_obj_by_qualname(model), None)
    else:
        walks[pool] = walk(tree, drafter(config))
if served:  # the process has no GPU again, after a block that raised too
    try:
        with simulated_arch():
            raise ZeroDivisionError
    except ZeroDivisionError:
        assert not torch.cuda.is_available()
        assert torch.cuda.get_device_properties is host
    driverless._declared = dict  # no datasheet: the arch's device is not declared
    with simulated_arch():
        assert not torch.cuda.is_available()
print(json.dumps({pool: [repr(m) for m in mods] for pool, mods in walks.items()}))
"""


def test_a_simulated_v41_server_with_no_gpu_walks_the_declared_archs_kernels(tmp_path):
    served, installed = (_printed(SERVED, tmp_path, MI355X, mode) for mode in "10")
    for pool, modules in installed.items():
        assert modules and served[pool] == modules
        attention = [m for m in modules if "sparse_attention" in m]
        assert attention and all("act='fp8'" in m for m in attention)


def test_a_v41_flash_dep4_decode_shards_its_lm_head_over_the_group(dep4):
    """A named result: V4.1-Flash at DP4 TP1 on MI355X, 64 requests a rank
    decoding in a rung-64 graph. Before, its LM head was one GEMM of the
    whole vocabulary on the rank's 64 rows, no collective; ATOM gathers the
    group's 256 rows, multiplies them by a quarter of the vocabulary and
    sends each rank the logits of its rows (`_dp_sharded_logits`, all2all)."""
    text = json.loads(CONFIG.read_text())["text_config"]
    vocab, d = text["vocab_size"], text["hidden_size"]
    shard = vocab // 4
    assert dep4["dp"] == 4
    assert dep4["heads"] == [["head", [vocab, d, 4, shard], "bf16", 1]]
    spec = MachineSpec.from_mapping(json.loads(MI355X.read_text()))
    head = Module("head", "lm_head", (vocab, d, 4, shard))
    before = Module("head", "lm_head", (vocab, d))
    decode = BatchView(
        (RequestShape(1, 4096, True),) * 64, graph_rows=64, produces_output=True
    )

    def priced(module):
        cost = StepRooflineBackend(spec, [module]).price(decode)
        return {t.name: t.seconds for t in cost.terms}["roofline.lm_head"]

    # The rows and the weight read and the logits written, in bf16.
    whole = Work({"bf16": 2 * 64 * vocab * d}, (64 * d + vocab * d + 64 * vocab) * 2)
    sharded = Work(
        {"bf16": 2 * 256 * shard * d}, (256 * d + shard * d + 256 * shard) * 2
    )
    # The 256 rows gathered, and each rank's 256 x shard logits spread over
    # the group.
    sharded += allgather(4, 256 * d * 2) + allgather(4, 256 * shard * 2)
    was, now = priced(before), priced(head)
    print(
        f"\nV4.1-Flash DP4 TP1 on MI355X, 64 requests a rank at rung 64: LM head "
        f"{was * 1e6:.2f} us before, {now * 1e6:.2f} us after"
    )
    assert was == pytest.approx(_module(whole, spec), rel=1e-12)
    assert now == pytest.approx(_module(sharded, spec), rel=1e-12)
