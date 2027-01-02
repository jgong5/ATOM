# SPDX-License-Identifier: MIT
"""The step roofline over DeepSeek-V4-Pro's modules: hyper-connection mixes,
sparse attention with its indexer, the routed experts and their exchange, and
a two-batch-overlap step laid on the compute and comm streams.

Each is checked against a count by hand, on a machine with no kernel floor,
once memory-bound and once compute-bound. The published model's meta build at
DPA-TP8, expert parallelism off and at EP8, classifies every module; the build
owns its process because the driverless declarations are process-global.
"""

import collections
import copy
import dataclasses
import functools
import json
import os
import pathlib
import subprocess
import sys
import tempfile
from math import comb
from types import SimpleNamespace

import pytest
import torch
from test_backend_step_roofline import ROOFLINE
from test_dp_step_max import prefill, runner
from test_moe_gather_rows import decode

from compass.cost.spec import MachineSpec
from compass.cost.work import (
    Work,
    activated_experts,
    allgather,
    allreduce,
    attention,
    bounds,
    elementwise,
    gemm,
    max_rank_load,
)
from compass.engines.atom.run.modules import walk
from compass.engines.atom.runner import projection
from compass.pricing import BatchView, CostRefused, RequestShape
from compass.pricing.roofline.step_roofline import (
    Module,
    StepRooflineBackend,
    micro_batches,
    overlap,
)

TREE = pathlib.Path(__file__).resolve().parents[2]
CONFIG = pathlib.Path(__file__).with_name("deepseek_v4_pro_config.json")
#: Experts, local experts, top k, intermediate, hidden, group, DP width, split,
#: and the bytes an expert holds: its fp4 weights and a byte per 32 of them.
EP_OFF = (8, 8, 2, 16, 32, 2, 2, 0, 816)
EP2 = (8, 4, 2, 32, 32, 2, 2, 0, 1632)
EAGER = {"graph_rows": None, "target_bs": 4}
#: The link: one hop of 2 us, 1e12 B/s derated by 0.8, one lane at two ranks.
LINK = 1.0e12 * 0.80


def machine(bf16, latency=2e-6):
    document = copy.deepcopy(ROOFLINE)
    document["interconnect"]["intra_node"]["link_latency_s"] = latency
    document["device"]["kernel_floor_s"] = 1e-15
    document["device"]["memory"]["bandwidth_curve"] = [[1, 1e9], [2**40, 1e9]]
    document["device"]["compute"].update(bf16_flops=bf16, fp8_flops=2 * bf16)
    document["device"]["compute"].update(fp4_flops=4 * bf16, fp32_flops=bf16 / 8)
    document["device"]["compute"]["derate"].update(fp4=0.7, fp32=0.9)
    return MachineSpec.from_mapping(document)


BOUND = pytest.mark.parametrize(
    "spec", [machine(1e18), machine(1e6)], ids=["memory-bound", "compute-bound"]
)


def view(*rows, moe_routed_rows=None, tbo=None):
    return BatchView(
        tuple(RequestShape(*r) for r in rows),
        moe_routed_rows=moe_routed_rows,
        micro_batch_tokens=tbo,
    )


def _module(work, spec):
    b = bounds(work, spec)
    return max(b["floor"], b["compute"], b["memory"]) + b["comm"]


def _price(modules, step, spec):
    cost = StepRooflineBackend(spec, modules).price(step)
    return {t.name: t.seconds for t in cost.terms}


def test_two_micro_batches_overlap_as_atoms_streams_order_them():
    # Three layers of compute 3, exchange in 2, experts 4, exchange out 2 for
    # each micro-batch: the timeline ATOM's own TBO ring ran, finishing at 44
    # against 66 run one after the other.
    layer = [[3, 3], [2, 2], [4, 4], [2, 2]]
    assert overlap([layer] * 3) == 44
    # One micro-batch's slow compute holds the other's experts behind it.
    assert overlap([[[5, 1], [1, 1], [1, 1], [1, 1]]]) == 9


@BOUND
def test_the_routed_experts_and_their_exchange_by_hand(spec):
    tokens, rows = 3, 10
    ep_off = Module("experts", "moe", EP_OFF, "fp4", ranks=2)
    ep2 = Module("experts", "moe", EP2, "fp4", ranks=2, act="fp8", wire=("fp4", "fp8"))
    one_rank = Module("experts", "moe", EP_OFF[:6] + (1, 0, 816), "fp4", ranks=2)
    step = view((tokens, tokens, False), moe_routed_rows=rows)
    # EP off: every expert a row reaches, at a sixteenth of the intermediate,
    # read once by one kernel, with each row's bf16 input and output and its
    # two top-k ids and weights; the gate-up output stays inside. Each
    # gathered row's bf16 hidden state with its two top-k weights and ids in
    # fp32, the output scattered back.
    hit = 8 * (1 - (6 / 8) ** rows)
    experts = Work({"bf16": 2 * 20 * (32 + 16) * 32}, hit * 816 + rows * (128 + 16))
    gather = 2e-6 + rows * (32 * 2 + 2 * 2 * 4) / 2 / LINK
    scatter = 2e-6 + rows * 32 * 2 / 2 / LINK
    assert _price([ep_off], step, spec)["roofline.moe"] == pytest.approx(
        _module(experts, spec) + gather + scatter
    )
    # Activations the method quantizes to the weights' fp4: the products run
    # at the fp4 rate, the kernel's boundary unchanged.
    fp4 = dataclasses.replace(ep_off, act="fp4")
    experts = Work({"fp4": 2 * 20 * (32 + 16) * 32}, experts.bytes)
    assert _price([fp4], step, spec)["roofline.moe"] == pytest.approx(
        _module(experts, spec) + gather + scatter
    )
    # A gather's pad rows route to no expert: its 6 real tokens reach the
    # experts, the exchanges still moving every row.
    padded = BatchView(step.requests, moe_routed_rows=rows, moe_tokens=6)
    hit6 = activated_experts(8, 2, 6)
    experts = Work({"bf16": 2 * 12 * (32 + 16) * 32}, hit6 * 816 + 6 * 144)
    assert _price([ep_off], padded, spec)["roofline.moe"] == pytest.approx(
        _module(experts, spec) + gather + scatter
    )
    # EP2: the busiest rank's share at the full intermediate, half the experts
    # read, and its routes' share of the rows, which arrive at fp4; each token
    # sent once to each rank holding one of its two experts, at fp4 and back
    # at fp8.
    load = max_rank_load(rows, 2, 8, 2)
    row = 32 * (0.5 + 2) + 16
    experts = Work({"fp8": 2 * load * (64 + 32) * 32}, hit / 2 * 1632 + load / 2 * row)
    sent = tokens * 32 * 2 * (1 - comb(4, 2) / comb(8, 2))
    dispatch = 2e-6 + sent * 0.5 / 2 / LINK
    combine = 2e-6 + sent / 2 / LINK
    assert _price([ep2], step, spec)["roofline.moe"] == pytest.approx(
        _module(experts, spec) + dispatch + combine
    )
    # One data-parallel rank: its graph's 8 rows, the output all-reduced; its
    # 3 decode tokens alone reach the experts, a pad row routing to none.
    hit = activated_experts(8, 2, 3)
    experts = Work({"bf16": 2 * 6 * (32 + 16) * 32}, hit * 816 + 3 * 144)
    experts += allreduce(2, 8 * 32 * 2)
    one = BatchView((RequestShape(1, 4, True),) * 3, graph_rows=8)
    assert _price([one_rank], one, spec)["roofline.moe"] == pytest.approx(
        _module(experts, spec)
    )


def test_a_padded_decode_exchanges_only_its_real_rows():
    # EP2 at rung 4: this rank's 3 decode rows and a pad row, which routes to
    # no expert, so MoRI sends it nowhere: the exchange moves what the 3 rows
    # move unpadded, at fp4 out and fp8 back.
    ep2 = Module("experts", "moe", EP2, "fp4", ranks=2, act="fp8", wire=("fp4", "fp8"))
    rows = (RequestShape(1, 9, True),) * 3
    padded = BatchView(rows, graph_rows=4, moe_routed_rows=8, moe_tokens=6)
    unpadded = BatchView(rows, moe_routed_rows=6, moe_tokens=6)

    def transfer(step):
        (term,) = StepRooflineBackend(machine(1e18), [ep2]).price(step).terms
        return term.by_bound["comm.transfer"]

    sent = 3 * 32 * 2 * (1 - comb(4, 2) / comb(8, 2))
    assert transfer(padded) == pytest.approx(sent * (0.5 + 1) / 2 / LINK)
    assert transfer(padded) == pytest.approx(transfer(unpadded))


@BOUND
def test_sparse_attention_and_the_hyper_connection_mix_by_hand(spec):
    # Window 4, every 3 tokens compressed, the indexer keeping the top 2.
    attn = Module("attn", "sparse_attention", (2, 8, 4, 3, 2, 3, 4), "fp8")
    mix = Module("mix", "mhc", (4, 16))
    rows = [(3, 10, False), (1, 7, True)]
    keys = scored = 0
    for q, kv, _ in rows:
        for p in range(kv - q + 1, kv + 1):
            keys += min(p, 4) + min(p // 3, 2)
            scored += p // 3
    # Each row reads its queries' windows and its top 2 compressed entries once,
    # and every compressed index key once.
    read = (6 + 2) + (4 + 2)
    work = Work({"bf16": 4 * 2 * 8 * keys}, 2 * 4 * 2 * 8 * 2 + read * 8)
    work += Work({"fp8": 2 * 3 * 4 * scored}, (3 + 2) * 4)
    # Read the residual's four copies and the output, write both back; the
    # 24 mixing weights' fp32 projection of the four copies.
    moved = 2 * 4 * 5 * 16 * 2 + 24 * 4 * 16 * 4
    flops = 2 * 4 * 24 * 4 * 16
    by_name = _price([attn, mix], view(*rows), spec)

    assert by_name["roofline.sparse_attention"] == pytest.approx(_module(work, spec))
    assert by_name["roofline.mhc"] == pytest.approx(
        _module(Work({"bf16": flops}, moved), spec)
    )


@BOUND
def test_the_targets_compute_logits_runs_on_every_row_of_a_step_that_samples(spec):
    """`DeepseekV4ForCausalLM.compute_logits` reduces each row the forward ran
    (`hc_head`), then norms it and runs the LM head, which takes a prefill's
    last row and a decode graph's every row, pad rows too; a middle chunk
    computes no logits."""
    hc_head = Module("model.hc_head", "hc_head", (4, 16), logits=True)
    norm = Module("model.norm", "norm", (16,), logits=True)
    lm_head = Module("model.head", "lm_head", (32, 16))
    proj = Module("layers.0.proj", "gemm", (16, 16))
    head = [hc_head, norm, lm_head]

    def reduced(rows):
        # Each row's four copies read and one row written, in bf16; one gate
        # a copy, the fp32 weights' projection of the row's copies.
        moved = rows * 5 * 16 * 2 + 4 * 4 * 16 * 4
        return _module(Work({"bf16": 2 * rows * 4 * 4 * 16}, moved), spec)

    def normed(rows):
        # Each row read and written once, in bf16.
        return _module(Work({}, rows * 16 * 2 * 2), spec)

    step = view((3, 10, False), (5, 5, False))
    # A graph's rung of 4 decode rows of 2 tokens: its pad row's 2 too.
    padded = BatchView((RequestShape(2, 9, True),) * 3, graph_rows=4)
    chunk = dataclasses.replace(step, produces_output=False)

    assert _price(head, step, spec) == pytest.approx(
        {
            "roofline.hc_head": reduced(8),
            "roofline.norm": normed(8),
            "roofline.lm_head": _module(gemm(2, 32, 16), spec),
        }
    )
    assert _price(head, padded, spec) == pytest.approx(
        {
            "roofline.hc_head": reduced(8),
            "roofline.norm": normed(8),
            "roofline.lm_head": _module(gemm(8, 32, 16), spec),
        }
    )
    assert set(_price([*head, proj], chunk, spec)) == {"roofline.gemm"}


@BOUND
@pytest.mark.parametrize(
    "dims, keys, read, lists, scored",
    [
        ((2, 3, 4, None, 4), 23 + 10, 13 + 4, 23, 13),
        ((2, 0, 0, 0, 4), 23 + 10, 13 + 4, 23 + 10, 0),
        ((0, 0, 0, 0, 4), 23 + 13, 13 + 6, 23 + 13, 0),
    ],
    ids=["csa", "csa-reused", "hca"],
)
def test_sparse_attention_over_an_fp8_q_reads_its_lists_by_hand(
    spec, dims, keys, read, lists, scored
):
    # Window 4, every 3 tokens compressed; Q in fp8 as the KV is. A later chunk, a
    # first one and a decode of 2 tokens: windows of 3 * 4, 1 + 2 and 2 * 4 keys
    # over 6, 2 and 5 tokens; 2 + 3 + 3, 0 and 2 + 3 compressed entries of 3, 0 and
    # 3, or the top 2, whose lists the layer that scores every entry writes.
    attn = Module("attn", "sparse_attention", (2, 8, 4, 3, *dims), "fp8", act="fp8")
    rows = [(3, 10, False), (2, 2, False), (2, 9, True)]
    # The products run at fp8 and Q is read at a byte, O written in bf16, each
    # list's key at 4 bytes and each of the 6 index keys scored at a byte.
    moved = 7 * 2 * 8 * (1 + 2) + read * 8 + 4 * lists + (6 * 4 if scored else 0)
    work = Work({"fp8": 4 * 2 * 8 * keys + 2 * 3 * 4 * scored}, moved)

    assert _price([attn], view(*rows), spec)["roofline.sparse_attention"] == (
        pytest.approx(_module(work, spec))
    )


@pytest.mark.parametrize("spec", [machine(1e18), MachineSpec.from_mapping(ROOFLINE)])
def test_the_targets_index_lists_are_written_once_a_step_by_hand(spec):
    # Window 4 in two lists, one also with every third token's compressed entry.
    dims = (3, None, 4, 8, 8, 4)
    lists = Module("lists", "launch", dims, launches=(1, 0, 0), layer=0)
    later, first, verify = (3, 10, False), (2, 2, False), (2, 9, True)
    # A prefill shares its new rows' 6 + 3 keys between the lists, and repeats the 6
    # cached ones. A decode repeats every key, after a launch for its rows' offsets.
    prefill = _module(Work({}, 4 * (6 + 3 + 2 * 6 + 2 + 3 + 3)), spec)
    decode = _module(Work({}, 4 * (2 * 8 + 2 + 3), launches=1), spec)
    half = _module(Work({}, 4 * 3), spec)
    split = view(first, first, tbo=((2, 2), (2, 2)))

    assert _price([lists], view(later, first), spec) == {"roofline.launch": prefill}
    dealt = _price([dataclasses.replace(lists, pcp=2)], view(later, first), spec)
    assert dealt["roofline.launch"] == _module(Work({}, 4 * 29 / 2), spec)
    assert _price([lists], view(verify), spec) == {"roofline.launch": decode}
    assert _price([lists], split, spec) == {"roofline.tbo": 2 * half}

    # Of a serial draft's three passes the first reads the step's list, and each later
    # one writes its one row's.
    draft = Module("draft", "launch", (0, None, 4, 4, 4, 4), passes=3)
    step = view(verify, (2, 3, True))
    [term] = StepRooflineBackend(spec, [draft]).price(step).draft_terms
    assert term.seconds == 2 * _module(Work({}, 4 * (4 + 3)), spec)
    idle = dataclasses.replace(view((2, 2, True)), dp_dummy=True, moe_routed_rows=1)
    assert not StepRooflineBackend(spec, [draft]).price(idle).draft_seconds

    # A table of blocks of 3 tokens is copied to each row of a decode of more than one.
    tables = Module("tables", "launch", (3, None, 0, 4, 4, 4), layer=0)
    copy = _module(Work({}, 4 * (8 // 3 + 9 // 3 + 2 // 3 + 3 // 3)), spec)
    assert _price([tables], step, spec) == {"roofline.launch": copy}
    for none in view(later, first), view((1, 9, True), (1, 3, True)):
        assert _price([lists, tables], none, spec) == _price([lists], none, spec)


@BOUND
def test_the_fp4_indexer_scores_at_fp4_by_hand(spec):
    # Window 4, every 3 tokens compressed, the indexer keeping the top 2; Q and
    # the KV in fp8, the indexer's queries and keys in fp4.
    attn = Module(
        "attn", "sparse_attention", (2, 8, 4, 3, 2, 3, 4), "fp8", act="fp8", index="fp4"
    )
    rows = [(3, 10, False), (1, 7, True)]
    keys = scored = 0
    for q, kv, _ in rows:
        for p in range(kv - q + 1, kv + 1):
            keys += min(p, 4) + min(p // 3, 2)
            scored += p // 3
    # Q read at a byte, O written in bf16, the window and the top 2 at a byte;
    # the 3 and 2 index keys at half a byte.
    work = Work({"fp8": 4 * 2 * 8 * keys}, 4 * 2 * 8 * (1 + 2) + 14 * 8)
    work += Work({"fp4": 2 * 3 * 4 * scored}, (3 + 2) * 4 / 2)

    assert _price([attn], view(*rows), spec)["roofline.sparse_attention"] == (
        pytest.approx(_module(work, spec))
    )


@pytest.mark.parametrize(
    "spec",
    [machine(1e18), machine(1e6), machine(1e18, 2e-5)],
    ids=["memory-bound", "compute-bound", "exchange-bound"],
)
@pytest.mark.parametrize(
    "kind, logits, at",
    [("embedding", False, 0), ("norm", False, 2), ("norm", True, None)],
    ids=["embedding", "norm", "norm-in-compute-logits"],
)
def test_a_split_step_lays_each_layers_micro_batches_on_two_streams(
    spec, kind, logits, at
):
    # Layers 0, 2 and 4 have no experts. Each data-parallel rank is two TP ranks, whose
    # all-reduces stay on the compute stream.
    proj = Module("", "gemm", (32, 32), ranks=2)
    layers = [
        dataclasses.replace(proj, name=f"layers.{i}.proj", layer=i) for i in range(5)
    ]
    for i in 1, 3:
        layers += [
            Module(f"layers.{i}.attn", "attention", (4, 1, 8), layer=i),
            Module(f"layers.{i}.experts", "moe", EP_OFF, "fp4", ranks=2, layer=i),
        ]
    head = Module("head", "lm_head", (64, 32))
    outer = Module(kind, kind, (32,), logits=logits)
    # This rank's 7 tokens split 3 then 4, the shorter half first, cutting the
    # first request: its last token attends the first three as history. The
    # peer splits 5 and 5, so the halves gather 8 and 9 rows.
    step = view((4, 4, False), (3, 10, False), tbo=((3, 5), (4, 5)))
    halves = [([3], [3], 8), ([1, 3], [4, 10], 9)]
    segments, dense = [], []
    for q, kv, rows in halves:
        hit = activated_experts(8, 2, rows)
        experts = Work({"bf16": 2 * 2 * rows * (32 + 16) * 32}, hit * 816 + rows * 144)
        compute = _module(attention(q, kv, 4, 8, 1), spec)
        reduce = allreduce(2, sum(q) * 32 * 2)
        dense.append(_module(gemm(sum(q), 32, 32) + reduce, spec))
        # A layer with experts has the one before it in its turn.
        compute += 2 * dense[-1]
        gather = bounds(allgather(2, rows * 40 * 2), spec)["comm"]
        scatter = bounds(allgather(2, rows * 32 * 2), spec)["comm"]
        segments.append([compute, gather, _module(experts, spec), scatter])
    layer = [list(pair) for pair in zip(*segments)]
    run = [copy.deepcopy(layer), layer, [dense, [0, 0], [0, 0], [0, 0]]]
    once = {"roofline.lm_head": _module(gemm(2, 64, 32), spec)}
    # It reads and writes a bf16 row once.
    if at is None:  # on both halves' joined rows
        once["roofline.norm"] = _module(elementwise(32 * 7), spec)
    else:
        for k, rows in enumerate((3, 4)):
            run[at][0][k] += _module(elementwise(32 * rows), spec)

    assert _price([*layers, head, outer], step, spec) == {
        "roofline.tbo": pytest.approx(overlap(run), rel=1e-12),
        **once,
    }


@pytest.mark.parametrize(
    "spec",
    [machine(1e18), machine(1e6), machine(1e18, 2e-5)],
    ids=["memory-bound", "compute-bound", "exchange-bound"],
)
@pytest.mark.parametrize("decodes", [False, True], ids=["prefill", "decode"])
def test_a_split_step_on_one_data_parallel_rank_reduces_on_the_comm_stream(
    spec, decodes
):
    # As the walk reads them: a layer's norms past its blocks, an attention's output
    # projection, which all-reduces, before its input's, whose gather is its own.
    norm = Module("", "norm", (32,))
    fused = dataclasses.replace(norm, ranks=2, fused=True)
    down = Module("", "gemm", (32, 64), ranks=2)
    gate = Module("", "gemm", (8, 32))
    held = {
        "attn.out": down,
        "attn.in": Module("", "gemm", (16, 32), ranks=2, gathers=True),
        "mlp.experts": Module("", "moe", (*EP_OFF[:6], 1, 0, 816), "fp4", ranks=2),
        "mlp.gate": gate,
        "norm_0": norm,
        "norm_1": fused,
    }
    # Layer 0 has no experts; layer 1's output projection leaves its sum to the norm.
    layers = [
        {**held, "mlp.experts": down, "norm_1": norm},
        {**held, "attn.out": dataclasses.replace(down, ranks=1)},
    ]
    modules = [
        dataclasses.replace(m, name=f"layers.{i}.{name}", layer=i)
        for i, layer in enumerate(layers)
        for name, m in layer.items()
    ]
    rows = [(1, 9, True)] * 7 if decodes else [(4, 4, False), (3, 10, False)]

    def seconds(n):
        """Of `n` rows: the norm, the product that reduces, the one that gathers, the
        gate, the experts, and the all-reduce."""
        experts = Work(
            {"bf16": 2 * 2 * n * (32 + 16) * 32},
            activated_experts(8, 2, n) * 816 + n * 144,
        )
        works = elementwise(32 * n), gemm(n, 32, 64), gemm(n, 16, 32)
        works = *works[:2], works[2] + allgather(2, n * 32 * 2), gemm(n, 8, 32), experts
        reduce = bounds(allreduce(2, n * 32 * 2), spec)["comm"]
        return *(_module(w, spec) for w in works), reduce

    halves = []
    for n in 3, 4:
        norm_s, down_s, in_s, gate_s, experts_s, reduce = seconds(n)
        attends = norm_s + in_s + down_s
        routes = norm_s + gate_s + experts_s
        halves.append(
            [attends, reduce, norm_s + gate_s + down_s, reduce]
            + [attends, reduce, routes, reduce]
        )
    step = view(*rows, tbo=((3,), (4,)))
    assert _price(modules, step, spec) == {
        "roofline.tbo": pytest.approx(overlap([list(zip(*halves))]), rel=1e-12)
    }
    # Whole, the step runs the fused launch, no slower than its slower half.
    norm_s, *_, reduce = seconds(7)
    whole = _price(modules, view(*rows), spec)["roofline.norm"]
    assert whole == pytest.approx(3 * norm_s + max(norm_s, reduce))


def test_a_v4_layers_second_residual_mix_runs_after_its_attentions_all_reduce():
    # As the walk reads them: both mixes by the layer's name, ahead of its two blocks.
    down = Module("", "gemm", (32, 64), ranks=2)
    layer = [
        Module("layers.0", "mhc", (4, 16), layer=0),
        Module("layers.0", "mhc", (4, 16), layer=0),
        dataclasses.replace(down, name="layers.0.attn.wo_b", layer=0),
        dataclasses.replace(down, name="layers.0.ffn.w2", layer=0),
    ]
    spec = machine(1e18, 2e-5)
    # The all-reduces outlast any compute, so they hide all but what the first half runs
    # before its first one: one mix and one product of 3 tokens.
    moved = 2 * 3 * 5 * 16 * 2 + 24 * 4 * 16 * 4
    mix = _module(Work({"bf16": 2 * 3 * 24 * 4 * 16}, moved), spec)
    reduces = [bounds(allreduce(2, n * 32 * 2), spec)["comm"] for n in (3, 4)]

    step = view((4, 4, False), (3, 10, False), tbo=((3,), (4,)))
    assert _price(layer, step, spec) == {
        "roofline.tbo": pytest.approx(
            mix + _module(gemm(3, 32, 64), spec) + 2 * sum(reduces), rel=1e-12
        )
    }


@pytest.mark.parametrize(
    "modules,step,refusal",
    [
        (
            [Module("experts", "moe", EP2[:7] + (1, 1632), "fp4", ranks=2, layer=0)],
            view((4, 4, False), tbo=((2, 2), (2, 2))),
            "split send and receive",
        ),
        (
            [Module("proj", "gemm", (32, 32), layer=0)],
            view((4, 4, False), tbo=((1, 3), (3, 1))),
            r"names no single pair of micro-batches for this rank's 4 tokens",
        ),
        (
            [Module("experts", "moe", EP_OFF, "fp4", ranks=2)],
            view((4, 4, False)),
            "a MoE over 2 data-parallel ranks, and no moe_rows",
        ),
    ],
    ids=["split-path", "ambiguous-split", "no-moe-rows"],
)
def test_a_step_with_no_price_is_refused_by_name(modules, step, refusal):
    with pytest.raises(CostRefused, match=refusal):
        StepRooflineBackend(machine(1e18), modules).price(step)


def test_the_batch_view_states_the_real_tokens_among_the_gathered_rows():
    # Two ranks decode 3 and 2 tokens in a graph of 4 rows each.
    r = runner(None, dp_size=2)
    r.drafter = None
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
        running_tokens=4,
        use_cudagraph=True,
        running_bs=4,
    )
    view = projection.batch_view(decode(3), mode, r)

    assert (view.moe_routed_rows, view.moe_tokens) == (8, 5)


def test_a_rank_s_view_names_its_own_slot_of_the_split():
    # Both ranks prefill 7 tokens; rank 1 splits 3 then 4, rank 0 4 then 3.
    r = runner(None, dp_size=2, dp_rank=1)
    r.drafter = None
    sync = SimpleNamespace(
        scheduled_tokens_per_dp_rank=torch.tensor([7, 7]),
        ub_tokens_across_dp=((4, 3), (3, 4)),
        prefill_across_dp=(True, True),
        any_rank_needs_eager=False,
        max_final_requests_across_dp=0,
    )
    mode = SimpleNamespace(
        sync=sync,
        is_prefill=True,
        tbo_collective_active=True,
        running_tokens_are_unified=False,
        prefill_token_graph=False,
        use_cudagraph=False,
        running_bs=1,
    )
    view = projection.batch_view(prefill(7), mode, r)

    assert [h.requests for h in micro_batches(view)] == [
        (RequestShape(3, 3, False),),
        (RequestShape(4, 7, False),),
    ]
    with pytest.raises(ValueError, match="names no single pair"):
        micro_batches(dataclasses.replace(view, dp_rank=None))


@pytest.mark.parametrize(
    "q,decode,tbo,states,halves",
    [
        # Three requests of an eager batch padded to four, beside a full peer.
        (3 * [1], True, (2, 2), EAGER | {"moe_tokens": 7}, [([1, 1], 4), ([1], 3)]),
        # A second micro-batch all padding.
        ([1], True, (2, 2), {"moe_tokens": 5}, [([1], 3), ([1], 1)]),
        # Beside a peer's verifies of 4, it runs their length, its real row its own.
        ([2], True, (8, 8), {"moe_tokens": 18}, [([2], 9), ([4], 2)]),
        # A full rank beside a peer of one: its own rows are among the real ones.
        (4 * [1], True, (2, 2), {"moe_tokens": 5}, [([1, 1], 3), ([1, 1], 2)]),
        # A group of one over TP, which states no rank: no expert runs on padding alone.
        ([1], True, (2,), {"dp_rank": None}, [([1], 1), ([1], 0)]),
        # Verifies of 2 beside a peer's of 4: cut by request, not at the first count, 8.
        (3 * [2], True, (8, 8), {"moe_tokens": 22}, [([2, 2], 11), ([2], 6)]),
        # An idle rank beside a peer that splits a decode, and a prefill.
        ([1], True, (2, 2), {"moe_tokens": 4, "dp_dummy": True}, [([1], 2), ([1], 0)]),
        ([2], True, (4, 4), {"moe_tokens": 8, "dp_dummy": True}, [([2], 4), ([2], 0)]),
        (
            *([1], False, (1, 300), {"moe_tokens": 600, "dp_dummy": True}),
            [([1], 300), ([1], 299)],
        ),
    ],
    ids=[
        "short",
        "one-side",
        "one-side-ragged",
        "full",
        "alone",
        "ragged",
        "idle-decode",
        "idle-verify",
        "idle-prefill",
    ],
)
def test_a_padded_split_holds_its_real_rows_and_is_priced(
    q, decode, tbo, states, halves
):
    step = dataclasses.replace(
        view(*((n, n, decode) for n in q), tbo=(tbo, tbo)),
        **{"dp_rank": 0, "graph_rows": 4 if decode else None} | states,
    )
    assert [
        ([r.query_tokens for r in h.requests], h.moe_tokens)
        for h in micro_batches(step)
    ] == halves
    # A micro-batch of pad rows launches each kernel: a second at the least.
    floor = copy.deepcopy(ROOFLINE)
    floor["device"]["kernel_floor_s"] = 1.0
    layer = [
        Module("proj", "gemm", (32, 32), layer=0),
        Module("experts", "moe", EP_OFF, "fp4", ranks=2, layer=0),
    ]
    by_name = _price(layer, step, MachineSpec.from_mapping(floor))
    assert by_name["roofline.tbo"] >= overlap([[(1, 1), (0, 0), (1, 1), (0, 0)]])


@pytest.mark.parametrize(
    "q,decode,rank",
    [(3, True, None), (5, True, 0), (3, False, 0)],
    ids=["unstated-rank", "too-few", "prefill"],
)
def test_a_split_no_padding_explains_is_refused(q, decode, rank):
    step = view(*[(1, 1, decode)] * q, tbo=((2, 2), (2, 2)))
    with pytest.raises(ValueError, match="names no single pair"):
        micro_batches(dataclasses.replace(step, dp_rank=rank))


WALK = """
import json, os, sys, torch
from types import SimpleNamespace
from compass.engines.atom.capture import driverless
driverless.install(sys.argv[1], "gfx950")
driverless.group(1, 1)
from atom.model_ops.fused_moe.routed_rows import resolve_routed_rows_wire
from compass.engines.atom.run.modules import walk

class Mxfp4MoEMethod:
    act_quant = SimpleNamespace(value="bf16")

class MegaMxfp4MoEMethod(Mxfp4MoEMethod):
    pass

class FusedMoE(torch.nn.Module):
    pass

# The walk matches ATOM's classes by name.
for cls in Mxfp4MoEMethod, MegaMxfp4MoEMethod, FusedMoE:
    cls.__module__ = "atom.model_ops.moe"

walked = {}
for case, (method, backend, off, combine, fp4, v2) in json.loads(sys.argv[2]).items():
    os.environ.update(
        ATOM_DISABLE_MORI_EP=off, ATOM_MORI_COMBINE_QUANT=combine, ATOM_MORI_V2=v2
    )
    # EP2 over two data-parallel ranks of TP1 attention.
    moe = FusedMoE()
    moe.quant_method, moe._comm_fused_moe = globals()[method](), None
    # The method's routed-rows wire, as ATOM_MORI_FP4_DISPATCH sets it.
    moe.quant_method.routed_rows_wire = (
        resolve_routed_rows_wire(torch.bfloat16, 32, fp4=True) if fp4 else None
    )
    moe.w13_weight = torch.empty(4, 64, 32, dtype=torch.bfloat16, device="meta")
    moe.global_num_experts, moe.top_k, moe.hidden_size = 8, 2, 32
    moe.moe_config = SimpleNamespace(in_dtype=torch.bfloat16)
    moe.moe_parallel_config = SimpleNamespace(
        use_ep=True, ep_size=2, tp_size=1, low_latency=False,
        requested_all2all_backend=backend,
    )
    block = torch.nn.Module()
    block.tp_size, block.experts = 1, moe
    walked[case] = [[m.kind, m.name, *m.wire] for m in walk(block)
                    if m.kind != "launch"]
print(json.dumps(walked))
"""
#: Method, all-to-all backend, ATOM_DISABLE_MORI_EP, ATOM_MORI_COMBINE_QUANT,
#: ATOM_MORI_FP4_DISPATCH, ATOM_MORI_V2.
WALKS = {
    "mori": ("Mxfp4MoEMethod", "auto", "0", "none", False, "0"),
    "mori-quantized": ("Mxfp4MoEMethod", "mori", "0", "fp8_blockwise", True, "0"),
    "rccl": ("Mxfp4MoEMethod", "rccl", "0", "none", False, "0"),
    "none": ("Mxfp4MoEMethod", "none", "0", "none", False, "0"),
    "mori-disabled": ("Mxfp4MoEMethod", "auto", "1", "none", False, "0"),
    "mega": ("MegaMxfp4MoEMethod", "mori", "0", "none", False, "0"),
    "mori-fp4-combine": ("Mxfp4MoEMethod", "auto", "0", "fp4_blockwise", False, "0"),
    "unknown-combine": ("Mxfp4MoEMethod", "auto", "0", "int8", False, "0"),
    "mori-v2": ("Mxfp4MoEMethod", "auto", "0", "none", False, "1"),
}


@functools.cache
def _walked():
    """Each case of `WALKS` walked in one process of its own: resolving MoRI's
    wire format imports aiter, which reads the arch the driverless
    declarations supply."""
    with tempfile.TemporaryDirectory() as root:
        done = subprocess.run(
            [sys.executable, "-c", WALK, root, json.dumps(WALKS)],
            capture_output=True,
            text=True,
            check=False,
            timeout=600,
            cwd=TREE,
            env={**os.environ, "PYTHONPATH": str(TREE)},
        )
    assert done.returncode == 0, done.stderr[-4000:]
    return json.loads(done.stdout.splitlines()[-1])


def test_mori_sends_at_the_formats_atom_resolves():
    assert _walked()["mori"] == [["moe", "experts", "bf16", "bf16"]]
    assert _walked()["mori-quantized"] == [["moe", "experts", "fp4", "fp8"]]
    assert _walked()["mori-fp4-combine"] == [["moe", "experts", "bf16", "fp4"]]


@pytest.mark.parametrize(
    "case", ["rccl", "none", "mori-disabled", "mega", "unknown-combine", "mori-v2"]
)
def test_an_ep_moe_off_moris_exchange_is_unclassified(case):
    refused = ["unclassified", "FusedMoE at experts", "bf16", "bf16"]

    assert _walked()[case] == [refused]


BUILD = """
import json, pathlib, sys, torch
ep, root = sys.argv[1] == "1", pathlib.Path(sys.argv[2])
from compass.engines.atom.capture import driverless
driverless.install(str(root), "gfx950")
driverless.group(1, 1)
from atom.config import Config, set_current_atom_config
config = Config(model=str(root / "model"), tensor_parallel_size=1, load_dummy="empty",
                enable_dp_attention=True, dp_logical_size=8, enable_expert_parallel=ep,
                kv_cache_dtype="fp8")
set_current_atom_config(config)
from atom.models.registry import support_model_arch_dict
from atom.utils import resolve_obj_by_qualname
from compass.engines.atom.runner.overrides import FactoriesOnMeta, process_weights_after_loading
from compass.engines.atom.run.modules import walk
model = support_model_arch_dict[config.hf_config.architectures[0]]
torch.set_default_dtype(config.torch_dtype)
with FactoriesOnMeta():
    tree = resolve_obj_by_qualname(model)(config)
    process_weights_after_loading(tree)
found = [[m.kind, list(m.dims), m.fmt, m.act, m.layer] for m in walk(tree)]
print(json.dumps(found))
"""


@pytest.mark.parametrize("ep", [False, True], ids=["ep-off", "ep8"])
def test_the_v4_pro_dpa_tp8_build_classifies_every_module(ep, tmp_path):
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "config.json").write_bytes(CONFIG.read_bytes())
    # The declared device is the MI355X the cells run on, so ATOM takes its
    # own gfx950 MoE default, aiter's, which the meta build can lay out.
    env = {**os.environ, "PYTHONPATH": str(TREE)}
    done = subprocess.run(
        [sys.executable, "-c", BUILD, str(int(ep)), str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
        timeout=900,
        cwd=TREE,
        env=env,
    )
    assert done.returncode == 0, done.stderr[-4000:]
    walked = json.loads(done.stdout.splitlines()[-1])
    found = collections.Counter(
        (kind, tuple(dims), fmt, act) for kind, dims, fmt, act, _ in walked
    )
    ratios = json.loads(CONFIG.read_text())["compress_ratios"][:61]

    assert not [m for m in found if m[0] == "unclassified"]
    assert {layer for *_, layer in walked} == set(range(61)) | {-1}
    assert found[("mhc", (4, 7168), "bf16", "bf16")] == 2 * 61
    # Each layer's window of 128 rows is written a plane at a time: 512 fp8
    # bytes a row, then 64 bf16 rope values.
    for plane in 512, 64 * 2:
        assert found[("window_write", (plane, 128), "bf16", "bf16")] == 61
    # The fp8 KV cache's kernels take Q in fp8.
    for ratio, top in ((128, (0, 0, 0, 0, 4)), (4, (1024, 64, 128, None, 4))):
        dims = (128, 512, 128, ratio) + top
        assert found[("sparse_attention", dims, "fp8", "fp8")] == ratios.count(ratio)
    moe = (384, 48, 6, 3072) if ep else (384, 384, 6, 384)
    # The experts read fp4 activations, aiter quantizing them in the kernel.
    # An expert holds its fp4 weights and a one-byte scale per 32 of them,
    # each of w2's rows padded to 16 scales at EP off.
    weights = 3 * moe[3] * 7168 // 2
    held = weights + 2 * moe[3] * 224 + 7168 * (96 if ep else 16)
    assert found[("moe", moe + (7168, 8, 8, 0, held), "fp4", "fp4")] == 61
    # The fp8 linears read fp8 activations; the block's norms run in its mixes.
    assert found[("gemm", (65536, 1536), "fp8", "fp8")] == 61
    # So does wo_a, which gfx950 runs as an fp8 batched GEMM.
    assert found[("gemm", (16384, 4096), "fp8", "fp8")] == 61
    assert found[("act", (3072,), "bf16", "bf16")] == 61
    # Two ratios' lists, once a step, without the picks the ratio of 4 writes itself.
    lists = [[dims, layer] for *_, dims, _, _, layer in walked if len(dims) == 6]
    assert lists == [[[128, None, 128, 8, 8, 4], 0]]
    assert found[("norm", (7168,), "bf16", "bf16")] == 1
    # The target's head input: its four residual copies reduced, then normed.
    assert [w for w in walked if w[0] == "hc_head"] == [
        ["hc_head", [4, 7168], "bf16", "bf16", -1]
    ]


#: The build at the indexer cache format the third argument names, ATOM's
#: default when it is empty, each module's indexer format in place of its layer.
INDEX_BUILD = BUILD.replace(
    'kv_cache_dtype="fp8")',
    'kv_cache_dtype="fp8", index_cache_dtype=sys.argv[3] or None)',
).replace("m.act, m.layer]", "m.act, m.index]")


@pytest.mark.parametrize(
    "cache, index", [("", "fp4"), ("fp8", "fp8")], ids=["default", "fp8-cache"]
)
def test_the_v4_pro_indexer_scores_at_the_format_atom_runs_it(cache, index, tmp_path):
    # gfx950 runs the fp4 indexer by default; asked for an fp8 indexer cache,
    # the fp8 one. A layer without an indexer scores nothing.
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "config.json").write_bytes(CONFIG.read_bytes())
    done = subprocess.run(
        [sys.executable, "-c", INDEX_BUILD, "0", str(tmp_path), cache],
        capture_output=True,
        text=True,
        check=False,
        timeout=900,
        cwd=TREE,
        env={**os.environ, "PYTHONPATH": str(TREE)},
    )
    assert done.returncode == 0, done.stderr[-4000:]
    walked = json.loads(done.stdout.splitlines()[-1])
    found = collections.Counter(
        (tuple(dims[3:5]), ix)
        for kind, dims, _, _, ix in walked
        if kind == "sparse_attention"
    )
    # An fp8 scorer's rows each read a block table of their own, 256 tokens a block.
    lists = [dims for kind, dims, *_ in walked if kind == "launch" and len(dims) == 6]
    tables = [[256, None, 0, 4, 4, 4]] if index == "fp8" else []
    assert lists == [[128, None, 128, 8, 8, 4], *tables]
    ratios = json.loads(CONFIG.read_text())["compress_ratios"][:61]

    assert found == {
        ((128, 0), "fp8"): ratios.count(128),
        ((4, 1024), index): ratios.count(4),
    }


#: The build on a declared arch, the third argument.
ARCH_BUILD = BUILD.replace('"gfx950"', "sys.argv[3]")


@pytest.mark.parametrize(
    "ep, arch, env, act",
    [
        (False, "gfx950", {}, "bf16"),
        (True, "gfx950", {}, "fp8"),
        (True, "gfx950", {"ATOM_USE_TRITON_MOE_A4W4": "1"}, "fp4"),
        (False, "gfx942", {}, "bf16"),
        (False, "gfx942", {"ATOM_USE_TRITON_MOE_A4W4": "1"}, "bf16"),
    ],
    ids=["ep-off", "ep8", "ep8-a4w4", "mi308x-ep-off", "mi308x-ep-off-a4w4"],
)
def test_the_v4_pro_triton_experts_read_the_activations_their_kernel_runs(
    ep, arch, env, act, tmp_path
):
    # ATOM's Triton experts: bf16 activations into `moe_gemm_a16w4` without
    # expert parallelism, whatever A4W4 says; fp8 into the fused SiLU a8w4
    # kernel under it, or fp4 into a4w4.
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "config.json").write_bytes(CONFIG.read_bytes())
    done = subprocess.run(
        [sys.executable, "-c", ARCH_BUILD, str(int(ep)), str(tmp_path), arch],
        capture_output=True,
        text=True,
        check=False,
        timeout=900,
        cwd=TREE,
        env={**os.environ, "PYTHONPATH": str(TREE), "ATOM_USE_TRITON_MOE": "1", **env},
    )
    assert done.returncode == 0, done.stderr[-4000:]
    walked = json.loads(done.stdout.splitlines()[-1])
    found = collections.Counter(
        (kind, tuple(dims), fmt, act) for kind, dims, fmt, act, _ in walked
    )

    assert not [m for m in found if m[0] == "unclassified"]
    moe = (384, 48, 6, 3072) if ep else (384, 384, 6, 384)
    # The Triton prep holds the fp4 weights and their scales unpadded.
    held = 3 * moe[3] * 7168 // 2 + 2 * moe[3] * 224 + 7168 * moe[3] // 32
    assert found[("moe", moe + (7168, 8, 8, 0, held), "fp4", act)] == 61
    # gfx942 runs `wo_a` in bf16, so it rotates back the rope lanes alone.
    back = (128 * 512, 64 * 512) if arch == "gfx950" else (128 * 64,) * 2
    assert found[("hc_mix", back, "bf16", "bf16")] == 61


class FusedMoE(torch.nn.Module):
    pass


FusedMoE.__module__ = "atom.model_ops.moe"


def _fused_silu(**method):
    """A TP1 block whose experts run the Triton fused SiLU kernel, gfx1250's."""
    moe = FusedMoE()
    moe.quant_method = SimpleNamespace(
        **{
            "act_quant": SimpleNamespace(value="bf16"),
            "use_triton": True,
            "use_triton_ep": False,
            "use_triton_decode": False,
            "quant_dtype": torch.float4_e2m1fn_x2,
            "intermediate_size": 16,
            **method,
        }
    )
    moe.w13_weight = torch.empty(4, 16, 32, dtype=torch.uint8, device="meta")
    moe.use_fused_silu_gugu, moe._comm_fused_moe = True, None
    moe.global_num_experts, moe.top_k, moe.hidden_size = 4, 2, 32
    moe.moe_parallel_config = SimpleNamespace(
        use_ep=False, ep_size=1, tp_size=1, low_latency=False
    )
    block = torch.nn.Module()
    block.tp_size, block.experts = 1, moe
    walked = [(m.kind, m.name, m.fmt, m.act) for m in walk(block)]
    return [m for m in walked if m[0] != "launch"]


@pytest.mark.parametrize(
    "a4w4, method, act",
    [
        ("0", {}, "fp8"),
        ("1", {}, "fp4"),
        ("0", {"act_quant": SimpleNamespace(value="fp4")}, "fp4"),
    ],
)
def test_the_fused_silu_triton_experts_run_a8w4_unless_a4w4_is_asked(
    a4w4, method, act, monkeypatch
):
    monkeypatch.setenv("ATOM_USE_TRITON_MOE_A4W4", a4w4)

    assert _fused_silu(**method) == [("moe", "experts", "fp4", act)]


def test_experts_picked_by_phase_are_unclassified():
    refused = ("unclassified", "FusedMoE at experts", "bf16", "bf16")

    assert _fused_silu(use_triton_decode=True) == [refused]
