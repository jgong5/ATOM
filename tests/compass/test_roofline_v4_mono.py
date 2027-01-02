# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A decode DeepSeek-V4 Mono serves, priced by the kernels Mono runs it in, and
every other step as its modules price alone. The build owns its process, the
driverless declarations being process-global."""

import base64
import collections
import dataclasses
import functools
import itertools
import json
import pickle

import pytest
import test_backend_step_roofline_mla as mla
from test_backend_step_roofline_v4 import CONFIG
from test_roofline_glm52_mono import NATIVE
from test_roofline_kimi_mono_launches import (
    _machine,
    _step,
    expert,
    kernel_seconds,
    moves,
    one_kernel,
    reached,
)

from compass.pricing.roofline.step_roofline import StepRooflineBackend

#: The model walked as ATOM's recipe serves it, then after each change named, undone
#: before the next: to the environment, the engine's config, or the model.
WALKS = """
import base64, json, os, pickle, sys
from unittest.mock import patch
args, root = json.loads(sys.argv[1]), sys.argv[2]
os.environ |= {"ATOM_MOE_GU_ITLV": "1", "AITER_BF16_FP8_MOE_BOUND": "0"}
from compass.engines.atom.run.modules import _build, drafter, walk
config, tree = _build(root + "/model", 8, args, "gfx950", root)
draft = drafter(config) if "--method" in args else None
graphs, last = config.compilation_config, tree.model.layers[-1]
scorer = tree.model.layers[2].attn.indexer.wq_b
method = last.ffn.experts.quant_method
CHANGES = {
    "served": patch.dict(os.environ),
    "off": patch.dict(os.environ, ATOM_MONO_ENABLE="0"),
    "bf16 experts": patch.dict(os.environ, AITER_BF16_FP8_MOE_BOUND="256"),
    "prefix cache": patch.object(config, "enable_prefix_caching", True),
    "experts": patch.object(method, "is_guinterleave", False),
    "q_norm": patch.object(last.attn.q_norm, "_aiter_e8m0_scale", False),
    "indexer": patch.object(scorer, "scale_dtype", None),
    "geometry": patch.object(tree.args, "moe_inter_dim", 1536),
    "short": patch.object(tree.model, "layers", tree.model.layers[:43]),
    "three": patch.object(config, "max_num_seqs", 3),
    "sixteens": patch.object(graphs, "cudagraph_capture_sizes", [16, 32]),
    "evens": patch.object(graphs, "cudagraph_capture_sizes", [2, 4, 8]),
    "eager": patch.object(graphs, "cudagraph_mode", type(graphs.cudagraph_mode).NONE),
}
walks = {}
for name, change in CHANGES.items():
    with change:
        walks[name] = walk(tree, draft)
print(base64.b64encode(pickle.dumps(walks)).decode())
"""
FORMATS = "--kv_cache_dtype=fp8", "--index-cache-dtype=fp4"
MTP3 = "--method", "mtp", "--num-speculative-tokens", "3"
REUSE = "--hf-overrides", '{"use_index_cache": true, "index_topk_freq": 4}'
DEPLOYED = {"plain": (), "mtp3": MTP3, "reuse": REUSE}


@functools.cache
def _walks(name: str = "plain") -> dict:
    args = *FORMATS, "--no-enable_prefix_caching", *DEPLOYED[name]
    printed = mla._printed(WALKS, json.dumps(args), json.loads(CONFIG.read_text()))
    return pickle.loads(base64.b64decode(printed))


def _decode(requests: int, query: int = 1):
    return _step(*[(query, 1024, True)] * requests)


def _native(walked) -> list:
    return [dataclasses.replace(m, **NATIVE, live=False) for m in walked]


def _at(m, rows: int):
    return next((name for most, name in m.mono if rows <= most), None)


def _seconds(walked, step) -> dict:
    cost = StepRooflineBackend(_machine(), walked).price(step)
    return {t.name: t.seconds for t in (*cost.terms, *cost.draft_terms)}


ATTENTION = {"seam 0", "attn", "attn.compressor.wkv_gate", "attn.compressor.norm"}
ATTENTION |= {f"attn.{s}" for s in ("wqkv_a", "wq_b", "wo_a", "wo_b", "q_norm")}
ATTENTION |= {f"attn.{s}" for s in ("kv_norm", "window_write", "wo_inverse_rope")}
SCORER = {f"attn.indexer.{s}" for s in ("wq_b", "weights_proj")}
SCORER |= {f"attn.indexer.compressor.{s}" for s in ("wkv_gate", "norm")}
HEAD = "hc_head", "norm", "lm_head"
MOE = {"seam 1", "ffn.gate", "ffn.experts.topk", "ffn.experts", "ffn.shared_experts"}
MOE |= {f"ffn.shared_experts.{s}" for s in ("gate_up_proj", "w2")}


@pytest.mark.parametrize(
    "name,layer,attention",
    [
        ("plain", 1, ATTENTION),
        ("plain", 2, ATTENTION | SCORER),
        ("mtp3", 2, ATTENTION | SCORER),
    ],
)
def test_a_layer_is_one_kernel_at_one_row_and_its_two_halves_at_more(
    name, layer, attention
):
    one, two = collections.defaultdict(set), collections.defaultdict(set)
    seams, walked = itertools.count(), _walks(name)["served"]
    for m in walked:
        if m.layer == layer:
            part = m.name.partition(f"layers.{layer}.")[2] or f"seam {next(seams)}"
            one[_at(m, 1)].add(part)
            two[_at(m, 2)].add(part)
            assert _at(m, 8 if name == "mtp3" else 4) == _at(m, 2)
    halves = {f"mono_k1.{layer}": attention, f"mono_k2.{layer}": MOE}
    assert two == halves
    assert one == (
        halves if name == "mtp3" else {f"mono_layer.{layer}": attention | MOE}
    )
    apart = {m.kind for m in walked if not m.mono and not m.passes}
    assert apart == {"embedding", *HEAD, *["accept"] * (name == "mtp3")}
    assert {m.layer for m in walked if m.mono} == set(range(61))


@pytest.mark.parametrize(
    "name,requests,query,kernels",
    [
        ("plain", 1, 1, {"mono_layer": 61}),
        ("plain", 2, 1, {"mono_k1": 61, "mono_k2": 61}),
        ("plain", 4, 1, {"mono_k1": 61, "mono_k2": 61}),
        ("mtp3", 1, 4, {"mono_k1": 61, "mono_k2": 61}),
        ("mtp3", 2, 4, {"mono_k1": 61, "mono_k2": 61}),
    ],
)
def test_a_served_decode_prices_each_kernel_as_one_launch(
    name, requests, query, kernels
):
    step, rows = _decode(requests, query), requests * query
    walks, held = _walks(name), collections.defaultdict(list)
    for m in walks["off"]:
        if m.layer < 0 or m.name.endswith(".index_lists"):
            continue
        m, moe = dataclasses.replace(m, quantized=()), m.kind == "moe"
        half = "k2" if moe or ".ffn." in m.name else "k1"
        if m.kind == "mhc" and (m.layer, "k1") in held:
            half = "k2"
        kernel = "layer" if rows == 1 else half
        held[m.layer, "k1"] += []
        held[m.layer, kernel].append(m)
    price, count = collections.Counter(), collections.Counter()
    for (_, kernel), own in held.items():
        if own:
            one = one_kernel(f"mono_{kernel}", own, step)
            assert one.comm
            price[f"roofline.mono_{kernel}"] += kernel_seconds(one)
            count[f"mono_{kernel}"] += 1
    assert count == kernels
    served, off = (_seconds(walks[at], step) for at in ("served", "off"))
    own = {term: s for term, s in served.items() if ".mono_" in term}
    assert own == pytest.approx(dict(price))
    assert sum(served.values()) < sum(off.values())
    # Its metadata's launch, in place of the two that write the lists. Its draft stays
    # ATOM's, and writes a list before each of its two later passes.
    written = ".index_lists", ".block_tables"
    lists = [m for m in walks["served"] if m.name.endswith(written)]
    floor = _machine().value("device.kernel_floor_s")
    draft = {"draft roofline.launch": 2 * floor} if name == "mtp3" else {}
    assert _seconds(lists, step) == {"roofline.launch": floor} | draft
    assert _seconds(_native(lists), step) == {"roofline.launch": 2 * floor} | draft


@pytest.mark.parametrize("rows", [1, 4])
def test_a_kernel_moves_its_weights_its_kv_and_the_streams_it_takes_and_hands_on(rows):
    """No row one of its modules writes for the next."""
    walked, step, hidden = _walks()["served"], _decode(rows), 7168
    seam, streams = 24 * 4 * hidden * 4, 2 * rows * 4 * hidden * 2
    k1 = seam + (2048 + 2048) * hidden + 8192 * 1536 + 2048 * 4096
    k1 += 2 * 2048 * hidden  # the compressor's
    k1 += 8192 * 1536 + 2 * (64 + 512) * hidden  # the indexer's
    # A window of 128 that holds the new row, every fourth token's pooled entry and its
    # fp4 index key read, the window's int32 list, and the new row of the indexer's
    # own window stored.
    k1 += rows * ((128 + 256) * 512 + 256 * 128 / 2 + 128 + 4 * 128)
    k2 = seam + 2 * 384 * hidden + 3 * 384 * hidden
    k2 += reached(384, 6, rows) * expert(384, hidden, pad=4)
    if rows == 1:
        return moves(walked, "mono_layer.2", step, k1 + k2 + streams)
    moves(walked, "mono_k1.2", step, k1 + streams)
    moves(walked, "mono_k2.2", step, k2 + streams)


@pytest.mark.parametrize(
    "change,serves",
    [
        ("served", {1, 2, 3, 4}),
        ("bf16 experts", set()),
        ("prefix cache", set()),
        ("experts", set()),
        ("q_norm", set()),
        ("indexer", set()),
        ("geometry", set()),
        ("short", set()),
        ("three", {1, 2}),
        ("sixteens", set()),
        ("evens", {1, 2, 3, 4}),
        ("eager", {1, 2, 4}),
    ],
)
def test_mono_serves_the_decodes_its_profile_and_the_runners_graphs_admit(
    change, serves
):
    walked = _walks()[change]
    native = _native(walked)
    for requests in range(1, 7):
        step = _decode(requests)
        terms = _seconds(walked, step)
        assert any(".mono_" in t for t in terms) == (requests in serves)
        assert (terms == _seconds(native, step)) == (requests not in serves)


def test_one_request_in_a_graph_of_two_runs_its_own_row_in_mono_or_in_atoms_modules():
    """The plain profile launches the one row, and only the head's modules run the
    graph's two. The drafted profile refuses it, and ATOM's graph of two runs."""
    plain, mtp3 = _walks()["evens"], _walks("mtp3")["evens"]
    one, wide = _decode(1), dataclasses.replace(_decode(1), graph_rows=2)
    own, two = _seconds(plain, one), _seconds(plain, _decode(2))
    head = {f"roofline.{kind}": two[f"roofline.{kind}"] for kind in HEAD}
    assert "roofline.mono_layer" in own
    assert _seconds(plain, wide) == own | head
    wide = dataclasses.replace(_decode(1, 4), graph_rows=2)
    assert _seconds(mtp3, wide) == _seconds(_native(mtp3), wide)
    assert "roofline.mono_k1" in _seconds(mtp3, _decode(2, 4))


def test_a_layer_that_reuses_a_selection_runs_no_indexer_and_reads_the_keys():
    """A layer of ratio 4 selects on every fourth of the 30, natively and in Mono."""
    plain, reuse = _walks()["off"], _walks("reuse")
    held = {m.name: m for m in plain}
    for walked in reuse["served"], reuse["off"]:
        scored = {m.layer for m in walked if ".indexer" in m.name}
        attention = [m for m in walked if m.kind == "sparse_attention"]
        ratio = [m for m in attention if m.dims[3] == 4]
        reused = {m.layer for m in ratio} - scored
        assert (len(ratio), len(reused)) == (30, 22)
        for m in attention:
            dims = held[m.name].dims
            assert m.dims == ((*dims[:5], 0, 0, 0, 4) if m.layer in reused else dims)
        gone = {n for n, m in held.items() if ".indexer" in n and m.layer in reused}
        assert gone and {m.name for m in walked} == held.keys() - gone
    step = _decode(1)
    assert "roofline.mono_layer" in _seconds(reuse["served"], step)
    for own, all_score in (reuse["served"], _walks()["served"]), (reuse["off"], plain):
        now, was = _seconds(own, step), _seconds(all_score, step)
        assert sum(now.values()) < sum(was.values())


@pytest.mark.parametrize("name,query", [("plain", 1), ("mtp3", 4)])
def test_a_step_that_samples_or_returns_logprobs_runs_atoms_modules(name, query):
    walks, step = _walks(name), _decode(2, query)
    sampled = dataclasses.replace(step, samples=True)
    assert _seconds(walks["served"], sampled) == _seconds(walks["off"], step)
    # Another model's Mono serves it: no module of its is `live`.
    other = [dataclasses.replace(m, live=False) for m in walks["served"]]
    assert _seconds(other, sampled) == _seconds(other, step)


def test_a_step_mono_does_not_serve_prices_its_modules_alone():
    walks, mtp3 = _walks(), _walks("mtp3")
    for walked in walks, mtp3:
        assert walked["off"] == _native(walked["served"])
    prefill, row = (512, 1024, False), (1, 1024, True)
    uneven = _step(row, (2, 1024, True))
    for step in _step(prefill), _step(prefill, row), uneven, _decode(8):
        assert _seconds(walks["served"], step) == _seconds(walks["off"], step)
    for step in _decode(3, 4), _decode(4), _step((4, 1024, True), row):
        assert _seconds(mtp3["served"], step) == _seconds(mtp3["off"], step)
    assert not [m for m in mtp3["served"] if m.passes and m.mono]
    assert [m for m in mtp3["served"] if m.passes]
