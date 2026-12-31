# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A verify step GLM-5.2 Mono serves, each MoE layer priced as the one kernel Mono
runs it in, its indexer apart where ATOM launches it apart, and every other step as
its modules price alone. The build owns its process, the driverless declarations
being process-global."""

import base64
import collections
import dataclasses
import functools
import json
import pickle

import pytest
import test_backend_step_roofline_mla as mla
from test_backend_step_roofline_dsa import GLM53, MTP3, _glm53
from test_roofline_kimi_mono_launches import (
    _bare,
    _held,
    _machine,
    _step,
    expert,
    kernel_seconds,
    moves,
    one_kernel,
    reached,
)
from test_run_modules_mtp import HERE

from compass.cost.shape import sum_tokens
from compass.cost.work import _work
from compass.pricing.roofline.step_roofline import StepRooflineBackend

#: The experts' MXFP4, and the fp8 that ATOM's recipes quantize the rest to online.
FP4 = json.loads((HERE / "deepseek_r1_0528_mxfp4_config.json").read_text())
FP4 = FP4["quantization_config"] | {"layer_quant_config": {}}
#: The model walked as ATOM serves it, and under each environment of `argv`'s.
WALKS = """
import base64, json, os, pickle, sys
(args, envs), root = json.loads(sys.argv[1]), sys.argv[2]
from compass.engines.atom.run.modules import _build, drafter, walk
config, tree = _build(root + "/model", 1, args, "gfx950", root)
draft, walks = drafter(config), []
for env in ({}, *envs):
    os.environ.update(env)
    walks.append(walk(tree, draft))
print(base64.b64encode(pickle.dumps(walks)).decode())
"""


def walks(config: dict, skip: list, online: list, *args, envs=()) -> list:
    """`config` at `args`, its fp4 weights but `skip`, fp8 online but `online`."""
    quant = {"global_quant_config": "ptpc_fp8", "exclude_layer": online}
    args = [*args, "--online_quant_config", json.dumps(quant)]
    config = {**config, "quantization_config": {**FP4, "exclude": skip}}
    return pickle.loads(
        base64.b64decode(mla._printed(WALKS, json.dumps([args, envs]), config))
    )


@functools.cache
def _glm52(drafts=3, selects=6) -> list:
    """GLM-5.2's first eleven layers at TP4, three dense ones, then MoE ones the
    fourth and eighth of which select their own top k, or `selects` and the fourth
    past it, and its MTP drafter: as served, with the indexer in the kernel, and with
    mono off."""
    kinds = [
        "full" if n in (0, 1, 2, selects, selects + 4) else "shared" for n in range(12)
    ]
    config = {**GLM53, "num_hidden_layers": 11, "indexer_types": kinds}
    own = ["lm_head", "*embed_tokens*", "*.mlp.gate", "model.layers.11*"]
    skip = [*own, "*self_attn.*", "model.layers.[012].*"]
    envs = {"ATOM_GLM52_FUSED_INDEXER": "1"}, {"ATOM_MONO_ENABLE": "0"}
    args = "-tp", "4", "--block-size", "16", *MTP3[:-1], str(drafts)
    return walks(config, skip, [*own, "*.mlp.*expert*"], *args, envs=envs)


def launched(modules, step, kernel="mono_layer") -> float:
    """The price of the one `kernel` that runs `modules` on `step` (`one_kernel`)."""
    work = one_kernel(kernel, modules, step)
    return kernel_seconds(work)


#: The fields that place a module in a kernel, as one that ATOM launches holds them.
NATIVE = {"mono": (), "steps": (), "again": (), "apart": ()}
NATIVE |= {"mono_dims": (), "mono_fp8": 0, "other": None}
NATIVE |= {"full": False, "exact": False}


def one_launch_a_kernel(walked, step, kernels: int) -> None:
    """`step`'s target runs `kernels` layers in one kernel each, priced on their
    modules' summed work, and holds each module once, at its `mono_dims` and `mono_fp8`
    where it has them and not `quantized`, those run `again` twice, what runs `apart`
    in place of a module's own launch, the final norm among them."""
    backend, tokens = StepRooflineBackend(_machine(), walked), sum_tokens(step.requests)
    layers, moved = collections.defaultdict(list), collections.Counter()
    plain = {"name": "", "layer": -1, **NATIVE}
    for m in walked:
        if m.mono and not m.passes:
            own = dataclasses.replace(m, **plain)
            final = m.mono[0][1] == m.kind
            moved.update(m.apart)
            moved[own] -= bool(m.apart or final)
            if final:
                continue
            if m.again:
                dims = m.again + tuple(map(abs, m.dims[len(m.again) :]))
                m = dataclasses.replace(m, dims=dims, ranks=1, fused=False)
                m = dataclasses.replace(m, quantized=())
                moved[dataclasses.replace(m, **plain)] += 1
            elif m.mono_dims or m.mono_fp8 or m.quantized:
                moved[dataclasses.replace(m, **plain)] -= 1
                m = dataclasses.replace(m, dims=m.mono_dims or m.dims, quantized=())
                kept = {**plain, "mono_fp8": m.mono_fp8}
                moved[dataclasses.replace(m, **kept)] += 1
            layers[m.layer].append(m)
    terms = {t.name: t.seconds for t in backend.price(step).terms}
    assert len(layers) == kernels
    price = sum(launched(layer, step) for layer in layers.values())
    assert terms["roofline.mono_layer"] == pytest.approx(price)
    held = collections.Counter()
    for m, count in _held(backend, step, tokens):
        for part in m.parts or [m]:
            held[part] += count
    assert held == backend.shapes + moved


#: The QKV projection's `dims` in the kernel, which pads no product, and launched alone.
UNPADDED, PADDED = (2048 + 512 + 64, 6144), (2688, 6144)
#: What feeds the indexer, and its `dims` in the kernel.
INDEXER = {
    "input_layernorm": (6144,),
    "self_attn.fused_qkv_a_proj": UNPADDED,
    "self_attn.q_a_layernorm": (2048,),
}


def test_a_moe_layer_is_one_kernel_and_its_indexer_apart_unless_the_kernel_holds_it():
    served, fused, off = _glm52()

    at = {(m.layer, m.name.split(f"layers.{m.layer}.")[-1]): m for m in served}
    apart = {key for key, m in at.items() if key[0] >= 3 and not (m.mono or m.passes)}
    assert {(6, "self_attn.indexer.wq_b"), (10, "self_attn.indexer.wq_b")} <= apart
    assert all(name.startswith("self_attn.indexer") for _, name in apart)
    again = {key: m.again for key, m in at.items() if m.again}
    rerun = {(n, name): dims for n in (6, 10) for name, dims in INDEXER.items()}
    first = {(3, "input_layernorm"): (6144,)}  # its input reduced before it
    assert again == rerun | first
    assert [m.layer for m in fused if m.again] == [3]
    assert not [m for m in fused if 3 <= m.layer < 11 and not m.mono]
    for walked in (served, fused):
        placed = [m for m in walked if (m.layer < 3 or m.passes) and m.mono]
        assert [m.name for m in placed] == ["model.norm"]
    for walked, once in (served, {3, 4, 5, 7, 8, 9}), (fused, set(range(3, 11))):
        qkv = [m for m in walked if m.layer >= 3 and m.name.endswith("qkv_a_proj")]
        assert {m.dims for m in qkv if not m.passes} == {PADDED}
        own = {m.layer: m.mono_dims for m in qkv if m.mono_dims}
        assert own == dict.fromkeys(once, UNPADDED)
    assert off == [dataclasses.replace(m, **NATIVE) for m in served]
    # A checkpoint whose experts are no MXFP4 the kernels read: what is beside its
    # embedding opens the steps whose indexers alone run in Mono's.
    placed = [m.name for m in _glm53("-tp", "4", *MTP3)[0] if m.mono]
    assert placed == ["model.embed_tokens"]


@pytest.mark.parametrize("requests,drafts,selects", [(1, 3, 6), (2, 3, 3), (1, 4, 6)])
def test_a_served_verify_prices_a_layer_as_one_launch(requests, drafts, selects):
    for walked in _glm52(drafts, selects)[:2]:
        one_launch_a_kernel(walked, _step(*[(drafts + 1, 1024, True)] * requests), 8)


@pytest.mark.parametrize(
    "requests,drafts,selects,us",
    [(1, 3, 6, 561.55), (2, 3, 6, 736.74), (1, 4, 6, 608.18), (1, 3, 3, 561.55)],
)
def test_a_served_verify_reduces_once_before_its_first_kernel(
    requests, drafts, selects, us
):
    """The last dense layer's output in a launch of its own, its residual added in
    another, and nothing that runs on what a kernel has reduced: the final norm, a
    selecting layer's own input norm, the first Mono layer's too."""
    step, rows = _step(*[(drafts + 1, 1024, True)] * requests), requests * (drafts + 1)
    for walked, selecting in zip(_glm52(drafts, selects)[:2], (2, 0)):
        assert not any(p.residual for m in walked for p in m.apart)
        backend = StepRooflineBackend(_machine(), walked)
        alone, held = collections.Counter(), _held(backend, step, rows)
        for m, count in held:
            if m.kind == "norm" and m.dims[0] == 6144:
                alone[m.ranks] += count
        assert [(m.dims, n) for m, n in held if m.kind == "hc_mix"] == [
            ((12288, 6144), 1)
        ]
        # The dense layers reduce in five norms, the very first runs on the embedding.
        assert alone == {4: 5 + 1, 1: 1 + 1 + selecting}
        if selecting:
            price = sum(t.seconds for t in backend.price(step).terms)
            assert price * 1e6 == pytest.approx(us, abs=0.01)


@pytest.mark.parametrize("requests", [1, 2])
def test_a_kernel_moves_its_weights_its_kv_and_the_row_it_takes_and_hands_on(requests):
    """No row one of its modules writes for the next, the indexer among them."""
    step, hidden, n = _step(*[(4, 1024, True)] * requests), 6144, 4 * requests
    qkv, q_b, o_proj = 2624 * hidden, 4096 * 2048, hidden * 4096
    kv_b, router = 16 * (192 + 256) * 512, 256 * hidden * 2
    # Each request's entries, the new ones stored and the others read.
    kv = 1024 * requests * (512 + 64)
    moved = qkv + q_b + o_proj + kv_b + router + kv + 2 * n * hidden * 2
    moved += (reached(256, 8, n) + 1) * expert(512, hidden)
    index = q_b + (128 + 2 * 32) * hidden + 1024 * requests * 128
    served, fused, _ = _glm52()
    moves(served, "mono_layer.6", step, moved)
    moves(fused, "mono_layer.6", step, moved + index)


@pytest.mark.parametrize("drafts", [3, 4])
def test_a_kernel_reads_the_index_k_rows_of_the_indexer_it_holds_in_fp8(drafts):
    n = drafts + 1
    step, flops = _step((n, 1024, True)), {"bf16": 2 * n * 160 * 6144}
    own, fp8 = (r * 6144 + 2 * n * (6144 + 160) for r in (2 * 160, 128 + 2 * 32))
    # The three dense layers select too, and ATOM launches their indexers itself.
    for walked, read in zip(_glm52(drafts)[:2], ({own: 5}, {own: 3, fp8: 2})):
        held, backend = collections.Counter(), StepRooflineBackend(_machine(), walked)
        for m, count in _held(backend, step, n):
            for part in m.parts or [m]:
                if part.dims == (160, 6144):
                    work = _work(part, step, n, 1)
                    assert work.flops_by_format == flops
                    held[work.bytes] += count
        assert held == read


@pytest.mark.parametrize(
    "rows,graph",
    [
        ([(4, 1024, True)] * 3, None),
        ([(4, 1024, True)], 4),
        ([(1, 1024, True)], None),
        ([(4, 1024, False)], None),
    ],
    ids=["3 requests", "pad rows", "1 token", "prefill"],
)
def test_a_step_mono_does_not_serve_prices_its_modules_alone(rows, graph):
    walked, step = _glm52()[0], dataclasses.replace(_step(*rows), graph_rows=graph)
    cost = StepRooflineBackend(_machine(), walked).price(step)
    alone = StepRooflineBackend(_machine(), _bare(walked)).price(step)

    assert (cost.terms, cost.draft_terms) == (alone.terms, alone.draft_terms)
