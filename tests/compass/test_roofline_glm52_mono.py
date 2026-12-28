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
from test_backend_step_roofline_v4 import _module
from test_roofline_kimi_mono_launches import _bare, _machine, _step
from test_run_modules_mtp import HERE

from compass.cost.shape import sum_tokens
from compass.cost.work import Work, _work
from compass.pricing.roofline.step_roofline import StepRooflineBackend, _moe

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
def _glm52(drafts=3) -> list:
    """GLM-5.2's first eleven layers at TP4, three dense ones, then MoE ones the
    fourth and eighth of which select their own top k, and its MTP drafter: as
    served, with the indexer in the kernel, and with mono off."""
    config = {**GLM53, "num_hidden_layers": 11}
    own = ["lm_head", "*embed_tokens*", "*.mlp.gate", "model.layers.11*"]
    skip = [*own, "*self_attn.*", "model.layers.[012].*"]
    envs = {"ATOM_GLM52_FUSED_INDEXER": "1"}, {"ATOM_MONO_ENABLE": "0"}
    args = "-tp", "4", "--block-size", "16", *MTP3[:-1], str(drafts)
    return walks(config, skip, [*own, "*.mlp.*expert*"], *args, envs=envs)


def launched(modules, step) -> float:
    """The price of one kernel that runs `modules` on `step`, a `head` one on a row a
    request, on their summed work."""
    tokens, work = sum_tokens(step.requests), Work()
    for m in modules:
        rows = len(step.requests) if m.head else tokens
        alone = sum(_moe(m, step, rows), Work()) if m.kind == "moe" else None
        work += alone or _work(m, step, tokens, rows) or Work()
    own = dataclasses.replace(work, launches=0, comm=())
    return max(_module(w, _machine()) for w in (own, Work(comm=work.comm)))


#: The fields that place a module in a kernel, as one that ATOM launches holds them.
NATIVE = {"mono": (), "steps": (), "again": (), "mono_dims": ()}


def one_launch_a_kernel(walked, step, kernels: int) -> None:
    """`step`'s target runs `kernels` layers in one kernel each, priced on their
    modules' summed work, and holds each module once, at its `mono_dims` where it has
    them, and those run `again` twice."""
    backend, tokens = StepRooflineBackend(_machine(), walked), sum_tokens(step.requests)
    layers, moved = collections.defaultdict(list), collections.Counter()
    plain = {"name": "", "layer": -1, **NATIVE}
    for m in walked:
        if m.mono and not m.passes:
            if m.again:
                m = dataclasses.replace(m, dims=m.again, ranks=1, fused=False)
                moved[dataclasses.replace(m, **plain)] += 1
            elif m.mono_dims:
                moved[dataclasses.replace(m, **plain)] -= 1
                m = dataclasses.replace(m, dims=m.mono_dims)
                moved[dataclasses.replace(m, **plain)] += 1
            layers[m.layer].append(m)
    terms = {t.name: t.seconds for t in backend.price(step).terms}
    assert len(layers) == kernels
    price = sum(launched(layer, step) for layer in layers.values())
    assert terms["roofline.mono_layer"] == pytest.approx(price)
    held = collections.Counter()
    for m, count in backend._kernels(step, tokens)[0].items():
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
    assert again == {(n, name): dims for n in (6, 10) for name, dims in INDEXER.items()}
    assert not [m for m in fused if 3 <= m.layer < 11 and (m.again or not m.mono)]
    for walked in (served, fused):
        assert not [m for m in walked if (m.layer < 3 or m.passes) and m.mono]
    assert off == [dataclasses.replace(m, **NATIVE) for m in served]
    # A checkpoint whose experts are no MXFP4 the kernels read.
    assert not [m for m in _glm53("-tp", "4", *MTP3)[0] if m.mono]


@pytest.mark.parametrize("requests,drafts", [(1, 3), (2, 3), (1, 4)])
def test_a_served_verify_prices_a_layer_as_one_launch(requests, drafts):
    for walked in _glm52(drafts)[:2]:
        one_launch_a_kernel(walked, _step(*[(drafts + 1, 1024, True)] * requests), 8)


def test_a_kernel_runs_the_projection_unpadded_and_atom_launches_it_padded():
    served, fused, off = _glm52()
    verify, one = _step((4, 1024, True)), _step((1, 1024, True))
    # Alone on a served step, the 2 selecting layers', before their kernels.
    for walked, step, kernels, alone in (
        (served, verify, 8, 2),
        (fused, verify, 8, 0),
        (served, one, 0, 8),
        (off, verify, 0, 8),
    ):
        backend, ran = StepRooflineBackend(_machine(), walked), collections.Counter()
        for m, count in backend._kernels(step, sum_tokens(step.requests))[0].items():
            for part in m.parts or [m]:
                ran[part.dims, bool(m.parts)] += count
        assert (ran[UNPADDED, True], ran[PADDED, True]) == (kernels, 0)
        assert ran[PADDED, False] == alone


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
