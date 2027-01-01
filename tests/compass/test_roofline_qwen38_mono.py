# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A verify step Qwen3.8 Mono serves, each layer of the target and its MTP drafter's
priced as the one kernel Mono runs it in, but the PLE block ATOM runs before a layer,
and every other step as its modules price alone."""

import dataclasses
import functools

import pytest
from test_backend_step_roofline_qwen38 import ARGS, CONFIG, json
from test_roofline_glm52_mono import launched, one_launch_a_kernel, walks
from test_roofline_kimi_mono_launches import _machine, _step, expert, moves, reached

from compass.pricing.roofline.step_roofline import StepRooflineBackend


@functools.cache
def _qwen38(quantized=False) -> list:
    """Qwen3.8-Flash-Next at TP 1 under MTP3, the 48 layers Mono asks for, as
    served, its drafter `quantized` online or not, and with mono off."""
    config = json.loads(CONFIG.read_text())
    config["text_config"].pop("quantization_config", None)
    own = ["lm_head", "*mlp.gate", "*shared_expert*", "*hyper_connection*", "*.ple.*"]
    own += ["*visual*"]
    skip = [*own, "mtp.*", "*embed_tokens*", "*linear_attn.*", "*self_attn.*"]
    online = [*own, "*mlp.experts*", "*indexer*"] + ["mtp.*"] * (not quantized)
    off = {"ATOM_MONO_ENABLE": "0"}
    return walks(config, skip, online, *ARGS[:-1], "3", envs=[off])


def test_every_layer_is_one_kernel_but_the_block_before_it_the_drafters_too():
    walked, off = _qwen38()
    apart = {m.name for m in walked if m.layer >= 0 and not m.mono}
    drafted = {m.name for m in walked if m.passes and m.mono}

    assert apart and all(".layers.1.ple." in name for name in apart)
    assert drafted == {m.name for m in walked if m.passes and ".layers.0." in m.name}
    head = {m.name for m in walked if m.head and m.mono}
    assert head == {name for name in drafted if ".layers.0.mlp" in name}
    # ATOM runs the target native too where it refuses the drafter's layer.
    assert not [m for m in (*off, *_qwen38(quantized=True)[0]) if m.mono]


@pytest.mark.parametrize("requests", [1, 4])
def test_a_served_verify_prices_a_layer_as_one_launch_and_moves_no_work(requests):
    one_launch_a_kernel(_qwen38()[0], _step(*[(4, 1024, True)] * requests), 48)


@pytest.mark.parametrize(
    "rows,target,passes",
    [
        ([(4, 1024, True)] * 4, 1, 3),
        ([(1, 1024, True)], 48, 3),
        ([(4, 1024, False)], 48, 3),
        ([(4, 1024, True)] * 5, 48, 3),
    ],
    ids=["verify", "1 token", "prefill", "5 requests"],
)
def test_a_launch_opens_each_step_and_each_pass_mono_takes(rows, target, passes):
    """One floor each, 1.4576 us: it writes a few integers a request. Where Mono runs no
    kernel, one picks the experts of each of the 48 layers, and of a draft pass."""
    cost = StepRooflineBackend(_machine(), _qwen38()[0]).price(_step(*rows))
    for terms, launches in (cost.terms, target), (cost.draft_terms, passes):
        opening = sum(t.seconds for t in terms if t.name.endswith("roofline.launch"))
        assert opening * 1e6 == pytest.approx(1.4576 * launches, rel=1e-4)


@pytest.mark.parametrize("requests", [1, 4])
def test_a_kernel_moves_its_weights_its_kv_and_the_streams_it_takes_and_hands_on(
    requests,
):
    """No row one of its modules writes for the next, of a layer of either attention."""
    step, hidden, n = _step(*[(4, 1024, True)] * requests), 2560, 4 * requests
    streams, mix = 4 * hidden, 2 * (324 + 320) * 4 * hidden * 2
    mlp = (513 + 1280 + 640) * hidden * 2
    mlp += reached(512, 10, n) * expert(640, hidden, pad=4)
    moved = mix + mlp + 6144 * hidden + 2 * n * streams * 2
    # The recurrence reads each request's state and stores each token's k, u and gate.
    linear = (16384 + 96 * 2) * hidden + requests * 48 * 128 * 128 * 4
    linear += n * 48 * (2 * 128 * 2 + 4)
    # K and V of two heads, an fp32 scale each, and an index key every four tokens.
    kv = 1024 * requests * 2 * 2 * (256 + 4) + requests * 256 * 128 * 2
    sparse = (13312 + 640 * 2) * hidden + kv
    moves(_qwen38()[0], "mono_layer.6", step, moved + linear)
    moves(_qwen38()[0], "mono_layer.3", step, moved + sparse)


def _drafts(cost) -> dict:
    return {t.name: t.seconds for t in cost.draft_terms}


@pytest.mark.parametrize(
    "rows,first,later",
    [
        ([(4, 1024, True)] * 4, 1, 2),
        ([(1, 1024, True)], 0, 2),
        ([(3, 1024, True)], 0, 2),
        ([(4, 1024, False)], 0, 2),
        ([(4, 1024, True)] * 5, 0, 0),
    ],
    ids=["verify", "1 token", "3 tokens", "prefill", "5 requests"],
)
def test_the_drafter_runs_its_kernel_on_the_passes_mono_takes(rows, first, later):
    (walked, off), step = _qwen38(), _step(*rows)
    cost = StepRooflineBackend(_machine(), walked).price(step)
    alone = StepRooflineBackend(_machine(), off).price(step)
    kernels = [t.seconds for t in cost.draft_terms if t.name.endswith("mono_layer")]
    layer = [m for m in walked if m.mono and m.passes]
    price = later * launched(layer, _step(*[(1, 1024, True)] * len(rows)))
    price += first * launched(layer, step)

    assert (cost.terms == alone.terms) == (not first)
    assert sum(kernels) == pytest.approx(price)
    assert (_drafts(cost) == pytest.approx(_drafts(alone))) == (not later)


@pytest.mark.parametrize(
    "rows,own",
    [
        ([(3, 1024, True)], {}),
        ([(4, 1024, False)], {}),
        ([(4, 1024, False)], {"produces_output": False}),
        ([(4, 1024, True)] * 3, {"draft_bs": 4}),
    ],
    ids=["3 tokens", "prefill", "chunk", "pad row"],
)
def test_a_first_pass_mono_does_not_split_runs_its_layer_on_every_row(rows, own):
    step, costs = dataclasses.replace(_step(*rows), **own), []
    for walked in _qwen38():
        first = [dataclasses.replace(m, passes=min(m.passes, 1)) for m in walked]
        costs.append(_drafts(StepRooflineBackend(_machine(), first).price(step)))
    assert costs[0] == pytest.approx(costs[1])
