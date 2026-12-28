# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A verify step Qwen3.8 Mono serves, each layer of the target and its MTP drafter's
priced as the one kernel Mono runs it in, but the PLE block ATOM runs before a layer,
and every other step as its modules price alone."""

import functools

import pytest
from test_backend_step_roofline_qwen38 import ARGS, CONFIG, json
from test_roofline_glm52_mono import launched, one_launch_a_kernel, walks
from test_roofline_kimi_mono_launches import _bare, _machine, _step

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
    # ATOM runs the target native too where it refuses the drafter's layer.
    assert not [m for m in (*off, *_qwen38(quantized=True)[0]) if m.mono]


@pytest.mark.parametrize("requests", [1, 4])
def test_a_served_verify_prices_a_layer_as_one_launch_and_moves_no_work(requests):
    one_launch_a_kernel(_qwen38()[0], _step(*[(4, 1024, True)] * requests), 48)


@pytest.mark.parametrize(
    "rows,first,later",
    [
        ([(4, 1024, True)] * 4, 1, 2),
        ([(1, 1024, True)], 0, 2),
        ([(4, 1024, False)], 0, 2),
        ([(4, 1024, True)] * 5, 0, 0),
    ],
    ids=["verify", "1 token", "prefill", "5 requests"],
)
def test_the_drafter_runs_its_kernel_on_the_passes_mono_takes(rows, first, later):
    walked, step = _qwen38()[0], _step(*rows)
    cost = StepRooflineBackend(_machine(), walked).price(step)
    alone = StepRooflineBackend(_machine(), _bare(walked)).price(step)
    kernels = [t.seconds for t in cost.draft_terms if t.name.endswith("mono_layer")]
    layer = [m for m in walked if m.mono and m.passes]
    price = later * launched(layer, _step(*[(1, 1024, True)] * len(rows)))
    price += first * launched(layer, step)

    assert (cost.terms == alone.terms) == (not first)
    assert sum(kernels) == pytest.approx(price)
    assert (cost.draft_terms == alone.draft_terms) == (not later)
