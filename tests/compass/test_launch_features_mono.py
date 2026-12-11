# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A recording runner's DeepSeek-V4.1 mono route (`parity.mono`), and the host
key that states it (`launch_features.Mono`).

ATOM's routing wrapper and its draft's, as a DEP8 runner holds them, stood in
for: a live step's verdicts are the ones its wrapper gave, a replay's the
width its graph was captured at; the record's key states the runners' plans,
and a step's view predicts what was observed. A host key stating a mono plan
reads back the mono provider; one without reads as before.
"""

import sys
from types import SimpleNamespace

import torch
from test_mono_route import TP8, decode

from atom.compass.backends import launch_features, mono
from atom.compass.backends.launch_features import (
    GRAPHS,
    SHORT,
    SHORT_ENV,
    DeepseekV41,
    LaunchFeatures,
    Mono,
    ShortLaunch,
)
from atom.compass.parity import mono as parity_mono

V41 = "DeepseekV41ForCausalLM"
DISPATCH = "atom.models.deepseek_v41.mono.dispatch"


class _Kernels:
    def __init__(self, held=()):
        self._held, self._refused = dict.fromkeys(held), set()


class _Lazy:
    def __init__(self, plan, held=()):
        self.enabled = True
        self.runner = SimpleNamespace(plan=plan, kernels=_Kernels(held))


def _models(dp=8):
    """A V4.1 mono routing wrapper and its draft's, as DEP8's runner holds them."""
    plan = SimpleNamespace(
        max_rows=48, experts_mega=lambda s: s * dp > 288, tok_par=lambda s: False
    )
    target = SimpleNamespace(
        _plan=plan,
        _mono=_Lazy(plan, held=range(6, 49, 6)),
        verify_head=SimpleNamespace(serves_step=None),
    )
    target.serves_step = lambda rows, embeds=False: rows <= 48
    draft = SimpleNamespace(
        _max_requests=2,
        _served=False,
        model=SimpleNamespace(block_size=5),
        _mono=_Lazy(SimpleNamespace(block_rows=5, max_rows=10), held=(5, 10)),
    )

    def backbone(input_ids, positions, num_draft):
        draft._served = input_ids.numel() <= 2
        return "out"

    draft.block_backbone = backbone
    return target, draft


def _runner(monkeypatch):
    target, draft = _models()
    monkeypatch.setattr(parity_mono, "mono_models", lambda r: (target, draft))
    config = SimpleNamespace(
        speculative_config=SimpleNamespace(num_speculative_tokens=5)
    )
    runner = SimpleNamespace(config=config, run_model=lambda *a: "ran")
    return runner, target, draft


def test_a_recording_runner_observes_the_route_its_runners_took(monkeypatch):
    runner, target, draft = _runner(monkeypatch)
    provider = parity_mono.Recording(LaunchFeatures())
    provider.install(runner)
    plan = provider.recorded(runner)[mono.KEY]
    assert plan["target"]["held"] == list(range(6, 49, 6))
    assert plan["target"]["mega_from"] == 37 and plan["draft"]["max_requests"] == 2
    assert plan["target"]["on"] and plan["draft"]["on"]
    # A live step: the context write asks the wrapper; the draft runs its block.
    assert runner.run_model() == "ran"
    target.verify_head.serves_step(42)
    draft.block_backbone(torch.zeros(3), None, None)
    assert provider.observe(runner) == mono.features(("mega", "std"))
    # A replay: nothing asked; the captured width's verdict, by running_bs.
    runner.run_model()
    runner.compass_mono_seen["mode"] = SimpleNamespace(running_bs=2)
    observed = provider.observe(runner)
    assert observed == mono.features(("mono", "mono"))
    graphs = {mono.KEY: plan}
    assert provider.predict(decode(2), graphs) == observed
    assert provider.predict(decode(7), graphs) == mono.features(("mega", "std"))


def test_a_recording_runner_takes_the_mono_route_where_atom_wrapped_its_model(
    monkeypatch,
):
    """ATOM's installer wrapped the model, here under torch.compile's module,
    and the drafter's model: the architecture's provider with the mono route.
    A model it did not wrap, or a process that never imported its wrappers,
    keeps the architecture's provider."""

    class MonoDecodeModel:
        pass

    class MonoDraftModel:
        pass

    wrappers = SimpleNamespace(
        MonoDecodeModel=MonoDecodeModel, MonoDraftModel=MonoDraftModel
    )
    monkeypatch.setitem(sys.modules, DISPATCH, wrappers)
    config = SimpleNamespace(hf_config=SimpleNamespace(architectures=[V41]))
    wrapped, draft = MonoDecodeModel(), MonoDraftModel()
    runner = SimpleNamespace(
        config=config,
        model=SimpleNamespace(_orig_mod=wrapped),
        drafter=SimpleNamespace(model=draft),
    )
    launch = parity_mono.for_runner(runner)
    assert isinstance(launch, parity_mono.Recording)
    assert isinstance(launch.base, DeepseekV41)
    assert parity_mono.mono_models(runner) == (wrapped, draft)
    plain = SimpleNamespace(config=config, model=SimpleNamespace())
    assert parity_mono.for_runner(plain) is launch_features.REGISTRY[V41]
    monkeypatch.delitem(sys.modules, DISPATCH)
    unwrapped = SimpleNamespace(config=config, model=SimpleNamespace(_orig_mod=wrapped))
    assert parity_mono.for_runner(unwrapped) is launch_features.REGISTRY[V41]


def test_a_mono_record_key_states_the_mono_provider(monkeypatch):
    recorded = {
        **TP8,
        "target": {**TP8["target"], "on": True, "held": [6]},
        "draft": {**TP8["draft"], "on": True, "held": [5]},
    }
    key = {"engine": {GRAPHS: {"architecture": V41, mono.KEY: recorded}}}
    launch, _ = launch_features.stated(key)
    assert isinstance(launch, Mono) and isinstance(launch.base, DeepseekV41)
    assert launch.features == (*DeepseekV41.features, *mono.FEATURES)
    # A key without a mono plan reads as before.
    plain = launch_features.stated({"engine": {GRAPHS: {"architecture": V41}}})[0]
    assert plain is launch_features.REGISTRY[V41]
    # The short-launch feature still wraps it.
    monkeypatch.setenv(SHORT_ENV, "1")
    short, _ = launch_features.stated(key)
    assert isinstance(short, ShortLaunch) and isinstance(short.base, Mono)
    assert {SHORT, *mono.FEATURES} <= set(short.features)
