# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A recording runner's DeepSeek-V4.1 mono route (`parity.mono`), and the host
key that states it (`features.Mono`).

ATOM's routing wrapper and its draft's, as a DEP8 runner holds them, stood in
for: a live step's verdicts are the ones its wrapper gave, a replay's the
width its graph was captured at; the record's key states the runners' plans,
and a step's view predicts what was observed. A host key stating a mono plan
reads back the mono provider; one without reads as before.
"""

import json
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_mono_route import TP8, decode
from test_parity_record import GRAPHABLE, LADDER, _config, _drive

from atom.utils import forward_context
from compass.cost.records import read
from compass.engines.atom import features as launch_features
from compass.engines.atom import features as mono
from compass.engines.atom.features import (
    GRAPHS,
    DeepseekV41,
    LaunchFeatures,
    Mono,
    ShortLaunch,
)
from compass.engines.atom.parity import ENV, StepRecording
from compass.engines.atom.parity import mono as parity_mono
from compass.engines.atom.runner import projection
from compass.pricing.step.launch import SHORT, SHORT_ENV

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


@pytest.mark.usefixtures("unpriced")
def test_a_recording_runner_stamps_the_route_its_key_predicts(tmp_path, monkeypatch):
    """ATOM's routing wrapper, stood in for on a recording runner: its verify
    head asks it every step, and it serves a decode within its plan, never a
    prefill. Each line's route is what the record's key predicts from the
    step's view, and the key states the runner's plan."""
    batches = _drive(tmp_path / "simulated", monkeypatch, {0: [0, 1]})[0][0]
    plan = SimpleNamespace(
        max_rows=48, experts_mega=lambda s: False, tok_par=lambda s: False
    )
    target = SimpleNamespace(
        _plan=plan,
        _mono=_Lazy(plan, held=range(1, 49)),
        verify_head=SimpleNamespace(serves_step=None),
    )

    def serves_step(rows, embeds=False):
        mode = forward_context.get_forward_context().context.forward_mode
        return not mode.is_prefill and rows <= plan.max_rows

    target.serves_step = serves_step
    monkeypatch.setattr(parity_mono, "mono_models", lambda r: (target, None))
    monkeypatch.setattr(
        forward_context._forward_context_local, "ctx", None, raising=False
    )

    class _Base:
        """ATOM's forward: settle the step's mode, then run the model under it,
        its verify head asking the routing wrapper."""

        def __init__(self, rank, config):
            self.rank, self.config = rank, config
            self.capture_sizes_np, self.enforce_eager = np.array(LADDER), False
            self.running_tokens_per_dp_rank = np.zeros(1, dtype=np.int32)
            self.tbo_decode_graphs = False
            self.attn_metadata_builder = GRAPHABLE

        def forward(self, batch):
            mode = projection.forward_mode(batch, self)
            context = SimpleNamespace(forward_mode=mode)
            forward_context._forward_context_local.ctx = SimpleNamespace(
                context=context
            )
            return self.run_model()

        def run_model(self):
            mode = forward_context.get_forward_context().context.forward_mode
            target.verify_head.serves_step(mode.running_tokens)
            return "ran"

        def exit(self):
            pass

    class _Recorded(StepRecording, _Base):
        step_clock_ns = staticmethod(time.monotonic_ns)

        @staticmethod
        def device_event(event=None):
            return event or SimpleNamespace(
                query=lambda: True, elapsed_time=lambda _: 1.0
            )

    monkeypatch.setenv(ENV, str(tmp_path / "real"))
    runner = _Recorded(0, _config())
    assert isinstance(runner._launch, parity_mono.Recording)
    runner.host_key = {"engine": {"ladder": LADDER}}
    for batch in batches:
        runner.forward(batch)
    runner.exit()

    key = json.loads((tmp_path / "real" / "dp0.key.json").read_text())
    launch, graphs = launch_features.stated(key)
    assert graphs[mono.KEY]["target"]["held"] == list(range(1, 49))
    lines = read(tmp_path / "real")[0]
    routes = []
    for line, batch in zip(lines, batches, strict=True):
        view = projection.batch_view(
            batch, projection.forward_mode(batch, runner), runner
        )
        assert line["launch"] == launch.predict(view, graphs)
        routes.append(line["launch"]["mono_target"])
    assert set(routes) == {0.0, 1.0}
