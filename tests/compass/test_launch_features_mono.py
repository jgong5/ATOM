# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A recording runner's DeepSeek-V4.1 mono route (`launch_features.Mono`).

ATOM's routing wrapper and its draft's, as a DEP8 runner holds them, stood in
for: a live step's verdicts are the ones its wrapper gave, a replay's the
width its graph was captured at; the record's key states the runners' plans,
and a step's view predicts what was observed. A host key stating a mono plan
reads back the mono provider.
"""

from types import SimpleNamespace

from test_mono_route import TP8, decode

from atom.compass.backends import launch_features, mono
from atom.compass.backends.launch_features import LaunchFeatures, Mono


class _Kernels:
    def __init__(self, held=(), what="V4.1 mono"):
        self._held, self._refused, self._what = dict.fromkeys(held), set(), what

    def prepare(self, rows):
        self._held[rows] = "launchers"
        return True


class _Lazy:
    def __init__(self, plan, held=()):
        self.enabled, self.calls = True, []
        self.runner = SimpleNamespace(plan=plan, kernels=_Kernels(held))

    def ready(self, rows):
        self.calls.append(rows)
        return self.runner.kernels.prepare(rows)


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


def _runner(monkeypatch, tmp_path=None, models=None):
    from atom.compass import parity

    target, draft = models or _models()
    monkeypatch.setattr(launch_features, "mono_models", lambda r: (target, draft))
    config = SimpleNamespace(
        speculative_config=SimpleNamespace(num_speculative_tokens=5),
        parallel_config=SimpleNamespace(data_parallel_rank=3),
        enable_rapidserve=False,
    )
    if tmp_path is not None:
        monkeypatch.setenv(parity.ENV, str(tmp_path))
    runner = SimpleNamespace(config=config, rank=0, run_model=lambda *a: "ran")
    return runner, target, draft


def test_a_recording_runner_observes_the_route_its_runners_took(monkeypatch):
    runner, target, draft = _runner(monkeypatch)
    provider = Mono(LaunchFeatures())
    provider.install(runner)
    plan = provider.recorded(runner)["mono"]
    assert plan["target"]["held"] == list(range(6, 49, 6))
    assert plan["target"]["mega_from"] == 37 and plan["draft"]["max_requests"] == 2
    # A live step: the context write asks the wrapper; the draft runs its block.
    runner.run_model()
    target.serves_step(42)
    import torch

    draft.block_backbone(torch.zeros(3), None, None)
    assert provider.observe(runner) == mono.features(("mega", "std"))
    # A replay: nothing asked; the captured width's verdict, by running_bs.
    runner.run_model()
    runner.compass_mono_seen["mode"] = SimpleNamespace(running_bs=2)
    observed = provider.observe(runner)
    assert observed == mono.features(("mono", "mono"))
    graphs = {"mono": plan}
    assert provider.predict(decode(2), graphs) == observed
    assert provider.predict(decode(7), graphs) == mono.features(("mega", "std"))


def test_a_mono_record_key_states_the_mono_provider():
    graphs = {"architecture": "DeepseekV41ForCausalLM", "mono": TP8}
    launch, _ = launch_features.stated({"engine": {launch_features.GRAPHS: graphs}})
    assert isinstance(launch, Mono) and set(mono.FEATURES) <= set(launch.features)
    plain = launch_features.stated({"engine": {launch_features.GRAPHS: {
        "architecture": "DeepseekV41ForCausalLM"}}})[0]  # fmt: skip
    assert not isinstance(plain, Mono)
