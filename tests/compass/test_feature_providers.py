# SPDX-License-Identifier: MIT
"""Step feature providers asked through the engine-neutral seam
(`compass.cost.features`), by engine and architecture.

ATOM's providers, asked so, give what its recorded runs stamped: a
DeepSeek-V4 record's `recorded` graph sets and each step's observed split
are what the provider its key states `predict`s from the step's view, and
its `split` of a prefill line is the one the runner ran; a mono recording's
`observe`d routes are what the provider the recorded plan states `predict`s,
and the route it gives a run under that plan. An engine without an adapter
declares, records, observes and routes nothing.
"""

import json
from types import SimpleNamespace

import torch
from test_launch_features_mono import _runner
from test_launch_features_v4 import ARCH as V4
from test_launch_features_v4 import _record
from test_mono_route import TP8, decode

from compass.cost import features
from compass.engines.atom import features as atom


def test_an_engine_without_an_adapter_declares_nothing():
    plain = features.provider("no_such_engine", V4)
    assert type(plain) is features.FeatureProvider
    assert plain.features == () and plain.routes == ()
    assert plain.recorded(None) == {} and plain.observe(None) == {}
    assert plain.predict(decode(2), {}) == {}
    assert plain.split([{"rows": [[64, 0, False]]}]) is None
    assert plain.routing({atom.KEY: TP8}) is None
    assert plain.routed(TP8) is plain and plain.route(decode(2)) is None
    assert plain.route_of(atom.features(("mono", "mono"))) is None
    key = {"engine": {features.GRAPHS: {"architecture": V4}}}
    launch, graphs = features.stated("no_such_engine", key)
    assert type(launch) is features.FeatureProvider and graphs is None


def test_atom_s_provider_for_an_architecture_is_its_registry_s():
    for architecture, own in atom.REGISTRY.items():
        assert features.provider("atom", architecture) is own
    assert type(features.provider("atom", "UnknownForCausalLM")) is atom.LaunchFeatures


def test_atom_s_provider_gives_a_v4_record_s_recorded_split_steps(
    tmp_path, monkeypatch
):
    lines, samples = _record(tmp_path, monkeypatch, True, split_from=40)
    key = json.loads((tmp_path / "real" / "dp0.key.json").read_text())
    launch, graphs = features.stated("atom", key)
    assert launch is atom.REGISTRY[V4]
    assert graphs == key["engine"][features.GRAPHS] and graphs["architecture"] == V4
    assert {s.launch["split"] for s in samples} == {0.0, 1.0}
    for s in samples:
        assert launch.predict(s.view, graphs) == s.launch
    prefills = [line for line in lines if not all(d for *_, d in line["rows"])]
    assert prefills
    for line in prefills:
        assert (launch.split([line]) is not None) == bool(line["launch"]["split"])


def test_atom_s_provider_gives_a_mono_recording_s_observed_routes(monkeypatch):
    runner, target, draft = _runner(monkeypatch)
    recording = atom.Recording(features.provider("atom"))
    recording.install(runner)
    graphs = {"architecture": None, **recording.recorded(runner)}
    launch, stated = features.stated("atom", {"engine": {features.GRAPHS: graphs}})
    assert stated is graphs and launch.features == atom.FEATURES
    routed = launch.routed(launch.routing(graphs))
    # A live step: the context write asks the wrapper; the draft runs its block.
    runner.run_model()
    target.verify_head.serves_step(42)
    draft.block_backbone(torch.zeros(3), None, None)
    observed = recording.observe(runner)
    assert observed == atom.features(("mega", "std"))
    assert launch.predict(decode(7), graphs) == observed
    assert routed.route(decode(7)) == launch.route_of(observed) == ("mega", "std")
    # A replay: nothing asked; the captured width's verdict, by running_bs.
    runner.run_model()
    runner.compass_mono_seen["mode"] = SimpleNamespace(running_bs=2)
    observed = recording.observe(runner)
    assert launch.predict(decode(2), graphs) == observed
    assert routed.route(decode(2)) == launch.route_of(observed) == ("mono", "mono")
