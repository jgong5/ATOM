# SPDX-License-Identifier: MIT
"""DeepSeek-V4's launch feature: a step split into two micro-batches.

A recording runner of a model ATOM wraps in its `UBatchWrapper` writes on each
line whether the wrapper ran the step's micro-batches, and `fit_host` holds
`predict` to it: the split `ForwardMode.decide` settles, less a decode that
replays a graph recorded split, and a graph ATOM records once the runner is
built splits no step. On planted middle chunks a split launch costs
2.5 times a plain one: without the provider the JIT cut names every split,
with it none, and the fit adopts the column, which a run prices.
"""

import dataclasses
import json
from types import SimpleNamespace

import numpy as np
import pytest
from test_parity_device_window import _recorded
from test_parity_record import _config, _drive
from torch import nn

from atom.utils.tbo import ubatch_wrapper
from atom.utils.tbo.ubatch_splitting import cut_decode_ubatches, cut_prefill_ubatches
from atom.utils.tbo.ubatching import prefill_tbo_vote
from compass.cost.records import read
from compass.cost.shape import BatchView, RequestShape
from compass.engines.atom.features import GRAPHS, REGISTRY, stated
from compass.engines.atom.parity import ENV
from compass.engines.atom.runner.overrides import HostDeviceRecurrence
from compass.engines.atom.runner.projection import forward_mode
from compass.pricing.step.step_labels import Sample, label
from compass.pricing.step.step_linear_fit import fit_host

ARCH = "DeepseekV4ForCausalLM"
V4 = REGISTRY[ARCH]


class _Model(nn.Module):
    def forward(self, input_ids, positions):
        return "one batch"


def _record(tmp_path, monkeypatch, decode_graphs, split_from, captured=0):
    """Three prompts of 200 tokens under a budget of 64, recorded by a runner of
    a V4-shaped model: a prefill splits from `split_from` tokens, a decode of
    three requests splits and replays a graph recorded split under
    `decode_graphs`, and ATOM records `captured` graphs of a bucket that splits
    once the runner is built. Its lines and labelled samples."""
    monkeypatch.setenv("ATOM_TBO_PREFILL_MIN_TOKENS", str(split_from))
    batches = _drive(tmp_path / "simulated", monkeypatch, {0: [0, 1, 2]})[0][0]
    recorded, device = _recorded(batches[-1])
    context = SimpleNamespace(ubatch_slices=None)
    monkeypatch.setattr(ubatch_wrapper, "get_forward_context", lambda: context)

    def run_model(self, input_ids, batch):
        """`prepare_model`'s split and `run_model`'s dispatch, as ATOM's."""
        mode = forward_mode(batch, self)
        if not mode.use_cudagraph:
            context.ubatch_slices = None
            if mode.tbo_collective_active and mode.is_prefill:
                context.ubatch_slices = cut_prefill_ubatches(
                    batch.total_seqs_num_prefill,
                    batch.num_scheduled_tokens,
                    mode.running_tokens,
                )
            elif mode.tbo_collective_active:
                context.ubatch_slices = cut_decode_ubatches(
                    mode.running_bs,
                    mode.running_tokens,
                    np.asarray(batch.num_scheduled_tokens[: mode.scheduled_bs]),
                )
            self.model(None, None)
        return "logits"

    def eligibility(self, batch):  # `_local_tbo_eligibility` off prefill CP
        if not batch.has_prefill:
            return (False, False, 0, 0)
        return prefill_tbo_vote(batch.total_tokens_num_prefill)

    base = recorded.__mro__[-2]
    monkeypatch.setattr(base, "run_model", run_model)
    monkeypatch.setattr(base, "_local_tbo_eligibility", eligibility, raising=False)
    wrapper = ubatch_wrapper.UBatchWrapper(_Model())
    wrapper._run_ubatches = lambda *args: "micro-batches"  # its streams need a device
    monkeypatch.setattr(recorded, "model", wrapper, raising=False)
    config = _config(
        hf_config=SimpleNamespace(architectures=[ARCH]),
        enable_tbo=True,
        enable_tbo_decode=True,
    )
    monkeypatch.setenv(ENV, str(tmp_path / "real"))
    runner = recorded(0, config)
    runner.tbo_decode_graphs = decode_graphs
    runner.host_key = {"engine": {"ladder": [1, 2, 4, 8]}}
    # `capture_cudagraph`'s warm-up and recording, which call the model itself.
    context.ubatch_slices = ("a bucket recorded split",)
    for _ in range(captured):
        runner.model(None, None)
    context.ubatch_slices = None
    for batch in batches:
        runner.forward(batch)
    device.tick = 10**9
    runner.exit()
    return read(tmp_path / "real")[0], label(str(tmp_path / "real" / "dp0.jsonl"))[0]


@pytest.mark.parametrize("decode_graphs", [False, True])
def test_a_recording_runner_writes_each_split_atom_ran_and_the_fit_agrees(
    tmp_path, monkeypatch, decode_graphs
):
    lines, samples = _record(tmp_path, monkeypatch, decode_graphs, split_from=40)
    for line in lines:
        rows = line["rows"]
        if all(decode for *_, decode in rows):
            split = len(rows) > 2 and not decode_graphs
        else:
            split = sum(tokens for tokens, *_ in rows) >= 40
        assert line["launch"] == {"split": float(split)}, line
    assert {line["launch"]["split"] for line in lines} == {0.0, 1.0}
    replayed = [line for line in lines if "tbo_tokens" in line and line["rung"]]
    assert bool(replayed) == decode_graphs
    key = json.loads((tmp_path / "real" / "dp0.key.json").read_text())
    assert key["engine"][GRAPHS]["architecture"] == ARCH
    fit_host(samples)  # each step predicted as it launched


def test_a_graph_atom_records_after_the_runner_is_built_reaches_no_line(
    tmp_path, monkeypatch
):
    """No step launches a split, prefills under the bar and split decodes
    replaying: ATOM's recording of two split buckets beforehand reaches none."""
    lines, samples = _record(tmp_path, monkeypatch, True, split_from=10**5, captured=2)
    assert [line["launch"] for line in lines] == [{"split": 0.0}] * len(lines)
    fit_host(samples)


def _middle(tokens, split):
    halves = ((tokens // 2,), (tokens - tokens // 2,))
    return BatchView(
        (RequestShape(tokens, 2 * tokens, False),),
        produces_output=False,
        micro_batch_tokens=halves if split else None,
    )


def test_split_launches_leave_the_jit_cut_and_their_column_is_priced():
    """Middle chunks whose launch is 120 ms and 1 us a token, 210 ms more when
    split, so 2.5 times a plain one at 16k tokens; a third split."""
    rng, samples = np.random.default_rng(3114), []
    key = {"engine": {GRAPHS: {"architecture": ARCH}}}
    for run in ("a", "b", "c"):
        for i in range(90):
            tokens = int(rng.integers(1024, 16384))
            view = _middle(tokens, i % 3 == 0)
            launch = V4.predict(view, {})
            w = 0.12 + 1e-6 * tokens + 0.21 * launch["split"]
            host = {"E": 1e-4, "W_pre": 1e-4, "W_launch": w * rng.uniform(0.99, 1.01)}
            provenance = {"source": "record", "run": run, "requests": [i]}
            samples.append(
                Sample(
                    i,
                    0,
                    view,
                    0.01,
                    None,
                    host,
                    False,
                    provenance | {"config": key},
                    launch=launch,
                )
            )
    bare = [
        dataclasses.replace(
            s, launch={}, provenance=s.provenance | {"config": {"engine": {}}}
        )
        for s in samples
    ]
    assert sum(map(len, fit_host(bare)[1]["jit_steps"].values())) == 90

    host, report = fit_host(samples)
    assert report["jit_steps"] == {}
    assert report["middle.W_launch"]["launch_columns"]["adopted"] == ["split"]
    assert host["columns"]["middle"]["W_launch"] == pytest.approx(
        {"split": 0.21}, rel=0.05
    )
    rec = HostDeviceRecurrence(
        host["laws"], (), lambda: 0.0, columns=host["columns"], launch=stated(key)
    )
    batch = SimpleNamespace(
        total_seqs_num_prefill=1,
        total_tokens_num=16384,
        total_seqs_num=1,
        produces_output=lambda: False,
        compass_launch=rec.predicted(_middle(16384, True)),
    )
    rec.charge(batch, 0.01, 0.0)
    assert rec.segments["W_launch"] == pytest.approx(0.12 + 16384e-6 + 0.21, rel=0.02)
