# SPDX-License-Identifier: MIT
"""COMPASS_HOST_SHORT_LAUNCH: the derived launch column `short_log2` on the host
law's output-prefill `W_launch`.

A launch that runs longer the fewer tokens its output prefill computes, as
Qwen3.8-Flash-Next's does (84.6 ms at 64 tokens or fewer, 68 ms at 8k-16k on its
step B record), fitted on (1, tokens, seqs) over a record of mostly large
prefills: off, the law is flat near the large ones and `_jit` cuts the short
ones as first-use compiles; on, `prefill.W_launch` takes the column, no short
one is cut, and both ends are priced. Off, nothing changes.
"""

import math

import numpy as np
import pytest

from atom.compass.backends import launch_features as lf
from atom.compass.backends.launch_features import LaunchFeatures, ShortLaunch, stated
from atom.compass.backends.shape import BatchView, RequestShape
from atom.compass.backends.step_labels import Sample
from atom.compass.backends.step_linear_fit import fit_host
from atom.compass.runner.overrides import HostDeviceRecurrence
from compass.pricing.step.launch import SHORT, SHORT_ENV, path, short_value, with_short

BASE_S, PER_LOG2_S = 0.066, 0.002


def _view(tokens, rows=1, output=True, decode=False, dummy=False):
    shapes = tuple(RequestShape(tokens // rows, 40000, decode) for _ in range(rows))
    return BatchView(shapes, produces_output=output, dp_dummy=dummy)


def test_short_value_counts_an_output_prefill_s_tokens_down_from_16k():
    assert short_value(_view(16)) == pytest.approx(10.0)
    assert short_value(_view(64)) == pytest.approx(8.0)
    assert short_value(_view(16384, rows=4)) == 0.0
    assert short_value(_view(20000)) == 0.0
    assert short_value(_view(64, output=False)) == 0.0  # a middle chunk
    assert short_value(_view(3, decode=True)) == 0.0  # a decode
    assert short_value(_view(1, dummy=True)) == 0.0  # a DP dummy


def test_off_no_provider_or_label_changes(monkeypatch):
    monkeypatch.delenv(SHORT_ENV, raising=False)
    provider, _ = stated(None)
    assert type(provider) is LaunchFeatures and provider.features == ()
    assert with_short({}, _view(16)) == {}
    monkeypatch.setenv(SHORT_ENV, "0")
    assert stated(None)[0].features == ()
    monkeypatch.setenv(SHORT_ENV, "yes")
    with pytest.raises(ValueError, match="is not 0 or 1"):
        stated(None)


def test_on_every_provider_declares_and_predicts_it_and_it_names_no_path(monkeypatch):
    monkeypatch.setenv(SHORT_ENV, "1")
    provider, _ = stated(None)
    assert isinstance(provider, ShortLaunch) and provider.features == (SHORT,)
    assert provider.predict(_view(256), None) == {SHORT: pytest.approx(6.0)}
    assert with_short({}, _view(256)) == {SHORT: pytest.approx(6.0)}
    assert path(_view(256), {SHORT: 6.0}) == "replay"
    v41 = stated({"engine": {lf.GRAPHS: {"architecture": "DeepseekV41ForCausalLM"}}})[0]
    assert v41.features == ("eager_body", "eager_tail", SHORT)


def _samples(short):
    """One record: 300 output prefills of 8k-16k tokens on 2-8 rows, 12 of
    16-64 tokens on one row, 60 middle chunks of 16k; `W_launch` BASE_S plus
    PER_LOG2_S per halving below 16k for an output prefill, 75 ms for a middle
    chunk, within 1%. Their launch features as the labels give them."""
    rng, out = np.random.default_rng(3720), []
    shapes = [
        (int(rng.integers(8192, 16385)), int(rng.integers(2, 9)), True)
        for _ in range(300)
    ]
    shapes += [(int(rng.integers(16, 65)), 1, True) for _ in range(12)]
    shapes += [(16384, 1, False) for _ in range(60)]
    rng.shuffle(shapes)
    for i, (tokens, rows, output) in enumerate(shapes):
        view = _view(tokens, rows, output)
        if output:
            w = BASE_S + PER_LOG2_S * max(
                0.0, math.log2(16384 / (tokens // rows * rows))
            )
        else:
            w = 0.075
        host = {"E": 3e-4, "W_pre": 2e-4, "W_launch": w * rng.uniform(0.99, 1.01)}
        if output:
            host["W_post"] = 3.4e-3
        launch = {SHORT: short_value(view)} if short else {}
        provenance = {"source": "record", "run": "r", "requests": [i], "config": {}}
        out.append(
            Sample(i, 0, view, 0.05, None, host, False, provenance, launch=launch)
        )
    return out


def _price(host, kind, view, launch):
    law = host["laws"][kind]["W_launch"]
    x = (1, sum(r.query_tokens for r in view.requests), len(view.requests))
    columns = host.get("columns", {}).get(kind, {}).get("W_launch", {})
    return float(np.dot(law, x)) + sum(
        c * launch.get(f, 0.0) for f, c in columns.items()
    )


def test_off_the_short_output_prefills_are_cut_as_jit_and_priced_low(monkeypatch):
    monkeypatch.delenv(SHORT_ENV, raising=False)
    host, report = fit_host(_samples(False))
    assert "columns" not in host
    assert (
        len(report["jit_steps"]["r"]) >= 10
    )  # the short ones and the forward after each
    assert _price(host, "prefill", _view(32), {}) < 0.9 * (BASE_S + 9 * PER_LOG2_S)


def test_on_the_output_prefill_launch_takes_the_column_and_nothing_else(monkeypatch):
    monkeypatch.setenv(SHORT_ENV, "1")
    host, report = fit_host(_samples(True))
    assert report["jit_steps"] == {}
    assert host["columns"] == {
        "prefill": {"W_launch": {SHORT: pytest.approx(PER_LOG2_S, rel=0.1)}}
    }
    for tokens, rows in ((32, 1), (12000, 4)):
        view = _view(tokens, rows)
        want = BASE_S + PER_LOG2_S * short_value(view)
        assert _price(
            host, "prefill", view, {SHORT: short_value(view)}
        ) == pytest.approx(want, rel=0.02)
    assert _price(host, "middle", _view(16384, output=False), {}) == pytest.approx(
        0.075, rel=0.01
    )


def test_a_run_refuses_the_column_without_the_switch(monkeypatch):
    columns = {"prefill": {"W_launch": {SHORT: 0.002}}}
    monkeypatch.delenv(SHORT_ENV, raising=False)
    with pytest.raises(ValueError, match="does not declare"):
        HostDeviceRecurrence({}, (), lambda: 0.0, columns=columns, launch=stated(None))
    monkeypatch.setenv(SHORT_ENV, "1")
    rec = HostDeviceRecurrence(
        {}, (), lambda: 0.0, columns=columns, launch=stated(None)
    )
    assert rec.predicted(_view(64)) == {SHORT: pytest.approx(8.0)}
