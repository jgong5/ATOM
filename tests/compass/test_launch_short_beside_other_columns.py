# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""COMPASS_HOST_SHORT_LAUNCH beside the host fit's other launch columns and a DP
dummy's cuts.

The short-launch feature `short_log2` joins a provider that already carries the
long-context feature a host entry's bound adds (COMPASS_FIT_HOST_LONG_CONTEXT),
so a fit and a run under both predict both; on `prefill.W_launch` it is a
column beside the queue column (COMPASS_FIT_HOST_QUEUE); and a DP dummy's label
states it, 0, with its `W_pre` less its peer cut and its engine-loop `E`.
"""

import math

import numpy as np
import pytest

from atom.compass.backends import step_labels
from atom.compass.backends.launch_features import stated
from atom.compass.backends.shape import BatchView, RequestShape
from atom.compass.backends.step_labels import QUEUE_COLUMN, Sample
from atom.compass.backends.step_linear_fit import HOST_QUEUE_ENV, fit_host
from atom.compass.runner.overrides import HostDeviceRecurrence
from compass.pricing.step.launch import (
    LONG_CONTEXT,
    LONG_ENV,
    LONG_TOKENS,
    SHORT,
    SHORT_ENV,
    path,
    short_value,
)

BASE_S, PER_LOG2_S = 0.066, 0.002
PRE_S, LONG_S = 0.002, 0.05
PER_QUEUED_S, Q0 = 0.0005, 4
BOUND = 32768


def _view(tokens, rows=1, output=True, context=None):
    per = tokens // rows
    shapes = tuple(RequestShape(per, context or per, False) for _ in range(rows))
    return BatchView(shapes, produces_output=output)


def _samples(seed=4353, long=False, queue=None, pre_short=0.0):
    """One record: 300 output prefills of 8k-16k tokens on 2-8 rows, 30 of
    16-64 tokens on one row, 60 middle chunks of 16k. `W_launch` is BASE_S
    plus PER_LOG2_S per halving below 16k on an output prefill, 75 ms on a
    middle chunk, plus PER_QUEUED_S per request `queue` holds at its step, up
    to Q0; `W_pre` is PRE_S, plus LONG_S where `long` gives a third of the
    output prefills a row of 40k context, plus `pre_short` per halving. Each
    within 1%; launch features as the labels give them under
    COMPASS_HOST_SHORT_LAUNCH."""
    rng, out = np.random.default_rng(seed), []
    shapes = [
        (int(rng.integers(8192, 16385)), int(rng.integers(2, 9)), True)
        for _ in range(300)
    ]
    shapes += [(int(rng.integers(16, 65)), 1, True) for _ in range(30)]
    shapes += [(16384, 1, False) for _ in range(60)]
    rng.shuffle(shapes)
    for i, (tokens, rows, output) in enumerate(shapes):
        far = long and output and i % 3 == 0
        view = _view(tokens, rows, output, 40000 if far else None)
        queued = min(queue[i], Q0) if queue else 0
        halvings = math.log2(16384 / (tokens // rows * rows)) if output else 0.0
        w = BASE_S + PER_LOG2_S * halvings if output else 0.075
        noise = rng.uniform(0.99, 1.01, 2)
        host = {
            "E": 3e-4,
            "W_pre": (PRE_S + LONG_S * far + pre_short * halvings) * noise[0],
            "W_launch": (w + PER_QUEUED_S * queued) * noise[1],
        }
        if output:
            host["W_post"] = 3.4e-3
        provenance = {"source": "record", "run": "r", "requests": [i], "config": {}}
        launch = {SHORT: short_value(view)}
        out.append(
            Sample(i, 0, view, 0.05, None, host, False, provenance, launch=launch)
        )
    return out


def test_a_provider_with_a_long_context_bound_predicts_both_features(monkeypatch):
    monkeypatch.setenv(SHORT_ENV, "1")
    provider, _ = stated(None, BOUND)
    assert provider.features == (LONG_CONTEXT, SHORT)
    far = _view(256, context=40000)
    assert provider.predict(far, None) == {
        LONG_CONTEXT: 1.0,
        SHORT: pytest.approx(6.0),
    }
    assert provider.predict(_view(256), None) == {
        LONG_CONTEXT: 0.0,
        SHORT: pytest.approx(6.0),
    }
    assert path(far, provider.predict(far, None)) == LONG_CONTEXT


def test_a_run_prices_both_columns_under_the_switch_and_refuses_without(
    monkeypatch,
):
    columns = {"prefill": {"W_pre": {LONG_CONTEXT: LONG_S}, "W_launch": {SHORT: 0.002}}}
    monkeypatch.delenv(SHORT_ENV, raising=False)
    with pytest.raises(ValueError, match=f"does not declare|{SHORT}"):
        HostDeviceRecurrence(
            {}, (), lambda: 0.0, columns=columns, launch=stated(None, BOUND)
        )
    monkeypatch.setenv(SHORT_ENV, "1")
    rec = HostDeviceRecurrence(
        {}, (), lambda: 0.0, columns=columns, launch=stated(None, BOUND)
    )
    assert rec.predicted(_view(64, context=40000)) == {
        LONG_CONTEXT: 1.0,
        SHORT: pytest.approx(8.0),
    }


def test_a_long_context_fit_takes_the_short_column_too(monkeypatch):
    monkeypatch.setenv(SHORT_ENV, "1")
    monkeypatch.setenv(LONG_ENV, str(BOUND))
    host, report = fit_host(_samples(long=True))
    assert host[LONG_TOKENS] == BOUND
    assert report["jit_steps"] == {}
    columns = host["columns"]["prefill"]
    assert columns["W_pre"][LONG_CONTEXT] == pytest.approx(LONG_S, rel=0.05)
    assert columns["W_launch"][SHORT] == pytest.approx(PER_LOG2_S, rel=0.1)
    assert SHORT not in columns["W_pre"]


def test_no_law_but_the_output_prefill_launch_takes_the_short_column(monkeypatch):
    # The output prefill's W_pre grows as its launch does: the column is still
    # offered to no held-out choice, so W_pre takes none.
    monkeypatch.setenv(SHORT_ENV, "1")
    host, _ = fit_host(_samples(pre_short=PER_LOG2_S))
    assert host["columns"] == {
        "prefill": {"W_launch": {SHORT: pytest.approx(PER_LOG2_S, rel=0.1)}}
    }


def test_the_output_prefill_launch_takes_the_short_then_the_queue_column(
    monkeypatch,
):
    rng = np.random.default_rng(3720)
    depth = {i: int(rng.integers(0, 2 * Q0)) for i in range(390)}
    monkeypatch.setenv(SHORT_ENV, "1")
    monkeypatch.setenv(HOST_QUEUE_ENV, f"{Q0}:prefill.W_launch")
    host, report = fit_host(_samples(queue=depth), queue={"r": depth})
    launch = host["columns"]["prefill"]["W_launch"]
    assert list(launch) == [SHORT, f"{QUEUE_COLUMN}{Q0}"]
    assert launch[SHORT] == pytest.approx(PER_LOG2_S, rel=0.1)
    assert launch[f"{QUEUE_COLUMN}{Q0}"] == pytest.approx(PER_QUEUED_S, rel=0.2)
    assert report["prefill.W_launch"]["queue"] == {
        "column": f"{QUEUE_COLUMN}{Q0}",
        "Q0": Q0,
    }
    assert set(host["columns"]) == {"prefill"}


def _line(step, dummy, enter):
    return {
        "step": step,
        "dp_rank": 1,
        "is_dummy_run": dummy,
        "batch": [] if dummy else [[step, 8, 8]],
        "rows": [[1, 1, False]] if dummy else [[8, 8, False]],
        "produces_output": True,
        "t_enter_ns": enter,
        "t_gate_ns": [enter + 10, enter + 20],
        "t_launch_ns": [enter + 100, enter + 200],
        "t_exit_ns": enter + 300,
        "t_pull_ns": enter + 350,
        "moe_rows": 9,
    }


def test_a_dp_dummy_states_the_feature_beside_its_peer_cut_and_loop(monkeypatch):
    lines = [_line(0, False, 0), _line(1, True, 1000), _line(2, True, 2000)]
    starts, busy = [450, 1400, 2400], [False, True, False]
    monkeypatch.delenv(SHORT_ENV, raising=False)
    off = step_labels._dummy_hosts(lines, {1: 8, 2: 8}, frozenset())
    monkeypatch.setenv(SHORT_ENV, "1")
    on = step_labels._dummy_hosts(
        lines, {1: 8, 2: 8}, frozenset(), {1: 30}, starts, busy
    )
    assert [s for s, _, _, _ in on] == [1, 2]
    assert all(launch == {SHORT: 0.0} for _, _, _, launch in on)
    assert all(launch == {} for _, _, _, launch in off)
    (_, _, h1, _), (_, _, h2, _) = on
    (_, _, o1, _), (_, _, o2, _) = off
    assert h1["W_pre"] == pytest.approx(o1["W_pre"] - 30e-9)
    assert h2["W_pre"] == pytest.approx(o2["W_pre"])
    assert h1["E"] == pytest.approx((1000 - 450) * 1e-9) and "E" not in h2
