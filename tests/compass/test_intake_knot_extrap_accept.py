# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""An ``http_intake`` term with ``knot_bytes`` and ``per_byte_hi_s`` prices a
body's bytes piecewise (`compass.engines.atom.run.per_bytes`) at the extrapolated
intake and on a new connection too. A body past the hull's top that
``COMPASS_INTAKE_HULL_EXTRAP`` takes in is charged and noted at that price. A
new connection's body is in at it, which places its turn among kept-alive
requests. The bursts are `test_compass_event_loop`'s."""

import asyncio
import json

import pytest
from test_compass_event_loop import _burst, run  # noqa: F401

from atom.entrypoints.openai import api_server
from compass.engines.atom import run as compass_run

FIXED = 2e-3


def _run_file(monkeypatch, tmp_path, intake, factor=None) -> None:
    path = tmp_path / "run.json"
    path.write_text(json.dumps({"bound_s": 600.0, "host": {"http_intake": intake}}))
    monkeypatch.setenv(compass_run.ENV, str(path))
    if factor is None:
        monkeypatch.delenv(compass_run.INTAKE_EXTRAP_ENV, raising=False)
    else:
        monkeypatch.setenv(compass_run.INTAKE_EXTRAP_ENV, factor)


def test_an_extrapolated_body_is_charged_the_rate_above_the_knot(
    run, monkeypatch, tmp_path  # noqa: F811
):
    # Hull top 2000 x 1.6 = 3200 takes the 3000-byte body in: 1500 bytes up to
    # the knot at 1 us, 1500 above it at 0.25 us.
    intake = {
        "fixed_s": FIXED,
        "per_byte_s": 1e-6,
        "idle_s": FIXED,
        "bytes": [500, 2000],
        "knot_bytes": 1500,
        "per_byte_hi_s": 2.5e-7,
    }
    _run_file(monkeypatch, tmp_path, intake, "1.6")
    notes, entered = [], []
    monkeypatch.setattr(compass_run, "_extrapolated_intakes", notes)

    async def app(scope, receive, send):
        entered.append(asyncio.get_running_loop().time())

    arrival = _burst(run, monkeypatch, 2, app, {0: 1000, 1: 3000})
    first = arrival + FIXED + 1000 * 1e-6
    knotted = FIXED + 1500 * 1e-6 + 1500 * 2.5e-7
    assert entered == pytest.approx([first, first + knotted])
    assert [n["bytes"] for n in notes] == [3000]
    assert notes[0]["charged_s"] == pytest.approx(knotted)


def test_a_new_connection_s_body_is_in_at_the_rate_above_the_knot(
    run, monkeypatch, tmp_path  # noqa: F811
):
    # Seq 0, on a new connection, 3000 bytes: in at 2 ms + 1 ms + 2000 x 0.1 us
    # = 3.2 ms, before seq 1, kept alive, 5000 bytes: 2 ms + 1 ms + 4000 x
    # 0.1 us = 3.4 ms. At 1 us a byte seq 0 would be in at 5 ms, after seq 1.
    intake = {
        "fixed_s": FIXED,
        "per_byte_s": 1e-6,
        "idle_s": FIXED,
        "bytes": [500, 6000],
        "knot_bytes": 1000,
        "per_byte_hi_s": 1e-7,
    }
    _run_file(monkeypatch, tmp_path, intake)
    entered = []

    async def app(scope, receive, send):
        loop = asyncio.get_running_loop()
        entered.append((api_server._tracestate_stamp(scope)[1], loop.time()))

    arrival = _burst(run, monkeypatch, 2, app, {0: 3000, 1: 5000}, news={0})
    first = arrival + FIXED + 1000 * 1e-6 + 2000 * 1e-7
    assert [seq for seq, _ in entered] == [0, 1]
    assert [t for _, t in entered] == pytest.approx(
        [first, first + FIXED + 1000 * 1e-6 + 4000 * 1e-7]
    )
