# SPDX-License-Identifier: MIT
"""The ``http_intake`` term of a server that streams leaves out the loop's SSE
events, which ``http_stream`` prices (#5622): a request during whose intake the
loop sent one is not lone, a burst's gap that holds one ends the burst, and a
busy period that holds one is not given."""

import numpy as np
import pytest

from compass.engines.atom import run as compass_run
from compass.pricing.step.step_linear_fit import _busy, _intakes, fit_intake

IDLE, PER_BYTE, EVENT = 1.5e-3, 10e-9, 80e-6


def _stamp(kind, start, end, size=0, cpu=(0, 0), thread=1) -> str:
    return f"{end} {thread} {kind} {start} {size} {cpu[1]} {cpu[0]}"


def _decode_side(path, streams: bool):
    """A decode side's requests, given their token ids: app call, body, pool
    job, send, each `IDLE + PER_BYTE x bytes` of the loop's CPU; every other
    one with 20 output rows taken in during it, which on a server that
    streams are 20 SSE events whose `EVENT` each join the loop's CPU there."""
    lines = [_stamp("head", 10**12, 10**12)] if streams else []
    t, cpu = 10**12, 0
    for k, size in enumerate(np.linspace(30_000, 900_000, 12).astype(int).tolist()):
        t += 10**9
        loop = round((IDLE + PER_BYTE * size + EVENT * 20 * (k % 2)) * 1e9)
        lines += [
            _stamp("app", t, t, cpu=(cpu, cpu)),
            _stamp("body", t + 1000, t + 2000, size, (cpu + 1000, cpu + 2000)),
            _stamp("prep", t + 3000, t + 3000, thread=2),
            _stamp("send", t + 5000, t + 6000, 0, (cpu, cpu + loop)),
        ]
        lines += [
            _stamp("out", t + 4000 + r, t + 4000 + r, thread=3)
            for r in range(20 * (k % 2))
        ]
        cpu += loop + 10**6
    path.write_text("\n".join(lines) + "\n")


def test_a_streaming_server_s_lone_requests_hold_no_sse_event(tmp_path):
    path = tmp_path / compass_run.INTAKE_RECORD
    _decode_side(path, streams=True)
    term, report = fit_intake([path])
    assert report["samples"] == 6
    assert (term["idle_s"], term["per_byte_s"]) == pytest.approx(
        (IDLE, PER_BYTE), rel=1e-6
    )
    # A server that streams nothing takes its output rows as no loop work of its own.
    _decode_side(path, streams=False)
    assert len(_intakes(path)[0]) == 12


def test_an_sse_event_ends_a_burst_and_leaves_its_busy_period_out(tmp_path):
    # Four requests in one after another, each body read before the next app
    # call and each template rendered on the loop after all four arrived; the
    # loop sent an SSE event between the second template and the third.
    t, lines = 10**12, [_stamp("head", 10**12, 10**12)]
    for k in range(4):
        at, c = t + 1000 * (k + 1), k * 2_000_000
        lines += [_stamp("app", t + 10 * k, t + 10 * k)]
        lines += [_stamp("body", t + 10 * k + 1, t + 10 * k + 5, 50_000)]
        lines += [_stamp("tmpl", at, at + 10, 9, (c, c + 10))]
        lines += [_stamp("send", t + 10**6 + 1000 * k, t + 10**6 + 1000 * k + 10)]
    path = tmp_path / compass_run.INTAKE_RECORD
    path.write_text("\n".join(lines) + "\n")
    assert [len(b) for b in _intakes(path)[1]] == [4] and len(_busy(path)) == 1
    path.write_text(
        "\n".join([*lines, _stamp("out", t + 2500, t + 2500, thread=3)]) + "\n"
    )
    assert [len(b) for b in _intakes(path)[1]] == [2, 2] and _busy(path) == []
