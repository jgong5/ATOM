# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`compass fit host`'s ``relay`` term (`step_linear_fit.fit_relay`) on an
early-handoff record (ROCm/ATOM #3773 + #3976), and on a legacy one as before.

Under early handoff prefill's API server sends line 1 when its engine core
answers early, before the prefill runs, so the last output row of a request,
which the legacy pairing times a relay from, comes long after decode's app
call. The planted early records' relays take `fixed + per_byte x bytes` from
the API server listener's receipt of the early answer to decode's app call,
the router stamping line 1 and decode's send by transfer id (or not), decode
on this node's clock or on another's 2 s ahead, which the deployment's clock
pairs state; their output rows come 300 ms after the answer, where the legacy
pairing would time them from.

The planted legacy record's numbers are pinned as the tree before the early
pairing fitted them (b3bcde675).
"""

import json

import numpy as np
import pytest

from atom.compass import run as compass_run
from atom.compass.backends.step_linear_fit import fit_relay
from atom.compass.drive import clock_pair
from atom.compass.parity import early

SIDES = ("prefill", "decode")
FIXED, PER_BYTE = 1.5e-3, 11e-9
#: Decode's clock less prefill's, on another node.
AHEAD_NS = 2 * 10**9


def _stamp(kind, start, end, size=0, thread=1) -> str:
    return f"{end} {thread} {kind} {start} {size} 0 0"


def _write(directory, pre, dec):
    paths = []
    for side, lines in (("prefill", pre), ("decode", dec)):
        (directory / side / "steps").mkdir(parents=True, exist_ok=True)
        path = directory / side / "steps" / compass_run.INTAKE_RECORD
        path.write_text("".join(line + "\n" for line in lines))
        paths.append(path)
    return [tuple(paths)]


def legacy(directory, n=16, seed=7):
    """A legacy relay's record: each request's 3 output rows on prefill, then
    decode's app call `FIXED + PER_BYTE x bytes`, jittered, after its last
    row's return; one app call with no output before it."""
    rng = np.random.default_rng(seed)
    sizes = rng.integers(20_000, 3_000_000, n).tolist()
    pre, dec = [], [_stamp("app", 10**11, 10**11)]
    t = 10**12
    for size in sizes:
        t += 10**9
        for r in range(3):
            pre.append(_stamp("out", t + r * 100_000, t + r * 100_000 + 1000, thread=7))
        back = t + 2 * 100_000 + 1000
        took = FIXED + PER_BYTE * size + rng.normal(0, 50e-6)
        app = back + round(took * 1e9)
        dec += [_stamp("app", app, app), _stamp("body", app + 100, app + 500, size)]
        dec += [_stamp("send", app + 900, app + 1000)]
    return _write(directory, pre, dec)


def early_record(directory, sizes, router=True, ahead=0, answered=True, workers=0):
    """An early-handoff record: per request its early answer's receipt at `t`,
    line 1 sent 50 us later, the router's line 1 and decode send 100 and 150
    us later (`router`), decode's app call `FIXED + PER_BYTE x bytes` after
    the receipt on a clock `ahead` ns ahead, and prefill's output rows 300 ms
    after the receipt. With `ahead`, decode is on another node, paired. With
    `workers`, decode's API server has that many front-end workers, taking
    the requests in turn, and each even request's body is read 1.2 s after
    its app call, after the next request's, which the next worker read."""
    pre, dec, answers, stamps = [], [], [], []
    by_worker = [[] for _ in range(workers)]
    t = 10**12
    for k, size in enumerate(sizes):
        t += 10**9
        tid = f"early-{k}"
        line1 = [t + 50_000, t + 60_000]
        answers.append(
            {
                "transfer_id": tid,
                "t_expect_ns": t - 10**6,
                "t_answer_ns": t if answered else None,
                "dp_rank": 0,
                "t_line1_ns": line1,
                "t_line2_ns": [t + 4 * 10**8, t + 4 * 10**8 + 10_000],
                "bytes": [700, 60],
            }
        )
        stamps += [f"{t + 100_000} l1 {tid}", f"{t + 150_000} d {tid}"]
        stamps += [f"{t + 4 * 10**8 + 20_000} l2 {tid}"]
        stamps += [f"{t + 4 * 10**8 + 21_000} drop {tid}"]
        for r in range(3):
            row = t + 3 * 10**8 + r * 100_000
            pre.append(_stamp("out", row, row + 1000, thread=7))
        app = t + round((FIXED + PER_BYTE * size) * 1e9) + ahead
        read = app + (12 * 10**8 if workers and k % 2 == 0 else 100)
        lines = [_stamp("app", app, app), _stamp("body", read, read + 400, size)]
        lines += [_stamp("send", read + 800, read + 900)]
        (by_worker[k % workers] if workers else dec).extend(lines)
    pairs = _write(directory, pre, dec)
    for w, lines in enumerate(by_worker):
        path = pairs[0][1].with_name(
            compass_run.worker_record(compass_run.INTAKE_RECORD, w)
        )
        path.write_text("".join(line + "\n" for line in lines))
    steps = directory / "prefill" / "steps"
    (steps / early.FRONTEND).write_text("".join(json.dumps(a) + "\n" for a in answers))
    if router:
        (directory / early.ROUTER_STAMPS).write_text("\n".join(stamps) + "\n")
    if ahead:
        for side, host in zip(SIDES, ("127.0.0.1", "10.0.0.2")):
            ready = {"url": f"http://{host}:8000", "pid": 1}
            (directory / side / "server.json").write_text(json.dumps(ready))
        pair = {"node": "10.0.0.2", "mono_ns": 10**12, "offset_ns": ahead}
        (directory / clock_pair.FILE).write_text(json.dumps(pair | {"error_ns": 4000}))
    return pairs


#: `legacy(directory)`'s term and samples as b3bcde675's `fit_relay` fitted them.
LEGACY = {
    "fixed_s": 0.0014776521722001717,
    "per_byte_s": 1.0993514642721619e-08,
    "bytes": [35690, 2835816],
    "samples": 16,
}


def test_a_legacy_record_is_fitted_exactly_as_before(tmp_path):
    term, report = fit_relay(legacy(tmp_path))
    assert {**term, "samples": report["samples"]} == LEGACY
    assert "early" not in report


def test_a_frontend_that_answered_nothing_early_keeps_the_legacy_pairing(tmp_path):
    """An API server that registered early requests none of whose answers
    came (a record that took the legacy relay) is paired as before."""
    pairs = legacy(tmp_path)
    early_record(tmp_path / "unused", [10_000], answered=False)
    steps = tmp_path / "prefill" / "steps"
    (steps / early.FRONTEND).write_bytes(
        (tmp_path / "unused" / "prefill" / "steps" / early.FRONTEND).read_bytes()
    )
    term, report = fit_relay(pairs)
    assert {**term, "samples": report["samples"]} == LEGACY


@pytest.mark.parametrize(
    "router, ahead, workers",
    [(True, 0, 0), (False, 0, 0), (True, AHEAD_NS, 0), (True, AHEAD_NS, 2)],
    ids=["router-stamps", "line-1", "two-node", "two-node-2-workers"],
)
def test_an_early_record_s_relay_runs_from_the_early_answer_to_decode_s_app_call(
    tmp_path, router, ahead, workers
):
    sizes = np.linspace(20_000, 3_000_000, 12).astype(int).tolist()
    term, report = fit_relay(
        early_record(tmp_path, sizes, router, ahead, workers=workers)
    )
    assert term["fixed_s"] == pytest.approx(FIXED, rel=1e-3)
    assert term["per_byte_s"] == pytest.approx(PER_BYTE, rel=1e-3)
    assert term["bytes"] == [sizes[0], sizes[-1]] and report["samples"] == 12
    (relays,) = report["early"]
    assert relays["via"] == ("router" if router else "line 1")
    assert (relays["answers"], relays["sends"], relays["paired"]) == (12, 12, 12)
    assert relays["clock_error_s"] == pytest.approx(4e-6 if ahead else 0.0)
    parts = relays["parts"]
    assert parts["answer_to_line1"]["p50"] == pytest.approx(50e-6)
    if router:
        assert parts["line1_to_router"]["p50"] == pytest.approx(50e-6)
        assert parts["router_to_send"]["p50"] == pytest.approx(50e-6)
    else:
        assert parts["line1_to_router"] == parts["router_to_send"] == {"n": 0}
    # The legacy pairing, from the output rows, would time no relay here.
    assert "samples" not in relays
