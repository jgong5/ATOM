# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The tip's intake and relay terms beside the DeepSeek-V4.1 Cell B and Cell C
intakes merged with them.

- ``COMPASS_HTTP_INTAKE_READ=ps`` reads a burst's bodies by the term's bytes
  part (`compass.engines.atom.run.per_bytes`), its knot included.
- ``COMPASS_HTTP_INTAKE_UVLOOP=1`` charges each read ``per_byte_s`` a byte,
  so a knotted ``http_intake`` term is refused.
- Under the uvloop intake a ``;n:1`` mark (``COMPASS_HARNESS_CONN_POOL``)
  orders nothing: the uvloop intake states each request's connection itself.
- ``COMPASS_RELAY_LATENCY=fixed`` leaves a knotted relay term's bytes part as
  decode's loop service.
- ``COMPASS_HTTP_ADMIT``'s response build counts the ids a hand-off
  reference stands for, as every other count of a relayed body does.

The bursts are `test_compass_event_loop`'s; no device."""

import asyncio
import json

import pytest
from starlette.responses import JSONResponse
from test_compass_event_loop import _burst, _entered_in_turns, run  # noqa: F401
from test_handoff_codec import LONG, _response, pristine  # noqa: F401
from test_ids_by_ref import by_ref  # noqa: F401  the fixture
from test_intake_knot_extrap_accept import _run_file
from test_pd_relay_term import TERM, stamped, write

from atom.entrypoints.openai import api_server
from compass.core.carriers import relay_carried
from compass.core.loop import (
    INTAKE_ORDER_ENV,
    INTAKE_READ_ENV,
    INTAKE_UVLOOP_ENV,
    RELAY_LATENCY_ENV,
    HttpChannel,
    _prompt_token_count,
)
from compass.engines.atom import run as compass_run
from compass.engines.atom.run import handoff

FIXED = 1e-4
#: An intake whose bytes above 1000 cost a thousandth of those below it.
KNOTTED = {
    "fixed_s": FIXED,
    "per_byte_s": 1e-6,
    "idle_s": FIXED,
    "bytes": [500, 6000],
    "knot_bytes": 1000,
    "per_byte_hi_s": 1e-9,
}


def _ps_order(run, monkeypatch, tmp_path, intake):  # noqa: F811
    """The seqs of a 5000- and a 2000-byte burst in the order they enter the
    app under the ps read and `intake`."""
    monkeypatch.setenv(INTAKE_READ_ENV, "ps")
    monkeypatch.delenv(INTAKE_ORDER_ENV, raising=False)
    _run_file(monkeypatch, tmp_path, intake)
    entered = []

    async def app(scope, receive, send):
        entered.append(api_server._tracestate_stamp(scope)[1])

    _burst(run, monkeypatch, 2, app, {0: 5000, 1: 2000})
    return entered


@pytest.mark.parametrize(
    "knot, order", [(False, [1, 0]), (True, [0, 1])], ids=["linear", "knotted"]
)
def test_the_ps_read_reads_a_body_at_the_term_s_bytes_part(
    run, monkeypatch, tmp_path, knot, order  # noqa: F811
):
    # Heads 0.1 ms apart. Linear, body 0 is 5 ms of reading and body 1 2 ms:
    # read together, body 1 is in first. Knotted, they are 1.004 ms and
    # 1.001 ms, and body 0, read alone for its first 0.1 ms, is in first.
    intake = dict(KNOTTED)
    if not knot:
        for k in compass_run.KNOT_KEYS:
            del intake[k]
    assert _ps_order(run, monkeypatch, tmp_path, intake) == order


def test_the_uvloop_intake_refuses_a_knotted_term(monkeypatch, tmp_path):
    monkeypatch.setenv(INTAKE_UVLOOP_ENV, "1")
    _run_file(monkeypatch, tmp_path, KNOTTED)
    with pytest.raises(ValueError, match="http_intake term states a knot"):
        HttpChannel(None, None)
    monkeypatch.setenv(INTAKE_UVLOOP_ENV, "0")
    HttpChannel(None, None)


def test_under_the_uvloop_intake_a_new_connection_s_mark_orders_nothing(
    run, monkeypatch, tmp_path  # noqa: F811
):
    # Sent as 0 then 1, 0 marked new. The new-connection intake would have
    # 0's body in 2 ms + 3 ms after its arrival and 1's at it, reading 1
    # first; the uvloop intake reads them as sent in one poll phase.
    monkeypatch.setenv(INTAKE_UVLOOP_ENV, "1")
    monkeypatch.setenv(INTAKE_ORDER_ENV, "send")
    monkeypatch.setattr(HttpChannel, "_connection", lambda self, arrival, key: False)
    sizes = [3000, 1000]
    entered, arrival = _entered_in_turns(run, monkeypatch, tmp_path, sizes, news={0})
    end = arrival + sum(2e-3 + 1e-6 * s for s in sizes)
    assert [seq for seq, _ in entered] == [0, 1]
    assert [t for _, t in entered] == pytest.approx([end, end])


def test_a_fixed_relay_latency_leaves_a_knotted_bytes_part_as_service(
    tmp_path, monkeypatch
):
    # The fixed part past router_s (3 ms - 2 ms) delays the send; the bytes
    # part, at 1 us a byte to the knot and 0.2 us past it, is decode's service.
    monkeypatch.setenv(RELAY_LATENCY_ENV, "fixed")
    term = {**TERM, "fixed_s": 3e-3, "knot_bytes": 5000, "per_byte_hi_s": 2e-7}
    write(tmp_path, monkeypatch, router_s=2e-3, host={"relay": term})
    ids = list(range(100_000, 101_000))
    body = json.dumps({"kv_transfer_params": {"x": 1}, "prompt_token_ids": ids})
    body = body.encode()
    n = 4000 + len(body)
    at, sent = stamped(body, compass_run.relay(), 4000, compass_run.relay_bytes())
    assert at == pytest.approx(2.0 + 1e-3 + 1e-3)
    assert relay_carried(sent)[1] == pytest.approx(5000 * 1e-6 + (n - 5000) * 2e-7)


def test_the_admit_build_counts_the_ids_a_reference_stands_for(
    by_ref, monkeypatch  # noqa: F811
):
    # Prefill's response carries a reference to its 60,000 ids' file; the
    # build is priced on the ids as inline, as with ids by reference off.
    body = JSONResponse(_response(LONG)).body
    assert json.loads(body)[handoff.KEY][0] == handoff.REF
    assert _prompt_token_count(body) == len(LONG)
    monkeypatch.setattr(handoff, "_DIR", None)
    assert _prompt_token_count(JSONResponse(_response(LONG)).body) == len(LONG)
    nested = {"choices": [{"prompt_token_ids": list(range(7))}]}
    assert _prompt_token_count(json.dumps(nested).encode()) == 7


def test_the_lone_request_of_the_ps_read_is_in_at_its_intake(
    run, monkeypatch, tmp_path  # noqa: F811
):
    # A lone body is read alone: its turn and charge are as without the read.
    monkeypatch.setenv(INTAKE_READ_ENV, "ps")
    _run_file(monkeypatch, tmp_path, KNOTTED)
    entered = []

    async def app(scope, receive, send):
        entered.append(asyncio.get_running_loop().time())

    arrival = _burst(run, monkeypatch, 1, app, {0: 3000})
    assert entered == pytest.approx([arrival + FIXED + 1000 * 1e-6 + 2000 * 1e-9])
