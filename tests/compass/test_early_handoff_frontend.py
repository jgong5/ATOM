# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A simulated frontend's side of ATOM's P/D early handoff (#3773 + #3976):
the API server's capability, endpoint and early answer under
`atom.compass.run.early_handoff`, and the NDJSON answer's stamps
(`atom.utils.compass_loop._stamping`)."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from atom.compass import run as compass_run
from atom.compass.carriers import relay_carried
from atom.compass.kv.connector import EARLY_ANSWER
from atom.compass.run import early_handoff
from atom.utils.compass_loop import _stamping

RELAY = "frontend-P->router:relay"
DONE = "frontend-P->router:done"
LINE_1 = {"kv_transfer_params": {"transfer_id": "early-x", "dp_rank": 1}}
LINE_2 = {"atom_pd_prefill_done": {"ok": True, "finish_reason": "length"}}
NDJSON = [
    (b"content-type", b"application/x-ndjson"),
    (b"x-atom-pd-early-handoff", b"1"),
]


def answered(channels, chunks, relay=None):
    """What `_stamping` sends for an early-handoff answer whose body comes in
    `chunks`, on an LP whose channels out are `channels`; and each stamp asked."""
    sent, asked = [], []

    def stamp_send(ch, at=None):
        asked.append(ch)
        return 2.0 + len(asked), len(asked) - 1

    rt = SimpleNamespace(
        me="frontend-P",
        in_run=True,
        stamp_send=stamp_send,
        table=SimpleNamespace(
            channels_from=lambda me: [SimpleNamespace(name=c) for c in channels]
        ),
    )

    async def send(message):
        sent.append(message)

    async def go():
        stamping = _stamping(send, rt, RELAY, relay, [100])
        await stamping(
            {"type": "http.response.start", "status": 200, "headers": NDJSON}
        )
        for k, chunk in enumerate(chunks):
            more = k < len(chunks) - 1
            await stamping(
                {"type": "http.response.body", "body": chunk, "more_body": more}
            )

    asyncio.run(go())
    return sent, asked


def lines(sent):
    body = b"".join(m.get("body", b"") for m in sent[1:])
    return [json.loads(x) for x in body.split(b"\n") if x]


def test_line_one_goes_on_the_relay_and_line_two_on_done_as_they_come():
    """Line 1 leaves at once, stamped for the relay with its service, and line
    2, when it comes, under its own ``compass`` key for LP router's ``done``;
    neither waits for the body's end."""
    one = json.dumps(LINE_1).encode() + b"\n"
    two = json.dumps(LINE_2).encode() + b"\n"
    sent, asked = answered(
        [RELAY, DONE], [one[:10], one[10:], two, b""], relay=(1e-3, 1e-6, 5e-4)
    )
    assert sent[0]["headers"] == NDJSON, "the start held back"
    assert asked == [RELAY, DONE]
    first, second = lines(sent)
    assert first["kv_transfer_params"]["compass"] == "a:3.0;s:0"
    assert relay_carried(json.dumps(first).encode())[1] is not None, "no service"
    assert first["kv_transfer_params"]["transfer_id"] == "early-x"
    assert second == {**LINE_2, "compass": "a:4.0;s:1"}
    assert [m.get("more_body") for m in sent[1:]] == [True, True, True, False]
    assert sent[2]["body"].endswith(b"\n"), "line 1 left before line 2 came"


def test_line_two_goes_as_is_where_the_lp_sends_on_no_done_channel():
    """Without LP router line 2 has no channel: it passes unstamped, and the
    router reads it on the wall clock, choosing among no prefills."""
    one = json.dumps(LINE_1).encode() + b"\n"
    two = json.dumps(LINE_2).encode() + b"\n"
    sent, asked = answered(["frontend-P->frontend-D:relay"], [one + two, b""])
    assert asked == [RELAY]
    first, second = lines(sent)
    assert "compass" in first["kv_transfer_params"]
    assert second == LINE_2


# -- the API server's seams ---------------------------------------------------


@pytest.fixture
def api_server(monkeypatch):
    """ATOM's API server module, its early-handoff seams restored afterwards."""
    from atom.entrypoints.openai import api_server
    from atom.model_engine.engine_core_mgr import CoreManager

    for name in (
        "_mooncake_connector",
        "_mooncake_producer_endpoint",
        "EarlyAnswerListener",
    ):
        monkeypatch.setattr(api_server, name, getattr(api_server, name))
    monkeypatch.setattr(
        CoreManager, "_route_utility_response", CoreManager._route_utility_response
    )
    monkeypatch.setattr(early_handoff, "_LISTENER", [])
    return api_server


def config(role, connector="compass"):
    sub = {"kv_connector": connector, "kv_role": role, "compass_kv_write_req": "x"}
    return SimpleNamespace(
        kv_transfer_config={
            "kv_connector": "multi",
            "connectors": [sub, {"kv_connector": "mooncake_store"}],
        },
        pipeline_parallel_size=1,
        kv_cache_block_size=16,
        decode_context_parallel_size=1,
        tensor_parallel_size=8,
        hf_config=SimpleNamespace(model_type="deepseek_v4"),
    )


def test_without_the_declaration_nothing_is_offered_and_prefill_says_so(
    api_server, caplog
):
    """Main's default on and no declaration: the legacy relay, logged."""
    early_handoff.install("P", {}, "frontend-P")
    assert api_server._mooncake_connector(config("kv_producer"), "kv_producer") is None
    assert "legacy serial relay" in caplog.text
    capability = api_server.chunked_receive_capability(config("kv_consumer"))
    assert capability["accepts"] is False


def test_a_declared_run_offers_and_accepts_through_the_compass_connector(
    api_server,
):
    """Under the declaration the ``compass`` connector stands in for
    Mooncake's: prefill finds its producer, whose endpoint names nothing but
    its engine; decode declares it can receive."""
    run = {compass_run.PD_EARLY_HANDOFF: True}
    early_handoff.install("P", run, "frontend-P1")
    cfg = config("kv_producer")
    sub = api_server._mooncake_connector(cfg, "kv_producer")
    assert sub["kv_connector"] == "compass"
    endpoint = api_server._mooncake_producer_endpoint(cfg, sub)
    assert endpoint == {
        "remote_host": "compass-simulated-p1.invalid",
        "remote_handshake_port": 0,
        "remote_pp_size": 1,
        "block_size": 16,
        "dcp_size": 1,
        "remote_engine_id": "compass-simulated-p1",
    }
    capability = api_server.chunked_receive_capability(config("kv_consumer"))
    assert capability["accepts"] is True and capability["tp_size"] == 8
    mooncake = config("kv_producer", "mooncake")
    found = api_server._mooncake_connector(mooncake, "kv_producer")
    assert found["kv_connector"] == "mooncake", "Mooncake's own is not replaced"


def test_an_early_answer_comes_on_the_output_thread_to_its_waiter(api_server):
    """The listener the API server builds is the clocked one: an answer the
    engine sent on its output channel reaches the output thread as a utility
    reply, which hands it to the request waiting for it, once; any other
    utility reply goes where it went."""
    from atom.model_engine.engine_core_mgr import CoreManager

    early_handoff.install("P", {compass_run.PD_EARLY_HANDOFF: True}, "frontend-P")
    listener = api_server.EarlyAnswerListener("ipc://unused")
    told = []
    listener.expect("early-x", lambda: told.append("x"))
    listener.expect("early-y", lambda: told.append("y"))
    listener.forget("early-y")
    routed = []
    mgr = object.__new__(CoreManager)
    mgr.label = "P"
    mgr._rpc_router = SimpleNamespace(route=lambda rid, data: routed.append(rid))
    for _ in range(2):
        mgr._route_utility_response(0, {EARLY_ANSWER: "early-x"})
    mgr._route_utility_response(0, {EARLY_ANSWER: "early-y"})
    mgr._route_utility_response(0, {"request_id": "r1"})
    assert told == ["x"]
    assert routed == ["r1"]


def test_a_prefill_at_several_api_servers_offers_none_and_a_decode_still_accepts(
    api_server, monkeypatch, caplog
):
    """ATOM's front-end workers do not learn the DP rank at dispatch
    (`RemoteCoreManager.reports_dp_rank`), so a prefill at
    ``--api-server-count`` above one offers no early handoff; a simulated one
    serves them as lanes of one process, whose core manager would, so it is
    held to ATOM's rule. A decode at any count accepts: its hub, which the
    lanes share, serves ``/kv_transfer_info``."""
    from atom.utils import compass_loop

    monkeypatch.setattr(compass_loop, "_api_servers", 4)
    run = {compass_run.PD_EARLY_HANDOFF: True}
    early_handoff.install("P", run, "frontend-P")
    assert api_server._mooncake_connector(config("kv_producer"), "kv_producer") is None
    assert "--api-server-count 4 offers no early handoff" in caplog.text
    early_handoff.install("D", run, "frontend-D")
    assert api_server.chunked_receive_capability(config("kv_consumer"))["accepts"]
