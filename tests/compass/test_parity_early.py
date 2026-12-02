# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A recorded real P/D run stamps its early handoffs (ROCm/ATOM #3773 +
#3976) on ATOM's calls (`atom.compass.parity.early`): the engine core's
early answer, the API server listener's receipt of it, and the two NDJSON
lines the API server answers the router with, each written where the
recording writes its other stamps, and read back by transfer id.

ATOM's sender and listener run against doubles of their sockets; the API
server's `_nonstream_response` is ATOM's own, driven as Starlette drives a
streamed body.
"""

import asyncio
import contextlib
import json
import threading
import time
from types import SimpleNamespace

import pytest

from atom.compass import run as compass_run
from atom.compass.parity import early
from atom.kv_transfer.disaggregation.mooncake import early_answer


@pytest.fixture
def restored(monkeypatch):
    """`early`'s and ATOM's seams, put back after the test."""
    from atom.entrypoints.openai import api_server

    monkeypatch.setattr(
        early_answer.EarlyAnswerSender, "send", early_answer.EarlyAnswerSender.send
    )
    monkeypatch.setattr(
        early_answer.EarlyAnswerListener,
        "expect",
        early_answer.EarlyAnswerListener.expect,
    )
    monkeypatch.setattr(
        api_server, "_nonstream_response", api_server._nonstream_response
    )
    monkeypatch.setattr(early, "_sent", None)
    monkeypatch.setattr(early, "_answers", {})
    # The server's stop is not this test's: its line files are moved by hand.
    monkeypatch.setattr(compass_run, "_line_files", [])
    monkeypatch.setattr(compass_run, "_move_at_stop", lambda: None)
    return api_server


class _Push:
    """A PUSH socket: each string sent goes in `sent`."""

    def __init__(self):
        self.sent = []

    def send_string(self, s):
        self.sent.append(s)


def test_an_engine_core_s_early_answers_are_written_as_it_leaves(restored, tmp_path):
    path = tmp_path / f"dp1{early.SENDER_SUFFIX}"
    early.install_sender(path)
    early.install_sender(path)  # a second install wraps nothing more
    sender = early_answer.EarlyAnswerSender("ipc://unused")
    sender._socket = _Push()
    before = time.monotonic_ns()
    sender.send("early-a")
    sender.send("early-b")
    after = time.monotonic_ns()
    assert sender._socket.sent == ["early-a", "early-b"]
    assert not path.exists(), "nothing is written while the engine runs"
    compass_run._write_holds()  # as the engine leaves its loop

    sent = early.read_senders(tmp_path)
    assert list(sent) == ["early-a", "early-b"]
    a, b = sent["early-a"], sent["early-b"]
    assert a["rank"] == 1
    assert before <= a["t_send_ns"][0] <= a["t_send_ns"][1] <= b["t_send_ns"][0]
    assert b["t_send_ns"][1] <= after


def test_an_engine_core_that_sent_none_writes_none(restored, tmp_path):
    early.install_sender(tmp_path / f"dp0{early.SENDER_SUFFIX}")
    early.write_sender()
    assert not list(tmp_path.iterdir())


class _EarlyPrefill:
    """`api_server._EarlyPrefill`: its task ends `ends_after` s in, and an
    abort is noted."""

    def __init__(self, ends_after):
        async def drained():
            await asyncio.sleep(ends_after)
            return {"ok": True, "finish_reason": "length"}

        self.task = asyncio.ensure_future(drained())
        self.aborted = False

    def abort(self):
        self.aborted = True
        self.task.cancel()


def _answer(api_server, transfer_id, ends_after=0.02):
    """The early answer `_nonstream_response` builds for `transfer_id`, at
    DP rank 3, and its prefill."""
    prefill = _EarlyPrefill(ends_after)
    final = {
        "kv_transfer_output_meta_info": {"transfer_id": transfer_id, "dp_rank": 3},
        "_early_prefill": prefill,
    }
    body = {"kv_transfer_params": {"transfer_id": transfer_id}}
    return api_server._nonstream_response(body, final), prefill


async def _send_all(response, sent):
    """Starlette's stream of `response`'s body: each chunk sent (1 ms)."""
    async for chunk in response.body_iterator:
        await asyncio.sleep(1e-3)
        sent.append(chunk)


async def _router_leaves_after_line_one(response, sent):
    """`_send_all`, cancelled while it waits for line 2, as a router that
    hangs up cancels Starlette's stream."""
    task = asyncio.ensure_future(_send_all(response, sent))
    while not sent:
        await asyncio.sleep(1e-3)
    await asyncio.sleep(5e-3)
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task


def test_an_api_server_s_early_requests_are_stamped_from_registration_to_line_two(
    restored, tmp_path
):
    api_server = restored
    early.install_frontend(tmp_path)
    (lines_file,) = compass_run._line_files
    listener = SimpleNamespace(_lock=threading.Lock(), _waiting={})
    told = []
    # The request registers before its submit; the listener thread runs the
    # callback when the engine core's answer comes.
    early_answer.EarlyAnswerListener.expect(listener, "early-a", lambda: told.append(1))
    early_answer.EarlyAnswerListener.expect(listener, "early-b", lambda: None)
    time.sleep(1e-3)
    callback = listener._waiting.pop("early-a")
    threading.Thread(target=callback).start()
    while not told:
        time.sleep(1e-4)

    async def serve():
        sent = []
        response, prefill = _answer(api_server, "early-a")
        assert response.headers["x-atom-pd-early-handoff"] == "1"
        await _send_all(response, sent)
        assert not prefill.aborted
        # early-b's router leaves after line 1: its prefill is aborted.
        gone = []
        response, left = _answer(api_server, "early-b", ends_after=10)
        await _router_leaves_after_line_one(response, gone)
        assert left.aborted and len(gone) == 1
        return sent

    sent = asyncio.run(serve())
    assert [json.loads(s) for s in sent][1] == {
        "atom_pd_prefill_done": {"ok": True, "finish_reason": "length"}
    }
    assert not (tmp_path / early.FRONTEND).exists()
    lines_file.move()  # as the server stops

    lines = early.read_frontend(tmp_path)
    a, b = lines["early-a"], lines["early-b"]
    assert a["dp_rank"] == b["dp_rank"] == 3
    one, two = a["t_line1_ns"], a["t_line2_ns"]
    stamps = [a["t_expect_ns"], a["t_answer_ns"], *one, *two]
    assert stamps == sorted(stamps)
    # Line 2 waited for the prefill's end, 20 ms after line 1.
    assert two[0] - one[1] >= 15e6
    assert a["bytes"] == [len(s) for s in sent]
    # No answer came for early-b (its answer is ATOM's to give); only line 1 went.
    assert b["t_answer_ns"] is None
    assert "t_line1_ns" in b and "t_line2_ns" not in b


def test_an_api_server_run_as_main_is_stamped_where_it_runs(
    restored, tmp_path, monkeypatch
):
    """Under ``python -m`` the API server is `__main__`, which its handlers
    call `_nonstream_response` in: that copy's binding is replaced too, and
    no other copy is imported."""
    import sys
    import types

    api_server = restored
    main = types.ModuleType("__main__")
    main.__file__ = api_server.__file__
    main._nonstream_response = api_server._nonstream_response
    monkeypatch.setitem(sys.modules, "__main__", main)
    early.install_frontend(tmp_path)
    for module in (main, api_server):
        assert getattr(module._nonstream_response, early._STAMPED)


def test_a_json_answer_is_not_stamped(restored, tmp_path):
    """A prefill answered after its prefill (the legacy relay) is no early
    request: its JSON answer goes as ATOM sends it, and no file is written."""
    api_server = restored
    early.install_frontend(tmp_path)
    response = api_server._nonstream_response({"text": ""}, {"text": ""})
    assert response.media_type == "application/json"
    compass_run._line_files[0].move()
    assert not (tmp_path / early.FRONTEND).exists()


def test_the_router_s_stamps_are_read_by_transfer_id(tmp_path):
    path = tmp_path / early.ROUTER_STAMPS
    path.write_text(
        "5 l1 early-a\n9 d early-a\n7 l1 early-b\n20 l2 early-a\n21 drop early-a\n"
    )
    assert early.read_router(path) == {
        "early-a": {"l1": 5, "d": 9, "l2": 20, "drop": 21},
        "early-b": {"l1": 7},
    }
    assert early.read_router(tmp_path / "none") == {}


def test_an_instance_on_another_node_is_put_on_the_deployment_s_clock(tmp_path):
    """Decode on node-b, whose clock runs 2 s ahead, then 2.001 s ahead
    100 s later; prefill on this node."""
    from atom.compass.drive import clock_pair

    for side, host in (("prefill", "127.0.0.1"), ("decode", "10.0.0.2")):
        (tmp_path / side).mkdir()
        (tmp_path / side / "server.json").write_text(
            json.dumps({"url": f"http://{host}:8000", "pid": 1})
        )
    pairs = [
        {"node": "10.0.0.2", "mono_ns": 0, "offset_ns": 2 * 10**9, "error_ns": 5000},
        {
            "node": "10.0.0.2",
            "mono_ns": 100 * 10**9,
            "offset_ns": 2_001_000_000,
            "error_ns": 8000,
        },
    ]
    (tmp_path / clock_pair.FILE).write_text(
        "".join(json.dumps(p) + "\n" for p in pairs)
    )
    here, error = early.instance_clock(tmp_path / "prefill")
    assert (here(123), error) == (123, 0.0)
    here, error = early.instance_clock(tmp_path / "decode")
    assert error == pytest.approx(8e-6)
    assert here(2 * 10**9) == 0
    # Halfway between the pairs on that node's clock, the offset halfway too.
    assert here(52_000_500_000) == pytest.approx(50 * 10**9, abs=1)
