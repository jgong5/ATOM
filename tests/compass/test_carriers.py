# SPDX-License-Identifier: MIT
"""The tracestate and SSE comment carriers, and the SSE stamps `HttpChannel` writes.

A stream is driven through the shipped wrapper every streaming endpoint
returns, `_client_stream`, in a `StreamingResponse` served behind `HttpChannel`,
with a real `LPRuntime` installed as the frontend's clock, and the chat
response is ATOM's own `stream_chat_response`.
"""

import asyncio
import json
import re

import pytest
from starlette.responses import StreamingResponse

from atom.entrypoints.openai import api_server
from atom.entrypoints.openai.serving_chat import stream_chat_response
from atom.entrypoints.openai.streaming_dispatch import StreamOutputCollector
from compass.core import loop as compass_loop
from compass.core import runtime as clock
from compass.core.carriers import (
    answer_header,
    answer_stamp,
    relay_carried,
    sse_stamp,
    tracestate_jitter,
    tracestate_stamp,
    tracestate_with,
    with_relay_stamp,
)
from compass.core.clock import LpId
from compass.core.loop import HttpChannel
from compass.core.runtime import LPRuntime
from compass.engines.atom import run as compass_run
from compass.engines.atom.topology import prefill_decode_table, single_engine_table
from compass.engines.sglang.topology import channel_table as sglang_table

STREAM = "frontend->traffic:stream"
STREAM_S = 0.002
VENDORS = "rojo=00f067aa0ba902b7, congo=t61rcWkgMzE"
FRAMES = ["data: a\n\n", "event: x\ndata: b\n\n", "data: c\n\ndata: [DONE]\n\n"]


def _runtime(now, *, in_run=True):
    table = single_engine_table(admission_s=0.54e-3, ipc_s=0.001, stream_s=STREAM_S)
    rt = LPRuntime(LpId("frontend"), table, conn=None)
    rt.now = now
    if in_run:
        rt.start_run()
    return rt


@pytest.fixture
def installed():
    def install(rt):
        clock.install(rt)
        return rt

    yield install
    clock.install(None)


def _client_text(source):
    """The body messages the client is sent, each non-empty one as text."""
    sent = []

    async def app(scope, receive, send):
        stream = api_server._client_stream(source, "req-1")
        await StreamingResponse(stream, media_type="text/event-stream")(
            scope, receive, send
        )

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        if message["type"] == "http.response.body" and message["body"]:
            sent.append(message["body"].decode())

    scope = {
        "type": "http",
        "asgi": {"spec_version": "2.4"},
        "method": "GET",
        "path": "/stream",
        "headers": [],
    }
    asyncio.run(HttpChannel(app, lambda scope: None)(scope, receive, send))
    return sent


async def _replay(frames):
    for f in frames:
        yield f


class TestTracestate:
    @pytest.mark.parametrize("arrival", [0.0, 12.345, 1e-05, 0.1 + 0.2, float("inf")])
    def test_round_trip(self, arrival):
        assert tracestate_stamp(tracestate_with(None, arrival, 17)) == (arrival, 17)

    def test_the_entry_goes_first_and_other_vendors_keep_their_order(self):
        header = tracestate_with(VENDORS, 1.5, 3)
        assert header == "compass=a:1.5;s:3,rojo=00f067aa0ba902b7,congo=t61rcWkgMzE"
        assert tracestate_stamp(header) == (1.5, 3)

    def test_31_other_entries_are_all_kept_behind_it(self):
        others = [f"v{i}=x" for i in range(31)]
        header = tracestate_with(",".join(others), 1.5, 3)
        assert header.split(",") == ["compass=a:1.5;s:3", *others]

    def test_past_32_entries_the_last_is_dropped_and_the_stamp_kept(self):
        others = [f"v{i}=x" for i in range(32)]
        header = tracestate_with(",".join(others), 1.5, 3)
        assert header.split(",") == ["compass=a:1.5;s:3", *others[:31]]
        assert tracestate_stamp(header) == (1.5, 3)

    @pytest.mark.parametrize("header", ["", " ", " , ", "rojo=1,,", ",rojo=1"])
    def test_empty_members_are_dropped(self, header):
        expected = "compass=a:1.5;s:3" + (",rojo=1" if "rojo" in header else "")
        assert tracestate_with(header, 1.5, 3) == expected

    def test_a_space_after_the_comma_is_allowed(self):
        assert tracestate_stamp("rojo=1, compass=a:1.5;s:3") == (1.5, 3)

    @pytest.mark.parametrize("header", [None, "", VENDORS, "compassion=a:1;s:2"])
    def test_no_compass_entry_reads_as_none(self, header):
        assert tracestate_stamp(header) is None

    @pytest.mark.parametrize(
        "value",
        [
            "",
            "a:x;s:1",
            "a:1.0",
            "a:1.0;s:-1",
            "s:1;a:1.0",
            "a:nan;s:1",
            "a:-1.0;s:1",
            "a:1.0;s:1x",
            "a:1.2.3;s:1",
        ],
    )
    def test_a_malformed_entry_is_refused_by_name(self, value):
        with pytest.raises(ValueError, match="^malformed compass tracestate entry"):
            tracestate_stamp(f"{VENDORS},compass={value}")

    def test_two_entries_are_refused(self):
        with pytest.raises(ValueError, match="more than one compass entry"):
            tracestate_stamp("compass=a:1.0;s:1,rojo=1,compass=a:2.0;s:2")

    def test_writing_a_second_entry_is_refused(self):
        with pytest.raises(ValueError, match="already has a compass entry"):
            tracestate_with("rojo=1,compass=a:1.0;s:1", 2.0, 2)

    @pytest.mark.parametrize("jitter", [0.0, 1.0, 48000.0, 0.1 + 0.2, 3.5e-07, 2e20])
    def test_an_intake_jitter_round_trips_beside_the_stamp(self, jitter):
        header = tracestate_with(VENDORS, 1.5, 3, jitter)
        assert header.startswith(f"compass=a:1.5;s:3;j:{jitter!r},rojo=")
        assert tracestate_stamp(header) == (1.5, 3)
        assert tracestate_jitter(header) == jitter

    @pytest.mark.parametrize("header", [None, "", VENDORS, "compass=a:1.5;s:3"])
    def test_no_intake_jitter_reads_as_zero(self, header):
        assert tracestate_jitter(header) == 0.0

    def test_a_stamp_with_no_jitter_names_none(self):
        assert tracestate_with(None, 1.5, 3) == "compass=a:1.5;s:3"
        assert tracestate_with(None, 1.5, 3, None) == "compass=a:1.5;s:3"

    @pytest.mark.parametrize(
        "value", ["a:1.0;s:1;j:", "a:1.0;s:1;j:x", "a:1.0;s:1;j:-1.0", "a:1.0;s:1;x:2"]
    )
    def test_a_malformed_jitter_is_refused_by_name(self, value):
        for read in (tracestate_stamp, tracestate_jitter):
            with pytest.raises(ValueError, match="^malformed compass tracestate entry"):
                read(f"{VENDORS},compass={value}")

    @pytest.mark.parametrize(
        "jitter",
        [-1.0, float("nan"), float("inf"), pytest.param(10**400, id="past-a-float")],
    )
    def test_writing_a_jitter_that_is_no_count_of_bytes_is_refused(self, jitter):
        with pytest.raises(ValueError, match="no finite count of bytes"):
            tracestate_with(None, 1.5, 3, jitter)


def test_a_relay_service_too_large_for_a_float_is_refused_by_name():
    body = b'{"kv_transfer_params": {"compass": "a:1.0;s:0", "compass_relay_s": %d}}'
    with pytest.raises(ValueError, match="malformed compass_relay_s 10+;"):
        relay_carried(body % 10**400)
    with pytest.raises(ValueError, match="relay service 10+ is no finite seconds"):
        with_relay_stamp(body, lambda: (1.0, 0), 10**400)


class TestSseComment:
    @pytest.mark.parametrize(
        "line", ["", "data: x", ": ping", ": compassion", "event: compass"]
    )
    def test_any_other_line_reads_as_none(self, line):
        assert sse_stamp(line) is None

    @pytest.mark.parametrize(
        "line",
        [
            ": compass a=x s=1",
            ": compass a=1.0",
            ": compass a=1.0 s=1 more",
            ": compass s=1 a=1.0",
        ],
    )
    def test_a_malformed_comment_is_refused_by_name(self, line):
        with pytest.raises(ValueError, match="^malformed compass SSE comment"):
            sse_stamp(line)

    def test_an_event_that_is_no_clock_message_reads_its_arrival_and_no_seq(self):
        assert sse_stamp(": compass a=1.25 s=-") == (1.25, None)
        assert sse_stamp(": compass a=1.25 s=3") == (1.25, 3)


class TestTheStreamWriter:
    def test_compass_off_the_stream_is_unchanged(self):
        assert _client_text(_replay(FRAMES)) == FRAMES

    def test_with_only_the_done_event_on_the_clock_the_rest_carry_their_time_and_no_seq(self, installed, monkeypatch):
        from compass.core import carriers

        monkeypatch.setenv(carriers.STREAM_CLOCK_ENV, "done")  # opt-in, as the M3.1 kit runs; unset: "all"
        rt = installed(_runtime(2.0))
        text = "".join(_client_text(_replay(FRAMES)))
        stamps = [sse_stamp(e.split("\n", 1)[0]) for e in text.split("\n\n")[:-1]]
        assert rt.send_log == [(STREAM, 0, 2.0 + STREAM_S)]
        assert stamps == [(2.0 + STREAM_S, None)] * (len(stamps) - 1) + [(2.0 + STREAM_S, 0)]

    def test_outside_the_run_the_stream_is_unchanged(self, installed):
        rt = installed(_runtime(1.0, in_run=False))
        assert _client_text(_replay(FRAMES)) == FRAMES
        assert rt.send_log == []

    def test_an_unterminated_frame_is_refused_by_name(self, installed):
        rt = installed(_runtime(1.0))
        with pytest.raises(
            ValueError, match=r"^unterminated SSE frame 'data: \{\"x\":'"
        ):
            _client_text(_replay(['data: a\n\ndata: {"x":', "1}\n\n"]))
        assert rt.send_log == []

    def test_a_chat_stream_carries_one_stamp_per_event(self, installed):
        rt = installed(_runtime(2.0))
        collector = StreamOutputCollector("req-1")
        collector.put_nowait({"text": "Hi", "token_ids": [1], "finished": True})
        sent = []

        async def chat():
            async for c in stream_chat_response(
                request_id="req-1",
                model="model",
                stream_collector=collector,
                seq_id=0,
                num_prompt_tokens=1,
                cleanup_stream=lambda *a, **k: None,
                cleanup_request=lambda *a, **k: None,
            ):
                sent.append(c)
                yield c

        text = "".join(_client_text(chat()))
        events = text.split("\n\n")[:-1]
        stamps = [sse_stamp(e.split("\n", 1)[0]) for e in events]
        assert stamps == [(a, s) for _, s, a in rt.send_log]
        assert rt.send_log == [(STREAM, s, 2.0 + STREAM_S) for s in range(len(events))]
        assert len(events) > len(sent) and events[-1].endswith("data: [DONE]")
        assert re.sub(r"(?m)^: compass .*\n", "", text) == "".join(sent)

    @pytest.mark.parametrize("per_event", [None, 1e-3], ids=["unstated", "stated"])
    def test_each_event_but_done_is_charged_its_http_stream_term_before_its_stamp(
        self, installed, tmp_path, monkeypatch, per_event
    ):
        """The loop sends each event after its own work on it: a decode
        server's ~50 us at c=256 (#3720). The [DONE] after the last event
        costs nothing of its own."""
        run = {"bound_s": 1.0}
        if per_event is not None:
            run["host"] = {"http_stream": {"per_event_s": per_event}}
        (tmp_path / "run.json").write_text(json.dumps(run))
        monkeypatch.setenv(compass_run.ENV, str(tmp_path / "run.json"))
        rt = installed(_runtime(2.0))
        charged = []

        def charge(d):
            charged.append((d, len(rt.send_log)))
            rt.now += d

        monkeypatch.setattr(compass_loop, "charge", charge)
        text = "".join(_client_text(_replay(FRAMES)))
        assert re.sub(r"(?m)^: compass .*\n", "", text) == "".join(FRAMES)
        d = per_event or 0.0
        if per_event is None:
            assert charged == []
        else:
            # One charge per frame, before its stamps: a, b, then c beside [DONE].
            assert charged == [(d, 0), (d, 1), (d, 2)]
        at = [2.0 + d + STREAM_S, 2.0 + 2 * d + STREAM_S, *[2.0 + 3 * d + STREAM_S] * 2]
        assert [(ch, s) for ch, s, _ in rt.send_log] == [(STREAM, s) for s in range(4)]
        assert [a for _, _, a in rt.send_log] == pytest.approx(at)

    def test_behind_the_router_lp_frontend_d_stamps_its_stream_to_the_router(
        self, installed
    ):
        table = prefill_decode_table(
            admission_s=0.54e-3,
            ipc_s=0.001,
            stream_s=STREAM_S,
            router_s=0.004,
            kv_write_req_s=0.001,
            router_in_s=0.001,
        )
        rt = LPRuntime(LpId("frontend-D"), table, conn=None)
        rt.now = 2.0
        rt.start_run()
        installed(rt)
        text = "".join(_client_text(_replay(FRAMES)))
        stamps = [sse_stamp(e.split("\n", 1)[0]) for e in text.split("\n\n")[:-1]]
        assert rt.send_log == [
            ("frontend-D->router:stream", s, 2.001) for s in range(len(stamps))
        ]
        assert stamps == [(a, s) for _, s, a in rt.send_log]

    def test_an_sglang_prefill_server_stamps_its_stream_on_its_relay(self, installed):
        """The router drains it; SGLang's prefill replies with a whole stream."""
        table = sglang_table(
            {
                "admission_s": 0.54e-3,
                "ipc_s": 0.001,
                "stream_s": STREAM_S,
                "router_s": 0.004,
                "router_in_s": 0.001,
                "kv_write_req_s": 0.001,
            }
        )
        rt = LPRuntime(LpId("frontend-P"), table, conn=None)
        rt.now = 2.0
        rt.start_run()
        installed(rt)
        text = "".join(_client_text(_replay(FRAMES)))
        stamps = [sse_stamp(e.split("\n", 1)[0]) for e in text.split("\n\n")[:-1]]
        assert rt.send_log == [
            ("frontend-P->router:relay", s, 2.001) for s in range(len(stamps))
        ]
        assert stamps == [(a, s) for _, s, a in rt.send_log]


def _answered(rt, trigger, generation=True, status=400):
    """What a `status` answer to a request served with `trigger`, a
    `generation` request or not (a scrape), reaches the socket as."""
    sent = []

    async def socket(message):
        sent.append(message)

    async def answer():
        compass_loop._TRIGGER.set(trigger)
        send = compass_loop._stamping_events(socket, rt, generation=generation)
        await send({"type": "http.response.start", "status": status, "headers": []})
        await send({"type": "http.response.body", "body": b"{", "more_body": True})
        await send({"type": "http.response.body", "body": b"}"})

    asyncio.run(answer())
    return sent


class TestAnswer:
    @pytest.mark.parametrize("arrival", [0.0, 12.345, 0.1 + 0.2, float("inf")])
    def test_round_trip(self, arrival):
        name, value = answer_header(arrival, 17, "router->traffic:answer")
        got = answer_stamp({name.decode().title(): value.decode()})
        assert got == (arrival, 17, "router->traffic:answer")

    @pytest.mark.parametrize("headers", [None, {}, {"content-type": "x"}])
    def test_no_compass_header_reads_as_none(self, headers):
        assert answer_stamp(headers) is None

    def test_a_malformed_header_is_refused_by_name(self):
        with pytest.raises(ValueError, match="^malformed compass response header"):
            answer_stamp({"compass": "a=1.0;s=0"})

    def test_a_stamped_request_s_answer_is_stamped_once_whole(self):
        rt = _runtime(1.0)
        start, *body = _answered(rt, ("traffic->frontend:http", 0))
        assert rt.send_log == [(STREAM, 0, 1.0 + STREAM_S)]
        assert start["headers"] == [answer_header(1.0 + STREAM_S, 0, STREAM)]
        assert [m["body"] for m in body] == [b"{", b"}"]

    @pytest.mark.parametrize(
        "trigger, in_run, generation, status",
        [
            (None, True, True, 400),
            (("traffic->frontend:http", 0), False, True, 400),
            (("traffic->frontend:http", 0), True, False, 400),
            (("traffic->frontend:http", 0), True, True, 200),
        ],
        ids=["unstamped", "off-run", "scrape", "served"],
    )
    def test_an_unstamped_answer_a_scrape_one_off_the_run_or_a_200_is_unchanged(
        self, trigger, in_run, generation, status
    ):
        rt = _runtime(1.0, in_run=in_run)
        start, *_ = _answered(rt, trigger, generation, status)
        assert start["headers"] == [] and rt.send_log == []

    @pytest.mark.parametrize(
        "me, pd, channel",
        [
            ("frontend-P", {"router_in_s": 0.001}, "frontend-P->router:answer"),
            ("frontend-D", {"router_in_s": 0.001}, "frontend-D->router:stream"),
            (
                "frontend-D",
                {"router_in_s": 0.001, "stream_bypass": True},
                "frontend-D->router:final",
            ),
            (
                "frontend-P",
                {"router_in_s": 0.001, "chunked": True},
                "frontend-P->router:answer",
            ),
            ("frontend-P", {}, "frontend-P->traffic:answer"),
            ("frontend-D", {}, "frontend-D->traffic:stream"),
        ],
        ids=["P-router", "D-router", "D-bypass", "P-chunked", "P", "D"],
    )
    def test_a_pd_refusal_is_stamped_on_its_way_to_traffic(self, me, pd, channel):
        """With the router LP or without it, under a stream bypass or a chunked
        transfer or neither."""
        table = prefill_decode_table(
            admission_s=0.54e-3,
            ipc_s=0.001,
            stream_s=STREAM_S,
            router_s=0.004,
            kv_write_req_s=0.001,
            **pd,
        )
        rt = LPRuntime(LpId(me), table, conn=None)
        rt.now = 1.0
        rt.start_run()
        start, *_ = _answered(rt, ("router->frontend-D:relay", 0))
        arrival = 1.0 + table.lookahead(channel)
        assert rt.send_log == [(channel, 0, arrival)]
        assert start["headers"] == [answer_header(arrival, 0, channel)]


def test_a_new_connection_mark_rides_last_in_the_compass_entry():
    """A request sent on a new connection ends its compass entry in ``;n:1``,
    after any jitter; the stamp and the jitter read as before, and a request
    with no mark, or no entry, is on a kept-alive connection."""
    from compass.core.carriers import (
        tracestate_jitter,
        tracestate_new_conn,
        tracestate_stamp,
        tracestate_with,
    )

    plain = tracestate_with("vendor=x", 1.25, 7)
    new = tracestate_with("vendor=x", 1.25, 7, new_conn=True)
    both = tracestate_with(None, 1.25, 7, 4800.5, True)
    assert plain == "compass=a:1.25;s:7,vendor=x"
    assert new == "compass=a:1.25;s:7;n:1,vendor=x"
    assert both == "compass=a:1.25;s:7;j:4800.5;n:1"
    assert [tracestate_stamp(h) for h in (plain, new, both)] == [(1.25, 7)] * 3
    assert tracestate_jitter(both) == 4800.5 and tracestate_jitter(new) == 0.0
    assert [tracestate_new_conn(h) for h in (plain, new, both, None, "v=1")] == [
        False,
        True,
        True,
        False,
        False,
    ]


@pytest.mark.parametrize(
    "value, done", [(None, False), ("", False), ("all", False), ("done", True)]
)
def test_the_stream_clock_reads_done_or_all_and_refuses_any_other_value(
    monkeypatch, value, done
):
    from compass.core import carriers

    if value is None:
        monkeypatch.delenv(carriers.STREAM_CLOCK_ENV, raising=False)
    else:
        monkeypatch.setenv(carriers.STREAM_CLOCK_ENV, value)
    assert carriers.stream_clock_done() is done
    monkeypatch.setenv(carriers.STREAM_CLOCK_ENV, "1")
    with pytest.raises(ValueError, match=r"ATOM_COMPASS_STREAM_CLOCK='1' is refused"):
        carriers.stream_clock_done()
