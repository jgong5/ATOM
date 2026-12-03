# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A decode frontend's per-token charges and stamps, held on a recorded stream.

Three streams are served at once behind ATOM's own middleware, through
`HttpChannel` on a `CompassEventLoop`, with frontend-D's `LPRuntime` on a
co-hosted clock authority that grants ceilings, so the loop answers its own
charges below them (`LPRuntime._own_step`). Each token is decoded on the loop
through `wrap_decode`, which charges the decode, then sent as one SSE event,
which is charged the ``http_stream`` term and stamped on the stream to the
router. Each stream sleeps `GAP` on the LP clock before each token, so the
streams' tokens fall due together, as a decode step's do; their body messages
pass anyio's memory streams in ``BaseHTTPMiddleware``, so the order the loop
charges and stamps them in is the order of those streams' awaits.

What frontend-D tells the authority, its sends and its own steps with each
request, is the record. `RECORD` was taken at 50d08f056, before the path's CPU
per token was cut; a change that moves a charge, a stamp or an own step, or
the order the streams take the loop in, moves it.
"""

import asyncio
import json
import math
import threading
import uuid

import fastapi
import pytest
from starlette.responses import StreamingResponse

from atom.compass import clock_transport
from atom.compass import run as compass_run
from atom.compass.clock import NER, ClockAuthority, LpId, prefill_decode_table
from atom.entrypoints.openai import api_server
from atom.utils import clock
from atom.utils.clock import LPRuntime
from atom.utils.compass_loop import CompassEventLoop, HttpChannel, wrap_decode

PER_EVENT = 2.0**-10
DECODE = {"fixed_s": 2.0**-11, "tokens_per_s": 2.0**16, "tokens": (1, 64)}
STREAMS, TOKENS, GAP = 3, 4, 2.0**-8
TABLE = prefill_decode_table(
    admission_s=0.54e-3,
    ipc_s=0.001,
    stream_s=0.002,
    router_s=2.0**-12,
    kv_write_req_s=2.0**-10,
    router_in_s=2.0**-14,
)
SCOPE = {
    "type": "http",
    "asgi": {"version": "3.0", "spec_version": "2.4"},
    "http_version": "1.1",
    "method": "GET",
    "scheme": "http",
    "root_path": "",
    "query_string": b"",
    "headers": [],
    "server": ("127.0.0.1", 8000),
    "client": ("127.0.0.1", 9000),
}

#: What frontend-D sends the authority, ``(kind, t, sends, own steps)``.
# fmt: off
RECORD = [
    ('NER', 0.00390625, [], []),
    ('TAR', 0.006439208984375, [], [('TAR', 0.004425048828125, 0.004425048828125, 0), ('TAR', 0.00494384765625, 0.00494384765625, 0), ('TAR', 0.005462646484375, 0.005462646484375, 0)]),
    ('NER', 0.009368896484375, [('frontend-D->router:stream', 0, 0.006500244140625), ('frontend-D->router:stream', 1, 0.007476806640625), ('frontend-D->router:stream', 2, 0.008453369140625)], [('TAR', 0.007415771484375, 0.007415771484375, 1), ('TAR', 0.008392333984375, 0.008392333984375, 2)]),
    ('TAR', 0.01190185546875, [], [('TAR', 0.0098876953125, 0.0098876953125, 0), ('TAR', 0.010406494140625, 0.010406494140625, 0), ('TAR', 0.01092529296875, 0.01092529296875, 0)]),
    ('NER', 0.01483154296875, [('frontend-D->router:stream', 3, 0.011962890625), ('frontend-D->router:stream', 4, 0.012939453125), ('frontend-D->router:stream', 5, 0.013916015625)], [('TAR', 0.01287841796875, 0.01287841796875, 1), ('TAR', 0.01385498046875, 0.01385498046875, 2)]),
    ('TAR', 0.017364501953125, [], [('TAR', 0.015350341796875, 0.015350341796875, 0), ('TAR', 0.015869140625, 0.015869140625, 0), ('TAR', 0.016387939453125, 0.016387939453125, 0)]),
    ('NER', 0.020294189453125, [('frontend-D->router:stream', 6, 0.017425537109375), ('frontend-D->router:stream', 7, 0.018402099609375), ('frontend-D->router:stream', 8, 0.019378662109375)], [('TAR', 0.018341064453125, 0.018341064453125, 1), ('TAR', 0.019317626953125, 0.019317626953125, 2)]),
    ('TAR', 0.0228271484375, [], [('TAR', 0.02081298828125, 0.02081298828125, 0), ('TAR', 0.021331787109375, 0.021331787109375, 0), ('TAR', 0.0218505859375, 0.0218505859375, 0)]),
    ('NER', math.inf, [('frontend-D->router:stream', 9, 0.02288818359375), ('frontend-D->router:stream', 10, 0.02386474609375), ('frontend-D->router:stream', 11, 0.02484130859375), ('frontend-D->router:stream', 12, 0.02484130859375), ('frontend-D->router:stream', 13, 0.02484130859375), ('frontend-D->router:stream', 14, 0.02484130859375)], [('TAR', 0.0238037109375, 0.0238037109375, 1), ('TAR', 0.0247802734375, 0.0247802734375, 2)]),
]
# fmt: on


class _Recorded:
    """frontend-D's connection: each request it sends, as
    ``(kind, t, sends, own steps)``."""

    def __init__(self, conn) -> None:
        self.conn, self.requests = conn, []

    def send(self, msg) -> None:
        kind, t, log, _, *extra = msg
        steps = [tuple(s) for s in extra[0]] if extra else []
        self.requests.append((kind, t, [tuple(e) for e in log], steps))
        self.conn.send(msg)

    def recv(self):
        return self.conn.recv()


@pytest.fixture
def frontend_d(tmp_path, monkeypatch):
    """frontend-D in its run on an authority that grants ceilings, its host
    entry charging `PER_EVENT` a streamed event; the router takes each event
    it is released, and every other LP is idle."""
    run = {"bound_s": 1.0, "host": {"http_stream": {"per_event_s": PER_EVENT}}}
    (tmp_path / "run.json").write_text(json.dumps(run))
    monkeypatch.setenv(compass_run.ENV, str(tmp_path / "run.json"))
    endpoint = f"inproc:test-stream-token-record-{uuid.uuid4().hex}"
    authority = ClockAuthority(TABLE, ceilings=True, wide_ceilings=True)
    server = clock_transport.serve(authority, endpoint)
    me, router = LpId("frontend-D"), LpId("router")
    idle = (NER, math.inf, [], math.inf)
    for lp in TABLE.registry.ids():
        if lp not in (me, router):
            clock_transport.connect(lp, endpoint).send(idle)
    sink = clock_transport.connect(router, endpoint)
    sink.send(idle)

    def take():
        while sink.recv()[0] < math.inf:
            sink.send(idle)

    thread = threading.Thread(target=take, name="router", daemon=True)
    thread.start()
    conn = _Recorded(clock_transport.connect(me, endpoint))
    rt = LPRuntime(me, TABLE, conn)
    rt.start_run()
    clock.install(rt)
    try:
        yield conn
    finally:
        clock.install(None)
        thread.join(10)
        server.close()


def _app() -> fastapi.FastAPI:
    """An app with the API server's middleware; stream ``k`` decodes and
    sends `TOKENS` tokens through the wrapper every streaming endpoint
    returns, sleeping `GAP` on the LP clock before each."""
    app = fastapi.FastAPI()
    app.user_middleware = list(api_server.app.user_middleware)
    decode = wrap_decode(lambda ids, **_: " ".join(map(str, ids)), DECODE)

    async def tokens(k: int):
        for n in range(TOKENS):
            await asyncio.sleep(GAP)
            text = decode([k, n], skip_special_tokens=True)
            yield f"data: {json.dumps({'k': k, 'text': text})}\n\n"
        yield "data: [DONE]\n\n"

    @app.get("/stream/{k}")
    async def stream(k: int):
        return StreamingResponse(
            api_server._client_stream(tokens(k), f"req-{k}"),
            media_type="text/event-stream",
        )

    return app


def _serve_all() -> list[list[str]]:
    """The `STREAMS` streams served at once on one loop to the run's end; the
    events each client is sent, stamps stripped."""
    got = [[] for _ in range(STREAMS)]

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    def client(k):
        async def send(message):
            if message["type"] == "http.response.body" and message["body"]:
                got[k] += [
                    e.split("\n", 1)[1]
                    for e in message["body"].decode().split("\n\n")[:-1]
                ]

        return send

    async def all_streams():
        channel = HttpChannel(_app(), lambda scope: None)
        await asyncio.gather(
            *(
                channel(
                    {
                        **SCOPE,
                        "path": f"/stream/{k}",
                        "raw_path": f"/stream/{k}".encode(),
                    },
                    receive,
                    client(k),
                )
                for k in range(STREAMS)
            )
        )

    loop = CompassEventLoop()
    loop.run_until_complete(all_streams())
    loop.run_forever()  # the run ends at the +inf grant
    loop.close()
    return got


def test_the_streamed_tokens_charges_and_stamps_are_the_recorded_ones(frontend_d):
    """Every token of three streams served at once is charged its decode and
    its event, stamped on the stream to the router and stepped below the
    ceiling as recorded, each client gets its events in order, and the
    authority is asked no more than recorded."""
    got = _serve_all()
    for k, events in enumerate(got):
        assert [json.loads(e[6:])["k"] for e in events[:-1]] == [k] * TOKENS
        assert events[-1] == "data: [DONE]"
    assert frontend_d.requests == RECORD
