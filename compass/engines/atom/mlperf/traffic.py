# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The client's sample issuer on the traffic LP of a simulated run.

`SimIssuer` is the client's ``SampleIssuer`` (``load_generator/session.py``):
``issue(query)`` hands the query to the traffic LP, ``recv()`` gives back each
response in arrival order, as a ``StreamChunk`` at its first fragment and a
``QueryResult`` at its end, and ``shutdown()``. It replaces the client's HTTP
worker pool (``endpoint_client``) whole: no worker process, no ZMQ, no socket
of the client's.

`LpTransport` is the traffic LP. This process joins the run its run file
names as the ``traffic`` LP, as `compass.engines.atom.parity.traffic.Traffic`
does: every send is stamped at the clock's time (its record starts there, as
compass-harness's does), every stream event the authority releases is taken in
arrival order, and a turn's end is its ``[DONE]`` event's arrival. Channels as
compass-harness's traffic LP takes them (`channels`): one HTTP channel in
(frontend-P's first, under a chunked transfer each other one stamped alike),
and back the router's ``final`` or the one stream channel, a stream bypass's
own channels beside it. It never cancels: under a decode lead it promises no
cancel ever. A run file stating an encoding ingress, or compass-harness's
start, credit, send-order or connection-pool variables, is refused: they price
aiperf's own sending, which this client does not do.

A response's first fragment is its first data event whose delta holds
content, reasoning or a tool call, the rule of the client's
``OpenAISSEAccumulator``; under a stream bypass, an earlier event that carries
no clock message counts at its arrival. Its output is the server's: a
simulated server's tokens carry no model text, so the ``QueryResult`` records
one `MARK` per token the server's ``usage`` counts, the first fragment holding
one, and the aggregator's token counter (`records.MarkCounter`) counts the
marks. A request the server refuses, or a stream that breaks, ends the run: a
simulated server fails no turn the reference's would not.

A request is the turn's chat completion: the messages the client built (the
strategy's salted ones), the conversation's ``tools``, the preset's sampling,
``max_tokens`` the turn's output length (`dataset.OslPolicy`) with
``ignore_eos``, streamed with usage, and the query's routing headers.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import sys
import threading

from compass.core.carriers import sse_channel, sse_stamp, tracestate_with
from compass.core.clock_transport import connect
from compass.core.runtime import LPRuntime
from compass.engines.atom import run as compass_run
from compass.engines.atom.mlperf.export import Request
from compass.engines.atom.parity.traffic import DONE, WALL_S, post
from compass.pricing.step import ingress as compass_ingress

#: Behind a PD router that is no LP, the HTTP channel into frontend-P.
PREFILL_HTTP = "traffic->frontend-P:http"
#: compass-harness's variables that price aiperf's own sending.
REFUSED_ENV = (
    "COMPASS_HARNESS_AIPERF_START",
    "COMPASS_CLIENT_CREDIT_S",
    "COMPASS_HARNESS_SEND_ORDER",
    "COMPASS_HARNESS_CONN_POOL",
)
#: Simulated seconds between two progress lines on stderr.
PROGRESS_S = 30.0
#: Data events of a stream parsed for its first fragment before the rest are
#: read past unparsed (but for one with usage or a finish reason).
PARSED = 16
#: One token of a simulated output.
MARK = "#"
#: A data event that states a finish reason.
FINISHED = re.compile(r'"finish_reason":\s*"')


def channels(table):
    """``(http, also, cancel, stream, bypass)`` as compass-harness's traffic LP
    takes the channel table's channels from and into it."""
    outs = table.channels_from(compass_run.TRAFFIC)
    into = table.channels_into(compass_run.TRAFFIC)
    http, *also = sorted(
        (c.name for c in outs if not c.name.endswith(":cancel")),
        key=lambda name: name != PREFILL_HTTP,
    )
    cancel = next((c.name for c in outs if c.name.endswith(":cancel")), None)
    finals = [c.name for c in into if c.name.endswith(":final")]
    names = [c.name for c in into]
    if finals:
        (stream,) = finals
    else:
        (stream,) = [n for n in names if not n.endswith(":answer")]
    return http, tuple(also), cancel, stream, tuple(n for n in names if n != stream)


def fragment(chunk: dict) -> bool:
    """Whether a stream chunk's delta holds a first fragment."""
    for choice in chunk.get("choices") or ():
        delta = choice.get("delta") or {}
        if (
            delta.get("content")
            or delta.get("reasoning_content")
            or delta.get("reasoning")
            or delta.get("tool_calls")
        ):
            return True
    return False


class LpTransport:
    """The traffic LP against the simulated server at `port`: `send` stamps
    and posts a request, `idle` waits for the clock's next event and hands
    each released stream event to ``on_event(request, arrival, line, chunk)``
    in arrival order. The clock owner is the thread that builds it."""

    def __init__(self, run: dict, port: int) -> None:
        if (entry := compass_ingress.stated(run)) is not None:
            raise ValueError(
                f"the run file states an encoding ingress {entry}; the MLPerf "
                "client does not price its hop"
            )
        if set_ := [k for k in REFUSED_ENV if os.environ.get(k)]:
            raise ValueError(
                f"the MLPerf client does not price {', '.join(set_)}; unset them"
            )
        table = compass_run.channel_table(run)
        self.http, self.also, self.cancel, self.stream, bypass = channels(table)
        self.streams = (self.stream, *bypass)
        self.rt = LPRuntime(
            compass_run.TRAFFIC,
            table,
            connect(compass_run.TRAFFIC, run["clock_endpoint"]),
        )
        self.port = port
        self.on_event = None
        self.cv = threading.Condition()
        # (channel, seq) -> (request, arrival, line, chunk or None): read, not taken
        self.frames: dict[tuple[str, int], tuple] = {}
        self.errors: list[BaseException] = []
        # request id -> its first data event's arrival that carried no clock message
        self.unclocked: dict[int, float] = {}
        self.open = 0  # requests sent whose [DONE] is not taken
        self.said = 0.0
        self.progress = None  # () -> str, the progress line's counts

    @property
    def now(self) -> float:
        return self.rt.now

    def start(self) -> None:
        self.rt.start_run()
        if self.cancel is not None:
            self.rt.promise(self.cancel, math.inf)  # no cancel, ever

    def send(self, request: Request, body: dict, headers: dict) -> None:
        rt = self.rt
        arrival, seq = rt.stamp_send(self.http)
        for ch in self.also:
            if rt.stamp_send(ch, arrival) != (arrival, seq):
                raise RuntimeError(f"{ch} and {self.http} take every request together")
        request.issued = rt.now
        self.open += 1
        stamp = tracestate_with(None, arrival, seq)
        threading.Thread(
            target=self._read, args=(request, body, headers, stamp), daemon=True
        ).start()

    def idle(self, t: float, t_daemon: float = math.inf) -> None:
        """Wait for the clock's next event, no later than `t` or the daemon
        deadline `t_daemon`, and take what it released."""
        if self.rt.next_event(t, t_daemon) == math.inf:
            raise RuntimeError(f"the run ended with {self.open} MLPerf turns in flight")
        self._take()
        if self.progress is not None and self.rt.now >= self.said + PROGRESS_S:
            self.said = self.rt.now
            print(
                f"mlperf: {self.rt.now:.1f} s simulated: {self.progress()}, "
                f"{self.open} in flight",
                file=sys.stderr,
                flush=True,
            )

    def drain(self) -> None:
        """Take every event of the requests still open (those the client left
        in flight when it stopped), then every event to the run's end."""
        while self.open:
            self.idle(math.inf)
        while self.rt.next_event(math.inf) != math.inf:
            self._take()
        self.rt.close()

    def _take(self) -> None:
        """Take every released stream event, waiting for any not read yet, and
        hand each to `on_event` in arrival order."""
        rt = self.rt
        with self.cv, rt.lock:
            held = {e for e in self.frames if rt.is_released(*e)}
            due = held.union((ch, s) for ch in self.streams for s in rt.unread[ch])
        taken = []
        for event in sorted(due):
            with self.cv:
                if not self.cv.wait_for(
                    lambda e=event: e in self.frames or self.errors, WALL_S
                ):
                    raise RuntimeError(f"stream event {event} released and never read")
                if self.errors:
                    raise self.errors[0]
                taken.append((event, self.frames.pop(event)))
        for event, (request, arrival, line, chunk) in sorted(
            taken, key=lambda t: (t[1][1], t[0])
        ):
            with self.cv:
                unclocked = self.unclocked.get(request.id)
                if line == DONE:
                    self.open -= 1
                    self.unclocked.pop(request.id, None)
            self.on_event(request, arrival, line, chunk, unclocked)
        with rt.lock:
            for event, _ in taken:
                rt.count_done_locked(*event)

    # ---- each request's thread ----

    def _read(self, request: Request, body: dict, headers: dict, tracestate: str):
        try:
            headers = {"tracestate": tracestate, **headers}
            stamp, ch, parsed, text = None, self.stream, 0, False
            for line in post(self.port, body, headers):
                if (read := sse_stamp(line)) is not None:
                    stamp, ch = read, sse_channel(line) or self.stream
                    continue
                if not line.startswith("data:") or stamp is None:
                    continue
                arrival, seq = stamp
                stamp = None
                # Parse what the owner reads: the first chunks, until one
                # holds a fragment (at most `PARSED`), and any with usage or
                # a finish reason.
                chunk = None
                if line != DONE and (
                    (not text and parsed < PARSED)
                    or '"prompt_tokens"' in line
                    or FINISHED.search(line)
                ):
                    chunk = json.loads(line[5:])
                    parsed += 1
                    text = text or fragment(chunk)
                if seq is None:  # no clock message: only its arrival counts
                    with self.cv:
                        self.unclocked.setdefault(request.id, arrival)
                    continue
                with self.cv:
                    self.rt.check_arrival(ch, arrival, seq)
                    self.frames[ch, seq] = (request, arrival, line, chunk)
                    self.cv.notify_all()
        except BaseException as e:  # noqa: BLE001 - the clock owner raises it
            with self.cv:
                self.errors.append(
                    RuntimeError(f"turn {request.logical_id}#{request.index}: {e}")
                )
                self.cv.notify_all()


class SimIssuer:
    """The client's ``SampleIssuer`` on `transport` (an `LpTransport`, or a
    server model with its ``now``, ``send``, ``idle`` and ``on_event``).

    `body(request, query)` builds a request's JSON body. `turns` maps a source
    conversation and dataset turn to the turn's index among the
    conversation's client turns. `session_header` is the routing header that
    carries the conversation's logical id."""

    def __init__(self, transport, body, turns: dict, session_header: str) -> None:
        self.transport, self.body, self.turns = transport, body, turns
        self.session_header = session_header
        transport.on_event = self._event
        self.loop = None  # the `clock.ClockLoop` the session runs on
        self.queue: asyncio.Queue | None = None
        self.requests: list[Request] = []
        self.by_query: dict[str, Request] = {}

    def bind(self, loop) -> None:
        from inference_endpoint.core.types import (
            QueryResult,
            StreamChunk,
            TextModelOutput,
        )

        self.types = QueryResult, StreamChunk, TextModelOutput
        self.loop = loop
        self.queue = asyncio.Queue()

    # ---- the SampleIssuer protocol ----

    def issue(self, query) -> None:
        data = query.data
        source, turn = str(data["conversation_id"]), int(data["turn"])
        logical = query.headers[self.session_header]
        if logical == source:
            repeat = 1
        elif logical.startswith(f"{source}__repeat_"):
            repeat = int(logical[len(source) + len("__repeat_") :])
        else:
            raise ValueError(f"query {query.id} of {source} carries session {logical}")
        request = Request(
            len(self.requests),
            logical,
            source,
            repeat,
            self.turns[source, turn],
            turn,
            self.transport.now,
            False,
            query_id=query.id,
        )
        self.requests.append(request)
        self.by_query[query.id] = request
        self.transport.send(request, self.body(request, data), dict(query.headers))

    async def recv(self):
        self.loop.arrival = None
        arrival, item = await self.queue.get()
        self.loop.arrival = arrival
        return item

    def shutdown(self) -> None:
        """Nothing to close: the transport takes the turns still in flight
        after the session (`LpTransport.drain`)."""

    # ---- the clock owner: each released event ----

    def _event(
        self, request: Request, arrival: float, line: str, chunk, unclocked=None
    ) -> None:
        """One released stream event of `request`; `unclocked` is the arrival
        of its first data event that carried no clock message, if one came."""
        QueryResult, StreamChunk, TextModelOutput = self.types
        if line == DONE:
            if arrival != self.transport.now:
                raise RuntimeError(
                    f"turn {request.logical_id}#{request.index} ended at {arrival}, "
                    f"released at {self.transport.now}"
                )
            if request.osl is None:
                raise RuntimeError(
                    f"turn {request.logical_id}#{request.index} ended with no usage"
                )
            request.end = arrival
            metadata = {"final_chunk": True}
            if request.finish_reason:
                metadata["finish_reason"] = request.finish_reason
            output = TextModelOutput(output=(MARK, MARK * (request.osl - 1)))
            result = QueryResult(
                id=request.query_id, response_output=output, metadata=metadata
            )
            self.queue.put_nowait((arrival, result))
            return
        if chunk is None:
            return
        if request.response_id is None:
            request.response_id = chunk.get("id")
        if request.first is None and fragment(chunk):
            request.first = min(arrival, math.inf if unclocked is None else unclocked)
            first = StreamChunk(id=request.query_id, metadata={"first_chunk": True})
            self.queue.put_nowait((request.first, first))
        for choice in chunk.get("choices") or ():
            if choice.get("finish_reason"):
                request.finish_reason = choice["finish_reason"]
        usage = chunk.get("usage")
        if usage:
            request.isl = usage.get("prompt_tokens", request.isl)
            request.osl = usage.get("completion_tokens", request.osl)


def request_body(osl, model: str, sampling: dict):
    """``body(request, data)`` for `SimIssuer`: the query's messages and the
    conversation's tools, `sampling`, and `osl`'s length for the turn as
    ``max_tokens`` with ``ignore_eos``."""

    def body(request: Request, data: dict) -> dict:
        request.osl_target = osl.osl(request.source_id, request.repeat, request.turn)
        out = {
            "model": model,
            "messages": list(data["messages"]),
            "max_tokens": request.osl_target,
            "ignore_eos": True,
            "stream": True,
            "stream_options": {"include_usage": True},
            **sampling,
        }
        if data.get("tools"):
            out["tools"] = data["tools"]
        return out

    return body
