# SPDX-License-Identifier: MIT
"""aiperf's ``http`` transport, timed on the Compass clock instead of the wall clock.

Runs in each aiperf worker. The traffic LP in ``timing_manager`` stamps every
request it sends with an ``(arrival, seq)`` on the HTTP channel and publishes it
on the adapter's stamp socket, keyed by credit; the stamp and the credit reach
the worker in either order. The request carries its stamp in ``tracestate``,
with its intake jitter when the traffic LP drew one (a seeded run), and its
new-connection mark when the traffic LP's connection pool gave it one.
Each SSE event ATOM streams back carries its own stamp in a comment line; the
transport reports each one to the traffic LP as it arrives, ``[DONE]`` marked
final and with the channel a stamp names when it names one (a stream bypass),
as it reports a response that is not streamed, a refusal, by the stamp in its
``compass`` header, marked final; and it rewrites the record's times from the stamps, so aiperf's TTFT, ITL
and latency read simulated time measured from the send: the request's arrival,
or behind an encoding ingress the start its stamp names, its arrival at the
ingress. When the run file states an ingress (`compass.pricing.step.ingress`), the
worker first reports the size of the body it is about to send, which the
traffic LP prices the ingress's hop on before it stamps the request; under
``COMPASS_HARNESS_AIPERF_START`` it does so for the traffic LP's start model.

When the traffic LP closes a request aiperf is cancelling, it publishes a
stamp for the cancel; the worker that sent the request POSTs it to the
request's URL, or on the request's path to the URL the stamp names, with the
request's own seq in its body and, under a decode lead, the channel it was
stamped on in its ``tracestate`` entry (`compass.core.carriers`), reports it
written, and reads the frontend's answer before it stops.

A request whose send fails with no answer, its cancel not sent by this worker,
may never have reached its receiver, which then waits on the clock for it for
ever, as atomesh's router did for connections its full listen backlog reset;
nor is its stream read if it did. So may a cancel answered with no byte. The
traffic LP cannot say so, its thread blocked in a clock call that waits on that
receiver, so the worker tells the Clock Authority at the run file's
``clock_endpoint`` (`clock_transport.lost`), which ends the run naming the
send's channel, its seq and the error.

The two sockets live under the path prefix in ``COMPASS_HARNESS_IPC``.
"""

import asyncio
import os
from urllib.parse import urlsplit

import orjson
import zmq
import zmq.asyncio
from aiperf.common.hooks import on_init, on_stop
from aiperf.common.models import ErrorDetails
from aiperf.transports.aiohttp_transport import AioHttpTransport

from compass.core import clock_transport, runfile
from compass.core.carriers import (
    answer_stamp,
    cancel_body,
    sse_channel,
    sse_stamp,
    tracestate_with,
)
from compass.core.clock.channels import TRAFFIC
from compass.pricing.step import ingress
from compass_harness import ADDRESS_ENV, aiperf_start
from compass_harness.timesource import sim_ns as _ns


def addresses(prefix: str) -> tuple[str, str]:
    """The stamp (traffic LP to workers) and report (workers to traffic LP) addresses."""
    return f"ipc://{prefix}.stamps", f"ipc://{prefix}.reports"


def credit_key(phase, phase_index, num) -> tuple:
    """A credit's key: credit numbers restart in each phase."""
    return str(phase), phase_index, num


class CompassTransport(AioHttpTransport):
    """``AioHttpTransport`` whose record times are the stamps ATOM's Compass clock wrote."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._stamps: dict[tuple, asyncio.Future] = {}
        # key -> (arrival, seq, its intake jitter or None, its record's start,
        # whether it goes on a new connection)
        self._sending: dict[tuple, tuple] = {}
        self._sent: dict[tuple, tuple[str, int]] = {}  # key -> (url, seq)
        self._cancelled: set[tuple] = set()  # each key whose cancel it sends
        self._cancels: list[asyncio.Task] = []

    @on_init
    async def _connect_traffic_lp(self) -> None:
        if not self.model_endpoint.endpoint.streaming:
            raise ValueError(
                "Compass times a request by its stream's stamps: pass --streaming."
            )
        prefix = os.environ.get(ADDRESS_ENV)
        if not prefix:
            raise RuntimeError(
                f"{ADDRESS_ENV} is not set: the worker cannot reach the traffic LP."
            )
        stamps, reports = addresses(prefix)
        ctx = zmq.asyncio.Context.instance()
        self._sub = ctx.socket(zmq.SUB)
        self._sub.connect(stamps)
        self._sub.subscribe(b"")
        self._push = ctx.socket(zmq.PUSH)
        self._push.connect(reports)
        # Behind an encoding ingress, or under the start model
        # (COMPASS_HARNESS_AIPERF_START), each request's body size goes ahead of it.
        self._sizes = ingress.stated_here() is not None or aiperf_start.enabled()
        self._reader = asyncio.create_task(self._read_stamps())

    @on_stop
    async def _close_traffic_lp(self) -> None:
        await asyncio.gather(*self._cancels)
        self._reader.cancel()
        self._sub.close(linger=0)
        self._push.close(linger=0)

    async def _read_stamps(self) -> None:
        # ponytail: every worker keeps every stamp, its own and the others'; drop
        # a phase's stamps at its end if memory matters.
        while True:
            key, arrival, seq, *more = await self._sub.recv_pyobj()
            if more[:1] == ["cancel"]:
                if key in self._sent:
                    self._cancelled.add(key)
                    self._cancels.append(
                        asyncio.create_task(self._cancel(key, arrival, seq, *more[1:]))
                    )
            # A request that timed out waiting cancelled its future. A seeded
            # one's stamp goes on "jitter", <bytes>, one behind an ingress
            # "start", <its arrival there>, and one the traffic LP's connection
            # pool sends on a new connection "new", True.
            elif not (fut := self._stamp(key)).done():
                named = dict(zip(more[::2], more[1::2]))
                start = named.get("start", arrival)
                new = bool(named.get("new"))
                fut.set_result((arrival, seq, named.get("jitter"), start, new))

    async def _cancel(
        self, key: tuple, arrival: float, seq: int, to=None, channel=None
    ) -> None:
        """Write `key`'s stamped cancel, to its request's URL or on that URL's
        path to `to`, its stamp naming `channel` when given, report it, and
        read the answer. A cancel answered with no byte, its connection reset or
        closed, is lost: the clock is told, and it is reported written all the
        same, so the traffic LP's cancel goes on to the clock's refusal."""
        url, cancelled = self._sent[key]
        u, body = urlsplit(url), cancel_body(cancelled)
        at = urlsplit(to or url)
        written, answer, why = False, b"", "the connection closed with no answer"
        try:
            reader, writer = await asyncio.open_connection(at.hostname, at.port or 80)
            writer.write(
                f"POST {u.path} HTTP/1.1\r\nHost: {at.netloc}\r\n"
                f"tracestate: {tracestate_with(None, arrival, seq, channel=channel)}\r\n"
                f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n"
                "Connection: close\r\n\r\n".encode() + body
            )
            await writer.drain()
            await self._push.send_pyobj((key,))
            written = True
            # Closing first would let the frontend read a hang-up instead of the body.
            timeout = self.model_endpoint.endpoint.timeout
            answer = await asyncio.wait_for(reader.read(), timeout)
            writer.close()
        except TimeoutError:  # aiperf's own bound on the answer, which ends no run
            raise
        except OSError as error:  # a reset or refused connection, a broken pipe
            why = repr(error)
        if not answer:
            await self._lost(key, seq, why, channel)
            if not written:
                await self._push.send_pyobj((key,))

    async def _lost(self, key: tuple, seq: int, why: str, channel=None) -> None:
        """Tell the run's clock that send `seq` of credit `key`, on `channel`
        (by default the request's), failed with no response, `why`: the run
        ends on it. With no run file, no clock."""
        run = runfile.spec()
        if run is None:
            return
        endpoint = run["clock_endpoint"]
        try:
            ended = await asyncio.to_thread(
                clock_transport.lost, endpoint, TRAFFIC, seq, why, channel
            )
        except (OSError, KeyError, ValueError) as refused:
            ended = f"the clock at {endpoint} took no notice of it: {refused!r}"
        self.error(f"credit {key}: send {seq} failed with no response; {ended}")

    def _stamp(self, key: tuple) -> asyncio.Future:
        if key not in self._stamps:
            self._stamps[key] = asyncio.get_running_loop().create_future()
        return self._stamps[key]

    def build_headers(self, request_info) -> dict[str, str]:
        headers = super().build_headers(request_info)
        arrival, seq, jitter, _, new = self._sending[self._key(request_info)]
        old = [k for k in headers if k.lower() == "tracestate"]
        headers["tracestate"] = tracestate_with(
            ",".join(headers.pop(k) for k in old) or None, arrival, seq, jitter, new
        )
        return headers

    @staticmethod
    def _key(request_info) -> tuple:
        return credit_key(
            request_info.credit_phase, request_info.phase_index, request_info.credit_num
        )

    async def send_request(
        self, request_info, payload, *, first_token_callback=None, **callbacks
    ):
        key = self._key(request_info)
        if self._sizes:
            # The body aiperf's own send writes (AioHttpTransport.send_request).
            body = payload if isinstance(payload, bytes) else orjson.dumps(payload)
            await self._push.send_pyobj((key, len(body)))
        try:
            _, seq, _, sent, _ = self._sending[key] = await asyncio.wait_for(
                self._stamp(key), self.model_endpoint.endpoint.timeout
            )
        except TimeoutError:
            raise RuntimeError(
                f"credit {key}: no send stamp from the traffic LP"
            ) from None
        self._sent[key] = (self.get_url(request_info), seq)
        stamped, done = [], False
        first_token = first_token_callback

        async def on_event(_wall_ttft_ns, message) -> bool:
            # aiperf calls this for each SSE event until it returns True.
            nonlocal done, first_token
            comment = next(
                (
                    f": {p.value}"
                    for p in message.packets
                    if p.name == "comment" and p.value.startswith("compass ")
                ),
                None,
            )
            stamp = None if comment is None else sse_stamp(comment)
            if stamp is None:
                raise ValueError(
                    f"request {request_info.x_request_id} (credit {key}): SSE event "
                    f"{len(stamped)} carries no compass stamp"
                )
            arrival, seq = stamp
            done = any(
                p.name == "data" and p.value == "[DONE]" for p in message.packets
            )
            if seq is not None:  # a clock message: the traffic LP waits on it
                ch = sse_channel(comment)
                report = (key, seq, arrival, done) + (() if ch is None else (ch,))
                await self._push.send_pyobj(report)
            elif done:
                raise ValueError(
                    f"request {request_info.x_request_id} (credit {key}): its "
                    "[DONE] event is no clock message"
                )
            message.perf_ns = _ns(arrival)
            stamped.append(message)
            if first_token is not None and await first_token(
                message.perf_ns - _ns(sent), message
            ):
                first_token = None
            return False

        try:
            record = await super().send_request(
                request_info, payload, first_token_callback=on_event, **callbacks
            )
        finally:
            del self._sending[key], self._stamps[key]
        # A response that is not streamed, a refusal, ends in its header stamp.
        answer = answer_stamp(getattr(record.trace_data, "response_headers", None))
        # No answer, and no cancel of its own to hang it up: lost.
        lost = record.error is not None and answer is None and record.status is None
        if lost and key not in self._cancelled:
            await self._lost(key, seq, record.error.message)
        if answer is not None:
            await self._push.send_pyobj((key, answer[1], answer[0], True, answer[2]))
        if record.error is None and not done and answer is None:
            record.error = ErrorDetails(
                type="CompassStampError",
                message=f"request {request_info.x_request_id} (credit {key}): the "
                "stream ended without a stamped [DONE] event",
            )
        # Every time aiperf derives a latency or the run's duration from is a stamp;
        # the readings with none (response headers, the body's end, credit issue
        # and drop) are dropped.
        record.responses = stamped
        record.timestamp_ns = record.start_perf_ns = _ns(sent)
        record.end_perf_ns = (
            _ns(answer[0])
            if answer is not None
            else stamped[-1].perf_ns if stamped else record.start_perf_ns
        )
        record.recv_start_perf_ns = record.response_body_eof_perf_ns = None
        request_info.drop_perf_ns = request_info.credit_issued_ns = None
        # aiperf's http_req_* metrics would time the real localhost socket.
        record.trace_data = None
        return record
