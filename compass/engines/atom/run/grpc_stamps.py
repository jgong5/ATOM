# SPDX-License-Identifier: MIT
"""A recorded real server's gRPC Session stamps, into ``steps/grpc.stamps``
(`GRPC_RECORD`).

Each line is ``<end ns> <thread> <kind> <start ns> <size> <end cpu ns> <start
cpu ns> [key=value ...]``: the first seven fields as `_stamp_intake` writes
them, on the monotonic clock and the stamping thread's CPU clock, then keys in
no fixed order, each value one word, ``-`` for none. Every kind but ``prep`` is
stamped on the gRPC server's loop thread. The kinds, with their size and keys:

- ``open``, ``close``: a Session call begun or ended, at one point; size 0.
  ``ses``, the call's ordinal in this process; ``win``, its seq-id window
  (``open``); ``in`` and ``out``, the messages it read and queued (``close``).
- ``recv``: a client message decoded (`frames.decode_client`); its serialized
  bytes. ``ses``; ``msg``, its index among the call's reads; ``type``,
  ``submit``, ``abort`` or ``bad``; ``n``, its requests or seq ids; ``tok`` and
  ``bad``, a submit's prompt tokens and the requests the codec refused;
  ``wait``, the monotonic ns the reader began awaiting it at; ``dser``, the CPU
  ns gRPC's deserializer spent on it.
- ``adm``: `_submit`'s first slice, the request's admission up to its
  `_preprocess` job's submit or its refusal; ``send``: each later slice, the
  engine's ``add_request`` among them; ``prep``: the `_preprocess` job, on its
  executor thread. Size the prompt's tokens. Each has ``eid``, the engine's seq
  id, and ``err``, the class of what it raised, when it raised. ``adm`` has
  ``ses``, ``msg``, ``seq`` (the client's seq id), ``rid`` (the router's
  request id, which the sequence then carries as its ``external_request_id``,
  as a recorded HTTP request's carries its response id), ``role`` (``P`` or
  ``D`` by its kv_transfer_params), ``xfer`` (their transfer id), ``dp`` (the
  DP rank it asked for) and ``chain`` (1: a prompt hash chain came); ``send``
  has ``slice``, from 1.
- ``rpc``: each slice of a unary call; size 0. ``m``, its method; ``slice``;
  ``err``.
- ``flush``: one `Session.flush`, a step's outputs for the Session built and
  queued; its StreamBatch entries. ``ses``; ``tok``, the entries' tokens;
  ``done`` and ``rej``, its Completions and Rejected items; ``msg`` and
  ``msgs``, the first message it queued and how many; ``post`` and ``thr``,
  when and from which thread the engine's output thread posted the outputs
  to the loop.
- ``done``: a Completions or Rejected item queued, at one point; size 0.
  ``ses``; ``msg``, the message carrying it; ``seq``; ``eid``; ``rid``;
  ``why``, its leave reason, or ``rej<code>``; ``kv``, 1 for one carrying
  kv_transfer_params, a prefill's relay; ``xfer``.
- ``write``: one message to the client, from its yield to gRPC to the
  call's resume; its serialized bytes. ``ses``; ``msg``, from 0, the Ready;
  ``type``, ``ready``, ``stream``, ``completions`` or ``rejected``; ``ser``,
  the CPU ns gRPC's serializer spent on it. It spans an await, so its CPU
  holds the loop's other work meanwhile.

A slice is a run of a coroutine between two of its suspensions (`_Sliced`), on
one thread, so its CPU is its own."""

import functools
import itertools
import os
import re
import threading
import time
from collections import deque
from pathlib import Path

from compass.cost.records import GRPC_RECORD
from compass.engines.atom import parity

#: A key's value when there is none.
NONE = "-"
_UNSAFE = re.compile(r"[\s=]")
#: The unary methods each stamped slice by slice (``rpc``).
UNARY = (
    "PrepareStructuredOutput",
    "GetServerInfo",
    "GetModelInfo",
    "HealthCheck",
    "Abort",
    "Generate",
)


def _word(value) -> str:
    """`value` as one ``key=value`` word: no space or ``=``; ``-`` for none."""
    if value is None:
        return NONE
    return _UNSAFE.sub("_", str(value)) or NONE


class Stamps:
    """Lines into `out`, a `_LineFile` or anything with ``write``."""

    def __init__(self, out) -> None:
        self.out = out

    def __call__(self, kind, start, size, cpu, end=None, end_cpu=None, **keys):
        """One line of `kind` from `start` (`cpu`) to now, or `end` (`end_cpu`)."""
        end = time.monotonic_ns() if end is None else end
        end_cpu = time.thread_time_ns() if end_cpu is None else end_cpu
        extras = "".join(f" {k}={_word(v)}" for k, v in keys.items())
        self.out.write(
            f"{end} {threading.get_ident()} {kind} {start} {size} {end_cpu} {cpu}{extras}\n"
        )

    def point(self, kind, **keys):
        """One line of `kind` at one point, now, of size 0."""
        at, cpu = time.monotonic_ns(), time.thread_time_ns()
        self(kind, at, 0, cpu, end=at, end_cpu=cpu, **keys)


class _Sliced:
    """Awaits `coro`, calling ``on_slice(index, start ns, start cpu ns, error)``
    as each run of it between two suspensions ends (index from 0), `error` the
    exception the last one raised, else None. Each value it yields, and each
    value or exception the awaiting task sends back, passes through as a plain
    ``await`` would pass it."""

    __slots__ = ("coro", "on_slice")

    def __init__(self, coro, on_slice) -> None:
        self.coro, self.on_slice = coro, on_slice

    def __await__(self):
        coro, index, sent, thrown = self.coro, 0, None, None
        while True:
            start, cpu = time.monotonic_ns(), time.thread_time_ns()
            try:
                yielded = coro.send(sent) if thrown is None else coro.throw(thrown)
            except StopIteration as stop:
                self.on_slice(index, start, cpu, None)
                return stop.value
            except BaseException as error:
                self.on_slice(index, start, cpu, error)
                raise
            self.on_slice(index, start, cpu, None)
            index += 1
            try:
                sent, thrown = (yield yielded), None
            except GeneratorExit:
                coro.close()
                raise
            except BaseException as error:  # noqa: BLE001 - handed to the coroutine
                sent, thrown = None, error


def _error(error) -> dict:
    return {} if error is None else {"err": type(error).__name__}


def _role(kv: dict | None) -> str:
    """``P`` for a prefill leg's kv_transfer_params, ``D`` for a decode leg's."""
    if not kv:
        return NONE
    if kv.get("do_remote_prefill"):
        return "D"
    if kv.get("do_remote_decode"):
        return "P"
    return NONE


def _transfer(kv) -> str | None:
    return kv.get("transfer_id") if isinstance(kv, dict) else None


def install(record, line_file) -> None:
    """Arm the stamps for a real server recording its steps into the directory
    `record`: once `start_grpc_server` runs while the step record's variable
    (`parity.ENV`) still names `record`, `stamp_grpc` patches the gRPC server,
    once, writing through ``line_file(record / GRPC_RECORD)``; under any other
    value the server starts as it is, and a server that serves no gRPC writes
    no file. Arming again replaces the last arming. Where the gRPC server does
    not import, as without ATOM's ``grpc`` extra, it serves nothing and nothing
    is armed."""
    try:
        from atom.entrypoints.grpc import server
    except ImportError:
        return
    start = server.start_grpc_server
    if getattr(start, "compass_stamps", False):
        start = start.__wrapped__
    record, armed = Path(record), []

    @functools.wraps(start)
    def start_grpc_server(api, args):
        named = os.environ.get(parity.ENV)
        if not armed and named and Path(named) == record:
            armed.append(record)
            stamp_grpc(Stamps(line_file(record / GRPC_RECORD)))
        return start(api, args)

    start_grpc_server.compass_stamps = True
    server.start_grpc_server = start_grpc_server


def stamp_grpc(stamp: Stamps) -> None:
    """Patch the gRPC server's modules and classes, for the rest of the
    process, to write `stamp`'s lines."""
    from atom.entrypoints.grpc import atom_grpc_pb2_grpc as pb_grpc
    from atom.entrypoints.grpc import frames, server
    from atom.entrypoints.grpc import session as session_module
    from atom.entrypoints.grpc.server import AtomEngineServicer
    from atom.entrypoints.grpc.session import Session, Sessions

    now, cpu_now = time.monotonic_ns, time.thread_time_ns
    ordinals = itertools.count()
    # The message a Session's reader just took from gRPC: `decode_client` runs
    # straight after, with no await between.
    reading: list = [None]
    # CPU ns gRPC's (de)serializer spent, by the id of the message it made or took.
    coded: dict[int, int] = {}
    # The encoder output last made, its kind and items, which `send` queues next.
    encoded: list = [None]
    # The counts of the flush under way, or None.
    flushing: list = [None]
    # The output thread's post the loop is delivering: (ns, thread).
    posting: list = [None]

    # ------------------------------------------------------------ sessions
    sessions_open = Sessions.open

    def open_session(self):
        got = sessions_open(self)
        if got is not None:
            got.compass_ses, got.compass_in, got.compass_out = next(ordinals), 0, 0
            got.compass_types = deque()
            self.compass_last = got  # for the Session call that opened it
            stamp.point("open", ses=got.compass_ses, win=got.window)
        return got

    Sessions.open = open_session
    session_close = Session.close

    def close_session(self):
        was_open = self.open
        session_close(self)
        if was_open and hasattr(self, "compass_ses"):
            counts = {"in": self.compass_in, "out": self.compass_out}
            stamp.point("close", ses=self.compass_ses, **counts)

    Session.close = close_session

    # ------------------------------------------------------------- reading
    class Reads:
        """The client's messages to `session`, each noted for `decode_client`."""

        def __init__(self, session, messages) -> None:
            self.session, self.messages = session, messages.__aiter__()

        def __aiter__(self):
            return self

        async def __anext__(self):
            waited = now()
            message = await self.messages.__anext__()
            ses = self.session
            reading[0] = (
                getattr(ses, "compass_ses", None),
                getattr(ses, "compass_in", None),
                waited,
                coded.pop(id(message), None),
                message.ByteSize(),
            )
            if hasattr(ses, "compass_in"):
                ses.compass_msg, ses.compass_in = ses.compass_in, ses.compass_in + 1
            return message

    servicer_read = AtomEngineServicer._read

    async def read_session(self, session, request_iterator):
        return await servicer_read(self, session, Reads(session, request_iterator))

    AtomEngineServicer._read = read_session
    decode = frames.decode_client

    def decode_client(message_frames):
        taken, reading[0] = reading[0], None
        if taken is None:  # not a Session reader's
            return decode(message_frames)
        ses, msg, waited, dser, nbytes = taken
        start, cpu = now(), cpu_now()
        keys = {"ses": ses, "msg": msg}
        try:
            kind, items = decode(message_frames)
        except Exception:
            stamp(
                "recv", start, nbytes, cpu, **keys, type="bad", wait=waited, dser=dser
            )
            raise
        keys |= {"type": kind, "n": len(items)}
        if kind == "submit":
            requests = [i for i in items if isinstance(i, frames.SubmitRequest)]
            keys["tok"] = sum(len(r.prompt_token_ids) for r in requests)
            keys["bad"] = len(items) - len(requests)
        stamp("recv", start, nbytes, cpu, **keys, wait=waited, dser=dser)
        return kind, items

    frames.decode_client = decode_client
    session_enter = Session.enter

    def enter_session(self, request, received):
        submission = session_enter(self, request, received)
        submission.compass_msg = getattr(self, "compass_msg", None)
        return submission

    Session.enter = enter_session

    # ----------------------------------------------------------- admission
    servicer_submit = AtomEngineServicer._submit

    async def submit_request(self, session, submission):
        request = submission.request
        tokens, eid = len(request.prompt_token_ids), submission.engine_id
        kv = request.kv_transfer_params
        admitted = {
            "ses": getattr(session, "compass_ses", None),
            "msg": getattr(submission, "compass_msg", None),
            "seq": request.seq_id,
            "eid": eid,
            "rid": request.request_id,
            "role": _role(kv),
            "xfer": _transfer(kv),
            "dp": request.data_parallel_rank,
            "chain": int(request.prompt_hash_chain is not None),
        }

        def sliced(index, start, cpu, error):
            if index:
                stamp("send", start, tokens, cpu, eid=eid, slice=index, **_error(error))
            else:
                stamp("adm", start, tokens, cpu, **admitted, **_error(error))

        return await _Sliced(servicer_submit(self, session, submission), sliced)

    AtomEngineServicer._submit = submit_request
    preprocess = server._preprocess

    def preprocess_job(io_processor, chain, prompt, *args, **kwargs):
        start, cpu = now(), cpu_now()
        error = None
        try:
            return preprocess(io_processor, chain, prompt, *args, **kwargs)
        except BaseException as raised:
            error = raised
            raise
        finally:
            eid = kwargs.get("seq_id")
            stamp("prep", start, len(prompt), cpu, eid=eid, **_error(error))

    server._preprocess = preprocess_job
    session_preprocessed = Session.preprocessed

    def preprocessed_request(self, submission, seq, read):
        # Over gRPC the router's request id is the response id a recorded HTTP
        # request's sequence carries (`parity.carry_response_ids`).
        rid = submission.request.request_id
        if getattr(seq, "external_request_id", None) is None and rid:
            seq.external_request_id = rid
        return session_preprocessed(self, submission, seq, read)

    Session.preprocessed = preprocessed_request
    session_refuse = Session.refuse

    def refuse_submission(self, submission, rejection):
        # `refuse` ends `submission` before it sends the Rejected item, whose
        # ``done`` line names it.
        self.compass_refused = submission
        try:
            return session_refuse(self, submission, rejection)
        finally:
            self.compass_refused = None

    Session.refuse = refuse_submission

    for name in UNARY:
        handler = getattr(AtomEngineServicer, name)
        setattr(AtomEngineServicer, name, _unary(handler, name, stamp))

    # ------------------------------------------------------------- outputs
    call_soon = server.call_soon_unless_closed

    def post(loop, callback, *args):
        posted, thread = now(), threading.get_ident()

        def delivered(*given):
            posting[0] = (posted, thread)
            try:
                return callback(*given)
            finally:
                posting[0] = None

        return call_soon(loop, delivered, *args)

    server.call_soon_unless_closed = post

    def encoder(name, kind, count):
        encode = getattr(frames, name)

        def encoded_items(items, *args, **kwargs):
            message = encode(items, *args, **kwargs)
            encoded[0] = (message, kind, items)
            if flushing[0] is not None:
                count(flushing[0], items)
            return message

        setattr(frames, name, encoded_items)

    def stream_counts(counts, entries):
        counts["size"] += len(entries)
        counts["tok"] += sum(len(o.output_tokens) for _, o in entries)

    def item_counts(key):
        return lambda counts, items: counts.__setitem__(key, counts[key] + len(items))

    encoder("encode_stream", "stream", stream_counts)
    encoder("encode_completions", "completions", item_counts("done"))
    encoder("encode_rejected", "rejected", item_counts("rej"))
    session_send = Session.send

    def send_message(self, message):
        queued = self.open and self.outbox.qsize() < session_module.OUTBOX
        made, encoded[0] = encoded[0], None
        session_send(self, message)
        if not (queued and hasattr(self, "compass_out")):
            return
        self.compass_out += 1
        msg, kind, items = self.compass_out, NONE, ()
        if made is not None and made[0] is message:
            kind, items = made[1], made[2]
        self.compass_types.append(kind)
        if (counts := flushing[0]) is not None:
            counts["msg"] = msg if counts["msg"] is None else counts["msg"]
            counts["msgs"] += 1
        if kind in ("completions", "rejected"):
            _items_done(stamp, self, msg, kind, items)

    Session.send = send_message
    session_flush = Session.flush

    def flush_session(self):
        start, cpu = now(), cpu_now()
        counts = {"size": 0, "tok": 0, "done": 0, "rej": 0, "msg": None, "msgs": 0}
        flushing[0] = counts
        try:
            return session_flush(self)
        finally:
            flushing[0] = None
            posted, thread = posting[0] or (None, None)
            size, ses = counts.pop("size"), getattr(self, "compass_ses", None)
            stamp("flush", start, size, cpu, ses=ses, **counts, post=posted, thr=thread)

    Session.flush = flush_session

    # ------------------------------------------------------------- writing
    servicer_session = AtomEngineServicer.Session

    async def session_call(self, request_iterator, context):
        before = getattr(self.sessions, "compass_last", None)
        messages = servicer_session(self, request_iterator, context)
        ses, sent = None, 0
        try:
            async for message in messages:
                if sent == 0:  # the Ready: its call has opened its Session
                    opened = getattr(self.sessions, "compass_last", None)
                    ses = opened if opened is not before else None
                kind = "ready" if sent == 0 else NONE
                if sent and ses is not None and ses.compass_types:
                    kind = ses.compass_types.popleft()
                start, cpu = now(), cpu_now()
                yield message
                stamp(
                    "write",
                    start,
                    message.ByteSize(),
                    cpu,
                    ses=getattr(ses, "compass_ses", None),
                    msg=sent,
                    type=kind,
                    ser=coded.pop(id(message), None),
                )
                sent += 1
        finally:
            await messages.aclose()

    AtomEngineServicer.Session = session_call

    # ---------------------------------------------------- (de)serializing
    add = pb_grpc.add_AtomEngineServicer_to_server

    def add_servicer(servicer, grpc_server):
        taken = []

        class Taking:
            """Takes the handlers `add` registers, to register them timed."""

            def add_generic_rpc_handlers(self, handlers) -> None:
                pass

            def add_registered_method_handlers(self, service, handlers) -> None:
                taken.append((service, dict(handlers)))

        add(servicer, Taking())
        if len(taken) != 1 or "Session" not in taken[0][1]:
            return add(servicer, grpc_server)
        service, handlers = taken[0]
        handler = handlers["Session"]
        handlers["Session"] = handler._replace(
            request_deserializer=_coding(handler.request_deserializer, coded, out=True),
            response_serializer=_coding(handler.response_serializer, coded, out=False),
        )
        import grpc

        generic = grpc.method_handlers_generic_handler(service, handlers)
        grpc_server.add_generic_rpc_handlers((generic,))
        grpc_server.add_registered_method_handlers(service, handlers)

    pb_grpc.add_AtomEngineServicer_to_server = add_servicer


def _coding(code, coded: dict, out: bool):
    """`code`, a gRPC (de)serializer, noting in `coded` the CPU ns each call
    spent, by the id of the message it made (`out`) or took."""

    def timed(value):
        cpu = time.thread_time_ns()
        got = code(value)
        coded[id(got if out else value)] = time.thread_time_ns() - cpu
        return got

    return timed


def _items_done(stamp: Stamps, session, msg: int, kind: str, items) -> None:
    """A ``done`` line for each Completions or Rejected item of message `msg`."""
    refused = getattr(session, "compass_refused", None)
    for item in items:
        submission = session.live.get(item.seq_id)
        if (
            submission is None
            and refused is not None
            and refused.client_id == item.seq_id
        ):
            submission = refused
        eid = None if submission is None else submission.engine_id
        if kind == "completions":
            kv = item.kv_transfer_params_output
            rid, why = item.external_request_id, item.leave_reason
        else:
            kv, why = None, f"rej{item.code}"
            rid = None if submission is None else submission.request.request_id
        keys = {"ses": session.compass_ses, "msg": msg, "seq": item.seq_id}
        keys |= {"eid": eid, "rid": rid, "why": why, "kv": int(kv is not None)}
        stamp.point("done", **keys, xfer=_transfer(kv))


def _unary(handler, name: str, stamp: Stamps):
    """`handler`, a unary method's, stamping an ``rpc`` line per slice."""

    @functools.wraps(handler)
    async def timed(self, request, context):
        def sliced(index, start, cpu, error):
            stamp("rpc", start, 0, cpu, m=name, slice=index, **_error(error))

        return await _Sliced(handler(self, request, context), sliced)

    return timed
