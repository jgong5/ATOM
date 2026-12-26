# SPDX-License-Identifier: MIT
"""The Clock Authority's serve side, and the in-process carrier to it.

`serve` makes one serve side per endpoint. Each request is served on the
thread that brings it, the requester's own in-process or a socket carrier's
reader, under one lock, so requests reach `ClockAuthority.on_request` one at a
time, in the order they take the lock. An address is an LP, or
``(lp, member)`` for a member of an LP declared with members; each member binds
its own connection. Each reply that call returns goes to its address's own
reply slot, whether or not it is waiting on it, from the thread that served
the request: no other thread carries a request in or a reply out. A grant only
ever goes to an LP waiting in TAR or NER; the finish at the end of a run comes
when every LP waits, and answers each one's request with ``+inf``. A requester
whose reply is held gets nothing until a later request makes it due, and
nothing times it out. A bind is answered with what the LP starts from
(`ClockAuthority.on_bind`).

The end of a client run before the last answers the client with ``+inf``: it
has resigned, so its address is unbound, its connection may end without ending
the run, and the next client binds the same LP.

A `KeyError` or `ValueError` from the authority refuses the request: the
requester's `recv` raises it as the same type, and the server goes on serving.
A ``REPORT`` or a ``PROMISE`` waits for no reply, so its refusal ends the run
as below.
A `ClockAbort`, such as `BackdatedEvent`, ends the run: its refusal goes to
every bound address's slot, waiting or not, and answers every later request.
Any other exception from the authority, or while framing a reply, ends the run
the same way, as a `ClockAbort` that names it; its table is empty when the LP
table cannot be read or framed. So does the end of a bound socket connection,
as a `ClockAbort` naming its address: no finish can come without it. A resigned
client's connection is no longer bound, and its end ends nothing.

A send that failed with no response may never reach its receiver, which would
then wait for it for ever: its sender says so in a notice (`wire.LOST`), the
only frame of a connection bound to no LP (`_Server.lost`). It ends the run the
same way, as a `ClockAbort` naming the send's channel (by default its sender's
``http`` channels), its seq and the failure, and is answered with that refusal,
or with the one an earlier end sent. A notice after the finish ends nothing and
is refused as a `ValueError`; one naming no participant, or a channel not out of
it, as a `KeyError`.

Frames and closes reach the serve side as bytes: a carrier hands it encoded
frames and it decodes them, so the in-process carrier here moves the same bytes
a socket would; a socket's end reaches it as a ``None`` request. The one
exception is the serving process's own LP (`connect_here`): its requests and
grants cross as the message tuples their binary frames decode to
(`_HereConnection`), a frame's encoding and decoding being most of an
in-process call's own cost (jgong5/ATOM#5151). An address
bound with a binary frame (`wire.pack`), as every connection here binds, gets
its grants in them; atomesh's router binds with JSON and gets JSON. An LP waits
for its reply on its own slot and under no lock shared with another connection,
so one parked LP holds up no other.

Once every LP has sent a request, a wait of `diag_s` wall seconds with none
arriving is a stall the authority cannot see: a watch thread logs the LP table
once, counts it in the authority's `diagnostics` and keeps waiting. It logs
again only after a request arrives and a new stall begins, never after the run
has ended. It looks every quarter of `diag_s`, so a stall is logged between
`diag_s` and a quarter more after the last request.
"""

import logging
import math
import os
import queue
import threading

from compass.core.clock import ClockAbort, LpId, Released, lp_table_dump
from compass.core.clock.channels import kind_of
from compass.core.runtime import DIAG_S

from .wire import (
    _GRANT_EXTRAS,
    BIND,
    GRANT,
    LOST,
    PROMISE,
    REFUSALS,
    REFUSED,
    REPORT,
    REQUESTS,
    MalformedMessage,
    decode,
    encode,
    pack,
)

logger = logging.getLogger("compass")

IN_PROCESS_SCHEME = "inproc"
DEFAULT_ENDPOINT = f"{IN_PROCESS_SCHEME}:clock"

#: How many times a `diag_s` the watch thread looks for a request served.
_LOOKS = 4

#: The authorities served in this process, by endpoint.
_SERVED: dict[str, "_Server"] = {}


class _Server:
    """The serve side of one endpoint. It takes in frames, the serving
    process's own LP's messages unframed, and closes."""

    def __init__(self, authority, endpoint: str, diag_s: float = DIAG_S) -> None:
        self.endpoint = endpoint
        self._authority = authority
        self._diag_s = diag_s
        self._lps = [row.lp for row in authority.lp_table()]
        self._slots = {}
        # address -> how its grants are framed, as it bound; the serving
        # process's own LP's are copied unframed (`_here_grant`)
        self._framing = {}
        # Reentrant: a socket carrier binds and sends the bind's reply under it.
        self._lock = authority.serving = threading.RLock()
        self._ended = None  # the refusal frame that ended the run, once one has
        self._unasked = set(self._lps)  # LPs yet to send a request
        self._quiet = True  # no stall diagnostic is due
        self._served = 0  # requests and closes served, for the watch
        self._closed_at = threading.Event()
        self._watch = threading.Thread(
            target=self._watching, name=f"clock {endpoint}", daemon=True
        )
        self._watch.start()

    def bind(self, frame: bytes, slot=None) -> tuple:
        """Bind a connection to the LP, or LP and member, its first frame names:
        that addressee, its reply slot and what it starts from. A member's name
        is checked by the authority at its first request. The slot is `slot`,
        anything with a `put` of a frame, or a new queue the LP takes its
        replies from."""
        kind, *rest = decode(frame)
        if kind != BIND:
            raise MalformedMessage(
                f"the first frame on a connection binds it to an LP, got {kind}"
            )
        lp, *member = rest
        address = (lp, *member) if member else lp
        slot = queue.Queue() if slot is None else slot
        with self._lock:
            # A non-participant is refused before its slot is registered.
            if lp not in self._lps or self._slots.setdefault(address, slot) is not slot:
                state, why = "not a participant", ""
                if lp in self._lps:
                    state = "already bound"
                    why = (
                        "two servers claim one deployment's LP; under xPyD each "
                        "names its own compass_instance, below the run file's "
                        "prefill_instances or decode_instances; "
                    )
                raise KeyError(
                    f"{' member '.join(map(str, rest))} is {state} at "
                    f"{self.endpoint}; {why}participants: "
                    + ", ".join(map(str, self._lps))
                )
            self._framing[address] = encode if frame[:1] == b"{" else pack
            return address, slot, self._authority.on_bind(lp)

    def lost(self, frame: bytes) -> bytes | None:
        """The answer to `frame`, a connection's first, when it is a notice of a
        lost request (`wire.LOST`): the refusal that ends the run on it, or that
        ended it before; None for any other frame."""
        kind, *notice = decode(frame)
        if kind != LOST:
            return None
        lp, seq, why, *channel = notice
        with self._lock:
            if lp not in self._lps:
                refused = KeyError(f"{lp} is not a participant at {self.endpoint}")
                return encode(_refusal(refused))
            outs = [c.name for c in self._authority.channels.channels_from(lp)]
            sent = channel or [ch for ch in outs if kind_of(ch) == "http"]
            if not set(sent) <= set(outs):
                refused = KeyError(f"{channel[0]} is no channel out of {lp}")
                return encode(_refusal(refused))
            if self._ended is None and self._authority.final_clocks is not None:
                refused = ValueError(
                    f"the run has finished: {lp}'s send {seq} ends nothing"
                )
                return encode(_refusal(refused))
            if self._ended is None:
                self._ended = self._ending(
                    f"{' and '.join(sent)} seq {seq} cannot arrive: {lp}'s send of "
                    f"it failed with no response: {why}"
                )
                for slot in self._slots.values():
                    slot.put(self._ended)
                self._authority.refusal = self._ended
            return self._ended

    def submit(self, address, frame: bytes) -> None:
        """Serve one request frame from the connection bound to `address`."""
        self._serve(address, self._request(address, decode(frame)), None)

    def _submit_here(self, address, message: tuple) -> None:
        """Serve one request of the serving process's own LP, bound to
        `address` by `_HereConnection`: the message tuple a frame of it
        decodes to (`_here_request`), not the frame."""
        self._serve(address, _here_request(*self._request(address, message)), None)

    def _request(self, address, message: tuple) -> tuple:
        """`message`, sent by `address`; refused unless it is a request."""
        if message[0] not in REQUESTS:
            raise MalformedMessage(
                f"{address} sent {message[0]}; a bound connection sends only "
                + ", ".join(REQUESTS)
            )
        return message

    def _closed(self, address, slot) -> None:
        """The connection bound to `address`, replying through `slot`, closed."""
        self._serve(address, None, slot)

    def close(self) -> None:
        """Stop serving and give up the endpoint."""
        if _SERVED.get(self.endpoint) is self:
            del _SERVED[self.endpoint]
        self._closed_at.set()
        self._watch.join()

    def _serve(self, address, request, slot) -> None:
        """Serve one request, or the close of the connection replying through
        `slot` when `request` is None, and put each reply in its slot."""
        lp, member = address if isinstance(address, tuple) else (address, None)
        with self._lock:
            if self._closed_at.is_set():
                return  # nothing is served once the endpoint is closed
            self._served += 1
            self._unasked.discard(lp)
            self._quiet = bool(self._unasked)
            replies, resigned = [(address, self._ended)], []
            if request is None:
                replies = []
                if self._ended is None and self._slots.get(address) is slot:
                    name = f"{lp} member {member}" if member else f"{lp}"
                    self._ended = self._ending(
                        f"{name} closed its connection, so the run ends here"
                    )
                    replies = [(i, self._ended) for i in list(self._slots)]
            elif self._ended is None:
                kind, t, log, t_daemon, *steps_ahead_rounds = request
                try:
                    try:
                        grants = self._authority.on_request(
                            lp, kind, t, log, t_daemon, member, *steps_ahead_rounds
                        )
                    except (KeyError, ValueError) as refused:
                        if kind in (REPORT, PROMISE):
                            raise  # its sender reads no refusal
                        replies = [(address, encode(_refusal(refused)))]
                    else:
                        # Outside the refusing branch: a grant that cannot be
                        # framed ends the run, and no other grant goes out.
                        replies = [
                            (i, self._framing.get(i, encode)((GRANT, *reply)))
                            for i, *reply in grants
                        ]
                        # A client run ended: its client, granted +inf, resigned.
                        for reply in grants:  # a loop, not a generator (#5151)
                            if len(reply) > 3:
                                resigned = [i for i, g, *_ in grants if g == math.inf]
                                break
                except Exception as fault:  # noqa: BLE001 - ends the run, named
                    self._ended = self._ending(fault)
                    replies = [(i, self._ended) for i in list(self._slots)]
            for i, frame in replies:
                self._slots[i].put(frame)
            for i in resigned:
                del self._slots[i]
            if self._ended is not None:  # once every LP has its refusal
                self._authority.refusal = self._ended

    def _watching(self) -> None:
        """Log a stall once no request has been served for `diag_s`."""
        idle = 0  # looks in a row that saw no request served
        seen = self._served
        while not self._closed_at.wait(self._diag_s / _LOOKS):
            with self._lock:
                idle = idle + 1 if self._served == seen else 0
                seen = self._served
                if idle < _LOOKS:
                    continue
                if (
                    not self._quiet
                    and self._ended is None
                    and self._authority.final_clocks is None
                ):
                    self._stalled()
                self._quiet = True

    def _stalled(self) -> None:
        """Log the LP table for a stall, once; reading it never ends the run."""
        self._authority.diagnostics += 1
        try:
            table = lp_table_dump(self._authority)
        except Exception as unread:  # noqa: BLE001 - a diagnostic never aborts
            table = f"no LP table: {unread!r}"
        logger.warning(
            "the clock authority at %s has had no request for %s wall seconds; "
            "still waiting. The LP table:\n%s",
            self.endpoint,
            self._diag_s,
            table,
        )

    def _ending(self, fault: Exception | str) -> bytes:
        """The refusal frame that ends the run on `fault`, an exception or a
        reason. Anything but a `ClockAbort` travels as one naming it, with the
        LP table, or with an empty table naming why the table could not be read
        or framed."""
        if isinstance(fault, ClockAbort):
            return encode(_refusal(fault))
        reason = (
            fault if isinstance(fault, str) else f"the clock authority raised {fault!r}"
        )
        try:
            return encode(_refusal(ClockAbort(reason, self._authority.lp_table())))
        except Exception as unread:  # noqa: BLE001 - the run still ends, named
            return encode(
                _refusal(ClockAbort(f"{reason}; no LP table: {unread!r}", ()))
            )


def _refusal(refused: Exception) -> tuple:
    error = next(name for name, cls in REFUSALS.items() if isinstance(refused, cls))
    if isinstance(refused, ClockAbort):
        return REFUSED, error, refused.reason, refused.table
    return REFUSED, error, " ".join(map(str, refused.args)), None


def _reply(frame: bytes) -> tuple:
    """The message `frame` carries; a refusal raises as its own type."""
    kind, *rest = decode(frame)
    if kind == REFUSED:
        error, reason, table = rest
        cls = REFUSALS[error]
        raise cls(reason, table) if issubclass(cls, ClockAbort) else cls(reason)
    return kind, *rest


class _Connection:
    """One LP's or member's connection: ``send((kind, t, log, t_daemon))``,
    ``recv() -> (G, released)``, ``close()``."""

    def __init__(self, server: _Server, lp: LpId, member: str | None = None) -> None:
        self._server = server
        # `joined`: the clock and next sequence numbers the LP starts from;
        # `member`: the member of `lp` it is bound as, or None.
        self._lp, self._slot, self.joined = server.bind(pack((BIND, lp, member)))
        self.member = member

    def send(self, request: tuple) -> None:
        self._server.submit(self._lp, pack(request))

    def recv(self) -> tuple:
        """Block until this LP's reply exists, ``(G, released)`` with the client
        run's index appended when it marks one's end; a refusal raises."""
        _, *reply = _reply(self._slot.get())
        return tuple(reply)

    def close(self) -> None:
        """Nothing to release: the reply slot is the LP's, not the connection's."""


class _ReadableSlot:
    """A reply slot an LP can also wait on with `select`: each reply, a frame
    or a grant `_here_grant` copied, makes its pipe readable by one byte, which
    `get` takes with the reply."""

    def __init__(self) -> None:
        self._replies = queue.SimpleQueue()
        self._read, self._write = os.pipe()

    def put(self, frame: bytes | tuple) -> None:
        self._replies.put(frame)
        os.write(self._write, b"\0")

    def get(self) -> bytes | tuple:
        os.read(self._read, 1)
        return self._replies.get_nowait()

    def fileno(self) -> int:
        return self._read


class _HereConnection(_Connection):
    """A connection from the process that serves the endpoint, whatever its
    scheme: no socket, and `fileno` is readable while a reply waits, as a
    socket's is.

    Its requests and grants cross as the message tuples their binary frames
    decode to, unframed (jgong5/ATOM#5151): a request's lists are the
    sender's to give (`LPRuntime` builds them for the request and keeps none),
    and a grant's releases are copied as decoding copies them
    (`_here_grant`). A refusal still crosses as its frame."""

    def __init__(self, server: _Server, lp: LpId, member: str | None = None) -> None:
        self._server = server
        self._lp, self._slot, self.joined = server.bind(
            pack((BIND, lp, member)), _ReadableSlot()
        )
        with server._lock:
            server._framing[self._lp] = _here_grant
        self.member = member

    def send(self, request: tuple) -> None:
        self._server._submit_here(self._lp, request)

    def recv(self) -> tuple:
        frame = self._slot.get()
        if type(frame) is tuple:
            return frame[1:]
        _, *reply = _reply(frame)
        return tuple(reply)

    def fileno(self) -> int:
        return self._slot.fileno()


def _here_request(kind, t, log, t_daemon, *more) -> tuple:
    """A request as `wire.decode` reads its binary frame, but for the checks
    of a peer's frame: the times as floats, the rest the sender's own."""
    return (kind, float(t), log, float(t_daemon), *more)


def _here_grant(message: tuple) -> tuple:
    """A grant as `wire.decode` reads the binary frame `wire.pack` makes of
    it: its time and ceiling, never NaN, as floats, its releases in a
    `Released` of their own, with ``wide``, ``horizon`` and ``stopped`` as
    the frame carries them."""
    _, g, released, *ended = message
    ceiling = getattr(released, "ceiling", None)
    if math.isnan(g) or ceiling is not None and math.isnan(ceiling):
        raise MalformedMessage(
            f"{message!r} is not a message: a grant's time and ceiling are "
            f"never NaN: {g}, {ceiling}"
        )
    out = Released({c: list(msgs) for c, msgs in released.items()})
    out.ceiling = None if ceiling is None else float(ceiling)
    for k in _GRANT_EXTRAS:
        if (v := getattr(released, k, None)) is not None:
            setattr(out, k, float(v))
    if getattr(released, "stopped", False):
        out.stopped = True
    return (GRANT, float(g), out, *ended)


def serve(
    authority, endpoint: str = DEFAULT_ENDPOINT, diag_s: float = DIAG_S
) -> _Server:
    """Serve `authority` at `endpoint`, logging a stall after `diag_s` wall
    seconds. `close()` on the result stops it."""
    if endpoint in _SERVED:
        raise ValueError(
            f"{endpoint} is already served in this process; two authorities at "
            "one endpoint would grant time from two states"
        )
    _SERVED[endpoint] = _Server(authority, endpoint, diag_s)
    return _SERVED[endpoint]


def connect(
    lp: LpId, endpoint: str = DEFAULT_ENDPOINT, member: str | None = None
) -> _Connection:
    """`lp`'s connection, or its `member`'s, to the authority served at `endpoint`."""
    server = _SERVED.get(endpoint)
    if server is None:
        raise KeyError(
            f"nothing is served at {endpoint} in this process; served here: "
            + (", ".join(sorted(_SERVED)) or "<none>")
        )
    return _Connection(server, lp, member)


def connect_here(
    lp: LpId, endpoint: str = DEFAULT_ENDPOINT, member: str | None = None
) -> _HereConnection:
    """`connect`, with a `fileno` to wait on."""
    server = _SERVED.get(endpoint)
    if server is None:
        raise KeyError(f"nothing is served at {endpoint} in this process")
    return _HereConnection(server, lp, member)
