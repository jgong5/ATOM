# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The clock protocol's cheaper paths give what the paths they replaced gave:
binary frames between Python LPs and the authority beside JSON ones, the step
table's tuple rows, the LP's straggler check and the authority's grant scan.

What the groups below defend:

* **One run either way.** Authority streams captured from `test_grant_rule`'s
  generated runs (grants with ceilings, steps reported below them, messages
  sent ahead, a DP group's rounds, reports and rounds granted ahead), replayed
  through the serve side as JSON frames and as binary frames, give every
  address the same replies, type for type and with their ceilings, and the
  same step table as the stream served directly.
* **Chosen at bind.** A peer that binds with JSON, as atomesh's router does, is
  answered in JSON beside one that binds with a binary frame.
* **Every field crosses.** A request's send floor and a grant's ``wide`` and
  ``horizon`` beside its ceiling read the same through either frame.
* **What a binary frame refuses**, and what `pack` will not write.
* **An LP's numpy seconds** reach the authority as floats: marshal would write
  a numpy float as bytes.
* **The step table's text** spells each row in names and seconds, as recorded.
* **The LP's straggler check** names the least frame read and not released
  that a grant passed, once frames read before it were released.
"""

import marshal
import math
import socket

import numpy as np
import pytest

from atom.compass.clock import (
    NER,
    REPORT,
    TAR,
    ClockAuthority,
    LpId,
    Released,
)
from atom.compass.clock_transport import (
    MalformedMessage,
    connect,
    decode,
    encode,
    serve,
    service,
)
from atom.compass.clock_transport.stream import _framed, _receive
from atom.compass.clock_transport.wire import BIND, GRANT, pack
from atom.compass.detect.determinism import StepTable
from atom.utils.clock import LPRuntime, Straggler

from . import test_grant_rule as generated
from .test_clock_transport import AB, A, B, _later, _Recorded, _result, _table
from .test_lp_runtime import FRONTEND, HTTP
from .test_lp_runtime import _runtime as _scripted

INF = math.inf
SEEDS = range(0, 60, 6)

# --- one run either way --------------------------------------------------------


class _Captured(ClockAuthority):
    """An authority that keeps how it was built and, for each call it served,
    the address and the request an LP's frame carries (`LPRuntime._ca_send`)."""

    def __init__(self, table, **kw):
        super().__init__(table, **kw)
        self.kw, self.stream = kw, []

    def on_request(
        self,
        lp,
        kind,
        t,
        log,
        t_daemon=INF,
        member=None,
        steps=(),
        ahead=False,
        rounds=(),
        floor=None,
    ):
        # As `LPRuntime._ca_send` frames it.
        extra = (list(steps), ahead) if steps or ahead or rounds else ()
        extra += (list(rounds),) if rounds else ()
        if floor is not None:
            extra = (list(steps), ahead, list(rounds), floor)
        address = lp if member is None else (lp, member)
        self.stream.append((address, (kind, t, list(log), t_daemon, *extra)))
        return super().on_request(
            lp, kind, t, log, t_daemon, member, steps, ahead, rounds, floor
        )


class _StepRows:
    """A timeline that keeps the run's step table, as
    `atom.compass.run._RecordingAuthority.record` does."""

    def __init__(self):
        self.steps = StepTable("replay")

    def record(self, lp, time_from, time_to, kind, recovered, released=(), *_):
        self.steps.record(lp, time_from, time_to, kind, "", "", "recovered" * recovered)
        for ch, seq, arrival in released:
            self.steps.record(lp, time_from, arrival, "release", ch, seq)


def _captured(monkeypatch, drive):
    """The authority `drive` built and ran, with the stream it served."""
    made = []

    def capturing(table, **kw):
        made.append(_Captured(table, **kw))
        return made[-1]

    with monkeypatch.context() as patched:
        patched.setattr(generated, "ClockAuthority", capturing)
        drive()
    (ca,) = made
    return ca


def _addresses(ca):
    members = ca.kw.get("members") or {}
    return [
        (lp, m) if lp in members else lp
        for lp in ca._channels.registry.ids()
        for m in members.get(lp, [None])
    ]


def _marks(released) -> tuple:
    return (released.ceiling, released.wide, released.horizon)


def _as_read(to, message):
    """A decoded reply to `to`, its releases in channel order, with its marks."""
    kind, g, released, *ended = message
    return repr((str(to), kind, g, sorted(released.items()), _marks(released), *ended))


def _replayed(ca, frame):
    """`ca`'s stream served by a fresh authority like it through the serve
    side, each address bound and each request framed by `frame`: every
    reply as its LP reads it, in the order served, and the step table."""
    rows = _StepRows()
    fresh = ClockAuthority(ca._channels, **{**ca.kw, "timeline": rows})
    server = service._Server(fresh, "inproc:replay")
    try:
        slots = {}
        for address in _addresses(ca):
            lp, *member = address if isinstance(address, tuple) else (address,)
            slots[address] = server.bind(frame((BIND, lp, *member)))[1]
        read = []
        for address, request in ca.stream:
            server.submit(address, frame(request))
            for to in sorted(slots, key=str):
                while not slots[to].empty():
                    read.append((to, decode(slots[to].get())))
    finally:
        server.close()
    return read, rows.steps.text()


def _direct(ca):
    """`ca`'s stream served by a fresh authority like it, call by call."""
    rows = _StepRows()
    fresh = ClockAuthority(ca._channels, **{**ca.kw, "timeline": rows})
    for address, (kind, t, log, t_daemon, *extra) in ca.stream:
        lp, member = address if isinstance(address, tuple) else (address, None)
        fresh.on_request(lp, kind, t, log, t_daemon, member, *extra)
    return rows.steps.text()


def _runs():
    for seed in SEEDS:
        for name, pick in generated.PICKS.items():
            yield f"ceilings {seed} {name}", lambda s=seed, p=pick: (
                generated._drive_below_ceilings(s, p, True)
            )
            yield f"group {seed} {name}", lambda s=seed, p=pick: (
                generated._drive_group(s, p, True, ahead=True, far=s % 4 == 0)
            )


def test_a_captured_stream_reads_the_same_through_json_and_binary_frames(
    monkeypatch,
):
    shapes = dict.fromkeys(("steps", "ahead", "rounds", REPORT, "ceiling"), 0)
    for name, drive in _runs():
        ca = _captured(monkeypatch, drive)
        json_read, json_steps = _replayed(ca, encode)
        binary_read, binary_steps = _replayed(ca, pack)
        read = [_as_read(*reply) for reply in json_read]
        assert [_as_read(*reply) for reply in binary_read] == read, name
        assert binary_steps == json_steps == _direct(ca), name
        for _, (kind, _, _, _, *extra) in ca.stream:
            shapes["steps"] += bool(extra and extra[0])
            shapes["ahead"] += bool(extra and extra[1])
            shapes["rounds"] += bool(extra[2:] and extra[2])
            shapes[REPORT] += kind == REPORT
        shapes["ceiling"] += sum(m[2].ceiling is not None for _, m in binary_read)
    # Not vacuous: steps, NERs asking ahead, member rounds, reports and grants
    # with a ceiling were each served. No stream here states a send floor or
    # a grant's wide or horizon; the tests below carry them.
    assert all(shapes.values()), shapes


def test_a_request_and_a_grant_cross_the_binary_form_type_for_type():
    released = {AB: [(0, 0.5), (3, 0.75)], "b->a:m": []}
    messages = [
        (TAR, 1.0, [(AB, 0, 1.5)], INF),
        (NER, INF, [], 2.0, [(TAR, 1.0, 1.0, 0), (NER, INF, 1.25, 1)], True),
        (TAR, 1.0, [], INF, [], False, [2.0, 3.0]),
        (TAR, 1.0, [(AB, 1, 0.5)], INF, [], False, [], 0.25),
        (NER, INF, [], 2.0, [(TAR, 1.0, 1.0, 0)], True, [1.5], INF),
        (REPORT, 3.0, [(AB, 0, 3.5)], INF, [(TAR, 2.5, 2.5, 0)], False),
        (BIND, A),
        (BIND, LpId("engine"), "dp0"),
        (GRANT, 0.5, released),
        (GRANT, INF, {AB: []}, 2),
    ]
    for message in messages:
        assert repr(decode(pack(message))) == repr(decode(encode(message)))
    assert _marks(decode(pack((GRANT, 0.5, Released(released))))[2]) == (None,) * 3


@pytest.mark.parametrize(
    "marks",
    [(0.75, None, None), (0.75, 0.6, None), (None, None, 2.0), (0.75, 0.6, 2.0)],
)
def test_a_grant_s_marks_cross_the_binary_form_as_the_json_one(marks):
    """`Released.ceiling`, `.wide` and `.horizon` (`COMPASS_NER_WIDE`,
    `COMPASS_PP_QUIET`) reach the LP through a binary frame as through JSON,
    each unset where the authority set none."""
    released = Released({AB: [(0, 0.5)]})
    released.ceiling, released.wide, released.horizon = marks
    for ended in ((), (2,)):
        binary, text = (
            decode(f((GRANT, 1.0, released, *ended))) for f in (pack, encode)
        )
        assert repr(binary) == repr(text)
        assert _marks(binary[2]) == _marks(text[2]) == marks
        assert [type(m) for m in _marks(binary[2]) if m is not None] == [float] * sum(
            m is not None for m in marks
        )


def test_a_request_s_send_floor_crosses_the_binary_form_as_the_json_one():
    """A TAR or NER that states a send floor (`LPRuntime.floor_fn`) reaches the
    authority through a binary frame as through JSON, steps, rounds and floor
    type for type, whatever the LP held them as."""
    rt_frames = []

    class _Conn:
        def send(self, message):
            rt_frames.append(message)

    rt = LPRuntime(A, _table(), _Conn())
    rt.floor_fn = lambda: np.float64(0.25)
    rt.steps = [(TAR, 0.5, 0.5, 0)]  # `_own_step` keeps floats
    rt._ca_send(TAR, np.float64(1.0), INF, rounds=(np.float64(2.0),))
    ((_, t, _, t_daemon, _, _, rounds, floor),) = rt_frames
    assert [type(x) for x in (t, t_daemon, *rounds, floor)] == [float] * 4
    binary, text = (decode(f(rt_frames[0])) for f in (pack, encode))
    assert repr(binary) == repr(text)
    assert binary[4:] == ([(TAR, 0.5, 0.5, 0)], False, [2.0], 0.25)


# --- chosen at bind -------------------------------------------------------------


def test_a_peer_that_binds_with_json_is_answered_in_json_beside_a_binary_one():
    server = serve(ClockAuthority(_table()), "tcp://127.0.0.1:0")
    host, port = server.endpoint.removeprefix("tcp://").rsplit(":", 1)
    try:
        a = _result(_later(connect, A, server.endpoint))
        with socket.create_connection((host, int(port))) as raw:
            stream = raw.makefile("rb")
            raw.sendall(_framed(encode((BIND, B))))
            assert _receive(stream).startswith(b'{"kind":"JOINED"')
            raw.sendall(_framed(encode((NER, INF, [], INF))))
            _result(_later(a.send, (TAR, 1.0, [(AB, 0, 0.7)], INF)))
            mine = _result(_later(a._server.get))
            theirs = _result(_later(_receive, stream))
        assert mine[:1] != b"{" and decode(mine)[:2] == (GRANT, 1.0)
        assert theirs == encode((GRANT, 0.7, {AB: [(0, 0.7)]}))
    finally:
        server.close()


# --- what a binary frame refuses ------------------------------------------------


@pytest.mark.parametrize(
    "message",
    [
        [TAR, 1.0, [], INF],
        ("gossip",),
        ("JOINED", 0.0, {}),
        ("REFUSED", "KeyError", "a reason", None),
        (TAR, "soon", [], INF),
        (TAR, 1.0, [(AB, 0.0, 1.5)], INF),
        (TAR, 1.0, [((AB,), 0, 1.5)], INF),
        (TAR, 1.0, [(AB, 0, b"\x00\x00\x00\x00\x00\x00\xf8?")], INF),
        (NER, INF, [], INF, []),
        (NER, INF, [], INF, [], 1),
        (TAR, 1.0, [], INF, [], False, ["soon"]),
        (TAR, 1.0, [], INF, [], False, [], "soon"),
        (TAR, 1.0, [], INF, [], False, (), 0.5),
        (TAR, 1.0, [], INF, [], False, [], 0.5, 1),
        (BIND, 7),
        (BIND, "engine", "dp0", "dp1"),
        (GRANT, 1.0, [(AB, [])], None, None, None),
        (GRANT, "1.0", {}, None, None, None),
        (GRANT, 1.0, {}, "1.5", None, None),
        (GRANT, 1.0, {}, None, "0.5", None),
        (GRANT, 1.0, {}, None, None, b"\x00"),
        (GRANT, 1.0, {}, None),
        (GRANT, 1.0, {}, None, None, None, 2, 3),
    ],
)
def test_a_binary_frame_that_is_not_a_message_is_refused(message):
    with pytest.raises(MalformedMessage):
        decode(marshal.dumps(message))


@pytest.mark.parametrize(
    "message, match",
    [
        (("JOINED", 0.0, {}), "JOINED"),
        ((GRANT, math.nan, {}), "never NaN"),
        ((TAR, 1.0, [(AB, 0, object())], INF), "unmarshallable"),
        ((BIND, "a"), "name"),
    ],
)
def test_pack_writes_only_a_bind_a_request_or_a_grant(message, match):
    with pytest.raises(MalformedMessage, match=match):
        pack(message)


# --- an LP's numpy seconds -----------------------------------------------------


def test_an_lp_s_numpy_seconds_reach_the_authority_as_floats():
    ca = _Recorded(_table())
    server = serve(ca, "inproc:numpy")
    try:
        rt = LPRuntime(A, _table(), connect(A, "inproc:numpy"))
        rt.stamp_send(AB, np.float64(0.7))
        rt.advance_to(np.float64(1.0))
    finally:
        server.close()
    ((lp, (kind, t, log, t_daemon)),) = ca.requests
    assert (lp, kind, t, log, t_daemon) == (A, TAR, 1.0, [(AB, 0, 0.7)], INF)
    assert [type(x) for x in (t, log[0][2], t_daemon)] == [float] * 3


# --- the step table's text -----------------------------------------------------


def test_a_step_table_spells_each_row_in_names_and_seconds_as_recorded():
    table = StepTable("c")
    table.record(LpId("b"), 1, 2, TAR, detail="recovered")
    table.record("a", 0.5, 2, "release", AB, 3)
    table.record(LpId("a"), 2, 2.0, NER)
    table.record(LpId("a"), 1.0, 2.0, TAR)  # the NER's key: it stays after it
    assert table.text().split("\n") == [
        "configuration c",
        "a 2.0 2.0 NER - - -",
        "a 1.0 2.0 TAR - - -",
        f"a 0.5 2.0 release {AB} 3 -",
        "b 1.0 2.0 TAR - - recovered",
    ]


# --- the LP's straggler check --------------------------------------------------


def test_a_straggler_is_the_least_unreleased_frame_a_grant_passed():
    rt, call = _scripted(FRONTEND, (10.2, {HTTP: [(0, 10.1)]}), (10.4, {}))
    for seq, arrival in ((0, 10.1), (2, 10.3), (1, 10.25)):
        rt.check_arrival(HTTP, arrival, seq)
    call(rt.advance_to, 10.2)  # seq 0, read first, is released
    assert rt.now == 10.2
    with pytest.raises(Straggler, match=r"seq 1 arrives at 10.25 but frontend"):
        call(rt.advance_to, 10.4)
