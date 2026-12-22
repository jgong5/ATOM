# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The serving process's own LP (`connect_here`) hands its requests and takes
its grants as the message tuples their binary frames decode to, unframed
(jgong5/ATOM#5151): each crossing equals the frame's round trip, the grant's
attributes included, and leaves the authority none of its own objects."""

import math

import pytest

from atom.compass.clock import NER, TAR, ClockAbort, ClockAuthority, Released
from atom.compass.clock_transport import connect, connect_here, decode, serve, service
from atom.compass.clock_transport.wire import GRANT, MalformedMessage, pack

from .test_clock_transport import AB, A, B, _later, _result, _table

INF = math.inf


def _released(ceiling=None, wide=None, horizon=None, stopped=False, **msgs):
    out = Released(msgs)
    out.ceiling, out.wide, out.horizon, out.stopped = ceiling, wide, horizon, stopped
    return out


GRANTS = [
    (GRANT, 0.7, _released()),
    (GRANT, 2, _released(ceiling=3, **{AB: [(0, 0.7), (1, 1.5)]})),
    (GRANT, 1.0, _released(ceiling=2.5, wide=4.0, horizon=9.0, **{AB: []})),
    (GRANT, INF, _released(stopped=True), 3),
    (GRANT, 5.0, _released(ceiling=-INF), 0),
]


def _same(a: tuple, b: tuple) -> None:
    assert a == b and [type(x) for x in a] == [type(x) for x in b]
    for x, y in zip(a, b):
        if isinstance(x, Released):
            assert type(y) is Released
            for k in ("ceiling", "wide", "horizon", "stopped"):
                assert getattr(x, k) == getattr(y, k)
                assert type(getattr(x, k)) is type(getattr(y, k))


@pytest.mark.parametrize("grant", GRANTS)
def test_a_grant_crosses_as_its_frame_decodes(grant):
    here = service._here_grant(grant)
    _same(here, decode(pack(grant)))
    released, crossed = grant[2], here[2]
    assert crossed is not released
    assert all(crossed[c] is not released[c] for c in released)


@pytest.mark.parametrize("ceiling", [math.nan, None])
def test_a_nan_grant_is_refused_as_its_frame_is(ceiling):
    grant = (GRANT, math.nan if ceiling is None else 1.0, _released(ceiling=ceiling))
    with pytest.raises(MalformedMessage):
        pack(grant)
    with pytest.raises(MalformedMessage):
        service._here_grant(grant)


@pytest.mark.parametrize(
    "request_",
    [
        (NER, INF, [], INF),
        (TAR, 1, [(AB, 0, 0.7)], INF),
        (TAR, 2.0, [(AB, 1, 2.5)], 7, [("TAR", 1.5, 1.5, 0)], False),
        (TAR, 2.0, [], INF, [], True, [3.0, 4.0], [(AB, 2.0)], 1.5),
    ],
)
def test_a_request_crosses_as_its_frame_decodes(request_):
    _same(service._here_request(*request_), decode(pack(request_)))


def test_an_lp_in_the_serving_process_is_served_and_granted_unframed():
    """The held NER of the serving process's LP is granted by the other LP's
    TAR as over a frame, in a `Released` of its own."""
    server = serve(ClockAuthority(_table()), "tcp://127.0.0.1:0")
    try:
        b = connect_here(B, server.endpoint)
        a = _result(_later(connect, A, server.endpoint))
        b.send((NER, INF, [], INF))
        _result(_later(a.send, (TAR, 1.0, [(AB, 0, 0.7)], INF)))
        got = _result(_later(b.recv))
        assert got == (0.7, {AB: [(0, 0.7)]}) and type(got[1]) is Released
        assert _result(_later(a.recv)) == (1.0, {})
        a.close()
        b.close()
    finally:
        server.close()


def test_a_refusal_reaches_the_serving_process_s_lp_as_its_frame():
    """A run ended while the serving process's LP waits raises its
    `ClockAbort` there, as it would over a frame."""
    server = serve(ClockAuthority(_table()), "tcp://127.0.0.1:0")
    try:
        b = connect_here(B, server.endpoint)
        a = _result(_later(connect, A, server.endpoint))
        b.send((NER, INF, [], INF))
        pending = _later(b.recv)
        a.close()
        with pytest.raises(ClockAbort, match="^a closed its connection"):
            _result(pending)
        b.close()
    finally:
        server.close()
