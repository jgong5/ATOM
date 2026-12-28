# SPDX-License-Identifier: MIT
"""The frames between a logical process (LP) and the Clock Authority.

A message is a tuple, one of these shapes:

* ``("BIND", lp)`` or ``("BIND", lp, member)`` -- the first frame on a
  connection; every later request on that connection is `lp`'s, made by
  `member` when `lp` is declared with members;
* ``("JOINED", now, seqs)`` -- the reply to a bind: the LP's clock and the next
  sequence number of each channel out of it, ``{channel: seq}``;
* ``(kind, t, log, t_daemon)`` with `kind` ``TAR``, ``NER`` or ``PARK`` -- a request,
  where `log` is ``[(channel, seq, arrival)]``, the requester's sends since its
  previous request, and `t_daemon` an NER's daemon deadline, ``+inf`` for none;
  ``(kind, t, log, t_daemon, steps, ahead)`` also carries the steps the
  requester took below its last grant's ceiling, ``[(kind, t, G, n)]``, and
  whether an NER asks for its messages ahead, and
  ``(kind, t, log, t_daemon, steps, ahead, rounds)`` the later TAR rounds a
  member asks in the same call (`ClockAuthority.on_request`);
* ``("REPORT", t, log, t_daemon, steps, ahead)`` -- a member's steps through
  the rounds granted ahead of it, which reach `t`, with its send log; it gets
  no reply;
* ``(kind, t, log, t_daemon, steps, ahead, rounds, promises)`` -- any request
  above that also promises, `promises` being ``[(channel, t)]``; a
  ``("PROMISE", t, log, t_daemon, steps, ahead, rounds, promises)`` only
  promises, with its send log, and gets no reply (a decode lead's);
* ``(kind, t, log, t_daemon, steps, ahead, rounds, promises, floor)`` -- a
  request that also states a send floor (`ClockAuthority.on_request`'s
  `floor`), its `promises` ``[]`` when it promises none;
* ``(kind, t, log, t_daemon, steps, ahead, rounds, promises, floor, floors)``
  -- a TAR or NER that also states its floor groups' floors
  (`ClockAuthority.on_request`'s `floors`, ``[(group, t)]``), its `floor`
  ``None`` when it states no send floor;
* ``("FAILED", reason)`` -- a bound LP's process ends on an error, `reason`, and
  the run ends with it; it gets no reply, and is always a binary frame (`pack`);
* ``("GRANT", G, released)`` -- the reply, `released` being
  ``{channel: [(seq, arrival)]}`` and, when it has them, its ``ceiling``,
  ``wide`` and ``horizon``, and ``stopped`` for a stop's ``+inf`` grant
  (`Released`); ``("GRANT", G, released, k)`` also marks the end of client
  run `k`;
* ``("REFUSED", error, reason, table)`` -- the request was refused; `error` names
  the exception the requester raises, and `table` is the LP table a `ClockAbort`
  carries, or ``None``.

A frame is JSON with sorted keys and no spacing, so one message is one JSON
byte string in every process. ``+inf`` and ``-inf`` travel as those two
strings: an idle LP asks for ``NER(+inf)``, and the bare ``Infinity`` Python
would write is not JSON any other reader accepts. A NaN has no spelling and is
refused where it would be written.

Between Python peers a bind, a request or a grant may instead travel as a
binary frame (`pack`): the message tuple in `marshal`'s form, a grant's
releases as a plain dict beside its ceiling and an LP as its name, which never
starts with the ``{`` every JSON frame starts with, so `decode` reads either. A
peer that binds with a binary frame is answered in them (`service`); a refusal
and a bind's answer stay JSON. `decode` checks a binary frame's shape and
fields but for a request's steps, which the authority checks as it replays
them, and a grant's releases, which only the authority writes; `pack` checks a
grant's time and ceiling, and leaves a request's to the authority's checks.
Equal messages need not be equal binary frames: marshal writes a
back-reference where one object appears twice in a message.
"""

import json
import marshal
import math

from compass.core.clock import (
    NER,
    PARK,
    PROMISE,
    REPORT,
    TAR,
    BackdatedEvent,
    ClockAbort,
    LpId,
    LpRow,
    Released,
)

BIND, JOINED, GRANT, REFUSED = "BIND", "JOINED", "GRANT", "REFUSED"
REQUESTS = (TAR, NER, PARK, REPORT, PROMISE)
FAILED = "FAILED"
UNBOUNDED = {math.inf: "+inf", -math.inf: "-inf"}
BOUNDS = {name: value for value, name in UNBOUNDED.items()}
#: What a refusal can raise at the requester, most specific first.
REFUSALS = {
    cls.__name__: cls for cls in (BackdatedEvent, ClockAbort, KeyError, ValueError)
}


class MalformedMessage(ValueError):
    """A frame, or a value about to be framed, that is not one of the messages."""


def encode(message: tuple) -> bytes:
    """The frame for `message`. The same message gives the same bytes every time."""
    try:
        body = _ENCODE[message[0]](*message)
        return json.dumps(
            body, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    except (AttributeError, LookupError, TypeError, ValueError) as fault:
        raise MalformedMessage(f"{message!r} is not a message: {fault}") from fault


def pack(message: tuple) -> bytes:
    """The binary frame for `message`, a bind, a request, a grant or a failure."""
    try:
        return _PACK[message[0]](message)
    except (AttributeError, LookupError, TypeError, ValueError) as fault:
        raise MalformedMessage(f"{message!r} is not a message: {fault}") from fault


def decode(frame: bytes) -> tuple:
    """The message `frame` carries, JSON or binary. Refuses anything that is not one."""
    if not isinstance(frame, (bytes, bytearray)):
        raise MalformedMessage(
            f"a frame is bytes, got {type(frame).__name__}; a carrier moves "
            "encoded frames, never message objects"
        )
    try:
        if frame[:1] != b"{":
            return _unpacked(marshal.loads(frame))
        body = json.loads(frame, parse_constant=_refuse_bare_constant)
        return _DECODE[body["kind"]](body)
    except (EOFError, LookupError, TypeError, ValueError) as fault:
        raise MalformedMessage(f"{bytes(frame)!r} is not a message: {fault}") from fault


def _out(seconds) -> float | str:
    value = float(seconds)
    return UNBOUNDED.get(value, value)


def _in(value) -> float:
    return BOUNDS[value] if isinstance(value, str) else float(value)


def _refuse_bare_constant(name: str):
    raise ValueError(f"bare {name} is not JSON; write one of {sorted(BOUNDS)}")


def _entry(channel, seq, arrival) -> tuple[str, int, float]:
    if not isinstance(channel, str) or type(seq) is not int:
        raise TypeError(f"{[channel, seq, arrival]!r} is not (channel, seq, arrival)")
    return channel, seq, _in(arrival)


def _row_out(row: LpRow) -> list:
    return [
        row.lp.name,
        row.state,
        _out(row.now),
        None if row.target is None else _out(row.target),
        _out(row.n),
        [[ch, seq, _out(a)] for ch, seq, a in row.undelivered],
        [[j.name, _out(term)] for j, term in row.row],
        None if row.binding is None else row.binding.name,
    ]


def _row_in(fields: list) -> LpRow:
    lp, state, now, target, n, undelivered, row, binding = fields
    return LpRow(
        LpId(lp),
        state,
        _in(now),
        None if target is None else _in(target),
        _in(n),
        tuple(_entry(*e) for e in undelivered),
        tuple((LpId(j), _in(term)) for j, term in row),
        None if binding is None else LpId(binding),
    )


def _request_out(
    kind,
    t,
    log,
    t_daemon,
    steps=(),
    ahead=False,
    rounds=(),
    promises=(),
    floor=None,
    floors=(),
) -> dict:
    body = {
        "kind": kind,
        "t": _out(t),
        "log": [[c, s, _out(a)] for c, s, a in log],
        "t_daemon": _out(t_daemon),
    }
    if steps:
        body["steps"] = [[k, _out(s), _out(g), n] for k, s, g, n in steps]
    if ahead:
        body["ahead"] = True
    if rounds:
        body["rounds"] = [_out(r) for r in rounds]
    if promises:
        body["promises"] = [[_channel(c), _out(p)] for c, p in promises]
    if floor is not None:
        body["floor"] = _out(floor)
    if floors:
        body["floors"] = [[_channel(g), _out(f)] for g, f in floors]
    return body


def _request_in(body) -> tuple:
    request = (
        body["kind"],
        _in(body["t"]),
        [_entry(*e) for e in body["log"]],
        _in(body["t_daemon"]),
    )
    if not {"steps", "ahead", "rounds", "promises", "floor", "floors"} & body.keys():
        return request
    steps = [_step(*s) for s in body.get("steps", ())]
    request += (steps, body.get("ahead") is True)
    if not {"rounds", "promises", "floor", "floors"} & body.keys():
        return request
    request += ([_in(r) for r in body.get("rounds", ())],)
    if not {"promises", "floor", "floors"} & body.keys():
        return request
    # A send floor rides after the promises slot, empty when it promises none.
    request += ([(_channel(c), _in(p)) for c, p in body.get("promises", ())],)
    if "floors" in body:  # after the floor slot, None when it states none
        floor = _in(body["floor"]) if "floor" in body else None
        floors = [(_channel(g), _in(f)) for g, f in body["floors"]]
        return (*request, floor, floors)
    if "floor" not in body:
        return request
    return (*request, _in(body["floor"]))


def _channel(name) -> str:
    if not isinstance(name, str):
        raise TypeError(f"a channel is named by a str, got {name!r}")
    return name


def _step(kind, t, g, n) -> tuple[str, float, float, int]:
    if kind not in (TAR, NER) or type(n) is not int:
        raise TypeError(f"{[kind, t, g, n]!r} is not (TAR or NER, t, G, n)")
    return kind, _in(t), _in(g), n


def _error(name: str) -> str:
    if name not in REFUSALS:
        raise ValueError(f"{name!r} is not a refusal; one of {list(REFUSALS)}")
    return name


def _refused_out(_, error, reason, table) -> dict:
    return {
        "kind": REFUSED,
        "error": _error(error),
        "reason": str(reason),
        "table": None if table is None else [_row_out(r) for r in table],
    }


def _refused_in(body) -> tuple:
    table = body["table"]
    return (
        REFUSED,
        _error(body["error"]),
        str(body["reason"]),
        None if table is None else tuple(_row_in(r) for r in table),
    )


def _member(name) -> str:
    if not isinstance(name, str):
        raise TypeError(f"a member is named by a str, got {name!r}")
    return name


def _bind_out(_, lp, member=None) -> dict:
    body = {"kind": BIND, "lp": lp.name}
    if member is not None:
        body["member"] = _member(member)
    return body


def _bind_in(body) -> tuple:
    bind = (BIND, LpId(body["lp"]))
    return (*bind, _member(body["member"])) if "member" in body else bind


def _grant_out(_, g, released, *ended) -> dict:
    body = {
        "kind": GRANT,
        "G": _out(g),
        "released": {
            ch: [[seq, _out(a)] for seq, a in pairs] for ch, pairs in released.items()
        },
    }
    if ended:
        (body["ended"],) = ended
    if getattr(released, "ceiling", None) is not None:
        body["ceiling"] = _out(released.ceiling)
    if getattr(released, "wide", None) is not None:
        body["wide"] = _out(released.wide)
    if getattr(released, "horizon", None) is not None:
        body["horizon"] = _out(released.horizon)
    if getattr(released, "stopped", False):
        body["stopped"] = True
    return body


def _grant_in(body) -> tuple:
    released = Released(
        (ch, [(seq, _in(a)) for seq, a in pairs])
        for ch, pairs in body["released"].items()
    )
    if "ceiling" in body:
        released.ceiling = _in(body["ceiling"])
    if "wide" in body:
        released.wide = _in(body["wide"])
    if "horizon" in body:
        released.horizon = _in(body["horizon"])
    if body.get("stopped") is True:
        released.stopped = True
    ended = (body["ended"],) if "ended" in body else ()
    return (GRANT, _in(body["G"]), released, *ended)


_ENCODE = {
    BIND: _bind_out,
    JOINED: lambda _, now, seqs: {"kind": JOINED, "now": _out(now), "seqs": seqs},
    GRANT: _grant_out,
    REFUSED: _refused_out,
    **dict.fromkeys(REQUESTS, _request_out),
}

_DECODE = {
    BIND: _bind_in,
    JOINED: lambda body: (JOINED, _in(body["now"]), dict(body["seqs"])),
    GRANT: _grant_in,
    REFUSED: _refused_in,
    **dict.fromkeys(REQUESTS, _request_in),
}

_NUMBERS = (float, int)


def _number(value) -> float:
    if type(value) not in _NUMBERS:
        raise TypeError(f"{value!r} is not a number of seconds")
    return float(value)


def _bind_packed(_, lp, member=None) -> tuple:
    return (BIND, lp.name) if member is None else (BIND, lp.name, _member(member))


#: A grant's fields past its ceiling that a binary frame carries in a trailing
#: dict, present only when the grant has one (`Released`'s ``wide`` and
#: ``horizon``, and ``stopped`` only when true); a grant with none is the frame
#: it was without them.
_GRANT_EXTRAS = ("wide", "horizon")


def _grant_packed(_, g, released, *ended) -> tuple:
    ceiling = getattr(released, "ceiling", None)
    if math.isnan(g) or ceiling is not None and math.isnan(ceiling):
        raise ValueError(f"a grant's time and ceiling are never NaN: {g}, {ceiling}")
    extras = {
        k: v for k in _GRANT_EXTRAS if (v := getattr(released, k, None)) is not None
    }
    if getattr(released, "stopped", False):
        extras["stopped"] = True
    return (GRANT, g, dict(released), ceiling, *ended, *((extras,) if extras else ()))


def _unpacked(message) -> tuple:
    if type(message) is not tuple:
        raise TypeError(f"a binary frame holds a tuple, not {type(message).__name__}")
    return _UNPACK[message[0]](*message)


def _bind_unpacked(_, lp, *member) -> tuple:
    if len(member) > 1:
        raise TypeError(f"a bind names an LP and at most one member, got {member!r}")
    return (BIND, LpId(lp), *map(_member, member))


def _grant_unpacked(_, g, released, ceiling, *ended) -> tuple:
    extras = ended[-1] if ended and type(ended[-1]) is dict else {}
    ended = ended[:-1] if extras else ended
    if (
        type(released) is not dict
        or len(ended) > 1
        or extras.keys() - {*_GRANT_EXTRAS, "stopped"}
        or extras.get("stopped", True) is not True
    ):
        raise TypeError(
            "a grant is (GRANT, G, {channel: releases}, ceiling[, run]"
            "[, {wide, horizon, stopped}])"
        )
    out = Released(released)
    out.ceiling = None if ceiling is None else _number(ceiling)
    for k, v in extras.items():
        setattr(out, k, v if k == "stopped" else _number(v))
    return (GRANT, _number(g), out, *ended)


def _request_unpacked(kind, t, log, t_daemon, *more) -> tuple:
    """A request as `_request_in` reads one; its steps are the authority's to
    check (`ClockAuthority._catch_up`)."""
    if type(log) is not list or len(more) not in (0, 2, 3, 4, 5, 6):
        raise TypeError("a request is (kind, t, log, t_daemon[, steps, ahead, ...])")
    for channel, seq, arrival in log:
        if type(channel) is not str or type(seq) is not int:
            raise TypeError(
                f"{[channel, seq, arrival]!r} is not (channel, seq, arrival)"
            )
        _number(arrival)
    if more:
        steps, ahead, *later = more
        later, floor = later[:2], later[2:]  # a send floor rides after promises
        floor, floors = floor[:1], floor[1:]  # and the floor groups' after it
        if floors and floor[0] is None:
            floor = []
        if type(ahead) is not bool or any(
            type(x) is not list for x in (steps, *later, *floors)
        ):
            raise TypeError(
                f"{more!r} is not ([steps], ahead[, [rounds], [promises][, floor"
                "[, [floors]]]])"
            )
        for group, at in floors[0] if floors else ():
            _channel(group)
            _number(at)
        for r in later[0] if later else ():
            _number(r)
        for channel, at in later[1] if len(later) > 1 else ():
            _channel(channel)
            _number(at)
        for f in floor:
            _number(f)
    return (kind, _number(t), log, _number(t_daemon), *more)


_PACK = {
    BIND: lambda message: marshal.dumps(_bind_packed(*message)),
    GRANT: lambda message: marshal.dumps(_grant_packed(*message)),
    **dict.fromkeys(REQUESTS, marshal.dumps),
    FAILED: marshal.dumps,
}

_UNPACK = {
    BIND: _bind_unpacked,
    GRANT: _grant_unpacked,
    **dict.fromkeys(REQUESTS, _request_unpacked),
    FAILED: lambda _, reason: (FAILED, str(reason)),
}
