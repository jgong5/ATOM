# SPDX-License-Identifier: MIT
"""How a logical process (LP) reaches the Clock Authority.

``serve(authority, endpoint)`` serves the authority at an endpoint;
``connect(lp, endpoint, member=None)`` returns the LP's connection to it, or
one member's when the LP is declared with members, whose whole surface is
``send((kind, t, log, t_daemon))``, ``recv() -> (G, released)`` and ``close()``,
beside ``joined``, what the LP starts from, and ``member``, the member it is
bound as or None. The endpoint is the only place a location appears, and its scheme
picks the carrier: ``inproc:<name>`` serves in this process (`service`),
``tcp://<host>:<port>`` over a socket (`stream`). Both move the same encoded
frames into one serve side, but for the serving process's own LP
(`connect_here`), whose requests and grants cross as the messages those frames
decode to. ``lost(endpoint, lp, seq, why, channel=None)`` tells the authority at
a ``tcp`` endpoint, on a connection bound to no LP, that `lp`'s send `seq`
cannot reach its receiver, which ends the run (`stream.lost`).

This sits beside `compass.core.clock` rather than inside it because it starts a
thread and queues frames, and that package reaches nothing.
"""

from . import service, stream
from .service import DEFAULT_ENDPOINT
from .stream import lost
from .wire import MalformedMessage, decode, encode

#: The module that carries each endpoint scheme.
_CARRIERS = {service.IN_PROCESS_SCHEME: service, stream.STREAM_SCHEME: stream}


def serve(authority, endpoint: str = DEFAULT_ENDPOINT, select: bool = False):
    """Serve `authority` at `endpoint`. `close()` on the result stops it. With
    `select`, a ``tcp`` endpoint reads every connection on one selector thread
    (`stream`); an in-process one has no reader thread to replace."""
    if _carrier(endpoint) is stream:
        return stream.serve(authority, endpoint, select)
    return _carrier(endpoint).serve(authority, endpoint)


def connect(lp, endpoint: str = DEFAULT_ENDPOINT, member: str | None = None):
    """`lp`'s connection, or its `member`'s, to the authority served at `endpoint`."""
    return _carrier(endpoint).connect(lp, endpoint, member)


def connect_here(lp, endpoint: str = DEFAULT_ENDPOINT, member: str | None = None):
    """`connect`, for an LP in the process that serves `endpoint`: its requests
    are served on its own thread with no socket, and the connection's `fileno`
    is readable while a reply waits."""
    return _carrier(endpoint).connect_here(lp, endpoint, member)


def _carrier(endpoint: str):
    scheme, separator, _ = endpoint.partition(":")
    if not separator or scheme not in _CARRIERS:
        raise ValueError(
            f"{endpoint!r} is not inproc:<name> or tcp://<host>:<port>; "
            "no carrier is guessed"
        )
    return _CARRIERS[scheme]


__all__ = [
    "DEFAULT_ENDPOINT",
    "MalformedMessage",
    "connect",
    "connect_here",
    "decode",
    "encode",
    "lost",
    "serve",
]
