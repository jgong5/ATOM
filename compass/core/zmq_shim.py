# SPDX-License-Identifier: MIT
"""`zmq` for the modules whose sockets carry Compass channels.

Every name is pyzmq's own except `Context`, `Poller` and `Socket`, which are
chosen on each read: pyzmq's while no LP runtime is installed, so a real run
makes exactly the objects it did. With a runtime installed, a socket made by
`Context` is pyzmq's until `bind` or `connect` names an address recorded by
`clock.name_endpoints`, and from then on it is that channel's `WrappedSocket`;
`Poller` makes a `WrappedPoller`. `asyncio` is the shim's own module, whose
`Context`, `Poller` and `Socket` are chosen the same way, making an
`AsyncWrappedSocket` and an `AsyncWrappedPoller`.
"""

import zmq as _zmq
from zmq import asyncio  # noqa: F401 - imported so `zmq.asyncio` is bound below

from compass.core import runtime as clock

_SWAPPED = ("Context", "Poller", "Socket")
globals().update(
    (k, v)
    for k, v in vars(_zmq).items()
    if not k.startswith("__") and k not in _SWAPPED
)


def __getattr__(name: str):
    if name not in _SWAPPED:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    rt = clock.installed()
    if rt is None:
        return getattr(_zmq, name)
    return {
        "Context": _Context,
        "Poller": lambda: clock.WrappedPoller(rt),
        "Socket": _Socket,
    }[name]


class _Socket:
    """A socket of a Compass run: pyzmq's own until it names a channel address."""

    # The wrapper's own fields; every other attribute is read from and set on
    # the pyzmq socket it holds, its `_TO`.
    _OWN = (
        "raw",
        "rt",
        "ch",
        "into",
        "outs",
        "routes",
        "subs",
        "relay",
        "buf",
        "sndmore",
        "__class__",
    )
    _TO = "raw"

    def __init__(self, raw: _zmq.Socket) -> None:
        self.raw = raw

    def __getattr__(self, name: str):
        return getattr(vars(self)[self._TO], name)

    def __setattr__(self, name: str, value) -> None:
        if name in self._OWN:
            object.__setattr__(self, name, value)
        else:
            setattr(vars(self)[self._TO], name, value)

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    @staticmethod
    def shadow(sock) -> "_Socket":
        """A sync socket over `sock`'s; of a channel socket, asyncio's among
        them, that channel's, holding the same messages read."""
        if not isinstance(sock, clock.WrappedSocket):
            return _Socket(_zmq.Socket.shadow(sock))
        view = _Socket(sock.raw)
        view.wrap(sock.rt, sock.into)
        view.buf, view.relay = sock.buf, sock.relay
        view.sndmore = sock.sndmore  # a message begun on one may end on the other
        view.routes, view.subs = sock.routes, sock.subs  # either sends by what one read
        return view

    def bind(self, addr: str) -> None:
        self.raw.bind(addr)
        self._name(addr)

    def connect(self, addr: str) -> None:
        self.raw.connect(addr)
        self._name(addr)

    def _name(self, addr: str) -> None:
        rt = clock.installed()
        kind = None if rt is None else rt.endpoints.get(addr)
        if kind is None or isinstance(self, clock.WrappedSocket):
            return
        # The object the framework already holds becomes the channel's socket in place.
        self.wrap(rt, clock.socket_channels(rt, kind))
        relay = rt.relays.get(self.ch)
        if relay is not None:
            relay.wsock, self.relay = self, relay

    def wrap(self, rt, channels) -> None:
        """Make this socket, in place, `rt`'s socket of `channels`: an adapter
        calls it for a socket whose channels no one address kind names."""
        self.__class__ = _ChannelSocket
        clock.WrappedSocket.__init__(self, rt, self.raw, *channels)


class _ChannelSocket(_Socket, clock.WrappedSocket):
    """A `WrappedSocket` that is still the `_Socket` ATOM made."""

    def recv_string(self, encoding: str = "utf-8") -> str:
        return self.recv().decode(encoding)


class _Context(_zmq.Context):
    _instance = None  # `instance()` keeps its own, not pyzmq's

    def socket(self, socket_type: int, **kw) -> _Socket:
        return _Socket(super().socket(socket_type, **kw))


class _AsyncSocket(_Socket):
    """A `zmq.asyncio` socket of a Compass run: pyzmq's own until it names a
    channel address. Its attributes, `close` among them, are the asyncio
    socket's; once named, `raw` is pyzmq's sync shadow of it."""

    _OWN = (*_Socket._OWN, "aio", "wake", "reading", "waiting")
    _TO = "aio"

    def __init__(self, aio: _zmq.asyncio.Socket) -> None:
        self.aio = self.raw = aio

    def wrap(self, rt, channels) -> None:
        self.__class__ = _AsyncChannelSocket
        clock.AsyncWrappedSocket.__init__(self, rt, self.aio, *channels)


class _AsyncChannelSocket(_AsyncSocket, clock.AsyncWrappedSocket):
    """An `AsyncWrappedSocket` that is still the `_AsyncSocket` the framework made."""


class _AsyncContext(_zmq.asyncio.Context):
    _instance = None

    def socket(self, socket_type: int, **kw) -> _AsyncSocket:
        return _AsyncSocket(super().socket(socket_type, **kw))


def _asyncio_module():
    """`zmq.asyncio` for the same modules: every name pyzmq's own except
    `Context`, `Poller` and `Socket`, chosen on each read as the shim's are,
    making an `AsyncWrappedSocket` and an `AsyncWrappedPoller` under a runtime."""
    import types

    aio = _zmq.asyncio
    module = types.ModuleType(f"{__name__}.asyncio", aio.__doc__)
    vars(module).update(
        (k, v)
        for k, v in vars(aio).items()
        if not k.startswith("__") and k not in _SWAPPED
    )

    def swapped(name: str):
        if name not in _SWAPPED:
            raise AttributeError(
                f"module {module.__name__!r} has no attribute {name!r}"
            )
        rt = clock.installed()
        if rt is None:
            return getattr(aio, name)
        return {
            "Context": _AsyncContext,
            "Poller": lambda: clock.AsyncWrappedPoller(rt),
            "Socket": _AsyncSocket,
        }[name]

    module.__getattr__ = swapped
    return module


asyncio = _asyncio_module()  # noqa: F811 - in place of pyzmq's
