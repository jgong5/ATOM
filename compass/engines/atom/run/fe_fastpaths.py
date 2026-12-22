# SPDX-License-Identifier: MIT
"""A simulated frontend's streamed body messages through Starlette's
``BaseHTTPMiddleware``, anyio's memory object streams and uvicorn's h11 send,
with less generic machinery per call.

Starlette's ``BaseHTTPMiddleware`` hands each body message of a response on
through an anyio memory object stream, and uvicorn's H11 protocol frames each
one through h11's state machine; jgong5/ATOM#4214 measures their share of a
decode frontend's own work. A simulated frontend does that work while its
LP's clock stands still, so every other LP waits on its wall time.

`install` replaces, once a process:

- ``MemoryObjectReceiveStream.receive`` and ``MemoryObjectSendStream.send``
  with anyio's own code on its asyncio backend, flattened: each checkpoint
  the bare yield ``sleep(0)`` awaits, each wait the one future
  ``asyncio.Event.wait`` awaits (`_Event`), and a waiting receiver's task
  only what anyio reads of it (`_TaskInfo`), so a resumed task steps through
  fewer coroutine frames (jgong5/ATOM#5151). A waiting receiver is built
  without calling the subscripted generic, which only records the alias on it.
- uvicorn's H11 ``RequestResponseCycle.send``, for a body message with more
  to come on a chunked response under way: the chunk h11 frames for it,
  ``<length in hex> CRLF <body> CRLF``, in the one ``transport.write`` uvicorn
  makes of it. h11 changes no state for such a send. Any other message, and
  any sent while writing is paused, takes uvicorn's own send.
- Starlette's ``BaseHTTPMiddleware.__call__`` with its own code, its
  ``call_next``'s response taking each body message off the memory object
  stream in its own call, not through the async generator ``body_stream``
  and the stream's ``__anext__`` (`_middleware_call`); each of ATOM's two
  middlewares hands every chunk on so (jgong5/ATOM#5151).

Each keeps every await, so the loop's task switches and their order are the
libraries' own, and every byte. Each is written against the library versions
`CHECKED` names, and installs nothing on any other. anyio picks its backend by
the event loop running, and a simulated frontend runs asyncio's alone.
"""

import asyncio
import functools
import logging
import weakref
from importlib import metadata

logger = logging.getLogger("atom")

#: The library versions the fast paths are written against, each library's
#: versions whose replaced code is the same.
#: uvicorn 0.56.0's ``RequestResponseCycle.send`` differs from 0.54.0's only
#: where it starts a response (``Connection: close`` once a connection outlives
#: ``limit_connection_max_age``); a body message takes the same path. 0.57.0's
#: is 0.56.0's: 0.57.0 adds a lame duck to ``H11Protocol`` (a deadline at
#: ``connection_made``, ``retire``), outside the send. 0.58.0's ``h11_impl``
#: is 0.57.0's (the 12-20 nightly image's uvicorn; jgong5/ATOM#5151).
#: starlette 1.10.0's ``middleware/base.py``, whose ``BaseHTTPMiddleware.__call__``
#: the relay replaces, and its ``_utils.py`` and ``types.py``, which the relay
#: imports, are 1.11.2's (the 12-15 and 12-20 nightly images').
CHECKED = {
    "anyio": ("4.16.0",),
    "h11": ("0.16.0",),
    "starlette": ("1.10.0", "1.11.2"),
    "uvicorn": ("0.57.0", "0.58.0"),
}
#: The attribute marking a method this module installed; its ``__wrapped__``
#: is the method it replaced.
_INSTALLED = "compass_fe_fastpath"


def install() -> None:
    """Install each fast path whose libraries are at their `CHECKED`
    versions, once a process; log each library that is not."""
    if _checked("anyio"):
        from anyio.streams.memory import (
            MemoryObjectReceiveStream,
            MemoryObjectSendStream,
        )

        receive, send = _memory_stream_paths()
        _replace(MemoryObjectReceiveStream, "receive", lambda _: receive)
        _replace(MemoryObjectSendStream, "send", lambda _: send)
    if _checked("h11", "uvicorn"):
        from uvicorn.protocols.http.h11_impl import RequestResponseCycle

        _replace(RequestResponseCycle, "send", _with_chunk_fast_path)
    if _checked("starlette"):
        from starlette.middleware.base import BaseHTTPMiddleware

        _replace(BaseHTTPMiddleware, "__call__", lambda _: _middleware_call())


@functools.cache
def _version(dist: str) -> str | None:
    try:
        return metadata.version(dist)
    except metadata.PackageNotFoundError:
        return None


def _checked(*dists: str) -> bool:
    """Whether each of `dists` is installed at one of its `CHECKED` versions."""
    off = [d for d in dists if _version(d) not in CHECKED[d]]
    for d in off:
        logger.info(
            "compass: %s is %s, not one of the %s its fast path is written "
            "against; it runs its own code",
            d,
            _version(d),
            ", ".join(CHECKED[d]),
        )
    return not off


def _replace(owner, name: str, make) -> None:
    """Replace `owner`'s `name` with ``make(current)``, unless this module
    did already."""
    current = getattr(owner, name)
    if not getattr(current, _INSTALLED, False):
        new = make(current)
        new.__wrapped__ = current
        setattr(new, _INSTALLED, True)
        setattr(owner, name, new)


class _Event:
    """anyio's asyncio ``Event`` as a memory object stream's waiter uses it:
    made, then awaited at once by the task that made it, and set by any task
    or by a stream's close, once or more. Its wait is the one future
    ``asyncio.Event.wait`` awaits (`_memory_stream_paths`); set, it completes
    that future as ``asyncio.Event.set`` does."""

    __slots__ = ("_value", "_fut")

    def __init__(self):
        self._value = False
        self._fut = None

    def set(self):
        if not self._value:
            self._value = True
            fut = self._fut
            if fut is not None and not fut.done():
                fut.set_result(True)

    def is_set(self):
        return self._value


class _TaskInfo:
    """A waiting receiver's ``task_info``, read only for anyio's
    ``AsyncIOTaskInfo.has_pending_cancellation``, over the same weak reference
    to the task, so a waiter holds its task no longer than anyio's does."""

    __slots__ = ("_task",)

    def __init__(self, task_ref):
        self._task = task_ref

    def has_pending_cancellation(self):
        if not (task := self._task()):
            return False
        if task._must_cancel or (
            isinstance(task._fut_waiter, asyncio.Future)
            and task._fut_waiter.cancelled()
        ):
            return True
        if task_state := _task_states().get(task):
            if cancel_scope := task_state.cancel_scope:
                return cancel_scope._effectively_cancelled
        return False


@functools.cache
def _task_states():
    """anyio's asyncio backend's task states, which `_TaskInfo` reads."""
    from anyio._backends._asyncio import _task_states as states

    return states


def _memory_stream_paths():
    """anyio's ``receive`` and ``send`` of a memory object stream, as its
    asyncio backend runs them: each checkpoint the ``sleep(0)`` it awaits,
    one bare yield to the task's step; each wait on an `_Event` the one future
    ``asyncio.Event.wait`` awaits under anyio's ``Event.wait``, or, the event
    set already, a checkpoint as there; a waiting receiver's task a
    `_TaskInfo`."""
    from anyio import (
        BrokenResourceError,
        ClosedResourceError,
        EndOfStream,
        WouldBlock,
    )
    from anyio.streams.memory import _MemoryObjectItemReceiver as Receiver

    sleep0 = getattr(asyncio.tasks, "__sleep0")
    current_task, running_loop = asyncio.current_task, asyncio.get_running_loop
    ref = weakref.ref
    _task_states()

    async def receive(self):
        await sleep0()
        try:
            return self.receive_nowait()
        except WouldBlock:
            if self._waiters is None:
                self._waiters = set()

            receive_event = _Event()
            self._waiters.add(receive_event)
            # What Receiver's __init__ does, with its task's info (`_TaskInfo`).
            receiver = object.__new__(Receiver)
            task = current_task()
            if task is None:
                raise RuntimeError("There is no task currently running")
            receiver.task_info = _TaskInfo(ref(task))
            self._state.waiting_receivers[receive_event] = receiver

            try:
                if receive_event._value:
                    await sleep0()
                else:
                    receive_event._fut = fut = running_loop().create_future()
                    await fut
            finally:
                self._state.waiting_receivers.pop(receive_event, None)
                if self._waiters is not None:
                    self._waiters.remove(receive_event)

            try:
                return receiver.item
            except AttributeError:
                if self._closed:
                    raise ClosedResourceError from None
                else:
                    raise EndOfStream from None

    async def send(self, item):
        await sleep0()
        try:
            self.send_nowait(item)
        except WouldBlock:
            if self._waiters is None:
                self._waiters = set()

            send_event = _Event()
            self._waiters.add(send_event)
            self._state.waiting_senders[send_event] = item
            try:
                if send_event._value:
                    await sleep0()
                else:
                    send_event._fut = fut = running_loop().create_future()
                    await fut
            finally:
                if item_not_consumed := send_event in self._state.waiting_senders:
                    del self._state.waiting_senders[send_event]

                withdrawn = self._closed and send_event in self._waiters
                self._waiters.discard(send_event)

            if item_not_consumed:
                raise BrokenResourceError from None
            elif withdrawn:
                raise ClosedResourceError from None

    return receive, send


def _with_chunk_fast_path(send):
    """`send`, uvicorn's H11 ``RequestResponseCycle.send``, writing a body
    message with more to come on a chunked response under way as the chunk
    h11 frames for it."""
    from h11 import SEND_BODY
    from h11._writers import ChunkedWriter

    async def send_chunk_fast(cycle, message):
        if (
            cycle.response_started
            and not cycle.response_complete
            and not cycle.disconnected
            and not cycle.flow.write_paused
            and message["type"] == "http.response.body"
            and message.get("more_body", False)
            and cycle.scope["method"] != "HEAD"
            and type(body := message.get("body", b"")) is bytes
            and body
            and cycle.conn.our_state is SEND_BODY
            and type(cycle.conn._writer) is ChunkedWriter
        ):
            # h11's Connection.send of Data(body) here: ChunkedWriter's three
            # writes, joined, and the state SEND_BODY it was in.
            cycle.transport.write(b"%x\r\n%b\r\n" % (len(body), body))
            return
        await send(cycle, message)

    return send_chunk_fast


def _middleware_call():
    """Starlette's ``BaseHTTPMiddleware.__call__``, its ``call_next``'s
    response a `_Relay`: ``_StreamingResponse`` over ``body_stream``'s
    messages, each taken from the memory object stream in the response's own
    call rather than through the async generator ``body_stream`` and the
    stream's ``__anext__``. Every await is starlette's own, in its order."""
    import anyio
    from anyio import EndOfStream
    from starlette._utils import create_collapsing_task_group
    from starlette.middleware.base import _CachedRequest, _StreamingResponse
    from starlette.types import Message

    async def body_stream(recv_stream):
        # starlette's own, for a dispatch that reads or replaces the
        # response's body_iterator.
        async for message in recv_stream:
            if message["type"] == "http.response.pathsend":
                yield message
                break
            assert (
                message["type"] == "http.response.body"
            ), f"Unexpected message: {message}"
            body = message.get("body", b"")
            if body:
                yield body
            if not message.get("more_body", False):
                break

    class _Relay(_StreamingResponse):
        """``_StreamingResponse(content=body_stream())`` as ``call_next``
        returns it, its ``body_stream`` made only where a dispatch reads
        ``body_iterator``; set by a dispatch, it is what the response
        streams, as starlette's."""

        def __init__(self, recv_stream, status_code, raw_headers, info):
            self.info = info
            self._recv_stream = recv_stream
            self._iterator = None
            self.status_code = status_code
            self.media_type = None
            self.raw_headers = raw_headers
            self.background = None

        @property
        def body_iterator(self):
            if self._iterator is None:
                self._iterator = body_stream(self._recv_stream)
            return self._iterator

        @body_iterator.setter
        def body_iterator(self, iterator):
            self._iterator = iterator

        async def __call__(self, scope, receive, send):
            if self._iterator is not None:
                return await _StreamingResponse.__call__(self, scope, receive, send)
            if self.info is not None:
                await send({"type": "http.response.debug", "info": self.info})
            await send(
                {
                    "type": "http.response.start",
                    "status": self.status_code,
                    "headers": self.raw_headers,
                }
            )

            should_close_body = True
            take = self._recv_stream.receive
            while True:
                try:
                    message = await take()
                except EndOfStream:
                    break
                if message["type"] == "http.response.pathsend":
                    # We got an ASGI message which is not response body (eg: pathsend)
                    should_close_body = False
                    await send(message)
                    break
                assert (
                    message["type"] == "http.response.body"
                ), f"Unexpected message: {message}"
                body = message.get("body", b"")
                if body:
                    await send(
                        {"type": "http.response.body", "body": body, "more_body": True}
                    )
                if not message.get("more_body", False):
                    break

            if should_close_body:
                await send(
                    {"type": "http.response.body", "body": b"", "more_body": False}
                )

            if self.background:
                await self.background()

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request = _CachedRequest(scope, receive, send)
        wrapped_receive = request.wrapped_receive
        response_sent = anyio.Event()
        app_exc: Exception | None = None
        exception_already_raised = False

        async def call_next(request):
            async def receive_or_disconnect():
                if response_sent.is_set():
                    return {"type": "http.disconnect"}

                async with anyio.create_task_group() as task_group:

                    async def wrap(func):
                        result = await func()
                        task_group.cancel_scope.cancel()
                        return result

                    task_group.start_soon(wrap, response_sent.wait)
                    message = await wrap(wrapped_receive)

                if response_sent.is_set():
                    return {"type": "http.disconnect"}

                return message

            async def send_no_error(message):
                try:
                    await send_stream.send(message)
                except anyio.BrokenResourceError:
                    # recv_stream has been closed, i.e. response_sent has been set.
                    return

                if message["type"] == "http.response.pathsend" or (
                    message["type"] == "http.response.body"
                    and not message.get("more_body", False)
                ):
                    await response_sent.wait()

            async def coro():
                nonlocal app_exc

                with send_stream:
                    try:
                        await self.app(scope, receive_or_disconnect, send_no_error)
                    except Exception as exc:
                        app_exc = exc

            task_group.start_soon(coro)

            try:
                info = None
                while True:
                    message = await recv_stream.receive()
                    if message["type"] == "http.response.debug":
                        info = message["info"]
                        continue
                    elif message["type"] == "http.response.early_hint":
                        await send(message)
                        continue
                    break
            except anyio.EndOfStream:
                if app_exc is not None:
                    nonlocal exception_already_raised
                    exception_already_raised = True
                    raise app_exc from app_exc.__cause__ or app_exc.__context__
                raise RuntimeError("No response returned.")

            assert message["type"] == "http.response.start"
            headers = message.get("headers", [])
            return _Relay(recv_stream, message["status"], headers, info)

        send_stream, recv_stream = anyio.create_memory_object_stream[Message]()
        with recv_stream, send_stream:
            async with create_collapsing_task_group() as task_group:
                response = await self.dispatch_func(request, call_next)
                await response(scope, wrapped_receive, send)
                response_sent.set()
                recv_stream.close()
        if app_exc is not None and not exception_already_raised:
            raise app_exc

    return __call__
