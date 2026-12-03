# SPDX-License-Identifier: MIT
"""A simulated prefill-decode deployment's hand-off of a prompt's token ids.

A prefill server's response carries its prompt's token ids, and the router
puts them in decode's request as ``kv_transfer_params["prompt_token_ids"]``,
where its cache-aware decode policy reads them. The prefill frontend writes
them with ``JSONResponse.render``; the decode frontend reads them with
``Request.json`` and checks them in `resolve_prompt_token_ids`. In a simulated
server each runs while its LP's clock stands still and every other LP waits
on its wall time: the standard library's JSON and pydantic held 14.4% of the
8P16D C1228 sim's critical path (jgong5/ATOM#4114).

`install` does the same work through msgspec, and keeps every byte and verdict:

- A decode frontend's request body that msgspec decodes is that decoding,
  which for every body it decodes is ``json.loads``'s; ``json.loads`` reads or
  refuses any other. A relayed body is decoded once: the decoding
  `atom.utils.compass_loop.HttpChannel` made of it to read its stamp
  (`atom.compass.carriers.decode_relayed`) comes in the request's scope, and
  the first reading of the same bytes takes it. A list of ids msgspec takes as
  non-negative ints is those ints, as pydantic returns them; pydantic coerces
  or refuses any other.
- That decoding holds a ``kv_transfer_params["prompt_token_ids"]`` list as a
  tuple of its items. Starlette keeps a request's decoding until its response
  ends, so an in-flight stream holds its prompt's ids all along, and every
  full collection of the cyclic garbage collector walked each id of a list;
  a tuple of ints leaves the collector's tracking at the first collection
  that meets it. No reader of the decoding mutates the ids, and only
  `resolve_prompt_token_ids` tells a tuple from a list, in its check, which
  takes the tuple as the list it was; JSON writes a tuple as that list.
- A prefill frontend reads its request bodies, each a conversation of about
  0.5 MB of messages at 110k prompt tokens, as decode's are read, and holds
  their ids as they are.
- A prefill frontend's response whose top-level ``prompt_token_ids`` holds
  ints alone is the original rendering of the rest with msgspec's text of
  them in their place; the original renders any other.

What a run is charged is unchanged: no charge reads the wall time these take.

In a run whose run file sets ``ids_by_ref``, the prefill side hands ids that
are non-negative ints within 64 bits to decode by reference: it writes them
to a file in the run's directory (`atom.compass.run.ids_dir`) as the buffer
of an array of unsigned ints, 32 bits each where they fit and else 64, after
a header naming which (`_keep`), and puts ``[REF, pid, n, bytes]`` in their
place, the file's name and the bytes of the ids' text, which the router
carries as it carries the ids. The bytes are counted from the ids' digits,
as many as their JSON text holds, and not by writing it (`_packed`). The
decode side puts the same ids back, as the tuple it holds ids in, removes the
file and skips their check, so a reference is read once (`_take`). Every count
of a body's bytes adds what its reference stands for (`inline_extra`): a run
is charged as with the ids inline, and only the wall time of writing, carrying
and reading them goes. Without the key every id goes inline, and a decode side
refuses a reference. A file the directory has no room for, as on docker's
64 MB ``/dev/shm`` once full, is not left there: its ids go inline, as without
the key, and the next hand-off tries a file again.
"""

import array
import collections
import contextlib
import errno
import functools
import itertools
import os
from typing import Annotated

import msgspec
import numpy as np

from atom.compass.carriers import JSON_DECODER, RELAYED_JSON

#: The response key whose integers the prefill side writes with msgspec.
KEY = "prompt_token_ids"
#: Takes the integers' place while the original renders the rest.
_STAND_IN = "\0compass:prompt_token_ids\0"
#: The attribute marking a function this module installed.
_INSTALLED = "compass_handoff"
_IDS = list[Annotated[int, msgspec.Meta(ge=0)]]
_ENCODE = msgspec.json.Encoder()

#: The run's directory through which ids go by reference, which `install`
#: sets (`atom.compass.run.ids_dir`); None for none.
_DIR: str | None = None
#: Whether this process reads a hand-off: a decode side's, which `install` sets.
_TAKING = False
#: A reference's first item: no id, so a decode side reading ids inline refuses it.
REF = "compass:ids"
#: The array typecodes a hand-off's file holds ids in, the first that holds
#: them all: unsigned, 32 and 64 bits.
_CODES = ("I", "Q")
#: A file's header, its ids' typecode padded to 8 bytes, which keeps the ids
#: after it aligned.
_HEAD = 8
_HEADS = {code: code.encode().ljust(_HEAD, b"\0") for code in _CODES}
_FILES = itertools.count()
_KEY_TEXT = b'"' + KEY.encode() + b'":'
#: A reference's start, as msgspec and the router write it.
_PATTERN = _KEY_TEXT + _ENCODE.encode([REF])[:-1] + b","
#: Ids read back from a file, by the `id` of the tuple `_take` put in their
#: place: that tuple and the list it was made of, held until `CheckedIds`
#: takes the list.
_READ_BACK: collections.OrderedDict = collections.OrderedDict()
_READ_BACK_HELD = 64


def inline_extra(body: bytes) -> int:
    """The bytes the ids `body`'s hand-off reference stands for would add to
    it inline, less the reference's own; 0 for a body with none, as with ids
    by reference off. A body with two is refused."""
    if _DIR is None or (k := body.find(_PATTERN)) < 0:
        return 0
    if body.find(_PATTERN, k + 1) >= 0:
        raise ValueError("a body carries two hand-off references")
    start = k + len(_KEY_TEXT)
    end = body.index(b"]", start) + 1
    return _checked(JSON_DECODER.decode(body[start:end]))[3] - (end - start)


def _checked(ref: list) -> list:
    """`ref`, a list whose first item is `REF`, refused unless it is a reference."""
    if len(ref) != 4 or not all(type(v) is int and v >= 0 for v in ref[1:]):
        raise ValueError(f"a malformed hand-off reference {ref!r}")
    return ref


def _packed(ints: list) -> tuple[array.array, int] | None:
    """`ints`, a list of ints, as an array of the first of `_CODES` that holds
    them, each read once in C, and the bytes of their JSON text as msgspec
    writes it, counted from their digits; None for ints below 0 or past 64
    bits, which go inline."""
    for code in _CODES:
        arr = array.array(code)
        try:
            arr.fromlist(ints)  # twice as fast as array.array(code, ints)
        except OverflowError:
            continue
        u = np.frombuffer(arr, dtype=f"u{arr.itemsize}")
        # Each id has a digit, and one more for each power of ten it reaches.
        top, more, power = int(u.max()), 0, 10
        while power <= top:
            more += int(np.count_nonzero(u >= power))
            power *= 10
        # "[", the digits, a comma between each two ids, "]"
        return arr, 2 * len(ints) + 1 + more
    return None


def _keep(arr: array.array, nbytes: int) -> bytes | None:
    """Write `arr`, a hand-off's ids, to a file, its buffer after the header
    naming its typecode, and return the text of the reference that takes the
    place of their text, `nbytes` bytes; None, with no file left, where the
    directory has no room for it."""
    pid, n = os.getpid(), next(_FILES)
    path = f"{_DIR}/{pid}_{n}"
    try:
        with open(path, "wb") as f:
            f.write(_HEADS[arr.typecode])
            f.write(arr)
    except OSError as e:
        if e.errno != errno.ENOSPC:
            raise
        with contextlib.suppress(FileNotFoundError):
            os.unlink(path)
        return None
    return _ENCODE.encode([REF, pid, n, nbytes])


def _take(doc, body: bytes) -> None:
    """Put back in `doc`, `body`'s decoding, the ids its hand-off reference
    stands for, as the tuple `_held` makes of ids inline, and remove their
    file. The list the tuple is made of waits in `_READ_BACK` for
    `CheckedIds`, which hands it on in place of a copy."""
    kv = doc.get("kv_transfer_params") if type(doc) is dict else None
    ref = kv.get(KEY) if type(kv) is dict else None
    if type(ref) is not list or not ref or ref[0] != REF:
        return
    _checked(ref)
    # From the end, where a router writes kv_transfer_params, so a body of
    # about 0.5 MB of messages is not searched again after `inline_extra`.
    if body.rfind(_PATTERN) < 0:  # its bytes would be counted short
        raise ValueError(f"a hand-off reference {ref} in a body not written compactly")
    path = f"{_DIR}/{ref[1]}_{ref[2]}"
    try:
        with open(path, "rb") as f:
            data = f.read()
    except FileNotFoundError:
        raise ValueError(
            f"no ids for hand-off reference {ref}: it was read already, or "
            f"written to another directory than {_DIR}"
        ) from None
    os.unlink(path)
    code = data[:1].decode("latin-1")
    try:
        if data[:_HEAD] != _HEADS.get(code):
            raise TypeError
        read = memoryview(data)[_HEAD:].cast(code).tolist()
    except TypeError:
        raise ValueError(f"the file of hand-off reference {ref} holds no ids") from None
    ids = kv[KEY] = tuple(read)
    _READ_BACK[id(ids)] = (ids, read)
    while len(_READ_BACK) > _READ_BACK_HELD:
        _READ_BACK.popitem(last=False)


def install(side: str | None, ids_dir: str | None = None) -> None:
    """Install the decode side's reading of the hand-off (``D``) or the
    prefill side's writing of it (``P``), once a process; nothing for any
    other side. With `ids_dir`, the run's directory, which its authority
    made, ids go by reference through it. Either side reads its request
    bodies with msgspec (`_reading`)."""
    global _DIR, _TAKING
    if ids_dir is not None and not os.path.isdir(ids_dir):
        raise ValueError(
            f"the run's ids directory {ids_dir} is missing: the run's authority "
            "makes it on its own host, and a prefill or decode frontend of the "
            "run with ids_by_ref runs on that host"
        )
    _DIR, _TAKING = ids_dir, side == "D"
    if side == "D":
        from starlette.requests import Request

        from atom.entrypoints.openai import protocol

        _once(Request, "json", _reading)
        if not isinstance(protocol._PROMPT_TOKEN_IDS_ADAPTER, CheckedIds):
            protocol._PROMPT_TOKEN_IDS_ADAPTER = CheckedIds(
                protocol._PROMPT_TOKEN_IDS_ADAPTER
            )
    elif side == "P":
        from starlette.requests import Request
        from starlette.responses import JSONResponse

        _once(Request, "json", _reading)
        _once(JSONResponse, "render", _writing)


def _once(owner, name: str, wrapper) -> None:
    """Replace `owner`'s `name` with `wrapper` of it, unless this did already."""
    current = getattr(owner, name)
    if not getattr(current, _INSTALLED, False):
        wrapped = wrapper(current)
        setattr(wrapped, _INSTALLED, True)
        setattr(owner, name, wrapped)


def _reading(json_of):
    """`json_of`, Starlette's ``Request.json``, with a body msgspec decodes
    taken as that decoding: for a relayed body, the one its scope hands on
    under `RELAYED_JSON`, taken once and for the same bytes. The ids a hand-off
    reference in it stands for take its place, and its ids are held as
    `_held` holds them, on a decode side."""

    @functools.wraps(json_of)
    async def json(request):
        if not hasattr(request, "_json"):
            body = await request.body()
            relayed = request.scope.pop(RELAYED_JSON, None)
            if relayed is not None and relayed[0] == body:
                request._json = relayed[1]
            elif (held := _read(body)) is not None:
                request._json = held[0]
            if _TAKING and hasattr(request, "_json"):
                if _DIR is not None:
                    _take(request._json, body)
                _held(request._json)
        return await json_of(request)

    return json


def _read(body: bytes) -> list | None:
    """A list holding `body`'s decoding by msgspec; None for a body it refuses,
    which ``json.loads`` reads or refuses as it always has. Alone, msgspec
    decodes a body nested one level deeper than ``json.loads`` does."""
    with contextlib.suppress(msgspec.DecodeError, ValueError, RecursionError):
        held = JSON_DECODER.decode(b"".join((b"[", body, b"]")))
        if len(held) == 1:  # else `body` is no one JSON value, as ``1,2`` is not
            return held
    return None


def _held(doc):
    """`doc` with the list its ``kv_transfer_params`` holds under `KEY`, where
    it holds one, as a tuple of the same items: a request holds its decoding
    while its response streams, and the collector walks a list on every full
    collection but stops tracking a tuple of ints. In place, as `HttpChannel`
    holds a relayed body's decoding while it serves the request."""
    params = doc.get("kv_transfer_params") if type(doc) is dict else None
    ids = params.get(KEY) if type(params) is dict else None
    if type(ids) is list:
        params[KEY] = tuple(ids)
    return doc


class CheckedIds:
    """`adapter`, a pydantic ``TypeAdapter`` of a list of non-negative ints,
    taking a list that msgspec checks as one: strict, so a bool, a float or a
    string goes to `adapter`, which coerces or refuses it as before. A tuple
    is the list `_held` made one of, and is taken as that list; ids read back
    from a hand-off reference's file are taken once as the list `_take` read,
    not checked again."""

    def __init__(self, adapter) -> None:
        self.adapter = adapter

    def validate_python(self, ids, *args, **kwargs):
        if type(ids) in (list, tuple) and not args and not kwargs:
            held = _READ_BACK.pop(id(ids), None)
            if held is not None and held[0] is ids:
                return held[1]
            with contextlib.suppress(msgspec.ValidationError):
                return msgspec.convert(ids, _IDS)
            if type(ids) is tuple:
                ids = list(ids)
        return self.adapter.validate_python(ids, *args, **kwargs)


def _writing(render):
    """`render`, Starlette's ``JSONResponse.render``, writing a dict's
    top-level `KEY` list with msgspec where it holds ints alone, by reference
    where it holds ids that may go so, at least one and each an int of at
    least 0 within 64 bits, whose text is then never written."""
    stand_in = None  # render's text of `_STAND_IN`, the same for every response

    @functools.wraps(render)
    def write(response, content):
        nonlocal stand_in
        ids = content.get(KEY) if type(content) is dict else None
        if type(ids) is list:
            # Ints alone are written alike; anything else, render writes or
            # refuses as it always has.
            try:
                ints = msgspec.convert(ids, list[int])
            except ValueError:  # msgspec.ValidationError among them
                ints = None
            packed = _packed(ints) if ints and _DIR is not None else None
            text = None
            if ints is not None and packed is None:
                with contextlib.suppress(ValueError):
                    text = _ENCODE.encode(ints)
            if packed is not None or text is not None:
                if stand_in is None:
                    stand_in = render(response, _STAND_IN)
                rest = render(response, {**content, KEY: _STAND_IN})
                if rest.count(stand_in) == 1:
                    if packed is not None:
                        text = _keep(*packed) or _ENCODE.encode(ints)
                    return rest.replace(stand_in, text)
        return render(response, content)

    return write
