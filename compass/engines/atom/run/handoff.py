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
  `compass.core.loop.HttpChannel` made of it to read its stamp
  (`compass.core.carriers.decode_relayed`) comes in the request's scope, and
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
to a file in the run's directory (`compass.engines.atom.run.ids_dir`) as the buffer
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

With the key, a prompt's ids also stay one int32 buffer from prefill's
Sequence to decode's, never a Python list. ATOM's ``generate_async`` would copy
its Sequence's ids into a list for the response, which pydantic then dumps;
`install` wraps it, in the API server's own namespace, to ask for none and lend
`_writing` the Sequence's ``array("i")`` by the request's id, the response's
(`_lending`). Ids that are all at least 0 are the buffer of the same ``"I"``
array, which `_keep` writes as it is; any other go as the list ATOM made of
them. The decode side reads ids that fit an int32 back into an ``array("i")``,
which the collector does not track either and the engine's Sequence copies in
one go, and any other as the tuple it holds ids inline in; so does a request
that also names its ids at the top level, which ATOM compares as a list.
"""

import array
import collections
import contextlib
import contextvars
import errno
import functools
import itertools
import os
import sys
from typing import Annotated

import msgspec
import numpy as np

from compass.core.carriers import JSON_DECODER, RELAYED_JSON

#: The response key whose integers the prefill side writes with msgspec.
KEY = "prompt_token_ids"
#: Takes the integers' place while the original renders the rest.
_STAND_IN = "\0compass:prompt_token_ids\0"
#: The attribute marking a function this module installed.
_INSTALLED = "compass_handoff"
_IDS = list[Annotated[int, msgspec.Meta(ge=0)]]
_ENCODE = msgspec.json.Encoder()

#: The run's directory through which ids go by reference, which `install`
#: sets (`compass.engines.atom.run.ids_dir`); None for none.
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
#: ATOM's API server, whose ``generate_async`` the prefill side wraps.
SERVER = "atom.entrypoints.openai.api_server"
#: The list `_lending` gives the ``generate_async`` it runs, into which
#: ``_submit_engine_requests`` puts the Sequences it submits in the same task.
_SUBMITTED: contextvars.ContextVar = contextvars.ContextVar(
    "compass_submitted", default=None
)
#: A prefill response's ids, its Sequence's ``array("i")``, by the response's
#: id, from `_lending` until `_writing` writes them; a response that failed
#: between the two leaves its ids until they are the oldest of more than
#: `_LENT_HELD`.
_LENT: collections.OrderedDict = collections.OrderedDict()
_LENT_HELD = 4096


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


def reference_ids(ref: list) -> int:
    """The number of ids hand-off reference `ref` stands for: its file's
    bytes past the header over the size of the typecode the header names,
    read while the file is there, before the decode side takes it (`_take`)."""
    _checked(ref)
    with open(f"{_DIR}/{ref[1]}_{ref[2]}", "rb") as f:
        head = f.read(_HEAD)
        size = os.fstat(f.fileno()).st_size
    code = head[:1].decode("latin-1")
    if head != _HEADS.get(code):
        raise ValueError(f"the file of hand-off reference {ref} holds no ids")
    return (size - _HEAD) // array.array(code).itemsize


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
        return arr, _text_bytes(np.frombuffer(arr, dtype=f"u{arr.itemsize}"))
    return None


def _packed_lent(ids) -> tuple[array.array, int] | None:
    """`ids`, a Sequence's prompt ids `_lending` lent, as `_packed` packs
    their list: an ``array("i")`` of ids at least 0, itself, whose buffer is
    that of the same ids as ``"I"``; None for no ids, a negative one or any
    other type, which go as their list."""
    if type(ids) is not array.array or ids.typecode != "i" or not ids:
        return None
    u = np.frombuffer(ids, dtype=np.int32)
    return (ids, _text_bytes(u)) if u.min() >= 0 else None


def _text_bytes(u: np.ndarray) -> int:
    """The bytes of the JSON text msgspec writes of `u`, ints of at least 0,
    counted from their digits."""
    # Each id has a digit, and one more for each power of ten it reaches.
    top, more, power = int(u.max()), 0, 10
    while power <= top:
        more += int(np.count_nonzero(u >= power))
        power *= 10
    # "[", the digits, a comma between each two ids, "]"
    return 2 * len(u) + 1 + more


def _keep(arr: array.array, nbytes: int) -> bytes | None:
    """Write `arr`, a hand-off's ids, to a file, its buffer after the header
    naming its typecode, and return the text of the reference that takes the
    place of their text, `nbytes` bytes; None, with no file left, where the
    directory has no room for it."""
    pid, n = os.getpid(), next(_FILES)
    path = f"{_DIR}/{pid}_{n}"
    try:
        with open(path, "wb") as f:
            # An int32 array of ids at least 0 is the uint32 array of them.
            f.write(_HEADS["I" if arr.typecode == "i" else arr.typecode])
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
    stands for, and remove their file: ids that fit an int32 as one
    ``array("i")``, unless `doc` also names ids at the top level, and any
    other as the tuple `_held` makes of ids inline. What `CheckedIds` hands
    on in place of a copy, the array or the list the tuple is made of, waits
    in `_READ_BACK`."""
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
    code, raw = data[:1].decode("latin-1"), memoryview(data)[_HEAD:]
    try:
        if data[:_HEAD] != _HEADS.get(code):
            raise TypeError
        view = raw.cast(code)
    except TypeError:
        raise ValueError(f"the file of hand-off reference {ref} holds no ids") from None
    # ATOM compares ids named at the top level too with these, as lists.
    if (
        code == "I"
        and doc.get(KEY) is None
        and len(view)
        and np.frombuffer(view, dtype=np.int32).min() >= 0
    ):
        handed = ids = array.array("i")
        ids.frombytes(raw)
    else:
        handed = view.tolist()
        ids = tuple(handed)
    kv[KEY] = ids
    _READ_BACK[id(ids)] = (ids, handed)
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
        if ids_dir is not None:
            for server in _servers():
                _once(server, "_submit_engine_requests", _submitting)
                _once(server, "generate_async", _lending)


def _servers() -> list:
    """ATOM's API server modules in this process: run as ``__main__``
    (``python -m``, `compass.engines.atom.drive.on_arch`), imported, or both."""
    found = {}
    for mod in (sys.modules.get("__main__"), sys.modules.get(SERVER)):
        if getattr(getattr(mod, "__spec__", None), "name", None) == SERVER:
            found[id(mod)] = mod
    return list(found.values())


def _submitting(submit):
    """``_submit_engine_requests``, putting the Sequences it submits where the
    `_lending` ``generate_async`` that runs it in the same task looks."""

    @functools.wraps(submit)
    async def _submit_engine_requests(seqs):
        if (submitted := _SUBMITTED.get()) is not None:
            submitted.extend(seqs)
        return await submit(seqs)

    return _submit_engine_requests


def _lending(generate):
    """``generate_async`` asked by keyword for its prompt's ids, as ATOM's
    routes ask, asked for none: its Sequence's ``array("i")`` of them is lent
    to `_writing` by the request's id, its response's, so no list of them is
    made and pydantic dumps none."""

    @functools.wraps(generate)
    async def generate_async(
        prompt_or_tokens, sampling_params, request_id, *args, **kwargs
    ):
        if _DIR is None or args or not kwargs.get("return_token_ids"):
            async for out in generate(
                prompt_or_tokens, sampling_params, request_id, *args, **kwargs
            ):
                yield out
            return
        submitted = []
        _SUBMITTED.set(submitted)
        kwargs["return_token_ids"] = False
        async for out in generate(
            prompt_or_tokens, sampling_params, request_id, **kwargs
        ):
            if len(submitted) != 1:  # its response would go without its ids
                raise RuntimeError(
                    f"generate_async submitted {len(submitted)} sequences for "
                    f"request {request_id}, and lends the ids of one"
                )
            _LENT[request_id] = submitted.pop().prompt_token_ids
            while len(_LENT) > _LENT_HELD:
                _LENT.popitem(last=False)
            yield out

    return generate_async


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
    from a hand-off reference's file are taken once as the array or the list
    `_take` read, not checked again, and after that as their list."""

    def __init__(self, adapter) -> None:
        self.adapter = adapter

    def validate_python(self, ids, *args, **kwargs):
        if type(ids) in (list, tuple, array.array) and not args and not kwargs:
            held = _READ_BACK.pop(id(ids), None)
            if held is not None and held[0] is ids:
                return held[1]
            if type(ids) is array.array:
                ids = ids.tolist()
            with contextlib.suppress(msgspec.ValidationError):
                return msgspec.convert(ids, _IDS)
            if type(ids) is tuple:
                ids = list(ids)
        return self.adapter.validate_python(ids, *args, **kwargs)


def _writing(render):
    """`render`, Starlette's ``JSONResponse.render``, writing a dict's
    top-level `KEY` list with msgspec where it holds ints alone, by reference
    where it holds ids that may go so, at least one and each an int of at
    least 0 within 64 bits, whose text is then never written. A `KEY` of None
    in the response whose ids `_lending` lent, by its ``id``, is written as
    those ids."""
    stand_in = None  # render's text of `_STAND_IN`, the same for every response

    @functools.wraps(render)
    def write(response, content):
        nonlocal stand_in
        ids = content.get(KEY) if type(content) is dict else None
        packed = text = None
        if ids is None and _LENT and type(content) is dict and KEY in content:
            lent = _LENT.pop(content.get("id"), None)
            if lent is not None:
                packed = _packed_lent(lent) if _DIR is not None else None
                # Where it cannot go as it is, as the list ATOM made of it.
                ids = lent if packed is not None else list(lent)
                content = {**content, KEY: ids}
        if type(ids) is list:
            # Ints alone are written alike; anything else, render writes or
            # refuses as it always has.
            try:
                ints = msgspec.convert(ids, list[int])
            except ValueError:  # msgspec.ValidationError among them
                ints = None
            packed = _packed(ints) if ints and _DIR is not None else None
            if ints is not None and packed is None:
                with contextlib.suppress(ValueError):
                    text = _ENCODE.encode(ints)
        if packed is not None or text is not None:
            if stand_in is None:
                stand_in = render(response, _STAND_IN)
            rest = render(response, {**content, KEY: _STAND_IN})
            if rest.count(stand_in) == 1:
                if packed is not None:
                    text = _keep(*packed) or _ENCODE.encode(packed[0].tolist())
                return rest.replace(stand_in, text)
        if type(ids) is array.array:
            content = {**content, KEY: ids.tolist()}
        return render(response, content)

    return write
