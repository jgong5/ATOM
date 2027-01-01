# SPDX-License-Identifier: MIT
"""A prompt's ids handed from a simulated prefill frontend to decode by
reference (`compass.engines.atom.run.handoff`, the run file's ``ids_by_ref``).

Prefill's response, rendered as its server renders it, carries a reference
in place of the ids and leaves them in a file; ATOM's chat endpoint on
decode's side resolves the same ids from it and removes the file, so a
reference is read once, and a streaming request holds them as one int32
array, which the engine is handed. Through ATOM's own prefill routes, the
ids go from the Sequence to the file as that array, never a list, and the
response and the file are the bytes ATOM's list of them makes, concurrent
requests and fallbacks included. Every count of a body's bytes sees the ids
inline: the relay service prefill stamps on its response, and decode's
intake charges and turn order behind `HttpChannel` in its run. Ids that are
not non-negative ints within 64 bits go inline, and with no directory
nothing changes. `compass run --ids-by-ref` writes the key, which only a
prefill-decode run that relays prefill's reply to decode takes, not one under
a chunked transfer; its authority makes the run's directory for the run and
removes it after.

Writing the file as an array and counting the ids' text from their digits
changes no byte: prefill's response is the inline one with the reference in
the ids' text's place, naming that text's bytes, ids go by reference exactly
where the msgpack file this replaced took them, and decode holds and hands
on the same ints.
"""

import array
import asyncio
import collections
import dataclasses
import enum
import importlib.util
import inspect
import itertools
import json
import os
import random
import sys
import time
import types
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated

import httpx
import msgspec
import numpy as np
import pytest
import starlette.requests
import test_fe_gc_hold as gc_hold
from starlette.responses import JSONResponse
from test_drive_runfile import build
from test_fe_decode_once import RELAY, _posted
from test_fe_gc_hold import IDS, KV, server  # noqa: F401  the fixture
from test_handoff_codec import (
    LONG,
    _client,
    _hand_off,
    _response,
    pristine,  # noqa: F401  the fixture
)
from test_pd_relay_term import stamped
from test_pd_slice import PD
from test_stream_events import TABLE
from test_vertical_slice import _run_file

from atom.entrypoints.openai import (
    api_server,
    protocol,
    serving_chat,
    serving_completion,
)
from atom.model_engine.sequence import Sequence, new_token_ids
from compass.core import carriers, clock_transport
from compass.core import loop as compass_loop
from compass.core import runtime as clock
from compass.core.clock import LpId
from compass.core.loop import HttpChannel
from compass.core.recording import RecordingAuthority
from compass.core.runtime import LPRuntime
from compass.engines.atom import run as compass_run
from compass.engines.atom.run import handoff
from compass.pricing.step.step_stub import Coefficients
from tests.compass.test_compass_event_loop import _relayed_to_decode

JSON = {"content-type": "application/json"}


@pytest.fixture
def by_ref(pristine, monkeypatch, tmp_path):  # noqa: F811
    """Both sides installed, ids by reference through `tmp_path`."""
    monkeypatch.setattr(handoff, "_DIR", None)
    monkeypatch.setattr(handoff, "_READ_BACK", collections.OrderedDict())
    handoff.install("P", str(tmp_path))
    handoff.install("D", str(tmp_path))
    return tmp_path


def _text(ids) -> str:
    return json.dumps(ids, separators=(",", ":"))


def _prefill(ids) -> tuple[bytes, list]:
    """Prefill's response for `ids`, and what it carries in their place."""
    body = JSONResponse(_response(ids)).body
    return body, json.loads(body)[handoff.KEY]


def test_decode_takes_the_ids_prefill_handed_by_reference_and_removes_their_file(
    by_ref,
):
    _, ref = _prefill(LONG)
    assert ref[0] == handoff.REF and len(os.listdir(by_ref)) == 1
    reply = _client().post(
        "/v1/chat/completions", content=_hand_off(_text(ref)), headers=JSON
    )
    assert reply.json() == {"ids": LONG}
    # Their check skipped: the ids read back were taken as they are.
    assert os.listdir(by_ref) == [] and not handoff._READ_BACK


def test_a_reference_is_read_once_and_a_malformed_or_second_one_is_refused(by_ref):
    _, ref = _prefill(LONG)
    client, body = _client(), _hand_off(_text(ref))
    assert client.post("/v1/chat/completions", content=body, headers=JSON).json() == {
        "ids": LONG
    }
    again = client.post("/v1/chat/completions", content=body, headers=JSON)
    assert again.status_code == 400
    with pytest.raises(ValueError, match="read already"):
        handoff._take(json.loads(body), body)
    # Its fields name the file to read and remove: only ints are taken.
    bad = _hand_off(_text([handoff.REF, "../x", 0, 5]))
    with pytest.raises(ValueError, match="malformed"):
        handoff._take(json.loads(bad), bad)
    with pytest.raises(ValueError, match="two hand-off references"):
        handoff.inline_extra(_hand_off(_text(ref), f'"prompt_token_ids":{_text(ref)}'))


def test_a_prefill_response_and_its_relay_service_count_the_ids_inline(
    by_ref, monkeypatch
):
    body, _ = _prefill(LONG)
    monkeypatch.setattr(handoff, "_DIR", None)
    inline, _ = _prefill(LONG)
    monkeypatch.setattr(handoff, "_DIR", str(by_ref))
    assert len(body) < len(inline) // 100
    assert len(body) + handoff.inline_extra(body) == len(inline)
    relay = (1.5e-3, 1e-6, 2e-3)
    service = [
        carriers.relay_carried(stamped(b, relay, 4000)[1])[1] for b in (body, inline)
    ]
    assert service[0] == service[1] > 0


def test_decode_s_intake_and_turn_order_count_a_reference_s_ids_inline(
    by_ref, monkeypatch
):
    """Two hand-offs relayed at one instant, 60,000 ids by reference and
    1,000 inline: counted inline, the first body is the longer, so it takes
    the second turn, and each intake is charged for its bytes inline. Each
    body is decoded once: the app takes the decoding its stamp was read from.
    Both come on connections the router kept open, which are read at once."""
    monkeypatch.setattr(compass_loop.RouterPool, "take", lambda *_: (False, 0))
    intake = (1e-4, 1e-8, 1e-4)
    monkeypatch.delenv(compass_run.ENV, raising=False)
    monkeypatch.setattr(compass_run, "http_intake", lambda: intake)
    monkeypatch.setattr(
        compass_run, "http_intake_bytes", lambda: lambda n: intake[1] * n
    )
    charged, charge = [], compass_loop.charge
    monkeypatch.setattr(
        compass_loop, "charge", lambda d: charged.append(d) or charge(d)
    )
    lookahead = TABLE.lookahead(RELAY)

    def relayed(texts):
        return [
            carriers.with_relay_stamp(_hand_off(t), lambda k=k: (lookahead, k), None)
            for k, t in enumerate(texts)
        ]

    short = _text(LONG[:1000])
    inline = relayed([_text(LONG), short])
    bodies = relayed([_text(_prefill(LONG)[1]), short])
    decoded = []  # the bytes of each decode

    def sized(decode):
        return lambda b: decoded.append(len(b)) or decode(b)

    decoder = SimpleNamespace(decode=sized(carriers.JSON_DECODER.decode))
    monkeypatch.setattr(carriers, "JSON_DECODER", decoder)
    monkeypatch.setattr(handoff, "JSON_DECODER", decoder)
    monkeypatch.setattr(
        starlette.requests, "json", SimpleNamespace(loads=sized(json.loads))
    )
    channel = HttpChannel(_client().app, lambda scope: None)
    replies, _ = _relayed_to_decode(
        [0.0] * len(bodies), lambda k, _: bodies[k], partial(_posted, channel)
    )
    assert replies == [(200, {"ids": LONG}), (200, {"ids": LONG[:1000]})]
    fixed, per_byte, _ = intake
    assert charged == [pytest.approx(fixed + per_byte * len(b)) for b in inline[::-1]]
    # Beside a reference's own few bytes, which `inline_extra` decodes.
    assert sorted(n for n in decoded if n > 100) == sorted(map(len, bodies))


@pytest.mark.parametrize("ids", [[5, -1], [True, 2], [1.0, 2], [2**64, 1], []])
def test_ids_other_than_non_negative_64_bit_ints_go_inline_as_before(
    by_ref, monkeypatch, ids
):
    content = {**_response([1]), handoff.KEY: ids}
    body = JSONResponse(content).body
    assert os.listdir(by_ref) == [] and handoff.inline_extra(body) == 0
    monkeypatch.setattr(handoff, "_DIR", None)
    assert JSONResponse(content).body == body


class _Id(enum.IntEnum):
    SEVEN = 7


class _Int(int):
    pass


#: Each count of digits at its first and last id, and 32 bits' edges.
EDGES = sorted(
    {0, 1, 2**31 - 1, 2**31, 2**32 - 1}
    | {v for k in range(1, 10) for v in (10**k - 1, 10**k)}
)
#: Past 32 bits, to 64 bits' last.
WIDE = [2**32, 10**12, 10**19 - 1, 10**19, 2**64 - 1]
_VOCAB = random.Random(4216)
HANDED = {
    "60k in a row": LONG,
    "110k of a vocabulary": [_VOCAB.randrange(129_280) for _ in range(110_000)],
    "digit edges": EDGES,
    "past 32 bits": EDGES + WIDE,
    "one zero": [0],
    "64 bits' last": [2**64 - 1],
    "repeats": [3, 3, 0, 0, 3],
}


def _went_by_ref_before(ids) -> bool:
    """Whether the msgpack writer this one replaced handed `ids` by
    reference: a list msgspec checked as ints of at least 0, not empty, each
    within the 64 bits msgpack writes."""
    try:
        checked = msgspec.convert(ids, list[Annotated[int, msgspec.Meta(ge=0)]])
    except msgspec.ValidationError:
        return False
    return bool(checked) and max(checked) < 2**64


def _inline(content, by_ref, monkeypatch) -> bytes:
    """`content` rendered with ids by reference off."""
    monkeypatch.setattr(handoff, "_DIR", None)
    try:
        return JSONResponse(content).body
    finally:
        monkeypatch.setattr(handoff, "_DIR", str(by_ref))


@pytest.mark.parametrize("ids", HANDED.values(), ids=HANDED)
def test_a_reference_stands_for_the_bytes_of_its_ids_text_and_decode_takes_them_back(
    by_ref, monkeypatch, ids
):
    """Prefill's response is the inline one with the reference in place of
    the ids' text, naming its bytes; every count of a body's bytes, prefill's
    relay service and decode's intake and turn order, sees the same bytes as
    inline; decode holds the same ints as a tuple and hands the engine them
    as a list."""
    content = {**_response([1]), handoff.KEY: ids}
    body = JSONResponse(content).body
    ref = json.loads(body)[handoff.KEY]
    text = msgspec.json.encode(ids)
    assert ref[0] == handoff.REF and ref[1] == os.getpid() and ref[3] == len(text)
    inline = _inline(content, by_ref, monkeypatch)
    key = b'"' + handoff.KEY.encode() + b'":'
    assert inline.count(key + text) == 1
    assert body == inline.replace(key + text, key + _text(ref).encode())
    assert len(body) + handoff.inline_extra(body) == len(inline)
    # The router's request to decode, as it carries the reference.
    request = _hand_off(_text(ref))
    assert len(request) + handoff.inline_extra(request) == len(_hand_off(_text(ids)))
    doc = json.loads(request)
    handoff._take(doc, request)
    held = doc["kv_transfer_params"][handoff.KEY]
    # One int32 buffer where every id fits, else the untracked tuple.
    fits = max(ids) < 2**31
    assert type(held) is (array.array if fits else tuple) and list(held) == ids
    assert {type(i) for i in held} == {int}
    adapter = protocol._PROMPT_TOKEN_IDS_ADAPTER
    assert isinstance(adapter, handoff.CheckedIds)
    taken = adapter.validate_python(held)
    if fits:
        assert taken is held
    else:
        assert type(taken) is list and taken == ids
        assert {type(i) for i in taken} == {int}
    assert os.listdir(by_ref) == [] and not handoff._READ_BACK
    # Taken once; checked again as any list of ids is.
    assert adapter.validate_python(held) == ids


@pytest.mark.parametrize("ids", HANDED.values(), ids=HANDED)
def test_a_reference_s_file_holds_each_id_once_in_32_bits_where_all_fit(by_ref, ids):
    JSONResponse({**_response([1]), handoff.KEY: ids})
    (name,) = os.listdir(by_ref)
    width = 4 if max(ids) < 2**32 else 8
    head = (b"I" if width == 4 else b"Q").ljust(handoff._HEAD, b"\0")
    data = (by_ref / name).read_bytes()
    assert data[: handoff._HEAD] == head
    assert len(data) == handoff._HEAD + width * len(ids)
    dtype = np.uint32 if width == 4 else np.uint64
    assert np.frombuffer(data, dtype, offset=handoff._HEAD).tolist() == ids


@pytest.mark.parametrize(
    "ids",
    [
        [5, -1],
        [True, 2],
        [1, False],
        [1.0, 2],
        [2**64, 1],
        [2**64 - 1, 1],
        [],
        [_Id.SEVEN, 3],
        [_Int(7), 3],
        [np.int64(3), 2],
        [np.uint32(3)],
        [[1], 2],
        ["3", 2],
        [None],
    ],
    ids=repr,
)
def test_ids_go_by_reference_exactly_where_they_went_before(by_ref, monkeypatch, ids):
    """By reference where the msgpack writer this replaced sent them, as the
    ints msgspec checked them as; anything else renders, or is refused, as
    with ids by reference off."""
    content = {**_response([1]), handoff.KEY: ids}

    def rendered():
        try:
            return JSONResponse(content).body
        except (TypeError, ValueError) as e:
            return f"{type(e).__name__}: {e}"

    body = rendered()
    monkeypatch.setattr(handoff, "_DIR", None)
    inline = rendered()
    monkeypatch.setattr(handoff, "_DIR", str(by_ref))
    went = bool(os.listdir(by_ref))
    assert went == _went_by_ref_before(ids)
    if not went:
        assert body == inline
        return
    ints = [int(i) for i in ids]
    ref = json.loads(body)[handoff.KEY]
    text = msgspec.json.encode(ints)
    key = b'"' + handoff.KEY.encode() + b'":'
    assert ref[3] == len(text)
    assert body == inline.replace(key + text, key + _text(ref).encode())
    request = _hand_off(_text(ref))
    doc = json.loads(request)
    handoff._take(doc, request)
    held = doc["kv_transfer_params"][handoff.KEY]
    assert list(held) == ints and {type(i) for i in held} == {int}


def test_the_bytes_of_ids_text_are_counted_from_their_digits_as_msgspec_writes_them():
    rng = random.Random(4196)
    lists = [[0], [9], [10], EDGES, WIDE, EDGES + WIDE]
    for _ in range(300):
        digits = rng.randrange(1, 21)
        top = min(10**digits, 2**64)
        lists.append([rng.randrange(top) for _ in range(rng.randrange(1, 40))])
    for ints in lists:
        arr, nbytes = handoff._packed(ints)
        assert nbytes == len(msgspec.json.encode(ints)), ints
        assert arr.tolist() == ints
        assert arr.typecode == ("I" if max(ints) < 2**32 else "Q")
    assert handoff._packed([2**64]) is None and handoff._packed([-1]) is None


def test_decode_refuses_a_reference_whose_file_holds_no_ids_or_whose_body_is_spaced(
    by_ref,
):
    _, ref = _prefill(LONG[:10])
    (name,) = os.listdir(by_ref)
    path = by_ref / name
    data = path.read_bytes()
    request = _hand_off(_text(ref))
    for broken in (data[:-1], b"Z" + data[1:], b""):
        path.write_bytes(broken)
        with pytest.raises(ValueError, match="holds no ids"):
            handoff._take(json.loads(request), request)
    path.write_bytes(data)
    key = b'"' + handoff.KEY.encode() + b'":'
    spaced = request.replace(key, key + b" ")
    assert handoff.inline_extra(spaced) == 0
    with pytest.raises(ValueError, match="not written compactly"):
        handoff._take(json.loads(spaced), spaced)
    assert os.listdir(by_ref) == [name]


def test_decode_hands_on_the_array_it_read_back_once_in_place_of_a_copy(by_ref):
    """The engine is handed the int32 array `_take` read, once, and then its
    list; a reference is found wherever the body holds it, its messages after
    it too."""
    _, ref = _prefill(LONG)
    request = json.dumps(
        {
            "kv_transfer_params": {"do_remote_prefill": True, handoff.KEY: ref},
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
        },
        separators=(",", ":"),
    ).encode()
    doc = json.loads(request)
    handoff._take(doc, request)
    held = doc["kv_transfer_params"][handoff.KEY]
    ((kept, read),) = handoff._READ_BACK.values()
    assert kept is held is read and type(read) is array.array
    assert read.typecode == "i" and read.tolist() == LONG
    adapter = protocol._PROMPT_TOKEN_IDS_ADAPTER
    assert adapter.validate_python(held) is read and not handoff._READ_BACK
    again = adapter.validate_python(held)
    assert type(again) is list and again == LONG


def test_with_no_directory_ids_go_inline_and_decode_refuses_a_reference(
    pristine, monkeypatch  # noqa: F811
):
    monkeypatch.setattr(handoff, "_DIR", None)
    handoff.install("P")
    handoff.install("D")
    body, ids = _prefill(LONG)
    assert ids == LONG and handoff.inline_extra(body) == 0
    ref = _text([handoff.REF, os.getpid(), 0, 100])
    reply = _client().post("/v1/chat/completions", content=_hand_off(ref), headers=JSON)
    assert reply.status_code == 400
    assert "non-negative integers" in reply.json()["refused"]


def test_a_streaming_hand_off_by_reference_holds_its_ids_as_one_int32_array(
    by_ref, server, monkeypatch  # noqa: F811
):
    """ATOM's chat route behind frontend-D's `HttpChannel`, as
    `test_fe_gc_hold` drives it with the ids inline: the request holds the
    ids read back as an int32 array, which the collector does not track, and
    the engine is handed that array, which a Sequence copies as the list,
    and the same metadata."""
    body = json.loads(gc_hold.BODY)
    body["kv_transfer_params"][handoff.KEY] = _prefill(IDS)[1]
    monkeypatch.setattr(gc_hold, "BODY", _text(body).encode())
    rt = LPRuntime(LpId("frontend-D"), TABLE, None)
    monkeypatch.setattr(clock, "_installed", rt)
    sent, held = gc_hold._stream_held(
        server, HttpChannel(api_server.app, lambda scope: None)
    )
    assert sent[0][:2] == ("http.response.start", 200)
    assert held == {"kind": array.array, "same": True, "tracked": 0}
    assert not handoff._READ_BACK and os.listdir(by_ref) == []
    ((prompt, kv),) = server.engine
    assert type(prompt) is array.array and prompt.tolist() == IDS and kv == KV
    assert new_token_ids(prompt) == new_token_ids(IDS)
    assert Sequence(prompt, 16).token_ids == Sequence(IDS, 16).token_ids


@pytest.mark.parametrize("flags, on", [((), False), (("--ids-by-ref",), True)])
def test_ids_go_by_reference_only_where_the_run_command_says(tmp_path, flags, on):
    stub = tmp_path / "stub.json"
    stub.write_text(json.dumps(dataclasses.asdict(Coefficients())))
    run = build(tmp_path, "--step-stub", str(stub), *flags)
    assert run[compass_run.IDS_BY_REF] is on
    off = dict(run, **{compass_run.IDS_BY_REF: not on})
    assert compass_run.configuration(run) == compass_run.configuration(off)


@pytest.mark.parametrize("keys", [{"ids_by_ref": "yes"}, {"ids_by_ref": True}])
def test_a_run_refuses_ids_by_reference_outside_a_prefill_decode_run(
    tmp_path, monkeypatch, keys
):
    monkeypatch.setenv(compass_run.ENV, str(_run_file(tmp_path, **keys)))
    with pytest.raises(ValueError, match="ids_by_ref"):
        compass_run.spec()


@pytest.mark.parametrize("chunked", [False, True])
def test_a_run_under_a_chunked_transfer_refuses_ids_by_reference(
    tmp_path, monkeypatch, chunked
):
    """A prefill frontend hands ids to decode's only through its reply, which
    a chunked transfer's router drains: no decode frontend would take a
    reference back and remove its file."""
    keys = {**PD, "ids_by_ref": True, compass_run.KV_CHUNKED: chunked}
    monkeypatch.setenv(compass_run.ENV, str(_run_file(tmp_path, **keys)))
    if not chunked:
        assert compass_run.spec()[compass_run.IDS_BY_REF] is True
        return
    with pytest.raises(ValueError, match="ids_by_ref is True.*chunked transfer"):
        compass_run.spec()


def test_the_run_s_authority_makes_its_ids_directory_and_removes_it_after(
    tmp_path, monkeypatch
):
    """Made empty before the authority serves, a killed run's file gone, and
    removed once it has written the summary, with the file of a hand-off the
    router answered before its relay."""
    monkeypatch.setenv(compass_run.ENV, str(_run_file(tmp_path, **PD, ids_by_ref=True)))
    path = Path(compass_run.ids_dir(compass_run.spec()))
    path.mkdir(exist_ok=True)
    (path / "1_0").write_bytes(b"")
    seen = []

    def summary(run, authority, ended):
        (path / "2_0").write_bytes(b"")
        seen.append(ended)

    monkeypatch.setattr(
        clock_transport, "serve", lambda a, e, select: seen.append(os.listdir(path))
    )
    monkeypatch.setattr(RecordingAuthority, "until_end", lambda a: False)
    monkeypatch.setattr(compass_run, "_write_summary", summary)
    try:
        compass_run.authority("tcp://127.0.0.1:1")
        assert seen == [[], False] and not path.exists()
    finally:
        compass_run.shutil.rmtree(path, ignore_errors=True)


#: A prefill's prompts, by their text, and the ids its io processor makes of
#: each: a long prompt's, the edges of each count of digits within 31 bits,
#: one zero, and ids a Sequence holds that cannot go by reference.
PROMPTS = {
    "110k of a vocabulary": HANDED["110k of a vocabulary"],
    "digit edges": [i for i in EDGES if i < 2**31],
    "one zero": [0],
    "a negative": [5, -1, 7],
}
#: What the prefill's engine hands back for the router to carry to decode.
META = {"remote_engine_id": "p0", "remote_block_ids": [4, 5]}
ROUTES = {"chat": "chat/completions", "completion": "completions"}


@pytest.fixture
def atom_prefill(pristine, monkeypatch, tmp_path):  # noqa: F811
    """ATOM's chat and completions routes with its prefill side installed,
    ids by reference through `tmp_path`, and the engine stood in for: its io
    processor makes ATOM's Sequence of the ids `PROMPTS` names for the
    prompt's text and finishes it at once. Request ids count up from 0 and
    every clock reads 1 s, so a request's response is the same bytes each
    time. ``asked`` holds what each generate_async was asked for as
    ``return_token_ids``, ``packed`` each list `_packed` packed."""
    seen = SimpleNamespace(dir=tmp_path, asked=[], packed=[], ids=itertools.count())

    def preprocess(prompt, sampling, stream_callback=None, **_kwargs):
        seq = Sequence(PROMPTS[prompt], 16, sampling)
        stream_callback(
            SimpleNamespace(
                output_tokens=[5],
                logprobs=None,
                finished=True,
                finish_reason="eos",
                num_cached_tokens=0,
                kv_transfer_params_output=META,
            )
        )
        return seq

    def template(_tokenizer, _encoder, messages, **_kwargs):
        last = messages[-1]
        return last["content"] if isinstance(last, dict) else last.content

    generate, packed = api_server.generate_async, handoff._packed

    def asked(*args, **kwargs):
        seen.asked.append(kwargs.get("return_token_ids"))
        return generate(*args, **kwargs)

    engine = SimpleNamespace(
        io_processor=SimpleNamespace(preprocess=preprocess, requests={}),
        core_mgr=SimpleNamespace(add_request=lambda _seqs: None),
    )
    clocks = SimpleNamespace(time=lambda: 1.0, monotonic=time.monotonic)
    request_ids = SimpleNamespace(
        uuid4=lambda: SimpleNamespace(hex=f"{next(seen.ids):032x}")
    )
    for owner, name, value in [
        (api_server, "engine", engine),
        (api_server, "_validate_sequence_context_length", lambda *_: None),
        (api_server, "delivered_text", lambda _ids: "hello"),
        (api_server, "record_nonstream_first_token", lambda: None),
        (api_server, "apply_chat_template", template),
        (api_server, "model_name", "m"),
        (api_server, "_request_logger", None),
        (api_server, "default_chat_template_kwargs", {}),
        (api_server, "reasoning_toggle", None),
        (api_server, "custom_message_encoder", None),
        (api_server, "tool_call_parser_cls", None),
        (api_server, "tokenizer", SimpleNamespace(decode=lambda _ids, **_kw: "")),
        (api_server, "uuid", request_ids),
        (api_server, "time", clocks),
        (serving_chat, "time", clocks),
        (serving_completion, "time", clocks),
        (api_server, "generate_async", asked),
        (handoff, "_packed", lambda ints: seen.packed.append(ints) or packed(ints)),
        (handoff, "_FILES", itertools.count()),
        (handoff, "_DIR", None),
        (handoff, "_LENT", collections.OrderedDict()),
        (handoff, "_READ_BACK", collections.OrderedDict()),
    ]:
        monkeypatch.setattr(owner, name, value)
    handoff.install("P", str(tmp_path))
    return seen


def _payload(route: str, prompt: str) -> dict:
    """A prefill request as the router sends it, asking for the prompt's ids."""
    body = {"model": "m", "return_token_ids": True}
    if route == "chat":
        return body | {"messages": [{"role": "user", "content": prompt}]}
    return body | {"prompt": prompt}


def _post(route: str, payloads: list) -> list:
    """ATOM's replies to `payloads`, posted to `route` at once."""

    async def post():
        transport = httpx.ASGITransport(app=api_server.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://p") as c:
            url = f"/v1/{ROUTES[route]}"
            return await asyncio.gather(*(c.post(url, json=p) for p in payloads))

    return asyncio.run(post())


def _prefilled(seen, route: str, prompt: str) -> tuple[bytes, dict]:
    """ATOM's response to a prefill request for `prompt` on `route`, its
    request id and file names counted from 0, and the files it left, which
    are removed; ``asked`` and ``packed`` hold this request's alone."""
    seen.ids, seen.asked, seen.packed = itertools.count(), [], []
    handoff._FILES = itertools.count()
    (reply,) = _post(route, [_payload(route, prompt)])
    assert reply.status_code == 200, reply.text
    files = {
        p.name: None if p.is_symlink() else p.read_bytes() for p in seen.dir.iterdir()
    }
    for p in seen.dir.iterdir():
        p.unlink()
    return reply.content, files


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("prompt", PROMPTS)
def test_atom_s_prefill_route_writes_its_sequence_s_array_as_atom_s_list_of_it(
    atom_prefill, monkeypatch, route, prompt
):
    """With ids by reference off, generate_async is asked for the prompt's
    ids as the router asks. On, it is asked for none, and the Sequence's
    int32 array goes to the file as it is, never as a list `_packed` packs:
    the response and the file are the bytes ATOM's own list of the ids
    makes, and the reference stands for the bytes of their text. Ids a
    Sequence holds that cannot go so, a negative one, go inline as ATOM's
    list does."""
    seen, ids = atom_prefill, PROMPTS[prompt]
    monkeypatch.setattr(handoff, "_DIR", None)
    inline, files = _prefilled(seen, route, prompt)
    assert seen.asked == [True] and files == {}
    assert json.loads(inline)[handoff.KEY] == ids
    monkeypatch.setattr(handoff, "_DIR", str(seen.dir))
    lent, lent_files = _prefilled(seen, route, prompt)
    assert seen.asked == [False] and not handoff._LENT
    by_ref = min(ids) >= 0
    assert seen.packed == ([] if by_ref else [ids])
    assert len(lent_files) == by_ref
    assert len(lent) + handoff.inline_extra(lent) == len(inline)
    assert (lent == inline) is not by_ref
    # ATOM's own: generate_async asked for the ids and their list rendered.
    monkeypatch.setattr(
        api_server, "generate_async", inspect.unwrap(api_server.generate_async)
    )
    own, own_files = _prefilled(seen, route, prompt)
    assert seen.asked == [True] and seen.packed == [ids]
    assert (lent, lent_files) == (own, own_files)


def test_concurrent_prefill_requests_each_hand_off_their_own_sequence_s_ids(
    atom_prefill, monkeypatch
):
    """Fifty chat requests at once, each prompt's ids its own: each
    response's reference reads back as its own prompt's ids, and no ids stay
    lent."""
    seen = atom_prefill
    prompts = {
        f"p{k}": [k] * k + list(range(1000 * k, 1000 * k + 300)) for k in range(50)
    }
    for text, ids in prompts.items():
        monkeypatch.setitem(PROMPTS, text, ids)
    replies = _post("chat", [_payload("chat", text) for text in prompts])
    assert seen.asked == [False] * len(prompts) and not handoff._LENT
    for ids, reply in zip(prompts.values(), replies):
        request = _hand_off(_text(reply.json()[handoff.KEY]))
        doc = json.loads(request)
        handoff._take(doc, request)
        assert doc["kv_transfer_params"][handoff.KEY].tolist() == ids
    assert os.listdir(seen.dir) == []


def test_a_lent_hand_off_whose_file_finds_no_room_goes_inline(
    atom_prefill, monkeypatch
):
    """As a list's does (`test_speed_switch_defaults`): the response carries
    the ids inline, byte for byte as with ids by reference off, no file is
    left, and the next hand-off goes by reference."""
    seen, prompt = atom_prefill, "110k of a vocabulary"
    monkeypatch.setattr(handoff, "_DIR", None)
    inline, _ = _prefilled(seen, "chat", prompt)
    monkeypatch.setattr(handoff, "_DIR", str(seen.dir))
    (seen.dir / f"{os.getpid()}_0").symlink_to("/dev/full")
    full, files = _prefilled(seen, "chat", prompt)
    assert full == inline and files == {}
    assert seen.asked == [False] and seen.packed == []
    again, files = _prefilled(seen, "chat", prompt)
    assert list(files) == [f"{os.getpid()}_0"] and handoff.inline_extra(again) > 0


def test_a_prefill_whose_sequence_goes_unseen_fails_rather_than_lose_its_ids(
    atom_prefill, monkeypatch
):
    """A generate_async that submits its Sequence other than through
    ``_submit_engine_requests`` would leave its response with no ids."""
    monkeypatch.setattr(
        api_server,
        "_submit_engine_requests",
        inspect.unwrap(api_server._submit_engine_requests),
    )
    (reply,) = _post("chat", [_payload("chat", "one zero")])
    assert reply.status_code == 500
    assert "submitted 0 sequences" in reply.text


def test_the_prefill_side_wraps_atom_s_api_server_run_as_main_and_imported(
    pristine, monkeypatch, tmp_path  # noqa: F811
):
    """`compass.engines.atom.drive.on_arch` and ``python -m`` run ATOM's API server
    as ``__main__``; `atom.entrypoints.openai_server` imports it. Each is
    wrapped, once."""
    monkeypatch.setattr(handoff, "_DIR", None)
    assert handoff._servers() == [api_server]
    names = ("generate_async", "_submit_engine_requests")
    own = {name: getattr(api_server, name) for name in names}
    main = types.ModuleType("__main__")
    main.__spec__ = importlib.util.find_spec(handoff.SERVER)
    main.__dict__.update(own)
    monkeypatch.setitem(sys.modules, "__main__", main)
    handoff.install("P", str(tmp_path))
    handoff.install("P", str(tmp_path))
    assert handoff._servers() == [main, api_server]
    for mod in (main, api_server):
        for name in names:
            assert getattr(mod, name).__wrapped__ is own[name]


def test_a_hand_off_naming_its_ids_at_the_top_level_too_is_served_as_before(by_ref):
    """ATOM compares the two as lists: the same ids are served, others
    refused, and each reference is read."""
    client, answers = _client(), []
    for top in (LONG, LONG[:-1] + [7]):
        _, ref = _prefill(LONG)
        body = _hand_off(_text(ref), f'"prompt_token_ids":{_text(top)}')
        reply = client.post("/v1/chat/completions", content=body, headers=JSON)
        answers.append((reply.status_code, reply.json()))
    assert answers[0] == (200, {"ids": LONG})
    assert answers[1][0] == 400 and "disagree" in answers[1][1]["refused"]
    assert os.listdir(by_ref) == []
