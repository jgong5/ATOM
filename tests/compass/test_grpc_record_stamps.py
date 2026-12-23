# SPDX-License-Identifier: MIT
"""A recorded real server's gRPC Session stamps (`run.grpc_stamps`), on ATOM's
own gRPC server over the wire with `tests/test_grpc_server.py`'s fake engine:
what each line holds, how the lines of one request join (the router's request
id, the engine's seq id, the Session's message index), and that they are armed
only by a record's `_record_host`, only for a server started under that record.
"""

import asyncio
import threading

import pytest
from test_grpc_server import (
    FakeEngine,
    _envelope,
    _listen,
    _over_the_wire,
    _submit_batch,
    serve,  # noqa: F401 - the fixture
)
from test_record_host_stamps import patched, tok  # noqa: F401 - the fixtures

from atom.entrypoints.grpc import atom_grpc_pb2 as pb
from atom.entrypoints.grpc import atom_grpc_pb2_grpc as pb_grpc
from atom.entrypoints.grpc import frames
from atom.entrypoints.grpc import server as grpc_server
from atom.entrypoints.grpc import session as grpc_session
from atom.entrypoints.openai import api_server
from atom.model_engine.request import RequestOutput
from atom.model_engine.zmq_protocol import engine_v1_pb2 as v1
from compass.cost.records import GRPC_RECORD
from compass.engines.atom import parity
from compass.engines.atom import run as compass_run
from compass.engines.atom.run import grpc_stamps
from compass.pricing.step.step_linear_fit import _stamps

#: Everything the stamps patch, by owner.
PATCHED = (
    (grpc_session.Sessions, ("open",)),
    (
        grpc_session.Session,
        ("close", "enter", "preprocessed", "refuse", "send", "flush"),
    ),
    (
        grpc_server.AtomEngineServicer,
        ("_read", "_submit", "Session", *grpc_stamps.UNARY),
    ),
    (
        frames,
        ("decode_client", "encode_stream", "encode_completions", "encode_rejected"),
    ),
    (grpc_server, ("_preprocess", "call_soon_unless_closed", "start_grpc_server")),
    (pb_grpc, ("add_AtomEngineServicer_to_server",)),
)
#: A request's stages, in the order it passes them.
STAGES = ("recv", "adm", "prep", "send", "done", "write")


@pytest.fixture
def restored(monkeypatch):
    """Every class and module the stamps patch, put back after the test, and
    the gRPC server's own start, which a record armed earlier in the process
    leaves wrapped."""
    for owner, names in PATCHED:
        for name in names:
            monkeypatch.setattr(owner, name, vars(owner)[name])
    start = grpc_server.start_grpc_server
    monkeypatch.setattr(
        grpc_server, "start_grpc_server", getattr(start, "__wrapped__", start)
    )


@pytest.fixture
def record(restored, monkeypatch, tmp_path):
    """The stamps armed for a server recording into tmp_path/steps."""
    steps = tmp_path / "steps"
    steps.mkdir()
    monkeypatch.setenv(parity.ENV, str(steps))
    grpc_stamps.install(steps, compass_run._LineFile)
    return steps


def _lines(record) -> list[tuple[list[str], dict]]:
    compass_run._move_line_files()  # as the server exits
    rows = [line.split() for line in (record / GRPC_RECORD).read_text().splitlines()]
    return [(r[:7], dict(word.split("=", 1) for word in r[7:])) for r in rows]


def _of(lines, kind):
    return [(r, keys) for r, keys in lines if r[2] == kind]


def _session(serve, monkeypatch, engine, batch, reads):  # noqa: F811
    """`batch` sent on one Session call over the wire; the `reads` messages read."""
    stop, channel = _listen(serve, monkeypatch, engine)
    read = threading.Event()

    def client():
        yield pb.Frames(frames=batch)
        read.wait(10)

    try:
        answers = pb_grpc.AtomEngineStub(channel).Session(client(), timeout=10)
        messages = [_envelope(list(next(answers).frames)) for _ in range(reads)]
        read.set()
        assert list(answers) == []
    finally:
        channel.close()
        stop()
    return messages


def _two_requests(serve, monkeypatch):  # noqa: F811
    """A two-request Session over the wire: its messages, and its engine."""
    engine = FakeEngine([([5], None), ([6], "eos")])
    batch = _submit_batch((3, "rid-a", [1, 2]), (9, "rid-b", [4]))
    return _session(serve, monkeypatch, engine, batch, 7), engine


def test_each_request_of_a_session_is_stamped_at_each_stage_in_order(
    record, serve, monkeypatch  # noqa: F811
):
    """The named result."""
    messages, engine = _two_requests(serve, monkeypatch)
    lines = _lines(record)
    # Every line reads as an intake stamp does: its first seven fields.
    assert len(_stamps(record / GRPC_RECORD)) == len(lines)
    for r, _ in lines:
        end, start, size, end_cpu, start_cpu = (int(r[i]) for i in (0, 3, 4, 5, 6))
        assert start <= end and size >= 0 and start_cpu <= end_cpu

    adm = {keys["rid"]: keys for _, keys in _of(lines, "adm")}
    assert sorted(adm) == ["rid-a", "rid-b"]
    for rid, seq, tokens in (("rid-a", "3", "2"), ("rid-b", "9", "1")):
        ((r, _),) = [(r, k) for r, k in _of(lines, "adm") if k["rid"] == rid]
        keys = adm[rid]
        assert (keys["ses"], keys["msg"], keys["seq"], r[4]) == ("0", "0", seq, tokens)
        assert (keys["role"], keys["chain"]) == ("-", "0") and "err" not in keys
        eid = keys["eid"]
        # Each stage of this request: its message's read, its admission, its
        # executor job and engine send by its engine seq id, its Completions
        # item by its request id, and the write of the message carrying it.
        (done,) = [(r, k) for r, k in _of(lines, "done") if k["rid"] == rid]
        stage = {
            "recv": [(r, k) for r, k in _of(lines, "recv") if k["msg"] == keys["msg"]],
            "adm": [(r, k) for r, k in _of(lines, "adm") if k["rid"] == rid],
            "prep": [(r, k) for r, k in _of(lines, "prep") if k["eid"] == eid],
            "send": [(r, k) for r, k in _of(lines, "send") if k["eid"] == eid],
            "done": [done],
            "write": [
                (r, k) for r, k in _of(lines, "write") if k["msg"] == done[1]["msg"]
            ],
        }
        assert {kind: len(found) for kind, found in stage.items()} == dict.fromkeys(
            STAGES, 1
        )
        spans = [(int(found[0][0][3]), int(found[0][0][0])) for found in stage.values()]
        # Each stage starts once the one before it has started, and an engine
        # send once its executor job has ended; the Completions item is queued
        # after the send, and written after it is queued.
        starts = [start for start, _ in spans]
        assert starts == sorted(starts)
        (_, prep_end), (send_start, send_end) = spans[2], spans[3]
        assert prep_end <= send_start and send_end <= spans[4][1] <= spans[5][1]
        assert stage["send"][0][1]["slice"] == "1"
        assert (done[1]["why"], done[1]["kv"], done[1]["eid"]) == ("eos", "0", eid)

    ((_, opened),) = _of(lines, "open")
    ((recv, got),) = _of(lines, "recv")
    assert opened["ses"] == got["ses"] == "0"
    assert (got["type"], got["n"], got["tok"], got["bad"]) == ("submit", "2", "3", "0")
    assert (
        int(recv[4]) > 0 and int(got["dser"]) >= 0 and int(got["wait"]) <= int(recv[3])
    )
    # The engine's seqs carry the router's request ids, as a recorded HTTP
    # request's sequence carries its response id.
    assert sorted(s.external_request_id for s in engine.submitted) == ["rid-a", "rid-b"]
    writes = [keys for _, keys in _of(lines, "write")]
    bodies = [m.WhichOneof("body") for m in messages]
    assert [w["msg"] for w in writes] == [str(k) for k in range(len(messages))]
    assert [w["type"] for w in writes] == bodies
    assert all(int(w["ser"]) >= 0 for w in writes)
    flushes = _of(lines, "flush")
    assert sum(int(r[4]) for r, _ in flushes) == 4  # an entry a step, two steps each
    assert sum(int(k["tok"]) for _, k in flushes) == 4
    assert all(k["post"] != "-" and k["thr"] != "-" for _, k in flushes)
    ((_, closed),) = _of(lines, "close")
    assert (closed["ses"], closed["in"], closed["out"]) == ("0", "1", "6")


def test_a_prefill_s_completion_is_stamped_with_its_relay_payload(
    record, serve, monkeypatch  # noqa: F811
):
    engine = FakeEngine()
    handoff = {"do_remote_decode": True, "remote_block_ids": [3], "transfer_id": "x1"}

    def add_request(seqs):  # a P instance's last output names its KV blocks
        engine.submitted += seqs
        (seq,) = seqs
        seq.callback(RequestOutput(seq.id, [5], True, "eos", handoff))
        engine.flush()

    engine.core_mgr.add_request = add_request
    batch = _submit_batch((4, "rid-p", [1, 2]))
    envelope = v1.Envelope.FromString(batch[0])
    flag = envelope.submit.requests[0].kv_transfer_params.map_value.entries.add()
    flag.key.string_value = "do_remote_decode"
    flag.value.bool_value = True
    batch[0] = envelope.SerializeToString()
    messages = _over_the_wire(serve, monkeypatch, engine, batch)
    bodies = [_envelope(m).WhichOneof("body") for m in messages]
    assert bodies == ["ready", "stream", "completions"]
    lines = _lines(record)
    ((_, adm),) = _of(lines, "adm")
    assert (adm["rid"], adm["role"]) == ("rid-p", "P")
    ((_, done),) = _of(lines, "done")
    assert (done["rid"], done["kv"], done["xfer"], done["msg"]) == (
        "rid-p",
        "1",
        "x1",
        "2",
    )
    ((_, write),) = [(r, k) for r, k in _of(lines, "write") if k["msg"] == "2"]
    assert write["type"] == "completions"


def test_a_request_refused_at_admission_is_stamped_with_its_ids(
    record, serve, monkeypatch  # noqa: F811
):
    batch = _submit_batch((3, "rid-x", []))  # no prompt: its admission refuses it
    messages = _session(serve, monkeypatch, FakeEngine(), batch, 2)
    assert [m.WhichOneof("body") for m in messages] == ["ready", "rejected"]
    lines = _lines(record)
    ((_, adm),) = _of(lines, "adm")
    ((_, done),) = _of(lines, "done")
    assert adm["err"] == "ValueError" and not _of(lines, "prep")
    assert (done["rid"], done["eid"], done["seq"]) == ("rid-x", adm["eid"], "3")
    assert done["why"] == f"rej{v1.RejectedRequest.INVALID}"


def test_a_unary_call_is_stamped_slice_by_slice(
    record, serve, monkeypatch  # noqa: F811
):
    monkeypatch.setattr(api_server, "kv_transfer_info_body", dict)
    monkeypatch.setattr(api_server, "server_info_body", dict)
    engine = FakeEngine()
    engine.core_mgr.kv_event_sources = {}
    stop, channel = _listen(serve, monkeypatch, engine)
    try:
        pb_grpc.AtomEngineStub(channel).GetServerInfo(
            pb.GetServerInfoRequest(), timeout=10
        )
    finally:
        channel.close()
        stop()
    rpcs = [keys for _, keys in _of(_lines(record), "rpc")]
    assert rpcs == [{"m": "GetServerInfo", "slice": "0"}]


def test_a_grpc_server_started_outside_its_record_is_left_as_it_is(
    record, serve, monkeypatch  # noqa: F811
):
    monkeypatch.setenv(parity.ENV, str(record.parent / "another"))
    batch = _submit_batch((3, "a", [1]))
    _session(serve, monkeypatch, FakeEngine([([5], "eos")]), batch, 3)
    compass_run._move_line_files()
    assert not (record / GRPC_RECORD).exists()
    assert grpc_session.Session.flush.__qualname__ == "Session.flush"
    assert grpc_server.AtomEngineServicer._submit.__qualname__ == (
        "AtomEngineServicer._submit"
    )


def test_arming_again_wraps_the_server_s_own_start(record, tmp_path):
    first = grpc_server.start_grpc_server
    grpc_stamps.install(tmp_path / "again", compass_run._LineFile)
    assert grpc_server.start_grpc_server.__wrapped__ is first.__wrapped__


def test_a_recorded_server_that_serves_no_grpc_writes_no_grpc_stamps(record):
    compass_run._move_line_files()
    assert not (record / GRPC_RECORD).exists()
    assert grpc_server.start_grpc_server.compass_stamps


@pytest.mark.parametrize("recorded", [True, False])
def test_the_served_tokenizer_s_hook_arms_the_stamps_only_under_a_record(
    patched, restored, tok, serve, monkeypatch, tmp_path, recorded  # noqa: F811
):
    """`compass_run.tokenizer` is what the API server's ``main`` calls before it
    starts the gRPC server; with no record it patches nothing and writes no file."""
    steps = tmp_path / "steps"
    if recorded:
        monkeypatch.setenv(parity.ENV, str(steps))
    compass_run.tokenizer(tok, None)
    batch = _submit_batch((3, "rid-a", [1, 2]))
    _session(serve, monkeypatch, FakeEngine([([5], "eos")]), batch, 3)
    compass_run._move_line_files()
    if not recorded:
        assert not steps.exists()
        assert not hasattr(grpc_server.start_grpc_server, "compass_stamps")
        assert grpc_session.Session.send.__qualname__ == "Session.send"
        return
    kinds = [r[2] for r, _ in _lines(steps)]
    assert set(kinds) == {"open", "close", *STAGES, "flush"}
    # The HTTP intake stamps are there as before, beside them.
    assert (steps / compass_run.INTAKE_RECORD).exists()


async def _twice(log):
    log.append("first")
    await asyncio.sleep(0)
    log.append("second")
    got = await asyncio.sleep(0, "value")
    return got + "!"


def test_a_sliced_coroutine_reports_each_run_between_its_suspensions():
    seen, log = [], []

    async def main():
        return await grpc_stamps._Sliced(
            _twice(log), lambda i, start, cpu, error: seen.append((i, error))
        )

    assert asyncio.run(main()) == "value!"
    assert seen == [(0, None), (1, None), (2, None)] and log == ["first", "second"]


async def _awaited(awaitable):
    return await awaitable


def test_a_sliced_coroutine_passes_errors_and_cancellation_through():
    seen = []

    async def failing():
        await asyncio.sleep(0)
        raise ValueError("no")

    async def waiting(started):
        started.set()
        await asyncio.Event().wait()

    async def main():
        with pytest.raises(ValueError):
            await grpc_stamps._Sliced(failing(), lambda i, *a: seen.append((i, a[-1])))
        started = asyncio.Event()
        sliced = grpc_stamps._Sliced(
            waiting(started), lambda i, *a: seen.append((i, a[-1]))
        )
        task = asyncio.create_task(_awaited(sliced))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(main())
    assert seen[0] == (0, None) and isinstance(seen[1][1], ValueError)
    assert isinstance(seen[-1][1], asyncio.CancelledError)


def test_a_value_is_one_word():
    assert grpc_stamps._word("a b=c") == "a_b_c"
    assert grpc_stamps._word("") == grpc_stamps._word(None) == "-"
