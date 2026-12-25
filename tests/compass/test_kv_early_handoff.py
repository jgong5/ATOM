# SPDX-License-Identifier: MIT
"""Early handoff (``ATOM_PD_EARLY_HANDOFF``) on the simulated connector.

An early request allocates once Mooncake's rule (`_may_allocate_before_d`)
leaves room: the pages pinned before decode's write requests and its own fit
the pool. It starts no admission clock. When the scheduler first commits
prefill work to it, prefill tells its frontend to answer the router, on
``early_answer``; decode's write request follows the relayed answer. Its send
publishes with no reader until that write request is in, then writes from the
request's arrival as a chunked send does (`ChunkedSend.early`,
`ChunkedSend.read`). The engines are real `Scheduler`s on scripted clocks, as
in `test_kv_chunked`.
"""

import itertools
import math
import pickle
import time
import weakref
from types import SimpleNamespace

import pytest
import zmq
from conftest import atom_config_double
from test_kv_chunked import DONE, REQ, TEMPLATE, UNIT, _at, _forward, _free_ports
from test_kv_chunked import _half as _chunked_half
from test_kv_remote_prefill import (
    PROMPT,
    L,
    Script,
    geometry,  # noqa: F401  a fixture
    scheduler_with,
)
from test_kv_simulated_connector import PEAKS, model_for

from atom.compass import run as compass_run
from atom.compass.kv import connector as connector_module
from atom.compass.kv.connector import (
    TRANSFER_KEY,
    WRITE_DONE_KEY,
    WRITE_REQ_KEY,
    engine_id,
)
from atom.compass.kv.transfer import ChunkedSend, Link, chunk_writes
from atom.kv_transfer.disaggregation.factory import KVConnectorFactory
from atom.kv_transfer.disaggregation.types import KVConnectorOutput
from atom.model_engine.sequence import Sequence, SequenceStatus
from atom.sampling_params import SamplingParams
from atom.utils import clock
from atom.utils.clock import LPRuntime
from compass.engines.atom.topology import prefill_decode_table

EARLY = prefill_decode_table(
    admission_s=0.54e-3, ipc_s=L, stream_s=L, router_s=L, kv_write_req_s=L,
    early_handoff=True,
)  # fmt: skip
ANSWER = "engine-P->frontend-P:early_answer#dp0"
_PAIRS = itertools.count()


# -- the pricing -----------------------------------------------------------


def test_an_early_send_publishes_unread_then_writes_from_its_write_request():
    """Prefill publishes all four blocks by 2 s; decode's write request, in at
    3 s with one block held, finds the other three: one write from 3 s."""
    s = ChunkedSend.early(4)
    s.publish(1.0, 8, 16, 4)
    s.publish(2.0, 16, 16, 4)
    s.finish(2.0)
    assert s.next_at() is None and chunk_writes([s], math.inf) == []
    assert not s.writes and s.done is None
    link = Link(UNIT)
    s.read(link, 3.0, 1)
    assert chunk_writes([s], math.inf) == [s]
    assert s.writes == [(3.0, 6.5, 3)] and s.done == 6.5
    with pytest.raises(ValueError, match="read twice"):
        s.read(link, 4.0, 0)


# -- the engines -----------------------------------------------------------


def _rt(lp):
    rt = LPRuntime(clock.LpId(lp), EARLY, Script())
    rt.start_run()
    return rt


def _half(rt, monkeypatch, model, *, kv_role, k, pool):
    monkeypatch.setattr(clock, "_installed", rt)
    kv = {
        "kv_connector": "compass",
        "kv_role": kv_role,
        TRANSFER_KEY: model,
        WRITE_REQ_KEY: f"inproc://early-req-{k}",
        WRITE_DONE_KEY: f"inproc://early-done-{k}",
        "chunked_admission_timeout_s": 50.0,
    }
    half = KVConnectorFactory.create_connector(
        atom_config_double(
            kv_transfer_config=kv, kv_cache_block_size=4, num_kvcache_blocks=pool
        ),
        role="scheduler",
    )
    monkeypatch.setattr(clock, "_installed", None)
    return half


def _pd(geometry, monkeypatch, tmp_path, pool=100):  # noqa: F811
    monkeypatch.setenv("ATOM_PD_EARLY_HANDOFF", "1")
    # The run whose frontend's address the answers go to.
    run = tmp_path / "run.json"
    run.write_text('{"bound_s": 60.0}')
    monkeypatch.setenv(compass_run.ENV, str(run))
    # An earlier test's connectors, which its traceback can keep alive, hear
    # no forward of this one's.
    monkeypatch.setattr(connector_module, "_CONSUMERS", weakref.WeakSet())
    monkeypatch.setattr(connector_module, "_CHUNKED", weakref.WeakSet())
    model = model_for(geometry, PEAKS[0])
    k = next(_PAIRS)
    rt_p, rt_d = _rt("engine-P"), _rt("engine-D")
    # Decode binds the notices, so it is built first.
    d = _half(rt_d, monkeypatch, model, kv_role="kv_consumer", k=k, pool=pool)
    p = _half(rt_p, monkeypatch, model, kv_role="kv_producer", k=k, pool=pool)
    engine = scheduler_with(p, max_num_batched_tokens=16, num_kvcache_blocks=pool)
    # As `Scheduler.__init__` binds its own connector's block manager.
    bind = getattr(p, "bind_block_manager", None)
    if callable(bind):
        bind(engine.block_manager)
    # Where frontend-P's API server takes the answers.
    frontend = zmq.Context.instance().socket(zmq.PULL)
    frontend.setsockopt(zmq.LINGER, 0)
    frontend.bind(compass_run.early_answer_address("frontend-P"))
    return SimpleNamespace(
        model=model,
        rt_p=rt_p,
        rt_d=rt_d,
        p=engine,
        d=scheduler_with(d),
        frontend=frontend,
        answers=[],
    )


@pytest.fixture
def early(geometry, monkeypatch, tmp_path):  # noqa: F811
    return _pd(geometry, monkeypatch, tmp_path)


def _prefill_seq(tid):
    """Prefill's request as an early-handoff P's API server builds it."""
    return Sequence(
        PROMPT,
        4,
        sampling_params=SamplingParams(max_tokens=1),
        kv_transfer_params={
            "do_remote_decode": True, "chunked_transfer": True,
            "transfer_id": tid, "pd_early_handoff": True,
        },
    )  # fmt: skip


def _decode_asks(pd, seq_factory, tid, t):
    """Decode admits the request at `t`, relayed from prefill's answer, and
    posts its write request, which arrives at the returned time."""
    y = seq_factory(
        PROMPT,
        kv_transfer_params={
            **TEMPLATE, "do_remote_prefill": True, "do_remote_decode": False,
            "chunked_transfer": True, "transfer_id": tid, "remote_dp_rank": 0,
        },
    )  # fmt: skip
    _at(pd.rt_d, t)
    pd.d.add(y)
    pd.d.schedule()
    pd.d._update_from_kv_xfer_finished(KVConnectorOutput())  # posts it, width one
    assert y.status is SequenceStatus.WAITING_FOR_REMOTE_KVS
    return y, t + L


def _answers(pd):
    """The answers frontend-P has taken so far: ``(channel, arrival, seq,
    transfer id)``, each as its header stamped it."""
    deadline = time.monotonic() + 0.2
    while time.monotonic() < deadline:
        if pd.frontend.poll(10):
            hdr, payload = pd.frontend.recv_multipart()
            pd.answers.append((*pickle.loads(hdr), payload.decode()))
    return pd.answers


def test_an_early_request_prefills_before_decode_s_write_request_and_writes_from_it(
    early, seq_factory
):
    pd, tid = early, "early-1"
    conn = pd.p.kv_connector
    x = _prefill_seq(tid)
    pd.p.add(x)
    batches = [_forward(pd.p, pd.rt_p, t) for t in (1.0, 2.0, 3.0)]
    assert [list(b.context_lens) for b in batches] == [[16], [32], [40]]
    assert _answers(pd) == [(ANSWER, L, 0, tid)], "answered as its first chunk is"
    assert conn._pool_pages == pd.p.block_manager.kv.num_usable_blocks
    send, pair, *_ = conn._sends[x.id]
    assert pair is None and not send.writes, "no one reads it yet"
    assert send.pubs == [(1.0, 4), (2.0, 8), (3.0, 10)] and send.handoff == 3.0
    assert conn._pinned == len(x.block_table) > 0

    y, a = _decode_asks(pd, seq_factory, tid, 4.0)
    assert pd.rt_d.send_log == [(REQ, 0, a)]
    _at(pd.rt_p, a, **{REQ: [(0, a)]})
    t = a
    while x.id in conn._sends or conn._notices:
        t += 0.25
        _forward(pd.p, pd.rt_p, t)
    assert conn._pinned == 0 and not conn._early
    assert send.writes[0][0] == a, "its reads start at the write request"
    assert sum(w[2] for w in send.writes) == 10
    assert send.done == send.writes[-1][1]
    [(_, _, arrival)] = [e for e in pd.rt_p.send_log if e[0] == DONE]
    assert arrival >= send.done + L

    _at(pd.rt_d, arrival, **{DONE: [(0, arrival)]})
    pd.d._update_from_kv_xfer_finished(KVConnectorOutput())
    _at(pd.rt_d, arrival + 1.0)
    pd.d._update_from_kv_xfer_finished(KVConnectorOutput())
    pd.d.schedule()
    assert y.status is SequenceStatus.RUNNING
    assert len(_answers(pd)) == 1


def test_an_early_request_past_the_rule_waits_unanswered_until_pins_drain(
    geometry, monkeypatch, tmp_path, seq_factory  # noqa: F811
):
    """A pool of 15 pages: the first 10-page request allocates and is
    answered; a second, with those 10 pinned, has no room. It waits past the
    admission timeout, unanswered and not aborted, until decode's write
    request for the first unpins its pages."""
    pd = _pd(geometry, monkeypatch, tmp_path, pool=15)
    conn = pd.p.kv_connector
    x = _prefill_seq("early-x")
    pd.p.add(x)
    _forward(pd.p, pd.rt_p, 1.0)
    assert x.id in conn._sends and conn._pinned == 10
    z = _prefill_seq("early-z")
    pd.p.add(z)
    for t in (2.0, 3.0, 60.0):
        _forward(pd.p, pd.rt_p, t)
    assert z.id not in conn._sends and z.status is SequenceStatus.WAITING
    assert len(_answers(pd)) == 1 and not conn._waiting, "no admission clock"

    _, a = _decode_asks(pd, seq_factory, "early-x", 61.0)
    _at(pd.rt_p, a, **{REQ: [(0, a)]})
    t = a
    while z.id not in conn._sends:
        t += 0.25
        _forward(pd.p, pd.rt_p, t)
        assert t < a + 5.0
    _, pair, *_ = conn._sends[z.id]
    assert pair is None and "early-z" in conn._early
    assert len(_answers(pd)) == 2 and conn._pinned == len(z.block_table)


def test_an_early_source_aborted_before_its_write_request_fails_decode_s_read(
    early, seq_factory
):
    pd, tid = early, "early-cut"
    conn = pd.p.kv_connector
    x = _prefill_seq(tid)
    pd.p.add(x)
    _forward(pd.p, pd.rt_p, 1.0)
    assert x.id in conn._sends and tid in conn._early

    x.status, x.leave_reason = SequenceStatus.ABORTED, "aborted"
    conn.request_finished(x)
    assert x.id not in conn._sends and not conn._early and conn._pinned == 0

    y, a = _decode_asks(pd, seq_factory, tid, 2.0)
    _at(pd.rt_p, a, **{REQ: [(0, a)]})
    conn.process_completions(KVConnectorOutput())
    [(_, _, arrival)] = [e for e in pd.rt_p.send_log if e[0] == DONE]
    _at(pd.rt_d, arrival, **{DONE: [(0, arrival)]})
    pd.d._update_from_kv_xfer_finished(KVConnectorOutput())
    assert tid not in pd.d.kv_connector._listening
    assert y.id in pd.d.kv_connector._failed


def test_a_taken_back_early_allocation_unpins_and_is_not_answered(early):
    """The scheduler takes back an allocation it never dispatched
    (`Scheduler._take_back_admission`) before any work is committed to it:
    the early source goes unanswered, its pages unpinned, and it may
    allocate again."""
    conn = early.p.kv_connector
    x = _prefill_seq("early-back")
    x.block_table = list(range(10))
    assert conn.admission_ready(x)
    conn.update_state_after_alloc(x)
    assert conn._pinned == 10 and "early-back" in conn._early
    conn.cancel_preadmission(x)
    assert conn._pinned == 0 and not conn._early and x.id not in conn._sends
    assert not conn._unanswered and conn.admission_ready(x)
    conn.note_scheduled_tokens({x.id: x}, [16])
    assert _answers(early) == []


def test_a_source_is_answered_once_on_the_first_batch_that_prefills_it(early):
    """A tick that schedules none of its prompt answers nothing."""
    conn = early.p.kv_connector
    x = _prefill_seq("early-once")
    x.block_table = list(range(10))
    conn.update_state_after_alloc(x)
    conn.note_scheduled_tokens({x.id: x}, [0])
    assert _answers(early) == []
    conn.note_scheduled_tokens({x.id: x}, [16])
    conn.note_scheduled_tokens({x.id: x}, [16])
    assert _answers(early) == [(ANSWER, L, 0, "early-once")]


def test_a_request_with_state_waits_for_a_slot_no_early_source_pins(early):
    """Mooncake's rule for per-request state: with one live slot, a second
    stateful early source has none until the first's write request is in."""
    conn = early.p.kv_connector
    conn.bind_block_manager(
        SimpleNamespace(
            kv=SimpleNamespace(num_usable_blocks=100),
            num_state_slots=1,
            state_slots_per_req=1,
        )
    )
    x, z = _prefill_seq("early-s1"), _prefill_seq("early-s2")
    for seq in (x, z):
        seq.has_per_req_cache, seq.block_table = True, list(range(10))
    assert conn.admission_ready(x)
    conn.update_state_after_alloc(x)
    assert not conn.admission_ready(z)
    conn._unpin(x.id)
    assert conn.admission_ready(z)


@pytest.mark.parametrize("named", [0, 1])
def test_an_early_write_request_goes_to_the_prefill_its_answer_names(
    geometry, monkeypatch, seq_factory, named  # noqa: F811
):
    """Behind the router LP, two prefill deployments and one decode: an early
    request reaches decode relayed from its prefill's answer, which names the
    prefill's engine, and decode writes to it."""
    table = prefill_decode_table(
        admission_s=0.54e-3, ipc_s=L, stream_s=L, router_s=L, kv_write_req_s=L,
        router_in_s=L / 2, prefill=2, early_handoff=True,
    )  # fmt: skip
    rt = LPRuntime(clock.LpId("engine-D"), table, Script())
    rt.start_run()
    port = _free_ports(4)  # a write-request and a write-done address a pair
    d = _chunked_half(
        rt, monkeypatch, model_for(geometry, PEAKS[0]), kv_role="kv_consumer",
        k="early-xpyd", **{
            WRITE_REQ_KEY: f"tcp://127.0.0.1:{port}",
            WRITE_DONE_KEY: f"tcp://127.0.0.1:{port + 2}",
        },
    )  # fmt: skip
    decode = scheduler_with(d)
    y = seq_factory(
        PROMPT,
        kv_transfer_params={
            **TEMPLATE, "do_remote_prefill": True, "do_remote_decode": False,
            "chunked_transfer": True, "transfer_id": "early-2", "remote_dp_rank": 0,
            "remote_engine_id": engine_id(f"engine-P{named}"),
        },
    )  # fmt: skip
    _at(rt, 1.0)
    decode.add(y)
    decode.schedule()
    decode._update_from_kv_xfer_finished(KVConnectorOutput())
    assert rt.send_log == [(f"engine-D->engine-P{named}:kv_write_req", 0, 1.0 + L)]


def test_prefill_s_frontend_takes_each_rank_s_answer_once_released(
    tmp_path, monkeypatch
):
    """ATOM's listener, in frontend-P's process, takes the answers of both DP
    ranks of its engine on one socket, each at its release on the run's clock,
    not as it reaches the socket."""
    from atom.kv_transfer.disaggregation.mooncake.early_answer import (
        EarlyAnswerListener,
    )

    table = prefill_decode_table(
        admission_s=0.54e-3, ipc_s=L, stream_s=L, router_s=L, kv_write_req_s=L,
        dp=(2, 1), early_handoff=True,
    )  # fmt: skip
    run = tmp_path / "run.json"
    run.write_text('{"bound_s": 60.0}')
    monkeypatch.setenv(compass_run.ENV, str(run))
    frontend = LPRuntime(clock.LpId("frontend-P"), table, Script())
    frontend.start_run()
    monkeypatch.setattr(clock, "_installed", frontend)
    listener = EarlyAnswerListener(compass_run.early_answer_address())
    heard = []
    for tid in ("early-a", "early-b"):
        listener.expect(tid, lambda tid=tid: heard.append(tid))
    engine = LPRuntime(clock.LpId("engine-P"), table, Script())
    engine.start_run()
    channels = [f"engine-P->frontend-P:early_answer#dp{r}" for r in range(2)]
    for ch, tid in zip(channels, ("early-a", "early-b")):
        raw = zmq.Context.instance().socket(zmq.PUSH)
        raw.connect(compass_run.early_answer_address("frontend-P"))
        clock.WrappedSocket(engine, raw, ch).send(tid.encode())
    time.sleep(0.2)
    assert heard == [], "held until the clock releases it"
    _at(frontend, L, **{ch: [(0, L)] for ch in channels})
    deadline = time.monotonic() + 5.0
    while len(heard) < 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert sorted(heard) == ["early-a", "early-b"]


# -- COMPASS_KV_NOTICE_AT_FORWARD ------------------------------------------


def _decided_at(geometry, monkeypatch, tmp_path, seq_factory, *, on):  # noqa: F811
    """An early request of a 40-token prompt over forwards at 1, 2 and 3 s,
    decode's write request in between, at 1.5 s plus the hop; then a forward
    at 3.25 s. Its send and the arrival of its write-done notice."""
    if on:
        monkeypatch.setenv(connector_module.NOTICE_AT_FORWARD, "1")
    pd, tid = _pd(geometry, monkeypatch, tmp_path), f"early-fwd-{int(on)}"
    conn = pd.p.kv_connector
    assert conn._notice_at_forward is on
    x = _prefill_seq(tid)
    pd.p.add(x)
    _forward(pd.p, pd.rt_p, 1.0)
    _, a = _decode_asks(pd, seq_factory, tid, 1.5)
    _at(pd.rt_p, a, **{REQ: [(0, a)]})
    _forward(pd.p, pd.rt_p, 2.0)
    send, pair, *_ = conn._sends[x.id]
    assert pair is not None, "its write request is in before its last forward"
    # Each clock call hands the sends logged so far on: read them before it.
    _forward(pd.p, pd.rt_p, 3.0)
    dones = [e for e in pd.rt_p.send_log if e[0] == DONE]
    _forward(pd.p, pd.rt_p, 3.25)
    dones += [e for e in pd.rt_p.send_log if e[0] == DONE]
    [(_, _, arrival)] = dones
    return send, arrival


def test_notice_at_forward_stamps_the_notice_at_the_send_s_end_from_its_last_forward(
    geometry, monkeypatch, tmp_path, seq_factory  # noqa: F811
):
    """The forward at 3 s computes the prompt's end: the send hands off then
    and is decided to its end there, its notice arriving one hop after its
    last write, before the next forward's poll."""
    send, arrival = _decided_at(geometry, monkeypatch, tmp_path, seq_factory, on=True)
    assert send.handoff == 3.0
    assert send.done == max(send.writes[-1][1], 3.0) < 3.25
    assert arrival == pytest.approx(send.done + L)


def test_unset_the_notice_leaves_at_the_next_poll_that_finds_the_send_done(
    geometry, monkeypatch, tmp_path, seq_factory  # noqa: F811
):
    """Unset, the poll at 3 s comes before the handoff: the 3.25 s forward's
    poll decides the send and its notice leaves then, after the send's end."""
    send, arrival = _decided_at(geometry, monkeypatch, tmp_path, seq_factory, on=False)
    assert send.done < 3.25
    assert arrival == pytest.approx(3.25 + L)


def test_notice_at_forward_is_refused_under_a_serving_stage_or_a_pipeline(monkeypatch):
    check = connector_module.notice_at_forward_check
    assert check(True, True, None, 1) is False, "unset"
    monkeypatch.setenv(connector_module.NOTICE_AT_FORWARD, "1")
    assert check(True, True, None, 1) is True
    assert check(False, True, None, 1) is False, "decode"
    assert check(True, False, None, 1) is False, "no chunked transfer"
    with pytest.raises(ValueError, match="serving stage"):
        check(True, True, object(), 1)
    with pytest.raises(ValueError, match="one prefill stage"):
        check(True, True, None, 2)
