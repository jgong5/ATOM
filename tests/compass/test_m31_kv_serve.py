# SPDX-License-Identifier: MIT
"""A pipelined prefill stage serving its own P->D KV writes, and the opt-in
switches the M3.1 kit runs on it (#3720), each off by default:

* **Link serve fields.** A link stating every ``serve_*`` field (`ServeModel`)
  prices each stage's share of a transfer where its stage worker serves it,
  each call gathered behind the work its host had enqueued (`DeviceQueue`);
  each stage tells decode when its writes are done.
* **KV_SEND_POOL**: a stage starts a transfer once its writes fit the send pool
  (`pool_starts`). **KV_TAKE_ARRIVAL**: it takes write requests across decode
  instances by arrival (`arrival_merge`).
* **KV_SERIAL_SLOTS**: the pool's threads as CPython runs them (`SendWorkers`);
  the slots of workers {0, 6, 10, 14} wait the complete-view queue ahead;
  writes are decided also at each forward's price.
* **KV_CALL_GAP / KV_CALL_LAW**: a write's calls spaced by the law's gap on the
  write tasks in service (`settle_serial`).
* **KV_CALL_NIC_PS**: the calls share the stage's NIC as a fair-share fluid
  behind one issue token (`NicPS`, `settle_ps`); **KV_CALL_NIC_STORE**: the
  Store's get / put windows join it.
* **KV_NOTICE_AT_DONE**: the stage's LP stops at its next transfer's end
  (`first_done`), so each write-done leaves at its transfer's end.
* **KV_HELPER_HOST**: a send worker's host time read on m, the writes in
  service less the calls on the wire (`HelperHost`).
"""

import collections
import copy
import dataclasses
import functools
import json
import math
import pickle
import queue
import socket
import threading
from types import SimpleNamespace

import pytest
from conftest import atom_config_double
from test_kv_remote_prefill import L, Script, runtime
from test_kv_remote_prefill import connector as built_half
from test_spec_schema import DOCUMENT

from compass.core import runtime as clock
from compass.core.clock import LpId
from compass.core.runtime import LPRuntime
from compass.cost.kv_transfer import Scope, ServeModel, TransferModel
from compass.cost.spec import MachineSpec
from compass.engines.atom.kv import connector, mooncake_store, stage_stream, transfer
from compass.engines.atom.kv.connector import (
    TRANSFER_KEY,
    WRITE_DONE_KEY,
    WRITE_REQ_KEY,
)
from compass.engines.atom.kv.helper_host import HELPER_HOST, HelperHost, helper_host_on
from compass.engines.atom.kv.stage_stream import Copy, StageTimeline, StreamCopies
from compass.engines.atom.kv.transfer import (
    CallLaw,
    DeviceQueue,
    NicPS,
    PSLaw,
    SendWorkers,
    SerialServe,
    StageServe,
    Wire,
    first_done,
    pool_starts,
    settle_ps,
    settle_serial,
)
from compass.engines.atom.topology import prefill_decode_table, single_engine_table

INF = math.inf
# one call a write of <= 4 bytes, moved in 2 s after 0.1 s; a write's first call gathers 0.5 s first
SERVE = ServeModel(chunk_bytes=4, call_bandwidth_bytes_per_s=2.0, call_s=0.1, gather_s=0.5, gather_one_s=0.0,
                   stagger_s=0.0, device_wait=0.2, writes=4)
ONE = dataclasses.replace(SERVE, writes=1)
LAW = CallLaw(gap_g0_s=0.1, gap_g1_s=0.05, gap_k_s=1.0, gap_c1_s=1.0, gap_c2_s=0.0, call_c0_s=0.1)
FLAT = CallLaw(gap_g0_s=0.1, gap_g1_s=0.0, gap_k_s=1.0, gap_c1_s=0.0, gap_c2_s=0.0, call_c0_s=0.1)
# alone 4 B/s; two calls 6 / 2 = 3 B/s each; a get weighs 1.5 calls, a put 0.5
PS = PSLaw(call_ps_c0_s=0.1, call_ps_solo_bytes_per_s=4.0, call_ps_nic_bytes_per_s=6.0, call_ps_get_weight=1.5,
           call_ps_put_weight=0.5, call_ps_issue_hold_s=0.0)
ENVS = (connector.SEND_POOL, connector.TAKE_ARRIVAL, connector.SERIAL_SLOTS, connector.HOST_LAUNCH_POOL,
        stage_stream.LAUNCHED_ENV, transfer.CALL_GAP, transfer.CALL_LAW, transfer.CALL_NIC_PS, connector.NOTICE_AT_DONE,
        connector.CALL_NIC_STORE, transfer.GET_NIC, transfer.PUT_NIC, HELPER_HOST)


@pytest.fixture
def clean(monkeypatch):
    for env in ENVS:
        monkeypatch.delenv(env, raising=False)
    return monkeypatch


def law_file(tmp_path, drop=None, put=(), **more):
    law = {f.name: getattr(FLAT, f.name) for f in dataclasses.fields(CallLaw)}
    law |= {f.name: getattr(PS, f.name) for f in dataclasses.fields(PSLaw)}
    law.pop(drop, None)
    law.update(put)
    p = tmp_path / "law.json"
    p.write_text(json.dumps({"law": law, "provenance": "test", **more}))
    return str(p)


def job(serve, a, nbytes, workers, launched=lambda e: e, hh=None):
    j = SerialServe(serve, a, nbytes, workers, connector.SERIAL_WORKERS, launched)
    if hh is not None:
        j.hh, j.hh_b = hh, [0.0] * len(j.writes)
    return j


class Sent:
    def __init__(self):
        self.msgs = []

    def send(self, body, at=None):
        self.msgs.append((pickle.loads(body)[0], at))


class Stage(SimpleNamespace):
    """Weak-referenceable and hashable by identity, for `connector._SERVING`."""

    __hash__ = object.__hash__


def stage(cap=16, *, serial=True, law=None, gap=True, ps=None, hh=None, serve=SERVE, stage_no=1, pp=4, now=-1.0,
          msgs=(), take_arrival=False, latency=0.01):
    """A serving stage as the connector's `__init__` leaves it; write requests
    ``(pair, (transfer, bytes, arrival, rank))`` queued in `msgs`."""
    cls = connector.SimulatedKVConnectorScheduler
    st = Stage(_jobs=[], _queue=DeviceQueue(), _tasks_ended=[], _done_socks={p: Sent() for p in ("A", "B", "D0", "D1")},
               _latency_s=latency, _stage=stage_no, _pp_size=pp, _serve=serve, _dp_rank=0, _aborted=set(),
               _transfer=[SimpleNamespace(bytes_moved=lambda b: b)] * pp, _rt=SimpleNamespace(now=now),
               _pool_waiting=collections.deque(), _pool_ends=[], _pool_floor=-INF, _pool_cap=cap,
               _serial=SendWorkers(cap) if serial and cap else None, _serial_tl=StageTimeline(), _serial_l0=-INF,
               _call_law=law, _call_gap=gap, _wspans=Wire(), _call_said=False,
               _nic=NicPS(ps) if ps else None, _hh=hh, _take_arrival=take_arrival, _stop_at=None, _stop_of=None,
               _stops=[0, 0], _pending=list(msgs))
    for name in ("_serve_settle", "_serial_add", "_take_write_requests", "_serve_poll", "_serve_take", "_next_stop",
                 "_at_stop"):
        setattr(st, name, functools.partial(getattr(cls, name), st))

    def requests():
        while st._pending:
            yield st._pending.pop(0)

    st._write_requests = requests
    return cls, st


def done_at(st, pair="A"):
    return dict(st._done_socks[pair].msgs)


# -- the link's serve fields and a stage's writes ----------------------------------------------------------------------


def _spec(**fields):
    document = copy.deepcopy(DOCUMENT)
    document["interconnect"].setdefault(
        "inter_node", {"link_bandwidth_bytes_per_s": 5.0e10, "link_latency_s": 2e-4, "derate": 0.3}
    )
    document["interconnect"]["inter_node"].update(fields)
    return MachineSpec.from_mapping(document)


def test_a_link_states_every_serve_field_or_none():
    assert ServeModel.from_spec(_spec(), Scope.INTER_NODE) is None
    assert TransferModel.from_spec(_spec(), 100, Scope.INTER_NODE).serve is None  # priced as before
    fields = {"serve_chunk_bytes": 8388608, "serve_call_bandwidth_bytes_per_s": 8.0e9, "serve_call_s": 3.0e-4,
              "serve_gather_s": 2.5e-3, "serve_gather_one_s": 9.0e-3, "serve_stagger_s": 1.4e-3, "serve_device_wait": 0.7}
    with pytest.raises(ValueError, match="serve_stagger_s"):
        ServeModel.from_spec(_spec(**{k: v for k, v in fields.items() if k != "serve_stagger_s"}), Scope.INTER_NODE)
    for name, v in [*((name, 10**400) for name in fields), ("serve_chunk_bytes", math.inf)]:
        spec = SimpleNamespace(values={f"interconnect.inter_node.{k}": x for k, x in (fields | {name: v}).items()})
        with pytest.raises(ValueError, match=f"link's {name} must be a number"):
            ServeModel.from_spec(spec, Scope.INTER_NODE)
    model = TransferModel.from_spec(_spec(**fields), 100, Scope.INTER_NODE)
    assert model.serve == ServeModel(8388608, 8.0e9, 3.0e-4, 2.5e-3, 9.0e-3, 1.4e-3, 0.7) and model.serve.writes == 1
    with pytest.raises(ValueError, match="share of the device's backlog|fraction"):
        ServeModel(4, 1.0, 0.0, 0.0, 0.0, 0.0, 1.5)


def test_the_device_reaches_what_its_host_enqueued_by_then():
    q = DeviceQueue()
    assert q.reached(1.0) == 1.0  # no forward: nothing to wait for
    q.add(1.0, 2.0, 1.0, 3.5)  # enqueued over [1, 2], run over [1, 3.5]
    assert (q.reached(0.5), q.reached(1.5), q.reached(3.0), q.reached(5.0)) == (0.5, pytest.approx(2.25), 3.5, 5.0)
    with pytest.raises(ValueError, match="in order"):
        q.add(0.5, 0.8, 7.0, 8.0)
    q = DeviceQueue()
    q.add(0.0, 1.0, 0.0, 2.0)
    q.add(1.0, 2.0, 5.0, 6.0)  # its device waited until 5 for its input: in the queue its 1 s runs from 2
    assert q.reached(2.5) == pytest.approx(3.0)


def test_a_stage_s_writes_wait_the_gather_and_each_call_s_ask():
    model = ServeModel(4, 2.0, 0.1, 1.0, 2.0, 0.5, 1.0, writes=2)
    job_ = StageServe(model, 10.0, 6)  # two writes of 3 bytes, one call each, the second 0.5 s later
    assert job_.n == 1 and job_.advance(INF, DeviceQueue()) == pytest.approx(10.0 + 0.5 + 1.0 + 2.0 + 0.1 + 1.5)
    # Decided at 1, the first call (asked at 0) is fixed; the second, asked at 2, waits for a forward launched at 1.5
    serve = ServeModel(4, 2.0, 0.0, 0.0, 0.0, 0.0, 1.0, writes=1)
    q, job_ = DeviceQueue(), StageServe(serve, 0.0, 8)
    assert job_.advance(1.0, q) is None and job_.next_ask() == 2.0
    q.add(1.5, 1.8, 1.5, 10.0)
    assert job_.advance(3.0, q) == pytest.approx(10.0 + 2.0)


HOPS = dict(admission_s=0.54e-3, ipc_s=L, stream_s=L, router_s=L, kv_write_req_s=L)


def _kv(table):
    return sorted(c.name for lp in table.registry.ids() for c in table.channels_from(lp) if ":kv_write" in c.name)


def test_a_serving_prefill_takes_a_write_request_and_tells_decode_on_each_stage():
    assert _kv(prefill_decode_table(**HOPS, prefill_pp=2)) == ["engine-D->engine-P-pp0:kv_write_req"]
    assert _kv(prefill_decode_table(**HOPS, prefill_pp=2, serve=True)) == [
        "engine-D->engine-P-pp0:kv_write_req",
        "engine-D->engine-P-pp1:kv_write_req",
        "engine-P-pp0->engine-D:kv_write_done",
        "engine-P-pp1->engine-D:kv_write_done",
    ]


def _ports(n):
    """`n` consecutive free ports' first."""
    for _ in range(50):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            base = probe.getsockname()[1]
        socks = []
        try:
            for p in range(base, base + n):
                s = socket.socket()
                socks.append(s)
                s.bind(("127.0.0.1", p))
            return base
        except OSError:
            continue
        finally:
            for s in socks:
                s.close()
    raise RuntimeError("no free ports")


@pytest.fixture
def served(monkeypatch):
    """Decode, and stage 1 of a three-stage prefill whose link serves on stages
    (calls of 4 bytes at 2 B/s, 0.1 s a call, a 1 s gather and 2 s more over
    the calls, the device's whole backlog); the head's write-request end is a
    bare socket."""
    import zmq

    from atom.kv_transfer.disaggregation.factory import KVConnectorFactory

    table = prefill_decode_table(**HOPS, prefill_pp=3, serve=True)
    lps = ("engine-D", "engine-P-pp1")
    rts = {lp: LPRuntime(clock.LpId(lp), table, Script()) for lp in lps}
    for rt in rts.values():
        rt.start_run()
    req, done = _ports(3), _ports(3)
    model = TransferModel(L, 1.0, 4, serve=ServeModel(4, 2.0, 0.1, 1.0, 2.0, 0.5, 1.0, writes=2))
    kv = {"kv_connector": "compass", TRANSFER_KEY: (model,) * 3, WRITE_REQ_KEY: f"tcp://127.0.0.1:{req}",
          WRITE_DONE_KEY: f"tcp://127.0.0.1:{done}"}
    halves = {}
    for lp in lps:  # decode binds a notice socket per stage: built first
        monkeypatch.setattr(clock, "_installed", rts[lp])
        parallel = SimpleNamespace(data_parallel_rank=0, data_parallel_size=1)
        producer = lp != "engine-D"
        if producer:
            parallel.pipeline_parallel_rank = 1
        halves[lp] = KVConnectorFactory.create_connector(
            atom_config_double(
                kv_transfer_config={**kv, "kv_role": "kv_producer" if producer else "kv_consumer"},
                kv_cache_block_size=4, pipeline_parallel_size=3 if producer else 1, parallel_config=parallel,
            ),
            role="scheduler",
        )
    monkeypatch.setattr(clock, "_installed", None)
    head = zmq.Context.instance().socket(zmq.PULL)
    head.bind(f"tcp://127.0.0.1:{req}")
    yield SimpleNamespace(rts=rts, d=halves["engine-D"], mid=halves["engine-P-pp1"])
    head.close(linger=0)


def test_a_middle_stage_serves_its_writes_and_tells_decode(served):
    """Two blocks of 4 bytes, a call a write: write 0, asked at 0.5, waits for
    the half of a forward the host had enqueued by then (device until 10),
    write 1, asked at 1, for all of it (until 20); each then pays the gather,
    its call and 2 s of bytes; the notice is stamped at its end."""
    stage_, rt = served.mid, served.rts["engine-P-pp1"]
    assert stage_.enable_chunked_transfer, "it polls at the head's idle cadence"
    pair = ("engine-D", 0)
    stage_.served_forward((0.0, 1.0, 0.0, 20.0))
    stage_._serve_take(pair, "t", 0.5, 2)
    assert stage_._jobs and stage_.has_pending_work()
    rt.conn.grants.append((1.0, {}))
    rt.advance_to(1.0)
    assert stage_.has_pending_work() is False
    (notice,) = [e for e in rt.send_log if ":kv_write_done" in e[0]]
    assert notice[0] == "engine-P-pp1->engine-D:kv_write_done"
    assert notice[2] == pytest.approx(1.0 + 19.0 + (1.0 + 2.0) + 0.1 + 2.0 + L)
    stage_._serve_take(pair, "u", 2.0, 0)  # no block to write (decode holds the prompt): done at its arrival
    assert [e for e in rt.send_log if ":kv_write_done" in e[0]][-1][2] == pytest.approx(2.0 + L) and not stage_._jobs


def test_decode_posts_to_every_stage_and_waits_for_each_one_s_notice(served):
    d, rt = served.d, served.rts["engine-D"]
    assert set(d._socks) == {(f"engine-P-pp{k}", 0) for k in range(3)}
    assert list(d._peers.values()) == ["engine-P-pp0"], "a release goes to the head"
    seq = SimpleNamespace(id="y", prompt_token_ids=[1, 2, 3])
    seq.kv_transfer_params = params = {"transfer_id": "t", "remote_pp_size": 3, "dp_rank": 0}
    d._listening["t"] = [seq, 3, -INF]
    d._queued.append(("y", params, 3))
    d._post(1.0)
    assert sorted(e[0] for e in rt.send_log) == [f"engine-D->engine-P-pp{k}:kv_write_req" for k in range(3)]
    assert not d._due and d.has_pending_work()


# -- KV_SEND_POOL and KV_TAKE_ARRIVAL ----------------------------------------------------------------------------------


def test_the_send_pool_is_the_deployment_s_and_only_a_serving_producer_s(clean):
    assert not connector.send_pool_on() and connector.send_pool_cap({}, SERVE, True) is None
    clean.setenv(connector.SEND_POOL, "1")
    assert connector.send_pool_cap({}, SERVE, True) == 16  # ATOM's default
    multi = {"connectors": [{"kv_role": "kv_consumer", "num_worker_threads": 2},
                            {"kv_role": "kv_producer", "num_worker_threads": 12}]}
    assert connector.send_pool_cap(multi, SERVE, True) == 12
    assert connector.send_pool_cap({}, SERVE, False) is None and connector.send_pool_cap({}, None, True) is None
    with pytest.raises(ValueError, match="never fit"):
        connector.send_pool_cap({"kv_role": "kv_producer", "num_worker_threads": 3}, SERVE, True)


def test_a_full_pool_starts_a_request_at_the_end_that_frees_its_tasks_and_an_undecided_one_holds_it():
    got, floor = pool_starts([(1.0, "a"), (2.0, "b")], 16, 4, 0, INF, [], -INF)
    assert got == [("a", 1.0, 4), ("b", 2.0, 8)] and floor == 2.0  # room: each at its arrival
    ends = [(5.0, 4), (3.0, 4), (9.0, 4)]  # decided transfers, 12 tasks until 3 s
    got, _ = pool_starts([(1.0, "a"), (1.5, "b")], 16, 4, 4, INF, ends, -INF)
    assert got == [("a", 3.0, 16)]  # 'b' would start past the new undecided one's start: next settle
    # 12 tasks of undecided transfers that could end at 3 s: a start at 4 s waits until they are decided
    assert pool_starts([(1.0, "a")], 16, 4, 12, 3.0, [(4.0, 4)], -INF) == ([], -INF)
    # KV_SERIAL_SLOTS' strict starts never pass an undecided write
    assert pool_starts([(2.0, "a")], 16, 4, 4, 1.5, [], -INF, strict=True) == ([], -INF)


def test_a_stage_starts_what_fits_and_the_rest_once_the_pool_frees(clean):
    cls, st = stage(8, serial=False, latency=0.0)
    for i, pair in enumerate("AAB"):
        cls._serve_take(st, pair, 10 + i, 0.0, 16)  # each 16 bytes: one call a write, done at a + 2.6 s
    assert len(st._jobs) == 2 and len(st._pool_waiting) == 1  # 8 tasks: two transfers, the third waits
    cls._serve_settle(st, 0.5)  # the two started end at 2.6 s; the third starts then
    assert len(st._jobs) == 1 and not st._pool_waiting and st._jobs[0][0].a == pytest.approx(2.6)
    cls._serve_settle(st, 3.0)
    done = sorted(st._done_socks["A"].msgs + st._done_socks["B"].msgs)
    assert done == [(10, pytest.approx(2.6)), (11, pytest.approx(2.6)), (12, pytest.approx(5.2))]
    cls, st = stage(None, serial=False, latency=0.0)  # unset: every transfer starts on arrival
    for i in range(6):
        cls._serve_take(st, "A", i, 0.0, 16)
    assert len(st._jobs) == 6 and not st._pool_waiting


def said(tid, a):
    return (tid, 16, a, 0)


def test_take_arrival_merges_the_pairs_by_arrival_and_needs_the_pool(clean):
    assert not connector.take_arrival_check(None, SERVE, True)  # unset: nothing asked, nothing refused
    clean.setenv(connector.TAKE_ARRIVAL, "1")
    assert connector.take_arrival_check(16, SERVE, True)
    assert not connector.take_arrival_check(None, SERVE, False) and not connector.take_arrival_check(None, None, True)
    with pytest.raises(ValueError, match="COMPASS_KV_SEND_POOL"):
        connector.take_arrival_check(None, SERVE, True)
    msgs = [("D0", said(1, 1.0)), ("D0", said(3, 3.0)), ("D1", said(2, 2.0)), ("D1", said(4, 0.5))]
    # D1's 0.5 after its 2.0 (its own order kept); across pairs by the next message's arrival
    assert [m[1][0] for m in connector.arrival_merge(iter(msgs))] == [1, 2, 4, 3]
    ties = [("D1", said(2, 1.0)), ("D0", said(1, 1.0)), ("D0", said(5, 0.1))]  # ties to the pair met first
    assert [m[1][0] for m in connector.arrival_merge(ties)] == [2, 1, 5]
    one = [("D0", said(i, a)) for i, a in enumerate((3.0, 1.0, 2.0))]
    assert connector.arrival_merge(one) == one  # one pair: as it is


def test_a_stage_s_pool_runs_in_arrival_order_across_decode_instances(clean):
    msgs = [("D0", said(1, 2.0)), ("D0", said(3, 2.2)), ("D1", said(2, 1.0))]  # D1's arrived first
    starts = {}
    for on in (False, True):
        cls, st = stage(16, serial=False, now=0.0, msgs=msgs, take_arrival=on)
        cls._take_write_requests(st)
        starts[on] = [(job_.a, tid) for job_, _, tid, _ in st._jobs]
    # unset: the FIFO holds D0's two first, so D1's 1.0 s request starts at the floor 2.2 s; on: each at its arrival
    assert starts[False] == [(2.0, 1), (2.2, 3), (2.2, 2)] and starts[True] == [(1.0, 2), (2.0, 1), (2.2, 3)]


# -- KV_SERIAL_SLOTS ---------------------------------------------------------------------------------------------------


def test_serial_slots_need_the_pool_and_the_complete_view(clean):
    assert connector.serial_slots_check(16, SERVE, True) is False  # unset: nothing
    clean.setenv(connector.SERIAL_SLOTS, "1")
    assert connector.serial_slots_check(16, SERVE, False) is False and connector.serial_slots_check(16, None, True) is False
    with pytest.raises(ValueError, match="COMPASS_KV_SEND_POOL"):
        connector.serial_slots_check(None, SERVE, True)
    with pytest.raises(ValueError, match="COMPASS_STORE_LAUNCHED_QUEUE"):
        connector.serial_slots_check(16, SERVE, True)
    clean.setenv(stage_stream.LAUNCHED_ENV, "1")
    assert connector.serial_slots_check(16, SERVE, True) is True
    assert connector.SERIAL_WORKERS == frozenset({0, 6, 10, 14})


def test_threads_are_created_only_when_none_is_idle_and_idle_ones_take_tasks_in_wait_order():
    p = SendWorkers(16)
    assert p.take(0.0, 6) == ([0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 5])  # a fresh pool: one thread per task
    for i, end in {2: 1.0, 0: 1.1, 5: 1.2, 1: 1.3, 4: 1.4, 3: 1.5}.items():
        p.free(i, end)
    assert p.take(2.0, 4) == ([2, 0, 5, 1], [])  # the four longest waiting, in order, none created
    assert p.take(2.1, 1)[0] == [3]  # 4 was woken by the drain's last release and waits again behind 3
    assert p.take(2.2, 3) == ([4, 6, 7], [6, 7])  # one idle, two created, named in creation order
    with pytest.raises(ValueError, match="no room"):
        SendWorkers(2).take(0.0, 3)


def test_only_a_serialized_worker_s_slots_wait_the_complete_view_ahead():
    tl = StageTimeline()
    tl.add(0.0, 1.0, 0.0, 2.0)  # a forward launched over [0, 1] s, its device run [0, 2] s
    tl.add(1.0, 2.0, 2.0, 6.0)
    serve = dataclasses.replace(ONE, call_bandwidth_bytes_per_s=4.0, call_s=0.0, gather_s=0.0)
    j = job(serve, 0.5, 8, [0], tl.launched)  # two calls of 4 bytes, 1 s each
    # call 1 asked at 0.5: half the first forward queued, device at 1.0 -> waits 0.5, ends 2.0;
    # call 2 asked at 2.0: both launched, device ends 6.0 -> waits 4.0 (a long gap), ends 7.0
    assert j.advance(100.0) == pytest.approx(7.0) and j.waited[0] == pytest.approx(4.5) and j.long[0] == 1
    free = job(serve, 0.5, 8, [1], tl.launched)
    assert free.advance(100.0) == pytest.approx(2.5) and free.long == [0]  # not on the queue: no wait


def test_the_pool_and_pd_tasks_count_each_write_until_its_own_end(clean):
    clean.setenv(connector.HOST_LAUNCH_POOL, "1")
    cls, st = stage(8)
    st._serial_tl.add(-1.0, -0.99, -1.0, 10.0)  # 10 s of queued work at 0: worker 0's and 6's slots wait for it
    for pair, tid in (("A", 1), ("A", 2), ("B", 3)):
        cls._serve_take(st, pair, tid, 0.0, 16)
    assert [j[0].workers for j in st._jobs] == [[0, 1, 2, 3], [4, 5, 6, 7]] and len(st._pool_waiting) == 1
    assert cls.pd_tasks(st, 0.0) == [(0.0, INF, 1)] * 8  # undecided: each write a task
    cls._serve_settle(st, 0.5)
    # the free writes end at 2.6 s; the third transfer starts then on four of the six freed
    (job3, *_), = [j for j in st._jobs if j[2] == 3]
    assert job3.a == pytest.approx(2.6) and job3.workers == [1, 2, 3, 4]
    assert sorted(e for _, e, _ in cls.pd_tasks(st, 3.0) if e < INF) == [pytest.approx(12.6)] * 2


@pytest.mark.parametrize("stage_no,pp", [(0, 1), (1, 2), (3, 4)])
def test_every_stage_waits_on_its_own_timeline_the_last_included(clean, stage_no, pp):
    cls, st = stage(16, stage_no=stage_no, pp=pp)
    cls.served_forward(st, (-1.0, -0.99, -1.0, 10.0))  # not seen at its price: joins at its return
    assert st._serial_tl.launched(0.5) == pytest.approx(10.0)
    cls._serve_take(st, "A", 1, 0.0, 16)
    cls._serve_settle(st, 0.5)
    assert done_at(st)[1] == pytest.approx(10.0 + 0.6 + 2.0 + 0.01)  # worker 0's slot waited the queue ahead


def test_the_notice_leaves_at_the_transfer_s_end_decided_at_the_forward_s_price(clean):
    cls, st = stage(16, now=0.0)
    cls._serve_take(st, "A", 1, 0.0, 32)  # two calls a write: the first decided now, ends 2.6 s; the second asked then
    st._rt.now = 1.0
    reply = SimpleNamespace(device_window=(1.0, 1.05, 1.0, 1.5), predicted_s=3.8, out_s=0.2)
    cls.serial_priced(st, reply)  # the forward's price at 1 s; it returns at 5 s, its device is done by 1.5 s
    assert st._done_socks["A"].msgs == [(1, pytest.approx(4.71))]  # at the end (4.7 s) + latency, not the return's
    cls.served_forward(st, reply.device_window)  # its return: already in, not added twice
    assert st._serial_tl._l0 == [1.0] and len(st._done_socks["A"].msgs) == 1


def test_the_price_hook_reaches_the_serving_stages_on_each_reply(clean):
    seen = []
    clean.setattr(stage_stream, "PRICE_HOOKS", [], raising=False)
    clean.setattr(connector, "_PRICE_HOOKED", [], raising=False)
    st = Stage(_serial=object(), serial_priced=seen.append)
    connector._SERVING.add(st)
    try:
        connector._hook_price()
        connector._hook_price()  # once a process
        reply = SimpleNamespace(device_window=(0.0, 1.0, 0.0, 1.0), predicted_s=1.0)
        stage_stream.on_reply(reply)
        stage_stream.on_reply(SimpleNamespace(predicted_s=1.0))  # no window: not a forward of the stage
    finally:
        connector._SERVING.discard(st)
    assert seen == [reply] and len(stage_stream.PRICE_HOOKS) == 1


# -- KV_CALL_GAP / KV_CALL_LAW -----------------------------------------------------------------------------------------


def test_the_call_gap_and_its_law(clean, tmp_path):
    assert connector.call_law_check(True, SERVE, True) is None  # unset: nothing
    clean.setenv(transfer.CALL_GAP, "1")
    assert connector.call_law_check(True, SERVE, False) is None and connector.call_law_check(True, None, True) is None
    with pytest.raises(ValueError, match="COMPASS_KV_SERIAL_SLOTS"):
        connector.call_law_check(False, SERVE, True)
    with pytest.raises(ValueError, match="COMPASS_KV_CALL_LAW"):
        connector.call_law_check(True, SERVE, True)
    clean.setenv(transfer.CALL_LAW, law_file(tmp_path))
    assert connector.call_law_check(True, SERVE, True) == FLAT
    clean.setenv(transfer.CALL_LAW, law_file(tmp_path, drop="call_c0_s"))
    with pytest.raises(ValueError, match="states no call_c0_s"):
        connector.call_law_check(True, SERVE, True)
    for cls in (CallLaw, PSLaw):
        for name in (f.name for f in dataclasses.fields(cls)):
            with pytest.raises(ValueError, match=f"{name} is an integer too large"):
                cls.load(law_file(tmp_path, put={name: 10**400}))
            assert getattr(cls.load(law_file(tmp_path, put={name: math.inf})), name) == math.inf  # as stated
    with pytest.raises(ValueError, match="must not be negative"):
        CallLaw(-0.1, 0.0, 1.0, 0.0, 0.0, 0.1)
    with pytest.raises(ValueError, match="must be positive"):
        CallLaw(0.1, 0.0, 0.0, 0.0, 0.0, 0.1)
    assert LAW.gap(0) == pytest.approx(0.1) and LAW.gap(3) == pytest.approx(0.25)
    cal = CallLaw(0.000378, 0.000273, 0.020836, 0.0009456, 0.0008898, 0.000222)
    assert cal.gap(1) * 1e3 == pytest.approx(0.378 + 0.273 * (0.9456 + 0.8898) / 20.836)


def test_the_wire_counts_spans_at_an_instant_and_forgets_exactly():
    w = Wire()
    for s, e in ((0.0, 2.0), (1.0, 3.0), (2.5, 4.0)):
        w.add(s, e)
    assert [w.count(t) for t in (0.0, 1.0, 2.0, 2.5, 3.5, 4.0)] == [1, 2, 1, 2, 1, 0]
    w.forget_before(2.2)
    assert len(w) == 2 and [w.count(t) for t in (2.5, 3.5, 4.0)] == [2, 1, 0]


def test_the_gap_falls_only_between_the_calls_of_one_write():
    j = job(dataclasses.replace(SERVE, writes=2), 0.0, 24, [1, 2])
    settle_serial([j], 100.0, False, FLAT, True, Wire(), 16)
    assert j.advance(100.0) == pytest.approx(7.0)  # 0.5 + 2.1, +0.1, 2.1, +0.1, 2.1: none before the first or after the last
    assert j.gapped == [pytest.approx(0.2)] * 2 and j.calls == [3, 3]


def test_the_gap_reads_the_write_tasks_in_service_at_the_call_s_end():
    a, b, c = job(ONE, 0.0, 8, [1]), job(ONE, 1.0, 12, [2]), job(ONE, 10.0, 4, [3])
    spans = Wire()
    settle_serial([a, b, c], 100.0, False, LAW, True, spans, 16)
    # a: call 0.5-2.6, tasks a + b = 2 -> gap 0.2; its last 2.8-4.9
    # b: call 1.5-3.6, tasks 2 -> 0.2; 3.8-5.9, a ended at 4.9, c not started -> 1 -> 0.15; 6.05-8.15
    assert a.advance(100.0) == pytest.approx(4.9) and b.advance(100.0) == pytest.approx(8.15)
    assert a.wsum == [2] and b.wsum == [3] and c.wsum == [0] and c.advance(100.0) == pytest.approx(12.6)
    assert spans.count(5.0) == 1 and spans.count(10.5) == 1  # b, then c
    capped = [job(ONE, 0.0, 8, [1]), job(ONE, 1.0, 12, [2])]
    settle_serial(capped, 100.0, False, LAW, True, Wire(), 1)
    assert capped[0].wsum == [1] and capped[1].wsum == [2]  # the pool's cap


def test_a_zero_law_decides_as_serial_slots_alone_and_only_calls_asked_by_until():
    tl = StageTimeline()
    tl.add(0.0, 1.0, 0.0, 2.0)
    tl.add(1.0, 2.0, 2.0, 6.0)
    base = [job(SERVE, a, 40, [0, 1, 6, 7], tl.launched) for a in (0.0, 0.3)]
    for j in base:
        j.advance(100.0)
    new = [job(SERVE, a, 40, [0, 1, 6, 7], tl.launched) for a in (0.0, 0.3)]
    settle_serial(new, 100.0, False, CallLaw(0.0, 0.0, 1.0, 0.0, 0.0, 0.1), True, Wire(), 16)
    for x, y in zip(base, new):
        assert y.advance(100.0) == x.done and y.writes == x.writes and y.waited == x.waited and y.long == x.long
    j = job(ONE, 0.0, 8, [1])
    settle_serial([j], 2.6, True, FLAT, True, Wire(), 16)  # before the horizon 2.6: the first call only
    assert j.calls == [1] and j.open_asks() == [pytest.approx(2.7)] and j.advance(2.6, before=True) is None
    settle_serial([j], 2.7, False, FLAT, True, Wire(), 16)
    assert j.calls == [2] and j.advance(2.7) == pytest.approx(4.8)


@pytest.mark.parametrize("stage_no,pp", [(0, 1), (3, 4)])
def test_every_stage_gaps_its_calls_the_last_included(clean, stage_no, pp):
    cls, st = stage(16, law=FLAT, stage_no=stage_no, pp=pp)
    cls.served_forward(st, (-1.0, -0.99, -1.0, 10.0))  # worker 0's slots wait the 10 s queued ahead
    cls._serve_take(st, "A", 1, 0.0, 32)  # 8 bytes a write: two calls each
    cls._serve_settle(st, 12.7)  # every call asked by then
    # worker 0: 10.5-12.6, +0.1, 12.7-14.8; the others 0.5-2.6, +0.1, 2.7-4.8
    assert done_at(st)[1] == pytest.approx(14.8 + 0.01) and st._jobs == []
    assert sorted(e for e, _ in st._pool_ends) == [pytest.approx(4.8)] * 3 + [pytest.approx(14.8)]
    assert st._call_said and len(st._wspans) == 1  # those ended before 12.7 - 5 s forgotten


# -- KV_CALL_NIC_PS and KV_CALL_NIC_STORE ------------------------------------------------------------------------------


def test_the_fluid_needs_the_gap_and_the_notice_at_done(clean, tmp_path):
    assert connector.ps_law_check(FLAT, ONE, True) is None  # unset: nothing
    clean.setenv(transfer.CALL_NIC_PS, "1")
    assert connector.ps_law_check(FLAT, ONE, False) is None and connector.ps_law_check(FLAT, None, True) is None
    with pytest.raises(ValueError, match="COMPASS_KV_CALL_GAP"):
        connector.ps_law_check(FLAT, ONE, True)  # a law, but the gap unset
    clean.setenv(transfer.CALL_GAP, "1")
    clean.setenv(transfer.CALL_LAW, law_file(tmp_path))
    with pytest.raises(ValueError, match="COMPASS_KV_NOTICE_AT_DONE"):
        connector.ps_law_check(FLAT, ONE, True)
    clean.setenv(connector.NOTICE_AT_DONE, "1")
    assert connector.ps_law_check(FLAT, ONE, True) == PS
    clean.setenv(transfer.CALL_LAW, law_file(tmp_path, drop="call_ps_issue_hold_s"))
    with pytest.raises(ValueError, match="states no call_ps_issue_hold_s"):
        connector.ps_law_check(FLAT, ONE, True)
    clean.delenv(transfer.CALL_NIC_PS)
    clean.setenv(connector.CALL_NIC_STORE, "1")  # the Store's windows go on the fluid: refused without it
    with pytest.raises(ValueError, match="COMPASS_KV_CALL_NIC_PS"):
        connector.ps_law_check(None, ONE, True)
    assert connector.ps_law_check(None, ONE, False) is None
    with pytest.raises(ValueError, match="must be positive"):
        dataclasses.replace(PS, call_ps_nic_bytes_per_s=0.0)
    assert PS.rate(1) == 4.0 and PS.rate(2) == 3.0 and PS.rate(3) == 2.0  # alone R; then C / n
    assert PS.rate(1, gets=1) == pytest.approx(6.0 / 2.5) and PS.rate(1, puts=2) == pytest.approx(3.0)


def settle(jobs, until=100.0, nic=None, law=FLAT, gap=False, spans=None):
    nic = nic or NicPS(PS)
    settle_ps(jobs, until, False, law, gap, nic, spans if spans is not None else Wire(), 16)
    return nic


def test_calls_on_the_wire_share_the_nic_and_a_later_one_slows_the_one_on_it():
    j = job(ONE, 0.0, 4, [1])
    assert not settle([j]).flows and j.advance(100.0) == pytest.approx(0.5 + 0.1 + 1.0) and j.nsum == [1]
    a, b = job(ONE, 0.0, 4, [1]), job(ONE, 0.0, 4, [2])
    settle([a, b])
    assert a.advance(100.0) == pytest.approx(0.5 + 0.1 + 8 / 6) == b.advance(100.0) and b.nsum == [2]
    a, b = job(ONE, 0.0, 4, [1]), job(ONE, 0.5, 4, [2])  # b posts at 1.0, a's bytes moving since 0.6
    settle([a, b])
    # a: 0.6-1.0 alone at 4 (1.6 B); 1.0-1.1 (b in its fixed part) at 3 -> .3 B; from 1.1 both at 3; then b alone at 4
    ea = 1.1 + (4 - 1.6 - 0.3) / 3.0
    assert a.advance(100.0) == pytest.approx(ea) and b.advance(100.0) == pytest.approx(ea + (4 - (ea - 1.1) * 3.0) / 4.0)


def test_a_store_window_takes_its_weight_and_the_issue_token_spaces_simultaneous_posts():
    j, nic = job(ONE, 0.0, 4, [1]), NicPS(PS)
    nic.gets.add(0.0, 1.0)  # the window ends mid-call: 0.6-1.0 at 2.4, then alone
    settle([j], nic=nic)
    assert j.advance(100.0) == pytest.approx(1.0 + (4 - 0.4 * 2.4) / 4.0)
    nic = settle([job(ONE, 0.0, 4, [1]), job(ONE, 0.0, 4, [2])], nic=NicPS(dataclasses.replace(PS, call_ps_issue_hold_s=0.25)))
    assert nic.token == pytest.approx(1.0)  # posted at 0.5 and, FIFO, 0.75, each holding it 0.25
    c = job(ONE, 5.0, 4, [3])  # asked long after: the token is free, no wait
    settle([c], nic=nic)
    assert c.advance(100.0) == pytest.approx(5.5 + 0.1 + 1.0)


def test_with_a_wide_nic_the_fluid_decides_as_settle_serial():
    wide = dataclasses.replace(PS, call_ps_nic_bytes_per_s=1e9, call_ps_solo_bytes_per_s=2.0)  # the serve model's call
    x = [job(dataclasses.replace(SERVE, writes=2), a, 24, [1 + i, 5 + i]) for i, a in enumerate((0.0, 0.3))]
    y = [job(dataclasses.replace(SERVE, writes=2), a, 24, [1 + i, 5 + i]) for i, a in enumerate((0.0, 0.3))]
    settle(x, nic=NicPS(wide), gap=True)
    settle_serial(y, 100.0, False, FLAT, True, Wire(), 16)
    for p, q in zip(x, y):
        assert p.advance(100.0) == pytest.approx(q.advance(100.0))
        assert p.gapped == pytest.approx(q.gapped) and p.wsum == q.wsum and p.calls == q.calls


def test_a_call_past_until_stays_undecided_with_a_lower_bound_ask():
    j = job(dataclasses.replace(SERVE, writes=2), 0.0, 16, [1, 2])  # two writes of 8 B: two calls each
    nic = settle([j], until=1.0)
    assert len(nic.flows) == 2 and j.calls == [1, 1] and [w[1] for w in j.writes] == [8, 8]  # bytes stay until the end
    end = 0.6 + 8 / 6  # both on the wire at 3 B/s
    assert j.advance(1.0) is None and j.open_asks() == [pytest.approx(end)] * 2
    settle([j], until=100.0, nic=nic)
    assert not nic.flows and j.advance(100.0) == pytest.approx(end + 0.1 + 8 / 6)


def test_the_stage_serves_on_its_fluid(clean, monkeypatch):
    cls, st = stage(16, law=FLAT, ps=PS)
    monkeypatch.setattr(connector, "settle_serial", lambda *a, **k: pytest.fail("settle_serial under CALL_NIC_PS"))
    cls._serve_take(st, "A", 1, 0.0, 16)  # four writes of 4 B, one call each, all posted at 0.5
    cls._serve_settle(st, 0.5)
    assert st._jobs and st._done_socks["A"].msgs == []  # on the wire, undecided at 0.5
    end = 0.6 + 16 / 6  # four calls at 1.5 B/s each, ending together
    cls._serve_settle(st, end)  # where KV_NOTICE_AT_DONE's stop lands
    assert done_at(st)[1] == pytest.approx(end + 0.01)
    assert sorted(e for e, _ in st._pool_ends) == pytest.approx([end] * 4)


def test_the_store_s_windows_reach_the_serving_stage_s_fluid(clean):
    stage_stream._WINDOWS_OUT.clear()
    seen = []
    sc = StreamCopies([{"load": 1, "save": 1}], [StageTimeline()], {"load": 0.0, "save": 0.0})
    sc.on_window = lambda k, kind, s, e: seen.append((k, kind, round(s, 9), round(e, 9)))
    sc.queue(Copy(0, "load", "l", 1.0, [(0.2, 0.01, 0.0), (0.3, 0.01, 0.05)], 8))
    sc.queue(Copy(0, "save", "s", 2.0, [(0.0, 0.02, 0.4), (0.1, None, 0.0)], 4))
    sc.advance(100.0)
    # window 1 after window 0's unpack kernel; a put after the pack kernel, none for a step with no kernel
    assert seen == [(0, "get", 1.0, 1.2), (0, "get", 1.21, 1.51), (0, "put", 2.02, 2.42)]
    st, other = SimpleNamespace(_nic=NicPS(PS)), SimpleNamespace(_nic=None)  # a stage without the fluid takes nothing
    clean.setattr(connector, "_SERVING", [st, other])
    connector.add_store_windows([("get", 1.0, 2.0), ("put", 1.5, 3.0)])
    assert st._nic.gets.count(1.5) == 1 and st._nic.puts.count(2.0) == 1 and st._nic.gets.count(2.5) == 0
    got = []
    clean.setattr(connector, "add_store_windows", lambda items: got.extend(items))
    rec = functools.partial(mooncake_store.StoreShell._record_window, SimpleNamespace(_per_stage=2))
    rec(0, "get", 1.0, 2.0)  # stage 0's first rank: at once
    rec(1, "get", 1.0, 2.0)  # stage 0's second rank: not on the served NIC
    rec(2, "put", 3.0, 4.0)  # stage 1's first rank: with the next metadata
    assert got == [("get", 1.0, 2.0)] and stage_stream._WINDOWS_OUT == {1: [("put", 3.0, 4.0)]}
    meta = SimpleNamespace(metas=[SimpleNamespace(), SimpleNamespace(compass_nic_windows={1: [("put", 3.0, 4.0)]})])
    assert stage_stream._windows_of(meta) == {1: [("put", 3.0, 4.0)]} and stage_stream._windows_of(SimpleNamespace()) is None
    stage_stream._WINDOWS_OUT.clear()


# -- KV_NOTICE_AT_DONE -------------------------------------------------------------------------------------------------


def test_the_notice_at_done_needs_the_serial_slots_and_the_law(clean):
    check = connector.notice_at_done_check
    assert check(True, LAW, SERVE, True) is False  # unset: nothing
    clean.setenv(connector.NOTICE_AT_DONE, "1")
    assert check(True, LAW, SERVE, False) is False and check(True, LAW, None, True) is False
    with pytest.raises(ValueError, match="COMPASS_KV_SERIAL_SLOTS"):
        check(False, LAW, SERVE, True)
    with pytest.raises(ValueError, match="COMPASS_KV_CALL_GAP"):
        check(True, None, SERVE, True)
    assert check(True, LAW, SERVE, True) is True
    every = connector.notice_take_every(SERVE, LAW)
    assert every == pytest.approx(0.5 + 0.1)  # gather + the call's fixed part: no write ends sooner after its request
    for nbytes in (1, 16, 64):
        j = job(SERVE, 0.0, nbytes, [1, 2, 3, 4])
        settle_serial([j], 100.0, False, LAW, True, Wire(), 16)
        assert min(w[0] for w in j.writes) > every


def _runtime(*replies):
    """An engine LP whose owner thread runs what `call` hands it, granted `replies` in turn."""

    class Conn:
        def __init__(self):
            self.replies, self.sent = list(replies), []

        def send(self, msg):
            self.sent.append(msg)

        def recv(self):
            return self.replies.pop(0)

    jobs = queue.Queue()

    def loop():
        while True:
            fn, box = jobs.get()
            try:
                box.put((True, fn()))
            except Exception as e:  # noqa: BLE001
                box.put((False, e))

    thread = threading.Thread(target=loop, daemon=True)
    thread.start()

    def call(fn, *args):
        box = queue.Queue()
        jobs.put((lambda: fn(*args), box))
        ok, value = box.get(timeout=10)
        if not ok:
            raise value
        return value

    table = single_engine_table(admission_s=0.54e-3, ipc_s=0.001, stream_s=0.002)
    return LPRuntime(LpId("engine"), table, Conn(), owner=thread), call


def _asks(rt):
    return [(m[0], m[1]) for m in rt.conn.sent]


def test_a_tar_stops_at_most_every_stop_every_and_a_ner_at_each_stop():
    rt, call = _runtime((10.2, {}))
    call(rt.advance_to, 10.2)
    assert _asks(rt) == [("TAR", 10.2)] and rt.stop_every == INF  # unset: one round, nothing called
    rt, call = _runtime((10.1, {}), (10.2, {}), (10.25, {}))  # a TAR is granted exactly what it asked
    seen = []
    rt.stop_fn, rt.on_stop, rt.stop_every, rt.now = (lambda: INF), seen.append, 0.1, 10.0
    call(rt.advance_to, 10.25)
    assert _asks(rt) == [("TAR", pytest.approx(10.1)), ("TAR", pytest.approx(10.2)), ("TAR", 10.25)]
    assert seen == [pytest.approx(10.1), pytest.approx(10.2)] and rt.now == 10.25
    rt, call = _runtime((10.1, {}), (10.3, {}), (11.0, {}))
    stops, seen = [10.1, 10.3], []
    rt.stop_fn = lambda: stops[0] if stops else INF
    rt.on_stop = lambda now: (seen.append(now), stops.pop(0))
    assert call(rt.next_event, 11.0) == 11.0  # returns only as the call it stands for
    assert _asks(rt) == [("NER", 10.1), ("NER", 10.3), ("NER", 11.0)] and seen == [10.1, 10.3]


def test_first_done_is_the_end_settle_serial_decides_and_changes_nothing():
    a, b = job(ONE, 0.0, 8, [1]), job(ONE, 1.0, 12, [2])
    spans = Wire()
    settle_serial([a, b], 1.0, False, LAW, True, spans, 16)  # a's first call decided
    before = ([list(w) for w in a.writes], [list(w) for w in b.writes], a.calls[:], len(spans))
    got = first_done([a, b], 1.0, LAW, True, spans, 16)
    assert ([list(w) for w in a.writes], [list(w) for w in b.writes], a.calls[:], len(spans)) == before
    settle_serial([a, b], 100.0, False, LAW, True, spans, 16)
    assert got == pytest.approx(min(a.advance(100.0), b.advance(100.0)))
    assert first_done([a, b], 1.0, LAW, True, Wire(), 16) == INF  # nothing left to decide


def test_a_request_taken_at_its_arrival_leaves_its_notice_at_its_end():
    req = ("A", (7, 32, 0.3, 0))  # transfer 7, 32 bytes: four writes of two calls each, arrived at 0.3
    cls, oracle = stage(law=LAW, now=0.3, msgs=[req])
    oracle._at_stop(0.3)
    (whole, *_), = oracle._jobs
    oracle._rt.now = 100.0
    cls._serve_settle(oracle, 100.0)
    end = whole.done  # deciding everything at once
    cls, st = stage(law=LAW, now=0.3, msgs=[req])
    st._at_stop(0.3)  # the arrival's grant: taken there; its first calls, asked at 0.3, decided
    (job_, *_), = st._jobs
    assert st._done_socks["A"].msgs == [] and job_.calls == [1, 1, 1, 1]
    stop = st._next_stop()
    assert stop == pytest.approx(end) and 0.3 < stop < INF  # projected = what deciding everything gives
    st._rt.now = stop
    st._at_stop(stop)
    assert st._done_socks["A"].msgs == [(7, pytest.approx(stop + 0.01))]
    assert st._jobs == [] and st._stops[0] == 2 and st._next_stop() == INF


# -- KV_HELPER_HOST ----------------------------------------------------------------------------------------------------

BASE = {"gap_k_s": 1.0, "gap_c1_s": 1.0, "gap_c2_s": 0.0}  # the gap's shape: g0 + g1 m
BINS = [[1, 2], [3, 4], [5, 6], [7, 9], [10, 13], [14, 16]]


def doc(head=0.0, a=0.0, b=0.0, g0=0.1, g1=0.0, m_fixed=None, **over):
    sizes = ("1", "2-8", "9+")
    return {"m_bins": BINS, "head_excess_s": {s: [head] * 6 for s in sizes}, "tail_a_s": {s: [a] * 6 for s in sizes},
            "tail_b_s": {s: [b] * 6 for s in sizes}, "gap_m_g0_s": g0, "gap_m_g1_s": g1, "m_fixed": m_fixed} | over


def test_the_helper_host_law_and_its_refusals(clean, tmp_path):
    h = HelperHost(doc(head=0.3, a=0.2, b=0.05, g0=0.2, g1=0.01), BASE)
    assert (h.bin(1), h.bin(3), h.bin(8), h.bin(40), h.bin(5.23)) == (0, 1, 3, 5, 2)
    assert h.head(1, 1) == 0.3 and h.tail(70, 15) == (0.2, 0.05) and h.gap(3) == pytest.approx(0.2 + 0.03)
    with pytest.raises(ValueError, match="tile"):
        HelperHost(doc(m_bins=[[1, 2], [4, 5]]), BASE)
    with pytest.raises(ValueError, match="must not be negative"):
        HelperHost(doc(b=-0.1), BASE)
    for over, name in (({"head": 10**400}, "head_excess_s"), ({"g0": 10**400}, "gap_m_g0_s"),
                       ({"g1": 10**400}, "gap_m_g1_s"),
                       ({"m_fixed": {"gap": 10**400, "head": 1, "tail": 1}}, "m_fixed")):
        with pytest.raises(ValueError, match=f"helper_host: {name}"):
            HelperHost(doc(**over), BASE)
    with pytest.raises(ValueError, match="helper_host: m_bins must end at a finite m"):
        HelperHost(doc(m_bins=[*BINS[:-1], [14, math.inf]]), BASE)
    placebo = HelperHost(doc(m_fixed={"gap": 3.75, "head": 5.23, "tail": 3.74}, g1=0.01), BASE)
    assert placebo.gap(1) == placebo.gap(16) == pytest.approx(0.1 + 0.0375)  # every lookup at its fixed m
    st = SimpleNamespace(is_producer=True, _serve=ONE, _pool_cap=16, _serial=SendWorkers(16), _call_law=FLAT,
                         _call_gap=True, _nic=NicPS(PS), _stage=2)
    assert connector.helper_host_check(st) is None  # unset: nothing
    clean.setenv(HELPER_HOST, "1")
    assert connector.helper_host_check(SimpleNamespace(**(st.__dict__ | {"is_producer": False}))) is None
    for missing, needs in (("_serial", "COMPASS_KV_SERIAL_SLOTS"), ("_call_law", "COMPASS_KV_CALL_GAP"),
                           ("_nic", "COMPASS_KV_CALL_NIC_PS")):
        with pytest.raises(ValueError, match=needs):
            connector.helper_host_check(SimpleNamespace(**(st.__dict__ | {missing: None})))
    clean.setenv(transfer.CALL_LAW, law_file(tmp_path, helper_host=doc(g0=0.25)))
    assert connector.helper_host_check(st).gap(1) == 0.25


def test_a_zero_helper_host_law_decides_as_the_unset_code():
    def run(law):
        jobs = [job(ONE, 0.0, 8, [1], hh=law), job(ONE, 0.1, 12, [2], hh=law), job(ONE, 0.3, 4, [3], hh=law)]
        settle(jobs, gap=True)
        return [j.advance(100.0) for j in jobs], [list(w) for j in jobs for w in j.writes], [j.gapped for j in jobs]

    assert run(HelperHost(doc(g0=0.1, g1=0.0), BASE)) == run(None)


def test_the_first_call_posts_the_head_excess_later_and_the_tail_follows_the_last_call():
    j = job(ONE, 0.0, 4, [1], hh=HelperHost(doc(head=0.3, a=0.2, b=0.05), BASE))
    spans = Wire()
    settle([j], gap=True, spans=spans)
    end = 0.5 + 0.3 + 0.1 + 1.0  # gather 0.5 + host excess 0.3, then c0 0.1 and 4 B alone at 4 B/s
    assert j.advance(100.0) == pytest.approx(end + 0.25)  # the write ends (its worker frees) after A + B
    assert j.notice_at() == pytest.approx(end + 0.2) and j.hh_b == [0.05]  # its write-done leaves after A
    assert spans.count(end + 0.24) == 1 and spans.count(end + 0.26) == 0  # in service through its tail


def test_the_gap_reads_m_the_writes_in_service_less_the_calls_on_the_wire():
    seen = []

    class Rec(HelperHost):
        def gap(self, m):
            seen.append(m)
            return 0.1

    law = Rec(doc(), BASE)
    settle([job(ONE, 0.0, 8, [1], hh=law), job(ONE, 0.0, 8, [2], hh=law)], gap=True)  # two 2-call writes, posted at 0.5
    # the first calls end together: the first decided still sees the other on the wire (2 - 1), the second 2
    assert seen[:2] == [1, 2]


def test_the_stage_sends_the_write_done_after_a_and_frees_the_workers_after_b(clean):
    cls, st = stage(16, serve=dataclasses.replace(ONE, writes=4), law=FLAT, ps=PS,
                    hh=HelperHost(doc(a=0.2, b=0.05), BASE))
    cls._serve_take(st, "A", 1, 0.0, 16)  # four writes of 4 B, one call each, all posted at 0.5
    (j, *_), = st._jobs
    assert j.hh is st._hh and j.hh_b == [0.0] * 4
    end = 0.6 + 16 / 6  # four calls at 1.5 B/s each, ending together
    w_end = first_done([j], 0.0, FLAT, True, Wire(), 16, writes=True, ps=st._nic)
    assert w_end == pytest.approx(end + 0.25)  # projected on copies, each with its own B
    cls._serve_settle(st, end + 0.2)  # where KV_NOTICE_AT_DONE's stop lands (first_done: the notice)
    assert done_at(st)[1] == pytest.approx(end + 0.2 + 0.01)  # write-done at end + A (+ the latency)
    assert sorted(e for e, _ in st._pool_ends) == pytest.approx([end + 0.25] * 4)  # workers free at end + A + B


# -- the switches' reader and the switches that take no effect --------------------------------------------------------

SWITCHES = [(connector.launch_pool_on, connector.HOST_LAUNCH_POOL), (connector.send_pool_on, connector.SEND_POOL),
            (connector.take_arrival_on, connector.TAKE_ARRIVAL), (connector.serial_slots_on, connector.SERIAL_SLOTS),
            (connector.call_nic_store_on, connector.CALL_NIC_STORE),
            (connector.notice_at_done_on, connector.NOTICE_AT_DONE), (transfer.call_gap_on, transfer.CALL_GAP),
            (transfer.call_nic_ps_on, transfer.CALL_NIC_PS), (transfer.get_nic_on, transfer.GET_NIC),
            (transfer.put_nic_on, transfer.PUT_NIC), (helper_host_on, HELPER_HOST)]


@pytest.mark.parametrize("read, name", SWITCHES, ids=[name for _, name in SWITCHES])
def test_a_serving_switch_is_on_at_1_off_unset_or_0_and_refused_otherwise(clean, read, name):
    assert read() is False
    for value, on in (("0", False), ("", False), ("1", True)):
        clean.setenv(name, value)
        assert read() is on
    for value in ("true", "2", "off"):
        clean.setenv(name, value)
        with pytest.raises(ValueError, match=f"{name}='{value}' is refused"):
            read()


#: The switches that price a serving stage's writes, which a producer whose link states no serving refuses.
UNSERVED = (connector.SEND_POOL, connector.TAKE_ARRIVAL, connector.SERIAL_SLOTS, transfer.CALL_GAP, transfer.CALL_NIC_PS,
            connector.CALL_NIC_STORE, transfer.GET_NIC, connector.NOTICE_AT_DONE, HELPER_HOST)


def test_a_serving_switch_is_refused_on_a_producer_whose_link_states_no_serving(clean):
    def build(role="kv_producer"):
        lp = "engine-P" if role == "kv_producer" else "engine-D"
        return built_half(runtime(lp), clean, TransferModel(L, 1.0, 4), kv_role=role, address=f"inproc://unserved-{lp}")

    for name in UNSERVED:
        clean.setenv(name, "1")
        with pytest.raises(ValueError, match=f"{name}=1 is refused: it prices a serving stage's writes, and this "
                                             "producer's link states no serving"):
            build()
        clean.delenv(name)
    clean.setenv(connector.SEND_POOL, "1")
    clean.setenv(connector.SERIAL_SLOTS, "1")
    with pytest.raises(ValueError, match=f"{connector.SEND_POOL}=1, {connector.SERIAL_SLOTS}=1 is refused"):
        build()
    assert build("kv_consumer")._serve is None  # decode serves nothing either way: built
    clean.delenv(connector.SEND_POOL)
    clean.delenv(connector.SERIAL_SLOTS)
    assert build()._serve is None  # none set: built as before


def _hooked(member=None, serve=SERVE, law=LAW):
    st = Stage(_rt=SimpleNamespace(me="engine-P-pp1", member=member, stop_fn=None, on_stop=None, stop_every=INF),
               _serve=serve, _call_law=law, _next_stop=lambda: INF, _at_stop=lambda now: None)
    connector._hook_stops(st)
    return st


def test_the_stops_take_an_lp_of_their_own_and_a_positive_cadence():
    st = _hooked()
    assert st._rt.stop_fn is st._next_stop and st._rt.stop_every == pytest.approx(0.5 + 0.1)
    with pytest.raises(ValueError, match="a second serving stage"):
        connector._hook_stops(st)
    # A DP member asks its group step's rounds in one call: a stop would split them.
    with pytest.raises(ValueError, match=f"{connector.NOTICE_AT_DONE}=1 is refused on a DP group's member LP"):
        _hooked(member="dp1")
    # No gather and no call's fixed part: every TAR round would stop where the clock stands.
    with pytest.raises(ValueError, match=r"here 0\.0 s: each round would stop where the clock stands"):
        _hooked(serve=dataclasses.replace(SERVE, gather_s=0.0), law=dataclasses.replace(LAW, call_c0_s=0.0))
