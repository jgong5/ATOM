# SPDX-License-Identifier: MIT
"""A DP member parks before its forward when the deployment offloads to `lmcache_mp`.

A member waiting on the lmcache MP server asks for time alone while its peers,
their forwards dispatched, wait on it in the predicted forward's gather. Each
peer's park stands in its rounds, the member's time moves alone, and the last
park releases every member at its clock. Between the DP state sync and the
park a member asks no TAR. A stop that answers the park, or another wait in a
step, ends the step before its forward, or before a completion is post-processed;
one that answers a command's pipeline drain ends the run there. Where a member's
step hook waits alone before `schedule()`, every member also parks at the prefill
delayer's all_reduce, and a stop met before it ends the step there.
"""

import json
import math
import queue
import threading
import uuid
from collections import deque
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
import zmq
from test_dp_member_step_end import collectives  # noqa: F401
from test_dp_slice import _deployment
from test_vertical_slice import _run_file

from atom.model_engine.async_proc import AsyncIOProcManager
from atom.model_engine.block_table_codec import BlockTableDeltaEncoder
from atom.model_engine.engine_core import DPEngineCoreProc, EngineCore
from atom.model_engine.engine_utility import EngineUtilityHandler
from atom.model_engine.pp_engine_core import PPEngineCoreProc
from atom.model_engine.prefill_delayer import PrefillDelayer
from atom.utils.distributed import utils
from compass.core import clock_transport
from compass.core import runtime as clock
from compass.core.clock import (
    NER,
    PARK,
    TAR,
    ClockAbort,
    ClockAuthority,
    LpId,
    Released,
)
from compass.core.runtime import LPRuntime, WrappedSocket
from compass.engines.atom import run as compass_run
from compass.engines.atom import topology

INF = math.inf
ENGINE, FRONTEND, TRAFFIC = compass_run.ENGINE, compass_run.FRONTEND, LpId("traffic")
REQUEST = "frontend->engine:request#dp1"
LMCACHE_MP = {"kv_connector": "lmcache_mp", "kv_role": "offload"}
STEP_S = 0.002


def _authority(tmp_path):
    run = json.loads(_run_file(tmp_path, data_parallel_size=2).read_text())
    ca = compass_run._RecordingAuthority(run)
    ca.on_request(TRAFFIC, NER, INF, [])
    return ca


def _grants(replies):
    return [(to[1], g) for to, g, _ in replies]


def test_peers_park_while_one_member_waits_and_all_leave_at_its_now(tmp_path):
    ca = _authority(tmp_path)
    assert ca.on_request(FRONTEND, NER, INF, [(REQUEST, 0, 0.25)]) == []
    assert ca.on_request(ENGINE, PARK, INF, [], member="dp1") == []
    # dp0 alone: dp1's park stands in each round, and its request is held.
    for t, g in ((0.3, 0.25), (0.3, 0.3), (0.5, 0.5)):
        assert _grants(ca.on_request(ENGINE, NER, t, [], member="dp0")) == [("dp0", g)]

    replies = ca.on_request(ENGINE, PARK, INF, [], member="dp0")

    assert _grants(replies) == [("dp0", 0.5), ("dp1", 0.5)]
    released = {to[1]: r for to, _, r in replies}
    assert released["dp1"][REQUEST] == [(0, 0.25)]
    assert not any(released["dp0"].values())
    # From the clock the grant that released it found, not the release's.
    assert [
        (str(lp), t, at, ch, seq, detail)
        for lp, t, at, event, ch, seq, detail in ca.steps.rows
        if event == "release"
    ] == [("engine", 0.0, 0.25, REQUEST, 0, "")]


def test_a_tar_meeting_a_parked_member_is_refused(tmp_path):
    ca = _authority(tmp_path)
    ca.on_request(ENGINE, PARK, INF, [], member="dp1")
    with pytest.raises(ClockAbort, match="dp0 asked TAR while dp1 asked PARK"):
        ca.on_request(ENGINE, TAR, 1.0, [], member="dp0")


def test_a_parked_member_leaves_at_the_finish(tmp_path):
    ca = _authority(tmp_path)
    ca.on_request(FRONTEND, NER, INF, [])
    ca.on_request(ENGINE, PARK, INF, [], member="dp1")
    replies = ca.on_request(ENGINE, NER, INF, [], member="dp0")
    assert ((ENGINE, "dp1"), INF) in [(to, g) for to, g, *_ in replies]


class _IdleRank(DPEngineCoreProc):
    """A DP rank past its construction with nothing to schedule and an offload
    connector: ATOM's own state sync, step, idle drain and dummy run on it."""

    def __init__(self, schedule, reply):
        self._shutting_down, self.dp_group = False, None
        # No held dp_sync command (upstream PR 4000): the sync reads the slot.
        self._dp_slot, self._dp_expired_ids = None, []
        self.kv_transfer_enabled, self._next_idle_kv_drain = True, 0.0
        self._wake_event = threading.Event()
        self.polled = []
        self.scheduler = SimpleNamespace(
            schedule=schedule,
            dummy_prefill=False,
            running=[],
            has_running_decode=lambda: False,
            # No request held for its in-flight tokens (upstream PR 4289).
            owes_output=lambda: False,
            take_rejected=list,
            publish_kv_events=lambda: None,
            _publish_state_loads=lambda: None,
            _publish_state_stores=lambda: None,
            kv_connector=SimpleNamespace(
                is_offload=True, build_connector_meta=lambda: None
            ),
            _update_from_kv_xfer_finished=self.polled.append,
        )
        mgr = object.__new__(AsyncIOProcManager)
        mgr.label, mgr.proc_num, mgr.kv_outputs_queues = "dp0", 1, [queue.Queue()]
        mgr.kv_output_aggregator = mgr._pending_kv_aggregation = None
        mgr._block_table_encoder = BlockTableDeltaEncoder()
        mgr.rpc_broadcast_mq = SimpleNamespace(enqueue=lambda msg: None)
        mgr.outputs_queue = queue.Queue()
        mgr.outputs_queue.put(reply)
        self.runner_mgr = mgr


@pytest.fixture
def dp2(monkeypatch, tmp_path, collectives):  # noqa: F811
    """A DP2 run file; what entering an engine changes is put back after."""
    path = _run_file(tmp_path, data_parallel_size=2)
    monkeypatch.setenv(compass_run.ENV, str(path))
    monkeypatch.setattr(compass_run, "_member", None)
    monkeypatch.setattr(clock, "_installed", None)
    monkeypatch.setattr(utils, "LP_OF_RANK", None, raising=False)
    for cls, name in (
        (AsyncIOProcManager, "call_func"),
        (DPEngineCoreProc, "_sync_dp_state"),
    ):
        monkeypatch.setattr(cls, name, getattr(cls, name))
    return json.loads(path.read_text())


def _enter(rank, kv=LMCACHE_MP):
    deployment = _deployment(dp=2, rank=rank)
    deployment.kv_transfer_config = kv
    with compass_run.engine(deployment):
        pass
    return clock.installed()


@pytest.mark.parametrize(
    "kv, parks",
    [
        ({}, False),
        ({"kv_connector": "mooncake"}, False),
        (
            {
                "kv_connector": "multi",
                "connectors": [{"kv_connector": "mooncake"}, LMCACHE_MP],
            },
            True,
        ),
    ],
)
def test_only_a_member_that_offloads_to_lmcache_mp_parks(monkeypatch, dp2, kv, parks):
    call = AsyncIOProcManager.call_func
    monkeypatch.setattr(clock_transport, "connect", lambda *_: None)
    _enter(1, kv)
    assert (AsyncIOProcManager.call_func is not call) == parks


def test_the_check_refuses_a_tar_after_the_dp_state_sync(monkeypatch, dp2):
    monkeypatch.setattr(clock_transport, "connect", lambda *_: None)
    rt = _enter(0)
    _IdleRank(None, None)._sync_dp_state(False, False, False)
    with pytest.raises(RuntimeError, match="between the DP state sync and the forward"):
        rt.advance_to(1.0)
    assert rt.refusals and rt.calls == 0


def _thread(target):
    t = threading.Thread(target=target, daemon=True)
    t.start()
    return t


def test_an_idle_step_that_waits_alone_parks_and_releases_its_peer_at_its_now(dp2):
    endpoint, table = dp2["clock_endpoint"], compass_run.channel_table(dp2)
    server = clock_transport.serve(
        ClockAuthority(table, members=topology._members(table, 2)), endpoint
    )
    traffic = clock_transport.connect(TRAFFIC, endpoint)
    traffic.send((NER, INF, [], INF))
    ctx, address = zmq.Context(), f"inproc://dp-park-{uuid.uuid4().hex}"
    push, pull = ctx.socket(zmq.PUSH), ctx.socket(zmq.PULL)
    push.bind(address)
    pull.connect(address)
    left, handled = [], []

    def frontend():
        rt = LPRuntime(FRONTEND, table, clock_transport.connect(FRONTEND, endpoint))
        rt.start_run()
        rt.advance_to(0.25)
        WrappedSocket(rt, push, REQUEST).send(b"r")
        rt.next_event(INF)

    def dp1():  # dispatched at once; its step loop parks first
        peer.start_run()
        peer.park()
        left.append(peer.now)
        peer.advance_group([peer.now + STEP_S] * 2, peer.now + STEP_S)
        peer.next_event(INF)

    def receive():  # dp1's input thread
        sock = WrappedSocket(peer, pull, REQUEST)
        handled.append((sock.recv(), peer.now))
        peer.back_at_wait_point()

    member = threading.Thread(target=dp1, daemon=True)
    peer = LPRuntime(
        ENGINE, table, clock_transport.connect(ENGINE, endpoint, "dp1"), owner=member
    )
    member.start()
    threads = [_thread(receive), _thread(frontend), member]
    rt = _enter(0)

    def schedule():  # a lookup that polls at 0.3, then waits until 0.5
        for t in (0.3, 0.5):
            while rt.now < t:
                rt.next_event(t)

    rank = _IdleRank(
        schedule, SimpleNamespace(predicted_s=STEP_S, group_targets=(STEP_S,) * 2)
    )
    rank._sync_dp_state(False, False, False)
    assert rank._process_engine_step() is False
    rank._execute_dummy_batch()

    assert rt.now == 0.5 + STEP_S and rank.polled == [None] and not rt.refusals
    assert [p[:2] for p in rt.parks] == [(0.5, 0.5)]  # parked and left at its now
    rt.next_event(INF)
    for t in threads:
        t.join(timeout=10)
    assert left == [0.5]
    assert handled == [(b"r", 0.25 + table.lookahead(REQUEST))]
    server.close()
    ctx.destroy(linger=0)


@pytest.fixture
def delayer_parks(monkeypatch):
    """The park at the prefill delayer's all_reduce, armed as a member that
    builds the Store's offload load wait arms it; ATOM's delayer put back
    after."""
    allow = PrefillDelayer.should_allow_prefill
    monkeypatch.setattr(PrefillDelayer, "should_allow_prefill", allow)
    compass_run.park_at_the_prefill_delayer()


class _Rank0:
    """Rank 0's handle on its DP group."""

    def rank(self):
        return 0


def _schedule():
    """A DP rank's `schedule()` with nothing to schedule: rank 0's prefill
    delayer in a group of two decides, its all_reduce run."""
    PrefillDelayer(2, _Rank0(), 8192).should_allow_prefill(False, 0, prefill_budget=0)


def test_beside_a_holding_member_a_peer_s_all_reduce_runs_at_its_clock(
    dp2, collectives, delayer_parks  # noqa: F811
):
    """dp1 holds alone before `schedule()` until 0.4, as the Store's offload
    load wait does, while dp0 parks at its prefill delayer's all_reduce: the
    group leaves at 0.4, so dp0's all_reduce runs at dp1's clock. Later in the
    step dp1 waits alone again, for a Store renewal's reply at 0.5, while dp0
    parks before its dummy: both leave at 0.5. dp0 parks twice a step."""
    endpoint, table = dp2["clock_endpoint"], compass_run.channel_table(dp2)
    server = clock_transport.serve(
        ClockAuthority(table, members=topology._members(table, 2)), endpoint
    )
    traffic = clock_transport.connect(TRAFFIC, endpoint)
    traffic.send((NER, INF, [], INF))
    at_reduce, left = [], []

    def frontend():
        rt = LPRuntime(FRONTEND, table, clock_transport.connect(FRONTEND, endpoint))
        rt.start_run()
        rt.next_event(INF)

    def dp1():  # the hold, its park at the delayer, a renewal, its dispatch
        peer.start_run()
        for t, out in ((0.4, at_reduce), (0.5, left)):
            while peer.now < t:
                peer.next_event(t)
            peer.park()
            out.append(peer.now)
        peer.advance_group([peer.now + STEP_S] * 2, peer.now + STEP_S)
        peer.next_event(INF)

    member = threading.Thread(target=dp1, daemon=True)
    peer = LPRuntime(
        ENGINE, table, clock_transport.connect(ENGINE, endpoint, "dp1"), owner=member
    )
    member.start()
    threads = [_thread(frontend), member]
    rt = _enter(0)
    rank = _IdleRank(
        _schedule, SimpleNamespace(predicted_s=STEP_S, group_targets=(STEP_S,) * 2)
    )
    rank._sync_dp_state(False, False, False)
    synced = len(collectives)
    assert rank._process_engine_step() is False
    rank._execute_dummy_batch()

    assert collectives[synced:] == [0.4]  # the delayer's all_reduce
    assert [p[:2] for p in rt.parks] == [(0.0, 0.4), (0.4, 0.5)]
    assert rt.now == 0.5 + STEP_S and not rt.refusals
    rt.next_event(INF)
    for t in threads:
        t.join(timeout=10)
    assert at_reduce == [0.4] and left == [0.5]
    server.close()


def test_from_its_park_at_the_delayer_to_its_dispatch_a_member_asks_no_tar(
    monkeypatch, dp2, collectives, delayer_parks  # noqa: F811
):
    asked = []
    conn = SimpleNamespace(send=asked.append, recv=lambda: (0.0, {}))
    monkeypatch.setattr(clock_transport, "connect", lambda *_: conn)
    rt = _enter(0)

    _schedule()

    assert asked[-1][:2] == ("PARK", INF) and collectives == [0.0]
    with pytest.raises(RuntimeError, match="between the DP state sync and the forward"):
        rt.advance_to(1.0)


@pytest.mark.parametrize("stop", ["at the park", "in the hold"])
def test_a_stop_met_before_the_delayer_s_all_reduce_ends_the_step_there(
    monkeypatch, tmp_path, delayer_parks, stop
):
    """A stop's ``+inf`` grant that answers a member's park at the prefill
    delayer, or its hold before `schedule()`, ends the step before the
    delayer's all_reduce, which a peer that met the stop would not join, and
    before its forward."""
    rt, asked = _engine(monkeypatch, tmp_path)
    reduced = []
    monkeypatch.setattr(
        torch.distributed, "all_reduce", lambda *a, **k: reduced.append(a)
    )
    hold = SimpleNamespace(
        before_schedule=lambda: stop == "in the hold" and rt.next_event(INF)
    )
    core = MagicMock(kv_transfer_enabled=False, step_hooks=[hold], pp_size=1)
    core.runner_mgr = object.__new__(AsyncIOProcManager)
    core.scheduler.engine_stats = core.scheduler.kv_connector = None
    core.scheduler.schedule = _schedule
    with compass_run.engine_loop(core):
        EngineCore._process_engine_step_inner(core)
    assert asked[-1][:2] == ("PARK" if stop == "at the park" else "NER", INF)
    assert reduced == []
    core.scheduler.metrics.record_forward.assert_not_called()
    hand_in = json.loads((tmp_path / compass_run.LP_FILE.format("engine")).read_text())
    assert hand_in["refusals"] == [] and compass_run.ENDED_MID_STEP in hand_in


def _engine(monkeypatch, tmp_path):
    """An engine's runtime in a run, and the requests it sent: each is granted its
    time, and one for ``+inf`` a stop's grant. Its workers take no forward."""
    path = _run_file(tmp_path)
    run = json.loads(path.read_text())
    monkeypatch.setenv(compass_run.ENV, str(path))
    monkeypatch.setattr(compass_run, "_member", None)
    asked = []
    stop = Released()
    stop.stopped = True

    def grant():
        t = asked[-1][1]
        return (t, {}) if t < INF else (INF, stop)

    conn = SimpleNamespace(send=asked.append, recv=grant)
    rt = LPRuntime(ENGINE, compass_run.channel_table(run), conn)
    rt.start_run()
    monkeypatch.setattr(clock, "_installed", rt)
    said = {"refused_commands": [], "priced_steps": {}, "predicted_memory": {}}

    def call_func(self, name, *args, wait_out=False):
        assert name not in compass_run.FORWARD_CALLS, "a forward after the stop"
        if name == "flush_pp_send":  # the ack of the stage's last send
            rt.receive(next(iter(rt.released)), 0)
        return said.get(name)

    monkeypatch.setattr(AsyncIOProcManager, "call_func", call_func)
    return rt, asked


@pytest.mark.parametrize(
    "wait",
    [
        "lookup",
        "pp head lookup",
        "pp head flush",
        "pp batch",
        "dp park",
        "pp completion",
        "pp completion, none",
    ],
)
def test_a_stop_that_answers_a_wait_in_a_step_ends_it_before_its_forward(
    monkeypatch, tmp_path, wait
):
    """A tier lookup in ``schedule``, a later pipeline stage's wait for its batch
    and a DP member's park each return from a stop's ``+inf`` grant: no forward
    starts after it and no batch is counted or sent on. So does a pipeline head's
    completion wait, with or without the completion: only the batch completed at
    a finite time, just before the stop, is post-processed. And so does its flush
    of a send, batches in flight: it polls for none of them."""
    rt, asked = _engine(monkeypatch, tmp_path)
    core = MagicMock(kv_transfer_enabled=False, step_hooks=[], pp_size=1)
    core.runner_mgr = object.__new__(AsyncIOProcManager)
    core.scheduler.engine_stats = core.scheduler.kv_connector = None
    batch = MagicMock(req_ids=[7], connector_meta_output=None)

    def waited(answer):
        def answering(*args, **kwargs):
            assert rt.next_event(INF) == INF
            return answer

        return answering

    processed = []
    core.scheduler.schedule = waited((batch, {7: None}))
    if wait == "lookup":
        step = EngineCore._process_engine_step_inner
    elif wait == "pp head lookup":
        step, core._in_flight, core.pp_max_inflight = (
            PPEngineCoreProc._pp_head_step,
            [],
            1,
        )
    elif wait == "pp head flush":
        step, core.pp_rank = PPEngineCoreProc._pp_head_step, 0
        core._in_flight, core.pp_max_inflight = [(batch, {7: None}, True)], 1
    elif wait == "pp batch":
        step = PPEngineCoreProc._downstream_busy_loop
        core.pp_rank, core.pp_transport.recv_metadata = 1, waited(batch)
        core._idle_deadline.return_value = 0.25
        core.pull_and_process_input_queue.return_value = False
        core._is_engine_held.return_value = False
    elif wait.startswith("pp completion"):
        done = ((7,), SimpleNamespace(req_ids=(7,)))
        at_stop = waited(done if wait == "pp completion" else None)
        core._in_flight = deque([(batch, {7: None}, True)] * 2)

        def recv_completion(timeout_ms):
            if timeout_ms == 0:
                return None
            if len(core._in_flight) == 1:
                return at_stop()
            assert rt.next_event(0.25) == 0.25
            return done

        core.pp_transport.recv_completion = recv_completion
        core.scheduler.postprocess.side_effect = lambda *a, **k: processed.append(
            rt.now
        )

        def step(core):
            for _ in range(2):
                PPEngineCoreProc._collect_pp_completions(core, 1)

    else:
        step = DPEngineCoreProc._execute_dummy_batch
        monkeypatch.setattr(
            DPEngineCoreProc, "_sync_dp_state", DPEngineCoreProc._sync_dp_state
        )
        compass_run._park_before_dispatch()
    with compass_run.engine_loop(core):
        step(core)
    assert asked[-1][:2] == ("PARK" if wait == "dp park" else "NER", INF)
    core.scheduler.metrics.record_forward.assert_not_called()
    core.pp_transport.send_metadata.assert_not_called()
    core._collect_pp_completions.assert_not_called()
    assert processed == ([0.25] if wait.startswith("pp completion") else [])
    hand_in = json.loads((tmp_path / compass_run.LP_FILE.format("engine")).read_text())
    assert hand_in["refusals"] == [] and compass_run.ENDED_MID_STEP in hand_in


@pytest.mark.parametrize("stop", ["completion", "no completion", "later", "before"])
@pytest.mark.parametrize(
    "cmd", ["pause_generation", "clear_kv_cache", "update_weights"]
)
def test_a_stop_that_answers_a_commands_drain_ends_the_run_there(
    monkeypatch, tmp_path, cmd, stop
):
    """A pause, a KV clear and a weight update each retire the batches in the
    pipeline first. A stop's ``+inf`` grant that answers that wait, with or without
    the completion, ends the run there: the batch stays in flight and no worker runs
    the command. A drain whose completion comes at 0.25 answers with success, and a
    stop after it, or one the idle loop met before the command, leaves no step."""
    rt, _ = _engine(monkeypatch, tmp_path)
    ran, commands = [], queue.Queue()
    core = object.__new__(PPEngineCoreProc)
    core.output_queue = replies = queue.Queue()
    core.is_head, core.label, core.scheduler = True, "engine", MagicMock()
    core.scheduler.configure_mock(admission_closed=False, engine_stats=None)
    core.scheduler.kv_connector = None
    core.scheduler.owes_output.return_value = False
    core.has_pending_kv_work = lambda: False
    core._generation_paused = core._weight_sync_fenced = False
    core._rl_weights_inconsistent = core._defer_prefix_hash = False
    core._pending_prefix_hash, core.stream_output_queue = deque(), queue.Queue()
    core.runner_mgr = object.__new__(AsyncIOProcManager)
    core.runner_mgr.utility_rpc = lambda method, *a, **k: (
        ran.append(method) or [SimpleNamespace(ok=True, value=1, tp_rank=0)]
    )
    core.utility_handler = EngineUtilityHandler(
        core.runner_mgr, replies, scheduler=core.scheduler
    )
    batch = SimpleNamespace(req_ids=(7,))
    core._in_flight = deque([] if stop == "before" else [(batch, {7: None}, True)])

    def recv_completion(timeout_ms):
        at = 0.25 if stop == "later" else INF
        assert rt.next_event(at) == at
        return None if stop == "no completion" else ((7,), batch)

    core.pp_transport = SimpleNamespace(recv_completion=recv_completion)
    commands.put((cmd, {}))
    core._has_pending_utility = True
    with compass_run.engine_loop(core):
        if stop == "before":
            rt.next_event(INF)
        core.utility_handler.process_queue(commands, core)
        if stop == "later":
            rt.next_event(INF)
    in_drain = stop in ("completion", "no completion")
    assert len(core._in_flight) == in_drain
    assert ran == ([] if in_drain or cmd == "pause_generation" else [cmd])
    assert ("error" in replies.get_nowait()[1]) == in_drain
    hand_in = json.loads((tmp_path / compass_run.LP_FILE.format("engine")).read_text())
    assert hand_in["refusals"] == []
    assert (compass_run.ENDED_MID_STEP in hand_in) == in_drain
