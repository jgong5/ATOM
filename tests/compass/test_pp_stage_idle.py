# SPDX-License-Identifier: MIT
"""A pipeline stage's idle point after a pass that took a released batch (#4631).

A later stage waiting in its idle flush for the ack of its last send is handed,
before the ack, the head's connector-only batch
(`PPEngineCore._dispatch_idle_offload_work`), the next forward's ``pp_data``
and that forward's batch. ATOM's downstream loop then takes the connector-only
batch in a pass that makes no clock call, the forward's batch released behind
it. An idle point that waited there would tell the authority the stage idles
until its metrics deadline: the head, waiting for that forward's ack, would be
granted past it, and the ack would land behind the head's clock.

ATOM's `PPEngineCoreProc._downstream_busy_loop` runs as stage 1 of 3 on a real
`LPRuntime`, its batches read through the real `PPStageTransport.recv_metadata`
and its runner calls through `StageSends`; the authority is the scripted fake
of the LP runtime tests.
"""

import json
import math
import pickle
import threading
from dataclasses import dataclass
from types import SimpleNamespace

import zmq
from aiter_stub import stubbed_aiter
from installed_run import _run_file
from test_pp_send import ACKED, CARRIER, L_DATA, MODELS, C

from atom.distributed.pp_transport import PPStageTransport
from compass.core import runtime as clock
from compass.core.clock import LpId, Released
from compass.core.runtime import LPRuntime, WrappedSocket
from compass.engines.atom import run as compass_run
from compass.engines.atom.runner import pp_send
from compass.engines.atom.topology import single_engine_table
from tests.compass.clock.test_lp_runtime import FakeConn, _owner

with stubbed_aiter():
    from atom.model_engine.pp_engine_core import PPEngineCoreProc

INF = math.inf
IPC = 2.0**-9  # a batch's lookahead, above `L_DATA`: its pp_data arrives first
TABLE = single_engine_table(
    admission_s=IPC,
    ipc_s=IPC,
    stream_s=IPC,
    pp=3,
    pp_links=pp_send.lookaheads(MODELS),
)
META, DATA = "engine-pp0->engine-pp1:meta#pp1", "engine-pp0->engine-pp1:pp_data#dp0"
ACK_OUT, ACK_IN = (
    "engine-pp1->engine-pp0:pp_ack#dp0",
    "engine-pp2->engine-pp1:pp_ack#dp0",
)


@dataclass
class Batch:
    """What the downstream loop and `StageSends` read of a scheduled batch."""

    req_ids: list
    connector_meta_output: str = "meta"
    total_seqs_num_prefill: int = 1
    total_tokens_num: int = 8
    total_seqs_num: int = 1
    pp_completion_ack: bool = False

    def produces_output(self) -> bool:
        return False


class Script(FakeConn):
    """The scripted authority; past its script, the ``+inf`` grant."""

    def recv(self):
        return self.replies.pop(0) if self.replies else (INF, {})


class Frames:
    """The stage's metadata socket, the head's frames all in it from the start."""

    type = zmq.PULL

    def __init__(self, batches):
        self.frames = [
            [zmq.Frame(pickle.dumps((META, a, n))), zmq.Frame(pickle.dumps(b))]
            for n, (a, b) in enumerate(batches)
        ]

    def get(self, option):
        return zmq.POLLIN if self.frames else 0

    def recv_multipart(self, *args, **kw):
        return self.frames.pop(0)


def _carrier(key):
    """The machine spec's PP fields: each carrier's `CARRIER`, no gloo wake."""
    field = key.rsplit(".", 1)[1]
    return 0.0 if field == "wake_s" else getattr(CARRIER, field, 1.0)


def _stage(monkeypatch, batches, replies):
    """Stage 1's runtime over `replies`, its owner and its metadata socket."""
    thread, on_owner = _owner()
    rt = LPRuntime(LpId("engine-pp1"), TABLE, Script(*replies), owner=thread)
    rt.start_run()
    monkeypatch.setattr(clock, "_installed", rt)
    # The loop's metrics deadline, a daemon one, past every grant below.
    monkeypatch.setenv("ATOM_METRICS_UPDATE_INTERVAL_S", "100")
    return rt, on_owner, WrappedSocket(rt, Frames(batches), META)


def _loop(sock, workers, passes):
    """What `PPEngineCoreProc._downstream_busy_loop` reads of a middle stage."""
    transport = object.__new__(PPStageTransport)
    transport._meta_recv = sock
    return SimpleNamespace(
        kv_transfer_enabled=True,
        is_last=False,
        scheduler=SimpleNamespace(kv_connector=None, close_kv_connector=lambda: None),
        utility_handler=SimpleNamespace(
            process_queue=lambda q, engine: None,
            dispatch_command=None,
            push_metrics=lambda **kw: None,
        ),
        utility_queue=None,
        runner_mgr=workers,
        pp_transport=transport,
        _idle_deadline=lambda: INF,
        _is_engine_held=lambda: False,
        pull_and_process_input_queue=lambda: next(passes),
        _poll_and_send_kv_status=lambda: None,
    )


def test_a_stage_runs_the_forward_behind_a_connector_only_batch_before_it_idles(
    monkeypatch,
):
    # The head sends forward 0 at 1.0, a connector-only batch at 1.2 and
    # forward 1 at 1.3; stage 2 acks stage 1's send of forward 0 at 1.5.
    batches = [(1.0 + IPC, Batch([7])), (1.2 + IPC, Batch([])), (1.3 + IPC, Batch([7]))]
    (a0, _), (a1, _), (a2, _) = batches
    rt, on_owner, sock = _stage(
        monkeypatch,
        batches,
        [
            (a0, {DATA: [(0, 1.0 + L_DATA)], META: [(0, a0)]}),
            (a0 + C, {}),  # forward 0
            (a0 + C + 0.1, {}),  # the metadata poll's bound; then the flush
            (a1, {META: [(1, a1)]}),
            (1.3 + L_DATA, {DATA: [(1, 1.3 + L_DATA)]}),
            (a2, {META: [(2, a2)]}),
            (1.5, {ACK_IN: [(0, 1.5)]}),
            (1.5 + C, {}),  # forward 1
            (2.0, {ACK_IN: [(1, 2.0)]}),  # the flush at shutdown
        ],
    )
    frames = {
        "pp_data": [
            {"seq": n, "t_send": t, "t_ready": t, "parts": ACKED}
            for n, t in ((0, 1.0), (1, 1.3))
        ],
        "pp_ack": [
            {"seq": n, "tensors_done": -INF, "gloo_done": t}
            for n, t in ((0, 1.5), (1, 2.0))
        ],
    }

    def call(name, *args, wait_out=False):
        if name == "forward":
            rt.advance_to(rt.now + C)
            return SimpleNamespace(pp_send=(C, 0.0, ACKED))
        if name == "recv_pp_frame":
            return frames[args[0]].pop(0)
        return (args[0], -INF) if name == "pp_recv_posted" else None

    engine = SimpleNamespace(
        runner_mgr=SimpleNamespace(call_func=call),
        pp_rank=1,
        pp_size=3,
        has_pending_kv_work=lambda: False,
    )
    pp_send.install(engine, SimpleNamespace(value=_carrier))
    stage = _loop(sock, engine.runner_mgr, iter([False] * 4 + [True]))
    on_owner(PPEngineCoreProc._downstream_busy_loop, stage)

    asked = [(m[0], m[1], [ch for ch, *_ in m[2]]) for m in rt.conn.sent]
    # The flush ends on ack 0 at 1.5; the pass after it takes the
    # connector-only batch, and the next runs forward 1 at once, logging its
    # ack with the forward's TAR: no NER at the idle point between.
    assert asked[6:8] == [("NER", INF, []), ("TAR", 1.5 + C, [ACK_OUT])]
    assert [kind for kind, *_ in asked] == ["NER", "TAR", *["NER"] * 5, "TAR", "NER"]


def test_the_idle_point_waits_once_a_pass_took_nothing_or_nothing_waits(monkeypatch):
    rt, on_owner, sock = _stage(
        monkeypatch,
        [(1.0, Batch([7])), (2.0, Batch([7]))],
        [(1.0, {DATA: [(0, 1.0)], META: [(0, 1.0)]}), (2.0, {META: [(1, 2.0)]})],
    )

    def idle():
        clock.idle(lambda: INF, 5.0)
        return len(rt.conn.sent)

    assert on_owner(idle) == 1  # the first pass made no clock call
    on_owner(sock.recv)
    # It took batch 0 and pp_data 0 waits: the loop goes on.
    assert on_owner(idle) == 1
    # A pass that took nothing waits, though pp_data 0 still waits untaken.
    assert on_owner(idle) == 2
    on_owner(sock.recv)
    on_owner(rt.receive, DATA, 0)
    # It took both, and nothing waits.
    assert on_owner(idle) == 3


def test_a_stop_in_an_idle_flush_ends_a_later_stages_loop_with_no_step_open(
    monkeypatch, tmp_path
):
    """A stop's ``+inf`` grant releases the ack of stage 1's send in its idle flush.
    The stage has run its batch, so the loop leaves at its next idle point and the
    hand-in names no step."""
    monkeypatch.setenv(compass_run.ENV, str(_run_file(tmp_path)))
    monkeypatch.setattr(compass_run, "_member", None)
    a0, stop = 1.0 + IPC, Released({ACK_IN: [(0, 1.5)]})
    stop.stopped = True
    released = {DATA: [(0, 1.0 + L_DATA)], META: [(0, a0)]}
    grants = [(a0, released), (a0 + C, {}), (a0 + C + 0.1, {}), (INF, stop)]
    rt, _, sock = _stage(monkeypatch, [(a0, Batch([7]))], grants)
    rt.owner, calls = threading.current_thread(), []
    said = {"refused_commands": [], "priced_steps": {}, "pp_recv_posted": (a0, -INF)}
    said["recv_pp_frame"] = {"seq": 0, "t_send": 1.0, "t_ready": 1.0, "parts": ACKED}

    def call(name, *args, wait_out=False):
        calls.append(name)
        if name == "forward":
            rt.advance_to(rt.now + C)
            return SimpleNamespace(pp_send=(C, 0.0, ACKED))
        return said.get(name)

    sends = pp_send.StageSends(rt, call, 1, 3, MODELS)
    stage = _loop(sock, SimpleNamespace(call_func=sends), iter([False] * 9))
    stage.pp_rank = 1
    with compass_run.engine_loop(stage):
        PPEngineCoreProc._downstream_busy_loop(stage)
    assert calls.count("recv_pp_frame") == calls.count("forward") == 1
    hand_in = json.loads(
        (tmp_path / compass_run.LP_FILE.format(rt.me.name)).read_text()
    )
    assert hand_in["refusals"] == [] and compass_run.ENDED_MID_STEP not in hand_in
