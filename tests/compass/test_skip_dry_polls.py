# SPDX-License-Identifier: MIT
"""An idle engine's KV polls that can find nothing are passed (#6213).

While KV work is pending, ATOM's loop polls it every `KV_IDLE_DRAIN_INTERVAL_S`
and a simulated one asks the clock authority each time. A poll before the
earliest instant its loop or a KV model can act on finds nothing, so the wait
goes on to the first poll past it, stepped as the loop steps them. What it
defends, each against every poll run:

* **A transfer.** A real prefill `Scheduler` and its connector free a request's
  blocks at the same poll, and a real decode one, behind `skip_dry_polls`, runs
  its request at the same poll, every poll's instant one of the loop's own.
  Waiting for its write request, the prefill asks for no time past its polls.
* **The loop.** ATOM's idle drain runs at the same passes, a metrics push off
  the poll grid among them, and the metrics are pushed at the same instants.
* **The Store.** A copy's next step on the stage stream is the shell's instant.
* **What is no poll.** A sleep one interval long is not passed, nor is a poll
  where a KV model cannot say when, nor the first after a pass that took a
  message or reported KV progress, whose idle drain may owe work, nor one
  whose pass a prefill delayer decides at or the connector looks tiers up.
"""

import itertools
import math
import queue
from collections import deque
from types import SimpleNamespace

import pytest
from aiter_stub import stubbed_aiter
from test_kv_remote_prefill import (  # noqa: F401  (the geometry fixture)
    KV,
    PEAKS,
    SEND,
    TABLE,
    admitted,
    connector,
    geometry,
    model_for,
    prefilled,
    runtime,
    scheduler_with,
)
from test_mooncake_store_shell import (  # noqa: F401  (the factory fixture)
    Engine,
    _entry,
    factory,
)
from test_mooncake_store_shell import store as store_server

from atom.kv_transfer.disaggregation.types import KVConnectorOutput
from atom.model_engine.prefill_delayer import PrefillDelayer
from atom.model_engine.sequence import Sequence, SequenceStatus
from atom.sampling_params import SamplingParams
from compass.core import runtime as clock
from compass.core.clock import LpId
from compass.core.runtime import LPRuntime, owner_poll
from compass.engines.atom import run as compass_run
from compass.engines.atom.kv import stage_stream
from compass.engines.atom.kv.mooncake_store import StoreShell
from compass.engines.atom.kv.transfer import Wire

with stubbed_aiter():
    from atom.model_engine import engine_core
    from atom.model_engine.async_proc import AsyncIOProcManager
    from atom.model_engine.engine_core import KV_IDLE_DRAIN_INTERVAL_S as STEP
    from atom.model_engine.pp_engine_core import PPEngineCoreProc

_PAIRS = itertools.count()


def _sequence(tokens, **kwargs):
    """A request of `tokens`, four tokens a block (`seq_factory`'s)."""
    return Sequence(tokens, 4, sampling_params=SamplingParams(), **kwargs)


class Grants:
    """The clock authority with one LP: each request is granted its target or
    its daemon deadline, whichever is first, or `message`'s arrival before
    both, releasing it once."""

    def __init__(self, message=None):
        self.asked, self.message = [], message

    def send(self, request):
        self.asked.append(request)

    def recv(self):
        _, t, _, t_daemon = self.asked[-1][:4]
        G = min(t, t_daemon)
        if self.message is not None and self.message[2] <= G:
            ch, seq, a = self.message
            self.message = None
            return a, {ch: [(seq, a)]}
        return G, {}


# --- a transfer ---------------------------------------------------------------


def _pd(geo, monkeypatch, seq_factory, peak=PEAKS[0]):
    """A request prefilled at 1.0 and admitted by its decode at ``SEND``, a
    link at `peak`: the engines, the prefill's request and the decode's."""
    address = f"inproc://skip-dry-polls-{next(_PAIRS)}"
    model, rt_p, rt_d = (
        model_for(geo, peak),
        runtime("engine-P"),
        runtime("engine-D"),
    )
    p = connector(rt_p, monkeypatch, model, kv_role="kv_producer", address=address)
    d = connector(rt_d, monkeypatch, model, kv_role="kv_consumer", address=address)
    pd = SimpleNamespace(
        model=model, rt_p=rt_p, rt_d=rt_d, p=scheduler_with(p), d=scheduler_with(d)
    )
    (x,) = prefilled(pd, 1, 1.0)
    (y,) = admitted(pd, [x], seq_factory, SEND)
    return pd, x, y


def _prefill_frees(geo, monkeypatch, seq_factory, skip):
    """A prefill whose decode asks for its write at ``SEND + L``, its loop
    idle until the write is done: each poll's instant, the last its free."""
    pd, x, _ = _pd(geo, monkeypatch, seq_factory)
    p, rt_p = pd.p.kv_connector, pd.rt_p
    (sent,) = pd.rt_d.send_log
    rt_p.conn = Grants((KV, 0, sent[2]))
    if skip:  # the loop's own next act a quarter second on, as a metrics push
        rt_p.poll_s = STEP
        rt_p.quiet = [
            (p.quiet_until, p.skipped),
            (lambda now: now + 0.25, lambda t: None),
        ]
    monkeypatch.setattr(clock, "_installed", rt_p)
    polls = []
    while x.id in pd.p.deferred_free_blocks:
        clock.idle(lambda: rt_p.now + STEP)
        pd.p._update_from_kv_xfer_finished(KVConnectorOutput())
        polls.append(rt_p.now)
    return polls


def test_a_prefill_frees_its_blocks_at_the_same_poll(
    geometry, monkeypatch, seq_factory  # noqa: F811  the geometry fixture
):
    every = _prefill_frees(geometry, monkeypatch, seq_factory, skip=False)
    passed = _prefill_frees(geometry, monkeypatch, seq_factory, skip=True)

    assert passed[-1] == every[-1]
    assert set(passed) <= set(every), "a poll at an instant the loop never polls at"
    assert len(passed) < len(every) / 20


def test_a_prefill_waiting_for_its_write_request_asks_no_time_past_its_polls(
    geometry, monkeypatch, seq_factory  # noqa: F811  the geometry fixture
):
    """Until decode's write request arrives the prefill's KV work owes
    nothing, so a passed wait asks for no time, its metrics push a daemon
    deadline only. The authority keeps every time asked as essential for good:
    the push's, asked and then cut by the request's arrival, would fire every
    daemon deadline up to it once the run's work is done."""
    monkeypatch.setenv("ATOM_METRICS_UPDATE_INTERVAL_S", "10")  # far past the send
    pd, x, _ = _pd(geometry, monkeypatch, seq_factory)
    rt = pd.rt_p
    (sent,) = pd.rt_d.send_log
    rt.conn = Grants((KV, 0, sent[2]))
    monkeypatch.setattr(clock, "_installed", rt)
    core = SimpleNamespace(
        scheduler=pd.p,
        utility_handler=SimpleNamespace(push_metrics=lambda: None),
        kv_transfer_enabled=True,
        _is_engine_held=lambda: False,
    )
    compass_run.skip_dry_polls(core)
    core.utility_handler.push_metrics()  # the loop's first, at the clock
    while x.id in pd.p.deferred_free_blocks:
        clock.idle(lambda: rt.now + STEP)
        pd.p._update_from_kv_xfer_finished(KVConnectorOutput())

    asked = [request[1] for request in rt.conn.asked]
    assert len(asked) < 20, "the polls before the write request passed"
    assert max(t for t in asked if t < math.inf) == rt.now, "the poll that frees"


def _decode_runs(geo, monkeypatch, seq_factory, skip):
    """A decode whose request waits for a write a thousandth of the link's
    speed, its loop idle until the request runs: each poll's instant, the
    last where it runs. Skipping, `skip_dry_polls` reads the real scheduler."""
    pd, _, y = _pd(geo, monkeypatch, seq_factory, PEAKS[0] / 1000)
    rt = pd.rt_d
    rt.conn = Grants()
    monkeypatch.setattr(clock, "_installed", rt)
    if skip:
        core = SimpleNamespace(
            scheduler=pd.d,
            utility_handler=SimpleNamespace(push_metrics=lambda: None),
            kv_transfer_enabled=True,
            _is_engine_held=lambda: False,
        )
        compass_run.skip_dry_polls(core)
        core.utility_handler.push_metrics()  # the loop's first, at the clock
    polls = []
    while y.status is not SequenceStatus.RUNNING:
        clock.idle(lambda: rt.now + STEP)
        pd.d._update_from_kv_xfer_finished(KVConnectorOutput())
        pd.d.schedule()
        polls.append(rt.now)
    return polls


def test_a_decode_runs_its_request_at_the_same_poll(
    geometry, monkeypatch, seq_factory  # noqa: F811  the geometry fixture
):
    every = _decode_runs(geometry, monkeypatch, seq_factory, skip=False)
    passed = _decode_runs(geometry, monkeypatch, seq_factory, skip=True)

    assert passed[-1] == every[-1]
    assert set(passed) <= set(every), "a poll at an instant the loop never polls at"
    assert len(passed) < len(every) / 20


def test_an_instant_reads_no_socket(geometry, monkeypatch):  # noqa: F811
    """Decode's write request waits in prefill's socket, unreleased: the
    instant leaves it there, for the loop to read where it reads it."""
    pd, _, _ = _pd(geometry, monkeypatch, _sequence)
    monkeypatch.setattr(clock, "_installed", pd.rt_p)

    assert pd.p.kv_connector.quiet_until(pd.rt_p.now) == math.inf
    assert not pd.rt_p.arrived[KV], "read off the socket at the poll's wait"


# --- the loop -----------------------------------------------------------------


def _core(rt, pushes):
    """What `skip_dry_polls` and ATOM's idle drain read of an engine with KV
    work pending and nothing to run, its one KV model's write due at 0.0347."""
    model = SimpleNamespace(quiet_until=lambda now: 0.0347, skipped=lambda t: None)
    stats = SimpleNamespace(throughput_enabled=False, throughput_log_interval_steps=0)
    return SimpleNamespace(
        scheduler=SimpleNamespace(
            kv_connector=model,
            waiting=[],
            running=[],
            engine_stats=stats,
            _update_from_kv_xfer_finished=lambda output: None,
        ),
        utility_handler=SimpleNamespace(push_metrics=lambda: pushes.append(rt.now)),
        kv_transfer_enabled=True,
        _is_engine_held=lambda: False,
        _next_idle_kv_drain=0.0,
        _dispatch_idle_offload_work=lambda dispatch_new=True: None,
        _poll_kv_transfer_progress=lambda: None,
    )


def _drive(monkeypatch, skip, end=0.04):
    """ATOM's loop with nothing to run (`EngineCore.busy_loop`): the metrics
    push, the idle point, the idle drain; each pass's instant and whether it
    drained, and the pushes."""
    rt, pushes = LPRuntime(LpId("engine-P"), TABLE, Grants()), []
    rt.start_run()
    monkeypatch.setattr(clock, "_installed", rt)
    monkeypatch.setattr(engine_core, "monotonic", lambda: rt.now)
    monkeypatch.setenv("ATOM_METRICS_UPDATE_INTERVAL_S", "0.0105")  # off the poll grid
    core = _core(rt, pushes)
    if skip:
        compass_run.skip_dry_polls(core)
        assert len(rt.quiet) == 2
    passes, next_push = [], 0.0
    while rt.now < end:
        if rt.now >= next_push:
            next_push = rt.now + 0.0105
            core.utility_handler.push_metrics()
        clock.idle(lambda: rt.now + STEP, next_push)
        due = core._next_idle_kv_drain
        engine_core.EngineCore._advance_idle_kv_transfer(core)
        passes.append((rt.now, core._next_idle_kv_drain != due))
    return passes, pushes


def test_the_idle_drain_and_the_metrics_run_at_the_same_passes(monkeypatch):
    every, every_pushes = _drive(monkeypatch, skip=False)
    passed, pushes = _drive(monkeypatch, skip=True)

    assert pushes == every_pushes and len(pushes) == 4
    assert set(passed) <= set(
        every
    ), "a pass the loop never makes, or drains differently"
    assert {p for p in every if p[0] >= 0.0347} <= set(
        passed
    ), "a poll missed from the due"
    assert len(passed) < len(every) / 2


def _adaptive(monkeypatch, skip, costs=(0.05, 0.08, 0.06, 0.09, 0.07), stretch=0.2):
    """A prefill engine with the adaptive delayer (DP 1, PP 1): A prefills, then
    for each later cost a request waits on a Store load for `stretch`, the
    Store's next event, and prefills at that cost. The loop schedules at every
    pass, and each schedule() makes one delayer decision (`EngineCore.busy_loop`).
    Returns each pass's weight (the decisions since the last) and the cost mean."""
    rt = LPRuntime(LpId("engine-P"), TABLE, Grants())
    rt.start_run()
    monkeypatch.setattr(clock, "_installed", rt)
    monkeypatch.setenv("ATOM_METRICS_UPDATE_INTERVAL_S", "10")
    delayer = PrefillDelayer(
        1, None, 8192, admit_policy="adaptive", clock=lambda: rt.now
    )
    loaded, weights = [0.0], []
    core = _core(rt, [])
    s = core.scheduler
    s.prefill_delayer, s._still_loading = delayer, lambda seq: rt.now < loaded[0]
    s.is_finished = lambda: not s.waiting
    s.kv_connector.quiet_until = lambda now: loaded[0]
    if skip:
        compass_run.skip_dry_polls(core)
    core.utility_handler.push_metrics()  # the loop's first, at 0

    def decide(prefillable, tokens=0):
        delayer.should_allow_prefill(
            prefillable, tokens, waiting_requests=len(s.waiting), prefill_budget=8192
        )
        if tokens:
            delayer.notify_prefill_executed(tokens)

    for i, cost in enumerate(costs):
        if i:
            loaded[0] = rt.now + stretch
            s.waiting = [object()]
            while rt.now < loaded[0]:
                clock.idle(lambda: rt.now + STEP)
                decide(False)
            weights.append(delayer._adapt_since_pf)
        decide(True, 1000)
        s.waiting = []
        clock.idle(lambda cost=cost: rt.now + cost)
        decide(False)
        clock.idle(lambda: rt.now + 0.01)
        decide(False)
    return weights, delayer._adapt_pf.mean()


def test_a_prefill_delayer_decides_at_the_same_passes(monkeypatch):
    """Each pass the loop schedules is a delayer decision: a prefill pass is
    weighted by the decisions since the last, so a passed poll moves the
    pass cost's mean and with it the delayer's threshold."""
    every = _adaptive(monkeypatch, skip=False)
    passed = _adaptive(monkeypatch, skip=True)

    assert min(every[0]) > 100, "a decision a poll through each load"
    assert passed == every


def test_an_engine_whose_connector_looks_tiers_up_polls_while_it_schedules(
    monkeypatch,
):
    """Each schedule() looks the waiting requests up in the connector's tiers
    (`Scheduler._prefetch_waiting_lookups`), which refreshes the tier's LRU, so
    while the loop schedules no poll is passed; once the scheduler is finished
    it schedules nothing."""
    rt = LPRuntime(LpId("engine-P"), TABLE, Grants())
    rt.start_run()
    monkeypatch.setattr(clock, "_installed", rt)
    core = _core(rt, [])
    s = core.scheduler
    s.waiting, s._still_loading = [object()], lambda seq: True
    s.is_finished = lambda: not s.waiting
    s.kv_connector.prefetch_lookups = lambda seqs: None
    compass_run.skip_dry_polls(core)
    core.utility_handler.push_metrics()  # the loop's first, at 0
    until, _ = rt.quiet[0]

    assert until(0.0) == 0.0, "a pass that looks the waiting requests up"
    s.waiting = []
    assert until(0.0) > 0.0


# --- the Store ----------------------------------------------------------------


def test_the_store_s_instant_is_a_copy_s_next_step_on_the_stage_stream():
    copies = stage_stream.StreamCopies(
        [{"load": 1, "save": 1}],
        [stage_stream.StageTimeline()],
        {"load": 0.0, "save": 0.0},
    )
    shell = object.__new__(StoreShell)
    shell.__dict__.update(
        _stage=copies, _held=None, _offered=[], counts={"late_notes": 0}
    )
    assert shell.quiet_until(1.0) == math.inf
    copies.queue(stage_stream.Copy(0, "load", "r", 1.0, [(0.2, 0.01, 0.0)], 8))
    assert shell.quiet_until(1.0) == pytest.approx(1.2)
    copies.advance(1.2 - stage_stream.NOTE_MARGIN_S - 1e-9)  # the last poll before it
    assert shell.quiet_until(1.0) == pytest.approx(1.2) and not copies.done()
    shell._offered.append(None)
    assert shell.quiet_until(1.0) == 1.0
    shell.skipped(1.1)
    assert shell._decided == 1.1 - stage_stream.NOTE_MARGIN_S
    inert = object.__new__(StoreShell)  # a later stage's: ATOM's half answers the rest
    inert.__dict__.update(_inert=True, _inner=SimpleNamespace())
    inert.skipped(1.1)
    assert inert.quiet_until(1.0) == math.inf


# --- what is no poll ----------------------------------------------------------


def test_a_sleep_one_poll_long_is_not_passed(monkeypatch):
    rt = LPRuntime(LpId("engine-P"), TABLE, Grants())
    rt.start_run()
    monkeypatch.setattr(clock, "_installed", rt)
    rt.poll_s, rt.quiet = STEP, [(lambda now: 0.5, lambda t: None)]

    clock.sleep(STEP, None)
    clock.idle(lambda: rt.now + STEP)  # the pass made a clock call: no wait
    clock.idle(lambda: rt.now + STEP)  # after a pass that did anything: every poll
    clock.idle(lambda: rt.now + STEP)

    first = STEP + STEP + STEP  # the poll the loop's next pass would ask, then on
    while first < 0.5:
        first += STEP
    assert [r[1] for r in rt.conn.asked] == [STEP, STEP + STEP, first]


def test_a_pass_whose_kv_poll_reported_anything_is_followed_by_a_poll(monkeypatch):
    rt = LPRuntime(LpId("engine-P"), TABLE, Grants())
    monkeypatch.setattr(clock, "_installed", rt)
    core = _core(rt, [])
    compass_run.skip_dry_polls(core)
    core.utility_handler.push_metrics()  # the loop's first, at 0
    until, _ = rt.quiet[0]

    core.scheduler._update_from_kv_xfer_finished(
        SimpleNamespace(is_empty=lambda: False)
    )
    assert until(0.2) == 0.2, "its idle drain may owe the work the report left"
    assert until(0.2) > 0.2


def test_a_send_its_kv_poll_found_done_is_followed_by_a_poll(
    geometry, monkeypatch, seq_factory  # noqa: F811  the geometry fixture
):
    """A simulated worker reports nothing (`SimulatedKVConnector.get_finished`):
    the poll's output enters the update empty, and the real connector adds the
    send it finished to that object during the update
    (`SimulatedKVConnectorScheduler.process_completions`). The pass reported."""
    monkeypatch.setenv("ATOM_METRICS_UPDATE_INTERVAL_S", "10")  # far past the send
    pd, x, _ = _pd(geometry, monkeypatch, seq_factory)
    rt = pd.rt_p
    (sent,) = pd.rt_d.send_log
    rt.conn = Grants((KV, 0, sent[2]))
    monkeypatch.setattr(clock, "_installed", rt)
    core = SimpleNamespace(
        scheduler=pd.p,
        utility_handler=SimpleNamespace(push_metrics=lambda: None),
        kv_transfer_enabled=True,
        _is_engine_held=lambda: False,
    )
    compass_run.skip_dry_polls(core)
    core.utility_handler.push_metrics()  # the loop's first, at the clock
    until, _ = rt.quiet[0]
    while x.id in pd.p.deferred_free_blocks:
        clock.idle(lambda: rt.now + STEP)
        output = KVConnectorOutput()
        pd.p._update_from_kv_xfer_finished(output)

    assert output.finished_sending, "the send, added by the update"
    assert until(rt.now) == rt.now, "its idle drain may owe the work the send left"
    assert until(rt.now) > rt.now, "nothing but the report holds the next poll"


def test_a_pass_whose_kv_poll_consumed_a_milestone_is_followed_by_a_poll(monkeypatch):
    """The offload filter consumes a connector milestone and clears it from the
    output (`process_completions`): the pass still reported."""
    rt = LPRuntime(LpId("engine-P"), TABLE, Grants())
    monkeypatch.setattr(clock, "_installed", rt)
    core = _core(rt, [])
    core.scheduler._update_from_kv_xfer_finished = (
        lambda output: output.connector_completions.clear()
    )
    compass_run.skip_dry_polls(core)
    core.utility_handler.push_metrics()  # the loop's first, at 0
    until, _ = rt.quiet[0]

    core.scheduler._update_from_kv_xfer_finished(
        KVConnectorOutput(connector_completions={"a milestone"})
    )
    assert until(0.2) == 0.2, "its idle drain may owe the work the milestone left"


def test_no_poll_is_passed_where_a_kv_model_cannot_say_when(monkeypatch):
    rt = LPRuntime(LpId("engine-P"), TABLE, Grants())
    monkeypatch.setattr(clock, "_installed", rt)
    core = _core(rt, [])
    core.scheduler.kv_connector = SimpleNamespace(
        _connectors=[core.scheduler.kv_connector, object()]
    )

    compass_run.skip_dry_polls(core)

    assert rt.quiet == [] and rt.poll_s == math.inf


# --- a pipeline head holding requests (#6441) -----------------------------------

#: The last stage's completion of the oldest batch in flight arrives then.
DONE_AT = 0.0347


@pytest.mark.parametrize("each", [True, False])
def test_each_poll_passed_is_replayed_in_order(monkeypatch, each):
    """Under `replay_each`, what the pass after each passed poll would have
    written, in order; without it, the last poll alone, as #6213 tells it."""
    rt = LPRuntime(LpId("engine-P"), TABLE, Grants())
    rt.start_run()
    monkeypatch.setattr(clock, "_installed", rt)
    replayed = []
    rt.poll_s, rt.quiet = STEP, [(lambda now: 0.0105, replayed.append)]
    rt.replay_each = each

    clock.idle(lambda: rt.now + STEP)  # no pass yet followed a quiet poll
    clock.idle(lambda: rt.now + STEP)

    polls, p = [], STEP + STEP
    while p < 0.0105:
        polls.append(p)
        p += STEP
    assert replayed == (polls if each else polls[-1:])
    assert rt.conn.asked[-1][1] == p, "the wait ends at the first poll past the instant"


def _head(rt, max_inflight, extra=tuple):
    """A pipeline head (`PPEngineCoreProc`) holding a running request, two
    middle-chunk batches in flight of `max_inflight`, its KV aggregation
    ATOM's own over one worker whose replies are empty, and a KV model with
    nothing to do. The token socket holds the oldest batch's completion once
    a message is released: what each wait found (the idle drain's next time,
    the batches in flight, the scheduler's tick and `extra()`), when the
    completion was taken, and each `schedule()` call."""
    core, mgr = object.__new__(PPEngineCoreProc), object.__new__(AsyncIOProcManager)
    log = SimpleNamespace(found=[], taken=[], scheduled=[], flushed=[])
    mgr.label, mgr.proc_num, mgr.kv_outputs_queues = "pp0", 1, [queue.Queue()]
    mgr.kv_output_aggregator = mgr._pending_kv_aggregation = None
    mgr.rpc_broadcast_mq = SimpleNamespace(
        enqueue=lambda msg: mgr.kv_outputs_queues[0].put(KVConnectorOutput())
    )
    mgr.call_func = lambda name, *args, wait_out=False: log.flushed.append(rt.now)
    model = SimpleNamespace(
        quiet_until=lambda now: math.inf,
        skipped=lambda t: None,
        has_pending_work=lambda: True,
        is_offload=False,
        build_connector_meta=lambda: None,
    )
    core.scheduler = SimpleNamespace(
        kv_connector=model,
        waiting=[],
        running=[_sequence([1, 2, 3, 4])],
        _partial_prefill_count=1,  # its next chunk waits for room: no pass is drained
        engine_stats=SimpleNamespace(
            throughput_enabled=False, throughput_log_interval_steps=0
        ),
        _update_from_kv_xfer_finished=lambda output: None,
        _reconcile_stalled_deferred_saves=lambda: 0,
        release_pp_inflight=lambda batch: None,
        schedule=lambda: log.scheduled.append(rt.now),
        take_rejected=list,
    )

    def recv_completion(timeout_ms=None):
        token = SimpleNamespace(
            settle=lambda: None,
            ready=lambda: rt.released.get(KV) and not log.taken,
        )
        ready = owner_poll(rt, [token], timeout_ms)
        if timeout_ms:
            log.found.append(
                (
                    rt.now,
                    core._next_idle_kv_drain,
                    len(core._in_flight),
                    getattr(core.scheduler, "_schedule_tick", None),
                    *extra(),
                )
            )
        if not ready:
            return None
        log.taken.append(rt.now)
        return tuple(core._in_flight[0][0].req_ids), None

    core.pp_transport = SimpleNamespace(
        recv_completion=recv_completion, recv_kv_status=lambda timeout_ms=0: []
    )
    core._in_flight = deque(
        (
            SimpleNamespace(req_ids=[i], is_final_chunk=None, total_seqs_num_decode=0),
            {},
            False,
        )
        for i in range(2)
    )
    core.runner_mgr, core.is_head, core.pp_size = mgr, True, 4
    core.pp_max_inflight, core.kv_transfer_enabled = max_inflight, True
    core._dynamic_chunking_enabled = core._stages_push_load_terminals = False
    core._defer_prefix_hash, core._pp_kv_aggregator = False, None
    core._next_idle_kv_drain, core.output_queue = 0.0, queue.Queue()
    core._is_engine_held = lambda: False
    core.utility_handler = SimpleNamespace(push_metrics=lambda: None)
    return core, log


def _head_passes(
    monkeypatch,
    max_inflight,
    skip_head_polls,
    end=0.05,
    scheduler=None,
    rt=None,
    extra=tuple,
):
    """A pipeline head's loop (`PPEngineCoreProc._head_busy_loop`): the metrics
    push off the poll grid, the idle point, `_pp_head_step`; #6213's skip
    installed with the key or without it, or not at all (`skip_head_polls`
    None); what `_head` logs, and the clock calls made. On `rt`, an
    authority's runtime, no completion comes; else `Grants` brings it."""
    if rt is None:  # else an engine's hooks read its clock already
        rt = LPRuntime(LpId("engine-P"), TABLE, Grants((KV, 0, DONE_AT)))
        rt.start_run()
        monkeypatch.setattr(engine_core, "monotonic", lambda: rt.now)
    monkeypatch.setattr(clock, "_installed", rt)
    monkeypatch.setenv("ATOM_METRICS_UPDATE_INTERVAL_S", "0.0105")
    core, log = _head(rt, max_inflight, extra)
    if scheduler is not None:
        if scheduler.kv_connector is None:
            scheduler.kv_connector = core.scheduler.kv_connector
        core.scheduler = scheduler
    if skip_head_polls is not None:
        compass_run.skip_dry_polls(core, skip_head_polls)
    calls, start = rt.calls, rt.now
    rt.advance_to(rt.now)  # the pass before launched: it made a clock call
    next_push = 0.0
    while rt.now < start + end:
        if rt.now >= next_push:
            next_push = rt.now + 0.0105
            core.utility_handler.push_metrics()
        clock.idle(core._idle_deadline, next_push)
        PPEngineCoreProc._pp_head_step(core)
    log.calls = rt.calls - calls
    log.asked = [r[:4] for r in getattr(rt.conn, "asked", ())]
    return log


def test_a_parked_head_takes_its_completion_where_every_poll_would(monkeypatch):
    every = _head_passes(monkeypatch, 2, skip_head_polls=False)
    passed = _head_passes(monkeypatch, 2, skip_head_polls=True)

    assert passed.taken == every.taken == [DONE_AT]
    assert passed.scheduled == every.scheduled, "a pass that schedules was passed"
    assert set(passed.found) <= set(every.found), "a wait found another state"
    assert [f for f in every.found if f[0] >= DONE_AT] == [
        f for f in passed.found if f[0] >= DONE_AT
    ], "a poll passed once a slot was free"
    parked = [r for r in every.asked if r[3] <= DONE_AT]
    assert len([r for r in passed.asked if r[3] <= DONE_AT]) < len(parked) / 4


def test_a_head_with_a_free_slot_keeps_every_poll(monkeypatch):
    every = _head_passes(monkeypatch, 3, skip_head_polls=False)
    passed = _head_passes(monkeypatch, 3, skip_head_polls=True)

    assert passed.asked == every.asked
    assert passed.found == every.found and passed.scheduled == every.scheduled


def test_without_the_key_a_parked_head_keeps_every_poll(monkeypatch):
    unskipped = _head_passes(monkeypatch, 2, skip_head_polls=None)
    off = _head_passes(monkeypatch, 2, skip_head_polls=False)

    assert off.asked == unskipped.asked and off.found == unskipped.found


def _idle_head_until(scheduler, rt, monkeypatch, skip_head_polls):
    """`skip_dry_polls`'s instant for a pipeline head over `scheduler`, no
    batch in flight, after its loop's first metrics push."""
    monkeypatch.setattr(clock, "_installed", rt)
    core = SimpleNamespace(
        scheduler=scheduler,
        utility_handler=SimpleNamespace(push_metrics=lambda: None),
        kv_transfer_enabled=True,
        _is_engine_held=lambda: False,
        is_head=True,
        pp_size=4,
        pp_max_inflight=4,
        _in_flight=deque(),
    )
    compass_run.skip_dry_polls(core, skip_head_polls)
    core.utility_handler.push_metrics()
    until, _ = rt.quiet[0]
    return until


@pytest.mark.parametrize("held", ["deferred frees", "a waiting request"])
def test_an_idle_head_whose_scheduler_is_unfinished_keeps_every_poll_under_the_key(
    geometry, monkeypatch, held  # noqa: F811  the geometry fixture
):
    """While `Scheduler.is_finished()` is false a head's loop runs
    `_pp_head_step`, whose `schedule()` ticks the scheduler and its early
    load at each pass: the prefill holding its request's blocks until the
    decode's write, or the decode whose request waits for that write. With
    the key off, #6213's skip passes those polls as before."""
    pd, x, y = _pd(geometry, monkeypatch, _sequence)
    if held == "deferred frees":
        scheduler, rt = pd.p, pd.rt_p
        assert x.id in scheduler.deferred_free_blocks and not scheduler.waiting
    else:
        scheduler, rt = pd.d, pd.rt_d
        assert y.status is SequenceStatus.WAITING_FOR_REMOTE_KVS
    assert not scheduler.running and not scheduler.is_finished()
    now = rt.now

    assert _idle_head_until(scheduler, rt, monkeypatch, True)(now) == now
    assert _idle_head_until(scheduler, rt, monkeypatch, False)(now) > now


def _drained():
    """A real scheduler holding one request, its whole prompt prefilled by a
    batch whose last token is in flight (`Scheduler.mark_pp_inflight`), nothing
    waiting: each `schedule()` builds an empty batch."""
    scheduler, seq = scheduler_with(None), _sequence(list(range(8)))
    scheduler.add(seq)
    scheduler.schedule()
    scheduler.mark_pp_inflight(  # the batch of its prompt's last chunk
        SimpleNamespace(
            req_ids=[seq.id], is_final_chunk=[True], total_seqs_num_decode=0
        )
    )
    assert not seq.is_partial_prefill and not scheduler.waiting
    return scheduler


def test_a_drained_head_ticks_its_scheduler_at_every_poll_it_passes(monkeypatch):
    every = _head_passes(monkeypatch, 3, False, scheduler=_drained())
    passed = _head_passes(monkeypatch, 3, True, scheduler=_drained())

    assert passed.taken == every.taken == [DONE_AT]
    last = every.found[-1][0]  # the loop's end; a jump may wait past it
    found = {f for f in passed.found if f[0] <= last}
    assert found <= set(every.found), "a wait found another tick"
    assert every.found[-1][3] > every.found[0][3] + 30, "a schedule() a pass"
    assert len(passed.asked) < len(every.asked) / 4


#: The stage stream's floors a rank, K2's (its run file's ``stage_stream``).
TERMS = {
    "load": [[0.00164, 0.00019, 0.00084]],
    "save": [[0.00013, 0.00014, 0.00027, 0.00016]],
    "load_window": [101],
    "save_window": [25],
    "share": {"load": 0.0, "save": 0.25},
}


def _store_head(tmp_path, monkeypatch, skip_head_polls):
    """A drained head over ATOM's Store half: `_drained`'s scheduler, its KV
    connector the Store shell on its stage stream, as an engine builds it
    beside LP mooncake_store and an authority (`Engine`); each wait's ATOM
    build count, the shell's stage history length and the early load's tick."""
    monkeypatch.setenv(stage_stream.ENV, "1")
    tmp_path.mkdir()
    engine = Engine(
        tmp_path, monkeypatch, **{store_server.ENTRY: _entry(stage_stream=TERMS)}
    )
    rt, shell, scheduler = engine.rt, engine.shell, _drained()
    rt.__dict__.pop("next_event", None)  # the fixture's recorder hides a poll's frame
    scheduler.kv_connector = shell
    inner = shell._inner

    def extra():
        counters = inner.__dict__.get("_perf_counters") or {}
        line = shell._timelines[0]
        return counters.get("build_meta_n"), len(line._l0), scheduler._early_load.tick

    rt.holds_work = lambda: True  # its batches in flight: each poll is essential
    try:
        return _head_passes(
            monkeypatch, 3, skip_head_polls, scheduler=scheduler, rt=rt, extra=extra
        )
    finally:
        rt.holds_work = lambda: False
        engine.finish()


def test_a_drained_head_over_the_store_keeps_atom_s_count_at_every_poll_it_passes(
    tmp_path, monkeypatch, factory  # noqa: F811  the factory fixture
):
    every = _store_head(tmp_path / "off", monkeypatch, False)
    passed = _store_head(tmp_path / "on", monkeypatch, True)

    last = every.found[-1][0]  # the loop's end; a jump may wait past it
    assert {f for f in passed.found if f[0] <= last} <= set(every.found)
    assert (
        every.found[-1][4] > every.found[0][4] + 30
    ), "ATOM's Store half builds a pass"
    assert passed.calls < every.calls / 4


def _shell(now):
    """A head's Store shell on the stage stream, `now` its clock: two stages'
    timelines and, under ``COMPASS_STORE_GET_NIC``, its wires, each holding a
    second of history every few milliseconds up to 600 s and more back."""
    copies = stage_stream.StreamCopies(
        [{"load": 1, "save": 1}],
        [stage_stream.StageTimeline()],
        {"load": 0.0, "save": 0.0},
    )
    shell = object.__new__(StoreShell)
    timelines, wires = [stage_stream.StageTimeline() for _ in range(2)], []
    for k in range(400):
        t = k * 0.0001
        for timeline in timelines:
            timeline.add(t, t + 0.0001, t + 0.0001, t + 0.0002)
    for _ in range(3):
        wire = Wire()
        for k in range(400):
            wire.add(540.0 + k * 0.0017, 540.0 + k * 0.0017 + 0.002)
        wires.append(wire)
    shell.__dict__.update(
        _stage=copies,
        _held=KVConnectorOutput(),  # a report aggregated empty
        _offered=[],
        _ranks=[],
        _inner=SimpleNamespace(process_completions=lambda output: output),
        counts={"late_notes": 0},
        _rt=SimpleNamespace(read_clock=lambda: now[0]),
        _timelines=[stage_stream.StageTimeline(), *timelines],
        _get_nic=object(),
        _pd_done=[wires[0]],
        _win=[(wires[1], wires[2])],
    )
    return shell


def _plain(shell):
    lines = [vars(t) for t in shell._timelines]
    wires = [vars(w) for w in (*shell._pd_done, *shell._win[0])]
    return shell._decided, shell._held, lines, wires


def test_a_passed_poll_keeps_what_the_store_s_poll_there_would(monkeypatch):
    monkeypatch.setattr(stage_stream, "_READ", None)
    monkeypatch.setattr(stage_stream, "_NOTES", deque())
    now = [600.0]
    polled, passed = _shell(now), _shell(now)
    polls = [600.0 + k * STEP for k in range(1, 40)]
    assert passed.quiet_until(polls[0]) == math.inf

    for q in polls:
        now[0] = q
        polled.process_completions(KVConnectorOutput())
        passed.replay(q)

    assert _plain(passed) == _plain(polled)
    assert (
        polled._held is None
        and polled._decided == polls[-1] - stage_stream.NOTE_MARGIN_S
    )
    assert polled._pd_done[0].ver >= 400 + len(polls), "each poll counts a forget"
    assert len(polled._timelines[1]._l0) < 400, "the polls forgot history"
