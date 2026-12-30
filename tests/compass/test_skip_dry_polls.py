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

from atom.kv_transfer.disaggregation.types import KVConnectorOutput
from atom.model_engine.prefill_delayer import PrefillDelayer
from atom.model_engine.sequence import Sequence, SequenceStatus
from atom.sampling_params import SamplingParams
from compass.core import runtime as clock
from compass.core.clock import LpId
from compass.core.runtime import LPRuntime
from compass.engines.atom import run as compass_run
from compass.engines.atom.kv import stage_stream
from compass.engines.atom.kv.mooncake_store import StoreShell

with stubbed_aiter():
    from atom.model_engine import engine_core
    from atom.model_engine.engine_core import KV_IDLE_DRAIN_INTERVAL_S as STEP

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
