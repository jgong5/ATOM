# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM #3772's offload load wait on a simulated run's clock
(`ClockedLoadWait`, `compass.engines.atom.kv.load_wait._clocked_load_wait`).

ATOM's engine step (`EngineCore._process_engine_step_inner`) and scheduler run
over the scheduler and connector doubles of
`tests/test_offload_load_event_wait.py`; the runner manager, the Store tier
and the engine LP's clock are doubles that keep `StoreShell`'s contract: a
shipped load lands at its priced end and rings the doorbell when the clock
reaches it (`land_due`, also run first by every poll, as
`StoreShell.process_completions` runs `_run_due`); a poll answers with the
ranks' state at the poll before; a forward advances the clock by its price
plus the loop's ``out_s``, as `clock.charge` does. Nothing waits on the wall
clock.
"""

import hashlib
import inspect
import json
import math
import queue
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from atom.kv_transfer import progress_doorbell
from atom.kv_transfer.offload import load_wait
from atom.model_engine.prefill_delayer import PrefillDelayer
from atom.model_engine.sequence import SequenceStatus
from compass.core import runtime as clock
from compass.engines.atom.kv import load_wait as clocked_mod
from compass.engines.atom.kv.mooncake_store import DeferredLanes, StoreShell
from tests.test_offload_load_event_wait import (  # noqa: F401
    STORE,
    _fire,
    _hook_config,
    _no_doorbell,
    _step,
    engine_core,
)

ClockedLoadWait = clocked_mod._clocked_load_wait()
LOOK_S = clocked_mod.ANSWER_LOOK_S
WAITING_LOAD = SequenceStatus.WAITING_FOR_REMOTE_KVS
FORWARD_S, OUT_S = 0.25, 0.01  # a priced forward, the loop after it
DUMMY_S = 0.02  # a DP dummy's own return


class _Clock:
    """The engine LP's runtime as the hook reads it, in a run: each idle point
    it asks (``(clock, until)``) goes to its target, nothing arriving first."""

    def __init__(self) -> None:
        self.now, self.in_run, self.asked = 0.0, True, []

    def read_clock(self) -> float:
        return self.now

    def next_event(self, t: float, t_daemon: float = math.inf) -> float:
        self.asked.append((self.now, t))
        self.now = max(self.now, min(t, t_daemon))
        return self.now


class _Sim:
    """Runner manager and Store tier on `rt`: a load shipped at ``t`` lands at
    ``t + delay`` (None: never), each landing ringing the doorbell."""

    def __init__(self, rt, sched, delay, fail=False) -> None:
        self.rt, self.sched, self.delay, self.fail = rt, sched, delay, fail
        self.ends: dict = {}  # seq id -> its load's end, not yet landed
        self.shipped, self.landed = set(), set()
        self.snapshot = None  # the ranks' state at the previous poll
        self.calls, self.forwards = [], []

    def call_func(self, name, *args, **kwargs):
        self.calls.append(name)
        if name == "process_kvconnector_output":
            for seq in list(self.sched.waiting):
                if seq.status == WAITING_LOAD and seq.id not in self.shipped:
                    self.shipped.add(seq.id)
                    if self.delay is not None:
                        self.ends[seq.id] = self.rt.now + self.delay
            return None
        if name == "forward":
            self.forwards.append((self.rt.now, list(args[0].req_ids)))
            self.rt.now += FORWARD_S + OUT_S
            return SimpleNamespace(predicted_s=FORWARD_S, out_s=OUT_S)
        if name == "dummy_execution":  # beside a peer's longer forward
            self.rt.now += DUMMY_S + OUT_S
            return SimpleNamespace(
                predicted_s=DUMMY_S, out_s=OUT_S, group_targets=(DUMMY_S, FORWARD_S)
            )
        raise AssertionError(name)

    # -- the Store tier (`StoreShell`'s `land_due` / `next_load_end`) ----------

    def land_due(self) -> None:
        for sid, end in sorted(self.ends.items(), key=lambda kv: kv[1]):
            if end <= self.rt.now:
                del self.ends[sid]
                self.landed.add(sid)
                progress_doorbell.ring()

    def next_load_end(self) -> float:
        return min(self.ends.values(), default=math.inf)

    # -- the completion poll (`StoreShell.process_completions`) -----------------

    def collect(self):
        self.calls.append("poll")
        self.land_due()
        held, self.snapshot = self.snapshot or set(), set(self.landed)
        self.landed.clear()
        sched = self.sched
        for sid in held:
            if sched._finish_aborted_load_cleanup(sid):
                continue
            ids = sched.failed_recving_kv_req_ids if self.fail else None
            (ids if ids is not None else sched.finished_recving_kv_req_ids).append(sid)
        return held


class _FabricSim(_Sim):
    """`_Sim` under the Store owner model: each shipped load sits on a real
    `DeferredLanes`, priced over `CHUNKS` chunks, and LP fabric's answer,
    quiet, reaches the engine `answer_after` past the priced end, with
    `extra`: taken at the first look at or after it (`land_due`), it moves
    the load's end by `extra`."""

    CHUNKS = 10

    def __init__(self, rt, sched, answer_after, extra) -> None:
        super().__init__(rt, sched, None)
        ranks = [SimpleNamespace(load_workers=1, save_workers=1)]
        terms = {"load_s": [0.003, 0.00035], "store_s": [0.0276, 0.0011]}
        self.lanes = DeferredLanes(rt, ranks, terms, "mooncake_store")
        self.answer_after, self.extra = answer_after, extra
        self.answers = []  # (arrival, job)

    def call_func(self, name, *args, **kwargs):
        if name != "process_kvconnector_output":
            return super().call_func(name, *args, **kwargs)
        self.calls.append(name)
        for seq in list(self.sched.waiting):
            if seq.status == WAITING_LOAD and seq.id not in self.shipped:
                self.shipped.add(seq.id)
                req = SimpleNamespace(req_id=seq.id)
                [(job, start, _, _)] = self.lanes.queue_load(
                    0, req, self.CHUNKS, {}, ["k"] * self.CHUNKS
                )
                priced = start + 0.003 + 0.00035 * self.CHUNKS
                self.answers.append((priced + self.answer_after, job))
        return None

    def land_due(self) -> None:
        for at, job in [a for a in self.answers if a[0] <= self.rt.now]:
            self.answers.remove((at, job))
            self.lanes.resolve(job, self.extra)
        for _, _, req, _ in self.lanes.due():
            self.landed.add(req.req_id)
            progress_doorbell.ring()

    def next_load_end(self) -> float:
        return self.lanes.next_end("load")


def _engine(module, sched, rt, *, hold=True, tick_s=None, delay=0.05, sim=None, **kw):
    """An engine double running ATOM's step with `ClockedLoadWait` its only
    step hook; `tick_s` set as if a forward that long ran; `sim` the runner
    manager and Store tier, by default a `_Sim`."""
    sim = sim or _Sim(rt, sched, delay, **kw)
    build = sched.kv_connector.build_connector_meta

    def built():
        sim.land_due()  # `StoreShell.build_connector_meta` runs `_run_due` first
        return build()

    sched.kv_connector.build_connector_meta = built
    engine = SimpleNamespace(
        scheduler=sched,
        kv_transfer_enabled=True,
        runner_mgr=sim,
        _collect_kv_transfer_progress=sim.collect,
        _poll_kv_transfer_progress=lambda: bool(sim.collect()),
        _wake_event=threading.Event(),
        input_queue=queue.Queue(),
        utility_queue=queue.Queue(),
        output_queue=queue.Queue(),
        _postprocess=Mock(),
        _release_request_resources=Mock(),
        _wait_for_kv_progress=lambda: None,
        _advance_idle_kv_transfer=sim.collect,
        label="test",
        step_hooks=(),
    )
    hook = ClockedLoadWait(engine, 1, hold=hold, store=sim)
    if tick_s is not None:
        hook.state.tick_s = tick_s
    engine.step_hooks = (hook,)
    return engine, sim, hook


@pytest.fixture
def rt(monkeypatch):
    runtime = _Clock()
    monkeypatch.setattr(clock, "_installed", runtime)
    return runtime


@pytest.fixture
def unwrapped(monkeypatch):
    """ATOM's `load_wait_hook`, `progress_doorbell.serve` and
    `PrefillDelayer.should_allow_prefill` as ATOM defines them, put back after
    the test."""
    for module, name in (
        (load_wait, "load_wait_hook"),
        (progress_doorbell, "serve"),
        (PrefillDelayer, "should_allow_prefill"),
    ):
        made = getattr(module, name)
        monkeypatch.setattr(module, name, getattr(made, "__wrapped__", made))


def test_a_held_step_idles_to_its_load_s_end_and_its_forward_takes_it(
    engine_core, monkeypatch, seq_factory, rt  # noqa: F811
):
    """The hold on (ATOM's default): the load shipped at 0 ends at 0.05, well
    inside the bound (one 0.3 s tick); the step idles on the clock exactly to
    that end, lands it, takes it in an answer asked after the ring, and its
    forward carries the request."""
    sched, _, (seq,) = _fire(monkeypatch, seq_factory)
    engine, sim, hook = _engine(engine_core, sched, rt, tick_s=0.3, delay=0.05)

    _step(engine_core, engine)

    assert rt.asked == [(0.0, 0.05)]  # one idle point, to the load's end
    assert sim.forwards == [(0.05, [seq.id])]  # this step's forward, at 0.05
    stats = hook.state
    assert (stats.steps, stats.loads, stats.waits) == (1, 1, 1)
    assert (stats.landed, stats.timed_out, stats.wakes) == (1, 0, 1)
    assert stats.wait_s == pytest.approx(0.05)
    assert stats.budget_total_s == pytest.approx(0.3)
    # Shipped ahead of schedule(); the ring's answer took two polls, the
    # second asked after the ring, at no cost on the clock.
    held = sim.calls[: sim.calls.index("forward")]
    assert held[0] == "process_kvconnector_output" and held.count("poll") == 2
    assert sched.kv_connector.allocs == [seq.id]


def test_a_load_past_the_bound_holds_to_the_bound_and_rides_a_later_forward(
    engine_core, monkeypatch, seq_factory, rt  # noqa: F811
):
    sched, _, (seq,) = _fire(monkeypatch, seq_factory)
    engine, sim, hook = _engine(engine_core, sched, rt, tick_s=0.05, delay=0.2)

    _step(engine_core, engine)

    assert rt.asked == [(0.0, 0.05)]  # to the bound, not the load's 0.2
    assert rt.now == 0.05 and seq.status == WAITING_LOAD and not sim.forwards
    stats = hook.state
    assert (stats.waits, stats.landed, stats.timed_out, stats.wakes) == (1, 0, 1, 0)
    # It lands at 0.2, where the idle loop's poll rings, and the next step
    # takes it after the doorbell, unheld (not a load this step started).
    rt.next_event(0.2)
    engine._advance_idle_kv_transfer()
    _step(engine_core, engine)
    assert sim.forwards == [(0.2, [seq.id])]
    assert (hook.state.waits, hook.state.fresh) == (1, 1)


def test_under_the_store_owner_model_the_hold_looks_until_lp_fabric_s_answer_lands_it(
    engine_core, monkeypatch, seq_factory, rt  # noqa: F811
):
    """A real `DeferredLanes` (``COMPASS_STORE_OWNER_MODEL=1``): the load's
    priced end, 0.0065, is a lower bound; LP fabric's answer, quiet, arrives
    0.0025 later with 0.004 of extra. The hold idles to the priced end, then
    looks again every `ANSWER_LOOK_S`, takes the answer at the first look past
    it, idles to the answered end, 0.0105, and its forward carries the
    request: it does not end while the answer is still due."""
    sched, _, (seq,) = _fire(monkeypatch, seq_factory)
    sim = _FabricSim(rt, sched, answer_after=0.0025, extra=0.004)
    engine, sim, hook = _engine(engine_core, sched, rt, tick_s=0.3, sim=sim)

    _step(engine_core, engine)

    priced, answered = 0.0065, 0.0065 + 0.0025
    looks = [t for _, t in rt.asked]
    assert looks[0] == pytest.approx(priced)
    assert looks[1:-1] == pytest.approx(
        [priced + k * LOOK_S for k in range(1, len(looks) - 1)]
    )
    assert looks[-2] >= answered > looks[-3]  # taken at the first look past it
    assert looks[-1] == pytest.approx(priced + 0.004)  # its answered end
    [(at, ids)] = sim.forwards
    assert at == pytest.approx(priced + 0.004) and ids == [seq.id]
    stats = hook.state
    assert (stats.waits, stats.landed, stats.timed_out, stats.wakes) == (1, 1, 0, 1)


def test_under_the_store_owner_model_an_answer_inside_the_bound_lands_in_the_hold(
    engine_core, monkeypatch, seq_factory, rt  # noqa: F811
):
    """#4664's 1P1D stand-in at a 2**-9 s prefill step: LP fabric's answer
    reaches the engine 0.128 ms past the load's priced end, 0.0065, and the
    hold's bound is 0.5 ms past it, under the engine's 1 ms KV poll. The hold
    takes the answer at its first look past it, inside the bound, and its
    forward carries the request there, as ATOM's doorbell wakes the hold at
    the load's end."""
    sched, _, (seq,) = _fire(monkeypatch, seq_factory)
    sim = _FabricSim(rt, sched, answer_after=0.000128, extra=0.0)
    engine, sim, hook = _engine(engine_core, sched, rt, tick_s=0.007, sim=sim)

    _step(engine_core, engine)

    answered = 0.0065 + 0.000128
    [(at, ids)] = sim.forwards
    assert ids == [seq.id] and answered <= at < min(answered + LOOK_S, 0.007)
    stats = hook.state
    assert (stats.waits, stats.landed, stats.timed_out, stats.wakes) == (1, 1, 0, 1)


def test_under_the_store_owner_model_the_looks_stop_at_the_bound(
    engine_core, monkeypatch, seq_factory, rt  # noqa: F811
):
    """An answer due past the hold's bound: the looks stop at the bound, the
    load still pending, and the load rides a later forward."""
    sched, _, (seq,) = _fire(monkeypatch, seq_factory)
    sim = _FabricSim(rt, sched, answer_after=0.05, extra=0.0)
    engine, sim, hook = _engine(engine_core, sched, rt, tick_s=0.01, sim=sim)

    _step(engine_core, engine)

    assert max(t for _, t in rt.asked) == pytest.approx(0.01) == rt.now
    assert seq.status == WAITING_LOAD and not sim.forwards
    assert (hook.state.waits, hook.state.timed_out) == (1, 1)


def test_the_run_totals_outlive_the_log_windows(
    engine_core, monkeypatch, seq_factory, rt  # noqa: F811
):
    """ATOM's ``[LOAD-WAIT]`` log resets its counters at each window; the
    clocked hook's totals keep the run's sums, the open window's included."""
    sched, _, _ = _fire(monkeypatch, seq_factory)
    engine, _, hook = _engine(engine_core, sched, rt, tick_s=0.3, delay=0.05)
    _step(engine_core, engine)
    open_window = hook.load_wait_totals()
    hook.state.LOG_INTERVAL_S = 0.0
    hook.state.maybe_log("test")  # logs, and resets the window
    assert hook.state.waits == 0
    totals = hook.load_wait_totals()
    assert totals == open_window and set(totals) == set(clocked_mod.TOTALS)
    assert (totals["steps"], totals["loads"], totals["waits"]) == (1, 1, 1)
    assert (totals["landed"], totals["timed_out"], totals["wakes"]) == (1, 0, 1)
    assert totals["held_s"] == pytest.approx(0.05)
    assert totals["bound_s"] == pytest.approx(0.3)


def test_an_engine_hands_in_its_load_wait_and_the_summary_counts_a_client_run_s(
    monkeypatch, tmp_path
):
    """The engine hand-in's ``load_wait``, and the run summary's per engine:
    client run 1's is the engine's at its end less that at client run 0's."""
    from test_dp_step_max import runner
    from test_run_refusal_summary import STAGE1
    from test_runner_control_refusals import Worker

    from atom.model_engine.engine_stats import EngineStats
    from compass.engines.atom import run as compass_run
    from compass.pricing import StepStubBackend

    run = {
        "admission_s": 0.54e-3,
        "ipc_s": 0.001,
        "stream_s": 0.002,
        "bound_s": 10.0,
        "clock_endpoint": "inproc:unused",
        "out_dir": str(tmp_path),
    }
    (tmp_path / "run.json").write_text(json.dumps(run))
    monkeypatch.setenv(compass_run.ENV, str(tmp_path / "run.json"))
    a = compass_run._RecordingAuthority(run)
    said = {"waits": 2, "landed": 1, "held_s": 0.25}
    core = SimpleNamespace(
        runner_mgr=Worker(runner(StepStubBackend(STAGE1))),
        scheduler=SimpleNamespace(
            kv_connector=None, engine_stats=EngineStats(enable_prefix_caching=True)
        ),
        step_hooks=(SimpleNamespace(load_wait_totals=lambda: dict(said)),),
    )
    monkeypatch.setattr(
        clock,
        "_installed",
        clock.LPRuntime(compass_run.ENGINE, compass_run.channel_table(run), None),
    )
    compass_run._engine_hand_in(run, core, {}, client_run=0)
    said.update(waits=7, landed=5, held_s=1.0)
    compass_run._engine_hand_in(run, core, {}, client_run=1)

    def counted(k):
        return compass_run._read_hand_ins(
            run, tmp_path / compass_run.CLIENT_DIR.format(k), False
        )

    assert counted(1)["engine"]["load_wait"] == said
    out = compass_run._summary(run, a, a, 0.0, counted(1), counted(0))["load_wait"]
    assert out == {"engine": {"waits": 5, "landed": 4, "held_s": pytest.approx(0.75)}}


def test_hold_off_spends_no_time_and_a_landed_load_is_admitted_by_the_next_step(
    engine_core, monkeypatch, seq_factory, rt  # noqa: F811
):
    """``ATOM_OFFLOAD_LOAD_WAIT_HOLD=0``: no idle point; the load lands
    between steps (the idle loop's poll rings), and the next step fetches an
    answer asked after the ring before it schedules, so it prefills there."""
    sched, _, (seq,) = _fire(monkeypatch, seq_factory)
    engine, sim, hook = _engine(
        engine_core, sched, rt, hold=False, tick_s=0.3, delay=0.05
    )

    _step(engine_core, engine)
    assert rt.asked == [] and rt.now == 0.0 and not sim.forwards
    assert seq.status == WAITING_LOAD

    rt.next_event(0.1)
    engine._advance_idle_kv_transfer()  # the idle loop's poll: lands and rings
    _step(engine_core, engine)
    assert sim.forwards == [(0.1, [seq.id])]
    stats = hook.state
    assert (stats.waits, stats.skipped, stats.fresh) == (0, 0, 1)


def test_a_load_that_ends_during_a_forward_joins_the_next_step(
    engine_core, monkeypatch, seq_factory, rt  # noqa: F811
):
    """The hold times out at its bound, 0.05, and a DP dummy runs from there
    to 0.08; the load ends at 0.06, inside it, where nothing looks. ATOM's
    worker rings at that end, so the next step lands it before it reads the
    doorbell and prefills it at 0.08."""
    sched, _, (seq,) = _fire(monkeypatch, seq_factory)
    engine, sim, hook = _engine(engine_core, sched, rt, tick_s=0.05, delay=0.06)

    _step(engine_core, engine)
    assert rt.asked == [(0.0, 0.05)] and hook.state.timed_out == 1
    engine.runner_mgr.call_func("dummy_execution", wait_out=True)
    assert sim.ends == {seq.id: 0.06}  # due, not landed: no poll since
    _step(engine_core, engine)
    assert sim.forwards == [(pytest.approx(0.08), [seq.id])]
    assert hook.state.fresh == 1


def test_without_the_hook_the_ring_does_nothing_and_the_load_prefills_a_step_later(
    engine_core, monkeypatch, seq_factory, rt  # noqa: F811
):
    """``ATOM_OFFLOAD_LOAD_EVENT_WAIT=0`` builds no hook, so no doorbell is
    installed and the Store's ring is a no-op: the answers' pipelining alone
    admits the load, one step after the hold-off case above."""
    sched, _, (seq,) = _fire(monkeypatch, seq_factory)
    engine, sim, _ = _engine(engine_core, sched, rt, hold=False, delay=0.05)
    engine.step_hooks = ()
    progress_doorbell.install(None)

    _step(engine_core, engine)  # schedule()'s own early load ships it
    rt.next_event(0.1)
    engine._advance_idle_kv_transfer()
    assert progress_doorbell.rings() == 0 or not progress_doorbell.installed()
    _step(engine_core, engine)
    assert not sim.forwards  # the poll after this step reads it
    _step(engine_core, engine)
    assert sim.forwards == [(0.1, [seq.id])]


def test_the_tick_is_the_forward_s_span_on_the_run_clock(
    engine_core, monkeypatch, seq_factory, rt  # noqa: F811
):
    """`on_forward_done` gets the forward's wall seconds; the bound's tick is
    its span on the clock to its group's return, the loop's ``out_s`` after
    it left out."""
    sched, _, (seq,) = _fire(monkeypatch, seq_factory)
    engine, sim, hook = _engine(engine_core, sched, rt, tick_s=0.3, delay=0)

    _step(engine_core, engine)  # lands as it ships, prefills at once
    assert rt.asked == [] and sim.forwards == [(0.0, [seq.id])]
    assert hook.state.tick_s == pytest.approx(FORWARD_S)
    assert rt.now == pytest.approx(FORWARD_S + OUT_S)
    hook.on_forward_done(123.0)  # a wall time, ignored
    assert hook.state.tick_s == pytest.approx(FORWARD_S)
    # A DP dummy returns early on its own, but its group's step is the tick.
    engine.runner_mgr.call_func("dummy_execution", wait_out=True)
    hook.on_forward_done(0.0)
    assert hook.state.tick_s == pytest.approx(FORWARD_S)


def test_an_answer_asked_at_the_ring_s_instant_but_before_it_is_not_fresh(
    engine_core, monkeypatch, seq_factory, rt  # noqa: F811
):
    """Two polls and a ring at one instant: the answer whose query the first
    poll asked holds the ranks' state before the ring, so it is not the
    ring's; the ring count, not the clock, orders them. A ring a poll's own
    copies make is before the state that poll's query reads."""
    sched, _, _ = _fire(monkeypatch, seq_factory)
    _, sim, hook = _engine(engine_core, sched, rt, delay=0)
    hook._asked_at = -math.inf
    rung = hook._take_doorbell()  # the rings so far, all read
    assert hook._collect_answer_after(rung) == (True, False)  # asked before
    sim.ends["x"] = rt.now  # due now: lands and rings at the same instant
    sim.land_due()
    assert hook._take_doorbell() == rung + 1 and rt.now == 0.0
    rung += 1
    assert hook._collect_answer_after(rung) == (True, False)  # asked before it
    assert hook._collect_answer_after(rung) == (True, True)
    assert "x" in sched.finished_recving_kv_req_ids

    sim.ends["y"] = rt.now  # lands inside the next poll, before its snapshot
    assert hook._collect_answer_after(rung) == (True, True)
    rung = hook._take_doorbell()
    assert hook._collect_answer_after(rung) == (True, True)
    assert "y" in sched.finished_recving_kv_req_ids


def test_the_clocked_hook_is_one_class_defined_at_its_first_use():
    """Importing the module defines no class: ATOM's hook and the run's clock
    import torch, which no module of `compass.engines.atom.kv` may load
    (`test_kv_driverless_import.py`). `_clocked_load_wait` defines one class."""
    assert "ClockedLoadWait" not in vars(clocked_mod)
    assert clocked_mod._clocked_load_wait() is ClockedLoadWait
    assert issubclass(ClockedLoadWait, load_wait.OffloadLoadWait)


def _shell(owner_model=False):
    """A `StoreShell` as the hook reads it: its next load's end, what lands,
    and whether LP fabric answers its loads (the Store owner model)."""
    shell = StoreShell.__new__(StoreShell)
    shell.land_due, shell.next_load_end = (lambda: None), (lambda: math.inf)
    shell._getfab = object() if owner_model else None
    return shell


def _engine_on(connector):
    return SimpleNamespace(
        label="engine-P.dp0",
        scheduler=SimpleNamespace(kv_connector=connector),
        _wake_event=threading.Event(),
        runner_mgr=SimpleNamespace(call_func=lambda *a, **k: None),
    )


@pytest.fixture
def envs_unset(monkeypatch):
    """ATOM's defaults, the prefill delayer on."""
    for name in (
        "ATOM_OFFLOAD_LOAD_EVENT_WAIT",
        "ATOM_OFFLOAD_LOAD_WAIT_HOLD",
        "ATOM_OFFLOAD_MIDFORWARD_LOAD",
        "ATOM_ENABLE_PREFILL_DELAYER",
    ):
        monkeypatch.delenv(name, raising=False)


def test_the_substituted_hook_is_clocked_only_on_a_simulated_store_engine(
    monkeypatch, rt, unwrapped, envs_unset
):
    """ATOM's `load_wait_hook` still decides whether a hook runs and whether
    it holds; on a simulated engine whose tier is the Store shell (alone,
    under the Store owner model, or a `multi`'s offload tier) the hook is
    clocked; on a real run it is ATOM's."""
    clocked_mod.substitute()
    clocked_mod.substitute()  # once in a process
    assert load_wait.load_wait_hook.__wrapped__.__module__ == load_wait.__name__
    multi = SimpleNamespace(_prefetch_tier=lambda: _shell())
    config = _hook_config(STORE, dp_size=4)

    for connector in (_shell(), _shell(owner_model=True), multi):
        hook = load_wait.load_wait_hook(_engine_on(connector), config)
        assert type(hook) is ClockedLoadWait and hook.hold
        assert hook.state.dp_size == 4
    monkeypatch.setenv("ATOM_OFFLOAD_LOAD_WAIT_HOLD", "0")
    assert not load_wait.load_wait_hook(_engine_on(_shell()), config).hold
    monkeypatch.setenv("ATOM_OFFLOAD_LOAD_EVENT_WAIT", "0")
    assert load_wait.load_wait_hook(_engine_on(_shell()), config) is None
    monkeypatch.delenv("ATOM_OFFLOAD_LOAD_EVENT_WAIT")
    monkeypatch.setattr(clock, "_installed", None)
    assert type(load_wait.load_wait_hook(_engine_on(_shell()), config)) is (
        load_wait.OffloadLoadWait
    )


@pytest.mark.parametrize(
    "env, tier, refusal",
    [
        ({"ATOM_OFFLOAD_MIDFORWARD_LOAD": "1"}, _shell(), "ATOM_OFFLOAD_MIDFORWARD"),
        ({}, SimpleNamespace(), "is not the simulated Mooncake Store"),
    ],
    ids=["midforward", "another-early-tier"],
)
def test_a_simulated_engine_never_runs_atom_s_own_hold(
    monkeypatch, rt, unwrapped, envs_unset, env, tier, refusal
):
    """What ATOM's hook would run on the wall clock under a simulated one is
    refused by name: loads started while a forward runs, and an early tier
    other than the Store shell."""
    clocked_mod.substitute()
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=refusal):
        load_wait.load_wait_hook(_engine_on(tier), _hook_config(STORE))


@pytest.mark.parametrize("owner_model", [False, True], ids=["x", "owner-model"])
def test_a_dp_member_that_builds_the_hook_parks_at_its_prefill_delayer(
    monkeypatch, rt, unwrapped, envs_unset, owner_model
):
    """At ATOM's defaults, the prefill delayer on at DP above 1, a DP member
    builds the clocked hook, which installs the doorbell, and the member parks
    at the delayer's all_reduce (`run.park_at_the_prefill_delayer`). With no
    hook or no DP the delayer is ATOM's own, so a member parks once a step.
    Under the owner model too (cell P's switches)."""
    clocked_mod.substitute()
    allow = PrefillDelayer.should_allow_prefill
    alone = load_wait.load_wait_hook(_engine_on(_shell()), _hook_config(STORE, 1))
    assert type(alone) is ClockedLoadWait and alone.hold
    assert PrefillDelayer.should_allow_prefill is allow
    progress_doorbell.install(None)
    monkeypatch.setenv("ATOM_OFFLOAD_LOAD_EVENT_WAIT", "0")
    off = load_wait.load_wait_hook(
        _engine_on(_shell(owner_model)), _hook_config(STORE, 2)
    )
    assert off is None and PrefillDelayer.should_allow_prefill is allow
    monkeypatch.delenv("ATOM_OFFLOAD_LOAD_EVENT_WAIT")

    hook = load_wait.load_wait_hook(
        _engine_on(_shell(owner_model)), _hook_config(STORE, 2)
    )

    assert type(hook) is ClockedLoadWait and hook.hold and hook.state.dp_size == 2
    assert progress_doorbell.installed()
    assert PrefillDelayer.should_allow_prefill.__wrapped__ is allow


def test_a_simulated_engine_serves_no_doorbell_channel(monkeypatch, rt, unwrapped):
    """The rings a simulated engine reads are its Store shell's, on its step
    loop: `progress_doorbell.serve` opens no channel and hands its workers no
    address there, and is ATOM's own on a real run."""
    served = []
    monkeypatch.setattr(
        progress_doorbell, "serve", lambda config: served.append(config) or "channel"
    )
    clocked_mod.substitute()
    config = SimpleNamespace(kv_progress_doorbell_addr=None)

    assert progress_doorbell.serve(config) is None and not served
    assert config.kv_progress_doorbell_addr is None
    monkeypatch.setattr(clock, "_installed", None)
    assert progress_doorbell.serve(config) == "channel" and served == [config]


#: ATOM's methods `ClockedLoadWait` restates on the run's clock, by the sha256
#: of their source: one that changes fails here, so the restatement is re-read
#: against it (and these pins moved) before it drifts.
MIRRORED = {
    "before_schedule": "9c448cc91cd42a7d",
    "_take_doorbell": "d30afbfe0c140e61",
    "_collect_answer_after": "c2b7175106c6e992",
    "_fetch_fresh_answer": "f141181e49babb3a",
    "_wait_for_loads": "295deae1924725ab",
    "on_forward_done": "3c2b9dc2a6947eae",
}


def test_atom_s_methods_the_clocked_hook_restates_are_as_pinned():
    seen = {
        name: hashlib.sha256(
            inspect.getsource(getattr(load_wait.OffloadLoadWait, name)).encode()
        ).hexdigest()[:16]
        for name in MIRRORED
    }
    assert seen == MIRRORED
