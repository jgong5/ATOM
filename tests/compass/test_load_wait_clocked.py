# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM #3772's offload load wait on a simulated run's clock
(`atom.compass.kv.load_wait.ClockedLoadWait`).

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
import math
import queue
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from atom.compass.kv import load_wait as clocked_mod
from atom.compass.kv.load_wait import ClockedLoadWait
from atom.compass.kv.mooncake_store import StoreShell
from atom.kv_transfer import progress_doorbell
from atom.kv_transfer.offload import load_wait
from atom.model_engine.sequence import SequenceStatus
from atom.utils import clock
from tests.test_offload_load_event_wait import (  # noqa: F401
    _fire,
    _no_doorbell,
    _step,
    engine_core,
)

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
    """`_Sim` under the Store owner model: each shipped load sits on F's
    `DeferredLanes`, priced over `CHUNKS` chunks, and LP fabric's answer,
    quiet, reaches the engine `answer_after` past the priced end, with
    `extra`: taken at the first look at or after it (`land_due`), it moves
    the load's end by `extra`."""

    CHUNKS = 10

    def __init__(self, rt, sched, answer_after, extra) -> None:
        from atom.compass.kv.mooncake_store import DeferredLanes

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
    step hook; `tick_s` set as if a forward that long ran."""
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
    """F's `DeferredLanes` (``COMPASS_STORE_OWNER_MODEL=1``): the load's
    priced end, 0.0065, is a lower bound; LP fabric's answer, quiet, arrives
    0.0025 later with 0.004 of extra. The hold idles to the priced end, then
    looks again every `LOOK_S`, the engine's KV poll, takes the answer at the
    first look past it, idles to the answered end, 0.0105, and its forward
    carries the request: it does not end while the answer is still due."""
    from atom.compass.kv.load_wait import LOOK_S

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


def test_a_look_past_the_bound_is_never_taken(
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


def test_the_look_is_the_engine_s_kv_poll():
    from atom.compass.kv.load_wait import LOOK_S
    from atom.model_engine.engine_core import KV_IDLE_DRAIN_INTERVAL_S

    assert LOOK_S == KV_IDLE_DRAIN_INTERVAL_S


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
    import torch, which no module of `atom.compass.kv` may load
    (`test_kv_driverless_import.py`). Its ``ClockedLoadWait`` is the one class
    `_clocked_load_wait` defines, however it is reached; another name is
    still an AttributeError."""
    assert "ClockedLoadWait" not in vars(clocked_mod)
    assert clocked_mod.ClockedLoadWait is ClockedLoadWait
    assert clocked_mod._clocked_load_wait() is ClockedLoadWait
    assert issubclass(ClockedLoadWait, load_wait.OffloadLoadWait)
    missing = "ClockedLoadWaits"
    with pytest.raises(AttributeError, match=f"no attribute '{missing}'"):
        getattr(clocked_mod, missing)


def test_the_substituted_hook_is_clocked_only_on_a_simulated_store_engine(
    monkeypatch, rt
):
    monkeypatch.setattr(load_wait, "load_wait_hook", load_wait.load_wait_hook)
    clocked_mod.substitute()
    clocked_mod.substitute()  # once in a process
    assert load_wait.load_wait_hook.__wrapped__.__module__ == load_wait.__name__

    shell = StoreShell.__new__(StoreShell)
    shell.land_due, shell.next_load_end = (lambda: None), (lambda: math.inf)
    tier = SimpleNamespace(supports_early_load=True, _prefetch_tier=lambda: shell)
    config = SimpleNamespace(parallel_config=SimpleNamespace(data_parallel_size=4))

    def engine(connector):
        return SimpleNamespace(
            scheduler=SimpleNamespace(kv_connector=connector),
            _wake_event=threading.Event(),
            runner_mgr=SimpleNamespace(call_func=lambda *a, **k: None),
        )

    hook = load_wait.load_wait_hook(engine(tier), config)
    assert type(hook) is ClockedLoadWait and hook.hold and hook.state.dp_size == 4
    monkeypatch.setenv("ATOM_OFFLOAD_LOAD_WAIT_HOLD", "0")
    assert not load_wait.load_wait_hook(engine(tier), config).hold
    monkeypatch.setenv("ATOM_OFFLOAD_LOAD_EVENT_WAIT", "0")
    assert load_wait.load_wait_hook(engine(tier), config) is None
    monkeypatch.delenv("ATOM_OFFLOAD_LOAD_EVENT_WAIT")
    # Another early tier, or a real run: ATOM's own hook.
    other = SimpleNamespace(supports_early_load=True)
    assert type(load_wait.load_wait_hook(engine(other), config)) is (
        load_wait.OffloadLoadWait
    )
    monkeypatch.setattr(clock, "_installed", None)
    assert type(load_wait.load_wait_hook(engine(tier), config)) is (
        load_wait.OffloadLoadWait
    )


#: ATOM's methods `ClockedLoadWait` restates on the run's clock, by the sha256
#: of their source: one that changes fails here, so the restatement is re-read
#: against it (and these pins moved) before it drifts.
MIRRORED = {
    "before_schedule": "3211eb49644d1206",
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


def test_the_run_totals_outlive_the_log_windows(
    engine_core, monkeypatch, seq_factory, rt  # noqa: F811
):
    """ATOM's `[LOAD-WAIT]` log resets its counters at each window; the
    clocked hook's totals keep the run's sums, the open window's included."""
    from atom.compass.kv.load_wait import TOTALS

    sched, _, _ = _fire(monkeypatch, seq_factory)
    engine, _, hook = _engine(engine_core, sched, rt, tick_s=0.3, delay=0.05)
    _step(engine_core, engine)
    open_window = hook.load_wait_totals()
    hook.state.LOG_INTERVAL_S = 0.0
    hook.state.maybe_log("test")  # logs, and resets the window
    assert hook.state.waits == 0
    totals = hook.load_wait_totals()
    assert totals == open_window and set(totals) == set(TOTALS)
    assert (totals["steps"], totals["loads"], totals["waits"]) == (1, 1, 1)
    assert (totals["landed"], totals["timed_out"], totals["wakes"]) == (1, 0, 1)
    assert totals["held_s"] == pytest.approx(0.05)
    assert totals["bound_s"] == pytest.approx(0.3)


def test_an_engine_hands_in_its_load_wait_and_the_summary_counts_a_client_run_s(
    monkeypatch, tmp_path
):
    """The engine hand-in's ``load_wait``, and the run summary's per engine:
    client run 1's is the engine's at its end less that at client run 0's."""
    import json

    from test_lmcache_offload import STAGE1, StepStubBackend, Worker, runner

    from atom.compass import run as compass_run
    from atom.model_engine.engine_stats import EngineStats
    from atom.utils.clock import LPRuntime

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
        LPRuntime(compass_run.ENGINE, compass_run.channel_table(run), None),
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
    assert out["engine"] == {
        "waits": 5,
        "landed": 4,
        "held_s": pytest.approx(0.75),
    }
