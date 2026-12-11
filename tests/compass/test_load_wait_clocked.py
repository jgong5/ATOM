# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM #3772's offload load wait on a simulated run's clock
(`ClockedLoadWait`, `atom.compass.kv.load_wait._clocked_load_wait`).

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
from atom.compass.kv.mooncake_store import StoreShell
from atom.kv_transfer import progress_doorbell
from atom.kv_transfer.offload import load_wait
from atom.model_engine.sequence import SequenceStatus
from atom.utils import clock
from tests.test_offload_load_event_wait import (  # noqa: F401
    STORE,
    _fire,
    _hook_config,
    _no_doorbell,
    _step,
    engine_core,
)

ClockedLoadWait = clocked_mod._clocked_load_wait()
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


def _engine(module, sched, rt, *, hold=True, tick_s=None, delay=0.05, **kw):
    """An engine double running ATOM's step with `ClockedLoadWait` its only
    step hook; `tick_s` set as if a forward that long ran."""
    sim = _Sim(rt, sched, delay, **kw)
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
    """ATOM's `load_wait_hook` and `progress_doorbell.serve` as ATOM defines
    them, put back after the test."""
    for module, name in ((load_wait, "load_wait_hook"), (progress_doorbell, "serve")):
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
    """ATOM's defaults, the prefill delayer off (`DELAYER_NOTE`)."""
    for name in (
        "ATOM_OFFLOAD_LOAD_EVENT_WAIT",
        "ATOM_OFFLOAD_LOAD_WAIT_HOLD",
        "ATOM_OFFLOAD_MIDFORWARD_LOAD",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ATOM_ENABLE_PREFILL_DELAYER", "0")


def test_the_substituted_hook_is_clocked_only_on_a_simulated_store_engine(
    monkeypatch, rt, unwrapped, envs_unset
):
    """ATOM's `load_wait_hook` still decides whether a hook runs and whether
    it holds; on a simulated engine whose tier is the Store shell (alone, or
    a `multi`'s offload tier) the hook is clocked; on a real run it is
    ATOM's."""
    clocked_mod.substitute()
    clocked_mod.substitute()  # once in a process
    assert load_wait.load_wait_hook.__wrapped__.__module__ == load_wait.__name__
    multi = SimpleNamespace(_prefetch_tier=lambda: _shell())
    config = _hook_config(STORE, dp_size=4)

    for connector in (_shell(), multi):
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
        ({}, _shell(owner_model=True), "COMPASS_STORE_OWNER_MODEL"),
    ],
    ids=["midforward", "another-early-tier", "hold-under-the-owner-model"],
)
def test_a_simulated_engine_never_runs_atom_s_own_hold(
    monkeypatch, rt, unwrapped, envs_unset, env, tier, refusal
):
    """What ATOM's hook would run on the wall clock under a simulated one is
    refused by name: loads started while a forward runs, an early tier other
    than the Store shell, and the hold under the Store owner model, whose
    loads land when LP fabric answers. The owner model without the hold is
    clocked."""
    clocked_mod.substitute()
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=refusal):
        load_wait.load_wait_hook(_engine_on(tier), _hook_config(STORE))
    if refusal == "COMPASS_STORE_OWNER_MODEL":
        monkeypatch.setenv("ATOM_OFFLOAD_LOAD_WAIT_HOLD", "0")
        hook = load_wait.load_wait_hook(_engine_on(tier), _hook_config(STORE))
        assert type(hook) is ClockedLoadWait and not hook.hold


@pytest.mark.parametrize("owner_model", [False, True], ids=["x", "owner-model"])
def test_beside_the_prefill_delayer_a_dp_member_builds_no_hook_and_says_so(
    monkeypatch, rt, unwrapped, envs_unset, owner_model
):
    """A DP member whose prefill delayer runs (ATOM's default at DP above 1)
    builds no hook until #4672, so no doorbell is installed and its steps are
    those of ``ATOM_OFFLOAD_LOAD_EVENT_WAIT=0``, the tip's before the Store
    loaded early; its Store shell states the skipped hold for the run's
    record. Under the owner model too (cell P's switches), where the hold
    would refuse. Without DP the hold is clocked."""
    clocked_mod.substitute()
    monkeypatch.setenv("ATOM_ENABLE_PREFILL_DELAYER", "1")
    shell = _shell(owner_model)

    assert load_wait.load_wait_hook(_engine_on(shell), _hook_config(STORE, 2)) is None
    assert not progress_doorbell.installed()
    assert shell.load_wait == clocked_mod.DELAYER_NOTE
    assert "#4672" in clocked_mod.DELAYER_NOTE
    alone = _shell()
    hook = load_wait.load_wait_hook(_engine_on(alone), _hook_config(STORE, 1))
    assert type(hook) is ClockedLoadWait and hook.hold and alone.load_wait is None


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
