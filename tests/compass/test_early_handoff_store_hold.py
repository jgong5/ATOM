# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""An early-handoff source (ATOM #3773 + #3976) whose prefix loads from the
Mooncake Store, under ATOM #3772's clocked load wait
(`atom.compass.kv.load_wait.ClockedLoadWait`).

The early tier load admits and parks the request before ``schedule()``: its
source is allocated, pinned and claimed on a tick that schedules none of its
prefill. Mooncake answers an early request only at the first step that
commits positive prefill work, so decode learns nothing of it while the load
is held, and the answer comes at the schedule of the step whose forward
carries its prefill. ATOM's engine step runs over S2's engine and Store
doubles (`test_load_wait_clocked.py`); the scheduler's connector is the
offload double beside the simulated P/D connector, as ATOM's composite fans
each call to both.
"""

from types import SimpleNamespace

from conftest import MockConfig
from test_kv_early_handoff import (  # noqa: F401  (geometry, the module fixture)
    OUT,
    Relay,
    early_request,
    geometry,
    make_pd,
)
from test_load_wait_clocked import _engine, _step, engine_core, rt  # noqa: F401
from test_scheduler_early_load import _Connector

from atom.model_engine.scheduler import Scheduler
from atom.utils import clock


class _WithEarly(_Connector):
    """The offload double, with the simulated P/D connector beside it, each
    call fanned to both as `MultiConnectorScheduler` fans it."""

    def __init__(self, early):
        super().__init__()
        self.early = early

    def admission_ready(self, seq):
        return self.early.admission_ready(seq)

    def update_state_after_alloc(self, seq):
        super().update_state_after_alloc(seq)
        self.early.update_state_after_alloc(seq)

    def cancel_preadmission(self, seq):
        super().cancel_preadmission(seq)
        self.early.cancel_preadmission(seq)

    def note_scheduled_tokens(self, seqs, counts):
        self.early.note_scheduled_tokens(seqs, counts)

    def should_defer_free(self, seq):
        return self.early.should_defer_free(seq)


def _held(monkeypatch, geometry, rt, delay, tick_s):  # noqa: F811
    early = make_pd(geometry, monkeypatch).p.kv_connector
    monkeypatch.setattr(clock, "_installed", rt)  # the engine's clock again
    early._rt.relays = {OUT: Relay(rt)}  # answers at the engine's clock
    monkeypatch.setenv("OFFLOAD_MIN_LOAD_TOKENS", "0")
    sched = Scheduler(
        MockConfig(max_num_seqs=8, max_num_batched_tokens=64, num_kvcache_blocks=100)
    )
    sched.kv_connector = _WithEarly(early)
    early.bind_block_manager(sched.block_manager)
    sched.set_prefill_delayer(None)

    def meta():
        early.build_connector_meta()
        return SimpleNamespace(reqs_to_recv={"load": object()})

    sched.kv_connector.build_connector_meta = meta
    x = early_request("early-x")  # 40 tokens, the double's tier hit its first 8
    sched.add(x)
    return early, sched, x


def test_a_source_allocated_for_a_held_store_load_is_answered_only_with_its_prefill(
    engine_core, monkeypatch, geometry, rt  # noqa: F811
):
    """The load shipped at 0 lands at 0.2, past the hold's 0.05 bound: the
    first step allocates, pins and claims the source for its load and holds
    to the bound, and no answer goes; the step after the load lands carries
    its prefill and answers at its schedule, 0.2."""
    early, sched, x = _held(monkeypatch, geometry, rt, delay=0.2, tick_s=0.05)
    engine, sim, _ = _engine(engine_core, sched, rt, tick_s=0.05, delay=0.2)
    relay = early._rt.relays[OUT]

    _step(engine_core, engine)
    assert rt.now == 0.05 and not sim.forwards, "the hold reached its bound"
    assert len(x.block_table) > 0 and early.should_defer_free(x)
    assert str(x.id) in early._spec_pins, "allocated before decode: pinned"
    assert relay.answers() == [], "answered on a tick that prefilled nothing"

    rt.next_event(0.2)
    engine._advance_idle_kv_transfer()
    _step(engine_core, engine)
    assert sim.forwards == [(0.2, [x.id])]
    assert relay.answers() == [(0.2, "early-x")]


def test_a_store_load_the_hold_waits_for_is_answered_at_the_held_step_s_schedule(
    engine_core, monkeypatch, geometry, rt  # noqa: F811
):
    """Inside the bound the step holds to the load's end, 0.05, and the
    forward that carries the prefill is that step's: answered at 0.05."""
    early, sched, x = _held(monkeypatch, geometry, rt, delay=0.05, tick_s=0.3)
    engine, sim, hook = _engine(engine_core, sched, rt, tick_s=0.3, delay=0.05)

    _step(engine_core, engine)

    assert sim.forwards == [(0.05, [x.id])]
    assert early._rt.relays[OUT].answers() == [(0.05, "early-x")]
    assert hook.state.landed == 1
