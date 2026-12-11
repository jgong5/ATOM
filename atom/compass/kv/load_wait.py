# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM #3772's offload load wait on a simulated run's clock, for an engine
whose offload tier is the simulated Mooncake Store (`StoreShell`,
`atom.compass.kv.mooncake_store`).

ATOM's step hook (`atom.kv_transfer.offload.load_wait.OffloadLoadWait`,
``ATOM_OFFLOAD_LOAD_EVENT_WAIT=1``) starts a tick's early tier loads ahead of
`schedule()`, ships them at once, and then either

- holds the step for them (``ATOM_OFFLOAD_LOAD_WAIT_HOLD=1``, the default)
  while holding pays, bounded by the last forward's time (`LoadWaitState`),
  woken by the KV progress doorbell a worker rings as each load job ends, so
  the first forward takes a load in flight instead of leaving it to a later
  one; or
- with an unread doorbell, fetches one completion answer requested after the
  ring, so the `schedule()` that follows admits a load that already landed.

On the real clock that hook waits on a `threading.Event` against wall-clock
deadlines, and its bound is a forward's wall time, which on a simulated run
includes the forward's park for its grant: a wait there cannot advance the
clock a simulated load lands on. `ClockedLoadWait` is that hook with the same
decisions, ATOM's own `prestart_tier_loads`, `load_wait_tradeoff` and
`LoadWaitState`, and its waits and times on the engine LP's clock:

- **The doorbell.** `StoreShell` runs a rank's load at its lane's priced end
  and rings the doorbell then (`StoreShell._run_due`), as the worker's
  `LoadExecutor` rings at each load job's end; the engine's doorbell sets its
  KV progress event and counts the ring, as the doorbell channel's listener
  does for a worker's ring. No worker rings, so the engine serves no doorbell
  channel (`progress_doorbell.serve`).
- **The hold** is an idle point of the step loop, `LPRuntime.next_event`, to
  the earliest of its bound, the next load a lane holds
  (`StoreShell.next_load_end`) and an arrival; there the loads due land and
  ring. Under DP the holding member asks for time alone between its state
  sync and its park, as a Store renewal's wait does, and its peers' parks
  stand in for them (`run._park_before_dispatch`): the group's forward starts
  at the latest member's clock, as the real peers wait for it at the
  forward's collective.
- **The bound's tick** (`LoadWaitState.tick_s`) is the last forward's span on
  the run's clock, from its call, its park included, to its DP group's
  return (the latest of the reply's ``group_targets``; a real dummy's
  collectives wait for its peers' forwards), the engine loop's time after it
  (``out_s``) left out; not the wall seconds the engine hands
  `on_forward_done` (`EngineCore` times its forwards on the wall clock).
- **"An answer requested after the ring."** ATOM tells a completion answer
  that holds a ring's load from one that may not by when each was asked for,
  on the wall clock. Here a ring, the answer's request and its snapshot often
  share one instant, so the order is the doorbell's own: an answer is fresh
  when its query was asked once every ring taken had rung. `StoreShell`
  answers one poll behind (`process_completions`), as the engine's pipelined
  aggregation does: the answer a poll applies is the ranks' state at the poll
  before, taken after that poll's own copies landed and rang. A worker
  answers a simulated query at once, so the round trip a fresh answer waits
  for costs no time.

Installed by `substitute` (from `mooncake_store.substitute`, on a simulated
engine that offloads to the Store): ATOM's `load_wait_hook` decides as before
whether a hook runs (`progress_doorbell.enabled`: ``ATOM_OFFLOAD_LOAD_EVENT_WAIT``
and the tier's `supports_early_load`) and whether it holds; a run with no hook
installs no doorbell, so `StoreShell`'s ring does nothing. Refused by name on
a simulated engine: ``ATOM_OFFLOAD_MIDFORWARD_LOAD`` (`MIDFORWARD_REFUSAL`),
the hook on a DP member whose prefill delayer runs (`DELAYER_REFUSAL`), and
the hold under the Store owner model (`OWNER_MODEL_REFUSAL`).

Importing this module loads no device runtime, as every module of
`atom.compass.kv` (`tests/compass/test_kv_driverless_import.py`): ATOM's hook,
its doorbell and `atom.utils.clock` import torch, so `ClockedLoadWait` is
defined at its first use (`_clocked_load_wait`, as
`mooncake_store._clocked_lookup` defines its lookup), and the module's
``ClockedLoadWait`` is that class.
"""

from __future__ import annotations

import functools
import math

#: ``ATOM_OFFLOAD_MIDFORWARD_LOAD`` starts tier loads while the engine waits
#: for a forward's reply and sends them on the workers' side channel
#: (`OffloadLoadWait._midforward_pass`); the simulated Store prices a load only
#: as `build_connector_meta` hands it out on the step loop.
MIDFORWARD_REFUSAL = (
    "ATOM_OFFLOAD_MIDFORWARD_LOAD starts tier loads while a forward runs and "
    "sends them on the workers' side channel; the simulated Mooncake Store "
    "prices only the loads its step loop hands out"
)
#: A stopgap until #4672: a DP member's hook asks for time alone before
#: `schedule()` (the hold, or a Store renewal as it ships its loads), which
#: completes only once its peers park before their forwards; a peer whose
#: `schedule()` runs the prefill delayer's all_reduce waits there for this
#: member, outside the clock, and never parks.
DELAYER_REFUSAL = (
    "the offload load wait on a simulated DP prefill waits for its peers on the "
    "run's clock, while ATOM's prefill delayer has them wait in its all_reduce, "
    "which no simulated clock call ends: set ATOM_ENABLE_PREFILL_DELAYER=0, or "
    "ATOM_OFFLOAD_LOAD_EVENT_WAIT=0 to model no load wait"
)
#: A stopgap until #4664: under the Store owner model a load lands when LP
#: fabric's answer is read (`mooncake_store.DeferredLanes`), whose time the
#: hold does not know.
OWNER_MODEL_REFUSAL = (
    "ATOM_OFFLOAD_LOAD_WAIT_HOLD holds a step until its Store loads land, and "
    "under the Store owner model (COMPASS_STORE_OWNER_MODEL=1) a load lands "
    "when LP fabric answers, which the simulated hold does not wait for yet: "
    "set ATOM_OFFLOAD_LOAD_WAIT_HOLD=0"
)


def substitute() -> None:
    """Have ATOM's `load_wait_hook` hand an engine on a simulated clock, whose
    offload tier is `StoreShell`, a `ClockedLoadWait`, and its
    `progress_doorbell.serve` open no channel there; once in a process."""
    from atom.kv_transfer import progress_doorbell
    from atom.kv_transfer.offload import load_wait
    from atom.utils import clock, envs

    made, serve = load_wait.load_wait_hook, progress_doorbell.serve
    if getattr(made, "compass_clocked", False):
        return

    @functools.wraps(made)
    def clocked(engine, config):
        if clock.installed() is None:
            return made(engine, config)
        if envs.ATOM_OFFLOAD_MIDFORWARD_LOAD:
            raise ValueError(MIDFORWARD_REFUSAL)
        hook = made(engine, config)
        if hook is None:
            return None
        store = store_shell(engine.scheduler.kv_connector)
        if store is None:
            raise ValueError(
                "a simulated engine's offload tier loads early and is not the "
                "simulated Mooncake Store: ATOM's offload load wait would hold "
                "its steps on the wall clock"
            )
        # ATOM's DP engine builds the delayer under this switch, after its hooks.
        if hook.state.dp_size > 1 and envs.ATOM_ENABLE_PREFILL_DELAYER:
            raise ValueError(DELAYER_REFUSAL)
        if hook.hold and store._getfab is not None:
            raise ValueError(OWNER_MODEL_REFUSAL)
        return _clocked_load_wait()(engine, hook.state.dp_size, hold=hook.hold)

    @functools.wraps(serve)
    def served(config):
        # On a simulated engine the rings are the Store shell's own, on the
        # step loop, and no worker rings.
        return serve(config) if clock.installed() is None else None

    clocked.compass_clocked = True
    load_wait.load_wait_hook = clocked
    progress_doorbell.serve = served


def store_shell(connector):
    """The `StoreShell` that is `connector`'s offload tier, or None."""
    from atom.compass.kv.mooncake_store import StoreShell

    tier = getattr(connector, "_prefetch_tier", None)
    tier = tier() if callable(tier) else connector
    return tier if isinstance(tier, StoreShell) else None


def __getattr__(name: str):
    """``ClockedLoadWait``, defined at its first use (module docstring)."""
    if name == "ClockedLoadWait":
        return _clocked_load_wait()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


@functools.cache
def _clocked_load_wait():
    """`ClockedLoadWait`, defined once ATOM's `OffloadLoadWait` and the run's
    clock may be imported; one class in a process."""
    from atom.kv_transfer import progress_doorbell
    from atom.kv_transfer.offload import load_wait
    from atom.utils import clock

    class ClockedLoadWait(load_wait.OffloadLoadWait):
        """`OffloadLoadWait` on the engine LP's clock (module docstring). Each
        method below is ATOM's of the same name, its waits and times the LP's.
        Midforward loads are refused (`MIDFORWARD_REFUSAL`), so a step holds
        for its own loads alone."""

        def __init__(self, engine, dp_size: int, *, hold: bool, store=None) -> None:
            """`store`: the tier's `next_load_end` and `land_due`, by default the
            engine's `StoreShell`."""
            super().__init__(engine, dp_size, hold=hold)
            self._rt = clock.installed()
            self._store = store or store_shell(engine.scheduler.kv_connector)
            if self._rt is None or self._store is None:
                raise ValueError(
                    "the clocked offload load wait runs on a simulated engine whose "
                    "offload tier is the simulated Mooncake Store"
                )
            self._forward_s = 0.0  # the last forward's span on the run's clock
            self._time_forwards(engine.runner_mgr)

        def _time_forwards(self, mgr) -> None:
            """Have `mgr` time each forward call, real or the DP dummy, on the
            run's clock: from the call, its park included, to the group's return,
            the latest of the reply's ``group_targets`` (its own return without
            DP), as a real forward's collectives pair it with its peers'; the
            engine loop's ``out_s`` after it is no part of it (`clock.charge`)."""
            from atom.compass.run import FORWARD_CALLS

            rt, call = self._rt, mgr.call_func

            @functools.wraps(call)
            def timed(func_name, *args, **kwargs):
                if func_name not in FORWARD_CALLS:
                    return call(func_name, *args, **kwargs)
                at = rt.now
                out = call(func_name, *args, **kwargs)
                own = getattr(out, "predicted_s", None)
                if own is not None:
                    # `charge` left the clock at its call plus own + out_s.
                    charged = rt.now - own - (getattr(out, "out_s", None) or 0.0)
                    group = max(getattr(out, "group_targets", None) or (own,))
                    self._forward_s = max(0.0, charged - at + group)
                return out

            mgr.call_func = timed

        def _now(self) -> float:
            return self._rt.read_clock()

        # -- hooks -----------------------------------------------------------

        def on_forward_done(self, seconds: float) -> None:
            """`seconds` is the forward's wall time; the tick is its span on the
            run's clock."""
            self.state.tick_s = self._forward_s

        def before_schedule(self) -> None:
            engine = self._engine
            scheduler = engine.scheduler
            state = self.state
            self._asked_at = -math.inf
            started = load_wait.prestart_tier_loads(scheduler)
            held = False
            if started:
                self._ship_connector_meta()
                state.steps += 1
                state.loads += len(started)
                if self.hold and self._rt.in_run:
                    budget = state.budget_s(
                        *load_wait.load_wait_tradeoff(scheduler, started),
                        group_decoding=getattr(engine, "dp_group_decoding", False),
                    )
                    if budget > 0.0:
                        t0 = self._now()
                        pending = self._wait_for_loads(started, t0 + budget)
                        state.note_wait(
                            len(started) - pending, pending, self._now() - t0, budget
                        )
                        held = True
                    else:
                        state.skipped += 1
            if not held:
                self._fetch_fresh_answer()
            state.maybe_log(engine.label)

        # -- internals -------------------------------------------------------

        def _take_doorbell(self) -> int:
            """Mark every ring so far read; returns the ring count, the order an
            answer's request is told against (`_collect_answer_after`)."""
            self._seen_rings = progress_doorbell.rings()
            return self._seen_rings

        def _collect_answer_after(self, rung_at: int) -> tuple[bool, bool]:
            """ATOM's, `rung_at` and the query's request in rings: the query the
            call requests is asked once every ring up to its return has rung, the
            rings of the copies its own poll landed included, since those landed
            before the ranks' state the next answer holds was taken."""
            engine = self._engine
            asked_at = self._asked_at
            answered = engine._collect_kv_transfer_progress() is not None
            if answered:
                self._asked_at = progress_doorbell.rings()
            # A load parked on its lease renewal leaves as soon as it is free.
            self._ship_connector_meta()
            return answered, answered and asked_at >= rung_at

        def _fetch_fresh_answer(self) -> None:
            """ATOM's: an unread doorbell fetches one answer requested after it.
            The simulated worker answers at once, so the round trip ATOM waits for
            between two polls takes no time; an aggregation left unanswered
            leaves the ring for the next step."""
            if not self._unread_doorbell() or self.state.tick_s <= 0.0:
                return
            rung_at = self._take_doorbell()
            self.state.fresh += 1
            while True:
                answered, fresh = self._collect_answer_after(rung_at)
                if fresh or not answered:
                    return

        def _wait_for_loads(self, loading, deadline: float) -> int:
            """ATOM's, its waits idle points on the run's clock (`_idle`); returns
            how many requests of `loading` still load."""
            scheduler = self._engine.scheduler
            rung_at = None
            while True:
                pending = sum(1 for seq in loading if scheduler._still_loading(seq))
                if not pending or self._now() >= deadline:
                    return pending
                if rung_at is None:
                    if not self._unread_doorbell():
                        if not self._idle(deadline):
                            return pending
                        continue
                    rung_at = self._take_doorbell()
                    self.state.wakes += 1
                answered, fresh = self._collect_answer_after(rung_at)
                if fresh:
                    rung_at = None
                elif not answered and not self._idle(deadline):
                    return pending

        def _idle(self, deadline: float) -> bool:
            """The hold's wait: land what is due; with no ring, idle to `deadline`,
            the next load a lane holds or an arrival, whichever is first, and land
            what is due there. False once nothing more can come before `deadline`
            or the run ended."""
            rt, store = self._rt, self._store
            store.land_due()
            if self._unread_doorbell():
                return True
            until = min(deadline, store.next_load_end())
            if not rt.in_run or until <= rt.now:
                return False
            rt.next_event(until)
            store.land_due()
            return rt.in_run

    return ClockedLoadWait
