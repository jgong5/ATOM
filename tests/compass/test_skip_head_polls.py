# SPDX-License-Identifier: MIT
"""`skip_head_polls` (#6461's port): a pipeline head holding requests passes the
KV polls whose passes can act on nothing until a message, each passed pass's
writes replayed.

What the groups below defend:

* **The clock replays each passed poll.** Under `LPRuntime.replay_each` the
  wait past the quiet polls calls every entry's replay once for each poll it
  passed, in order, up to its grant; without it, each `skipped` once, with the
  last poll passed.
* **The head's passes.** With the key, a head whose pipeline is full (parked)
  or whose running requests' tokens are all in flight with nothing waiting
  (drained) waits to its next push; a running request out of flight, or an idle
  head whose scheduler is unfinished, polls now. A drained pass's replay ticks
  the scheduler and the early load (pruning at `PRUNE_TICKS`) and looks at each
  KV model's metadata; a parked one's writes nothing. Without the key, a head
  with batches in flight polls now and nothing is replayed.

The engine is a stub with this tree's names (`Scheduler._pp_inflight_token_block`,
an `EarlyLoadState` with no early-load pass ahead of `schedule()`).
"""

import collections
import logging
import math
from types import SimpleNamespace

import pytest

from atom.compass import run as compass_run
from atom.model_engine.early_load import EarlyLoadState
from atom.model_engine.sequence import SequenceStatus
from tests.compass.clock.test_lp_runtime import ENGINE, _runtime

INF = math.inf
STEP = 0.001

# --- the clock replays each passed poll ----------------------------------------


def _waited(replay_each, grant):
    """The quiet wait from the poll at 0.001 with the models quiet to 0.0035
    (so to the poll at 0.004), the engine granted `grant` with no release: the
    grant, the request, and what each entry was told, in order."""
    rt, call = _runtime(ENGINE, (grant, {}))
    told = []
    rt.poll_s, rt.replay_each = STEP, replay_each
    rt.quiet[:] = [
        (lambda now: 0.0035, lambda t: told.append(("engine", t))),
        (lambda now: INF, lambda t: told.append(("model", t))),
    ]
    rt.dry_from = rt.calls  # the pass followed a quiet poll
    poll = rt.now + STEP
    g = call(rt._past_dry_polls, poll, INF, poll)
    ((kind, t, *_),) = rt.conn.sent
    return g, (kind, t), told


def test_each_poll_passed_is_replayed_in_order_under_replay_each():
    g, asked, told = _waited(True, 0.004)
    assert asked == ("NER", pytest.approx(0.004)) and g == pytest.approx(0.004)
    assert [who for who, _ in told] == ["engine", "model"] * 3
    assert [t for _, t in told] == pytest.approx(
        [0.001, 0.001, 0.002, 0.002, 0.003, 0.003]
    )


def test_without_replay_each_only_the_last_poll_passed_is_told():
    _, _, told = _waited(False, 0.004)
    assert told == [("engine", pytest.approx(0.003)), ("model", pytest.approx(0.003))]


def test_a_grant_short_of_the_tick_replays_only_the_polls_before_it():
    """A grant at 0.0025, short of the poll at 0.004 (a message released then,
    or a daemon deadline): the polls at 0.001 and 0.002 were passed, no other."""
    _, _, told = _waited(True, 0.0025)
    assert [t for _, t in told] == pytest.approx([0.001, 0.001, 0.002, 0.002])


# --- the head's passes -----------------------------------------------------------


class _Kv:
    """A KV model that may be quiet to `inf`; it counts the metadata looks."""

    is_offload, supports_early_load = True, True

    def __init__(self):
        self.metas, self.looks = [], []

    def quiet_until(self, now):
        return INF

    def skipped(self, t):
        pass

    def replay(self, t):
        self.looks.append(t)

    def replay_meta(self, t):
        self.metas.append(t)


def _head(
    in_flight, running=(), flight=(), waiting=(), finished=True, loads=(), statuses=None
):
    """A pipeline head (4 stages, two batches in flight at most) under
    `skip_dry_polls`, its metrics pushed at 0: the runtime, the engine, its KV
    model and `until`, `replayed`. A waiting request in `loads` has its Store
    load in flight (an early-load entry); each one's status is `statuses`' (by
    id), else WAITING_FOR_REMOTE_KVS if it loads, else WAITING."""
    kv = _Kv()
    early = EarlyLoadState()
    queued = []
    for i in waiting:
        default = (
            SequenceStatus.WAITING_FOR_REMOTE_KVS
            if i in loads
            else SequenceStatus.WAITING
        )
        queued.append(SimpleNamespace(id=i, status=(statuses or {}).get(i, default)))
    for seq in queued:
        if seq.id in loads:
            early.entries[seq.id] = (seq, 0.0)
    scheduler = SimpleNamespace(
        kv_connector=kv,
        _update_from_kv_xfer_finished=lambda output: None,
        engine_stats=SimpleNamespace(
            throughput_enabled=False, throughput_log_interval_steps=0
        ),
        block_manager=None,
        _save_abandon_timeout_s=lambda: 0.0,
        _still_loading=lambda seq: seq.id in loads,
        running=[SimpleNamespace(id=i) for i in running],
        waiting=queued,
        prefill_delayer=None,
        is_finished=lambda: finished,
        _partial_prefill_count=0,
        _pp_inflight_token_block=set(flight),
        _rejected=[],
        _abort_awaits_meta=False,
        finished_recving_kv_req_ids=set(),
        failed_recving_kv_req_ids=set(),
        delay_factor=0.0,
        _early_load=early,
        _connector_flag=lambda name: name == "is_offload",
        _schedule_tick=0,
    )
    engine = SimpleNamespace(
        scheduler=scheduler,
        kv_transfer_enabled=True,
        utility_handler=SimpleNamespace(push_metrics=lambda *a, **k: None),
        is_head=True,
        pp_size=4,
        pp_max_inflight=2,
        _in_flight=collections.deque(range(in_flight)),
        _is_engine_held=lambda: False,
        _dynamic_chunking_enabled=False,
        _next_idle_kv_drain=-INF,
    )
    rt = SimpleNamespace(member=None, quiet=[], now=0.0, poll_s=INF, replay_each=False)
    return rt, engine, kv, early


def _install(monkeypatch, head_polls, *args, check=False, **kwargs):
    rt, engine, kv, early = _head(*args, **kwargs)
    if check:  # `DRY_POLL_CHECK`: the check made, its exit line not registered
        monkeypatch.setenv(compass_run.DRY_POLL_CHECK, "1")
        monkeypatch.setattr(compass_run.atexit, "register", lambda *a, **k: None)
    else:
        monkeypatch.delenv(compass_run.DRY_POLL_CHECK, raising=False)
    monkeypatch.setattr(compass_run.clock, "installed", lambda: rt)
    compass_run.skip_dry_polls(engine, head_polls)
    engine.utility_handler.push_metrics()  # the next push at 0 + ATOM_METRICS_UPDATE_INTERVAL_S
    (until, replayed), *_ = rt.quiet
    return rt, engine, kv, early, until, replayed


def test_a_parked_head_waits_to_its_push_and_its_replay_writes_nothing(monkeypatch):
    rt, engine, kv, early, until, replayed = _install(
        monkeypatch, True, 2, running=(1, 2), flight=(1,), waiting=(3,)
    )
    assert rt.replay_each and until(0.0) > 0.0
    replayed(0.001)
    assert (engine.scheduler._schedule_tick, early.tick, kv.metas) == (0, 0, [])
    assert engine._next_idle_kv_drain == -INF


def test_a_drained_head_waits_and_its_replay_ticks_and_looks(monkeypatch):
    _, engine, kv, early, until, replayed = _install(
        monkeypatch, True, 1, running=(1, 2), flight=(1, 2)
    )
    assert until(0.0) > 0.0
    replayed(0.001)
    replayed(0.002)
    assert (engine.scheduler._schedule_tick, early.tick) == (2, 2)
    assert kv.metas == [0.001, 0.002]
    early.settled.add(9)
    early.tick = early.PRUNE_TICKS - 1
    replayed(0.003)
    assert (
        early.tick == early.PRUNE_TICKS and early.settled == set()
    )  # pruned to the (empty) waiting


def test_a_head_with_a_running_request_out_of_flight_polls_now(monkeypatch):
    *_, until, _ = _install(monkeypatch, True, 1, running=(1, 2), flight=(1,))
    assert until(0.0) == 0.0


def test_an_idle_head_with_its_scheduler_unfinished_polls_now(monkeypatch):
    *_, until, _ = _install(monkeypatch, True, 0, finished=False)
    assert until(0.0) == 0.0
    *_, until, _ = _install(monkeypatch, True, 0, finished=True)
    assert until(0.0) > 0.0


def test_without_the_key_a_head_with_batches_in_flight_polls_now(monkeypatch):
    rt, engine, kv, _, until, skipped = _install(
        monkeypatch, False, 2, running=(1,), flight=(1,)
    )
    assert not rt.replay_each and until(0.0) == 0.0
    skipped(0.001)
    assert engine.scheduler._schedule_tick == 0 and kv.metas == []


def test_the_run_file_key_is_a_per_run_bool():
    assert compass_run.SKIP_HEAD_POLLS in compass_run.PER_RUN


# --- a head whose waiting requests all load (batch 8, #6441) ---------------------


def test_a_head_whose_waiting_requests_all_load_waits_and_its_replay_ticks_and_prunes_to_them(
    monkeypatch,
):
    rt, engine, kv, early, until, replayed = _install(
        monkeypatch, True, 0, waiting=(3, 4), loads=(3, 4), finished=False
    )
    assert rt.replay_each and until(0.0) > 0.0
    replayed(0.001)
    assert (engine.scheduler._schedule_tick, early.tick, kv.metas) == (1, 1, [0.001])
    early.settled |= {3, 9}
    early.tick = early.PRUNE_TICKS - 1
    replayed(0.002)
    assert early.tick == early.PRUNE_TICKS and early.settled == {
        3
    }  # pruned to the requests waiting


@pytest.mark.parametrize(
    "loads, statuses",
    [
        ((3,), None),  # request 4 waits, not loading
        (
            (3, 4),
            {4: SequenceStatus.WAITING},
        ),  # request 4 is WAITING: the early-load scan may admit it
    ],
)
def test_a_head_with_a_waiting_request_its_passes_can_act_on_polls_now(
    monkeypatch, loads, statuses
):
    *_, until, _ = _install(
        monkeypatch,
        True,
        0,
        waiting=(3, 4),
        loads=loads,
        statuses=statuses,
        finished=False,
    )
    assert until(0.0) == 0.0


def test_the_dry_poll_check_holds_a_checked_pass_to_its_replay(monkeypatch):
    """`_DryPollCheck` with a `state` and its replay's `predict`: a pass that leaves `state()` where the replay would
    passes; one that leaves it elsewhere raises (batch 8)."""
    monkeypatch.setattr(compass_run.atexit, "register", lambda *a, **k: None)
    rt = SimpleNamespace(calls=0, n_released=0, next_seq={}, me="engine-P-pp0", now=0.0)
    cell = [5]
    check = compass_run._DryPollCheck(
        rt, lambda: (), lambda: cell[0], lambda: cell[0] + 1
    )
    check.begin(0.001, 0.001, 0.004, False)
    cell[0] = 6
    check.end()
    check.begin(0.002, 0.002, 0.004, False)
    cell[0] = 8
    with pytest.raises(RuntimeError, match="where its replay writes 7"):
        check.end()


def test_the_dry_poll_check_counts_its_checked_passes_by_kind_and_tells_them(
    monkeypatch, caplog
):
    """`_DryPollCheck` with a `kind`: each checked pass is counted under the kind it was at its start (None: idle),
    and its line tells the counts (batch 9), after the part the kit reads."""
    monkeypatch.setattr(compass_run.atexit, "register", lambda *a, **k: None)
    rt = SimpleNamespace(calls=0, n_released=0, next_seq={}, me="engine-P-pp0", now=0.0)
    kinds = iter(["loading", "loading", None, "parked"])
    check = compass_run._DryPollCheck(rt, lambda: (), kind=lambda: next(kinds))
    for t in (0.001, 0.002, 0.003, 0.004):
        check.begin(t, t, 0.009, False)
        check.end()
    assert check.kinds == {"parked": 1, "drained": 0, "loading": 2, "idle": 1}
    # ATOM's loggers may not propagate to caplog's
    logger = logging.getLogger(compass_run.__name__)
    logger.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.INFO, logger=compass_run.__name__):
            check.told("at exit")
    finally:
        logger.removeHandler(caplog.handler)
    assert (
        "compass: dry poll check, engine-P-pp0, at exit: 4 passed polls checked dry, 4 claimed; "
        "checked by kind: parked 1, drained 0, loading 2, idle 1"
    ) in caplog.text


def test_a_loading_head_s_checked_pass_is_counted_as_loading(monkeypatch):
    """Under `DRY_POLL_CHECK` the check reads the kind `until` set for the poll: a head whose waiting requests all
    load is a loading pass (batch 9)."""
    rt, *_, until, _ = _install(
        monkeypatch, True, 0, waiting=(3, 4), loads=(3, 4), finished=False, check=True
    )
    until(0.0)
    assert rt.dry_check.kind() == "loading"
    rt, *_, until, _ = _install(
        monkeypatch, True, 2, running=(1, 2), flight=(1,), waiting=(3,), check=True
    )
    until(0.0)
    assert rt.dry_check.kind() == "parked"
