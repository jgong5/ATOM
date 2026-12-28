# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A runner's host and device timelines (`HostDeviceRecurrence`), its host
laws' vocabulary, and the least a pipeline stage's send takes
(`least_pipeline_sends`), in a module that imports no torch: every process of
a run computes the channel table's declarations from the run file alike, the
client's among them, whose environment has no torch (#6216's prototype).
`compass.engines.atom.runner.overrides` re-exports each name."""

from __future__ import annotations

import collections
import math
from typing import Any

import numpy as np

HOST_SEGMENTS = ("E", "W_pre", "W_launch", "W_post")  # in the order the host runs them

#: The part of prepare after the MTP status wait; an output forward runs it under MTP.
MTP_SEGMENT = "W_inputs"

#: Under MTP, from the previous output forward's target end to its MTP status
#: wait's return: the status copy's latency, which holds R1's release.
MTP_COPY = "L_mtp"

#: The part of `W_launch` a later pipeline stage runs before it receives its input.
PP_RECV_SEGMENT = "W_recv"

#: The engine loop from a forward's exit to its next input pull: the charge's `out_s`.
OUT_SEGMENT = "E_out"

#: Every segment a law may price.
SEGMENTS = (*HOST_SEGMENTS, MTP_SEGMENT, MTP_COPY, PP_RECV_SEGMENT, OUT_SEGMENT)

FORWARD_KINDS = ("decode", "prefill", "middle")

#: The host-law kind of a DP rank's dummy forward at a step its group prefills
#: (`step_linear_fit._fit_dummy`), which a batch's `compass_dummy` marks.
DUMMY_KIND = "dummy"

#: The kinds a host entry's laws and columns may name.
HOST_LAW_KINDS = (*FORWARD_KINDS, DUMMY_KIND)

#: The least law features ``(1, tokens, seqs)`` of a forward that sends down a
#: pipeline: a stage forwards only a batch holding a request
#: (`PPEngineCoreProc._pp_head_step`, `_downstream_busy_loop`), each request
#: scheduled at least one token.
SENDING_SHAPE = (1, 1, 1)

#: `admit` for a host entry fitted before admissions were priced apart, whose
#: `E` laws hold them: they cost nothing on top.
ADMISSION_IN_E = (0.0, 0.0, 0.0)

#: How many results of earlier forwards a cache here keeps, by the inputs they
#: came from, before it empties and starts again.
KEPT = 1024

#: The width of an `admit` that prices the DP group's parked offload-tier
#: loads beside the admissions (`step_linear_fit.ADMIT_PARK_FEATURES`).
ADMIT_PARK_WIDTH = 4

#: ``COMPASS_HOST_LAUNCH_POOL=1`` (opt-in; unset or 0, every launch as the laws
#: price it): a forward's `W_launch` is the host entry's `LAUNCH_POOL` field's,
#: which only a fit under ``COMPASS_FIT_HOST_LAUNCH_POOL`` writes
#: (`compass.pricing.step.fit.launch_pool`): its
#: kind's constant plus ``c1_s x w + c2_s x w^2``, ``w`` the P->D write tasks in
#: service in its stage's process at its launch's start (a later stage's: once
#: the stage before's metadata is in), at most the producer's send pool. In
#: ATOM each P stage process's Mooncake producer serves every write request (the
#: consumer posts one a worker, i.e. one a decode TP rank: ``mooncake_connector``
#: ``_write_listener``) as one task of its send executor (``ThreadPoolExecutor``
#: of ``num_worker_threads``; ``pd_producer.send_worker_count``,
#: default ``types.DEFAULT_SHARDED_STAGING_WORKERS`` = 16): numpy descriptors,
#: staging gathers and RDMA batches in Python, beside the main thread's kernel
#: launch, under the process's one GIL. On MiniMax-M3.1's CAL (#3720, its
#: segments from c24 to the highest concurrency) a free launch took ~24 ms
#: with up to two tasks in service, 65-95 ms with 6-9 and 180-240 ms with 14-16
#: (never more than 16), one segment's main thread running 0.95 -> 0.33 of its
#: launch; leave one segment out (mean-centred) the term's RMSE was 31.5 ms
#: against 36.8 and 37.5 for terms on the share of the launch P->D calls cover
#: and on their count. A batch's ``compass_pd_tasks`` are ``(start, end,
#: tasks)`` spans its serving connector states (`compass.engines.atom.kv.connector.
#: pd_tasks`); the cap is the run's own pool (`connector.send_workers`), never
#: the field's.
#: The host entry's field that switch (`compass.engines.atom.kv.connector.HOST_LAUNCH_POOL`)
#: prices launches by.
LAUNCH_POOL = "launch_pool"


def launch_pool_entry(entry: Any, cap: Any = None) -> dict:
    """`LAUNCH_POOL`'s field as a recurrence prices it: ``W_launch`` (a constant
    in seconds by kind), ``c1_s`` (seconds a task in service) and ``c2_s``
    (seconds a task squared), none negative; with `cap`, the send pool's size,
    a positive whole number a run reads from its own deployment
    (`compass.engines.atom.kv.connector.send_workers`), not from the field. Its
    ``centring`` and anything else it states are the fit's record, not read."""
    if not isinstance(entry, dict):
        raise ValueError(f"the host laws' {LAUNCH_POOL} is {entry!r}, not a mapping")
    base = entry.get("W_launch")
    if not isinstance(base, dict) or not base or not set(base) <= set(HOST_LAW_KINDS):
        raise ValueError(
            f"the host laws' {LAUNCH_POOL} states W_launch {base!r}, not a constant "
            f"by kind of {HOST_LAW_KINDS}"
        )
    c1, c2 = entry.get("c1_s"), entry.get("c2_s")
    seconds = [c1, c2, *base.values()]
    if any(
        not isinstance(v, (int, float)) or isinstance(v, bool) or v < 0 for v in seconds
    ):
        raise ValueError(
            f"the host laws' {LAUNCH_POOL} states c1_s {c1!r}, c2_s {c2!r} and "
            f"W_launch {base!r}; each is seconds, not negative"
        )
    out = {
        "W_launch": {k: float(v) for k, v in base.items()},
        "c1_s": float(c1),
        "c2_s": float(c2),
    }
    if cap is not None:
        if not isinstance(cap, int) or isinstance(cap, bool) or cap < 1:
            raise ValueError(
                f"the send pool caps the tasks at {cap!r}, not a positive whole number"
            )
        out["cap"] = cap
    return out


def tasks_at(spans, t: float, cap: int) -> int:
    """The tasks of `spans`, each ``(start, end, tasks)``, in service at `t`
    (``start <= t < end``), at most `cap`."""
    return min(sum(int(n) for s, e, n in spans if s <= t < e), int(cap))


def forward_shape(batch: Any) -> tuple[str, tuple]:
    """A forward's kind in `FORWARD_KINDS` and its law features ``(1, tokens, seqs)``."""
    kind = "decode" if batch.total_seqs_num_prefill == 0 else "prefill"
    kind = kind if batch.produces_output() else "middle"
    return kind, (1, batch.total_tokens_num, batch.total_seqs_num)


def _least_linear(coefficients) -> float:
    """The least of law coefficients on ``(1, tokens, seqs)`` over a forward
    that sends down a pipeline (`SENDING_SHAPE`); -inf where tokens or seqs
    takes one below 0, which a batch large enough drives below any bound."""
    if any(c < 0 for c in coefficients[1:]):
        return -math.inf
    return float(np.dot(coefficients, SENDING_SHAPE))


def _least_columns(columns: dict, queue: dict) -> float:
    """The least a segment's launch columns `columns`, feature to coefficient,
    add: a queue column's value lies from 0 to its saturation in `queue`
    (`step_labels.queue_columns`), the only column a pipeline stage's
    `HostDeviceRecurrence` keeps (the head's); any other has no least."""
    least = 0.0
    for feature, c in columns.items():
        if feature not in queue:
            return -math.inf
        least += min(0.0, c * queue[feature])
    return least


class HostDeviceRecurrence:
    """One runner's host and device timelines, composed into each forward's charge.

    The host runs `HOST_SEGMENTS` from `now`. A forward's entry waits for the
    device work two forwards back, or on a pipeline stage `stage = (rank, pp)`,
    `pp` forwards back; an output forward, after launch, waits for the previous
    output forward's, or for its own on the last stage or a single stage that does not `defer` its output, and on any other stage
    for nothing. With `mtp`, a forward's device work is its target's and then
    its draft's, and an output forward on a single stage that defers waits before launch, for
    the previous output forward's target and then `MTP_COPY`; `MTP_SEGMENT`
    runs after that wait, before the launch. A batch whose
    `compass_status_deferred` is true, whose MTP status ATOM takes after its
    launch (`status_deferred`), waits for none before it. A batch's `compass_queued_s`,
    the device work its prepare queued ahead of its launch, runs after
    `ends[-1]`; a run sets none, so there a busy launch starts its device
    early by that work. With `sync`, every forward leaves no earlier than its
    own device end, as one that synchronizes its stream before it returns
    does. `additive`, the run file's ``host_additive``, implies `sync` and
    starts the device no earlier than the launch's end, so a forward charges
    its host segments plus its device time; a pipeline stage refuses it. `ends[-1]`
    is the last forward's device end. `laws[kind][segment]` are coefficients on `(1,
    tokens, seqs)`; `charge` says what an absent one costs. `now` reads the engine LP's clock.
    `segments` holds the seconds the last `charge` charged each segment, 0 for
    one in `skip`. `admit`, coefficients on `admit_x` of a batch's
    `compass_admitted`, adds what its admissions cost to its `E`, except on a
    pipeline stage that receives its input; None, a fit that priced them apart
    and fitted no law for them, and `device_end` refuses a forward that admits.
    Four coefficients (`step_linear_fit.ADMIT_PARK_FEATURES`) take
    `admit_park_x` of it and the batch's `compass_parked`, the tokens of the
    offload-tier loads its DP group parked at the step (`group_parked`); a
    forward that admits without one is refused, naming ``admit.parked``.
    `columns[kind][segment]` prices launch features, a batch's `compass_launch`,
    which its caller sets from `predicted`; `launch`, the provider and graph
    sets predicting them, refuses a column naming a feature it lacks; a
    pipeline stage refuses any column. `paths[kind][segment]`, from a host
    fit under `COMPASS_FIT_HOST_KIND_BLOCKS=1` (`fit.host_blocks`), maps a
    launch path (`pricing.step.launch.path`), a batch's `compass_path`, which its
    caller sets from `path`, to the constant that segment takes on it in
    place of its law's own; a path it does not name keeps the law's. A
    pipeline stage refuses them, as it does columns. `stalls`, a host entry's
    `step_labels.STALLS`, maps a launch path to ``first_s``, what a rank's
    first launch of a shape on it costs (`launch_stall`); `path` then names a
    forward's path for them too. `waits`, a host entry's `step_labels.WAITS`
    from a host fit under `COMPASS_FIT_LAUNCH_WAIT=1`, names the kinds whose
    launch starts no earlier than the device end of the forward before it,
    `ends[-1]`, as their real launch waits for it there, which their
    `W_launch` laws then leave out; empty, every launch starts at its prepare
    end, as before.
    `queued`, a host entry's `step_labels.DECODE_QUEUED` (capture rung to
    seconds), is the device work an MTP decode at that rung queues ahead of its
    launch; the priced step sets it as the batch's `compass_queued_s`. None, a
    fit without the switch, queues none, as before. `idle_period`, a host
    entry's `cost.IDLE_GROUP_PERIOD`, is the seconds an idle-group dummy step
    takes in all (`idle_period_end`); None, the laws price it as any other step.
    With `own_draft`, true unless it defers, an output forward that waits for its own
    target leaves no earlier than its device end, as one that reads its own draft ids does.
    A batch whose `compass_dummy` is true, a DP rank's dummy forward at a step
    its group prefills, is priced as `DUMMY_KIND` where the laws state it: each
    segment, and each column, `DUMMY_KIND` states, else `decode`'s, the kind
    `forward_shape` gives an empty batch that produces output; one that
    produces none, whose labels `DUMMY_KIND` holds no `W_post` of, stays a
    middle chunk. On the last stage of a runner that does not defer its output,
    as a prefill-decode producer, such a dummy reads no token, so its exit
    waits for no output, its own or its group's: it leaves at its launch and
    `W_post`, and marks no output end. On #3720's
    cell B (P at DP2) a dummy beside its peer's middle chunk left 2.6 ms after
    it entered while its device ran the peer's 162 ms; charged as an output
    forward, it held the group's next step, the prompt's tail, until the
    middle chunk's device end, where the real tail's 55 ms launch runs beside
    it (b3_B3 c=32: a 6272-token chunk and its 181-token tail took 233 ms
    against 190).
    """

    def __init__(
        self,
        laws: dict,
        skip,
        now,
        stage=None,
        mtp=False,
        sync=False,
        admit=ADMISSION_IN_E,
        columns=None,
        launch=(None, None),
        defer=True,
        paths=None,
        stalls=None,
        waits=(),
        queued=None,
        idle_period=None,
        ipc_sync=False,
        launch_pool=None,
        price_ipc_holds=False,
        ipc_kend=False,
        additive=False,
    ) -> None:
        if additive and stage is not None:
            raise ValueError(
                "the run file's host_additive adds a forward's host and device time "
                f"on a single stage, and this runner is pipeline stage {stage[0]} of "
                f"{stage[1]}, whose forwards wait on the other stages"
            )
        self.laws, self.skip, self.now = laws, frozenset(skip), now
        self.sync, self.additive = sync or additive, additive
        self.queued = {int(k): float(v) for k, v in (queued or {}).items()}
        self.idle_period = idle_period
        # `pp_send.EVENT_SYNC`: price a forward's interprocess-event synchronize
        # (`compass_ipc_sync`); `ipc_synced`, where the last forward made one and
        # was priced so, None where it made none.
        self.ipc_sync = bool(ipc_sync)
        self.ipc_synced = None
        # `pp_send.HOLD`: price a forward's PP IPC event-destroy holds from its
        # batch's ``compass_ipc_hold`` in place of `pp_send.EVENT_SYNC`'s launch
        # rule; `ipc_holds`, the last forward's holds ``(start, end, site)``,
        # and `ipc_hold_lists`, its lists after them; None where it priced none.
        self.ipc_hold = bool(price_ipc_holds)
        self.ipc_holds = None
        self.ipc_hold_lists = None
        self._aux_hold = -math.inf
        # `pp_send.HOLD_KEND`: `kernels_end`, the last forward's kernel-launch
        # end (its launch end before its finish_aux / send holds); None off.
        self.ipc_kend = bool(ipc_kend)
        self.kernels_end = None
        # `connector.HOST_LAUNCH_POOL`: the send-pool term, None as before;
        # `pool_tasks`, the write tasks in service the last forward's launch
        # priced, None where it priced none.
        if launch_pool is not None and not isinstance(launch_pool, dict):
            raise ValueError(
                f"the host laws' {LAUNCH_POOL} is {launch_pool!r}, not a mapping"
            )
        if launch_pool is not None and launch_pool.get("cap") is None:
            raise ValueError(
                f"{LAUNCH_POOL} prices a launch by the write tasks in service up to "
                "the run's send pool, and none was handed with it"
            )
        self.launch_pool = (
            None
            if launch_pool is None
            else launch_pool_entry(launch_pool, launch_pool["cap"])
        )
        self.pool_tasks = None
        self.admit, self.columns, self.launch = admit, columns or {}, launch
        self.paths, self.stalls = paths or {}, stalls or {}
        self.waits = frozenset(waits or ())
        if self.paths and stage is not None:
            raise ValueError(
                "the host laws state launch-path constants, and a pipeline stage "
                "posts its receive at a prepare end `pp_recv_posted` prices "
                "without its forward's path"
            )
        # A queue column (`step_labels.QUEUE_COLUMN`, fitted under
        # `HOST_QUEUE_ENV`) is no launch feature: a run's batch states it
        # (`compass_arrived`). The head prices it; a later stage, which posts
        # its receive at a prepare end `pp_recv_posted` prices without columns
        # and whose host cost on the CAL does not follow the queue, takes none.
        from compass.pricing.step.step_labels import queue_columns

        queue_stated = bool(
            queue_columns(
                {f for v in self.columns.values() for c in v.values() for f in c}
            )
        )
        if queue_stated and stage is not None and stage[0] > 0:
            kept = {
                k: {
                    s: {f: c for f, c in cols.items() if f not in queue_columns(cols)}
                    for s, cols in v.items()
                }
                for k, v in self.columns.items()
            }
            self.columns = {
                k: {s: cols for s, cols in v.items() if cols}
                for k, v in kept.items()
                if any(v.values())
            }
        named = {f for v in self.columns.values() for c in v.values() for f in c}
        # A queue column (`step_labels.QUEUE_COLUMN`, fitted under
        # `step_linear_fit.HOST_QUEUE_ENV`) is no launch feature: a run's batch
        # states it (`_group_step_seconds`, from `compass_arrived`).
        from compass.pricing.step.step_labels import SAVE_POLL_COLUMN, queue_columns

        self._queue = queue_columns(named)
        named -= set(self._queue)
        # Nor is the save column (`step_labels.SAVE_POLL_ENV`): a run's batch
        # states it (`_save_poll_q`).
        self._save_poll = SAVE_POLL_COLUMN in named
        named.discard(SAVE_POLL_COLUMN)
        # Without a queue or save column, as before them: any column predicts
        # the launch features.
        stated = self._queue or self._save_poll
        self._launch_columns = bool(named) if stated else bool(self.columns)
        if lacks := sorted(named - set(getattr(launch[0], "features", ()))):
            raise ValueError(
                f"the host laws adopt launch features {lacks}, which this model's "
                f"launch provider, {type(launch[0]).__name__}, does not declare"
            )
        # A pipeline stage posts its receive at a prepare end `pp_recv_posted`
        # prices without launch columns. A queue column is none (the head prices
        # it; a later stage was handed none above), so under one only the launch
        # features and the save column refuse a stage, as on main without one.
        refused = named | ({SAVE_POLL_COLUMN} if self._save_poll else set())
        if (refused if queue_stated else self.columns) and stage is not None:
            raise ValueError(
                "the host laws adopt launch columns, and a pipeline stage posts "
                "its receive at a prepare end `pp_recv_posted` prices without them"
            )
        self.stage = stage
        ring = 2 if stage is None else stage[1]
        self.ends = collections.deque([-math.inf] * ring, maxlen=ring)  # n-ring..n-1
        self.last = None if stage is None else stage[0] == stage[1] - 1
        self.last = True if stage is None and not defer else self.last
        self.recv = stage is not None and stage[0] > 0  # a later stage receives
        self.output_end = -math.inf  # target end of the last output forward
        self.mtp = mtp
        self.own_draft = not defer
        # `prepare_end`'s segment seconds, by what they are priced from, and
        # the laws, columns, skip and launch-path constants they were priced
        # under.
        self._kept, self._kept_for = {}, (None, None, None, None)
        # The last forward's (launch start, launch end, device start, device end).
        self.window = None

    def charge(
        self, batch: Any, device_s: float, draft_s: float, refuse: bool = True
    ) -> float:
        """The forward's exit less `now`: `release` of `device_end` and its
        `target_end`."""
        end = self.device_end(batch, device_s, draft_s, refuse)
        return self.release(end, self.target_end)

    def device_end(
        self, batch: Any, device_s: float, draft_s: float, refuse: bool = True
    ) -> float:
        """The end of the forward's device work, launch included, for `device_s`
        of target device time, starting no earlier than the batch's
        `compass_pp_release` or `compass_queued_s` after `ends[-1]`, or under
        `additive` its launch's end, then
        `draft_s` of draft, starting no earlier than the forward's exit, since
        its host queues the draft before it exits; under `sync`, whose exit
        waits for this end, no earlier than its launch's end. `target_end` is
        the target's end, and `release` follows. A batch's
        `compass_pp_host = (called, meta)` runs the host from `called` in place
        of `now`; its launch posts the receive after `PP_RECV_SEGMENT` and
        runs the rest once `meta` is in. With any
        laws and `refuse`, a forward whose kind lacks one for a segment it runs
        is refused, naming each ``<kind>.<segment>``, the state as it was, as
        is one that admits a request with `admit` None, naming ``admit``;
        without `refuse` that segment is 0. A batch whose
        ``compass_idle_period`` is set, an idle-group dummy priced at the host
        laws' `cost.IDLE_GROUP_PERIOD`, asks no law: `idle_period_end` prices
        its segments. A segment in `skip` needs none, a
        middle chunk runs no `W_post`, and only an output forward under `mtp`
        runs `MTP_SEGMENT`, and on a single stage `MTP_COPY`; a stage after the
        first runs `PP_RECV_SEGMENT`. Once any kind's law has `OUT_SEGMENT`
        every kind runs it, as `out_s`, else None."""
        kind, x = forward_shape(batch)
        dummy = getattr(batch, "compass_dummy", False) and kind == "decode"
        if dummy and DUMMY_KIND in self.laws:
            kind = DUMMY_KIND
        # An idle-group dummy's whole period (`cost.IDLE_GROUP_PERIOD`).
        period = getattr(batch, "compass_idle_period", None)
        law = self._law(kind)
        ran = HOST_SEGMENTS[: 3 if kind == "middle" else 4]
        mtp = self.mtp and kind != "middle"
        ran += (MTP_SEGMENT,) if mtp else ()
        ran += (MTP_COPY,) if mtp and self.last is None else ()
        ran += (PP_RECV_SEGMENT,) if self.recv else ()
        out = any(OUT_SEGMENT in v for v in self.laws.values())
        ran += (OUT_SEGMENT,) if out else ()
        missing = [f"{kind}.{s}" for s in ran if s not in {*law, *self.skip}]
        features = getattr(batch, "compass_launch", None) or {}
        columns = self._columns(kind)
        missing += [
            f"{kind}.{s}.{f}"
            for s in ran
            for f in columns.get(s, ())
            if f not in features
        ]
        a = getattr(batch, "compass_admitted", None)
        if self.admit is None and a and a[0] and not self.recv and "E" not in self.skip:
            missing.append("admit")
        if (
            self.admit is not None
            and len(self.admit) == ADMIT_PARK_WIDTH
            and a
            and a[0]
            and not self.recv
            and getattr(batch, "compass_parked", None) is None
        ):
            missing.append("admit.parked")
        if period is not None:
            missing = []  # its period prices every segment it runs
        if refuse and self.laws and missing:
            from compass.cost.resolver import CostRefused, Refusal

            named = ", ".join(missing)
            raise CostRefused(kind, [Refusal("host", f"no law for {named}")])
        now = self.now()
        called, meta = getattr(batch, "compass_pp_host", (now, -math.inf))
        admit_s = self.admit_s(batch)
        path = getattr(batch, "compass_path", None)
        if period is None:
            deferred = getattr(batch, "compass_status_deferred", False)
            prepared, self.segments = self.prepare_end(
                called, kind, x, admit_s, features, path, deferred
            )
            if kind in self.waits:
                # `waits`: this kind's launch starts once the forward before it
                # has left the device.
                prepared = max(prepared, self.ends[-1])
            if self.launch_pool is not None:
                start = max(prepared, meta - self.segments[PP_RECV_SEGMENT])
                self.pool_tasks = self._launch_pool(batch, kind, start)
        else:
            prepared, self.segments = self.idle_period_end(
                called, kind, period, device_s, out
            )
        self.out_s = self.segments[OUT_SEGMENT] if out else None
        launch, post = self.segments["W_launch"], self.segments["W_post"]
        host = max(prepared, meta)
        # Where output is not deferred a dummy reads no token: its exit waits
        # for no output (`_exit`).
        output = batch.produces_output() and not (dummy and self.last)
        launch_end = max(prepared, meta - self.segments[PP_RECV_SEGMENT]) + launch
        start = launch_end - launch  # the launch's start, as the window states it
        release = getattr(batch, "compass_pp_release", -math.inf)
        queued_end = self.ends[-1] + getattr(batch, "compass_queued_s", 0.0)
        # `pp_send.HOLD`: the receive's entry reap, and the opened ``ready``'s
        # add after it, hold the launch's start (its kernels queue after them).
        hold = getattr(batch, "compass_ipc_hold", None) if self.ipc_hold else None
        self.ipc_holds = self.ipc_hold_lists = None
        self._aux_hold = -math.inf
        if hold is not None:
            from compass.engines.atom.runner.pp_send import reap

            holds, rx, tx = [], hold.get("rx"), hold.get("tx")
            copy_free, retire = hold.get("copy_free", -math.inf), hold.get("retire", {})
            if rx is not None:
                # this frame's kernels not queued yet
                before = max(queued_end, copy_free)
                rx, held = reap(rx, prepared, before, holds, "rx")
                start = max(start, held)
                if retire.get("rx"):
                    rx, start = reap(rx, start, before, holds, "add_rx")
                    rx += [queued_end] * retire["rx"]
                launch_end = start + launch
                host = max(host, start)
        # `pp_send.HOLD_KEND`: the kernels are launched by here (the launch-pool
        # tail included); the holds below and EV's extension come after them.
        self.kernels_end = launch_end if (self.ipc_kend and hold is not None) else None
        # Under `additive` the device starts once the launch has ended.
        ready = launch_end if self.additive else host
        self.target_end = max(queued_end, ready, release) + device_s
        if hold is not None:
            # ``finish_aux``'s add at the kernels' end (after run_model on the
            # last stage: it holds the exit), then the send's entry reap.
            this = max(self.target_end, copy_free)
            if rx is not None and retire.get("aux"):
                rx, held = reap(rx, launch_end, this, holds, "add_aux")
                rx += [self.target_end] * retire["aux"]
                if self.last:
                    self._aux_hold = held
                else:
                    launch_end = max(launch_end, held)
            if tx is not None:
                tx, held = reap(tx, launch_end, this, holds, "tx")
                launch_end = max(launch_end, held)
            self.ipc_holds, self.ipc_hold_lists = holds, (rx, tx)
        # `pp_send.EVENT_SYNC`: a launch in which the stage makes an interprocess
        # event ends no earlier than its target's device end (ATOM's host waits
        # there for the device to run all it queued, its own forward included);
        # one that makes it after its launch leaves no earlier than it (`_exit`).
        # Under `pp_send.HOLD` the holds above price it instead.
        self.ipc_synced = (
            getattr(batch, "compass_ipc_sync", None) if self.ipc_sync else None
        )
        if self.ipc_synced == "launch" and not self.ipc_hold:
            launch_end = max(launch_end, self.target_end)
        self._held = now, launch_end, output, post
        if not draft_s:
            end = max(self.target_end, launch_end)
        else:
            queued = launch_end if self.sync else self._exit(self.target_end)
            end = max(self.target_end, queued) + draft_s
        # Its launch, over which the host enqueues its work, and its device's
        # run: what a stage serving its KV writes queues their gathers behind
        # (`kv.transfer.DeviceQueue`).
        self.window = (start, launch_end, self.target_end - device_s, end)
        return end

    def least_send_s(self, refused_end: bool = False) -> float:
        """The least seconds from a forward's call on this pipeline stage to
        the stamp of its pipeline send, ``pp_data`` or the last stage's
        ``tokens``, and on a stage past the head from the arrival of the
        ``pp_data`` input it takes: the least over its forwards' kinds of the
        terms below, each at its least over a forward that sends
        (`SENDING_SHAPE`), from its laws alone; 0 where that has no least or
        falls below 0.

        `device_end` starts the host at the call (a later stage's
        ``compass_pp_host``, taken as `pp_send.StageSends.receive` starts,
        else `now`) and starts its launch no sooner than ``E``, the head's
        admissions (`admit_s`), ``W_pre`` and `MTP_SEGMENT` past it
        (`prepare_end` adds the last whatever `mtp` says); the launch ends
        ``W_launch`` later, the `launch_pool` constant for a kind it states
        (`_launch_pool`, whose task terms are not negative). On a stage past
        the head the launch also starts no sooner than its input's metadata
        arrival less `PP_RECV_SEGMENT`, and that arrival is no sooner than
        the input's own (`pp_send.recv_done`: each gloo part arrives a
        carrier latency or a rendezvous past the send, and the channel's
        lookahead is the least latency), so its launch ends ``W_launch``
        less ``W_recv`` past its input. Every wait, hold and synchronize on
        the way only delays that end. A stage before the last returns at it
        (`release` less ``W_post``, `PipelineFrames._pp_send`) and then sends
        (`pp_send.StageSends`), its ``W_post`` charged after the send; the
        last returns ``W_post`` past it (`_exit`) and reports after its
        return (`PPEngineCoreProc._downstream_busy_loop`). `clock.charge`
        also moves the clock by `OUT_SEGMENT` before the call returns: it
        counts where it may be negative, never as a gain, as ATOM runs that
        loop after the send.

        A coefficient below 0 on tokens or seqs drives its segment, and the
        sum its kind takes it in, below any bound: the bound is then 0. Every
        kind of `FORWARD_KINDS`, and `DUMMY_KIND` where the laws state it,
        bounds it: a forward of a kind whose law lacks a segment it runs is
        refused and charged 0 there (`_group_step_seconds`), unless the
        refusal ends the run: with `refused_end` (``on_refusal`` ``abort``,
        `compass_abort`) such a forward never replies, so never sends, and
        its kind bounds nothing. With an `idle_period`, whose idle-group
        dummy launches at once (`idle_period_end`), 0. Never below 0: a send
        is stamped at or past its call, as `LPRuntime.advance_to` moves no
        clock back. Refused off a pipeline stage, which sends down none."""
        if self.stage is None:
            raise ValueError(
                "a forward on one stage sends down no pipeline, and this "
                "recurrence charges no pipeline stage"
            )
        if self.idle_period is not None:
            return 0.0
        out = any(OUT_SEGMENT in v for v in self.laws.values())
        kinds = FORWARD_KINDS + ((DUMMY_KIND,) if DUMMY_KIND in self.laws else ())
        least = math.inf
        for kind in kinds:
            law, columns = self._law(kind), self._columns(kind)
            ran = HOST_SEGMENTS[: 3 if kind == "middle" else 4]
            ran += (PP_RECV_SEGMENT,) if self.recv else ()
            ran += (OUT_SEGMENT,) if out else ()
            if (
                refused_end
                and self.laws
                and any(s not in {*law, *self.skip} for s in ran)
            ):
                continue  # `device_end` refuses it, and the refusal ends the run
            terms = {s: self._least_term(law, columns, s) for s in SEGMENTS}
            pool = self.launch_pool
            if pool and kind in pool["W_launch"] and "W_launch" not in self.skip:
                terms["W_launch"] = (np.array([pool["W_launch"][kind], 0.0, 0.0]), 0.0)
            launch = terms["W_launch"]
            before = [terms[s] for s in ("E", "W_pre", MTP_SEGMENT)] + [launch]
            chains = [
                (
                    sum(c for c, _ in before),
                    sum(k for _, k in before) + self._least_admit(),
                )
            ]
            if self.recv:  # past the input: ``W_recv`` taken at its most
                recv = terms[PP_RECV_SEGMENT][0]
                most = -math.inf if columns.get(PP_RECV_SEGMENT) else 0.0
                chains.append((launch[0] - recv, launch[1] + most))
            post = terms["W_post"] if self.last else (np.zeros(3), 0.0)
            tails = [post]
            if out:
                loop = terms[OUT_SEGMENT]
                tails.append((post[0] + loop[0], post[1] + loop[1]))
            for c, k in chains:
                for tail_c, tail_k in tails:
                    least = min(least, _least_linear(c + tail_c) + k + tail_k)
        return 0.0 if least == math.inf else max(0.0, least)

    def _least_term(self, law: dict, columns: dict, s: str) -> tuple:
        """Segment `s`'s coefficients on ``(1, tokens, seqs)`` in `law`, 0
        where it states none, and the least its `columns` add
        (`_least_columns`); both 0 where `s` is skipped, and a malformed
        law's coefficients have no least."""
        if s in self.skip:
            return np.zeros(3), 0.0
        coefficients = np.asarray(law.get(s, (0.0, 0.0, 0.0)), dtype=float)
        if coefficients.shape != (len(SENDING_SHAPE),):
            return np.zeros(3), -math.inf
        return coefficients, _least_columns(columns.get(s, {}), self._queue)

    def _least_admit(self) -> float:
        """The least `admit_s` adds to a forward's ``E``: 0 on a stage that
        receives its input, with ``E`` skipped or with no `admit`; else 0 for a
        forward that admits none, and for one that admits, the first
        coefficient, its other features, tokens and parked tokens, at least 0
        and without bound (`step_labels.admit_x`, `admit_park_x`)."""
        if self.recv or not self.admit or "E" in self.skip:
            return 0.0
        first, *rest = self.admit
        return -math.inf if any(c < 0 for c in rest) else min(0.0, float(first))

    def _launch_pool(self, batch: Any, kind: str, start: float) -> int | None:
        """`connector.HOST_LAUNCH_POOL`: set `segments`' `W_launch` to the
        send-pool term's constant for `kind` plus ``c1_s x w + c2_s x w^2``,
        ``w`` the batch's ``compass_pd_tasks`` in service at `start`, its
        launch's start, at most the pool's ``cap``, and return ``w``; None, and
        the law's, for a kind the term states no constant for."""
        term = self.launch_pool
        if kind not in term["W_launch"]:
            return None
        w = tasks_at(getattr(batch, "compass_pd_tasks", None) or (), start, term["cap"])
        price = term["W_launch"][kind] + term["c1_s"] * w + term["c2_s"] * w * w
        if "W_launch" not in self.skip:
            self.segments["W_launch"] = price
        return w

    def _law(self, kind: str) -> dict:
        """`kind`'s laws by segment, `DUMMY_KIND`'s over `decode`'s."""
        if kind == DUMMY_KIND:
            return {**self.laws.get("decode", {}), **self.laws.get(kind, {})}
        return self.laws.get(kind, {})

    def _columns(self, kind: str) -> dict:
        """`kind`'s columns by segment, as `_law` takes its laws."""
        if kind == DUMMY_KIND:
            return {**self.columns.get("decode", {}), **self.columns.get(kind, {})}
        return self.columns.get(kind, {})

    def _paths(self, kind: str) -> dict:
        """`kind`'s launch-path constants by segment, as `_law` takes its laws."""
        if kind == DUMMY_KIND:
            return {**self.paths.get("decode", {}), **self.paths.get(kind, {})}
        return self.paths.get(kind, {})

    def prices_save_poll(self) -> bool:
        """Whether a law prices `step_labels.SAVE_POLL_COLUMN` (`_save_poll_q`)."""
        return self._save_poll

    def queue_columns(self) -> dict[str, int]:
        """The queue columns (`step_labels.queue_columns`) any law names, each to
        its saturation; none on laws fitted without the queue."""
        return self._queue

    def predicted(self, view: Any) -> dict:
        """A step's launch features by `launch`'s provider, from its
        `BatchView` `view`; none where no law adopts a launch column."""
        provider, graphs = self.launch
        return provider.predict(view, graphs) if self._launch_columns else {}

    def path(self, view: Any) -> str | None:
        """A step's launch path (`pricing.step.launch.path`) from its `BatchView`
        `view` and the features `launch`'s provider predicts for it, which a
        batch's `compass_path` holds; None where the laws state neither
        `paths` nor `stalls`."""
        from compass.pricing.step.launch import path

        if not self.paths and not self.stalls:
            return None
        provider, graphs = self.launch
        features = provider.predict(view, graphs) if graphs is not None else {}
        return path(view, features)

    def admit_s(self, batch: Any) -> float:
        """What `batch`'s admissions add to its `E`; with four `admit`
        coefficients, its group's parks too (`compass_parked`, 0 where unset,
        which `device_end` refuses on a forward that admits)."""
        from compass.pricing.step.step_labels import admit_park_x, admit_x

        a = getattr(batch, "compass_admitted", None)
        if not (self.admit and a) or self.recv:
            return 0.0
        if len(self.admit) == ADMIT_PARK_WIDTH:
            x = admit_park_x(a, getattr(batch, "compass_parked", None) or 0)
            return float(np.dot(self.admit, x))
        return float(np.dot(self.admit, admit_x(a)))

    def prices_parks(self) -> bool:
        """Whether `admit` prices the group's parks (four coefficients)."""
        return self.admit is not None and len(self.admit) == ADMIT_PARK_WIDTH

    def prepare_end(
        self,
        called: float,
        kind: str,
        x: tuple,
        admit_s: float = 0.0,
        features=None,
        path=None,
        deferred=False,
    ) -> tuple[float, dict]:
        """A forward's prepare end, with `MTP_SEGMENT`, and each segment's seconds,
        `PP_RECV_SEGMENT`'s too; under `mtp` an output forward's launch waits
        for the previous output forward's MTP status, unless `deferred`, one
        whose status ATOM takes after its launch (`status_deferred`). `admit_s` joins `E`, and each column a segment
        adopts prices `features`' value of its feature, 0 where absent. A
        segment whose `paths` state a constant for the forward's launch `path`
        takes it in place of its law's own constant, ``law[0]``, which prices
        every other path. The seconds are those an earlier forward of the
        same kind, `x`, `admit_s`, `features` and `path` got, kept for `KEPT`
        of them while `laws`, `columns`, `skip` and `paths` stay the same
        objects: one assigned anew, as a record's grading assigns an idle
        forward's measured `E`, starts them again, and none is changed in
        place. The dict is shared, so no caller changes it."""
        laws, columns, skip, paths = self._kept_for
        if (
            laws is not self.laws
            or columns is not self.columns
            or skip is not self.skip
            or paths is not self.paths
        ):
            self._kept.clear()
            self._kept_for = self.laws, self.columns, self.skip, self.paths
        features = features or {}
        key = (kind, x, admit_s, tuple(features.items()), path)
        seg = self._kept.get(key)
        if seg is None:
            law, columns = self._law(kind), self._columns(kind)
            paths = self._paths(kind)

            def constant(s: str) -> float:
                own = paths.get(s, {}).get(path)
                return 0.0 if own is None or s not in law else own - law[s][0]

            seg = {
                s: (
                    float(np.dot(law.get(s, (0, 0, 0)), x))
                    + constant(s) * x[0]
                    + admit_s * (s == "E")
                    + sum(
                        c * features.get(f, 0.0) for f, c in columns.get(s, {}).items()
                    )
                )
                * (s not in self.skip)
                for s in SEGMENTS
            }
            if len(self._kept) >= KEPT:
                self._kept.clear()
            self._kept[key] = seg
        start = max(called + seg["E"], self.ends[0])
        waits = _prefill_waits()
        if waits and kind == "middle":
            # ATOM's middle chunk, past its staging gate, waits for the
            # previous forward's device work; its W_pre labels hold only the
            # host part after that (step_labels.take_prefill_wait)
            start = max(start, self.ends[-1])
        host = start + seg["W_pre"]
        # output_end stays -inf on a PP stage
        if self.mtp and kind != "middle" and not deferred:
            host = max(host, self.output_end + seg[MTP_COPY])
            if waits and kind == "prefill":
                # an MTP output prefill, past its MTP status wait, waits for
                # it too; its W_inputs labels hold only the host part after that
                host = max(host, self.ends[-1])
        return host + seg[MTP_SEGMENT], seg

    def idle_period_end(
        self, called: float, kind: str, period: float, device_s: float, out: bool
    ) -> tuple[float, dict]:
        """An idle-group dummy's prepare end and segments at the host laws'
        `cost.IDLE_GROUP_PERIOD`: its `period` is `device_s` of device time,
        launched at once, then `period` less that of engine loop, its
        `OUT_SEGMENT` where `out` (the laws run one), else its ``W_post``; every
        other segment 0. Raises on a `period` shorter than `device_s`."""
        if period < device_s:
            raise ValueError(
                f"an idle-group dummy's period, {period:g} s, is shorter than its "
                f"device time, {device_s:g} s"
            )
        seg = dict.fromkeys(SEGMENTS, 0.0)
        seg[OUT_SEGMENT if out else "W_post"] = period - device_s
        host = max(called, self.ends[0])
        if self.mtp and kind != "middle":
            host = max(host, self.output_end)
        return host, seg

    def release(self, end: float, target_end: float) -> float:
        """The exit less `now` of the forward `device_end` priced, its device
        work ending at `end` and its target's at `target_end`, no earlier than
        it said."""
        now, _, output, _ = self._held
        self.ends.append(end)
        exit_ = self._exit(target_end, end)
        if output and self.last is None and not self.sync:
            self.output_end = target_end
        return exit_ - now

    def _exit(self, target_end: float, end: float = -math.inf) -> float:
        """The exit of the forward `device_end` priced, its device work ending
        at `end` and its target's at `target_end`: `W_post` after its launch
        and the wait that follows it, an output forward's for the previous
        output forward's target on a single stage that defers or its own on the last or one that does not, or
        under `sync` for `end`; with `own_draft`, one waiting for its own target leaves no earlier than `end`.
        """
        _, launch_end, output, post = self._held
        released = launch_end
        if self.ipc_synced == "exit" and not self.ipc_hold:
            released = max(released, target_end)
        # `pp_send.HOLD`: the last stage's finish_aux add, after run_model
        if self.ipc_hold:
            released = max(released, self._aux_hold)
        if self.sync:
            released = max(launch_end, end)
        elif output and self.last is None:
            released = max(launch_end, self.output_end)
        elif output and self.last:
            released = max(launch_end, target_end)
            if self.own_draft:  # its own draft ids, read once its draft ends
                return max(released + post, end)
        return released + post


def least_pipeline_sends(
    run: dict, refused_end: bool | None = None
) -> tuple[float, ...]:
    """Each prefill pipeline stage's least send (D3.9's ``pipeline_lead``):
    for stage ``k`` of the run file `run`'s prefill pipeline
    (`topology._pp`), the least seconds from a forward's call on it, and on
    a stage past the head from the arrival of the input it takes, to its
    pipeline send's stamp, as the `HostDeviceRecurrence` its runner builds
    states it (`HostDeviceRecurrence.least_send_s`), read from the run file
    alone so every process reads the same.

    A stage's host laws are its part of a host entry fitted for this
    pipeline, one whose key's engine states its ``pipeline_parallel_size``
    (every entry where none does), as `run.stage_host` reads it: the entry's
    part under ``stages``, else the entry as it is; the least over such
    entries. It holds whether ``COMPASS_HOST_LAUNCH_POOL`` is on or off,
    which no run file states: the lesser of the bound under the laws' own
    ``W_launch`` and, where the part states `LAUNCH_POOL`, the bound under
    its constants (the switch refuses a part stating none, or a malformed
    one, `run.host_launch_pool`). A part's `cost.IDLE_GROUP_PERIOD` counts
    only above one DP rank, where an idle group can step (`cost.idle_group`).
    A run file whose ``on_refusal`` is ``abort`` ends at a forward its host
    laws refuse, before it sends; so does any run with `refused_end`, which
    ``pipeline_lead`` gives, its sender refusing a refused forward's send
    that beats the bound (`LPRuntime.stamp_send`, D3.9 decision 15). 0 for every stage at one stage, under a
    ``replay``, which runs no host laws, or with none, and for a stage whose
    part its runner would refuse."""
    from compass.engines.atom.topology import _pp

    pp = _pp(run, "P")
    host = run.get("host") or []
    entries = [e for e in (host if isinstance(host, list) else [host]) if e]
    ours = [
        e
        for e in entries
        if ((e.get("key") or {}).get("engine") or {}).get("pipeline_parallel_size")
        == pp
    ]
    entries = ours or entries
    if pp < 2 or "replay" in run or not entries:
        return (0.0,) * pp
    return tuple(
        min(_least_entry_send(run, e, k, pp, refused_end) for e in entries)
        for k in range(pp)
    )


def _least_entry_send(
    run: dict, entry: dict, k: int, pp: int, refused_end: bool | None = None
) -> float:
    """`least_pipeline_sends` of stage `k` of `pp` under the host entry
    `entry` of the run file `run`."""
    from compass.cost.cost import IDLE_GROUP_PERIOD
    from compass.engines.atom.topology import _dp
    from compass.pricing.step.launch import PATHS
    from compass.pricing.step.stage_parts import host_part

    try:
        part = (
            host_part(entry, pp, k, "run file's host laws")
            if "stages" in entry
            else entry
        )
    except ValueError:
        return 0.0  # its runner refuses it (`run.stage_host`)
    pools = [None]
    if (pool := part.get(LAUNCH_POOL)) is not None:
        try:
            pools.append(launch_pool_entry(pool, 1))  # its least reads no cap
        except ValueError:
            pass  # the switch on refuses it: only its laws' launch runs
    least = math.inf
    for launch_pool in pools:
        try:
            host = HostDeviceRecurrence(
                part.get("laws", {}),
                part.get("skip", ()),
                lambda: 0.0,
                (k, pp),
                admit=part.get("admit", ADMISSION_IN_E),
                columns=part.get("columns"),
                paths=part.get(PATHS),
                idle_period=part.get(IDLE_GROUP_PERIOD) if _dp(run, "P") > 1 else None,
                launch_pool=launch_pool,
            )
        except ValueError:
            return 0.0  # its runner refuses it
        ends = run.get("on_refusal") == "abort" if refused_end is None else refused_end
        least = min(least, host.least_send_s(ends))
    return least


def _prefill_waits() -> bool:
    """`step_labels.prefill_waits`, imported where it is read."""
    from compass.pricing.step.step_labels import prefill_waits

    return prefill_waits()
