# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

"""The model-runner methods that keep construction off the device.

These are the memory-owning methods of ATOM's `ModelRunner`: the ones that read
a checkpoint, warm the model, size the KV pool, allocate it, capture graphs, and
run a step. They live here rather than beside the subclass because this module
imports nothing from the engine at module scope, and so can be executed on a
machine with no driver.

Two of them run during construction (`_build_and_load_model`, `_maybe_warmup`)
and decline to do their work. The rest run afterwards, over the worker's RPC
channel; `allocate_kv_cache` does the arithmetic and none of the allocation,
`capture_cudagraph` captures nothing and says so in the shape its caller
unpacks, `forward` reports what a step produced without running one, and
`get_num_blocks` runs ATOM's own budget arithmetic against readings taken off a
machine spec instead of off a card.

That last one replaces no arithmetic, and the two methods beside it are the
reason it does not have to. `ModelRunner.get_num_blocks` touches the device in
exactly two calls -- `_read_device_memory` and `_estimate_cudagraph_overhead`
-- and both are override points, so replacing them leaves every line of the
budget formula, the clamp and `plan_pools` to run unchanged. A second copy of
that formula would drift from it with no test failing; a substituted reading
cannot.

Order matters when mixing this in: `NonAllocatingRunner` must precede
`ModelRunner` in the bases so these definitions win. The class deliberately
defines no `__init__`. The base class runs the whole of its own `__init__`
before a subclass body would get control, so anything these methods read has to
come from `self.config`, which the base sets first.

## The reply contract, and why it is not a matter of taste

A worker runs `AsyncIOProc.busy_loop`, which takes a name off a shared-memory
ring, resolves it with `getattr(runner, name, None)`, calls it, and forwards the
result **only when it is not None** (`atom/model_engine/async_proc.py`). The
caller's side is `AsyncIOProcManager.call_func`, whose `wait_out=True` form
blocks on `self.outputs_queue.get()` with no timeout. Three consequences, none
of which a single-process test can show:

* **A name the runner does not have is skipped, not raised.** `getattr` returns
  None, the loop moves on, the worker stays healthy, and a caller that asked for
  the reply waits for the life of the process. Absence is the quietest failure
  on this surface, which is why `RPC_SURFACE` below names every dispatched
  method rather than leaving it to whatever the class happens to inherit.
* **A method that is present and answers None parks its caller in exactly the
  same way.** This is one line below the skip, not a separate mechanism: in
  `busy_loop`, **both** of the loop's `put_nowait` calls -- the primary output
  queue and the KV queue -- are inside `if out is not None:`, just after the
  `getattr` skip. So from the caller's side an answer of None and a method that
  was never defined are one event: nothing is queued, nothing logs, and no
  timeout ends either wait.
  Naming only absence is worse than saying nothing, because it sends whoever
  is debugging the hang to check whether the method is there, find that it is,
  and stop. The shapes here are therefore checked against what the call site
  unpacks, not against what reads well -- returning None is the case a
  plausible stub falls into by accident, which is why every name on the
  surface is either replaced here or left to a base implementation that is
  known to end in a value.
* **Raising is the loud option, and it is louder in the worker than in the
  parent.** An exception leaves `busy_loop`, kills the worker, and the
  manager's process monitor turns that into a `SystemExit` on the output queue,
  which `call_func` re-raises in the caller. What crosses the boundary is the
  type and nothing else: the parent gets a bare `SystemExit()` with empty args,
  no message and no `__cause__`, so a refusal's name and its reason exist only
  on the worker's stderr. `SystemExit()` also carries `code=None`, and the
  `get_num_blocks` call in `EngineCore.__init__`
  (`atom/model_engine/engine_core.py`) sits in a `try/finally` with no
  `except`, so letting it propagate ends the parent process with status 0 -- a
  clean shutdown to any supervisor reading exit codes. So a refusal reaches the
  caller and a silence
  never does, but "reaches" means the fact of it and not the reason for it: a
  successor that wants its refusal diagnosable in the engine's own log has to
  put it there itself, on the worker side, before it raises. `forward` does:
  it writes what it raises to the file `compass_raised_file` names, which the
  engine reads into its ``ended:`` reason when the `SystemExit` reaches it.

The worker control commands are refused the third way: by a reply. A raise
would end the engine for a command a client sent while serving, and a None
would park it, so `RefusedControlCommands` answers each with its reason,
`command:<method>`, and logs it. `busy_loop` forwards the reason, and
`EngineUtilityHandler` sends it back to the client as the `UTILITY_RESPONSE`
result for every command but `discard_failed_weight_sync`, whose handler
answers `True` once no rank failed; the runner also keeps every reason it
answered for the run summary's refusals.

`RPC_SURFACE` records, for each dispatched name, whether its caller waits for
the reply. The names themselves are not a list anyone typed: they are the ones
`engine_core`, `pp_engine_core` and `engine_utility` broadcast that a
`ModelRunner` answers, and the tests derive that intersection from ATOM's own
source and compare it with this table.
"""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import importlib
import json
import logging
import math
import os
import pickle
import sys
from functools import partial, wraps
from pathlib import Path
from types import FunctionType, SimpleNamespace
from typing import Any

import numpy as np
import torch
from torch.overrides import TorchFunctionMode
from torch.utils._device import _device_constructors

from compass.cost.base import CostBackend, Granularity
from compass.cost.memory import EAGER_SOURCE, DeviceReadings, SizedKVPool
from compass.cost.memory.readings import PAGE_BOUND
from compass.engines.atom.runner import shm_collectives
from compass.engines.atom.runner.step_output import (
    DeferredTokenStream,
    filler_token_ids,
)

logger = logging.getLogger(__name__)

# Every name broadcast to a worker whose runner is a `ModelRunner`, and whether
# the caller blocks on the reply. True means a None return, or a missing method,
# parks that caller; False means a reply is not read and lands on the output
# queue for whoever asks next. A call site is named beside each one -- but what
# a site fixes varies, and the difference matters: where the comment says the
# caller unpacks, subscripts or reads the reply, the site fixes the shape; where
# it says the reply is forwarded or dropped, the site fixes only that something
# non-None and picklable has to arrive, and any richer shape is a convention
# inherited from the base implementation rather than a requirement.
#
# Scope: a runner reached through `EngineCore`. Nothing else in the tree says
# so, and it is load-bearing. Other dispatched names are absent from this
# table because `ModelRunner` does not define them -- some belong to
# `RapidServeModelRunner`, the rest to the rollout extension. The rollout names
# do reach this runner: `AsyncLLMEngine.__init__` (`atom/rollout/async_engine.py`)
# installs its own runner with `kwargs.setdefault`, so a caller that names this
# one gets it, and `RefusedControlCommands` answers each with a refusal.
# The RapidServe names are answered by `RapidServeRpcs`, not by this
# table: `enable_rapidserve` picks `PrefillEngineCore` / `DecodeEngineCore`
# (`LLMEngine.__init__`), those classes broadcast all of them with
# `wait_out=True` without consulting `runner_qualname`, so a simulated
# RapidServe run names the runner that adds them, and `Config` raises
# `ValueError` for `enable_rapidserve=True` with any runner not in
# `RAPIDSERVE_RUNNERS`, this one included.
#
# Call sites below are in `atom/model_engine/`.
RPC_SURFACE: dict[str, bool] = {
    # Replaced here, in this module.
    "get_num_blocks": True,  # EngineCore.__init__ reads four keys off a dict
    "allocate_kv_cache": True,  # EngineCore.__init__ asserts the reply
    "capture_cudagraph": True,  # EngineCore.__init__ unpacks three values
    "forward": True,  # Scheduler.postprocess reads its attributes
    # flush_owed_output hands the reply to Scheduler.postprocess (upstream PR 4289).
    "flush_deferred_output": True,
    "warmup_kv_cache": True,  # EngineCore.__init__ waits, on an eager deployment
    # Answered by ATOM's own, which needs neither weights nor a device for them.
    "dummy_execution": True,  # DPEngineCoreProc._execute_dummy_batch returns it
    "exit": False,  # EngineCore.exit, the last call of the process's life
    "freeze_gc_heap": True,  # EngineCore._freeze_after_startup catches a raise, not a None
    "process_kvconnector_output": False,  # EngineCore does not wait
    "async_proc_aggregation": True,  # EngineCore polls it; a simulated run waits for it
    # PPEngineCoreProc waits; ATOM's own answers at once, as a simulated runner
    # holds no real send and the stage loop has already waited for its own.
    "flush_pp_send": True,
    # PPEngineCoreProc's last stage over IPC waits for both. ATOM's own: the
    # first sets a flag; the second is asked only for an output a forward
    # deferred, and this runner's forward (replaced here) defers none.
    "set_pp_async_out": True,
    "pp_collect_output": True,
    "poll_forward_metrics": False,  # EngineUtilityHandler does not wait
    # EngineCore.__init__ hands the reply to its Scheduler; ATOM's own reads the
    # prefill token graphs recorded, which this runner states without recording
    # (`state_prefill_buckets`).
    "prefill_token_graphs": True,
    # ATOM's own, its sweep forwards priced as running no attention
    # (`PricedDynamicChunking`).
    "profile_dynamic_chunking": True,  # EngineCore.__init__ reads the reply
    # ATOM's own, fitted to the prefills `_time_target` prices.
    "take_dynamic_chunking_fit": True,  # EngineCore reads the reply
    # EngineCore._release_request_resources does not wait.
    "release_requests": False,
    "release_constraints": False,  # EngineCore does not wait
    # Refused by `RefusedControlCommands`: ATOM's own starts a real profiler.
    "start_profiler": True,  # EngineUtilityHandler forwards the reply unread
    "stop_profiler": True,  # EngineUtilityHandler forwards the reply unread
}


def switch_on(name: str) -> bool:
    """`compass.core.switches.switch_on`, imported at the call, as this package
    imports the compass modules outside it: importing a runner module reads no
    more of `atom` than `test_runner_non_allocating` allows."""
    from compass.core.switches import switch_on as read

    return read(name)


def unanswered_rpc_names(runner: Any) -> tuple[str, ...]:
    """The dispatched names `getattr` would answer with None for this runner.

    Drawn from the whole surface, which does not fail one way, so this return
    carries no one story about its names. `RPC_SURFACE[name]` records whether
    any caller reads the reply, and this function's only caller in the package
    partitions the result on exactly that before reporting it: a waited name
    parks its caller on an unbounded queue read for the life of the process,
    while a name no caller reads, such as `exit`, parks no one when it is a
    hole.

    Checked where the class is composed instead of being discovered by a
    deployment, because the worker raises on none of them.
    """
    return tuple(name for name in RPC_SURFACE if getattr(runner, name, None) is None)


class RunnerRefusal(RuntimeError):
    """Raised where this runner has no answer and will not invent one."""


def _says_why(forward):
    """`forward`, writing what it raises to the file `compass_raised_file`
    names, when set, before it raises: past the worker boundary the engine
    gets a bare `SystemExit`, and reads the reason there."""

    @wraps(forward)
    def said(self, batch):
        try:
            return forward(self, batch)
        except BaseException as e:
            if path := getattr(self, "compass_raised_file", None):
                with contextlib.suppress(OSError):  # raise `e`, not a failed write
                    path.write_text(f"rank {self.rank} raised {e!r}")
            raise

    return said


def install_device_readings(runner: Any, readings: DeviceReadings) -> None:
    """Give a runner the readings its KV budget will be computed from.

    Set on the instance rather than taken in an `__init__`, because the base
    class runs the whole of its own before a subclass body would get control.
    It is a function rather than a method so that every method on
    `NonAllocatingRunner` is a replacement for one of ATOM's, which is a
    property the tests check rather than a preference.

    Reading a machine spec off a flag or a config field, and building the
    readings from it, is the configuration surface's job and is not wired yet.
    Until it is, whoever has the spec installs the readings here, and
    `get_num_blocks` refuses by name in the meantime rather than sizing a pool
    from nothing.
    """
    if not isinstance(readings, DeviceReadings):
        raise RunnerRefusal(
            "the KV budget is sized from the five substituted readings, and "
            f"{type(readings).__name__} is not them; install what "
            "`compass.cost.memory.device_readings` returned for this width"
        )
    runner.compass_readings = readings


def _installed_readings(runner: Any) -> DeviceReadings:
    """The installed readings, or a refusal that says what would supply them."""
    readings = getattr(runner, "compass_readings", None)
    if readings is None:
        raise RunnerRefusal(
            "no device readings are installed on this runner, so there is "
            "nothing for ATOM's KV budget arithmetic to run against; call "
            "`install_device_readings` with what "
            "`compass.cost.memory.device_readings` produced from a machine "
            "spec before the engine asks this worker for a block count."
        )
    return readings


def install_cost_backend(runner: Any, backend: CostBackend) -> None:
    """Give a runner the cost backend its steps are priced by.

    Set on the instance the way `install_device_readings` sets the readings,
    and for the same reason. Choosing a backend from a flag or a config field
    is the configuration surface's job and is not wired yet.
    """
    if not isinstance(backend, CostBackend):
        raise RunnerRefusal(
            "a step is priced by a `CostBackend`, and "
            f"{type(backend).__name__} is not one"
        )
    runner.compass_backend = backend


def _price_pool(runner: Any, blocks: int) -> None:
    """Have `runner`'s steps priced as ATOM runs them on a KV pool of `blocks`."""
    if pooled := getattr(runner, "compass_pooled", None):
        pooled(blocks)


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
#: The wall seconds an op-graph run's `compass_lazy` sums: its lookups, and its
#: backend's `price` calls, the lookups among them.
WALLS = ("lookup_wall_seconds", "price_wall_seconds")
#: Every segment a law may price.
SEGMENTS = (*HOST_SEGMENTS, MTP_SEGMENT, MTP_COPY, PP_RECV_SEGMENT, OUT_SEGMENT)
FORWARD_KINDS = ("decode", "prefill", "middle")
#: The host-law kind of a DP rank's dummy forward at a step its group prefills
#: (`step_linear_fit._fit_dummy`), which a batch's `compass_dummy` marks.
DUMMY_KIND = "dummy"
#: The kinds a host entry's laws and columns may name.
HOST_LAW_KINDS = (*FORWARD_KINDS, DUMMY_KIND)
#: `admit` for a host entry fitted before admissions were priced apart, whose
#: `E` laws hold them: they cost nothing on top.
ADMISSION_IN_E = (0.0, 0.0, 0.0)
#: How many results of earlier forwards a cache here keeps, by the inputs they
#: came from, before it empties and starts again.
KEPT = 1024
#: The width of an `admit` that prices the DP group's parked offload-tier
#: loads beside the admissions (`step_linear_fit.ADMIT_PARK_FEATURES`).
ADMIT_PARK_WIDTH = 4
#: The format of a simulated run's `dp<r>.cost.jsonl`, its first line.
COST_TABLE_VERSION = 1
#: ``COMPASS_COST_WINDOW=1``: each cost line also states its forward's
#: ``window``, `HostDeviceRecurrence.window` as the forward left it: its launch
#: start and end and its device run's start and end, on the engine's clock,
#: where the runner has a host recurrence. A diagnostic: it changes no price,
#: and unset every line is as before.
COST_WINDOW_ENV = "COMPASS_COST_WINDOW"
#: ``COMPASS_EXPOSE_LANGUAGE_MODEL=1`` (opt-in; unset or 0, nothing changes):
#: the stand-in model of a pipeline stage, or of a tree with a mono decode
#: (``_mono``, MiniMax-M3's), answers `UnbuiltModel.language_model` with the
#: tree's language model. ATOM's readers that walk a model's
#: ``language_model`` then reach the tree's: `verify_head.argmax_lm_head` its LM
#: head, so a verify step takes the argmax verify head where the loaded model's
#: would, and the drafter's target resolution (`atom.spec_decode.drafter`) its
#: base model. Unset, the stand-in has no such attribute and they fall back.
EXPOSE_LANGUAGE_MODEL = "COMPASS_EXPOSE_LANGUAGE_MODEL"


def exposes_language_model(pp_size: int, tree: Any) -> bool:
    """Whether the stand-in over `tree` answers `language_model`
    (`EXPOSE_LANGUAGE_MODEL`): a pipeline stage's, or a mono tree's."""
    inner = getattr(tree, "language_model", tree)
    return switch_on(EXPOSE_LANGUAGE_MODEL) and (pp_size > 1 or hasattr(inner, "_mono"))


#: Host-entry fields that earlier MiniMax-M3.1 fits wrote beside `LAUNCH_POOL`
#: (#3720) and that a run file may still carry: this tree
#: prices neither, and reads neither past accepting it.
RETIRED_HOST_TERMS = ("launch_pd", "launch_pa")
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
    if any(not isinstance(v, (int, float)) or isinstance(v, bool) or v < 0 for v in seconds):
        raise ValueError(
            f"the host laws' {LAUNCH_POOL} states c1_s {c1!r}, c2_s {c2!r} and "
            f"W_launch {base!r}; each is seconds, not negative"
        )
    out = {"W_launch": {k: float(v) for k, v in base.items()}, "c1_s": float(c1), "c2_s": float(c2)}
    if cap is not None:
        if not isinstance(cap, int) or isinstance(cap, bool) or cap < 1:
            raise ValueError(f"the send pool caps the tasks at {cap!r}, not a positive whole number")
        out["cap"] = cap
    return out


def tasks_at(spans, t: float, cap: int) -> int:
    """The tasks of `spans`, each ``(start, end, tasks)``, in service at `t`
    (``start <= t < end``), at most `cap`."""
    return min(sum(int(n) for s, e, n in spans if s <= t < e), int(cap))


def launch_known(batch: Any) -> tuple[tuple, tuple[int, int]]:
    """`contention.LAUNCH_RUN`: what the engine knew of a launch at its forward's
    call, `batch`'s ``compass_launch_run`` (`connector.launch_called`): the write
    starts that may pause it and the writes contending and calls on the wire
    then; none for a forward outside the run."""
    return getattr(batch, "compass_launch_run", None) or ((), (0, 0))


def forward_shape(batch: Any) -> tuple[str, tuple]:
    """A forward's kind in `FORWARD_KINDS` and its law features ``(1, tokens, seqs)``."""
    kind = "decode" if batch.total_seqs_num_prefill == 0 else "prefill"
    kind = kind if batch.produces_output() else "middle"
    return kind, (1, batch.total_tokens_num, batch.total_seqs_num)


def status_deferred(builder: Any, batch: Any, mode: Any) -> bool:
    """Whether ATOM takes `batch`'s MTP status after its launch, as
    `ModelRunner.prepare_model` sets `spec_status_deferred` from the step's
    `ForwardMode` `mode`: a prefill with no decode rows, or a step whose
    attention metadata `builder` advances from the previous verdict on the
    device (`consumes_device_verdict`), asked first, as ATOM asks it every
    step."""
    consumes = builder.consumes_device_verdict(batch, mode.max_seqlen_q)
    return (mode.is_prefill and not batch.is_mixed) or consumes


def admitted(batch: Any, seen: set, tokens_per_entry: int) -> tuple[int, int, int]:
    """``(requests, uncached, cached)`` of the requests `batch` admits: those
    a prefill row schedules for the first time, not in `seen`, which takes
    every request the batch holds. The scheduler allocated each one's whole
    prompt there, so its prompt is its block table's entries times
    `tokens_per_entry`, and its prefix-cache hit is the tokens its row starts
    from."""
    if len(batch.block_tables) != len(batch.req_ids):
        raise RunnerRefusal(
            f"a batch of {len(batch.req_ids)} requests holds "
            f"{len(batch.block_tables)} block tables, so a request's prompt "
            "cannot be read off its own"
        )
    n = uncached = cached = 0
    for i, (r, table) in enumerate(zip(batch.req_ids, batch.block_tables)):
        if r not in seen and i < batch.total_seqs_num_prefill:
            hit = int(batch.num_cached_tokens[i])
            n, uncached = n + 1, uncached + len(table) * tokens_per_entry - hit
            cached += hit
        seen.add(r)
    return n, uncached, cached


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

    rest = None  # COMPASS_HOST_REST unset: no law of the host's work outside a launch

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
        launch_run=None,
        rest=None,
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
            raise ValueError(f"the host laws' {LAUNCH_POOL} is {launch_pool!r}, not a mapping")
        if launch_pool is not None and launch_pool.get("cap") is None:
            raise ValueError(
                f"{LAUNCH_POOL} prices a launch by the write tasks in service up to "
                "the run's send pool, and none was handed with it"
            )
        self.launch_pool = (
            None if launch_pool is None else launch_pool_entry(launch_pool, launch_pool["cap"])
        )
        self.pool_tasks = None
        # `contention.LAUNCH_RUN`: the law that prices the launch in the send-pool
        # term's place, None as before; `launched`, of the last launch it priced
        # its lone work (`ask`, None for one it does not price), its seconds as
        # it ran while `compass_relaunch` prices the forward again (`ran`), its
        # number and its factor, which that second price leaves as they are, and
        # beside `ran` the host's work after it (`rest`, `host_rest.HOST_REST`).
        if launch_run is not None and launch_pool is None:
            raise ValueError(
                f"the contention law prices the launch {LAUNCH_POOL} prices, and none "
                "was handed with it"
            )
        self.launch_run = launch_run
        self.launched = SimpleNamespace(
            ask=None, ran=None, no=0, z=1.0, rest=(0.0, 0.0)
        )
        # `host_rest.HOST_REST`: the law of the host's work outside that launch, in
        # the place of the laws' `E`, `W_pre` and `W_post` and of `admit`, None as
        # before; `rest_more`, what the last forward's enter took past its `enter`.
        if rest is not None and self.skip:
            raise ValueError(
                "COMPASS_HOST_REST prices all of a stage's host work, and the host "
                f"entry's skip leaves out {', '.join(sorted(self.skip))}: unset one"
            )
        self.rest, self.rest_more = rest, {}
        admit = admit if rest is None else ADMISSION_IN_E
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
            queue_columns({f for v in self.columns.values() for c in v.values() for f in c})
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
        admit_s = self.admit_s(batch) if self.rest is None else self._more_s(batch)
        path = getattr(batch, "compass_path", None)
        if period is None:
            deferred = getattr(batch, "compass_status_deferred", False)
            prepared, self.segments = self.prepare_end(
                called, kind, x, admit_s, features, path, deferred
            )
            if self.launch_run is not None:
                prepared = self._prepared_beside(batch, prepared)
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
        if self.rest is not None:
            # `release` adds it: the device's times below are those of a host that
            # does nothing after its launch.
            after, post = sum(self.launched.rest), 0.0
            self.segments = {**self.segments, "W_post": after}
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
                before = max(queued_end, copy_free)  # this frame's kernels not queued yet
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
        self.ipc_synced = getattr(batch, "compass_ipc_sync", None) if self.ipc_sync else None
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

    def _launch_pool(self, batch: Any, kind: str, start: float) -> int | None:
        """`connector.HOST_LAUNCH_POOL`: set `segments`' `W_launch` to the
        send-pool term's constant for `kind` plus ``c1_s x w + c2_s x w^2``,
        ``w`` the batch's ``compass_pd_tasks`` in service at `start`, its
        launch's start, at most the pool's ``cap``, and return ``w``; None, and
        the law's, for a kind the term states no constant for."""
        if self.launch_run is not None:
            return self._launch_run(batch, kind, start)
        term = self.launch_pool
        if kind not in term["W_launch"]:
            return None
        w = tasks_at(getattr(batch, "compass_pd_tasks", None) or (), start, term["cap"])
        price = term["W_launch"][kind] + term["c1_s"] * w + term["c2_s"] * w * w
        if "W_launch" not in self.skip:
            self.segments["W_launch"] = price
        return w

    def _launch_run(self, batch: Any, kind: str, start: float) -> int | None:
        """`contention.LAUNCH_RUN`, in the send-pool term's place: `segments`'
        `W_launch` is the law's for a launch from `start` as the forward's call
        knows it, or, as `compass_relaunch` prices the forward again, the launch
        as it ran. A launch in `skip` stays 0, and there is none to run."""
        law, launched = self.launch_run, self.launched
        launched.ask = None if "W_launch" in self.skip else law.base.get(kind)
        if kind not in law.base:
            return None
        if launched.ask is not None:
            launch = launched.ran
            if launch is None:
                starts, state = launch_known(batch)
                launched.no += 1
                launched.z = law.factor(launched.no)
                launch = law.called(start, launched.ask, state, starts, launched.z)
            self.segments = {**self.segments, "W_launch": launch}
        spans = getattr(batch, "compass_pd_tasks", None) or ()
        return tasks_at(spans, start, self.launch_pool["cap"])

    def _prepared_beside(self, batch: Any, prepared: float) -> float:
        """`contention.LAUNCH_RUN`: the prepare end with `W_pre` beside the writes
        that contend at the forward's call."""
        _, (m, _) = launch_known(batch)
        work = self.segments["W_pre"]
        end = self.launch_run.prepared(prepared, work, m)
        self.segments = {**self.segments, "W_pre": work + end - prepared}
        return end

    def _more_s(self, batch: Any) -> float:
        """`host_rest.HOST_REST`: the seconds `batch`'s forward takes to its enter past
        the law's `enter`, their pieces kept in `rest_more`."""
        _, (m, _) = launch_known(batch)
        work = getattr(batch, "compass_rest", None)
        queue = getattr(batch, "compass_queue", None)
        admits = getattr(batch, "compass_admitted", None)
        self.rest_more = self.rest.more(work, m, self.launch_run, queue, admits)
        more_s = 0.0
        for piece_s in self.rest_more.values():  # `sum` rounds by Python's version
            more_s += piece_s
        return more_s

    def rest_line(self, batch: Any, charge_s: float) -> dict:
        """`host_rest.HOST_REST`: what `batch`'s cost line says of its `charge_s`,
        which its ``host_rest``, `W_pre`, `W_inputs` and `W_launch` sum to: the
        pieces of its `E`; the work after the launch (``post``) and after the device
        (``after_wait``), its `W_post`; what it ``waited`` for, the device work `pp`
        forwards back, its input's metadata, a hold or its own device; and,
        negative, what of all this ran ``before_call``, as a later stage's host
        works while it takes its input. On the head ``closed_s`` is what the
        completions taken since the frame before it took, before the call too and
        in no frame's charge."""
        rest, seg, now = self.rest, self.segments, self.now()
        base = "loop" if rest.head is None else "frame"
        post, after_wait = self.launched.rest
        early = now - getattr(batch, "compass_pp_host", (now, None))[0]
        work = sum(seg[s] for s in (*HOST_SEGMENTS, MTP_SEGMENT))
        said = {
            base: rest.enter,
            **self.rest_more,
            "post": post,
            "after_wait": after_wait,
            "waited": charge_s + early - work,
            "before_call": -early,
        }
        closed = {} if rest.head is None else {"closed_s": batch.compass_rest.closed}
        return {"host_rest": said, **closed}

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

    def prices_head(self) -> bool:
        """Whether `host_rest.HOST_REST`'s law prices a head's enter, by the engine's
        queue and by what the forward admits."""
        return self.rest is not None and self.rest.head is not None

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
            if self.rest is not None:  # COMPASS_HOST_REST
                pre = self.rest.pre[kind != "middle"]
                seg |= {"E": self.rest.enter + admit_s, "W_pre": pre}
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
        now, launch_end, output, _ = self._held
        self.ends.append(end)
        exit_ = self._exit(target_end, end)
        if self.rest is not None:
            post, after_wait = self.launched.rest
            exit_ = max(exit_, max(launch_end, self._aux_hold) + post) + after_wait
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
        if self.ipc_hold:  # `pp_send.HOLD`: the last stage's finish_aux add, after run_model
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


def _prefill_waits() -> bool:
    """`step_labels.prefill_waits`, imported where it is read."""
    from compass.pricing.step.step_labels import prefill_waits

    return prefill_waits()


def schedulable_bound(config: Any) -> int:
    """The widest decode batch the scheduler can produce: ATOM's capture bound,
    each sequence charged one token plus its drafts.
    `max_schedulable_decode_bs` holds it; importing that would pull the engine,
    and its kernels, into a driver-free process."""
    spec = getattr(config, "speculative_config", None)
    q = 1 + (spec.num_speculative_tokens if spec else 0)
    return min(config.max_num_seqs, config.max_num_batched_tokens // q)


def schedulable_ladder(config: Any) -> list[int]:
    """The capture sizes the scheduler can produce (`schedulable_bound`),
    ascending."""
    bound = schedulable_bound(config)
    return sorted(s for s in config.capture_sizes if s <= bound)


def replay_ladder(runner: Any) -> tuple[np.ndarray, bool]:
    """The `capture_sizes_np` and `tbo_decode_graphs` `capture_cudagraph`
    leaves a runner that captures graphs to dispatch its steps by: the
    `schedulable_ladder`, refused when empty, as ATOM's capture asserts, and
    the TBO decode graphs as the base's capture sets them."""
    config = runner.config
    ladder = schedulable_ladder(config)
    if not ladder:
        bound = min(config.max_num_seqs, config.max_num_batched_tokens)
        raise RunnerRefusal(
            f"no cudagraph capture size in {config.capture_sizes} is "
            f"schedulable at bound {bound}; ATOM's capture refuses to "
            "start this deployment, so there is no ladder to price"
        )
    tbo = config.enable_tbo_decode and not runner._tr_hybrid_active()
    return np.asarray(ladder, dtype=np.int32), tbo


def state_prefill_buckets(runner: Any) -> tuple[int, ...]:
    """State, recording none, the prefill token-graph buckets ATOM's capture
    records (`ModelRunner._record_prefill_graphs`): `ATOM_TOKEN_GRAPH_SIZES`
    up to `warmup_max_tokens`, when the attention builder
    `supports_token_graph` and the runner is no disaggregated decode instance.
    One `TokenGraph`, held on the runner, counts each among its prefill
    recordings, so `TokenGraph.captured_sizes("prefill")` answers them, as
    after a real capture: ATOM's `prefill_token_graphs` then has the scheduler
    give a DP rank with no prefill of its own the group's dummy prefill, and
    `ForwardMode.decide` pads a prefill step to its group's bucket. Returns
    the buckets."""
    builder = runner.attn_metadata_builder
    if not builder.supports_token_graph or runner.config.disagg_is_decode:
        return ()
    from atom.utils import envs
    from atom.utils.region_graph import TokenGraph

    limit = runner.warmup_max_tokens()
    graph = TokenGraph()
    for n in envs.ATOM_TOKEN_GRAPH_SIZES:
        if 0 < n <= limit:
            # A recording's key is its tensor arguments' shapes, rows first.
            graph._captured[("prefill", ((n,),))] = {"prefill"}
    TokenGraph._sizes.clear()
    vars(runner)["_prefill_token_graph"] = graph
    return TokenGraph.captured_sizes("prefill")


def _installed_backend(runner: Any) -> CostBackend:
    """The installed backend, or a refusal that says what would supply it.

    A step with no backend would take no time, which reads as a valid run.
    """
    backend = getattr(runner, "compass_backend", None)
    if backend is None:
        raise RunnerRefusal(
            "no cost backend is installed on this runner, so there is nothing "
            "to price a step with; call `install_cost_backend` before the "
            "engine's first step."
        )
    return backend


class HostStream:
    """Stands in for a device stream on a runner that starts on the host.

    It has no methods, so code that tries to use it as a stream fails on the
    attribute it asked for instead of queueing work on a device.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass


class HostEvent:
    """Stands in for a device event on a host start: nothing to order or wait on."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def record(self, stream: Any = None) -> None:
        pass

    def synchronize(self) -> None:
        pass


class PredictedEvent:
    """A timing event of ATOM's `GPUForwardMetrics` or `DynamicChunkingWorker`
    on a runner that runs no forward, in place of the `torch.cuda.Event` each
    makes: it records the runner's `_timed_s`, the predicted target seconds of
    the steps `_time_target` has timed, and is complete once recorded."""

    def __init__(self, runner: Any) -> None:
        self.runner, self.s = runner, 0.0

    def record(self, stream: Any = None) -> None:
        self.s = self.runner._timed_s

    def query(self) -> bool:
        return True

    def synchronize(self) -> None:
        pass

    def elapsed_time(self, end: PredictedEvent) -> float:
        return (end.s - self.s) * 1000  # milliseconds, as a device event's


def _device_memory(read: Any, runner: Any, answer: Any) -> Any:
    """`read`, a `torch.cuda` memory reading, answering about `runner.device`
    with `answer` of the runner's installed readings, and about any other
    device as before."""

    @wraps(read)
    def reading(device: Any = None) -> Any:
        if device is None or torch.device(device) != runner.device:
            return read(device)
        return answer(_installed_readings(runner))

    return reading


def _resident(readings: DeviceReadings, config: Any) -> int:
    """What a start holds once its target has loaded: the weights, buffers and
    load residue of `peak_torch`, the allocation `compass measure memory` reads
    after the load. Its `persistent` is read at the KV budget, after the
    attention builder that asks this has allocated, so none of it is counted.

    Under `--index-cache-dtype fp4`, where DeepSeek-V4.1 sizes its packed score
    workspace by the PAGEs left after this, it adds `readings.page_bound`, what
    a real start holds there above its load, and is refused without it; on the
    fp8 plane the answer sizes nothing."""
    fp4 = getattr(config, "index_cache_dtype", None) == "fp4"
    if fp4 and readings.page_bound is None:
        raise RunnerRefusal(
            "under --index-cache-dtype fp4 DeepSeek-V4.1 bounds its score "
            "workspace by the PAGEs `memory_allocated` leaves, and a simulated "
            "start reads only the weights, buffers and load residue there; a "
            "real start also holds the drafter, the forward buffers and the "
            "attention builder's own, and the run's memory readings state no "
            f"{PAGE_BOUND}; take them again with compass measure memory, or pass "
            "--index-cache-dtype fp8, whose workspace does not read it."
        )
    return readings.loaded + (readings.page_bound.nbytes if fp4 else 0)


def _mqa_logits_config_on_host(runner: Any, config: Any) -> None:
    """Under an FP4 indexer layout whose attention builder sizes its block table
    from aiter's `mqa_logits_mxfp4_config` on the runner's device (DeepSeek-V4's
    `fp4-gfx950-opus` and `fp4-gfx1250-natural`), that function, asked about the
    runner's device, answers as on the run's simulated device, and about any
    other device as before; without a run file nothing is answered.

    On a device aiter picks a kernel instance off its arch's registry, whose
    residency it asks HIP for, and the instance sets the table width the
    builder reads: the logits width in whole KV tiles, counted in table entries
    of `page_size * pages_per_block` rows. Every instance's tile is aiter's
    `_TILE` on gfx950 and gfx1250, and the builder's 64-row page is one tile an
    entry, so the width needs no device. The answer holds it beside the
    config's other public fields, the arch of the run's machine spec and the
    bounds asked; the instance and its schedule are a launch's, and no launch
    runs on the host. A request the builder does not make (other heads or
    pages, an arch aiter has no rule for, a bound aiter refuses) is refused by
    name, as a device's aiter would refuse it or pick another instance."""
    from atom.model_ops.attentions.pool_layout.v4_pool_fields import (
        FP4_GFX950_OPUS,
        FP4_GFX1250_NATURAL,
    )

    layout = getattr(config, "index_cache_layout", None)
    if layout not in (FP4_GFX950_OPUS, FP4_GFX1250_NATURAL):
        return
    if (arch := _build_arch()) is None:
        return
    mqa = importlib.import_module("aiter.ops.opus.pa_mqa_logits_mxfp4")
    real, tile = mqa.mqa_logits_mxfp4_config, mqa._TILE
    built = {"heads": 64, "page_size": tile, "pages_per_block": 1}

    @wraps(real)
    def answered(device: Any, **bounds: Any) -> Any:
        if torch.device(device) != runner.device:
            return real(device, **bounds)
        bounds = {"pages_per_block": 1} | bounds
        sizes = [bounds[k] for k in ("max_rows", "max_seqs", "max_qlen", "max_seq_len")]
        if (
            arch not in mqa._RULES
            or {k: bounds[k] for k in built} != built
            or min(sizes) < 1
            or bounds["max_seq_len"] >= mqa._MAX_SEQ_LEN
        ):
            raise RunnerRefusal(
                "on the host aiter's mqa_logits_mxfp4_config answers DeepSeek-V4's "
                f"attention builder alone: {built}, on an arch aiter has a rule "
                f"for ({', '.join(mqa._RULES)}), each bound 1 or more and "
                f"max_seq_len under {mqa._MAX_SEQ_LEN}; asked {bounds} on {arch}"
            )
        width = -(-bounds["max_seq_len"] // tile)  # one tile an entry
        return SimpleNamespace(arch=arch, **bounds, block_table_width=width)

    mqa.mqa_logits_mxfp4_config = answered


#: The device vendor ATOM builds for; on another's device the run file states
#: `BUILD_ARCH`, the arch ATOM builds its model at.
BUILT_FOR = "amd"
BUILD_ARCH = "build_arch"


def _build_arch() -> str | None:
    """`build_arch` of this process's run file; None without one."""
    from compass.engines.atom import run

    spec = run.spec()
    return None if spec is None else build_arch(spec)


def build_arch(spec: dict) -> str:
    """The arch ATOM builds the model of the run file `spec` at: its simulated
    device's arch, its machine spec's, or on a device of a vendor other than
    `BUILT_FOR` the run file's `BUILD_ARCH`."""
    from compass.cost.spec.machine import MachineSpec

    machine = MachineSpec.from_mapping(spec["machine"])
    vendor = machine.value("device.vendor")
    stated = spec.get(BUILD_ARCH)
    if vendor == BUILT_FOR:
        if stated is not None:
            raise RunnerRefusal(
                f"the run file states {BUILD_ARCH} {stated!r} on a {vendor} "
                "device, whose own arch ATOM builds at; drop it"
            )
        return machine.value("device.arch")
    if not isinstance(stated, str) or not stated:
        raise RunnerRefusal(
            f"the run's device is {vendor}'s, which ATOM does not build for: "
            f"the run file states {BUILD_ARCH}, the {BUILT_FOR} arch ATOM builds "
            f"its model at (as gfx942); it states {stated!r}"
        )
    return stated


@contextlib.contextmanager
def simulated_arch():
    """aiter's arch probes answer the arch ATOM builds the run's model at.

    A model picks layouts by arch as it builds: on a gfx94 host the MXFP4
    experts would take a Triton layout an MI355X start does not, and refuse on
    the meta device. Each probe bound by name in a loaded module is swapped,
    the probes' own module among them, so a module imported inside the block
    binds the swapped one. On the way out every module holding the swapped one
    gets its own probe back, and one imported inside the block the probes'
    module's: a test process
    builds many runners and runs other tests on the host's arch after.
    `torch.cuda` answers for that arch's declared device too, as V4.1's attention
    asks it for a GPU and its properties to pick its kernels, on a host with none
    or with another. Without a run file nothing is swapped, nor without aiter
    loaded, and an arch no datasheet declares leaves `torch.cuda` as it is.
    """
    arch = _build_arch()
    # each swapped module's own probe, and the probe module's, by name
    own, real = {}, {}
    chip_info = "aiter.jit.utils.chip_info"
    cuda = torch.cuda.is_available, torch.cuda.get_device_properties

    def simulated():
        return arch

    if arch is not None:
        for name, module in list(sys.modules.items()):
            for n in ("get_gfx", "get_gfx_runtime"):
                probe = getattr(module, "__dict__", {}).get(n)
                if getattr(probe, "__module__", None) == chip_info:
                    own[(id(module), n)] = probe
                    if name == chip_info or n not in real:
                        real[n] = probe
                    setattr(module, n, simulated)
    try:
        if real:
            from compass.engines.atom.capture import driverless

            if arch in driverless._declared():
                props = driverless._props(arch)
                torch.cuda.is_available = lambda: True
                torch.cuda.get_device_properties = lambda device=None: props
        yield
    finally:
        torch.cuda.is_available, torch.cuda.get_device_properties = cuda
        for module in list(sys.modules.values()):
            for n, probe in real.items():
                if getattr(module, "__dict__", {}).get(n) is simulated:
                    setattr(module, n, own.get((id(module), n), probe))


def start_on_host(runner: Any, rank: int, config: Any) -> None:
    """Start a runner on the host: no device set, its groups on gloo.

    Replaces ATOM's `_setup_device_and_distributed`, which
    `ModelRunner.__init__` calls before it builds any buffer, so every buffer
    the rest of `__init__` builds on `runner.device` lands on the host. Four
    touches there do not follow the device: `torch.cuda.Stream` refuses `cpu`,
    `torch.cuda.Event` records on a device, `CpuGpuBuffer` pins its host
    half, a driver allocation, and `torch.cuda.mem_get_info` and
    `memory_allocated` refuse `cpu`; asked about the runner's device, those two
    answer from its installed readings (`_device_memory`). All are replaced for
    the life of the worker process, which hosts this runner and nothing else.

    The groups are the ones ATOM's own call builds -- TP, DCP, PCP, PP, DP and
    EP over `rank` of the engine's TP x PCP workers, each pipeline stage's
    after the stages before it -- on gloo and with an empty custom group
    configuration, under which aiter builds no device communicator for any
    group. A simulated TP width is refused: it starts fewer workers than the
    TP group `apply_simulated_tp` then reports on a device group. In a simulated
    run the DP group then runs its small collectives over shared memory when
    its ranks share a host (`shm_collectives`), and DeepSeek-V4's attention
    builder, under an FP4 indexer whose block table it sizes by aiter's config
    on the runner's device, gets the config's answer for the simulated device
    (`_mqa_logits_config_on_host`).
    """
    pc = config.parallel_config
    if config.tp_world_size != config.tensor_parallel_size:
        raise RunnerRefusal(
            f"-tp {config.tensor_parallel_size} starts {config.tp_world_size} "
            "workers under --fake-eplb, and a runner on the host builds its TP "
            "group from the ranks that start."
        )
    from aiter.dist.parallel_state import (
        init_distributed_environment,
        initialize_model_parallel,
    )
    from aiter.dist.utils import get_distributed_init_method

    from atom.utils import CpuGpuBuffer

    pinned = CpuGpuBuffer.__init__

    def unpinned(buffer: Any, *size: Any, pin_memory: bool = True, **kw: Any):
        pinned(buffer, *size, pin_memory=False, **kw)

    CpuGpuBuffer.__init__ = unpinned
    torch.cuda.Stream = HostStream
    torch.cuda.Event = HostEvent
    runner.device = torch.device("cpu")
    _one_blas_thread()
    torch.cuda.mem_get_info = _device_memory(
        torch.cuda.mem_get_info, runner, lambda r: (r.free.total, r.total.total)
    )
    torch.cuda.memory_allocated = _device_memory(
        torch.cuda.memory_allocated, runner, lambda r: _resident(r, config)
    )
    _mqa_logits_config_on_host(runner, config)
    os.environ["MASTER_ADDR"] = config.master_addr
    os.environ["MASTER_PORT"] = str(config.port)
    method = get_distributed_init_method(
        pc.data_parallel_master_ip, pc.data_parallel_base_port
    )
    tp, pcp = config.tensor_parallel_size, config.prefill_context_parallel_size
    pp = config.pipeline_parallel_size
    # This worker's rank among its DP rank's stages, as ATOM numbers it.
    rank += (pc.pipeline_parallel_rank if pp > 1 else 0) * tp * pcp
    if pc._managed_distributed_store and not torch.distributed.is_initialized():
        # The engine core manager already listens on the base port; join its
        # store as a client, as ModelRunner does, and aiter reuses the group.
        store = torch.distributed.TCPStore(
            pc.data_parallel_master_ip, pc.data_parallel_base_port, is_master=False
        )
        torch.distributed.init_process_group(
            backend="gloo",
            store=store,
            rank=pc.data_parallel_rank * pp * tp * pcp + rank,
            world_size=pc.data_parallel_size * pp * tp * pcp,
        )
    init_distributed_environment(
        world_size=pp * tp * pcp,
        rank=rank,
        distributed_init_method=method,
        backend="gloo",
        local_rank=0,
        data_parallel_size=pc.data_parallel_size,
        data_parallel_rank=pc.data_parallel_rank,
    )
    initialize_model_parallel(
        tp,
        pp,
        decode_context_model_parallel_size=config.decode_context_parallel_size,
        data_parallel_size=pc.data_parallel_size,
        prefill_context_model_parallel_size=pcp,
        custom_group_config={},
    )
    from compass.engines.atom import run

    if pc.data_parallel_size > 1 and run.spec() is not None:
        from aiter.dist.parallel_state import get_dp_group

        shm_collectives.install()
        shm_collectives.attach(get_dp_group().cpu_group)


def _one_blas_thread() -> None:
    """Run numpy's BLAS on this worker's own thread.

    A priced step checks its features against each law's hull
    (`compass.cost.hull.Hull.contains`), a matrix-vector product as wide as the
    hull's facets, which OpenBLAS splits over its pool, one thread a core of
    the cpuset; its workers then spin between calls. Under DP attention every
    rank's worker holds a pool: on a 16-core lane four workers' pools compete
    with the simulated processes for its cores, and the critical path queued
    behind them, its run-queue wait 1.3 to 2.2 times its CPU time
    (jgong5/ATOM#5151). One thread computes each product whole, as each pool
    thread computes its rows. The environment, which a law's key reads, is
    unchanged: the limit is set through the library, here, in this process."""
    from threadpoolctl import threadpool_limits

    threadpool_limits(limits=1, user_api="blas")


def _config_field(runner: Any, name: str) -> Any:
    """A config field read with no default; a missing one is refused by name."""
    try:
        return getattr(runner.config, name)
    except AttributeError:
        raise RunnerRefusal(
            f"ATOM's config has no field {name!r}; this runner reads it with "
            "no default, so a config that lacks it is refused by name rather "
            "than read as if the field were unset."
        ) from None


class FactoriesOnMeta(TorchFunctionMode):
    """Puts what a factory function makes on the meta device, a named device too.

    `torch.device("meta")` fills in only a device the call leaves out, so a
    module that names one -- ATOM's attention puts its KV scale on this rank's
    GPU -- would still allocate there and bring up a device context. The
    functions are the ones `torch.device` itself redirects, `torch.zeros` and
    `torch.tensor` among them; a `*_like` or `Tensor.new_*` call keeps the
    device it names. A meta tensor's `Tensor.to` the GPU stays on meta, as a
    factory naming the GPU does: ATOM's MLA attention copies its KV scale
    there that way. A copy to the host still fails, since it needs the data.
    """

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func in _device_constructors():
            kwargs["device"] = "meta"
        elif func is torch.Tensor.to and args[0].is_meta:
            args = (args[0], *("meta" if _gpu(a) else a for a in args[1:]))
            if _gpu(kwargs.get("device")):
                kwargs["device"] = "meta"
        return func(*args, **kwargs)


def _gpu(arg: Any) -> bool:
    """Whether an argument of `Tensor.to` names a GPU: a device index, or a
    device or its name of the GPU's type."""
    if type(arg) is int:
        return True
    return isinstance(arg, (str, torch.device)) and torch.device(arg).type == "cuda"


@contextlib.contextmanager
def gathers_by_shape():
    """A process group's gather of a meta tensor answers with its shape.

    A hook that re-quantizes a sharded weight first gathers it whole across
    its group: online quantization does, to a per-token target on a
    row-parallel layer (`LinearBase.online_quantize_weight`). A meta shard has
    no bytes to send, and the collective refuses it. Here it gets a meta
    tensor of the gathered shape, its size along the gathered dim times the
    group's width, and no collective runs; a gather of real bytes runs as
    before.
    """
    from aiter.dist.parallel_state import GroupCoordinator

    gather = GroupCoordinator.all_gather

    def by_shape(group, input_, use_custom=False, dim=-1):
        if not input_.is_meta:
            return gather(group, input_, use_custom, dim)
        shape = list(input_.shape)
        shape[dim] *= group.world_size
        return input_.new_empty(shape)

    GroupCoordinator.all_gather = by_shape
    try:
        yield
    finally:
        GroupCoordinator.all_gather = gather


_IS_CUDA = torch.Tensor.is_cuda.__get__


class _MetaOnDevice(TorchFunctionMode):
    """A meta tensor says it is on the GPU, as the tensor it stands for is."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func == _IS_CUDA and args[0].is_meta:
            return True
        return func(*args, **(kwargs or {}))


@contextlib.contextmanager
def mhc_packed_on_meta():
    """DeepSeek-V4.1's mHC pack packs a meta weight as it packs one on the GPU.

    A V4.1 block keeps each mHC projection packed in a buffer after load
    (`pack_mhc_fn`), but only for a weight on a gfx950 GPU, and a meta weight
    is on none. Inside the pack a meta tensor says it is on the GPU and a meta
    device's properties name the arch aiter's probe answers (the simulated
    device's under `simulated_arch`), so ATOM's and aiter's code leave the
    meta tensor a real start keeps, or nothing where that device keeps none.
    Without the pack's module loaded nothing is swapped.
    """
    name = "pack_mhc_fn"
    pack = getattr(
        sys.modules.get("atom.model_ops.deepseek_v41.mhc_pre_delayed"), name, None
    )
    if pack is None:
        yield
        return
    properties = torch.cuda.get_device_properties

    def on_device(device=None):
        if device is None or torch.device(device).type != "meta":
            return properties(device)
        from aiter.jit.utils.chip_info import get_gfx

        return SimpleNamespace(gcnArchName=get_gfx())

    @wraps(pack)
    def packed(fn):
        if not fn.is_meta:
            return pack(fn)
        torch.cuda.get_device_properties = on_device
        try:
            with _MetaOnDevice():
                return pack(fn)
        finally:
            torch.cuda.get_device_properties = properties

    loaded = list(sys.modules.values())
    bound = [m for m in loaded if getattr(m, "__dict__", {}).get(name) is pack]
    for m in bound:
        setattr(m, name, packed)
    try:
        yield
    finally:
        for m in bound:
            setattr(m, name, pack)


@contextlib.contextmanager
def shared_mxfp8_fused_on_meta():
    """An MXFP8 shared expert staged on meta is fused into its MXFP4 slot as on
    the GPU: in place, so the weights left are the slots the build made.

    Under ATOM_FUSE_MXFP8_SHARED_INTO_MXFP4 a MoE of MiniMax-M3.1's Quark MXFP4
    export stages its shared expert's MXFP8 tensors as they load, and after the
    load `SharedExpertStaging.fuse` re-quantizes them into the expert's MXFP4
    slot, which the MoE built with its routed experts, and frees the staging. A
    meta build loads nothing, so the fuse finds no tensor staged and refuses.
    Here a staging on meta is freed as the fuse frees it, and the slot keeps
    the shape and dtype the fuse writes into; a staging of real bytes fuses as
    before. Without the staging's module loaded nothing is swapped.
    """
    staging = getattr(
        sys.modules.get("atom.model_ops.fused_moe.shared_expert_staging"),
        "SharedExpertStaging",
        None,
    )
    if staging is None:
        yield
        return
    fuse = staging.fuse

    @wraps(fuse)
    def fused(self, layer):
        staged = self.staged or {}
        if not staged or not all(t.is_meta for t in staged.values()):
            return fuse(self, layer)
        self.staged = None

    staging.fuse = fused
    try:
        yield
    finally:
        staging.fuse = fuse


def process_weights_after_loading(tree: torch.nn.Module) -> None:
    """Run on a meta tree the post-load hooks `load_model` runs after a load.

    The same walk, parent first: each module's own hook, then its quant
    method's. The hooks re-lay weights (an MXFP4 MoE pads its expert scales),
    so the storages they leave are the ones a real start holds; a gather
    across a process group answers with its shape (`gathers_by_shape`),
    V4.1's mHC pack packs as on the GPU (`mhc_packed_on_meta`), and an MXFP8
    shared expert fuses into its MXFP4 slot in place
    (`shared_mxfp8_fused_on_meta`). A hook that checks its module's load first
    finds the whole checkpoint loaded (`loaded_whole`). The loader's
    `init_prepare_finalize` is not run: it sets up an MoE's dispatch and holds
    no weight. A hook that fails on the meta device refuses the start by name.
    """
    if not isinstance(tree, torch.nn.Module):
        return
    loaded_whole(tree)
    with (
        gathers_by_shape(),
        mhc_packed_on_meta(),
        shared_mxfp8_fused_on_meta(),
        ple_tables_loaded_on_meta(),
    ):
        _run_post_load_hooks(tree)


#: Qwen3.8's PLE layer, whose n-gram table ATOM places at build time.
PLE = "atom.model_ops.qwen4_exp.ple_layer"


@contextlib.contextmanager
def ple_table_placed_on_device():
    """Qwen3.8's PLE n-gram table is placed where a start on the simulated
    device places it.

    ATOM page-locks the table in host memory and reads it over UVA when
    `_host_table_available` says so: a ROCm build whose factories make tensors
    on the GPU, `ATOM_ENGRAM_UVA`, a validated arch, no plugin mode and no
    dummy load. On a meta build the factories make meta tensors, so the check
    would build the HBM table instead, the ~51 GB of FP8 a TP1 rank of
    Qwen3.8-Flash-Next holds on the host on a gfx950 start, and the KV pool
    would come out that much smaller. Here the check's own code runs with its
    device probe answering the simulated device: `torch.version.hip` set and
    `torch.empty(0)` on the GPU; its arch probe already answers the simulated
    arch (`simulated_arch`), and the other conditions read ATOM's own. Without
    the PLE module loaded nothing is swapped.
    """
    ple = sys.modules.get(PLE)
    check = getattr(ple, "_host_table_available", None)
    if check is None:
        yield
        return
    on_device = SimpleNamespace(device=torch.device("cuda"))
    probe = SimpleNamespace(
        version=SimpleNamespace(hip=torch.version.hip or "simulated"),
        empty=lambda *a, **k: on_device,
    )

    @wraps(check)
    def placed():
        # The check's globals as they are now, the arch probe swapped among
        # them, with its torch answering the simulated device.
        return FunctionType(check.__code__, {**check.__globals__, "torch": probe})()

    ple._host_table_available = placed
    try:
        yield
    finally:
        ple._host_table_available = check


@contextlib.contextmanager
def ple_tables_loaded_on_meta():
    """Qwen3.8's PLE n-gram tables run no post-load hook on the meta device.

    An FP8 table's hook checks that the checkpoint's one global scale is
    finite and positive (`Tensor.item()`), and a host table's then takes the
    addresses of its page-locked shards into `shard_bases`. A meta tree loads
    no checkpoint and stands for a start that loaded all of it
    (`loaded_whole`): the scale is the checkpoint's and every shard is held, a
    host table's rows in host memory, on no device. So on a meta table both
    hooks are skipped; on any other they run as ATOM's. Without the PLE module
    loaded nothing is swapped.
    """
    ple = sys.modules.get(PLE)
    names = ("_Qwen4ExpFP8Embedding", "_Qwen4ExpHostEmbedding")
    classes = [getattr(ple, n, None) for n in names] if ple is not None else []
    hooks = {
        cls: vars(cls)["process_weights_after_loading"]
        for cls in classes
        if cls is not None and "process_weights_after_loading" in vars(cls)
    }

    def skipped_on_meta(hook):
        @wraps(hook)
        def run(self):
            if self.weight.is_meta:
                return None
            return hook(self)

        return run

    for cls, hook in hooks.items():
        cls.process_weights_after_loading = skipped_on_meta(hook)
    try:
        yield
    finally:
        for cls, hook in hooks.items():
            cls.process_weights_after_loading = hook


#: Each module class whose loader records the checkpoint slices it took, and
#: whose post-load hook refuses a load missing one: by its module and name, the
#: attribute it records them in, and every slice a whole load takes.
SLICE_RECORDS = (
    # The fused q_a, kv_a, indexer wk and weights_proj projection of an MLA
    # layer with a V3.2-style indexer (Kimi-K3.1's DSA layers).
    (
        "atom.models.deepseek_v2",
        "FusedIndexerProjection",
        "_checkpoint_shards",
        {0, 1, 2, 3},
    ),
    # The fused KDA input projection of GLM-5.3-Flash's linear-attention
    # layers: its q, k and v shards come from the checkpoint, its g shard is
    # folded after load from the low-rank output gate.
    (
        "atom.models.glm5_next",
        "Glm5NextKDAAttention",
        "_loaded_input_shards",
        {0, 1, 2},
    ),
)


def loaded_whole(tree: torch.nn.Module) -> None:
    """Record on each module of `tree` that `SLICE_RECORDS` names every slice a
    whole checkpoint load gives it: a simulated start loads no checkpoint and
    stands for a start that loaded all of it. A class whose module is not
    loaded is in no tree."""
    for module_name, name, field, whole in SLICE_RECORDS:
        cls = getattr(sys.modules.get(module_name), name, None)
        if cls is None:
            continue
        for module in tree.modules():
            if isinstance(module, cls):
                setattr(module, field, set(whole))


def _run_post_load_hooks(tree: torch.nn.Module) -> None:
    from atom.model_ops.base_config import QuantizeMethodBase

    for name, module in tree.named_modules():
        hooks = []
        if hasattr(module, "process_weights_after_loading"):
            hooks.append((module, module.process_weights_after_loading))
        quant_method = getattr(module, "quant_method", None)
        if isinstance(quant_method, QuantizeMethodBase):
            hooks.append(
                (
                    quant_method,
                    partial(quant_method.process_weights_after_loading, module),
                )
            )
        for owner, hook in hooks:
            try:
                hook()
            except Exception as e:
                raise RunnerRefusal(
                    f"{type(owner).__name__}.process_weights_after_loading on "
                    f"{name or type(tree).__name__!r} cannot run on the meta "
                    f"device ({e!r}), so the weights it leaves are unknown."
                ) from e


def drafts_on_meta() -> None:
    """Make every drafter flavor build its model on the meta device, and skip
    its checkpoint load and its hooks on the target model, for the life of the
    worker process.

    `ModelRunner.__init__` builds the drafter on this rank's device and loads it
    (`_build_and_load_drafter`) right after `_build_and_load_model`, the
    building in each flavor's `_build_draft_model`. The
    drafter's own buffers stay on the host; only the draft model is meta. Every
    subclass of `Drafter` is patched, at any depth; a hook `Drafter` no longer
    defines is refused by name, since the flavors would then build on this
    rank's device and read the checkpoint.
    """
    from atom.spec_decode.drafter import Drafter

    hooks = ("_build_draft_model", "load_model", "arm_aux_capture")
    if missing := [h for h in hooks if h not in vars(Drafter)]:
        raise RunnerRefusal(
            f"Drafter no longer defines {', '.join(missing)}, which a simulated "
            "run patches to build the drafter on meta and read no checkpoint"
        )

    def on_meta(build):
        @wraps(build)
        def built(self, model_class):
            with FactoriesOnMeta():
                return build(self, model_class)

        return built

    classes = [Drafter]
    for cls in classes:  # grows as it goes: every subclass, at any depth
        classes += cls.__subclasses__()
        if build := vars(cls).get("_build_draft_model"):
            cls._build_draft_model = on_meta(build)
        for name in ("load_model", "arm_aux_capture"):
            if name in vars(cls):
                setattr(cls, name, lambda self, target: None)


def engram_tables_unread() -> None:
    """Make an engram input preparer read no checkpoint, for the life of the
    worker process.

    DeepSeek-V4.1's attention builder builds one off the checkpoint's engram
    hash tables, as it does unless `--load_dummy` is set; here it builds none,
    as under that flag. The preparer feeds a forward's engram inputs from host
    tables, and no forward runs. Its module is loaded with that backend, which
    ATOM imports before the model is built; where it is not loaded, as for any
    other model, nothing is patched and nothing reaches Triton.
    """
    runtime = sys.modules.get("atom.model_ops.engram.device.runtime")
    if runtime is not None:
        prepare = runtime.EngramInputPreparer
        prepare.from_checkpoint = classmethod(lambda cls, *a: None)


def stacked_experts_unloaded_on_meta() -> None:
    """Make Qwen3.8's stacked-expert loaders install nothing on a meta MoE, for
    the life of the worker process.

    Qwen3.8-Flash-Next's sparse MoE block wraps its experts' weight loaders
    as it builds (`install_stacked_expert_loaders`), and under expert
    parallelism first reads this rank's expert range off the MoE's
    `expert_map` with `torch.nonzero`, which a meta map cannot answer. The
    loaders only read a checkpoint, which a simulated start never does, and
    they change no parameter; ATOM's `determine_expert_map` hands every rank
    a contiguous range, so the range check they make passes on any start. On
    a meta map nothing is installed; on any other the installer runs as
    ATOM's. The drafter's MoE builds after the target, so the patch stays for
    the process, as `drafts_on_meta`'s. Without the model's module loaded
    nothing is patched.
    """
    model = sys.modules.get("atom.models.qwen4_exp")
    install = getattr(model, "install_stacked_expert_loaders", None)
    if install is None or hasattr(install, "__wrapped__"):
        return

    @wraps(install)
    def installed(experts):
        expert_map = getattr(experts, "expert_map", None)
        if expert_map is not None and expert_map.is_meta:
            return None
        return install(experts)

    model.install_stacked_expert_loaders = installed


def dcp_sparse_prefill_unwarmed() -> None:
    """Make an MLA attention builder whose runner is a `NonAllocatingRunner`
    compile no DCP sparse prefill kernel as it is built, for the life of the
    worker process.

    A sparse MLA builder under decode context parallelism launches its "kv"
    transport's index kernel once at init (`_warm_dcp_sparse_prefill_kv`), so
    that the first live step does not compile it. No step here launches a
    kernel, so there is none to compile, and the launch has no device to run
    on: a simulated GLM-5.3 decode at TP4 DCP4 lost every rank there. Any
    other builder, one with no runner included, still warms. The builder's
    module is loaded with the MLA backend, which ATOM resolves before the
    model is built; where it is not loaded nothing is patched. Installed
    again, it wraps the warm-up once.
    """
    mla = sys.modules.get("atom.model_ops.attentions.aiter_mla")
    if mla is None:
        return
    warm = mla.AiterMLAMetadataBuilder._warm_dcp_sparse_prefill_kv
    if getattr(warm, "skips_simulated", False):
        return

    @wraps(warm)
    def warm_unless_simulated(self):
        if not isinstance(getattr(self, "model_runner", None), NonAllocatingRunner):
            warm(self)

    warm_unless_simulated.skips_simulated = True
    mla.AiterMLAMetadataBuilder._warm_dcp_sparse_prefill_kv = warm_unless_simulated


def eplb_runtime_unbuilt() -> None:
    """Make ATOM's runner bind no EPLB runtime to a `NonAllocatingRunner`, for
    the life of the worker process.

    `ModelRunner.__init__` binds the configured EPLB manager once the model is
    built (`initialize_eplb_runtime`): it reads the EP MoE layers' expert
    counts and weights, builds their expert location tables on the weights'
    device, copies them to the host and goes on to the EP group. Here the
    weights are on meta, and no predicted step routes a token, so there is no
    load to balance: `forward` leaves out the forward monitor for the same
    reason. A simulated DeepSeek-V4.1-Flash prefill with --enable-eplb refused
    to start there. The engine config still states EPLB, which keys the memory
    readings and laws the run reads. Any other runner still binds. ATOM's
    runner module is loaded before the runner it defines builds the model;
    where it is not loaded, or holds no bind, nothing is patched: no runner
    there calls one. Installed again, it wraps the bind once.
    """
    runner = sys.modules.get("atom.model_engine.model_runner")
    bind = getattr(runner, "initialize_eplb_runtime", None)
    if bind is None or getattr(bind, "skips_simulated", False):
        return

    @wraps(bind)
    def bind_unless_simulated(owner):
        if isinstance(owner, NonAllocatingRunner):
            return None
        return bind(owner)

    bind_unless_simulated.skips_simulated = True
    runner.initialize_eplb_runtime = bind_unless_simulated


class UnbuiltModel(torch.nn.Module):
    """Stands in for the model a non-allocating runner never loads.

    It holds the model's module tree as `tree`, built on the meta device, so
    ATOM can walk its attention modules to size the KV pool while no parameter
    or buffer has a byte on any device. Calling it raises instead of returning
    something a caller could mistake for a forward pass.
    """

    def __init__(self, model_class: Any) -> None:
        super().__init__()
        self.model_class_name = getattr(model_class, "__name__", repr(model_class))

    #: Whether `language_model` answers (`NonAllocatingRunner`'s build sets it
    #: under `EXPOSE_LANGUAGE_MODEL`); off, there is no such attribute.
    exposes_language_model = False

    @property
    def model(self) -> Any:
        """The tree's language model where it holds one, as Kimi-K3's does,
        else the tree: where ATOM finds a model's decoder layers through its
        `.model` wrappers, as a pipeline stage's drafter relay (`PPAuxRelay`)
        reads which taps it holds there."""
        return getattr(self.tree, "language_model", self.tree)

    @property
    def language_model(self) -> Any:
        """Under `exposes_language_model`, the tree's language model, else the
        tree, held as an attribute, not a submodule (`EXPOSE_LANGUAGE_MODEL`)."""
        if not self.exposes_language_model:
            raise AttributeError("language_model")
        return getattr(self.tree, "language_model", self.tree)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        raise RunnerRefusal(
            f"{self.model_class_name} was never loaded: this runner predicts what a "
            "forward pass costs instead of running one, so there are no weights "
            "to call."
        )

    def bind_mono_drafter(self, drafter: Any) -> None:
        """Bind `drafter` into the tree's mono decode router, as MiniMax-M3's
        installer binds a DSpark drafter into the loaded model after the build
        (`install_mono_decode`). The router is built with the tree and never
        runs a step here; a tree with no router refuses as the model would."""
        self.tree.bind_mono_drafter(drafter)


def publish_planned_transfer(runner: Any) -> None:
    """Publish one entry of the paged class `get_num_blocks` planned, the state
    slot a transfer moves beside a request's blocks (`_transferred_slot`),
    the staging row a second write moves after them (`_staging_row_bytes`),
    the state image an lmcache save carries (`_saved_image_bytes`), the
    draft's part of the entry, which a KV builder of its own declares, the
    runner's TP width and the width its attention splits KV heads over, at
    the file `compass_block_file` names, which
    `run.runner` gives TP rank 0 of a prefill-decode deployment and of one that
    offloads to an lmcache server: its connector prices a transfer at them, and
    LP lmcache sizes a chunk and an image. A prefill-decode deployment is
    refused for a pipeline stage of Kimi's hybrid with a sparse MLA indexer,
    whose regions ATOM's builder refuses to publish there
    (`_refuse_kda_regions_across_stages`), and for an MLA builder whose sparse
    indexer scores in FP4, whose regions no P/D backend parses
    (`_refuse_fp4_indexer_regions`)."""
    if path := getattr(runner, "compass_block_file", None):
        from atom.model_ops.attentions.pool_layout.sub_pool_spec import page_entry_bytes
        from compass.engines.atom import run

        if run._pd_side(runner.config) is not None:
            _refuse_kda_regions_across_stages(runner)
            _refuse_fp4_indexer_regions(runner)
        plan = runner.pool_plan
        tp = runner.config.tensor_parallel_size
        slot, after_blocks = _transferred_slot(runner)
        staging = _staging_row_bytes(runner)
        block = plan.entry_bytes[plan.paged_class]
        image = _saved_image_bytes(runner)
        heads = 1 if runner.config.enable_dp_attention else tp
        builder = getattr(runner, "draft_kv_builder", None)
        draft = page_entry_bytes(builder.sub_pool_specs()) if builder else 0
        run.publish_transfer(
            path, block, tp, slot, staging, after_blocks, image, heads, draft
        )


def _saved_image_bytes(runner: Any) -> int:
    """The state image a native-state lmcache save carries beside its chunks:
    that of the PAGE-backed checkpoint spec `get_num_blocks` planned, where
    saves carry one at the engine's replay length (`stores_state_images`),
    else 0, as for a runner that planned no checkpoint spec."""
    from atom.kv_transfer.offload.mp.native_state_layout import stores_state_images

    spec = runner.state_runtime.checkpoint_spec
    if spec is None or not stores_state_images(runner.config.state_replay_tokens):
        return 0
    return int(spec.image_bytes)


def _refuse_kda_regions_across_stages(runner: Any) -> None:
    """Refuse a transfer from a pipeline stage of Kimi's hybrid with a sparse
    MLA indexer with the reason ATOM's builder gives as it refuses to publish
    the regions there: this runner allocates no cache, so the builder is never
    asked. A stage of one without an indexer places its MLA rows and KDA slots
    by layer (`_pp_consumer_region_indices`) and is not refused. DeepSeek-V4's
    builder refuses a stage too, which ATOM's pool plan has refused already."""
    from atom.model_ops.attentions.kimi_mla_gdn_attn import _KimiMLAGDNCommon

    pp = runner.config.pipeline_parallel_size
    builder = runner.attn_metadata_builder
    if pp > 1 and isinstance(builder, _KimiMLAGDNCommon) and runner.has_mla_indexer:
        raise RunnerRefusal(
            "ATOM's `_KimiMLAGDNCommon._with_kda_disagg_regions` refuses a "
            f"prefill-decode transfer at pipeline_parallel_size {pp}: a sparse "
            "MLA indexer's regions have no placement across stages"
        )


def _refuse_fp4_indexer_regions(runner: Any) -> None:
    """Refuse a transfer from an MLA builder whose sparse indexer scores in FP4,
    with the reason ATOM's builder gives as it refuses to publish its regions to
    a P/D backend, which the simulated connector stands for: this runner
    allocates no cache, so the builder is never asked. A run whose only region
    reader is `lmcache_mp`, which takes those regions, is no prefill-decode run
    and is not refused here."""
    from atom.model_ops.attentions.aiter_mla import AiterMLAMetadataBuilder

    builder = runner.attn_metadata_builder
    if isinstance(builder, AiterMLAMetadataBuilder) and builder._indexer_fp4:
        raise RunnerRefusal(
            "ATOM's `AiterMLAMetadataBuilder.get_kv_transfer_tensors` refuses a "
            "prefill-decode transfer under the FP4 sparse indexer "
            "(--index_cache_dtype fp4): the P/D backends and the "
            "hybrid/m3/kimi_k3 offload layouts parse one index region per layer "
            "and cannot place its separate e8m0 scale plane. Pass "
            "--index_cache_dtype fp8 to use one"
        )


def _transferred_slot(runner: Any) -> tuple[int, bool]:
    """The state slot a transfer moves and whether Mooncake writes it after the
    blocks, read off the plan as the builder's regions carry it: DeepSeek-V4's
    planned slot entry, with the blocks; one unit of each of Kimi's KDA state
    regions (`state_slot_regions`), after them, its GDN state entry without the
    kpool tail plus ReplaySSM's int32 cursor, less ReplaySSM's flush arrival
    counters, one int32 a value head and layer, which are scratch zero between
    launches that no region carries (`slot_indexed_caches`); none for any
    other builder. A
    Qwen GDN hybrid plans a slot its regions do not carry. DeepSeek-V4.1's
    builder is not V4's, but publishes the request's whole STATE slot as one
    slot-indexed region beside its PAGE units (`get_kv_transfer_tensors`'s
    ``slot_regions``), so it moves the planned slot entry as V4's does."""
    from atom.model_engine.kv_block import STATE_SLOT_CLASS
    from atom.model_ops.attentions.deepseek_v4_attn import (
        DeepseekV4AttentionMetadataBuilder,
    )
    from atom.model_ops.attentions.gdn_attn import GDNStateMixin
    from atom.model_ops.attentions.kimi_mla_gdn_attn import _KimiMLAGDNCommon

    builder = runner.attn_metadata_builder
    # V4.1's builder, read where its module is loaded: a runner whose builder is
    # V4.1's loaded it, and one that did not needs no import of it (on the tree
    # the 1P2D recipe runs, its Engram device runtime imports a host-memory
    # helper the merged Engram lacks).
    v41 = sys.modules.get("atom.model_ops.attentions.deepseek_v41.backend")
    builders = (DeepseekV4AttentionMetadataBuilder,) + (
        (v41.DeepseekV41MetadataBuilder,) if v41 is not None else ()
    )
    if isinstance(builder, builders):
        return runner.pool_plan.entry_bytes[STATE_SLOT_CLASS], False
    if isinstance(builder, _KimiMLAGDNCommon):
        entry = GDNStateMixin.state_spec(builder).entry_bytes
        if not builder.replayssm:
            return entry, True
        heads = builder._replayssm_buffer_shapes()[0][0]
        arrivals = builder.num_state_layers() * heads * torch.int32.itemsize
        return entry - arrivals + torch.int32.itemsize, True
    return 0, False


def _staging_row_bytes(runner: Any) -> int:
    """One entry of DeepSeek-V4's compressor state, the row its builder stages
    a request's state through for prefill-decode (`allocate_per_req_cache`)
    and Mooncake writes after the request's blocks and slot; 0 when the
    builder stages nothing: another builder, a connector that needs no
    staging, or an empty staging pool."""
    from atom.model_ops.attentions.deepseek_v4_attn import (
        DeepseekV4AttentionMetadataBuilder,
        _uses_pd_staging,
    )
    from atom.model_ops.attentions.pool_layout.entry_arena import entry_bytes_for

    builder = runner.attn_metadata_builder
    if not (
        isinstance(builder, DeepseekV4AttentionMetadataBuilder)
        and _uses_pd_staging(runner.config.kv_transfer_config)
        and int(os.environ.get("ATOM_PD_STAGING_POOL", "32")) > 0
    ):
        return 0
    return sum(entry_bytes_for(fields) for fields in builder._arena_planes)


#: A start's sizing probe: the path of a JSON file holding, by concurrency (a
#: decimal string), ``prompt``, the mean first-turn prompt's tokens, and
#: ``context``, each decode row's context. Set, TP rank 0 of each P/D side
#: prices its side's designed steps into its size record (`write_size_record`).
SIZE_PROBE = "COMPASS_SIZE_PROBE"
#: A rank's size record, its engine's clock file (`run.NOW_ENV`) in the
#: start's directory with this suffix, ``{}`` the rank.
SIZE_RECORD = ".{}.size.json"


def write_size_record(runner: Any, reply: dict) -> None:
    """Write this rank's size record (`SIZE_RECORD`) on a simulated engine,
    one whose clock file `run.NOW_ENV` names, from `get_num_blocks`' `reply`
    and the plan it kept: blocks, block size, the paged block's bytes, the
    plan's entries, entry bytes and entries a request, the paged blocks a
    PAGE-backed state checkpoint takes (0 with none), the DP and DCP widths,
    `max_num_seqs`, and the rank's P/D side, DP rank, TP rank and pipeline
    stage. Under `SIZE_PROBE`, TP rank 0, the one rank that prices a step,
    adds the backend that priced and its side's designed steps' prices
    (`designed_prices`); with no probe, no prices."""
    from atom.model_engine.page_unit_checkpoint import PagedStateCheckpointSpec
    from compass.core.recording import write_whole
    from compass.engines.atom import run

    if run.NOW_ENV not in os.environ:
        return
    config, plan = runner.config, runner.pool_plan
    held = reply["state_runtime"]["checkpoint_spec"]
    units = PagedStateCheckpointSpec.from_wire(held).units_per_checkpoint if held else 0
    pc = config.parallel_config
    side = run._pd_side(config)
    record = {
        "side": side,
        "dp_rank": pc.data_parallel_rank,
        "tp_rank": runner.rank,
        "stage": pc.pipeline_parallel_rank,
        "blocks": reply["num_kvcache_blocks"],
        "block_size": config.kv_cache_block_size,
        "block_bytes": plan.entry_bytes[plan.paged_class],
        **{
            k: reply[k]
            for k in ("pool_entries", "pool_entry_bytes", "pool_entries_per_req")
        },
        "checkpoint_units": units,
        "dp": pc.data_parallel_size,
        "dcp": config.decode_context_parallel_size,
        "max_num_seqs": config.max_num_seqs,
    }
    if (probe := os.environ.get(SIZE_PROBE)) and runner.rank == 0:
        backend = _installed_backend(runner)
        workload = json.loads(Path(probe).read_text())
        record["backend"] = backend.describe()
        record["steps"] = designed_prices(runner, backend, side, workload)
    now = Path(os.environ[run.NOW_ENV])
    path = now.with_suffix(SIZE_RECORD.format(runner.rank))
    write_whole(path, json.dumps(record))


#: An engine's prompt ceiling, its clock file (`run.NOW_ENV`) in the start's
#: directory with this suffix.
CEILING_RECORD = ".ceiling.json"


def write_ceiling(block_manager: Any, side: str) -> None:
    """Write this engine's prompt ceiling (`CEILING_RECORD`) on a simulated
    engine, one whose clock file `run.NOW_ENV` names, started under
    `SIZE_PROBE`, as every start sizing reads is: its P/D `side` and its
    scheduler's `block_manager`'s ``max_pool_tokens``, the longest prompt
    ATOM's frontend takes from it, which its READY reports."""
    from compass.core.recording import write_whole
    from compass.engines.atom import run

    if run.NOW_ENV not in os.environ or not os.environ.get(SIZE_PROBE):
        return
    record = {"side": side, "max_pool_tokens": block_manager.max_pool_tokens}
    now = Path(os.environ[run.NOW_ENV])
    write_whole(now.with_suffix(CEILING_RECORD), json.dumps(record))


def designed_prices(
    runner: Any, backend: CostBackend, side: str | None, workload: dict
) -> dict[str, list[dict]]:
    """By concurrency, in its order, each of `side`'s designed steps at
    `workload`'s values (`designed_steps`) priced as this runner's step: its
    view `projection.batch_view`'s under the `forward_mode` the step takes,
    which on a DP side runs the group's collective, so every rank of the group
    walks the same steps in the same order; its price `_step_cost`'s, or its
    refusal. Each entry names its step's rows, query tokens and context.
    `get_num_blocks` runs this before `capture_cudagraph`, so a runner that
    captures graphs walks the steps on the dispatch capture sets
    (`replay_ladder`): a decode of b rows at the least ladder size holding b,
    eagerly past the widest, as every step of an eager runner. That dispatch
    and the group's running tokens, which `forward_mode` settles in place,
    are put back after, and so are the records the runner's requests hold
    (`projection.replayed`), of which a designed step's hold none."""
    from compass.cost.resolver import CostRefused
    from compass.engines.atom.runner.projection import batch_view, forward_mode

    _refuse_other_stage(runner, backend)
    held = runner.running_tokens_per_dp_rank.copy()
    dispatch = runner.capture_sizes_np, runner.tbo_decode_graphs
    records = vars(runner).get("_replay_records", {})
    if not runner.enforce_eager:
        runner.capture_sizes_np, runner.tbo_decode_graphs = replay_ladder(runner)
    prices = {}
    try:
        for c in sorted(workload, key=int):
            prices[c] = []
            for step in designed_steps(runner.config, side, workload[c]):
                entry = {
                    "rows": step.total_seqs_num,
                    "query": int(step.num_scheduled_tokens[0]),
                    "context": int(step.context_lens[0]),
                }
                vars(runner)["_replay_records"] = {}
                view = batch_view(step, forward_mode(step, runner), runner)
                try:
                    cost = _step_cost(runner, backend, step, view)
                except CostRefused as refusal:
                    entry["refused"] = _cost_refusal(refusal)
                else:
                    entry["seconds"] = cost.seconds
                    entry["target_s"] = cost.target_seconds
                    entry["draft_s"] = cost.draft_seconds
                prices[c].append(entry)
    finally:
        runner.running_tokens_per_dp_rank[:] = held
        runner.capture_sizes_np, runner.tbo_decode_graphs = dispatch
        vars(runner)["_replay_records"] = records
    return prices


def designed_steps(config: Any, side: str | None, workload: dict) -> list:
    """The steps `side`'s scheduler would form at one concurrency's
    `workload`, from the side's own config: on a prefill side the chunks of a
    ``prompt``-token prompt with no prefix hit, each `max_num_batched_tokens`
    new tokens at its chunk's context, the last producing output; on a decode
    side a step of b rows for each b up to the widest the scheduler forms
    (`schedulable_bound`), each row at ``context`` verifying the drafts its
    speculative config states beside its own token. Each value is rounded to
    whole tokens. A row holds a state slot where the model keeps per-request
    state; no designed step writes a midstep checkpoint, forks a state or
    moves one."""
    from atom.model_engine.per_request_state import holds_per_request_state

    stateful = holds_per_request_state(config)
    if side == "P":
        prompt, chunk = round(workload["prompt"]), config.max_num_batched_tokens
        return [
            _designed(
                1,
                min(chunk, prompt - done),
                min(done + chunk, prompt),
                stateful,
                final=done + chunk >= prompt,
            )
            for done in range(0, prompt, chunk)
        ]
    if side == "D":
        spec = config.speculative_config
        drafts = spec.num_speculative_tokens if spec else 0
        context = round(workload["context"])
        return [
            _designed(b, 1 + drafts, context, stateful, drafts=drafts)
            for b in range(1, schedulable_bound(config) + 1)
        ]
    raise RunnerRefusal(
        f"{SIZE_PROBE} prices a prefill-decode side's designed steps, and this "
        "engine is no side of a deployment on the simulated KV connector"
    )


def _designed(
    rows: int,
    query: int,
    context: int,
    stateful: bool,
    final: bool = True,
    drafts: int | None = None,
) -> SimpleNamespace:
    """A step of `rows` requests, each `query` new tokens at `context`, with
    the fields `forward_mode`, `batch_view` and an attention builder read off
    a `ScheduledBatch`: a decode where `drafts` is given, each row verifying
    that many drafts, else a prefill chunk, `final` where it ends its prompt."""
    decode = drafts is not None
    prefill = 0 if decode else rows
    return SimpleNamespace(
        req_ids=list(range(rows)),
        num_scheduled_tokens=np.full(rows, query, dtype=np.int32),
        context_lens=np.full(rows, context, dtype=np.int32),
        total_tokens_num=rows * query,
        total_tokens_num_prefill=prefill * query,
        total_seqs_num=rows,
        total_seqs_num_prefill=prefill,
        has_prefill=not decode,
        is_dummy_run=False,
        num_spec_step=drafts or 0,
        multimodal_data=None,
        state_rows=list(range(rows)) if stateful else [],
        produces_output=lambda: decode or final,
        final_prefill_requests=lambda: 0 if decode or not final else rows,
    )


def _refused(method: str):
    """A worker method that answers with its refusal instead of doing its work."""

    def refuse(self, *args: Any, **kwargs: Any) -> str:
        reason = f"command:{method}"
        vars(self).setdefault("_refused_commands", []).append(reason)
        logger.warning(
            "%s refused: a simulated runner has no profiler, weights or KV "
            "tensors for it to act on, and no cost model for the time it takes.",
            method,
        )
        return reason

    return refuse


class RefusedControlCommands:
    """The worker methods behind ATOM's utility commands, each refused by name.

    The profiler pair would start a real profiler, and the others exist only
    on ATOM's rollout runner: without them here `busy_loop` skips a name sent
    by `call_func` and the handler waits forever, and answers one sent over
    the all-rank RPC with a missing-method error. Each answers
    `command:<method>` rather than raising, so the engine keeps serving, and
    records it for `refused_commands`. A refused weight update still fences
    serving until a sync is finished, as ATOM does for any update.
    """

    start_profiler = _refused("start_profiler")
    stop_profiler = _refused("stop_profiler")
    update_weights = _refused("update_weights")
    update_weights_from_shm = _refused("update_weights_from_shm")
    update_weights_from_ipc = _refused("update_weights_from_ipc")
    receive_weights_rdma = _refused("receive_weights_rdma")
    discard_failed_weight_sync = _refused("discard_failed_weight_sync")
    release_memory = _refused("release_memory")
    resume_memory = _refused("resume_memory")
    clear_kv_cache = _refused("clear_kv_cache")
    configure_hidden_states = _refused("configure_hidden_states")
    # A weight cache daemon's stop, load and restore (`weights_stopped`,
    # `weights_in_use`): ATOM's own synchronize a device, read the weights'
    # keepers and move EPLB's placement.
    await_forwards = _refused("await_forwards")
    other_weights_refusal = _refused("other_weights_refusal")
    weights_changed = _refused("weights_changed")
    undo_weight_changes = _refused("undo_weight_changes")

    def refused_commands(self) -> tuple[str, ...]:
        """Every refusal this runner answered, in order, for the run summary:
        each refused command, and each step no cost source priced.

        A method rather than an attribute so the engine can read it over the
        same RPC the commands came in on; a tuple, so the caller gets a copy
        and not the list the runner keeps appending to.
        """
        return tuple(vars(self).get("_refused_commands", ()))


class PricedDynamicChunking:
    """`--enable-dynamic-chunking`, ATOM's own, each device time it reads the
    installed backend's price of the forward it brackets (`_time_target`)."""

    def profile_dynamic_chunking(self) -> dict[str, Any] | None:
        """ATOM's own startup sweep and fit. Each of its dummy prefill forwards
        is `_sweeping`: priced as running no attention, as ATOM's dummy forward
        returns from attention before it starts, and outside the engine's
        window, so charged to no host (`_group_step_seconds`)."""
        vars(self)["_sweeping"] = True
        try:
            return super().profile_dynamic_chunking()
        finally:
            vars(self)["_sweeping"] = False


class PricedSteps:
    """What a runner's steps cost, read by the run summary over the worker RPC."""

    def priced_steps(self) -> dict[str, Any]:
        """This rank's own steps, folded into one `ProvenanceMix` as each was
        priced, before the max over the DP group, with the steps and seconds
        of each of `GROUPS` apart, and the steps a source extrapolated and
        those a fallback priced after a source declined, and under an op graph
        its lazy traces and their wall seconds (`compass_lazy`); on a DP
        group's first rank, or a rank of no group, the wall seconds the group
        waited on its slowest rank's lookups and the rest of its pricing,
        summed over its steps (`group_waited_seconds`). A dict even before the
        first step, since a None reply parks the engine that asks.
        """
        from compass.cost.cost import GROUPS, ProvenanceMix, group

        mix = vars(self).get("_priced") or ProvenanceMix()
        waited = vars(self).get("_waited")
        steps = {group(*k): n for k, n in mix.steps_by_method().items()}
        seconds = {group(*k): s for k, s in mix.seconds_by_method().items()}
        return {
            "steps": mix.steps,
            "seconds": mix.seconds,
            "extrapolated_steps": mix.extrapolated_steps,
            # A priced step that carries refusals fell through to a later source.
            "fallback_steps": mix.fallback_steps,
            "fallback_reasons": {f"{s}: {r}": n for (s, r), n in mix.reasons().items()},
            **{f"{g}_steps": steps.get(g, 0) for g in GROUPS},
            **{f"{g}_seconds": seconds.get(g, 0.0) for g in GROUPS},
            "treatments": dict(mix.treatments),
            **vars(self).get("compass_lazy", {}),
            **({"group_waited_seconds": waited} if waited else {}),
        }


class PredictedMemory:
    """The memory a runner predicts, read by the engine's hand-in over the worker RPC."""

    def predicted_memory(self) -> dict[str, Any]:
        """`compass_memory` as a run installed it; a None reply parks the engine."""
        return vars(self).get("compass_memory", {})


class StepGridBundle:
    """The step grid bundle a runner prices with, read by the engine's hand-in."""

    def step_grid_bundle(self) -> dict[str, Any]:
        """`compass_step_grid` as a step grid run installed it; empty before
        one is, since a None reply parks the engine."""
        return vars(self).get("compass_step_grid", {})


#: The stage-loop frames a stage's TP rank 0 keeps posted before it waits for
#: the oldest (`PipelineFrames.send_pp_frame`).
PP_FRAMES_KEPT = 64


class PipelineFrames:
    """A pipeline stage's send to the next, and the frames its stage loop
    moves between the stages' TP-rank-0 workers."""

    def _pp_send(self, batch: Any, seconds: float) -> tuple | None:
        """What this stage's forward sends the next stage, None on the last:
        when its device work ends, in seconds from the call; the `W_post` the
        stage loop charges after its send, left out of `predicted_s`; and its parts as
        ``(carrier, bytes)`` in the order the next receives them, the size and
        the pickled metadata on gloo, then each tensor on RCCL, as ATOM splits
        `_pp_output`'s `_PP_PROXY_KEYS`; a key it does not size is refused.
        With ATOM's `pp_send_allgather_group`, a tensor whose element count the
        group's width divides is sent as this rank's shard,
        ``(carrier, bytes / width, True)``."""
        pp = int(_config_field(self, "pipeline_parallel_size") or 1)
        if pp == 1 or self.config.parallel_config.pipeline_parallel_rank == pp - 1:
            return None
        from atom.distributed import pp_comm

        out = self._pp_output(batch.total_tokens_num)
        if unsized := set(pp_comm._PP_PROXY_KEYS) - out.keys():
            raise RuntimeError(f"Compass cannot size ATOM's PP keys {sorted(unsized)}")
        sent = {k: out[k] for k in pp_comm._PP_PROXY_KEYS if out[k] is not None}
        # A "meta" device pickles to the length of ATOM's "cuda".
        meta, device_tensors = pp_comm._split_tensor_dict(sent)
        tp = getattr(self.config, "tensor_parallel_size", 1)
        ag = pp_comm.pp_send_allgather_group() if tp > 1 else None
        tensors = [
            (
                ("rccl", t.nbytes // ag.world_size, True)
                if ag is not None and t.numel() % ag.world_size == 0
                else ("rccl", t.nbytes)
            )
            for t in device_tensors
        ]
        host = getattr(self, "compass_host", None)
        post = 0.0
        if isinstance(host, HostDeviceRecurrence) and self.rank == 0:
            seconds, post = host.ends[-1] - host.now(), host.segments["W_post"]
        return seconds, post, [("gloo", 8), ("gloo", len(pickle.dumps(meta))), *tensors]

    def _pp_output(self, n: int) -> dict:
        """Each key a non-last stage's output can carry to ATOM's PP send, a
        meta tensor for `n` tokens, or None where this stage does not carry it.

        A stage carries the tensors its model's `make_empty_intermediate_tensors`
        makes, read off the tree an `UnbuiltModel` holds, or hidden states and
        residual where the model has none. Kimi-K3's AttnRes block window
        (`block_residual`) is ``[n, k, hidden_size]``: one snapshot per layer
        below the built stack's `end_layer` whose index is a multiple of
        `attn_res_block_size`, where `AttnRes.maybe_close_block` banks one, and
        none without that size. A drafter's target aux hidden states
        (`pp_comm.PP_AUX_KEY`) are as many hidden-size columns as ATOM's relay
        sends on (`PPAuxRelay`)."""
        from atom.distributed.pp_comm import PP_AUX_KEY

        self._setup_pp_shared_indexer()
        meta, on = partial(torch.empty, device="meta"), self._pp_send_needs_sparse
        dtype, text = self.config.torch_dtype, self.hf_text_config
        x = meta(n, text.hidden_size, dtype=dtype)
        sparse = meta(n * self._pp_index_topk, dtype=torch.int32) if on else None
        model = getattr(self, "model", None)
        made = getattr(
            getattr(model, "tree", model), "make_empty_intermediate_tensors", None
        )
        carried = (
            made(n, dtype, "meta").tensors
            if made
            else {"hidden_states": x, "residual": x}
        )
        window, block = None, getattr(text, "attn_res_block_size", None)
        if "block_residual" in carried and block:
            stack = model  # the stack this stage built, under its wrappers
            while not hasattr(stack, "end_layer"):
                stack = stack.model
            depth = -(-stack.end_layer // block)
            window = meta(n, depth, text.hidden_size, dtype=dtype)
        relay = getattr(self, "pp_aux_relay", None)
        columns = len(relay.outgoing_ids) * relay.spec.hidden_size if relay else 0
        return {
            "hidden_states": carried.get("hidden_states"),
            "residual": carried.get("residual"),
            "block_residual": window,
            "sparse_kv_indices": sparse,
            PP_AUX_KEY: meta(n, columns, dtype=dtype) if columns else None,
        }

    def pp_recv_posted(self, called: float, kind: str, x: tuple) -> tuple:
        """Where this stage posts its ``pp_data`` receive, its forward's prepare
        end and `PP_RECV_SEGMENT`, and its device end; the call and -inf with no
        host recurrence."""
        host = getattr(self, "compass_host", None)
        if not isinstance(host, HostDeviceRecurrence):
            return called, -math.inf
        end, seg = host.prepare_end(called, kind, x)
        return end + seg[PP_RECV_SEGMENT], host.ends[-1]

    def pp_all_gather_s(self, rows: int) -> float:
        """The all-gather this stage runs over its TP group on each sharded
        tensor of `rows` rows it receives, priced by the installed backend."""
        return _installed_backend(self).all_gather_s(rows)

    def send_pp_frame(self, kind: str, frame: dict) -> bool:
        """Post one stage-loop frame to the next stage (``pp_data``) or the one
        before (``pp_ack``), from TP rank 0, without waiting for it; past
        `PP_FRAMES_KEPT` frames posted, it waits for the oldest."""
        if self.rank == 0:
            from aiter.dist.parallel_state import get_pp_group

            from atom.distributed.pp_comm import _async_send_object, commit_pp_send_work

            pp = get_pp_group()
            dst = pp.ranks[pp.rank_in_group + (1 if kind == "pp_data" else -1)]
            # Each frame's sends and payload stay alive until the frame is
            # retired, in send order, as ATOM's `pp_ipc._send_obj` retires its
            # own: a head whose sends report done is waited for and dropped,
            # and past `PP_FRAMES_KEPT` frames the oldest is waited for. A gloo
            # isend reports done only once waited for, so that bound is what
            # retires them.
            #
            # The wait finds the frame received. With rendezvous gloo parts a
            # stage sends `pp_data` frame n only once `settle` has read the
            # `pp_ack` of frame n-1, which the next stage sends as it receives
            # that frame; it sends `pp_ack` n only after receiving frame n,
            # which the stage before sent after reading ack n-1. With eager
            # gloo parts a frame leaves unacked, but never more frames ahead of
            # the receiver than the head's batches in flight
            # (`pp_engine_core.pp_max_inflight`); under PP_IPC a sender reads
            # the slot acks `SLOTS` frames back. A wait holds this worker's
            # wall time, never a simulated clock.
            frames = vars(self).setdefault("_pp_frames", collections.deque())
            while frames and all(p.work.is_completed() for p in frames[0]):
                commit_pp_send_work(frames.popleft())
            frames.append(_async_send_object(frame, dst, pp.cpu_group))
            if len(frames) > PP_FRAMES_KEPT:
                commit_pp_send_work(frames.popleft())
        return True

    def compass_pp_pending(self) -> int:
        """The PP sends this runner holds uncommitted, ATOM's `_pp_pending_send`
        that its `flush_pp_send` commits (`pp_send.FLUSH_CHECK`): none on a
        simulated runner, whose forward sends nothing itself."""
        return len(self._pp_pending_send)

    def recv_pp_frame(self, kind: str) -> Any:
        """Read one released frame from the stage before (``pp_data``) or the
        next (``pp_ack``), on TP rank 0."""
        if self.rank != 0:
            return True
        from aiter.dist.parallel_state import get_pp_group

        pp = get_pp_group()
        return pp.recv_object(pp.rank_in_group + (-1 if kind == "pp_data" else 1))


class LaunchedForward:
    """What a forward's reply states of its launch, as the forward is priced and
    again once the engine's clock has run that launch (`contention.LAUNCH_RUN`)."""

    def _reply_launched(self, out: Any, batch: Any, seconds: float) -> None:
        """Set on `out`, the reply of `batch`'s forward priced at `seconds`, what
        follows from its launch: when its device work ends, its launch and
        device run, and its send to the next stage, whose post leaves
        `predicted_s`."""
        out.device_end = getattr(self, "_device_end", None)
        out.device_window = getattr(self, "_device_window", None)
        # Each set by `_keep_launched` only under its switch, else absent.
        if (target := getattr(self, "_device_target", None)) is not None:
            out.device_target = target  # COMPASS_STORE_LAUNCHED_QUEUE=1
        if (hold := getattr(self, "_ipc_hold", None)) is not None:
            out.device_holds, out.ipc_hold_lists = hold  # COMPASS_PP_IPC_HOLD=1
        if (kend := getattr(self, "_device_kend", None)) is not None:
            out.device_kend = kend  # COMPASS_PP_IPC_HOLD_KEND=1
        # A sweep forward's reply reaches no stage loop (`PricedDynamicChunking`).
        sweeping = getattr(self, "_sweeping", False)
        out.pp_send = None if sweeping else self._pp_send(batch, seconds)
        if out.pp_send is not None:
            out.predicted_s -= out.pp_send[1]

    def compass_relaunch(
        self, launch_s: float, steps: int, post: float = 0.0, after_wait: float = 0.0
    ) -> dict[str, Any]:
        """`contention.LAUNCH_RUN` (`connector.run_launch`): price the last forward
        again, at its call and from the state it was priced in, its launch the
        `launch_s` seconds the engine's clock ran it for, in `steps` steps, and
        under `host_rest.HOST_REST` its host's work `post` seconds after it and
        `after_wait` after its device. Returns the fields of its reply that follow
        from the launch; none on a TP rank above 0, which prices nothing. Its cost
        line, written now, adds ``launch_run``: the launch's lone work, its seconds
        as first priced, the steps and, under a law with a ``scatter``, its factor;
        and what `HostDeviceRecurrence.rest_line` says."""
        held = vars(self).pop("_relaunch", None)
        if held is None:
            return {}
        host, duty, batch = self.compass_host, self._prefill_duty, held["batch"]
        launched, called, now = host.launched, held["called"], host.now
        first, start = host.segments["W_launch"], host.window[0]
        vars(host).update(held["state"])
        host.now, launched.ran = (lambda: called), launch_s
        launched.rest = post, after_wait
        try:
            charge_s = host.charge(batch, held["device_s"], held["draft_s"])
            # The start it ran from: the window's, its end less its length, rounds
            # by the length, and the stage's timeline knows the forward by it.
            host.window = (start, *host.window[1:])
            _keep_launched(self, host)
            out = SimpleNamespace(predicted_s=charge_s)
            self._reply_launched(out, batch, charge_s)
            if (line := held.get("line")) is not None:
                drawn = [launched.z] if host.launch_run.scatter else []
                ran = {"launch_run": [launched.ask, first, steps, *drawn]}
                if host.rest is not None:
                    ran |= host.rest_line(batch, charge_s)
                line(charge_s, charge_s, ran)
        finally:
            host.now, launched.ran, launched.rest = now, None, (0.0, 0.0)
        duty.duty, duty.time = held["duty"]
        duty.add(called, called + charge_s, bool(batch.total_seqs_num_prefill))
        return vars(out)


class OffloadDecisions:
    """The offload decisions each dispatch hands the worker, kept for the
    parity record before ATOM's own dispatch runs; under a `compass_host` whose
    `admit` prices parks, the tokens of the loads among them
    (`step_labels.parked_tokens` of what the record keeps) summed into
    ``_compass_parked`` until the next priced step takes them
    (`_group_parked`);
    under a `compass_host` that prices `step_labels.SAVE_POLL_COLUMN`, its Store saves
    too (`_save_poll_q`)."""

    def process_kvconnector_output(self, meta: Any) -> None:
        from compass.engines.atom.parity import record_kv

        record_kv(self, meta)
        host = getattr(self, "compass_host", None)
        if isinstance(host, HostDeviceRecurrence) and host.prices_parks():
            parked = sum(
                max(0, int(ls.lmcache_cached_tokens) - int(ls.hbm_cached_tokens))
                for req in getattr(meta, "requests", ())
                if (ls := getattr(req, "load_spec", None)) is not None
            )
            held = vars(self).get("_compass_parked", 0)
            vars(self)["_compass_parked"] = held + parked
        poll = isinstance(host, HostDeviceRecurrence) and host.prices_save_poll()
        if poll and self.rank == 0:
            # The Store saves handed out with this step's forward, for
            # `_save_poll_q` (TP rank 0 prices the step): (request, tokens
            # already saved).
            vars(self).setdefault("_compass_saves", []).extend(
                (req.req_id, int(ss.skip_leading_tokens))
                for req in getattr(meta, "requests", ())
                if (ss := getattr(req, "save_spec", None)) is not None
            )
        return super().process_kvconnector_output(meta)


class NonAllocatingRunner(
    RefusedControlCommands,
    PricedDynamicChunking,
    PricedSteps,
    PredictedMemory,
    StepGridBundle,
    PipelineFrames,
    LaunchedForward,
    OffloadDecisions,
):
    """Overrides that construct a model runner without touching device memory."""

    def _build_and_load_model(self, config: Any, model_class: Any, device: Any) -> Any:
        """Build the module tree on the meta device and read no checkpoint.

        The base class constructs the model on this rank's GPU and then fills
        it from disk, and `__init__` keeps what it returns. Here it is built on the meta
        device, shapes and no bytes, a factory function's tensor on a named
        device included, because ATOM sizes the KV pool by walking its attention
        modules; the load is skipped, so no checkpoint is read. The tree is
        built for the simulated device's arch (`simulated_arch`), not the
        host's.

        Under a speculative config the base goes on to build the drafter and
        load it from the checkpoint, on the last pipeline stage alone, and
        refuses a drafter whose taps its PP relay cannot carry
        (`_refuse_unrelayed_pp_taps`); `drafts_on_meta` makes that build meta
        and skips the load. The attention builder the base builds next warms
        no DCP sparse prefill kernel (`dcp_sparse_prefill_unwarmed`), and the
        base binds no EPLB runtime to this runner (`eplb_runtime_unbuilt`). A
        predicted step's accepted drafts are drawn from
        the config's forced acceptance (`DeferredTokenStream`), so a config
        that declares none is refused.

        What stands in for the model is installed here instead, on a simulated
        run: the cost backend and the device readings its run file declares,
        keyed with the quantization pinned as the target's build leaves it
        (`pin_quantization`), which the drafter's build may amend.
        """
        model = UnbuiltModel(model_class)
        # Cleared on the way out, as ATOM's own `build_model` does: the caller
        # set the default device to this rank's GPU before calling, and the
        # code that runs next is written against a cleared default.
        torch.set_default_device(None)
        spec = _config_field(self, "speculative_config")
        if spec is not None:
            if spec.synthetic_acceptance_rates is None:
                raise RunnerRefusal(
                    "a predicted step draws its accepted drafts from a declared "
                    "acceptance, and this speculative config declares none; pass "
                    "--spec-decode-acceptance-length, -rate or -rates"
                )
            drafts_on_meta()
        engram_tables_unread()
        stacked_experts_unloaded_on_meta()
        dcp_sparse_prefill_unwarmed()
        eplb_runtime_unbuilt()
        with FactoriesOnMeta(), simulated_arch(), ple_table_placed_on_device():
            model.tree = model_class(config)
            process_weights_after_loading(model.tree)
        # The pipeline width is read under the switch alone: off, the build
        # reads only the config fields it read before it (a stand-in config,
        # such as test_key_quantization_remap's, may state no others).
        if switch_on(EXPOSE_LANGUAGE_MODEL):
            pp = int(_config_field(self, "pipeline_parallel_size") or 1)
            model.exposes_language_model = exposes_language_model(pp, model.tree)
        from compass.engines.atom import run
        from compass.engines.atom.run.step_grid import pin_quantization

        pin_quantization(config)
        run.runner(self, model.tree)
        logger.info(
            "%s built on meta and no checkpoint read; no weight bytes on a device.",
            model.model_class_name,
        )
        return model

    def _maybe_warmup(self) -> None:
        """Skip warmup.

        Warmup runs a forward over a dummy batch against real weights. There are
        none here, so there is nothing to warm. Skipping is also what lets
        construction finish at all: the base class warms the model from inside
        its own `__init__`, and the forward that warmup drives is this class's,
        which refuses.
        """
        return

    def _read_device_memory(self) -> Any:
        """Answer the four device figures off the machine spec.

        ATOM's own reads this rank's allocator and the driver. These four come
        from the device model instead, so every line of budget arithmetic below
        the call runs unchanged against a card this host does not have -- which
        is the whole of the substitution, and the reason no formula is copied
        anywhere in this package.

        The named tuple is ATOM's, imported at call time so this module stays
        importable where there is no driver, and built by keyword: four
        same-typed integers handed over positionally are a reordering nobody
        would see.
        """
        from atom.model_engine.model_runner import DeviceMemoryReadings

        if _config_field(self, "enable_mixed_prefill_decode"):
            # `get_num_blocks` then runs an eager mixed prefill/decode sweep
            # (`profile_mixed_memory`) and reads the driver again after it.
            raise RunnerRefusal(
                "--enable-mixed-prefill-decode sizes the KV pool off an eager "
                "mixed prefill/decode sweep run and measured on the device; the "
                "device model states no reading for that sweep"
            )
        readings = _installed_readings(self)
        return DeviceMemoryReadings(
            free=readings.free.total,
            total=readings.total.total,
            peak_torch=readings.peak_torch.total,
            non_torch=readings.non_torch.total,
        )

    def _estimate_cudagraph_overhead(self) -> int:
        """The graph-pool bytes the budget holds back, off the machine spec.

        ATOM's own derives this from the gap between the allocator's warmup
        peak and its steady state, which is two more device reads, so it is the
        second of the two places `get_num_blocks` touches the device and the
        second thing replaced here.

        The reading installed for it is the one `memory.graph_pool.reserves()`
        produces -- the mirror of ATOM's estimator rather than the measured
        pool, because this is the number that actually reserves and the two
        disagree; `memory.device_readings` refuses the other one by name at the
        call site. Two adjustments inside ATOM's estimator are not mirrored and
        move the block count in opposite directions, and `reserves()`' own
        docstring names both. Both need a drafter: a run under one refuses the
        piecewise branch, and ATOM refuses DSpark's confidence schedule beside
        the forced acceptance this runner requires.

        `enforce_eager` is reconciled here rather than trusted. ATOM's own
        returns zero under that flag (`_estimate_cudagraph_overhead`) and this
        returns whatever was installed, so correctness would otherwise rest on
        whoever built the reading having passed the same flag this runner is
        configured with. A reading built for a capturing deployment, installed
        on a runner told not to capture, holds back bytes ATOM would not and
        moves the block count with nothing to show for it. The eager branch
        names the argument of `reserves()` as the source of its only term, so
        the reading says which deployment it was built for and a disagreement declines.
        """
        reading = _installed_readings(self).cudagraph_overhead
        built_eager = any(term.source == EAGER_SOURCE for term in reading.terms)
        configured_eager = bool(_config_field(self, "enforce_eager"))
        if built_eager != configured_eager:
            raise RunnerRefusal(
                "the installed graph-pool reading was built for a deployment "
                f"with enforce_eager={built_eager} and this runner is "
                f"configured with enforce_eager={configured_eager}; ATOM "
                "reserves nothing for a graph it never captures, so one of "
                "the two would move the block count by the whole of the "
                "reservation without saying so."
            )
        return reading.total

    def get_num_blocks(self) -> dict[str, object]:
        """Size the KV pool with ATOM's own arithmetic over substituted readings.

        The base method is readings and then arithmetic: the utilisation
        budget, the 2% safety margin, `_kv_budget_extra_reserve`, the
        `min(budget, free)` clamp, `plan_pools`, and under pipeline parallelism
        a minimum across stages. None of that is replaced, and none of it is
        written down anywhere in this package. The two methods above are, and
        `super()` does the rest.

        The reply is the base's, altered only below, and `EngineCore.__init__`
        (`atom/model_engine/engine_core.py`) fixes its four keys:
        `num_kvcache_blocks` and `state_runtime` are subscripted, `pool_entries`
        and `pool_entries_per_req` are taken with a `{}` default. The block
        count goes on to `BlockManager`, which asserts it is greater than zero
        in its `__init__`; the base asserts the same thing first and prints the
        whole budget with it. `state_runtime` is not an opaque value: it is
        handed to `StateRuntime.from_wire`
        (`atom/model_engine/state_runtime.py`), which raises `TypeError` unless
        it is a `Mapping` and `ValueError` unless its key set is exactly
        `{"transfer", "checkpoint_spec"}`. Building that dict here instead of
        forwarding the base's would put all of those failures on the first RPC
        of the engine's life, so it is not built here.

        What this adds is one record and no arithmetic. The count the scheduler
        receives is an integer with nothing attached, and most of what produced
        it is a coefficient somebody wrote down rather than a measurement of
        the card being modelled; `kv_pool_sizing` keeps the count beside the
        readings, so which terms those were is recoverable from the runner and
        not only from a log line somebody kept. On a prefill-decode run, and on
        one offloading to an lmcache server, the planned block, transferred
        state slot, staging row and saved state image are published as well
        (`publish_planned_transfer`). On a simulated engine each rank writes
        its pool record too, and under a sizing probe its side's designed
        steps priced (`write_size_record`).

        Before that record, a run file's KV blocks factor, a what-if,
        multiplies the count, the pinned one included (`KV_BLOCKS`), by this
        engine's factor (`run.kv_pool_factor`), and the paged class's entry
        with it: a request's state slots stay as sized.

        The decode process of intra-GPU prefill/decode disaggregation is
        refused rather than sized. ATOM's own runner for that answers a block
        count of zero there, because decode imports the pool from prefill and
        owns no device memory (`RapidServeModelRunner.get_num_blocks`), and it
        holds back four safety margins on the prefill side because two
        processes share the card (`_kv_budget_extra_reserve`). Substituting
        readings into the base method reaches neither: this path would hand a
        decode process a pool it does not own. `CompassRapidServeModelRunner`
        answers decode and inherits that reserve for prefill; this class adds
        no reserve of its own.
        """
        if _config_field(self, "disagg_is_decode"):
            raise RunnerRefusal(
                "this runner does not model the decode process of intra-GPU "
                "prefill/decode disaggregation: that process owns no device "
                "memory and imports the pool from prefill, so its block count "
                "is zero rather than a sizing, and the substituted readings "
                "describe a card with one tenant on it."
            )
        readings = _installed_readings(self)
        reply = super().get_num_blocks()
        if pinned := int(os.environ.get(KV_BLOCKS, "0") or 0):
            sized = int(reply["num_kvcache_blocks"])
            if not 0 < pinned <= sized:
                raise RunnerRefusal(
                    f"{KV_BLOCKS}={pinned}: the readings size the pool at {sized} "
                    "blocks; a pin may only lower it to the real record's count"
                )
            logger.info("%s=%d: the KV pool at %d blocks, not the %d sized", KV_BLOCKS, pinned, pinned, sized)
            entries = {k: pinned if int(v) == sized else v for k, v in dict(reply.get("pool_entries") or {}).items()}
            reply = {**reply, "num_kvcache_blocks": pinned, "pool_entries": entries}
        from compass.engines.atom import run

        if (factor := run.kv_pool_factor(run.spec(), self.config)) != 1:
            count = int(reply["num_kvcache_blocks"])
            if (scaled := round(count * factor)) < 1:
                raise RunnerRefusal(
                    f"{run.KV_BLOCKS_FACTOR} {factor:g} leaves no block of the "
                    f"{count} sized; the block manager needs one"
                )
            logger.info(
                "%s %g: the KV pool at %d blocks, not the %d sized",
                run.KV_BLOCKS_FACTOR,
                factor,
                scaled,
                count,
            )
            paged = {self.pool_plan.paged_class: scaled}
            entries = {**reply["pool_entries"], **paged}
            reply = {**reply, "num_kvcache_blocks": scaled, "pool_entries": entries}
        self.kv_pool_sizing = SizedKVPool(
            num_kvcache_blocks=int(reply["num_kvcache_blocks"]),
            entries=dict(reply["pool_entries"]),
            readings=readings,
        )
        logger.info("%s", self.kv_pool_sizing.table())
        publish_planned_transfer(self)
        _price_pool(self, int(reply["num_kvcache_blocks"]))
        write_size_record(self, reply)
        return reply

    def allocate_kv_cache(self, num_kvcache_blocks: int) -> bool:
        """Record the block count and allocate nothing.

        The block accounting above this -- the pool, the prefix index, eviction,
        preemption -- is integer arithmetic and runs unmodified against the count
        recorded here. Only the tensors behind the blocks are absent.

        An empty registry still goes through ATOM's `set_kv_cache_data`: it is
        the one call that builds the worker-side KV connector, which the engine
        polls for transfer completions. An `lmcache_mp`, `lmcache_offload` or
        `mooncake_store` one, alone or in a `multi`, is built as `compass`'s
        worker half, which moves nothing. They substitute here, after
        `get_num_blocks` has read the real worker class's HBM reserve
        (`KVConnectorFactory.kv_budget_reserve_bytes`); the Store's simulated
        worker keeps that reserve too.
        """
        from atom.kv_transfer.disaggregation.factory import KVConnectorFactory
        from atom.utils.forward_context import set_kv_cache_data
        from compass.engines.atom.kv import lmcache_mp, lmcache_offload, mooncake_store

        names = []
        if _config_field(self, "kv_transfer_config"):
            names = [
                n for n, _ in KVConnectorFactory.leaf_connectors(self.config) or ()
            ]
        simulated = {
            "lmcache_mp": lmcache_mp,
            "lmcache_offload": lmcache_offload,
            "mooncake_store": mooncake_store,
        }
        for name in names:
            if name != "compass" and name not in simulated:
                raise RunnerRefusal(
                    f"kv_connector {name!r} is a real transfer backend; this "
                    "runner simulates only 'compass', 'lmcache_mp', "
                    "'lmcache_offload' and 'mooncake_store', and an unset "
                    "kv_connector means 'moriio'."
                )
        for name in sorted(simulated.keys() & set(names)):
            simulated[name].substitute()
        set_kv_cache_data({}, self.config, num_blocks=num_kvcache_blocks)
        self.config.num_kvcache_blocks = num_kvcache_blocks
        _price_pool(self, num_kvcache_blocks)
        logger.info(
            "kv cache: %d blocks accounted, 0 bytes allocated.",
            num_kvcache_blocks,
        )
        return True

    def capture_cudagraph(self) -> tuple[float, list[int], int]:
        """Capture nothing, and say so in the three values the caller unpacks.

        The base reaches the model only after it has zeroed device buffers,
        opened a graph memory pool and entered a capture context, so inheriting
        it would put bytes on a device before it discovered there are no
        weights to trace. Nothing is captured here, and the reply says exactly
        that: no seconds spent, no batch sizes captured, no pool bytes held.

        The shape is fixed by `EngineCore.__init__` and
        `DecodeEngineCore.__init__` (`atom/model_engine/engine_core.py`), which
        both write `cap_cost, bs, pool_bytes = ...` and then format the first
        and third as numbers. Returning two values, or None, is not a test
        failure over there: the worker dies on the unpack, or never replies, and
        the caller waits for the rest of its life either way.

        `capture_sizes` and `capture_sizes_np` are set to the ladder the base
        leaves behind: the declared `config.capture_sizes` narrowed to what
        the scheduler can produce, ascending. `ForwardMode.decide` reads the
        rung of every step off `capture_sizes_np`, so leaving the
        construction-time `[0]` would price every decode step as eager.
        `tbo_decode_graphs` is set as the base's capture sets it, so a decode
        the DP group splits replays where a real one does. An empty narrowed ladder is refused: ATOM's capture asserts
        on it, so that deployment never starts. The reply still sends `[]` for the batch sizes, since no
        graph exists; the caller only formats it into a log line. The prefill
        token-graph buckets the base's capture would record are stated
        (`state_prefill_buckets`), so the scheduler and `decide` see them, and
        the run file's laws are held to them (`run.refuse_other_buckets`).
        On a runner keeping a drafter, off TR_HYBRID, the decode request
        buckets the base records are stated as `req_graph`, a set nothing
        replays: `request_bucket` of each ladder size at each query length of
        `_dspark_capture_q_buckets`. A P/D producer's `decide` looks a decode
        up in them (`_producer_graph_shapes`), so its q=1 decodes, its DP
        dummy among them, run eagerly where a real one's do. Without a drafter
        nothing reads them, and `req_graph` stays None.

        `EngineCore.__init__` reaches this method only when `not enforce_eager
        and not disagg_is_decode`, so on an eager deployment the override never
        runs at all. Replacing it anyway is the point: a runner must not depend
        on a caller-side flag to stay off the device.
        """
        self.capture_sizes_np, self.tbo_decode_graphs = replay_ladder(self)
        self.capture_sizes = self.capture_sizes_np.tolist()
        if hasattr(self, "drafter") and not self._tr_hybrid_active():
            from atom.utils.forward_context import request_bucket

            q_lengths = self._dspark_capture_q_buckets(self.drafter.mtp_k + 1)
            self.req_graph = {
                request_bucket(bs, q) for q in q_lengths for bs in self.capture_sizes
            }
        buckets = state_prefill_buckets(self)
        from compass.engines.atom import run

        run.refuse_other_buckets(self.config, buckets)
        logger.info(
            "no cudagraph captured: there are no weights to trace; steps "
            "dispatch on the ladder %s and prefill token-graph buckets %s.",
            self.capture_sizes,
            buckets,
        )
        return 0.0, [], 0

    def warmup_kv_cache(self) -> bool:
        """Prime nothing: False, ATOM's "a completed no-op".

        ATOM's own runs a mixed forward on the device after the KV is bound,
        to fill the allocator's cache (`warmup_mixed_cache`, upstream PR 3881).
        `EngineCore.__init__` sends it on an eager deployment, where no capture
        primes first, and waits for the reply. This runner binds no KV, holds
        no weights and runs no forward, so there is no cache to fill, and the
        base's forward would reach a model that is not there."""
        return False

    @_says_why
    @torch.inference_mode()
    def forward(self, batch: Any) -> Any:
        """Report what a step produced, without running one.

        The reply is the whole of what the scheduler learns from a step, and
        `step_output` holds the three rules that decide it: the tokens belong
        to the previous output-producing batch, the lag is counted in
        output-producing steps rather than in steps, and a batch that samples
        nothing reports its requests with no tokens. Each is wrong in a way the
        scheduler accepts without complaining, so they are stated in one place
        with their reasons rather than inlined here.

        What a replacement owes its callers. These sites broadcast this name --
        `EngineCore._process_engine_step_inner` and
        `DecodeEngineCore._process_engine_step_inner` in
        `atom/model_engine/engine_core.py`, and
        `PPEngineCoreProc._pp_head_step` (which waits and discards the reply)
        and `PPEngineCoreProc._downstream_busy_loop` in
        `atom/model_engine/pp_engine_core.py`. None of them unpacks it; the
        reply is one object, read for its attributes, and the reads are these:

        * `.req_ids`, an iterable of request ids in the batch's own order --
          `PPEngineCoreProc._pp_head_step`. That read is on the head's side of
          the transport, on what `recv_completion()` returns, not at the
          `_downstream_busy_loop` call site, which only passes the object on.
        * `.token_ids`, `.draft_token_ids`, `.is_deferred_out`, `.logprobs`
          (None or a `dict[int, float]`) -- `Scheduler.postprocess`.
        * `.get_idx(req_id)`, returning a row index or None --
          `Scheduler.postprocess`.
        * `.num_rejected[idx]` and `.num_bonus[idx]`, indexable by that row and
          castable to `int` -- `Scheduler.postprocess`.
        * `.dspark_ell`, either None or a mapping answering `.get(seq.id)` --
          `Scheduler.postprocess`.

        Picklable on top: under pipeline parallelism the last stage sends the
        object whole (`_downstream_busy_loop`) and the head reads it back
        (`_pp_head_step`), each hop through `pickle` in
        `PPStageTransport.send_completion` and `PPStageTransport.recv_completion`
        (`atom/distributed/pp_transport.py`). ATOM's own answer is a
        `ScheduledBatchOutput`; the contract a replacement has to meet is these
        reads and the pickle, not that class.

        One decorator, not the base's two. ATOM's own carries
        `torch.inference_mode`, which is kept: the body no longer raises, and
        whatever a cost model eventually evaluates here should build in the
        same context as the step it stands for. It also carries
        `with_eplb_forward_monitor`, which is not. That monitor exists to
        observe how a real forward routed tokens across experts and commits a
        load window from what it saw; a predicted step routes nothing, so the
        window would be fabricated, and acting on one can move experts on a
        device this runner owns none of. A decorator is applied while the
        class body runs, so it would also have to be imported from the engine
        at module scope, which this module does not do.
        `RapidServeModelRunner`, the other runner in this tree that declines
        to own its memory, carries the same one of the two.

        Its `compass_finish_after_s` is how far past its pull a finishing
        output comes at least: 0 s where one can leave this step's
        postprocess or the next output step's (the reply reports rows, or the
        deferred stream holds some back), else the cost backend's least
        output step (`CostBackend.least_output_step_s`). A prefill engine
        under a decode lead promises its finishing outputs from it
        (`compass.core.runtime.LPRuntime.advance_group`).

        The reply's `predicted_s` is the step's duration: this rank's batch
        priced by the installed cost backend, then its DP group target, on TP
        rank 0; the engine reads no other rank's reply, and it reports 0 s.
        Its `out_s` and `group_out` are `_group_step_seconds`'s `_out_s` and
        `_group_out`, which `clock.charge` advances after the return, and its
        `device_end` that one's `_device_end`, when the device work the step
        launched ends, which a P/D decode's write request waits for
        (`compass.engines.atom.kv.connector.forward_returned`).
        A runner with no backend refuses the step rather than report one that
        took no time. ATOM's `dummy_execution` answers with this reply too, so
        an idle DP rank's dummy batch is priced and joins the group's targets.
        Before it replies, the step's target seconds are timed as ATOM's
        `run_model` is timed on a real run, and as it brackets its model call
        for dynamic chunking (`_time_target`).
        """
        if not hasattr(batch, "produces_output"):
            # Not reachable from the engine, which only ever passes a scheduled
            # batch. Kept because it is the one shape this method cannot report
            # from, and because a refusal that did cross the worker boundary
            # would reach the parent as a bare SystemExit -- so the loud
            # failure has to happen on this side of it.
            raise RunnerRefusal(
                "a step is reported from what the scheduler scheduled, and "
                f"{type(batch).__name__} cannot say whether its batch produces "
                "output; there is nothing here to report from."
            )
        backend = _installed_backend(self)
        # Imported at call time, not at module scope: the scheduler so this
        # module stays importable where there is no driver (by the time a step
        # is reported the worker has imported the engine anyway), and the
        # parity package because, at module scope, this module may import no
        # `atom` package besides `compass.engines.atom.runner` and `compass.cost.memory`
        # (`test_only_the_binding_module_reaches_the_engine`).
        from atom.model_engine.scheduler import ScheduledBatchOutput
        from compass.engines.atom.parity import record_step

        stream = getattr(self, "_token_stream", None)
        if stream is None:
            # Built on first use rather than in an `__init__`: the base class
            # runs the whole of its own before a subclass body would get
            # control, and `self.config` is what this reads. The ids are vetted
            # against the tokenizer the frontend serves with, loaded the same
            # way.
            from atom.model_engine.llm_engine import load_tokenizer

            model = _config_field(self, "model")
            fillers = filler_token_ids(
                load_tokenizer(model, _config_field(self, "trust_remote_code")),
                _config_field(self, "eos_token_id"),
                _config_field(self, "stop_token_ids"),
            )
            if not fillers:
                raise RunnerRefusal(
                    f"the tokenizer of {model!r} has no id that is not a stop id "
                    "and decodes on its own to ASCII letters and digits, so "
                    "there is no token a predicted step can report without "
                    "ending a request or stalling its stream"
                )
            spec, draws = _config_field(self, "speculative_config"), {}
            if spec is not None:  # one seeded stream per DP rank
                draws = {
                    "rates": spec.synthetic_acceptance_rates,
                    "seed": self.config.parallel_config.data_parallel_rank,
                }
            # Whether replies lag a step is ATOM's own processor's answer, read
            # rather than re-derived: off under PP, and off on a P/D producer
            # whose model keeps recurrent state.
            stream = DeferredTokenStream(
                fillers, deferred=self.tokenID_processor.is_deferred_out, **draws
            )
            self._token_stream = stream
        tokens = stream.step(batch)
        if stream.rates and tokens["is_deferred_out"]:
            # What the last output step accepted, unknown when the scheduler built
            # this batch: ATOM's forward writes it here too (`_map_spec_status`).
            accepted = dict(zip(tokens["req_ids"], tokens["num_bonus"]))
            for i in range(batch.total_seqs_num_prefill, batch.total_seqs_num):
                if batch.req_ids[i] in accepted:
                    batch.num_bonus[i] = accepted[batch.req_ids[i]]
        mode, view = record_step(self, batch) or (None, None)
        record = getattr(self, "_parity_record", None)
        if record is not None and record.step == 1:
            # The record was just created, replacing an earlier run's; so is
            # the cost table, before this step's price can stop the run.
            _start_cost_table(self, record)
        # Opened where ATOM's `run_model` opens it, before the model call.
        chunking = getattr(self, "_dynamic_chunking", None)
        sample = chunking and chunking.start_sample(batch)
        seconds = _group_step_seconds(self, batch, backend, mode, view)
        _time_target(self, batch, sample)
        out = ScheduledBatchOutput(
            **tokens,
            predicted_s=seconds,
            group_targets=getattr(self, "_group_targets", None),
        )
        # How far past its pull this step's finishing outputs lie at least: 0
        # where one may leave this step's postprocess, or the next output
        # step's, which a DP dummy can be (rows reported now, or rows the
        # stream holds back for that step), else the backend's least output
        # step, which the next output step is charged at least
        # (`LPRuntime.advance_group`).
        held = stream.prev_batch if stream.deferred else None
        soon = bool(tokens["token_ids"]) or bool(
            held is not None and list(held.req_ids)
        )
        if not soon and getattr(self, "_least_output_s", None) is None:
            self._least_output_s = backend.least_output_step_s()
        out.compass_finish_after_s = 0.0 if soon else self._least_output_s
        # Every rank of its DP group idles, and this one holds back no rows: a
        # decode member's idle floor (`LPRuntime.advance_group`).
        out.compass_all_idle = getattr(self, "_all_idle", False) and not soon
        out.out_s = getattr(self, "_out_s", None)
        out.group_out = getattr(self, "_group_out", None)
        self._reply_launched(out, batch, seconds)
        if getattr(self, "_relaunch", None) is not None:
            # COMPASS_HOST_LAUNCH_RUN: its start, lone work and factor.
            host = self.compass_host
            out.launch_run = out.device_window[0], host.launched.ask, host.launched.z
            if host.rest is not None:
                # COMPASS_HOST_REST: whether the frame gives output, its target's
                # device end, its draft's seconds and whether it waits for that too.
                output, draft_s = batch.produces_output(), self._relaunch["draft_s"]
                out.launch_rest = output, host.target_end, draft_s, host.own_draft
        return out

    def flush_deferred_output(self) -> Any:
        """At a step that forwards nothing while a request is held for its
        in-flight tokens, the tokens this runner's stream holds back
        (`DeferredTokenStream.flush`), so the held requests finish now, as
        ATOM's do (`flush_owed_output`, upstream PR 4289). ATOM's own reads
        the copy its token processor queued, which this runner never queues:
        it would hand back nothing, and the scheduler would drop the holds and
        decode those requests one step more than a real run does. Nothing is
        priced: the step launches nothing."""
        from atom.model_engine.scheduler import ScheduledBatchOutput

        stream = getattr(self, "_token_stream", None)
        if stream is None:  # no step reported yet, so none held back
            stream = DeferredTokenStream([], self.tokenID_processor.is_deferred_out)
        return ScheduledBatchOutput(**stream.flush())


def _start_cost_table(runner: Any, record: Any) -> None:
    """Open `record`'s `dp<r>.cost.jsonl`, replacing an earlier run's, and
    write its version line; the file stays open for the run, as the record's
    own does, in `runner`'s `_cost_table`."""
    table = record.path.with_suffix(".cost.jsonl").open("w")
    table.write(json.dumps({"version": COST_TABLE_VERSION}) + "\n")
    table.flush()
    vars(runner)["_cost_table"] = table


def _time_target(runner: Any, batch: Any, sample: Any = None) -> None:
    """Time the step `_group_step_seconds` just priced through the
    `GPUForwardMetrics` ATOM's `ModelRunner` builds on `runner` with the
    device timer on: `measure` around the step's `_target_s` (its
    `StepCost.target_seconds`, under DP with its lockstep wait) on
    `PredictedEvent`s, then `poll`, so its observations, a prefill request's
    sum over its chunks included, are in the worker's file before `forward`
    replies. `measure` skips a DP dummy run and an empty batch, as on a real
    run. Nothing is timed with the timer off, on a TP rank other than 0, which
    prices nothing, or for a refused step, so a request with a refused chunk
    publishes no sum.

    `sample`, what ATOM's `DynamicChunkingWorker.start_sample` opened for
    this forward, a startup sweep forward or a sampled prefill, is finished on
    `PredictedEvent`s around the same `_target_s`: 0 ms on a step with none,
    which the calibrator drops and a TP rank other than 0 fits and discards."""
    metrics = getattr(runner, "gpu_forward_metrics", None)
    target_s = vars(runner).pop("_target_s", None)
    timed_s = vars(runner).setdefault("_timed_s", 0.0)
    start = PredictedEvent(runner)
    start.record()
    if target_s is not None and metrics is None:
        runner._timed_s = timed_s + target_s
    elif target_s is not None:
        # In place of ATOM's factory, whose `torch.cuda.Event` times a device.
        metrics.event_factory = partial(PredictedEvent, runner)
        with metrics.measure(batch):
            runner._timed_s = timed_s + target_s
        metrics.poll()
    if sample is not None:
        end = PredictedEvent(runner)
        runner._dynamic_chunking.finish_sample(sample._replace(start=start, end=end))


#: Set to N (opt-in; unset or 0: off), the engine's KV pool is N blocks, the real
#: record's, in place of the count its readings size, which may only be lower
#: (`CompassModelRunner.get_num_blocks`): MiniMax-M3.1's P sized 122,863 against
#: the record's 113,530 (#3720).
KV_BLOCKS = "COMPASS_KV_BLOCKS"


#: A file of a real record's stalled forwards and whole-group pauses a simulated
#: run replays (`replayed_stall`), as `python -m compass.tools.validate.stalls RUN OUT` writes it.
REPLAY_STALLS = "COMPASS_REPLAY_STALLS"


def replayed_stall(runner: Any, view: Any, host: Any) -> float:
    """The seconds of `REPLAY_STALLS`' stalls this rank's step `view` replays:
    every one of this DP rank's stalls whose time, from the run's first
    forward, the engine clock (`host.now`) has reached and no earlier step
    replayed. A launch stall waits for a step that prefills, as it stalled a
    prefill's launch; a whole-group pause (``any_step``) takes this rank's next
    step of any kind, a dummy run's too, as it stopped the device whatever
    it ran. A what-if that attributes a simulated run's error to the real
    run's stalls, not a price: 0 s unset, with no clock, or with none due."""
    path = os.environ.get(REPLAY_STALLS)
    now = getattr(host, "now", None)
    if not path or now is None or view is None:
        return 0.0
    state = vars(runner).get("_replay_stalls")
    if state is None:
        with open(path) as f:
            stalls = json.load(f)["stalls"]
        rank = view.dp_rank or 0
        mine = [s for s in stalls if s["rank"] == rank]
        launch, pauses = (
            collections.deque(
                sorted(
                    (s["t_s"], s["seconds"])
                    for s in mine
                    if bool(s.get("any_step")) == any_step
                )
            )
            for any_step in (False, True)
        )
        state = vars(runner)["_replay_stalls"] = (now(), launch, pauses)
    first, launch, pauses = state
    seconds, at = 0.0, now() - first
    due = [pauses] + [launch] * (not all(r.decode for r in view.requests))
    for pending in due:
        while pending and pending[0][0] <= at:
            seconds += pending.popleft()[1]
    return seconds


def launch_stall(runner: Any, view: Any, host: Any) -> float:
    """The launch stall this rank's step `view` charges from its host laws'
    `step_labels.STALLS` (`HostDeviceRecurrence.stalls`): a forward holding a
    prefill row, not a DP dummy, on a launch path (`HostDeviceRecurrence.path`)
    the stalls name, the first of its `step_labels.first_launch_key` on that
    path on this runner (one process, so its set starts empty at each
    deployment), costs the path's ``first_s``; any other forward, none.
    Added to the step's device time where `replayed_stall` adds a replayed
    one, it holds the DP group's `all_reduce(MAX)`, as a real group's MoE
    collectives wait on a rank whose host was late issuing its kernels. It
    draws nothing at random: a run's charges follow from its own forwards.
    Stalls counted on `step_labels.FLYDSL_KEY` charge each new FlyDSL build
    instead (`first_compiles`)."""
    from compass.pricing.step.step_labels import FLYDSL_KEY, first_launch_key

    stalls = getattr(host, "stalls", None)
    if not stalls or view is None or view.dp_dummy or not view.prefill:
        return 0.0
    path = host.path(view)
    got = stalls.get(path)
    if got is None:
        return 0.0
    if got["key"] == FLYDSL_KEY:
        return first_compiles(runner, view, got)
    seen = vars(runner).setdefault("_launched_shapes", set())
    key = (path, first_launch_key(view.requests))
    if key in seen:
        return 0.0
    seen.add(key)
    return got["first_s"]


#: The step-linear prefill terms of a rank's attention over its rows' cached
#: history (`step_linear`'s query_cached, history and query_square columns).
HISTORY_TERMS = frozenset(
    {"prefill.query_cached", "prefill.history", "prefill.query_square"}
)


def phase_wait(terms: Any, group: Any, backend: Any) -> float:
    """The seconds this rank's prefill step waits, beyond its own price, for its
    DP group's longest phases.

    The group's `all_reduce(MAX)` prices a lockstep step as its slowest rank's
    own sum. A real group waits at every layer's collectives, and the layers
    differ in how much of their time is attention over the rows' cached
    history: where one rank holds the group's longest history attention and
    another its largest rest (new tokens, rows), the step runs for about the
    longest history attention plus the largest rest, more than either rank's
    sum. So each rank adds, for each phase its step waits on, a share of (the
    group's largest seconds of that phase - its own), every phase in one
    `all_reduce(MAX)` on `group`; at a share of 1 the group's max is then the
    longest of each phase plus the largest rest:

    - ``COMPASS_PREFILL_PHASE_MAX=k`` (unset or 0: off), at the share ``k``, the
      history attention the law's prefill vector prices (`HISTORY_TERMS`);
    - where the law of `backend` holds an eager vector, in full, the history
      attention and the output tail that vector prices
      (`step_linear.EAGER_TERMS`), as `step_linear.eager_waits` counts them
      where one process holds every rank's price.

    `terms` are the rank's target terms (none for a refused step); `group` the
    DP group of a step some rank prefills, or None, which waits on nothing.
    Every rank of the group calls it at the same steps.

    #752 cell A v2 DPA4 (U4c law, priced on its records): prefill groups'
    label/price - 1 grows with this premium, (phase - max)/max, on the
    calibration records (+4.2% at 2-5%, +9.1% at 5-10%) and the targets alike
    (c128: +0.4% under 0.5%, +2.5% at 2-5%, +10.4% over 10%); least squares
    on the calibration records alone gives k = 1.04.
    """
    k = float(os.environ.get("COMPASS_PREFILL_PHASE_MAX") or 0)
    phases = [(k, HISTORY_TERMS)] if k > 0 else []
    prefill = getattr(getattr(backend, "law", None), "prefill", None)
    if getattr(prefill, "eager", None) is not None:
        from compass.pricing.step.step_linear import EAGER_TERMS

        phases += [(1.0, names) for names in EAGER_TERMS]
    if group is None or not phases:
        return 0.0
    own = [sum(t.seconds for t in terms if t.name in names) for _, names in phases]
    top = torch.tensor(own, dtype=torch.float64)
    torch.distributed.all_reduce(top, torch.distributed.ReduceOp.MAX, group)
    longest = top.tolist()
    return sum(k * (most - s) for (k, _), most, s in zip(phases, longest, own))


def exchange_wait(segments: Any, group: Any, view: Any) -> tuple[float, str | None]:
    """The seconds this rank's op-level prefill step waits, beyond its own
    price, where its DP group meets at each of its exchanges
    (`cost.exchange_waits`, the lockstep Ruling); or 0 and why the group
    refuses the step, every rank alike.

    `segments` are the rank's (`StepCost.segments`, none for a refused step),
    `group` the DP group of a step some rank prefills, or None, which waits on
    nothing; `view` says whether the rank is a dummy and whether some rank of
    the group finishes a prompt (`BatchView.group_tail`).
    Every rank's segments reach every rank in one `all_gather` on `group`, so
    each prices the group as `run_accuracy` does. Every rank of the group
    calls it at the same steps."""
    from compass.cost.cost import SEGMENTS, GroupRefused, exchange_waits

    if group is None:
        return 0.0, None
    row = np.zeros(SEGMENTS + 2)
    stated = len(segments) if len(segments) <= SEGMENTS else 0
    # one row of `shm_collectives.ROW` bytes: its count, then its flags
    dummy, tail = (bool(getattr(view, k, False)) for k in ("dp_dummy", "group_tail"))
    row[:2] = stated, dummy + 2 * tail
    row[2 : 2 + stated] = segments[:stated]
    rows = shm_collectives.gathered(group, row, np.float64)
    if rows is None:  # on gloo
        t = torch.tensor(row, dtype=torch.float64)
        got = [torch.empty_like(t) for _ in range(group.size())]
        torch.distributed.all_gather(got, t, group)
        rows = torch.stack(got).numpy()
    each = {r: tuple(x[2 : 2 + int(x[0])]) for r, x in enumerate(rows)}
    idle = {r for r, x in enumerate(rows) if int(x[1]) & 1}
    try:
        waits = exchange_waits(each, idle, any(int(x[1]) & 2 for x in rows))
    except GroupRefused as why:
        return 0.0, f"exchange waits: {why}"
    return waits[group.rank()], None


def _engine_queue(runner: Any, batch: Any, mode: Any, host: Any) -> int | None:
    """The engine's queue before `batch` (`step_labels.queue_depths`), which a
    `HostDeviceRecurrence` law's queue column prices, or `host_rest.HOST_REST`'s
    law on the head; None when no law reads
    one, or when some batch of the step carries no ``compass_arrived`` (a run
    without ``COMPASS_HOST_QUEUE=1``, `run.engine_loop`), whose forwards a
    queue column then refuses. Each rank counts its own part
    (`step_labels.QueueDepth`: the arrivals its scheduler had taken less the
    requests its earlier batches named; a dummy's, as at its last batch);
    under DP the group sums them, every rank in one all_reduce, since the
    queue is the engine's: the API server hands each request to one rank."""
    if not isinstance(host, HostDeviceRecurrence):
        return None
    if not (host.queue_columns() or host.prices_head()):
        return None
    from compass.engines.atom.runner.projection import dp_group, is_dummy
    from compass.pricing.step.step_labels import QueueDepth

    depth = vars(runner).setdefault("_queue_depth", QueueDepth())
    arrived = getattr(batch, "compass_arrived", None)
    if is_dummy(batch):
        own, unstamped = depth.at(None), 0
    else:
        own = depth.at(arrived, batch.req_ids, batch.is_final_chunk)
        unstamped = int(arrived is None)
    if mode.sync is not None and len(mode.sync.scheduled_tokens_per_dp_rank) > 1:
        t = torch.tensor([own, unstamped], dtype=torch.float64)
        torch.distributed.all_reduce(t, torch.distributed.ReduceOp.SUM, dp_group())
        own, unstamped = (round(v) for v in t.tolist())
    return None if unstamped else own


def _group_parked(runner: Any, mode: Any, host: Any) -> int | None:
    """The tokens of the offload-tier loads this step's DP group parked, which a
    `HostDeviceRecurrence` whose `admit` prices them adds to the `E` of a
    forward that admits (`step_labels.group_parked`): this rank's, handed to
    its worker since its last priced step (`OffloadDecisions`), taken here;
    under DP the group's largest, every rank in one all_reduce, since every
    rank waits at the prefill delayer's all_reduce for the slowest rank's
    parks. None when the host prices no parks."""
    if not isinstance(host, HostDeviceRecurrence) or not host.prices_parks():
        return None
    own = int(vars(runner).pop("_compass_parked", 0))
    if mode.sync is not None and len(mode.sync.scheduled_tokens_per_dp_rank) > 1:
        from compass.engines.atom.runner.projection import dp_group

        t = torch.tensor([own], dtype=torch.float64)
        torch.distributed.all_reduce(t, torch.distributed.ReduceOp.MAX, dp_group())
        own = round(t.item())
    return own


def _save_poll_q(runner: Any, batch: Any, host: Any) -> float | None:
    """`step_labels.SAVE_POLL_COLUMN`'s value for this step, as
    `step_labels.save_poll_q` reads a record: the squares of the tokens of the
    Store saves this rank handed out with its two previous forwards (dummies
    too), summed, in 1e9 tokens^2. A save's tokens are its request's context
    through the forward it went out with (this runner's batches' context
    lengths) less those already saved (`OffloadDecisions`). None when the host
    prices no such column."""
    if not isinstance(host, HostDeviceRecurrence) or not host.prices_save_poll():
        return None
    from compass.engines.atom.runner.projection import is_dummy

    context = vars(runner).setdefault("_save_context", {})
    if not is_dummy(batch):
        for r, c in zip(batch.req_ids, batch.context_lens):
            context[r] = int(c)
    saves = vars(runner).pop("_compass_saves", [])
    q = sum(max(0, context.get(r, 0) - saved) ** 2 for r, saved in saves) / 1e9
    previous = vars(runner).setdefault("_save_q", collections.deque(maxlen=2))
    value = float(sum(previous))
    previous.append(q)
    return value


def _copy_contention(
    runner: Any, backend: Any, batch: Any, view: Any, cost: Any, entered
) -> tuple[float, dict | None]:
    """The seconds this rank's forward pays for the copies its GPU moves while
    it runs, and their bytes per kind, under a step law whose prefill vector
    states ``copy_contention`` (`copy_contention`); ``(0.0, None)`` under one
    that does not. Its window runs from the forward's entry, `entered`, for
    the step law's own price of it (its prefill vector's terms,
    `copy_contention.PREFILL_TERMS`), over the copies the engine handed it
    (the batch's ``compass_copies``, none when it handed none); a DP dummy and
    a decode step pay none. A law pricing a kind `copy_contention.RUN_ENV`
    does not track, so its engine hands no such copy, is refused, as is a
    forward with no clock."""
    from compass.pricing.step import copy_contention

    rates = getattr(getattr(backend, "law", None), "copy_contention", None)
    if not rates:
        return 0.0, None
    if untracked := sorted(set(rates) - set(copy_contention.run_kinds())):
        raise RunnerRefusal(
            f"the step law prices the copy contention of {', '.join(untracked)}, "
            f"which this run's engines do not track: set {copy_contention.RUN_ENV}"
            f"={','.join(rates)}"
        )
    from compass.engines.atom.runner.projection import is_dummy

    if is_dummy(batch) or view is None or not view.prefill or view.dp_dummy:
        return 0.0, {}
    if entered is None:
        raise RunnerRefusal(
            "copy contention prices a forward's copies over its window from its "
            "entry, and this runner has no clock (a compass_host's now)"
        )
    window = sum(
        t.seconds
        for t in cost.terms
        if t.name.startswith(copy_contention.PREFILL_TERMS)
    )
    tp = int(_config_field(runner, "tensor_parallel_size") or 1)
    copies = getattr(batch, "compass_copies", None) or ()
    return copy_contention.rank_seconds(rates, copies, entered, window, tp)


def first_compiles(runner: Any, view: Any, got: dict) -> float:
    """What this rank's prefill forward `view` charges under a host entry's
    `step_labels.FLYDSL_KEY` stalls `got`: each FlyDSL ``(family,
    signature)`` it builds that this runner, one process, has not built yet
    (`flydsl_signature.signatures` under the entry's ``selector``; the set
    starts at what ATOM's start-up warmup builds, `flydsl_signature.warmed`,
    with a seed file's builds, `flydsl_signature.SEED_ENV`, at each
    deployment) costs its family's ``first_s``, and joins the set.
    Each pipeline stage is its own runner, so each builds, and is charged,
    its own. Nothing is drawn: aiter's choice decides which forwards build."""
    from compass.cost import flydsl_signature

    selector = flydsl_signature.Selector.of_entry(got["selector"])
    seen = vars(runner).get("_built_signatures")
    if seen is None:
        seen = set(flydsl_signature.warmed(selector))
        if path := os.environ.get(flydsl_signature.SEED_ENV):
            # The record's earlier points' builds (`flydsl_signature.seed`).
            seen |= flydsl_signature.read_seed(path, selector)
        vars(runner)["_built_signatures"] = seen
    new = [x for x in flydsl_signature.signatures(selector, view.requests) if x not in seen]
    seen.update(new)
    return sum(got["first_s"][f] for f, _ in new)


def _refuse_other_stage(runner: Any, backend: CostBackend) -> None:
    """Refuse `backend` on a pipeline stage unless it prices this stage's own
    layers: it states the `stage_share` it prices, or the `stage` it prices,
    ``(rank, stages)``, as this runner's."""
    pp = int(_config_field(runner, "pipeline_parallel_size") or 1)
    stage = getattr(backend, "stage", None)
    if pp > 1 and getattr(backend, "stage_share", None) is None and stage is None:
        # A fallback states the share of the backend it asks first.
        whole = getattr(backend, "first", backend)
        raise RunnerRefusal(
            "this runner is one stage of a pipeline and runs only its own "
            f"layers, but {type(whole).__name__} prices a whole step; charging "
            "each stage the whole model would count it once per stage"
        )
    here = stage and (runner.config.parallel_config.pipeline_parallel_rank, pp)
    if stage != here:
        raise RunnerRefusal(
            f"this runner is pipeline stage {here[0]} of {pp}, and "
            f"{type(backend).__name__} prices stage {stage[0]} of {stage[1]}"
        )


def _step_cost(runner: Any, backend: CostBackend, batch: Any, view: Any) -> Any:
    """`backend`'s price of `view`, `batch`'s, as this runner charges the step:
    no draft terms on a pipeline stage before the last, where ATOM builds no
    drafter; under a speculative config, `CostRefused` for a price with none
    that the step owes (`_group_step_seconds`)."""
    from compass.cost.cost import (
        DP_DUMMY_NO_DRAFT,
        EAGER_DP_DUMMY,
        IDLE_DP_GROUP,
        StepCost,
    )
    from compass.cost.resolver import CostRefused, Refusal

    cost = backend.price(view)
    pp = int(_config_field(runner, "pipeline_parallel_size") or 1)
    # ATOM builds the drafter on the last pipeline stage alone.
    drafts = pp == 1 or runner.config.parallel_config.pipeline_parallel_rank == pp - 1
    if not drafts:
        cost = StepCost(cost.terms, cost.treatments, segments=cost.segments)
    spec = getattr(runner.config, "speculative_config", None)
    draftless = {EAGER_DP_DUMMY, IDLE_DP_GROUP, DP_DUMMY_NO_DRAFT}
    dummy = draftless & set(cost.treatments)
    # A draft whose work on this step is only its draft-KV pass (a producer's output prefill under a draft law
    # with output_prefill_kv, step_linear's module text) is priced among the target's terms, as `draft.` terms,
    # and states no draft_terms: that is a priced draft, not a missing one.
    in_kv = any(t.name.startswith("draft.") for t in cost.terms)
    # A pipeline stage that runs no drafter (`StepLinearLaw.no_drafter`, under the law's draft_stage) prices
    # no draft, and none is missing.
    bare = getattr(getattr(backend, "law", None), "no_drafter", False)
    if spec and drafts and not cost.draft_terms and not in_kv and not dummy and not bare:
        name = type(backend).__name__
        raise CostRefused(batch, [Refusal(name, "prices no draft")])
    return cost


def _cost_refusal(refusal: Any) -> str:
    """A `CostRefused`'s reason as a refused step states it: ``cost:`` and
    what each source said."""
    said = "; ".join(f"{r.source}: {r.reason}" for r in refusal.declined)
    return f"cost:{said or 'no cost source was consulted'}"


def _group_step_seconds(
    runner: Any,
    batch: Any,
    backend: CostBackend,
    mode: Any = None,
    view: Any = None,
) -> float:
    """This rank's step priced from its own batch, then its DP group target.

    Only TP rank 0 prices; any other TP rank of the engine charges 0 s.

    `mode` is the step's `ForwardMode` when the step record already settled
    it; without one it is settled here, which runs the DP collective; `view`,
    the `BatchView` the record built from it, is priced in place of a new one.
    Under DP the group then sums its dummy forwards (`projection.dummy_ranks`),
    which the view states as its `group_dummies`. With a `compass_host` the
    view also states its `prefill_duty`: the runner's `shape.PrefillDuty`
    (`_prefill_duty`) at the engine's clock on the forward's entry, over its
    earlier forwards, each from that entry to its return, `group_s` later, and
    a prefill forward when its group prefills at its step (on one rank, when
    it prefills); with none it states no duty, which a law pricing it refuses.

    In a run, `compass_host` composes the price, the target's device seconds
    and then the draft's (`StepCost.target_seconds`, `draft_seconds`), with
    host time; a `HostDeviceRecurrence`, unless its `admit` is
    `ADMISSION_IN_E`, reads the batch's
    `compass_admitted`, set here first (`admitted`, over the requests this
    runner has seen), and one under MTP its `compass_status_deferred`
    (`status_deferred`).
    Under DP, a `HostDeviceRecurrence`'s device end, and its output mark
    (the device end, or with MTP or a draft the target end), are replaced by
    the group's latest, an `all_reduce(MAX)` standing in
    for a real forward's cross-rank collectives, and every rank leaves at its
    own charge. With no
    `compass_host`, a rank with output, not the DP dummy, leaves at the group's
    max, any other at its own seconds. `_device_end` is the end of the device
    work the forward launched, `HostDeviceRecurrence.ends`' last, the group's
    latest under DP, or None with no `HostDeviceRecurrence`. `_group_targets` holds all,
    by rank, or None with one rank. `_out_s` is the host's ``out_s`` for this
    step, the seconds from its return to the engine's next input pull, or
    None; `_group_out` holds each rank's target plus its ``out_s``, for the
    ranks with one, or None. `_target_s` is the step's `target_seconds`, or
    None for a refused step; under DP with a `HostDeviceRecurrence`, plus the
    rank's lockstep wait, from its own target end to the group's latest, which
    the same `all_reduce(MAX)` gives: a real rank's device events span that
    wait at its forward's collectives (`GPUForwardMetrics.steps`). In an
    op-graph run, the group's first rank, or a rank of no group, adds to
    `_waited` the wall seconds of the step's price the group waited on: the
    lookups and the rest of the price (`WALLS`) of the rank whose sum of the
    two is largest.

    A pipeline stage runs only its own layers, so it is refused unless its
    backend states the `stage_share` it prices, or the `stage` it prices,
    ``(rank, stages)``, as this runner's; any other backend prices the whole
    step, and every stage would charge the whole model. A forward of
    ATOM's dynamic-chunking sweep (`_sweeping`) runs no attention, so its view
    `skips_attention`, and it is refused unless its backend
    `reads_skips_attention`. It runs at startup, before the engine's window,
    so it is charged to no `compass_host`. A fallback states the share of the
    backend it asks first, and is refused naming it.

    A step the cost backend refuses charges no device time on this rank, its
    answered terms included, and still counts as a priced step; its reason,
    ``cost:`` and what each source said, joins the refusals the summary reads.
    With `compass_abort` set it raises instead, which ends the worker. Under
    a speculative config, a step whose price holds no `draft_terms` is
    refused the same way, since the drafter runs after every target forward,
    unless it is priced under the `eager DP dummy` treatment, whose 0 s the
    group's max already covers, or `cost.DP_DUMMY_NO_DRAFT`'s, a dummy that
    runs no draft. ATOM builds the drafter on the last pipeline stage alone,
    so an earlier stage needs no draft term and charges none its price holds.
    Where the host laws hold `cost.IDLE_GROUP_PERIOD` (`HostDeviceRecurrence`'s
    `idle_period`), an idle-group dummy's batch carries it as
    ``compass_idle_period``, which the recurrence prices in place of its laws.
    A forward `compass_host` refuses takes the same path, charged with each
    segment it named at 0; a step both refuse has one reason.

    On the rank that keeps the parity record, each step also appends its cost
    line, flushed, to `dp<r>.cost.jsonl` beside it: the record's `step`;
    `t_s`, the engine's clock at the forward's entry, read through the
    `compass_host`'s `now`, or None without one, so the forward runs from
    `t_s` to `t_s` plus `group_s`, which it returns; with a
    `compass_host` that reports them, each of `HOST_SEGMENTS` and
    `MTP_SEGMENT` and `PP_RECV_SEGMENT`, the part of `W_launch` before a
    later stage's receive, in seconds, each 0.0 where the law has none, and `skipped`,
    those its `skip` charged as 0; `device_s` and `draft_s`, the backend's
    target and draft price, the target's with any `replayed_stall`, which
    ``replayed_stall_s`` then states, and any `phase_wait`, which
    ``phase_wait_s`` states, and with any `launch_stall`, which
    ``launch_stall_s`` states, and with any copy contention
    (`_copy_contention`), which ``copy_contention_s`` states beside
    ``copy_bytes``, its bytes per kind, wherever the law prices it;
    `charge_s`, those composed with host time (their sum with no host);
    `group_s`, its DP group target; `terms`, each one's `name`, `seconds`
    and its provenance's `method`, `validated` and `source`, the target's
    then the draft's; `target_terms`, how many of them are the target's;
    `refused`, the ``cost:`` reason or None; and under ``COST_WINDOW_ENV=1``,
    `window`, the forward's launch and device run where it has one. A forward
    whose launch the engine's clock runs has its line from `compass_relaunch`,
    with `launch_run` and `host_rest`. Above them, `forward` starts the file with
    `{"version": COST_TABLE_VERSION}` as the record starts, replacing an
    earlier run's file, and keeps it open in `_cost_table` for the run.
    """
    from compass.engines.atom.runner.projection import (
        batch_view,
        dp_group,
        dummy_ranks,
        forward_mode,
    )

    if runner.rank != 0:
        # The engine reads TP rank 0's reply only, and the other ranks'
        # collectives are inside the step that rank prices.
        return 0.0
    _refuse_other_stage(runner, backend)
    sweeping = vars(runner).get("_sweeping", False)
    if sweeping and not getattr(backend, "reads_skips_attention", False):
        raise RunnerRefusal(
            "--enable-dynamic-chunking fits its chunk overhead to a startup "
            "sweep of dummy prefills, which run no attention, and "
            f"{type(backend).__name__} prices no forward without attention"
        )
    from compass.cost.cost import IDLE_DP_GROUP, ProvenanceMix, fold_seconds, idle_group
    from compass.cost.resolver import CostRefused
    from compass.cost.shape import PrefillDuty

    if mode is None:
        mode = forward_mode(batch, runner)
    # Whether every rank of its DP group runs this step as a dummy (`idle_group`).
    vars(runner)["_all_idle"] = False
    # Built on a runner's first step only, as `setdefault` would build one each step.
    mix = vars(runner).get("_priced") or vars(runner).setdefault(
        "_priced", ProvenanceMix()
    )
    terms, target_terms, refused = (), 0, None
    host = None if sweeping else getattr(runner, "compass_host", None)
    recurrence = isinstance(host, HostDeviceRecurrence)
    period = host.idle_period if recurrence else None
    if period is not None:
        # Set on each step's batch (a dummy batch may be reused): only an
        # idle-group dummy's price below states it.
        batch.compass_idle_period = None
    if recurrence and (host.admit != ADMISSION_IN_E or host.prices_head()):
        # A block-table entry holds a block's tokens on each DCP rank.
        entry = _config_field(runner, "kv_cache_block_size") * _config_field(
            runner, "decode_context_parallel_size"
        )
        seen = vars(runner).setdefault("_admitted", set())
        batch.compass_admitted = admitted(batch, seen, entry)
    dummies = dummy_ranks(batch, mode)
    queue = _engine_queue(runner, batch, mode, host)
    parked = _group_parked(runner, mode, host)
    if parked is not None:
        batch.compass_parked = parked
    save_q = _save_poll_q(runner, batch, host)
    clock = getattr(host, "now", None)
    entered = None if clock is None else clock()
    duty = vars(runner).get("_prefill_duty") or vars(runner).setdefault(
        "_prefill_duty", PrefillDuty()
    )
    lazy = vars(runner).get("compass_lazy", {})
    walls = [lazy.get(k, 0) for k in WALLS]
    try:
        stated = {}  # what the record's view, or a new one, does not state yet
        if view is None:
            view = batch_view(batch, mode, runner, dummies)
        elif view.dp_rank is not None:
            stated["group_dummies"] = dummies
        if entered is not None:
            stated["prefill_duty"] = duty.at(entered)
        if sweeping:
            stated["skips_attention"] = True
        if stated:
            view = dataclasses.replace(view, **stated)
        if mode.sync is not None:
            width = len(mode.sync.scheduled_tokens_per_dp_rank)
            vars(runner)["_all_idle"] = idle_group(view, width)
        if isinstance(host, HostDeviceRecurrence):
            batch.compass_launch = host.predicted(view)
            if queue is not None:
                # The engine's queue before this batch (`_engine_queue`) at
                # each queue column's saturation; none stamped, the column
                # stays missing and the forward is refused.
                batch.compass_queue = queue
                batch.compass_launch = {
                    **batch.compass_launch,
                    **{c: min(queue, n) for c, n in host.queue_columns().items()},
                }
            if save_q is not None:
                from compass.pricing.step.step_labels import SAVE_POLL_COLUMN

                batch.compass_launch = {
                    **batch.compass_launch,
                    SAVE_POLL_COLUMN: save_q,
                }
            batch.compass_path = host.path(view)
            batch.compass_dummy = bool(view.dp_dummy and view.prefill)
            if host.mtp:
                batch.compass_status_deferred = status_deferred(
                    runner.attn_metadata_builder, batch, mode
                )
            if host.queued and host.mtp and view.decode and not view.prefill:
                # `step_labels.DECODE_QUEUED`: the decode's device gap at its rung.
                batch.compass_queued_s = host.queued.get(view.graph_rows, 0.0)
        cost = _step_cost(runner, backend, batch, view)
        if period is not None and IDLE_DP_GROUP in cost.treatments:
            # `cost.IDLE_GROUP_PERIOD`: the step's whole period, its loop
            # after the device time, asking the host laws for nothing.
            batch.compass_idle_period = period
    except CostRefused as refusal:
        if getattr(runner, "compass_abort", False):
            raise
        mix.steps += 1
        refused = _cost_refusal(refusal)
        device_s = draft_s = 0.0
    else:
        mix.record(cost)
        device_s, draft_s = cost.target_seconds, cost.draft_seconds
        terms, target_terms = (*cost.terms, *cost.draft_terms), len(cost.terms)
    stall_s = 0.0 if refused else replayed_stall(runner, view, host)
    first_s = 0.0 if refused else launch_stall(runner, view, host)
    device_s += stall_s + first_s
    lookup_s, price_s = (lazy.get(k, 0) - w for k, w in zip(WALLS, walls))
    pricing_s = price_s - lookup_s
    # `decide` returns the collective's rows for a group of one too.
    many = mode.sync is not None and len(mode.sync.scheduled_tokens_per_dp_rank) > 1
    group = dp_group() if many else None
    # A prefilling group's history attention, output tail and rest wait at
    # different collectives (`phase_wait`); an op-level one at each of its
    # exchanges (`exchange_wait`).
    prefilling = many and not mode.running_tokens_are_unified
    if getattr(backend, "granularity", None) is Granularity.OP:
        segments = () if refused else cost.segments
        phase_s, why = exchange_wait(segments, group if prefilling else None, view)
        if why:
            refused = (f"{refused}; " if refused else "cost:") + why
    else:
        target = terms[:target_terms]
        phase_s = phase_wait(target, group if prefilling else None, backend)
    device_s += phase_s
    copy_s, copy_bytes = 0.0, None
    if not refused:
        copy_s, copy_bytes = _copy_contention(
            runner, backend, batch, view, cost, entered
        )
    device_s += copy_s
    charge = getattr(host, "charge", None)
    if group is not None and isinstance(host, HostDeviceRecurrence):

        def charge(batch, device_s, draft_s, refuse=True):
            end = host.device_end(batch, device_s, draft_s, refuse)
            # The output end: the device end, or with MTP or a draft the target end.
            mark = host.target_end if host.mtp or draft_s else end
            own = host.target_end
            rows = shm_collectives.gathered(group, (end, mark, own), np.float64)
            got = None if rows is None else shm_collectives.maxed(rows)
            if got is None:  # on gloo, or redone there
                t = torch.tensor([end, mark, own], dtype=torch.float64)
                torch.distributed.all_reduce(t, torch.distributed.ReduceOp.MAX, group)
                got = t.tolist()
            end, mark, last = got
            # A real rank's target waits at its collectives for the group's last.
            vars(runner)["_lockstep_s"] = last - own
            return host.release(end, mark)

    # COMPASS_HOST_LAUNCH_RUN: what `compass_relaunch` prices this forward again
    # from once its launch has run; a price changes `ends` alone in place.
    vars(runner).pop("_relaunch", None)
    relaunch = None
    runs = recurrence and host.launch_run is not None
    if runs and hasattr(batch, "compass_launch_run"):
        relaunch = {
            "state": {**vars(host), "ends": host.ends.copy()},
            "duty": (duty.duty, duty.time),
            "batch": batch,
            "device_s": device_s,
            "draft_s": draft_s,
            "called": entered,
        }
    try:
        total = fold_seconds((device_s, draft_s))
        charge_s = total if host is None else charge(batch, device_s, draft_s)
    except CostRefused as refusal:
        if getattr(runner, "compass_abort", False):
            raise
        said = "; ".join(f"{r.source}: {r.reason}" for r in refusal.declined)
        refused = (f"{refused}; " if refused else "cost:") + said
        charge_s = charge(batch, device_s, draft_s, refuse=False)
    if refused:
        vars(runner).setdefault("_refused_commands", []).append(refused)
    elif relaunch is not None and host.launched.ask is not None:
        vars(runner)["_relaunch"] = relaunch
    _keep_launched(runner, host)
    group_s, targets, pulls = charge_s, None, None
    out_s = getattr(host, "out_s", None)
    waited = lookup_s, pricing_s
    if group is not None:
        # A dummy, flagged or (since ROCm/ATOM main b7b5ec3f2) empty, waits on
        # no output of its own (`projection.is_dummy`).
        dummy = batch.is_dummy_run or not batch.total_seqs_num
        waits = host is None and batch.produces_output() and not dummy
        out = math.nan if out_s is None else out_s
        mine = [charge_s, waits, out, lookup_s, pricing_s]
        rows = shm_collectives.gathered(group, mine, np.float64)
        if rows is None:  # on gloo
            mine = torch.tensor(mine, dtype=torch.float64)
            rows = [torch.empty_like(mine) for _ in range(group.size())]
            torch.distributed.all_gather(rows, mine, group=group)
        rows = [r.tolist() for r in rows]
        top = max(s for s, *_ in rows)
        targets = tuple(top if w else s for s, w, *_ in rows)
        ends = zip(targets, (o for _, _, o, *_ in rows))
        pulls = tuple(t + o for t, o in ends if not math.isnan(o)) or None
        group_s = targets[group.rank()]
        # The group leaves the gather when its slowest rank to price arrives.
        waited = max((r[3:] for r in rows), key=sum)
    if entered is not None:
        prefilled = (
            not mode.running_tokens_are_unified
            if many
            else bool(batch.total_seqs_num_prefill)
        )
        duty.add(entered, entered + group_s, prefilled)
    # An op-graph run's group waits, kept once: on its first rank.
    if lazy and (group is None or group.rank() == 0):
        kept = vars(runner).setdefault("_waited", [0.0, 0.0])
        kept[:] = [k + w for k, w in zip(kept, waited)]
    vars(runner)["_group_targets"] = targets
    vars(runner)["_out_s"], vars(runner)["_group_out"] = out_s, pulls
    lockstep_s = vars(runner).pop("_lockstep_s", 0.0)
    vars(runner)["_target_s"] = None if refused else device_s + lockstep_s
    record = getattr(runner, "_parity_record", None)
    if record is None:
        return group_s
    step = record.step - 1  # the step `record_step` just recorded
    priced = {
        "device_s": device_s,
        "draft_s": draft_s,
        **({"replayed_stall_s": stall_s} if stall_s else {}),
        **({"phase_wait_s": phase_s} if phase_s else {}),
        **({"launch_stall_s": first_s} if first_s else {}),
        # Under a law pricing copy contention (`_copy_contention`).
        **(
            {"copy_contention_s": copy_s, "copy_bytes": copy_bytes}
            if copy_bytes is not None
            else {}
        ),
        # The engine queue a law's queue column priced it at (`_engine_queue`).
        **({"queue": queue} if queue is not None else {}),
    }
    tail = {"target_terms": target_terms, "refused": refused}
    line = partial(_write_cost_line, runner, host, step, priced, terms, tail)
    if "_relaunch" in vars(runner):  # `compass_relaunch` writes it
        relaunch["line"] = line
    else:
        line(charge_s, group_s)
    return group_s


def _keep_launched(runner: Any, host: Any) -> None:
    """Keep on `runner`, for the forward's reply (`_reply_launched`), what follows
    from the launch of the forward `host` just priced."""
    from compass.engines.atom.kv import stage_stream

    recurrence = isinstance(host, HostDeviceRecurrence)
    # The end of the device work this forward launched, the group's latest
    # under DP; None with no recurrence, whose forward returns at its end.
    vars(runner)["_device_end"] = host.ends[-1] if recurrence else None
    # Its launch and device run (`HostDeviceRecurrence.window`), None with no
    # recurrence: a stage serving its KV writes queues them on it.
    vars(runner)["_device_window"] = host.window if recurrence else None
    if recurrence and stage_stream.launched_queue():
        # COMPASS_STORE_LAUNCHED_QUEUE=1 (`stage_stream.LAUNCHED_ENV`): its
        # target's device end, which bounds what its launch queues (a drafter's
        # passes are queued after it).
        vars(runner)["_device_target"] = host.target_end
    if recurrence and getattr(host, "ipc_holds", None) is not None:
        # COMPASS_PP_IPC_HOLD=1: its holds and its stage's lists after them.
        vars(runner)["_ipc_hold"] = (tuple(host.ipc_holds), host.ipc_hold_lists)
    elif "_ipc_hold" in vars(runner):
        del vars(runner)["_ipc_hold"]
    if recurrence and getattr(host, "kernels_end", None) is not None:
        # COMPASS_PP_IPC_HOLD_KEND=1: its kernel-launch end.
        vars(runner)["_device_kend"] = host.kernels_end
    elif "_device_kend" in vars(runner):
        del vars(runner)["_device_kend"]


def _write_cost_line(
    runner: Any,
    host: Any,
    step: int,
    priced: dict,
    terms: tuple,
    tail: dict,
    charge_s: float,
    group_s: float,
    ran: dict | None = None,
) -> None:
    """Append step `step`'s cost line (`_group_step_seconds`), flushed: `host`'s
    part as it holds it, `priced`, what `compass_relaunch` adds of a launch as it
    `ran`, the charge, `terms`, then `tail`."""
    segments = {}
    if hasattr(host, "segments"):
        skipped = [s for s in host.segments if s in host.skip]
        segments = {**host.segments, "skipped": skipped}
    now = getattr(host, "now", None)
    head = {
        "step": step,
        "t_s": None if now is None else now(),
        **segments,
        **priced,
        # Where it made an interprocess event, priced (`pp_send.EVENT_SYNC`).
        **({"ipc_sync": host.ipc_synced} if getattr(host, "ipc_synced", None) else {}),
        # Its PP IPC event-destroy holds, (start, end, site) (`pp_send.HOLD`).
        **({"ipc_holds": [list(h) for h in host.ipc_holds]} if getattr(host, "ipc_holds", None) else {}),
        # The P->D write tasks in service its launch priced
        # (`connector.HOST_LAUNCH_POOL`).
        **({"pool_tasks": host.pool_tasks} if getattr(host, "pool_tasks", None) is not None else {}),
        # Its launch as the clock ran it (`contention.LAUNCH_RUN`), and its host's
        # work by piece (`host_rest.HOST_REST`).
        **(ran or {}),
        "charge_s": charge_s,
        "group_s": group_s,
    }
    window = vars(runner).get("_device_window")
    if window is not None and switch_on(COST_WINDOW_ENV):
        tail["window"] = list(window)  # COMPASS_COST_WINDOW=1
    # One JSON object, `head`, then `terms`, then `tail`, as `json.dumps` writes
    # it; each term's text is the one an earlier line held for it.
    listed = ", ".join(_term_text(runner, t) for t in terms)
    line = f'{json.dumps(head)[:-1]}, "terms": [{listed}], {json.dumps(tail)[1:]}'
    runner._cost_table.write(line + "\n")
    runner._cost_table.flush()


def _term_text(runner: Any, term: Any) -> str:
    """`term`'s entry in a cost line, as JSON text. A term is immutable and a
    backend may hand back one an earlier step priced, so the text an earlier
    line wrote for that same object is taken back, `KEPT` of them."""
    kept = vars(runner).setdefault("_term_texts", {})
    hit = kept.get(id(term))
    if hit is not None and hit[0] is term:  # held, so its id is not reused
        return hit[1]
    said = term.provenance
    text = json.dumps(
        {
            "name": term.name,
            "seconds": term.seconds,
            "method": said.method.value,
            "validated": said.validated,
            "source": said.source,
        }
    )
    if len(kept) >= KEPT:
        kept.clear()
    kept[id(term)] = (term, text)
    return text


class SampledIds(list):
    """A prefill forward's reply: a sampled token id per request, and as
    attributes the step's price that `clock.charge` reads off a reply."""


class RapidServeRpcs:
    """The RPCs RapidServe's engine cores wait on (`atom.config.RAPIDSERVE_RPCS`),
    on a runner that holds no weights and no KV tensors; it goes before
    `NonAllocatingRunner` in the bases.

    The IPC exports hand over nothing, the imports take nothing in, and no
    stream is made. Decode sizes no pool: it answers as ATOM's
    `RapidServeModelRunner.get_num_blocks` does and allocates nothing, then
    takes prefill's block count with the pool's import. Prefill's pool is
    sized with that class's shared-card reserve, which the composed runner
    inherits from it.
    """

    def get_num_blocks(self) -> dict[str, object]:
        if self.config.disagg_is_decode:
            from atom.model_engine.model_runner import RapidServeModelRunner

            return RapidServeModelRunner.get_num_blocks(self)
        return super().get_num_blocks()

    def allocate_kv_cache(self, num_kvcache_blocks: int) -> bool:
        if self.config.disagg_is_decode:
            return True
        return super().allocate_kv_cache(num_kvcache_blocks)

    def import_kv_cache_ipc_handle(self, paths: Any, num_kvcache_blocks: int) -> bool:
        return super().allocate_kv_cache(num_kvcache_blocks)

    def export_kv_cache_ipc_handle(self) -> list:
        return []

    def export_model_weight_ipc_handles(self) -> list:
        return []

    def import_model_weight_ipc_handles(self, paths: Any) -> bool:
        return True

    def create_prefill_stream_pool(self) -> bool:
        return True

    def create_decode_stream_pool(self) -> bool:
        return True

    def prefill_forward(self, batch: Any) -> SampledIds:
        """`forward`'s step, replied as ATOM's prefill replies: a token id per
        request in batch order, picked by request id as `DeferredTokenStream`
        picks them, since prefill reports its tokens at once. The step is the
        class's `forward`: prefill's instance `forward` is this method."""
        out = super().forward(batch)
        ids = self._token_stream.token_ids
        sampled = SampledIds(ids[int(r) % len(ids)] for r in batch.req_ids)
        names = (
            "predicted_s",
            "out_s",
            "group_targets",
            "group_out",
            "device_end",
            "device_window",
        )
        for name in names:
            setattr(sampled, name, getattr(out, name, None))
        return sampled
