# SPDX-License-Identifier: MIT
"""``COMPASS_HOST_REST=<law file>`` (opt-in, with `launch_run.LAUNCH_RUN`'s contention law, `pp_send.PP_IPC` and the engine's
``COMPASS_HOST_QUEUE=1``; unset, nothing changes): a serving P stage's host work outside the launch, by what the engine and the
stage did for the frame, and slowed down by the stage's KV writes as the launch is.

The host laws price a frame's time to its enter by the frame's kind, and the work after a middle chunk's launch as nothing; and
beside the KV writes only the launch and the work before it slow down. On MiniMax-M3.1's CAL records (c160 and c120, four stages)
the head takes 3.2 ms a frame at c120 and 6 ms at c160, for it hands over more Store loads and saves and takes more completions
that gave output there, at one price each on both loads; and the main thread works 0.3 to 0.4 ms after a launch on stages 0 to 2,
1.1 (middle) and 1.8 ms (output) on the last one, up to 17 to 24 ms beside ten and more writes. All from the law file's
``host_rest`` object, lone times of frames without a contending write:

- ``head``, the enter on stage 0, in the place of the host laws' `E`: ``frame_s``, ``queue_s`` a request in the engine's queue up to
  ``queue_cap``, ``admitted_s`` a request it admits, ``new_s`` and ``found_s`` a token of them to compute and found in the caches,
  ``load_s`` a Store load handed over with the frame and ``loaded_s`` a token of it, both less what the scheduler's own calls took
  (a lease renewed before the load goes out), and ``save_s`` a save handed over;
- ``done_s``, the head's work on a completion of the last stage, before it schedules again: of a middle chunk, or one that gave output;
- ``loop_s``, the enter on the later stages, after a middle frame of the stage; after an output frame the difference more, less the
  time the stage has stood idle since;
- for each of the ``calls`` the worker takes from its engine one hand-over of the lock, ``gap(k) - gap(1)`` of `contention`;
- ``pre_s``, the work before the launch, by kind and stage, at `contention`'s speed for it;
- ``post_s``, the work after the launch, by kind and stage, at the launch's own speed, without its stops: a stage that sends on
  does it beside its send, the last one before it leaves. An output frame of the last stage waits for its device after it, and
  works ``after_wait_s`` more.

The device's timeline keeps its times: only when the host comes and goes changes. Importing this module loads no third-party package."""

from __future__ import annotations

import dataclasses
import json
import math
import os

HOST_REST = "COMPASS_HOST_REST"
#: The law file's object.
FIELD = "host_rest"
KINDS = ("middle", "output")
HEAD = ("frame_s", "queue_s", "admitted_s", "new_s", "found_s", "load_s", "loaded_s", "save_s")


def host_rest_on() -> bool:
    """`HOST_REST` names a law file."""
    return os.environ.get(HOST_REST, "") not in ("", "0")


def handed(meta) -> tuple:
    """``(loads, their tokens, saves)`` a frame's connector metadata hands the workers, as a record's step lines count them
    (`parity`'s ``note_kv``)."""
    loads = tokens = saves = 0
    for req in getattr(meta, "requests", None) or ():
        if (spec := req.load_spec) is not None:
            loads, tokens = loads + 1, tokens + spec.lmcache_cached_tokens - spec.hbm_cached_tokens
        saves += req.save_spec is not None
    return loads, tokens, saves


@dataclasses.dataclass(frozen=True)
class Work:
    """What an engine tells its worker of a frame: the stage's frame before gave output, the seconds since it left; and on the head the
    loads, their tokens and the saves handed over with it (`handed`), and the seconds the scheduler's own calls took for it."""

    gave: bool
    idle: float
    loads: int = 0
    loaded: int = 0
    saves: int = 0
    asked: float = 0.0


def _number(v, what: str) -> float:
    if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) or v < 0:
        raise ValueError(f"{FIELD}.{what} is {v!r}: every number of it is finite and not negative")
    return float(v)


def _count(v, what: str) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v < 0:
        raise ValueError(f"{FIELD}.{what} is {v!r}, not a count")
    return v


def _object(v, names, what: str) -> dict:
    if not isinstance(v, dict) or set(v) != set(names):
        raise ValueError(f"{what} must state {', '.join(sorted(names))}")
    return v


def _by_kind(v, stage: int, stages: int, what: str) -> dict:
    _object(v, KINDS, f"{FIELD}.{what}")
    if any(not isinstance(x, list) or len(x) != stages for x in v.values()):
        raise ValueError(f"{FIELD}.{what} must state {stages} stages")
    return {k: _number(v[k][stage], what) for k in KINDS}


@dataclasses.dataclass(frozen=True)
class HostRest:
    """The law of one stage (the module's docstring), in seconds."""

    stage: int
    last: bool
    enter: float  # what every frame has: the head's ``frame_s``, a later stage's loop after a middle frame
    after_output: float  # a later stage's, more after an output frame
    head: dict | None
    queue_cap: int
    done: dict | None
    calls: int
    pre: dict
    post: dict
    after_wait: float

    @classmethod
    def load(cls, path: str, stage: int, stages: int) -> HostRest:
        """The law of `stage` of `stages` in the JSON file at `path`; every field stated or refused."""
        with open(path) as f:
            doc = json.load(f)
        law = _object(doc.get(FIELD) if isinstance(doc, dict) else None, ("head", "done_s", "loop_s", "calls", "pre_s", "post_s", "after_wait_s"), f"{path}: {FIELD}")
        if stages < 2:
            raise ValueError(f"{path}: {FIELD} is the law of a pipeline's stages, and this engine has {stages}")
        first, last = stage == 0, stage == stages - 1
        head = _object(law["head"], (*HEAD, "queue_cap"), f"{path}: {FIELD}.head")
        done = _object(law["done_s"], KINDS, f"{path}: {FIELD}.done_s")
        loop = _by_kind(law["loop_s"], stage, stages, "loop_s")
        if not first and loop["output"] < loop["middle"]:
            raise ValueError(f"{path}: {FIELD}.loop_s is shorter after an output frame on stage {stage}")
        head = {k: _number(head[k], f"head.{k}") for k in HEAD} | {"queue_cap": _count(head["queue_cap"], "head.queue_cap")}
        done = {k: _number(done[k], f"done_s.{k}") for k in KINDS}
        return cls(
            stage, last, head["frame_s"] if first else loop["middle"], 0.0 if first else loop["output"] - loop["middle"], head if first else None,
            head["queue_cap"], done if first else None, _count(law["calls"], "calls"), _by_kind(law["pre_s"], stage, stages, "pre_s"),
            _by_kind(law["post_s"], stage, stages, "post_s"), _number(law["after_wait_s"], "after_wait_s") if last else 0.0,
        )

    def more_s(self, work: Work | None, m: int, hc, queue: int | None = None, admitted=None) -> float:
        """What the frame's enter takes past `enter`: `work` its engine's word of it (None outside a run: 0), `m` writes contending at
        the call, `hc` the stage's `contention.Contention`; on the head its queue before the frame, and the ``(requests, tokens to
        compute, tokens found)`` it admits."""
        if work is None:
            return 0.0
        turn = self.calls * (hc.gap(max(1, m) + 1) - hc.gap(1)) if m > 0 else 0.0
        if self.head is None:
            return turn + max(0.0, self.after_output * work.gave - max(0.0, work.idle))
        if queue is None:
            raise ValueError(f"{HOST_REST} prices the head's queue: set COMPASS_HOST_QUEUE=1, with host laws that state a queue column")
        h, (n, new, found) = self.head, admitted or (0, 0, 0)
        loads = max(0.0, h["load_s"] * work.loads + h["loaded_s"] * work.loaded - work.asked)
        return turn + h["queue_s"] * min(max(0, queue), self.queue_cap) + h["admitted_s"] * n + h["new_s"] * new + h["found_s"] * found + loads + h["save_s"] * work.saves


def load(stage: int, stages: int) -> HostRest | None:
    """`HOST_REST`'s law for a stage, None unset."""
    return HostRest.load(os.environ[HOST_REST], stage, stages) if host_rest_on() else None
