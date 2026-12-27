# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""``COMPASS_HOST_REST=<law file>`` (opt-in, on `contention.LAUNCH_RUN`'s law;
unset, nothing changes): a serving prefill stage's host work outside its
launches is priced by what its engine did for the frame, on the interpreter lock
the main thread shares with the stage's KV send threads.

The host laws price a frame's enter by its kind alone and the work after a middle
chunk's launch as nothing, and beside the KV writes only a launch and the work
right before it slow down. On MiniMax-M3.1's CAL records the head takes 3.2 ms a
frame at 120 sessions and 6 ms at 160, for it hands over more Store loads and
saves and takes more completions that gave output, each at one price on both; and
the main thread works 0.3 to 0.4 ms after a launch on the first three of four
stages, 1.1 to 1.8 ms on the last, and up to 24 ms beside ten writes and more.
So, from the file's ``host_rest`` object, in the seconds of a frame that no write
contends with:

- a frame's enter. The head's is ``head``: ``frame_s``, ``queue_s`` a request in
  the engine's queue up to ``queue_cap``, ``admitted_s`` a request the frame
  admits, ``new_s`` and ``found_s`` a token of those to compute and found in the
  caches, ``load_s`` a Store load handed over with the frame and ``loaded_s`` a
  token of one, less what the scheduler's own calls took for them, and
  ``save_s`` a save. A later stage's is ``loop_s`` after a middle chunk, and after
  an output frame what that takes more, less the time the stage has stood idle;
- with it, for each of the ``calls`` the worker takes from its engine, one
  hand-over of the lock, `contention`'s ``gap(k) - gap(1)``;
- ``pre_s``, the work before a launch, at `contention`'s speed for it;
- ``post_s``, the work after a launch, at a launch's speed less its pauses and
  its factor. A stage that sends on works beside its send, the last stage before
  the frame leaves; an output frame of the last stage then waits for its device,
  and works ``after_wait_s`` more;
- ``done_s``, the head's work as it takes a frame's completion from the last
  stage, before it schedules again.

``loop_s``, ``pre_s`` and ``post_s`` state a number a stage for a ``middle`` chunk
and for an ``output`` frame, ``done_s`` one for each. The device's timeline keeps
its times: only when the host comes and goes changes."""

from __future__ import annotations

import dataclasses
import math
import os

from compass.cost.json_file import read_json
from compass.engines.atom.kv.contention import Contention, _numbers, _table

HOST_REST = "COMPASS_HOST_REST"
KINDS = ("middle", "output")
#: ``head``'s seconds, and the requests in the queue it counts at most.
HEAD = ("frame_s", "queue_s", "admitted_s", "new_s", "found_s")
HEAD += ("load_s", "loaded_s", "save_s", "queue_cap")
FIELDS = ("head", "done_s", "loop_s", "calls", "pre_s", "post_s", "after_wait_s")


def host_rest_on() -> bool:
    """Whether `HOST_REST` names a law file."""
    return bool(os.environ.get(HOST_REST))


@dataclasses.dataclass
class Work:
    """What an engine tells its worker of a frame: whether the stage's frame
    before gave output, and the seconds since it left; on the head the Store loads
    handed over with this one, their tokens and the saves (`handed`), and since the
    frame before the seconds of the scheduler's own calls (`asked`) and of the
    completions taken (`closed`)."""

    gave: bool = False
    idle: float = math.inf
    loads: int = 0
    loaded: int = 0
    saves: int = 0
    asked: float = 0.0
    closed: float = 0.0


def handed(meta) -> tuple[int, int, int]:
    """``(loads, their tokens, saves)`` a frame's connector metadata hands the
    workers, as a record's step lines count them (`parity.note_kv`)."""
    loads = tokens = saves = 0
    for req in getattr(meta, "requests", None) or ():
        if (spec := req.load_spec) is not None:
            loads += 1
            tokens += spec.lmcache_cached_tokens - spec.hbm_cached_tokens
        saves += req.save_spec is not None
    return loads, tokens, saves


def _object(v, names, what: str) -> dict:
    """The object `v` of the fields `names`; any other `v` is refused, naming
    `what`."""
    if not isinstance(v, dict) or set(v) != set(names):
        raise ValueError(f"{what} is {v!r}, not an object of {', '.join(names)}")
    return v


@dataclasses.dataclass(frozen=True)
class HostRest:
    """One stage's law, as the module's docstring names it. `loop`, `pre`, `post`
    and `done` are each ``(a middle chunk's, an output frame's)`` seconds; `head` and
    `done` are None on a later stage."""

    last: bool
    head: dict | None
    done: tuple | None
    loop: tuple
    calls: float
    pre: tuple
    post: tuple
    after_wait: float

    @classmethod
    def load(cls, path: str, stage: int, stages: int) -> HostRest:
        """The law of stage `stage` of `stages` in the file at `path`; refused
        where a field is missing, malformed, not one of the law's or stated for
        another count of stages, and for an engine of one stage."""
        doc, at = read_json(path), f"{path}: host_rest"
        stated = doc.get("host_rest") if isinstance(doc, dict) else None
        law = _object(stated, FIELDS, at)
        if stages < 2:
            raise ValueError(f"{at} prices a pipeline's stages; this engine has one")
        head = _object(law["head"], HEAD, f"{at}.head")
        numbers = _numbers([head[n] for n in HEAD], len(HEAD), f"{at}.head")
        done = _object(law["done_s"], KINDS, f"{at}.done_s")
        done = _numbers([done[k] for k in KINDS], len(KINDS), f"{at}.done_s")
        loop, pre, post = (
            tuple(_table(law[n], KINDS, stages, f"{at}.{n}")[k][stage] for k in KINDS)
            for n in ("loop_s", "pre_s", "post_s")
        )
        if stage and loop[1] < loop[0]:
            raise ValueError(
                f"{at}.loop_s is shorter after an output frame on stage {stage}: {loop}"
            )
        calls, after_wait = _numbers(
            [law["calls"], law["after_wait_s"]], 2, f"{at}'s calls, after_wait_s"
        )
        head = None if stage else dict(zip(HEAD, numbers))
        done = None if stage else done
        last = stage == stages - 1
        return cls(last, head, done, loop, calls, pre, post, after_wait)

    @property
    def enter(self) -> float:
        """The part of a frame's enter that every frame has."""
        return self.loop[0] if self.head is None else self.head["frame_s"]

    def more(
        self, work: Work | None, m: int, law: Contention, queue=None, admitted=None
    ) -> dict[str, float]:
        """What a frame's enter takes past `enter`, by piece: `work` its engine's
        word of it, None outside a run, where it takes nothing; `m` the writes that
        contend at its call under the stage's `law`; on the head `queue`, the
        engine's before the frame, and `admitted`, the requests it admits with
        their tokens to compute and found."""
        if work is None:
            return {}
        turn = self.calls * (law.gap(max(1, m) + 1) - law.gap(1)) if m > 0 else 0.0
        if self.head is None:
            output = (self.loop[1] - self.loop[0]) * work.gave - max(0.0, work.idle)
            return {"turn": turn, "output": max(0.0, output)}
        h, (requests, new, found) = self.head, admitted
        loads = h["load_s"] * work.loads + h["loaded_s"] * work.loaded
        return {
            "turn": turn,
            "queue": h["queue_s"] * min(max(0, queue), h["queue_cap"]),
            "admitted": h["admitted_s"] * requests,
            "new": h["new_s"] * new,
            "found": h["found_s"] * found,
            "loads": max(0.0, loads - work.asked),
            "saves": h["save_s"] * work.saves,
        }
