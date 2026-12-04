# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A recording runner's DeepSeek-V4.1 mono kernels (ROCm/ATOM #4032): built
before it serves, and every build timed.

ATOM builds a mono width's kernels on that width's first step
(`StepKernels.prepare`): ATOM's graph capture warms every captured width,
before ``/health``, and an eager step at a width no graph captured (a decode
`step_needs_eager` runs, its rows unpadded) builds it while the server serves,
every rank waiting on the build. A calibration record holds no compile, so:

* `prebuild`, under `backends.mono.PREBUILD_ENV` set to ``1``, prepares every
  width the runners route, the target's 1 .. ``max_rows`` and the draft's
  whole blocks, once ATOM's capture has bound them, on every rank in one
  order (each prepare is collective, as the capture's are), and writes what
  each runner then holds and refuses to ``mono_prebuild.dp<k>.json`` beside
  the record (`PREBUILD`).
* `install` times every step's build (`StepKernels._gated`, the build and the
  gate's votes) on the wall clock into ``mono_builds.dp<k>.jsonl`` beside the
  record (`BUILDS`), one line a build: the runner (``target`` or ``draft``),
  the step (its rows), ``first_ns`` / ``last_ns`` and whether it held. A
  build after serving began is a JIT compile to `drive.aiter_jit`
  (`mono_compiles`), which names it in run.json's ``jit_compiles``, where
  `step_labels` cuts the steps it overlaps or refuses the record.

TP rank 0 of each DP rank writes; every rank builds.
"""

import json
import logging
import os
import time
from pathlib import Path

logger = logging.getLogger("atom")

#: The record directory's file of a DP rank's builds, and of its prebuild.
BUILDS = "mono_builds.dp{}.jsonl"
PREBUILD = "mono_prebuild.dp{}.json"
_SINKS: dict = {}  # this process's build sink, set once (`install`)


def install(runner) -> None:
    """Time each mono build `runner`'s mono runners make (module docstring);
    nothing where ATOM installed no mono decode on its model."""
    from atom.compass.backends.launch_features import mono_models
    from atom.mono.runtime import step_kernels

    target, draft = mono_models(runner)
    if target is None:
        return
    path = _path(runner, BUILDS)
    _SINKS["runner"] = (target, draft, path)
    if "gated" in _SINKS:
        return
    gated = _SINKS["gated"] = step_kernels.StepKernels._gated

    def timed(self, step):
        first = time.time_ns()
        held = gated(self, step)
        last = time.time_ns()
        target, draft, path = _SINKS["runner"]
        if path is not None:
            line = {
                "runner": _which(self, target, draft),
                "what": self._what,
                "step": step if isinstance(step, int) else repr(step),
                "first_ns": first,
                "last_ns": last,
                "held": held is not None,
            }
            with open(path, "a") as f:
                f.write(json.dumps(line) + "\n")
        return held

    step_kernels.StepKernels._gated = timed


def prebuild(runner) -> dict | None:
    """Prepare every width `runner`'s bound mono runners route (module
    docstring) under `backends.mono.PREBUILD_ENV`; what each then holds and
    refuses, also written beside the record. None where the switch is off or
    ATOM installed no mono decode."""
    from atom.compass.backends.launch_features import mono_models
    from atom.compass.backends.mono import PREBUILD_ENV

    if os.environ.get(PREBUILD_ENV) != "1":
        return None
    target, draft = mono_models(runner)
    if target is None:
        return None
    start = time.time()
    out = {}
    for name, model in (("target", target), ("draft", draft)):
        if model is None:
            continue
        lazy = model._mono
        if not lazy.enabled or lazy.runner is None:
            out[name] = {"on": False}
            continue
        if name == "target":
            widths = range(1, lazy.runner.plan.max_rows + 1)
        else:
            block = lazy.runner.plan.block_rows
            widths = range(block, model._max_requests * block + 1, block)
        for rows in widths:
            lazy.ready(rows)
        kernels = lazy.runner.kernels
        out[name] = {
            "on": True,
            "widths": list(widths),
            "held": sorted(kernels._held),
            "refused": sorted(kernels._refused),
        }
    out["seconds"] = round(time.time() - start, 3)
    logger.info("compass: mono prebuild %s", json.dumps(out))
    if (path := _path(runner, PREBUILD)) is not None:
        path.write_text(json.dumps(out))
    return out


def _which(kernels, target, draft) -> str:
    """Which runner's `StepKernels` `kernels` are: ``target``, ``draft``, or
    their own name for another model's."""
    for name, model in (("target", target), ("draft", draft)):
        built = None if model is None else model._mono.runner
        if built is not None and getattr(built, "kernels", None) is kernels:
            return name
    return kernels._what


def _path(runner, name: str) -> Path | None:
    """`name` for `runner`'s DP rank in its record directory, where its TP rank
    0 records; None elsewhere."""
    from atom.compass.parity import ENV, record_dir

    directory = os.environ.get(ENV)
    if not directory or getattr(runner, "rank", 0) != 0:
        return None
    config = runner.config
    where = record_dir(directory, config)
    where.mkdir(parents=True, exist_ok=True)
    return where / name.format(config.parallel_config.data_parallel_rank)
