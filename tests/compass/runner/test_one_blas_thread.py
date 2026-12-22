# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A simulated runner computes numpy's BLAS on its own thread
(`overrides._one_blas_thread`, which `start_on_host` calls): every BLAS pool
of its process holds one thread, the environment a law's key reads is
unchanged, and the process that launched it keeps its own pools
(jgong5/ATOM#5256).

The limit is process-wide, so the runner's side runs in a child process."""

import json
import os
import subprocess
import sys
from pathlib import Path

from threadpoolctl import threadpool_info

ROOT = Path(__file__).resolve().parents[3]

CHILD = """
import json, os
import numpy  # loads numpy's BLAS, which threadpoolctl then finds
from threadpoolctl import threadpool_info
from compass.engines.atom.runner.overrides import _one_blas_thread

before = dict(os.environ)
_one_blas_thread()
print(json.dumps({
    "blas": [p["num_threads"] for p in threadpool_info() if p["user_api"] == "blas"],
    "env_unchanged": dict(os.environ) == before,
}))
"""


def _blas_threads():
    return [p["num_threads"] for p in threadpool_info() if p["user_api"] == "blas"]


def _runner_side():
    env = {k: v for k, v in os.environ.items() if not k.endswith("_NUM_THREADS")}
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT), env.get("PYTHONPATH")]))
    out = subprocess.run(
        [sys.executable, "-c", CHILD], env=env, cwd=ROOT, capture_output=True, text=True, check=True
    )
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_a_runner_computes_blas_on_one_thread_and_leaves_its_environment():
    seen = _runner_side()
    assert seen["blas"], "numpy's BLAS was not found in the runner's process"
    assert seen["blas"] == [1] * len(seen["blas"])
    assert seen["env_unchanged"]


def test_the_launching_process_keeps_its_own_pools():
    import numpy  # noqa: F401  numpy's BLAS, as the launcher has it

    before = _blas_threads()
    _runner_side()
    assert _blas_threads() == before
