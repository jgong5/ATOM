# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A simulated runner computes numpy's BLAS on its own thread: once
`start_on_host` has run, every BLAS pool of its process holds one thread and
the environment a law's key reads (`step_grid.keyed_env`) is as it was, while
importing the runner's module leaves the importer's pools as they were
(jgong5/ATOM#5256).

The limit is process-wide, so both run in a child process, whose pools are
first set to two threads: a limit missing, or set where it should not be,
then shows on any CPU count. `start_on_host` runs with aiter stood in, as in
`test_runner_no_device.py`."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]

CHILD = """
import json, sys
from types import SimpleNamespace

import numpy, torch  # the BLAS libraries the runner's module imports
from threadpoolctl import threadpool_info, threadpool_limits

def pools():
    return {p["filepath"]: p["num_threads"] for p in threadpool_info() if p["user_api"] == "blas"}

threadpool_limits(limits=2, user_api="blas")
before = pools()
from compass.engines.atom.runner.overrides import start_on_host
from compass.engines.atom.run.step_grid import keyed_env
imported = {k: pools()[k] for k in before}

sys.modules["aiter.dist.parallel_state"] = SimpleNamespace(
    init_distributed_environment=lambda *a, **k: None,
    initialize_model_parallel=lambda *a, **k: None,
)
sys.modules["aiter.dist.utils"] = SimpleNamespace(
    get_distributed_init_method=lambda ip, port: f"tcp://{ip}:{port}"
)
config = SimpleNamespace(
    tp_world_size=1,
    tensor_parallel_size=1,
    prefill_context_parallel_size=1,
    decode_context_parallel_size=1,
    pipeline_parallel_size=1,
    master_addr="127.0.0.1",
    port=29500,
    parallel_config=SimpleNamespace(
        data_parallel_size=1,
        data_parallel_rank=0,
        data_parallel_master_ip="127.0.0.1",
        data_parallel_base_port=29501,
        _managed_distributed_store=False,
    ),
)
keyed = keyed_env()
start_on_host(SimpleNamespace(), 0, config)
print(json.dumps({
    "before": before,
    "imported": imported,
    "started": pools(),
    "keyed_env_unchanged": keyed_env() == keyed,
}))
"""


@pytest.fixture(scope="module")
def seen():
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(ROOT), env.get("PYTHONPATH")])
    )
    out = subprocess.run(
        [sys.executable, "-c", CHILD],
        env=env,
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_a_started_runner_has_one_blas_thread_and_keeps_its_keyed_env(seen):
    assert seen["started"], "numpy's BLAS was not found in the runner's process"
    assert set(seen["started"].values()) == {1}
    assert seen["keyed_env_unchanged"]


def test_importing_the_runner_s_module_leaves_the_importer_s_pools(seen):
    assert set(seen["before"].values()) == {2}
    assert seen["imported"] == seen["before"]
