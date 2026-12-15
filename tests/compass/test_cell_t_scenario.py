# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Cell T's configuration (#4313): DeepSeek-V4.1-Flash served by one engine at
TP 4 with expert parallelism, data parallel 1, an fp8 KV cache and DSpark, on
the server flags and switches its registration on #4309 states. It is served
twice under two `PYTHONHASHSEED` by `test_dp_slice`'s four requests, under
`test_spec_scenario`'s constant stub, which prices a draft on every forward,
and held to every scenario check.

With one data-parallel rank no token crosses ranks: each TP rank holds a
quarter of the routed experts, runs them on every row, and its output is
all-reduced over the four, so no MoRI exchange runs.

`run_dp_slice` starts every server eager, so the registration's compile level
and CUDA graph ladder take no effect here; the CUDA graph form has its own
case. The runs need `ATOM_COMPASS_DSPARK_MODEL`, DeepSeek-V4.1-Flash's model
directory, as `test_spec_scenario`'s DSpark runs do; no weight is read.
"""

import os

import pytest
import test_dp_slice
from capabilities import capability
from test_dp_slice import (  # noqa: F401
    MAX_TOKENS,
    device_classes_put_back,
    run_dp_slice,
)
from test_spec_scenario import MACHINE, STUB

from atom.compass.detect.scenario import check_run

MODEL = "ATOM_COMPASS_DSPARK_MODEL"
#: The registration's server flags, less ``--model``, which `run_dp_slice` adds.
FLAGS = [
    "--trust-remote-code",
    *("-tp", "4", "--enable-expert-parallel"),
    *("--moe-backend", "standard", "--all2all-backend", "none"),
    *("--kv_cache_dtype", "fp8", "--index-cache-dtype", "fp8"),
    *("--gpu-memory-utilization", "0.85", "--max-num-seqs", "64"),
    *("--max-num-batched-tokens", "32768", "--attn-prefill-chunk-size", "65536"),
    *("--enable_prefix_caching", "--block-size", "128"),
    *("--state-checkpoint-interval-tokens", "8192"),
    *("--level", "3", "--cudagraph-mode", "FULL"),
    *("--cudagraph-capture-sizes", "[1,2,4,8,16,24,32,40,48,64]"),
    *("--method", "dspark", "--num-speculative-tokens", "5"),
    *("--tool-call-parser", "dsml_v41"),
    *("--dspark-config", '{"confidence_schedule":false}'),
    *("--spec-decode-acceptance-length", "3.51"),
]
#: The registration's server switches; `run_dp_slice` sets AITER_LOG_LEVEL.
SWITCHES = {
    "ATOM_MONO_ENABLE": "1",
    "ATOM_FRONTEND_PREFIX_HASH": "1",
    "ATOM_DISABLE_MORI_EP": "1",
    "ATOM_DSPARK_DISABLE_COMPILE": "1",
    "ATOM_DP_SESSION_AFFINITY": "0",
    "ATOM_USE_CUSTOM_ALL_GATHER": "0",
    "ATOM_DISABLE_MMAP": "true",
}


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """The cell's two runs."""
    model = os.environ.get(MODEL)
    if not model:
        pytest.skip(f"a run needs {MODEL} naming a model directory")
    root = tmp_path_factory.mktemp("cell_t")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(test_dp_slice, "MODEL", model)
        for key, value in SWITCHES.items():
            mp.setenv(key, value)
        return [
            run_dp_slice(root / f"seed{s}", s, FLAGS, 1, machine=MACHINE, backend=STUB)
            for s in ("1", "2")
        ]


@capability("tp_above_1")
@capability("ep")
@capability("dspark")
def test_cell_t_meets_every_scenario_check(runs):
    run = runs[0]
    print(f"\n{run['table']}")
    failed = check_run(
        [r["out"] for r in runs],
        MAX_TOKENS,
        [line for _, line in run["events"]],
        {"engine": run["out"] / "parity"},
    )
    assert not failed, "\n".join(failed)
