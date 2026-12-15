# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Cell T's configuration (#4313): DeepSeek-V4.1-Flash served by one engine at
TP 4 with expert parallelism, data parallel 1, an fp8 KV cache and DSpark, on
the server flags and switches its registration on #4309 states. It is served
twice under two `PYTHONHASHSEED` by `test_dp_slice`'s four requests and held
to every scenario check: at level 0 under `test_spec_scenario`'s constant stub,
which prices a draft on every forward, and at level 1 under the step roofline
alone on `ROOFLINE_MACHINE`.

With one data-parallel rank no token crosses ranks: each TP rank holds a
quarter of the routed experts, 96 of the 384, runs them on every row, and its
output is all-reduced over the four, so no MoRI exchange runs. Level 0 reads
that only into the readings key, and no scenario check reads a price, so at
level 1 the case holds a decode step's MoE price to the busiest rank's share
of the experts, counted by hand.

`run_dp_slice` starts every server eager, so the registration's compile level
and CUDA graph ladder take no effect here; the CUDA graph form has its own
case. The runs need `ATOM_COMPASS_DSPARK_MODEL`, DeepSeek-V4.1-Flash's model
directory, as `test_spec_scenario`'s DSpark runs do; no weight is read.
"""

import json
import os

import pytest
import test_dp_slice
from capabilities import ROOFLINE, ROOFLINE_MACHINE, capability
from test_dp_slice import (  # noqa: F401
    MAX_TOKENS,
    device_classes_put_back,
    run_dp_slice,
)
from test_spec_scenario import MACHINE, STUB

from atom.compass.backends.work import (
    Work,
    activated_experts,
    allreduce,
    bounds,
    max_rank_load,
)
from atom.compass.detect.scenario import check_run
from atom.compass.spec import MachineSpec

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
#: The forms the cell runs.
FORMS = ("tp_above_1", "ep", "dspark")
#: Each level's backend and the machine it prices on.
LEVELS = {0: (STUB, MACHINE), 1: (ROOFLINE, ROOFLINE_MACHINE)}
#: V4.1-Flash's 40 MoE layers: 384 routed experts, 6 a token, 2304 rows each
#: over a hidden width of 5120. An expert's bytes, read whole: its three fp4
#: projections and their ue8m0 scales, one a 32 weights. A routed row's: its
#: bf16 input and output, and its six fp32 ids and weights.
LAYERS, EXPERTS, TOP_K, INTER, HIDDEN = 40, 384, 6, 2304, 5120
HELD = 3 * INTER * HIDDEN * (0.5 + 1 / 32)
ROW = HIDDEN * (2 + 2) + 2 * TOP_K * 4


@pytest.fixture(
    scope="module",
    params=[
        pytest.param(
            level, marks=[capability(f, level) for f in FORMS], id=f"level{level}"
        )
        for level in LEVELS
    ],
)
def runs(request, tmp_path_factory):
    """The level and the cell's two runs at that level."""
    level = request.param
    model = os.environ.get(MODEL)
    if not model:
        pytest.skip(f"a run needs {MODEL} naming a model directory")
    backend, machine = LEVELS[level]
    root = tmp_path_factory.mktemp(f"cell_t-{level}")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(test_dp_slice, "MODEL", model)
        for key, value in SWITCHES.items():
            mp.setenv(key, value)
        done = [
            run_dp_slice(
                root / f"seed{s}", s, FLAGS, 1, machine=machine, backend=backend
            )
            for s in ("1", "2")
        ]
    return level, done


def _moe_by_hand(tokens: int) -> float:
    """One MoE layer's seconds on `tokens` decode rows: the busiest rank's
    routed rows, at the fp8 rate, the experts they reach among the rank's 96
    read whole, and the output all-reduced over the four ranks."""
    load = max_rank_load(tokens, TOP_K, EXPERTS, 4)
    reached = activated_experts(EXPERTS, TOP_K, tokens) / 4
    flops = {"fp8": 2 * load * 3 * INTER * HIDDEN}
    work = Work(flops, reached * HELD + load / TOP_K * ROW)
    work += allreduce(4, tokens * HIDDEN * 2)
    b = bounds(work, MachineSpec.from_mapping(ROOFLINE_MACHINE))
    return max(b["floor"], b["compute"], b["memory"]) + b["comm"]


def _lines(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_cell_t_meets_every_scenario_check(runs):
    """At level 1, the level-0 case's checks but the engine's hand-computed
    timeline, which `check_run` computes only for a constant step stub; and
    the first decode step's MoE price, its 40 layers' by hand."""
    level, done = runs
    run = done[0]
    print(f"\nlevel {level}: {run['summary']['schedule']['seconds_by_method']}")
    print(run["table"])
    records = {"engine": run["out"] / "parity"} if level == 0 else None
    failed = check_run(
        [r["out"] for r in done],
        MAX_TOKENS,
        [line for _, line in run["events"]],
        records,
    )
    assert not failed, "\n".join(failed)
    if level == 1:
        parity = run["out"] / "parity"
        steps = _lines(parity / "dp0.jsonl")
        step = next(s for s in steps if s["rows"] and all(r[2] for r in s["rows"]))
        tokens = sum(r[0] for r in step["rows"])
        _, *costs = _lines(parity / "dp0.cost.jsonl")
        terms = next(c["terms"] for c in costs if c["step"] == step["step"])
        moe = next(t["seconds"] for t in terms if t["name"] == "roofline.moe")
        assert moe == pytest.approx(LAYERS * _moe_by_hand(tokens)), step
