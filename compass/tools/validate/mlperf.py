# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""An MLPerf Endpoints client run's metrics, the client's next to InferenceX's,
from the same turns: ``python -m compass.tools.validate.mlperf OUT``.

OUT is a `client.sh --mlperf-endpoints` run's server ``--out``. The client's
metrics come from its own aggregator and report over ``client/events.jsonl``
(`compass.engines.atom.mlperf.records.recompute`), per GPU over the GPUs its
engine records state (`curves.gpus`) when they are there; InferenceX's
(`curves.metrics`) from ``artifacts/profile_export.jsonl``, whose profiling
records are the same window turns. Both go into ``artifacts/mlperf.json``,
under ``metrics`` and ``compass``, and are printed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from compass.engines.atom.mlperf import export, upstream
from compass.tools.validate import curves

#: The lines printed, MLPerf's first: (label, section, key, scale).
LINES = (
    ("window s", "metrics", "duration_s", 1),
    ("system_tps (output tok/s)", "metrics", "system_tps", 1),
    ("output tok/s/GPU", "metrics", "output_tok_s_per_gpu", 1),
    ("e2e_avg_interactivity (tok/s/user)", "metrics", "e2e_avg_interactivity", 1),
    ("tps_per_user (1000 / TPOT p90 ms)", "metrics", "tps_per_user", 1),
    ("InferenceX throughput per GPU (in+out)", "compass", "throughput per GPU", 1),
    ("InferenceX p90 interactivity", "compass", "p90 interactivity", 1),
    (
        "InferenceX p90 E2E-normalized interactivity",
        "compass",
        "p90 E2E-normalized interactivity",
        1,
    ),
    ("InferenceX p90 TTFT s", "compass", "p90 TTFT", 1),
    ("InferenceX median TPOT s", "compass", "median TPOT", 1),
)


def evaluate(out) -> dict:
    out = Path(out)
    upstream.site_path()
    upstream.install()
    from compass.engines.atom.mlperf import records

    try:
        gpus = curves.gpus(out)
    except (OSError, KeyError, ValueError):
        gpus = None
    result = records.recompute(out, gpus)
    try:
        result["compass"] = curves.metrics(out, simulated=True)
    except (OSError, KeyError, ValueError) as e:
        result["compass"] = {"error": repr(e)}
    (out / export.REPORT).write_text(json.dumps(result, indent=1))
    return result


def main(argv) -> None:
    (out,) = argv
    result = evaluate(out)
    m = result["metrics"]
    print(
        f"mlperf: window {m['window_turns_ended']} of {m['window_turns_issued']} turns ended, "
        f"{m['window_turns_failed']} failed; tracking stopped at "
        f"{result['stop_performance_tracking_s']} s ({result['stop_reason']}); "
        f"the client's report {m['state']}"
    )
    for label, section, key, _ in LINES:
        print(f"  {label}: {result[section].get(key)}")
    print(f"  TTFT p50/p90 s: {m['ttft_s']['p50']} / {m['ttft_s']['p90']}")
    print(f"  TPOT p50/p90 s: {m['tpot_s']['p50']} / {m['tpot_s']['p90']}")


if __name__ == "__main__":
    main(sys.argv[1:])
