"""attr.py RUN...: per run directory (a `deploy.sh` OUT, real or simulated), the attribution the what-if skill's
reference/router.md names for a routing arm, over the profiling phase's successful requests: TTFT, ITL and E2E
latency (mean, p50, p90); the total prefix hit (cached over input tokens), its Store share (`lmcache_load_tokens`)
and HBM share (the rest); the queue, prefill and KV-transfer seconds (mean and p90); all from the run's request
split (`eased_split.split_of`: its own, else eased); and per DP rank of each side the mean rows a forward over its
non-dummy steps, with the busiest rank over the mean. One JSON line a run. Run with PYTHONPATH at a compass checkout.
"""

import json
import statistics
import sys
from pathlib import Path

from eased_split import split_of


def p90(xs):
    xs = sorted(xs)
    return xs[int(0.9 * (len(xs) - 1))] if xs else None


def balance(side: Path) -> dict | None:
    means = []
    for f in sorted(side.glob("steps/dp*[0-9].jsonl")):
        rows = [
            len(s.get("rows") or ())
            for s in map(json.loads, f.read_text().splitlines())
            if not s.get("is_dummy_run")
        ]
        means.append(statistics.fmean(rows) if rows else 0.0)
    if not means:
        return None
    mean = statistics.fmean(means)
    return {
        "rank_mean_rows": [round(m, 2) for m in means],
        "max_over_mean": round(max(means) / mean, 3) if mean else None,
    }


for run in map(Path, sys.argv[1:]):
    reqs = [
        r
        for r in split_of(run)["requests"]
        if r.get("phase") == "profiling" and r.get("status") == "success"
    ]
    tokens = sum(r["input_tokens"] for r in reqs)
    cached = sum(r.get("cached_input_tokens") or 0 for r in reqs)
    store = sum(r.get("lmcache_load_tokens") or 0 for r in reqs)
    out = {
        "run": str(run),
        "requests": len(reqs),
        "hit_total": round(cached / tokens, 4),
        "hit_store": round(store / tokens, 4),
        "hit_hbm": round((cached - store) / tokens, 4),
    }
    for k in ("ttft_s", "native_itl_s", "e2el_s"):
        xs = sorted(r[k] for r in reqs if r.get(k) is not None)
        out[k] = (
            {
                "mean": round(statistics.fmean(xs), 5),
                "p50": round(xs[len(xs) // 2], 5),
                "p90": round(p90(xs), 5),
            }
            if xs
            else None
        )
    for k in ("queue_s", "prefill_s", "kv_transfer_s"):
        xs = [r[k] for r in reqs if r.get(k) is not None]
        out[k] = (
            {"mean": round(statistics.fmean(xs), 4), "p90": round(p90(xs), 4)}
            if xs
            else None
        )
    for side in sorted(run.glob("prefill*")) + sorted(run.glob("decode*")):
        if side.is_dir():
            out[f"balance_{side.name}"] = balance(side)
    print(json.dumps(out))
