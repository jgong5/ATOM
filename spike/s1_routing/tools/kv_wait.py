"""kv_wait.py RUN...: per simulated run, the decode side's own KV load wait, from each D engine's OpenMetrics series
(RUN/metrics-engine-D.dp<r>.om.gz, `atom:pd_kv_transfer_seconds`: decode's wait until every worker's KV load is in,
dispatch, handshake and notification included): per DP rank its requests and mean wait, then over the ranks. The
counters are cumulative, so each rank's last sample is its run's. Stdlib only."""

import gzip
import re
import sys
from pathlib import Path

LINE = re.compile(r'^atom:pd_kv_transfer_seconds_(sum|count)\{[^}]*dp_rank="(\d+)"[^}]*\} (\S+)')
for run in map(Path, sys.argv[1:]):
    total = {}
    for f in sorted(run.glob("metrics-engine-D.dp*.om.gz")):
        last = {}
        with gzip.open(f, "rt") as fh:
            for line in fh:
                if m := LINE.match(line):
                    last[m[1]] = max(last.get(m[1], 0.0), float(m[3]))
        if last.get("count"):
            total[f.name] = (last["count"], last["sum"])
    if not total:
        print(f"{run}: no pd_kv_transfer_seconds series")
        continue
    n = sum(c for c, _ in total.values())
    s = sum(t for _, t in total.values())
    each = ", ".join(f"{k.split('.')[1]} {t / c * 1e3:.1f} ms" for k, (c, t) in total.items())
    print(f"{run}: D's KV load wait {s / n * 1e3:.1f} ms mean over {int(n)} requests ({each})")
