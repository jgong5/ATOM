#!/usr/bin/env python3
"""hits.py RUN [--real]: RUN's profiled requests and GPU prefix hit rate as scripts/compass/one_real.py counts them
(atom.compass.validate's metrics: a simulated run's own hit counters; with --real, a real run's server metrics
export), one tab-separated line: requests=N gpu_hit=R. Run from / with PYTHONPATH naming the measured tree.
"""
import sys
from pathlib import Path

from atom.compass.backends.json_file import read_jsonl
from atom.compass.validate.curves import RECORDS, metrics, profiled

run = Path(sys.argv[1])
hit = metrics(run, simulated="--real" not in sys.argv[2:])["GPU hit rate"]
print(f"requests={len(profiled(read_jsonl(run / RECORDS)))}\tgpu_hit={'-' if hit is None else round(hit, 4)}")
