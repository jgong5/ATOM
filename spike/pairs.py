#!/usr/bin/env python3
"""pairs.py RUNS A B [A B ...]: whether two of spike/run.sh's runs of one point repeat, a line a pair: the client records
(aiperf's profile_export_aiperf.csv byte for byte, and its profile_export.jsonl as a multiset of records less the ids
aiperf draws at random per process) and the step tables (sim/step_table.txt byte for byte, else the rows only in either).
Then each run's profiling-window metrics, scripts/compass/one_real.py's run_metrics, a JSON line a run. Run from / with
PYTHONPATH naming the tree.
"""

import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "one_real", HERE.parent / "scripts/compass/one_real.py"
)
one_real = importlib.util.module_from_spec(spec)
spec.loader.exec_module(one_real)
RANDOM_IDS = (
    "x_request_id",
    "x_correlation_id",
    "parent_correlation_id",
    "root_correlation_id",
    "worker_id",
    "record_processor_id",
)


def records(art: Path) -> Counter:
    out = Counter()
    for line in (art / "profile_export.jsonl").open():
        r = json.loads(line)
        for k in RANDOM_IDS:
            r.get("metadata", {}).pop(k, None)
        out[json.dumps(r, sort_keys=True)] += 1
    return out


def only(x: Counter, y: Counter) -> str:
    return f"{sum((x - y).values())} / {sum((y - x).values())}"


def main(argv):
    runs, tags = Path(argv[0]), argv[1:]
    print(
        "pair\tclient csv\tclient records\tstep tables\tstep rows only in A / B (rows A / B)"
    )
    for a, b in zip(tags[::2], tags[1::2]):
        sa, sb = runs / a / "sim", runs / b / "sim"
        csv = [
            (s / "artifacts/profile_export_aiperf.csv").read_bytes() for s in (sa, sb)
        ]
        ra, rb = records(sa / "artifacts"), records(sb / "artifacts")
        ta, tb = [(s / "step_table.txt").read_bytes().splitlines() for s in (sa, sb)]
        print(
            f"{a} {b}\t{'byte-identical' if csv[0] == csv[1] else 'DIFFERS'}\t{sum(ra.values())} records, "
            + ("identical" if ra == rb else f"differ: {only(ra, rb)} unmatched")
            + "\t"
            + (
                "byte-identical\t0 / 0"
                if ta == tb
                else f"DIFFER\t{only(Counter(ta), Counter(tb))}"
            )
            + f" ({len(ta)} / {len(tb)})"
        )
    for t in tags:
        print(
            json.dumps(
                {"run": t, **one_real.run_metrics(runs / t / "sim", True)}, default=str
            )
        )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
