#!/usr/bin/env python3
"""pairs.py RUNS A B [A B ...]: whether two of spike/run.sh's runs of one point repeat, a line a pair: the client records
(aiperf's profile_export_aiperf.csv byte for byte, and its profile_export.jsonl as a multiset of records less the ids
aiperf draws at random per process) and the step tables (sim/step_table.txt byte for byte, else the rows only in either).
Where a pair differs: its first differing step-table row, the differing rows by LP and event (each row, up to 20 a side,
in time order, rows with no time first), and, for up to 5 unmatched client records with a counterpart (same phase,
conversation and turn), the fields that differ. Then each run's profiling-window metrics, scripts/compass/one_real.py's
run_metrics, a JSON line a run. Run from / with PYTHONPATH naming the tree.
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


def by_time(row: bytes):
    try:
        return (1, float(row.split()[2]))
    except (IndexError, ValueError):  # a row with no time, as a run's configuration line
        return (0, 0.0)


def flat(x, p=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from flat(v, f"{p}.{k}" if p else k)
    else:
        yield p, x


def explain(ta, tb, ca, cb, ra, rb):
    if ta != tb:
        i = next(
            (i for i, (x, y) in enumerate(zip(ta, tb)) if x != y), min(len(ta), len(tb))
        )
        print(f"  first differing step row, line {i + 1}:")
        for side, t in (("A", ta), ("B", tb)):
            print(f"    {side} {t[i][:300].decode() if i < len(t) else '<ends>'}")
        for side, d in (("A", ca - cb), ("B", cb - ca)):
            g = Counter(" ".join(r.decode().split()[0:4:3]) for r in d.elements())
            print(f"  rows only in {side}, by LP and event: {dict(g.most_common(8))}")
            if d.total() <= 20:
                print(
                    "".join(
                        f"    {r[:200].decode()}\n"
                        for r in sorted(d.elements(), key=by_time)
                    ),
                    end="",
                )
    if ra != rb:

        def key(r):
            return tuple(
                r["metadata"].get(k)
                for k in ("benchmark_phase", "conversation_id", "turn_index")
            )

        ua, ub = (
            {key(r): r for r in map(json.loads, d.elements())}
            for d in (ra - rb, rb - ra)
        )
        for k in sorted(ua.keys() & ub.keys(), key=str)[:5]:
            fa, fb = dict(flat(ua[k])), dict(flat(ub[k]))
            print(
                f"  client record {k}: "
                + str(
                    {
                        n: (fa.get(n), fb.get(n))
                        for n in sorted(fa.keys() | fb.keys())
                        if fa.get(n) != fb.get(n)
                    }
                )
            )
        print(
            f"  unmatched client records with no counterpart: A {len(ua.keys() - ub.keys())}, B {len(ub.keys() - ua.keys())}"
        )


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
        ca, cb = (Counter(ta), Counter(tb)) if ta != tb else (None, None)
        print(
            f"{a} {b}\t{'byte-identical' if csv[0] == csv[1] else 'DIFFERS'}\t{sum(ra.values())} records, "
            + ("identical" if ra == rb else f"differ: {only(ra, rb)} unmatched")
            + "\t"
            + ("byte-identical\t0 / 0" if ta == tb else f"DIFFER\t{only(ca, cb)}")
            + f" ({len(ta)} / {len(tb)})"
        )
        explain(ta, tb, ca, cb, ra, rb)
    for t in tags:
        print(
            json.dumps(
                {"run": t, **one_real.run_metrics(runs / t / "sim", True)}, default=str
            )
        )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
