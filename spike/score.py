#!/usr/bin/env python3
"""score.py REALS RUNS [--summary]: the host-form table, one row a run: each arm's signed error of TTFT p90, TPOT p90
and tok/s per GPU against the mean of its point's graded real runs, as the LLM-Booster dashboard scores (one run's
value / the mean of the reals' values - 1). Values are scripts/compass/one_real.py's `run_metrics` at this tree.

REALS holds spike/reals.sh's copies; RUNS holds spike/run.sh's runs, RUNS/<cell>_<point>_<arm><n>/sim; one is scored once its run.log says
it ended with both return codes 0. Per point it
first checks the scoring: the reals' means against the graded real values (spike/points.tsv) and, where the graded
simulated run is still there, its errors against the graded ones. An arm (a) row gives its distance from the graded
draw's errors in points. An arm with several scored runs at a point closes the point with its spread: each error's
least..greatest over them and their medians. With --summary, each scored run's client summary (every
`run_metrics` value) follows as one JSON line. Run from / with PYTHONPATH naming the tree.
"""
import importlib.util
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("one_real", HERE.parent / "scripts/compass/one_real.py")
one_real = importlib.util.module_from_spec(spec)
spec.loader.exec_module(one_real)
# each column's run_metrics name and its factor to the table's unit (ms, ms, tok/s/GPU)
COLUMNS = (("TTFT p90", "p90 TTFT", 1000), ("TPOT p90", "TPOT p90 ms", 1), ("tok/s/GPU", "throughput per GPU", 1))


def values(run: Path, simulated: bool, out: dict) -> list:
    m = one_real.run_metrics(run, simulated)
    out[str(run)] = m
    return [None if m[k] is None else m[k] * f for _, k, f in COLUMNS]


def err(sim, real):
    return None if sim is None or not real else 100 * (sim / real - 1)


def pct(x, d=2):
    return "-" if x is None else f"{x:+.{d}f}"


def main(argv):
    reals, runs = Path(argv[0]), Path(argv[1])
    copy = lambda p: reals / p.removeprefix("/var/tmp/").replace(":", "_")  # noqa: E731 (reals.sh's layout)
    summaries = {}
    print("cell\tpoint\trun\tTTFT p90 %\tTPOT p90 %\ttok/s/GPU %\tgraded %\tarm (a) - graded, pt")
    for line in (HERE / "points.tsv").read_text().splitlines():
        if line.startswith("#"):
            continue
        cell, point, draw, _, *f = line.split("\t")
        graded, real_graded, real_dirs, graded_sim = list(map(float, f[0:3])), list(map(float, f[3:6])), f[6], f[7]
        if not all((copy(r) / one_real.RECORDS).is_file() for r in real_dirs.split(",")):
            print(f"{cell}\t{point}\treals not in {reals}")
            continue
        rv = [values(copy(r), False, summaries) for r in real_dirs.split(",")]
        mean = [sum(v[i] for v in rv) / len(rv) for i in range(3)]
        g = "/".join(pct(x, 1) for x in graded)
        print(f"{cell}\t{point}\treals' mean\t" + "\t".join(f"{m:.6g}" for m in mean)
              + f"\tgraded reals {'/'.join(f'{x:g}' for x in real_graded)}\t"
              + "/".join(pct(err(m, x), 2) for m, x in zip(mean, real_graded)) + " % apart")
        if graded_sim != "-" and copy(graded_sim).is_dir():
            e = [err(s, m) for s, m in zip(values(copy(graded_sim), True, summaries), mean)]
            print(f"{cell}\t{point}\tgraded {draw}\t" + "\t".join(pct(x) for x in e) + f"\t{g}\t"
                  + "/".join(pct(a - b) for a, b in zip(e, graded)))
        by_arm = {}
        for run in sorted(runs.glob(f"{cell}_{point}_[abc]*")):
            log = run / "run.log"  # spike/run.sh's: a run is scored once it ended whole
            if not (log.is_file() and "client rc=0 deploy rc=0" in log.read_text()):
                continue
            e = [err(s, m) for s, m in zip(values(run / "sim", True, summaries), mean)]
            arm = run.name[len(f"{cell}_{point}_")]
            by_arm.setdefault(arm, []).append(e)
            d = [a - b if a is not None else None for a, b in zip(e, graded)] if arm == "a" else None
            print(f"{cell}\t{point}\t{run.name}\t" + "\t".join(pct(x) for x in e) + f"\t{g}\t"
                  + ("" if d is None else "/".join(pct(x) for x in d)))
        for arm, es in by_arm.items():
            cols = [sorted(x[i] for x in es if x[i] is not None) for i in range(3)]
            if len(es) > 1 and all(cols):
                print(f"{cell}\t{point}\tarm {arm}: {len(es)} runs, least..greatest\t"
                      + "\t".join(f"{pct(c[0])}..{pct(c[-1])}" for c in cols)
                      + "\tmedian " + "/".join(pct(statistics.median(c)) for c in cols) + "\t")
    if "--summary" in argv:
        for k, m in summaries.items():
            print(json.dumps({"run": k, **{n: (round(v, 6) if isinstance(v, float) else v) for n, v in m.items()}}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
