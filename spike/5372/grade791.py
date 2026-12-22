"""grade791.py VIEWS GRADE POINT=SIM [POINT=SIM ...]: wuhuikx/LLM-Booster#791's grade of DeepSeek-V4.1 simulated runs.

#791's grade/<POINT>.jsonl row holds, per metric, the signed error in % of its simulated run against the mean of
POINT's real runs (`reals`): TTFT P90 is one_real.py's `p90 TTFT`, TPOT P90 its `TPOT p90 ms`, thr/GPU its
`throughput per GPU`. The reals' metrics are read from VIEWS (#791's views/one_*.txt: a `real record PATH` line,
then a last line holding the real's and the simulated run's metrics); each SIM's are one_real.py's `run_metrics`.
#791 pruned its runs' per-request exports, so its own runs cannot be regraded: `published` is its row.
Prints one JSON line a point. Run in a container with PYTHONPATH=$T: it imports $T/scripts/compass/one_real.py.
"""

import importlib.util
import json
import os
import re
import sys
from pathlib import Path

METRICS = {
    "TTFT P90": "p90 TTFT",
    "TPOT P90": "TPOT p90 ms",
    "thr/GPU": "throughput per GPU",
}
CELL_A = {"dpa4": "cellA2", "depa2": "depa2"}


def real_metrics(views: Path) -> dict:
    """Each real record's metrics, by its path, from the views one_real.py wrote."""
    out = {}
    for f in sorted(views.glob("one_*.txt")):
        lines = f.read_text().splitlines()
        path = next(
            (l.split()[2].rstrip(":") for l in lines if l.startswith("real record ")),
            None,
        )
        last = next((json.loads(l) for l in reversed(lines) if l.startswith("{")), None)
        if path and last:
            out[path] = last["real"]
    return out


def real_paths(point: str, reals, known: dict) -> list:
    """The real records POINT's grade row names: Cell A's under p752, Cell B's views/real_<name>_c<C>_<s>."""
    cell, _, tail = point.partition("_")
    names = reals.split(",") if isinstance(reals, str) else reals
    if cell in CELL_A:
        return [
            f"/var/tmp/perzhang_compass/p752/{CELL_A[cell]}/a_c{tail}/{r}"
            for r in names
        ]
    c = re.search(r"(\d+)$", tail).group(1)
    out = []
    for r in names:
        hit = [p for p in known if Path(p).name.startswith(f"real_{r}_c{c}_")]
        if len(hit) != 1:
            raise SystemExit(f"{point}: real {r} at c{c} names {len(hit)} views")
        out += hit
    return out


def main(argv) -> int:
    if len(argv) < 3:
        print(__doc__, file=sys.stderr)
        return 2
    views, grade = Path(argv[0]), Path(argv[1])
    spec = importlib.util.spec_from_file_location(
        "one_real", Path(os.environ["T"]) / "scripts/compass/one_real.py"
    )
    one_real = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(one_real)
    known = real_metrics(views)
    rows = {
        f.stem: json.loads(f.read_text().splitlines()[0])
        for f in sorted(grade.glob("*.jsonl"))
    }
    for point, sim in (a.split("=", 1) for a in argv[2:]):
        reals = [known[p] for p in real_paths(point, rows[point]["reals"], known)]
        got = one_real.run_metrics(Path(sim), True)
        out = {"point": point, "sim": str(sim), "requests": got["requests"]}
        for key, name in METRICS.items():
            real = sum(r[name] for r in reals) / len(reals)
            out[key] = 100 * (got[name] - real) / real
            out[key + " published"] = rows[point][key]
        print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
