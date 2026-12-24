"""#5641's option (d), a what-if never landed: laws over a DP exchange's
per-rank rows for RCCL's splits with no rest, fitted on stated splits alone.

    PYTHONPATH=<tree> python3 split_law.py --held UNIT --out LAW_JSON UNIT...

Every RCCL DP exchange point the UNITs hold whose split states a rest, of
the held UNIT's families, fits each law of `fit.ops.SPLIT_LAWS` per op, by
least squares in relative error: over every such point, and over those of
at least half the least held point's bytes, the range the held points span. Each is graded on the held UNIT's points,
none of which states a rest, point by point against 5% (`fit.ops.LIMIT`).
The law and points whose worst held-out error over both ops is least are written to
LAW_JSON, the file COMPASS_SPLIT_LAW names for the what-if re-pricing.
"""

import argparse
import itertools
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from coll_rest import lines_of


def points(units) -> list:
    """Each RCCL DP exchange point `units` hold, once: its op, family less
    its rest and kernel, every rank's rows, bytes, cold time and rest."""
    from compass.engines.atom.bench.ops import exchange, rank_rows

    seen, out = set(), []
    for unit in units:
        for p in lines_of(Path(unit)):
            if "refused" in p or not p.get("cold_ns") or p["token"] in seen:
                continue
            seen.add(p["token"])
            leaf = json.loads(p["leaf"])
            fam, nbytes = exchange(leaf)
            base = json.loads(fam)[1]
            if base.pop("path", "rccl") == "aiter" or "rest" not in base:
                continue
            rest = base.pop("rest")
            out.append(
                {
                    "op": p["op"],
                    "base": json.dumps(base, sort_keys=True),
                    "rows": rank_rows(leaf),
                    "bytes": nbytes,
                    "ns": p["cold_ns"],
                    "rest": rest,
                }
            )
    return out


def fitted(train: list, form: str, feats: tuple) -> dict:
    """The law of `form` over `feats` and a constant least off `train` in
    relative error: least squares over time's share for a linear law, over
    its log for a power one."""
    import math

    import numpy as np

    from compass.pricing.op.fit.ops import split_features

    names = ("1", *feats)
    x = [split_features(p["rows"], p["bytes"]) for p in train]
    if form == "power":
        a = [[1.0, *(math.log(f[n]) for n in feats)] for f in x]
        b = [math.log(p["ns"]) for p in train]
    else:
        a = [[f[n] / p["ns"] for n in names] for f, p in zip(x, train)]
        b = [1.0] * len(train)
    coef = np.linalg.lstsq(np.array(a), np.array(b), rcond=None)[0]
    return {"form": form, "coef": dict(zip(names, map(float, coef)))}


def error(law: dict, p: dict) -> float:
    from compass.pricing.op.fit.ops import split_ns

    return split_ns(law, p["rows"], p["bytes"]) / p["ns"] - 1


def main(argv) -> None:
    from compass.pricing.op.fit.ops import LIMIT, SPLIT_LAWS

    ap = argparse.ArgumentParser(prog="split_law.py")
    ap.add_argument("--held", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("units", nargs="+")
    args = ap.parse_args(argv)
    held = points([args.held])
    assert all(p["rest"] is None for p in held), "a held point states a rest"
    bases = {(p["op"], p["base"]) for p in held}
    stated = [
        p
        for p in points(args.units)
        if p["rest"] is not None and (p["op"], p["base"]) in bases
    ]
    ops = sorted({p["op"] for p in held})
    least = {op: min(p["bytes"] for p in held if p["op"] == op) for op in ops}
    sets = {  # every stated point, and those from half the least held bytes
        "every": stated,
        "in range": [p for p in stated if 2 * p["bytes"] >= least[p["op"]]],
    }
    for name, train in sets.items():
        counts = [sum(p["op"] == op for p in train) for op in ops]
        print(f"{name}: {counts} stated points to fit, of {ops}")
    print(
        "points | law | op | fit median / worst | held median / worst | held within 5%"
    )
    laws, worst = {}, {}
    for (set_, train), (name, (form, feats)) in itertools.product(
        sets.items(), SPLIT_LAWS.items()
    ):
        key = set_, name
        laws[key] = {}
        for op in ops:
            law = fitted([p for p in train if p["op"] == op], form, feats)
            laws[key][op] = law | {"law": name, "points": set_}
            fit = [abs(error(law, p)) for p in train if p["op"] == op]
            got = [abs(error(law, p)) for p in held if p["op"] == op]
            worst[key] = max(worst.get(key, 0), max(got))
            print(
                f"{set_} | {name} | {op.split(':')[1]} | "
                f"{100 * statistics.median(fit):.1f}% / {100 * max(fit):.1f}% | "
                f"{100 * statistics.median(got):.1f}% / {100 * max(got):.1f}% | "
                f"{sum(g <= LIMIT for g in got)} of {len(got)}"
            )
    best = min(worst, key=worst.get)
    every = [abs(error(laws[best][p["op"]], p)) for p in held]
    print(
        f"best: {best[1]} on {best[0]} points, held median "
        f"{100 * statistics.median(every):.1f}%, worst {100 * max(every):.1f}%, "
        f"{sum(e <= LIMIT for e in every)} of {len(every)} within 5%"
    )
    for p in sorted(held, key=lambda p: (p["op"], p["bytes"])):
        e = error(laws[best][p["op"]], p)
        print(
            f"  {p['op'].split(':')[1]} {p['rows']} {p['ns'] / 1e3:.1f} us: {100 * e:+.1f}%"
        )
    Path(args.out).write_text(json.dumps(laws[best], indent=1, sort_keys=True))


if __name__ == "__main__":
    main(sys.argv[1:])
