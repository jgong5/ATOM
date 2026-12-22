"""The screen's old and new points and Pareto frontiers, as Markdown.

    python3 spike/5372/screen_table.py OLD.jsonl... -- NEW.jsonl...

Each file holds `dsv41roof/bin/summ.py` rows (one per point: case, conc, x =
1000 / ITL p90, y = tok/s per GPU, ttft_ms). The screen is cases 1-8 at
c1, 16, 64, 128, 256, 512 and 1024; a later row of a point replaces an earlier
one. The frontier is the dashboard's: every point no other point matches or
beats on both x and y.
"""

import json
import sys

CONCS = (1, 16, 64, 128, 256, 512, 1024)


def load(paths):
    rows = {}
    for path in paths:
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                if r["case"] <= 8 and r["conc"] in CONCS:
                    rows[r["case"], r["conc"]] = r
    return rows


def frontier(rows):
    pts = list(rows.values())
    front = [
        p
        for p in pts
        if not any(
            q is not p
            and q["x"] >= p["x"]
            and q["y"] >= p["y"]
            and (q["x"] > p["x"] or q["y"] > p["y"])
            for q in pts
        )
    ]
    return sorted((p["case"], p["conc"]) for p in front)


def main(argv):
    cut = argv.index("--")
    old, new = load(argv[:cut]), load(argv[cut + 1 :])
    print("| Point | x old | x new | dx | y old | y new | dy | TTFT p90 old / new, s |")
    print("|---|--:|--:|--:|--:|--:|--:|--:|")
    for key in sorted(old):
        o, n = old[key], new.get(key)
        tag = f"R{key[0]} c{key[1]}"
        if n is None:
            print(f"| {tag} | {o['x']:.1f} | - | - | {o['y']:,.0f} | - | - | - |")
            continue
        dx, dy = n["x"] / o["x"] - 1, n["y"] / o["y"] - 1
        t = f"{o['ttft_ms'][2] / 1000:.2f} / {n['ttft_ms'][2] / 1000:.2f}"
        print(
            f"| {tag} | {o['x']:.1f} | {n['x']:.1f} | {dx:+.1%} | {o['y']:,.0f} "
            f"| {n['y']:,.0f} | {dy:+.1%} | {t} |"
        )
    fo = frontier(old)
    complete = set(new) == set(old)
    fn = frontier(new) if complete else None
    fmt = lambda f: ", ".join(f"R{c} c{k}" for c, k in f)
    print()
    print(f"Frontier old: {fmt(fo)}")
    if fn is None:
        print(f"Frontier new: incomplete, {len(new)} of {len(old)} points")
        return
    print(f"Frontier new: {fmt(fn)}")
    print(
        f"Frontier layouts old {sorted({c for c, _ in fo})}, "
        f"new {sorted({c for c, _ in fn})}: {'same' if {c for c, _ in fo} == {c for c, _ in fn} else 'changed'}"
    )


if __name__ == "__main__":
    main(sys.argv[1:])
