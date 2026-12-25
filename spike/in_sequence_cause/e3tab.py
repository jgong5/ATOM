"""e3tab.py OUT.jsonl... [--pass OPS_JSONL...]: #5880's E3 by rung and kind, us, stdlib only.

Per kind: its leaf's time alone (its point), a launch back to back (T(A..A) / N), a launch after the kernel the pass
runs before it (T(BA) - T(B)) / N), the time a switch adds ((T(BA) - T(A) - T(B)) / 2N), and with --pass the
extra a launch of that kind reads in #5608's graph-order pass (outside the regions and the kernels after joins).
"""

import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path


def passes(paths):
    """By (shape, kind), the mean extra a launch reads in the graph-order pass."""
    got = defaultdict(list)
    for p in paths:
        for line in Path(p).read_text().splitlines():
            if '"compass.in_sequence"' not in line:
                continue
            j = json.loads(line)
            if j["part"] != "target":
                continue
            q = j["sequence"]
            rg = [u[0] is None for u in q]
            after = {
                next(
                    (n for n in range(i + 1, len(q)) if not rg[n] and q[n][1] > 300),
                    None,
                )
                for i, r in enumerate(rg)
                if r
            }
            for i, u in enumerate(q):
                if not rg[i] and i not in after and u[1] > 300:
                    got[(j["shape"], u[0])].append((st.median(u[2:]) - u[1]) / 1e3)
    return {k: st.fmean(v) for k, v in got.items()}


def main(argv):
    cut = argv.index("--pass") if "--pass" in argv else len(argv)
    ref = passes(argv[cut + 1 :])
    rows = [json.loads(x) for p in argv[:cut] for x in Path(p).read_text().splitlines()]
    rows = [r for r in rows if r.get("experiment") == "E3"]
    print(
        "| shape | kind | N | alone | back to back | after the kernel before it | a switch | in the pass |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for r in sorted(
        rows, key=lambda r: (int(r["shape"].split("B=")[1].split()[0]), -r["switch_ns"])
    ):
        m = {k: st.median(v) / 1e3 for k, v in r["ns"].items()}
        n = r["n"]
        p = ref.get((r["shape"], r["kind"]))
        print(
            f"| {r['shape']} | {r['kind'][-48:]} | {n} | {r['alone_ns'] / 1e3:.2f} | {m['a'] / n:.2f} | {(m['ba'] - m['b']) / n:.2f} "
            f"| {r['switch_ns'] / 1e3:+.2f} | "
            + (f"{p:+.2f}" if p is not None else "-")
            + " |"
        )


if __name__ == "__main__":
    main(sys.argv[1:])
