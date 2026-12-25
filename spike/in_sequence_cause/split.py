"""split.py OUT.jsonl... [--pass OPS_JSONL...]: #5880's E1/E2 records by shape, stdlib only.

Per shape, the mean over its two-stream regions of each region's median over rounds, in us:
  unit     T(region + add) timed alone, outside the pass: what a price list would hold by rung
  alone    the region's longest branch's leaves and the add, each timed alone (A A A A), summed
  E1 out   the unit's extra over `alone`, timed alone outside the pass, as region / add
  E1 in    the same in the pass, after the 64 units before it, as region / add
  pass     the extra the pass's own in-sequence point read, region / add (`--pass`: #5608's ops.jsonl)
  E2       the two branches one after the other on one stream, with the add, less `unit`
and the spread of the per-region `E1 out` and `E1 in` totals (min to max).
"""

import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path


def records(paths):
    for p in paths:
        for line in Path(p).read_text().splitlines():
            j = json.loads(line)
            if j.get("experiment") == "E1":
                yield j


def passes(paths):
    """By (part, shape), the mean region and add extra the pass's in-sequence point read, as units.py reads it."""
    got = {}
    for p in paths:
        for line in Path(p).read_text().splitlines():
            if '"compass.in_sequence"' not in line:
                continue
            j = json.loads(line)
            q = j["sequence"]
            rg = [u[0] is None for u in q]
            ra = sum(v["alone_ns"] for v in j["regions"].values()) / max(1, sum(rg))
            reg = [st.median(u[2:]) - ra for u, r in zip(q, rg) if r]
            add = []
            for i, r in enumerate(rg):
                k = (
                    next(
                        (
                            n
                            for n in range(i + 1, len(q))
                            if not rg[n] and q[n][1] > 300
                        ),
                        None,
                    )
                    if r
                    else None
                )
                if k is not None:
                    add.append(st.median(q[k][2:]) - q[k][1])
            got[(j["part"], j["shape"])] = (st.fmean(reg) / 1e3, st.fmean(add) / 1e3)
    return got


def main(argv):
    cut = argv.index("--pass") if "--pass" in argv else len(argv)
    ref = passes(argv[cut + 1 :])
    by = defaultdict(list)
    for j in records(argv[:cut]):
        by[(j["part"], j["shape"], j.get("queues", ""))].append(j)
    print(
        "| part | shape | regions | unit us | alone us | E1 out region / add | E1 in region / add | pass region / add | E2 serial - unit | E1 out spread | E1 in spread |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for (part, shape, _), rs in sorted(
        by.items(), key=lambda kv: (kv[0][0], int(kv[0][1].split("B=")[1].split()[0]))
    ):
        m = [{k: st.median(v) / 1e3 for k, v in r["ns"].items()} for r in rs]
        a_long = [r["alone_longest_ns"] / 1e3 for r in rs]
        a_tail = [r["alone_tail_ns"] / 1e3 for r in rs]
        out_r = [x["region"] - a for x, a in zip(m, a_long)]
        out_a = [x["region_add"] - x["region"] - a for x, a in zip(m, a_tail)]
        in_r = [x["pass_region"] - a for x, a in zip(m, a_long)]
        in_a = [x["pass_region_add"] - x["pass_region"] - a for x, a in zip(m, a_tail)]
        out_t = [r + a for r, a in zip(out_r, out_a)]
        in_t = [r + a for r, a in zip(in_r, in_a)]
        e2 = [x["serial_add"] - x["region_add"] for x in m]
        p = ref.get((part, shape))
        f = st.fmean
        print(
            f"| {part} | {shape} | {len(rs)} | {f(x['region_add'] for x in m):.1f} | {f(a + b for a, b in zip(a_long, a_tail)):.1f} "
            f"| {f(out_r):.1f} / {f(out_a):.1f} | {f(in_r):.1f} / {f(in_a):.1f} | "
            + (f"{p[0]:.1f} / {p[1]:.1f}" if p else "-")
            + f" | {f(e2):+.1f} | {min(out_t):.1f} to {max(out_t):.1f} | {min(in_t):.1f} to {max(in_t):.1f} |"
        )


if __name__ == "__main__":
    main(sys.argv[1:])
