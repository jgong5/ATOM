"""attr_band.py ATTR.json [LO HI]...: #5075's trace_attr.py output (its prefill steps' per-rank kinds, each
[in-situ s, priced s] or, from #5384 (e)'s, [in-situ s, priced s, of it by roofline s]) summed per token band of
the rank's own query tokens; per band, each kind's in-situ and priced seconds and the seconds priced over in
situ, kinds ranked by how far off they are, MORI's dispatch and combine under their kinds whether or not the
kernel map named them. Beside it, per band of the group's most tokens on a rank, the DP group's step as a grade
reads it: the group priced as its costliest rank against the step's time, p50 and on totals. Stdlib only.
"""

import itertools
import json
import statistics
import sys
from collections import defaultdict

MORI = {
    "unmapped: EpDispatchIntraNodeKernel_fp8_ocp": "mori.ops.dispatch_combine:EpDispatchCombineOp.dispatch",
    "unmapped: EpCombineIntraNodeKernel_bf16_nop2p": "mori.ops.dispatch_combine:EpDispatchCombineOp.combine",
}

with open(sys.argv[1]) as f:
    d = json.load(f)
edges = [int(x) for x in sys.argv[2:]] or [0, 512, 2048, 8192, 1 << 20]
bands = list(itertools.pairwise(edges))
agg = {b: defaultdict(lambda: [0.0, 0.0, 0.0]) for b in bands}
steps = defaultdict(int)
group = defaultdict(list)
for s in d["prefill_steps"]:
    ranks = [r for r in s["ranks"] if r.get("priced") is not None and r.get("kinds")]
    for r in ranks:
        b = next((b for b in bands if b[0] <= r["q"] < b[1]), None)
        if b is None:
            continue
        steps[b] += 1
        for k, v in r["kinds"].items():
            x = agg[b][MORI.get(k, k)]
            for i, y in enumerate(v):
                x[i] += y
    if ranks and len(ranks) == len(s["ranks"]):
        b = next((b for b in bands if b[0] <= max(r["q"] for r in ranks) < b[1]), None)
        real = max(r["d_target"] for r in ranks)
        if b is not None and real > 0:
            group[b].append((max(r["priced"] for r in ranks), real))
for b in bands:
    if not steps[b]:
        continue
    rows = sorted(agg[b].items(), key=lambda kv: -abs(kv[1][1] - kv[1][0]))
    real = sum(v[0] for _, v in rows)
    priced = sum(v[1] for _, v in rows)
    roof = sum(v[2] for _, v in rows)
    print(
        f"\n== tokens {b[0]}-{b[1] - 1}: {steps[b]} rank-steps, kernels {real:.3f} s, priced {priced:.3f} s"
        f" ({roof:.3f} s by roofline)"
    )
    if g := group[b]:
        errs = [p / r - 1 for p, r in g]
        total = sum(p for p, _ in g) / sum(r for _, r in g) - 1
        print(
            f"   DP group steps {len(g)}, priced as the costliest rank against the step: on totals"
            f" {total:+.1%}, p50 {statistics.median(errs):+.1%}"
        )
    print(
        "| kind | in situ s | priced s | of it roofline s | priced / in situ | priced over in situ s |"
    )
    print("|---|---|---|---|---|---|")
    for k, (rl, pr, rf) in rows[:14]:
        ratio = f"{pr / rl:.2f}" if rl > 1e-6 else "-"
        print(
            f"| {k[:70]} | {rl:.3f} | {pr:.3f} | {rf:.3f} | {ratio} | {pr - rl:+.3f} |"
        )
