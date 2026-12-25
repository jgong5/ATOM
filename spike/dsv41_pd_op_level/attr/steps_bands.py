"""steps_bands.py STEPS_JSONL...: steps_kinds.py's per-step lines per real: per token band of the priced rank, the
steps' total error and p50, and per op kind its priced and roofline seconds, MORI's apart. Stdlib only."""
import json
import statistics as st
import sys
from collections import defaultdict

BANDS = ((0, 512), (512, 2048), (2048, 8192), (8192, 1 << 30))
for path in sys.argv[1:]:
    rows = [json.loads(x) for x in open(path)]
    print(f"== {path}: {len(rows)} steps, real {sum(r['real'] for r in rows):.1f} s, priced {sum(r['priced'] for r in rows):.1f} s")
    for lo, hi in BANDS:
        b = [r for r in rows if lo <= r["tokens"] < hi]
        if not b:
            continue
        real, priced = sum(r["real"] for r in b), sum(r["priced"] for r in b)
        kinds = defaultdict(lambda: [0.0, 0.0])
        for r in b:
            for k, (s, roof, _) in r["kinds"].items():
                kinds[k][0] += s
                kinds[k][1] += roof
        top = sorted(kinds.items(), key=lambda kv: -kv[1][0])[:6]
        print(f"  {lo}-{hi}: {len(b)} steps, total {priced / real - 1:+.1%}, p50 {st.median(r['priced'] / r['real'] - 1 for r in b):+.1%}, "
              f"roofline {sum(v[1] for v in kinds.values()) / priced:.1%}; " + "; ".join(f"{k.split('.')[-2] if '.' in k else k} {v[0]:.1f}/{v[1]:.1f}" for k, v in top))
