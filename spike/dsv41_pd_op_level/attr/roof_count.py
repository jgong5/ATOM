"""roof_count.py ROOFLINE_JSON STEPS_JSONL: one real's prefill target seconds that fall to roofline or a declined gap,
per kind and reason (`reasons_side.sh`'s <real>.roofline.json), and what each kind's roofline seconds come to at the
nearest measured point's unit price, in points of the real's time: for each step and kind priced partly by roofline
(`steps_kinds.py`'s <real>.steps.jsonl), the kind's list-priced seconds per token of the step with the nearest token
count where the list priced it whole, times the step's tokens, in place of its priced seconds. Stdlib only."""
import bisect
import json
import sys
from collections import defaultdict

roof = json.load(open(sys.argv[1]))["prefill target"]
by = defaultdict(lambda: [0.0, 0])
for b in roof["by"]:
    key = (b["kind"].split(".")[-2] if "." in b["kind"] else b["kind"], b["class"], b["reason"][:60])
    by[key][0] += b["seconds"]
    by[key][1] += b["terms"]
rows = [json.loads(x) for x in open(sys.argv[2])]
real = sum(r["real"] for r in rows)
print(f"roofline {roof['roofline_s']:.1f} s of priced {roof['priced_s']:.1f} s ({roof['roofline_s'] / roof['priced_s']:.1%}); real {real:.1f} s")
kinds = defaultdict(float)
for (k, c, why), (s, n) in sorted(by.items(), key=lambda kv: -kv[1][0])[:14]:
    print(f"  {s:7.2f} s {n:6d} terms  {k[:34]:34s} {c:9s} {why}")
# unit prices: per kind, steps priced whole by the list, seconds per token, by tokens
whole = defaultdict(list)
for r in rows:
    for k, (s, rf, _) in r["kinds"].items():
        if rf == 0 and s > 0 and r["tokens"] > 0:
            whole[k].append((r["tokens"], s / r["tokens"]))
for k in whole:
    whole[k].sort()
gain = defaultdict(float)
for r in rows:
    for k, (s, rf, _) in r["kinds"].items():
        if rf <= 0 or not whole.get(k) or r["tokens"] <= 0:
            continue
        xs = [t for t, _ in whole[k]]
        j = bisect.bisect_left(xs, r["tokens"])
        near = min((i for i in (j - 1, j) if 0 <= i < len(xs)), key=lambda i: abs(xs[i] - r["tokens"]))
        gain[k] += whole[k][near][1] * r["tokens"] - s
tot = sum(gain.values())
print(f"at the nearest measured step's unit price: {tot:+.1f} s, {100 * tot / real:+.1f} points of real; by kind: "
      + ", ".join(f"{k.split('.')[-2] if '.' in k else k} {100 * v / real:+.1f}" for k, v in sorted(gain.items(), key=lambda kv: -abs(kv[1]))[:7]))
