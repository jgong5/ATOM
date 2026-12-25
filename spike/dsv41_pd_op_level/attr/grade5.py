"""grade5.py ROOT LIST...: Table 1, P side, per real and price list: the prefill target gate's total error, per-step
p50 (p10, p90) and roofline share, each graded at 5 % (#5384's grade5.py, ROOT/<list>_<cell>/<real>.json). Stdlib."""
import json
import sys
from pathlib import Path

root, lists = Path(sys.argv[1]), sys.argv[2:]
print("| real | list | steps | total error | p50 (p10, p90) | roofline share | total | p50 | share |")
print("|---|---|---|---|---|---|---|---|---|")
for real in ("c8_r1", "c8_r2", "c128_r1", "c128_r2"):
    for v in lists:
        p = root / f"{v}_{real.split('_')[0]}" / f"{real}.json"
        if not p.exists():
            continue
        g = json.load(open(p))["gates"]["prefill target"]
        te, p50, p10, p90 = g["total_error"], g["step_p50"], g["step_p10"], g["step_p90"]
        sh = g["methods"]["roofline_share"]
        ok = lambda x: "pass" if abs(x) <= 0.05 else "fail"
        print(f"| {real} | {v} | {g['steps']} | {te:+.2%} | {p50:+.1%} ({p10:+.1%}, {p90:+.1%}) | {sh:.2%} | {ok(te)} | {ok(p50)} | {ok(sh)} |")
