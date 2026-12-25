# SPDX-License-Identifier: MIT
"""fitcmp.py OLD NEW BOUND: two step linear law fit reports (compass fit steps --out DIR's step_linear_law.json), each
vector's samples, dropped rows, centre and MAD and its all-rows centre and MAD, old beside new; then whether each
vector both reports holds moved its centre and MAD (fitted and all-rows) by at most BOUND percentage points.
The exit bounds of #5809: the prefill law's target vector ("prefill") 1 point, calD's decode rungs 0.5."""
import json
import sys

old, new = (json.load(open(p))["report"]["vectors"] for p in sys.argv[1:3])
bound = float(sys.argv[3])


def row(v):
    a = v.get("all_rows", {})
    return [v.get("samples"), v.get("dropped"), v["centre"] * 100, v["mad"] * 100, a.get("centre", 0) * 100, a.get("mad", 0) * 100]


print(f"{'vector':>10} {'samples':>15} {'dropped':>13} {'centre %':>17} {'MAD %':>15} {'all-rows centre %':>19} {'all-rows MAD %':>17}")
worst = []
for name in sorted(old.keys() | new.keys(), key=lambda n: (not n.isdigit(), int(n) if n.isdigit() else 0, n)):
    if name not in old or name not in new:
        print(f"{name:>10} only in the {'new' if name in new else 'old'} report: {row(new.get(name) or old[name])}")
        continue
    o, n = row(old[name]), row(new[name])
    move = max(abs(n[i] - o[i]) for i in range(2, 6))
    worst.append((move, name))
    print(f"{name:>10} {o[0]:>7}/{n[0]:<7} {o[1]:>6}/{n[1]:<6} {o[2]:>+8.2f}/{n[2]:<+8.2f} {o[3]:>7.2f}/{n[3]:<7.2f} "
          f"{o[4]:>+9.2f}/{n[4]:<+9.2f} {o[5]:>8.2f}/{n[5]:<8.2f} moved {move:.2f}")
over = [w for w in worst if w[0] > bound]
print(f"largest move {max(worst)[0]:.2f} points ({max(worst)[1]}); {len(over)} of {len(worst)} vectors beyond {bound} points"
      + (f": {', '.join(n for _, n in sorted(over, reverse=True))}" if over else ""))
