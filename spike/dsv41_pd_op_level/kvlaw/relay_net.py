import bisect
import sys
from pathlib import Path

sys.path.insert(0, "/tmp/c5384/kvlaw")
import kvlaw
import relay

root = Path(sys.argv[1])
at = kvlaw.offsets(root / "clock_pairs.jsonl")
ev = relay.stamps(root / "decode/steps/intake.stamps")
apps = [e[0] for e in ev if e[2] == "app"]
bodies = [e for e in ev if e[2] == "body"]
P = {}
for path in sorted((root / "prefill/steps").glob("dp[0-9].jsonl")):
    P.update(kvlaw.side_steps(path))
ptid = {d["response_id"]: d["transfer_id"] for d in kvlaw.jl(root / "prefill/steps/transfers.jsonl")}
dtid = {d["response_id"]: d["transfer_id"] for d in kvlaw.jl(root / "decode/steps/transfers.jsonl")}
p_by = {ptid[s["rid"]]: s for s in P.values() if s.get("rid") in ptid}
D = kvlaw.side_steps(root / "decode/steps/dp0.jsonl")
net, lone = [], []
for slot, s in D.items():
    p = p_by.get(dtid.get(s.get("rid")))
    if p is None or slot >= len(bodies):
        continue
    i = bisect.bisect_right(apps, bodies[slot][0])
    if not i:
        continue
    app = apps[i - 1]
    y = (app - at(app) - p["enter"]) / 1e9 - (1.0404e-3 + 46.74e-9 * p["prompt"])
    net.append(y * 1e3)
    j = bisect.bisect_left(apps, app)
    if (j == 0 or app - apps[j - 1] > 2e7) and (j + 1 >= len(apps) or apps[j + 1] - app > 2e7):
        lone.append(y * 1e3)
for name, v in (("all", net), ("lone on D loop", lone)):
    print(name, len(v), "net relay ms p10/p25/p50/p75/p90", [round(kvlaw.pct(v, q), 2) for q in (10, 25, 50, 75, 90)], "<0:", sum(x < 0 for x in v))
