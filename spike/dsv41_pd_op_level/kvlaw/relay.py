"""#5384 lever (d): the prefill-to-decode relay under early handoff, from an ungraded pair record's subset.

    python3 -I relay.py RECORD_DIR [D_RANK]

Per request joined by transfer id (P's and D's response ids differ): P's seq's first step entry (the
early answer leaves at the scheduler's first commit to it, `kv.connector`'s early handoff), D's app call for
it (D's k-th ``body`` stamp's app call is D seq k's, on D's clock moved onto P's by clock_pairs.jsonl), and the
body's bytes. Prints the relay's distribution, and fits ``fixed_s + bytes x per_byte_s`` on relative error
over the requests alone on D's API loop (no other app call within LONE_S before or after), the term's form
`compass.pricing.step.step_linear_fit.fit_relay` fits."""

import bisect
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import kvlaw

LONE_S = 0.020


def stamps(path):
    with open(path) as f:
        rows = [line.split() for line in f]
    return sorted((int(r[3]), int(r[0]), r[2], int(r[4])) for r in rows)


def fit(xs):
    """``a + b x`` minimising the sum of ((a + b x) / y - 1)^2, a and b at least 0."""
    s11 = sum(1 / y**2 for _, y in xs)
    s12 = sum(x / y**2 for x, y in xs)
    s22 = sum(x * x / y**2 for x, y in xs)
    t1 = sum(1 / y for _, y in xs)
    t2 = sum(x / y for x, y in xs)
    det = s11 * s22 - s12 * s12
    a, b = (t1 * s22 - t2 * s12) / det, (s11 * t2 - s12 * t1) / det
    if b < 0:
        a, b = t1 / s11, 0.0
    if a < 0:
        a, b = 0.0, t2 / s22
    return a, b


def main(root, rank=0):
    root = Path(root)
    at = kvlaw.offsets(root / "clock_pairs.jsonl")
    ev = stamps(root / "decode/steps/intake.stamps")
    apps = [e[0] for e in ev if e[2] == "app"]
    bodies = [e for e in ev if e[2] == "body"]
    app_of = []
    for b in bodies:
        i = bisect.bisect_right(apps, b[0])
        app_of.append(apps[i - 1] if i else None)
    P = {}
    for path in sorted((root / "prefill/steps").glob("dp[0-9].jsonl")):
        P.update(kvlaw.side_steps(path))
    ptid = {
        d["response_id"]: d["transfer_id"]
        for d in kvlaw.jl(root / "prefill/steps/transfers.jsonl")
    }
    dtid = {
        d["response_id"]: d["transfer_id"]
        for d in kvlaw.jl(root / "decode/steps/transfers.jsonl")
    }
    p_by = {ptid[s["rid"]]: s for s in P.values() if s.get("rid") in ptid}
    D = kvlaw.side_steps(root / f"decode/steps/dp{rank}.jsonl")
    rows = []
    for slot, s in D.items():
        p = p_by.get(dtid.get(s.get("rid")))
        if p is None or slot >= len(bodies) or app_of[slot] is None:
            continue
        app = app_of[slot]
        rows.append(
            (app, (app - at(app) - p["enter"]) / 1e9, bodies[slot][3], p["prompt"])
        )
    rel = [r[1] * 1e3 for r in rows]
    print(f"== {root}: {len(rows)} requests; relay (D app call - P first entry) ms")
    print(
        "   p10 {:.1f}  p25 {:.1f}  p50 {:.1f}  p75 {:.1f}  p90 {:.1f}".format(
            *tuple(kvlaw.pct(rel, q) for q in (10, 25, 50, 75, 90))
        )
    )
    lone = []
    for app, took, nbytes, prompt in rows:
        i = bisect.bisect_left(apps, app)
        before = apps[i - 1] if i else -(1 << 62)
        after = apps[i + 1] if i + 1 < len(apps) else 1 << 62
        if app - before > LONE_S * 1e9 and after - app > LONE_S * 1e9 and took > 0:
            lone.append((nbytes, took, prompt))
    if len(lone) > 10:
        # net of prefill's loop building the answer (COMPASS_HTTP_ADMIT's loop terms, pair params loop.json: 1.04 ms + 46.7 ns a prompt
        # token, wuhuikx/LLM-Booster#752), which the sim charges on prefill's loop before the relay starts
        net = [
            (x, y - (1.0404e-3 + 46.74e-9 * pr))
            for x, y, pr in lone
            if y - (1.0404e-3 + 46.74e-9 * pr) > 0
        ]
        a2, b2 = fit(net)
        res2 = sorted(abs((a2 + b2 * x) / y - 1) for x, y in net)
        print(
            f"   net of P's answer build: {len(net)}; fixed_s {a2 * 1e3:.2f} ms, per_byte_s {b2 * 1e9:.3f} ns/B; |rel err| p50 {kvlaw.pct(res2, 50):.1%} p90 {kvlaw.pct(res2, 90):.1%}"
        )
        lone = [(x, y) for x, y, _ in lone]
        a, b = fit(lone)
        res = sorted(abs((a + b * x) / y - 1) for x, y in lone)
        lb = [x for x, _ in lone]
        print(
            f"   lone on D's loop: {len(lone)}; fixed_s {a * 1e3:.2f} ms, per_byte_s {b * 1e9:.3f} ns/B; "
            f"|rel err| p50 {kvlaw.pct(res, 50):.1%} p90 {kvlaw.pct(res, 90):.1%}; bytes p10/p50/p90 "
            f"{kvlaw.pct(lb, 10):.0f}/{kvlaw.pct(lb, 50):.0f}/{kvlaw.pct(lb, 90):.0f}; "
            f"relay ms p10/p50/p90 {kvlaw.pct([y * 1e3 for _, y in lone], 10):.1f}/{kvlaw.pct([y * 1e3 for _, y in lone], 50):.1f}/{kvlaw.pct([y * 1e3 for _, y in lone], 90):.1f}"
        )


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0)
