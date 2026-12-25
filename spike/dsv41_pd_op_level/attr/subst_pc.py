"""subst_pc.py CELL IN LIST=STEPS_DIR...: #5384 (e)'s stage-substitution estimate of TTFT p90 with P compute re-priced.

Per real of CELL (c8, c128) and request, its P compute stage ('prefill': its first chunk's step entry to its final
chunk's return on its P rank, `pside.py`) re-priced by a price list: the real's value plus, over every step its rank
ran inside that span, the list's priced less the real step time (`steps_kinds.py`'s <real>.steps.jsonl, one line a
priced DP group step). Three static estimates of TTFT p90 (no feedback: a shorter P compute frees no queue), each on
the requests the sim and both reals share and against each real's own TTFT p90 over all its profiling requests:

- real + P: the real's TTFT with its P compute re-priced, every other stage the real's;
- sim + P: the sim's TTFT with its P compute replaced by the real's re-priced one;
- sim + P, queue, KV: as sim + P, its P queue ('pwait') and KV transfer ('kv_wire') also the real's.

IN holds the split's inputs as split.sh left them on AAC (stage_rows_<cell>.pkl, pside, psteps for c128,
request_split.json per real as rs_<real>.json, c8's step records). Stdlib only.
"""

import json
import pickle
import sys
from pathlib import Path


def pct(v, p):
    v = sorted(v)
    k = (len(v) - 1) * p / 100
    f = int(k)
    c = min(f + 1, len(v) - 1)
    return v[f] + (v[c] - v[f]) * (k - f)


def rank_steps(i, cell, real):
    """Each rank's steps (enter s, exit s, step), from psteps or the record."""
    p = i / f"c128_work_psteps_{real}.pkl"
    if p.exists():
        return {
            r: [(a, b, s) for a, b, _, s in v]
            for r, v in pickle.load(open(p, "rb")).items()
        }
    out = {}
    for r in (0, 1):
        with open(i / f"steps_{real}_dp{r}.jsonl") as f:
            out[r] = [
                (x["t_enter_ns"] * 1e-9, x["t_exit_ns"] * 1e-9, x["step"])
                for x in map(json.loads, f)
            ]
    return out


def main(cell, i, lists):
    i = Path(i)
    runs = pickle.load(open(i / f"stage_rows_{cell}.pkl", "rb"))
    reals = sorted(n for n in runs if n != "sim")
    common = sorted(set.intersection(*(set(v) for v in runs.values())))
    real90 = {n: pct([x["ttft"] for x in runs[n].values()], 90) for n in reals}
    sim90 = pct([x["ttft"] for x in runs["sim"].values()], 90)
    print(
        f"== {cell}: shared requests {len(common)}; TTFT p90 "
        + ", ".join(f"{n} {real90[n]:.1f}" for n in reals)
        + f", sim {sim90:.1f} ms"
    )
    delta = {}
    for n in reals:
        rid = {}
        for r in json.load(open(i / f"rs_{n}.json"))["requests"]:
            rid[(r["conversation_id"], r["turn_index"], r["correlation_id"])] = r[
                "response_id"
            ]
        side = pickle.load(open(i / f"{cell}_work_pside_{n}.pkl", "rb"))
        ranks = rank_steps(i, cell, n)
        for tag, d in lists.items():
            priced = {}
            with open(Path(d) / f"{n}.steps.jsonl") as f:
                for x in map(json.loads, f):
                    priced[x["step"]] = x["priced"] - x["real"]
            got = {}
            for key in runs[n]:
                p = side.get(rid.get(key))
                if p is None:
                    continue
                a, b = p["steps"][0][0], p["steps"][-1][1]
                got[key] = 1e3 * sum(
                    priced.get(s, 0.0)
                    for e, x, s in ranks[p["rank"]]
                    if e >= a - 1e-6 and x <= b + 1e-6
                )
            delta[n, tag] = got
            have = [k for k in common if k in got]
            print(
                f"   {n} {tag}: requests re-priced {len(got)} of {len(runs[n])}; P compute shift p50 "
                f"{pct([got[k] for k in have], 50):+.1f} ms, p90 {pct([got[k] for k in have], 90):+.1f} ms; "
                f"P compute p50/p90 real {pct([runs[n][k]['prefill'] for k in have], 50):.1f}/"
                f"{pct([runs[n][k]['prefill'] for k in have], 90):.1f}, re-priced "
                f"{pct([runs[n][k]['prefill'] + got[k] for k in have], 50):.1f}/"
                f"{pct([runs[n][k]['prefill'] + got[k] for k in have], 90):.1f}"
            )
    print(
        "   %-30s %-8s %-8s %10s %16s %16s %s"
        % (
            "estimate",
            "list",
            "values",
            "TTFT p90",
            f"vs {reals[0]}",
            f"vs {reals[1]}",
            "both within 10%",
        )
    )
    for tag in lists:
        for n in reals:
            have = [k for k in common if k in delta[n, tag]]
            R, M, D = (
                [runs[n][k] for k in have],
                [runs["sim"][k] for k in have],
                [delta[n, tag][k] for k in have],
            )
            ests = {
                "real + P": [r["ttft"] + d for r, d in zip(R, D)],
                "sim + P": [
                    m["ttft"] - m["prefill"] + r["prefill"] + d
                    for m, r, d in zip(M, R, D)
                ],
                "sim + P, queue, KV": [
                    m["ttft"]
                    - sum(m[s] for s in ("pwait", "prefill", "kv_wire"))
                    + sum(r[s] for s in ("pwait", "prefill", "kv_wire"))
                    + d
                    for m, r, d in zip(M, R, D)
                ],
            }
            for label, v in ests.items():
                e = pct(v, 90)
                dd = {x: e / real90[x] - 1 for x in reals}
                ok = "yes" if all(abs(y) <= 0.10 for y in dd.values()) else "NO"
                print(
                    "   %-30s %-8s %-8s %10.1f %+15.1f%% %+15.1f%% %s"
                    % (label, tag, n, e, 100 * dd[reals[0]], 100 * dd[reals[1]], ok)
                )


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], dict(a.split("=", 1) for a in sys.argv[3:]))
