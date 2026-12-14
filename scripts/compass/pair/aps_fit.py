# SPDX-License-Identifier: MIT
"""aps_fit.py OUT CONFIG [--jobs J] : aiperfstart (c6 sub, 12-03; wuhuikx/LLM-Booster#752, CAL records only).

Fits the aiperf start-order model's parameters from aiperf's own per-request exports (derive_start.py aps rows:
credit_issued_ns, request_start_ns, worker_id, http_req_data_sent, conversation_id, turn_index, x_correlation_id,
agent_depth), those of each point CONFIG's `params.aiperf_start.runs` names, {record: [point, ...]}, in that order:
OUT/derived/<record>/<point>/aps.json.gz, beside the sizes of the conversations its client read (derive_start.py conv,
conv.json.gz there). CONFIG's `params.aiperf_start.flags` are the fit's: [--boot N] [--seed S] [--boot-sweeps K]
[--miss-feats mb,turns,index] [--miss-yield]. --jobs does not change the result. Writes OUT/params/aps_fit.json.

Mechanism (aiperf 0.12): each worker process runs one asyncio loop (workers/worker.py); a credit that reaches it is served
before its HTTP send starts (session lookup; on a session-cache miss the whole conversation is retrieved and the session
built, `Worker._process_credit_with_session`; payload build + orjson encode, `InferenceClient._send_request_to_transport`),
serially with the worker's other credits; request_start_ns is stamped right before the send
(`AioHttpClient._request`). Model, per worker, in credit order:

    begin_k = max(credit_k, free_w);  start_k = begin_k + cost_k;  free_w = start_k + post * MB_k
    cost_k  = a[cls] + b[cls] * MB_k                              (hit)
            = a[cls] + b[cls] * MB_k + t[cls] * T_k + u[cls] * K_k  (miss)

cls = (kind, miss): kind root (agent_depth 0) | fa (a flat agent chain, conversation '<trace>::fa:NNN') | other (subagent /
sidecar); miss = the first credit of this x_correlation_id on this worker. MB = bytes sent / 1e6; T = the conversation's turns
/ 100 (the sim reads credit.num_turns; a record's proxy = the highest turn index of that conversation it holds + 1); K = the
credit's turn index / 100 (the turns a resumed session is built up to). Least squares on start_k over every request (warmup
+ profiling) of each observed FIFO service time (start - max(credit, the worker's latest real earlier start + post * its
MB)) per class; `post` by golden-section search on the free-running FIFO's start SSE. The credit
issue gap `gap_s` (the timing manager issues one instant's credits serially) = the mean credit_issued_ns spacing below 0.5 ms
inside instant clusters (consecutive credits < 15 ms apart, >= 20 credits); `release_gap_s` (a per-trace idle cap's burst,
whose watchdogs real aiperf armed one lane's setup apart) = the span over the credits of each profiling cluster of >= 50 that
starts >= 1 s into the phase. CIs: percentile bootstrap over (record, worker) blocks. Stdlib only.
"""

import gzip
import json
import math
import random
import sys
from collections import defaultdict
from itertools import pairwise
from multiprocessing import Pool
from pathlib import Path

from derive_common import derived

KINDS = ("root", "fa", "other")
CLS = [(k, m) for k in KINDS for m in (False, True)]
MISS_FEATS = ["mb", "turns", "index"]
BOOT_SWEEPS = 3


def kind_of(conversation_id: str, depth) -> str:
    """The harness's `aiperf_start.kind_of`, verbatim."""
    if not depth:
        return "root"
    suffix = conversation_id.split("::", 1)[1] if "::" in conversation_id else ""
    return "fa" if suffix.startswith("fa:") else "other"


def cname(c):
    return f"{c[0]}/{'miss' if c[1] else 'hit'}"


def read_gz(path):
    with gzip.open(path, "rt") as fh:
        return json.load(fh)


def load(path):
    path, _, meta = path.partition(":")
    rows = read_gz(path)["rows"]
    rows = [
        r
        for r in rows
        if r["c"] is not None and r["s"] is not None and r["kb"] is not None
    ]
    rows.sort(key=lambda r: r["c"])
    turns, convmb = defaultdict(int), defaultdict(float)
    for r in rows:
        turns[r["conv"]] = max(turns[r["conv"]], r["turn"] + 1)
    if (
        meta
    ):  # convmeta.py: the dataset's own turn counts and serialized conversation sizes
        cm = read_gz(meta)["conv"]
        miss_meta = 0
        for cid in turns:
            if cid in cm:
                turns[cid], convmb[cid] = cm[cid][0], cm[cid][1] / 1e6
            else:
                miss_meta += 1
        if miss_meta:
            print(f"{path}: {miss_meta} conversations not in {meta}", file=sys.stderr)
    seen = set()
    out = defaultdict(list)  # worker -> [(credit_s, start_s, x, mb, cls, phase)]
    t0 = rows[0]["c"]
    for r in rows:
        miss = (r["corr"], r["w"]) not in seen
        seen.add((r["corr"], r["w"]))
        cls = (kind_of(r["conv"] or "", r["depth"]), miss)
        mb = r["kb"] * 1024 / 1e6
        feats = {
            "mb": mb,
            "turns": turns[r["conv"]] / 100,
            "index": r["turn"] / 100,
            "convmb": convmb[r["conv"]],
        }
        x = (1.0, mb) if not miss else (1.0,) + tuple(feats[f] for f in MISS_FEATS)
        out[r["w"]].append(
            ((r["c"] - t0) / 1e9, (r["s"] - t0) / 1e9, x, mb, cls, r["ph"])
        )
    return dict(out)


def release_clusters(path):
    """The per-trace idle cap's bursts: profiling-phase instant clusters (consecutive credits < 15 ms apart) of >= 50 credits
    that start >= 1 s after the phase's first credit (a phase start's dispatch is no cap's). Each one's (span s, credits - 1):
    real aiperf issues them in its watchdogs' arming order, spaced by its per-lane setup at the phase start.
    """
    rows = sorted(
        r["c"]
        for r in read_gz(path)["rows"]
        if r["c"] is not None and r["ph"] == "profiling"
    )
    t0 = rows[0]
    cl, cur = [], [rows[0]]
    for a, b in pairwise(rows):
        if b - a < 15e6:
            cur.append(b)
        else:
            cl.append(cur)
            cur = [b]
    cl.append(cur)
    return [
        ((c[-1] - c[0]) / 1e9, len(c) - 1)
        for c in cl
        if len(c) >= 50 and c[0] - t0 >= 1e9
    ]


def gap_clusters(path):
    rows = sorted(r["c"] for r in read_gz(path)["rows"] if r["c"] is not None)
    cl, cur = [], [rows[0]]
    for a, b in pairwise(rows):
        if b - a < 15e6:
            cur.append(b)
        else:
            cl.append(cur)
            cur = [b]
    cl.append(cur)
    small = []
    for c in cl:
        if len(c) >= 20:
            small += [(b - a) / 1e9 for a, b in pairwise(c) if b - a < 0.5e6]
    return small


def predict(blocks, co, post):
    """[(y_service, x, cls, phase, start_real, start_pred)] over every request."""
    out = []
    for v in blocks:
        free = -math.inf
        for c, s, x, mb, cls, ph in v:
            begin = max(c, free)
            sp = begin + sum(p * f for p, f in zip(co[cls], x))
            free = sp + post * mb
            out.append((s - begin, x, cls, ph, s, sp))
    return out


def predict_yield(blocks, co, post):
    """`predict` with the start model's miss_yield (aiperf_start.StartModel): a miss's decode (its convmb term) holds the worker,
    the credits reaching it meanwhile start first, then the miss's rest (a + b x MB); event order per worker: a decode end at or
    before a credit's arrival settles first. Needs MISS_FEATS mb,convmb."""
    import heapq

    out = []
    for v in blocks:
        free, heap, n = -math.inf, [], 0
        for c, s, x, mb, cls, ph in v:
            while heap and heap[0][0] <= c:
                end, _, rest, mb2, s2, y2, x2, cls2, ph2 = heapq.heappop(heap)
                sp = max(end, free) + rest
                free = sp + post * mb2
                out.append((y2, x2, cls2, ph2, s2, sp))
            begin = max(c, free)
            p = co[cls]
            if cls[1] and len(p) > 2 and p[2] * x[2] > 0:
                free = end = begin + p[2] * x[2]
                n += 1
                heapq.heappush(
                    heap,
                    (end, n, max(0.0, p[0] + p[1] * mb), mb, s, s - begin, x, cls, ph),
                )
            else:
                sp = begin + max(0.0, sum(q * f for q, f in zip(p, x)))
                free = sp + post * mb
                out.append((s - begin, x, cls, ph, s, sp))
        while heap:
            end, _, rest, mb2, s2, y2, x2, cls2, ph2 = heapq.heappop(heap)
            sp = max(end, free) + rest
            free = sp + post * mb2
            out.append((y2, x2, cls2, ph2, s2, sp))
    return out


def yield_sse(blocks, co, post):
    return sum((sp - s) ** 2 for *_, s, sp in predict_yield(blocks, co, post))


def refit_yield(blocks, best, sweeps=3):
    """Coordinate descent (golden section, each coordinate in [x/4, 4x] or [-2 ms, 2 ms] around 0) of the miss classes' (a, b, c)
    and post on the free-running start SSE under miss_yield, from the FIFO fit `best`.
    """
    co = {c: list(v) for c, v in best["co"].items()}
    post = best["post"]
    g = (math.sqrt(5) - 1) / 2

    def line(get, put):
        x0 = get()
        lo, hi = (
            (x0 / 4, x0 * 4)
            if x0 > 1e-6
            else ((-0.002, 0.002) if abs(x0) < 1e-6 else (x0 * 4, x0 / 4))
        )
        f = lambda x: (
            put(x),
            yield_sse(blocks, co, post if put is not setpost else x),
        )[1]
        x1, x2 = hi - g * (hi - lo), lo + g * (hi - lo)
        f1, f2 = f(x1), f(x2)
        for _ in range(14):
            if f1 < f2:
                hi, x2, f2 = x2, x1, f1
                x1 = hi - g * (hi - lo)
                f1 = f(x1)
            else:
                lo, x1, f1 = x1, x2, f2
                x2 = lo + g * (hi - lo)
                f2 = f(x2)
        xb = (lo + hi) / 2
        fb, f0 = f(xb), f(x0)
        put(xb if fb < f0 else x0)

    def setpost(x):
        nonlocal post
        post = x

    for _ in range(sweeps):
        for c in [c for c in CLS if c[1]]:
            for i in range(3):
                line(
                    lambda c=c, i=i: co[c][i],
                    lambda x, c=c, i=i: co[c].__setitem__(i, x),
                )
        line(lambda: post, setpost)
    return {"post": post, "co": co, "sse": yield_sse(blocks, co, post), "n": best["n"]}


def olsn(X, Y):
    n = len(X[0])
    A = [[sum(x[i] * x[j] for x in X) for j in range(n)] for i in range(n)]
    bb = [sum(x[i] * y for x, y in zip(X, Y)) for i in range(n)]
    M = [r[:] + [v] for r, v in zip(A, bb)]
    for i in range(n):
        p = max(range(i, n), key=lambda r: abs(M[r][i]))
        M[i], M[p] = M[p], M[i]
        if abs(M[i][i]) < 1e-15:
            return None
        for r in range(n):
            if r != i:
                f = M[r][i] / M[i][i]
                M[r] = [x - f * y for x, y in zip(M[r], M[i])]
    return [M[i][n] / M[i][i] for i in range(n)]


def observed(blocks, post):
    """The observed service time of each request under the FIFO: y_k = start_k - max(credit_k, free_w), free_w from the
    worker's real earlier starts (the latest real start of its earlier credits + post * that one's MB).
    """
    by = defaultdict(lambda: ([], []))
    for v in blocks:
        free = -math.inf
        for c, s, x, mb, cls, ph in v:
            by[cls][0].append(x)
            by[cls][1].append(s - max(c, free))
            free = max(free, s + post * mb)
    return by


def fit_at(blocks, post):
    """Least squares of the observed service times on the class features, then the free-running FIFO's SSE on starts."""
    by = observed(blocks, post)
    co = {}
    for c in CLS:
        X, Y = by[c]
        sol = olsn(X, Y) if len(X) >= 3 * len(X[0] if X else ()) and X else None
        co[c] = (
            sol
            if sol is not None
            else [sum(Y) / len(Y) if Y else 0.0] + [0.0] * ((len(X[0]) - 1) if X else 1)
        )
    pr = predict(blocks, co, post)
    return sum((sp - s) ** 2 for *_, s, sp in pr), co


def fit(blocks):
    lo, hi = 0.0, 0.05  # post s/MB
    g = (math.sqrt(5) - 1) / 2
    x1, x2 = hi - g * (hi - lo), lo + g * (hi - lo)
    f1, f2 = fit_at(blocks, x1)[0], fit_at(blocks, x2)[0]
    for _ in range(16):
        if f1 < f2:
            hi, x2, f2 = x2, x1, f1
            x1 = hi - g * (hi - lo)
            f1 = fit_at(blocks, x1)[0]
        else:
            lo, x1, f1 = x1, x2, f2
            x2 = lo + g * (hi - lo)
            f2 = fit_at(blocks, x2)[0]
    post = (lo + hi) / 2
    f0, fp = fit_at(blocks, 0.0), fit_at(blocks, post)
    if f0[0] <= fp[0]:
        post, fp = 0.0, f0
    return {"post": post, "co": fp[1], "sse": fp[0], "n": sum(len(v) for v in blocks)}


def _boot(args):
    # the sweeps come with the task (originally the module's BOOT_SWEEPS, which a forked worker inherits but a spawned
    # one would not)
    blocks, seed, yld, sweeps = args
    rnd = random.Random(seed)
    pick = [blocks[rnd.randrange(len(blocks))] for _ in blocks]
    b = fit(pick)
    return refit_yield(pick, b, sweeps=sweeps) if yld else b


def names(c):
    return ["a_s", "b_s_per_mb"] + ([f"{f}_s" for f in MISS_FEATS[1:]] if c[1] else [])


def main():
    global MISS_FEATS
    if len(sys.argv) not in (3, 5) or sys.argv[3:4] not in ([], ["--jobs"]):
        sys.exit("usage: aps_fit.py OUT CONFIG [--jobs J]")
    start = json.loads(Path(sys.argv[2]).read_text())["params"]["aiperf_start"]
    recs = [
        ":".join(str(derived(sys.argv[1], record, point, f)) for f in ("aps", "conv"))
        for record, points in start["runs"].items()
        for point in points
    ]
    out = Path(sys.argv[1], "params", "aps_fit.json")
    out.parent.mkdir(exist_ok=True)
    a = [str(out), *recs, *start["flags"], *sys.argv[3:]]
    opt = lambda k, d: a[a.index(k) + 1] if k in a else d
    nboot, seed, jobs = (
        int(opt("--boot", 0)),
        int(opt("--seed", 752)),
        int(opt("--jobs", 4)),
    )
    MISS_FEATS = opt("--miss-feats", ",".join(MISS_FEATS)).split(",")
    YIELD = "--miss-yield" in a
    global BOOT_SWEEPS
    BOOT_SWEEPS = int(
        opt("--boot-sweeps", 3)
    )  # the point fit's own (refit_yield's default); 1 was the first cal2 bootstrap
    assert not YIELD or MISS_FEATS == [
        "mb",
        "convmb",
    ], "--miss-yield prices the decode on convmb"
    assert MISS_FEATS[0] == "mb"
    blocks, per_rec, gaps, rel = [], {}, [], []
    for p in recs:
        w = load(p)
        blocks += list(w.values())
        per_rec[p] = w
        gaps += gap_clusters(p.partition(":")[0])
        rel += release_clusters(p.partition(":")[0])
    best = fit(blocks)
    if YIELD:
        best = refit_yield(blocks, best)
    res = {
        "model": "aiperf start order (aiperfstart, #752)",
        "fitted_on": recs,
        "miss_feats": MISS_FEATS,
        "feature_units": {
            "mb": "body bytes / 1e6",
            "turns": "conversation turns / 100",
            "index": "turn index / 100",
            "convmb": "serialized conversation bytes / 1e6",
        },
        "n": best["n"],
        "post_s_per_mb": best["post"],
        "miss_yield": YIELD,
        "cost": {cname(c): dict(zip(names(c), best["co"][c])) for c in CLS},
        "gap_s": sum(gaps) / len(gaps),
        "gap_n": len(gaps),
        "rmse_s": math.sqrt(best["sse"] / best["n"]),
        "release_gap_s": (
            (sum(s for s, _ in rel) / sum(n for _, n in rel)) if rel else None
        ),
        "release_bursts": [[s, n] for s, n in rel],
    }
    cnt = defaultdict(int)
    for v in blocks:
        for x in v:
            cnt[x[4]] += 1
    res["n_by_class"] = {cname(c): cnt[c] for c in CLS}
    res["per_record"] = {}
    for p, w in per_rec.items():
        pr = (predict_yield if YIELD else predict)(
            list(w.values()), best["co"], best["post"]
        )
        res["per_record"][p] = {}
        for ph in ("warmup", "profiling"):
            e = [(sp - s) for *_, phx, s, sp in pr if phx == ph]
            if e:
                res["per_record"][p][ph] = {
                    "n": len(e),
                    "rmse_s": math.sqrt(sum(x * x for x in e) / len(e)),
                    "mean_err_s": sum(e) / len(e),
                }
    if nboot:
        with Pool(jobs) as pool:
            bs = pool.map(
                _boot, [(blocks, seed + i, YIELD, BOOT_SWEEPS) for i in range(nboot)]
            )
        q = lambda v, p: sorted(v)[min(len(v) - 1, max(0, round(p * (len(v) - 1))))]
        ci = {
            "post_s_per_mb": [
                q([x["post"] for x in bs], 0.05),
                q([x["post"] for x in bs], 0.95),
            ]
        }
        for c in CLS:
            ci[cname(c)] = {
                nm: [
                    q([x["co"][c][i] for x in bs], 0.05),
                    q([x["co"][c][i] for x in bs], 0.95),
                ]
                for i, nm in enumerate(names(c))
            }
        g = sorted(gaps)
        rnd = random.Random(seed)
        gb = []
        for _ in range(200):
            s = [g[rnd.randrange(len(g))] for _ in g]
            gb.append(sum(s) / len(s))
        ci["gap_s"] = [q(gb, 0.05), q(gb, 0.95)]
        if len(rel) > 1:
            rb = []
            for _ in range(200):
                s = [rel[rnd.randrange(len(rel))] for _ in rel]
                rb.append(sum(x for x, _ in s) / sum(n for _, n in s))
            ci["release_gap_s"] = [q(rb, 0.05), q(rb, 0.95)]
        res["ci90"] = ci
        res["boot"] = {
            "n": nboot,
            "blocks": "(record, worker)",
            "seed": seed,
            "sweeps": BOOT_SWEEPS if YIELD else None,
        }
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1)
    for c in CLS:
        print(
            f"{cname(c):11s}",
            "  ".join(
                f"{k} {v * 1e3:8.3f} ms" for k, v in res["cost"][cname(c)].items()
            ),
        )
    print(
        "post ms/MB",
        res["post_s_per_mb"] * 1e3,
        "gap ms",
        res["gap_s"] * 1e3,
        "release gap ms",
        (res["release_gap_s"] or 0) * 1e3,
        res["release_bursts"],
        "rmse ms",
        res["rmse_s"] * 1e3,
    )
    for p, v in res["per_record"].items():
        print(
            p,
            {
                ph: f"rmse {d['rmse_s'] * 1e3:.1f} mean {d['mean_err_s'] * 1e3:+.1f} ms"
                for ph, d in v.items()
            },
        )


if __name__ == "__main__":
    main()
