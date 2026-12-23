# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""derive_admit.py: a side pair's admit inputs, derived from its real 1P1D records. Standard library only; it reads
the records and writes OUT alone, one gzipped JSON document.

  derive_admit.py cohort NAME DEPLOY POINT --out OUT.json.gz
      The cohort `fit_loop.py` reads: every sequence the prefill side of DEPLOY, a `deploy.sh record` deployment dir
      (prefill/, decode/), ran, with its DP rank, its routes.jsonl line, the frontend's
      hand-off to the engine (that line's `send` in intake.stamps), the engine's receipt (line k of
      steps/dp<r>.handoff.jsonl is the k-th route to rank r), each chunk (entry, exit, tokens), the exit of the step
      naming it done, its computed, prompt and Store-loaded tokens, and the response id its KV transfer to the decode
      side names: by its prefill request id, or under early handoff by the transfer id the prefill side's own
      steps/transfers.jsonl gives the response id the step naming it holds. A request POINT's client profiled adds
      its client send, TTFT, tokens, conversation and turn. `T0` is POINT's first profiled send; `stats` counts the
      routes, the sequences joined, those whose line's rank did not run them and the receipts whose prompt tokens are
      not the sequence's. Line i is taken as sequence i's, as
      IRSW4's original joined them; two requests routed together can swap ids, and then each row holds the other's
      line, hand-off and receipt (jgong5/ATOM#4708).
  derive_admit.py seg NAME STEPS COHORT AT --out OUT.json.gz [--win S]
      The intake segments `fit_admit.py` reads: each profiled request of COHORT sent in [T0 + AT, T0 + AT + S) s
      (S = 1), split by the intake stamps of STEPS, the same prefill side's steps dir, into the API server's passes:
      app (the loop takes the request; its body read starts), body (read and parsed), tmpl (the chat template, on the
      default executor), wait and prep (the tokenizer), send (handed to the engine), with the tokenizer's segment call
      inside prep. Stamps join in the passes' order: send k and wait k by end; prep k by end; tmpl by end to wait by
      start; body by end to tmpl by start; app the last app stamp at or before the body's start. A record with no wait
      stamp joins prep in its place, and its segments hold no wait (w0, w1).
"""

import argparse
import bisect
import gzip
import json
from collections import defaultdict
from pathlib import Path

from derive_common import dp_ranks, dump, is_sim, jl, profiling

# the most a hand-off to the engine (send) may start after its tokenizer wait ends, for the join's check
SEND_AFTER_WAIT_NS = 50 * 10**6


def cohort(name, deploy: Path, point: Path, out):
    st = deploy / "prefill" / "steps"
    if not st.is_dir() or is_sim(deploy):
        raise SystemExit(
            f"refused: {deploy} is not a real 1P1D deployment: no prefill/steps, or a simulated run's run_file.json"
        )
    req = profiling(point)
    t0 = min(r["send_ns"] for r in req.values())
    ranks = dp_ranks(st)
    xfer = {
        (t["remote_dp_rank"], t["transfer_id"]): t["response_id"]
        for t in jl(deploy / "decode" / "steps" / "transfers.jsonl")
    }
    # Under early handoff (#3773) the prefill server names each transfer `early-<uuid>`, and the decode side's
    # transfers name that in place of the prefill request id: the prefill side's own transfers map its response ids
    # to them (`parity.prefill_transfer_ids`)
    own = (
        {t["response_id"]: t["transfer_id"] for t in jl(st / "transfers.jsonl")}
        if (st / "transfers.jsonl").is_file()
        else {}
    )
    hand = {
        r: [d for d in jl(st / f"dp{r}.handoff.jsonl") if "t_recv_ns" in d]
        for r in ranks
    }
    seqs = {}  # (rank, seq id) -> what its steps hold, in the order they first name it

    def seq(r, s):
        return seqs.setdefault((r, s), {"chunks": [], "comp": 0, "ctx": 0, "loaded": 0})

    for r in ranks:
        with open(st / f"dp{r}.jsonl") as f:
            for line in f:
                # a step with no rows, no Store traffic and none done adds nothing; skip it unparsed
                if (
                    '"batch": []' in line
                    and '"named": []' in line
                    and '"kv"' not in line
                ):
                    continue
                s = json.loads(line)
                if "t_enter_ns" not in s:
                    continue
                enter, exit_ = s["t_enter_ns"], s["t_exit_ns"]
                for b in s.get("batch") or ():  # (seq, tokens, context after)
                    d = seq(r, b[0])
                    d["chunks"].append((enter, exit_, b[1]))
                    d["comp"] += b[1]
                    d["ctx"] = b[2]
                # (seq, op, from, to): any op but a save loads tokens from..to
                for e in s.get("kv") or ():
                    if e[1] != "save" and e[3] > e[2]:
                        d = seq(r, e[0])
                        d["loaded"] += e[3] - e[2]
                        d.setdefault("load_t", enter)
                for nm in s.get("named") or ():  # (request id, key[, response id])
                    d = seq(r, nm[0])
                    d["done"] = exit_
                    if len(nm) > 2:
                        d["response"] = nm[2]
    routes = list(jl(st / "routes.jsonl"))
    with open(st / "intake.stamps") as f:
        sends = [int(w[0]) for w in map(str.split, f) if w[2:3] == ["send"]]
    count = defaultdict(int)
    matched = bad_rank = bad_tok = 0
    for i, route in enumerate(routes):
        r = route["rank"][0] if isinstance(route["rank"], list) else route["rank"]
        j = count[r]
        count[r] += 1
        if (r, i) not in seqs:
            # line i is taken as sequence i's (two requests routed together can swap ids: #4708); where line i's
            # rank holds no sequence i, the line joins sequence i on the rank that has one
            alt = [q for q in ranks if (q, i) in seqs]
            if not alt:
                continue
            bad_rank += 1
            r = alt[0]
        d = seqs[(r, i)]
        d["route_i"] = i
        if i < len(sends):
            d["fe_send"] = sends[i]
        if j < len(hand[r]):
            d["recv"] = hand[r][j]["t_recv_ns"]
            bad_tok += hand[r][j]["prompt_tokens"] != d["ctx"]
        matched += 1
    rows = []
    for (r, s), d in seqs.items():
        if not d["chunks"]:
            continue
        rid = xfer.get((r, own.get(d.get("response"), s)))
        row = {
            "P": 0,
            "rank": r,
            "seq": s,
            "rid": rid,
            "first": d["chunks"][0][0],
            "done": d.get("done"),
            "comp": d["comp"],
            "prompt": d["ctx"],
            "loaded": d["loaded"],
            "load_t": d.get("load_t"),
            "fe_send": d.get("fe_send"),
            "recv": d.get("recv"),
            "chunks": d["chunks"],
            "route_i": d.get("route_i"),
            "D": None if rid is None else 0,
        }
        c = req.get(rid)
        if c:
            row |= {
                "send": c["send_ns"],
                "ttft": c["ttft_s"],
                "isl": c["isl"],
                "prof": 1,
                "conv": c["conv"],
                "turn": c["turn"],
                "osl": c["osl"],
            }
        else:
            row["prof"] = 0
        rows.append(row)
    stats = {
        "routes": len(routes),
        "sends": len(sends),
        "seqs": len(seqs),
        "matched": matched,
        "bad_rank": bad_rank,
        "handoff_tok_mismatch": bad_tok,
    }
    # one prefill instance, P 0, and one decode, D 0: the layout fit_loop.py and seg read
    dump(
        out,
        {
            "name": name,
            "sim": False,
            "T0": t0,
            "stats": {"prefill": stats},
            "rows": rows,
        },
    )
    print(name, stats, "rows", len(rows), "prof", sum(r["prof"] for r in rows))


def seg(name, steps: Path, cohort_path, at, win, out):
    ev = {k: [] for k in ("app", "body", "tmpl", "prep", "wait", "send")}
    with open(steps / "intake.stamps") as f:
        # <end ns> <thread> <kind> <start ns> <size> <cpu end ns> <cpu start ns>
        for w in map(str.split, f):
            if len(w) >= 7 and w[2] in ev:
                ev[w[2]].append(
                    {
                        "end": int(w[0]),
                        "th": w[1],
                        "start": int(w[3]),
                        "size": int(w[4]),
                        "cpu": int(w[5]) - int(w[6]),
                    }
                )
    for v in ev.values():
        v.sort(key=lambda e: (e["end"], e["start"]))
    # A record whose API server stamped no wait (its recording hook missed the shielded pool job from jgong5/ATOM#3673
    # to #5425) joins by each pool job's prep in its place: inside the wait, taken off the pool in submit order
    joined = "wait" if ev["wait"] else "prep"
    sends, waits, preps, tmpls, bodies = (
        ev[k] for k in ("send", joined, "prep", "tmpl", "body")
    )
    if not len(sends) == len(waits) == len(tmpls) == len(bodies):
        raise SystemExit(
            f"refused: {steps}/intake.stamps holds {len(sends)} send, {len(waits)} {joined}, {len(tmpls)} tmpl and "
            f"{len(bodies)} body stamps; the join pairs them one to one"
        )
    # thread -> its tokenizer segment calls (start, end, tokens, compared chars)
    calls = {}
    if (steps / "tokenizer.jsonl").exists():
        for d in jl(steps / "tokenizer.jsonl"):
            if d.get("call") == "segment":
                call = (
                    d["t_start_ns"],
                    d["t_end_ns"],
                    d["tokens"],
                    d.get("compared_chars", 0),
                )
                calls.setdefault(str(d["thread"]), []).append(call)
        for v in calls.values():
            v.sort()
    req = [{"send": s} for s in sends]  # index k: routes line k
    checks = {
        "send-wait": 0,
        "prep-in-wait": 0,
        "tmpl-before-wait": 0,
        "body-before-tmpl": 0,
    }
    for r, w, p in zip(req, waits, preps):
        r["wait"], r["prep"] = w, p
        checks["send-wait"] += (
            not 0 <= r["send"]["start"] - w["end"] < SEND_AFTER_WAIT_NS
        )
        checks["prep-in-wait"] += not (
            w["start"] <= p["start"] and p["end"] <= w["end"]
        )
    if joined == "prep":  # each prep stands in for its own wait: nothing to check
        del checks["prep-in-wait"]
    # a template's result resumes the handler, which starts its wait
    for t, k in zip(tmpls, sorted(range(len(waits)), key=lambda k: waits[k]["start"])):
        req[k]["tmpl"] = t
        checks["tmpl-before-wait"] += not t["end"] <= waits[k]["start"]
    # a body's end submits its template to the default executor, first in first out
    for b, k in zip(
        bodies, sorted(range(len(req)), key=lambda k: req[k]["tmpl"]["start"])
    ):
        req[k]["body"] = b
        checks["body-before-tmpl"] += not b["end"] <= req[k]["tmpl"]["start"]
    apps = [e["end"] for e in ev["app"]]
    for r in req:
        i = bisect.bisect_right(apps, r["body"]["start"]) - 1
        r["app"] = apps[i] if i >= 0 else None
    for r in req[: len(preps)]:
        v = calls.get(r["prep"]["th"], [])
        i = bisect.bisect_left(v, (r["prep"]["start"],))
        if i < len(v) and v[i][1] <= r["prep"]["end"]:
            r["seg"] = v[i]
    with gzip.open(cohort_path, "rt") as f:
        coh = json.load(f)
    t = coh["T0"] + at * 1e9
    burst = [
        x
        for x in coh["rows"]
        if x.get("prof")
        and t <= x["send"] < t + win * 1e9
        and x.get("route_i") is not None
    ]
    rows = []
    for x in burst:
        k = x["route_i"]
        if k >= len(req):
            continue
        r = req[k]
        b, tm, p, s, w = r["body"], r["tmpl"], r["prep"], r["send"], r["wait"]
        d = {
            "conv": x.get("conv"),
            "turn": x.get("turn"),
            "prompt": x["prompt"],
            "comp": x["comp"],
            "cs": x["send"],
            "k": k,
            "bytes": b["size"],
            "chars": tm["size"],
            "app": r["app"],
            "b0": b["start"],
            "b1": b["end"],
            "t0": tm["start"],
            "t1": tm["end"],
            "tcpu": tm["cpu"],
            "p0": p["start"],
            "p1": p["end"],
            "pcpu": p["cpu"],
            "s0": s["start"],
            "s1": s["end"],
            "bcpu": b["cpu"],
            "P": 0,
            "ttft": x.get("ttft"),
        }
        if joined == "wait":
            d |= {"w0": w["start"], "w1": w["end"]}
        if "seg" in r:
            seg0, seg1, tokens, compared = r["seg"]
            d |= {"segtok": tokens, "segcmp": compared, "seg0": seg0, "seg1": seg1}
        rows.append(d)
    dump(out, {"name": name, "sim": False, "T": t, "rows": rows})
    print(
        f"{name}: joined by {joined}; checks {checks}; burst rows {len(burst)}, joined {len(rows)}"
    )


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="what", required=True)
    p = sub.add_parser("cohort")
    p.add_argument("name")
    p.add_argument("deploy", type=Path)
    p.add_argument("point", type=Path)
    p.add_argument("--out", required=True)
    p = sub.add_parser("seg")
    p.add_argument("name")
    p.add_argument("steps", type=Path)
    p.add_argument("cohort")
    p.add_argument("at", type=float)
    p.add_argument("--win", type=float, default=1.0)
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.what == "cohort":
        cohort(a.name, a.deploy, a.point, a.out)
    else:
        seg(a.name, a.steps, a.cohort, a.at, a.win, a.out)


if __name__ == "__main__":
    main()
