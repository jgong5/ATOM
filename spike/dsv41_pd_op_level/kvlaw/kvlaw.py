"""#5384 lever (d): the KV transfer stage of a recorded prefill-decode pair, per request, from an ungraded record.

    python3 -I kvlaw.py RECORD [RECORD...]

RECORD is a pair record's run directory (prefill/, decode/, clock_pairs.jsonl). Per request (joined by response id):
P's final forward exit (P clock, the client's), P's publish of its transfer (steps/dp<r>.tp0.writes.jsonl
``publish``), and on D (clock moved onto P's by clock_pairs.jsonl, piecewise linear): the engine receipt
(handoff ``t_recv_ns``, matched on prompt tokens), the write's load, first send and done
(decode steps/dp<d>.tp0.writes.jsonl) and the receive's completion (dp<d>.tp0.receives.jsonl). Prints the
distributions of the KV stage (P exit to D's receive complete) and its parts, and fits the write's wire time
(first send to done) on the prompt's tokens by least squares on relative error, for requests alone on the
wire (no other write of the same D rank in flight)."""

import bisect
import json
import os
import re
import sys
from pathlib import Path

BATCH = re.compile(rb'"batch": (\[\[.*?\]\]|\[\])')
NAMED = re.compile(rb'"named": (\[\[.*?\]\]|\[\])')
NUM = {
    k: re.compile(rb'"%s": (\d+)' % k.encode())
    for k in ("step", "t_enter_ns", "t_exit_ns")
}
DUMMY = re.compile(rb'"is_dummy_run": true')


def jl(path):
    """The JSON lines of `path`."""
    with open(path) as f:
        return [json.loads(line) for line in f]


def pct(v, p):
    v = sorted(v)
    if not v:
        return float("nan")
    k = (len(v) - 1) * p / 100
    f = int(k)
    c = min(f + 1, len(v) - 1)
    return v[f] + (v[c] - v[f]) * (k - f)


def offsets(path):
    rows = sorted((d["mono_ns"], d["offset_ns"]) for d in jl(path))
    there = [m + o for m, o in rows]
    offs = [o for _, o in rows]

    def at(t):  # t on D's clock (ns) -> offset (D - P) ns, piecewise linear
        i = bisect.bisect_left(there, t)
        if i <= 0:
            return offs[0]
        if i >= len(there):
            return offs[-1]
        f = (t - there[i - 1]) / (there[i] - there[i - 1])
        return offs[i - 1] + f * (offs[i] - offs[i - 1])

    return at


def side_steps(path):
    """Per seq: first enter, last exit, prompt (largest ctx), chunks, rid."""
    seqs = {}
    with open(path, "rb") as f:
        for line in f:
            if DUMMY.search(line):
                continue
            b = BATCH.search(line)
            if not b or b.group(1) == b"[]":
                continue
            enter = int(NUM["t_enter_ns"].search(line).group(1))
            m = NUM["t_exit_ns"].search(line)
            exit_ = int(m.group(1)) if m else None
            for seq, q, ctx in json.loads(b.group(1)):
                s = seqs.setdefault(
                    seq, {"enter": enter, "chunks": 0, "prompt": 0, "q": 0}
                )
                s["chunks"] += 1
                s["q"] += q
                s["prompt"] = max(s["prompt"], ctx)
                if exit_:
                    s["exit"] = exit_
            n = NAMED.search(line)
            if n and n.group(1) != b"[]":
                for seq, _key, *nm in json.loads(n.group(1)):
                    if nm and seq in seqs:
                        seqs[seq].setdefault("rid", nm[0])
    return seqs


def record(root):
    root = Path(root)
    at = offsets(root / "clock_pairs.jsonl")
    # P: final exit and publish
    tid = {
        d["response_id"]: d["transfer_id"]
        for d in jl(root / "prefill/steps/transfers.jsonl")
    }
    pub = {}
    for w in sorted((root / "prefill/steps").glob("dp[0-9].tp0.writes.jsonl")):
        for d in jl(w):
            for t, size in d.get("publish") or ():
                pub[t] = (d["t_publish_ns"], size)
    P = {}
    for path in sorted((root / "prefill/steps").glob("dp[0-9].jsonl")):
        for s in side_steps(path).values():
            if "rid" in s and "exit" in s:
                P[s["rid"]] = s
    # D: first entry, writes, receives, handoff receipt
    D = {}
    for path in sorted((root / "decode/steps").glob("dp[0-9].jsonl")):
        r = int(path.stem[2:])
        seqs = side_steps(path)
        wr = {
            d["request_id"]: d
            for d in jl(root / f"decode/steps/dp{r}.tp0.writes.jsonl")
            if "request_id" in d
        }
        rc = {
            d["request_id"]: d
            for d in jl(root / f"decode/steps/dp{r}.tp0.receives.jsonl")
            if "request_id" in d
        }
        hand = sorted(
            (h["t_recv_ns"], h["prompt_tokens"])
            for h in jl(root / f"decode/steps/dp{r}.handoff.jsonl")
            if "t_recv_ns" in h and "prompt_tokens" in h
        )
        hs = [h[0] for h in hand]
        for slot, s in seqs.items():
            if "rid" not in s or slot not in wr or slot not in rc:
                continue
            w, c = wr[slot], rc[slot]
            # the latest handoff receipt at or before the first entry with this prompt
            i = bisect.bisect_right(hs, s["enter"])
            recv = next(
                (
                    hand[j][0]
                    for j in range(i - 1, max(i - 400, -1), -1)
                    if hand[j][1] == s["prompt"]
                ),
                None,
            )
            g = lambda t: None if t is None else t - at(t)
            D[s["rid"]] = {
                "rank": r,
                "slot": slot,
                "enter": g(s["enter"]),
                "recv": g(recv),
                "load": g(w.get("t_load_ns")),
                "send0": g(w["t_send_ns"][0][0]) if w.get("t_send_ns") else None,
                "send1": g(w["t_send_ns"][-1][1]) if w.get("t_send_ns") else None,
                "done": g(w.get("t_write_done_ns")),
                "complete": g(c["t_complete_ns"][-1]),
                "ok": w.get("success") and not c.get("failed"),
            }
    # P's and D's response ids differ; both name the transfer
    d_tid = {
        d["response_id"]: d["transfer_id"]
        for d in jl(root / "decode/steps/transfers.jsonl")
    }
    D = {d_tid[rid]: v for rid, v in D.items() if rid in d_tid}
    rows = []
    for rid, p in P.items():
        t = tid.get(rid)
        d = D.get(t)
        if not d or not d["ok"] or d["complete"] is None:
            continue
        rows.append(
            {
                "tid": t,
                "prompt": p["prompt"],
                "q": p["q"],
                "chunks": p["chunks"],
                "p_enter": p["enter"],
                "p_exit": p["exit"],
                "p_pub": pub.get(t, (None,))[0],
                "pub_size": pub.get(t, (None, None))[1],
                **{f"d_{k}": v for k, v in d.items()},
            }
        )
    return rows


def report(name, rows):
    ms = lambda a, b: [
        (r[a] - r[b]) / 1e6
        for r in rows
        if r.get(a) is not None and r.get(b) is not None
    ]
    print(f"\n== {name}: {len(rows)} requests joined")
    for label, a, b in (
        ("KV stage: P exit -> D receive complete", "d_complete", "p_exit"),
        ("P publish - P exit", "p_pub", "p_exit"),
        ("D engine receipt - P exit", "d_recv", "p_exit"),
        ("D write load - P exit", "d_load", "p_exit"),
        ("D first send - P exit", "d_send0", "p_exit"),
        ("D write: first send -> done", "d_done", "d_send0"),
        ("D write: load -> first send", "d_send0", "d_load"),
        ("D done -> receive complete", "d_complete", "d_done"),
        ("D first entry - receive complete", "d_enter", "d_complete"),
    ):
        v = ms(a, b)
        if v:
            neg = sum(x < 0 for x in v)
            print(
                f"  {label:42s} n {len(v):6d}  p10 {pct(v, 10):8.1f}  p50 {pct(v, 50):8.1f}  p90 {pct(v, 90):8.1f}  mean {sum(v) / len(v):8.1f}  <0: {neg}"
            )
    # the wire time on prompt tokens, requests alone on their D rank's wire
    by_rank = {}
    for r in rows:
        if r.get("d_send0") and r.get("d_done"):
            by_rank.setdefault(r["d_rank"], []).append(r)
    alone = []
    for rs in by_rank.values():
        rs.sort(key=lambda r: r["d_send0"])
        for i, r in enumerate(rs):
            prev_end = max((x["d_done"] for x in rs[max(0, i - 50) : i]), default=-1)
            nxt = rs[i + 1]["d_send0"] if i + 1 < len(rs) else 1 << 62
            if prev_end < r["d_send0"] and nxt > r["d_done"]:
                alone.append(r)
    xs = [(r["prompt"], (r["d_done"] - r["d_send0"]) / 1e9) for r in alone]
    if len(xs) > 10:
        # relative-error least squares: minimise sum ((a + b x)/y - 1)^2
        s11 = sum(1 / y**2 for x, y in xs)
        s12 = sum(x / y**2 for x, y in xs)
        s22 = sum(x * x / y**2 for x, y in xs)
        t1 = sum(1 / y for x, y in xs)
        t2 = sum(x / y for x, y in xs)
        det = s11 * s22 - s12 * s12
        a = (t1 * s22 - t2 * s12) / det
        b = (s11 * t2 - s12 * t1) / det
        res = sorted(abs((a + b * x) / y - 1) for x, y in xs)
        print(
            f"  wire law over {len(xs)} lone writes: {a * 1e3:.3f} ms + {b * 1e9:.1f} ns/token (p50 |rel err| {pct(res, 50):.1%}, p90 {pct(res, 90):.1%}); prompt p10/p50/p90 {pct([x for x, _ in xs], 10):.0f}/{pct([x for x, _ in xs], 50):.0f}/{pct([x for x, _ in xs], 90):.0f}"
        )
        for lo, hi in ((0, 4096), (4096, 16384), (16384, 65536), (65536, 1 << 30)):
            v = [y * 1e3 for x, y in xs if lo <= x < hi]
            if v:
                print(
                    f"    prompt {lo}-{hi}: n {len(v)} wire p50 {pct(v, 50):.1f} ms p90 {pct(v, 90):.1f}"
                )
    sz = [r["pub_size"] for r in rows if r.get("pub_size")]
    if sz:
        pr = [r["prompt"] for r in rows if r.get("pub_size")]
        print(
            f"  publish size p50 {pct(sz, 50):.0f} vs prompt p50 {pct(pr, 50):.0f}; size/prompt p50 {pct([s / p for s, p in zip(sz, pr) if p], 50):.3f}"
        )


if __name__ == "__main__":
    for root in sys.argv[1:]:
        rows = record(root)
        report(root, rows)
        out = Path(os.environ.get("KVOUT", "/tmp")) / (
            "kvlaw_" + Path(root).parent.name + "_" + Path(root).name + ".jsonl"
        )
        with open(out, "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        print(f"  rows: {out}")
