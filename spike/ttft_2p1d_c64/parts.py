#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Spike #6250: where a P/D deployment's TTFT goes when its prefill is a pipeline.

    python3 parts.py split OUT PARTS.json
    python3 parts.py compare SIM.json REAL.json [BAND]

`split` reads one deployment's records as deploy.sh lays them out: OUT/run.json,
OUT/prefill<k>/steps (stage 0 ``dp<r>.jsonl``, last stage ``pp<s>.dp<r>.jsonl``,
each simulated one with its ``.cost.jsonl``), OUT/prefill<k>/server.log,
OUT/decode/steps and the client's export under OUT/artifacts. Each profiling
request aiperf finished gets eight stamps on one clock, its send, the stage-0
entry of the first prefill forward holding it, the last stage's return of the
forward naming it, its KV pull's start and end, the decode's entry of the
forward naming it, the return of the decode's next output-producing forward
(which hands the first token over), and aiperf's first token, as
compass.engines.atom.report.split takes them except that the prefill's return
is its last stage's. Their differences are the parts `PARTS` names, and they
sum to aiperf's TTFT; ``store``, the request's Store read, is taken out of the
first. A real record states a pull by its KV writes (``*writes.jsonl``: the
first pull's receipt, the last write's notification) and a Store read by its
OFFLOAD-LOAD-PROF lines (the longest stage's ``total_ms``); a simulated one
states both in its server.log (``compass: KV transfer`` and ``compass:
mooncake_store load``, the load's lane wait in ``store_queued``). Stdlib only;
it writes PARTS.json and nothing else.

`compare` prints TTFT at p50 and p90 of each side, split by part as the mean of
the requests whose TTFT ranks within BAND (default 1%) of the quantile, ``kv``
the KV transfer's three parts together; each part's own p50 and p90; the parts
of the requests both sides served (one conversation and turn); and, for the
pulls that started alone on their prefill instance and those that started
beside another still in flight (``in_flight``), their wait before their bytes
move (``pull_queued``) and the seconds moving them.
"""

import glob
import gzip
import heapq
import json
import os
import re
import sys
from collections import defaultdict

PARTS = ("router_queue", "store", "prefill", "kv_wait", "kv_pull", "kv_after", "decode", "out")
MORE = ("store_queued", "pull_queued", "in_flight", "kv_blocks", "kv_mb", "chunks", "new_tokens", "loaded_tokens", "isl")
EPOCH_NS = 10**9  # compass.core.carriers.EPOCH_NS: a simulated client's offset
REAL_LOAD = re.compile(r"\[OFFLOAD-LOAD-PROF\] rank=\d+ req=(\d+) .*? total_ms=([\d.]+)")
SIM_LOAD = re.compile(r"mooncake_store load of (\d+), \d+ chunks: queued at ([\d.]+), from ([\d.]+) to ([\d.]+)")
SIM_PULL = re.compile(r"compass: KV transfer (\d+), (\d+) blocks, from ([\d.]+) to ([\d.]+) simulated s")
BAND = 0.01


def windows(path, simulated):
    """Each step of the record at `path` with its entry and return in seconds."""
    costs = None
    if simulated:
        costs = open(path[: -len(".jsonl")] + ".cost.jsonl", "rb")
        next(costs)  # its version line
    with open(path, "rb") as lines:
        for line in lines:
            step = json.loads(line)
            if costs is None:
                yield step, step["t_enter_ns"] * 1e-9, step["t_exit_ns"] * 1e-9
                continue
            cost = json.loads(next(costs))
            assert cost["step"] == step["step"], (path, cost["step"], step["step"])
            yield step, cost["t_s"], cost["t_s"] + cost["group_s"]


def prefill(side, simulated):
    """By request id (DP 1): stage 0's first entry, its forwards, the tokens they
    computed and loaded; the last stage's return of the forward naming it."""
    first, ret, chunks = {}, {}, defaultdict(lambda: [0, 0, 0])
    (path,) = glob.glob(f"{side}/steps/dp0.jsonl")
    for step, enter, _ in windows(path, simulated):
        for req, new, _ctx in step["batch"]:
            first.setdefault(req, enter)
            chunks[req][0] += 1
            chunks[req][1] += new
        for req, kind, held, upto in step.get("kv", ()):
            if kind == "load":
                chunks[req][2] += upto - held
    last = max(glob.glob(f"{side}/steps/pp*.dp0.jsonl"), default=path)
    for step, _, out in windows(last, simulated):
        for req, *_ in step["named"]:
            ret[req] = out
    return first, ret, chunks


def logged(side, simulated):
    """By prefill request id: its Store read and lane wait, and its KV pull's
    start, end, blocks (simulated), bytes (real) and wait before its bytes move:
    a real pull's first RDMA call less its first receipt; a simulated one's
    wait for the previous pull on its instance's links to end, the links moving
    one write at a time in arrival order (`compass.cost.kv_transfer.Link`),
    taken to the previous pull's reported end and so long by up to three link
    latencies (0.69 ms)."""
    store, pull = defaultdict(lambda: [0.0, 0.0]), {}
    with open(f"{side}/server.log", errors="replace") as log:
        for line in log:
            if simulated and (m := SIM_LOAD.search(line)):
                store[int(m[1])][0] += float(m[4]) - float(m[3])
                store[int(m[1])][1] += float(m[3]) - float(m[2])
            elif simulated and (m := SIM_PULL.search(line)):
                pull[int(m[1])] = [float(m[3]), float(m[4]), int(m[2]), None, None]
            elif not simulated and (m := REAL_LOAD.search(line)):
                held = store[int(m[1])]
                held[0], held[1] = max(held[0], float(m[2]) * 1e-3), None
    free = float("-inf")
    for held in sorted(pull.values(), key=lambda h: h[:2]):
        held[4], free = max(0.0, free - held[0]), max(free, held[1])
    moved = defaultdict(lambda: float("inf"))
    for path in glob.glob(f"{side}/steps/*writes.jsonl"):  # a real record's
        for line in open(path):
            w, inf = json.loads(line), float("inf")
            t = w["transfer_id"]
            a, b, _, n, _ = pull.get(t, (inf, 0.0, None, 0, None))
            a, b = min(a, w["t_receipt_ns"] * 1e-9), max(b, w["t_notify_ns"][1] * 1e-9)
            if w["rdma"]:
                moved[t] = min(moved[t], w["rdma"][0][0] * 1e-9)
            n += sum(r[2] for r in w["rdma"])
            pull[t] = [a, b, None, n, moved[t] - a if moved[t] < inf else None]
    ends = []  # each pull also counts the earlier pulls of its instance not yet ended
    for held in sorted(pull.values(), key=lambda h: h[:2]):
        while ends and ends[0] <= held[0]:
            heapq.heappop(ends)
        held.append(len(ends))
        heapq.heappush(ends, held[1])
    return store, pull


def decode(side, simulated):
    """By response id: the entry of the forward naming it and the return of its
    rank's next output-producing forward."""
    entry, hand = {}, {}
    (path,) = glob.glob(f"{side}/steps/dp0.jsonl")
    waiting = []
    for step, enter, out in windows(path, simulated):
        if step["produces_output"]:
            for name in waiting:
                hand[name] = out
            waiting = []
        for _req, _key, *name in step["named"]:
            if name:
                entry[name[0]] = enter
                waiting.append(name[0])
    return entry, hand


def client(out, simulated):
    """aiperf's finished profiling requests by response id: send, TTFT, ISL and
    (conversation, turn)."""
    sent = {}
    with gzip.open(f"{out}/artifacts/profile_export_raw.jsonl.gz", "rb") as lines:
        for line in lines:
            raw = json.loads(line)
            name = None
            for r in raw.get("responses") or ():
                data = [p["value"] for p in r.get("packets", ()) if p["name"] == "data"]
                if data:
                    name = json.loads(data[0]).get("id")
                    break
            sent[raw["metadata"]["x_request_id"]] = (raw["start_perf_ns"], name)
    done = {}
    with open(f"{out}/artifacts/profile_export.jsonl", "rb") as rows:
        for line in rows:
            row = json.loads(line)
            meta, m = row["metadata"], row.get("metrics", {})
            if meta.get("benchmark_phase") != "profiling" or "time_to_first_token" not in m:
                continue
            ns, name = sent.get(meta["x_request_id"], (None, None))
            if name and not row.get("error") and not meta.get("was_cancelled"):
                done[name] = {
                    "send": (ns - (EPOCH_NS if simulated else 0)) * 1e-9,
                    "ttft": m["time_to_first_token"]["value"] * 1e-3,
                    "isl": m["input_sequence_length"]["value"],
                    "turn": f"{meta['conversation_id']}#{meta['turn_index']}",
                }
    return done


def split(out):
    meta = json.load(open(f"{out}/run.json"))
    simulated = "run_file" in meta
    ports = {i["name"]: i.get("handshake_port") for i in meta.get("instances", ())}
    sides = [p for p in glob.glob(f"{out}/prefill[0-9]*") if os.path.isdir(p)]
    sides.sort(key=lambda p: int(p.split("prefill")[-1]))
    prefills = []
    for k, side in enumerate(sides):
        key = (
            ("remote_engine_id", f"compass-simulated-p{k}")
            if simulated
            else ("remote_handshake_port", ports[os.path.basename(side)])
        )
        prefills.append((key, *prefill(side, simulated), *logged(side, simulated)))
    entry, hand = decode(f"{out}/decode", simulated)
    own = {}
    for line in open(f"{out}/decode/steps/transfers.jsonl"):
        t = json.loads(line)
        (k,) = [k for k, p in enumerate(prefills) if t.get(p[0][0]) == p[0][1]]
        own[t["response_id"]] = (k, t["remote_dp_rank"], t["transfer_id"])
    rows, unsplit, negative = [], defaultdict(int), defaultdict(int)
    for name, c in client(out, simulated).items():
        if name not in own or name not in hand:
            unsplit["no step names it on every side"] += 1
            continue
        k, rank, req = own[name]
        _, first, ret, chunks, store, pull = prefills[k]
        if rank != 0 or req not in ret or req not in pull:
            unsplit["its prefill names no last-stage forward or pull of it"] += 1
            continue
        start, end, blocks, nbytes, waited, flying = pull[req]
        stamps = [c["send"], first[req], ret[req], start, end, entry[name], hand[name]]
        parts = [b - a for a, b in zip(stamps, [*stamps[1:], c["send"] + c["ttft"]])]
        read, queued = store[req] if req in store else (0.0, None)
        read = min(read, parts[0])
        n, new, loaded = chunks[req]
        row = dict(zip(PARTS, [parts[0] - read, read, *parts[1:]]))
        mb = nbytes and nbytes * 1e-6
        row |= dict(zip(MORE, (queued, waited, flying, blocks, mb, n, new, loaded, c["isl"])))
        for f in PARTS:
            negative[f] += row[f] < -1e-6
        rows.append(row | {"name": name, "turn": c["turn"], "instance": k, "ttft": c["ttft"]})
    return {"out": out, "simulated": simulated, "requests": rows, "unsplit": unsplit,
            "negative": {f: n for f, n in negative.items() if n}}


def quantile(xs, q):
    xs = sorted(xs)
    i = q * (len(xs) - 1)
    lo = int(i)
    return xs[lo] + (xs[min(lo + 1, len(xs) - 1)] - xs[lo]) * (i - lo)


def band(rows, q):
    """The requests whose TTFT ranks within BAND of quantile `q`."""
    rows = sorted(rows, key=lambda r: r["ttft"])
    n, w = len(rows), max(1, round(BAND * len(rows)))
    at = round(q * (n - 1))
    return rows[max(0, at - w) : at + w + 1]


def mean(rows, field):
    vals = [r[field] for r in rows if r[field] is not None]
    return sum(vals) / len(vals) if vals else float("nan")


def compare(sim, real):
    docs = [json.load(open(p)) for p in (sim, real)]
    for d in docs:
        for x in d["requests"]:
            x["kv"] = x["kv_wait"] + x["kv_pull"] + x["kv_after"]
        print(f"{d['out']}: {len(d['requests'])} requests split, unsplit {dict(d['unsplit'])},"
              f" negative parts {d['negative']}")
    shared = (*PARTS[:3], "kv", *PARTS[3:])
    fields = ("ttft", *shared, *MORE)
    for q in (0.5, 0.9):
        s, r = (band(d["requests"], q) for d in docs)
        a, b = (quantile([x["ttft"] for x in d["requests"]], q) for d in docs)
        print(f"\nTTFT p{round(q * 100)}: sim {a:.4f} s, real {b:.4f} s; the mean of the requests"
              f" within {BAND:.1%} of it (sim {len(s)}, real {len(r)}):")
        gap = mean(s, "ttft") - mean(r, "ttft")
        print(f"  {'part':<14}{'sim':>11}{'real':>11}{'gap':>11}{'share':>8}")
        for f in fields:
            a, b = mean(s, f), mean(r, f)
            share = f"{(a - b) / gap:8.1%}" if f in shared and gap else ""
            print(f"  {f:<14}{a:11.4f}{b:11.4f}{a - b:11.4f}{share}")
    print("\neach part's own p50 and p90 over every split request, sim / real:")
    for f in ("ttft", *shared, "pull_queued", "in_flight", "kv_blocks", "kv_mb"):
        a, b = ([x[f] for x in d["requests"] if x[f] is not None] or [float("nan")] for d in docs)
        print(f"  {f:<14}p50 {quantile(a, .5):.4f} / {quantile(b, .5):.4f}"
              f"   p90 {quantile(a, .9):.4f} / {quantile(b, .9):.4f}")
    by = [{x["turn"]: x for x in d["requests"]} for d in docs]
    both = sorted(set(by[0]) & set(by[1]))
    print(f"\nthe {len(both)} requests both sides served (conversation#turn), mean sim / real / gap:")
    for f in fields:
        a, b = mean([by[0][t] for t in both], f), mean([by[1][t] for t in both], f)
        print(f"  {f:<14}{a:11.4f}{b:11.4f}{a - b:11.4f}")
    print("\npulls with no other pull of their instance in flight at their start, and with one or"
          " more: count, mean wait before their bytes move, mean seconds moving them:")
    for side, d in zip(("sim", "real"), docs):
        for alone in (True, False):
            rows = [x for x in d["requests"] if (x["in_flight"] == 0) == alone]
            moving = [{"s": x["kv_pull"] - (x["pull_queued"] or 0.0)} for x in rows]
            print(f"  {side:<5}{'alone' if alone else 'beside':<8}{len(rows):7d}"
                  f"{mean(rows, 'pull_queued'):11.4f}{mean(moving, 's'):11.4f}")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "split":
        doc = split(sys.argv[2])
        with open(sys.argv[3], "w") as f:
            json.dump(doc, f)
        print(f"split: {len(doc['requests'])} requests, unsplit {dict(doc['unsplit'])},"
              f" negative parts {doc['negative']}")
    elif len(sys.argv) in (4, 5) and sys.argv[1] == "compare":
        BAND = float(sys.argv[4]) if len(sys.argv) == 5 else BAND
        compare(sys.argv[2], sys.argv[3])
    else:
        sys.exit(__doc__)
