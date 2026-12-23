"""split_compare.py REAL SIM OUT: where a simulated run's TTFT goes against its real run's, over the profiling phase's successful
requests each split. REAL's split is its own request_split.json where it holds one; SIM's, and REAL's otherwise, is `compass.engines.atom.report.split.split` run again
with its one-clock order check eased to 50 ms (a simulated run's first token can come a few ms before its decode
forward's hand-over, which the check refuses), written to OUT/split.json with the requests it eased counted. Prints,
per run, each part of a request's latency (queue, prefill, KV transfer, forward TTFT, aiperf TTFT) at p50, p90 and
mean, over all requests and by whether the request loaded tokens from the Store, then by prompt length band; the
same as JSON in OUT/compare.json. Run with PYTHONPATH at a compass checkout."""

import json
import statistics
import sys
from pathlib import Path

from compass.engines.atom.report import split as splitter

real, sim, out = (Path(a) for a in sys.argv[1:4])
out.mkdir(parents=True, exist_ok=True)

pairwise = splitter.itertools.pairwise


def eased_split(run):
    """`run`'s split with the order check eased to 50 ms, and the requests it eased."""
    eased = []

    def counted(items):
        pairs = list(pairwise(items))
        if any(y < x - 1e-9 for (_, x), (_, y) in pairs):
            eased.append(max(x - y for (_, x), (_, y) in pairs))
        return pairs

    splitter.RESOLUTION_S, splitter.itertools.pairwise = 0.05, counted
    try:
        doc = splitter.split(run)
    finally:
        splitter.RESOLUTION_S, splitter.itertools.pairwise = 1e-9, pairwise
    return doc | {"eased": {"requests": len(eased), "max_s": max(eased, default=0.0)}}


doc = eased_split(sim)
(out / "split.json").write_text(json.dumps(doc))
own = real / "request_split.json"
held = json.loads(own.read_text()) if own.exists() else {}
runs = {"real": held if "requests" in held else eased_split(real), "sim": doc}

PARTS = ("queue_s", "prefill_s", "kv_transfer_s", "forward_ttft_s", "ttft_s")
BANDS = ((0, 8192), (8192, 32768), (32768, 65536), (65536, 131072), (131072, 1 << 30))


def stats(rows, part):
    xs = sorted(r[part] for r in rows if r.get(part) is not None)
    if not xs:
        return None
    return {
        "n": len(xs),
        "p50": xs[len(xs) // 2],
        "p90": xs[int(0.9 * (len(xs) - 1))],
        "mean": statistics.fmean(xs),
    }


def prompt(r):
    return r.get("input_tokens") or r.get("input_sequence_length") or 0


result = {}
for name, d in runs.items():
    rows = [r for r in d["requests"] if r.get("phase") == "profiling" and r.get("status") == "success"]
    groups = {
        "all": rows,
        "store load": [r for r in rows if r.get("lmcache_load_tokens")],
        "no store load": [r for r in rows if not r.get("lmcache_load_tokens")],
    }
    for lo, hi in BANDS:
        groups[f"prompt {lo}-{hi}"] = [r for r in rows if lo <= prompt(r) < hi]
    result[name] = {g: {p: stats(rs, p) for p in PARTS} for g, rs in groups.items()}
    result[name]["unsplit"] = len(d.get("unsplit", {}))
result["eased"] = {n: d.get("eased") for n, d in runs.items()}
(out / "compare.json").write_text(json.dumps(result, indent=1))
print(
    "sim eased:",
    doc["eased"],
    "| unsplit real",
    result["real"]["unsplit"],
    "sim",
    result["sim"]["unsplit"],
)
for g in result["real"]:
    if g == "unsplit":
        continue
    print(f"== {g}")
    for p in PARTS:
        a, b = result["real"][g][p], result["sim"][g][p]
        if not a or not b:
            print(f"  {p:16s} real {a} sim {b}")
            continue
        print(
            f"  {p:16s} n {a['n']:6d}/{b['n']:6d}  p50 {a['p50'] * 1e3:9.1f} / {b['p50'] * 1e3:9.1f} ms"
            f"  p90 {a['p90'] * 1e3:9.1f} / {b['p90'] * 1e3:9.1f}  mean {a['mean'] * 1e3:9.1f} / {b['mean'] * 1e3:9.1f}"
        )
