"""paired.py S ATTR: S1's arms against arm A, paired by seed, from S/points/<arm>-s<seed>/results.json (`compass
advice`'s rows) and ATTR, attr.py's JSON lines over the same runs: per arm and metric, each seed's change from arm
A's run at that seed (% for a rate, latency or split part, pp for a hit share), their mean, and whether the change is called by
LLM-Booster#945's reading rule: all seeds agree in sign and |mean| > 2 % (1 pp for a hit share). TTFT is an HTTP
deployment's (the search's transport; brecAx2 ran gRPC sessions). Then each arm's own split parts (queue,
prefill, their sum as the P side, KV transfer) and per-rank balance (the busiest DP rank's mean rows over the mean,
P's busier instance and D), mean over its seeds. Markdown on stdout, both as JSON in S/paired.json. Stdlib only."""

import json
import re
import statistics
import sys
from pathlib import Path

S, ATTR = Path(sys.argv[1]), Path(sys.argv[2])
attr = {}
for line in ATTR.read_text().splitlines():
    if line.strip().startswith("{"):
        a = json.loads(line)
        attr[str(Path(a["run"]).resolve())] = a


def side(a):
    """A run's P side: its requests' mean queue plus mean prefill seconds."""
    q, p = (a.get(k) or {} for k in ("queue_s", "prefill_s"))
    return q["mean"] + p["mean"] if q.get("mean") is not None and p.get("mean") is not None else None


def busiest(a, prefix):
    """The busiest DP rank's mean rows over the ranks' mean, the largest over the run's sides named `prefix`."""
    got = [b["max_over_mean"] for k, b in a.items() if k.startswith(prefix) and b and b.get("max_over_mean")]
    return max(got) if got else None


runs: dict = {}
for f in sorted(S.glob("points/*-s*/results.json")):
    arm, seed = re.fullmatch(r"(.+)-s(\d+)", f.parent.name).groups()
    (row,) = json.loads(f.read_text())["rows"]
    a = attr.get(str(Path(row["run"]).resolve()), {})
    runs.setdefault(arm, {})[int(seed)] = {
        "tok/s per GPU": row.get("throughput per GPU"),
        "TTFT mean": (a.get("ttft_s") or {}).get("mean"),
        "TTFT p50": (a.get("ttft_s") or {}).get("p50"),
        "TTFT p90": (a.get("ttft_s") or {}).get("p90"),
        "ITL p50": (a.get("native_itl_s") or {}).get("p50"),
        "ITL p90": (a.get("native_itl_s") or {}).get("p90"),
        "E2E mean": (a.get("e2el_s") or {}).get("mean"),
        "hit total": a.get("hit_total"),
        "hit HBM": a.get("hit_hbm"),
        "hit Store": a.get("hit_store"),
        "queue mean": (a.get("queue_s") or {}).get("mean"),
        "queue p90": (a.get("queue_s") or {}).get("p90"),
        "prefill mean": (a.get("prefill_s") or {}).get("mean"),
        "P side mean": side(a),
        "KV transfer mean": (a.get("kv_transfer_s") or {}).get("mean"),
        "KV transfer p90": (a.get("kv_transfer_s") or {}).get("p90"),
        "P busiest/mean": busiest(a, "balance_prefill"),
        "D busiest/mean": busiest(a, "balance_decode"),
    }
SHARES = ("hit total", "hit HBM", "hit Store")
METRICS = (
    "tok/s per GPU", "TTFT mean", "TTFT p50", "TTFT p90", "ITL p50", "ITL p90", "E2E mean", *SHARES,
    "queue mean", "queue p90", "P side mean", "KV transfer mean",
)
#: Each arm's own values, mean over its seeds: the split's parts in seconds and the per-rank balance.
LEVELS = ("queue mean", "queue p90", "prefill mean", "P side mean", "KV transfer mean", "KV transfer p90",
          "P busiest/mean", "D busiest/mean")
base = runs.get("A", {})
rows = []
print("| arm | " + " | ".join(METRICS) + " |")
print("|---|" + "---|" * len(METRICS))
for arm, seeds in runs.items():
    if arm == "A":
        continue
    out, cells = {"arm": arm}, []
    for m in METRICS:
        deltas = []
        for s, v in sorted(seeds.items()):
            b = base.get(s, {}).get(m)
            if v[m] is None or b is None:
                continue
            deltas.append((v[m] - b) * 100 if m in SHARES else (v[m] / b - 1) * 100)
        if not deltas:
            out[m], cells = None, cells + ["-"]
            continue
        mean = statistics.fmean(deltas)
        bar = 1.0 if m in SHARES else 2.0
        called = len(deltas) == 4 and (all(d > 0 for d in deltas) or all(d < 0 for d in deltas)) and abs(mean) > bar
        out[m] = {"mean": mean, "seeds": deltas, "called": called}
        unit = " pp" if m in SHARES else " %"
        cells.append(("**" if called else "") + f"{mean:+.1f}{unit}" + ("**" if called else "")
                     + " [" + "/".join(f"{d:+.1f}" for d in deltas) + "]")
    rows.append(out)
    print(f"| {arm} vs A | " + " | ".join(cells) + " |")
print()
print("| arm | " + " | ".join(LEVELS) + " |")
print("|---|" + "---|" * len(LEVELS))
levels = {}
for arm, seeds in runs.items():
    levels[arm] = {}
    cells = []
    for m in LEVELS:
        got = [v[m] for v in seeds.values() if v[m] is not None]
        levels[arm][m] = statistics.fmean(got) if got else None
        cells.append("-" if not got else (f"{levels[arm][m]:.3f}" if "busiest" in m else f"{levels[arm][m]:.3f} s"))
    print(f"| {arm} | " + " | ".join(cells) + " |")
(S / "paired.json").write_text(json.dumps({"base": base, "rows": rows, "levels": levels}, indent=1) + "\n")
