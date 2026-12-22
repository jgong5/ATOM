"""idle.py REC CLIENT: the P side's whole-group idle dummy step over REC's graded window, for the simulated run's
COMPASS_IDLE_DP_GROUP_S, as yajizhan's phic/idle_measure.py measures it, over every P instance (prefill0..prefillN).

A step counts when every DP rank of its instance ran it as a dummy with no batch. The graded window is the first to
the last send of CLIENT's profiling records (a record.sh point) (artifacts/profile_export.jsonl, unix ns); step stamps are CLOCK_MONOTONIC
ns of the P node, mapped with this host's boot epoch, so run it on the P node (or in a container on it). Prints each
rank's median wall time and, last, IDLE=<mean of the rank medians, 0.1 ms>."""

import json
import statistics as st
import sys
import time
from pathlib import Path

rec, client = Path(sys.argv[1]), Path(sys.argv[2])
boot_ns = time.time_ns() - time.clock_gettime_ns(time.CLOCK_MONOTONIC)
sends = []
for line in (client / "artifacts/profile_export.jsonl").read_text().splitlines():
    m = json.loads(line).get("metadata", {})
    if m.get("benchmark_phase") == "profiling" and m.get("request_start_ns"):
        sends.append(m["request_start_ns"])
t0, t1 = min(sends) - boot_ns, max(sends) - boot_ns
medians = []
for inst in [
    i
    for i in [rec / "prefill", *sorted(rec.glob("prefill[0-9]*"))]
    if (i / "steps").is_dir()
]:
    ranks = {}
    for f in sorted((inst / "steps").glob("dp*[0-9].jsonl")):
        m = {}
        for line in f.read_text().splitlines():
            s = json.loads(line)
            if t0 <= s["t_enter_ns"] <= t1:
                m[s["step"]] = (
                    bool(s.get("is_dummy_run")) and not s.get("batch"),
                    (s["t_exit_ns"] - s["t_enter_ns"]) / 1e9,
                )
        ranks[f.stem] = m
    if not ranks:
        continue
    common = set.intersection(*(set(m) for m in ranks.values()))
    idle = [k for k in common if all(m[k][0] for m in ranks.values())]
    if not idle:
        print(f"{inst.name}: no whole-group idle dummy in the graded window")
        continue
    for r, m in ranks.items():
        w = sorted(m[k][1] for k in idle)
        medians.append(st.median(w))
        print(
            f"{inst.name}/{r}: steps in window {len(m)}, whole-group idle dummies {len(w)}, wall median "
            f"{st.median(w) * 1e3:.3f} ms (p10 {w[len(w) // 10] * 1e3:.3f}, p90 {w[9 * len(w) // 10] * 1e3:.3f})"
        )
if not medians:
    sys.exit(f"idle: no whole-group idle dummy in {rec}'s graded window")
print(f"IDLE={round(sum(medians) / len(medians), 4)}")
