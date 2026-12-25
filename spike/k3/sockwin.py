#!/usr/bin/env python3
"""sockwin.py SOCKMON.jsonl START END: one lane's sockmon.py samples over [START, END] (ISO, UTC; a run's aiperf window,
the "start" and "end" of its queue log's window shares): the busy cores on the lane's socket outside its CPUs and
siblings (mean and max), the lane's busy cores (mean) and their busy-weighted clock (MHz, mean of lane_mhz_w), as
#4921's AAC runs were summarised."""
import datetime as dt
import json
import sys

ts = lambda s: dt.datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc).timestamp()
path, s, e = sys.argv[1], ts(sys.argv[2]), ts(sys.argv[3])
w = [x for x in map(json.loads, open(path)) if s <= x["t"] <= e]
if not w:
    sys.exit(f"sockwin: no samples in [{sys.argv[2]}, {sys.argv[3]}]")
so = [x["socket_busy_outside"] for x in w]
lw = [x["lane_mhz_w"] for x in w if x.get("lane_mhz_w") is not None]
print(json.dumps({"samples": len(w), "socket": w[0]["socket"], "socket_busy_outside_mean": round(sum(so) / len(so), 2),
                  "socket_busy_outside_max": max(so), "lane_busy_mean": round(sum(x["lane_busy"] for x in w) / len(w), 2),
                  "lane_mhz_busy_weighted": round(sum(lw) / len(lw)) if lw else None}))
