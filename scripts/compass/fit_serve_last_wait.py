# SPDX-License-Identifier: MIT
"""fit_serve_last_wait.py LINK_IN LINK_OUT SPEC.json (#3720 item 46): LINK_OUT is the network file LINK_IN with
``interconnect.inter_node.serve_device_wait_last`` stated, the wait on its device queue the last prefill stage's KV write
calls take under ``COMPASS_KV_SERVE_LAST_WAIT=1`` (`atom.compass.fit.serve_last_wait`), fitted on the CAL segments SPEC
names; every other field is LINK_IN's. Written only if the fit passes its rule (leave-one-segment-out fold-mean MAE below the
unqueued last stage's and lower in more than half the segments); the report goes to LINK_OUT + ".report.json" either way.

SPEC: {"segments": [{"name", "steps": <record's prefill steps dir>, "stage": 3, "steps_range": [first, last] (stage-0
steps, optional; the window then runs from the first's enter to the last's + 30 s)}, ...]}. CAL records only."""

import datetime
import json
import math
import sys
from pathlib import Path

from atom.compass.fit import serve_last_wait as slw
from atom.compass.kv.transfer import ServeModel

FIELD = "serve_device_wait_last"


def window(steps: Path, rng) -> tuple:
    if not rng:
        return -math.inf, math.inf
    ts = []
    for line in open(steps / "dp0.jsonl"):
        if '"t_enter_ns"' not in line:
            continue
        d = json.loads(line)
        if rng[0] <= d["step"] <= rng[1]:
            ts.append(d["t_enter_ns"] / 1e9)
    return min(ts), max(ts) + 30.0


def main(argv) -> None:
    link_in, link_out, spec_path = argv
    if Path(link_out).exists():
        sys.exit(f"{link_out} exists")
    doc = json.loads(Path(link_in).read_text())
    L = doc["interconnect"]["inter_node"]
    if FIELD in L:
        sys.exit(f"{link_in} already states {FIELD}")
    serve = ServeModel(
        chunk_bytes=int(L["serve_chunk_bytes"]),
        call_bandwidth_bytes_per_s=float(L["serve_call_bandwidth_bytes_per_s"]),
        call_s=float(L["serve_call_s"]),
        gather_s=float(L["serve_gather_s"]),
        gather_one_s=float(L["serve_gather_one_s"]),
        stagger_s=float(L["serve_stagger_s"]),
        device_wait=float(L["serve_device_wait"]),
        writes=int(json.loads(Path(spec_path).read_text()).get("writes", 4)),
    )
    spec = json.loads(Path(spec_path).read_text())
    segs = []
    for s in spec["segments"]:
        steps = Path(s["steps"])
        lo, hi = window(steps, s.get("steps_range"))
        segs.append(slw.read_segment(s["name"], steps, int(s.get("stage", 3)), lo, hi))
    rep = slw.fit(segs, serve)
    rep["spec"] = spec
    rep["link_in"] = str(link_in)
    Path(link_out + ".report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ("wait", "base", "loso", "fold_mean", "base_mean", "better", "passed")}, indent=1))
    if not rep["passed"]:
        sys.exit("the fit does not pass its rule: no link written")
    L[FIELD] = rep["wait"]
    prov = doc.setdefault("provenance", {})
    prov.setdefault("origins", {})[f"interconnect.inter_node.{FIELD}"] = {
        "origin": "probed",
        "record": "; ".join(s["steps"] for s in spec["segments"]),
        "p10": rep["wait"],
        "p90": rep["wait"],
    }
    prov["notes"] = (prov.get("notes", "") + f" | {FIELD} {rep['wait']}: scripts/compass/fit_serve_last_wait.py "
                     f"{datetime.date.today().isoformat()}, leave-one-segment-out over "
                     f"{', '.join(s['name'] for s in spec['segments'])} (fold-mean MAE {rep['fold_mean'] * 1e3:.1f} ms vs "
                     f"{rep['base_mean'] * 1e3:.1f} unqueued, better in {rep['better']} of {len(segs)}); read only under "
                     "COMPASS_KV_SERVE_LAST_WAIT=1.")
    Path(link_out).write_text(json.dumps(doc, indent=2) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
