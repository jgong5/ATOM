# SPDX-License-Identifier: MIT
"""fit_serve_get_weight.py LINK_IN LINK_OUT SPEC.json (#3720 item 46): LINK_OUT is the network file LINK_IN with
``interconnect.inter_node.serve_get_weight`` stated, the weight in transfers of a Store get in service on a serving
stage's NIC that ``COMPASS_KV_SERVE_STORE_GETS=1`` adds to the NIC's sharing (`atom.compass.fit.serve_get_weight`),
fitted on the CAL segments SPEC names, every stage replayed (the last at LINK_IN's ``serve_device_wait_last`` when it
states one); every other field is LINK_IN's. Written only if the fit passes its rule (leave-one-segment-out fold-mean MAE
below the weight 0's and lower in more than half the segments); the report goes to LINK_OUT + ".report.json" either way.

SPEC: {"writes": 4, "segments": [{"name", "steps": <record's prefill steps dir>, "steps_range": [first, last] (optional),
"gets": {"stamps": <steps dir>, "log": <prefill server.log>} | {"replay": <rows file>}}, ...]}. CAL records only."""

import datetime
import json
import sys
from pathlib import Path

from atom.compass.fit import serve_get_weight as sgw
from atom.compass.kv.transfer import ServeModel

FIELD = "serve_get_weight"


def main(argv) -> None:
    sys.path.insert(0, str(Path(__file__).parent))
    from fit_serve_last_wait import window

    link_in, link_out, spec_path = argv
    if Path(link_out).exists():
        sys.exit(f"{link_out} exists")
    doc = json.loads(Path(link_in).read_text())
    L = doc["interconnect"]["inter_node"]
    if FIELD in L:
        sys.exit(f"{link_in} already states {FIELD}")
    spec = json.loads(Path(spec_path).read_text())
    serve = ServeModel(
        chunk_bytes=int(L["serve_chunk_bytes"]),
        call_bandwidth_bytes_per_s=float(L["serve_call_bandwidth_bytes_per_s"]),
        call_s=float(L["serve_call_s"]),
        gather_s=float(L["serve_gather_s"]),
        gather_one_s=float(L["serve_gather_one_s"]),
        stagger_s=float(L["serve_stagger_s"]),
        device_wait=float(L["serve_device_wait"]),
        writes=int(spec.get("writes", 4)),
    )
    last = L.get("serve_device_wait_last")
    segs = {}
    for s in spec["segments"]:
        steps = Path(s["steps"])
        lo, hi = window(steps, s.get("steps_range"))
        g = s["gets"]
        gets = sgw.stamped_gets(g["stamps"], g["log"]) if "stamps" in g else sgw.replayed_gets(g["replay"])
        segs[s["name"]] = sgw.read_stages(steps, gets, lo, hi)
    rep = sgw.fit(segs, serve, None if last is None else float(last))
    rep.update(spec=spec, link_in=str(link_in), last_wait=last)
    Path(link_out + ".report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ("weight", "base", "loso", "fold_mean", "base_mean", "better", "passed")}, indent=1))
    if not rep["passed"]:
        sys.exit("the fit does not pass its rule: no link written")
    L[FIELD] = rep["weight"]
    prov = doc.setdefault("provenance", {})
    prov.setdefault("origins", {})[f"interconnect.inter_node.{FIELD}"] = {
        "origin": "probed",
        "record": "; ".join(s["steps"] for s in spec["segments"]),
        "p10": rep["weight"],
        "p90": rep["weight"],
    }
    prov["notes"] = (prov.get("notes", "") + f" | {FIELD} {rep['weight']}: scripts/compass/fit_serve_get_weight.py "
                     f"{datetime.date.today().isoformat()}, leave-one-segment-out over "
                     f"{', '.join(s['name'] for s in spec['segments'])} (fold-mean MAE {rep['fold_mean'] * 1e3:.1f} ms vs "
                     f"{rep['base_mean'] * 1e3:.1f} at weight 0, better in {rep['better']} of {len(segs)}; last stage at "
                     f"{last}); read only under COMPASS_KV_SERVE_STORE_GETS=1.")
    Path(link_out).write_text(json.dumps(doc, indent=2) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
