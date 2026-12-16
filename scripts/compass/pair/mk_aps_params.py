# SPDX-License-Identifier: MIT
"""mk_aps_params.py OUT : aiperfstart (wuhuikx/LLM-Booster#752; originally mk_params.py).

The aiperf start model's parameters file, OUT/params/aiperf_start.json, from aps_fit.py's output there, aps_fit.json,
named OUT's name, the calibration's, in the layout of the shipped ones
(compass_harness/compass_harness/aiperf_start_params/<name>.json), with provenance: fit_tool_sha256 is the sha256 of the
aps_fit.py beside this file, inputs_sha256 that of every file fitted_on names (paths as aps_fit.py was given them: run
it where they resolve). Stdlib only.
"""

import hashlib
import json
import sys
from pathlib import Path

params = Path(sys.argv[1]).resolve() / "params"
name, out = params.parent.name, params / "aiperf_start.json"
with open(params / "aps_fit.json") as fh:
    d = json.load(fh)
tool = Path(__file__).with_name(
    "aps_fit.py"
)  # originally a fixed path to the same file


def sha(f):
    with open(f, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


inputs = {f: sha(f) for p in d["fitted_on"] for f in p.split(":")}
params = {
    "name": name,
    "model": "aiperf start order (compass_harness.aiperf_start, #752)",
    "fitted_by": f"aps_fit.py --miss-feats {','.join(d['miss_feats'])} "
    + ("--miss-yield " if d.get("miss_yield") else "")
    + (f"--boot {d['boot']['n']} --seed {d['boot']['seed']}" if "boot" in d else ""),
    "fit_tool_sha256": sha(tool),
    "fitted_on": d["fitted_on"],
    "inputs_sha256": inputs,
    "cal_only": True,
    "units": "seconds; MB = 1e6 bytes: the request body (b), the conversation as serialized in the aiperf memory map (convmb)",
    "miss_yield": d.get("miss_yield", False),
    "gap_s": d["gap_s"],
    "release_gap_s": d["release_gap_s"],
    "release_bursts_s_n": d["release_bursts"],
    "post_s_per_mb": d["post_s_per_mb"],
    "cost": d["cost"],
    "ci90": d.get("ci90"),
    "n": d["n"],
    "n_by_class": d["n_by_class"],
    "rmse_s": d["rmse_s"],
    "per_record": d["per_record"],
}
with open(out, "w") as fh:
    json.dump(params, fh, indent=1)
print(out, "written")
