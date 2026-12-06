# SPDX-License-Identifier: MIT
"""mk_admit_params.py HEADFIT.json LOOPFIT.json OUT.json : admitorder (wuhuikx/LLM-Booster#752; originally mk_params2.py).

COMPASS_HTTP_ADMIT's shipped params set dsv41_cal2 (atom/compass/admit_params/dsv41_cal2.json) from fit_admit.py's
and fit_loop.py's outputs, unedited (dsv41_cal1's head lag + the loop's response terms, PLAN AMENDMENT 6), with both
fits' provenance: fit_tool_sha256 is the sha256 of the fit_admit.py and fit_loop.py beside this file. Stdlib only.
"""

import hashlib
import json
import sys
from pathlib import Path


def load(path):
    with open(path) as fh:
        return json.load(fh)


h, loop = load(sys.argv[1]), load(sys.argv[2])
d = Path(__file__).parent


def sha(f):
    return hashlib.sha256((d / f).read_bytes()).hexdigest()


out = {
    "name": "dsv41_cal2",
    "model": "prefill frontend admit order + loop response work (compass_loop SharedLock, HttpChannel head lag, _stamping response charge, #752)",
    "cal_only": True,
    "units": "seconds; per request body byte; per response; per prompt token id carried",
    "head_s_per_byte": h["head_s_per_byte"],
    "loop": {
        "response_s": loop["response_s"],
        "response_token_s": loop["response_token_s"],
    },
    "gil": "shared (processor sharing; no parameter)",
    "fitted_by": {
        "head_s_per_byte": "fit_admit.py",
        "loop": "fit_loop.py (W 2 s; PLAN_admit AMENDMENT 6)",
    },
    "fit_tool_sha256": {
        "fit_admit.py": sha("fit_admit.py"),
        "fit_loop.py": sha("fit_loop.py"),
    },
    "fit": h["fit"],
    "loop_fit": loop["fit"],
}
with open(sys.argv[3], "w") as fh:
    json.dump(out, fh, indent=1)
print(json.dumps({"head_s_per_byte": out["head_s_per_byte"], "loop": out["loop"]}))
