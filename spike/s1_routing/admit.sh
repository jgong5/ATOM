#!/bin/bash
# admit.sh: inside gocpu.sh's container on a CPU-only lease, the side pair's COMPASS_HTTP_ADMIT params, as
# pair/calibrate.sh's `derive` (its admit part) and `params` steps make them, from s1_params.json's `admit` and
# `loop`, with the pair scripts of b4f45854fa (#5445: `derive_admit.py seg` joins a record whose P frontend stamped
# no tokenizer wait by its prep stamps): each point's cohort and intake segments, then fit_admit.py, fit_loop.py on
# P's host laws fits.sh published and mk_admit_params.py, into OUT/params/admit.json. pair.sh's entry names it.
# Log: OUT/admit.log.
set -u
K=$(cd "$(dirname "$0")" && pwd) H=/shared/amdgpu/home/xingjche_qle
P=$H/agent_team/trees/5333-pair@b4f45854fa/pair OUT=$H/agent_team/5333/pair STORE=$H/agent_team/5333/store
LAW=$STORE/host_laws/AMD-EPYC-9575F-64-Core-Processor-32561f57a52c5c369893e29b6c2c162-$(sed -n 's/^rc=0 .* token=//p' "$OUT/fit/prefill/host/DONE")
exec > "$OUT/admit.log" 2>&1
cd / || exit 1
[ -d "$LAW" ] || { echo "admit: no P host laws at $LAW"; exit 1; }
python3 - "$OUT" "$K/s1_params.json" "$P" << 'PY' || exit 1
import json
import subprocess
import sys
from pathlib import Path

out, config, here = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
sys.path.insert(0, here)
from derive_common import derived  # noqa: E402

params = json.loads(config.read_text())["params"]
admit = params["admit"]
cohorts = {(r, p) for r, ps in admit["runs"].items() for p in ps} | {*params["loop"]["runs"].items()}
for record, point in sorted(cohorts):
    name, deploy = f"{record}/{point}", out / record / "real"
    cohort = derived(out, record, point, "cohort")
    cohort.parent.mkdir(parents=True, exist_ok=True)
    run = [sys.executable, f"{here}/derive_admit.py"]
    subprocess.run([*run, "cohort", name, deploy, out / record / point.replace(":", "_"), "--out", cohort], check=True)
    if point in admit["runs"].get(record, []):
        seg = derived(out, record, point, "seg")
        subprocess.run([*run, "seg", name, deploy / "prefill" / "steps", cohort, str(admit["at_s"]), "--out", seg], check=True)
PY
python3 "$P/fit_admit.py" "$OUT" "$K/s1_params.json" && python3 "$P/fit_loop.py" "$OUT" "$K/s1_params.json" "$LAW" &&
    python3 "$P/mk_admit_params.py" "$OUT"
echo "admit: rc=$?"
