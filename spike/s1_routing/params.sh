#!/bin/bash
# params.sh: inside a GPU-less container (gocpu.sh) on a CPU-only lease, the side pair's IRSW4 params the records
# give, as pair/calibrate.sh's `derive` and `params` steps make them, from s1_params.json: the inputs derived from
# the records (a point's files named with _ for its :, rec.sh), then the aiperf start and P wake fits into
# OUT/params/, on the c512 record's Store entry (tools/store_entry.py); fits.sh's side pair entry names them. The
# HTTP admit and intake loop params are not fitted: their derivation reads the tokenizer's `wait` stamps, which
# these records' P frontends wrote none of. Log: OUT/params.log.
set -u
K=$(cd "$(dirname "$0")" && pwd) H=/shared/amdgpu/home/xingjche_qle
T=$H/agent_team/trees/5333-sim@fa94b8ff39/ATOM OUT=$H/agent_team/5333/pair STORE=$H/agent_team/5333/store
D=$T/scripts/compass/pair E=$OUT/fits/c512/mooncake_store_entry.json
exec > "$OUT/params.log" 2>&1
export PYTHONPATH=$T
cd / || exit 1
mkdir -p "$OUT/fits/c512"
python3 "$K/tools/store_entry.py" "$E" "$OUT/c512/real" $((512 << 29)) > "$OUT/fits/c512/store_entry.txt" 2>&1 || exit 1
python3 - "$OUT" "$K/s1_params.json" "$D" << 'EOF' || exit 1
import json
import subprocess
import sys
from pathlib import Path

out, config, here = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
sys.path.insert(0, here)
from derive_common import derived  # noqa: E402

params = json.loads(config.read_text())["params"]


def run(tool, *argv):
    subprocess.run([sys.executable, f"{here}/{tool}", *map(str, argv)], check=True)


def at(record, point, name):
    path = derived(out, record, point, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def ran(record, point):
    return out / record / point.replace(":", "_")


for record, points in params["aiperf_start"]["runs"].items():
    for point in points:
        run("derive_start.py", "aps", ran(record, point), at(record, point, "aps"))
        caches = [*(ran(record, point) / "dataset_mmap").glob("*/manifest.json")]
        if len(caches) != 1:
            sys.exit(f"refused: {record}/{point} read {len(caches)} aiperf dataset caches, not one")
        run("derive_start.py", "conv", caches[0].parent, at(record, point, "conv"))
wakes = [out / r for r in params["p_wake"]["records"]]
run("derive_start.py", "wakes", *wakes, "--out", out / "derived" / "wakes.json.gz")
EOF
python3 "$D/aps_fit.py" "$OUT" "$K/s1_params.json" --jobs 32 && python3 "$D/mk_aps_params.py" "$OUT" &&
    python3 "$D/pwfit.py" "$OUT" "$E"
echo "params: rc=$?"
