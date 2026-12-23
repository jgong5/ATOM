#!/bin/bash
# aac_grade1223.sh: grade1223.py over every aac_rl1223.sh run on this node that finished clean ($R/runs_c2/<arm>/<run>).
# Each run is graded through a view that links what its point's first real view links (the client run's exports beside
# the deployment's sides; 2P1D's real view holds its decode side alone), so a run and its reals count the same GPUs.
# The reals are rl791_c2/reals1223.tar's, unpacked on the node. Out: $R/grades_c2.jsonl, one line a run, its arm added.
set -u
R=/media/NVME/var/tmp/${USER:-root}/5372/rl791 H=$HOME/agent_team/5372
IMAGE=docker.io/rocm/atom-dev@sha256:dfab939840610124989d4864fbf7e3e0c5a786ab16c25acfa41c74e939d25d37
RL=var/tmp/perzhang_rl791/dsv41/views
(cd "$R" && flock prep.lock bash -c "[ -d c2/reals/var ] || { mkdir -p c2/reals && tar -C c2/reals -xf $H/c2/reals1223.tar; }")
declare -A REAL=([c307]=real_hi_c307_900 [c256]=real_hi_c256_900 [r240]=real_r240_c240_900 [w1c16]=real_w1_c16_600
  [w1c64]=real_w1_c64_600 [p2c128]=real_r2p1d2_c128_900)
pairs=()
for f in "$R"/runs_c2/*/*.logs/sim.log; do
  grep -q "EXIT client=0" "$f" || continue
  arm=$(basename "$(dirname "$(dirname "$f")")") run=$(basename "$(dirname "$f")" .logs)
  point=$(sed -E 's/^x1eg_(.*)_(scanon|s[0-9]+)$/\1/' <<< "$run")
  d=$R/runs_c2/$arm/$run pt=$(basename "$(ls -d "$d"/c*:* | head -1)") v=$R/runs_c2/$arm/$run.view
  rm -rf "$v" && mkdir -p "$v"
  for x in $(ls "$R/c2/reals/$RL/${REAL[$point]}"); do
    case $x in artifacts | client | server.json) ln -sfn "../$run/$pt/$x" "$v/$x" ;; *) ln -sfn "../$run/deploy/$x" "$v/$x" ;; esac
  done
  pairs+=("$point=/runs/$arm/$run.view")
done
podman run --rm --name xingjche_5372_grade1223 -e T=/t/ATOM -e PYTHONPATH=/t/ATOM -e PYTHONDONTWRITEBYTECODE=1 \
  -v "$R/c2/tree/c2old:/t:ro" -v "$R/c2/reals:/reals:ro" -v "$R/runs_c2:/runs:ro" \
  -v "$(cd "$(dirname "$0")" && pwd):/spike:ro" --entrypoint bash "$IMAGE" \
  -c "cd / && nice -n 19 python3 /spike/grade1223.py /reals ${pairs[*]}" |
  python3 -c '
import json, sys
for line in sys.stdin:
    if line.startswith("{"):
        g = json.loads(line)
        print(json.dumps({**g, "arm": g["sim"].split("/")[2]}))
' > "$R/grades_c2.jsonl"
wc -l < "$R/grades_c2.jsonl"
