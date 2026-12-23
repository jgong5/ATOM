#!/bin/bash
# aac_grade791.sh: grade791.py over every #791 rerun on this node that finished clean ($R/runs/<arm>/<tag>, its sim.log's
# EXIT client=0), in one container at #791's tree (one_real.py is the same in both arms). Out: $R/grades.jsonl, one
# line a run, its arm and repeat added.
set -u
R=/media/NVME/var/tmp/${USER:-root}/5372/rl791 D=/var/tmp/perzhang_rl791/dsv41
RUNS=${RUNS:-$R/runs} GRADES=${GRADES:-$R/grades.jsonl}   # aac_rl791cb.sh's runs: RUNS=$R/runs_pc
IMAGE=docker.io/rocm/atom-dev@sha256:dfab939840610124989d4864fbf7e3e0c5a786ab16c25acfa41c74e939d25d37
pairs=()
for f in "$RUNS"/*/*.logs/sim.log; do
  grep -q "EXIT client=0" "$f" || continue
  arm=$(basename "$(dirname "$(dirname "$f")")") tag=$(basename "$(dirname "$f")" .logs)
  base=$(sed -E 's/_r[0-9]+$//' <<< "$tag")
  case $base in
    rl_*) p=${base#rl_}; p=${p%_roof_s0}; p=${p/_c/_}; sim=/runs/$arm/$tag ;;
    cb_rl_*)  # a P/D run's view, as #791's views/sim_<run>: its client run beside the deployment's sides
      p=cellb_$(sed -E 's/^cb_rl_(.*)_scanon$/\1/' <<< "$base")
      pt=$(basename "$(ls -d "$RUNS/$arm/$tag"/c*:* | head -1)") v=$RUNS/$arm/$tag.view
      # The names #791's view of the run links, and only those: its 2P1D view links no prefill side.
      rm -rf "$v" && mkdir -p "$v"
      for x in $(ls "$HOME/agent_team/5372/rl791_in/perzhang_rl791/dsv41/views/sim_$base"); do
        case $x in artifacts | client | server.json) ln -sfn "../$tag/$pt/$x" "$v/$x" ;; *) ln -sfn "../$tag/deploy/$x" "$v/$x" ;; esac
      done
      sim=/runs/$arm/$tag.view ;;
  esac
  pairs+=("$p=$sim")
done
podman run --rm --name xingjche_5372_grade791 -e T=$D/tree/3d18e7b51/ATOM -e PYTHONPATH=$D/tree/3d18e7b51/ATOM \
  -e PYTHONDONTWRITEBYTECODE=1 -v "$R/tree:$D/tree:ro" -v "$HOME/agent_team/5372/rl791_in/perzhang_rl791/dsv41:/dsv41:ro" \
  -v "$RUNS:/runs:ro" -v "$(cd "$(dirname "$0")" && pwd):/spike:ro" --entrypoint bash "$IMAGE" \
  -c "cd / && nice -n 19 python3 /spike/grade791.py /dsv41/views /dsv41/grade ${pairs[*]}" |
  python3 -c '
import json, re, sys
for line in sys.stdin:
    if not line.startswith("{"):
        continue
    g = json.loads(line)
    arm, tag = g["sim"].split("/")[2:4]
    tag = tag.removesuffix(".view")
    rep = re.search(r"_r(\d+)$", tag)
    print(json.dumps({**g, "arm": arm, "rep": int(rep.group(1)) if rep else 1}))
' > "$GRADES"
wc -l < "$GRADES"
