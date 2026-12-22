#!/bin/bash
# search.sh ARM:SEED...: inside a GPU-less container (gocpu.sh) on a CPU-only lease, each point at once: `compass
# advice` over space.json narrowed to that arm and seed, into S/points/<ARM>-s<SEED>/, on task-5332's checkout
# (its `seeds`, not yet landed), the head taken as origin/task-5332; tools/table.py reads every point's
# results.json into S1's table. The router LP's atomesh is built once from that checkout. Each point's log:
# S/points/<ARM>-s<SEED>.log. Exits 1 when a point's search does.
set -u
K=$(cd "$(dirname "$0")" && pwd) H=/shared/amdgpu/home/xingjche_qle
T=$H/agent_team/trees/5333-sim@fa94b8ff39/ATOM S=$H/agent_team/5333/search
set -f; . "$K/arm_a.sh"; set +f
# arm_a.sh's client arguments and aiperf variables alone: deploy.sh would set PREFILL_ENV and DECODE_ENV in a
# simulated point's instances, over the space file's.
unset PREFILL_ENV DECODE_ENV PREFILL_ARGS DECODE_ARGS ROUTER_ARGS
export AIPERF_EXTRA_ARGS=$CLIENT_ARGS HARNESS_PYTHON=/opt/agentx-venv/bin/python AITER_LOG_LEVEL=WARNING
export COMPASS_INTEGRATION_REF=origin/task-5332 PYTHONPATH=$T ATOMESH=$T/atom/mesh/target/release/atomesh
mkdir -p "$S/points"
git config --global --add safe.directory '*'
(
    flock 9
    [ -x "$ATOMESH" ] || { cp /app/ATOM/atom/mesh/Cargo.lock "$T/atom/mesh/" && cd "$T/atom/mesh" &&
        cargo build --release --bin atomesh -j 16 > "$S/atomesh_build.log" 2>&1; }
) 9> "$S/atomesh.lock"
[ -x "$ATOMESH" ] || { echo "search: no atomesh"; exit 1; }
cd /
for p in "$@"; do
    arm=${p%:*} seed=${p#*:} o=$S/points/$arm-s$seed
    python3 - "$K/space.json" "$arm" "$seed" > "$o.space.json" << 'EOF'
import json, sys
space, arm, seed = json.load(open(sys.argv[1])), sys.argv[2], int(sys.argv[3])
space["dimensions"]["arm"] = {arm: space["dimensions"]["arm"][arm]}
space["seeds"] = [seed]
print(json.dumps(space, indent=1))
EOF
    ( "$T/scripts/compass/compass" advice "$o.space.json" "$o" > "$o.log" 2>&1
      echo "search: $p rc=$?" >> "$o.log" ) &
done
wait
rc=0
for p in "$@"; do
    tail -1 "$S/points/${p%:*}-s${p#*:}.log"
    grep -q "^search: $p rc=0$" "$S/points/${p%:*}-s${p#*:}.log" || rc=1
done
exit $rc
