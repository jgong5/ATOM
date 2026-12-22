#!/bin/bash
# search.sh ARM:SEED...: inside a GPU-less container (gocpu.sh) on a CPU-only lease, each point at once: `compass
# advice` over space.json narrowed to that arm and seed, into S/points/<ARM>-s<SEED>/, on task-5332's checkout
# (its `seeds`, not yet landed), the head taken as origin/task-5332; then its run copied into S/all/runs/, where
# `compass advice space.json S/all` tabulates every point, each one finished. The router LP's atomesh is built
# once from that checkout. Each point's log: S/points/<ARM>-s<SEED>.log.
set -u
K=$(cd "$(dirname "$0")" && pwd) H=/shared/amdgpu/home/xingjche_qle
T=$H/agent_team/trees/5333-sim@fa94b8ff39/ATOM S=$H/agent_team/5333/search
set -f; . "$K/arm_a.sh"; set +f
export AIPERF_EXTRA_ARGS=$CLIENT_ARGS HARNESS_PYTHON=/opt/agentx-venv/bin/python AITER_LOG_LEVEL=WARNING
export COMPASS_INTEGRATION_REF=origin/task-5332 PYTHONPATH=$T ATOMESH=$T/atom/mesh/target/release/atomesh
mkdir -p "$S/points" "$S/all/runs"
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
      echo "search: $p rc=$?" >> "$o.log"
      cp -r "$o"/runs/*-s"$seed" "$S/all/runs/" 2>> "$o.log" ) &
done
wait
for p in "$@"; do tail -1 "$S/points/${p%:*}-s${p#*:}.log"; done
