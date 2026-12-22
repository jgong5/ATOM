#!/bin/bash
# search.sh ARM:SEED...: inside a GPU-less container (gocpu.sh) on a CPU-only lease, each point at once: `compass
# advice` over space.json narrowed to that arm and seed, into S/points/<ARM>-s<SEED>/, on task-5332's checkout
# (its `seeds`, not yet landed), the head taken as origin/task-5332; tools/table.py reads every point's
# results.json into S1's table. S is search_admit/ where the side pair entry (pair.sh) prices the HTTP admit,
# search/ where it does not, as for arm A seed 0's first run (a0.sh). The router LP's atomesh is built once from
# that checkout. Each point's log: S/points/<ARM>-s<SEED>.log. Exits 1 when a point's search does.
set -u
K=$(cd "$(dirname "$0")" && pwd) H=/shared/amdgpu/home/xingjche_qle
T=$H/agent_team/trees/5333-sim@fa94b8ff39/ATOM S=$H/agent_team/5333/search
grep -qs COMPASS_HTTP_ADMIT "$H/agent_team/5333/store/pairs/pair.json" && S=${S}_admit
set -f; . "$K/arm_a.sh"; set +f
# arm_a.sh's client arguments and aiperf variables alone: deploy.sh would set PREFILL_ENV and DECODE_ENV in a
# simulated point's instances, over the space file's.
unset PREFILL_ENV DECODE_ENV PREFILL_ARGS DECODE_ARGS ROUTER_ARGS
export AIPERF_EXTRA_ARGS=$CLIENT_ARGS AITER_LOG_LEVEL=WARNING
export COMPASS_INTEGRATION_REF=origin/task-5332 PYTHONPATH=$T ATOMESH=$T/atom/mesh/target/release/atomesh
mkdir -p "$S/points"
git config --global --add safe.directory '*'
(
    flock 9
    [ -x "$ATOMESH" ] || { cp /app/ATOM/atom/mesh/Cargo.lock "$T/atom/mesh/" && cd "$T/atom/mesh" &&
        cargo build --release --bin atomesh -j 16 > "$S/atomesh_build.log" 2>&1; }
) 9> "$S/atomesh.lock"
[ -x "$ATOMESH" ] || { echo "search: no atomesh"; exit 1; }
# The simulated client's Python: the image's agentx venv with this checkout's compass-harness installed, as
# USER_QUICKSTART's Environment makes it over /opt/venv; made once in the AAC home, which every node mounts.
V=$S/simpy
(
    flock 9
    "$V/bin/python" -c "import compass_harness" 2> /dev/null || {
        rm -rf "$V" /tmp/ch_src && cp -r "$T/compass_harness" /tmp/ch_src &&
            /opt/agentx-venv/bin/python -m venv --system-site-packages "$V" &&
            echo 'import site; site.addsitedir("/opt/agentx-venv/lib/python3.12/site-packages")' \
                > "$(echo "$V"/lib/python3*/site-packages)/zz_agentx.pth" &&
            "$V/bin/pip" install --no-deps --no-build-isolation /tmp/ch_src > "$S/simpy.log" 2>&1
    }
) 9> "$S/simpy.lock"
export HARNESS_PYTHON=$V/bin/python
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
