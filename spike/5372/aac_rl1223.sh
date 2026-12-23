#!/bin/bash
# aac_rl1223.sh RUN ARM: one of the seven DeepSeek-V4.1 P/D points at the step roofline on #4925's 2026-12-23
# configuration, rebuilt from Perry's run RUN of it (x1eg_<point>_<seed>: the 12-23 Cell B table's; cb_x2eg_c600_2p2d_s<n>:
# its 2P2D row's), at ARM's tree: c2old (his dd787ee24 = IRSW4 7df2238af plus the three corrections and the Store
# placement seed, plus #791's four roofline commits) or c2new (that plus the ported data-parallel prefill fix), both in
# spike #5372's c2p2d_arms.bundle. From RUN: its deploy.sh command with the step laws replaced by --step-roofline (host
# laws kept), its Store entry, its client (client_seq.sh at its seed and warmup), and its COMPASS_* environment (RUN's
# env.txt where given, else its sim.log's env list), under the Cell B kit's env_cellb.sh and sim_cellb.sh's run
# variables. The store is the IRSW4 package's v2gA_h0bsq_r3kpsC (the host-law and memory-reading keys of r3kpsCE).
# env: CPUS. In: ~/agent_team/5372/c2/c2_inputs.tar. Out: $R/runs_c2/ARM/RUN on the node's NVMe.
set -u
TAG=${1:?run} ARM=${2:?c2old or c2new}
D=/var/tmp/perzhang_rl791/dsv41 KIT=/home/perzhang@amd.com/agent_scratch/cellb S752=/home/perzhang@amd.com/agent_scratch/752
if [ "${3:-}" != inner ]; then
  CPUS=${CPUS:?OS CPUs}
  H=$HOME/agent_team/5372 R=/media/NVME/var/tmp/$USER/5372/rl791
  IMAGE=docker.io/rocm/atom-dev@sha256:dfab939840610124989d4864fbf7e3e0c5a786ab16c25acfa41c74e939d25d37
  OUT=$R/runs_c2/$ARM
  { [ -e "$OUT/$TAG" ] || [ -e "$OUT/$TAG.logs" ]; } && { echo "rl1223: $ARM/$TAG exists"; exit 1; }
  mkdir -p "$OUT/$TAG.logs" "$R/perry"
  # The node's copies, made once under a lock: both arms' git checkouts (the router check diffs atom/mesh against the
  # router's commit, the old arm's), the router, the store, Perry's client venv and this run's inputs.
  mkdir -p "$R/c2/tree" "$R/c2/store"
  (cd "$R" && flock prep.lock bash -c "[ -d perry/venv-sim ] || tar -C perry -xf $H/perry_venv/venv-sim.tar
    [ -d c2/tree/c2old/ATOM ] || git clone -q -b master $H/c2/c2p2d_arms.bundle c2/tree/c2old/ATOM
    [ -d c2/tree/c2new/ATOM ] || git clone -q -b fix $H/c2/c2p2d_arms.bundle c2/tree/c2new/ATOM
    [ -x c2/atomesh_c2old ] || cp $H/rl791_router/atomesh_c2old c2/atomesh_c2old
    [ -d c2/store/v2gA_h0bsq_r3kpsC ] || tar -C c2/store -xf $H/c2/r3kpsC_store.tar
    [ c2/inputs/stamp -nt $H/c2/c2_inputs.tar ] || { mkdir -p c2/inputs && tar -C c2/inputs -xf $H/c2/c2_inputs.tar && touch c2/inputs/stamp; }")
  [ -s "$R/c2/inputs/752/c2x_1222/first/first_calls_v1.json" ] || { echo "rl1223: no first_calls_v1.json"; exit 2; }
  printf 'RUN=%s ARM=%s CPUS=%s HOST=%s\n' "$TAG" "$ARM" "$CPUS" "$(hostname -s)" > "$OUT/$TAG.logs/sim.env"
  taskset -cp "$CPUS" $$ > /dev/null
  exec podman run -d --rm --name "xingjche_5372_rl791_${ARM}_$TAG" --shm-size 64g --ulimit nofile=1048576:1048576 \
    -v "$R/c2/tree:$D/c2tree:ro" -v "$R/c2/store:$D/c2store" -v "$OUT:$D/runs" \
    -v "$R/c2/atomesh_c2old:/atomesh:ro" -v "$H/perry_kit:$KIT:ro" -v "$R/c2/inputs/752:$S752:ro" \
    -v "$R/c2/inputs/runs:/c2in:ro" -v "$R/perry/venv-sim:/var/tmp/perzhang_compass/venv-sim:ro" \
    -v "$H/in/share_nfs/models/datasets--semianalysisai--cc-traces-weka-062126/snapshots/23f152f6f0f9399a85901b89a6458def0ef16729/traces.jsonl:/cc/traces.jsonl:ro" \
    -v "$(cd "$(dirname "$0")" && pwd):/spike:ro" -v "$HOME/models/DeepSeek-V4.1-Flash:/models/dsv41:ro" \
    --entrypoint bash "$IMAGE" -c "bash /spike/aac_rl1223.sh $TAG $ARM inner > $D/runs/$TAG.logs/sim.out 2>&1"
fi
B=/c2in/$TAG L=$D/runs/$TAG.logs O=$D/runs/$TAG DEP=$D/runs/$TAG/deploy
export T=$D/c2tree/$ARM/ATOM ATOMESH=/atomesh
source $KIT/env_cellb.sh > /dev/null
log() { echo "$(date -u +%FT%TZ) rl1223 $ARM/$TAG: $*" | tee -a "$L/sim.log"; }
mkdir -p "$O" && cp "$B/mooncake_store_entry.json" "$O/"
# Perry's deploy.sh command for this seed: this arm's tree and out, the step roofline for his two step laws, the
# package's store, this run's Store entry; every other word his.
mapfile -t CMD < <(python3 - "$B/deploy/run.json" "$T" "$DEP" "$O/mooncake_store_entry.json" "$D/c2store/v2gA_h0bsq_r3kpsC" << 'EOF'
import json, sys
cmd, tree, dep, entry, store = json.load(open(sys.argv[1]))["command"], *sys.argv[2:]
out, i = [tree + "/scripts/compass/deploy.sh", dep], 2
while i < len(cmd):
    w = cmd[i]
    if w == "--step-linear":
        if "--step-roofline" not in out:
            out.append("--step-roofline")
        i += 2
        continue
    out.append(w)
    if w in ("--store", "--mooncake-store"):
        out.append(store if w == "--store" else entry)
        i += 1
    i += 1
print("\n".join(out))
EOF
)
# His run's COMPASS_* variables (sim.log), and sim_cellb.sh's run variables.
ENVW=$( { cat "$B/env.txt" 2> /dev/null || sed -n '1s/.*, env: //p' "$B/sim.log"; } | tr '\n' ' ')
export $ENVW
export AIPERF_HTTP_TCP_USER_TIMEOUT=900000 HARNESS_PYTHON=$SIM_PY DRY=1 WAIT_S=900 PYTHONDONTWRITEBYTECODE=1 \
  OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
unset P_EXTRA_ENV
ulimit -n 65536
read -r CSEED WARMUP < <(sed -n '1s/.*client seed \([0-9]*\) warmup \([0-9]*\),.*/\1 \2/p' "$B/sim.log")
PT=$(basename "$(ls -d $B/c*:* | grep -v '\.client\.log$' | head -1)")
log "tree $(git -C $T rev-parse --short=9 HEAD) ($ARM), point $PT, client seed $CSEED warmup $WARMUP, env [$ENVW], deploy.sh ${CMD[*]:1}"
cd /
set -f
chrt -i 0 nice -n 19 "${CMD[@]}" > "$L/deploy.log" 2>&1 &
DPID=$!
set +f
t0=$SECONDS
until [ -s "$DEP/server.json" ]; do
  kill -0 $DPID 2> /dev/null || { log "EXIT deploy left before it answered: $(tail -3 "$L/deploy.log" | tr '\n' ' ' | cut -c1-600)"; exit 1; }
  sleep 5
done
log "deployment up after $((SECONDS - t0)) s"
export WARMUP
SEED_K=$((CSEED - 101)) chrt -i 0 nice -n 19 bash "$KIT/client_seq.sh" "$DEP" "$O" "$PT" > "$L/client_seq.log" 2>&1
rc=$?
SPID=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["pid"])' "$DEP/server.json")
PP=$(awk '{print $4}' /proc/$SPID/stat 2> /dev/null)
if [ -n "$PP" ] && [ "$PP" -gt 1 ]; then kill -TERM "$PP" 2> /dev/null; else kill -TERM "$SPID" 2> /dev/null; fi
wait $DPID; drc=$?
log "EXIT client=$rc deploy=$drc after $((SECONDS - t0)) s: $(grep -h 'client=' "$L/client_seq.log" | tail -1)"
