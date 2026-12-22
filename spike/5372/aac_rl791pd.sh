#!/bin/bash
# aac_rl791pd.sh TAG ARM: one of wuhuikx/LLM-Booster#791's DeepSeek-V4.1 1P1D/2P1D roofline runs (TAG cb_rl_<point>_scanon,
# or that with _r<N> for a repeat) rerun on an AAC node at ARM's tree (3d18e7b51 or fb7ec3a15), as aac_rl791.sh does
# Cell A's. Perry's Cell B sim script is out of reach, so the run is rebuilt from what it kept: deploy/run.json's
# deploy.sh command (its step roofline, host laws, store, Store entry, link, P and D arguments and router arguments),
# sim.log's client seed and warmup, and the client run's point (c<C>:<S>), under the variables Perry's Cell B kit
# exports (env_cellb.sh, its 2026-11-25 copy) and his November sim scripts set (COMPASS_IDLE_DP_GROUP_S, a canonical
# send order, DRY=1). The agentx client then runs as his client_seq.sh runs it, the deployment stopped after it.
# env: CPUS (required). In: as aac_rl791.sh, plus the router built at 3d18e7b51 ($R/build/atomesh_3d18e7b51) and the
# kit's link file. Out: $R/runs/ARM/TAG and TAG.logs on the node's NVMe.
set -u
TAG=${1:?tag} ARM=${2:?3d18e7b51 or fb7ec3a15}
D=/var/tmp/perzhang_rl791/dsv41
if [ "${3:-}" != inner ]; then
  CPUS=${CPUS:?OS CPUs}
  IN=$HOME/agent_team/5372/rl791_in R=/media/NVME/var/tmp/$USER/5372/rl791
  IMAGE=docker.io/rocm/atom-dev@sha256:dfab939840610124989d4864fbf7e3e0c5a786ab16c25acfa41c74e939d25d37
  OUT=$R/runs/$ARM
  [ -x "$R/build/atomesh_3d18e7b51" ] || { echo "rl791pd: no router $R/build/atomesh_3d18e7b51"; exit 2; }
  { [ -e "$OUT/$TAG" ] || [ -e "$OUT/$TAG.logs" ]; } && { echo "rl791pd: $ARM/$TAG exists"; exit 1; }
  mkdir -p "$OUT/$TAG.logs" "$R/stores/$ARM" "$R/back15"
  (cd "$R" && flock prep.lock bash -c "[ -d stores/$ARM/stores/v2gA_h0bsq_r3k ] ||
    tar -C stores/$ARM -xf $HOME/agent_team/5372/rl791_stores/rl791_stores.tar
    [ -d back15/perzhang_rl791 ] || tar -C back15 -xf $IN/colon_paths.tar")
  printf 'TAG=%s ARM=%s CPUS=%s HOST=%s\n' "$TAG" "$ARM" "$CPUS" "$(hostname -s)" > "$OUT/$TAG.logs/sim.env"
  taskset -cp "$CPUS" $$ > /dev/null
  exec podman run -d --rm --name "xingjche_5372_rl791_${ARM}_$TAG" --shm-size 64g --ulimit nofile=1048576:1048576 \
    -e PYTHONDONTWRITEBYTECODE=1 \
    -v "$IN/perzhang_rl791/dsv41/back15:$D/back15:ro" -v "$R/back15/perzhang_rl791/dsv41/back15:/colon:ro" \
    -v "$R/tree:$D/tree:ro" -v "$R/stores/$ARM/stores:$D/stores" -v "$OUT:$D/runs" \
    -v "$R/build/atomesh_3d18e7b51:/atomesh:ro" -v "$HOME/agent_team/5372/kit:/kit:ro" \
    -v "$(cd "$(dirname "$0")" && pwd):/spike:ro" -v "$HOME/models/DeepSeek-V4.1-Flash:/models/dsv41:ro" \
    -v "$HOME/agent_team/5372/in/share_nfs:/share_nfs:ro" \
    --entrypoint bash "$IMAGE" -c "nice -n 19 bash /spike/aac_rl791pd.sh $TAG $ARM inner > $D/runs/$TAG.logs/sim.out 2>&1"
fi
L=$D/runs/$TAG.logs SIMO=$D/runs/$TAG DEP=$D/runs/$TAG/deploy
log() { echo "$(date -u +%FT%TZ) rl791pd $ARM/$TAG: $*" | tee -a "$L/sim.log"; }
BASE=$(sed -E 's/_r[0-9]+$//' <<< "$TAG")
T=$D/tree/$ARM/ATOM
PT=$(basename "$(ls -d /colon/$BASE/c*:* | grep -v '\.client\.log$' | head -1)")   # c<C>:<S>
read -r SEED WARMUP < <(sed -n 's/.*client seed \([0-9]*\) warmup \([0-9]*\),.*/\1 \2/p' "$D/back15/$BASE/sim.log" | head -1)
mkdir -p "$SIMO"
cp "$D/back15/$BASE/mooncake_store_entry.json" "$SIMO/"
# deploy.sh's command as #791 ran it, its paths moved: this arm's tree, this run's out and Store entry, the kit's link.
mapfile -t CMD < <(python3 - "$D/back15/$BASE/deploy/run.json" "$T" "$DEP" "$SIMO/mooncake_store_entry.json" << 'EOF'
import json, sys
run, tree, dep, entry = json.load(open(sys.argv[1])), *sys.argv[2:]
cmd = run["command"]
old_tree = cmd[0].rsplit("/scripts/compass/", 1)[0]
out = []
for i, w in enumerate(cmd):
    if i == 0:
        w = w.replace(old_tree, tree)
    elif i == 1:
        w = dep
    elif cmd[i - 1] == "--mooncake-store":
        w = entry
    elif cmd[i - 1] == "--network":
        w = "/kit/" + w.rsplit("/", 1)[1]
    out.append(w)
print("\n".join(out))
EOF
)
# Perry's Cell B kit (env_cellb.sh) and his sim scripts' variables.
export AITER_LOG_LEVEL=WARNING ATOM_MONO_ENABLE=1
export ATOM_FRONTEND_PREFIX_HASH=1 ATOM_DP_SESSION_AFFINITY=0 ATOM_USE_CUSTOM_ALL_GATHER=0 ATOM_DSPARK_DISABLE_COMPILE=1 \
  ATOM_DISABLE_MMAP=true PYTHONUNBUFFERED=1 NCCL_DEBUG=WARN MC_LOG_LEVEL=INFO ATOM_DSV41_MOE_FP8_ACTIVATIONS=0 \
  MC_NUM_QP_PER_EP=1 HSA_ENABLE_IPC_MODE_LEGACY=1 MOONCAKE_DISABLE_HIP_DMABUF=1 ATOM_MOONCAKE_MATCHED_RAILS=auto \
  NCCL_IB_DISABLE=0 MC_GID_INDEX=1 MC_IB_TC=104 MC_DISABLE_HIP=1 NCCL_IB_GID_INDEX=1 NCCL_IB_TC=104 TRITON_CACHE_AUTOTUNING=1
export AIPERF_DATASET_WEKA_LIVE_ASSISTANT_RESPONSES=0 AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID=1 \
  AIPERF_DATASET_CONFIGURATION_TIMEOUT=1800 AIPERF_SERVICE_PROFILE_CONFIGURE_TIMEOUT=1800 \
  AIPERF_TIMING_CANCEL_DRAIN_TIMEOUT=300 AIPERF_HTTP_TCP_USER_TIMEOUT=900000 TOKENIZERS_PARALLELISM=false
export COMPASS_IDLE_DP_GROUP_S=0.0045 DRY=1 WAIT_S=900 ATOMESH=/atomesh MODEL=/models/dsv41 \
  TRACES=/share_nfs/models/datasets--semianalysisai--cc-traces-weka-062126/snapshots/23f152f6f0f9399a85901b89a6458def0ef16729/traces.jsonl \
  HARNESS_PYTHON=/share_nfs/xingjche/c512opt/clients/venv-sim/bin/python
unset COMPASS_HARNESS_SEND_ORDER_SEED
AIPERF_RECIPE_ARGS="--stats-interval 30 --failed-request-threshold 0.10 --num-dataset-entries 393 --slice-duration 1.0 --tokenizer-trust-remote-code"
ulimit -n 65536
log "tree $T ($(cat $T/.compass-commit 2> /dev/null || git -C $T rev-parse HEAD)), point $PT, client seed $SEED warmup $WARMUP, deploy.sh ${CMD[*]:1}, CPUs $(taskset -cp $$ | sed 's/.*: //')"
cd /
set -f
"${CMD[@]}" > "$L/deploy.log" 2>&1 &
DPID=$!
set +f
until [ -s "$DEP/server.json" ]; do
  kill -0 $DPID 2> /dev/null || { log "EXIT deploy left before it answered: $(tail -3 "$L/deploy.log" | tr '\n' ' ' | cut -c1-600)"; exit 1; }
  sleep 5
done
log "deployment up"
C=${PT%%:*}; C=${C#c}; S=${PT#*:}
mkdir -p "$SIMO/$PT" && cp "$DEP/server.json" "$SIMO/$PT/"
AIPERF_EXTRA_ARGS="$AIPERF_RECIPE_ARGS --random-seed $SEED" OMP_NUM_THREADS=4 \
  "$T/scripts/compass/client.sh" "$SIMO/$PT" --agentx --concurrency "$C" --duration "$S" --warmup-per-lane "$WARMUP" \
  > "$L/client.log" 2>&1
rc=$?
SPID=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["pid"])' "$DEP/server.json")
kill -TERM "$(awk '{print $4}' /proc/$SPID/stat)" 2> /dev/null
wait $DPID; drc=$?
log "EXIT client=$rc deploy=$drc: $(grep -h 'client_run: wrote' "$L/client.log" | tail -1)"
[ $rc = 0 ]
