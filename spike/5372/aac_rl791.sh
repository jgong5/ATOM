#!/bin/bash
# aac_rl791.sh TAG ARM: one of wuhuikx/LLM-Booster#791's DeepSeek-V4.1 Cell A roofline runs (TAG rl_<dpa4|depa2>_c<C>_roof_s0,
# or that with _r<N> for a repeat of it)
# rerun on an AAC node at ARM's tree: 3d18e7b51, #791's tree, or fb7ec3a15, that tree plus the data-parallel prefill fix
# (spike/5372/port_fix.py). #791's sim script is out of reach, so the run is rebuilt from what its run kept
# (back15|back23/TAG.env and TAG/run.json): `compass run` with the run's argv (its step roofline, host laws, device,
# store and ATOM arguments) under the .env's variables and the engine key's, then client.sh's agentx client at C for
# 1800 s, as the run's client_run.json states. Paths inside the container are #791's.
# env: CPUS (OS CPUs, required). In: ~/agent_team/5372/rl791_in (#791's inputs), the trees on the node's NVMe
# ($R/tree/ARM/ATOM). Out: $R/runs/ARM/TAG and TAG.logs on the node's NVMe.
set -u
TAG=${1:?tag} ARM=${2:?3d18e7b51 or fb7ec3a15}
D=/var/tmp/perzhang_rl791/dsv41
if [ "${3:-}" != inner ]; then
  CPUS=${CPUS:?OS CPUs}
  IN=$HOME/agent_team/5372/rl791_in R=/media/NVME/var/tmp/$USER/5372/rl791
  IMAGE=docker.io/rocm/atom-dev@sha256:dfab939840610124989d4864fbf7e3e0c5a786ab16c25acfa41c74e939d25d37
  OUT=$R/runs/$ARM
  [ -d "$R/tree/$ARM/ATOM" ] || { echo "rl791: no tree $R/tree/$ARM/ATOM"; exit 2; }
  { [ -e "$OUT/$TAG" ] || [ -e "$OUT/$TAG.logs" ]; } && { echo "rl791: $ARM/$TAG exists"; exit 1; }
  mkdir -p "$OUT/$TAG.logs" "$R/stores/$ARM"
  # Each arm its own copy of the stores (a run may add JIT entries to its store), unpacked once under a lock.
  (cd "$R" && flock prep.lock bash -c "[ -d stores/$ARM/stores/hcT6PF_hkbc ] ||
    tar -C stores/$ARM -xf $HOME/agent_team/5372/rl791_stores/rl791_stores.tar")
  printf 'TAG=%s ARM=%s CPUS=%s HOST=%s\n' "$TAG" "$ARM" "$CPUS" "$(hostname -s)" > "$OUT/$TAG.logs/sim.env"
  taskset -cp "$CPUS" $$ > /dev/null
  exec podman run -d --rm --name "xingjche_5372_rl791_${ARM}_$TAG" --shm-size 64g --ulimit nofile=1048576:1048576 \
    -e PYTHONDONTWRITEBYTECODE=1 \
    -v "$IN/perzhang_rl791/dsv41/back15:$D/back15:ro" -v "$IN/perzhang_rl791/dsv41/back23:$D/back23:ro" \
    -v "$IN/perzhang_rl791/dsv41/runs:$D/runs791:ro" \
    -v "$R/tree:$D/tree:ro" -v "$R/stores/$ARM/stores:$D/stores" -v "$OUT:$D/runs" \
    -v "$(cd "$(dirname "$0")" && pwd):/spike:ro" -v "$HOME/models/DeepSeek-V4.1-Flash:/models/dsv41:ro" \
    -v "$HOME/agent_team/5372/in/share_nfs:/share_nfs:ro" \
    --entrypoint bash "$IMAGE" -c "nice -n 19 bash /spike/aac_rl791.sh $TAG $ARM inner > $D/runs/$TAG.logs/sim.out 2>&1"
fi
L=$D/runs/$TAG.logs
log() { echo "$(date -u +%FT%TZ) rl791 $ARM/$TAG: $*" | tee -a "$L/sim.log"; }
BASE=$(sed -E 's/_r[0-9]+$//' <<< "$TAG")   # the #791 run TAG repeats
# The run as #791 kept it: back23 or back15, else runs (DEPA2 c1, whose two runs left one directory).
for B in $D/back23 $D/back15 $D/runs791; do [ -f "$B/$BASE/run.json" ] && break; done
T=$D/tree/$ARM/ATOM C=$(sed -n 's/.* c=\([0-9]*\) .*/\1/p' "$B/$BASE.env")
# The .env's variables: the words after the price flags that set one.
ENVW=$(tr ' ' '\n' < "$B/$BASE.env" | grep -E '^[A-Z][A-Z0-9_]*=' | grep -v -E '^T=' | tr '\n' ' ')
# The run's argv: compass run's own flags (less --out) and, after --, ATOM's.
mapfile -t ARGV < <(python3 -c 'import json, sys; print("\n".join(json.load(open(sys.argv[1]))["argv"][2:]))' "$B/$BASE/run.json")
FLAGS=() ATOM=() seen=0 skip=0
for w in "${ARGV[@]}"; do
  if ((seen)); then ATOM+=("$w"); continue; fi
  if ((skip)); then skip=0; continue; fi
  case "$w" in --) seen=1 ;; --out) skip=1 ;; *) FLAGS+=("$w") ;; esac
done
export AITER_LOG_LEVEL=WARNING ATOM_MONO_ENABLE=1 $ENVW
# The client environment Perry's sim scripts source (his Cell A/B env.sh): its Dynamo session header is in the
# runs' workload.json.
export AIPERF_DATASET_WEKA_LIVE_ASSISTANT_RESPONSES=0 AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID=1 \
  AIPERF_DATASET_CONFIGURATION_TIMEOUT=1800 AIPERF_SERVICE_PROFILE_CONFIGURE_TIMEOUT=1800 \
  AIPERF_TIMING_CANCEL_DRAIN_TIMEOUT=300 AIPERF_HTTP_TCP_USER_TIMEOUT=900000 TOKENIZERS_PARALLELISM=false
SIMO=$D/runs/$TAG
log "tree $T ($(cat $T/.compass-commit 2> /dev/null || git -C $T rev-parse HEAD)), c=$C, env [$ENVW], compass run ${FLAGS[*]}, CPUs $(taskset -cp $$ | sed 's/.*: //')"
cd /
$T/scripts/compass/compass run "${FLAGS[@]}" --out "$SIMO" -- "${ATOM[@]}" > "$L/server.log" 2>&1 &
SPID=$!
until [ -s "$SIMO/server.json" ]; do
  kill -0 $SPID 2> /dev/null || { log "EXIT server left before it answered: $(tail -3 "$L/server.log" | tr '\n' ' ' | cut -c1-600)"; exit 1; }
  sleep 10
done
log "server up"
MODEL=/models/dsv41 OMP_NUM_THREADS=4 \
  TRACES=/share_nfs/models/datasets--semianalysisai--cc-traces-weka-062126/snapshots/23f152f6f0f9399a85901b89a6458def0ef16729/traces.jsonl \
  HARNESS_PYTHON=/share_nfs/xingjche/c512opt/clients/venv-sim/bin/python \
  $T/scripts/compass/client.sh "$SIMO" --agentx --concurrency "$C" --duration 1800 --stop > "$L/client.log" 2>&1
rc=$?
wait $SPID; src=$?
log "EXIT client=$rc server=$src: $(grep -h 'client_run: wrote' "$L/client.log" | tail -1)"
[ $rc = 0 ] && [ $src = 0 ]
