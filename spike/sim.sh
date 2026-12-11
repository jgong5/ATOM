#!/bin/bash
# spike/sim.sh NAME CELL_RUN [TREE]: the simulated run of cell P's graded real run CELL_RUN (p_c32, p_c128,
# p_c256_r2), as m3cells/drafts/sim_one.sh makes it (same laws, switches, Store entry, network file, topology,
# server and client commands), with spike/hook on PYTHONPATH stamping the decode side's admission path
# (SPIKE4699_LOG; copied to TREE's root, which compass puts on every process's PYTHONPATH, outside the package
# atom_digest reads). TREE (default /var/tmp/xingjche_4699/ATOM_base, c9143cc04bdc) is the checkout simulated.
# In a container on g08 (CPUs of its own), from /, under nice 19. Out: /var/tmp/xingjche_4699/sims/NAME;
# small files to /share_nfs/xingjche/agent_team/4699/sims/NAME.
set -u
NAME=${1:?name} CR=${2:?cell run} T=${3:-/var/tmp/xingjche_4699/ATOM_base}
HOOK=$(cd "$(dirname "$0")/hook" && pwd)
M=/share_nfs/xingjche/agent_team/m3cells L=/var/tmp/xingjche_m3cells
RUN=$M/runs/p/$CR REAL=$RUN/real OUT=/var/tmp/xingjche_4699/sims/$NAME RES=/share_nfs/xingjche/agent_team/4699/sims/$NAME
R=/var/tmp/xingjche_4571/store/R LINK=$M/sims/inputs/link.json ENTRY0=$M/sims/inputs/mooncake_store_entry.json
TOPO=$M/sims/inputs/dsv41_cal_layoutA.json
mkdir -p $(dirname $OUT) $RES; [ -e $OUT ] || [ -e $OUT.spike_log ] && { echo "EXIT refused: $OUT exists"; exit 1; }
mkdir -p $OUT.spike_log
log() { echo "$(date -u +%FT%TZ) $NAME: $*" | tee -a $RES/sim.log; }
cp $HOOK/sitecustomize.py $T/sitecustomize.py
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$T SPIKE4699_LOG=$OUT.spike_log
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0='*'
export ATOMESH=$L/mesh-target/release/atomesh HARNESS_PYTHON=$L/venv-sim/bin/python WAIT_S=7200 PREFIX_S=300
while IFS= read -r kv; do export "$kv"; done < <(grep -E '^(PREFILL_ENV|DECODE_ENV|MODEL|TRACES|AIPERF_[A-Z_]+|TOKENIZERS_PARALLELISM|ATOM_(MONO_ENABLE|FRONTEND_PREFIX_HASH|DP_SESSION_AFFINITY|USE_CUSTOM_ALL_GATHER|DSPARK_DISABLE_COMPILE|DISABLE_MMAP|DSV41_MOE_FP8_ACTIVATIONS)|AITER_LOG_LEVEL)=' $RUN/logs/env.txt)
export COMPASS_HOST_QUEUE=1 COMPASS_DP_DUMMY_NO_DRAFT=1 COMPASS_TOKENIZER_GIL=1 COMPASS_DP_WAKE_ASYM=1 \
  COMPASS_HTTP_INTAKE_UVLOOP=1 COMPASS_ROUTER_POOL=1 COMPASS_ROUTER_SEED_FROM_ORDER=1 COMPASS_NIC_MODEL=1 \
  COMPASS_STORE_OWNER_MODEL=1 COMPASS_INTAKE_HULL_EXTRAP=1.10 COMPASS_HTTP_INTAKE_ORDER=send COMPASS_RELAY_LATENCY=fixed \
  COMPASS_COPY_CONTENTION=load COMPASS_LP_PLACE=2 COMPASS_HTTP_ADMIT=dsv41_cal2 COMPASS_HARNESS_AIPERF_START=dsv41_cal2 \
  COMPASS_P_WAKE=dsv41_cal1 COMPASS_TOPOLOGY=$TOPO
unset COMPASS_HARNESS_SEND_ORDER_SEED
CAP=$(cat $RUN/logs/store_cap_mounted.txt) ENTRY=$RES/store_entry.json
python3 -I -c 'import json, sys
e = json.load(open(sys.argv[1])); cap = int(sys.argv[2])
e["capacity_bytes"] = cap; e["capacity_by_client_run"] = [cap]
json.dump(e, open(sys.argv[3], "w"))' $ENTRY0 "$CAP" $ENTRY
eval "REC=($(cat $RUN/logs/deploy_cmd.txt))"
SERVER=("$T/scripts/compass/deploy.sh" "$OUT" run --kv-over-network --device mi355x --ptl disabled
  --step-linear bdac7a7b2224 --step-linear 625d28a96c4d --host-laws 4f21f709f5f7 --host-laws edd307f548bb
  --mooncake-store "$ENTRY" --network "$LINK")
i=3 router=0
while [ $i -lt ${#REC[@]} ]; do
  w=${REC[$i]}
  if ((router)); then
    case $w in
      --request-timeout-secs|--prepare-queue-timeout-ms|--prepare-timeout-ms) i=$((i + 1)) ;;
      *) SERVER+=("$w") ;;
    esac
  else
    case $w in
      --kv-over-network) ;;
      --store) SERVER+=(--store "$R"); i=$((i + 1)) ;;
      --gpu|--on|--host) i=$((i + 1)) ;;
      --router) router=1; SERVER+=("$w") ;;
      *) SERVER+=("$w") ;;
    esac
  fi
  i=$((i + 1))
done
SERVER+=(--disable-health-check --disable-retries)
eval "CREC=($(cat $RUN/logs/client_cmd.txt))"
CLIENT=(); for w in "${CREC[@]}"; do case $w in
  HARNESS_PYTHON=*) CLIENT+=("HARNESS_PYTHON=$HARNESS_PYTHON") ;;
  "$REAL") CLIENT+=("$OUT") ;;
  */scripts/compass/client.sh) CLIENT+=("$T/scripts/compass/client.sh") ;;
  *) CLIENT+=("$w") ;; esac; done
printf '%q ' "${SERVER[@]}" > $RES/server_cmd.txt; printf '%q ' "${CLIENT[@]}" > $RES/client_cmd.txt
env | grep -E '^(COMPASS_|ATOM|AITER_|PYTHON|HARNESS_|MODEL|TRACES|AIPERF_|PREFILL_ENV|DECODE_ENV|OMP_|TOKENIZERS|SPIKE)' | sort > $RES/env.txt
ulimit -n 1048576 2>/dev/null || ulimit -n 65536
log "SEED=${SEED:-unset} tree $T ($(git -C $T rev-parse --short=12 HEAD), $(git -C $T status --porcelain --untracked-files=no | wc -l) changed), real $CR, CPUs $(taskset -cp $$ | sed 's/.*: //')"
git -C $T diff > $RES/tree.diff
cd /
"${SERVER[@]}" > $RES/deploy.log 2>&1 &
DPID=$!
until [ -s $OUT/server.json ]; do
  kill -0 $DPID 2>/dev/null || { log "EXIT deploy left before it answered: $(tail -3 $RES/deploy.log | tr '\n' ' ' | cut -c1-800)"; exit 1; }
  sleep 10
done
log "deployment up"
"${CLIENT[@]}" > $RES/client.log 2>&1
crc=$?
log "client rc=$crc"
wait $DPID; drc=$?
log "deploy rc=$drc"
python3 $T/scripts/compass/one_real.py $REAL $OUT > $RES/one_real.txt 2>&1; log "one_real rc=$?"
cp $OUT/request_split.json $RES/ 2>/dev/null
grep "PrefillDelayer stats" $OUT/decode/server.log | tail -1 > $RES/delayer_stats.txt
du -sh $OUT | tee -a $RES/sim.log
log "EXIT client=$crc deploy=$drc"
