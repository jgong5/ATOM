#!/bin/bash
# cell.sh TAG: one DeepSeek-V4.1-Flash k768_3P2D cell at this tree, in #5809's container. It is the b5/dsv41speed
# timing cell (/share_nfs/xingjche/x8p16d/b5/dsv41speed/bin/simD.sh as cellG8.sh ran it: 3P DEP2, 2D DEP8, c768, the
# Store entry at 2048 GiB, the record's client for DUR s, the six speed flags) on the recipe the owner set on
# 2026-12-25, which departs from simD.sh in four places:
#   - the laws LAWSF names (STEP_P HOST_P STEP_D HOST_D in the store LAWS): the refit, re-keyed to this tree;
#   - decode at one API server (simD.sh ran API_N=4): a stated departure, the tip does not model more;
#   - ATOM_TOKEN_GRAPH_SIZES=256,512,1024,2048,3072 on the prefill side, the buckets its records ran;
#   - no COMPASS_IDLE_DP_GROUP_S (nothing reads it now: the step law prices the idle group's dummy step).
# More follow the tip: the client's Python HARNESS_PY holds the aiperf the tip's compass_harness pins (0.16.0,
# the old cell's venv-sim held 0.12.0), deploy.sh sizes the router's prepare queue itself, client.sh --agentx sends
# X-Session-Affinity in place of X-Session-ID (#5803), and the router binds its listener with a backlog of 65535 (#6133).
# Env: TREE MESH LAWSF SOUT TOKEN_IDS HARNESS_PY, and DUR (900) NICE (0) CHECK_ONLY STACK.
set -u
TAG=${1:?tag}; NP=3 P_TP=2 ND=2 D_TP=8 C=768 STORE_GIB=2048 DUR=${DUR:-900} NICE=${NICE:-0}
SOUT=${SOUT:?}; L=$SOUT/$TAG.logs SIMO=$SOUT/$TAG; : "${HARNESS_PY:?}"
export ATOM_COMPASS_TOKEN_IDS="${TOKEN_IDS:-}"
[ -e "$SIMO" ] && { echo "cell: $TAG exists"; exit 1; }
mkdir -p "$L"
printf 'NP=%s P_TP=%s ND=%s D_TP=%s C=%s DUR=%s TREE=%s MESH=%s LAWSF=%s CPUS=%s SITE=%s CHECK_ONLY=%s NICE=%s TOKEN_IDS=%s STORE_GIB=%s\n' \
  $NP $P_TP $ND $D_TP $C $DUR "${TREE:?}" "${MESH:?}" "${LAWSF:?}" "$(taskset -cp $$ | sed 's/.*: //')" "$(hostname)" \
  "${CHECK_ONLY:-0}" $NICE "${TOKEN_IDS:-}" $STORE_GIB > "$L/sim.env"
source /share_nfs/xingjche/c512opt/envL.sh
T=$TREE ATOMESH=$MESH FP=$DATA/fitsL/recP2D8b_c768
eval "$(source $FP/laws_calD.env; echo ENTRY=$ENTRY LINK=$LINK)"
source "$LAWSF"
log() { echo "$(date -u +%FT%TZ) cell $TAG: $*" | tee -a "$L/sim.log"; }
CAP=$(( (STORE_GIB << 30) >> 21 << 21 ))
python3 - "$ENTRY" "$L/mooncake_store_entry.json" "$CAP" <<'PY'
import json, sys
e = json.load(open(sys.argv[1])); cap = int(sys.argv[3])
e["capacity_bytes"] = cap; e.pop("clear_between_client_runs", None); e.pop("capacity_by_client_run", None)
json.dump(e, open(sys.argv[2], "w"), indent=1)
PY
KP=$(cat "$FP/keyed-prefill.env") KD=$(cat "$FP/keyed-decode.env")
[ "$KP" = "$KD" ] || { echo "the sides key different variables: $KP / $KD"; exit 1; }
for kv in $KP; do export "$kv"; done
export PREFILL_ENV=$(echo $COMMON $KP ATOM_TOKEN_GRAPH_SIZES=256,512,1024,2048,3072) DECODE_ENV=$(echo $COMMON $D_ONLY $KD)
export WAIT_S=3600 ATOMESH TRACES
addr() { python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' $FP/store_addr.json $1; }
SM=$(addr master) SMETA=$(addr metadata) OWN=$(addr owner); SHOST=${SM%%:*}
p_env() {  # one P instance's Store requester settings and P-only variables, as the record's (stated, not priced)
  local x
  x=$(printf '{"mooncake_store.local_hostname":"%s","mooncake_store.protocol":"rdma","mooncake_store.master":"%s","mooncake_store.metadata":"%s","mooncake_store.owner_rdma_devices":"%s"}' "$SHOST" "$SM" "$SMETA" "$OWN")
  echo --env ATOM_KV_OFFLOAD=mooncake_store --env "ATOM_KV_OFFLOAD_EXTRA_CONFIG=$x" $(for v in $(p_only $P_TP); do echo --env $v; done)
}
STACK=${STACK:-"rocm 7.2.4 / aiter 977531f13 / rccl 2.27.7 / torch 2.10.0+rocm7.2.4.git3d3aa833"}
LAWF=(--step-linear "$STEP_P" --step-linear "$STEP_D" --host-laws "$HOST_P" --host-laws "$HOST_D"
  $P_DEV --store "$LAWS" --mooncake-store "$L/mooncake_store_entry.json" --stack "$STACK")
R_ARGS=() drop=0
for w in $ROUTER_ARGS; do  # the recipe's router args less the bounds and queue deploy.sh sets for a simulated router
  if ((drop)); then drop=0; continue; fi
  case "$w" in
    --request-timeout-secs | --prepare-queue-timeout-ms | --prepare-timeout-ms | --prepare-queue-capacity) drop=1 ;;
    --disable-circuit-breaker) ;;
    *) R_ARGS+=("$w") ;;
  esac
done
R_ARGS+=(--disable-health-check --disable-circuit-breaker --disable-retries)
SPEED=(--wide-local-grants --ids-by-ref --select-serve --rare-full-gc --decode-lead --stream-bypass)
log "${NP}P(DEP$P_TP)${ND}D(DEP$D_TP x1 API server) c=$C ${DUR}s: tree $T ($(cat $T/.compass-commit 2>/dev/null || git -C $T rev-parse --short=10 HEAD)), router $ATOMESH, laws $STEP_P $HOST_P $STEP_D $HOST_D in $LAWS, entry at $CAP B, link $LINK, keyed [$KP], speed ${SPEED[*]}, CPUs $(taskset -cp $$ | sed 's/.*: //'), nice $NICE, token ids [${ATOM_COMPASS_TOKEN_IDS}]"
cd /
set -f
check() {  # SIDE ENVWORDS, then --env words, --, its ATOM arguments: compass run --check under the side's environment
  local side=$1 base=$2 kv=(); shift 2
  while [ "$1" != -- ]; do [ "$1" = --env ] || kv+=("$1"); shift; done; shift
  env $base "${kv[@]}" nice -n $NICE $T/scripts/compass/compass run "${LAWF[@]}" --network "$LINK" --check "$side" -- "$@" > "$L/check-$side.log" 2>&1
}
check prefill "$PREFILL_ENV" $(p_env) -- $(args P $P_TP); pc=$?
check decode "$DECODE_ENV" -- $(args D $D_TP); dc=$?
log "check: prefill rc=$pc, decode rc=$dc"
if [ $pc != 0 ] || [ $dc != 0 ]; then
  log "EXIT CHECK FAILED: prefill: $(tail -4 "$L/check-prefill.log" | tr '\n' ' ' | cut -c1-800) decode: $(tail -4 "$L/check-decode.log" | tr '\n' ' ' | cut -c1-800)"
  exit 3
fi
[ "${CHECK_ONLY:-0}" = 1 ] && { log "EXIT check only"; exit 0; }
inst=()
for ((k = 0; k < NP; k++)); do inst+=(--prefill $(p_env) -- $(args P $P_TP)); done
for ((k = 0; k < ND; k++)); do inst+=(--decode -- $(args D $D_TP)); done
nice -n $NICE $T/scripts/compass/deploy.sh "$SIMO" run --kv-over-network --network "$LINK" "${LAWF[@]}" "${SPEED[@]}" \
  "${inst[@]}" --router -- "${R_ARGS[@]}" > "$L/deploy.log" 2>&1 &
DPID=$!
set +f
until [ -s "$SIMO/server.json" ]; do
  kill -0 $DPID 2>/dev/null || { log "EXIT deploy left before it answered: $(tail -3 "$L/deploy.log" | tr '\n' ' ' | cut -c1-600)"; exit 1; }
  sleep 10
done
log "deployment up"
AIPERF_EXTRA_ARGS="$AIPERF_RECIPE_ARGS" OMP_NUM_THREADS=4 HARNESS_PYTHON="$HARNESS_PY" \
  nice -n $NICE $T/scripts/compass/client.sh "$SIMO" --agentx --concurrency "$C" --duration "$DUR" --stop > "$L/client.log" 2>&1
rc=$?
log "client rc=$rc: $(grep -h 'client_run: wrote' "$L/client.log" | tail -1)"
wait $DPID; drc=$?
log "EXIT client=$rc deploy=$drc"
[ $rc = 0 ] && [ $drc = 0 ]
