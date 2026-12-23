# _pd_m3.sh: serve/client for the DSv4.1-Flash P/D cells priced by store R (IRSW4): #4315's P and X, and Perry's cell B
# (DSv4.1_1P1D, DSv4.1_2P1D), sourced by spike/cells/<CELL>.sh after it sets
#   RUN   the graded record's logs as IN/m3 holds them (IN/b: spike/cellb_in.py's): env.txt, deploy_cmd.txt,
#         client_cmd.txt, store_cap_mounted.txt
#   TOPO  the cell's topology file
#   LINK, ENTRY0  the network file and the Store entry, when not #4315's (IN/m3/link.json, IN/m3/mooncake_store_entry.json)
# A timing follows one run of the same cell and POINT over its token-ids store (ATOM_COMPASS_TOKEN_IDS, default beside
# TRACES), which that run warms: a fresh store's first run encodes its texts cold.
# The graded runs' recipe (#4315's sim_p.sh / sim_x.sh) at this tree: store R re-keyed to its ATOM digest (IN/laws/R.env
# from spike/laws.sh), the same switches, network file, Store entry at the record's capacity, router and client. Two
# departures: the record's NIC names (NCCL_SOCKET_IFNAME, GLOO_SOCKET_IFNAME, a node setting) leave each side's
# variables; ATOM_PD_EARLY_HANDOFF=0, ATOM's P/D early handoff off as the records' ATOM (4061b6fee7) ran: this tree's
# ATOM turns it on by default (#3976), and deploy.sh refuses the graded runs' NIC and Store owner models beside it.
. "$IN/laws/R.env"
export MODEL=$IN/models/dsv41 TRACES=$IN/traces/cc.jsonl HARNESS_PYTHON=$IN/venv-sim/bin/python WAIT_S=7200 PREFIX_S=300
while IFS= read -r kv; do export "$kv"; done < <(grep -E '^(PREFILL_ENV|DECODE_ENV|AIPERF_[A-Z_]+|TOKENIZERS_PARALLELISM|ATOM_(MONO_ENABLE|FRONTEND_PREFIX_HASH|DP_SESSION_AFFINITY|USE_CUSTOM_ALL_GATHER|DSPARK_DISABLE_COMPILE|DISABLE_MMAP|DSV41_MOE_FP8_ACTIVATIONS)|AITER_LOG_LEVEL)=' "$RUN/env.txt")
nonic() { local w o=(); for w in $1; do [[ $w == NCCL_SOCKET_IFNAME=* || $w == GLOO_SOCKET_IFNAME=* ]] || o+=("$w"); done; echo "${o[*]}"; }
export PREFILL_ENV=$(nonic "${PREFILL_ENV-}") DECODE_ENV=$(nonic "${DECODE_ENV-}") ATOM_PD_EARLY_HANDOFF=0
export COMPASS_HOST_QUEUE=1 COMPASS_DP_DUMMY_NO_DRAFT=1 COMPASS_TOKENIZER_GIL=1 COMPASS_DP_WAKE_ASYM=1 \
  COMPASS_HTTP_INTAKE_UVLOOP=1 COMPASS_ROUTER_POOL=1 COMPASS_ROUTER_SEED_FROM_ORDER=1 COMPASS_NIC_MODEL=1 \
  COMPASS_STORE_OWNER_MODEL=1 COMPASS_INTAKE_HULL_EXTRAP=1.10 COMPASS_HTTP_INTAKE_ORDER=send COMPASS_RELAY_LATENCY=fixed \
  COMPASS_COPY_CONTENTION=load COMPASS_LP_PLACE=2 COMPASS_HTTP_ADMIT=dsv41_cal2 COMPASS_HARNESS_AIPERF_START=dsv41_cal2 \
  COMPASS_P_WAKE=dsv41_cal1 COMPASS_TOPOLOGY=$TOPO
# By the Ruling on jgong5/ATOM#5257 (a), what changes only the sim's wall, no simulated record: the trace set's token-ids
# store (ATOM_COMPASS_TOKEN_IDS, default beside TRACES), from which a run reads back the ids an earlier run over the
# same traces wrote, each tokenizer's apart (compass/engines/atom/run/token_ids.py); a generation-0 threshold of 10,000
# in every simulated process (atom/utils/gc_utils.py), which every instance takes from deploy.sh's environment; and
# serve's --rare-full-gc (#5260).
export ATOM_COMPASS_TOKEN_IDS=${ATOM_COMPASS_TOKEN_IDS:-${TRACES%.jsonl}.token_ids} ATOM_GC_THRESHOLD=10000,10,1000000
unset COMPASS_HARNESS_SEND_ORDER_SEED
eval "REC=($(cat "$RUN/deploy_cmd.txt"))"
eval "CREC=($(cat "$RUN/client_cmd.txt"))"
serve() {  # OUT: deploy.sh run of the record's deployment, its record-only words dropped, priced by store R
  local out=$1 i=3 router=0 w entry=$1.store_entry.json
  python3 -I -c 'import json, sys
e = json.load(open(sys.argv[1])); cap = int(open(sys.argv[2]).read())
e["capacity_bytes"] = cap
if "capacity_by_client_run" in e: e["capacity_by_client_run"] = [cap]
json.dump(e, open(sys.argv[3], "w"))' "${ENTRY0:-$IN/m3/mooncake_store_entry.json}" "$RUN/store_cap_mounted.txt" "$entry"
  local s=("$T/scripts/compass/deploy.sh" "$out" run --rare-full-gc --kv-over-network --device mi355x --ptl disabled
    --step-linear "$STEP_P" --step-linear "$STEP_D" --host-laws "$HOST_P" --host-laws "$HOST_D"
    --mooncake-store "$entry" --network "${LINK:-$IN/m3/link.json}")
  while [ $i -lt ${#REC[@]} ]; do
    w=${REC[$i]}; [ "$w" = /models/dsv41 ] && w=$MODEL
    if ((router)); then
      case $w in --request-timeout-secs|--prepare-queue-timeout-ms|--prepare-timeout-ms) i=$((i + 1)) ;; *) s+=("$w") ;; esac
    else
      case $w in
        --kv-over-network) ;;
        --store) s+=(--store "$STORE"); i=$((i + 1)) ;;
        --gpu|--on|--host) i=$((i + 1)) ;;
        --router) router=1; s+=("$w") ;;
        *) s+=("$w") ;;
      esac
    fi
    i=$((i + 1))
  done
  s+=(--disable-health-check --disable-retries)
  printf '%q ' "${s[@]}" > "$out.server_cmd.txt"
  "${s[@]}"
}
client() {  # OUT: the record's client command, at this tree, on OUT (SMOKE_S: that many graded seconds instead)
  local c=() w d=0
  for w in "${CREC[@]}"; do ((d)) && [ -n "${SMOKE_S:-}" ] && w=$SMOKE_S; [ "$w" = --duration ] && d=1 || d=0; case $w in
    HARNESS_PYTHON=*) c+=("HARNESS_PYTHON=$HARNESS_PYTHON") ;;
    */scripts/compass/client.sh) c+=("$T/scripts/compass/client.sh") ;;
    */real) c+=("$1") ;;
    *) c+=("$w") ;; esac; done
  printf '%q ' "${c[@]}" > "$1.client_cmd.txt"
  "${c[@]}"
}
