#!/bin/bash
# sim.sh OUT C D: inside ctr.sh's CPU container (no GPU), one simulation of the PD cells as the record kit
# records a real: `deploy.sh run --op-graph` of the tree T against store S (each side's price list by its
# key), refusals aborting the run (ON_REFUSAL=mark marks them), ATOM's GPU forward timer off as the reals ran; the KV link from
# NETWORK (default nic-400g, assumed), host laws HOST_P and HOST_D when set, and the Store's run-file
# entry STORE_ENTRY when set, P then on the Store (ATOM_KV_OFFLOAD=mooncake_store); then client.sh's
# agentx client at concurrency C for D seconds through the router, stopped by the client, the tree's
# compass-harness installed into the client's Python. Logs OUT.run.log, OUT.client.log. From #5075's
# aac/sim.sh and DSV41_MI355.md's Cell B simulation. P_MONO, PARAMS and SEED (deploy.sh's router seed) as below.
# Exit: the client's status, else the run's.
set -u
B=$(cd "$(dirname "$0")/.." && pwd)
. "$B/args.sh"
H=/shared/amdgpu/home/xingjche_qle
OUT=$1 C=$2 D=$3
: "${T:?T, the tree}" "${S:?S, the store}"
export MODEL=/models/dsv41 TRACES=$H/agent_team/5075/in/traces.jsonl HARNESS_PYTHON=/opt/agentx-venv/bin/python
export "${ENGINE_ENV[@]}" ATOM_ENABLE_METRICS_DEVICE_TIMER=0 PYTHONPATH=$T
# the pair's run switches (pd.json) and the params its fits made (PARAMS, write_pair.py's switches), as the pair's
# calibration states them for every simulated run of it
PARAMS=${PARAMS:-$H/agent_team/5384/pair/fits/pair/params}
while read -r kv; do export "$kv"; done < <(python3 -c 'import json, sys
for k, v in json.load(open(sys.argv[1]))["run_switches"].items(): print(f"{k}={v}")' "$B/pd.json")
export COMPASS_HTTP_ADMIT=$PARAMS/admit.json COMPASS_HARNESS_AIPERF_START=$PARAMS/aiperf_start.json \
    COMPASS_P_WAKE=$PARAMS/p_wake.json
FLAGS=(--op-graph --device mi355x --ptl disabled --store "$S" --on-refusal "${ON_REFUSAL:-abort}" --kv-over-network
    --network "${NETWORK:-nic-400g}")
[ -z "${HOST_P:-}" ] || FLAGS+=(--host-laws "$HOST_P")
[ -z "${HOST_D:-}" ] || FLAGS+=(--host-laws "$HOST_D")
# REACH: a routings table D's live-share pricer reads (#5431's reach_final.json), in the run file (`compass run --reach`)
[ -z "${REACH:-}" ] || FLAGS+=(--reach "$REACH")
POWN=()
# P_MONO: P's ATOM_MONO_ENABLE (the reals' P ran 0), D keeps ENGINE_ENV's
[ -z "${P_MONO:-}" ] || POWN+=(--env "ATOM_MONO_ENABLE=$P_MONO")
# P_ENV: more of P's own variables, KEY=VALUE pairs space-separated (#5384's delayer what-if:
# ATOM_ENABLE_PREFILL_DELAYER=0 ATOM_DP_IDLE_WHEN_BLOCKED=0)
for kv in ${P_ENV:-}; do POWN+=(--env "$kv"); done
if [ -n "${STORE_ENTRY:-}" ]; then
    FLAGS+=(--mooncake-store "$STORE_ENTRY")
    # LP mooncake_store plays the master: the addresses are the config's, and nothing listens there
    X='{"mooncake_store.protocol":"rdma","mooncake_store.master":"127.0.0.1:25551","mooncake_store.metadata":"http://127.0.0.1:25580/metadata"}'
    POWN+=(--env ATOM_KV_OFFLOAD=mooncake_store --env "ATOM_KV_OFFLOAD_EXTRA_CONFIG=$X")
fi
cd /
mkdir -p "${OUT%/*}"
[ ! -e "$OUT" ] || { echo "sim: $OUT exists" >&2; exit 2; }
echo "$(date -u +%FT%TZ) run start $OUT C=$C D=$D"
"$T/scripts/compass/deploy.sh" "$OUT" run "${FLAGS[@]}" --prefill "${POWN[@]}" -- --model "$MODEL" "${P_ARGS[@]}" \
    "${SERVE[@]}" --decode -- --model "$MODEL" "${D_ARGS[@]}" "${SERVE[@]}" --router -- "${ROUTER_SIM[@]}" \
    > "$OUT.run.log" 2>&1 &
pid=$!
until [ -s "$OUT/server.json" ]; do
    kill -0 $pid 2> /dev/null || { wait $pid; rc=$?; echo "$(date -u +%FT%TZ) run exited $rc before serving" >&2; exit $((rc ? rc : 1)); }
    sleep 5
done
echo "$(date -u +%FT%TZ) deployment up"
# the simulated servers are paced by the tree's compass-harness plugin, built from this container's
# own copy (#5075's aac/sim.sh)
src=$(mktemp -d) && cp -r "$T/compass_harness/." "$src" && (cd /tmp && "$HARNESS_PYTHON" -m pip install -q --no-deps --no-build-isolation "$src") || {
    echo "sim: the compass-harness install failed" >&2
    kill -TERM $pid
    wait $pid
    exit 3
}
"$T/scripts/compass/client.sh" "$OUT" --agentx --concurrency "$C" --duration "$D" \
    --stop > "$OUT.client.log" 2>&1
crc=$?
if ((crc)) && kill -0 $pid 2> /dev/null; then kill -TERM $pid; fi
wait $pid
rrc=$?
echo "$(date -u +%FT%TZ) client rc=$crc run rc=$rrc"
exit $((crc ? crc : rrc))
