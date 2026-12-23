#!/bin/bash
# sim.sh OUT C D: inside ctr.sh's CPU container (no GPU), one Cell A v2 DPA4 simulation as real.sh
# records a real: `compass run --op-graph` of the tree T against store S (its price list, by key) with
# host laws HOST and the reach table REACH when set, refusals aborting the run, then client.sh's
# agentx client at concurrency C for D seconds, stopped by the client, the tree's compass-harness
# installed into the client's Python.
# Logs OUT.run.log, OUT.client.log. Exit: the client's status, else the run's.
set -u
H=/shared/amdgpu/home/xingjche_qle
T=${T:-$H/agent_team/trees/5075@2169599ae/ATOM}
OUT=$1 C=$2 D=$3
: "${S:?S, the store}" "${HOST:?HOST, the host laws token}"
export MODEL=/models/dsv41 TRACES=$H/agent_team/5075/in/traces.jsonl HARNESS_PYTHON=/opt/agentx-venv/bin/python
export AITER_LOG_LEVEL=WARNING ATOM_MONO_ENABLE=1
# ATOM's GPU forward timer off, as the reals' servers ran, whatever compass run's default
export ATOM_ENABLE_METRICS_DEVICE_TIMER=0
ARGS=(--model /models/dsv41 --trust-remote-code -tp 4 --enable-dp-attention --moe-backend standard
    --all2all-backend high-throughput --kv_cache_dtype fp8 --index-cache-dtype fp8
    --gpu-memory-utilization 0.85 --max-num-seqs 64 --max-num-batched-tokens 32768
    --attn-prefill-chunk-size 65536 --enable_prefix_caching --block-size 16
    --state-checkpoint-interval-tokens 8192 --level 3 --cudagraph-mode FULL
    --cudagraph-capture-sizes "[1,2,4,8,16,24,32,48,64]" --method dspark --num-speculative-tokens 5
    --tool-call-parser dsml_v41 --dspark-config '{"confidence_schedule":false}'
    --spec-decode-acceptance-length 3.51)
cd /
mkdir -p "${OUT%/*}"
[ ! -e "$OUT" ] || { echo "sim: $OUT exists" >&2; exit 2; }
echo "$(date -u +%FT%TZ) run start $OUT C=$C D=$D"
"$T/scripts/compass/compass" run --op-graph --device mi355x --ptl disabled --store "$S" --host-laws "$HOST" \
    ${REACH:+--reach "$REACH"} --on-refusal abort --out "$OUT" -- "${ARGS[@]}" > "$OUT.run.log" 2>&1 &
pid=$!
until [ -s "$OUT/server.json" ]; do
    kill -0 $pid 2> /dev/null || { wait $pid; rc=$?; echo "$(date -u +%FT%TZ) run exited $rc before serving" >&2; exit $((rc ? rc : 1)); }
    sleep 5
done
echo "$(date -u +%FT%TZ) server up"
# a simulated server is paced by the tree's compass-harness plugin, which the image's agentx venv lacks;
# built from this container's own copy, since simulations sharing the tree would share its build
# directory; a client without it would not be paced, so the run stops instead
src=$(mktemp -d) && cp -r "$T/compass_harness/." "$src" && (cd /tmp && "$HARNESS_PYTHON" -m pip install -q --no-deps --no-build-isolation "$src") || {
    echo "sim: the compass-harness install failed" >&2
    kill -TERM $pid
    wait $pid
    exit 3
}
"$T/scripts/compass/client.sh" "$OUT" --agentx --concurrency "$C" --duration "$D" --stop > "$OUT.client.log" 2>&1
crc=$?
if ((crc)) && kill -0 $pid 2> /dev/null; then kill -TERM $pid; fi
wait $pid; rrc=$?
echo "$(date -u +%FT%TZ) client rc=$crc run rc=$rrc"
exit $((crc ? crc : rrc))
