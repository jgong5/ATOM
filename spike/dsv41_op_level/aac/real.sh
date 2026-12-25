#!/bin/bash
# real.sh OUT C D: inside ctr.sh's container, one Cell A v2 DPA4 real: `compass record` of the pinned
# tree T on the GPUs G (rocm-smi indexes) with store S, then client.sh's agentx client at
# concurrency C for D seconds, stopped by the client. LEVEL (default 3) is ATOM's --level.
# A start with no server.json after START_S (default 1200 s, #5130's KFD stall) is stopped: exit 3.
# First, stallcheck.py spins up to eight CPUs spread over the container's set for STALL_S
# (default 15) s; a stall of over 4 ms on all of them at once (node 43's, owner 2026-12-25)
# refuses the real: exit 4.
# Logs: OUT.stall.txt, OUT.record.log, OUT.client.log. Exit: the client's status, else the record's.
set -u
H=/shared/amdgpu/home/xingjche_qle
T=${T:-$H/agent_team/trees/5075@2169599ae/ATOM}
OUT=$1 C=$2 D=$3
: "${G:?G, the rocm-smi indexes of the lease GPUs}" "${S:?S, the store}"
export MODEL=/models/dsv41 TRACES=$H/agent_team/5075/in/traces.jsonl HARNESS_PYTHON=/opt/agentx-venv/bin/python
export AITER_LOG_LEVEL=WARNING ATOM_MONO_ENABLE=1
ARGS=(--model /models/dsv41 --trust-remote-code -tp 4 --enable-dp-attention --moe-backend standard
    --all2all-backend high-throughput --kv_cache_dtype fp8 --index-cache-dtype fp8
    --gpu-memory-utilization 0.85 --max-num-seqs 64 --max-num-batched-tokens 32768
    --attn-prefill-chunk-size 65536 --enable_prefix_caching --block-size 16
    --state-checkpoint-interval-tokens 8192 --level "${LEVEL:-3}" --cudagraph-mode FULL
    --cudagraph-capture-sizes "[1,2,4,8,16,24,32,48,64]" --method dspark --num-speculative-tokens 5
    --tool-call-parser dsml_v41 --dspark-config '{"confidence_schedule":false}'
    --spec-decode-acceptance-length 3.51)
cd /
mkdir -p "${OUT%/*}"
[ ! -e "$OUT" ] || { echo "real: $OUT exists" >&2; exit 2; }
python3 "$(dirname "$0")/stallcheck.py" "${STALL_S:-15}" > "$OUT.stall.txt" 2>&1
src=$?
tail -1 "$OUT.stall.txt"
((src == 0)) || { echo "$(date -u +%FT%TZ) real: stall check rc=$src, not recording ($OUT.stall.txt)" >&2; exit 4; }
echo "$(date -u +%FT%TZ) record start $OUT C=$C D=$D G=$G LEVEL=${LEVEL:-3}"
"$T/scripts/compass/compass" record --gpu "$G" --out "$OUT" --store "$S" -- "${ARGS[@]}" > "$OUT.record.log" 2>&1 &
pid=$!
end=$((SECONDS + ${START_S:-1200}))
until [ -s "$OUT/server.json" ]; do
    if ! kill -0 $pid 2> /dev/null; then
        wait $pid; rc=$?; echo "$(date -u +%FT%TZ) record exited $rc before serving" >&2; exit $((rc ? rc : 1))
    fi
    if ((SECONDS > end)); then
        echo "$(date -u +%FT%TZ) no server after ${START_S:-1200} s: stopping (KFD stall rule)" >&2
        kill -TERM $pid; wait $pid; exit 3
    fi
    sleep 5
done
echo "$(date -u +%FT%TZ) server up after $((SECONDS - end + ${START_S:-1200})) s"
"$T/scripts/compass/client.sh" "$OUT" --agentx --concurrency "$C" --duration "$D" --stop > "$OUT.client.log" 2>&1
crc=$?
# a client that failed before its --stop leaves the server up: stop it
if ((crc)) && kill -0 $pid 2> /dev/null; then kill -TERM $pid; fi
wait $pid; rrc=$?
echo "$(date -u +%FT%TZ) client rc=$crc record rc=$rrc"
exit $((crc ? crc : rrc))
