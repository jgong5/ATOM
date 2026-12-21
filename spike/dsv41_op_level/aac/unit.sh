#!/bin/bash
# unit.sh NAME ROCR CPUS DIR LIMIT_S PLAN...: on an AAC pool node, inside one agp lease, one
# measure-ops unit: `compass measure ops --plan PLAN... --llc-mib 256` on the lease's GPUs (ROCR) in a
# fresh ctr.sh container NAME pinned to CPUS, store S (default N/S), resumed into DIR (relative to N).
# Past LIMIT_S seconds it stops at the next round boundary (a round publishes its points only when it
# ends): once the log names a round begun after the limit, the unit is stopped; with DEADLINE (epoch s,
# the lease's Slurm limit) it is stopped 4 min before it whatever its round. EXTRA: more ATOM
# arguments, after Cell A's (a lower --gpu-memory-utilization: the one-rank runner's KV pool at
# Cell A's 0.85 leaves a point's weight copies no room). Last line of
# N/logs/NAME.log: "unit done rc=<rc> <state>", state "complete", "stopped at round <n>" or "failed".
set -u
NAME=$1 ROCR=$2 CPUS=$3 DIR=$4 LIMIT=$5; shift 5
N=/media/NVME/var/tmp/$USER/5075 B=$(cd "$(dirname "$0")" && pwd)
T=${T:-/shared/amdgpu/home/$USER/agent_team/trees/5075@2169599ae/ATOM}
S=${S:-$N/S}
mkdir -p "$N/logs" "$N/$DIR"
exec >> "$N/logs/$NAME.log" 2>&1
echo "$(date -u +%FT%TZ) unit start $NAME ROCR=$ROCR cpus=$CPUS dir=$DIR limit=${LIMIT}s plans: $*"
taskset -cp "$CPUS" $$ > /dev/null
bash "$B/ctr.sh" "$NAME" "$CPUS" "$ROCR" > "$N/logs/$NAME.ctr" 2>&1 || { echo "unit done rc=90 failed"; exit 90; }
G=$(python3 - "$ROCR" "$N/logs/$NAME.ctr" << 'EOF'
import re, sys
ids = {m[2].lower().lstrip("0"): m[1] for m in re.finditer(r"GPU\[(\d+)\].*?Unique ID: (?:0x)?([0-9a-fA-F]+)", open(sys.argv[2]).read())}
print(",".join(ids[u.removeprefix("GPU-").lower().lstrip("0")] for u in sys.argv[1].split(",")))
EOF
) || { podman rm -f "$NAME"; echo "unit done rc=91 failed"; exit 91; }
PLANS=()
for p in "$@"; do PLANS+=(--plan "$p"); done
LOG=$N/$DIR.$(date -u +%m%dT%H%M).log
echo "GPUs (rocm-smi) $G, log $LOG"
podman exec -w / -e PYTHONPATH="$T" -e AITER_LOG_LEVEL=WARNING -e ATOM_MONO_ENABLE=1 "$NAME" \
    "$T/scripts/compass/compass" measure ops "${PLANS[@]}" --llc-mib 256 --gpu "$G" --store "$S" --out "$N/$DIR" -- \
    --model /models/dsv41 --trust-remote-code -tp 4 --enable-dp-attention --moe-backend standard \
    --all2all-backend high-throughput --kv_cache_dtype fp8 --index-cache-dtype fp8 --gpu-memory-utilization 0.85 \
    --max-num-seqs 64 --max-num-batched-tokens 32768 --attn-prefill-chunk-size 65536 --enable_prefix_caching \
    --block-size 16 --state-checkpoint-interval-tokens 8192 --level 3 --cudagraph-mode FULL \
    --cudagraph-capture-sizes "[1,2,4,8,16,24,32,48,64]" --method dspark --num-speculative-tokens 5 \
    --dspark-config '{"confidence_schedule":false}' --spec-decode-acceptance-length 3.51 \
    --enforce-eager --level 0 ${EXTRA:-} > "$LOG" 2>&1 &
pid=$!
state=complete r0=""
while kill -0 $pid 2> /dev/null; do
    sleep 20
    # the lease's Slurm limit (DEADLINE, epoch s) ends the job but not a rootless container: stop
    # the unit 4 min before it, so no container holds the card past its lease
    if [ -n "${DEADLINE:-}" ] && (($(date +%s) > DEADLINE - 240)); then
        state="stopped before the lease's limit"
        echo "$(date -u +%FT%TZ) lease limit near: stopping"
        podman exec "$NAME" pkill -TERM -f "measure ops"; sleep 30
        podman exec "$NAME" pkill -KILL -f "compass"; break
    fi
    ((SECONDS > LIMIT)) || continue
    cur=$(awk '/^round [0-9]+: /{n = $2 + 0} END{print n + 0}' "$LOG")
    if [ -z "$r0" ]; then r0=$cur; echo "$(date -u +%FT%TZ) limit passed during round $r0"; continue; fi
    if ((cur > r0)); then
        state="stopped as round $cur began"
        echo "$(date -u +%FT%TZ) round $r0 published: stopping"
        podman exec "$NAME" pkill -TERM -f "measure ops"; sleep 30
        podman exec "$NAME" pkill -KILL -f "compass"; break
    fi
done
wait $pid; rc=$?
[ "$state" = complete ] && ((rc)) && state=failed
tail -3 "$LOG"
podman stop -t 30 "$NAME" > /dev/null 2>&1; podman rm -f "$NAME" > /dev/null 2>&1
echo "$(date -u +%FT%TZ) unit done rc=$rc $state"
