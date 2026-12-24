#!/bin/bash
# units_queue.sh CARD_INDEX STOP_EPOCH PLAN...: on an AAC node inside our agp lease, one card's queue of P measure-ops
# units (unit.sh, one at a time, each its own container), the lease's card CARD_INDEX of ROCRS (comma-separated
# GPU-<uuid>s); a unit starts only with UNIT_S (default 2700) left before STOP_EPOCH, and unit.sh stops one at
# STOP_EPOCH less 4 min, its round unpublished. Each start waits CARD_INDEX * 30 s first, so the containers' rocm-smi
# calls do not meet (eight at once segfaulted, 12-24). T, S, N, ROCRS from the caller. Log N/logs/queue_<card>.log;
# last line "queue done".
set -u
C=$1 STOP=$2; shift 2
B=$(cd "$(dirname "$0")" && pwd) UNIT_S=${UNIT_S:-2700}
IFS=, read -ra U <<< "$ROCRS"
u=${U[$C]}
f=$(grep -l "${u#GPU-}" /sys/class/drm/card*/device/unique_id | head -1)
cpus=$(cat "/sys/devices/system/node/node$(cat "$(dirname "$f")/numa_node")/cpulist")
exec >> "$N/logs/queue_$C.log" 2>&1
echo "$(date -u +%FT%TZ) queue $C on $u cpus $cpus, stop $(date -u -d @"$STOP" +%TZ): $*"
sleep $((C * 30))
for p in "$@"; do
    (($(date +%s) + UNIT_S < STOP)) || { echo "$(date -u +%FT%TZ) no time for $p"; break; }
    dir=units/${p//\//_}
    P_MONO=0 EXTRA='--max-model-len 1048576' DEADLINE=$STOP bash "$B/unit.sh" "xingjche_5384_q$C" P "$u" "$cpus" "$dir" 999999 "$N/$p"
    echo "$(date -u +%FT%TZ) $p: $(tail -1 "$N/logs/xingjche_5384_q$C.log")"
done
echo "$(date -u +%FT%TZ) queue done"
