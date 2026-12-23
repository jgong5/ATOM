#!/bin/bash
# fan_after.sh TIME "RUNNING..." ARM...: from g27, each ARM fanned out (fan.sh, FAN_SKIP_PAIR=1) as an arm of
# RUNNING ends, onto the node that arm ran on, so a node never holds more arms than its memory fits (four points an
# arm, about 150 GB each; four arms a node). An arm has ended when gocpu.sh released the lease it last logged
# granted. Log: LOGS/fan_after.log.
set -u
TIME=$1
read -ra running <<< "$2"
shift 2
K=$(cd "$(dirname "$0")" && pwd) LOGS=/share_nfs/xingjche/agent_team/scratch/5333/logs
pending=("$@") ended=" "
exec >> "$LOGS/fan_after.log" 2>&1
while [ ${#pending[@]} -gt 0 ]; do
    for r in "${running[@]}"; do
        [ ${#pending[@]} -gt 0 ] || break
        [[ $ended == *" $r "* ]] && continue
        granted=$(grep -E "gocpu $r: GRANTED A[0-9a-f]+ on mi355-gpu-[0-9]+$" "$LOGS/go_$r.log" | tail -1)
        lease=$(awk '{print $5}' <<< "$granted") node=${granted##*mi355-gpu-}
        [ -n "$lease" ] && grep -q "gocpu $r: released $lease" "$LOGS/go_$r.log" || continue
        ended+="$r "
        echo "$(date -u +%FT%TZ) fan_after: $r ended on $node; ${pending[0]} goes there"
        FAN_NODES=$node FAN_SKIP_PAIR=1 bash "$K/fan.sh" "$TIME" "${pending[0]}"
        pending=("${pending[@]:1}")
    done
    sleep 60
done
echo "$(date -u +%FT%TZ) fan_after: every arm fanned out"
