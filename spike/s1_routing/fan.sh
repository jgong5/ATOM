#!/bin/bash
# fan.sh TIME ARM...: from g27, the side pair's entry first (pair.sh, on a CPU-only lease of its own, so every arm
# reads one entry), then every arm at once, each its own CPU-only `agp` lease (gocpu.sh, --wait, one card: its
# NUMA node's CPUs for its four seeds' points, about 3 cores and 150 GB each), its --node (--strict) taken in turn
# from FAN_NODES (default 43 44 55: AAC's pool nodes but 45, another user's, and 40). FAN_SKIP_PAIR=1 skips the
# entry, for arms fanned out after it.
# Arm A runs search_a.sh, which checks each seed's run against arm A's real run; the others run search.sh. Each
# lease ends with its arm's last point. Logs: LOGS/go_<arm>.log.
set -u
TIME=$1; shift
K=$(cd "$(dirname "$0")" && pwd) LOGS=/share_nfs/xingjche/agent_team/scratch/5333/logs
read -ra nodes <<< "${FAN_NODES:-43 44 55}"
i=0
if [ "${FAN_SKIP_PAIR:-0}" != 1 ]; then
    NODE_PREF=${nodes[0]} STRICT=1 bash "$K/gocpu.sh" pair 30m 1 pair.sh
    grep "gocpu pair: pair.sh rc=" "$LOGS/go_pair.log" | tail -1 | grep -q "rc=0$" || { echo "fan: pair.sh failed: $LOGS/go_pair.log"; exit 1; }
fi
for arm in "$@"; do
    if [ "$arm" = A ]; then
        run=(search_a.sh 0 1 2 3)
    else
        run=(search.sh "$arm:0" "$arm:1" "$arm:2" "$arm:3")
    fi
    # The node is picked here: an i++ inside the backgrounded command would count in its subshell alone.
    node=${nodes[i % ${#nodes[@]}]}
    i=$((i + 1))
    NODE_PREF=$node STRICT=1 setsid nohup bash "$K/gocpu.sh" "$arm" "$TIME" 1 "${run[@]}" > /dev/null 2>&1 < /dev/null &
    sleep 5
done
