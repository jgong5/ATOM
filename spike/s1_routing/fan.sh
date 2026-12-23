#!/bin/bash
# fan.sh TIME ARM...: from g27, the side pair's entry first (pair.sh, on a CPU-only lease of its own, so every arm
# reads one entry), then every arm at once, each its own CPU-only `agp` lease (gocpu.sh, --wait, one card: its
# NUMA node's CPUs for its four seeds' points, about 3 cores and 150 GB each), its --node (--strict) taken in turn
# from AAC's pool nodes but 45 and 40, where other leases of this account hold half the cards.
# Arm A runs search_a.sh, which checks each seed's run against arm A's real run; the others run search.sh. Each
# lease ends with its arm's last point. Logs: LOGS/go_<arm>.log.
set -u
TIME=$1; shift
K=$(cd "$(dirname "$0")" && pwd) LOGS=/share_nfs/xingjche/agent_team/scratch/5333/logs
nodes=(43 44 55) i=0  # 45 is another user's (the owner's AAC notes)
NODE_PREF=43 STRICT=1 bash "$K/gocpu.sh" pair 30m 1 pair.sh
grep "gocpu pair: pair.sh rc=" "$LOGS/go_pair.log" | tail -1 | grep -q "rc=0$" || { echo "fan: pair.sh failed: $LOGS/go_pair.log"; exit 1; }
for arm in "$@"; do
    if [ "$arm" = A ]; then
        run=(search_a.sh 0 1 2 3)
    else
        run=(search.sh "$arm:0" "$arm:1" "$arm:2" "$arm:3")
    fi
    NODE_PREF=${nodes[i++ % ${#nodes[@]}]} STRICT=1 setsid nohup bash "$K/gocpu.sh" "$arm" "$TIME" 1 "${run[@]}" > /dev/null 2>&1 < /dev/null &
    sleep 5
done
