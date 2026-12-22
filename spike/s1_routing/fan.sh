#!/bin/bash
# fan.sh TIME ARM...: from g27, every arm at once, each its own CPU-only `agp` lease (gocpu.sh, --wait, two cards:
# 64 CPUs for its four seeds' 12 ranks each), its --node (--strict) taken in turn from AAC's pool nodes but 45; arm A runs its
# seeds 1 to 3 (seed 0 is a0.sh's). Each lease ends with its arm's last point. Logs: LOGS/go_<arm>.log.
set -u
TIME=$1; shift
K=$(cd "$(dirname "$0")" && pwd)
nodes=(40 43 44 55) i=0  # 45 is another user's (the owner's AAC notes)
for arm in "$@"; do
    seeds="0 1 2 3"
    [ "$arm" = A ] && seeds="1 2 3"
    pts=$(for s in $seeds; do printf '%s:%s ' "$arm" "$s"; done)
    NODE_PREF=${nodes[i++ % ${#nodes[@]}]} STRICT=1 setsid nohup bash "$K/gocpu.sh" "$arm" "$TIME" 2 search.sh $pts > /dev/null 2>&1 < /dev/null &
    sleep 5
done
