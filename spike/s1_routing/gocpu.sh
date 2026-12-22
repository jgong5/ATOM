#!/bin/bash
# gocpu.sh NAME TIME CARDS SCRIPT [ARG...]: a CPU-only `agp` lease (--wait; NODE_PREF its --node, STRICT=1 --strict, PRIORITY) of CARDS cards, their NUMA node's CPUs, a
# GPU-less container xingjche_5333_NAME on it (ctr.sh: the weights from the AAC home), SCRIPT (a kit path) run in
# it; at its end the container removed and the lease released by id with its exit status. Log: LOGS/go_NAME.log.
set -u
NAME=$1 TIME=$2 CARDS=$3 SCRIPT=$4; shift 4; ARGS="$*"
ON=/share_nfs/xingjche/agent_team/setup/onaac.sh
LOGS=/share_nfs/xingjche/agent_team/scratch/5333/logs
K=/shared/amdgpu/home/xingjche_qle/agent_team/5333/kit C=xingjche_5333_$NAME
exec >> "$LOGS/go_$NAME.log" 2>&1
log() { echo "$(date -u +%FT%TZ) gocpu $NAME: $*"; }
out=$($ON agp acquire -g "$CARDS" -t "$TIME" ${NODE_PREF:+--node $NODE_PREF} ${STRICT:+--strict} ${PRIORITY:+--priority $PRIORITY} --wait --timeout 12h -p "jgong5/ATOM#5333 S1 $NAME ($SCRIPT $ARGS), CPU only" 2>&1)
echo "$out"
LEASE=$(grep -oE 'GRANTED A[0-9a-f]+' <<< "$out" | awk '{print $2}')
NODE=$(sed -nE 's/^ +mi355-gpu-([0-9]+) +GPUs .*/\1/p' <<< "$out" | head -1)
ROCR=$(sed -nE 's/^ +mi355-gpu-[0-9]+: export ROCR_VISIBLE_DEVICES=([^ ]+).*/\1/p' <<< "$out")
[ -n "$LEASE" ] && [ -n "$NODE" ] || { log "not granted"; exit 1; }
log "GRANTED $LEASE on mi355-gpu-$NODE"
$ON "$NODE" bash -c "u=${ROCR#GPU-}; u=\${u%%,*}; c=\$(grep -l \$u /sys/class/drm/card*/device/unique_id | head -1)
cpus=\$(cat /sys/devices/system/node/node\$(cat \$(dirname \$c)/numa_node)/cpulist)
WEIGHTS=\$HOME/models/DeepSeek-V4.1-Flash bash $K/ctr.sh $C \$cpus && podman exec -w / $C bash $K/$SCRIPT $ARGS"
rc=$?
$ON "$NODE" podman rm -f "$C" > /dev/null
log "$SCRIPT rc=$rc"
$ON agp release "$LEASE" --note "S1 $NAME: $SCRIPT rc=$rc" && log "released $LEASE"
