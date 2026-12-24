#!/bin/bash
# lane.sh CTR CPUS SIBS PLAN: on an AAC node, under a lease that holds the socket of CPUS, PLAN's runs (queue.sh) of the
# tree setup.sh laid out, in container CTR started from IMG (default the 12-20 nightly) by ~/aacspk/ctr.sh (#4921's
# mounts, no GPU, reaper.py as PID 1) and pinned to CPUS (16 primary threads) and SIBS (their siblings, left idle);
# ~/aacspk/sockmon.py logs the rest of the socket's load and the lane's clock beside it. Run the lane from a node-local
# copy of this tree (setup.sh's), never from a file that may be rewritten while it runs. SMOKE_S passes to queue.sh.
# N names the tree setup.sh laid out (default s5463), RUNSD the runs directory (default 5463). Log RUNS/lane_CTR.log.
set -u
CTR=$1 CPUS=$2 SIBS=$3 PLAN=$4
IMG=${IMG:-docker.io/rocm/atom-dev:nightly_202612201550} S=/tmp/xingjche_spk B=/tmp/xingjche_spk/4921 N=${N:-s5463}
RUNS=$B/runs_${RUNSD:-5463} LOG=$B/runs_${RUNSD:-5463}/lane_$CTR.log
mkdir -p $S/sockmon $S/locks $RUNS
log() { echo "$(date -u +%FT%TZ) $*" >> $LOG; }
IMG=$IMG taskset -c "$CPUS,$SIBS" bash $HOME/aacspk/ctr.sh $CTR 4921 >> $LOG 2>&1 || { log "container failed"; exit 90; }
M=$S/sockmon/5463_$CTR.jsonl
python3 -I $HOME/aacspk/sockmon.py $M "$CPUS" "$SIBS" 2>> $LOG & MON=$!
log "plan $PLAN on $(hostname -s) CPUs $CPUS (siblings $SIBS idle), image $IMG, governor" \
  "$(cat /sys/devices/system/cpu/cpu${CPUS%%[-,]*}/cpufreq/scaling_governor), tree $(git -C $B/tree/$N/ATOM rev-parse HEAD)"
env CONTAINER=$CTR CPUS=$CPUS SIBS=$SIBS LOCK=$S/locks/$CTR.lock TREE=$B/tree/$N/ATOM ATOMESH=$B/build/atomesh_$N \
  IN=$B/in_$N RUNS=$RUNS SOCKMON=$M bash $B/tree/$N/ATOM/spike/send_floor/queue.sh "$PLAN" >> $LOG 2>&1
rc=$?
kill $MON 2>/dev/null
podman stop -t 10 $CTR > /dev/null 2>&1; podman rm -f $CTR > /dev/null 2>&1
log "plan done rc=$rc"
