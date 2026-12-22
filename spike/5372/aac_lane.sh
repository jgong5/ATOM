#!/bin/bash
# aac_lane.sh NAME QUEUE PER G T PURPOSE: one CPU-only lease's lane of the screen, run detached on aac16.
#   1. Queue for an agp lease of G GPUs (-t T, --wait) for PURPOSE; with LEASE, NODE and JOB set, take that grant.
#   2. Start QUEUE's points on the granted node (aac_queue.sh in /media/NVME/var/tmp/$USER/5372/NAME), slots of PER of
#      the lease's CPUs: Slurm CPU id i is core i/2, thread i%2, OS CPU core + 128 * thread; each slot takes whole cores
#      with their siblings. With STARTED=1 the queue already runs there.
#   3. Once the queue has drained and none of its containers runs, write its points' summ.py rows to
#      ~/agent_team/5372/results/NAME.jsonl and release the lease with the points' EXIT lines counted.
# Log ~/agent_team/5372/lanes/NAME.log.
set -u
NAME=$1 QUEUE=$2 PER=$3 G=$4 T=$5 P=$6
H=$HOME/agent_team/5372 AGP=/shared/amdgpu/home/perzhang_qle/aac-pool/bin/agp
W=/media/NVME/var/tmp/$USER/5372/$NAME
mkdir -p "$H/lanes" "$H/results"
log() { echo "$(date -u +%FT%TZ) $NAME: $*" >> "$H/lanes/$NAME.log"; }
on() { timeout 300 ssh -n -o BatchMode=yes -o ConnectTimeout=30 "mi355-gpu-$NODE" "$@"; }
# AFTER=<lane>: queue only once that lane has released its lease, to keep this user's total GPUs within the share.
while [ -n "${AFTER:-}" ] && ! grep -q -E "released|lane exits" "$H/lanes/$AFTER.log" 2> /dev/null; do sleep 120; done
if [ -z "${LEASE:-}" ]; then
  out=$($AGP acquire -g "$G" -t "$T" -p "$P" --wait --timeout 12h 2>&1)
  rc=$?
  echo "$out" >> "$H/lanes/$NAME.log"
  [ $rc = 0 ] || { log "not granted (rc $rc): lane exits"; exit 1; }
  LEASE=$(awk '/^GRANTED/ {print $2}' <<< "$out")
  NODE=$(grep -o 'mi355-gpu-[0-9]*  *GPUs' <<< "$out" | head -1 | sed 's/mi355-gpu-\([0-9]*\).*/\1/')
  JOB=$(grep -o 'job [0-9]*' <<< "$out" | head -1 | cut -d' ' -f2)
fi
log "lease $LEASE on mi355-gpu-$NODE, job $JOB"
if [ "${STARTED:-0}" != 1 ]; then
  ids=$(on scontrol show job -d "$JOB" | grep -o 'CPU_IDs=[0-9,-]*' | head -1 | cut -d= -f2)
  slots=$(python3 - "$ids" "$PER" << 'EOF'
import sys
ids = []
for part in sys.argv[1].split(","):
    a, _, b = part.partition("-")
    ids += range(int(a), int(b or a) + 1)
cores, per = sorted({i // 2 for i in ids}), int(sys.argv[2]) // 2
for k in range(len(cores) // per):
    cs = cores[k * per : (k + 1) * per]
    print(",".join(str(c) for c in cs + [c + 128 for c in cs]))
EOF
  )
  all=$(tr '\n' ',' <<< "$slots" | sed 's/,$//')
  log "CPU_IDs $ids: $(grep -c . <<< "$slots") slots of $PER: $(tr '\n' ' ' <<< "$slots")"
  img=docker.io/rocm/atom-dev@sha256:dfab939840610124989d4864fbf7e3e0c5a786ab16c25acfa41c74e939d25d37
  on "podman image exists $img || podman pull -q $img > /dev/null" || { log "image pull failed"; }
  on "mkdir -p $W && cp $QUEUE $W/queue.txt && printf '%s\n' $(tr '\n' ' ' <<< "$slots") > $W/slots.txt && cd $W &&
    taskset -cp $all \$\$ > /dev/null && setsid nohup bash $H/spike/aac_queue.sh $W/queue.txt $W/slots.txt \
    > $W/queue.out 2>&1 < /dev/null &" || { log "queue start failed"; }
  log "queue started in $W"
fi
end=$(date -d "$(on scontrol show job "$JOB" | grep -o 'EndTime=[^ ]*' | cut -d= -f2)" +%s)
log "Slurm end $(date -u -d @"$end" +%FT%TZ)"
while :; do
  sleep 300
  $AGP mine 2> /dev/null | grep -q "^$LEASE " || { log "lease $LEASE is gone (time limit?): lane exits"; exit 1; }
  if (($(date +%s) > end - 1200)); then
    # Twenty minutes before the Slurm limit: the queue stops, its running points are cut and named.
    on "pkill -f 'aac_queue.sh $W/queue.txt'; cd $W && for p in \$(cat queue.txt.started); do c=xingjche_5372_\${p%/*}_\${p#*/}; podman container exists \$c && podman stop -t 30 \$c > /dev/null && echo \$p; done" > "$H/lanes/$NAME.cut"
    log "Slurm limit near: cut $(tr '\n' ' ' < "$H/lanes/$NAME.cut")"
    on "echo drained >> $W/queue.txt.log"
  fi
  on "grep -q drained $W/queue.txt.log" || continue
  n=$(on "podman ps -q --filter name=xingjche_5372_ | wc -l")
  # A container of another lane's queue may share the node; wait only on this queue's points.
  mine=$(on "cd $W && for p in \$(cat queue.txt.started); do podman container exists xingjche_5372_\${p%/*}_\${p#*/} && echo \$p; done" | wc -l)
  [ "$mine" = 0 ] || continue
  rows=$(on "cd $W && for p in \$(cat queue.txt.started); do d=/media/NVME/var/tmp/\$USER/5372/screen/\$p; [ -s \$d/artifacts/profile_export_aiperf.json ] && echo \$d; done | xargs -r python3 \$HOME/agent_team/5372/in/share_nfs/xingjche/dsv41roof/bin/summ.py")
  echo "$rows" > "$H/results/$NAME.jsonl"
  ok=$(on "cd $W && for p in \$(cat queue.txt.started); do grep -h 'EXIT client=0 deploy=0' /media/NVME/var/tmp/\$USER/5372/screen/\$p.logs/sim.log; done" | wc -l)
  total=$(on "wc -l < $W/queue.txt.started")
  log "drained: $ok of $total points EXIT client=0 deploy=0, $(grep -c . <<< "$rows") summary rows ($n containers of 5372 on the node)"
  $AGP release "$LEASE" --note "#5372 screen $NAME: $ok of $total points finished clean" >> "$H/lanes/$NAME.log" 2>&1
  log "released $LEASE (rc $?)"
  exit 0
done
