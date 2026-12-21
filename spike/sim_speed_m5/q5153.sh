#!/bin/bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
# q5153.sh CTR CPUS SIBS TREE PLAN: on the node, jgong5/ATOM#5151-#5153 timed runs of tree/TREE (HEAD ffdc08802, or its
# instrumented copy ffdc08802t, or an older commit) through that tree's spike/queue.sh (the #4921 void/retry rules:
# outside load > 2 busy cores over the aiperf window voids a run, rerun at most twice), in container CTR (image IMG,
# default the 12-20 nightly) pinned to CPUS (16 primaries) with SIBS idle; sockmon.py logs the socket's neighbour load
# and the lane's clocks. env: INT (IN_/atomesh_ tree, default TREE less a trailing t), RUNSD (default runs_5153),
# TRACE=1 (each run's COMPASS_TRACE_DIR=<run>/frames), XENV (more `docker exec` arguments for every run: a remedy's
# settings, e.g. "-e ATOM_COMPASS_TOKEN_IDS=<store> -e ATOM_GC_THRESHOLD=10000,10,1000000"). PLAN lines: CELL POINT TAG [TIMEOUT_S].
# Log ~/aacspk/lanes/q5153_<CTR>.log; done marker /tmp/xingjche_spk/done/q5153_<CTR>.
set -u
CTR=$1 CPUS=$2 SIBS=$3 TR=$4 PLAN=$5
INT=${INT:-${TR%t}} RUNSD=${RUNSD:-runs_5153} IMG=${IMG:-docker.io/rocm/atom-dev:nightly_202612201550}
N=/media/NVME/var/tmp/$USER/spk S=/tmp/xingjche_spk B=$S/4921 LOG=$HOME/aacspk/lanes/q5153_$CTR.log
export PATH=$HOME/aacspk/bin:$PATH
[ -e $S ] || ln -s $N $S
mkdir -p $S/done $S/sockmon $S/locks $S/pins $N/cpuset/$CTR $B/$RUNSD; rm -f $S/done/q5153_$CTR
log() { echo "$(date -u +%FT%TZ) $*" >> $LOG; }
echo "$CPUS" > $S/pins/$CTR; echo "$CPUS" > $N/cpuset/$CTR/cpuset.cpus
IMG=$IMG taskset -c "$CPUS,$SIBS" bash $HOME/aacspk/ctr.sh $CTR 4921 >> $LOG 2>&1 || { log "container failed"; echo "rc=90" > $S/done/q5153_$CTR; exit 90; }
python3 -I $HOME/aacspk/sockmon.py $S/sockmon/q5153_$CTR.jsonl "$CPUS" "$SIBS" 2> $S/sockmon/q5153_$CTR.err & MON=$!
log "queue $PLAN on $(hostname -s) CPUs $CPUS tree $TR in_$INT trace=${TRACE:-0} image $IMG governor $(cat /sys/devices/system/cpu/cpu${CPUS%%[-,]*}/cpufreq/scaling_governor)"
env CONTAINER=$CTR CPUS=$CPUS SIBS=$SIBS LOCK=$S/locks/$CTR.lock TREE=$B/tree/$TR/ATOM ATOMESH=$B/build/atomesh_$INT \
    IN=$B/in_$INT RUNS=$B/$RUNSD TRACE=${TRACE:-} bash $B/tree/$TR/ATOM/spike/queue.sh $PLAN >> $LOG 2>&1
rc=$?
kill $MON 2>/dev/null
podman stop -t 10 $CTR > /dev/null 2>&1; podman rm -f $CTR > /dev/null 2>&1
log "queue done rc=$rc"; echo "rc=$rc" > $S/done/q5153_$CTR
