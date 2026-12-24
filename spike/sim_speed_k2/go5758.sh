#!/bin/bash
# go5758.sh LANE CPUS SIBS MONCPUS PLAN... (env STAGE, N, RUNSD, LAWS, K2PKG; PROF=TAG): on an AAC node under the lane's
# lease. setup.sh (spike/send_floor) from STAGE unless this node has tree N; then the lane: PLAN files (spike/sim_speed_k2/)
# concatenated into RUNS/plan_LANE.txt and run by spike/send_floor/lane.sh in container xingjche_5758_LANE, detached,
# pinned to CPUS with SIBS idle. Beside it, outside the set on MONCPUS: procmon.py over the container to
# RUNS/procmon_LANE.jsonl and, for run PROF, pyspy.sh (py-spy 0.4.1 from ~/agent_team/s5758/wheels). For
# jgong5/ATOM#5758 (spike-only).
set -u
LANE=$1 CPUS=$2 SIBS=$3 MON=$4; shift 4
B=/media/NVME/var/tmp/$USER/spk/4921 S=/tmp/xingjche_spk
export N=${N:?tree name} RUNSD=${RUNSD:-5758}
R=$B/runs_$RUNSD CTR=xingjche_5758_$LANE T=$B/tree/$N/ATOM
[ -e $S ] || ln -s /media/NVME/var/tmp/$USER/spk $S
mkdir -p $R $B/tools
if ! { [ -x $B/build/atomesh_$N ] && [ -d $T ]; }; then
  mkdir -p /media/NVME/var/tmp/$USER/s5758
  tar -xOf ${STAGE:?stage}/tree.tar ATOM/spike/send_floor/setup.sh > /media/NVME/var/tmp/$USER/s5758/setup_$N.sh
  taskset -c $CPUS,$SIBS bash /media/NVME/var/tmp/$USER/s5758/setup_$N.sh $STAGE > /media/NVME/var/tmp/$USER/s5758/setup_$N.out 2>&1 ||
    { echo "setup failed: /media/NVME/var/tmp/$USER/s5758/setup_$N.out"; exit 1; }
fi
[ -x $B/tools/py-spy ] || { python3 -I -c 'import sys, zipfile; z = zipfile.ZipFile(sys.argv[1])
n = next(x for x in z.namelist() if x.endswith("/scripts/py-spy")); open(sys.argv[2], "wb").write(z.read(n))' \
  $HOME/agent_team/s5758/wheels/py_spy-0.4.1-*.whl $B/tools/py-spy && chmod +x $B/tools/py-spy; }
P=$R/plan_$LANE.txt; : > $P
for f in "$@"; do grep -v '^#' $T/spike/sim_speed_k2/$f >> $P || exit 1; done
cat $P
cd /tmp
setsid nohup bash $T/spike/send_floor/lane.sh $CTR $CPUS $SIBS $S/4921/runs_$RUNSD/plan_$LANE.txt > /dev/null 2>&1 < /dev/null &
for _ in $(seq 60); do podman container exists $CTR && [ "$(podman inspect -f '{{.State.Running}}' $CTR)" = true ] && break; sleep 5; done
setsid nohup taskset -c $MON python3 -I $T/spike/sim_speed_k2/procmon.py $R/procmon_$LANE.jsonl $CTR 2 > $R/procmon_$LANE.err 2>&1 < /dev/null &
[ -n "${PROF:-}" ] && setsid nohup taskset -c $MON bash $T/spike/sim_speed_k2/pyspy.sh $CTR $S/4921/runs_$RUNSD/$PROF \
  $R/procmon_$LANE.jsonl $S/4921/tools/py-spy > $R/pyspy_$PROF.log 2>&1 < /dev/null &
sleep 15; tail -2 $R/lane_$CTR.log
