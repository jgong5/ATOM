#!/bin/bash
# node5855.sh STAGE LANE:CPUS:SIBS:PLAN...: on an AAC node under jgong5/ATOM#5855's CPU-only lease, pinned to its CPUs
# (the Slurm job's CPU_IDs, ~/agent_team/s5758/aac/lease_cpus.py). First #5758's spike/send_floor/setup.sh lays out
# stage.sh's STAGE as tree N (default s5855) under #4921's node layout, K2's laws re-keyed to it (k2laws.sh) and its
# router built, pinned to the first lane's CPUs and siblings. Then each lane, side by side: a token-ids store copied to
# one of the lane's own (TOKSTORE): STORE_FROM's cc.token_ids (a store already warm for the lane's point, read only),
# else the node's tok5758 when present; and spike/crit_k2/PLAN run by #5758's lane.sh in
# container xingjche_5855_LANE on CPUS, its siblings SIBS idle, detached. Runs go to RUNS = B/runs_5855.
# ROUTER_FROM names a router binary built from this tree elsewhere (setup.sh's build is then skipped). MEMBIND binds
# each lane's memory to that NUMA node (numactl --membind; everything it starts inherits the policy).
# MESH_JOBS sets the router build's cargo jobs and SETUP_CPUS the CPUs setup runs on (both inherit them: rootless podman
# has no cpuset controller here, so a `podman exec` keeps its caller's CPU list).
# The store copy is hardlinks (`cp -al`): the store renames each file it writes into place, so the source's files are
# only read. Run it from a node-local copy (never from a file that may change while it runs). Log L/node5855.log.
set -u
STAGE=$1; shift
B=/media/NVME/var/tmp/$USER/spk/4921 S=/tmp/xingjche_spk L=/media/NVME/var/tmp/$USER/s5855
export N=${N:-s5855} RUNSD=5855
T=$B/tree/$N/ATOM
mkdir -p $L $B/runs_5855
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $L/node5855.log; }
[ -e $S ] || ln -s /media/NVME/var/tmp/$USER/spk $S
[ -d $B/in ] || { log "no #4921 inputs at $B/in on $(hostname -s)"; exit 1; }
first=${1#*:}; c0=${first%%:*}; rest=${first#*:}; s0=${rest%%:*}
if [ -n "${ROUTER_FROM:-}" ] && [ ! -e $B/build/atomesh_$N ]; then  # a router built from this tree elsewhere
  mkdir -p $B/build && cp "$ROUTER_FROM" $B/build/atomesh_$N.tmp && mv $B/build/atomesh_$N.tmp $B/build/atomesh_$N
  log "router from $ROUTER_FROM: $($B/build/atomesh_$N --version-verbose 2>&1 | grep -E 'Git (Commit|Status)' | tr -s ' ' | tr '\n' ' ')"
fi
if ! { [ -x $B/build/atomesh_$N ] && [ -d $T ] && [ -e $B/in_$N/laws/done ]; }; then
  # the router's cargo build takes MESH_JOBS jobs (setup.sh: 16), the whole setup SETUP_CPUS (default the first lane's)
  # and its setup container is this spike's own, not setup.sh's shared xingjche_5463_setup
  tar -xOf $STAGE/tree.tar ATOM/spike/send_floor/setup.sh \
    | sed "s/ -j 16 / -j ${MESH_JOBS:-16} /; s/CTR=xingjche_5463_setup/CTR=xingjche_5855_setup/" > $L/setup_$N.sh
  sc=${SETUP_CPUS:-$c0,$s0}
  log "setup $N from $STAGE on CPUs $sc, router build -j ${MESH_JOBS:-16}"
  N=$N LAWS=spike/send_floor/k2laws.sh K2PKG=$HOME/agent_team/k2in/perzhang_k2_m31_1p1d_inputs \
    taskset -c $sc bash $L/setup_$N.sh $STAGE > $L/setup_$N.out 2>&1
  log "setup rc=$?: $(tail -2 $L/setup_$N.out | tr '\n' ' ')"
  [ -x $B/build/atomesh_$N ] && [ -e $B/in_$N/laws/done ] || { log "setup incomplete"; exit 1; }
fi
cd /tmp
for spec in "$@"; do
  IFS=: read -r ln c s plan <<< "$spec"
  tok=$B/tok5855_$ln; rm -rf $tok; mkdir -p $tok/cc.token_ids
  src=${STORE_FROM:-$B/tok5758}/cc.token_ids
  [ -d $src ] && cp -al $src/. $tok/cc.token_ids/
  grep -v '^#' $T/spike/crit_k2/$plan > $B/runs_5855/plan_$ln.txt
  log "lane $ln on $c (siblings $s idle): $(tr '\n' ';' < $B/runs_5855/plan_$ln.txt); store $(find $tok -type f | wc -l) files from $src"
  TOKSTORE=$S/4921/tok5855_$ln/cc.token_ids setsid nohup ${MEMBIND:+numactl --membind=$MEMBIND} bash \
    $T/spike/send_floor/lane.sh xingjche_5855_$ln $c $s $S/4921/runs_5855/plan_$ln.txt > $L/lane_$ln.out 2>&1 < /dev/null &
done
# MON_CPU: mon5855.py beside the lanes on that CPU (a lane's idle sibling), each socket's busy cores, the busy cores
# on socket 0 outside the lanes and the NVMe's MB/s every 5 s, to B/runs_5855/mon.jsonl
if [ -n "${MON_CPU:-}" ]; then
  lanes=$(for spec in "$@"; do IFS=: read -r _ c s _ <<< "$spec"; printf '%s,%s,' "$c" "$s"; done)
  setsid nohup taskset -c $MON_CPU python3 -I $T/spike/crit_k2/mon5855.py $B/runs_5855/mon.jsonl "${lanes%,}" 5 \
    > $L/mon.out 2>&1 < /dev/null &
  echo $! > $L/mon.pid  # stopped by its PID once the lanes end
fi
sleep 30
log "lanes started: $(podman ps --format '{{.Names}}' | grep xingjche_5855_ | tr '\n' ' ')"
