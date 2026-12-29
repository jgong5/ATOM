#!/bin/bash
# watch.sh STEP NODE LEASE JOB VER BUDGET_MIN [SOCK]: on g27, once a lease LEASE (Slurm job JOB) on mi355-gpu-NODE is
# granted, jgong5/ATOM#6597's STEP there (node/drive.sh from ~/agent_team/s6597/VER), watched to its end; after the
# batch S vs T0's run_bst.sh (v5.15.1), cut to this spike.
#   CPUs: the job's own (~/agent_team/s5758/aac/lease_cpus.py), cut into lanes by lanes.py. A whole node (0-127 and
#   128-255) is a lease shared with another task (ctrix's): SOCK (0 or 1) names ours and the lease is NOT released
#   here. Any other grant is ours alone, lanes from its own CPU list (lane A its first 16 cores, lane B the next 16),
#   and it is released by id at the end. Either way the start gate and the void line read the whole socket the lanes
#   sit on (SOCKCPUS), every load there counted.
#   BUDGET_MIN: no run starts that cannot end within it; the lanes are stopped 50 min after it (HARD), and never later
#   than 10 min before the job's Slurm EndTime. The driver runs pinned to our housekeeping CPUs.
# Before the launch: other users' processes pinned into our CPUs refuse (drive.sh too). Every minute: the driver's
# end file, whether the node answers (a look without NODE_OK is never read as clean), `agp mine` (YIELD: the stop
# file, the lanes end at their run's end). "launched (已起跑)" is logged only once every lane's container is up. At the
# end: every xingjche_6597_* container removed and `podman ps -a` checked clean of them (no other container is
# touched; after a driver refused by the node's driver lock, none: they are the running step's), results fetched to
# scratch/6597/results/STEP, then the lease released by id (own lease) or reported (shared). After a refusal the lease
# is released only when no other live watch.sh here names it; else it is kept and watch.sh exits 10 (by hand).
# OTHER_CTR / OTHER_STATE name the other socket's task's run state (node/other.sh): while it has a run up, this step
# compiles, smoke-runs and copies nothing (ctrix, 12-29); our own state is xingjche_6597_A/B running and L/cur_<LANE>.
# Lines that need a person go to the owner inbox. Every remote command carries its own timeout. Node 43 is refused.
# SETTLE (retime44.sh: the re-time's suffix; ctrix, 12-30 01:16): once the driver has ended "done", before finish()
# fetches the results and releases the lease, node/retime_cmp.py RES SETTLE --own on the lanes' primaries (A_CPUS and
# B_CPUS, idle by then; siblings left idle), nice 10, one thread (no ionice: 44's NVMe scheduler is none): beside the
# other socket's timing as the lanes' posts were, reading at most each re-timed run's step table once, one file at a
# time (retime_cmp.py). It writes RES/retime_cmp_SETTLE.json and its SETTLED line ("settle:" lines here). At most 30
# min, and 5 min before the job's end; a retime_cmp --own left after it is stopped; it never holds back the release.
set -u
STEP=${1:?step} NODE=${2:?node} LEASE=${3:?lease} JOB=${4:?job} VER=${5:?version} BUDGET=${6:?budget minutes} SOCK=${7:-}
KEEP=  # set only by a driver refusal below, never from the environment (it skips the container cleanup)
O=/share_nfs/xingjche/agent_team/setup/onaac.sh R=/shared/amdgpu/home/xingjche_qle/agent_team/s6597 H=$(cd "$(dirname "$0")" && pwd)
D=/share_nfs/xingjche/agent_team/scratch/6597 INBOX=${INBOX:-/share_nfs/xingjche/agent_team/owner_inbox.md}
L=/media/NVME/var/tmp/xingjche_qle/s6597/$STEP
mkdir -p "$D/logs" "$D/results"; LOG=$D/logs/$STEP.log
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
on() { $O "$NODE" timeout "${2:-120}" bash -c "$1"; }
inbox() { echo "$(TZ=Asia/Shanghai date '+%m-%d %H:%M') 北京时间 | #6597 | $1 | gpu-$NODE $LEASE/$JOB: $2 | 0 h" >> "$INBOX"; }
[ "$NODE" != 43 ] || { log "node 43 stalls (owner 12-25): refused"; exit 2; }
read -r PRI SIB < <($O login python3 -B -I "$R/../s5758/aac/lease_cpus.py" "$JOB")
log "$STEP on mi355-gpu-$NODE, lease $LEASE job $JOB: CPUs $PRI, siblings $SIB"
lanes=$(python3 -B -I "$H/lanes.py" "$PRI" "$SIB" "$STEP" "$SOCK"); rc=$?
[ $rc = 0 ] || { log "lanes: ${lanes#REFUSE: }"; exit 2; }
eval "$lanes"
log "lanes: A $A_CPUS ($A_SIBS idle)${B_CPUS:+, B $B_CPUS ($B_SIBS idle)}, ours $OURS, memory node $MEMNODE, shared lease $SHARED"
# HARD is bound by the job's end: Slurm's EndTime less 10 min (ctrix, 12-29), so the lanes stop and their containers are
# removed before the job ends; STOPAT, the last moment a run may end by its estimate, 10 min before HARD at the latest
END=$($O login bash -c "date -d \"\$(scontrol show job $JOB | grep -oE 'EndTime=[^ ]+' | cut -d= -f2)\" +%s" 2> /dev/null)
[[ ${END:-} =~ ^[0-9]+$ ]] || { log "job $JOB's EndTime not read: refused"; exit 2; }
now=$(date +%s); HARD=$(( now + (BUDGET + 50) * 60 )); [ $HARD -le $((END - 600)) ] || HARD=$((END - 600))
STOPAT=$(( now + BUDGET * 60 )); [ $STOPAT -le $((HARD - 600)) ] || STOPAT=$((HARD - 600))
log "job $JOB ends $(date -u -d @$END +%FT%TZ): hard stop $(date -u -d @$HARD +%FT%TZ), runs end by $(date -u -d @$STOPAT +%FT%TZ)"
[ $((STOPAT - now)) -ge 900 ] || { log "under 15 min before the job's end allows no run: refused"; exit 2; }
lease_state() { local m; m=$($O agp mine 2>&1) || { echo unknown; return; }; echo "$m" | grep -qE "^ *$LEASE " && echo here || echo gone; }
ours() {  # this spike's containers, or PODMAN_ERROR and our lane processes; NODE_UNREACHABLE when the node did not answer
  # (each look inside its own timeout, the answer whole only with its last line LOOK_END: one cut short by on's
  # timeout or a dropped ssh is no answer, never "clean")
  local x; x=$(on "echo NODE_OK; if out=\$(timeout 60 podman ps -a --format '{{.Names}}' 2>&1); then echo \"\$out\" | grep -E '^xingjche_6597_' || true; else echo PODMAN_ERROR; timeout 20 ps -u \$USER -o pid=,args= | grep -E '[x]ingjche_6597_|[s]6597_.*/node/(lane|drive)\.sh' || true; fi; echo LOOK_END")
  if [ "$(echo "$x" | head -1)" = NODE_OK ] && [ "$(echo "$x" | tail -1)" = LOOK_END ]; then echo "$x" | sed '1d;$d'; else echo NODE_UNREACHABLE; fi
}
others() {  # live watch.sh processes here that name this NODE and LEASE, but this one, its descendants (subshells)
  # and its ancestors (a wrapper's command line carries the same words): "none", or what was found, or that ps failed
  local o anc=" " p=$$
  while [ -n "$p" ] && [ "$p" -gt 1 ]; do anc="$anc$p "; p=$(awk '/^PPid:/ {print $2}' /proc/$p/status 2> /dev/null); done
  o=$(ps -e -o pid=,ppid=,args=) || { echo "ps failed"; return; }
  o=$(echo "$o" | awk -v a="$anc" -v me=$$ -v re="watch[.]sh [a-z]+ $NODE $LEASE( |\$)" '{pp[$1] = $2; l[$1] = $0}
    END {for (p in l) if (l[p] ~ re && !index(a, " " p " ")) {q = p; d = 0; while (!d && (q in pp) && q > 1) {q = pp[q]; d = q == me}; if (!d) print l[p]}}')
  [ -z "$o" ] && echo none || echo "another watch.sh names it: $(echo "$o" | awk '{$2 = ""; print}' | cut -c1-160 | tr '\n' ';')"
}
finish() {  # NOTE; KEEP=1 (the driver refused: another #6597 step holds the node's driver lock, so every
  # xingjche_6597_* container there is that step's): none removed, no results fetched, and the lease released only
  # when no other live watch.sh here names it (others), else kept and exit 10 (by hand)
  local left i out rc o
  if [ -n "$KEEP" ]; then
    log "driver refused: the node's xingjche_6597_* containers are the running step's, none removed"
    o=$(others)  # the step that holds the lock may run under this very lease (a second watch.sh for it)
    [ "$o" = none ] || { log "lease $LEASE NOT released ($o): by hand"; inbox "$STEP 的驱动被拒" "租约 $LEASE 未还：$o"; exit 10; }
  else
    left=$(ours)
    for i in 1 2 3; do [ "$left" = NODE_UNREACHABLE ] || break; sleep 20; left=$(ours); done
    if [ "$left" = NODE_UNREACHABLE ]; then
      log "the node does not answer: our containers NOT verified; lease $LEASE NOT released"; inbox "$STEP 结束但节点不回应" "xingjche_6597_* 容器未能核实，租约未还"; exit 9
    fi
    if [ "$(echo "$left" | head -1)" = PODMAN_ERROR ]; then
      log "podman errors on the node; ps shows: $(echo "$left" | tail -n +2 | tr '\n' '|'); lease $LEASE NOT released"; inbox "$STEP 结束时 podman 出错" "未核实容器，租约未还"; exit 9
    fi
    [ -z "$left" ] || { on "for x in $(echo $left); do podman rm -f -t 20 \$x; done > /dev/null 2>&1" 300; left=$(ours); }
    [ -z "$left" ] || { log "containers still there: $left; lease $LEASE NOT released"; inbox "$STEP 结束后容器未清" "$left"; exit 9; }
    log "podman ps -a: no xingjche_6597_ container left"
    $O get "$R/results/$STEP" "$D/results/$STEP" && log "results fetched to $D/results/$STEP"
  fi
  if [ $SHARED = 1 ]; then
    log "shared lease $LEASE not released (its other socket's task may run): $1"
    inbox "#6597 $STEP 已结束，容器已清" "共享租约 $LEASE 未还（另一 socket 的任务可能仍在跑）：$1"; return
  fi
  out=$($O agp release "$LEASE" --note "$1" 2>&1); rc=$?
  echo "$out" | tee -a "$LOG"
  if [ $rc != 0 ] || ! echo "$out" | grep -q "^released $LEASE "; then
    log "RELEASE FAILED (not retried), lease $LEASE ($(lease_state) per agp mine), rc $rc"
    inbox "$STEP 结束后还租约失败" "agp release $LEASE 原样输出（rc $rc）：$(echo "$out" | tr '\n|' ' /' | cut -c1-600)"; exit 9
  fi
  log "released $LEASE: $1"
}
settle() {
  local t
  t=$((END - $(date +%s) - 300)); [ $t -le 1800 ] || t=1800
  [ $t -ge 120 ] || { log "settle: under 2 min before the job's end: not run (settle44.sh is the fallback)"; return; }
  log "settle: retime_cmp.py $SETTLE --own on CPUs $A_CPUS${B_CPUS:+,$B_CPUS}, at most $t s"
  on "cd /tmp && taskset -c $A_CPUS${B_CPUS:+,$B_CPUS} nice -n 10 env PYTHONDONTWRITEBYTECODE=1 python3 -B -I $R/$VER/node/retime_cmp.py $R/results/$STEP $SETTLE --own /media/NVME/var/tmp/\$USER/spk/4921/runs_6597 2>&1" $t |
    grep -v '^FIELDS' | while read -r l; do log "settle: $l"; done
  on "p=\$(timeout 20 pgrep -u \$(id -u) -f '[r]etime_cmp\.py .* --own '); [ -z \"\$p\" ] || { kill \$p; echo \"stopped \$p\"; }" 60 |
    while read -r l; do log "settle: left over, $l"; done
}
pins=$(on "python3 -B -I $R/$VER/node/pins.py '$A_CPUS,$A_SIBS${B_CPUS:+,$B_CPUS,$B_SIBS},$OURS'")
log "other users' processes pinned into our CPUs: $pins"
[ "$pins" = none ] || { finish "#6597 $STEP: other users' processes pinned into our CPUs; not run"; exit 3; }
env="A_CPUS=$A_CPUS A_SIBS=$A_SIBS B_CPUS=$B_CPUS B_SIBS=$B_SIBS OURS=$OURS MEMNODE=$MEMNODE SOCKCPUS=$SOCKCPUS"
for k in OTHER_CTR OTHER_STATE TREES NO_WARM TIMED_TREE TIMED_POINTS PREP_WARMED CELL SKIP_SETUP SMOKE_S STORE_TAR STORE_N STORE_DIGEST IMG CTR_MEM MINMEM_GB TE_HAS_TOKSTORE; do
  [ -n "${!k:-}" ] && env="$env $k='${!k}'"
done
pid=$(on "cd /tmp; env $env taskset -c $OURS setsid nohup bash $R/$VER/node/drive.sh $STEP $VER $STOPAT $HARD > /dev/null 2>&1 < /dev/null & echo \$!")
[[ $pid =~ ^[0-9]+$ ]] || { log "launch failed: '$pid'"; finish "#6597 $STEP: launch failed"; exit 4; }
log "driver started, setting up and checking (驱动已启动、检查中): pid $pid, runs end by $(date -u -d @$STOPAT +%FT%TZ), hard stop $(date -u -d @$HARD +%FT%TZ)"
nl=1; [ -n "$B_CPUS" ] && nl=2
launched= yielded= miss=0
while :; do
  sleep 60
  st=$(on "echo NODE_OK; for f in done fail refused.$pid; do [ -s $L/drive.\$f ] && echo END \${f%.*} \$(cat $L/drive.\$f); done; kill -0 $pid 2> /dev/null && echo ALIVE
    echo UP \$(timeout 30 podman ps --format '{{.Names}}' 2> /dev/null | grep -c '^xingjche_6597_[AB]\$') \$(for f in $L/plan_A.txt $L/plan_B.txt; do [ -s \$f ] && echo x; done | wc -l); tail -1 $L/drive.log 2> /dev/null | cut -c1-200")
  if [ "$(echo "$st" | head -1)" != NODE_OK ]; then
    [ "$(lease_state)" = gone ] && { log "lease $LEASE gone: ended from outside; containers NOT verified"; inbox "$STEP 的租约已被外部结束" "容器未能核实"; exit 8; }
    miss=$((miss + 1)); log "the node did not answer ($miss in a row)"; continue
  fi
  miss=0
  if [ -z "$launched" ]; then
    read -r nup nplan <<< "$(echo "$st" | sed -n 's/^UP //p' | head -1)"
    if [[ ${nup:-} =~ ^[0-9]+$ && ${nplan:-} =~ ^[0-9]+$ ]] && [ "$nplan" -gt 0 ] && [ "$nup" -ge "$nplan" ]; then
      launched=1; log "launched (已起跑): $nup of $nplan lanes' containers up"
    fi
  fi
  if echo "$st" | grep -q '^END '; then
    r=$(echo "$st" | grep -m1 '^END ' | cut -c5-); log "driver ended: $r"
    [ -z "${SETTLE:-}" ] || [ "${r%% *}" != done ] || settle
    [ "${r%% *}" != refused ] || KEEP=1
    finish "#6597 $STEP: $(echo "$r" | cut -c1-150)"; break
  fi
  if ! echo "$st" | grep -q '^ALIVE$'; then log "driver $pid gone without an end file: $(echo "$st" | tail -1)"; finish "#6597 $STEP: driver ended without a result"; break; fi
  if [ -z "$yielded" ] && $O agp mine 2> /dev/null | grep -E "^ *$LEASE " | grep -q YIELD; then
    yielded=1
    if [ $SHARED = 1 ]; then  # the lease's holder decides (ctrix): logged and reported, the lanes go on
      log "lease $LEASE YIELD: a shared lease, reported, lanes not stopped"; inbox "共享租约 $LEASE 被标 YIELD" "#6597 $STEP 未停，等租约持有方决定"
    else
      on "touch $L/stop"; log "lease $LEASE YIELD: stop file set, the lanes end at their run's end"
      inbox "$STEP 的租约 $LEASE 被标 YIELD" "已设停止文件，各 lane 在当前这一遍结束时停"
    fi
  fi
done
