#!/bin/bash
# drive.sh STEP VER STOPAT HARD: on an AAC node, one step of jgong5/ATOM#6597, detached (watch.sh starts it). Started
# from ~/agent_team/s6597/VER/node (put.sh's, never rewritten), it copies VER to the node (B/s6597_VER, checked by its
# MD5SUMS) and runs from there. STOPAT (epoch s): no run starts that cannot end before it; HARD: the lanes are stopped
# and their containers removed. Steps:
#   setup  setup.sh alone for TREES: trees, routers and, once the package is imported, its copy and laws (the node-side
#          step of a package that lands after timing started: run it between the other socket's runs, OTHER_*);
#   prep   one lane, untimed: a smoke run (SMOKE_S graded seconds) on each tree in TREES, then, on a tree with the
#          token-ids store, a warm run of c1, c16 and c64 into the lane's store, saved as ~/agent_team/s6597/prep/
#          tok6597.tar with its file count and path+size digest (tok6597.txt) for the timed step;
#   timed  two lanes on one socket: plans/timed_<TIMED_TREE>.txt (default hpsnp0; split.py's where there is none),
#          lane B's c1 first when its plan starts with it, lane A once c1 has run with rc 0; every timed run under
#          rules.py; before the lanes start, the socket outside them must show at most 0.5 busy cores over 30 s
#          (#5824's chain_lane.sh look), retried every 30 s for 10 min, and no other user's process may be pinned into
#          them (pins.py); every timed run looks again before it starts (lane.sh);
#   trace  one lane a plan line, untimed: the traced runs table.py --trace-plan wrote to ~/agent_team/s6597/plans/trace.txt.
#   idt    the same dealing (lanes A, B, A, ...), untimed, of a plan of this VER, plans/IDT_PLAN (default idt.txt; a name
#          idt*.txt): c140's identity reruns, the old tree and the new side by side (ctrix, 12-30 04:50).
#   tasks  path A's timing (ctrix, 12-30 11:10): one lane on this socket, lane T<TASK_JOB> (node/claim_lane.sh), claims
#          the timed tasks of plans/TASKS (a name tasks*.txt) one at a time, a plan every socket that runs at once
#          shares (claims on AAC home); each task's verdicts by node/task_verdict.py. Everything of this step is the
#          job's own: L (s6597/tasks_<TASK_JOB>), the driver lock, the lane's container xingjche_6597_T<TASK_JOB> and
#          store; another socket's driver of the same node runs beside it. Gated and imaged as timed.
# Environment (watch.sh): A_CPUS A_SIBS [B_CPUS B_SIBS] OURS MEMNODE SOCKCPUS; TREES (prep, default "hpsnp0 hpsnpT";
# NO_WARM=1: smokes only);
# OTHER_CTR / OTHER_STATE (node/other.sh: the other socket's task's run state, waited on before setup and every
# untimed run); CELL (default HPP; K2P smokes the flow on #5824's s5758a with K2's inputs, SKIP_SETUP=1); IMG; CTR_MEM (default 200g);
# MINMEM_GB (default 450 for timed, 220 else); STORE_TAR, STORE_N, STORE_DIGEST (setup.sh). Writes L (the node's
# /media/NVME/var/tmp/xingjche_qle/s6597/STEP): drive.log, plan_<LANE>.txt, lane logs, and drive.done ("rc summary")
# or drive.fail at its end, or drive.refused.<its pid> when another step holds the node's driver lock (a file of its
# own: a refused driver of the same step never ends the running one's watch); results in
# ~/agent_team/s6597/results/STEP (RES), with table.txt.
set -u
STEP=${1:?step} VER=${2:?version} STOPAT=${3:?stopat} HARD=${4:?hard}
U=/media/NVME/var/tmp/$USER B=/media/NVME/var/tmp/$USER/spk/4921 H=$HOME/agent_team/s6597
L=$U/s6597/$STEP RES=$H/results/$STEP V=$B/s6597_$VER
[ "$STEP" != tasks ] || L=$U/s6597/tasks_${TASK_JOB:?TASK_JOB (watch.sh sets it)}
MYCTR='^xingjche_6597_'; [ "$STEP" != tasks ] || MYCTR="^xingjche_6597_(T${TASK_JOB}|setup_T${TASK_JOB}_.*)\$"
# idt may share its socket (a one-card traced run): its own lanes, its own setup's (SETUP_TAG D<job>) and its image check's
[ "$STEP" != idt ] || MYCTR="^xingjche_6597_([AB]|setup_D${DRIVE_JOB:-none}_.*|imgchk_drive.*)\$"  # the containers this driver may remove
mkdir -p "$L" "$RES"
log() { echo "$(date -u +%FT%TZ) drive: $*" >> "$L/drive.log"; }
finish() { echo "$1 $2" > "$L/drive.$([ "$1" = 0 ] && echo done || echo fail)"; log "end rc=$1: $2"; exit "$1"; }
exec 9> "$U/s6597/.lock_drive${TASK_JOB:+_$TASK_JOB}"
flock -n 9 || { echo "another #6597 step holds the node's driver lock" > "$L/drive.refused.$$"; exit 11; }
rm -f "$L/drive.done" "$L/drive.fail" "$L/drive.refused" "$L/stop"
exec 7> "$U/s6597/.lock_ver_$VER"  # as ident.sh: one copy of VER at a time on the node
flock -w 600 7 || finish 12 "copy lock of $VER held 10 min"
if [ ! -d "$V" ]; then
  cp -a "$H/$VER" "$V.part" && (cd "$V.part" && md5sum --quiet -c MD5SUMS) && mv "$V.part" "$V" || finish 12 "copying $H/$VER failed its MD5SUMS"
fi
flock -u 7; exec 7>&-
(cd "$V" && md5sum --quiet -c MD5SUMS) || finish 12 "$V fails its MD5SUMS"
log "step $STEP, scripts $V ($(cat "$V/spike_head")), stop $(date -u -d @"$STOPAT" +%FT%TZ), hard $(date -u -d @"$HARD" +%FT%TZ)"
export L V RES STOPAT HARD IMG="${IMG:-localhost/xingjche_6597:aiter_c2f06e016}" CTR_MEM="${CTR_MEM:-200g}" CELL="${CELL:-HPP}"
export CTR_MEM_STRICT=1
want=$(python3 -B -I -c 'import sys; sys.path.insert(0, sys.argv[1]); import rules; print(rules.IMAGE_ID)' "$V")
[ -n "$want" ] || finish 16 "rules.IMAGE_ID not read"  # an empty want would equal an empty have (no answer)
have=$(timeout 60 podman image inspect -f '{{.Id}}' "$IMG" 2> /dev/null | cut -c1-12)  # no answer in 60 s reads as another id, refused below
if [ "$have" != "$want" ]; then  # ctrix, 12-30 00:42: another node builds its own image, accepted by content, untimed only
  [ "$STEP" != timed ] && [ "$STEP" != tasks ] || finish 16 "image $IMG has id '${have:-none}', not $want: refused (a timed step runs in gpu-44's image alone)"
  chk=$(bash "$V/node/img6597.sh" "${OURS:?}" "drive$$" check 2>&1 | tail -1)
  [[ $chk == "image "*" ok:"* ]] || finish 16 "image $IMG has id '${have:-none}', not $want, and fails the content check: $chk"
  log "image $IMG, id $have, not $want: accepted by content for the untimed step $STEP ($chk)"
fi
log "image $IMG, id $have"  # ctr.sh refuses a container whose --memory cannot be set (owner, 12-28: every container a limit)
: "${A_CPUS:?}" "${A_SIBS:?}" "${OURS:?}" "${MEMNODE:?}"
min=${MINMEM_GB:-$([ "$STEP" = timed ] || [ "$STEP" = tasks ] && echo 450 || echo 220)}
mem=$(awk '/MemAvailable/ {printf "%d", $2 / 1048576}' /proc/meminfo)
log "memory: MemAvailable $mem GB (refused under $min), each container --memory $CTR_MEM"
[ "$mem" -ge "$min" ] || finish 13 "MemAvailable $mem GB, under $min"
tag() { python3 -B -I -c 'import sys; sys.path.insert(0, sys.argv[1]); from table import tag; print(tag(sys.argv[2], sys.argv[3]))' "$V" "$1" "$2"; }
: > "$L/plan_A.txt"; : > "$L/plan_B.txt"
case $STEP in
  setup)
    TREES=${TREES:-hpsnp0 hpsnpT} ;;
  prep)
    TREES=${TREES:-hpsnp0 hpsnpT}
    for t in $TREES; do
      k=smk0; [[ $t == *T ]] && k=smkT
      echo "smoke c1 $t $(tag c1 $k) 3600" >> "$L/plan_A.txt"
    done
    for t in $TREES; do
      [[ $t == *T ]] || [ -n "${NO_WARM:-}" ] && continue
      for p in c1 c16 c64; do echo "warm $p $t $(tag $p warm) $((2 * $(awk -v p=$p '$1 == p {print $2}' "$V/est.tsv") * 60))" >> "$L/plan_A.txt"; done
    done ;;
  timed)  # the committed plan for the tree (plans/timed_<tree>.txt), else split.py's; TIMED_POINTS ("c256 c64"): those
    # points' lines alone, in the plan's lanes and order (a rerun of points another tree's runs left void)
    TREES=${TIMED_TREE:-hpsnp0}
    { if [ -s "$V/plans/timed_$TREES.txt" ]; then grep -v '^#' "$V/plans/timed_$TREES.txt"; else python3 -B -I "$V/split.py" "$TREES" 2>> "$L/drive.log"; fi; } |
      while read -r ln kind point rest; do
        [ -n "$ln" ] || continue
        [ -z "${TIMED_POINTS:-}" ] || [[ " $TIMED_POINTS " == *" $point "* ]] || continue
        echo "$kind $point $rest" >> "$L/plan_$ln.txt"
      done ;;
  trace | idt)
    P=$H/plans/trace.txt
    if [ "$STEP" = idt ]; then
      P=$V/plans/${IDT_PLAN:-idt.txt}
      [[ ${IDT_PLAN:-idt.txt} =~ ^idt[a-z0-9_]*\.txt$ && -s $P ]] || finish 2 "IDT_PLAN '${IDT_PLAN:-}' is not an idt*.txt plan of $V/plans"
    fi
    i=0; while read -r line; do [[ -z $line || $line == \#* ]] && continue
      ln=A; [ -n "${B_CPUS:-}" ] && [ $((i % 2)) = 1 ] && ln=B; echo "$line" >> "$L/plan_$ln.txt"; i=$((i + 1)); done < "$P"
    TREES=$(awk '{print $3}' "$L"/plan_*.txt | sort -u | tr '\n' ' ') ;;
  tasks)
    P=$V/plans/${TASKS:-tasks_2.txt}
    [[ ${TASKS:-tasks_2.txt} =~ ^tasks[a-z0-9_]*\.txt$ && -s $P ]] || finish 2 "TASKS '${TASKS:-}' is not a tasks*.txt plan of $V/plans"
    cp "$P" "$L/tasks.txt"; echo "claims from $L/tasks.txt" > "$L/plan_A.txt"
    TREES=$(awk '!/^#/ && NF {print $3}' "$P" | sort -u | tr '\n' ' ') ;;
  *) finish 2 "step setup, prep, timed, trace, idt or tasks" ;;
esac
log "plans: A $(grep -c . "$L/plan_A.txt") runs, B $(grep -c . "$L/plan_B.txt") runs; trees $TREES"
[ -n "${B_CPUS:-}" ] || [ ! -s "$L/plan_B.txt" ] || finish 2 "plan B without lane B's CPUs"
SETUP_CPUS=$A_CPUS${B_CPUS:+,$B_CPUS}
. "$V/node/other.sh"  # other_wait: no compile, smoke run or large copy while the other socket's task has a run up
if [ -z "${SKIP_SETUP:-}" ]; then  # setup never starts, nor runs, past HARD (the job's end less 10 min)
  other_wait "setup" || finish 17 "setup not started: HARD reached while waiting"
  left=$((HARD - $(date +%s)))
  [ $left -gt 60 ] || finish 17 "setup not started: $left s to HARD"
  SETUP_TAG=${TASK_JOB:+T$TASK_JOB}${DRIVE_JOB:+D$DRIVE_JOB} timeout "$left" taskset -c "$SETUP_CPUS" nice -n 10 bash "$V/node/setup.sh" "$TREES" "$SETUP_CPUS" >> "$L/drive.log" 2>&1 ||
    finish 20 "setup failed or was stopped at HARD (drive.log)"
fi
[ "$STEP" != setup ] || finish 0 "step setup: trees $TREES laid out, routers built$([ -d "$H/hppkg" ] && echo ", laws keyed" || echo "; laws wait for the package")"
. "$V/node/treekey.sh"
for t in $TREES; do  # a node tree whose in-container files differ from these scripts' refuses, each difference listed
  [ ! -s "$B/tree/$t/tree.env" ] && continue
  dd=$(tree_diff "$B/tree/$t" "$V")
  [ -z "$dd" ] || finish 15 "tree $t (staged at spike head $(cat "$B/tree/$t/spike_head")) differs from the scripts ($(cat "$V/spike_head")) inside the container: $(echo "$dd" | tr '\n' ';')"
  log "tree $t: staged at spike head $(cat "$B/tree/$t/spike_head"), its in-container files are the scripts' ($(cat "$V/spike_head"))"
done
MINE=$A_CPUS,$A_SIBS${B_CPUS:+,$B_CPUS,$B_SIBS},$OURS
pins=$(python3 -B -I "$V/node/pins.py" "$MINE")
log "other users' processes pinned into our CPUs: $pins"
[ "$pins" = none ] || finish 14 "other users' processes pinned into our CPUs: $pins"
if [ "$STEP" = timed ] || [ "$STEP" = tasks ]; then
  t0=$(date +%s)
  while :; do
    q=$(python3 -B -I "$V/node/quiet.py" "${SOCKCPUS:?}" "$MINE" 30)
    log "socket $SOCKCPUS outside our lanes: $q busy cores over 30 s"
    python3 -B -I -c 'import sys; sys.exit(float(sys.argv[1]) > 0.5)' "$q" && break
    [ $(($(date +%s) - t0)) -lt 600 ] || finish 14 "the socket outside our lanes stayed over 0.5 busy cores for 10 min (last $q)"
    sleep 30
  done
fi
nm=; command -v numactl > /dev/null && nm="numactl --membind=$MEMNODE"
log "memory binding: ${nm:-none (no numactl): first touch from the pinned CPUs}"
pids=()
start() {  # LANE CPUS SIBS OTHER
  [ -s "$L/plan_$1.txt" ] || return 0
  # its own session (setsid execs in place: $! is the lane's process group), the driver's lock fd closed; a lane with
  # no other lane passes OURS as contend_bst.py's OTHER, so that figure is our housekeeping and nothing is subtracted
  if [ "$STEP" = tasks ]; then  # lane T<job>, alone on the socket: no other lane of ours beside it
    OTHER_SAME=0 SOCKCPUS=${SOCKCPUS:-} MINE=$MINE TASK_JOB=$TASK_JOB \
      setsid $nm bash "$V/node/claim_lane.sh" "T$TASK_JOB" "$2" "$3" "$OURS" "$OURS" "$L/tasks.txt" > "$L/lane_$1.out" 2>&1 < /dev/null 9>&- &
  else
  OTHER_SAME=$([ -n "$4" ] && echo 1 || echo 0) SOCKCPUS=${SOCKCPUS:-} MINE=$MINE \
    setsid $nm bash "$V/node/lane.sh" "$1" "$2" "$3" "${4:-$OURS}" "$OURS" "$L/plan_$1.txt" > "$L/lane_$1.out" 2>&1 < /dev/null 9>&- &
  fi
  pids+=($!); echo $! > "$L/lane_$1.pid"; log "lane $1 pid $!: CPUs $2, siblings $3"
}
first=$(grep -v '^#' "$L/plan_B.txt" 2> /dev/null | head -1 | awk '{print $4}')
if [ -n "${B_CPUS:-}" ] && [[ $first == HP_c001_* ]] && [ -s "$L/plan_A.txt" ]; then  # HP_c001_time, or a re-time's HP_c001_spd1
  # c1 first, the launcher's smoke (ctrix, 12-29): lane A starts once lane B's c1 has posted with rc 0
  start B "$B_CPUS" "$B_SIBS" "$A_CPUS,$A_SIBS"
  until [ -s "$RES/$first/post.json" ] || ! kill -0 "${pids[0]}" 2> /dev/null; do
    [ "$(date +%s)" -lt "$HARD" ] || break; sleep 20
  done
  if python3 -B -I -c 'import json, sys; sys.exit(json.load(open(sys.argv[1]))["rc"] != [0, 0])' "$RES/$first/post.json" 2> /dev/null; then
    log "c1 ran with rc 0: lane A starts"
    start A "$A_CPUS" "$A_SIBS" "$B_CPUS,$B_SIBS"
  else
    touch "$L/stop"
    log "c1 did not run (no post, or rc not 0): lane A not started, the stop file set; serve.log's tail: $(tail -5 "$B/runs_6597/$first/serve.log" 2> /dev/null | tr '\n' '|' | cut -c1-600)"
  fi
else
  start A "$A_CPUS" "$A_SIBS" "${B_CPUS:+$B_CPUS,$B_SIBS}"
  [ -n "${B_CPUS:-}" ] && [ "$STEP" != tasks ] && start B "$B_CPUS" "$B_SIBS" "$A_CPUS,$A_SIBS"
fi
fail=0
for p in "${pids[@]}"; do
  while kill -0 "$p" 2> /dev/null; do
    if [ "$(date +%s)" -ge "$HARD" ]; then
      log "HARD stop: lanes stopped"; touch "$L/stop"
      for q in "${pids[@]}"; do grep -qE '(lane|claim_lane)\.sh' /proc/$q/cmdline 2> /dev/null && kill -TERM -- -"$q" 2> /dev/null; done
      for c in $(timeout 60 podman ps -a --format '{{.Names}}' | grep -E "$MYCTR"); do podman rm -f -t 10 "$c" > /dev/null 2>&1; done
      fail=1; break 2
    fi
    sleep 20
  done
  wait "$p" || fail=1
done
sha=$(git -C "$B/tree/${TREES%% *}/ATOM" rev-parse HEAD 2> /dev/null)
[ "$STEP" = tasks ] || python3 -B -I "$V/table.py" --sha "$sha" "$RES" > "$RES/table.txt" 2>&1  # tasks: each task's verdict6597.json
[ "$STEP" = trace ] && python3 -B -I "$V/table.py" --sha "$sha" --shares "$H/results/timed" "$RES" > "$RES/shares.txt" 2>&1
if [ "$STEP" = prep ] && [ $fail = 0 ] && [ -d "$B/tok_6597_A/cc.token_ids" ]; then
  mkdir -p "$H/prep"
  other_wait "the store's copy to AAC home" || finish 17 "the store's copy not started: HARD reached"
  tar -C "$B/tok_6597_A" -cf "$H/prep/tok6597.tar.part" cc.token_ids warmed.txt && mv "$H/prep/tok6597.tar.part" "$H/prep/tok6597.tar"
  python3 -B -I - "$B/tok_6597_A/cc.token_ids" > "$H/prep/tok6597.txt" <<'PY'
import hashlib, os, sys
root, rows = sys.argv[1], []
for d, _, fs in os.walk(root):
    for f in fs:
        p = os.path.join(d, f)
        if os.path.isfile(p) and not os.path.islink(p):
            rows.append(f"{os.path.relpath(p, root)}\t{os.path.getsize(p)}\n")
rows.sort()
print(f"STORE_N={len(rows)} STORE_DIGEST={hashlib.sha256(''.join(rows).encode()).hexdigest()}")
PY
  log "store saved: $H/prep/tok6597.tar, $(cat "$H/prep/tok6597.txt")"
fi
o=$(timeout 60 podman ps -a --format '{{.Names}}' 2>&1) && left=$(echo "$o" | grep -E "$MYCTR" | tr '\n' ' ') || left="not read: podman ps failed"
[ -z "$left" ] || log "containers left: $left"
finish $fail "step $STEP: lanes $([ $fail = 0 ] && echo ended || echo failed); $(grep -c . "$RES/table.txt" 2> /dev/null) table lines; containers left: ${left:-none}"
