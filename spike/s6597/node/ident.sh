#!/bin/bash
# ident.sh MODE JOB CPUS SIBS VER [STOPAT]: jgong5/ATOM#6597's identity check on an AAC node under the 1-card lease of
# Slurm job JOB (id6597.sh starts it detached, from ~/agent_team/s6597/VER/node; it copies VER to the node as
# drive.sh does, B/s6597_VER checked by its MD5SUMS, and runs from there). Untimed: nothing here is timed or a
# real/sim ratio (gpu-43 stalls the node). Several leases may run it at once, on one node or several: each has its
# own container names (xingjche_6597_I<JOB>, xingjche_6597_t<JOB>, xingjche_6597_imgbuild_<JOB>) and its own ctl dir
# U/s6597/ident/<JOB>; a work item is claimed by mkdir of ~/agent_team/s6597/ident_claims/<TAG> (AAC home: every node
# sees it).
#   prep  the image (node/img6597.sh: built as ctrix built it where absent, checked: aiter c2f06e016, composable_kernel
#         f93c029e09, torch 2.10.0, threadpoolctl); the trees TREES (default hpsnp0 hpsnp1 hpsnpx hpsnpy hpsnpw) by
#         node/setup.sh (routers, laws; the node's setup lock); the ported tests and the clock tests on the image
#         over tree hpsnp1, once more with `ClockAuthority._due` checked against `_lbts` at every call. Writes
#         RES/prep_<JOB>/ and "PREP_OK" or "PREP_FAIL <why>" as its last line.
#   identity  plans/ident.txt's items in order (c1 on the old tree twice and the new twice, then c16 under STOP_CHECK on
#         the new tree, the old c16, then the drop order's conditional runs); c256check plans/ident_c256.txt's c256
#         slice under STOP_CHECK (SLICE_S graded seconds, default 300: into the window), for a second card. Each first
#         ensures the image and its plan's trees (setup.sh skips what exists; the node's setup lock), then runs its
#         items, each by node/lane.sh (kind ident: a whole untimed run; slice: SLICE_S
#         graded seconds) on lane I<JOB> (CPUS, SIBS), an item whose COND (node/ident_cmp.py's: always, if_H_fail,
#         if_X_fail, if_SC_fail) does not hold skipped, one whose COND waits on another lease's run waited for. After
#         each run ident_cmp.py judges all done runs into RES/verdict.txt; OLD_REPEAT_DIFF, NEW_VS_OLD_DIFF,
#         STOP_CHECK lines are logged as they appear. The stop file U/s6597/ident/<JOB>/stop (a YIELD) ends it at the
#         run's end; no run starts unless its estimate ends before STOPAT (the job's end less 15 min).
#   clean this job's containers removed, and where this job's setup.sh was cut short (U/s6597/ident/<JOB>/setup.running,
#         which setup.sh writes once it holds the node's setup lock (SETUP_MARK): the lock was this job's) the setup's own
#         containers too (xingjche_6597_setup_I<JOB>_*, SETUP_TAG: never another driver's); prints those left of this job's
#         (none: "CLEAN"); id6597.sh kills ident.sh's process
#         group (a setsid leader: setup.sh, lane.sh, podman exec) first.
# Log U/s6597/ident/<JOB>/MODE.log; MODE.end holds "rc summary" at the end.
set -u
MODE=${1:?mode} JOB=${2:?job} CPUS=${3:-} SIBS=${4:-} VER=${5:-} STOPAT=${6:-}
U=/media/NVME/var/tmp/$USER B=/media/NVME/var/tmp/$USER/spk/4921 S=/tmp/xingjche_spk H=$HOME/agent_team/s6597
I=$U/s6597/ident/$JOB RES=$H/results/ident CL=$H/ident_claims RUNS=$B/runs_6597
IMG=${IMG:-localhost/xingjche_6597:aiter_c2f06e016} CTR=xingjche_6597_I$JOB TCTR=xingjche_6597_t$JOB
mkdir -p "$I" "$RES" "$CL"
LOG=$I/$MODE.log
log() { echo "$(date -u +%FT%TZ) ident: $*" >> "$LOG"; }
finish() { echo "$1 $2" > "$I/$MODE.end"; log "end rc=$1: $2"; exit "$1"; }
if [ "$MODE" = clean ]; then
  for c in "$CTR" "$TCTR" "xingjche_6597_imgbuild_$JOB"; do podman rm -f -t 20 "$c" > /dev/null 2>&1; done
  if [ -e "$I/setup.running" ]; then
    for c in $(timeout 60 podman ps -a --format '{{.Names}}' | grep -E "^xingjche_6597_setup_I${JOB}_"); do podman rm -f -t 20 "$c" > /dev/null 2>&1; done
    rm -f "$I/setup.running"
  fi
  if o=$(timeout 60 podman ps -a --format '{{.Names}}' 2>&1); then  # one that failed or hung is never read as clean
    left=$(echo "$o" | grep -E "^xingjche_6597_((I|t|imgbuild_)$JOB|setup_I${JOB}_.*)\$" | tr '\n' ' ')
  else
    left="PODMAN_ERROR $(echo "$o" | head -1 | cut -c1-120)"
  fi
  [ -z "$left" ] && echo CLEAN || echo "LEFT $left"
  exit 0
fi
: "${CPUS:?}" "${SIBS:?}" "${VER:?}"
V=$B/s6597_$VER
if [ "${IDENT_LOCAL:-}" != 1 ]; then  # started from AAC home: copy VER to the node once, then run from that copy
  rm -f "$I/$MODE.end"
  exec 9> "$U/s6597/.lock_ver_$VER"
  flock -w 600 9 || finish 12 "copy lock of $VER held 10 min"
  if [ ! -d "$V" ]; then
    rm -rf "$V.part"; cp -a "$H/$VER" "$V.part" && (cd "$V.part" && md5sum --quiet -c MD5SUMS) && mv "$V.part" "$V" ||
      finish 12 "copying $H/$VER failed its MD5SUMS"
  fi
  (cd "$V" && md5sum --quiet -c MD5SUMS) || finish 12 "$V fails its MD5SUMS"
  flock -u 9
  IDENT_LOCAL=1 exec bash "$V/node/ident.sh" "$@"
fi
OURS=${SIBS##*[-,]}  # the lane's last sibling: the samplers' CPU
log "mode $MODE, job $JOB, CPUs $CPUS, siblings $SIBS, scripts $V ($(cat "$V/spike_head"))"
case $MODE in
  prep)
    P=$RES/prep_$JOB; rm -rf "$P"; mkdir -p "$P"
    taskset -c "$CPUS,$SIBS" bash "$V/node/img6597.sh" "$CPUS,$SIBS" "$JOB" > "$P/image.txt" 2>&1 || {
      echo "PREP_FAIL image: $(tail -1 "$P/image.txt")" >> "$P/summary.txt"; finish 20 "image: $(tail -1 "$P/image.txt")"; }
    log "$(tail -1 "$P/image.txt")"
    TREES=${TREES:-hpsnp0 hpsnp1 hpsnpx hpsnpy hpsnpw}
    IMG=$IMG SETUP_TAG=I$JOB SETUP_MARK=$I/setup.running timeout 7200 taskset -c "$CPUS,$SIBS" nice -n 10 bash "$V/node/setup.sh" "$TREES" "$CPUS,$SIBS" > "$P/setup.txt" 2>&1 || {
      echo "PREP_FAIL setup: $(tail -1 "$P/setup.txt")" >> "$P/summary.txt"; finish 21 "setup: $(tail -1 "$P/setup.txt")"; }
    rm -f "$I/setup.running"
    log "setup: $(tail -1 "$P/setup.txt")"
    T=$S/4921/tree/hpsnp1/ATOM PL=$B/ident6597_plug_$JOB
    mkdir -p "$PL" && cat > "$PL/ident_due_check.py" << 'PY'
"""A pytest plugin (ident.sh prep): `ClockAuthority._due(i, n)` checked against ``n < _lbts(i)`` at every call."""
from atom.compass.clock.authority import ClockAuthority

_due = ClockAuthority._due
CALLS = [0]


def _checked(self, i, n):
    due = _due(self, i, n)
    assert due == (n < self._lbts(i)), (i, n, due)
    CALLS[0] += 1
    return due


ClockAuthority._due = _checked


def pytest_terminal_summary(terminalreporter):
    terminalreporter.write_line(f"ident_due_check: {CALLS[0]} _due calls checked against _lbts")
PY
    podman rm -f "$TCTR" > /dev/null 2>&1
    IMG=$IMG CTR_MEM=64g taskset -c "$CPUS,$SIBS" bash "$V/node/ctr.sh" "$TCTR" 4921 > "$P/ctr.txt" 2>&1 || {
      echo "PREP_FAIL test container: $(tail -1 "$P/ctr.txt")" >> "$P/summary.txt"; finish 22 "test container"; }
    px() { taskset -c "$CPUS,$SIBS" podman exec -w "$T" -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH="$T:$S/4921/${PL#"$B"/}" \
      -e PROMETHEUS_MULTIPROC_DIR= "$TCTR" timeout 3000 "$@"; }
    px python3 -c "import threadpoolctl; print('threadpoolctl', threadpoolctl.__version__)" > "$P/threadpoolctl.txt" 2>&1
    TP=$?; log "threadpoolctl: $(tail -1 "$P/threadpoolctl.txt")"
    PORTED="tests/compass/test_run_metrics.py tests/compass/test_one_blas_thread.py tests/compass/test_kv_stop_projection.py
      tests/compass/clock/test_grant_scan.py tests/compass/test_offload_shell_reports.py tests/compass/test_pp_frames_retire.py
      tests/compass/test_kv_call_nic_ps.py tests/compass/test_kv_notice_at_done.py"
    px python3 -m pytest -q -p no:cacheprovider $PORTED > "$P/pytest_ported.txt" 2>&1; R1=$?
    log "ported tests rc=$R1: $(tail -1 "$P/pytest_ported.txt")"
    px python3 -m pytest -q -p no:cacheprovider -p ident_due_check tests/compass/clock/ > "$P/pytest_clock_due.txt" 2>&1; R2=$?
    log "clock tests with _due checked rc=$R2: $(grep -E "ident_due_check|passed|failed|error" "$P/pytest_clock_due.txt" | tail -2 | tr '\n' ' ')"
    podman rm -f -t 20 "$TCTR" > /dev/null 2>&1; rm -rf "$PL"
    {
      echo "image: $(tail -1 "$P/image.txt")"; echo "setup: $(tail -1 "$P/setup.txt")"
      echo "threadpoolctl: rc $TP $(tail -1 "$P/threadpoolctl.txt")"
      echo "ported tests: rc $R1 $(tail -1 "$P/pytest_ported.txt")"
      echo "clock tests, _due checked: rc $R2 $(grep -E "ident_due_check" "$P/pytest_clock_due.txt" | tail -1) $(tail -1 "$P/pytest_clock_due.txt")"
      NDUE=$(sed -n 's/.*ident_due_check: \([0-9]*\) _due calls.*/\1/p' "$P/pytest_clock_due.txt" | tail -1)
      if [ $TP = 0 ] && [ $R1 = 0 ] && [ $R2 = 0 ] && [ "${NDUE:-0}" -gt 0 ]; then echo PREP_OK
      else echo "PREP_FAIL tests (threadpoolctl $TP, ported $R1, clock $R2, _due calls checked ${NDUE:-0})"; fi
    } > "$P/summary.txt"
    v=$(tail -1 "$P/summary.txt"); echo "$v" > "$I/prep.verdict"; log "$v (tests done; the image save, if any, follows)"
    echo "$v" >> "$P/summary.txt"
    finish 0 "$v" ;;
  identity | c256check)
    : "${STOPAT:?}"
    PLAN=$V/plans/${IDENT_PLAN:-ident.txt} TIMED=$H/results/timed  # IDENT_PLAN (id6597.sh's): a plans/ident*.txt of this VER
    [[ ${IDENT_PLAN:-ident.txt} =~ ^ident[a-z0-9_]*\.txt$ && -s $PLAN ]] || finish 2 "IDENT_PLAN '${IDENT_PLAN:-}' is not an ident*.txt plan of $V/plans"
    [ "$MODE" = c256check ] && PLAN=$V/plans/ident_c256.txt
    P=$RES/${MODE}_$JOB; mkdir -p "$P"
    taskset -c "$CPUS,$SIBS" bash "$V/node/img6597.sh" "$CPUS,$SIBS" "$JOB" > "$P/image.txt" 2>&1 || finish 20 "image: $(tail -1 "$P/image.txt")"
    TREES=$(awk '!/^#/ && NF {print $4}' "$PLAN" | sort -u | tr '\n' ' ')
    IMG=$IMG SETUP_TAG=I$JOB SETUP_MARK=$I/setup.running timeout $((STOPAT - $(date +%s))) taskset -c "$CPUS,$SIBS" nice -n 10 bash "$V/node/setup.sh" "$TREES" "$CPUS,$SIBS" \
      > "$P/setup.txt" 2>&1 || finish 21 "setup: $(tail -1 "$P/setup.txt")"
    rm -f "$I/setup.running"
    log "image and trees $TREES ready: $(tail -1 "$P/setup.txt")"
    judge() { python3 -B -I "$V/node/ident_cmp.py" "$RUNS" "$RES" "$PLAN" "$TIMED" > "$I/verdict.new" 2>> "$LOG" || return 1
      grep -vxF -f "$I/verdict.seen" "$I/verdict.new" 2> /dev/null | grep -v '^COND ' | while read -r l; do log "verdict: $l"; done
      cp "$I/verdict.new" "$I/verdict.seen"; cp "$I/verdict.new" "$RES/verdict_${MODE}_$JOB.txt"
      grep -h '^OLD_REPEAT_DIFF' "$I/verdict.new" > "$RES/OLD_REPEAT_DIFF_${MODE}_$JOB.txt" 2> /dev/null || rm -f "$RES/OLD_REPEAT_DIFF_${MODE}_$JOB.txt"; }
    cond() { local c; c=$(grep '^COND ' "$I/verdict.seen" 2> /dev/null | tail -1)
      case $1 in always) echo yes ;; if_H_fail) sed -n 's/.*H_FAIL=\([a-z]*\).*/\1/p' <<< "$c" ;;
        if_X_fail) sed -n 's/.*X_FAIL=\([a-z]*\).*/\1/p' <<< "$c" ;; if_SC_fail) sed -n 's/.*SC_FAIL=\([a-z]*\).*/\1/p' <<< "$c" ;;
        if_SC_or_X_fail) x=$(sed -n 's/.*X_FAIL=\([a-z]*\).*/\1/p' <<< "$c") y=$(sed -n 's/.*SC_FAIL=\([a-z]*\).*/\1/p' <<< "$c")
          if [ "$x" = yes ] || [ "$y" = yes ]; then echo yes; elif [ "$x" = pending ] || [ "$y" = pending ]; then echo pending; else echo "$x"; fi ;;
        *) echo no ;; esac; }  # held (an OLD_REPEAT_DIFF or a wrong tree) runs no conditional item
    alive() {  # JOB: a claim's job still running (squeue); unknown counts as alive
      local st; st=$(timeout 30 squeue -h -j "$1" -o %T 2> /dev/null) || return 0
      [ -n "$st" ]; }
    for b in "$I"/bad_I"$JOB"_*; do  # lane.sh's "tree failed" markers are this call's alone: one an earlier call left (a
      # run cut short by that call's end) would skip the tree's items here, each marked done without a post
      [ -e "$b" ] && { log "marker ${b##*/} of an earlier call set aside"; mv "$b" "$b.prev$(date -u +%Y%m%dT%H%M%S)"; }
    done
    : > "$I/verdict.seen"; judge
    while :; do
      [ -e "$I/stop" ] && { log "stop file: no further item"; break; }
      ran= wait_=
      while read -r -u 3 id kind point tree tag to c env; do
        [[ -z ${id:-} || $id == \#* ]] && continue
        [ -s "$RES/$tag/post.json" ] && continue
        if [ -d "$CL/$tag" ] && [ ! -e "$CL/$tag/done" ]; then
          cj=$(awk '{print $1}' "$CL/$tag/by" 2> /dev/null)
          if [ -n "$cj" ] && [ "$cj" != "$JOB" ] && ! alive "$cj"; then
            log "claim $tag of job $cj, which is no longer running: stale, removed"; rm -rf "$CL/$tag"
          elif [ "$cj" = "$JOB" ]; then
            log "claim $tag is this job's own, left by an earlier call cut short: removed"; rm -rf "$CL/$tag"
          else wait_=1; continue; fi
        fi
        [ -d "$CL/$tag" ] && continue
        v=$(cond "$c"); [ -z "$v" ] && v=pending
        [ "$v" = pending ] && { wait_=1; continue; }
        [ "$v" = yes ] || continue
        mkdir "$CL/$tag" 2> /dev/null || continue  # another lease's
        echo "$JOB $(hostname -s) $(date -u +%FT%TZ)" > "$CL/$tag/by"
        echo "$kind $point $tree $tag $to" > "$I/item.txt"
        log "item $id: $kind $point $tree $tag (${env:-no extra env})"
        L=$I V=$V RES=$RES STOPAT=$STOPAT IMG=$IMG CTR_MEM=${CTR_MEM:-200g} CELL=HPP RUN_ENV="${env:-}" SLICE_S=${SLICE_S:-300} KEEP_GOING=1 \
          bash "$V/node/lane.sh" "I$JOB" "$CPUS" "$SIBS" "" "$OURS" "$I/item.txt" >> "$LOG" 2>&1; rc=$?
        log "item $id lane rc=$rc: $(grep -E "end $tag|$tag skipped|STOPAT|stop file" "$I/lane_I$JOB.log" | tail -1 | cut -c1-300)"
        case $tree in hpsn[a-hjkmnpqrvwz][0-9])  # path A's repeat task (a/b versions, c/d/e/f check and speed-up trees): its verdict6597.json (node/task_verdict.py)
          python3 -B -I "$V/node/task_verdict.py" "$RES" "$tag" "$tree" repeat "$TIMED" "$H/results/tasks" 2>&1 |
            while read -r l; do log "verdict $l"; done ;; esac
        touch "$CL/$tag/done"
        [ $rc = 3 ] && { judge; finish 3 "STOPAT: no time for $tag"; }
        judge; ran=1; break
      done 3< "$PLAN"
      [ -n "$ran" ] && continue
      [ -n "$wait_" ] && [ "$(date +%s)" -lt $((STOPAT - 900)) ] && { sleep 60; judge; continue; }
      break
    done
    judge
    finish 0 "items done; $(grep '^COND ' "$I/verdict.seen" | tail -1)" ;;
  *) finish 2 "mode prep, identity, c256check or clean" ;;
esac
