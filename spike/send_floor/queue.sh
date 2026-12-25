#!/bin/bash
# queue.sh PLAN: on the node, PLAN's runs one after another in the timing container through #4921's spike/timed.sh,
# with #4921's spike/queue.sh rules (one run at a time under the set's lock; a run whose outside load on the set over
# its aiperf window exceeds 2 busy cores is void, kept as TAG.void<try> and run again, at most twice). A PLAN line is
# "CELL POINT SETTING TAG [TIMEOUT_S]"; a line whose RUNS/TAG exists is skipped, so a restarted queue resumes. SETTING
# adds to the run's environment:
#   default     nothing: every switch at the tree's default
#   send-floor  COMPASS_SEND_FLOOR=1
#   pp-quiet    COMPASS_PP_QUIET=1 COMPASS_CA_TAR_CUT=1 (the authority refuses the first without the second)
#   tar-cut     COMPASS_CA_TAR_CUT=1
#   timing      #5257's three timing settings as _pd_m3.sh sets them (#5535): the token-ids store TOKSTORE (default
#               IN/../tok5758/cc.token_ids, one per node, warmed by the runs before), ATOM_GC_THRESHOLD=10000,10,1000000
#               and serve's --rare-full-gc (K2_RARE_FULL_GC=1, cells K2P); the store's file count before and after the
#               run goes to the log: what the run encoded cold (jgong5/ATOM#5758)
#   timing-cold the same with a store of the run's own, emptied at the start of every try (RUNS/TAG.tok)
#   no-rare-gc  cell M31PD without serve's --rare-full-gc (M31PD_RARE_FULL_GC=0), the tree's defaults else
#   tokstore, gc-threshold, rare-gc   one of timing's three alone: the token-ids store (TOKSTORE, as timing),
#               ATOM_GC_THRESHOLD=10000,10,1000000, or K2P serve's --rare-full-gc (K2_RARE_FULL_GC=1)
# TOKSTORE is the lane's store when lanes run side by side (chain_lane.sh copies the node's one a lane), so the
# counts logged are this lane's alone.
# Each run is pinned to CPUS (rootless podman has no cpuset controller here: everything `podman exec` starts inherits
# the caller's CPU list), its siblings SIBS idle. After each run, spike/send_floor/result.py writes RUNS/TAG/result.json.
# Environment: CONTAINER, CPUS, SIBS, LOCK, TREE (the measured tree, at its own path in the container), ATOMESH, IN, RUNS;
# SOCKMON, the lane's sockmon.py rows, for result.py; SMOKE_S, a smoke's graded seconds (the cells' own).
set -u
PLAN=${1:?plan}
: "${CONTAINER:?}" "${CPUS:?}" "${SIBS:?}" "${LOCK:?}" "${TREE:?}" "${ATOMESH:?}" "${IN:?}" "${RUNS:?}"
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$RUNS/queue.log"; }
mkdir -p "$RUNS"
while read -r cell point setting tag to; do
  [[ -z $cell || $cell == \#* ]] && continue
  [ -e "$RUNS/$tag" ] && continue
  tok=
  case $setting in
    default) env=() ;;
    send-floor) env=(-e COMPASS_SEND_FLOOR=1) ;;
    pp-quiet) env=(-e COMPASS_PP_QUIET=1 -e COMPASS_CA_TAR_CUT=1) ;;
    tar-cut) env=(-e COMPASS_CA_TAR_CUT=1) ;;
    no-rare-gc) env=(-e M31PD_RARE_FULL_GC=0) ;;
    tokstore) tok=${TOKSTORE:-${IN%/*}/tok5758/cc.token_ids}; mkdir -p "$tok"; env=(-e ATOM_COMPASS_TOKEN_IDS="$tok") ;;
    gc-threshold) env=(-e ATOM_GC_THRESHOLD=10000,10,1000000) ;;
    rare-gc) env=(-e K2_RARE_FULL_GC=1) ;;
    timing|timing-cold)
      tok=${TOKSTORE:-${IN%/*}/tok5758/cc.token_ids}; [ "$setting" = timing-cold ] && tok=$RUNS/$tag.tok
      mkdir -p "$tok"
      env=(-e ATOM_COMPASS_TOKEN_IDS="$tok" -e ATOM_GC_THRESHOLD=10000,10,1000000 -e K2_RARE_FULL_GC=1) ;;
    *) log "skip $tag: unknown setting $setting"; continue ;;
  esac
  for try in 1 2 3; do
    [ "$setting" = timing-cold ] && { rm -rf "$tok"; mkdir -p "$tok"; }
    log "start $cell $point $setting $tag (try $try), load $(cut -d' ' -f1-3 /proc/loadavg)${tok:+, store $tok: $(find "$tok" -type f | wc -l) files}"
    flock "$LOCK" taskset -c "$CPUS" podman exec -w / -e CPUS="$CPUS" -e SIBS="$SIBS" -e ATOMESH="$ATOMESH" -e RUNS="$RUNS" -e IN="$IN" \
      ${SMOKE_S:+-e SMOKE_S="$SMOKE_S"} "${env[@]}" "$CONTAINER" nice -n 0 timeout "${to:-21600}" bash "$TREE/spike/timed.sh" "$cell" "$point" "$tag" \
      > "$RUNS/$tag.out" 2>&1
    rc=$?
    out=$(python3 -I -c 'import json,sys; d=json.load(open(sys.argv[1])); print(round(d["window"]["outside_share"] * d["n_cpus"], 2))' \
      "$RUNS/$tag/sample.json" 2>/dev/null)
    log "end $tag rc=$rc outside_cores=${out:-?}${tok:+, store: $(find "$tok" -type f | wc -l) files}: $(tail -1 "$RUNS/$tag.out" | cut -c1-400)"
    if [ -n "$out" ] && python3 -I -c 'import sys; sys.exit(not float(sys.argv[1]) > 2)' "$out"; then
      log "void $tag: outside load $out busy cores > 2"
      mv "$RUNS/$tag" "$RUNS/$tag.void$try"; mv "$RUNS/$tag.out" "$RUNS/$tag.void$try.out"
      continue
    fi
    break
  done
  python3 -I "$TREE/spike/send_floor/result.py" "$RUNS/$tag" ${SOCKMON:+--sockmon "$SOCKMON"} >> "$RUNS/queue.log" 2>&1
done < "$PLAN"
log "queue $PLAN done"
