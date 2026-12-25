#!/bin/bash
# kq.sh PLAN: spike/queue.sh's loop, run INSIDE one lane's timing container (started with --cpuset-cpus=CPUS). Each PLAN
# line is "CELL POINT TAG [TIMEOUT_S]" (spike/timed.sh), one after another; a line whose RUNS/TAG exists is skipped, so a
# restarted queue resumes. A run whose outside load on CPUS over its aiperf window exceeds 2 busy cores is void (the
# #4922 Ruling of 2026-12-16 06:39 UTC; run-queue wait and sibling load are logged): kept as TAG.void<try> and run again,
# at most twice. After each run its files under 100 MB, without steps/, go to SAVE/TAG.tgz, with results.tsv and
# queue.log, so they outlive the node. Environment: CPUS, SIBS, RUNS, IN, T (the measured tree), SAVE.
set -u
PLAN=${1:?plan}; : "${CPUS:?}" "${SIBS:?}" "${RUNS:?}" "${IN:?}" "${T:?}" "${SAVE:?}"
export ATOMESH=${ATOMESH:-$IN/atomesh}
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$RUNS/queue.log"; }
save() {
  mkdir -p "$SAVE"
  (cd "$RUNS" && find "$1" "$1.out" -type f -size -100M ! -path '*/steps/*' -print0 2>/dev/null | tar --null -czf "$SAVE/$1.tgz" -T -)
  cp "$RUNS/results.tsv" "$SAVE/results.$(basename "$PLAN" .txt).tsv" 2>/dev/null
  cp "$RUNS/queue.log" "$SAVE/queue.$(basename "$PLAN" .txt).log" 2>/dev/null
  return 0
}
mkdir -p "$RUNS"
while read -r cell point tag to; do
  [[ -z $cell || $cell == \#* ]] && continue
  [ -e "$RUNS/$tag" ] && continue
  for try in 1 2 3; do
    log "start $cell $point $tag (try $try), load $(cut -d' ' -f1-3 /proc/loadavg), CPUs $(taskset -cp $$ | sed 's/.*: //')"
    (cd / && nice -n 0 timeout "${to:-28800}" bash "$T/spike/timed.sh" "$cell" "$point" "$tag") > "$RUNS/$tag.out" 2>&1
    rc=$?
    read -r rq out sib < <(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); w=d.get("window", d)
print(w["rq_share"], round(w["outside_share"] * d["n_cpus"], 2), round(w["sibling_share"] * d["n_siblings"], 2))' "$RUNS/$tag/sample.json" 2>/dev/null)
    log "end $tag rc=$rc rq_share=${rq:-?} outside_cores=${out:-?} sibling_cores=${sib:-?}: $(tail -1 "$RUNS/$tag.out" | cut -c1-400)"
    if [ -n "${out:-}" ] && python3 -c 'import sys; sys.exit(not float(sys.argv[1]) > 2)' "$out"; then
      log "void $tag: outside load $out busy cores > 2"; mv "$RUNS/$tag" "$RUNS/$tag.void$try"; mv "$RUNS/$tag.out" "$RUNS/$tag.void$try.out"
      save "$tag.void$try"; continue
    fi
    save "$tag"; break
  done
done < "$PLAN"
log "queue $PLAN done"; save "$(basename "$PLAN" .txt)" 
