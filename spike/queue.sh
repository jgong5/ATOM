#!/bin/bash
# queue.sh PLAN: on the timing node's host, PLAN's runs one after another in the timing container, each holding the
# CPU set's lock for its run and nothing longer. A PLAN line is "CELL POINT TAG [TIMEOUT_S]" (spike/timed.sh) or
# "K <k> TAG [TIMEOUT_S]" (spike/k.sh); a line whose RUNS/TAG exists is skipped, so a restarted queue resumes. A timed
# run whose outside load on the set over its aiperf window exceeds 2 busy cores is void (the Ruling of 2026-12-16
# 06:39 UTC; its run-queue wait and sibling load are logged): it is kept as TAG.void<try> and run again, at most twice.
# Environment: CONTAINER, CPUS, SIBS, LOCK, TREE (the measured tree, at the same path in the container), ATOMESH.
set -u
PLAN=${1:?plan}; RUNS=${RUNS:-/tmp/xingjche_spk/4921/runs}
: "${CONTAINER:?}" "${CPUS:?}" "${SIBS:?}" "${LOCK:?}" "${TREE:?}" "${ATOMESH:?}"
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$RUNS/queue.log"; }
one() {  # TAG TIMEOUT CMD...
  local tag=$1 to=$2; shift 2
  flock "$LOCK" docker exec -w / -e CPUS="$CPUS" -e SIBS="$SIBS" -e ATOMESH="$ATOMESH" -e RUNS="$RUNS" "$CONTAINER" \
    nice -n 0 timeout "$to" bash "$TREE/spike/$@" > "$RUNS/$tag.out" 2>&1
}
mkdir -p "$RUNS"
while read -r cell point tag to; do
  [[ -z $cell || $cell == \#* ]] && continue
  [ -e "$RUNS/$tag" ] && continue
  for try in 1 2 3; do
    log "start $cell $point $tag (try $try), load $(cut -d' ' -f1-3 /proc/loadavg)"
    if [ "$cell" = K ]; then one "$tag" "${to:-21600}" k.sh "$point" "$tag"; else one "$tag" "${to:-21600}" timed.sh "$cell" "$point" "$tag"; fi
    rc=$?
    read -r rq out sib < <(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); w=d.get("window", d)
print(w["rq_share"], round(w["outside_share"] * d["n_cpus"], 2), round(w["sibling_share"] * d["n_siblings"], 2))' "$RUNS/$tag/sample.json" 2>/dev/null)
    log "end $tag rc=$rc rq_share=${rq:-?} outside_cores=${out:-?} sibling_cores=${sib:-?}: $(tail -1 "$RUNS/$tag.out" | cut -c1-400)"
    if [ "$cell" != K ] && [ -n "$out" ] && python3 -c 'import sys; sys.exit(not float(sys.argv[1]) > 2)' "$out"; then
      log "void $tag: outside load $out busy cores > 2"; docker exec "$CONTAINER" mv "$RUNS/$tag" "$RUNS/$tag.void$try"; mv "$RUNS/$tag.out" "$RUNS/$tag.void$try.out"
      continue
    fi
    break
  done
done < "$PLAN"
log "queue $PLAN done"
