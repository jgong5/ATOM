#!/bin/bash
# queue.sh PLAN: on a node's host, PLAN's runs one after another in CONTAINER at nice 19. A PLAN line is
# "CELL POINT ARM TAG [TIMEOUT_S]" (spike/run.sh); one whose RUNS/TAG exists is skipped, so a restarted queue resumes.
# Environment: CONTAINER, TREE (the tree, at the same path in the container), IN, RUNS, ATOMESH; SMOKE_S passed on, and
# each NAME=VALUE word of XENV (a diagnostic's switches, which run.sh's env.txt then lists).
set -u
PLAN=${1:?plan}
: "${CONTAINER:?}" "${TREE:?}" "${IN:?}" "${RUNS:?}" "${ATOMESH:?}"
xe=(); for kv in ${XENV-}; do xe+=(-e "$kv"); done
log() { echo "$(date -u +%FT%TZ) $*" >> "$RUNS/queue.log"; }
while read -r cell point arm tag to; do
  [[ -z $cell || $cell == \#* ]] && continue
  [ -e "$RUNS/$tag" ] && continue
  log "start $tag: $cell $point arm $arm ($PLAN), load $(cut -d' ' -f1-3 /proc/loadavg)"
  docker exec -w / -e IN="$IN" -e RUNS="$RUNS" -e ATOMESH="$ATOMESH" ${SMOKE_S:+-e SMOKE_S="$SMOKE_S"} "${xe[@]}" "$CONTAINER" \
    nice -n 19 timeout "${to:-21600}" bash "$TREE/spike/run.sh" "$cell" "$point" "$arm" "$tag" > "$RUNS/$tag.out" 2>&1
  log "end $tag rc=$?: $(tail -1 "$RUNS/$tag.out" | cut -c1-300)"
done < "$PLAN"
log "queue $PLAN done"
