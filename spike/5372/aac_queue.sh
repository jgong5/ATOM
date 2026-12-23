#!/bin/bash
# aac_queue.sh QUEUE SLOTS: run QUEUE's points (lines "TAG CASE C ROOF_SHA"; # comments) on this node through
# aac_screen.sh (RUN=rl791 or rl791pd: aac_<RUN>.sh TAG ROOF_SHA), one point at a time per slot (SLOTS: one OS CPU list a line). A slot takes the next point not yet
# started once its last point's container has exited. Exits when every point has started and every slot is idle.
# Run it detached; log QUEUE.log, started points QUEUE.started.
set -u
Q=$1 SL=$2 H=$(cd "$(dirname "$0")" && pwd)
log() { echo "$(date -u +%FT%TZ) $(hostname -s): $*" >> "$Q.log"; }
take() {  # the next point not yet started, marked started under the queue's lock
  (
    flock 9
    while read -r tag cs c sha; do
      [ -z "$tag" ] || [ "${tag:0:1}" = "#" ] && continue
      grep -qx "$sha/$tag" "$Q.started" 2> /dev/null && continue
      echo "$sha/$tag" >> "$Q.started"
      echo "$tag $cs $c $sha"
      break
    done < "$Q"
  ) 9> "$Q.lock"
}
worker() {
  local cpus=$1 p tag cs c sha out ctr
  while p=$(take) && [ -n "$p" ]; do
    read -r tag cs c sha <<< "$p"
    log "start $sha/$tag (case $cs c=$c) on CPUs $cpus"
    if [ "${RUN:-screen}" != screen ]; then  # a #791 point: TAG at the tree SHA (aac_rl791.sh, rl791pd: aac_rl791pd.sh)
      out=/media/NVME/var/tmp/$USER/5372/rl791/runs$(case $RUN in rl791cb) echo _pc ;; rl1223) echo _c2 ;; esac)/$sha ctr=xingjche_5372_rl791_${sha}_$tag
      CPUS=$cpus bash "$H/aac_${RUN}.sh" "$tag" "$sha" >> "$Q.log" 2>&1 || { log "launch failed $sha/$tag"; continue; }
    else
      out=/media/NVME/var/tmp/$USER/5372/screen/$sha ctr=xingjche_5372_${sha}_$tag
      ROOF_SHA=$sha CPUS=$cpus bash "$H/aac_screen.sh" "$tag" "$cs" "$c" >> "$Q.log" 2>&1 || { log "launch failed $sha/$tag"; continue; }
    fi
    podman wait "$ctr" > /dev/null 2>&1
    log "done $sha/$tag: $(tail -1 "$out/$tag.logs/sim.log" 2> /dev/null)"
  done
}
log "start: queue $Q, slots $SL ($(grep -c . "$SL"))"
while read -r cpus; do
  [ -n "$cpus" ] && worker "$cpus" &
done < "$SL"
wait
log "drained"
