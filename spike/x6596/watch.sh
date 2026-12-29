#!/bin/bash
# SPDX-License-Identifier: MIT
# watch.sh NODE LEASE TAG: on g27, beside node.sh round on mi355-gpu-NODE, one look a minute (W/ctl on the node).
# - At each run's start node.sh waits at W/ctl/boundary. Then agp mine and agp status: a queued request waits for this
#   node when its line names it ("only" or "prefers" a list holding NODE) or names no node. If one does, W/ctl/stop:
#   the lane ends before that run (rc 10) and the round resumes on a new lease, same node, socket and cores (ctrix,
#   2026-12-29); else W/ctl/go names the run. Three hours alone stop nothing.
# - "launched" (已起跑) is logged only once a run's container is up.
# - When node.sh ends (its end file, or its pid gone): no xingjche_6596_* container may be left (left ones are removed
#   by name and looked at again); ~/agent_team/x6596/results comes to RESULTS; the lease is released by id only with
#   RELEASE=1 (a lease shared with #6597 is its holder's to release). Log WATCH_LOG (default RESULTS/../watch_TAG.log).
set -u
NODE=${1:?node} LEASE=${2:?lease} TAG=${3:?tag}
ONAAC=${ONAAC:-/share_nfs/xingjche/agent_team/setup/onaac.sh}
RESULTS=${RESULTS:-/share_nfs/xingjche/agent_team/scratch/6596/results}
L=${WATCH_LOG:-$RESULTS/../watch_$TAG.log}
mkdir -p "$RESULTS"
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$L"; }
on() { timeout 180 "$ONAAC" "$NODE" "$@"; }
look() {
  on bash -c 'C=/media/NVME/var/tmp/$USER/spk/4922/x6596/ctl
p=$(cat $C/round.pid 2> /dev/null)
alive=no; [ -n "$p" ] && grep -q "node.sh" /proc/$p/cmdline 2> /dev/null && alive=yes
echo "NODE_OK alive=$alive"
echo "boundary=$(cut -d" " -f1 $C/boundary 2> /dev/null)"
echo "go=$(cat $C/go 2> /dev/null)"
echo "current=$(cut -d" " -f1 $C/current 2> /dev/null)"
echo "end=$(cat $C/round.end 2> /dev/null)"
echo "ctr=$(podman ps -a --format "{{.Names}}:{{.State}}" | grep "^xingjche_6596_" | tr "\n" " ")"'
}
waiting() {  # agp status's queued requests that wait for NODE
  timeout 120 "$ONAAC" agp status 2>&1 | awk -v n="$NODE" '/^QUEUE/ {q = 1; next}
    q && $2 ~ /^R/ { if (match($0, /(only|prefers) [0-9,]+/)) { split(substr($0, RSTART, RLENGTH), a, " ")
      k = split(a[2], ns, ","); for (i = 1; i <= k; i++) if (ns[i] == n) { print; next } } else print }'
}
log "watch $TAG on mi355-gpu-$NODE, lease $LEASE"
seen_go= seen_up=
while true; do
  st=$(look 2>&1)
  if ! echo "$st" | grep -q '^NODE_OK'; then log "no answer from the node: $(echo "$st" | tail -2 | tr '\n' ' ')"; sleep 60; continue; fi
  get() { echo "$st" | sed -n "s/^$1=//p"; }
  b=$(get boundary) cur=$(get current) end=$(get end) ctr=$(get ctr)
  if [ -n "$b" ] && [ "$b" != "$seen_go" ] && [ "$(get go)" != "$b" ]; then
    mine=$(timeout 120 "$ONAAC" agp mine 2>&1 | grep -E "^$LEASE |^ *$LEASE" | head -2 | tr '\n' ' ')
    w=$(waiting)
    if [ -n "$w" ]; then
      on bash -c "echo 'requests wait for node $NODE: $(echo "$w" | head -3 | tr -d "'" | tr '\n' ';')' > /media/NVME/var/tmp/\$USER/spk/4922/x6596/ctl/stop"
      log "before $b: requests wait for this node, stop written; lease $LEASE: $mine; queue: $(echo "$w" | tr '\n' ';')"
    else
      on bash -c "echo $b > /media/NVME/var/tmp/\$USER/spk/4922/x6596/ctl/go" && seen_go=$b
      log "before $b: no request waits for this node, go; lease $LEASE: ${mine:-?}"
    fi
  fi
  if [ -n "$cur" ] && [ "$cur" != "$seen_up" ] && echo "$ctr" | grep -q 'xingjche_6596_run:running'; then
    seen_up=$cur
    log "launched (已起跑): $cur, container xingjche_6596_run up"
  fi
  if [ -n "$end" ] || echo "$st" | grep -q 'alive=no'; then
    log "node.sh ended: ${end:-no end file}"
    left=$(echo "$ctr" | tr ' ' '\n' | cut -d: -f1 | grep . || true)
    if [ -n "$left" ]; then
      on bash -c "podman rm -f -t 10 $(echo $left) > /dev/null 2>&1; podman ps -a --format '{{.Names}}' | grep '^xingjche_6596_' || true" > "$L.left" 2>&1
      [ -s "$L.left" ] && { log "CONTAINERS LEFT: $(tr '\n' ' ' < "$L.left"); lease $LEASE not released"; exit 9; }
    fi
    log "podman ps -a: no xingjche_6596_* container on mi355-gpu-$NODE"
    "$ONAAC" get agent_team/x6596/results "$RESULTS" && log "results in $RESULTS"
    if [ "${RELEASE:-0}" = 1 ]; then
      out=$(timeout 120 "$ONAAC" agp release "$LEASE" --note "#6596 $TAG: ${end:-node.sh ended}" 2>&1)
      log "release $LEASE: $out"
    else
      log "lease $LEASE left to its holder (RELEASE unset)"
    fi
    [[ $end == rc=0* ]] && exit 0
    exit 1
  fi
  sleep 60
done
