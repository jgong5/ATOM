#!/bin/bash
# SPDX-License-Identifier: MIT
# spike/clock_flags/batch.sh RUNS PLAN...: on the timing host, each line "CELL SETTING NAME" of the PLANs in order,
# one queue on the shared set (#4921's lane takes its turns between runs), skipping a NAME
# whose RUNS/NAME/result.json exists: run.sh in the timing container TIMING (default xingjche_s4922_node2) at nice 0
# for at most 10 h, holding the timing set's lock LOCK (default node2's /tmp/xingjche_spk/cpus0-15.lock) for that run
# alone; then measure.py result in the work container WORK (default xingjche_t4922_node2) at nice 19. P and Q time on
# node2 (plan_p.txt, plan_q.txt), X on g08 (plan_x.txt: TIMING=xingjche_s4922_g08, CPUs 32-47,
# LOCK=/var/tmp/xingjche_spk/cpus32-47.lock, WORK=xingjche_t4922_g08, IN=/var/tmp/xingjche_spk/4922/in, which run.sh
# gets as IN). A run whose outside load on the set over the aiperf
# window exceeds 2 busy cores is void and runs again, at most twice; a run that leaves no such figure is not retried.
# An earlier try of NAME is kept as RUNS/NAME.v<k>. A run that fails restarts TIMING, which ends whatever it left there.
# TREE is this tree, at one path in both containers; DURATION passes through (a smoke). Log: RUNS/batch.log.
set -u
RUNS=${1:?runs}
shift
(($#)) || { echo "batch: no plan" >&2; exit 2; }
TREE=$(cd "$(dirname -- "$0")/../.." && pwd) TIMING=${TIMING:-xingjche_s4922_node2} WORK=${WORK:-xingjche_t4922_node2}
LOCK=${LOCK:-/tmp/xingjche_spk/cpus0-15.lock}
log() { echo "$(date -u +%FT%TZ) $*" >>"$RUNS/batch.log"; }
mkdir -p "$RUNS" "$(dirname "$LOCK")"
grep -hvE '^\s*(#|$)' "$@" | while read -r cell setting name; do
    [[ ! -s $RUNS/$name/result.json ]] || continue
    for try in 0 1 2; do
        k=1
        while [[ -e $RUNS/$name.v$k ]]; do k=$((k + 1)); done
        [[ ! -e $RUNS/$name ]] || mv "$RUNS/$name" "$RUNS/$name.v$k"
        [[ ! -e $RUNS/$name.logs ]] || mv "$RUNS/$name.logs" "$RUNS/$name.v$k.logs"
        log "start $name: $cell $setting, try $try"
        flock "$LOCK" docker exec -w "$TREE" -e DURATION -e IN "$TIMING" nice -n 0 timeout 10h \
            spike/clock_flags/run.sh "$cell" "$setting" "$RUNS/$name" </dev/null
        rc=$?
        log "ran $name: rc $rc"
        if ((rc)); then
            docker restart -t 10 "$TIMING" >/dev/null
            log "failed $name; $TIMING restarted"
        fi
        [[ -s $RUNS/$name/timing.json ]] || break
        docker exec -w / "$WORK" nice -n 19 timeout 1h python3 "$TREE/spike/clock_flags/measure.py" result "$RUNS/$name" \
            </dev/null
        log "result $name: rc $?, $(tr -d ' \n' <"$RUNS/$name/result.json" 2>/dev/null | cut -c1-400)"
        outside=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["window_load"]["outside_cores"])' \
            "$RUNS/$name/result.json") || { log "no window figure for $name"; break; }
        python3 -c 'import sys; sys.exit(float(sys.argv[1]) > 2)' "$outside" && break
        log "void $name: outside load on the set over the aiperf window $outside busy cores, over 2"
    done
done
log "done"
