#!/bin/bash
# claim_lane.sh LANE CPUS SIBS OTHER OURS TASKS: jgong5/ATOM#6597 path A's timing lane on one socket (drive.sh's step
# tasks): it claims the next free timed task of TASKS, a plan shared by every socket that runs at once, runs it by
# node/lane.sh (a one-line plan: cold on an empty store, voided as such, then again warm), writes its verdicts
# (node/task_verdict.py: identity against the old snapshot's gpu-44 run, causality, timing; and the matching repeat's,
# when it has run), and claims the next, until none is left that fits before STOPAT or the stop file is there.
#   A TASKS line: "timed POINT TREE TAG TIMEOUT_S [HP_SEED=N]" (one point x one version; HP_SEED, the send order's seed,
#   default 1). A claim is a directory RES/claims/TAG made by mkdir on AAC home, which one socket alone can make (two
#   lanes never run one task); its "by" names the job, host and lane; "done" once the task has a post. A task that left
#   no post (stopped at STOPAT or HARD) is given back: its claim removed for another socket.
#   A task is claimed only when twice its estimate (est.tsv, as lane.sh reads it: the cold try and the warm one) ends
#   before STOPAT; one that does not fit here is left for another socket.
# Environment: as lane.sh's (L, V, RES, STOPAT, IMG, CTR_MEM, CELL, STORE, SOCKCPUS, MINE, OTHER_SAME), and TASK_JOB.
set -u
LANE=$1 CPUS=$2 SIBS=$3 OTHER=$4 OURS=$5 TASKS=$6
: "${L:?}" "${V:?}" "${RES:?}" "${STOPAT:?}"
H=$HOME/agent_team/s6597 CL=$RES/claims
mkdir -p "$CL"
log() { echo "$(date -u +%FT%TZ) claim $LANE: $*" >> "$L/claim_$LANE.log"; }
est() {  # POINT TREE: minutes, as lane.sh's est
  local m; m=$(awk -v p="$1" -v c="$([[ $2 == hpsn[ab]* ]] && echo 4 || { [[ $2 == hpsn* ]] && echo 3; } || echo 2)" '$1 == p {print $c}' "$V/est.tsv")
  echo "${m:-60}"
}
log "lane on $(hostname -s): CPUs $CPUS, tasks $TASKS, results $RES, runs end by $(date -u -d @"$STOPAT" +%FT%TZ)"
given=" "  # the tasks this lane gave back: never claimed by it again (a tree lane.sh marked bad here leaves no post)
while :; do
  [ -e "$L/stop" ] && { log "stop file: no further claim"; break; }
  got=
  while read -r -u 3 kind point tree tag to rest; do
    [[ -z ${kind:-} || $kind == \#* || $kind != timed ]] && continue
    [ -d "$CL/$tag" ] && continue
    [[ $given == *" $tag "* ]] && continue
    need=$((2 * $(est "$point" "$tree") * 60))
    [ $(($(date +%s) + need)) -le "$STOPAT" ] || { log "$tag: twice ~$((need / 120)) min does not fit before the stop: left"; continue; }
    mkdir "$CL/$tag" 2> /dev/null || continue  # another socket's
    echo "${TASK_JOB:-?} $(hostname -s) $LANE $(date -u +%FT%TZ)" > "$CL/$tag/by"
    got=1; break
  done 3< "$TASKS"
  [ -n "$got" ] || { log "no free task fits: the lane ends"; break; }
  seed=; for w in ${rest:-}; do [[ $w == HP_SEED=[0-9]* ]] && seed=${w#HP_SEED=}; done
  echo "$kind $point $tree $tag $to" > "$L/task_$LANE.txt"
  log "claimed $tag: $point on $tree, seed ${seed:-1}"
  TASK_SEED=$seed bash "$V/node/lane.sh" "$LANE" "$CPUS" "$SIBS" "$OTHER" "$OURS" "$L/task_$LANE.txt"; rc=$?
  if [ -s "$RES/$tag/post.json" ] || compgen -G "$RES/void/$tag.void*" > /dev/null; then
    python3 -B -I "$V/node/task_verdict.py" "$RES" "$tag" "$tree" timed "$H/results/timed" 2>&1 | while read -r l; do log "verdict $l"; done
    r=${tag:0:10}r${tag:11:1}  # the repeat of this point, version and seed (ident.sh's), judged again now that this has run
    [ -s "$H/results/ident/$r/post.json" ] &&
      python3 -B -I "$V/node/task_verdict.py" "$H/results/ident" "$r" "$tree" repeat "$H/results/timed" "$RES" 2>&1 | while read -r l; do log "repeat verdict $l"; done
    touch "$CL/$tag/done"; log "$tag done (lane rc $rc)"
  else
    rm -f "$CL/$tag/by"; rmdir "$CL/$tag" 2> /dev/null; given="$given$tag "; log "$tag left no post (lane rc $rc): its claim given back"
  fi
  [ $rc = 3 ] && { log "lane.sh stopped at STOPAT or HARD: the lane ends"; break; }
done
log "lane ends"
