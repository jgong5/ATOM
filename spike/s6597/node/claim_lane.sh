#!/bin/bash
# claim_lane.sh LANE CPUS SIBS OTHER OURS TASKS: jgong5/ATOM#6597 path A's timing lane on one socket (drive.sh's step
# tasks): it claims the next free timed task of TASKS, a plan shared by every socket that runs at once, runs it by
# node/lane.sh (a one-line plan: cold on an empty store, voided as such, then again warm), writes its verdicts
# (node/task_verdict.py: identity against the old snapshot, causality, timing; and the matching repeat's, when it has
# run), and claims the next, until none is left that fits before STOPAT or the stop file is there.
#   A TASKS line: "timed POINT TREE TAG TIMEOUT_S [HP_SEED=N]" (one point x one version; HP_SEED, the send order's seed,
#   default 1). A claim is a directory RES/claims/TAG made by mkdir on AAC home, which one socket alone can make (two
#   lanes never run one task); its "by" names the job, host and lane; "done" once the task's warm try has posted
#   (RES/TAG/post.json: counted, or failed) with its exit codes; a run killed before they were written (rc empty) is no
#   result: no verdict, the claim given back (a later claim's run sets its directory aside as RES/TAG.old<stamp>). A task whose warm try left no post (stopped at STOPAT or HARD after its cold
#   one, or never run) is given back: its claim removed for another socket, and never claimed by this lane again. A
#   claim without "done" whose job is no longer in squeue is stale: renamed TAG.stale.<pid> (one lane alone can) and
#   claimed anew (ident.sh's alive; an unknown answer counts as alive). Every task passed over is logged with why. On
#   TERM, INT or exit the claim in hand is marked done when its warm try has posted, else given back (a trap).
#   A task is claimed only when twice its estimate (est.tsv, as lane.sh reads it: the cold try and the warm one) ends
#   before STOPAT, once with TASK_TRIES=1 (a merged store, node/store_pack.sh: its points warm from the start; a try
#   rules.py still judges cold runs again as before); one that does not fit here is left for another socket.
# Environment: as lane.sh's (L, V, RES, STOPAT, IMG, CTR_MEM, CELL, STORE, SOCKCPUS, MINE, OTHER_SAME), and TASK_JOB.
set -u
LANE=$1 CPUS=$2 SIBS=$3 OTHER=$4 OURS=$5 TASKS=$6
: "${L:?}" "${V:?}" "${RES:?}" "${STOPAT:?}"
H=$HOME/agent_team/s6597 CL=$RES/claims
TRIES=${TASK_TRIES:-2}  # the tries a task's claim gate counts: 2 (a cold one, then warm), 1 on a merged store (store_pack.sh)
[[ $TRIES =~ ^[12]$ ]] || { echo "claim_lane: TASK_TRIES is 1 or 2" >&2; exit 2; }
mkdir -p "$CL"
log() { echo "$(date -u +%FT%TZ) claim $LANE: $*" >> "$L/claim_$LANE.log"; }
est() {  # POINT TREE: minutes, as lane.sh's est
  local m; m=$(awk -v p="$1" -v c="$([[ $2 == hpsn[abdefghjkmnpqrvw]* || $2 == hpsa[0-9]T ]] && echo 4 || { [[ $2 == hpsn* ]] && echo 3; } || echo 2)" '$1 == p {print $c}' "$V/est.tsv")
  echo "${m:-60}"
}
alive() {  # JOB: a claim's job still running (squeue); unknown counts as alive (ident.sh's)
  local st; st=$(timeout 30 squeue -h -j "$1" -o %T 2> /dev/null) || return 0
  [ -n "$st" ]
}
hand=  # the claim in hand, given back by the trap unless done
give_back() {  # TAG WHY
  rm -f "$CL/$1/by"; rmdir "$CL/$1" 2> /dev/null; given="$given$1 "; log "$1 given back: $2"
}
posted() {  # TAG: RES/TAG's post is there with an exit code written, client and deployment ([int, int]: 0 or not); a run
  # killed before its codes were written (rc [None, None]) is no result: its claim goes back, it is neither done nor FAILED
  [ -s "$RES/$1/post.json" ] && python3 -B -I -c 'import json, sys
r = json.load(open(sys.argv[1])).get("rc")
sys.exit(not (isinstance(r, list) and len(r) == 2 and all(type(x) is int for x in r)))' "$RES/$1/post.json" 2> /dev/null
}
on_exit() {  # the claim in hand: done when its warm try posted with its exit codes (killed before `touch done`), else back
  [ -n "$hand" ] && [ ! -e "$CL/$hand/done" ] || return 0
  if posted "$hand"; then touch "$CL/$hand/done"; log "$hand done at the lane's end: its warm try had posted"
  else give_back "$hand" "the lane ended (signal or exit) before its warm try posted"; fi
  hand=
}
trap on_exit EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
log "lane on $(hostname -s): CPUs $CPUS, tasks $TASKS, results $RES, runs end by $(date -u -d @"$STOPAT" +%FT%TZ)"
given=" "  # the tasks this lane gave back: never claimed by it again (a tree lane.sh marked bad here leaves no post)
while :; do
  [ -e "$L/stop" ] && { log "stop file: no further claim"; break; }
  got=
  while read -r -u 3 kind point tree tag to rest; do
    [[ -z ${kind:-} || $kind == \#* || $kind != timed ]] && continue
    [[ $given == *" $tag "* ]] && { log "$tag passed over: this lane gave it back"; continue; }
    if [ -d "$CL/$tag" ]; then
      [ -e "$CL/$tag/done" ] && continue
      read -r cj ch cl _ < "$CL/$tag/by" 2> /dev/null
      if [ -n "${cj:-}" ] && [ "$cj" != "${TASK_JOB:-?}" ] && ! alive "$cj"; then
        # one lane alone takes a stale claim over: the rename succeeds for one; the claim is then made as any other
        mv "$CL/$tag" "$CL/$tag.stale.$$" 2> /dev/null || { log "$tag passed over: another lane took its stale claim over"; continue; }
        read -r mj _ < "$CL/$tag.stale.$$/by" 2> /dev/null
        if [ "${mj:-}" != "$cj" ] || [ -e "$CL/$tag.stale.$$/done" ]; then  # what moved is another lane's newer claim: back
          mv -T "$CL/$tag.stale.$$" "$CL/$tag" 2> /dev/null && w="put back" || w="NOT put back: $tag exists again (left as $tag.stale.$$)"
          log "$tag passed over: its claim was renewed by job ${mj:-?} before the takeover; $w"; continue
        fi
        log "$tag: claim of job $cj ($ch, lane $cl) without done, job no longer running: stale, set aside as $tag.stale.$$"
      else
        log "$tag passed over: claimed by job ${cj:-?} (${ch:-?}, lane ${cl:-?})"; continue
      fi
    fi
    need=$((TRIES * $(est "$point" "$tree") * 60))
    [ $(($(date +%s) + need)) -le "$STOPAT" ] || { log "$tag passed over: $TRIES x ~$((need / 60 / TRIES)) min does not fit before the stop"; continue; }
    mkdir "$CL/$tag" 2> /dev/null || { log "$tag passed over: another socket claimed it first"; continue; }
    echo "${TASK_JOB:-?} $(hostname -s) $LANE $(date -u +%FT%TZ)" > "$CL/$tag/by"
    hand=$tag got=1; break
  done 3< "$TASKS"
  [ -n "$got" ] || { log "no free task fits: the lane ends"; break; }
  seed=; for w in ${rest:-}; do [[ $w == HP_SEED=[0-9]* ]] && seed=${w#HP_SEED=}; done
  echo "$kind $point $tree $tag $to" > "$L/task_$LANE.txt"
  log "claimed $tag: $point on $tree, seed ${seed:-1}"
  TASK_SEED=$seed bash "$V/node/lane.sh" "$LANE" "$CPUS" "$SIBS" "$OTHER" "$OURS" "$L/task_$LANE.txt"; rc=$?
  killed=; [ -s "$RES/$tag/post.json" ] && ! posted "$tag" && killed=1  # a post without exit codes: the run was killed
  if [ -z "$killed" ] && { [ -s "$RES/$tag/post.json" ] || compgen -G "$RES/void/$tag.void*" > /dev/null; }; then
    python3 -B -I "$V/node/task_verdict.py" "$RES" "$tag" "$tree" timed "$H/results/timed" 2>&1 | while read -r l; do log "verdict $l"; done
    for k in r s; do  # the repeats of this point, version and seed (ident.sh's: r checked, s on the timed path), judged again now
      r=${tag:0:10}$k${tag:11:1}
      [ -s "$H/results/ident/$r/post.json" ] &&
        python3 -B -I "$V/node/task_verdict.py" "$H/results/ident" "$r" "$tree" repeat "$H/results/timed" "$RES" 2>&1 | while read -r l; do log "repeat verdict $l"; done
    done
  fi
  if [ -n "$killed" ]; then  # rc empty: no result, judged nothing; the next claim's run sets this one aside (.old<stamp>)
    give_back "$tag" "its run was killed: its post has no exit codes (rc empty; lane rc $rc), no verdict written"
  elif posted "$tag"; then
    touch "$CL/$tag/done"; log "$tag done (lane rc $rc)"
  else
    give_back "$tag" "its warm try left no post (lane rc $rc$(compgen -G "$RES/void/$tag.void*" > /dev/null && echo ', a voided try kept'))"
  fi
  hand=
  [ $rc = 3 ] && { log "lane.sh stopped at STOPAT or HARD: the lane ends"; break; }
done
log "lane ends"
