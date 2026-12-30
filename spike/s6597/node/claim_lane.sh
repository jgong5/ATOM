#!/bin/bash
# claim_lane.sh LANE CPUS SIBS OTHER OURS TASKS: jgong5/ATOM#6597 path A's timing lane on one socket (drive.sh's step
# tasks): it claims the next free timed task of TASKS, a plan shared by every socket that runs at once, runs it by
# node/lane.sh (a one-line plan: cold on an empty store, voided as such, then again warm), writes its verdicts
# (node/task_verdict.py: identity against the old snapshot, causality, timing; and the matching repeat's, when it has
# run), and claims the next, until none is left that fits before STOPAT or the stop file is there.
#   A TASKS line: "timed POINT TREE TAG TIMEOUT_S [HP_SEED=N]" (one point x one version; HP_SEED, the send order's seed,
#   default 1). A claim is a directory RES/claims/TAG made by mkdir on AAC home, which one socket alone can make (two
#   lanes never run one task); its "by" names the job, host and lane; "done" once the task's warm try has posted
#   (RES/TAG/post.json: counted, or failed) with its exit codes. A post without them (rc empty) goes by the run's own
#   exit code (lane.sh's timed_rc, RES/TAG/bst.json): 124 (TIMEOUT_S stopped it) or another code of the run's own
#   (1..127) is a result: judged (FAILED) and done, "done" saying so; a signal (128 + N: 137 KILL, 143 TERM), 0 or no
#   code known is a killed run, no result: no verdict, the claim given back (a later claim's run sets its directory
#   aside as RES/TAG.old<stamp>). A task whose warm try left no post (stopped at STOPAT or HARD after its cold
#   one, or never run) is given back: its claim removed for another socket, and never claimed by this lane again. A
#   claim "done" whose post has P's OFFLOAD_PROFILE on or off and its tree's runs the other (node/profile.sh:
#   want_profile, KEEP_PROFILE_TREES) is not done: one lane alone reopens it (TAG.profile.<pid>), once a task at most. A
#   claim without "done" whose job is no longer in squeue is stale: renamed TAG.stale.<pid> (one lane alone can) and
#   claimed anew (ident.sh's alive; an unknown answer counts as alive). Every task passed over is logged with why. On
#   TERM, INT or exit the claim in hand is marked done when its warm try has posted a result, else given back (a trap).
#   A task is claimed only when twice its estimate (est.tsv, as lane.sh reads it: the cold try and the warm one) ends
#   before STOPAT, once with TASK_TRIES=1 (a merged store, node/store_pack.sh: its points warm from the start; a try
#   rules.py still judges cold runs again as before); one that does not fit here is left for another socket.
# Environment: as lane.sh's (L, V, RES, STOPAT, IMG, CTR_MEM, CELL, STORE, SOCKCPUS, MINE, OTHER_SAME, KEEP_PROFILE_TREES), and TASK_JOB.
set -u
LANE=$1 CPUS=$2 SIBS=$3 OTHER=$4 OURS=$5 TASKS=$6
: "${L:?}" "${V:?}" "${RES:?}" "${STOPAT:?}"
H=$HOME/agent_team/s6597 CL=$RES/claims
TRIES=${TASK_TRIES:-2}  # the tries a task's claim gate counts: 2 (a cold one, then warm), 1 on a merged store (store_pack.sh)
[[ $TRIES =~ ^[12]$ ]] || { echo "claim_lane: TASK_TRIES is 1 or 2" >&2; exit 2; }
KILL_CAP=${TASK_KILL_CAP:-3}  # the kills of a task's runs (every job's) that give it up: done, saying so
[[ $KILL_CAP =~ ^[1-9][0-9]*$ ]] || { echo "claim_lane: TASK_KILL_CAP is a whole number from 1" >&2; exit 2; }
mkdir -p "$CL"
. "$V/node/profile.sh"  # want_profile, post_profile: P's OFFLOAD_PROFILE a tree's run has, and a post's
log() { echo "$(date -u +%FT%TZ) claim $LANE: $*" >> "$L/claim_$LANE.log"; }
est() {  # POINT TREE: minutes, as lane.sh's est
  local m; m=$(awk -v p="$1" -v c="$([[ $2 == hpsn[abdefghjkmnpqrvwz]* || $2 == hps[am][0-9]T ]] && echo 4 || { [[ $2 == hpsn* ]] && echo 3; } || echo 2)" '$1 == p {print $c}' "$V/est.tsv")
  echo "${m:-60}"
}
alive() {  # JOB: a claim's job still running (squeue); unknown counts as alive (ident.sh's)
  local st; st=$(timeout 30 squeue -h -j "$1" -o %T 2> /dev/null) || return 0
  [ -n "$st" ]
}
hand=  # the claim in hand, given back by the trap unless done
give_back() {  # TAG WHY: `hand` cleared first, so a TERM in here never gives it back again (by then, maybe another
  # lane's fresh claim of it); the claim removed in one rename, so none is left without its "by" (a TERM before the
  # rename leaves it whole, ours, taken over once this job has ended; one after it leaves TAG.back.<pid> aside)
  if [ "$hand" = "$1" ]; then hand=; fi
  mv -T "$CL/$1" "$CL/$1.back.$$" 2> /dev/null && rm -f "$CL/$1.back.$$/by" && rmdir "$CL/$1.back.$$" 2> /dev/null
  given="$given$1 "; log "$1 given back: $2"
}
earlier() {  # TAG: "; its post is an earlier run's ..." when RES/TAG's post predates this claim (its "by"): lane.sh moves
  # an earlier run's RES/TAG aside only once its own run ends, so a run that ended before that is told by the old post
  if [ -s "$RES/$1/post.json" ] && [ "$RES/$1/post.json" -ot "$CL/$1/by" ]; then
    echo "; its post is an earlier run's (this run wrote none)"
  fi
}
post_state() {  # TAG: what RES/TAG's post says: "codes" (its exit codes written, client and deployment, [int, int]: 0 or
  # not); without them (rc empty), by the run's own exit code (timed_rc, RES/TAG/bst.json): "timeout" (124: TIMEOUT_S
  # stopped it), "failed N" (another code of its own, 1..127), "killed N" (a signal, 128 + N), "unknown N" (0, or no
  # code known); "none" without a post. codes, timeout and failed are results (done); killed and unknown are not (back)
  [ -s "$RES/$1/post.json" ] || { echo none; return; }
  python3 -B -I -c 'import json, sys
r = json.load(open(sys.argv[1])).get("rc")
if isinstance(r, list) and len(r) == 2 and all(type(x) is int for x in r):
    print("codes")
    sys.exit()
try:
    c = int(json.load(open(sys.argv[2]))["timed_rc"])
except Exception:
    c = None
if c is None or c <= 0:
    print(f"unknown {c}")
else:
    print("timeout" if c == 124 else f"failed {c}" if c <= 127 else f"killed {c}")' \
    "$RES/$1/post.json" "$RES/$1/bst.json" 2> /dev/null || echo "unknown post"
}
is_result() { [[ $1 == codes || $1 == timeout || $1 == failed* ]]; }  # POST_STATE: the run ended by itself
mark_done() {  # TAG POST_STATE: the claim done; one whose post has no exit codes says why it is a result anyway
  if [ "$2" = codes ]; then touch "$CL/$1/done"
  elif [ "$2" = timeout ]; then echo "timed out: run rc 124 (TIMEOUT_S stopped it), its post without exit codes, judged FAILED" > "$CL/$1/done"
  else echo "$2: the run's own exit code, its post without exit codes, judged FAILED" > "$CL/$1/done"; fi
  if [ "$hand" = "$1" ]; then hand=; fi  # after "done": a TERM before this finds the claim done, and leaves it
}
killed_back() {  # TAG WHY POST_STATE: a killed run's claim given back, and its kill counted (RES/claims/TAG.kills, a line
  # a kill, every job's); the TASK_KILL_CAP-th gives the task up instead: done, saying so, no verdict (a task whose runs
  # are always killed takes no more slots)
  local n; if [ "$hand" = "$1" ]; then hand=; fi  # first, as give_back: a TERM in here counts the kill once at most
  echo "${TASK_JOB:-?} $(hostname -s) $LANE $(date -u +%FT%TZ) $3" >> "$CL/$1.kills"; n=$(wc -l < "$CL/$1.kills")
  if [ "$n" -ge "$KILL_CAP" ]; then
    echo "given up: its runs were killed $n times (TASK_KILL_CAP $KILL_CAP), the last $3" > "$CL/$1/done"
    log "$1 given up, done: $2; its runs killed $n times (TASK_KILL_CAP $KILL_CAP)"
  else give_back "$1" "$2; its runs killed $n of $KILL_CAP times"; fi
}
on_exit() {  # the claim in hand: done when its warm try posted a result (killed before the claim was done), else back
  [ -n "$hand" ] && [ ! -e "$CL/$hand/done" ] || return 0
  local st t=$hand old; st=$(post_state "$t"); old=$(earlier "$t")
  if is_result "$st"; then mark_done "$t" "$st"; log "$t done at the lane's end: its warm try had posted ($st$old)"
  elif [ "$st" = none ] || [ -n "$old" ]; then give_back "$t" "the lane ended (signal or exit) before its warm try posted a result ($st$old)"
  else killed_back "$t" "the lane ended (signal or exit) before its warm try posted a result ($st)" "$st"; fi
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
    if [ -e "$CL/$tag/done" ]; then  # done, unless its post has P's OFFLOAD_PROFILE on or off and this tree's runs have
      # the other (lane.sh's done_before alike), and it was never reopened (a TAG.profile.* aside: at most once a task):
      # then one lane alone reopens it, its done claim set aside. A post of no state (none recorded, e.g. HPP.sh refused
      # before timed.sh wrote env.txt; or unreadable, e.g. a re-judge's copy mid-write) leaves it done
      compgen -G "$CL/$tag.profile.*" > /dev/null && continue
      p=$RES/$tag/post.json; [ -s "$RES/$tag/post.v8.json" ] && p=$RES/$tag/post.v8.json
      [ -s "$p" ] || continue
      ps=$(post_profile "$p") pw=$(want_profile "$tree" timed)
      { [ "$ps" = on ] || [ "$ps" = off ]; } && [ "$ps" != "$pw" ] || continue
      mv -T "$CL/$tag" "$CL/$tag.profile.$$" 2> /dev/null || { log "$tag passed over: another lane reopened it first"; continue; }
      if [ ! -e "$CL/$tag.profile.$$/done" ]; then  # what moved is another lane's fresh claim (it reopened it first): back
        mv -T "$CL/$tag.profile.$$" "$CL/$tag" 2> /dev/null && w="put back" || w="NOT put back: $tag exists again (left as $tag.profile.$$)"
        log "$tag passed over: another lane reopened and claimed it before this one's look; $w"; continue
      fi
      log "$tag: done with OFFLOAD_PROFILE $ps, this tree's runs have it $pw: reopened, its done claim set aside as $tag.profile.$$"
    fi
    if [ -d "$CL/$tag" ]; then
      [ -e "$CL/$tag/done" ] && continue
      cj= ch= cl=; read -r cj ch cl _ < "$CL/$tag/by" 2> /dev/null  # none without its "by" (a claim being made)
      if [ -n "${cj:-}" ] && [ "$cj" != "${TASK_JOB:-?}" ] && ! alive "$cj"; then
        # one lane alone takes a stale claim over: the rename succeeds for one; the claim is then made as any other
        mv "$CL/$tag" "$CL/$tag.stale.$$" 2> /dev/null || { log "$tag passed over: another lane took its stale claim over"; continue; }
        mj=; read -r mj _ < "$CL/$tag.stale.$$/by" 2> /dev/null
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
  st=$(post_state "$tag") old=$(earlier "$tag")
  if [ "$st" = none ] || is_result "$st"; then killed=; else killed=1; fi  # a post with no exit codes, ended by a signal or no known code
  if [ -z "$killed" ] && { [ "$st" != none ] || compgen -G "$RES/void/$tag.void*" > /dev/null; }; then
    python3 -B -I "$V/node/task_verdict.py" "$RES" "$tag" "$tree" timed "$H/results/timed" 2>&1 | while read -r l; do log "verdict $l"; done
    for k in r s; do  # the repeats of this point, version and seed (ident.sh's: r checked, s on the timed path), judged again now
      r=${tag:0:10}$k${tag:11:1}
      [ -s "$H/results/ident/$r/post.json" ] &&
        python3 -B -I "$V/node/task_verdict.py" "$H/results/ident" "$r" "$tree" repeat "$H/results/timed" "$RES" 2>&1 | while read -r l; do log "repeat verdict $l"; done
    done
  fi
  if [ -n "$killed" ]; then  # rc empty: no result, judged nothing; the next claim's run sets this one aside (.old<stamp>)
    w="its run was killed ($st): its post has no exit codes (rc empty; lane rc $rc$old), no verdict written"
    if [ -n "$old" ]; then give_back "$tag" "$w"; else killed_back "$tag" "$w" "$st"; fi  # an earlier run's kill: counted then
  elif [ "$st" = codes ]; then
    mark_done "$tag" "$st"; log "$tag done (lane rc $rc$old)"
  elif is_result "$st"; then  # rc empty, but the run ended by itself: 124 at TIMEOUT_S ($to s), or a failure of its own
    mark_done "$tag" "$st"; log "$tag done, recorded FAILED: its post has no exit codes, its run ended by itself ($st$([ "$st" = timeout ] && echo ": stopped at TIMEOUT_S $to s"); lane rc $rc$old)"
  else
    give_back "$tag" "its warm try left no post (lane rc $rc$(compgen -G "$RES/void/$tag.void*" > /dev/null && echo ', a voided try kept'))"
  fi
  hand=
  [ $rc = 3 ] && { log "lane.sh stopped at STOPAT or HARD: the lane ends"; break; }
done
log "lane ends"
