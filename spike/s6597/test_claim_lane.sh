#!/bin/bash
# test_claim_lane.sh: node/claim_lane.sh against a stub lane.sh (stdlib: bash and python3 only), each case in its own temp
# dir $TMPDIR/test_claim_lane.* (TMPDIR default /tmp), all removed at the end. A post without exit codes (post.json rc [null, null]) goes by the
# run's own code (bst.json timed_rc): killed by a signal (137, 143), 0, not a number or not there, or a post only partly
# written, the claim is given back, no verdict written, never claimed again by that lane; 124 (TIMEOUT_S) or another
# code of the run's own (1) is a result: claim done, saying so, its verdict written. A run with rc [0, 0] or a non-zero
# code ends as before (claim done, its verdict written). The trap (TERM) ends the claim in hand alike, before or after
# a post; an earlier run's post is named as such; a TERM between a give-back and its end never gives back another lane's
# fresh claim; a task's kills are counted (RES/claims/TAG.kills) and the TASK_KILL_CAP-th gives it up (done, saying so);
# a done claim whose post has P's OFFLOAD_PROFILE in the other state (or none recorded) for its tree's runs is reopened
# and run again (node/profile.sh, as lane.sh's done_before), else it stays done. Prints one line a check, "N/N pass".
set -u
H=$(cd "$(dirname "$0")" && pwd) pass=0 total=0 C=HP_c016_a7t1 dirs=()
trap 'rm -rf ${dirs[@]+"${dirs[@]}"}' EXIT
check() { total=$((total + 1)); if eval "$2"; then pass=$((pass + 1)); echo "ok   $1"; else echo "FAIL $1"; fi; }
run_case() {  # NAME POST [TIMED_RC]: one task run by the claim lane; sets T. Its stub lane.sh posts POST, an rc as JSON,
  # "-" (no post) or raw:TEXT (a post.json of TEXT, as one cut short), and given TIMED_RC, the run's own exit code in
  # bst.json (a string, as lane.sh's bst_post.py writes it). Options from the environment: TERM_LANE=1, the stub then
  # sends the claim lane TERM (its trap ends the claim in hand); LANE_RC, the stub's exit code; OLD=RC (OLD_TRC), an
  # earlier run's post (and its timed_rc) there before the claim, an hour old; KILLS=N, N kills counted before (as other
  # jobs' lanes count them); TASK_KILL_CAP, as the claim lane reads it; RACE=1, mv and rmdir wrapped so that
  # once the claim is gone another lane claims it at once and the claim lane gets TERM (inside its give-back);
  # DONE_POST=JSON, the task done before (its claim with "done", RES/TAG/post.json of those fields, counted); DROPS=1,
  # the tree's cell drops OFFLOAD_PROFILE (cells/HPP.sh from v12b); KEEP_PROFILE_TREES as profile.sh reads it;
  # RAW_V8=TEXT, a post.v8.json of TEXT beside it (a re-judge's copy cut short); REOPENED=1, the task reopened once
  # before (TAG.profile.99 aside); RACE_REOPEN=1, mv wrapped so that just before the claim lane's reopen another lane
  # reopens the task and claims it afresh (its done claim aside as TAG.profile.A, a new claim of job OTHER)
  T=$(mktemp -d "${TMPDIR:-/tmp}/test_claim_lane.$1.XXXX"); dirs+=("$T")
  mkdir -p "$T/V/node" "$T/L" "$T/RES" "$T/home/agent_team/s6597/results/ident" "$T/bin"
  cp "$H/est.tsv" "$H/rules.py" "$T/V/"; cp "$H/node/claim_lane.sh" "$T/V/node/"
  [ -s "$H/node/profile.sh" ] && cp "$H/node/profile.sh" "$T/V/node/"
  mkdir -p "$T/B/tree/hpsna7/ATOM/spike/cells"
  [ -n "${DROPS:-}" ] && echo 'if [ -z "${HPP_KEEP_OFFLOAD_PROFILE:-}" ]; then :; fi' > "$T/B/tree/hpsna7/ATOM/spike/cells/HPP.sh"
  {
    echo '#!/bin/bash'
    echo 'read -r kind point tree tag to < "$6"'
    echo 'echo run >> "$RES/runs_$tag"'
    case $2 in
      -) ;;
      raw:*) printf 'mkdir -p "$RES/$tag"; printf %%s %q > "$RES/$tag/post.json"\n' "${2#raw:}" ;;
      *) printf 'mkdir -p "$RES/$tag"; echo %q > "$RES/$tag/post.json"\n' "{\"tag\": \"x\", \"rc\": $2}" ;;
    esac
    [ -n "${3:-}" ] && printf 'echo %q > "$RES/$tag/bst.json"\n' "{\"tag\": \"x\", \"timed_rc\": \"$3\"}"
    [ -n "${TERM_LANE:-}" ] && echo 'kill -TERM $PPID'
    echo "exit ${LANE_RC:-0}"
  } > "$T/V/node/lane.sh"
  printf 'import sys, pathlib\npathlib.Path(sys.argv[1], sys.argv[2], "verdict6597.json").write_text("judged")\n' > "$T/V/node/task_verdict.py"
  printf 'timed c16 hpsna7 %s 1680\n' "$C" > "$T/tasks.txt"
  if [ -n "${OLD:-}" ]; then
    mkdir -p "$T/RES/$C"; echo "{\"tag\": \"x\", \"rc\": $OLD}" > "$T/RES/$C/post.json"
    [ -n "${OLD_TRC:-}" ] && echo "{\"timed_rc\": \"$OLD_TRC\"}" > "$T/RES/$C/bst.json"
    touch -d '1 hour ago' "$T/RES/$C"/*
  fi
  if [ -n "${DONE_POST:-}" ]; then
    mkdir -p "$T/RES/claims/$C" "$T/RES/$C"; echo "0 other T0 then" > "$T/RES/claims/$C/by"; touch "$T/RES/claims/$C/done"
    python3 -c 'import json, sys; print(json.dumps({"rc": [0, 0], "verdict": {"counted": True}, **json.loads(sys.argv[1])}))' \
      "$DONE_POST" > "$T/RES/$C/post.json"
  fi
  [ -n "${RAW_V8:-}" ] && printf %s "$RAW_V8" > "$T/RES/$C/post.v8.json"
  [ -n "${REOPENED:-}" ] && mkdir -p "$T/RES/claims/$C.profile.99" && touch "$T/RES/claims/$C.profile.99/done"
  if [ -n "${RACE_REOPEN:-}" ]; then
    touch "$T/race"
    printf '#!/bin/bash
if [ -e %q ] && [ "$2" = %q ] && [[ $3 == %q.profile.* ]]; then
  rm -f %q; %q -T "$2" "$2.profile.A"; mkdir "$2" && echo "OTHER host T9 now" > "$2/by"
fi
exec %q "$@"
' \
      "$T/race" "$T/RES/claims/$C" "$T/RES/claims/$C" "$T/race" "$(type -P mv)" "$(type -P mv)" > "$T/bin/mv"
    chmod +x "$T/bin/mv"
  fi
  mkdir -p "$T/RES/claims"; for _ in $(seq 1 "${KILLS:-0}"); do echo "0 other T0 then killed 137" >> "$T/RES/claims/$C.kills"; done
  if [ -n "${RACE:-}" ]; then
    touch "$T/race"
    for c in mv rmdir; do
      printf '#!/bin/bash\n%q "$@"; r=$?\nif [ -e %q ] && [ ! -e %q ]; then\n  rm -f %q; mkdir %q && echo "OTHER host T9 now" > %q/by; kill -TERM $PPID\nfi\nexit $r\n' \
        "$(type -P $c)" "$T/race" "$T/RES/claims/$C" "$T/race" "$T/RES/claims/$C" "$T/RES/claims/$C" > "$T/bin/$c"
      chmod +x "$T/bin/$c"
    done
  fi
  PATH=$T/bin:$PATH HOME=$T/home L=$T/L V=$T/V RES=$T/RES B=$T/B STOPAT=$(($(date +%s) + 3600)) TASK_JOB=1 \
    bash "$T/V/node/claim_lane.sh" T1 0-15 128-143 63 63 "$T/tasks.txt" > /dev/null 2>&1
}
back='[ ! -e "$T/RES/claims/$C" ]' done_='[ -e "$T/RES/claims/$C/done" ]'
judged='[ -e "$T/RES/$C/verdict6597.json" ]' unjudged='[ ! -e "$T/RES/$C/verdict6597.json" ]'
logs() { echo "grep -qF $(printf %q "$1") \"\$T/L/claim_T1.log\""; }
run_case killed '[null, null]' 137
check "killed (rc empty, run rc 137): the claim is given back" "$back"
check "killed 137: no verdict written" "$unjudged"
check "killed 137: run once, not claimed again by this lane" '[ "$(wc -l < "$T/RES/runs_$C")" = 1 ]'
check "killed 137: the log says why" "$(logs "its run was killed (killed 137): its post has no exit codes")"
check "killed 137: its kill counted, 1 of the cap 3" '[ "$(wc -l < "$T/RES/claims/$C.kills")" = 1 ]'" && $(logs "its runs killed 1 of 3 times")"
run_case term '[null, null]' 143
check "killed (rc empty, run rc 143): the claim is given back" "$back"
check "killed 143: no verdict written" "$unjudged"
run_case nocode '[null, null]'
check "rc empty, no run code known (no bst.json): the claim is given back" "$back"
run_case zero '[null, null]' 0
check "rc empty, run rc 0: the claim is given back" "$back && $(logs "(unknown 0)")"
run_case nan '[null, null]' abc
check "rc empty, run rc not a number: the claim is given back" "$back && $(logs "(unknown None)")"
run_case partial 'raw:{"tag": "HP_c016_a7t1", "rc": [0'
check "a post only partly written: the claim is given back, no verdict" "$back && $unjudged && $(logs "(unknown post)")"
run_case timeout '[null, null]' 124
check "timed out (rc empty, run rc 124): the claim is done" "$done_"
check "timed out: recorded as a timeout in the claim" 'grep -q "^timed out: run rc 124" "$T/RES/claims/$C/done"'
check "timed out: its verdict written" "$judged"
check "timed out: run once" '[ "$(wc -l < "$T/RES/runs_$C")" = 1 ]'
check "timed out: the log says recorded FAILED, stopped at TIMEOUT_S" "$(logs "done, recorded FAILED: its post has no exit codes, its run ended by itself (timeout: stopped at TIMEOUT_S 1680 s")"
run_case fail1 '[null, null]' 1
check "rc empty, run rc 1 (a failure of its own): the claim is done" "$done_"
check "run rc 1: its verdict written" "$judged"
run_case ok '[0, 0]' 0
check "rc [0, 0]: the claim is done" "$done_"
check "rc [0, 0]: its verdict written" "$judged"
check "rc [0, 0]: done is the empty marker, as before" '[ ! -s "$T/RES/claims/$C/done" ]'
run_case failed '[1, 0]' 1
check "rc [1, 0]: the claim is done, as before" "$done_"
check "rc [1, 0]: its verdict written, as before" "$judged"
run_case half '[0, null]' 137
check "rc [0, null] (one code missing), run rc 137: the claim is given back" "$back"
TERM_LANE=1 run_case trap_timeout '[null, null]' 124
check "TERM after a timed-out post (the trap): the claim is done, as a timeout" 'grep -q "^timed out: run rc 124" "$T/RES/claims/$C/done"'
TERM_LANE=1 run_case trap_killed '[null, null]' 137
check "TERM after a killed post (the trap): the claim is given back" "$back && $(logs "before its warm try posted a result (killed 137)")"
TERM_LANE=1 run_case trap_nopost -
check "TERM before lane.sh posts (the trap): the claim is given back, no verdict" "$back && $unjudged && $(logs "before its warm try posted a result (none)")"
OLD='[null, null]' OLD_TRC=137 LANE_RC=90 run_case old_killed -
check "an earlier killed run's post, this run dead before its own (exit 90): given back" "$back && $unjudged"
check "  the log names the post an earlier run's" "$(logs "its run was killed (killed 137): its post has no exit codes (rc empty; lane rc 90; its post is an earlier run's (this run wrote none))")"
check "  an earlier run's kill is not counted again" '[ ! -e "$T/RES/claims/$C.kills" ]'
KILLS=2 run_case cap '[null, null]' 137
check "the third kill of a task (TASK_KILL_CAP 3): given up, done, saying so, no verdict" "$done_ && $unjudged"' && grep -q "^given up: its runs were killed 3 times (TASK_KILL_CAP 3), the last killed 137" "$T/RES/claims/$C/done"'
KILLS=1 TASK_KILL_CAP=2 TERM_LANE=1 run_case cap_trap '[null, null]' 143
check "TASK_KILL_CAP 2, the second kill met by the trap: given up as well" "$done_"' && grep -q "^given up: its runs were killed 2 times (TASK_KILL_CAP 2), the last killed 143" "$T/RES/claims/$C/done"'
KILLS=5 run_case cap_counted '[0, 0]' 0
check "a run that posts its codes is judged and done whatever its kills before" "$done_ && $judged"' && [ ! -s "$T/RES/claims/$C/done" ]'
OLD='[0, 0]' run_case old_counted -
check "an earlier run's post with its codes (lane.sh: done before, skipped): done, as before" "$done_ && $judged"
check "  the log names the post an earlier run's" "$(logs "done (lane rc 0; its post is an earlier run's (this run wrote none))")"
RACE=1 run_case race '[null, null]' 137
check "TERM inside the give-back, another lane's claim made at once: that claim is left whole" '[ "$(cut -d" " -f1 "$T/RES/claims/$C/by" 2> /dev/null)" = OTHER ]'
ran='[ -s "$T/RES/runs_$C" ]' notrun='[ ! -e "$T/RES/runs_$C" ]'
DONE_POST='{}' DROPS=1 KEEP_PROFILE_TREES= run_case reopen '[0, 0]' 0
check "a done task, its post from before the field (on), its tree now off: reopened and run" "$ran && $done_"' && ls -d "$T/RES/claims/$C.profile."* > /dev/null 2>&1'
check "  the log says why" "$(logs "done with OFFLOAD_PROFILE on, this tree's runs have it off: reopened")"
DONE_POST='{"offload_profile": null}' DROPS=1 KEEP_PROFILE_TREES= run_case reopen_none '[0, 0]' 0
check "a done task whose post recorded no state (None), its tree off: not reopened, stays done" "$notrun && $done_"
DONE_POST='{}' RAW_V8='{"offload_profile": "o' DROPS=1 KEEP_PROFILE_TREES= run_case reopen_unreadable '[0, 0]' 0
check "a done task whose post.v8.json is cut short (unreadable): not reopened, stays done" "$notrun && $done_"
DONE_POST='{}' REOPENED=1 DROPS=1 KEEP_PROFILE_TREES= run_case reopen_twice '[0, 0]' 0
check "a done task reopened once before (TAG.profile.* aside): not reopened again" "$notrun && $done_"
DONE_POST='{}' RACE_REOPEN=1 DROPS=1 KEEP_PROFILE_TREES= run_case reopen_race '[0, 0]' 0
check "another lane's reopen and fresh claim between the look and the move: that claim left whole, not run here" \
  '[ "$(cut -d" " -f1 "$T/RES/claims/$C/by" 2> /dev/null)" = OTHER ] && [ -e "$T/RES/claims/$C.profile.A/done" ]'" && $notrun"
check "  the log says so" "$(logs "passed over: another lane reopened and claimed it before this one's look; put back")"
DONE_POST='{}' DROPS=1 KEEP_PROFILE_TREES=hpsna7 run_case keep '[0, 0]' 0
check "the same, the tree in KEEP_PROFILE_TREES (on): stays done, not run" "$notrun && $done_"
DONE_POST='{"offload_profile": "off"}' DROPS=1 KEEP_PROFILE_TREES= run_case same_off '[0, 0]' 0
check "a done task whose post is off, its tree off: stays done, not run" "$notrun && $done_"
DONE_POST='{}' KEEP_PROFILE_TREES= run_case old_cell '[0, 0]' 0
check "a done task, its post on, its tree's cell from before v12b (on): stays done, as before" "$notrun && $done_"
echo "$pass/$total pass"
[ "$pass" = "$total" ]
