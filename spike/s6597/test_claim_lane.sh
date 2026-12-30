#!/bin/bash
# test_claim_lane.sh: node/claim_lane.sh against a stub lane.sh (stdlib: bash and python3 only), each case in its own temp
# dir. A post without exit codes (post.json rc [null, null]) goes by the run's own code (bst.json timed_rc): killed by
# a signal (137, 143) or no code known, the claim is given back, no verdict written, never claimed again by that lane;
# 124 (TIMEOUT_S) or another code of the run's own (1) is a result: claim done, saying so, its verdict written. A run
# with rc [0, 0] or a non-zero code ends as before (claim done, its verdict written). Prints one line a check, "N/N pass".
set -u
H=$(cd "$(dirname "$0")" && pwd) pass=0 total=0
check() { total=$((total + 1)); if eval "$2"; then pass=$((pass + 1)); echo "ok   $1"; else echo "FAIL $1"; fi; }
run_case() {  # NAME RC_JSON [TIMED_RC [TERM]]: one task run by the claim lane whose stub lane.sh posts RC_JSON (and,
  # given TIMED_RC, the run's own exit code in bst.json, as lane.sh's bst_post.py writes it: a string; given TERM, the
  # stub then sends the claim lane TERM, so its trap ends the claim in hand); sets T
  T=$(mktemp -d "/tmp/test_claim_lane.$1.XXXX")
  mkdir -p "$T/V/node" "$T/L" "$T/RES" "$T/home/agent_team/s6597/results/ident"
  cp "$H/est.tsv" "$T/V/"; cp "$H/node/claim_lane.sh" "$T/V/node/"
  cat > "$T/V/node/lane.sh" << EOF
#!/bin/bash
read -r kind point tree tag to < "\$6"
echo run >> "\$RES/runs_\$tag"
mkdir -p "\$RES/\$tag"; echo '{"tag": "'\$tag'", "rc": $2}' > "\$RES/\$tag/post.json"
EOF
  [ -n "${3:-}" ] && printf '%s\n' "echo '{\"tag\": \"x\", \"timed_rc\": \"$3\"}' > \"\$RES/\$tag/bst.json\"" >> "$T/V/node/lane.sh"
  [ -n "${4:-}" ] && echo 'kill -TERM $PPID' >> "$T/V/node/lane.sh"
  printf 'import sys, pathlib\npathlib.Path(sys.argv[1], sys.argv[2], "verdict6597.json").write_text("judged")\n' > "$T/V/node/task_verdict.py"
  printf 'timed c16 hpsna7 HP_c016_a7t1 1680\n' > "$T/tasks.txt"
  HOME=$T/home L=$T/L V=$T/V RES=$T/RES STOPAT=$(($(date +%s) + 3600)) TASK_JOB=1 \
    bash "$T/V/node/claim_lane.sh" T1 0-15 128-143 63 63 "$T/tasks.txt" > /dev/null 2>&1
}
C=HP_c016_a7t1
run_case killed '[null, null]' 137
check "killed (rc empty, run rc 137): the claim is given back" '[ ! -e "$T/RES/claims/$C" ]'
check "killed 137: no verdict written" '[ ! -e "$T/RES/$C/verdict6597.json" ]'
check "killed 137: run once, not claimed again by this lane" '[ "$(wc -l < "$T/RES/runs_$C")" = 1 ]'
check "killed 137: the log says why" 'grep -q "its run was killed (killed 137): its post has no exit codes" "$T/L/claim_T1.log"'
run_case term '[null, null]' 143
check "killed (rc empty, run rc 143): the claim is given back" '[ ! -e "$T/RES/claims/$C" ]'
check "killed 143: no verdict written" '[ ! -e "$T/RES/$C/verdict6597.json" ]'
run_case nocode '[null, null]'
check "rc empty, no run code known (no bst.json): the claim is given back" '[ ! -e "$T/RES/claims/$C" ]'
run_case timeout '[null, null]' 124
check "timed out (rc empty, run rc 124): the claim is done" '[ -e "$T/RES/claims/$C/done" ]'
check "timed out: recorded as a timeout in the claim" 'grep -q "^timed out: run rc 124" "$T/RES/claims/$C/done"'
check "timed out: its verdict written" '[ -e "$T/RES/$C/verdict6597.json" ]'
check "timed out: run once" '[ "$(wc -l < "$T/RES/runs_$C")" = 1 ]'
check "timed out: the log says recorded FAILED, stopped at TIMEOUT_S" 'grep -q "done, recorded FAILED: .*(timeout: stopped at TIMEOUT_S 1680 s" "$T/L/claim_T1.log"'
run_case fail1 '[null, null]' 1
check "rc empty, run rc 1 (a failure of its own): the claim is done" '[ -e "$T/RES/claims/$C/done" ]'
check "run rc 1: its verdict written" '[ -e "$T/RES/$C/verdict6597.json" ]'
run_case ok '[0, 0]' 0
check "rc [0, 0]: the claim is done" '[ -e "$T/RES/claims/$C/done" ]'
check "rc [0, 0]: its verdict written" '[ -e "$T/RES/$C/verdict6597.json" ]'
check "rc [0, 0]: done is the empty marker, as before" '[ ! -s "$T/RES/claims/$C/done" ]'
run_case failed '[1, 0]' 1
check "rc [1, 0]: the claim is done, as before" '[ -e "$T/RES/claims/$C/done" ]'
check "rc [1, 0]: its verdict written, as before" '[ -e "$T/RES/$C/verdict6597.json" ]'
run_case half '[0, null]' 137
check "rc [0, null] (one code missing), run rc 137: the claim is given back" '[ ! -e "$T/RES/claims/$C" ]'
run_case trap_timeout '[null, null]' 124 TERM
check "TERM after a timed-out post (the trap): the claim is done, as a timeout" 'grep -q "^timed out: run rc 124" "$T/RES/claims/$C/done"'
run_case trap_killed '[null, null]' 137 TERM
check "TERM after a killed post (the trap): the claim is given back" '[ ! -e "$T/RES/claims/$C" ] && grep -q "before its warm try posted a result (killed 137)" "$T/L/claim_T1.log"'
echo "$pass/$total pass"
[ "$pass" = "$total" ]
