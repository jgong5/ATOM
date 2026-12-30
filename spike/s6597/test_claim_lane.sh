#!/bin/bash
# test_claim_lane.sh: node/claim_lane.sh against a stub lane.sh (stdlib: bash and python3 only), each case in its own temp
# dir. A run killed before its exit codes were written (post.json rc [null, null]) gives its claim back, writes no
# verdict and is never claimed again by that lane; a run with rc [0, 0] or a non-zero code ends as before (claim done,
# its verdict written). Prints one line a check and "N/N pass".
set -u
H=$(cd "$(dirname "$0")" && pwd) pass=0 total=0
check() { total=$((total + 1)); if eval "$2"; then pass=$((pass + 1)); echo "ok   $1"; else echo "FAIL $1"; fi; }
run_case() {  # NAME RC_JSON: one task run by the claim lane whose stub lane.sh posts RC_JSON; sets T
  T=$(mktemp -d "/tmp/test_claim_lane.$1.XXXX")
  mkdir -p "$T/V/node" "$T/L" "$T/RES" "$T/home/agent_team/s6597/results/ident"
  cp "$H/est.tsv" "$T/V/"; cp "$H/node/claim_lane.sh" "$T/V/node/"
  cat > "$T/V/node/lane.sh" << EOF
#!/bin/bash
read -r kind point tree tag to < "\$6"
echo run >> "\$RES/runs_\$tag"
mkdir -p "\$RES/\$tag"; echo '{"tag": "'\$tag'", "rc": $2}' > "\$RES/\$tag/post.json"
EOF
  printf 'import sys, pathlib\npathlib.Path(sys.argv[1], sys.argv[2], "verdict6597.json").write_text("judged")\n' > "$T/V/node/task_verdict.py"
  printf 'timed c16 hpsna7 HP_c016_a7t1 1680\n' > "$T/tasks.txt"
  HOME=$T/home L=$T/L V=$T/V RES=$T/RES STOPAT=$(($(date +%s) + 3600)) TASK_JOB=1 \
    bash "$T/V/node/claim_lane.sh" T1 0-15 128-143 63 63 "$T/tasks.txt" > /dev/null 2>&1
}
run_case killed '[null, null]'
check "killed (rc empty): the claim is given back" '[ ! -e "$T/RES/claims/HP_c016_a7t1" ]'
check "killed: no verdict written" '[ ! -e "$T/RES/HP_c016_a7t1/verdict6597.json" ]'
check "killed: run once, not claimed again by this lane" '[ "$(wc -l < "$T/RES/runs_HP_c016_a7t1")" = 1 ]'
check "killed: the log says why" 'grep -q "its run was killed: its post has no exit codes" "$T/L/claim_T1.log"'
run_case ok '[0, 0]'
check "rc [0, 0]: the claim is done" '[ -e "$T/RES/claims/HP_c016_a7t1/done" ]'
check "rc [0, 0]: its verdict written" '[ -e "$T/RES/HP_c016_a7t1/verdict6597.json" ]'
run_case failed '[1, 0]'
check "rc [1, 0]: the claim is done, as before" '[ -e "$T/RES/claims/HP_c016_a7t1/done" ]'
check "rc [1, 0]: its verdict written, as before" '[ -e "$T/RES/HP_c016_a7t1/verdict6597.json" ]'
run_case half '[0, null]'
check "rc [0, null] (one code missing): the claim is given back" '[ ! -e "$T/RES/claims/HP_c016_a7t1" ]'
echo "$pass/$total pass"
[ "$pass" = "$total" ]
