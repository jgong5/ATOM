#!/bin/bash
# test_causality.sh: node/causality.py's exemption for a finished client's final NER (ctrix, 12-29), on stub runs
# (python3 -B -I, g27): two clients and that row exempt (OK, exempt 1); a finite row moving back still fails; with one
# client nothing is exempt; an NER at an instant the LP never reached is not exempt. "N/N pass".
set -u
H=$(cd "$(dirname "$0")" && pwd) T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
ok=0 n=0
mk() {  # DIR CLIENTS ROWS...
  local d=$1 k=$2; shift 2; mkdir -p "$d/sim/artifacts"
  for i in $(seq 1 "$k"); do mkdir -p "$d/sim/client-$i"
    echo '{"schedule": {"ended_by": "end_workload", "refusals": {"reasons": []}}}' > "$d/sim/client-$i/summary.json"; done
  echo '{}' > "$d/sim/artifacts/profile_export.jsonl"
  { echo "lp t0 t1 kind recovered x"; printf '%s\n' "$@"; } > "$d/sim/step_table.txt"
}
case_() {  # WANT_RC DESCRIPTION DIR [EXEMPT]
  python3 -B -I "$H/node/causality.py" "$3" > "$T/o.txt" 2>&1; rc=$?
  local ex; ex=$(python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["step_table"]["exempt_client_end"])' "$3/causality.json")
  n=$((n + 1)); if [ $rc = "$1" ] && [ "$ex" = "${4:-0}" ]; then ok=$((ok + 1)); echo "PASS $2"; else echo "FAIL $2 (rc $rc, exempt $ex)"; cat "$T/o.txt"; fi
}
base=("traffic 0.0 10.0 TAR - x" "traffic 10.0 20.0 TAR - x" "traffic 20.0 30.0 TAR - x")
mk "$T/a" 2 "${base[@]}" "traffic 20.0 inf NER - x"; case_ 0 "two clients: the first's final NER at its end instant is exempt" "$T/a" 1
mk "$T/b" 2 "${base[@]}" "traffic 20.0 inf NER - x" "traffic 15.0 25.0 TAR - x"; case_ 1 "a finite row moving back still fails" "$T/b" 1
mk "$T/c" 1 "${base[@]}" "traffic 20.0 inf NER - x"; case_ 1 "one client: nothing is exempt" "$T/c" 0
mk "$T/d" 2 "${base[@]}" "traffic 17.0 inf NER - x"; case_ 1 "an NER at an instant the LP never reached is not exempt" "$T/d" 0
mk "$T/e" 2 "${base[@]}" "traffic 20.0 inf NER - x" "traffic 10.0 inf NER - x"; case_ 1 "a second exemption past clients - 1 fails" "$T/e" 1
echo "$ok/$n pass"; [ $ok = $n ]
