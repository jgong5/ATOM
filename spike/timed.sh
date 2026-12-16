#!/bin/bash
# timed.sh CELL POINT TAG: one timed simulated run of CELL's graded POINT, inside the timing container
# xingjche_s4921_g08 (cpuset 48-63), from /, at nice 0, holding the CPU set's lock for the run and nothing longer.
# spike/cells/CELL.sh defines serve OUT (the deployment, in the foreground) and client OUT (the graded client run),
# from POINT and the tree T. Writes OUT=$RUNS/TAG/{timed.json,sample.json,serve.log,client.log} and appends one line
# to $RUNS/results.tsv: cell, point, tag, sim window, warmup, sim startup, run-queue share, outside share, head.
# K>1 instances (spike/k.sh) export SPIKE_TAG and NOLOCK=1 and sample once around all of them.
set -uo pipefail
CELL=${1:?cell} POINT=${2:?point} TAG=${3:?tag}
HERE=$(cd "$(dirname "$0")" && pwd)
T=${T:?T names the measured tree}; RUNS=${RUNS:-/var/tmp/xingjche_spk/4921/runs}; CPUS=${CPUS:-48-63}
OUT=$RUNS/$TAG; [ -e "$OUT" ] && { echo "refused: $OUT exists"; exit 1; }
mkdir -p "$OUT"
export SPIKE_TAG=${SPIKE_TAG:-$TAG} PYTHONDONTWRITEBYTECODE=1
. "$HERE/cells/$CELL.sh"
if [ -z "${NOLOCK:-}" ]; then
  exec 9>"/var/tmp/xingjche_spk/cpus$CPUS.lock"; flock 9
  python3 -I "$HERE/sample.py" "$OUT/sample.json" "$CPUS" & SAMPLER=$!
fi
t0=$(date +%s.%N)
serve "$OUT" > "$OUT/serve.log" 2>&1 & SERVER=$!
until [ -s "$OUT/server.json" ]; do
  kill -0 $SERVER 2>/dev/null || { echo "$TAG: the deployment left before it answered"; tail -5 "$OUT/serve.log"; break; }
  sleep 1
done
t1=$(date +%s.%N)
client "$OUT" > "$OUT/client.log" 2>&1; crc=$?
[ $crc = 0 ] || kill $SERVER 2>/dev/null
wait $SERVER; drc=$?
t2=$(date +%s.%N)
[ -n "${SAMPLER:-}" ] && { kill -TERM $SAMPLER; wait $SAMPLER; exec 9>&-; }
python3 -I - "$OUT/timed.json" "$t0" "$t1" "$t2" $crc $drc <<'EOF'
import json, sys
o, t0, t1, t2, c, d = sys.argv[1], *map(float, sys.argv[2:5]), *map(int, sys.argv[5:])
json.dump({"startup_s": round(t1 - t0, 1), "wall_s": round(t2 - t0, 1), "client_rc": c, "deploy_rc": d}, open(o, "w"))
EOF
w=$(python3 -I "$HERE/window.py" "$OUT")
s=$( [ -s "$OUT/sample.json" ] && python3 -I -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d["rq_share"], d["outside_share"], sep="\t")' "$OUT/sample.json" || printf '-\t-')
printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$CELL" "$POINT" "$TAG" "$(echo "$w" | cut -f2-5)" "$s" "$(cat "$T/.compass-commit" 2>/dev/null | cut -c1-12)" >> "$RUNS/results.tsv"
echo "$TAG: client rc=$crc deploy rc=$drc; $w; $s"
[ $crc = 0 ] && [ $drc = 0 ]
