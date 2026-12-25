#!/bin/bash
# timed.sh CELL POINT TAG: one simulated run of CELL's graded POINT, in the timing container, from /. Its caller holds
# the CPU set's lock on the host for the run (spike/queue.sh); K>1 instances (spike/k.sh) set NOSAMPLE=1 and are sampled
# once around all of them. spike/cells/CELL.sh defines serve OUT (the deployment, in the foreground) and client OUT
# (the graded client run, ending with the deployment's stop) from POINT, the measured tree T (the one holding this
# script) and the inputs IN. Writes RUNS/TAG/: sim/ (the run), timed.json (startup: launch to server.json; wall: launch
# to the deployment's exit), sample.json (spike/sample.py over CPUS, SIBS; its "window" shares over the aiperf window),
# serve.log, client.log; prints window.py's line and spike/hits.py's. Appends a row to RUNS/results.tsv: tag, cell, point,
# head, client rc, deploy rc, window s, warmup s, startup s, wall s, and over the window: run-queue share, outside share,
# sibling share; then peak RSS GiB, profiled requests and GPU prefix hit rate.
set -uo pipefail
CELL=${1:?cell} POINT=${2:?point} TAG=${3:?tag}
HERE=$(cd "$(dirname "$0")" && pwd)
export T=${T:-$(cd "$HERE/.." && pwd)} IN=${IN:-/tmp/xingjche_spk/4921/in}
RUNS=${RUNS:-/tmp/xingjche_spk/4921/runs} CPUS=${CPUS:?the timing set} SIBS=${SIBS:?its sibling threads}
R=$RUNS/$TAG OUT=$RUNS/$TAG/sim
[ -e "$R" ] && { echo "refused: $R exists"; exit 1; }
mkdir -p "$R"
export SPIKE_TAG=$TAG PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$T GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0='*'
export ATOMESH=${ATOMESH:-$IN/atomesh} AITER_LOG_LEVEL=WARNING
mkdir -p "${HOME:-/tmp/home}"
ulimit -n 1048576 2>/dev/null || ulimit -n 65536
cd /
[ "$(python3 -c 'import atom; print(atom.__file__)')" = "$T/atom/__init__.py" ] || { echo "refused: atom does not resolve under $T"; exit 1; }
. "$HERE/cells/$CELL.sh"
env | grep -E '^(COMPASS_|ATOM|AITER_|PYTHON|HARNESS_|MODEL|TRACES|AIPERF_|PREFILL_ENV|DECODE_ENV|OMP_|TOKENIZERS|SPIKE_)' | sort > "$R/env.txt"
[ -n "${NOSAMPLE:-}" ] || { python3 -I "$HERE/sample.py" "$R/sample.json" "$CPUS" "$SIBS" & SAMPLER=$!; }
echo "$(date -u +%FT%TZ) $TAG: $CELL $POINT, tree $T ($(git -C "$T" rev-parse --short=12 HEAD)), CPUs $(taskset -cp $$ | sed 's/.*: //'), nice $(nice), load $(cut -d' ' -f1-3 /proc/loadavg)" > "$R/timed.log"
t0=$(date +%s.%N)
serve "$OUT" > "$R/serve.log" 2>&1 & SERVER=$!
until [ -s "$OUT/server.json" ]; do
  kill -0 $SERVER 2>/dev/null || { echo "$TAG: the deployment left before it answered: $(tail -3 "$R/serve.log" | tr '\n' ' ' | cut -c1-600)" | tee -a "$R/timed.log"; break; }
  sleep 1
done
t1=$(date +%s.%N)
crc=1; [ -s "$OUT/server.json" ] && { client "$OUT" > "$R/client.log" 2>&1; crc=$?; }
[ $crc = 0 ] || kill $SERVER 2>/dev/null
wait $SERVER; drc=$?
t2=$(date +%s.%N)
[ -n "${SAMPLER:-}" ] && { kill -TERM $SAMPLER; wait $SAMPLER; }
python3 -I - "$R/timed.json" "$t0" "$t1" "$t2" $crc $drc <<'PY'
import json, sys
o, t0, t1, t2, c, d = sys.argv[1], *map(float, sys.argv[2:5]), *map(int, sys.argv[5:])
json.dump({"startup_s": round(t1 - t0, 1), "wall_s": round(t2 - t0, 1), "client_rc": c, "deploy_rc": d}, open(o, "w"))
PY
w=$(python3 -I "$HERE/window.py" "$OUT")
h=$(python3 "$HERE/hits.py" "$OUT" 2>"$R/hits.err" | tail -1)
echo "$(date -u +%FT%TZ) $TAG: client rc=$crc deploy rc=$drc; $w; ${h:-no hits}" | tee -a "$R/timed.log"
st=$(echo "$w" | grep -o 'start=[^[:space:]]*' | cut -d= -f2) en=$(echo "$w" | grep -o 'end=[^[:space:]]*' | cut -d= -f2)
[ -s "$R/sample.json" ] && [ -n "$st" ] && [ -n "$en" ] && python3 -I "$HERE/sample.py" --window "$R/sample.json" "$st" "$en" | sed "s/^/$TAG window shares: /" | tee -a "$R/timed.log"
python3 -I - "$R" "$CELL" "$POINT" "$(git -C "$T" rev-parse --short=12 HEAD)" "$w" "$h" >> "$RUNS/results.tsv" <<'PY'
import json, os, sys
r, cell, point, head, w, h = sys.argv[1:]
f = dict(x.split("=", 1) for x in (w + "\t" + h).split("\t")[1:] if "=" in x)
t = json.load(open(os.path.join(r, "timed.json")))
s = json.load(open(os.path.join(r, "sample.json"))) if os.path.isfile(os.path.join(r, "sample.json")) else {}
rss = max(s.get("rss_peak_bytes", {}).values(), default=None)
s = {**s, **s.get("window", {})}  # the shares over the aiperf window where it is known
print("\t".join(map(str, [os.path.basename(r), cell, point, head, t["client_rc"], t["deploy_rc"], f.get("window", "-"),
      f.get("warmup", "-"), t["startup_s"], t["wall_s"], s.get("rq_share", "-"), s.get("outside_share", "-"),
      s.get("sibling_share", "-"), "-" if rss is None else round(rss / 2**30, 2), f.get("requests", "-"),
      f.get("gpu_hit", "-")])))
PY
[ $crc = 0 ] && [ $drc = 0 ]
