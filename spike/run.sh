#!/bin/bash
# run.sh CELL POINT ARM TAG: one simulated run of CELL's graded POINT (spike/points.tsv) under host-form arm ARM, from /
# in an untimed container: a, the max form, the default; b, the additive form (`compass run --host-additive`); c, no host
# laws (no --host-laws). spike/cells/CELL.sh defines serve OUT and client OUT from POINT, the tree T (the one holding this
# script) and the inputs IN, taking the arm's host-law flags from `host`. Writes RUNS/TAG/: sim/ (the run), env.txt,
# serve.log, client.log, run.log. SMOKE_S: that many graded seconds instead of the point's.
set -uo pipefail
CELL=${1:?cell} POINT=${2:?point} ARM=${3:?arm} TAG=${4:?tag}
case $ARM in a | b | c) ;; *) echo "arm $ARM: a, b or c"; exit 2 ;; esac
HERE=$(cd "$(dirname "$0")" && pwd)
export T=${T:-$(cd "$HERE/.." && pwd)} IN=${IN:?inputs}
R=${RUNS:?runs}/$TAG OUT=$RUNS/$TAG/sim
[ -e "$R" ] && { echo "refused: $R exists"; exit 1; }
mkdir -p "$R"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$T GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0='*'
export ATOMESH=${ATOMESH:-$IN/atomesh} AITER_LOG_LEVEL=WARNING
mkdir -p "${HOME:-/tmp/home}"
ulimit -n 1048576 2>/dev/null || ulimit -n 65536
cd /
[ "$(python3 -c 'import atom; print(atom.__file__)')" = "$T/atom/__init__.py" ] || { echo "refused: atom does not resolve under $T"; exit 1; }
host() { [ "$ARM" = c ] && return; for h; do printf -- '--host-laws %s ' "$h"; done; [ "$ARM" = a ] || printf -- '--host-additive'; }
. "$HERE/cells/$CELL.sh"
env | grep -E '^(COMPASS_|ATOM|AITER_|PYTHON|HARNESS_|MODEL|TRACES|AIPERF_|PREFILL_ENV|DECODE_ENV|SMOKE_S)' | sort > "$R/env.txt"
log() { echo "$(date -u +%FT%TZ) $TAG: $*" | tee -a "$R/run.log"; }
log "$CELL $POINT arm $ARM, tree $T ($(git -C "$T" rev-parse --short=12 HEAD)), CPUs $(taskset -cp $$ | sed 's/.*: //'), nice $(nice)"
serve "$OUT" > "$R/serve.log" 2>&1 &
SERVER=$!
until [ -s "$OUT/server.json" ]; do
  kill -0 $SERVER 2>/dev/null || { log "the deployment left before it answered: $(tail -3 "$R/serve.log" | tr '\n' ' ' | cut -c1-600)"; break; }
  sleep 1
done
crc=1; [ -s "$OUT/server.json" ] && { client "$OUT" > "$R/client.log" 2>&1; crc=$?; }
[ $crc = 0 ] || kill $SERVER 2>/dev/null
wait $SERVER; drc=$?
log "client rc=$crc deploy rc=$drc"
[ $crc = 0 ] && [ $drc = 0 ]
