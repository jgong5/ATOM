#!/bin/bash
# unit.sh NAME SIDE ROCR CPUS DIR LIMIT_S PLAN...: on an AAC pool node, inside one agp lease, one
# measure-ops unit (#5075's, for #5384): `compass measure ops --plan PLAN... --llc-mib 256` under SIDE's
# arguments (args.sh: P DEPA2 or D DPA4) on the lease's GPUs (ROCR) in a fresh ctr.sh container NAME
# pinned to CPUS, store S (default N/SD0), resumed into DIR (relative to N).
# Past LIMIT_S seconds it stops at the next round boundary (a round publishes its points only when it
# ends): once the log names a round begun after the limit, the unit is stopped; with DEADLINE (epoch s,
# the lease's Slurm limit) it is stopped 4 min before it whatever its round. EXTRA: more ATOM
# arguments, after the side's (#5075's units took --max-model-len 1048576). REACH: a reach table to draw
# at, measuring only the points drawn there (COMPASS_OPS_REACH_ONLY). Last line of
# N/logs/NAME.log: "unit done rc=<rc> <state>", state "complete", "stopped at round <n>" or "failed".
set -u
NAME=$1 SIDE=$2 ROCR=$3 CPUS=$4 DIR=$5 LIMIT=$6; shift 6
N=/media/NVME/var/tmp/$USER/5384 B=$(cd "$(dirname "$0")" && pwd)
. "$B/../args.sh"
side_args "$SIDE" || exit 2
T=${T:?T, the tree}
S=${S:-$N/SD0}
mkdir -p "$N/logs" "$N/$DIR"
exec >> "$N/logs/$NAME.log" 2>&1
echo "$(date -u +%FT%TZ) unit start $NAME ROCR=$ROCR cpus=$CPUS dir=$DIR limit=${LIMIT}s plans: $*"
taskset -cp "$CPUS" $$ > /dev/null
bash "$B/ctr.sh" "$NAME" "$CPUS" "$ROCR" > "$N/logs/$NAME.ctr" 2>&1 || { echo "unit done rc=90 failed"; exit 90; }
G=$(python3 - "$ROCR" "$N/logs/$NAME.ctr" << 'EOF'
import re, sys
ids = {m[2].lower().lstrip("0"): m[1] for m in re.finditer(r"GPU\[(\d+)\].*?Unique ID: (?:0x)?([0-9a-fA-F]+)", open(sys.argv[2]).read())}
print(",".join(ids[u.removeprefix("GPU-").lower().lstrip("0")] for u in sys.argv[1].split(",")))
EOF
) || { podman rm -f "$NAME"; echo "unit done rc=91 failed"; exit 91; }
PLANS=()
for p in "$@"; do PLANS+=(--plan "$p"); done
LOG=$N/$DIR.$(date -u +%m%dT%H%M).log
echo "GPUs (rocm-smi) $G, log $LOG"
E=()
for e in "${ENGINE_ENV[@]}"; do E+=(-e "$e"); done
[ "$SIDE" != P ] || [ -z "${P_MONO:-}" ] || E+=(-e "ATOM_MONO_ENABLE=$P_MONO")
# REACH: a reach table (#5384 (b)); the unit draws at it and measures only the points it draws there
[ -z "${REACH:-}" ] || { PLANS+=(--reach "$REACH"); E+=(-e COMPASS_OPS_REACH_ONLY=1); }
podman exec -w / -e PYTHONPATH="$T" "${E[@]}" "$NAME" \
    "$T/scripts/compass/compass" measure ops "${PLANS[@]}" --llc-mib 256 --gpu "$G" --store "$S" --out "$N/$DIR" -- \
    --model /models/dsv41 "${ARGS[@]}" \
    --enforce-eager --level 0 ${EXTRA:-} > "$LOG" 2>&1 &
pid=$!
state=complete r0=""
while kill -0 $pid 2> /dev/null; do
    sleep 20
    # the lease's Slurm limit (DEADLINE, epoch s) ends the job but not a rootless container: stop
    # the unit 4 min before it, so no container holds the card past its lease
    if [ -n "${DEADLINE:-}" ] && (($(date +%s) > DEADLINE - 240)); then
        state="stopped before the lease's limit"
        echo "$(date -u +%FT%TZ) lease limit near: stopping"
        podman exec "$NAME" pkill -TERM -f "measure ops"; sleep 30
        podman exec "$NAME" pkill -KILL -f "compass"; break
    fi
    ((SECONDS > LIMIT)) || continue
    cur=$(awk '/^round [0-9]+: /{n = $2 + 0} END{print n + 0}' "$LOG")
    if [ -z "$r0" ]; then r0=$cur; echo "$(date -u +%FT%TZ) limit passed during round $r0"; continue; fi
    if ((cur > r0)); then
        state="stopped as round $cur began"
        echo "$(date -u +%FT%TZ) round $r0 published: stopping"
        podman exec "$NAME" pkill -TERM -f "measure ops"; sleep 30
        podman exec "$NAME" pkill -KILL -f "compass"; break
    fi
done
wait $pid; rc=$?
[ "$state" = complete ] && ((rc)) && state=failed
tail -3 "$LOG"
podman stop -t 30 "$NAME" > /dev/null 2>&1; podman rm -f "$NAME" > /dev/null 2>&1
echo "$(date -u +%FT%TZ) unit done rc=$rc $state"
