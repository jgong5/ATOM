#!/bin/bash
# pyspy.sh CTR RUN PROCMON PYSPY [TOP] [SECS]: on the node, while run RUN (a queue.sh run directory, RUN/sim/client/
# aiperf.log its client's log) goes, py-spy record (PYSPY, a binary the container sees) of the TOP (default 3) processes
# with the most CPU over the last 60 s of PROCMON (procmon.py's rows): once AT_WARMUP s (default 300) into warmup and
# once AT_PROFILING s (default 180) into the profiling phase, SECS (default 240) seconds each, 20 Hz, nonblocking, all
# threads, collapsed stacks to
# RUN/pyspy/<phase>_<host pid>.txt. py-spy runs in CTR under `podman exec --privileged` (ptrace in the container's user
# namespace). With DWORKERS=1, also every child of the D side's engine processes (its TP workers), whatever their
# CPU. For jgong5/ATOM#5758 (spike-only).
set -u
CTR=$1 RUN=$2 PM=$3 PYSPY=$4 TOP=${5:-3} SECS=${6:-240}
L=$RUN/sim/client/aiperf.log O=$RUN/pyspy
log() { echo "$(date -u +%FT%TZ) $*"; }
until [ -s "$L" ]; do [ -e "$RUN/result.json" ] && exit 0; sleep 5; done
mkdir -p "$O"
for ph in warmup profiling; do
  until grep -q "Phase $ph ($ph) started" "$L"; do [ -e "$RUN/result.json" ] && exit 0; sleep 5; done
  [ $ph = warmup ] && sleep ${AT_WARMUP:-300} || sleep ${AT_PROFILING:-180}
  top=$(python3 -I - "$PM" "$TOP" "${DWORKERS:-0}" <<'PY'
import json, sys
rows, info = [], {}
for line in open(sys.argv[1]):
    r = json.loads(line)
    if "cpu" in r:
        rows.append(r)
    else:
        info[str(r["pid"])] = r
end = rows[-1]
start = next(r for r in reversed(rows) if r["t"] <= end["t"] - 60)
d = [p for _, p in sorted(((c - start["cpu"].get(p, c), p) for p, c in end["cpu"].items()), reverse=True)[: int(sys.argv[2])]]
if sys.argv[3] == "1":  # the D side's TP workers: children of a spawned child of the API server without pipeline parallelism
    alive = set(end["cpu"])
    kids = {}
    for p, r in info.items():
        kids.setdefault(str(r["ppid"]), []).append(p)
    for p, r in info.items():
        if "api_server" in r["cmd"] and "--pipeline-parallel-size" not in r["cmd"] and p in alive:
            for e in kids.get(p, []):
                if "spawn_main" in info[e]["cmd"]:
                    d += [w for w in kids.get(e, []) if w in alive and w not in d]
print(" ".join(f"{p}:{info[p]['nspid']}" for p in d))
PY
)
  log "$ph: busiest $top"
  for pp in $top; do
    hp=${pp%%:*} cp=${pp##*:}
    podman exec --privileged "$CTR" "$PYSPY" record --pid "$cp" --duration "$SECS" --rate 20 --nonblocking --threads \
      --format raw --output "$O/${ph}_$hp.txt" > "$O/${ph}_$hp.log" 2>&1 &
  done
  wait
  log "$ph: recorded"
done
