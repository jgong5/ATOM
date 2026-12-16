#!/bin/bash
# k.sh K KTAG [CELL POINT]: K simulated runs of CELL's POINT (default P p_c32) at once in the timing container, sampled
# once around all of them (RUNS/KTAG/sample.json: run-queue share, per-instance peak RSS by SPIKE_TAG); each instance
# is spike/timed.sh's run RUNS/KTAG/i<n>. Prints each instance's wall and K x 3600 / the slowest wall.
set -uo pipefail
K=${1:?K} KTAG=${2:?tag} CELL=${3:-P} POINT=${4:-p_c32}
HERE=$(cd "$(dirname "$0")" && pwd); RUNS=${RUNS:-/tmp/xingjche_spk/4921/runs}
[ -e "$RUNS/$KTAG" ] && { echo "refused: $RUNS/$KTAG exists"; exit 1; }
mkdir -p "$RUNS/$KTAG"
python3 -I "$HERE/sample.py" "$RUNS/$KTAG/sample.json" "${CPUS:?}" "${SIBS:?}" & SAMPLER=$!
pids=()
for i in $(seq 1 "$K"); do NOSAMPLE=1 RUNS=$RUNS/$KTAG bash "$HERE/timed.sh" "$CELL" "$POINT" "i$i" > "$RUNS/$KTAG/i$i.out" 2>&1 & pids+=($!); done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
kill -TERM $SAMPLER; wait $SAMPLER
python3 -I - "$RUNS/$KTAG" "$K" <<'PY'
import json, os, sys
d, k = sys.argv[1], int(sys.argv[2])
walls = [json.load(open(os.path.join(d, f"i{i}", "timed.json")))["wall_s"] for i in range(1, k + 1)]
s = json.load(open(os.path.join(d, "sample.json")))
rss = {t: round(b / 2**30, 2) for t, b in s["rss_peak_bytes"].items() if t.startswith("i")}
out = {"k": k, "walls_s": walls, "slowest_s": max(walls), "sims_per_hour": round(k * 3600 / max(walls), 2),
       "rq_share": s["rq_share"], "outside_share": s["outside_share"], "sibling_share": s["sibling_share"],
       "rss_peak_gib": rss, "rss_peak_total_gib": round(s["rss_peak_total_bytes"] / 2**30, 2)}
json.dump(out, open(os.path.join(d, "k.json"), "w"))
print(json.dumps(out))
PY
exit $rc
