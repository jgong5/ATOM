#!/bin/bash
# poptrace.sh NAME K OUT RECORD...: on the node, in container NAME, `compass trace ops --population`
# of the RECORDs into store S (default N/S), as K processes side by side, each over a part of
# `parts.py trace` (every distinct shape key once). Parts under OUT/parts, logs OUT/t<k>.log;
# last line of OUT/done: "poptrace done <failed parts>".
set -u
NAME=$1 K=$2 OUT=$3; shift 3
N=/media/NVME/var/tmp/$USER/5075 B=$(cd "$(dirname "$0")" && pwd) S=${S:-/media/NVME/var/tmp/$USER/5075/S}
mkdir -p "$OUT"
python3 "$B/../parts.py" trace "$OUT/parts" "$K" "$@" > "$OUT/parts.log" || { echo "poptrace done parts-failed" > "$OUT/done"; exit 1; }
pids=()
for d in "$OUT"/parts/t*; do
    i=${d##*/t}; i=${i%%_*}
    pops+=("$i:$d")
done
failed=""
for i in $(seq 0 $((K - 1))); do
    args=()
    for p in "${pops[@]}"; do [ "${p%%:*}" = "$i" ] && args+=(--population "${p#*:}"); done
    ((${#args[@]})) || continue
    bash "$B/cx.sh" "$NAME" bash "$B/trace.sh" "$S" "${args[@]}" > "$OUT/t$i.log" 2>&1 &
    pids+=("$!:$i")
done
for p in "${pids[@]}"; do wait "${p%%:*}" || failed+=" ${p#*:}"; done
echo "$(date -u +%FT%TZ) poptrace done failed:${failed:- none}" >> "$OUT/done"
