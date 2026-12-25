#!/bin/bash
# probe.sh T ROCR CPUS OUT VARIANT...: on an AAC pool node, inside one agp lease of one card, (e)'s alone-against-
# in-situ probe: P's prefill graph at T 32768 B 1 traced once (a graph states no context), every leaf measured at context 26496, then every leaf measured by
# `compass measure ops` once per VARIANT into a fresh op_measurement each, OUT/<variant>/ holding its ops.jsonl and
# OUT/<variant>.clocks the card's sclk and power over its run (clocks.py). A VARIANT is NAME or NAME:K=V,K=V of
# measure ops' probe switches (COMPASS_OPS_PROBE_FLUSH, _REST, _LOAD_MS). Tree T (a snapshot of 5384/p-compute), the
# pinned image, P's arguments (args.sh, P_MONO 0), CPUS pinned with memory on their NUMA node, nice 10.
set -u
T=$1 ROCR=$2 CPUS=$3 OUT=$4
shift 4
IMG=docker.io/rocm/atom-dev@sha256:b1dba76e168983ee538bb6aecd7275efdc020dc33638750b3f577c64321bd788
H=/shared/amdgpu/home/$USER N=/media/NVME/var/tmp/$USER/5384e NAME=xingjche_5384e_probe
B=$T/spike/dsv41_pd_op_level
. "$B/args.sh"
side_args P
mkdir -p "$N/cache/root" "$N/cache/triton" "$OUT" "$N/S/op_graph"
taskset -cp "$CPUS" $$ > /dev/null
[ -e "$N/cache/.seeded" ] || { cp -a /media/NVME/var/tmp/$USER/5075/cache/. "$N/cache/" 2> /dev/null; touch "$N/cache/.seeded"; }
podman rm -f "$NAME" > /dev/null 2>&1
podman run -d --name "$NAME" --network host --ipc host --ulimit nofile=1048576:1048576 --ulimit memlock=-1:-1 \
    --cap-add IPC_LOCK --cap-add SYS_NICE --device /dev/kfd --device /dev/dri --group-add keep-groups \
    -e ROCR_VISIBLE_DEVICES="$ROCR" -v "$N:$N" -v "$H/agent_team:$H/agent_team" \
    -v "$H/models/DeepSeek-V4.1-Flash:/models/dsv41:ro" -v "$N/cache/root:/root/.cache" \
    -v "$N/cache/triton:/root/.triton" -v "$H/aacspk/reaper.py:/reaper.py:ro" \
    --entrypoint python3 "$IMG" -u /reaper.py > /dev/null || exit 90
G=$(podman exec "$NAME" rocm-smi --showuniqueid 2> /dev/null | python3 -c '
import re, sys
want = sys.argv[1].removeprefix("GPU-").lower().lstrip("0")
for m in re.finditer(r"GPU\[(\d+)\].*?Unique ID: (?:0x)?([0-9a-fA-F]+)", sys.stdin.read()):
    if m[2].lower().lstrip("0") == want:
        print(m[1])' "$ROCR")
echo "$(date -u +%FT%TZ) container up, rocm-smi GPU $G"
E=(-e AITER_LOG_LEVEL=WARNING -e ATOM_MONO_ENABLE=0 -e PYTHONPATH="$T")
podman exec -w / "${E[@]}" "$NAME" nice -n 10 python3 -P "$B/trace_held.py" trace ops --model /models/dsv41 --tp 2 \
    --arch gfx950 --store "$N/S" --prefill 32768 1 -- "${ARGS[@]}" > "$OUT/trace.log" 2>&1
echo "$(date -u +%FT%TZ) trace rc=$? $(tail -1 "$OUT/trace.log")"
for v in "$@"; do
    name=${v%%:*} sw=() 
    [ "$name" = "$v" ] || for kv in $(tr , ' ' <<< "${v#*:}"); do sw+=(-e "COMPASS_OPS_PROBE_$kv"); done
    rm -rf "$N/S/op_measurement" "$OUT/$name"
    python3 -I "$B/attr/clocks.py" "$ROCR" "$OUT/$name.clocks" &
    cp=$!
    podman exec -w / "${E[@]}" "${sw[@]}" "$NAME" nice -n 10 "$T/scripts/compass/compass" measure ops --prefill 32768 1 \
        --context 26496 --llc-mib 256 --gpu "$G" --store "$N/S" --out "$OUT/$name" -- --model /models/dsv41 \
        "${ARGS[@]}" --enforce-eager --level 0 > "$OUT/$name.log" 2>&1
    rc=$?
    kill $cp
    echo "$(date -u +%FT%TZ) $v rc=$rc $(grep -c cold_ns "$OUT/$name/ops.jsonl" 2> /dev/null) points; $(tail -1 "$OUT/$name.log" | cut -c1-160)"
done
podman stop -t 20 "$NAME" > /dev/null 2>&1; podman rm -f "$NAME" > /dev/null 2>&1
echo "$(date -u +%FT%TZ) probe done; podman: $(podman ps -a --format '{{.Names}}' | grep -c "$NAME")"
