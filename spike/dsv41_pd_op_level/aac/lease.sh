#!/bin/bash
# lease.sh NAME ROCR STEP...: on an AAC pool node, inside one agp lease, run STEPs in order in a
# fresh ctr.sh container NAME holding the lease's GPUs (ROCR, as agp acquire prints it), with the
# KFD sampler running, then remove the container. Each STEP is one word list, ':'-separated:
#   real:OUT:C:D[:LEVEL]   real.sh OUT C D (LEVEL its --level)
#   memory:OUT             compass measure memory under Cell A's arguments
#   device:OUT             compass measure device, then compass fit device into OUT.readings
#   cal:OUT:DESIGN         cal_v1.sh's calibration record of the design at $H/agent_team/5075/in/DESIGN
# OUT is relative to N=/media/NVME/var/tmp/$USER/5075; the store is N/store unless S is set.
# The container keeps the node's FlyDSL cache (ctr.sh, FLYDSL_NODE_CACHE=1).
# Stops at the first failed step. Log: N/logs/NAME.log; last line "lease done rc=<rc>".
set -u
NAME=$1 ROCR=$2; shift 2
N=/media/NVME/var/tmp/$USER/5075 B=$(cd "$(dirname "$0")" && pwd)
H=/shared/amdgpu/home/$USER T=${T:-/shared/amdgpu/home/$USER/agent_team/trees/5075@2169599ae/ATOM}
S=${S:-$N/store}
mkdir -p "$N/logs" "$S"
exec >> "$N/logs/$NAME.log" 2>&1
first=${ROCR%%,*} gpu0=$(grep -l "${first#GPU-}" /sys/class/drm/card*/device/unique_id 2> /dev/null | head -1)
node=$(cat "$(dirname "$gpu0")/numa_node" 2> /dev/null || echo 0)
CPUS=$([ "$node" = 1 ] && echo 64-127,192-255 || echo 0-63,128-191)
echo "$(date -u +%FT%TZ) lease start $NAME ROCR=$ROCR numa=$node cpus=$CPUS steps: $*"
CPUS=${CPUS_OVERRIDE:-$CPUS}
taskset -cp "$CPUS" $$ > /dev/null
FLYDSL_NODE_CACHE=1 bash "$B/ctr.sh" "$NAME" "$CPUS" "$ROCR" > "$N/logs/$NAME.ctr" 2>&1 || { echo "ctr failed"; cat "$N/logs/$NAME.ctr"; echo "lease done rc=90"; exit 90; }
# rocm-smi's indexes of the lease's GPUs, in ROCR's order
G=$(python3 - "$ROCR" "$N/logs/$NAME.ctr" << 'EOF'
import re, sys
ids = {m[2].lower().lstrip("0"): m[1] for m in re.finditer(r"GPU\[(\d+)\].*?Unique ID: (?:0x)?([0-9a-fA-F]+)", open(sys.argv[2]).read())}
print(",".join(ids[u.removeprefix("GPU-").lower().lstrip("0")] for u in sys.argv[1].split(",")))
EOF
) || { echo "no rocm-smi index for $ROCR"; podman rm -f "$NAME"; echo "lease done rc=91"; exit 91; }
echo "GPUs (rocm-smi) $G"
bash "$B/kfd.sh" "$N/logs/$NAME.kfd.tsv" & KFD=$!
rc=0
ARGS=(--model /models/dsv41 --trust-remote-code -tp 4 --enable-dp-attention --moe-backend standard
    --all2all-backend high-throughput --kv_cache_dtype fp8 --index-cache-dtype fp8
    --gpu-memory-utilization 0.85 --max-num-seqs 64 --max-num-batched-tokens 32768
    --attn-prefill-chunk-size 65536 --enable_prefix_caching --block-size 16
    --state-checkpoint-interval-tokens 8192 --level 3 --cudagraph-mode FULL
    --cudagraph-capture-sizes "[1,2,4,8,16,24,32,48,64]" --method dspark --num-speculative-tokens 5
    --tool-call-parser dsml_v41 --dspark-config '{"confidence_schedule":false}'
    --spec-decode-acceptance-length 3.51)
X=(podman exec -w / -e "G=$G" -e "S=$S" -e "T=$T" -e AITER_LOG_LEVEL=WARNING -e ATOM_MONO_ENABLE=1 "$NAME")
for step in "$@"; do
    IFS=: read -r kind out a b level <<< "$step"
    echo "$(date -u +%FT%TZ) step $step"
    mkdir -p "$(dirname "$N/$out")"
    case $kind in
    real) "${X[@]}" env LEVEL="${level:-3}" bash "$B/real.sh" "$N/$out" "$a" "$b" ;;
    memory) "${X[@]}" "$T/scripts/compass/compass" measure memory --gpu "$G" --out "$N/$out" --store "$S" -- "${ARGS[@]}" > "$N/$out.log" 2>&1 ;;
    device) "${X[@]}" bash -c "$T/scripts/compass/compass measure device --gpu $G --store $S --out $N/$out && $T/scripts/compass/compass fit device $N/$out --store $S --out $N/$out.readings" > "$N/$out.log" 2>&1 ;;
    cal) "${X[@]}" env MODEL=/models/dsv41 HARNESS_PYTHON=/opt/agentx-venv/bin/python \
        bash "$T/scripts/compass/cal_v1.sh" "$H/agent_team/5075/in/$a" "$N/$out" record --gpu "$G" --store "$S" \
        -- "${ARGS[@]}" > "$N/$out.log" 2>&1 ;;
    *) echo "unknown step $step"; false ;;
    esac
    rc=$?
    echo "$(date -u +%FT%TZ) step $kind rc=$rc"
    ((rc == 0)) || break
done
podman stop -t 30 "$NAME" > /dev/null 2>&1; podman rm -f "$NAME" > /dev/null 2>&1
kill $KFD 2> /dev/null
echo "$(date -u +%FT%TZ) lease done rc=$rc"
