#!/bin/bash
# run.sh NAME ROCR CPUS MEM SHA OUT EXPERIMENTS [VAR=VALUE...] -- MEASURE_OPS_FLAGS...: one #5880 spike run on an AAC
# node, inside one agp lease of one card: tree 5880@SHA's cause.py EXPERIMENTS over `compass measure ops --in-sequence
# MEASURE_OPS_FLAGS` (shapes, --context, --drafter), DeepSeek-V4.1-Flash with Cell A v2's arguments as #5608's units,
# into X/OUT (OUT.jsonl the spike's records, OUT/ measure ops' own output), the VAR=VALUE pairs in its environment
# (GPU_MAX_HW_QUEUES=1: every stream on one hardware queue, as serving's side stream on its launch queue). A
# scratch store X/Sx5880 of the op graphs and readings #5608's units ran on (hard links of N/l5608/Sx, SD9's
# store with its decode graphs, never written there). HIP's queue
# log (AMD_LOG_LEVEL=3, mask QUEUE|CODE, as #5608's units) to X/OUT.hip/log. Pinned to CPUS (pin.sh), memory on
# NUMA node MEM, nice 10, the whole run under one timeout. Log X/logs/NAME.log, last line "run5880 done rc=<rc>";
# outputs copied to ~/oplevel/dsv41/5880/.
set -u
NAME=$1 ROCR=$2 CPUS=$3 MEM=$4 SHA=$5 OUT=$6 EXPS=$7; shift 7
ENVX=()
while [ "$1" != "--" ]; do ENVX+=(-e "$1"); shift; done
shift
N=/media/NVME/var/tmp/xingjche_qle/5075 H=/shared/amdgpu/home/xingjche_qle X=/media/NVME/var/tmp/xingjche_qle/5880
T=$H/agent_team/trees/5880@$SHA/ATOM O=$H/oplevel/dsv41/5880 L=$T/spike/in_sequence_cause
mkdir -p $X/logs $O
LOG=$X/logs/$NAME.log
exec >> $LOG 2>&1
echo "$(date -u +%FT%TZ) start $NAME ROCR=$ROCR cpus=$CPUS mem=$MEM tree $SHA out $OUT $EXPS env ${ENVX[*]:-} flags $* host $(hostname)"
taskset -cp "$CPUS" $$ > /dev/null; renice -n 10 -p $$ > /dev/null
bash $L/pin.sh $(ps -o pgid= -p $$ | tr -d ' ') "$CPUS" $NAME $LOG "run5880 done" &
if [ ! -d $X/Sx5880 ]; then
    [ -d $N/l5608/Sx/op_graph ] || { echo "no #5608 store"; echo "run5880 done rc=2"; exit 2; }
    mkdir -p $X/Sx5880.tmp
    for k in $N/l5608/Sx/*; do
        case ${k##*/} in op_measurement | price_list) ;; *) nice -n 10 cp -al $k $X/Sx5880.tmp/ ;; esac
    done
    mv $X/Sx5880.tmp $X/Sx5880
fi
numactl --membind=$MEM bash $H/agent_team/trees/5075@63ac939304/ATOM/spike/dsv41_op_level/aac/ctr.sh "$NAME" "$CPUS" "$ROCR" > $X/logs/$NAME.ctr 2>&1 || { cat $X/logs/$NAME.ctr; echo "run5880 done rc=90"; exit 90; }
G=$(python3 -c '
import re, sys
ids = {m[2].lower().lstrip("0"): m[1] for m in re.finditer(r"GPU\[(\d+)\].*?Unique ID: (?:0x)?([0-9a-fA-F]+)", open(sys.argv[2]).read())}
print(",".join(ids[u.removeprefix("GPU-").lower().lstrip("0")] for u in sys.argv[1].split(",")))
' "$ROCR" $X/logs/$NAME.ctr) || { echo "GPU map failed"; cat $X/logs/$NAME.ctr; echo "run5880 done rc=91"; exit 91; }
echo "$(date -u +%FT%TZ) container $NAME, GPU (rocm-smi) $G"
ARGS=(--model /models/dsv41 --trust-remote-code -tp 4 --enable-dp-attention --moe-backend standard
    --all2all-backend high-throughput --kv_cache_dtype fp8 --index-cache-dtype fp8 --gpu-memory-utilization 0.85
    --max-num-seqs 64 --max-num-batched-tokens 32768 --attn-prefill-chunk-size 65536 --enable_prefix_caching
    --block-size 16 --state-checkpoint-interval-tokens 8192 --level 3 --cudagraph-mode FULL
    --cudagraph-capture-sizes "[1,2,4,8,16,24,32,48,64]" --method dspark --num-speculative-tokens 5
    --dspark-config '{"confidence_schedule":false}' --spec-decode-acceptance-length 3.51
    --enforce-eager --level 0 --max-model-len 1048576)
rm -rf $X/$OUT $X/$OUT.hip $X/$OUT.jsonl && mkdir -p $X/$OUT $X/$OUT.hip
SECONDS=0
numactl --membind=$MEM podman exec -w / -e PYTHONPATH="$T" -e AITER_LOG_LEVEL=WARNING -e ATOM_MONO_ENABLE=1 \
    -e AMD_LOG_LEVEL=3 -e AMD_LOG_MASK=16400 -e AMD_LOG_LEVEL_FILE=$X/$OUT.hip/log "${ENVX[@]}" "$NAME" \
    nice -n 10 python3 -P $L/cause.py "$EXPS" $X/$OUT.jsonl -- "$@" --llc-mib 256 \
    --gpu "$G" --store $X/Sx5880 --out $X/$OUT -- "${ARGS[@]}" > $X/$OUT.log 2>&1
rc=$?
echo "$(date -u +%FT%TZ) cause.py rc=$rc ${SECONDS}s: $(wc -l < $X/$OUT.jsonl 2>/dev/null) records; $(tail -1 $X/$OUT.log | cut -c1-200)"
podman rm -f -t 10 "$NAME" > /dev/null 2>&1
echo "$(date -u +%FT%TZ) container $NAME removed: $(podman ps -a --format '{{.Names}}' | grep -c "^$NAME$") left"
mkdir -p $O/$OUT && cp $X/$OUT/* $X/$OUT.log $X/$OUT.jsonl $O/$OUT/ 2> /dev/null
hipmb=$(du -sm $X/$OUT.hip | tail -1 | cut -f1); echo "HIP log ${hipmb} MB"
((hipmb < 500)) && mkdir -p $O/$OUT.hip && cp $X/$OUT.hip/* $O/$OUT.hip/ 2> /dev/null
echo "$(date -u +%FT%TZ) run5880 done rc=$rc"
cp $LOG $O/
