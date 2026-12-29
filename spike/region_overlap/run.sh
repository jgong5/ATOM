#!/bin/bash
# run.sh ROCR CPUS MEM MEMLIMIT TREE PLAN [RUN]: #6614 on one leased AAC card, never landed. Why does a DeepSeek-V4.1
# two-stream region's side branch mostly not overlap its main branch, and why does a fork and join cost #5587's probe
# 13.6 us but the pass 5 to 6?
#  - measure ops --fork-join (TREE: 5980/region-check@33cd3b880d with fork_join.patch) times the decode pass at rungs
#    1, 16 and 32 with each region's side branch real, one sleep as long (#6487's slept), and, kernel for kernel, a
#    sleep, a compute-only and a memory-only stand-in as long as each of its kernels; each less the one-stream twin.
#  - probe.py times #5587's probe with each of the four ways the pass differs changed alone, then all.
# PLAN log: nothing timed. One pass a rung (COMPASS_FORK_JOIN_ROUNDS=1) under AMD_LOG_LEVEL=5, mask CODE, and the
#   probe's graphs replayed twice each under mask API|AQL|QUEUE|CODE; modes.py reads from HIP's log how each graph
#   replays (node by node or by segment, its nodes and segments) and, for the probe, its hardware queues.
# PLAN time: each rung in two processes under each of HIP's graph schedulings, its default, then
#   DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING=0 (node by node) and =2 (by segment), in the order d z f, then f z d; then the
#   probe likewise; then table.py.
# TREE is ~/agent_team/trees/TREE/ATOM on AAC: #6487's 5980/region-check@33cd3b880d (DeepSeek-V4.1's engine pin
# 2169599ae's atom/) with fork_join.patch applied, which is 6614/region-check@f69e2a1836's compass/.
# One container xingjche_6614_RUN (the pinned image, the card by UUID, --memory MEMLIMIT), ATOM_MONO_ENABLE=1, graphs
# traced by 5075@63ac939304's trace.sh into a fresh store; jit.py's 15 s CPU check first. Removes only its own
# container, on exit too. Outputs X=N/6614/RUN, durable copy ~/oplevel/dsv41/6614/RUN; RUN defaults to
# <host>_<card UUID>_<PLAN>_<UTC time>, and a RUN that already has either directory exits 2. Last line
# "region_overlap done" (rc= on a refusal).
# DEADLINE (env, epoch seconds; 44's window): a process (the trace, a rung, a probe) starts only when it would end
#   before DEADLINE by the longest its kind has taken in this run, or a default (trace 600 s, a rung 600 s, a probe
#   300 s), times 1.2; one that would not is skipped, logged "skipped".
set -u
ROCR=$1 CPUS=$2 MEM=$3 LIMIT=$4 TREE=$5 PLAN=$6 C=${1//GPU-/}
RUN=${7:-$(hostname -s)_${C//,/-}_${PLAN}_$(date -u +%Y%m%dT%H%M%SZ)}
[[ $PLAN =~ ^(log|time)$ ]] || { echo "PLAN $PLAN: log or time"; exit 2; }
[[ $RUN =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || { echo "RUN $RUN: letters, digits, _ . - only"; exit 2; }
NAME=xingjche_6614_$RUN
IMG=docker.io/rocm/atom-dev@sha256:b1dba76e168983ee538bb6aecd7275efdc020dc33638750b3f577c64321bd788
N=/media/NVME/var/tmp/xingjche_qle/5075 H=/shared/amdgpu/home/xingjche_qle D=$(cd "$(dirname "$0")" && pwd)
X=$N/6614/$RUN O=$H/oplevel/dsv41/6614/$RUN T=$H/agent_team/trees/$TREE/ATOM T5=$H/agent_team/trees/5075@63ac939304/ATOM
for d in $X $O; do [ -e $d ] && { echo "$d exists"; exit 2; }; done
mkdir -p $X/S $X/log $O $N/cache/root $N/cache/triton
exec >> $X/run.log 2>&1
done_() { echo "$(date -u +%FT%TZ) region_overlap done${1:+ rc=$1}"; exit ${1:-0}; }
trap 'podman rm -f -t 10 $NAME > /dev/null 2>&1' EXIT
trap 'echo "$(date -u +%FT%TZ) stopped by a signal"; exit 143' TERM INT HUP
echo "$(date -u +%FT%TZ) start PLAN=$PLAN ROCR=$ROCR CPUS=$CPUS MEM=$MEM memory $LIMIT tree $TREE host $(hostname)"
taskset -cp "$CPUS" $$ > /dev/null; renice -n 10 -p $$ > /dev/null
echo "free -g: $(free -g | awk '/^Mem:/{print "total " $2 ", used " $3 ", available " $7}')"
python3 $H/xj_tpd/jit.py 15 $(python3 -c 'import sys
out = []
for part in sys.argv[1].split(","):
    a, _, b = part.partition("-")
    out += range(int(a), int(b or a) + 1)
print(" ".join(map(str, out)))' "$CPUS") > $X/jit.txt 2>&1
echo "$(date -u +%FT%TZ) jit: $(tail -1 $X/jit.txt)"
F=$N/aiter_flydsl_cache M=$N/models/DeepSeek-V4.1-Flash
[ -d $F ] || { F=$X/flydsl_cache; mkdir -p $F; echo "no node FlyDSL cache: a fresh one at $F, JIT compiles first"; }
[ -d $M ] || M=$H/models/DeepSeek-V4.1-Flash
[ -f $T/compass/engines/atom/bench/side_kernels.py ] || { echo "$T is not a #6614 tree"; done_ 88; }
podman image exists $IMG || podman pull $IMG > $X/pull.log 2>&1 || { tail -3 $X/pull.log; done_ 89; }
podman rm -f $NAME > /dev/null 2>&1
numactl --membind=$MEM podman run -d --name $NAME --network host --memory $LIMIT \
    --ulimit nofile=1048576:1048576 --ulimit memlock=-1:-1 --shm-size 64g \
    --device /dev/kfd --device /dev/dri --group-add keep-groups -e ROCR_VISIBLE_DEVICES="$ROCR" \
    -v "$F:/app/aiter-test/aiter/jit/flydsl_cache" -v "$N:$N" -v "$H/agent_team:$H/agent_team" \
    -v "$M:/models/dsv41:ro" -v "$N/cache/root:/root/.cache" \
    -v "$N/cache/triton:/root/.triton" -v "$H/aacspk/reaper.py:/reaper.py:ro" --entrypoint python3 "$IMG" -u /reaper.py \
    > $X/ctr.log 2>&1 || { cat $X/ctr.log; done_ 90; }
podman exec $NAME bash -c 'git config --global --add safe.directory "*"; rocm-smi --showuniqueid 2>/dev/null | grep -i "unique id"' >> $X/ctr.log 2>&1
G=$(python3 -c '
import re, sys
ids = {m[2].lower().lstrip("0"): m[1] for m in re.finditer(r"GPU\[(\d+)\].*?Unique ID: (?:0x)?([0-9a-fA-F]+)", open(sys.argv[2]).read())}
print(",".join(ids[u.removeprefix("GPU-").lower().lstrip("0")] for u in sys.argv[1].split(",")))
' "$ROCR" $X/ctr.log) || { echo "GPU map failed"; cat $X/ctr.log; done_ 91; }
echo "$(date -u +%FT%TZ) container $NAME, GPU (rocm-smi) $G, model $M, FlyDSL cache $F"
CELL=(--trust-remote-code -tp 4 --enable-dp-attention --moe-backend standard --all2all-backend high-throughput
    --kv_cache_dtype fp8 --index-cache-dtype fp8 --gpu-memory-utilization 0.85 --max-num-seqs 64
    --max-num-batched-tokens 32768 --attn-prefill-chunk-size 65536 --enable_prefix_caching --block-size 16
    --state-checkpoint-interval-tokens 8192 --level 3 --cudagraph-mode FULL
    --cudagraph-capture-sizes "[1,2,4,8,16,24,32,48,64]" --method dspark --num-speculative-tokens 5
    --dspark-config '{"confidence_schedule":false}' --spec-decode-acceptance-length 3.51)
DEADLINE=${DEADLINE:-}
declare -A LONGEST
fits() {  # KIND DEFAULT_S TAG: true when a KIND process would end before DEADLINE
    [ -z "$DEADLINE" ] && return 0
    local est=${LONGEST[$1]:-$2}
    (($(date +%s) + est * 6 / 5 < DEADLINE)) && return 0
    echo "$(date -u +%FT%TZ) $3 skipped: about ${est}s would end after $(date -u -d @$DEADLINE +%TZ)"
    return 1
}
took() { ((${2} > ${LONGEST[$1]:-0})) && LONGEST[$1]=$2; return 0; }
fits trace 600 trace || done_ 3
SECONDS=0
numactl --membind=$MEM podman exec -w / -e PYTHONPATH="$T5" -e AITER_LOG_LEVEL=WARNING -e ATOM_MONO_ENABLE=1 $NAME \
    nice -n 10 timeout 900 bash $T5/spike/dsv41_op_level/aac/trace.sh $X/S --width 1 --width 16 --width 32 > $X/trace.log 2>&1
rc=$?
took trace $SECONDS
echo "$(date -u +%FT%TZ) trace ops rc=$rc ${SECONDS}s; $(grep -c '^published ' $X/trace.log) published"
rung() {  # TAG WIDTH ENV...: one measure ops --fork-join process at decode WIDTH, its log X/TAG.log
    local tag=$1 w=$2; shift 2
    fits rung$w 600 $tag || return 0
    SECONDS=0
    numactl --membind=$MEM podman exec -w / -e PYTHONPATH="$T" -e AITER_LOG_LEVEL=WARNING -e ATOM_MONO_ENABLE=1 "$@" \
        $NAME nice -n 10 timeout 1200 "$T/scripts/compass/compass" measure ops --width $w --context 8192 --fork-join \
        --llc-mib 256 --gpu "$G" --store $X/S --out $X/$tag -- --model /models/dsv41 "${CELL[@]}" --enforce-eager \
        --level 0 --max-model-len 1048576 --gpu-memory-utilization 0.6 > $X/$tag.log 2>&1
    local rc=$?
    took rung$w $SECONDS
    echo "$(date -u +%FT%TZ) $tag rc=$rc ${SECONDS}s; $(grep -c '^FORK_JOIN' $X/$tag.log) results; $(tail -1 $X/$tag.log | cut -c1-120)"
}
probe() {  # TAG ARG... -- ENV...: probe.py in the container, its log X/TAG.log
    local tag=$1 args=() rc; shift
    while [ $# -gt 0 ] && [ "$1" != -- ]; do args+=("$1"); shift; done
    shift
    fits probe 300 $tag || return 0
    SECONDS=0
    numactl --membind=$MEM podman exec -w / "$@" $NAME nice -n 10 timeout 900 python3 $D/probe.py "${args[@]}" \
        > $X/$tag.log 2>&1
    rc=$?
    took probe $SECONDS
    echo "$(date -u +%FT%TZ) $tag rc=$rc ${SECONDS}s; $(tail -1 $X/$tag.log | cut -c1-120)"
}
mode() {  # d: HIP's default scheduling; z: node by node; f: by segment, as podman exec -e arguments
    case $1 in z) printf '%s %s' -e DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING=0 ;; f) printf '%s %s' -e DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING=2 ;; esac
}
ARMS=forked,twin,slept,sleepn,spin,stream
if [ $PLAN = log ]; then
    for w in 1 16 32; do
        mkdir -p $X/log/b$w
        rung b$w $w -e COMPASS_FORK_JOIN_ROUNDS=1 -e AMD_LOG_LEVEL=5 -e AMD_LOG_MASK=0x4000 -e AMD_LOG_LEVEL_FILE=$X/log/b$w/hip
        python3 $D/modes.py $X/log/b$w/* --last 6 --names $ARMS > $X/modes_b$w.txt 2>&1
        cat $X/modes_b$w.txt
    done
    mkdir -p $X/log/p
    probe plog --log -- -e AMD_LOG_LEVEL=5 -e AMD_LOG_MASK=0x4019 -e AMD_LOG_LEVEL_FILE=$X/log/p/hip
    names=$(grep -o "^order: .*" $X/plog.log | python3 -c 'import ast, sys
print(",".join(f"{v}{b}" for v, b in ast.literal_eval(sys.stdin.read().split(": ", 1)[1])))')
    python3 $D/modes.py $X/log/p/* --last 30 --names "$names" > $X/modes_probe.txt 2>&1
    cat $X/modes_probe.txt
    gzip -f $X/log/*/*
else
    for p in a b; do
        order="d z f"; [ $p = b ] && order="f z d"
        for m in $order; do
            for w in 1 16 32; do rung $m${p}_t$w $w $(mode $m); done
        done
    done
    for p in a b; do
        order="d z f"; [ $p = b ] && order="f z d"
        for m in $order; do probe probe_$m$p --out $X/probe_$m$p.json -- $(mode $m); done
    done
    python3 $D/table.py $X | tee $X/table.txt
fi
podman rm -f -t 10 $NAME > /dev/null 2>&1
echo "$(date -u +%FT%TZ) container $NAME removed: $(podman ps -a --format '{{.Names}}' | grep -c "^$NAME$") left"
cp $X/*.txt $X/*.log $O/ 2> /dev/null; cp $X/*.json $O/ 2> /dev/null
[ $PLAN = log ] && mkdir -p $O/log && cp -r $X/log/* $O/log/
done_
