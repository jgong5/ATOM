#!/bin/bash
# serve.sh ROCR CPUS MEM LIMIT [RUN]: #6614 on a four-card AAC lease, never landed. Which way does HIP replay
# DeepSeek-V4.1's decode graphs in real serving: node by node or by segment?
#  - one Cell A v2 DPA4 real as #5075's real.sh records it (5075@63ac939304's real.sh, the engine pin's tree
#    5075@2169599ae, ATOM_MONO_ENABLE=1, `compass record` then the agentx client at concurrency 8 for 60 s), every
#    process under AMD_LOG_LEVEL=5, mask CODE: HIP logs each graph's scheduling when it instantiates it.
#  - modes.py reads each process's log: every graph, its mode, nodes and segments, in instantiation order (ATOM
#    captures each q bucket's sizes from 64 down, so a rank's graphs come in that order).
# ROCR is the lease's four cards, GPU-<uuid> comma-separated; MEM a NUMA node, or 0,1 when the cards span both.
# One container xingjche_6614_RUN (the pinned image, the cards by UUID, --memory LIMIT, the node's FlyDSL cache as
# a real's). Removes only its own container, on exit too. Outputs X=N/6614/RUN, durable copy
# ~/oplevel/dsv41/6614/RUN; RUN defaults to <host>_serve_<UTC time>, and a RUN that already has either directory
# exits 2. Last line "serve_log done" (rc= on a refusal).
set -u
ROCR=$1 CPUS=$2 MEM=$3 LIMIT=$4
RUN=${5:-$(hostname -s)_serve_$(date -u +%Y%m%dT%H%M%SZ)}
[[ $RUN =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || { echo "RUN $RUN: letters, digits, _ . - only"; exit 2; }
NAME=xingjche_6614_$RUN
IMG=docker.io/rocm/atom-dev@sha256:b1dba76e168983ee538bb6aecd7275efdc020dc33638750b3f577c64321bd788
N=/media/NVME/var/tmp/xingjche_qle/5075 H=/shared/amdgpu/home/xingjche_qle D=$(cd "$(dirname "$0")" && pwd)
X=$N/6614/$RUN O=$H/oplevel/dsv41/6614/$RUN T=$H/agent_team/trees/5075@2169599ae/ATOM
R5=$H/agent_team/trees/5075@63ac939304/ATOM/spike/dsv41_op_level/aac/real.sh
for d in $X $O; do [ -e $d ] && { echo "$d exists"; exit 2; }; done
mkdir -p $X/log $O $N/cache/root $N/cache/triton
exec >> $X/run.log 2>&1
done_() { echo "$(date -u +%FT%TZ) serve_log done${1:+ rc=$1}"; exit ${1:-0}; }
trap 'podman rm -f -t 10 $NAME > /dev/null 2>&1' EXIT
trap 'echo "$(date -u +%FT%TZ) stopped by a signal"; exit 143' TERM INT HUP
echo "$(date -u +%FT%TZ) start ROCR=$ROCR CPUS=$CPUS MEM=$MEM memory $LIMIT host $(hostname)"
taskset -cp "$CPUS" $$ > /dev/null; renice -n 10 -p $$ > /dev/null
echo "free -g: $(free -g | awk '/^Mem:/{print "total " $2 ", used " $3 ", available " $7}')"
M=$N/models/DeepSeek-V4.1-Flash
[ -d $M ] || M=$H/models/DeepSeek-V4.1-Flash
S=$N/store
[ -d $S ] || { S=$X/S; mkdir -p $S; echo "no node store: a fresh one at $S"; }
for p in $T/scripts/compass/compass $T/scripts/compass/client.sh $R5 $H/agent_team/5075/in/traces.jsonl; do
    [ -e $p ] || { echo "missing $p"; done_ 88; }
done
podman image exists $IMG || podman pull $IMG > $X/pull.log 2>&1 || { tail -3 $X/pull.log; done_ 89; }
F=$N/aiter_flydsl_cache
if [ ! -d $F ]; then  # as ctr.sh's FLYDSL_NODE_CACHE=1: the image's cache, kept on the node
    podman run --rm --entrypoint tar $IMG -C /app/aiter-test/aiter/jit -cf - flydsl_cache | tar -C $X -xf - &&
        mv $X/flydsl_cache $F || { echo "FlyDSL cache copy failed"; done_ 89; }
fi
podman rm -f $NAME > /dev/null 2>&1
numactl --membind=$MEM podman run -d --name $NAME --network host --memory $LIMIT \
    --ulimit nofile=1048576:1048576 --ulimit memlock=-1:-1 --shm-size 256g \
    --device /dev/kfd --device /dev/dri --group-add keep-groups -e ROCR_VISIBLE_DEVICES="$ROCR" \
    -v "$F:/app/aiter-test/aiter/jit/flydsl_cache" -v "$N:$N" -v "$H/agent_team:$H/agent_team" \
    -v "$H/models:$H/models:ro" -v "$M:/models/dsv41:ro" -v "$N/cache/root:/root/.cache" \
    -v "$N/cache/triton:/root/.triton" -v "$H/aacspk/reaper.py:/reaper.py:ro" --entrypoint python3 "$IMG" -u /reaper.py \
    > $X/ctr.log 2>&1 || { cat $X/ctr.log; done_ 90; }
podman exec $NAME bash -c 'git config --global --add safe.directory "*"; rocm-smi --showuniqueid 2>/dev/null | grep -i "unique id"' >> $X/ctr.log 2>&1
G=$(python3 -c '
import re, sys
ids = {m[2].lower().lstrip("0"): m[1] for m in re.finditer(r"GPU\[(\d+)\].*?Unique ID: (?:0x)?([0-9a-fA-F]+)", open(sys.argv[2]).read())}
print(",".join(ids[u.removeprefix("GPU-").lower().lstrip("0")] for u in sys.argv[1].split(",")))
' "$ROCR" $X/ctr.log) || { echo "GPU map failed"; cat $X/ctr.log; done_ 91; }
echo "$(date -u +%FT%TZ) container $NAME, GPUs (rocm-smi) $G, model $M, store $S"
SECONDS=0
numactl --membind=$MEM podman exec -w / -e "G=$G" -e "S=$S" -e "T=$T" -e AMD_LOG_LEVEL=5 -e AMD_LOG_MASK=0x4000 \
    -e AMD_LOG_LEVEL_FILE=$X/log/hip $NAME nice -n 10 timeout 2400 bash $R5 $X/real 8 60 > $X/real.log 2>&1
rc=$?
echo "$(date -u +%FT%TZ) real rc=$rc ${SECONDS}s; $(tail -2 $X/real.log | tr '\n' ' ' | cut -c1-200)"
podman rm -f -t 10 $NAME > /dev/null 2>&1
echo "$(date -u +%FT%TZ) container $NAME removed: $(podman ps -a --format '{{.Names}}' | grep -c "^$NAME$") left"
python3 $D/modes.py $X/log/* --min-nodes 1 > $X/modes_serve.txt 2>&1
grep -c . $X/modes_serve.txt > /dev/null && grep '^==' $X/modes_serve.txt
grep -ao 'Capturing bs=[0-9]*, max_q_len=[0-9]*' $X/real.record.log 2> /dev/null | uniq > $X/capture_order.txt
gzip -f $X/log/*
cp $X/*.txt $X/*.log $O/ 2> /dev/null; mkdir -p $O/log && cp $X/log/* $O/log/
[ $rc = 0 ] || done_ $rc
done_
